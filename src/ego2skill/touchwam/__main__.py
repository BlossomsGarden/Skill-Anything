"""Inspect or train scoped and non-VAE full-backbone TouchWAM LoRA profiles."""

import argparse
from dataclasses import asdict
import errno
import importlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback
from unittest.mock import patch

from .adapters import Recipe, inspect_checkpoint, install


def _load_deepspeed() -> None:
    """Allow delayed NFS unlinks in DeepSpeed's short-lived compiler probes only."""
    root = os.environ.get("TMPDIR")
    if not root:
        importlib.import_module("deepspeed")
        return
    temporary = Path(root).resolve()
    remove = shutil.rmtree

    def remove_probe(path, *args, **kwargs):
        try:
            return remove(path, *args, **kwargs)
        except OSError as error:
            if error.errno not in (errno.ENOTEMPTY, errno.EBUSY) or args or kwargs:
                raise
            directory = Path(path)
            if (directory.parent.resolve() != temporary or not directory.name.startswith("tmp")
                    or directory.is_symlink()):
                raise
        for delay in (0.2, 0.5, 1, 2, 4, 8):
            time.sleep(delay)
            try:
                directory.rmdir()
                return
            except OSError as error:
                if error.errno not in (errno.ENOTEMPTY, errno.EBUSY):
                    raise
        directory.rmdir()

    with patch.object(shutil, "rmtree", remove_probe):
        importlib.import_module("deepspeed")


def _verify_training_runtime(trainer, accelerator, recompute_layers: int = 0) -> None:
    """Check the selected activation memory profile after model configuration merging.

    Args:
        trainer: Official trainer after checkpoint model-config merging.
        accelerator: Accelerator that will prepare the DeepSpeed training run.
        recompute_layers: Number of initial blocks selected for activation recompute.

    Raises:
        RuntimeError: If the requested profile or loss recording is disabled.
    """
    cfg = trainer.cfg
    training = cfg.training
    architecture = trainer.architecture
    plugin = accelerator.state.deepspeed_plugin
    if plugin is None or not isinstance(plugin.deepspeed_config, dict):
        raise RuntimeError("Expected an active DeepSpeed plugin with a concrete configuration")
    zero = plugin.deepspeed_config.get("zero_optimization", {})
    if not isinstance(zero, dict):
        raise RuntimeError(f"Invalid DeepSpeed zero_optimization: {zero!r}")
    offload = {}
    for name in ("offload_param", "offload_optimizer"):
        setting = zero.get(name)
        device = setting.get("device", "none") if isinstance(setting, dict) else setting
        offload[name] = {"setting": setting, "device": str(device).lower() if device is not None else "none"}
        if offload[name]["device"] != "none":
            raise RuntimeError(f"DeepSpeed zero_optimization.{name} enables offload: {setting!r}")
    if str(training.offload_optimizer_device).lower() != "none":
        raise RuntimeError(f"training.offload_optimizer_device={training.offload_optimizer_device!r}")
    if (bool(training.use_gradient_checkpointing) != bool(recompute_layers)
            or bool(getattr(architecture, "_use_gradient_checkpointing", False)) != bool(recompute_layers)
            or list(training.gradient_checkpointing_layers or []) != list(range(recompute_layers))):
        raise RuntimeError("Effective gradient checkpointing differs from the selected layer budget")
    if training.use_gradient_checkpointing_offload or getattr(architecture, "_use_gradient_checkpointing_offload", False):
        raise RuntimeError("Activation offload must be disabled")
    for name in ("gradient_checkpointing_layers_video_only", "gradient_checkpointing_layers_by_modality"):
        if training.get(name):
            raise RuntimeError(f"training.{name} still enables recomputation: {training.get(name)!r}")
    mixed_attn = bool(cfg.model.architecture.mot_checkpoint_mixed_attn)
    driver = getattr(architecture, "mot_driver", None)
    if mixed_attn or driver is None or driver.mot_checkpoint_mixed_attn:
        raise RuntimeError("Effective mot_checkpoint_mixed_attn must be disabled in the MoT driver")
    if not training.loss_log_csv or int(training.log_flush_every) != 1:
        raise RuntimeError("Loss CSV and immediate log flushing must be enabled")
    accelerator.print(json.dumps({
        "runtime_guard": "passed",
        "world_size": accelerator.num_processes,
        "per_rank_batch": training.batch_size,
        "accumulation": training.gradient_accumulation_steps,
        "max_steps": training.max_steps,
        "save_steps": training.save_steps,
        "loss_interval": training.get("skill_loss_interval", 1),
        "workers": training.dataset_num_workers,
        "prefetch": training.get("dataloader_prefetch_factor"),
        "deepspeed_zero_stage": zero.get("stage"),
        "deepspeed_offload": offload,
        "offload_optimizer_device": str(training.offload_optimizer_device),
        "use_gradient_checkpointing": bool(training.use_gradient_checkpointing),
        "use_gradient_checkpointing_offload": bool(training.use_gradient_checkpointing_offload),
        "gradient_checkpointing_layers": list(training.gradient_checkpointing_layers or []),
        "gradient_checkpointing_layers_video_only": list(training.gradient_checkpointing_layers_video_only or []),
        "gradient_checkpointing_layers_by_modality": dict(training.gradient_checkpointing_layers_by_modality or {}),
        "mot_checkpoint_mixed_attn": mixed_attn,
        "loss_log_csv": bool(training.loss_log_csv),
        "log_flush_every": int(training.log_flush_every),
        "step_loss_logs": "<run directory>/training_metrics.jsonl and debug_loss_history.csv",
    }, default=str), flush=True)


def _install_s2_fk(trainer, accelerator, stats_path: Path, fk_json_path: Path,
                   weight: float) -> None:
    """Connect S2 FK to the official flow-matching objective after trainer setup.

    The trainer constructor accepts positive FK weight only for its own
    ``s2_add_milk`` dataset, so this entry initializes it at zero and installs
    the S2 72 objective before the first training step.

    Args:
        trainer: Initialized TouchWAM trainer using the FK-capable source.
        accelerator: Accelerator defining the local device.
        stats_path: Matching S2 72 action and state statistics.
        fk_json_path: S2 Sharpa kinematics specification.
        weight: Positive contribution to the joint training loss.

    Raises:
        RuntimeError: If the selected trainer or architecture has no FK hook.
    """
    required = {"fingertip_objective", "fingertip_target", "lambda_fingertip"}
    trainer_constants = trainer.compute_loss.__func__.__code__.co_consts
    parameters = inspect.signature(trainer.architecture.compute_loss).parameters
    if (not required.issubset(trainer_constants) or not required.issubset(parameters)
            or trainer.lambda_fingertip != 0):
        raise RuntimeError("Selected TouchWAM trainer/architecture lacks the S2 FK flow-loss hook")
    from .s2_fk import S2FingertipLoss

    trainer.fingertip_loss = S2FingertipLoss(stats_path, fk_json_path).to(accelerator.device)
    trainer.lambda_fingertip = weight


def _verify_s2_campaign(campaign_root: Path, manifest: Path, stats: Path) -> None:
    """Require the complete, source-pinned S2 release before joint72 training.

    Args:
        campaign_root: Completed 100-episode campaign ledger directory.
        manifest: Requested trainer manifest, which must be the verified release.
        stats: Requested trainer statistics, which must be the verified release.

    Raises:
        ValueError: The ledger is incomplete or its verified release differs
            from the trainer inputs.
    """
    from .s2_campaign_gate import verify_campaign
    from .s2_pipeline100 import SOURCE_SHA256

    root = campaign_root.expanduser().resolve(strict=True)
    state = json.loads((root / "state.json").read_text())
    inputs = json.loads((root / "inputs.json").read_text())
    try:
        selection = Path(state["selection"]["artifacts"]["scenarios"]).parent
        artifacts = state["pretraining-gates"]["artifacts"]
        recordings = Path(artifacts["recordings"]).read_text().splitlines()
        audits = Path(artifacts["audits"]).read_text().splitlines()
        source = Path(inputs["source"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"Incomplete S2 campaign ledger: {root}") from error
    result = verify_campaign(
        root, manifest.parent, selection, [Path(path) for path in recordings],
        [Path(path) for path in audits], source=source,
        expected_source_sha256=SOURCE_SHA256,
    )
    if (result.manifest != manifest.resolve(strict=True)
            or result.stats != stats.resolve(strict=True)):
        raise ValueError("--manifest and --stats must match the verified S2 campaign release")
    print(f"Verified source-pinned S2 campaign: {result.manifest}", flush=True)


class _IntervalLogging:
    """Throttle the upstream trainer's CSV, JSONL and progress loss values together."""

    def log_step(self, *, global_step: int, pbar, **kwargs) -> None:
        """Record a synchronized loss only on the requested steps."""
        if global_step % self.cfg.training.skill_loss_interval == 0:
            super().log_step(global_step=global_step, pbar=pbar, **kwargs)
        elif pbar is not None:
            pbar.update(1)


def _train(args: argparse.Namespace, recipe: Recipe, expected: int) -> None:
    import hydra
    from omegaconf import OmegaConf
    import torch
    import touchwam
    from touchwam.data.registry import build_dataset

    package_root = Path(touchwam.__file__).resolve().parents[1]
    root = Path(os.environ.get("TOUCHWAM_ROOT", package_root)).resolve()
    if root != package_root or not (root / "scripts/train.py").is_file():
        raise ImportError("Put the official TouchWAM source root on PYTHONPATH before site-packages")
    with hydra.initialize_config_dir(version_base=None, config_dir=str(root / "configs")):
        cfg = hydra.compose(config_name="experiment/posttrain_sim/bench2dex_phase2")
    cfg.dataloader.update({
        "manifest_path": str(args.manifest.resolve(strict=True)),
        "stats_path": str(args.stats.resolve(strict=True)),
        "task_name": args.task,
        "action_space": "relative",
        "text_cache_dir": None,
    })
    cfg.training.update({
        "finetune_ckpt_path": str(args.checkpoint),
        "output_path": str(args.output.resolve()) if args.train else cfg.training.output_path,
        "batch_size": args.batch,
        "max_steps": args.steps if args.train else cfg.training.max_steps,
        "save_steps": args.save_every,
        "save_at_steps": [args.steps] if args.train else [],
        "periodic_checkpoint_trainable_only": True,
        "save_full_states_for_resume": False,
        "action_block_fusion": False,
        "dit_block_fusion": False,
        "use_gradient_checkpointing": bool(args.recompute_layers),
        "use_gradient_checkpointing_offload": False,
        "gradient_checkpointing_layers": list(range(args.recompute_layers)),
        "gradient_checkpointing_layers_video_only": [],
        "gradient_checkpointing_layers_by_modality": {},
        "offload_optimizer_device": "none",
        "loss_log_csv": True,
        "log_flush_every": 1,
        "action_lr": 5e-5,
        "tactile_lr": 1e-5,
        "video_lr": 5e-6,
    })
    cfg.model.architecture.mot_checkpoint_mixed_attn = False
    if args.workers is not None:
        cfg.training.dataset_num_workers = args.workers
    if args.prefetch is not None:
        cfg.training.dataloader_prefetch_factor = args.prefetch
    OmegaConf.update(cfg, "training.skill_loss_interval", args.log_every, force_add=True)
    if args.bottle_collection:
        from .bottle_dataset import FPS

        cfg.training.tactile_metadata_migration = None
        cfg.model.architecture.tactile.fps = FPS
    OmegaConf.update(cfg, "training.skill_lora", asdict(recipe), force_add=True)
    OmegaConf.update(cfg, "dataloader.seed", cfg.project.seed, force_add=True)
    if args.s2_fk_weight:
        OmegaConf.update(cfg, "training.lambda_fingertip", 0.0, force_add=True)
        OmegaConf.update(cfg, "training.skill_fk", {
            "weight": args.s2_fk_weight,
            "kinematics_json": str(args.s2_fk_json),
            "stats_path": str(args.stats.resolve(strict=True)),
        }, force_add=True)
    if args.train:
        from touchwam.training.trainer import TouchWAMTrainer
        from touchwam.training.utils.seeding import seed_everything

        if args.s2_fk_weight:
            from touchwam.models.architectures.touchwam.regional import RegionalTouchWAMArchitecture

            required = {"fingertip_objective", "fingertip_target", "lambda_fingertip"}
            if (not required.issubset(inspect.signature(RegionalTouchWAMArchitecture.compute_loss).parameters)
                    or not required.issubset(TouchWAMTrainer.compute_loss.__code__.co_consts)):
                raise RuntimeError("Selected TouchWAM source lacks the S2 FK flow-loss hook")
        seed_everything(int(cfg.project.seed), rank=int(os.environ.get("RANK", 0)))
    if args.s2_72:
        from .s2_dataset72 import ACTION_SLOTS, ACTION_SPACE, SCHEMA, STATE_SLOTS, S2Mixture72, build_s2_72

        mixture = S2Mixture72
        dataset_type = SCHEMA
        if args.bottle_collection:
            from .bottle_dataset import BottleMixture

            mixture = BottleMixture
            dataset_type = BottleMixture.dataset_type

        cfg.dataloader.update({
            "type": dataset_type,
            "action_mode": "joint",
            "action_space": ACTION_SPACE,
            "unify_action_map": ACTION_SLOTS,
            "unify_state_map": STATE_SLOTS,
        })
    elif args.s2:
        from .s2_dataset import SCHEMA, SLOTS, build_s2

        cfg.dataloader.update({
            "type": SCHEMA,
            "action_mode": "joint",
            "action_space": "arm_step_delta_hand_absolute_v1",
            "unify_action_map": SLOTS,
            "unify_state_map": SLOTS,
        })
    if args.s2_72 and not args.train:
        dataset = build_s2_72(args.manifest.resolve(), args.stats.resolve(), int(cfg.project.seed),
                              False, mixture=mixture)
    elif args.s2 and not args.train:
        dataset = build_s2(args.manifest.resolve(), args.stats.resolve(), int(cfg.project.seed), False)
    else:
        dataset = build_dataset(cfg.dataloader, split="train")
    if len(dataset) < 1:
        raise ValueError("No training windows")
    if not args.train:
        item = dataset[0]
        print(f"{cfg.dataloader.type}: {len(dataset)} windows; first sample fields: {sorted(item)}")
        return

    spec = importlib.util.spec_from_file_location("touchwam_entry", root / "scripts/train.py")
    if spec is None or spec.loader is None:
        raise ImportError("Expected the official TouchWAM source tree with scripts/train.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    _load_deepspeed()
    accelerator = entry._build_accelerator(cfg)
    try:
        class IntervalTrainer(_IntervalLogging, TouchWAMTrainer):
            """Use the requested log cadence without changing optimizer steps."""

        trainer = IntervalTrainer(cfg, accelerator=accelerator, dataset=dataset)
        architecture = trainer.architecture
        if args.s2_fk_weight:
            _install_s2_fk(trainer, accelerator, args.stats, args.s2_fk_json, args.s2_fk_weight)
        install(architecture, recipe, seed=int(cfg.project.seed))
        _verify_training_runtime(trainer, accelerator, args.recompute_layers)
        actual = sum(parameter.numel() for parameter in architecture.parameters() if parameter.requires_grad)
        if actual != expected:
            raise RuntimeError(f"Unexpected trainable count: {actual} vs {expected}")
        accelerator.print(f"TouchWAM trainable parameters after LoRA installation: {actual:,}")
        trainer.train()
    except Exception:
        print(f"TouchWAM failure on rank {accelerator.process_index}", flush=True)
        traceback.print_exc()
        raise
    else:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def main() -> None:
    """Default to a CPU checkpoint inventory; never dispatch a cloud job."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--late-video", action="store_true")
    parser.add_argument("--full-backbone", action="store_true",
                        help="LoRA on every differentiable video/action/tactile/proprio linear; not VAE or encoders")
    parser.add_argument("--s2", action="store_true", help="Use S2 joint deltas and absolute fingers")
    parser.add_argument("--s2-72", action="store_true",
                        help="Use 72-channel S2 anchored measured arms, absolute hands, and arm residuals")
    releases = parser.add_mutually_exclusive_group()
    releases.add_argument("--s2-campaign-root", type=Path, help="Verified 20 Hz stand campaign")
    releases.add_argument("--bottle-collection", type=Path, help="Verified 30 Hz bottle collection")
    parser.add_argument("--s2-fk-weight", type=float, default=0.0,
                        help="S2 72 FK objective weight (requires the FK-capable TouchWAM source)")
    parser.add_argument("--s2-fk-json", type=Path,
                        help="S2 Sharpa kinematics JSON for FK training")
    parser.add_argument("--manifest", type=Path, help="Native phase-2 or --s2 joint manifest")
    parser.add_argument("--stats", type=Path, help="Matching EEF or S2 normalization file")
    parser.add_argument("--task")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--workers", type=int, help="DataLoader workers per rank")
    parser.add_argument("--prefetch", type=int, help="Batches queued per worker")
    parser.add_argument("--recompute-layers", type=int, default=0, help="Recompute initial DiT blocks")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if args.s2 and args.s2_72:
        parser.error("Choose one S2 action contract: --s2 or --s2-72")
    if args.bottle_collection and not args.s2_72:
        parser.error("Bottle recordings require --s2-72")
    if args.s2_72 and args.train and not (args.s2_campaign_root or args.bottle_collection):
        parser.error("--s2-72 --train requires --s2-campaign-root or --bottle-collection")
    if args.log_every < 1 or not 0 <= args.recompute_layers <= 30:
        parser.error("Expected a positive logging interval and 0 to 30 recomputed blocks")
    if any(value is not None and value < 1 for value in (args.workers, args.prefetch)):
        parser.error("Workers and prefetch must be positive")
    if not math.isfinite(args.s2_fk_weight) or args.s2_fk_weight < 0:
        parser.error("--s2-fk-weight must be finite and nonnegative")
    if args.s2_fk_weight or args.s2_fk_json:
        if not args.s2_72 or not args.train or not args.s2_fk_json or args.s2_fk_weight <= 0:
            parser.error("FK training requires --s2-72, --train, --s2-fk-json and positive --s2-fk-weight")
        args.s2_fk_json = args.s2_fk_json.resolve(strict=True)
    if args.full_backbone and args.late_video:
        parser.error("--full-backbone already includes the complete video DiT; omit --late-video")
    args.checkpoint = args.checkpoint.resolve(strict=True)
    recipe = Recipe(video=4 if args.late_video or args.full_backbone else 0,
                    full_backbone=args.full_backbone)
    counts = inspect_checkpoint(args.checkpoint, recipe)
    total = sum(counts.values())
    print(json.dumps(dict(ranks=asdict(recipe), trainable=counts, total=total)), flush=True)
    if not any((args.train, args.manifest, args.stats, args.task, args.output, args.steps)):
        return
    if not (args.manifest and args.stats and args.task):
        parser.error("Native validation requires --manifest, --stats and --task")
    if args.train and (not args.output or not args.steps or min(args.steps, args.save_every, args.batch) < 1):
        parser.error("Training needs --output, positive --steps, --batch and --save-every")
    manifest = json.loads(args.manifest.read_text())
    schema = "bench2dex_touchwam_native_v3"
    if args.s2_72:
        from .s2_dataset72 import SCHEMA

        schema = SCHEMA
    elif args.s2:
        from .s2_dataset import SCHEMA

        schema = SCHEMA
    if not isinstance(manifest, dict) or manifest.get("schema") != schema:
        parser.error(f"Expected {schema}; never interchange EEF and S2 data")
    if manifest.get("task_name") != args.task:
        parser.error("The manifest and --task must identify the same task")
    if args.bottle_collection:
        from .bottle_release import verify_release

        verify_release(args.bottle_collection, args.manifest, args.stats)
    elif args.s2_72 and args.train:
        _verify_s2_campaign(args.s2_campaign_root, args.manifest, args.stats)
    os.environ["TOUCHWAM_TACTILE_ENCODER_ROOT"] = str(args.checkpoint / "tactile_encoder")
    _train(args, recipe, total)


if __name__ == "__main__":
    main()
