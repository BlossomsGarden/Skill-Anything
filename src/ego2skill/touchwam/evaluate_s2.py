"""Evaluate a completed S2 adapter on independent held-out recorded observations.

Each 32-step prediction uses one measured validation observation. Supply
--bottle-collection for the 30 Hz joint72 release and its ten held-out episodes.
"""

import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from safetensors import safe_open

from ego2skill.tools.io import file_hash, read, write
from .action_contract import decode72, encode72
from .adapters import Recipe, merge_adapter
from .bottle_dataset import DATASET_TYPE, FPS, PROMPT, TASK, BottleWindows
from .bottle_release import verify_release
from .s2_actions import JOINT_NAMES
from .s2_dataset import SCHEMA, SLOTS, S2Windows, decode_prediction
from .s2_dataset72 import ACTION_INDICES, ACTION_SLOTS, ACTION_SPACE, STATE_SLOTS


OBSERVATION_KEYS = (
    "tactile_maps", "tactile_valid", "tactile_layout_present", "tactile_query_mask",
    "tactile_spatial_valid", "tactile_codec", "tactile_observation_maps",
    "tactile_observation_spatial_valid", "future_tactile_times_s",
)


def _coordinates(dataset: S2Windows | BottleWindows,
                 windows_per_episode: int) -> list[tuple[int, str, int]]:
    """Choose distinct, evenly spaced windows from every held-out episode."""
    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for index, (source, start) in enumerate(dataset.windows):
        grouped[source].append((index, start))
    selected = []
    for source, windows in grouped.items():
        if len(windows) < windows_per_episode:
            raise ValueError(f"Too few validation windows in {source}: {len(windows)}")
        for offset in np.rint(np.linspace(0, len(windows) - 1, windows_per_episode)).astype(int):
            index, start = windows[int(offset)]
            selected.append((index, source, start))
    return selected


def _errors(predicted: np.ndarray, teacher: np.ndarray) -> dict:
    """Summarize physical joint commands or joint72 channels over [N, 32, D]."""
    difference = np.abs(predicted.astype(np.float64) - teacher.astype(np.float64))
    if difference.shape[-1] == 72:
        groups = dict(arm_offsets=difference[..., :14], hand_commands=difference[..., 14:58],
                      arm_residuals=difference[..., 58:])
    else:
        groups = dict(arms=difference[..., :14], hands=difference[..., 14:])
    return {
        name: dict(mae_rad=float(values.mean()), rmse_rad=float(np.sqrt(np.mean(values**2))),
                   p95_rad=float(np.percentile(values, 95)), max_rad=float(values.max()),
                   first_step_mae_rad=float(values[..., 0, :].mean()),
                   last_step_mae_rad=float(values[..., -1, :].mean()),
                   mae_by_step_rad=values.mean(axis=(0, 2)).tolist(),
                   mae_by_channel_rad=values.mean(axis=(0, 1)).tolist())
        for name, values in dict(all=difference, **groups).items()
    }


def _score(report: dict, key: str, predicted: np.ndarray, teacher: np.ndarray) -> None:
    """Attach the same metric groups to each window, episode and the full holdout."""
    report[key] = _errors(predicted, teacher)
    for episode in report["episodes"]:
        indices = episode["windows"]
        episode[key] = _errors(predicted[indices], teacher[indices])
    for i, window in enumerate(report["windows"]):
        window[key] = _errors(predicted[i:i + 1], teacher[i:i + 1])


def _snapshot_hash(path: Path) -> str:
    """Hash trainable-only and full snapshots with bounded host memory."""
    digest = sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024**2):
            digest.update(block)
    return digest.hexdigest()


def _contract(base: Path, run: Path, manifest: Path, stats: Path,
              adapter: Path, bottle_collection: Path | None = None) -> tuple[dict, Recipe]:
    """Bind the selected adapter to the completed S2 run and its held-out split."""
    config = OmegaConf.load(run / "config.yaml")
    record = read(run / "training_data_contract.json")
    meta = read(manifest)
    if bottle_collection is not None:
        verify_release(bottle_collection, manifest, stats)
        expected = dict(dataset_type=DATASET_TYPE, task_name=TASK, prompt=PROMPT,
                        action_slots=ACTION_SLOTS, state_slots=STATE_SLOTS, tactile_fps=FPS,
                        scene_family_map_sha256=meta["scene_family_map_sha256"],
                        command_sampling="instantaneous_1khz_point_samples")
        if (any(record.get(key) != value for key, value in expected.items())
                or config.dataloader.type != DATASET_TYPE or config.dataloader.task_name != TASK
                or config.dataloader.action_mode != "joint" or config.dataloader.action_space != ACTION_SPACE
                or config.dataloader.unify_action_map != ACTION_SLOTS
                or config.dataloader.unify_state_map != STATE_SLOTS
                or config.dataloader.seed != record.get("seed") or config.dataloader.seed != config.project.seed
                or config.model.architecture.tactile.fps != FPS
                or config.training.tactile_metadata_migration is not None):
            raise ValueError("Expected matching 30 Hz bottle joint72 training and tactile contracts")
    elif (record.get("dataset_type") != SCHEMA or record.get("slots") != SLOTS or record.get("seed") != 42
          or meta.get("schema") != SCHEMA or OmegaConf.select(config, "dataloader.type") != SCHEMA
          or OmegaConf.select(config, "dataloader.action_space") != "arm_step_delta_hand_absolute_v1"
          or OmegaConf.select(config, "dataloader.unify_action_map") != SLOTS
          or OmegaConf.select(config, "dataloader.unify_state_map") != SLOTS
          or OmegaConf.select(config, "training.tactile_metadata_migration") != "bench2dex_phase2_20hz_v1"):
        raise ValueError("Expected legacy S2 data. For joint72 bottle runs supply --bottle-collection")
    if (record.get("split") != "train"
            or record.get("manifest_sha256") != file_hash(manifest)
            or record.get("normalization_sha256") != file_hash(stats)
            or record.get("joint_names") != list(JOINT_NAMES)
            or meta.get("probe") is not False
            or meta.get("stats_sha256") != file_hash(stats)
            or Path(config.training.finetune_ckpt_path).resolve() != base
            or str(Path(config.dataloader.manifest_path).resolve()) != str(manifest)
            or str(Path(config.dataloader.stats_path).resolve()) != str(stats)):
        raise ValueError("Adapter, S2 data contract and validation split do not match")
    splits = [entry["split"] for entry in meta["episodes"].values()]
    if not splits or "val" not in splits or "train" not in splits:
        raise ValueError("Expected separate training and held-out S2 episodes")
    if adapter.parent != run or not adapter.name.startswith("checkpoint_step_") or adapter.suffix != ".safetensors":
        raise ValueError("Select an explicit adapter snapshot from the completed run")
    ranks = OmegaConf.to_container(config.training.skill_lora, resolve=True)
    recipe = Recipe(**ranks)
    return dict(training_data_contract=record,
                split_counts={split: splits.count(split) for split in set(splits)}), recipe


def _model(base: Path, run: Path, adapter: Path, recipe: Recipe, device: str):
    """Restore the official regional architecture and merge one trained adapter."""
    from touchwam.training.utils.ckpt_model_loader import build_architecture_from_ckpt_dir

    config = OmegaConf.load(run / "config.yaml")
    _, architecture, _ = build_architecture_from_ckpt_dir(
        str(base), weights_required=True, override_cfg=config)
    if getattr(architecture, "model_version", None) != "touchwam_regions_v1":
        raise ValueError("Expected the regional TouchWAM base model")
    if config.dataloader.type == DATASET_TYPE:
        spec = architecture.tactile_spec
        if (spec["fps"] != FPS or spec["future_clock"] != "dataset"
                or spec["history"] != 4 or spec["future_frames"] != 8 or spec["future_stride"] != 4):
            raise ValueError("Expected 30 Hz TouchWAM with four history and eight future tactile frames")
        with safe_open(str(adapter), framework="pt", device="cpu") as snapshot:
            metadata = snapshot.metadata() or {}
        if any(metadata.get(key) != value for key, value in architecture.checkpoint_metadata.items()):
            raise ValueError("Adapter tactile metadata differs from the regional base")
    precision = {"bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32}
    architecture.set_dtype_device(precision[str(config.training.mixed_precision)], torch.device(device))
    merge_adapter(architecture, adapter, recipe)
    return architecture


def _predict(architecture, sample: dict, seed: int, denoise_steps: int) -> np.ndarray:
    """Use official joint generation with observed video, touch and proprio only."""
    from touchwam.serving.denoise_schedule import make_schedule

    action = architecture.action_backbone
    video = architecture.video_backbone
    schedule = make_schedule("sync", architecture.video_scheduler, architecture.action_scheduler,
                             num_steps=denoise_steps, shift=action.shift_action,
                             shift_video=video.shift_video)
    conditions = {}
    for key in OBSERVATION_KEYS:
        value = sample.get(key)
        if value is not None:
            conditions[key] = value.unsqueeze(0) if isinstance(value, torch.Tensor) else value
    tactile_spec = architecture.tactile_spec
    encoder_names = architecture.touch_v2.observation_encoder.encoder_names
    for field, names, available in (
        ("tactile_region_ids", sample["tactile_region_names"], tactile_spec["region_names"]),
        ("tactile_sensor_ids", sample["tactile_sensor_names"], tactile_spec["sensor_names"]),
        ("tactile_encoder_ids", sample["tactile_encoder_names"], encoder_names),
    ):
        conditions[field] = torch.tensor([[available.index(name) for name in names]], dtype=torch.long)
    result = architecture.generate(
        schedule=schedule, prompt=sample["prompt"], first_frame_image=sample["first_frame_image"],
        num_frames=len(sample["video"]), action_num_frames=33, height=384, width=320,
        seed=seed, num_inference_steps=denoise_steps, proprio=sample["proprio"],
        active_action_mask=sample["action_mask"][0], decode_video=False, unnormalize=False, **conditions,
    )
    values = result["actions"]
    if isinstance(values, torch.Tensor):
        values = values.detach().float().cpu().numpy()
    normalized = np.asarray(values, dtype=np.float32)
    if normalized.shape == (1, 32, 80):
        normalized = normalized[0]
    if normalized.shape != (32, 80) or not np.isfinite(normalized).all():
        raise ValueError(f"Invalid official action chunk: {normalized.shape}")
    return normalized


def _check_clock(sample: dict) -> None:
    """Check the reader's relative history and generation times before inference."""
    if sample["tactile_fps"] != FPS or sample["tactile_native_fps"] != FPS:
        raise ValueError("Expected 30 Hz bottle observations")
    for key, rows in (("tactile_history_times_s", np.arange(-3, 1)),
                      ("future_tactile_times_s", np.arange(4, 33, 4))):
        times = np.asarray(sample[key])
        if times.shape != rows.shape or not np.allclose(times, rows / FPS, rtol=0, atol=1e-6):
            raise ValueError(f"Invalid 30 Hz bottle clock: {key}")


def _bottle_actions(normalized: np.ndarray, stats: dict, anchor: np.ndarray,
                    target: np.ndarray, next_states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Invert the model slots once and build unclipped physical labels from the recording."""
    action = stats["action"]
    predicted = normalized[:, ACTION_INDICES] * action["scale"] + action["offset"]
    teacher = encode72(anchor, target, next_states)
    return predicted, teacher


def evaluate(base: Path, run: Path, manifest: Path, stats: Path, adapter: Path, output: Path,
             windows_per_episode: int = 3, seed: int = 42, denoise_steps: int = 10,
             device: str = "cuda:0", *, bottle_collection: Path | None = None) -> dict:
    """Sample held-out S2 windows and write predictions with per-joint target errors.

    Args:
        base: Official self-contained regional TouchWAM checkpoint directory.
        run: Completed S2 LoRA run directory containing config and data contract.
        manifest: Published training manifest with a held-out ``val`` split.
        stats: Matching training-only S2 normalization statistics.
        adapter: Explicit LoRA snapshot in ``run``.
        output: New result directory, separate from all input directories.
        windows_per_episode: Independent, evenly spaced starts per validation episode.
        seed: Noise seed, varied by validation window index.
        denoise_steps: Official synchronous denoising steps.
        device: Single CUDA device used for inference.
        bottle_collection: Reviewed source collection for the 30 Hz joint72
            release. Omit for legacy S2 step-delta runs.

    Returns:
        Report with provenance, window coordinates, and aggregate, per-episode
        and per-window absolute joint target errors in radians. ``chunks.npz``
        stores predicted and teacher targets of shape ``(N, 32, 58)``. Bottle
        reports also score and save ``(N, 32, 72)`` physical actions in radians.
        Joint targets are instantaneous command samples at frame starts.

    Raises:
        ValueError: Data, checkpoint, sampling or output contract is invalid.
        FileExistsError: The result directory already exists.
    """
    if windows_per_episode < 1 or denoise_steps < 1 or seed < 0:
        raise ValueError("Sampling count, denoising steps and seed must be positive")
    base, run, manifest, stats, adapter = (path.resolve(strict=True)
                                           for path in (base, run, manifest, stats, adapter))
    if output.is_symlink():
        raise FileExistsError(f"Result path is a symlink: {output}")
    output = output.resolve()
    sources = (base, run, manifest.parent, stats.parent)
    bottle = bottle_collection is not None
    if bottle_collection is not None:
        bottle_collection = bottle_collection.resolve(strict=True)
        sources += (bottle_collection if bottle_collection.is_dir() else bottle_collection.parent,)
    if output.exists() or any(output.is_relative_to(source) for source in sources):
        raise FileExistsError("Results require a new directory outside model and data inputs")
    contract, recipe = _contract(base, run, manifest, stats, adapter, bottle_collection)
    dataset_type = BottleWindows if bottle else S2Windows
    dataset = dataset_type(manifest, stats, "val", False)
    if bottle and any(output.is_relative_to(Path(source).parent) for source in dataset.rows):
        raise FileExistsError("Results must be outside the recording directories")
    selected = _coordinates(dataset, windows_per_episode)
    if not torch.cuda.is_available() or not device.startswith("cuda"):
        raise RuntimeError("Official S2 open-loop inference requires a CUDA device")
    adapter_hash = _snapshot_hash(adapter)
    architecture = _model(base, run, adapter, recipe, device)
    anchors = []
    predictions = []
    teachers = []
    action_predictions = []
    action_teachers = []
    windows = []
    grouped = defaultdict(list)
    with torch.inference_mode():
        for index, source, start in selected:
            sample = dataset[index]
            if bottle:
                _check_clock(sample)
            rows = dataset.rows[source]
            anchor = rows[0][start]
            target = rows[1][start:start + 32]
            normalized = _predict(architecture, sample, seed + index, denoise_steps)
            if bottle:
                actions, labels = _bottle_actions(normalized, dataset.stats, anchor, target,
                                                  rows[2][start:start + 32])
                predicted = decode72(anchor, actions)
                action_predictions.append(actions)
                action_teachers.append(labels)
            else:
                predicted = decode_prediction(anchor, normalized, dataset.stats)
            if predicted.shape != (32, 58) or not np.isfinite(predicted).all():
                raise ValueError(f"Invalid decoded prediction: {source}, window {start}")
            anchors.append(anchor)
            predictions.append(predicted)
            teachers.append(target)
            windows.append(dict(source=source, start=start, seed=seed + index))
            grouped[source].append(len(windows) - 1)
            print(f"validation {len(windows)}/{len(selected)}: {Path(source).name} {start}", flush=True)
    chunks = dict(predicted_targets_rad=np.stack(predictions), teacher_targets_rad=np.stack(teachers),
                  anchors_rad=np.stack(anchors), starts=np.asarray([row[2] for row in selected], dtype=np.int64))
    record = contract["training_data_contract"]
    report = dict(kind="s2_heldout_open_loop_v1", base=str(base), run=str(run),
                  adapter=str(adapter), adapter_sha256=adapter_hash,
                  manifest=str(manifest), stats=str(stats),
                  manifest_sha256=record["manifest_sha256"], stats_sha256=record["normalization_sha256"],
                  contract=record, split_counts=contract["split_counts"],
                  recipe=asdict(recipe), windows_per_episode=windows_per_episode, seed=seed,
                  denoise_steps=denoise_steps, joint_names=list(JOINT_NAMES),
                  windows=windows, episodes=[dict(source=source, windows=indices)
                                             for source, indices in grouped.items()])
    _score(report, "errors", chunks["predicted_targets_rad"], chunks["teacher_targets_rad"])
    if bottle:
        report.update(kind="s2_bottle_joint72_30hz_heldout_open_loop_v1", frequency_hz=FPS,
                      collection=str(bottle_collection), joint_target="action/commanded",
                      action_space=ACTION_SPACE)
        chunks.update(predicted_actions_rad=np.stack(action_predictions),
                      teacher_actions_rad=np.stack(action_teachers))
        _score(report, "action_errors", chunks["predicted_actions_rad"], chunks["teacher_actions_rad"])
    if (_snapshot_hash(adapter) != adapter_hash or file_hash(manifest) != report["manifest_sha256"]
            or file_hash(stats) != report["stats_sha256"]):
        raise ValueError("Model snapshot or validation inputs changed during inference")
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "chunks.npz", **chunks)
    report["chunks_sha256"] = file_hash(output / "chunks.npz")
    write(output / "report.json", report)
    return report


def main() -> None:
    """Run real held-out open-loop inference without stepping the simulator."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "adapter", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--bottle-collection", type=Path, help="Reviewed 30 Hz bottle collection directory")
    for name in ("base", "manifest", "stats"):
        parser.add_argument("--" + name, type=Path, help="Defaults to the run config for bottle evaluation")
    parser.add_argument("--windows-per-episode", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--denoise-steps", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.bottle_collection is not None:
        config = OmegaConf.load(args.run / "config.yaml")
        args.base = args.base or Path(config.training.finetune_ckpt_path)
        args.manifest = args.manifest or Path(config.dataloader.manifest_path)
        args.stats = args.stats or Path(config.dataloader.stats_path)
    elif not (args.base and args.manifest and args.stats):
        parser.error("Legacy S2 evaluation requires --base, --manifest and --stats")
    result = evaluate(**vars(args))
    summary = dict(output=str(args.output), errors=result["errors"])
    if "action_errors" in result:
        for key in ("errors", "action_errors"):
            summary[key] = {name: value for name, value in result[key]["all"].items()
                            if isinstance(value, float)}
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
