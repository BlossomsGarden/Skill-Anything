"""Train a separate 72-channel S2 π0.5 LoRA from a verified campaign.

The action is ``[q_next_arm-q_anchor_arm, u_hand, u_arm-q_next_arm]``. Full scene
``qpos[72]`` is only a simulation/FK state, never an action label. Three RGB
cameras and a tiled tactile image condition the shared OpenPI image encoder.
"""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

from ego2skill.touchwam.action_contract import decode72
from ego2skill.touchwam.s2_campaign_gate import CampaignGateResult, verify_campaign
from ego2skill.touchwam.s2_pipeline100 import SOURCE_SHA256
from ego2skill.tools.io import read, write
from . import s2_fk, s2_input, s2_lora, s2_policy
from .s2_data import read_window
from .train import _resident_blocks


def _episodes(paths: list[Path], horizon: int) -> tuple[list[tuple[Path, int]], dict[str, str]]:
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Expected distinct nonempty S2 recording paths")
    coordinates = []
    hashes = {}
    for path in paths:
        with h5py.File(path, "r") as archive:
            count = len(archive["robot/qpos"])
        if count < max(33, horizon):
            raise ValueError(f"S2 episode shorter than action horizon: {path}")
        read_window(path, 0, horizon)
        read_window(path, count - horizon, horizon)
        coordinates.extend((path, start) for start in range(count - horizon + 1))
        digest = sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        hashes[str(path)] = digest.hexdigest()
    return coordinates, hashes


def _verified_campaign(root: Path, expected_source_sha256: str) -> CampaignGateResult:
    """Derive trainer inputs from the ledger and verify the entire campaign.

    Args:
        root: Completed S2 campaign directory containing inputs and stage state.
        expected_source_sha256: Independently pinned source asset digest.

    Returns:
        Verified, family-disjoint recordings and release provenance.

    Raises:
        ValueError: The campaign ledger or any source, review, recording, or
            tactile evidence fails the completed campaign gate.
    """
    root = root.expanduser().resolve(strict=True)
    state = read(root / "state.json")
    inputs = read(root / "inputs.json")
    try:
        stages = state["pretraining-gates"]["artifacts"]
        release = Path(state["dataset72"]["artifacts"]["manifest"]).parent
        selection = Path(state["selection"]["artifacts"]["scenarios"]).parent
        recordings = [Path(line) for line in Path(stages["recordings"]).read_text().splitlines()]
        audits = [Path(line) for line in Path(stages["audits"]).read_text().splitlines()]
        source = Path(inputs["source"])
    except (KeyError, TypeError) as exc:
        raise ValueError("Incomplete S2 campaign trainer input ledger") from exc
    return verify_campaign(root, release, selection, recordings, audits,
                           source=source, expected_source_sha256=expected_source_sha256)


def _fk(scene: Path | None, layout: Path | None, weight: float) -> tuple[s2_fk.BodyChain, ...]:
    if weight == 0:
        return ()
    if scene is None or layout is None:
        raise ValueError("Positive FK weight requires --scene and --layout")
    import mujoco

    robot = mujoco.MjModel.from_binary_path(str(scene))
    contract = read(layout)
    data = mujoco.MjData(robot)
    mujoco.mj_resetDataKeyframe(robot, data, robot.key("stand_start").id)
    chains = []
    names = ("left_hand_C_MC", "right_hand_C_MC") + tuple(
        f"{side}_{finger}_tip_site" for side in ("left", "right")
        for finger in ("thumb", "index", "middle", "ring", "pinky"))
    for body_name in names:
        s2_fk.verify_body(robot, contract, body_name, data.qpos)
        chains.append(s2_fk.from_mujoco(robot, contract, body_name))
    return tuple(chains)


def _batch_sharding(batch: dict, batched: object, replicated: object) -> dict:
    """Shard sample-leading leaves and replicate shared normalization vectors."""
    return {name: ({camera: batched for camera in value} if name == "images" else
                   replicated if name in ("action_center", "action_scale") else batched)
            for name, value in batch.items()}


def _save_state(output: Path, adapters: dict, optimizer_state: object, step: int,
                history: list[dict], tmp: Path) -> None:
    """Commit numbered weights, optimizer and history before moving the pointer."""
    import flax.serialization as serialization
    import jax

    state = jax.device_get(dict(adapters=adapters, optimizer=optimizer_state, step=step))
    with tempfile.TemporaryDirectory(dir=tmp) as staging_name:
        staging = Path(staging_name)
        weights = staging / f"adapters-{step}.msgpack"
        weights.write_bytes(serialization.to_bytes(state["adapters"]))
        weights.replace(output / weights.name)
        snapshot = staging / f"state-{step}.msgpack"
        snapshot.write_bytes(serialization.to_bytes(state))
        snapshot.replace(output / snapshot.name)
        saved_history = staging / f"history-{step}.json"
        write(saved_history, history)
        saved_history.replace(output / saved_history.name)
        pointer = staging / "checkpoint.json"
        write(pointer, dict(completed=step, state=snapshot.name, history=saved_history.name,
                            adapters=weights.name))
        pointer.replace(output / pointer.name)


def _progress(output: Path, completed: int, checkpointed: int,
              record: dict, tmp: Path) -> None:
    """Atomically publish live update count separately from durable resume state."""
    with tempfile.TemporaryDirectory(dir=tmp) as staging_name:
        staged = Path(staging_name) / "progress.json"
        write(staged, dict(completed=completed, checkpointed=checkpointed, latest=record))
        staged.replace(output / staged.name)


def _resume_state(output: Path, template: dict, steps: int) -> tuple[dict, object, int, list[dict]]:
    """Restore only the last fully committed optimizer snapshot."""
    import flax.serialization as serialization

    pointer = read(output / "checkpoint.json")
    start = pointer["completed"]
    if (type(start) is not int or not 0 < start <= steps or
            pointer != dict(completed=start, state=f"state-{start}.msgpack",
                            history=f"history-{start}.json", adapters=f"adapters-{start}.msgpack")):
        raise ValueError("Invalid S2 checkpoint pointer")
    restored = serialization.from_bytes(template, (output / pointer["state"]).read_bytes())
    history = read(output / pointer["history"])
    if restored["step"] != start or len(history) != start or history[-1]["step"] != start:
        raise ValueError("Incomplete S2 checkpoint history")
    return restored["adapters"], restored["optimizer"], start, history


def train(campaign_root: Path, checkpoint: Path, output: Path, prompt: str,
          steps: int, horizon: int, per_device_batch: int,
          learning_rate: float, rank: int, seed: int, fk_weight: float = 0.0,
          scene: Path | None = None, layout: Path | None = None, devices: int = 1,
          checkpoint_every: int = 0, gpu_resident: bool = False,
          resume: bool = False, expected_source_sha256: str = SOURCE_SHA256) -> None:
    """Fit LoRA on training episodes and evaluate one held-out S2 batch.

    Args:
        campaign_root: Completed, source-pinned 100-episode S2 campaign.
        checkpoint: Plain pretrained OpenPI π0.5 parameter directory.
        output: New run directory for stats, contract, adapters and metrics.
        prompt: Shared language instruction used in every window.
        steps: Number of Adam updates, at least one.
        horizon: Number of 20 Hz actions per chunk.
        per_device_batch: Distinct windows per GPU per update.
        learning_rate: Positive Adam learning rate.
        rank: Positive full-module LoRA base rank.
        seed: Sampling and initialization seed.
        fk_weight: Optional nonnegative palm position loss coefficient.
        scene: Matching compiled S2 MuJoCo scene for FK supervision.
        layout: Matching S2 layout.json for FK supervision.
        devices: Exact local GPU count, or one device.
        checkpoint_every: Updates between optimizer snapshots; zero disables
            intermediate snapshots. Set task-owned TMPDIR on output filesystem.
        gpu_resident: Disable OpenPI and XLA remat/offload on multi-GPU mesh.
        resume: Restore the last committed optimizer snapshot with strict
            configuration and recording content checks.
        expected_source_sha256: Independently pinned digest for the complete
            configured S2 source asset set.

    Raises:
        ValueError: Invalid data, checkpoint layout, loss or optimization state.
        FileNotFoundError: Required campaign or checkpoint inputs are missing.
        FileExistsError: The output path already exists without resume.
    """
    if (steps < 1 or horizon < 1 or type(per_device_batch) is not int
            or per_device_batch < 1 or rank < 1 or devices not in (1, 2, 4, 8)
            or checkpoint_every < 0 or (resume and not checkpoint_every)
            or (gpu_resident and devices == 1)
            or not np.isfinite(learning_rate) or learning_rate <= 0
            or not np.isfinite(fk_weight) or fk_weight < 0 or not prompt.strip()):
        raise ValueError("Invalid S2 training settings")
    tmp = Path(os.environ.get("TMPDIR", ""))
    if checkpoint_every and (not os.environ.get("TMPDIR") or not tmp.is_dir()):
        raise ValueError("Set TMPDIR to a task-owned directory for S2 snapshots")
    campaign_root = campaign_root.expanduser().resolve(strict=True)
    campaign = _verified_campaign(campaign_root, expected_source_sha256)
    train_paths = list(campaign.train_recordings)
    validation_paths = list(campaign.validation_recordings)
    if set(train_paths) & set(validation_paths):
        raise ValueError("Training and validation recordings overlap")
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    if output.exists() and not resume:
        raise FileExistsError(output)
    if resume and (not (output / "checkpoint.json").is_file() or (output / "fit.json").exists()):
        raise ValueError("Expected unfinished S2 run with a committed snapshot")
    if checkpoint_every and output.parent.stat().st_dev != tmp.stat().st_dev:
        raise ValueError("TMPDIR and S2 output must share a filesystem")
    coordinates, train_hashes = _episodes(train_paths, horizon)
    held_out, validation_hashes = _episodes(validation_paths, horizon)
    if (len(set(train_hashes.values())) != len(train_hashes)
            or len(set(validation_hashes.values())) != len(validation_hashes)
            or set(train_hashes.values()) & set(validation_hashes.values())):
        raise ValueError("Repeated S2 episode content or training/validation leakage")
    global_batch = devices * per_device_batch
    if global_batch > len(coordinates):
        raise ValueError("S2 global batch exceeds distinct training windows")
    statistics = s2_input.fit_statistics(train_paths, horizon)
    chains = _fk(scene, layout, fk_weight)

    import flax.serialization as serialization
    import jax
    import jax.numpy as jnp
    import optax
    from openpi.models import model
    from openpi.training import sharding

    if gpu_resident:
        jax.config.update("jax_compiler_enable_remat_pass", False)
    mesh = None
    replicated = None
    batched = None
    if devices > 1:
        if (jax.process_count() != 1 or jax.device_count() != devices
                or any(device.platform != "gpu" for device in jax.devices())):
            raise ValueError(f"Expected exactly {devices} local GPUs, got {jax.devices()}")
        mesh = sharding.make_mesh(1)
        replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        batched = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.BATCH_AXIS))
        print("S2 devices:", jax.devices(), "global batch:", global_batch,
              "per device:", per_device_batch, flush=True)

    base = s2_lora.expand_actions(model.restore_params(checkpoint, dtype=jnp.bfloat16,
                                                       sharding=replicated))
    key, adapter_key = jax.random.split(jax.random.key(seed))
    adapters = s2_lora.init_adapters(base, adapter_key, rank=rank)
    coverage = s2_lora.coverage(base, adapters)
    if coverage["target_count"] != 25 or coverage["layer_count"] != 385:
        raise ValueError("Unexpected π0.5 full-module LoRA coverage")
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate))
    optimizer_state = optimizer.init(adapters)
    config = dict(schema=statistics["schema"], checkpoint=str(checkpoint.resolve()),
                  campaign_root=str(campaign_root), source_sha256=campaign.source_sha256,
                  campaign_manifest=str(campaign.manifest),
                  campaign_manifest_sha256=sha256(campaign.manifest.read_bytes()).hexdigest(),
                  campaign_stats_sha256=sha256(campaign.stats.read_bytes()).hexdigest(),
                  train_recordings=train_hashes, validation_recordings=validation_hashes,
                  prompt=prompt, steps=steps, horizon=horizon, devices=devices,
                  per_device_batch=per_device_batch, global_batch=global_batch,
                  checkpoint_every=checkpoint_every, gpu_resident=gpu_resident,
                  cpu_offload=not gpu_resident, gradient_checkpointing=not gpu_resident,
                  compiler_remat=not gpu_resident, learning_rate=learning_rate,
                  rank=rank, seed=seed, fk_weight=fk_weight,
                  scene=str(scene.resolve()) if scene else None,
                  layout=str(layout.resolve()) if layout else None,
                  image_keys=list(s2_policy.IMAGE_KEYS), coverage=coverage)
    start = 0
    history = []
    if resume:
        if config != read(output / "config.json") or statistics != read(output / "statistics.json"):
            raise ValueError("Cannot resume with changed S2 configuration or data")
        adapters, optimizer_state, start, history = _resume_state(
            output, dict(adapters=adapters, optimizer=optimizer_state, step=0), steps)
    else:
        output.mkdir(parents=True, exist_ok=False)
        write(output / "config.json", config)
        write(output / "statistics.json", statistics)
    if mesh is not None:
        adapters, optimizer_state = jax.device_put((adapters, optimizer_state), replicated)
    if gpu_resident and any(leaf.sharding.memory_kind != "device"
                            for leaf in jax.tree.leaves((base, adapters, optimizer_state))):
        raise RuntimeError("Expected GPU-resident S2 parameters and optimizer")

    def objective(weights: dict, factors: dict, batch: dict, noise_key: jax.Array):
        return s2_policy.loss(weights, factors, batch, noise_key, chains, fk_weight)

    def update(weights: dict, factors: dict, state: object, batch: dict, noise_key: jax.Array):
        (value, metrics), gradient = jax.value_and_grad(objective, argnums=1, has_aux=True)(
            weights, factors, batch, noise_key)
        changes, next_state = optimizer.update(gradient, state, factors)
        return (optax.apply_updates(factors, changes), next_state,
                dict(**metrics, loss=value, gradient=optax.global_norm(gradient),
                     adapter_update=optax.global_norm(changes)))

    update_step = jax.jit(update)
    resume_start = start
    checkpointed = start
    generator = np.random.default_rng(seed)
    initial_batch = None
    initial_anchors = None
    for step in range(steps):
        indices = generator.choice(len(coordinates), global_batch, replace=False)
        key, noise_key = jax.random.split(key)
        if step < start:
            continue
        windows = [read_window(*coordinates[int(index)], horizon) for index in indices]
        batch = s2_input.prepare_batch(windows, statistics, prompt)
        if initial_batch is None:
            initial_batch = s2_input.prepare_batch(windows[:1], statistics, prompt)
            initial_anchors = windows[0].state[None]
        if mesh is not None:
            shardings = _batch_sharding(batch, batched, replicated)
            batch = jax.device_put(batch, shardings)
            noise_key = jax.device_put(noise_key, replicated)
            if step == resume_start:
                print("S2 image shards:", [(str(item.device), item.data.shape)
                      for item in batch["images"][s2_policy.IMAGE_KEYS[0]].addressable_shards], flush=True)
                with sharding.set_mesh(mesh):
                    parallel = jax.jit(update, in_shardings=(replicated, replicated, replicated,
                                                            shardings, replicated),
                                       out_shardings=(replicated, replicated, replicated))
                    if gpu_resident:
                        with _resident_blocks():
                            lowered = parallel.lower(base, adapters, optimizer_state, batch, noise_key)
                        print("S2 GPU resident: offload and OpenPI/XLA remat disabled", flush=True)
                    else:
                        lowered = parallel.lower(base, adapters, optimizer_state, batch, noise_key)
                    update_step = lowered.compile()
                print("S2 compiled update:", update_step.memory_analysis(), flush=True)
        adapters, optimizer_state, metrics = update_step(
            base, adapters, optimizer_state, batch, noise_key)
        record = dict(step=step + 1, **{name: float(item) for name, item in metrics.items()})
        if not np.isfinite(list(record.values())).all() or (step == 0 and record["adapter_update"] <= 0):
            raise FloatingPointError(f"Invalid S2 update: {record}")
        if mesh is not None and step == resume_start:
            if not all(leaf.is_fully_replicated for leaf in
                       jax.tree.leaves((adapters, optimizer_state, metrics))):
                raise RuntimeError("Expected replicated S2 optimizer outputs")
            print("S2 first update peak bytes:",
                  [device.memory_stats().get("peak_bytes_in_use") for device in jax.devices()], flush=True)
        history.append(record)
        print(record, flush=True)
        _progress(output, step + 1, checkpointed, record,
                  tmp if checkpoint_every else output)
        if checkpoint_every and ((step + 1) % checkpoint_every == 0 or step + 1 == steps):
            _save_state(output, adapters, optimizer_state, step + 1, history, tmp)
            checkpointed = step + 1
            _progress(output, step + 1, checkpointed, record, tmp)

    if mesh is not None:
        base, adapters = jax.tree.map(lambda value: value.addressable_data(0), (base, adapters))
        del optimizer_state, update_step

    if initial_batch is None:
        first = read_window(*coordinates[0], horizon)
        initial_batch = s2_input.prepare_batch([first], statistics, prompt)
        initial_anchors = first.state[None]
    validation = s2_input.prepare_batch([read_window(*held_out[0], horizon)], statistics, prompt)
    key, validation_key, sample_key = jax.random.split(key, 3)
    validation_loss, validation_metrics = s2_policy.loss(
        base, adapters, validation, validation_key, chains, fk_weight)
    prediction = s2_policy.sample(base, adapters, initial_batch, sample_key, horizon)
    if (not np.isfinite(float(validation_loss)) or prediction.shape != (1, horizon, 72)
            or not np.isfinite(np.asarray(prediction)).all()):
        raise FloatingPointError("Invalid held-out S2 loss or sampled action shape")
    action_stats = statistics["action"]
    physical = (np.asarray(prediction) * np.asarray(action_stats["scale"])
                + np.asarray(action_stats["center"]))
    commands = decode72(initial_anchors, physical)
    if commands.shape != (1, horizon, 58) or not np.isfinite(commands).all():
        raise FloatingPointError("Invalid shared-contract S2 decoded command")
    if not any(np.any(np.asarray(factors["b"]) != 0) for factors in adapters.values()):
        raise FloatingPointError("S2 LoRA B factors did not update")

    weights = output / "adapters.msgpack"
    with tempfile.TemporaryDirectory(dir=tmp if checkpoint_every else output) as staging_name:
        staged = Path(staging_name) / weights.name
        staged.write_bytes(serialization.to_bytes(jax.device_get(adapters)))
        staged.replace(weights)
    np.save(output / "first_sample_commands_rad.npy", commands)
    restored = serialization.from_bytes(jax.device_get(adapters), weights.read_bytes())
    for original, reloaded in zip(jax.tree.leaves(adapters), jax.tree.leaves(restored), strict=True):
        if not np.array_equal(original, reloaded):
            raise ValueError("Reloaded S2 adapter differs from fitted factors")
    write(output / "fit.json", dict(history=history, held_out_loss=float(validation_loss),
                                    held_out_metrics={name: float(value) for name, value in validation_metrics.items()},
                                    training_windows=len(coordinates), validation_windows=len(held_out),
                                    sampled_shape=list(prediction.shape), reloaded=True,
                                    closed_loop_verified=False))


def main() -> None:
    """Parse the S2 CLI and gate the complete campaign before training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--expected-source-sha256", default=SOURCE_SHA256)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--per-device-batch", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--gpu-resident", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fk-weight", type=float, default=0.0)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--layout", type=Path)
    args = parser.parse_args()
    train(args.campaign_root, args.checkpoint, args.output, args.prompt,
          args.steps, args.horizon, args.per_device_batch,
          args.learning_rate, args.rank, args.seed, args.fk_weight,
          args.scene, args.layout, args.devices, args.checkpoint_every,
          args.gpu_resident, args.resume, args.expected_source_sha256)


if __name__ == "__main__":
    main()
