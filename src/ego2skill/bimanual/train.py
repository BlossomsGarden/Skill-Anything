"""Fit full-module π0.5 LoRA and a force head on accepted bimanual trials."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile

import numpy as np

from ego2skill.bimanual.dataset import decode_action_chunk, input_hashes, load_demo, prepare, prepare_many
from ego2skill.tools.io import read, write


@contextmanager
def _resident_blocks() -> Iterator[None]:
    """Bypass only OpenPI's two remat wrappers during single-process JAX tracing."""
    from openpi.models import gemma, siglip

    seen = set()

    class ResidentLinen:
        def __init__(self, linen, expected):
            self.linen = linen
            self.expected = expected

        def __getattr__(self, name):
            return getattr(self.linen, name)

        def remat(self, block, **options):
            if block is not self.expected:
                raise RuntimeError(f"Unexpected OpenPI remat target: {block}")
            seen.add(block)
            return block

    original = gemma.nn, siglip.nn
    try:
        gemma.nn = ResidentLinen(gemma.nn, gemma.Block)
        siglip.nn = ResidentLinen(siglip.nn, siglip.Encoder1DBlock)
        yield
        if seen != {gemma.Block, siglip.Encoder1DBlock}:
            raise RuntimeError("OpenPI changed: could not verify both checkpoint bypasses")
    finally:
        gemma.nn, siglip.nn = original


def _save_state(output: Path, trainable: dict, optimizer_state: tuple, step: int,
                history: list[dict]) -> None:
    import flax.serialization as serialization
    import jax

    state = jax.device_get(dict(trainable=trainable, optimizer=optimizer_state, step=step))
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as staging:
        weights = Path(staging) / f"trainable-{step}.msgpack"
        weights.write_bytes(serialization.to_bytes(state["trainable"]))
        weights.replace(output / weights.name)
        staged = Path(staging) / "training_state.msgpack"
        staged.write_bytes(serialization.to_bytes(state))
        staged.replace(output / staged.name)
    write(output / "progress.json", dict(completed=step, latest=history[-1]))


def _window_batches(size: int, batch_size: int, seed: int, steps: int) -> Iterator[list[int]]:
    generator = np.random.default_rng(seed)
    if batch_size == 1:
        for _ in range(steps):
            yield [int(generator.integers(size))]
        return
    order = np.empty(0, dtype=np.int64)
    for _ in range(steps):
        if len(order) < batch_size:
            fresh = generator.permutation(size)
            if len(order):
                common = np.isin(fresh, order)
                fresh = np.concatenate((fresh[~common], fresh[common]))
            order = np.concatenate((order, fresh))
        yield order[:batch_size].tolist()
        order = order[batch_size:]


def _manifest_trials(manifest: Path, trial: Path, images: Path) -> list[Path]:
    """Read an ordered 50-trial manifest bound to the explicit preflight view.

    Args:
        manifest: JSON file containing only a ``trials`` array of absolute paths.
        trial: First trial, also supplied through the legacy interface.
        images: Canonical render of the first trial.

    Returns:
        Manifest paths in training order, with the first path canonicalized.

    Raises:
        ValueError: Malformed manifest, duplicate trials or mismatched first view.
    """
    contents = read(manifest)
    if not isinstance(contents, dict) or set(contents) != {"trials"}:
        raise ValueError("Expected a manifest with only a trials array")
    entries = contents["trials"]
    if (not isinstance(entries, list) or len(entries) != 50
            or any(not isinstance(entry, str) or not Path(entry).is_absolute() for entry in entries)):
        raise ValueError("Expected exactly 50 absolute trial paths")
    trials = [Path(entry).resolve(strict=True) for entry in entries]
    if len(set(trials)) != 50 or trials[0] != trial.resolve(strict=True):
        raise ValueError("Manifest trials must be distinct and start with --trial")
    if images.resolve(strict=True) != trials[0] / "train_view/images.npz":
        raise ValueError("--images must be the first trial's canonical render")
    return trials


def adapter_updates(adapters: dict, coverage: dict) -> dict:
    """Count scan layers whose initially zero LoRA B factor changed.

    Args:
        adapters: Reloaded adapter tree from a completed optimization run.
        coverage: Projection shapes and layer counts from the frozen base.

    Returns:
        Per-target update evidence and aggregate counts, not task accuracy.
    """
    counts = {}
    for target in coverage["targets"]:
        name = target["key"]
        factors = np.asarray(adapters[name]["b"]).reshape(target["layers"], -1)
        if not np.isfinite(factors).all():
            raise FloatingPointError(f"Nonfinite B factor in {name}")
        counts[name] = int(np.count_nonzero(np.any(factors != 0, axis=1)))
    return dict(updated_projections=sum(counts.values()), projection_count=coverage["layer_count"],
                updated_layers_by_target=counts)


def train(trial: Path, images: Path, checkpoint: Path, output: Path, steps: int,
          prompt: str, horizon: int, seed: int, learning_rate: float, force_weight: float,
          devices: int = 1, checkpoint_every: int = 0, resume: bool = False,
          manifest: Path | None = None, per_device_batch: int = 1,
          gpu_resident: bool = False, hand_motion_weight: float = 0.0,
          accumulate: int = 1) -> None:
    """Optimize adapters only, reload the saved update and sample an in-demo chunk.

    Args:
        trial: Directory of the accepted joint-driven rollout.
        images: Aligned images.npz rendered from the same rollout.
        checkpoint: OpenPI π0.5 base params directory.
        output: Run directory. Contains no copy of the frozen weights.
        steps: Total number of optimizer updates including any resumed steps.
        prompt: Instruction text concatenated with the current state.
        horizon: Future commands per chunk.
        seed: Random seed for initialization, data order, noise and sampling.
        learning_rate: Positive Adam learning rate.
        force_weight: Positive coefficient of the auxiliary normal-load loss.
        devices: Number of visible GPUs. Two, four or eight devices use a
            sharded global batch and a single mean loss before clipping and Adam.
        checkpoint_every: Interval for numbered LoRA and force-head weights plus
            rolling optimizer state. Zero disables intermediate saves. TMPDIR
            must be on the output filesystem.
        resume: Restore the last completed checkpoint with the same configuration.
        hand_motion_weight: Nonnegative coefficient for normalized finger motion error.
        gpu_resident: Require multi-GPU device memory and disable OpenPI and
            compiler rematerialization for this dedicated training process.
        manifest: Optional JSON manifest with 50 ordered, absolute trial paths.
            The explicit trial and images identify its first preflight sample.
        per_device_batch: Windows per device in each forward/backward pass.
        accumulate: Number of distinct batches whose gradients are averaged
            before one clipping and Adam update. Checkpoints count updates.

    Raises:
        ValueError: Invalid data, training configuration or adapter coverage.
        FloatingPointError: Invalid loss, gradient or generated actions.
    """
    if steps < 1 or not 0 < learning_rate < np.inf or not 0 < force_weight < np.inf:
        raise ValueError("Expected positive finite training settings")
    if not 0 <= hand_motion_weight < np.inf:
        raise ValueError("Invalid hand motion weight")
    trials = _manifest_trials(manifest, trial, images) if manifest is not None else None
    sources = input_hashes(trial, images)
    demo = load_demo(trial, images)
    if (devices not in (1, 2, 4, 8) or type(per_device_batch) is not int
            or per_device_batch < 1 or checkpoint_every < 0 or (resume and not checkpoint_every)):
        raise ValueError("Invalid device count or checkpoint interval")
    if type(accumulate) is not int or accumulate < 1:
        raise ValueError("Expected a positive accumulation count")
    pass_batch = devices * per_device_batch
    global_batch = pass_batch * accumulate
    if checkpoint_every and (not os.environ.get("TMPDIR") or not Path(os.environ["TMPDIR"]).is_dir()):
        raise ValueError("Set TMPDIR to a task-owned directory for rolling checkpoints")
    if output.exists() and not resume:
        raise FileExistsError(output)
    if resume and ((output / "fit.json").exists() or not (output / "training_state.msgpack").is_file()):
        raise ValueError("Expected an unfinished run with a saved training state")
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)

    import flax.serialization as serialization
    import jax
    import jax.numpy as jnp
    import optax
    from openpi.models import model
    from openpi.training import sharding

    from ego2skill.bimanual import lora, policy

    if gpu_resident:
        if devices == 1:
            raise ValueError("GPU-resident training requires the multi-GPU mesh")
        jax.config.update("jax_compiler_enable_remat_pass", False)

    windows, spec = (prepare_many(trials, prompt, horizon) if trials is not None
                     else prepare(demo, prompt, horizon))
    if global_batch > len(windows["state"]):
        raise ValueError("Need at least one distinct window per global batch position")
    if trials is not None and (spec["trials"] != [str(path) for path in trials]
                               or spec["trial_sources"][0] != sources):
        raise ValueError("Prepared trials differ from the explicit preflight input")
    replicated = None
    batched = None
    mesh = None
    if devices > 1:
        if (jax.process_count() != 1 or jax.device_count() != devices
                or any(device.platform != "gpu" for device in jax.devices())):
            raise ValueError(f"Expected exactly {devices} local GPUs, got {jax.devices()}")
        mesh = sharding.make_mesh(1)
        replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        axes = (None, sharding.BATCH_AXIS) if accumulate > 1 else (sharding.BATCH_AXIS,)
        batched = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*axes))
        print("Training devices:", jax.devices(), "global batch:", global_batch,
              "per device:", per_device_batch, "accumulate:", accumulate,
              "allocator limits:", [device.memory_stats()["bytes_limit"] for device in jax.devices()],
              flush=True)
    base = lora.expand_actions(model.restore_params(checkpoint, dtype=jnp.bfloat16, sharding=replicated))
    key, adapter_key, head_key = jax.random.split(jax.random.key(seed), 3)
    adapters = lora.init_adapters(base, adapter_key)
    coverage = lora.coverage(base, adapters)
    if coverage["target_count"] != 25 or coverage["layer_count"] != 385:
        raise ValueError("Unexpected π0.5 projection coverage")
    trainable = dict(adapters=adapters, head=policy.init_head(head_key))
    optimizer = optax.chain(optax.clip_by_global_norm(1.), optax.adam(learning_rate))
    opt_state = optimizer.init(trainable)
    config = dict(**spec, trial=str(trial.resolve()), base=str(checkpoint.resolve()),
                  learning_rate=learning_rate, seed=seed, steps=steps, devices=devices,
                  force_weight=force_weight, coverage=coverage, sources=sources,
                  checkpoint_every=checkpoint_every)
    if hand_motion_weight:
        config["hand_motion_weight"] = hand_motion_weight
    if per_device_batch != 1:
        config["per_device_batch"] = per_device_batch
    if accumulate > 1:
        config.update(accumulate=accumulate, effective_batch=global_batch)
    if gpu_resident:
        config.update(cpu_offload=False, gradient_checkpointing=False, compiler_remat=False)
    start = 0
    history = []
    if resume:
        if config != read(output / "config.json"):
            raise ValueError("Cannot resume with a different training contract")
        template = dict(trainable=trainable, optimizer=opt_state, step=0)
        restored = serialization.from_bytes(template, (output / "training_state.msgpack").read_bytes())
        trainable, opt_state, start = restored["trainable"], restored["optimizer"], restored["step"]
        if not 0 < start <= steps:
            raise ValueError("Invalid resume step")
        history = read(output / f"history-{start}.json")
        if len(history) != start or history[-1]["step"] != start:
            raise ValueError("Incomplete checkpoint history")
        del template, restored
    else:
        output.mkdir(parents=True, exist_ok=False)
        write(output / "config.json", config)
    if replicated is not None:
        trainable, opt_state = jax.device_put((trainable, opt_state), replicated)
    if gpu_resident and any(leaf.sharding.memory_kind != "device"
                            for leaf in jax.tree.leaves((base, trainable, opt_state))):
        raise RuntimeError("Expected GPU-resident parameters and optimizer state")

    def update(frozen, params, state, batch, noise_key):
        grad_fn = jax.value_and_grad(policy.loss, argnums=(1, 2), has_aux=True)

        def gradients(samples, rng):
            (loss, metrics), (factors, head) = grad_fn(
                frozen, params["adapters"], params["head"], samples, rng, force_weight,
                hand_motion_weight)
            return dict(adapters=factors, head=head), dict(**metrics, total=loss)

        if accumulate == 1:
            grads, metrics = gradients(batch, noise_key)
        else:
            keys = jax.random.split(noise_key, accumulate)

            def add_batch(total, inputs):
                current, scores = gradients(*inputs)
                return jax.tree.map(jnp.add, total, current), scores

            zeros = jax.tree.map(jnp.zeros_like, params)
            sums, scores = jax.lax.scan(add_batch, zeros, (batch, keys))
            grads = jax.tree.map(lambda value: value / accumulate, sums)
            metrics = jax.tree.map(jnp.mean, scores)
        delta, next_state = optimizer.update(grads, state, params)
        metrics = dict(**metrics, gradient=optax.global_norm(grads),
                       head_gradient=optax.global_norm(grads["head"]),
                       adapter_update=optax.global_norm(delta["adapters"]))
        return optax.apply_updates(params, delta), next_state, metrics

    update_step = jax.jit(update)
    batches = _window_batches(len(windows["state"]), global_batch, seed, steps)
    for step, indices in enumerate(batches):
        key, noise_key = jax.random.split(key)
        if step < start:
            continue
        batch = {name: value[indices] for name, value in windows.items()}
        if accumulate > 1:
            batch = {name: value.reshape(accumulate, pass_batch, *value.shape[1:])
                     for name, value in batch.items()}
        if mesh is not None:
            batch = jax.device_put(batch, batched)
            noise_key = jax.device_put(noise_key, replicated)
            if step == start:
                print("Image shards:", [(str(item.device), item.data.shape)
                                        for item in batch["image"].addressable_shards], flush=True)
                with sharding.set_mesh(mesh):
                    parallel = jax.jit(update, in_shardings=(replicated, replicated, replicated,
                                                            batched, replicated),
                                       out_shardings=(replicated, replicated, replicated))
                    if gpu_resident:
                        with _resident_blocks():
                            lowered = parallel.lower(base, trainable, opt_state, batch, noise_key)
                        print("GPU resident: CPU offload, Gemma/SigLIP remat and XLA remat disabled",
                              flush=True)
                    else:
                        lowered = parallel.lower(base, trainable, opt_state, batch, noise_key)
                    update_step = lowered.compile()
                print("Compiled update:", update_step.memory_analysis(), flush=True)
        trainable, opt_state, metrics = update_step(base, trainable, opt_state, batch, noise_key)
        record = {name: float(value) for name, value in metrics.items()}
        if mesh is not None and step == start:
            if not all(leaf.is_fully_replicated for leaf in jax.tree.leaves((trainable, opt_state, metrics))):
                raise RuntimeError("Expected replicated optimizer outputs")
            print("First update peak bytes:",
                  [device.memory_stats().get("peak_bytes_in_use") for device in jax.devices()], flush=True)
        if not np.isfinite(list(record.values())).all():
            raise FloatingPointError(f"Invalid update at {step}: {record}")
        if step == 0 and (record["adapter_update"] <= 0 or record["head_gradient"] <= 0):
            raise FloatingPointError("Missing adapter or force head update")
        history.append(dict(step=step + 1, window=indices[0] if global_batch == 1 else indices, **record))
        print(history[-1], flush=True)
        if checkpoint_every and ((step + 1) % checkpoint_every == 0 or step + 1 == steps):
            write(output / f"history-{step + 1}.json", history)
            _save_state(output, trainable, opt_state, step + 1, history)
    if mesh is not None:
        base, trainable = jax.tree.map(lambda value: value.addressable_data(0), (base, trainable))
        del opt_state, update_step

    weights = output / "trainable.msgpack"
    weights.write_bytes(serialization.to_bytes(trainable))
    restored = serialization.from_bytes(trainable, weights.read_bytes())
    for saved, loaded in zip(jax.tree.leaves(trainable), jax.tree.leaves(restored), strict=True):
        if not np.array_equal(saved, loaded) or not np.isfinite(loaded).all():
            raise ValueError("Failed adapter checkpoint round trip")
    write(output / "adapter_updates.json", adapter_updates(restored["adapters"], coverage))
    sampling_device = jax.local_devices()[0]
    base = jax.device_put(base, sampling_device)
    adapters = jax.device_put(adapters, sampling_device)
    fitted_adapters = jax.device_put(trainable["adapters"], sampling_device)
    reloaded_adapters = jax.device_put(restored["adapters"], sampling_device)
    observation = jax.device_put(
        {name: windows[name][:1] for name in ("image", "state", "tokens", "token_mask")},
        sampling_device)
    key = jax.device_put(key, sampling_device)
    generate = jax.jit(policy.sample, static_argnames=("horizon", "num_steps"), device=sampling_device)
    baseline = np.asarray(generate(base, adapters, observation, key, horizon=horizon))
    fitted = np.asarray(generate(base, fitted_adapters, observation, key, horizon=horizon))
    sampled = np.asarray(generate(base, reloaded_adapters, observation, key, horizon=horizon))
    if not np.array_equal(fitted, sampled):
        raise ValueError("Reloaded policy changed the fixed-noise prediction")
    if not np.isfinite(baseline).all() or np.array_equal(baseline, sampled):
        raise ValueError("Missing effective change from the zero-update policy")
    if sampled.shape != (1, horizon, 54):
        raise ValueError(f"Unexpected sampled action shape: {sampled.shape}")
    action_scale = np.asarray(spec["action_scale"])
    action_center = np.asarray(spec["action_center"])
    original_targets = baseline[0] * action_scale + action_center
    predicted_targets = sampled[0] * action_scale + action_center
    original = decode_action_chunk(original_targets, demo.state[0])
    predicted = decode_action_chunk(predicted_targets, demo.state[0])
    if not np.isfinite(predicted).all():
        raise FloatingPointError("Invalid in-sample prediction")
    np.save(output / "first_chunk_targets_rad.npy", predicted_targets)
    np.save(output / "baseline_targets_rad.npy", original_targets)
    np.save(output / "first_chunk_rad.npy", predicted)
    np.save(output / "baseline_chunk_rad.npy", original)
    fit_report = dict(history=history, reloaded=True, windows=len(windows["state"]),
                      reload_max_error=float(np.abs(fitted - sampled).max()),
                      mean_change_rad=float(np.abs(predicted - original).mean()),
                      baseline_mae_rad=float(np.abs(original - demo.action[:horizon]).mean()),
                      first_chunk_mae_rad=float(np.abs(predicted - demo.action[:horizon]).mean()),
                      closed_loop_verified=False)
    if checkpoint_every:
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as staging:
            staged = Path(staging) / "fit.json"
            write(staged, fit_report)
            staged.replace(output / staged.name)
    else:
        write(output / "fit.json", fit_report)


def main() -> None:
    """Run one explicit fit, never substituting an unverified demonstration."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trial", "images", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--prompt", default="Fold the laptop stand with both hands.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--force-weight", type=float, default=0.1)
    parser.add_argument("--hand-motion-weight", type=float, default=0.0)
    parser.add_argument("--devices", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--per-device-batch", type=int, default=1)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gpu-resident", action="store_true",
                        help="Disable OpenPI and XLA rematerialization on a GPU mesh")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
