"""Sample and assess a completed 50-trial π0.5 fit in separate environments.

Each selected observation is sampled independently with the reloaded LoRA
weights. The robot is never stepped and predictions are never fed back as
future observations. Reports and sampled commands go to a new directory,
leaving the fit and reviewed trials untouched.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ego2skill.bimanual.dataset import (
    ACTION_ENCODING, ARM_INDICES, HAND_INDICES, decode_action_chunk, input_hashes, load_demo,
)
from ego2skill.tools.io import read, write


def _hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_tree(directory: Path) -> str:
    """Fingerprint checkpoint filenames and bytes without loading them at once."""
    digest = sha256()
    files = sorted(directory.rglob("*"))
    if not files or any(path.is_symlink() for path in files):
        raise ValueError(f"Expected a nonempty checkpoint without symlinks: {directory}")
    for path in files:
        if path.is_file():
            digest.update(path.relative_to(directory).as_posix().encode())
            digest.update(b"\0")
            digest.update(bytes.fromhex(_hash_file(path)))
    return digest.hexdigest()


def _contract(fit: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Check the completed campaign contract and its decoding statistics.

    Args:
        fit: Completed 50-trial, 10,000-update training directory.

    Returns:
        Training configuration and float32 state/action normalization arrays.

    Raises:
        ValueError: The fit, source list, action layout or statistics are invalid.
    """
    config = read(fit / "config.json")
    result = read(fit / "fit.json")
    trials = config.get("trials")
    sources = config.get("trial_sources")
    counts = config.get("window_counts")
    steps = config.get("steps")
    history = result.get("history")
    if (not isinstance(trials, list) or len(trials) != 50
            or not isinstance(sources, list) or len(sources) != 50
            or not isinstance(counts, list) or len(counts) != 50
            or any(not isinstance(item, dict) for item in sources)
            or any(type(item) is not int or item < 1 for item in counts)
            or any(not isinstance(item, str) or not Path(item).is_absolute() for item in trials)
            or len({str(Path(item).resolve()) for item in trials}) != 50
            or config.get("trial") != trials[0] or config.get("sources") != sources[0]
            or steps != 10000 or result.get("reloaded") is not True
            or not isinstance(history, list) or len(history) != steps
            or any(not isinstance(record, dict) or record.get("step") != index
                   for index, record in enumerate(history, start=1))
            or result.get("windows") != sum(counts)):
        raise ValueError("Expected a completed, ordered 50-trial, 10k-update fit")
    if (config.get("action_encoding") != ACTION_ENCODING
            or config.get("arm_indices") != ARM_INDICES.tolist()
            or config.get("hand_indices") != HAND_INDICES.tolist()
            or not isinstance(config.get("joint_names"), list)
            or len(config["joint_names"]) != 54
            or type(config.get("horizon")) is not int or config["horizon"] < 1
            or config.get("token_length") != 256
            or not isinstance(config.get("prompt"), str) or not config["prompt"].strip()):
        raise ValueError("Unsupported action, actuator or prompt contract")
    statistics = {}
    for name in ("state_center", "state_scale", "action_center", "action_scale"):
        values = np.asarray(config[name], dtype=np.float32)
        if values.shape != (54,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid fit statistic: {name}")
        if name.endswith("scale") and np.any(values <= 0):
            raise ValueError(f"Nonpositive fit statistic: {name}")
        statistics[name] = values
    return config, statistics


def _indices(config: dict, requested: list[int] | None, windows_per_trial: int) -> list[int]:
    """Select distinct demonstrations spanning the published training order."""
    selected = requested if requested is not None else list(range(50))
    if (not isinstance(selected, list) or len(selected) < 2
            or any(type(index) is not int for index in selected)
            or len(set(selected)) != len(selected)
            or any(index < 0 or index >= len(config["trials"]) for index in selected)
            or type(windows_per_trial) is not int or windows_per_trial < 2):
        raise ValueError("Select at least two distinct trials and two windows per trial")
    return selected


def _errors(predicted: np.ndarray, teacher: np.ndarray) -> dict:
    """Summarize absolute command error in radians over all selected endpoints."""
    differences = np.abs(predicted - teacher)
    return {
        label: dict(mae_rad=float(values.mean()), rmse_rad=float(np.sqrt(np.mean(values**2))),
                    p95_rad=float(np.percentile(values, 95)), max_rad=float(values.max()),
                    first_step_mae_rad=float(values[..., 0, :].mean()),
                    last_step_mae_rad=float(values[..., -1, :].mean()),
                    mae_by_step_rad=values.reshape(-1, values.shape[-2], values.shape[-1])
                    .mean(axis=(0, 2)).tolist())
        for label, values in (("all", differences), ("arms", differences[..., ARM_INDICES]),
                              ("hands", differences[..., HAND_INDICES]))
    }


def _safety(reports: list[dict]) -> dict:
    """Aggregate independent position and command-slew checks across windows."""
    return dict(passed=all(item["passed"] for item in reports),
                failed_windows=sum(not item["passed"] for item in reports),
                position_violation_count=sum(item["position_violation_count"] for item in reports),
                slew_violation_count=sum(item["slew_violation_count"] for item in reports),
                largest_position_excess_rad=max(item["largest_position_excess_rad"] for item in reports),
                largest_slew_ratio=max(item["largest_slew_ratio"] for item in reports))


def sample_fit(fit: Path, output: Path, trial_indices: list[int] | None = None,
               windows_per_trial: int = 5, seed: int = 42, num_steps: int = 10) -> dict:
    """Sample a trained policy independently at recorded teacher observations.

    Args:
        fit: Completed 50-trial training directory with config and weights.
        output: New directory, separate from the fit and all source trials.
        trial_indices: At least two zero-based indices in the recorded trial order;
            defaults to all 50 demonstrations.
        windows_per_trial: At least two evenly spaced chunk starts per trial.
        seed: Noise seed folded with each trial index and window start.
        num_steps: Positive Euler sampling steps, ten as during training.

    Returns:
        Sampling provenance and selected window coordinates. The independent
        ``assess`` stage computes error and safety metrics from saved chunks.

    Raises:
        ValueError: Incomplete fit, changed sources, incompatible weights or
            sampling settings, or insufficient windows.
        FileExistsError: The output already exists or overlaps source data.
    """
    import flax.serialization as serialization
    import jax
    import jax.numpy as jnp
    from openpi.models import model
    from openpi.models.tokenizer import PaligemmaTokenizer

    from ego2skill.bimanual import lora, policy

    fit = fit.resolve(strict=True)
    config, statistics = _contract(fit)
    selected = _indices(config, trial_indices, windows_per_trial)
    if type(seed) is not int or seed < 0 or type(num_steps) is not int or num_steps < 1:
        raise ValueError("Expected a nonnegative seed and positive sampling step count")
    if output.is_symlink():
        raise FileExistsError(f"Evaluation output is a symlink: {output}")
    output = output.resolve()
    if (output.exists() or output == fit or output.is_relative_to(fit)
            or output == Path(config["base"]).resolve()
            or output.is_relative_to(Path(config["base"]).resolve())
            or any(output == Path(name) or output.is_relative_to(Path(name))
                   for name in config["trials"])):
        raise FileExistsError("Evaluation output must be new and separate from fit and trials")
    if (jax.process_count() != 1 or jax.device_count() != 1
            or jax.devices()[0].platform != "gpu"):
        raise ValueError("Expose exactly one Giga GPU to open-loop evaluation")
    device = jax.devices()[0]
    checkpoint = Path(config["base"])
    weights = fit / "trainable.msgpack"
    if not checkpoint.is_dir() or not weights.is_file():
        raise FileNotFoundError("Missing frozen π0.5 base or fitted LoRA weights")
    base_sha256 = _hash_tree(checkpoint)
    config_sha256 = _hash_file(fit / "config.json")
    fit_sha256 = _hash_file(fit / "fit.json")
    base = lora.expand_actions(model.restore_params(checkpoint, dtype=jnp.bfloat16))
    template = dict(adapters=lora.init_adapters(base, jax.random.key(0)),
                    head=policy.init_head(jax.random.key(1)))
    weight_bytes = weights.read_bytes()
    weights_sha256 = sha256(weight_bytes).hexdigest()
    trained = serialization.from_bytes(template, weight_bytes)
    del weight_bytes
    if lora.coverage(base, trained["adapters"]) != config["coverage"]:
        raise ValueError("Fitted LoRA does not match the recorded base projection layout")
    from ego2skill.bimanual.train import adapter_updates

    if adapter_updates(trained["adapters"], config["coverage"]) != read(fit / "adapter_updates.json"):
        raise ValueError("Fitted LoRA differs from the final recorded adapter update evidence")
    del template
    base = jax.device_put(base, device)
    adapters = jax.device_put(trained["adapters"], device)
    sample = jax.jit(policy.sample, static_argnames=("horizon", "num_steps"), device=device)
    tokenizer = PaligemmaTokenizer(max_len=config["token_length"])
    noise_key = jax.random.key(seed)
    horizon = config["horizon"]
    predictions = []
    normalized_chunks = []
    targets = []
    rows = []

    for trial_index in selected:
        trial = Path(config["trials"][trial_index])
        images = trial / "train_view/images.npz"
        if input_hashes(trial, images) != config["trial_sources"][trial_index]:
            raise ValueError(f"Training input changed: {trial}")
        demo = load_demo(trial, images)
        count = len(demo.action) - horizon + 1
        if count != config["window_counts"][trial_index] or list(demo.names) != config["joint_names"]:
            raise ValueError(f"Training windows or actuator order changed: {trial}")
        starts = np.rint(np.linspace(0, count - 1, windows_per_trial)).astype(int).tolist()
        if len(set(starts)) != windows_per_trial:
            raise ValueError(f"Trial has too few distinct evaluation windows: {trial}")
        for start_index in starts:
            normalized_state = ((demo.state[start_index] - statistics["state_center"])
                                / statistics["state_scale"])
            tokens, mask = tokenizer.tokenize(config["prompt"], normalized_state)
            if np.asarray(mask)[-1]:
                raise ValueError(f"Truncated state prompt: {trial}, window {start_index}")
            observation = dict(image=demo.rgb[start_index:start_index + 1],
                               state=normalized_state[None].astype(np.float32),
                               tokens=np.asarray(tokens, dtype=np.int32)[None],
                               token_mask=np.asarray(mask, dtype=bool)[None])
            key = jax.random.fold_in(jax.random.fold_in(noise_key, trial_index), start_index)
            normalized = np.asarray(sample(base, adapters, jax.device_put(observation, device),
                                           jax.device_put(key, device), horizon=horizon,
                                           num_steps=num_steps))
            if normalized.shape != (1, horizon, 54) or not np.isfinite(normalized).all():
                raise ValueError(f"Invalid sampled chunk: {trial}, window {start_index}")
            mixed = normalized[0] * statistics["action_scale"] + statistics["action_center"]
            predicted = decode_action_chunk(mixed, demo.state[start_index])
            rows.append(dict(trial_index=trial_index, start_index=start_index))
            predictions.append(predicted)
            normalized_chunks.append(normalized[0])
            targets.append(mixed)

    if (base_sha256 != _hash_tree(checkpoint)
            or config_sha256 != _hash_file(fit / "config.json")
            or fit_sha256 != _hash_file(fit / "fit.json")
            or weights_sha256 != _hash_file(weights)):
        raise ValueError("Base, fit or fitted weights changed during sampling")
    report = dict(kind="single_gpu_open_loop_samples_v1", base_sha256=base_sha256,
                  config_sha256=config_sha256, fit_sha256=fit_sha256,
                  weights_sha256=weights_sha256, trial_indices=selected,
                  horizon=horizon, seed=seed, num_steps=num_steps, windows=rows)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "chunks.npz", predicted_commands_rad=np.stack(predictions),
                        normalized_actions=np.stack(normalized_chunks),
                        sampled_mixed_targets_rad=np.stack(targets),
                        trial_indices=np.asarray([row["trial_index"] for row in rows]),
                        start_indices=np.asarray([row["start_index"] for row in rows]))
    report["chunks_sha256"] = _hash_file(output / "chunks.npz")
    write(output / "sampling.json", report)
    return report


def assess_fit(fit: Path, output: Path) -> dict:
    """Compare saved open-loop chunks with teacher commands and safety limits.

    Args:
        fit: Original completed training directory, read only.
        output: Directory created by ``sample`` with intact saved chunks.

    Returns:
        Per-window, per-demonstration and pooled arm/hand errors and independent
        policy/teacher command safety checks. No robot is advanced.

    Raises:
        ValueError: Sources, weight identity, sampled coordinates or chunks changed.
        FileExistsError: An assessment report already exists.
    """
    import mujoco

    from ego2skill.bimanual.preflight import assess
    from ego2skill.bimanual.safety_postprocess import filter_commands

    fit = fit.resolve(strict=True)
    output = output.resolve(strict=True)
    destination = output / "report.json"
    if (output == fit or output.is_relative_to(fit)
            or destination.exists() or destination.is_symlink()):
        raise FileExistsError("Assessment output must be separate and unassessed")
    config, statistics = _contract(fit)
    if (output == Path(config["base"]).resolve()
            or output.is_relative_to(Path(config["base"]).resolve())
            or any(output == Path(name) or output.is_relative_to(Path(name))
                   for name in config["trials"])):
        raise FileExistsError("Assessment output overlaps the frozen base or trials")
    sampling = read(output / "sampling.json")
    chunks_path = output / "chunks.npz"
    if (sampling.get("kind") != "single_gpu_open_loop_samples_v1"
            or sampling.get("base_sha256") != _hash_tree(Path(config["base"]))
            or sampling.get("config_sha256") != _hash_file(fit / "config.json")
            or sampling.get("fit_sha256") != _hash_file(fit / "fit.json")
            or sampling.get("weights_sha256") != _hash_file(fit / "trainable.msgpack")
            or sampling.get("chunks_sha256") != _hash_file(chunks_path)
            or sampling.get("horizon") != config["horizon"]):
        raise ValueError("Sampling artifacts differ from the completed fit")
    coordinates = sampling.get("windows")
    selected = sampling.get("trial_indices")
    if (not isinstance(coordinates, list) or not isinstance(selected, list)
            or selected != _indices(config, selected, 2)
            or not coordinates):
        raise ValueError("Invalid sampled trial selection")
    with np.load(chunks_path, allow_pickle=False) as chunks:
        if set(chunks.files) != {"predicted_commands_rad", "normalized_actions",
                                 "sampled_mixed_targets_rad", "trial_indices", "start_indices"}:
            raise ValueError("Unexpected sampled chunk fields")
        predicted_all = chunks["predicted_commands_rad"]
        normalized_all = chunks["normalized_actions"]
        mixed_all = chunks["sampled_mixed_targets_rad"]
        trial_ids = chunks["trial_indices"]
        starts = chunks["start_indices"]
    horizon = config["horizon"]
    count = len(coordinates)
    if (predicted_all.shape != (count, horizon, 54)
            or normalized_all.shape != (count, horizon, 54)
            or mixed_all.shape != (count, horizon, 54)
            or trial_ids.shape != (count,) or starts.shape != (count,)
            or trial_ids.dtype.kind not in "iu" or starts.dtype.kind not in "iu"
            or not np.isfinite(predicted_all).all() or not np.isfinite(mixed_all).all()
            or not np.isfinite(normalized_all).all()
            or not np.array_equal(normalized_all * statistics["action_scale"]
                                  + statistics["action_center"], mixed_all)):
        raise ValueError("Invalid sampled chunk shapes or values")
    rows = []
    trials_report = []
    teachers = []
    filtered = []
    cursor = 0
    for trial_index in selected:
        trial = Path(config["trials"][trial_index])
        images = trial / "train_view/images.npz"
        if input_hashes(trial, images) != config["trial_sources"][trial_index]:
            raise ValueError(f"Training input changed after sampling: {trial}")
        demo = load_demo(trial, images)
        windows = len(demo.action) - horizon + 1
        if windows != config["window_counts"][trial_index] or list(demo.names) != config["joint_names"]:
            raise ValueError(f"Training windows or actuator order changed: {trial}")
        layout = read(trial / "layout.json")
        model = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
        with (np.load(images, allow_pickle=False) as rendered,
              np.load(trial / "trajectory.npz", allow_pickle=False) as trajectory):
            render_indices = rendered["indices"].copy()
            clock = trajectory["time_s"].copy()
            native_state = trajectory["joint_position"].copy()
            native_commands = trajectory["ctrl"].copy()
        trial_rows = []
        while cursor < count and coordinates[cursor].get("trial_index") == trial_index:
            start_index = coordinates[cursor].get("start_index")
            if (type(start_index) is not int or not 0 <= start_index < windows
                    or trial_ids[cursor] != trial_index or starts[cursor] != start_index
                    or any(row["start_index"] == start_index for row in trial_rows)):
                raise ValueError(f"Invalid or repeated sampled coordinate: {trial}, {start_index}")
            origin = render_indices[start_index]
            endpoints = render_indices[start_index + 1:start_index + horizon + 1]
            initial = native_state[origin]
            teacher = native_commands[endpoints - 1]
            times = clock[endpoints] - clock[origin]
            predicted = predicted_all[cursor]
            if (not np.array_equal(decode_action_chunk(mixed_all[cursor], demo.state[start_index]),
                                   predicted)
                    or not np.array_equal(teacher.astype(np.float32),
                                          demo.action[start_index:start_index + horizon])):
                raise ValueError(f"Sampled commands or teacher alignment changed: {trial}")
            policy_safety = assess(model, layout, initial, predicted, times)
            guarded, changes = filter_commands(
                predicted, initial, *model.actuator_ctrlrange.T,
                np.asarray(layout["speed_rad_s"]), np.diff(np.r_[0., times]))
            filtered.append(guarded)
            teacher_safety = assess(model, layout, initial, teacher, times)
            row = dict(trial_index=trial_index, start_index=start_index,
                       start_time_s=float(clock[origin]), errors=_errors(predicted, teacher),
                       policy_safety=policy_safety, teacher_safety=teacher_safety,
                       filtered_safety=assess(model, layout, initial, guarded, times),
                       position_clips=changes.position_clips, slew_clips=changes.slew_clips)
            rows.append(row)
            trial_rows.append(row)
            teachers.append(teacher)
            cursor += 1
        if len(trial_rows) < 2:
            raise ValueError(f"Expected multiple sampled times for trial: {trial}")
        trial_predictions = predicted_all[cursor - len(trial_rows):cursor]
        trial_teachers = np.stack(teachers[-len(trial_rows):])
        trials_report.append(dict(index=trial_index, windows=trial_rows,
                                  errors=_errors(trial_predictions, trial_teachers),
                                  policy_safety=_safety([row["policy_safety"] for row in trial_rows]),
                                  teacher_safety=_safety([row["teacher_safety"] for row in trial_rows])))
    if cursor != count:
        raise ValueError("Sampled trial coordinates do not match the selected order")
    report = dict(kind="in_sample_open_loop_fit_v1", sampling_sha256=_hash_file(output / "sampling.json"),
                  windows=count, demonstrations=len(selected),
                  errors=_errors(predicted_all, np.stack(teachers)), trials=trials_report,
                  filtered_errors=_errors(np.stack(filtered), np.stack(teachers)),
                  filtered_safety=_safety([row["filtered_safety"] for row in rows]),
                  policy_safety=_safety([row["policy_safety"] for row in rows]),
                  teacher_safety=_safety([row["teacher_safety"] for row in rows]),
                  closed_loop_verified=False)
    with destination.open("x") as stream:
        stream.write(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return report


def main() -> None:
    """Sample in OpenPI, then assess commands in the separate MuJoCo environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    sampling = commands.add_parser("sample", help="Sample real fitted weights on one GPU")
    assessment = commands.add_parser("assess", help="Check teacher error and safety without a GPU")
    for command in (sampling, assessment):
        command.add_argument("--fit", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    sampling.add_argument("--trial-indices", type=int, nargs="+",
                          help="Zero-based indices in the 50-trial fit; default all")
    sampling.add_argument("--windows-per-trial", type=int, default=5)
    sampling.add_argument("--seed", type=int, default=42)
    sampling.add_argument("--num-steps", type=int, default=10)
    args = parser.parse_args()
    if args.stage == "sample":
        report = sample_fit(args.fit, args.output, args.trial_indices,
                            args.windows_per_trial, args.seed, args.num_steps)
        print(dict(output=str(args.output.resolve()), windows=len(report["windows"])))
    else:
        report = assess_fit(args.fit, args.output)
        print(dict(output=str(args.output.resolve()), windows=report["windows"],
                   errors=report["errors"], policy_safety=report["policy_safety"]))


if __name__ == "__main__":
    main()
