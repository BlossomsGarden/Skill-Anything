"""Validate fit sources and check the first decoded π0.5 chunk before simulation."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from ego2skill.bimanual.dataset import ACTION_ENCODING, ARM_INDICES, HAND_INDICES, decode_action_chunk, input_hashes
from ego2skill.tools.io import read, write


def assess(model: mujoco.MjModel, layout: dict, start: np.ndarray, actions: np.ndarray,
           times: np.ndarray) -> dict:
    """Diagnose position-limit and command-slew violations without clipping.

    Args:
        model: Placed, joint-driven stand scene.
        layout: Active joint order and velocity ratings from the source URDF.
        start: Initial position targets in actuator order, radians [54].
        actions: Decoded absolute position commands in radians [H,54].
        times: Elapsed seconds from the start to each command endpoint [H].

    Returns:
        Conservative position and slew checks, not measured joint velocities
        or a certificate of safe real-world execution.
    """
    names = layout["active"]
    if names != [model.actuator(index).name for index in range(model.nu)]:
        raise ValueError("Wrong actuator order")
    if (start.shape != (54,) or actions.shape != (len(times), 54) or times.ndim != 1
            or not len(times) or not all(np.isfinite(values).all() for values in (actions, times, start))):
        raise ValueError("Expected finite 54-D joint commands and one timestamp per endpoint")
    intervals = np.diff(np.r_[0., times])
    if np.any(intervals <= 0):
        raise ValueError("Invalid command endpoints")
    lower, upper = model.actuator_ctrlrange.T
    excess = np.maximum(lower - actions, actions - upper)
    delta = np.diff(np.vstack((start, actions)), axis=0)
    ratio = np.abs(delta) / intervals[:, None] / np.asarray(layout["speed_rad_s"])
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    return dict(passed=bool(excess.max() <= 0 and ratio.max() <= 1.),
                position_violation_count=int(np.count_nonzero(excess > 0)),
                largest_position_excess_rad=float(max(0., excess.max())),
                slew_violation_count=int(np.count_nonzero(ratio > 1)),
                largest_slew_ratio=float(ratio[worst]), worst_actuator=names[worst[1]],
                worst_step=int(worst[0]))


def _validate_sources(config: dict) -> tuple[Path, dict]:
    """Verify every recorded training source and return the first trial's layout.

    Raises:
        ValueError: A source, window count, or actuator layout differs from the fit.
    """
    multi_keys = ("trials", "trial_sources", "window_counts")
    if any(key in config for key in multi_keys):
        if not all(key in config for key in multi_keys):
            raise ValueError("Incomplete multi-trial training contract")
        trials = config["trials"]
        sources = config["trial_sources"]
        counts = config["window_counts"]
        if (not isinstance(trials, list) or len(trials) != 50
                or not isinstance(sources, list) or not isinstance(counts, list)
                or len(trials) != len(sources) or len(trials) != len(counts)):
            raise ValueError("Multi-trial source and window counts do not align")
        first_layout = None
        seen = set()
        for index, (name, expected, count) in enumerate(zip(trials, sources, counts, strict=True)):
            if (not isinstance(name, str) or not name or not isinstance(expected, dict)
                    or type(count) is not int or count < 1):
                raise ValueError(f"Invalid training source contract for trial {index}")
            trial = Path(name)
            if not trial.is_absolute() or trial.resolve() in seen:
                raise ValueError(f"Expected distinct absolute training trials: {trial}")
            seen.add(trial.resolve())
            images = trial / "train_view/images.npz"
            if input_hashes(trial, images) != expected:
                raise ValueError(f"Preflight inputs differ from those used for fitting: {trial}")
            with np.load(images) as rendered:
                windows = len(rendered["indices"]) - config["horizon"]
            if windows != count:
                raise ValueError(f"Training window count mismatch: {trial}")
            layout = read(trial / "layout.json")
            if config["joint_names"] != layout["active"]:
                raise ValueError(f"Checkpoint actuator layout mismatch: {trial}")
            if index == 0:
                first_layout = layout
        first_trial = Path(trials[0])
        if "trial" not in config or Path(config["trial"]).resolve() != first_trial.resolve():
            raise ValueError("First-chunk trial differs from the first training trial")
        if config.get("sources") != sources[0]:
            raise ValueError("First-chunk sources differ from the first training source")
        return first_trial, first_layout

    trial = Path(config["trial"])
    if input_hashes(trial, trial / "train_view/images.npz") != config["sources"]:
        raise ValueError("Preflight inputs differ from those used for fitting")
    layout = read(trial / "layout.json")
    if config["joint_names"] != layout["active"]:
        raise ValueError("Checkpoint actuator layout mismatch")
    return trial, layout


def check(fit: Path) -> dict:
    """Validate fit sources and compare the first trial's chunk with its teacher.

    Args:
        fit: Completed training directory containing config, fit and sampled actions.

    Returns:
        Independent guard results for policy and downsampled teacher commands.
        No commands are sent to hardware or advanced through the simulator.
    """
    config = read(fit / "config.json")
    fit_report = read(fit / "fit.json")
    if fit_report.get("reloaded") is not True:
        raise ValueError("Expected a reloaded policy")
    trial, layout = _validate_sources(config)
    if "window_counts" in config and fit_report.get("windows") != sum(config["window_counts"]):
        raise ValueError("Fit window count differs from the training sources")
    model = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
    predictions = np.load(fit / "first_chunk_rad.npy")
    if predictions.shape != (config["horizon"], 54):
        raise ValueError("Sample length does not match the trained horizon")
    with np.load(trial / "train_view/images.npz") as images:
        indices = images["indices"][1:config["horizon"] + 1]
    with np.load(trial / "trajectory.npz") as trajectory:
        start = trajectory["joint_position"][0]
        reference = trajectory["ctrl"][indices - 1]
        times = trajectory["time_s"][indices]
    if config.get("action_encoding") == ACTION_ENCODING:
        if config["arm_indices"] != ARM_INDICES.tolist() or config["hand_indices"] != HAND_INDICES.tolist():
            raise ValueError("Mixed action layout mismatch")
        targets = np.load(fit / "first_chunk_targets_rad.npy")
        if not np.array_equal(decode_action_chunk(targets, start), predictions):
            raise ValueError("Mixed targets do not reproduce the saved absolute commands")
    elif "action_encoding" in config or not {"center", "scale"}.issubset(config):
        raise ValueError("Unknown checkpoint action encoding")
    return dict(policy=assess(model, layout, start, predictions, times),
                teacher=assess(model, layout, start, reference, times),
                action_mae_rad=float(np.abs(predictions - reference).mean()),
                closed_loop_verified=False)


def main() -> None:
    """Write a first-chunk diagnostic without altering the fitted parameters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    args = parser.parse_args()
    destination = args.fit / "preflight.json"
    if destination.exists():
        raise FileExistsError(destination)
    report = check(args.fit)
    write(destination, report)
    print(report)


if __name__ == "__main__":
    main()
