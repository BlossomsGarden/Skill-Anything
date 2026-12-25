"""Assemble an aligned, uncompressed-action teacher episode from immutable evidence."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from ego2skill.execution.contact_ik.audit import audit
from ego2skill.tools import acceptance
from ego2skill.tools.io import file_hash, read, write

from .actions import extract_actions
from .contacts import extract_contacts
from .labels import sampled_loads, visual_labels
from .observations import load_observations


def _teacher(run: Path) -> tuple[Path, Path]:
    result = read(run / "result.json")
    episode = run / "episodes/000"
    entry = read(episode / "result.json")
    if (result["stage"] != "finished" or result["task_success"] is not True
            or result["episodes"] != [entry] or entry["task_success"] is not True
            or entry["acceptance"] != dict(execution="pass", process="pass", result="pass", intent="pass")):
        raise ValueError("Teacher must pass all four acceptance gates")
    evidence = read(episode / "evidence.json")
    trial = Path(entry["output"]).resolve()
    if trial != Path(evidence["original"]) or result["final_state"] != str(trial / "final_state.npz"):
        raise ValueError("Inconsistent teacher output")
    for name in ("result.json", "trajectory.npz", "scene.mjb", "simulation.mp4", "time_map.json",
                 "program.json", "final_state.npz", "replay.json", "physical_audit.json"):
        if file_hash(trial / name) != evidence["sha256"][name]:
            raise ValueError(f"Changed teacher evidence: {name}")
    provenance = read(run / "provenance.json")
    source = Path(provenance["source"])
    draft = source / "mapping/program.json"
    if file_hash(draft) != provenance["draft"] or file_hash(source / "plan.json") != provenance["plan"]:
        raise ValueError("Changed teacher inputs")
    program = read(draft)
    answer = acceptance.review(entry["visual_review"], program["intent_criteria"], trial)
    if answer != read(trial / "result.json")["visual_review"] or not audit(trial, program)["passed"]:
        raise ValueError("Inconsistent teacher review or failed physical audit")
    return source, trial


def _alignment(trial: Path, trajectory: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray]:
    mapping = read(trial / "time_map.json")
    times = np.asarray(mapping["simulation_time"])
    frames = np.asarray(mapping["state_rows"])
    expected = np.searchsorted(trajectory["time"], times)
    if (not np.array_equal(mapping["source_frame_indices"], np.arange(len(times)))
            or not np.array_equal(frames, expected)
            or not np.array_equal(mapping["source_time"], trajectory["source_time"][frames])):
        raise ValueError("Nonmatching source frames, trajectory clock or simulation frames")
    return times, frames


def _metrics(arrays: dict[str, np.ndarray], loads: dict[str, np.ndarray]) -> dict:
    valid = arrays["human_region_valid"]
    estimated = arrays["human_max_probability"] >= .5
    simulated = arrays["sim_normal_n"] > .01
    return dict(
        order=arrays["hand_names"], regions=arrays["region_names"],
        observations=len(valid), transitions=len(arrays["action"]), native_states=len(loads["time_s"]),
        max_direct_error_n=loads["direct_error_n"], max_force_balance_error_n=loads["balance_error_n"],
        max_torque_balance_error_nm=loads["torque_balance_error_nm"],
        visual_valid_frames=valid.sum(axis=0), visual_contact_frames=(estimated & valid).sum(axis=0),
        simulated_contact_frames=simulated.sum(axis=0),
        coactive_frames=(estimated & simulated & valid).sum(axis=0),
        simulated_peak_n=loads["normal_n"].max(axis=0),
        simulated_impulse_ns=arrays["sim_next_impulse_ns"].sum(axis=0),
    )


def main() -> None:
    """Export offline supervision; a complete manifest is written last."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.output.exists():
        raise FileExistsError(options.output)
    source, trial = _teacher(options.teacher)
    model = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
    with np.load(trial / "trajectory.npz", allow_pickle=False) as trajectory:
        times, frames = _alignment(trial, trajectory)
        arrays = extract_actions(model, trajectory, frames)
        arrays["time_s"] = times
        arrays["state_time_s"] = trajectory["time"][frames]
        arrays["instruction"] = np.asarray(read(source / "plan.json")["intent"])
        arrays.update(load_observations(source, trial, times))
        arrays.update(visual_labels(options.human, source, options.masks, times))
        loads = extract_contacts(model, trajectory)
        arrays.update(sampled_loads(loads, frames))
    for name, values in arrays.items():
        if values.dtype.hasobject or (values.dtype.kind == "f" and not np.isfinite(values).all()):
            raise ValueError(f"Invalid exported values: {name}")
    output = options.output
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "episode.npz", **arrays)
    np.savez_compressed(output / "contacts.npz", **loads)
    metrics = _metrics(arrays, loads)
    write(output / "metrics.json", metrics)
    write(output / "manifest.json", dict(
        schema="stand-floating-wrist-v1", teacher=str(options.teacher.resolve()),
        evidence=read(options.teacher / "episodes/000/evidence.json"),
        human=read(options.human / "source.json"), mask_sha256=file_hash(options.masks),
        human_touch="TouchAnything-v2 offline, noncausal, unitless; not sensor data",
        robot_touch="MuJoCo stand-on-hand contacts, world axes; not human or measured forces",
        sha256={name: file_hash(output / name) for name in ("episode.npz", "contacts.npz", "metrics.json")},
        fields={key: dict(shape=value.shape, dtype=str(value.dtype)) for key, value in arrays.items()},
    ))
    print(output, metrics["observations"], metrics["transitions"], flush=True)


if __name__ == "__main__":
    main()
