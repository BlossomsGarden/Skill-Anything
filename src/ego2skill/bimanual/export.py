"""Export source-clock human and verified robot supervision without mixing roles."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from ego2skill.bimanual.dataset import input_hashes


SIDES = ("left", "right")
REGIONS = ("thumb", "index", "middle", "ring", "pinky", "palm")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _result(trial: Path) -> tuple[dict, str]:
    path = trial / "result.json"
    content = path.read_bytes()
    result = json.loads(content)
    if (result.get("teacher_candidate") is not True
            or result.get("task_success") is not True
            or result.get("physics_valid") is not True
            or result.get("replay", {}).get("passed") is not True
            or result.get("unsupported_samples") != 0
            or any(result.get("acceptance", {}).get(key) != "pass"
                   for key in ("execution", "process", "result", "intent"))):
        raise ValueError(f"Robot candidate has not passed independent review: {trial}")
    return result, hashlib.sha256(content).hexdigest()


def _require(array: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    if array.shape != shape or array.dtype.hasobject:
        raise ValueError(f"{name}: expected shape {shape} without object dtype, got {array.shape}")
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError(f"{name}: nonfinite values")
    return array


def _nearest(clock: np.ndarray, targets: np.ndarray) -> np.ndarray:
    following = np.minimum(np.searchsorted(clock, targets), len(clock) - 1)
    preceding = np.maximum(following - 1, 0)
    return np.where(
        targets - clock[preceding] <= clock[following] - targets,
        preceding,
        following,
    )


def _arrays(human_path: Path, images_path: Path, trial: Path) -> dict[str, np.ndarray]:
    """Align the rendered robot states to the original source-video clock.

    The old floating-wrist simulation row indices are retained only as
    provenance. They must never index the new robot's states or controls.
    """
    with (np.load(human_path, allow_pickle=False) as human,
          np.load(images_path, allow_pickle=False) as images,
          np.load(trial / "trajectory.npz", allow_pickle=False) as trajectory,
          np.load(trial / "contacts.npz", allow_pickle=False) as contacts):
        times = human["time_s"]
        count = len(times)
        native = trajectory["time_s"]
        source = trajectory["source_time"]
        indices = images["indices"]
        rgb = images["rgb"]
        names = np.asarray(json.loads((trial / "layout.json").read_text())["active"])
        hands = human["hand_names"]
        regions = human["region_names"]
        if (count < 2 or times.shape != (count,) or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0)
                or not np.array_equal(hands, np.asarray(SIDES))
                or not np.array_equal(regions, np.asarray(REGIONS))
                or not np.array_equal(contacts["hand_names"], hands)
                or not np.array_equal(contacts["region_names"], regions)
                or len(names) != 54 or len(set(names)) != 54):
            raise ValueError("Invalid source clock or hand, region, actuator ordering")
        old_rows = _require(human["frames"], (count,), "human teacher rows")
        if (old_rows.dtype.kind not in "iu"
                or not np.allclose(times, np.arange(count) / 30, atol=1e-8, rtol=0)):
            raise ValueError("Human data does not follow the original 30 Hz video clock")
        steps = len(native) - 1
        if (steps < 1 or source.shape != native.shape or not np.isfinite(source).all()
                or not np.isfinite(native).all() or np.any(np.diff(source) <= 0)
                or np.any(np.diff(native) <= 0)
                or not np.array_equal(contacts["time_s"], native)
                or not np.array_equal(trajectory["program_time"], source)):
            raise ValueError("Robot native, source, or contact clocks disagree")
        if (indices.shape != (count,) or indices.dtype.kind not in "iu"
                or indices[0] != 0 or indices[-1] > steps
                or np.any(np.diff(indices) <= 0)
                or rgb.shape != (count, 224, 224, 3) or rgb.dtype != np.uint8
                or np.any(np.abs(source[indices] - times) > .000501)
                or not np.array_equal(indices, _nearest(source, times))):
            raise ValueError("Robot render does not match the source-video frame clock")

        joints = _require(trajectory["joint_position"], (steps + 1, 54), "joint_position")
        controls = _require(trajectory["ctrl"], (steps, 54), "ctrl")
        torques = _require(trajectory["drive_torque_nm"], (steps, 54), "drive_torque_nm")
        normal = _require(contacts["normal_n"], (steps + 1, 2, 6), "normal_n")
        force = _require(contacts["force_world_n"], (steps + 1, 2, 6, 3), "force_world_n")
        moment = _require(contacts["wrist_moment_world_nm"], (steps + 1, 2, 6, 3),
                          "wrist_moment_world_nm")
        if np.any(normal < 0):
            raise ValueError("Negative normal contact load")
        source_rgb = _require(human["human_rgb"], (count, 224, 224, 3), "human_rgb")
        nodes = _require(human["human_nodes_camera_m"], (count, 2, 21, 3), "human nodes")
        probability = _require(human["human_max_probability"], (count, 2, 6), "human probability")
        intensity = _require(human["human_max_gated_intensity"], (count, 2, 6), "human intensity")
        coverage = _require(human["human_in_frame_fraction"], (count, 2, 6), "human coverage")
        valid = _require(human["human_region_valid"], (count, 2, 6), "human region mask")
        if (source_rgb.dtype != np.uint8 or valid.dtype != np.bool_
                or any(np.any((values < 0) | (values > 1)) for values in
                       (probability, intensity, coverage))
                or not np.array_equal(valid, coverage > 0)):
            raise ValueError("Invalid human RGB, contact labels, or validity mask")

        end = int(indices[-1])
        durations = np.diff(native)[:end]
        normal_increments = normal[1:end + 1] * durations[:, None, None]
        moment_increments = moment[1:end + 1].sum(axis=2) * durations[:, None, None]
        arrays = dict(
            time_s=times,
            human_source_frame_index=np.arange(count, dtype=np.int64),
            original_teacher_state_index=old_rows.astype(np.int64),
            robot_state_index=indices.astype(np.int64),
            robot_state_time_s=native[indices],
            control_start_index=indices[:-1].astype(np.int64),
            control_stop_index=indices[1:].astype(np.int64),
            control_duration_s=native[indices[1:]] - native[indices[:-1]],
            hand_names=hands,
            region_names=regions,
            joint_names=names,
            instruction=human["instruction"],
            observation_robot_rgb=rgb,
            observation_robot_joint_rad=joints[indices].astype(np.float32),
            reference_human_rgb=source_rgb,
            reference_human_nodes_camera_m=nodes,
            reference_human_in_frame_fraction=coverage,
            target_human_contact_probability_max_01=probability,
            target_human_gated_intensity_max_01=intensity,
            target_human_region_valid=valid,
            target_robot_contact_normal_n=normal[indices].astype(np.float32),
            target_robot_contact_force_world_n=force[indices].astype(np.float32),
            target_robot_wrist_moment_region_world_nm=moment[indices].astype(np.float32),
            target_robot_wrist_moment_world_nm=moment[indices].sum(axis=2).astype(np.float32),
            target_robot_ctrl_rad=controls[indices[1:] - 1].astype(np.float32),
            target_robot_drive_torque_nm=torques[indices[1:] - 1].astype(np.float32),
            target_robot_drive_torque_peak_abs_nm=np.maximum.reduceat(
                np.abs(torques[:end]), indices[:-1], axis=0).astype(np.float32),
            target_robot_contact_impulse_ns=np.add.reduceat(
                normal_increments, indices[:-1], axis=0).astype(np.float32),
            target_robot_contact_peak_n=np.maximum.reduceat(
                normal[1:end + 1], indices[:-1], axis=0).astype(np.float32),
            target_robot_wrist_moment_impulse_world_nms=np.add.reduceat(
                moment_increments, indices[:-1], axis=0).astype(np.float32),
            target_robot_wrist_moment_peak_norm_nm=np.maximum.reduceat(
                np.linalg.norm(moment[1:end + 1].sum(axis=2), axis=-1),
                indices[:-1], axis=0).astype(np.float32),
        )
        for field in ("direct", "infilled", "presence", "box_interpolated", "detected"):
            flag = _require(human[f"human_{field}"], (count, 2), f"human_{field}")
            if flag.dtype != np.bool_:
                raise ValueError(f"human_{field}: expected boolean mask")
            arrays[f"reference_human_{field}"] = flag
    return arrays


def _manifest(arrays: dict[str, np.ndarray], sources: dict[str, Path],
              episode_sha256: str) -> dict:
    count = len(arrays["time_s"])
    axes = dict(sample=dict(size=count, meaning="Original 30 Hz source-video frames"),
                transition=dict(size=count - 1, meaning="From sample k to sample k+1"),
                hand=dict(labels=list(SIDES)), region=dict(labels=list(REGIONS)),
                joint=dict(labels=arrays["joint_names"].tolist()),
                node=dict(size=21, meaning="Camera-frame hand landmarks"),
                image_y=dict(size=224), image_x=dict(size=224), rgb=dict(size=3),
                xyz=dict(labels=["x", "y", "z"]))
    metadata = {
        "time_s": (["sample"], "s", "Original video frame clock"),
        "human_source_frame_index": (["sample"], "frame", "Zero-based original video frame"),
        "original_teacher_state_index": (["sample"], "row", "Old floating-wrist state row; never indexes the robot"),
        "robot_state_index": (["sample"], "row", "Robot trajectory row used by robot RGB and state"),
        "robot_state_time_s": (["sample"], "s", "Native robot simulation time at the selected row"),
        "control_start_index": (["transition"], "step", "Inclusive native control step"),
        "control_stop_index": (["transition"], "step", "Exclusive native control step"),
        "control_duration_s": (["transition"], "s", "Native time between successive robot states"),
        "hand_names": (["hand"], "name", "Left, right"),
        "region_names": (["region"], "name", "Thumb to palm"),
        "joint_names": (["joint"], "name", "Active Bench2Dex 54-axis actuator order"),
        "instruction": ([], "text", "Task instruction"),
        "observation_robot_rgb": (["sample", "image_y", "image_x", "rgb"], "uint8", "Current rendered robot camera"),
        "observation_robot_joint_rad": (["sample", "joint"], "rad", "Current measured robot joint positions"),
        "reference_human_rgb": (["sample", "image_y", "image_x", "rgb"], "uint8", "Original video, offline human view"),
        "reference_human_nodes_camera_m": (["sample", "hand", "node", "xyz"], "m", "Offline camera-frame human landmarks"),
        "reference_human_in_frame_fraction": (["sample", "hand", "region"], "1", "Projected in-frame palmar vertex fraction; not occlusion"),
        "target_human_contact_probability_max_01": (["sample", "hand", "region"], "1", "Maximum in-frame model probability; not calibrated region probability"),
        "target_human_gated_intensity_max_01": (["sample", "hand", "region"], "1", "Maximum gated relative intensity; not pressure or force"),
        "target_human_region_valid": (["sample", "hand", "region"], "bool", "Mask for human contact labels without in-frame coverage"),
        "target_robot_contact_normal_n": (["sample", "hand", "region"], "N", "Same-frame simulated stand-on-hand normal load"),
        "target_robot_contact_force_world_n": (["sample", "hand", "region", "xyz"], "N", "Same-frame simulated regional force in world axes"),
        "target_robot_wrist_moment_region_world_nm": (["sample", "hand", "region", "xyz"], "Nm", "Same-frame regional moment about wrist in world axes"),
        "target_robot_wrist_moment_world_nm": (["sample", "hand", "xyz"], "Nm", "Sum of same-frame regional moments about wrist"),
        "target_robot_ctrl_rad": (["transition", "joint"], "rad", "Last applied position setpoint in [start, stop)"),
        "target_robot_drive_torque_nm": (["transition", "joint"], "Nm", "Last measured actuator torque in [start, stop)"),
        "target_robot_drive_torque_peak_abs_nm": (["transition", "joint"], "Nm", "Peak absolute actuator torque over native control steps"),
        "target_robot_contact_impulse_ns": (["transition", "hand", "region"], "Ns", "Sum of right-endpoint normal loads times native step durations"),
        "target_robot_contact_peak_n": (["transition", "hand", "region"], "N", "Peak right-endpoint normal load over native steps"),
        "target_robot_wrist_moment_impulse_world_nms": (["transition", "hand", "xyz"], "Nms", "Integrated net wrist moment in world axes"),
        "target_robot_wrist_moment_peak_norm_nm": (["transition", "hand"], "Nm", "Peak norm of net wrist moment over native steps"),
    }
    for flag in ("direct", "infilled", "presence", "box_interpolated", "detected"):
        metadata[f"reference_human_{flag}"] = (["sample", "hand"], "bool", f"Original human tracking {flag} flag")
    if set(metadata) != set(arrays):
        raise ValueError(f"Missing field metadata: {set(arrays) ^ set(metadata)}")
    fields = {
        name: dict(shape=list(value.shape), dtype=str(value.dtype), axes=metadata[name][0],
                   unit=metadata[name][1], meaning=metadata[name][2],
                   role=("observation" if name.startswith("observation_") else
                         "offline_reference" if name.startswith("reference_") else
                         "supervision_target" if name.startswith("target_") else "alignment"))
        for name, value in arrays.items()
    }
    return dict(
        schema="stand-bimanual-supervision-v1", observations=count, transitions=count - 1,
        axes=axes, fields=fields,
        timing=dict(source_clock="stand_touch_01/dataset/episode.npz:time_s",
                    robot_rows="train_view/images.npz:indices; nearest on trajectory.source_time",
                    transition="Native controls [control_start_index, control_stop_index); "
                               "contact samples at right endpoints; targets at next frame are [1:]"),
        provenance=dict(human_touch="Offline TouchAnything-v2 regional maxima, masked and unitless",
                        robot_touch="MuJoCo simulated stand-on-hand loads, not measured skin pressure",
                        human_rgb="Offline reference, not a robot policy observation"),
        sources={name: dict(path=str(path.resolve()), sha256=_sha256(path))
                 for name, path in sources.items()},
        sha256={"episode.npz": episode_sha256},
    )


def export(human: Path, trial: Path, output: Path, temp_root: Path) -> Path:
    """Publish one verified source-clock robot/human supervision episode.

    Args:
        human: Immutable stand_touch_01/dataset/episode.npz.
        trial: New robot trial with reviewed result, render, trajectory and contacts.
        output: New final directory; never replaces another result.
        temp_root: Existing task-owned directory for atomic staging on the same disk.

    Returns:
        The newly published directory containing episode.npz and manifest.json.

    Raises:
        ValueError: Review is unfinished, source provenance differs, or clocks disagree.
        FileExistsError: The final output path already exists.
    """
    if output.exists():
        raise FileExistsError(output)
    if not temp_root.is_dir():
        raise ValueError(f"Missing task-owned temporary directory: {temp_root}")
    _, result_hash = _result(trial)
    human_manifest = human.parent / "manifest.json"
    old_manifest = json.loads(human_manifest.read_text())
    if (old_manifest.get("schema") != "stand-floating-wrist-v1"
            or old_manifest.get("sha256", {}).get("episode.npz") != _sha256(human)):
        raise ValueError("Old human episode does not match its manifest")
    images = trial / "train_view/images.npz"
    reviewed = input_hashes(trial, images)
    sources = dict(human_episode=human, human_manifest=human_manifest,
                   robot_images=images, robot_trajectory=trial / "trajectory.npz",
                   robot_contacts=trial / "contacts.npz", robot_layout=trial / "layout.json",
                   robot_result=trial / "result.json", robot_review=trial / "review/verdict.json",
                   robot_scene=trial / "scene.mjb", robot_program=trial / "program.json")
    arrays = _arrays(human, images, trial)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="supervision-", dir=temp_root) as staging:
        stage = Path(staging)
        episode = stage / "episode.npz"
        np.savez_compressed(episode, **arrays)
        manifest = _manifest(arrays, sources, _sha256(episode))
        if _sha256(trial / "result.json") != result_hash or input_hashes(trial, images) != reviewed:
            raise ValueError("Robot review changed while exporting")
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return output


def main() -> None:
    """Export a reviewed robot rollout and the existing human supervision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temp-root", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.human, args.trial, args.output, args.temp_root), flush=True)


if __name__ == "__main__":
    main()
