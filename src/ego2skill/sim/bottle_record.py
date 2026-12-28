"""Record synchronized 30 Hz S2 head and wrist RGB, joints and bottle contacts."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import cv2
import h5py
import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator

from ego2skill.tools.io import dump, file_hash, read
from ego2skill.touchwam.action_contract import encode72
from ego2skill.touchwam.replay import CAMERAS, SITES
from ego2skill.touchwam.s2 import _layout
from ego2skill.touchwam.s2_actions import JOINT_NAMES

from .bottle_ready import RETURN_TOLERANCE_RAD, validate_ready_entries
from .bottle_s2 import build_bottle_s2
from .bottle_sampling import RECORD_HZ, sample_steps, verified_scenario
from .bottle_touch_record import record_touch
from .bottle_views import HEIGHT, SOURCES, WIDTH


SCHEMA = "s2_bottle_rgb30_v2"


def _trial_metadata(entry: dict) -> dict[str, str]:
    """Encode only the accepted enriched trial as JSON attributes."""
    if entry["index"] == 0 or not entry.get("trials"):
        return {}
    trial = entry["trials"][-1]
    if "feedback" not in trial:
        return {}
    fields = ("plan", "feedback", "pinch_audit")
    if any(not isinstance(trial.get(key), dict) for key in fields):
        raise ValueError(f"Incomplete pinch metadata for candidate {entry['index']}")
    return {key: json.dumps(trial[key], allow_nan=False, sort_keys=True) for key in fields}


def _write_motion(archive: h5py.File, episode: Path, layout: dict) -> tuple[np.ndarray, np.ndarray]:
    with np.load(episode / "trajectory.npz", allow_pickle=False) as trajectory:
        commands = trajectory["ctrl"]
        steps = sample_steps(len(commands))
        poses = trajectory["qpos"][steps]
        joints = layout["qpos_indices"]
        drives = layout["control_indices"]
        if (tuple(layout["active"]) != JOINT_NAMES
                or tuple(trajectory["joint_names"][joints]) != JOINT_NAMES
                or tuple(trajectory["actuator_names"][drives]) != tuple(name + "_ctrl" for name in JOINT_NAMES)
                or not np.array_equal(trajectory["time_s"][steps], steps / 1000)):
            raise ValueError("Unexpected bottle joint ordering or state clock")
        curve = PchipInterpolator(trajectory["knot_s"], trajectory["robot_targets_rad"])
        targets = curve(steps / 1000)[:, joints]
    states = poses[:, joints]
    applied = commands[steps[:-1]][:, drives]
    if (not np.isfinite(poses).all() or not np.isfinite(targets).all()
            or not np.isfinite(applied).all()):
        raise ValueError("Nonfinite joint sample")
    clock = np.arange(len(steps)) / RECORD_HZ
    archive.attrs["duration_ms"] = len(commands)
    archive.attrs["discarded_tail_ms"] = int(len(commands) - steps[-1])
    archive["time/seconds"] = clock[:-1]
    archive["time/next_seconds"] = clock[1:]
    archive["time/physics_ms"] = steps
    archive["time/frame_seconds"] = clock
    archive["time/rounding_error_ms"] = steps - 1000 * clock
    archive["robot/joint_names"] = np.asarray(JOINT_NAMES, dtype="S")
    archive["robot/native_qpos_indices"] = joints
    archive["robot/qpos"] = states[:-1]
    archive["robot/next_qpos"] = states[1:]
    archive["action/commanded"] = applied
    archive["action/planned_targets_rad"] = targets[:-1]
    archive["action/commanded"].attrs["semantics"] = "Instantaneous 1 kHz sample at frame start; not held"
    with np.load(episode / "audit.npz", allow_pickle=False) as audit:
        if (not np.array_equal(audit["time_ms"][steps], steps)
                or tuple(audit["scalar_touch_names"]) != tuple(layout["scalar_touch"])):
            raise ValueError("Misaligned contact sensor evidence")
        archive["robot/contact_names"] = audit["contact_names"].astype("S")
        archive["robot/contact_normal_n"] = audit["contact_normal_force_n"][steps]
        archive["robot/scalar_touch_names"] = audit["scalar_touch_names"].astype("S")
        archive["robot/scalar_touch_n"] = audit["scalar_touch_n"][steps]
        archive["action/drive_torque_nm"] = audit["drive_force"][steps[:-1]][:, drives]
    return poses, steps


def _write_views(archive: h5py.File, model: mujoco.MjModel, data: mujoco.MjData,
                 poses: np.ndarray, steps: np.ndarray) -> None:
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    options.geomgroup[3:] = 0
    streams = []
    for name, camera in zip(CAMERAS, SOURCES, strict=True):
        group = archive.create_group(f"cameras/{camera}")
        archive[f"cameras/{name}"] = group
        group.attrs["source"] = camera
        group.attrs["body"] = model.body(model.cam_bodyid[model.camera(camera).id]).name
        group.attrs["fovy_deg"] = model.cam_fovy[model.camera(camera).id]
        group["physics_ms"] = archive["time/physics_ms"]
        group.create_dataset("position_m", (len(steps), 3), dtype="f8")
        group.create_dataset("rotation_world_from_camera", (len(steps), 3, 3), dtype="f8")
        group.create_dataset("rgb", (len(steps),), dtype=h5py.vlen_dtype(np.uint8))
        streams.append(group)
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        for row, (pose, step) in enumerate(zip(poses, steps, strict=True)):
            data.qpos[:] = pose
            data.time = step / 1000
            mujoco.mj_forward(model, data)
            for stream, camera in zip(streams, SOURCES, strict=True):
                renderer.update_scene(data, camera=camera, scene_option=options)
                rgb = renderer.render()
                success, encoded = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not success or not rgb.any():
                    raise ValueError(f"Invalid {camera} at {step} ms")
                stream["rgb"][row] = encoded
                stream["position_m"][row] = data.camera(camera).xpos
                stream["rotation_world_from_camera"][row] = data.camera(camera).xmat.reshape(3, 3)


def actions72(archive: h5py.File, start: int, horizon: int) -> np.ndarray:
    """Read a complete 30 Hz window as 14 fixed-anchor, 44 absolute, 14 residual channels.

    Args:
        archive: Completed bottle recording. Commands are point samples, not
            commands validated under zero-order hold.
        start: First observation and command index.
        horizon: Number of actual transitions, without padding.

    Returns:
        Joint supervision in radians, shape (horizon, 72). Residuals are
        commanded minus post-transition measured arm positions, not forces.
    """
    if (archive.attrs.get("schema") != SCHEMA or not archive.attrs.get("complete")
            or archive.attrs.get("frequency_hz") != RECORD_HZ
            or tuple(archive["robot/joint_names"].asstr()[:]) != JOINT_NAMES):
        raise ValueError("Expected a complete 30 Hz bottle recording")
    if start < 0 or horizon <= 0 or start + horizon > len(archive["action/commanded"]):
        raise ValueError("Requested window is outside recorded transitions")
    rows = slice(start, start + horizon)
    return encode72(archive["robot/qpos"][start], archive["action/commanded"][rows],
                    archive["robot/next_qpos"][rows])


def verify(path: Path, entry: dict) -> dict:
    """Read back trial metadata, clocks, transition alignment and all three JPEG streams."""
    with h5py.File(path, "r") as archive:
        for key, expected in _trial_metadata(entry).items():
            actual = json.loads(archive.attrs.get(key, "null"))
            if json.dumps(actual, allow_nan=False, sort_keys=True) != expected:
                raise ValueError(f"Missing or mismatched {key} in {path}")
        steps = sample_steps(int(archive.attrs["duration_ms"]))
        count = len(steps) - 1
        order = archive["robot/native_qpos_indices"][:]
        if not np.array_equal(np.sort(order), np.arange(58)):
            raise ValueError("Invalid mapping to native robot qpos")
        ready = np.asarray(entry["scenario"]["ready_qpos_rad"])[order]
        if (json.loads(archive.attrs["scenario"]) != entry["scenario"]
                or not np.allclose(archive["robot/qpos"][0], ready, atol=1e-8, rtol=0)
                or not np.allclose(archive["robot/next_qpos"][-1], ready, atol=RETURN_TOLERANCE_RAD, rtol=0)):
            raise ValueError(f"Ready-pose mismatch in {path}")
        if (archive.attrs["trajectory_sha256"] != entry["trajectory_sha256"]
                or archive.attrs["evidence_sha256"] != entry["evidence_sha256"]
                or archive.attrs["candidate"] != entry["index"]
                or not np.array_equal(steps, archive["time/physics_ms"][:])
                or not np.array_equal(archive["time/seconds"][:], np.arange(count) / RECORD_HZ)
                or not np.array_equal(archive["time/next_seconds"][:], np.arange(1, count + 1) / RECORD_HZ)
                or not np.array_equal(archive["robot/next_qpos"][:-1], archive["robot/qpos"][1:])
                or archive["action/commanded"].shape != (count, 58)
                or archive["robot/scalar_touch_n"].shape != (count + 1, 10)
                or actions72(archive, 0, count).shape != (count, 72)):
            raise ValueError(f"Inconsistent transition data in {path}")
        for key, camera in zip(CAMERAS, SOURCES, strict=True):
            stream = archive[f"cameras/{camera}"]
            if (stream.id != archive[f"cameras/{key}"].id or stream.attrs["source"] != camera
                    or not np.array_equal(stream["physics_ms"][:], steps)
                    or len(stream["rgb"]) != len(steps)):
                raise ValueError(f"Missing or shifted {camera} stream")
            motion = False
            initial = None
            for index, encoded in enumerate(stream["rgb"][:]):
                image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if image is None or image.shape != (HEIGHT, WIDTH, 3) or not image.any():
                    raise ValueError(f"Unreadable frame {index} from {camera}")
                if initial is None:
                    initial = encoded
                motion |= not np.array_equal(initial, encoded)
            if not motion:
                raise ValueError(f"Frozen {camera} stream")
        for name in SITES:
            maps = archive[f"robot/tactile/tacmap/{name}"]
            if maps.shape != (count + 1, 240, 240) or maps.dtype != np.uint8:
                raise ValueError(f"Incorrect tactile clock or shape for {name}")
            maps[count]
    return dict(candidate=entry["index"], file=path.name, sha256=file_hash(path),
                source=entry["trajectory_sha256"], actions=count, frames_per_view=len(steps))


def _record(job: tuple[Path, Path, Path, Path, Path, dict]) -> dict:
    episode, robot, scene, sensors, output, entry = job
    target = output / f"{episode.name}.hdf5"
    scenario, verified = verified_scenario(episode, robot, scene)
    if verified != entry:
        raise ValueError("Collection changed during recording")
    stages = entry["trials"][-1]["stages"]
    if scenario.ready_qpos_rad is None or not stages.get("ready_pose", {}).get("passed"):
        raise ValueError("Rejected obsolete spread-arm start or unverified return")
    if not stages.get("head_framing", {}).get("passed"):
        raise ValueError("Missing or failed head-camera framing audit; regenerate the episode")
    if target.exists():
        return verify(target, entry)
    model, data = build_bottle_s2(robot, scene_xml=scene, scenario=scenario)
    layout = _layout(model)
    if tuple(layout["cameras"]) != SOURCES:
        raise ValueError("Expected the three native S2 cameras")
    with TemporaryDirectory(dir=output / "tmp", prefix=episode.name + "-") as scratch:
        partial = Path(scratch) / target.name
        with h5py.File(partial, "x") as archive:
            archive.attrs.update(schema=SCHEMA, frequency_hz=RECORD_HZ, training_ready=False,
                                 candidate=entry["index"], trajectory_sha256=entry["trajectory_sha256"],
                                 evidence_sha256=entry["evidence_sha256"], scenario=json.dumps(entry["scenario"]))
            archive.attrs.update(_trial_metadata(entry))
            poses, steps = _write_motion(archive, episode, layout)
            _write_views(archive, model, data, poses, steps)
            sidecar = Path(scratch) / "touch.h5"
            stats = record_touch(model, poses, steps, sensors, sidecar)
            with h5py.File(sidecar, "r") as tactile:
                if not tactile.attrs["complete"] or not np.array_equal(tactile["time/physics_ms"][:], steps):
                    raise ValueError("Inconsistent fingertip map timing")
                tactile.copy("robot/tactile", archive["robot"])
            archive.attrs["active_map_frames"] = json.dumps(stats["active_frames"])
            archive.attrs["sensor_sha256"] = json.dumps({
                path.name: file_hash(path) for path in sensors.glob("tactileSensor_map_*.npy")})
            archive.attrs["complete"] = True
        result = verify(partial, entry)
        target.hardlink_to(partial)
    return result


def _accepted(path: Path, follow: bool, reference_only: bool) -> Iterator[dict]:
    """Follow the append-only accepted prefix without treating previews as a release."""
    previous = []
    last_change = monotonic()
    while True:
        manifest = read(path)
        validate_ready_entries(manifest)
        entries = manifest["accepted"]
        if (entries[:len(previous)] != previous or len(entries) > 100
                or len({row["control_sha256"] for row in entries}) != len(entries)):
            raise ValueError("Accepted prefix changed or contains duplicate commands")
        if reference_only:
            if not entries or entries[0]["index"] != 0:
                raise ValueError("Missing audited reference")
            yield entries[0]
            return
        if not manifest["complete"] and (not follow or "coverage" in manifest
                                         or manifest["rejected"] and not entries):
            raise ValueError("Incomplete or failed collection")
        if len(entries) > len(previous):
            yield from entries[len(previous):]
            last_change = monotonic()
            previous = entries
        if manifest["complete"]:
            return
        if monotonic() - last_change > 1800:
            raise TimeoutError("No accepted episode in 30 minutes; check collection log")
        sleep(5)


def main() -> None:
    """Record only accepted episodes, with disjoint shards and restartable files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--robot-xml", type=Path, required=True)
    parser.add_argument("--sensor-dir", type=Path, required=True)
    parser.add_argument("--scene-xml", type=Path, default=Path(__file__).parent / "assets/bottles/nongfu_1500/scene.xml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--follow", action="store_true", help="Record accepted episodes during collection")
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.shard < args.shards:
        parser.error("Invalid shard or worker count")
    if args.reference_only and (args.shards != 1 or args.follow):
        parser.error("--reference-only cannot be sharded or followed")
    (args.output / "tmp").mkdir(parents=True, exist_ok=True)
    entries = _accepted(args.episodes / "manifest.json", args.follow, args.reference_only)
    rows = []
    pending = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for index, item in enumerate(entries):
            if index % args.shards != args.shard:
                continue
            job = (args.episodes / item["directory"], args.robot_xml, args.scene_xml,
                   args.sensor_dir, args.output, item)
            pending.append(pool.submit(_record, job))
            if len(pending) >= args.workers:
                rows.append(pending.pop(0).result())
                print(f"{len(rows)} verified: {rows[-1]}", flush=True)
        for future in pending:
            rows.append(future.result())
            print(f"{len(rows)} verified: {rows[-1]}", flush=True)
    suffix = "reference" if args.reference_only else f"shard_{args.shard}_of_{args.shards}"
    dump(args.output / f"{suffix}.json", dict(schema=SCHEMA, frequency_hz=RECORD_HZ,
         cameras=dict(zip(CAMERAS, SOURCES)), training_ready=False, episodes=rows))


if __name__ == "__main__":
    main()
