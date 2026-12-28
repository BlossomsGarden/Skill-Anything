"""Replay accepted stand demonstrations into independent 20 Hz TouchWAM recordings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import h5py
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

from ego2skill.tools.io import file_hash, read
from .tacmap import Tacmap
from .views import Views


CAMERAS = ("cam_stereo_left", "cam_wrist_left", "cam_wrist_right")
SIDES = ("left", "right")
SITES = tuple(f"{side}_{finger}_elastomer" for side in SIDES
              for finger in ("thumb", "index", "middle", "ring", "pinky"))
ARM = np.r_[0:7, 27:34]


def _verify(trial: Path) -> dict[str, str]:
    result = read(trial / "result.json")
    if (not all(result.get(key) is True for key in ("teacher_candidate", "task_success", "physics_valid"))
            or result.get("unsupported_samples") != 0 or result.get("replay", {}).get("passed") is not True
            or any(result["acceptance"][key] != "pass" for key in ("execution", "process", "result", "intent"))
            or result["visual_review"] != read(trial / "review/verdict.json")):
        raise ValueError(f"Not a reviewed demonstration: {trial}")
    evidence = read(trial / "evidence.json")
    hashes = {}
    for name in ("trajectory.npz", "scene.mjb", "layout.json"):
        hashes[name] = file_hash(trial / name)
        if hashes[name] != evidence[name]:
            raise ValueError(f"Evidence changed: {trial / name}")
    return hashes


def _pose(data: mujoco.MjData) -> np.ndarray:
    root = data.body("link_0")
    inverse = root.xmat.reshape(3, 3).T
    poses = []
    for side in SIDES:
        hand = data.body(f"{side}__{side}_hand_C_MC")
        position = inverse @ (hand.xpos - root.xpos)
        rotation = inverse @ hand.xmat.reshape(3, 3)
        poses.append(np.concatenate([position, rotation[:, 0], rotation[:, 1]]))
    return np.stack(poses)


def _record(trial: Path, target: Path, hashes: dict[str, str], sensor_dir: Path) -> None:
    model = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
    data = mujoco.MjData(model)
    names = [model.actuator(index).name for index in range(model.nu)]
    if len(names) != 54 or names != read(trial / "layout.json")["active"]:
        raise ValueError(f"Actuator order mismatch: {trial}")
    with np.load(trial / "trajectory.npz", allow_pickle=False) as trajectory:
        clock = trajectory["time_s"]
        control = trajectory["ctrl"]
        stride = round(0.05 / model.opt.timestep)
        indices = np.arange(0, len(control), stride)
        if (control.shape != (len(clock) - 1, 54) or len(indices) < 33
                or not np.allclose(clock[indices], np.arange(len(indices)) / 20, atol=1e-8, rtol=0)):
            raise ValueError(f"Expected exact 20 Hz causal samples: {trial}")
        spec = int(trajectory["state_spec"].item())
        states = trajectory["state"][indices]
        joints = trajectory["joint_position"][indices]
        commands = control[indices].copy()
        ik_path = trial.parent / "proposal/ik.npz"
        hashes["ik.npz"] = file_hash(ik_path)
        with np.load(ik_path, allow_pickle=False) as ik:
            if ik["arm_joint_names"].ravel().tolist() != np.asarray(names)[ARM].tolist():
                raise ValueError(f"Arm order mismatch: {trial}")
            spline = CubicSpline(ik["time_s"], ik["arm_q"].reshape(-1, 14), bc_type="clamped")
            targets = spline(trajectory["program_time"])
        commands[:, ARM] = targets[indices]
        gains = model.actuator_gainprm[ARM, 0]
        damping = -model.actuator_biasprm[ARM, 2] / gains
        ahead = damping * (targets[indices + 1] - targets[indices]) / model.opt.timestep
        dofs = model.jnt_dofadr[model.actuator_trnid[ARM, 0]]
    count = len(indices)
    addresses = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    sensor = Tacmap(model, sensor_dir)
    views = Views(model)
    try:
        with h5py.File(target, "x") as archive:
            archive.attrs["evidence"] = json.dumps(hashes)
            archive.attrs["case"] = trial.parent.name
            archive.attrs["tactile"] = "sharpa_box_depth_v1"
            archive["time/sim_step"] = indices
            archive["time/seconds"] = clock[indices]
            archive["robot/joint_names"] = np.asarray(names, dtype="S")
            archive["robot/qpos"] = joints
            archive["action/commanded"] = commands
            poses = archive.create_dataset("robot/root_pose9", (count, 2, 9), dtype="f8")
            images = [archive.create_dataset(f"cameras/{camera}/rgb", (count,), dtype=h5py.vlen_dtype(np.uint8))
                      for camera in CAMERAS]
            maps = [archive.create_dataset(f"robot/tactile/tacmap/{site}", (count, 240, 240), dtype="u1",
                                           chunks=(1, 240, 240), compression="gzip", compression_opts=1)
                    for site in SITES]
            for row, state in enumerate(states):
                mujoco.mj_setState(model, data, state, spec)
                mujoco.mj_forward(model, data)
                if not np.array_equal(data.qpos[addresses], joints[row]) or abs(data.time - row / 20) > 1e-8:
                    raise ValueError(f"Replay lost alignment: {trial}, row {row}")
                drive = commands[row, ARM] + ahead[row] + data.qfrc_bias[dofs] / gains
                expected = np.clip(drive, *model.actuator_ctrlrange[ARM].T)
                if not np.allclose(expected, control[indices[row], ARM], rtol=0, atol=1e-8):
                    raise ValueError(f"IK does not reproduce reviewed controls: {trial}, row {row}")
                poses[row] = _pose(data)
                tactile = sensor.sample(data)
                if tactile.shape != (10, 240, 240) or tactile.dtype != np.uint8:
                    raise ValueError("Expected ten uint8 fingertip images")
                for dataset, frame in zip(maps, tactile, strict=True):
                    dataset[row] = frame
                for dataset, frame in zip(images, views.sample(data), strict=True):
                    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3 or not frame.any():
                        raise ValueError(f"Invalid RGB frame: {trial}, row {row}")
                    success, encoded = cv2.imencode(".jpg", frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if not success:
                        raise ValueError("JPEG encoding failed")
                    dataset[row] = encoded
    finally:
        views.close()


def _episode(job: tuple[Path, Path, Path]) -> str:
    trial, target, sensor_dir = job
    hashes = _verify(trial)
    _record(trial, target, hashes, sensor_dir)
    return hashes["trajectory.npz"]


def main() -> None:
    """Create a new recording directory; publish its index only after all replays succeed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--sensor-dir", type=Path, required=True)
    args = parser.parse_args()
    trials = [Path(path).resolve(strict=True) for path in read(args.campaign)["trials"]]
    if len(set(trials)) != len(trials) or len(trials) < 2 or args.workers < 1:
        parser.error("Require distinct trials, at least two episodes and a positive worker count")
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(trial, args.output / f"episode_{index:04d}.hdf5", args.sensor_dir)
            for index, trial in enumerate(trials)]
    index = {}
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for (_, target, _), digest in zip(jobs, workers.map(_episode, jobs), strict=True):
            if digest in index.values():
                raise ValueError("Duplicate trajectory in campaign")
            index[target.name] = digest
            print(f"{len(index)}/{len(jobs)}: {target.name}", flush=True)
    (args.output / "recordings.json").write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
