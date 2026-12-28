"""Publish verified stand recordings using the official Bench2Dex phase-2 reader."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from touchwam.data.bench2dex import CAMERAS, _stats
from touchwam.data.bench2dex_embodiment import SHARPA, SHARPA_UNIFY_MAP, convert_rows
from touchwam.data.bench2dex_phase2 import Bench2DexPhase2Dataset, write_stats
from touchwam.data.bench2dex_touchwam import NativeTactileStore
from touchwam.data.utils.normalization import pin_rot6d_identity
from touchwam.kinematics import URDFKinematics

from ego2skill.tools.io import file_hash, read, write


TASK = "fold_laptop_stand"
PROMPT = "Hold the laptop stand steady with the right hand and fold it with the left hand."


def _episode(path: Path, digest: str, prepared: Path, embodiment: dict,
             fk: URDFKinematics, split: str) -> dict:
    with h5py.File(path, "r") as archive:
        if archive.attrs.get("tactile") != "sharpa_box_depth_v1":
            raise ValueError(f"Expected geometric Sharpa deformation maps: {path}")
        if json.loads(archive.attrs["evidence"])["trajectory.npz"] != digest:
            raise ValueError(f"Recording provenance mismatch: {path}")
        names = archive["robot/joint_names"].asstr()[:].tolist()
        sides = [embodiment["sides"][side] for side in ("left", "right")]
        if names != [name for side in sides for name in side["arm_joints"] + side["hand_joints"]]:
            raise ValueError("Active joint order differs from the official Sharpa embodiment")
        measured = archive["robot/qpos"][:]
        commanded = archive["action/commanded"][:]
        count = len(measured)
        if (count < 33 or measured.shape != (count, 54) or commanded.shape != measured.shape
                or not np.isfinite([measured, commanded]).all()
                or not np.allclose(archive["time/seconds"][:], np.arange(count) / 20)
                or any(len(archive[f"cameras/{camera}/rgb"]) != count for camera in CAMERAS)):
            raise ValueError(f"Invalid 20 Hz recording: {path}")
        lower, upper = np.asarray([embodiment["joint_limits"][name] for name in names]).T
        clipped = np.clip(commanded, lower, upper)
        state = convert_rows(measured, names, fk, embodiment)
        action = convert_rows(clipped, names, fk, embodiment)
        poses = np.stack((state[:, :9], state[:, 29:38]), axis=1)
        error = np.abs(poses - archive["robot/root_pose9"][:])
        if not np.isfinite(error).all() or error.max() > 1e-5:
            raise ValueError(f"URDF and MuJoCo hand poses disagree: {path}, max error {error.max()}")
        active = {}
        for site in embodiment["tacmap_sites"]:
            maps = archive[f"robot/tactile/tacmap/{site}"]
            if maps.shape != (count, 240, 240) or maps.dtype != np.uint8:
                raise ValueError(f"Unexpected sensor layout: {site}")
            active[site] = int(np.count_nonzero(maps[:].any(axis=(1, 2))))
        numeric = prepared / (path.stem + ".npz")
        np.savez_compressed(numeric, action=action, state=state, valid=np.ones(count, bool),
                            sim_step=archive["time/sim_step"][:])
        case = str(archive.attrs["case"])
    stamp = path.stat()
    return dict(task_name=TASK, prompt=PROMPT, split=split, group=case, segments=[[0, count]],
                raw_frames=count, valid_frames=count, numeric=numeric.name, numeric_sha256=file_hash(numeric),
                stamp=dict(bytes=stamp.st_size, mtime_ns=stamp.st_mtime_ns), sha256=file_hash(path),
                trajectory_sha256=digest, nonzero_sensor_frames=active, max_fk_error=float(error.max()),
                clipped_values=int(np.count_nonzero(clipped != commanded)))


def _validate(root: Path) -> dict[str, int]:
    store = NativeTactileStore(root / "manifest.json")
    windows = {}
    for split in ("train", "val"):
        dataset = Bench2DexPhase2Dataset(store, split=split, task_name=TASK,
                                        action_space="relative", stats_path=root / "relative.npy")
        windows[split] = len(dataset)
        for index in (0, len(dataset) - 1):
            sample = dataset[index]
            if (sample["action"].shape != (32, 80) or sample["proprio"].shape != (1, 80)
                    or not sample["action"].isfinite().all() or not sample["proprio"].isfinite().all()
                    or not (sample["action_mask"].sum(-1) == 58).all()
                    or len(sample["video"]) != 9 or sample["tactile_maps"].shape != (4, 10, 1, 32, 32)
                    or sample["future_tactile_maps"].shape != (8, 10, 1, 32, 32)):
                raise ValueError(f"Invalid official sample: {split} window {index}")
    return windows


def main() -> None:
    """Use only the reference robot specification, never its episodes or task statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--robot", type=Path, required=True, help="Bench2Dex prepared robot directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    embodiment = read(args.robot / "embodiment.json")
    if (embodiment["robot_key"] != SHARPA or embodiment["root_link"] != "link_0"
            or embodiment["unify_action_map"] != SHARPA_UNIFY_MAP):
        raise ValueError("Expected dual iiwa7 with Sharpa and the official hand slots")
    fk = URDFKinematics(args.robot / "robot.urdf", "link_0")
    recordings = args.recordings.resolve(strict=True)
    index = read(recordings / "recordings.json")
    if len(index) < 2 or len(set(index.values())) != len(index):
        raise ValueError("Need distinct training and validation demonstrations")
    held_out = set(np.random.default_rng(42).choice(sorted(index), max(1, round(len(index) * 0.1)), replace=False))
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    prepared = root / "prepared"
    prepared.mkdir()
    episodes = {}
    for name, digest in index.items():
        if (recordings / name).resolve(strict=True).parent != recordings or Path(name).name != name:
            raise ValueError("Expected local HDF5 episode names")
        split = "val" if name in held_out else "train"
        episodes[name] = _episode(recordings / name, digest, prepared, embodiment, fk, split)
    if len({entry["group"] for entry in episodes.values()}) != len(index):
        raise ValueError("Repeated case across recordings")
    stats = {}
    for key, field in (("eef", "action"), ("eef_state", "state")):
        rows = []
        for entry in episodes.values():
            if entry["split"] == "train":
                with np.load(prepared / entry["numeric"]) as numeric:
                    rows.append(numeric[field])
        stats[key] = _stats(np.concatenate(rows))
        pin_rot6d_identity(stats[key], embodiment["rot6d_raw_dims"])
    np.save(prepared / "normalization_stats.npy", stats)
    write(prepared / "manifest.json", dict(episodes=episodes, seed=42, robot_sha256=file_hash(args.robot / "robot.urdf")))
    manifest = dict(schema="bench2dex_touchwam_native_v3", task_name=TASK, robot_key=SHARPA,
                    source_root=str(recordings), prepared_root="prepared", embodiment=embodiment,
                    source_manifest="prepared/manifest.json", source_manifest_sha256=file_hash(prepared / "manifest.json"),
                    action_stats="prepared/normalization_stats.npy",
                    action_stats_sha256=file_hash(prepared / "normalization_stats.npy"),
                    codec="tactile_intensity_v1", site_names=embodiment["tacmap_sites"],
                    region_names=embodiment["tactile_regions"], sensor_names=["bench2dex_sim"] * 10,
                    encoder_names=["SharpaWave"] * 10, unify_action_map=SHARPA_UNIFY_MAP,
                    tactile_origin="sharpa_box_depth_v1: simulated geometric indentation, not hardware",
                    fps=20, history_rows=[-3, -2, -1, 0], future_rows=list(range(2, 17, 2)),
                    phase2_future_rows=list(range(4, 33, 4)), episodes=episodes)
    write(root / "manifest.json", manifest)
    write(root / "READY.json", {"files": {"manifest.json": file_hash(root / "manifest.json")}})
    try:
        write_stats(root / "manifest.json", "relative", root / "relative.npy")
        windows = _validate(root)
        summary = dict(windows=windows, train=len(index) - len(held_out), val=len(held_out),
                       max_fk_error=max(entry["max_fk_error"] for entry in episodes.values()),
                       active_frames={site: sum(entry["nonzero_sensor_frames"][site] for entry in episodes.values())
                                      for site in embodiment["tacmap_sites"]})
        if not sum(summary["active_frames"].values()):
            raise ValueError("No fingertip observations; refusing an all-blank tactile release")
        write(root / "validation.json", summary)
        files = ("manifest.json", "relative.npy", "validation.json")
        write(root / "READY.json", {"files": {name: file_hash(root / name) for name in files}})
        print(json.dumps(summary, indent=2))
    except BaseException:
        (root / "READY.json").unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
