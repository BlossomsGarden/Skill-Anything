"""Compare geometric fingertip maps to two distinct force signals on audited S2 poses."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from ego2skill.tools.io import file_hash, read, write
from ego2skill.touchwam.tacmap import Tacmap

from .bottle_s2 import BottleS2Scenario, build_bottle_s2


def _timeline(output: Path, names: list[str], signals: np.ndarray, steps: np.ndarray) -> None:
    colors = ("#e57d35", "#306eac", "#009c83")
    canvas = Image.new("RGB", (1080, 510), "#f4f7fb")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 12), "S2 / bottle   |   20 Hz pose samples   |   force thresholds: 0.01 N", fill="#172b41")
    for index, label in enumerate(("Finger vs object", "Scalar site", "Geometric map")):
        draw.text((155 + 240 * index, 38), label, fill=colors[index])
    for finger, name in enumerate(names):
        top = 67 + finger * 41
        draw.text((15, top + 6), name.removesuffix("_touch"), fill="#172b41")
        for channel, color in enumerate(colors):
            row = top + channel * 10
            draw.rectangle((155, row, 155 + 2 * len(steps), row + 7), fill="#dfe6ef")
            for column in np.flatnonzero(signals[:, finger, channel]):
                left = 155 + 2 * int(column)
                draw.rectangle((left, row, left + 1, row + 7), fill=color)
    for index in range(0, len(steps), 40):
        draw.text((155 + 2 * index, 480), f"{steps[index] / 1000:g}s", fill="#172b41")
    canvas.save(output / "timeline.png")


def probe(episode: Path, robot: Path, scene: Path, sensor_dir: Path, output: Path) -> dict:
    """Sample an accepted rollout without treating its 1 kHz drive as a held command.

    Args:
        episode: Candidate directory with trajectory, replay evidence and result.
        robot: Fixed 58-drive robot XML used for the collection.
        scene: Source scene with bottle and cap collision geometry.
        sensor_dir: Sharpa TH/4F point and normal grid directory.
        output: New directory for aligned per-finger diagnostics and timeline.

    Returns:
        Counts per finger at 50 ms intervals, including reset. A positive map
        means nonzero quantized geometric depth, not a measured contact force.

    Raises:
        ValueError: The candidate is unverified or its immutable inputs differ.
    """
    if output.exists():
        raise FileExistsError(output)
    manifest = read(episode.parent / "manifest.json")
    entry = read(episode / "result.json")
    if (entry not in manifest["accepted"] or not entry["robot_demo_validated"]
            or manifest["mujoco"] != mujoco.__version__
            or manifest["robot_xml_sha256"] != file_hash(robot)
            or manifest["scene_assets"].get(scene.name) != file_hash(scene)
            or any(file_hash(scene.parent / name) != digest
                   for name, digest in manifest["scene_assets"].items())):
        raise ValueError("Expected the accepted episode and original scene assets")
    for name, key in (("trajectory.npz", "trajectory_sha256"), ("audit.json", "audit_sha256"),
                      ("audit.npz", "evidence_sha256")):
        if file_hash(episode / name) != entry[key]:
            raise ValueError(f"Changed episode file: {name}")
    model, data = build_bottle_s2(robot, scene_xml=scene, scenario=BottleS2Scenario(**entry["scenario"]))
    sensor = Tacmap(model, sensor_dir)
    with np.load(episode / "trajectory.npz") as trajectory, np.load(episode / "audit.npz") as evidence:
        poses = trajectory["qpos"][::50]
        steps = np.arange(len(poses)) * 50
        if (not np.array_equal(evidence["time_ms"][::50], steps)
                or not np.array_equal(trajectory["time_s"][::50], steps / 1000)):
            raise ValueError("Mismatched 1 kHz replay clock")
        names = evidence["scalar_touch_names"].tolist()
        channels = evidence["contact_names"].tolist()
        targets = [name.removesuffix("_touch") + ("_bottle" if name.startswith("left_") else "_cap")
                   for name in names]
        site = evidence["scalar_touch_n"][::50]
        force = evidence["contact_normal_force_n"][::50, [channels.index(name) for name in targets]]
    pixels = np.zeros_like(site, dtype=int)
    overlaps = np.zeros_like(pixels)
    depths = np.zeros_like(pixels)
    maxima = np.zeros_like(site)
    for index, pose in enumerate(poses):
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        _, diagnostic = sensor.sample_with_diagnostics(data)
        if [f"{item.side}_{item.finger}_touch" for item in diagnostic] != names:
            raise ValueError("Misaligned Sharpa sensor order")
        pixels[index] = [item.nonzero_pixels for item in diagnostic]
        overlaps[index] = [item.overlapping_grid_points for item in diagnostic]
        depths[index] = [item.valid_depth_points for item in diagnostic]
        maxima[index] = [item.max_raw_depth_m for item in diagnostic]
    loaded = force > 0.01
    active = pixels > 0
    rows = {}
    for index, name in enumerate(names):
        mask = loaded[:, index]
        rows[name] = dict(loaded=int(mask.sum()), scalar=int((site[:, index] > 0.01).sum()),
                          map=int(active[:, index].sum()), both=int((mask & active[:, index]).sum()),
                          loaded_without_overlap=int((mask & (overlaps[:, index] == 0)).sum()),
                          loaded_depth_filtered=int((mask & (overlaps[:, index] > 0)
                                                     & (depths[:, index] == 0)).sum()),
                          loaded_quantized_out=int((mask & (depths[:, index] > 0)
                                                    & ~active[:, index]).sum()))
    result = dict(candidate=entry["index"], trajectory_sha256=entry["trajectory_sha256"],
                  evidence_sha256=entry["evidence_sha256"], frames=len(poses), rate_hz=20,
                  force_threshold_n=0.01, frames_with_map=int(active.any(axis=1).sum()),
                  frames_with_finger_load=int(loaded.any(axis=1).sum()), fingers=rows,
                  grids={path.name: file_hash(path) for path in sensor_dir.glob("tactileSensor_map_*.npy")},
                  training_ready=False)
    output.mkdir(parents=True)
    np.savez_compressed(output / "diagnostics.npz", time_ms=steps, names=names, finger_object_n=force,
                        scalar_touch_n=site, nonzero_pixels=pixels, overlap_points=overlaps,
                        depth_points=depths, max_depth_m=maxima)
    _timeline(output, names, np.stack((loaded, site > 0.01, active), axis=-1), steps)
    write(output / "summary.json", result)
    return result


def main() -> None:
    """Run diagnostics on one reviewed episode without modifying the collection."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("episode", "robot-xml", "scene-xml", "sensor-dir", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    probe(args.episode, args.robot_xml, args.scene_xml, args.sensor_dir, args.output)


if __name__ == "__main__":
    main()
