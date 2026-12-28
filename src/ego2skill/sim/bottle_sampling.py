"""Synchronize bottle observations and command intervals on the audited 1 kHz clock."""

from pathlib import Path

import mujoco
import numpy as np

from ego2skill.tools.io import file_hash, read
from .bottle_ready import RETURN_TOLERANCE_RAD, validate_ready_entries
from .bottle_s2 import BottleS2Scenario


RECORD_HZ = 30


def sample_steps(duration_ms: int, rate_hz: int = RECORD_HZ) -> np.ndarray:
    """Return nearest physical milliseconds for complete fixed-rate intervals.

    Args:
        duration_ms: Number of 1 ms control steps (one fewer than state rows).
        rate_hz: Requested integer observation frequency, 30 for the bottle task.

    Returns:
        Strictly increasing int64 indices, including reset and one terminal
        observation. The nominal time is row / rate_hz; rounding does not
        accumulate across frames.
    """
    if type(rate_hz) is not int or not 1 <= rate_hz <= 1000:
        raise ValueError("Expected an integer observation rate between 1 and 1000 Hz")
    if type(duration_ms) is not int or duration_ms * rate_hz < 1000:
        raise ValueError("Need at least one complete control interval")
    frames = np.arange(duration_ms * rate_hz // 1000 + 1, dtype=np.int64)
    return (frames * 1000 + rate_hz // 2) // rate_hz


def verified_scenario(episode: Path, robot: Path, scene: Path) -> tuple[BottleS2Scenario, dict]:
    """Verify source assets and the accepted episode before resampling its state.

    Returns:
        Authored physical reset factors and the matching manifest entry.

    Raises:
        ValueError: Provenance, physics version or audit evidence does not match.
    """
    manifest = read(episode.parent / "manifest.json")
    validate_ready_entries(manifest)
    entry = read(episode / "result.json")
    if (entry not in manifest["accepted"] or entry["directory"] != episode.name
            or not entry["robot_demo_validated"] or manifest["mujoco"] != mujoco.__version__
            or manifest["robot_xml_sha256"] != file_hash(robot)
            or manifest["scene_assets"].get(scene.name) != file_hash(scene)
            or any(file_hash(scene.parent / name) != digest
                   for name, digest in manifest["scene_assets"].items())):
        raise ValueError("Expected an accepted episode and the original robot and scene assets")
    for name, field in (("trajectory.npz", "trajectory_sha256"), ("audit.json", "audit_sha256"),
                        ("audit.npz", "evidence_sha256")):
        if file_hash(episode / name) != entry[field]:
            raise ValueError(f"Changed episode file: {name}")
    scenario = BottleS2Scenario(**entry["scenario"])
    with np.load(episode / "trajectory.npz", allow_pickle=False) as trajectory:
        joints = trajectory["qpos"][:, :58]
        if (not np.allclose(joints[0], scenario.ready_qpos_rad, atol=1e-8, rtol=0)
                or not np.allclose(joints[-200:], joints[0], atol=RETURN_TOLERANCE_RAD, rtol=0)):
            raise ValueError("Recorded start or return does not match the episode ready pose")
    return scenario, entry
