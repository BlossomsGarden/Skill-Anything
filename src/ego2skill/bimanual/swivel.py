"""Contact-phase analytic IK for the calibrated dual-iiwa7 stand demonstration."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from ego2skill.bimanual.grasp import LOCKED_JOINTS, lock_targets
from ego2skill.tools.io import read, write


BASE = (-0.3622664585085751, -0.6813690498631391, 0., 0.6288430315201787, 0., 0., 0.7775322769560833)
SWIVEL_DEG = (25., 50.)
LENGTH_M = 0.4
WRIST_M = 0.091 + 0.035
APPROACH_FRAME = 68


def _unit(vector: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    if np.any(length < 1e-7):
        raise ValueError("Degenerate elbow plane")
    return vector / length


def _dot(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.sum(first * second, axis=-1)


def _angle(value: np.ndarray) -> np.ndarray:
    return (value + np.pi) % (2 * np.pi) - np.pi


def _arm(poses: np.ndarray, side: int, swivel: float) -> np.ndarray:
    base = np.asarray(BASE)
    mounting = Rotation.from_quat(np.roll(base[3:], -1))
    yaw = mounting.as_rotvec()[2] + (0.5 - side) * np.pi
    shoulder = base[:3] + mounting.apply([0., -0.7 * side, 0.34])
    rotation = Rotation.from_quat(np.roll(poses[:, 3:], -1, axis=1)).as_matrix()
    center = poses[:, :3] - WRIST_M * rotation[:, :, 2] - shoulder
    direction = _unit(center)
    lateral = _unit(np.cross(direction, [0., 0., 1.]))
    upward = np.cross(lateral, direction)
    radius_squared = LENGTH_M**2 - 0.25 * _dot(center, center)
    if np.any(radius_squared <= 0):
        raise ValueError(f"Unreachable wrist on side {side}")
    offset = np.sqrt(radius_squared[:, None]) * (np.cos(swivel) * upward + np.sin(swivel) * lateral)
    upper = (center / 2 + offset) / LENGTH_M
    lower = (center / 2 - offset) / LENGTH_M
    normal = _unit(np.cross(lower, upper))
    third_axis = np.cross(normal, upper)
    fourth_axis = np.cross(normal, lower)
    shoulder_flip = np.pi if side == 0 else 0.
    elbow_flip = np.pi if side == 1 else 0.
    return np.column_stack((
        _angle(np.arctan2(upper[:, 1], upper[:, 0]) - yaw + shoulder_flip),
        (2 * side - 1) * np.arccos(np.clip(upper[:, 2], -1., 1.)) - 1.570796,
        _angle(np.arctan2(normal[:, 2], -third_axis[:, 2]) + shoulder_flip + elbow_flip),
        (1 - 2 * side) * np.arccos(np.clip(_dot(upper, lower), -1., 1.)),
        _angle(np.arctan2(_dot(normal, rotation[:, :, 2]), _dot(fourth_axis, rotation[:, :, 2])) + elbow_flip),
        np.arccos(np.clip(_dot(lower, rotation[:, :, 2]), -1., 1.)),
        _angle(np.arctan2(_dot(lower, rotation[:, :, 1]), -_dot(lower, rotation[:, :, 0]))),
    ))


def solve(episode: Path, teacher: Path, robot: Path, output: Path,
          clearance: float = 0.055, margin: float = 0.003, smoothing: float = 1.4,
          swivel_deg: tuple[float, float] = SWIVEL_DEG,
          approach_yz: tuple[float, float] = (0., 0.), pinky_margin: float = 0.) -> None:
    """Generate a new grasp program and arm trajectory without editing the source.

    Args:
        episode: Verified stand teacher dataset with world wrist observations.
        teacher: Floating-wrist program.json with frozen targets and phase times.
        robot: Compiled dual-arm model directory with URDF drive layout.
        output: New directory for a candidate, not an accepted demonstration.
        clearance: Left pre-grasp retreat along negative world X, in metres.
        margin: Left finger target margin from soft joint stops, in radians.
        smoothing: Gaussian command smoothing width in 30 Hz frames.
        swivel_deg: Left and right elbow plane angles in degrees.
        approach_yz: Left wrist pre-contact world Y and Z offsets in metres.
        pinky_margin: Minimum commanded left pinky PIP stop clearance in radians.

    Raises:
        ValueError: Wrong source, unreachable arm, invalid limits or infeasible knots.
    """
    import mujoco

    if not 0 <= clearance <= 0.12 or not 0 <= margin <= 0.04 or not 0 < smoothing <= 4.:
        raise ValueError("Invalid approach or smoothing parameters")
    layout = read(robot / "layout.json")
    model = mujoco.MjModel.from_binary_path(str(robot / "scene.mjb"))
    source = read(teacher)
    program = lock_targets(source)
    with np.load(episode) as archive:
        clock = archive["time_s"]
        wrists = archive["wrist_pose_world"].astype(float)
        if list(archive["hand_names"]) != ["left", "right"] or wrists.shape != (189, 2, 7):
            raise ValueError("Expected the two-handed stand example")
    if (not np.allclose(clock, np.arange(189) / 30.) or not np.isfinite(wrists).all()
            or not np.allclose(clock[[0, -1]], program["interval"])):
        raise ValueError("Teacher poses or clock mismatch")
    right = program["hands"]["right"]
    thumb = right["joint_names"].index("right__right_thumb_MCP_FE")
    opposition = right["joint_names"].index("right__right_thumb_CMC_AA")
    shift = np.array([0.0005, -0.0005, 0.0009])
    for stamp, joints, pose in zip(right["time"], right["joints"], right["poses"], strict=True):
        joints[thumb] = 0.45
        joints[opposition] += 0.05 * float(np.clip((stamp - 4.) / 0.5, 0, 1))
        pose[:3] = (np.asarray(pose[:3]) + np.clip((stamp - 4.5) * 2, 0, 1) * shift).tolist()
    wrists[:, 1, :3] += np.clip((clock[:, None] - 4.5) * 2, 0, 1) * shift
    left = program["hands"]["left"]
    if not 0 <= pinky_margin <= 0.04:
        raise ValueError("Invalid pinky clearance")
    for column, joint in enumerate(left["joint_names"]):
        if joint.endswith(LOCKED_JOINTS):
            continue
        low, high = model.joint(joint).range
        inset = max(margin, pinky_margin) if joint.endswith("left_pinky_PIP") else margin
        for targets in left["joints"]:
            targets[column] = float(np.clip(targets[column], low + inset, high - inset))
    wrists[:APPROACH_FRAME, 0] = wrists[APPROACH_FRAME, 0]
    retreat = np.clip((clock[APPROACH_FRAME] - clock) / 0.55, 0., 1.)
    if not np.isfinite([*swivel_deg, *approach_yz]).all() or len(swivel_deg) != 2 or len(approach_yz) != 2:
        raise ValueError("Expected two finite swivel angles and two wrist offsets")
    blend = retreat**2 * (3. - 2. * retreat)
    wrists[:, 0, :3] += blend[:, None] * np.array([-clearance, *approach_yz])
    arms = np.stack([_arm(wrists[:, side], side, np.deg2rad(angle))
                     for side, angle in enumerate(swivel_deg)], axis=1)
    arms = gaussian_filter1d(arms, smoothing, axis=0, mode="nearest")
    indices = np.r_[0:7, 27:34]
    limits = model.jnt_range[model.actuator_trnid[indices, 0]]
    values = arms.reshape(len(clock), 14)
    velocity = np.asarray(layout["speed_rad_s"])[indices]
    peak = (np.abs(np.diff(values, axis=0)) / np.diff(clock)[:, None] / velocity).max()
    if not np.isfinite(peak) or peak > 1 or np.any(values < limits[:, 0]) or np.any(values > limits[:, 1]):
        raise ValueError(f"Invalid arm branch, peak knot speed ratio: {peak}")
    names = np.asarray(layout["active"])[indices].reshape(2, 7)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "program.json", program)
    np.savez_compressed(output / "ik.npz", base_pose=BASE, arm_q=arms, time_s=clock,
                        arm_joint_names=names, target_wrist_pose_world=wrists)
    write(output / "proposal.json", dict(clearance_m=clearance, margin_rad=margin, smoothing_frames=smoothing,
                                         swivel_deg=swivel_deg, approach_yz_m=approach_yz, pinky_margin_rad=pinky_margin,
                                         peak_knot_speed_ratio=float(peak)))


def main() -> None:
    """Write a stand-specific candidate for independent dynamic validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("episode", "teacher", "robot", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--clearance", type=float, default=0.055)
    parser.add_argument("--margin", type=float, default=0.003)
    parser.add_argument("--smoothing", type=float, default=1.4)
    solve(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
