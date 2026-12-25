"""Lock two Sharpa hand targets and refit floating wrists against a teacher grasp."""

from copy import deepcopy

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ego2skill.tools.hand import hand_nodes
from ego2skill.tools.motion import quaternion, rotation


LOCKED_JOINTS = ("thumb_MCP_AA", "pinky_CMC")


def lock_targets(program: dict, sides: tuple[str, ...] = ("left", "right")) -> dict:
    """Return a copy with both requested targets set to zero at every command knot.

    Args:
        program: Source-clock two-hand program in Sharpa joint order.
        sides: Hands to lock for an isolated comparison or the final proposal.

    Returns:
        Copied program with unchanged times, poses, phases and other joints.

    Raises:
        ValueError: A requested hand or joint is missing or zero is out of range.
    """
    candidate = deepcopy(program)
    for side in sides:
        if side not in ("left", "right") or side not in candidate["hands"]:
            raise ValueError(f"Unknown hand: {side}")
        hand = candidate["hands"][side]
        joints = np.asarray(hand["joints"], dtype=float)
        if joints.shape != (len(hand["time"]), len(hand["joint_names"])):
            raise ValueError(f"Invalid {side} joint commands")
        for suffix in LOCKED_JOINTS:
            name = f"{side}__{side}_{suffix}"
            if hand["joint_names"].count(name) != 1:
                raise ValueError(f"Missing unique {name}")
            joints[:, hand["joint_names"].index(name)] = 0.0
        hand["joints"] = joints.tolist()
    return candidate


def refit_wrist(scene, teacher: dict, candidate: dict, side: str,
                position_weight: float = 0.15, angle_weight: float = 0.003) -> dict:
    """Refit a floating wrist to retain teacher hand landmarks after joint locking.

    This solves only the requested hand's wrist at its existing command knots.
    It preserves the locked joint targets, all phase times and the teacher's
    remaining finger commands. The caller must verify contact by a fresh
    physical rollout; kinematic fit alone does not establish a stable grasp.

    Args:
        scene: Disposable MuJoCo scene with the original hand model.
        teacher: Original successful program used for world-space landmarks.
        candidate: Locked program, left unchanged by this function.
        side: Hand whose floating wrist is refitted.
        position_weight: Wrist translation regularization relative to landmarks.
        angle_weight: Wrist rotation regularization relative to landmarks.

    Returns:
        A copied program with refitted poses for the requested hand.

    Raises:
        ValueError: Knot schedules or joint orders differ, or locks are not zero.
    """
    original = teacher["hands"][side]
    locked = candidate["hands"][side]
    if original["time"] != locked["time"] or original["joint_names"] != locked["joint_names"]:
        raise ValueError(f"{side} teacher and candidate command schedules differ")
    joint_indices = [locked["joint_names"].index(f"{side}__{side}_{name}") for name in LOCKED_JOINTS]
    if not np.all(np.asarray(locked["joints"])[:, joint_indices] == 0):
        raise ValueError(f"{side} targets must be locked before refitting")
    fitted = deepcopy(candidate)
    hand = scene.hand(side)
    saved_qpos = scene.d.qpos.copy()
    poses = []
    try:
        for teacher_pose, teacher_joints, locked_joints in zip(
                original["poses"], original["joints"], locked["joints"]):
            teacher_pose = np.asarray(teacher_pose, dtype=float)
            scene.d.qpos[hand["root_qa"]:hand["root_qa"] + 7] = teacher_pose
            scene.d.qpos[hand["qa"]] = teacher_joints
            mujoco.mj_kinematics(scene.m, scene.d)
            landmarks = hand_nodes(scene, side)
            original_orientation = rotation(teacher_pose[3:])

            def residual(delta: np.ndarray) -> np.ndarray:
                pose = np.r_[teacher_pose[:3] + delta[:3],
                             quaternion(Rotation.from_rotvec(delta[3:]) * original_orientation)]
                scene.d.qpos[hand["root_qa"]:hand["root_qa"] + 7] = pose
                scene.d.qpos[hand["qa"]] = locked_joints
                mujoco.mj_kinematics(scene.m, scene.d)
                error = hand_nodes(scene, side) - landmarks
                return np.r_[error.ravel(), position_weight * delta[:3],
                             angle_weight * delta[3:]]

            solution = least_squares(residual, np.zeros(6), max_nfev=30)
            poses.append(np.r_[teacher_pose[:3] + solution.x[:3],
                               quaternion(Rotation.from_rotvec(solution.x[3:]) * original_orientation)].tolist())
    finally:
        scene.d.qpos[:] = saved_qpos
        mujoco.mj_forward(scene.m, scene.d)
    fitted["hands"][side]["poses"] = poses
    return fitted
