"""Extract measured hand observations and aligned native MuJoCo commands."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def _hand_indices(model: mujoco.MjModel, side: str) -> tuple[int, int, np.ndarray, np.ndarray, list[str], np.ndarray]:
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_root")
    target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_target")
    if root < 0 or model.jnt_type[root] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"Missing free joint {side}_root")
    if target < 0 or model.body_mocapid[target] < 0:
        raise ValueError(f"Missing mocap body {side}_target")

    actuator_ids = []
    joint_ids = []
    names = []
    for actuator_id in range(model.nu):
        if model.actuator_trntype[actuator_id] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        joint_id = int(model.actuator_trnid[actuator_id, 0])
        joint_name = model.joint(joint_id).name
        if not joint_name.startswith(f"{side}__"):
            continue
        if (model.actuator(actuator_id).name != joint_name
                or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError(f"Invalid hand actuator for {joint_name}")
        actuator_ids.append(actuator_id)
        joint_ids.append(joint_id)
        names.append(joint_name)
    if len(joint_ids) != 22 or len(set(joint_ids)) != 22:
        raise ValueError(f"Expected 22 distinct actuated joints for {side}")

    joint_ids = np.asarray(joint_ids, dtype=int)
    actuator_ids = np.asarray(actuator_ids, dtype=int)
    bounds = model.jnt_range[joint_ids].copy()
    bounds[~model.jnt_limited[joint_ids].astype(bool)] = (-np.pi, np.pi)
    limited = model.actuator_ctrllimited[actuator_ids].astype(bool)
    bounds[limited, 0] = np.maximum(bounds[limited, 0], model.actuator_ctrlrange[actuator_ids[limited], 0])
    bounds[limited, 1] = np.minimum(bounds[limited, 1], model.actuator_ctrlrange[actuator_ids[limited], 1])
    if np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError(f"Incompatible joint and control limits for {side}")
    return (int(model.jnt_qposadr[root]), int(model.body_mocapid[target]),
            model.jnt_qposadr[joint_ids].copy(), actuator_ids, names, bounds)


def _check_poses(poses: np.ndarray, label: str) -> None:
    if not np.isfinite(poses).all() or not np.allclose(
        np.linalg.norm(poses[..., 3:], axis=-1), 1.0, atol=1e-5, rtol=0
    ):
        raise ValueError(f"{label} must contain finite positions and unit wxyz quaternions")


def extract_actions(
    model: mujoco.MjModel, trajectory: np.lib.npyio.NpzFile, frames: np.ndarray
) -> dict[str, np.ndarray]:
    """Align measured video-frame hands with the last native command before the next frame.

    Args:
        model: MuJoCo model used to record the trajectory.
        trajectory: Open ``trajectory.npz`` from the native physics rollout.
        frames: Strictly increasing state rows, spanning the entire trajectory.

    Returns:
        Arrays in left, right order: measured ``wrist_pose_world`` (T, 2, 7)
        and ``finger_position_rad`` (T, 2, 22), corresponding absolute
        ``target_wrist_pose_world`` (T-1, 2, 7) and ``target_finger_rad``
        (T-1, 2, 22), and ``action`` (T-1, 2, 28). Each action contains
        target-minus-measured world xyz, world-frame rotation vector, and
        absolute finger targets. ``control_step_index`` records the native
        command row used for each action; ``frames``, ``hand_names``, and
        ``finger_joint_names`` retain the observation and joint order.

    Raises:
        ValueError: If layout, state alignment, poses, or targets are invalid.
    """
    frames = np.asarray(frames)
    if (frames.ndim != 1 or not np.issubdtype(frames.dtype, np.integer)
            or len(frames) < 2 or frames[0] != 0
            or np.any(frames[1:] <= frames[:-1])):
        raise ValueError("frames must be increasing integer state rows starting at 0")
    required = {"state", "state_spec", "qpos", "hand_poses", "hands", "ctrl", "mocap_pos", "mocap_quat"}
    missing = required - set(trajectory.files)
    if missing:
        raise ValueError(f"Missing trajectory fields: {sorted(missing)}")
    if (model.nu != 44 or model.nmocap != 2
            or list(trajectory["hands"]) != ["left", "right"]):
        raise ValueError("Expected 44 hand actuators and left/right trajectory hands")

    state = trajectory["state"]
    qpos = trajectory["qpos"]
    hand_poses = trajectory["hand_poses"]
    ctrl = trajectory["ctrl"]
    mocap_pos = trajectory["mocap_pos"]
    mocap_quat = trajectory["mocap_quat"]
    spec = int(trajectory["state_spec"])
    if spec != int(mujoco.mjtState.mjSTATE_INTEGRATION):
        raise ValueError("Trajectory must contain native integration states")
    state_count = len(state)
    step_count = state_count - 1
    if (frames[-1] != step_count
            or state.shape != (state_count, mujoco.mj_stateSize(model, spec))
            or qpos.shape != (state_count, model.nq) or hand_poses.shape != (state_count, 2, 7)
            or ctrl.shape != (step_count, model.nu) or mocap_pos.shape != (step_count, 2, 3)
            or mocap_quat.shape != (step_count, 2, 4)):
        raise ValueError("Trajectory state or command dimensions do not match the model")
    if not np.allclose(state[frames, 1:1 + model.nq], qpos[frames], atol=1e-8, rtol=0):
        raise ValueError("Trajectory state and qpos rows are misaligned")

    step_index = frames[1:] - 1
    wrist = hand_poses[frames].copy()
    finger = np.empty((len(frames), 2, 22), dtype=float)
    target_wrist = np.empty((len(step_index), 2, 7), dtype=float)
    target_finger = np.empty((len(step_index), 2, 22), dtype=float)
    joint_names = []
    for hand_index, side in enumerate(("left", "right")):
        root_address, mocap_id, joint_addresses, actuator_ids, names, bounds = _hand_indices(model, side)
        if not np.allclose(wrist[:, hand_index], qpos[frames, root_address:root_address + 7], atol=1e-8, rtol=0):
            raise ValueError(f"{side} measured wrist does not match qpos")
        finger[:, hand_index] = qpos[frames[:, None], joint_addresses]
        target_wrist[:, hand_index, :3] = mocap_pos[step_index, mocap_id]
        target_wrist[:, hand_index, 3:] = mocap_quat[step_index, mocap_id]
        target_finger[:, hand_index] = ctrl[step_index[:, None], actuator_ids]
        targets = target_finger[:, hand_index]
        if (not np.isfinite(finger[:, hand_index]).all() or not np.isfinite(targets).all()
                or np.any(targets < bounds[:, 0] - 1e-8)
                or np.any(targets > bounds[:, 1] + 1e-8)):
            raise ValueError(f"{side} finger observations or targets are invalid/outside limits")
        joint_names.append(names)

    _check_poses(wrist, "Measured wrist poses")
    _check_poses(target_wrist, "Target wrist poses")
    current_quat = np.roll(wrist[:-1, :, 3:], -1, axis=-1)
    target_quat = np.roll(target_wrist[:, :, 3:], -1, axis=-1)
    world_rotation = (Rotation.from_quat(target_quat.reshape(-1, 4))
                      * Rotation.from_quat(current_quat.reshape(-1, 4)).inv())
    rotation_delta = world_rotation.as_rotvec().reshape(-1, 2, 3)
    action = np.concatenate((target_wrist[:, :, :3] - wrist[:-1, :, :3],
                             rotation_delta, target_finger), axis=-1)
    return dict(frames=frames.copy(), hand_names=np.asarray(["left", "right"]),
                finger_joint_names=np.asarray(joint_names), wrist_pose_world=wrist,
                finger_position_rad=finger, control_step_index=step_index.copy(),
                target_wrist_pose_world=target_wrist, target_finger_rad=target_finger,
                action=action)
