"""Simulate an unassisted, force-limited S2 stand scene at 1 kHz.

The input targets are absolute joint angles in the 58-channel policy order.
States and contacts include the initial state, while commands describe the
transitions between consecutive states. The supplied model is never edited.
"""

import mujoco
import numpy as np

from ego2skill.tactile.contacts import STAND
from .s2 import _layout
from .s2_actions import JOINT_NAMES


_SIDES = ("left", "right")
_ARM = np.arange(14)
_COLLISION_BODIES = (
    "base_link", "lift_Link", "waist_Link", "neck_yaw_Link", "neck_pitch_Link",
    *(f"{part}_{side}" for side in ("L", "R")
      for part in ("Base", *(f"Link{index}" for index in range(1, 8)))),
)


def _validate(model: mujoco.MjModel, initial_qpos: np.ndarray,
              targets: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    if (model.nq != 72 or model.nv != 71 or model.nu != 58
            or model.nmocap or model.neq or model.nflex
            or not np.isclose(model.opt.timestep, 0.001, rtol=0, atol=1e-12)):
        raise ValueError("Expected a 1 kHz, fixed-torso S2 scene with one free stand")
    layout = _layout(model)
    if tuple(layout["active"]) != JOINT_NAMES:
        raise ValueError("S2 policy joint order differs from JOINT_NAMES")
    start = np.asarray(initial_qpos, dtype=float)
    desired = np.asarray(targets, dtype=float)
    if (start.shape != (72,) or desired.ndim != 2 or desired.shape[1] != 58
            or not np.isfinite(start).all() or not np.isfinite(desired).all()):
        raise ValueError("Expected finite initial_qpos [72] and targets [N,58]")
    if not desired.shape[0]:
        raise ValueError("targets must contain at least one 1 ms transition")
    lower, upper = np.asarray(layout["bounds_rad"]).T
    if np.any(desired < lower - 1e-10) or np.any(desired > upper + 1e-10):
        raise ValueError("S2 absolute targets exceed joint or control limits")
    actuators = np.asarray(layout["control_indices"], dtype=int)
    joints = model.actuator_trnid[actuators, 0]
    if (not model.actuator_forcelimited[actuators].all()
            or not model.jnt_actfrclimited[joints].all()
            or np.any(model.body_gravcomp)
            or np.any(model.actuator_gear[actuators, 0] != 1)
            or np.any(model.actuator_gaintype[actuators] != mujoco.mjtGain.mjGAIN_FIXED)
            or np.any(model.actuator_biastype[actuators] != mujoco.mjtBias.mjBIAS_AFFINE)):
        raise ValueError("Expected unassisted S2 position drives with joint and actuator force caps")
    caps = model.actuator_forcerange[actuators, 1]
    if (not np.isfinite(caps).all() or np.any(caps <= 0)
            or not np.allclose(model.actuator_forcerange[actuators, 0], -caps)
            or not np.allclose(model.jnt_actfrcrange[joints], model.actuator_forcerange[actuators])):
        raise ValueError("S2 actuator and joint torque caps disagree")
    gains = model.actuator_gainprm[actuators[_ARM], 0]
    damping = -model.actuator_biasprm[actuators[_ARM], 2]
    if (not np.isfinite(gains).all() or np.any(gains <= 0)
            or not np.isfinite(damping).all() or np.any(damping < 0)):
        raise ValueError("Invalid S2 arm position gains or velocity feedback")
    for name in _COLLISION_BODIES:
        body = model.body(name).id
        if not any(model.geom_bodyid[geom] == body
                   and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
                   and model.geom_contype[geom] and model.geom_conaffinity[geom]
                   for geom in range(model.ngeom)):
            raise ValueError(f"Missing active S2 collision mesh on {name}")
    root = model.body("rightRail").id
    if (model.joint("rightRail_free").type != mujoco.mjtJoint.mjJNT_FREE
            or any(model.body_rootid[model.body(name).id] != root for name in STAND)
            or model.body("bench").id == root):
        raise ValueError("Expected a freely moving, connected stand above a separate bench")
    return layout, start, desired


def simulate(model: mujoco.MjModel, initial_qpos: np.ndarray,
             targets: np.ndarray, *, control_interval_ms: int = 1) -> dict[str, np.ndarray]:
    """Integrate absolute S2 commands without resetting or modifying the model.

    Args:
        model: Compiled S2 v6 training scene with active collision meshes,
            58 torque-limited position drives, and a free Bench2Dex stand.
        initial_qpos: Initial joint/free-body configuration, shape ``(72,)``.
            The free-joint quaternions must already be valid.
        targets: Absolute radians in `JOINT_NAMES` order, shape ``(N,58)``.
            Each row is a 1 ms planner target. In held-control mode, only the
            first row of each control interval is issued to the actuator.
        control_interval_ms: Duration of one zero-order-held command. Defaults
            to the legacy 1 ms controller; the 20 Hz policy uses 50 ms.

    Returns:
        Arrays with ``N+1`` initial-plus-post-step states: ``qpos`` (72),
        ``qvel`` (71), ``time_s``, ``hand_poses`` (2,7), ``object_poses``
        (8,7), ``direct_contact_force`` (2,8) in N, ``penetration`` in m,
        ``bench_contact``, ``forbidden_contact`` and ``support_force_n``.
        ``true_support`` means direct right-hand/rightRail normal load exceeds
        0.01 N; it does not count bench or other indirect support. Per-transition
        ``ctrl`` and ``joint_targets_rad`` are ``(N,58)``; ``drive_torque_nm``
        is the actual capped actuator torque. ``joint_names``, ``hands``, and
        ``objects`` label the channel and contact axes. ``state``/``state_spec``
        and empty mocap arrays allow integration-state replay. All loads are
        simulated contact normal forces, not measured tactile pressure.

    Raises:
        ValueError: Input dimensions, physical scene, actuator limits or
            absolute targets violate the S2 contract.
        RuntimeError: Integration becomes nonfinite, externally assisted,
            departs from the 1 kHz clock, or raises a MuJoCo warning.
    """
    layout, start, desired = _validate(model, initial_qpos, targets)
    steps = len(desired)
    if type(control_interval_ms) is not int or control_interval_ms < 1:
        raise ValueError("Expected a positive integer control interval")
    data = mujoco.MjData(model)
    data.qpos[:] = start
    actuators = np.asarray(layout["control_indices"], dtype=int)
    data.ctrl[actuators] = desired[0]
    mujoco.mj_forward(model, data)
    joints = model.actuator_trnid[actuators, 0]
    qpos_indices = np.asarray(layout["qpos_indices"], dtype=int)
    dofs = model.jnt_dofadr[joints]
    gains = model.actuator_gainprm[actuators[_ARM], 0]
    damping = -model.actuator_biasprm[actuators[_ARM], 2] / gains
    lower, upper = model.actuator_ctrlrange[actuators].T
    stand_bodies = np.asarray([model.body(name).id for name in STAND])
    stand_index = {int(body): index for index, body in enumerate(stand_bodies)}
    hand_bodies = {body: hand for body in range(model.nbody)
                   for hand, side in enumerate(_SIDES)
                   if model.body(body).name.startswith(side + "_")}
    palm_bodies = [model.body(f"{side}_hand_C_MC").id for side in _SIDES]
    forbidden_bodies = {model.body(name).id for name in _COLLISION_BODIES}
    bench = model.body("bench").id
    clock = np.arange(steps + 1, dtype=float) * 0.001
    spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    rows = dict(
        time_s=clock, time=clock.copy(),
        qpos=np.empty((steps + 1, model.nq)), qvel=np.empty((steps + 1, model.nv)),
        joint_position=np.empty((steps + 1, 58)),
        state=np.empty((steps + 1, mujoco.mj_stateSize(model, spec))),
        state_spec=np.asarray(spec),
        ctrl=np.empty((steps, 58)),
        joint_targets_rad=np.repeat(desired[::control_interval_ms], control_interval_ms, axis=0)[:steps],
        drive_torque_nm=np.empty((steps, 58)),
        joint_names=np.asarray(JOINT_NAMES), hands=np.asarray(_SIDES), objects=np.asarray(STAND),
        hand_poses=np.empty((steps + 1, 2, 7)),
        object_poses=np.empty((steps + 1, len(STAND), 7)),
        direct_contact_force=np.zeros((steps + 1, 2, len(STAND))),
        penetration=np.zeros(steps + 1), bench_contact=np.zeros(steps + 1, dtype=bool),
        forbidden_contact=np.zeros(steps + 1, dtype=bool),
        forbidden_contact_depth_m=np.zeros(steps + 1),
        support_force_n=np.zeros(steps + 1), true_support=np.zeros(steps + 1, dtype=bool),
        mocap_pos=np.empty((steps, 0, 3)), mocap_quat=np.empty((steps, 0, 4)),
    )
    wrench = np.empty(6)
    for step in range(steps + 1):
        if step:
            if (step - 1) % control_interval_ms == 0:
                target = rows["joint_targets_rad"][step - 1]
                previous = (start[qpos_indices] if step == 1 else
                            rows["joint_targets_rad"][step - 1 - control_interval_ms])
                velocity = (target[_ARM] - previous[_ARM]) / (0.001 * control_interval_ms)
                command = target.copy()
                command[_ARM] += damping * velocity + data.qfrc_bias[dofs[_ARM]] / gains
                np.clip(command, lower, upper, out=command)
                data.ctrl[actuators] = command
            rows["ctrl"][step - 1] = data.ctrl[actuators]
            mujoco.mj_step(model, data)
            rows["drive_torque_nm"][step - 1] = data.qfrc_actuator[dofs]
            mujoco.mj_forward(model, data)
        if (not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all()
                or abs(data.time - clock[step]) > 1e-8
                or data.xfrc_applied.any() or data.qfrc_applied.any()
                or data.warning.number.any()):
            raise RuntimeError(f"Invalid or externally assisted S2 state at step {step}")
        mujoco.mj_getState(model, data, rows["state"][step], spec)
        rows["qpos"][step] = data.qpos
        rows["qvel"][step] = data.qvel
        rows["joint_position"][step] = data.qpos[qpos_indices]
        for key, bodies in (("hand_poses", palm_bodies), ("object_poses", stand_bodies)):
            rows[key][step, :, :3] = data.xpos[bodies]
            rows[key][step, :, 3:] = data.xquat[bodies]
        for index, contact in enumerate(data.contact):
            first, second = (int(body) for body in model.geom_bodyid[contact.geom])
            depth = max(0., -float(contact.dist))
            rows["penetration"][step] = max(rows["penetration"][step], depth)
            if first in forbidden_bodies or second in forbidden_bodies or bench in (first, second):
                rows["forbidden_contact"][step] = True
                rows["forbidden_contact_depth_m"][step] = max(
                    rows["forbidden_contact_depth_m"][step], depth)
                if bench in (first, second) and (first in stand_index or second in stand_index):
                    rows["bench_contact"][step] = True
            hand = hand_bodies.get(first)
            part = stand_index.get(second)
            if hand is None or part is None:
                hand = hand_bodies.get(second)
                part = stand_index.get(first)
            if hand is not None and part is not None:
                mujoco.mj_contactForce(model, data, index, wrench)
                rows["direct_contact_force"][step, hand, part] += max(0., wrench[0])
        rows["support_force_n"][step] = rows["direct_contact_force"][step, 1, 0]
        rows["true_support"][step] = rows["support_force_n"][step] > 0.01
    if np.any(np.abs(rows["drive_torque_nm"]) > model.actuator_forcerange[actuators, 1] + 1e-8):
        raise RuntimeError("Recorded S2 drive torque exceeds an actuator force cap")
    rows["contact_force"] = rows["direct_contact_force"]
    return rows
