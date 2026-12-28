"""Replay S2 controls from a clean reset and audit the complete bottle action."""

from __future__ import annotations

from itertools import product
import json
from pathlib import Path

import mujoco
import numpy as np

from .bottle_ready import ReadyTarget, check_endpoints
from .bottle_s2 import BottleS2Scenario, reset_bottle_s2
from .bottle_views import EDGE_MARGIN_PX, hands_framed, project_hands


_MIN_TWIST_RAD = 0.75
_MAX_TILT_RAD = 0.15
_CONTACT_MS = 100
_CLEAR_MS = 200
_SETTLE_MS = 200
_REPLAY_TOL = 1e-6
_MAX_DRIFT_M = 0.03
_MAX_RISE_M = 0.01
_MAX_REST_MOTION_M = 0.003
_MIN_HAND_GAP_M = 0.02
_MAX_JOINT_OVERSHOOT_RAD = 0.01
_SATURATION = 0.98
_MAX_SATURATION_FRACTION = 0.005
_MAX_SATURATION_MS = 5
_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
_TOUCH = tuple(f"{side}_{finger}_touch" for side in ("left", "right") for finger in _FINGERS)
_PAIRS = (
    "left_bottle", "right_cap", "left_cap", "right_bottle", "robot_table",
    "bottle_table", "cap_table", "bottle_cap", "other_bottle", "other_cap",
)
_CHANNELS = (*_PAIRS, *(f"left_{finger}_bottle" for finger in _FINGERS),
             *(f"right_{finger}_cap" for finger in _FINGERS))


def longest_run_ms(mask: np.ndarray) -> int:
    """Return the longest consecutive run of true intervals in a 1 kHz mask."""
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def _collision_corners(model: mujoco.MjModel, data: mujoco.MjData, body: int,
                       active: np.ndarray) -> np.ndarray:
    """Transform all collision AABB corners into the rigid object's own frame once."""
    indices = np.flatnonzero(active & (model.geom_bodyid == body))
    bounds = model.geom_aabb[indices]
    signs = np.array(list(product((-1, 1), repeat=3)))
    corners = bounds[:, None, :3] + signs * bounds[:, None, 3:]
    rotations = data.geom_xmat[indices].reshape(-1, 3, 3)
    world = corners @ rotations.transpose(0, 2, 1) + data.geom_xpos[indices, None, :]
    return (world.reshape(-1, 3) - data.xpos[body]) @ data.xmat[body].reshape(3, 3)


def _contact_map(model: mujoco.MjModel, names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index symmetric geom pairs by role and by contacting finger, including pads."""
    table = np.array([model.geom("table").id])
    bottle = np.flatnonzero(names == "bottle")
    cap = np.flatnonzero(names == "cap")
    left = np.flatnonzero(np.char.startswith(names, "left_"))
    right = np.flatnonzero(np.char.startswith(names, "right_"))
    robot = np.flatnonzero((model.geom_bodyid != 0) & ~np.isin(names, ["cap", "bottle"]))
    other = np.setdiff1d(robot, np.union1d(left, right))
    roles = np.full((model.ngeom, model.ngeom), -1, dtype=np.int16)
    fingers = np.full_like(roles, -1)
    for group, target, channel in (
        (left, bottle, "left_bottle"), (right, cap, "right_cap"),
        (left, cap, "left_cap"), (right, bottle, "right_bottle"),
        (robot, table, "robot_table"), (bottle, table, "bottle_table"),
        (cap, table, "cap_table"), (bottle, cap, "bottle_cap"),
        (other, bottle, "other_bottle"), (other, cap, "other_cap"),
    ):
        roles[np.ix_(group, target)] = roles[np.ix_(target, group)] = _CHANNELS.index(channel)
    for side, target, obj in (("left", bottle, "bottle"), ("right", cap, "cap")):
        for finger in _FINGERS:
            group = np.flatnonzero(np.char.startswith(names, f"{side}_{finger}_"))
            channel = _CHANNELS.index(f"{side}_{finger}_{obj}")
            fingers[np.ix_(group, target)] = fingers[np.ix_(target, group)] = channel
    return roles, fingers


def _record_contacts(model: mujoco.MjModel, data: mujoco.MjData,
                     roles: np.ndarray, fingers: np.ndarray,
                     counts: np.ndarray, forces: np.ndarray) -> None:
    """Accumulate solved normal loads in N, excluding inactive proximity pairs."""
    first, second = data.contact.geom.T
    channels = roles[first, second]
    addresses = data.contact.efc_address
    indices = np.flatnonzero((channels >= 0) & (addresses >= 0))
    if not indices.size:
        return
    if model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC:
        normal = data.efc_force[addresses[indices]]
    else:
        normal = np.empty(len(indices))
        wrench = np.empty(6)
        for row, index in enumerate(indices):
            mujoco.mj_contactForce(model, data, int(index), wrench)
            normal[row] = wrench[0]
    finger = fingers[first[indices], second[indices]]
    on_finger = finger >= 0
    groups = np.concatenate((channels[indices], finger[on_finger]))
    weights = np.concatenate((normal, normal[on_finger]))
    counts[:] = np.bincount(groups, minlength=len(_CHANNELS))
    forces[:] = np.bincount(groups, weights, minlength=len(_CHANNELS))


class PinchObserver:
    """Collect simulated thumb and index loads against the cap before a decision."""

    def __init__(self, model: mujoco.MjModel, start_ms: int, end_ms: int) -> None:
        self.model = model
        names = np.array([model.body(body).name for body in model.geom_bodyid])
        self.roles, self.fingers = _contact_map(model, names)
        self.start_ms = start_ms
        self.loads = np.zeros((end_ms - start_ms, 2))
        self.counts = np.zeros(len(_CHANNELS), dtype=int)
        self.forces = np.zeros(len(_CHANNELS))
        self.columns = [_CHANNELS.index("right_thumb_cap"), _CHANNELS.index("right_index_cap")]

    def __call__(self, step: int, data: mujoco.MjData) -> None:
        if step < self.start_ms:
            return
        self.forces.fill(0)
        _record_contacts(self.model, data, self.roles, self.fingers, self.counts, self.forces)
        self.loads[step - self.start_ms] = self.forces[self.columns]


def _hand_gaps(centers: np.ndarray, radii: np.ndarray, positions: np.ndarray,
               rotations: np.ndarray, corners: list[np.ndarray]) -> np.ndarray:
    """Bound hand separation using hand geom spheres and object-local boxes."""
    gaps = []
    for index, points in enumerate(corners):
        offsets = centers - positions[:, index, None, :]
        local = offsets @ rotations[:, index]
        nearest = np.clip(local, points.min(axis=0), points.max(axis=0))
        gaps.append((np.linalg.norm(local - nearest, axis=2) - radii).min(axis=1))
    return np.minimum(*gaps)


def _replay(model: mujoco.MjModel, scenario: BottleS2Scenario, controls: np.ndarray,
            states: np.ndarray) -> dict[str, np.ndarray]:
    """Compare every qpos to the reference without feeding it into dynamics.

    Single-stage mj_step leaves transforms and constraint forces at the start
    of the interval. Evaluate the terminal state once with mj_forward.
    """
    data = mujoco.MjData(model)
    reset_bottle_s2(model, data, scenario)
    bodies = [model.body(name).id for name in ("bottle", "cap")]
    names = np.array([model.body(body).name for body in model.geom_bodyid])
    roles, fingers = _contact_map(model, names)
    active = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    active[model.pair_geom1] = True
    active[model.pair_geom2] = True
    corners = [_collision_corners(model, data, body, active) for body in bodies]
    hands = [np.flatnonzero(active & np.char.startswith(names, side))
             for side in ("left_", "right_")]
    steps = len(controls)
    frames = steps + 1
    tail = min(steps, _SETTLE_MS)
    hand_centers = [np.empty((tail, len(indices), 3)) for indices in hands]
    positions = np.empty((frames, 2, 3))
    rotations = np.empty((frames, 2, 3, 3))
    errors = np.empty(frames)
    counts = np.zeros((frames, len(_CHANNELS)), dtype=np.int32)
    forces = np.zeros_like(counts, dtype=float)
    touch = np.empty((frames, len(_TOUCH)))
    sensor_indices = [model.sensor(name).adr[0] for name in _TOUCH]
    drive = np.empty_like(controls, dtype=float)
    joint_force = np.empty_like(drive)
    robot = np.empty((frames, 58))
    joints = model.actuator_trnid[:, 0]
    dofs = model.jnt_dofadr[joints]
    applied = np.zeros(frames, dtype=bool)
    endpoints = []
    palms = []
    for frame in range(frames):
        errors[frame] = np.max(np.abs(data.qpos - states[frame]))
        robot[frame] = data.qpos[:58]
        if frame < steps:
            data.ctrl[:] = controls[frame]
            mujoco.mj_step(model, data)
            drive[frame] = data.actuator_force
            joint_force[frame] = data.qfrc_actuator[dofs]
        else:
            mujoco.mj_forward(model, data)
        if scenario.ready_qpos_rad is not None and frame in (0, steps):
            endpoints.append(project_hands(model, data))
            palms.append([data.body(f"{side}_hand_C_MC").xpos.copy() for side in ("left", "right")])
        if data.warning.number.any() or not np.isfinite(data.qvel).all():
            raise RuntimeError(f"MuJoCo integration fault at {frame} ms")
        applied[frame] = np.any(data.qfrc_applied) or np.any(data.xfrc_applied)
        positions[frame] = data.xpos[bodies]
        rotations[frame] = data.xmat[bodies].reshape(2, 3, 3)
        _record_contacts(model, data, roles, fingers, counts[frame], forces[frame])
        touch[frame] = data.sensordata[sensor_indices]
        if frame >= frames - tail:
            for centers, indices in zip(hand_centers, hands):
                centers[frame - frames] = data.geom_xpos[indices]

    bottle, cap = rotations.transpose(1, 0, 2, 3)
    relative = bottle.transpose(0, 2, 1) @ cap
    yaw = np.unwrap(np.arctan2(relative[:, 1, 0], relative[:, 0, 0]))
    bottle_yaw = np.unwrap(np.arctan2(bottle[:, 1, 0], bottle[:, 0, 0]))
    cap_yaw = np.unwrap(np.arctan2(cap[:, 1, 0], cap[:, 0, 0]))
    offset = positions[:, 1] - positions[:, 0]
    height = np.einsum("ij,ij->i", offset, bottle[:, :, 2])
    lower = np.empty(frames)
    for start in range(0, frames, 1024):
        block = slice(start, start + 1024)
        lower[block] = np.einsum("ij,kj->ik", relative[block, 2], corners[1]).min(axis=1)
    gaps = [_hand_gaps(centers, model.geom_rbound[indices], positions[-tail:],
                       rotations[-tail:], corners)
            for centers, indices in zip(hand_centers, hands)]
    return dict(
        time_ms=np.arange(frames), replay_qpos_error=errors,
        relative_cap_yaw_rad=yaw - yaw[0],
        cap_yaw_rad=cap_yaw - cap_yaw[0], bottle_yaw_rad=bottle_yaw - bottle_yaw[0],
        clearance_m=height + lower - corners[0][:, 2].max(),
        bottle_tilt_rad=np.arccos(np.clip(bottle[:, 2, 2], -1, 1)),
        bottle_position_m=positions[:, 0], cap_position_m=positions[:, 1],
        final_hand_gap_m=np.column_stack(gaps), external_force_applied=applied,
        contact_counts=counts, contact_normal_force_n=forces, scalar_touch_n=touch,
        drive_force=drive, joint_force=joint_force, robot_qpos=robot,
        endpoint_hand_pixels=np.asarray(endpoints),
        endpoint_palms_m=np.asarray(palms),
    )


def _stages(trace: dict[str, np.ndarray], table_top: float) -> dict:
    """Find ordered events on the replay clock, including the descent below the mouth."""
    loads = trace["contact_normal_force_n"]
    contact = {name: loads[:, index] > 0 for index, name in enumerate(_CHANNELS)}
    clearance = trace["clearance_m"]
    yaw = trace["relative_cap_yaw_rad"]
    bottle = trace["bottle_position_m"]
    cap = trace["cap_position_m"]
    positive = clearance > 0
    clear = np.flatnonzero(positive)
    lift = int(clear[0]) if clear.size else len(clearance) - 1
    bilateral = contact["left_bottle"] & contact["right_cap"]
    overlap = longest_run_ms(bilateral[:lift])
    twist = float(np.sum(np.diff(yaw[:lift + 1]), where=bilateral[:lift]))
    net = float(yaw[lift] - yaw[0])
    cap_turn = float(trace["cap_yaw_rad"][lift])
    bottle_turn = float(trace["bottle_yaw_rad"][lift])
    table = np.flatnonzero(contact["cap_table"])
    landing = int(table[0]) if table.size else len(clearance) - 1
    before_table = slice(lift, landing)
    clear_ms = longest_run_ms(positive[before_table])
    right = contact["right_cap"][before_table]
    pinch = np.count_nonzero([contact[f"right_{finger}_cap"] for finger in _FINGERS],
                             axis=0) >= 2
    pinch_ms = longest_run_ms((pinch & positive)[before_table])
    carry = (clear.size > 0 and landing > lift and right.all()
             and pinch_ms >= _CONTACT_MS and not contact["bottle_cap"][lift:].any())
    tail = slice(-_SETTLE_MS, None)
    settled = len(clearance) > _SETTLE_MS
    cap_motion = float(np.linalg.norm(cap[tail] - cap[-1], axis=1).max())
    bottle_motion = float(np.linalg.norm(bottle[tail] - bottle[-1], axis=1).max())
    tilt = float(trace["bottle_tilt_rad"].max())
    drift = float(np.linalg.norm(bottle[:, :2] - bottle[0, :2], axis=1).max())
    rise = float(np.abs(bottle[:, 2] - bottle[0, 2]).max())
    resting = (settled and contact["cap_table"][tail].all()
               and np.all(cap[tail, 2] >= table_top - 0.001)
               and not contact["bottle_cap"][tail].any() and cap_motion <= _MAX_REST_MOTION_M)
    gaps = trace["final_hand_gap_m"].min(axis=0)
    robot_channels = ("left_bottle", "right_cap", "left_cap", "right_bottle",
                      "other_bottle", "other_cap", "robot_table")
    released = all(not trace["contact_counts"][tail, _CHANNELS.index(name)].any()
                   for name in robot_channels)
    return {
        "stabilize": dict(passed=overlap >= _CONTACT_MS, bilateral_ms=overlap,
                          left_bottle_ms=longest_run_ms(contact["left_bottle"][:lift]),
                          right_cap_ms=longest_run_ms(contact["right_cap"][:lift])),
        "twist": dict(passed=min(twist, net) >= _MIN_TWIST_RAD and cap_turn > 0,
                      bilateral_twist_rad=twist, net_twist_rad=net,
                      cap_turn_rad=cap_turn, bottle_turn_rad=bottle_turn),
        "lift": dict(passed=bool(clearance[0] <= 0 and clear_ms >= _CLEAR_MS),
                     first_clear_ms=lift if clear.size else None, sustained_clear_ms=clear_ms,
                     max_clearance_m=float(clearance.max()), final_clearance_m=float(clearance[-1])),
        "carry": dict(passed=bool(carry), right_contact_ms=longest_run_ms(right),
                      right_two_finger_clear_ms=pinch_ms,
                      unsupported_ms=int(np.count_nonzero(~right))),
        "place": dict(passed=bool(table.size and landing > lift and resting),
                      first_cap_table_ms=landing if table.size else None,
                      final_cap_motion_m=cap_motion),
        "withdraw": dict(passed=bool(settled and released and np.all(gaps >= _MIN_HAND_GAP_M)),
                         min_left_gap_m=float(gaps[0]), min_right_gap_m=float(gaps[1])),
        "bottle_stable": dict(passed=bool(tilt <= _MAX_TILT_RAD and drift <= _MAX_DRIFT_M
                                          and rise <= _MAX_RISE_M and bottle_motion <= _MAX_REST_MOTION_M
                                          and settled and contact["bottle_table"][tail].all()),
                              max_tilt_rad=tilt, max_xy_drift_m=drift,
                              max_height_change_m=rise, final_motion_m=bottle_motion),
    }


def _limits(model: mujoco.MjModel, controls: np.ndarray,
            trace: dict[str, np.ndarray]) -> tuple[dict, list[str]]:
    joints = model.actuator_trnid[:, 0]
    robot = trace["robot_qpos"]
    bounds = model.jnt_range[joints]
    positions = robot[:, model.jnt_qposadr[joints]]
    overshoot = np.maximum(bounds[:, 0] - positions, positions - bounds[:, 1])
    lower = np.maximum(model.actuator_ctrlrange[:, 0], bounds[:, 0])
    upper = np.minimum(model.actuator_ctrlrange[:, 1], bounds[:, 1])
    invalid_ctrl = (controls < lower - 1e-6) | (controls > upper + 1e-6)
    saturated = np.zeros_like(controls, dtype=bool)
    violations = 0
    for forces, limits in ((trace["drive_force"], model.actuator_forcerange),
                           (trace["joint_force"], model.jnt_actfrcrange[joints])):
        saturated |= (forces <= _SATURATION * limits[:, 0]) | (forces >= _SATURATION * limits[:, 1])
        violations += int(np.count_nonzero((forces < limits[:, 0] - 1e-6)
                                           | (forces > limits[:, 1] + 1e-6)))
    fraction = float(saturated.mean())
    consecutive = longest_run_ms(saturated.any(axis=1))
    motion = float(np.ptp(robot, axis=0).max())
    span = float(np.ptp(controls, axis=0).max())
    reasons = []
    if invalid_ctrl.any():
        reasons.append("control_limit_violation")
    if overshoot.max() > _MAX_JOINT_OVERSHOOT_RAD:
        reasons.append("joint_position_limit_violation")
    if min(motion, span) < 0.01:
        reasons.append("insufficient_robot_joint_actuation")
    if violations:
        reasons.append("drive_force_limit_violation")
    if fraction > _MAX_SATURATION_FRACTION or consecutive > _MAX_SATURATION_MS:
        reasons.append("excessive_drive_force_saturation")
    if trace["external_force_applied"].any():
        reasons.append("external_force_applied")
    if trace["contact_counts"][:, _CHANNELS.index("robot_table")].any():
        reasons.append("robot_table_contact")
    return dict(force_limit_violations=violations, force_saturation_fraction=fraction,
                max_consecutive_force_saturation_ms=consecutive,
                max_abs_drive_force=np.abs(trace["drive_force"]).max(axis=0).tolist(),
                max_joint_overshoot_rad=float(overshoot.max(initial=0)),
                control_limit_violations=int(invalid_ctrl.sum()),
                robot_joint_motion_rad=motion, robot_command_span_rad=span), reasons


def audit_episode(model: mujoco.MjModel, scenario: BottleS2Scenario, controls: np.ndarray,
                  states: np.ndarray, output: Path, *, target: ReadyTarget | None = None) -> dict:
    """Audit an independent 1 kHz replay and write audit.json and audit.npz.

    Args:
        model: Registered build_bottle_s2 model, reset in place to the scenario.
        scenario: Original reset factors. Replay starts with a fresh MjData.
        controls: Finite (T, 58) position commands in native actuator order.
        states: Finite (T+1, 72) recorded qpos including the reset state.
        output: Existing episode directory. Original trajectory and result are
            owned by the caller.
        target: Candidate-specific palm targets for the endpoint audit.

    Returns:
        JSON-compatible stages, failures and metrics. Task success requires a
        matching replay and all action stages. Demo validation also requires
        safe robot actuation. Contact rows correspond to state times 0..T ms,
        including a final forward evaluation. Drive and joint loads are in
        actuator order for the T control intervals. Scalar touch is recorded
        separately from object-specific loads and may include other contacts.
        Contact forces sum normal
        loads per pair, with finger channels also included in hand totals.
        Final hand gaps cover the last min(T, 200) frames, left then right.

    Raises:
        ValueError: Invalid episode arrays or unsupported model contract.
        RuntimeError: MuJoCo signaled an integration fault.
        OSError: Audit evidence could not be written.
    """
    if controls.ndim != 2 or controls.shape[1] != 58 or not len(controls):
        raise ValueError("Expected controls with shape (T, 58), T > 0")
    if states.shape != (len(controls) + 1, 72):
        raise ValueError("Expected states with shape (T+1, 72), including reset")
    if not np.isfinite(controls).all() or not np.isfinite(states).all():
        raise ValueError("Expected finite controls and states")
    if (not np.isclose(model.opt.timestep, 0.001, rtol=0, atol=1e-12)
            or model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4
            or model.neq or np.any(model.body_gravcomp)
            or not model.actuator_forcelimited.all()
            or not model.jnt_actfrclimited[model.actuator_trnid[:, 0]].all()):
        raise ValueError("Expected single-stage 1 kHz force-limited S2 with passive objects")
    trace = _replay(model, scenario, controls, states)
    if not all(np.isfinite(values).all() for values in trace.values()):
        raise RuntimeError("Nonfinite MuJoCo replay evidence")
    table = model.geom("table")
    stages = _stages(trace, float(table.pos[2] + table.size[2]))
    limits, reasons = _limits(model, controls, trace)
    errors = trace["replay_qpos_error"]
    mismatches = np.flatnonzero(errors > _REPLAY_TOL)
    failures = {
        "stabilize": "insufficient_bilateral_contact_before_lift",
        "twist": "insufficient_bottle_relative_cap_twist_under_contact",
        "lift": "cap_not_clear_for_200ms_before_placement",
        "carry": "right_hand_did_not_hold_detached_cap_to_table",
        "place": "cap_not_placed_and_stable_on_table",
        "withdraw": "both_hands_not_withdrawn",
        "bottle_stable": "bottle_unstable",
    }
    action_failures = [failures[name] for name, stage in stages.items() if not stage["passed"]]
    if scenario.ready_qpos_rad is not None:
        ready = np.asarray(scenario.ready_qpos_rad)
        stages["ready_pose"] = check_endpoints(trace["robot_qpos"], ready, trace["endpoint_palms_m"], target)
        if not stages["ready_pose"]["passed"]:
            action_failures.append("invalid_chest_pose_or_return")
        endpoints = trace["endpoint_hand_pixels"]
        framed = len(endpoints) == 2 and all(hands_framed(pixels) for pixels in endpoints)
        stages["head_framing"] = dict(passed=framed, margin_px=EDGE_MARGIN_PX,
                                      start_end_palm_px=endpoints[:, :, 0].tolist())
        if not framed:
            action_failures.append("hands_outside_head_view")
    if mismatches.size:
        action_failures.append("joint_control_replay_mismatch")
    report = dict(
        schema="bottle_s2_audit_v1", steps=len(controls), mujoco_version=mujoco.__version__,
        task_success=not action_failures, robot_demo_validated=not (action_failures or reasons),
        failure_reasons=action_failures + reasons, stages=stages,
        thresholds=dict(min_relative_twist_rad=_MIN_TWIST_RAD, max_bottle_tilt_rad=_MAX_TILT_RAD,
                        min_bilateral_ms=_CONTACT_MS, min_two_finger_hold_ms=_CONTACT_MS,
                        min_clear_ms=_CLEAR_MS, settle_ms=_SETTLE_MS, min_hand_gap_m=_MIN_HAND_GAP_M,
                        max_bottle_drift_m=_MAX_DRIFT_M, max_bottle_height_change_m=_MAX_RISE_M,
                        max_rest_motion_m=_MAX_REST_MOTION_M, replay_qpos_tolerance=_REPLAY_TOL,
                        max_joint_overshoot_rad=_MAX_JOINT_OVERSHOOT_RAD,
                        saturation_ratio=_SATURATION, max_saturation_ms=_MAX_SATURATION_MS,
                        max_saturation_fraction=_MAX_SATURATION_FRACTION),
        replay_passed=not mismatches.size, max_replay_qpos_error=float(errors.max()),
        first_replay_mismatch_ms=int(mismatches[0]) if mismatches.size else None,
        replay_mismatch_steps=int(mismatches.size),
        contact_steps=dict(zip(_CHANNELS, (trace["contact_counts"] > 0).sum(axis=0).tolist())),
        peak_contact_normal_force_n=dict(zip(_CHANNELS,
                                             trace["contact_normal_force_n"].max(axis=0).tolist())),
        evidence="audit.npz", **limits,
    )
    sensor = trace["scalar_touch_n"] > 0.01
    finger = trace["contact_normal_force_n"][:, -len(_TOUCH):] > 0.01
    report["touch_diagnostics"] = {
        name: dict(sensor_ms=int(sensor[:, index].sum()), finger_object_ms=int(finger[:, index].sum()),
                   coincident_ms=int((sensor[:, index] & finger[:, index]).sum()))
        for index, name in enumerate(_TOUCH)
    }
    del trace["robot_qpos"]
    np.savez_compressed(output / "audit.npz", **trace, contact_names=np.asarray(_CHANNELS),
                        scalar_touch_names=np.asarray(_TOUCH), actuator_force_range=model.actuator_forcerange,
                        joint_force_range=model.jnt_actfrcrange[model.actuator_trnid[:, 0]],
                        actuator_names=np.asarray([model.actuator(index).name for index in range(58)]))
    (output / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    return report
