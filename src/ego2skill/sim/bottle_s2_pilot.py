"""Run one auditable S2/Sharpa joint-driven bottle-cap simulation pilot.

This is a diagnostic controller, not a demonstrated policy or a dataset
release. Only the 58 robot position actuators receive commands. Bottle and cap
remain passive free bodies throughout the rollout and its deterministic replay.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from ego2skill.tools.io import file_hash
from ego2skill.touchwam.s2 import _layout

from .bottle import variant_path
from .bottle_s2 import BottleS2Scenario, build_bottle_s2, reset_bottle_s2
from .bottle_task import BottleUnscrewingTask


CONTROL_STEPS = 50
APPROACH_END_S = 4.5
GRASP_END_S = 5.8
TURN_END_S = 11.0
SETTLE_END_S = 12.0
MIN_RELATIVE_TWIST_RAD = 0.75
MAX_BOTTLE_TILT_RAD = 0.15


def _ramp(time_s: float, start_s: float, end_s: float) -> float:
    return float(np.clip((time_s - start_s) / (end_s - start_s), 0.0, 1.0))


def _rotation_z(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def _turn_profile(time_s: float) -> tuple[float, float]:
    """Return grip fraction and wrist angle in radians over three twist strokes."""
    elapsed = max(0.0, time_s - GRASP_END_S)
    stroke = min(int(elapsed / 2.0), 2)
    phase = elapsed - 2.0 * stroke
    angle = 1.7 * _ramp(phase, 0.0, 1.2)
    grip = _ramp(time_s, 5.4, GRASP_END_S)
    if stroke < 2:
        grip *= 1 - _ramp(phase, 1.2, 1.4) + _ramp(phase, 1.8, 2.0)
        angle *= 1 - _ramp(phase, 1.4, 1.8)
    return grip, angle


def _pinch_targets(model: mujoco.MjModel, data: mujoco.MjData, layout: dict,
                   time_s: float, initial: dict, targets: np.ndarray, side: str) -> None:
    """Solve a damped two-pad grasp with a softer palm clearance target."""
    arm = "arm_L" if side == "left" else "arm_R"
    columns = np.array([column for column, name in enumerate(layout["active"])
                        if name in layout["groups"][arm]
                        or name.startswith((f"{side}_thumb_", f"{side}_index_"))])
    drives = initial["actuators"][columns]
    dofs = model.jnt_dofadr[model.actuator_trnid[drives, 0]]
    positions = np.stack([data.geom(f"{side}_{finger}_DP").xpos for finger in ("thumb", "index")])
    start = initial.setdefault(f"{side}_pinch_start", positions.copy())
    if side == "left":
        approach = _ramp(time_s, 3.25, 4.25)
        grip = _ramp(time_s, 4.25, 4.65)
        width = initial["radius"] + 0.022 - 0.016 * grip
        center = initial["bottle"] + np.array([0, 0, initial["barrel_height"] * 0.76])
        direction = _rotation_z(0.4)[:, 0]
        palm_target = center + np.array([0.01, initial["radius"] + 0.022, 0])
    else:
        approach = _ramp(time_s, APPROACH_END_S, 4.95)
        grip, turn = _turn_profile(time_s)
        width = initial["cap_radius"] + 0.022 - 0.016 * grip
        center = initial["cap"].copy()
        center[:2] += 0.92 * np.clip(data.body("cap").xpos[:2] - center[:2], -0.040, 0.040)
        bottle_frame = data.body("bottle").xmat.reshape(3, 3)
        axis = bottle_frame[:, 2]
        separation = axis @ (data.body("cap").xpos - data.body("bottle").xpos)
        rise = separation - (initial["cap"][2] - initial["bottle"][2])
        center[2] += np.clip(rise, 0, 0.012) - 0.010
        center[2] += 0.001 * grip + 0.028 * _ramp(time_s, TURN_END_S, SETTLE_END_S)
        direction = _rotation_z(0.4 + turn)[:, 0]
        palm_target = center + _rotation_z(turn) @ np.array([0.016, -0.028, -0.025])
    desired = center + np.array([-width, width])[:, None] * direction
    desired = (1 - approach) * start + approach * desired
    if side == "right":
        desired[:, 2] = start[:, 2] + (center[2] - start[:, 2]) * _ramp(time_s, 4.9, 5.4)
    jacobian = np.zeros((9, model.nv))
    for index, finger in enumerate(("thumb", "index")):
        geom_id = model.geom(f"{side}_{finger}_DP").id
        mujoco.mj_jacGeom(model, data, jacobian[3 * index:3 * index + 3], None, geom_id)
    palm = model.site(f"{side}_grasp_site").id
    mujoco.mj_jacSite(model, data, jacobian[6:], None, palm)
    palm_weight = 0.12
    jacobian[6:] *= palm_weight
    reduced = jacobian[:, dofs]
    error = np.r_[(desired - positions).reshape(-1), palm_weight * (palm_target - data.site(palm).xpos)]
    current = data.qpos[model.jnt_qposadr[model.actuator_trnid[drives, 0]]]
    prior = np.zeros_like(current)
    prior[7:] = 0.25 * (targets[columns[7:]] - current[7:])
    correction = reduced.T @ np.linalg.solve(
        reduced @ reduced.T + 0.0003 * np.eye(len(error)), error - reduced @ prior
    )
    command = current + np.clip(prior + correction, -0.075, 0.075)
    command[:7] += data.qfrc_bias[dofs[:7]] / model.actuator_gainprm[drives[:7], 0]
    targets[columns] = command


def _hand_targets(model: mujoco.MjModel, data: mujoco.MjData,
                  layout: dict, time_s: float, initial: dict) -> np.ndarray:
    """Compute bounded arm and finger targets without editing simulation state."""
    indices = np.asarray(layout["qpos_indices"], dtype=int)
    bounds = np.asarray(layout["bounds_rad"], dtype=float)
    targets = data.qpos[indices].copy()
    bottle = initial["bottle"]
    cap = initial["cap"]
    radius = initial["radius"]
    barrel_height = initial["barrel_height"]
    support = _ramp(time_s, 3.25, 4.15)
    pinch = _ramp(time_s, APPROACH_END_S, 5.5)
    endpoints = (
        bottle + np.array([0.010, radius + 0.030, barrel_height * 0.76]),
        cap + np.array([0.014, -0.040, 0.076]),
    )
    for side, (label, target) in enumerate(zip(("left", "right"), endpoints)):
        if time_s >= (3.25 if side == 0 else APPROACH_END_S):
            continue
        approach = _ramp(time_s, 0.2, 3.25) if side == 0 else _ramp(time_s, 1.1, APPROACH_END_S)
        site = model.site(f"{label}_grasp_site").id
        position = initial[label] * (1.0 - approach) + target * approach
        translation_jacobian = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, translation_jacobian, None, site)
        group = layout["groups"][f"arm_{'L' if side == 0 else 'R'}"]
        dofs = np.asarray([model.joint(name).dofadr[0] for name in group], dtype=int)
        error = position - data.site(site).xpos
        jacobian = translation_jacobian[:, dofs]
        delta = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + 0.008 * np.eye(len(error)), error
        )
        start = side * 7
        arm = slice(start, start + 7)
        gains = model.actuator_gainprm[initial["actuators"][arm], 0]
        feedforward = data.qfrc_bias[dofs] / gains
        targets[arm] = np.clip(
            data.qpos[indices[arm]] + np.clip(delta, -0.08, 0.08) + feedforward,
            bounds[start:start + 7, 0], bounds[start:start + 7, 1],
        )
    for column, name in enumerate(layout["active"][14:], start=14):
        if name.endswith(("MCP_AA", "CMC_AA", "pinky_CMC")):
            continue
        is_left = name.startswith("left_")
        grasp = support if is_left else pinch
        closure = 0.46 if is_left else 0.62
        if name.startswith(("left_middle_", "left_ring_", "left_pinky_",
                            "right_middle_", "right_ring_", "right_pinky_")):
            closure = 0.16
        closed = bounds[column, 0] + closure * (bounds[column, 1] - bounds[column, 0])
        targets[column] = initial["joints"][column] * (1.0 - grasp) + closed * grasp
    if time_s >= 3.25:
        _pinch_targets(model, data, layout, time_s, initial, targets, "left")
    if time_s >= APPROACH_END_S:
        _pinch_targets(model, data, layout, time_s, initial, targets, "right")
    drives = initial["actuators"]
    dofs = model.jnt_dofadr[model.actuator_trnid[drives, 0]]
    bias = model.actuator_biasprm[drives, :3]
    offset = bias[:, 0] + bias[:, 1] * data.qpos[indices] + bias[:, 2] * data.qvel[dofs]
    command_limits = (0.70 * model.actuator_forcerange[drives] - offset[:, None])
    command_limits /= model.actuator_gainprm[drives, :1]
    targets = np.clip(targets, command_limits[:, 0], command_limits[:, 1])
    return np.clip(targets, bounds[:, 0], bounds[:, 1])


FINGERS = ("thumb", "index", "middle", "ring", "pinky")
CONTACT_NAMES = ("left_bottle", "right_cap", "robot_table",
                 *(f"left_{finger}_bottle" for finger in FINGERS),
                 *(f"right_{finger}_cap" for finger in FINGERS))


def _contacts(model: mujoco.MjModel, data: mujoco.MjData,
              task: BottleUnscrewingTask) -> tuple[int, ...]:
    """Count hand-object, robot-table and individual distal link contacts."""
    left_bottle = right_cap = robot_table = 0
    distal = [0] * (2 * len(FINGERS))
    table = model.geom("table").id
    for contact in data.contact:
        first, second = (int(contact.geom1), int(contact.geom2))
        first_body = int(model.geom_bodyid[first])
        second_body = int(model.geom_bodyid[second])
        for robot_body, object_body in ((first_body, second_body), (second_body, first_body)):
            name = model.body(robot_body).name
            if object_body == task.bottle_id and name.startswith("left_"):
                left_bottle += 1
            if object_body == task.cap_id and name.startswith("right_"):
                right_cap += 1
            if name.endswith("_DP"):
                side, finger, _ = name.split("_", 2)
                if finger in FINGERS:
                    if side == "left" and object_body == task.bottle_id:
                        distal[FINGERS.index(finger)] += 1
                    if side == "right" and object_body == task.cap_id:
                        distal[len(FINGERS) + FINGERS.index(finger)] += 1
            if (first == table or second == table) and robot_body not in (0, task.bottle_id, task.cap_id):
                robot_table += 1
    return left_bottle, right_cap, robot_table, *distal


def _longest_contact(mask: np.ndarray) -> int:
    """Return the longest uninterrupted contact interval in 1 kHz steps."""
    longest = current = 0
    for active in mask:
        current = current + 1 if active else 0
        longest = max(longest, current)
    return longest


def _relative_cap_yaw(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Measure cap heading about the bottle's local vertical axis."""
    bottle = data.xmat[model.body("bottle").id].reshape(3, 3)
    cap = data.xmat[model.body("cap").id].reshape(3, 3)
    relative = bottle.T @ cap
    return float(np.arctan2(relative[1, 0], relative[0, 0]))


def _replay(model: mujoco.MjModel, controls: np.ndarray,
            expected_qpos: np.ndarray, scenario: BottleS2Scenario) -> float:
    """Reintegrate the saved actuator stream from the same passive reset."""
    data = mujoco.MjData(model)
    reset_bottle_s2(model, data, scenario)
    for step, target in enumerate(controls):
        data.ctrl[:] = target
        mujoco.mj_step(model, data)
        if data.warning.number.any() or not np.isfinite(data.qpos).all():
            raise RuntimeError(f"Replay integration fault at step {step}")
    return float(np.max(np.abs(data.qpos - expected_qpos)))


def run_pilot(robot_xml: Path, output: Path, variant: str = "short",
              duration_s: float = SETTLE_END_S,
              scene_xml: Path | None = None) -> dict:
    """Run one 1 kHz robot-actuated episode and save its unreviewed evidence.

    Args:
        robot_xml: Fixed, force-limited 58-drive S2/Sharpa robot MJCF.
        output: Fresh directory for scene, trajectory and result artifacts.
        variant: One matched passive bottle/cap asset name.
        duration_s: Episode duration, at least the complete turn and settle phase.
        scene_xml: Explicit reconstructed MJCF to test instead of a bundled variant.

    Returns:
        Diagnostic result with measured clearance, contacts, replay error and
        explicit reasons why this episode is not an accepted demonstration.

    Raises:
        FileExistsError: Output already exists.
        ValueError: The source scene or controller duration violates the contract.
    """
    if not np.isfinite(duration_s) or duration_s < SETTLE_END_S:
        raise ValueError(f"Pilot duration must be at least {SETTLE_END_S} seconds")
    steps = round(duration_s * 1000)
    if abs(steps / 1000 - duration_s) > 1e-9 or steps % CONTROL_STEPS:
        raise ValueError(f"Duration must be a multiple of {CONTROL_STEPS} ms at 1 kHz")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    result = {"schema": "bottle_s2_joint_pilot_v1",
              "variant": "reconstructed" if scene_xml is not None else variant,
              "task_success": False, "robot_demo_validated": False,
              "training_ready": False, "failure_reasons": []}
    states = None
    completed_steps = 0
    try:
        robot_xml = Path(robot_xml).resolve(strict=True)
        model, data = build_bottle_s2(robot_xml, variant, scene_xml=scene_xml)
        has_loop = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "handle_0") >= 0
        scenario = BottleS2Scenario(yaw_rad=np.pi if has_loop else 0.0)
        reset_bottle_s2(model, data, scenario)
        result["initial_yaw_rad"] = scenario.yaw_rad
        if (not np.isclose(model.opt.timestep, 0.001, rtol=0, atol=1e-12)
                or not model.actuator_forcelimited.all()
                or not model.jnt_actfrclimited[model.actuator_trnid[:, 0]].all()
                or np.any(model.body_gravcomp) or model.neq):
            raise ValueError("Expected 1 kHz, force-limited S2 with no object constraints")
        layout = _layout(model)
        task = BottleUnscrewingTask(model)
        base_name, barrel_name = ("bottle_geom_0", "bottle_geom_1") if scene_xml else ("base", "body")
        barrel = model.geom(barrel_name)
        roof = model.geom("cap_geom_24" if scene_xml else "roof")
        initial = {"bottle": data.body("bottle").xpos.copy(),
                   "cap_radius": float(roof.size[0]),
                   "radius": float(model.geom(base_name).size[0]),
                   "barrel_height": float(barrel.pos[2] + barrel.size[1]),
                   "actuators": np.asarray(layout["control_indices"], dtype=int),
                   "cap": data.body("cap").xpos.copy(),
                   "joints": data.qpos[layout["qpos_indices"]].copy()}
        for label in ("left", "right"):
            initial[label] = data.site(f"{label}_grasp_site").xpos.copy()
        if task.is_success(data) or np.any(data.xfrc_applied):
            raise ValueError("Initial cap must be attached and no external force may be applied")
        mujoco.mj_saveModel(model, str(output / "scene.mjb"), None)
        states = np.empty((steps + 1, model.nq), dtype=np.float64)
        velocities = np.empty((steps + 1, model.nv), dtype=np.float64)
        controls = np.empty((steps, model.nu), dtype=np.float64)
        drive_forces = np.empty((steps, model.nu), dtype=np.float64)
        clearance = np.empty(steps + 1, dtype=np.float64)
        relative_yaw = np.empty(steps + 1, dtype=np.float64)
        bottle_tilt = np.empty(steps + 1, dtype=np.float64)
        contacts = np.empty((steps + 1, len(CONTACT_NAMES)), dtype=np.int32)
        states[0], velocities[0] = data.qpos, data.qvel
        clearance[0] = task.observe(data).clearance_m
        relative_yaw[0] = _relative_cap_yaw(model, data)
        bottle_id = model.body("bottle").id
        bottle_tilt[0] = np.arccos(np.clip(data.xmat[bottle_id, 8], -1.0, 1.0))
        contacts[0] = _contacts(model, data, task)
        bounds = np.asarray(layout["bounds_rad"], dtype=float)
        actuator_indices = np.asarray(layout["control_indices"], dtype=int)
        for step in range(steps):
            if step % CONTROL_STEPS == 0:
                target = _hand_targets(model, data, layout, step / 1000, initial)
                if not np.isfinite(target).all() or np.any(target < bounds[:, 0]) or np.any(target > bounds[:, 1]):
                    raise ValueError(f"Invalid robot target at step {step}")
                data.ctrl[actuator_indices] = target
            controls[step] = data.ctrl
            if np.any(data.xfrc_applied):
                raise RuntimeError(f"External object force appeared at step {step}")
            mujoco.mj_step(model, data)
            if data.warning.number.any() or not np.isfinite(data.qpos).all():
                raise RuntimeError(f"Integration fault at step {step}")
            states[step + 1], velocities[step + 1] = data.qpos, data.qvel
            drive_forces[step] = data.actuator_force
            clearance[step + 1] = task.observe(data).clearance_m
            relative_yaw[step + 1] = _relative_cap_yaw(model, data)
            bottle_tilt[step + 1] = np.arccos(np.clip(data.xmat[bottle_id, 8], -1.0, 1.0))
            contacts[step + 1] = _contacts(model, data, task)
            completed_steps = step + 1
        relative_yaw = np.unwrap(relative_yaw) - relative_yaw[0]
        np.savez_compressed(output / "trajectory.npz", qpos=states, qvel=velocities,
                            ctrl=controls, drive_force=drive_forces,
                            clearance_m=clearance, relative_cap_yaw_rad=relative_yaw,
                            bottle_tilt_rad=bottle_tilt,
                            contact_counts=contacts,
                            joint_names=np.asarray(layout["active"]),
                            contact_names=np.asarray(CONTACT_NAMES),
                            time_s=np.arange(steps + 1) / 1000)
        replay_error = _replay(model, controls, states[-1], scenario)
        turn_start = round(GRASP_END_S * 1000)
        turn_end = round(TURN_END_S * 1000)
        final_window = clearance[-200:]
        reasons = []
        if not np.all(final_window > 0):
            reasons.append("cap_not_fully_clear_for_final_200ms")
        turn_twist = float(relative_yaw[turn_end] - relative_yaw[turn_start])
        stroke_steps = np.rint((GRASP_END_S + np.arange(3) * 2.0) * 1000).astype(int)
        result["stroke_twist_rad"] = (relative_yaw[stroke_steps + 1200]
                                      - relative_yaw[stroke_steps]).tolist()
        result["stroke_clearance_m"] = clearance[stroke_steps + 1200].tolist()
        if turn_twist < MIN_RELATIVE_TWIST_RAD:
            reasons.append("insufficient_bottle_relative_cap_twist")
        peak_turn_tilt = float(np.max(bottle_tilt[turn_start:turn_end + 1]))
        if peak_turn_tilt > MAX_BOTTLE_TILT_RAD:
            reasons.append("bottle_tilt_exceeds_turn_limit")
        left_contact_ms = _longest_contact(contacts[turn_start:turn_end, 0] > 0)
        right_contact_ms = _longest_contact(contacts[turn_start:turn_end, 1] > 0)
        shared_contact_ms = _longest_contact(np.all(contacts[turn_start:turn_end, :2] > 0, axis=1))
        pinch_columns = [CONTACT_NAMES.index(name) for name in ("right_thumb_cap", "right_index_cap")]
        pinch_ms = _longest_contact(np.all(contacts[turn_start:turn_end, pinch_columns] > 0, axis=1))
        if left_contact_ms < 100:
            reasons.append("left_hand_bottle_contact_under_100ms_during_turn")
        if right_contact_ms < 100:
            reasons.append("right_hand_cap_contact_under_100ms_during_turn")
        if shared_contact_ms < 100:
            reasons.append("bilateral_contact_under_100ms_during_turn")
        if np.any(contacts[:, 2] > 0):
            reasons.append("robot_table_contact")
        if replay_error > 1e-6:
            reasons.append("joint_control_replay_mismatch")
        joint_motion = float(np.max(np.abs(states[-1, layout["qpos_indices"]] - initial["joints"])))
        command_span = float(np.max(np.ptp(controls, axis=0)))
        if joint_motion < 0.01 or command_span < 0.01:
            reasons.append("insufficient_robot_joint_actuation")
        force_limits = model.actuator_forcerange[:, 1]
        saturated = np.abs(drive_forces) >= 0.98 * force_limits[None, :]
        saturation_fraction = float(np.mean(saturated))
        consecutive_saturation_ms = _longest_contact(np.any(saturated, axis=1))
        force_limit_violations = int(np.count_nonzero(
            np.abs(drive_forces) > force_limits[None, :] + 1e-6
        ))
        if saturation_fraction > 0.005 or consecutive_saturation_ms > 5:
            reasons.append("excessive_drive_force_saturation")
        if force_limit_violations:
            reasons.append("drive_force_limit_violation")
        result.update(task_success=bool(np.all(final_window > 0)
                                        and turn_twist >= MIN_RELATIVE_TWIST_RAD),
                      candidate_physics_passed=not reasons,
                      failure_reasons=reasons + ["independent_visual_review_pending"],
                      max_clearance_m=float(clearance.max()),
                      final_clearance_m=float(clearance[-1]),
                      turn_relative_cap_yaw_rad=turn_twist,
                      max_abs_relative_cap_yaw_rad=float(np.max(np.abs(relative_yaw))),
                      min_relative_twist_rad=MIN_RELATIVE_TWIST_RAD,
                      peak_turn_bottle_tilt_rad=peak_turn_tilt,
                      max_turn_bottle_tilt_rad=MAX_BOTTLE_TILT_RAD,
                      max_replay_qpos_error=float(replay_error),
                      sustained_contact_ms=dict(left_bottle=left_contact_ms,
                                                right_cap=right_contact_ms,
                                                bilateral=shared_contact_ms,
                                                right_thumb_index_cap=pinch_ms),
                      max_abs_drive_force=np.max(np.abs(drive_forces), axis=0).tolist(),
                      robot_joint_motion_rad=joint_motion,
                      robot_command_span_rad=command_span,
                      force_saturation_fraction=saturation_fraction,
                      max_consecutive_force_saturation_ms=consecutive_saturation_ms,
                      force_limit_violations=force_limit_violations,
                      external_force_applied=False,
                      contact_steps={name: int(np.count_nonzero(contacts[:, index]))
                                     for index, name in enumerate(CONTACT_NAMES)},
                      steps=steps, control_interval_steps=CONTROL_STEPS,
                      mujoco_version=mujoco.__version__,
                      robot_xml_sha256=file_hash(robot_xml),
                      bottle_asset_sha256=(
                          {"reconstructed_scene.xml": file_hash(Path(scene_xml))}
                          if scene_xml is not None else
                          {path.name: file_hash(path)
                           for path in sorted(variant_path(variant).parent.iterdir())
                           if path.is_file()}
                      ),
                      scene_sha256=file_hash(output / "scene.mjb"),
                      trajectory_sha256=file_hash(output / "trajectory.npz"))
    except Exception as error:
        if states is not None and not (output / "trajectory.npz").exists():
            np.savez_compressed(output / "trajectory_partial.npz",
                                qpos=states[:completed_steps + 1],
                                qvel=velocities[:completed_steps + 1],
                                ctrl=controls[:completed_steps],
                                drive_force=drive_forces[:completed_steps],
                                clearance_m=clearance[:completed_steps + 1],
                                relative_cap_yaw_rad=relative_yaw[:completed_steps + 1],
                                bottle_tilt_rad=bottle_tilt[:completed_steps + 1],
                                contact_counts=contacts[:completed_steps + 1],
                                time_s=np.arange(completed_steps + 1) / 1000)
            result["partial_trajectory_sha256"] = file_hash(output / "trajectory_partial.npz")
            result["completed_steps"] = completed_steps
        result["failure_reasons"].append(f"pilot_error: {type(error).__name__}: {error}")
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        raise
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    """Run one non-training bottle pilot from a fixed S2 robot MJCF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-xml", required=True, type=Path)
    parser.add_argument("--variant", default="short")
    parser.add_argument("--scene-xml", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--duration-s", type=float, default=SETTLE_END_S)
    args = parser.parse_args()
    report = run_pilot(args.robot_xml, args.output, args.variant, args.duration_s,
                       scene_xml=args.scene_xml)
    print(json.dumps({key: report[key] for key in ("task_success", "candidate_physics_passed",
                                                  "robot_demo_validated", "failure_reasons")}, indent=2))


if __name__ == "__main__":
    main()
