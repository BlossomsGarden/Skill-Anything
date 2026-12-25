"""Drive the fixed-base robot from native joint commands and audit the stand motion."""

import argparse
from hashlib import sha256
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

from ego2skill.bimanual.scene import BASE_INTERFACES, LOCKED, SIDES
from ego2skill.tactile.contacts import STAND, extract_contacts
from ego2skill.tools.acceptance import finish
from ego2skill.tools.io import file_hash, read, write
from ego2skill.tools.physics import replay


ARM = np.r_[0:7, 27:34]


def _verify_drives(model: mujoco.MjModel, layout: dict) -> np.ndarray:
    effort = np.asarray(layout.get("effort_nm", []), dtype=float)
    if (effort.shape != (54,) or not np.isfinite(effort).all() or np.any(effort <= 0)
            or not model.actuator_forcelimited.all() or model.body_gravcomp.any()
            or not np.all(model.actuator_gear[:, 0] == 1)
            or not np.array_equal(model.actuator_forcerange, np.column_stack((-effort, effort)))):
        raise ValueError("Expected all 54 URDF torque caps without passive gravity assistance")
    for parent, child in BASE_INTERFACES:
        signature = (model.body(parent).id << 16) + model.body(child).id
        if signature not in model.exclude_signature:
            raise ValueError(f"Missing mechanical interface: {parent}, {child}")
    return effort


def _commands(model: mujoco.MjModel, program: dict, ik: dict, clock: np.ndarray) -> np.ndarray:
    names = [model.actuator(index).name for index in range(model.nu)]
    if np.asarray(names)[ARM].tolist() != ik["arm_joint_names"].ravel().tolist():
        raise ValueError("Arm joint order mismatch")
    if not np.allclose(ik["time_s"][[0, -1]], program["interval"]):
        raise ValueError("IK clock differs from the teacher interval")
    desired = np.empty((len(clock), model.nu))
    spline = CubicSpline(ik["time_s"], ik["arm_q"].reshape(-1, 14), bc_type="clamped")
    desired[:, ARM] = spline(clock)
    for side, start in zip(SIDES, (7, 34), strict=True):
        hand = program["hands"][side]
        for column, joint in enumerate(hand["joint_names"]):
            values = np.asarray(hand["joints"])[:, column]
            if joint.endswith(LOCKED) and np.any(values):
                raise ValueError(f"Expected locked target: {joint}")
        for index in range(start, start + 20):
            joint = model.joint(model.actuator_trnid[index, 0]).name
            column = hand["joint_names"].index(joint)
            desired[:, index] = np.interp(clock, hand["time"], np.asarray(hand["joints"])[:, column])
    if not np.isfinite(desired).all():
        raise ValueError("Nonfinite robot targets")
    return desired


def _initialize(model: mujoco.MjModel, teacher: Path, initial: np.ndarray) -> mujoco.MjData:
    original = mujoco.MjModel.from_binary_path(str(teacher / "scene.mjb"))
    with np.load(teacher / "trajectory.npz") as archive:
        start = archive["qpos"][0]
    data = mujoco.MjData(model)
    driven = model.actuator_trnid[:, 0]
    for index in range(model.njnt):
        if index not in driven:
            joint = model.joint(index)
            address = original.joint(joint.name).qposadr[0]
            target = data.joint(index).qpos
            target[:] = start[address:address + len(target)]
    data.qpos[model.jnt_qposadr[driven]] = initial
    data.ctrl[:] = initial
    mujoco.mj_forward(model, data)
    return data


def _simulate(model: mujoco.MjModel, data: mujoco.MjData, objects: list[str], clock: np.ndarray,
              controls: np.ndarray) -> tuple[dict, dict]:
    count = len(clock)
    spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    wrists = [model.body(f"{side}__{side}_hand_C_MC").id for side in SIDES]
    parts = [model.body(name).id for name in objects]
    stand = {model.body(name).id for name in STAND}
    bench = model.body("bench").id
    names = [model.body(index).name for index in range(model.nbody)]
    arms = {index for index, name in enumerate(names) if name.startswith(("link_", "multi_link_"))}
    hands = {index: hand for hand, side in enumerate(SIDES)
             for index, name in enumerate(names) if name.startswith(side + "__")}
    native = np.arange(count) * model.opt.timestep
    rows = dict(time=native, time_s=native, program_time=clock, source_time=clock, hands=np.array(SIDES),
                objects=np.asarray(objects), state_spec=spec, state=np.empty((count, mujoco.mj_stateSize(model, spec))),
                qpos=np.empty((count, model.nq)), qvel=np.empty((count, model.nv)),
                hand_poses=np.empty((count, 2, 7)), object_poses=np.empty((count, len(parts), 7)),
                penetration=np.zeros(count), bench_contact=np.zeros(count, dtype=bool),
                direct_contact_force=np.zeros((count, 2, len(parts))), ctrl=np.empty_like(controls),
                drive_torque_nm=np.empty_like(controls),
                mocap_pos=np.empty((count - 1, 0, 3)), mocap_quat=np.empty((count - 1, 0, 4)))
    forbidden = {}
    first_contacts = {}
    deepest = {}
    load = np.empty(6)
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    gains = model.actuator_gainprm[ARM, 0]
    lower, upper = model.actuator_ctrlrange.T
    for step in range(count):
        if step:
            data.ctrl[:] = controls[step - 1]
            data.ctrl[ARM] += data.qfrc_bias[dofs[ARM]] / gains
            np.clip(data.ctrl, lower, upper, out=data.ctrl)
            rows["ctrl"][step - 1] = data.ctrl
            mujoco.mj_step(model, data)
            rows["drive_torque_nm"][step - 1] = data.qfrc_actuator[dofs]
            mujoco.mj_forward(model, data)
        if (not np.isfinite(data.qpos).all() or abs(data.time - native[step]) > 1e-8
                or data.xfrc_applied.any() or data.qfrc_applied.any() or data.warning.number.any()):
            raise RuntimeError(f"Invalid or externally assisted state at step {step}")
        mujoco.mj_getState(model, data, rows["state"][step], spec)
        rows["qpos"][step] = data.qpos
        rows["qvel"][step] = data.qvel
        for key, ids in (("hand_poses", wrists), ("object_poses", parts)):
            rows[key][step, :, :3] = data.xpos[ids]
            rows[key][step, :, 3:] = data.xquat[ids]
        for index, contact in enumerate(data.contact):
            first, second = model.geom_bodyid[contact.geom]
            depth = max(0., -float(contact.dist))
            if depth > rows["penetration"][step]:
                rows["penetration"][step] = depth
                if depth > deepest.get("depth_m", 0):
                    deepest = dict(step=step, bodies=[names[first], names[second]], depth_m=depth)
            if first in arms or second in arms or bench in (first, second):
                pair = f"{names[first]}:{names[second]}"
                first_contacts.setdefault(pair, step)
                forbidden[pair] = max(depth, forbidden.get(pair, 0.))
                if bench in (first, second) and (first in stand or second in stand):
                    rows["bench_contact"][step] = True
            if first in parts and second in hands:
                first, second = second, first
            if first in hands and second in parts:
                mujoco.mj_contactForce(model, data, index, load)
                rows["direct_contact_force"][step, hands[first], parts.index(second)] += max(0., load[0])
    rows["contact_force"] = rows["direct_contact_force"]
    return rows, dict(forbidden_contacts=forbidden, first_contact_step=first_contacts, deepest=deepest)


def _audit_robot(report: dict, task: dict, support: np.ndarray) -> None:
    report["unsupported_samples"] = int(np.count_nonzero(support <= 0.01))
    phases = report["interactions"]
    cooperation = report["cooperation"]
    contact_valid = (
        report["simulation_complete"] and not report["unsupported_samples"]
        and len(phases) == 4 and all(item["contact_valid"] for item in phases.values())
        and len(cooperation) == len(task["constraints"]) and all(item["passed"] for item in cooperation)
    )
    results_valid = len(report["goal_checks"]) == 10 and all(item["passed"] for item in report["goal_checks"])
    report["upstream_acceptance"] = report["acceptance"].copy()
    process_valid = contact_valid and all(item["passed"] for item in phases.values())
    report["acceptance"]["process"] = "pass" if process_valid else "fail"
    report["acceptance"]["result"] = "pass" if results_valid else "fail"
    report["teacher_candidate"] = bool(
        report["physics_valid"] and report["replay"]["passed"] and process_valid and results_valid)
    report["task_success"] = report["teacher_candidate"] and report["acceptance"]["intent"] == "pass"


def run(robot: Path, teacher: Path, program: Path, ik: Path, output: Path,
        *, shared_scene: Path | None = None) -> dict:
    """Run a fresh joint-driven episode, preserving failed rollouts as diagnostics.

    Args:
        robot: Compiled neutral scene and active joint layout.
        teacher: Original verified trial supplying only the stand initial state and task.
        program: Grasp program with both inactive joints per hand locked at zero.
        ik: Arm joint trajectories and common base pose in world xyz, wxyz.
        output: New directory; never replaces an earlier demonstration.
        shared_scene: Optional read-only campaign scene linked only if byte-identical.

    Returns:
        Physics, actuator, contact and task checks. Intent requires separate review.
    """
    model = mujoco.MjModel.from_binary_path(str(robot / "scene.mjb"))
    layout = read(robot / "layout.json")
    task = read(program)
    original = read(teacher / "program.json")
    for field in ("interval", "objects", "goals", "constraints", "intent_criteria"):
        if task[field] != original[field]:
            raise ValueError(f"Teacher task changed: {field}")
    if any(task["hands"][side]["phases"] != original["hands"][side]["phases"] for side in SIDES):
        raise ValueError("Teacher contact phases changed")
    if (model.nmocap or model.neq or model.nu != 54 or model.nq != 68
            or layout["active"] != [model.actuator(index).name for index in range(model.nu)]):
        raise ValueError("Expected unassisted 54-axis Bench2Dex robot")
    effort = _verify_drives(model, layout)
    start, end = task["interval"]
    steps = int(np.ceil((end - start) / model.opt.timestep))
    clock = np.minimum(end, start + np.arange(steps + 1) * model.opt.timestep)
    with np.load(ik) as solution:
        base = solution["base_pose"]
        if not np.isfinite(base).all() or not np.isclose(np.linalg.norm(base[3:]), 1):
            raise ValueError("Invalid robot base pose")
        model.body("link_0").pos[:] = base[:3]
        model.body("link_0").quat[:] = base[3:]
        desired = _commands(model, task, solution, clock)
    mujoco.mj_setConst(model, mujoco.MjData(model))
    data = _initialize(model, teacher, desired[0])
    if not np.allclose(data.body("link_0").xpos, base[:3]):
        raise ValueError("Base placement failed")
    controls = desired[:-1].copy()
    damping = -model.actuator_biasprm[ARM, 2] / model.actuator_gainprm[ARM, 0]
    controls[:, ARM] += damping * np.diff(desired[:, ARM], axis=0) / model.opt.timestep
    output.mkdir(parents=True, exist_ok=False)
    write(output / "program.json", task)
    write(output / "layout.json", layout)
    scene = output / "scene.mjb"
    if shared_scene is None:
        mujoco.mj_saveModel(model, str(scene), None)
    else:
        binary = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
        mujoco.mj_saveModel(model, buffer=binary)
        if shared_scene.stat().st_mode & 0o222 or sha256(binary).hexdigest() != file_hash(shared_scene):
            raise ValueError("Expected identical immutable campaign scene")
        scene.hardlink_to(shared_scene)
        del binary
    rows, checks = _simulate(model, data, list(task["objects"]), clock, controls)
    driven = model.actuator_trnid[:, 0]
    rows["joint_position"] = rows["qpos"][:, model.jnt_qposadr[driven]]
    torque = np.abs(rows["drive_torque_nm"])
    if not np.isfinite(torque).all() or np.any(torque > effort + 1e-9):
        raise RuntimeError("Recorded joint torque exceeds the URDF limit")
    speed = np.abs(rows["qvel"][:, model.jnt_dofadr[driven]]) / np.asarray(layout["speed_rad_s"])
    limits = model.jnt_range[driven]
    excess = np.maximum(limits[:, 0] - rows["joint_position"], rows["joint_position"] - limits[:, 1])
    checks.update(peak_speed_ratio=speed.max(axis=0), limit_excess_rad=np.maximum(0., excess.max(axis=0)),
                  peak_torque_nm=torque.max(axis=0), torque_cap_nm=effort,
                  saturation_steps=np.count_nonzero(torque >= effort - 1e-9, axis=0),
                  ik_source=str(ik.resolve()), grasp_source=str(program.resolve()),
                  base_pose=base, max_penetration_m=float(rows["penetration"].max()))
    np.savez_compressed(output / "trajectory.npz", **rows)
    valid = (not checks["forbidden_contacts"] and checks["max_penetration_m"] <= 0.005
             and speed.max() <= 1.00001 and excess.max() <= 1e-5)
    report = dict(**checks, physics_valid=bool(valid), steps=steps, requested_steps=steps, fps=30.,
                  simulation_complete=True, warnings=0, prefix_only=False, interval_simulated=task["interval"],
                  elapsed_physics_s=float(rows["time_s"][-1]),
                  endpoint_overshoot_s=float(rows["time_s"][-1] - (end - start)),
                  source_interval=task["interval"], speed=1., execution_speed=1.)
    report["replay"] = replay(output)
    write(output / "result.json", report)
    report = finish(task, output)
    support = rows["direct_contact_force"][:, 1, list(task["objects"]).index("rightRail")]
    _audit_robot(report, task, support)
    if report["teacher_candidate"]:
        with np.load(output / "trajectory.npz") as archive:
            contacts = extract_contacts(model, archive)
        np.savez_compressed(output / "contacts.npz", **contacts)
    write(output / "result.json", report)
    return report


def main() -> None:
    """Report physical results without reusing any floating-wrist intent verdict."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("robot", "teacher", "program", "ik", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    result = run(**vars(parser.parse_args()))
    print({key: result[key] for key in ("teacher_candidate", "unsupported_samples", "deepest",
                                         "forbidden_contacts", "acceptance", "replay")})
    print("Goals:", [(item["goal"]["joint"], item["actual"], item["passed"]) for item in result["goal_checks"]])


if __name__ == "__main__":
    main()
