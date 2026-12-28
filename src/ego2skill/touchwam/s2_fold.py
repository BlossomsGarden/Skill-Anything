"""Plan a stand fold about the S2 supporting palm and execute a fresh joint-driven trial."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from ego2skill.bimanual.rollout import _audit_robot
from ego2skill.tools.acceptance import finish
from ego2skill.tools.io import file_hash, read, write
from ego2skill.tools.physics import replay
from .s2 import _layout
from .s2_dynamics import simulate
from .s2_reach import _solve


@dataclass(frozen=True)
class _Source:
    reference: mujoco.MjModel
    hands: np.ndarray
    controls: np.ndarray
    initial_qpos: np.ndarray


def verify_source(trial: Path) -> dict[str, str]:
    """Check reviewed teacher evidence without importing the HDF5 recorder."""
    result = read(trial / "result.json")
    if (not all(result.get(key) is True for key in ("teacher_candidate", "task_success", "physics_valid"))
            or result.get("unsupported_samples") != 0
            or result.get("replay", {}).get("passed") is not True
            or any(result["acceptance"][key] != "pass"
                   for key in ("execution", "process", "result", "intent"))
            or result["visual_review"] != read(trial / "review/verdict.json")):
        raise ValueError(f"Not a reviewed demonstration: {trial}")
    evidence = read(trial / "evidence.json")
    hashes = {name: file_hash(trial / name) for name in ("trajectory.npz", "scene.mjb", "layout.json")}
    if any(hashes[name] != evidence[name] for name in hashes):
        raise ValueError(f"Changed teacher evidence: {trial}")
    return hashes


def load_source(trial: Path) -> _Source:
    """Load immutable teacher planning inputs once for repeated proposals.

    Args:
        trial: Reviewed source trial containing a scene and 1 kHz trajectory.

    Returns:
        Reference model, palm poses, controls, and initial joint state.
    """
    reference = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
    with np.load(trial / "trajectory.npz", allow_pickle=False) as archive:
        hands = archive["hand_poses"]
        controls = archive["ctrl"]
        if (hands.shape != (len(controls) + 1, 2, 7)
                or not np.allclose(archive["time_s"], np.arange(len(hands)) / 1000,
                                   rtol=0, atol=1e-8)):
            raise ValueError("Expected continuous 1 kHz two-palm source data")
        return _Source(reference, hands, controls, archive["qpos"][0].copy())


def _palm_path(hands: np.ndarray, recipe: dict) -> tuple[np.ndarray, np.ndarray, Rotation]:
    right = Rotation.from_quat(hands[:, 1, [4, 5, 6, 3]])
    turning = (right * right[0].inv()).as_rotvec()[:, 2]
    yaw = np.deg2rad(recipe["yaw_deg"]) - recipe["yaw_compensation"] * turning
    rotation = Rotation.from_euler("z", yaw[:, None])
    positions = np.empty_like(hands[:, :, :3])
    orientations = np.empty_like(hands[:, :, 3:])
    for side in range(2):
        offset = hands[:, side, :3] - hands[:, 1, :3]
        positions[:, side] = rotation.apply(offset) + recipe["right_palm_m"]
        positions[:, side, 2] += hands[:, 1, 2] - hands[0, 1, 2]
        local = Rotation.from_quat(hands[:, side, [4, 5, 6, 3]])
        orientations[:, side] = (rotation * local).as_quat()[:, [3, 0, 1, 2]]
    return positions, orientations, rotation


def _arms(model: mujoco.MjModel, data: mujoco.MjData, layout: dict, positions: np.ndarray,
          orientations: np.ndarray) -> np.ndarray:
    steps = np.unique(np.r_[0:len(positions):30, len(positions) - 1])
    knots = []
    for step in steps:
        for hand, side in enumerate(("left", "right")):
            body = model.body(f"{side}_hand_C_MC").id
            group = layout["groups"][("arm_L", "arm_R")[hand]]
            joints = np.asarray([model.joint(name).id for name in group])
            if not _solve(model, data, body, joints, positions[step, hand], orientations[step, hand]):
                raise ValueError(f"Unreachable {side} palm at {step} ms")
        knots.append(data.qpos[layout["qpos_indices"][:14]].copy())
    return CubicSpline(steps, knots, bc_type="clamped")(np.arange(len(positions) - 1))


def _fingers(reference: mujoco.MjModel, controls: np.ndarray, layout: dict, recipe: dict) -> np.ndarray:
    clock = np.arange(len(controls)) / 1000
    ramp = np.clip(clock / 1.2, 0, 1)
    release = np.clip((clock - 3.9) / 0.7, 0, 1)
    result = np.zeros((len(clock), 44))
    for index, name in enumerate(layout["active"][14:]):
        column = result[:, index]
        if not name.endswith(("thumb_MCP_AA", "pinky_CMC")):
            side = name.split("_")[0]
            joint = reference.joint(f"{side}__{name}").id
            drive, = np.flatnonzero(reference.actuator_trnid[:, 0] == joint)
            column[:] = controls[:, drive]
        if name == "right_thumb_CMC_AA":
            column += recipe["thumb_squeeze_rad"] * ramp
            column -= recipe["thumb_relax_rad"] * release
        elif name == "right_thumb_MCP_AA":
            column[:] = recipe["thumb_spread_rad"] * ramp
        elif name == "right_pinky_CMC":
            column[:] = recipe["pinky_curl_rad"] * ramp
        elif name.startswith("right_") and name.endswith("_PIP"):
            column -= recipe["pip_relax_rad"] * ramp
        margin = recipe["minimum_angles_rad"].get(name)
        if margin is not None:
            np.maximum(column, margin, out=column)
    return result


def plan(model: mujoco.MjModel, trial: Path, recipe: dict, *,
         source: _Source | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Generate the initial free stand pose and 1 kHz absolute S2 targets in policy order.

    The reference supplies relative hand geometry, finger timing and the initial
    object state. No later object coordinates or external forces enter execution.
    The first-frame IK is recomputed from the recipe seed after translating and
    yawing the supporting palm, then used as the arm interpolation start.

    Args:
        model: S2 stand scene with a named ``stand_start`` keyframe.
        trial: Reviewed source trial path.
        recipe: Complete S2 fold recipe, including the prior IK seed.
        source: Optional cached teacher model and trajectory inputs.

    Returns:
        Initial full ``qpos [72]`` and absolute 1 kHz targets ``[T, 58]``.
    """
    layout = _layout(model)
    source = load_source(trial) if source is None else source
    hands = source.hands
    fingers = _fingers(source.reference, source.controls, layout, recipe)
    original = mujoco.MjData(source.reference)
    original.qpos[:] = source.initial_qpos
    positions, orientations, rotation = _palm_path(hands, recipe)
    approach = np.interp(np.arange(len(hands)), recipe["approach_ms"], [0, 1, 1, 0])
    positions[:, 0] += approach[:, None] * np.asarray(recipe["left_offset_m"])
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand_start").id)
    for index in range(58, model.njnt):
        name = model.joint(index).name
        data.joint(name).qpos[:] = original.joint(name).qpos
    stand = data.joint("rightRail_free").qpos
    stand[:3] = rotation[0].apply(stand[:3] - hands[0, 1, :3]) + recipe["right_palm_m"]
    attitude = Rotation.from_quat(stand[[4, 5, 6, 3]])
    stand[3:] = (rotation[0] * attitude).as_quat()[[3, 0, 1, 2]]
    addresses = layout["qpos_indices"]
    data.qpos[addresses[:14]] = recipe["ik_seed_rad"]
    data.qpos[addresses[14:]] = fingers[0]
    for hand, side in ((1, "right"), (0, "left")):
        body = model.body(f"{side}_hand_C_MC").id
        group = layout["groups"][("arm_L", "arm_R")[hand]]
        joints = np.asarray([model.joint(name).id for name in group])
        if not _solve(model, data, body, joints, positions[0, hand], orientations[0, hand]):
            raise ValueError(f"Unreachable {side} palm at initial pose")
    initial = data.qpos.copy()
    arms = _arms(model, data, layout, positions, orientations)
    lower, upper = np.asarray(layout["bounds_rad"])[:14].T
    margin = recipe["arm_margin_rad"]
    if margin <= 0 or np.any(upper - lower <= 2 * margin):
        raise ValueError("Invalid S2 arm range margin")
    arms = np.clip(arms, lower + margin, upper - margin)
    if np.max(np.abs(arms[0] - initial[addresses[:14]])) > 1e-4:
        raise ValueError("Initial arm branch does not match the requested support pose")
    data.qpos[:] = initial
    mujoco.mj_forward(model, data)
    for contact in data.contact:
        bodies = [model.body(model.geom_bodyid[geom]).name for geom in contact.geom]
        if set(bodies) == {"rightRail", "right_hand_C_MC"}:
            sign = 1 if bodies[0] == "rightRail" else -1
            address = int(model.joint("rightRail_free").qposadr[0])
            initial[address:address + 3] -= sign * contact.frame[:3] * recipe["palm_clearance_m"]
            break
    else:
        raise ValueError("Missing initial palm contact for grip fitting")
    return initial, np.column_stack((arms, fingers))


def _validate(model: mujoco.MjModel, rows: dict, urdf: Path) -> dict:
    source = ET.parse(urdf)
    names = rows["joint_names"]
    speeds = np.array([float(source.find(f"joint[@name='{name}']/limit").attrib["velocity"]) for name in names])
    if not np.isfinite(speeds).all() or np.any(speeds <= 0):
        raise ValueError("Missing S2 joint speed limits")
    joints = [model.joint(name).id for name in names]
    ratio = np.abs(rows["qvel"][:, model.jnt_dofadr[joints]]) / speeds
    lower, upper = model.jnt_range[joints].T
    excess = np.maximum(lower - rows["joint_position"], rows["joint_position"] - upper)
    penetration = float(rows["penetration"].max())
    forbidden = int(rows["forbidden_contact"].sum())
    caps = model.actuator_forcerange[_layout(model)["control_indices"], 1]
    torque = np.abs(rows["drive_torque_nm"])
    valid = not forbidden and penetration <= 0.005 and ratio.max() <= 1.00001 and excess.max() <= 1e-5
    return dict(physics_valid=bool(valid), simulation_complete=True, steps=len(rows["ctrl"]),
                forbidden_samples=forbidden, bench_samples=int(rows["bench_contact"].sum()),
                max_penetration_m=penetration, peak_speed_ratio=ratio.max(axis=0),
                limit_excess_rad=np.maximum(0, excess.max(axis=0)), peak_torque_nm=torque.max(axis=0),
                saturation_steps=(torque >= caps - 1e-9).sum(axis=0),
                support_normal_range_n=[float(rows["support_force_n"].min()), float(rows["support_force_n"].max())])


def publish(model: mujoco.MjModel, scene: Path, trial: Path, recipe: dict, urdf: Path,
            output: Path, rows: dict, report: dict, evidence: dict,
            task: dict, audit: dict) -> dict:
    """Write a physics-passed S2 trial and replay its integrated states.

    Args:
        model: Shared compiled S2 scene model, not modified by this function.
        scene: Source scene directory for the linked ``scene.mjb``.
        trial: Reviewed teacher trial path.
        recipe: Proposal recipe used to generate the rows.
        urdf: S2 joint-limit source for provenance.
        output: New trial directory; must not already exist.
        rows: Integrated trajectory arrays including state and contact channels.
        report: Physics diagnostics to extend with replay and acceptance.
        evidence: Verified teacher artifact hashes.
        task: Frozen teacher program and intent criteria.
        audit: S2 scene physics audit.

    Returns:
        Trial result with replay, physics, and provisional acceptance fields.
    """
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    (output / "scene.mjb").symlink_to((scene / "scene.mjb").resolve())
    write(output / "layout.json", _layout(model))
    write(output / "audit.json", audit)
    write(output / "recipe.json", recipe)
    write(output / "program.json", task)
    np.savez_compressed(output / "trajectory.npz", **rows)
    report["replay"] = replay(output)
    write(output / "result.json", report)
    report = finish(task, output)
    _audit_robot(report, task, rows["support_force_n"])
    write(output / "result.json", report)
    hashes = {name: file_hash(output / name) for name in
              ("trajectory.npz", "scene.mjb", "layout.json", "program.json", "recipe.json", "audit.json")}
    write(output / "evidence.json", dict(**hashes, source=evidence, urdf_sha256=file_hash(urdf)))
    return report


def main() -> None:
    """Execute and replay one private S2 proposal, leaving intent unverified for independent review."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "trial", "recipe", "urdf", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    evidence = verify_source(args.trial)
    task = read(args.trial / "program.json")
    recipe = read(args.recipe)
    audit = read(args.scene / "audit.json")
    model = mujoco.MjModel.from_binary_path(str(args.scene / "scene.mjb"))
    if not audit.get("training_physics") or _layout(model) != read(args.scene / "layout.json"):
        raise ValueError("Expected audited S2 training scene")
    initial, targets = plan(model, args.trial, recipe)
    rows = simulate(model, initial, targets)
    rows["source_time"] = np.minimum(rows["time_s"], task["interval"][1])
    rows["program_time"] = rows["source_time"]
    report = _validate(model, rows, args.urdf)
    report = publish(model, args.scene, args.trial, recipe, args.urdf, args.output, rows, report,
                     evidence, task, audit)
    print(report["acceptance"], report["teacher_candidate"])


if __name__ == "__main__":
    main()
