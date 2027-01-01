"""Search periodic left-hand commands and evaluate frozen commands on held-out balls.

The provided S2 XML supplies the authored 22-joint Sharpa hand, contact meshes,
and position actuators. Other S2 joints are removed from the in-memory scene,
which fixes the wrist at one sampled orientation throughout a trial.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from math import cos, pi, sin
from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np

from ego2skill.sim.bottle_s2 import _absolute_mesh_directory
from ego2skill.tools.io import dump, file_hash


@dataclass(frozen=True)
class Cycle:
    """Open-loop finger-wave parameters in radians and hertz."""

    amplitude: float
    frequency_hz: float
    phase_rad: float
    direction: int
    pip_ratio: float = 0.0
    thumb_opposition_rad: float = 0.0
    thumb_phase_rad: float = 0.0


def build_model(robot_xml: Path, *, friction: float = 1.5, mass: float = 0.055,
                wrist_roll_rad: float = 0.0) -> mujoco.MjModel:
    """Compile the existing left Sharpa hand with a free, grasp-sized sphere.

    Args:
        robot_xml: Existing fixed-wrist S2 XML with its referenced meshes.
        friction: Ball sliding friction coefficient.
        mass: Ball mass in kilograms.
        wrist_roll_rad: Fixed hand roll about the wrist's local finger axis.

    Returns:
        Compiled 22-actuator hand and one free ball, with a fixed wrist.

    Raises:
        ValueError: The source does not contain the expected 22-axis hand.
    """
    root = ElementTree.parse(robot_xml).getroot()
    _absolute_mesh_directory(root, robot_xml.resolve())
    hand = root.find(".//body[@name='left_hand_C_MC']")
    if hand is None:
        raise ValueError("Source has no left Sharpa hand root")
    hand.set("quat", f"{cos(wrist_roll_rad / 2)} 0 0 {sin(wrist_roll_rad / 2)}")
    for parent in root.iter():
        for joint in list(parent.findall("joint")):
            if not joint.get("name", "").startswith("left_"):
                parent.remove(joint)
    actuators = root.find("actuator")
    for actuator in list(actuators):
        if not actuator.get("joint", "").startswith("left_"):
            actuators.remove(actuator)
    world = root.find("worldbody")
    ball = ElementTree.SubElement(world, "body", name="hl_ball", pos="0 0 0")
    ElementTree.SubElement(ball, "freejoint", name="hl_ball_free")
    ElementTree.SubElement(
        ball, "geom", name="hl_ball_geom", type="sphere", size="0.040",
        mass=str(mass), friction=f"{friction} 0.01 0.001",
        condim="4", solref="0.008 1", rgba="0.9 0.25 0.15 1",
    )
    model = mujoco.MjModel.from_xml_string(ElementTree.tostring(root, encoding="unicode"))
    names = [model.joint(i).name for i in range(model.njnt)]
    if model.nu != 22 or len(names) != 23 or any(
        not name.startswith("left_") for name in names[:-1]
    ) or names[-1] != "hl_ball_free":
        raise ValueError(f"Expected 22 left-hand drives and one free ball, got {names}")
    return model


def _base_controls(model: mujoco.MjModel) -> np.ndarray:
    controls = np.zeros(model.nu)
    for finger in ("index", "middle", "ring", "pinky"):
        controls[model.actuator(f"left_{finger}_MCP_FE_ctrl").id] = 0.38
        controls[model.actuator(f"left_{finger}_PIP_ctrl").id] = 0.42
        controls[model.actuator(f"left_{finger}_DIP_ctrl").id] = 0.16
    controls[model.actuator("left_thumb_CMC_FE_ctrl").id] = 0.48
    controls[model.actuator("left_thumb_MCP_FE_ctrl").id] = 0.28
    controls[model.actuator("left_thumb_IP_ctrl").id] = 0.35
    return controls


def _hand_qpos(model: mujoco.MjModel, controls: np.ndarray) -> np.ndarray:
    """Map actuator-ordered targets to their native joint qpos addresses."""
    qpos = np.zeros(model.nq)
    for actuator_id, target in enumerate(controls):
        joint_id = int(model.actuator_trnid[actuator_id, 0])
        if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Actuator {actuator_id} does not drive a hinge")
        qpos[int(model.jnt_qposadr[joint_id])] = target
    return qpos


def rollout(model: mujoco.MjModel, cycle: Cycle, *, offset: tuple[float, float, float],
            duration_s: float = 1.8,
            anchor: tuple[float, float, float] = (0.070, 1.065, 1.320),
            anchor_local: tuple[float, float, float] | None = None,
            trace_path: Path | None = None) -> dict[str, float | bool]:
    """Measure signed unwrapped rotation about world X and ball retention.

    Args:
        model: Freshly compiled or reusable isolated ball model.
        cycle: Frozen open-loop command parameters.
        offset: Ball position perturbation in world meters.
        duration_s: Simulation horizon in seconds.
        anchor: Nominal preplaced ball center in world meters.
        anchor_local: Optional ball center relative to the hand root at its
            initial posture. Offset then uses that same local frame.
        trace_path: Optional compressed, decimated replay trajectory output.

    Returns:
        Signed net X rotation, peak angular excursion, final displacement,
        initial penetration, ball drop flag, and contact continuity metrics.
        Multi-contact requires simultaneous contact by two distinct digits.
    """
    if not np.isfinite(duration_s) or duration_s < model.opt.timestep:
        raise ValueError("The ball rollout must span at least one time step")
    data = mujoco.MjData(model)
    base = _base_controls(model)
    base[model.actuator("left_thumb_CMC_AA_ctrl").id] = cycle.thumb_opposition_rad
    data.qpos[:] = _hand_qpos(model, base)
    ball_joint = model.joint("hl_ball_free").id
    ball_qadr = int(model.jnt_qposadr[ball_joint])
    data.qpos[ball_qadr + 3] = 1.0
    if anchor_local is None:
        center = np.asarray(anchor) + np.asarray(offset)
    else:
        mujoco.mj_forward(model, data)
        hand_body = model.body("left_hand_C_MC").id
        center = data.xpos[hand_body] + data.xmat[hand_body].reshape(3, 3) @ (
            np.asarray(anchor_local) + np.asarray(offset)
        )
    data.qpos[ball_qadr:ball_qadr + 3] = center
    data.ctrl[:] = base
    mujoco.mj_forward(model, data)
    ball_dof = int(model.jnt_dofadr[ball_joint])
    ball_geom = model.geom("hl_ball_geom").id
    finger_for_geom = {}
    for geom_id, body_id in enumerate(model.geom_bodyid):
        body_name = model.body(int(body_id)).name
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            if body_name.startswith(f"left_{finger}_"):
                finger_for_geom[geom_id] = finger
                break
    initial_penetration = max(
        (max(0.0, -float(contact.dist)) for contact in data.contact
         if ball_geom in (contact.geom1, contact.geom2)), default=0.0
    )
    signed_angle = 0.0
    peak_angle = 0.0
    peak_displacement = 0.0
    contact_steps = 0
    multi_contact_steps = 0
    longest_contact_gap = 0
    contact_gap = 0
    longest_multi_contact_gap = 0
    multi_contact_gap = 0
    rotation = np.zeros(9)
    trace = []
    dropped = False
    steps = round(duration_s / model.opt.timestep)
    for step in range(steps):
        time_s = step * model.opt.timestep
        phase = cycle.direction * 2 * pi * cycle.frequency_hz * max(0.0, time_s - 0.25)
        command = base.copy()
        for finger, shift in (("thumb", 0.0), ("index", cycle.phase_rad),
                              ("middle", cycle.phase_rad + 2.1),
                              ("ring", cycle.phase_rad + 4.2)):
            name = "CMC_FE" if finger == "thumb" else "MCP_FE"
            index = model.actuator(f"left_{finger}_{name}_ctrl").id
            command[index] += cycle.amplitude * sin(
                phase + shift + (cycle.thumb_phase_rad if finger == "thumb" else 0.0)
            )
            if finger in ("index", "middle", "ring"):
                pip = model.actuator(f"left_{finger}_PIP_ctrl").id
                command[pip] += cycle.pip_ratio * cycle.amplitude * sin(phase + shift + 0.8)
        data.ctrl[:] = np.clip(command, model.actuator_ctrlrange[:, 0],
                               model.actuator_ctrlrange[:, 1])
        mujoco.mj_step(model, data)
        # Free-joint angular qvel is body-local. The post-step qpos quaternion
        # supplies the current local-to-world rotation without stale cvel data.
        mujoco.mju_quat2Mat(rotation, data.qpos[ball_qadr + 3:ball_qadr + 7])
        world_angular = rotation.reshape(3, 3) @ data.qvel[ball_dof + 3:ball_dof + 6]
        signed_angle += float(world_angular[0]) * model.opt.timestep
        peak_angle = max(peak_angle, abs(signed_angle))
        touching_fingers = {
            finger_for_geom.get(contact.geom2 if contact.geom1 == ball_geom else contact.geom1)
            for contact in data.contact
            if ball_geom in (contact.geom1, contact.geom2)
        }
        touching_fingers.discard(None)
        touching = bool(touching_fingers)
        multi_contact = len(touching_fingers) >= 2
        contact_steps += int(touching)
        multi_contact_steps += int(multi_contact)
        contact_gap = 0 if touching else contact_gap + 1
        multi_contact_gap = 0 if multi_contact else multi_contact_gap + 1
        longest_contact_gap = max(longest_contact_gap, contact_gap)
        longest_multi_contact_gap = max(longest_multi_contact_gap, multi_contact_gap)
        if trace_path is not None and step % 5 == 0:
            trace.append((float(data.time), data.qpos.copy(), data.qvel.copy(),
                          data.ctrl.copy(), int(touching), signed_angle))
        ball_position = data.qpos[ball_qadr:ball_qadr + 3]
        peak_displacement = max(peak_displacement, float(np.linalg.norm(ball_position - center)))
        if data.warning.number.any() or not np.isfinite(data.qpos).all():
            raise RuntimeError(f"Invalid ball simulation at step {step}")
        if peak_displacement > 0.09:
            dropped = True
            break
    displacement = float(np.linalg.norm(data.qpos[ball_qadr:ball_qadr + 3] - center))
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            trace_path, time_s=np.array([row[0] for row in trace]),
            qpos=np.array([row[1] for row in trace]),
            qvel=np.array([row[2] for row in trace]),
            ctrl=np.array([row[3] for row in trace]),
            ball_contact=np.array([row[4] for row in trace]),
            net_world_x_rad=np.array([row[5] for row in trace]),
        )
    return dict(net_x_rad=round(signed_angle, 4), peak_abs_x_rad=round(peak_angle, 4),
                displacement_m=round(displacement, 4),
                peak_displacement_m=round(peak_displacement, 4), dropped=bool(dropped),
                initial_max_penetration_m=round(initial_penetration, 5),
                contact_fraction=round(contact_steps / (step + 1), 4),
                multi_contact_fraction=round(multi_contact_steps / (step + 1), 4),
                longest_contact_gap_s=round(longest_contact_gap * model.opt.timestep, 3),
                longest_multi_contact_gap_s=round(
                    longest_multi_contact_gap * model.opt.timestep, 3
                ),
                elapsed_s=round(float(data.time), 3))


def _retained(item: dict) -> bool:
    return (not item["dropped"]
            and item["initial_max_penetration_m"] <= 0.005
            and item["contact_fraction"] >= 0.95
            and item["multi_contact_fraction"] >= 0.8
            and item["longest_multi_contact_gap_s"] <= 0.05
            and item["peak_displacement_m"] <= 0.03)


def main() -> None:
    """Rank cycles on perturbed grasps, freeze one, then evaluate paired static controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-xml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for results and replay")
    args = parser.parse_args()
    source_hash = file_hash(args.robot_xml)
    args.output.mkdir(parents=True, exist_ok=False)
    anchor_local = (0.07000327, -0.07000147, 0.15749891)
    placements = ((0.0, 0.0, 0.0), (-0.004, 0.0, 0.0),
                  (0.004, 0.0, 0.0), (0.0, -0.004, 0.0),
                  (0.0, 0.004, 0.0), (0.0, 0.0, -0.004),
                  (0.0, 0.0, 0.004))
    geometry = []
    models = {}
    for tilt in (0.0, -pi / 4, -pi / 2):
        model = build_model(args.robot_xml, wrist_roll_rad=tilt)
        stable = []
        for placement in placements:
            stationary = rollout(model, Cycle(0.0, 1.1, 0.0, 1),
                                 offset=placement, anchor_local=anchor_local,
                                 duration_s=1.0)
            geometry.append(dict(wrist_roll_rad=tilt, placement_local_m=placement,
                                 **stationary))
            if (not stationary["dropped"] and stationary["contact_fraction"] >= 0.95
                    and stationary["multi_contact_fraction"] >= 0.8
                    and stationary["initial_max_penetration_m"] <= 0.005):
                stable.append((placement, stationary))
        models[tilt] = (model, [item[0] for item in sorted(
            stable, key=lambda item: item[1]["initial_max_penetration_m"]
        )[:2]])
    candidates = [
        Cycle(amplitude, frequency, phase, direction, 0.0, 0.0, thumb_phase)
        for amplitude in (0.025, 0.04, 0.055)
        for frequency in (0.55, 1.1)
        for phase in (0.0, 0.6)
        for direction in (-1, 1)
        for thumb_phase in (0.0, 1.2)
    ]
    search = []
    for tilt, (model, offsets) in models.items():
        for placement in offsets:
            for cycle in candidates:
                result = rollout(model, cycle, offset=placement,
                                 anchor_local=anchor_local)
                search.append(dict(wrist_roll_rad=tilt, placement_local_m=placement,
                                   parameters=asdict(cycle), **result))
    eligible = [item for item in search if _retained(item)]
    if not eligible:
        raise RuntimeError("No candidate retained the ball with shallow initial contact")
    robustness = []
    training_cases = (
        ((0.001, 0.0, -0.001), 1.4, 0.054),
        ((-0.001, 0.0, 0.001), 1.6, 0.056),
        ((0.0, -0.001, 0.001), 1.5, 0.055),
    )
    training_models = {}
    for candidate in sorted(eligible, key=lambda item: item["net_x_rad"],
                            reverse=True)[:24]:
        trials = []
        for offset, friction, mass in training_cases:
            model_key = (candidate["wrist_roll_rad"], friction, mass)
            if model_key not in training_models:
                training_models[model_key] = build_model(
                    args.robot_xml, friction=friction, mass=mass,
                    wrist_roll_rad=candidate["wrist_roll_rad"],
                )
            trial_model = training_models[model_key]
            placement = tuple(np.asarray(candidate["placement_local_m"]) + np.asarray(offset))
            trials.append(rollout(trial_model, Cycle(**candidate["parameters"]),
                                  offset=placement, anchor_local=anchor_local))
        robustness.append(dict(candidate=candidate, trials=trials,
                               retained_count=sum(_retained(trial) for trial in trials)))
    selected_training = max(
        robustness,
        key=lambda item: (item["retained_count"],
                          min(trial["net_x_rad"] for trial in item["trials"])),
    )
    selected = selected_training["candidate"]
    frozen = Cycle(**selected["parameters"])
    blind = []
    long_horizon = None
    # These conditions are specified independently of candidate scores.
    for case_id, offset, friction, mass in (
        (301, (0.0012, 0.0008, -0.0007), 1.3, 0.052),
        (302, (-0.0012, -0.0008, 0.0007), 1.7, 0.058),
        (303, (0.0008, -0.0012, -0.0007), 1.45, 0.057),
        (304, (-0.0008, 0.0012, 0.0007), 1.55, 0.053),
    ):
        held_out = build_model(args.robot_xml, friction=friction, mass=mass,
                               wrist_roll_rad=selected["wrist_roll_rad"])
        placement = tuple(np.asarray(selected["placement_local_m"]) + np.asarray(offset))
        baseline = rollout(held_out, Cycle(0.0, 1.1, 0.0, 1,
                                           thumb_opposition_rad=frozen.thumb_opposition_rad),
                           offset=placement, anchor_local=anchor_local)
        trace_path = args.output / "heldout_302.npz" if case_id == 302 else None
        blind.append(dict(case_id=case_id, offset_local_m=offset, friction=friction, mass_kg=mass,
                          no_wave_net_x_rad=baseline["net_x_rad"],
                          replay=trace_path.name if trace_path is not None else None,
                          **rollout(held_out, frozen, offset=placement,
                                    anchor_local=anchor_local, trace_path=trace_path)))
        if case_id == 302:
            long_horizon = rollout(held_out, frozen, offset=placement,
                                   anchor_local=anchor_local, duration_s=6.0)
    result = dict(source_xml=str(args.robot_xml.resolve()), source_sha256=source_hash,
                  mujoco_version=mujoco.__version__, hand_axes=22,
                  wrist="fixed during each rollout", rotation_axis_world="+X",
                  anchor_local_m=anchor_local, geometry=geometry, search=search,
                  search_eligible=len(eligible),
                  robustness_training_cases=training_cases, robustness=robustness,
                  frozen_wrist_roll_rad=selected["wrist_roll_rad"],
                  frozen_placement_local_m=selected["placement_local_m"],
                  frozen_parameters=asdict(frozen), blind=blind,
                  heldout_302_six_second=long_horizon,
                  success_threshold_rad=0.25,
                  blind_successes=sum(not item["dropped"] and item["net_x_rad"] >= 0.25
                                      and item["net_x_rad"] - item["no_wave_net_x_rad"] >= 0.25
                                      and _retained(item)
                                      for item in blind))
    dump(args.output / "results.json", result)
    print(json.dumps({"frozen_parameters": result["frozen_parameters"],
                      "frozen_wrist_roll_rad": result["frozen_wrist_roll_rad"],
                      "frozen_placement_local_m": result["frozen_placement_local_m"],
                      "blind_successes": result["blind_successes"],
                      "blind": blind}, indent=2))


if __name__ == "__main__":
    main()
