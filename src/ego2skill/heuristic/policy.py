"""Plan S2 contacts from measured geometry and respond to two fingertip loads."""

from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

from ego2skill.sim.bottle_contact_ik import GraspPlan, drive_contacts, plan_contacts
from ego2skill.sim.bottle_feedback import DECISION_MS, MIN_LOAD_N, WINDOW_MS, probe_pinch
from ego2skill.sim.bottle_randomization import (
    BODY_HEIGHT_SCALE_LIMITS,
    BODY_RADIUS_SCALE_LIMITS,
    TABLE_HEIGHT_LIMITS_M,
    XY_LIMITS_M,
)
from ego2skill.sim.bottle_s2 import BOTTLE_XY_M, SUPPORT_TOP_M, BottleS2Scenario, build_bottle_s2


@dataclass(frozen=True)
class Program:
    """One fixed controller, including its initial aperture and recovery rule.

    Attributes:
        name: Stable identifier for paired trials.
        plan: Contact IK parameters in metres, seconds and radians.
        opening: Fraction of approach aperture remaining at the probe.
        min_grip: Minimum fraction of loaded forward-stroke samples before
            adding one recovery turn. Zero disables the extra turn.
    """

    name: str
    plan: GraspPlan
    opening: float = 0.18
    min_grip: float = 0.0


def programs() -> tuple[Program, ...]:
    """Return the finite search space in deterministic tie-break order."""
    standard = GraspPlan()
    firm = replace(standard, pinch_start=-0.30, pinch_sweep=1.88, prior_weight=0.04,
                   support_squeeze=0.0045, support_height=0.78, pinch_squeeze=0.0035,
                   pinch_depth=0.003)
    return (
        Program("standard", standard),
        Program("recover", standard, min_grip=0.95),
        Program("firm", firm),
        Program("near", replace(firm, place_x=-0.04, place_y=-0.175, place_height=0.019)),
    )


def planning_scene(robot_xml: Path, scene_xml: Path, cap_xyz: np.ndarray,
                   table_z: float, radius: float, joints: np.ndarray
                   ) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Build a separate axisymmetric IK scene from the first depth observation.

    Args:
        robot_xml: Fixed S2 robot MJCF.
        scene_xml: Nominal assembled bottle MJCF.
        cap_xyz: Estimated cap origin [3] in world metres.
        table_z: Measured table plane in metres.
        radius: Measured barrel radius in metres.
        joints: Initial 58 robot coordinates in native qpos order, radians.

    Returns:
        A planning model and state with nominal dynamics, yaw and fill.
    """
    nominal, initial = build_bottle_s2(robot_xml, scene_xml=scene_xml)
    barrel = nominal.geom("bottle_geom_1")
    body_top = barrel.pos[2] + barrel.size[1]
    cap_height = initial.body("cap").xpos[2] - SUPPORT_TOP_M
    scale = 1.0 + (cap_xyz[2] - table_z - cap_height) / body_top
    bounds = np.array(XY_LIMITS_M)
    measured = BottleS2Scenario(
        xy_m=tuple(np.clip(cap_xyz[:2] - BOTTLE_XY_M, -bounds, bounds).tolist()),
        table_height_m=float(np.clip(table_z - SUPPORT_TOP_M, *TABLE_HEIGHT_LIMITS_M)),
        body_height_scale=float(np.clip(scale, *BODY_HEIGHT_SCALE_LIMITS)),
        body_radius_scale=float(np.clip(radius / barrel.size[0], *BODY_RADIUS_SCALE_LIMITS)),
        ready_qpos_rad=tuple(joints.tolist()),
    )
    return build_bottle_s2(robot_xml, scene_xml=scene_xml, scenario=measured)


class _PadLoads:
    """Simulate two distal load cells, including contact against any counterpart."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.channel = np.full(model.ngeom, -1, dtype=int)
        for index, finger in enumerate(("thumb", "index")):
            distal = model.body(f"right_{finger}_DP").id
            self.channel[model.geom_bodyid == distal] = index
        self.loads = np.full((WINDOW_MS, 2), np.nan)

    def sample(self, data: mujoco.MjData) -> np.ndarray:
        """Sum unlabelled normal forces [thumb, index] in newtons."""
        channels = self.channel[data.contact.geom]
        rows, sides = np.nonzero((channels >= 0) & (data.contact.efc_address[:, None] >= 0))
        loads = np.zeros(2)
        wrench = np.empty(6)
        for row, side in zip(rows, sides):
            mujoco.mj_contactForce(self.model, data, int(row), wrench)
            loads[channels[row, side]] += wrench[0]
        return loads

    def __call__(self, step: int, data: mujoco.MjData) -> None:
        start = DECISION_MS - WINDOW_MS
        if start <= step < DECISION_MS:
            self.loads[step - start] = self.sample(data)


class _GripMonitor:
    """Sample sustained two-pad loading at 100 Hz during forward sweeps."""

    def __init__(self, pads: _PadLoads, start_ms: int, period_ms: int) -> None:
        self.pads = pads
        self.start_ms = start_ms
        self.period_ms = period_ms
        self.samples = 0
        self.loaded = 0

    def __call__(self, step: int, data: mujoco.MjData) -> None:
        phase = (step - self.start_ms) % self.period_ms
        if step < self.start_ms or phase % 10 or not 0.05 <= phase / self.period_ms < 0.6:
            return
        self.samples += 1
        self.loaded += int(np.all(self.pads.sample(data) >= MIN_LOAD_N))


def execute(model: mujoco.MjModel, data: mujoco.MjData,
            planner: tuple[mujoco.MjModel, mujoco.MjData], prior: np.ndarray,
            program: Program) -> tuple[np.ndarray, np.ndarray, dict]:
    """Execute one continuous program with no preview or physical reset.

    Args:
        model: Live S2 model for sensing and actuation.
        data: Initial physical state. Advanced in place by the 1 kHz servo.
        planner: Separate estimated scene from the initial depth frame.
        prior: Source posture cues, [2,22] in radians.
        program: Frozen contact parameters and recovery threshold.

    Returns:
        Commands [T,58] in actuator order, audit-only qpos [T+1,72], and
        decisions based on observations up to the respective boundaries.
    """
    plan = program.plan
    if plan.strokes < 2 or plan.stroke_s < 0.1 or not 0 <= program.min_grip <= 1:
        raise ValueError("Grip monitoring requires at least two strokes and a valid threshold")
    times, poses = plan_contacts(*planner, plan, prior)
    pads = _PadLoads(model)
    probe = probe_pinch(model, data, times, poses, program.opening, pads,
                        "simulated_distal_normal_load_n")
    start = probe.feedback["turn_ms"]
    period = round(plan.stroke_s * 1000)
    decision = start + (plan.strokes - 1) * period
    monitor = _GripMonitor(pads, start, period)
    turns, turned = drive_contacts(model, data, probe.times, probe.poses, start_ms=DECISION_MS,
                                    stop_s=decision / 1000, observe=monitor)
    fraction = monitor.loaded / monitor.samples
    extra = fraction < program.min_grip
    # The last stroke begins identically for both schedules. Replan only in
    # the static estimate, never in a copy of the live integration state.
    if extra:
        times, poses = plan_contacts(*planner, replace(plan, strokes=plan.strokes + 1), prior)
        times = times + (start - 4450) / 1000
    else:
        times, poses = probe.times, probe.poses
    tail, end = drive_contacts(model, data, times, poses, start_ms=decision)
    feedback = dict(probe.feedback, turn_decision_ms=decision, loaded_samples=monitor.loaded,
                    grip_samples=monitor.samples, grip_fraction=fraction, extra_turn=extra)
    return (np.vstack((probe.controls, turns, tail)),
            np.vstack((probe.states, turned[1:], end[1:])), feedback)
