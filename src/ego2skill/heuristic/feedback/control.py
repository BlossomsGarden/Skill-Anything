"""Run a supervised turn, test lift, carry and placement on one physical clock."""

from dataclasses import replace

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator

from ego2skill.sim.bottle_contact_ik import drive_contacts, plan_contacts
from ego2skill.sim.bottle_feedback import DECISION_MS, PinchRollout, probe_pinch

from ..policy import Program, _PadLoads
from .motion import Correction
from .program import Feedback
from .sensing import Pads


class _Rollout:
    """Own one servo clock, causal observations and the immutable executed prefix."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, pinch: PinchRollout,
                 pads: Pads, rules: Feedback, planned: int) -> None:
        self.model = model
        self.data = data
        self.controls = [pinch.controls]
        self.states = [pinch.states]
        self.now = DECISION_MS
        self.pads = pads
        self.rules = rules
        self.planned = planned
        self.events = []

    def drive(self, times: np.ndarray, poses: np.ndarray, end: int) -> None:
        stop = round(float(times[end]) * 1000)
        commands, states = drive_contacts(self.model, self.data, times, poses, start_ms=self.now,
                                          stop_s=stop / 1000, observe=self.pads)
        self.controls.append(commands)
        self.states.append(states[1:])
        self.now = stop

    def decide(self, stage: str, stroke: int, first_ms: int, *, recheck: bool = False) -> str:
        signals = self.pads.window(first_ms, self.now)
        action = self.rules.decide(stage, signals, stroke, self.planned)
        if recheck and action == "slow":
            action = "stop"
        self.events.append(dict(stage=stage, stroke=stroke, first_ms=first_ms, stop_ms=self.now,
                                signals=signals, action=action))
        return action


def _knot(times: np.ndarray, seconds: float) -> int:
    index = int(np.argmin(abs(times - seconds)))
    if abs(times[index] - seconds) > 1e-6:
        raise ValueError(f"Missing motion boundary at {seconds} s")
    return index


def _probe_knots(times: np.ndarray, poses: np.ndarray, end: int) -> tuple[np.ndarray, np.ndarray]:
    # Keep the lift editable independently from the longer horizontal travel.
    interior = times[end] + np.array([0.08, 0.22, 0.38, 0.52])
    targets = PchipInterpolator(times, poses)(interior)
    return (np.insert(times, end + 1, interior), np.insert(poses, end + 1, targets, axis=0))


def _retry(planner: tuple[mujoco.MjModel, mujoco.MjData], prior: np.ndarray,
           program: Program, clock: float, lifted: np.ndarray,
           empty: bool, correction: Correction) -> tuple[np.ndarray, np.ndarray, int]:
    """Clear the rim if empty, or lower a loaded grasp before releasing."""
    plan = program.plan
    extended = replace(plan, strokes=plan.strokes + 1)
    times, poses = plan_contacts(*planner, extended, prior)
    release = _knot(times, 4.45 + (plan.strokes - 1 + 0.62) * plan.stroke_s)
    next_start = _knot(times, 4.45 + plan.strokes * plan.stroke_s)
    if empty:
        # Descending closed can knock a partially unscrewed cap off axis.
        release += 1
        opened = lifted.copy()
        right = correction.right
        delta = poses[release] - poses[release - 1]
        opened[right.qpos] = np.clip((lifted + delta)[right.qpos], *right.bounds.T)
        times = times[release:] - times[release] + clock + 1.1
        return (np.r_[clock, clock + 0.08, clock + 0.38, times],
                np.vstack((lifted, lifted, opened, poses[release:])), next_start - release + 3)
    times = times[release:] - times[release] + clock + 0.8
    times = np.r_[clock, clock + 0.1, times]
    poses = np.vstack((lifted, lifted, poses[release:]))
    return times, poses, next_start - release + 2


def execute(model: mujoco.MjModel, data: mujoco.MjData,
            planner: tuple[mujoco.MjModel, mujoco.MjData], prior: np.ndarray,
            program: Program, rules: Feedback) -> tuple[np.ndarray, np.ndarray, dict]:
    """Execute one bounded controller without resetting, peeking or re-simulating.

    Args:
        model: Live passive-bottle S2 scene with a 1 kHz servo.
        data: Physical state advanced in place; object positions are audit-only.
        planner: Separate scene estimated from the initial depth frame.
        prior: Two demonstrated hand shapes [2, 22] in radians.
        program: Geometry-selected nominal grasp and stroke parameters.
        rules: Compiled stage guards and allowed recoveries.

    Returns:
        Commands [T, 58], audit states [T+1, 72] and the decision log. A stopped
        trial ends at its failed gate and is counted by the ordinary audit.
    """
    plan = program.plan
    times, poses = plan_contacts(*planner, plan, prior)
    pinch = probe_pinch(model, data, times, poses, program.opening, _PadLoads(model),
                        "simulated_distal_normal_load_n")
    pads = Pads(model, planner[1].body("cap").xpos)
    run = _Rollout(model, data, pinch, pads, rules, plan.strokes)
    correction = Correction(planner[0])
    times, poses = pinch.times, pinch.poses
    start = pinch.feedback["turn_ms"] / 1000
    starts = [_knot(times, start + i * plan.stroke_s) for i in range(plan.strokes)]
    ends = [_knot(times, start + (i + 0.62) * plan.stroke_s) for i in range(plan.strokes)]
    for stroke in range(1, plan.strokes + 2):
        final = stroke >= plan.strokes
        end = ends[stroke - 1]
        if final:
            times, poses = _probe_knots(times, poses, end)
        run.drive(times, poses, end)
        first = round(float(times[starts[stroke - 1]]) * 1000)
        run.decide("twist", stroke, first)
        next_end = end + 5 if final else ends[stroke]
        correction.respond(times, poses, end, next_end, run.events[-1], final)
        if not final:
            continue
        run.drive(times, poses, next_end)
        action = run.decide("probe", stroke, run.now - 200)
        if action == "retry":
            empty = run.events[-1]["signals"]["grip"] == 0
            times, poses, restart = _retry(planner, prior, program, times[next_end],
                                          poses[next_end], empty, correction)
            starts.append(restart)
            ends.append(_knot(times, times[restart] + 0.62 * plan.stroke_s))
            continue
        if action == "carry":
            rise = run.events[-1]["signals"]["rise_mm"]
            if rules.probe.guard_mm is not None:
                margin = float(np.clip(rules.probe.guard_mm - rise, 0, 4))
                run.events[-1]["placement_margin_mm"] = margin
                if margin > 0:
                    correction.guard_descent(times, poses, margin)
            # Recheck after moving the cap away from the neck, before descent.
            run.drive(times, poses, next_end + 2)
            action = run.decide("carry", stroke, run.now - 200)
            if action == "slow":
                correction.respond(times, poses, next_end + 2, len(times) - 1, run.events[-1], False)
                run.drive(times, poses, next_end + 4)
                action = run.decide("carry", stroke, run.now - 200, recheck=True)
            if action == "place":
                run.drive(times, poses, -1)
        break
    feedback = dict(pinch.feedback, events=run.events, extra_turn=stroke > plan.strokes,
                    sensor="unlabelled_ideal_pad_motion_100hz")
    return np.vstack(run.controls), np.vstack(run.states), feedback
