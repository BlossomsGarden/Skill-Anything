"""Close the initial pinch using simulated finger-to-cap normal forces."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import mujoco
import numpy as np

from .bottle_contact_ik import drive_contacts
from .bottle_s2_audit import PinchObserver, longest_run_ms


DECISION_MS = 4490
WINDOW_MS = 40
MIN_LOAD_N = 0.1
MIN_CONTACT_MS = 30


@dataclass(frozen=True)
class PinchRollout:
    """Executed targets, commands, states and causal feedback on the 1 kHz clock."""

    times: np.ndarray
    poses: np.ndarray
    controls: np.ndarray
    states: np.ndarray
    feedback: dict


def _contact_ms(loads: np.ndarray) -> int:
    return longest_run_ms(np.all(loads >= MIN_LOAD_N, axis=1))


class PinchSensor(Protocol):
    """Record thumb and index normal loads [WINDOW_MS, 2] in newtons."""

    loads: np.ndarray

    def __call__(self, step: int, data: mujoco.MjData) -> None:
        """Observe the solved interval starting at step milliseconds."""
        ...


def probe_pinch(model: mujoco.MjModel, data: mujoco.MjData, times: np.ndarray,
                poses: np.ndarray, opening: float, observer: PinchSensor,
                source: str) -> PinchRollout:
    """Run through the initial probe and schedule the subsequent regrasp or turn.

    Args:
        model: Passive S2 bottle simulation.
        data: Reset state, advanced in place to DECISION_MS.
        times: Planned contact knot times in seconds.
        poses: Corresponding joint targets in radians.
        opening: Fraction of the approach aperture left open on the first try.
        observer: Collect loads over the final WINDOW_MS of the probe.
        source: Sensor name for the decision log.

    Returns:
        Entire planned schedule, executed prefix only and the observed decision.
    """
    onset = int(np.searchsorted(times, 4.45))
    if not 0 <= opening < 1 or not np.allclose(times[onset - 1:onset + 1], [4.1, 4.45]):
        raise ValueError("Expected the initial open and pinch knots at 4.1 and 4.45 s")
    opened, closed = poses[onset - 1:onset + 1]
    probe = closed + opening * (opened - closed)
    # A flat segment makes the executed PCHIP prefix independent of the branch.
    prefix_t = np.r_[times[:onset], 4.45, 4.51]
    prefix_q = np.vstack((poses[:onset], probe, probe))
    commands, states = drive_contacts(model, data, prefix_t, prefix_q,
                                      stop_s=DECISION_MS / 1000, observe=observer)
    if observer.loads.shape != (WINDOW_MS, 2) or not np.isfinite(observer.loads).all():
        raise ValueError("Invalid two-finger probe window")
    observed = _contact_ms(observer.loads)
    retry = observed < MIN_CONTACT_MS
    if retry:
        transition_t = [4.72, 4.77, 5.12]
        transition_q = [opened, opened, closed]
        close_ms = 5120
    elif opening > 0:
        transition_t = [4.67]
        transition_q = [closed]
        close_ms = 4670
    else:
        transition_t = []
        transition_q = []
        close_ms = 4510
    turn_ms = close_ms + 60
    knots = np.r_[prefix_t, transition_t, turn_ms / 1000, times[onset + 1:] + (turn_ms - 4450) / 1000]
    targets = np.vstack((prefix_q, *transition_q, closed, poses[onset + 1:]))
    feedback = dict(source=source, opening=opening,
                    decision_ms=DECISION_MS, contact_ms=observed,
                    mean_load_n=observer.loads.mean(axis=0).tolist(),
                    regrasp=retry, turn_ms=turn_ms)
    return PinchRollout(knots, targets, commands, states, feedback)


def drive_pinch(model: mujoco.MjModel, data: mujoco.MjData, times: np.ndarray,
                poses: np.ndarray, opening: float) -> PinchRollout:
    """Run a full continuous grasp using the original cap-specific force oracle.

    Args:
        model: Passive S2 bottle simulation.
        data: Reset state, advanced in place through the full trajectory.
        times: Planned contact knot times in seconds.
        poses: Native joint targets in radians.
        opening: Fraction of the approach aperture left open on the first try.

    Returns:
        Entire executed schedule, commands, states and probe decision.
    """
    observer = PinchObserver(model, DECISION_MS - WINDOW_MS, DECISION_MS)
    probe = probe_pinch(model, data, times, poses, opening, observer, "simulated_cap_normal_force_n")
    commands, states = drive_contacts(model, data, probe.times, probe.poses, start_ms=DECISION_MS)
    return PinchRollout(probe.times, probe.poses, np.vstack((probe.controls, commands)),
                        np.vstack((probe.states, states[1:])), probe.feedback)


def check_pinch(path: Path, feedback: dict) -> dict:
    """Verify the branch and two-finger reacquisition against independent replay.

    Args:
        path: Replay audit NPZ containing normal forces in newtons at 1 kHz.
        feedback: Decision recorded by the live servo.

    Returns:
        Observed contact durations and whether the indicated branch succeeded.
    """
    with np.load(path, allow_pickle=False) as archive:
        names = archive["contact_names"].tolist()
        columns = [names.index(name) for name in ("right_thumb_cap", "right_index_cap")]
        forces = archive["contact_normal_force_n"]
        loads = forces[:, columns]
        yaw = archive["relative_cap_yaw_rad"]
        clear = np.flatnonzero(archive["clearance_m"] > 0)
        placement = archive["cap_position_m"][-1, :2] - archive["bottle_position_m"][0, :2]
    window = loads[DECISION_MS - WINDOW_MS:DECISION_MS]
    observed = _contact_ms(window)
    retry = observed < MIN_CONTACT_MS
    turn = 5180 if retry else (4730 if feedback["opening"] > 0 else 4570)
    if (feedback["source"] != "simulated_cap_normal_force_n"
            or feedback["decision_ms"] != DECISION_MS or feedback["turn_ms"] != turn
            or observed != feedback["contact_ms"] or retry != feedback["regrasp"]
            or not np.allclose(window.mean(axis=0), feedback["mean_load_n"], atol=1e-8, rtol=0)):
        raise ValueError("Replay disagrees with the online pinch decision")
    settled = _contact_ms(loads[turn - WINDOW_MS:turn])
    released = longest_run_ms(forces[4720:4770, names.index("right_cap")] < MIN_LOAD_N) if retry else 0
    lift = int(clear[0]) if clear.size else turn
    bilateral = (forces[:, names.index("left_bottle")] > 0) & (forces[:, names.index("right_cap")] > 0)
    twist = float(np.sum(np.diff(yaw[turn:lift + 1]), where=bilateral[turn:lift]))
    passed = settled >= MIN_CONTACT_MS and (not retry or released >= MIN_CONTACT_MS)
    return dict(passed=passed and twist >= 0.75 and float(yaw[lift] - yaw[turn]) >= 0.75,
                regrasp=retry, before_ms=observed, released_ms=released, after_ms=settled,
                post_pinch_twist_rad=twist, placement_xy_m=placement.tolist(),
                threshold_n=MIN_LOAD_N, window_ms=WINDOW_MS, required_ms=MIN_CONTACT_MS)
