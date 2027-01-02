"""Validate S2 feedback decisions and score them against independent replay."""

from math import isfinite
from pathlib import Path

import mujoco
import numpy as np

from ego2skill.sim.bottle_feedback import DECISION_MS, MIN_CONTACT_MS, MIN_LOAD_N, WINDOW_MS
from ego2skill.sim.bottle_s2 import BottleS2Scenario, reset_bottle_s2
from ego2skill.sim.bottle_s2_audit import longest_run_ms

from .. import policy
from .program import Feedback
from .sensing import Pads


_SIGNALS = {"grip", "slip_mm_s", "dx_mm", "dy_mm", "rise_mm", "min_load_n"}
_ACTIONS = {
    "twist": ("continue", "slow", "tighten", "recenter"),
    "probe": ("carry", "retry", "stop"),
    "carry": ("place", "slow", "stop"),
}
_CLEAR_MS = 200


def _evidence(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the common 1 kHz clock, including the final non-command frame."""
    try:
        with np.load(path, allow_pickle=False) as audit:
            clock = audit["time_ms"]
            yaw = audit["relative_cap_yaw_rad"]
            clearance = audit["clearance_m"]
            names = audit["contact_names"]
            loads = audit["contact_normal_force_n"]
    except KeyError as error:
        raise ValueError(f"Missing replay channel in {path}: {error}") from error
    if (clock.ndim != 1 or clock.size < 2 or not np.array_equal(clock, np.arange(clock.size))
            or yaw.shape != clock.shape or clearance.shape != clock.shape or names.ndim != 1
            or loads.shape != (clock.size, names.size)
            or any(a.dtype.kind not in "fiu" or not np.isfinite(a).all()
                   for a in (yaw, clearance, loads))):
        raise ValueError(f"Invalid replay clock or signals in {path}")
    channels = names.tolist()
    pads = ("right_thumb_cap", "right_index_cap")
    if any(channels.count(name) != 1 for name in pads):
        raise ValueError(f"Missing or ambiguous cap contacts in {path}")
    held = np.all(loads[:, [channels.index(name) for name in pads]] > 0, axis=1)
    return yaw, clearance > 0, held


def _validate(feedback: dict, rules: Feedback, planned: int, steps: int) -> None:
    """Replay the bounded stage transitions before consulting any outcome labels."""
    events = feedback.get("events")
    previous = feedback.get("turn_ms", 0)
    if not isinstance(events, list) or type(previous) is not int or previous < 0:
        raise ValueError("Expected feedback events and a valid turn clock")
    stage = "twist"
    stroke = 1
    recheck = False
    for index, event in enumerate(events):
        if (not isinstance(event, dict) or event.get("stage") != stage or stage not in _ACTIONS
                or type(event.get("stroke")) is not int or event["stroke"] != stroke):
            raise ValueError(f"Unexpected stage or stroke at event {index}")
        first, stop = event.get("first_ms"), event.get("stop_ms")
        if (type(first) is not int or type(stop) is not int or not previous <= first < stop <= steps
                or (stage == "twist" and stop - first < 2) or (recheck and stop - first != 200)):
            raise ValueError(f"Invalid replay window at event {index}")
        previous = stop
        signals = event.get("signals")
        if (not isinstance(signals, dict) or signals.keys() != _SIGNALS
                or any(type(v) not in (int, float) or not isfinite(v) for v in signals.values())
                or not 0 <= signals["grip"] <= 1 or min(signals["slip_mm_s"], signals["min_load_n"]) < 0):
            raise ValueError(f"Invalid signals at event {index}")
        action = event.get("action")
        expected = rules.decide(stage, signals, stroke, planned)
        if recheck and expected == "slow":
            expected = "stop"
        if action not in _ACTIONS[stage] or action != expected:
            raise ValueError(f"Action disagrees with {stage} rules at event {index}")
        if action == "stop" and stop != steps:
            raise ValueError("Stop decision must terminate the trajectory")
        if action == "carry" and rules.probe.guard_mm is not None:
            margin = float(np.clip(rules.probe.guard_mm - signals["rise_mm"], 0, 4))
            if event.get("placement_margin_mm") != margin:
                raise ValueError("Placement correction differs from probe guard")
        if stage == "twist" and stroke >= planned:
            stage = "probe"
        elif stage == "twist" or action == "retry":
            if stroke > planned:
                raise ValueError("Only one retry is permitted")
            stage = "twist"
            stroke += 1
        elif action == "carry":
            stage = "carry"
        elif stage == "carry" and action == "slow":
            recheck = True
        else:
            stage = "done"
    if stage != "done":
        raise ValueError(f"Missing {stage} event for stroke {stroke}")
    if "extra_turn" in feedback and feedback["extra_turn"] is not (stroke > planned):
        raise ValueError("extra_turn disagrees with recorded retry")


def verify_sensors(model: mujoco.MjModel, scenario: BottleS2Scenario, controls: np.ndarray,
                   cap_xyz: np.ndarray, feedback: dict) -> None:
    """Reconstruct all observed tactile features from commands on a fresh reset.

    Args:
        model: Original physical model after execution.
        scenario: Audited initial conditions including the sampled ready pose.
        controls: Actuator commands in simulator order, shape [T, 58].
        cap_xyz: Initial depth estimate used to establish the sensor origin, metres.
        feedback: Live decisions already checked for order and legal windows.

    Raises:
        ValueError: The physical replay contradicts a sensor reading or probe time.
    """
    data = mujoco.MjData(model)
    reset_bottle_s2(model, data, scenario)
    pinch = policy._PadLoads(model)
    pads = Pads(model, cap_xyz)
    for step in range(feedback["events"][-1]["stop_ms"]):
        data.ctrl[:] = controls[step]
        mujoco.mj_step(model, data)
        if step < DECISION_MS:
            pinch(step, data)
        elif step % 10 == 0:
            pads(step, data)
    observed = longest_run_ms(np.all(pinch.loads >= MIN_LOAD_N, axis=1))
    regrasp = observed < MIN_CONTACT_MS
    turn_ms = 5180 if regrasp else (4730 if feedback["opening"] > 0 else 4570)
    if (not 0 <= observed <= WINDOW_MS or observed != feedback["contact_ms"]
            or regrasp != feedback["regrasp"] or turn_ms != feedback["turn_ms"]
            or not np.allclose(pinch.loads.mean(axis=0), feedback["mean_load_n"], atol=1e-8, rtol=0)):
        raise ValueError("Initial pinch differs from sensor replay")
    for event in feedback["events"]:
        observed_signals = pads.window(event["first_ms"], event["stop_ms"])
        for key, value in observed_signals.items():
            if not np.isclose(value, event["signals"][key], atol=1e-8, rtol=0):
                raise ValueError(f"Replayed {key} disagrees at {event['stop_ms']} ms")


def check(path: Path, feedback: dict, program: policy.Program, rules: Feedback) -> dict:
    """Compare ordered decisions with replay using half-open millisecond windows.

    Args:
        path: Independent S2 audit.npz, including the terminal state.
        feedback: Online events and optional turn clock and extra-turn flag.
        program: Geometry-selected plan providing sweep radians and stroke count.
        rules: Frozen feedback rules to apply to the recorded causal signals.

    Returns:
        Events by stage. Undertransfer is a rotation proxy. Its alarm delay is
        measured from the start of the observed sweep. Probe delay starts when
        the current positive clearance run reaches 200 ms. Both delays cover
        true positives only. Held means thumb and index both load the cap at
        the last observed frame, independently of clearance.

    Raises:
        ValueError: Invalid evidence, decision, chronology or recovery budget.
    """
    yaw, positive, held = _evidence(path)
    _validate(feedback, rules, program.plan.strokes, len(yaw) - 1)
    result = {"twist": [], "probe": [], "carry": []}
    for event in feedback["events"]:
        stage, action = event["stage"], event["action"]
        first, stop = event["first_ms"], event["stop_ms"]
        record = dict(stroke=event["stroke"], action=action, first_ms=first, stop_ms=stop)
        if stage == "twist":
            gain = float(yaw[stop - 1]) - float(yaw[first])
            alarm = action != "continue"
            low = gain < 0.65 * program.plan.pinch_sweep
            record.update(gain_rad=gain, alarm=alarm, undertransfer=low,
                          delay_ms=stop - first if low and alarm else None)
        else:
            record.update(held=bool(held[stop - 1]), held_fraction=float(held[first:stop].mean()))
            if stage == "probe":
                blocked = np.flatnonzero(~positive[:stop])
                onset = int(blocked[-1]) + 1 if blocked.size else 0
                clear_ms = stop - onset
                clear = clear_ms >= _CLEAR_MS
                confirmed = action == "carry"
                record.update(confirmed=confirmed, clear=clear, clear_ms=clear_ms,
                              delay_ms=clear_ms - _CLEAR_MS if clear and confirmed else None)
        result[stage].append(record)
    return result


def _counts(events: list[dict], prediction: str, label: str) -> dict:
    triggered = sum(event[prediction] for event in events)
    positive = sum(event[label] for event in events)
    tp = sum(event[prediction] and event[label] for event in events)
    delays = [event["delay_ms"] for event in events if event.get("delay_ms") is not None]
    return dict(events=len(events), triggered=triggered,
                trigger_rate=triggered / len(events) if events else None,
                tp=tp, fp=triggered - tp, fn=positive - tp, tn=len(events) - triggered - positive + tp,
                delay_count=len(delays), mean_delay_ms=sum(delays) / len(delays) if delays else None,
                max_delay_ms=max(delays, default=None))


def metrics(rows: list[dict]) -> dict:
    """Pool event confusion counts and observed post-retry outcomes.

    Args:
        rows: Trial rows from a batch. Rows without supervision are skipped.

    Returns:
        Twist alarms vs. low transfer, probe confirmations vs. clearance, and
        trial-level retry counts. Strict successes after a retry are associations
        without a counterfactual. Undefined rates and delays are None.
    """
    supervised = [row for row in rows if row.get("supervision") is not None]
    twists = [event for row in supervised for event in row["supervision"]["twist"]]
    probes = [event for row in supervised for event in row["supervision"]["probe"]]
    retries = [row for row in supervised if len(row["supervision"]["probe"]) == 2]
    return dict(trials=len(supervised), twist=_counts(twists, "alarm", "undertransfer"),
                probe=_counts(probes, "confirmed", "clear"), retries=len(retries),
                retry_confirmed=sum(row["supervision"]["probe"][-1]["confirmed"] for row in retries),
                retry_strict=sum(bool(row.get("robot_demo_validated")) for row in retries))
