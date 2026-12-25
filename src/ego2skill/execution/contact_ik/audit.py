"""Read-only physical and process audit of a completed stand_live_05 execution."""

import json
from pathlib import Path
from zipfile import BadZipFile

import mujoco
import numpy as np

from ego2skill.tools.hand import measure


def _read_json(path):
    value = json.loads(path.read_text())
    json.dumps(value, allow_nan=False)
    return value


def _frozen_phases(program, draft):
    for key in ("interval", "objects", "goals", "constraints", "intent_criteria"):
        if program[key] != draft[key]:
            raise ValueError(f"Changed frozen {key}")
    if program.get("allow_discontinuous_jumps"):
        raise ValueError("Disabled continuity checks")
    if program.get("execution_speed", 1.0) != draft.get("execution_speed", 1.0):
        raise ValueError("Changed execution speed")
    if set(program["hands"]) != set(draft["hands"]) or set(draft["hands"]) != {"left", "right"}:
        raise ValueError("Expected both frozen hands")

    start, end = draft["interval"]
    if start >= end or not draft["constraints"] or not draft["goals"]:
        raise ValueError("Incomplete frozen interval, constraints or goals")
    phases = {}
    for side, original in draft["hands"].items():
        hand = program["hands"][side]
        for key in ("joint_names", "phases"):
            if hand[key] != original[key]:
                raise ValueError(f"Changed frozen {side} {key}")
        times = np.asarray(hand["time"], dtype=float)
        if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all():
            raise ValueError(f"Invalid {side} command times")
        if times[0] != start or times[-1] != end or np.any(np.diff(times) <= 0):
            raise ValueError(f"Wrong {side} command interval")
        for field, width in (("poses", 7), ("joints", len(hand["joint_names"]))):
            commands = np.asarray(hand[field], dtype=float)
            if commands.shape != (len(times), width) or not np.isfinite(commands).all():
                raise ValueError(f"Invalid {side} {field}")
        for phase in original["phases"]:
            identity = phase["grasp_id"]
            if identity in phases or not start <= phase["grasp"] < phase["release"] <= end:
                raise ValueError(f"Invalid frozen phase {identity}")
            if phase["contact_mode"] == "hold":
                if phase["initially_held"] is not True or [phase["grasp"], phase["release"]] != [start, end]:
                    raise ValueError("Right rail support must span the entire episode")
            elif not phase["goals"]:
                raise ValueError(f"Missing frozen goals for {identity}")
            phases[identity] = (side, phase)

    roles = {(side, phase["object"], phase["contact_mode"]) for side, phase in phases.values()}
    if len(phases) != 4 or roles != {
        ("right", "rightRail", "hold"), ("right", "leftRail", "contact"),
        ("left", "leftArm", "contact"), ("left", "rightArm", "contact"),
    }:
        raise ValueError("Incomplete stand_live_05 contact plan")
    return phases


def _check_result(result, draft, report):
    failures = report["failures"]
    for key in ("steps", "requested_steps", "simulation_complete", "prefix_only",
                "interval_simulated", "warnings", "physics_valid", "max_penetration_m", "replay"):
        report[key] = result.get(key)
    if result.get("prefix_only") is not False:
        failures.append("Prefix or missing prefix_only flag")
    if result.get("simulation_complete") is not True or result.get("steps") != result.get("requested_steps"):
        failures.append("Incomplete simulation")
    if result.get("physics_valid") is not True or result.get("warnings") != 0:
        failures.append("Invalid physics or simulation warnings")
    for key in ("interval_simulated", "source_interval"):
        if result.get(key) != draft["interval"]:
            failures.append(f"Wrong or missing {key}")
    for key in ("execution", "process", "result"):
        if result.get("acceptance", {}).get(key) != "pass":
            failures.append(f"Official acceptance failed: {key}")
    replay = result.get("replay", {})
    if (replay.get("passed") is not True or replay.get("skipped")
            or not 0 <= replay.get("maximum_error", -1) <= replay.get("tolerance", -1) <= 1e-8):
        failures.append("Missing or failed exact replay")


def _check_goals(model, positions, clock, goals, checks, when, label, report):
    if len(checks) != len(goals):
        report["failures"].append(f"{label}: wrong goal count")
    index = int(np.searchsorted(clock, when))
    for goal, check in zip(goals, checks):
        joint = goal["joint"]
        actual = float(positions[index, model.joint(joint).qposadr[0]])
        passed = (check["goal"] == goal and check["passed"] is True and check["actual"] == actual
                  and abs(actual - goal["value"]) <= goal["tolerance"])
        report["goals"].append(dict(phase=label, time=float(when), goal=goal, actual=actual, passed=passed))
        if not passed:
            report["failures"].append(f"{label}: failed or inconsistent goal {joint}")


def _trajectory(output, model, draft, result, report):
    failures = report["failures"]
    start, end = draft["interval"]
    speed = draft.get("execution_speed", 1.0)
    if result["execution_speed"] != speed or result["speed"] != speed or speed <= 0:
        raise ValueError("Execution speed differs from frozen draft")
    steps = int(np.ceil((end - start) / speed / model.opt.timestep))
    if result["steps"] != steps or result["requested_steps"] != steps:
        raise ValueError("Step count differs from full frozen interval")
    count = steps + 1
    with np.load(output / "trajectory.npz", allow_pickle=False) as archive:
        hands = archive["hands"].tolist()
        objects = archive["objects"].tolist()
        if sorted(hands) != sorted(draft["hands"]) or sorted(objects) != sorted(draft["objects"]):
            raise ValueError("Trajectory hand or object labels differ from frozen draft")
        if "bench_contact" not in archive:
            failures.append("Missing bench_contact evidence")
        else:
            bench = archive["bench_contact"]
            if bench.dtype != np.bool_ or bench.shape != (count,):
                raise ValueError("Invalid bench_contact mask")
            report["bench_contact_frames"] = np.flatnonzero(bench).tolist()
            if bench.any():
                failures.append("Stand contacted the bench")
        shapes = {
            "time": (count,), "program_time": (count,), "source_time": (count,),
            "penetration": (count,), "qpos": (count, model.nq),
            "hand_poses": (count, len(hands), 7), "object_poses": (count, len(objects), 7),
            "direct_contact_force": (count, len(hands), len(objects)),
        }
        data = {key: archive[key] for key in shapes}
    for key, shape in shapes.items():
        if data[key].shape != shape or data[key].dtype.kind not in "fiu" or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid trajectory array {key}")
    elapsed = np.arange(count) * model.opt.timestep
    clock = np.minimum(end, start + elapsed * speed)
    if (not np.array_equal(data["time"], elapsed) or not np.array_equal(data["program_time"], clock)
            or not np.array_equal(data["source_time"], np.interp(clock, draft["interval"], draft["interval"]))):
        raise ValueError("Trajectory clock differs from full frozen interval")
    peak = float(data["penetration"].max())
    report["trajectory_max_penetration_m"] = peak
    if peak != result["max_penetration_m"] or peak > 0.005 or data["penetration"].min() < 0:
        failures.append("Excessive or inconsistent penetration")

    data["contact_force"] = data["direct_contact_force"]
    if np.any(data["contact_force"] < 0):
        raise ValueError("Negative direct normal force")
    data["hands"] = hands
    data["objects"] = objects
    return data


def _check_phases(model, data, draft, phases, result, report):
    failures = report["failures"]
    clock = data["program_time"]
    if set(result["interactions"]) != set(phases):
        failures.append("Interaction IDs differ from frozen phases")
    checks = result["goal_checks"]
    offset = len(draft["goals"])
    _check_goals(model, data["qpos"], clock, draft["goals"], checks[:offset], clock[-1], "final", report)
    for identity, (side, phase) in phases.items():
        hand = data["hands"].index(side)
        body = data["objects"].index(phase["object"])
        metrics = measure(data, hand, body, phase)
        report["interactions"][identity] = metrics
        official = result["interactions"][identity]
        if (official["passed"] is not True or official["contact_valid"] is not True
                or official["contact_mode"] != phase["contact_mode"]):
            failures.append(f"{identity}: official interaction failed")
        if not metrics["contact_valid"] or metrics["direct_contact_fraction"] != official["direct_contact_fraction"]:
            failures.append(f"{identity}: failed or inconsistent direct contact")
        if phase["contact_mode"] == "hold":
            missing = np.flatnonzero(data["direct_contact_force"][:, hand, body] <= 0.01)
            metrics["unsupported_samples"] = len(missing)
            metrics["first_unsupported_s"] = float(clock[missing[0]]) if len(missing) else None
            if len(missing):
                failures.append(f"{identity}: interrupted direct rightRail support")
        goals = phase.get("goals", [])
        if checks[offset:offset + len(goals)] != official["goal_checks"]:
            failures.append(f"{identity}: inconsistent phase goal reports")
        _check_goals(model, data["qpos"], clock, goals, official["goal_checks"],
                     phase["release"], identity, report)
        offset += len(goals)
    if len(checks) != offset:
        failures.append("Wrong total goal count")


def _check_cooperation(data, rules, phases, result, report):
    failures = report["failures"]
    if [entry["rule"] for entry in result["cooperation"]] != rules:
        failures.append("Cooperation rules differ from frozen draft")
    for rule, entry in zip(rules, result["cooperation"]):
        metrics = {}
        if rule["type"] == "covers":
            side, support = phases[rule["support"]]
            action = phases[rule["action"]][1]
            span = dict(support, grasp=action["grasp"], release=action["release"])
            metrics = measure(data, data["hands"].index(side), data["objects"].index(support["object"]), span)
            valid = (support["grasp"] <= action["grasp"] and action["release"] <= support["release"]
                     and metrics["contact_valid"] and entry["measured"]["contact_valid"] is True
                     and metrics["direct_contact_fraction"] == entry["measured"]["direct_contact_fraction"])
        elif rule["type"] == "before":
            valid = phases[rule["first"]][1]["release"] <= phases[rule["second"]][1]["grasp"]
        else:
            raise ValueError(f"Unknown cooperation rule {rule}")
        passed = valid and entry["passed"] is True
        report["cooperation"].append(dict(rule=rule, passed=passed, measured=metrics))
        if not passed:
            failures.append(f"Failed cooperation: {rule}")


def audit(output: Path, draft: dict) -> dict:
    """Check stand_live_05 execution evidence without writing or judging visual intent.

    Args:
        output: Official rollout directory after video export and acceptance.finish.
        draft: Frozen mapping program with phase times, bindings and joint goals.

    Returns:
        JSON-compatible verdict, failure reasons and measured physical diagnostics.
        Contact metrics use direct normal forces in newtons. The initially held
        right rail must have direct support at every sample including the endpoint.
        Missing or malformed evidence fails the audit.
    """
    report = dict(passed=False, failures=[], goals=[], interactions={}, cooperation=[])
    try:
        result = _read_json(output / "result.json")
        _check_result(result, draft, report)
        if result.get("prefix_only") is not False:
            return report
        program = _read_json(output / "program.json")
        json.dumps(draft, allow_nan=False)
        phases = _frozen_phases(program, draft)
        if _read_json(output / "replay.json") != result["replay"]:
            report["failures"].append("Replay evidence differs from result.json")
        model = mujoco.MjModel.from_binary_path(str(output / "scene.mjb"))
        data = _trajectory(output, model, draft, result, report)
        _check_phases(model, data, draft, phases, result, report)
        _check_cooperation(data, draft["constraints"], phases, result, report)
        report["passed"] = not report["failures"]
    except (OSError, EOFError, BadZipFile, ValueError, TypeError, LookupError, AttributeError,
            ArithmeticError, RuntimeError, mujoco.FatalError) as error:
        report["failures"].append(f"Invalid audit evidence: {type(error).__name__}: {error}")
    try:
        json.dumps(report, allow_nan=False)
    except (TypeError, ValueError) as error:
        return dict(passed=False, failures=[*report["failures"], f"Invalid audit metrics: {error}"])
    return report
