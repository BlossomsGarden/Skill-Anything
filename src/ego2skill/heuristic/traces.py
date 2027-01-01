"""Condense development replay evidence into observed, JSON-safe trial signals."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import policy


_FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _strokes(path: Path, start_ms: int, count: int, period_ms: int) -> list[list[float]]:
    """Measure forward-sweep yaw and two-finger cap contact from audit frames."""
    with np.load(path, allow_pickle=False) as audit:
        yaw = audit["relative_cap_yaw_rad"]
        loads = audit["contact_normal_force_n"]
        names = audit["contact_names"].tolist()
    columns = [names.index(f"right_{finger}_cap") for finger in _FINGERS]
    if (yaw.ndim != 1 or loads.shape != (len(yaw), len(names))
            or not np.isfinite(yaw).all() or not np.isfinite(loads).all()):
        raise ValueError(f"Invalid replay signals in {path}")
    contact = np.count_nonzero(loads[:, columns] > 0.01, axis=1) >= 2
    strokes = []
    for stroke in range(count):
        first = start_ms + stroke * period_ms
        last = first + round(0.62 * period_ms)
        if first < 0 or last >= len(yaw) or last <= first:
            raise ValueError(f"Incomplete forward stroke in {path}")
        strokes.append([round(float(yaw[last] - yaw[first]), 3),
                        round(float(contact[first:last].mean()), 2)])
    return strokes


def summarize(folder: Path, rows: list[dict], program: policy.Program) -> list[dict]:
    """Summarize one program's development trials without exposing reset factors.

    Args:
        folder: This batch's Experiment.output directory.
        rows: Trial dictionaries for the given program, including failed trials.
        program: Controller whose plan supplies defaults for older trial rows.

    Returns:
        One compact JSON-safe dictionary per trial in input order. Each stroke
        is [relative yaw change in radians, fraction of forward frames with at
        least two fingers loading the cap]. Measurements and clearance are in
        metres. Missing replay evidence on a failed trial retains its reasons.

    Raises:
        FileNotFoundError: A successful trial lacks replay evidence.
        ValueError: Replay evidence has incomplete or inconsistent stroke data.
    """
    summaries = []
    for row in rows:
        index = row["index"]
        if type(index) is not int or index < 0:
            raise ValueError("Trial index must be a nonnegative integer")
        summary = {"index": index, "rule": row.get("rule")}
        measurement = row.get("measurement")
        if measurement is not None:
            cap = np.asarray(measurement["cap_m"], dtype=float)
            table_z = float(measurement["table_z_m"])
            radius = float(measurement["radius_m"])
            if (cap.shape != (3,) or not np.isfinite(cap).all()
                    or not np.isfinite(table_z) or not np.isfinite(radius)):
                raise ValueError(f"Invalid cap measurement for trial {index}")
            summary["cap_m"] = [round(float(value), 4) for value in cap]
            summary["height_m"] = round(float(cap[2] - table_z), 4)
            summary["radius_m"] = round(radius, 4)
        feedback = row.get("feedback", {})
        for source, target in (("contact_ms", "probe_contact_ms"),
                               ("grip_fraction", "grip_fraction"),
                               ("regrasp", "regrasp"), ("extra_turn", "extra_turn")):
            if source in feedback:
                value = feedback[source]
                if source == "grip_fraction":
                    value = float(value)
                    if not np.isfinite(value):
                        raise ValueError(f"Invalid grip fraction for trial {index}")
                    value = round(value, 2)
                summary[target] = value
        failed = [name for name, passed in row.get("stages", {}).items() if not passed]
        if failed:
            summary["failed_stages"] = failed
        summary["success"] = bool(row.get("task_success", False))
        summary["strict"] = bool(row.get("robot_demo_validated"))
        path = folder / program.name / f"{index:04d}" / "audit.npz"
        if path.is_file():
            plan = row.get("applied_plan", asdict(program.plan))
            strokes = int(plan["strokes"]) + int(bool(feedback.get("extra_turn", False)))
            period_ms = round(float(plan["stroke_s"]) * 1000)
            summary["strokes"] = _strokes(path, int(feedback["turn_ms"]), strokes, period_ms)
            with np.load(path, allow_pickle=False) as audit:
                clearance = audit["clearance_m"]
            if clearance.ndim != 1 or not clearance.size or not np.isfinite(clearance).all():
                raise ValueError(f"Invalid clearance in {path}")
            summary["max_clearance_m"] = round(float(np.max(clearance)), 4)
            reasons = row.get("failure_reasons", [])
            if reasons:
                summary["failures"] = reasons[:2]
        elif row.get("task_success", False):
            raise FileNotFoundError(path)
        else:
            reasons = row.get("failure_reasons", [])
            summary["failures"] = reasons or ["missing_audit"]
            summary["missing_trace"] = True
        summaries.append(summary)
    return summaries
