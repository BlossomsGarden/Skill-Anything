"""Assess saved S2 open-loop chunks against joint and command-slew limits.

This offline stage reads the evaluation artifacts, compiled S2 layout and
source URDF. It does not load a policy, advance a simulator or issue commands.
"""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from ego2skill.bimanual.safety_postprocess import filter_commands
from ego2skill.tools.io import file_hash, read
from .s2_actions import JOINT_NAMES


def _limits(layout_path: Path, urdf_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read position bounds from the compiled layout and speeds from the URDF."""
    layout = read(layout_path)
    if layout.get("schema") != "s2_sharpa_joint58_v1" or layout.get("active") != list(JOINT_NAMES):
        raise ValueError(f"S2 layout joint order differs from saved chunks: {layout_path}")
    bounds = np.asarray(layout.get("bounds_rad"), dtype=np.float64)
    if (bounds.shape != (58, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError(f"Invalid compiled S2 joint bounds: {layout_path}")
    root = ET.parse(urdf_path).getroot()
    speeds = []
    for name in JOINT_NAMES:
        joints = root.findall(f"joint[@name='{name}']")
        if len(joints) != 1 or joints[0].get("type") != "revolute":
            raise ValueError(f"Expected exactly one revolute URDF joint: {name}")
        limits = joints[0].findall("limit")
        if len(limits) != 1:
            raise ValueError(f"Expected one URDF limit for {name}")
        if "velocity" not in limits[0].attrib:
            raise ValueError(f"Missing URDF velocity limit for {name}")
        speeds.append(float(limits[0].attrib["velocity"]))
    velocity = np.asarray(speeds, dtype=np.float64)
    if not np.isfinite(velocity).all() or np.any(velocity <= 0):
        raise ValueError(f"Invalid URDF joint velocity limits: {urdf_path}")
    return bounds[:, 0], bounds[:, 1], velocity


def _mae(predicted: np.ndarray, teacher: np.ndarray) -> dict:
    """Return pooled absolute target errors in radians for all, arm and hand axes."""
    error = np.abs(predicted.astype(np.float64) - teacher.astype(np.float64))
    return {name: float(values.mean()) for name, values in (
        ("all", error), ("arms", error[..., :14]), ("hands", error[..., 14:]))}


def _safety(commands: np.ndarray, anchor: np.ndarray, lower: np.ndarray,
            upper: np.ndarray, velocity: np.ndarray) -> dict:
    """Check command positions and consecutive 20 Hz command differences."""
    excess = np.maximum(lower - commands, commands - upper)
    steps = np.diff(np.vstack((anchor, commands)), axis=0)
    ratio = np.abs(steps) / (velocity * 0.05)
    return dict(position_violation_count=int(np.count_nonzero(excess > 0)),
                slew_violation_count=int(np.count_nonzero(ratio > 1)),
                largest_position_excess_rad=float(max(0., excess.max())),
                largest_slew_ratio=float(ratio.max()))


def _aggregate(rows: list[dict]) -> dict:
    """Pool independent position and slew diagnostics for valid anchors."""
    return dict(windows=len(rows),
                position_violation_count=sum(row["position_violation_count"] for row in rows),
                slew_violation_count=sum(row["slew_violation_count"] for row in rows),
                largest_position_excess_rad=max((row["largest_position_excess_rad"] for row in rows),
                                                default=0.),
                largest_slew_ratio=max((row["largest_slew_ratio"] for row in rows), default=0.))


def assess(evaluation: Path, layout: Path, urdf: Path, output: Path) -> dict:
    """Compare raw and guarded S2 predictions with saved teacher targets.

    Args:
        evaluation: Directory containing ``report.json`` and ``chunks.npz``
            from held-out S2 inference.
        layout: ``layout.json`` from the compiled S2 robot, in policy order.
        urdf: Matching source ``S2_Tianji_Sharpa_fixedbase.urdf`` with velocity
            ratings for all 58 active joints.
        output: New JSON report path; evaluation artifacts are read only.

    Returns:
        Raw and filtered MAE, independent limit checks, and separately listed
        invalid anchors. Filtered comparisons include only valid anchors.

    Raises:
        ValueError: Incompatible, modified or malformed input artifacts.
        FileExistsError: The requested report already exists.
    """
    evaluation = evaluation.resolve(strict=True)
    layout = layout.resolve(strict=True)
    urdf = urdf.resolve(strict=True)
    output = output.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Assessment report already exists: {output}")
    if not output.parent.is_dir():
        raise ValueError(f"Assessment output parent does not exist: {output.parent}")
    source_report = read(evaluation / "report.json")
    chunks_path = evaluation / "chunks.npz"
    if (source_report.get("kind") != "s2_heldout_open_loop_v1"
            or source_report.get("joint_names") != list(JOINT_NAMES)
            or source_report.get("chunks_sha256") != file_hash(chunks_path)):
        raise ValueError("Saved S2 evaluation contract or chunk hash differs")
    windows = source_report.get("windows")
    if not isinstance(windows, list) or not windows:
        raise ValueError("Expected nonempty saved S2 window coordinates")
    with np.load(chunks_path, allow_pickle=False) as chunks:
        if set(chunks.files) != {"predicted_targets_rad", "teacher_targets_rad",
                                 "anchors_rad", "starts"}:
            raise ValueError("Unexpected S2 chunk fields")
        predicted = chunks["predicted_targets_rad"]
        teacher = chunks["teacher_targets_rad"]
        anchors = chunks["anchors_rad"]
        starts = chunks["starts"]
    count = len(windows)
    if (predicted.shape != (count, 32, 58) or teacher.shape != predicted.shape
            or anchors.shape != (count, 58) or starts.shape != (count,)
            or starts.dtype.kind not in "iu" or not np.isfinite(predicted).all()
            or not np.isfinite(teacher).all()):
        raise ValueError("Invalid S2 chunk dimensions or nonfinite targets")
    for index, row in enumerate(windows):
        if (not isinstance(row, dict) or not isinstance(row.get("source"), str)
                or type(row.get("start")) is not int or row["start"] < 0
                or row["start"] != int(starts[index])):
            raise ValueError(f"Invalid saved S2 window coordinate at {index}")
    lower, upper, velocity = _limits(layout, urdf)
    bad_anchors = []
    valid_indices = []
    filtered = []
    details = []
    raw_checks = []
    filtered_checks = []
    teacher_checks = []
    for index, anchor in enumerate(anchors):
        nonfinite = np.flatnonzero(~np.isfinite(anchor))
        outside = np.flatnonzero(np.isfinite(anchor) & ((anchor < lower) | (anchor > upper)))
        if len(nonfinite) or len(outside):
            bad_anchors.append(dict(index=index, source=windows[index]["source"],
                                    start=windows[index]["start"],
                                    nonfinite_joints=[JOINT_NAMES[joint] for joint in nonfinite],
                                    out_of_bounds_joints=[JOINT_NAMES[joint] for joint in outside]))
            continue
        guarded, changes = filter_commands(predicted[index], anchor, lower, upper, velocity, 0.05)
        policy_safety = _safety(predicted[index], anchor, lower, upper, velocity)
        guarded_safety = _safety(guarded, anchor, lower, upper, velocity)
        teacher_safety = _safety(teacher[index], anchor, lower, upper, velocity)
        valid_indices.append(index)
        filtered.append(guarded)
        raw_checks.append(policy_safety)
        filtered_checks.append(guarded_safety)
        teacher_checks.append(teacher_safety)
        details.append(dict(index=index, source=windows[index]["source"],
                            start=windows[index]["start"],
                            raw_mae_rad=_mae(predicted[index], teacher[index]),
                            filtered_mae_rad=_mae(guarded, teacher[index]),
                            policy_safety=policy_safety, filtered_safety=guarded_safety,
                            teacher_safety=teacher_safety,
                            position_clips=changes.position_clips, slew_clips=changes.slew_clips))
    raw_valid = _mae(predicted[valid_indices], teacher[valid_indices]) if valid_indices else None
    filtered_valid = _mae(np.stack(filtered), teacher[valid_indices]) if valid_indices else None
    report = dict(kind="s2_offline_assessment_v1", evaluation=str(evaluation),
                  chunks_sha256=source_report["chunks_sha256"],
                  source_report_sha256=file_hash(evaluation / "report.json"),
                  layout_sha256=file_hash(layout), urdf_sha256=file_hash(urdf),
                  windows=count, valid_anchor_windows=len(valid_indices),
                  bad_anchors=bad_anchors, raw_all_windows_mae_rad=_mae(predicted, teacher),
                  raw_valid_mae_rad=raw_valid, filtered_valid_mae_rad=filtered_valid,
                  filtered_minus_raw_mae_rad={name: filtered_valid[name] - raw_valid[name]
                                              for name in raw_valid} if valid_indices else None,
                  position_clips=sum(row["position_clips"] for row in details),
                  slew_clips=sum(row["slew_clips"] for row in details),
                  policy_safety=_aggregate(raw_checks),
                  filtered_safety=_aggregate(filtered_checks),
                  teacher_safety=_aggregate(teacher_checks),
                  window_details=details, closed_loop_verified=False)
    if (file_hash(chunks_path) != report["chunks_sha256"]
            or file_hash(evaluation / "report.json") != report["source_report_sha256"]
            or file_hash(layout) != report["layout_sha256"]
            or file_hash(urdf) != report["urdf_sha256"]):
        raise ValueError("Assessment inputs changed while being read")
    with output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return report


def main() -> None:
    """Run offline S2 position and command-slew assessment from saved chunks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = assess(args.evaluation, args.layout, args.urdf, args.output)
    print(json.dumps(dict(output=str(args.output.resolve()), windows=report["windows"],
                          bad_anchors=len(report["bad_anchors"]),
                          raw_mae_rad=report["raw_valid_mae_rad"],
                          filtered_mae_rad=report["filtered_valid_mae_rad"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
