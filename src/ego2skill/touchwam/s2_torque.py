"""Verify bounded actuator saturation against an S2 trial's 1 kHz rollout."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as element_tree

import mujoco
import numpy as np

from ego2skill.tools.io import read
from .s2 import _layout


MAX_SATURATED_FRACTION = 0.005
MAX_CONSECUTIVE_STEPS = 5
TORQUE_TOLERANCE_NM = 1e-8


def bounded_saturation(trial: Path, report: dict,
                       urdf: Path | None = None) -> dict[str, float | int | bool]:
    """Check actual capped torques and classify an S2 held-control rollout.

    Args:
        trial: Physical episode containing a compiled scene and 1 kHz trace.
        report: Its published result, including per-actuator saturation counts.
        urdf: Pinned source robot URDF for independent effort-limit comparison.

    Returns:
        Saturated milliseconds (any joint), fraction of rollout, longest
        consecutive run in milliseconds, and whether both bounds pass.

    Raises:
        ValueError: Rollout, actuator caps, or reported counts are inconsistent.
    """
    model = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
    layout = read(trial / "layout.json")
    if layout != _layout(model):
        raise ValueError(f"S2 joint order or control layout differs from scene: {trial}")
    actuators = np.asarray(layout["control_indices"], dtype=int)
    if (actuators.shape != (58,) or len(set(actuators.tolist())) != 58
            or np.any(actuators < 0) or np.any(actuators >= model.nu)):
        raise ValueError(f"Invalid S2 actuator indices: {trial}")
    caps = model.actuator_forcerange[actuators, 1]
    joints = model.actuator_trnid[actuators, 0]
    if (not np.isfinite(caps).all() or np.any(caps <= 0)
            or not model.actuator_forcelimited[actuators].all()
            or not model.jnt_actfrclimited[joints].all()
            or not np.allclose(model.actuator_forcerange[actuators, 0], -caps)
            or not np.allclose(model.jnt_actfrcrange[joints],
                               model.actuator_forcerange[actuators])):
        raise ValueError(f"Invalid S2 torque caps: {trial}")
    if urdf is not None:
        source = element_tree.parse(urdf).getroot()
        efforts = []
        for name in layout["active"]:
            joint = source.find(f".//joint[@name='{name}']")
            limit = None if joint is None else joint.find("limit")
            if limit is None or "effort" not in limit.attrib:
                raise ValueError(f"Missing source effort limit for {name}: {urdf}")
            efforts.append(float(limit.attrib["effort"]))
        if (not np.isfinite(efforts).all() or np.any(np.asarray(efforts) <= 0)
                or not np.allclose(caps, efforts, rtol=0, atol=1e-6)):
            raise ValueError(f"S2 scene torque caps differ from source URDF: {trial}")
    with np.load(trial / "trajectory.npz", allow_pickle=False) as trace:
        torque = trace["drive_torque_nm"]
        steps = len(trace["ctrl"])
        clock = trace["time_s"]
    if (torque.shape != (steps, 58) or steps <= 0
            or steps != report.get("steps") or not np.isfinite(torque).all()
            or clock.shape != (steps + 1,)
            or not np.allclose(clock, np.arange(steps + 1) / 1000,
                               rtol=0, atol=1e-8)
            or np.any(np.abs(torque) > caps + TORQUE_TOLERANCE_NM)):
        raise ValueError(f"Invalid or uncapped S2 actuator torque: {trial}")
    saturated = np.abs(torque) >= caps - 1e-9
    published = report.get("saturation_steps")
    if (not isinstance(published, list) or len(published) != 58
            or published != saturated.sum(axis=0).tolist()):
        raise ValueError(f"Published saturation counts differ from 1 kHz trace: {trial}")
    any_joint = saturated.any(axis=1)
    transitions = np.diff(np.r_[False, any_joint, False].astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    consecutive = int((ends - starts).max()) if len(starts) else 0
    duration = int(any_joint.sum())
    fraction = duration / steps
    return dict(saturated_ms=duration, fraction=fraction,
                max_consecutive_ms=consecutive,
                passed=fraction <= MAX_SATURATED_FRACTION
                and consecutive <= MAX_CONSECUTIVE_STEPS)
