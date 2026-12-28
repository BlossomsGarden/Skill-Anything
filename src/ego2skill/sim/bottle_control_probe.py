"""Compare buffered policy-rate command reconstruction against the original S2 rollout."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, interp1d

from ego2skill.tools.io import file_hash, write

from .bottle_contact_ik import drive_contacts
from .bottle_s2 import build_bottle_s2
from .bottle_s2_audit import audit_episode
from .bottle_sampling import RECORD_HZ, sample_steps, verified_scenario


def evaluate(episode: Path, robot: Path, scene: Path, output: Path, mode: str,
             rate_hz: int = RECORD_HZ) -> dict:
    """Independently re-simulate one candidate from buffered samples.

    Args:
        episode: Audited candidate from a source-linked collection.
        robot: Fixed S2 robot XML from the original rollout.
        scene: Original bottle scene XML.
        output: Fresh directory for the replay audit and input metadata.
        mode: Hold or interpolate actual controls (hold, linear, pchip,
            cubic), or pass sampled kinematic references to the original
            1 kHz feedback controller (reference). Interpolators use future
            samples and end at the last complete interval.
        rate_hz: Sampling rate, default 30 Hz. Use 20 only for comparison.

    Returns:
        Physical audit of this new rollout, not a policy or deployment test.
    """
    scenario, entry = verified_scenario(episode, robot, scene)
    model, data = build_bottle_s2(robot, scene_xml=scene, scenario=scenario)
    with np.load(episode / "trajectory.npz", allow_pickle=False) as trajectory:
        controls = trajectory["ctrl"]
        knots = trajectory["knot_s"]
        goals = trajectory["robot_targets_rad"]
    ticks = sample_steps(len(controls), rate_hz)
    if mode == "reference":
        targets = PchipInterpolator(knots, goals)(ticks / 1000)
        commands, states = drive_contacts(model, data, ticks / 1000, targets)
    else:
        if mode == "hold":
            commands = np.repeat(controls[ticks[:-1]], np.diff(ticks), axis=0)
        else:
            methods = {"linear": interp1d, "pchip": PchipInterpolator, "cubic": CubicSpline}
            if mode not in methods:
                raise ValueError(f"Unsupported replay mode: {mode}")
            samples = np.minimum(ticks, len(controls) - 1)
            interpolator = methods[mode](ticks, controls[samples], axis=0)
            commands = np.clip(interpolator(np.arange(ticks[-1])), *model.actuator_ctrlrange.T)
        states = np.empty((len(commands) + 1, model.nq))
        states[0] = data.qpos
        for index, command in enumerate(commands):
            data.ctrl[:] = command
            mujoco.mj_step(model, data)
            states[index + 1] = data.qpos
    output.mkdir(parents=True, exist_ok=False)
    report = audit_episode(model, scenario, commands, states, output)
    write(output / "probe.json", dict(mode=mode, candidate=entry["index"], rate_hz=rate_hz,
                                      trajectory_sha256=entry["trajectory_sha256"],
                                      audit_sha256=file_hash(output / "audit.json"),
                                      training_ready=False))
    return report


def main() -> None:
    """Run the specified rate conversion and exit nonzero on failed replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("episode", "robot-xml", "scene-xml", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--mode", choices=("hold", "linear", "pchip", "cubic", "reference"), required=True)
    parser.add_argument("--rate-hz", type=int, default=RECORD_HZ)
    args = parser.parse_args()
    result = evaluate(args.episode, args.robot_xml, args.scene_xml, args.output, args.mode, args.rate_hz)
    if not result["robot_demo_validated"]:
        raise SystemExit(", ".join(result["failure_reasons"]))


if __name__ == "__main__":
    main()
