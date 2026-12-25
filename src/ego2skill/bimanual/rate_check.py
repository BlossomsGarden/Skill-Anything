"""Measure open-loop drift from decoding 30 Hz teacher endpoints at 1 kHz."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from ego2skill.tools.io import read, write


def compare(trial: Path) -> dict:
    """Compare interpolated commands to the saved joint-driven reference.

    Args:
        trial: Placed robot trial with a 30 Hz aligned training render.

    Returns:
        Control error, final articulated goal checks and right-rail support
        diagnostics. No teacher state resets are used after initialization.
        This is an open-loop reconstruction test, not a learned-policy rollout.
    """
    model = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
    data = mujoco.MjData(model)
    with np.load(trial / "train_view/images.npz") as images:
        endpoints = images["indices"][1:] - 1
    with np.load(trial / "trajectory.npz") as archive:
        controls = archive["ctrl"]
        mujoco.mj_setState(model, data, archive["state"][0], int(archive["state_spec"]))
    if endpoints[-1] != len(controls) - 1 or np.any(np.diff(endpoints) <= 0) or endpoints[0] < 0:
        raise ValueError("Expected endpoints spanning the entire reference")
    clock = np.arange(len(controls))
    knots = np.r_[-1, endpoints]
    values = np.vstack((data.ctrl, controls[endpoints]))
    reconstructed = np.column_stack([np.interp(clock, knots, column) for column in values.T])
    if not np.array_equal(reconstructed[endpoints], controls[endpoints]):
        raise ValueError("Decoding changed the saved endpoints")
    rail = model.body("rightRail").id
    hand = {body for body in range(model.nbody) if model.body(body).name.startswith("right__")}
    wrench = np.empty(6)
    unsupported = []
    mujoco.mj_forward(model, data)
    for step, command in enumerate(reconstructed, start=1):
        data.ctrl[:] = command
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        if data.warning.number.any() or data.xfrc_applied.any() or data.qfrc_applied.any():
            raise RuntimeError(f"Invalid simulation at step {step}")
        load = 0.
        for index, contact in enumerate(data.contact):
            first, second = model.geom_bodyid[contact.geom]
            if (first == rail and second in hand) or (second == rail and first in hand):
                mujoco.mj_contactForce(model, data, index, wrench)
                load += max(0., wrench[0])
        if load <= 0.01:
            unsupported.append(step)
    final = {}
    for goal in read(trial / "program.json")["goals"]:
        joint = goal["joint"]
        value = float(data.joint(joint).qpos[0])
        final[joint] = dict(value=value, passed=abs(value - goal["value"]) <= goal["tolerance"])
    return dict(source="teacher_endpoints_linear_interpolation", steps=len(controls),
                max_control_error_rad=float(np.abs(controls - reconstructed).max()),
                unsupported_steps=len(unsupported), first_unsupported_step=next(iter(unsupported), None),
                terminal_goals=final)


def main() -> None:
    """Write a separate open-loop diagnostic without editing the original trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = compare(args.trial)
    write(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
