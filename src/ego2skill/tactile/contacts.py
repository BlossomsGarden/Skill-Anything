"""Recover stand-on-hand loads from verified MuJoCo controls, without double counting."""

from collections.abc import Iterator

import mujoco
import numpy as np


SIDES = ("left", "right")
REGIONS = ("thumb", "index", "middle", "ring", "pinky", "palm")
STAND = ("rightRail", "leftRail", "leftBrace", "rightBrace", "leftArm", "rightArm", "leftProp", "rightProp")


def _hand_regions(model: mujoco.MjModel) -> dict[int, tuple[int, int]]:
    mapping = {}
    for body in range(model.nbody):
        name = model.body(body).name
        for hand, side in enumerate(SIDES):
            prefix = f"{side}__{side}_"
            if name.startswith(prefix):
                label = name.removeprefix(prefix).split("_")[0]
                mapping[body] = hand, REGIONS.index("palm" if label == "hand" else label)
    if set(mapping.values()) != {(hand, region) for hand in range(2) for region in range(len(REGIONS))}:
        raise ValueError("Missing hand regions in Sharpa scene")
    return mapping


def _replay(model: mujoco.MjModel, data: mujoco.MjData, trajectory: np.lib.npyio.NpzFile) -> Iterator[int]:
    states = trajectory["state"]
    spec = int(trajectory["state_spec"])
    controls = {name: trajectory[name] for name in ("ctrl", "mocap_pos", "mocap_quat")}
    observed = np.empty_like(states[0])
    mujoco.mj_setState(model, data, states[0], spec)
    mujoco.mj_forward(model, data)
    yield 0
    for index in range(len(states) - 1):
        mujoco.mj_setState(model, data, states[index], spec)
        for name, values in controls.items():
            getattr(data, name)[:] = values[index]
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        mujoco.mj_getState(model, data, observed, spec)
        if not np.allclose(observed, states[index + 1], atol=1e-8, rtol=0):
            raise ValueError(f"Integration replay mismatch at step {index + 1}")
        yield index + 1


def extract_contacts(model: mujoco.MjModel, trajectory: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    """Replay controls and sum contact loads once per hand/stand contact.

    Args:
        model: Rigid stand scene with free Sharpa wrists and no external loads.
        trajectory: Open integration archive in left/right order.

    Returns:
        Per-state regional compressive loads (N), net forces in world axes
        (N), and contact moments about the measured wrist in world axes (Nm).
        Axes are state, side, region, then xyz when applicable. These are not
        human forces, skin pressures, or wrist transducer readings.
    """
    data = mujoco.MjData(model)
    hands = _hand_regions(model)
    parts = [model.body(name).id for name in STAND]
    stand = set(parts)
    if model.nflex or list(trajectory["hands"]) != list(SIDES):
        raise ValueError("Expected a rigid stand and left/right hands")
    direct = trajectory["direct_contact_force"]
    measured = np.zeros_like(direct)
    labels = {model.body(str(name)).id: index for index, name in enumerate(trajectory["objects"])}
    wrists = trajectory["hand_poses"][..., :3]
    normal = np.zeros((len(wrists), 2, len(REGIONS)))
    force = np.zeros((*normal.shape, 3))
    moment = np.zeros_like(force)
    local = np.zeros(6)
    residual = np.empty((len(wrists), 3))
    torque_residual = np.empty_like(residual)
    root = model.body("rightRail").id
    if not np.all(model.body_rootid[parts] == root):
        raise ValueError("Expected one free stand subtree")
    for step in _replay(model, data, trajectory):
        if data.xfrc_applied.any() or data.qfrc_applied.any():
            raise ValueError(f"Unexpected external loads at state {step}")
        for index, contact in enumerate(data.contact):
            first, second = model.geom_bodyid[contact.geom]
            if first in hands and second in stand:
                hand_body, part, sign = first, second, -1
            elif second in hands and first in stand:
                hand_body, part, sign = second, first, 1
            else:
                continue
            hand, region = hands[hand_body]
            mujoco.mj_contactForce(model, data, index, local)
            load = max(0., local[0])
            if part in labels:
                measured[step, hand, labels[part]] += load
            basis = sign * contact.frame.reshape(3, 3).T
            vector = basis @ local[:3]
            offset = contact.pos - wrists[step, hand]
            normal[step, hand, region] += load
            force[step, hand, region] += vector
            moment[step, hand, region] += basis @ local[3:] + np.cross(offset, vector)
        mujoco.mj_rnePostConstraint(model, data)
        residual[step] = data.cfrc_ext[parts, 3:].sum(axis=0) + force[step].sum(axis=(0, 1))
        offsets = wrists[step] - data.subtree_com[root]
        torque = moment[step].sum(axis=1) + np.cross(offsets, force[step].sum(axis=1))
        torque_residual[step] = data.cfrc_ext[parts, :3].sum(axis=0) + torque.sum(axis=0)
    if not np.allclose(direct, measured, atol=1e-6, rtol=1e-6):
        error = np.abs(direct - measured)
        raise ValueError(f"Direct force mismatch at {np.unravel_index(error.argmax(), error.shape)}: {error.max()}")
    if not np.allclose(residual, 0., atol=1e-6) or not np.allclose(torque_residual, 0., atol=1e-6):
        raise ValueError(f"Unbalanced force or torque: {np.abs(residual).max()}, {np.abs(torque_residual).max()}")
    return dict(normal_n=normal, force_world_n=force, wrist_moment_world_nm=moment,
                region_names=np.asarray(REGIONS), hand_names=np.asarray(SIDES),
                direct_error_n=np.abs(direct - measured).max(), balance_error_n=np.abs(residual).max(),
                torque_balance_error_nm=np.abs(torque_residual).max(), time_s=trajectory["time"])
