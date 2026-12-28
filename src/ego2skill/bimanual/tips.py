"""Localize hand forces on the perforated arms of the calibrated stand."""

from pathlib import Path

import mujoco
import numpy as np

from ego2skill.tools.io import write


PARTS = ("leftArm", "rightArm")


def _geometry(model: mujoco.MjModel, part: str) -> dict:
    body = model.body(part).id
    hinge = model.joint(part + "_hinge")
    boxes = [model.geom(f"{part}_geom_{index}") for index in range(12)]
    if (int(hinge.bodyid[0]) != body or np.any(hinge.pos)
            or any(int(box.bodyid[0]) != body or box.type[0] != mujoco.mjtGeom.mjGEOM_BOX
                   or not np.allclose(box.quat, [1, 0, 0, 0]) for box in boxes)):
        raise ValueError(f"Unexpected stand geometry: {part}")
    rails = boxes[:2]
    bars = boxes[2:-1]
    cap = boxes[-1]
    end = cap.pos[2] + cap.size[2]
    if (any(not np.isclose(rail.pos[2] + rail.size[2], cap.pos[2]) for rail in rails)
            or any(box.pos[2] + box.size[2] >= end for box in boxes[:-1])
            or any(first.pos[2] + first.size[2] >= second.pos[2] - second.size[2]
                   for first, second in zip(bars[:-1], bars[1:], strict=True))):
        raise ValueError(f"Cannot identify the distal end cap of {part}")
    return dict(distal_cap=cap.name, length_m=float(end),
                cap_z_m=[float(cap.pos[2] - cap.size[2]), float(end)],
                crossbars=[bar.name for bar in bars], side_rails=[rail.name for rail in rails])


def _points(model: mujoco.MjModel, archive: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    data = mujoco.MjData(model)
    states = archive["state"]
    spec = int(archive["state_spec"])
    controls = archive["ctrl"]
    observed = np.empty_like(states[0])
    objects = archive["objects"].tolist()
    if archive["hands"].tolist() != ["left", "right"]:
        raise ValueError("Expected left then right hand")
    reference = archive["direct_contact_force"][:, 0, [objects.index(part) for part in PARTS]]
    parts = {model.body(part).id: column for column, part in enumerate(PARTS)}
    prefix = "left_" if model.nu == 58 and model.nq == 72 else "left__"
    measured = np.zeros_like(reference)
    wrench = np.empty(6)
    records = []
    mujoco.mj_setState(model, data, states[0], spec)
    for step in range(len(states)):
        if step:
            data.ctrl[:] = controls[step - 1]
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        mujoco.mj_getState(model, data, observed, spec)
        if not np.allclose(observed, states[step], atol=1e-8, rtol=0):
            raise ValueError(f"State mismatch at {step}")
        for index, contact in enumerate(data.contact):
            bodies = model.geom_bodyid[contact.geom]
            column = 0 if bodies[0] in parts else 1
            body = bodies[column]
            if body not in parts:
                continue
            hand = model.body(bodies[1 - column]).name
            if not hand.startswith(prefix):
                continue
            mujoco.mj_contactForce(model, data, index, wrench)
            if wrench[0] <= 0:
                continue
            measured[step, parts[body]] += wrench[0]
            geom = model.geom(contact.geom[column]).name
            local = data.xmat[body].reshape(3, 3).T @ (contact.pos - data.xpos[body])
            part = PARTS[parts[body]]
            angle = data.joint(part + "_hinge").qpos[0]
            records.append((step, part, geom, hand, local, wrench[0], angle))
    if not records or not np.allclose(measured, reference, atol=1e-6, rtol=1e-6):
        raise ValueError("Left hand contact totals disagree with the original rollout")
    keys = ("step", "part", "geom", "hand_body", "arm_local_xyz_m", "normal_n", "hinge_rad")
    return {name: np.asarray(values) for name, values in zip(keys, zip(*records, strict=True), strict=True)}


def localize(trial: Path) -> dict:
    """Replay a complete trial and publish geometry-level contact evidence.

    Args:
        trial: Placed stand model and 1 kHz trajectory with integration states.

    Returns:
        Direct left-hand contact statistics, not a task verdict. Raw rows are
        stored in tip_points.npz; positions are contact midpoints in each
        hinged arm's local frame, with +Z from hinge to tip.

    Raises:
        ValueError: Geometry, state replay or aggregated loads are inconsistent.
        FileExistsError: Evidence for this trial is already present.
    """
    if any((trial / name).exists() for name in ("tip_points.npz", "tips.json")):
        raise FileExistsError(trial)
    model = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
    summary = {part: _geometry(model, part) for part in PARTS}
    with np.load(trial / "trajectory.npz") as archive:
        points = _points(model, archive)
        times = archive["time_s"]
    for part, info in summary.items():
        selected = points["part"] == part
        info["all_contact_geoms"] = np.unique(points["geom"][selected]).tolist()
        cap = points["geom"] == info["distal_cap"]
        steps = points["step"][cap]
        info["cap_loaded_states"] = int(len(np.unique(steps)))
        if not len(steps):
            continue
        forces = np.bincount(steps, weights=points["normal_n"][cap], minlength=len(times))
        axial = points["arm_local_xyz_m"][cap, 2]
        info.update(first_last_cap_s=times[steps[[0, -1]]], peak_cap_n=float(forces.max()),
                    cap_hand_bodies=np.unique(points["hand_body"][cap]).tolist(),
                    contact_z_range_m=[float(axial.min()), float(axial.max())],
                    hinge_at_first_last_cap_rad=points["hinge_rad"][cap][[0, -1]])
    with (trial / "tip_points.npz").open("xb") as destination:
        np.savez_compressed(destination, **points)
    write(trial / "tips.json", summary)
    return summary
