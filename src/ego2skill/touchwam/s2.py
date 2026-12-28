"""Build a private, fixed-torso S2 simulation and its 58-channel control contract."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ego2skill.tools.io import file_hash, read, write


_LOCKED = {"lift_joint", "waist_joint", "neck_yaw_joint", "neck_pitch_joint"}
_CAMERAS = ("rgbd_high_cam", "left_wrist_cam", "right_wrist_cam")
_FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _freeze(root: ET.Element) -> None:
    if root.find(".//freejoint") is not None:
        raise ValueError("Expected the fixed S2 chassis")
    for name in sorted(_LOCKED):
        parent = root.find(f".//joint[@name='{name}']/..")
        actuator = root.find(f"actuator/*[@joint='{name}']")
        if parent is None or actuator is None:
            raise ValueError(f"Expected S2 joint and actuator: {name}")
        joint = parent.find(f"joint[@name='{name}']")
        if float(joint.get("ref", "0")) != 0:
            raise ValueError(f"Unexpected nonzero reference: {name}")
        parent.remove(joint)
        root.find("actuator").remove(actuator)


def _head_optics(root: ET.Element) -> None:
    camera = root.find(".//camera[@name='rgbd_high_cam']")
    source = np.fromstring(camera.attrib["quat"], sep=" ")
    if source.shape != (4,) or not np.isclose(np.linalg.norm(source), 1):
        raise ValueError("Expected a unit head-camera quaternion")
    corrected = np.empty(4)
    mujoco.mju_mulQuat(corrected, source, np.array([0., 1., 0., 0.]))
    camera.set("quat", " ".join(map(str, corrected)))


def _layout(model: mujoco.MjModel) -> dict:
    groups = {}
    for side in ("L", "R"):
        groups[f"arm_{side}"] = [f"Joint{index}_{side}" for index in range(1, 8)]
    for prefix, side in (("left", "L"), ("right", "R")):
        fingers = []
        for finger in _FINGERS:
            suffixes = ["MCP_FE", "MCP_AA", "PIP", "DIP"]
            if finger == "thumb":
                suffixes = ["CMC_FE", "CMC_AA", "MCP_FE", "MCP_AA", "IP"]
            elif finger == "pinky":
                suffixes.insert(0, "CMC")
            fingers.extend(f"{prefix}_{finger}_{suffix}" for suffix in suffixes)
        groups[f"hand_{side}"] = fingers
    names = [name for group in groups.values() for name in group]
    if model.nu != 58 or len(set(names)) != 58:
        raise ValueError("Expected only two seven-axis arms and two 22-axis hands")
    actuators = [model.actuator(name + "_ctrl").id for name in names]
    joints = [model.joint(name).id for name in names]
    if (not np.array_equal(model.actuator_trnid[actuators, 0], joints)
            or not np.all(model.actuator_trntype[actuators] == mujoco.mjtTrn.mjTRN_JOINT)
            or not np.all(model.jnt_type[joints] == mujoco.mjtJoint.mjJNT_HINGE)
            or not model.actuator_ctrllimited[actuators].all() or not model.jnt_limited[joints].all()):
        raise ValueError("Invalid S2 position actuator mapping")
    bounds = model.jnt_range[joints].copy()
    bounds[:, 0] = np.maximum(bounds[:, 0], model.actuator_ctrlrange[actuators, 0])
    bounds[:, 1] = np.minimum(bounds[:, 1], model.actuator_ctrlrange[actuators, 1])
    if not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("S2 joint and drive limits are incompatible")
    sensors = [f"{side}_{finger}_touch" for side in ("left", "right") for finger in _FINGERS]
    for name in sensors:
        if model.sensor(name).type.item() != mujoco.mjtSensor.mjSENS_TOUCH:
            raise ValueError(f"Not a touch sensor: {name}")
    for camera in _CAMERAS:
        model.camera(camera)
    return dict(schema="s2_sharpa_joint58_v1", groups=groups, active=names, locked=sorted(_LOCKED),
                control_indices=actuators, qpos_indices=model.jnt_qposadr[joints].tolist(),
                bounds_rad=bounds.tolist(), cameras=list(_CAMERAS), scalar_touch=sensors)


def _add_stand(root: ET.Element, scene: Path, placement: tuple[float, float, float],
               table_edge: float) -> None:
    source = ET.parse(scene).find("worldbody")
    if source is None or not np.isfinite(placement).all():
        raise ValueError("Invalid source scene or placement")
    for name in ("rightRail", "bench"):
        body = source.find(f"body[@name='{name}']")
        if body is None or any(geom.get("type") != "box" for geom in body.iter("geom")):
            raise ValueError(f"Expected the calibrated box assembly: {name}")
        position = np.fromstring(body.attrib["pos"], sep=" ")
        body.set("pos", " ".join(map(str, position + placement)))
        if name == "bench":
            for geom in body.iter("geom"):
                size = np.fromstring(geom.attrib["size"], sep=" ")
                center = np.fromstring(geom.attrib["pos"], sep=" ")
                far = placement[0] + position[0] + center[0] + size[0]
                if not 0 < table_edge < placement[0] < far:
                    raise ValueError("Table edge must clear the base and precede the stand")
                size[0] = (far - table_edge) / 2
                center[0] = table_edge + size[0] - placement[0] - position[0]
                geom.set("size", " ".join(map(str, size)))
                geom.set("pos", " ".join(map(str, center)))
        root.find("worldbody").append(body)
    root.find("option").set("timestep", "0.001")


def _start_pose(root: ET.Element, trial: Path, placement: tuple[float, float, float]) -> None:
    evidence = read(trial / "evidence.json")
    if read(trial / "result.json").get("task_success") is not True:
        raise ValueError("Expected a successful source trial")
    for name in ("scene.mjb", "trajectory.npz"):
        if file_hash(trial / name) != evidence[name]:
            raise ValueError(f"Changed trial evidence: {name}")
    original = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
    original_data = mujoco.MjData(original)
    with np.load(trial / "trajectory.npz") as archive:
        original_data.qpos[:] = archive["qpos"][0]
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    for index in range(58, model.njnt):
        name = model.joint(index).name
        data.joint(name).qpos[:] = original_data.joint(name).qpos
    data.joint("rightRail_free").qpos[:3] += placement
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="stand_start",
                  qpos=" ".join(map(str, data.qpos)))


def _audit(model: mujoco.MjModel, layout: dict) -> dict:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    fixed = [model.body(name).id for name in ("base_link", "lift_Link", "waist_Link", "neck_pitch_Link")]
    reference = data.xpos[fixed].copy(), data.xmat[fixed].copy()
    peak = 0.0
    for step in range(round(0.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if (data.warning.number.any() or not np.isfinite(data.qpos).all()
                or not np.array_equal(data.xpos[fixed], reference[0])
                or not np.array_equal(data.xmat[fixed], reference[1])):
            raise ValueError(f"Unexpected drift or integration fault at step {step}")
        peak = max(peak, float(np.abs(data.qvel).max()))
    return dict(duration_s=data.time, peak_speed_rad_s=peak, fixed_body_drift=0,
                active_joints=len(layout["active"]), scalar_touch_channels=model.nsensordata)


def main() -> None:
    """Compile an S2 robot and optionally a separate stand scene, never issuing hardware commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Private S2 source directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stand", type=Path)
    parser.add_argument("--training-physics", action="store_true")
    parser.add_argument("--trial", type=Path)
    parser.add_argument("--table-edge", type=float)
    parser.add_argument("--placement", nargs=3, type=float, metavar=("X", "Y", "Z"))
    args = parser.parse_args()
    options = (args.stand, args.placement, args.trial, args.table_edge)
    if any(value is not None for value in options) and None in options:
        parser.error("Specify --stand, --trial, --placement and --table-edge together")
    source = args.source.resolve(strict=True)
    xml = source / "mjcf/s2_tianji_sharpa.xml"
    root = ET.parse(xml).getroot()
    root.find("compiler").set("meshdir", str(source / "meshes"))
    _freeze(root)
    _head_optics(root)
    if args.training_physics:
        from .s2_physics import apply_physics

        physics = apply_physics(root, source)
        root.find("option").set("timestep", "0.001")
    robot = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if robot.nq != 58 or robot.nv != 58:
        raise ValueError("Uncontrolled mobile or torso joint in S2 robot")
    layout = _layout(robot)
    audit = _audit(robot, layout)
    audit["head_camera_conversion"] = "CV +Z to MuJoCo -Z, local Rx(pi)"
    if args.training_physics:
        damping = -robot.actuator_biasprm[:, 2]
        if not np.isfinite(damping).all() or np.any(damping <= 0):
            raise ValueError("Expected negative compiled velocity feedback on all S2 drives")
        if not robot.actuator_forcelimited.all():
            raise ValueError("S2 training requires force limits on every actuator")
        audit["training_physics"] = physics
        audit["min_drive_damping"] = float(damping.min())
    else:
        audit["arm_collision_check"] = "not validated; source arm meshes are visual only"
    audit["source_sha256"] = file_hash(xml)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    mujoco.mj_saveModel(robot, str(args.output / "robot.mjb"), None)
    ET.ElementTree(root).write(args.output / "robot.xml", encoding="utf-8")
    write(args.output / "layout.json", layout)
    if args.stand:
        _add_stand(root, args.stand, tuple(args.placement), args.table_edge)
        _start_pose(root, args.trial, tuple(args.placement))
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        if _layout(model) != layout or model.nq != 72:
            raise ValueError("The dynamic stand changed the robot joint layout")
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("stand_start").id)
        mujoco.mj_forward(model, data)
        if data.ncon:
            raise ValueError(f"Unexpected initial overlap: {data.ncon} contacts")
        camera = model.camera(_CAMERAS[0]).id
        offset = data.body("rightRail").xpos - data.cam_xpos[camera]
        local = data.cam_xmat[camera].reshape(3, 3).T @ offset
        if local[2] >= 0 or max(abs(local[:2])) > -local[2] * np.tan(np.deg2rad(model.cam_fovy[camera] / 2)):
            raise ValueError("The stand is outside the head camera's central field")
        mujoco.mj_saveModel(model, str(args.output / "scene.mjb"), None)
        ET.ElementTree(root).write(args.output / "scene.xml", encoding="utf-8")
        audit.update(stand_translation_m=args.placement, stand_sha256=file_hash(args.stand),
                     reset_key="stand_start", initial_contacts=data.ncon, table_edge_m=args.table_edge,
                     physical_task_validated=False)
    write(args.output / "audit.json", audit)
    print(audit)


if __name__ == "__main__":
    main()
