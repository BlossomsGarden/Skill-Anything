"""Build a dual-arm MuJoCo scene from Bench2Dex kinematics and the calibrated stand."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ego2skill.tools.io import write


SIDES = ("left", "right")
LOCKED = ("thumb_MCP_AA", "pinky_CMC")
BASE_INTERFACES = (("link_0", "link_1"), ("multi_link_0", "multi_link_1"))


def _numbers(values: np.ndarray) -> str:
    return " ".join(map(str, values))


def _pose(element: ET.Element) -> dict[str, str]:
    origin = element.find("origin")
    angles = np.fromstring(origin.attrib["rpy"], sep=" ")
    quat = Rotation.from_euler("xyz", angles).as_quat()
    return dict(pos=origin.attrib["xyz"], quat=_numbers(np.roll(quat, 1)))


def _mount_hand(world: ET.Element, flange: ET.Element, robot: ET.Element,
                side: str, prefix: str) -> None:
    hand = world.find(f"body[@name='{side}__{side}_hand_C_MC']")
    hand.remove(hand.find("freejoint"))
    world.remove(hand)
    world.remove(world.find(f"body[@name='{side}_target']"))
    mount = robot.find(f"joint[@name='{prefix}iiwa7_sharpa_wrist']")
    if mount.find("parent").attrib["link"] != flange.attrib["name"]:
        raise ValueError("Unexpected Sharpa mounting link")
    hand.attrib.update(_pose(mount))
    for body in hand.iter("body"):
        body.attrib.pop("gravcomp", None)
        for joint in body.findall("joint"):
            if joint.attrib["name"].endswith(LOCKED):
                body.remove(joint)
    flange.append(hand)


def _arm_link(robot: ET.Element, parent: ET.Element, actuators: ET.Element,
              prefix: str, index: int) -> ET.Element:
    name = f"{prefix}link_{index}"
    link = robot.find(f"link[@name='{name}']")
    joint = robot.find(f"joint[@name='{prefix}A{index}']")
    body = ET.SubElement(parent, "body", name=name)
    inertia = link.find("inertial")
    values = inertia.find("inertia").attrib
    if any(float(value) for value in inertia.find("origin").attrib["rpy"].split()):
        raise ValueError(f"Expected link-aligned inertia for {name}")
    ET.SubElement(body, "inertial", pos=inertia.find("origin").attrib["xyz"],
                  mass=inertia.find("mass").attrib["value"],
                  fullinertia=" ".join(values[key] for key in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
    collision = link.find("collision")
    color = "0.85 0.38 0.09 1" if index % 2 else "0.26 0.29 0.34 1"
    ET.SubElement(body, "geom", name=name + "_collision", type="mesh", mesh=f"iiwa_{index}",
                  rgba=color, **_pose(collision))
    if index:
        if (joint.find("parent").attrib["link"] != parent.attrib["name"]
                or joint.find("child").attrib["link"] != name):
            raise ValueError(f"URDF chain mismatch for {name}")
        body.attrib.update(_pose(joint))
        limits = joint.find("limit").attrib
        span = f"{limits['lower']} {limits['upper']}"
        dynamics = joint.find("dynamics").attrib
        ET.SubElement(body, "joint", name=joint.attrib["name"], type="hinge", range=span,
                      axis=joint.find("axis").attrib["xyz"], damping=dynamics["damping"],
                      frictionloss=dynamics["friction"], armature="0.04")
        ET.SubElement(actuators, "position", name=joint.attrib["name"], joint=joint.attrib["name"],
                      ctrlrange=span, kp="10000", dampratio="1")
    return body


def build(scene: Path, urdf: Path, meshes: Path, output: Path, bundle: Path | None = None) -> None:
    """Replace both free joints and mocap drives with actuated seven-link chains.

    Args:
        scene: Original stand scene with floating Sharpa hands.
        urdf: Bench2Dex multi_iiwa7_with_sharpa URDF.
        meshes: Directory containing the URDF's meshes/collision directory.
        output: New directory for MJCF, binary scene and joint ordering.
        bundle: Optional local cache of the original hand mesh bytes.
    """
    tree = ET.parse(scene)
    robot = ET.parse(urdf).getroot()
    root = tree.getroot()
    asset = root.find("asset")
    world = root.find("worldbody")
    motors = root.find("actuator")
    original = {motor.attrib["name"].split("__", 1)[1]: motor for motor in motors}
    motors.clear()
    root.remove(root.find("equality"))
    contact = root.find("contact")
    for fixed, moving in BASE_INTERFACES:
        ET.SubElement(contact, "exclude", body1=fixed, body2=moving)
    for index in range(8):
        mesh = robot.find(f"link[@name='link_{index}']/collision/geometry/mesh")
        path = (meshes / mesh.attrib["filename"]).resolve(strict=True)
        ET.SubElement(asset, "mesh", name=f"iiwa_{index}", file=str(path))
    full = [joint.attrib["name"] for joint in robot.findall("joint") if joint.attrib["type"] == "revolute"]
    active = [name for name in full if not name.endswith(LOCKED)]
    if len(full) != 58 or len(active) != 54 or [full.index(name) for name in full if name not in active] != [10, 24, 39, 53]:
        raise ValueError("Unexpected Bench2Dex inactive joint mapping")
    base = _arm_link(robot, world, motors, "", 0)
    for side, prefix in zip(SIDES, ("", "multi_"), strict=True):
        parent = base
        if prefix:
            parent = _arm_link(robot, base, motors, prefix, 0)
            parent.attrib.update(_pose(robot.find("joint[@name='distance']")))
        for index in range(1, 8):
            parent = _arm_link(robot, parent, motors, prefix, index)
        _mount_hand(world, parent, robot, side, prefix)
        for name in active:
            if name.startswith(prefix + side + "_"):
                motor = original[name.removeprefix(prefix)]
                motor.set("name", name)
                motors.append(motor)
    if [motor.attrib["name"] for motor in motors] != active:
        raise ValueError("Actuator order differs from Bench2Dex")
    limits = [robot.find(f"joint[@name='{name}']/limit").attrib for name in active]
    effort = np.asarray([float(limit["effort"]) for limit in limits])
    velocity = np.asarray([float(limit["velocity"]) for limit in limits])
    if not all(np.isfinite(values).all() and np.all(values > 0) for values in (effort, velocity)):
        raise ValueError("URDF effort and velocity must be finite and positive")
    for motor, torque in zip(motors, effort, strict=True):
        motor.set("forcelimited", "true")
        motor.set("forcerange", f"{-torque} {torque}")
    output.mkdir(parents=True, exist_ok=False)
    tree.write(output / "scene.xml", encoding="utf-8", xml_declaration=True)
    assets = {}
    if bundle:
        with ZipFile(bundle) as cache:
            for mesh in asset.findall("mesh"):
                path = Path(mesh.attrib["file"])
                if path.name in cache.NameToInfo:
                    assets[path.name] = cache.read(path.name)
                    mesh.set("file", path.name)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=assets)
    if model.nu != 54 or model.nmocap or model.neq or model.nq != 68:
        raise ValueError(f"Unexpected robot model: {model.nu}, {model.nmocap}, {model.neq}, {model.nq}")
    if (not model.actuator_forcelimited.all() or not np.all(model.actuator_gear[:, 0] == 1)
            or not np.array_equal(model.actuator_forcerange, np.column_stack((-effort, effort)))
            or model.body_gravcomp.any()):
        raise ValueError("Compiled model does not implement the URDF joint torque bounds")
    mujoco.mj_saveModel(model, str(output / "scene.mjb"), None)
    write(output / "layout.json", dict(full=full, active=active, locked=[name for name in full if name not in active],
                                       speed_rad_s=velocity, effort_nm=effort,
                                       base_interfaces=BASE_INTERFACES))


def main() -> None:
    """Compile a neutral-base model for subsequent placement and trajectory checking."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "urdf", "meshes", "output", "bundle"):
        parser.add_argument("--" + name, type=Path, required=name != "bundle")
    build(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
