"""Apply source-derived S2 arm and torso collision and torque limits."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .s2_actions import JOINT_NAMES


_TORSO = ("base_link", "lift_Link", "waist_Link", "neck_yaw_Link", "neck_pitch_Link")
_ARMS = tuple(f"{part}_{side}" for side in ("L", "R")
              for part in ("Base", *(f"Link{index}" for index in range(1, 8))))
_JOINTS = tuple(f"Joint{index}_{side}" for side in ("L", "R") for index in range(1, 8))


def _unique(parent: ET.Element, path: str, label: str) -> ET.Element:
    matches = parent.findall(path)
    if len(matches) != 1:
        raise ValueError(f"Expected one {label}, found {len(matches)}")
    return matches[0]


def _efforts(source: Path) -> dict[str, float]:
    urdf_path = source / "urdf/S2_Tianji_Sharpa_fixedbase.urdf"
    urdf = ET.parse(urdf_path).getroot()
    efforts = {}
    for name in JOINT_NAMES:
        joint = _unique(urdf, f"joint[@name='{name}']", f"URDF joint {name}")
        if joint.get("type") != "revolute":
            raise ValueError(f"Expected a revolute URDF joint: {name}")
        value = float(_unique(joint, "limit", f"URDF limit {name}").attrib["effort"])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid URDF effort for {name}: {value}")
        efforts[name] = value
    return efforts


def _audit(root: ET.Element, source: Path, efforts: dict[str, float],
           collision_bodies: tuple[str, ...]) -> dict:
    compiled = ET.fromstring(ET.tostring(root))
    _unique(compiled, "compiler", "compiler").set("meshdir", str(source / "meshes"))
    model = mujoco.MjModel.from_xml_string(ET.tostring(compiled, encoding="unicode"))
    damping = {}
    servo_damping = {}
    for name in JOINT_NAMES:
        joint = model.joint(name)
        actuator = model.actuator(f"{name}_ctrl")
        dof = int(model.jnt_dofadr[joint.id])
        actual = float(model.dof_damping[dof])
        declared = _unique(root, f".//joint[@name='{name}']", name).get("damping")
        if not np.isfinite(actual) or actual < 0 or (
                declared is not None and not np.isclose(actual, float(declared), rtol=0, atol=1e-8)):
            raise ValueError(f"Compiled damping mismatch for {name}: {actual} != {declared}")
        if (not model.jnt_actfrclimited[joint.id]
                or not model.actuator_forcelimited[actuator.id]
                or not np.allclose(model.jnt_actfrcrange[joint.id], [-efforts[name], efforts[name]])
                or not np.allclose(model.actuator_forcerange[actuator.id], [-efforts[name], efforts[name]])):
            raise ValueError(f"Compiled URDF torque limit mismatch for {name}")
        if (model.actuator_trnid[actuator.id, 0] != joint.id
                or model.actuator_trntype[actuator.id] != mujoco.mjtTrn.mjTRN_JOINT
                or not np.isclose(model.actuator_gear[actuator.id, 0], 1)
                or model.actuator_biastype[actuator.id] != mujoco.mjtBias.mjBIAS_AFFINE):
            raise ValueError(f"Unexpected drive mapping for {name}")
        damping[name] = actual
        servo_damping[name] = float(-model.actuator_biasprm[actuator.id, 2])
    for name in collision_bodies:
        body = model.body(name).id
        geoms = [geom for geom in range(model.ngeom) if model.geom_bodyid[geom] == body
                 and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH]
        if len(geoms) != 1 or not model.geom_contype[geoms[0]] or not model.geom_conaffinity[geoms[0]]:
            raise ValueError(f"Missing compiled arm/torso collision mesh: {name}")
    return dict(effort_nm=efforts, collision_bodies=list(collision_bodies),
                collision_meshes=len(collision_bodies),
                compiled_joint_damping_nms_rad=damping,
                compiled_servo_velocity_damping_nms_rad=servo_damping,
                collision_approximation="MuJoCo convex hull of each source URDF collision STL")


def apply_physics(root: ET.Element, source: Path) -> dict:
    """Enable S2 arm/torso collision and enforce the source URDF torque limits.

    The URDF collision meshes coincide with the MJCF visual meshes. Enabling
    their collision bits preserves their pose and explicit inertial properties;
    MuJoCo uses each mesh's convex hull for collision, not its concave surface.
    The compiled model is checked for both joint damping and the additional
    velocity feedback in the position actuators. This function changes only
    the supplied XML tree and does not write to ``source``.

    Args:
        root: Parsed original S2 MJCF robot root, before or after fixed-joint
            removal. Its 14 arm drives and 21 visual collision meshes must exist.
        source: S2 asset directory containing ``meshes`` and the fixed-base URDF.

    Returns:
        Audit dictionary with the 58 torque limits (Nm), 21 collidable body
        names, compiled joint damping and servo velocity feedback (Nms/rad),
        and the convex-hull collision limitation.

    Raises:
        ValueError: Source geometry, limits, or compiled dynamics disagree.
        OSError: Required source assets cannot be read.
    """
    source = Path(source).resolve(strict=True)
    efforts = _efforts(source)
    collision_bodies = _TORSO + _ARMS
    pending_geoms = []
    pending_limits = []
    for name in collision_bodies:
        body = _unique(root, f".//body[@name='{name}']", f"S2 body {name}")
        geom = _unique(body, "geom", f"source collision mesh on {name}")
        if geom.get("type") != "mesh" or geom.get("mesh") != f"s2_{name}":
            raise ValueError(f"Unexpected source collision mesh on {name}")
        if geom.get("contype") != "0" or geom.get("conaffinity") != "0":
            raise ValueError(f"Source visual already collides on {name}")
        pending_geoms.append(geom)
    actuator_root = _unique(root, "actuator", "actuator section")
    for name, effort in efforts.items():
        joint = _unique(root, f".//joint[@name='{name}']", f"MJCF joint {name}")
        actuator = _unique(actuator_root, f"*[@joint='{name}']", f"actuator {name}")
        source_range = np.fromstring(joint.get("actuatorfrcrange", ""), sep=" ")
        if (name in _JOINTS or source_range.size) and (
                source_range.shape != (2,) or not np.allclose(source_range, [-effort, effort], rtol=0, atol=1e-6)):
            raise ValueError(f"MJCF joint torque range differs from URDF: {name}")
        pending_limits.append((joint, actuator, effort))
    for geom in pending_geoms:
        geom.set("contype", "1")
        geom.set("conaffinity", "1")
    for joint, actuator, effort in pending_limits:
        joint.set("actuatorfrclimited", "true")
        joint.set("actuatorfrcrange", f"{-effort:g} {effort:g}")
        actuator.set("forcelimited", "true")
        actuator.set("forcerange", f"{-effort:g} {effort:g}")
    contact = _unique(root, "contact", "contact section")
    exclusions = []
    for side in ("L", "R"):
        for first, second in (("waist_Link", f"Link1_{side}"), (f"Base_{side}", f"Link1_{side}"),
                              (f"Link5_{side}", f"Link7_{side}")):
            ET.SubElement(contact, "exclude", body1=first, body2=second)
            exclusions.append([first, second])
    audit = _audit(root, source, efforts, collision_bodies)
    audit["overlapping_hull_exclusions"] = exclusions
    return audit
