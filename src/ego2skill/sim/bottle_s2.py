"""Compose a fixed 58-drive S2 scene with a passive, independently free bottle and cap.

The support and object placement follow the S2 capping arena's reachable table
footprint. This module only constructs and resets a scene; it does not drive the
hands, evaluate a manipulation policy, or certify an unscrewing demonstration.
"""

from copy import deepcopy
from dataclasses import dataclass
from math import cos, isfinite, pi, sin
from numbers import Real
from pathlib import Path
from weakref import WeakKeyDictionary
from xml.etree import ElementTree

import mujoco
import numpy as np

from ego2skill.touchwam.s2 import _layout

from .bottle import variant_path
from .bottle_randomization import (
    BODY_HEIGHT_SCALE_LIMITS,
    BODY_RADIUS_SCALE_LIMITS,
    CAP_FRICTION_LIMITS,
    DEFAULT_TABLE_COLOR_RGBA,
    EpisodeSample,
    TABLE_COLOR_LIMITS,
    TABLE_HEIGHT_LIMITS_M,
    WATER_DENSITY_KG_M3,
    WATER_FILL_LIMITS,
    XY_LIMITS_M,
    _liquid_inertia,
    _mesh_with_body_shape,
    _source_model,
    _validate_sample,
)
from .bottle_task import BottleUnscrewingTask


SUPPORT_CENTER_M = (0.68, 0.0)
SUPPORT_TOP_M = 0.93
SUPPORT_HALF_SIZE_M = (0.45, 0.55, 0.02)
BOTTLE_XY_M = (0.617, -0.117)
_MESH_FILES = {"sleeve": "sleeve.stl", "lid": "lid.stl", "shell": "shell.stl"}


@dataclass(frozen=True)
class BottleS2Scenario:
    """Bounded assembled pose, rigid fill and visual conditions for one S2 reset.

    Attributes:
        xy_m: Offset from the composed bottle anchor in world meters.
        yaw_rad: Common rotation around that anchor, in radians.
        water_fill_fraction: Rigid cylindrical water load fraction, without slosh.
        table_height_m: Upward support and object translation in meters.
        table_color_rgba: Opaque support tint.
        table_texture: Plain or procedural checker support material.
        table_friction_scale: Multiplier on the original support geom friction.
        bottle_color_rgba: Optional common RGB tint for bottle visual meshes.
        body_color_rgba: Optional shell tint, including transparency.
        label_color_rgba: Optional opaque sleeve/ring tint.
        cap_color_rgba: Optional opaque cap visual mesh tint.
        body_height_scale: Straight section height multiplier fixed at compile time.
        body_radius_scale: Barrel radius multiplier tapered to unity at the neck.
        bottle_friction_scale: Multiplier on barrel, shoulder and handle friction.
        cap_friction_scale: Multiplier on exterior cap contact friction.
        thread_friction_scale: Multiplier on neck, thread and mating lug friction.
        ready_qpos_rad: This episode's reset and return posture in native
            58-joint order. Object coordinates and chassis joints are excluded.
    """

    xy_m: tuple[float, float] = (0.0, 0.0)
    yaw_rad: float = 0.0
    water_fill_fraction: float = 0.0
    table_height_m: float = 0.0
    table_color_rgba: tuple[float, float, float, float] = DEFAULT_TABLE_COLOR_RGBA
    table_texture: str = "plain"
    table_friction_scale: float = 1.0
    bottle_color_rgba: tuple[float, float, float, float] | None = None
    body_color_rgba: tuple[float, float, float, float] | None = None
    label_color_rgba: tuple[float, float, float, float] | None = None
    cap_color_rgba: tuple[float, float, float, float] | None = None
    body_height_scale: float = 1.0
    body_radius_scale: float = 1.0
    bottle_friction_scale: float = 1.0
    cap_friction_scale: float = 1.0
    thread_friction_scale: float = 1.0
    ready_qpos_rad: tuple[float, ...] | None = None


@dataclass(frozen=True)
class _Baseline:
    source: mujoco.MjModel
    variant: str | None
    body_height_scale: float
    body_radius_scale: float


_BASELINES: WeakKeyDictionary[mujoco.MjModel, _Baseline] = WeakKeyDictionary()


def _validate_bottle_source(root: ElementTree.Element, scene: Path,
                            reconstructed: bool = False) -> None:
    """Require the authored passive pair and all of its local mesh files."""
    world = root.find("worldbody")
    asset = root.find("asset")
    default = root.find("default")
    if root.tag != "mujoco" or world is None or (not reconstructed and (asset is None or default is None)):
        raise ValueError(f"Incomplete bottle scene: {scene}")
    if set(root_child.tag for root_child in root) - {
        "compiler", "option", "default", "asset", "worldbody", "visual", "statistic"
    }:
        raise ValueError("Bottle source must not add actuators, constraints or other scene sections")
    bodies = world.findall("body")
    if (len(bodies) != (3 if reconstructed else 2)
            or any(child.tag not in {"body", "geom", "light", "camera"} for child in world)):
        raise ValueError("Bottle source needs exactly two object bodies")
    expected_bodies = {"bottle", "cap", "support"} if reconstructed else {"bottle", "cap"}
    if {body.get("name") for body in bodies} != expected_bodies:
        raise ValueError("Bottle source needs separate named bottle and cap bodies")
    if reconstructed:
        support = world.find("body[@name='support']")
        if support.findall("joint") or support.findall("freejoint") or support.findall("body"):
            raise ValueError("Reconstructed support must be world-fixed")
    if not reconstructed and (len(world) != 3 or world.find("geom[@name='table']") is None
                              or world.find("geom[@name='table']").get("type") != "plane"):
        raise ValueError("Bottle source needs a plane and exactly two world-child objects")
    if not reconstructed and (len(default) != 1 or default[0].tag != "geom"):
        raise ValueError("Bottle source must have one unclassified geom default")
    meshes = [] if asset is None else asset.findall("mesh")
    if not reconstructed and (len(asset) != len(_MESH_FILES) or len(meshes) != len(_MESH_FILES)):
        raise ValueError("Bottle source must reference exactly its three matching meshes")
    if not reconstructed and {mesh.get("name"): mesh.get("file") for mesh in meshes} != _MESH_FILES:
        raise ValueError("Bottle mesh names and filenames differ from the variant contract")
    for item in (() if asset is None else asset):
        filename = item.get("file")
        if filename and not (scene.parent / filename).is_file():
            raise FileNotFoundError(scene.parent / filename)
        if item.tag not in {"mesh", "texture", "material"}:
            raise ValueError(f"Unsupported bottle asset: {item.tag}")
    if reconstructed and default is not None and (len(default) != 1 or default[0].tag != "geom"):
        raise ValueError("Reconstructed source needs flat geom defaults")
    for name in ("bottle", "cap"):
        body = world.find(f"body[@name='{name}']")
        if (body is None or len(body.findall("freejoint")) != 1
                or body.find("freejoint").get("name") != f"{name}_free"
                or body.findall("joint") or body.findall("body")):
            raise ValueError(f"{name} must have its own sole free joint")
        if not body.findall("geom"):
            raise ValueError(f"{name} needs collision geometry")
    if len(list(world.iter("freejoint"))) != 2 or list(world.iter("joint")):
        raise ValueError("Bottle source has unexpected joints")
    mesh_names = {mesh.get("name") for mesh in meshes}
    if any(geom.get("mesh") not in mesh_names for geom in world.iter("geom")
           if geom.get("type") == "mesh"):
        raise ValueError("Bottle geom references an unknown mesh")


def _absolute_mesh_directory(root: ElementTree.Element, robot_xml: Path) -> None:
    """Resolve a robot XML's relative mesh directory before in-memory compilation."""
    compiler = root.find("compiler")
    if compiler is None:
        raise ValueError("Fixed S2 XML requires a compiler meshdir")
    meshdir = compiler.get("meshdir")
    if not meshdir:
        raise ValueError("Fixed S2 XML requires a compiler meshdir")
    directory = Path(meshdir)
    if not directory.is_absolute():
        directory = robot_xml.parent / directory
    compiler.set("meshdir", str(directory.resolve(strict=True)))
    assets = root.find("asset")
    if assets is None:
        raise ValueError("Fixed S2 XML requires a mesh asset section")
    for mesh in assets.findall("mesh"):
        filename = mesh.get("file")
        if not filename:
            raise ValueError(f"Robot mesh {mesh.get('name')!r} has no file")
        path = Path(filename)
        if not path.is_absolute():
            path = directory / path
        if not path.is_file():
            raise FileNotFoundError(f"Robot mesh {mesh.get('name')!r}: {path}")


def _attach_bottle(root: ElementTree.Element, bottle: ElementTree.Element,
                   scene: Path, variant: str) -> None:
    """Copy matched object geometry with explicit defaults and resolved meshes."""
    assets = root.find("asset")
    world = root.find("worldbody")
    if assets is None or world is None:
        raise ValueError("Fixed S2 XML requires asset and worldbody sections")
    source_assets = bottle.find("asset")
    prefix = f"bottle_{variant}_"
    if source_assets is not None:
        for item in source_assets:
            copied = deepcopy(item)
            if copied.get("name"):
                copied.set("name", prefix + copied.get("name"))
            if copied.get("file"):
                copied.set("file", str((scene.parent / copied.get("file")).resolve(strict=True)))
            if copied.get("texture"):
                copied.set("texture", prefix + copied.get("texture"))
            assets.append(copied)

    default = bottle.find("default")
    defaults = {} if default is None else default.find("geom").attrib
    ElementTree.SubElement(world, "geom", name="table", type="box",
                           pos=f"{SUPPORT_CENTER_M[0]} {SUPPORT_CENTER_M[1]} "
                               f"{SUPPORT_TOP_M - SUPPORT_HALF_SIZE_M[2]}",
                           size=" ".join(map(str, SUPPORT_HALF_SIZE_M)),
                           friction="1 0.02 0.005", rgba="0.38 0.43 0.46 1")
    ElementTree.SubElement(assets, "texture", name="s2_bottle_table_checker_texture",
                           type="2d", builtin="checker", rgb1="0.28 0.32 0.35",
                           rgb2="0.58 0.62 0.65", width="128", height="128")
    ElementTree.SubElement(assets, "material", name="s2_bottle_table_plain",
                           rgba="0.38 0.43 0.46 1")
    ElementTree.SubElement(assets, "material", name="s2_bottle_table_checker",
                           texture="s2_bottle_table_checker_texture", texrepeat="12 10")
    for name in ("bottle", "cap"):
        body = deepcopy(bottle.find("worldbody").find(f"body[@name='{name}']"))
        source_pos = np.fromstring(body.get("pos", ""), sep=" ")
        if source_pos.shape != (3,) or not np.isfinite(source_pos).all():
            raise ValueError(f"Invalid authored {name} position")
        position = source_pos + (BOTTLE_XY_M[0], BOTTLE_XY_M[1], SUPPORT_TOP_M)
        body.set("pos", " ".join(map(str, position)))
        for geom in body.iter("geom"):
            for attribute, value in defaults.items():
                geom.attrib.setdefault(attribute, value)
            if geom.get("mesh"):
                geom.set("mesh", prefix + geom.get("mesh"))
            if geom.get("material"):
                geom.set("material", prefix + geom.get("material"))
        world.append(body)


def _photo_radial_scale(height: float, body_top: float, shoulder_top: float,
                        radius_scale: float) -> float:
    """Match the cosine shoulder profile in bottle_photo while fixing the neck."""
    fraction = min(1.0, max(0.0, (height - body_top) / (shoulder_top - body_top)))
    return 1.0 + (radius_scale - 1.0) * cos(fraction * pi / 2)


def _resized_obj(path: Path, body_top: float, shoulder_top: float,
                 height_scale: float, radius_scale: float) -> bytes:
    """Deform the photo shell and label vertices while preserving faces and UVs."""
    lines = path.read_text(encoding="ascii").splitlines()
    for index, line in enumerate(lines):
        if not line.startswith("v "):
            continue
        horizontal, lateral, height = map(float, line.split()[1:])
        factor = _photo_radial_scale(height, body_top, shoulder_top, radius_scale)
        height += min(height, body_top) * (height_scale - 1.0)
        lines[index] = f"v {horizontal * factor} {lateral * factor} {height}"
    return ("\n".join(lines) + "\n").encode("ascii")


def _translate_height(element: ElementTree.Element, displacement: float) -> None:
    attribute = "fromto" if "fromto" in element.attrib else "pos"
    coordinates = np.fromstring(element.get(attribute, ""), sep=" ")
    if coordinates.size != (6 if attribute == "fromto" else 3):
        raise ValueError(f"Missing or invalid {attribute} on {element.get('name')}")
    coordinates[2::3] += displacement
    element.set(attribute, " ".join(map(str, coordinates)))


def _resize_bottle(root: ElementTree.Element, variant: str | None,
                   scenario: BottleS2Scenario) -> dict[str, bytes]:
    """Resize the attached barrel in MJCF and supply corresponding in-memory meshes."""
    height_scale = scenario.body_height_scale
    radius_scale = scenario.body_radius_scale
    if height_scale == radius_scale == 1.0:
        return {}
    bottle = root.find("worldbody/body[@name='bottle']")
    cap = root.find("worldbody/body[@name='cap']")
    if variant is None:
        if (bottle.find("geom[@name='handle_0']") is None
                or bottle.find("inertial") is not None):
            raise ValueError("Resizing a reconstruction requires the photo bottle geometry")
        names = [f"bottle_geom_{index}" for index in range(8)]
    else:
        names = ["base", "body", *(f"shoulder_{index}" for index in range(6))]
    guides = [bottle.find(f"geom[@name='{name}']") for name in names]
    if any(geom is None or geom.get("type") != "cylinder" for geom in guides):
        raise ValueError("Resizing requires the authored barrel and shoulder cylinders")
    body_top, shoulder_top = (
        float(geom.get("pos").split()[2]) + float(geom.get("size").split()[1])
        for geom in (guides[1], guides[-1])
    )
    if not 0 < body_top < shoulder_top:
        raise ValueError("Expected the shoulder above the barrel")
    displacement = body_top * (height_scale - 1.0)
    for geom in guides:
        size = np.fromstring(geom.get("size"), sep=" ")
        position = np.fromstring(geom.get("pos"), sep=" ")
        if geom in guides[:2]:
            radial = radius_scale
            axial = height_scale
            position[2] *= axial
        else:
            if variant is None:
                radial = _photo_radial_scale(position[2], body_top, shoulder_top, radius_scale)
            else:
                fraction = (shoulder_top - position[2]) / (shoulder_top - body_top)
                radial = 1.0 + (radius_scale - 1.0) * fraction
            axial = 1.0
            position[2] += displacement
        size *= (radial, axial)
        geom.set("pos", " ".join(map(str, position)))
        geom.set("size", " ".join(map(str, size)))
        if "mass" in geom.attrib:
            geom.set("mass", str(float(geom.get("mass")) * radial**2 * axial))
    if variant is not None:
        source = _source_model(variant)
        mass, com, inertia = _liquid_inertia(
            source, source.body("bottle").id, 0.0, height_scale, radius_scale
        )
        inertial = bottle.find("inertial")
        inertial.set("mass", str(mass))
        inertial.set("pos", " ".join(map(str, com)))
        inertial.set("diaginertia", " ".join(map(str, inertia)))
    _translate_height(cap, displacement)
    assets = {}
    for geom in bottle.findall("geom"):
        if geom in guides:
            continue
        if geom.get("type") != "mesh":
            _translate_height(geom, displacement)
            continue
        mesh = root.find(f"asset/mesh[@name='{geom.get('mesh')}']")
        path = Path(mesh.get("file"))
        filename = f"{mesh.get('name')}_{height_scale}_{radius_scale}{path.suffix}"
        if path.suffix == ".obj":
            assets[filename] = _resized_obj(
                path, body_top, shoulder_top, height_scale, radius_scale
            )
        elif path.suffix == ".stl":
            assets[filename] = _mesh_with_body_shape(
                path.read_bytes(), body_top, shoulder_top, height_scale, radius_scale
            )
        else:
            raise ValueError(f"Unsupported barrel mesh: {path}")
        mesh.set("file", filename)
    return assets


def _validate_composition(source: mujoco.MjModel, model: mujoco.MjModel,
                          source_layout: dict) -> None:
    """Check robot mapping, independent object topology and support after compile."""
    if (model.nu != 58 or model.nq != 72 or model.nv != 70 or model.njnt != 60
            or model.nbody != source.nbody + 2 or model.neq != source.neq
            or model.ntendon != source.ntendon or model.nmocap != source.nmocap
            or model.nsensordata != source.nsensordata):
        raise ValueError("Bottle composition changed the fixed 58-drive robot topology")
    for body in range(source.nbody):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) != mujoco.mj_id2name(
            source, mujoco.mjtObj.mjOBJ_BODY, body
        ):
            raise ValueError("Bottle composition changed robot body ordering")
    if _layout(model) != source_layout:
        raise ValueError("Bottle composition changed the S2 joint or sensor mapping")
    if (not np.array_equal(model.actuator_trnid, source.actuator_trnid)
            or not np.array_equal(model.actuator_trntype, source.actuator_trntype)
            or not np.array_equal(model.actuator_forcelimited, source.actuator_forcelimited)
            or not np.array_equal(model.actuator_forcerange, source.actuator_forcerange)
            or not np.array_equal(model.qpos0[:58], source.qpos0)):
        raise ValueError("Bottle composition changed robot actuators or initial joints")
    BottleUnscrewingTask(model)
    table = model.geom("table")
    if (int(model.geom_bodyid[table.id]) != 0
            or int(model.geom_type[table.id]) != int(mujoco.mjtGeom.mjGEOM_BOX)
            or not np.allclose(model.geom_pos[table.id],
                               (*SUPPORT_CENTER_M, SUPPORT_TOP_M - SUPPORT_HALF_SIZE_M[2]))
            or not np.allclose(model.geom_size[table.id], SUPPORT_HALF_SIZE_M)):
        raise ValueError("Bottle support must be the reachable world-fixed table")
    for name in ("bottle", "cap"):
        joint = model.joint(f"{name}_free")
        address = int(model.jnt_qposadr[joint.id])
        pose = model.qpos0[address:address + 7]
        if (not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1)
                or not np.allclose(pose[:2], BOTTLE_XY_M)
                or pose[2] < SUPPORT_TOP_M):
            raise ValueError(f"Invalid initial {name} pose above the support")
    if (abs(BOTTLE_XY_M[0] - SUPPORT_CENTER_M[0]) + 0.08 >= SUPPORT_HALF_SIZE_M[0]
            or abs(BOTTLE_XY_M[1] - SUPPORT_CENTER_M[1]) + 0.08 >= SUPPORT_HALF_SIZE_M[1]):
        raise ValueError("Bottle does not fit on the reachable support")


def _scenario_values(scenario: BottleS2Scenario | EpisodeSample) -> BottleS2Scenario:
    """Check bounded episode values before mutating the composed model."""
    if isinstance(scenario, EpisodeSample):
        sample = _validate_sample(scenario)
        if sample.cap_friction_scale != 1.0:
            raise ValueError("S2 scenario does not support EpisodeSample cap friction scaling")
        scenario = BottleS2Scenario(
            xy_m=sample.xy_m, yaw_rad=sample.yaw_rad,
            water_fill_fraction=sample.water_fill_fraction,
            table_height_m=sample.table_height_m,
            table_color_rgba=sample.table_color_rgba, table_texture=sample.table_texture,
            body_color_rgba=sample.body_color_rgba,
            label_color_rgba=sample.label_color_rgba,
            cap_color_rgba=sample.cap_color_rgba,
            body_height_scale=sample.body_height_scale,
            body_radius_scale=sample.body_radius_scale,
        )
    if not isinstance(scenario, BottleS2Scenario):
        raise TypeError("scenario must be a BottleS2Scenario or EpisodeSample")
    try:
        xy = tuple(float(value) for value in scenario.xy_m)
        yaw = float(scenario.yaw_rad)
        fill = float(scenario.water_fill_fraction)
        height = float(scenario.table_height_m)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Scenario pose, fill and table values must be finite") from exc
    if len(xy) != 2 or any(not isfinite(value) or abs(value) > limit
                           for value, limit in zip(xy, XY_LIMITS_M)):
        raise ValueError(f"xy_m must lie within +/-{XY_LIMITS_M} meters")
    if not isfinite(yaw) or abs(yaw) > pi:
        raise ValueError("yaw_rad must lie within [-pi, pi]")
    if (not isfinite(fill) or not WATER_FILL_LIMITS[0] <= fill <= WATER_FILL_LIMITS[1]
            or not isfinite(height) or not TABLE_HEIGHT_LIMITS_M[0] <= height <= TABLE_HEIGHT_LIMITS_M[1]):
        raise ValueError("Scenario fill or height is outside its bounds")
    for name, bounds in (
        ("body_height_scale", BODY_HEIGHT_SCALE_LIMITS),
        ("body_radius_scale", BODY_RADIUS_SCALE_LIMITS),
        ("table_friction_scale", CAP_FRICTION_LIMITS),
        ("bottle_friction_scale", CAP_FRICTION_LIMITS),
        ("cap_friction_scale", CAP_FRICTION_LIMITS),
        ("thread_friction_scale", CAP_FRICTION_LIMITS),
    ):
        value = getattr(scenario, name)
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not isfinite(value) or not bounds[0] <= value <= bounds[1]):
            raise ValueError(f"{name} must lie within {bounds}")
    if scenario.table_texture not in {"plain", "checker"}:
        raise ValueError("table_texture must be plain or checker")
    for name in ("table_color_rgba", "bottle_color_rgba", "body_color_rgba",
                 "label_color_rgba", "cap_color_rgba"):
        color = getattr(scenario, name)
        if color is None and name != "table_color_rgba":
            continue
        try:
            rgba = tuple(float(value) for value in color)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be an RGBA tuple") from exc
        alpha_min = 0.55 if name == "body_color_rgba" else 1.0
        if (len(rgba) != 4 or any(not isfinite(value) or not 0 <= value <= 1 for value in rgba)
                or not alpha_min <= rgba[3] <= 1.0):
            raise ValueError(f"{name} must be RGBA in [0, 1] with alpha >= {alpha_min}")
        if name == "table_color_rgba" and any(
            not TABLE_COLOR_LIMITS[0] <= value <= TABLE_COLOR_LIMITS[1] for value in rgba[:3]
        ):
            raise ValueError(f"table RGB must lie within {TABLE_COLOR_LIMITS}")
    return scenario


def _object_surfaces(model: mujoco.MjModel, source: mujoco.MjModel,
                     scenario: BottleS2Scenario) -> None:
    """Restore per-geom friction and color from the authored contact and visual roles."""
    for name in ("bottle", "cap"):
        body_id = model.body(name).id
        for geom_id in np.flatnonzero(model.geom_bodyid == body_id):
            model.geom_rgba[geom_id] = source.geom_rgba[geom_id]
            geom_name = model.geom(int(geom_id)).name
            geom_type = model.geom_type[geom_id]
            if model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]:
                if (geom_name.startswith(("neck_", "thread_", "lug_"))
                        or (geom_name.startswith("bottle_geom_")
                            and geom_type != mujoco.mjtGeom.mjGEOM_CYLINDER)
                        or (geom_name.startswith("cap_geom_")
                            and geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE)):
                    scale = scenario.thread_friction_scale
                elif name == "bottle":
                    scale = scenario.bottle_friction_scale
                else:
                    scale = scenario.cap_friction_scale
                model.geom_friction[geom_id] = source.geom_friction[geom_id] * scale
                continue
            if name == "cap":
                color = scenario.cap_color_rgba
            elif model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            elif geom_name in {"shell", "visual_bottle_0"}:
                color = scenario.body_color_rgba
            else:
                color = scenario.label_color_rgba
            if color is not None:
                model.geom_rgba[geom_id] = color
            elif name == "bottle" and scenario.bottle_color_rgba is not None:
                model.geom_rgba[geom_id, :3] = scenario.bottle_color_rgba[:3]


def _fill_inertia(source: mujoco.MjModel, bottle_id: int,
                  fraction: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Use named variant guides or validated reconstructed base/body cylinders."""
    if (mujoco.mj_name2id(source, mujoco.mjtObj.mjOBJ_GEOM, "base") >= 0
            and mujoco.mj_name2id(source, mujoco.mjtObj.mjOBJ_GEOM, "body") >= 0):
        return _liquid_inertia(source, bottle_id, fraction)
    guide_ids = [mujoco.mj_name2id(source, mujoco.mjtObj.mjOBJ_GEOM, name)
                 for name in ("bottle_geom_0", "bottle_geom_1")]
    if any(geom_id < 0 or source.geom_bodyid[geom_id] != bottle_id
           or source.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_CYLINDER
           or np.linalg.norm(source.geom_pos[geom_id, :2]) > 1e-5
           for geom_id in guide_ids):
        raise ValueError("Reconstructed fill requires named axial base/body capacity guides")
    base_id, body_id = guide_ids
    base_bottom = source.geom_pos[base_id, 2] - source.geom_size[base_id, 1]
    base_top = source.geom_pos[base_id, 2] + source.geom_size[base_id, 1]
    body_bottom = source.geom_pos[body_id, 2] - source.geom_size[body_id, 1]
    if (abs(base_bottom) > 0.001 or abs(base_top - body_bottom) > 0.001
            or not 0.5 * source.geom_size[base_id, 0] <= source.geom_size[body_id, 0]
            <= source.geom_size[base_id, 0]):
        raise ValueError("Reconstructed capacity guides must form a contiguous upright body")
    radius = float(min(source.geom_size[base_id, 0], source.geom_size[body_id, 0]))
    height = float(source.geom_pos[body_id, 2] + source.geom_size[body_id, 1])
    if radius <= 0 or height <= 0:
        raise ValueError("Invalid reconstructed bottle capacity")
    liquid_height = height * fraction
    liquid_mass = WATER_DENSITY_KG_M3 * pi * radius**2 * liquid_height
    dry_mass = float(source.body_mass[bottle_id])
    dry_com = source.body_ipos[bottle_id]
    total_mass = dry_mass + liquid_mass
    liquid_com = np.array([0.0, 0.0, liquid_height / 2])
    combined_com = (dry_mass * dry_com + liquid_mass * liquid_com) / total_mass
    liquid_inertia = np.array([
        liquid_mass * (3 * radius**2 + liquid_height**2) / 12,
        liquid_mass * (3 * radius**2 + liquid_height**2) / 12,
        liquid_mass * radius**2 / 2,
    ])
    dry_offset = dry_com - combined_com
    liquid_offset = liquid_com - combined_com
    inertia = (source.body_inertia[bottle_id]
               + dry_mass * (np.dot(dry_offset, dry_offset) - dry_offset**2)
               + liquid_inertia
               + liquid_mass * (np.dot(liquid_offset, liquid_offset) - liquid_offset**2))
    return total_mass, combined_com, inertia


def _reset_collision_bounds(model: mujoco.MjModel, source: mujoco.MjModel,
                            bottle_id: int, table_id: int, height: float) -> None:
    """Translate inertial-frame bottle bounds and world bounds from their dry baseline.

    MuJoCo retains the compiled BVH after mj_setConst. Changing the COM moves its
    frame relative to the geoms. World ancestors must also contain the raised
    table while still covering any other fixed geoms in the same tree.
    """
    start = model.body_bvhadr[bottle_id]
    nodes = slice(start, start + model.body_bvhnum[bottle_id])
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, source.body_iquat[bottle_id])
    offset = source.body_ipos[bottle_id] - model.body_ipos[bottle_id]
    model.bvh_aabb[nodes, :3] = source.bvh_aabb[nodes, :3] + offset @ rotation.reshape(3, 3)
    start = model.body_bvhadr[0]
    world = slice(start, start + model.body_bvhnum[0])
    ids = model.bvh_nodeid[world]
    bounds = model.bvh_aabb[world]
    bounds[:] = source.bvh_aabb[world]
    bounds[ids == table_id, 2] += height
    bounds[ids < 0, 2] += height / 2
    bounds[ids < 0, 5] += height / 2


class InitialRobotContact(ValueError):
    """A candidate starts with robot-object or robot self-contact."""


def _check_robot_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Reject a reset that starts the robot inside the support or objects."""
    object_bodies = {model.body(name).id for name in ("bottle", "cap")}
    table_id = model.geom("table").id
    for contact in data.contact:
        bodies = {int(model.geom_bodyid[contact.geom1]),
                  int(model.geom_bodyid[contact.geom2])}
        if ((bodies & object_bodies or table_id in (contact.geom1, contact.geom2))
                and any(body not in object_bodies | {0} for body in bodies)):
            raise InitialRobotContact("Initial robot contact with the bottle, cap or support")
        if not bodies & (object_bodies | {0}):
            raise InitialRobotContact("Initial robot self-contact")


def reset_bottle_s2(model: mujoco.MjModel, data: mujoco.MjData,
                    scenario: BottleS2Scenario | EpisodeSample | None = None) -> None:
    """Reset dynamics and initialize the 58 joints at the configured ready pose.

    The bottle and cap return to the authored assembled pose on the support as
    independent free bodies. Time, velocities, applied forces and previous
    control inputs are cleared. No controller, grasp, fixture or success label
    is installed; callers must provide robot actions and assess task outcome.

    Args:
        model: Compiled fixed S2 and bottle model from ``build_bottle_s2``.
        data: Simulation state allocated for that exact model.
        scenario: Pose, rigid fill, friction, support and visual conditions for
            the compiled geometry. Omit for a dry reset at the compiled size.
            Bundled variants accept an ``EpisodeSample`` with unit cap friction.
            Its external probe torque is ignored.

    Raises:
        ValueError: Invalid reset, initial robot contact or mismatched geometry.
    """
    if (model.nu != 58 or model.nq != 72 or model.nv != 70
            or data.qpos.size != model.nq or data.qvel.size != model.nv
            or data.ctrl.size != model.nu):
        raise ValueError("Expected data for a fixed 58-drive S2 with two free objects")
    baseline = _BASELINES.get(model)
    if baseline is None:
        raise ValueError("Use build_bottle_s2 to register a pristine composition baseline")
    if isinstance(scenario, EpisodeSample) and scenario.variant != baseline.variant:
        raise ValueError("Episode variant does not match the composed bottle source")
    if scenario is None:
        scenario = BottleS2Scenario(body_height_scale=baseline.body_height_scale,
                                    body_radius_scale=baseline.body_radius_scale)
    scenario = _scenario_values(scenario)
    if (scenario.body_height_scale != baseline.body_height_scale
            or scenario.body_radius_scale != baseline.body_radius_scale):
        raise ValueError("Geometry mismatch: rebuild with build_bottle_s2(..., scenario=scenario)")
    layout = _layout(model)
    BottleUnscrewingTask(model)
    initial = model.qpos0[:58] if scenario.ready_qpos_rad is None else np.asarray(
        scenario.ready_qpos_rad, dtype=float)
    if initial.shape != (58,):
        raise ValueError("Expected a 58-joint ready pose in native qpos order")
    targets = initial[layout["qpos_indices"]]
    bounds = np.asarray(layout["bounds_rad"])
    if not np.isfinite(targets).all() or np.any(targets < bounds[:, 0]) or np.any(targets > bounds[:, 1]):
        raise ValueError("Initial robot joint pose lies outside its actuator limits")
    source = baseline.source
    bottle_id = model.body("bottle").id
    table_id = model.geom("table").id
    if scenario.water_fill_fraction:
        mass, com, inertia = _fill_inertia(source, bottle_id, scenario.water_fill_fraction)
    else:
        mass = source.body_mass[bottle_id]
        com = source.body_ipos[bottle_id]
        inertia = source.body_inertia[bottle_id]
    model.body_mass[bottle_id] = mass
    model.body_ipos[bottle_id] = com
    model.body_inertia[bottle_id] = inertia
    model.geom_pos[table_id] = source.geom_pos[table_id]
    model.geom_pos[table_id, 2] += scenario.table_height_m
    model.geom_friction[table_id] = source.geom_friction[table_id] * scenario.table_friction_scale
    model.geom_rgba[table_id] = scenario.table_color_rgba
    for material_name in ("s2_bottle_table_plain", "s2_bottle_table_checker"):
        material_id = model.mat(material_name).id
        model.mat_rgba[material_id] = source.mat_rgba[material_id]
    model.geom_matid[table_id] = model.mat("s2_bottle_table_" + scenario.table_texture).id
    material_id = model.geom_matid[table_id]
    model.mat_rgba[material_id] = scenario.table_color_rgba
    _object_surfaces(model, source, scenario)
    mujoco.mj_setConst(model, data)
    _reset_collision_bounds(model, source, bottle_id, table_id, scenario.table_height_m)
    mujoco.mj_resetData(model, data)
    yaw_half = scenario.yaw_rad / 2
    rotation = np.array([cos(yaw_half), 0.0, 0.0, sin(yaw_half)])
    for name in ("bottle", "cap"):
        address = int(model.jnt_qposadr[model.joint(name + "_free").id])
        pose = source.qpos0[address:address + 7]
        relative = pose[:2] - BOTTLE_XY_M
        data.qpos[address:address + 3] = (
            BOTTLE_XY_M[0] + cos(scenario.yaw_rad) * relative[0]
            - sin(scenario.yaw_rad) * relative[1] + scenario.xy_m[0],
            BOTTLE_XY_M[1] + sin(scenario.yaw_rad) * relative[0]
            + cos(scenario.yaw_rad) * relative[1] + scenario.xy_m[1],
            pose[2] + scenario.table_height_m,
        )
        mujoco.mju_mulQuat(data.qpos[address + 3:address + 7], rotation, pose[3:])
    data.qpos[:58] = initial
    data.ctrl[layout["control_indices"]] = targets
    mujoco.mj_forward(model, data)
    _check_robot_contacts(model, data)


def build_bottle_s2(robot_xml: Path, variant: str = "short", *,
                    scene_xml: Path | None = None,
                    scenario: BottleS2Scenario | None = None) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile an existing fixed S2 XML with a matched passive bottle/cap pair.

    Use the generated fixed ``robot.xml`` from ``touchwam.s2``, with its mesh
    files accessible. The table top is at 0.93 m, centered at (0.68, 0) m; the
    assembled bottle is at (0.617, -0.117) m, following the S2 arena footprint.
    The reconstructed source may have a fixed support, a camera and OBJ visual
    meshes; its passive object bodies and assets are copied without replacing
    the S2 table or robot. The S2 model's global physics options remain in
    force. The source XML and assets are read only. No training or robot task
    success is implied by a compilable, resettable scene.

    Args:
        robot_xml: Path to the existing fixed 58-actuator S2/Sharpa MJCF.
        variant: Matched bottle/cap asset name accepted by ``variant_path``.
        scene_xml: Explicit path to the reconstructed passive bottle/cap MJCF.
            When supplied, ``variant`` must remain its default. The source
            support and camera are omitted; the fixed S2 support is retained.
        scenario: Optional geometry and initial reset. The photo reference and
            bundled variants support barrel scaling about the base. Compiling
            scales the visual meshes, dry mass and collision guides together
            and translates the neck and cap by the barrel height change.

    Returns:
        Compiled model and state reset to the requested assembled pose. Robot
        coordinates and controls remain in the original 58-channel S2 order;
        ``bottle_free`` and ``cap_free`` append 14 qpos and 12 dof.

    Raises:
        FileNotFoundError: Robot XML, mesh directory or bottle asset is absent.
        ValueError: The input is not the fixed S2 contract or the passive
            bottle/mesh/topology/reset contract cannot be preserved.
    """
    robot_xml = Path(robot_xml).resolve(strict=True)
    if scene_xml is not None and variant != "short":
        raise ValueError("Choose either a bundled variant or scene_xml")
    if scenario is None:
        scenario = BottleS2Scenario()
    if not isinstance(scenario, BottleS2Scenario):
        raise TypeError("scenario must be a BottleS2Scenario")
    scenario = _scenario_values(scenario)
    scene = Path(scene_xml).resolve(strict=True) if scene_xml is not None else variant_path(variant)
    root = ElementTree.parse(robot_xml).getroot()
    bottle = ElementTree.parse(scene).getroot()
    _validate_bottle_source(bottle, scene, reconstructed=scene_xml is not None)
    _absolute_mesh_directory(root, robot_xml)
    if root.find("keyframe") is not None:
        raise ValueError("Fixed S2 input must not contain pre-composition keyframes")
    source = mujoco.MjModel.from_xml_string(ElementTree.tostring(root, encoding="unicode"))
    if source.nu != 58 or source.nq != 58 or source.nv != 58 or source.njnt != 58:
        raise ValueError("Expected the fixed 58-joint, 58-actuator S2 robot XML")
    source_layout = _layout(source)
    _attach_bottle(root, bottle, scene, "reconstructed" if scene_xml is not None else variant)
    family = None if scene_xml is not None else variant
    assets = _resize_bottle(root, family, scenario)
    composed_xml = ElementTree.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(composed_xml, assets=assets)
    _validate_composition(source, model, source_layout)
    data = mujoco.MjData(model)
    _BASELINES[model] = _Baseline(deepcopy(model), family, scenario.body_height_scale,
                                  scenario.body_radius_scale)
    reset_bottle_s2(model, data, scenario)
    return model, data
