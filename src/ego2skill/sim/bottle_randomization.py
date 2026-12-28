"""Sample bottle episodes and reset an assembled bottle and cap together."""

from colorsys import hsv_to_rgb
from dataclasses import dataclass
from functools import lru_cache
from math import cos, isfinite, pi, sin
import struct
from typing import Sequence
from xml.etree import ElementTree

import mujoco
import numpy as np

from .bottle import _scene_with_table_materials, load_variant, variant_path


VARIANTS = ("slim", "tall", "short", "sport", "wide")
XY_LIMITS_M = (0.045, 0.035)
WATER_FILL_LIMITS = (0.0, 0.9)
TABLE_HEIGHT_LIMITS_M = (0.0, 0.08)
TABLE_COLOR_LIMITS = (0.25, 0.70)
CAP_TORQUE_LIMITS_NM = (0.0, 0.008)
CAP_FRICTION_LIMITS = (0.8, 1.2)
TABLE_TEXTURES = ("plain", "checker")
WATER_DENSITY_KG_M3 = 1000.0
DEFAULT_TABLE_COLOR_RGBA = (0.38, 0.43, 0.46, 1.0)
BODY_ALPHA_LIMITS = (0.55, 1.0)
BODY_HEIGHT_SCALE_LIMITS = (0.88, 1.12)
BODY_RADIUS_SCALE_LIMITS = (0.88, 1.12)
VISUAL_GEOMS = (("shell", "bottle"), ("sleeve", "bottle"), ("lid", "cap"))


@dataclass(frozen=True)
class EpisodeSample:
    """A variant choice and a common planar pose for its assembled bodies.

    Attributes:
        variant: Name of the bottle/cap pair to load before resetting.
        xy_m: Translation of both free body roots in table coordinates, in meters.
        yaw_rad: Rotation of both roots about the world vertical axis, in radians.
        water_fill_fraction: Fraction of an approximate cylindrical interior filled
            with water. Mass and rigid inertia change; no liquid or slosh is modeled.
        table_height_m: Table elevation above the authored plane, in meters.
        table_color_rgba: Table material tint. This is visual only.
        table_texture: Name of the table material, ``plain`` or ``checker``.
            This is visual only and requires corresponding loader materials.
        cap_torque_Nm: External direct-load probe input in N m. The passive
            free cap has no actuator; reset does not apply or retain this torque.
        cap_friction_scale: Factor applied to the neck/thread and lug geometry
            friction coefficients from the unmodified variant. Geom friction is
            shared across contacts, so incidental contacts can also be affected.
        body_color_rgba: Tint of the transparent shell mesh, or ``None`` to
            restore the variant's authored color. Alpha must be at least 0.55.
        label_color_rgba: Opaque sleeve/label mesh tint, or ``None`` for its
            authored color.
        cap_color_rgba: Opaque lid mesh tint, or ``None`` for its authored color.
        body_height_scale: Scale of the base and straight body about the table.
            The shoulder translates to retain the matched neck and cap.
        body_radius_scale: Radial scale of the base and straight body; the
            shoulder tapers back to the unchanged neck and thread interface.
    """

    variant: str
    xy_m: tuple[float, float]
    yaw_rad: float
    water_fill_fraction: float = 0.0
    table_height_m: float = 0.0
    table_color_rgba: tuple[float, float, float, float] = DEFAULT_TABLE_COLOR_RGBA
    table_texture: str = "plain"
    cap_torque_Nm: float = 0.005
    cap_friction_scale: float = 1.0
    body_color_rgba: tuple[float, float, float, float] | None = None
    label_color_rgba: tuple[float, float, float, float] | None = None
    cap_color_rgba: tuple[float, float, float, float] | None = None
    body_height_scale: float = 1.0
    body_radius_scale: float = 1.0


def _sample_color(
    rng: np.random.Generator, saturation: tuple[float, float],
    brightness: tuple[float, float], alpha: float,
) -> tuple[float, float, float, float]:
    rgb = hsv_to_rgb(
        float(rng.uniform(0.0, 1.0)),
        float(rng.uniform(*saturation)),
        float(rng.uniform(*brightness)),
    )
    return (*rgb, alpha)


def sample_episode(
    rng: np.random.Generator,
    variants: Sequence[str] = VARIANTS,
    *, body_geometry: bool = False,
) -> EpisodeSample:
    """Sample a supported variant and bounded table pose from ``rng``.

    Args:
        rng: Generator owned by the caller for reproducible episode sequences.
        variants: Nonempty subset of the available matched bottle/cap variants.
        body_geometry: Sample body dimensions for a precompiled geometry model.
            Existing variant-loader callers retain authored dimensions by default.

    Returns:
        A matched variant, assembled pose, rigid fill approximation, table
        appearance and elevation, bottle/cap mesh colors, and external
        probe/contact parameters. The
        caller loads the variant before passing it to ``reset_episode``.

    Raises:
        TypeError: If ``rng`` is not a NumPy generator.
        ValueError: If ``variants`` is empty, duplicated, or unsupported.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if not isinstance(variants, Sequence) or isinstance(variants, str) or not variants:
        raise ValueError("variants must be a nonempty sequence of variant names")
    if any(not isinstance(variant, str) for variant in variants):
        raise ValueError(f"variants must be unique names from {VARIANTS}")
    if len(set(variants)) != len(variants) or any(variant not in VARIANTS for variant in variants):
        raise ValueError(f"variants must be unique names from {VARIANTS}")

    variant = variants[int(rng.integers(len(variants)))]
    xy_m = tuple(float(rng.uniform(-limit, limit)) for limit in XY_LIMITS_M)
    yaw_rad = float(rng.uniform(-pi, pi))
    table_color = tuple(float(rng.uniform(*TABLE_COLOR_LIMITS)) for _ in range(3))
    return EpisodeSample(
        variant=variant,
        xy_m=xy_m,
        yaw_rad=yaw_rad,
        water_fill_fraction=float(rng.uniform(*WATER_FILL_LIMITS)),
        table_height_m=float(rng.uniform(*TABLE_HEIGHT_LIMITS_M)),
        table_color_rgba=(*table_color, 1.0),
        table_texture=TABLE_TEXTURES[int(rng.integers(len(TABLE_TEXTURES)))],
        cap_torque_Nm=float(rng.uniform(*CAP_TORQUE_LIMITS_NM)),
        cap_friction_scale=float(rng.uniform(*CAP_FRICTION_LIMITS)),
        body_color_rgba=_sample_color(rng, (0.15, 0.5), (0.65, 0.9), 0.72),
        label_color_rgba=_sample_color(rng, (0.25, 0.75), (0.35, 0.8), 1.0),
        cap_color_rgba=_sample_color(rng, (0.45, 0.9), (0.5, 0.95), 1.0),
        body_height_scale=float(rng.uniform(*BODY_HEIGHT_SCALE_LIMITS)) if body_geometry else 1.0,
        body_radius_scale=float(rng.uniform(*BODY_RADIUS_SCALE_LIMITS)) if body_geometry else 1.0,
    )


def _mesh_with_body_shape(
    contents: bytes, body_top: float, shoulder_top: float, height_scale: float,
    radius_scale: float,
) -> bytes:
    """Deform a binary STL visual below the fixed neck interface."""
    if len(contents) < 84:
        raise ValueError("bottle visual must be a binary STL")
    triangle_count = struct.unpack_from("<I", contents, 80)[0]
    if len(contents) != 84 + 50 * triangle_count:
        raise ValueError("bottle visual has an invalid binary STL length")
    result = bytearray(contents)
    triangles = np.ndarray(
        (triangle_count,), buffer=result, offset=84,
        dtype=np.dtype([
            ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)),
            ("attribute", "<u2"),
        ]),
    )
    vertices = triangles["vertices"]
    original_z = vertices[:, :, 2].copy()
    shoulder_fraction = np.clip(
        (shoulder_top - original_z) / (shoulder_top - body_top), 0.0, 1.0
    )
    radial_scale = 1.0 + (radius_scale - 1.0) * shoulder_fraction
    vertices[:, :, :2] *= radial_scale[:, :, None]
    vertices[:, :, 2] = np.where(
        original_z <= body_top, original_z * height_scale,
        original_z + body_top * (height_scale - 1.0),
    )
    normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    triangles["normal"] = normals / np.maximum(lengths[:, None], 1e-20)
    return bytes(result)


def load_body_geometry(sample: EpisodeSample) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile a matched bottle/cap pair with resized body and visual meshes.

    The bottle base stays on the support. Neck and thread profiles remain
    unchanged and move with the cap, retaining the source engagement. This
    compiles collision bounds anew before any dynamics or clearance checks.

    Args:
        sample: Valid episode dimensions and matched variant.

    Returns:
        A new compiled model and state with the requested body shape.

    Raises:
        ValueError: Dimensions or source mesh/scene structure are invalid.
    """
    sample = _validate_sample(sample)
    if sample.body_height_scale == sample.body_radius_scale == 1.0:
        return load_variant(sample.variant)
    scene = variant_path(sample.variant)
    root = ElementTree.fromstring(_scene_with_table_materials(scene))
    bottle = root.find("./worldbody/body[@name='bottle']")
    cap = root.find("./worldbody/body[@name='cap']")
    if bottle is None or cap is None:
        raise ValueError("variant requires bottle and cap bodies")
    base = bottle.find("geom[@name='base']")
    body = bottle.find("geom[@name='body']")
    shoulders = bottle.findall("geom[@name]")
    shoulders = [geom for geom in shoulders if geom.get("name", "").startswith("shoulder_")]
    if base is None or body is None or not shoulders:
        raise ValueError("variant requires base, body and shoulder geoms")
    body_position = np.fromstring(body.get("pos", ""), sep=" ")
    body_size = np.fromstring(body.get("size", ""), sep=" ")
    body_top = float(body_position[2] + body_size[1])
    shoulder_top = max(
        float(np.fromstring(geom.get("pos", ""), sep=" ")[2]
              + np.fromstring(geom.get("size", ""), sep=" ")[1])
        for geom in shoulders
    )
    if shoulder_top <= body_top:
        raise ValueError("shoulder must extend above the straight body")
    delta_z = body_top * (sample.body_height_scale - 1.0)
    for geom in (base, body):
        size = np.fromstring(geom.get("size", ""), sep=" ")
        position = np.fromstring(geom.get("pos", ""), sep=" ")
        size[0] *= sample.body_radius_scale
        size[1] *= sample.body_height_scale
        position[2] *= sample.body_height_scale
        geom.set("size", " ".join(map(str, size)))
        geom.set("pos", " ".join(map(str, position)))
    for geom in shoulders:
        position = np.fromstring(geom.get("pos", ""), sep=" ")
        size = np.fromstring(geom.get("size", ""), sep=" ")
        fraction = (shoulder_top - position[2]) / (shoulder_top - body_top)
        size[0] *= 1.0 + (sample.body_radius_scale - 1.0) * fraction
        position[2] += delta_z
        geom.set("size", " ".join(map(str, size)))
        geom.set("pos", " ".join(map(str, position)))
    for geom in bottle.findall("geom[@name]"):
        if geom.get("name", "").startswith(("neck_", "thread_")):
            attribute = "fromto" if geom.get("fromto") else "pos"
            values = np.fromstring(geom.get(attribute, ""), sep=" ")
            values[2::3] += delta_z
            geom.set(attribute, " ".join(map(str, values)))
    cap_position = np.fromstring(cap.get("pos", ""), sep=" ")
    cap_position[2] += delta_z
    cap.set("pos", " ".join(map(str, cap_position)))
    assets = {}
    for name in ("shell.stl", "sleeve.stl", "lid.stl"):
        contents = (scene.parent / name).read_bytes()
        assets[name] = (
            contents if name == "lid.stl" else _mesh_with_body_shape(
                contents, body_top, shoulder_top,
                sample.body_height_scale, sample.body_radius_scale,
            )
        )
    model = mujoco.MjModel.from_xml_string(ElementTree.tostring(root, encoding="unicode"), assets=assets)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


@lru_cache(maxsize=len(VARIANTS))
def _source_model(variant: str) -> mujoco.MjModel:
    """Keep a compiled, unmodified source variant as the reset baseline."""
    model, _ = load_variant(variant)
    return model


def _named_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    """Require a named source body, geom, or material."""
    object_id = mujoco.mj_name2id(model, kind, name)
    if object_id < 0:
        raise ValueError(f"variant requires {kind.name} {name!r}")
    return object_id


def _liquid_inertia(
    source: mujoco.MjModel, bottle_id: int, fill_fraction: float,
    body_height_scale: float = 1.0, body_radius_scale: float = 1.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Combine dry inertia with a rigid upright water cylinder about its COM.

    Interior radius is the smaller of the authored ``base`` and ``body``
    collision cylinder radii. Usable height ends at ``body``'s top, below the
    shoulder and neck. This overestimates capacity when walls are thick; it is
    a reproducible load proxy, not fluid geometry or a slosh simulation.
    """
    base_id = _named_id(source, mujoco.mjtObj.mjOBJ_GEOM, "base")
    body_geom_id = _named_id(source, mujoco.mjtObj.mjOBJ_GEOM, "body")
    if any(source.geom_bodyid[geom_id] != bottle_id for geom_id in (base_id, body_geom_id)):
        raise ValueError("base and body cylinder geoms must belong to bottle")
    if any(
        source.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_CYLINDER
        for geom_id in (base_id, body_geom_id)
    ):
        raise ValueError("base and body must be cylindrical capacity guides")
    radius = float(min(source.geom_size[base_id, 0], source.geom_size[body_geom_id, 0])) * body_radius_scale
    height = float(source.geom_pos[body_geom_id, 2] + source.geom_size[body_geom_id, 1]) * body_height_scale
    if radius <= 0 or height <= 0:
        raise ValueError("invalid bottle capacity dimensions")

    mass_scale = body_radius_scale**2 * body_height_scale
    dry_mass = float(source.body_mass[bottle_id]) * mass_scale
    dry_com = np.array(source.body_ipos[bottle_id], copy=True)
    dry_com[:2] *= body_radius_scale
    dry_com[2] *= body_height_scale
    source_inertia = source.body_inertia[bottle_id]
    dry_inertia = np.array([
        mass_scale * ((source_inertia[axis] - source_inertia[2] / 2) * body_height_scale**2
                      + source_inertia[2] / 2 * body_radius_scale**2)
        for axis in (0, 1)
    ] + [mass_scale * source_inertia[2] * body_radius_scale**2])
    liquid_height = height * fill_fraction
    liquid_mass = WATER_DENSITY_KG_M3 * pi * radius**2 * liquid_height
    if liquid_mass == 0:
        return dry_mass, dry_com, dry_inertia

    liquid_com = np.array([0.0, 0.0, liquid_height / 2])
    total_mass = dry_mass + liquid_mass
    combined_com = (dry_mass * dry_com + liquid_mass * liquid_com) / total_mass
    liquid_inertia = np.array(
        [
            liquid_mass * (3 * radius**2 + liquid_height**2) / 12,
            liquid_mass * (3 * radius**2 + liquid_height**2) / 12,
            liquid_mass * radius**2 / 2,
        ]
    )
    dry_offset = dry_com - combined_com
    liquid_offset = liquid_com - combined_com
    combined_inertia = (
        dry_inertia
        + dry_mass * (np.dot(dry_offset, dry_offset) - dry_offset**2)
        + liquid_inertia
        + liquid_mass * (np.dot(liquid_offset, liquid_offset) - liquid_offset**2)
    )
    return total_mass, combined_com, combined_inertia


def _free_qpos_address(model: mujoco.MjModel, body_name: str) -> int:
    """Locate the named body's own free joint in the compiled model."""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    joint_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, f"{body_name}_free"
    )
    if body_id < 0 or joint_id < 0:
        raise ValueError(f"model requires {body_name!r} and {body_name}_free")
    if (
        model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE
        or model.jnt_bodyid[joint_id] != body_id
        or model.body_jntnum[body_id] != 1
    ):
        raise ValueError(f"{body_name}_free must be the body's sole free joint")
    address = int(model.jnt_qposadr[joint_id])
    if address < 0 or address + 7 > model.nq:
        raise ValueError(f"invalid qpos address for {body_name}_free")
    return address


def _validate_sample(sample: EpisodeSample) -> EpisodeSample:
    """Normalize the sampled parameters after checking their physical bounds."""
    if not isinstance(sample, EpisodeSample):
        raise TypeError("sample must be an EpisodeSample")
    if sample.variant not in VARIANTS:
        raise ValueError(f"unsupported bottle variant: {sample.variant!r}")
    if not isinstance(sample.xy_m, (tuple, list)) or len(sample.xy_m) != 2:
        raise ValueError(f"xy_m must lie within +/-{XY_LIMITS_M} meters")
    try:
        xy_m = tuple(float(value) for value in sample.xy_m)
        yaw_rad = float(sample.yaw_rad)
        water_fill_fraction = float(sample.water_fill_fraction)
        table_height_m = float(sample.table_height_m)
        cap_torque_Nm = float(sample.cap_torque_Nm)
        cap_friction_scale = float(sample.cap_friction_scale)
        body_height_scale = float(sample.body_height_scale)
        body_radius_scale = float(sample.body_radius_scale)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("episode numeric parameters must be finite numbers") from exc
    if any(
        not isfinite(value) or abs(value) > limit
        for value, limit in zip(xy_m, XY_LIMITS_M)
    ):
        raise ValueError(f"xy_m must lie within +/-{XY_LIMITS_M} meters")
    if not isfinite(yaw_rad) or abs(yaw_rad) > pi:
        raise ValueError("yaw_rad must lie within [-pi, pi]")
    for name, value, limits in (
        ("water_fill_fraction", water_fill_fraction, WATER_FILL_LIMITS),
        ("table_height_m", table_height_m, TABLE_HEIGHT_LIMITS_M),
        ("cap_torque_Nm", cap_torque_Nm, CAP_TORQUE_LIMITS_NM),
        ("cap_friction_scale", cap_friction_scale, CAP_FRICTION_LIMITS),
        ("body_height_scale", body_height_scale, BODY_HEIGHT_SCALE_LIMITS),
        ("body_radius_scale", body_radius_scale, BODY_RADIUS_SCALE_LIMITS),
    ):
        if not isfinite(value) or not limits[0] <= value <= limits[1]:
            raise ValueError(f"{name} must lie within {limits}")
    if not isinstance(sample.table_color_rgba, (tuple, list)) or len(sample.table_color_rgba) != 4:
        raise ValueError("table_color_rgba must be an RGBA tuple")
    try:
        table_color = tuple(float(value) for value in sample.table_color_rgba)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("table_color_rgba must contain finite numbers") from exc
    if any(not isfinite(value) or not TABLE_COLOR_LIMITS[0] <= value <= TABLE_COLOR_LIMITS[1]
           for value in table_color[:3]) or table_color[3] != 1.0:
        raise ValueError(f"table RGB must lie within {TABLE_COLOR_LIMITS}, with alpha 1")
    if sample.table_texture not in TABLE_TEXTURES:
        raise ValueError(f"table_texture must be one of {TABLE_TEXTURES}")
    colors = (
        _validate_visual_color("body_color_rgba", sample.body_color_rgba, BODY_ALPHA_LIMITS),
        _validate_visual_color("label_color_rgba", sample.label_color_rgba, (1.0, 1.0)),
        _validate_visual_color("cap_color_rgba", sample.cap_color_rgba, (1.0, 1.0)),
    )
    return EpisodeSample(
        variant=sample.variant,
        xy_m=(xy_m[0], xy_m[1]),
        yaw_rad=yaw_rad,
        water_fill_fraction=water_fill_fraction,
        table_height_m=table_height_m,
        table_color_rgba=table_color,
        table_texture=sample.table_texture,
        cap_torque_Nm=cap_torque_Nm,
        cap_friction_scale=cap_friction_scale,
        body_color_rgba=colors[0],
        label_color_rgba=colors[1],
        cap_color_rgba=colors[2],
        body_height_scale=body_height_scale,
        body_radius_scale=body_radius_scale,
    )


def _validate_visual_color(
    name: str, value: tuple[float, float, float, float] | None,
    alpha_limits: tuple[float, float],
) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        raise ValueError(f"{name} must be an RGBA tuple or None")
    try:
        color = tuple(float(channel) for channel in value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite numbers") from exc
    if any(not isfinite(channel) or not 0.0 <= channel <= 1.0 for channel in color[:3]):
        raise ValueError(f"{name} RGB channels must lie within [0, 1]")
    if not isfinite(color[3]) or not alpha_limits[0] <= color[3] <= alpha_limits[1]:
        raise ValueError(f"{name} alpha must lie within {alpha_limits}")
    return color


def _visual_geom_ids(
    model: mujoco.MjModel, source: mujoco.MjModel, bottle_id: int, cap_id: int
) -> tuple[int, int, int]:
    """Require dedicated, noncolliding meshes with source-matched geom IDs."""
    ids = []
    for name, owner in VISUAL_GEOMS:
        geom_id = _named_id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        source_id = _named_id(source, mujoco.mjtObj.mjOBJ_GEOM, name)
        body_id = bottle_id if owner == "bottle" else cap_id
        if (
            geom_id != source_id
            or model.geom_bodyid[geom_id] != body_id
            or source.geom_bodyid[source_id] != body_id
            or model.geom_contype[geom_id] != 0
            or model.geom_conaffinity[geom_id] != 0
            or source.geom_contype[source_id] != 0
            or source.geom_conaffinity[source_id] != 0
            or source.geom_matid[source_id] != -1
        ):
            raise ValueError(f"{name} must be a source-matched visual geom without a material")
        ids.append(geom_id)
    return tuple(ids)


def _contact_geom_ids(model: mujoco.MjModel, bottle_id: int, cap_id: int) -> tuple[int, ...]:
    """Find screw-contact colliders, omitting the cap walls and roof."""
    selected = []
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        owner = model.geom_bodyid[geom_id]
        if (owner == bottle_id and name.startswith(("neck_", "thread_"))) or (
            owner == cap_id and name.startswith("lug_")
        ):
            selected.append(geom_id)
    if not selected or not any(
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "").startswith("thread_")
        for geom_id in selected
    ):
        raise ValueError("variant requires named neck/thread and cap contact geoms")
    return tuple(selected)


def reset_episode(
    model: mujoco.MjModel, data: mujoco.MjData, sample: EpisodeSample
) -> None:
    """Reset dynamics and place both assembled free bodies with one rigid pose.

    The caller must load ``sample.variant`` as ``model``. Initial body poses
    come from ``model.qpos0``, so the cap retains its authored position and
    orientation relative to the bottle. Table and mesh appearance are visual only.
    Water is a rigid cylindrical mass/inertia approximation, with no slosh or
    visible liquid. ``cap_torque_Nm`` is reserved for an external direct-load
    probe; this passive scene has no actuator. Each contact and inertia update
    starts from the original compiled variant, avoiding cumulative drift.
    Friction is a geom property in this scene, so a detached lug touching the
    table can also inherit its scaled friction; pair-only friction requires
    explicit contact pairs in the scene. This needs probe qualification.
    Randomized conditions require directional release qualification before use.

    Args:
        model: Compiled variant with ``bottle_free`` and ``cap_free`` joints.
        data: Simulation state allocated for ``model``.
        sample: Bounded episode parameters for the loaded variant.

    Raises:
        ValueError: If the sample, free joints, or authored poses are invalid.
    """
    sample = _validate_sample(sample)
    model_variant = model.names.split(b"\0", 1)[0].decode("utf-8")
    if model_variant != sample.variant:
        raise ValueError(
            f"sample variant {sample.variant!r} does not match model {model_variant!r}"
        )
    addresses = (
        _free_qpos_address(model, "bottle"),
        _free_qpos_address(model, "cap"),
    )
    if addresses[0] == addresses[1]:
        raise ValueError("bottle and cap must have independent free joints")
    if data.qpos.size != model.nq or data.qvel.size != model.nv:
        raise ValueError("data state dimensions do not match model")
    source = _source_model(sample.variant)
    if model.ngeom != source.ngeom or model.nbody != source.nbody:
        raise ValueError("model structure differs from the unmodified variant")
    bottle_id = _named_id(model, mujoco.mjtObj.mjOBJ_BODY, "bottle")
    cap_id = _named_id(model, mujoco.mjtObj.mjOBJ_BODY, "cap")
    table_id = _named_id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    if model.geom_bodyid[table_id] != 0:
        raise ValueError("table must be a world geom")
    contact_ids = _contact_geom_ids(model, bottle_id, cap_id)
    visual_ids = _visual_geom_ids(model, source, bottle_id, cap_id)
    for geom_id in (*contact_ids, table_id):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) != mujoco.mj_id2name(
            source, mujoco.mjtObj.mjOBJ_GEOM, geom_id
        ):
            raise ValueError("model geom order differs from the unmodified variant")
    base_id = _named_id(model, mujoco.mjtObj.mjOBJ_GEOM, "base")
    body_geom_id = _named_id(model, mujoco.mjtObj.mjOBJ_GEOM, "body")
    if not np.isclose(
        model.geom_size[base_id, 0], source.geom_size[base_id, 0] * sample.body_radius_scale
    ) or not np.isclose(
        model.geom_size[body_geom_id, 1],
        source.geom_size[body_geom_id, 1] * sample.body_height_scale
    ):
        raise ValueError("model body geometry does not match sample; use load_body_geometry")
    mass, com, inertia = _liquid_inertia(
        source, bottle_id, sample.water_fill_fraction,
        sample.body_height_scale, sample.body_radius_scale,
    )
    material_ids = {
        texture: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"table_{texture}")
        for texture in TABLE_TEXTURES
    }
    if material_ids[sample.table_texture] < 0 and sample.table_texture != "plain":
        raise ValueError("checker table requires the loader's table_checker material")
    initial_poses = [np.array(model.qpos0[start : start + 7]) for start in addresses]
    for body_name, pose in zip(("bottle", "cap"), initial_poses):
        if not np.all(np.isfinite(pose)) or not np.isclose(
            np.linalg.norm(pose[3:]), 1.0, atol=1e-5
        ):
            raise ValueError(f"invalid authored free pose for {body_name}")

    yaw_half = sample.yaw_rad / 2.0
    yaw_quat = np.array([cos(yaw_half), 0.0, 0.0, sin(yaw_half)])
    yaw_cos, yaw_sin = cos(sample.yaw_rad), sin(sample.yaw_rad)
    model.body_mass[bottle_id] = mass
    model.body_ipos[bottle_id] = com
    model.body_inertia[bottle_id] = inertia
    model.geom_friction[list(contact_ids)] = (
        source.geom_friction[list(contact_ids)] * sample.cap_friction_scale
    )
    for geom_id, color in zip(
        visual_ids,
        (sample.body_color_rgba, sample.label_color_rgba, sample.cap_color_rgba),
    ):
        model.geom_matid[geom_id] = source.geom_matid[geom_id]
        model.geom_rgba[geom_id] = source.geom_rgba[geom_id] if color is None else color
    model.geom_pos[table_id] = source.geom_pos[table_id]
    model.geom_pos[table_id, 2] += sample.table_height_m
    model.geom_rgba[table_id] = source.geom_rgba[table_id]
    for material_id in material_ids.values():
        if material_id >= 0:
            material_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, material_id)
            source_id = mujoco.mj_name2id(source, mujoco.mjtObj.mjOBJ_MATERIAL, material_name)
            model.mat_rgba[material_id] = source.mat_rgba[source_id]
    model.geom_matid[table_id] = material_ids[sample.table_texture]
    if material_ids[sample.table_texture] >= 0:
        model.mat_rgba[material_ids[sample.table_texture]] = sample.table_color_rgba
    else:
        model.geom_rgba[table_id] = sample.table_color_rgba
    mujoco.mj_setConst(model, data)
    mujoco.mj_resetData(model, data)
    for start, pose in zip(addresses, initial_poses):
        x_pos, y_pos = pose[:2]
        data.qpos[start : start + 3] = (
            yaw_cos * x_pos - yaw_sin * y_pos + sample.xy_m[0],
            yaw_sin * x_pos + yaw_cos * y_pos + sample.xy_m[1],
            pose[2] + sample.table_height_m,
        )
        rotated_quat = np.empty(4)
        mujoco.mju_mulQuat(rotated_quat, yaw_quat, pose[3:])
        data.qpos[start + 3 : start + 7] = rotated_quat
    mujoco.mj_forward(model, data)
