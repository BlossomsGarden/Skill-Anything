"""Load matched bottle and cap variants with passive screw contacts."""

from pathlib import Path
from xml.etree import ElementTree

import mujoco


_VARIANTS = frozenset({"slim", "tall", "short", "sport", "wide"})
_ASSET_FILES = ("scene.xml", "lid.stl", "shell.stl", "sleeve.stl")
_ASSET_ROOT = Path(__file__).resolve().parent / "assets" / "bottles"


def variant_path(name: str) -> Path:
    """Return the local MJCF path for a complete, named bottle variant.

    Args:
        name: One of ``slim``, ``tall``, ``short``, ``sport``, or ``wide``.

    Returns:
        Path to ``scene.xml`` alongside its three matching STL meshes.

    Raises:
        ValueError: The variant name is not supported.
        FileNotFoundError: The scene or a required mesh is absent.
    """
    if not isinstance(name, str) or name not in _VARIANTS:
        raise ValueError(f"Unknown bottle variant {name!r}; expected one of {sorted(_VARIANTS)}")

    variant_dir = _ASSET_ROOT / name
    missing = [filename for filename in _ASSET_FILES if not (variant_dir / filename).is_file()]
    if missing:
        raise FileNotFoundError(f"Bottle variant {name!r} is missing: {', '.join(missing)}")
    return variant_dir / "scene.xml"


def _scene_with_table_materials(scene: Path) -> str:
    """Add a plain and a procedural checker material to the source scene."""
    root = ElementTree.parse(scene).getroot()
    assets = root.find("asset")
    worldbody = root.find("worldbody")
    table = None if worldbody is None else worldbody.find("geom[@name='table']")
    if assets is None or table is None:
        raise ValueError(f"Bottle scene {scene} requires an asset block and table geom")

    table_color = table.get("rgba", "0.38 0.43 0.46 1")
    ElementTree.SubElement(
        assets,
        "texture",
        {
            "name": "table_checker_texture",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.28 0.32 0.35",
            "rgb2": "0.58 0.62 0.65",
            "width": "128",
            "height": "128",
        },
    )
    ElementTree.SubElement(assets, "material", {"name": "table_plain", "rgba": table_color})
    ElementTree.SubElement(
        assets,
        "material",
        {
            "name": "table_checker",
            "texture": "table_checker_texture",
            "texrepeat": "12 10",
            "rgba": "1 1 1 1",
        },
    )
    table.set("material", "table_plain")
    table.set("rgba", "0.5 0.5 0.5 1")
    return ElementTree.tostring(root, encoding="unicode")


def load_variant(name: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile a bottle and its matching cap as independent free bodies.

    The source MJCF supplies passive neck threads and cap lugs. The in-memory
    scene adds plain and checker table materials without altering the source
    assets or actuating, constraining, or releasing either object. MuJoCo
    compilation errors from malformed assets propagate to the caller.

    Args:
        name: A supported bottle variant name accepted by ``variant_path``.

    Returns:
        The compiled model and a fresh simulation state at the source pose.

    Raises:
        ValueError: The name is invalid or the compiled scene does not contain
            exactly the expected independent free bottle and cap bodies.
        FileNotFoundError: A required asset is missing.
    """
    scene = variant_path(name)
    mesh_assets = {
        filename: (scene.parent / filename).read_bytes()
        for filename in _ASSET_FILES[1:]
    }
    model = mujoco.MjModel.from_xml_string(
        _scene_with_table_materials(scene), assets=mesh_assets
    )
    bottle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bottle")
    cap_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cap")

    if bottle_id <= 0 or cap_id <= 0 or bottle_id == cap_id:
        raise ValueError(f"Bottle variant {name!r} needs distinct bottle and cap bodies")
    if model.njnt != 2 or model.nu != 0 or model.neq != 0:
        raise ValueError(f"Bottle variant {name!r} must have only two passive free joints")
    for body_id in (bottle_id, cap_id):
        if model.body_parentid[body_id] != 0 or model.body_jntnum[body_id] != 1:
            raise ValueError(f"Bottle variant {name!r} has a non-free or nested object body")
        joint_id = int(model.body_jntadr[body_id])
        if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"Bottle variant {name!r} has a constrained object body")

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data
