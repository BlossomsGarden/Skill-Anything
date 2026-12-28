"""Fit the two supplied 1.5 L bottle views to the passive MuJoCo reconstruction.

The side-view landmarks define relative height, diameter and label UVs. The
upright view supplies the handle span and collar shape. Absolute scale uses
a nominal fill cylinder, while the existing neck and cap retain their fit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from PIL import Image

from .bottle_task import BottleUnscrewingTask


SIDE_HASH = "dd47ef5395a768731ce899d1eea7eec95d602f8a3644109857d5d7b0756e143a"
UPRIGHT_HASH = "ff1c9c86736db3ce59ef5f7ef2d7da2bca096ec704dd01b439ebaf1b4bffeb4b"
SOURCE_HASH = "68b4a2de500f1fdfed6a6a0016489bf8c3094e12fe144a302c2dbe34bb6ac80a"
HEIGHT_RATIO = (1240 - 156) / 270
FILL_RATIO = (1240 - 400) / (1240 - 156)
RADIUS = (0.0015 / (math.pi * 2 * HEIGHT_RATIO * FILL_RATIO)) ** (1 / 3)
HEIGHT = 2 * RADIUS * HEIGHT_RATIO
BARREL = FILL_RATIO * HEIGHT
RED = "0.79 0.035 0.055 1"
VISUAL = dict(contype="0", conaffinity="0", mass="0", group="2")


def _numbers(values: tuple[float, ...]) -> str:
    return " ".join(f"{value:.12g}" for value in values)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _surface(path: Path, profile: list[tuple[float, float]], *, label: bool = False) -> None:
    """Revolve (height, radius) rings and project front UVs into the side photograph."""
    segments = 128
    lines = []
    for row, (height, radius) in enumerate(profile):
        for column in range(segments + 1):
            angle = math.tau * (column / segments - 0.5)
            lines.append("v " + _numbers((radius * math.sin(angle), -radius * math.cos(angle), height)))
            if label:
                fraction = row / (len(profile) - 1)
                horizontal = math.sin(angle)
                pixel_x = 326 + 4 * fraction + (134 - 5 * fraction) * horizontal
                pixel_y = 1066 - 452 * fraction - (30 - 33 * fraction) * horizontal**2
                if abs(angle) > math.pi / 2:
                    pixel_x = 224
                    pixel_y = 1051 - 434 * fraction
                lines.append("vt " + _numbers((pixel_x / 720, 1 - pixel_y / 1280)))
    for row in range(len(profile) - 1):
        for column in range(segments):
            first = row * (segments + 1) + column + 1
            above = first + segments + 1
            for face in ((first, first + 1, above), (above, first + 1, above + 1)):
                lines.append("f " + " ".join(f"{index}/{index}" if label else str(index) for index in face))
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def _fit_body(bottle: ET.Element, cap: ET.Element) -> float:
    cap_height = HEIGHT - 0.0042
    displacement = cap_height - 0.212143
    cap.set("pos", _numbers((0, 0, cap_height + 0.00005)))
    shoulder_top = 0.18615 + displacement
    radii = (0.985, 0.938, 0.865, 0.75, 0.605, 0.437)
    for index, geom in enumerate(bottle.findall("geom")):
        if index >= 8:
            position = np.fromstring(geom.get("pos"), sep=" ")
            position[2] += displacement
            geom.set("pos", _numbers(tuple(position)))
            continue
        if index < 2:
            bottom, top = (0, BARREL / 2) if index == 0 else (BARREL / 2, BARREL)
            radius = RADIUS
        else:
            step = (shoulder_top - BARREL) / len(radii)
            bottom = BARREL + (index - 2) * step
            top = bottom + step
            radius = RADIUS * radii[index - 2]
        geom.set("size", _numbers((radius, (top - bottom) / 2)))
        geom.set("pos", _numbers((0, 0, (top + bottom) / 2)))
    return shoulder_top


def _handle(bottle: ET.Element, shoulder_top: float) -> None:
    """Keep the red carry loop and perforated collar attached to the bottle."""
    level = shoulder_top + 0.001
    ring_radius = 0.020
    for index in range(32):
        angle = math.tau * index / 32
        point = (ring_radius * math.cos(angle), ring_radius * math.sin(angle), level)
        ET.SubElement(bottle, "geom", name=f"collar_{index}", type="box", pos=_numbers(point),
                      quat=_numbers((math.cos(angle / 2), 0, 0, math.sin(angle / 2))),
                      size="0.002 0.0021 0.0011", rgba=RED, **VISUAL)
        if index % 2 == 0:
            anchor = (0.014 * math.cos(angle), 0.014 * math.sin(angle), level + 0.004)
            ET.SubElement(bottle, "geom", name=f"collar_spoke_{index}", type="capsule",
                          size="0.00145", rgba=RED,
                          fromto=_numbers(point + anchor), **VISUAL)
    span = RADIUS * 274 / 285
    drop = HEIGHT * (342 - 252) / 1084
    points = [(0, -0.020, level), (-0.006, -0.025, level),
              (-0.013, -0.027, level - drop * 0.15), (-0.036, -span, level - drop * 0.85),
              (-0.042, -span, level - drop), (-0.047, -0.034, level - drop),
              (-0.052, 0, level - drop)]
    points.extend((along, -across, height) for along, across, height in points[-2::-1])
    points = [(-across, along, height) for along, across, height in points]
    for index, (start, end) in enumerate(zip(points, points[1:])):
        ET.SubElement(bottle, "geom", name=f"handle_{index}", type="capsule",
                      fromto=_numbers(start + end), size="0.0019", mass="0", rgba=RED,
                      friction="0.65 0.001 0.0001", condim="4", group="2")


def _appearance(scene: ET.Element, output: Path, side: Path, shoulder_top: float) -> None:
    assets = scene.find("asset")
    assets.clear()
    bottle = scene.find("worldbody/body[@name='bottle']")
    cap = scene.find("worldbody/body[@name='cap']")
    with Image.open(side) as photo:
        photo.save(output / "label_source.png")
    ET.SubElement(assets, "texture", name="source", type="2d", file="label_source.png")
    ET.SubElement(assets, "material", name="print", texture="source", specular="0.08")
    profile = [(0.0001, RADIUS * 0.82), (0.004, RADIUS * 0.95), (0.014, RADIUS)]
    for height in (0.042, 0.049, 0.208, 0.23, 0.248):
        profile.extend([(height - 0.002, RADIUS), (height, RADIUS - 0.0014),
                        (height + 0.002, RADIUS)])
    profile.append((BARREL, RADIUS))
    for index in range(1, 17):
        fraction = index / 16
        radius = 0.013 + (RADIUS - 0.013) * math.cos(fraction * math.pi / 2)
        profile.append((BARREL + (shoulder_top - BARREL) * fraction, radius))
    profile.extend([(HEIGHT - 0.005, 0.0125), (HEIGHT - 0.005, 0.011),
                    (shoulder_top, 0.011)])
    _surface(output / "shell.obj", profile)
    ET.SubElement(assets, "mesh", name="pet", file="shell.obj", inertia="shell")
    ET.SubElement(bottle, "geom", name="visual_bottle_0", type="mesh", mesh="pet",
                  rgba="0.79 0.89 0.93 0.31", **VISUAL)
    low, high = (HEIGHT * (1240 - pixel) / 1084 for pixel in (1066, 614))
    _surface(output / "label.obj", [(height, RADIUS + 0.0004)
                                    for height in np.linspace(low, high, 9)], label=True)
    ET.SubElement(assets, "mesh", name="label", file="label.obj", inertia="shell")
    ET.SubElement(bottle, "geom", name="visual_bottle_1", type="mesh", mesh="label",
                  material="print", **VISUAL)
    _handle(bottle, shoulder_top)
    _surface(output / "cap.obj", [(-0.0202, 0.01525), (-0.0202, 0.0169),
                                  (0.002, 0.0169), (0.0042, 0.0158), (0.0042, 0.0001),
                                  (0.001, 0.0001), (0.001, 0.01525), (-0.0202, 0.01525)])
    ET.SubElement(assets, "mesh", name="closure", file="cap.obj", inertia="shell")
    ET.SubElement(cap, "geom", name="visual_cap_0", type="mesh", mesh="closure", rgba=RED, **VISUAL)
    for index in range(80):
        angle = math.tau * index / 80
        position = (0.0169 * math.cos(angle), 0.0169 * math.sin(angle), -0.007)
        ET.SubElement(cap, "geom", name=f"cap_rib_{index}", type="cylinder",
                      size="0.00032 0.006", pos=_numbers(position), rgba=RED, **VISUAL)


def build_reference(scene_xml: Path, side: Path, upright: Path, output: Path) -> Path:
    """Write a portable photo-derived MJCF and input provenance in a fresh directory.

    Args:
        scene_xml: The passive thread reconstruction from the 3×64 run.
        side: Original 720×1280 side-view JPEG used for label projection.
        upright: Original upright JPEG used for the handle landmarks.
        output: New asset directory.

    Returns:
        Path to the compiled and checked XML source.

    Raises:
        ValueError: Source files differ from the landmark or thread calibration.
        FileExistsError: Output directory already exists.
    """
    for path, expected in ((scene_xml, SOURCE_HASH), (side, SIDE_HASH), (upright, UPRIGHT_HASH)):
        if _digest(path) != expected:
            raise ValueError(f"Unexpected input for this photo calibration: {path}")
    scene = ET.parse(scene_xml).getroot()
    bottle = scene.find("worldbody/body[@name='bottle']")
    cap = scene.find("worldbody/body[@name='cap']")
    for body in (bottle, cap):
        for geom in body.findall("geom[@type='mesh']"):
            body.remove(geom)
    shoulder_top = _fit_body(bottle, cap)
    output.mkdir(parents=True, exist_ok=False)
    _appearance(scene, output, side, shoulder_top)
    scene.set("model", "Nongfu Spring 1.5 L photo reference")
    ET.SubElement(scene.find("visual"), "headlight", ambient="0.52 0.52 0.52",
                  diffuse="0.55 0.55 0.55", specular="0.25 0.25 0.25")
    ET.SubElement(scene.find("asset"), "texture", type="skybox", builtin="gradient",
                  rgb1="0.78 0.81 0.86", rgb2="0.91 0.90 0.86", width="256", height="1536")
    target = output / "scene.xml"
    ET.indent(scene)
    ET.ElementTree(scene).write(target, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(target))
    task = BottleUnscrewingTask(model)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if task.is_success(data) or model.nu or model.neq:
        raise ValueError("Expected a closed passive bottle and cap at reset")
    report = {
        "source_sha256": {"scene": SOURCE_HASH, "upright": UPRIGHT_HASH, "side": SIDE_HASH},
        "files": {item.name: _digest(item) for item in sorted(output.iterdir())},
        "scale_source": "estimated from side landmarks and 1.5 L cylindrical fill approximation",
        "height_m": HEIGHT, "diameter_m": 2 * RADIUS, "barrel_height_m": BARREL,
        "nominal_fill_l": 1000 * math.pi * RADIUS**2 * BARREL,
        "handle": "rigid loop, projected span 274/285 of body width and drop 90/1084 of height",
        "nominal_fill_method": "external cylindrical proxy for scaling, not measured capacity",
        "label": "side photo UV on front, estimated two-tone back",
        "dry_mass_kg": float(model.body_mass[task.bottle_id]),
        "training_ready": False,
    }
    (output / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
    return target


def main() -> None:
    """Build the anchor from the reconstruction workspace and its staged photos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    photos = args.workspace / "source/reference_images"
    print(build_reference(args.workspace / "simulation/scene.xml", photos / "01.jpg",
                          photos / "00.jpg", args.output))


if __name__ == "__main__":
    main()
