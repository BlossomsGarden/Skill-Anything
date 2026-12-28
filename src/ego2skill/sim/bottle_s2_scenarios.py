"""Collect seeded S2 scene candidates across matched physical bottle families.

Each record describes a resettable passive bottle/cap state, not a robot
trajectory or a validated manipulation demonstration. No MJB is saved.
"""

from __future__ import annotations

import argparse
from colorsys import hsv_to_rgb
from dataclasses import asdict
import hashlib
import json
from math import pi
from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np

from .bottle_randomization import (
    TABLE_COLOR_LIMITS, TABLE_HEIGHT_LIMITS_M, WATER_FILL_LIMITS, XY_LIMITS_M,
    VARIANTS,
)
from .bottle import variant_path
from .bottle_s2 import BottleS2Scenario, build_bottle_s2, reset_bottle_s2
from .bottle_task import BottleUnscrewingTask


TARGET_CANDIDATES = 100
MAX_ATTEMPTS = 300
MAX_RENDERS = 5
GEOMETRY_FAMILIES = ("reconstructed", *VARIANTS)


def _write_json(path: Path, value: dict) -> None:
    """Persist an indented report with deterministic key ordering."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _source_hashes(robot_xml: Path, scene_xml: Path) -> dict[str, dict]:
    """Hash the two XML sources and their file-backed robot/object assets once."""
    files = {robot_xml, scene_xml}
    for xml_path in (robot_xml, scene_xml):
        root = ElementTree.parse(xml_path).getroot()
        compiler = root.find("compiler")
        for asset in root.findall("asset/*"):
            filename = asset.get("file")
            if not filename:
                continue
            directory = xml_path.parent
            if xml_path == robot_xml and compiler is not None:
                attribute = "meshdir" if asset.tag == "mesh" else "texturedir"
                directory = directory / compiler.get(attribute, "")
            files.add((directory / filename).resolve(strict=True))
    return {
        str(path): {"sha256": _sha256(path), "size_bytes": path.stat().st_size}
        for path in sorted(files)
    }


def _sha256(path: Path) -> str:
    """Hash a potentially large source mesh without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(value: dict) -> str:
    """Identify a JSON-compatible record independently of key insertion order."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sample_strata(seed: int, block: int, count: int) -> tuple[dict, int]:
    """Generate a fresh, independent permutation for each attempt block."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, block]))
    strata = {
        "x": _strata(rng, count, -XY_LIMITS_M[0], XY_LIMITS_M[0]),
        "y": _strata(rng, count, -XY_LIMITS_M[1], XY_LIMITS_M[1]),
        "yaw": _strata(rng, count, -pi, pi),
        "fill": _strata(rng, count, *WATER_FILL_LIMITS),
        "height": _strata(rng, count, *TABLE_HEIGHT_LIMITS_M),
        "friction": _strata(rng, count, 0.8, 1.2),
        **{name: _strata(rng, count, *TABLE_COLOR_LIMITS) for name in ("r", "g", "b")},
    }
    return strata, int(rng.integers(2))


def _strata(rng: np.random.Generator, count: int, lower: float,
            upper: float) -> np.ndarray:
    """Draw one jittered value in every interval, then shuffle the intervals."""
    return lower + (rng.permutation(count) + rng.random(count)) * (upper - lower) / count


def _color(rng: np.random.Generator, saturation: tuple[float, float],
           value: tuple[float, float], alpha: float) -> tuple[float, float, float, float]:
    """Draw a bounded, distinct tint for a visual mesh."""
    return (*hsv_to_rgb(float(rng.random()), float(rng.uniform(*saturation)),
                        float(rng.uniform(*value))), alpha)


def _scenario(rng: np.random.Generator, strata: dict[str, np.ndarray],
              index: int, texture_offset: int) -> BottleS2Scenario:
    """Combine stratified physical factors with independently sampled colors."""
    return BottleS2Scenario(
        xy_m=(float(strata["x"][index]), float(strata["y"][index])),
        yaw_rad=float(strata["yaw"][index]),
        water_fill_fraction=float(strata["fill"][index]),
        table_height_m=float(strata["height"][index]),
        table_color_rgba=(*(float(strata[name][index]) for name in ("r", "g", "b")), 1.0),
        table_texture=("plain", "checker")[(index + texture_offset) % 2],
        table_friction_scale=float(strata["friction"][index]),
        body_color_rgba=_color(rng, (0.15, 0.5), (0.65, 0.9), 0.72),
        label_color_rgba=_color(rng, (0.25, 0.75), (0.35, 0.8), 1.0),
        cap_color_rgba=_color(rng, (0.45, 0.9), (0.5, 0.95), 1.0),
    )


def _robot_contact_count(model: mujoco.MjModel, data: mujoco.MjData) -> int:
    """Count robot contact with either passive object or the fixed support."""
    object_bodies = {model.body(name).id for name in ("bottle", "cap")}
    table_id = model.geom("table").id
    count = 0
    for contact in data.contact:
        geoms = (int(contact.geom1), int(contact.geom2))
        bodies = {int(model.geom_bodyid[geom]) for geom in geoms}
        if (bodies & object_bodies or table_id in geoms) and any(
            body not in object_bodies | {0} for body in bodies
        ):
            count += 1
    return count


def _initial_state(model: mujoco.MjModel, data: mujoco.MjData,
                   task: BottleUnscrewingTask) -> dict:
    """Require a passive, force-free reset and capture its complete initial state."""
    contacts = _robot_contact_count(model, data)
    if contacts:
        raise ValueError(f"Initial robot contact count: {contacts}")
    if (data.time != 0 or not np.isfinite(data.qpos).all()
            or not np.isfinite(data.ctrl).all()
            or np.any(data.qvel) or np.any(data.qfrc_applied)
            or np.any(data.xfrc_applied) or data.warning.number.any()):
        raise ValueError("Reset contains dynamics, applied forces or invalid state")
    observation = task.observe(data)
    if observation.success:
        raise ValueError("Initial cap is already clear of the bottle")
    return {
        "time_s": float(data.time),
        "qpos": data.qpos.tolist(),
        "qvel": data.qvel.tolist(),
        "ctrl": data.ctrl.tolist(),
        "qfrc_applied": data.qfrc_applied.tolist(),
        "xfrc_applied": data.xfrc_applied.tolist(),
        "contact_count": int(data.ncon),
        "robot_contact_count": contacts,
        "cap_clearance_m": observation.clearance_m,
        "cap_success": observation.success,
        "bottle_mass_kg": float(model.body_mass[model.body("bottle").id]),
        "table_friction": model.geom_friction[model.geom("table").id].tolist(),
    }


def _render(model: mujoco.MjModel, data: mujoco.MjData, path: Path) -> dict:
    """Save and inspect real RGB pixels without advancing physics."""
    from PIL import Image

    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0.65, -0.1, 1.03)
    camera.distance = 0.8
    camera.azimuth = 135
    camera.elevation = -25
    with mujoco.Renderer(model, height=240, width=320) as renderer:
        renderer.update_scene(data, camera=camera)
        pixels = renderer.render().copy()
    if (pixels.shape != (240, 320, 3) or not np.isfinite(pixels).all()
            or int(np.ptp(pixels)) < 10):
        raise ValueError("Diagnostic render has invalid or nearly uniform RGB pixels")
    Image.fromarray(pixels).save(path)
    return {"file": path.name, "sha256": _sha256(path),
            "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
            "pixel_min": int(pixels.min()), "pixel_max": int(pixels.max()),
            "pixel_std": float(pixels.std())}


def run_campaign(robot_xml: Path, scene_xml: Path, output: Path, *,
                 seed: int = 0, count: int = TARGET_CANDIDATES,
                 max_attempts: int = MAX_ATTEMPTS, render_count: int = 0) -> dict:
    """Collect at most 100 unique, reset-validated initial scene candidates.

    Args:
        robot_xml: Existing fixed 58-drive S2 robot XML and accessible meshes.
        scene_xml: Exact reconstructed bottle/cap XML and accessible assets.
        output: New directory for the manifest, attempt log and optional images.
        seed: NumPy random seed for reproducible candidate factors.
        count: Requested candidates, between one and 100.
        max_attempts: Positive bounded reset attempts, at least ``count``.
        render_count: Optional number of diagnostic images, from zero to five.

    Returns:
        Manifest of initial-scene candidates and reset rejections. ``complete``
        means the requested number of valid resets, never task success.

    Raises:
        ValueError: Campaign bounds or source scene contract is invalid.
        FileExistsError: The output directory already exists.
    """
    if (not isinstance(seed, int) or seed < 0
            or not isinstance(count, int) or not isinstance(max_attempts, int)
            or not isinstance(render_count, int)
            or not 1 <= count <= TARGET_CANDIDATES or max_attempts < count
            or not 0 <= render_count <= min(MAX_RENDERS, count)):
        raise ValueError("Require nonnegative seed, 1..100 candidates, attempts >= count and 0..5 renders")
    robot_xml = Path(robot_xml).resolve(strict=True)
    scene_xml = Path(scene_xml).resolve(strict=True)
    model, data = build_bottle_s2(robot_xml, scene_xml=scene_xml)
    models = {"reconstructed": (model, data, BottleUnscrewingTask(model))}
    hashes = _source_hashes(robot_xml, scene_xml)
    geometry_sources = {"reconstructed": str(scene_xml)}
    for variant in VARIANTS:
        path = variant_path(variant).resolve(strict=True)
        geometry_sources[variant] = str(path)
        for asset in path.parent.iterdir():
            if asset.is_file():
                hashes[str(asset)] = {"sha256": _sha256(asset),
                                      "size_bytes": asset.stat().st_size}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    appearance_rng = np.random.default_rng(np.random.SeedSequence([seed, 1_000_000]))
    render_rng = np.random.default_rng(np.random.SeedSequence([seed, 2_000_000]))
    render_indices = set(render_rng.choice(count, size=render_count, replace=False).tolist())
    candidates = []
    fingerprints = set()
    render_pixel_hashes = set()
    attempts = 0
    strata = None
    texture_offset = 0
    with (output / "attempts.jsonl").open("w", encoding="utf-8") as log:
        while len(candidates) < count and attempts < max_attempts:
            attempts += 1
            block, slot = divmod(attempts - 1, count)
            if slot == 0:
                strata, texture_offset = _sample_strata(seed, block, count)
            geometry = GEOMETRY_FAMILIES[len(candidates) % len(GEOMETRY_FAMILIES)]
            scenario = (
                BottleS2Scenario() if not candidates else
                _scenario(appearance_rng, strata, slot, texture_offset)
            )
            factors = json.loads(json.dumps(asdict(scenario), allow_nan=False))
            factors["geometry_family"] = geometry
            physical = {name: factors[name] for name in (
                "xy_m", "yaw_rad", "water_fill_fraction", "table_height_m",
                "table_friction_scale", "geometry_family")}
            fingerprint = _json_hash(physical)
            record = {"attempt_id": attempts, "kind": "scenario_candidate",
                      "robot_demo_validated": False, "training_ready": False,
                      "geometry_source": geometry_sources[geometry],
                      "factors": factors, "factor_sha256": _json_hash(factors),
                      "physical_sha256": fingerprint}
            try:
                if fingerprint in fingerprints:
                    raise ValueError("Duplicate physical candidate factors")
                if geometry not in models:
                    variant_model, variant_data = build_bottle_s2(robot_xml, variant=geometry)
                    models[geometry] = (variant_model, variant_data,
                                        BottleUnscrewingTask(variant_model))
                model, data, task = models[geometry]
                reset_bottle_s2(model, data, scenario)
                state = _initial_state(model, data, task)
            except (ValueError, RuntimeError) as error:
                record["reset_validated"] = False
                record["rejection_reason"] = f"{type(error).__name__}: {error}"
            else:
                index = len(candidates)
                record["reset_validated"] = True
                record["candidate_id"] = index + 1
                record["initial_state"] = state
                record["initial_state_sha256"] = _json_hash(state)
                record["source_sha256"] = {
                    path: hashes[path]["sha256"] for path in
                    (str(robot_xml), geometry_sources[geometry])
                }
                if index in render_indices:
                    image_path = output / f"candidate-{index + 1:03d}.png"
                    try:
                        rendered = _render(model, data, image_path)
                        if rendered["pixel_sha256"] in render_pixel_hashes:
                            image_path.unlink()
                            raise ValueError("Diagnostic pixels duplicate another preview")
                        record["render"] = rendered
                        render_pixel_hashes.add(rendered["pixel_sha256"])
                    except Exception as error:
                        record["render_error"] = f"{type(error).__name__}: {error}"
                candidates.append(record)
                fingerprints.add(fingerprint)
            log.write(json.dumps(record, sort_keys=True) + "\n")
            log.flush()

    manifest = {
        "schema": "bottle_s2_scenario_candidates_v2",
        "kind": "scenario_candidate",
        "robot_demo_validated": False,
        "training_ready": False,
        "source": {"robot_xml": str(robot_xml), "scene_xml": str(scene_xml),
                   "geometry_sources": geometry_sources},
        "source_hashes": hashes,
        "mujoco_version": mujoco.__version__,
        "seed": seed,
        "target_count": count,
        "max_attempts": max_attempts,
        "attempts": attempts,
        "candidate_count": len(candidates),
        "anchor_included": bool(candidates and candidates[0]["factors"]["geometry_family"]
                                == "reconstructed" and
                                candidates[0]["factors"]["xy_m"] == [0.0, 0.0]),
        "geometry_counts": {
            family: sum(item["factors"]["geometry_family"] == family
                        for item in candidates)
            for family in GEOMETRY_FAMILIES
        },
        "distinct_physical_count": len(fingerprints),
        "shortfall": count - len(candidates),
        "reset_rejection_count": attempts - len(candidates),
        "complete": len(candidates) == count,
        "render_requested": render_count,
        "render_candidate_ids": sorted(index + 1 for index in render_indices),
        "render_count": sum("render" in item for item in candidates),
        "render_errors": {str(item["candidate_id"]): item["render_error"]
                          for item in candidates if "render_error" in item},
        "render_pixels_distinct": len({item["render"]["pixel_sha256"]
                                       for item in candidates if "render" in item})
                                  == sum("render" in item for item in candidates),
        "candidates": candidates,
    }
    manifest["render_complete"] = (manifest["render_count"] == render_count
                                   and manifest["render_pixels_distinct"])
    _write_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    """Run a bounded, explicitly non-demonstration S2 scene campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-xml", required=True, type=Path)
    parser.add_argument("--scene-xml", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=TARGET_CANDIDATES)
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    parser.add_argument("--render-count", type=int, default=0)
    arguments = parser.parse_args()
    result = run_campaign(arguments.robot_xml, arguments.scene_xml, arguments.output,
                          seed=arguments.seed, count=arguments.count,
                          max_attempts=arguments.max_attempts,
                          render_count=arguments.render_count)
    print(json.dumps({"candidate_count": result["candidate_count"],
                      "attempts": result["attempts"], "complete": result["complete"],
                      "render_count": result["render_count"],
                      "manifest": str(arguments.output / "manifest.json")}))
    if not result["complete"] or not result["render_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
