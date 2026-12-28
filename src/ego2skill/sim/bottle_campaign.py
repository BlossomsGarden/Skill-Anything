"""Select physically accepted bottle/cap asset probes from seeded candidates.

The four direct loads are fixture checks, not robot actions or demonstrations.
The campaign writes an audit trail even when its bounded search falls short.
"""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from . import bottle_probe
from .bottle import variant_path
from .bottle_randomization import (
    BODY_HEIGHT_SCALE_LIMITS, BODY_RADIUS_SCALE_LIMITS,
    CAP_FRICTION_LIMITS, CAP_TORQUE_LIMITS_NM, TABLE_COLOR_LIMITS,
    TABLE_HEIGHT_LIMITS_M, WATER_FILL_LIMITS, XY_LIMITS_M,
    EpisodeSample, VARIANTS, load_body_geometry, reset_episode, sample_episode,
)
from .bottle_task import BottleUnscrewingTask


TARGET_ACCEPTED = 100
VISUALIZATION_COUNT = 5
TABLE_FRICTION_SCALE_LIMITS = (0.8, 1.2)
ZERO_FILL_PROBABILITY = 0.75
GRASP_XY_REACH_M = 0.12
GRASP_Z_LIMITS_M = (0.035, 0.38)
BODY_GRASP_RADIUS_LIMITS_M = (0.018, 0.052)
CAP_GRASP_RADIUS_LIMITS_M = (0.008, 0.035)
PHYSICS_FLAGS = (
    "retention_passed", "contact_passed", "twist_passed", "stability_passed"
)


def _write_json(path: Path, value: dict) -> None:
    """Write a readable, stable JSON record."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _factor_bins(sample: EpisodeSample, table_friction_scale: float) -> dict[str, str]:
    """Name coarse coverage bands without replacing continuous factor values."""
    def band(value: float, lower: float, upper: float, count: int = 4) -> str:
        index = min(count - 1, int(count * (value - lower) / (upper - lower)))
        return str(max(0, index))

    return {
        "variant": sample.variant,
        "body_height": band(sample.body_height_scale, *BODY_HEIGHT_SCALE_LIMITS),
        "body_radius": band(sample.body_radius_scale, *BODY_RADIUS_SCALE_LIMITS),
        "x": band(sample.xy_m[0], -XY_LIMITS_M[0], XY_LIMITS_M[0]),
        "y": band(sample.xy_m[1], -XY_LIMITS_M[1], XY_LIMITS_M[1]),
        "yaw": band(sample.yaw_rad, -np.pi, np.pi),
        "fill": band(sample.water_fill_fraction, *WATER_FILL_LIMITS),
        "support_height": band(sample.table_height_m, *TABLE_HEIGHT_LIMITS_M),
        "support_color_r": band(sample.table_color_rgba[0], *TABLE_COLOR_LIMITS),
        "support_color_g": band(sample.table_color_rgba[1], *TABLE_COLOR_LIMITS),
        "support_color_b": band(sample.table_color_rgba[2], *TABLE_COLOR_LIMITS),
        "bottle_color_r": ("source" if sample.body_color_rgba is None else
                           band(sample.body_color_rgba[0], 0.0, 1.0)),
        "label_color_r": ("source" if sample.label_color_rgba is None else
                          band(sample.label_color_rgba[0], 0.0, 1.0)),
        "cap_color_r": ("source" if sample.cap_color_rgba is None else
                        band(sample.cap_color_rgba[0], 0.0, 1.0)),
        "support_texture": sample.table_texture,
        "table_friction": band(table_friction_scale, *TABLE_FRICTION_SCALE_LIMITS),
        "cap_contact_friction": band(sample.cap_friction_scale, *CAP_FRICTION_LIMITS),
        "cap_torque": band(sample.cap_torque_Nm, *CAP_TORQUE_LIMITS_NM),
    }


def _physical_key(sample: EpisodeSample, fill_mass_kg: float,
                  table_friction_scale: float) -> str:
    """Identify dynamics conditions at explicit, meaningful resolutions.

    Appearance is excluded so a tint or texture change alone cannot create a
    distinct physical probe. Texture only changes the table material image.
    """
    values = (
        sample.variant,
        round(sample.body_height_scale, 3),
        round(sample.body_radius_scale, 3),
        *(round(value, 3) for value in sample.xy_m),
        round(sample.yaw_rad, 2),
        round(fill_mass_kg, 3),
        round(sample.table_height_m, 3),
        round(table_friction_scale, 2),
        round(sample.cap_friction_scale, 2),
        round(sample.cap_torque_Nm, 4),
    )
    return json.dumps(values, separators=(",", ":"))


def _prepared_model(sample: EpisodeSample, table_friction_scale: float) -> tuple:
    """Load an unmodified asset and scale only its support geom friction.

    ``reset_episode`` changes neck/thread/lug friction but leaves table friction
    intact. A new model for every candidate prevents table scale accumulation.
    """
    model, _ = load_body_geometry(sample)
    table_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    bottle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bottle")
    if table_id < 0 or bottle_id < 0:
        raise ValueError("variant requires table geom and bottle body")
    baseline_friction = model.geom_friction[table_id].copy()
    baseline_mass = float(model.body_mass[bottle_id]) * (
        sample.body_radius_scale**2 * sample.body_height_scale
    )
    model.geom_friction[table_id] = baseline_friction * table_friction_scale
    return model, baseline_mass, baseline_friction


def _grasp_reach(model: mujoco.MjModel, sample: EpisodeSample) -> dict:
    """Check geometric hand targets before expensive contact qualification.

    These workspace bounds are conservative fixture filters, not robot IK or
    collision certification. The robot trajectory still needs its own checks.
    """
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "body")
    roof_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "roof")
    cap_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cap")
    if min(body_id, roof_id, cap_id) < 0:
        raise ValueError("grasp reach requires body, roof and cap")
    body_radius = float(model.geom_size[body_id, 0])
    cap_radius = float(model.geom_size[roof_id, 0])
    grip_z = float(model.geom_pos[body_id, 2] + sample.table_height_m)
    cap_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cap_free")
    if cap_joint < 0:
        raise ValueError("grasp reach requires cap_free")
    cap_z = float(model.qpos0[model.jnt_qposadr[cap_joint] + 2] + sample.table_height_m)
    xy_distance = float(np.hypot(*sample.xy_m))
    reasons = []
    if not BODY_GRASP_RADIUS_LIMITS_M[0] <= body_radius <= BODY_GRASP_RADIUS_LIMITS_M[1]:
        reasons.append("body_grasp_radius")
    if not CAP_GRASP_RADIUS_LIMITS_M[0] <= cap_radius <= CAP_GRASP_RADIUS_LIMITS_M[1]:
        reasons.append("cap_grasp_radius")
    if xy_distance + max(body_radius, cap_radius) > GRASP_XY_REACH_M:
        reasons.append("lateral_grasp_reach")
    if not GRASP_Z_LIMITS_M[0] <= grip_z <= GRASP_Z_LIMITS_M[1]:
        reasons.append("body_grasp_height")
    if not GRASP_Z_LIMITS_M[0] <= cap_z <= GRASP_Z_LIMITS_M[1]:
        reasons.append("cap_grasp_height")
    return {
        "body_radius_m": body_radius,
        "cap_radius_m": cap_radius,
        "body_grasp_z_m": grip_z,
        "cap_grasp_z_m": cap_z,
        "xy_distance_m": xy_distance,
        "geometrically_reachable": not reasons,
        "reasons": reasons,
    }


def _reasons(cases: dict) -> list[str]:
    """Expose each failed physical gate by load and criterion."""
    reasons = []
    for name, case in cases.items():
        reasons.extend(f"{name}.{flag}" for flag in PHYSICS_FLAGS if not case[flag])
        if not case["passed_asset_check"] and not any(
            reason.startswith(f"{name}.") for reason in reasons
        ):
            reasons.append(f"{name}.passed_asset_check")
    return reasons


def _probe_candidate(model: mujoco.MjModel, sample: EpisodeSample) -> dict:
    """Run release first, then the other direct loads if release passes."""
    task = BottleUnscrewingTask(model)
    with patch.object(bottle_probe, "_render", lambda model, data, path: None):
        cases = {"release": bottle_probe._case(
            model, task, "release", Path("."), sample
        )}
        if cases["release"]["passed_asset_check"]:
            for name in ("idle", "pull", "reverse"):
                cases[name] = bottle_probe._case(model, task, name, Path("."), sample)
                if not cases[name]["passed_asset_check"]:
                    break
    for case in cases.values():
        case["renders"] = []
        case["render_errors"] = {}
    return cases


def _asset_hashes() -> dict[str, dict[str, str]]:
    """Hash every source scene and mesh used by the matched variants."""
    return {
        variant: {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(variant_path(variant).parent.iterdir()) if path.is_file()
        }
        for variant in VARIANTS
    }


def _coverage(accepted: list[dict]) -> dict[str, dict[str, int]]:
    """Count each sampled factor band among physically accepted probes."""
    names = _factor_bins(EpisodeSample(
        variant=VARIANTS[0], xy_m=(0.0, 0.0), yaw_rad=0.0
    ), 1.0)
    return {
        name: {
            label: Counter(item["factor_bins"][name] for item in accepted)[label]
            for label in (VARIANTS if name == "variant" else
                          ("plain", "checker") if name == "support_texture" else
                          ("source", *map(str, range(4))) if name in
                          ("bottle_color_r", "label_color_r", "cap_color_r") else
                          tuple(map(str, range(4))))
        }
        for name in names
    }


def _render_selection(output: Path, accepted: list[dict], seed: int) -> list[dict]:
    """Reproduce five seeded selections and render their release endpoints."""
    if len(accepted) < VISUALIZATION_COUNT:
        return []
    selection_rng = np.random.default_rng(np.random.SeedSequence([seed, 0xB0771E]))
    indices = selection_rng.choice(len(accepted), size=VISUALIZATION_COUNT, replace=False)
    selected = []
    for index in indices:
        item = accepted[int(index)]
        sample = EpisodeSample(**item["sample"])
        directory = output / "visualizations" / f"sample-{item['probe_id']:03d}"
        directory.mkdir(parents=True)
        model, _, _ = _prepared_model(sample, item["table_friction_scale"])
        try:
            case = bottle_probe._case(
                model, BottleUnscrewingTask(model), "release", directory, sample
            )
            if not case["passed_asset_check"]:
                raise RuntimeError("release physical gate did not reproduce")
            render_errors = case["render_errors"]
            renders = [str(directory / name) for name in case["renders"]
                       if (directory / name).is_file()]
        except (RuntimeError, ValueError) as exc:
            render_errors = {"replay": f"{type(exc).__name__}: {exc}"}
            renders = []
        selected.append({
            "probe_id": item["probe_id"],
            "attempt_id": item["attempt_id"],
            "kind": "asset_probe",
            "robot_demo_validated": False,
            "training_ready": False,
            "renders": renders,
            "render_errors": render_errors,
        })
    return selected


def run_campaign(output: Path, *, seed: int = 0, max_attempts: int = 1000) -> dict:
    """Select 100 distinct passing direct-load asset probes within a fixed budget.

    Args:
        output: Fresh directory for the manifest, attempts, traces, and five
            selected visualizations. Existing directories are refused.
        seed: Nonnegative seed for candidates and independent visualization choice.
        max_attempts: Positive total candidate bound, including physical rejects.

    Returns:
        Manifest with all explicit factors, pass/fail reasons, per-variant
        quotas, factor coverage and selected visualization evidence. A shortfall
        remains a completed diagnostic run with ``complete`` false.

    Raises:
        ValueError: If the seed or bound is invalid.
        FileExistsError: If the output directory already exists.
        RuntimeError: If a source asset or model cannot be loaded or reset.
    """
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(max_attempts, int) or max_attempts <= 0:
        raise ValueError("max_attempts must be a positive integer")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    accepted = []
    fingerprints = set()
    rejection_counts = Counter()
    per_variant = Counter()
    attempts_by_variant = Counter()
    quota = TARGET_ACCEPTED // len(VARIANTS)
    if quota * len(VARIANTS) != TARGET_ACCEPTED:
        raise ValueError("target must divide evenly across variants")

    with (output / "attempts.jsonl").open("w", encoding="utf-8") as log:
        for attempt_id in range(1, max_attempts + 1):
            if len(accepted) == TARGET_ACCEPTED:
                break
            variant = next(
                VARIANTS[(attempt_id - 1 + offset) % len(VARIANTS)]
                for offset in range(len(VARIANTS))
                if per_variant[VARIANTS[(attempt_id - 1 + offset) % len(VARIANTS)]] < quota
            )
            attempts_by_variant[variant] += 1
            sample = sample_episode(rng, (variant,), body_geometry=True)
            zero_fill = bool(rng.random() < ZERO_FILL_PROBABILITY)
            if zero_fill:
                sample = replace(sample, water_fill_fraction=0.0)
            table_friction_scale = float(rng.uniform(*TABLE_FRICTION_SCALE_LIMITS))
            model, baseline_mass, baseline_friction = _prepared_model(
                sample, table_friction_scale
            )
            task = BottleUnscrewingTask(model)
            data = mujoco.MjData(model)
            reset_episode(model, data, sample)
            fill_mass_kg = float(model.body_mass[task.bottle_id]) - baseline_mass
            reach = _grasp_reach(model, sample)
            physical_key = _physical_key(sample, fill_mass_kg, table_friction_scale)
            factors = {
                **asdict(sample),
                "water_fill_mass_kg": fill_mass_kg,
                "dry_mass_kg": baseline_mass,
                "body_height_m": float(model.geom_pos[
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "body"), 2
                ] + model.geom_size[
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "body"), 1
                ]),
                "grasp_reach": reach,
                "table_friction_scale": table_friction_scale,
                "table_friction_baseline": baseline_friction.tolist(),
                "table_friction_applied": model.geom_friction[
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
                ].tolist(),
            }
            record = {
                "attempt_id": attempt_id,
                "kind": "asset_probe",
                "robot_demo_validated": False,
                "training_ready": False,
                "factors": factors,
                "fill_sampling_branch": "empty" if zero_fill else "uniform",
                "physical_key": physical_key,
                "factor_bins": _factor_bins(sample, table_friction_scale),
            }
            if not reach["geometrically_reachable"]:
                reasons = [f"grasp_reach.{reason}" for reason in reach["reasons"]]
                cases = None
            elif physical_key in fingerprints:
                reasons = ["duplicate_physical_factors"]
                cases = None
            else:
                try:
                    cases = _probe_candidate(model, sample)
                    reasons = _reasons(cases)
                except (RuntimeError, ValueError) as exc:
                    cases = None
                    reasons = [f"simulation_error.{type(exc).__name__}: {exc}"]
            record["accepted"] = not reasons
            record["rejection_reasons"] = reasons
            record["tested_loads"] = list(cases) if cases is not None else []
            if reasons:
                rejection_counts.update(reasons)
            else:
                probe_id = len(accepted) + 1
                directory = output / "accepted" / f"probe-{probe_id:03d}"
                directory.mkdir(parents=True)
                record["probe_id"] = probe_id
                record["physics_json"] = str(directory / "physics.json")
                _write_json(directory / "physics.json", {
                    **record, "mujoco_version": mujoco.__version__,
                    "physics_passed": True, "cases": cases,
                })
                accepted.append({**record, "sample": asdict(sample),
                                 "table_friction_scale": table_friction_scale})
                fingerprints.add(physical_key)
                per_variant[variant] += 1
            log.write(json.dumps(record, sort_keys=True) + "\n")
            log.flush()

    selected = _render_selection(output, accepted, seed)
    complete = len(accepted) == TARGET_ACCEPTED
    coverage = _coverage(accepted)
    visualizations_complete = (
        len(selected) == VISUALIZATION_COUNT
        and all(len(item["renders"]) == 2 and not item["render_errors"] for item in selected)
    )
    missing_coverage = {
        name: [label for label, count in counts.items() if count == 0]
        for name, counts in coverage.items()
        if name not in ("bottle_color_r", "label_color_r", "cap_color_r")
        and any(count == 0 for count in counts.values())
    }
    manifest = {
        "schema": "bottle_asset_campaign_v3",
        "kind": "asset_probe",
        "asset_basis": "five_reference_variants_not_final_reconstruction",
        "appearance_randomized": True,
        "appearance_coverage": {
            name: counts for name, counts in coverage.items()
            if name in ("bottle_color_r", "label_color_r", "cap_color_r")
        },
        "robot_demo_validated": False,
        "training_ready": False,
        "seed": seed,
        "fill_sampling": {
            "empty_probability": ZERO_FILL_PROBABILITY,
            "other_branch": "uniform over bottle_randomization.WATER_FILL_LIMITS",
        },
        "max_attempts": max_attempts,
        "attempts": sum(attempts_by_variant.values()),
        "target_accepted": TARGET_ACCEPTED,
        "accepted_count": len(accepted),
        "distinct_physical_count": len(fingerprints),
        "complete": complete,
        "visualizations_complete": visualizations_complete,
        "mujoco_version": mujoco.__version__,
        "asset_sha256": _asset_hashes(),
        "coverage": coverage,
        "missing_coverage": missing_coverage,
        "coverage_complete": not missing_coverage,
        "variant_quota": quota,
        "accepted_by_variant": {name: per_variant[name] for name in VARIANTS},
        "variant_shortfall": {name: quota - per_variant[name] for name in VARIANTS},
        "attempts_by_variant": {name: attempts_by_variant[name] for name in VARIANTS},
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "accepted": accepted,
        "selected_visualizations": selected,
    }
    _write_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    """Run the bounded campaign and signal any acceptance or render shortfall."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=1000)
    arguments = parser.parse_args()
    result = run_campaign(
        arguments.output, seed=arguments.seed, max_attempts=arguments.max_attempts
    )
    print(json.dumps({
        "accepted_count": result["accepted_count"],
        "attempts": result["attempts"],
        "complete": result["complete"],
        "visualizations_complete": result["visualizations_complete"],
        "manifest": str(arguments.output / "manifest.json"),
    }))
    if (not result["complete"] or not result["visualizations_complete"]
            or not result["coverage_complete"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
