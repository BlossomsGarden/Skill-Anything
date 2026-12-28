"""Screen independent S2 fold recipes with persistent per-worker MuJoCo models."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np

from ego2skill.tools.io import file_hash, read, write
from .s2 import _layout
from .s2_dynamics import simulate
from .s2_fold import _validate, load_source, plan, publish, verify_source
from .s2_variants import apply, calibrate, digest, envelope, initial_state, sample, verify


_WORKER: dict = {}


def _recipes(path: Path) -> list[dict]:
    recipes = read(path)
    template = read(Path(__file__).with_name("s2_fold.json"))
    if not isinstance(recipes, list) or not recipes:
        raise ValueError("Expected a nonempty JSON array of full S2 fold recipes")
    for index, recipe in enumerate(recipes, 1):
        if not isinstance(recipe, dict) or set(recipe) != set(template):
            raise ValueError(f"case-{index:04d}: expected exactly the s2_fold.json recipe fields")
        vectors = (("right_palm_m", 3), ("left_offset_m", 3),
                   ("ik_seed_rad", 14), ("approach_ms", 4))
        for field, length in vectors:
            values = np.asarray(recipe[field], dtype=float)
            if values.shape != (length,) or not np.isfinite(values).all():
                raise ValueError(f"case-{index:04d}: invalid {field}")
        if not isinstance(recipe["minimum_angles_rad"], dict):
            raise ValueError(f"case-{index:04d}: invalid minimum_angles_rad")
        for field in set(template) - {name for name, _ in vectors} - {"minimum_angles_rad"}:
            value = np.asarray(recipe[field], dtype=float)
            if value.shape or not np.isfinite(value):
                raise ValueError(f"case-{index:04d}: invalid {field}")
    return recipes


def _initialize(scene: Path, trial: Path, urdf: Path, variants: dict | None = None,
                control_interval_ms: int = 1) -> None:
    model = mujoco.MjModel.from_binary_path(str(scene / "scene.mjb"))
    audit = read(scene / "audit.json")
    if not audit.get("training_physics") or _layout(model) != read(scene / "layout.json"):
        raise ValueError("Expected audited S2 training scene")
    _WORKER.update(model=model, source=load_source(trial), scene=scene, trial=trial,
                   urdf=urdf, evidence=verify_source(trial), task=read(trial / "program.json"),
                   audit=audit, variants=variants, control_interval_ms=control_interval_ms)


def _run(job: tuple[int, dict, Path]) -> dict:
    index, recipe, output = job
    case = output / f"case-{index:04d}"
    case.mkdir(mode=0o700)
    variants = _WORKER["variants"]
    scenario = variants["cases"][index - 1] if variants is not None else None
    model = _WORKER["model"]
    scene = _WORKER["scene"]
    try:
        if scenario is not None:
            model = mujoco.MjModel.from_binary_path(str(scene / "scene.mjb"))
            apply(model, scenario["variant"], variants["baseline"])
        initial, targets = plan(model, _WORKER["trial"], recipe, source=_WORKER["source"])
        if scenario is not None:
            initial = initial_state(model, initial, scenario["variant"])
        interval = _WORKER["control_interval_ms"]
        rows = simulate(model, initial, targets, control_interval_ms=interval)
        rows["source_time"] = np.minimum(rows["time_s"], _WORKER["task"]["interval"][1])
        rows["program_time"] = rows["source_time"]
        report = _validate(model, rows, _WORKER["urdf"])
    except (ValueError, RuntimeError) as error:
        result = dict(case=case.name, status="rejected", reason=str(error), trial=None)
    else:
        if report["physics_valid"]:
            audit = deepcopy(_WORKER["audit"])
            audit["control_interval_ms"] = interval
            if scenario is not None:
                scene = case / "scene"
                scene.mkdir(mode=0o700)
                mujoco.mj_saveModel(model, str(scene / "scene.mjb"), None)
                loaded = mujoco.MjModel.from_binary_path(str(scene / "scene.mjb"))
                if (_layout(loaded) != _layout(model)
                        or not np.allclose(loaded.geom_friction, model.geom_friction, rtol=0, atol=1e-12)
                        or not np.allclose(loaded.dof_damping, model.dof_damping, rtol=0, atol=1e-12)
                        or not np.allclose(loaded.jnt_stiffness, model.jnt_stiffness, rtol=0, atol=1e-12)
                        or not np.allclose(loaded.geom_rgba, model.geom_rgba, rtol=0, atol=1e-7)
                        or not np.allclose(loaded.light_diffuse, model.light_diffuse, rtol=0, atol=1e-7)
                        or not np.allclose(loaded.light_specular, model.light_specular, rtol=0, atol=1e-7)
                        or not np.allclose(loaded.light_pos, model.light_pos, rtol=0, atol=1e-12)):
                    raise ValueError(f"Varied scene did not survive binary roundtrip: {case}")
                verify(loaded, scenario["variant"], variants["baseline"])
                audit = deepcopy(audit)
                audit["scenario_sha256"] = scenario["scenario_sha256"]
                audit["source_scene_sha256"] = variants["source_scene_sha256"]
                audit["scene_sha256"] = file_hash(scene / "scene.mjb")
                audit["variant_baseline"] = variants["baseline"]
                audit["variant"] = scenario["variant"]
                write(scene / "audit.json", audit)
            published = publish(model, scene, _WORKER["trial"], recipe,
                                _WORKER["urdf"], case / "trial", rows, report,
                                _WORKER["evidence"], _WORKER["task"], audit)
            result = dict(case=case.name, status="physics_passed",
                          teacher_candidate=bool(published["teacher_candidate"]),
                          trial=str((case / "trial").resolve()))
        else:
            result = dict(case=case.name, status="physics_rejected",
                          reason=dict(forbidden_samples=report["forbidden_samples"],
                                      max_penetration_m=report["max_penetration_m"],
                                      max_limit_excess_rad=float(np.max(report["limit_excess_rad"])),
                                      peak_speed_ratio=float(np.max(report["peak_speed_ratio"]))),
                          trial=None)
    if scenario is not None:
        result["scenario_sha256"] = scenario["scenario_sha256"]
        if result["status"] == "physics_passed":
            result["scene_sha256"] = audit["scene_sha256"]
    write(case / "screen.json", result)
    return result


def main() -> None:
    """Process a JSON array in input order, numbering cases from one."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "trial", "urdf", "recipes", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2,
                        help="Persistent model processes (default: 2); use 1 for sequential screening")
    parser.add_argument("--variants", type=Path, help="Seeded per-recipe scene variants from s2_design")
    parser.add_argument("--control-interval-ms", type=int, default=1,
                        help="Zero-order hold interval; use 50 for 20 Hz policy episodes")
    args = parser.parse_args()
    if args.workers < 1 or args.control_interval_ms not in (1, 50):
        parser.error("--workers must be positive and control interval must be 1 or 50 ms")
    recipes = _recipes(args.recipes)
    scene = args.scene.resolve(strict=True)
    trial = args.trial.resolve(strict=True)
    urdf = args.urdf.resolve(strict=True)
    variants = read(args.variants) if args.variants else None
    if variants is not None and args.control_interval_ms != 50:
        parser.error("Versioned physical episodes require held 20 Hz commands")
    if variants is not None:
        model = mujoco.MjModel.from_binary_path(str(scene / "scene.mjb"))
        if (variants.get("schema") != "s2_scene_variants_v2"
                or variants.get("source_scene_sha256") != file_hash(scene / "scene.mjb")
                or variants.get("baseline") != calibrate(model)
                or len(variants.get("cases", [])) != len(recipes)):
            raise ValueError("Variant manifest does not match the audited scene and recipes")
        bounds = envelope(variants.get("envelope"))
        seen_indices = set()
        for index, (recipe, case) in enumerate(zip(recipes, variants["cases"], strict=True)):
            variant = case["variant"]
            envelope(bounds, palm_clearance_m=recipe["palm_clearance_m"])
            if (variant.get("envelope") != bounds
                    or variant != sample(variant["seed"], variant["index"], bounds,
                                         variants["baseline"])
                    or variant["index"] in seen_indices
                    or case["scenario_sha256"] != digest(dict(
                    source_scene_sha256=variants["source_scene_sha256"],
                    baseline=variants["baseline"], recipe=recipe, variant=variant))):
                raise ValueError(f"Invalid scenario digest at case {index + 1}")
            seen_indices.add(variant["index"])
    output = args.output.resolve()
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    jobs = [(index, recipe, output) for index, recipe in enumerate(recipes, 1)]
    if args.workers == 1:
        _initialize(scene, trial, urdf, variants, args.control_interval_ms)
        results = [_run(job) for job in jobs]
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=context,
                                 initializer=_initialize,
                                 initargs=(scene, trial, urdf, variants, args.control_interval_ms)) as pool:
            results = list(pool.map(_run, jobs))
    summary = dict(schema="s2_fold_physics_batch_v3" if variants else "s2_fold_physics_batch_v1",
                   source_trial=str(trial),
                   acceptance="physics screening only; replay and independent review required",
                   total=len(results), physics_passed=sum(row["status"] == "physics_passed"
                                                  for row in results), cases=results)
    write(output / "batch.json", summary)
    print(f"{summary['physics_passed']}/{summary['total']} physics passed: {output / 'batch.json'}")


if __name__ == "__main__":
    main()
