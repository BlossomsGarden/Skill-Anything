"""Design a reproducible S2 proposal pool with a bounded DeepSeek Harness turn."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import mujoco

from ego2skill.tools import budget
from ego2skill.tools.agent import session
from ego2skill.tools.io import file_hash, read, write
from .s2 import _layout
from .s2_variants import calibrate, digest, envelope, sample, stiffness_limits


BOUNDS = {"x_mm": 24, "y_mm": 24, "z_mm": 18, "yaw_deg": 3,
          "offset_scale": 0.18, "arrival_ms": 150, "exit_ms": 240,
          "squeeze_rad": 0.003}


def request(work: Path, prompt: str) -> dict:
    """Run one isolated no-tool turn, recording the answer for offline validation."""
    work.mkdir(mode=0o700, exist_ok=False)
    settings = read(Path("config/llm.example.json"))
    settings["orchestration"].update(max_tokens=262144, requests_per_turn=1, timeout_seconds=3600)
    settings["deepseek"]["single_response"] = True
    context = dict(run=str(work.resolve()), budget_files=[budget.start(work, calls=1, seconds=3600)])
    agent = session(work, "orchestration", settings, context)
    answer = agent.ask("Do not use tools. Return JSON only. " + prompt)
    write(work / "answer.json", answer)
    return answer


def proposals(plan: dict, count: int) -> list[dict]:
    """Sample independent strata per axis; the model cannot change physics or thresholds."""
    seed = plan["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32 or not 90 <= count <= 4096:
        raise ValueError("Invalid proposal seed or count")
    rng = np.random.default_rng(seed)
    samples = {}
    for name, bound in BOUNDS.items():
        radius = plan["radii"][name]
        if type(radius) not in (float, int) or not math.isfinite(radius) or not 0 < radius <= bound:
            raise ValueError(f"Invalid radius: {name}")
        samples[name] = radius * (2 * (rng.permutation(count) + rng.random(count)) / count - 1)
    template = read(Path(__file__).with_name("s2_fold.json"))
    recipes = []
    for index in range(count):
        delta = {key: float(values[index]) for key, values in samples.items()}
        recipe = deepcopy(template)
        recipe["right_palm_m"] = [value + delta[axis] / 1000 for value, axis in
                                  zip(template["right_palm_m"], ("x_mm", "y_mm", "z_mm"), strict=True)]
        recipe["yaw_deg"] += delta["yaw_deg"]
        recipe["left_offset_m"] = [value * (1 + delta["offset_scale"]) for value in template["left_offset_m"]]
        recipe["approach_ms"][1] += round(delta["arrival_ms"])
        for slot in (2, 3):
            recipe["approach_ms"][slot] += round(delta["exit_ms"])
        recipe["thumb_squeeze_rad"] += delta["squeeze_rad"]
        recipes.append(recipe)
    return recipes


def main() -> None:
    """Create legacy recipes or seeded scene variants from an audited scene."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--scene", type=Path, help="Audited training scene for physical variants")
    parser.add_argument("--envelope", type=Path,
                        help="JSON envelope of proposed physical and visual half-widths")
    parser.add_argument("--calibrate-only", action="store_true",
                        help="Print compiled baseline and narrow bounds without requesting recipes")
    args = parser.parse_args()
    if args.calibrate_only and args.scene is None:
        parser.error("--calibrate-only requires --scene")
    if args.envelope is not None and args.scene is None:
        parser.error("--envelope requires --scene")
    template = read(Path(__file__).with_name("s2_fold.json"))
    bounds = envelope(read(args.envelope) if args.envelope else None,
                      palm_clearance_m=template["palm_clearance_m"])
    baseline = None
    scene_hash = None
    if args.scene is not None:
        scene = args.scene.resolve(strict=True)
        if not read(scene / "audit.json").get("training_physics"):
            raise ValueError("Expected audited S2 training physics")
        model = mujoco.MjModel.from_binary_path(str(scene / "scene.mjb"))
        if _layout(model) != read(scene / "layout.json"):
            raise ValueError("Scene layout does not match its audit")
        baseline = calibrate(model)
        scene_hash = file_hash(scene / "scene.mjb")
    if args.calibrate_only:
        print(json.dumps(dict(source_scene_sha256=scene_hash, baseline=baseline,
                              proposed_envelope=bounds,
                              maximum_added_hinge_stiffness_n_m_rad=stiffness_limits(
                                  baseline, bounds),
                              acceptance="unverified; pilot physics and replay required",
                              textures="not varied; source has no texture assets" if not model.ntex
                              else "not varied; existing textures are preserved"), indent=2))
        return
    args.root.mkdir(mode=0o700, exist_ok=True)
    work = args.root / "design"
    prompt = (
        f"Design a Latin hypercube proposal distribution for {100 if args.scene else 90} "
        "distinct valid bimanual laptop stand "
        "folds. Right hand supports throughout, squeezes rails then left hand folds both distal caps. "
        "One successful reference: pregrasp anchored on right palm; 43.28mm final width (limit 45), "
        "brace .1984rad (limit .2), zero forbidden contacts. Vary entire workspace translation and yaw "
        "substantially; use smaller perturbations in left approach offset scale, arrival and exit "
        "times and very small thumb squeeze changes because final width is sensitive. All axes are "
        "symmetric additive perturbations around success, scale is fractional. Fresh IK, physics, "
        "replay and intent checks required. Return seed (uint32), radii (positive numeric half widths "
        f"for ALL axes at most these bounds: {json.dumps(BOUNDS)}), rationale (one sentence)."
    )
    if (work / "answer.json").exists():
        plan = read(work / "answer.json")
    elif work.exists():
        raise RuntimeError(f"Incomplete design request; inspect before retrying: {work}")
    else:
        plan = request(work, prompt)
    output = args.root / "recipes.json"
    recipes = proposals(plan, args.count)
    variants = None
    if baseline is not None:
        cases = []
        for index, recipe in enumerate(recipes):
            variant = sample(plan["seed"], index, bounds, baseline)
            cases.append(dict(variant=variant, scenario_sha256=digest(dict(
                source_scene_sha256=scene_hash, baseline=baseline,
                recipe=recipe, variant=variant))))
        variants = dict(schema="s2_scene_variants_v2", source_scene_sha256=scene_hash,
                        baseline=baseline, envelope=bounds,
                        acceptance="proposed; each case requires physics, replay and review",
                        cases=cases)
    variant_path = args.root / "variants.json"
    if output.exists() and read(output) != recipes:
        raise ValueError(f"Existing recipes differ from the persisted plan: {output}")
    if variant_path.exists() and (variants is None or read(variant_path) != variants):
        raise ValueError(f"Existing variants differ from the calibrated scene: {variant_path}")
    if not output.exists():
        write(output, recipes)
    if variants is not None and not variant_path.exists():
        write(variant_path, variants)
    print(plan)


if __name__ == "__main__":
    main()
