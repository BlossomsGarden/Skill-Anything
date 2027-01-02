"""Learn a bounded S2 contact program offline, then run paired frozen evaluations."""

import argparse
from concurrent.futures import Executor, ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import fcntl
import json
from multiprocessing import get_context
from pathlib import Path

from ego2skill.tools.io import dump, file_hash, read

from . import bottle, policy, program, proposer, traces


MAX_CANDIDATES = 3


@dataclass(frozen=True)
class Learning:
    """Fixed run contract. The initial export determines the development seed.

    Attributes:
        initial: V1 policy.json with video-derived hand priors.
        robot_xml: Fixed 58-actuator robot asset.
        scene_xml: Nominal passive bottle asset.
        output: Dedicated run root containing all rounds and the paired evaluation.
        trials: Number of paired development resets per program.
        rounds: Maximum number of model requests, including rejected responses.
        holdout_seed: Independent reset seed used only after freezing.
        holdout_trials: Number of held-out resets per frozen program.
        llm_config: DeepSeek Harness settings, or None for a JSON-lines agent.
    """

    initial: Path
    robot_xml: Path
    scene_xml: Path
    output: Path
    trials: int
    rounds: int
    holdout_seed: int
    holdout_trials: int
    llm_config: Path | None


def _prompt(preset: policy.Program, history: list[dict], best: dict) -> str:
    evidence = dict(preset=asdict(preset), bounds=program.BOUNDS, features_m=program.FEATURES,
                    incumbent=best["program"], scores=best["scores"], trials=best["traces"])
    evidence["recent_rounds"] = history[-3:]
    return (
        "Improve one S2 two-hand unscrewing controller for all resets. Left hand stabilizes, "
        "right hand pinches, twists in strokes, lifts, carries, places and returns. "
        "Identify a failure pattern and propose up to three distinct complete programs. "
        "Return JSON only: {\"hypothesis\":\"brief physical hypothesis\","
        "\"candidates\":[{\"base\":{},\"rules\":[{\"feature\":\"cap_z_m\",\"op\":\">\","
        "\"value\":1.31,\"set\":{\"pinch_depth\":0.004}}]}]}. "
        "Each base overrides the original preset using absolute values from bounds. "
        "Optional changes to opening and min_grip are flat fields like the plan parameters. "
        "Specify rules as an array, empty or up to three. Only the FIRST matching rule "
        "overrides base. Conditions test initial depth features in metres using < or >. "
        "height_m = cap_z_m - table_z_m. Strokes must be integers, stroke_s to 1 ms. "
        "Angles are radians, squeeze and depth are metres. Higher squeeze closes tighter. "
        "min_grip adds one turn if the observed two-pad grip fraction is below it. "
        "An initial pinch under 30 ms automatically triggers one regrasp. "
        "Each trace stroke is [forward relative yaw gain rad, two-finger cap contact fraction]. "
        "Yaw, clearance and contact labels are offline diagnostics only. Maximize strict count, "
        "then completed, lift and twist. Preserve successes and avoid repeating past edits. "
        "Recent results include failed and newly regressed reset indices.\n"
        + json.dumps(evidence, allow_nan=False, separators=(",", ":"))
    )


def _persist(path: Path, value: dict) -> None:
    """Bind resumed work to the exact original inputs, including prior decisions."""
    if path.exists():
        if program.digest(read(path)) != program.digest(value):
            raise ValueError(f"Run data changed: {path}")
    else:
        dump(path, value)


def _request(folder: Path, prompt: str, config: Path | None) -> dict:
    _persist(folder / "request.json", {"prompt": prompt})
    answer = folder / "answer.json"
    if answer.exists():
        return read(answer)
    # An interrupted SDK turn has an unknown billing outcome. Never submit it twice.
    if (folder / "harness" / "submitted").exists():
        raise RuntimeError(f"Interrupted model turn. Inspect {folder} and supply answer.json to resume")
    try:
        response = proposer.propose(prompt, folder, llm_config=config)
    except ValueError as error:
        if config is not None:
            raise
        response = {"invalid_response": str(error)}
    dump(answer, response)
    return response


def _compile(answer: dict, preset: policy.Program,
             seen: set[str]) -> tuple[list[program.Controller], list[str]]:
    candidates = []
    errors = []
    if set(answer) != {"hypothesis", "candidates"} or not isinstance(answer["hypothesis"], str):
        return [], ["Expected hypothesis and candidates"]
    specs = answer["candidates"]
    if not isinstance(specs, list) or not 1 <= len(specs) <= MAX_CANDIDATES:
        return [], [f"Expected 1 to {MAX_CANDIDATES} candidates"]
    for index, spec in enumerate(specs):
        try:
            candidate = program.compile_program(preset, spec)
        except ValueError as error:
            errors.append(f"candidate {index}: {error}")
            continue
        if candidate.name in seen:
            errors.append(f"candidate {index}: duplicate {candidate.name}")
            continue
        seen.add(candidate.name)
        candidates.append(candidate)
    return candidates, errors


def _develop(settings: Learning, config: bottle.Experiment, preset: policy.Program,
             executor: Executor, resume: bool) -> tuple[dict, list[dict]]:
    best = None
    history = []
    baseline = program.compile_program(preset, dict(base={}, rules=[]))
    seen = {baseline.name}
    for number in range(settings.rounds + 1):
        folder = config.output / "rounds" / f"{number:03d}"
        if number == 0:
            candidates, errors = [baseline], []
        else:
            answer = _request(folder, _prompt(preset, history, best), settings.llm_config)
            candidates, errors = _compile(answer, preset, seen)
        summary = dict(round=number, rejected=errors, evaluated=[])
        if candidates:
            batch = replace(config, output=folder)
            rows, scores = bottle.evaluate_batch(batch, tuple(candidates), executor, resume=resume)
            _persist(folder / "manifest.json", dict(programs=[c.spec() for c in candidates],
                                                     scores=scores, trials=rows))
            previous = set(best["passed"]) if best else set()
            for candidate in candidates:
                trials = [r for r in rows if r["program"] == candidate.name]
                passed = [r["index"] for r in trials if r["robot_demo_validated"]]
                score = scores[candidate.name]
                evidence = traces.summarize(folder, trials, replace(candidate.base, name=candidate.name))
                failures = [item for item in evidence if not item["strict"]]
                summary["evaluated"].append(dict(
                    name=candidate.name, program=candidate.spec(), scores=score,
                    gained=sorted(set(passed) - previous), lost=sorted(previous - set(passed)),
                    failures=[item["index"] for item in failures], examples=failures[:2]))
                if best is None or bottle.rank(score) > bottle.rank(best["scores"]):
                    successes = [item for item in evidence if item["strict"]]
                    best = dict(name=candidate.name, program=candidate.spec(), scores=score,
                                round=number, passed=passed, traces=failures[:12] + successes[:6])
        summary["selected"] = best["name"]
        if number:
            summary["answer_sha256"] = file_hash(folder / "answer.json")
        _persist(folder / "summary.json", summary)
        history.append(summary)
        if best["scores"]["strict"] == config.trials:
            break
    return best, history


def _compare(settings: Learning, config: bottle.Experiment, initial: dict,
             executor: Executor, resume: bool) -> dict:
    """Reload both policies after selection and evaluate the same unseen resets."""
    frozen = read(config.output / "policy.json")
    baseline = bottle.frozen_program(initial, bottle.fingerprints(config), settings.holdout_seed)
    learned = bottle.frozen_program(frozen, bottle.fingerprints(config, learned=True), settings.holdout_seed)
    candidates = (baseline,) if learned.name == baseline.name else (baseline, learned)
    holdout = replace(config, output=config.output / "holdout", seed=settings.holdout_seed,
                      trials=settings.holdout_trials)
    rows, scores = bottle.evaluate_batch(holdout, candidates, executor, resume=resume)
    manifest = holdout.output / "manifest.json"
    _persist(manifest, dict(seed=holdout.seed, scores=scores, trials=rows,
                            policy_sha256=file_hash(config.output / "policy.json"),
                            initial_sha256=file_hash(settings.initial)))
    passed = {p.name: {r["index"] for r in rows if r["program"] == p.name and r["robot_demo_validated"]}
              for p in candidates}
    gained = sorted(passed[learned.name] - passed[baseline.name])
    lost = sorted(passed[baseline.name] - passed[learned.name])
    return dict(seed=holdout.seed, scores=scores, gained=gained, lost=lost,
                improved=len(gained) > len(lost), manifest_sha256=file_hash(manifest))


def learn(settings: Learning, *, workers: int, resume: bool = False,
          executor: Executor | None = None) -> dict:
    """Run bounded program synthesis and paired evaluation under one writer lock.

    Args:
        settings: Source export, assets, development budget and holdout contract.
        workers: Maximum number of concurrent CPU simulations.
        resume: Reuse completed trials and responses with an identical contract.
        executor: Optional pool owned by the caller.

    Returns:
        Winning development counts and paired holdout results, including regressions.
        Completion indicates execution status independently of strict improvement.

    Raises:
        ValueError: Invalid budget, reused development seed or changed inputs.
        FileExistsError: A fresh run would overwrite existing artifacts.
    """
    if min(workers, settings.trials, settings.rounds, settings.holdout_trials) < 1:
        raise ValueError("Expected positive trial, round and worker counts")
    initial = read(settings.initial)
    seed = initial["development_seed"]
    if settings.holdout_seed < 0 or settings.holdout_seed == seed:
        raise ValueError("Holdout requires a different seed from development")
    root = settings.output
    if resume:
        if not (root / "contract.json").is_file():
            raise ValueError("Cannot resume without a run contract")
    else:
        root.mkdir(parents=True, exist_ok=False)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "result.json").exists():
            raise FileExistsError("Learning and evaluation already completed")
        config = bottle.prepare_export(initial, settings.robot_xml, settings.scene_xml, root,
                                       seed=seed, trials=settings.trials, workers=workers)
        preset = bottle.preset(initial, bottle.fingerprints(config))
        inputs = bottle.fingerprints(config, learned=True)
        contract = dict(initial_sha256=file_hash(settings.initial), seed=seed, trials=settings.trials,
                        robot_meshes_sha256=inputs["robot_meshes_sha256"],
                        rounds=settings.rounds, holdout_seed=settings.holdout_seed,
                        holdout_trials=settings.holdout_trials, evaluation_sha256=bottle.evaluation_hashes(),
                        harness_sha256=[file_hash(path) for path in
                                        (__file__, traces.__file__, proposer.__file__)],
                        proposer=file_hash(settings.llm_config) if settings.llm_config else "stdio")
        _persist(root / "contract.json", contract)
        pool = nullcontext(executor) if executor is not None else ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn"))
        with pool as active:
            best, history = _develop(settings, config, preset, active, resume)
            record = dict(initial, schema="s2_heuristic_v2", inputs=inputs, initial_program=initial["program"],
                          program=best["program"], evaluation_sha256=contract["evaluation_sha256"],
                          development=dict(round=best["round"], scores=best["scores"],
                                           history_sha256=program.digest({"rounds": history})))
            record["policy_sha256"] = program.digest(record)
            _persist(root / "policy.json", record)
            comparison = _compare(settings, config, initial, active, resume)
        result = dict(complete=True, training_ready=False, selected=best["name"], rounds=len(history) - 1,
                      development=record["development"], holdout=comparison,
                      policy_sha256=file_hash(root / "policy.json"))
        dump(root / "result.json", result)
        return result


def main() -> None:
    """Parse command-line paths and budgets and print the final evaluation as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True, help="V1 development policy.json")
    parser.add_argument("--robot-xml", type=Path, required=True)
    parser.add_argument("--scene-xml", type=Path, default=Path(__file__).parents[1] /
                        "sim/assets/bottles/nongfu_1500/scene.xml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--holdout-seed", type=int, required=True)
    parser.add_argument("--holdout-trials", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--feedback", action="store_true",
                        help="Plan and supervise stage feedback before the first development trial")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--llm-config", type=Path, help="DeepSeek Harness configuration")
    mode.add_argument("--stdio", action="store_true", help="Exchange JSON lines with a host agent")
    args = parser.parse_args()
    options = vars(args).copy()
    for key in ("workers", "resume", "stdio", "feedback"):
        del options[key]
    learner = learn
    if args.feedback:
        from .feedback.learning import learn as learner
    result = learner(Learning(**options), workers=args.workers, resume=args.resume)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
