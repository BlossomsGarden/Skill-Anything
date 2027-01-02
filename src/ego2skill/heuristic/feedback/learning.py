"""Plan supervised feedback before simulation, then learn and freeze an S2 controller."""

from concurrent.futures import Executor, ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
import fcntl
from multiprocessing import get_context

from ego2skill.tools.io import dump, file_hash, read

from .. import bottle, learning, policy, proposer
from . import experiment, frozen, program, prompts, review, supervision


MAX_PLANNING_ATTEMPTS = 2


def _plan(settings: learning.Learning, source: dict) -> dict:
    root = settings.output / "planning"
    errors = []
    for number in range(1, MAX_PLANNING_ATTEMPTS + 1):
        folder = root / f"{number:03d}"
        prompt = supervision.planning_prompt(source, errors)
        answer = learning._request(folder, prompt, settings.llm_config)
        try:
            plan = supervision.validate_plan(answer)
        except ValueError as error:
            errors.append(str(error))
            plan = None
        summary = dict(accepted=plan is not None, rejected=errors[-1:] if plan is None else [],
                       answer_sha256=file_hash(folder / "answer.json"))
        learning._persist(folder / "summary.json", summary)
        if plan is not None:
            learning._persist(root / "contract.json", plan)
            return plan
    raise ValueError(f"Feedback planning exhausted its budget: {errors}")


def _compile(answer: dict, preset: policy.Program, plan: dict,
             seen: set[program.Controller]) -> tuple[list[program.Controller], list[str]]:
    if (not isinstance(answer, dict) or set(answer) != {"hypothesis", "candidates"}
            or not isinstance(answer["hypothesis"], str) or not answer["hypothesis"].strip()):
        return [], ["Expected a nonempty hypothesis and candidates"]
    specs = answer["candidates"]
    if not isinstance(specs, list) or not 1 <= len(specs) <= learning.MAX_CANDIDATES:
        return [], [f"Expected 1 to {learning.MAX_CANDIDATES} candidates"]
    candidates = []
    errors = []
    for index, spec in enumerate(specs):
        try:
            candidate = program.compile_program(preset, spec, plan)
        except ValueError as error:
            errors.append(f"candidate {index}: {error}")
            continue
        # Numeric JSON spellings such as 1 and 1.0 should share a trial budget.
        if candidate in seen:
            errors.append(f"candidate {index}: duplicate {candidate.name}")
            continue
        seen.add(candidate)
        candidates.append(candidate)
    return candidates, errors


def _develop(settings: learning.Learning, config: bottle.Experiment, preset: policy.Program,
             plan: dict, executor: Executor, resume: bool) -> tuple[dict, list[dict]]:
    history = []
    best = None
    seen = set()
    for number in range(1, settings.rounds + 1):
        folder = config.output / "rounds" / f"{number:03d}"
        prompt = prompts.proposal(preset, plan, history, best)
        answer = learning._request(folder, prompt, settings.llm_config)
        candidates, errors = _compile(answer, preset, plan, seen)
        rows, scores = [], {}
        if candidates:
            batch = replace(config, output=folder)
            rows, scores = experiment.evaluate_batch(batch, tuple(candidates), executor, resume=resume)
        manifest = dict(answer_sha256=file_hash(folder / "answer.json"),
                        programs=[c.spec() for c in candidates], scores=scores, trials=rows)
        learning._persist(folder / "manifest.json", manifest)
        evaluated = []
        for candidate in candidates:
            trials = [row for row in rows if row["program"] == candidate.name]
            passed = [row["index"] for row in trials if row["robot_demo_validated"]]
            score = scores[candidate.name]
            entry = dict(name=candidate.name, program=candidate.spec(), scores=score, passed=passed,
                         metrics=review.metrics(trials), traces=prompts.traces(trials))
            evaluated.append(entry)
            if best is None or bottle.rank(score) > bottle.rank(best["scores"]):
                best = dict(entry, round=number)
        summary = dict(round=number, rejected=errors, evaluated=evaluated,
                       selected=best["name"] if best else None)
        learning._persist(folder / "summary.json", summary)
        history.append(summary)
        if best is not None and best["scores"]["strict"] == config.trials:
            break
    if best is None:
        raise ValueError("No valid feedback program to freeze after all development rounds")
    return best, history


def _compare(settings: learning.Learning, config: bottle.Experiment, inputs: dict, initial_hash: str,
             executor: Executor, resume: bool) -> dict:
    path = config.output / "policy.json"
    winner = frozen.restore(read(path), inputs, settings.holdout_seed)
    baseline = next(preset for preset in policy.programs() if preset.name == "firm")
    holdout = replace(config, output=config.output / "holdout", seed=settings.holdout_seed,
                      trials=settings.holdout_trials)
    rows, scores = experiment.evaluate_batch(holdout, (baseline, winner), executor, resume=resume)
    metrics = review.metrics([row for row in rows if row["program"] == winner.name])
    manifest = holdout.output / "manifest.json"
    learning._persist(manifest, dict(seed=holdout.seed, scores=scores, metrics=metrics, trials=rows,
                                     policy_sha256=file_hash(path), initial_sha256=initial_hash))
    passed = {baseline.name: set(), winner.name: set()}
    for row in rows:
        if row["robot_demo_validated"]:
            passed[row["program"]].add(row["index"])
    gained = sorted(passed[winner.name] - passed[baseline.name])
    lost = sorted(passed[baseline.name] - passed[winner.name])
    return dict(seed=holdout.seed, scores=scores, metrics=metrics, gained=gained, lost=lost,
                improved=len(gained) > len(lost), manifest_sha256=file_hash(manifest))


def learn(settings: learning.Learning, *, workers: int, resume: bool = False,
          executor: Executor | None = None) -> dict:
    """Learn a supervised feedback program and compare its frozen export with firm.

    Args:
        settings: V1 source export, assets, proposal budget and paired reset counts.
            Planning has a separate two-request budget before development begins.
        workers: Maximum concurrent simulations in the shared process pool.
        resume: Recover saved responses and verified trials under the same run contract.
        executor: Optional caller-owned pool shared by development and evaluation.

    Returns:
        Development winner, paired strict gains and losses, feedback metrics and
        policy digest. The output directory also holds planning and round evidence.

    Raises:
        ValueError: Invalid budgets, changed inputs, overlapping seeds, failed
            supervision planning or no valid development program.
        FileExistsError: The requested output already exists or the run is complete.
        BlockingIOError: Another writer holds the run lock.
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
        initial_hash = file_hash(settings.initial)
        if resume and read(root / "contract.json").get("initial_sha256") != initial_hash:
            raise ValueError("Run data changed: initial policy")
        config = bottle.prepare_export(initial, settings.robot_xml, settings.scene_xml, root,
                                       seed=seed, trials=settings.trials, workers=workers)
        preset = bottle.preset(initial, bottle.fingerprints(config))
        inputs = bottle.fingerprints(config, learned=True)
        modules = (learning, proposer, supervision, prompts, review, frozen, experiment)
        harness = {module.__name__: file_hash(module.__file__) for module in modules}
        harness[__name__] = file_hash(__file__)
        contract = dict(initial_sha256=initial_hash, seed=seed, trials=settings.trials,
                        robot_meshes_sha256=inputs["robot_meshes_sha256"],
                        planning_attempts=MAX_PLANNING_ATTEMPTS, rounds=settings.rounds,
                        max_candidates=learning.MAX_CANDIDATES, holdout_seed=settings.holdout_seed,
                        holdout_trials=settings.holdout_trials, evaluation_sha256=frozen.hashes(),
                        harness_sha256=harness,
                        proposer=file_hash(settings.llm_config) if settings.llm_config else "stdio")
        learning._persist(root / "contract.json", contract)
        plan = _plan(settings, initial["source"])
        pool = nullcontext(executor) if executor is not None else ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn"))
        with pool as active:
            best, history = _develop(settings, config, preset, plan, active, resume)
            record = frozen.export(initial, inputs, plan, best, history)
            learning._persist(root / "policy.json", record)
            comparison = _compare(settings, config, inputs, initial_hash, active, resume)
        result = dict(complete=True, training_ready=False, selected=best["name"], rounds=len(history),
                      development=dict(record["development"], metrics=best["metrics"]), holdout=comparison,
                      policy_sha256=file_hash(root / "policy.json"))
        dump(root / "result.json", result)
        return result
