"""Paired S2 program search and one-shot evaluation on independent resets."""

from concurrent.futures import Executor, ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from ego2skill.sim import (
    bottle_contact_ik, bottle_feedback, bottle_randomization, bottle_ready,
    bottle_s2, bottle_s2_audit, bottle_s2_diversity,
)
from ego2skill.sim.bottle_contact_ik import ReadyPoseError, ready_pose
from ego2skill.sim.bottle_ready import ready_target
from ego2skill.sim.bottle_s2 import BottleS2Scenario, InitialRobotContact, build_bottle_s2, reset_bottle_s2
from ego2skill.sim.bottle_s2_audit import audit_episode
from ego2skill.sim.bottle_s2_diversity import sample_candidates
from ego2skill.tools.io import array, dump, file_hash, read, write

from . import depth, policy


@dataclass(frozen=True)
class Experiment:
    """Scene paths, source priors in radians [2,22] and seeded trial budget."""

    robot_xml: Path
    scene_xml: Path
    output: Path
    prior: np.ndarray
    relaxed: np.ndarray
    seed: int
    trials: int
    workers: int


def _trial(config: Experiment, program: policy.Program, index: int, scenario: BottleS2Scenario) -> dict:
    folder = config.output / program.name / f"{index:04d}"
    folder.mkdir(parents=True)
    target = ready_target(config.seed, index)
    row = dict(index=index, program=program.name, ready_target=asdict(target),
               scenario=asdict(scenario), task_success=False, robot_demo_validated=False,
               replay_passed=False, stages={}, failure_reasons=[])
    started = perf_counter()
    try:
        model, data = build_bottle_s2(config.robot_xml, scene_xml=config.scene_xml, scenario=scenario)
        ready = ready_pose(model, config.relaxed, target)
        scenario = replace(scenario, ready_qpos_rad=ready)
        row["scenario"] = asdict(scenario)
        reset_bottle_s2(model, data, scenario)
        cap, table, radius = depth.estimate(model, data)
        row["measurement"] = dict(cap_m=cap.tolist(), table_z_m=table, radius_m=radius)
        planner = policy.planning_scene(config.robot_xml, config.scene_xml, cap, table, radius,
                                        data.qpos[:58].copy())
        before = perf_counter()
        controls, states, feedback = policy.execute(model, data, planner, config.prior, program)
        row.update(feedback=feedback, plan_and_sim_s=perf_counter() - before, steps=len(controls))
        audit = audit_episode(model, scenario, controls, states, folder, target=target)
        for key in ("task_success", "robot_demo_validated", "replay_passed",
                    "max_replay_qpos_error", "failure_reasons"):
            row[key] = audit[key]
        row["stages"] = {name: stage["passed"] for name, stage in audit["stages"].items()}
        trajectory = folder / "trajectory.npz"
        np.savez_compressed(trajectory, controls=controls, states=states)
        row["trajectory_sha256"] = file_hash(trajectory)
    except (ReadyPoseError, InitialRobotContact, depth.LocalizationError, np.linalg.LinAlgError,
            RuntimeError) as error:
        row.update(failure_reasons=[type(error).__name__], detail=str(error))
    row["elapsed_s"] = perf_counter() - started
    dump(folder / "trial.json", row)
    return row


def _summary(rows: list[dict]) -> dict:
    return dict(trials=len(rows),
                replayed=sum(row["replay_passed"] for row in rows),
                twist=sum(row["stages"].get("twist", False) for row in rows),
                lift=sum(row["stages"].get("lift", False) for row in rows),
                completed=sum(row["task_success"] for row in rows),
                strict=sum(row["robot_demo_validated"] for row in rows),
                regrasp=sum(row.get("feedback", {}).get("regrasp", False) for row in rows),
                extra_turn=sum(row.get("feedback", {}).get("extra_turn", False) for row in rows))


def _frozen(record: dict, inputs: dict, seed: int) -> policy.Program:
    if record.get("schema") != "s2_heuristic_v1" or record.get("inputs") != inputs:
        raise ValueError("Frozen program does not match the controller, video evidence or assets")
    if type(record.get("development_seed")) is not int or record["development_seed"] == seed:
        raise ValueError("Evaluation requires a different seed from development")
    for program in policy.programs():
        if asdict(program) == record["program"]:
            return program
    raise ValueError("Unknown or modified program")


def evaluate_frozen(path: Path, robot_xml: Path, scene_xml: Path, output: Path, *,
                    seed: int, trials: int, workers: int, executor: Executor | None = None) -> dict:
    """Evaluate the stored priors and program directly from a frozen export.

    Args:
        path: Development policy.json containing posture cues and fingerprints.
        robot_xml: S2 robot asset.
        scene_xml: Nominal assembled bottle asset.
        output: Fresh output folder.
        seed: Evaluation seed distinct from the development seed.
        trials: Number of new physical resets.
        workers: Maximum number of worker processes.
        executor: Optional existing executor owned by the caller.

    Returns:
        Audited evaluation counts for the single exported program.
    """
    record = read(path)
    if record.get("schema") != "s2_heuristic_v1":
        raise ValueError("Expected an S2 heuristic export")
    prior = array(record["grasp_rad"], (2, 22), "frozen grasp")
    relaxed = array(record["ready"]["relaxed_fingers_rad"], (2, 22), "frozen ready pose")
    config = Experiment(robot_xml, scene_xml, output, prior, relaxed, seed, trials, workers)
    # Match contact_prior and the pipeline's original JSON encoding byte for byte.
    write(output / "source.json", record["source"])
    write(output / "ready.json", record["ready"])
    return run_experiment(config, frozen=record, executor=executor)


def run_experiment(config: Experiment, *, search: bool = False, frozen: dict | None = None,
                   executor: Executor | None = None) -> dict:
    """Select one program across all development cases or evaluate a fixed one.

    Args:
        config: Inputs and a fresh output directory containing source and ready JSON.
        search: Compare all programs on the same sorted set of randomized resets.
        frozen: Parsed policy.json for a separate evaluation seed. With neither
            search nor frozen, run the standard controller.
        executor: Optional caller-owned pool for disjoint trial directories.

    Returns:
        Run status and counts. Completion covers all attempted cases, including
        failed localization and reset. The strict count measures validated demos.
    """
    if config.workers < 1 or config.trials < 1 or (search and frozen is not None):
        raise ValueError("Use positive workers and trials, and select search or evaluation")
    root = config.output
    inputs = dict(source_sha256=file_hash(root / "source.json"), ready_sha256=file_hash(root / "ready.json"),
                  grasp_sha256=sha256(np.asarray(config.prior, dtype="<f8").tobytes()).hexdigest(),
                  robot_xml_sha256=file_hash(config.robot_xml), mujoco=mujoco.__version__,
                  scene_xml=config.scene_xml.name,
                  scene_assets={p.name: file_hash(p) for p in sorted(config.scene_xml.parent.iterdir())
                                if p.is_file()},
                  controller_sha256={m.__name__: file_hash(m.__file__)
                                     for m in (policy, depth, bottle_contact_ik, bottle_feedback)})
    if frozen is not None:
        record = frozen
        candidates = (_frozen(record, inputs, config.seed),)
    elif search:
        candidates = policy.programs()
    else:
        candidates = policy.programs()[:1]
    scenarios = sample_candidates(config.seed, config.trials)
    jobs = [(program, index, scenario) for index, scenario in enumerate(scenarios, 1)
            for program in candidates]
    pool = nullcontext(executor) if executor is not None else ProcessPoolExecutor(
        max_workers=min(config.workers, len(jobs)), mp_context=get_context("spawn"))
    started = perf_counter()
    with pool as workers:
        futures = [workers.submit(_trial, config, *job) for job in jobs]
        rows = [future.result() for future in futures]
    scores = {p.name: _summary([row for row in rows if row["program"] == p.name]) for p in candidates}

    def rank(program: policy.Program) -> tuple[int, ...]:
        return tuple(scores[program.name][key] for key in ("strict", "completed", "lift", "twist"))

    selected = max(candidates, key=rank)
    if frozen is None:
        record = dict(schema="s2_heuristic_v1", inputs=inputs, program=asdict(selected),
                      source=read(root / "source.json"), ready=read(root / "ready.json"),
                      grasp_rad=config.prior.tolist(),
                      development_seed=config.seed)
    dump(root / "policy.json", record)
    implementation = {m.__name__: file_hash(m.__file__) for m in (
        bottle_randomization, bottle_ready, bottle_s2, bottle_s2_audit, bottle_s2_diversity)}
    implementation[__name__] = file_hash(__file__)
    dump(root / "manifest.json", dict(seed=config.seed, search=search, programs=[asdict(p) for p in candidates],
                                      evaluation_sha256=implementation,
                                      policy_sha256=file_hash(root / "policy.json"), trials=rows))
    result = dict(complete=True, training_ready=False, search=search, seed=config.seed,
                  selected=selected.name, scores=scores, elapsed_s=perf_counter() - started,
                  manifest_sha256=file_hash(root / "manifest.json"))
    dump(root / "result.json", result)
    return result
