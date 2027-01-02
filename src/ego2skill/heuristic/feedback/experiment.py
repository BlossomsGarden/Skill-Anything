"""Paired S2 trials for baseline and supervised feedback controllers."""

from concurrent.futures import Executor, ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, replace
from multiprocessing import get_context
from time import perf_counter

import numpy as np

from ego2skill.sim.bottle_contact_ik import ReadyPoseError, ready_pose
from ego2skill.sim.bottle_ready import ready_target
from ego2skill.sim.bottle_s2 import BottleS2Scenario, InitialRobotContact, build_bottle_s2, reset_bottle_s2
from ego2skill.sim.bottle_s2_audit import audit_episode
from ego2skill.sim.bottle_s2_diversity import sample_candidates
from ego2skill.tools.io import dump, file_hash

from .. import bottle, depth, policy
from ..program import digest
from . import control, review
from .program import Controller


def _trial(config: bottle.Experiment, candidate: policy.Program | Controller, index: int,
           scenario: BottleS2Scenario) -> dict:
    if isinstance(candidate, policy.Program):
        return bottle._trial(config, candidate, index, scenario)

    folder = config.output / candidate.name / f"{index:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    # A worker interrupted before the atomic trial commit may leave partial evidence.
    if not (folder / "trial.json").exists():
        for artifact in ("audit.json", "audit.npz", "trajectory.npz"):
            (folder / artifact).unlink(missing_ok=True)
    target = ready_target(config.seed, index)
    row = dict(index=index, program=candidate.name, ready_target=asdict(target),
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
        program, row["rule"] = candidate.geometry.select(**row["measurement"])
        row["applied_plan"] = asdict(program.plan)
        planner = policy.planning_scene(config.robot_xml, config.scene_xml, cap, table, radius,
                                        data.qpos[:58].copy())
        before = perf_counter()
        controls, states, feedback = control.execute(
            model, data, planner, config.prior, program, candidate.feedback)
        row.update(feedback=feedback, plan_and_sim_s=perf_counter() - before, steps=len(controls))
        audit = audit_episode(model, scenario, controls, states, folder, target=target)
    except (ReadyPoseError, InitialRobotContact, depth.LocalizationError, np.linalg.LinAlgError,
            RuntimeError) as error:
        row.update(failure_reasons=[type(error).__name__], detail=str(error))
    else:
        # A broken supervision contract invalidates the run, even on a failed task.
        evidence = folder / "audit.npz"
        if not isinstance(feedback, dict) or not {"turn_ms", "regrasp", "extra_turn"} <= feedback.keys():
            raise ValueError(f"Incomplete feedback record: {folder}")
        row["supervision"] = review.check(evidence, feedback, program, candidate.feedback)
        review.verify_sensors(model, scenario, controls, planner[1].body("cap").xpos, feedback)
        row["sensor_replay_passed"] = True
        if not isinstance(row["supervision"], dict):
            raise ValueError(f"Invalid supervision record: {folder}")
        for key in ("task_success", "robot_demo_validated", "replay_passed",
                    "max_replay_qpos_error", "failure_reasons"):
            row[key] = audit[key]
        row["stages"] = {name: stage["passed"] for name, stage in audit["stages"].items()}
        trajectory = folder / "trajectory.npz"
        np.savez_compressed(trajectory, controls=controls, states=states)
        row["trajectory_sha256"] = file_hash(trajectory)
        row["audit_sha256"] = file_hash(evidence)
    row["elapsed_s"] = perf_counter() - started
    row["trial_sha256"] = digest(row)
    dump(folder / "trial.json", row)
    return row


def evaluate_batch(config: bottle.Experiment, candidates: tuple[policy.Program | Controller, ...],
                   executor: Executor | None = None, *, resume: bool = False) -> tuple[list[dict], dict]:
    """Run baseline and feedback programs on the same ordered physical resets.

    Args:
        config: Simulation assets, source priors, reset seed, budget and output root.
        candidates: Host-validated programs with distinct names.
        executor: Caller-owned executor, or None to create a local process pool.
        resume: Restore verified trial commits after the host checks run identity.

    Returns:
        Scenario-major rows and V2 stage counts by name, including failed resets.

    Raises:
        FileExistsError: A trial directory already exists outside resume mode.
        ValueError: Invalid candidates, inconsistent evidence or supervision failure.
    """
    if not candidates or len({p.name for p in candidates}) != len(candidates):
        raise ValueError("Expected distinct programs")
    scenarios = sample_candidates(config.seed, config.trials)
    jobs = [(candidate, index, scenario) for index, scenario in enumerate(scenarios, 1)
            for candidate in candidates]
    pool = nullcontext(executor) if executor is not None else ProcessPoolExecutor(
        max_workers=min(config.workers, len(jobs)), mp_context=get_context("spawn"))
    with pool as workers:
        pending = []
        for candidate, index, scenario in jobs:
            folder = config.output / candidate.name / f"{index:04d}"
            if folder.exists() and not resume:
                raise FileExistsError(f"Existing trial: {folder}")
            if resume and (folder / "trial.json").exists():
                row = bottle._restore_trial(folder, candidate.name, config.seed, index, scenario)
                if (isinstance(candidate, Controller) and "audit_sha256" in row
                        and (not isinstance(row.get("supervision"), dict)
                             or row.get("sensor_replay_passed") is not True)):
                    raise ValueError(f"Missing supervision record: {folder}")
                pending.append(row)
            else:
                pending.append(workers.submit(_trial, config, candidate, index, scenario))
        rows = [item if isinstance(item, dict) else item.result() for item in pending]
    scores = {p.name: bottle._summary([row for row in rows if row["program"] == p.name])
              for p in candidates}
    return rows, scores
