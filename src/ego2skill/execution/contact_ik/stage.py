"""Run bounded stand refinement, official playback and independent intent review."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ego2skill.execution.program import contract
from ego2skill.tools import acceptance, physics
from ego2skill.tools.agent import checked, session
from ego2skill.tools.export import video
from ego2skill.tools.io import file_hash, read, scene, write

from .audit import audit
from .stand import Grasp, fold, solve_grasp, squeeze


def _reference(context: dict, draft: dict, grip: Grasp, preload: float, root: Path) -> dict:
    candidate = contract(context, squeeze(draft, grip, preload, 1.), draft)
    temporary = Path(context["run"]) / "tmp"
    temporary.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=temporary, prefix="rail-") as directory:
        output = Path(directory) / "reference"
        result = physics.rollout(context, candidate, output, initialize=True, fps=context["fps"])
        if not result["simulation_complete"]:
            raise RuntimeError("Right-hand reference simulation did not finish")
        with np.load(output / "trajectory.npz", allow_pickle=False) as data:
            rail = data["objects"].tolist().index("rightRail")
            clock = data["time"][::10]
            poses = data["object_poses"][::10, rail]
        write(root / "reference.json", dict(preload_rad=preload, time=clock, right_rail=poses,
                                            physics_valid=result["physics_valid"],
                                            joints=result["scene_joints"]))
    return fold(candidate, clock, poses, .011, .115, 2.38)


def review(context: dict, draft: dict, root: Path, config: dict) -> dict:
    """Ask a fresh DeepSeek session to evaluate only the verified trajectory.

    Args:
        context: Active run context and bounded model budget.
        draft: Frozen HaWoR mapping program.
        root: Episode directory with an official result and comparison video.
        config: DeepSeek harness configuration, without credentials.

    Returns:
        Official result with both mechanical and intent verdicts.
    """
    output = Path(read(root / "result.json")["output"]).resolve()
    if not output.is_relative_to((root / "verified").resolve()):
        raise ValueError("Expected a verified output inside this episode")
    report = audit(output, draft)
    if not report["passed"]:
        raise ValueError(f"Physical audit failed: {report['failures']}")
    program = contract(context, read(output / "program.json"), draft)
    criteria = draft["intent_criteria"]
    agent = session(root, "intent_review", config, context)
    work = root / "intent_review"
    answer = checked(
        agent,
        f"Independently review the attached source/simulation/oblique frames, {output}/result.json, "
        f"{output}/physical_audit.json and {output}/comparison.mp4. Check each criterion in order: "
        f"{criteria}. Check for unintended contact, drops, posture, working height and source fidelity. "
        "Distinguish simulated motion from unmodeled latching. Do not modify the execution. "
        "Return only {intent_checks:[{criterion:exact_text,verdict:pass|fail|unverified,reason:string,"
        "evidence:[absolute_existing_paths_in_this_trial]}], remaining_issues:[string]}.",
        lambda value: acceptance.review(value, criteria, output),
        work / "rejected.json", images=[output / "keyframes.jpg"],
    )
    result = _finish(program, output, answer)
    write(output / "result.json", result)
    write(root / "result.json", result)
    return result


def _finish(program: dict, output: Path, answer: dict) -> dict:
    result = acceptance.finish(program, output, answer)
    result["stop_reason"] = "passed" if result["task_success"] else "intent_review_failed"
    result["physical_audit"] = str(Path(result["output"]) / "physical_audit.json")
    return result


def reassess(context: dict, draft: dict, previous: Path, root: Path) -> dict:
    """Recompute acceptance from a trusted completed review without modifying it.

    Args:
        context: Execution inputs matching the archived provenance.
        draft: Frozen source mapping, checked against the archived episode.
        previous: Original run directory, including its reviewed evidence.
        root: Fresh episode directory for the new verdict and evidence hashes.

    Returns:
        Recalculated verdict referencing the original trajectory and final state.
    """
    episode = previous / "episodes" / "000"
    saved = read(episode / "result.json")
    output = Path(saved["output"]).resolve()
    if not output.is_relative_to((episode / "verified").resolve()):
        raise ValueError("Review does not belong to this episode")
    if (read(previous / "result.json")["episodes"] != [saved]
            or read(output / "result.json") != saved
            or read(episode / "mapping" / "program.json") != draft
            or read(episode / "plan.json") != context["plan"]):
        raise ValueError("Inconsistent archived episode")
    report = audit(output, draft)
    if not report["passed"] or report != read(output / "physical_audit.json"):
        raise ValueError(f"Physical audit failed or changed: {report['failures']}")
    program = contract(context, read(output / "program.json"), draft)
    answer = acceptance.review(saved["visual_review"], draft["intent_criteria"], output)
    files = ("scene.mjb", "trajectory.npz", "program.json")
    hashes = {path.name: file_hash(path) for path in output.iterdir() if path.is_file()}
    temporary = root.parents[1] / "tmp"
    temporary.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=temporary, prefix="acceptance-") as directory:
        work = Path(directory)
        for name in files:
            (work / name).symlink_to(output / name)
        write(work / "result.json", saved)
        result = _finish(program, work, answer)
    write(root / "evidence.json", dict(original=str(output), sha256=hashes))
    write(root / "result.json", result)
    return result


def run(context: dict, draft: dict, root: Path, config: dict | None = None) -> dict:
    """Search a bounded grasp family and export the first strictly verified motion.

    Args:
        context: New episode context with the original scene and state.
        draft: Frozen DeepSeek plan compiled with world-space HaWoR IK.
        root: Episode output directory.
        config: Optional agent configuration. Without it intent stays unverified.

    Returns:
        Official result, never successful before the independent review.
    """
    if context.get("continuation") or context["episode_interval"] != draft["interval"]:
        raise ValueError("Stand optimization requires an initial full demonstration")
    grip = solve_grasp(scene(context), draft)
    write(root / "contact_ik" / "grasp.json", dict(command=grip.command, origin=grip.origin))
    for index, preload in enumerate((.034, .036, .038)):
        work = root / "contact_ik" / f"candidate_{index}"
        proposal = _reference(context, draft, grip, preload, work)
        program = contract(context, proposal, draft)
        output = root / "verified" / f"attempt_{index}"
        result = physics.rollout(context, program, output, initialize=True, fps=context["fps"])
        result["replay"] = physics.replay(output, context=context)
        write(output / "result.json", result)
        result = acceptance.finish(program, output)
        report = audit(output, draft)
        write(output / "physical_audit.json", report)
        print(f"Stand candidate {index}: {report['failures']}", flush=True)
        if report["passed"]:
            break
    result = video(output, context["video"], context["camera"], context["width"], context["height"],
                   context=context)
    result["physical_audit"] = str(output / "physical_audit.json")
    result["stop_reason"] = "awaiting_intent_review" if report["passed"] else "contact_audit_failed"
    write(root / "result.json", result)
    if config and report["passed"]:
        return review(context, draft, root, config)
    return result
