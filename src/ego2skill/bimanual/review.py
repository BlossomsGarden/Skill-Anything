"""Review only the new fixed-base robot execution, never a floating-wrist verdict."""

import argparse
import json
from pathlib import Path

import numpy as np

from ego2skill.tools import acceptance, budget
from ego2skill.tools.agent import checked, session
from ego2skill.tools.export import video
from ego2skill.tools.io import file_hash, read, write


def _truncated(reason: dict) -> bool:
    error = reason.get("error", {})
    message = error.get("message", "")
    return reason.get("kind") == "max-tokens" or (
        reason.get("kind") == "error" and error.get("code") == "SERVER"
        and "an empty reply" in message and "cut at its length" in message
        and "the whole output spent on reasoning" in message
    )


def _continuation(work: Path, context: dict, settings: dict, max_tokens: int | None) -> Path:
    directory = work / "sessions/intent_review"
    state = read(directory / "state.json")
    previous = read(work / "intent_review/context.json")
    previous.pop("budget_files", None)
    if previous != context or any((work / name).exists() for name in ("verdict.json", "rejected.json")):
        raise ValueError("Changed review inputs or an existing decision")
    prior = [work]
    root = work / "continuation"
    if root.exists():
        if max_tokens != 65536:
            raise ValueError("A second continuation requires explicit --max-tokens 65536")
        prior.append(root)
        root = work / "continuation-65536"
    records = [json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()]
    if len(records) != len(prior):
        raise ValueError("Unexpected number of prior review turns")
    for record, folder in zip(records, prior, strict=True):
        calls = record["calls"]
        if not calls or any(call.get("status") != 200 or call.get("error") for call in calls):
            raise ValueError("Expected successful requests only")
        if read(folder / "budget.json")["used"]["calls"] != 1:
            raise ValueError("Expected one charged review per turn")
    if len(prior) == 2:
        original = read(prior[-1] / "original_context.json")
        original.pop("budget_files", None)
        if original != context:
            raise ValueError("Original review context changed")
    logs = list((directory / "home/sessions").glob("*/" + state["session_id"] + "/session.v4.jsonl"))
    if len(logs) != 1:
        raise ValueError("Missing or ambiguous original session")
    events = [json.loads(line) for line in logs[0].read_text().splitlines()]
    endings = [event["data"]["reason"] for event in events if event["type"] == "turn/end"]
    if (not events or events[-1]["type"] != "turn/end" or len(endings) != len(prior)
            or not all(_truncated(reason) for reason in endings)):
        raise ValueError("Only confirmed length-limited turns can be continued")
    root.mkdir(exist_ok=False)
    write(root / "original_context.json", read(work / "intent_review/context.json"))
    settings["deepseek"]["requests_per_turn"] = 1
    settings["deepseek"]["single_response"] = True
    return root


def review(trial: Path, episode: Path, config: Path | None = None, resume: bool = False,
           max_tokens: int | None = None, *, sheet_only: bool = False) -> None:
    """Render independent evidence, then optionally request a bounded DeepSeek review.

    Args:
        trial: New physically verified robot trial with contact replay.
        episode: Original calibrated source episode containing execution/context.json.
        config: DeepSeek configuration; omit to render only, without any model calls.
        resume: Continue a length-limited review with identical evidence and session.
        max_tokens: Explicit model output limit for this review only. A second
            continuation requires 65536 and permits one request without tools.
        sheet_only: Render calibrated keyframes instead of videos and supply the
            current trial's physical measurements directly for a single review.

    Raises:
        ValueError: Failed acceptance, stale evidence, or an existing intent verdict.
    """
    trial = trial.resolve()
    report = read(trial / "result.json")
    context = read(episode / "execution/context.json")
    program = read(trial / "program.json")
    criteria = program["intent_criteria"]
    if (not report["teacher_candidate"] or report["unsupported_samples"]
            or not report["physics_valid"] or not report["replay"]["passed"]
            or any(report["acceptance"][name] != "pass" for name in ("execution", "process", "result"))
            or report["acceptance"]["intent"] != "unverified" or report.get("visual_review")):
        raise ValueError("Expected a new physical candidate without an intent verdict")
    if (file_hash(context["video"]) != context["calibration_video_sha256"]
            or criteria != read(episode / "mapping/program.json")["intent_criteria"]):
        raise ValueError("Wrong video or changed intent criteria")
    with np.load(trial / "contacts.npz") as contacts:
        if contacts["normal_n"].shape != (report["steps"] + 1, 2, 6):
            raise ValueError("Incomplete force replay")
    context.pop("budget_file", None)
    context.pop("budget_files", None)
    context.update(run=str(trial), scene=str(trial / "scene.mjb"))
    evidence = trial / "evidence.json"
    if resume and (config is None or not evidence.is_file()):
        raise ValueError("Continuation requires the original evidence and configuration")
    files = ["scene.mjb", "program.json", "trajectory.npz", "contacts.npz", "keyframes.jpg",
             "simulation.mp4", "comparison.mp4", "time_map.json", "layout.json"]
    files.extend(["tips.json", "tip_points.npz"])
    if sheet_only:
        files = [name for name in files if name not in ("comparison.mp4", "simulation.mp4", "time_map.json")]
        files.append("train_view/images.npz")
    if not evidence.exists():
        if (trial / "keyframes.jpg").exists():
            raise FileExistsError("Partial evidence found; inspect before retrying")
        from ego2skill.bimanual.tips import localize

        if not (trial / "tips.json").exists():
            localize(trial)
        report = video(trial, context["video"], context=context, render_video=not sheet_only)
        if not report["replay"]["passed"]:
            raise ValueError("Replay failed during evidence rendering")
        write(evidence, {name: file_hash(trial / name) for name in files})
    if config is None:
        return
    if read(evidence) != {name: file_hash(trial / name) for name in files}:
        raise ValueError("Trial changed after evidence rendering")
    work = trial / "review"
    settings = read(config)
    if sheet_only:
        settings["deepseek"].update(requests_per_turn=1, single_response=True)
    if max_tokens is not None:
        if not 1 <= max_tokens <= 65536:
            raise ValueError("Review output limit must be between 1 and 65536")
        settings["deepseek"]["max_tokens"] = max_tokens
    if resume:
        root = _continuation(work, context, settings, max_tokens)
    else:
        work.mkdir(exist_ok=False)
        root = work
    context["budget_files"] = [budget.start(root, calls=1, trials=1, seconds=1800)]
    stage = "orchestration" if sheet_only else "intent_review"
    if sheet_only:
        settings["orchestration"] = {}
    agent = session(work, stage, settings, context)
    prompt = (
        f"Independently review the attached source, ego and oblique frames and the dual iiwa7/Sharpa "
        f"execution in {trial}. Read {trial}/result.json and check the trajectory and comparison.mp4 "
        f"as needed. Check each frozen criterion in order: {criteria}. Look for unintended contacts, "
        "support loss, object motion versus joint motion, pregrasp changes and differences from source. "
        f"Also inspect {trial}/tips.json and tip_points.npz for contact localization. The arm-local "
        "Z axis runs from hinge to tip. Distinguish contact on a distal cap from contact inside a hole. "
        "Do not claim latch or prop disengagement. Do not reuse older verdicts or edit any evidence. "
        "Keep each reason below 50 words and cite only the most relevant evidence files. "
    )
    if sheet_only:
        measurements = {key: report[key] for key in (
            "goal_checks", "interactions", "cooperation", "unsupported_samples", "forbidden_contacts",
            "first_contact_step", "steps", "physics_valid", "max_penetration_m")}
        prompt = (
            f"Independently judge this specific dual iiwa7/Sharpa trial. Do not call tools. "
            f"Frozen criteria in order: {criteria}. Attached keyframes.jpg columns: source, "
            "simulated ego, simulated oblique. Compare support, squeeze, contact timing, actual "
            "hinge rotation and end state. Unsupported samples count rightRail forces <=0.01 N. "
            "Tip cap contacts are not insertion. Never infer latch closure or prop disengagement. "
            f"result.json: {json.dumps(measurements)}. Left hand tip evidence tips.json: "
            f"{read(trial / 'tips.json')}. Cite absolute paths under {trial}/ using only "
            "result.json, tips.json or keyframes.jpg. Keep reasons under 35 words. "
        )
    if resume:
        prompt = (
            "The previous turn reached its output limit. Use the evidence already examined in this "
            "session. Do not call tools or repeat work. Return the complete review from the start "
            "with one short reason and one relevant path per check. Preserve uncertainties and "
            f"limitations. Trial: {trial}. Frozen criteria in order: {criteria}. "
            f"Geometry evidence from {trial}/tips.json: {read(trial / 'tips.json')}. "
        )
    answer = checked(
        agent,
        prompt + "Return only {intent_checks:[{criterion:exact_text,verdict:pass|fail|unverified,"
        "reason:string,evidence:[absolute_existing_paths_in_this_trial]}], remaining_issues:[string]}.",
        lambda value: acceptance.review(value, criteria, trial),
        work / "rejected.json", attempts=1, images=[] if resume else [trial / "keyframes.jpg"])
    write(work / "verdict.json", answer)
    if read(evidence) != {name: file_hash(trial / name) for name in files}:
        raise ValueError("Evidence changed during review")
    verdicts = [entry["verdict"] for entry in answer["intent_checks"]]
    passed = bool(verdicts) and all(item == "pass" for item in verdicts)
    report["acceptance"]["intent"] = "pass" if passed else ("fail" if "fail" in verdicts else "unverified")
    report.update(visual_review=answer, task_success=passed)
    write(trial / "result.json", report)
    print(report["acceptance"], flush=True)


def main() -> None:
    """Render locally on the development machine or request one fresh review."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-tokens", type=int)
    review(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
