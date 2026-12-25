"""Resume the stand execution from a trusted DeepSeek and HaWoR episode."""

import argparse
from pathlib import Path

from ego2skill.tools import budget
from ego2skill.tools.contracts import handoff, state_key
from ego2skill.tools.io import file_hash, read, write

from .stage import reassess, review, run


def main() -> None:
    """Create a fresh bounded execution, or review its saved physical evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--llm-config", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--review-only", action="store_true")
    mode.add_argument("--reassess", type=Path, help="Read a trusted reviewed run; never call the model")
    options = parser.parse_args()
    if options.reassess and options.llm_config:
        parser.error("Offline reassessment does not accept a model configuration")
    source = options.episode.resolve()
    target = options.output.resolve()
    root = target / "episodes" / "000"
    context = read(source / "execution" / "context.json")
    draft = read(source / "mapping" / "program.json")
    state_key(context)
    if context["plan"] != read(source / "plan.json"):
        raise ValueError("Archived execution and planning inputs differ")
    if file_hash(context["video"]) != context["calibration_video_sha256"]:
        raise ValueError("Source video differs from the calibration input")
    provenance = dict(source=str(source), state_key=context["state_key"],
                      draft=file_hash(source / "mapping" / "program.json"),
                      plan=file_hash(source / "plan.json"), scene=file_hash(context["scene"]))
    config = read(options.llm_config) if options.llm_config else None
    if options.review_only:
        if config is None or read(target / "provenance.json") != provenance:
            raise ValueError("Review requires matching inputs and a model configuration")
        if read(root / "result.json")["stop_reason"] != "awaiting_intent_review":
            raise ValueError("No pending intent review")
    else:
        if options.reassess and read(options.reassess / "provenance.json") != provenance:
            raise ValueError("Reassessment requires matching original inputs")
        target.mkdir(parents=True, exist_ok=False)
        write(target / "provenance.json", provenance)
        write(root / "plan.json", context["plan"])
        write(root / "mapping" / "program.json", draft)
    context.pop("budget_file", None)
    context["run"] = str(target)
    if options.reassess:
        context.pop("budget_files", None)
        result = reassess(context, draft, options.reassess.resolve(), root)
    else:
        limits = target / "review_budget" if options.review_only else target
        context["budget_files"] = [budget.start(limits, calls=1, trials=6, seconds=3600)]
        if options.review_only:
            result = review(context, draft, root, config)
        else:
            result = run(context, draft, root, config)
    success = result["task_success"]
    final = handoff(context, result) if success else context
    summary = dict(stage="finished" if success else "incomplete", episodes=[result],
                   task_success=success, physics_valid=result["physics_valid"],
                   final_state=final["initial_state"], stop_reason=result["stop_reason"])
    write(target / "result.json", summary)
    print(summary["stage"], summary["stop_reason"], flush=True)


if __name__ == "__main__":
    main()
