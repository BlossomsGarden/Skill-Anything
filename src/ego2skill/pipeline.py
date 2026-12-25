"""Input: video/config. Output: task episodes with world-space HaWoR drafts, unified physical refinement, and exact export."""
import argparse
import os
from pathlib import Path
import traceback
from ego2skill.tools.io import read, write
from ego2skill.tools.contracts import state_key, handoff


def run(options: argparse.Namespace) -> dict:
    """Run the selected stages in a fresh output directory.

    Args:
        options: Parsed CLI arguments, including optional diagnostic stop points.

    Returns:
        Stage-specific result. Only a finished, verified execution is a success.
    """
    from ego2skill.common.video import VideoOptions, VideoRun
    from ego2skill.reconstruction.stage import run as reconstruct
    from ego2skill.orchestration import stage as orchestration
    from ego2skill.execution import alignment
    from ego2skill.tools import budget
    from ego2skill.execution import stage as execution
    root = Path(options.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "tmp").mkdir()
    os.environ["TMPDIR"] = str(root / "tmp")
    max_trials = getattr(options, "max_trials", 0)
    context = VideoRun(VideoOptions(
        video=options.video, output=str(root), llm_config=options.llm_config, gpu_lock="",
        reuse_reconstruction=options.reuse_reconstruction, reuse_assets=options.reuse_assets,
        initial_state=options.initial_state, max_trials=max_trials,
        hand_collision=getattr(options, "hand_collision", None)))
    context.options.llm_config = str(root / "llm.json")
    config = read(context.options.llm_config)
    try:
        plan_only = getattr(options, "plan_only", False)
        if not options.reconstruct_only and not plan_only:
            from ego2skill.orchestration.tracking.hawor import require_mano
            context.status("tracking_preflight")
            require_mano()
        if getattr(options, "reuse_tracking", None):
            from ego2skill.orchestration.tracking.cache import seed_tracking
            seed_tracking(Path(options.reuse_tracking), root / "tracking" / "hawor", Path(context.video))
        reconstructed = reconstruct(context)
        assets = reconstructed["assets"]
        info = assets["source_video"]
        current = dict(video=context.video, scene=assets["scene"], initial_state=assets["initial_state"],
                       run=str(root), fps=info["fps"], duration=(info["frame_count"] - 1) / info["fps"],
                       width=info["width"], height=info["height"], camera="ego", continuation=False)
        from ego2skill.reconstruction.hand_support import supports
        current["initial_hand_support"] = supports(reconstructed["model"])
        current["model_timeout"] = getattr(options, "model_timeout", 0)
        current["hand_tracker"] = getattr(options, "hand_tracker", "hawor")
        current["state_key"] = state_key(current)
        from ego2skill.tools.camera import prepare
        current.update(prepare(current, root / "reconstruction", root / "calibration"))
        if options.reconstruct_only:
            context.status("reconstructed", assets=assets)
            result = dict(stage="reconstructed", assets=assets)
            write(root / "result.json", result)
            return result
        current["budget_files"] = [budget.start(
            root,
            getattr(options, "max_model_calls", 0),
            getattr(options, "max_total_trials", 0),
            getattr(options, "max_seconds", 0),
        )]
        context.status("planning" if plan_only else "orchestration_and_tracking")
        episodes = orchestration.run(current, root, config, plan_only=plan_only)
        if plan_only:
            result = dict(stage="planned", episode_count=len(episodes), task_success=None,
                          physics_valid=False, tracks_attached=False)
            context.status("planned", result=result)
            write(root / "result.json", result)
            return result
        results = []
        for i, episode in enumerate(episodes):
            directory = root / "episodes" / f"{i:03d}"
            episode_context = dict(
                current,
                episode_interval=episode["interval"],
                budget_files=current["budget_files"] + [budget.start(
                    directory,
                    getattr(options, "episode_model_calls", 0),
                    max_trials,
                    getattr(options, "episode_seconds", 0),
                )],
            )
            context.status("hawor_draft", episode=i)
            draft = alignment.run(episode_context, episode, directory, config)
            context.status("joint_trial", episode=i)
            if getattr(options, "stand_contact_ik", False):
                from ego2skill.execution.contact_ik import stage as contact_ik
                result = contact_ik.run(episode_context, draft, directory, config)
            else:
                result = execution.run(episode_context, episode, draft, directory, config, max_trials)
            results.append(result)
            if not result["task_success"]:
                break
            current = handoff(current, result)
        outcomes = [r["task_success"] for r in results]
        result = dict(
            stage="finished" if len(results) == len(episodes) and all(outcomes) else "incomplete",
            episodes=results, final_state=current["initial_state"],
            task_success=False if False in outcomes else (True if all(x is True for x in outcomes) else None),
            physics_valid=all(r.get("physics_valid", False) for r in results) if results else False,
            stop_reason=next((r.get("stop_reason", "failed") for r in results if not r["task_success"]), "passed"),
        )
        write(root / "result.json", result); context.status(result["stage"], result=result)
        return result
    except budget.Exhausted as exc:
        result = dict(stage="incomplete", task_success=False, episodes=locals().get("results", []), stop_reason=str(exc))
        write(root / "result.json", result); context.status("incomplete", result=result)
        return result
    except BaseException as exc:
        (root / "error.txt").write_text(traceback.format_exc())
        context.status("failed", error=str(exc))
        raise


def main() -> None:
    """Parse limits and run either the full pipeline or a diagnostic prefix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--output", required=True, help="New run directory; existing paths are rejected")
    parser.add_argument("--llm-config", required=True)
    parser.add_argument("--reuse-reconstruction")
    parser.add_argument("--reuse-assets")
    parser.add_argument("--reuse-tracking", help="Seed from a trusted run's tracking/hawor directory; revalidate before use")
    parser.add_argument("--initial-state")
    parser.add_argument("--stand-contact-ik", action="store_true",
                        help="Use the calibrated folding-stand solver after DeepSeek planning")
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--reconstruct-only", action="store_true")
    stop.add_argument("--plan-only", action="store_true",
                      help="Save the visual plan without attaching tracks, running IK or simulating")
    parser.add_argument("--hand-collision", choices=("mesh", "capsule"))
    parser.add_argument("--hand-tracker", choices=("hawor",), default="hawor")
    parser.add_argument("--max-trials", type=int, default=0, help="Physics trial limit per episode; 0 = unlimited")
    parser.add_argument("--max-model-calls", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--episode-model-calls", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--max-total-trials", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--max-seconds", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--model-timeout", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--episode-seconds", type=int, default=0, help="0 = unlimited")
    options = parser.parse_args()
    for name in ("max_trials", "max_model_calls", "episode_model_calls", "max_total_trials", "max_seconds", "model_timeout", "episode_seconds"):
        if getattr(options, name) < 0:
            parser.error(f"--{name.replace(chr(95), chr(45))} cannot be negative")
    run(options)


if __name__ == "__main__":
    main()
