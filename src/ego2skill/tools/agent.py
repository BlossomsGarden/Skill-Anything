"""Create a stage workspace and a budgeted DeepSeek session."""
from pathlib import Path
import sys

from ego2skill.common.deepseek import DeepSeekSession

from .io import write


def checked(agent, prompt, validate, error_path, attempts=3, images=()):
    """Bounded correction of structured responses; preserve rejected responses."""
    failures = []
    for i in range(attempts):
        answer = agent.ask(prompt, images=images) if (i == 0 and images) else agent.ask(prompt)
        try:
            return validate(answer)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            failures.append(dict(answer=answer, error=str(exc)))
            write(error_path, failures)
            prompt = f"Correct the previous response: {exc}. Return corrected JSON."
    raise ValueError(f"Invalid response after {attempts} attempts; see {error_path}")


def _runtime_paths(context):
    """Collect external read-only inputs required by stage tools and scene assets."""
    run = Path(context["run"]).expanduser().resolve()
    paths = [run, Path(__file__).resolve().parents[2]]
    for key in ("video", "scene", "initial_state", "camera_poses",
                "multiview_evidence", "hawor_world_ref"):
        value = context.get(key)
        if value:
            paths.append(Path(value).expanduser().resolve())
    return list(dict.fromkeys(
        str(path) for path in paths if path == run or not path.is_relative_to(run)
    ))


def session(root, name, config, context, *, include_skills=False):
    """Prepare a direct stage workspace and return its budgeted model session."""
    root = Path(root).resolve()
    work = root / name
    if work.is_symlink():
        raise ValueError(f"Stage workspace must be a real directory: {work}")
    work.mkdir(parents=True, exist_ok=True)
    write(work / "context.json", context)
    guidance = ""
    if include_skills:
        from ego2skill.skill_registry import install
        guidance = install(work)
    if name == "orchestration":
        instructions = ("Use the attached contact sheet and supplied scene metadata directly. "
                        "Only inspect context.json when additional evidence is necessary.")
    else:
        instructions = "Read context.json.\n" + (Path(__file__).parents[1] / "TOOLS.md").read_text()
    (work / "AGENTS.md").write_text(
        f"Python: {sys.executable}\nAll returned paths must be absolute.\n"
        "Never edit package source, scene XML/assets, dynamics, friction, or collisions.\n"
        "Never add external forces, teleport objects, or launch other model CLIs.\n"
        + guidance + "\n" + instructions
    )
    from .budget import Session
    deepseek = dict(config["deepseek"])
    if name == "orchestration":
        overrides = config.get("orchestration", {})
        for key in ("max_tokens", "requests_per_turn", "model", "reasoning_effort", "timeout_seconds"):
            if key in overrides:
                deepseek[key] = overrides[key]
    deepseek["runtime_paths"] = _runtime_paths(context)
    deepseek["budget_files"] = context.get("budget_files", [])
    return Session(DeepSeekSession(deepseek, work, root / "sessions" / name), context)
