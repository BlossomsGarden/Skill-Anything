"""Request a bounded, reproducible stand trajectory sampling design from DeepSeek."""

import argparse
from pathlib import Path

from ego2skill.tools import budget
from ego2skill.tools.agent import checked, session
from ego2skill.tools.io import read, write


BOUNDS = {"left_deg": (16, 34), "right_deg": (42, 58), "clearance_mm": (35, 78),
          "approach_y_mm": (-25, 25), "approach_z_mm": (-20, 20)}


def validate(plan: dict) -> dict:
    """Validate numeric design ranges before they reach the IK solver."""
    if type(plan["seed"]) is not int or not 0 <= plan["seed"] < 2**32:
        raise ValueError("Invalid sampling seed")
    for name, (lower, upper) in BOUNDS.items():
        low, high = plan["ranges"][name]
        if not lower <= low < high <= upper:
            raise ValueError(f"Invalid design range: {name}")
    return plan


def main() -> None:
    """Create a fresh Harness session and save its constrained sampling plan."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(exist_ok=False)
    settings = read(Path("config/llm.example.json"))
    settings["orchestration"].update(max_tokens=65536, requests_per_turn=1)
    context = dict(run=str(root), budget_files=[budget.start(root, calls=1, trials=1, seconds=1200)])
    agent = session(root, "orchestration", settings, context)
    prompt = (
        "Design a Latin hypercube IK sampling campaign for 50 distinct successful dual KUKA iiwa7 "
        "and Sharpa demonstrations folding a laptop stand. Do not use tools. Host will run fresh "
        "MuJoCo physics, exact replay, object goals, continuous right rail support and individual "
        "intent checks; do not change acceptance. Fixed base, fixed object and grasp. Vary both "
        "elbow swivel angles throughout and left preapproach offsets fading smoothly before contact. "
        "Success center left_deg=25 right_deg=50 clearance_mm=55 approach_y_mm=0 approach_z_mm=0. "
        "Right support is sensitive; choose conservative nontrivial ranges around center, prioritizing "
        f"left diversity. Allowed bounds {BOUNDS}. Return only JSON with seed (positive 32-bit int), "
        "ranges (each of the five keys mapped to [min,max]), rationale (one sentence)."
    )
    plan = checked(agent, prompt, validate, root / "rejected.json", attempts=1)
    write(root / "plan.json", plan)
    print(plan)


if __name__ == "__main__":
    main()
