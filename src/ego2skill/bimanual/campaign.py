"""Sample independently solved stand trajectories and retain original physical gates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from ego2skill.bimanual import rollout, swivel
from ego2skill.bimanual.design import BOUNDS, validate
from ego2skill.tools.io import read, write


def _candidate(job: tuple[Path, int, dict]) -> str:
    root, index, sample = job
    runs = root.parent
    destination = root / f"case-{index:04d}"
    destination.mkdir(exist_ok=False)
    write(destination / "sample.json", sample)
    teacher = runs / "stand_ik_02/episodes/000/verified/attempt_0"
    robot = runs / "stand_robot_a01"
    proposal = destination / "proposal"
    try:
        swivel.solve(runs / "stand_touch_01/dataset/episode.npz", teacher / "program.json",
                     robot, proposal, clearance=sample["clearance_mm"] / 1000, pinky_margin=0.015,
                     swivel_deg=(sample["left_deg"], sample["right_deg"]),
                     approach_yz=(sample["approach_y_mm"] / 1000, sample["approach_z_mm"] / 1000))
    except ValueError as error:
        if not str(error).startswith(("Invalid arm branch", "Unreachable wrist")):
            raise
        write(destination / "rejection.json", dict(reason=str(error)))
        return f"{index} IK rejected"
    trial = destination / "trial"
    scene = root / "shared.mjb"
    report = rollout.run(robot, teacher, proposal / "program.json", proposal / "ik.npz", trial,
                         shared_scene=scene if scene.exists() else None)
    passed = bool(report["teacher_candidate"] and report["acceptance"]["execution"] == "pass")
    result = dict(physical=passed, support_gaps=report["unsupported_samples"],
                  goals=sum(bool(item["passed"]) for item in report["goal_checks"]),
                  max_excess=float(np.max(report["limit_excess_rad"])))
    write(destination / "physics.json", result)
    return f"{index} {result}"


def main() -> None:
    """Run a bounded range from a deterministic 512-point Latin hypercube."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.start < args.stop <= 512 or not 1 <= args.workers <= 32:
        raise ValueError("Invalid candidate range or concurrency")
    plan = validate(read(args.root / "plan.json"))
    bounds = np.array([plan["ranges"][name] for name in BOUNDS])
    points = qmc.LatinHypercube(d=len(bounds), seed=plan["seed"]).random(512)
    values = qmc.scale(points, bounds[:, 0], bounds[:, 1])
    jobs = [(args.root, index, dict(zip(BOUNDS, values[index].tolist(), strict=True)))
            for index in range(args.start, args.stop)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for status in pool.map(_candidate, jobs):
            print(status, flush=True)


if __name__ == "__main__":
    main()
