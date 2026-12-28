"""Publish reproducible, distinct S2 fold selections before rendering or review."""

import argparse
from hashlib import sha256
from pathlib import Path

import mujoco
import numpy as np

from ego2skill.tools.io import file_hash, read, write
from .s2_variants import digest, verify
from .s2_torque import bounded_saturation


def _candidate(trial: Path, reviewed: bool, bounded: bool = False) -> bool:
    report = read(trial / "result.json")
    if (not report["teacher_candidate"] or not report["physics_valid"] or not report["replay"]["passed"]
            or report["unsupported_samples"] or report["bench_samples"] or report["forbidden_samples"]
            or (not bounded and any(report["saturation_steps"]))
            or report["support_normal_range_n"][0] <= 0.01):
        return False
    if bounded and not bounded_saturation(trial, report)["passed"]:
        return False
    if not reviewed:
        return report["acceptance"]["intent"] == "unverified"
    return (report["task_success"] and all(status == "pass" for status in report["acceptance"].values())
            and all(part["cap_loaded_states"] for part in read(trial / "tips.json").values())
            and read(trial / "review/verdict.json")["evidence_sha256"] == file_hash(trial / "evidence.json"))


def _temporal(trial: Path, model: mujoco.MjModel, positions: np.ndarray) -> dict:
    """Verify contraction throughout folding and hinge motion during loaded cap contact."""
    def joint(name: str) -> np.ndarray:
        return positions[:, int(model.joint(name).qposadr[0])]

    width = joint("leftRail_slide")
    tips = read(trial / "tips.json")
    summary = {"max_width_after_squeeze_m": float(width[2100:].max())}
    if width[0] <= 0.045 or width[2100:].max() > 0.045:
        raise ValueError(f"Frame not continuously narrow after squeeze: {trial}")
    with np.load(trial / "tip_points.npz", allow_pickle=False) as points:
        for part in ("leftArm", "rightArm"):
            angle = joint(part + "_hinge")
            loaded = (points["geom"] == tips[part]["distal_cap"]) & (points["normal_n"] > 0)
            steps = np.unique(points["step"][loaded])
            if not len(steps) or steps[0] <= 2100 or angle[:2101].max() >= 1.85 or angle[-1] < 1.85:
                raise ValueError(f"{part}: incorrect squeeze/fold order in {trial}")
            if not np.allclose(points["hinge_rad"][loaded], angle[points["step"][loaded]], atol=1e-8, rtol=0):
                raise ValueError(f"{part}: mismatched replay hinge angles in {trial}")
            motion = np.diff(angle, prepend=angle[0])[steps]
            if not np.any(motion > 0):
                raise ValueError(f"{part}: no folding motion during contact in {trial}")
            summary[part] = dict(first_cap_ms=int(steps[0]), last_cap_ms=int(steps[-1]),
                                 loaded_folding_ms=int((motion > 0).sum()),
                                 final_angle_rad=float(angle[-1]))
    return summary


def _physical_scene(trial: Path, model: mujoco.MjModel, scene_hash: str) -> str:
    """Validate a reviewed episode's scene, sample and source-bound digest."""
    audit = read(trial / "audit.json")
    evidence = read(trial / "evidence.json")
    if (evidence["scene.mjb"] != scene_hash
            or evidence["audit.json"] != file_hash(trial / "audit.json")
            or evidence["recipe.json"] != file_hash(trial / "recipe.json")
            or audit.get("scene_sha256") != scene_hash):
        raise ValueError(f"Changed physical scene evidence: {trial}")
    variant = audit["variant"]
    baseline = audit["variant_baseline"]
    verify(model, variant, baseline)
    scenario_hash = digest(dict(source_scene_sha256=audit["source_scene_sha256"],
                                baseline=baseline, recipe=read(trial / "recipe.json"),
                                variant=variant))
    if scenario_hash != audit["scenario_sha256"]:
        raise ValueError(f"Changed scenario description: {trial}")
    with np.load(trial / "trajectory.npz", allow_pickle=False) as archive:
        offset = np.asarray(variant["initial_offset_m"])
        if archive["qpos"].shape[1] != model.nq or not np.isfinite(offset).all():
            raise ValueError(f"Invalid varied initial state: {trial}")
    return scenario_hash


def main() -> None:
    """Select distinct control sequences from completed screens or reviewed path lists."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--screens", nargs="+", type=Path)
    source.add_argument("--accepted", nargs="+", type=Path)
    parser.add_argument("--count", type=int,
                        help="Default: 90 legacy controls or 100 reviewed physical episodes")
    parser.add_argument("--physical-episodes", action="store_true",
                        help="Select 100 distinct reviewed physical scenes by default")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.physical_episodes and not args.accepted:
        parser.error("--physical-episodes requires reviewed --accepted paths")
    if args.count is None:
        args.count = 100 if args.physical_episodes else 90
    if not 1 <= args.shards <= args.count:
        parser.error("Expected 1 <= shards <= count")
    if args.screens:
        trials = [Path(row["trial"]) for screen in args.screens for row in read(screen / "batch.json")["cases"]
                  if row.get("teacher_candidate")]
    else:
        trials = [Path(line) for path in args.accepted for line in path.read_text().splitlines()]
    chosen = {}
    temporal = {}
    model = None
    scene_hash = None
    scene_hashes = set()
    scenario_hashes = set()
    for trial in trials:
        trial = trial.resolve(strict=True)
        if not _candidate(trial, bool(args.accepted), args.physical_episodes):
            continue
        with np.load(trial / "trajectory.npz", allow_pickle=False) as archive:
            control_digest = sha256(archive["ctrl"].tobytes()).hexdigest()
            if args.accepted:
                evidence = read(trial / "evidence.json")
                current_scene_hash = file_hash(trial / "scene.mjb")
                if model is None or scene_hash != current_scene_hash:
                    model = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
                    scene_hash = current_scene_hash
                if (evidence["scene.mjb"] != scene_hash
                        or evidence["trajectory.npz"] != file_hash(trial / "trajectory.npz")
                        or evidence["tip_points.npz"] != file_hash(trial / "tip_points.npz")):
                    raise ValueError(f"Changed trial evidence: {trial}")
                if args.physical_episodes:
                    scenario_hash = _physical_scene(trial, model, scene_hash)
                    if (scene_hash in scene_hashes or scenario_hash in scenario_hashes
                            or control_digest in chosen):
                        continue
                    scene_hashes.add(scene_hash)
                    scenario_hashes.add(scenario_hash)
                temporal[str(trial)] = _temporal(trial, model, archive["qpos"])
        chosen.setdefault(control_digest, str(trial))
        if len(chosen) == args.count:
            break
    if len(chosen) != args.count:
        raise ValueError(f"Only {len(chosen)} distinct eligible trials, requested {args.count}")
    args.output.mkdir(mode=0o700, exist_ok=False)
    write(args.output / "controls.json", chosen)
    if args.physical_episodes:
        write(args.output / "scenarios.json", dict(
            schema="s2_accepted_physical_episodes_v1", count=len(chosen),
            episodes=[dict(trial=path, control_sha256=control_hash,
                           scene_sha256=file_hash(Path(path) / "scene.mjb"),
                           scenario_sha256=read(Path(path) / "audit.json")["scenario_sha256"])
                      for control_hash, path in chosen.items()]))
    if temporal:
        write(args.output / "temporal.json", temporal)
    paths = list(chosen.values())
    for shard in range(args.shards):
        subset = paths[shard::args.shards]
        (args.output / f"shard-{shard:02d}.txt").write_text("".join(f"{path}\n" for path in subset))
    print(f"Selected {len(paths)} distinct controls in {args.shards} shards")


if __name__ == "__main__":
    main()
