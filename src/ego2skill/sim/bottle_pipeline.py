"""Source RGB to shared MANO, TouchAnything, hand IK and audited S2 rollouts."""

from __future__ import annotations

import argparse
from concurrent.futures import Executor
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from ego2skill.tools.io import file_hash, read, write

from .bottle_hand_replay import render_hands, retarget_hands
from .bottle_rollouts import Collection, collect
from .bottle_s2 import build_bottle_s2
from .bottle_touch_anything import EPOCH17_SHA256, REGIONS, SIDES


def contact_prior(video: Path, phases: Path, tracks: Path, touch: Path,
                  hand_replay: Path, output: Path) -> np.ndarray:
    """Estimate two 22-joint posture priors from aligned offline contact evidence.

    Args:
        video: Source video used for both inference stages.
        phases: Source-hashed observations with regrasp intervals in source frames.
        tracks: Original sparse HaWoR NPZ.
        touch: Completed TouchAnything prediction directory for these same meshes.
        hand_replay: Canonical hand IK on the original video clock.
        output: Existing directory for weights, frame masks and provenance.

    Returns:
        Left and right finger posture priors (2, 22), in radians. Probability
        weights are offline cues, never object forces or robot sensor inputs.
    """
    annotation = read(phases)
    digest = file_hash(video)
    source = read(touch / "source.json")
    if (annotation["source_sha256"] != digest or source["video_sha256"] != digest
            or source["tracking_sha256"] != file_hash(tracks)
            or source["checkpoint_sha256"] != EPOCH17_SHA256
            or source["regions_sha256"] != file_hash(touch / "regions.npz")
            or source["predictions_sha256"] != file_hash(touch / "predictions.npz")):
        raise ValueError("Video, landmarks, annotations or TouchAnything provenance mismatch")
    turn = next(phase for phase in annotation["phases"] if phase["name"] == "cap_grasp_and_unscrewing")
    with (np.load(tracks, allow_pickle=False) as hands,
          np.load(touch / "regions.npz", allow_pickle=False) as regions,
          np.load(hand_replay, allow_pickle=False) as robot):
        times = hands["time"]
        frame = np.arange(len(times))
        if (hands["video_sha256"].item() != digest or tuple(hands["sides"]) != SIDES
                or tuple(regions["hand_order"]) != SIDES or tuple(regions["region_names"]) != REGIONS
                or not np.array_equal(frame, hands["frame_id"])
                or not np.array_equal(frame, regions["frame_index"])
                or not np.allclose(times, regions["time_s"], atol=1e-6, rtol=0)
                or not np.allclose(times, frame / float(regions["fps"]), atol=1e-6, rtol=0)):
            raise ValueError("Inconsistent frame clock or left/right ordering")
        start, end = turn["seconds"]
        stable = (times >= start) & (times <= end)
        for first, last in turn["regrasp_frame_intervals"]:
            stable &= (frame < first) | (frame > last)
        in_frame = hands["in_frame"]
        usable = hands["usable"]
        if (in_frame.shape != (len(frame), 2, 21) or usable.shape != in_frame.shape
                or in_frame.dtype != np.bool_ or usable.dtype != np.bool_ or np.any(usable & ~in_frame)):
            raise ValueError("Invalid in-frame or usable joint mask")
        for key, mask in (("in_frame", in_frame), ("usable", usable)):
            if key in robot and not np.array_equal(mask, robot[key]):
                raise ValueError(f"Hand IK and source disagree on {key}")
        valid = hands["valid"] & hands["detected"] & ~hands["low_confidence"] & robot["valid"]
        valid &= stable[:, None] & (usable.sum(axis=2) >= 5)
        valid &= in_frame.sum(axis=2) >= 11
        posture = robot["finger_rad"]
        if posture.shape != (len(times), 2, 22) or not np.isfinite(posture[valid]).all():
            raise ValueError("Invalid 22-joint retargeting on observation clock")
        coverage = regions["human_region_valid"]
        probability = regions["human_max_probability"]
        if coverage.shape != (len(times), 2, 6) or probability.shape != coverage.shape:
            raise ValueError("Expected two hands and six palmar regions per source frame")
        valid[:, 1] &= coverage[:, 1, :2].all(axis=1)
        score = np.where(coverage, probability, 0.0)
        if not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
            raise ValueError("Invalid visual contact estimate")
        weights = np.column_stack((score[:, 0].max(axis=1), score[:, 1, :2].mean(axis=1)))
        weights = np.where(valid, weights * hands["confidence"], 0.0)
        if np.any((weights > 0).sum(axis=0) < 5) or not np.isfinite(weights).all():
            raise ValueError("Insufficient observed grasp evidence; cannot initialize contact IK")
        weights /= weights.sum(axis=0)
        prior = (np.where(valid[..., None], posture, 0) * weights[..., None]).sum(axis=0)
    np.savez_compressed(output / "grasp_prior.npz", finger_rad=prior, source_time_s=times,
                        observed=valid, weight=weights, in_frame_count=in_frame.sum(axis=2),
                        usable_count=usable.sum(axis=2))
    write(output / "source.json", dict(
        video_sha256=digest, annotations_sha256=file_hash(phases), tracks_sha256=file_hash(tracks),
        touch_source_sha256=file_hash(touch / "source.json"), replay_sha256=file_hash(hand_replay),
        frames=len(frame), weighted_grasp_frames=(weights > 0).sum(axis=0),
        source_regrasps=turn["regrasp_frame_intervals"], source_grasp_seconds=[start, end],
        semantics="Offline posture regularization, not measured force or framewise human control.",
    ))
    return prior


def relaxed_fingers(tracks: Path, replay: Path) -> tuple[np.ndarray, np.ndarray]:
    """Use both observed hands in the final half-second, not the missing opening hand.

    Returns:
        Median joint angles [2,22] in radians and supporting source frame IDs.
        Require a common directly observed interval for both hands.
    """
    with np.load(tracks, allow_pickle=False) as source, np.load(replay, allow_pickle=False) as robot:
        times = source["time"]
        valid = source["valid"] & source["detected"] & ~source["low_confidence"] & robot["valid"]
        valid &= (source["in_frame"].sum(axis=2) >= 16) & (source["usable"].sum(axis=2) >= 5)
        frames = np.flatnonzero(valid.all(axis=1) & (times > times[-1] - 0.5))
        if len(frames) < 5:
            raise ValueError("Missing simultaneous endpoint observations for ready pose")
        return np.median(robot["finger_rad"][frames], axis=0), frames


def _perception(args: argparse.Namespace, root: Path) -> tuple[Path, Path]:
    tracks = args.tracks
    touch = args.touch
    if tracks is None or touch is None:
        python = os.environ["HAWOR_NATIVE_PYTHON"]
    if tracks is None:
        from ego2skill.orchestration.tracking.hawor import prepare_video

        if not args.intrinsics:
            raise ValueError("Supply per-frame intrinsics or an existing hand track archive")
        with TemporaryDirectory(dir=root / "tmp", prefix="frames-") as scratch:
            prepared = prepare_video(args.video, scratch, intrinsics=np.load(args.intrinsics, allow_pickle=False))
            subprocess.run([python, "-m", "ego2skill.sim.bottle_hand_tracks",
                            "--input", str(prepared), "--output", str(root / "tracks")], check=True)
        tracks = root / "tracks" / "hand_tracks.npz"
    if touch is None:
        if not args.touch_repo:
            raise ValueError("Supply the TouchAnything checkout or a validated prediction directory")
        touch = root / "touch"
        subprocess.run([python, "-m", "ego2skill.sim.bottle_touch_anything",
                        "--video", str(args.video), "--tracking", str(tracks),
                        "--repo", str(args.touch_repo), "--output", str(touch),
                        "--device", args.device], check=True)
    return tracks, touch


def run(args: argparse.Namespace, *, executor: Executor | None = None) -> dict:
    """Run source-linked collection or heuristic evaluation with an optional executor."""
    heuristic = getattr(args, "heuristic", False)
    if heuristic and args.resume:
        raise ValueError("Heuristic trials require a fresh output directory")
    if not heuristic and any(getattr(args, key, None) is not None for key in ("trials", "policy")):
        raise ValueError("--trials and --policy require --heuristic")
    if not heuristic and getattr(args, "search", False):
        raise ValueError("--search requires --heuristic")
    policy = getattr(args, "policy", None)
    if policy is None and (args.video is None or args.phases is None):
        raise ValueError("Supply --video and --phases or a frozen --heuristic --policy")
    if policy is not None and any(getattr(args, key, None) is not None for key in (
            "video", "phases", "tracks", "touch", "hands", "intrinsics", "touch_repo")):
        raise ValueError("Frozen evaluation uses the embedded video priors. Omit source inputs.")
    trials = getattr(args, "trials", None)
    if trials is None:
        trials = 1
    if heuristic and (trials < 1 or args.workers < 1 or args.seed < 0):
        raise ValueError("Expected positive trials and workers and a nonnegative seed")
    root = args.output.resolve()
    if args.resume:
        if (root / "result.json").is_file() and read(root / "result.json")["complete"]:
            raise FileExistsError(f"Collection already completed: {root}")
        if not (root / "episodes" / "manifest.json").is_file():
            raise ValueError("Resume requires the original episode manifest")
        args.tracks = args.tracks or root / "tracks" / "hand_tracks.npz"
        args.touch = args.touch or root / "touch"
        args.hands = args.hands or root
    else:
        root.mkdir(parents=True, exist_ok=False)
    (root / "tmp").mkdir(exist_ok=args.resume)
    if policy is not None:
        if read(policy).get("schema") == "s2_heuristic_v3":
            from ego2skill.heuristic.feedback.frozen import evaluate_frozen
        else:
            from ego2skill.heuristic.bottle import evaluate_frozen

        return evaluate_frozen(policy, args.robot_xml, args.scene_xml, root, seed=args.seed,
                               trials=trials, workers=args.workers, executor=executor)
    tracks, touch = _perception(args, root)
    if args.hands:
        cached = read(args.hands / "summary.json")
        replay = args.hands / "hand_replay.npz"
        if (cached["tracking_sha256"] != file_hash(tracks)
                or cached["robot_xml_sha256"] != file_hash(args.robot_xml)
                or cached["replay_sha256"] != file_hash(replay)):
            raise ValueError("Cached hand IK does not match the video tracks or robot")
    else:
        model, data = build_bottle_s2(args.robot_xml, scene_xml=args.scene_xml)
        retarget_hands(model, tracks, root)
        render_hands(model, tracks, root)
        del model, data
        replay = root / "hand_replay.npz"
        write(root / "summary.json", dict(tracking_sha256=file_hash(tracks),
                                          robot_xml_sha256=file_hash(args.robot_xml),
                                          replay_sha256=file_hash(replay)))
    if args.resume:
        with TemporaryDirectory(dir=root / "tmp", prefix="check-source-") as scratch:
            checked = Path(scratch)
            prior = contact_prior(args.video, args.phases, tracks, touch, replay, checked)
            if read(checked / "source.json") != read(root / "source.json"):
                raise ValueError("Source evidence changed since collection began")
            with np.load(checked / "grasp_prior.npz") as new, np.load(root / "grasp_prior.npz") as old:
                for key in ("finger_rad", "weight", "observed", "source_time_s"):
                    if not np.array_equal(new[key], old[key]):
                        raise ValueError(f"Grasp prior mismatch: {key}")
    else:
        prior = contact_prior(args.video, args.phases, tracks, touch, replay, root)
    relaxed, frames = relaxed_fingers(tracks, replay)
    evidence = dict(source_frames=frames.tolist(), relaxed_fingers_rad=relaxed.tolist(),
                    replay_sha256=file_hash(replay), pose_source="episodes/manifest.json")
    if heuristic:
        from ego2skill.heuristic.bottle import Experiment, run_experiment

        evidence["pose_source"] = "manifest.json"
        write(root / "ready.json", evidence)
        config = Experiment(args.robot_xml, args.scene_xml, root, prior, relaxed,
                            args.seed, trials, args.workers)
        return run_experiment(config, search=getattr(args, "search", False), executor=executor)
    if args.resume:
        if read(root / "ready.json") != evidence:
            raise ValueError("Cannot resume with different source evidence or a shared ready pose")
    else:
        write(root / "ready.json", evidence)
    model, _ = build_bottle_s2(args.robot_xml, scene_xml=args.scene_xml)
    config = Collection(args.robot_xml, args.scene_xml, root / "episodes", prior,
                        args.seed, args.workers, args.max_batches, args.resume,
                        enriched=getattr(args, "enriched", False))
    result = collect(config, model=model, relaxed=relaxed, executor=executor)
    write(root / "result.json", dict(
        complete=result["complete"], training_ready=False, accepted=len(result["accepted"]),
        source_sha256=file_hash(root / "source.json"),
        manifest_sha256=file_hash(root / "episodes" / "manifest.json"),
    ))
    return result


def main(*, executor: Executor | None = None) -> None:
    """Run the collection CLI, optionally dispatching rollouts to a shared executor."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="Source video, required unless loading a frozen policy")
    parser.add_argument("--robot-xml", required=True, type=Path)
    parser.add_argument("--scene-xml", type=Path, default=Path(__file__).parent / "assets/bottles/nongfu_1500/scene.xml")
    parser.add_argument("--phases", type=Path, help="Source annotations, required unless loading a frozen policy")
    parser.add_argument("--intrinsics", type=Path)
    parser.add_argument("--tracks", type=Path)
    parser.add_argument("--hands", type=Path, help="Reuse a hash-linked hand IK result directory")
    parser.add_argument("--touch", type=Path)
    parser.add_argument("--touch-repo", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=41)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--heuristic", action="store_true",
                       help="Run the depth and fingertip controller directly in S2 simulation")
    program = parser.add_mutually_exclusive_group()
    program.add_argument("--search", action="store_true",
                         help="Compare programs on paired development resets and write policy.json")
    program.add_argument("--policy", type=Path, help="Evaluate a frozen heuristic policy.json on a new seed")
    parser.add_argument("--trials", type=int, help="Randomized scenes per heuristic program (default 1)")
    modes.add_argument("--enriched", action="store_true",
                        help="Require replayed pinch recovery, varied plans and difficult scenes")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Resume a stopped collection with the same inputs")
    args = parser.parse_args()
    result = run(args, executor=executor)
    if args.heuristic:
        print(result["selected"], result["scores"])
    elif not result["complete"]:
        raise SystemExit("Complete source-linked 100-episode collection not achieved")


if __name__ == "__main__":
    main()
