"""Render physical candidates, audit individually and publish a verified training set."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from ego2skill.bimanual import dataset, review
from ego2skill.tools.io import file_hash, read, write


def _episode(trial: Path) -> Path:
    return trial.parents[2] / "stand_live_05/episodes/000"


def _render(trial: Path) -> None:
    from ego2skill.bimanual.render import render

    images = trial / "train_view"
    if not (images / "images.npz").exists():
        render(trial / "scene.mjb", trial / "trajectory.npz", images)
    review.review(trial, _episode(trial), sheet_only=True)
    print("rendered", trial, flush=True)


def _publish(root: Path, trials: list[Path]) -> None:
    selected = [trial for trial in trials if read(trial / "result.json")["task_success"] is True][:50]
    if len(selected) != 50:
        raise ValueError(f"Need 50 approved demonstrations, found {len(selected)}")
    actions = []
    records = []
    for trial in selected:
        images = trial / "train_view/images.npz"
        demo = dataset.load_demo(trial, images)
        hashes = dataset.input_hashes(trial, images)
        evidence = read(trial / "evidence.json")
        if any(file_hash(trial / name) != digest for name, digest in evidence.items()):
            raise ValueError(f"Evidence changed: {trial}")
        if hashes["train_view/images.npz"] != evidence["train_view/images.npz"]:
            raise ValueError(f"Unreviewed image stream: {trial}")
        actions.append(demo.action)
        records.append(dict(trial=str(trial), sample=read(trial.parent / "sample.json"),
                            hashes=hashes, action_sha256=sha256(demo.action.tobytes()).hexdigest()))
    distances = [float(np.max(np.abs(action - previous)))
                 for index, action in enumerate(actions) for previous in actions[:index]]
    if min(distances) == 0:
        raise ValueError("Duplicated training actions")
    context = read(_episode(selected[0]) / "execution/context.json")
    write(root / "selection.json", dict(plan_sha256=file_hash(root / "plan.json"),
                                        video_sha256=context["calibration_video_sha256"],
                                        min_pairwise_max_rad=min(distances), records=records))
    write(root / "manifest.json", dict(trials=list(map(str, selected))))
    print("Published", len(selected), "minimum pairwise maximum action difference", min(distances))


def main() -> None:
    """Process explicit case IDs, or publish the first 50 accepted trials by ID."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["render", "audit", "publish"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if (root / "manifest.json").exists():
        raise FileExistsError("Campaign already published")
    if args.stage == "publish":
        cases = sorted(path.parent for path in root.glob("case-*/physics.json"))
    else:
        if not args.ids or len(set(args.ids)) != len(args.ids) or not 1 <= args.workers <= 24:
            parser.error("Specify distinct candidate IDs and 1–24 workers")
        cases = [root / f"case-{index:04d}" for index in args.ids]
    trials = [case / "trial" for case in cases if read(case / "physics.json")["physical"]]
    if args.stage == "publish":
        _publish(root, trials)
        return
    seen = set()
    for trial in trials:
        with np.load(trial / "trajectory.npz") as trajectory:
            signature = sha256(trajectory["ctrl"].tobytes()).digest()
        if signature in seen or (trial / "review").exists():
            raise ValueError(f"Repeated or audited candidate: {trial}")
        seen.add(signature)
    if args.stage == "render":
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(_render, trials))
    else:
        for trial in trials:
            if not (trial / "evidence.json").is_file():
                raise ValueError(f"Missing rendered evidence: {trial}")
            print("auditing", trial, flush=True)
            review.review(trial, _episode(trial), Path("config/llm.example.json"),
                          max_tokens=65536, sheet_only=True)


if __name__ == "__main__":
    main()
