"""Generate S2 stand contact evidence or import an independent, trial-specific verdict."""

import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

from ego2skill.bimanual.tips import localize
from ego2skill.tools.acceptance import review
from ego2skill.tools.io import file_hash, read, write


def _sheet(trial: Path) -> None:
    model = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.46, 0, 1.12]
    images = []
    with np.load(trial / "trajectory.npz") as archive:
        positions = archive["qpos"]
    with mujoco.Renderer(model, height=300, width=420) as renderer:
        for step in (0, 2100, 3300, 4300, 5500, len(positions) - 1):
            data.qpos[:] = positions[step]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="rgbd_high_cam")
            views = [renderer.render()]
            for distance, azimuth, elevation in ((0.72, 175, -29), (0.85, 85, -65)):
                camera.distance = distance
                camera.azimuth = azimuth
                camera.elevation = elevation
                renderer.update_scene(data, camera=camera)
                views.append(renderer.render())
            frame = np.hstack(views)[:, :, ::-1].copy()
            cv2.putText(frame, f"{step / 1000:.2f} s", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2)
            images.append(frame)
    if not cv2.imwrite(str(trial / "keyframes.jpg"), np.vstack(images)):
        raise OSError("Could not save review frames")


def inspect_trial(trial: Path, verdict: Path | None = None) -> None:
    """Produce replay evidence or bind an independent verdict to its exact digest."""
    trial = trial.resolve(strict=True)
    report = read(trial / "result.json")
    if (not report["teacher_candidate"] or not report["physics_valid"] or not report["replay"]["passed"]
            or report["unsupported_samples"] or report["acceptance"]["intent"] != "unverified"
            or any(report["acceptance"][name] != "pass" for name in ("execution", "process", "result"))):
        raise ValueError("Expected an unreviewed S2 physical candidate")
    manifest = trial / "evidence.json"
    evidence = read(manifest)
    for name in ("trajectory.npz", "scene.mjb", "layout.json", "program.json", "recipe.json", "audit.json"):
        if evidence[name] != file_hash(trial / name):
            raise ValueError(f"Changed trial evidence: {name}")
    files = ("tips.json", "tip_points.npz", "keyframes.jpg", "interaction_results.json", "replay.json")
    if verdict is None:
        localize(trial)
        _sheet(trial)
        evidence.update({name: file_hash(trial / name) for name in files})
        write(manifest, evidence)
        print(file_hash(manifest))
        return
    answer = read(verdict)
    if (answer.get("evidence_sha256") != file_hash(manifest)
            or any(evidence[name] != file_hash(trial / name) for name in files)):
        raise ValueError("Review does not match these trial artifacts")
    criteria = read(trial / "program.json")["intent_criteria"]
    review(answer, criteria, trial)
    verdicts = [item["verdict"] for item in answer["intent_checks"]]
    if not verdicts or "unverified" in verdicts:
        raise ValueError("Complete the independent review first")
    passed = all(value == "pass" for value in verdicts)
    if passed and any(part["cap_loaded_states"] == 0 for part in read(trial / "tips.json").values()):
        raise ValueError("Missing direct left-hand contact on a distal cap")
    destination = trial / "review"
    destination.mkdir(mode=0o700, exist_ok=False)
    write(destination / "verdict.json", answer)
    report["acceptance"]["intent"] = "pass" if passed else "fail"
    report.update(visual_review=answer, task_success=passed)
    write(trial / "result.json", report)


def main() -> None:
    """Prepare evidence or import a trial-specific review."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--verdict", type=Path)
    args = parser.parse_args()
    inspect_trial(args.trial, args.verdict)


if __name__ == "__main__":
    main()
