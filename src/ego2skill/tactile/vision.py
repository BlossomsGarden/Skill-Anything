"""Run offline TouchAnything-v2 on the same RGB frames and HaWoR MANO meshes."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from ego2skill.tools.io import file_hash, read, write


def _mesh(folder: Path, side: str, count: int) -> np.ndarray:
    with np.load(folder / "all_hand_meshes.npz", allow_pickle=False) as archive:
        vertices = archive[side + "_vertices"]
        valid = (archive[side + "_valid"] & archive[side + "_direct"] & archive[side + "_detected"]
                 & ~archive[side + "_infilled"] & ~archive[side + "_box_interpolated"])
        if archive["coordinate_frame"].item() != "camera" or not valid.all():
            raise ValueError(f"{side}: direct camera-space HaWoR coverage required")
    if vertices.shape != (count, 778, 3) or not np.isfinite(vertices).all() or (vertices[..., 2] <= 0).any():
        raise ValueError(f"{side}: invalid camera mesh or frame count")
    return vertices


def check_projection(context: dict, tracking: Path) -> None:
    """Reject tracks whose pixel coordinates differ from the input RGB domain."""
    report = read(tracking / "input/input_report.json")
    count = round(context["duration"] * context["fps"]) + 1
    if (report["frames"] != count or any(report[key] != context[key] for key in ("width", "height", "fps"))
            or read(tracking / "native_cache.json")["video_sha256"] != context["calibration_video_sha256"]
            or (tracking / "input/orientation.json").exists()):
        raise ValueError("HaWoR input differs from the source video")
    correction = tracking / "input/rectification.json"
    if correction.exists():
        transforms = np.asarray(read(correction)["original_to_inference_pixels"])
        if transforms.shape != (count, 3, 3) or not np.allclose(transforms, np.eye(3), atol=1e-8, rtol=0):
            raise ValueError("Nonidentity HaWoR rectification requires matching rectified RGB")
    for side in ("left", "right"):
        if read(tracking / side / "reconstruction_timing.json")["focal_px"] != report["focal_px"]:
            raise ValueError(f"Inconsistent {side} projection focal length")


def _export_pose(context: dict, tracking: Path, target: Path) -> dict:
    check_projection(context, tracking)
    count = round(context["duration"] * context["fps"]) + 1
    size = [context["width"], context["height"]]
    meshes = {}
    focal = {}
    hashes = {}
    seed = tracking / "seed.json"
    cached = read(seed)["sha256"] if seed.exists() else None
    for side in ("left", "right"):
        folder = tracking / side
        for name in ("all_hand_meshes.npz", "reconstruction_timing.json"):
            key = f"{side}/{name}"
            hashes[key] = file_hash(folder / name)
            if cached is not None and hashes[key] != cached[key]:
                raise ValueError(f"Tracking cache changed: {key}")
        meshes[side] = _mesh(folder, side, count)
        focal[side] = read(folder / "reconstruction_timing.json")["focal_px"]
    with target.open("x") as stream:
        for index in range(count):
            row = {"frame_index": index}
            for side, sequence in meshes.items():
                camera = sequence[index]
                local = camera - camera.mean(axis=0)
                row[side + "_mano"] = dict(vertices=local.tolist(), vertices_cam=camera.tolist(),
                                           image_size=size, focal_length=focal[side])
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    return hashes


def main() -> None:
    """Convert a verified cached track and run the external official predictor.

    Requires the user's MANO LBS, DINOv3 source and checkpoint via TACTILE_*
    variables. Temporary geometry is deleted even when the predictor fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    context = read(args.episode / "execution/context.json")
    video = Path(context["video"])
    digest = file_hash(video)
    if digest != context["calibration_video_sha256"]:
        raise ValueError("Video differs from calibration input")
    tracking = args.episode.parents[1] / "tracking/hawor"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    temporary = output.parent / "tmp"
    temporary.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=temporary, prefix="visual-touch-") as directory:
        pose = Path(directory) / "mano.jsonl"
        hashes = _export_pose(context, tracking, pose)
        subprocess.run([
            sys.executable, str(args.repo / "scripts/infer_video.py"), "--video", str(video),
            "--mano-jsonl", str(pose), "--device", args.device, "--batch-size", "4",
            "--output", str(output),
        ], check=True)
    summary = read(output / "summary.json")
    if summary["force_template"] or any(summary["roi_fallback_windows"]):
        raise ValueError("Expected full tracked-hand inference, not template or fallback ROI")
    write(output / "source.json", dict(video_sha256=digest, tracking_sha256=hashes,
                                       predictor=str(args.repo.resolve()), device=args.device,
                                       predictions_sha256=file_hash(output / "predictions.npz")))


if __name__ == "__main__":
    main()
