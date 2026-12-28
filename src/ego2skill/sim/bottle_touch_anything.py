"""Run official offline TouchAnything v2 on a bottle video and aligned HaWoR tracks.

Use --video, --tracking (hand_tracks.npz), --repo (TouchAnything v2) and
--output with TACTILE_CHECKPOINT, TACTILE_MANO_RIGHT_LBS and TACTILE_DINOV3_REPO.
The source clock is retained even when only one hand has a direct detection.
"""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from ego2skill.tools.io import file_hash, read, write


SIDES = ("left", "right")
REGIONS = ("thumb", "index", "middle", "ring", "pinky", "palm")
EPOCH17_SHA256 = "3a4bd8e1e0ebb9ea478f20045d16b20a6c9514533ed79041bf4e099227b1317c"


@dataclass(frozen=True)
class _Tracks:
    """Keep physical MANO geometry separate from the predictor's crop projection.

    For centered predictor intrinsics C and original pixel_K K, use C^-1 K XYZ
    only in vertices_cam. The local pose uses the unmodified camera mesh.
    """

    vertices: np.ndarray
    roi_vertices: np.ndarray
    valid: np.ndarray
    in_frame: np.ndarray
    size: tuple[int, int]
    fps: float
    focal: float


def _load_tracks(path: Path, digest: str, count: int, fps: float, size: tuple[int, int]) -> _Tracks:
    with np.load(path, allow_pickle=False) as archive:
        if archive["video_sha256"].item() != digest or tuple(archive["sides"]) != SIDES:
            raise ValueError(f"{path}: source video or hand order mismatch")
        frames = np.arange(count)
        times = archive["time"]
        if (not np.array_equal(archive["frame_id"], frames) or times.shape != (count,)
                or not np.allclose(times, frames / fps, atol=1e-6, rtol=0)):
            raise ValueError(f"{path}: source frame clock mismatch")
        vertices = archive["vertices_camera_m"]
        intrinsics = archive["pixel_K"]
        direct = np.ones((count, 2), dtype=bool)
        for key in ("valid", "detected", "low_confidence"):
            mask = archive[key]
            if mask.shape != direct.shape or mask.dtype != np.bool_:
                raise ValueError(f"{path}: invalid {key} mask")
            direct &= ~mask if key == "low_confidence" else mask
    if vertices.shape != (count, 2, 778, 3):
        raise ValueError(f"{path}: expected two MANO meshes per source frame")
    selected = vertices[direct]
    if not np.isfinite(selected).all() or (selected[..., 2] <= 0).any():
        raise ValueError(f"{path}: invalid direct MANO camera geometry")
    if (intrinsics.shape != (count, 3, 3) or not np.isfinite(intrinsics).all()
            or not np.allclose(intrinsics[:, 2], [0, 0, 1])
            or (intrinsics[:, [0, 1], [0, 1]] <= 0).any()):
        raise ValueError(f"{path}: invalid original pixel_K")
    width, height = size
    focal = float(max(size))
    centered = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    adjustment = np.linalg.solve(centered, intrinsics)
    roi_vertices = np.einsum("tij,thvj->thvi", adjustment, vertices)
    camera = roi_vertices[direct]
    pixels = camera[..., :2] / camera[..., 2:] * focal + np.asarray(size) / 2
    in_frame = np.zeros(vertices.shape[:-1], dtype=bool)
    in_frame[direct] = ((pixels >= 0) & (pixels < size)).all(axis=-1)
    valid = direct & (in_frame.sum(axis=-1) >= 4)
    if not valid.any():
        raise ValueError(f"{path}: no directly observed hand in the source image")
    return _Tracks(vertices, roi_vertices, valid, in_frame, size, fps, focal)


def _tracks(video: Path, tracking: Path, digest: str) -> _Tracks:
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    if count < 8 or min(width, height) <= 0 or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"{video}: need at least eight frames with a valid clock and size")
    return _load_tracks(tracking, digest, count, fps, (width, height))


def _write_pose(tracks: _Tracks, path: Path) -> None:
    with path.open("x") as stream:
        for index, valid in enumerate(tracks.valid):
            row = {"frame_index": index}
            for hand, side in enumerate(SIDES):
                if not valid[hand]:
                    continue
                camera = tracks.vertices[index, hand]
                local = camera - camera.mean(axis=0)
                projected = tracks.roi_vertices[index, hand]
                row[f"{side}_mano"] = dict(vertices=local.tolist(), vertices_cam=projected.tolist(),
                                           image_size=tracks.size, focal_length=tracks.focal)
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def _validate(prediction: dict[str, np.ndarray], tracks: _Tracks, surface: np.ndarray) -> None:
    frames = np.arange(len(tracks.valid))
    if not np.array_equal(prediction["frame_index"], frames) or float(prediction["fps"]) != tracks.fps:
        raise ValueError("Prediction clock differs from the source video")
    if not np.array_equal(prediction["mano_valid"], tracks.valid):
        raise ValueError("Prediction and direct MANO coverage differ")
    weights = prediction["fusion_weight_sum"]
    if weights.shape != frames.shape or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Incomplete temporal window fusion")
    if surface.shape != (2, 778) or not (surface.sum(axis=1) == 404).all():
        raise ValueError("Expected 404 palmar vertices per hand")
    valid = tracks.valid[..., None] & surface
    if (not np.array_equal(prediction["surface_mask"], surface)
            or not np.array_equal(prediction["vertex_valid"], valid)):
        raise ValueError("Unexpected palmar vertex coverage")
    for key in ("contact_probability", "raw_intensity_01", "gated_intensity_01"):
        values = prediction[key]
        if (values.shape != valid.shape or not np.isnan(values[~valid]).all()
                or not ((values[valid] >= 0) & (values[valid] <= 1)).all()):
            raise ValueError(f"Invalid values or unmasked missing predictions in {key}")
    gated = prediction["contact_probability"] * prediction["raw_intensity_01"]
    if not np.allclose(gated[valid], prediction["gated_intensity_01"][valid]):
        raise ValueError("Inconsistent gated intensity")


def _regions(folder: Path, masks: Path, tracks: _Tracks) -> None:
    with np.load(masks, allow_pickle=False) as layout:
        if tuple(layout["hand_order"]) != SIDES:
            raise ValueError("Unexpected palmar mask hand order")
        surface = layout["palmar_mask"].astype(bool)
        region = layout["region_id"]
    with np.load(folder / "predictions.npz", allow_pickle=False) as archive:
        prediction = dict(archive)
    _validate(prediction, tracks, surface)
    included = tracks.in_frame & prediction["vertex_valid"]
    shape = (*tracks.valid.shape, len(REGIONS))
    coverage = np.empty(shape, dtype=np.float32)
    maximum = np.full(shape, np.nan, dtype=np.float32)
    gated = np.full_like(maximum, np.nan)
    for index, region_id in enumerate((1, 2, 3, 4, 5, 0)):
        mask = surface & (region == region_id)
        if not mask.any(axis=1).all():
            raise ValueError(f"Missing palmar region {REGIONS[index]}")
        selected = included & mask
        coverage[..., index] = selected.sum(axis=-1) / mask.sum(axis=-1)
        for key, target in (("contact_probability", maximum), ("gated_intensity_01", gated)):
            peak = np.max(prediction[key], axis=-1, where=selected, initial=-np.inf)
            target[..., index] = np.where(selected.any(axis=-1), peak, np.nan)
    frames = prediction["frame_index"]
    np.savez_compressed(folder / "regions.npz", frame_index=frames, time_s=frames / tracks.fps,
                        fps=tracks.fps, hand_order=SIDES, region_names=REGIONS,
                        human_max_probability=maximum, human_max_gated_intensity=gated,
                        human_in_frame_fraction=coverage, human_region_valid=coverage > 0)


def run(video: Path, tracking: Path, repo: Path, output: Path, device: str = "cpu") -> None:
    """Predict offline visual touch and publish a complete result directory.

    Args:
        video: Original RGB video, before any HaWoR pixel rectification.
        tracking: bottle_hand_tracks hand_tracks.npz with camera meshes and pixel_K.
        repo: Official TouchAnything v2 checkout with the palmar404 masks.
        output: New directory on the same filesystem as the working directory.
            predictions.npz holds (frames, 2, 778) vertex estimates. regions.npz
            holds (frames, 2, 6) in-frame maxima in left/right and thumb-to-palm
            order. Both store NaN for unknown estimates. Intensities are unitless.
        device: PyTorch device passed to the official inference subprocess.

    Raises:
        FileExistsError: The destination already exists.
        ValueError: Source, weights, tracks or predictions fail validation.
        subprocess.CalledProcessError: Official inference or rendering failed.
    """
    if output.exists():
        raise FileExistsError(output)
    digest = file_hash(video)
    tracking_hash = file_hash(tracking)
    tracks = _tracks(video, tracking, digest)
    checkpoint = Path(os.environ["TACTILE_CHECKPOINT"]).resolve(strict=True)
    if file_hash(checkpoint) != EPOCH17_SHA256:
        raise ValueError(f"{checkpoint}: expected official TouchAnything v2 Epoch 17 weights")
    mano = Path(os.environ["TACTILE_MANO_RIGHT_LBS"]).resolve(strict=True)
    dinov3 = Path(os.environ["TACTILE_DINOV3_REPO"]).resolve(strict=True)
    masks = (repo / "assets/masks/palmar404_masks.npz").resolve(strict=True)
    temporary = Path.cwd() / "tmp"
    temporary.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=temporary, prefix="bottle-touch-") as directory:
        pose = Path(directory) / "mano.jsonl"
        stage = Path(directory) / "result"
        _write_pose(tracks, pose)
        subprocess.run([
            sys.executable, str(repo / "scripts/infer_video.py"), "--video", str(video.resolve()),
            "--mano-jsonl", str(pose), "--device", device, "--batch-size", "4",
            "--checkpoint", str(checkpoint), "--mano-right-lbs", str(mano),
            "--dinov3-repo", str(dinov3), "--output", str(stage),
        ], env=dict(os.environ, TACTILE_PALMAR_MASKS=str(masks), TMPDIR=directory), check=True)
        summary = read(stage / "summary.json")
        if summary["force_template"] or summary["valid_frames"] != tracks.valid.sum(axis=0).tolist():
            raise ValueError("Expected direct tracked-hand inference")
        windows = np.lib.stride_tricks.sliding_window_view(tracks.valid, 8, axis=0)
        starts = np.union1d(np.arange(0, len(windows), 2), len(windows) - 1)
        empty = (~windows[starts].any(axis=-1)).sum(axis=0)
        if not np.array_equal(summary["roi_fallback_windows"], empty):
            raise ValueError("Unexpected ROI fallback on a tracked hand")
        _regions(stage, masks, tracks)
        if file_hash(video) != digest or file_hash(tracking) != tracking_hash:
            raise ValueError("Video or hand tracking changed during inference")
        summary["predictions_npz"] = "predictions.npz"
        summary["render"]["output_mp4"] = "prediction.mp4"
        write(stage / "summary.json", summary)
        write(stage / "source.json", dict(
            video_sha256=digest, tracking_sha256=tracking_hash, predictor=str(repo.resolve()),
            tracking=str(tracking.resolve()), image_size=tracks.size, frames=len(tracks.valid),
            checkpoint_sha256=EPOCH17_SHA256, palmar_masks_sha256=file_hash(masks),
            mano_lbs_sha256=file_hash(mano), dinov3_repo=str(dinov3), device=device,
            predictions_sha256=file_hash(stage / "predictions.npz"),
            regions_sha256=file_hash(stage / "regions.npz"), fps=tracks.fps,
            projection="Original per-frame pixel_K encoded in centered ROI coordinates only",
            pose_filter="valid and detected and not low_confidence with >=4 in-frame vertices",
            hand_order=SIDES, region_names=REGIONS, window_frames=8, stride=2,
            semantics="Offline visual estimates, unitless. Region maxima use in-frame vertices. "
                      "Unknown values are NaN. Contact object and occlusion are unresolved.",
        ))
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)


def main() -> None:
    """Parse the source video, native tracks and external predictor paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--tracking", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
