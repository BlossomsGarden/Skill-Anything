"""Extract sparse bimanual HaWoR estimates on the original bottle video clock.

Run with HAWOR_NATIVE_PYTHON and scripts/giga.sh's environment. The input is
the directory returned by hawor.prepare_video(video, input_dir, intrinsics=...).
Only consecutive detector observations enter the temporal model.
"""

import argparse
import inspect
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

from ego2skill.orchestration.tracking import hawor
from ego2skill.tools.io import file_hash, read, write


SIDES = ("left", "right")
COLORS_BGR = ((220, 203, 45), (64, 163, 255))
MIN_SCORE = 0.30
DEPTH_MARGIN_M = 0.020
EDGES = [(0, base) for base in (1, 5, 9, 13, 17)] + [
    (joint, joint + 1) for joint in range(1, 21) if joint % 4
]


def _detections(tracks: dict, count: int) -> np.ndarray:
    boxes = np.full((count, 2, 5), np.nan, dtype=np.float32)
    for track in tracks.values():
        rows = [row for row in track if row["det"]]
        if not rows:
            continue
        labels = [np.asarray(row["det_handedness"]).item() for row in rows]
        if not set(labels).issubset({0, 1}):
            raise ValueError("Expected HaWoR left/right detector labels")
        side = int(np.mean(labels) >= 0.5)
        for row in rows:
            frame = int(row["frame"])
            box = np.asarray(row["det_box"]).reshape(-1)
            if not 0 <= frame < count or box.size != 5 or not np.isfinite(box).all():
                raise ValueError(f"Invalid detection at frame {frame}")
            if not 0 < box[4] <= 1 or np.any(box[:2] >= box[2:4]):
                raise ValueError(f"Invalid box or confidence at frame {frame}")
            if np.isfinite(boxes[frame, side, 4]):
                raise ValueError(f"Ambiguous {SIDES[side]} detection at frame {frame}")
            boxes[frame, side] = box
    return boxes


def _segments(detected: np.ndarray) -> list[np.ndarray]:
    indices = np.flatnonzero(detected)
    if not indices.size:
        return []
    return np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)


def _native_setup() -> None:
    """Apply the same legacy MANO and Lightning compatibility as hawor_inference."""
    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec
    for alias in (bool, int, float, complex, object, str):
        vars(np).setdefault(alias.__name__, alias)
    vars(np).setdefault("unicode", str)
    from lightning_utilities.core.imports import RequirementCache

    original = RequirementCache.__bool__

    def available(requirement):
        if str(getattr(requirement, "requirement", "")).startswith("transformers"):
            return False
        return original(requirement)

    RequirementCache.__bool__ = available


def _infer(images, boxes, focal, center):
    import torch
    from hawor.utils.process import get_mano_faces, run_mano, run_mano_left
    from hawor.utils.rotation import rotation_matrix_to_angle_axis
    from scripts.scripts_test_video.hawor_video import load_hawor

    model, _ = load_hawor("weights/hawor/checkpoints/hawor.ckpt")
    model.cuda().eval()
    joints = np.full((len(images), 2, 21, 3), np.nan, np.float32)
    vertices = np.full((len(images), 2, 778, 3), np.nan, np.float32)
    for side, mano in enumerate((run_mano_left, run_mano)):
        for indices in _segments(np.isfinite(boxes[:, side, 4])):
            print(SIDES[side], int(indices[0]), int(indices[-1]), flush=True)
            result = model.inference(
                images[indices], boxes[indices, side], img_focal=focal,
                img_center=center, do_flip=side == 0,
            )
            if not torch.isfinite(result["pred_rotmat"]).all():
                raise ValueError(f"Non-finite {SIDES[side]} rotations starting at {indices[0]}")
            rotations = rotation_matrix_to_angle_axis(result["pred_rotmat"])
            if side == 0:
                rotations[..., 1:] *= -1
            with torch.no_grad():
                hand = mano(
                    result["pred_trans"][None, :, 0], rotations[None, :, 0],
                    rotations[None, :, 1:], betas=result["pred_shape"][None],
                )
            joints[indices, side] = hand["joints"][0].cpu().numpy()
            vertices[indices, side] = hand["vertices"][0].cpu().numpy()
    return joints, vertices, get_mano_faces()


def _occlusion(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Test camera rays against both MANO surfaces with a joint-to-skin margin."""
    origin, second, third = triangles.transpose(1, 0, 2)
    edge_one = second - origin
    edge_two = third - origin
    normal = np.cross(edge_one, edge_two)
    plane_offset = np.einsum("ij,ij->i", origin, normal)
    with np.errstate(divide="ignore", invalid="ignore"):
        denominator = points @ normal.T
        scale = plane_offset / denominator
        first_weight = (points @ np.cross(edge_two, origin).T) / denominator
        second_weight = (points @ np.cross(origin, edge_one).T) / denominator
    hit = (
        (first_weight >= 0) & (second_weight >= 0)
        & (first_weight + second_weight <= 1) & (scale > 0)
        & ((1 - scale) * points[:, 2, None] > DEPTH_MARGIN_M)
    )
    return hit.any(axis=1)


def _observations(joints, vertices, faces, boxes, intrinsics, size):
    confidence = boxes[..., 4]
    detected = np.isfinite(confidence)
    valid = detected & np.isfinite(joints).all(axis=(2, 3)) & (joints[..., 2] > 0).all(axis=2)
    valid &= np.isfinite(vertices).all(axis=(2, 3)) & (vertices[..., 2] > 0).all(axis=2)
    if not valid.any(axis=0).all():
        raise ValueError("No usable native estimates for one or both hands")
    joints = joints.copy()
    joints[~valid] = np.nan
    vertices = vertices.copy()
    vertices[~valid] = np.nan
    projected = joints @ intrinsics[:, None].transpose(0, 1, 3, 2)
    pixels = projected[..., :2] / projected[..., 2:]
    in_frame = ((pixels >= 0) & (pixels < size)).all(axis=-1)
    occluded = np.zeros_like(in_frame)
    for frame, mask in enumerate(in_frame):
        if mask.any():
            surfaces = vertices[frame, valid[frame]][:, faces].reshape(-1, 3, 3)
            occluded[frame, mask] = _occlusion(joints[frame, mask], surfaces)
    low_confidence = detected & (confidence < MIN_SCORE)
    return dict(
        joints_camera_m=joints, vertices_camera_m=vertices, keypoints_px=pixels, pixel_K=intrinsics,
        boxes_rectified_px=boxes[..., :4], confidence=confidence, detected=detected,
        valid=valid, low_confidence=low_confidence, in_frame=in_frame, occluded=occluded,
        usable=in_frame & ~occluded & ~low_confidence[..., None],
    )


def _skeleton(data, frame, size):
    width, height = size
    canvas = np.full((height, width, 3), (26, 19, 14), np.uint8)
    for side, color in enumerate(COLORS_BGR):
        mask = data["in_frame"][frame, side]
        usable = data["usable"][frame, side]
        points = data["keypoints_px"][frame, side]
        coords = {index: tuple(np.rint(points[index]).astype(int)) for index in np.flatnonzero(mask)}
        muted = tuple(int(channel * 0.48) for channel in color)
        for start, end in EDGES:
            if mask[start] and mask[end]:
                stroke = color if usable[start] and usable[end] else muted
                cv2.line(canvas, coords[start], coords[end], stroke, 3, cv2.LINE_AA)
        for index, point in coords.items():
            radius = 6 if index % 4 == 0 else 4
            cv2.circle(canvas, point, radius, color, -1 if usable[index] else 1, cv2.LINE_AA)
    return canvas


def _render(data, output, size, fps):
    width, height = size
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
        "-threads", "3", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output / "skeleton.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in range(len(data["valid"])):
            encoder.stdin.write(_skeleton(data, frame, size).tobytes())
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)


def _export(output, data, info, digest):
    count = info["frames"]
    fps = info["fps"]
    size = (info["width"], info["height"])
    indices = np.arange(count)
    stats = {}
    for side, name in enumerate(SIDES):
        stats[name] = {
            "missing_frames": indices[~data["detected"][:, side]],
            "invalid_geometry_frames": indices[data["detected"][:, side] & ~data["valid"][:, side]],
            "valid_frames": int(data["valid"][:, side].sum()),
            "low_confidence_frames": indices[data["low_confidence"][:, side]],
            "occluded_points": int(data["occluded"][:, side].sum()),
            "offscreen_points": int((data["valid"][:, side, None] & ~data["in_frame"][:, side]).sum()),
            "usable_points": int(data["usable"][:, side].sum()),
        }
    summary = dict(
        video_sha256=digest, frames=count, fps=fps, image_size=size, hands=stats,
        both_valid_frames=int(data["valid"].all(axis=1).sum()),
        estimator="HaWoR detector and temporal MANO on contiguous direct detections",
        joint_order="OpenPose 21: wrist, thumb, index, middle, ring, little; proximal to tip",
        coordinates="OpenCV camera XYZ meters (estimated scale), original image XY pixels",
        vertices_camera_m="Native MANO order [frame, left/right, 778, XYZ], NaN wherever invalid",
        intrinsics=info["intrinsics_source"], inference_focal_px=info["focal_px"],
        confidence="Hand detector score per frame and side. Missing scores and joints are NaN.",
        min_score=MIN_SCORE, occlusion_margin_m=DEPTH_MARGIN_M,
        occlusion="Estimated ray obstruction by either MANO mesh, evaluated only in frame. "
                  "Bottle and cap visibility unknown.",
        usable="Valid, in frame, above or at min_score, no estimated hand occlusion",
        skeleton="Left cyan, right orange. Hollow joints indicate low score or estimated occlusion.",
    )
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "hand_tracks.npz", frame_id=indices, time=indices / fps,
        sides=SIDES, video_sha256=digest, **data,
    )
    _render(data, output, size, fps)
    write(output / "summary.json", summary)


def extract(source: Path, output: Path, *, tracks: dict | None = None) -> None:
    """Run in a dedicated native HaWoR process and export sparse bimanual tracks.

    Args:
        source: Prepared HaWoR input directory with original camera intrinsics.
        output: New directory for NPZ, JSON and silent skeleton MP4.
        tracks: Optional native detections from this same prepared sequence.

    Raises:
        ValueError: Input provenance, frame clock or detection geometry is invalid.
        FileExistsError: The output directory already exists.
    """
    source = source.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    info = read(source / "input_report.json")
    config = read(source / "tracking_config.json")
    digest = file_hash(config["video"])
    frames = source / "all_frames"
    count = info["frames"]
    images = sorted(frames.glob("*.jpg"))
    if digest != config["video_sha256"] or [path.stem for path in images] != [
        f"{frame:06d}" for frame in range(count)
    ]:
        raise ValueError("Source hash or prepared frame sequence mismatch")
    intrinsics = np.load(frames / "original_intrinsics.npy", allow_pickle=False)
    if (intrinsics.shape != (count, 3, 3) or not np.isfinite(intrinsics).all()
            or not np.allclose(intrinsics[:, 2], [0, 0, 1])
            or (intrinsics[:, [0, 1], [0, 1]] <= 0).any()):
        raise ValueError("Incomplete camera intrinsics")
    native, _ = hawor.runtime()
    hawor.require_mano()
    size = (info["width"], info["height"])
    files = np.asarray([str(path) for path in images])
    previous = Path.cwd()
    os.chdir(native)
    sys.path.insert(0, str(native))
    try:
        _native_setup()
        if tracks is None:
            from lib.pipeline.tools import detect_track

            _, raw = detect_track(files, thresh=0.2)
            tracks = raw.item()
        boxes = _detections(tracks, count)
        joints, vertices, faces = _infer(files, boxes, info["focal_px"], [dim / 2 for dim in size])
    finally:
        sys.path.remove(str(native))
        os.chdir(previous)
    data = _observations(joints, vertices, faces, boxes, intrinsics, size)
    _export(output, data, info, digest)


def main() -> None:
    """Run native inference with isolated writable caches and temporary files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scratch = Path("tmp").resolve()
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="bottle-hands-") as runtime:
        os.environ.update(
            TMPDIR=runtime, XDG_CACHE_HOME=runtime, MPLCONFIGDIR=runtime, YOLO_CONFIG_DIR=runtime,
            PYOPENGL_PLATFORM="egl", PYTORCH_JIT="0", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
            HF_HUB_OFFLINE="1", WANDB_MODE="disabled", NO_ALBUMENTATIONS_UPDATE="1",
        )
        extract(args.input, args.output)


if __name__ == "__main__":
    main()
