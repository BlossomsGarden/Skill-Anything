"""Load source-clock images and camera-space hand observations for tactile work."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


_SIDES = ("left", "right")
_MASKS = ("direct", "infilled", "presence", "box_interpolated", "detected")
_IMAGE_SIZE = 224


def _video_frames(path: Path, indices: np.ndarray, expected_count: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"Cannot open video: {path}")
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count != expected_count:
            raise ValueError(f"{path}: expected {expected_count} frames, found {count}")
        frames = np.empty((len(indices), _IMAGE_SIZE, _IMAGE_SIZE, 3), dtype=np.uint8)
        for row, index in enumerate(indices):
            if index != (indices[row - 1] + 1 if row else 0):
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                    raise OSError(f"Cannot seek to frame {index} of {path}")
            success, frame = capture.read()
            if not success:
                raise OSError(f"Cannot decode frame {index} of {path}")
            height, width = frame.shape[:2]
            scale = min(_IMAGE_SIZE / width, _IMAGE_SIZE / height)
            resized = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                (round(width * scale), round(height * scale)),
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
            )
            top = (_IMAGE_SIZE - resized.shape[0]) // 2
            left = (_IMAGE_SIZE - resized.shape[1]) // 2
            frames[row] = 0
            frames[row, top:top + resized.shape[0], left:left + resized.shape[1]] = resized
        return frames
    finally:
        capture.release()


def _track(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        clock = np.asarray(archive["time"])
        nodes = np.asarray(archive["nodes_camera"])
        if clock.ndim != 1 or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
            raise ValueError(f"{path}: invalid source clock")
        if nodes.shape != (len(clock), 21, 3):
            raise ValueError(f"{path}: expected camera nodes (T, 21, 3)")
        if str(archive["coordinate_frame"]) != "camera":
            raise ValueError(f"{path}: hand nodes must use camera coordinates")
        data = {"time": clock, "nodes_camera": nodes}
        for key in _MASKS:
            mask = np.asarray(archive[key])
            if mask.shape != clock.shape or mask.dtype != np.bool_:
                raise ValueError(f"{path}: {key} must be a source-clock boolean mask")
            data[key] = mask
    return data


def load_observations(source: Path, trial: Path, times: np.ndarray) -> dict[str, np.ndarray]:
    """Read paired RGB frames and unmodified camera-space hand tracks.

    The simulation is a single source-calibrated view, indexed through its
    recorded source-frame map. It is an offline result derived from the full
    demonstration, so ``sim_rgb`` must not be used as a causal input at time t.
    No hand coordinates are interpolated or replaced when a mask is false.

    Args:
        source: Source episode containing ``execution/context.json``.
        trial: Verified attempt containing ``simulation.mp4`` and ``time_map.json``.
        times: Strictly increasing original-video seconds on the tracking frame clock.

    Returns:
        ``human_rgb`` and ``sim_rgb`` are (T, 224, 224, 3) uint8 RGB images,
        centered with black padding to preserve aspect ratio. The camera-space
        meter coordinates ``human_nodes_camera_m`` are (T, 2, 21, 3); the
        ``human_direct``, ``human_infilled``, ``human_presence``,
        ``human_box_interpolated`` and ``human_detected`` boolean masks are
        (T, 2), with left then right along the hand axis.

    Raises:
        ValueError: Video provenance, frame mapping, clocks or shapes disagree.
        OSError: A referenced video frame cannot be decoded.
    """
    source = Path(source)
    trial = Path(trial)
    times = np.asarray(times)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("times must be finite, one-dimensional and strictly increasing")

    context = json.loads((source / "execution" / "context.json").read_text())
    video = Path(context["video"])
    if not video.is_absolute():
        video = source / video
    digest = hashlib.sha256()
    with video.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != context["calibration_video_sha256"]:
        raise ValueError(f"{video}: source video differs from calibration input")

    tracks = [_track(source.parents[1] / "tracking" / "hawor" / side / "hand_track.npz")
              for side in _SIDES]
    clock = tracks[0]["time"]
    if not np.array_equal(clock, tracks[1]["time"]):
        raise ValueError("Left and right hand tracks use different source clocks")
    indices = np.searchsorted(clock, times - 1e-8)
    if np.any(indices >= len(clock)) or not np.allclose(clock[indices], times, rtol=0, atol=1e-5):
        raise ValueError("times must match tracked original-video frame seconds")

    result = json.loads((trial / "result.json").read_text())
    if result.get("camera_mode") != "source_calibrated":
        raise ValueError("Simulation is not a source-calibrated single view")
    mapping = json.loads((trial / "time_map.json").read_text())
    source_frames = np.asarray(mapping["source_frame_indices"])
    simulation_times = np.asarray(mapping["simulation_time"])
    if (source_frames.ndim != 1 or source_frames.dtype.kind not in "iu"
            or simulation_times.shape != source_frames.shape
            or not np.isfinite(simulation_times).all()
            or np.any(np.diff(source_frames) <= 0)
            or np.any(np.diff(simulation_times) <= 0)):
        raise ValueError("Simulation frame map must have increasing source indices and times")
    rows = np.searchsorted(source_frames, indices)
    if (np.any(rows >= len(source_frames))
            or not np.array_equal(source_frames[rows], indices)
            or np.any(simulation_times[rows] > times + 1e-5)):
        raise ValueError("Simulation has no same-frame, nonfuture match for requested times")

    observations = {
        "human_rgb": _video_frames(video, indices, len(clock)),
        "sim_rgb": _video_frames(trial / "simulation.mp4", rows, len(source_frames)),
        "human_nodes_camera_m": np.stack([track["nodes_camera"][indices] for track in tracks], axis=1),
    }
    for key in _MASKS:
        observations[f"human_{key}"] = np.stack([track[key][indices] for track in tracks], axis=1)
    for hand, side in enumerate(_SIDES):
        folder = source.parents[1] / "tracking/hawor" / side
        with np.load(folder / "all_hand_meshes.npz", allow_pickle=False) as mesh:
            if not np.array_equal(mesh[side + "_joints"], tracks[hand]["nodes_camera"]):
                raise ValueError(f"{side}: tracking and mesh observations disagree")
            for key in _MASKS:
                field = "valid" if key == "presence" else key
                if not np.array_equal(mesh[f"{side}_{field}"], tracks[hand][key]):
                    raise ValueError(f"{side}: inconsistent tracking flag {key}")
    return observations
