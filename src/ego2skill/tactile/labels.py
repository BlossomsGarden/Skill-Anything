"""Pool offline visual estimates and simulated loads into matching anatomical regions."""

from pathlib import Path

import numpy as np

from ego2skill.tools.io import file_hash, read

from .contacts import REGIONS, SIDES
from .vision import check_projection


def _check_source(human: Path, episode: Path) -> None:
    source = read(human / "source.json")
    context = read(episode / "execution/context.json")
    if source["video_sha256"] != context["calibration_video_sha256"]:
        raise ValueError("Visual touch and teacher refer to different videos")
    if source["predictions_sha256"] != file_hash(human / "predictions.npz"):
        raise ValueError("Visual predictions changed after inference")
    tracking = episode.parents[1] / "tracking/hawor"
    check_projection(context, tracking)
    for side in SIDES:
        for name in ("all_hand_meshes.npz", "reconstruction_timing.json"):
            key = f"{side}/{name}"
            if file_hash(tracking / key) != source["tracking_sha256"][key]:
                raise ValueError(f"Changed tracking input: {key}")


def _in_image(episode: Path, side: str) -> np.ndarray:
    context = read(episode / "execution/context.json")
    folder = episode.parents[1] / "tracking/hawor" / side
    focal = read(folder / "reconstruction_timing.json")["focal_px"]
    size = np.array([context["width"], context["height"]])
    with np.load(folder / "all_hand_meshes.npz", allow_pickle=False) as track:
        vertices = track[side + "_vertices"]
    pixels = vertices[..., :2] * focal / vertices[..., 2:] + size / 2
    return (vertices[..., 2] > 0) & ((pixels >= 0) & (pixels < size)).all(axis=-1)


def visual_labels(human: Path, episode: Path, masks: Path, times: np.ndarray) -> dict[str, np.ndarray]:
    """Pool TouchAnything-v2 outputs for offline supervision, never online input.

    Args:
        human: Predictor output with a source manifest.
        episode: Original mapping episode providing the calibrated video and meshes.
        masks: Official palmar404 masks including MANO region IDs.
        times: Source frame times in seconds, starting at zero.

    Returns:
        Arrays (T, 2, 6), left then right, thumb to pinky then palm.
        Maximum probability and gated intensity are dimensionless. Coverage
        counts projected in-frame vertices, not unoccluded or measured skin.
    """
    _check_source(human, episode)
    with np.load(masks, allow_pickle=False) as layout:
        if tuple(layout["hand_order"]) != SIDES:
            raise ValueError("Incompatible hand order")
        surface = layout["palmar_mask"].astype(bool)
        region = layout["region_id"]
        if not np.array_equal(surface & (region == 0), layout["palm_mask"]):
            raise ValueError("Invalid palm mapping")
    with np.load(human / "predictions.npz", allow_pickle=False) as prediction:
        if (not np.array_equal(prediction["frame_index"], np.arange(len(times)))
                or not np.allclose(times * float(prediction["fps"]), np.arange(len(times)), atol=1e-6, rtol=0)):
            raise ValueError("Visual tactile frame clock mismatch")
        valid = prediction["vertex_valid"]
        probability = prediction["contact_probability"]
        intensity = prediction["gated_intensity_01"]
        if (valid.shape != (len(times), 2, 778) or not np.array_equal(prediction["surface_mask"], surface)
                or not np.all(surface.sum(axis=1) == 404) or not np.all(valid == surface[None])):
            raise ValueError("Incomplete palmar surface coverage")
        for values in (probability, intensity):
            if values.shape != valid.shape or not ((values[valid] >= 0) & (values[valid] <= 1)).all():
                raise ValueError("Invalid tactile model output")
    in_image = np.stack([_in_image(episode, side) for side in SIDES], axis=1)
    maximum = np.zeros((len(times), 2, len(REGIONS)), dtype=np.float32)
    gated = np.zeros_like(maximum)
    coverage = np.zeros_like(maximum)
    for index, region_id in enumerate((1, 2, 3, 4, 5, 0)):
        mask = surface & (region == region_id)
        if not mask.any(axis=1).all():
            raise ValueError(f"Missing region {REGIONS[index]}")
        visible = in_image & mask[None]
        coverage[..., index] = visible.sum(axis=-1) / mask.sum(axis=-1)
        maximum[..., index] = np.where(visible, probability, 0.).max(axis=-1)
        gated[..., index] = np.where(visible, intensity, 0.).max(axis=-1)
    return dict(human_max_probability=maximum, human_max_gated_intensity=gated,
                human_in_frame_fraction=coverage, human_region_valid=coverage > 0)


def sampled_loads(loads: dict[str, np.ndarray], frames: np.ndarray) -> dict[str, np.ndarray]:
    """Sample current loads and integrate next-interval impulses separately.

    Args:
        loads: Per-state contact arrays in SI units from the verified replay.
        frames: Simulation rows corresponding to exported camera frames.

    Returns:
        Current quantities have T samples. Future impulse and peak have T-1
        samples, use right endpoints of native intervals, and are targets only.
    """
    normal = loads["normal_n"]
    durations = np.diff(loads["time_s"])
    increments = normal[1:] * durations[:, None, None]
    return dict(sim_normal_n=normal[frames], sim_force_world_n=loads["force_world_n"][frames],
                sim_wrist_moment_world_nm=loads["wrist_moment_world_nm"][frames],
                sim_next_impulse_ns=np.add.reduceat(increments, frames[:-1], axis=0),
                sim_next_peak_n=np.maximum.reduceat(normal[1:], frames[:-1], axis=0),
                region_names=loads["region_names"])
