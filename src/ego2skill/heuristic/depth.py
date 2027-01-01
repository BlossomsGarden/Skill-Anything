"""Locate the assembled bottle from high-camera simulated depth at an S2 reset.

Only the calibrated camera pose, ideal ray ranges and fixed visual dimensions
are used. Ray-hit geometry identifiers are deliberately discarded.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import least_squares


class LocalizationError(ValueError):
    """The camera depth did not contain an unambiguous table, cap and barrel."""


_CAMERA = "rgbd_high_cam"
_HEIGHT, _WIDTH = 480, 640
_FX, _FY = 605.7083740234375, 605.4287719726562
_CX, _CY = 315.0257568359375, 247.48385620117188
_CAP_TOP_OFFSET_M = 0.0042
_ANCHOR_XY_M = np.array((0.617, -0.117))


def _depth_points(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Unproject ideal high-camera ray ranges into world-coordinate points."""
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, _CAMERA)
    if camera_id < 0:
        raise LocalizationError(f"Missing calibrated camera {_CAMERA!r}")
    origin = np.asarray(data.cam_xpos[camera_id], dtype=np.float64).copy()
    rotation = np.asarray(data.cam_xmat[camera_id], dtype=np.float64).reshape(3, 3)
    if not np.isfinite(origin).all() or not np.isfinite(rotation).all():
        raise LocalizationError("Invalid high-camera pose")

    columns, rows = np.meshgrid(np.arange(0, _WIDTH, 2), np.arange(0, _HEIGHT, 2))
    camera_rays = np.stack(((columns.ravel() - _CX) / _FX,
                            (_CY - rows.ravel()) / _FY,
                            -np.ones(columns.size)), axis=1)
    directions = np.ascontiguousarray(camera_rays @ rotation.T, dtype=np.float64)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    distances = np.empty(len(directions), dtype=np.float64)
    hit_ids = np.empty(len(directions), dtype=np.int32)
    mujoco.mj_multiRay(model, data, origin, directions.ravel(), None, True, -1,
                       hit_ids, distances, None, len(directions), 3.0)
    valid = np.isfinite(distances) & (distances > 0)
    return origin + directions[valid] * distances[valid, None]


def estimate(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, float, float]:
    """Estimate cap origin, table top and graspable barrel radius in world metres.

    Args:
        model: Compiled S2 bottle scene with the calibrated high camera.
        data: Forwarded first-frame state. This function leaves it untouched.

    Returns:
        Cap free-body origin as a float64 world XYZ vector, table top world Z,
        and visible straight-barrel radius in metres.

    Raises:
        LocalizationError: Table, cap top or straight barrel lacks enough
            consistent high-camera depth samples.
    """
    points = _depth_points(model, data)
    if len(points) < 1000:
        raise LocalizationError("Insufficient high-camera depth")

    xy = points[:, :2]
    z = points[:, 2]
    distance_to_anchor = np.linalg.norm(xy - _ANCHOR_XY_M, axis=1)
    table_mask = ((xy[:, 0] > 0.42) & (xy[:, 0] < 0.83)
                  & (xy[:, 1] > -0.38) & (xy[:, 1] < 0.23)
                  & (distance_to_anchor > 0.11) & (z > 0.88) & (z < 1.04))
    table_z = z[table_mask]
    if table_z.size < 100:
        raise LocalizationError("Table top is not visible")
    counts, edges = np.histogram(table_z, bins=np.arange(0.88, 1.041, 0.002))
    peak = int(np.argmax(counts))
    plane = table_z[np.abs(table_z - (edges[peak] + 0.001)) < 0.003]
    if plane.size < 100:
        raise LocalizationError("No coherent table plane")
    table_top_z = float(np.median(plane))

    cap_mask = ((distance_to_anchor < 0.105)
                & (z > table_top_z + 0.275) & (z < table_top_z + 0.43))
    cap_points = points[cap_mask]
    if len(cap_points) < 20:
        raise LocalizationError("Cap top is not visible")
    top_z = float(np.quantile(cap_points[:, 2], 0.995))
    top_points = cap_points[np.abs(cap_points[:, 2] - top_z) < 0.0025]
    if len(top_points) < 12:
        raise LocalizationError("Cap top has too few consistent depth samples")
    top_xy = np.median(top_points[:, :2], axis=0)
    if np.linalg.norm(top_xy - _ANCHOR_XY_M) > 0.085:
        raise LocalizationError("Cap lies outside the assembled bottle workspace")

    # The straight sidewall supplies many points on one circular cross section.
    # Fit its axis jointly with the radius, avoiding the visible-cap centroid's
    # perspective and partial-occlusion bias.
    barrel_mask = ((z > table_top_z + 0.13) & (z < table_top_z + 0.19)
                   & (np.linalg.norm(xy - top_xy, axis=1) < 0.065))
    barrel_xy = xy[barrel_mask]
    initial_radii = np.linalg.norm(barrel_xy - top_xy, axis=1)
    barrel_xy = barrel_xy[(initial_radii > 0.025) & (initial_radii < 0.063)]
    if len(barrel_xy) < 30:
        raise LocalizationError("Straight barrel sidewall is not visible")
    initial_radius = float(np.median(np.linalg.norm(barrel_xy - top_xy, axis=1)))

    def radial_residual(parameters: np.ndarray) -> np.ndarray:
        return np.linalg.norm(barrel_xy - parameters[:2], axis=1) - parameters[2]

    fit = least_squares(
        radial_residual, np.array((top_xy[0], top_xy[1], initial_radius)),
        bounds=(np.r_[top_xy - 0.02, 0.03], np.r_[top_xy + 0.02, 0.055]),
        loss="soft_l1", f_scale=0.001,
    )
    cap_xy = fit.x[:2]
    barrel_radius_m = float(fit.x[2])
    if not fit.success or np.median(np.abs(fit.fun)) > 0.002:
        raise LocalizationError("Straight barrel does not form a coherent circle")
    if np.linalg.norm(cap_xy - top_xy) > 0.012:
        raise LocalizationError("Cap top and barrel axes disagree")
    if not 0.03 < barrel_radius_m < 0.055:
        raise LocalizationError("Implausible straight-barrel radius")
    cap_xyz = np.array((cap_xy[0], cap_xy[1], top_z - _CAP_TOP_OFFSET_M))
    return cap_xyz, table_top_z, barrel_radius_m
