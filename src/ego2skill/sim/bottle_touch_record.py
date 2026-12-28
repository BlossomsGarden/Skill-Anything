"""Record ten Sharpa tactile maps at selected 30 Hz bottle trajectory states."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TypedDict

import h5py
import mujoco
import numpy as np

from ego2skill.touchwam.tacmap import Tacmap, _DEPTH, _Pad, _SIZE, _quantize_blur
from ego2skill.touchwam.tactile_audit import SITES


_TILE = 12
_PIXELS = (np.arange(_SIZE * _SIZE).reshape(_SIZE // _TILE, _TILE, _SIZE // _TILE, _TILE)
           .transpose(0, 2, 1, 3).reshape(-1, _TILE * _TILE))


class TouchStats(TypedDict):
    """Summary of a completed tactile sidecar.

    Attributes:
        frames: Number of selected states, including frames with no contact.
        active_frames: Number of frames with nonzero pixels for each site.
        elapsed_s: Wall time from input validation through closing the file.
    """

    frames: int
    active_frames: dict[str, int]
    elapsed_s: float


@dataclass(frozen=True)
class _Tiles:
    """Conservative bounding spheres for groups of adjacent sensor pixels."""

    centers: np.ndarray
    radii: np.ndarray

    @classmethod
    def from_pad(cls, pad: _Pad) -> "_Tiles":
        """Enclose each tile in the pad frame with a rounding margin in meters."""
        points = pad.points[_PIXELS]
        centers = (points.min(axis=1) + points.max(axis=1)) * 0.5
        radii = np.linalg.norm(points - centers[:, None], axis=2).max(axis=1)
        return cls(centers, radii + 1e-12)

    def candidates(self, local: np.ndarray, kind: int, size: np.ndarray) -> np.ndarray:
        """Keep every tile that could contain a point inside the target."""
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            return np.all(np.abs(local) <= size + self.radii[:, None], axis=1)
        radial_sq = local[:, 0] ** 2 + local[:, 1] ** 2
        axial = np.maximum(np.abs(local[:, 2]) - size[1], 0)
        limit_sq = (size[0] + self.radii) ** 2
        if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            return (radial_sq <= limit_sq) & (axial <= self.radii)
        return radial_sq + axial ** 2 <= limit_sq


def _sample_pad(model: mujoco.MjModel, data: mujoco.MjData, pad: _Pad,
                tiles: _Tiles, targets: np.ndarray) -> np.ndarray | None:
    """Trace only surviving tiles in the reference sampler's transform order."""
    rotation = data.xmat[pad.body].reshape(3, 3)
    origin = data.xpos[pad.body]
    centers = tiles.centers @ rotation.T + origin
    depth = np.zeros(_SIZE * _SIZE)
    for geom in targets:
        kind = int(model.geom_type[geom])
        size = model.geom_size[geom]
        position = data.geom_xpos[geom]
        axes = data.geom_xmat[geom].reshape(3, 3)
        keep = tiles.candidates((centers - position) @ axes, kind, size)
        if not keep.any():
            continue
        pixels = _PIXELS[keep].ravel()
        points = pad.points[pixels] @ rotation.T + origin
        directions = pad.directions[pixels] @ rotation.T
        hits = _DEPTH[kind]((points - position) @ axes, directions @ axes, size)
        depth[pixels] = np.maximum(depth[pixels], hits)
    return _quantize_blur(depth) if depth.any() else None


def _write_maps(archive: h5py.File, sensor: Tacmap, poses: np.ndarray) -> dict[str, int]:
    """Stream contact frames into sparse HDF5 chunks with zero fill elsewhere."""
    model = sensor.model
    data = mujoco.MjData(model)
    targets = np.asarray(sensor._targets)
    pads = sensor._pads
    tiles = [_Tiles.from_pad(pad) for pad in pads]
    bodies = [pad.body for pad in pads]
    centers = np.stack([pad.center for pad in pads])
    radii = np.array([pad.radius for pad in pads])
    bounds = radii[:, None] + model.geom_rbound[targets] + 1e-12
    group = archive.create_group("robot/tactile/tacmap", track_order=True)
    datasets = [group.create_dataset(site, (len(poses), _SIZE, _SIZE), dtype="u1",
                                     chunks=(1, _SIZE, _SIZE), fillvalue=0,
                                     compression="gzip", compression_opts=1)
                for site in SITES]
    counts = dict.fromkeys(SITES, 0)
    for frame, pose in enumerate(poses):
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        rotations = data.xmat[bodies].reshape(-1, 3, 3)
        world = data.xpos[bodies] + np.einsum("ijk,ik->ij", rotations, centers)
        offsets = world[:, None] - data.geom_xpos[targets]
        near = np.linalg.norm(offsets, axis=2) <= bounds
        for finger in np.flatnonzero(near.any(axis=1)):
            image = _sample_pad(model, data, pads[finger], tiles[finger], targets[near[finger]])
            if image is not None and image.any():
                datasets[finger][frame] = image
                counts[SITES[finger]] += 1
    return counts


def record_touch(model: mujoco.MjModel, poses: np.ndarray, steps: np.ndarray,
                 sensor_dir: Path, output: Path) -> TouchStats:
    """Write a new HDF5 sidecar for caller-selected 30 Hz states.

    Args:
        model: Compiled S2 bottle scene with 72 position coordinates.
        poses: Finite [N, 72] qpos rows in model order, including both objects.
        steps: Increasing [N] integer millisecond indices on the physics clock.
            Each row pairs directly with a pose, including rounded timestamps.
        sensor_dir: Directory of official Sharpa TH and 4F point and normal grids.
        output: New file in an existing directory. Stores time/physics_ms and
            uint8 [N, 240, 240] images under robot/tactile/tacmap/{site}.

    Returns:
        Frame count, nonzero frame counts by TouchWAM site and elapsed seconds.

    Raises:
        ValueError: Invalid pose, clock, sensor grid or model geometry.
        FileExistsError: The destination already exists.
        OSError: A sensor file or the HDF5 destination cannot be accessed.
    """
    start = perf_counter()
    poses = np.asarray(poses)
    steps = np.asarray(steps)
    if (model.nq != 72 or poses.ndim != 2 or poses.shape[1] != 72 or not len(poses)
            or poses.dtype.kind not in "fiu" or not np.isfinite(poses).all()):
        raise ValueError("Expected an S2 bottle model and nonempty finite [N, 72] poses")
    if (steps.shape != (len(poses),) or steps.dtype.kind not in "iu"
            or steps[0] < 0 or np.any(steps[1:] <= steps[:-1])):
        raise ValueError("Expected one strictly increasing nonnegative integer ms index per pose")
    sensor = Tacmap(model, sensor_dir)
    archive = h5py.File(output, "x")
    try:
        with archive:
            archive["time/physics_ms"] = steps
            counts = _write_maps(archive, sensor, poses)
            archive.attrs["complete"] = True
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return TouchStats(frames=len(poses), active_frames=counts, elapsed_s=perf_counter() - start)
