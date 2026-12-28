"""Sample Sharpa fingertip deformation against stand and passive bottle geometry."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ego2skill.tactile.contacts import STAND


_SIDES = ("left", "right")
_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
_SIZE = 240
_MAX_DEPTH_M = 0.015
_BLUR_SIGMA = 1.5
_BLUR_RADIUS = 4


@dataclass(frozen=True)
class _Pad:
    body: int
    points: np.ndarray
    directions: np.ndarray
    center: np.ndarray
    radius: float


@dataclass(frozen=True)
class FingerContact:
    """Geometric contact evidence for one fingertip at one sampled state.

    Attributes:
        side: Hand side, ``left`` or ``right``.
        finger: Finger name in the sensor output order.
        candidate_geoms: Number of target geoms passing the broad-phase bound.
        overlapping_grid_points: Sensor points inside at least one target geom.
        valid_depth_points: Points with a positive ray exit within 15 mm.
        max_raw_depth_m: Largest accepted ray exit in meters.
        active_geoms: Target geom names contributing positive depth.
        nonzero_pixels: Number of nonzero pixels after quantization and blur.
        max_pixel: Largest final pixel value.
    """

    side: str
    finger: str
    candidate_geoms: int
    overlapping_grid_points: int
    valid_depth_points: int
    max_raw_depth_m: float
    active_geoms: tuple[str, ...]
    nonzero_pixels: int
    max_pixel: int


def _rotation(quat: np.ndarray) -> np.ndarray:
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _sensor(sensor_dir: Path, group: str) -> tuple[np.ndarray, np.ndarray]:
    points = np.load(sensor_dir / f"tactileSensor_map_{group}_point.npy")
    normals = np.load(sensor_dir / f"tactileSensor_map_{group}_normal.npy")
    if points.shape != (_SIZE, _SIZE, 3) or normals.shape != points.shape:
        raise ValueError(f"Invalid Sharpa {group} sensor grid: {points.shape}, {normals.shape}")
    if not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise ValueError(f"Nonfinite Sharpa {group} sensor samples")
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    return (points.reshape(-1, 3).astype(np.float64) * 1e-3,
            (-normals / (lengths + 1e-12)).reshape(-1, 3))


def _pad(model: mujoco.MjModel, side: str, finger: str,
         points: np.ndarray, directions: np.ndarray) -> _Pad:
    name = f"{side}_{finger}_DP"
    bodies = [body for body in range(model.nbody)
              if (model.body(body).name or "").split("__")[-1] == name]
    if len(bodies) != 1:
        raise ValueError(f"Expected one {name} body, found {len(bodies)}")
    body = bodies[0]
    visual = [geom for geom in range(model.ngeom)
              if model.geom_bodyid[geom] == body
              and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
              and model.geom_contype[geom] == 0
              and model.geom_conaffinity[geom] == 0
              and "elastomer" in (model.mesh(model.geom_dataid[geom]).name or "").lower()]
    if len(visual) != 1:
        raise ValueError(f"Expected one visual elastomer mesh on {name}, found {len(visual)}")
    geom = visual[0]
    mesh = int(model.geom_dataid[geom])
    mesh_rotation = _rotation(model.mesh_quat[mesh])
    visual_rotation = _rotation(model.geom_quat[geom]) @ mesh_rotation.T
    visual_origin = model.geom_pos[geom] - visual_rotation @ model.mesh_pos[mesh]
    sensor_frame = np.eye(3)
    if side == "right" and visual_rotation[0, 1] > 0:
        sensor_frame[1, 1] = -1
        sensor_frame[2, 2] = -1
    local_points = points @ sensor_frame @ visual_rotation.T + visual_origin
    local_directions = directions @ sensor_frame @ visual_rotation.T
    center = (local_points.min(axis=0) + local_points.max(axis=0)) * 0.5
    radius = float(np.linalg.norm(local_points - center, axis=1).max())
    return _Pad(body, local_points, local_directions, center, radius)


def _box_depth(points: np.ndarray, directions: np.ndarray,
               half_sizes: np.ndarray) -> np.ndarray:
    """Return ray exit depth only for starts inside an oriented box."""
    inside = np.all(np.abs(points) <= half_sizes, axis=1)
    depth = np.zeros(len(points), dtype=np.float64)
    if not inside.any():
        return depth
    selected = directions[inside]
    limit = np.where(selected > 1e-12, half_sizes - points[inside],
                     np.where(selected < -1e-12, -half_sizes - points[inside], np.inf))
    exits = np.min(np.divide(limit, selected, out=np.full_like(limit, np.inf),
                             where=np.abs(selected) > 1e-12), axis=1)
    depth[inside] = np.where((exits > 0) & (exits <= _MAX_DEPTH_M), exits, 0)
    return depth


def _inside(points: np.ndarray, kind: int, size: np.ndarray) -> np.ndarray:
    """Identify samples inside a supported geom in its local frame."""
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return np.all(np.abs(points) <= size, axis=1)
    radial = np.sum(points[:, :2] ** 2, axis=1)
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return (radial <= size[0] ** 2) & (np.abs(points[:, 2]) <= size[1])
    axial = np.maximum(np.abs(points[:, 2]) - size[1], 0)
    return radial + axial ** 2 <= size[0] ** 2


def _cylinder_depth(points: np.ndarray, directions: np.ndarray,
                    size: np.ndarray) -> np.ndarray:
    """Return positive ray exit depth for points inside a finite z cylinder."""
    depth = np.zeros(len(points), dtype=np.float64)
    inside = _inside(points, mujoco.mjtGeom.mjGEOM_CYLINDER, size)
    if not inside.any():
        return depth
    point = points[inside]
    direction = directions[inside]
    radial_speed = np.sum(direction[:, :2] ** 2, axis=1)
    projection = np.sum(point[:, :2] * direction[:, :2], axis=1)
    discriminant = projection ** 2 + radial_speed * (size[0] ** 2 -
                                                     np.sum(point[:, :2] ** 2, axis=1))
    side = np.divide(-projection + np.sqrt(np.maximum(discriminant, 0)), radial_speed,
                     out=np.full(len(point), np.inf), where=radial_speed > 1e-24)
    cap = np.divide(np.where(direction[:, 2] > 0, size[1] - point[:, 2],
                             -size[1] - point[:, 2]), direction[:, 2],
                    out=np.full(len(point), np.inf), where=np.abs(direction[:, 2]) > 1e-12)
    exits = np.minimum(side, cap)
    depth[inside] = np.where((exits > 0) & (exits <= _MAX_DEPTH_M), exits, 0)
    return depth


def _capsule_depth(points: np.ndarray, directions: np.ndarray,
                   size: np.ndarray) -> np.ndarray:
    """Return positive ray exit depth for a z capsule with hemispherical ends."""
    depth = np.zeros(len(points), dtype=np.float64)
    inside = _inside(points, mujoco.mjtGeom.mjGEOM_CAPSULE, size)
    if not inside.any():
        return depth
    point = points[inside]
    direction = directions[inside]
    speed = np.sum(direction ** 2, axis=1)
    radial_speed = np.sum(direction[:, :2] ** 2, axis=1)
    projection = np.sum(point[:, :2] * direction[:, :2], axis=1)
    discriminant = projection ** 2 + radial_speed * (size[0] ** 2 -
                                                     np.sum(point[:, :2] ** 2, axis=1))
    side = np.divide(-projection + np.sqrt(np.maximum(discriminant, 0)), radial_speed,
                     out=np.full(len(point), np.inf), where=radial_speed > 1e-24)
    side_z = point[:, 2] + np.where(np.isfinite(side), side, 0) * direction[:, 2]
    side = np.where(np.isfinite(side) & (np.abs(side_z) <= size[1]), side, np.inf)
    exits = side
    for sign in (-1, 1):
        offset = point - np.array([0, 0, sign * size[1]])
        dot = np.sum(offset * direction, axis=1)
        sphere_discriminant = dot ** 2 + speed * (size[0] ** 2 -
                                                 np.sum(offset ** 2, axis=1))
        sphere = np.divide(-dot + np.sqrt(np.maximum(sphere_discriminant, 0)), speed,
                           out=np.full(len(point), np.inf), where=speed > 1e-24)
        sphere_z = point[:, 2] + np.where(np.isfinite(sphere), sphere, 0) * direction[:, 2]
        valid = ((sphere_discriminant >= 0) & np.isfinite(sphere) &
                 (sign * sphere_z >= size[1]))
        exits = np.minimum(exits, np.where(valid, sphere, np.inf))
    depth[inside] = np.where((exits > 0) & (exits <= _MAX_DEPTH_M), exits, 0)
    return depth


_DEPTH = {
    mujoco.mjtGeom.mjGEOM_BOX: _box_depth,
    mujoco.mjtGeom.mjGEOM_CYLINDER: _cylinder_depth,
    mujoco.mjtGeom.mjGEOM_CAPSULE: _capsule_depth,
}


def _target_geoms(model: mujoco.MjModel) -> tuple[int, ...]:
    """Select active stand and bottle/cap collision geoms, rejecting unknown shapes."""
    stand = {body for name in STAND
             if (body := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)) >= 0}
    roots = {body for name in ("bottle", "cap")
             if (body := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)) >= 0}
    paired = set(map(int, model.pair_geom1)) | set(map(int, model.pair_geom2))
    selected = []
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        if (body not in stand and int(model.body_rootid[body]) not in roots) or not (
                model.geom_contype[geom] or model.geom_conaffinity[geom] or geom in paired):
            continue
        kind = int(model.geom_type[geom])
        if kind not in _DEPTH:
            raise ValueError(f"Unsupported tactile target geom {model.geom(geom).name or geom}: "
                             f"{mujoco.mjtGeom(kind).name}; only box, cylinder, "
                             "and capsule are supported")
        selected.append(geom)
    if not selected:
        raise ValueError("Scene contains no supported stand or bottle/cap collision geoms for Sharpa tacmap")
    return tuple(selected)


def _quantize_blur(depth: np.ndarray) -> np.ndarray:
    millimeters = depth.reshape(_SIZE, _SIZE) * 1e3
    levels = np.where(millimeters < 0.5, millimeters / 0.005,
                      (millimeters - 0.5) / 0.03 + 100)
    image = np.clip(levels, 0, 255).astype(np.uint8).astype(np.float64)
    offsets = np.arange(-_BLUR_RADIUS, _BLUR_RADIUS + 1)
    kernel = np.exp(-0.5 * (offsets / _BLUR_SIGMA) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(image, ((_BLUR_RADIUS, _BLUR_RADIUS), (0, 0)), mode="reflect")
    vertical = sum(weight * padded[index:index + _SIZE]
                   for index, weight in enumerate(kernel))
    padded = np.pad(vertical, ((0, 0), (_BLUR_RADIUS, _BLUR_RADIUS)), mode="reflect")
    blurred = sum(weight * padded[:, index:index + _SIZE]
                  for index, weight in enumerate(kernel))
    return np.rint(blurred).clip(0, 255).astype(np.uint8)


class Tacmap:
    """Render ten real Sharpa sensor grids against stand and passive object geoms.

    Args:
        model: Compiled MuJoCo scene with left and right Sharpa distal bodies,
            visual elastomer meshes, and collidable stand or bottle/cap geoms.
        sensor_dir: Directory containing official TH and 4F point/normal arrays
            in millimeters. No file is modified.

    Raises:
        ValueError: Required sensor assets or target geoms are absent, or a
            selected target geom has an unsupported collision shape.
        OSError: A required sensor array cannot be loaded.
    """

    def __init__(self, model: mujoco.MjModel, sensor_dir: Path) -> None:
        self.model = model
        sensor_dir = Path(sensor_dir)
        grids = {group: _sensor(sensor_dir, group) for group in ("TH", "4F")}
        self._pads = []
        for side in _SIDES:
            for finger in _FINGERS:
                group = "TH" if finger == "thumb" else "4F"
                self._pads.append(_pad(model, side, finger, *grids[group]))
        self._targets = _target_geoms(model)
        self._boxes = tuple(geom for geom in self._targets
                            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX)

    def sample(self, data: mujoco.MjData) -> np.ndarray:
        """Sample current geometric penetration, without using contact forces.

        Args:
            data: MuJoCo state after ``mj_forward`` or ``mj_step`` for this model.

        Returns:
            ``uint8 [10, 240, 240]``; left then right, thumb, index, middle,
            ring, pinky. Pixel axes follow the original official NPY grid.
            Values are official piecewise depth quantization and 9-pixel Gaussian
            blur (sigma 1.5); zero where no sensor point penetrates a target.
        """
        return self._sample(data, include_diagnostics=False)[0]

    def sample_with_diagnostics(
            self, data: mujoco.MjData) -> tuple[np.ndarray, tuple[FingerContact, ...]]:
        """Return tactile maps and geometric contact diagnostics for each finger.

        Args:
            data: MuJoCo state after ``mj_forward`` or ``mj_step`` for this model.

        Returns:
            A ``uint8 [10, 240, 240]`` array and ten `FingerContact` records
            in left/right thumb-to-pinky order. Overlap is counted before the
            15 mm ray-depth filter; these are geometric, not force measurements.
        """
        return self._sample(data, include_diagnostics=True)

    def _sample(self, data: mujoco.MjData, *, include_diagnostics: bool
                ) -> tuple[np.ndarray, tuple[FingerContact, ...]]:
        output = np.zeros((10, _SIZE, _SIZE), dtype=np.uint8)
        diagnostics = []
        for index, pad in enumerate(self._pads):
            body_rotation = data.xmat[pad.body].reshape(3, 3)
            center = data.xpos[pad.body] + body_rotation @ pad.center
            candidates = []
            for geom in self._targets:
                kind = int(self.model.geom_type[geom])
                size = self.model.geom_size[geom]
                bound = (np.linalg.norm(size) if kind == mujoco.mjtGeom.mjGEOM_BOX
                         else np.hypot(size[0], size[1]) if kind == mujoco.mjtGeom.mjGEOM_CYLINDER
                         else size[0] + size[1])
                if np.linalg.norm(center - data.geom_xpos[geom]) > (
                        pad.radius + bound):
                    continue
                candidates.append(geom)
            if not candidates:
                if include_diagnostics:
                    diagnostics.append(FingerContact(
                        side=_SIDES[index // len(_FINGERS)],
                        finger=_FINGERS[index % len(_FINGERS)],
                        candidate_geoms=0, overlapping_grid_points=0,
                        valid_depth_points=0, max_raw_depth_m=0.0,
                        active_geoms=(), nonzero_pixels=0, max_pixel=0,
                    ))
                continue
            world_points = pad.points @ body_rotation.T + data.xpos[pad.body]
            world_directions = pad.directions @ body_rotation.T
            depth = np.zeros(len(pad.points), dtype=np.float64)
            if include_diagnostics:
                overlap = np.zeros(len(pad.points), dtype=bool)
                active = []
            for geom in candidates:
                rotation = data.geom_xmat[geom].reshape(3, 3)
                local_points = (world_points - data.geom_xpos[geom]) @ rotation
                local_directions = world_directions @ rotation
                kind = int(self.model.geom_type[geom])
                size = self.model.geom_size[geom]
                if include_diagnostics:
                    overlap |= _inside(local_points, kind, size)
                geom_depth = _DEPTH[kind](local_points, local_directions, size)
                if np.any(geom_depth):
                    if include_diagnostics:
                        active.append(self.model.geom(geom).name or str(geom))
                    depth = np.maximum(depth, geom_depth)
            if np.any(depth):
                output[index] = _quantize_blur(depth)
            if include_diagnostics:
                diagnostics.append(FingerContact(
                    side=_SIDES[index // len(_FINGERS)], finger=_FINGERS[index % len(_FINGERS)],
                    candidate_geoms=len(candidates),
                    overlapping_grid_points=int(np.count_nonzero(overlap)),
                    valid_depth_points=int(np.count_nonzero(depth)),
                    max_raw_depth_m=float(depth.max()), active_geoms=tuple(active),
                    nonzero_pixels=int(np.count_nonzero(output[index])),
                    max_pixel=int(output[index].max()),
                ))
        return output, tuple(diagnostics)
