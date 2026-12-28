"""Retarget bottle-video OpenPose hands to floating S2 wrists and finger joints."""

from copy import deepcopy
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image
from scipy.optimize import least_squares

from ego2skill.touchwam.s2 import _layout


_SIDES = ("left", "right")
_FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _read_tracks(tracks: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(tracks, allow_pickle=False) as archive:
        points = np.asarray(archive["joints_camera_m"], dtype=float)
        valid = archive["valid"]
        if "sides" in archive and not np.array_equal(archive["sides"], _SIDES):
            raise ValueError("Expected left, right hand tracks")
    if points.ndim != 4 or points.shape[1:] != (2, 21, 3) or not len(points):
        raise ValueError(f"Expected joints_camera_m[T,2,21,3], got {points.shape}")
    if valid.shape != points.shape[:2] or valid.dtype != np.bool_:
        raise ValueError("Expected boolean valid[T,2]")
    valid &= np.isfinite(points).all(axis=(2, 3)) & (points[..., 2] > 0).all(axis=2)
    return points, valid


def _visibility(tracks: Path, shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    with np.load(tracks, allow_pickle=False) as archive:
        masks = {key: archive[key] for key in ("in_frame", "usable") if key in archive}
    for key, mask in masks.items():
        if mask.shape != (*shape, 21) or mask.dtype != np.bool_:
            raise ValueError(f"Expected boolean {key}[T,2,21]")
    if len(masks) == 2 and np.any(masks["usable"] & ~masks["in_frame"]):
        raise ValueError("Usable landmarks must project inside the source frame")
    return masks


def _palm_axes(wrist: np.ndarray, index: np.ndarray, pinky: np.ndarray) -> np.ndarray | None:
    """Build the HaWoR palm basis from either robot or camera landmarks."""
    across = index - pinky
    along = (index + pinky) / 2 - wrist
    width = np.linalg.norm(across)
    if width < 1e-6:
        return None
    across /= width
    normal = np.cross(across, along)
    length = np.linalg.norm(normal)
    if length < 1e-6:
        return None
    normal /= length
    return np.column_stack((across, np.cross(normal, across), normal))


class _Hand:
    """Match three unit bone directions per digit using a private FK state."""

    def __init__(self, model: mujoco.MjModel, layout: dict, side: str):
        self.model = model
        self.data = mujoco.MjData(model)
        names = layout["groups"]["hand_L" if side == "left" else "hand_R"]
        indices = [layout["active"].index(name) for name in names]
        self.bounds = np.asarray(layout["bounds_rad"])[indices]
        self.qpos = np.asarray(layout["qpos_indices"])[indices]
        self.palm = model.body(f"{side}_hand_C_MC").id
        links = []
        for finger in _FINGERS:
            segments = ("MC", "PP", "DP") if finger == "thumb" else ("PP", "MP", "DP")
            links.extend(model.body(f"{side}_{finger}_{segment}").id for segment in segments)
        self.links = np.asarray(links)
        self.local = np.zeros((15, 3))
        self.local[:, 0] = 1
        thumb = model.body(f"{side}_thumb_MCP_VL").pos
        self.local[0] = thumb / np.linalg.norm(thumb)
        self.joints = np.array([model.joint(name).id for name in names])
        self.affected = np.zeros((15, 22), dtype=bool)
        for row, body in enumerate(links):
            while body != self.palm:
                if body == 0:
                    raise ValueError(f"Link outside {side} hand subtree")
                self.affected[row] |= model.jnt_bodyid[self.joints] == body
                body = model.body_parentid[body]
        mujoco.mj_kinematics(model, self.data)
        self.basis = _palm_axes(self.data.xpos[self.palm], self.data.xpos[links[3]],
                                self.data.xpos[links[12]])
        if self.basis is None:
            raise ValueError(f"Degenerate {side} S2 palm")
        self.rotation = self.data.xmat[self.palm].reshape(3, 3).copy()

    def _directions(self, pose: np.ndarray) -> np.ndarray:
        self.data.qpos[self.qpos] = pose
        mujoco.mj_kinematics(self.model, self.data)
        return np.einsum("nij,nj->ni", self.data.xmat[self.links].reshape(-1, 3, 3), self.local)

    def _jacobian(self, pose: np.ndarray, _target: np.ndarray) -> np.ndarray:
        directions = self._directions(pose)
        axes = self.data.xaxis[self.joints]
        derivative = np.cross(axes[None, :, :], directions[:, None, :])
        derivative *= self.affected[:, :, None]
        return derivative.transpose(0, 2, 1).reshape(45, 22)

    def _residual(self, pose: np.ndarray, target: np.ndarray) -> np.ndarray:
        return (self._directions(pose) - target).ravel()

    def fit(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Return bounded finger radians and camera-frame S2 wrist xyz/wxyz."""
        basis = _palm_axes(points[0], points[5], points[17])
        bones = np.diff(points[1:].reshape(5, 4, 3), axis=1).reshape(15, 3)
        lengths = np.linalg.norm(bones, axis=1, keepdims=True)
        if basis is None or np.any(lengths < 1e-6):
            return None
        to_camera = basis @ self.basis.T
        target = (bones / lengths) @ to_camera
        result = least_squares(
            self._residual, self.bounds.mean(axis=1),
            jac=self._jacobian, args=(target,), bounds=self.bounds.T, method="dogbox",
            max_nfev=40, ftol=1e-6, gtol=1e-6,
        )
        if not result.success or not np.isfinite(result.x).all():
            return None
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, (to_camera @ self.rotation).ravel())
        return result.x, np.r_[points[0], quaternion]


def _estimate(model: mujoco.MjModel, points: np.ndarray,
              valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    layout = _layout(model)
    fingers = np.full((*valid.shape, 22), np.nan)
    wrists = np.full((*valid.shape, 7), np.nan)
    for side, name in enumerate(_SIDES):
        hand = _Hand(model, layout, name)
        for frame in np.flatnonzero(valid[:, side]):
            result = hand.fit(points[frame, side])
            if result is not None:
                fingers[frame, side], wrists[frame, side] = result
    return fingers, wrists


def retarget_hands(model: mujoco.MjModel, tracks: Path, output: Path) -> None:
    """Write hand_replay.npz on the original frame clock in left/right order.

    Args:
        model: White fixed S2 model from build_bottle_s2.
        tracks: Path to hand_tracks.npz. Each valid MANO estimate supplies
            all 21 landmarks, including inferred occluded joints.
        output: Existing directory. finger_rad[T,2,22] follows the S2 layout
            hand groups. wrist_camera[T,2,7] is the hand_C_MC pose in OpenCV
            metres and wxyz. Invalid or unsolved rows have valid=False and NaNs.
            Validity means IK convergence, not visibility. Source in_frame and
            usable masks, when present, keep their original [T,2,21] axes.

    Raises:
        ValueError: The track or model layout is incompatible.
        FileExistsError: The replay file already exists.
    """
    points, valid = _read_tracks(tracks)
    masks = _visibility(tracks, valid.shape)
    fingers, wrists = _estimate(model, points, valid)
    with (output / "hand_replay.npz").open("xb") as stream:
        np.savez_compressed(stream, finger_rad=fingers, valid=np.isfinite(fingers).all(axis=2),
                            wrist_camera=wrists, **masks)


def _preview_model(model: mujoco.MjModel) -> mujoco.MjModel:
    """Isolate the visual mesh groups for each hand on a private model."""
    preview = deepcopy(model)
    preview.geom_group[:] = 0
    for group, name in enumerate(_SIDES, start=1):
        palm = model.body(f"{name}_hand_C_MC").id
        subtree = np.zeros(model.nbody, dtype=bool)
        subtree[palm] = True
        for body in range(palm + 1, model.nbody):
            subtree[body] = subtree[model.body_parentid[body]]
        visible = subtree[model.geom_bodyid] & (model.geom_group == 1)
        if not visible.any():
            raise ValueError(f"Missing {name} S2 hand visuals")
        preview.geom_group[visible] = group
    return preview


def _tile(renderer: mujoco.Renderer, hand: _Hand, pose: np.ndarray,
          side: int, frame: int, in_frame: int | None) -> np.ndarray:
    label = f"{_SIDES[side].upper()}   #{frame}"
    if in_frame is not None:
        label += f"   IN: {in_frame}/21"
    if np.isfinite(pose).all():
        hand.data.qpos[hand.qpos] = pose
        mujoco.mj_forward(hand.model, hand.data)
        visible = hand.model.geom_group == side + 1
        positions = hand.data.geom_xpos[visible] - hand.data.xpos[hand.palm]
        hand.data.geom_xpos[visible] = positions @ hand.rotation
        rotations = hand.data.geom_xmat[visible].reshape(-1, 3, 3)
        hand.data.geom_xmat[visible] = (hand.rotation.T @ rotations).reshape(-1, 9)
        options = mujoco.MjvOption()
        options.geomgroup[:] = 0
        options.geomgroup[side + 1] = 1
        options.sitegroup[:] = 0
        camera = mujoco.MjvCamera()
        camera.lookat[:] = (0.035, 0, 0.095)
        camera.azimuth = 155 if side == 0 else 205
        camera.elevation = -12
        camera.distance = 0.15 / np.tan(np.deg2rad(hand.model.vis.global_.fovy / 2))
        renderer.update_scene(hand.data, camera=camera, scene_option=options)
        image = renderer.render()
        if np.ptp(image) < 2:
            raise ValueError(f"Blank hand render for {label}; check the OpenGL device")
    else:
        image = np.full((240, 240, 3), (24, 26, 32), np.uint8)
        cv2.putText(image, "INVALID", (73, 126), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 166, 113), 2, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (239, 26), (24, 26, 32), -1)
    cv2.putText(image, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (207, 225, 246), 1, cv2.LINE_AA)
    return image


def render_hands(model: mujoco.MjModel, tracks: Path, output: Path) -> None:
    """Render hand_replay.jpg as paired canonical wrist views with frame IDs.

    Args:
        model: White fixed S2 model from build_bottle_s2.
        tracks: Path to hand_tracks.npz. Sampling includes each observed
            validity pattern and evenly spaced frames across the source.
        output: Existing directory for the contact sheet. The preview can
            run independently of retarget_hands.

    Raises:
        ValueError: The tracks or hand visuals are incompatible.
        FileExistsError: The contact sheet already exists.
    """
    points, valid = _read_tracks(tracks)
    in_frame = _visibility(tracks, valid.shape).get("in_frame")
    _, examples = np.unique(valid, axis=0, return_index=True)
    steps = np.unique(np.r_[examples, np.linspace(0, len(valid) - 1, 8).round().astype(int)])
    if in_frame is not None:
        partial = valid & (in_frame.sum(axis=2) < 11)
        starts = partial & ~np.vstack((np.zeros((1, 2), dtype=bool), partial[:-1]))
        steps = np.union1d(steps, np.flatnonzero(starts.any(axis=1))[:6])
    fingers, _ = _estimate(model, points[steps], valid[steps])
    preview = _preview_model(model)
    layout = _layout(preview)
    hands = [_Hand(preview, layout, name) for name in _SIDES]
    tiles = []
    with mujoco.Renderer(preview, height=240, width=240) as renderer:
        for frame, poses in zip(steps, fingers):
            tiles.append(np.hstack([_tile(renderer, hand, poses[side], side, frame,
                                         None if in_frame is None else int(in_frame[frame, side].sum()))
                                    for side, hand in enumerate(hands)]))
    if len(tiles) > 1 and len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    columns = min(2, len(tiles))
    rows = [np.hstack(tiles[start:start + columns]) for start in range(0, len(tiles), columns)]
    with (output / "hand_replay.jpg").open("xb") as stream:
        Image.fromarray(np.vstack(rows)).save(stream, format="JPEG", quality=95)
