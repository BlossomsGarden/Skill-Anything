"""Native camera layout and S2 bottle-task endpoint framing checks."""

import mujoco
import numpy as np


SOURCES = ("rgbd_high_cam", "left_wrist_cam", "right_wrist_cam")
HEIGHT = 256
WIDTH = 320
EDGE_MARGIN_PX = 16
_PARTS = ("hand_C_MC", "thumb_DP", "index_DP", "middle_DP", "ring_DP", "pinky_DP")


def project_hands(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Project both palms and distal links into the unmodified head camera.

    Args:
        model: S2 with a centered perspective head camera.
        data: Forward-evaluated state of the same model.

    Returns:
        Pixel coordinates [left/right, palm + five distal origins, u/v],
        shape (2, 6, 2). Projection does not test for occlusion.

    Raises:
        ValueError: A landmark is behind the head camera or is nonfinite.
    """
    camera = data.camera(SOURCES[0])
    points = np.array([[data.body(f"{side}_{part}").xpos for part in _PARTS]
                       for side in ("left", "right")])
    local = (points - camera.xpos) @ camera.xmat.reshape(3, 3)
    if not np.isfinite(local).all() or np.any(local[..., 2] >= 0):
        raise ValueError("Invalid hand depth in S2 head camera")
    focal = HEIGHT / (2 * np.tan(np.deg2rad(model.cam_fovy[camera.id]) / 2))
    return [WIDTH / 2, HEIGHT / 2] + local[..., :2] / -local[..., 2:] * [focal, -focal]


def hands_framed(pixels: np.ndarray) -> bool:
    """Check the shared start/return margin and left/right palm ordering."""
    return bool(pixels.shape == (2, 6, 2)
                and np.all(pixels >= EDGE_MARGIN_PX)
                and np.all(pixels < np.array([WIDTH, HEIGHT]) - EDGE_MARGIN_PX)
                and pixels[0, 0, 0] < WIDTH / 2 < pixels[1, 0, 0])
