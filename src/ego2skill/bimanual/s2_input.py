"""Normalize S2 training rows and render four π0.5 image inputs."""

from pathlib import Path

import cv2
import h5py
import numpy as np

from ego2skill.touchwam.action_contract import encode72
from .s2_data import CAMERAS, S2Window, read_window
from .s2_policy import IMAGE_KEYS


def fit_statistics(paths: list[Path], horizon: int) -> dict:
    """Fit state and action normalization on training recordings only.

    Args:
        paths: Distinct complete S2 v2 training episodes.
        horizon: Number of transitions per anchor-relative policy window.

    Returns:
        JSON-compatible center and scale vectors of lengths 58 and 72.

    Raises:
        ValueError: Missing, duplicated or invalid episode rows.
    """
    if not paths or horizon < 1 or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Expected distinct S2 training episodes")
    states = []
    actions = []
    for path in paths:
        read_window(path, 0, 1)
        with h5py.File(path, "r") as archive:
            current = archive["robot/qpos"][:]
            following = archive["robot/next_qpos"][:]
            commands = archive["action/commanded"][:]
        count = len(current) - horizon + 1
        if count < 1:
            raise ValueError(f"S2 training episode shorter than horizon: {path}")
        states.append(current[:count])
        actions.append(np.stack([encode72(current[start], commands[start:start + horizon],
                                          following[start:start + horizon])
                                 for start in range(count)]))

    def describe(rows: list[np.ndarray]) -> dict[str, list[float]]:
        values = np.concatenate(rows).reshape(-1, rows[0].shape[-1]).astype(np.float64)
        low, high = values.min(axis=0), values.max(axis=0)
        center = (low + high) / 2
        scale = np.maximum((high - low) / 2, 1e-6)
        return dict(center=center.tolist(), scale=scale.tolist())

    return dict(schema="s2_pi05_anchor72_v1", frequency_hz=20,
                state=describe(states), action=describe(actions))


def _image(jpeg: bytes) -> np.ndarray:
    encoded = np.frombuffer(jpeg, dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Could not decode S2 camera JPEG")
    return cv2.cvtColor(cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def _tactile(maps: np.ndarray) -> np.ndarray:
    if maps.shape != (10, 240, 240) or maps.dtype != np.uint8:
        raise ValueError("Expected ten S2 uint8 fingertip maps [240,240]")
    canvas = np.zeros((224, 224), dtype=np.uint8)
    for index, sensor in enumerate(maps):
        row, column = divmod(index, 4)
        canvas[row * 56:(row + 1) * 56, column * 56:(column + 1) * 56] = cv2.resize(
            sensor, (56, 56), interpolation=cv2.INTER_AREA)
    return np.repeat(canvas[..., None], 3, axis=-1)


def prepare_batch(windows: list[S2Window], statistics: dict, prompt: str) -> dict:
    """Decode and tokenize a batch for the S2 four-view OpenPI adapter.

    Args:
        windows: Aligned S2 windows of equal action horizon.
        statistics: ``fit_statistics`` output from training episodes only.
        prompt: Nonempty language instruction for the π0.5 tokenizer.

    Returns:
        Four uint8 images ``[B,224,224,3]``, normalized state ``[B,58]``
        and actions ``[B,H,72]``, tokens, physical FK targets, and normalization
        vectors. The fourth image tiles ten tactile maps with two empty tiles.

    Raises:
        ValueError: Invalid statistics, empty windows, or truncated prompt.
    """
    from openpi.models.tokenizer import PaligemmaTokenizer

    if not windows or not prompt.strip() or statistics.get("schema") != "s2_pi05_anchor72_v1":
        raise ValueError("Expected S2 windows, matching statistics and prompt")
    state_center = np.asarray(statistics["state"]["center"], dtype=np.float32)
    state_scale = np.asarray(statistics["state"]["scale"], dtype=np.float32)
    action_center = np.asarray(statistics["action"]["center"], dtype=np.float32)
    action_scale = np.asarray(statistics["action"]["scale"], dtype=np.float32)
    if (state_center.shape != (58,) or state_scale.shape != (58,)
            or action_center.shape != (72,) or action_scale.shape != (72,)
            or not all(np.isfinite(array).all() for array in
                       (state_center, state_scale, action_center, action_scale))
            or np.any(state_scale <= 0) or np.any(action_scale <= 0)):
        raise ValueError("Invalid S2 normalization dimensions or scales")
    states = np.stack([window.state for window in windows])
    actions = np.stack([window.actions for window in windows])
    following = np.stack([window.next_joints for window in windows])
    normalized = (states - state_center) / state_scale
    tokenizer = PaligemmaTokenizer(max_len=256)
    tokens, masks = map(np.stack, zip(*(tokenizer.tokenize(prompt, state)
                                         for state in normalized), strict=True))
    if masks[:, -1].any():
        raise ValueError("S2 state prompt was truncated")
    images = {camera: np.stack([_image(window.rgb_jpeg[camera]) for window in windows])
              for camera in CAMERAS}
    images[IMAGE_KEYS[-1]] = np.stack([_tactile(window.tactile_maps) for window in windows])
    return dict(images=images, state=normalized.astype(np.float32),
                actions=((actions - action_center) / action_scale).astype(np.float32),
                tokens=tokens.astype(np.int32), token_mask=masks,
                anchor_joints=states, next_joints=following,
                action_center=action_center, action_scale=action_scale)
