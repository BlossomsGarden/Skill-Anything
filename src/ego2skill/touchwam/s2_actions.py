"""Map S2 joint targets to mixed relative-arm and absolute-hand actions.

The 58-channel input order is ``s2._layout(model)["active"]``: left arm,
right arm, left hand, right hand. The 80-slot representation uses the named
22-joint Sharpa hand order without the two inactive Bench2Dex omissions.
"""

import numpy as np

from ego2skill.bimanual.safety_postprocess import decode_mixed_actions


_HAND_SUFFIXES = (
    "thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
    "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
    "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
    "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
    "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP",
)
JOINT_NAMES = tuple(
    [f"Joint{index}_{side}" for side in ("L", "R") for index in range(1, 8)]
    + [f"{side}_{suffix}" for side in ("left", "right") for suffix in _HAND_SUFFIXES]
)

_SLOTS = np.r_[0:7, 34:41, 10:32, 44:66]
MASK = np.zeros(80, dtype=bool)
MASK[_SLOTS] = True
MASK.flags.writeable = False


def _array(values: np.ndarray, width: int, label: str) -> np.ndarray:
    array = np.asarray(values)
    if (array.ndim < 1 or array.shape[-1] != width
            or not (np.issubdtype(array.dtype, np.floating) or np.issubdtype(array.dtype, np.integer))):
        raise ValueError(f"{label} must be a numeric array with last dimension {width}")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} contains non-finite values")
    return array


def encode(state: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Encode sequential arm increments and absolute finger targets.

    Args:
        state: Joint angles in `JOINT_NAMES` order, shape ``(..., 58)``.
        targets: Desired joint angles, shape ``(..., T, 58)`` with the same
            leading batch dimensions. The first arm target uses `state`;
            subsequent targets use the preceding target as their reference.

    Returns:
        Mixed actions of shape ``(..., T, 58)``: 14 arm deltas in radians,
        followed by 44 absolute hand angles in radians. Physical corrections
        can be applied to targets before encoding or after decoding.

    Raises:
        ValueError: Shapes or numeric values are invalid.
    """
    anchor = _array(state, 58, "state")
    desired = _array(targets, 58, "targets")
    if desired.ndim != anchor.ndim + 1 or desired.shape[:-2] != anchor.shape[:-1]:
        raise ValueError("targets must have state batch dimensions followed by T and 58")
    actions = desired.astype(np.result_type(anchor.dtype, desired.dtype, np.float32), copy=True)
    if desired.shape[-2]:
        actions[..., 0, :14] -= anchor[..., :14]
        actions[..., 1:, :14] -= desired[..., :-1, :14]
    return actions


def decode(state: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Recover absolute joint targets from the measured anchor and actions.

    Args:
        state: Joint angles in `JOINT_NAMES` order, shape ``(..., 58)``.
        actions: Mixed actions, shape ``(..., T, 58)`` with the same batch
            dimensions as `state`.

    Returns:
        Absolute joint targets of shape ``(..., T, 58)``. Arm increments
        accumulate from `state`; this does not clip joint limits or apply a
        robot controller.

    Raises:
        ValueError: Shapes or numeric values are invalid.
    """
    anchor = _array(state, 58, "state")
    encoded = _array(actions, 58, "actions")
    if encoded.ndim != anchor.ndim + 1 or encoded.shape[:-2] != anchor.shape[:-1]:
        raise ValueError("actions must have state batch dimensions followed by T and 58")
    return decode_mixed_actions(anchor, encoded, np.arange(14))


def pack(values: np.ndarray) -> np.ndarray:
    """Place S2 joints into the 80 TouchWAM slots, filling unused slots with zero.

    Args:
        values: Numeric array of shape ``(..., 58)`` in `JOINT_NAMES` order.

    Returns:
        Same leading dimensions with 80 channels. Left/right arms occupy
        ``0:7``/``34:41``; left/right hands occupy ``10:32``/``44:66``.
    """
    source = _array(values, 58, "values")
    packed = np.zeros((*source.shape[:-1], 80), dtype=source.dtype)
    packed[..., _SLOTS] = source
    return packed


def unpack(values: np.ndarray) -> np.ndarray:
    """Extract S2 joints from 80 slots in `JOINT_NAMES` order.

    Args:
        values: Numeric array of shape ``(..., 80)``. Inactive slots are ignored.

    Returns:
        Same leading dimensions with 58 channels.
    """
    return _array(values, 80, "values")[..., _SLOTS].copy()
