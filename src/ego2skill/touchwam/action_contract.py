"""Encode S2 arm motion and position-control residuals for a fixed window anchor.

The 72 policy channels are distinct from the scene's 72 generalized positions.
They comprise 14 measured arm offsets, 44 absolute finger commands and 14
command-minus-measured arm residuals, all in radians.
"""

import numpy as np


def _joint_array(values: np.ndarray, width: int, label: str) -> np.ndarray:
    array = np.asarray(values)
    if (array.ndim < 1 or array.shape[-1] != width
            or not (np.issubdtype(array.dtype, np.floating)
                    or np.issubdtype(array.dtype, np.integer))
            or not np.isfinite(array).all()):
        raise ValueError(f"{label} must be finite numeric joints with last dimension {width}")
    return array


def encode72(anchor: np.ndarray, commands: np.ndarray,
             next_states: np.ndarray) -> np.ndarray:
    """Encode a sampled command window relative to one measured start state.

    Args:
        anchor: Measured S2 joints ``[..., 58]`` at the window start, in left
            arm, right arm, left hand, right hand order.
        commands: Actually applied joint position controls ``[..., T, 58]``.
            Arm channels may include velocity or gravity feedforward.
        next_states: Measured joints ``[..., T, 58]`` after each corresponding
            transition at the recording rate (20 or 30 Hz).

    Returns:
        Actions ``[..., T, 72]``. Channels 0:14 are measured arm positions
        minus the *same* window anchor; 14:58 are absolute hand controls;
        58:72 are applied arm controls minus measured post-command positions.
        The residual has radian units and is not a measured force in newtons.

    Raises:
        ValueError: Shapes or values are inconsistent.
    """
    start = _joint_array(anchor, 58, "anchor")
    applied = _joint_array(commands, 58, "commands")
    measured = _joint_array(next_states, 58, "next_states")
    if (applied.shape != measured.shape or applied.ndim != start.ndim + 1
            or applied.shape[:-2] != start.shape[:-1]):
        raise ValueError("commands and next_states must share anchor batch dimensions and T,58")
    dtype = np.result_type(start.dtype, applied.dtype, measured.dtype, np.float32)
    actions = np.empty((*applied.shape[:-1], 72), dtype=dtype)
    actions[..., :14] = measured[..., :14] - start[..., None, :14]
    actions[..., 14:58] = applied[..., 14:58]
    actions[..., 58:72] = applied[..., :14] - measured[..., :14]
    return actions


def decode72(anchor: np.ndarray, actions: np.ndarray,
             residual_scale: float = 1.0) -> np.ndarray:
    """Reconstruct absolute S2 position commands without stepwise accumulation.

    Args:
        anchor: Measured S2 joints ``[..., 58]`` at the window start.
        actions: Predicted physical-unit actions ``[..., T, 72]``.
        residual_scale: Nonnegative calibrated multiplier on the arm position
            residual. Exactly one reproduces the recorded applied command;
            this function does not add controller feedforward again.

    Returns:
        Absolute position commands ``[..., T, 58]`` in S2 policy joint order.
        This does not perform joint, velocity or collision safety checks.

    Raises:
        ValueError: Invalid shapes, nonfinite data or residual multiplier.
    """
    start = _joint_array(anchor, 58, "anchor")
    encoded = _joint_array(actions, 72, "actions")
    if (encoded.ndim != start.ndim + 1 or encoded.shape[:-2] != start.shape[:-1]
            or not np.isfinite(residual_scale) or residual_scale < 0):
        raise ValueError("actions must match anchor batch dimensions, and residual_scale be nonnegative")
    dtype = np.result_type(start.dtype, encoded.dtype, np.float32)
    commands = np.empty((*encoded.shape[:-1], 58), dtype=dtype)
    commands[..., :14] = (start[..., None, :14] + encoded[..., :14]
                          + residual_scale * encoded[..., 58:72])
    commands[..., 14:58] = encoded[..., 14:58]
    return commands
