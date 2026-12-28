"""Shared action decoding and conservative deployment-time safety filtering."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SafetyReport:
    """Summary of the transformations applied to one action chunk."""

    position_clips: int
    slew_clips: int
    max_position_excess_rad: float
    max_slew_ratio: float


def decode_mixed_actions(start: np.ndarray, mixed: np.ndarray,
                         arm_indices: np.ndarray) -> np.ndarray:
    """Decode arm deltas and absolute non-arm targets into absolute commands.

    Args:
        start: Absolute joint state with shape ``[..., D]``.
        mixed: Mixed action chunk with shape ``[..., H, D]``.
        arm_indices: Indices whose values are per-step deltas.

    Returns:
        Absolute command chunk with shape ``[..., H, D]``.

    Raises:
        ValueError: If shapes, indices, or values are invalid.
    """
    dtype = np.result_type(np.asarray(start).dtype, np.asarray(mixed).dtype, np.float32)
    start = np.asarray(start, dtype=dtype)
    mixed = np.asarray(mixed, dtype=dtype)
    indices = np.asarray(arm_indices)
    if indices.dtype.kind not in "iu" or np.unique(indices).size != indices.size:
        raise ValueError("Arm indices must be distinct integers")
    if (start.ndim < 1 or mixed.ndim != start.ndim + 1
            or mixed.shape[:-2] != start.shape[:-1] or mixed.shape[-1] != start.shape[-1]
            or indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= start.shape[-1])
            or not np.isfinite(start).all() or not np.isfinite(mixed).all()):
        raise ValueError("Expected finite start [D], mixed actions [H,D], and valid arm indices")
    commands = mixed.copy()
    if commands.shape[-2]:
        commands[..., :, indices] = (start[..., None, indices]
                                     + np.cumsum(mixed[..., :, indices], axis=-2))
    return commands


def filter_commands(commands: np.ndarray, previous: np.ndarray, lower: np.ndarray,
                    upper: np.ndarray, velocity: np.ndarray, dt: float | np.ndarray,
                    smoothing: float = 0.0) -> tuple[np.ndarray, SafetyReport]:
    """Apply joint limits and a per-step slew-rate bound to commands.

    The filter is deliberately causal: each output command depends only on the
    previous filtered command. It is suitable as a deployment guard for both
    π0.5 and TouchWAM, while the model-specific action decoding remains outside
    this function.

    Args:
        commands: Absolute targets with shape ``[H, D]``.
        previous: Last applied absolute command with shape ``[D]``.
        lower: Joint lower limits in radians, shape ``[D]``.
        upper: Joint upper limits in radians, shape ``[D]``.
        velocity: Joint velocity limits in radians/second, shape ``[D]``.
        dt: Controller period or positive durations [H] in seconds.
        smoothing: Optional EMA coefficient in ``[0, 1)``; zero disables EMA.

    Returns:
        Filtered absolute commands and a safety report.

    Raises:
        ValueError: If inputs are malformed or limits are invalid.
    """
    commands = np.asarray(commands, dtype=np.float64)
    previous = np.asarray(previous, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    velocity = np.asarray(velocity, dtype=np.float64)
    periods = np.asarray(dt, dtype=np.float64)
    dimension = previous.size
    if (previous.ndim != 1 or not dimension or commands.ndim != 2 or commands.shape[1] != dimension
            or periods.shape not in ((), (len(commands),))
            or any(value.shape != (dimension,) for value in (lower, upper, velocity))
            or not np.isfinite(commands).all() or not np.isfinite(previous).all()
            or not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or not np.isfinite(velocity).all() or np.any(lower >= upper)
            or np.any(velocity <= 0) or not np.isfinite(periods).all() or np.any(periods <= 0)
            or not np.isfinite(smoothing) or not 0 <= smoothing < 1):
        raise ValueError("Invalid command, joint limit, velocity, dt, or smoothing input")
    raw_excess = np.maximum(lower - commands, commands - upper)
    output = np.empty_like(commands)
    last = safe_hold(previous, lower, upper)
    max_step = velocity * np.broadcast_to(periods, (len(commands),))[:, None]
    slew_clips = 0
    for index, target in enumerate(commands):
        bounded = np.clip(target, lower, upper)
        if smoothing:
            bounded = smoothing * last + (1.0 - smoothing) * bounded
        allowance = max_step[index] * (1 - 1e-9)
        delta = np.clip(bounded - last, -allowance, allowance)
        slew_clips += int(np.count_nonzero(delta != bounded - last))
        last = np.clip(last + delta, lower, upper)
        output[index] = last
    return output, SafetyReport(
        position_clips=int(np.count_nonzero(raw_excess > 0)),
        slew_clips=slew_clips,
        max_position_excess_rad=float(max(0.0, raw_excess.max(initial=0.0))),
        max_slew_ratio=float(np.max(np.abs(np.diff(np.vstack((previous, output)), axis=0))
                                    / max_step, initial=0.0)),
    )


def safe_hold(previous: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Return a finite, limit-safe hold command for a failed policy step."""
    previous, lower, upper = map(np.asarray, (previous, lower, upper))
    if (previous.ndim != 1 or previous.shape != lower.shape or lower.shape != upper.shape
            or not np.isfinite([previous, lower, upper]).all() or np.any(lower >= upper)
            or np.any(previous < lower) or np.any(previous > upper)):
        raise ValueError("Hold requires a known finite in-range command")
    return previous.copy()
