"""Read 20 Hz S2 observations and 72-channel transition supervision.

The compiled stand scene has 72 qpos coordinates, but its policy controls only
58 robot joints. The policy target is 14 window-anchor arm offsets, 44 absolute
finger commands, and 14 residual arm commands. The scene's other 14 qpos
coordinates are never treated as controls.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import h5py
import numpy as np

from ego2skill.touchwam.action_contract import encode72
from ego2skill.touchwam.s2_actions import JOINT_NAMES


CAMERAS = ("cam_stereo_left", "cam_wrist_left", "cam_wrist_right")
TACTILE_SITES = tuple(
    f"{side}_{finger}_elastomer"
    for side in ("left", "right")
    for finger in ("thumb", "index", "middle", "ring", "pinky")
)
FREQUENCY_HZ = 20


@dataclass(frozen=True)
class S2Window:
    """One observation and its future mixed joint targets.

    Attributes:
        state: Measured robot angles in policy order, radians [58].
        actions: Anchor-relative measured arm positions, absolute hand targets and arm
            command residuals, radians [H,72].
        next_joints: Measured following robot angles, radians [H,58].
        rgb_jpeg: Encoded current frames keyed by the three S2 camera names.
        tactile_maps: Current geometric indentation maps, uint8 [10,240,240].
        time_s: Current observation time in seconds, on the 20 Hz clock.
    """

    state: np.ndarray
    actions: np.ndarray
    next_joints: np.ndarray
    rgb_jpeg: dict[str, bytes]
    tactile_maps: np.ndarray
    time_s: float


def joints_from_qpos(qpos: np.ndarray, layout: dict) -> np.ndarray:
    """Select the 58 controlled joints from a complete S2 scene state.

    Args:
        qpos: Finite full scene coordinates with shape ``(...,72)``.
        layout: Matching S2 ``layout.json`` with active names and qpos indices.

    Returns:
        Joint angles with shape ``(...,58)`` in S2 policy order.

    Raises:
        ValueError: The scene state or layout differs from the S2 contract.
    """
    values = np.asarray(qpos)
    indices = np.asarray(layout.get("qpos_indices"))
    if (layout.get("schema") != "s2_sharpa_joint58_v1"
            or layout.get("active") != list(JOINT_NAMES)
            or indices.shape != (58,) or indices.dtype.kind not in "iu"
            or len(set(indices.tolist())) != 58 or np.any(indices >= 72)
            or np.any(indices < 0)):
        raise ValueError("Expected the 58-joint S2 layout within 72 scene coordinates")
    if (values.ndim < 1 or values.shape[-1] != 72 or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all()):
        raise ValueError("Expected finite S2 scene qpos [...,72]")
    return np.take(values, indices, axis=-1)


def read_window(path: Path, start: int, horizon: int) -> S2Window:
    """Read one S2 observation and causally aligned future joint commands.

    Args:
        path: Complete non-probe S2 HDF5 recording. Upstream campaign evidence
            must be checked separately before using the window for training.
        start: Zero-based 20 Hz observation row.
        horizon: Positive number of subsequent commands, without padding.

    Returns:
        Current three-view and tactile observation with ``horizon`` mixed
        actions. JPEG bytes remain encoded for a downstream vision adapter.

    Raises:
        ValueError: Invalid provenance, clock, modalities, shapes or values.
    """
    if type(start) is not int or start < 0 or type(horizon) is not int or horizon < 1:
        raise ValueError("Expected a nonnegative row and positive action horizon")
    with h5py.File(path, "r") as archive:
        complete = archive.attrs.get("complete")
        probe = archive.attrs.get("probe")
        if (archive.attrs.get("schema") != "s2_touchwam_recording_v2"
                or not isinstance(complete, (bool, np.bool_)) or not complete
                or not isinstance(probe, (bool, np.bool_)) or probe
                or archive["robot/joint_names"].asstr()[:].tolist() != list(JOINT_NAMES)):
            raise ValueError("Expected a complete non-probe S2 recording in policy joint order")
        evidence = json.loads(archive.attrs["evidence"])
        if (not isinstance(evidence, dict)
                or any(not isinstance(evidence.get(name), str) or len(evidence[name]) != 64
                       for name in ("scene.mjb", "trajectory.npz", "layout.json", "evidence.json"))):
            raise ValueError("Missing reviewed S2 recording provenance")
        measured = archive["robot/qpos"]
        following = archive["robot/next_qpos"]
        commanded = archive["action/commanded"]
        count = len(measured)
        clock = archive["time/seconds"][:]
        next_clock = archive["time/next_seconds"][:]
        if (count < 33 or measured.shape != (count, 58)
                or following.shape != (count, 58) or commanded.shape != (count, 58)
                or start + horizon > count
                or clock.shape != (count,)
                or not np.array_equal(clock, np.arange(count) / FREQUENCY_HZ)
                or not np.array_equal(next_clock, (np.arange(count) + 1) / FREQUENCY_HZ)):
            raise ValueError("Expected aligned 20 Hz S2 states and commands")
        states = measured[start:start + horizon]
        next_states = following[start:start + horizon]
        targets = commanded[start:start + horizon]
        if not all(np.isfinite(array).all() for array in (states, next_states, targets)):
            raise ValueError("Nonfinite S2 joint observation or target")
        if not np.array_equal(next_states[:-1], states[1:]):
            raise ValueError("S2 measured next states do not join consecutive 20 Hz rows")
        images = {}
        for camera in CAMERAS:
            dataset = archive[f"cameras/{camera}/rgb"]
            if dataset.shape != (count + 1,):
                raise ValueError(f"Invalid S2 camera clock: {camera}")
            frame = bytes(dataset[start])
            if not frame.startswith(b"\xff\xd8") or not frame.endswith(b"\xff\xd9"):
                raise ValueError(f"Invalid S2 JPEG frame: {camera}")
            images[camera] = frame
        maps = []
        for site in TACTILE_SITES:
            dataset = archive[f"robot/tactile/tacmap/{site}"]
            if dataset.shape != (count + 1, 240, 240) or dataset.dtype != np.uint8:
                raise ValueError(f"Invalid S2 tactile map: {site}")
            maps.append(dataset[start])
    return S2Window(states[0].astype(np.float32),
                    encode72(states[0], targets, next_states).astype(np.float32),
                    next_states.astype(np.float32),
                    images, np.stack(maps), float(clock[start]))
