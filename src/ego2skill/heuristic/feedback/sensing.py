"""Ideal S2 tactile sensing for a single continuous 1 kHz bottle rollout.

Each distal pad senses local normal load, contact position and tangential
speed without noise or latency. World points and left palm height assume
calibrated robot kinematics. These are simulated sensing capabilities.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from ego2skill.sim.bottle_feedback import MIN_LOAD_N


@dataclass(frozen=True)
class _Sample:
    min_load_n: float
    slip_mm_s: float = 0.0
    dx_mm: float = 0.0
    dy_mm: float = 0.0
    rise_mm: float = 0.0


class Pads:
    """Collect right thumb and index observations for one episode.

    Args:
        model: S2 model with elliptic contact constraints and 1 ms steps.
        cap_xyz: Initial measured cap origin, shape (3,) in world metres.

    Raises:
        ValueError: The solver layout, timestep or measurement is invalid.
    """

    def __init__(self, model: mujoco.MjModel, cap_xyz: np.ndarray) -> None:
        if model.opt.cone != mujoco.mjtCone.mjCONE_ELLIPTIC or not np.isclose(
                model.opt.timestep, 0.001, rtol=0, atol=1e-12):
            raise ValueError("Pads requires elliptic contacts and a 1 ms timestep")
        self._cap = np.array(cap_xyz, dtype=float, copy=True)
        if self._cap.shape != (3,) or not np.isfinite(self._cap).all():
            raise ValueError("Expected a finite measured cap XYZ in metres")
        self._channel = np.full(model.ngeom, -1, dtype=int)
        for index, finger in enumerate(("thumb", "index")):
            distal = model.body(f"right_{finger}_DP").id
            self._channel[model.geom_bodyid == distal] = index
        self._palm = model.body("left_hand_C_MC").id
        self._support_z: float | None = None
        self._samples: dict[int, _Sample] = {}

    def __call__(self, step: int, data: mujoco.MjData) -> None:
        """Sample after mj_step on absolute 10 ms boundaries.

        Args:
            step: Start time in ms of the just-solved 1 ms interval. Contacts,
                constraint velocities and palm transforms share this timestamp.
            data: Live single-stage MuJoCo state from drive_contacts.
        """
        if step % 10:
            return
        contacts = data.contact
        channels = self._channel[contacts.geom]
        rows, sides = np.nonzero((channels >= 0) & (contacts.efc_address[:, None] >= 0))
        loads = np.zeros(2)
        points = np.zeros((2, 3))
        speeds = np.zeros(2)
        for row, side in zip(rows, sides):
            pad = channels[row, side]
            address = contacts.efc_address[row]
            force = data.efc_force[address]
            if force <= 0:
                continue
            loads[pad] += force
            points[pad] += force * contacts.pos[row]
            # A normal-only contact has no tangent rows. Never read into
            # the next constraint or include a torsional velocity.
            if contacts.dim[row] >= 3:
                speeds[pad] += force * np.hypot(*data.efc_vel[address + 1:address + 3])

        weaker = float(loads.min())
        if weaker < MIN_LOAD_N:
            self._samples[step] = _Sample(weaker)
            return
        points /= loads[:, None]
        speeds /= loads
        palm_z = float(data.xpos[self._palm, 2])
        if self._support_z is None:
            self._support_z = palm_z
        following = max(0.0, palm_z - self._support_z)
        offset = points.mean(axis=0) - self._cap
        rise = points[:, 2].min() - self._cap[2] - following
        self._samples[step] = _Sample(
            weaker, float(speeds.mean() * 1000), float(offset[0] * 1000),
            float(offset[1] * 1000), float(rise * 1000))

    def window(self, first_ms: int, stop_ms: int) -> dict[str, float]:
        """Summarize recorded samples in the half-open interval [first_ms, stop_ms).

        Returns:
            Grip fraction at 0.1 N per pad and weaker-load P10 over all frames.
            Loaded frames supply mean slip speed, median pair-centre offsets
            and P10 lower-pad height relative to the initial cap, corrected
            for upward left palm travel since first grip. Missing values are zero.
        """
        frames = [sample for step, sample in self._samples.items() if first_ms <= step < stop_ms]
        loaded = [frame for frame in frames if frame.min_load_n >= MIN_LOAD_N]
        result = dict(grip=0.0, slip_mm_s=0.0, dx_mm=0.0, dy_mm=0.0, rise_mm=0.0, min_load_n=0.0)
        if frames:
            result["grip"] = len(loaded) / len(frames)
            result["min_load_n"] = float(np.percentile([f.min_load_n for f in frames], 10))
        if loaded:
            result["slip_mm_s"] = float(np.mean([f.slip_mm_s for f in loaded]))
            result["dx_mm"] = float(np.median([f.dx_mm for f in loaded]))
            result["dy_mm"] = float(np.median([f.dy_mm for f in loaded]))
            result["rise_mm"] = float(np.percentile([f.rise_mm for f in loaded], 10))
        return result
