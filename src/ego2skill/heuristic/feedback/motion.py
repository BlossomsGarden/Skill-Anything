"""Apply small, bounded corrections to future knots of an estimated S2 grasp."""

import mujoco
import numpy as np

from ego2skill.sim.bottle_contact_ik import PadIK, _seed


class Correction:
    """Compute joint offsets for the next sweep using the two distal Jacobians."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.right = PadIK(model, "right", _seed("right"))

    def adjust(self, pose: np.ndarray, shift: np.ndarray, squeeze: float) -> None:
        """Move both fingertips together and optionally towards each other.

        Args:
            pose: Future target in native qpos order [58], modified in place.
            shift: Common XYZ translation in world metres.
            squeeze: Inward displacement of each tip in metres.
        """
        right = self.right
        data = right.scratch
        data.qpos[:58] = pose
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)
        jac = np.empty((6, self.model.nv))
        tips = [body for body, _ in right.pads]
        for tip, block in zip(tips, (jac[:3], jac[3:])):
            mujoco.mj_jacBody(self.model, data, block, None, tip)
        axis = data.xpos[tips[1]] - data.xpos[tips[0]]
        axis[2] = 0
        inward = squeeze * axis / max(np.linalg.norm(axis), 0.01)
        goal = np.r_[shift + inward, shift - inward]
        reduced = jac[:, right.dofs]
        delta = reduced.T @ np.linalg.solve(reduced @ reduced.T + 0.00006 * np.eye(6), goal)
        pose[right.qpos] = np.clip(pose[right.qpos] + np.clip(delta, -0.022, 0.022), *right.bounds.T)

    def guard_descent(self, times: np.ndarray, poses: np.ndarray, height_mm: float) -> None:
        """Raise the end of the remaining descent smoothly, tapering after release.

        Args:
            times: Absolute knot times in seconds, before carry slowdown.
            poses: Future robot targets in radians, modified in place.
            height_mm: Extra clearance from the loaded probe, limited to 4 mm.
        """
        landing = times[-1] - 4.1
        shift = np.array([0.0, 0.0, 0.001 * np.clip(height_mm, 0, 4)])
        for time, pose in zip(times, poses):
            distance = abs(time - landing)
            if distance < 0.8:
                self.adjust(pose, shift * np.cos(distance * np.pi / 1.6) ** 2, 0)

    def respond(self, times: np.ndarray, poses: np.ndarray, end: int, next_end: int,
                event: dict, final: bool) -> None:
        """Correct only unexecuted knots, keeping the boundary derivative intact.

        Args:
            times: Absolute seconds, warped in place for a slowdown.
            poses: Corresponding [knots, 58] robot targets, in radians.
            end: Index of the decision knot.
            next_end: End of the affected sweep or transport segment.
            event: Model-selected action and two-pad observations.
            final: Whether the next motion is a probe lift.
        """
        action = event["action"]
        if action in ("continue", "place"):
            return
        # PCHIP uses one adjacent secant on each side of an interior knot.
        # Leave the first outgoing knot intact when changing later targets.
        first = end + 1
        if action == "slow":
            duration = times[next_end] - times[first]
            times += 0.2 * np.clip(times - times[first], 0, duration)
            return
        observed = event["signals"]
        shift = np.zeros(3)
        squeeze = 0.0
        if action == "recenter" and observed["grip"] > 0:
            # Oppose lateral drift of the contact pair about the measured axis.
            offset = np.array([observed["dx_mm"], observed["dy_mm"]])
            shift[:2] = -0.001 * np.clip(0.65 * offset, -3.0, 3.0)
        else:
            squeeze = 0.00045
        for index in range(first + 1, next_end + 1):
            amount = (index - first) / (next_end - first)
            if not final:
                # Taper back to nominal before the next release or probe.
                amount = np.sin(np.pi * amount) ** 2
            self.adjust(poses[index], shift * amount, squeeze * amount)
