"""Differentiable S2 arm and Sharpa fingertip supervision for TouchWAM actions.

The objective is independent of the external trainer. Its inputs are the
flow-matching action tensors before the trainer discards its sampled noise.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from .s2_actions import JOINT_NAMES


_JOINT_SLOTS = (list(range(0, 7)) + list(range(34, 41))
                + list(range(10, 32)) + list(range(44, 66)))


def _skew(axis: np.ndarray) -> np.ndarray:
    """Build cross-product matrices from unit joint axes."""
    x, y, z = np.moveaxis(axis, -1, 0)
    zero = np.zeros_like(x)
    return np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(*x.shape, 3, 3)


def _rotation(angles: torch.Tensor, skew: torch.Tensor, square: torch.Tensor,
              eye: torch.Tensor) -> torch.Tensor:
    angle = angles[..., None, None]
    return eye + angle.sin() * skew + (1 - angle.cos()) * square


class S2FingertipLoss(nn.Module):
    """Compare waist-frame TCPs, ten fingertips and thumb-relative pinches.

    Args:
        stats_path: S2 JSON statistics with 58 or 72 action channels, 58
            state channels and the canonical joint-name prefix. In the 72-D
            format, channels 58:72 are command-minus-measured arm residuals;
            they do not describe the measured pose used by kinematics.
        fk_json_path: Arm and hand geometry in the legacy S2 Sharpa FK format.

    The first 58 logical channels are left arm, right arm, left hand, right
    hand. TouchWAM stores them at slots 0:7, 34:41, 10:32 and 44:66. The
    72-D arm actions are offsets from the measured state at the start of the
    chunk; the 58-D legacy actions are successive increments. Hands contain
    absolute angles in both formats.
    The module has no trainable parameters and can be moved with ``.to()``.
    """

    def __init__(self, stats_path: str | Path, fk_json_path: str | Path) -> None:
        super().__init__()
        stats = json.loads(Path(stats_path).read_text(encoding="utf-8"))
        if stats.get("joint_names", [])[:58] != list(JOINT_NAMES):
            raise ValueError("S2 FK statistics must start with the canonical 58 joint names")
        for label, widths in (("action", (58, 72)), ("state", (58,))):
            row = stats[label]
            offset = np.asarray(row["offset"], dtype=np.float32)
            scale = np.asarray(row["scale"], dtype=np.float32)
            if (offset.ndim != 1 or len(offset) not in widths or scale.shape != offset.shape
                    or not np.isfinite(offset).all() or not np.isfinite(scale).all()
                    or np.any(scale <= 0)):
                raise ValueError(f"Invalid S2 FK {label} normalization: expected {widths} finite channels")
            if label == "action":
                self.anchored_arm = len(offset) == 72
            self.register_buffer(f"{label}_offset", torch.from_numpy(offset[:58].copy()))
            self.register_buffer(f"{label}_scale", torch.from_numpy(scale[:58].copy()))

        self.register_buffer("joint_slots", torch.tensor(_JOINT_SLOTS, dtype=torch.long))
        self.register_buffer("eye", torch.eye(3))
        spec = json.loads(Path(fk_json_path).read_text(encoding="utf-8"))
        sides = (spec["left"], spec["right"])
        if any(len(side["arm_links"]) != 7 or len(side["fingers"]) != 5 for side in sides):
            raise ValueError("S2 FK geometry requires seven arm links and five fingers per side")

        def geometry(links: list[list[dict]], field: str) -> torch.Tensor:
            values = np.asarray([[link[field] for link in side] for side in links], dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite S2 FK {field} geometry")
            return torch.from_numpy(values)

        arm_links = [side["arm_links"] for side in sides]
        self.register_buffer("arm_pos", geometry(arm_links, "pos"))
        self.register_buffer("arm_rot", geometry(arm_links, "rot"))
        arm_skew = torch.from_numpy(_skew(geometry(arm_links, "axis").numpy()))
        self.register_buffer("arm_skew", arm_skew)
        self.register_buffer("arm_skew2", arm_skew @ arm_skew)
        self.register_buffer("tcp_pos", torch.tensor([side["tcp_fixed"]["pos"] for side in sides]))
        self.register_buffer("palm_pos", torch.tensor([side["palm_fixed"]["pos"] for side in sides]))
        self.register_buffer("palm_rot", torch.tensor([side["palm_fixed"]["rot"] for side in sides]))
        self.register_buffer("tip_offsets", torch.tensor([
            [finger["tip_offset"] for finger in side["fingers"]] for side in sides
        ]))
        self.finger_indices: list[list[int]] = []
        for finger_index in range(5):
            links = [side["fingers"][finger_index]["links"] for side in sides]
            indices = [[int(link["hand_dof_index"]) for link in chain] for chain in links]
            if indices[0] != indices[1] or not indices[0] or any(not 0 <= index < 22 for index in indices[0]):
                raise ValueError(f"Mismatched S2 FK finger chain {finger_index}")
            self.finger_indices.append(indices[0])
            self.register_buffer(f"finger_pos_{finger_index}", geometry(links, "pos"))
            self.register_buffer(f"finger_rot_{finger_index}", geometry(links, "rot"))
            finger_skew = torch.from_numpy(_skew(geometry(links, "axis").numpy()))
            self.register_buffer(f"finger_skew_{finger_index}", finger_skew)
            self.register_buffer(f"finger_skew2_{finger_index}", finger_skew @ finger_skew)

    def forward_kinematics(self, joints: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return waist-frame TCP ``[..., 2, 3]`` and tips ``[..., 2, 5, 3]`` in meters.

        Args:
            joints: Absolute angles ``[..., 58]`` in canonical S2 order,
                measured in radians on the module's device.
        """
        if joints.shape[-1] != 58 or joints.device != self.eye.device:
            raise ValueError("FK joints must be [..., 58] on the geometry device")
        leading = joints.shape[:-1]
        flat = joints.reshape(-1, 58).float()
        arms = torch.stack((flat[:, :7], flat[:, 7:14]), dim=1)
        hands = torch.stack((flat[:, 14:36], flat[:, 36:58]), dim=1)
        position = flat.new_zeros((len(flat), 2, 3))
        rotation = self.eye.expand(len(flat), 2, 3, 3)
        hinges = _rotation(arms, self.arm_skew, self.arm_skew2, self.eye)
        for index in range(7):
            position = position + (rotation @ self.arm_pos[:, index, :, None]).squeeze(-1)
            rotation = rotation @ self.arm_rot[:, index] @ hinges[:, :, index]
        tcp = position + (rotation @ self.tcp_pos[..., None]).squeeze(-1)
        palm = position + (rotation @ self.palm_pos[..., None]).squeeze(-1)
        palm_rotation = rotation @ self.palm_rot

        tips = []
        for finger_index, indices in enumerate(self.finger_indices):
            finger_position = palm
            finger_rotation = palm_rotation
            finger_skew = getattr(self, f"finger_skew_{finger_index}")
            finger_skew2 = getattr(self, f"finger_skew2_{finger_index}")
            finger_pos = getattr(self, f"finger_pos_{finger_index}")
            finger_rot = getattr(self, f"finger_rot_{finger_index}")
            finger_hinges = _rotation(hands[:, :, indices], finger_skew, finger_skew2, self.eye)
            for index in range(len(indices)):
                finger_position = finger_position + (finger_rotation @ finger_pos[:, index, :, None]).squeeze(-1)
                finger_rotation = finger_rotation @ finger_rot[:, index] @ finger_hinges[:, :, index]
            tips.append(finger_position + (
                finger_rotation @ self.tip_offsets[:, finger_index, :, None]
            ).squeeze(-1))
        return tcp.reshape(*leading, 2, 3), torch.stack(tips, dim=2).reshape(*leading, 2, 5, 3)

    def forward(self, noisy: torch.Tensor, sigma: torch.Tensor, velocity: torch.Tensor,
                target: torch.Tensor, action_is_pad: torch.Tensor | None,
                proprio: torch.Tensor) -> torch.Tensor:
        """Compute a differentiable, globally normalized FK loss per valid step.

        Args:
            noisy: Noisy normalized actions ``[B, T, 80]``.
            sigma: Flow noise fraction, scalar, ``[B]``, ``[B, T]`` or
                broadcastable ``[B, 1, 1]``.
            velocity: Predicted noise-minus-clean action velocity ``[B, T, 80]``.
            target: Clean normalized action labels ``[B, T, 80]``.
            action_is_pad: Boolean inverse action mask ``[B, T]`` or
                ``[B, T, 80]``; inactive slots and auxiliary channels are ignored.
            proprio: Normalized anchor state ``[B, 80]`` or ``[B, 1, 80]``.

        Returns:
            Scalar squared position error in square meters, including a
            twice-weighted thumb-to-finger vector term. The reduction divides
            by valid timesteps over all distributed ranks.

        Raises:
            ValueError: If the action, anchor, noise or mask layout is invalid.
        """
        if (noisy.ndim != 3 or noisy.shape[-1] != 80 or velocity.shape != noisy.shape
                or target.shape != noisy.shape or noisy.device != self.eye.device):
            raise ValueError("FK actions must be matching [B, T, 80] tensors on the geometry device")
        batch_size, horizon, _ = noisy.shape
        if proprio.ndim == 3 and proprio.shape[1] == 1:
            proprio = proprio[:, 0]
        if proprio.shape != (batch_size, 80):
            raise ValueError("FK proprio must be [B, 80] or [B, 1, 80]")
        sigma = torch.as_tensor(sigma, device=noisy.device, dtype=torch.float32)
        if sigma.ndim == 1 and sigma.shape == (batch_size,):
            sigma = sigma[:, None, None]
        elif sigma.ndim == 2 and sigma.shape == (batch_size, horizon):
            sigma = sigma[..., None]
        elif sigma.ndim != 0 and sigma.shape not in ((batch_size, 1, 1), (batch_size, horizon, 1)):
            raise ValueError("FK sigma must be scalar, [B], [B, T], [B, 1, 1] or [B, T, 1]")
        if action_is_pad is None:
            valid = torch.ones((batch_size, horizon), dtype=torch.bool, device=noisy.device)
        else:
            pad = torch.as_tensor(action_is_pad, device=noisy.device)
            if pad.dtype != torch.bool:
                raise ValueError("FK action padding must be boolean")
            if pad.shape == noisy.shape:
                valid = ~pad.index_select(-1, self.joint_slots).any(-1)
            elif pad.shape == (batch_size, horizon):
                valid = ~pad
            else:
                raise ValueError("FK action padding must be [B, T] or [B, T, 80]")

        with torch.autocast(device_type=noisy.device.type, enabled=False):
            prediction = noisy.index_select(-1, self.joint_slots).float()
            prediction = prediction - sigma * velocity.index_select(-1, self.joint_slots).float()
            label = target.index_select(-1, self.joint_slots).float()
            anchor = proprio.index_select(-1, self.joint_slots).float()
            anchor = anchor * self.state_scale + self.state_offset
            prediction = prediction * self.action_scale + self.action_offset
            label = label * self.action_scale + self.action_offset
            prediction = torch.where(valid[..., None], prediction, 0)
            label = torch.where(valid[..., None], label, 0)
            for actions in (prediction, label):
                arm = actions[..., :14]
                if not self.anchored_arm:
                    arm = arm.cumsum(dim=1)
                actions[..., :14] = arm + anchor[:, None, :14]
            tcp_pred, tips_pred = self.forward_kinematics(prediction)
            tcp_true, tips_true = self.forward_kinematics(label)
            pinch_pred = tips_pred[..., 1:, :] - tips_pred[..., :1, :]
            pinch_true = tips_true[..., 1:, :] - tips_true[..., :1, :]
            error = ((tcp_pred - tcp_true).square().sum(dim=(-1, -2))
                     + (tips_pred - tips_true).square().sum(dim=(-1, -2, -3))
                     + 2 * (pinch_pred - pinch_true).square().sum(dim=(-1, -2, -3)))
            total = (error * valid).sum()
            count = valid.sum().to(dtype=total.dtype)
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(count)
                total = total * dist.get_world_size()
            return total / count.clamp_min(1)
