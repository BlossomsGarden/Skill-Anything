"""Serve 30 Hz bottle-cap demonstrations with the S2 joint72 action layout."""

from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
from touchwam.data.bench2dex_phase2 import CAMERAS
from touchwam.data.bench2dex_touchwam_view import SITES
from touchwam.data.registry import register_dataset

from ego2skill.tools.io import read
from .s2_actions import JOINT_NAMES
from .s2_dataset72 import S2Mixture72, S2Windows72

TASK = "unscrew_bottle_cap"
PROMPT = ("Hold the bottle steady with the left hand. Unscrew and lift the cap with the right "
          "hand, place it on the table and withdraw both hands.")
FPS = 30
DATASET_TYPE = "s2_bottle_joint72_30hz_v1"


def read_episode(path: Path, probe: bool, content: bytes | None = None) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, str
]:
    """Check both clocks and return measured states, sampled controls, next states and digest.

    Commands are instantaneous samples of the 1 kHz controller. The three
    arrays share the same transition count and 58-joint S2 ordering.
    """
    with h5py.File(path if content is None else BytesIO(content), "r") as f:
        if (probe or f.attrs.get("schema") != "s2_bottle_rgb30_v2" or not f.attrs.get("complete")
                or f.attrs.get("frequency_hz") != FPS
                or tuple(f["robot/joint_names"].asstr()[:]) != JOINT_NAMES
                or f["action/commanded"].attrs.get("semantics") !=
                "Instantaneous 1 kHz sample at frame start; not held"):
            raise ValueError(f"Incompatible bottle recording: {path}")
        states = f["robot/qpos"][:]
        commands = f["action/commanded"][:]
        targets = f["robot/next_qpos"][:]
        count = len(states)
        frames = np.arange(count + 1)
        ticks = (frames * 1000 + FPS // 2) // FPS
        if (count < 32 or int(f.attrs["duration_ms"]) * FPS // 1000 != count
                or any(x.shape != (count, 58) or not np.isfinite(x).all()
                       for x in (states, commands, targets))
                or not np.array_equal(targets[:-1], states[1:])
                or not np.array_equal(f["time/seconds"][:], frames[:-1] / FPS)
                or not np.array_equal(f["time/next_seconds"][:], frames[1:] / FPS)
                or not np.array_equal(f["time/physics_ms"][:], ticks)):
            raise ValueError(f"Misaligned bottle transitions: {path}")
        for camera in CAMERAS:
            stream = f[f"cameras/{camera}"]
            if len(stream["rgb"]) != count + 1 or not np.array_equal(stream["physics_ms"][:], ticks):
                raise ValueError(f"Invalid camera clock: {path}, {camera}")
        for site in SITES:
            maps = f[f"robot/tactile/tacmap/{site}"]
            if maps.shape != (count + 1, 240, 240) or maps.dtype != np.uint8:
                raise ValueError(f"Invalid tactile frames: {path}, {site}")
        return states, commands, targets, f.attrs["trajectory_sha256"]


class BottleWindows(S2Windows72):
    """Keep the official frame offsets and express all tactile times at 30 Hz."""

    task = TASK
    prompt = PROMPT
    read_episode = staticmethod(read_episode)
    cache_bytes = 5 * 1024**3

    def __init__(self, manifest: Path, stats: Path, split: str, training: bool) -> None:
        meta = read(manifest)
        if meta.get("frequency_hz") != FPS or meta.get("prompt") != PROMPT or meta["probe"]:
            raise ValueError("Expected the released 30 Hz bottle-cap demonstrations")
        super().__init__(manifest, stats, split, training)

    def __getitem__(self, index: int) -> dict:
        sample = super().__getitem__(index)
        # The upstream reader uses the same row indices but assigns Bench2Dex seconds.
        ratio = sample["tactile_fps"] / FPS
        for name in ("tactile_history_times_s", "future_tactile_times_s",
                     "tactile_history_source_times_s", "future_tactile_source_times_s"):
            sample[name] = sample[name] * ratio
        sample["_dataset_name"] = self.task
        sample["tactile_fps"] = FPS
        sample["tactile_native_fps"] = FPS
        return sample


@register_dataset(DATASET_TYPE)
class BottleMixture(S2Mixture72):
    """Register source-verified bottle windows separately from stand demonstrations."""

    windows_type = BottleWindows
    frequency_hz = FPS
    dataset_type = DATASET_TYPE
