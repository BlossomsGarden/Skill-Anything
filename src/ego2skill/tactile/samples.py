"""Read full-horizon teacher chunks without exposing future labels as observations."""

from pathlib import Path

import numpy as np

from ego2skill.tools.io import file_hash, read


class TeacherChunks:
    """Single-episode supervision for offline learning in the simulation domain.

    The sample clock is the actual exported simulation state, not an earlier
    human-camera timestamp. No human estimates enter the observation. This
    reader preserves the full native action representation, not a pi05 adapter.

    Attributes:
        horizon: Number of successive one-frame transitions per sample.
    """

    def __init__(self, folder: Path, horizon: int) -> None:
        """Verify and load one exported episode into memory.

        Args:
            folder: Completed dataset directory containing manifest and episode.
            horizon: Positive chunk length; incomplete tails are omitted.
        """
        manifest = read(folder / "manifest.json")
        path = folder / "episode.npz"
        if (manifest["schema"] != "stand-floating-wrist-v1"
                or file_hash(path) != manifest["sha256"]["episode.npz"]):
            raise ValueError("Unexpected schema or changed episode")
        with np.load(path, allow_pickle=False) as archive:
            self._data = {name: archive[name] for name in archive.files}
        if not isinstance(horizon, int) or not 1 <= horizon <= len(self._data["action"]):
            raise ValueError("Chunk horizon must fit within one demonstration")
        self.horizon = horizon

    def __len__(self) -> int:
        """Return the number of complete overlapping chunks in this episode."""
        return len(self._data["action"]) - self.horizon + 1

    def __getitem__(self, index: int) -> dict[str, dict[str, np.ndarray]]:
        """Return current robot inputs and separately named training targets.

        Each action is relative to its own measured start wrist, not the
        first wrist in the chunk. The absolute native setpoints are provided
        for conversion to a common anchor. Human contact is noncausal
        auxiliary supervision with an in-frame mask, not robot ground truth.
        """
        if not 0 <= index < len(self):
            raise IndexError(index)
        current = ("sim_rgb", "wrist_pose_world", "finger_position_rad", "sim_normal_n",
                   "sim_force_world_n", "sim_wrist_moment_world_nm")
        future = ("sim_rgb", "sim_normal_n", "sim_force_world_n", "sim_wrist_moment_world_nm",
                  "human_max_probability", "human_max_gated_intensity", "human_region_valid",
                  "human_in_frame_fraction")
        commands = ("action", "target_wrist_pose_world", "target_finger_rad",
                    "sim_next_impulse_ns", "sim_next_peak_n")
        stop = index + self.horizon
        observation = {name: self._data[name][index].copy() for name in current}
        observation["instruction"] = self._data["instruction"].copy()
        targets = {name: self._data[name][index + 1:stop + 1].copy() for name in future}
        targets.update({name: self._data[name][index:stop].copy() for name in commands})
        return dict(observation=observation, targets=targets)
