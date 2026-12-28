"""Prepare and read versioned S2 72-channel windows from joint recordings.

The contract outputs G[:14] measured arm offsets from one anchor, H[14:58]
absolute hand controls, and F[58:72] applied-control minus measured-arm
residuals. F uses slots 66–79. Statistics are fitted only on training windows.
"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from touchwam.data.bench2dex_phase2 import (
    Bench2DexPhase2Mixture, CAMERAS, VIDEO_ROWS, _decode_rgb, assemble_multiview_layout, read_touch,
)
from touchwam.data.bench2dex_touchwam_view import REGIONS, SITES
from touchwam.data.registry import register_dataset

from ego2skill.tools.io import file_hash, read, write
from .action_contract import decode72, encode72
from .prepare import PROMPT, TASK
from .s2_actions import JOINT_NAMES, MASK as STATE_MASK, pack


SCHEMA = "s2_touchwam_joint72_v2"
RECORDING_SCHEMA = "s2_touchwam_recording_v2"
ACTION_SPACE = "joint72_v2"
ACCEPTED_EPISODES = 100
STATE_SLOTS = ["0-6", "34-40", "10-31", "44-65"]
ACTION_SLOTS = [*STATE_SLOTS, "66-79"]
ACTION_INDICES = np.r_[0:7, 34:41, 10:32, 44:66, 66:80]
ACTION_MASK = np.zeros(80, dtype=bool)
ACTION_MASK[ACTION_INDICES] = True
ACTION_MASK.flags.writeable = False


def _encode_window(states: np.ndarray, commands: np.ndarray,
                   next_states: np.ndarray, start: int) -> np.ndarray:
    """Encode one aligned 32-step window and verify the external contract."""
    actions = np.asarray(encode72(states[start], commands[start:start + 32],
                                  next_states[start:start + 32]))
    if actions.shape != (32, 72) or not np.isfinite(actions).all():
        raise ValueError("Expected finite S2 contract actions of shape (32, 72)")
    return actions


def _pack_actions(values: np.ndarray) -> np.ndarray:
    """Map 72 contract channels to the corresponding 80 TouchWAM slots."""
    if values.shape[-1] != 72 or not np.isfinite(values).all():
        raise ValueError("Expected finite 72-channel S2 actions")
    packed = np.zeros((*values.shape[:-1], 80), dtype=values.dtype)
    packed[..., ACTION_INDICES] = values
    return packed


def _read_episode(
    path: Path, probe: bool, content: bytes | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Validate one complete v2 recording and return its aligned joint rows."""
    with h5py.File(path if content is None else BytesIO(content), "r") as archive:
        if (archive.attrs.get("schema") != RECORDING_SCHEMA or not archive.attrs.get("complete")
                or archive.attrs.get("probe") != probe
                or archive["robot/joint_names"].asstr()[:].tolist() != list(JOINT_NAMES)):
            raise ValueError(f"Incompatible S2 v2 episode: {path}")
        states = archive["robot/qpos"][:]
        commands = archive["action/commanded"][:]
        targets = archive["action/planned_targets_rad"][:]
        next_states = archive["robot/next_qpos"][:]
        count = len(states)
        if (count < 32 or states.shape != (count, 58) or commands.shape != states.shape
                or targets.shape != states.shape or next_states.shape != states.shape
                or not all(np.isfinite(rows).all() for rows in (states, commands, targets, next_states))
                or not np.array_equal(archive["time/seconds"][:], np.arange(count) / 20)
                or not np.array_equal(archive["time/next_seconds"][:], (np.arange(count) + 1) / 20)
                or not np.array_equal(next_states[:-1], states[1:])
                or any(len(archive[f"cameras/{camera}/rgb"]) != count + 1 for camera in CAMERAS)
                or any(archive[f"robot/tactile/tacmap/{site}"].shape != (count + 1, 240, 240)
                       for site in SITES)
                or (not probe and (archive["robot/contact_normal_n"].shape != (count, 2, 8)
                                   or archive["robot/joint_velocity_rad_s"].shape != (count, 58)
                                   or archive["action/drive_torque_nm"].shape != (count, 58)))):
            raise ValueError(f"Invalid 20 Hz S2 v2 episode: {path}")
        for camera in CAMERAS:
            _decode_rgb(archive[f"cameras/{camera}/rgb"][count])
        for site in SITES:
            if archive[f"robot/tactile/tacmap/{site}"].dtype != np.uint8:
                raise ValueError(f"Invalid terminal tactile map: {path}, {site}")
            archive[f"robot/tactile/tacmap/{site}"][count]
        evidence = json.loads(archive.attrs["evidence"])
        return states, commands, next_states, "probe" if probe else evidence["trajectory.npz"]


def _stats(rows: list[np.ndarray], full_range: bool = False) -> dict:
    """Fit per-channel offset and scale to training rows only."""
    values = np.concatenate(rows).astype(np.float64)
    if full_range:
        low, high = values.min(axis=0), values.max(axis=0)
    else:
        low, high = np.quantile(values, [0.01, 0.99], axis=0)
    return dict(offset=(high + low) / 2, scale=np.maximum((high - low) / 2, 1e-6))


def _normalize(values: np.ndarray, stats: dict, action: bool) -> torch.Tensor:
    """Normalize physical channels before packing and clipping to model slots."""
    normalized = np.clip((values - stats["offset"]) / stats["scale"], -1, 1).astype(np.float32)
    return torch.from_numpy(_pack_actions(normalized) if action else pack(normalized))


def decode_prediction72(state: np.ndarray, prediction: np.ndarray, stats: dict,
                        residual_scale: float = 1.0) -> np.ndarray:
    """Decode normalized 80-slot predictions to applied S2 controls in radians.

    Args:
        state: Measured anchor joints in S2 order, shape ``[..., 58]``.
        prediction: Normalized actions, shape ``[..., T, 80]``.
        stats: Matching v2 training normalization statistics.
        residual_scale: Multiplier for the physical arm position residual.

    Returns:
        Absolute applied joint controls, shape ``[..., T, 58]``.

    Raises:
        ValueError: The statistics or prediction shape does not match v2.
    """
    if stats["schema"] != SCHEMA or stats["joint_names"] != list(JOINT_NAMES):
        raise ValueError("Expected S2 72-channel joint statistics")
    packed = np.asarray(prediction)
    if packed.ndim < 2 or packed.shape[-1] != 80 or not np.isfinite(packed).all():
        raise ValueError("Expected finite S2 80-slot action predictions")
    actions = packed[..., ACTION_INDICES] * stats["action"]["scale"] + stats["action"]["offset"]
    return decode72(state, actions, residual_scale=residual_scale)


def _validation_families(families: dict[str, str]) -> set[str]:
    """Choose complete scene families totaling ten held-out episodes.

    Labels are considered in sorted order for a reproducible split. The input
    maps trajectory digests to externally assigned scene-family identifiers.

    Raises:
        ValueError: Family labels cannot form an exact ten-episode holdout.
    """
    sizes = {family: list(families.values()).count(family) for family in set(families.values())}
    choices: dict[int, tuple[str, ...]] = {0: ()}
    for family in sorted(sizes):
        for size, selected in tuple(choices.items()):
            total = size + sizes[family]
            if total <= 10 and total not in choices:
                choices[total] = (*selected, family)
    if 10 not in choices:
        raise ValueError("Scene families cannot form an exact ten-episode validation split")
    return set(choices[10])


class S2Windows72:
    """Serve 32-step v2 windows with aligned actions, video, and tactile rows."""

    sites = SITES
    regions = REGIONS
    task = TASK
    prompt = PROMPT
    read_episode = staticmethod(_read_episode)
    cache_bytes = 1024**3

    def __init__(self, manifest: Path, stats: Path, split: str, training: bool) -> None:
        meta = read(manifest)
        self.stats = read(stats)
        if (meta["schema"] != SCHEMA or meta["task_name"] != self.task or self.stats["schema"] != SCHEMA
                or self.stats["joint_names"] != list(JOINT_NAMES)
                or meta["stats_sha256"] != file_hash(stats) or self.stats["episodes"] != meta["episodes"]
                or meta["action_slots"] != ACTION_SLOTS or meta["state_slots"] != STATE_SLOTS):
            raise ValueError("S2 72 manifest and normalization mismatch")
        splits = [episode["split"] for episode in meta["episodes"].values()]
        if ((meta["probe"] and (len(splits) != 1 or splits != ["train"]))
                or (not meta["probe"] and (len(splits) != ACCEPTED_EPISODES
                                           or splits.count("train") != 90
                                           or splits.count("val") != 10))):
            raise ValueError("Expected one probe or exactly 90 training and 10 validation episodes")
        if not meta["probe"]:
            family_splits: dict[str, str] = {}
            for episode in meta["episodes"].values():
                family = episode.get("scene_family")
                if not isinstance(family, str) or not family:
                    raise ValueError("Missing scene family on an accepted S2 episode")
                if family in family_splits and family_splits[family] != episode["split"]:
                    raise ValueError(f"Scene family crosses training and validation: {family}")
                family_splits[family] = episode["split"]
        if training and (meta["probe"] or not any(ep["split"] == "val" for ep in meta["episodes"].values())):
            raise ValueError("S2 training requires reviewed training and held-out demonstrations")
        self.normalization_stats_path = str(stats)
        self.recordings: dict[str, bytes] = {}
        remaining = self.cache_bytes if training else 0
        self.episodes = {}
        self.windows = []
        self.rows = {}
        for source, episode in meta["episodes"].items():
            if episode["split"] != split:
                continue
            path = Path(source)
            content = path.read_bytes() if path.stat().st_size <= remaining else None
            actual = file_hash(path) if content is None else sha256(content).hexdigest()
            if actual != episode["sha256"]:
                raise ValueError(f"Recording changed: {source}")
            states, commands, next_states, digest = self.read_episode(path, meta["probe"], content)
            if digest != episode["trajectory_sha256"]:
                raise ValueError(f"Trajectory changed: {source}")
            if content is not None:
                self.recordings[source] = content
                remaining -= len(content)
            self.rows[source] = states, commands, next_states
            self.episodes[source] = dict(segments=[[0, len(states) + 1]])
            self.windows.extend((source, start) for start in range(len(states) - 32 + 1))
        if not self.windows:
            raise ValueError(f"No S2 72 windows in {split}")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict:
        source, start = self.windows[index]
        states, commands, next_states = self.rows[source]
        actions = _encode_window(states, commands, next_states, start)
        content = self.recordings.get(source)
        with h5py.File(source if content is None else BytesIO(content), "r") as archive:
            touch = read_touch(self, source, start, archive)
            video = []
            for row in start + VIDEO_ROWS:
                images = {name: _decode_rgb(archive[f"cameras/{name}/rgb"][row]) for name in CAMERAS}
                video.append(assemble_multiview_layout(images, CAMERAS, 384, 320))
        action_mask = torch.from_numpy(ACTION_MASK.copy()).reshape(1, 80)
        state_mask = torch.from_numpy(STATE_MASK.copy()).reshape(1, 80)
        return dict(**touch, video=video, vace_video=None, first_frame_image=[video[0]],
                    video_mask=torch.ones(len(video), dtype=torch.bool), prompt=self.prompt,
                    action=_normalize(actions, self.stats["action"], True),
                    action_mask=action_mask.repeat(32, 1),
                    proprio=_normalize(states[start:start + 1], self.stats["state"], False),
                    proprio_mask=state_mask)


@register_dataset(SCHEMA)
class S2Mixture72(Bench2DexPhase2Mixture):
    """Register reviewed v2 episodes for configuration-driven sampling."""

    windows_type = S2Windows72
    frequency_hz = 20

    @classmethod
    def from_config(cls, config: dict, split: str = "train") -> "S2Mixture72":
        """Require separate 72-action and 58-state S2 slot mappings."""
        if (config.get("action_mode") != "joint" or config.get("action_space") != ACTION_SPACE
                or config.get("unify_action_map") != ACTION_SLOTS
                or config.get("unify_state_map") != STATE_SLOTS
                or config.get("task_name") != cls.windows_type.task or config.get("text_cache_dir") is not None):
            raise ValueError("Expected the S2 72 configuration without an offline text cache")
        return build_s2_72(Path(config["manifest_path"]), Path(config["stats_path"]),
                           int(config["seed"]), True, split, mixture=cls)


def build_s2_72(manifest: Path, stats: Path, seed: int, training: bool,
                split: str = "train", *, mixture: type[S2Mixture72] = S2Mixture72) -> S2Mixture72:
    """Wrap S2 v2 windows in the upstream epoch sampler."""
    windows = mixture.windows_type(manifest, stats, split, training)
    dataset = mixture([windows], [windows.task], seed=seed, split=split)
    dataset.training_data_contract = dict(dataset_type=SCHEMA, split=split, manifest_sha256=file_hash(manifest),
                                          normalization_sha256=file_hash(stats), seed=seed,
                                          action_slots=ACTION_SLOTS, state_slots=STATE_SLOTS,
                                          scene_family_map_sha256=read(manifest)["scene_family_map_sha256"],
                                          joint_names=list(JOINT_NAMES), tactile_fps=mixture.frequency_hz)
    if mixture is not S2Mixture72:
        dataset.training_data_contract.update(task_name=windows.task, prompt=windows.prompt,
                                              dataset_type=mixture.dataset_type,
                                              command_sampling="instantaneous_1khz_point_samples")
    return dataset


def main() -> None:
    """Split complete recordings and fit training-only action and state statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, nargs="+", required=True)
    parser.add_argument("--scene-families", type=Path,
                        help="JSON mapping trajectory SHA-256 to scene-family label; required for 100 episodes")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--full-action-range", action="store_true",
                        help="Preserve extreme commands using train-only per-channel extrema")
    args = parser.parse_args()
    paths = sorted(path.resolve(strict=True) for path in args.recordings)
    if (args.probe and len(paths) != 1) or (not args.probe and len(paths) != ACCEPTED_EPISODES):
        parser.error("Provide one diagnostic probe or exactly 100 reviewed demonstrations")
    if (args.probe and args.scene_families is not None) or (not args.probe and args.scene_families is None):
        parser.error("--scene-families is required for accepted episodes and forbidden for a probe")
    family_labels = {} if args.probe else read(args.scene_families)
    if not isinstance(family_labels, dict):
        raise ValueError("Expected a JSON object mapping trajectory SHA-256 to scene family")
    episodes = {}
    recorded = {}
    seen = set()
    for path in paths:
        states, commands, next_states, digest = _read_episode(path, args.probe)
        if digest in seen:
            raise ValueError(f"Repeated trajectory: {path}")
        seen.add(digest)
        recorded[str(path)] = states, commands, next_states, digest
    if not args.probe and (set(family_labels) != seen
                           or any(not isinstance(family, str) or not family
                                  for family in family_labels.values())):
        raise ValueError("Scene-family map must label each accepted trajectory exactly once")
    validation_families = set() if args.probe else _validation_families(family_labels)
    actions = []
    anchors = []
    for source, (states, commands, next_states, digest) in recorded.items():
        family = "probe" if args.probe else family_labels[digest]
        split = "val" if family in validation_families else "train"
        episodes[source] = dict(split=split, scene_family=family,
                                sha256=file_hash(Path(source)), trajectory_sha256=digest)
        if split == "train":
            anchors.append(states[:len(states) - 32 + 1])
            actions.extend(_encode_window(states, commands, next_states, start)
                           for start in range(len(states) - 32 + 1))
    root = args.output
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    stats = root / "joint72_stats.json"
    manifest = root / "manifest.json"
    write(stats, dict(schema=SCHEMA, episodes=episodes, joint_names=list(JOINT_NAMES),
                      action=_stats(actions, args.full_action_range), state=_stats(anchors)))
    write(manifest, dict(schema=SCHEMA, task_name=TASK, probe=args.probe, episodes=episodes,
                         scene_family_map_sha256=None if args.probe else file_hash(args.scene_families),
                         action_slots=ACTION_SLOTS, state_slots=STATE_SLOTS, stats_sha256=file_hash(stats)))
    for split in (["train"] if args.probe else ["train", "val"]):
        dataset = S2Windows72(manifest, stats, split, False)
        for index in (0, len(dataset) - 1):
            sample = dataset[index]
            if (sample["action"].shape != (32, 80) or sample["proprio"].shape != (1, 80)
                    or sample["action_mask"].sum() != 32 * 72
                    or sample["proprio_mask"].sum() != 58 or len(sample["video"]) != 9
                    or sample["tactile_maps"].shape != (4, 10, 1, 32, 32)
                    or sample["future_tactile_maps"].shape != (8, 10, 1, 32, 32)):
                raise ValueError(f"Invalid S2 72 sample {split} at {index}")
        print(f"{split}: {len(dataset)} windows; diagnostic={args.probe}")


if __name__ == "__main__":
    main()
