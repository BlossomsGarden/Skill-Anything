"""Prepare and read S2 joint windows using the official phase-2 video and tactile clocks."""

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
from .prepare import PROMPT, TASK
from .s2_actions import JOINT_NAMES, MASK, decode, encode, pack, unpack


SCHEMA = "s2_touchwam_arm_step_delta_hand_absolute_v1"
SLOTS = ["0-6", "34-40", "10-31", "44-65"]


def _read_episode(path: Path, probe: bool, content: bytes | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    with h5py.File(path if content is None else BytesIO(content), "r") as archive:
        if (archive.attrs.get("schema") != "s2_touchwam_recording_v1" or not archive.attrs.get("complete")
                or archive.attrs["probe"] != probe
                or archive["robot/joint_names"].asstr()[:].tolist() != list(JOINT_NAMES)):
            raise ValueError(f"Incompatible S2 episode: {path}")
        states = archive["robot/qpos"][:]
        targets = archive["action/commanded"][:]
        count = len(states)
        if (count < 33 or states.shape != (count, 58) or targets.shape != states.shape
                or not np.isfinite([states, targets]).all()
                or not np.array_equal(archive["time/seconds"][:], np.arange(count) / 20)
                or any(len(archive[f"cameras/{camera}/rgb"]) != count for camera in CAMERAS)
                or any(archive[f"robot/tactile/tacmap/{site}"].shape != (count, 240, 240) for site in SITES)):
            raise ValueError(f"Invalid 20 Hz episode: {path}")
        evidence = json.loads(archive.attrs["evidence"])
        return states, targets, "probe" if probe else evidence["trajectory.npz"]


def _stats(rows: list[np.ndarray], full_range: bool = False) -> dict:
    values = np.concatenate(rows).astype(np.float64)
    if full_range:
        low, high = values.min(axis=0), values.max(axis=0)
    else:
        low, high = np.quantile(values, [0.01, 0.99], axis=0)
    center = (high + low) / 2
    return dict(offset=center, scale=np.maximum((high - low) / 2, 1e-6))


def _normalize(values: np.ndarray, stats: dict) -> torch.Tensor:
    normalized = (values - stats["offset"]) / stats["scale"]
    return torch.from_numpy(pack(np.clip(normalized, -1, 1).astype(np.float32)))


def decode_prediction(state: np.ndarray, prediction: np.ndarray, stats: dict) -> np.ndarray:
    """Convert normalized (..., T, 80) predictions to joint targets in radians, not motor commands."""
    if stats["schema"] != SCHEMA or stats["joint_names"] != list(JOINT_NAMES):
        raise ValueError("Expected S2 joint statistics, not relative EEF statistics")
    raw = unpack(prediction) * stats["action"]["scale"] + stats["action"]["offset"]
    return decode(state, raw)


class S2Windows:
    """Serve one split of contiguous 32-action windows, with four past/current tactile rows."""

    sites = SITES
    regions = REGIONS

    def __init__(self, manifest: Path, stats: Path, split: str, training: bool) -> None:
        meta = read(manifest)
        self.stats = read(stats)
        if (meta["schema"] != SCHEMA or meta["task_name"] != TASK or self.stats["schema"] != SCHEMA
                or self.stats["joint_names"] != list(JOINT_NAMES)
                or meta["stats_sha256"] != file_hash(stats) or self.stats["episodes"] != meta["episodes"]):
            raise ValueError("S2 manifest and normalization mismatch")
        if training and (meta["probe"] or not any(ep["split"] == "val" for ep in meta["episodes"].values())):
            raise ValueError("S2 training requires reviewed training and held-out demonstrations")
        self.normalization_stats_path = str(stats)
        self.recordings: dict[str, bytes] = {}
        remaining = 1024**3 if training else 0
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
            states, targets, digest = _read_episode(path, meta["probe"], content)
            if content is not None:
                self.recordings[source] = content
                remaining -= len(content)
            if digest != episode["trajectory_sha256"]:
                raise ValueError(f"Trajectory changed: {source}")
            self.rows[source] = states, targets
            self.episodes[source] = dict(segments=[[0, len(states)]])
            self.windows.extend((source, start) for start in range(len(states) - 32))
        if not self.windows:
            raise ValueError(f"No S2 windows in {split}")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict:
        source, start = self.windows[index]
        states, targets = self.rows[source]
        actions = encode(states[start], targets[start:start + 32])
        content = self.recordings.get(source)
        with h5py.File(source if content is None else BytesIO(content), "r") as archive:
            touch = read_touch(self, source, start, archive)
            video = []
            for row in start + VIDEO_ROWS:
                images = {name: _decode_rgb(archive[f"cameras/{name}/rgb"][row]) for name in CAMERAS}
                video.append(assemble_multiview_layout(images, CAMERAS, 384, 320))
        mask = torch.from_numpy(MASK.copy()).reshape(1, 80)
        return dict(**touch, video=video, vace_video=None, first_frame_image=[video[0]],
                    video_mask=torch.ones(len(video), dtype=torch.bool), prompt=PROMPT,
                    action=_normalize(actions, self.stats["action"]), action_mask=mask.repeat(32, 1),
                    proprio=_normalize(states[start:start + 1], self.stats["state"]), proprio_mask=mask)


@register_dataset(SCHEMA)
class S2Mixture(Bench2DexPhase2Mixture):
    """Register only reviewed campaigns for configuration-driven training or evaluation."""

    @classmethod
    def from_config(cls, config: dict, split: str = "train") -> "S2Mixture":
        """Require the S2 mapping and reject unsupported offline text caches."""
        if (config.get("action_mode") != "joint" or config.get("action_space") != "arm_step_delta_hand_absolute_v1"
                or config.get("unify_action_map") != SLOTS or config.get("unify_state_map") != SLOTS
                or config.get("task_name") != TASK or config.get("text_cache_dir") is not None):
            raise ValueError("Expected the S2 joint configuration without an offline text cache")
        return build_s2(Path(config["manifest_path"]), Path(config["stats_path"]), int(config["seed"]), True, split)


def build_s2(manifest: Path, stats: Path, seed: int, training: bool, split: str = "train") -> S2Mixture:
    """Wrap the S2 dataset in the upstream epoch sampler without invoking the EEF converter."""
    windows = S2Windows(manifest, stats, split, training)
    dataset = S2Mixture([windows], [TASK], seed=seed, split=split)
    dataset.training_data_contract = dict(dataset_type=SCHEMA, split=split, manifest_sha256=file_hash(manifest),
                                          normalization_sha256=file_hash(stats), seed=seed, slots=SLOTS,
                                          joint_names=list(JOINT_NAMES), tactile_fps=20)
    return dataset


def main() -> None:
    """Fit only training windows; keep diagnostic probes separate from reviewed campaigns."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--full-action-range", action="store_true",
                        help="Preserve extreme commands using train-only per-joint extrema")
    args = parser.parse_args()
    paths = sorted(path.resolve(strict=True) for path in args.recordings)
    if (args.probe and len(paths) != 1) or (not args.probe and len(paths) < 2):
        parser.error("Provide one diagnostic probe or at least two reviewed demonstrations")
    holdout = set() if args.probe else set(np.random.default_rng(42).choice(
        len(paths), max(1, round(len(paths) * 0.1)), replace=False))
    episodes = {}
    actions = []
    anchors = []
    seen = set()
    for index, path in enumerate(paths):
        states, targets, digest = _read_episode(path, args.probe)
        if digest in seen:
            raise ValueError(f"Repeated trajectory: {path}")
        seen.add(digest)
        split = "val" if index in holdout else "train"
        episodes[str(path)] = dict(split=split, sha256=file_hash(path), trajectory_sha256=digest)
        if split == "train":
            anchors.append(states[:-32])
            actions.extend(encode(states[start], targets[start:start + 32]) for start in range(len(states) - 32))
    root = args.output
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    stats = root / "joint_stats.json"
    manifest = root / "manifest.json"
    write(stats, dict(schema=SCHEMA, episodes=episodes, joint_names=list(JOINT_NAMES),
                      action=_stats(actions, args.full_action_range), state=_stats(anchors)))
    write(manifest, dict(schema=SCHEMA, task_name=TASK, probe=args.probe,
                         episodes=episodes, stats_sha256=file_hash(stats)))
    for split in (["train"] if args.probe else ["train", "val"]):
        dataset = S2Windows(manifest, stats, split, False)
        for index in (0, len(dataset) - 1):
            sample = dataset[index]
            if (sample["action"].shape != (32, 80) or sample["proprio"].shape != (1, 80)
                    or sample["action_mask"].sum() != 32 * 58 or len(sample["video"]) != 9
                    or sample["tactile_maps"].shape != (4, 10, 1, 32, 32)
                    or sample["future_tactile_maps"].shape != (8, 10, 1, 32, 32)):
                raise ValueError(f"Invalid S2 sample {split} at {index}")
        print(f"{split}: {len(dataset)} windows; diagnostic={args.probe}")


if __name__ == "__main__":
    main()
