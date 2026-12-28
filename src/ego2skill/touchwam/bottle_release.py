"""Publish complete 30 Hz bottle recordings with training-only joint72 statistics.

The release keeps the S2 72-channel action contract and separates the bottle
task by its task name, source collection, and recording frequency.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np

from ego2skill.tools.io import file_hash, read, write
from .bottle_dataset import PROMPT, TASK, read_episode
from .s2_actions import JOINT_NAMES
from .s2_dataset72 import (
    ACCEPTED_EPISODES, ACTION_SLOTS, SCHEMA, STATE_SLOTS, _encode_window, _stats,
)


FREQUENCY_HZ = 30
COLLECTION_SCHEMA = "bottle_s2_episodes_v2"
RECORDING_SCHEMA = "s2_bottle_rgb30_v2"
X_EDGES_M = (-0.045, -0.0225, 0.0, 0.0225, 0.045)
HEIGHT_EDGES_M = (0.0, 0.02, 0.04, 0.06, 0.08)
MINIMUM = {
    "recovered": 25, "direct": 25, "near_empty": 12, "far_high": 6,
    "high": 18, "far": 18, "strokes_4": 10, "strokes_5": 20,
    "strokes_6": 10,
    **{f"cell_{x}_{height}": 2 for x in range(4) for height in range(4)},
}


def _collection_path(collection: Path) -> Path:
    """Resolve a collection root, episodes directory, or episodes manifest."""
    if collection.is_dir():
        if (collection / "episodes" / "manifest.json").is_file():
            return collection / "episodes" / "manifest.json"
        return collection / "manifest.json"
    return collection


def _families(entries: list[dict]) -> dict[str, str]:
    """Assign accepted trajectories to the original 4 by 4 scene cells."""
    families = {}
    for entry in entries:
        scene = entry["scenario"]
        x = float(scene["xy_m"][0])
        height = float(scene["table_height_m"])
        if not (np.isfinite(x) and np.isfinite(height)
                and X_EDGES_M[0] <= x <= X_EDGES_M[-1]
                and HEIGHT_EDGES_M[0] <= height <= HEIGHT_EDGES_M[-1]):
            raise ValueError(f"Scene position outside the 4x4 grid: {entry['index']}")
        column = min(int(np.searchsorted(X_EDGES_M[1:-1], x, side="right")), 3)
        row = min(int(np.searchsorted(HEIGHT_EDGES_M[1:-1], height, side="right")), 3)
        digest = entry["trajectory_sha256"]
        if digest in families:
            raise ValueError(f"Repeated source trajectory: {digest}")
        families[digest] = f"cell_{column}_{row}"
    return families


def _validation_families(families: dict[str, str], reference: str) -> set[str]:
    """Hold out ten whole cells while preserving the reference and far/high scenes."""
    sizes = Counter(families.values())
    reference_family = families[reference]
    choices: dict[int, tuple[tuple[int, int, int, int, tuple[str, ...]], tuple[str, ...]]] = {
        0: ((0, 0, 0, 0, ()), ())
    }
    for family in sorted(sizes):
        for total, (_, selected) in tuple(choices.items()):
            new_total = total + sizes[family]
            if new_total > 10:
                continue
            selected = (*selected, family)
            score = (
                sum(sizes[name] for name in selected if name == reference_family),
                sum(sizes[name] for name in selected if name == "cell_3_3"),
                sum(sizes[name] for name in selected if name.endswith("_3")),
                sum(sizes[name] for name in selected if name.startswith("cell_3_")),
                selected,
            )
            if new_total not in choices or score < choices[new_total][0]:
                choices[new_total] = score, selected
    if 10 not in choices:
        raise ValueError("Scene cells cannot form an exact ten-episode holdout")
    return set(choices[10][1])


def _check_enrichment(collection: dict) -> list[dict]:
    """Recount accepted pinch and grid coverage without importing simulation code."""
    entries = collection["accepted"]
    if (collection.get("schema") != COLLECTION_SCHEMA or collection.get("complete") is not True
            or collection.get("target") != ACCEPTED_EPISODES
            or len(entries) != ACCEPTED_EPISODES or entries[0]["index"] != 0
            or any(not entry.get("robot_demo_validated") for entry in entries)
            or len({entry["index"] for entry in entries}) != ACCEPTED_EPISODES
            or len({entry["control_sha256"] for entry in entries}) != ACCEPTED_EPISODES):
        raise ValueError("Expected a complete 100-episode bottle collection")
    report = collection.get("enrichment", {})
    contract = report.get("contract", {})
    if (contract.get("version") != "pinch_recovery_v2"
            or contract.get("minimum") != MINIMUM
            or contract.get("x_edges_m") != list(X_EDGES_M)
            or contract.get("table_edges_m") != list(HEIGHT_EDGES_M)):
        raise ValueError("Expected the reviewed 4x4 bottle enrichment contract")
    families = _families(entries)
    counts: Counter[str] = Counter()
    plans = set()
    for entry in entries:
        scene = entry["scenario"]
        trial = entry["trials"][-1]
        plan = trial["plan"]
        plans.add(json.dumps(plan, sort_keys=True, allow_nan=False))
        counts[f"strokes_{plan['strokes']}"] += 1
        counts[families[entry['trajectory_sha256']]] += 1
        far = scene["xy_m"][0] >= contract["far_x_m"]
        high = scene["table_height_m"] >= contract["high_table_m"]
        counts.update({"far": int(far), "high": int(high), "far_high": int(far and high),
                       "near_empty": int(scene["water_fill_fraction"] < contract["near_empty_below"])})
        if entry["index"]:
            audit = trial["pinch_audit"]
            if not audit["passed"] or audit["regrasp"] != trial["feedback"]["regrasp"]:
                raise ValueError(f"Unverified pinch feedback: {entry['index']}")
            counts["recovered" if audit["regrasp"] else "direct"] += 1
    missing = {key: needed - counts[key] for key, needed in MINIMUM.items() if counts[key] < needed}
    if (missing or len(plans) != ACCEPTED_EPISODES or report.get("passed") is not True
            or report.get("missing") != missing or report.get("counts") != dict(counts)
            or report.get("unique_plans") != len(plans)):
        raise ValueError("Collection enrichment counts or distinct plans changed")
    return entries


def _family_digest(families: dict[str, str]) -> str:
    """Fingerprint the source-to-scene assignment independently of JSON layout."""
    return sha256(json.dumps(families, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_release(collection: Path, manifest: Path, stats: Path) -> None:
    """Check release provenance, splits, and statistics using only JSON files.

    Args:
        collection: Collection root, episodes directory, or episodes manifest.
        manifest: Published 72-channel manifest path.
        stats: Published training-only normalization statistics path.

    Raises:
        ValueError: Provenance, scene split, enrichment, or statistics differ.
    """
    source_path = _collection_path(Path(collection))
    source = read(source_path)
    entries = _check_enrichment(source)
    families = _families(entries)
    validation = _validation_families(families, entries[0]["trajectory_sha256"])
    meta = read(manifest)
    normalization = read(stats)
    expected = {entry["trajectory_sha256"]: entry for entry in entries}
    episodes = meta.get("episodes", {})
    if (meta.get("schema") != SCHEMA or normalization.get("schema") != SCHEMA
            or meta.get("task_name") != TASK or meta.get("prompt") != PROMPT
            or meta.get("frequency_hz") != FREQUENCY_HZ
            or normalization.get("frequency_hz") != FREQUENCY_HZ
            or meta.get("probe") is not False
            or meta.get("collection_sha256") != file_hash(source_path)
            or meta.get("scene_family_map_sha256") != _family_digest(families)
            or meta.get("stats_sha256") != file_hash(stats)
            or meta.get("action_slots") != ACTION_SLOTS
            or meta.get("state_slots") != STATE_SLOTS
            or normalization.get("joint_names") != list(JOINT_NAMES)
            or normalization.get("episodes") != episodes
            or len(episodes) != ACCEPTED_EPISODES):
        raise ValueError("Bottle release metadata or source collection changed")
    seen = set()
    splits = Counter()
    for name, episode in episodes.items():
        digest = episode.get("trajectory_sha256")
        if digest not in expected or digest in seen:
            raise ValueError(f"Missing or repeated collection source: {name}")
        entry = expected[digest]
        family = families[digest]
        split = "val" if family in validation else "train"
        if (not Path(name).is_absolute()
                or Path(name).name != f"{entry['directory']}.hdf5"
                or episode.get("candidate") != entry["index"]
                or episode.get("scene_family") != family
                or episode.get("split") != split
                or not isinstance(episode.get("sha256"), str)
                or len(episode["sha256"]) != 64):
            raise ValueError(f"Invalid source association or split: {name}")
        seen.add(digest)
        splits[split] += 1
    if seen != set(expected) or splits != {"train": 90, "val": 10}:
        raise ValueError("Expected 90 training and 10 held-out complete scene families")
    for key, width in (("state", 58), ("action", 72)):
        values = normalization.get(key, {})
        offset = np.asarray(values.get("offset"))
        scale = np.asarray(values.get("scale"))
        if (offset.shape != (width,) or scale.shape != (width,)
                or not np.isfinite(offset).all() or not np.isfinite(scale).all()
                or not np.all(scale >= 1e-6)):
            raise ValueError(f"Invalid training {key} statistics")


def main() -> None:
    """Publish one reviewed collection with matching 30 Hz recording files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source_path = _collection_path(args.collection).resolve(strict=True)
    entries = _check_enrichment(read(source_path))
    families = _families(entries)
    validation = _validation_families(families, entries[0]["trajectory_sha256"])
    paths = {entry["index"]: (args.recordings / f"{entry['directory']}.hdf5").resolve(strict=True)
             for entry in entries}
    if (len(set(paths.values())) != ACCEPTED_EPISODES
            or {path.resolve() for path in args.recordings.glob("*.hdf5")} != set(paths.values())):
        raise ValueError("Recordings must contain exactly the 100 accepted collection files")
    episodes = {}
    anchors = []
    actions = []
    for entry in entries:
        path = paths[entry["index"]]
        content = path.read_bytes()
        digest_file = sha256(content).hexdigest()
        states, commands, next_states, digest = read_episode(path, False, content)
        with h5py.File(BytesIO(content), "r") as archive:
            if (archive.attrs.get("schema") != RECORDING_SCHEMA
                    or archive.attrs.get("complete") != True
                    or archive.attrs.get("frequency_hz") != FREQUENCY_HZ
                    or archive.attrs.get("candidate") != entry["index"]
                    or archive.attrs.get("trajectory_sha256") != entry["trajectory_sha256"]
                    or archive.attrs.get("evidence_sha256") != entry["evidence_sha256"]
                    or json.loads(archive.attrs["scenario"]) != entry["scenario"]):
                raise ValueError(f"Recording and collection differ: {path}")
        if digest != entry["trajectory_sha256"]:
            raise ValueError(f"Recording source trajectory changed: {path}")
        family = families[digest]
        split = "val" if family in validation else "train"
        episodes[str(path)] = dict(split=split, scene_family=family, candidate=entry["index"],
                                   sha256=digest_file, trajectory_sha256=digest)
        if split == "train":
            window_count = len(states) - 31
            anchors.append(states[:window_count])
            actions.extend(_encode_window(states, commands, next_states, start)
                           for start in range(window_count))
    root = args.output
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    stats = root / "joint72_stats.json"
    manifest = root / "manifest.json"
    write(stats, dict(schema=SCHEMA, frequency_hz=FREQUENCY_HZ, episodes=episodes,
                      joint_names=list(JOINT_NAMES), action=_stats(actions), state=_stats(anchors)))
    write(manifest, dict(schema=SCHEMA, task_name=TASK, prompt=PROMPT,
                         frequency_hz=FREQUENCY_HZ, probe=False, episodes=episodes,
                         collection_sha256=file_hash(source_path),
                         scene_family_map_sha256=_family_digest(families),
                         action_slots=ACTION_SLOTS, state_slots=STATE_SLOTS,
                         stats_sha256=file_hash(stats)))
    verify_release(source_path, manifest, stats)
    print(f"Published {len(episodes)} bottle recordings (90 train, 10 val): {root}")


if __name__ == "__main__":
    main()
