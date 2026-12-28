"""Seeded motion families and success-conditioned sampling for bottle demonstrations."""

from collections import Counter
from dataclasses import replace

import numpy as np

from .bottle_contact_ik import GraspPlan
from .bottle_feedback import DECISION_MS, MIN_CONTACT_MS, MIN_LOAD_N, WINDOW_MS
from .bottle_s2 import BottleS2Scenario
from .bottle_s2_diversity import sample_candidates


MINIMUM = {
    "recovered": 25, "direct": 25, "near_empty": 12, "far_high": 6,
    "high": 18, "far": 18, "strokes_4": 10, "strokes_5": 20, "strokes_6": 10,
    **{f"cell_{x}_{height}": 2 for x in range(4) for height in range(4)},
}
X_EDGES_M = (-0.045, -0.0225, 0.0, 0.0225, 0.045)
HEIGHT_EDGES_M = (0.0, 0.02, 0.04, 0.06, 0.08)


def _labels(entry: dict) -> list[str]:
    scene = entry["scenario"]
    trial = entry["trials"][-1]
    labels = [f"strokes_{trial['plan']['strokes']}"]
    x_bin = np.searchsorted(X_EDGES_M[1:-1], scene["xy_m"][0], side="right")
    h_bin = np.searchsorted(HEIGHT_EDGES_M[1:-1], scene["table_height_m"], side="right")
    labels.append(f"cell_{x_bin}_{h_bin}")
    far = scene["xy_m"][0] >= 0.0225
    high = scene["table_height_m"] >= 0.06
    if far and high:
        labels.append("far_high")
    if far:
        labels.append("far")
    if high:
        labels.append("high")
    if scene["water_fill_fraction"] < 0.1:
        labels.append("near_empty")
    if entry["index"]:
        audit = trial["pinch_audit"]
        if not audit["passed"] or audit["regrasp"] != trial["feedback"]["regrasp"]:
            raise ValueError("Unverified feedback cannot contribute to coverage")
        labels.append("recovered" if audit["regrasp"] else "direct")
    return labels


def enrichment_report(entries: list[dict]) -> dict:
    """Count verified episodes, allowing a single success to fill multiple quotas."""
    counts = Counter(label for row in entries for label in _labels(row))
    missing = {key: n - counts[key] for key, n in MINIMUM.items() if counts[key] < n}
    plans = [row["trials"][-1]["plan"] for row in entries]
    distinct = len({tuple(sorted(plan.items())) for plan in plans})
    contract = dict(version="pinch_recovery_v2", minimum=MINIMUM, decision_ms=DECISION_MS,
                    x_edges_m=list(X_EDGES_M), table_edges_m=list(HEIGHT_EDGES_M),
                    window_ms=WINDOW_MS, min_contact_ms=MIN_CONTACT_MS, min_load_n=MIN_LOAD_N,
                    far_x_m=0.0225, high_table_m=0.06, near_empty_below=0.1)
    return dict(contract=contract, counts=dict(counts), missing=missing, unique_plans=distinct,
                passed=len(entries) == 100 and not missing and distinct == 100)


def admits(entries: list[dict], candidate: dict) -> bool:
    """Keep enough open slots for unfilled quotas, with a stable acceptance prefix."""
    proposed = enrichment_report([*entries, candidate])
    remaining = 99 - len(entries)
    if remaining == 0:
        return proposed["passed"]
    if proposed["unique_plans"] != len(entries) + 1 or max(proposed["missing"].values(), default=0) > remaining:
        return False
    missing = enrichment_report(entries)["missing"]
    return sum(missing.values()) < 100 - len(entries) or any(
        label in missing for label in _labels(candidate)
    )


def initial_opening(seed: int, index: int) -> float:
    """Sample residual aperture independently of contact and later branch selection."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(3, index)))
    return float(rng.uniform(0.11, 0.245))


def sample_plan(seed: int, index: int, scene: BottleS2Scenario) -> GraspPlan:
    """Draw the approach, support, grip, twist schedule and object-relative drop point.

    The turn budget stays similar across families. Longer sweeps start farther
    back to keep the wrist near its useful range at the end of each turn.
    """
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(4, index)))
    near_empty = scene.water_fill_fraction < 0.10
    weights = [0.44, 0.50, 0.06] if near_empty else [0.32, 0.40, 0.28]
    strokes = int(rng.choice([4, 5, 6], p=weights))
    start, sweep, period = {4: (-0.49, 2.27, 2.60), 5: (-0.18, 1.87, 2.22),
                            6: (-0.18, 1.59, 2.04)}[strokes]
    return GraspPlan(
        support_angle=rng.uniform(0.20, 0.30),
        support_height=rng.uniform(0.70, 0.76) if near_empty else rng.uniform(0.68, 0.79),
        support_squeeze=rng.uniform(0.0019, 0.0023) if near_empty else rng.uniform(0.0020, 0.0029),
        pinch_squeeze=rng.uniform(0.0029, 0.0032),
        pinch_depth=rng.uniform(0.0035, 0.0043),
        pinch_start=start + rng.uniform(-0.035, 0.035),
        pinch_sweep=sweep + rng.uniform(-0.035, 0.035),
        strokes=strokes, stroke_s=period + rng.uniform(-0.14, 0.14),
        approach_y=rng.uniform(0.092, 0.128),
        place_x=rng.uniform(-0.095, -0.055), place_y=rng.uniform(-0.228, -0.183),
        place_height=rng.uniform(0.018, 0.021), release_lift=rng.uniform(0.007, 0.012),
    )


def _cell_sample(scene: BottleS2Scenario, key: str, rng: np.random.Generator) -> BottleS2Scenario:
    _, x, height = key.split("_")
    col, row = int(x), int(height)
    x_min, x_max = X_EDGES_M[col:col + 2]
    low, high = HEIGHT_EDGES_M[row:row + 2]
    if col == 3:
        x_max = 0.035
    top_scale = 0.93 if col + row >= 5 else 1.02
    return replace(scene, xy_m=(rng.uniform(x_min, x_max), rng.uniform(-0.01, 0.034)),
                   table_height_m=rng.uniform(low, high), body_height_scale=rng.uniform(0.88, top_scale),
                   water_fill_fraction=rng.uniform(0.2, 0.75))


def enriched_batch(seed: int, batch: int, entries: list[dict]) -> tuple[BottleS2Scenario, ...]:
    """Allocate more LHS proposals to underrepresented successful scene strata.

    Args:
        seed: Collection seed.
        batch: Zero-based batch, with a fixed 99-index stride for resumption.
        entries: Previously accepted prefix, including the source anchor.

    Returns:
        A deterministic batch with the original friction and appearance draws.
        Targeted samples condition height and reach together. General proposals
        retain the original range of tall, wide and off-axis objects.
    """
    missing = enrichment_report(entries)["missing"]
    count = min(99, max(24, 3 * (100 - len(entries))))
    samples = sample_candidates(seed + batch, count=count)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(5, batch)))
    targets = []
    for key, factor in (("far_high", 4), ("near_empty", 4), ("high", 1), ("far", 1)):
        targets.extend([key] * (missing.get(key, 0) * factor))
    if batch:
        for key, deficit in missing.items():
            if key.startswith("cell_"):
                targets.extend([key] * (4 * deficit))
    if len(entries) < 90:
        targets.extend(["general"] * max(24, count - len(targets)))
    if not targets:
        targets = ["general"]
    rng.shuffle(targets)
    proposals = []
    for i, scene in enumerate(samples):
        group = targets[i % len(targets)]
        if group.startswith("cell_"):
            scene = _cell_sample(scene, group, rng)
        elif group == "near_empty":
            scene = replace(scene, water_fill_fraction=rng.uniform(0.015, 0.0999),
                            xy_m=(rng.uniform(-0.032, 0.012), rng.uniform(-0.025, 0.026)),
                            table_height_m=rng.uniform(0.012, 0.038),
                            body_height_scale=rng.uniform(0.88, 1.01))
        elif group == "far":
            scene = replace(scene, xy_m=(rng.uniform(0.0225, 0.045), rng.uniform(-0.009, 0.035)))
        elif group == "high":
            scene = replace(scene, table_height_m=rng.uniform(0.06, 0.08),
                            body_height_scale=rng.uniform(0.88, 0.98))
        elif group == "far_high":
            scene = replace(scene, body_height_scale=rng.uniform(0.88, 0.918),
                            xy_m=(rng.uniform(0.0225, 0.035), rng.uniform(0.004, 0.035)),
                            table_height_m=rng.uniform(0.06, 0.071),
                            water_fill_fraction=rng.uniform(0.26, 0.75))
        proposals.append(scene)
    return tuple(proposals)
