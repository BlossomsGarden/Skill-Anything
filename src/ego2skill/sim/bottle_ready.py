"""Seeded chest-level S2 reset targets and episode-level return checks."""

from dataclasses import asdict, dataclass

import numpy as np


COLLECTION_SCHEMA = "bottle_s2_episodes_v2"
MIRROR_TOLERANCE_M = 0.015
RETURN_TOLERANCE_RAD = 0.025


@dataclass(frozen=True)
class ReadyTarget:
    """One pair of mirrored palm targets in the fixed S2 world frame.

    Positive X is forward, Y points left, Z points up. Each wrist rotates
    outward by the same magnitude about Z, with opposite signs.
    """

    forward_m: float = 0.610
    half_span_m: float = 0.340
    height_m: float = 1.170
    yaw_deg: float = 25.0

    def palms(self) -> np.ndarray:
        """Return the left and right palm origins in metres, shape [2, 3]."""
        return np.array([[self.forward_m, sign * self.half_span_m, self.height_m]
                         for sign in (1, -1)])


JITTER = ReadyTarget(forward_m=0.025, half_span_m=0.015, height_m=0.025, yaw_deg=6.0)


def ready_distribution(relaxed: np.ndarray) -> dict:
    """Bind the source hand shape and seeded sampling contract to a collection."""
    if relaxed.shape != (2, 22) or not np.isfinite(relaxed).all():
        raise ValueError("Expected two finite source hand shapes")
    return dict(sampler="mirrored_chest_v1", nominal=asdict(ReadyTarget()), jitter=asdict(JITTER),
                relaxed_fingers_rad=relaxed.tolist(), return_to="episode_initial_qpos")


def ready_target(seed: int, index: int) -> ReadyTarget:
    """Sample a mirrored pose independently of geometry, workers and retries.

    Args:
        seed: Nonnegative collection seed.
        index: Global candidate ID. Zero is the unperturbed reference.

    Returns:
        One target for both reset and return, never an independent end draw.
    """
    if type(seed) is not int or type(index) is not int or min(seed, index) < 0:
        raise ValueError("Expected nonnegative integer seed and candidate index")
    if index == 0:
        return ReadyTarget()
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2, index)))
    nominal = asdict(ReadyTarget())
    return ReadyTarget(**{key: nominal[key] + float(rng.uniform(-span, span))
                          for key, span in asdict(JITTER).items()})


def matches_target(palms: np.ndarray, target: ReadyTarget) -> bool:
    """Require both endpoint palm pairs within 15 mm per target coordinate."""
    return bool(palms.shape == (2, 2, 3)
                and np.allclose(palms, target.palms(), atol=MIRROR_TOLERANCE_M, rtol=0))


def check_endpoints(joints: np.ndarray, expected: np.ndarray, palms: np.ndarray,
                    target: ReadyTarget | None = None) -> dict:
    """Check actual reset, settled return and left/right symmetry on replay.

    Args:
        joints: Native robot positions [time, 58] in radians, starting at reset.
        expected: This episode's own initial joint target [58] in radians.
        palms: Actual palm origins [start/end, left/right, xyz] in metres.
        target: Seeded pose for collection; omit only for standalone replay.

    Returns:
        JSON-ready evidence including maximum errors over the last 200 ms
        at 1 kHz, and the measured palm locations at both endpoints.
    """
    if (joints.ndim != 2 or joints.shape[1] != 58 or expected.shape != (58,)
            or palms.shape != (2, 2, 3) or not len(joints)):
        raise ValueError("Invalid S2 ready-pose evidence")
    initial = float(np.max(np.abs(joints[0] - expected)))
    returned = float(np.max(np.abs(joints[-200:] - joints[0])))
    mirrored = palms[:, 1] * [1, -1, 1]
    mirror_error = float(np.linalg.norm(palms[:, 0] - mirrored, axis=1).max())
    centered = (palms[:, 0] + mirrored) / 2
    center = ReadyTarget().palms()[0]
    bounds = JITTER.palms()[0] + MIRROR_TOLERANCE_M
    chest = bool(np.all(np.abs(centered - center) <= bounds))
    passed = (len(joints) > 200 and initial <= 1e-8 and returned <= RETURN_TOLERANCE_RAD
              and (target is None or matches_target(palms, target))
              and mirror_error <= MIRROR_TOLERANCE_M and chest)
    return dict(passed=passed, initial_error_rad=initial, settled_error_rad=returned,
                tolerance_rad=RETURN_TOLERANCE_RAD, mirror_error_m=mirror_error,
                mirror_tolerance_m=MIRROR_TOLERANCE_M, in_chest_region=chest,
                start_end_palms_m=palms.tolist())


def ready_coverage(entries: list[dict]) -> dict:
    """Measure accepted independent postures, not just the requested jitter.

    Args:
        entries: Nonempty list of physical rollouts in acceptance order.

    Returns:
        Unique reset count, measured palm spans and sampled wrist yaw span.
        Each axis must span at least half its proposed full range.
    """
    poses = np.array([entry["scenario"]["ready_qpos_rad"] for entry in entries])
    palms = np.array([entry["trials"][-1]["stages"]["ready_pose"]["start_end_palms_m"][0]
                      for entry in entries])
    if (poses.shape != (len(entries), 58) or palms.shape != (len(entries), 2, 3)
            or not np.isfinite(poses).all() or not np.isfinite(palms).all()):
        raise ValueError("Expected measured ready poses for every accepted episode")
    centered = (palms[:, 0] + palms[:, 1] * [1, -1, 1]) / 2
    yaw = [entry["ready_target"]["yaw_deg"] for entry in entries]
    spans = np.ptp(np.column_stack((centered, yaw)), axis=0)
    limits = asdict(JITTER)
    unique = len(np.unique(poses.round(6), axis=0))
    passed = unique == len(entries) and bool(np.all(spans >= list(limits.values())))
    return dict(passed=passed, unique_poses=unique, minimum_spans=limits,
                spans=dict(zip(limits, spans.tolist(), strict=True)))


def validate_ready_entries(manifest: dict) -> None:
    """Reject stale samplers, unverified endpoints and mixed or duplicate resets."""
    if manifest.get("schema") != COLLECTION_SCHEMA or "ready_qpos_rad" in manifest:
        raise ValueError("Expected per-episode ready poses, not a shared reset")
    distribution = manifest.get("ready_distribution", {})
    fingers = np.asarray(distribution.get("relaxed_fingers_rad"), dtype=float)
    if distribution != ready_distribution(fingers):
        raise ValueError("Different ready-pose sampler or bounds")
    entries = manifest["accepted"]
    seen = set()
    for entry in entries:
        target = ready_target(manifest["seed"], entry["index"])
        pose = np.asarray(entry["scenario"].get("ready_qpos_rad"), dtype=float)
        stages = entry["trials"][-1]["stages"]
        ready = stages.get("ready_pose", {})
        palms = np.asarray(ready.get("start_end_palms_m"), dtype=float)
        if (entry.get("ready_target") != asdict(target) or not ready.get("passed")
                or not stages.get("head_framing", {}).get("passed")
                or pose.shape != (58,) or not np.isfinite(pose).all()
                or not matches_target(palms, target)
                or tuple(pose.round(6)) in seen):
            raise ValueError(f"Invalid or duplicate ready pose for candidate {entry['index']}")
        seen.add(tuple(pose.round(6)))
    if manifest["complete"]:
        if len(entries) != 100 or not ready_coverage(entries)["passed"]:
            raise ValueError("Insufficient accepted ready-pose coverage")
