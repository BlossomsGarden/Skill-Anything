"""Exercise the seeded S2 chest pose and per-episode return contract."""

from dataclasses import asdict
import unittest

import numpy as np

from .bottle_ready import (
    COLLECTION_SCHEMA,
    JITTER,
    ReadyTarget,
    check_endpoints,
    ready_coverage,
    ready_distribution,
    ready_target,
    validate_ready_entries,
)


def _sample(index: int) -> dict:
    target = ready_target(41, index)
    joints = np.full(58, index / 1000)
    evidence = check_endpoints(np.tile(joints, (220, 1)), joints,
                               np.stack([target.palms(), target.palms()]))
    return dict(index=index, ready_target=asdict(target), scenario=dict(ready_qpos_rad=joints.tolist()),
                trials=[dict(stages=dict(ready_pose=evidence, head_framing=dict(passed=True)))])


class BottleReadyTest(unittest.TestCase):
    """Verify geometry, replay evidence, resumption and accepted coverage."""

    def test_mirrored_targets_are_independent_of_call_order(self) -> None:
        targets = [ready_target(41, index) for index in range(100)]
        self.assertEqual(targets[0], ready_target(11, 0))
        self.assertEqual(len(set(targets)), 100)
        self.assertNotEqual(targets[1], ready_target(42, 1))
        self.assertEqual(targets[::-1], [ready_target(41, index) for index in reversed(range(100))])
        for target in targets:
            palms = target.palms()
            np.testing.assert_allclose(palms[0], palms[1] * [1, -1, 1])
            for field, span in asdict(JITTER).items():
                self.assertLessEqual(abs(getattr(target, field) - getattr(ReadyTarget(), field)), span)
        with self.assertRaises(ValueError):
            ready_target(41, -1)

    def test_wrong_start_transient_late_error_and_asymmetry_fail(self) -> None:
        joints = np.full((300, 58), 0.2)
        start = joints[0].copy()
        palms = np.stack([ReadyTarget().palms()] * 2)
        joints[30] += 0.5
        self.assertTrue(check_endpoints(joints, start, palms)["passed"])
        shifted = palms + [0.02, 0, 0]
        self.assertFalse(check_endpoints(joints, start, shifted, ReadyTarget())["passed"])
        self.assertFalse(check_endpoints(joints, start + 0.1, palms)["passed"])
        joints[-150, 57] += 0.03
        self.assertFalse(check_endpoints(joints, start, palms)["passed"])
        joints[-150] = start
        palms[1, 1, 0] += 0.03
        self.assertFalse(check_endpoints(joints, start, palms)["passed"])
        palms[:] = ReadyTarget().palms() + [0, 0, 0.15]
        self.assertFalse(check_endpoints(joints, start, palms)["passed"])

    def test_accepted_not_proposed_pose_diversity(self) -> None:
        entries = [_sample(index) for index in range(100)]
        manifest = dict(schema=COLLECTION_SCHEMA, seed=41, accepted=entries, complete=True,
                        ready_distribution=ready_distribution(np.zeros((2, 22))))
        validate_ready_entries(manifest)
        self.assertTrue(ready_coverage(entries)["passed"])
        for entry in entries:
            entry["trials"][0]["stages"]["ready_pose"]["start_end_palms_m"] = [
                ReadyTarget().palms().tolist()] * 2
        self.assertFalse(ready_coverage(entries)["passed"])
        with self.assertRaisesRegex(ValueError, "Invalid or duplicate"):
            validate_ready_entries(manifest)

    def test_reject_shared_stale_or_duplicate_resets(self) -> None:
        manifest = dict(schema=COLLECTION_SCHEMA, seed=41, accepted=[_sample(0), _sample(1)],
                        complete=False, ready_distribution=ready_distribution(np.zeros((2, 22))))
        validate_ready_entries(manifest)
        with self.assertRaisesRegex(ValueError, "shared reset"):
            validate_ready_entries(dict(manifest, schema="bottle_s2_episodes_v1"))
        with self.assertRaisesRegex(ValueError, "shared reset"):
            validate_ready_entries(dict(manifest, ready_qpos_rad=[0.1] * 58))
        with self.assertRaisesRegex(ValueError, "Invalid or duplicate"):
            validate_ready_entries(dict(manifest, seed=42))
        manifest["accepted"][1]["scenario"] = manifest["accepted"][0]["scenario"]
        with self.assertRaisesRegex(ValueError, "Invalid or duplicate"):
            validate_ready_entries(manifest)
