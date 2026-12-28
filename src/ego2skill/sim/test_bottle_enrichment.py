"""Regression checks for causal pinch decisions and accepted-only quotas."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.interpolate import PchipInterpolator

from .bottle_enrichment import admits, enriched_batch, enrichment_report, initial_opening, sample_plan
from .bottle_feedback import DECISION_MS, check_pinch, drive_pinch
from .bottle_rollouts import _accept_enriched
from .bottle_s2 import BottleS2Scenario


def _entry(index: int, *, recovered: bool = False) -> dict:
    return dict(index=index, scenario=asdict(BottleS2Scenario(water_fill_fraction=0.5)),
                trials=[dict(plan=dict(strokes=4 + index % 3, stroke_s=2 + index / 100),
                             feedback=dict(regrasp=recovered),
                             pinch_audit=dict(passed=True, regrasp=recovered))])


class EnrichmentTest(unittest.TestCase):
    """Differentiate action diversity from appearance and proposal counts."""

    def test_joint_bin_and_near_empty_boundary(self) -> None:
        entries = [_entry(i) for i in range(4)]
        entries[0]["scenario"].update(xy_m=[0.03, 0.0], water_fill_fraction=0.1)
        entries[1]["scenario"].update(table_height_m=0.07)
        entries[2]["scenario"].update(xy_m=[0.0225, 0.0], table_height_m=0.06)
        entries[3]["scenario"].update(water_fill_fraction=0.099)
        report = enrichment_report(entries)
        self.assertEqual(report["counts"]["far_high"], 1)
        self.assertEqual(report["counts"]["near_empty"], 1)
        self.assertEqual(report["counts"]["direct"], 3)
        self.assertFalse(report["passed"])
        entries[1]["trials"][0]["pinch_audit"]["passed"] = False
        with self.assertRaisesRegex(ValueError, "Unverified"):
            enrichment_report(entries)

    def test_reserve_last_slot_for_missing_recovery(self) -> None:
        entries = [_entry(i, recovered=1 <= i <= 24) for i in range(99)]
        for i, row in enumerate(entries):
            row["scenario"].update(xy_m=[-0.034 + (i % 4) * 0.0225, 0.0],
                                   table_height_m=0.01 + ((i // 4) % 4) * 0.02, water_fill_fraction=0)
        self.assertFalse(admits(entries, _entry(99)))
        recovered = _entry(99, recovered=True)
        self.assertTrue(admits(entries, recovered))
        self.assertTrue(enrichment_report(entries + [recovered])["passed"])
        with (patch("ego2skill.sim.bottle_rollouts._coverage") as coverage,
              patch("ego2skill.sim.bottle_rollouts.ready_coverage") as ready):
            ready.return_value = {"passed": True}
            coverage.return_value = {"all_fill_bands": False, "missing_variation": []}
            self.assertFalse(_accept_enriched(entries, recovered))
            coverage.return_value["all_fill_bands"] = True
            self.assertTrue(_accept_enriched(entries, recovered))
            ready.return_value = {"passed": False}
            self.assertFalse(_accept_enriched(entries, recovered))
        # Only a recovery in the missing cell may consume the last slot.
        for i in (0, 16, 32, 48, 64, 80):
            entries[i]["scenario"].update(table_height_m=0.03)
        self.assertFalse(admits(entries, recovered))
        recovered["scenario"].update(xy_m=[-0.03, 0.0], table_height_m=0.01)
        self.assertTrue(admits(entries, recovered))
        recovered["trials"][0]["plan"] = entries[0]["trials"][0]["plan"]
        self.assertFalse(enrichment_report(entries + [recovered])["passed"])

    def test_batch_and_plan_reconstruction(self) -> None:
        entries = [_entry(0)]
        samples = enriched_batch(73, 0, entries)
        self.assertEqual(samples, enriched_batch(73, 0, entries))
        self.assertTrue(any(s.xy_m[0] >= 0.0225 and s.table_height_m >= 0.06 for s in samples))
        self.assertTrue(any(s.water_fill_fraction < 0.1 for s in samples))
        plans = [sample_plan(73, i, s) for i, s in enumerate(samples, 1)]
        self.assertEqual({plan.strokes for plan in plans}, {4, 5, 6})
        self.assertEqual(len(set(plans)), len(plans))
        self.assertEqual(plans[4], sample_plan(73, 5, samples[4]))
        apertures = [initial_opening(73, i) for i in range(1, 100)]
        self.assertEqual(len(set(apertures)), 99)
        self.assertEqual(apertures[4], initial_opening(73, 5))


class PinchTest(unittest.TestCase):
    """Check both branches with identical probe targets and different measured loads."""

    def test_contact_decides_after_fixed_prefix(self) -> None:
        times = np.array([0, 4.1, 4.45, 4.6, 6.0])
        poses = np.tile(np.array([0, 1, 0, 0.1, 0.3])[:, None], (1, 58))
        outputs = []
        for load in (0.0, 0.6):
            with (patch("ego2skill.sim.bottle_feedback.PinchObserver") as observer,
                  patch("ego2skill.sim.bottle_feedback.drive_contacts") as servo):
                observer.return_value.loads = np.full((40, 2), load)
                servo.side_effect = [(np.zeros((4490, 58)), np.zeros((4491, 72))),
                                     (np.ones((100, 58)), np.ones((101, 72)))]
                state = object()
                result = drive_pinch(None, state, times, poses, 0.25)
                self.assertIs(servo.call_args_list[1].args[1], state)
                self.assertEqual(servo.call_args_list[1].kwargs["start_ms"], DECISION_MS)
                self.assertEqual(len(result.states), len(result.controls) + 1)
                outputs.append(result)
        self.assertTrue(outputs[0].feedback["regrasp"])
        self.assertFalse(outputs[1].feedback["regrasp"])
        curves = [PchipInterpolator(r.times, r.poses) for r in outputs]
        prefix = np.arange(DECISION_MS) / 1000
        np.testing.assert_array_equal(curves[0](prefix), curves[1](prefix))
        self.assertGreater(np.linalg.norm(curves[0](4.75) - curves[1](4.75)), 1)

    def test_replay_requires_release_recovery_and_subsequent_twist(self) -> None:
        time = np.arange(7000)
        loads = np.zeros((len(time), 4))
        loads[5100:, :] = 1
        yaw = np.clip((time - 5200) / 1000, 0, 1)
        evidence = dict(contact_names=["right_thumb_cap", "right_index_cap", "left_bottle", "right_cap"],
                        contact_normal_force_n=loads, relative_cap_yaw_rad=yaw,
                        clearance_m=time - 6400, cap_position_m=np.zeros((len(time), 3)),
                        bottle_position_m=np.zeros((len(time), 3)))
        event = dict(source="simulated_cap_normal_force_n", contact_ms=0, mean_load_n=[0, 0],
                     decision_ms=4490, regrasp=True, opening=0.25, turn_ms=5180)
        scratch = Path("tmp")
        scratch.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=scratch) as folder:
            path = Path(folder) / "audit.npz"
            np.savez(path, **evidence)
            self.assertTrue(check_pinch(path, event)["passed"])
            with self.assertRaisesRegex(ValueError, "disagrees"):
                check_pinch(path, dict(event, regrasp=False))
            for interval, finger in ((slice(4720, 4770), 3), (slice(5140, 5180), 0), (slice(5160, 5162), 0)):
                changed = loads.copy()
                changed[interval, finger] = 1 - changed[interval, finger]
                np.savez(path, **dict(evidence, contact_normal_force_n=changed))
                self.assertFalse(check_pinch(path, event)["passed"])
            np.savez(path, **dict(evidence, relative_cap_yaw_rad=np.ones(len(time))))
            self.assertFalse(check_pinch(path, event)["passed"])
