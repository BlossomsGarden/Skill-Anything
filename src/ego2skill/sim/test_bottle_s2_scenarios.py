"""Contracts for bounded reconstructed S2 initial-scene collection."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ego2skill.sim.bottle_randomization import (
    TABLE_COLOR_LIMITS, TABLE_HEIGHT_LIMITS_M, WATER_FILL_LIMITS, XY_LIMITS_M,
)
from ego2skill.sim.bottle_s2_scenarios import GEOMETRY_FAMILIES, _scenario, _strata, run_campaign
from ego2skill.sim import bottle_s2_scenarios


class ScenarioSamplingTest(unittest.TestCase):
    """Check reproducibility and coverage before running a large simulation."""

    def test_stratification_is_seeded_unique_and_bounded(self) -> None:
        first = _strata(np.random.default_rng(19), 100, -0.045, 0.045)
        second = _strata(np.random.default_rng(19), 100, -0.045, 0.045)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(set(first)), 100)
        self.assertEqual(set(np.floor((first + 0.045) / 0.09 * 100).astype(int)), set(range(100)))

    def test_sampled_scenarios_cover_all_requested_factors(self) -> None:
        rng = np.random.default_rng(5)
        bounds = {
            "x": (-XY_LIMITS_M[0], XY_LIMITS_M[0]),
            "y": (-XY_LIMITS_M[1], XY_LIMITS_M[1]),
            "yaw": (-np.pi, np.pi),
            "fill": WATER_FILL_LIMITS,
            "height": TABLE_HEIGHT_LIMITS_M,
            "friction": (0.8, 1.2),
            **{name: TABLE_COLOR_LIMITS for name in ("r", "g", "b")},
        }
        strata = {name: _strata(rng, 100, *limits) for name, limits in bounds.items()}
        scenarios = [_scenario(rng, strata, index, 0) for index in range(100)]
        self.assertEqual({item.table_texture for item in scenarios}, {"plain", "checker"})
        self.assertEqual(len({item.xy_m for item in scenarios}), 100)
        for item in scenarios:
            self.assertTrue(all(abs(value) <= limit for value, limit in zip(item.xy_m, XY_LIMITS_M)))
            self.assertTrue(-np.pi <= item.yaw_rad <= np.pi)
            self.assertTrue(WATER_FILL_LIMITS[0] <= item.water_fill_fraction <= WATER_FILL_LIMITS[1])
            self.assertTrue(TABLE_HEIGHT_LIMITS_M[0] <= item.table_height_m <= TABLE_HEIGHT_LIMITS_M[1])
            self.assertTrue(0.8 <= item.table_friction_scale <= 1.2)
            self.assertTrue(all(TABLE_COLOR_LIMITS[0] <= value <= TABLE_COLOR_LIMITS[1]
                                for value in item.table_color_rgba[:3]))
            self.assertEqual(item.body_color_rgba[3], 0.72)
            self.assertEqual(item.label_color_rgba[3], 1.0)
            self.assertEqual(item.cap_color_rgba[3], 1.0)

    def test_campaign_rejects_unbounded_requests(self) -> None:
        for count, attempts, renders in ((101, 300, 0), (3, 2, 0), (3, 3, 6)):
            with self.subTest(count=count, attempts=attempts, renders=renders):
                with self.assertRaises(ValueError):
                    run_campaign(Path("absent"), Path("absent"), Path("absent"),
                                 count=count, max_attempts=attempts, render_count=renders)


@unittest.skipUnless(os.environ.get("EGO2SKILL_S2_FIXED_XML")
                     and os.environ.get("EGO2SKILL_BOTTLE_SCENE_XML")
                     and os.environ.get("EGO2SKILL_TEST_TMPDIR"),
                     "Requires fixed robot and exact reconstructed scene on remote host")
class ReconstructedCampaignTest(unittest.TestCase):
    """Verify a real composition and several independent resets."""

    def test_campaign_records_initial_states_without_trajectories(self) -> None:
        robot = Path(os.environ["EGO2SKILL_S2_FIXED_XML"])
        scene = Path(os.environ["EGO2SKILL_BOTTLE_SCENE_XML"])
        temporary_root = Path(os.environ["EGO2SKILL_TEST_TMPDIR"])
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            output = Path(directory) / "campaign"
            report = run_campaign(robot, scene, output, seed=41, count=8, max_attempts=24)
            saved = json.loads((output / "manifest.json").read_text())
            self.assertEqual(saved, report)
            self.assertTrue(report["complete"])
            self.assertEqual(report["candidate_count"], 8)
            self.assertTrue(report["anchor_included"])
            self.assertTrue(all(report["geometry_counts"].values()))
            self.assertEqual(report["render_count"], 0)
            self.assertEqual(len(list(output.iterdir())), 2)
            self.assertEqual(len((output / "attempts.jsonl").read_text().splitlines()),
                             report["attempts"])
            self.assertEqual({item["factors"]["table_texture"]
                              for item in report["candidates"]}, {"plain", "checker"})
            self.assertEqual(len({item["factor_sha256"] for item in report["candidates"]}), 8)
            self.assertEqual(len({item["physical_sha256"] for item in report["candidates"]}), 8)
            self.assertEqual(report["candidates"][0]["factors"]["geometry_family"],
                             "reconstructed")
            self.assertEqual(report["candidates"][0]["factors"]["xy_m"], [0.0, 0.0])
            self.assertEqual({item["factors"]["geometry_family"] for item in
                              report["candidates"]}, set(GEOMETRY_FAMILIES))
            self.assertEqual(len({item["geometry_source"] for item in
                                  report["candidates"]}), len(GEOMETRY_FAMILIES))
            self.assertIn(str(robot.resolve()), report["source_hashes"])
            self.assertIn(str(scene.resolve()), report["source_hashes"])
            for candidate in report["candidates"]:
                self.assertEqual(candidate["kind"], "scenario_candidate")
                self.assertTrue(candidate["reset_validated"])
                self.assertFalse(candidate["robot_demo_validated"])
                self.assertFalse(candidate["training_ready"])
                self.assertEqual(candidate["initial_state"]["robot_contact_count"], 0)
                self.assertFalse(candidate["initial_state"]["cap_success"])
                self.assertFalse(any(candidate["initial_state"]["qvel"]))
                self.assertFalse(any(candidate["initial_state"]["qfrc_applied"]))
                self.assertFalse(any(value for force in candidate["initial_state"]["xfrc_applied"]
                                     for value in force))
                self.assertEqual(len(candidate["initial_state"]["qpos"]), 72)
                self.assertEqual(len(candidate["initial_state"]["ctrl"]), 58)

    def test_rejection_advances_physical_stratum_and_preview_choice_is_seeded(self) -> None:
        robot = Path(os.environ["EGO2SKILL_S2_FIXED_XML"])
        scene = Path(os.environ["EGO2SKILL_BOTTLE_SCENE_XML"])
        temporary_root = Path(os.environ["EGO2SKILL_TEST_TMPDIR"])
        real_reset = bottle_s2_scenarios.reset_bottle_s2
        calls = 0

        def reject_first(model, data, scenario):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ValueError("injected reset rejection")
            return real_reset(model, data, scenario)

        def preview(model, data, path):
            return {"pixel_sha256": str(path), "file": path.name}

        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            with patch.object(bottle_s2_scenarios, "reset_bottle_s2", reject_first), patch.object(
                bottle_s2_scenarios, "_render", preview
            ):
                report = run_campaign(robot, scene, Path(directory) / "campaign",
                                      seed=73, count=5, max_attempts=7, render_count=2)
            attempts = [json.loads(line) for line in
                        (Path(directory) / "campaign" / "attempts.jsonl").read_text().splitlines()]
            expected = np.random.default_rng(np.random.SeedSequence([73, 2_000_000]))
            selected = sorted(expected.choice(5, size=2, replace=False).tolist())
            self.assertEqual(report["render_candidate_ids"], [index + 1 for index in selected])
            self.assertEqual(report["render_count"], 2)
            self.assertTrue(report["render_complete"])
            self.assertEqual(report["attempts"], 6)
            self.assertEqual(report["reset_rejection_count"], 1)
            self.assertIn("injected reset rejection", attempts[0]["rejection_reason"])
            self.assertEqual(attempts[0]["physical_sha256"], attempts[1]["physical_sha256"])
            self.assertEqual(report["candidates"][0]["factors"]["geometry_family"],
                             "reconstructed")
            self.assertEqual([item["candidate_id"] for item in report["candidates"]],
                             [1, 2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
