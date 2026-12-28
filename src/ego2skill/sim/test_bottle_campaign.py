"""Contract tests for seeded bottle asset campaign selection and audit output."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from ego2skill.sim import bottle_campaign
from ego2skill.sim.bottle_randomization import EpisodeSample, VARIANTS, reset_episode


def passing_case(model: object, task: object, name: str, output: Path,
                 sample: EpisodeSample) -> dict:
    """Stand in for an accepted direct-load probe and its selected evidence."""
    renders = []
    if name == "release" and output != Path("."):
        renders = ["before.png", "after.png"]
        for filename in renders:
            (output / filename).write_bytes(b"synthetic image")
    return {
        "retention_passed": True,
        "contact_passed": True,
        "twist_passed": True,
        "stability_passed": True,
        "passed_asset_check": True,
        "renders": renders,
        "render_errors": {},
        "trace": [],
    }


class BottleCampaignTest(unittest.TestCase):
    """Check campaign accounting without running expensive direct-load steps."""

    def setUp(self) -> None:
        root = Path.cwd() / "tmp"
        root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="test_bottle_campaign-", dir=root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_seeded_exact_distinct_selection_and_five_labeled_renders(self) -> None:
        with patch.object(bottle_campaign, "TARGET_ACCEPTED", 10), patch.object(
            bottle_campaign.bottle_probe, "_case", side_effect=passing_case
        ):
            first = bottle_campaign.run_campaign(self.root / "first", seed=23, max_attempts=30)
            second = bottle_campaign.run_campaign(self.root / "second", seed=23, max_attempts=30)

        self.assertTrue(first["complete"])
        self.assertEqual(first["accepted_count"], 10)
        self.assertEqual(first["distinct_physical_count"], 10)
        self.assertEqual(first["accepted_by_variant"], {variant: 2 for variant in VARIANTS})
        self.assertEqual(len({item["physical_key"] for item in first["accepted"]}), 10)
        self.assertEqual(first["attempts"], len((self.root / "first" / "attempts.jsonl").read_text().splitlines()))
        self.assertEqual(
            [(item["factors"], item["physical_key"], item["accepted"])
             for item in first["accepted"]],
            [(item["factors"], item["physical_key"], item["accepted"])
             for item in second["accepted"]],
        )
        selected = first["selected_visualizations"]
        self.assertTrue(first["visualizations_complete"])
        self.assertEqual(len(selected), 5)
        self.assertEqual(
            [item["probe_id"] for item in selected],
            [item["probe_id"] for item in second["selected_visualizations"]],
        )
        self.assertEqual(len({item["probe_id"] for item in selected}), 5)
        self.assertTrue(
            {item["probe_id"] for item in selected}
            <= {item["probe_id"] for item in first["accepted"]}
        )
        for item in selected:
            with self.subTest(probe_id=item["probe_id"]):
                self.assertEqual(item["kind"], "asset_probe")
                self.assertFalse(item["robot_demo_validated"])
                self.assertFalse(item["training_ready"])
                self.assertEqual(
                    {Path(path).name for path in item["renders"]},
                    {"before.png", "after.png"},
                )
                for path in item["renders"]:
                    self.assertTrue(Path(path).is_file())
                    self.assertEqual(
                        Path(path).parent.name, f"sample-{item['probe_id']:03d}"
                    )
        for probe_id in range(1, 11):
            physics = self.root / "first" / "accepted" / f"probe-{probe_id:03d}" / "physics.json"
            self.assertTrue(json.loads(physics.read_text())["physics_passed"])
        self.assertEqual(
            json.loads((self.root / "first" / "manifest.json").read_text()),
            json.loads(json.dumps(first)),
        )

    def test_support_friction_varies_independently_from_cap_friction(self) -> None:
        def fixed_cap_friction(rng: np.random.Generator, variants: tuple[str, ...],
                               *, body_geometry: bool = False) -> EpisodeSample:
            return EpisodeSample(variant=variants[0], xy_m=(0.0, 0.0),
                                 yaw_rad=0.0, cap_friction_scale=0.8)

        with patch.object(bottle_campaign, "TARGET_ACCEPTED", 5), patch.object(
            bottle_campaign, "sample_episode", side_effect=fixed_cap_friction
        ), patch.object(bottle_campaign.bottle_probe, "_case", side_effect=passing_case):
            result = bottle_campaign.run_campaign(self.root / "friction", seed=5, max_attempts=5)

        self.assertTrue(result["complete"])
        scales = []
        for item in result["accepted"]:
            factors = item["factors"]
            scales.append(factors["table_friction_scale"])
            self.assertEqual(factors["cap_friction_scale"], 0.8)
            np.testing.assert_allclose(
                factors["table_friction_applied"],
                np.asarray(factors["table_friction_baseline"])
                * factors["table_friction_scale"],
            )
            self.assertEqual(item["table_friction_scale"], factors["table_friction_scale"])
        self.assertGreater(len(set(scales)), 1)
        self.assertTrue(all(0.8 <= scale <= 1.2 for scale in scales))

    def test_geometry_factors_and_reach_rejection_are_recorded(self) -> None:
        with patch.object(bottle_campaign, "TARGET_ACCEPTED", 5), patch.object(
            bottle_campaign.bottle_probe, "_case", side_effect=passing_case
        ):
            result = bottle_campaign.run_campaign(
                self.root / "shape", seed=13, max_attempts=30
            )
        self.assertTrue(result["complete"])
        self.assertIn("body_height", result["coverage"])
        self.assertIn("body_radius", result["coverage"])
        for item in result["accepted"]:
            factors = item["factors"]
            self.assertTrue(factors["grasp_reach"]["geometrically_reachable"])
            self.assertGreater(factors["body_height_m"], 0)
            self.assertGreater(factors["dry_mass_kg"], 0)
            self.assertGreaterEqual(factors["water_fill_mass_kg"], 0)
        sample = EpisodeSample(variant="slim", xy_m=(0.045, 0.035), yaw_rad=0.0)
        model, _ = bottle_campaign._prepared_model(sample, 1.0)[:2]
        with patch.object(bottle_campaign, "GRASP_XY_REACH_M", 0.05):
            reach = bottle_campaign._grasp_reach(model, sample)
        self.assertFalse(reach["geometrically_reachable"])
        self.assertIn("lateral_grasp_reach", reach["reasons"])

    def test_bounded_shortfall_records_gate_reasons(self) -> None:
        def failed_reverse(model: object, task: object, name: str, output: Path,
                           sample: EpisodeSample) -> dict:
            case = passing_case(model, task, name, output, sample)
            if name == "reverse":
                case["contact_passed"] = False
                case["passed_asset_check"] = False
            return case

        with patch.object(bottle_campaign, "TARGET_ACCEPTED", 5), patch.object(
            bottle_campaign.bottle_probe, "_case", side_effect=failed_reverse
        ):
            result = bottle_campaign.run_campaign(self.root / "shortfall", seed=7,
                                                   max_attempts=3)

        self.assertEqual(result["attempts"], 3)
        self.assertEqual(result["accepted_count"], 0)
        self.assertFalse(result["complete"])
        self.assertFalse(result["visualizations_complete"])
        self.assertEqual(result["rejection_counts"], {"reverse.contact_passed": 3})
        attempts = [json.loads(line) for line in
                    (self.root / "shortfall" / "attempts.jsonl").read_text().splitlines()]
        self.assertEqual([item["attempt_id"] for item in attempts], [1, 2, 3])
        self.assertTrue(all(not item["accepted"] and
                            item["rejection_reasons"] == ["reverse.contact_passed"]
                            for item in attempts))
        self.assertEqual(
            json.loads((self.root / "shortfall" / "manifest.json").read_text()),
            json.loads(json.dumps(result)),
        )

    def test_duplicate_physics_does_not_count_as_a_second_probe(self) -> None:
        with patch.object(bottle_campaign, "TARGET_ACCEPTED", 5), patch.object(
            bottle_campaign, "_physical_key", return_value="same-physical-conditions"
        ), patch.object(bottle_campaign.bottle_probe, "_case", side_effect=passing_case):
            result = bottle_campaign.run_campaign(self.root / "duplicates", seed=11,
                                                  max_attempts=3)

        self.assertEqual(result["accepted_count"], 1)
        self.assertEqual(result["distinct_physical_count"], 1)
        self.assertEqual(result["rejection_counts"], {"duplicate_physical_factors": 2})

    def test_support_friction_survives_episode_reset(self) -> None:
        sample = EpisodeSample(variant="slim", xy_m=(0.0, 0.0), yaw_rad=0.0)
        model, _, baseline = bottle_campaign._prepared_model(sample, 1.2)
        table_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
        reset_episode(model, mujoco.MjData(model), sample)
        np.testing.assert_allclose(model.geom_friction[table_id], baseline * 1.2)

    def test_selected_replay_failure_persists_manifest(self) -> None:
        def failing_replay(model: object, task: object, name: str, output: Path,
                           sample: EpisodeSample) -> dict:
            if output != Path("."):
                raise RuntimeError("replay warning")
            return passing_case(model, task, name, output, sample)

        with patch.object(bottle_campaign, "TARGET_ACCEPTED", 5), patch.object(
            bottle_campaign.bottle_probe, "_case", side_effect=failing_replay
        ):
            result = bottle_campaign.run_campaign(self.root / "replay", seed=19,
                                                  max_attempts=5)

        self.assertTrue(result["complete"])
        self.assertFalse(result["visualizations_complete"])
        self.assertTrue(all("replay" in item["render_errors"]
                            for item in result["selected_visualizations"]))
        self.assertTrue((self.root / "replay" / "manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
