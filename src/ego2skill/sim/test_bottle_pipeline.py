"""Cross-stage alignment, missing evidence and collection gate regression tests."""

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ego2skill.tools.io import file_hash, read, write

from .bottle_pipeline import EPOCH17_SHA256, REGIONS, SIDES, contact_prior
from .bottle_contact_ik import GraspPlan
from .bottle_ready import ready_target
from .bottle_rollouts import Collection, _checkpoint, _coverage, _publish, collect
from .bottle_s2 import BottleS2Scenario, InitialRobotContact
from .bottle_s2_diversity import sample_candidates


class SourceAlignmentTest(unittest.TestCase):
    """Test the hand IK and visual contact join without a GPU or MANO assets."""

    def setUp(self) -> None:
        scratch = Path("tmp")
        scratch.mkdir(exist_ok=True)
        temp = TemporaryDirectory(dir=scratch, prefix="bottle-alignment-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.video = self.root / "video"
        self.video.write_bytes(b"test")
        self.tracks = self.root / "tracks.npz"
        self.replay = self.root / "replay.npz"
        self.phases = self.root / "phases.json"
        self.digest = file_hash(self.video)
        write(self.phases, dict(source_sha256=self.digest, phases=[
            dict(name="cap_grasp_and_unscrewing", seconds=[0, 1], regrasp_frame_intervals=[[6, 7]])
        ]))
        self.frame = np.arange(12)
        self.valid = np.ones((12, 2), dtype=bool)
        self.valid[0, 1] = False
        confidence = np.where(self.valid, 0.9, np.nan)
        visible = np.ones((12, 2, 21), dtype=bool)
        visible[1, 1, 10:] = False
        np.savez(self.tracks, sides=SIDES, video_sha256=self.digest, frame_id=self.frame,
                 time=self.frame / 30, valid=self.valid, detected=self.valid,
                 low_confidence=~self.valid, confidence=confidence, usable=visible, in_frame=visible)
        posture = np.ones((12, 2, 22))
        posture[0, 1] = np.nan
        posture[1, 1] = 3
        posture[6:8] = 4
        posture[10, 1] = 2
        np.savez(self.replay, finger_rad=posture, valid=self.valid)
        np.savez(self.root / "predictions.npz", frame_index=self.frame)
        self.probability = np.full((12, 2, 6), 0.5)
        self.probability[10, 1, :2] = 1.0

    def _predict(self) -> np.ndarray:
        regions = self.root / "regions.npz"
        np.savez(regions, hand_order=SIDES, region_names=REGIONS, frame_index=self.frame,
                 time_s=self.frame / 30, fps=30, human_max_probability=self.probability,
                 human_region_valid=np.isfinite(self.probability))
        write(self.root / "source.json", dict(video_sha256=self.digest,
              tracking_sha256=file_hash(self.tracks), checkpoint_sha256=EPOCH17_SHA256,
              regions_sha256=file_hash(regions),
              predictions_sha256=file_hash(self.root / "predictions.npz")))
        return contact_prior(self.video, self.phases, self.tracks, self.root, self.replay, self.root)

    def test_missing_partial_and_regrasp_frames_are_excluded(self) -> None:
        prior = self._predict()
        np.testing.assert_allclose(prior[0], 1)
        np.testing.assert_allclose(prior[1], 1 + 2 / 9)
        with np.load(self.root / "grasp_prior.npz") as result:
            np.testing.assert_array_equal(result["weight"][[0, 1, 6, 7], 1], 0)

    def test_missing_touch_is_not_zero_force(self) -> None:
        self.probability[:, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            self._predict()

    def test_missing_thumb_cannot_vote_for_a_pinch(self) -> None:
        self.probability[10, 1, 0] = np.nan
        prior = self._predict()
        np.testing.assert_allclose(prior[1], 1.0)
        with np.load(self.root / "grasp_prior.npz") as result:
            self.assertEqual(result["weight"][10, 1], 0.0)
            self.assertEqual(result["in_frame_count"][1, 1], 10)

    def test_visibility_disagreement_rejected(self) -> None:
        np.savez(self.replay, finger_rad=np.ones((12, 2, 22)), valid=self.valid,
                 in_frame=np.ones((12, 2, 21), dtype=bool))
        with self.assertRaisesRegex(ValueError, "disagree on in_frame"):
            self._predict()

    def test_saved_result_requires_matching_scenario_and_hash(self) -> None:
        config = Collection(self.video, self.video, self.root, np.ones((2, 22)), resume=True)
        scenario = BottleS2Scenario()
        plan = GraspPlan()
        folder = self.root / "candidate_0000"
        folder.mkdir()
        saved = dict(index=0, scenario=asdict(scenario), directory=folder.name,
                     ready_target=asdict(ready_target(config.seed, 0)),
                     robot_demo_validated=True, trajectory_sha256="invalid",
                     trials=[dict(plan=asdict(plan))])
        write(folder / "result.json", saved)
        with self.assertRaisesRegex(ValueError, "seeded scene"):
            _checkpoint((config, 0, replace(scenario, yaw_rad=0.2), plan))
        (folder / "trajectory.npz").write_bytes(b"incomplete")
        with self.assertRaisesRegex(ValueError, "changed trajectory"):
            _checkpoint((config, 0, scenario, plan))

    def test_fill_alone_does_not_pass_diversity(self) -> None:
        entries = [dict(scenario=asdict(item), mass_kg=1, radius_m=0.04, cap_height_m=0.33)
                   for item in sample_candidates(41)]
        self.assertEqual(_coverage(entries)["missing_variation"], [])
        for entry in entries:
            entry["scenario"]["body_height_scale"] = 1
        coverage = _coverage(entries)
        self.assertTrue(coverage["all_fill_bands"])
        self.assertIn("body_height_scale", coverage["missing_variation"])

    def test_reset_contact_rejected_and_rechecked_on_resume(self) -> None:
        (self.root / "records").mkdir()
        config = Collection(self.video, self.video, self.root, np.ones((2, 22)), resume=True)
        job = (config, 1, BottleS2Scenario(), GraspPlan())
        with patch("ego2skill.sim.bottle_rollouts.build_bottle_s2") as build:
            build.side_effect = InitialRobotContact("Initial robot self-contact")
            rejected = _checkpoint(job)
            self.assertFalse(rejected["robot_demo_validated"])
            self.assertEqual(rejected["trials"], [])
            self.assertEqual(_checkpoint(job)["reset_failure"], rejected["reset_failure"])
            build.side_effect = None
            with self.assertRaisesRegex(ValueError, "Cannot reproduce reset"):
                _checkpoint(job)
            build.side_effect = ValueError("broken asset")
            with self.assertRaisesRegex(ValueError, "broken asset"):
                _checkpoint((config, 2, job[2], job[3]))

    def test_resume_never_truncates_a_live_readers_prefix(self) -> None:
        report = self.root / "manifest.json"
        previous = [{"index": 0}, {"index": 4}]
        write(report, {"accepted": previous})
        _publish(report, {"accepted": previous[:1]}, previous)
        self.assertEqual(read(report)["accepted"], previous)
        with self.assertRaisesRegex(ValueError, "changed accepted prefix"):
            _publish(report, {"accepted": [previous[0], {"index": 2}]}, previous)
        with self.assertRaisesRegex(ValueError, "truncate"):
            _publish(report, {"accepted": previous[:1], "coverage": {}}, previous)
        extended = previous + [{"index": 8}]
        _publish(report, {"accepted": extended}, previous)
        self.assertEqual(read(report)["accepted"], extended)

    def test_wrong_clock_is_rejected(self) -> None:
        self.frame = self.frame[::-1]
        with self.assertRaisesRegex(ValueError, "clock"):
            self._predict()

    def test_failed_anchor_cannot_sample(self) -> None:
        job = Collection(self.video, self.video, self.root / "output", np.ones((2, 22)))
        with (patch("ego2skill.sim.bottle_rollouts.ready_pose", return_value=(0.1,) * 58),
              patch("ego2skill.sim.bottle_rollouts._rollout",
                    return_value={"robot_demo_validated": False}) as rollout,
              patch("ego2skill.sim.bottle_rollouts.sample_candidates") as sampler):
            result = collect(job, model=None, relaxed=np.zeros((2, 22)))
        self.assertFalse(result["complete"])
        self.assertEqual(result["accepted"], [])
        rollout.assert_called_once()
        sampler.assert_not_called()


if __name__ == "__main__":
    unittest.main()
