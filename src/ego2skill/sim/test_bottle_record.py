"""Protect 30 Hz sampling, version isolation and relaxed endpoint evidence."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from ego2skill.touchwam.action_contract import decode72
from ego2skill.touchwam.s2_actions import JOINT_NAMES
from .bottle_pipeline import relaxed_fingers
from .bottle_record import SCHEMA, _record, _trial_metadata, actions72, verify
from .bottle_s2 import BottleS2Scenario
from .bottle_sampling import sample_steps
from .bottle_views import hands_framed


class BottleRecordTest(unittest.TestCase):
    """Verify that control, camera and source clocks cannot be silently mixed."""

    def test_enriched_trial_metadata(self) -> None:
        trial = dict(plan={"strokes": 6}, feedback={"regrasp": True, "mean_load_n": [0.1, 0.2]},
                     pinch_audit={"passed": True, "placement_xy_m": [-0.06, -0.22]})
        entry = dict(index=1, trials=[{"plan": {"strokes": 5}}, trial])
        metadata = _trial_metadata(entry)
        self.assertEqual({key: json.loads(value) for key, value in metadata.items()}, trial)
        self.assertEqual(_trial_metadata(dict(entry, index=0)), {})
        self.assertEqual(_trial_metadata(dict(index=1, trials=entry["trials"][:1])), {})
        scratch = Path("tmp")
        scratch.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=scratch) as folder:
            path = Path(folder) / "cached.hdf5"
            for key in metadata:
                with self.subTest(key=key):
                    with h5py.File(path, "w") as archive:
                        archive.attrs.update(metadata)
                        archive.attrs[key] = "{}"
                    with self.assertRaisesRegex(ValueError, key):
                        verify(path, entry)
        trial["feedback"]["mean_load_n"][0] = np.nan
        with self.assertRaises(ValueError):
            _trial_metadata(entry)

    def test_nearest_millisecond_schedule(self) -> None:
        for duration in (22714, 22314, 22000, 22252):
            steps = sample_steps(duration)
            self.assertEqual(len(steps), 1 + duration * 30 // 1000)
            self.assertEqual(set(np.diff(steps)), {33, 34})
            self.assertLessEqual(steps[-1], duration)
            self.assertLessEqual(np.max(np.abs(steps * 30 - 1000 * np.arange(len(steps)))), 10)
        np.testing.assert_array_equal(sample_steps(100), [0, 33, 67, 100])
        with self.assertRaises(ValueError):
            sample_steps(25)

    def test_window_is_not_stepwise(self) -> None:
        with h5py.File("in-memory", "w", driver="core", backing_store=False) as archive:
            archive.attrs.update(schema=SCHEMA, complete=True, frequency_hz=30)
            archive["robot/joint_names"] = np.asarray(JOINT_NAMES, dtype="S")
            states = np.arange(10 * 58, dtype=float).reshape(10, 58) / 500
            archive["robot/qpos"] = states[:-1]
            archive["robot/next_qpos"] = states[1:]
            archive["action/commanded"] = states[1:] + 0.02
            values = actions72(archive, 2, 5)
            np.testing.assert_allclose(values[:, :14], states[3:8, :14] - states[2, :14])
            np.testing.assert_allclose(decode72(states[2], values), states[3:8] + 0.02)
            archive.attrs["frequency_hz"] = 20
            with self.assertRaisesRegex(ValueError, "30 Hz"):
                actions72(archive, 2, 5)

    def test_shared_ready_pose_requires_visible_hands(self) -> None:
        scratch = Path("tmp")
        scratch.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=scratch) as folder:
            path = Path(folder) / "source.npz"
            valid = np.ones((60, 2), dtype=bool)
            visible = np.ones((60, 2, 21), dtype=bool)
            visible[-5:, 1, 10:] = False
            fingers = np.ones((60, 2, 22))
            fingers[-5:] = 2
            np.savez(path, time=np.arange(60) / 30, finger_rad=fingers, valid=valid,
                     detected=valid, low_confidence=~valid, in_frame=visible, usable=visible)
            posture, frames = relaxed_fingers(path, path)
            self.assertTrue(np.all((frames >= 45) & (frames < 55)))
            np.testing.assert_allclose(posture, 1)
            visible[-15:, 1] = False
            np.savez(path, time=np.arange(60) / 30, finger_rad=fingers, valid=valid,
                     detected=valid, low_confidence=~valid, in_frame=visible, usable=visible)
            with self.assertRaisesRegex(ValueError, "endpoint"):
                relaxed_fingers(path, path)

    def test_fingertips_alone_do_not_pass_head_framing(self) -> None:
        pixels = np.full((2, 6, 2), 125.0)
        pixels[1, :, 0] = 275
        pixels[0, 0, 0] = 67
        pixels[1, 0, 0] = 292
        self.assertTrue(hands_framed(pixels))
        self.assertFalse(hands_framed(pixels[::-1]))
        for landmark, axis, value in ((0, 0, 345), (0, 0, 317), (1, 1, 0), (5, 0, np.nan)):
            clipped = pixels.copy()
            clipped[1, landmark, axis] = value
            self.assertFalse(hands_framed(clipped))

    def test_record_rejects_pre_framing_audits_even_with_cached_output(self) -> None:
        stages = {"ready_pose": {"passed": True}}
        entry = {"trials": [{"stages": stages}]}
        scenario = BottleS2Scenario(ready_qpos_rad=(0.1,) * 58)
        job = (Path("candidate_0000"), Path(), Path(), Path(), Path(), entry)
        with (patch("ego2skill.sim.bottle_record.verified_scenario", return_value=(scenario, entry)),
              patch.object(Path, "exists", return_value=True),
              patch("ego2skill.sim.bottle_record.verify") as verify):
            with self.assertRaisesRegex(ValueError, "framing audit"):
                _record(job)
            stages["head_framing"] = {"passed": False}
            with self.assertRaisesRegex(ValueError, "framing audit"):
                _record(job)
            verify.assert_not_called()
            stages["head_framing"]["passed"] = True
            _record(job)
            verify.assert_called_once()
