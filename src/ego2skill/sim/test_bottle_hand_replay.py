"""Unit checks for sparse floating-wrist S2 retargeting and hand-only views."""

import os
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ego2skill.sim import bottle_hand_replay as replay
from ego2skill.touchwam.s2 import _layout


class _TrackCase(unittest.TestCase):
    """Isolate track and replay files in the task scratch directory."""

    def setUp(self) -> None:
        scratch = Path("tmp")
        scratch.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=scratch, prefix="bottle-replay-")
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.tracks = self.output / "hand_tracks.npz"


class TrackTest(_TrackCase):
    """Check source shape, handedness and per-hand invalidity."""

    def test_bad_geometry_and_order(self) -> None:
        points = np.ones((2, 2, 21, 3))
        points[0, 0, 5, 2] = np.nan
        points[1, 1, 8, 2] = -0.1
        valid = np.ones((2, 2), dtype=bool)
        np.savez(self.tracks, joints_camera_m=points, valid=valid)
        _, mask = replay._read_tracks(self.tracks)
        np.testing.assert_array_equal(mask, [[False, True], [True, False]])
        np.savez(self.tracks, joints_camera_m=points, valid=valid, sides=["right", "left"])
        with self.assertRaisesRegex(ValueError, "left, right"):
            replay._read_tracks(self.tracks)
        np.savez(self.tracks, joints_camera_m=points, valid=valid[:, 0])
        with self.assertRaisesRegex(ValueError, "valid"):
            replay._read_tracks(self.tracks)


def _landmarks(model: mujoco.MjModel, side: str, pose: np.ndarray) -> np.ndarray:
    """Generate OpenPose landmarks independently from S2 body origins."""
    data = mujoco.MjData(model)
    names = _layout(model)["groups"]["hand_L" if side == "left" else "hand_R"]
    for name, angle in zip(names, pose):
        data.joint(name).qpos[0] = angle
    mujoco.mj_kinematics(model, data)
    palm = data.body(f"{side}_hand_C_MC")
    points = [palm.xpos]
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        links = ("MC", "PP", "DP") if finger == "thumb" else ("PP", "MP", "DP")
        for link in links:
            points.append(data.body(f"{side}_{finger}_{link}").xpos)
        distal = data.body(f"{side}_{finger}_DP")
        points.append(distal.xpos + 0.022 * distal.xmat.reshape(3, 3)[:, 0])
    return (np.asarray(points) - palm.xpos) @ palm.xmat.reshape(3, 3)


@unittest.skipUnless(os.getenv("EGO2SKILL_S2_FIXED_XML"), "Requires fixed S2 white robot XML")
class ReplayTest(_TrackCase):
    """Exercise synthetic tracks with real S2 finger axes, limits and visual groups."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model = mujoco.MjModel.from_xml_path(os.environ["EGO2SKILL_S2_FIXED_XML"])

    def setUp(self) -> None:
        super().setUp()
        self.pose = np.array([
            0.81, -0.16, 0.43, 0.12, 0.53,
            0.65, -0.18, 0.81, 0.41,
            0.35, 0.07, 0.52, 0.28,
            0.44, -0.11, 0.38, 0.22,
            0.0, 0.71, 0.14, 0.73, 0.37,
        ])
        self.rotation = Rotation.from_rotvec([0.4, -0.1, 1.2])
        self.points = np.empty((4, 2, 21, 3))
        for side, name in enumerate(("left", "right")):
            local = _landmarks(self.model, name, self.pose)
            self.points[0, side] = local + [0, 0, 0.6]
            self.points[1, side] = self.rotation.apply(local * 0.8) + [0.1, 0.2, 0.8]
            self.points[2, side] = self.points[0, side]
            self.points[3, side] = _landmarks(self.model, name, self.pose * 0.5) + [0, 0, 0.7]
        self.valid = np.array([[True, True], [True, False], [False, False], [True, True]])
        np.savez(self.tracks, joints_camera_m=self.points, valid=self.valid, sides=["left", "right"])

    def test_round_trip_and_gaps(self) -> None:
        initial = self.model.qpos0.copy()
        visible = np.broadcast_to(self.valid[..., None], (4, 2, 21)).copy()
        visible[0, 0, 9:] = False
        usable = visible.copy()
        usable[0, 0, 6:] = False
        np.savez(self.tracks, joints_camera_m=self.points, valid=self.valid,
                 sides=["left", "right"], in_frame=visible, usable=usable)
        replay.retarget_hands(self.model, self.tracks, self.output)
        with np.load(self.output / "hand_replay.npz", allow_pickle=False) as archive:
            fingers = archive["finger_rad"]
            wrists = archive["wrist_camera"]
            np.testing.assert_array_equal(archive["valid"], self.valid)
            np.testing.assert_array_equal(archive["in_frame"], visible)
            np.testing.assert_array_equal(archive["usable"], usable)
        self.assertEqual(fingers.shape, (4, 2, 22))
        self.assertTrue(np.isnan(fingers[~self.valid]).all())
        self.assertTrue(np.isnan(wrists[~self.valid]).all())
        for side in range(2):
            np.testing.assert_allclose(fingers[0, side], self.pose, atol=2e-3)
            np.testing.assert_allclose(fingers[3, side], self.pose * 0.5, atol=2e-3)
        np.testing.assert_allclose(fingers[1, 0], self.pose, atol=2e-3)
        np.testing.assert_allclose(wrists[1, 0, :3], [0.1, 0.2, 0.8])
        rotation = Rotation.from_quat(wrists[1, 0, [4, 5, 6, 3]])
        np.testing.assert_allclose(rotation.as_matrix(), self.rotation.as_matrix(), atol=1e-6)
        np.testing.assert_array_equal(self.model.qpos0, initial)

    def test_deep_flexion(self) -> None:
        """Recover fingertips curled back toward the palm on either side."""
        closed = self.pose.copy()
        closed[:5] = [1.3, -0.23, 1.1, 0.11, 1.35]
        closed[5:17] = [1.31, 0.08, 1.51, 1.25] * 3
        closed[17:] = [0.15, 1.22, -0.13, 1.42, 1.14]
        for name in ("left", "right"):
            hand = replay._Hand(self.model, _layout(self.model), name)
            points = _landmarks(self.model, name, closed) + [0, 0, 0.7]
            pose, _ = hand.fit(points)
            np.testing.assert_allclose(pose, closed, atol=0.03)

    def test_degenerate_and_unreachable(self) -> None:
        self.points[0, 0, 17] = self.points[0, 0, 5]
        self.points[0, 1, 4] = self.points[0, 1, 3]
        self.points[1, 0, 8] = self.points[1, 0, 7] + [0, 0, 0.04]
        np.savez(self.tracks, joints_camera_m=self.points, valid=self.valid)
        replay.retarget_hands(self.model, self.tracks, self.output)
        with np.load(self.output / "hand_replay.npz") as archive:
            self.assertFalse(archive["valid"][0].any())
            self.assertTrue(archive["valid"][1, 0])
            pose = archive["finger_rad"][1, 0]
        layout = _layout(self.model)
        indices = [layout["active"].index(name) for name in layout["groups"]["hand_L"]]
        lower, upper = np.asarray(layout["bounds_rad"])[indices].T
        self.assertTrue(((lower <= pose) & (pose <= upper)).all())

    def test_hand_only_sheet(self) -> None:
        groups = self.model.geom_group.copy()
        replay.render_hands(self.model, self.tracks, self.output)
        np.testing.assert_array_equal(self.model.geom_group, groups)
        with Image.open(self.output / "hand_replay.jpg") as image:
            sheet = np.asarray(image)
        self.assertEqual(sheet.shape, (480, 960, 3))
        for start in (0, 240, 480):
            self.assertGreater(np.count_nonzero(sheet[30:230, start:start + 240, 0] > 80), 1000)
        invalid = sheet[30:230, 720:, 0]
        self.assertLess(np.count_nonzero(invalid > 80), 1000)
        self.assertGreater(np.count_nonzero(invalid > 150), 50)
        preview = replay._preview_model(self.model)
        for geom in np.flatnonzero(preview.geom_group):
            body = preview.body(preview.geom_bodyid[geom]).name
            self.assertTrue(body.startswith(("left_", "right_")))
            self.assertNotIn("adapter", body)
            self.assertEqual(groups[geom], 1)


if __name__ == "__main__":
    unittest.main()
