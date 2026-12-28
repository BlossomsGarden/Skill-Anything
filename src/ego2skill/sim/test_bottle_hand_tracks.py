"""Sparse detection, visibility and source-video integration checks."""

import os
from pathlib import Path
import unittest

import cv2
import numpy as np

from ego2skill.sim import bottle_hand_tracks as hands
from ego2skill.tools.io import read


class SparseObservationTest(unittest.TestCase):
    """Protect gaps in the source clock and visibility semantics."""

    def test_split_at_every_gap(self) -> None:
        """Keep isolated observations and never bridge missing frames."""
        mask = np.array([False, True, False, True, True, False, False, True])
        self.assertEqual([part.tolist() for part in hands._segments(mask)], [[1], [3, 4], [7]])
        self.assertEqual(hands._segments(np.zeros_like(mask)), [])

    def test_boxes_exclude_tracker_predictions(self) -> None:
        """Use real detection rows exclusively, retaining each raw score."""
        row = dict(frame=1, det=True, det_handedness=[1], det_box=[[5, 3, 9, 7, 0.25]])
        tracks = {3: [dict(row, frame=0, det=False), row]}
        boxes = hands._detections(tracks, 3)
        self.assertTrue(np.isnan(boxes[:, 0]).all())
        self.assertTrue(np.isnan(boxes[[0, 2], 1]).all())
        self.assertEqual(boxes[1, 1, 4], 0.25)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            hands._detections({3: [row], 4: [row]}, 3)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            hands._detections({3: [dict(row, frame=-1)]}, 3)

    def test_surface_depth_and_triangle_boundaries(self) -> None:
        """Reject rays outside the triangle, behind the target or within skin depth."""
        triangle = np.array([[[-1, -1, 1], [1, -1, 1], [0, 1, 1]]], dtype=float)
        rays = np.array([[0, 0, 2], [0, 0, 0.8], [0, 0, 1.01], [3, 0, 2]])
        for surface in (triangle, triangle[:, ::-1]):
            np.testing.assert_array_equal(hands._occlusion(rays, surface), [True, False, False, False])


@unittest.skipUnless(os.getenv("BOTTLE_HAND_TRACKS"), "Requires the real bottle export")
class BottleExportTest(unittest.TestCase):
    """Verify the complete export against the original bottle recording."""

    def test_source_clock_geometry_and_skeleton(self) -> None:
        """Check source provenance, missing observations, reprojection and video timing."""
        output = Path(os.environ["BOTTLE_HAND_TRACKS"])
        summary = read(output / "summary.json")
        # The silent public remux and original capture decode to identical RGB frames.
        self.assertIn(summary["video_sha256"], {
            "d14891483279e93f185c2c5a545ffffbef651a0cf32639b47edb23cc412dcaff",
            "8f37bd0b166486537f3a4392f37164fec4449083624f05414b510f074d8408d6",
        })
        with np.load(output / "hand_tracks.npz", allow_pickle=False) as data:
            self.assertEqual(str(data["video_sha256"]), summary["video_sha256"])
            np.testing.assert_array_equal(data["frame_id"], np.arange(531))
            np.testing.assert_allclose(data["time"], np.arange(531) / 30)
            np.testing.assert_array_equal(data["sides"], ["left", "right"])
            valid = data["valid"]
            detected = data["detected"]
            xyz = data["joints_camera_m"]
            vertices = data["vertices_camera_m"]
            self.assertEqual(vertices.shape, (531, 2, 778, 3))
            self.assertTrue(np.isnan(vertices[~valid]).all())
            self.assertTrue(np.isfinite(vertices[valid]).all())
            self.assertTrue((vertices[valid, :, 2] > 0).all())
            self.assertEqual(summary["image_size"], [960, 540])
            self.assertEqual(summary["fps"], 30)
            pixels = data["keypoints_px"]
            self.assertEqual(xyz.shape, (531, 2, 21, 3))
            np.testing.assert_allclose(
                xyz[:, :, [4, 8, 12, 16, 20]], vertices[:, :, [744, 320, 443, 554, 671]],
                atol=1e-6, rtol=0, equal_nan=True,
            )
            self.assertEqual(pixels.shape, (531, 2, 21, 2))
            self.assertTrue(valid.any(axis=0).all())
            self.assertFalse((valid & ~detected).any())
            self.assertTrue(np.isnan(xyz[~valid]).all())
            self.assertTrue(np.isnan(pixels[~valid]).all())
            self.assertTrue(np.isfinite(xyz[valid]).all())
            np.testing.assert_array_equal(np.isfinite(data["confidence"]), detected)
            projected = np.einsum("nij,nhkj->nhki", data["pixel_K"], xyz)
            np.testing.assert_allclose(pixels, projected[..., :2] / projected[..., 2:])
            inside = ((pixels >= 0) & (pixels < [960, 540])).all(axis=-1)
            np.testing.assert_array_equal(data["in_frame"], inside)
            self.assertFalse((data["occluded"] & ~inside).any())
            expected = inside & ~data["occluded"] & (data["confidence"] >= hands.MIN_SCORE)[..., None]
            np.testing.assert_array_equal(data["usable"], expected)
            self.assertEqual(summary["both_valid_frames"], int(valid.all(axis=1).sum()))

        video = cv2.VideoCapture(str(output / "skeleton.mp4"))
        try:
            self.assertAlmostEqual(video.get(cv2.CAP_PROP_FPS), 30)
            for frame in range(531):
                success, image = video.read()
                self.assertTrue(success, frame)
                self.assertEqual(image.shape, (540, 960, 3))
            self.assertFalse(video.read()[0])
        finally:
            video.release()


if __name__ == "__main__":
    unittest.main()
