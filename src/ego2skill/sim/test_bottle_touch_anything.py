"""Exercise source alignment and missing-hand handling without model substitutes."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ego2skill.sim import bottle_touch_anything as touch


class BottleTouchTest(unittest.TestCase):
    """Check the shared hand archive and official predictor input contract."""

    def setUp(self) -> None:
        scratch = Path.cwd() / "tmp"
        scratch.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=scratch, prefix="test-cap-touch-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.archive = self.root / "hand_tracks.npz"
        frames = np.arange(8)
        vertices = np.zeros((8, 2, 778, 3), dtype=np.float32)
        vertices[..., 0] = np.linspace(-0.04, 0.04, 778)
        vertices[..., 2] = 0.6
        camera = np.repeat(np.eye(3)[None], 8, axis=0)
        camera[:, 0, 0] = 760 + frames
        camera[:, 1, 1] = 748
        camera[:, :2, 2] = [472, 262]
        self.data = dict(
            frame_id=frames, time=frames / 30, sides=touch.SIDES, video_sha256="source",
            vertices_camera_m=vertices, pixel_K=camera, valid=np.ones((8, 2), dtype=bool),
            detected=np.ones((8, 2), dtype=bool), low_confidence=np.zeros((8, 2), dtype=bool),
        )

    def _load(self) -> touch._Tracks:
        np.savez(self.archive, **self.data)
        return touch._load_tracks(self.archive, "source", 8, 30, (960, 540))

    def test_projection_and_left_pose(self) -> None:
        tracks = self._load()
        path = self.root / "mano.jsonl"
        touch._write_pose(tracks, path)
        for index, line in enumerate(path.read_text().splitlines()):
            hand = json.loads(line)["left_mano"]
            camera = np.asarray(hand["vertices_cam"])
            pixels = camera[:, :2] / camera[:, 2:] * hand["focal_length"] + [480, 270]
            physical = self.data["vertices_camera_m"][index, 0]
            original = physical @ self.data["pixel_K"][index].T
            np.testing.assert_allclose(pixels, original[:, :2] / original[:, 2:], atol=1e-5)
            np.testing.assert_allclose(hand["vertices"], physical - physical.mean(axis=0))

    def test_gaps_keep_frame_ids_and_other_hand(self) -> None:
        self.data["valid"][0, 0] = False
        self.data["vertices_camera_m"][0, 0] = np.nan
        self.data["detected"][1, 0] = False
        self.data["low_confidence"][2, 0] = True
        self.data["vertices_camera_m"][3, 0, :, 0] += 2
        tracks = self._load()
        path = self.root / "mano.jsonl"
        touch._write_pose(tracks, path)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([row["frame_index"] for row in rows], list(range(8)))
        self.assertTrue(all("right_mano" in row for row in rows))
        self.assertEqual([row["frame_index"] for row in rows if "left_mano" in row], [4, 5, 6, 7])

    def test_reject_misaligned_sources(self) -> None:
        for key, value in (("video_sha256", "other"), ("sides", ("right", "left")),
                           ("frame_id", np.arange(1, 9)), ("time", np.arange(8) / 24),
                           ("pixel_K", np.eye(3)), ("valid", np.ones((8, 1), dtype=bool)),
                           ("vertices_camera_m", np.zeros((8, 2, 21, 3)))):
            with self.subTest(key=key):
                original = self.data[key]
                self.data[key] = value
                with self.assertRaises(ValueError):
                    self._load()
                self.data[key] = original

    def test_reject_invalid_direct_geometry(self) -> None:
        self.data["vertices_camera_m"][1, 0, 4, 2] = -0.2
        with self.assertRaisesRegex(ValueError, "camera geometry"):
            self._load()

    def test_no_template_on_empty_input(self) -> None:
        self.data["valid"][:] = False
        with self.assertRaisesRegex(ValueError, "no directly observed hand"):
            self._load()

    def test_refuse_existing_destination(self) -> None:
        with self.assertRaises(FileExistsError):
            touch.run(self.root / "video.mp4", self.archive, self.root, self.root)


if __name__ == "__main__":
    unittest.main()
