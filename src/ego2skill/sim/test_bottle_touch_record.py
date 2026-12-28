"""Compare bottle sidecars with the original Sharpa sampler and physics clock."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import mujoco
import numpy as np

from ego2skill.sim.bottle_touch_record import record_touch
from ego2skill.touchwam.replay import SITES
from ego2skill.touchwam.tacmap import Tacmap


def _scene() -> mujoco.MjModel:
    """Place distinct pads along a line and move two composite targets past them."""
    joints = '<body><joint/><geom size=".001" mass=".01" contype="0" conaffinity="0"/></body>'
    fingers = "".join(
        f'<body name="{site.removesuffix("_elastomer")}_DP" pos="0 {index * 0.1} 0">'
        '<geom type="mesh" mesh="elastomer" contype="0" conaffinity="0"/></body>'
        for index, site in enumerate(SITES)
    )
    return mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <asset>
            <mesh name="elastomer" vertex="0 0 0  .01 0 0  0 .01 0  0 0 .01"/>
          </asset>
          <worldbody>
            {joints * 58}
            {fingers}
            <body name="bottle">
              <freejoint/>
              <geom type="cylinder" size=".004 .008"/>
              <geom type="capsule" size=".002 .003" pos=".003 .006 0"/>
            </body>
            <body name="cap">
              <freejoint/>
              <geom type="box" size=".002 .004 .005"/>
              <geom type="box" size=".002 .004 .005" pos=".001 .002 0" euler="0 0 25"/>
            </body>
          </worldbody>
        </mujoco>
    """)


class BottleTouchRecordTest(unittest.TestCase):
    """Exercise the public writer with real MuJoCo transforms and synthetic grids."""

    def setUp(self) -> None:
        """Prepare a 30 Hz selection with ten active pads and a final empty frame."""
        scratch = Path.cwd() / "tmp"
        scratch.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=scratch, prefix="bottle-touch-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "touch.h5"
        self.model = _scene()
        self.steps = np.rint(np.arange(6) * 1000 / 30).astype(int)
        self.poses = np.tile(self.model.qpos0, (len(self.steps), 1))
        self.poses[:, 59] = np.arange(6) * 0.1
        self.poses[:, 66] = (np.arange(6) + 5) * 0.1
        self.poses[-1, 58] = 1
        grid = np.linspace(-12, 12, 240)
        points = np.zeros((240, 240, 3))
        points[:, :, 1] = grid
        points[:, :, 2] = grid[:, None]
        normals = np.zeros_like(points)
        normals[:, :, 0] = -1
        for group in ("TH", "4F"):
            np.save(self.root / f"tactileSensor_map_{group}_point.npy", points)
            np.save(self.root / f"tactileSensor_map_{group}_normal.npy", normals)

    def test_matches_reference_and_keeps_clock(self) -> None:
        """Compare every pixel, including overlapping geoms and untouched chunks."""
        sensor = Tacmap(self.model, self.root)
        data = mujoco.MjData(self.model)
        frames = []
        for pose in self.poses:
            data.qpos[:] = pose
            mujoco.mj_forward(self.model, data)
            frames.append(sensor.sample(data))
        reference = np.stack(frames)
        stats = record_touch(self.model, self.poses, self.steps, self.root, self.output)
        self.assertEqual(stats["frames"], 6)
        self.assertEqual(stats["active_frames"], dict.fromkeys(SITES, 1))
        with h5py.File(self.output, "r") as archive:
            self.assertTrue(archive.attrs["complete"])
            np.testing.assert_array_equal(archive["time/physics_ms"][:], [0, 33, 67, 100, 133, 167])
            group = archive["robot/tactile/tacmap"]
            self.assertEqual(tuple(group), SITES)
            for index, site in enumerate(SITES):
                self.assertEqual(group[site].dtype, np.uint8)
                np.testing.assert_array_equal(group[site][:], reference[:, index])

    def test_invalid_input(self) -> None:
        """Reject misaligned or invalid inputs before creating any sidecar."""
        invalid = self.poses.copy()
        invalid[0, 0] = np.nan
        for poses, steps in (
            (self.poses[:, :-1], self.steps),
            (invalid, self.steps),
            (self.poses, self.steps[:-1]),
            (self.poses, self.steps.astype(float)),
            (self.poses, self.steps[::-1]),
            (self.poses, self.steps - 1),
            (self.poses, np.zeros_like(self.steps)),
            (self.poses[:0], self.steps[:0]),
        ):
            with self.assertRaises(ValueError):
                record_touch(self.model, poses, steps, self.root, self.output)
            self.assertFalse(self.output.exists())

    def test_failed_write_and_existing_output(self) -> None:
        """Clean up interrupted writes and protect an existing file on retry."""
        with patch("ego2skill.sim.bottle_touch_record._sample_pad", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                record_touch(self.model, self.poses, self.steps, self.root, self.output)
        self.assertFalse(self.output.exists())
        self.output.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            record_touch(self.model, self.poses, self.steps, self.root, self.output)
        self.assertEqual(self.output.read_bytes(), b"existing")
