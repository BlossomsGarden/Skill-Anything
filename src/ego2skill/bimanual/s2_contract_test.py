"""Focused S2 v2 window and JAX kinematics regression checks.

Run in the remote OpenPI environment with TMPDIR set to this task's tmp
directory; the synthetic recording is removed when the checks finish.
"""

import json
import os
from pathlib import Path
import tempfile
import unittest

import cv2
import h5py
import numpy as np

from ego2skill.touchwam.action_contract import decode72, encode72
from ego2skill.touchwam.s2_actions import JOINT_NAMES
from .s2_data import CAMERAS, TACTILE_SITES, read_window


class S2ContractTest(unittest.TestCase):
    """Exercise the actual v2 HDF5 reader and shared anchor contract."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"])
        self.path = Path(self.directory.name) / "episode.hdf5"
        rows = 34
        states = np.zeros((rows + 1, 58), dtype=np.float32)
        states[:, :14] = np.arange(rows + 1, dtype=np.float32)[:, None] * 0.1
        states[:, 14:] = np.arange(rows + 1, dtype=np.float32)[:, None] * 0.01
        following = states[1:]
        controls = np.zeros((rows, 58), dtype=np.float32)
        controls[:, :14] = following[:, :14] + 0.02
        controls[:, 14:] = np.arange(44, dtype=np.float32) * 0.001 + 0.1
        frame = np.full((224, 224, 3), 80, dtype=np.uint8)
        success, jpeg = cv2.imencode(".jpg", frame)
        self.assertTrue(success)
        with h5py.File(self.path, "w") as archive:
            archive.attrs["schema"] = "s2_touchwam_recording_v2"
            archive.attrs["complete"] = True
            archive.attrs["probe"] = False
            archive.attrs["evidence"] = json.dumps({
                name: "0" * 64 for name in
                ("scene.mjb", "trajectory.npz", "layout.json", "evidence.json")
            })
            archive["robot/joint_names"] = np.asarray(JOINT_NAMES, dtype="S")
            archive["robot/qpos"] = states[:-1]
            archive["robot/next_qpos"] = following
            archive["action/commanded"] = controls
            archive["time/seconds"] = np.arange(rows) / 20
            archive["time/next_seconds"] = (np.arange(rows) + 1) / 20
            for camera in CAMERAS:
                dataset = archive.create_dataset(f"cameras/{camera}/rgb", (rows + 1,),
                                                 dtype=h5py.vlen_dtype(np.uint8))
                for row in range(rows + 1):
                    dataset[row] = jpeg
            for site in TACTILE_SITES:
                archive.create_dataset(f"robot/tactile/tacmap/{site}", (rows + 1, 240, 240),
                                       dtype="u1", compression="gzip")

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_anchor_and_controls(self) -> None:
        """A future arm offset uses the window anchor, not the previous step."""
        sample = read_window(self.path, 2, 3)
        np.testing.assert_allclose(sample.actions[:, 0], [0.1, 0.2, 0.3], atol=1e-6)
        np.testing.assert_allclose(sample.actions[:, 58], 0.02, atol=1e-6)
        with h5py.File(self.path, "r") as archive:
            expected = archive["action/commanded"][2:5]
            shared = encode72(sample.state, expected, sample.next_joints)
        np.testing.assert_allclose(sample.actions, shared, atol=1e-6)
        np.testing.assert_allclose(decode72(sample.state, sample.actions), expected, atol=1e-6)
        self.assertEqual(len(sample.rgb_jpeg), 3)
        self.assertEqual(sample.tactile_maps.shape, (10, 240, 240))

    def test_rejects_broken_next_clock(self) -> None:
        """A shifted label time cannot silently become a training target."""
        with h5py.File(self.path, "r+") as archive:
            archive["time/next_seconds"][3] += 0.05
        with self.assertRaisesRegex(ValueError, "20 Hz"):
            read_window(self.path, 0, 3)

    def test_training_statistics_match_shared_windows(self) -> None:
        """Statistics use anchor-relative windows over the training split."""
        from .s2_input import fit_statistics

        statistics = fit_statistics([self.path], 3)
        self.assertEqual(statistics["schema"], "s2_pi05_anchor72_v1")
        self.assertEqual(len(statistics["action"]["center"]), 72)
        self.assertGreater(statistics["action"]["scale"][0], 0.01)


class S2KinematicsTest(unittest.TestCase):
    """Check hinge geometry and a nonzero arm gradient without an S2 asset."""

    def test_hinge_position_and_gradient(self) -> None:
        """A quarter-turn moves a unit-length child on the expected arc."""
        import jax
        import jax.numpy as jnp

        from .s2_fk import BodyChain, Hinge, Segment, forward

        chain = BodyChain("test_tip", (
            Segment((1., 0., 0.), (1., 0., 0., 0.),
                    (Hinge(0, (0., 0., 0.), (0., 0., 1.), 0.),)),
            Segment((1., 0., 0.), (1., 0., 0., 0.), ()),
        ))
        joints = jnp.zeros(58)
        position, _ = forward(chain, joints)
        np.testing.assert_allclose(position, [2., 0., 0.], atol=1e-6)
        position, _ = jax.jit(lambda angles: forward(chain, angles))(joints.at[0].set(jnp.pi / 2))
        np.testing.assert_allclose(position, [1., 1., 0.], atol=1e-6)
        derivative = jax.grad(lambda angles: forward(chain, angles)[0][1])(joints)
        self.assertAlmostEqual(float(derivative[0]), 1.0, places=5)

    def test_fingertip_loss_reaches_hand_joint(self) -> None:
        """Thumb-relative FK and fingertip terms differentiate predicted hands."""
        import jax
        import jax.numpy as jnp

        from .s2_fk import BodyChain, Hinge, Segment
        from .s2_policy import _fk_error

        fixed = BodyChain("tcp", (Segment((0., 0., 0.), (1., 0., 0., 0.), ()),))
        moving = BodyChain("tip", (
            Segment((0., 0., 0.), (1., 0., 0., 0.),
                    (Hinge(14, (0., 0., 0.), (0., 0., 1.), 0.),)),
            Segment((1., 0., 0.), (1., 0., 0., 0.), ()),
        ))
        chains = (fixed, fixed) + tuple(moving if index == 1 else fixed for index in range(10))
        target = jnp.zeros((1, 1, 58))
        prediction = target.at[..., 14].set(0.2)
        value = _fk_error(chains, prediction, target)
        derivative = jax.grad(lambda joints: _fk_error(chains, joints, target))(prediction)
        self.assertGreater(float(value), 0.)
        self.assertGreater(abs(float(derivative[0, 0, 14])), 0.)


class S2CheckpointTest(unittest.TestCase):
    """Verify resumable optimizer snapshots and uncommitted-file isolation."""

    def test_resume_uses_committed_pointer(self) -> None:
        """An orphan newer state cannot supersede the atomic resume pointer."""
        import jax.numpy as jnp

        from .s2_train import _batch_sharding, _resume_state, _save_state

        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as directory:
            output = Path(directory) / "run"
            output.mkdir()
            adapters = {"factor": jnp.array([2., 3.])}
            optimizer = (jnp.array([5.]),)
            _save_state(output, adapters, optimizer, 2,
                        [{"step": 1}, {"step": 2}], Path(directory))
            (output / "state-3.msgpack").write_bytes(b"incomplete")
            restored, opt_state, start, history = _resume_state(
                output, dict(adapters=adapters, optimizer=optimizer, step=0), 10)
            self.assertEqual(start, 2)
            self.assertEqual(len(history), 2)
            np.testing.assert_array_equal(restored["factor"], adapters["factor"])
            np.testing.assert_array_equal(opt_state[0], optimizer[0])
            with self.assertRaisesRegex(ValueError, "pointer"):
                _resume_state(output, dict(adapters=adapters, optimizer=optimizer, step=0), 1)
        batch = {"images": {"rgb": np.zeros((2, 1))}, "actions": np.zeros((2, 72)),
                 "action_center": np.zeros(72), "action_scale": np.ones(72)}
        sharding = _batch_sharding(batch, "batch", "replicated")
        self.assertEqual(sharding["images"]["rgb"], "batch")
        self.assertEqual(sharding["action_center"], "replicated")


if __name__ == "__main__":
    unittest.main()
