"""Check tactile windows with only pad constraints and left palm kinematics."""

from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from .sensing import Pads


_CAP = np.array([0.5, -0.1, 1.0])


def _model() -> SimpleNamespace:
    bodies = {"right_thumb_DP": 0, "right_index_DP": 1, "left_hand_C_MC": 2}
    return SimpleNamespace(
        opt=SimpleNamespace(cone=mujoco.mjtCone.mjCONE_ELLIPTIC, timestep=0.001),
        ngeom=5, geom_bodyid=np.array([0, 0, 1, 3, 4]),
        body=lambda name: SimpleNamespace(id=bodies[name]),
    )


def _frame() -> SimpleNamespace:
    # Two thumb geoms, index on side 1, an inactive pad and an unrelated pair.
    offsets_mm = np.array([[-20, 4, -10], [-12, 8, -6], [18, -1, -4],
                           [100, 100, 100], [100, 100, 100]])
    contacts = SimpleNamespace(
        geom=np.array([[0, 3], [4, 1], [3, 2], [2, 4], [3, 4]]),
        efc_address=np.array([0, 4, 7, -1, 10]),
        dim=np.array([4, 3, 3, 3, 3]),
        pos=_CAP + offsets_mm / 1000,
    )
    return SimpleNamespace(
        contact=contacts, xpos=np.zeros((3, 3)),
        efc_force=np.array([0.1, 0, 0, 0, 0.3, 0, 0, 0.2, 0, 0, 50, 0, 50]),
        efc_vel=np.array([0, 3, 4, 900, 0, 0, -15, 0, -6, 8, 0, 0, 0]) / 1000,
    )


class PadsTest(unittest.TestCase):
    """Exercise the observer and summaries without object state or labels."""

    def test_weighted_contacts_and_absolute_clock(self) -> None:
        pads = Pads(_model(), _CAP)
        pads(4499, None)
        pads(4500, _frame())
        empty = dict(grip=0.0, slip_mm_s=0.0, dx_mm=0.0, dy_mm=0.0, rise_mm=0.0, min_load_n=0.0)
        self.assertEqual(pads.window(4490, 4500), empty)
        result = pads.window(4500, 4501)
        # Thumb speed is (0.1 * 5 + 0.3 * 15) / 0.4, index speed is 10.
        expected = dict(grip=1.0, slip_mm_s=11.25, dx_mm=2.0, dy_mm=3.0,
                        rise_mm=-7.0, min_load_n=0.2)
        self.assertEqual(result.keys(), expected.keys())
        for key, value in expected.items():
            self.assertAlmostEqual(result[key], value)

    def test_loaded_statistics_and_support_rise(self) -> None:
        pads = Pads(_model(), _CAP)
        data = _frame()
        pads(10, data)
        data.xpos[2, 2] += 0.005
        data.contact.pos += [0.004, -0.006, 0.020]
        data.efc_vel[:] = 0
        pads(20, data)
        data.efc_force[7] = 0.0
        pads(30, data)
        result = pads.window(10, 40)
        self.assertAlmostEqual(result["grip"], 2 / 3)
        self.assertAlmostEqual(result["min_load_n"], 0.04)
        self.assertAlmostEqual(result["slip_mm_s"], 5.625)
        self.assertAlmostEqual(result["dx_mm"], 4.0)
        self.assertAlmostEqual(result["dy_mm"], 0.0)
        self.assertAlmostEqual(result["rise_mm"], -5.5)
        self.assertAlmostEqual(pads.window(20, 30)["rise_mm"], 8.0)
        self.assertEqual(pads.window(30, 40), pads.window(40, 50))

    def test_threshold_and_normal_only_contact(self) -> None:
        pads = Pads(_model(), _CAP)
        data = _frame()
        data.efc_force[7] = 0.099
        data.xpos[2, 2] = -0.1
        pads(0, data)
        self.assertEqual(pads.window(0, 10)["min_load_n"], 0.099)
        self.assertEqual(pads.window(0, 10)["grip"], 0.0)
        data.efc_force[7] = 0.1
        data.contact.dim[2] = 1
        data.xpos[2, 2] = 0.0
        pads(10, data)
        result = pads.window(10, 20)
        self.assertEqual(result["grip"], 1.0)
        self.assertAlmostEqual(result["slip_mm_s"], 6.25)
        self.assertAlmostEqual(result["rise_mm"], -7.0)

    def test_pyramidal_rows_are_rejected(self) -> None:
        model = _model()
        model.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        with self.assertRaisesRegex(ValueError, "elliptic"):
            Pads(model, _CAP)
