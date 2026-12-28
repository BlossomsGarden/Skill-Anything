"""Contracts for composing the fixed S2 robot with passive bottle variants."""

from copy import deepcopy
import os
from pathlib import Path
import unittest
from xml.etree import ElementTree

import mujoco
import numpy as np

from ego2skill.sim.bottle import variant_path
from ego2skill.sim.bottle_s2 import (
    BOTTLE_XY_M,
    SUPPORT_HALF_SIZE_M,
    SUPPORT_TOP_M,
    _validate_bottle_source,
    build_bottle_s2,
    reset_bottle_s2,
)
from ego2skill.sim.bottle_task import BottleUnscrewingTask


class BottleSourceContractTest(unittest.TestCase):
    """Reject invalid object topology and asset references before compilation."""

    def setUp(self) -> None:
        self.scene = variant_path("short")
        self.root = ElementTree.parse(self.scene).getroot()

    def test_all_authored_variants_have_required_passive_topology(self) -> None:
        for variant in ("slim", "tall", "short", "sport", "wide"):
            with self.subTest(variant=variant):
                scene = variant_path(variant)
                _validate_bottle_source(ElementTree.parse(scene).getroot(), scene)

    def test_rejects_missing_mesh_and_wrong_reference(self) -> None:
        root = deepcopy(self.root)
        root.find("asset/mesh[@name='lid']").set("file", "absent.stl")
        with self.assertRaisesRegex(ValueError, "mesh names and filenames"):
            _validate_bottle_source(root, self.scene)

        root = deepcopy(self.root)
        root.find("worldbody/body[@name='cap']/geom[@type='mesh']").set("mesh", "unknown")
        with self.assertRaisesRegex(ValueError, "unknown mesh"):
            _validate_bottle_source(root, self.scene)

        with self.assertRaises(FileNotFoundError):
            _validate_bottle_source(self.root, Path("/nonexistent/variant/scene.xml"))

    def test_rejects_constrained_or_actuated_objects(self) -> None:
        root = deepcopy(self.root)
        root.find("worldbody/body[@name='cap']").remove(
            root.find("worldbody/body[@name='cap']/freejoint")
        )
        with self.assertRaisesRegex(ValueError, "sole free joint"):
            _validate_bottle_source(root, self.scene)

        root = deepcopy(self.root)
        ElementTree.SubElement(root, "actuator")
        with self.assertRaisesRegex(ValueError, "actuators"):
            _validate_bottle_source(root, self.scene)


@unittest.skipUnless(os.environ.get("EGO2SKILL_S2_FIXED_XML"),
                     "Set EGO2SKILL_S2_FIXED_XML to a remote generated fixed robot.xml")
class BottleS2IntegrationTest(unittest.TestCase):
    """Compile against the private fixed robot XML on the remote test host."""

    def test_topology_support_and_repeatable_reset(self) -> None:
        robot_xml = Path(os.environ["EGO2SKILL_S2_FIXED_XML"])
        for variant in ("slim", "tall", "short", "sport", "wide"):
            with self.subTest(variant=variant):
                model, data = build_bottle_s2(robot_xml, variant)
                self.assertEqual((model.nu, model.nq, model.nv, model.njnt),
                                 (58, 72, 70, 60))
                task = BottleUnscrewingTask(model)
                self.assertNotEqual(task.bottle_id, task.cap_id)
                self.assertFalse(task.observe(data).success)
                self.assertEqual(model.neq, 0)
                table = model.geom("table")
                self.assertEqual(int(model.geom_bodyid[table.id]), 0)
                self.assertEqual(int(model.geom_type[table.id]), int(mujoco.mjtGeom.mjGEOM_BOX))
                np.testing.assert_allclose(model.geom_size[table.id], SUPPORT_HALF_SIZE_M)
                np.testing.assert_allclose(model.geom_pos[table.id, 2]
                                           + model.geom_size[table.id, 2], SUPPORT_TOP_M)
                for name in ("bottle", "cap"):
                    joint = model.joint(f"{name}_free")
                    self.assertEqual(int(model.jnt_type[joint.id]), int(mujoco.mjtJoint.mjJNT_FREE))
                    address = int(model.jnt_qposadr[joint.id])
                    np.testing.assert_allclose(data.qpos[address:address + 2], BOTTLE_XY_M)

                initial = data.qpos.copy()
                data.qpos[model.jnt_qposadr[model.joint("cap_free").id] + 2] += 0.1
                data.qvel[:] = 0.2
                data.ctrl[:] = -0.1
                data.xfrc_applied[task.cap_id] = 1
                data.time = 0.3
                reset_bottle_s2(model, data)
                np.testing.assert_allclose(data.qpos, initial)
                np.testing.assert_allclose(data.qvel, 0)
                np.testing.assert_allclose(data.xfrc_applied, 0)
                self.assertEqual(data.time, 0)
                self.assertFalse(task.observe(data).success)
                for actuator in range(model.nu):
                    joint = int(model.actuator_trnid[actuator, 0])
                    self.assertEqual(data.ctrl[actuator],
                                     model.qpos0[model.jnt_qposadr[joint]])

    def test_rejects_invalid_variant(self) -> None:
        source = Path(os.environ["EGO2SKILL_S2_FIXED_XML"])
        with self.assertRaises(ValueError):
            build_bottle_s2(source, "not_a_variant")


if __name__ == "__main__":
    unittest.main()
