"""Composition-aware S2 bottle scenario contracts for remote MuJoCo runs."""

import os
from pathlib import Path
import unittest

import mujoco
import numpy as np

from ego2skill.sim.bottle_randomization import EpisodeSample, VARIANTS
from ego2skill.sim.bottle_s2 import (
    BOTTLE_XY_M,
    BottleS2Scenario,
    _fill_inertia,
    build_bottle_s2,
    reset_bottle_s2,
)


@unittest.skipUnless(os.environ.get("EGO2SKILL_S2_FIXED_XML"),
                     "Requires a generated fixed robot.xml on a remote host")
class BottleS2ScenarioTest(unittest.TestCase):
    """Exercise the five variants against the fixed 58-drive robot contract."""

    def test_variant_scenario_and_repeatable_nominal_reset(self) -> None:
        robot_xml = Path(os.environ["EGO2SKILL_S2_FIXED_XML"])
        scenario = BottleS2Scenario(
            xy_m=(0.012, -0.009), yaw_rad=0.47,
            water_fill_fraction=0.55, table_height_m=0.015,
            table_color_rgba=(0.45, 0.5, 0.55, 1.0),
            table_texture="checker", table_friction_scale=1.1,
            bottle_color_rgba=(0.2, 0.6, 0.7, 1.0),
            cap_color_rgba=(0.8, 0.25, 0.2, 1.0),
        )
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model, data = build_bottle_s2(robot_xml, variant)
                initial_qpos = data.qpos.copy()
                dry_mass = float(model.body_mass[model.body("bottle").id])
                robot_transmission = model.actuator_trnid.copy()
                original_checker = model.mat_rgba[model.mat("s2_bottle_table_checker").id].copy()
                reset_bottle_s2(model, data, scenario)
                self.assertEqual((model.nu, model.nq, model.nv, model.njnt),
                                 (58, 72, 70, 60))
                np.testing.assert_array_equal(model.actuator_trnid, robot_transmission)
                self.assertGreater(model.body_mass[model.body("bottle").id], dry_mass)
                self.assertEqual(model.geom_matid[model.geom("table").id],
                                 model.mat("s2_bottle_table_checker").id)
                bottle_address = int(model.jnt_qposadr[model.joint("bottle_free").id])
                cap_address = int(model.jnt_qposadr[model.joint("cap_free").id])
                np.testing.assert_allclose(data.qpos[bottle_address:bottle_address + 2],
                                           np.array(BOTTLE_XY_M) + scenario.xy_m)
                offset = initial_qpos[cap_address:cap_address + 2] - initial_qpos[
                    bottle_address:bottle_address + 2]
                rotation = np.array([[np.cos(scenario.yaw_rad), -np.sin(scenario.yaw_rad)],
                                     [np.sin(scenario.yaw_rad), np.cos(scenario.yaw_rad)]])
                np.testing.assert_allclose(
                    data.qpos[cap_address:cap_address + 2]
                    - data.qpos[bottle_address:bottle_address + 2], rotation @ offset)
                varied = data.qpos.copy()
                data.xfrc_applied[:] = 3.0
                data.qvel[:] = 0.2
                reset_bottle_s2(model, data, scenario)
                np.testing.assert_allclose(data.qpos, varied)
                np.testing.assert_allclose(data.xfrc_applied, 0)
                np.testing.assert_allclose(data.qvel, 0)
                reset_bottle_s2(model, data)
                np.testing.assert_allclose(data.qpos, initial_qpos)
                self.assertAlmostEqual(model.body_mass[model.body("bottle").id], dry_mass)
                np.testing.assert_allclose(
                    model.mat_rgba[model.mat("s2_bottle_table_checker").id], original_checker)

    def test_episode_sample_ignores_external_probe_torque(self) -> None:
        model, data = build_bottle_s2(Path(os.environ["EGO2SKILL_S2_FIXED_XML"]), "short")
        sample = EpisodeSample(variant="short", xy_m=(0.0, 0.0), yaw_rad=0.0,
                               cap_torque_Nm=0.008,
                               body_color_rgba=(0.3, 0.5, 0.7, 0.65),
                               label_color_rgba=(0.8, 0.4, 0.2, 1.0),
                               cap_color_rgba=(0.2, 0.3, 0.8, 1.0))
        reset_bottle_s2(model, data, sample)
        np.testing.assert_allclose(model.geom_rgba[model.geom("shell").id],
                                   sample.body_color_rgba)
        np.testing.assert_allclose(model.geom_rgba[model.geom("sleeve").id],
                                   sample.label_color_rgba)
        np.testing.assert_allclose(model.geom_rgba[model.geom("lid").id],
                                   sample.cap_color_rgba)
        np.testing.assert_allclose(data.xfrc_applied, 0)
        np.testing.assert_allclose(data.qfrc_applied, 0)
        with self.assertRaisesRegex(ValueError, "does not match"):
            reset_bottle_s2(model, data, EpisodeSample("wide", (0, 0), 0))
        with self.assertRaisesRegex(ValueError, "friction scaling"):
            reset_bottle_s2(model, data, EpisodeSample("short", (0, 0), 0,
                                                       cap_friction_scale=1.1))

    def test_reconstructed_scene_is_opt_in_and_passive(self) -> None:
        scene = os.environ.get("EGO2SKILL_BOTTLE_SCENE_XML")
        if not scene:
            self.skipTest("Set EGO2SKILL_BOTTLE_SCENE_XML to the reconstructed scene")
        model, data = build_bottle_s2(Path(os.environ["EGO2SKILL_S2_FIXED_XML"]),
                                      scene_xml=Path(scene))
        authored = mujoco.MjModel.from_xml_path(scene)
        self.assertEqual((model.nu, model.nq, model.nv, model.njnt), (58, 72, 70, 60))
        for name in ("bottle", "cap"):
            joint = model.joint(name + "_free")
            self.assertEqual(model.jnt_type[joint.id], mujoco.mjtJoint.mjJNT_FREE)
            source_body = authored.body(name).id
            for source_geom in np.flatnonzero(authored.geom_bodyid == source_body):
                geom_name = mujoco.mj_id2name(authored, mujoco.mjtObj.mjOBJ_GEOM,
                                              int(source_geom))
                target_geom = model.geom(geom_name).id
                self.assertEqual(model.geom_type[target_geom], authored.geom_type[source_geom])
                np.testing.assert_allclose(model.geom_size[target_geom],
                                           authored.geom_size[source_geom])
                np.testing.assert_allclose(model.geom_friction[target_geom],
                                           authored.geom_friction[source_geom])
        self.assertEqual(model.neq, 0)
        for name in ("bottle", "cap"):
            self.assertEqual(model.body(name).geomnum[0], authored.body(name).geomnum[0])
        reset_bottle_s2(model, data, BottleS2Scenario(
            water_fill_fraction=0.4, body_color_rgba=(0.3, 0.5, 0.7, 0.65),
            label_color_rgba=(0.8, 0.4, 0.2, 1), cap_color_rgba=(0.2, 0.3, 0.8, 1)))
        np.testing.assert_allclose(model.geom_rgba[model.geom("visual_bottle_0").id],
                                   (0.3, 0.5, 0.7, 0.65))
        np.testing.assert_allclose(model.geom_rgba[model.geom("visual_cap_0").id],
                                   (0.2, 0.3, 0.8, 1))
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "handle_0") >= 0:
            self.assertEqual(model.geom("handle_0").bodyid[0], model.body("bottle").id)
            self.assertEqual(model.geom("cap_rib_0").bodyid[0], model.body("cap").id)
            np.testing.assert_allclose(model.geom("cap_rib_0").rgba, (0.2, 0.3, 0.8, 1))
        np.testing.assert_allclose(data.xfrc_applied, 0)
        reset_bottle_s2(model, data)
        body_guide = model.geom("bottle_geom_1").id
        model.geom_pos[body_guide, 2] += 0.01
        with self.assertRaisesRegex(ValueError, "contiguous upright body"):
            _fill_inertia(model, model.body("bottle").id, 0.4)


if __name__ == "__main__":
    unittest.main()
