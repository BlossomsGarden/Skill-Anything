"""Stratification, reference geometry, contact and rigid load regressions for S2."""

from dataclasses import asdict, replace
import json
from math import pi
import os
from pathlib import Path
import unittest

import mujoco
import numpy as np

from .bottle import variant_path
from .bottle_randomization import (
    BODY_HEIGHT_SCALE_LIMITS,
    BODY_RADIUS_SCALE_LIMITS,
    CAP_FRICTION_LIMITS,
    TABLE_COLOR_LIMITS,
    TABLE_HEIGHT_LIMITS_M,
    VARIANTS,
    WATER_FILL_LIMITS,
    XY_LIMITS_M,
)
from .bottle_s2 import BOTTLE_XY_M, SUPPORT_TOP_M, BottleS2Scenario, build_bottle_s2, reset_bottle_s2
from .bottle_s2_diversity import sample_candidates
from .bottle_task import BottleUnscrewingTask


PHOTO = Path(__file__).parent / "assets" / "bottles" / "nongfu_1500" / "scene.xml"


class CandidateTest(unittest.TestCase):
    """Check the independent draw columns and the extra reference slot."""

    def test_reproducible_strata_and_reference(self) -> None:
        items = sample_candidates(41)
        self.assertEqual(len(items), 99)
        self.assertNotIn(BottleS2Scenario(), items)
        self.assertEqual(items, sample_candidates(41))
        self.assertNotEqual(items, sample_candidates(42))
        self.assertEqual(sum(item.table_texture == "checker" for item in items), 50)
        self.assertEqual(len(sample_candidates(0, 1)), 1)
        json.dumps([asdict(item) for item in items], allow_nan=False)
        columns = [
            ([item.xy_m[axis] for item in items], (-limit, limit))
            for axis, limit in enumerate(XY_LIMITS_M)
        ]
        for name, limits in (
            ("yaw_rad", (-pi, pi)),
            ("water_fill_fraction", WATER_FILL_LIMITS),
            ("body_height_scale", BODY_HEIGHT_SCALE_LIMITS),
            ("body_radius_scale", BODY_RADIUS_SCALE_LIMITS),
            ("table_height_m", TABLE_HEIGHT_LIMITS_M),
            ("table_friction_scale", CAP_FRICTION_LIMITS),
            ("bottle_friction_scale", CAP_FRICTION_LIMITS),
            ("cap_friction_scale", CAP_FRICTION_LIMITS),
            ("thread_friction_scale", CAP_FRICTION_LIMITS),
        ):
            columns.append(([getattr(item, name) for item in items], limits))
        for channel in range(3):
            columns.append(([item.table_color_rgba[channel] for item in items], TABLE_COLOR_LIMITS))
        permutations = set()
        for values, (lower, upper) in columns:
            bins = np.floor((np.array(values) - lower) * len(items) / (upper - lower))
            np.testing.assert_array_equal(np.sort(bins), np.arange(len(items)))
            permutations.add(tuple(bins))
        self.assertEqual(len(permutations), len(columns))
        for field in ("body_color_rgba", "label_color_rgba", "cap_color_rgba"):
            self.assertEqual(len({getattr(item, field) for item in items}), len(items))

    def test_invalid_requests(self) -> None:
        for seed, count in ((-1, 99), (False, 99), (0, True), (0, 0), (0, 2.5)):
            with self.subTest(seed=seed, count=count), self.assertRaises(ValueError):
                sample_candidates(seed, count)


def _mesh_points(model: mujoco.MjModel, name: str) -> np.ndarray:
    """Recover visual vertices in the bottle frame after compiler recentering."""
    geom = model.geom(name)
    mesh_id = model.geom_dataid[geom.id]
    start = model.mesh_vertadr[mesh_id]
    points = model.mesh_vert[start:start + model.mesh_vertnum[mesh_id]]
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, geom.quat)
    return points @ rotation.reshape(3, 3).T + geom.pos


@unittest.skipUnless(os.environ.get("EGO2SKILL_S2_FIXED_XML"), "Requires fixed S2 robot.xml")
class CandidatePhysicsTest(unittest.TestCase):
    """Exercise compiled geometry and actual short passive rollouts with the fixed robot."""

    def setUp(self) -> None:
        self.robot = Path(os.environ["EGO2SKILL_S2_FIXED_XML"])

    def test_photo_shape_mesh_fit_and_contact_roles(self) -> None:
        source = mujoco.MjModel.from_xml_path(str(PHOTO))
        item = replace(sample_candidates(41)[0], body_height_scale=1.12, body_radius_scale=0.88)
        model, data = build_bottle_s2(self.robot, scene_xml=PHOTO, scenario=item)
        guide = source.geom("bottle_geom_1")
        height = guide.pos[2] + guide.size[1]
        displacement = height * (item.body_height_scale - 1.0)
        np.testing.assert_allclose(model.geom("bottle_geom_1").size[:2],
                                   guide.size[:2] * [item.body_radius_scale, item.body_height_scale])
        for name in ("visual_bottle_0", "visual_bottle_1"):
            original = _mesh_points(source, name)
            resized = _mesh_points(model, name)
            expected_radius = np.linalg.norm(original[:, :2], axis=1).max() * item.body_radius_scale
            self.assertAlmostEqual(np.linalg.norm(resized[:, :2], axis=1).max(), expected_radius, 6)
            expected_top = original[:, 2].max()
            expected_top += min(expected_top, height) * (item.body_height_scale - 1.0)
            self.assertAlmostEqual(resized[:, 2].max(), expected_top, 6)
        for name in ("bottle_geom_8", "bottle_geom_32", "handle_2", "collar_spoke_0"):
            np.testing.assert_allclose(model.geom(name).pos, source.geom(name).pos + [0, 0, displacement])
            np.testing.assert_allclose(model.geom(name).size, source.geom(name).size)
        np.testing.assert_allclose(data.body("bottle").xpos[:2], np.array(BOTTLE_XY_M) + item.xy_m)
        self.assertAlmostEqual(data.body("cap").xpos[2], SUPPORT_TOP_M + item.table_height_m
                               + source.body("cap").pos[2] + displacement)
        original_data = mujoco.MjData(source)
        mujoco.mj_forward(source, original_data)
        initial = BottleUnscrewingTask(source).observe(original_data)
        observed = BottleUnscrewingTask(model).observe(data)
        self.assertAlmostEqual(observed.clearance_m, initial.clearance_m)
        self.assertAlmostEqual(observed.relative_yaw_rad, initial.relative_yaw_rad)
        self.assertFalse(observed.success)
        for name, scale in (
            ("bottle_geom_1", item.bottle_friction_scale),
            ("handle_2", item.bottle_friction_scale),
            ("bottle_geom_32", item.thread_friction_scale),
            ("cap_geom_25", item.thread_friction_scale),
            ("cap_geom_0", item.cap_friction_scale),
        ):
            np.testing.assert_allclose(model.geom(name).friction, source.geom(name).friction * scale)
        np.testing.assert_allclose(model.geom("table").friction,
                                   np.array([1, 0.02, 0.005]) * item.table_friction_scale)
        np.testing.assert_allclose(model.geom("visual_bottle_1").rgba, item.label_color_rgba)
        np.testing.assert_allclose(model.geom("cap_rib_0").rgba, item.cap_color_rgba)
        view = mujoco.MjvScene(model, maxgeom=model.ngeom + 100)
        mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, mujoco.MjvCamera(),
                                mujoco.mjtCatBit.mjCAT_ALL, view)
        table = next(geom for geom in view.geoms[:view.ngeom]
                     if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid == model.geom("table").id)
        np.testing.assert_allclose(table.rgba, item.table_color_rgba)
        original_pose = data.qpos.copy()
        for field, value in (("body_radius_scale", 1.0), ("thread_friction_scale", np.nan),
                             ("bottle_friction_scale", 0.0), ("cap_friction_scale", 1.3),
                             ("table_color_rgba", None)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                reset_bottle_s2(model, data, replace(item, **{field: value}))
            np.testing.assert_array_equal(data.qpos, original_pose)
        reset_bottle_s2(model, data)
        self.assertNotAlmostEqual(model.body("bottle").mass[0], source.body("bottle").mass[0])
        np.testing.assert_array_equal(model.geom("cap_geom_25").friction,
                                      source.geom("cap_geom_25").friction)
        reset_bottle_s2(model, data, BottleS2Scenario(**json.loads(json.dumps(asdict(item)))))
        np.testing.assert_array_equal(data.qpos, original_pose)

    def test_rigid_water_moments_and_raised_table_contacts(self) -> None:
        shape = BottleS2Scenario(body_radius_scale=1.12, body_height_scale=0.88)
        model, data = build_bottle_s2(self.robot, scene_xml=PHOTO, scenario=shape)
        bottle = model.body("bottle")
        mass = float(bottle.mass[0])
        center = bottle.ipos.copy()
        moments = bottle.inertia.copy()
        bounds = model.bvh_aabb.copy()
        guide = model.geom("bottle_geom_1")
        radius = guide.size[0]
        for fill in (0.1, 0.5, 0.9):
            item = replace(shape, water_fill_fraction=fill, table_height_m=0.08)
            reset_bottle_s2(model, data, item)
            depth = (guide.pos[2] + guide.size[1]) * fill
            water = 1000 * pi * radius**2 * depth
            self.assertAlmostEqual(bottle.mass[0], mass + water)
            self.assertAlmostEqual(bottle.ipos[2], (mass * center[2] + water * depth / 2) / (mass + water))
            shift = mass * water / (mass + water) * (center[2] - depth / 2)**2
            transverse = water * (radius**2 / 4 + depth**2 / 12) + shift
            np.testing.assert_allclose(bottle.inertia - moments,
                                       [transverse, transverse, water * radius**2 / 2])
            mujoco.mj_step(model, data, nstep=40)
            self.assertTrue(any(model.geom("table").id in contact.geom for contact in data.contact))
            self.assertTrue(any(set(model.geom_bodyid[contact.geom]) == {bottle.id, model.body("cap").id}
                                for contact in data.contact))
            self.assertAlmostEqual(data.body("bottle").xpos[2], SUPPORT_TOP_M + 0.08, delta=0.0003)
            self.assertFalse(data.warning.number.any())
        reset_bottle_s2(model, data)
        np.testing.assert_array_equal(model.bvh_aabb, bounds)
        np.testing.assert_array_equal(bottle.ipos, center)
        np.testing.assert_array_equal(bottle.inertia, moments)
        self.assertEqual(bottle.mass[0], mass)

    def test_bundled_shapes(self) -> None:
        for variant, item in zip(VARIANTS, sample_candidates(73)):
            with self.subTest(variant=variant):
                model, data = build_bottle_s2(self.robot, variant, scenario=item)
                self.assertFalse(BottleUnscrewingTask(model).observe(data).success)
                source = mujoco.MjModel.from_xml_path(str(variant_path(variant)))
                self.assertAlmostEqual(model.geom("body").size[0],
                                       source.geom("body").size[0] * item.body_radius_scale)
                loaded = model.body("bottle").mass[0]
                reset_bottle_s2(model, data)
                self.assertGreater(loaded, model.body("bottle").mass[0])
