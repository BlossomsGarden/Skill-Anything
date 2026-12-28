"""Contracts for seeded bottle and cap appearance in episode resets."""

from dataclasses import replace
import unittest

import mujoco
import numpy as np

from ego2skill.sim.bottle import load_variant
from ego2skill.sim.bottle_randomization import (
    EpisodeSample,
    VARIANTS,
    load_body_geometry,
    reset_episode,
    sample_episode,
)


VISUAL_GEOMS = {
    "body_color_rgba": "shell",
    "label_color_rgba": "sleeve",
    "cap_color_rgba": "lid",
}


class BottleAppearanceRandomizationTest(unittest.TestCase):
    """Check appearance sampling and visual-only model changes."""

    def test_seeded_samples_are_reproducible_and_bounded(self) -> None:
        first_rng = np.random.default_rng(37)
        second_rng = np.random.default_rng(37)
        different_rng = np.random.default_rng(38)
        first = [sample_episode(first_rng) for _ in range(8)]
        second = [sample_episode(second_rng) for _ in range(8)]
        self.assertEqual(first, second)
        self.assertNotEqual(first, [sample_episode(different_rng) for _ in range(8)])
        for sample in first:
            for field in VISUAL_GEOMS:
                with self.subTest(variant=sample.variant, field=field):
                    color = getattr(sample, field)
                    self.assertIsNotNone(color)
                    self.assertEqual(len(color), 4)
                    self.assertTrue(all(
                        np.isfinite(component) and 0 <= component <= 1
                        for component in color[:3]
                    ))
                    if field == "body_color_rgba":
                        self.assertAlmostEqual(color[3], 0.72)
                    else:
                        self.assertEqual(color[3], 1.0)

        model, data = load_variant(first[0].variant)
        reset_episode(model, data, first[0])
        for field, name in VISUAL_GEOMS.items():
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            np.testing.assert_allclose(model.geom_rgba[geom_id], getattr(first[0], field))

    def test_invalid_visual_colors_are_rejected_before_model_changes(self) -> None:
        model, data = load_variant("slim")
        baseline = model.geom_rgba.copy()
        sample = EpisodeSample(variant="slim", xy_m=(0.0, 0.0), yaw_rad=0.0)
        invalid_colors = (
            (0.1, 0.2, 0.3),
            (-0.01, 0.2, 0.3, 1.0),
            (1.01, 0.2, 0.3, 1.0),
            (float("nan"), 0.2, 0.3, 1.0),
            (0.1, float("inf"), 0.3, 1.0),
        )
        for field in VISUAL_GEOMS:
            for color in invalid_colors:
                with self.subTest(field=field, color=color):
                    with self.assertRaises(ValueError):
                        reset_episode(model, data, replace(sample, **{field: color}))
                    np.testing.assert_array_equal(model.geom_rgba, baseline)

        for alpha in (0.54, 1.01, float("nan")):
            with self.subTest(field="body_color_rgba", alpha=alpha):
                with self.assertRaises(ValueError):
                    reset_episode(model, data, replace(sample, body_color_rgba=(0.1, 0.2, 0.3, alpha)))
                np.testing.assert_array_equal(model.geom_rgba, baseline)
        for field in ("label_color_rgba", "cap_color_rgba"):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    reset_episode(model, data, replace(sample, **{field: (0.1, 0.2, 0.3, 0.99)}))
                np.testing.assert_array_equal(model.geom_rgba, baseline)

        boundary = replace(
            sample, body_color_rgba=(0.0, 1.0, 0.5, 0.55),
            label_color_rgba=(1.0, 0.0, 0.5, 1.0),
            cap_color_rgba=(0.5, 1.0, 0.0, 1.0),
        )
        reset_episode(model, data, boundary)

    def test_reset_changes_only_visual_geoms_and_restores_defaults(self) -> None:
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                model, data = load_variant(variant)
                visual_ids = {
                    field: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                    for field, name in VISUAL_GEOMS.items()
                }
                self.assertTrue(all(geom_id >= 0 for geom_id in visual_ids.values()))
                baseline_rgba = model.geom_rgba.copy()
                baseline_contype = model.geom_contype.copy()
                baseline_conaffinity = model.geom_conaffinity.copy()
                baseline_friction = model.geom_friction.copy()
                baseline_mass = model.body_mass.copy()
                baseline_inertia = model.body_inertia.copy()
                baseline_ipos = model.body_ipos.copy()
                sample = EpisodeSample(
                    variant=variant, xy_m=(0.0, 0.0), yaw_rad=0.0,
                    body_color_rgba=(0.25, 0.5, 0.75, 0.8),
                    label_color_rgba=(0.9, 0.3, 0.1, 1.0),
                    cap_color_rgba=(0.1, 0.7, 0.4, 1.0),
                )
                reset_episode(model, data, sample)
                for field, geom_id in visual_ids.items():
                    np.testing.assert_allclose(model.geom_rgba[geom_id], getattr(sample, field))
                other_ids = sorted(set(range(model.ngeom)) - set(visual_ids.values()))
                np.testing.assert_array_equal(model.geom_rgba[other_ids], baseline_rgba[other_ids])
                np.testing.assert_array_equal(model.geom_contype, baseline_contype)
                np.testing.assert_array_equal(model.geom_conaffinity, baseline_conaffinity)
                np.testing.assert_array_equal(model.geom_friction, baseline_friction)
                np.testing.assert_allclose(model.body_mass, baseline_mass)
                np.testing.assert_allclose(model.body_inertia, baseline_inertia)
                np.testing.assert_allclose(model.body_ipos, baseline_ipos)

                changed = replace(
                    sample, body_color_rgba=(0.8, 0.2, 0.1, 0.55),
                    label_color_rgba=(0.2, 0.8, 0.4, 1.0),
                    cap_color_rgba=(0.7, 0.1, 0.9, 1.0),
                )
                reset_episode(model, data, changed)
                for field, geom_id in visual_ids.items():
                    np.testing.assert_allclose(model.geom_rgba[geom_id], getattr(changed, field))

                defaults = EpisodeSample(variant=variant, xy_m=(0.0, 0.0), yaw_rad=0.0)
                self.assertTrue(all(getattr(defaults, field) is None for field in VISUAL_GEOMS))
                reset_episode(model, data, defaults)
                np.testing.assert_array_equal(model.geom_rgba, baseline_rgba)
                np.testing.assert_array_equal(model.geom_contype, baseline_contype)
                np.testing.assert_array_equal(model.geom_conaffinity, baseline_conaffinity)
                np.testing.assert_allclose(model.body_mass, baseline_mass)

    def test_body_shape_preserves_cap_fit_and_couples_water_inertia(self) -> None:
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                source, _ = load_variant(variant)
                sample = EpisodeSample(
                    variant=variant, xy_m=(0.0, 0.0), yaw_rad=0.0,
                    body_height_scale=1.12, body_radius_scale=0.88,
                    water_fill_fraction=0.5,
                )
                model, data = load_body_geometry(sample)
                bottle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bottle")
                body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "body")
                neck_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "neck_0")
                cap_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cap_free")
                source_body_top = source.geom_pos[body_id, 2] + source.geom_size[body_id, 1]
                np.testing.assert_allclose(model.geom_size[body_id, 0], source.geom_size[body_id, 0] * 0.88)
                np.testing.assert_allclose(model.geom_size[body_id, 1], source.geom_size[body_id, 1] * 1.12)
                np.testing.assert_allclose(model.geom_pos[neck_id, 2] - source.geom_pos[neck_id, 2], source_body_top * 0.12)
                np.testing.assert_allclose(
                    model.qpos0[model.jnt_qposadr[cap_joint] + 2]
                    - source.qpos0[source.jnt_qposadr[cap_joint] + 2],
                    source_body_top * 0.12,
                )
                reset_episode(model, data, sample)
                expected_dry = source.body_mass[bottle_id] * 0.88**2 * 1.12
                self.assertGreater(model.body_mass[bottle_id], expected_dry)
                self.assertTrue(np.all(model.body_inertia[bottle_id] > 0))
                first_mass = model.body_mass[bottle_id]
                first_inertia = model.body_inertia[bottle_id].copy()
                reset_episode(model, data, sample)
                self.assertEqual(model.body_mass[bottle_id], first_mass)
                np.testing.assert_allclose(model.body_inertia[bottle_id], first_inertia)
                empty = replace(sample, water_fill_fraction=0.0)
                reset_episode(model, data, empty)
                np.testing.assert_allclose(model.body_mass[bottle_id], expected_dry)

    def test_scaled_sample_requires_compiled_matching_shape(self) -> None:
        sample = EpisodeSample(
            variant="slim", xy_m=(0.0, 0.0), yaw_rad=0.0,
            body_height_scale=1.1, body_radius_scale=1.1,
        )
        model, data = load_variant("slim")
        with self.assertRaisesRegex(ValueError, "load_body_geometry"):
            reset_episode(model, data, sample)
        for invalid in (0.5, float("nan"), float("inf")):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    load_body_geometry(replace(sample, body_radius_scale=invalid))


if __name__ == "__main__":
    unittest.main()
