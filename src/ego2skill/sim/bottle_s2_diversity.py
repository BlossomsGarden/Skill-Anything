"""Seeded, stratified scenario inputs for the S2 bottle composition and reset."""

from math import pi

import numpy as np

from .bottle_randomization import (
    BODY_ALPHA_LIMITS,
    BODY_HEIGHT_SCALE_LIMITS,
    BODY_RADIUS_SCALE_LIMITS,
    CAP_FRICTION_LIMITS,
    TABLE_COLOR_LIMITS,
    TABLE_HEIGHT_LIMITS_M,
    TABLE_TEXTURES,
    WATER_FILL_LIMITS,
    XY_LIMITS_M,
    _sample_color,
)
from .bottle_s2 import BottleS2Scenario


def _strata(rng: np.random.Generator, count: int, limits: tuple[float, float]) -> list[float]:
    """Jitter once inside each equal-width interval and independently shuffle."""
    lower, upper = limits
    fractions = (rng.permutation(count) + rng.random(count)) / count
    return (lower + fractions * (upper - lower)).tolist()


def sample_candidates(seed: int, count: int = 99) -> tuple[BottleS2Scenario, ...]:
    """Draw independent Latin hypercube columns for geometry, pose and physics.

    Args:
        seed: Nonnegative integer. Appearance uses a separate random stream.
        count: Positive number of randomized candidates, excluding the reference.

    Returns:
        Immutable scenarios in reproducible draw order. Prepend a default
        `BottleS2Scenario()` for the authored reference. Pass each scenario to
        `build_bottle_s2(..., scenario=item)` to compile its shape before IK.
        The caller owns reset, reachability and action acceptance checks.

    Raises:
        ValueError: Seed or count is outside its integer domain.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    physical_seed, visual_seed = np.random.SeedSequence(seed).spawn(2)
    physical = np.random.default_rng(physical_seed)
    visual = np.random.default_rng(visual_seed)
    offsets_x, offsets_y = (
        _strata(physical, count, (-limit, limit)) for limit in XY_LIMITS_M
    )
    yaw = _strata(physical, count, (-pi, pi))
    fill = _strata(physical, count, WATER_FILL_LIMITS)
    heights = _strata(physical, count, BODY_HEIGHT_SCALE_LIMITS)
    radii = _strata(physical, count, BODY_RADIUS_SCALE_LIMITS)
    table_heights = _strata(physical, count, TABLE_HEIGHT_LIMITS_M)
    table_friction = _strata(physical, count, CAP_FRICTION_LIMITS)
    bottle_friction = _strata(physical, count, CAP_FRICTION_LIMITS)
    cap_friction = _strata(physical, count, CAP_FRICTION_LIMITS)
    thread_friction = _strata(physical, count, CAP_FRICTION_LIMITS)
    table_rgb = [_strata(visual, count, TABLE_COLOR_LIMITS) for _ in range(3)]
    opacity = _strata(visual, count, BODY_ALPHA_LIMITS)
    textures = (visual.permutation(count) + 1) % len(TABLE_TEXTURES)
    return tuple(
        BottleS2Scenario(
            xy_m=(offsets_x[index], offsets_y[index]),
            yaw_rad=yaw[index],
            water_fill_fraction=fill[index],
            body_height_scale=heights[index],
            body_radius_scale=radii[index],
            table_height_m=table_heights[index],
            table_friction_scale=table_friction[index],
            bottle_friction_scale=bottle_friction[index],
            cap_friction_scale=cap_friction[index],
            thread_friction_scale=thread_friction[index],
            table_texture=TABLE_TEXTURES[textures[index]],
            table_color_rgba=(*(channel[index] for channel in table_rgb), 1.0),
            body_color_rgba=_sample_color(visual, (0.15, 0.5), (0.65, 0.9), opacity[index]),
            label_color_rgba=_sample_color(visual, (0.25, 0.75), (0.35, 0.8), 1.0),
            cap_color_rgba=_sample_color(visual, (0.45, 0.9), (0.5, 0.95), 1.0),
        )
        for index in range(count)
    )
