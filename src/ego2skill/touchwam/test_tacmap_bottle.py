"""Focused geometry and diagnostic checks for passive bottle tactile targets."""

import mujoco
import numpy as np
import pytest

from ego2skill.touchwam.tacmap import (
    Tacmap,
    _Pad,
    _box_depth,
    _capsule_depth,
    _cylinder_depth,
    _target_geoms,
)


def test_ray_exit_depths_for_box_cylinder_and_capsule() -> None:
    """Inside points exit along the ray; outside points never create pixels."""
    directions = np.tile([1.0, 0.0, 0.0], (3, 1))
    points = np.array([[0.004, 0, 0], [0, 0, 0], [0.02, 0, 0]])
    assert _box_depth(points, directions, np.array([0.005, 0.005, 0.005])) == pytest.approx(
        [0.001, 0.005, 0]
    )
    assert _cylinder_depth(points, directions, np.array([0.005, 0.003, 0])) == pytest.approx(
        [0.001, 0.005, 0]
    )
    assert _capsule_depth(points, directions, np.array([0.005, 0.002, 0])) == pytest.approx(
        [0.001, 0.005, 0]
    )


def test_cylinder_caps_and_capsule_hemisphere() -> None:
    """Axial exits and curved end caps honor the 15 mm depth filter."""
    axial = np.array([[0, 0, 0.002], [0, 0, 0.014], [0, 0, 0.03]])
    direction = np.tile([0.0, 0.0, 1.0], (3, 1))
    assert _cylinder_depth(axial, direction, np.array([0.005, 0.005, 0])) == pytest.approx(
        [0.003, 0, 0]
    )
    assert _capsule_depth(axial, direction, np.array([0.005, 0.002, 0])) == pytest.approx(
        [0.005, 0, 0]
    )
    hemisphere = _capsule_depth(
        np.array([[0, 0, 0.004]]), np.array([[1.0, 0, 0]]),
        np.array([0.005, 0.002, 0]),
    )
    assert hemisphere[0] == pytest.approx(np.sqrt(0.005 ** 2 - 0.002 ** 2))


def _scene(*, bottle_shape: str = "cylinder") -> mujoco.MjModel:
    """Compile small movable targets and a separate legacy stand box."""
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <worldbody>
        <body name="rightRail" pos="2 0 0">
          <geom name="stand" type="box" size="0.005 0.005 0.005"/>
        </body>
        <body name="bottle">
          <freejoint name="bottle_free"/>
          <geom name="bottle_shape" type="{bottle_shape}" size="0.005 0.003"/>
          <body name="bottle_child">
            <geom name="thread" type="capsule" size="0.001 0.002" pos="0 0 0.02"/>
          </body>
        </body>
        <body name="cap" pos="1 0 0">
          <freejoint name="cap_free"/>
          <geom name="cap_wall" type="box" size="0.005 0.005 0.005"/>
          <geom name="cap_visual" type="sphere" size="0.005" contype="0" conaffinity="0"/>
        </body>
        <body name="finger">
          <geom type="sphere" size="0.001" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
    </mujoco>
    """)


def test_selects_only_collidable_stand_and_bottle_subtrees() -> None:
    """Passive object children contribute, while visual-only geoms do not."""
    model = _scene()
    names = {model.geom(geom).name for geom in _target_geoms(model)}
    assert names == {"stand", "bottle_shape", "thread", "cap_wall"}


def test_rejects_unsupported_collidable_bottle_shape() -> None:
    """An unsupported target shape fails before producing blank contact maps."""
    with pytest.raises(ValueError, match="Unsupported tactile target geom bottle_shape"):
        _target_geoms(_scene(bottle_shape="sphere"))
    model = _scene()
    model.geom_type[model.geom("bottle_shape").id] = mujoco.mjtGeom.mjGEOM_MESH
    with pytest.raises(ValueError, match="Unsupported tactile target geom bottle_shape"):
        _target_geoms(model)


def test_per_finger_diagnostics_follow_moving_bottle() -> None:
    """Each map and diagnostic reports the same bottle cylinder overlap."""
    model = _scene()
    data = mujoco.MjData(model)
    data.qpos[model.joint("bottle_free").qposadr] = 0.1
    mujoco.mj_forward(model, data)
    points = np.tile([0.104, 0.0, 0.0], (240 * 240, 1))
    directions = np.tile([1.0, 0.0, 0.0], (240 * 240, 1))
    pad = _Pad(model.body("finger").id, points, directions,
               np.array([0.104, 0, 0]), 0.0)
    renderer = Tacmap.__new__(Tacmap)
    renderer.model = model
    renderer._pads = [pad] * 10
    renderer._targets = _target_geoms(model)

    maps, diagnostics = renderer.sample_with_diagnostics(data)
    assert maps.shape == (10, 240, 240)
    assert maps.dtype == np.uint8
    assert np.all(maps > 0)
    assert [(item.side, item.finger) for item in diagnostics] == [
        (side, finger) for side in ("left", "right")
        for finger in ("thumb", "index", "middle", "ring", "pinky")
    ]
    assert all(item.active_geoms == ("bottle_shape",) for item in diagnostics)
    assert all(item.overlapping_grid_points == 240 * 240 for item in diagnostics)
    assert all(item.valid_depth_points == 240 * 240 for item in diagnostics)
    assert all(item.max_raw_depth_m == pytest.approx(0.001) for item in diagnostics)
    assert all(item.nonzero_pixels == 240 * 240 for item in diagnostics)


def test_stand_box_still_renders() -> None:
    """The existing box-only stand path remains available through sample."""
    model = _scene()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pad = _Pad(
        model.body("finger").id,
        np.tile([2.004, 0, 0], (240 * 240, 1)),
        np.tile([1.0, 0, 0], (240 * 240, 1)),
        np.array([2.004, 0, 0]), 0.0,
    )
    renderer = Tacmap.__new__(Tacmap)
    renderer.model = model
    renderer._pads = [pad] * 10
    renderer._targets = _target_geoms(model)
    maps = renderer.sample(data)
    assert maps.shape == (10, 240, 240)
    assert np.all(maps > 0)
