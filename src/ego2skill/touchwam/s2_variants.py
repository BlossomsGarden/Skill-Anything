"""Calibrate and verify seeded physical and visual variations of an S2 scene.

The default envelope is a pilot proposal, not a validated acceptance range.
Every expanded envelope still requires independent physics, replay and intent
checks before its episodes may be selected.
"""

from hashlib import sha256
import json

import mujoco
import numpy as np

from ego2skill.tactile.contacts import STAND


HINGES = ("leftArm_hinge", "rightArm_hinge")
DEFAULT_ENVELOPE = dict(friction_relative=0.02, hinge_damping_relative=0.02,
                        hinge_stiffness_torque_fraction=0.02, appearance_relative=0.02,
                        initial_offset_m=0.0002, light_intensity_relative=0.05,
                        light_position_m=0.02, background_rgb_relative=0.05)
_RELATIVE = ("friction_relative", "hinge_damping_relative", "appearance_relative",
             "light_intensity_relative", "background_rgb_relative")
_REFERENCE_SPEED_RAD_S = 1.0


def digest(value: dict) -> str:
    """Return a stable digest of a JSON scenario description."""
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def envelope(value: dict | None = None, *, palm_clearance_m: float = 0.003) -> dict:
    """Validate a proposed variation envelope against units and source clearance.

    Args:
        value: Exact named limits, or ``None`` for the conservative pilot.
        palm_clearance_m: Grip-fitting clearance from the associated recipe.

    Returns:
        Normalized numeric limits; these do not imply successful episodes.

    Raises:
        ValueError: Missing keys, nonfinite bounds or an unsafe initial offset.
    """
    limits = DEFAULT_ENVELOPE if value is None else value
    if not isinstance(limits, dict) or set(limits) != set(DEFAULT_ENVELOPE):
        raise ValueError(f"Expected envelope keys: {sorted(DEFAULT_ENVELOPE)}")
    if (type(palm_clearance_m) not in (float, int)
            or not np.isfinite(palm_clearance_m) or palm_clearance_m <= 0):
        raise ValueError("Expected positive recipe palm clearance")
    result = {}
    for name, number in limits.items():
        if type(number) not in (float, int) or not np.isfinite(number) or number < 0:
            raise ValueError(f"Invalid nonnegative envelope bound: {name}")
        result[name] = float(number)
    if (any(result[name] >= 1 for name in _RELATIVE)
            or result["hinge_stiffness_torque_fraction"] >= 1
            or result["initial_offset_m"] > palm_clearance_m
            or result["light_position_m"] > 0.25):
        raise ValueError("Envelope exceeds positivity, grip-clearance or light-travel limits")
    return result


def _indices(model: mujoco.MjModel) -> tuple[list[int], list[int], int, int]:
    geoms = [index for index in range(model.ngeom)
             if model.body(model.geom_bodyid[index]).name in (*STAND, "bench")
             and model.geom_contype[index] and model.geom_conaffinity[index]]
    hinges = [model.joint(name).id for name in HINGES]
    floor = model.geom("floor").id
    light = model.light("top_light").id
    positional_light = (int(model.light_type[light]) in (
        int(mujoco.mjtLightType.mjLIGHT_POINT), int(mujoco.mjtLightType.mjLIGHT_SPOT))
        if hasattr(model, "light_type") else not model.light_directional[light])
    if (not geoms or any(model.jnt_type[index] != mujoco.mjtJoint.mjJNT_HINGE
                         or not model.jnt_limited[index] for index in hinges)
            or model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE
            or model.geom_bodyid[floor] != 0 or model.geom_contype[floor]
            or model.geom_conaffinity[floor] or model.geom_matid[floor] != -1
            or model.light_bodyid[light] != 0 or not positional_light
            or not model.light_active[light]):
        raise ValueError("Expected bounded stand hinges, visual-only world floor and active positional top light")
    return geoms, hinges, floor, light


def _cameras(model: mujoco.MjModel) -> str:
    arrays = {name: getattr(model, name).tolist() for name in dir(model)
              if name.startswith("cam_") and isinstance(getattr(model, name), np.ndarray)}
    return digest(dict(names=[model.camera(index).name for index in range(model.ncam)],
                       arrays=arrays))


def calibrate(model: mujoco.MjModel) -> dict:
    """Read the compiled physical, light, background and camera baselines.

    Raises:
        ValueError: Required visual elements or positive scale references are absent.
    """
    geoms, hinges, floor, light = _indices(model)
    friction = model.geom_friction[geoms].copy()
    damping = model.dof_damping[model.jnt_dofadr[hinges]].copy()
    stiffness = model.jnt_stiffness[hinges].copy()
    displacement = np.max(np.abs(model.jnt_range[hinges] -
                                 model.qpos_spring[model.jnt_qposadr[hinges], None]), axis=1)
    rgba = model.geom_rgba[geoms].copy()
    floor_rgba = model.geom_rgba[floor].copy()
    diffuse = model.light_diffuse[light].copy()
    specular = model.light_specular[light].copy()
    position = model.light_pos[light].copy()
    for name, values in (("friction", friction), ("hinge damping", damping),
                         ("hinge angular travel", displacement), ("top light diffuse", diffuse)):
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"Cannot calibrate nonpositive {name}: {values.tolist()}")
    if not np.isfinite(stiffness).all() or np.any(stiffness < 0):
        raise ValueError(f"Expected nonnegative hinge stiffness: {stiffness.tolist()}")
    if (not np.isfinite(position).all() or not np.isfinite(specular).all()
            or np.any(specular < 0) or not np.isfinite(rgba).all()
            or not np.isfinite(floor_rgba).all() or np.any(rgba < 0)
            or np.any(rgba > 1) or np.any(floor_rgba < 0)
            or np.any(floor_rgba > 1) or np.any(rgba[:, 3] != 1)
            or floor_rgba[3] != 1):
        raise ValueError("Invalid source light or opaque scene colors")
    return dict(geoms=[model.geom(index).name for index in geoms],
                hinges=list(HINGES), friction=friction.tolist(),
                hinge_damping=damping.tolist(), hinge_stiffness=stiffness.tolist(),
                hinge_max_displacement_rad=displacement.tolist(), rgba=rgba.tolist(),
                floor_rgba=floor_rgba.tolist(), floor_collision=[int(model.geom_contype[floor]),
                                                                  int(model.geom_conaffinity[floor])],
                light_diffuse=diffuse.tolist(), light_specular=specular.tolist(),
                light_pos=position.tolist(), cameras_sha256=_cameras(model),
                texture_assets=int(model.ntex), material_assets=int(model.nmat))


def stiffness_limits(baseline: dict, limits: dict) -> list[float]:
    """Bound added spring torque by a fraction of damping torque at 1 rad/s."""
    damping = np.asarray(baseline["hinge_damping"], dtype=float)
    travel = np.asarray(baseline["hinge_max_displacement_rad"], dtype=float)
    if (damping.shape != (2,) or travel.shape != (2,)
            or not np.isfinite(damping).all() or not np.isfinite(travel).all()
            or np.any(damping <= 0) or np.any(travel <= 0)):
        raise ValueError("Invalid calibrated hinge damping or angular travel")
    return (limits["hinge_stiffness_torque_fraction"] * damping
            * _REFERENCE_SPEED_RAD_S / travel).tolist()


def sample(seed: int, index: int, limits: dict | None = None,
           baseline: dict | None = None) -> dict:
    """Draw a reproducible candidate with additive zero-baseline spring stiffness."""
    if type(seed) is not int or not 0 <= seed < 2**32 or type(index) is not int or index < 0:
        raise ValueError("Expected a uint32 seed and nonnegative case index")
    bounds = envelope(limits)
    if baseline is None:
        raise ValueError("Stiffness sampling requires compiled scene calibration")
    caps = np.asarray(stiffness_limits(baseline, bounds))
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    offset = rng.uniform(-bounds["initial_offset_m"], bounds["initial_offset_m"], 3)
    friction = rng.uniform(1 - bounds["friction_relative"], 1 + bounds["friction_relative"])
    hinge_damping = rng.uniform(1 - bounds["hinge_damping_relative"],
                                1 + bounds["hinge_damping_relative"])
    spring_fraction = rng.random(2)
    delta = spring_fraction * caps
    appearance = rng.uniform(1 - bounds["appearance_relative"],
                             1 + bounds["appearance_relative"])
    visual = np.random.default_rng(np.random.SeedSequence([seed, index, 1]))
    return dict(seed=seed, index=index, envelope=bounds,
                initial_offset_m=offset.tolist(), friction_scale=float(friction),
                hinge_damping_scale=float(hinge_damping),
                hinge_stiffness_delta_n_m_rad=delta.tolist(),
                appearance_scale=float(appearance),
                light_intensity_scale=float(visual.uniform(
                    1 - bounds["light_intensity_relative"], 1 + bounds["light_intensity_relative"])),
                light_offset_m=visual.uniform(-bounds["light_position_m"],
                                               bounds["light_position_m"], 3).tolist(),
                background_rgb_scale=visual.uniform(1 - bounds["background_rgb_relative"],
                                                    1 + bounds["background_rgb_relative"], 3).tolist())


def _expected(baseline: dict, variant: dict) -> dict:
    return dict(friction=np.asarray(baseline["friction"]) * variant["friction_scale"],
                damping=np.asarray(baseline["hinge_damping"]) * variant["hinge_damping_scale"],
                stiffness=np.asarray(baseline["hinge_stiffness"]) +
                np.asarray(variant["hinge_stiffness_delta_n_m_rad"]),
                rgba=np.column_stack((np.minimum(1, np.asarray(baseline["rgba"])[:, :3]
                                                * variant["appearance_scale"]),
                                      np.asarray(baseline["rgba"])[:, 3])),
                floor_rgba=np.r_[np.minimum(1, np.asarray(baseline["floor_rgba"])[:3]
                                            * variant["background_rgb_scale"]),
                                      baseline["floor_rgba"][3]],
                light_diffuse=np.asarray(baseline["light_diffuse"]) * variant["light_intensity_scale"],
                light_specular=np.asarray(baseline["light_specular"]) * variant["light_intensity_scale"],
                light_pos=np.asarray(baseline["light_pos"]) + variant["light_offset_m"])


def apply(model: mujoco.MjModel, variant: dict, baseline: dict) -> None:
    """Apply a sampled candidate to a fresh compiled model, preserving cameras."""
    if calibrate(model) != baseline or variant != sample(
            variant["seed"], variant["index"], variant["envelope"], baseline):
        raise ValueError("Scenario baseline or seeded sample differs")
    geoms, hinges, floor, light = _indices(model)
    expected = _expected(baseline, variant)
    model.geom_friction[geoms] = expected["friction"]
    model.dof_damping[model.jnt_dofadr[hinges]] = expected["damping"]
    model.jnt_stiffness[hinges] = expected["stiffness"]
    model.geom_rgba[geoms] = expected["rgba"]
    model.geom_rgba[floor] = expected["floor_rgba"]
    model.light_diffuse[light] = expected["light_diffuse"]
    model.light_specular[light] = expected["light_specular"]
    model.light_pos[light] = expected["light_pos"]
    verify(model, variant, baseline)


def verify(model: mujoco.MjModel, variant: dict, baseline: dict) -> None:
    """Check a saved scene against its exact sample and camera calibration."""
    if variant != sample(variant["seed"], variant["index"], variant["envelope"], baseline):
        raise ValueError("Varied scene sample does not match its seed")
    geoms, hinges, floor, light = _indices(model)
    if (baseline["geoms"] != [model.geom(index).name for index in geoms]
            or baseline["hinges"] != list(HINGES)
            or baseline["floor_collision"] != [int(model.geom_contype[floor]),
                                               int(model.geom_conaffinity[floor])]
            or _cameras(model) != baseline["cameras_sha256"]):
        raise ValueError("Varied scene identity, floor collision or camera calibration differs")
    expected = _expected(baseline, variant)
    arrays = dict(friction=model.geom_friction[geoms],
                  damping=model.dof_damping[model.jnt_dofadr[hinges]],
                  stiffness=model.jnt_stiffness[hinges], rgba=model.geom_rgba[geoms],
                  floor_rgba=model.geom_rgba[floor], light_diffuse=model.light_diffuse[light],
                  light_specular=model.light_specular[light], light_pos=model.light_pos[light])
    for name, actual in arrays.items():
        if not np.allclose(actual, expected[name], rtol=0, atol=1e-7):
            raise ValueError(f"Saved scene differs from calibrated {name} variation")


def initial_state(model: mujoco.MjModel, initial: np.ndarray, variant: dict) -> np.ndarray:
    """Offset the scene free-joint qpos and reject invalid initial collisions."""
    offset = np.asarray(variant["initial_offset_m"], dtype=float)
    bound = envelope(variant["envelope"])["initial_offset_m"]
    if (initial.shape != (model.nq,) or not np.isfinite(initial).all()
            or offset.shape != (3,) or not np.isfinite(offset).all()
            or np.any(np.abs(offset) > bound)):
        raise ValueError("Invalid initial stand offset")
    changed = initial.copy()
    address = int(model.joint("rightRail_free").qposadr[0])
    changed[address:address + 3] += offset
    data = mujoco.MjData(model)
    data.qpos[:] = changed
    mujoco.mj_forward(model, data)
    if data.warning.number.any() or any(contact.dist < -0.005 for contact in data.contact):
        raise ValueError("Varied initial state has an integration warning or deep overlap")
    return changed
