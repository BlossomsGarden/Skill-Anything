"""Differentiable JAX forward kinematics for the fixed-base S2 robot.

Extract static hinge chains from a compiled MuJoCo model, then evaluate them
with JAX without stepping physics or reading mutable MuJoCo data. Free scene
bodies are intentionally excluded. ``verify_body`` compares the result with
MuJoCo on a supplied full 72-coordinate scene state.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ego2skill.touchwam.s2_actions import JOINT_NAMES
from .s2_data import joints_from_qpos


@dataclass(frozen=True)
class Hinge:
    """One local MuJoCo hinge and its position in the 58-joint input."""

    index: int
    position: tuple[float, float, float]
    axis: tuple[float, float, float]
    reference: float


@dataclass(frozen=True)
class Segment:
    """A fixed parent-to-body pose and its ordered local hinges."""

    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]
    hinges: tuple[Hinge, ...]


@dataclass(frozen=True)
class BodyChain:
    """Immutable world-to-body S2 chain extracted from a compiled scene.

    Attributes:
        body_name: Named target body on the fixed robot, excluding free objects.
        segments: Parent-to-child transforms, ordered from world to target.
    """

    body_name: str
    segments: tuple[Segment, ...]


def from_mujoco(model: object, layout: dict, body_name: str) -> BodyChain:
    """Extract an S2 robot body chain using MuJoCo's local transform arrays.

    Args:
        model: Compiled fixed-base S2 MuJoCo scene with 72 qpos and 58 drives.
        layout: Its ``layout.json`` contract in S2 policy joint order.
        body_name: Named robot body to evaluate, such as ``left_hand_C_MC``.

    Returns:
        Static transforms and mapped one-degree hinges for JAX evaluation.

    Raises:
        ValueError: The model/layout is incompatible or the path contains a
            free, ball, slide, or uncontrolled joint.
    """
    import mujoco

    if model.nq != 72 or model.nu != 58:
        raise ValueError("Expected a 72-qpos S2 scene with 58 robot drives")
    joints_from_qpos(np.zeros(72), layout)
    names = tuple(layout["active"])
    addresses = tuple(layout["qpos_indices"])
    actuators = np.asarray(layout.get("control_indices"))
    if (actuators.shape != (58,) or actuators.dtype.kind not in "iu"
            or len(set(actuators.tolist())) != 58 or np.any(actuators < 0)
            or np.any(actuators >= model.nu)):
        raise ValueError("Expected 58 distinct S2 actuator indices")
    for name, address, actuator in zip(names, addresses, actuators, strict=True):
        joint = model.joint(name)
        if (joint.type != mujoco.mjtJoint.mjJNT_HINGE
                or int(model.jnt_qposadr[joint.id]) != address
                or int(model.actuator_trnid[actuator, 0]) != joint.id):
            raise ValueError(f"S2 layout does not match compiled hinge: {name}")
    by_joint = {model.joint(name).id: index for index, name in enumerate(JOINT_NAMES)}
    site = None
    try:
        body = model.body(body_name).id
    except KeyError:
        try:
            site = model.site(body_name)
        except KeyError as error:
            raise ValueError(f"Unknown S2 body/site: {body_name}") from error
        body = int(model.site_bodyid[site.id])
    if body == 0:
        raise ValueError("Expected a robot body below world")
    segments = []
    while body:
        hinges = []
        first = int(model.body_jntadr[body])
        for joint in range(first, first + int(model.body_jntnum[body])):
            if joint not in by_joint or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"Body {body_name} is not on a controlled fixed-base hinge chain")
            hinges.append(Hinge(by_joint[joint], tuple(map(float, model.jnt_pos[joint])),
                                tuple(map(float, model.jnt_axis[joint])),
                                float(model.qpos0[model.jnt_qposadr[joint]])))
        segments.append(Segment(tuple(map(float, model.body_pos[body])),
                                tuple(map(float, model.body_quat[body])), tuple(hinges)))
        body = int(model.body_parentid[body])
    segments.reverse()
    if site is not None:
        segments.append(Segment(tuple(map(float, model.site_pos[site.id])),
                                tuple(map(float, model.site_quat[site.id])), ()))
    return BodyChain(body_name, tuple(segments))


def _multiply(left: jax.Array, right: jax.Array) -> jax.Array:
    scalar = left[..., :1] * right[..., :1] - jnp.sum(left[..., 1:] * right[..., 1:], axis=-1, keepdims=True)
    vector = (left[..., :1] * right[..., 1:] + right[..., :1] * left[..., 1:]
              + jnp.cross(left[..., 1:], right[..., 1:]))
    return jnp.concatenate((scalar, vector), axis=-1)


def _rotate(quaternion: jax.Array, vector: jax.Array) -> jax.Array:
    imaginary = quaternion[..., 1:]
    cross = 2.0 * jnp.cross(imaginary, vector)
    return vector + quaternion[..., :1] * cross + jnp.cross(imaginary, cross)


def forward(chain: BodyChain, joints: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Evaluate world position and orientation of an S2 robot body.

    Args:
        chain: Static chain returned by ``from_mujoco``; close over it when JIT compiling.
        joints: Robot joint angles in policy order, radians ``[...,58]``.

    Returns:
        Position ``[...,3]`` in meters and unit quaternion ``[...,4]`` in
        MuJoCo scalar-first order. Gradients flow through joint angles.

    Raises:
        ValueError: The joint tensor has an incompatible shape.
    """
    angles = jnp.asarray(joints)
    if angles.ndim < 1 or angles.shape[-1] != 58:
        raise ValueError("Expected S2 joint angles [...,58]")
    position = jnp.zeros((*angles.shape[:-1], 3), dtype=angles.dtype)
    quaternion = jnp.broadcast_to(jnp.asarray([1., 0., 0., 0.], dtype=angles.dtype),
                                  (*angles.shape[:-1], 4))
    for segment in chain.segments:
        offset = jnp.asarray(segment.position, dtype=angles.dtype)
        position = position + _rotate(quaternion, offset)
        quaternion = _multiply(quaternion, jnp.asarray(segment.quaternion, dtype=angles.dtype))
        for hinge in segment.hinges:
            pivot = jnp.asarray(hinge.position, dtype=angles.dtype)
            axis = jnp.asarray(hinge.axis, dtype=angles.dtype)
            half = (angles[..., hinge.index] - hinge.reference) / 2
            rotation = jnp.concatenate((jnp.cos(half)[..., None],
                                        jnp.sin(half)[..., None] * axis), axis=-1)
            position = position + _rotate(quaternion, pivot)
            quaternion = _multiply(quaternion, rotation)
            position = position - _rotate(quaternion, pivot)
    return position, quaternion


def verify_body(model: object, layout: dict, body_name: str, qpos: np.ndarray,
                tolerance: float = 2e-4) -> dict[str, float]:
    """Compare JAX body FK against MuJoCo at one complete scene state.

    Args:
        model: Same compiled S2 scene used to extract the body chain.
        layout: Matching 58-joint policy layout.
        body_name: Fixed-base robot body to compare.
        qpos: Finite full scene state, shape ``[72]``, including free objects.
        tolerance: Maximum position and quaternion-component error allowed.

    Returns:
        Maximum absolute position error in meters and sign-invariant
        quaternion-component error. Raises if either exceeds the tolerance.

    Raises:
        ValueError: Invalid inputs or a mismatch between JAX and MuJoCo FK.
    """
    import mujoco

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Expected a positive finite FK tolerance")
    state = np.asarray(qpos)
    if state.shape != (72,) or not np.isfinite(state).all():
        raise ValueError("Expected finite full S2 scene state [72]")
    chain = from_mujoco(model, layout, body_name)
    predicted_position, predicted_quaternion = forward(chain, joints_from_qpos(state, layout))
    data = mujoco.MjData(model)
    data.qpos[:] = state
    mujoco.mj_forward(model, data)
    try:
        target = data.body(body_name)
        reference_quaternion = target.xquat
    except KeyError:
        target = data.site(body_name)
        reference_quaternion = np.empty(4)
        mujoco.mju_mat2Quat(reference_quaternion, target.xmat.reshape(9))
    position_error = float(np.max(np.abs(np.asarray(predicted_position) - target.xpos)))
    predicted = np.asarray(predicted_quaternion)
    quaternion_error = float(min(np.max(np.abs(predicted - reference_quaternion)),
                                 np.max(np.abs(predicted + reference_quaternion))))
    if position_error > tolerance or quaternion_error > tolerance:
        raise ValueError(f"S2 FK mismatch for {body_name}: {position_error=}, {quaternion_error=}")
    return dict(position_error_m=position_error, quaternion_error=quaternion_error)
