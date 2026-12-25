"""Fit a fixed dual-iiwa base and continuous arm IK from a standard URDF."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


HAND_LINKS = ("left_hand_C_MC", "multi_right_hand_C_MC")
ARM_JOINTS = (tuple(f"A{index}" for index in range(1, 8)),
              tuple(f"multi_A{index}" for index in range(1, 8)))


@dataclass(frozen=True)
class Joint:
    """One URDF transform, with optional revolute axis and limits."""

    name: str
    origin_xyz: np.ndarray
    origin_rotation: Rotation
    axis: np.ndarray | None
    lower: float = 0.0
    upper: float = 0.0
    velocity: float = 0.0


def _vector(value: str | None, default: str) -> np.ndarray:
    return np.fromstring(value if value is not None else default, sep=" ", dtype=float)


def _chains(urdf: Path) -> tuple[tuple[Joint, ...], tuple[Joint, ...]]:
    root = ET.parse(urdf).getroot()
    parents = {}
    for element in root.findall("joint"):
        child = element.find("child")
        if child is None or child.get("link") in parents:
            raise ValueError("URDF must have one parent joint per link")
        parents[child.get("link")] = element
    chains = []
    for hand_link, expected_names in zip(HAND_LINKS, ARM_JOINTS):
        elements = []
        link = hand_link
        while link != "link_0":
            if link not in parents:
                raise ValueError(f"No kinematic path from link_0 to {hand_link}")
            element = parents[link]
            elements.append(element)
            link = element.find("parent").get("link")
        joints = []
        for element in reversed(elements):
            origin = element.find("origin")
            xyz = _vector(origin.get("xyz") if origin is not None else None, "0 0 0")
            rpy = _vector(origin.get("rpy") if origin is not None else None, "0 0 0")
            if xyz.shape != (3,) or rpy.shape != (3,):
                raise ValueError(f"Malformed URDF origin: {element.get('name')}")
            kind = element.get("type")
            if kind == "fixed":
                joints.append(Joint(element.get("name"), xyz, Rotation.from_euler("xyz", rpy), None))
                continue
            if kind != "revolute":
                raise ValueError(f"Unsupported arm joint: {element.get('name')} ({kind})")
            axis_element = element.find("axis")
            limit = element.find("limit")
            if axis_element is None or limit is None:
                raise ValueError(f"Missing axis or limit: {element.get('name')}")
            axis = _vector(axis_element.get("xyz"), "1 0 0")
            if axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1, atol=1e-6):
                raise ValueError(f"Invalid unit axis: {element.get('name')}")
            joints.append(Joint(element.get("name"), xyz, Rotation.from_euler("xyz", rpy), axis,
                                float(limit.get("lower")), float(limit.get("upper")),
                                float(limit.get("velocity"))))
        moving = tuple(joint for joint in joints if joint.axis is not None)
        if tuple(joint.name for joint in moving) != expected_names:
            raise ValueError(f"Unexpected joint order for {hand_link}")
        if any(joint.lower >= joint.upper or joint.velocity <= 0 for joint in moving):
            raise ValueError(f"Invalid URDF arm limits for {hand_link}")
        chains.append(tuple(joints))
    return tuple(chains)


def _forward(chain: tuple[Joint, ...], arm_q: np.ndarray) -> tuple[np.ndarray, Rotation, np.ndarray]:
    position = np.zeros(3)
    rotation = Rotation.identity()
    axes = []
    origins = []
    moving_index = 0
    for joint in chain:
        position = position + rotation.apply(joint.origin_xyz)
        rotation = rotation * joint.origin_rotation
        if joint.axis is not None:
            origins.append(position.copy())
            axes.append(rotation.apply(joint.axis))
            rotation = rotation * Rotation.from_rotvec(joint.axis * arm_q[moving_index])
            moving_index += 1
    axes = np.asarray(axes)
    origins = np.asarray(origins)
    linear_jacobian = np.cross(axes, position - origins)
    jacobian = np.concatenate((linear_jacobian.T, axes.T), axis=0)
    return position, rotation, jacobian


def _arm_points(chain: tuple[Joint, ...], arm_q: np.ndarray,
                base_position: np.ndarray, base_rotation: Rotation) -> np.ndarray:
    position = np.zeros(3)
    rotation = Rotation.identity()
    points = []
    moving_index = 0
    for joint in chain:
        position = position + rotation.apply(joint.origin_xyz)
        rotation = rotation * joint.origin_rotation
        if joint.axis is not None:
            points.append(position.copy())
            rotation = rotation * Rotation.from_rotvec(joint.axis * arm_q[moving_index])
            moving_index += 1
    points.append(position.copy())
    endpoints = np.asarray(points)
    segments = endpoints[:-1, None, :] + np.linspace(0, 1, 5)[None, :, None] * np.diff(endpoints, axis=0)[:, None, :]
    return base_position + base_rotation.apply(np.vstack((segments.reshape(-1, 3), endpoints[-1])))


def _pose_error(chain: tuple[Joint, ...], base_position: np.ndarray,
                base_rotation: Rotation, arm_q: np.ndarray, target: np.ndarray) -> np.ndarray:
    local_position, local_rotation, _ = _forward(chain, arm_q)
    position = base_position + base_rotation.apply(local_position)
    rotation = base_rotation * local_rotation
    target_rotation = Rotation.from_quat(np.roll(target[3:], -1))
    return np.r_[position - target[:3],
                 0.15 * (target_rotation * rotation.inv()).as_rotvec()]


def _limits(chains: tuple[tuple[Joint, ...], ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    moving = [[joint for joint in chain if joint.axis is not None] for chain in chains]
    return (np.array([[joint.lower for joint in arm] for arm in moving]),
            np.array([[joint.upper for joint in arm] for arm in moving]),
            np.array([[joint.velocity for joint in arm] for arm in moving]))


def _base_seed(chains: tuple[tuple[Joint, ...], ...], targets: np.ndarray,
               neutral_q: np.ndarray) -> np.ndarray:
    local = np.array([_forward(chain, neutral_q[side])[0] for side, chain in enumerate(chains)])
    world = np.mean(targets, axis=0)[:, :3]
    local_delta = local[1, :2] - local[0, :2]
    world_delta = world[1, :2] - world[0, :2]
    yaw = np.arctan2(world_delta[1], world_delta[0]) - np.arctan2(local_delta[1], local_delta[0])
    rotation = Rotation.from_euler("z", yaw)
    position = np.mean(world - rotation.apply(local), axis=0)
    return np.r_[position, rotation.as_rotvec()]


def _base_values(values: np.ndarray, upright: bool) -> np.ndarray:
    if upright:
        return np.r_[values[:3], 0.0, 0.0, values[3]]
    return values[:6]


def _fit_base(chains: tuple[tuple[Joint, ...], ...], targets: np.ndarray,
              lower: np.ndarray, upper: np.ndarray,
              upright: bool) -> tuple[np.ndarray, np.ndarray]:
    frame_count = len(targets)
    samples = np.unique(np.linspace(0, frame_count - 1, min(13, frame_count), dtype=int))
    sampled_targets = targets[samples]
    neutral_q = 0.5 * (lower + upper)
    seed = _base_seed(chains, sampled_targets, neutral_q)
    if upright:
        seed = np.r_[seed[:2], 0.02, seed[5]]
    base_dofs = len(seed)
    initial_q = np.broadcast_to(neutral_q, (len(samples), 2, 7)).copy()
    initial = np.r_[seed, initial_q.ravel()]
    variable_count = len(initial)
    pose_rows = len(samples) * 12
    regularization_rows = len(samples) * 14
    sparsity = lil_matrix((pose_rows + regularization_rows, variable_count), dtype=int)
    for index in range(len(samples)):
        for side in range(2):
            row = 12 * index + 6 * side
            column = base_dofs + 14 * index + 7 * side
            sparsity[row:row + 6, :base_dofs] = 1
            sparsity[row:row + 6, column:column + 7] = 1
            sparsity[pose_rows + 14 * index + 7 * side:
                     pose_rows + 14 * index + 7 * (side + 1), column:column + 7] = 1

    def residual(values: np.ndarray) -> np.ndarray:
        base = _base_values(values, upright)
        base_position = base[:3]
        base_rotation = Rotation.from_rotvec(base[3:])
        arms = values[base_dofs:].reshape(len(samples), 2, 7)
        poses = [_pose_error(chains[side], base_position, base_rotation,
                             arms[index, side], sampled_targets[index, side])
                 for index in range(len(samples)) for side in range(2)]
        return np.r_[np.concatenate(poses), (0.002 * (arms - neutral_q)).ravel()]

    if upright:
        lower_base = np.r_[seed[:2] - 1.5, 0.0, seed[3] - np.pi]
        upper_base = np.r_[seed[:2] + 1.5, 0.08, seed[3] + np.pi]
    else:
        lower_base = np.r_[seed[:3] - 1.5, np.full(3, -2 * np.pi)]
        upper_base = np.r_[seed[:3] + 1.5, np.full(3, 2 * np.pi)]
    lower_bounds = np.r_[lower_base, np.broadcast_to(lower, initial_q.shape).ravel()]
    upper_bounds = np.r_[upper_base, np.broadcast_to(upper, initial_q.shape).ravel()]
    result = least_squares(residual, initial, bounds=(lower_bounds, upper_bounds),
                           jac_sparsity=sparsity.tocsr(), max_nfev=100, ftol=1e-7,
                           xtol=1e-7, gtol=1e-7)
    return (_base_values(result.x, upright),
            result.x[base_dofs:].reshape(len(samples), 2, 7))


def _solve_frames(chains: tuple[tuple[Joint, ...], ...], targets: np.ndarray,
                  base: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                  fitted_seeds: np.ndarray, time_s: np.ndarray,
                  velocity_limits: np.ndarray, speed_limited: bool = False,
                  seed_arms: np.ndarray | None = None) -> np.ndarray:
    arm_q = np.empty((len(targets), 2, 7))
    base_rotation = Rotation.from_rotvec(base[3:])
    neutral = 0.5 * (lower + upper)
    random = np.random.default_rng(19)
    for index in range(len(targets)):
        for side in range(2):
            prior = arm_q[index - 1, side] if index else (
                seed_arms[0, side] if seed_arms is not None else fitted_seeds[0, side])
            bounds_lower = lower[side].copy()
            bounds_upper = upper[side].copy()
            if speed_limited and index:
                allowance = velocity_limits[side] * (time_s[index] - time_s[index - 1])
                bounds_lower = np.maximum(bounds_lower, prior - allowance)
                bounds_upper = np.minimum(bounds_upper, prior + allowance)
            seeds = [prior]
            if index == 0:
                seeds.append(neutral[side])
                if speed_limited:
                    seeds.extend(random.uniform(lower[side], upper[side]) for _ in range(10))
            elif seed_arms is not None:
                desired = np.clip(seed_arms[index, side], bounds_lower, bounds_upper)
                if np.linalg.norm(desired - prior) > 0.1:
                    seeds.append(desired)
            candidates = []
            for seed in seeds:
                def residual(values: np.ndarray) -> np.ndarray:
                    pose = _pose_error(chains[side], base[:3], base_rotation,
                                       values, targets[index, side])
                    return np.r_[pose, 0.0005 * (values - prior),
                                 0.002 * (values - neutral[side]) if speed_limited else []]

                solution = least_squares(residual, np.clip(seed, bounds_lower, bounds_upper),
                                         bounds=(bounds_lower, bounds_upper),
                                         max_nfev=70, ftol=1e-9, xtol=1e-9, gtol=1e-9)
                pose_cost = np.linalg.norm(residual(solution.x)[:6])
                if speed_limited and index == 0:
                    singular = np.linalg.svd(_forward(chains[side], solution.x)[2],
                                             compute_uv=False)[-1]
                    margin = np.minimum(solution.x - lower[side], upper[side] - solution.x)
                    pose_cost += 0.0005 / (singular + 0.02)
                    pose_cost += 0.0005 * np.sum(1 / (margin + 0.1))
                candidates.append((pose_cost, solution.x))
            arm_q[index, side] = min(candidates, key=lambda item: item[0])[1]
    return arm_q


def _diagnostics(chains: tuple[tuple[Joint, ...], ...], targets: np.ndarray,
                 base: np.ndarray, arm_q: np.ndarray, time_s: np.ndarray,
                 velocity_limits: np.ndarray) -> dict[str, np.ndarray]:
    base_rotation = Rotation.from_rotvec(base[3:])
    position_error = np.empty((len(targets), 2))
    angle_error = np.empty_like(position_error)
    min_singular = np.empty_like(position_error)
    minimum_table_height = np.empty(len(targets))
    interarm_distance = np.empty(len(targets))
    for index in range(len(targets)):
        arm_points = []
        for side, chain in enumerate(chains):
            error = _pose_error(chain, base[:3], base_rotation,
                                arm_q[index, side], targets[index, side])
            position_error[index, side] = np.linalg.norm(error[:3])
            angle_error[index, side] = np.linalg.norm(error[3:]) / 0.15
            jacobian = _forward(chain, arm_q[index, side])[2]
            min_singular[index, side] = np.linalg.svd(jacobian, compute_uv=False)[-1]
            arm_points.append(_arm_points(chain, arm_q[index, side], base[:3], base_rotation))
        table_points = np.vstack(arm_points)
        over_table = np.all(np.abs(table_points[:, :2]) <= 0.77, axis=1)
        minimum_table_height[index] = (np.min(table_points[over_table, 2])
                                       if np.any(over_table) else np.inf)
        interarm_distance[index] = np.linalg.norm(
            arm_points[0][:, None, :] - arm_points[1][None, :, :], axis=-1
        ).min()
    speed = np.abs(np.diff(arm_q, axis=0)) / np.diff(time_s)[:, None, None]
    return dict(position_error_m=position_error, angle_error_rad=angle_error,
                min_jacobian_singular_value=min_singular, joint_speed_rad_s=speed,
                velocity_limit_rad_s=velocity_limits,
                velocity_exceeded=speed > velocity_limits[None] + 1e-8,
                singular_near=min_singular < 1e-3,
                joint_jump_rad=np.abs(np.diff(arm_q, axis=0)),
                arm_point_min_height_over_table_m=minimum_table_height,
                arm_point_min_separation_m=interarm_distance)


def solve(urdf: Path, episode: Path, output: Path, *, upright: bool = False,
          seed_ik: Path | None = None, speed_limited: bool = False) -> dict[str, float]:
    """Solve world-base placement and both arms, then save IK and validation arrays.

    Args:
        urdf: Standard dual-iiwa7/Sharpa URDF; its fixed base and flange joints
            remain part of the forward kinematics.
        episode: Dataset with left/right ``wrist_pose_world`` and ``time_s``.
        output: Destination ``ik.npz`` path.
        upright: Restrict the shared base to yaw and 0–0.08 m table height.
        seed_ik: Previous IK result whose base placement should be reused.
        speed_limited: Bound each joint step by its URDF velocity limit.

    Returns:
        Maximum wrist errors and arm speed ratio for reporting.

    Raises:
        ValueError: If trajectory timing, poses, or URDF chains are invalid.
    """
    chains = _chains(urdf)
    with np.load(episode, allow_pickle=False) as data:
        targets = np.asarray(data["wrist_pose_world"], dtype=float)
        time_s = np.asarray(data["time_s"], dtype=float)
        if list(data["hand_names"]) != ["left", "right"]:
            raise ValueError("Episode hand order must be left, right")
    if (targets.ndim != 3 or targets.shape[1:] != (2, 7)
            or time_s.shape != (len(targets),) or len(targets) < 2
            or not np.isfinite(targets).all() or not np.isfinite(time_s).all()
            or np.any(np.diff(time_s) <= 0)
            or not np.allclose(np.linalg.norm(targets[..., 3:], axis=-1), 1, atol=1e-5)):
        raise ValueError("Expected finite ordered world wrist poses and increasing timestamps")
    lower, upper, velocity_limits = _limits(chains)
    seed_arms = None
    if seed_ik is not None:
        with np.load(seed_ik, allow_pickle=False) as prior:
            prior_base = prior["base_pose"]
            seed_arms = prior["arm_q"]
        if prior_base.shape != (7,) or seed_arms.shape != (len(targets), 2, 7):
            raise ValueError("Seed IK does not match episode dimensions")
        base = np.r_[prior_base[:3],
                     Rotation.from_quat(np.roll(prior_base[3:], -1)).as_rotvec()]
        fitted_seeds = seed_arms[:1]
    else:
        base, fitted_seeds = _fit_base(chains, targets, lower, upper, upright)
    arm_q = _solve_frames(chains, targets, base, lower, upper, fitted_seeds,
                          time_s, velocity_limits, speed_limited, seed_arms)
    checks = _diagnostics(chains, targets, base, arm_q, time_s, velocity_limits)
    base_pose = np.r_[base[:3], np.roll(Rotation.from_rotvec(base[3:]).as_quat(), 1)]
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, base_pose=base_pose, arm_q=arm_q, time_s=time_s,
                        arm_joint_names=np.asarray(ARM_JOINTS),
                        source_ik=np.asarray(str(seed_ik) if seed_ik else ""), **checks)
    return dict(max_position_error_m=float(checks["position_error_m"].max()),
                max_angle_error_rad=float(checks["angle_error_rad"].max()),
                max_speed_ratio=float((checks["joint_speed_rad_s"] /
                                       velocity_limits[None]).max()),
                min_jacobian_singular_value=float(checks["min_jacobian_singular_value"].min()),
                min_arm_point_height_over_table_m=float(checks["arm_point_min_height_over_table_m"].min()),
                min_arm_point_separation_m=float(checks["arm_point_min_separation_m"].min()))


def main() -> None:
    """Run the CPU-only kinematic solver from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upright", action="store_true")
    parser.add_argument("--seed-ik", type=Path)
    parser.add_argument("--speed-limited", action="store_true")
    arguments = parser.parse_args()
    print(solve(arguments.urdf, arguments.episode, arguments.output,
                upright=arguments.upright, seed_ik=arguments.seed_ik,
                speed_limited=arguments.speed_limited))


if __name__ == "__main__":
    main()
