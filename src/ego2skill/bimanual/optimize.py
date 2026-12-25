"""Prepare the left arm before contact while preserving the episode timing."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, linprog
from scipy.sparse import csr_matrix, hstack, identity, lil_matrix, vstack
from scipy.spatial.transform import Rotation

from .ik import _arm_points, _chains, _diagnostics, _forward, _limits, _pose_error


def _contact_frame(force: np.ndarray) -> int:
    hits = np.flatnonzero(np.max(force[:, 0], axis=1) > 0.1)
    if len(hits) == 0:
        raise ValueError("No left-hand contact in episode")
    return int(hits[0])


def _reverse_left(chains: tuple, targets: np.ndarray, time_s: np.ndarray,
                  base: np.ndarray, arm_q: np.ndarray, lower: np.ndarray,
                  upper: np.ndarray, velocity: np.ndarray, contact_frame: int) -> np.ndarray:
    result = arm_q.copy()
    rotation = Rotation.from_rotvec(base[3:])
    neutral = 0.5 * (lower[0] + upper[0])
    preparation_end = int(np.searchsorted(time_s, 1.44, side="left"))
    for index in range(contact_frame - 1, -1, -1):
        next_q = result[index + 1, 0]
        allowance = velocity[0] * (time_s[index + 1] - time_s[index])
        bounds = (np.maximum(lower[0], next_q - allowance),
                  np.minimum(upper[0], next_q + allowance))
        pose_weight = 0.3 if index < preparation_end else 1.0

        def residual(values: np.ndarray) -> np.ndarray:
            pose = _pose_error(chains[0], base[:3], rotation, values, targets[index, 0])
            return np.r_[pose_weight * pose, 0.001 * (values - next_q),
                         0.001 * (values - neutral)]

        seeds = (next_q, np.clip(arm_q[index, 0], *bounds))
        candidates = []
        for seed in seeds:
            fitted = least_squares(residual, np.clip(seed, *bounds), bounds=bounds,
                                   max_nfev=55, ftol=1e-8, xtol=1e-8, gtol=1e-8)
            candidates.append((np.linalg.norm(residual(fitted.x)), fitted.x))
        result[index, 0] = min(candidates, key=lambda candidate: candidate[0])[1]
    return result


def _achieved(chains: tuple, base: np.ndarray, arm_q: np.ndarray) -> np.ndarray:
    result = np.empty((len(arm_q), 2, 7))
    rotation = Rotation.from_rotvec(base[3:])
    for index in range(len(arm_q)):
        for side in range(2):
            position, orientation, _ = _forward(chains[side], arm_q[index, side])
            result[index, side, :3] = base[:3] + rotation.apply(position)
            result[index, side, 3:] = np.roll((rotation * orientation).as_quat(), 1)
    return result


def _search_base(chains: tuple, targets: np.ndarray, seed_base: np.ndarray,
                 seed_arms: np.ndarray, lower: np.ndarray,
                 upper: np.ndarray, contact: int) -> tuple[np.ndarray, np.ndarray]:
    samples = np.unique(np.r_[0, 43, 58, 63, contact, 100, 140, 170, len(targets) - 1])
    samples = samples[samples < len(targets)]
    reference = seed_arms[samples]
    neutral = 0.5 * (lower + upper)
    pose_weights = np.ones((len(samples), 2))
    pose_weights[samples < contact, 0] = 0.3
    pose_weights[samples >= contact, 0] = 2.0
    variable_count = 4 + 14 * len(samples)
    pose_rows = 12 * len(samples)
    regularization_rows = 28 * len(samples)
    sparsity = lil_matrix((pose_rows + regularization_rows, variable_count), dtype=int)
    for index in range(len(samples)):
        for side in range(2):
            column = 4 + 14 * index + 7 * side
            row = 12 * index + 6 * side
            sparsity[row:row + 6, :4] = 1
            sparsity[row:row + 6, column:column + 7] = 1
            regularization = pose_rows + 28 * index + 14 * side
            sparsity[regularization:regularization + 14, column:column + 7] = 1

    base_seed = np.r_[seed_base[:2], np.clip(seed_base[2], 0.001, 0.079), seed_base[5]]
    lower_bounds = np.r_[base_seed[:2] - 0.4, 0.0, base_seed[3] - 0.5,
                         np.broadcast_to(lower, reference.shape).ravel()]
    upper_bounds = np.r_[base_seed[:2] + 0.4, 0.08, base_seed[3] + 0.5,
                         np.broadcast_to(upper, reference.shape).ravel()]

    def residual(values: np.ndarray) -> np.ndarray:
        base_position = values[:3]
        rotation = Rotation.from_euler("z", values[3])
        arms = values[4:].reshape(len(samples), 2, 7)
        poses = [pose_weights[index, side] * _pose_error(
            chains[side], base_position, rotation, arms[index, side], targets[frame, side])
            for index, frame in enumerate(samples) for side in range(2)]
        margin = np.minimum(arms - lower, upper - arms)
        regularization = np.stack((0.002 * (arms - reference),
                                   0.015 * np.maximum(0.08 - margin, 0)), axis=-2)
        return np.r_[np.concatenate(poses), regularization.ravel()]

    offsets = ((0, 0, 0), (-0.15, 0, 0.15), (0.15, 0, -0.15),
               (0, -0.15, -0.15), (0, 0.15, 0.15))
    candidates = []
    for delta_x, delta_y, delta_yaw in offsets:
        start_base = base_seed + np.array([delta_x, delta_y, 0, delta_yaw])
        initial = np.r_[start_base, reference.ravel()]
        result = least_squares(residual, initial, bounds=(lower_bounds, upper_bounds),
                               jac_sparsity=sparsity.tocsr(), max_nfev=65,
                               ftol=1e-6, xtol=1e-6, gtol=1e-6)
        pose_cost = residual(result.x)[:pose_rows].reshape(len(samples), 2, 6)
        score = float(np.linalg.norm(pose_cost) +
                      2 * np.max(np.linalg.norm(pose_cost[samples >= contact, 0], axis=1)))
        candidates.append((score, result.x.copy()))
    chosen = min(candidates, key=lambda item: item[0])[1]
    base = np.r_[chosen[:3], 0.0, 0.0, chosen[3]]
    return base, chosen[4:].reshape(len(samples), 2, 7)[np.where(samples == contact)[0][0]]


def _track(chains: tuple, targets: np.ndarray, time_s: np.ndarray,
           base: np.ndarray, seed_arms: np.ndarray, contact: int,
           contact_seed: np.ndarray, lower: np.ndarray,
           upper: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    result = np.empty_like(seed_arms)
    rotation = Rotation.from_rotvec(base[3:])
    random = np.random.default_rng(11)
    preparation_end = int(np.searchsorted(time_s, 1.44, side="left"))

    def solve_frame(index: int, side: int, adjacent: int | None,
                    seed: np.ndarray) -> np.ndarray:
        neutral = 0.5 * (lower[side] + upper[side])
        bounds_lower, bounds_upper = lower[side].copy(), upper[side].copy()
        if adjacent is not None:
            allowance = velocity[side] * abs(time_s[index] - time_s[adjacent])
            bounds_lower = np.maximum(bounds_lower, result[adjacent, side] - allowance)
            bounds_upper = np.minimum(bounds_upper, result[adjacent, side] + allowance)
        reference = result[adjacent, side] if adjacent is not None else seed
        weight = 0.3 if side == 0 and index < preparation_end else 1.0

        def residual(values: np.ndarray) -> np.ndarray:
            pose = _pose_error(chains[side], base[:3], rotation,
                               values, targets[index, side])
            elbow = max(0.0, 0.22 - abs(values[3]))
            margin = np.minimum(values - lower[side], upper[side] - values)
            return np.r_[weight * pose, 0.0007 * (values - reference),
                         0.003 * (values - neutral), 0.015 * elbow,
                         0.01 * np.maximum(0.04 - margin, 0)]

        seeds = [np.clip(seed, bounds_lower, bounds_upper)]
        if adjacent is not None:
            seeds.append(reference)
        else:
            seeds.extend([neutral, *[random.uniform(lower[side], upper[side])
                                     for _ in range(8)]])
        candidates = []
        for start in seeds:
            fitted = least_squares(residual, np.clip(start, bounds_lower, bounds_upper),
                                   bounds=(bounds_lower, bounds_upper), max_nfev=55,
                                   ftol=1e-8, xtol=1e-8, gtol=1e-8)
            candidates.append((np.linalg.norm(residual(fitted.x)), fitted.x))
        return min(candidates, key=lambda candidate: candidate[0])[1]

    result[contact, 0] = solve_frame(contact, 0, None, contact_seed[0])
    for index in range(contact + 1, len(targets)):
        result[index, 0] = solve_frame(index, 0, index - 1, seed_arms[index, 0])
    for index in range(contact - 1, -1, -1):
        result[index, 0] = solve_frame(index, 0, index + 1, seed_arms[index, 0])
    result[0, 1] = solve_frame(0, 1, None, seed_arms[0, 1])
    for index in range(1, len(targets)):
        result[index, 1] = solve_frame(index, 1, index - 1, seed_arms[index, 1])
    return result


def search(urdf: Path, episode: Path, seed_ik: Path, output: Path) -> dict[str, float]:
    """Search an upright planar base and solve a contact-anchored speed-limited path.

    Args:
        urdf: Standard dual-arm URDF, including fixed base and flange transforms.
        episode: Original wrist targets, timestamps, and left contact evidence.
        seed_ik: Previous upright IK used only as an initial candidate.
        output: New NPZ destination; existing results are preserved.

    Returns:
        Wrist, speed, singularity, and geometric-proxy diagnostics.
    """
    chains = _chains(urdf)
    lower, upper, velocity = _limits(chains)
    with np.load(episode, allow_pickle=False) as data:
        targets = data["wrist_pose_world"]
        time_s = data["time_s"]
        contact = _contact_frame(data["sim_normal_n"])
    with np.load(seed_ik, allow_pickle=False) as data:
        seed_pose, seed_arms = data["base_pose"], data["arm_q"]
    if targets.shape != seed_arms.shape[:2] + (7,) or time_s.shape != (len(targets),):
        raise ValueError("Seed IK and episode dimensions differ")
    seed_base = np.r_[seed_pose[:3],
                      Rotation.from_quat(np.roll(seed_pose[3:], -1)).as_rotvec()]
    base, contact_seed = _search_base(chains, targets, seed_base,
                                      seed_arms, lower, upper, contact)
    arm_q = _track(chains, targets, time_s, base, seed_arms, contact,
                   contact_seed, lower, upper, velocity)
    checks = _diagnostics(chains, targets, base, arm_q, time_s, velocity)
    achieved = _achieved(chains, base, arm_q)
    rotation = Rotation.from_rotvec(base[3:])
    link_distance = np.empty((len(arm_q), 2))
    for index in range(len(arm_q)):
        for side in range(2):
            points = _arm_points(chains[side], arm_q[index, side], base[:3], rotation)
            link_distance[index, side] = np.linalg.norm(points[20] - points[30])
    base_pose = np.r_[base[:3], np.roll(rotation.as_quat(), 1)]
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, base_pose=base_pose, arm_q=arm_q, time_s=time_s,
                        achieved_wrist_pose_world=achieved,
                        left_contact_start_index=np.asarray(contact),
                        left_preparation_end_index=np.asarray(np.searchsorted(time_s, 1.44)),
                        link5_link7_origin_distance_m=link_distance,
                        arm_joint_names=np.array([[f"A{i}" for i in range(1, 8)],
                                                  [f"multi_A{i}" for i in range(1, 8)]]),
                        source_ik=np.asarray(str(seed_ik)), **checks)
    return dict(base_z_m=float(base[2]), base_yaw_rad=float(base[5]),
                max_position_error_m=float(checks["position_error_m"].max()),
                max_angle_error_rad=float(checks["angle_error_rad"].max()),
                contact_position_error_m=float(checks["position_error_m"][contact:, 0].max()),
                contact_angle_error_rad=float(checks["angle_error_rad"][contact:, 0].max()),
                max_speed_ratio=float((checks["joint_speed_rad_s"] / velocity[None]).max()),
                min_jacobian_singular_value=float(checks["min_jacobian_singular_value"].min()),
                min_link5_link7_origin_distance_m=float(link_distance.min()),
                min_interarm_point_distance_m=float(checks["arm_point_min_separation_m"].min()))


def _spline_peak(time_s: np.ndarray, position: np.ndarray) -> tuple[float, np.ndarray]:
    spline = CubicSpline(time_s, position, bc_type="clamped")
    coefficients = spline.c
    widths = np.diff(time_s)
    linear = np.abs(coefficients[2]).max()
    end = np.abs(3 * coefficients[0] * widths**2 +
                 2 * coefficients[1] * widths + coefficients[2]).max()
    stationary = np.divide(-coefficients[1], 3 * coefficients[0],
                           out=np.full_like(widths, np.nan),
                           where=np.abs(coefficients[0]) > 1e-14)
    valid = (stationary > 0) & (stationary < widths)
    candidate_times = time_s[:-1][valid] + stationary[valid]
    interior = np.abs(spline(candidate_times, 1)).max(initial=0)
    return float(max(linear, end, interior)), candidate_times


def _limit_one_spline(time_s: np.ndarray, desired: np.ndarray, lower: float,
                      upper: float, speed: float, weights: np.ndarray) -> np.ndarray:
    if (_spline_peak(time_s, desired)[0] <= speed * (1 + 1e-8)
            and np.all(desired >= lower - 1e-8)
            and np.all(desired <= upper + 1e-8)):
        return desired.copy()
    count = len(time_s)
    basis = CubicSpline(time_s, np.eye(count), bc_type="clamped")
    fractions = np.linspace(0, 1, 6)
    sample_times = np.unique((time_s[:-1, None] +
                              np.diff(time_s)[:, None] * fractions).ravel())
    ones = identity(count, format="csr")
    objective = np.r_[np.zeros(count), weights]
    bounds = [(lower, upper)] * count + [(0, None)] * count
    peak = float("inf")
    for _ in range(30):
        derivative = csr_matrix(basis(sample_times, 1))
        derivative_rows = hstack((derivative,
                                  csr_matrix((len(sample_times), count))), format="csr")
        deviation = hstack((ones, -ones), format="csr")
        constraints = vstack((derivative_rows, -derivative_rows,
                              deviation, hstack((-ones, -ones), format="csr")), format="csr")
        limit = speed * (1 - 5e-4)
        upper_bounds = np.r_[np.full(2 * len(sample_times), limit), desired, -desired]
        solution = linprog(objective, A_ub=constraints, b_ub=upper_bounds,
                           bounds=bounds, method="highs")
        if not solution.success:
            solution = linprog(objective, A_ub=constraints, b_ub=upper_bounds,
                               bounds=bounds, method="highs-ipm",
                               options={"presolve": False})
        if not solution.success:
            raise RuntimeError(f"Spline velocity projection failed: {solution.message}")
        position = solution.x[:count]
        peak, extrema = _spline_peak(time_s, position)
        if peak <= speed * (1 + 1e-6):
            return position
        spline = CubicSpline(time_s, position, bc_type="clamped")
        violating = extrema[np.abs(spline(extrema, 1)) > speed * (1 + 1e-6)]
        if len(violating) == 0:
            raise RuntimeError("Spline velocity peak cannot be localized")
        sample_times = np.unique(np.r_[sample_times, violating])
    raise RuntimeError(f"Spline velocity projection did not converge: peak={peak:.6g}, limit={speed:.6g}")


def limit_spline(urdf: Path, episode: Path, seed_ik: Path, output: Path) -> dict[str, float]:
    """Project arm samples onto the rollout's clamped cubic velocity limits.

    Args:
        urdf: Source of per-joint position and velocity limits.
        episode: Original wrist targets and timing.
        seed_ik: Contact-anchored IK, left unchanged on disk.
        output: New speed-safe NPZ destination.

    Returns:
        Exact spline speed ratio and corrected wrist error summary.

    Raises:
        RuntimeError: If a velocity-safe cubic trajectory cannot be computed.
    """
    chains = _chains(urdf)
    lower, upper, velocity = _limits(chains)
    with np.load(episode, allow_pickle=False) as data:
        targets = data["wrist_pose_world"]
    with np.load(seed_ik, allow_pickle=False) as data:
        time_s, desired = data["time_s"], data["arm_q"]
        base_pose = data["base_pose"]
        contact = int(data["left_contact_start_index"])
    corrected = np.empty_like(desired)
    for side in range(2):
        weights = np.ones(len(time_s))
        if side == 0:
            weights[contact:] = 30
        else:
            weights[:] = 30
        for joint in range(7):
            corrected[:, side, joint] = _limit_one_spline(
                time_s, desired[:, side, joint], lower[side, joint],
                upper[side, joint], velocity[side, joint], weights)
    peaks = np.empty((2, 7))
    for side in range(2):
        for joint in range(7):
            peaks[side, joint] = _spline_peak(time_s, corrected[:, side, joint])[0]
    base = np.r_[base_pose[:3],
                 Rotation.from_quat(np.roll(base_pose[3:], -1)).as_rotvec()]
    checks = _diagnostics(chains, targets, base, corrected, time_s, velocity)
    achieved = _achieved(chains, base, corrected)
    rotation = Rotation.from_rotvec(base[3:])
    link_distance = np.empty((len(corrected), 2))
    for index in range(len(corrected)):
        for side in range(2):
            points = _arm_points(chains[side], corrected[index, side], base[:3], rotation)
            link_distance[index, side] = np.linalg.norm(points[20] - points[30])
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, base_pose=base_pose, arm_q=corrected, time_s=time_s,
                        achieved_wrist_pose_world=achieved,
                        left_contact_start_index=np.asarray(contact),
                        left_preparation_end_index=np.asarray(np.searchsorted(time_s, 1.44)),
                        link5_link7_origin_distance_m=link_distance,
                        spline_peak_joint_speed_rad_s=peaks,
                        arm_joint_names=np.array([[f"A{i}" for i in range(1, 8)],
                                                  [f"multi_A{i}" for i in range(1, 8)]]),
                        source_ik=np.asarray(str(seed_ik)), **checks)
    return dict(max_spline_speed_ratio=float((peaks / velocity).max()),
                max_position_error_m=float(checks["position_error_m"].max()),
                contact_position_error_m=float(checks["position_error_m"][contact:, 0].max()),
                contact_angle_error_rad=float(checks["angle_error_rad"][contact:, 0].max()),
                min_jacobian_singular_value=float(checks["min_jacobian_singular_value"].min()),
                min_link5_link7_origin_distance_m=float(link_distance.min()),
                min_interarm_point_distance_m=float(checks["arm_point_min_separation_m"].min()))


def prepare(urdf: Path, episode: Path, seed_ik: Path, output: Path) -> dict[str, float]:
    """Reuse a fixed upright base and move left-arm preparation into free flight.

    Args:
        urdf: Source robot kinematics and joint velocity limits.
        episode: Original episode, including measured force and timestamps.
        seed_ik: Existing upright velocity-limited IK trajectory.
        output: New NPZ result; existing results are never overwritten.

    Returns:
        Error, velocity, and collision-proxy summary.

    Raises:
        ValueError: If the input trajectory or contact anchor is invalid.
    """
    chains = _chains(urdf)
    lower, upper, velocity = _limits(chains)
    with np.load(episode, allow_pickle=False) as data:
        targets = data["wrist_pose_world"]
        time_s = data["time_s"]
        contact = _contact_frame(data["sim_normal_n"])
    with np.load(seed_ik, allow_pickle=False) as data:
        base_pose = data["base_pose"]
        arm_q = data["arm_q"]
    if (targets.shape != arm_q.shape[:2] + (7,) or time_s.shape != (len(arm_q),)
            or base_pose.shape != (7,) or not 1 <= contact < len(time_s)
            or not np.all(np.diff(time_s) > 0)):
        raise ValueError("Episode, seed IK, or contact time is inconsistent")
    base = np.r_[base_pose[:3],
                 Rotation.from_quat(np.roll(base_pose[3:], -1)).as_rotvec()]
    result = _reverse_left(chains, targets, time_s, base, arm_q,
                           lower, upper, velocity, contact)
    checks = _diagnostics(chains, targets, base, result, time_s, velocity)
    achieved = _achieved(chains, base, result)
    rotation = Rotation.from_rotvec(base[3:])
    link5_link7_distance = np.empty((len(result), 2))
    for index in range(len(result)):
        for side in range(2):
            points = _arm_points(chains[side], result[index, side], base[:3], rotation)
            link5_link7_distance[index, side] = np.linalg.norm(points[20] - points[30])
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, base_pose=base_pose, arm_q=result, time_s=time_s,
                        arm_joint_names=np.array([[f"A{i}" for i in range(1, 8)],
                                                  [f"multi_A{i}" for i in range(1, 8)]]),
                        achieved_wrist_pose_world=achieved,
                        left_contact_start_index=np.asarray(contact),
                        left_preparation_end_index=np.asarray(np.searchsorted(time_s, 1.44)),
                        link5_link7_origin_distance_m=link5_link7_distance,
                        source_ik=np.asarray(str(seed_ik)), **checks)
    return dict(max_position_error_m=float(checks["position_error_m"].max()),
                max_angle_error_rad=float(checks["angle_error_rad"].max()),
                contact_position_error_m=float(checks["position_error_m"][contact:, 0].max()),
                contact_angle_error_rad=float(checks["angle_error_rad"][contact:, 0].max()),
                max_speed_ratio=float((checks["joint_speed_rad_s"] / velocity[None]).max()),
                min_jacobian_singular_value=float(checks["min_jacobian_singular_value"].min()),
                min_link5_link7_origin_distance_m=float(link5_link7_distance.min()),
                min_interarm_point_distance_m=float(checks["arm_point_min_separation_m"].min()))


def main() -> None:
    """Run backward contact-aware refinement from an existing IK trajectory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--seed-ik", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--search-base", action="store_true")
    parser.add_argument("--spline-safe", action="store_true")
    arguments = parser.parse_args()
    solve = limit_spline if arguments.spline_safe else search if arguments.search_base else prepare
    print(solve(arguments.urdf, arguments.episode, arguments.seed_ik, arguments.output))


if __name__ == "__main__":
    main()
