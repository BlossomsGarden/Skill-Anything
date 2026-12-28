"""Plan object-relative fingertip contacts on a separate S2 kinematic state."""

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from ego2skill.touchwam.s2 import _layout

from .bottle_ready import ReadyTarget
from .bottle_views import hands_framed, project_hands


@dataclass(frozen=True)
class GraspPlan:
    """Object-frame pad targets, in metres, radians and seconds."""

    support_angle: float = 0.25
    support_squeeze: float = 0.002
    pinch_squeeze: float = 0.003
    pinch_start: float = -0.18
    pinch_sweep: float = 1.85
    pinch_depth: float = 0.004
    strokes: int = 5
    support_height: float = 0.74
    stroke_s: float = 2.2
    place_height: float = 0.018
    release_lift: float = 0.010
    prior_weight: float = 0.08
    place_x: float = -0.06
    place_y: float = -0.22
    approach_y: float = 0.11


def _pad_vertices(model: mujoco.MjModel, name: str) -> np.ndarray:
    """Return distal shell and elastomer collision vertices in distal coordinates."""
    vertices = []
    for suffix in ("_DP", "_elastomer"):
        geom = model.geom(name + suffix)
        if geom.bodyid[0] != model.body(name + "_DP").id or not geom.contype[0]:
            raise ValueError(f"Expected an active distal collision mesh for {name}")
        mesh = model.mesh(geom.dataid[0])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, geom.quat)
        start = int(mesh.vertadr[0])
        points = model.mesh_vert[start:start + int(mesh.vertnum[0])]
        vertices.append(points @ rotation.reshape(3, 3).T + geom.pos)
    from scipy.spatial import ConvexHull

    points = np.vstack(vertices)
    return points[ConvexHull(points).vertices]


class PadIK:
    """Solve coupled arm and finger targets without writing the physical state."""

    def __init__(self, model: mujoco.MjModel, side: str, prior: np.ndarray):
        self.model = model
        self.scratch = mujoco.MjData(model)
        self.side = side
        layout = _layout(model)
        label = "L" if side == "left" else "R"
        names = layout["groups"]["arm_" + label] + layout["groups"]["hand_" + label]
        joints = [model.joint(name).id for name in names]
        self.bounds = np.array(layout["bounds_rad"])[[layout["active"].index(name) for name in names]]
        self.qpos = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.fingers = ("thumb", "index")
        self.guard_geoms = [geom for geom in range(model.ngeom)
                            if model.geom(geom).name.startswith(side + "_")
                            and model.geom_contype[geom]
                            and not model.geom(geom).name.endswith(
                                ("thumb_DP", "index_DP", "thumb_elastomer", "index_elastomer"))]
        self.pads = []
        for finger in self.fingers:
            name = f"{side}_{finger}"
            self.pads.append((model.body(name + "_DP").id, _pad_vertices(model, name)))
        self.reference = np.clip(prior, *self.bounds.T)
        self.pose = self.reference.copy()
        self.residual = 0.0

    def _avoid_barrel(self) -> tuple[list[np.ndarray], list[float]]:
        model = self.model
        data = self.scratch
        mujoco.mj_fwdPosition(model, data)
        cylinder = model.geom("bottle_geom_1").id
        rows, gaps = [], []
        segment = np.zeros(6)
        jacobian = np.empty((3, model.nv))
        for geom in self.guard_geoms:
            distance = mujoco.mj_geomDistance(model, data, cylinder, geom, 0.004, segment)
            if distance >= 0.004 or abs(distance) < 1e-10:
                continue
            normal = (segment[3:] - segment[:3]) / distance
            mujoco.mj_jac(model, data, jacobian, None, segment[3:], model.geom_bodyid[geom])
            rows.append(normal @ jacobian[:, self.dofs])
            gaps.append(0.004 - distance)
        return rows, gaps

    def solve(self, center: np.ndarray, angle: float, radius: float,
              iterations: int = 18) -> np.ndarray:
        """Fit support planes and pad centres, with soft pointing and posture priors."""
        data = self.scratch
        model = self.model
        count = len(self.pads)
        directions = np.array([angle + np.pi, angle])
        normals = np.stack([np.cos(directions), np.sin(directions), np.zeros(count)], axis=1)
        goals = center + radius * normals
        jacobian = np.empty((6 * count, model.nv))
        errors = np.empty((count, 6))
        previous = self.pose.copy()
        for _ in range(iterations):
            data.qpos[self.qpos] = self.pose
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            for index, (body, vertices) in enumerate(self.pads):
                rotation = data.xmat[body].reshape(3, 3)
                normal = normals[index]
                local_normal = rotation.T @ normal
                distances = vertices @ local_normal
                depth = distances.min()
                local_center = np.array([0.021 if index == 0 else 0.018, 0, 0])
                point = data.xpos[body] + rotation @ local_center
                point += normal * (depth - local_center @ local_normal)
                axis = rotation[:, 0]
                pointing = -0.6 * normal + np.array([0, 0, -0.8])
                if self.side == "left":
                    pointing = -0.5 * normal + np.array([0, -0.82, -0.20])
                errors[index, :3] = goals[index] - point
                errors[index, 3:] = 0.007 * np.cross(axis, pointing)
                offset = 6 * index
                mujoco.mj_jac(model, data, jacobian[offset:offset + 3],
                              jacobian[offset + 3:offset + 6], point, body)
                jacobian[offset + 3:offset + 6] *= 0.007
            reduced = jacobian[:, self.dofs]
            task_error = errors.reshape(-1)
            if self.side == "left":
                rows, gaps = self._avoid_barrel()
                if rows:
                    reduced = np.vstack((reduced, rows))
                    task_error = np.r_[task_error, gaps]
            prior = 0.02 * (self.reference - self.pose) + 0.04 * (previous - self.pose)
            for _active in range(4):
                delta = prior + reduced.T @ np.linalg.solve(
                    reduced @ reduced.T + 0.000035 * np.eye(len(task_error)),
                    task_error - reduced @ prior,
                )
                blocked = ((self.pose <= self.bounds[:, 0] + 1e-6) & (delta < 0)
                           | (self.pose >= self.bounds[:, 1] - 1e-6) & (delta > 0))
                if not blocked.any():
                    break
                reduced[:, blocked] = 0
                prior[blocked] = 0
            self.pose = np.clip(self.pose + np.clip(delta, -0.09, 0.09), *self.bounds.T)
        self.residual = float(np.max(np.linalg.norm(errors[:, :3], axis=1)))
        return self.pose.copy()


def _seed(side: str) -> np.ndarray:
    if side == "left":
        arm = [0.06, -1.14, 0.17, -1.45, 1.39, 0.42, -0.55]
        thumb = [0.65, -0.29, 0.22, 0.01, 0.73]
        index = [0.46, 0.05, 0.71, 0.63]
    else:
        arm = [0.03, -0.81, -0.18, -0.89, -0.53, -0.42, -0.51]
        thumb = [0.87, -0.3, 0.61, 0.17, 0.92]
        index = [0.53, -0.22, 0.63, 0.70]
    return np.array(arm + thumb + index + [0.1, 0, 0.27, 0.22] * 2 + [0.1, 0.1, 0, 0.27, 0.22])


class ReadyPoseError(ValueError):
    """A sampled ready pose is unreachable or outside the head view."""


def ready_pose(model: mujoco.MjModel, open_fingers: np.ndarray,
               target: ReadyTarget = ReadyTarget()) -> tuple[float, ...]:
    """Fit a mirrored, relaxed open pose for one episode, without moving the camera.

    Args:
        model: Fixed white S2 robot. Its default pose and assets are unchanged.
        open_fingers: Source end-of-video median Sharpa angles [2,22] in radians.
        target: Paired palm position and outward wrist yaw in the fixed S2 frame.

    Returns:
        Native 58-joint qpos for both this episode's reset and return.

    Raises:
        ValueError: Invalid source measurements.
        ReadyPoseError: Unreachable pose or clipped landmarks.
    """
    if open_fingers.shape != (2, 22) or not np.isfinite(open_fingers).all():
        raise ValueError("Expected finite relaxed finger estimates [2,22]")
    data = mujoco.MjData(model)
    for index, side in enumerate(("left", "right")):
        solver = PadIK(model, side, _seed(side))
        fingers = 0.7 * open_fingers[index] + 0.3 * solver.reference[7:]
        fingers[[6, 10, 14, 19]] = [-0.055, 0, 0.04, 0.09]
        data.qpos[solver.qpos[7:]] = np.clip(fingers, *solver.bounds[7:].T)
        palm = target.palms()[index]
        offsets = np.array([[0, 0, 0], [0.005, -0.124, 0.001], [0.113, -0.112, 0.051],
                            [0.130, -0.105, 0.030], [0.136, -0.074, -0.019]])
        yaw = np.deg2rad(target.yaw_deg)
        offsets[:, :2] = offsets[:, :2] @ np.array([
            [np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        if side == "right":
            offsets[:, 1] *= -1
        targets = palm + offsets
        bodies = [model.body(f"{side}_{part}").id for part in
                  ("hand_C_MC", "thumb_DP", "index_DP", "middle_DP", "pinky_DP")]

        def residual(arm: np.ndarray) -> np.ndarray:
            data.qpos[solver.qpos[:7]] = arm
            mujoco.mj_kinematics(model, data)
            return np.r_[(data.xpos[bodies] - targets).ravel(), 0.012 * (arm - solver.reference[:7])]

        fit = least_squares(residual, solver.reference[:7], bounds=solver.bounds[:7].T, max_nfev=90)
        if not fit.success or np.max(np.abs(residual(fit.x)[:15])) > 0.04:
            raise ReadyPoseError(f"Unreachable {side} ready posture")
        data.qpos[solver.qpos[:7]] = fit.x
    mujoco.mj_forward(model, data)
    pixels = project_hands(model, data)
    if not hands_framed(pixels):
        raise ReadyPoseError(f"Ready hands outside the S2 head view: {pixels.tolist()}")
    return tuple(data.qpos[:58].tolist())


def plan_contacts(model: mujoco.MjModel, data: mujoco.MjData, plan: GraspPlan,
                  hand_prior: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Plan two hands in robot qpos order; return knot times and 58-joint targets."""
    bottle = data.body("bottle").xpos.copy()
    cap = data.body("cap").xpos.copy()
    barrel = model.geom("bottle_geom_1")
    support = bottle + [0, 0, plan.support_height * (barrel.pos[2] + barrel.size[1])]
    pinch = cap - [0, 0, plan.pinch_depth + 0.001]
    radius = float(barrel.size[0])
    cap_radius = float(model.geom("cap_geom_24").size[0])
    if hand_prior is not None and (hand_prior.shape != (2, 22) or not np.isfinite(hand_prior).all()):
        raise ValueError("Expected finite left/right finger priors in radians, shape (2, 22)")
    if (not 0 <= plan.prior_weight <= 1 or plan.strokes < 1 or plan.stroke_s <= 0
            or plan.pinch_sweep <= 0 or not 0 < plan.support_height < 1):
        raise ValueError("Invalid prior weight, stroke schedule or grip height")
    solvers = []
    for side_index, side in enumerate(("left", "right")):
        seed = _seed(side)
        if hand_prior is not None:
            seed[7:] += plan.prior_weight * (hand_prior[side_index] - seed[7:])
        solvers.append(PadIK(model, side, seed))
    left, right = solvers
    left.scratch.qpos[:] = data.qpos
    left.solve(support, plan.support_angle, radius - plan.support_squeeze, 70)
    left.solve(support, plan.support_angle, radius + 0.016)
    approach = np.array([-0.025, plan.approach_y, 0.01])
    left_approach = left.solve(support + approach, plan.support_angle, radius + 0.018, 40)
    left_keys = [(0, data.qpos[left.qpos]), (0.18, data.qpos[left.qpos]),
                 (2.4, left_approach)]
    for fraction in np.linspace(0.1, 0.9, 9):
        goal = support + (1 - fraction) * approach
        pose = left.solve(goal, plan.support_angle, radius + 0.016)
        left_keys.append((2.4 + 0.85 * fraction, pose))
    left_open = left.solve(support, plan.support_angle, radius + 0.016)
    left_closed = left.solve(support, plan.support_angle, radius - plan.support_squeeze, 50)
    left_keys.extend([(3.25, left_open), (3.8, left_closed)])
    start = plan.pinch_start
    right.solve(pinch, start, cap_radius, 60)
    open_pose = right.solve(pinch, start, cap_radius + 0.012)
    high_pose = right.solve(pinch + [0, 0, 0.069], start, cap_radius + 0.012, 35)
    right_keys = [(0, data.qpos[right.qpos]), (1.05, data.qpos[right.qpos]),
                  (3.55, high_pose), (4.1, open_pose)]
    right.pose = open_pose.copy()
    turn_start = 4.45
    for stroke in range(plan.strokes):
        for fraction in np.linspace(0, 1, 17):
            rotation = plan.pinch_sweep * (stroke + fraction)
            target = pinch + [0, 0, rotation * 0.0054 / (2 * np.pi)]
            angle = start + fraction * plan.pinch_sweep
            pose = right.solve(target, angle, cap_radius - plan.pinch_squeeze)
            right_keys.append((turn_start + 0.62 * plan.stroke_s * fraction, pose))
        if stroke < plan.strokes - 1:
            for fraction in np.linspace(0, 1, 13):
                angle = start + (1 - fraction) * plan.pinch_sweep
                pose = right.solve(target, angle, cap_radius + 0.012)
                right_keys.append((turn_start + (0.72 + 0.18 * fraction) * plan.stroke_s, pose))
            turn_start += plan.stroke_s
    finish = right_keys[-1][0]
    above_table = np.array([plan.place_x, plan.place_y, 0.02])
    for elapsed, offset in ((0.65, [0, 0, 0.048]), (1.4, [0, -0.14, 0.065]),
                            (2.1, above_table)):
        pose = right.solve(target + offset, angle, cap_radius - plan.pinch_squeeze, 40)
        right_keys.append((finish + elapsed, pose))
    placement = bottle + [plan.place_x, plan.place_y, plan.place_height]
    for fraction in np.linspace(0.1, 1, 10):
        goal = (target + above_table) * (1 - fraction) + placement * fraction
        pose = right.solve(goal, angle, cap_radius - plan.pinch_squeeze)
        right_keys.append((finish + 2.1 + 1.9 * fraction, pose))
    release = placement + [0, 0, plan.release_lift]
    right_keys.extend([(finish + 4.35, right.solve(release, angle, cap_radius + 0.015)),
                       (finish + 5.2, right.solve(placement + [0, -0.08, 0.12], angle, cap_radius + 0.016, 50)),
                       (finish + 7.7, data.qpos[right.qpos])])
    left_keys.extend([(finish + 2.1, left_closed), (finish + 2.7, left_open),
                      (finish + 3.6, left_approach), (finish + 7.7, data.qpos[left.qpos])])
    if np.any(data.qpos[:58]):
        left_keys.append((finish + 8.1, data.qpos[left.qpos]))
        right_keys.append((finish + 8.1, data.qpos[right.qpos]))
    times = np.unique([time for time, _ in left_keys + right_keys])
    poses = np.zeros((len(times), model.nu))
    for solver, keys in zip(solvers, (left_keys, right_keys)):
        knots, targets = zip(*keys)
        poses[:, solver.qpos] = PchipInterpolator(knots, targets)(times)
    return times, poses


def drive_contacts(model: mujoco.MjModel, data: mujoco.MjData, times: np.ndarray,
                   poses: np.ndarray, stop_s: float | None = None, *,
                   start_ms: int = 0,
                   observe: Callable[[int, mujoco.MjData], None] | None = None,
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Integrate bounded 1 kHz servo commands over a continuous interval.

    Args:
        model: S2 model with passive bottle and cap.
        data: Live state at start_ms, advanced in place.
        times: Absolute target knot times in seconds.
        poses: Robot targets in native qpos order, in radians.
        stop_s: Optional exclusive command boundary in seconds.
        start_ms: First command index when continuing the same physical rollout.
        observe: Read solved contacts for an interval after stepping it.

    Returns:
        Commands and states, including both boundary states.
    """
    end_ms = round(1000 * (min(stop_s, times[-1]) if stop_s is not None else times[-1]))
    horizon = end_ms - start_ms
    if horizon < 0 or (start_ms and not np.isclose(data.time, start_ms / 1000)):
        raise ValueError("Inconsistent continuation clock")
    if not np.isclose(model.opt.timestep, 0.001) or model.neq or np.any(model.body_gravcomp):
        raise ValueError("Expected passive 1 kHz model without constraints or gravity compensation")
    curve = PchipInterpolator(times, poses)
    indices = model.actuator_trnid[:, 0]
    addresses = model.jnt_qposadr[indices]
    dofs = model.jnt_dofadr[indices]
    clock = np.arange(start_ms, end_ms) * 0.001
    goals = curve(clock)[:, addresses]
    velocities = curve(clock, 1)[:, addresses]
    gains = model.actuator_gainprm[:, 0]
    damping = -model.actuator_biasprm[:, 2]
    compensation = (damping + model.dof_damping[dofs]) * velocities
    compensation += model.dof_frictionloss[dofs] * np.tanh(velocities / 0.05)
    states = np.empty((horizon + 1, model.nq))
    controls = np.empty((horizon, model.nu))
    states[0] = data.qpos
    for step in range(horizon):
        if data.warning.number.any() or data.xfrc_applied.any() or data.qfrc_applied.any():
            raise RuntimeError(f"Unexpected external force or solver warning at {step}")
        desired = goals[step] + (compensation[step] + data.qfrc_bias[dofs]) / gains
        offset = data.qpos[addresses] + damping * data.qvel[dofs] / gains
        limits = 0.8 * model.actuator_forcerange / gains[:, None] + offset[:, None]
        data.ctrl[:] = np.clip(np.clip(desired, *limits.T), *model.actuator_ctrlrange.T)
        controls[step] = data.ctrl
        mujoco.mj_step(model, data)
        if observe is not None:
            observe(start_ms + step, data)
        states[step + 1] = data.qpos
    if data.warning.number.any() or not np.isfinite(states).all():
        raise RuntimeError("Invalid terminal state or simulation warning")
    return controls, states
