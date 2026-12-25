"""Sharpa Wave contact primitives for the calibrated folding stand.

The human wrist supplies the grasp seed and turning reference. The grasp family,
finger synergies and sweep are task-specific priors, not learned from the video.
Only the two hands are posed here; all mechanism motion comes from dynamics.
"""

from copy import deepcopy
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from ego2skill.tools.geometry import Scene
from ego2skill.tools.motion import quaternion, rotation


@dataclass(frozen=True)
class Grasp:
    """A solved world wrist (xyz, wxyz), finger angles and initial rail origin."""

    command: np.ndarray
    origin: np.ndarray


def _geometry(scene: Scene, name: str) -> np.ndarray:
    model = scene.m
    body = model.body(name).id
    indices = np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0))
    if not len(indices):
        raise ValueError(f"No collision geometry on {name}")
    return indices


def solve_grasp(scene: Scene, draft: dict) -> Grasp:
    """Solve opposing signed surface constraints on the initial right rail.

    Args:
        scene: Disposable scene at the prepared initial state, mutated in place.
        draft: Frozen calibrated two-hand HaWoR program in Sharpa joint order.

    Returns:
        A palm and thumb contact solution with a free span for the driving fingers.

    Raises:
        ValueError: The plan, joint limits or reachable contact family do not fit.
    """
    if not np.allclose(draft["interval"], [0, 188 / 30], rtol=0, atol=1e-9):
        raise ValueError("This primitive is calibrated for the 189-frame stand demonstration")
    expected = {"left": [("leftArm", 2.5), ("rightArm", 2.5)],
                "right": [("rightRail", 0.), ("leftRail", .433)]}
    for side, phases in expected.items():
        hand = draft["hands"][side]
        if [(item["object"], item["grasp"]) for item in hand["phases"]] != phases:
            raise ValueError(f"Unexpected {side} phase schedule")
        if hand["joint_names"] != scene.hand(side)["names"] or len(hand["joint_names"]) != 22:
            raise ValueError(f"Expected Sharpa joint order on {side}")
        if any(key in hand for key in ("grips", "grip", "operations")):
            raise ValueError("Expected an unmodified IK draft without controllers")
    source = draft["hands"]["right"]
    if source["phases"][1]["release"] != 2.1 or not source["phases"][0]["initially_held"]:
        raise ValueError("Expected initial right support and squeeze ending at 2.1 s")
    rail = scene.d.body("rightRail")
    origin = rail.xpos.copy()
    basis = rail.xmat.reshape(3, 3).copy()
    surface = scene.m.geom("rightRail_geom_0").id
    palm = _geometry(scene, "right__right_hand_C_MC")
    thumb = _geometry(scene, "right__right_thumb_MC")
    reference = np.asarray(source["poses"][0])
    seed = reference[:3] + basis @ np.array([.022277, -.061312, -.029381])
    correction = Rotation.from_rotvec(basis @ [-.070158, -.032370, -.829544])
    orientation = quaternion(correction * rotation(reference[3:]))
    fingers = np.array([.94, .1, .96, -.3, .05, .38, -.08, .18, .45, .38, .02, .18,
                        .45, .38, .07, .18, .45, 0., .38, .15, .18, .45])
    position = seed.copy()

    def constraint(value: float, *, pad: np.ndarray, wrist: bool) -> float:
        if wrist:
            position[:] = seed + value * basis[:, 1]
        else:
            fingers[1] = value
        scene.pose("right", position, orientation, fingers)
        gap = min(mujoco.mj_geomDistance(scene.m, scene.d, int(index), surface, .05, None)
                  for index in pad)
        return gap + .000025

    offset = brentq(lambda value: constraint(value, pad=palm, wrist=True), -.004, .004)
    position[:] = seed + offset * basis[:, 1]
    fingers[1] = brentq(lambda value: constraint(value, pad=thumb, wrist=False), -.05, .22)
    scene.pose("right", position, orientation, fingers)
    if any(contact.dist < -.005 for contact in scene.d.contact):
        raise ValueError("Initial grasp failed full-mesh clearance")
    return Grasp(np.r_[position, orientation, fingers], origin)


def _commands(hand: dict, times: np.ndarray, values: np.ndarray) -> None:
    hand.update(time=times.tolist(), poses=values[:, :7].tolist(), joints=values[:, 7:].tolist())


def squeeze(draft: dict, grip: Grasp, preload: float, yaw_weight: float) -> dict:
    """Generate a continuous grip, asymmetric finger curl and suspended turn.

    Args:
        draft: Original program, never modified.
        grip: Contact IK solution.
        preload: Extra thumb adduction in radians after first contact.
        yaw_weight: Blend from tracked wrist rotation to a gravity-preserving turn.

    Returns:
        A program with right hand commands and the left hand waiting at its start.
    """
    program = deepcopy(draft)
    source = program["hands"]["right"]
    times = np.array([0., .06, .433, .64, 1., 1.4, 1.85, 2.1, 2.5, 3., 3.5, 4.,
                      4.5, 5., 5.4, 5.8, draft["interval"][1]])
    values = np.tile(grip.command, (len(times), 1))
    values[1:, 8] += preload
    index = [[.36, .38, .4], [.26, .83, .72], [.13, 1.28, 1.], [.08, 1.73, 1.2]]
    others = [[.42, .36, .86], [.36, .89, .88], [.23, 1.38, 1.12], [.22, 1.73, 1.36]]
    for base in (12, 16, 20, 25):
        columns = [base, base + 2, base + 3]
        values[3:7, columns] = index if base == 12 else others
        values[7:, columns] = values[6, columns]
    frames = np.rint(np.interp(np.maximum(times, 2.1), source["time"], np.arange(len(source["time"])))).astype(int)
    tracked = rotation(np.asarray(source["poses"])[frames, 3:])
    relative = tracked * tracked[0].inv()
    progress = np.clip((times - 2.1) / 3.2, 0, 1)
    yaw = Rotation.from_euler("z", progress[:, None] * 1.42)
    turn = Rotation.from_rotvec((relative * yaw.inv()).as_rotvec() * (1 - yaw_weight)) * yaw
    values[:, 3:7] = quaternion(turn * rotation(grip.command[3:7]))
    values[:, :3] = grip.origin + turn.apply(grip.command[:3] - grip.origin)
    values[:, :3] += progress[:, None] * [-.043, .012, .04]
    _commands(source, times, values)
    left = program["hands"]["left"]
    waiting = np.r_[left["poses"][0], left["joints"][0]]
    _commands(left, times[[0, -1]], np.tile(waiting, (2, 1)))
    return program


def fold(program: dict, clock: np.ndarray, rails: np.ndarray, gap: float, reach: float,
         angle: float) -> dict:
    """Sweep both arm tips using the unassisted right-hand rollout as a reference.

    Args:
        program: Squeeze candidate with frozen phases.
        clock: Simulated seconds for each reference sample.
        rails: Measured right rail world poses of shape (N, 7), xyz metres and wxyz.
        gap: Palm surface offset along the arm normal in metres.
        reach: Distance along the arm in metres.
        angle: Final sweep angle in radians; this is not a mechanism command.

    Returns:
        A copy containing a left hand approach, coordinated sweep and withdrawal.
    """
    candidate = deepcopy(program)
    left = candidate["hands"]["left"]
    end = program["interval"][1]
    profile = np.array([[2.08, .78, .028], [2.38, .78, .021], [2.5, .78, .012],
                        [2.7, .80, 0], [3., .89, 0], [3.4, 1.12, 0], [3.8, 1.46, 0],
                        [4.3, 1.83, 0], [4.9, 2.12, 0], [5.5, angle, 0],
                        [5.68, angle, .008], [6.1, angle, .045], [end, angle, .06]])
    times = np.r_[0., 1.44, 1.91, np.arange(2.08, end - .01, .06), end]
    angles = np.interp(times, profile[:, 0], profile[:, 1])
    clearances = np.interp(times, profile[:, 0], profile[:, 2])
    values = np.zeros((len(times), 29))
    values[:, 7:12] = [.18, .02, .16, .1, .1]
    values[:2] = np.r_[left["poses"][0], left["joints"][0]]
    across = Rotation.from_matrix([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    for index in range(3, len(times)):
        pose = rails[np.argmin(np.abs(clock - times[index]))]
        rail = rotation(pose[3:])
        hinge = pose[:3] + rail.apply([0, -.0174, .02417])
        frame = rail * Rotation.from_euler("x", angles[index])
        wrist = frame * across
        values[index, :3] = hinge + frame.apply([0, gap + clearances[index], reach])
        values[index, :3] -= wrist.apply([0, 0, .172])
        values[index, 3:7] = quaternion(wrist)
    values[2] = values[3]
    values[2, :3] += [-.135, -.076, .04]
    approach = np.clip((2.35 - times[3:]) / .27, 0, 1)
    values[3:, :3] += approach[:, None] * [-.109, 0, .026]
    withdrawal = np.clip((times - 5.75) / .52, 0, 1)
    values[:, :3] += withdrawal[:, None] * [-.13, -.015, -.035]
    _commands(left, times, values)
    return candidate
