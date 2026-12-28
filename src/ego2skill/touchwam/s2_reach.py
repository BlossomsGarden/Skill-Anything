"""Screen a transformed teacher trajectory for S2 palm reach and arm collisions, not task success."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from ego2skill.tools.io import read, write
from .s2 import _layout


def _solve(model: mujoco.MjModel, data: mujoco.MjData, body: int, joints: np.ndarray,
           position: np.ndarray, rotation: np.ndarray) -> bool:
    lower, upper = model.jnt_range[joints].T
    addresses = model.jnt_qposadr[joints]
    jacobian = np.empty((6, model.nv))
    error = np.empty(6)
    for _ in range(80):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        error[:3] = position - data.xpos[body]
        mujoco.mju_subQuat(error[3:], rotation, data.xquat[body])
        error[3:] = data.xmat[body].reshape(3, 3) @ error[3:] * 0.15
        if np.linalg.norm(error) < 1e-5:
            return True
        mujoco.mj_jacBody(model, data, jacobian[:3], jacobian[3:], body)
        matrix = jacobian[:, model.jnt_dofadr[joints]]
        matrix[3:] *= 0.15
        change = matrix.T @ np.linalg.solve(matrix @ matrix.T + np.eye(6) * 1e-4, error)
        data.qpos[addresses] = np.clip(data.qpos[addresses] + change / max(1, abs(change).max() / 0.25),
                                       lower, upper)
    return False


def _rotate(quat: np.ndarray, source: np.ndarray) -> np.ndarray:
    result = np.empty(4)
    mujoco.mju_mulQuat(result, quat, source)
    return result


def main() -> None:
    """Follow the source palms at 20 Hz; report first failure without publishing demonstration labels."""
    from .replay import _verify

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--yaw-deg", type=float, required=True)
    parser.add_argument("--translation", type=float, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    evidence = _verify(args.trial)
    model = mujoco.MjModel.from_binary_path(str(args.scene / "scene.mjb"))
    reference = mujoco.MjModel.from_binary_path(str(args.trial / "scene.mjb"))
    audit = read(args.scene / "audit.json")
    layout = _layout(model)
    if not audit.get("training_physics") or not np.isclose(audit["stand_translation_m"][2], args.translation[2]):
        raise ValueError("Use a training scene with the same table height")
    data = mujoco.MjData(model)
    teacher = mujoco.MjData(reference)
    with np.load(args.trial / "trajectory.npz") as archive:
        frames = archive["qpos"][::50]
        if not np.allclose(archive["time_s"][::50], np.arange(len(frames)) / 20):
            raise ValueError("Expected a 1 kHz reference")
    half = np.deg2rad(args.yaw_deg) / 2
    quat = np.array([np.cos(half), 0., 0., np.sin(half)])
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    rotation = matrix.reshape(3, 3)
    rng = np.random.default_rng(45)
    arms = set(audit["training_physics"]["collision_bodies"])
    result = dict(source=evidence, yaw_deg=args.yaw_deg, translation_m=args.translation, total=len(frames),
                  passed_frames=0, physical_task_validated=False,
                  neutral_for_screening_only=[name for name in layout["active"][14:]
                                              if name.endswith(("thumb_MCP_AA", "pinky_CMC"))])
    for row, frame in enumerate(frames):
        teacher.qpos[:] = frame
        mujoco.mj_forward(reference, teacher)
        for index in range(58, model.njnt):
            name = model.joint(index).name
            data.joint(name).qpos[:] = teacher.joint(name).qpos
        stand = data.joint("rightRail_free").qpos
        stand[:3] = rotation @ stand[:3] + args.translation
        stand[3:] = _rotate(quat, stand[3:])
        for name in layout["active"][14:]:
            if name in result["neutral_for_screening_only"]:
                continue
            prefix = name.split("_")[0]
            data.joint(name).qpos[:] = teacher.joint(f"{prefix}__{name}").qpos
        failure = None
        for side, suffix in (("left", "L"), ("right", "R")):
            body = model.body(f"{side}_hand_C_MC").id
            palm = teacher.body(f"{side}__{side}_hand_C_MC")
            joints = np.array([model.joint(name).id for name in layout["groups"][f"arm_{suffix}"]])
            lower, upper = model.jnt_range[joints].T
            for _ in range(48 if row == 0 else 1):
                if row == 0:
                    data.qpos[model.jnt_qposadr[joints]] = rng.uniform(lower, upper)
                if not _solve(model, data, body, joints, rotation @ palm.xpos + args.translation,
                              _rotate(quat, palm.xquat)):
                    failure = f"{side}: IK residual"
                    continue
                mujoco.mj_forward(model, data)
                pairs = [tuple(model.body(model.geom_bodyid[geom]).name for geom in contact.geom)
                         for contact in data.contact]
                conflicts = sorted({pair for pair in pairs if arms.intersection(pair)})
                if side == "left":
                    conflicts = [pair for pair in conflicts if any(name.endswith("_L") for name in pair)
                                 and not any(name.endswith("_R") or name.startswith("right_") for name in pair)]
                if conflicts:
                    failure = f"{side}: {conflicts}"
                    continue
                failure = None
                break
            if failure:
                break
        if failure:
            result["first_failure"] = failure
            break
        result["passed_frames"] += 1
    write(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
