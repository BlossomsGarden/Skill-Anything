"""Render 20 Hz S2 commands with measured post-command states from 1 kHz physics."""

import argparse
from itertools import chain
import json
from pathlib import Path

import cv2
import h5py
import mujoco
import numpy as np

from ego2skill.tools.io import file_hash, read
from .replay import CAMERAS, SITES, _verify
from .s2 import _layout
from .tacmap import Tacmap


def _probe(model: mujoco.MjModel, layout: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate a diagnostic command for each complete 50-step interval."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand_start").id)
    frames = []
    targets = []
    next_frames = []
    for step in range(1700):
        if step % 50 == 0:
            command = np.clip(np.zeros(58), *np.asarray(layout["bounds_rad"]).T)
            wave = 0.02 * (1 - np.cos(step * np.pi / 850))
            command[[0, 7, 22, 44]] += wave
            data.ctrl[layout["control_indices"]] = command
            frames.append(data.qpos.copy())
            targets.append(command)
        mujoco.mj_step(model, data)
        if data.warning.number.any() or not np.isfinite(data.qpos).all():
            raise ValueError(f"Integration fault at step {step}")
        if (step + 1) % 50 == 0:
            next_frames.append(data.qpos.copy())
    commands = np.stack(targets)
    return np.stack(frames), commands, commands.copy(), np.stack(next_frames)


def _samples(trial: Path, model: mujoco.MjModel,
             layout: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select applied and planned 20 Hz controls with states 50 steps later."""
    with np.load(trial / "trajectory.npz", allow_pickle=False) as archive:
        if archive["joint_names"].tolist() != layout["active"]:
            raise ValueError("Expected applied S2 controls in policy joint order")
        controls = archive["ctrl"]
        targets = archive["joint_targets_rad"]
        clock = archive["time_s"]
        positions = archive["qpos"]
        if (positions.shape != (len(controls) + 1, model.nq)
                or controls.shape != targets.shape or controls.shape != (len(controls), 58)
                or clock.shape != (len(positions),)
                or not np.allclose(clock, np.arange(len(clock)) / 1000, rtol=0, atol=1e-8)):
            raise ValueError("Expected aligned 1 kHz S2 states, applied controls, and planned targets")
        complete = len(controls) // 50
        if complete < 33 or not np.allclose(
                controls[:complete * 50].reshape(complete, 50, 58),
                controls[::50][:complete, None, :], rtol=0, atol=1e-12):
            raise ValueError("Applied commands vary inside a 20 Hz policy interval")
        indices = np.arange(0, len(controls) - 49, 50)
        return positions[indices], controls[indices], targets[indices], positions[indices + 50]


def _evidence(trial: Path, probe: bool) -> dict[str, str]:
    """Verify one reviewed trial and bind its complete recording evidence."""
    evidence = {} if probe else _verify(trial)
    if not probe:
        manifest = trial / "evidence.json"
        verdict = read(trial / "review/verdict.json")
        if verdict.get("evidence_sha256") != file_hash(manifest):
            raise ValueError("S2 review does not cover this trial")
        hashes = read(manifest)
        for name in ("program.json", "recipe.json", "audit.json", "tips.json", "tip_points.npz",
                     "keyframes.jpg", "interaction_results.json", "replay.json"):
            if hashes[name] != file_hash(trial / name):
                raise ValueError(f"Changed S2 evidence: {name}")
        evidence["evidence.json"] = file_hash(manifest)
    return evidence


class Recorder:
    """Reuse a compiled S2 scene, tactile maps, and renderer across recordings.

    Args:
        sensor_dir: Directory containing the Sharpa fingertip sensor grids.

    The renderer is closed on exit. Each call still verifies its own trial and
    constructs fresh MuJoCo data before writing an exclusive output file.
    """

    def __init__(self, sensor_dir: Path) -> None:
        self.sensor_dir = sensor_dir
        self.scene_hash: str | None = None
        self.model: mujoco.MjModel | None = None
        self.layout: dict | None = None
        self.sensor: Tacmap | None = None
        self.renderer: mujoco.Renderer | None = None

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the renderer before replacing the scene or ending a batch."""
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self.scene_hash = None
        self.model = None
        self.layout = None
        self.sensor = None

    def _scene(self, trial: Path, scene_hash: str) -> None:
        if self.scene_hash == scene_hash:
            return
        self.close()
        model = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
        layout = _layout(model)
        sensor = Tacmap(model, self.sensor_dir)
        renderer = mujoco.Renderer(model, height=256, width=320)
        self.model = model
        self.layout = layout
        self.sensor = sensor
        self.renderer = renderer
        self.scene_hash = scene_hash

    def record(self, trial: Path, output: Path, probe: bool = False) -> None:
        """Sample applied controls at 20 Hz with measured joints 50 ms later.

        The final incomplete interval, if present, has no 20 Hz next state and
        is excluded. Each interval integrates the original 1 kHz control stream;
        the sampled control is not assumed constant over that interval. The
        planned target is stored separately. Terminal camera and tactile rows
        are rendered from the last real post-command state. The current scene
        is reused when its hash matches.

        Args:
            trial: Reviewed S2 trial directory (or an explicit non-training probe).
            output: New HDF5 path; an existing file is never overwritten.
            probe: Record an unreviewed integration probe, marked in the output.

        Raises:
            ValueError: Evidence, scene, trajectory, or rendered observations fail validation.
        """
        trial = trial.resolve(strict=True)
        evidence = _evidence(trial, probe)
        scene_hash = evidence.get("scene.mjb") or file_hash(trial / "scene.mjb")
        self._scene(trial, scene_hash)
        model = self.model
        layout = self.layout
        sensor = self.sensor
        renderer = self.renderer
        if (read(trial / "layout.json") != layout or not model.actuator_forcelimited.all()
                or model.opt.timestep != 0.001 or not read(trial / "audit.json").get("training_physics")):
            raise ValueError("Expected the fixed S2 training scene with audited actuator limits")
        if not probe and read(trial / "audit.json").get("control_interval_ms") != 50:
            raise ValueError("Training recordings require an audited 20 Hz held-control rollout")
        frames, commands, targets, next_frames = (
            _probe(model, layout) if probe else _samples(trial, model, layout)
        )
        count = len(frames)
        lower, upper = model.actuator_ctrlrange[layout["control_indices"]].T
        planned_lower, planned_upper = np.asarray(layout["bounds_rad"]).T
        if (count < 33 or next_frames.shape != frames.shape or commands.shape != (count, 58)
                or targets.shape != commands.shape
                or not np.array_equal(next_frames[:-1], frames[1:])
                or not np.isfinite(frames).all()
                or not np.isfinite(next_frames).all() or not np.isfinite(commands).all()
                or not np.isfinite(targets).all()
                or (commands < lower).any() or (commands > upper).any()
                or (targets < planned_lower - 1e-10).any()
                or (targets > planned_upper + 1e-10).any()):
            raise ValueError("Invalid state or out-of-bounds S2 command")
        data = mujoco.MjData(model)
        with h5py.File(output, "x") as archive:
            archive.attrs["schema"] = "s2_touchwam_recording_v2"
            archive.attrs["probe"] = probe
            archive.attrs["evidence"] = json.dumps(evidence)
            archive["time/seconds"] = np.arange(count) / 20
            archive["time/next_seconds"] = (np.arange(count) + 1) / 20
            archive["robot/joint_names"] = np.asarray(layout["active"], dtype="S")
            archive["robot/qpos"] = frames[:, layout["qpos_indices"]]
            archive["robot/next_qpos"] = next_frames[:, layout["qpos_indices"]]
            archive["action/commanded"] = commands
            archive["action/planned_targets_rad"] = targets
            if not probe:
                with np.load(trial / "trajectory.npz", allow_pickle=False) as rows:
                    steps = len(rows["ctrl"])
                    if (rows["direct_contact_force"].shape != (steps + 1, 2, 8)
                            or rows["qvel"].shape != (steps + 1, model.nv)
                            or rows["drive_torque_nm"].shape != (steps, 58)):
                        raise ValueError("Misaligned 1 kHz S2 contact, velocity, or drive torque rows")
                    archive["robot/hand_names"] = rows["hands"].astype("S")
                    archive["robot/part_names"] = rows["objects"].astype("S")
                    archive["robot/contact_normal_n"] = rows["direct_contact_force"][::50][:count]
                    joints = model.actuator_trnid[layout["control_indices"], 0]
                    archive["robot/joint_velocity_rad_s"] = rows["qvel"][::50, model.jnt_dofadr[joints]][:count]
                    archive["action/drive_torque_nm"] = rows["drive_torque_nm"][::50][:count]
            images = [archive.create_dataset(f"cameras/{camera}/rgb", (count + 1,), dtype=h5py.vlen_dtype(np.uint8))
                      for camera in CAMERAS]
            maps = [archive.create_dataset(f"robot/tactile/tacmap/{site}", (count + 1, 240, 240), dtype="u1",
                                           chunks=(1, 240, 240), compression="gzip", compression_opts=1)
                    for site in SITES]
            for row, frame in enumerate(chain(frames, next_frames[-1:])):
                data.qpos[:] = frame
                mujoco.mj_forward(model, data)
                for dataset, tactile in zip(maps, sensor.sample(data), strict=True):
                    dataset[row] = tactile
                for dataset, camera in zip(images, layout["cameras"], strict=True):
                    renderer.update_scene(data, camera=camera)
                    rgb = renderer.render()
                    success, encoded = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if not success or not rgb.any():
                        raise ValueError(f"Invalid camera {camera} at row {row}")
                    dataset[row] = encoded
            archive.attrs["complete"] = True


def main() -> None:
    """Write a single private HDF5 episode; probe recordings are never accepted for training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, type=Path)
    parser.add_argument("--sensor-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    with Recorder(args.sensor_dir) as recorder:
        recorder.record(args.trial, args.output, probe=args.probe)


if __name__ == "__main__":
    main()
