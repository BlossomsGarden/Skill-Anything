"""Record passive bottle-cap release probes and optional rendered evidence.

An external bounded pose spring represents the left-hand bottle hold while
cap wrenches exercise the passive neck interface. These are asset checks,
not robot actions or demonstrations. Success requires measured clearance.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .bottle import load_variant, variant_path
from .bottle_randomization import EpisodeSample, VARIANTS, reset_episode, sample_episode
from .bottle_task import BottleUnscrewingTask


LOADS = {
    "idle": (0.0, 0.0),
    "pull": (2.0, 0.0),
    "reverse": (0.25, -0.005),
    "release": (0.25, 0.005),
}
STEPS = 1800
SETTLE_STEPS = 300
TRACE_STRIDE = 25
MAX_BOTTLE_TRANSLATION_M = 0.03
MAX_BOTTLE_TILT_RAD = 0.2
MIN_RELEASE_TWIST_RAD = 0.5
MAX_REVERSE_TWIST_RAD = 0.5


def _render(model: mujoco.MjModel, data: mujoco.MjData, path: Path) -> None:
    """Render the current model state from a fixed three-quarter view."""
    from PIL import Image

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    # Frame the initial assembly with headroom for the released cap.
    base = model.joint("bottle_free").qpos0[:3]
    lid = model.joint("cap_free").qpos0[:3]
    camera.lookat[:] = (base + lid) / 2
    camera.distance = max(0.57, 0.75 * np.linalg.norm(lid - base)
                          / np.tan(np.deg2rad(model.vis.global_.fovy / 2)))
    camera.azimuth = 135.0
    camera.elevation = -23.0
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        renderer.update_scene(data, camera=camera)
        Image.fromarray(renderer.render()).save(path)


def _case(
    model: mujoco.MjModel,
    task: BottleUnscrewingTask,
    name: str,
    output: Path,
    sample: EpisodeSample | None = None,
) -> dict:
    """Simulate cap load with an explicit bounded bottle fixture and trace both bodies."""
    data = mujoco.MjData(model)
    if sample is None:
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
    else:
        reset_episode(model, data, sample)
    start_z = task.observe(data).cap_position_bottle_m[2]
    start_bottle_pos = data.xpos[task.bottle_id].copy()
    start_bottle_rotation = data.xmat[task.bottle_id].reshape(3, 3).copy()
    bottle_velocity = int(model.joint("bottle_free").dofadr[0])
    cap_id = model.body("cap").id
    angular_velocity = int(model.joint("cap_free").dofadr[0]) + 5
    force, torque = LOADS[name]
    if sample is not None and name in ("reverse", "release"):
        torque = sample.cap_torque_Nm * (-1.0 if name == "reverse" else 1.0)
    peak_rise = 0.0
    peak_bottle_translation = 0.0
    peak_bottle_tilt = 0.0
    peak_pair_contacts = 0
    relative_twist = 0.0
    previous_yaw = task.observe(data).relative_yaw_rad
    first_success = None
    trace = []
    render_errors = {}
    rendered = []

    for step in range(STEPS):
        current_rotation = data.xmat[task.bottle_id].reshape(3, 3)
        rotation_error = 0.5 * np.sum(
            np.cross(current_rotation.T, start_bottle_rotation.T), axis=0
        )
        data.xfrc_applied[task.bottle_id, :3] = np.clip(
            800.0 * (start_bottle_pos - data.xpos[task.bottle_id])
            - 25.0 * data.qvel[bottle_velocity:bottle_velocity + 3], -12.0, 12.0
        )
        data.xfrc_applied[task.bottle_id, 3:] = np.clip(
            2.0 * rotation_error
            - 0.04 * data.qvel[bottle_velocity + 3:bottle_velocity + 6], -0.08, 0.08
        )
        if step > SETTLE_STEPS:
            data.xfrc_applied[cap_id, 2] = force
            data.xfrc_applied[cap_id, 5] = min(
                max(torque - 0.0001 * data.qvel[angular_velocity], min(torque, 0.0)),
                max(torque, 0.0),
            )
        mujoco.mj_step(model, data)
        if data.warning.number.any():
            raise RuntimeError(f"{name}: MuJoCo warning at step {step}")
        observation = task.observe(data)
        yaw_delta = observation.relative_yaw_rad - previous_yaw
        relative_twist += math.atan2(math.sin(yaw_delta), math.cos(yaw_delta))
        previous_yaw = observation.relative_yaw_rad
        rise = observation.cap_position_bottle_m[2] - start_z
        peak_rise = max(peak_rise, rise)
        bottle_axis = data.xmat[task.bottle_id].reshape(3, 3)[:, 2]
        bottle_tilt = math.acos(float(np.clip(bottle_axis[2], -1.0, 1.0)))
        bottle_translation = float(np.linalg.norm(data.xpos[task.bottle_id] - start_bottle_pos))
        peak_bottle_tilt = max(peak_bottle_tilt, bottle_tilt)
        peak_bottle_translation = max(peak_bottle_translation, bottle_translation)
        pair_contacts = sum(
            (int(model.geom_bodyid[contact.geom1]) == task.bottle_id
             and int(model.geom_bodyid[contact.geom2]) == task.cap_id)
            or (int(model.geom_bodyid[contact.geom1]) == task.cap_id
                and int(model.geom_bodyid[contact.geom2]) == task.bottle_id)
            for contact in data.contact
        )
        peak_pair_contacts = max(peak_pair_contacts, pair_contacts)
        if step % TRACE_STRIDE == 0 or observation.success:
            trace.append({
                "step": step,
                "time_s": float(data.time),
                "relative_rise_m": rise,
                "relative_yaw_rad": observation.relative_yaw_rad,
                "accumulated_relative_twist_rad": relative_twist,
                "clearance_m": observation.clearance_m,
                "bottle_tilt_rad": bottle_tilt,
                "bottle_translation_m": bottle_translation,
                "bottle_cap_contacts": pair_contacts,
                "success": observation.success,
            })
        if name == "release" and step == SETTLE_STEPS:
            try:
                _render(model, data, output / "before.png")
                rendered.append("before.png")
            except Exception as exc:
                render_errors["before.png"] = f"{type(exc).__name__}: {exc}"
        if observation.success and first_success is None:
            first_success = step
            if name == "release":
                try:
                    _render(model, data, output / "after.png")
                    rendered.append("after.png")
                except Exception as exc:
                    render_errors["after.png"] = f"{type(exc).__name__}: {exc}"
                break

    observation = task.observe(data)
    if name == "release" and first_success is None:
        render_errors["after.png"] = "No complete cap separation reached"
    retained = name != "release"
    retention_passed = (
        first_success is None and peak_rise < 0.005
        if retained else first_success is not None and observation.clearance_m > 0.0
    )
    contact_passed = peak_pair_contacts > 0
    twist_passed = (
        relative_twist > MIN_RELEASE_TWIST_RAD if name == "release"
        else relative_twist < MAX_REVERSE_TWIST_RAD if name == "reverse"
        else True
    )
    stability_passed = (
        peak_bottle_translation < MAX_BOTTLE_TRANSLATION_M
        and peak_bottle_tilt < MAX_BOTTLE_TILT_RAD
    )
    passed = retention_passed and contact_passed and twist_passed and stability_passed
    return {
        "applied_force_z_N": force,
        "applied_torque_z_Nm": torque,
        "bottle_support": "bounded external pose spring (12 N force, 0.08 Nm torque); asset fixture, not a robot hand",
        "settle_steps": SETTLE_STEPS,
        "timestep_s": float(model.opt.timestep),
        "max_steps": STEPS,
        "peak_relative_rise_m": peak_rise,
        "accumulated_relative_twist_rad": relative_twist,
        "max_bottle_tilt_rad": peak_bottle_tilt,
        "max_bottle_translation_m": peak_bottle_translation,
        "max_bottle_cap_contacts": peak_pair_contacts,
        "limits": {
            "max_bottle_translation_m": MAX_BOTTLE_TRANSLATION_M,
            "max_bottle_tilt_rad": MAX_BOTTLE_TILT_RAD,
            "min_release_twist_rad": MIN_RELEASE_TWIST_RAD,
            "max_reverse_twist_rad": MAX_REVERSE_TWIST_RAD,
        },
        "final_clearance_m": observation.clearance_m,
        "first_success_step": first_success,
        "retention_passed": retention_passed,
        "contact_passed": contact_passed,
        "twist_passed": twist_passed,
        "stability_passed": stability_passed,
        "passed_asset_check": passed,
        "trace": trace,
        "renders": rendered,
        "render_errors": render_errors,
    }


def run_probe(
    variants: tuple[str, ...],
    output: Path,
    randomized_episodes: int = 0,
    seed: int = 0,
) -> dict:
    """Run explicit load counterfactuals and write durable per-variant JSON.

    Args:
        variants: Names of matched bottle/cap assets to check.
        output: New result directory owned by this probe; existing results
            are never overwritten.
        randomized_episodes: Number of additional seeded physical cases.
        seed: Generator seed for randomized cases.

    Returns:
        Summary of per-variant physics and rendering results. Physics checks
        exercise direct wrenches only; they do not validate a robot policy.

    Raises:
        ValueError: A variant or episode count is not supported.
        FileExistsError: The result directory already exists.
        RuntimeError: MuJoCo reports unstable simulation.
    """
    if not variants or any(variant not in VARIANTS for variant in variants):
        raise ValueError(f"Select one or more variants from {VARIANTS}")
    if randomized_episodes < 0:
        raise ValueError("randomized_episodes must be nonnegative")
    output.mkdir(parents=True, exist_ok=False)
    summary = {"schema": "bottle_asset_probe_v1", "robot_demo_validated": False, "variants": {}}
    for variant in variants:
        model, _ = load_variant(variant)
        task = BottleUnscrewingTask(model)
        asset_dir = variant_path(variant).parent
        hashes = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(asset_dir.iterdir()) if path.is_file()
        }
        variant_dir = output / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        cases = {
            name: _case(model, task, name, variant_dir)
            for name in LOADS
        }
        result = {
            "variant": variant,
            "mujoco_version": mujoco.__version__,
            "asset_sha256": hashes,
            "mechanism": "independent free bodies with passive thread/lug contacts",
            "success_condition": "positive full cap collision clearance above bottle opening",
            "physics_passed": all(case["passed_asset_check"] for case in cases.values()),
            "cases": cases,
        }
        (variant_dir / "physics.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        summary["variants"][variant] = {
            "physics_passed": result["physics_passed"],
            "renders": cases["release"]["renders"],
            "render_errors": cases["release"]["render_errors"],
            "physics_json": str(variant_dir / "physics.json"),
        }
    summary["randomized_episodes"] = []
    rng = np.random.default_rng(seed)
    for episode_index in range(randomized_episodes):
        sample = sample_episode(rng, variants)
        model, _ = load_variant(sample.variant)
        task = BottleUnscrewingTask(model)
        episode_dir = output / "randomized" / f"episode-{episode_index:03d}"
        episode_dir.mkdir(parents=True)
        cases = {
            name: _case(model, task, name, episode_dir, sample)
            for name in LOADS
        }
        result = {
            "sample": asdict(sample),
            "robot_demo_validated": False,
            "physics_passed": all(case["passed_asset_check"] for case in cases.values()),
            "cases": cases,
        }
        result_path = episode_dir / "physics.json"
        result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        summary["randomized_episodes"].append({
            "sample": asdict(sample),
            "physics_passed": result["physics_passed"],
            "renders": cases["release"]["renders"],
            "render_errors": cases["release"]["render_errors"],
            "physics_json": str(result_path),
        })
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def probe_scene(scene_xml: Path, output: Path) -> dict:
    """Probe an authored MJCF scene through the independent physics gate.

    The scene must compile in MuJoCo and provide independent world-child
    bottle and cap bodies with bottle_free and cap_free free joints, finite
    collision geoms, and no object actuators. Referenced meshes resolve
    relative to the XML. A bounded pose spring stands in for bottle support;
    these fixture forces and cap wrenches do not validate a robot policy.

    Args:
        scene_xml: Authored MuJoCo XML path with its referenced assets.
        output: New directory for physics.json and optional before.png and
            after.png. Existing results are never overwritten.

    Returns:
        The persisted dictionary of load traces, clearance and pass flags.

    Raises:
        FileNotFoundError: The authored scene does not exist.
        FileExistsError: The result directory already exists.
        ValueError: The scene violates the bottle/cap names or free-body contract.
        RuntimeError: MuJoCo reports unstable dynamics.
    """
    scene_xml = Path(scene_xml).resolve()
    if not scene_xml.is_file():
        raise FileNotFoundError(f"Missing authored scene: {scene_xml}")
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    task = BottleUnscrewingTask(model)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cases = {name: _case(model, task, name, output) for name in LOADS}
    result = {
        "schema": "bottle_authored_scene_probe_v1",
        "scene_xml": str(scene_xml),
        "scene_sha256": hashlib.sha256(scene_xml.read_bytes()).hexdigest(),
        "mujoco_version": mujoco.__version__,
        "required_bodies": ["bottle", "cap"],
        "required_free_joints": ["bottle_free", "cap_free"],
        "robot_demo_validated": False,
        "success_condition": "positive full cap collision clearance above bottle opening",
        "physics_passed": all(case["passed_asset_check"] for case in cases.values()),
        "cases": cases,
    }
    (output / "physics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    """Parse a result directory and run the requested asset checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", type=Path, help="Authored scene.xml to probe directly")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--randomized-episodes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    if arguments.scene is not None:
        if arguments.randomized_episodes:
            parser.error("--randomized-episodes applies only to bundled variants")
        result = probe_scene(arguments.scene, arguments.output)
        print(json.dumps({"physics_passed": result["physics_passed"]}))
        if not result["physics_passed"]:
            raise SystemExit(1)
        return
    result = run_probe(
        tuple(arguments.variants), arguments.output,
        randomized_episodes=arguments.randomized_episodes, seed=arguments.seed,
    )
    print(json.dumps({
        name: item["physics_passed"] for name, item in result["variants"].items()
    }))
    if (not all(item["physics_passed"] for item in result["variants"].values())
            or not all(item["physics_passed"] for item in result["randomized_episodes"])):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
