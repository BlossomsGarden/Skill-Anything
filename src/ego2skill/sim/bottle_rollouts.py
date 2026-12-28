"""Collect replay-verified S2 unscrewing demonstrations, anchor before variation."""

from __future__ import annotations

from concurrent.futures import Executor, ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from ego2skill.tools.io import dump, file_hash, read, write

from .bottle_contact_ik import GraspPlan, ReadyPoseError, drive_contacts, plan_contacts, ready_pose
from .bottle_enrichment import admits, enrichment_report, enriched_batch, initial_opening, sample_plan
from .bottle_feedback import check_pinch, drive_pinch
from .bottle_ready import COLLECTION_SCHEMA, ready_coverage, ready_distribution, ready_target, validate_ready_entries
from .bottle_s2 import BottleS2Scenario, InitialRobotContact, build_bottle_s2, reset_bottle_s2
from .bottle_s2_audit import audit_episode
from .bottle_s2_diversity import sample_candidates


@dataclass(frozen=True)
class Collection:
    """One immutable source and the two 22-joint grasp priors for every rollout."""

    robot_xml: Path
    scene_xml: Path
    output: Path
    hand_prior: np.ndarray
    seed: int = 41
    workers: int = 4
    max_batches: int = 16
    resume: bool = False
    enriched: bool = False


def _attempts(base: GraspPlan, reference: bool, enriched: bool = False) -> tuple[GraspPlan, ...]:
    if reference:
        return tuple(replace(base, prior_weight=weight, support_squeeze=squeeze)
                     for weight in (0.08, 0.04, 0.02)
                     for squeeze in (0.002, 0.003, 0.004))
    if enriched:
        return (base,)
    return (base, replace(base, pinch_sweep=1.9, support_squeeze=0.003,
                          pinch_depth=0.003, stroke_s=2.1))


def _rollout(job: tuple[Collection, int, BottleS2Scenario, GraspPlan]) -> dict:
    config, index, scenario, base = job
    target = ready_target(config.seed, index)
    try:
        model, data = build_bottle_s2(config.robot_xml, scene_xml=config.scene_xml, scenario=scenario)
    except InitialRobotContact as error:
        return dict(index=index, scenario=asdict(scenario), trials=[], robot_demo_validated=False,
                    ready_target=asdict(target), reset_failure=str(error))
    dest = config.output / f"candidate_{index:04d}"
    bottle = model.body("bottle")
    guide = model.geom("bottle_geom_1")
    entry = dict(index=index, scenario=asdict(scenario), ready_target=asdict(target),
                 trials=[], robot_demo_validated=False,
                 mass_kg=float(bottle.mass[0]), com_m=bottle.ipos.tolist(),
                 inertia_kg_m2=bottle.inertia.tolist(), radius_m=float(guide.size[0]),
                 cap_height_m=float(data.body("cap").xpos[2] - data.body("bottle").xpos[2]))
    for plan in _attempts(base, index == 0, config.enriched):
        reset_bottle_s2(model, data, scenario)
        times, poses = plan_contacts(model, data, plan, config.hand_prior)
        trial = dict(plan=asdict(plan))
        if config.enriched and index:
            opening = initial_opening(config.seed, index)
            rollout = drive_pinch(model, data, times, poses, opening)
            controls, states = rollout.controls, rollout.states
            times, poses = rollout.times, rollout.poses
            trial["feedback"] = rollout.feedback
        else:
            controls, states = drive_contacts(model, data, times, poses)
        entry["trials"].append(trial)
        table_top = model.geom("table").pos[2] + model.geom("table").size[2]
        cap_z = model.joint("cap_free").qposadr[0] + 2
        if abs(states[-1, cap_z] - table_top) > 0.04:
            trial["failure_reasons"] = ["cap_not_at_table_height"]
            continue
        with TemporaryDirectory(dir=config.output / "tmp", prefix=f"audit-{index}-") as temp:
            folder = Path(temp)
            audit = audit_episode(model, scenario, controls, states, folder, target=target)
            trial["failure_reasons"] = audit["failure_reasons"]
            trial["stages"] = audit["stages"]
            if not audit["robot_demo_validated"]:
                continue
            if "feedback" in trial:
                pinch = check_pinch(folder / "audit.npz", trial["feedback"])
                trial["pinch_audit"] = pinch
                if not pinch["passed"]:
                    trial["failure_reasons"] = ["unverified_pinch"]
                    continue
            trajectory = folder / "trajectory.npz"
            np.savez_compressed(trajectory, qpos=states, ctrl=controls, knot_s=times,
                                robot_targets_rad=poses, time_s=np.arange(len(states)) / 1000,
                                joint_names=[model.joint(joint).name for joint in range(58)],
                                actuator_names=[model.actuator(drive).name for drive in range(58)])
            entry.update(robot_demo_validated=True, directory=dest.name,
                         control_sha256=sha256(controls.tobytes()).hexdigest(),
                         trajectory_sha256=file_hash(trajectory),
                         audit_sha256=file_hash(folder / "audit.json"),
                         evidence_sha256=file_hash(folder / "audit.npz"))
            write(folder / "result.json", entry)
            folder.rename(dest)
        break
    return entry


def _validate_saved(config: Collection, index: int, scenario: BottleS2Scenario,
                    base: GraspPlan, entry: dict) -> None:
    """Reject stale scenarios, plan changes and incomplete or corrupted evidence."""
    expected = json.loads(json.dumps(asdict(scenario)))
    if entry.get("ready_target") != asdict(ready_target(config.seed, index)):
        raise ValueError(f"Candidate {index} does not match its seeded ready target")
    if "reset_failure" in entry:
        if (entry["index"] != index or entry["scenario"] != expected or entry["trials"]
                or entry["robot_demo_validated"] or not entry["reset_failure"]):
            raise ValueError(f"Invalid reset rejection for candidate {index}")
        try:
            build_bottle_s2(config.robot_xml, scene_xml=config.scene_xml, scenario=scenario)
        except InitialRobotContact as error:
            if str(error) == entry["reset_failure"]:
                return
        raise ValueError(f"Cannot reproduce reset rejection for candidate {index}")
    plans = [asdict(plan) for plan in _attempts(base, index == 0, config.enriched)]
    actual = [asdict(GraspPlan(**trial["plan"])) for trial in entry["trials"]]
    if (entry["index"] != index or entry["scenario"] != expected or not actual
            or actual != plans[:len(actual)]):
        raise ValueError(f"Candidate {index} does not match its seeded scene and plan")
    trial = entry["trials"][-1]
    if config.enriched and index and trial["feedback"]["opening"] != initial_opening(config.seed, index):
        raise ValueError(f"Candidate {index} changed its initial pinch")
    if not entry["robot_demo_validated"]:
        if len(actual) != len(plans) or not all(trial["failure_reasons"] for trial in entry["trials"]):
            raise ValueError(f"Missing rejection evidence for candidate {index}")
        return
    folder = config.output / f"candidate_{index:04d}"
    if entry["directory"] != folder.name or read(folder / "result.json") != entry:
        raise ValueError(f"Candidate {index} result mismatch")
    for filename, field in (("trajectory.npz", "trajectory_sha256"), ("audit.json", "audit_sha256"),
                            ("audit.npz", "evidence_sha256")):
        if file_hash(folder / filename) != entry[field]:
            raise ValueError(f"Candidate {index} has changed {filename}")
    audit = read(folder / "audit.json")
    if config.enriched and index:
        pinch = check_pinch(folder / "audit.npz", trial["feedback"])
        if not pinch["passed"] or pinch != trial.get("pinch_audit"):
            raise ValueError(f"Candidate {index} failed the contact recovery audit")
    if (not audit["robot_demo_validated"] or not audit["replay_passed"] or audit["failure_reasons"]
            or audit["stages"] != entry["trials"][-1]["stages"]
            or audit["mujoco_version"] != mujoco.__version__):
        raise ValueError(f"Candidate {index} audit mismatch")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as trajectory:
        controls = trajectory["ctrl"]
        if (controls.shape != (audit["steps"], 58)
                or sha256(controls.tobytes()).hexdigest() != entry["control_sha256"]):
            raise ValueError(f"Candidate {index} command checksum mismatch")


def _checkpoint(job: tuple[Collection, int, BottleS2Scenario, GraspPlan]) -> dict:
    config, index, scenario, base = job
    record = config.output / "records" / f"{index:04d}.json"
    result = config.output / f"candidate_{index:04d}" / "result.json"
    if config.resume and (record.exists() or result.exists()):
        entry = read(record if record.exists() else result)
        _validate_saved(config, index, scenario, base, entry)
    else:
        entry = _rollout(job)
    if not record.exists():
        dump(record, entry)
    return entry


def _physical_key(entry: dict) -> tuple:
    scenario = entry["scenario"]
    return (*scenario["xy_m"], *(scenario[key] for key in (
        "yaw_rad", "water_fill_fraction", "body_radius_scale", "body_height_scale",
        "table_height_m", "table_friction_scale", "bottle_friction_scale",
        "cap_friction_scale", "thread_friction_scale",
    )))


def _coverage(entries: list[dict]) -> dict:
    fills = [entry["scenario"]["water_fill_fraction"] for entry in entries]
    bins = np.histogram(fills, bins=[0, 0.1, 0.35, 0.65, 0.91])[0]
    ranges = {}
    for key in ("mass_kg", "radius_m", "cap_height_m", "table_height_m", "yaw_rad",
                "body_height_scale", "body_radius_scale", "water_fill_fraction",
                "bottle_friction_scale", "table_friction_scale", "cap_friction_scale",
                "thread_friction_scale"):
        values = [item[key] if key in item else item["scenario"][key] for item in entries]
        ranges[key] = [min(values), max(values)]
    for axis, key in enumerate(("x_offset_m", "y_offset_m")):
        values = [entry["scenario"]["xy_m"][axis] for entry in entries]
        ranges[key] = [min(values), max(values)]
    midpoints = dict(body_height_scale=1, body_radius_scale=1, table_height_m=0.04,
                     yaw_rad=0, x_offset_m=0, y_offset_m=0, bottle_friction_scale=1,
                     table_friction_scale=1, cap_friction_scale=1, thread_friction_scale=1)
    missing = [key for key, midpoint in midpoints.items()
               if not ranges[key][0] < midpoint < ranges[key][1]]
    textures = sorted({entry["scenario"]["table_texture"] for entry in entries})
    for key in ("body_color_rgba", "label_color_rgba", "cap_color_rgba", "table_color_rgba"):
        colors = {tuple(entry["scenario"][key]) for entry in entries if entry["scenario"][key]}
        if len(colors) < 2:
            missing.append(key)
    if len(textures) < 2:
        missing.append("table_texture")
    return dict(fill_bins=[0, 0.1, 0.35, 0.65, 0.91], fill_counts=bins.tolist(),
                ranges=ranges, all_fill_bands=bool(np.all(bins > 0)),
                textures=textures, missing_variation=missing)


def _scene_coverage(entries: list[dict]) -> tuple[dict, bool]:
    """Apply the same scene and ready-pose checks at final admission and publication."""
    coverage = _coverage(entries)
    coverage["ready"] = ready_coverage(entries)
    passed = (coverage["all_fill_bands"] and not coverage["missing_variation"]
              and coverage["ready"]["passed"])
    return coverage, passed


def _accept_enriched(entries: list[dict], candidate: dict) -> bool:
    """Reserve the last slot until the full collection can pass all gates."""
    if not admits(entries, candidate):
        return False
    if len(entries) < 99:
        return True
    _, passed = _scene_coverage([*entries, candidate])
    return passed


def _render(config: Collection, item: dict) -> None:
    from .bottle_s2_preview import render_preview

    folder = config.output / item["directory"]
    if config.resume and all((folder / name).is_file() and (folder / name).stat().st_size
                             for name in ("preview.mp4", "keyframes.jpg")):
        return
    scenario = BottleS2Scenario(**item["scenario"])
    model, _ = build_bottle_s2(config.robot_xml, scene_xml=config.scene_xml, scenario=scenario)
    with np.load(folder / "trajectory.npz", allow_pickle=False) as trajectory:
        render_preview(model, trajectory["qpos"], folder)


def _publish(report: Path, manifest: dict, previous: list[dict]) -> None:
    """Keep a resumed collection's published acceptance prefix stable for readers."""
    entries = manifest["accepted"]
    if previous:
        prefix = json.loads(json.dumps(entries[:len(previous)]))
        if prefix != previous[:len(prefix)]:
            raise ValueError("Cannot resume with a changed accepted prefix")
        if len(entries) < len(previous):
            if "coverage" in manifest or not entries:
                raise ValueError("Cannot truncate the previously accepted collection")
            return
    dump(report, manifest)


def collect(config: Collection, *, model: mujoco.MjModel, relaxed: np.ndarray,
            executor: Executor | None = None) -> dict:
    """Run the source grasp first, then stratified batches until 100 pass or budget ends.

    Args:
        config: Source paths, finite grasp priors, collection path and budget.
            Resume only when there are no other writers. Completed candidates
            are checked against the original seed, asset and command hashes.
        model: Fixed S2 reference used only for robot IK in the parent process.
            Worker processes check contact against their own randomized geometry.
        relaxed: Source-derived relaxed finger angles [left/right, 22] in radians.
        executor: Caller-owned ordered executor for independent shared-disk jobs.
            The default uses a local pool of spawned processes.

    Returns:
        Physical demonstration manifest. Training export is a separate stage.
    """
    if config.workers < 1 or config.max_batches < 1 or config.seed < 0:
        raise ValueError("Expected positive workers and batches, nonnegative seed")
    if config.hand_prior.shape != (2, 22) or not np.isfinite(config.hand_prior).all():
        raise ValueError("Two finite source grasp priors are required before collection")
    config.output.mkdir(parents=True, exist_ok=config.resume)
    scratch = config.output / "tmp"
    scratch.mkdir(exist_ok=config.resume)
    (config.output / "records").mkdir(exist_ok=config.resume)
    manifest = dict(schema=COLLECTION_SCHEMA, seed=config.seed, target=100,
                    robot_xml_sha256=file_hash(config.robot_xml), mujoco=mujoco.__version__,
                    scene_assets={path.name: file_hash(path) for path in config.scene_xml.parent.iterdir()
                                  if path.is_file()}, hand_prior_rad=config.hand_prior.tolist(),
                    training_ready=False, complete=False, accepted=[], rejected=[], reserve=[])
    manifest["ready_distribution"] = ready_distribution(relaxed)
    if config.enriched:
        manifest["enrichment"] = enrichment_report([])
    report = config.output / "manifest.json"
    previous = []
    if config.resume:
        saved = read(report)
        if saved.get("enrichment", {}).get("contract") != manifest.get("enrichment", {}).get("contract"):
            raise ValueError("Cannot change the enrichment contract on resume")
        for key in ("schema", "target", "seed", "robot_xml_sha256", "mujoco",
                    "scene_assets", "hand_prior_rad", "ready_distribution"):
            if saved[key] != manifest[key]:
                raise ValueError(f"Cannot resume with different {key}")
        validate_ready_entries(saved)
        previous = saved["accepted"]
    else:
        dump(report, manifest)
    anchor_pose = ready_pose(model, relaxed, ready_target(config.seed, 0))
    anchor = _checkpoint((config, 0, BottleS2Scenario(ready_qpos_rad=anchor_pose), GraspPlan()))
    if not anchor["robot_demo_validated"]:
        manifest["rejected"].append(anchor)
        _publish(report, manifest, previous)
        return manifest
    accepted = manifest["accepted"]
    accepted.append(anchor)
    if config.enriched:
        manifest["enrichment"] = enrichment_report(accepted)
    _publish(report, manifest, previous)
    print("Reference passed, starting variation", flush=True)
    reference = GraspPlan(**anchor["trials"][-1]["plan"])
    physical = {_physical_key(anchor)}
    motions = {anchor["control_sha256"]}
    workers = (nullcontext(executor) if executor is not None else
               ProcessPoolExecutor(config.workers, mp_context=get_context("spawn")))
    with workers as pool:
        for batch in range(config.max_batches):
            if len(accepted) == 100:
                break
            if config.enriched:
                candidates = enriched_batch(config.seed, batch, accepted)
                count = len(candidates)
            else:
                candidates = sample_candidates(config.seed + batch, count=99)
                count = min(99, max(12, 2 * (100 - len(accepted))))
            if config.resume and not config.enriched:
                start = 1 + batch * 99
                saved = [index - start + 1 for index in range(start, start + 99)
                         if (config.output / "records" / f"{index:04d}.json").exists()]
                count = max(count, max(saved, default=0))
            jobs = []
            for index, scenario in enumerate(candidates[:count], start=1 + batch * 99):
                target = ready_target(config.seed, index)
                try:
                    pose = ready_pose(model, relaxed, target)
                except ReadyPoseError as error:
                    manifest["rejected"].append(dict(
                        index=index, scenario=asdict(scenario), ready_target=asdict(target),
                        ik_failure=str(error), trials=[], robot_demo_validated=False))
                    continue
                plan = sample_plan(config.seed, index, scenario) if config.enriched else reference
                jobs.append((config, index, replace(scenario, ready_qpos_rad=pose), plan))
            for entry in pool.map(_checkpoint, jobs):
                if entry["robot_demo_validated"]:
                    key = _physical_key(entry)
                    if key in physical or entry["control_sha256"] in motions:
                        raise ValueError(f"Duplicate physical episode or control stream: {entry['index']}")
                    physical.add(key)
                    motions.add(entry["control_sha256"])
                    if len(accepted) < 100 and (not config.enriched or _accept_enriched(accepted, entry)):
                        accepted.append(entry)
                        if config.enriched:
                            manifest["enrichment"] = enrichment_report(accepted)
                    else:
                        manifest["reserve"].append(entry)
                else:
                    manifest["rejected"].append(entry)
                print(f"Candidate {entry['index']}: {len(accepted)}/100 passed", flush=True)
                _publish(report, manifest, previous)
        coverage, scene_ok = _scene_coverage(accepted)
        enriched_ok = not config.enriched or manifest["enrichment"]["passed"]
        manifest.update(coverage=coverage, complete=len(accepted) == 100 and enriched_ok and scene_ok)
        examples = [anchor]
        if manifest["complete"]:
            validate_ready_entries(manifest)
            selection = np.random.default_rng(config.seed).choice(len(accepted), 5, replace=False)
            examples.extend(accepted[int(index)] for index in selection if index != 0)
            manifest["random_preview_ids"] = [accepted[int(index)]["index"] for index in selection]
    _publish(report, manifest, previous)
    for example in examples:
        _render(config, example)
    if not any(scratch.iterdir()):
        scratch.rmdir()
    return manifest
