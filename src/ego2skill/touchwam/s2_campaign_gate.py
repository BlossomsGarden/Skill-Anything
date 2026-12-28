"""Fail-closed preflight for a source-pinned, reviewed S2 100-episode campaign.

Call :func:`verify_campaign` before either trainer. The function reads the
campaign ledger and release artifacts without publishing or changing files.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Sequence
import xml.etree.ElementTree as element_tree


EPISODES = 100
SOURCE_FILES = ("mjcf/s2_tianji_sharpa.xml", "urdf/S2_Tianji_Sharpa_fixedbase.urdf")
SITES = tuple(f"{side}_{finger}_elastomer" for side in ("left", "right")
              for finger in ("thumb", "index", "middle", "ring", "pinky"))
CAMERAS = ("cam_stereo_left", "cam_wrist_left", "cam_wrist_right")
EVIDENCE_FILES = ("trajectory.npz", "scene.mjb", "layout.json", "program.json",
                  "recipe.json", "audit.json", "tips.json", "tip_points.npz",
                  "keyframes.jpg", "interaction_results.json", "replay.json")
VARIATION_FIELDS = ("initial_offset_m", "friction_scale", "hinge_damping_scale",
                    "hinge_stiffness_delta_n_m_rad", "appearance_scale", "light_intensity_scale",
                    "light_offset_m", "background_rgb_scale")
RECIPE_FIELDS = ("right_palm_m", "yaw_deg", "left_offset_m", "approach_ms",
                 "thumb_squeeze_rad")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class CampaignGateResult:
    """Verified, immutable trainer inputs for one complete campaign.

    Attributes:
        manifest: Validated joint72 release manifest.
        stats: Training-only normalization statistics.
        train_recordings: Ninety whole episodes in the training split.
        validation_recordings: Ten episodes from disjoint scene families.
        source_sha256: Digest of the complete configured source asset set.
    """

    manifest: Path
    stats: Path
    train_recordings: tuple[Path, ...]
    validation_recordings: tuple[Path, ...]
    source_sha256: str


def _require(condition: bool, description: str) -> None:
    if not condition:
        raise ValueError(description)


def _read(path: Path) -> dict:
    def unique_pairs(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for key, item in pairs:
            _require(key not in result, f"Duplicate JSON key {key}: {path}")
            result[key] = item
        return result

    def invalid_constant(value: str) -> None:
        raise ValueError(f"Nonfinite JSON value {value}: {path}")

    value = json.loads(path.read_text(), object_pairs_hook=unique_pairs,
                       parse_constant=invalid_constant)
    _require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def _hash(path: Path) -> str:
    _require(path.is_file(), f"Missing file: {path}")
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve(strict=True)


def _source_digest(source: Path, inputs: dict, expected: str) -> str:
    _require(bool(SHA256.fullmatch(expected)), "Expected a full 64-character source asset digest")
    root = element_tree.parse(source / SOURCE_FILES[0]).getroot()
    meshes = {item.get("file") for item in root.findall(".//asset/mesh")}
    _require(bool(meshes) and None not in meshes, "Missing S2 mesh references")
    names = (*SOURCE_FILES, *(f"meshes/{name}" for name in sorted(meshes)))
    hashes = {}
    for name in names:
        path = source / name
        _require(path.resolve(strict=True).is_relative_to(source) and not path.is_symlink(),
                 f"Unsafe source asset: {path}")
        hashes[name] = _hash(path)
    digest = _digest(hashes)
    _require(digest == expected and inputs.get("source_files") == hashes
             and inputs.get("source_sha256") == digest
             and _path(inputs["source"]) == source,
             "Source assets differ from campaign inputs or expected digest")
    return digest


def _checked_stage(state: dict, name: str) -> dict[str, Path]:
    stage = state.get(name, {})
    _require(stage.get("status") == "complete", f"Campaign stage incomplete: {name}")
    artifacts = stage.get("artifacts", {})
    hashes = stage.get("hashes", {})
    _require(isinstance(artifacts, dict) and artifacts and set(artifacts) == set(hashes),
             f"Stage artifact ledger incomplete: {name}")
    paths = {key: _path(value) for key, value in artifacts.items()}
    for key, path in paths.items():
        _require(_hash(path) == hashes[key], f"Changed stage artifact: {name}/{key}")
    return paths


def _campaign_inputs(inputs: dict) -> dict[str, str]:
    """Recheck external teacher, stand, sensor grids and base scene pins."""
    stand = _path(inputs["stand"])
    teacher = _path(inputs["teacher"])
    sensor_dir = _path(inputs["sensor_dir"])
    _require(_hash(stand) == inputs.get("stand_sha256"), "Changed stand asset")
    for name, digest in inputs["teacher_files"].items():
        _require(_hash(teacher / name) == digest, f"Changed teacher evidence: {name}")
    grids = inputs["sensor_files"]
    expected_grids = {f"tactileSensor_map_{group}_{kind}.npy"
                      for group in ("TH", "4F") for kind in ("point", "normal")}
    _require(set(grids) == expected_grids, "Incomplete sensor grid fingerprint")
    for name, digest in grids.items():
        _require(_hash(sensor_dir / name) == digest, f"Changed sensor grid: {name}")
    scene = inputs.get("scene")
    if scene is not None:
        directory = _path(scene["path"])
        for name, key in (("scene.mjb", "scene_sha256"), ("audit.json", "audit_sha256"),
                          ("layout.json", "layout_sha256")):
            _require(_hash(directory / name) == scene[key], f"Changed base scene: {name}")
    return grids


def _recording(path: Path, trial: Path, row: dict, expected_hash: str) -> tuple[int, dict]:
    """Check every modality's shape and every recorded action against 1 kHz evidence."""
    import cv2
    import h5py
    import mujoco
    import numpy as np

    from .s2_select import _temporal
    from .s2_variants import verify

    _require(_hash(path) == expected_hash, f"Recording digest changed: {path}")
    with h5py.File(path, "r") as archive, np.load(trial / "trajectory.npz", allow_pickle=False) as trace:
        attrs = archive.attrs
        complete = attrs.get("complete")
        probe = attrs.get("probe")
        _require(attrs.get("schema") == "s2_touchwam_recording_v2"
                 and isinstance(complete, (bool, np.bool_)) and complete
                 and isinstance(probe, (bool, np.bool_)) and not probe,
                 f"Incomplete, probe or non-v2 recording: {path}")
        evidence = json.loads(attrs["evidence"])
        _require(isinstance(evidence, dict) and
                 all(evidence.get(name) == row[key] for name, key in
                     (("trajectory.npz", "trajectory"), ("scene.mjb", "scene")))
                 and evidence.get("layout.json") == _hash(trial / "layout.json")
                 and evidence.get("evidence.json") == _hash(trial / "evidence.json"),
                 f"Recording evidence mismatch: {path}")
        layout = _read(trial / "layout.json")
        names = archive["robot/joint_names"].asstr()[:].tolist()
        _require(layout.get("schema") == "s2_sharpa_joint58_v1"
                 and len(names) == len(set(names)) == 58 and names == layout.get("active"),
                 f"Joint order mismatch: {path}")
        count = archive["robot/qpos"].shape[0]
        _require(count >= 33, f"Too few 20 Hz transitions: {path}")
        numeric = {"robot/qpos": (count, 58), "robot/next_qpos": (count, 58),
                   "action/commanded": (count, 58),
                   "action/planned_targets_rad": (count, 58),
                   "robot/joint_velocity_rad_s": (count, 58),
                   "action/drive_torque_nm": (count, 58),
                   "robot/contact_normal_n": (count, 2, 8),
                   "time/seconds": (count,), "time/next_seconds": (count,)}
        for name, shape in numeric.items():
            dataset = archive[name]
            _require(dataset.shape == shape and np.issubdtype(dataset.dtype, np.number),
                     f"Invalid recording modality {name}: {path}")
            _require(np.isfinite(dataset[:]).all(), f"Nonfinite recording modality {name}: {path}")
        _require(np.array_equal(archive["time/seconds"][:], np.arange(count) / 20)
                 and np.array_equal(archive["time/next_seconds"][:],
                                    (np.arange(count) + 1) / 20),
                 f"Recording is not an exact 20 Hz sequence: {path}")
        states = archive["robot/qpos"][:]
        next_states = archive["robot/next_qpos"][:]
        _require(np.array_equal(next_states[:-1], states[1:]),
                 f"Noncausal next state: {path}")
        commands = archive["action/commanded"][:]
        slots = np.r_[0:7, 34:41, 10:32, 44:66, 66:80]
        for start in (0, (count - 32) // 2, count - 32):
            action = np.empty((32, 72), dtype=np.float64)
            action[:, :14] = next_states[start:start + 32, :14] - states[start, :14]
            action[:, 14:58] = commands[start:start + 32, 14:58]
            action[:, 58:72] = (commands[start:start + 32, :14]
                                  - next_states[start:start + 32, :14])
            packed = np.zeros((32, 80), dtype=np.float64)
            packed[:, slots] = action
            reconstructed = np.column_stack((states[start, :14] + packed[:, slots][:, :14]
                                              + packed[:, slots][:, 58:72],
                                              packed[:, slots][:, 14:58]))
            _require(np.array_equal(packed[:, slots], action)
                     and np.allclose(reconstructed, commands[start:start + 32],
                                     rtol=0, atol=1e-10),
                     f"72-channel action round trip failed: {path}")
        controls = trace["ctrl"]
        positions = trace["qpos"]
        clock = trace["time_s"]
        model = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
        audit = _read(trial / "audit.json")
        verify(model, audit["variant"], audit["variant_baseline"])
        _temporal(trial, model, positions)
        _require(controls.shape == (len(clock) - 1, 58)
                 and positions.shape[0] == len(clock)
                 and len(controls) // 50 == count and len(controls) >= count * 50
                 and sha256(controls.tobytes()).hexdigest() == row["control"]
                 and np.allclose(clock, np.arange(len(clock)) / 1000, atol=1e-8, rtol=0)
                 and np.array_equal(controls[:count * 50].reshape(count, 50, 58),
                                    np.broadcast_to(controls[::50][:count, None, :],
                                                    (count, 50, 58))),
                 f"1 kHz commands were not held at 20 Hz: {trial}")
        indices = layout["qpos_indices"]
        joints = model.actuator_trnid[layout["control_indices"], 0]
        dofs = model.jnt_dofadr[joints]
        _require(len(indices) == 58 and np.array_equal(states, positions[::50][:count, indices])
                 and np.array_equal(next_states, positions[50::50][:count, indices])
                 and np.array_equal(archive["action/commanded"][:], controls[::50][:count])
                 and np.array_equal(archive["action/planned_targets_rad"][:],
                                    trace["joint_targets_rad"][::50][:count])
                 and np.array_equal(archive["robot/contact_normal_n"][:],
                                    trace["direct_contact_force"][::50][:count])
                 and np.array_equal(archive["action/drive_torque_nm"][:],
                                    trace["drive_torque_nm"][::50][:count])
                 and np.array_equal(archive["robot/joint_velocity_rad_s"][:],
                                    trace["qvel"][::50, dofs][:count]),
                 f"Recording differs from physical rollout: {path}")
        _require(archive["robot/hand_names"].asstr()[:].tolist() == ["left", "right"]
                 and archive["robot/part_names"].shape == (8,),
                 f"Contact labels invalid: {path}")
        for camera in CAMERAS:
            images = archive[f"cameras/{camera}/rgb"]
            _require(images.shape == (count + 1,) and
                     h5py.check_dtype(vlen=images.dtype) == np.dtype("uint8"),
                     f"Camera stream invalid: {path}/{camera}")
            for index in range(count + 1):
                image = images[index]
                _require(len(image) > 4 and bytes(image[:2]) == b"\xff\xd8"
                         and bytes(image[-2:]) == b"\xff\xd9",
                         f"Missing or truncated JPEG: {path}/{camera}/{index}")
                decoded = cv2.imdecode(image, cv2.IMREAD_COLOR)
                _require(decoded is not None and decoded.shape == (256, 320, 3)
                         and decoded.any(),
                         f"Undecodable, mis-sized or blank camera frame: {path}/{camera}/{index}")
        for site in SITES:
            touch = archive[f"robot/tactile/tacmap/{site}"]
            _require(touch.shape == (count + 1, 240, 240) and touch.dtype == np.uint8,
                     f"Tactile stream invalid: {path}/{site}")
            touch[0]
            touch[count]
    return count, evidence


def _trial(trial: Path, row: dict, xml_hash: str, urdf_hash: str,
           stand_hash: str, base_scene_hash: str, teacher: Path, urdf: Path) -> None:
    evidence = _read(trial / "evidence.json")
    _require(all(evidence.get(name) == _hash(trial / name) for name in EVIDENCE_FILES),
             f"Trial evidence incomplete or changed: {trial}")
    _require(evidence.get("urdf_sha256") == urdf_hash
             and evidence.get("source") == {name: _hash(teacher / name)
                                            for name in ("trajectory.npz", "scene.mjb", "layout.json")},
             f"Trial uses a different teacher or robot URDF: {trial}")
    verdict = _read(trial / "review/verdict.json")
    result = _read(trial / "result.json")
    audit = _read(trial / "audit.json")
    _require(verdict.get("evidence_sha256") == _hash(trial / "evidence.json")
             and verdict.get("intent_checks") and
             all(item.get("verdict") == "pass" for item in verdict["intent_checks"])
             and [item.get("criterion") for item in verdict["intent_checks"]]
             == _read(trial / "program.json").get("intent_criteria")
             and all(item.get("reason") and item.get("evidence")
                     and all(_path(path).is_relative_to(trial) for path in item["evidence"])
                     for item in verdict["intent_checks"])
             and result.get("visual_review") == verdict
             and all(result.get(key) is True for key in
                     ("teacher_candidate", "task_success", "physics_valid", "simulation_complete"))
             and result.get("replay", {}).get("passed") is True
             and result.get("unsupported_samples") == 0
             and result.get("bench_samples") == 0
             and result.get("forbidden_samples") == 0
             and result.get("support_normal_range_n", [0])[0] > 0.01
             and all(result.get("acceptance", {}).get(key) == "pass" for key in
                     ("execution", "process", "result", "intent"))
             and set(_read(trial / "tips.json")) == {"leftArm", "rightArm"}
             and all(part.get("cap_loaded_states", 0) > 0
                     for part in _read(trial / "tips.json").values()),
             f"Physics, replay or independent intent review failed: {trial}")
    from .s2_torque import bounded_saturation

    _require(bounded_saturation(trial, result, urdf)["passed"],
             f"S2 actuator saturation exceeded the bounded transient limit: {trial}")
    scenario = _digest(dict(source_scene_sha256=audit["source_scene_sha256"],
                            baseline=audit["variant_baseline"],
                            recipe=_read(trial / "recipe.json"), variant=audit["variant"]))
    _require(audit.get("source_sha256") == xml_hash
             and audit.get("stand_sha256") == stand_hash
             and bool(audit.get("training_physics"))
             and audit.get("control_interval_ms") == 50
             and audit.get("source_scene_sha256") == base_scene_hash
             and audit.get("scene_sha256") == row["scene"] == evidence["scene.mjb"]
             and audit.get("scenario_sha256") == row["scenario"] == scenario
             and row["trajectory"] == evidence["trajectory.npz"],
             f"Physical scene or 20 Hz trial provenance changed: {trial}")
    variant = audit["variant"]
    friction = variant["friction_scale"] - 1
    damping = variant["hinge_damping_scale"] - 1
    yaw = _read(trial / "recipe.json")["yaw_deg"] - _read(
        Path(__file__).with_name("s2_fold.json"))["yaw_deg"]
    _require(abs(friction) <= variant["envelope"]["friction_relative"] + 1e-6
             and abs(damping) <= variant["envelope"]["hinge_damping_relative"] + 1e-6
             and row["family"] ==
             f"{row['stratum']}:friction-{int(friction >= 0)}:damping-{int(damping >= 0)}:yaw-{int(yaw >= 0)}",
             f"Scene family does not represent sampled physical conditions: {trial}")


def _coverage(rows: list[dict], inputs: dict) -> None:
    minimums = inputs.get("minimums", {})
    counts = Counter(row["stratum"] for row in rows)
    _require(len(minimums) >= 2 and all(type(value) is int and value >= 2
                                       and counts.get(name, 0) >= value
                                       and len({row["family"] for row in rows
                                                if row["stratum"] == name}) >= 2
                                       for name, value in minimums.items())
             and set(counts) == set(minimums),
             "Insufficient accepted stratum and scene-family coverage")
    values: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        trial = Path(row["trial"])
        variant = _read(trial / "audit.json").get("variant", {})
        recipe = _read(trial / "recipe.json")
        for name in VARIATION_FIELDS:
            _require(name in variant, f"Missing sampled physical/visual parameter: {name}")
            values[name].add(_digest(variant[name]))
        for name in RECIPE_FIELDS:
            _require(name in recipe, f"Missing sampled recipe parameter: {name}")
            values[name].add(_digest(recipe[name]))
    _require(all(len(values[name]) >= 2 for name in (*VARIATION_FIELDS, *RECIPE_FIELDS)),
             "Accepted physical, visual or recipe parameters lack variation")


def verify_campaign(
    campaign_root: Path,
    release: Path,
    selection: Path,
    recordings: Sequence[Path],
    audit_reports: Sequence[Path],
    *,
    source: Path,
    expected_source_sha256: str,
) -> CampaignGateResult:
    """Verify all campaign evidence before either S2 trainer may start.

    Args:
        campaign_root: Root containing ``inputs.json`` and ``state.json``.
        release: Directory containing the v2 manifest and joint72 statistics.
        selection: Directory containing coverage, scenarios and family map.
        recordings: Exactly 100 HDF5 paths in coverage order.
        audit_reports: Complete per-shard tactile audit JSON paths.
        source: Configured S2 asset directory, including robot XML, URDF and meshes.
        expected_source_sha256: Full SHA-256 of the canonical source-file hash map.

    Returns:
        Verified trainer inputs and family-disjoint recording lists. No files
        are written; a caller may publish the result after successful return.

    Raises:
        ValueError: Any source, stage, review, split, modality, audit or coverage
            check fails. Missing and corrupt files also fail the preflight.
    """
    root, release, selection, source = map(_path, (campaign_root, release, selection, source))
    inputs = _read(root / "inputs.json")
    state = _read(root / "state.json")
    _require(inputs.get("schema") == "s2_pipeline100_inputs_v1", "Unknown campaign inputs")
    digest = _source_digest(source, inputs, expected_source_sha256)
    grids = _campaign_inputs(inputs)
    stages = {name: _checked_stage(state, name)
              for name in ("selection", "dataset72", "pretraining-gates")}
    if inputs.get("scene") is None:
        scene = _checked_stage(state, "scene")["scene.mjb"].parent
    else:
        scene = _path(inputs["scene"]["path"])
    scene_audit = _read(scene / "audit.json")
    _require(scene_audit.get("source_sha256") == inputs["source_files"][SOURCE_FILES[0]]
             and scene_audit.get("stand_sha256") == inputs["stand_sha256"]
             and scene_audit.get("initial_contacts") == 0
             and bool(scene_audit.get("training_physics"))
             and _read(scene / "layout.json").get("schema") == "s2_sharpa_joint58_v1",
             "Base scene lacks source-bound physics evidence")
    base_scene_hash = _hash(scene / "scene.mjb")
    manifest_path = release / "manifest.json"
    stats_path = release / "joint72_stats.json"
    family_path = selection / "scene-families.json"
    coverage_path = selection / "coverage.json"
    scenarios_path = selection / "scenarios.json"
    _require(stages["selection"].get("coverage") == coverage_path
             and stages["selection"].get("scenarios") == scenarios_path
             and stages["dataset72"].get("manifest") == manifest_path
             and stages["dataset72"].get("stats") == stats_path,
             "Release does not belong to completed campaign stages")
    manifest = _read(manifest_path)
    stats = _read(stats_path)
    coverage = _read(coverage_path)
    rows = coverage.get("identities")
    families = _read(family_path)
    scenarios = _read(scenarios_path)
    episodes = manifest.get("episodes")
    _require(manifest.get("schema") == stats.get("schema") == "s2_touchwam_joint72_v2"
             and manifest.get("task_name") == "fold_laptop_stand"
             and manifest.get("action_slots") == ["0-6", "34-40", "10-31", "44-65", "66-79"]
             and manifest.get("state_slots") == ["0-6", "34-40", "10-31", "44-65"]
             and manifest.get("probe") is False and isinstance(episodes, dict)
             and isinstance(rows, list) and len(rows) == len(episodes) == EPISODES
             and scenarios.get("schema") == "s2_accepted_physical_episodes_v1"
             and scenarios.get("count") == len(scenarios.get("episodes", [])) == EPISODES
             and len(recordings) == EPISODES and stats.get("episodes") == episodes
             and manifest.get("stats_sha256") == _hash(stats_path)
             and manifest.get("scene_family_map_sha256") == _hash(family_path),
             "Incomplete or incompatible v2 release")
    import numpy as np
    for name, width in (("action", 72), ("state", 58)):
        entry = stats.get(name, {})
        offset = np.asarray(entry.get("offset", []))
        scale = np.asarray(entry.get("scale", []))
        _require(offset.shape == scale.shape == (width,)
                 and np.issubdtype(offset.dtype, np.number)
                 and np.issubdtype(scale.dtype, np.number)
                 and np.isfinite(offset).all() and np.isfinite(scale).all()
                 and (scale > 0).all(), f"Invalid {name} normalization statistics")
    from .s2_actions import JOINT_NAMES
    _require(stats.get("joint_names") == list(JOINT_NAMES),
             "Normalization joint order mismatch")
    _require(coverage.get("stratum_counts") == dict(Counter(row["stratum"] for row in rows))
             and coverage.get("family_counts") == dict(Counter(row["family"] for row in rows))
             and len({row["trial"] for row in rows}) == EPISODES
             and all(len({row[key] for row in rows}) == EPISODES for key in
                     ("trajectory", "scene", "scenario", "control"))
             and families == {row["trajectory"]: row["family"] for row in rows},
             "Duplicated identities or invalid selection coverage")
    shard_trials = []
    recorded_shards = []
    for index in range(inputs["shards"]):
        shard = stages["selection"][f"shard-{index}"]
        trial_list = shard.read_text().splitlines()
        shard_trials.extend(trial_list)
        recorded = _checked_stage(state, f"record-{index:02d}")
        _require(len(recorded) == len(trial_list), f"Incomplete recording shard {index}")
        recorded_shards.extend(recorded[f"case-{number:04d}"]
                               for number in range(1, len(trial_list) + 1))
    _require(len(shard_trials) == EPISODES and len(set(shard_trials)) == EPISODES
             and set(shard_trials) == {row["trial"] for row in rows}
             and set(recorded_shards) == set(map(_path, recordings)),
             "Selected shards differ from recorded episodes")
    _coverage(rows, inputs)
    selected = scenarios["episodes"]
    _require(all(item.get("trial") == row["trial"]
                 and item.get("control_sha256") == row["control"]
                 and item.get("scene_sha256") == row["scene"]
                 and item.get("scenario_sha256") == row["scenario"]
                 for item, row in zip(selected, rows, strict=True)),
             "Scenario selection differs from reviewed coverage")
    visual = {}
    for name in state:
        if name.startswith("visual-"):
            report = _read(_checked_stage(state, name)["visual"])
            if report.get("verdict") == "pass":
                visual.setdefault(report["trial"], []).append(report)
    _require(len(audit_reports) > 0 and len(set(map(_path, audit_reports))) == len(audit_reports),
             "Missing or repeated tactile audit reports")
    _require(set(map(_path, audit_reports)) == {
        _checked_stage(state, f"audit-{index:02d}")["report"]
        for index in range(inputs["shards"])},
        "Tactile reports differ from completed campaign audit stages")
    audited = {}
    for report_path in audit_reports:
        report = _read(_path(report_path))
        _require(report.get("schema") == "s2_tactile_contact_audit_v2"
                 and report.get("sites") == list(SITES)
                 and report.get("regions") == ["metacarpal", "phalange",
                                               "distal_proxy", "sensor_tip"]
                 and isinstance(report.get("episodes"), list) and report["episodes"],
                 f"Incomplete tactile audit: {report_path}")
        for item in report["episodes"]:
            key = item["trial"]
            _require(key not in audited and item.get("schema") == "s2_touchwam_recording_v2"
                     and item.get("actions", 0) >= 32
                     and item.get("frames") == item["actions"] + 1
                     and len(item.get("per_finger", [])) == 10
                     and {finger.get("site") for finger in item["per_finger"]} == set(SITES)
                     and all("confusion" in finger and "temporal_offset" in finger
                             and "peak_force_n" in finger and "active_image_frames" in finger
                             for finger in item["per_finger"])
                     and item.get("applied_control_vs_recorded", {}).get("differing_elements") == 0,
                     f"Incomplete tactile diagnosis: {key}")
            audited[key] = item
    _require(len(audited) == EPISODES, "Tactile audit does not cover exactly 100 trials")
    splits: dict[str, list[Path]] = {"train": [], "val": []}
    family_splits: dict[str, str] = {}
    paths = [_path(path) for path in recordings]
    _require(len(set(paths)) == EPISODES and set(episodes) == set(map(str, paths)),
             "Recording list differs from release manifest")
    by_trajectory = {}
    import h5py
    for path in paths:
        with h5py.File(path, "r") as archive:
            trajectory = json.loads(archive.attrs["evidence"]).get("trajectory.npz")
        _require(trajectory not in by_trajectory, f"Duplicate recorded trajectory: {path}")
        by_trajectory[trajectory] = path
    _require(set(by_trajectory) == {row["trajectory"] for row in rows},
             "Recording trajectories differ from selection")
    xml_hash = inputs["source_files"][SOURCE_FILES[0]]
    urdf_hash = inputs["source_files"][SOURCE_FILES[1]]
    teacher = _path(inputs["teacher"])
    for row in rows:
        path = by_trajectory[row["trajectory"]]
        trial = _path(row["trial"])
        _trial(trial, row, xml_hash, urdf_hash, inputs["stand_sha256"],
               base_scene_hash, teacher, source / SOURCE_FILES[1])
        verdict_hash = _hash(trial / "review/verdict.json")
        reviewed = visual.get(str(trial), [])
        _require(row.get("visual_sha256") == _hash(_path(row["visual_review"]))
                 and any(isinstance(report.get("reason"), str) and report["reason"].strip()
                     and report.get("evidence_sha256") == _hash(trial / "evidence.json")
                     and report.get("image_sha256") == _hash(trial / "keyframes.jpg")
                     and report.get("numeric_sha256") == verdict_hash
                     and _read(_path(row["visual_review"])) == report for report in reviewed),
                 f"No independent passing visual review: {trial}")
        item = episodes[str(path)]
        _require(item.get("trajectory_sha256") == row["trajectory"]
                 and item.get("scene_family") == row["family"],
                 f"Manifest provenance mismatch: {path}")
        split = item.get("split")
        _require(split in splits and family_splits.get(row["family"], split) == split,
                 f"Scene family crosses splits: {row['family']}")
        family_splits[row["family"]] = split
        count, evidence = _recording(path, trial, row, item["sha256"])
        audit = audited.get(str(trial))
        _require(audit is not None and _path(audit["recording"]) == path
                 and audit["actions"] == count and audit.get("evidence") == evidence
                 and audit.get("sensor_grid_sha256") == grids
                 and len(audit.get("time_s", [])) == count + 1
                 and len(audit.get("frame_traces", [])) == 10
                 and audit.get("applied_control_vs_recorded", {}).get("max_abs_error", 1) <= 1e-8,
                 f"Tactile audit does not bind this recording: {path}")
        splits[split].append(path)
    _require(len(splits["train"]) == 90 and len(splits["val"]) == 10,
             "Expected exactly 90/10 family-disjoint episodes")
    gate = _read(stages["pretraining-gates"]["gates"])
    _require(gate.get("schema") == "s2_pipeline100_pretraining_gate_v1"
             and gate.get("accepted") == EPISODES
             and gate.get("touchwam", {}).get("manifest") == str(manifest_path)
             and gate.get("touchwam", {}).get("stats") == str(stats_path)
             and gate.get("touchwam", {}).get("action_contract") == "joint72_v2"
             and gate.get("touchwam", {}).get("train") == 90
             and gate.get("touchwam", {}).get("val") == 10
             and gate.get("pi05", {}).get("action_contract") == "joint72_v2"
             and gate.get("pi05", {}).get("train") == 90
             and gate.get("pi05", {}).get("val") == 10
             and set(gate.get("tactile_audits", [])) == set(map(str, audit_reports)),
             "Published pretraining gate differs from campaign")
    for split, key in (("train", "train_list"), ("val", "validation_list")):
        listing = stages["pretraining-gates"]["pi05-train" if split == "train" else "pi05-val"]
        _require(gate["pi05"].get(key) == str(listing)
                 and listing.read_text().splitlines() == list(map(str, splits[split])),
                 f"Published π0.5 {split} split differs from verified episodes")
    return CampaignGateResult(manifest_path, stats_path, tuple(splits["train"]),
                              tuple(splits["val"]), digest)
