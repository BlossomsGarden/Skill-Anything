"""Audit S2 contact loads against the ten recorded fingertip images.

The inputs are a reviewed 1 kHz S2 trial and its 20 Hz HDF5 recording.
Contact forces are reconstructed from saved integration states and the
original compiled scene. No acceptance rule or old contact threshold is used.
"""

import argparse
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np

from ego2skill.tools.io import file_hash


SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SITES = tuple(f"{side}_{finger}_elastomer" for side in SIDES for finger in FINGERS)
REGIONS = ("metacarpal", "phalange", "distal_proxy", "sensor_tip")
SCHEMAS = ("s2_touchwam_recording_v1", "s2_touchwam_recording_v2")
STRIDE = 50


def _names(values: np.ndarray) -> tuple[str, ...]:
    """Decode the fixed-width names stored by NumPy and HDF5."""
    return tuple(value.decode() if isinstance(value, bytes) else str(value) for value in values)


def _geometry(model: mujoco.MjModel) -> tuple[dict[int, tuple[int, int | None, str]], list[dict]]:
    """Classify collidable hand geometry using body and geom identity.

    A distal collision mesh is only a proxy for the pad. The visual elastomer
    mesh is noncolliding; a contact is called sensor_tip only when a collidable
    geom or its mesh explicitly names a pad or elastomer.
    """
    mapping = {}
    inventory = []
    for geom in range(model.ngeom):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        body = int(model.geom_bodyid[geom])
        name = (model.body(body).name or "").split("__")[-1]
        side = next((index for index, label in enumerate(SIDES) if name.startswith(label + "_")), None)
        if side is None:
            continue
        finger = next((index for index, label in enumerate(FINGERS)
                       if name.startswith(f"{SIDES[side]}_{label}_")), None)
        geom_name = model.geom(geom).name or ""
        mesh_name = ""
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_name = model.mesh(int(model.geom_dataid[geom])).name or ""
        if name.startswith(SIDES[side] + "_hand_"):
            region = "palm"
        elif finger is None:
            region = "unknown"
        elif name.endswith("_DP"):
            identity = (geom_name + " " + mesh_name).lower()
            region = "sensor_tip" if any(token in identity for token in ("elastomer", "pad")) else "distal_proxy"
        elif name.rsplit("_", 1)[-1] in ("MC", "CMC"):
            region = "metacarpal"
        else:
            region = "phalange"
        mapping[geom] = side, finger, region
        inventory.append(dict(geom_id=geom, geom=geom_name, mesh=mesh_name,
                              body=name, side=SIDES[side],
                              finger=FINGERS[finger] if finger is not None else None,
                              region=region))
    for side in SIDES:
        for finger in FINGERS:
            if not any(row["body"] == f"{side}_{finger}_DP" for row in inventory):
                raise ValueError(f"No collidable distal body for {side}_{finger}")
    return mapping, inventory


def _contacts(model: mujoco.MjModel, trajectory: Path, part_names: tuple[str, ...]) -> dict:
    """Replay all saved 1 kHz states and independently sum hand/stand contacts.

    Args:
        model: The exact compiled S2 scene used by the trial.
        trajectory: Saved integration states and force totals.
        part_names: Stand body names in the HDF5 contact channel order.

    Returns:
        Arrays for normal forces in N and maximum collision penetration in m.
        Region axes follow REGIONS; the palm has no finger assignment.
        Each state includes the initial state.

    Raises:
        ValueError: The 1 kHz state, geometry, or archived force total differs.
    """
    if not np.isclose(model.opt.timestep, 0.001, atol=1e-12, rtol=0):
        raise ValueError("Expected a 1 kHz S2 scene")
    mapping, inventory = _geometry(model)
    stand = {model.body(name).id: index for index, name in enumerate(part_names)}
    if len(stand) != len(part_names) or not part_names:
        raise ValueError("Duplicate or missing stand bodies")
    with np.load(trajectory, allow_pickle=False) as archive:
        clock = archive["time_s"]
        positions = archive["qpos"]
        states = archive["state"]
        state_spec = int(archive["state_spec"])
        expected = archive["direct_contact_force"]
        controls = archive["ctrl"]
        planned = archive["joint_targets_rad"]
        joint_names = _names(archive["joint_names"])
        actuators = [model.actuator(name + "_ctrl").id for name in joint_names]
        if (clock.ndim != 1 or len(clock) < 51
                or positions.shape != (len(clock), model.nq)
                or states.shape != (len(clock), mujoco.mj_stateSize(model, state_spec))
                or controls.shape != (len(clock) - 1, model.nu)
                or planned.shape != controls.shape
                or len(set(actuators)) != model.nu
                or expected.shape != (len(clock), 2, len(part_names))
                or _names(archive["hands"]) != SIDES
                or _names(archive["objects"]) != part_names
                or not np.allclose(clock, np.arange(len(clock)) / 1000, atol=1e-8, rtol=0)
                or not np.isfinite(positions).all() or not np.isfinite(states).all()):
            raise ValueError(f"Incompatible 1 kHz S2 trajectory: {trajectory}")
        loads = np.zeros((len(clock), 2, 5, len(REGIONS)), dtype=np.float64)
        depths = np.zeros_like(loads)
        palm = np.zeros((len(clock), 2), dtype=np.float64)
        palm_depth = np.zeros_like(palm)
        unknown = np.zeros_like(palm)
        hand_part = np.zeros_like(expected, dtype=np.float64)
        data = mujoco.MjData(model)
        wrench = np.zeros(6, dtype=np.float64)
        for step in range(len(clock)):
            mujoco.mj_setState(model, data, states[step], state_spec)
            if step and not np.allclose(data.ctrl[actuators], controls[step - 1],
                                        atol=1e-8, rtol=0):
                raise ValueError(f"Restored applied control differs at 1 kHz step {step}")
            mujoco.mj_forward(model, data)
            if not np.allclose(data.qpos, positions[step], atol=1e-8, rtol=0):
                raise ValueError(f"Restored qpos differs at 1 kHz step {step}")
            for index, contact in enumerate(data.contact):
                first, second = (int(geom) for geom in contact.geom)
                if first in mapping and int(model.geom_bodyid[second]) in stand:
                    hand_geom, part_geom = first, second
                elif second in mapping and int(model.geom_bodyid[first]) in stand:
                    hand_geom, part_geom = second, first
                else:
                    continue
                side, finger, region = mapping[hand_geom]
                part = stand[int(model.geom_bodyid[part_geom])]
                mujoco.mj_contactForce(model, data, index, wrench)
                force = max(0.0, float(wrench[0]))
                depth = max(0.0, -float(contact.dist))
                hand_part[step, side, part] += force
                if region == "palm":
                    palm[step, side] += force
                    palm_depth[step, side] = max(palm_depth[step, side], depth)
                elif finger is None:
                    unknown[step, side] += force
                else:
                    region_index = REGIONS.index(region)
                    loads[step, side, finger, region_index] += force
                    depths[step, side, finger, region_index] = max(
                        depths[step, side, finger, region_index], depth)
        if not np.allclose(hand_part, expected, atol=1e-6, rtol=1e-6):
            error = np.abs(hand_part - expected)
            location = np.unravel_index(int(error.argmax()), error.shape)
            raise ValueError(f"Independent 1 kHz contact force mismatch at {location}: {error.max():.6g} N")
        if unknown.any():
            raise ValueError(f"Unclassified hand contact force: {unknown.max():.6g} N")
        return dict(time_s=clock, qpos=positions, joint_names=joint_names, ctrl=controls,
                    force_n=loads, depth_m=depths, palm_n=palm, palm_depth_m=palm_depth,
                    hand_part_n=hand_part, inventory=inventory)


def _images(archive: h5py.File, count: int) -> dict[str, np.ndarray]:
    """Read original uint8 maps one frame at a time and retain pixel statistics."""
    result = {name: np.zeros((count, 2, 5), dtype=np.float64)
              for name in ("max", "mean", "sum", "nonzero", "saturated")}
    for side in range(2):
        for finger in range(5):
            path = f"robot/tactile/tacmap/{SITES[side * 5 + finger]}"
            dataset = archive[path]
            if dataset.shape != (count, 240, 240) or dataset.dtype != np.dtype("uint8"):
                raise ValueError(f"Invalid tactile map shape/dtype: {path}")
            for row in range(count):
                image = dataset[row]
                result["max"][row, side, finger] = image.max()
                result["mean"][row, side, finger] = image.mean()
                result["sum"][row, side, finger] = image.sum(dtype=np.int64)
                result["nonzero"][row, side, finger] = np.count_nonzero(image)
                result["saturated"][row, side, finger] = np.count_nonzero(image == 255)
    return result


def _confusion(force: np.ndarray, pixels: np.ndarray) -> dict:
    """Compare force presence to image presence in the same 20 Hz frames."""
    reference = force > 0
    observation = pixels > 0
    tn = int(np.count_nonzero(~reference & ~observation))
    fp = int(np.count_nonzero(~reference & observation))
    fn = int(np.count_nonzero(reference & ~observation))
    tp = int(np.count_nonzero(reference & observation))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return dict(tn=tn, fp=fp, fn=fn, tp=tp,
                precision=precision, recall=recall, f1=f1)


def _offset(force: np.ndarray, pixels: np.ndarray, max_lag_ms: int) -> dict:
    """Estimate image delay relative to force on common 1 ms support.

    Positive lag means the tactile image responds after the force. Every
    candidate uses the same interior 20 Hz rows to avoid boundary bias.
    An optimum tied across several millisecond lags is flagged as ambiguous.
    """
    rows = np.arange(len(pixels))
    rows = rows[(rows * STRIDE >= max_lag_ms)
                & (rows * STRIDE + max_lag_ms < len(force))]
    if not len(rows):
        return dict(lag_ms=None, ambiguous=True, reason="insufficient common support")
    observed = pixels[rows] > 0
    if not observed.any() or observed.all():
        return dict(lag_ms=None, ambiguous=True, reason="constant image activity")
    candidates = []
    for lag in range(-max_lag_ms, max_lag_ms + 1):
        reference = force[rows * STRIDE - lag] > 0
        if not reference.any() or reference.all():
            continue
        matrix = _confusion(reference, observed)
        candidates.append((lag, matrix["f1"], matrix))
    if not candidates:
        return dict(lag_ms=None, ambiguous=True, reason="no force on common support")
    best = max(item[1] for item in candidates)
    winners = [item for item in candidates if np.isclose(item[1], best, atol=1e-12, rtol=0)]
    chosen = min(winners, key=lambda item: (abs(item[0]), item[0]))
    return dict(lag_ms=chosen[0], f1=best, ambiguous=len(winners) > 1,
                tied_lags_ms=[item[0] for item in winners],
                common_frames=len(rows), confusion=chosen[2])


def _raw_grid_frame(model: mujoco.MjModel, data: mujoco.MjData,
                    sensor: object, site_index: int) -> dict:
    """Measure the original Tacmap point/ray overlap before quantization.

    The diagnostic uses the same transformed pad grid, stand boxes, 15 mm
    depth filter, piecewise uint8 conversion, and blur as Tacmap.sample.
    Geometric contact penetration and sensor-ray exit depth remain distinct.
    """
    from .tacmap import _box_depth, _quantize_blur

    pad = sensor._pads[site_index]
    rotation = data.xmat[pad.body].reshape(3, 3)
    center = data.xpos[pad.body] + rotation @ pad.center
    world_points = pad.points @ rotation.T + data.xpos[pad.body]
    world_directions = pad.directions @ rotation.T
    depth = np.zeros(len(pad.points), dtype=np.float64)
    overlap = np.zeros(len(pad.points), dtype=bool)
    candidates = 0
    for geom in sensor._boxes:
        half_sizes = model.geom_size[geom]
        if np.linalg.norm(center - data.geom_xpos[geom]) > (
                pad.radius + np.linalg.norm(half_sizes)):
            continue
        candidates += 1
        box_rotation = data.geom_xmat[geom].reshape(3, 3)
        local_points = (world_points - data.geom_xpos[geom]) @ box_rotation
        local_directions = world_directions @ box_rotation
        overlap |= np.all(np.abs(local_points) <= half_sizes, axis=1)
        depth = np.maximum(depth, _box_depth(local_points, local_directions, half_sizes))
    positive = depth[depth > 0]
    millimeters = depth * 1e3
    levels = np.where(millimeters < 0.5, millimeters / 0.005,
                      (millimeters - 0.5) / 0.03 + 100)
    preblur = np.clip(levels, 0, 255).astype(np.uint8)
    reconstructed = _quantize_blur(depth) if len(positive) else np.zeros((240, 240), dtype=np.uint8)
    if not overlap.any():
        reason = "grid_miss"
    elif not len(positive):
        reason = "depth_filter_loss"
    elif not np.any(preblur):
        reason = "quantization_loss"
    elif not np.any(reconstructed):
        reason = "blur_rounding_loss"
    else:
        reason = "sensor_grid_or_render_mismatch"
    return dict(reason=reason, candidate_boxes=candidates,
                overlapping_grid_points=int(np.count_nonzero(overlap)),
                valid_depth_points=len(positive),
                max_raw_depth_m=float(positive.max()) if len(positive) else 0.0,
                mean_positive_raw_depth_m=float(positive.mean()) if len(positive) else 0.0,
                sum_raw_depth_m=float(positive.sum()),
                preblur_nonzero_pixels=int(np.count_nonzero(preblur)),
                reconstructed_max_pixel=int(reconstructed.max()))


def _grid_false_negatives(model: mujoco.MjModel, trace: dict, sensor_dir: Path | None,
                          site_index: int, frame_indices: np.ndarray,
                          tip_force: np.ndarray, proximal_force: np.ndarray,
                          distal_force: np.ndarray, pixels: np.ndarray,
                          sensor: object | None, data: mujoco.MjData | None) -> dict:
    """Explain sensor-tip false negatives with unquantized grid geometry."""
    false_negative_rows = np.flatnonzero((tip_force[frame_indices] > 0) & (pixels == 0))
    if sensor_dir is None:
        return dict(status="sensor_dir_required", count=len(false_negative_rows),
                    fn_frames=[], reasons={})
    if sensor is None or data is None:
        raise ValueError("Sensor grid is unavailable for raw-depth diagnosis")
    rows = []
    reasons = {}
    for row in false_negative_rows:
        step = int(frame_indices[row])
        data.qpos[:] = trace["qpos"][step]
        mujoco.mj_forward(model, data)
        diagnosis = _raw_grid_frame(model, data, sensor, site_index)
        reason = diagnosis["reason"]
        reasons[reason] = reasons.get(reason, 0) + 1
        rows.append(dict(row=int(row), time_s=step / 1000,
                         sensor_tip_force_n=float(tip_force[step]),
                         proximal_force_n=float(proximal_force[step]),
                         distal_proxy_force_n=float(distal_force[step]),
                         **diagnosis))
    return dict(status="computed", count=len(rows), fn_frames=rows, reasons=reasons)


def _pair(trials: list[Path], recordings: list[Path]) -> list[tuple[Path, Path, dict]]:
    """Pair recordings by trajectory digest rather than repeated case names."""
    by_hash = {}
    for trial in trials:
        digest = file_hash(trial / "trajectory.npz")
        if digest in by_hash:
            raise ValueError(f"Duplicate trajectory among trials: {trial}")
        by_hash[digest] = trial
    pairs = []
    seen = set()
    for recording in recordings:
        with h5py.File(recording, "r") as archive:
            if (archive.attrs.get("schema") not in SCHEMAS
                    or not archive.attrs.get("complete")
                    or archive.attrs.get("probe")):
                raise ValueError(f"Unsupported or incomplete S2 recording: {recording}")
            evidence = json.loads(archive.attrs["evidence"])
        digest = evidence.get("trajectory.npz")
        if digest not in by_hash or digest in seen:
            raise ValueError(f"Unmatched or duplicate trajectory evidence: {recording}")
        trial = by_hash[digest]
        for name in ("scene.mjb", "layout.json"):
            if evidence.get(name) != file_hash(trial / name):
                raise ValueError(f"{recording} has mismatched {name} evidence")
        seen.add(digest)
        pairs.append((trial, recording, evidence))
    if seen != set(by_hash):
        raise ValueError(f"Missing recordings for {len(by_hash) - len(seen)} trials")
    return pairs


def audit_episode(trial: Path, recording: Path, evidence: dict, max_lag_ms: int = 100,
                  sensor_dir: Path | None = None) -> dict:
    """Compare one S2 episode's original contact forces and tactile pixels.

    Args:
        trial: Directory with the 1 kHz trajectory and matching compiled scene.
        recording: Complete, non-probe 20 Hz S2 recording.
        evidence: Verified recording hashes, including trajectory and scene.
        max_lag_ms: Symmetric integer millisecond lag search bound.
        sensor_dir: Official TH/4F point and normal grids. When omitted, raw
            grid false-negative reasons are explicitly unavailable.

    Returns:
        Per-finger zero-lag matrices, offset estimates, category force and
        penetration traces, and pixel intensity statistics. Force is in N,
        collision penetration in m and pixels are uncalibrated uint8 values.

    Raises:
        ValueError: Scene, clocks, identities, states, or archived data disagree.
    """
    model = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
    with h5py.File(recording, "r") as archive:
        schema = archive.attrs["schema"]
        part_names = _names(archive["robot/part_names"][:])
        trace = _contacts(model, trial / "trajectory.npz", part_names)
        indices = np.arange(0, len(trace["ctrl"]) - 49, STRIDE)
        if schema == SCHEMAS[0]:
            indices = np.arange(0, len(trace["ctrl"]), STRIDE)
        count = len(indices)
        layout = json.loads((trial / "layout.json").read_text())
        qpos_indices = layout["qpos_indices"]
        if (layout.get("schema") != "s2_sharpa_joint58_v1"
                or layout.get("active") != list(trace["joint_names"])
                or _names(archive["robot/joint_names"][:]) != trace["joint_names"]
                or archive["robot/qpos"].shape != (count, 58)
                or archive["action/commanded"].shape != (count, 58)
                or archive["robot/contact_normal_n"].shape != (count, 2, len(part_names))
                or _names(archive["robot/hand_names"][:]) != SIDES
                or not np.array_equal(archive["time/seconds"][:], indices / 1000)
                or not np.allclose(archive["robot/qpos"][:],
                                   trace["qpos"][indices][:, qpos_indices], atol=1e-8, rtol=0)
                or not np.allclose(archive["robot/contact_normal_n"][:],
                                   trace["hand_part_n"][indices], atol=1e-6, rtol=1e-6)):
            raise ValueError(f"20 Hz recording differs from the 1 kHz trajectory: {recording}")
        if schema == SCHEMAS[1]:
            if (not np.array_equal(archive["time/next_seconds"][:], (indices + 50) / 1000)
                    or archive["robot/next_qpos"].shape != (count, 58)
                    or not np.allclose(archive["robot/next_qpos"][:],
                                       trace["qpos"][indices + 50][:, qpos_indices],
                                       atol=1e-8, rtol=0)):
                raise ValueError(f"Recording next-state alignment differs: {recording}")
            frame_indices = np.append(indices, indices[-1] + STRIDE)
        else:
            frame_indices = indices
        commanded = archive["action/commanded"][:]
        applied = trace["ctrl"][indices]
        control_error = np.abs(commanded - applied)
        images = _images(archive, len(frame_indices))
    sensor = None
    geometry_data = None
    sensor_evidence = None
    if sensor_dir is not None:
        from .tacmap import Tacmap

        sensor_dir = sensor_dir.resolve(strict=True)
        sensor = Tacmap(model, sensor_dir)
        geometry_data = mujoco.MjData(model)
        sensor_evidence = {
            f"tactileSensor_map_{group}_{kind}.npy": file_hash(
                sensor_dir / f"tactileSensor_map_{group}_{kind}.npy")
            for group in ("TH", "4F") for kind in ("point", "normal")
        }
    frames = []
    per_finger = []
    for side in range(2):
        for finger in range(5):
            site = SITES[side * 5 + finger]
            regions = trace["force_n"][:, side, finger]
            depths = trace["depth_m"][frame_indices, side, finger]
            pixels = images["max"][:, side, finger]
            categories = {name: regions[:, index] for index, name in enumerate(REGIONS)}
            categories["proximal_contact"] = regions[:, 0] + regions[:, 1]
            categories["whole_finger"] = regions.sum(axis=1)
            exact_geoms = [row for row in trace["inventory"]
                           if row["side"] == SIDES[side] and row["finger"] == FINGERS[finger]
                           and row["region"] == "sensor_tip"]
            matrices = {name: _confusion(values[frame_indices], pixels)
                        for name, values in categories.items()
                        if name != "sensor_tip" or exact_geoms}
            offsets = {name: _offset(values, pixels, max_lag_ms)
                       for name, values in categories.items()
                       if name != "sensor_tip" or exact_geoms}
            if exact_geoms:
                tip = categories["sensor_tip"][frame_indices]
                proximal = categories["proximal_contact"][frame_indices]
                relevant = (tip > 0) | (proximal > 0)
                classes = {
                    "tip_only": (tip > 0) & (proximal == 0),
                    "proximal_only": (tip == 0) & (proximal > 0),
                    "simultaneous_tip_and_proximal": (tip > 0) & (proximal > 0),
                }
                matrices["sensor_tip_vs_proximal"] = dict(
                    **_confusion(tip[relevant], pixels[relevant]),
                    compared_frames=int(np.count_nonzero(relevant)),
                    simultaneous_tip_and_proximal=int(np.count_nonzero(classes[
                        "simultaneous_tip_and_proximal"])),
                    contact_classes={name: dict(frames=int(np.count_nonzero(mask)),
                                                image_active=int(np.count_nonzero(mask & (pixels > 0))),
                                                image_inactive=int(np.count_nonzero(mask & (pixels == 0))))
                                     for name, mask in classes.items()})
            else:
                matrices["sensor_tip_vs_proximal"] = None
            if exact_geoms:
                diagnosis = _grid_false_negatives(
                    model, trace, sensor_dir, side * 5 + finger, frame_indices,
                    categories["sensor_tip"], categories["proximal_contact"],
                    categories["distal_proxy"], pixels, sensor, geometry_data)
            else:
                diagnosis = dict(status="no_named_collidable_sensor_pad",
                                 count=0, fn_frames=[], reasons={})
            missed = np.flatnonzero((categories["whole_finger"] > 0)
                                    & ~np.isin(np.arange(len(regions)), frame_indices))
            per_finger.append(dict(site=site, named_collidable_sensor_pad=bool(exact_geoms),
                                   confusion=matrices, temporal_offset=offsets,
                                   sensor_tip_false_negative_grid=diagnosis,
                                   peak_force_n={name: float(values.max()) for name, values in categories.items()},
                                   max_penetration_m={name: float(depths[:, index].max())
                                                      for index, name in enumerate(REGIONS)},
                                   peak_1khz_penetration_m={
                                       name: float(trace["depth_m"][:, side, finger, index].max())
                                       for index, name in enumerate(REGIONS)},
                                   contact_1khz_states_between_frames=len(missed),
                                   active_image_frames=int(np.count_nonzero(pixels)),
                                   peak_pixel=int(images["max"][:, side, finger].max()),
                                   total_pixel_intensity=int(images["sum"][:, side, finger].sum())))
            frames.append(dict(site=site,
                               force_n={name: values[frame_indices].tolist()
                                        for name, values in categories.items()},
                               penetration_m={name: depths[:, index].tolist()
                                              for index, name in enumerate(REGIONS)},
                               pixels={name: values[:, side, finger].tolist()
                                       for name, values in images.items()}))
    return dict(trial=str(trial), recording=str(recording), schema=schema,
                evidence=evidence, actions=count, frames=len(frame_indices),
                time_s=(frame_indices / 1000).tolist(),
                normal_force_reference="MuJoCo solved hand/stand normal load; force > 0",
                image_observation="Original tacmap max pixel > 0",
                raw_grid_method="Tacmap surface points and box ray exit depths before uint8 quantization and Gaussian blur",
                sensor_grid_sha256=sensor_evidence,
                sensor_tip_limitation="Only explicitly named collidable pad geometry is attributed to the sensor; distal body contacts remain a proxy, and the exact pixel contact patch is not localized",
                applied_control_vs_recorded=dict(max_abs_error=float(control_error.max()),
                                                 differing_elements=int(np.count_nonzero(control_error > 1e-8)),
                                                 recorded_field="action/commanded",
                                                 applied_field="trajectory ctrl"),
                palm=dict(peak_force_n=trace["palm_n"].max(axis=0).tolist(),
                          max_penetration_m=trace["palm_depth_m"].max(axis=0).tolist()),
                geometry_inventory=trace["inventory"], per_finger=per_finger,
                frame_traces=frames)


def audit(trials: list[Path], recordings: list[Path], output: Path,
          max_lag_ms: int = 100, sensor_dir: Path | None = None) -> dict:
    """Write an exclusive JSON report for hash-paired trials and recordings.

    Args:
        trials: Original S2 trial directories; each has a unique trajectory.
        recordings: Complete HDF5 files corresponding exactly to the trials.
        output: New report path; existing output is never overwritten.
        max_lag_ms: Symmetric lag search bound in integer milliseconds.
        sensor_dir: Official sensor grids for raw-depth FN diagnosis.

    Returns:
        Report with one episode per input recording and explicit pixel,
        collision, force, and time units.

    Raises:
        ValueError: Inputs cannot be uniquely paired or replayed.
        FileExistsError: The output path already exists.
    """
    if not trials or not recordings or max_lag_ms < 0 or max_lag_ms > 1000:
        raise ValueError("Require paired inputs and a lag bound of 0..1000 ms")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    pairs = _pair([path.resolve(strict=True) for path in trials],
                  [path.resolve(strict=True) for path in recordings])
    episodes = [audit_episode(trial, recording, evidence, max_lag_ms, sensor_dir)
                for trial, recording, evidence in pairs]
    report = dict(schema="s2_tactile_contact_audit_v2", mujoco_version=mujoco.__version__,
                  max_lag_ms=max_lag_ms, regions=REGIONS, sites=SITES,
                  episodes=episodes)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main() -> None:
    """Audit one episode or hash-pair a trial list with a recording directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--trial", type=Path)
    sources.add_argument("--trials-list", type=Path)
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--recordings", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sensor-dir", type=Path,
                        help="Official TH/4F sensor grids for raw false-negative diagnosis")
    parser.add_argument("--max-lag-ms", type=int, default=100)
    args = parser.parse_args()
    if args.trial is not None:
        if args.recording is None or args.recordings is not None:
            parser.error("--trial requires exactly --recording")
        trials = [args.trial]
        recordings = [args.recording]
    else:
        if args.recordings is None or args.recording is not None:
            parser.error("--trials-list requires exactly --recordings")
        trials = [Path(line) for line in args.trials_list.read_text().splitlines() if line.strip()]
        recordings = sorted(args.recordings.rglob("*.hdf5"))
    report = audit(trials, recordings, args.output, args.max_lag_ms, args.sensor_dir)
    print(json.dumps(dict(output=str(args.output.resolve()),
                          episodes=len(report["episodes"])), ensure_ascii=False))


if __name__ == "__main__":
    main()
