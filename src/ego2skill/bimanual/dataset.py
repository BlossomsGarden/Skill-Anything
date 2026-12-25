"""Build strictly causal action chunks from an accepted robot rollout, not a wrist teacher."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ego2skill.tools.io import file_hash, read


ARM_INDICES = np.r_[np.arange(7), np.arange(27, 34)]
HAND_INDICES = np.r_[np.arange(7, 27), np.arange(34, 54)]
ACTION_ENCODING = "arm_step_delta_hand_absolute_v1"


def encode_action_targets(state: np.ndarray, command: np.ndarray) -> np.ndarray:
    """Convert absolute commands to arm deltas plus absolute hand targets.

    Args:
        state: Measured joint positions at the current observations, radians [T,54].
        command: Position commands for the following transitions, radians [T-1,54].

    Returns:
        Mixed action targets [T-1,54]. The first arm target is relative to the
        initial measured position and later arm targets are relative to the
        previous arm position command; hand channels remain absolute targets.

    Raises:
        ValueError: State and command shapes are not aligned or contain nonfinite values.
    """
    state = np.asarray(state, dtype=np.float32)
    command = np.asarray(command, dtype=np.float32)
    if (state.ndim != 2 or command.ndim != 2 or state.shape[1:] != (54,)
            or command.shape != (state.shape[0] - 1, 54)
            or not np.isfinite(state).all() or not np.isfinite(command).all()):
        raise ValueError("Expected finite state [T,54] and command [T-1,54] arrays")
    targets = command.copy()
    previous = np.vstack((state[0], command[:-1]))
    targets[:, ARM_INDICES] -= previous[:, ARM_INDICES]
    return targets


def decode_action_chunk(targets: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Decode a mixed action chunk into absolute position commands.

    Args:
        targets: Normalized-decoded mixed targets [H,54], with arm deltas and
            absolute hand positions, radians.
        start: Current absolute joint positions before the chunk, radians [54].

    Returns:
        Absolute position commands [H,54]. Arm deltas are cumulatively applied
        from ``start``; hand channels are copied unchanged.

    Raises:
        ValueError: Inputs do not have the expected finite shapes.
    """
    targets = np.asarray(targets, dtype=np.float32)
    start = np.asarray(start, dtype=np.float32)
    if (targets.ndim != 2 or targets.shape[1:] != (54,) or start.shape != (54,)
            or not np.isfinite(targets).all() or not np.isfinite(start).all()):
        raise ValueError("Expected finite mixed targets [H,54] and start [54]")
    commands = targets.copy()
    commands[:, ARM_INDICES] = start[ARM_INDICES] + np.cumsum(targets[:, ARM_INDICES], axis=0)
    return commands


def input_hashes(trial: Path, images: Path) -> dict[str, str]:
    """Bind the canonical training view to the reviewed robot evidence.

    Args:
        trial: Robot trial with an evidence manifest and a completed verdict.
        images: The trial's own train_view/images.npz, not a sibling rollout.

    Returns:
        Input hashes relative to the trial for checkpoint and preflight checks.

    Raises:
        ValueError: A source changed after review or the image path is foreign.
    """
    if images.resolve(strict=True) != trial.resolve() / "train_view/images.npz":
        raise ValueError("Use the canonical training render for this rollout")
    evidence = read(trial / "evidence.json")
    names = ("scene.mjb", "trajectory.npz", "layout.json", "contacts.npz", "program.json")
    hashes = {name: file_hash(trial / name) for name in names}
    if any(evidence.get(name) != digest for name, digest in hashes.items()):
        raise ValueError("Robot training inputs differ from reviewed evidence")
    for name in ("train_view/images.npz", "result.json", "review/verdict.json"):
        hashes[name] = file_hash(trial / name)
    image_key = "train_view/images.npz"
    if image_key in evidence and hashes[image_key] != evidence[image_key]:
        raise ValueError(f"Training images differ from reviewed evidence: {trial}")
    if read(trial / "result.json").get("visual_review") != read(trial / "review/verdict.json"):
        raise ValueError("Trial verdict does not match review")
    return hashes


@dataclass(frozen=True)
class Demonstration:
    """One sequence of RGB observations, joint states and transition targets.

    Attributes:
        rgb: Current single camera, uint8 [T,224,224,3].
        state: Measured radians, float32 [T,54].
        action: Absolute position command before each next frame, radians [T-1,54].
        force: Next-frame normal loads, newtons [T-1,12], left then right.
        names: Active actuator names, in the same order as state and action.
    """

    rgb: np.ndarray
    state: np.ndarray
    action: np.ndarray
    force: np.ndarray
    names: tuple[str, ...]


def load_demo(trial: Path, images: Path) -> Demonstration:
    """Read one physically accepted trial with its reviewed intent and aligned render.

    Args:
        trial: Robot rollout directory, including result and force replay files.
        images: Rendered images.npz for the same trajectory.

    Returns:
        One observation per rendered state and one fewer transitions.

    Raises:
        ValueError: Failed or incomplete verification, wrong timing or malformed arrays.
    """
    result = read(trial / "result.json")
    if (result.get("teacher_candidate") is not True or result.get("task_success") is not True
            or result.get("physics_valid") is not True or result.get("unsupported_samples") != 0
            or result.get("replay", {}).get("passed") is not True
            or any(result.get("acceptance", {}).get(key) != "pass"
                   for key in ("execution", "process", "result", "intent"))):
        raise ValueError(f"Refusing unverified robot demonstration: {trial}")
    layout = read(trial / "layout.json")
    names = tuple(layout["active"])
    with np.load(images) as rendered:
        rgb = rendered["rgb"]
        indices = rendered["indices"]
    with np.load(trial / "trajectory.npz") as trajectory:
        clock = trajectory["time_s"]
        state = trajectory["joint_position"]
        command = trajectory["ctrl"]
    with np.load(trial / "contacts.npz") as contacts:
        if (not np.array_equal(clock, contacts["time_s"])
                or list(contacts["hand_names"]) != ["left", "right"]
                or list(contacts["region_names"]) != ["thumb", "index", "middle", "ring", "pinky", "palm"]):
            raise ValueError("Contact order or clock mismatch")
        normal = contacts["normal_n"]
    count = len(clock)
    if (len(names) != 54 or len(set(names)) != 54 or count < 2 or clock.shape != (count,)
            or np.any(np.diff(clock) <= 0) or state.shape != (count, 54)
            or command.shape != (count - 1, 54) or normal.shape != (count, 2, 6)
            or np.any(normal < 0) or not all(np.isfinite(array).all() for array in (clock, state, command, normal))):
        raise ValueError("Invalid robot arrays or actuator order")
    if (indices.ndim != 1 or indices.dtype.kind != "i" or len(indices) < 2
            or indices[0] != 0 or indices[-1] >= count or np.any(np.diff(indices) <= 0)
            or rgb.dtype != np.uint8 or rgb.shape != (len(indices), 224, 224, 3)
            or not np.allclose(clock[indices], np.arange(len(indices)) / 30., atol=0.001)
            or abs(clock[-1] - clock[indices[-1]]) > 1 / 30.):
        raise ValueError("Invalid 30 Hz render indices or RGB shape")
    return Demonstration(rgb, state[indices].astype(np.float32), command[indices[1:] - 1].astype(np.float32),
                         normal[indices[1:]].reshape(-1, 12).astype(np.float32), names)


def prepare(demo: Demonstration, prompt: str, horizon: int) -> tuple[dict, dict]:
    """Normalize one training demonstration and tokenize its current state.

    Args:
        demo: Accepted sequence with T observations.
        prompt: Task instruction for the language prefix.
        horizon: Number H of future commands; no padded transitions are used.

    Returns:
        Batch arrays with T-H overlapping windows and a JSON-compatible decoding
        specification. Force targets are standardized separately from actions.
    """
    from openpi.models.tokenizer import PaligemmaTokenizer

    if not 1 <= horizon <= len(demo.action) or not prompt.strip():
        raise ValueError("Expected a nonempty instruction and a valid action horizon")
    count = len(demo.action) - horizon + 1
    expected = [f"{prefix}A{number}" for prefix in ("", "multi_") for number in range(1, 8)]
    if [demo.names[index] for index in ARM_INDICES] != expected:
        raise ValueError("Unexpected arm order in 54-axis layout")
    targets = np.stack([
        encode_action_targets(demo.state[start:start + horizon + 1], demo.action[start:start + horizon])
        for start in range(count)
    ])
    state_center = (demo.state.max(axis=0) + demo.state.min(axis=0)) / 2
    state_scale = np.maximum(np.ptp(demo.state, axis=0) / 2, 0.01)
    action_center = (targets.max(axis=(0, 1)) + targets.min(axis=(0, 1))) / 2
    action_scale = np.maximum(np.ptp(targets, axis=(0, 1)) / 2, 0.01)
    mean = demo.force.mean(axis=0)
    std = np.maximum(demo.force.std(axis=0), 0.01)
    states = (demo.state[:count] - state_center) / state_scale
    tokenizer = PaligemmaTokenizer(max_len=256)
    encoded = [tokenizer.tokenize(prompt, state) for state in states]
    tokens, masks = map(np.stack, zip(*encoded, strict=True))
    if masks[:, -1].any():
        raise ValueError("State prompt may have been truncated")
    steps = np.arange(count)[:, None] + np.arange(horizon)
    batch = dict(image=demo.rgb[:count], state=states, tokens=tokens.astype(np.int32), token_mask=masks,
                 actions=(targets - action_center) / action_scale,
                 forces=(demo.force[steps] - mean) / std)
    spec = dict(joint_names=list(demo.names), state_center=state_center.tolist(),
                state_scale=state_scale.tolist(), action_center=action_center.tolist(),
                action_scale=action_scale.tolist(), action_encoding=ACTION_ENCODING,
                arm_indices=ARM_INDICES.tolist(), hand_indices=HAND_INDICES.tolist(), prompt=prompt,
                force_mean_n=mean.tolist(), force_std_n=std.tolist(), horizon=horizon, token_length=256)
    return batch, spec


def prepare_many(trials: list[Path], prompt: str, horizon: int) -> tuple[dict, dict]:
    """Prepare independent windows from reviewed trials with shared normalization.

    Args:
        trials: Ordered rollout directories with canonical training renders.
        prompt: Task instruction shared by every rollout.
        horizon: Number of future commands in each window; every rollout must
            have at least this many transitions.

    Returns:
        Concatenated batch arrays with the same keys as `prepare`, and a
        JSON-compatible decoding specification. `trials`, `trial_sources`, and
        `window_counts` record the ordered inputs and their individual windows.

    Raises:
        ValueError: Inputs are empty or invalid, a rollout is repeated, action
            sequences are identical, or actuator names differ between rollouts.
    """
    from openpi.models.tokenizer import PaligemmaTokenizer

    if not trials or not prompt.strip() or horizon < 1:
        raise ValueError("Expected trials, a nonempty instruction and a positive action horizon")
    paths = []
    sources = []
    demos = []
    counts = []
    targets = []
    seen_paths = set()
    seen_trajectories = set()
    expected_arms = [f"{prefix}A{number}" for prefix in ("", "multi_") for number in range(1, 8)]
    for trial in trials:
        path = trial.resolve(strict=True)
        if path in seen_paths:
            raise ValueError(f"Repeated robot trial: {path}")
        images = path / "train_view/images.npz"
        demo = load_demo(path, images)
        source = input_hashes(path, images)
        if "train_view/images.npz" not in read(path / "evidence.json"):
            raise ValueError(f"Missing reviewed training render: {path}")
        trajectory_hash = source["trajectory.npz"]
        if trajectory_hash in seen_trajectories:
            raise ValueError(f"Repeated robot trajectory: {path}")
        if any(np.array_equal(demo.action, previous.action) for previous in demos):
            raise ValueError(f"Repeated robot actions: {path}")
        if demos and demo.names != demos[0].names:
            raise ValueError(f"Actuator names differ between robot trials: {path}")
        if [demo.names[index] for index in ARM_INDICES] != expected_arms:
            raise ValueError(f"Unexpected arm order in 54-axis layout: {path}")
        if horizon > len(demo.action):
            raise ValueError(f"Action horizon exceeds robot trial: {path}")
        count = len(demo.action) - horizon + 1
        trial_targets = np.stack([
            encode_action_targets(demo.state[start:start + horizon + 1], demo.action[start:start + horizon])
            for start in range(count)
        ])
        seen_paths.add(path)
        seen_trajectories.add(trajectory_hash)
        paths.append(str(path))
        sources.append(source)
        demos.append(demo)
        counts.append(count)
        targets.append(trial_targets)

    all_states = np.concatenate([demo.state for demo in demos])
    all_targets = np.concatenate(targets)
    all_forces = np.concatenate([demo.force for demo in demos])
    state_center = (all_states.max(axis=0) + all_states.min(axis=0)) / 2
    state_scale = np.maximum(np.ptp(all_states, axis=0) / 2, 0.01)
    action_center = (all_targets.max(axis=(0, 1)) + all_targets.min(axis=(0, 1))) / 2
    action_scale = np.maximum(np.ptp(all_targets, axis=(0, 1)) / 2, 0.01)
    mean = all_forces.mean(axis=0)
    std = np.maximum(all_forces.std(axis=0), 0.01)

    states = np.concatenate([
        (demo.state[:count] - state_center) / state_scale
        for demo, count in zip(demos, counts, strict=True)
    ])
    tokenizer = PaligemmaTokenizer(max_len=256)
    encoded = [tokenizer.tokenize(prompt, state) for state in states]
    tokens, masks = map(np.stack, zip(*encoded, strict=True))
    if masks[:, -1].any():
        raise ValueError("State prompt may have been truncated")
    forces = np.concatenate([
        (demo.force[np.arange(count)[:, None] + np.arange(horizon)] - mean) / std
        for demo, count in zip(demos, counts, strict=True)
    ])
    batch = dict(image=np.concatenate([demo.rgb[:count] for demo, count in zip(demos, counts, strict=True)]),
                 state=states, tokens=tokens.astype(np.int32), token_mask=masks,
                 actions=(all_targets - action_center) / action_scale, forces=forces)
    spec = dict(joint_names=list(demos[0].names), state_center=state_center.tolist(),
                state_scale=state_scale.tolist(), action_center=action_center.tolist(),
                action_scale=action_scale.tolist(), action_encoding=ACTION_ENCODING,
                arm_indices=ARM_INDICES.tolist(), hand_indices=HAND_INDICES.tolist(), prompt=prompt,
                force_mean_n=mean.tolist(), force_std_n=std.tolist(), horizon=horizon, token_length=256,
                trials=paths, trial_sources=sources, window_counts=counts)
    return batch, spec
