"""Build an isolated, resumable 100-episode S2 joint72 release before training.

Run from the repository root in an environment with the simulation dependencies.
Separate interpreters can be supplied for recording, tactile audit and dataset
construction; no packages are copied between environments. Existing 90-episode
jobs and their artifacts are never read or changed by this entry point.

All numerically accepted candidates undergo physical/temporal screening. Image
review is limited to the provisional 100 and replacement candidates, with a
default ceiling of 140 attempts; all final 100 require independent passing
visual reports. The standalone ``gate --root CAMPAIGN`` command reruns the
independent preflight before either trainer consumes the published inputs.
Recording and tactile auditing use independent shard processes. Their worker
limits can be changed on resume; failed shard logs and partial outputs remain
in their attempt directories, while only completed shards enter the ledger.
"""

from __future__ import annotations

import argparse
import atexit
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Callable
import uuid


REPO = Path(__file__).resolve().parents[3]
TARGET = 100
SOURCE_SHA256 = "45156b0f265c0d2eac124f6f4a4dcdcb4e0274f36df29d3653a24566838518ca"
SOURCE_FILES = ("mjcf/s2_tianji_sharpa.xml", "urdf/S2_Tianji_Sharpa_fixedbase.urdf")
SENSOR_FILES = tuple(f"tactileSensor_map_{group}_{kind}.npy"
                     for group in ("TH", "4F") for kind in ("point", "normal"))


def _hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _save(path: Path, value: object, scratch: Path) -> None:
    """Atomically publish campaign metadata using task-owned scratch space."""
    scratch.mkdir(parents=True, mode=0o700, exist_ok=True)
    temporary = scratch / f"{path.name}.{uuid.uuid4().hex}.json"
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _source_files(source: Path) -> dict[str, str]:
    """Hash the exact robot XML, physics URDF and referenced mesh assets."""
    import xml.etree.ElementTree as element_tree

    xml = source / SOURCE_FILES[0]
    root = element_tree.parse(xml).getroot()
    meshes = {asset.get("file") for asset in root.findall(".//asset/mesh")}
    if not meshes or None in meshes:
        raise ValueError("S2 source has missing mesh references")
    files = (*SOURCE_FILES, *(f"meshes/{name}" for name in sorted(meshes)))
    hashes = {}
    for name in files:
        path = source / name
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(source):
            raise ValueError(f"Missing or linked S2 source file: {path}")
        hashes[name] = _hash(path)
    return hashes


def _named(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not name.replace("-", "").replace("_", "").isalnum():
        raise argparse.ArgumentTypeError("Expected NAME=PATH")
    return name, Path(path).expanduser().resolve(strict=True)


def _command(python: Path, module: str, *arguments: object) -> list[str]:
    return [str(python), "-m", f"ego2skill.touchwam.{module}", *(str(arg) for arg in arguments)]


class Campaign:
    """Own one source-pinned campaign and its recoverable stage ledger.

    Attributes:
        root: Exclusive release workspace, never a legacy job directory.
        state: Completed stage artifacts and abandoned attempt paths.
        fingerprint: Immutable source, teacher, sensor and option snapshot.
    """

    def __init__(self, root: Path, fingerprint: dict, resume: bool) -> None:
        self.root = root
        self.scratch = root / "tmp" / "s2_pipeline100"
        self.state_path = root / "state.json"
        self.inputs_path = root / "inputs.json"
        if not resume:
            root.mkdir(parents=True, mode=0o700, exist_ok=False)
        self.lock = (root / "pipeline100.lock").open("a+")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atexit.register(self.lock.close)
        if resume:
            if not self.inputs_path.is_file() or not self.state_path.is_file():
                raise ValueError("Cannot resume without a complete campaign ledger")
            if _read(self.inputs_path) != fingerprint:
                raise ValueError("Campaign inputs or source hashes changed; use a new root")
            self.state = _read(self.state_path)
        else:
            self.state = {}
            _save(self.inputs_path, fingerprint, self.scratch)
            _save(self.state_path, self.state, self.scratch)
        self.fingerprint = fingerprint

    def stage(self, name: str, run) -> dict[str, Path]:
        """Reuse hash-checked outputs or rerun an interrupted stage in a new attempt."""
        entry = self.state.get(name, {})
        if entry.get("status") == "complete":
            paths = {key: Path(path) for key, path in entry["artifacts"].items()}
            if any(not path.is_file() or _hash(path) != entry["hashes"][key]
                   for key, path in paths.items()):
                raise ValueError(f"Completed stage changed: {name}")
            return paths
        work, attempts = self._begin_stage(name)
        return self._complete_stage(name, attempts, run(work))

    def _begin_stage(self, name: str) -> tuple[Path, list[str]]:
        """Reserve a fresh attempt and publish its running state on the owner thread."""
        entry = self.state.get(name, {})
        attempts = list(entry.get("attempts", []))
        number = len(attempts) + 1
        work = self.root / "stages" / name / f"attempt-{number:03d}"
        while work.exists():
            number += 1
            work = self.root / "stages" / name / f"attempt-{number:03d}"
        work.mkdir(parents=True, mode=0o700, exist_ok=False)
        attempts.append(str(work))
        self.state[name] = dict(status="running", attempts=attempts)
        _save(self.state_path, self.state, self.scratch)
        return work, attempts

    def _complete_stage(self, name: str, attempts: list[str],
                        artifacts: dict[str, Path]) -> dict[str, Path]:
        """Hash and publish a worker's outputs on the campaign owner thread."""
        if not artifacts or any(not path.is_file() for path in artifacts.values()):
            raise ValueError(f"Incomplete stage outputs: {name}")
        paths = {key: str(path.resolve(strict=True)) for key, path in artifacts.items()}
        self.state[name] = dict(status="complete", attempts=attempts,
                                artifacts=paths, hashes={key: _hash(Path(path))
                                                         for key, path in paths.items()})
        _save(self.state_path, self.state, self.scratch)
        return {key: Path(path) for key, path in paths.items()}

    def parallel_stages(self, jobs: dict[str, Callable[[Path], dict[str, Path]]],
                        workers: int) -> dict[str, dict[str, Path]]:
        """Run independent stages concurrently while serializing ledger updates.

        Completed stages are checked and reused. Failed attempts retain their
        outputs and logs; resume starts new attempt directories for those stages.
        All started workers finish before an error is reported.
        """
        results = {}
        pending = {}
        for name, run in jobs.items():
            if self.state.get(name, {}).get("status") == "complete":
                results[name] = self.stage(name, run)
            else:
                pending[name] = run
        if not pending:
            return results
        failures = []
        with ThreadPoolExecutor(max_workers=min(workers, len(pending))) as executor:
            futures = {}
            for name, run in pending.items():
                work, attempts = self._begin_stage(name)
                futures[executor.submit(run, work)] = (name, attempts, work)
            for future in as_completed(futures):
                name, attempts, work = futures[future]
                try:
                    results[name] = self._complete_stage(name, attempts, future.result())
                except Exception as error:
                    failures.append((name, work, error))
        if failures:
            details = ", ".join(f"{name} ({work}): {error}" for name, work, error in failures)
            raise RuntimeError(f"Shard stages failed; preserve attempts and retry with --resume: {details}") from failures[0][2]
        return results


def _run(command: list[str], pythonpath: Path, log: Path | None = None) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(pythonpath), env.get("PYTHONPATH", ""))))
    print(shlex.join(command), flush=True)
    if log is None:
        subprocess.run(command, cwd=REPO, env=env, check=True)
        return
    with log.open("x") as stream:
        completed = subprocess.run(command, cwd=REPO, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"Command exited {completed.returncode}; see {log}")


def _scene(campaign: Campaign, args: argparse.Namespace) -> Path:
    if args.scene is not None:
        scene = args.scene
    else:
        def compile_scene(work: Path) -> dict[str, Path]:
            output = work / "scene"
            _run(_command(args.simulation_python, "s2", "--training-physics",
                          "--source", args.source, "--stand", args.stand,
                          "--trial", args.trial, "--table-edge", args.table_edge,
                          "--placement", *args.placement, "--output", output), REPO / "src")
            return {name: output / name for name in
                    ("scene.mjb", "robot.mjb", "audit.json", "layout.json", "scene.xml")}

        scene = campaign.stage("scene", compile_scene)["scene.mjb"].parent
    audit = _read(scene / "audit.json")
    layout = _read(scene / "layout.json")
    if (not audit.get("training_physics") or audit.get("source_sha256") !=
            campaign.fingerprint["source_files"][SOURCE_FILES[0]]
            or audit.get("stand_sha256") != campaign.fingerprint["stand_sha256"]
            or audit.get("initial_contacts") != 0
            or layout.get("schema") != "s2_sharpa_joint58_v1"
            or len(layout.get("active", [])) != 58 or not (scene / "scene.mjb").is_file()):
        raise ValueError("Scene is not an audited compilation of this S2 source and stand")
    return scene


def _design(campaign: Campaign, args: argparse.Namespace, scene: Path,
            stratum: str, envelope: Path | None, wave: int) -> tuple[Path, Path]:
    def generate(work: Path) -> dict[str, Path]:
        root = work / "design"
        answer = _read(args.design_answer) if args.design_answer is not None else None
        if wave and answer is None:
            previous = campaign.state[f"design-{stratum}-000"]["artifacts"]["answer"]
            answer = _read(Path(previous))
        if answer is not None:
            answer["seed"] = int(_digest(dict(seed=answer["seed"], stratum=stratum,
                                              wave=wave))[:8], 16)
            answer_dir = root / "design"
            answer_dir.mkdir(parents=True)
            _save(answer_dir / "answer.json", answer, campaign.scratch)
        command = _command(args.simulation_python, "s2_design", "--root", root,
                           "--scene", scene, "--count", args.wave_size)
        if envelope is not None:
            command.extend(("--envelope", str(envelope)))
        _run(command, REPO / "src")
        variants = _read(root / "variants.json")
        if (variants.get("schema") != "s2_scene_variants_v2"
                or variants.get("source_scene_sha256") != _hash(scene / "scene.mjb")):
            raise ValueError("Design is not bound to the audited scene")
        return {"recipes": root / "recipes.json", "variants": root / "variants.json",
                "answer": root / "design" / "answer.json"}

    outputs = campaign.stage(f"design-{stratum}-{wave:03d}", generate)
    return outputs["recipes"], outputs["variants"]


def _screen(campaign: Campaign, args: argparse.Namespace, scene: Path,
            stratum: str, wave: int, recipes: Path, variants: Path) -> Path:
    def screen(work: Path) -> dict[str, Path]:
        output = work / "screen"
        _run(_command(args.simulation_python, "s2_batch", "--scene", scene,
                      "--trial", args.trial, "--urdf", args.source / SOURCE_FILES[1],
                      "--recipes", recipes, "--variants", variants,
                      "--control-interval-ms", 50,
                      "--workers", args.workers, "--output", output), REPO / "src")
        return {"batch": output / "batch.json"}

    return campaign.stage(f"screen-{stratum}-{wave:03d}", screen)["batch"]


def _candidates(batch: Path, variants: Path, scene: Path) -> list[Path]:
    """Accept only a complete v3 screen tied to this audited base scene."""
    data = _read(batch)
    if (data.get("schema") != "s2_fold_physics_batch_v3"
            or data.get("total") != len(data.get("cases", []))
            or _read(variants).get("source_scene_sha256") != _hash(scene / "scene.mjb")):
        raise ValueError(f"Incomplete or foreign physical screen: {batch}")
    trials = []
    for row in data["cases"]:
        if row.get("status") != "physics_passed":
            continue
        trial = Path(row["trial"]).resolve(strict=True)
        if (not trial.is_relative_to(batch.parent)
                or _read(trial / "audit.json").get("control_interval_ms") != 50
                or _read(trial / "audit.json").get("source_scene_sha256") !=
                _hash(scene / "scene.mjb")
                or _read(trial / "evidence.json")["trajectory.npz"] !=
                _hash(trial / "trajectory.npz")):
            raise ValueError(f"Changed or non-held 20 Hz screen trial: {trial}")
        if row.get("teacher_candidate"):
            trials.append(trial)
    return trials


def _numeric(campaign: Campaign, args: argparse.Namespace,
             name: str, trials: list[Path]) -> list[Path]:
    """Prepare replay images and request bounded numeric DeepSeek review."""
    from ego2skill.tools.acceptance import review

    for trial in trials:
        destination = trial / "review"
        verdict_path = destination / "verdict.json"
        if destination.is_dir() and not verdict_path.exists():
            destination.rmdir()
        if not verdict_path.exists():
            continue
        verdict = _read(verdict_path)
        result_path = trial / "result.json"
        result = _read(result_path)
        if result.get("visual_review") == verdict:
            continue
        if result.get("acceptance", {}).get("intent") != "unverified":
            raise ValueError(f"Conflicting partial numeric review: {trial}")
        evidence = _read(trial / "evidence.json")
        evidence_files = ("trajectory.npz", "scene.mjb", "layout.json", "program.json",
                          "recipe.json", "audit.json", "tips.json", "tip_points.npz",
                          "keyframes.jpg", "interaction_results.json", "replay.json")
        if (verdict.get("evidence_sha256") != _hash(trial / "evidence.json")
                or any(evidence.get(item) != _hash(trial / item) for item in evidence_files)):
            raise ValueError(f"Partial review evidence changed: {trial}")
        review(verdict, _read(trial / "program.json")["intent_criteria"], trial)
        decisions = [item["verdict"] for item in verdict["intent_checks"]]
        if not decisions or "unverified" in decisions:
            raise ValueError(f"Incomplete partial numeric decision: {trial}")
        passed = all(decision == "pass" for decision in decisions)
        if passed and any(part["cap_loaded_states"] == 0
                          for part in _read(trial / "tips.json").values()):
            raise ValueError(f"Partial numeric review lacks cap contact: {trial}")
        result["acceptance"]["intent"] = "pass" if passed else "fail"
        result.update(visual_review=verdict, task_success=passed)
        _save(result_path, result, campaign.scratch)

    def judge(work: Path) -> dict[str, Path]:
        listing = work / "candidates.txt"
        listing.write_text("".join(f"{path}\n" for path in trials))
        accepted = work / "review" / "accepted.txt"
        if name in args.reviewed:
            accepted.parent.mkdir()
            accepted.write_text(args.reviewed[name].read_text())
        elif trials:
            _run(_command(args.simulation_python, "s2_judge", "--list", listing,
                          "--workers", args.workers), REPO / "src")
            _run(_command(args.simulation_python, "s2_judge", "--list", listing,
                          "--review", work / "review"), REPO / "src")
        else:
            accepted.parent.mkdir()
            accepted.write_text("")
        return {"accepted": accepted, "candidates": listing}

    output = campaign.stage(f"judge-{name}", judge)
    if output["candidates"].read_text().splitlines() != list(map(str, trials)):
        raise ValueError(f"Screened candidates changed since numeric review: {name}")
    if name in args.reviewed and output["accepted"].read_text() != args.reviewed[name].read_text():
        raise ValueError(f"Externally reviewed candidate list changed: {name}")
    accepted = [Path(line).resolve(strict=True) for line in output["accepted"].read_text().splitlines()]
    if len(set(accepted)) != len(accepted) or not set(accepted) <= set(trials):
        raise ValueError(f"Numeric reviewer returned foreign or repeated trials: {name}")
    return accepted


def _choose(rows: list[dict], minimums: dict[str, int]) -> list[dict] | None:
    """Reserve whole held-out families while covering every named stratum."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["family"]].append(row)
    strata = tuple(minimums)
    choices = {(0, (0,) * len(strata)): [()]}
    for family in sorted(groups):
        size = len(groups[family])
        if size > 10:
            continue
        for (count, distribution), possibilities in tuple(choices.items()):
            if count + size > 10:
                continue
            updated = list(distribution)
            updated[strata.index(groups[family][0]["stratum"])] += size
            target = (count + size, tuple(updated))
            existing = choices.setdefault(target, [])
            existing.extend((*chosen, family) for chosen in possibilities)
    holds = [(family,) for family in sorted(groups) if len(groups[family]) >= 10]
    holds.extend(possibility for (count, _), possibilities in sorted(choices.items())
                 if count == 10 for possibility in possibilities)
    for held_families in holds:
        held_out = []
        for family in held_families:
            held_out.extend(groups[family][:10 - len(held_out)])
        if len(held_out) != 10:
            continue
        selected = list(held_out)
        remaining: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            if row["family"] not in held_families:
                remaining[row["stratum"]].append(row)
        for stratum, minimum in minimums.items():
            needed = max(0, minimum - sum(row["stratum"] == stratum for row in selected))
            if len(remaining[stratum]) < needed:
                break
            selected.extend(remaining[stratum][:needed])
            del remaining[stratum][:needed]
        else:
            while len(selected) < TARGET:
                added = False
                for stratum in minimums:
                    if remaining[stratum]:
                        selected.append(remaining[stratum].pop(0))
                        added = True
                        if len(selected) == TARGET:
                            break
                if not added:
                    break
            if len(selected) == TARGET:
                counts = Counter(row["stratum"] for row in selected)
                families = {row["family"] for row in selected}
                if (all(counts[name] >= minimum for name, minimum in minimums.items())
                        and all(len({row["family"] for row in selected
                                     if row["stratum"] == name}) >= 2
                                for name in minimums)
                        and all(len({row["family"].rsplit(":yaw-", 1)[0]
                                     for row in selected if row["stratum"] == name}) >= 2
                                for name in minimums)
                        and len(families) >= len(minimums) + 1):
                    return selected
    return None


def _select(campaign: Campaign, args: argparse.Namespace,
            selected: list[dict]) -> tuple[Path, list[Path]]:
    def publish(work: Path) -> dict[str, Path]:
        listing = work / "eligible.txt"
        listing.write_text("".join(f"{row['trial']}\n" for row in selected))
        output = work / "selection"
        _run(_command(args.simulation_python, "s2_select", "--accepted", listing,
                      "--physical-episodes", "--count", TARGET, "--shards", args.shards,
                      "--output", output), REPO / "src")
        scenarios = _read(output / "scenarios.json")
        if (scenarios.get("count") != TARGET or
                [row["trial"] for row in scenarios["episodes"]] !=
                [row["trial"] for row in selected]):
            raise ValueError("Physical selector changed the covered 100-episode set")
        families = {row["trajectory"]: row["family"] for row in selected}
        _save(output / "scene-families.json", families, campaign.scratch)
        _save(output / "coverage.json", dict(
            stratum_counts=dict(Counter(row["stratum"] for row in selected)),
            family_counts=dict(Counter(row["family"] for row in selected)),
            identities=selected), campaign.scratch)
        return {"scenarios": output / "scenarios.json",
                "families": output / "scene-families.json",
                "coverage": output / "coverage.json",
                **{f"shard-{index}": output / f"shard-{index:02d}.txt"
                   for index in range(args.shards)}}

    output = campaign.stage("selection", publish)
    coverage = _read(output["coverage"])["identities"]
    if coverage != selected:
        raise ValueError("Eligible set changed after selection")
    trials = [Path(row["trial"]) for row in coverage]
    return output["scenarios"].parent, trials


def _record(campaign: Campaign, args: argparse.Namespace,
            selection: Path) -> list[Path]:
    jobs = {}
    counts = {}
    for index in range(args.shards):
        listing = selection / f"shard-{index:02d}.txt"
        trials = [Path(line) for line in listing.read_text().splitlines()]
        if not trials:
            raise ValueError(f"Empty recording shard: {listing}")
        counts[index] = len(trials)

        def record(work: Path, listing: Path = listing,
                   count: int = len(trials)) -> dict[str, Path]:
            output = work / "recordings"
            _run(_command(args.record_python, "s2_record_batch", "--list", listing,
                          "--sensor-dir", args.sensor_dir, "--output", output),
                 REPO / "src", log=work / "worker.log")
            files = {f"case-{number:04d}": output / f"case-{number:04d}.hdf5"
                     for number in range(1, count + 1)}
            for path in files.values():
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"Missing recording in shard attempt: {path}")
                with path.open("rb") as stream:
                    if stream.read(8) != b"\x89HDF\r\n\x1a\n":
                        raise ValueError(f"Invalid HDF5 recording header: {path}")
            return files

        jobs[f"record-{index:02d}"] = record

    completed = campaign.parallel_stages(jobs, args.record_workers)
    recordings = []
    for index in range(args.shards):
        files = completed[f"record-{index:02d}"]
        if len(files) != counts[index]:
            raise ValueError(f"Incomplete recording shard {index}")
        recordings.extend(files[f"case-{number:04d}"]
                          for number in range(1, counts[index] + 1))
    if len(recordings) != TARGET or len(set(recordings)) != TARGET:
        raise ValueError("Expected exactly 100 distinct recordings")
    return recordings


def _audit(campaign: Campaign, args: argparse.Namespace, selection: Path,
           recordings: list[Path]) -> list[Path]:
    jobs = {}
    expected = {}
    cursor = 0
    for index in range(args.shards):
        trials = [Path(line) for line in
                  (selection / f"shard-{index:02d}.txt").read_text().splitlines()]
        shard = recordings[cursor:cursor + len(trials)]
        cursor += len(trials)
        if not trials or len(shard) != len(trials):
            raise ValueError(f"Incomplete tactile audit shard {index}")
        expected[index] = set(map(str, trials))

        def run_audit(work: Path, trials: tuple[Path, ...] = tuple(trials),
                      recording_dir: Path = shard[0].parent,
                      expected_trials: frozenset[str] = frozenset(expected[index])) -> dict[str, Path]:
            listing = work / "trials.txt"
            listing.write_text("".join(f"{trial}\n" for trial in trials))
            output = work / "tactile-audit.json"
            _run(_command(args.audit_python, "tactile_audit", "--trials-list", listing,
                          "--recordings", recording_dir, "--sensor-dir", args.sensor_dir,
                          "--output", output), REPO / "src", log=work / "worker.log")
            data = _read(output)
            if (data.get("schema") != "s2_tactile_contact_audit_v2"
                    or len(data.get("episodes", [])) != len(expected_trials)
                    or {row["trial"] for row in data["episodes"]} != expected_trials):
                raise ValueError(f"Incomplete tactile audit: {output}")
            return {"report": output}

        jobs[f"audit-{index:02d}"] = run_audit

    if cursor != len(recordings):
        raise ValueError("Audit shards do not cover all recordings")
    completed = campaign.parallel_stages(jobs, args.audit_workers)
    reports = []
    for index in range(args.shards):
        report = completed[f"audit-{index:02d}"]["report"]
        data = _read(report)
        if (data.get("schema") != "s2_tactile_contact_audit_v2"
                or len(data.get("episodes", [])) != len(expected[index])
                or {row["trial"] for row in data["episodes"]} != expected[index]):
            raise ValueError(f"Incomplete tactile audit: {report}")
        reports.append(report)
    return reports


def _dataset(campaign: Campaign, args: argparse.Namespace, selection: Path,
             recordings: list[Path]) -> Path:
    def build(work: Path) -> dict[str, Path]:
        output = work / "release"
        command = _command(args.dataset_python, "s2_dataset72", "--recordings",
                           *recordings, "--scene-families",
                           selection / "scene-families.json", "--output", output)
        if args.full_action_range:
            command.append("--full-action-range")
        _run(command, REPO / "src")
        return {"manifest": output / "manifest.json",
                "stats": output / "joint72_stats.json"}

    return campaign.stage("dataset72", build)["manifest"].parent


def _verify_main(arguments: list[str]) -> None:
    """Run the independent campaign gate before either trainer uses its inputs."""
    from .s2_campaign_gate import verify_campaign

    parser = argparse.ArgumentParser(description="Verify a completed S2 campaign")
    parser.add_argument("--root", required=True, type=Path)
    for name in ("release", "selection", "source", "recordings-list", "audit-reports"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--expected-source-sha256", default=SOURCE_SHA256)
    args = parser.parse_args(arguments)
    root = args.root.expanduser().resolve(strict=True)
    state = _read(root / "state.json")
    inputs = _read(root / "inputs.json")
    def artifact(stage: str, name: str) -> Path:
        return Path(state[stage]["artifacts"][name])

    release = args.release or artifact("dataset72", "manifest").parent
    selection = args.selection or artifact("selection", "scenarios").parent
    source = args.source or Path(inputs["source"])
    recordings_list = args.recordings_list or artifact("pretraining-gates", "recordings")
    audit_reports = args.audit_reports or artifact("pretraining-gates", "audits")
    result = verify_campaign(
        root, release, selection,
        [Path(line) for line in recordings_list.read_text().splitlines()],
        [Path(line) for line in audit_reports.read_text().splitlines()],
        source=source, expected_source_sha256=args.expected_source_sha256)
    print(f"Independent campaign gate passed: {result.manifest}", flush=True)


def _inputs(args: argparse.Namespace, strata: dict[str, Path | None],
            minimums: dict[str, int]) -> dict:
    """Pin all mutable campaign inputs before any model or simulation request."""
    source_files = _source_files(args.source)
    digest = _digest(source_files)
    if digest != args.expected_source_sha256:
        raise ValueError(f"Unexpected S2 asset digest {digest}; expected {args.expected_source_sha256}")
    teacher_files = ("scene.mjb", "trajectory.npz", "layout.json", "program.json",
                     "result.json", "evidence.json", "review/verdict.json")
    inputs = dict(schema="s2_pipeline100_inputs_v1", source=str(args.source),
                  source_files=source_files, source_sha256=digest, stand=str(args.stand),
                  stand_sha256=_hash(args.stand),
                  teacher=str(args.trial),
                  teacher_files={name: _hash(args.trial / name) for name in teacher_files},
                  sensor_dir=str(args.sensor_dir),
                  sensor_files={name: _hash(args.sensor_dir / name) for name in SENSOR_FILES},
                  scene=None if args.scene is None else dict(path=str(args.scene),
                         scene_sha256=_hash(args.scene / "scene.mjb"),
                         audit_sha256=_hash(args.scene / "audit.json"),
                         layout_sha256=_hash(args.scene / "layout.json")),
                  design_answer=None if args.design_answer is None else _hash(args.design_answer),
                  visual_verdicts=None if args.visual_verdicts is None else str(args.visual_verdicts),
                  llm_config=_hash(args.llm_config),
                  strata={name: None if path is None else dict(path=str(path), sha256=_hash(path))
                          for name, path in strata.items()},
                  minimums=minimums, placement=args.placement,
                  table_edge=args.table_edge, wave_size=args.wave_size,
                  shards=args.shards,
                  full_action_range=args.full_action_range,
                  preview_only=args.preview_only,
                  interpreters={name: str(getattr(args, name)) for name in
                                ("simulation_python", "record_python", "audit_python",
                                 "dataset_python", "gate_python")},
                  pipeline_sha256=_hash(Path(__file__)),
                  implementation={name: _hash(Path(__file__).with_name(f"{name}.py"))
                                  for name in ("s2", "s2_design", "s2_batch", "s2_judge",
                                               "s2_select", "s2_record_batch", "s2_dataset72",
                                               "tactile_audit", "s2_variants", "s2_fold",
                                               "s2_dynamics", "s2_record", "s2_review",
                                               "tacmap", "action_contract", "s2_campaign_gate",
                                               "s2_torque", "s2_preview")})
    return inputs


def _parse_args(arguments: list[str]) -> tuple[argparse.Namespace, dict[str, Path | None],
                                                 list[tuple[str, Path]], dict[str, int]]:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "stand", "trial", "sensor-dir", "root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--scene", type=Path, help="Previously compiled audited new-asset scene")
    parser.add_argument("--placement", nargs=3, type=float, required=True)
    parser.add_argument("--table-edge", type=float, required=True)
    parser.add_argument("--stratum", action="append", required=True, metavar="NAME=ENVELOPE|default",
                        help="Repeat for at least two physical/recipe strata")
    parser.add_argument("--minimum", action="append", required=True, metavar="NAME=COUNT",
                        help="Minimum selected cases from each stratum")
    parser.add_argument("--pool", action="append", default=[], type=_named,
                        metavar="NAME=SCREEN", help="Completed external v3 screen directory")
    parser.add_argument("--reviewed", action="append", default=[], type=_named,
                        metavar="POOL_OR_WAVE=ACCEPTED_TXT",
                        help="Externally completed numeric review when the model proxy is elsewhere")
    parser.add_argument("--design-answer", type=Path,
                        help="Frozen DeepSeek seed/radii JSON; otherwise one bounded design turn")
    parser.add_argument("--visual-verdicts", type=Path,
                        help="Evidence-hash keyed image reviews made outside this interpreter")
    parser.add_argument("--llm-config", type=Path, default=REPO / "config/llm.example.json",
                        help="Visual review config; existing design/judge CLIs use llm.example.json")
    parser.add_argument("--expected-source-sha256", default=SOURCE_SHA256)
    parser.add_argument("--simulation-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--record-python", type=Path, default=Path(sys.executable),
                        help="Python with NumPy, MuJoCo, OpenCV and h5py installed")
    parser.add_argument("--audit-python", type=Path, default=Path(sys.executable),
                        help="Python with h5py and MuJoCo installed")
    parser.add_argument("--dataset-python", type=Path, default=Path(sys.executable),
                        help="Python with h5py, torch and official TouchWAM installed")
    parser.add_argument("--gate-python", type=Path,
                        help="Python with MuJoCo, NumPy and h5py; defaults to --record-python")
    parser.add_argument("--wave-size", type=int, default=512)
    parser.add_argument("--max-waves", type=int, default=3)
    parser.add_argument("--max-visual-reviews", type=int, default=140,
                        help="Maximum image-review attempts across this campaign (100 plus reserves)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shards", type=int, default=10)
    parser.add_argument("--record-workers", type=int, default=4,
                        help="Maximum concurrent recording shards; each shard records serially")
    parser.add_argument("--audit-workers", type=int, default=4,
                        help="Maximum concurrent tactile audit shards")
    parser.add_argument("--full-action-range", action="store_true")
    parser.add_argument("--preview-only", action="store_true",
                        help="Freeze 100 physical selections and render ten examples; stop before recording or training")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(arguments)
    if (not 90 <= args.wave_size <= 4096 or args.max_waves < 0
            or args.max_visual_reviews < TARGET or args.workers < 1
            or args.record_workers < 1 or args.audit_workers < 1
            or not 1 <= args.shards <= TARGET):
        parser.error("Expected wave size 90..4096, nonnegative waves, visual budget >=100, positive worker counts and 1..100 shards")
    if not all(value == value and abs(value) < float("inf") for value in
               (*args.placement, args.table_edge)):
        parser.error("Placement and table edge must be finite")
    strata = {}
    for value in args.stratum:
        name, separator, location = value.partition("=")
        if (not separator or not name or name in strata
                or not name.replace("-", "").replace("_", "").isalnum()):
            parser.error("Strata require unique NAME=ENVELOPE|default")
        strata[name] = None if location == "default" else Path(location).expanduser().resolve(strict=True)
    minimums = {}
    for value in args.minimum:
        name, separator, count = value.partition("=")
        if not separator or name in minimums or not count.isdecimal():
            parser.error("Minimums require unique NAME=COUNT")
        minimums[name] = int(count)
    if (len(strata) < 2 or set(minimums) != set(strata)
            or any(value < 2 for value in minimums.values())
            or sum(minimums.values()) > TARGET
            or any(name not in strata for name, _ in args.pool)):
        parser.error("Require two or more strata, per-stratum minimum >=2, total <=100")
    if len({name for name, _ in args.reviewed}) != len(args.reviewed):
        parser.error("Repeated externally reviewed pool or wave name")
    args.reviewed = dict(args.reviewed)
    for name in ("source", "stand", "trial", "sensor_dir", "llm_config"):
        setattr(args, name, getattr(args, name).expanduser().resolve(strict=True))
    for name in ("scene", "design_answer", "visual_verdicts"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve(strict=True))
    if args.gate_python is None:
        args.gate_python = args.record_python
    for name in ("simulation_python", "record_python", "audit_python", "dataset_python",
                 "gate_python"):
        interpreter = getattr(args, name).expanduser().absolute()
        if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
            parser.error(f"Missing or non-executable {name}: {interpreter}")
        setattr(args, name, interpreter)
    args.root = args.root.expanduser().resolve()
    return args, strata, args.pool, minimums


def _environment(args: argparse.Namespace) -> None:
    """Fail early with an interpreter-specific dependency error."""
    requirements = ((args.simulation_python, "import mujoco, numpy, cv2"),
                    (args.record_python, "import numpy, mujoco, cv2, h5py"),
                    (args.audit_python, "import numpy, mujoco, h5py"),
                    (args.dataset_python, "import numpy, h5py, torch, touchwam"),
                    (args.gate_python, "import numpy, mujoco, h5py, cv2"))
    if args.preview_only:
        requirements = requirements[:1]
    for python, imports in requirements:
        try:
            _run([str(python), "-c", imports], REPO / "src")
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Interpreter {python} cannot satisfy: {imports}; configure the corresponding --*-python") from error


def main(arguments: list[str] | None = None) -> None:
    """Resume or create a source-pinned release and stop before training begins."""
    arguments = sys.argv[1:] if arguments is None else arguments
    if arguments and arguments[0] in ("gate", "verify"):
        _verify_main(arguments[1:])
        return
    args, strata, pools, minimums = _parse_args(arguments)
    if not args.preview_only:
        raise ValueError("S2 White release requires preview approval; run --preview-only first")
    fingerprint = _inputs(args, strata, minimums)
    _environment(args)
    campaign = Campaign(args.root, fingerprint, args.resume)
    def check_inputs() -> None:
        if _inputs(args, strata, minimums) != campaign.fingerprint:
            raise ValueError("Campaign source, teacher, sensors or implementation changed during execution")

    scene = _scene(campaign, args)
    collected: list[tuple[str, Path]] = []
    reviewed: dict[str, Path] = {}
    rejected: set[str] = set()

    def process(stratum: str, name: str, batch: Path, variants: Path) -> None:
        from .s2_variants import envelope

        expected = envelope(_read(strata[stratum]) if strata[stratum] is not None else None)
        if _read(variants).get("envelope") != expected:
            raise ValueError(f"Imported pool {name} has an incorrect {stratum} variation envelope")
        candidates = _candidates(batch, variants, scene)
        accepted = _numeric(campaign, args, name, candidates)
        for trial in accepted:
            collected.append((stratum, trial))

    def choose_reviewed() -> list[dict] | None:
        rows = _eligible(collected)
        if args.preview_only:
            return _choose(rows, minimums)
        while True:
            chosen = _choose([row for row in rows if row["trajectory"] not in rejected], minimums)
            if chosen is None:
                return None
            for row in chosen:
                identity = row["trajectory"]
                if identity in reviewed:
                    continue
                stage_name = f"visual-{identity}"
                attempts = sum(len(entry.get("attempts", [])) for name, entry in
                               campaign.state.items() if name.startswith("visual-"))
                if (campaign.state.get(stage_name, {}).get("status") != "complete"
                        and attempts >= args.max_visual_reviews):
                    raise ValueError(f"Visual review budget exhausted at {attempts}; fewer than 100 independently reviewed episodes")
                visual = _visual(campaign, args, identity, Path(row["trial"]))
                if visual is None:
                    rejected.add(identity)
                    break
                reviewed[identity] = visual
            else:
                return [dict(row, visual_review=str(reviewed[row["trajectory"]]),
                             visual_sha256=_hash(reviewed[row["trajectory"]]))
                        for row in chosen]

    for index, (stratum, pool) in enumerate(pools):
        check_inputs()
        batch = pool / "batch.json"
        variants = pool.parent / "variants.json"
        assignment = dict(stratum=stratum, batch=str(batch), variants=str(variants))
        def pin_pool(work: Path) -> dict[str, Path]:
            metadata = work / "assignment.json"
            _save(metadata, assignment, campaign.scratch)
            return {"batch": batch, "variants": variants, "assignment": metadata}

        pinned = campaign.stage(f"pool-{index:03d}", pin_pool)
        if (pinned["batch"] != batch or pinned["variants"] != variants
                or _read(pinned["assignment"]) != assignment):
            raise ValueError(f"Imported pool {index} changed its path or order")
        process(stratum, f"{stratum}-pool-{index:03d}", batch, variants)
    selected = choose_reviewed()
    for wave in range(args.max_waves):
        if selected is not None:
            break
        for stratum, envelope in strata.items():
            check_inputs()
            recipes, variants = _design(campaign, args, scene, stratum, envelope, wave)
            batch = _screen(campaign, args, scene, stratum, wave, recipes, variants)
            process(stratum, f"{stratum}-wave-{wave:03d}", batch, variants)
        selected = choose_reviewed()
    if selected is None:
        counts = Counter(row["stratum"] for row in _eligible(collected))
        raise ValueError(f"Fewer than 100 distinct reviewed episodes with family-safe 90/10 and stratum coverage: {dict(counts)}")
    check_inputs()
    selection, _ = _select(campaign, args, selected)
    if args.preview_only:
        from .s2_preview import build_preview

        seed = int(_digest(campaign.fingerprint)[:8], 16)
        output = campaign.stage("preview-10", lambda work: build_preview(work, selected, seed))
        print(f"Frozen 100 physical episodes; preview ten before release: {output['manifest']}",
              flush=True)
        return
    recordings = _record(campaign, args, selection)
    reports = _audit(campaign, args, selection, recordings)
    release = _dataset(campaign, args, selection, recordings)

    def gate(work: Path) -> dict[str, Path]:
        listing = work / "recordings.txt"
        listing.write_text("".join(f"{path}\n" for path in recordings))
        audit_list = work / "audits.txt"
        audit_list.write_text("".join(f"{path}\n" for path in reports))
        manifest = _read(release / "manifest.json")
        episodes = manifest.get("episodes", {})
        if len(episodes) != TARGET or len(recordings) != TARGET:
            raise ValueError("Cannot publish incomplete trainer input lists")
        by_trial: dict[str, Path] = {}
        cursor = 0
        for index in range(args.shards):
            trials = (selection / f"shard-{index:02d}.txt").read_text().splitlines()
            for trial, path in zip(trials, recordings[cursor:cursor + len(trials)], strict=True):
                if trial in by_trial:
                    raise ValueError(f"Repeated selected trial: {trial}")
                by_trial[trial] = path
            cursor += len(trials)
        if cursor != TARGET:
            raise ValueError("Shard lists do not cover 100 recordings")
        coverage = _read(selection / "coverage.json")["identities"]
        if len(coverage) != TARGET or set(by_trial) != {row["trial"] for row in coverage}:
            raise ValueError("Shard lists differ from selection coverage")
        split_paths: dict[str, list[Path]] = {"train": [], "val": []}
        for row in coverage:
            path = by_trial[row["trial"]]
            episode = episodes.get(str(path))
            if episode is None or episode.get("split") not in split_paths:
                raise ValueError(f"Recording absent from split manifest: {path}")
            split_paths[episode["split"]].append(path)
        if len(split_paths["train"]) != 90 or len(split_paths["val"]) != 10:
            raise ValueError("Expected exactly 90/10 recorded episodes")
        for split, paths in split_paths.items():
            (release / f"pi05-{split}.txt").write_text("".join(f"{path}\n" for path in paths))
        _save(release / "pretraining-gates.json", dict(
            schema="s2_pipeline100_pretraining_gate_v1", accepted=TARGET,
            touchwam=dict(manifest=str(release / "manifest.json"),
                          stats=str(release / "joint72_stats.json"),
                          action_contract="joint72_v2", train=90, val=10),
            pi05=dict(train_list=str(release / "pi05-train.txt"),
                      validation_list=str(release / "pi05-val.txt"),
                      action_contract="joint72_v2", train=90, val=10),
            tactile_audits=list(map(str, reports)),
            runtime_gates="pending: FK/gradient, safety, closed-loop pilot, GPU memory and checkpoint resume"),
            campaign.scratch)
        return {"gates": release / "pretraining-gates.json",
                "pi05-train": release / "pi05-train.txt",
                "pi05-val": release / "pi05-val.txt",
                "recordings": listing, "audits": audit_list}

    result = campaign.stage("pretraining-gates", gate)
    check_inputs()
    verification = [str(args.gate_python), "-m", "ego2skill.touchwam.s2_pipeline100",
                    "gate", "--root", str(campaign.root),
                    "--expected-source-sha256", args.expected_source_sha256]
    _run(verification, REPO / "src")
    def verified(work: Path) -> dict[str, Path]:
        marker = work / "verified.json"
        _save(marker, dict(schema="s2_pipeline100_verified_v1",
                           gate_sha256=_hash(result["gates"]),
                           manifest_sha256=_hash(release / "manifest.json"),
                           source_sha256=args.expected_source_sha256), campaign.scratch)
        return {"proof": marker}

    campaign.stage("gate-verified", verified)
    print(f"Verified 100 reviewed v2 episodes: {result['gates']}", flush=True)


def _visual(campaign: Campaign, args: argparse.Namespace, name: str,
            trial: Path) -> Path | None:
    """Bind an independent image decision to the numeric verdict and evidence."""
    from ego2skill.tools.io import read

    evidence_hash = _hash(trial / "evidence.json")
    image_hash = _hash(trial / "keyframes.jpg")
    numeric_hash = _hash(trial / "review" / "verdict.json")
    identity = dict(trial=str(trial), evidence_sha256=evidence_hash,
                    image_sha256=image_hash, numeric_sha256=numeric_hash)

    def review(work: Path) -> dict[str, Path]:
        if args.visual_verdicts is not None:
            supplied = _read(args.visual_verdicts).get(evidence_hash)
            if not isinstance(supplied, dict):
                raise ValueError(f"No externally reviewed image verdict: {trial}")
            answer = supplied
        else:
            from ego2skill.tools import budget
            from ego2skill.tools.agent import session

            settings = read(args.llm_config)
            settings["orchestration"].update(max_tokens=2048, requests_per_turn=1,
                                              timeout_seconds=1800)
            settings["deepseek"]["single_response"] = True
            context = dict(run=str(work), budget_files=[budget.start(work, calls=1,
                                                                       seconds=1800)])
            agent = session(work, "orchestration", settings, context)
            prompt = ("Independently inspect the attached six-time, three-view S2 fold sheet. "
                      "Compare actual support, squeeze then two cap folds, unintended contacts "
                      "and final stand shape. The numeric verdict is separate and does not prove "
                      "visual intent. Do not infer latch or prop disengagement. Reject ambiguity. "
                      f"Numeric summary: {json.dumps(read(trial / 'result.json')['goal_checks'])}. "
                      f"Return JSON with verdict pass|fail|unverified and a specific reason. "
                      f"Trial: {trial}.")
            answer = agent.ask(prompt, images=[trial / "keyframes.jpg"])
        if (not isinstance(answer, dict) or answer.get("verdict") not in
                ("pass", "fail", "unverified") or not isinstance(answer.get("reason"), str)
                or not answer["reason"].strip()):
            raise ValueError(f"Invalid visual verdict: {trial}")
        for key in ("evidence_sha256", "image_sha256", "numeric_sha256"):
            if key in answer and answer[key] != identity[key]:
                raise ValueError(f"Visual verdict has changed evidence: {trial}")
        report = work / "visual.json"
        _save(report, dict(**identity, verdict=answer["verdict"],
                           reason=answer["reason"]), campaign.scratch)
        return {"visual": report}

    output = campaign.stage(f"visual-{name}", review)
    report = _read(output["visual"])
    if any(report[key] != value for key, value in identity.items()):
        raise ValueError(f"Visual review evidence changed: {trial}")
    if args.visual_verdicts is not None:
        supplied = _read(args.visual_verdicts).get(evidence_hash)
        if (not isinstance(supplied, dict)
                or supplied.get("verdict") != report["verdict"]
                or supplied.get("reason") != report["reason"]):
            raise ValueError(f"Previously imported visual decision changed: {trial}")
    return output["visual"] if report["verdict"] == "pass" else None


def _family(trial: Path, stratum: str) -> str:
    """Group similar physical and recipe conditions, ignoring appearance."""
    variant = _read(trial / "audit.json")["variant"]
    recipe = _read(trial / "recipe.json")
    friction = variant["friction_scale"] - 1
    damping = variant["hinge_damping_scale"] - 1
    yaw = recipe["yaw_deg"] - _read(Path(__file__).with_name("s2_fold.json"))["yaw_deg"]
    if not all(abs(value) <= variant["envelope"][name] + 1e-6
               for value, name in ((friction, "friction_relative"),
                                   (damping, "hinge_damping_relative"))):
        raise ValueError(f"Physical variant outside approved bounds: {trial}")
    return f"{stratum}:friction-{int(friction >= 0)}:damping-{int(damping >= 0)}:yaw-{int(yaw >= 0)}"


def _eligible(trials: list[tuple[str, Path]]) -> list[dict]:
    """Quantitatively screen all numeric passes before sampling visual reviews."""
    import mujoco
    import numpy as np

    from .s2_select import _candidate, _physical_scene, _temporal

    accepted = []
    seen = [set() for _ in range(4)]
    for stratum, trial in trials:
        if not _candidate(trial, True, bounded=True):
            continue
        model = mujoco.MjModel.from_binary_path(str(trial / "scene.mjb"))
        scene_hash = _hash(trial / "scene.mjb")
        scenario_hash = _physical_scene(trial, model, scene_hash)
        with np.load(trial / "trajectory.npz", allow_pickle=False) as trajectory:
            control_hash = sha256(trajectory["ctrl"].tobytes()).hexdigest()
            try:
                _temporal(trial, model, trajectory["qpos"])
            except ValueError as error:
                if "Frame not continuously narrow" in str(error) or "incorrect squeeze/fold order" in str(error) or "no folding motion" in str(error):
                    continue
                raise
        hashes = (control_hash, scene_hash, scenario_hash, _hash(trial / "trajectory.npz"))
        if any(value in group for value, group in zip(hashes, seen, strict=True)):
            continue
        for value, group in zip(hashes, seen, strict=True):
            group.add(value)
        accepted.append(dict(stratum=stratum, trial=str(trial), family=_family(trial, stratum),
                             control=control_hash, scene=scene_hash,
                             scenario=scenario_hash, trajectory=hashes[-1]))
    return accepted


if __name__ == "__main__":
    main()
