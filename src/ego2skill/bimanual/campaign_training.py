"""Validate a published campaign with DeepSeek before host-owned cloud training."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess

from ego2skill.bimanual import dataset
from ego2skill.tools import budget
from ego2skill.tools.agent import checked, session
from ego2skill.tools.io import read, write


STEPS = 10000
SCRIPT = Path("src/ego2skill/bimanual/cloud50.sh")
REPO = Path(__file__).resolve().parents[3]


def _inputs(root: Path, run: Path, workdir: Path) -> dict:
    root = root.resolve(strict=True)
    manifest = root / "manifest.json"
    selection = root / "selection.json"
    if not manifest.is_file() or not selection.is_file():
        raise FileNotFoundError(f"Expected a published campaign: {root}")
    trials = read(manifest)
    published = read(selection)
    records = published.get("records") if isinstance(published, dict) else None
    if (not isinstance(trials, dict) or set(trials) != {"trials"}
            or not isinstance(trials["trials"], list)
            or len(trials["trials"]) != 50 or not isinstance(records, list)
            or len(records) != 50 or any(not isinstance(record, dict) for record in records)):
        raise ValueError("Expected a selection and manifest of exactly 50 trials")
    paths = trials["trials"]
    if (any(not isinstance(path, str) or not Path(path).is_absolute()
            or not Path(path).is_dir() for path in paths)
            or len({str(Path(path).resolve()) for path in paths}) != 50
            or [record.get("trial") for record in records] != paths):
        raise ValueError("Manifest trials must be distinct absolute directories matching selection")
    for path, record in zip(paths, records, strict=True):
        trial = Path(path)
        report = read(trial / "result.json")
        if (report.get("teacher_candidate") is not True
                or report.get("task_success") is not True
                or report.get("physics_valid") is not True
                or report.get("unsupported_samples") != 0
                or report.get("replay", {}).get("passed") is not True
                or any(report.get("acceptance", {}).get(key) != "pass"
                       for key in ("execution", "process", "result", "intent"))):
            raise ValueError(f"Training trial is not approved: {trial}")
        images = trial / "train_view/images.npz"
        if record.get("hashes") != dataset.input_hashes(trial, images):
            raise ValueError(f"Published training inputs changed: {trial}")
    if not run.is_absolute() or not workdir.is_absolute():
        raise ValueError("Run and workdir must be absolute paths")
    run_parent = run.parent.resolve(strict=True)
    run = run_parent / run.name
    workdir = workdir.resolve()
    if (run.exists() or run.is_symlink()
            or any(Path(str(run) + suffix).exists() or Path(str(run) + suffix).is_symlink()
                   for suffix in (".lock", ".cloud50.log", ".cloud50.status"))):
        raise FileExistsError(f"Training output or its sidecars already exist: {run}")
    if not run_parent.is_dir() or not os.access(run_parent, os.W_OK):
        raise ValueError(f"Run parent must be writable: {run_parent}")
    if (workdir == root or workdir.is_relative_to(root) or root.is_relative_to(workdir)
            or workdir == run or workdir.is_relative_to(run) or run.is_relative_to(workdir)):
        raise ValueError("Harness workdir must be separate from campaign and training output")
    return dict(manifest=str(manifest), manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                selection_sha256=sha256(selection.read_bytes()).hexdigest(),
                run=str(run), workdir=str(workdir), steps=STEPS)


def _intent(answer: dict, expected: dict) -> dict:
    requested = {key: expected[key] for key in (
        "manifest_sha256", "selection_sha256", "run", "steps")}
    requested["action"] = "launch_cloud50"
    if not isinstance(answer, dict) or answer != requested:
        raise ValueError("Training intent must exactly match the host-verified request")
    return answer


def validate(root: Path, run: Path, workdir: Path, config: Path) -> dict:
    """Request one no-tool Harness intent in a fresh isolated work directory.

    Args:
        root: Published campaign containing selection.json and manifest.json.
        run: New absolute training output path.
        workdir: New absolute directory for the isolated Harness session.
        config: Existing DeepSeek configuration file.

    Returns:
        Exact, host-checked training intent, also saved in workdir/intent.json.

    Raises:
        ValueError: Campaign, output, workspace, or model intent is invalid.
        FileExistsError: The workspace or output has already been used.
    """
    expected = _inputs(root, run, workdir)
    workspace = Path(expected["workdir"])
    workspace.mkdir(mode=0o700, exist_ok=False)
    snapshot = workspace / "manifest.json"
    contents = Path(expected["manifest"]).read_bytes()
    if sha256(contents).hexdigest() != expected["manifest_sha256"]:
        raise ValueError("Manifest changed while preparing the training request")
    snapshot.write_bytes(contents)
    snapshot.chmod(0o400)
    settings = read(config)
    settings["orchestration"] = dict(settings.get("orchestration", {}),
                                     requests_per_turn=1, max_tokens=65536)
    settings["deepseek"]["single_response"] = True
    context = dict(run=str(workspace), budget_files=[budget.start(
        workspace, calls=1, trials=1, seconds=1200)])
    agent = session(workspace, "orchestration", settings, context)
    request = {"action": "launch_cloud50", "manifest_sha256": expected["manifest_sha256"],
               "selection_sha256": expected["selection_sha256"],
               "run": expected["run"], "steps": STEPS}
    prompt = (
        "Return one JSON object authorizing the fixed host-owned training request below. "
        "Do not use tools or run commands. The host has checked that the published selection "
        "matches 50 distinct approved trial directories and each published evidence hash. "
        "The model's answer cannot change paths, steps, command, or authorization. "
        "If the request is inconsistent, do not return the requested object. "
        f"Return exactly {json.dumps(request)}."
    )
    answer = checked(agent, prompt, lambda value: _intent(value, expected),
                     workspace / "rejected.json", attempts=1)
    write(workspace / "intent.json", answer)
    return answer


def launch(root: Path, run: Path, workdir: Path) -> int:
    """Launch the fixed script once after an explicit host-side CLI request.

    Args:
        root: Previously validated published campaign.
        run: Previously validated new output path.
        workdir: Isolated workspace holding the validated model intent.

    Returns:
        PID of the detached training script; completion is recorded by cloud50.sh.

    Raises:
        ValueError: Host, identity, inputs, or saved intent changed.
        FileExistsError: The launch has already been claimed.
    """
    expected = _inputs(root, run, workdir)
    workspace = Path(expected["workdir"])
    if not workspace.is_dir() or workspace.is_symlink():
        raise ValueError(f"Expected the original Harness workspace: {workspace}")
    _intent(read(workspace / "intent.json"), expected)
    snapshot = workspace / "manifest.json"
    if (snapshot.is_symlink() or not snapshot.is_file()
            or sha256(snapshot.read_bytes()).hexdigest() != expected["manifest_sha256"]):
        raise ValueError("Validated manifest snapshot changed")
    worker = os.environ.get("D2S_WORKER")
    uid = os.environ.get("D2S_TRAIN_UID")
    if not worker or not uid or not uid.isascii() or not uid.isdecimal():
        raise ValueError("Set D2S_WORKER and D2S_TRAIN_UID before launch")
    hostname = socket.gethostname()
    if ((hostname != worker and not hostname.startswith(worker + "."))
            or os.getuid() != int(uid) or int(uid) == 0):
        raise ValueError("Launch host or UID does not match configured training identity")
    if not (REPO / SCRIPT).is_file():
        raise FileNotFoundError(REPO / SCRIPT)
    claim = workspace / "launch.json"
    descriptor = os.open(claim, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump({"state": "dispatching", "intent": expected}, stream)
    try:
        process = subprocess.Popen(
            ["bash", str(SCRIPT), str(snapshot), expected["run"], str(STEPS)],
            cwd=REPO, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True,
        )
    except OSError as exc:
        write(claim, {"state": "dispatch_failed", "error": str(exc)})
        raise
    write(claim, {"state": "dispatched", "pid": process.pid,
                  "status": expected["run"] + ".cloud50.status",
                  "log": expected["run"] + ".cloud50.log"})
    return process.pid


def main() -> None:
    """Validate by default; dispatch only when --launch explicitly authorizes it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/llm.example.json"))
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    if args.launch:
        pid = launch(args.root, args.run, args.workdir)
        print(f"Dispatched cloud50 pid={pid}; status={args.run}.cloud50.status")
    else:
        intent = validate(args.root, args.run, args.workdir, args.config)
        print(f"Validated {intent['manifest_sha256']}; rerun with --launch to dispatch")


if __name__ == "__main__":
    main()
