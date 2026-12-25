"""Launch the Harness SDK with isolated credentials, network and filesystem."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import stat
import sys

SOURCE = Path(__file__).resolve().parents[2]


def check_workspace(work: Path) -> None:
    """Reject links and special files before the host consumes agent output.

    Args:
        work: Stage directory including any proposed assets or trial outputs.

    Raises:
        ValueError: An entry is not a real directory or regular file.
    """
    if work.is_symlink() or not work.is_dir():
        raise ValueError(f"Invalid stage directory: {work}")
    pending = [work]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                mode = entry.stat(follow_symlinks=False).st_mode
                if stat.S_ISDIR(mode):
                    pending.append(entry.path)
                elif not stat.S_ISREG(mode):
                    raise ValueError(f"Unsafe stage output: {entry.path}")


def _runtime(path: Path) -> set[Path]:
    if path.name.startswith("python") and path.parent.name == "bin":
        return {path.parent.parent, path.resolve(strict=True).parent.parent}
    if path.name == "blender":
        return {path.resolve(strict=True).parent}
    return {path.resolve(strict=True)}


def command(work: Path, home: Path, relay: Path, settings: dict) -> tuple[list[str], dict[str, str]]:
    """Build an isolated Linux command; unavailable sandboxing is fatal.

    Args:
        work: Writable stage directory within the run.
        home: Dedicated writable SDK history for this stage.
        relay: Single-model Unix socket bound by the host.
        settings: Stage-specific read-only mounts and host trial counters.

    Returns:
        Argument vector and allowlisted environment for the subprocess.
    """
    binary = shutil.which("bwrap")
    if binary is None:
        raise RuntimeError("Install bubblewrap to run the DeepSeek agent on Linux")
    python = Path(os.environ.get("DEMO2SKILL_DSH_PYTHON", sys.executable)).absolute()
    tools = [Path(sys.executable), python]
    tools.extend(Path(item) for item in settings.get("runtime_paths", ()))
    readonly = {SOURCE, Path("/usr"), Path("/etc/ld.so.cache"), Path("/etc/fonts"),
                Path("/etc/alternatives"), Path("/etc/passwd"), Path("/etc/group")}
    for tool in tools:
        readonly.update(_runtime(tool))
    for item in os.environ.get("DEMO2SKILL_READONLY", "").split(os.pathsep):
        if item:
            readonly.add(Path(item).resolve(strict=True))
    args = [binary, "--unshare-all", "--new-session", "--die-with-parent",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--dir", "/home/agent"]
    mounted = []
    for path in sorted(readonly, key=lambda entry: len(entry.parts)):
        if path == Path("/") or not path.is_absolute():
            raise ValueError(f"Invalid resource mount: {path}")
        if any(path.is_relative_to(parent) for parent in mounted):
            continue
        args.extend(["--ro-bind", str(path), str(path)])
        mounted.append(path)
    for name in ("bin", "lib", "lib64"):
        args.extend(["--symlink", "usr/" + name, "/" + name])
    args.extend(["--bind", str(work), str(work)])
    for name in ("source", "context.json", "AGENTS.md"):
        target = work / name
        if target.exists():
            args.extend(["--ro-bind", str(target), str(target)])
    args.extend(["--bind", str(home), "/dsh",
                 "--ro-bind", str(relay), "/run/dsh.sock", "--chdir", str(work),
                 "--", str(python), "-B", "-m", "ego2skill.common.harness_worker"])
    env = {"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", "LANG": "C.UTF-8",
           "HOME": "/home/agent", "TMPDIR": "/tmp", "PYTHONPATH": str(SOURCE),
           "PYTHONDONTWRITEBYTECODE": "1", "DSH_HOME": "/dsh"}
    for key in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "LP_NUM_THREADS", "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
        if key in os.environ:
            env[key] = os.environ[key]
    if os.environ.get("DEMO2SKILL_MESA_LIB"):
        env["LD_LIBRARY_PATH"] = os.environ["DEMO2SKILL_MESA_LIB"]
    if settings.get("budget_files"):
        env["D2S_TRIAL_SOCKET"] = "/run/dsh.sock"
    return args, env
