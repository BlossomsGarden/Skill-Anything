"""Continue one interrupted DeepSeek authoring session within its original budget.

This entry is only for a local relay transport failure. It keeps the same
workspace and SDK session; it never starts another task analysis or resets the
request allowance. A successful model response still requires the independent
package and MuJoCo gates before the run can be marked complete.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from run import package_errors, require_vggt_evidence

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from ego2skill.common.deepseek import DeepSeekSession
from ego2skill.llm import configuration
from ego2skill.tools.io import file_hash


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _successful_requests(directory: Path) -> int:
    """Count only forwarded upstream calls, never rejected relay attempts."""
    count = 0
    if directory.is_file():
        for line in directory.read_text().splitlines():
            count += sum(call.get("status") == 200 for call in json.loads(line)["calls"])
    return count


def main() -> int:
    """Resume one transport-interrupted run and reapply the independent gates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    root = args.run.resolve(strict=True)
    work = root / "workspace"
    runtime = root / "runtime"
    protocol = _read(root / "protocol.json")
    original_status = _read(root / "status.json")
    if original_status.get("status") != "failed" or protocol.get("grounding") != "vggt":
        raise ValueError("Only a failed, VGGT-grounded run can be continued")
    if not (runtime / "session/state.json").is_file() or not (work / "TASK.txt").is_file():
        raise ValueError("Missing authoring session or task contract")
    if (root / "gateway_interruption.json").exists():
        raise ValueError("This run has already used its one transport continuation")
    source_hash = file_hash(work / "source/video.mp4")
    if source_hash != protocol["video_sha256"]:
        raise ValueError("Source video changed")
    require_vggt_evidence(work / "evidence/vggt", work / "source/video.mp4", protocol["frames"])
    config = configuration(args.config)
    overrides = config["reconstruction"]
    if overrides.get("required_grounding") != "vggt" or overrides.get("total_request_limit") != 96:
        raise ValueError("Expected the immutable 96-request VGGT task contract")
    used = sum(_successful_requests(runtime / directory / "requests.jsonl")
               for directory in ("task_analysis_session", "session"))
    remaining = 96 - used
    if not 1 <= remaining <= 95:
        raise ValueError(f"No authorized requests remain: used={used}")
    _write(root / "gateway_interruption.json", dict(previous_status=original_status,
           requests_used=used, requests_remaining=remaining,
           reason="local Magpie bridge byte limit, not model or physics failure"))
    _write(root / "status.json", dict(phase="authoring_transport_continuation",
           status="running", requests_used=used, requests_remaining=remaining))
    deepseek = dict(config["deepseek"])
    for key in ("model", "reasoning_effort", "timeout_seconds", "max_tokens"):
        if key in overrides:
            deepseek[key] = overrides[key]
    deepseek["requests_per_turn"] = remaining
    deepseek["runtime_paths"] = [str(Path(path).resolve()) for path in (
        sys.executable, os.environ["DEMO2SKILL_BLENDER_BIN"],
        os.environ["DEMO2SKILL_MUJOCO4_PYTHON"])]
    agent = DeepSeekSession(deepseek, work, runtime / "session")
    try:
        prompt = (
            f"Continue the SAME interrupted authoring session, not a new analysis or modeling round. "
            f"Only {remaining} upstream requests remain of the original 96. The local relay rejected "
            "an oversized request body; source, VGGT evidence and workspace are unchanged. "
            "Read TASK.txt and the existing behavior_plan.md and scripts. Stop mechanism experiments "
            "and camera inspection; prioritize writing and validating missing scene.blend, scene.glb, "
            "camera.json, camera_track.json, grounding.json, general_scene.json, simulation/scene.xml, "
            "simulation/checks.json, executable simulation test, three previews and report.txt. "
            "Use the staged VGGT predictions as initializer, with honest gauge/uncertainty. "
            "If a mechanism gate cannot pass, preserve concrete failure evidence and report incomplete. "
            "Do not claim robot episodes or policy readiness."
        )
        answer = agent.complete((work / "TOOLS.txt").read_text() + "\n\n" + prompt,
                                timeout=overrides["timeout_seconds"])
        (root / "gateway_continuation_answer.txt").write_text(answer)
        errors = package_errors(work, handoff=True, frame_count=protocol["frames"],
                                mechanics_required=True)
        _write(root / "gateway_continuation_package.json", dict(errors=errors))
        if errors:
            raise RuntimeError(f"Incomplete final package: {errors}")
        gate_dir = root / "physics_gate"
        environment = {key: os.environ[key] for key in (
            "PATH", "HOME", "LD_LIBRARY_PATH", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"
        ) if key in os.environ}
        environment.update(PYTHONPATH=str(REPO / "src"), MUJOCO_GL="osmesa",
                           PYOPENGL_PLATFORM="osmesa")
        with (root / "physics_gate.log").open("w") as log:
            result = subprocess.run([os.environ["DEMO2SKILL_MUJOCO4_PYTHON"], "-m",
                                     "ego2skill.sim.bottle_probe", "--scene",
                                     str(work / "simulation/scene.xml"), "--output", str(gate_dir)],
                                    env=environment, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=900)
        if result.returncode:
            raise RuntimeError("Independent bottle-cap physics gate failed; see physics_gate.log")
        final_requests = sum(_successful_requests(runtime / directory / "requests.jsonl")
                             for directory in ("task_analysis_session", "session"))
        _write(root / "status.json", dict(phase="complete", status="complete",
               session=agent.session_id, requests_used=final_requests,
               scene=str(work / "scene.blend")))
        return 0
    except Exception as error:
        _write(root / "status.json", dict(phase="failed", status="failed", error=repr(error),
               requests_used=sum(_successful_requests(runtime / directory / "requests.jsonl")
                                 for directory in ("task_analysis_session", "session"))))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
