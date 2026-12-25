"""Reconstruct RGB video with optional VGGT evidence and a DeepSeek authoring session."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE.parent / "src"))
from ego2skill.llm import configuration
from ego2skill.common.harness_sandbox import check_workspace


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def executable_path(command):
    """Resolve an authoring tool to the executable actually used by this run."""
    found = shutil.which(command)
    if found is None:
        raise FileNotFoundError(f'Runtime executable unavailable: {command}')
    return str(Path(found).absolute())


def package_errors(work, handoff=False):
    required = ['scene.blend', 'scene.glb', 'camera.json', 'grounding.json',
                'report.txt', 'preview/first.png', 'preview/comparison.jpg', 'preview/off_axis.png']
    errors = ['Missing ' + p for p in required if not (work / p).is_file()]
    if errors:
        return errors
    try:
        import numpy as np
        import trimesh
        camera = json.loads((work / 'camera.json').read_text())
        pose = np.asarray(camera['world_from_camera_opencv'])
        k = np.asarray(camera.get('intrinsics', camera.get('K')))
        assert pose.shape == (4, 4) and np.isfinite(pose).all()
        assert np.allclose(pose[3], [0, 0, 0, 1])
        assert np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
        assert np.linalg.det(pose[:3, :3]) > .99
        assert k.shape == (3, 3) and np.isfinite(k).all() and k[0, 0] > 0 and k[1, 1] > 0
        assert camera['width'] > 0 and camera['height'] > 0
        assert camera['scale_source'] == 'estimated_from_rgb'
        mesh = trimesh.load(work / 'scene.glb', force='scene').to_geometry()
        assert len(mesh.faces) > 0 and np.isfinite(mesh.vertices).all()
    except Exception as exc:
        errors.append('Geometry/camera package check: ' + repr(exc))
    if handoff:
        try:
            from ego2skill.reconstruction.handoff import load
            load(work)
        except Exception as exc:
            errors.append('Robot handoff contract: ' + repr(exc))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory OUTSIDE source checkout')
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--grounding', choices=['vggt', 'none'], default='vggt')
    parser.add_argument('--frames', type=int, default=48)
    parser.add_argument('--config', type=Path, help='LLM configuration; defaults to EGO2SKILL_CONFIG or config/llm.example.json')
    parser.add_argument('--mujoco-python', default=os.environ.get('DEMO2SKILL_MUJOCO4_PYTHON', os.environ.get('EGO2SKILL_MUJOCO4_PYTHON', sys.executable)))
    parser.add_argument('--blender', default=os.environ.get('DEMO2SKILL_BLENDER_BIN', shutil.which('blender') or 'blender'))
    parser.add_argument('--vggt-python', default=os.environ.get('DEMO2SKILL_VGGT_PYTHON', sys.executable))
    parser.add_argument('--vggt-root', type=Path, default=Path(os.environ.get('DEMO2SKILL_VGGT_ROOT', str(REPO_ROOT / 'third_party/vggt'))))
    parser.add_argument('--checkpoint', type=Path, default=Path(os.environ.get('DEMO2SKILL_VGGT_CHECKPOINT', str(REPO_ROOT / 'third_party/vggt/model.pt'))))
    parser.add_argument('--prompt', type=Path, default=HERE / 'prompt.txt', help='DeepSeek authoring template')
    parser.add_argument('--skill-library', type=Path, default=HERE / 'skills', help='Persistent reconstruction SKILL.md library')
    parser.add_argument('--handoff', action='store_true', help='Also deliver semantic scene and full source camera track for downstream robot pipeline')
    parser.add_argument('--reuse-visual', type=Path, help='Explicit same-video visual workspace to refine/complete, copied without modifying source')
    parser.add_argument('--prepare-only', action='store_true', help='Stage input and task only; no inference or model call')
    args = parser.parse_args()
    config = configuration(args.config)
    deepseek_config = dict(config['deepseek'])
    overrides = config.get('reconstruction', {})
    for key in ('model', 'reasoning_effort', 'timeout_seconds', 'max_tokens', 'requests_per_turn'):
        if key in overrides:
            deepseek_config[key] = overrides[key]
    timeout = deepseek_config['timeout_seconds']
    if min(args.rounds, args.frames, timeout) < 1:
        parser.error('rounds, frames, timeout_seconds must be positive')
    python = executable_path(sys.executable)
    if shutil.which(args.blender):
        args.blender = executable_path(args.blender)
    if shutil.which(args.mujoco_python):
        args.mujoco_python = executable_path(args.mujoco_python)
    args.video = args.video.resolve(strict=True)
    args.skill_library = args.skill_library.resolve()
    root = args.output.resolve()
    if root == HERE.parent or HERE.parent in root.parents:
        parser.error('Keep run outputs outside the Demo2Skill source directory')
    if root.exists() and any(root.iterdir()):
        parser.error('Output must be a fresh empty directory; existing history is never overwritten')
    work, runtime = root / 'workspace', root / 'runtime'
    for path in [work / 'source', *[runtime / n for n in ['session', 'home', 'logs', 'tmp', 'cache', 'config', 'data', 'state']]]:
        path.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def status(phase, **extra):
        write(root / 'status.json', dict(phase=phase, elapsed_s=time.time() - started, **extra))

    try:
        status('staging', status='running')
        shutil.copy2(args.video, work / 'source/video.mp4')
        import cv2
        cap = cv2.VideoCapture(str(work / 'source/video.mp4'))
        count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        if count < 1 or fps <= 0:
            cap.release()
            raise ValueError('Video cannot be decoded')
        for index in sorted({0, count // 4, count // 2, 3 * count // 4, count - 1}):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok or not cv2.imwrite(str(work / 'source' / f'frame_{index:05d}.jpg'), frame):
                raise ValueError(f'Cannot save source frame {index}')
        cap.release()
        allowed = {'PATH', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES',
                   'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM'}
        env = {key: value for key, value in os.environ.items() if key in allowed}
        env.update(HOME=str(runtime / 'home'), TMPDIR=str(runtime / 'tmp'),
                   XDG_CACHE_HOME=str(runtime / 'cache'), XDG_CONFIG_HOME=str(runtime / 'config'),
                   XDG_DATA_HOME=str(runtime / 'data'), XDG_STATE_HOME=str(runtime / 'state'),
                   PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        tool_instructions = (HERE / 'system_tools.txt').read_text().replace('__PYTHON__', python).replace('__BLENDER__', args.blender).replace('__MUJOCO_PYTHON__', args.mujoco_python)
        (work / 'TOOLS.txt').write_text(tool_instructions)
        if args.reuse_visual:
            from ego2skill.reconstruction.handoff import workspace
            source = workspace(args.reuse_visual)
            if source == work or source in work.parents:
                raise ValueError('Output must not be inside reused visual workspace')
            check_workspace(source)
            from ego2skill.tools.io import file_hash
            if not (source / 'source/video.mp4').is_file() or file_hash(source / 'source/video.mp4') != file_hash(args.video):
                raise ValueError('Reused visual workspace must contain the identical source video')
            for item in source.iterdir():
                if item.name in ['source', 'evidence', 'tools', 'TASK.txt', 'TOOLS.txt', '__pycache__', 'reconstruction_skills', 'skill_updates']:
                    continue
                if item.is_dir():
                    shutil.copytree(item, work / item.name)
                else:
                    shutil.copy2(item, work / item.name)
        from ego2skill.reconstruction.skill_library import stage as stage_skills, publish as publish_skills
        skills = stage_skills(work, args.skill_library)
        (work / 'tools').mkdir(exist_ok=True)
        helper = 'import sys,runpy\nsys.path.insert(0,' + repr(str(HERE.parent / 'src')) + ')\nrunpy.run_module("ego2skill.reconstruction.skill_library",run_name="__main__")\n'
        (work / 'tools/skill_search.py').write_text(helper)
        prompt = args.prompt.read_text().replace('__WORKSPACE__', str(work)).replace('__PYTHON__', python).replace('__BLENDER__', args.blender).replace('__ROUNDS__', str(args.rounds))
        if args.grounding == 'none':
            begin = prompt.index('VGGT is a grounding TOOL')
            end = prompt.index('Suggested visual workflow')
            prompt = prompt[:begin] + 'RGB-only condition: no supplied grounding, pretrained geometry models, external calibration, depth, point clouds or prior reconstructions. Infer camera, geometry and metric scale from RGB only; document assumptions in grounding.json.\n\n' + prompt[end:]
            prompt = prompt.replace('and its RGB-derived VGGT evidence', 'only')
        else:
            (work / 'tools').mkdir(exist_ok=True)
            shutil.copy2(HERE / 'tools/grounding.py', work / 'tools/grounding.py')
        if args.reuse_visual:
            prompt += '\nExplicit authorized exception: the current workspace contains a copy of the SAME source video visual reconstruction. Refine it and complete the required handoff; do not read other runs. Keep source-frame-zero calibration and geometry consistent.\n'
        if args.handoff:
            sys.path.insert(0, str(HERE.parent / 'src'))
            (work / 'tools').mkdir(exist_ok=True)
            helper = 'import sys,runpy\nsys.path.insert(0,' + repr(str(HERE.parent / 'src')) + ')\nrunpy.run_module("ego2skill.reconstruction.handoff",run_name="__main__")\n'
            (work / 'tools/handoff_contract.py').write_text(helper)
            prompt += (HERE / 'handoff_prompt.txt').read_text().replace('__PYTHON__', python)
        prompt += f'\nReconstruction skills ({len(skills)} entries): search before modeling with {python} tools/skill_search.py "motion/material/interaction keywords" --top-k 5; optionally --category. Read matching reconstruction_skills/<name>/SKILL.md only. These are general experience, not GT or scene assets. After a completed reconstruction, write new reusable experience to skill_updates/<name>/SKILL.md only if missing from the library. YAML fields: name, description, metadata.categories and metadata.tags (comma-separated strings). Categories: mechanisms, part-coupling, object-interaction, physical-effects, deformables, general. Describe representation, decisions, checks and limits; no scene-specific dimensions/assets, run paths, GT, credentials or unverified success claims. Only new names are published after package checks; do not edit the shared library.\n'
        (work / 'TASK.txt').write_text(prompt)
        write(root / 'protocol.json', dict(video=str(args.video), video_sha256=hashlib.file_digest(args.video.open('rb'), 'sha256').hexdigest(),
              frames=count, fps=fps, provider='deepseek', model=deepseek_config.get('model'), effort=deepseek_config.get('reasoning_effort'),
              rounds=args.rounds, grounding=args.grounding, skill_library=str(args.skill_library.resolve()), skills=skills, renderer_intervention=False, physics=True, mujoco_python=args.mujoco_python, robot_rollout=False, interaction_modeling=True,
              isolation='Bubblewrap; private network, restricted model relay, stage-local workspace and session'))
        if args.prepare_only:
            status('prepared', status='prepared', inference_started=False)
            return 0
        if args.grounding == 'vggt':
            status('vggt', status='running')
            evidence = work / 'evidence/vggt'
            evidence.mkdir(parents=True)
            vg_env = dict(env, PYTHONPATH=str(args.vggt_root), EGO2SKILL_VGGT_CHECKPOINT=str(args.checkpoint), TORCH_HOME=str(runtime / 'cache/torch'))
            with (root / 'vggt.log').open('w') as log:
                result = subprocess.run([args.vggt_python, str(HERE / 'tools/vggt_video.py'), '--video', str(work / 'source/video.mp4'), '--output', str(evidence), '--frames', str(args.frames), '--confidence', '5'], env=vg_env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
            if result.returncode:
                if (evidence / 'predictions.npz').is_file() and 'No points survive requested confidence' in (root / 'vggt.log').read_text():
                    with (root / 'vggt_recovery.log').open('w') as log:
                        subprocess.run([python, str(HERE / 'tools/recover_vggt_export.py'), str(work)], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                else:
                    raise RuntimeError('VGGT failed; see vggt.log')
        write(root / 'initial_input_inventory.json', [{'path': str(f.relative_to(work)), 'bytes': f.stat().st_size} for f in work.rglob('*') if f.is_file()])
        deepseek_config['runtime_paths'] = [executable_path(command) for command in dict.fromkeys((python, args.blender, args.mujoco_python))]
        from ego2skill.common.deepseek import DeepSeekSession
        author = DeepSeekSession(deepseek_config, work, runtime / 'session')
        records = []
        for number in range(1, args.rounds + 1):
            status('authoring', status='running', round=number, session=author.session_id)
            task = tool_instructions + '\n\n' + prompt if number == 1 else f'Round {number}/{args.rounds}, SAME scene/session. Revisit original RGB, actual saved renders, local crops and complementary frames. Improve remaining shape/material/light mismatches. Keep successful work; refine moving-part structure and observed relationships as well as appearance. Recheck the full causal sequence and counterfactual states in MuJoCo 4; repair failed mechanism behavior. All TASK.txt restrictions and output contracts remain. Previous package findings: {records[-1]["package_errors"]}'
            tick = time.time()
            answer = ''
            failure = None
            try:
                answer = author.complete(task, images=tuple(sorted((work / 'source').glob('frame_*.jpg'))) if number == 1 else (), timeout=timeout)
            except Exception as exc:
                failure = repr(exc)
            (root / f'round_{number:02d}_answer.txt').write_text(answer)
            check_workspace(work)
            errors = package_errors(work, args.handoff)
            candidate = root / 'candidates' / f'round_{number:02d}'
            shutil.copytree(work, candidate, ignore=shutil.ignore_patterns('source', 'evidence', 'tools', '__pycache__'))
            records.append(dict(round=number, session=author.session_id, error=failure, elapsed_s=time.time() - tick, package_errors=errors, candidate=str(candidate)))
            write(root / 'rounds.json', records)
            if failure or not author.session_id:
                raise RuntimeError(f'DeepSeek authoring failed or returned no session: {failure}; session/candidate preserved')
        if errors:
            raise RuntimeError('Incomplete final package: ' + repr(errors))
        write(root / 'candidate_frozen.json', {p: hashlib.file_digest((work / p).open('rb'), 'sha256').hexdigest() for p in ['scene.blend', 'scene.glb', 'camera.json']})
        write(root / 'skill_library_update.json', publish_skills(work, args.skill_library))
        status('complete', status='complete', session=author.session_id, scene=str(work / 'scene.blend'))
        return 0
    except Exception as exc:
        status('failed', status='failed', error=repr(exc))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
