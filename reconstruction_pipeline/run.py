"""Reconstruct RGB video with optional VGGT evidence and a DeepSeek authoring session."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from ego2skill.llm import configuration
from ego2skill.tools.io import file_hash
from ego2skill.common.harness_sandbox import check_workspace


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def executable_path(command):
    """Resolve an authoring tool to the executable actually used by this run."""
    found = shutil.which(command)
    if found is None:
        raise FileNotFoundError(f'Runtime executable unavailable: {command}')
    return str(Path(found).absolute())


def package_errors(work, handoff=False, frame_count=None, mechanics_required=False):
    """Report missing reconstruction outputs and validate the robot handoff.

    Args:
        work: Isolated authoring workspace.
        handoff: Whether semantic scene and camera track are required.
        frame_count: Original decoded source frame count for full camera coverage.
        mechanics_required: Require reproducible interaction simulation files.

    Returns:
        Actionable package and contract error messages.
    """
    required = ['scene.blend', 'scene.glb', 'camera.json', 'grounding.json',
                'report.txt', 'preview/first.png', 'preview/comparison.jpg', 'preview/off_axis.png']
    errors = ['Missing ' + p for p in required if not (work / p).is_file()]
    if not errors:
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
        handoff_files = ['general_scene.json', 'camera_track.json']
        missing = [name for name in handoff_files if not (work / name).is_file()]
        errors.extend('Missing ' + name for name in missing)
        if not missing and (work / 'camera.json').is_file():
            try:
                from ego2skill.reconstruction.handoff import load
                load(work, frame_count)
            except Exception as exc:
                errors.append('Robot handoff contract: ' + repr(exc))
    if mechanics_required:
        errors.extend('Missing ' + name for name in ('behavior_plan.md', 'simulation/scene.xml', 'simulation/checks.json')
                      if not (work / name).is_file())
    return errors


def require_vggt_evidence(evidence, video, frame_count):
    """Require complete, source-matched feed-forward evidence before authoring.

    Args:
        evidence: VGGT export directory in the isolated workspace.
        video: Staged source video whose frames were passed to VGGT.
        frame_count: Number of decoded source frames.

    Raises:
        ValueError: Predictions, camera records, or source identity are invalid.
    """
    report_path = evidence / 'report.json'
    cameras_path = evidence / 'cameras.json'
    predictions_path = evidence / 'predictions.npz'
    if not all(path.is_file() for path in (report_path, cameras_path, predictions_path)):
        raise ValueError('VGGT must produce report.json, cameras.json and predictions.npz')
    report = json.loads(report_path.read_text())
    cameras = json.loads(cameras_path.read_text())
    frames = cameras.get('frames', [])
    frame_ids = [item.get('frame') for item in frames]
    import numpy as np
    with np.load(predictions_path) as predictions:
        predicted_ids = predictions['frame_ids'].tolist()
    source_hash = file_hash(video)
    if (report.get('status') != 'complete' or report.get('total_video_frames') != frame_count
            or report.get('video_sha256') != source_hash
            or len(frame_ids) < 2 or frame_ids[0] != 0 or frame_ids[-1] != frame_count - 1
            or frame_ids != sorted(set(frame_ids))
            or report.get('processed_frames') != frame_ids or predicted_ids != frame_ids):
        raise ValueError('VGGT evidence is incomplete or does not match this source video')


def reuse_verified_evidence(previous, work, video, reference_images, frame_count, fps, task_focus):
    """Reuse analysis and VGGT only for an identical source and task contract.

    Args:
        previous: Earlier run directory containing protocol, analysis, and evidence.
        work: New isolated authoring workspace.
        video: Staged source video.
        reference_images: Staged photographs in their original order.
        frame_count: Decoded source frame count.
        fps: Decoded source frame rate.
        task_focus: Authoritative task objective for the new run.

    Returns:
        Validated upstream task analysis to use without another model request.

    Raises:
        ValueError: Source, photographs, objective, or VGGT records differ.
    """
    from task_analysis import validate

    previous = previous.resolve(strict=True)
    source = previous / 'workspace'
    check_workspace(source)
    protocol = json.loads((previous / 'protocol.json').read_text())
    if previous == work or previous in work.parents or source in work.parents:
        raise ValueError('Reused evidence must be outside the new workspace')
    video_hash = file_hash(video)
    if (protocol.get('video_sha256') != video_hash or protocol.get('frames') != frame_count
            or abs(protocol.get('fps', 0) - fps) > 1e-3):
        raise ValueError('Reused task analysis requires the identical video and frame clock')
    expected = [item['sha256'] for item in protocol.get('reference_images', [])]
    actual = [file_hash(image) for image in reference_images]
    if expected != actual:
        raise ValueError('Reused task analysis requires identical ordered reference photographs')
    old_task = (source / 'TASK.txt').read_text()
    if task_focus and not old_task.startswith(task_focus + '\n'):
        raise ValueError('Reused task analysis has a different task objective')
    analysis = json.loads((previous / 'task_analysis.json').read_text())
    if (source / 'task_analysis.json').is_file():
        if json.loads((source / 'task_analysis.json').read_text()) != analysis:
            raise ValueError('Previous workspace analysis differs from the saved contract')
    # Compare both original copies before binding the current host execution plan.
    analysis = validate(analysis, task_focus, reuse=True)
    if (work / 'evidence/vggt').exists():
        raise ValueError('New workspace already contains VGGT evidence')
    require_vggt_evidence(source / 'evidence/vggt', video, frame_count)
    shutil.copytree(source / 'evidence/vggt', work / 'evidence/vggt')
    check_workspace(work)
    require_vggt_evidence(work / 'evidence/vggt', video, frame_count)
    write(work / 'task_analysis.json', analysis)
    return analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory OUTSIDE source checkout')
    parser.add_argument('--rounds', type=int)
    parser.add_argument('--grounding', choices=['vggt', 'none'])
    parser.add_argument('--frames', type=int)
    parser.add_argument('--config', type=Path, help='LLM configuration; defaults to EGO2SKILL_CONFIG or config/llm.example.json')
    parser.add_argument('--mujoco-python', default=os.environ.get('DEMO2SKILL_MUJOCO4_PYTHON', os.environ.get('EGO2SKILL_MUJOCO4_PYTHON', sys.executable)))
    parser.add_argument('--blender', default=os.environ.get('DEMO2SKILL_BLENDER_BIN', shutil.which('blender') or 'blender'))
    parser.add_argument('--vggt-python', default=os.environ.get('DEMO2SKILL_VGGT_PYTHON', sys.executable))
    parser.add_argument('--vggt-root', type=Path, default=Path(os.environ.get('DEMO2SKILL_VGGT_ROOT', str(REPO_ROOT / 'third_party/vggt'))))
    parser.add_argument('--checkpoint', type=Path, default=Path(os.environ.get('DEMO2SKILL_VGGT_CHECKPOINT', str(REPO_ROOT / 'third_party/vggt/model.pt'))))
    parser.add_argument('--prompt', type=Path, help='DeepSeek authoring template')
    parser.add_argument('--skill-library', type=Path, help='Persistent reconstruction SKILL.md library')
    parser.add_argument('--handoff', action='store_true', help='Also deliver semantic scene and full source camera track for downstream robot pipeline')
    parser.add_argument('--reuse-visual', type=Path, help='Explicit same-video visual workspace to refine/complete, copied without modifying source')
    parser.add_argument('--reuse-evidence', type=Path,
                        help='Prior run with identical video, photographs and task objective; reuse validated analysis and VGGT')
    parser.add_argument('--reference-assets', type=Path, help='Optional read-only object meshes and scene XML staged for authoring')
    parser.add_argument('--reference-image', type=Path, action='append', default=[],
                        help='Photograph of the task object, staged for analysis and authoring')
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument('--prepare-only', action='store_true', help='Stage input and task only; no inference or model call')
    stop.add_argument('--analysis-only', action='store_true',
                      help='Save task analysis and source evidence without VGGT or authoring')
    args = parser.parse_args()
    config = configuration(args.config)
    deepseek_config = dict(config['deepseek'])
    overrides = config.get('reconstruction', {})
    args.grounding = args.grounding or overrides.get('grounding', 'vggt')
    required_grounding = overrides.get('required_grounding')
    if required_grounding is not None and (required_grounding != 'vggt' or args.grounding != required_grounding):
        parser.error('This reconstruction configuration requires VGGT; --grounding none is forbidden')
    args.frames = args.frames or overrides.get('frames', 48)
    args.prompt = args.prompt or REPO_ROOT / overrides.get('prompt', 'reconstruction_pipeline/prompt.txt')
    args.skill_library = args.skill_library or REPO_ROOT / overrides.get('skill_library', 'reconstruction_pipeline/skills')
    args.reference_assets = args.reference_assets or (REPO_ROOT / overrides['reference_assets'] if overrides.get('reference_assets') else None)
    configured_rounds = int(overrides.get('rounds', 1))
    if args.rounds is not None and args.rounds != configured_rounds:
        parser.error(f'--rounds must match the configured {configured_rounds} round(s)')
    args.rounds = configured_rounds
    for key in ('model', 'reasoning_effort', 'timeout_seconds', 'max_tokens', 'requests_per_turn'):
        if key in overrides:
            deepseek_config[key] = overrides[key]
    timeout = deepseek_config['timeout_seconds']
    if min(args.rounds, args.frames, timeout) < 1:
        parser.error('rounds, frames, timeout_seconds must be positive')
    round_request_limits = overrides.get('round_request_limits')
    if round_request_limits is not None and (not isinstance(round_request_limits, list)
                                            or len(round_request_limits) != args.rounds
                                            or any(not isinstance(value, int) or isinstance(value, bool) or value < 1
                                                   for value in round_request_limits)):
        parser.error('round_request_limits must contain one positive integer per round')
    total_request_limit = overrides.get('total_request_limit')
    analysis_requests = 0 if args.reuse_evidence or args.prepare_only else 1
    if (analysis_requests and isinstance(total_request_limit, int)
            and round_request_limits and sum(round_request_limits) == total_request_limit
            and round_request_limits[0] > 1):
        round_request_limits = [round_request_limits[0] - 1, *round_request_limits[1:]]
    if total_request_limit is not None and (not isinstance(total_request_limit, int)
                                            or isinstance(total_request_limit, bool)
                                            or total_request_limit < analysis_requests + 1
                                            or round_request_limits is None
                                            or sum(round_request_limits) + analysis_requests > total_request_limit):
        parser.error('total_request_limit must cover analysis and all authoring requests')
    if args.reuse_evidence and args.grounding != 'vggt':
        parser.error('--reuse-evidence requires VGGT grounding')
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
        samples = {0, count // 4, count // 2, 3 * count // 4, count - 1}
        try:
            for index in range(count):
                if not cap.grab():
                    raise ValueError(f'Cannot decode source frame {index}')
                if index not in samples:
                    continue
                ok, frame = cap.retrieve()
                if not ok or not cv2.imwrite(str(work / 'source' / f'frame_{index:05d}.jpg'), frame):
                    raise ValueError(f'Cannot save source frame {index}')
        finally:
            cap.release()
        if args.reference_assets:
            source_assets = args.reference_assets.resolve(strict=True)
            if not source_assets.is_dir():
                raise ValueError(f'Reference assets must be a directory: {source_assets}')
            destination = work / 'source/reference_assets'
            allowed_suffixes = {'.xml', '.stl', '.obj', '.glb', '.gltf', '.bin', '.mtl', '.png', '.jpg', '.jpeg', '.md'}
            total_bytes = 0
            staged = 0
            for item in source_assets.rglob('*'):
                if item.is_symlink() or not item.is_file() or item.suffix.lower() not in allowed_suffixes:
                    continue
                total_bytes += item.stat().st_size
                if total_bytes > 64 * 1024 * 1024:
                    raise ValueError('Reference assets exceed the 64 MiB staging limit')
                target = destination / item.relative_to(source_assets)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
                staged += 1
            if not staged:
                raise ValueError(f'No supported reference assets in {source_assets}')
        reference_images = list(args.reference_image)
        reference_images.extend(REPO_ROOT / image for image in overrides.get('reference_images', []))
        staged_images = []
        for index, image in enumerate(reference_images):
            source_image = image.resolve(strict=True)
            if source_image.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'} or source_image.stat().st_size > 12 * 1024 * 1024:
                raise ValueError(f'Reference image must be JPEG/PNG/WebP under 12 MiB: {source_image}')
            destination = work / 'source/reference_images' / f'{index:02d}{source_image.suffix.lower()}'
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_image, destination)
            staged_images.append(destination)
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
            if 'VGGT is a grounding TOOL' in prompt and 'Suggested visual workflow' in prompt:
                begin = prompt.index('VGGT is a grounding TOOL')
                end = prompt.index('Suggested visual workflow')
                prompt = prompt[:begin] + 'RGB-only grounding: no supplied learned depth, point clouds or external calibration. Use source video and any explicitly staged reference assets. Infer camera and metric scale conservatively from RGB; document assumptions in grounding.json.\n\n' + prompt[end:]
            prompt = prompt.replace('and its RGB-derived VGGT evidence', 'only')
        else:
            (work / 'tools').mkdir(exist_ok=True)
            shutil.copy2(HERE / 'tools/grounding.py', work / 'tools/grounding.py')
        if args.reuse_visual:
            prompt += '\nExplicit authorized exception: the current workspace contains a copy of the SAME source video visual reconstruction. Complete the required handoff; refine appearance only after the core objects, camera and physics checks work. Do not read other runs. Keep source-frame-zero calibration and geometry consistent.\n'
        if args.handoff:
            sys.path.insert(0, str(HERE.parent / 'src'))
            (work / 'tools').mkdir(exist_ok=True)
            helper = 'import sys,runpy\nsys.path.insert(0,' + repr(str(HERE.parent / 'src')) + ')\nrunpy.run_module("ego2skill.reconstruction.handoff",run_name="__main__")\n'
            (work / 'tools/handoff_contract.py').write_text(helper)
            prompt += (HERE / 'handoff_prompt.txt').read_text().replace('__PYTHON__', python)
        if overrides.get('task_focus'):
            prompt = str(overrides['task_focus']) + '\n\n' + prompt
        if staged_images:
            prompt += '\nObject reference photographs: ' + ', '.join(str(image.relative_to(work)) for image in staged_images) + '. Use these for visible shape and appearance, not unobserved thread dimensions or force constants.\n'
        prompt += f'\nReconstruction skills ({len(skills)} entries): search before modeling with {python} tools/skill_search.py "motion/material/interaction keywords" --top-k 5; optionally --category. Read matching reconstruction_skills/<name>/SKILL.md only. These are general experience, not GT or scene assets. After a completed reconstruction, write new reusable experience to skill_updates/<name>/SKILL.md only if missing from the library. YAML fields: name, description, metadata.categories and metadata.tags (comma-separated strings). Categories: mechanisms, part-coupling, object-interaction, physical-effects, deformables, general. Describe representation, decisions, checks and limits; no scene-specific dimensions/assets, run paths, GT, credentials or unverified success claims. Only new names are published after package checks; do not edit the shared library.\n'
        (work / 'TASK.txt').write_text(prompt)
        write(root / 'protocol.json', dict(video=str(args.video), video_sha256=file_hash(args.video),
              frames=count, fps=fps, provider='deepseek', model=deepseek_config.get('model'), effort=deepseek_config.get('reasoning_effort'),
              reference_images=[dict(path=str(path.relative_to(work)), sha256=file_hash(path)) for path in staged_images],
              total_request_limit=total_request_limit, round_request_limits=round_request_limits,
              reused_evidence=str(args.reuse_evidence.resolve()) if args.reuse_evidence else None,
              rounds=0 if args.analysis_only else args.rounds,
              grounding='skipped' if args.analysis_only else args.grounding,
              skill_library=str(args.skill_library.resolve()), skills=skills,
              renderer_intervention=False, physics=not args.analysis_only,
              mujoco_python=args.mujoco_python, robot_rollout=False,
              interaction_modeling=not args.analysis_only, analysis_only=args.analysis_only,
              isolation='Bubblewrap; private network, restricted model relay, stage-local workspace and session'))
        if args.prepare_only:
            status('prepared', status='prepared', inference_started=False)
            return 0
        from ego2skill.common.deepseek import DeepSeekSession
        from task_analysis import generate, sequence_sheet
        analysis_config = dict(deepseek_config, requests_per_turn=1, single_response=True)
        sequence = sequence_sheet(work / 'source/video.mp4', work / 'source/sequence.jpg')
        images = sorted((work / 'source').glob('frame_*.jpg')) + [Path(sequence['path'])] + staged_images
        analysis_manifest = root / 'task_analysis_manifest.json'
        write(analysis_manifest, dict(schema_version=1, task_analysis=str(root / 'task_analysis.json'),
                                      workspace_analysis=str(work / 'task_analysis.json'),
                                      source_video=str(work / 'source/video.mp4'),
                                      source_frames=[str(path) for path in sorted((work / 'source').glob('frame_*.jpg'))],
                                      reference_images=[str(path) for path in staged_images],
                                      sequence_sheet=sequence['path'],
                                      sequence_sampled_frames=sequence['sampled_frames'],
                                      fps=fps, frame_count=count))
        status('task_analysis', status='running', visual_evidence=str(analysis_manifest))
        if args.reuse_evidence:
            analysis = reuse_verified_evidence(args.reuse_evidence, work,
                                               work / 'source/video.mp4', staged_images,
                                               count, fps, str(overrides.get('task_focus', '')))
        else:
            analyzer = DeepSeekSession(analysis_config, work, runtime / 'task_analysis_session')
            analysis = generate(analyzer, work, images,
                                str(overrides.get('task_focus', '')))
        write(root / 'task_analysis.json', analysis)
        prompt += ('\nThe validated task analysis in task_analysis.json is the upstream planning '
                   'contract. Preserve its observed goal and invariants when designing simulation '
                   'checks; treat its proposed variation axes as candidates requiring physical '
                   'validation, not as measured dimensions or completed data. Explicit run criteria '
                   'take precedence over the model-inferred success condition if they disagree.\n'
                   + json.dumps(analysis, ensure_ascii=False) + '\n')
        (work / 'TASK.txt').write_text(prompt)
        write(root / 'initial_input_inventory.json', [{'path': str(path.relative_to(work)),
              'bytes': path.stat().st_size} for path in work.rglob('*') if path.is_file()])
        if args.analysis_only:
            status('analyzed', status='complete', task_analysis=str(root / 'task_analysis.json'),
                   visual_evidence=str(analysis_manifest), simulation_started=False)
            return 0
        if args.grounding == 'vggt':
            status('vggt', status='running')
            evidence = work / 'evidence/vggt'
            if not args.reuse_evidence:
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
            if required_grounding:
                require_vggt_evidence(evidence, work / 'source/video.mp4', count)
        write(root / 'initial_input_inventory.json', [{'path': str(f.relative_to(work)), 'bytes': f.stat().st_size} for f in work.rglob('*') if f.is_file()])
        deepseek_config['runtime_paths'] = [executable_path(command) for command in dict.fromkeys((python, args.blender, args.mujoco_python))]
        author = DeepSeekSession(deepseek_config, work, runtime / 'session')
        records = []
        for number in range(1, args.rounds + 1):
            if round_request_limits is not None:
                author.config['requests_per_turn'] = round_request_limits[number - 1]
            status('authoring', status='running', round=number, session=author.session_id)
            task = tool_instructions + '\n\n' + prompt if number == 1 else f'Round {number}/{args.rounds}, SAME scene/session. First repair missing package files and robot handoff errors, then test the task-critical interaction in MuJoCo 4 using the delivered scene. Keep successful work. Simplify irrelevant background details; spend remaining time on core object geometry, camera consistency and mechanics. Task focus: {overrides.get("task_focus", "see TASK.txt")}. Explicit run criteria take precedence over inferred success. All TASK.txt restrictions and output contracts remain. Previous package findings: {records[-1]["package_errors"]}. Independent physics finding: {records[-1]["physics_error"]}; inspect simulation/independent_probe_round_{number - 1:02d}.json and .log if present. Validated task analysis and candidate generalization contract: {json.dumps(analysis, ensure_ascii=False)}'
            tick = time.time()
            answer = ''
            failure = None
            try:
                answer = author.complete(task, images=tuple(sorted((work / 'source').glob('frame_*.jpg'))) + tuple(staged_images) if number == 1 else (), timeout=timeout)
            except Exception as exc:
                failure = repr(exc)
            (root / f'round_{number:02d}_answer.txt').write_text(answer)
            check_workspace(work)
            errors = package_errors(work, args.handoff, count, bool(overrides.get('mechanics_required', False)))
            physics_error = None
            scene = work / 'simulation/scene.xml'
            if overrides.get('mechanics_required', False) and scene.is_file():
                probe = root / 'physics_rounds' / f'round_{number:02d}'
                gate_env = dict(env, PYTHONPATH=str(REPO_ROOT / 'src'), MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa')
                probe_log = work / 'simulation' / f'independent_probe_round_{number:02d}.log'
                with probe_log.open('w') as log:
                    try:
                        result = subprocess.run([args.mujoco_python, '-m', 'ego2skill.sim.bottle_probe',
                                                 '--scene', str(scene), '--output', str(probe)], env=gate_env,
                                                stdout=log, stderr=subprocess.STDOUT, timeout=900)
                        if result.returncode:
                            physics_error = f'Independent MuJoCo 4 probe exited {result.returncode}; see {probe_log.name}'
                    except (OSError, subprocess.TimeoutExpired) as exc:
                        physics_error = f'Independent MuJoCo 4 probe failed: {exc!r}'
                if (probe / 'physics.json').is_file():
                    shutil.copy2(probe / 'physics.json', work / 'simulation' / f'independent_probe_round_{number:02d}.json')
                    if json.loads((probe / 'physics.json').read_text()).get('physics_passed') is False:
                        physics_error = 'Independent MuJoCo 4 probe failed physics checks; see probe JSON'
            elif overrides.get('mechanics_required', False):
                physics_error = 'Missing delivered simulation/scene.xml'
            candidate = root / 'candidates' / f'round_{number:02d}'
            shutil.copytree(work, candidate, ignore=shutil.ignore_patterns('source', 'evidence', 'tools', '__pycache__'))
            records.append(dict(round=number, session=author.session_id, error=failure, elapsed_s=time.time() - tick,
                                package_errors=errors, physics_error=physics_error, candidate=str(candidate)))
            write(root / 'rounds.json', records)
            if failure or not author.session_id:
                raise RuntimeError(f'DeepSeek authoring failed or returned no session: {failure}; session/candidate preserved')
        if errors:
            raise RuntimeError('Incomplete final package: ' + repr(errors))
        if overrides.get('mechanics_required', False):
            status('physics_gate', status='running', scene=str(work / 'simulation/scene.xml'))
            gate_dir = root / 'physics_gate'
            gate_env = dict(env, PYTHONPATH=str(REPO_ROOT / 'src'), MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa')
            with (root / 'physics_gate.log').open('w') as log:
                result = subprocess.run([args.mujoco_python, '-m', 'ego2skill.sim.bottle_probe',
                                         '--scene', str(work / 'simulation/scene.xml'),
                                         '--output', str(gate_dir)], env=gate_env,
                                        stdout=log, stderr=subprocess.STDOUT, timeout=900)
            if result.returncode:
                raise RuntimeError('Independent bottle-cap physics gate failed; see physics_gate.log and physics_gate/')
        frozen = ['scene.blend', 'scene.glb', 'camera.json', 'general_scene.json']
        if overrides.get('mechanics_required', False):
            frozen.extend(['simulation/scene.xml', 'simulation/checks.json'])
        write(root / 'candidate_frozen.json', {path: file_hash(work / path) for path in frozen})
        write(root / 'skill_library_update.json', publish_skills(work, args.skill_library))
        status('complete', status='complete', session=author.session_id, scene=str(work / 'scene.blend'))
        return 0
    except Exception as exc:
        status('failed', status='failed', error=repr(exc))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
