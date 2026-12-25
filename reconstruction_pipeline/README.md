# Freeform Visual & Mechanism Reconstruction (`reconstruction_pipeline`)

Single-video Real2Sim pipeline: RGB video + optional VGGT grounding → sandboxed DeepSeek Harness authoring (Blender, camera, materials and MuJoCo checks) → semantic scene and source-clock camera handoff. See the [runtime instructions](../README.md) for gateway and model setup.

## Standalone Entry

From the `Demo2Skill-DeepSeek` repository root:

```bash
python scripts/reconstruct.py \
  --video /path/to/input.mp4 \
  --config config/llm.example.json --handoff --grounding none --prepare-only \
  --output /path/to/new_output_dir
```

Key flags:
- `--prepare-only`: Stage inputs, prompt, and isolated runtime config without running inference.
- `--grounding {vggt,none}`: Enable VGGT point-cloud/camera grounding (`vggt`, default) or run RGB-only (`none`).
- `--rounds N`: Number of authoring rounds (default: `1`).
- `--handoff`: Also deliver `general_scene.json` and full-video `camera_track.json` for downstream robot execution.
- `--output`: Must point to a fresh directory outside the source repository.

Environment variables (optional overrides):
- `DEMO2SKILL_DSH_PYTHON`: interpreter with the official DeepSeek Harness SDK.
- `DEMO2SKILL_BLENDER_BIN` (default: `blender` on `PATH`)
- `DEMO2SKILL_MUJOCO4_PYTHON` / `EGO2SKILL_MUJOCO4_PYTHON` (default: current Python)
- `DEMO2SKILL_VGGT_PYTHON`, `DEMO2SKILL_VGGT_ROOT`, `DEMO2SKILL_VGGT_CHECKPOINT`
- Model, reasoning effort and bounds belong in the JSON configuration, never credentials. Remove `--prepare-only` only when ready for billable requests. `--reuse-visual` copies an existing same-video workspace, which is not a fresh reconstruction.

## Architecture

- `run.py`: Input staging, isolated SDK history, VGGT execution, DeepSeek authoring loop, round snapshots and contract checks.
- `prompt.txt`: Behavioral analysis, mechanism modeling, MuJoCo 4 counterfactual testing, and visual verification contract.
- `handoff_prompt.txt`: Downstream semantic scene (`general_scene.json`) and full-frame camera track (`camera_track.json`) contract.
- `system_tools.txt`: High-priority tool paths and API instructions injected into the authoring session.
- `tools/vggt_video.py`: VGGT video inference and export.
- `tools/grounding.py`: Read-only region point-cloud and PCA/plane query tool.
- `tools/recover_vggt_export.py`: Recovers point-cloud export from saved predictions when strict confidence filtering yields no points.
- `../src/ego2skill/reconstruction/skill_library.py`: Local BM25 skill search and automatic library indexing (starts empty in `skills/`).

## Deliverables

- `workspace/scene.blend`, `workspace/scene.glb`, `workspace/camera.json`, `workspace/grounding.json`, `workspace/behavior_plan.md`, `workspace/report.txt`
- `workspace/preview/{first.png,comparison.jpg,off_axis.png}`
- With `--handoff`: `workspace/general_scene.json`, `workspace/camera_track.json`, and `workspace/simulation/scene.xml` (whose tuned MuJoCo physics options and contact parameters are preserved downstream).
