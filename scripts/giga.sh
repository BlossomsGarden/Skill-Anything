#!/usr/bin/env bash
if [[ -z "${BASH_VERSION:-}" ]]; then
    return 1
fi
export DEMO2SKILL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export D2S_PROJECT="$(dirname "$DEMO2SKILL_ROOT")"
export D2S_BASE="${D2S_BASE:-$(dirname "$D2S_PROJECT")/Demo2Skill}"
export DEMO2SKILL_DSH_PYTHON="$D2S_PROJECT/envs/dsh/bin/python"
export PATH="$D2S_BASE/envs/sim/bin:$PATH"
export PYTHONPATH="$DEMO2SKILL_ROOT/src:$D2S_PROJECT/envs/hawor-extra"
export DEMO2SKILL_MUJOCO4_PYTHON="$D2S_BASE/envs/mj4/bin/python"
export DEMO2SKILL_BLENDER_BIN="$D2S_BASE/envs/blender-5.1.2-linux-x64/blender"
export DEMO2SKILL_ASSETS_DIR="$D2S_BASE"
export DEMO2SKILL_HAND_COLLISION_CACHE="$D2S_BASE/assets/convex"
export DEMO2SKILL_VGGT_ROOT="$D2S_BASE/vggt/src"
export DEMO2SKILL_VGGT_CHECKPOINT="$D2S_BASE/vggt/model.pt"
export DEMO2SKILL_VGGT_PYTHON="$D2S_BASE/vggt/venv/bin/python"
export HAWOR_NATIVE_ROOT="$D2S_BASE/hawor"
export HAWOR_NATIVE_PYTHON="$D2S_BASE/envs/hawor/bin/python"
export DEMO2SKILL_MESA_LIB="$D2S_BASE/envs/mesa/usr/lib/x86_64-linux-gnu"
export DEMO2SKILL_READONLY="$DEMO2SKILL_MESA_LIB:$D2S_BASE/assets"
export LD_LIBRARY_PATH="$DEMO2SKILL_MESA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export EGO2SKILL_MODEL_CACHE="$D2S_PROJECT/cache/models"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=3
export OPENCV_FOR_THREADS_NUM=2 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
