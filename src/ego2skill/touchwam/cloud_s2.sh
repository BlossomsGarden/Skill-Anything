#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 5 ]]; then
    echo "Usage: bash cloud_s2.sh WORKER PI_RUN DATASET TOUCHWAM_PROJECT OUTPUT" >&2
    exit 2
fi
worker=$1
previous=$2
dataset=$3
project=$4
output=$5
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)
root=$(dirname "$repo")
if [[ $(hostname) != "$worker" || $(id -u) == 0 || $(id -u) != "$(stat -c %u "$previous")" ]]; then
    echo "Unexpected worker or training identity" >&2
    exit 2
fi
for directory in "$previous" "$dataset" "$project" "$output"; do
    [[ $directory == /* ]] || exit 2
done
[[ ! -e $output && -r $dataset/manifest.json && -r $dataset/joint_stats.json ]]
launch=$output.launch
mkdir "$launch"
exec > "$launch/log" 2>&1
printf '%s\n' "$$" > "$launch/pid"
phase=validate
finish() {
    result=$?
    printf '%s phase=%s exit=%d\n' "$(date -u +%FT%TZ)" "$phase" "$result" >> "$launch/status"
}
trap finish EXIT
printf '%s host=%s uid=%s pid=%d\n' "$(date -u +%FT%TZ)" "$worker" "$(id -u)" "$$" > "$launch/status"
export TOUCHWAM_ROOT=$project/code/TouchWAM
export TOUCHWAM_PRETRAIN_CKPT=$project/checkpoints/TouchWAM-Pretrain
touchwam_env=${TOUCHWAM_ENV:-$project/envs/touchwam}
export PATH="$touchwam_env/bin:$PATH"
export PYTHONPATH=$repo/src:$TOUCHWAM_ROOT
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ACCELERATE_DEEPSPEED_OFFLOAD_OPTIMIZER_DEVICE=none ACCELERATE_DEEPSPEED_OFFLOAD_PARAM_DEVICE=none
export ACCELERATE_GRADIENT_ACCUMULATION_STEPS=1
export TMPDIR
TMPDIR=$(mktemp -d "$root/tmp/XXXXXXXX")
if (( ${#TMPDIR} + 32 > 107 )); then
    echo "Training TMPDIR is too long for multiprocessing sockets" >&2
    exit 2
fi
python - <<'PY'
from multiprocessing.connection import Listener

with Listener(family="AF_UNIX") as listener:
    print("DataLoader socket check passed", flush=True)
PY
export HOME=$TMPDIR XDG_CACHE_HOME=$TMPDIR/cache
export USER=trainer-$(id -u)
export LOGNAME=$USER TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor TRITON_CACHE_DIR=$TMPDIR/triton
echo "$TMPDIR" > "$launch/workdir"
cd "$TOUCHWAM_ROOT"
[[ -x $touchwam_env/bin/python && -r $TOUCHWAM_PRETRAIN_CKPT/model.safetensors ]]
[[ $(nvidia-smi -L | grep -c '^GPU ') == 8 ]]
python - "$dataset" <<'PY'
from collections import Counter
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
episodes = manifest["episodes"]
if (manifest["probe"] or len(episodes) != 90
        or Counter(row["split"] for row in episodes.values()) != {"train": 81, "val": 9}
        or len({row["trajectory_sha256"] for row in episodes.values()}) != 90):
    raise ValueError("Expected 90 distinct reviewed S2 recordings with an 81/9 split")
PY
phase=waiting_for_pi
pid=$(awk -F= '/^training PID=[0-9]+$/{print $2}' "$previous.launch/status")
[[ $pid =~ ^[1-9][0-9]*$ ]]
echo "waiting for pi pid=$pid" >> "$launch/status"
while ! grep -qx 'training exit=0' "$previous.launch/status" && kill -0 "$pid" 2>/dev/null; do
    sleep 30
done
phase=verify_pi
for attempt in {1..12}; do
    if grep -qx 'training exit=0' "$previous.launch/status"; then
        break
    fi
    sleep 5
done
grep -qx 'training exit=0' "$previous.launch/status"
python - "$previous" <<'PY'
import hashlib
import json
import math
from pathlib import Path
import sys

root = Path(sys.argv[1])
fit = json.loads((root / "fit.json").read_text())
progress = json.loads((root / "progress.json").read_text())
if (progress["completed"] != 10000 or not fit["reloaded"] or fit["reload_max_error"] != 0
        or len(fit["history"]) != 10000 or fit["history"][-1]["step"] != 10000
        or not math.isfinite(fit["history"][-1]["total"])):
    raise ValueError("Prior training did not finish cleanly")
weights = root / "trainable.msgpack"
if (not weights.stat().st_size or hashlib.sha256(weights.read_bytes()).digest()
        != hashlib.sha256((root / "trainable-10000.msgpack").read_bytes()).digest()):
    raise ValueError("Mismatched final Pi weights")
PY
phase=training
printf '%s torchrun 8 x 16, 10000 steps, save 2000\n' "$(date -u +%FT%TZ)" >> "$launch/status"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
python -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 \
    --no-python bash -ec '
        umask 077
        TMPDIR=$TMPDIR/${LOCAL_RANK:?}
        mkdir "$TMPDIR"
        export TMPDIR TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor TRITON_CACHE_DIR=$TMPDIR/triton
        exec python -u -m ego2skill.touchwam "$@"
    ' touchwam --s2 --full-backbone --train \
    --checkpoint "$TOUCHWAM_PRETRAIN_CKPT" --task fold_laptop_stand \
    --manifest "$dataset/manifest.json" --stats "$dataset/joint_stats.json" \
    --output "$output" --batch 16 --steps 10000 --save-every 2000
phase=complete
