#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash $0 MANIFEST_ABSOLUTE_PATH NEW_RUN_ABSOLUTE_PATH STEPS" >&2
    exit 2
}

if [[ $# -ne 3 ]]; then
    usage
fi
manifest=$1
run=$2
steps=$3
worker=${D2S_WORKER:?Specify the expected worker hostname}
host=$(hostname)
if [[ $host != "$worker" && $host != "$worker".* ]]; then
    echo "Wrong worker: $host (expected $worker)" >&2
    exit 2
fi
if [[ $(id -u) != "${D2S_TRAIN_UID:?Specify the training user ID}" || $(id -u) == 0 ]]; then
    echo "Run as the configured non-root training user" >&2
    exit 2
fi
if [[ $manifest != /* || $run != /* || ! $steps =~ ^[1-9][0-9]*$ ]]; then
    usage
fi
if [[ ! -f $manifest || -e $run || -L $run ]]; then
    echo "Manifest must exist and the run directory must be new" >&2
    exit 2
fi
run_parent=$(dirname "$run")
if [[ ! -d $run_parent || ! -w $run_parent ]]; then
    echo "Run parent must exist and be writable: $run_parent" >&2
    exit 2
fi

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)
source "$repo/scripts/giga.sh"
pi=$D2S_BASE/pi05
python=$pi/.venv/bin/python
sim_python=$D2S_BASE/envs/sim/bin/python
cuda=$D2S_PROJECT/envs/pi05-jax-cu12/nvidia/cuda_nvcc
libraries=${D2S_NVIDIA_LIBS:?Set the directory containing NVIDIA packages}
if [[ ! -x $python || ! -x $sim_python || ! -d $pi/checkpoints/pi05_base/params || ! -x $cuda/bin/ptxas || ! -d $libraries ]]; then
    echo "Missing OpenPI/Sim Python, base checkpoint, CUDA nvcc, or NVIDIA libraries" >&2
    exit 2
fi
if [[ ! -d $D2S_PROJECT/tmp || $(stat -c %d "$run_parent") != $(stat -c %d "$D2S_PROJECT/tmp") ]]; then
    echo "The project tmp directory and run parent must exist on the same filesystem" >&2
    exit 2
fi

lock=$D2S_PROJECT/tmp/cloud50-$worker.lock
if ! mkdir "$lock"; then
    echo "Worker lock is held: $lock" >&2
    exit 2
fi
run_lock=$run.lock
if ! mkdir "$run_lock"; then
    rmdir "$lock"
    echo "Run lock is held: $run_lock" >&2
    exit 2
fi
log=$run.cloud50.log
status=$run.cloud50.status
phase=setup
task_tmp=
status_started=false
finish() {
    result=$1
    trap - EXIT
    set +e
    if [[ $status_started == true ]]; then
        printf '%s exit=%s time=%s\n' "$phase" "$result" "$(date -u +%FT%TZ)" >&4
        echo "status=$phase exit=$result log=$log"
    fi
    if [[ -n $task_tmp && $task_tmp == "$D2S_PROJECT/tmp/cloud50."* && -d $task_tmp ]]; then
        rm -rf -- "$task_tmp"
    fi
    rmdir "$run_lock" "$lock"
}
trap 'finish "$?"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ -e $run || -L $run || -e $log || -L $log || -e $status || -L $status ]]; then
    echo "Run or its log/status already exists: $run" >&2
    exit 2
fi
set -C
exec 3> "$log"
exec 4> "$status"
exec >&3 2>&1
printf 'pid=%s run=%s manifest=%s steps=%s started=%s\n' "$$" "$run" "$manifest" "$steps" "$(date -u +%FT%TZ)" >&4
status_started=true
printf 'phase=%s time=%s\n' "$phase" "$(date -u +%FT%TZ)" >&4
printf 'pid=%s run=%s manifest=%s steps=%s\n' "$$" "$run" "$manifest" "$steps"

trial=$("$python" - "$manifest" <<'PY'
import json
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
data = json.loads(manifest.read_text())
trials = data.get("trials") if isinstance(data, dict) else None
if not isinstance(data, dict) or set(data) != {"trials"} or not isinstance(trials, list) or len(trials) != 50:
    raise ValueError("Manifest must contain only 50 trials")
if any(
    not isinstance(trial, str) or not Path(trial).is_absolute() or not Path(trial).is_dir()
    for trial in trials
):
    raise ValueError("Every trial must be an existing absolute directory")
if len({str(Path(trial).resolve()) for trial in trials}) != 50:
    raise ValueError("Manifest trials must be distinct")
print(trials[0])
PY
)
images=$trial/train_view/images.npz
if [[ ! -f $images ]]; then
    echo "Missing first trial images: $images" >&2
    exit 2
fi
task_tmp=$(mktemp -d "$D2S_PROJECT/tmp/cloud50.XXXXXXXX")
export TMPDIR=$task_tmp HOME=$task_tmp
export PYTHONPATH="$D2S_PROJECT/envs/pi05-jax-cu12:$repo/src:$pi/openpi/src:$pi/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$cuda/bin:$PATH"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$cuda"
library_count=0
for library in "$libraries"/*/lib; do
    if [[ -d $library ]]; then
        LD_LIBRARY_PATH="$library${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        ((library_count += 1))
    fi
done
if (( library_count == 0 )); then
    echo "No NVIDIA library directories found under $libraries" >&2
    exit 2
fi
export LD_LIBRARY_PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 JAX_PLATFORMS=cuda
export OPENPI_DATA_HOME=$pi/cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.85
export JAX_COMPILER_ENABLE_REMAT_PASS=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

phase=gpu_check
printf 'phase=%s time=%s\n' "$phase" "$(date -u +%FT%TZ)" >&4
gpu_data=$(nvidia-smi --query-gpu=index,memory.free,memory.total,utilization.gpu --format=csv,noheader,nounits)
printf 'GPU availability (index, free MiB, total MiB, utilization %%):\n%s\n' "$gpu_data"
if [[ ${D2S_ALLOW_SHARED_GPU:-0} == 1 ]]; then
    awk -F, '($1 != NR-1 || $2 < $3 * 0.48 + 1024) {exit 1} END {if (NR != 8) exit 1}' <<< "$gpu_data"
    export XLA_PYTHON_CLIENT_MEM_FRACTION=.48
else
count=0
while IFS=, read -r index free total utilization; do
    index=${index//[[:space:]]/}
    free=${free//[[:space:]]/}
    total=${total//[[:space:]]/}
    utilization=${utilization//[[:space:]]/}
    if [[ ! $index =~ ^[0-9]+$ || ! $free =~ ^[0-9]+$ || ! $total =~ ^[1-9][0-9]*$ || ! $utilization =~ ^[0-9]+$ ]] \
        || (( index != count || utilization != 0 || free * 100 < total * 85 )); then
        echo "GPU $count is unavailable: index=$index free=$free total=$total utilization=$utilization" >&2
        exit 1
    fi
    ((count += 1))
done <<< "$gpu_data"
if (( count != 8 )); then
    echo "Expected exactly eight idle GPUs, found $count" >&2
    exit 1
fi
processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n $processes && $processes != 'No running processes found' ]]; then
    echo "GPU compute-process query is not empty: $processes" >&2
    exit 1
fi
if [[ ${D2S_DEDICATED_HIGH_MEMORY:-0} == 1 ]]; then
    awk -F, '($2 < $3 * 0.98 + 512) {exit 1}' <<< "$gpu_data"
    export XLA_PYTHON_CLIENT_MEM_FRACTION=.98 XLA_PYTHON_CLIENT_PREALLOCATE=true
fi
fi

phase=training
printf 'phase=%s time=%s\n' "$phase" "$(date -u +%FT%TZ)" >&4
echo "Training: trial=$trial images=$images output=$run"
"$python" -u -m ego2skill.bimanual.train \
    --manifest "$manifest" --trial "$trial" --images "$images" \
    --checkpoint "$pi/checkpoints/pi05_base/params" --output "$run" \
    --devices 8 --per-device-batch "${D2S_PER_DEVICE_BATCH:-8}" --accumulate "${D2S_ACCUMULATE:-2}" \
    --steps "$steps" --checkpoint-every 2000 --gpu-resident \
    --hand-motion-weight "${D2S_HAND_MOTION_WEIGHT:-0}"

phase=preflight
printf 'phase=%s time=%s\n' "$phase" "$(date -u +%FT%TZ)" >&4
PYTHONPATH="$repo/src" "$sim_python" -u -m ego2skill.bimanual.preflight --fit "$run"
preflight_passed=$("$sim_python" - "$run/preflight.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
print("true" if report["policy"]["passed"] is True else "false")
PY
)
if [[ $preflight_passed != true ]]; then
    phase=preflight_rejected
    exit 1
fi
phase=complete
