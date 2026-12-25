#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ! $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ || ! $2 =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ || ( $# == 3 && $3 != --launch ) ]]; then
    echo "Usage: bash $0 CAMPAIGN_NAME NEW_RUN_NAME [--launch]" >&2
    exit 2
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)
project=${D2S_PROJECT:?Set the remote project root}
host=${D2S_SSH_HOST:?Select an SSH alias listed in D2S_SSH_HOSTS}
if [[ ! $project =~ ^/[a-zA-Z0-9_./-]+$ || ! $host =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]; then
    echo "D2S_PROJECT must be an absolute shell-safe path and D2S_SSH_HOST a valid SSH alias" >&2
    exit 2
fi
workspace='$TMPDIR/work'
if [[ $# == 3 ]]; then
    job=${D2S_JOB_ID:?Set the existing GPU job ID}
    worker=${D2S_WORKER:?Set the expected worker hostname}
    train_uid=${D2S_TRAIN_UID:?Set the non-root training user ID}
    libraries=${D2S_NVIDIA_LIBS:?Set the remote NVIDIA packages directory}
    if [[ ! $job =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ || ! $worker =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ || ! $train_uid =~ ^[1-9][0-9]*$ || ! $libraries =~ ^/[a-zA-Z0-9_./-]+$ ]]; then
        echo "Invalid D2S_JOB_ID, D2S_WORKER, D2S_TRAIN_UID, or D2S_NVIDIA_LIBS" >&2
        exit 2
    fi
    command -v ve >/dev/null
    workspace=$project/runs/$2.harness
fi
args="--root $project/runs/$1 --run $project/runs/$2 --workdir $workspace"
python3 -B "$repo/scripts/magpie_bridge.py" "$host" "$project" \
    --requests 1 --tokens 65536 --bytes 1000000 \
    --command "TMPDIR=\$(mktemp -d $project/tmp/harness50.XXXXXXXX)
    export TMPDIR
    trap 'rm -rf -- \"\$TMPDIR\"; rm -f -- \"\$DEMO2SKILL_GATEWAY_SOCKET\"' EXIT
    python -m ego2skill.bimanual.campaign_training $args"
if [[ $# == 2 ]]; then
    echo "Validation only; no GPU job submitted."
    exit 0
fi
ve mlplatform20240701 StartExecCommand --JobId "$job" --InstanceId "$worker" \
    --TimeoutInSeconds 60 --Command "test \$(hostname) = $worker && \
    setpriv --reuid=$train_uid --regid=$train_uid --clear-groups bash -c 'set -e
    cd $project/repo
    source scripts/giga.sh
    export D2S_WORKER=$worker D2S_TRAIN_UID=$train_uid D2S_NVIDIA_LIBS=$libraries
    set -C
    nohup python -u -m ego2skill.bimanual.campaign_training $args --launch \
        > $workspace/dispatch.log 2>&1 </dev/null &'"
