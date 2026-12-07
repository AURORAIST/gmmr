#!/bin/sh
set -eu
if [ "$#" -lt 1 ]; then
    printf '%s\n' 'Usage: sh start_memt_nano.sh MODEL_PATH [extra launcher arguments]' >&2
    exit 2
fi
model_path=$1
shift
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
# State streaming: a nonempty MEMT_MATRIX_HBM_BYTES keeps authoritative pages in
# Host and serves them through bounded GPU windows. The window defaults to one
# whole layer; MEMT_MATRIX_WINDOW_BYTES pins it explicitly.
if [ -n "${MEMT_MATRIX_HBM_BYTES:-}" ]; then
    set -- --matrix-hbm-bytes "$MEMT_MATRIX_HBM_BYTES" \
        --matrix-host-bytes "${MEMT_MATRIX_HOST_BYTES:-536870912}" \
        --matrix-buffers "${MEMT_MATRIX_BUFFERS:-1}" "$@"
    if [ -n "${MEMT_MATRIX_WINDOW_BYTES:-}" ]; then
        set -- --matrix-window-bytes "$MEMT_MATRIX_WINDOW_BYTES" "$@"
    fi
fi

exec "${MEMT_PYTHON:-python}" -m memt_sglang.launch \
    --model-path "$model_path" \
    --state-layout paged \
    --port "${MEMT_PORT:-30000}" \
    --tp-size 2 --ep 1 --dp-size 1 --max-prefill-tokens 16384 \
    --state-directory "${MEMT_STATE_DIRECTORY:-./memt-state}" \
    --max-sessions-per-rank 6 --max-inflight-commits-per-rank 2 \
    --min-kv-tokens 2048 --max-total-tokens 65536 \
    --max-running-requests 8 --mem-fraction-static 0.60 \
    --dtype bfloat16 --attention-backend triton --sampling-backend pytorch \
    --linear-attn-backend triton --mamba-ssm-dtype float32 \
    --moe-runner-backend triton --disable-custom-all-reduce "$@"
