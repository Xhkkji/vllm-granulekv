#!/bin/bash
# Same parameters as the prepared run_sparse.sh / run_dense.sh, prefixed by mode.
set -euo pipefail
[[ $(id -u) != 0 ]] || { echo "Run from your own account" >&2; exit 2; }
[[ $# -ge 5 ]] || { echo "Usage: $0 sparse|dense PREFIX SUFFIX CASE NEW_RESULT_DIR [benchmark options]" >&2; exit 2; }
mode=$1
PREFIX=$2
SUFFIX=$3
scenario=$4
RUN_DIR=$5
shift 5
[[ $mode == sparse || $mode == dense ]] || { echo "Choose sparse or dense" >&2; exit 2; }
[[ $PREFIX =~ ^[1-9][0-9]*$ && $SUFFIX =~ ^(0|[1-9][0-9]*)$ ]] || { echo "Invalid lengths" >&2; exit 2; }
: "${REPRO:?Export REPRO pointing to your prepared directory}"
ROOT=$(realpath -e "$REPRO")
if [[ $RUN_DIR != /* || -e $RUN_DIR || $(realpath -m "$RUN_DIR") != "$ROOT/results/"* ]]; then
    echo "Choose a new absolute directory inside $ROOT/results/" >&2
    exit 2
fi
VLLM_ROOT=$ROOT/vllm-granulekv
GKV_ROOT=$ROOT/GranuleKV
suite=$ROOT/harness/$mode
entry=$suite/evaluation/multi_request_sparse/benchmark.py
PYTHON=/home/xhk/miniconda3/envs/pytorch-vllm/bin/python
MODEL_DIR=/home/xhk/llm-inference/models/Qwen2.5-7B-Instruct
for file in "$entry" "$VLLM_ROOT/vllm/_C.abi3.so" "$GKV_ROOT/gids_module/build/libgranulekv_cuda_ipc.so"; do
    [[ -r $file ]] || { echo "Missing or unreadable: $file" >&2; exit 2; }
done
[[ -x /usr/local/bin/granulekv-run && -S /run/granulekv-g124.sock ]] || { echo "g124 service unavailable" >&2; exit 2; }
umask 077
mkdir -p "$(dirname "$RUN_DIR")"
mkdir "$RUN_DIR"
export XDG_CACHE_HOME=$ROOT/cache HF_HOME=$ROOT/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME=$ROOT/cache/torch TORCH_EXTENSIONS_DIR=$ROOT/cache/torch_extensions
export TRITON_CACHE_DIR=$ROOT/cache/triton CUDA_CACHE_PATH=$ROOT/cache/cuda
export TMPDIR=$ROOT/tmp PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
export PYTHONPATH=$suite
export VLLM_USE_V1=0 VLLM_ATTENTION_BACKEND=XFORMERS VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_GRANULEKV_ENABLE=1 VLLM_GRANULEKV_PREFIX_ENABLE=1
export VLLM_GRANULEKV_SERVICE_LIFETIME=resident VLLM_GRANULEKV_MAX_IN_FLIGHT=4
export VLLM_GRANULEKV_TIMEOUT_SECONDS=120
export VLLM_GRANULEKV_HIERARCHICAL_IO_ENABLE=1 VLLM_GRANULEKV_HIERARCHICAL_NUM_LAYERS=28
export VLLM_GRANULEKV_HIERARCHICAL_WINDOW_LAYERS=4 VLLM_GRANULEKV_HIERARCHICAL_LAYER_BARRIER=1
export VLLM_GRANULEKV_HIERARCHICAL_ROLLING_ENABLE=1
export VLLM_GRANULEKV_SPARSE_BLOCK_BUDGET=32
export VLLM_GRANULEKV_SPARSE_POLICY_MODULE=vllm.granulekv.sparse_policy.solidattention:SolidAttentionPolicy
export VLLM_GRANULEKV_SPARSE_CORRECTION_ENABLE=0
export VLLM_GRANULEKV_SPARSE_CPU_STAGING_ENABLE=1
export VLLM_GRANULEKV_HOST_BACKING_ENABLE=1 VLLM_GRANULEKV_HOST_TO_GPU_ASYNC_PREFETCH_ENABLE=1
export VLLM_GRANULEKV_SPARSE_GPU_RESIDENCY_REUSE_ENABLE=1
export VLLM_GRANULEKV_LAYER_WORKING_SET_ENABLE=1 VLLM_GRANULEKV_EVENT_FENCED_LAYER_REUSE_ENABLE=1
export VLLM_GRANULEKV_SPARSE_CPU_CACHE_BLOCKS=$((4 * ((PREFIX + SUFFIX + 33) / 16)))
args=()
sparse=0
if [[ $mode == sparse ]]; then
    sparse=1
    args=(--model "$MODEL_DIR" --prefix-tokens "$PREFIX" --suffix-tokens "$SUFFIX" --case "$scenario")
fi
export VLLM_GRANULEKV_SPARSE_CONSUMER_ENABLE=$sparse
export VLLM_GRANULEKV_SPARSE_DYNAMIC_RESTORE_ENABLE=$sparse
export VLLM_GRANULEKV_SPARSE_GPU_SELECT_ENABLE=$sparse
export VLLM_GRANULEKV_SPARSE_SELECTED_BLOCKS_ENABLE=$sparse
export VLLM_GRANULEKV_SPARSE_CPU_PREFETCH_ENABLE=$sparse
git -C "$VLLM_ROOT" rev-parse HEAD > "$RUN_DIR/vllm_commit.txt"
git -C "$GKV_ROOT" rev-parse HEAD > "$RUN_DIR/granulekv_commit.txt"
git -C "$VLLM_ROOT" diff HEAD --binary > "$RUN_DIR/source.diff"
git -C "$GKV_ROOT" diff HEAD --binary > "$RUN_DIR/granulekv_source.diff"
sha256sum "$entry" "$(dirname "$entry")/validation.py" > "$RUN_DIR/test_sources.sha256"
/usr/local/bin/granulekv-run --vllm-root "$VLLM_ROOT" --granulekv-root "$GKV_ROOT" \
    --log-dir "$RUN_DIR" -- "$PYTHON" "$entry" "${args[@]}" \
    --output "$RUN_DIR/summary.json" "$@" 2>&1 | tee "$RUN_DIR/console.log"
