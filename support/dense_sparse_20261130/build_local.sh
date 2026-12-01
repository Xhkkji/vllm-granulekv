#!/usr/bin/env bash
# Build the V100 reproduction extensions in YOUR clone, not in site-packages.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE=${1:---preflight}
case "$MODE" in --preflight|--build|--check) ;; *) echo 'Usage: bash build_local.sh [--preflight|--build|--check]'; exit 2;; esac
export PYTHON_BIN=${PYTHON_BIN:-/home/xhk/miniconda3/envs/pytorch-vllm/bin/python}
export PATH="$(dirname "$PYTHON_BIN"):${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$ROOT:$ROOT/vllm/granulekv/build/torch_bridge"
export LD_LIBRARY_PATH="$(dirname "$PYTHON_BIN")/../lib"
if [[ $MODE == --check ]]; then
    exec "$PYTHON_BIN" "$ROOT/support/dense_sparse_20261130/check_build.py"
fi
"$PYTHON_BIN" -c 'import sys,torch,transformers,packaging,setuptools; assert sys.version_info[:2] == (3,11); assert torch.__version__ == "2.6.0+cu124"; assert transformers.__version__ == "4.51.3"; print(sys.executable, torch.__version__, transformers.__version__)'
cmake --version
nvcc --version
ninja --version
if [[ $MODE == --preflight ]]; then
    echo 'Preflight passed (no compilation/import/GPU test performed). Build: bash support/dense_sparse_20261130/build_local.sh --build'
    exit 0
fi
"$PYTHON_BIN" - "$ROOT" <<'PY'
import sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
for rel in ('build','.deps','vllm/granulekv/build','vllm/_C.abi3.so','vllm/_moe_C.abi3.so','vllm/cumem_allocator.abi3.so'):
    p=root/rel
    assert p.resolve().is_relative_to(root), f'External build path: {p}'
    if p.is_dir():
        assert not any(x.is_symlink() and not x.resolve().is_relative_to(root) for x in p.rglob('*')), f'External build symlink: {p}'
PY
export TORCH_CUDA_ARCH_LIST=7.0
export MAX_JOBS=${MAX_JOBS:-2} NVCC_THREADS=${NVCC_THREADS:-1}
export CCACHE_DIR="$ROOT/build/reproduction-cache/ccache"
export SCCACHE_DIR="$ROOT/build/reproduction-cache/sccache"
export TORCH_EXTENSIONS_DIR="$ROOT/build/reproduction-cache/torch"
export TMPDIR="$ROOT/build/reproduction-tmp"
mkdir -p "$TMPDIR"
cd "$ROOT"
# Existing CMake build, restricted to extensions used by V100/XFORMERS.
# CMake may fetch its pinned source dependencies into this clone's .deps.
cmake -S . -B build/reproduction-v100 -G Ninja \
    -DVLLM_PYTHON_EXECUTABLE="$PYTHON_BIN" -DVLLM_TARGET_DEVICE=cuda \
    -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DFETCHCONTENT_BASE_DIR="$ROOT/.deps" -DNVCC_THREADS="$NVCC_THREADS"
cmake --build build/reproduction-v100 --target _C _moe_C cumem_allocator --parallel "$MAX_JOBS"
for component in _C _moe_C cumem_allocator; do
    cmake --install build/reproduction-v100 --prefix "$ROOT" --component "$component"
done
# No pip install: bridge output stays in this clone.
"$PYTHON_BIN" vllm/granulekv/native/setup.py build_ext \
    --build-lib "$ROOT/vllm/granulekv/build/torch_bridge" \
    --build-temp "$ROOT/build/reproduction-bridge"
"$PYTHON_BIN" support/dense_sparse_20261130/check_build.py > build/reproduction_build.json
cat build/reproduction_build.json
