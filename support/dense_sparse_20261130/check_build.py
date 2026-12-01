#!/usr/bin/env python3
"""Validate extension paths and loading; does not run inference or allocate KV."""
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import torch

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root), str(root / 'vllm/granulekv/build/torch_bridge')]
checks = {}
for name, rel in [('vllm._C', 'vllm/_C.abi3.so'),
                  ('vllm._moe_C', 'vllm/_moe_C.abi3.so'),
                  ('vllm.cumem_allocator', 'vllm/cumem_allocator.abi3.so'),
                  ('granulekv_torch_bridge', 'vllm/granulekv/build/torch_bridge/granulekv_torch_bridge.cpython-311-x86_64-linux-gnu.so')]:
    p = root / rel
    if not p.is_file() or not p.resolve().is_relative_to(root):
        raise SystemExit(f'Missing/private build required: {p}; run build_local.sh --build')
    module = importlib.import_module(name)
    assert Path(module.__file__).resolve() == p.resolve(), module.__file__
    checks[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
print(json.dumps({'commit': subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
                  'python': sys.version, 'torch': torch.__version__, 'sha256': checks,
                  'scope': 'extension import only; run numerical gates before performance tests'}, indent=2))
