from types import SimpleNamespace

import pytest

import vllm.engine.llm_engine as module
from vllm.core.custom_schedulers.hierarchical_io import plan


@pytest.mark.parametrize("override,regions,profiled,expected", [
    (4290, 28, 6000, 4290),
    (None, 28, 6000, 2104),
    (1000, 28, 6000, 2104),
    (16000, 8, 6000, 16000),
])
def test_working_set_preserves_explicit_batch_capacity(
        monkeypatch, override, regions, profiled, expected):
    engine, allocated = make_engine(monkeypatch, override, regions, profiled)
    engine._initialize_kv_caches()
    assert allocated == [(expected, 0)]
    assert engine.cache_config.num_gpu_blocks == expected


def make_engine(monkeypatch, override, regions, profiled):
    monkeypatch.setattr(module, "get_layer_working_set_regions", lambda: regions)
    monkeypatch.setattr(plan, "uses_bounded_gpu_slots", lambda: False)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_HIERARCHICAL_NUM_LAYERS", 28)
    allocated = []
    engine = object.__new__(module.LLMEngine)
    engine.cache_config = SimpleNamespace(num_gpu_blocks_override=override, block_size=16)
    engine.model_config = SimpleNamespace(max_model_len=32768 + 512 + 16)
    engine.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    engine.model_executor = SimpleNamespace(
        determine_num_available_blocks=lambda: (profiled, 0),
        initialize_cache=lambda gpu, cpu: allocated.append((gpu, cpu)),
        shutdown=lambda: None)
    return engine, allocated


def test_batch_capacity_cannot_exceed_profiled_memory(monkeypatch):
    engine, allocated = make_engine(monkeypatch, 16600, 28, 14000)
    with pytest.raises(ValueError, match="requested capacity"):
        engine._initialize_kv_caches()
    assert not allocated
