# SPDX-License-Identifier: Apache-2.0

"""层级 I/O plan 和父事务屏障的纯控制面测试。"""

import pytest
from dataclasses import replace

from vllm.core.block_reservation import LogicalBlockKey
from vllm.core.custom_schedulers.async_kv_transfer import (
    AsyncKVTransferEvent, AsyncKVTransferOperation, AsyncKVTransferPriority,
    AsyncKVTransferRequest, AsyncKVTransferState)
from vllm.core.custom_schedulers.hierarchical_io import (
    HierarchicalIOConfig, HierarchicalLayerBarrierConfig,
    HierarchicalRestoreController, PrefetchBlockSelectorConfig, PrefetchUnit,
    RollingPrefetchConfig, RollingPrefetchRuntime, SparseKVAccessPlan,
    SparseKVBatchLayerSelection, SparseKVLayerSelection, SharedHostKVDirectory,
    activate_layer_barrier, activate_sparse_kv_blocks,
    build_layer_restore_plan, correct_local_layer,
    get_active_layer_sequence_lengths,
    get_active_sparse_kv_blocks, get_active_sparse_kv_device_selection,
    get_active_sparse_kv_selections,
    get_layer_working_set_regions, release_local_layer,
    select_prefetch_unit_blocks,
    wait_for_local_layer)


def test_layer_restore_plan_is_contiguous_and_default_disabled():
    assert not HierarchicalIOConfig.from_env({}).enabled

    plan = build_layer_restore_plan(plan_id="restore-1",
                                    num_layers=10,
                                    window_layers=4,
                                    created_monotonic_ns=100)
    assert [unit.layer_range for unit in plan.units] == [
        (0, 4), (4, 8), (8, 10)
    ]
    assert [unit.index for unit in plan.units] == [0, 1, 2]
    assert all(unit.block_indices is None for unit in plan.units)


def test_shared_host_directory_lru_respects_owners_and_inflight_io():
    directory = SharedHostKVDirectory(1)
    first = ("prefix-a", 4)
    owner = (0, "request-a")
    slot = directory.acquire(first, owner)
    directory.begin_load(first, (0, 1))
    with pytest.raises(RuntimeError, match="no evictable slot"):
        directory.acquire(("prefix-b", 4), (0, "request-b"))
    directory.finish_load(first, (0, 1), success=True)
    directory.release_owner(owner)
    assert directory.lookup(first) == slot
    assert directory.acquire(("prefix-b", 4), (0, "request-b")) == slot
    assert directory.lookup(first) is None


def test_shared_host_directory_tracks_layer_readiness():
    directory = SharedHostKVDirectory(2)
    key = ("same-exact-prefix", 7)
    directory.acquire(key, (0, "first"))
    directory.begin_load(key, (2, 3))
    directory.finish_load(key, (2, 3), success=True)
    directory.release_owner((0, "first"))
    assert directory.ready(key, (2, 3))
    assert not directory.ready(key, (1, 2, 3))
    assert directory.lookup(("different-prefix", 7)) is None


def test_exact_restore_is_opt_in_in_hierarchical_config():
    config = HierarchicalIOConfig.from_env({
        "VLLM_GRANULEKV_HIERARCHICAL_IO_ENABLE": "1",
        "VLLM_GRANULEKV_HIERARCHICAL_NUM_LAYERS": "4",
        "VLLM_GRANULEKV_HIERARCHICAL_WINDOW_LAYERS": "2",
        "VLLM_GRANULEKV_SPARSE_EXACT_RESTORE_ENABLE": "1",
    })
    assert config.exact_restore
    assert not HierarchicalIOConfig.from_env({}).exact_restore


def test_prefetch_unit_projects_dense_and_sparse_block_sets():
    """同一个接口应同时表达 layer 全量读取和未来 sparse 子集读取。"""
    mapping = ((10, 20), (11, 21), (12, 22), (13, 23))
    logical_blocks = tuple(LogicalBlockKey(7, index) for index in range(4))

    dense = PrefetchUnit(index=0, start_layer=0, end_layer=2)
    assert select_prefetch_unit_blocks(dense, mapping,
                                       logical_blocks) == (mapping,
                                                           logical_blocks)

    sparse = PrefetchUnit(index=1,
                          start_layer=2,
                          end_layer=4,
                          block_indices=(0, 2, 3))
    selected_mapping, selected_keys = select_prefetch_unit_blocks(
        sparse, mapping, logical_blocks)
    assert selected_mapping == ((10, 20), (12, 22), (13, 23))
    assert [key.logical_index for key in selected_keys] == [0, 2, 3]


def test_prefetch_unit_rejects_ambiguous_or_invalid_block_selection():
    with pytest.raises(ValueError, match="strictly increasing"):
        PrefetchUnit(index=0,
                     start_layer=0,
                     end_layer=2,
                     block_indices=(1, 1))
    unit = PrefetchUnit(index=0,
                        start_layer=0,
                        end_layer=2,
                        block_indices=(2, ))
    # logical block 2 可能已经在 HBM，因此不出现在 SSD mapping 中是合法的；
    # 投影为空只表示当前 unit 无需为它发起物理 read。
    assert select_prefetch_unit_blocks(
        unit, ((10, 20), ), (LogicalBlockKey(7, 0), )) == ((), ())


def test_sparse_prefetch_selector_builds_profiling_only_plan():
    """selector 只改变 block 投影，不改变 layer unit 生命周期。"""
    config = PrefetchBlockSelectorConfig.from_env({
        "VLLM_GRANULEKV_PREFETCH_BLOCK_SELECTOR": "tail_n",
        "VLLM_GRANULEKV_PREFETCH_BLOCK_COUNT": "2",
    })
    plan = build_layer_restore_plan(plan_id="restore-sparse",
                                    num_layers=6,
                                    window_layers=2,
                                    block_selector=config,
                                    num_blocks=5,
                                    created_monotonic_ns=100)
    assert plan.profiling_only
    assert plan.block_selector == "tail_n"
    assert [unit.layer_range for unit in plan.units] == [
        (0, 2), (2, 4), (4, 6)
    ]
    assert [unit.block_indices for unit in plan.units] == [(3, 4)] * 3


def test_stride_prefetch_selector_is_deterministic():
    config = PrefetchBlockSelectorConfig.from_env({
        "VLLM_GRANULEKV_PREFETCH_BLOCK_SELECTOR": "stride",
        "VLLM_GRANULEKV_PREFETCH_BLOCK_STRIDE": "2",
    })
    assert config.select(5) == (0, 2, 4)


def test_sparse_access_plan_keeps_per_layer_selection_and_window_union():
    access = SparseKVAccessPlan(
        num_layers=4,
        num_blocks=8,
        block_indices_by_layer=((0, 2), (1, 2), (4, ), (4, 7)),
        source="attention-mask",
    )
    plan = build_layer_restore_plan(
        plan_id="sparse-layer-plan",
        num_layers=4,
        window_layers=2,
        access_plan=access,
        created_monotonic_ns=100,
    )
    assert plan.units[0].block_indices == (0, 1, 2)
    assert plan.consumer_blocks_for_layer(0) == (0, 2)
    assert plan.consumer_blocks_for_layer(1) == (1, 2)
    assert plan.units[1].block_indices == (4, 7)


def test_dynamic_window_union_builds_seven_four_layer_requests():
    selections = tuple((layer % 8, (layer + 1) % 8)
                       for layer in range(28))
    normalized = tuple(tuple(sorted(selection)) for selection in selections)
    access = SparseKVAccessPlan(
        num_layers=28,
        num_blocks=8,
        block_indices_by_layer=normalized,
        source="solidattention_dynamic",
    )
    plan = build_layer_restore_plan(
        plan_id="solidattention-window-union",
        num_layers=28,
        window_layers=4,
        access_plan=access,
    )

    assert plan.restore_mode == "window_union"
    assert len(plan.units) == 7
    assert all(unit.num_layers == 4 for unit in plan.units)
    assert plan.consumer_blocks_for_layer(13) == normalized[13]


def test_empty_sparse_prediction_is_not_dense_or_rejected():
    access = SparseKVAccessPlan.from_layer_selections(
        num_blocks=8,
        block_indices_by_layer=((1, ), ()),
        source="solidattention_dynamic",
    )
    plan = build_layer_restore_plan(
        plan_id="sparse-empty-layer",
        num_layers=2,
        window_layers=2,
        access_plan=access,
    )

    assert plan.units[0].block_indices == (1, )
    assert plan.consumer_blocks_for_layer(0) == (1, )
    assert plan.consumer_blocks_for_layer(1) == ()
    assert plan.units[0].block_indices is not None


def test_exact_restore_groups_only_adjacent_identical_layer_selections():
    access = SparseKVAccessPlan(
        num_layers=4,
        num_blocks=8,
        block_indices_by_layer=((0, 1), (0, 1), (0, 2), (0, 2)),
        source="solidattention_dynamic",
    )
    plan = build_layer_restore_plan(
        plan_id="solidattention-exact",
        num_layers=4,
        window_layers=3,
        access_plan=access,
        exact_grouped=True,
        created_monotonic_ns=100,
    )

    assert plan.exact_grouped
    assert plan.restore_mode == "exact_grouped"
    assert [unit.layer_range for unit in plan.units] == [(0, 2), (2, 4)]
    assert [unit.block_indices for unit in plan.units] == [(0, 1), (0, 2)]
    assert plan.units[0].consumer_blocks_by_layer == ((0, 1), (0, 1))
    assert plan.units[1].consumer_blocks_by_layer == ((0, 2), (0, 2))


def test_exact_restore_respects_window_limit_and_covers_all_layers():
    access = SparseKVAccessPlan(
        num_layers=5,
        num_blocks=4,
        block_indices_by_layer=((1, 2), ) * 5,
        source="solidattention_dynamic",
    )
    plan = build_layer_restore_plan(
        plan_id="solidattention-exact-window",
        num_layers=5,
        window_layers=2,
        access_plan=access,
        exact_grouped=True,
    )

    assert [unit.layer_range for unit in plan.units] == [(0, 2), (2, 4),
                                                          (4, 5)]
    assert plan.units[-1].block_indices == (1, 2)
    assert sum(unit.num_layers for unit in plan.units) == 5


def test_sparse_access_plan_normalizes_dynamic_policy_output():
    access = SparseKVAccessPlan.from_layer_selections(
        num_blocks=6,
        block_indices_by_layer=((4, 1, 1), (2, 5)),
        source="quest_dynamic",
    )
    assert access.block_indices_by_layer == ((1, 4), (2, 5))
    with pytest.raises(ValueError, match="outside"):
        SparseKVAccessPlan.from_layer_selections(
            num_blocks=4,
            block_indices_by_layer=((0, 4), ),
        )


def test_sparse_consumer_mode_is_explicit_and_preserves_profiling_default():
    access = SparseKVAccessPlan(
        num_layers=2,
        num_blocks=4,
        block_indices_by_layer=((0, 3), (1, 3)),
        source="quest_query_aware",
    )
    profiling = build_layer_restore_plan(
        plan_id="sparse-profiling",
        num_layers=2,
        window_layers=1,
        access_plan=access,
    )
    assert profiling.profiling_only
    assert not profiling.consumer_enabled

    consumer = build_layer_restore_plan(
        plan_id="sparse-consumer",
        num_layers=2,
        window_layers=1,
        access_plan=access,
        consumer_enabled=True,
    )
    assert consumer.profiling_only
    assert consumer.consumer_enabled

    dense_consumer = build_layer_restore_plan(
        plan_id="dense-warmup-consumer",
        num_layers=2,
        window_layers=1,
        consumer_enabled=True,
    )
    assert dense_consumer.consumer_enabled
    assert not dense_consumer.profiling_only


def test_sparse_mapping_projects_logical_indices_not_mapping_offsets():
    mapping = ((101, 201), (103, 203))
    logical_blocks = tuple(LogicalBlockKey(7, index) for index in (1, 3))
    unit = PrefetchUnit(index=0,
                        start_layer=0,
                        end_layer=2,
                        block_indices=(0, 3))
    selected_mapping, selected_keys = select_prefetch_unit_blocks(
        unit, mapping, logical_blocks)
    assert selected_mapping == ((103, 203), )
    assert [key.logical_index for key in selected_keys] == [3]


def test_rolling_config_is_explicit_and_validated():
    config = RollingPrefetchConfig.from_env({
        "VLLM_GRANULEKV_HIERARCHICAL_ROLLING_ENABLE": "1",
        "VLLM_GRANULEKV_HIERARCHICAL_LEAD_WINDOWS": "2",
        "VLLM_GRANULEKV_HIERARCHICAL_MAX_LEAD_WINDOWS": "3",
        "VLLM_GRANULEKV_HIERARCHICAL_TARGET_SLACK_MS": "0.5",
    })
    assert config.enabled
    assert config.initial_units == 2
    assert config.max_lead_units == 3


def test_layer_working_set_regions_cover_current_and_max_lead_windows():
    values = {
        "VLLM_GRANULEKV_LAYER_WORKING_SET_ENABLE": "1",
        "VLLM_GRANULEKV_HIERARCHICAL_IO_ENABLE": "1",
        "VLLM_GRANULEKV_HIERARCHICAL_LAYER_BARRIER": "1",
        "VLLM_GRANULEKV_HIERARCHICAL_ROLLING_ENABLE": "1",
        "VLLM_GRANULEKV_HIERARCHICAL_NUM_LAYERS": "28",
        "VLLM_GRANULEKV_HIERARCHICAL_WINDOW_LAYERS": "2",
        "VLLM_GRANULEKV_HIERARCHICAL_LEAD_WINDOWS": "1",
        "VLLM_GRANULEKV_HIERARCHICAL_MAX_LEAD_WINDOWS": "2",
    }
    assert get_layer_working_set_regions(values) == 6
    assert RollingPrefetchConfig.from_env(values).working_set_enabled
    values["VLLM_GRANULEKV_HOST_BACKING_ENABLE"] = "1"
    assert get_layer_working_set_regions(values) == 28
    values["VLLM_GRANULEKV_HIERARCHICAL_WINDOW_LAYERS"] = "4"
    values["VLLM_GRANULEKV_HIERARCHICAL_MAX_LEAD_WINDOWS"] = "1"
    assert get_layer_working_set_regions(values) == 28
    values["VLLM_GRANULEKV_HOST_BACKING_ENABLE"] = "0"
    values["VLLM_GRANULEKV_SPARSE_CPU_STAGING_ENABLE"] = "1"
    assert get_layer_working_set_regions(values) == 8


def test_layer_barrier_reports_consumption_after_wait():
    events = []
    with activate_layer_barrier(
            lambda engine, request_ids, layer: events.append(
                ("wait", engine, tuple(request_ids), layer)),
            virtual_engine=0,
            request_ids=("request-0", ),
            release_callback=lambda engine, request_ids, layer: events.append(
                ("release", engine, tuple(request_ids), layer))):
        wait_for_local_layer(3)
        release_local_layer(3)
    assert [event[0] for event in events] == ["wait", "release"]


def test_layer_barrier_correction_replaces_active_working_set():
    with activate_layer_barrier(
            lambda *_args: (0, 2),
            virtual_engine=0,
            request_ids=("request-0", ),
            correction_callback=lambda _engine, _requests, layer, _query:
            (1, layer)):
        with activate_sparse_kv_blocks((0, 2)):
            assert correct_local_layer(3, object()) == (1, 3)
            assert get_active_sparse_kv_blocks() == (1, 3)


def test_layer_barrier_exposes_and_clears_device_selection():
    device_selection = object()
    assert get_active_sparse_kv_device_selection() is None
    with activate_layer_barrier(
            lambda *_args: (0, 2),
            virtual_engine=0,
            request_ids=("request-0", ),
            correction_callback=lambda *_args: SparseKVLayerSelection(
                (1, 3), device_selection, True)):
        with activate_sparse_kv_blocks((0, 2)):
            assert correct_local_layer(3, object()) == (1, 3)
            assert get_active_sparse_kv_device_selection() is device_selection
    assert get_active_sparse_kv_device_selection() is None


def test_layer_barrier_keeps_per_request_sparse_selections_isolated():
    batch = SparseKVBatchLayerSelection({
        "request-a": (1, 4),
        "request-b": (2, 7),
    })
    with activate_sparse_kv_blocks(batch):
        assert get_active_sparse_kv_blocks() is None
        assert get_active_sparse_kv_selections() == batch.by_request
    assert get_active_sparse_kv_selections() is None


def test_layer_physical_mapping_is_scoped_and_replaced():
    from vllm.core.custom_schedulers.hierarchical_io.barrier import get_active_sparse_kv_mapping
    table, slots = object(), object()
    selections = iter([SparseKVLayerSelection((1,), None, True, table, slots),
                       (2,)])
    with activate_layer_barrier(
            lambda *_args: (), virtual_engine=0, request_ids=("r",),
            correction_callback=lambda *_args: next(selections)):
        with activate_sparse_kv_blocks(()):
            correct_local_layer(0, object())
            assert get_active_sparse_kv_mapping() == (table, slots)
            correct_local_layer(1, object())
            assert get_active_sparse_kv_mapping() is None
    assert get_active_sparse_kv_mapping() is None


def _prefetch_request(index: int, *, activate: bool) -> AsyncKVTransferRequest:
    return AsyncKVTransferRequest(
        request_id=f"unit-{index}",
        seq_group_id="seq-0",
        reservation_id="plan-0",
        operation=AsyncKVTransferOperation.READ,
        block_mapping=((10, 20), ),
        logical_blocks=(),
        priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(index * 2, (index + 1) * 2),
        prefetch_plan_id="plan-0",
        prefetch_unit_index=index,
        activate_on_submit=activate,
    )


def _sparse_prefetch_request() -> AsyncKVTransferRequest:
    return AsyncKVTransferRequest(
        request_id="sparse-unit-0",
        seq_group_id="seq-sparse",
        reservation_id="plan-sparse",
        operation=AsyncKVTransferOperation.READ,
        block_mapping=((10, 20), ),
        logical_blocks=(LogicalBlockKey(9, 3), ),
        priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(0, 2),
        prefetch_plan_id="plan-sparse",
        prefetch_unit_index=0,
        consumer_block_indices=(0, 3),
        consumer_blocks_by_layer=((0, ), (3, )),
    )


def test_mixed_gpu_ready_unblocks_consumer_without_finishing_cpu():
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig(enabled=True))
    request = replace(_sparse_prefetch_request(), destination="mixed",
                      host_block_mapping=((11, 1),))
    pending = AsyncKVTransferEvent(request.request_id, AsyncKVTransferState.PENDING)
    runtime.submit_or_stage(0, request, (), lambda *args: pending)
    calls = []
    mark_ready = runtime.residency.mark_ready
    runtime.residency.mark_ready = lambda rid: (calls.append(rid), mark_ready(rid))
    partial = replace(pending, gpu_ready=True)
    runtime.wait_ready(0, (request.seq_group_id,), 0, lambda *args: pending,
                       lambda _: partial, available_slots=lambda: 1)
    unit = runtime._plans[0, request.prefetch_plan_id].units[0, "mixed"]
    assert unit.gpu_ready and unit.terminal is None and unit.active
    runtime.complete_request(0, partial)
    assert calls == [request.request_id]
    runtime.complete_request(0, replace(partial, state=AsyncKVTransferState.READY,
                                       host_ready=True))
    assert unit.terminal.state == AsyncKVTransferState.READY
    assert calls == [request.request_id]


def test_mixed_partial_admission_does_not_allow_parent_release():
    controller = HierarchicalRestoreController()
    plan = build_layer_restore_plan(plan_id="mixed", num_layers=6, window_layers=4)
    controller.register(plan, (("a", 0), ("b", 1)))
    progress = controller.mark_gpu_ready("a")
    assert progress.first_unit_became_ready and not progress.all_terminal
    assert not controller.mark_gpu_ready("a").first_unit_became_ready
    with pytest.raises(RuntimeError, match="active"):
        controller.release("mixed")
    controller.cancel_plan("mixed")
    controller.mark_ready("b")
    progress = controller.mark_error("a")
    assert progress.cancelled and progress.failed and progress.all_terminal
    assert controller.release("mixed") == plan


def _correction_prefetch_request(layer_index: int,
                                 *, first: bool) -> AsyncKVTransferRequest:
    return AsyncKVTransferRequest(
        request_id=f"correction-unit-{layer_index}",
        seq_group_id="seq-correction",
        reservation_id="reservation-correction",
        operation=AsyncKVTransferOperation.READ,
        block_mapping=((10, 20), ),
        logical_blocks=(LogicalBlockKey(11, 0), ),
        priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(layer_index, layer_index + 1),
        prefetch_plan_id="plan-correction",
        prefetch_unit_index=layer_index,
        consumer_block_indices=(0, 3),
        consumer_blocks_by_layer=((0, 3), ),
        consumer_num_blocks=5,
        consumer_local_block_start=4,
        correction_block_mapping=(
            ((10, 20), (11, 21), (12, 22)) if first else None),
        correction_logical_blocks=(
            tuple(LogicalBlockKey(11, index) for index in range(3))
            if first else None),
        activate_on_submit=first,
    )


def test_rolling_runtime_activates_future_unit_from_model_progress():
    runtime = RollingPrefetchRuntime(
        RollingPrefetchConfig(enabled=True,
                              lead_units=1,
                              max_lead_units=1))
    activated = []
    ready = set()

    def submit(request, mapping):
        activated.append((request.request_id, mapping))
        return AsyncKVTransferEvent(request.request_id,
                                    AsyncKVTransferState.PENDING)

    def poll(request):
        state = (AsyncKVTransferState.READY
                 if request.request_id in ready else
                 AsyncKVTransferState.PENDING)
        return AsyncKVTransferEvent(request.request_id, state)

    assert runtime.submit_or_stage(0, _prefetch_request(0, activate=True),
                                   "mapping-0", submit)[0].state == (
                                       AsyncKVTransferState.PENDING)
    assert not runtime.submit_or_stage(0,
                                       _prefetch_request(1, activate=False),
                                       "mapping-1", submit)
    assert activated == [("unit-0", "mapping-0")]

    ready.update(("unit-0", "unit-1"))
    runtime.wait_ready(0, ("seq-0", ), 0, submit, poll, available_slots=lambda: 2)
    assert activated == [("unit-0", "mapping-0"),
                         ("unit-1", "mapping-1")]
    events = runtime.poll_units(0, poll, submit, lambda: 2)
    assert [(event.request_id, event.state) for event in events] == [
        ("unit-1", AsyncKVTransferState.PENDING),
        ("unit-0", AsyncKVTransferState.READY),
        ("unit-1", AsyncKVTransferState.READY),
    ]
    traces = runtime.pop_traces()
    assert {(trace.phase, trace.unit_index) for trace in traces} >= {
        ("activated", 0),
        ("activated", 1),
        ("physical_ready", 0),
        ("physical_ready", 1),
        ("barrier_ready", 0),
    }


def test_empty_sparse_unit_reaches_ready_without_backend_submit():
    from dataclasses import replace

    runtime = RollingPrefetchRuntime(RollingPrefetchConfig())
    request = replace(
        _correction_prefetch_request(0, first=True),
        request_id="empty-sparse-unit",
        block_mapping=(),
        logical_blocks=(),
        consumer_block_indices=(),
        consumer_blocks_by_layer=((),),
    )

    events = runtime.submit_or_stage(
        0, request, "empty-mapping",
        lambda *_args: pytest.fail("empty sparse unit submitted to backend"))

    assert events[0].state == AsyncKVTransferState.READY
    assert runtime.require_resident_layer((request.seq_group_id, ), 0) == ()
    state = runtime.prediction_state((request.seq_group_id, ), 0)
    assert state.predicted_prefix_blocks == ()
    correction = runtime.residency.project_correction(state, 0, (1, ))
    assert correction.block_mapping == ((11, 21), )


def test_window_host_completion_does_not_publish_gpu_or_delay_admission():
    from dataclasses import replace
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig(
        enabled=True, lead_units=1, max_lead_units=1))
    gpu = _correction_prefetch_request(0, first=True)
    host = replace(gpu, request_id="host-0", destination="host",
                   correction_block_mapping=None, correction_logical_blocks=None,
                   consumer_block_indices=None, consumer_blocks_by_layer=None,
                   consumer_num_blocks=None, consumer_local_block_start=None)
    future = replace(_correction_prefetch_request(1, first=False),
                     destination="host")
    submitted = []
    def submit(request, mapping):
        submitted.append(request.request_id)
        return AsyncKVTransferEvent(request.request_id, AsyncKVTransferState.PENDING)
    def poll(request):
        assert request.request_id == gpu.request_id
        return AsyncKVTransferEvent(request.request_id, AsyncKVTransferState.READY)
    runtime.submit_or_stage(0, gpu, (), submit)
    runtime.submit_or_stage(0, host, (), submit)
    runtime.submit_or_stage(0, future, (), submit)
    runtime.complete_request(0, AsyncKVTransferEvent(
        gpu.request_id, AsyncKVTransferState.READY))
    runtime.wait_ready(0, (gpu.seq_group_id,), 0, submit, poll,
                       available_slots=lambda: 0)
    assert submitted == [gpu.request_id, host.request_id]
    assert runtime.prediction_state((gpu.seq_group_id,), 1).resident_prefix_blocks == (3,)
    runtime.poll_units(0, lambda r: AsyncKVTransferEvent(
        r.request_id, AsyncKVTransferState.PENDING), submit, lambda: 1)
    assert submitted[-1] == future.request_id
    done = AsyncKVTransferEvent(future.request_id, AsyncKVTransferState.READY)
    runtime.complete_request(0, done)
    runtime.complete_request(0, done)
    events = runtime.poll_units(0, lambda r: AsyncKVTransferEvent(
        r.request_id, AsyncKVTransferState.PENDING), submit, lambda: 0)
    assert sum(event.request_id == future.request_id for event in events) == 1
    assert runtime.prediction_state((gpu.seq_group_id,), 1).resident_prefix_blocks == (3,)
    assert runtime._plans  # The first host member is still in flight.
    runtime.complete_request(0, AsyncKVTransferEvent(host.request_id, AsyncKVTransferState.READY))
    runtime.poll_units(0, poll, submit, lambda: 1)
    assert not runtime._plans


def test_parent_waits_first_window_host_member_even_if_gpu_is_ready():
    config = HierarchicalIOConfig(enabled=True, num_layers=4, window_layers=2)
    plan = config.build_plan("members", num_blocks=2)
    controller = HierarchicalRestoreController()
    controller.register(plan, [("gpu0", 0), ("host0", 0), ("host1", 1)])
    assert controller.mark_ready("gpu0").first_unit_became_ready
    assert not controller.mark_ready("host1").all_terminal
    with pytest.raises(RuntimeError, match="active"):
        controller.release(plan.plan_id)
    progress = controller.mark_ready("host0")
    assert progress.all_ready and not progress.first_unit_became_ready
    controller.release(plan.plan_id)


def test_failed_window_stops_activation_and_unsubmitted_members_can_be_discarded():
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig(enabled=True))
    first = _prefetch_request(0, activate=True)
    future = _prefetch_request(1, activate=False)
    submitted = []

    def submit(request, mapping):
        submitted.append(request.request_id)
        return AsyncKVTransferEvent(request.request_id, AsyncKVTransferState.PENDING)

    def fail(request):
        return AsyncKVTransferEvent(request.request_id, AsyncKVTransferState.ERROR,
                                    "window read failed")

    runtime.submit_or_stage(0, first, first.block_mapping, submit)
    runtime.submit_or_stage(0, future, future.block_mapping, submit)
    runtime.poll_units(0, fail, submit, lambda: 4)
    assert submitted == [first.request_id]
    with pytest.raises(RuntimeError, match="window failed"):
        runtime.wait_ready(0, (first.seq_group_id,), 2, submit, fail,
                           available_slots=lambda: 4)
    runtime.discard_units(0, (future.request_id,))
    runtime.poll_units(0, fail, submit, lambda: 4)
    assert not runtime._plans


def test_working_set_unit_is_rejected_after_consumption():
    runtime = RollingPrefetchRuntime(
        RollingPrefetchConfig(enabled=True,
                              lead_units=0,
                              max_lead_units=0,
                              working_set_enabled=True))
    request = _prefetch_request(0, activate=True)

    def ready(current, *_args):
        return AsyncKVTransferEvent(current.request_id,
                                    AsyncKVTransferState.READY)

    runtime.submit_or_stage(0, request, "mapping", ready)
    runtime.wait_ready(0, ("seq-0", ), 0, ready, ready, available_slots=lambda: 1)
    runtime.release_layer(0, ("seq-0", ), 1)
    with pytest.raises(RuntimeError, match="already evicted"):
        runtime.wait_ready(0, ("seq-0", ), 0, ready, ready, available_slots=lambda: 1)


def test_sparse_residency_is_checked_before_layer_consumption():
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig())
    request = _sparse_prefetch_request()

    runtime.submit_or_stage(
        0, request, "mapping",
        lambda _request, *_args: AsyncKVTransferEvent(
            request.request_id, AsyncKVTransferState.PENDING))
    with pytest.raises(RuntimeError, match="not ready"):
        runtime.require_resident_layer(("seq-sparse", ), 0)

    runtime.wait_ready(
        0,
        ("seq-sparse", ),
        0,
        lambda _request, *_args: AsyncKVTransferEvent(
            request.request_id, AsyncKVTransferState.PENDING),
        lambda _request: AsyncKVTransferEvent(
            request.request_id, AsyncKVTransferState.READY),
        available_slots=lambda: 1,
    )
    assert runtime.require_resident_layer(("seq-sparse", ), 0) == (0, )
    assert runtime.require_resident_layer(("seq-sparse", ), 1) == (3, )
    runtime.forget_seq_groups(("seq-sparse", ))
    # request 完成后目录被清理；无匹配 plan 时自然退化为 dense/no-op。
    assert runtime.require_resident_layer(("seq-sparse", ), 0) is None


def test_sparse_residency_does_not_expand_selected_unit_to_all_blocks():
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig())
    request = AsyncKVTransferRequest(
        request_id="sparse-subset",
        seq_group_id="seq-subset",
        reservation_id="plan-subset",
        operation=AsyncKVTransferOperation.READ,
        block_mapping=((10, 20), ),
        logical_blocks=(LogicalBlockKey(4, 1), ),
        priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(0, 1),
        prefetch_plan_id="plan-subset",
        prefetch_unit_index=0,
        consumer_block_indices=(1, ),
        consumer_blocks_by_layer=((1, ), ),
        consumer_num_blocks=4,
    )

    runtime.submit_or_stage(
        0, request, "mapping",
        lambda _request, *_args: AsyncKVTransferEvent(
            request.request_id, AsyncKVTransferState.PENDING))
    runtime.wait_ready(
        0,
        ("seq-subset", ),
        0,
        lambda _request, *_args: AsyncKVTransferEvent(
            request.request_id, AsyncKVTransferState.PENDING),
        lambda _request: AsyncKVTransferEvent(
            request.request_id, AsyncKVTransferState.READY),
        available_slots=lambda: 1,
    )
    assert runtime.require_resident_layer(("seq-subset", ), 0) == (1, )


def test_sparse_residency_miss_is_reported_separately_from_prediction():
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig())
    request = _sparse_prefetch_request()
    runtime.submit_or_stage(
        0, request, "mapping",
        lambda _request, *_args: AsyncKVTransferEvent(
            request.request_id, AsyncKVTransferState.PENDING))
    runtime.wait_ready(
        0,
        ("seq-sparse", ),
        0,
        lambda _request, *_args: AsyncKVTransferEvent(
            request.request_id, AsyncKVTransferState.PENDING),
        lambda _request: AsyncKVTransferEvent(
            request.request_id, AsyncKVTransferState.READY),
        available_slots=lambda: 1,
    )
    runtime.residency.evict_unit(request.request_id)
    with pytest.raises(RuntimeError, match="evicted"):
        runtime.require_resident_layer(("seq-sparse", ), 0)
    assert runtime.residency_stats() == {
        "residency_miss": 1,
        "residency_miss_blocks": 2,
    }


def test_prediction_feedback_updates_existing_plan_without_publishing_residency():
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig())
    request = _correction_prefetch_request(0, first=True)
    runtime.submit_or_stage(
        0, request, request.block_mapping,
        lambda current, _mapping: AsyncKVTransferEvent(
            current.request_id, AsyncKVTransferState.PENDING))
    before = runtime.prediction_state(("seq-correction",), 0)
    runtime.residency.update_prediction("seq-correction", 4, ((1, 2), (0,)))
    after = runtime.prediction_state(("seq-correction",), 0)
    assert after.predicted_prefix_blocks == (1, 2)
    assert after.resident_prefix_blocks == before.resident_prefix_blocks
    with pytest.raises(RuntimeError, match="immutable prefix"):
        runtime.residency.update_prediction("seq-correction", 5, ((1,), (0,)))
    with pytest.raises(RuntimeError, match="outside prefix"):
        runtime.residency.update_prediction("seq-correction", 4, ((4,), (0,)))
    runtime.forget_seq_groups(("seq-correction",))
    assert runtime.prediction_state(("seq-correction",), 0) is None


def test_single_layer_correction_updates_only_current_layer():
    runtime = RollingPrefetchRuntime(
        RollingPrefetchConfig(lead_units=0, max_lead_units=0))
    first = _correction_prefetch_request(0, first=True)
    second = _correction_prefetch_request(1, first=False)

    def pending(request, _mapping):
        return AsyncKVTransferEvent(request.request_id,
                                    AsyncKVTransferState.PENDING)

    def ready(request):
        return AsyncKVTransferEvent(request.request_id,
                                    AsyncKVTransferState.READY)

    runtime.submit_or_stage(0, first, first.block_mapping, pending)
    runtime.submit_or_stage(0, second, second.block_mapping, pending)
    assert runtime.prediction_restore_stats() == {
        "prediction_restore_requests": 2,
        "prediction_restore_blocks": 2,
        "prediction_restore_fragments": 4,
    }
    runtime.wait_ready(0, ("seq-correction", ), 0, pending, ready,
                       available_slots=lambda: 2)
    state = runtime.prediction_state(("seq-correction", ), 0)
    assert state is not None
    assert state.predicted_prefix_blocks == (0, 3)
    assert state.resident_prefix_blocks == (0, 3)

    submitted = []

    def correction_submit(request, mapping):
        submitted.append((request, mapping))
        return AsyncKVTransferEvent(request.request_id,
                                    AsyncKVTransferState.PENDING)

    result = runtime.correct_layer(
        0,
        state,
        0,
        (1, ),
        tuple,
        correction_submit,
        ready,
        available_slots=lambda: 2,
        timeout_seconds=1.0,
    )
    assert result.block_count == 1
    request, mapping = submitted[0]
    assert request.layer_range == (0, 1)
    assert mapping == ((11, 21), )
    assert [key.logical_index for key in request.logical_blocks] == [1]
    layer_zero = runtime.prediction_state(("seq-correction", ), 0)
    layer_one = runtime.prediction_state(("seq-correction", ), 1)
    assert layer_zero is not None and layer_one is not None
    assert layer_zero.resident_prefix_blocks == (0, 1, 3)
    assert layer_one.resident_prefix_blocks == (3, )


def test_single_layer_correction_error_does_not_publish_residency():
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig())
    request = _correction_prefetch_request(0, first=True)
    runtime.submit_or_stage(
        0, request, request.block_mapping,
        lambda current, _mapping: AsyncKVTransferEvent(
            current.request_id, AsyncKVTransferState.READY))
    state = runtime.prediction_state(("seq-correction", ), 0)
    assert state is not None
    with pytest.raises(RuntimeError, match="correction failed"):
        runtime.correct_layer(
            0,
            state,
            0,
            (1, ),
            tuple,
            lambda current, _mapping: AsyncKVTransferEvent(
                current.request_id, AsyncKVTransferState.ERROR, "io error"),
            lambda current: AsyncKVTransferEvent(
                current.request_id, AsyncKVTransferState.ERROR, "io error"),
            available_slots=lambda: 1,
            timeout_seconds=1.0,
        )
    after = runtime.prediction_state(("seq-correction", ), 0)
    assert after is not None
    assert after.resident_prefix_blocks == (0, 3)


def test_single_layer_correction_accepts_immediate_ready():
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig())
    request = _correction_prefetch_request(0, first=True)
    immediate = lambda current, *_args: AsyncKVTransferEvent(
        current.request_id, AsyncKVTransferState.READY)
    runtime.submit_or_stage(0, request, request.block_mapping, immediate)
    state = runtime.prediction_state(("seq-correction", ), 0)
    assert state is not None
    result = runtime.correct_layer(
        0, state, 0, (2, ), tuple, immediate, immediate,
        available_slots=lambda: 1, timeout_seconds=1.0)
    assert result.block_count == 1
    after = runtime.prediction_state(("seq-correction", ), 0)
    assert after is not None
    assert after.resident_prefix_blocks == (0, 2, 3)


def test_single_layer_correction_timeout_keeps_block_nonresident():
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig())
    request = _correction_prefetch_request(0, first=True)
    immediate = lambda current, *_args: AsyncKVTransferEvent(
        current.request_id, AsyncKVTransferState.READY)
    runtime.submit_or_stage(0, request, request.block_mapping, immediate)
    state = runtime.prediction_state(("seq-correction", ), 0)
    assert state is not None
    pending = lambda current, *_args: AsyncKVTransferEvent(
        current.request_id, AsyncKVTransferState.PENDING)
    cancelled = []
    with pytest.raises(TimeoutError, match="timed out"):
        runtime.correct_layer(
            0, state, 0, (2, ), tuple, pending, pending,
            lambda current: cancelled.append(current.request_id),
            available_slots=lambda: 1, timeout_seconds=0.001, sleep_seconds=0.0001)
    assert len(cancelled) == 1
    after = runtime.prediction_state(("seq-correction", ), 0)
    assert after is not None
    assert after.resident_prefix_blocks == (0, 3)


def test_sparse_residency_adds_live_suffix_blocks_from_current_length():
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig())
    prefix_blocks = tuple(range(16))
    request = AsyncKVTransferRequest(
        request_id="sparse-suffix",
        seq_group_id="seq-suffix",
        reservation_id="plan-suffix",
        operation=AsyncKVTransferOperation.READ,
        block_mapping=tuple((index, index + 100) for index in prefix_blocks),
        logical_blocks=tuple(LogicalBlockKey(4, index)
                             for index in prefix_blocks),
        priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(0, 1),
        prefetch_plan_id="plan-suffix",
        prefetch_unit_index=0,
        consumer_block_indices=prefix_blocks,
        consumer_blocks_by_layer=(prefix_blocks, ),
        consumer_num_blocks=18,
        consumer_local_block_start=16,
    )

    runtime.submit_or_stage(
        0, request, "mapping",
        lambda _request, *_args: AsyncKVTransferEvent(
            request.request_id, AsyncKVTransferState.PENDING))
    runtime.wait_ready(
        0,
        ("seq-suffix", ),
        0,
        lambda _request, *_args: AsyncKVTransferEvent(
            request.request_id, AsyncKVTransferState.PENDING),
        lambda _request: AsyncKVTransferEvent(
            request.request_id, AsyncKVTransferState.READY),
        available_slots=lambda: 1,
    )

    assert runtime.require_resident_layer(
        ("seq-suffix", ), 0, {"seq-suffix": 288}, 16) == tuple(range(18))


def test_first_window_admission_is_separate_from_full_restore():
    plan = build_layer_restore_plan(plan_id="restore-2",
                                    num_layers=8,
                                    window_layers=2,
                                    created_monotonic_ns=100)
    controller = HierarchicalRestoreController()
    controller.register(plan, [(f"w{i}", i) for i in range(4)])

    # 后续 window 可以乱序完成，但不能冒充 first-window-ready admission。
    progress = controller.mark_ready("w2", now_monotonic_ns=150)
    assert not progress.first_unit_ready
    assert not progress.all_terminal

    progress = controller.mark_ready("w0", now_monotonic_ns=200)
    assert progress.first_unit_became_ready
    assert progress.first_unit_ready
    assert progress.first_unit_ready_monotonic_ns == 200
    assert not progress.all_terminal

    controller.mark_ready("w1", now_monotonic_ns=250)
    progress = controller.mark_ready("w3", now_monotonic_ns=300)
    assert progress.all_terminal
    assert progress.all_ready
    assert controller.release(plan.plan_id) == plan


def test_window_error_prevents_parent_publish_until_all_terminal():
    plan = build_layer_restore_plan(plan_id="restore-3",
                                    num_layers=4,
                                    window_layers=2)
    controller = HierarchicalRestoreController()
    controller.register(plan, [("w0", 0), ("w1", 1)])

    failed = controller.mark_error("w1")
    assert failed.failed
    assert not failed.all_terminal
    ready = controller.mark_ready("w0")
    assert ready.all_terminal
    assert not ready.all_ready
    assert ready.failed
    controller.release(plan.plan_id)


def test_layer_barrier_is_forward_scoped_and_default_disabled():
    assert not HierarchicalLayerBarrierConfig.from_env({}).enabled
    assert HierarchicalLayerBarrierConfig.from_env({
        "VLLM_GRANULEKV_HIERARCHICAL_LAYER_BARRIER": "1"
    }).enabled

    observed = []
    with activate_layer_barrier(
            lambda virtual_engine, request_ids, layer: observed.append(
                (virtual_engine, tuple(request_ids), layer)),
            virtual_engine=3,
            request_ids=("request-a", "request-b"),
            sequence_lengths_by_request={"request-a": 272},
            block_size=16):
        wait_for_local_layer(5)
        assert get_active_layer_sequence_lengths() == {"request-a": 272}

    # context 退出后模型层调用必须自然退化为 no-op，避免状态泄漏到下一 batch。
    wait_for_local_layer(6)
    assert observed == [(3, ("request-a", "request-b"), 5)]


def test_sparse_consumer_blocks_are_forward_scoped():
    assert get_active_sparse_kv_blocks() is None
    with activate_sparse_kv_blocks((1, 4, 7)):
        assert get_active_sparse_kv_blocks() == (1, 4, 7)
    assert get_active_sparse_kv_blocks() is None


def test_prediction_catalog_is_read_only_and_not_expanded():
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig())
    request = _correction_prefetch_request(0, first=True)
    runtime.submit_or_stage(
        0, request, request.block_mapping,
        lambda current, mapping: AsyncKVTransferEvent(
            current.request_id, AsyncKVTransferState.PENDING))
    plan = runtime.residency._correction_plans[request.prefetch_plan_id]

    class LookupOnly(dict):
        def __iter__(self):
            pytest.fail('prediction must not iterate the full catalog')

        def __contains__(self, key):
            pytest.fail('prediction must not enumerate the prefix index space')

    plan.catalog = LookupOnly(plan.catalog)
    plan.num_prefix_blocks = 8192
    before = runtime.prediction_state(('seq-correction',), 0)
    assert len(before.correction_catalog) == len(plan.catalog)
    logical, value = next(iter(dict.items(plan.catalog)))
    assert before.correction_catalog[logical] is value
    with pytest.raises(TypeError):
        before.correction_catalog[logical] = value
    plan.catalog[8191] = ((700, 800), LogicalBlockKey(0, 8191))
    after = runtime.prediction_state(('seq-correction',), 0)
    assert before.correction_catalog[8191] == after.correction_catalog[8191]
    assert before.resident_prefix_blocks == after.resident_prefix_blocks


@pytest.mark.parametrize("count", [2048, 8192])
def test_host_initial_allocation_has_linear_slot_work(count):
    class CountedSlots(dict):
        probes = 0
        writes = 0

        def __contains__(self, key):
            self.probes += 1
            return super().__contains__(key)

        def __setitem__(self, key, value):
            self.writes += 1
            return super().__setitem__(key, value)

    directory = SharedHostKVDirectory(count)
    directory._slots = CountedSlots()
    owner = (0, "first")
    for block in range(count):
        assert directory.acquire(("prefix", block), owner) == block
    assert directory._slots.probes <= count
    assert directory._slots.writes == count
    with pytest.raises(RuntimeError, match="no evictable slot"):
        directory.acquire(("new", 0), (0, "next"))
    directory.release_owner(owner)
    directory.begin_load(("prefix", 0), (0,))
    directory.begin_use(("prefix", 1))
    assert directory.acquire(("new", 0), (0, "next")) == 2
    directory.finish_load(("prefix", 0), (0,), success=True)
    directory.finish_use(("prefix", 1))
    assert set(directory._slots) == set(range(count))
    assert directory.acquire(("prefix", 0), (0, "shared")) == 0


@pytest.mark.parametrize('capacity', [1, 2])
def test_layer_corrections_submit_before_waiting_and_preserve_order(capacity):
    from dataclasses import replace
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig())
    states = []
    for rid in ('a', 'b'):
        request = replace(_correction_prefetch_request(0, first=True),
                          request_id=rid, seq_group_id=rid,
                          reservation_id=rid, prefetch_plan_id=rid)
        runtime.submit_or_stage(0, request, request.block_mapping,
            lambda current, _: AsyncKVTransferEvent(current.request_id, AsyncKVTransferState.READY))
        states.append(runtime.prediction_state((rid,), 0))
    active, actions = set(), []
    def submit(request, mapping):
        actions.append(('submit', request.seq_group_id))
        active.add(request.request_id)
        return AsyncKVTransferEvent(request.request_id, AsyncKVTransferState.PENDING)
    def poll(request):
        actions.append(('poll', request.seq_group_id))
        active.remove(request.request_id)
        return AsyncKVTransferEvent(request.request_id, AsyncKVTransferState.READY)
    results = runtime.correct_layers(0, [(state, (1,)) for state in states],
        0, tuple, submit, poll, available_slots=lambda: capacity-len(active),
        timeout_seconds=1., poll_correction_only=True,
        progress_sources=lambda: actions.append(('host', None)))
    assert [r.block_count for r in results] == [1, 1]
    assert [r.request_id.split('-')[0] for r in results] == ['a', 'b']
    if capacity == 2:
        assert actions[:3] == [('submit', 'a'), ('submit', 'b'), ('host', None)]
    else:
        assert actions.index(('poll', 'a')) < actions.index(('submit', 'b'))
    assert all(runtime.prediction_state((rid,), 0).resident_prefix_blocks == (0, 1, 3)
               for rid in ('a', 'b'))


@pytest.mark.parametrize("ready", [False, True])
def test_dense_batch_keeps_full_attention_without_sparse_metadata(ready):
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig())
    for index, rid in enumerate(("a", "b")):
        request = replace(_prefetch_request(0, activate=True),
                          request_id=f"dense-{index}", seq_group_id=rid,
                          reservation_id=f"plan-{index}", prefetch_plan_id=f"plan-{index}",
                          consumer_num_blocks=1)
        runtime.submit_or_stage(0, request, "mapping", lambda req, *_: AsyncKVTransferEvent(
            req.request_id, AsyncKVTransferState.READY if ready else AsyncKVTransferState.PENDING))
    if ready:
        assert runtime.require_resident_layer(("a", "b"), 0) is None
    else:
        with pytest.raises(RuntimeError, match="not ready"):
            runtime.require_resident_layer(("a", "b"), 0)


def test_mixed_dense_sparse_batch_keeps_sparse_selection():
    runtime = RollingPrefetchRuntime(RollingPrefetchConfig())
    for request in (_prefetch_request(0, activate=True), _sparse_prefetch_request()):
        runtime.submit_or_stage(0, request, "mapping", lambda req, *_: AsyncKVTransferEvent(
            req.request_id, AsyncKVTransferState.READY))
    assert runtime.require_resident_layer(("seq-0", "seq-sparse"), 0) == {
        "seq-0": None, "seq-sparse": (0,)}
