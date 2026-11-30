# SPDX-License-Identifier: Apache-2.0
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

import vllm.worker.worker as module
from vllm.worker.worker import Worker
from vllm.worker.cache_engine import CacheEngine
from vllm.core.custom_schedulers.async_kv_transfer import (
    AsyncKVTransferEvent, AsyncKVTransferOperation, AsyncKVTransferPriority,
    AsyncKVTransferRequest, AsyncKVTransferState)
from vllm.core.block_reservation import LogicalBlockKey
from vllm.core.custom_schedulers.hierarchical_io.residency import (
    SharedHostKVDirectory)


class Fence:
    def __init__(self, ready=False, **kwargs):
        self.ready = ready

    def query(self):
        return self.ready

    def record(self, stream):
        pass

    def synchronize(self):
        pytest.fail("backing path must not synchronize on the CPU")


class IdentityHostDirectory:
    def acquire(self, key, owner):
        return key[1]

    def lookup(self, key):
        return key[1]

    def ready(self, key, layers):
        return True

    def loading(self, key, layer):
        return False

    def begin_load(self, key, layers):
        pass

    def finish_load(self, key, layers, success):
        pass

    def begin_use(self, key):
        pass

    def finish_use(self, key):
        pass

    def release_owner(self, owner):
        pass


def _set_gpu_slot(worker, key, destination):
    worker._gpu_slot_mappings.setdefault(key[:3], {})[key[3]] = destination
    worker._gpu_reserved_slots.setdefault((key[0], key[2]), set()).add(destination)


def _get_gpu_slot(worker, key):
    return worker._gpu_slot_mappings.get(key[:3], {}).get(key[3])


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_HOST_BACKING_ENABLE", True)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_CONSUMER_ENABLE", True)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_EVENT_FENCED_LAYER_REUSE_ENABLE", True)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_GPU_RESIDENCY_REUSE_ENABLE", True)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_CPU_CACHE_BLOCKS", 2304)
    result = object.__new__(Worker)
    monkeypatch.setattr(result, "_uses_bounded_slots", lambda: False)
    for name in ("_gpu_resident_blocks", "_gpu_destination_owners",
                 "_gpu_slot_mappings", "_gpu_required_blocks",
                 "_gpu_region_release_events", "_pending_gpu_to_host",
                 "_backing_forward", "_deferred_gpu_transfers",
                 "_host_prefetch_windows",
                 "_host_async_kv_transfers", "_gpu_transfer_regions",
                 "_gpu_pending_transfers", "_gpu_completed_transfer_events",
                 "_pending_h2d_transfers"):
        setattr(result, name, {})
    result._inflight_h2d_sources = []
    result._gpu_shared_blocks = {}
    result._gpu_shared_waits = {}
    result._gpu_transfer_children = {}
    result._gpu_reserved_slots = {}
    result._async_kv_transfer_ids = set()
    result._pending_host_writes = {}
    result._prefetch_runtime = module.RollingPrefetchRuntime(
        module.RollingPrefetchConfig())
    for name in ("_host_ready_blocks", "_host_staged_blocks",
                 "_host_failed_blocks", "_backing_retired", "_ssd_read_blocks"):
        setattr(result, name, set())
    result._ssd_read_identity_blocks = {}
    result._host_stats = defaultdict(int)
    result._host_kv_directory = IdentityHostDirectory()
    result._host_request_prefix_keys = {(0, "r"): "prefix"}
    result._host_request_prefix_limits = {(0, "r"): 1024}
    result._host_transfer_cache_keys = {}
    result._host_transfer_pending_cache_keys = {}
    result._host_transfer_wait_keys = {}
    result._host_transfer_waiters = {}
    result._host_transfer_gpu_wait_keys = {}
    result._host_gpu_wait_only = set()
    result._host_completed_transfer_events = {}
    result._discarded_host_transfers = set()
    result._pending_gpu_to_host_cache_keys = {}
    result._host_staging_owner = None
    result._gpu_working_set_bound = 1
    result.cache_config = SimpleNamespace(block_size=16)
    result.model_config = result.parallel_config = None
    result.cache_engine = [SimpleNamespace(
        num_attention_layers=28,
        granulekv_connector=SimpleNamespace(available_request_slots=4, layout=SimpleNamespace(num_gpu_regions=8)))]
    monkeypatch.setattr(CacheEngine, "get_cache_block_size", lambda *args: 28 * 32768)
    monkeypatch.setattr(torch.cuda, "Event", Fence)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(
        wait_event=lambda event: None))
    return result


def test_bounded_slots_preserve_hits_and_reuse_safe_oldest(worker, monkeypatch):
    monkeypatch.setattr(worker, "_uses_bounded_slots", lambda: True)
    worker.cache_engine[0].num_gpu_blocks = 2
    assert worker._reserve_gpu_slots(0, "r", 0, (10, 11)) == (10, 11)
    assert worker._gpu_reserved_slots[0, 0] == {0, 1}
    assert worker._layer_block_table(0, "r", 0, 12)[10:] == (0, 1)
    worker._gpu_required_blocks[0, "r", 0] = {11}
    old = (0, "r", 0, 10)
    worker._host_ready_blocks.add(old)
    worker._gpu_region_release_events[0, 0, 0] = ("r", Fence())
    worker._reserve_gpu_slots(0, "r", 0, (11, 12))
    assert _get_gpu_slot(worker, old) is None
    assert _get_gpu_slot(worker, (0, "r", 0, 11)) == 1
    assert _get_gpu_slot(worker, (0, "r", 0, 12)) == 0
    assert worker._gpu_reserved_slots[0, 0] == {0, 1}
    assert worker._host_stats["gpu_slot_evictions"] == 1
    assert worker._reserve_gpu_slots(0, "r", 1, (10, 11)) == (10, 11)
    assert _get_gpu_slot(worker, (0, "r", 1, 10)) == 0
    assert worker._gpu_reserved_slots[0, 1] == {0, 1}


def test_bounded_slots_reject_dirty_overwrite_and_overbudget(worker, monkeypatch):
    monkeypatch.setattr(worker, "_uses_bounded_slots", lambda: True)
    worker.cache_engine[0].num_gpu_blocks = 1
    worker._reserve_gpu_slots(0, "r", 0, (7,))
    worker._gpu_required_blocks[0, "r", 0] = set()
    with pytest.raises(RuntimeError, match="safely reusable"):
        worker._reserve_gpu_slots(0, "r", 0, (8,))
    assert worker._gpu_slot_mappings == {(0, "r", 0): {7: 0}}
    assert worker._reserve_gpu_slots(0, "r", 0, (9,), prediction=True) == ()
    with pytest.raises(ValueError, match="exceeds GPU slot budget"):
        worker._reserve_gpu_slots(0, "r", 0, (7, 8))


def test_bounded_all_blocks_rejects_before_reserving_any_slot(worker, monkeypatch):
    monkeypatch.setattr(worker, "_uses_bounded_slots", lambda: True)
    worker.cache_engine[0].num_gpu_blocks = 1024
    with pytest.raises(ValueError, match="actual KV working set exceeds"):
        worker._reserve_gpu_slots(0, "r", 0, tuple(range(2048)))
    assert not worker._gpu_slot_mappings
    assert not worker._gpu_required_blocks
    assert not worker._gpu_reserved_slots.get((0, 0))
    assert worker._host_stats["gpu_slot_capacity_rejections"] == 1


def test_bounded_slots_preserve_pending_until_ready(worker, monkeypatch):
    monkeypatch.setattr(worker, "_uses_bounded_slots", lambda: True)
    worker.cache_engine[0].num_gpu_blocks = 1
    worker._reserve_gpu_slots(0, "r", 0, (7,))
    worker._gpu_required_blocks[0, "r", 0] = set()
    key = (0, "r", 0, 7)
    event = Fence()
    worker._pending_h2d_transfers[key] = module._PendingHostCopy(0, event, True)
    worker._host_ready_blocks.add(key)
    worker._gpu_region_release_events[0, 0, 0] = ("r", event)
    with pytest.raises(RuntimeError, match="safely reusable"):
        worker._reserve_gpu_slots(0, "r", 0, (8,))
    assert _get_gpu_slot(worker, key) == 0
    event.ready = True
    worker._reserve_gpu_slots(0, "r", 0, (8,))
    assert worker._gpu_slot_mappings == {(0, "r", 0): {8: 0}}
    assert worker._gpu_reserved_slots[0, 0] == {0}
    assert key not in worker._pending_h2d_transfers


def test_bounded_prediction_reserves_actual_working_set_headroom(worker, monkeypatch):
    monkeypatch.setattr(worker, "_uses_bounded_slots", lambda: True)
    worker.cache_engine[0].num_gpu_blocks = 4
    worker._gpu_working_set_bound = 3
    assert worker._reserve_gpu_slots(0, "r", 0, (5, 6), prediction=True) == (5,)
    worker._pending_h2d_transfers[0, "r", 0, 5] = module._PendingHostCopy(0, Fence(), True)
    assert worker._reserve_gpu_slots(0, "r", 0, (6,), prediction=True) == ()
    assert worker._reserve_gpu_slots(0, "r", 0, (7, 8, 9)) == (7, 8, 9)


def test_gpu_slot_rebinding_updates_occupied_index(worker):
    prefix = (0, "r", 0)
    worker._bind_gpu_slot(prefix, 7, 0)
    worker._bind_gpu_slot(prefix, 7, 2)
    assert worker._gpu_slot_mappings[prefix] == {7: 2}
    assert worker._gpu_reserved_slots[0, 0] == {2}


def test_bounded_late_ssd_completion_does_not_publish_reassigned_slot(worker, monkeypatch):
    monkeypatch.setattr(worker, "_uses_bounded_slots", lambda: True)
    _set_gpu_slot(worker, (0, "r", 0, 8), 0)
    worker._gpu_pending_transfers[0, "old-read"] = ("r", (0, 1), ((5, 0),), (7,))
    worker._observe_gpu_transfer(0, AsyncKVTransferEvent(
        "old-read", AsyncKVTransferState.READY))
    assert not worker._gpu_resident_blocks
    assert not worker._gpu_destination_owners


def test_bounded_h2d_rejects_unreserved_target(worker, monkeypatch):
    monkeypatch.setattr(worker, "_uses_bounded_slots", lambda: True)
    _set_gpu_slot(worker, (0, "r", 0, 7), 1)
    with pytest.raises(RuntimeError, match="unreserved GPU slot"):
        worker.copy_host_blocks_to_gpu_async(0, "r", 0, ((7, 0),))
    assert not worker._pending_h2d_transfers


def test_bounded_owner_publication_rejects_reassigned_slot(worker, monkeypatch):
    monkeypatch.setattr(worker, "_uses_bounded_slots", lambda: True)
    _set_gpu_slot(worker, (0, "r", 0, 8), 0)
    with pytest.raises(RuntimeError, match="unreserved slot"):
        worker._mark_gpu_blocks_ready(0, "r", 0, (7,), ((7, 0),))
    assert not worker._gpu_resident_blocks
    assert not worker._gpu_destination_owners


def test_empty_transfer_rpc_cleans_finished_bounded_request(worker, monkeypatch):
    monkeypatch.setattr(worker, "_uses_bounded_slots", lambda: True)
    discarded = []
    monkeypatch.setattr(module, "get_sparse_kv_policy",
                        lambda: SimpleNamespace(discard=discarded.append))
    worker._discarded_host_transfers = set()
    worker._host_staging_owner = None
    worker._seq_group_metadata_cache = {"r": object()}
    _set_gpu_slot(worker, (0, "r", 0, 7), 0)
    worker._gpu_required_blocks[0, "r", 0] = {7}
    assert worker.submit_async_kv_transfers(0, (), ("r",)) == []
    assert not worker._gpu_slot_mappings
    assert not worker._gpu_required_blocks
    assert not worker._seq_group_metadata_cache
    assert discarded == ["r"]


def test_host_ready_only_after_latest_d2h_completes(worker):
    key = (0, "r", 0, 7)
    old, current = Fence(True), Fence()
    worker._pending_gpu_to_host[key] = old
    worker._pending_gpu_to_host[key] = current
    worker._poll_gpu_to_host_backing(0)
    assert key not in worker._host_ready_blocks
    current.ready = True
    worker._poll_gpu_to_host_backing(0)
    assert key in worker._host_ready_blocks
    assert not worker._pending_gpu_to_host


def test_backing_feedback_is_consumed_locally_including_empty_layers(worker):
    updates = []
    worker._prefetch_runtime = SimpleNamespace(residency=SimpleNamespace(
        update_prediction=lambda *args: updates.append(args)))
    feedback = SimpleNamespace(num_prefix_blocks=4, block_indices_by_layer=((), (0, 2)))
    assert worker.update_sparse_restore_prediction("r", feedback)
    assert updates == [("r", 4, ((), (0, 2)))]


def test_sequential_same_prefix_reuses_cpu_host_slot(worker):
    worker._host_kv_directory = SharedHostKVDirectory(2)
    request = AsyncKVTransferRequest(
        request_id="read-1",
        seq_group_id="first",
        reservation_id="reservation-1",
        operation=AsyncKVTransferOperation.READ,
        block_mapping=((50, 9),),
        logical_blocks=(LogicalBlockKey(0, 9),),
        priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(2, 4),
        sparse_page_index_key="same-exact-prefix",
        destination="mixed",
    )
    worker._host_request_prefix_keys[0, "first"] = "same-exact-prefix"
    worker._host_request_prefix_limits[0, "first"] = 16
    mapped, logical = worker._prepare_host_read(
        0, request, ((50, 9),), (2, 4))
    assert logical == (9, )
    slot = mapped[0][1]
    cache_key = ("same-exact-prefix", 9)
    worker._host_kv_directory.finish_load(cache_key, (2, 3), True)
    worker._host_kv_directory.release_owner((0, "first"))

    second = AsyncKVTransferRequest(
        request_id="read-2",
        seq_group_id="second",
        reservation_id="reservation-2",
        operation=AsyncKVTransferOperation.READ,
        block_mapping=((70, 9),),
        logical_blocks=(LogicalBlockKey(1, 9),),
        priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(2, 4),
        sparse_page_index_key="same-exact-prefix",
        destination="mixed",
    )
    worker._host_request_prefix_keys[0, "second"] = "same-exact-prefix"
    worker._host_request_prefix_limits[0, "second"] = 16
    mapped, logical = worker._prepare_host_read(
        0, second, ((70, 9),), (2, 4))
    assert mapped == ()
    assert logical == ()
    assert worker._host_kv_directory.lookup(cache_key) == slot
    assert all((0, "second", layer, 9) in worker._host_ready_blocks
               for layer in (2, 3))
    assert all((0, "second", layer, 9) in worker._host_staged_blocks
               for layer in (2, 3))


def test_mixed_host_waits_for_shared_gpu_block_without_ssd_read(
        worker, monkeypatch):
    monkeypatch.setattr(worker, "_uses_bounded_slots", lambda: True)
    worker._host_kv_directory = SharedHostKVDirectory(2)
    worker.cache_engine[0].num_gpu_blocks = 8
    worker._gpu_shared_blocks = {}
    worker._gpu_shared_waits = {}
    worker._host_request_prefix_keys.update({
        (0, "request-1"): "shared-prefix",
        (0, "request-2"): "shared-prefix",
    })
    worker._host_request_prefix_limits.update({
        (0, "request-1"): 1,
        (0, "request-2"): 1,
    })
    producer = AsyncKVTransferRequest(
        request_id="gpu-1", seq_group_id="request-1",
        reservation_id="reservation-1", operation=AsyncKVTransferOperation.READ,
        block_mapping=((50, 3),),
        logical_blocks=(LogicalBlockKey(0, 0),),
        priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(0, 2), sparse_page_index_key="shared-prefix",
        destination="gpu")
    worker._prepare_shared_gpu_request(
        0, producer, torch.tensor([[50, 3]], dtype=torch.int64))
    worker._publish_shared_gpu_blocks(
        0, "gpu-1",
        AsyncKVTransferEvent("gpu-1", AsyncKVTransferState.READY,
                             gpu_ready=True))

    submitted = []
    worker.cache_engine[0].submit_async_kv_transfer = (
        lambda *args, **kwargs: submitted.append(args) or
        AsyncKVTransferEvent(args[0], AsyncKVTransferState.READY,
                             host_ready=True))
    waiter = AsyncKVTransferRequest(
        request_id="mixed-2", seq_group_id="request-2",
        reservation_id="reservation-2", operation=AsyncKVTransferOperation.READ,
        block_mapping=(), logical_blocks=(),
        priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(0, 2), sparse_page_index_key="shared-prefix",
        consumer_num_blocks=2, destination="mixed",
        host_block_mapping=((70, 0),))
    assert set(worker._gpu_shared_blocks) == {
        (0, "shared-prefix", 0, 0), (0, "shared-prefix", 1, 0)}
    assert all(entry.state == AsyncKVTransferState.READY
               for entry in worker._gpu_shared_blocks.values())
    assert worker._shared_gpu_entry(0, "request-2", 0, 0) is not None
    event = worker._submit_gpu_transfer(
        0, worker.cache_engine[0], waiter,
        torch.empty((0, 2), dtype=torch.int64))
    assert worker._host_transfer_pending_cache_keys[0, "mixed-2"] == (
        ("shared-prefix", 0),)
    assert worker._host_transfer_gpu_wait_keys[0, "mixed-2"] == (
        ("shared-prefix", 0),)
    assert event.state == AsyncKVTransferState.PENDING
    assert submitted == []
    assert worker._host_transfer_gpu_wait_keys[0, "mixed-2"] == (
        ("shared-prefix", 0),)

    key = ("shared-prefix", 0)
    worker._host_kv_directory.begin_load(key, (0, 1))
    worker._host_kv_directory.finish_load(key, (0, 1), True)
    assert worker._poll_host_transfers(0)[0].state == AsyncKVTransferState.READY


def test_targeted_gpu_poll_removes_completed_native_request(worker):
    worker._async_kv_transfer_ids.add((0, "io"))
    polls = []
    worker.cache_engine[0].poll_async_kv_transfer = (
        lambda request_id: polls.append(request_id) or AsyncKVTransferEvent(
            request_id, AsyncKVTransferState.READY, gpu_ready=True))
    event = worker._poll_gpu_transfer(0, worker.cache_engine[0], "io")
    assert event.state == AsyncKVTransferState.READY
    assert (0, "io") not in worker._async_kv_transfer_ids
    assert worker._poll_gpu_transfer(
        0, worker.cache_engine[0], "io").state == AsyncKVTransferState.READY
    assert polls == ["io"]


def test_loading_same_prefix_is_coalesced_into_one_ssd_read(worker, monkeypatch):
    worker._host_kv_directory = SharedHostKVDirectory(2)
    submitted = []
    ready = {"value": False}

    def submit(request_id, operation, mapping, **kwargs):
        submitted.append((request_id, mapping.tolist()))
        return AsyncKVTransferEvent(request_id, AsyncKVTransferState.PENDING)

    def poll(request_id):
        return AsyncKVTransferEvent(
            request_id,
            AsyncKVTransferState.READY if ready["value"] else
            AsyncKVTransferState.PENDING,
            host_ready=ready["value"])

    engine = SimpleNamespace(
        num_attention_layers=4,
        submit_async_kv_transfer=submit,
        poll_async_kv_transfer=poll,
    )
    worker.cache_engine = [engine]
    monkeypatch.setattr(module, "uses_host_kv_writeback", lambda: False)

    def request(request_id, seq_group_id, source):
        return AsyncKVTransferRequest(
            request_id=request_id,
            seq_group_id=seq_group_id,
            reservation_id=seq_group_id,
            operation=AsyncKVTransferOperation.READ,
            block_mapping=((source, 9),),
            logical_blocks=(LogicalBlockKey(0, 9),),
            priority=AsyncKVTransferPriority.CRITICAL_READ,
            layer_range=(0, 2),
            sparse_page_index_key="shared-prefix",
            destination="host")

    first = worker._submit_gpu_transfer(
        0, engine, request("host-1", "request-1", 50),
        torch.tensor([[50, 9]], dtype=torch.int64))
    second = worker._submit_gpu_transfer(
        0, engine, request("host-2", "request-2", 70),
        torch.tensor([[70, 9]], dtype=torch.int64))
    assert first.state == AsyncKVTransferState.PENDING
    assert second.state == AsyncKVTransferState.PENDING
    assert submitted == [("host-1", [[50, 0]])]

    ready["value"] = True
    worker._poll_host_transfers(0)
    assert not worker._host_async_kv_transfers
    assert all((0, request_id, layer, 9) in worker._host_ready_blocks
               for request_id in ("request-1", "request-2")
               for layer in (0, 1))


def test_loading_failure_propagates_to_waiter_and_cleans_state(worker, monkeypatch):
    worker._host_kv_directory = SharedHostKVDirectory(2)
    source_key = ("failed-prefix", 9)
    worker._host_request_prefix_keys.update({
        (0, "request-1"): "failed-prefix",
        (0, "request-2"): "failed-prefix",
    })
    worker._host_request_prefix_limits.update({
        (0, "request-1"): 16,
        (0, "request-2"): 16,
    })

    def submit(request_id, operation, mapping, **kwargs):
        return AsyncKVTransferEvent(request_id, AsyncKVTransferState.PENDING)

    def poll(request_id):
        if request_id == "host-1":
            return AsyncKVTransferEvent(
                request_id, AsyncKVTransferState.ERROR,
                error="source read failed")
        pytest.fail("waiter must not submit a second SSD read")

    engine = SimpleNamespace(
        num_attention_layers=2,
        granulekv_connector=SimpleNamespace(
            layout=SimpleNamespace(num_gpu_regions=2)),
        submit_async_kv_transfer=submit,
        poll_async_kv_transfer=poll,
    )
    worker.cache_engine = [engine]
    monkeypatch.setattr(module, "uses_host_kv_writeback", lambda: False)

    def request(request_id, seq_group_id, source):
        return AsyncKVTransferRequest(
            request_id=request_id,
            seq_group_id=seq_group_id,
            reservation_id=seq_group_id,
            operation=AsyncKVTransferOperation.READ,
            block_mapping=((source, 9),),
            logical_blocks=(LogicalBlockKey(0, 9),),
            priority=AsyncKVTransferPriority.CRITICAL_READ,
            layer_range=(0, 2),
            sparse_page_index_key="failed-prefix",
            destination="host")

    worker._submit_gpu_transfer(
        0, engine, request("host-1", "request-1", 50),
        torch.tensor([[50, 9]], dtype=torch.int64))
    waiter = worker._submit_gpu_transfer(
        0, engine, request("host-2", "request-2", 70),
        torch.tensor([[70, 9]], dtype=torch.int64))
    assert waiter.state == AsyncKVTransferState.PENDING

    events = worker._poll_host_transfers(0)
    assert [event.state for event in events] == [
        AsyncKVTransferState.ERROR, AsyncKVTransferState.ERROR]
    assert not worker._host_async_kv_transfers
    assert not worker._host_transfer_wait_keys
    assert not worker._host_transfer_waiters
    assert all((0, request_id, layer, 9) in worker._host_failed_blocks
               for request_id in ("request-1", "request-2")
               for layer in (0, 1))
    assert not worker._host_kv_directory.ready(source_key, (0, 1))


def test_mixed_gpu_completion_waits_for_shared_host_waiter(worker, monkeypatch):
    worker._host_kv_directory = SharedHostKVDirectory(2)
    worker._host_request_prefix_keys.update({
        (0, "request-1"): "shared-prefix",
        (0, "request-2"): "shared-prefix",
    })
    worker._host_request_prefix_limits.update({
        (0, "request-1"): 16,
        (0, "request-2"): 16,
    })
    submitted = []
    source_ready = {"value": False}

    def submit(request_id, operation, mapping, **kwargs):
        submitted.append((request_id, kwargs["destination"]))
        if kwargs["destination"] == "host":
            return AsyncKVTransferEvent(request_id, AsyncKVTransferState.PENDING)
        return AsyncKVTransferEvent(request_id, AsyncKVTransferState.READY)

    def poll(request_id):
        return AsyncKVTransferEvent(
            request_id,
            AsyncKVTransferState.READY if source_ready["value"] else
            AsyncKVTransferState.PENDING,
            host_ready=source_ready["value"])

    engine = SimpleNamespace(
        num_attention_layers=2,
        granulekv_connector=SimpleNamespace(
            layout=SimpleNamespace(num_gpu_regions=2)),
        submit_async_kv_transfer=submit,
        poll_async_kv_transfer=poll,
    )
    worker.cache_engine = [engine]
    monkeypatch.setattr(module, "uses_host_kv_writeback", lambda: False)

    source = AsyncKVTransferRequest(
        request_id="host-1", seq_group_id="request-1",
        reservation_id="reservation-1",
        operation=AsyncKVTransferOperation.READ,
        block_mapping=((50, 9),),
        logical_blocks=(LogicalBlockKey(0, 9),),
        priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(0, 2), sparse_page_index_key="shared-prefix",
        destination="host")
    worker._submit_gpu_transfer(
        0, engine, source, torch.tensor([[50, 9]], dtype=torch.int64))

    mixed = AsyncKVTransferRequest(
        request_id="mixed-2", seq_group_id="request-2",
        reservation_id="reservation-2",
        operation=AsyncKVTransferOperation.READ,
        block_mapping=((60, 8),),
        logical_blocks=(LogicalBlockKey(0, 8),),
        priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(0, 2), sparse_page_index_key="shared-prefix",
        destination="mixed", host_block_mapping=((70, 9),))
    event = worker._submit_gpu_transfer(
        0, engine, mixed, torch.tensor([[60, 8]], dtype=torch.int64))
    assert event.state == AsyncKVTransferState.PENDING
    assert event.gpu_ready
    assert (0, "mixed-2") in worker._host_async_kv_transfers
    assert submitted == [("host-1", "host"), ("mixed-2", "mixed")]

    source_ready["value"] = True
    events = worker._poll_host_transfers(0)
    assert [event.state for event in events] == [
        AsyncKVTransferState.READY, AsyncKVTransferState.READY]
    assert not worker._host_async_kv_transfers
    assert all((0, "request-2", layer, 9) in worker._host_ready_blocks
               for layer in (0, 1))


def test_mixed_request_rewrites_host_mapping_and_skips_cached_read(
        worker, monkeypatch):
    worker._host_kv_directory = SharedHostKVDirectory(2)
    submitted = []

    def submit(request_id, operation, mapping, **kwargs):
        submitted.append((mapping.tolist(), kwargs["host_block_mapping"]))
        return AsyncKVTransferEvent(request_id, AsyncKVTransferState.READY,
                                    host_ready=True)

    engine = SimpleNamespace(num_attention_layers=4,
                              submit_async_kv_transfer=submit)
    worker.cache_engine = [engine]
    worker._host_request_prefix_keys.clear()
    worker._host_request_prefix_limits.clear()
    monkeypatch.setattr(module, "uses_host_kv_writeback", lambda: False)
    first = AsyncKVTransferRequest(
        request_id="mixed-1", seq_group_id="first", reservation_id="r1",
        operation=AsyncKVTransferOperation.READ, block_mapping=(),
        logical_blocks=(), priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(0, 2), sparse_page_index_key="prefix-x",
        consumer_num_blocks=8, destination="mixed",
        host_block_mapping=((31, 5),))
    worker._submit_gpu_transfer(
        0, engine, first, torch.empty((0, 2), dtype=torch.int64))
    assert submitted[0] == ([], ((31, 0), ))

    second = AsyncKVTransferRequest(
        request_id="mixed-2", seq_group_id="second", reservation_id="r2",
        operation=AsyncKVTransferOperation.READ, block_mapping=(),
        logical_blocks=(), priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(0, 2), sparse_page_index_key="prefix-x",
        consumer_num_blocks=8, destination="mixed",
        host_block_mapping=((90, 5),))
    worker._submit_gpu_transfer(
        0, engine, second, torch.empty((0, 2), dtype=torch.int64))
    assert len(submitted) == 1
    assert worker._host_stats["cpu_direct_read_blocks"] == 1


def test_layer_release_only_records_backup_fence(worker, monkeypatch):
    order = []
    event = Fence()
    event.record = lambda stream: order.append("release")
    monkeypatch.setattr(torch.cuda, "Event", lambda **kw: event)
    worker._prefetch_next_layer = lambda *args: pytest.fail(
        "layer release must not trigger per-layer prefetch")
    worker._back_up_layer = lambda ve, requests, layer, released: (
        order.append(("backup", layer, released)))
    worker._release_hierarchical_layer(0, ("r",), 3)
    assert order == ["release", ("backup", 3, event)]
    assert worker._host_stats["layer_release_event_record_count"] == 1


def test_prefetch_next_window_covers_four_layers_once(worker, monkeypatch):
    monkeypatch.setattr(module.envs,
                        "VLLM_GRANULEKV_HIERARCHICAL_WINDOW_LAYERS", 4)
    calls = []
    worker._poll_host_transfers = lambda *args: calls.append("poll")
    worker._prefetch_next_layer = lambda ve, requests, layer, **kwargs: calls.append(layer)

    worker._prefetch_next_window(0, ("r",), 4)

    assert calls == ["poll", 4, 5, 6, 7]


def test_wait_triggers_next_window_only_at_window_start(worker, monkeypatch):
    monkeypatch.setattr(module.envs,
                        "VLLM_GRANULEKV_HIERARCHICAL_WINDOW_LAYERS", 4)
    worker._prefetch_runtime.wait_ready = lambda *args, **kwargs: None
    worker._prefetch_runtime.require_resident_layer = (
        lambda *args, **kwargs: None)
    worker._restore_live_backing = lambda *args, **kwargs: None
    worker._log_prefetch_runtime_traces = lambda: None
    worker._poll_host_transfers = lambda *args: None
    windows = []
    worker._prefetch_next_window = lambda ve, requests, start: windows.append(start)

    for layer in (0, 1, 2, 3, 4, 5):
        worker._wait_for_hierarchical_layer(0, ("r",), layer)

    assert windows == [4, 8]


def test_late_host_ready_resumes_window_prefetch_once(worker, monkeypatch):
    monkeypatch.setattr(module.envs,
                        "VLLM_GRANULEKV_HIERARCHICAL_WINDOW_LAYERS", 4)
    worker.cache_engine[0].granulekv_connector.layout.num_gpu_regions = 28
    worker._backing_forward[0, "r"] = ((10, 11, 12), 32, 48, True)
    worker._prefetch_runtime.prediction_state = lambda *args: SimpleNamespace(
        seq_group_id="r", predicted_prefix_blocks=(0, 2))
    worker._discarded_host_transfers = set()
    worker._host_kv_directory = SharedHostKVDirectory(3)
    _, blocks = worker._prepare_host_read(
        0, SimpleNamespace(request_id="read", seq_group_id="r"),
        ((0, 0), (1, 1), (2, 2)), (4, 8))
    record = ("read", "r", blocks, (4, 8))
    worker._host_async_kv_transfers[0, "read"] = record
    state = AsyncKVTransferState.PENDING
    worker.cache_engine[0].poll_async_kv_transfer = lambda request: (
        AsyncKVTransferEvent(request, state))
    copies = []
    worker.cache_engine[0].copy_host_blocks_to_gpu_async = (
        lambda layer, mapping, fences: copies.append((layer, mapping.tolist()))
        or Fence())

    worker._prefetch_next_window(0, ("r",), 4)
    assert copies == []
    state = AsyncKVTransferState.READY
    worker._prefetch_runtime.wait_ready = lambda *args, **kwargs: None
    worker._prefetch_runtime.require_resident_layer = lambda *args: None
    worker._restore_live_backing = lambda *args: None
    worker._log_prefetch_runtime_traces = lambda: None
    worker._wait_for_hierarchical_layer(0, ("r",), 1)
    worker._mark_host_ready(0, record)

    assert copies == [(layer, [[0, 10]]) for layer in range(4, 8)]
    assert worker._host_stats["host_gpu_prefetch_blocks"] == 4
    # Actual selection consumes the pending copy instead of submitting again.
    worker._restore_backing_blocks(0, "r", 4, (10, 11, 12), (0,))
    assert len(copies) == 4
    assert worker._host_stats["host_gpu_prefetch_hits"] == 1
    assert all((0, "r", layer, block) in worker._host_ready_blocks
               for layer in range(4, 8) for block in range(3))


def test_window_prefetch_survives_boundary_until_actual_selection(worker, monkeypatch):
    monkeypatch.setattr(module.envs,
                        "VLLM_GRANULEKV_HIERARCHICAL_WINDOW_LAYERS", 4)
    worker._host_kv_directory = SharedHostKVDirectory(1)
    worker._prepare_host_read(
        0, SimpleNamespace(request_id="late", seq_group_id="r"),
        ((0, 0),), (4, 8))
    worker._host_prefetch_windows[0, "r"] = (4, 8)
    copies = []
    worker._prefetch_next_layer = lambda *args, **kwargs: copies.append(args[2])
    worker._prefetch_runtime.wait_ready = lambda *args, **kwargs: (
        worker._mark_host_ready(0, ("late", "r", (0,), (4, 8))))
    worker._prefetch_runtime.require_resident_layer = lambda *args: None
    worker._restore_live_backing = lambda *args: None
    worker._poll_host_transfers = lambda *args: None
    worker._log_prefetch_runtime_traces = lambda: None

    worker._wait_for_hierarchical_layer(0, ("r",), 4)
    assert copies == list(range(4, 12))
    assert worker._host_prefetch_windows[0, "r"] == (4, 12)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_DYNAMIC_RESTORE_ENABLE", False)
    worker._correct_hierarchical_layer(0, ("r",), 4, None)
    worker._prepare_host_read(
        0, SimpleNamespace(request_id="old", seq_group_id="r"),
        ((0, 0),), (4, 8))
    worker._mark_host_ready(0, ("old", "r", (), (4, 8)))
    assert copies == list(range(4, 12)) + [5, 6, 7]
    worker._correct_hierarchical_layer(0, ("r",), 11, None)
    assert (0, "r") not in worker._host_prefetch_windows


def test_retired_request_cannot_publish_host_backing(worker):
    key = (0, "r", 0, 7)
    worker._pending_gpu_to_host[key] = Fence(True)
    worker._backing_retired.add((0, "r"))
    worker._poll_gpu_to_host_backing(0)
    assert key not in worker._host_ready_blocks
    assert not worker._pending_gpu_to_host


@pytest.mark.parametrize("dense", [False, True])
def test_finish_invalidates_owners_but_keeps_pending_backup_fence(
        worker, request, dense):
    if dense:
        request.getfixturevalue("dense_writeback")
    key = (0, "r", 0, 7)
    fence = Fence()
    worker._discarded_host_transfers = set()
    worker._host_staging_owner = (0, "r")
    worker._gpu_resident_blocks.setdefault(key[:3], {})[key[3]] = 3
    worker._gpu_destination_owners[0, 0, 3] = key
    worker._gpu_region_release_events[0, 0, 3] = ("r", fence)
    worker._host_prefetch_windows[0, "r"] = (4, 8)
    worker._pending_gpu_to_host[key] = fence
    worker._host_staged_blocks.add(key)
    worker._forget_host_staging(0, ("r",))
    assert (0, "r") not in worker._host_prefetch_windows
    assert not worker._gpu_resident_blocks
    assert not worker._gpu_destination_owners
    assert key not in worker._host_ready_blocks
    assert worker._gpu_region_release_events[0, 0, 3][1] is fence
    assert worker._host_staging_owner == (0, "r")
    fence.ready = True
    worker._drain_host_staging_owner(0, "r", 1)
    assert worker._host_staging_owner is None
    assert not worker._backing_retired
    assert key not in worker._host_ready_blocks


def test_bounded_finish_then_slot_reuse_preserves_old_dma_fence(worker, monkeypatch):
    monkeypatch.setattr(worker, "_uses_bounded_slots", lambda: True)
    worker.cache_engine[0].num_gpu_blocks = 1
    worker._discarded_host_transfers = set()
    worker._host_staging_owner = (0, "old")
    fence = Fence()
    key = (0, "old", 0, 7)
    _set_gpu_slot(worker, key, 0)
    worker._gpu_region_release_events[0, 0, 0] = ("old", fence)
    worker._pending_gpu_to_host[key] = fence
    worker._forget_host_staging(0, ("old",))
    worker._forget_host_staging(0, ("old",))
    assert _get_gpu_slot(worker, key) == 0
    with pytest.raises(RuntimeError, match="safely reusable"):
        worker._reserve_gpu_slots(0, "new", 0, (9,))
    fence.ready = True
    worker._poll_gpu_to_host_backing(0)
    worker._forget_host_staging(0, ("old",))
    worker._reserve_gpu_slots(0, "new", 0, (9,))
    assert worker._gpu_reserved_slots[0, 0] == {0}
    assert _get_gpu_slot(worker, (0, "new", 0, 9)) == 0
    assert worker._take_gpu_region_release_event(0, 0, 0) is fence
    assert key not in worker._pending_gpu_to_host


def test_abort_before_first_forward_has_no_cached_metadata(worker):
    worker._seq_group_metadata_cache = {}
    assert worker._get_cached_seq_group_metadata([], ["not-started"]) == []


@pytest.mark.parametrize("consume", [False, True])
def test_prefetch_finish_retains_dma_and_counts_consumption_once(worker, consume):
    worker._discarded_host_transfers = set()
    worker._host_staging_owner = (0, "r")
    event = Fence()
    key = (0, "r", 0, 0)
    worker.cache_engine[0].copy_host_blocks_to_gpu_async = (
        lambda *args: event)
    worker.copy_host_blocks_to_gpu_async(
        0, "r", 0, ((0, 3),), reason="prefetch")
    if consume:
        worker._consume_host_copies(0, "r", 0, (0,))
        worker._consume_host_copies(0, "r", 0, (0,))
    worker._forget_host_staging(0, ("r",))
    worker._forget_host_staging(0, ("r",))
    assert key in worker._pending_h2d_transfers
    assert not worker._gpu_resident_blocks
    assert not worker._gpu_destination_owners
    assert worker._host_stats["host_gpu_prefetch_hits"] == int(consume)
    assert worker._pending_h2d_transfers[key].prefetched == (not consume)
    event.ready = True
    worker._drain_host_staging_owner(0, "r", 1)
    assert not worker._pending_h2d_transfers
    assert worker._host_staging_owner is None
    assert not worker._backing_retired
    assert worker._host_stats["host_gpu_prefetch_blocks"] == 1
    assert worker._host_stats["host_gpu_prefetch_hits"] == int(consume)


def test_consumed_prefetch_releases_shared_host_inflight_reference(worker):
    worker._host_kv_directory = SharedHostKVDirectory(1)
    key = ("prefix", 0)
    worker._host_kv_directory.acquire(key, (0, "r"))
    worker._host_kv_directory.begin_load(key, (0,))
    worker._host_kv_directory.finish_load(key, (0,), success=True)
    worker._host_staging_owner = (0, "r")
    event = Fence()
    worker.cache_engine[0].copy_host_blocks_to_gpu_async = (
        lambda *args: event)
    worker._host_request_prefix_keys[0, "r"] = "prefix"
    worker.copy_host_blocks_to_gpu_async(
        0, "r", 0, ((0, 3),), reason="prefetch")
    worker._consume_host_copies(0, "r", 0, (0,))
    event.ready = True
    worker._poll_host_cache_uses(0)
    worker._host_kv_directory.release_owner((0, "r"))
    assert worker._host_kv_directory.acquire(("other", 1), (0, "next")) == 0


def test_discarded_host_read_does_not_release_inflight_prefetch_source(worker):
    worker._host_staging_owner = (0, "r")
    worker._discarded_host_transfers = {(0, "host-read")}
    worker._host_async_kv_transfers[0, "host-read"] = (
        "host-read", "r", (1,), (0, 1))
    worker._pending_h2d_transfers[0, "r", 0, 0] = module._PendingHostCopy(
        3, Fence(), True)
    worker._backing_retired.add((0, "r"))
    worker.cache_engine[0].poll_async_kv_transfer = lambda request: (
        AsyncKVTransferEvent(request, AsyncKVTransferState.READY))
    worker._poll_host_transfers(0)
    assert worker._host_staging_owner == (0, "r")
    assert (0, "r") in worker._backing_retired
    assert not worker._host_ready_blocks


@pytest.fixture
def dense_writeback(worker, monkeypatch):
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_HOST_BACKING_ENABLE", False)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_ENABLE", True)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_LAYER_WORKING_SET_ENABLE", True)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_CPU_STAGING_ENABLE", True)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_DYNAMIC_RESTORE_ENABLE", False)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_CONSUMER_ENABLE", False)
    return worker


def test_dense_back_up_only_dirty_tail(dense_writeback):
    worker = dense_writeback
    worker._backing_forward[0, "r"] = ((3, 4, 5), 33, 34, False)
    copies = []
    ready = Fence()
    worker.cache_engine[0].copy_gpu_blocks_to_host_async = (
        lambda layer, mapping, fences: copies.append(mapping.tolist()) or ready)
    worker._back_up_layer(0, ("r",), 0, Fence())
    assert copies == [[[5, 2]]]
    assert worker._pending_gpu_to_host == {(0, "r", 0, 2): ready}
    assert worker._gpu_region_release_events[0, 0, 5][1] is ready
    assert worker._host_ready_blocks == set()


@pytest.mark.parametrize("warm", [False, True])
def test_resident_dense_stages_only_writes_and_fences_history(worker, monkeypatch, warm):
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_CONSUMER_ENABLE", False)
    worker._host_kv_directory = SharedHostKVDirectory(8)
    worker._backing_forward[0, "r"] = ((3, 4, 5), 33, 34, False)
    worker.cache_engine[0].granulekv_connector.layout.num_gpu_regions = 28
    for block, destination in enumerate((3, 4)):
        key = (0, "r", 0, block)
        worker._set_gpu_resident(key, destination)
        worker._gpu_destination_owners[0, 0, destination] = key
        if warm:
            host_key = worker._host_cache_key(*key[:2], block)
            worker._host_kv_directory.acquire(host_key, (0, "r"))
            worker._host_kv_directory.begin_load(host_key, (0,))
            worker._host_kv_directory.finish_load(host_key, (0,), True)
    original_key = worker._host_cache_key
    queried = []
    def host_key(ve, rid, block):
        queried.append(block)
        assert block == 2, "immutable Dense history must not be classified for backing"
        return original_key(ve, rid, block)
    monkeypatch.setattr(worker, "_host_cache_key", host_key)
    copies = []
    completed = Fence()
    worker.cache_engine[0].copy_gpu_blocks_to_host_async = (
        lambda layer, mapping, fences: copies.append(mapping.tolist()) or completed)
    attention = Fence()
    worker._back_up_layer(0, ("r",), 0, attention)
    assert len(copies) == 1 and len(copies[0]) == 1 and copies[0][0][0] == 5
    assert queried and set(queried) == {2}
    assert worker._gpu_resident_blocks[0, "r", 0] == {0: 3, 1: 4, 2: 5}
    assert worker._gpu_region_release_events[0, 0, 3] == ("r", attention)
    assert worker._gpu_region_release_events[0, 0, 4] == ("r", attention)
    assert worker._gpu_region_release_events[0, 0, 5] == ("r", completed)
    assert worker._pending_gpu_to_host == {(0, "r", 0, 2): completed}


@pytest.mark.parametrize("host_backing", [False, True])
def test_dense_write_completion_does_not_index_absent_host_prefix(
        dense_writeback, monkeypatch, host_backing):
    worker = dense_writeback
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_HOST_BACKING_ENABLE", host_backing)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_CONSUMER_ENABLE", False)
    worker._pending_host_writes[0, "write"] = SimpleNamespace(
        sparse_page_index_key="prefix", consumer_num_blocks=8,
        logical_blocks=(LogicalBlockKey(0, 7),))
    worker._complete_host_write(0, worker.cache_engine[0],
        AsyncKVTransferEvent("write", AsyncKVTransferState.READY))
    assert not worker._pending_host_writes


def test_dense_window_release_preserves_backup_fence(dense_writeback):
    worker = dense_writeback
    ready = Fence()
    key = (0, "r", 0, 5)
    worker._gpu_destination_owners[0, 0, 5] = key
    worker._pending_gpu_to_host[key] = ready
    worker._gpu_region_release_events[0, 0, 5] = ("r", ready)
    worker._gpu_transfer_regions[0, "io"] = ("r", (0, 4), ((10, 5),))
    worker._record_gpu_region_release_event(0, ("r",), 3)
    assert worker._gpu_region_release_events[0, 0, 5] == ("r", ready)


def test_dense_layer_release_also_advances_window(dense_writeback):
    worker = dense_writeback
    released = []
    worker._back_up_layer = lambda *args: released.append("backup")
    worker._prefetch_runtime = SimpleNamespace(
        release_layer=lambda *args: released.append("release"))
    worker._log_prefetch_runtime_traces = lambda: None
    worker._release_hierarchical_layer(0, ("r",), 3)
    assert released == ["backup", "release"]


def test_dense_compute_waits_for_previous_ring_backup(dense_writeback, monkeypatch):
    worker = dense_writeback
    worker._backing_forward[0, "r"] = ((3, 4, 5), 33, 34, False)
    event = Fence()
    worker._gpu_region_release_events[0, 0, 5] = ("r", event)
    worker._prefetch_runtime.wait_ready = lambda *args, **kw: None
    worker._prefetch_runtime.require_resident_layer = lambda *args: None
    worker._log_prefetch_runtime_traces = lambda: None
    waited = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(
        wait_event=waited.append))
    worker._wait_for_hierarchical_layer(0, ("r",), 8)
    assert waited == [event]
    assert (0, 0, 5) not in worker._gpu_region_release_events


def test_back_up_only_gpu_only_and_dirty_tail(worker):
    worker._backing_forward[0, "r"] = ((3, 4, 5), 33, 34, False)
    for block, destination in enumerate((3, 4, 5)):
        key = (0, "r", 0, block)
        worker._gpu_resident_blocks.setdefault(key[:3], {})[key[3]] = destination
        worker._gpu_destination_owners[0, 0, destination] = key
    worker._host_ready_blocks.update(((0, "r", 0, 1), (0, "r", 0, 2)))
    worker._host_kv_directory = SharedHostKVDirectory(3)
    for block in range(3):
        key = worker._host_cache_key(0, "r", block)
        worker._host_kv_directory.acquire(key, (0, "r"))
        if block:
            worker._host_kv_directory.begin_load(key, (0,))
            worker._host_kv_directory.finish_load(key, (0,), True)
    copies = []
    ready = Fence()
    worker.cache_engine[0].copy_gpu_blocks_to_host_async = (
        lambda layer, mapping, fences: copies.append(mapping.tolist()) or ready)
    worker._back_up_layer(0, ("r",), 0, Fence())
    assert copies == [[[3, 0], [5, 2]]]
    assert worker._pending_gpu_to_host[0, "r", 0, 0] is ready
    assert (0, "r", 0, 2) not in worker._host_ready_blocks
    assert worker._gpu_region_release_events[0, 0, 3][1] is ready
    assert worker._host_stats["gpu_to_host_blocks"] == 2


def test_pending_d2h_is_stream_dependency_not_cpu_wait(worker):
    key = (0, "r", 0, 7)
    worker._pending_gpu_to_host[key] = Fence()
    assert worker.wait_for_host_blocks(0, "r", 0, (7,), 0)


@pytest.mark.parametrize("computed,expected", [(32, ()), (33, (2,))])
@pytest.mark.parametrize("is_prompt", [False, True])
def test_sparse_prefill_restores_only_partial_tail_before_query(
        worker, monkeypatch, computed, expected, is_prompt):
    monkeypatch.setattr(module.envs,
                        "VLLM_GRANULEKV_SPARSE_DYNAMIC_RESTORE_ENABLE", True)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_GPU_SELECT_ENABLE", True)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_SELECTED_BLOCKS_ENABLE", True)
    worker._prefetch_runtime = SimpleNamespace(
        prediction_state=lambda *args: SimpleNamespace(num_prefix_blocks=2))
    worker._backing_forward[0, "r"] = (tuple(range(8)), computed,
                                       computed + (17 if is_prompt else 1), is_prompt)
    restored = []
    worker._restore_backing_blocks = lambda ve, req, layer, table, blocks, **kw: (
        restored.append(tuple(blocks)))
    worker._restore_live_backing(0, ("r",), 0)
    assert restored == [expected]


def test_backing_restore_reuses_owner_and_does_not_repeat_pending_copy(worker):
    copied = []
    worker.wait_for_host_blocks = lambda *args: True
    worker.host_blocks_staged = lambda ve, rid, layer, blocks: tuple(blocks)
    worker.cache_engine[0].copy_host_blocks_to_gpu_async = (
        lambda layer, mapping, fences: copied.append(mapping.tolist()) or Fence())
    table = (3, 4, 5)
    worker._restore_backing_blocks(0, "r", 0, table, (0, 2))
    worker._restore_backing_blocks(0, "r", 0, table, (0, 2))
    assert copied == [[[0, 3], [2, 5]]]
    worker._pending_h2d_transfers.pop((0, "r", 0, 2))
    worker._mark_gpu_blocks_ready(0, "r", 8, (2,), ((2, 5),))
    worker._restore_backing_blocks(0, "r", 0, table, (0, 2))
    assert copied[-1] == [[2, 5]]


def test_correction_restores_only_selected_history_not_whole_suffix(worker, monkeypatch):
    from vllm.core.custom_schedulers.hierarchical_io.sparse_policy import (
        SparseKVActualSelection)
    from vllm.attention.ops.sparse_kv import SparseKVDeviceSelection

    for name in ("VLLM_GRANULEKV_SPARSE_DYNAMIC_RESTORE_ENABLE",
                 "VLLM_GRANULEKV_SPARSE_GPU_SELECT_ENABLE",
                 "VLLM_GRANULEKV_SPARSE_SELECTED_BLOCKS_ENABLE"):
        monkeypatch.setattr(module.envs, name, True)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_CPU_STAGING_ENABLE", False)
    monkeypatch.setattr(module, "get_active_layer_sequence_lengths", lambda: {"r": 100})
    state = SimpleNamespace(seq_group_id="r", num_prefix_blocks=2,
                            resident_prefix_blocks=(0, 1),
                            predicted_prefix_blocks=(0, 1),
                            correction_catalog={0: ((-1, 8), LogicalBlockKey(0, 0)),
                                                1: ((-1, 9), LogicalBlockKey(0, 1))})
    worker._prefetch_runtime = SimpleNamespace(
        prediction_state=lambda *args: state, layer_gpu_ready=lambda *args: True)
    table = tuple(range(8, 15))
    worker._backing_forward[0, "r"] = (table, 81, 100, True)
    selected = SparseKVActualSelection(
        history_blocks=(0, 3, 5),
        attention=SparseKVDeviceSelection(torch.tensor([0, 3, 5, 6]), 4))
    selections, restores = [], []
    monkeypatch.setattr(module, "select_actual_sparse_blocks_device",
                        lambda *args: selections.append(args) or selected)
    worker.gpu_blocks_ready = lambda *args: (0,)
    worker._restore_backing_blocks = lambda *args: restores.append(args)
    worker._prefetch_next_layer = lambda *args: None
    result = worker._correct_hierarchical_layer(0, ("r",), 0, torch.ones(19, 2, 2))
    assert len(selections) == 1
    assert selections[0][3:7] == (2, 81, 100, 16)
    assert restores == [(0, "r", 0, table, (3, 5))]
    assert result.block_indices == (0, 3, 5, 6)
    assert result.device_selection is selected.attention


def test_independent_layers_keep_same_destination_without_reloading(worker):
    worker.cache_engine[0].granulekv_connector.layout.num_gpu_regions = 28
    copied = []
    worker.wait_for_host_blocks = lambda *args: True
    worker.host_blocks_staged = lambda ve, rid, layer, blocks: tuple(blocks)
    worker.cache_engine[0].copy_host_blocks_to_gpu_async = (
        lambda layer, mapping, fences: copied.append((layer, mapping.tolist())) or Fence())
    for layer in (0, 8, 16, 24):
        worker._restore_backing_blocks(0, "r", layer, (3, 4, 5), (0, 2))
    assert len(copied) == 4
    for layer in (0, 8, 16, 24):
        worker._restore_backing_blocks(0, "r", layer, (3, 4, 5), (0, 2))
        assert worker.gpu_blocks_ready(0, "r", layer, (0, 2)) == (0, 2)
    assert len(copied) == 4


def test_h2d_submit_does_not_wait_and_consumer_waits_only_selected(worker, monkeypatch):
    worker.cache_engine[0].granulekv_connector.layout.num_gpu_regions = 28
    worker._backing_forward[0, "r"] = ((3, 4, 5), 48, 49, False)
    ready = Fence()
    submitted, waits = [], []
    worker.cache_engine[0].copy_host_blocks_to_gpu_async = (
        lambda layer, mapping, fences: submitted.append((layer, mapping.tolist(), fences)) or ready)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(
        wait_event=waits.append))
    release = Fence()
    worker._gpu_region_release_events[0, 1, 3] = ("r", release)
    worker.copy_host_blocks_to_gpu_async(
        0, "r", 1, ((0, 3), (2, 5)), reason="prefetch")
    assert waits == []
    assert submitted == [(1, [[0, 3], [2, 5]], [release])]
    assert worker.gpu_blocks_ready(0, "r", 1, (0, 2)) == ()
    worker._consume_host_copies(0, "r", 1, (2,))
    assert waits == [ready]
    assert worker.gpu_blocks_ready(0, "r", 1, (0, 2)) == (2,)
    worker._consume_host_copies(0, "r", 1, (2,))
    assert waits == [ready]
    assert worker._host_stats["host_gpu_prefetch_hits"] == 1


def test_prefetch_only_ready_missing_complete_prefix_and_pending_dedup(worker):
    worker.cache_engine[0].granulekv_connector.layout.num_gpu_regions = 28
    worker._backing_forward[0, "r"] = (tuple(range(10, 16)), 65, 66, False)
    state = SimpleNamespace(seq_group_id="r", predicted_prefix_blocks=(0, 1, 2, 3, 4))
    worker._prefetch_runtime = SimpleNamespace(
        prediction_state=lambda *args: state, layer_gpu_ready=lambda *args: True)
    worker._poll_host_transfers = lambda *args: None
    worker._host_ready_blocks.update((0, "r", 1, block) for block in (0, 1, 2, 4))
    worker._mark_gpu_blocks_ready(0, "r", 1, (0,), ((0, 10),))
    worker._gpu_pending_transfers[0, "ssd"] = ("r", (1, 2), ((1, 11),), (1,))
    submitted = []
    worker.cache_engine[0].copy_host_blocks_to_gpu_async = (
        lambda layer, mapping, fences: submitted.append(mapping.tolist()) or Fence())
    worker._prefetch_next_layer(0, ("r",), 1)
    worker._prefetch_next_layer(0, ("r",), 1)
    assert submitted == [[[2, 12]]]
    worker._restore_backing_blocks(0, "r", 1, tuple(range(10, 16)), (0, 2))
    assert submitted == [[[2, 12]]]


def test_h2d_rejects_current_chunk_and_wrong_destination(worker):
    worker._backing_forward[0, "r"] = ((3, 4, 5), 32, 48, True)
    for mapping in (((2, 5),), ((0, 5),), ((-1, 5),)):
        with pytest.raises(RuntimeError, match="outside historical"):
            worker.copy_host_blocks_to_gpu_async(0, "r", 0, mapping)


def test_pending_copy_with_wrong_physical_owner_is_rejected(worker):
    worker._backing_forward[0, "r"] = ((3,), 16, 17, False)
    worker.cache_engine[0].copy_host_blocks_to_gpu_async = lambda *args: Fence()
    worker.copy_host_blocks_to_gpu_async(0, "r", 0, ((0, 3),))
    worker._gpu_destination_owners[0, 0, 3] = (0, "other", 0, 0)
    with pytest.raises(RuntimeError, match="physical owner"):
        worker._consume_host_copies(0, "r", 0, (0,))


def test_host_write_yields_to_pending_read(worker):
    worker._poll_host_transfers = lambda *args: None
    worker._host_ready_blocks.add((0, "r", 0, 0))
    worker._gpu_pending_transfers[0, "read"] = ("r", (1, 2), ((1, 1),), (1,))
    submitted = []
    engine = worker.cache_engine[0]
    engine.submit_async_kv_transfer = lambda *a, **kw: (
        submitted.append(a) or AsyncKVTransferEvent("write", AsyncKVTransferState.PENDING))
    request = AsyncKVTransferRequest(
        request_id="write", seq_group_id="r", reservation_id="res",
        operation=AsyncKVTransferOperation.WRITE,
        priority=AsyncKVTransferPriority.DEFERRED_WRITE,
        block_mapping=((0, 4),), logical_blocks=(LogicalBlockKey(0, 0),),
        layer_range=(0, 1), destination="host")
    mapping = torch.tensor(request.block_mapping)
    worker._submit_gpu_transfer(0, engine, request, mapping)
    assert not submitted
    assert (0, "write") in worker._deferred_gpu_transfers
    worker._gpu_pending_transfers.clear()
    worker._poll_gpu_transfer(0, engine, "write")
    assert len(submitted) == 1


def test_sparse_backup_includes_unused_gpu_only_prediction(worker):
    from vllm.core.custom_schedulers.hierarchical_io import activate_sparse_kv_blocks
    worker._backing_forward[0, "r"] = (tuple(range(3, 103)), 33, 34, True)
    worker._prefetch_runtime = SimpleNamespace(prediction_state=lambda *args:
        SimpleNamespace(predicted_prefix_blocks=()))
    for block, destination in enumerate((3, 4, 5)):
        worker._mark_gpu_blocks_ready(0, "r", 0, (block,), ((block, destination),))
    worker._host_ready_blocks.add((0, "r", 0, 1))
    worker._host_kv_directory = SharedHostKVDirectory(3)
    for block in range(3):
        key = worker._host_cache_key(0, "r", block)
        worker._host_kv_directory.acquire(key, (0, "r"))
        if block == 1:
            worker._host_kv_directory.begin_load(key, (0,))
            worker._host_kv_directory.finish_load(key, (0,), True)
    copies = []
    worker.cache_engine[0].copy_gpu_blocks_to_host_async = (
        lambda layer, mapping, fences: copies.append(mapping.tolist()) or Fence())
    with activate_sparse_kv_blocks((1,)):
        worker._back_up_layer(0, ("r",), 0, Fence())
    assert copies == [[[3, 0], [5, 2]]]


def test_mixed_union_capacity_rejected_before_mapping_or_io(worker, monkeypatch):
    monkeypatch.setattr(worker, "_uses_bounded_slots", lambda: True)
    worker.cache_engine[0].num_gpu_blocks = 2
    request = AsyncKVTransferRequest(
        request_id="mixed", seq_group_id="r", reservation_id="r",
        operation=AsyncKVTransferOperation.READ,
        priority=AsyncKVTransferPriority.CRITICAL_READ, destination="mixed",
        layer_range=(0, 4), block_mapping=((10, -1), (11, -1)),
        logical_blocks=(LogicalBlockKey(0, 0), LogicalBlockKey(0, 1)),
        host_block_mapping=((12, 2),))
    with pytest.raises(ValueError, match="complete prediction union"):
        worker._submit_gpu_transfer(0, worker.cache_engine[0], request,
                                    torch.tensor(request.block_mapping))
    assert not worker._gpu_slot_mappings
    assert not worker._host_async_kv_transfers


@pytest.mark.parametrize("gpu_first", [True, False])
def test_mixed_target_poll_retains_request_until_both_ready(worker, gpu_first):
    worker._discarded_host_transfers = set()
    worker._host_kv_directory = SharedHostKVDirectory(1)
    _, blocks = worker._prepare_host_read(
        0, SimpleNamespace(request_id="mixed", seq_group_id="r"),
        ((1, 1),), (0, 4))
    record = ("mixed", "r", blocks, (0, 4))
    worker._host_async_kv_transfers[0, "mixed"] = record
    worker._gpu_pending_transfers[0, "mixed"] = ("r", (0, 4), ((10, 0),), (0,))
    partial = AsyncKVTransferEvent("mixed", AsyncKVTransferState.PENDING,
                                   gpu_ready=gpu_first, host_ready=not gpu_first)
    worker.cache_engine[0].poll_async_kv_transfer = lambda _: partial
    for _ in range(2):
        worker._poll_host_transfers(0)
    assert (0, "mixed") in worker._host_async_kv_transfers
    assert bool(worker._gpu_resident_blocks) == gpu_first
    assert worker.host_blocks_ready(0, "r", 0, (1,)) != gpu_first
    worker.cache_engine[0].poll_async_kv_transfer = lambda _: AsyncKVTransferEvent(
        "mixed", AsyncKVTransferState.READY, gpu_ready=True, host_ready=True)
    worker._poll_host_transfers(0)
    assert not worker._host_async_kv_transfers
    assert worker._host_stats["cpu_cache_ready_blocks"] == 1
    assert worker.gpu_blocks_ready(0, "r", 0, (0,)) == (0,)


def test_actual_miss_waits_for_mixed_cpu_target(worker):
    worker._discarded_host_transfers = set()
    worker._host_kv_directory = SharedHostKVDirectory(1)
    _, blocks = worker._prepare_host_read(
        0, SimpleNamespace(request_id="mixed", seq_group_id="r"),
        ((7, 7),), (0, 4))
    worker._host_async_kv_transfers[0, "mixed"] = ("mixed", "r", blocks, (0, 4))
    polls = []

    def poll(request_id):
        polls.append(request_id)
        return AsyncKVTransferEvent(request_id, AsyncKVTransferState.PENDING,
                                    gpu_ready=True, host_ready=len(polls) == 3)

    worker.cache_engine[0].poll_async_kv_transfer = poll
    assert worker.wait_for_host_blocks(0, "r", 2, (7,), 1)
    assert len(polls) == 3
    assert (0, "mixed") in worker._host_async_kv_transfers
    assert worker.host_blocks_ready(0, "r", 2, (7,))


def test_aborted_mixed_request_drains_without_republishing_data(worker):
    worker._discarded_host_transfers = set()
    worker._host_staging_owner = (0, "r")
    worker._host_kv_directory = SharedHostKVDirectory(1)
    _, blocks = worker._prepare_host_read(
        0, SimpleNamespace(request_id="mixed", seq_group_id="r"),
        ((7, 7),), (0, 4))
    worker._host_async_kv_transfers[0, "mixed"] = ("mixed", "r", blocks, (0, 4))
    worker._gpu_pending_transfers[0, "mixed"] = ("r", (0, 4), ((10, 0),), (0,))
    worker._forget_host_staging(0, ("r",))
    assert worker._host_staging_owner == (0, "r")
    worker.cache_engine[0].poll_async_kv_transfer = lambda rid: AsyncKVTransferEvent(
        rid, AsyncKVTransferState.READY, gpu_ready=True, host_ready=True)
    worker._poll_host_transfers(0)
    assert not worker._host_async_kv_transfers
    assert worker._host_staging_owner is None
    assert not worker._host_ready_blocks and not worker._gpu_resident_blocks


def test_host_capacity_checked_before_region_allocation(monkeypatch):
    for name in ("VLLM_GRANULEKV_ENABLE", "VLLM_GRANULEKV_HOST_BACKING_ENABLE",
                 "VLLM_GRANULEKV_HOST_TO_GPU_ASYNC_PREFETCH_ENABLE",
                 "VLLM_GRANULEKV_SPARSE_CPU_STAGING_ENABLE",
                 "VLLM_GRANULEKV_SPARSE_GPU_RESIDENCY_REUSE_ENABLE"):
        monkeypatch.setattr(module.envs, name, True)
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_CPU_CACHE_BLOCKS", 2048)
    with pytest.raises(ValueError, match="capacity must cover 2052 blocks"):
        CacheEngine(SimpleNamespace(block_size=16),
                    SimpleNamespace(max_model_len=32832),
                    SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
                    None)


def test_standard_worker_input_initializes_backing_metadata(worker):
    worker._host_staging_owner = None
    worker._seq_group_metadata_cache = {}
    worker._prefetch_runtime = SimpleNamespace(forget_seq_groups=lambda ids: None)
    # Use the real SequenceGroupMetadata object, as in the V0 driver path.
    from vllm.sequence import SequenceData, SequenceGroupMetadata
    from vllm import SamplingParams
    from array import array
    data = SequenceData(array("l", range(32)))
    data.update_num_computed_tokens(31)
    metadata = SequenceGroupMetadata(
        request_id="r", is_prompt=True, seq_data={0: data},
        sampling_params=SamplingParams(max_tokens=8), block_tables={0: [3, 4]},
        token_chunk_size=1)
    request = SimpleNamespace(virtual_engine=0, finished_requests_ids=[],
                              seq_group_metadata_list=[metadata])
    worker._prepare_host_backing_forward(request)
    assert worker._backing_forward[0, "r"] == ((3, 4), 31, 32, True)
    assert worker._host_staging_owner is None


@pytest.mark.parametrize("layer_range", [(8, 9), (8, 12), (0, 28)])
@pytest.mark.parametrize("dense", [False, True])
def test_native_read_is_deferred_until_backup_source_is_released(
        worker, layer_range, request, dense):
    if dense:
        request.getfixturevalue("dense_writeback")
    fence = Fence()
    worker._gpu_region_release_events[0, 0, 3] = ("r", fence)
    request = AsyncKVTransferRequest(
        request_id="io", seq_group_id="r", reservation_id="reservation",
        operation=AsyncKVTransferOperation.READ,
        priority=AsyncKVTransferPriority.CRITICAL_READ,
        logical_blocks=(LogicalBlockKey(0, 0),),
        block_mapping=((10, 3),), layer_range=layer_range)
    mapping = torch.tensor(request.block_mapping)
    engine = worker.cache_engine[0]
    submitted = []
    engine.submit_async_kv_transfer = lambda *args, **kwargs: (
        submitted.append(args) or AsyncKVTransferEvent("io", AsyncKVTransferState.READY))
    assert worker._submit_gpu_transfer(0, engine, request, mapping).state == (
        AsyncKVTransferState.PENDING)
    assert not submitted
    fence.ready = True
    assert worker._poll_gpu_transfer(0, engine, "io").state == AsyncKVTransferState.READY
    assert len(submitted) == 1
    assert worker._host_stats["gpu_direct_read_bytes"] == (
        32768 * (layer_range[1] - layer_range[0]))


@pytest.mark.parametrize("dense", [False, True])
def test_host_write_waits_for_d2h_then_uses_existing_native_request(
        worker, request, dense):
    if dense:
        request.getfixturevalue("dense_writeback")
    key = (0, "r", 0, 7)
    ready = Fence()
    worker._host_staged_blocks.add(key)
    worker._pending_gpu_to_host[key] = ready
    request = AsyncKVTransferRequest(
        request_id="write", seq_group_id="r", reservation_id="reservation",
        operation=AsyncKVTransferOperation.WRITE,
        priority=AsyncKVTransferPriority.DEFERRED_WRITE,
        logical_blocks=(LogicalBlockKey(0, 7),), block_mapping=((7, 90),),
        layer_range=(0, 1), destination="host")
    engine = worker.cache_engine[0]
    calls = []
    engine.submit_async_kv_transfer = lambda *args, **kwargs: (
        calls.append(kwargs) or AsyncKVTransferEvent("write", AsyncKVTransferState.READY))
    mapping = torch.tensor(request.block_mapping)
    assert worker._submit_gpu_transfer(0, engine, request, mapping).state == AsyncKVTransferState.PENDING
    assert not calls
    ready.ready = True
    assert worker._poll_gpu_transfer(0, engine, "write").state == AsyncKVTransferState.READY
    assert calls == [{"layer_range": (0, 1), "destination": "host"}]
    assert worker._host_stats["host_to_ssd_submit_count"] == 1


def test_rewind_remains_explicitly_rejected(worker):
    from array import array
    from vllm.sequence import SequenceData, SequenceGroupMetadata
    from vllm import SamplingParams
    worker._host_staging_owner = (0, "r")
    worker._seq_group_metadata_cache = {}
    worker._prefetch_runtime = SimpleNamespace(forget_seq_groups=lambda ids: None)
    worker._backing_forward[0, "r"] = ((3, 4), 32, 33, False)
    data = SequenceData(array("l", range(32)))
    metadata = SequenceGroupMetadata(
        request_id="r", is_prompt=True, seq_data={0: data},
        sampling_params=SamplingParams(max_tokens=8), block_tables={0: [3, 4]},
        token_chunk_size=1)
    with pytest.raises(RuntimeError, match="request rewind"):
        worker._prepare_host_backing_forward(SimpleNamespace(
            virtual_engine=0, finished_requests_ids=[],
            seq_group_metadata_list=[metadata]))


@pytest.mark.parametrize("other_window", [False, True])
def test_shared_read_window_identity_and_targeted_wait(worker, other_window):
    from dataclasses import replace
    worker._host_kv_directory = SharedHostKVDirectory(4)
    submitted = []
    ready = set()
    engine = worker.cache_engine[0]
    engine.submit_async_kv_transfer = lambda rid, *args, **kwargs: (
        submitted.append(rid) or AsyncKVTransferEvent(rid, AsyncKVTransferState.PENDING))
    engine.poll_async_kv_transfer = lambda rid: AsyncKVTransferEvent(
        rid, AsyncKVTransferState.READY if rid in ready else AsyncKVTransferState.PENDING)
    source = AsyncKVTransferRequest(
        request_id="producer", seq_group_id="a", reservation_id="reservation",
        operation=AsyncKVTransferOperation.READ, block_mapping=((50, 0),),
        logical_blocks=(LogicalBlockKey(0, 0),),
        priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(0, 4), destination="host", sparse_page_index_key="shared",
        consumer_local_block_start=4)
    waiter = replace(source, request_id="waiter", seq_group_id="b",
                     layer_range=(4, 8) if other_window else (0, 4))
    for request in (source, waiter):
        worker._submit_gpu_transfer(0, engine, request, torch.tensor(request.block_mapping))
    assert submitted == (["producer", "waiter"] if other_window else ["producer"])
    ready.add("producer")
    if other_window:
        worker._poll_host_transfers(0)
        assert not worker.host_blocks_ready(0, "b", 4, (0,))
        ready.add("waiter")
    assert worker.wait_for_host_blocks(0, "b", 4 if other_window else 0, (0,), 0.1)


def test_shared_host_completion_does_not_complete_native_gpu(worker):
    from dataclasses import replace
    worker._host_kv_directory = SharedHostKVDirectory(4)
    ready = {"producer"}
    polled = []
    engine = worker.cache_engine[0]
    engine.submit_async_kv_transfer = lambda rid, *args, **kwargs: AsyncKVTransferEvent(
        rid, AsyncKVTransferState.PENDING)
    def poll(rid):
        polled.append(rid)
        return AsyncKVTransferEvent(rid, AsyncKVTransferState.READY if rid in ready else AsyncKVTransferState.PENDING)
    engine.poll_async_kv_transfer = poll
    source = AsyncKVTransferRequest(
        request_id="producer", seq_group_id="a", reservation_id="reservation",
        operation=AsyncKVTransferOperation.READ, block_mapping=((50, 0),),
        logical_blocks=(LogicalBlockKey(0, 0),),
        priority=AsyncKVTransferPriority.CRITICAL_READ,
        layer_range=(0, 4), destination="host", sparse_page_index_key="shared",
        consumer_local_block_start=4)
    mixed = replace(source, request_id="mixed", seq_group_id="b", destination="mixed",
                    block_mapping=((51, 1),), logical_blocks=(LogicalBlockKey(1, 1),),
                    host_block_mapping=((50, 0),))
    for request in (source, mixed):
        worker._submit_gpu_transfer(0, engine, request, torch.tensor(request.block_mapping))
    worker._forget_host_staging(0, ("a",))
    assert (0, "producer") in worker._host_async_kv_transfers
    events = worker._poll_host_transfers(0, {"mixed"})
    assert next(e for e in events if e.request_id == "mixed").state == AsyncKVTransferState.PENDING
    assert "mixed" in polled
    ready.add("mixed")
    event = worker._poll_gpu_transfer(0, engine, "mixed")
    assert event.state == AsyncKVTransferState.READY
    assert worker.host_blocks_ready(0, "b", 0, (0,))
    assert not worker._host_async_kv_transfers


def test_prefix_store_keeps_populated_host_identity(worker):
    worker._host_kv_directory = SharedHostKVDirectory(4)
    worker._host_request_prefix_keys.clear()
    worker._host_request_prefix_limits.clear()
    old_key = worker._host_cache_key(0, "r", 0)
    slot = worker._host_kv_directory.acquire(old_key, (0, "r"))
    worker._host_kv_directory.begin_load(old_key, (0,))
    worker._host_kv_directory.finish_load(old_key, (0,), success=True)
    worker._host_ready_blocks.add((0, "r", 0, 0))
    engine = worker.cache_engine[0]
    copied = []
    engine.submit_async_kv_transfer = lambda rid, op, mapping, **kwargs: (
        copied.append(mapping.tolist()) or AsyncKVTransferEvent(rid, AsyncKVTransferState.PENDING))
    request = AsyncKVTransferRequest(
        request_id="write", seq_group_id="r", reservation_id="reservation",
        operation=AsyncKVTransferOperation.WRITE, priority=AsyncKVTransferPriority.DEFERRED_WRITE,
        logical_blocks=(LogicalBlockKey(0, 0),), block_mapping=((0, 90),),
        layer_range=(0, 1), destination="host", sparse_page_index_key="published-prefix",
        consumer_num_blocks=1)
    worker._submit_gpu_transfer(0, engine, request, torch.tensor(request.block_mapping))
    assert copied == [[[slot, 90]]]
    assert worker._host_cache_key(0, "r", 0) == old_key
    assert worker._host_kv_directory.lookup(("published-prefix", 0)) is None


def test_batch_correction_slices_different_query_lengths(worker):
    from vllm.core.custom_schedulers.hierarchical_io.barrier import activate_layer_barrier
    seen = []
    worker._correct_hierarchical_layer_one = lambda ve, ids, layer, query: (
        seen.append((ids, query.clone())) or (layer,))
    query = torch.arange(12).reshape(6, 1, 2)
    with activate_layer_barrier(lambda *args: None, virtual_engine=0,
                                request_ids=("a", "b"),
                                query_lengths_by_request={"a": 5, "b": 1}):
        result = worker._correct_hierarchical_layer(0, ("a", "b"), 2, query)
    assert list(result.by_request) == ["a", "b"]
    assert torch.equal(seen[0][1], query[:5])
    assert torch.equal(seen[1][1], query[5:])


def test_mixed_window_reserves_common_slots_across_layer_occupancy(worker, monkeypatch):
    monkeypatch.setattr(worker, "_uses_bounded_slots", lambda: True)
    worker._host_kv_directory = SharedHostKVDirectory(8)
    engine = worker.cache_engine[0]
    engine.num_gpu_blocks = 8
    _set_gpu_slot(worker, (0, "previous", 0, 7), 0)
    _set_gpu_slot(worker, (0, "previous", 1, 8), 1)
    submitted = []
    engine.submit_async_kv_transfer = lambda rid, op, mapping, **kwargs: (
        submitted.append(mapping.tolist()) or AsyncKVTransferEvent(rid, AsyncKVTransferState.PENDING))
    request = AsyncKVTransferRequest(
        request_id="mixed", seq_group_id="next", reservation_id="reservation",
        operation=AsyncKVTransferOperation.READ, priority=AsyncKVTransferPriority.CRITICAL_READ,
        logical_blocks=(LogicalBlockKey(1, 4),), block_mapping=((50, -1),),
        layer_range=(0, 2), destination="mixed")
    worker._submit_gpu_transfer(0, engine, request, torch.tensor(request.block_mapping))
    assert submitted == [[[50, 2]]]
    assert _get_gpu_slot(worker, (0, "next", 0, 4)) == 2
    assert _get_gpu_slot(worker, (0, "next", 1, 4)) == 2
    assert worker._gpu_reserved_slots[0, 0] == {0, 2}
    assert worker._gpu_reserved_slots[0, 1] == {1, 2}


@pytest.mark.parametrize('completed', [False, True])
def test_shared_h2d_binds_one_slot_and_one_source_use(worker, monkeypatch, completed):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    worker.cache_engine[0].num_gpu_blocks = 4
    worker._host_kv_directory = SharedHostKVDirectory(2)
    host_key = ('same-prefix', 0)
    worker._host_kv_directory.acquire(host_key, (0, 'a'))
    worker._host_kv_directory.begin_load(host_key, (0,))
    worker._host_kv_directory.finish_load(host_key, (0,), True)
    copies = []
    event = Fence(completed)
    worker.cache_engine[0].copy_host_blocks_to_gpu_async = (
        lambda layer, mapping, fences: copies.append(mapping.tolist()) or event)
    for request_id in ('a', 'b'):
        worker._host_request_prefix_keys[0, request_id] = 'same-prefix'
        worker._host_request_prefix_limits[0, request_id] = 1
        worker._backing_forward[0, request_id] = ((0, 1), 16, 17, False)
        worker._reserve_gpu_slots(0, request_id, 0, (0,))
        table = worker._layer_block_table(0, request_id, 0, 2)
        worker.copy_host_blocks_to_gpu_async(0, request_id, 0, ((0, table[0]),))
        if completed:
            worker._consume_host_copies(0, request_id, 0, (0,))
    assert copies == [[[0, 0]]]
    assert worker._gpu_slot_mappings[0, 'a', 0] == {0: 0}
    assert worker._gpu_slot_mappings[0, 'b', 0] == {0: 0}
    assert worker._gpu_reserved_slots[0, 0] == {0}
    assert worker._host_kv_directory._entries[host_key].in_flight == 1
    worker._forget_host_staging(0, ('a',))
    event.ready = True
    worker._consume_host_copies(0, 'b', 0, (0,))
    worker._poll_host_cache_uses(0)
    assert worker._host_kv_directory._entries[host_key].in_flight == 0
    assert worker.gpu_blocks_ready(0, 'b', 0, (0,)) == (0,)
    assert worker._gpu_reserved_slots[0, 0] == {0}
    worker._forget_host_staging(0, ('a', 'b'))
    assert not worker._gpu_reserved_slots[0, 0]


@pytest.mark.parametrize('unrelated', [0, 10000])
def test_backup_uses_canonical_lookup_without_request_record_scan(worker, monkeypatch, unrelated):
    class NoIteration(set):
        def __iter__(self):
            pytest.fail('backup must not scan global ready records')
    worker._host_kv_directory = SharedHostKVDirectory(3)
    for block in range(3):
        key = worker._host_cache_key(0, 'r', block)
        worker._host_kv_directory.acquire(key, (0, 'r'))
    key = worker._host_cache_key(0, 'r', 0)
    worker._host_kv_directory.begin_load(key, (0,))
    worker._host_kv_directory.finish_load(key, (0,), True)
    key = worker._host_cache_key(0, 'r', 1)
    worker._host_kv_directory.begin_load(key, (0,))
    worker._host_ready_blocks = NoIteration((0, 'other', 19, i) for i in range(unrelated))
    worker._backing_forward[0, 'r'] = ((0, 1, 2), 32, 33, False)
    for block in range(3):
        worker._mark_gpu_blocks_ready(0, 'r', 0, (block,), ((block, block),))
    queried = []
    ready = worker._host_kv_directory.ready
    monkeypatch.setattr(worker._host_kv_directory, 'ready',
                        lambda key, layers: queried.append(key) or ready(key, layers))
    copies = []
    worker.cache_engine[0].copy_gpu_blocks_to_host_async = (
        lambda layer, mapping, fences: copies.append(mapping.tolist()) or Fence())
    worker._back_up_layer(0, ('r',), 0, Fence())
    assert queried == [('prefix', 0), ('prefix', 1)]
    assert copies == [[[2, 2]]]


@pytest.mark.parametrize('loading', [False, True])
def test_prediction_uses_cpu_producer_without_second_ssd_read(worker, monkeypatch, loading):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    engine = worker.cache_engine[0]
    engine.num_gpu_blocks = 8
    worker._host_kv_directory = SharedHostKVDirectory(4)
    key = ('same', 0)
    worker._host_kv_directory.acquire(key, (0, 'cpu'))
    worker._host_kv_directory.begin_load(key, (0, 1, 2, 3))
    if not loading:
        worker._host_kv_directory.finish_load(key, (0, 1, 2, 3), True)
    else:
        worker._host_async_kv_transfers[0, 'cpu-read'] = ('cpu-read', 'cpu', (0,), (0, 4))
        worker._host_transfer_cache_keys[0, 'cpu-read'] = (key,)
    cpu_ready = [False]
    engine.poll_async_kv_transfer = lambda rid: AsyncKVTransferEvent(
        rid, AsyncKVTransferState.READY if cpu_ready[0] else AsyncKVTransferState.PENDING,
        host_ready=cpu_ready[0])
    submitted, copies = [], []
    engine.submit_async_kv_transfer = lambda *args, **kwargs: submitted.append(args)
    event = Fence()
    engine.copy_host_blocks_to_gpu_async = lambda layer, mapping, fences: (
        copies.append((layer, mapping.tolist())) or event)
    for rid in ('a', 'b'):
        request = AsyncKVTransferRequest(
            request_id=rid + '-read', seq_group_id=rid, reservation_id=rid,
            operation=AsyncKVTransferOperation.READ, priority=AsyncKVTransferPriority.CRITICAL_READ,
            block_mapping=((10, -1),), logical_blocks=(LogicalBlockKey(0, 0),),
            layer_range=(0, 4), sparse_page_index_key='same', consumer_num_blocks=2,
            destination='mixed')
        outcome = worker._submit_gpu_transfer(0, engine, request, torch.tensor(request.block_mapping))
        assert outcome.state == AsyncKVTransferState.PENDING
        assert not outcome.gpu_ready
    assert not submitted
    if loading:
        assert not copies
        cpu_ready[0] = True
    worker._poll_gpu_transfer(0, engine, 'b-read')
    assert [layer for layer, _ in copies] == [0, 1, 2, 3]
    assert all(mapping == [[0, 0]] for _, mapping in copies)
    event.ready = True
    outcome = worker._poll_gpu_transfer(0, engine, 'b-read')
    assert outcome.state == AsyncKVTransferState.READY
    assert outcome.gpu_ready
    for layer in range(4):
        assert worker._layer_block_table(0, 'a', layer, 1) == (0,)
        assert worker._layer_block_table(0, 'b', layer, 1) == (0,)
    worker._poll_host_cache_uses(0)
    assert worker._host_kv_directory._entries[key].in_flight == 0


def test_partial_layer_cpu_hit_only_submits_remaining_ssd_range(worker, monkeypatch):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    engine = worker.cache_engine[0]
    engine.num_gpu_blocks = 8
    worker._host_kv_directory = SharedHostKVDirectory(4)
    key = ('same', 0)
    worker._host_kv_directory.acquire(key, (0, 'old'))
    worker._host_kv_directory.begin_load(key, (0, 1))
    worker._host_kv_directory.finish_load(key, (0, 1), True)
    copies, reads = [], []
    engine.copy_host_blocks_to_gpu_async = lambda layer, mapping, fences: (
        copies.append(layer) or Fence(True))
    engine.submit_async_kv_transfer = lambda rid, op, mapping, **kwargs: (
        reads.append((kwargs['layer_range'], mapping.tolist())) or
        AsyncKVTransferEvent(rid, AsyncKVTransferState.READY, gpu_ready=True))
    request = AsyncKVTransferRequest(
        request_id='read', seq_group_id='r', reservation_id='r',
        operation=AsyncKVTransferOperation.READ, priority=AsyncKVTransferPriority.CRITICAL_READ,
        block_mapping=((10, -1),), logical_blocks=(LogicalBlockKey(0, 0),),
        layer_range=(0, 4), sparse_page_index_key='same', consumer_num_blocks=2)
    result = worker._submit_gpu_transfer(0, engine, request, torch.tensor(request.block_mapping))
    assert result.state == AsyncKVTransferState.READY
    assert copies == [0, 1]
    assert reads == [((2, 4), [[10, 0]])]
    assert worker._host_stats['gpu_direct_read_bytes'] == 2 * 32768


def test_cpu_waiter_progresses_gpu_backing_without_model_forward(worker, monkeypatch):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    engine = worker.cache_engine[0]
    engine.num_gpu_blocks = 8
    worker._host_kv_directory = SharedHostKVDirectory(4)
    for rid in ('producer', 'consumer'):
        worker._host_request_prefix_keys[0, rid] = 'same'
        worker._host_request_prefix_limits[0, rid] = 1
    identity = (0, 'same', 0, 0)
    worker._gpu_shared_blocks[identity] = module._SharedGPUBlock(
        0, 'gpu-read', 'producer', references={'producer'})
    engine.poll_async_kv_transfer = lambda rid: AsyncKVTransferEvent(
        rid, AsyncKVTransferState.READY, gpu_ready=True)
    copies = []
    ready = Fence()
    engine.copy_gpu_blocks_to_host_async = lambda layer, mapping, fences: (
        copies.append(mapping.tolist()) or ready)
    request = AsyncKVTransferRequest(
        request_id='cpu-read', seq_group_id='consumer', reservation_id='r',
        operation=AsyncKVTransferOperation.READ, priority=AsyncKVTransferPriority.CRITICAL_READ,
        block_mapping=(), logical_blocks=(), host_block_mapping=((10, 0),),
        layer_range=(0, 1), sparse_page_index_key='same', consumer_num_blocks=2, destination='mixed')
    worker._submit_gpu_transfer(0, engine, request, torch.empty((0, 2), dtype=torch.int64))
    assert not worker._host_kv_directory.loading(('same', 0), 0)
    worker._poll_host_transfers(0)
    assert copies == [[[0, 0]]]
    assert worker._host_kv_directory.loading(('same', 0), 0)
    worker._poll_host_transfers(0)
    assert len(copies) == 1
    ready.ready = True
    assert worker._poll_host_transfers(0)[0].state == AsyncKVTransferState.READY
    assert worker._host_kv_directory.ready(('same', 0), (0,))


def test_deferred_gpu_producer_does_not_wait_on_itself(worker, monkeypatch):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    worker._host_kv_directory = SharedHostKVDirectory(2)
    request = AsyncKVTransferRequest(
        request_id='gpu-read', seq_group_id='r', reservation_id='r',
        operation=AsyncKVTransferOperation.READ, priority=AsyncKVTransferPriority.CRITICAL_READ,
        block_mapping=((10, 0),), logical_blocks=(LogicalBlockKey(0, 0),), layer_range=(0, 4))
    for _ in range(2):
        prepared, mapping = worker._prepare_shared_gpu_request(0, request, torch.tensor(request.block_mapping))
        assert prepared.block_mapping == ((10, 0),)
        assert not worker._gpu_shared_waits


def test_shared_replica_invalidated_when_aliased_region_is_written(worker, monkeypatch):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    worker._gpu_shared_blocks[0, 'prefix', 0, 0] = module._SharedGPUBlock(
        0, 'old', 'r', state=AsyncKVTransferState.READY, references={'r'})
    worker._bind_gpu_slot((0, 'r', 0), 0, 0)
    worker._gpu_destination_owners[0, 0, 0] = (0, 'r', 0, 0)
    worker._set_gpu_resident((0, 'r', 0, 0), 0)
    worker._bind_gpu_slot((0, 'r', 8), 1, 0)
    worker._mark_gpu_blocks_ready(0, 'r', 8, (1,), ((1, 0),))
    assert worker._shared_gpu_entry(0, 'r', 0, 0) is None
    assert worker.gpu_blocks_ready(0, 'r', 0, (0,)) == ()
    assert worker.gpu_blocks_ready(0, 'r', 8, (1,)) == (1,)


def test_shared_h2d_event_failure_is_visible_to_all_waiters(worker):
    class FailedEvent:
        def query(self):
            raise RuntimeError('copy failed')
    identity = (0, 'prefix', 0, 0)
    entry = module._SharedGPUBlock(0, '', 'r', references={'r', 'other'}, h2d_event=FailedEvent())
    worker._gpu_shared_blocks[identity] = entry
    for rid in ('first-wait', 'second-wait'):
        worker._gpu_shared_waits[0, rid] = (identity,)
        result = worker._poll_shared_gpu_wait(0, worker.cache_engine[0], rid, 'window')
        assert result.state == AsyncKVTransferState.ERROR
    assert entry.state == AsyncKVTransferState.ERROR
    assert entry.references == {'r', 'other'}


def test_split_window_defers_remaining_fragments_until_native_slot_frees(worker, monkeypatch):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    engine = worker.cache_engine[0]
    engine.num_gpu_blocks = 8
    engine.granulekv_connector.available_request_slots = 0
    worker._host_kv_directory = SharedHostKVDirectory(4)
    submitted = []
    engine.submit_async_kv_transfer = lambda rid, op, mapping, **kwargs: (
        submitted.append(rid) or AsyncKVTransferEvent(rid, AsyncKVTransferState.READY, gpu_ready=True))
    request = AsyncKVTransferRequest(
        request_id='remaining', seq_group_id='r', reservation_id='r',
        operation=AsyncKVTransferOperation.READ, priority=AsyncKVTransferPriority.CRITICAL_READ,
        block_mapping=((10, -1),), logical_blocks=(LogicalBlockKey(0, 0),), layer_range=(0, 1))
    event = worker._submit_gpu_transfer(0, engine, request, torch.tensor(request.block_mapping))
    assert event.state == AsyncKVTransferState.PENDING
    assert not submitted
    assert not worker._gpu_pending_transfers
    engine.granulekv_connector.available_request_slots = 1
    event = worker._poll_gpu_transfer(0, engine, 'remaining')
    assert event.state == AsyncKVTransferState.READY
    assert submitted == ['remaining']
    assert not worker._deferred_gpu_transfers
    assert not worker._gpu_shared_waits


def test_background_host_completion_cleans_ready_gpu_wait_ledger(worker):
    identity = (0, 'prefix', 0, 0)
    worker._gpu_shared_blocks[identity] = module._SharedGPUBlock(
        0, 'producer', 'r', state=AsyncKVTransferState.READY, references={'r'})
    worker._gpu_shared_waits[0, 'waiter'] = (identity,)
    worker._host_async_kv_transfers[0, 'waiter'] = ('waiter', 'r', (), (0, 1))
    worker._host_completed_transfer_events[0, 'waiter'] = AsyncKVTransferEvent(
        'waiter', AsyncKVTransferState.READY, gpu_ready=True, host_ready=True)
    assert worker._poll_host_transfers(0)[0].state == AsyncKVTransferState.READY
    assert not worker._gpu_shared_waits
    assert not worker._host_async_kv_transfers


def test_host_read_preserves_order_and_publishes_only_ready_keys(worker, monkeypatch):
    directory = SharedHostKVDirectory(8)
    worker._host_kv_directory = directory
    layers = (2, 4)
    key = lambda block: ("prefix", block)
    for block in (5, 1):
        directory.acquire(key(block), (0, "producer"))
        directory.begin_load(key(block), range(*layers))
    directory.finish_load(key(5), range(*layers), True)
    gpu = SimpleNamespace(state=AsyncKVTransferState.PENDING,
                          references={"gpu-producer"})
    monkeypatch.setattr(worker, "_shared_gpu_entry",
                        lambda ve, req, layer, block: gpu if block == 7 else None)
    # Insertion order of matching producers is part of the existing contract.
    for name, keys, window, ve in (
            ("wrong-layer", (key(1),), (4, 6), 0),
            ("first", (key(1),), layers, 0),
            ("unrelated", (key(4),), layers, 0),
            ("second", (key(1),), layers, 0),
            ("other-engine", (key(1),), layers, 1)):
        worker._host_transfer_cache_keys[ve, name] = keys
        worker._host_async_kv_transfers[ve, name] = (name, "producer", (), window)
    request = SimpleNamespace(request_id="read", seq_group_id="r")
    mapped, missing = worker._prepare_host_read(
        0, request, ((90, 3), (80, 5), (70, 1), (60, 7), (50, 2)), layers)
    assert missing == (3, 2)
    assert mapped == ((90, directory.lookup(key(3))),
                      (50, directory.lookup(key(2))))
    transfer = (0, "read")
    assert worker._host_transfer_cache_keys[transfer] == (key(3), key(2))
    assert worker._host_transfer_pending_cache_keys[transfer] == (
        key(3), key(1), key(7), key(2))
    assert worker._host_transfer_wait_keys[transfer] == (key(1), key(7))
    assert worker._host_transfer_gpu_wait_keys[transfer] == (key(7),)
    assert worker._host_transfer_waiters[transfer] == ((0, "first"), (0, "second"))
    assert gpu.references == {"gpu-producer", "r"}
    assert directory._entries[key(7)].in_flight == 0
    assert directory._entries[key(7)].loading_layers == set()
    assert all(directory._entries[key(b)].in_flight == 1 for b in (3, 1, 2))
    assert all((0, "r") in directory._entries[key(b)].owners for b in (3, 5, 1, 7, 2))

    finished = []
    original_finish = directory.finish_load

    def finish(cache_key, layer_indices, success):
        finished.append(cache_key)
        original_finish(cache_key, layer_indices, success)

    monkeypatch.setattr(directory, "finish_load", finish)
    worker._mark_host_ready(0, ("read", "r", missing, layers))
    assert finished == [key(3), key(2)]
    assert worker._host_transfer_pending_cache_keys[transfer] == (key(1), key(7))
    assert worker._host_ready_blocks == {
        (0, "r", layer, b) for layer in range(*layers) for b in (5, 3, 2)}
    assert all(directory._entries[key(b)].in_flight == 0 for b in (3, 2))
    assert directory._entries[key(1)].in_flight == 1
    # Only the real producer completes its DMA; a waiter must not finish it twice.
    directory.finish_load(key(1), range(*layers), True)
    directory.begin_load(key(7), range(*layers))
    directory.finish_load(key(7), range(*layers), True)
    finished.clear()
    worker._mark_host_ready(0, ("read", "r", (), layers))
    assert finished == []
    assert transfer not in worker._host_transfer_pending_cache_keys
    assert worker._host_ready_blocks == {
        (0, "r", layer, b) for layer in range(*layers) for b in (5, 3, 1, 7, 2)}
    assert all(entry.in_flight == 0 for entry in directory._entries.values())


@pytest.mark.parametrize("size", [2048, 8192])
@pytest.mark.parametrize("state", ["missing", "ready", "loading"])
def test_host_membership_work_is_linear(worker, monkeypatch, size, state):
    operations = defaultdict(int)

    class CountedKey(tuple):
        def __hash__(self):
            operations["hash"] += 1
            return tuple.__hash__(self)

        def __eq__(self, other):
            operations["equal"] += 1
            return tuple.__eq__(self, other)

    keys = tuple(CountedKey(("prefix", b)) for b in range(size))
    monkeypatch.setattr(worker, "_host_cache_key", lambda ve, req, b: keys[b])
    monkeypatch.setattr(worker, "_shared_gpu_entry", lambda *args: None)
    directory = worker._host_kv_directory
    monkeypatch.setattr(directory, "ready", lambda key, layers: state == "ready")
    monkeypatch.setattr(directory, "loading", lambda key, layer: state == "loading")
    # Worst-case producer matching: no overlap, so linear tuple search would
    # compare every waiter against every producer key.
    worker._host_transfer_cache_keys[0, "producer"] = tuple(
        CountedKey(("other", b)) for b in range(size))
    worker._host_async_kv_transfers[0, "producer"] = ("producer", "other", (), (0, 1))
    mapped, missing = worker._prepare_host_read(
        0, SimpleNamespace(request_id="read", seq_group_id="r"),
        tuple((b + 100, b) for b in range(size)), (0, 1))
    assert missing == (tuple(range(size)) if state == "missing" else ())
    assert mapped == (tuple((b + 100, b) for b in range(size))
                      if state == "missing" else ())
    assert worker._host_transfer_waiters[0, "read"] == ()
    assert sum(operations.values()) <= 8 * size

    # Measure publication independently, including an ordered READY subset.
    for partial in (False, True):
        worker._host_transfer_cache_keys.pop((0, "read"), None)
        worker._host_transfer_pending_cache_keys[0, "read"] = keys
        monkeypatch.setattr(directory, "ready",
                            lambda key, layers: not partial or key[1] % 2 == 0)
        operations.clear()
        worker._mark_host_ready(0, ("read", "r", (), (0, 1)))
        expected = tuple(key for key in keys if partial and key[1] % 2)
        assert worker._host_transfer_pending_cache_keys.get((0, "read"), ()) == expected
        assert sum(operations.values()) <= 8 * size


@pytest.mark.parametrize('order', [('a', 'b'), ('b', 'a')])
def test_cleanup_collects_remaining_slots_once_per_layer(worker, monkeypatch, order):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    visits = defaultdict(int)

    class CountedMapping(dict):
        def values(self):
            visits['values'] += 1
            return super().values()

    for layer in (0, 1):
        for rid, mappings in (
                ('a', {i: 2 * i for i in range(64)}),
                ('b', {i: 2 * i for i in range(32)} | {100: 129})):
            worker._gpu_slot_mappings[0, rid, layer] = CountedMapping(mappings)
        worker._gpu_reserved_slots[0, layer] = set(range(0, 128, 2)) | {129}
    # Another engine must neither retain nor lose this engine's slots.
    worker._gpu_slot_mappings[1, 'other', 0] = CountedMapping({0: 126})
    worker._gpu_reserved_slots[1, 0] = {126}
    first, last = order
    worker._forget_host_staging(0, (first,))
    assert visits['values'] == 4
    for layer in (0, 1):
        assert worker._gpu_reserved_slots[0, layer] == set(
            dict.values(worker._gpu_slot_mappings[0, last, layer]))
    visits.clear()
    worker._forget_host_staging(0, (last,))
    assert visits['values'] == 2
    assert all(not worker._gpu_reserved_slots[0, layer] for layer in (0, 1))
    assert worker._gpu_reserved_slots[1, 0] == {126}


@pytest.mark.parametrize('order', [('a', 'b'), ('b', 'a')])
def test_correction_builds_table_after_shared_rebind_only(worker, monkeypatch, order):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    worker.cache_engine[0].num_gpu_blocks = 16
    worker._prefetch_runtime.prediction_state = lambda *args: None
    monkeypatch.setattr(module, 'select_actual_sparse_blocks_device',
                        lambda *args: SimpleNamespace(history_blocks=(0, 2), attention=None))
    table_calls = []
    original_table = worker._layer_block_table

    def build(ve, rid, layer, count):
        table_calls.append((rid, layer))
        return original_table(ve, rid, layer, count)

    monkeypatch.setattr(worker, '_layer_block_table', build)

    def restore(ve, rid, layer, mapping, blocks):
        assert mapping is worker._gpu_slot_mappings[ve, rid, layer]
        assert blocks == (0, 2)
        # Simulate the existing READY/LOADING binding replacing provisional
        # read slots, leaving the request's write slot private.
        mapping[0], mapping[2] = 10 + layer, 12 + layer

    monkeypatch.setattr(worker, '_restore_backing_batch',
                        lambda ve, layer, requests: [restore(ve, rid, layer, *values)
                            for rid, values in requests.items()])
    for layer in (0, 1):
        for rid in order:
            worker._backing_forward[0, rid] = ((99,) * 4, 48, 49, False)
            result = worker._correct_bounded_history(
                0, (rid,), layer, torch.empty((1, 28, 128)))
            expected = original_table(0, rid, layer, 4)
            assert expected[1] == -1
            assert expected[0] == 10 + layer and expected[2] == 12 + layer
            assert result.block_table == (tuple(expected[b] for b in (0, 2, 3)),)
            assert result.slot_mapping == (expected[3] * 16,)
    assert table_calls == []  # No full logical table on the compact read path.


@pytest.mark.parametrize('count', [64, 8192])
@pytest.mark.parametrize('bounded', [False, True])
def test_backup_mode_and_resident_lookup_do_not_scale_with_blocks(
        worker, monkeypatch, count, bounded):
    calls = defaultdict(int)

    def mode():
        calls['mode'] += 1
        return bounded

    class ResidentDirectory(dict):
        def get(self, key, default=None):
            calls['resident'] += 1
            return super().get(key, default)

    monkeypatch.setattr(worker, '_uses_bounded_slots', mode)
    worker._gpu_resident_blocks = ResidentDirectory()
    for request in ('a', 'b'):
        prefix = (0, request, 0)
        worker._backing_forward[0, request] = (
            tuple(range(count)), count * 16, count * 16, False)
        worker._gpu_slot_mappings[prefix] = dict(enumerate(range(count)))
        worker._gpu_resident_blocks[prefix] = dict(enumerate(range(count)))
    worker._back_up_layer(0, ('a', 'b'), 0, Fence())
    assert calls == {'mode': 1, 'resident': 2}


def test_backup_keeps_sparse_holes_order_dirty_and_dma_refs(worker, monkeypatch):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    directory = SharedHostKVDirectory(8)
    worker._host_kv_directory = directory
    # One unmapped hole, non-contiguous physical slots, and a partial dirty tail.
    worker._backing_forward[0, 'r'] = ((99,) * 5, 64, 65, False)
    worker._gpu_slot_mappings[0, 'r', 0] = {0: 7, 2: 3, 3: 9, 4: 5}
    resident = {0: 7, 2: 3, 3: 9}
    worker._gpu_resident_blocks[0, 'r', 0] = resident
    for block, slot in resident.items():
        worker._gpu_destination_owners[0, 0, slot] = (0, 'r', 0, block)
    # Existing READY and LOADING history must not acquire another writer.
    for block in (0, 3):
        key = worker._host_cache_key(0, 'r', block)
        directory.acquire(key, (0, 'producer'))
        directory.begin_load(key, (0,))
    directory.finish_load(worker._host_cache_key(0, 'r', 0), (0,), True)
    copies = []
    released, completed = Fence(True), Fence()
    worker.cache_engine[0].copy_gpu_blocks_to_host_async = (
        lambda layer, mapping, events:
        copies.append((layer, mapping.tolist(), events)) or completed)
    worker._back_up_layer(0, ('r',), 0, released)
    assert worker._gpu_resident_blocks[0, 'r', 0] is resident
    assert resident[4] == 5  # The cached reference includes dirty publication.
    expected_keys = [worker._host_cache_key(0, 'r', b) for b in (2, 4)]
    assert copies == [(0, [[3, directory.lookup(expected_keys[0])],
                           [5, directory.lookup(expected_keys[1])]], (released,))]
    assert list(worker._pending_gpu_to_host) == [(0, 'r', 0, 2), (0, 'r', 0, 4)]
    assert (0, 0, -1) not in worker._gpu_region_release_events
    assert worker._gpu_region_release_events[0, 0, 7] == ('r', released)
    for key in expected_keys:
        assert directory._entries[key].in_flight == 1
        assert directory._entries[key].owners == {(0, 'r')}
    completed.ready = True
    worker._poll_gpu_to_host_backing(0)
    assert all(directory._entries[key].in_flight == 0 for key in expected_keys)
    assert directory._entries[worker._host_cache_key(0, 'r', 3)].in_flight == 1
    assert not worker._pending_gpu_to_host


def test_h2d_poll_queries_each_event_once_and_releases_each_source(worker):
    class CountedFence(Fence):
        calls = 0

        def query(self):
            self.calls += 1
            return super().query()

    directory = worker._host_kv_directory = SharedHostKVDirectory(3)
    delayed, ready = CountedFence(), CountedFence(ready=True)
    for block, event in enumerate((delayed, delayed, ready)):
        host_key = ("prefix", block)
        directory.acquire(host_key, (0, "producer"))
        directory.acquire(host_key, (0, "consumer"))
        directory.begin_use(host_key)
        worker._pending_h2d_transfers[0, "producer", 0, block] = (
            module._PendingHostCopy(block, event, True))
        worker._inflight_h2d_sources.append((0, event, (host_key,)))
        # Shared waiters own no additional CPU source reference.
        worker._pending_h2d_transfers[0, "consumer", 0, block] = (
            module._PendingHostCopy(block, event, True))
    directory.release_owner((0, "producer"))
    worker._poll_host_cache_uses(0)
    assert (delayed.calls, ready.calls) == (1, 1)
    assert [directory._entries["prefix", b].in_flight for b in range(3)] == [1, 1, 0]
    delayed.ready = True
    worker._poll_host_cache_uses(0)
    worker._poll_host_cache_uses(0)
    assert (delayed.calls, ready.calls) == (2, 1)
    assert all(entry.in_flight == 0 for entry in directory._entries.values())
    assert not worker._inflight_h2d_sources
    assert all(entry.owners == {(0, "consumer")} for entry in directory._entries.values())
    directory.release_owner((0, "consumer"))
    assert directory.acquire(("replacement", 0), (0, "next")) == 2


@pytest.mark.parametrize("first", ["producer", "consumer"])
def test_exit_reuses_event_queries_but_rechecks_delayed_copies(
        worker, monkeypatch, first):
    class CountedFence(Fence):
        calls = 0

        def query(self):
            self.calls += 1
            return super().query()

    mode_calls = []
    monkeypatch.setattr(module, "uses_host_kv_writeback",
                        lambda: mode_calls.append(True) or True)
    directory = worker._host_kv_directory = SharedHostKVDirectory(3)
    delayed, ready = CountedFence(), CountedFence(ready=True)
    for block, event in enumerate((delayed, delayed, ready)):
        host_key = ("prefix", block)
        directory.acquire(host_key, (0, "producer"))
        directory.acquire(host_key, (0, "consumer"))
        directory.begin_use(host_key)
        worker._inflight_h2d_sources.append((0, event, (host_key,)))
        for rid in ("producer", "consumer"):
            worker._pending_h2d_transfers[0, rid, 0, block] = (
                module._PendingHostCopy(block, event, True))
    unrelated = (0, "live", 0, 99)
    for collection in (worker._host_ready_blocks, worker._host_staged_blocks,
                       worker._host_failed_blocks):
        collection.update({(0, first, 0, 0), unrelated})
    worker._forget_host_staging(0, (first,))
    assert delayed.calls == 1
    assert (0, first) in worker._backing_retired
    assert len(worker._pending_h2d_transfers) == 6
    assert [directory._entries['prefix', b].in_flight for b in range(3)] == [1, 1, 0]
    for collection in (worker._host_ready_blocks, worker._host_staged_blocks,
                       worker._host_failed_blocks):
        assert collection == {unrelated}
    delayed.ready = True
    worker._forget_host_staging(0, (first,))
    assert (delayed.calls, ready.calls) == (2, 2)
    assert len(worker._pending_h2d_transfers) == 3
    other = "consumer" if first == "producer" else "producer"
    assert all(entry.owners == {(0, other)} for entry in directory._entries.values())
    assert all(entry.in_flight == 0 for entry in directory._entries.values())
    worker._forget_host_staging(0, (other,))
    assert (delayed.calls, ready.calls) == (3, 3)
    assert not worker._pending_h2d_transfers
    assert not worker._backing_retired
    assert all(entry.in_flight == 0 and not entry.owners
               for entry in directory._entries.values())
    worker._forget_host_staging(0, (first, other))
    assert (delayed.calls, ready.calls) == (3, 3)
    assert len(mode_calls) == 4


@pytest.mark.parametrize("late_state", [AsyncKVTransferState.PENDING,
                                        AsyncKVTransferState.READY,
                                        AsyncKVTransferState.ERROR])
def test_poll_returns_late_host_ready_without_polling_again(
        worker, monkeypatch, late_state):
    runtime = worker._prefetch_runtime = module.RollingPrefetchRuntime(
        module.RollingPrefetchConfig(enabled=True))
    for rid in ("a", "b"):
        request = AsyncKVTransferRequest(
            request_id=rid, seq_group_id=rid, reservation_id=rid,
            operation=AsyncKVTransferOperation.READ,
            priority=AsyncKVTransferPriority.CRITICAL_READ,
            block_mapping=((0, 0),), logical_blocks=(), layer_range=(0, 4),
            prefetch_plan_id=rid, prefetch_unit_index=0,
            destination="mixed", host_block_mapping=((1, 1),))
        runtime.submit_or_stage(0, request, (), lambda req, mapping:
            AsyncKVTransferEvent(req.request_id, AsyncKVTransferState.PENDING))
    polls = []

    def poll(ve, cache, rid):
        polls.append(rid)
        return AsyncKVTransferEvent(rid, AsyncKVTransferState.PENDING,
                                    gpu_ready=(rid == "a"))

    late = AsyncKVTransferEvent(
        "b", late_state, error="read failed" if late_state == AsyncKVTransferState.ERROR else None,
        gpu_ready=late_state != AsyncKVTransferState.ERROR,
        host_ready=late_state == AsyncKVTransferState.READY)

    def poll_host(ve):
        runtime.complete_request(ve, late)
        runtime.complete_request(ve, late)
        # Terminal state cannot remove the plan before its event is reported.
        assert (0, "b") in runtime._plans

    monkeypatch.setattr(worker, "_poll_gpu_transfer", poll)
    monkeypatch.setattr(worker, "_submit_gpu_transfer", lambda *a: pytest.fail(
        "event draining must not activate work"))
    monkeypatch.setattr(worker, "_poll_host_transfers", poll_host)
    monkeypatch.setattr(worker, "_log_prefetch_runtime_traces", lambda: None)
    observed = []
    monkeypatch.setattr(worker, "_observe_gpu_transfer", lambda ve, e: observed.append(e))
    events = worker.poll_async_kv_transfers(0)
    assert polls == ["a", "b"]
    assert [e.request_id for e in events] == ["a", "b"]
    assert events[-1] == late
    assert observed == events
    assert not runtime._events
    assert ((0, "b") in runtime._plans) == (late_state == AsyncKVTransferState.PENDING)
    monkeypatch.setattr(worker, "_poll_host_transfers",
                        lambda ve: runtime.complete_request(ve, late))
    assert worker.poll_async_kv_transfers(0) == []
    if late_state == AsyncKVTransferState.PENDING:
        done = AsyncKVTransferEvent("b", AsyncKVTransferState.READY,
                                    gpu_ready=True, host_ready=True)
        runtime.complete_request(0, done)
        runtime.complete_request(0, done)
        assert (0, "b") in runtime._plans
        assert runtime._drain_events(0) == (done,)
        assert (0, "b") not in runtime._plans
    assert runtime._drain_events(0) == ()


@pytest.mark.parametrize("size", [2048, 8192])
def test_empty_cleanup_does_not_visit_state(worker, monkeypatch, size):
    class UnvisitedDict(dict):
        def items(self):
            pytest.fail("empty cleanup must not create an H2D snapshot")

    class UnvisitedSet(set):
        def __iter__(self):
            pytest.fail("empty cleanup must not scan request state")

    monkeypatch.setattr(module, "uses_host_kv_writeback", lambda: pytest.fail(
        "empty cleanup must not read mode configuration"))
    worker._pending_h2d_transfers = UnvisitedDict(
        ((0, "live", 0, b), object()) for b in range(size))
    for name in ("_host_ready_blocks", "_host_staged_blocks", "_host_failed_blocks"):
        setattr(worker, name, UnvisitedSet((0, "live", 0, b) for b in range(size)))
    worker._forget_host_staging(0, ())
    assert len(worker._pending_h2d_transfers) == size
    assert len(worker._host_ready_blocks) == size


@pytest.mark.parametrize("size", [2048, 8192])
@pytest.mark.parametrize("retired", [False, True])
def test_ready_publication_is_incremental_with_pending_waiter(
        worker, monkeypatch, size, retired):
    class PublishedSet(set):
        def __init__(self):
            super().__init__()
            self.published = []

        def update(self, items):
            items = tuple(items)
            self.published.extend(items)
            super().update(items)

    worker._host_request_prefix_limits[0, "r"] = size + 1
    directory = worker._host_kv_directory = SharedHostKVDirectory(size + 1)
    waiter = ("prefix", size)
    directory.acquire(waiter, (0, "other"))
    directory.begin_load(waiter, (0, 1))
    monkeypatch.setattr(worker, "_shared_gpu_entry", lambda *args: None)
    # Waiter first in the request; publication must still put producers first.
    pairs = ((size, size),) + tuple((b, b) for b in range(size))
    _, blocks = worker._prepare_host_read(
        0, SimpleNamespace(request_id="read", seq_group_id="r"), pairs, (0, 2))
    assert blocks == tuple(range(size))
    record = ("read", "r", blocks, (0, 2))
    published = worker._host_ready_blocks = PublishedSet()
    reads = []
    monkeypatch.setattr(worker, "_record_ssd_reads", lambda *a, **kw: reads.append(a[3]))
    window_calls = []
    worker._host_prefetch_windows[0, "r"] = (0, 2)
    monkeypatch.setattr(worker, "_prefetch_next_layer", lambda ve, ids, layer, **kw:
                        window_calls.append(layer))
    if retired:
        worker._backing_retired.add((0, "r"))
    worker._mark_host_ready(0, record)
    expected = [(0, "r", layer, b) for layer in (0, 1) for b in range(size)]
    assert published.published == ([] if retired else expected)
    assert reads == [blocks]
    assert all(directory._entries["prefix", b].in_flight == 0 for b in range(size))
    assert directory._entries[waiter].in_flight == 1
    queries = []
    original_ready = directory.ready
    monkeypatch.setattr(directory, "ready", lambda key, layers:
                        queries.append(key) or original_ready(key, layers))
    # Native host completion repeats while the GPU / shared producer is pending.
    for _ in range(3):
        worker._mark_host_ready(0, record)
    assert queries == [waiter] * 3
    assert published.published == ([] if retired else expected)
    assert reads == [blocks]
    assert worker._host_stats["cpu_cache_ready_blocks"] == size
    # Producer publication must not release the other producer's source ref.
    directory.finish_load(waiter, (0, 1), True)
    worker._mark_host_ready(0, record)
    assert published.published == ([] if retired else expected + [
        (0, "r", layer, size) for layer in (0, 1)])
    assert not worker._host_transfer_pending_cache_keys
    assert all(entry.in_flight == 0 for entry in directory._entries.values())
    worker._mark_host_ready(0, record)
    assert len(queries) == 4
    assert reads == [blocks]
    assert window_calls == ([] if retired else [0, 1] * 6)


@pytest.mark.parametrize("size,transfers", [(2048, 7), (8192, 32)])
@pytest.mark.parametrize("reverse", [False, True])
def test_exit_scans_fences_once_and_preserves_unrelated_owners(
        worker, size, transfers, reverse):
    class CountedFences(dict):
        scans = 0
        visited = 0

        def items(self):
            self.scans += 1
            for item in super().items():
                self.visited += 1
                yield item

    ids = [f"io-{n}" for n in range(transfers)]
    if reverse:
        ids.reverse()
    worker._gpu_transfer_regions.update(
        ((0, tid), ("r", (0, 4), ())) for tid in ids)
    worker._gpu_transfer_regions[0, "live-io"] = ("live", (0, 4), ())
    worker._gpu_transfer_regions[1, ids[0]] = ("r", (0, 4), ())
    worker._gpu_completed_transfer_events.update(
        (key, Fence()) for key in worker._gpu_transfer_regions)
    # Request-owned fences and another engine's identically named transfer
    # must survive, just as they did in the per-transfer cleanup.
    fences = {(0, 0, n): (ids[n % transfers], Fence()) for n in range(size)}
    fences.update({(0, 1, 0): ("r", Fence()),
                   (0, 1, 1): ("live-io", Fence()),
                   (1, 0, 0): (ids[0], Fence())})
    expected = dict(fences)
    for tid in ids:
        for slot, (owner, _) in tuple(expected.items()):
            if slot[0] == 0 and owner == tid:
                del expected[slot]
    counted = worker._gpu_region_release_events = CountedFences(fences)
    other_events = {key: event for key, event in
                    worker._gpu_completed_transfer_events.items()
                    if key[0] != 0 or key[1] not in ids}
    worker._forget_host_staging(0, ("r",))
    assert (counted.scans, counted.visited) == (1, size + 3)
    assert counted == expected
    assert worker._gpu_completed_transfer_events == other_events
    assert set(worker._gpu_transfer_regions) == set(other_events)
    # No matching transfers remain, so repeated nonempty cleanup must not
    # scan unrelated fences or remove request-owned protection.
    worker._forget_host_staging(0, ("r",))
    assert (counted.scans, counted.visited) == (1, size + 3)
    assert counted == expected


def test_exit_fence_cleanup_defers_only_request_with_pending_dma(worker):
    delayed = Fence()
    ready = Fence(ready=True)
    for tid, rid, event in (("pending-io", "pending", delayed),
                            ("done-io", "done", ready)):
        worker._gpu_transfer_regions[0, tid] = (rid, (0, 4), ())
        worker._gpu_completed_transfer_events[0, tid] = event
    pending_key = (0, "pending", 0, 0)
    worker._pending_h2d_transfers[pending_key] = module._PendingHostCopy(
        0, delayed, False)
    worker._gpu_region_release_events.update({
        (0, 0, 0): ("pending-io", delayed),
        (0, 0, 1): ("done-io", ready),
        (0, 0, 2): ("pending", delayed)})
    worker._forget_host_staging(0, ("pending", "done"))
    assert worker._backing_retired == {(0, "pending")}
    assert set(worker._gpu_transfer_regions) == {(0, "pending-io")}
    assert worker._gpu_completed_transfer_events == {(0, "pending-io"): delayed}
    assert worker._gpu_region_release_events == {
        (0, 0, 0): ("pending-io", delayed),
        (0, 0, 2): ("pending", delayed)}
    assert pending_key in worker._pending_h2d_transfers
    delayed.ready = True
    worker._forget_host_staging(0, ("pending",))
    assert not worker._backing_retired
    assert not worker._gpu_transfer_regions
    assert not worker._gpu_completed_transfer_events
    assert not worker._pending_h2d_transfers
    assert worker._gpu_region_release_events == {
        (0, 0, 2): ("pending", delayed)}


@pytest.mark.parametrize('order', [('a', 'b'), ('b', 'a')])
def test_batch_selects_before_restore_and_submits_one_h2d(worker, monkeypatch, order):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    worker.cache_engine[0].num_gpu_blocks = 4
    worker._host_kv_directory = SharedHostKVDirectory(4)
    history = ('same-prefix', 0)
    worker._host_kv_directory.acquire(history, (0, 'source'))
    worker._host_kv_directory.begin_load(history, (0,))
    worker._host_kv_directory.finish_load(history, (0,), True)
    selected, copies, waits = [], [], []
    event = Fence()
    for rid in order:
        worker._host_request_prefix_keys[0, rid] = 'same-prefix'
        worker._host_request_prefix_limits[0, rid] = 1
        worker._backing_forward[0, rid] = ((99, 99), 16, 17, False)
    monkeypatch.setattr(module, 'select_actual_sparse_blocks_device',
                        lambda rid, *a: selected.append(rid) or
                        SimpleNamespace(history_blocks=(0,), attention=None))
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: SimpleNamespace(
        wait_event=lambda e: waits.append(e)))
    def copy(layer, mapping, fences):
        assert selected == list(order)
        copies.append(mapping.tolist())
        return event
    worker.cache_engine[0].copy_host_blocks_to_gpu_async = copy
    result = worker._correct_bounded_batch(0, order, 0, torch.empty(2, 28, 128))
    assert copies == [[[0, 0]]]
    assert waits == [event]
    assert result.by_request[order[0]].block_table == ((0, 1),)
    assert result.by_request[order[1]].block_table == ((0, 2),)
    assert [result.by_request[r].slot_mapping for r in order] == [(16,), (32,)]
    assert all(result.by_request[r].compact_kv_length == 17 for r in order)
    assert worker._gpu_reserved_slots[0, 0] == {0, 1, 2}
    assert worker._host_kv_directory._entries[history].in_flight == 1
    worker._forget_host_staging(0, (order[0],))
    assert worker._gpu_reserved_slots[0, 0] >= {0, 2}
    event.ready = True
    worker._poll_host_cache_uses(0)
    worker._poll_host_cache_uses(0)
    assert worker._host_kv_directory._entries[history].in_flight == 0
    worker._forget_host_staging(0, order)
    assert not worker._gpu_reserved_slots[0, 0]


def test_batch_backup_queries_history_once_and_copies_private_tails(worker, monkeypatch):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    worker._host_kv_directory = SharedHostKVDirectory(4)
    calls, copied = [], []
    original = worker._host_kv_directory.ready
    monkeypatch.setattr(worker._host_kv_directory, 'ready',
                        lambda key, layers: calls.append(key) or original(key, layers))
    event = Fence()
    worker.cache_engine[0].copy_gpu_blocks_to_host_async = (
        lambda layer, mapping, fences: copied.append(mapping.tolist()) or event)
    for i, rid in enumerate(('a', 'b')):
        worker._host_request_prefix_keys[0, rid] = 'same'
        worker._host_request_prefix_limits[0, rid] = 1
        worker._backing_forward[0, rid] = ((99, 99), 16, 17, False)
        _set_gpu_slot(worker, (0, rid, 0, 0), 0)
        _set_gpu_slot(worker, (0, rid, 0, 1), i + 1)
    entry = module._SharedGPUBlock(0, '', 'a', state=AsyncKVTransferState.READY,
                                    references={'a', 'b'})
    worker._gpu_shared_blocks[worker._gpu_identity(0, 'a', 0, 0)] = entry
    for rid in ('a', 'b'):
        worker._attach_shared_gpu(0, rid, 0, 0, entry)
    worker._back_up_layer(0, ('a', 'b'), 0, Fence(True))
    assert calls == [('same', 0)]
    assert copied == [[[0, 0], [1, 1], [2, 2]]]
    assert worker._host_stats['gpu_to_host_submit_count'] == 1
    assert worker._host_stats['gpu_to_host_blocks'] == 3
    assert worker._host_kv_directory._entries['same', 0].owners == {(0, 'a'), (0, 'b')}
    assert worker._gpu_region_release_events[0, 0, 0][1] is event
    assert not worker._host_kv_directory.ready(('same', 0), (0,))
    event.ready = True
    worker._poll_gpu_to_host_backing(0)
    assert worker._host_kv_directory.ready(('same', 0), (0,))
    assert not worker._pending_gpu_to_host


@pytest.mark.parametrize('protection', ['none', 'required', 'outside', 'dma', 'generation'])
def test_batch_reclaim_shared_history_keeps_real_consumers(worker, monkeypatch, protection):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    worker.cache_engine[0].num_gpu_blocks = 3
    worker._host_kv_directory = SharedHostKVDirectory(3)
    for rid in ('a', 'b', 'outside'):
        worker._host_request_prefix_keys[0, rid] = 'same'
        worker._host_request_prefix_limits[0, rid] = 1
    host = ('same', 0)
    worker._host_kv_directory.acquire(host, (0, 'a'))
    worker._host_kv_directory.begin_load(host, (0,))
    worker._host_kv_directory.finish_load(host, (0,), True)
    event = Fence(protection != 'dma')
    entry = module._SharedGPUBlock(0, '', 'a', state=AsyncKVTransferState.READY,
                                   references={'a', 'b'}, h2d_event=event)
    worker._gpu_shared_blocks[worker._gpu_identity(0, 'a', 0, 0)] = entry
    for rid in ('a', 'b'):
        worker._attach_shared_gpu(0, rid, 0, 0, entry)
    worker._host_kv_directory.begin_use(host)
    worker._pending_h2d_transfers[0, 'a', 0, 0] = module._PendingHostCopy(0, event, False)
    worker._inflight_h2d_sources.append((0, event, (host,)))
    if protection == 'outside':
        worker._attach_shared_gpu(0, 'outside', 0, 0, entry)
    if protection == 'generation':
        entry.h2d_event = Fence(True)
    worker._bind_gpu_slot((0, 'a', 0), 1, 1)
    worker._bind_gpu_slot((0, 'b', 0), 2, 2)
    required = {'a': (1, 3), 'b': (0, 2) if protection == 'required' else (2,)}
    for rid, blocks in required.items():
        worker._gpu_required_blocks[0, rid, 0] = set(blocks)
    fence = Fence(False)
    worker._gpu_region_release_events[0, 0, 0] = ('a', fence)
    if protection != 'none':
        with pytest.raises(RuntimeError, match='no safely reusable'):
            worker._reserve_gpu_slots(0, 'a', 0, (1, 3), batch_required=required)
        assert worker._host_kv_directory._entries[host].in_flight == 1
        assert worker._gpu_slot_mappings[0, 'b', 0][0] == 0
        return
    assert worker._reserve_gpu_slots(0, 'a', 0, (1, 3), batch_required=required) == (1, 3)
    assert worker._gpu_slot_mappings[0, 'a', 0] == {1: 1, 3: 0}
    assert worker._gpu_slot_mappings[0, 'b', 0] == {2: 2}
    assert worker._host_kv_directory._entries[host].in_flight == 0
    assert not worker._pending_h2d_transfers
    assert not worker._gpu_shared_blocks
    assert worker._gpu_region_release_events[0, 0, 0][1] is fence
    assert worker._host_stats['gpu_slot_evictions'] == 1
    worker._poll_host_cache_uses(0)
    assert worker._host_kv_directory._entries[host].in_flight == 0

@pytest.mark.parametrize('count', [64, 8192])
@pytest.mark.parametrize('order', [('a', 'b'), ('b', 'a')])
def test_batch_ready_bindings_are_reused_without_reservation(worker, monkeypatch, count, order):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    worker.cache_engine[0].num_gpu_blocks = count + 2
    for i, rid in enumerate(('a', 'b')):
        worker._host_request_prefix_keys[0, rid] = 'same'
        worker._host_request_prefix_limits[0, rid] = count
        worker._backing_forward[0, rid] = ((99,) * (count + 1), count * 16, count * 16 + 1, False)
        worker._bind_gpu_slot((0, rid, 0), count, count + i)
    for block in range(count):
        entry = module._SharedGPUBlock(block, '', 'a', state=AsyncKVTransferState.READY,
                                      references={'a', 'b'})
        worker._gpu_shared_blocks[worker._gpu_identity(0, 'a', 0, block)] = entry
        for rid in ('a', 'b'):
            worker._attach_shared_gpu(0, rid, 0, block, entry)
        worker._gpu_destination_owners[worker._gpu_slot_key(0, 0, block)] = (0, 'a', 0, block)
    monkeypatch.setattr(module, 'select_actual_sparse_blocks_device', lambda *a:
                        SimpleNamespace(history_blocks=tuple(range(count)), attention=None))
    identities = []
    original = worker._gpu_identity
    monkeypatch.setattr(worker, '_gpu_identity', lambda *a: identities.append(a) or original(*a))
    monkeypatch.setattr(worker, '_reserve_gpu_slots', lambda *a, **k: pytest.fail('READY batch must not reserve'))
    monkeypatch.setattr(worker, '_attach_shared_gpu', lambda *a: pytest.fail('existing READY consumer must not rebind'))
    # Isolate preparation counts; exercise the real restore independently below.
    monkeypatch.setattr(worker, '_restore_backing_batch', lambda *a: None)
    result = worker._correct_bounded_batch(0, order, 0, torch.empty(2, 28, 128))
    assert len(identities) == 2 * (count + 1)
    for rid in order:
        private_slot = count + ('ab'.index(rid))
        assert result.by_request[rid].block_table == (tuple(range(count)) + (private_slot,),)
        assert result.by_request[rid].slot_mapping == (private_slot * 16,)
    assert worker._gpu_reserved_slots[0, 0] == set(range(count + 2))


def test_restore_all_ready_consumes_once_without_rebinding(worker, monkeypatch):
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    worker.cache_engine[0].num_gpu_blocks = 2
    for rid in ('a', 'b'):
        worker._host_request_prefix_keys[0, rid] = 'same'
        worker._host_request_prefix_limits[0, rid] = 1
    event = Fence(True)
    entry = module._SharedGPUBlock(0, '', 'a', state=AsyncKVTransferState.READY,
                                  references={'a', 'b'}, h2d_event=event)
    worker._gpu_shared_blocks[worker._gpu_identity(0, 'a', 0, 0)] = entry
    for rid in ('a', 'b'):
        worker._attach_shared_gpu(0, rid, 0, 0, entry)
    worker._gpu_destination_owners[0, 0, 0] = (0, 'a', 0, 0)
    calls = []
    consume = worker._consume_host_copies
    monkeypatch.setattr(worker, '_consume_host_copies', lambda ve, rid, layer, blocks, **kw:
                        calls.append((rid, tuple(blocks))) or consume(ve, rid, layer, blocks, **kw))
    monkeypatch.setattr(worker, '_attach_shared_gpu', lambda *a: pytest.fail('READY consumer already bound'))
    worker.cache_engine[0].copy_host_blocks_to_gpu_async = lambda *a: pytest.fail('READY must not copy')
    worker._restore_backing_batch(0, 0, {rid: ({0: 0}, (0,)) for rid in ('a', 'b')})
    assert calls == [('a', (0,)), ('b', (0,))]
    assert len(worker._pending_h2d_transfers) == 2
    assert entry.references == {'a', 'b'}
    assert worker._host_stats['host_gpu_copy_blocks'] == 0

@pytest.mark.parametrize('count', [2048, 8192])
def test_backup_skips_backed_history_but_keeps_gpu_only_and_usage_fences(worker, monkeypatch, count):
    import vllm.core.custom_schedulers.hierarchical_io.barrier as barrier
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    monkeypatch.setattr(module, 'get_active_sparse_kv_blocks', lambda: (0,))
    monkeypatch.setattr(barrier, 'get_active_sparse_kv_selections', lambda: None)
    prefix = (0, 'r', 0)
    worker._backing_forward[0, 'r'] = ((99,) * count, count * 16, count * 16, False)
    old, released, copied = Fence(True), Fence(True), []
    for b in range(count):
        _set_gpu_slot(worker, (*prefix, b), b)
        worker._gpu_resident_blocks.setdefault(prefix, {})[b] = b
        worker._gpu_destination_owners[0, 0, b] = (*prefix, b)
        worker._gpu_region_release_events[0, 0, b] = ('r', old)
        worker._host_ready_blocks.add((*prefix, b))
    # An unused first-window GPU-only block still needs backing.
    worker._host_ready_blocks.remove((*prefix, count - 1))
    worker._host_kv_directory = SharedHostKVDirectory(count)
    calls = []
    original = worker._host_cache_key
    monkeypatch.setattr(worker, '_host_cache_key', lambda *args: calls.append(args) or original(*args))
    worker.cache_engine[0].copy_gpu_blocks_to_host_async = (
        lambda layer, mapping, fences: copied.append((mapping.tolist(), fences)) or Fence())
    worker._back_up_layer(0, ('r',), 0, released)
    assert len(calls) == 1
    assert copied[0][0][0][0] == count - 1
    assert copied[0][1] == (released, old)
    assert worker._gpu_region_release_events[0, 0, 0] == ('r', released)
    assert worker._gpu_region_release_events[0, 0, 1] == ('r', old)
    assert worker._host_stats['gpu_to_host_blocks'] == 1

@pytest.mark.parametrize('count', [2048, 8192])
def test_h2d_source_poll_never_visits_historical_consumers(worker, count):
    class NoScan(dict):
        def items(self):
            pytest.fail('source completion must not scan consumer records')
    worker._pending_h2d_transfers = NoScan({(0, 'r', 0, b):
        module._PendingHostCopy(b, Fence(True), False) for b in range(count)})
    calls = []
    worker._host_kv_directory.finish_use = calls.append
    events = [Fence(False), Fence(True)]
    worker._inflight_h2d_sources = [(0, e, (('p', i),)) for i, e in enumerate(events)]
    worker._poll_host_cache_uses(0)
    assert calls == [('p', 1)]
    assert len(worker._inflight_h2d_sources) == 1
    events[0].ready = True
    worker._poll_host_cache_uses(0)
    worker._poll_host_cache_uses(0)
    assert calls == [('p', 1), ('p', 0)]
    assert not worker._inflight_h2d_sources
    assert len(worker._pending_h2d_transfers) == count


def test_h2d_source_poll_error_preserves_remaining_leases(worker):
    class BrokenFence(Fence):
        def query(self):
            raise RuntimeError('event failed')
    calls = []
    worker._host_kv_directory.finish_use = calls.append
    worker._inflight_h2d_sources = [(0, Fence(True), (('p', 0),)),
                                    (0, BrokenFence(), (('p', 1),)),
                                    (1, Fence(True), (('p', 2),))]
    with pytest.raises(RuntimeError, match='event failed'):
        worker._poll_host_cache_uses(0)
    assert calls == [('p', 0)]
    assert len(worker._inflight_h2d_sources) == 2
    with pytest.raises(RuntimeError, match='event failed'):
        worker._poll_host_cache_uses(0)
    assert calls == [('p', 0)]
    worker._poll_host_cache_uses(1)
    assert calls == [('p', 0), ('p', 2)]


def test_h2d_source_lease_outlives_consumer_record(worker):
    host = ('prefix', 0)
    directory = worker._host_kv_directory = SharedHostKVDirectory(1)
    directory.acquire(host, (0, 'r'))
    directory.begin_load(host, (0,))
    directory.finish_load(host, (0,), True)
    event = Fence()
    worker.cache_engine[0].copy_host_blocks_to_gpu_async = lambda *args: event
    worker.copy_host_blocks_to_gpu_async(0, 'r', 0, ((0, 3),))
    worker._pending_h2d_transfers.clear()
    directory.release_owner((0, 'r'))
    worker._poll_host_cache_uses(0)
    with pytest.raises(RuntimeError, match='no evictable'):
        directory.acquire(('new', 0), (0, 'next'))
    event.ready = True
    worker._poll_host_cache_uses(0)
    assert directory.acquire(('new', 0), (0, 'next')) == 0
    worker._poll_host_cache_uses(0)


def test_h2d_failed_submit_rolls_back_without_queue_record(worker):
    host = ('prefix', 0)
    directory = worker._host_kv_directory = SharedHostKVDirectory(1)
    directory.acquire(host, (0, 'r'))
    directory.begin_load(host, (0,))
    directory.finish_load(host, (0,), True)
    def fail(*args):
        raise RuntimeError('submit failed')
    worker.cache_engine[0].copy_host_blocks_to_gpu_async = fail
    with pytest.raises(RuntimeError, match='submit failed'):
        worker.copy_host_blocks_to_gpu_async(0, 'r', 0, ((0, 3),))
    assert directory._entries[host].in_flight == 0
    assert not worker._inflight_h2d_sources
    assert not worker._pending_h2d_transfers


def test_h2d_two_actual_copies_of_one_source_release_twice(worker):
    host = ('prefix', 0)
    directory = worker._host_kv_directory = SharedHostKVDirectory(1)
    directory.acquire(host, (0, 'r'))
    directory.begin_load(host, (0, 1))
    directory.finish_load(host, (0, 1), True)
    events = [Fence(False), Fence(True)]
    worker.cache_engine[0].copy_host_blocks_to_gpu_async = lambda layer, *args: events[layer]
    for layer in range(2):
        worker.copy_host_blocks_to_gpu_async(0, 'r', layer, ((0, 3),))
    assert directory._entries[host].in_flight == 2
    worker._poll_host_cache_uses(0)
    assert directory._entries[host].in_flight == 1
    events[0].ready = True
    worker._poll_host_cache_uses(0)
    worker._poll_host_cache_uses(0)
    assert directory._entries[host].in_flight == 0


def test_dense_allocator_remap_keeps_history_on_gpu_and_waits_write_fence(worker, monkeypatch):
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_CONSUMER_ENABLE", False)
    worker._backing_forward = {(0, "a"): ((7, 9), 17, 18, False),
                               (0, "b"): ((7, 10), 17, 18, False)}
    events = [Fence(), Fence()]
    worker._gpu_region_release_events = {(0, 0, 9): ("a", events[0]),
                                         (0, 0, 10): ("b", events[1])}
    waited = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(wait_event=waited.append))
    monkeypatch.setattr(worker, "_restore_backing_blocks", lambda *a, **kw: pytest.fail(
        "resident Dense must not restore allocator-managed history from CPU"))
    worker._restore_live_backing(0, ("a", "b"), 0)
    assert waited == events
    assert not worker._gpu_region_release_events


def test_dense_prefix_identity_bound_uses_logical_indices_not_gpu_slots(worker, monkeypatch):
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_CONSUMER_ENABLE", False)
    worker._backing_forward[0, 'r'] = ((-1, -1, -1), 32, 33, False)
    worker._host_request_prefix_limits.clear()
    monkeypatch.setattr(worker, "_register_gpu_transfer", lambda *a: None)
    monkeypatch.setattr(worker, "_prepare_shared_gpu_request", lambda ve, req, mapping: (req, mapping))
    engine = worker.cache_engine[0]
    engine.submit_async_kv_transfer = lambda *a, **kw: AsyncKVTransferEvent("read", AsyncKVTransferState.PENDING)
    request = AsyncKVTransferRequest(
        request_id="read", seq_group_id="r", reservation_id="r",
        operation=AsyncKVTransferOperation.READ, priority=AsyncKVTransferPriority.CRITICAL_READ,
        block_mapping=((10, 4098),), logical_blocks=(LogicalBlockKey(0, 1),),
        layer_range=(0, 1), sparse_page_index_key="prefix")
    worker._submit_gpu_transfer(0, engine, request, torch.tensor(request.block_mapping))
    assert worker._host_request_prefix_limits[0, "r"] == 2
    assert worker._host_cache_key(0, "r", 2) == ("request:r", 2)


def test_dense_recomputed_tail_stays_private_across_late_restore_windows(worker, monkeypatch):
    from array import array
    from vllm.sequence import SequenceData, SequenceGroupMetadata
    from vllm import SamplingParams
    monkeypatch.setattr(module.envs, "VLLM_GRANULEKV_SPARSE_CONSUMER_ENABLE", False)
    worker._seq_group_metadata_cache = {}
    data = SequenceData(array("l", range(32)))
    data.update_num_computed_tokens(31)
    metadata = SequenceGroupMetadata(
        request_id="r", is_prompt=True, seq_data={0: data},
        sampling_params=SamplingParams(max_tokens=32), block_tables={0: [7, 4098]},
        token_chunk_size=1)
    worker._host_request_prefix_limits[0, "r"] = 2
    worker._prepare_host_backing_forward(SimpleNamespace(
        virtual_engine=0, finished_requests_ids=[], seq_group_metadata_list=[metadata]))
    assert worker._host_cache_key(0, "r", 0) == ("prefix", 0)
    assert worker._host_cache_key(0, "r", 1) == ("request:r", 1)
    monkeypatch.setattr(worker, "_register_gpu_transfer", lambda *a: None)
    engine = worker.cache_engine[0]
    engine.submit_async_kv_transfer = lambda *a, **kw: AsyncKVTransferEvent("late", AsyncKVTransferState.PENDING)
    req = AsyncKVTransferRequest(
        request_id="late", seq_group_id="r", reservation_id="r",
        operation=AsyncKVTransferOperation.READ, priority=AsyncKVTransferPriority.CRITICAL_READ,
        block_mapping=((10, 4098),), logical_blocks=(LogicalBlockKey(0, 1),),
        layer_range=(4, 8), sparse_page_index_key="prefix")
    worker._submit_gpu_transfer(0, engine, req, torch.tensor(req.block_mapping))
    assert worker._host_request_prefix_limits[0, "r"] == 1
    assert worker._host_cache_key(0, "r", 1) == ("request:r", 1)


@pytest.mark.parametrize('order', [('a', 'b'), ('b', 'a')])
def test_dense_full_batch_reuses_history_without_selector_or_cpu(worker, monkeypatch, order):
    monkeypatch.setattr(module.envs, 'VLLM_GRANULEKV_SPARSE_CONSUMER_ENABLE', False)
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    worker.cache_engine[0].num_gpu_blocks = 5
    for i, rid in enumerate(('a', 'b')):
        worker._host_request_prefix_keys[0, rid] = 'same'
        worker._host_request_prefix_limits[0, rid] = 3
        worker._backing_forward[0, rid] = ((-1,) * 4, 48, 49, False)
    for block in range(3):
        entry = module._SharedGPUBlock(block, '', 'a', state=AsyncKVTransferState.READY,
                                      references={'a', 'b'})
        worker._gpu_shared_blocks[worker._gpu_identity(0, 'a', 0, block)] = entry
        for rid in ('a', 'b'):
            worker._attach_shared_gpu(0, rid, 0, block, entry)
    monkeypatch.setattr(module, 'select_actual_sparse_blocks_device',
                        lambda *a: pytest.fail('Dense must not select sparse blocks'))
    monkeypatch.setattr(worker, '_copy_host_batch_to_gpu',
                        lambda ve, layer, pairs, **k: pairs and pytest.fail('GPU hits need no host copies'))
    result = worker._correct_bounded_batch(0, order, 0, torch.empty(2, 28, 128))
    for i, rid in enumerate(order):
        row = result.by_request[rid]
        assert row.block_indices == (0, 1, 2, 3)
        assert row.block_table == ((0, 1, 2, 3 + i),)
        assert row.compact_kv_length == 49
        assert row.slot_mapping == ((3 + i) * 16,)
        assert not row.device_selection_required
    assert worker._gpu_reserved_slots[0, 0] == set(range(5))


def test_dense_missing_private_history_cannot_use_ready_host(worker, monkeypatch):
    monkeypatch.setattr(module.envs, 'VLLM_GRANULEKV_SPARSE_CONSUMER_ENABLE', False)
    monkeypatch.setattr(worker, '_uses_bounded_slots', lambda: True)
    worker.cache_engine[0].num_gpu_blocks = 2
    worker._host_request_prefix_limits[0, 'r'] = 1
    worker._bind_gpu_slot((0, 'r', 0), 1, 0)
    worker._host_kv_directory = IdentityHostDirectory()
    with pytest.raises(RuntimeError, match='Dense private KV lost GPU residency'):
        worker._restore_backing_batch(0, 0, {'r': ({1: 0}, (1,))})


def test_dense_read_source_ignores_cpu_backing(worker, monkeypatch):
    monkeypatch.setattr(module.envs, 'VLLM_GRANULEKV_SPARSE_CONSUMER_ENABLE', False)
    worker._host_kv_directory = IdentityHostDirectory()
    request = SimpleNamespace(seq_group_id='r')
    assert worker._read_layer_source(0, request, 0, 0) == 'ssd'


def test_dense_initial_ssd_tail_is_private_before_first_forward(worker, monkeypatch):
    monkeypatch.setattr(module.envs, 'VLLM_GRANULEKV_SPARSE_CONSUMER_ENABLE', False)
    worker._host_request_prefix_limits.clear()
    monkeypatch.setattr(worker, '_register_gpu_transfer', lambda *a: None)
    engine = worker.cache_engine[0]
    observed = []
    def submit(*a, **kw):
        observed.append((worker._host_cache_key(0, 'r', 0),
                         worker._host_cache_key(0, 'r', 1)))
        return AsyncKVTransferEvent('read', AsyncKVTransferState.PENDING)
    engine.submit_async_kv_transfer = submit
    request = AsyncKVTransferRequest(
        request_id='read', seq_group_id='r', reservation_id='r',
        operation=AsyncKVTransferOperation.READ, priority=AsyncKVTransferPriority.CRITICAL_READ,
        block_mapping=((10, 8), (11, 9)), logical_blocks=(LogicalBlockKey(0, 0), LogicalBlockKey(0, 1)),
        layer_range=(0, 4), sparse_page_index_key='prefix')
    worker._submit_gpu_transfer(0, engine, request, torch.tensor(request.block_mapping))
    assert observed == [(('prefix', 0), ('request:r', 1))]


def test_sparse_write_completion_still_publishes_complete_index(worker):
    worker._host_kv_directory = IdentityHostDirectory()
    worker._pending_host_writes[0, 'write'] = SimpleNamespace(
        seq_group_id='r', sparse_page_index_key='prefix', consumer_num_blocks=2,
        logical_blocks=(LogicalBlockKey(0, 1),))
    published = []
    worker.cache_engine[0].register_sparse_page_representatives = (
        lambda *a, **kw: published.append((a, kw)))
    worker._complete_host_write(0, worker.cache_engine[0],
        AsyncKVTransferEvent('write', AsyncKVTransferState.READY))
    assert published == [(('prefix', (0, 1), (0, 1)), {'source': 'host'})]
    assert not worker._pending_host_writes
