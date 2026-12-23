# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Cross-instance prefix pull over the real transceiver (``TLLM_KV_PREFIX_PULL=1``).

The wire-level pieces (listener dispatch, the send-session span, the export extent, the
lagged-consensus refusal) run without a GPU. The end-to-end tests build two context instances in
one process (threads + ``ThreadSafeDistributed``, real ``KVCacheManagerV2`` with block reuse,
real NIXL), seed a committed prefix on the owner, park a request with a prefix-source hint on the
reader and drive both instances' context status polls until the request is released. They then
compare every imported page, per layer, owner against reader.
"""

import gc
import hashlib
import pickle
import queue
import threading
import time
from types import SimpleNamespace
from typing import Dict, List, Optional
from unittest import mock

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.base import CacheKind
from tensorrt_llm._torch.disaggregation.native import transfer as native_transfer
from tensorrt_llm._torch.pyexecutor.kv_cache import prefix_pull as px

# ---------------------------------------------------------------------------------------------
# Wire level (no GPU)
# ---------------------------------------------------------------------------------------------


def _listener_handler(cls):
    """Build a Sender/Receiver shell and capture the listener callback it installs."""
    obj = object.__new__(cls)
    captured = {}
    obj._messenger = SimpleNamespace(start_listener=lambda fn: captured.setdefault("fn", fn))
    obj._bounce_jit = False
    obj._start_listener()
    return obj, captured["fn"]


@pytest.mark.parametrize(
    "cls, tag",
    [
        (native_transfer.Sender, native_transfer.MessageType.PREFIX_PULL),
        (native_transfer.Receiver, native_transfer.MessageType.PREFIX_DATA),
    ],
)
def test_listeners_route_prefix_pull_frames_only_with_a_handler(cls, tag):
    assert tag in (px.PrefixPullMessageType.PREFIX_PULL, px.PrefixPullMessageType.PREFIX_DATA)
    obj, handle = _listener_handler(cls)
    with mock.patch.object(native_transfer, "logger") as log:
        handle([b"peer", tag, b"payload"])  # knob off: an unknown message, as before
        assert log.error.call_count == 1
    seen = []
    obj._prefix_pull_handler = seen.append
    handle([b"peer", tag, b"payload"])
    assert seen == [b"payload"]


def test_tx_session_span_override():
    worker = object.__new__(native_transfer.TransferWorker)
    worker._sender = mock.MagicMock()
    worker._sender._enforce_physical_ownership = False
    worker._aux_buffer = None
    worker._config = SimpleNamespace(tx_timeout_s=1.0, tx_overall_timeout_s=2.0)
    request = SimpleNamespace(
        py_request_id=5,
        prompt_len=100,
        py_disaggregated_params=SimpleNamespace(
            disagg_request_id=5, ctx_request_id=5, schedule_style=None
        ),
    )
    assert worker.create_tx_session(request)._base_args.prompt_len == 100
    assert worker.create_tx_session(request, prompt_len=64)._base_args.prompt_len == 64


def test_export_extent_is_the_block_aligned_prefix(monkeypatch):
    from tensorrt_llm._torch.disaggregation import transceiver as tx_mod

    tc = object.__new__(tx_mod.KvCacheTransceiverV2)
    tc._reuse_adapter = SimpleNamespace(tokens_per_block=4)
    groups = [np.arange(10, dtype=np.int64), np.array([-1] * 6 + [7, 8, 9, 10], dtype=np.int64)]
    tc._describe_local = lambda req: SimpleNamespace(
        block_ids_per_layer_groups=groups,
        kind_per_layer_group=[CacheKind.PAGED, CacheKind.PAGED],
    )
    published = []

    class FakePublish:
        def __init__(self, session, req):
            self.req = req

        def publish(self, extent):
            published.append(extent)

    monkeypatch.setattr(tx_mod, "PeerPublish", FakePublish)
    req = SimpleNamespace(
        py_disaggregated_params=SimpleNamespace(disagg_request_id=9), request_id=9
    )
    tc._px_publish_export(req, session=None, num_tokens=32)
    (extent,) = published
    chunk = extent.local
    assert extent.name == 9
    assert (chunk.token_range.start, chunk.token_range.end, chunk.is_last) == (0, 32, True)
    np.testing.assert_array_equal(chunk.block_ids_per_layer_groups[0], np.arange(8))
    np.testing.assert_array_equal(chunk.block_ids_per_layer_groups[1], np.array([-1] * 6 + [7, 8]))
    tc._describe_local = lambda req: SimpleNamespace(
        block_ids_per_layer_groups=[np.array([3])], kind_per_layer_group=[CacheKind.STATE]
    )
    with pytest.raises(ValueError):
        tc._px_publish_export(req, session=None, num_tokens=32)


def test_lagged_pp_consensus_moves_prefix_pull_onto_its_channel():
    # The lagged PP agreement no longer refuses the prefix pull: it switches the service to the
    # lagged report / decision channel, and the per-tick allgather (the status-poll tick) is skipped.
    from tensorrt_llm._torch.disaggregation import transceiver as tx_mod

    tc = object.__new__(tx_mod.KvCacheTransceiverV2)
    tc._mapping = SimpleNamespace(pp_size=4, tp_size=1, cp_size=1, enable_attention_dp=False)
    tc._enable_pipelined_transfer = False
    service = px.PrefixPullService(SimpleNamespace(), px.PrefixPullConfig(enabled=True))
    tc._prefix_pull = service
    assert tc.pp_lagged_consensus_refusal() == []
    tc.enable_pp_lagged_consensus()
    assert service.lagged
    with pytest.raises(RuntimeError):
        service.tick()


# ---------------------------------------------------------------------------------------------
# End to end on one GPU: two TP2 context instances, real cache managers and NIXL
# ---------------------------------------------------------------------------------------------

TPB = 8
NUM_LAYERS = 4
NUM_KV_HEADS = 4
HEAD_DIM = 64
MAX_SEQ_LEN = 512


def _gpu_harness():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    # The threaded single-process NIXL harness pins its own transport settings on import.
    harness = pytest.importorskip("kv_transfer_harness")
    return torch, harness


def _fill_pools(torch, managers, seed: Optional[int]):
    """Every page of every layer: seeded random per rank (owner) or zeros (reader)."""
    for rank, mgr in enumerate(managers):
        generator = None
        for layer in mgr.pp_layers:
            buf = mgr.get_buffers(layer, kv_layout="HND")
            if seed is None:
                buf.zero_()
                continue
            if generator is None:
                generator = torch.Generator(device=buf.device).manual_seed(seed + rank)
            buf.copy_(
                torch.rand(buf.shape, dtype=buf.dtype, device=buf.device, generator=generator)
            )
    torch.cuda.synchronize()


def _make_managers(window: List[int], tp: int = 2, pp: int = 1):
    from tensorrt_llm import Mapping
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    managers = []
    for rank in range(tp * pp):
        managers.append(
            KVCacheManagerV2(
                KvCacheConfig(
                    max_tokens=4096, enable_block_reuse=True, max_attention_window=window
                ),
                CacheType.SELF,
                num_layers=NUM_LAYERS,
                num_kv_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                tokens_per_block=TPB,
                max_seq_len=MAX_SEQ_LEN,
                max_batch_size=8,
                mapping=Mapping(world_size=tp * pp, rank=rank, tp_size=tp, pp_size=pp),
                dtype=DataType.HALF,
                vocab_size=32000,
            )
        )
    return managers


def _context_request(rid: int, tokens: List[int]):
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import SamplingConfig

    return LlmRequest(
        request_id=rid,
        max_new_tokens=1,
        input_tokens=list(tokens),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


def _seed_prefix(mgr, rid: int, tokens: List[int]):
    """Compute nothing, but commit ``tokens`` as a context request would after its forward."""
    req = _context_request(rid, tokens)
    assert mgr.prepare_context(req)
    assert mgr.resize_context(req, len(tokens))
    req.context_current_position = len(tokens)
    mgr.try_commit_blocks(req)
    mgr.free_resources(req)


def _claimed_page_digests(mgr, rid: int, tokens: List[int]) -> Dict[int, List[str]]:
    """Claim ``tokens``'s reusable prefix and digest every valid page per layer."""
    req = _context_request(rid, tokens)
    assert mgr.prepare_context(req)
    out = {}
    try:
        for layer in mgr.pp_layers:
            indices = mgr.get_batch_cache_indices([rid], layer)[0]
            buf = mgr.get_buffers(layer, kv_layout="HND")
            reused = req.context_current_position // TPB
            out[layer] = [
                hashlib.sha256(buf[i].contiguous().cpu().numpy().tobytes()).hexdigest()
                if i >= 0
                else None
                for i in list(indices)[:reused]
            ]
    finally:
        mgr.free_resources(req)
    return out


def _queue_item(rid: int, tokens: List[int], owner_endpoint: str, num_tokens: int, mode: str):
    from tensorrt_llm.executor.request import DEFAULT_REQUEST_PRIORITY

    return SimpleNamespace(
        id=rid,
        request=SimpleNamespace(
            py_scheduling_params=SimpleNamespace(
                prefix_source={
                    "owner_ctx_endpoint": owner_endpoint,
                    "num_tokens": num_tokens,
                    "mode": mode,
                }
            ),
            input_token_ids=list(tokens),
            cache_salt=None,
            multimodal_input=None,
            priority=DEFAULT_REQUEST_PRIORITY,
        ),
    )


class _World:
    """Point-to-point objects between the PP stage threads of one instance (lagged agreement)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._queues = {}

    def _queue(self, src, dst, tag):
        with self._lock:
            return self._queues.setdefault((src, dst, int(tag)), queue.Queue())

    def isend(self, obj, src, dst, tag):
        consumed = threading.Event()
        self._queue(src, dst, tag).put((pickle.dumps(obj), consumed))
        return SimpleNamespace(wait=lambda: consumed.wait(30.0) or _raise_timeout())

    def recv(self, src, dst, tag):
        payload, consumed = self._queue(src, dst, tag).get(timeout=30.0)
        consumed.set()
        return pickle.loads(payload)


def _raise_timeout():
    raise TimeoutError("lagged agreement isend never matched")


class _P2PDist:
    def __init__(self, world, rank, pp_size):
        self._world = world
        self.rank = rank
        self.pp_rank = rank
        self.pp_size = pp_size
        self.tp_size = 1
        self.cp_size = 1

    def isend_object(self, obj, dest, tag):
        return self._world.isend(obj, self.rank, dest, tag)

    def recv_object(self, src, tag):
        return self._world.recv(src, self.rank, tag)


def _no_collective(*args, **kwargs):
    raise AssertionError(
        "the prefix pull entered its per-tick collective under the lagged agreement"
    )


class _Pair:
    """An owner and a reader TP2 context instance with prefix pull on."""

    def __init__(self, harness, window: List[int], tp: int = 2, pp: int = 1, lag: int = 0):
        import torch

        from tensorrt_llm._torch.pyexecutor.scheduler.waiting_queue import FCFSWaitingQueue
        from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig

        self.h = harness
        self.owner_mgrs = _make_managers(window, tp, pp)
        self.reader_mgrs = _make_managers(window, tp, pp)
        _fill_pools(torch, self.owner_mgrs, seed=4242)
        _fill_pools(torch, self.reader_mgrs, seed=None)
        config = CacheTransceiverConfig(
            backend="NIXL",
            transceiver_runtime="PYTHON",
            max_tokens_in_buffer=4096,
            kv_cache_bounce_size_mb=0,
        )
        self.owner_tcs = harness.create_instance_transceivers(
            tp, pp, False, self.owner_mgrs, config
        )
        self.reader_tcs = harness.create_instance_transceivers(
            tp, pp, False, self.reader_mgrs, config
        )
        self.queues = [
            px.HoldUntilImportedQueue(
                FCFSWaitingQueue(), service_lookup=lambda tc=tc: tc._prefix_pull
            )
            for tc in self.reader_tcs
        ]
        # lag > 0: TLLM_PP_DISAGG_LAGGED_CONSENSUS=1 as the PP executor runs it. Every stage steps a
        # real PPDisaggLaggedConsensus (follower reports reach the first stage ``lag`` iterations
        # late) and the pull agrees over that channel; its per-tick allgather must never run.
        self.consensus = {}
        if lag:
            from tensorrt_llm._torch.disaggregation.orchestration.pp_lagged_consensus import (
                PPDisaggLaggedConsensus,
            )

            assert pp > 1 and tp == 1
            for tcs in (self.owner_tcs, self.reader_tcs):
                world = _World()
                for stage, tc in enumerate(tcs):
                    assert tc.pp_lagged_consensus_refusal() == []
                    tc.enable_pp_lagged_consensus()
                    assert tc._prefix_pull.lagged
                    tc._prefix_pull.backend.allgather = _no_collective
                    agreement = PPDisaggLaggedConsensus(
                        _P2PDist(world, stage, pp), tc, lag, lambda: None
                    )
                    agreement.prefix_pull = tc._prefix_pull
                    self.consensus[id(tc)] = agreement

    def endpoint(self) -> str:
        return self.h.get_ctx_info_endpoint(self.owner_tcs[0])

    def poll(self):
        def poll_rank(tc):
            # Each poll runs on a fresh thread; bind the device's context as an executor thread
            # has it bound (the cache manager's resume uses the driver API).
            torch.cuda.set_device(tc._device_id)
            CUASSERT(native_transfer.cudart.cudaSetDevice(tc._device_id))
            status = tc.check_context_transfer_status(0)
            agreement = self.consensus.get(id(tc))
            if agreement is not None:
                agreement.step()
            return status

        import torch

        from tensorrt_llm._utils import CUASSERT

        self.h.run_concurrent(self.owner_tcs + self.reader_tcs, poll_rank)

    def run_until_released(self, rid: int, timeout_s: float = 30.0) -> List[str]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.poll()
            if all(q.num_parked() == 0 for q in self.queues):
                outcomes = []
                for q in self.queues:
                    item = q.pop_request()
                    assert item.id == rid
                    outcomes.append(item.request.py_prefix_pull_outcome)
                return outcomes
            time.sleep(0.001)
        raise AssertionError(f"prefix pull did not finish: {self.describe()}")

    def describe(self) -> str:
        lines = []
        for role, tcs in (("owner", self.owner_tcs), ("reader", self.reader_tcs)):
            for r, tc in enumerate(tcs):
                s = tc._prefix_pull
                leases = {hex(k): x.state.value for k, x in s.leases.items()}
                imports = {
                    hex(k): (x.state.value, x.agreed_tokens, x.abort_reason, len(x.replies))
                    for k, x in s.imports.items()
                }
                lines.append(f"{role}{r} leases={leases} imports={imports} {s.stats_line()}")
        return " | ".join(lines)

    def settle(self, timeout_s: float = 10.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.poll()
            services = [tc._prefix_pull for tc in self.owner_tcs + self.reader_tcs]
            if all(
                not s.imports and all(x.state == px.LeaseState.RELEASED for x in s.leases.values())
                for s in services
            ):
                return
        raise AssertionError(f"prefix pull state did not settle: {self.describe()}")

    def close(self):
        if self.consensus:
            self.h.run_concurrent(
                self.owner_tcs + self.reader_tcs, lambda tc: self.consensus[id(tc)].drain()
            )
        for tc in self.owner_tcs + self.reader_tcs:
            tc.shutdown()
        for mgr in self.owner_mgrs + self.reader_mgrs:
            mgr.shutdown()
        gc.collect()


@pytest.fixture
def pull_env(monkeypatch):
    monkeypatch.setenv(px.PREFIX_PULL_ENV, "1")
    monkeypatch.setenv(px.PREFIX_PULL_TIMEOUT_ENV, "10000")
    monkeypatch.setenv(px.PREFIX_PULL_PIN_TTL_ENV, "10000")
    # These tests drive the pull itself: the first hint naming an owner would otherwise be the
    # unparked warm-up (covered by the CPU tests).
    monkeypatch.setenv(px.PREFIX_PULL_WARM_ENV, "0")
    yield
    px.install_service(None)


LAYOUTS = [(2, 1, 0), (1, 2, 0), (1, 2, 1), (1, 2, 3)]
LAYOUT_IDS = ["tp2", "pp2", "pp2-lagged1", "pp2-lagged3"]


@pytest.mark.parametrize("layout", LAYOUTS, ids=LAYOUT_IDS)
@pytest.mark.parametrize("window", [[MAX_SEQ_LEN], [MAX_SEQ_LEN, 64]], ids=["full", "vswa"])
@pytest.mark.parametrize("mode", [px.MOVE, px.COPY])
@pytest.mark.parametrize("prefix_len", [64, 256])
# extra: the reader's prompt runs this far past the owner's cached prefix (a new turn). With the
# 64-token window, 100 puts the reader's whole window past the prefix end (the claim
# must keep the window of the export end, not of the reader's prompt end).
@pytest.mark.parametrize("extra", [24, 100])
def test_prefix_pull_end_to_end_pages_identical(pull_env, layout, window, mode, prefix_len, extra):
    torch, harness = _gpu_harness()
    pair = _Pair(harness, window, *layout)
    try:
        rng = np.random.default_rng(prefix_len)
        tokens = [int(t) for t in rng.integers(1, 30000, size=prefix_len + extra)]
        for r, mgr in enumerate(pair.owner_mgrs):
            _seed_prefix(mgr, 100, tokens[:prefix_len])
        for q in pair.queues:
            q.add_requests([_queue_item(1, tokens, pair.endpoint(), prefix_len, mode)])
        assert all(q.num_parked() == 1 and not q for q in pair.queues)
        assert pair.run_until_released(1) == ["committed"] * len(pair.queues)
        pair.settle()
        for r in range(len(pair.owner_mgrs)):
            owner, reader = pair.owner_mgrs[r], pair.reader_mgrs[r]
            assert reader.probe_prefix_match_length(tokens, None, None) >= prefix_len - TPB
            want = _claimed_page_digests(owner, 900, tokens)
            got = _claimed_page_digests(reader, 900, tokens)
            for layer in owner.pp_layers:
                pairs = [(w, g) for w, g in zip(want[layer], got[layer]) if w and g]
                assert pairs, f"rank {r} layer {layer}: no comparable page"
                assert all(w == g for w, g in pairs), f"rank {r} layer {layer}: page mismatch"
            owner_svc = pair.owner_tcs[r]._prefix_pull
            assert owner_svc.counters.get("owner_exports") == 1
            if mode == px.MOVE:
                planned = owner_svc.counters.get("owner_moved_blocks_planned")
                assert planned > 0
                assert owner_svc.counters.get("owner_moved_blocks_demoted") >= 0.99 * planned
            assert not any(px.is_pull_id(k) for k in owner.kv_cache_map)
            assert not any(px.is_pull_id(k) for k in reader.kv_cache_map)
        print(
            "prefix_pull e2e",
            window,
            mode,
            prefix_len,
            pair.reader_tcs[0]._prefix_pull.stats_line(),
        )
    finally:
        pair.close()


@pytest.mark.parametrize("layout", [(2, 1, 0), (1, 2, 2)], ids=["tp2", "pp2-lagged2"])
def test_prefix_pull_cycles_leak_nothing(pull_env, layout):
    torch, harness = _gpu_harness()
    pair = _Pair(harness, [MAX_SEQ_LEN], *layout)
    try:
        free_slots = [m.index_mapper.num_free_slots() for m in pair.owner_mgrs + pair.reader_mgrs]
        rng = np.random.default_rng(7)
        for cycle in range(50):
            tokens = [int(t) for t in rng.integers(1, 30000, size=96 + 8)]
            for mgr in pair.owner_mgrs:
                _seed_prefix(mgr, 100, tokens[:96])
            mode = px.MOVE if cycle % 3 else px.COPY
            for q in pair.queues:
                q.add_requests([_queue_item(10 + cycle, tokens, pair.endpoint(), 96, mode)])
            assert pair.run_until_released(10 + cycle) == ["committed", "committed"]
        pair.settle()
        for mgr in pair.owner_mgrs + pair.reader_mgrs:
            assert not any(px.is_pull_id(k) for k in mgr.kv_cache_map)
        assert [m.index_mapper.num_free_slots() for m in pair.owner_mgrs + pair.reader_mgrs] == (
            free_slots
        )
        stats = pair.reader_tcs[0]._prefix_pull.counters.snapshot()
        assert stats["imports_committed"] == 50
        print("prefix_pull cycles", pair.reader_tcs[0]._prefix_pull.stats_line())
        print("prefix_pull owner", pair.owner_tcs[0]._prefix_pull.stats_line())
    finally:
        pair.close()


@pytest.mark.parametrize("layout", [(2, 1, 0), (1, 2, 2)], ids=["tp2", "pp2-lagged2"])
def test_prefix_pull_unreachable_owner_times_out(pull_env, monkeypatch, layout):
    monkeypatch.setenv(px.PREFIX_PULL_TIMEOUT_ENV, "300")
    torch, harness = _gpu_harness()
    pair = _Pair(harness, [MAX_SEQ_LEN], *layout)
    try:
        tokens = list(range(1, 105))
        for mgr in pair.owner_mgrs:
            _seed_prefix(mgr, 100, tokens[:96])
        for tc in pair.owner_tcs:  # the owner never hears the pull
            tc._transfer_worker.set_prefix_pull_handlers(None, tc._prefix_pull.on_data_message)
        for q in pair.queues:
            q.add_requests([_queue_item(3, tokens, pair.endpoint(), 96, px.MOVE)])
        assert pair.run_until_released(3, timeout_s=10) == ["aborted:timeout"] * 2
        pair.settle()
        for mgr in pair.reader_mgrs:
            assert mgr.probe_prefix_match_length(tokens, None, None) == 0
    finally:
        pair.close()
