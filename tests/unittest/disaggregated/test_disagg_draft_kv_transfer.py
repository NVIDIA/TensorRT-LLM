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
"""The disagg drafter context window: opt-in selection, the loopback write and its fallbacks.

The loopback builds the write with the real rank-info serialization, peer registrars, extractors
and ``Sender._build_kv_write_meta``, then applies it with host memcpy to host-memory pools laid
out like the V2 HND pools, so no NIXL agent or GPU is needed. The context rank (attention DP)
holds all four drafter KV heads; generation TP4 holds head r on rank r, TP8 head r // 2.
"""

import ctypes
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm import DisaggregatedParams
from tensorrt_llm._torch.disaggregation.base import CacheKind, TokenRange
from tensorrt_llm._torch.disaggregation.draft_kv import (
    DISABLE_DISAGG_DRAFT_KV_ENV,
    DraftKvCounters,
    encode_draft_ctx_state,
    select_disagg_draft_kv_cache_manager,
)
from tensorrt_llm._torch.disaggregation.native.extent import CacheExtent, Chunk
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.native.transfer import (
    KVSendTask,
    RecvReqInfo,
    Sender,
    check_draft_kv_peer,
    draft_peer_mismatch,
)
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.disaggregation.resource.page import (
    BUFFER_ENTRY_DTYPE,
    AttentionLayerGroup,
    KVCachePageTable,
    LocalLayer,
    MapperKind,
    PhysicalPool,
    PhysicalPoolGroup,
    PoolView,
)
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm.disaggregated_params import DisaggScheduleStyle

pytestmark = pytest.mark.cpu_only


def test_selected_only_with_hook_separate_pool_and_no_kill_switch(monkeypatch):
    class _Worker:
        def engage_disagg_draft_kv(self):
            raise AssertionError("selection must not engage the worker")

    hooked = SimpleNamespace(
        spec_worker=_Worker(), runtime_hooks=RuntimeHooks(disagg_draft_kv=True)
    )
    manager = SimpleNamespace(enable_joint_kv_cache_reuse=False)
    monkeypatch.delenv(DISABLE_DISAGG_DRAFT_KV_ENV, raising=False)
    assert select_disagg_draft_kv_cache_manager(hooked, manager) is manager
    # Off by default: no model hook, or no separate draft pool, keeps the target-only transfer.
    assert select_disagg_draft_kv_cache_manager(SimpleNamespace(), manager) is None
    assert select_disagg_draft_kv_cache_manager(hooked, None) is None
    monkeypatch.setenv(DISABLE_DISAGG_DRAFT_KV_ENV, "1")
    assert select_disagg_draft_kv_cache_manager(hooked, manager) is None


# Target and draft pools deliberately share role labels and global layer ids: one pool mapping
# would cross-match them, so the draft set must go through its own registrar.
_ROLES = frozenset({"key", "value"})
_LAYER_IDS = [0, 1]
_RID = 4242
_SENTINEL = -1
_TARGET_TPB, _TARGET_DIM, _TARGET_HEADS = 64, 8, 8
_DRAFT_TPB, _DRAFT_DIM, _DRAFT_HEADS = 32, 16, 4
_DRAFT_WINDOW = 2048
# The context side's last prefill chunk starts this far before the prompt end: its windowed draft
# pool still holds the window behind that chunk start, a superset of what generation keeps.
_CTX_LAST_CHUNK = 4096


def _blocks(tokens: int, tpb: int) -> int:
    return (tokens + tpb - 1) // tpb


def _window_start_block(history: int, tpb: int) -> int:
    """First ordinal a windowed pool still holds at ``history`` (released below it)."""
    return max(0, (history + 1 - _DRAFT_WINDOW) // tpb)


def _value(layer, kv, head, pos, dim):
    """The K/V the context side stored: f(layer, K/V, global head, position, dim) as int16."""
    return ((layer * 2 + kv) * 1009 + head * 131 + pos * 7 + dim * 3) % 30011


class _Pool:
    """A host-memory paged pool shaped ``[slot, layer, K/V, head, token, dim]`` (V2 HND)."""

    def __init__(self, num_slots, heads, tpb, head_dim, window=None):
        self.window = window
        shape = (num_slots, len(_LAYER_IDS), 2, heads, tpb, head_dim)
        self.array = np.full(shape, _SENTINEL, dtype=np.int16)

    def page_table(self) -> KVCachePageTable:
        num_slots, layers, _, heads, tpb, dim = self.array.shape
        buf = heads * tpb * dim * self.array.itemsize
        entries = [(i, (2 * i + kv) * buf, buf) for i in range(layers) for kv in range(2)]
        view = PoolView(
            pool_idx=0,
            buffer_entries=np.array(entries, dtype=BUFFER_ENTRY_DTYPE),
            pool_role=_ROLES,
            mapper_kind=MapperKind.INDEXED,
            bytes_per_layer=2 * buf,
            num_kv_heads=heads,
        )
        pool = PhysicalPool(
            base_address=self.array.ctypes.data,
            slot_bytes=self.array[0].nbytes,
            num_slots=num_slots,
        )
        group = AttentionLayerGroup(
            pool_group_idx=0,
            kv_head_num_per_rank=heads,
            sliding_window_size=self.window,
            local_layers=[LocalLayer(i, g) for i, g in enumerate(_LAYER_IDS)],
            pool_views=[view],
        )
        return KVCachePageTable(
            tokens_per_block=tpb,
            layer_groups=[group],
            pool_groups=[PhysicalPoolGroup(pools=[pool])],
        )

    def fill(self, table: np.ndarray) -> None:
        """Store f(...) at every block the positional table holds."""
        _, layers, _, heads, tpb, dim = self.array.shape
        layer, kv, h, t, d = np.indices((layers, 2, heads, tpb, dim))
        for ordinal, slot in enumerate(table):
            if slot >= 0:
                self.array[slot] = _value(layer, kv, h, ordinal * tpb + t, d)


def _attention(pool: _Pool, adp: bool) -> AttentionInfo:
    _, _, _, heads, tpb, dim = pool.array.shape
    return AttentionInfo(heads, tpb, dim, pool.array.itemsize, adp, False)


def _rank_info(name, tp_size, tp_rank, adp, target, draft) -> RankInfo:
    ri = RankInfo(
        instance_name=name,
        instance_rank=tp_rank,
        tp_size=tp_size,
        tp_rank=tp_rank,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[len(_LAYER_IDS)],
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
        dp_size=tp_size if adp else 1,
        dp_rank=tp_rank if adp else 0,
        attention=_attention(target, adp),
        page_table=target.page_table(),
    )
    if draft is not None:
        ri.draft_attention = _attention(draft, adp)
        ri.draft_page_table = draft.page_table()
    return ri


def _positional(num_blocks: int, first_held: int, slot_of) -> np.ndarray:
    table = np.full(num_blocks, -1, dtype=np.int64)
    for ordinal in range(first_held, num_blocks):
        table[ordinal] = slot_of(ordinal)
    return table


class _Context:
    """Context rank 0 of CTX TP2 with attention DP after its prefill.

    ``reuse_prefix`` > 0 is a prefix-reuse hit: the drafter stored only ``[reuse_prefix, prompt)``.
    """

    def __init__(self, prompt_len, with_draft=True, reuse_prefix=0):
        self.prompt_len = prompt_len
        n_target, n_draft = _blocks(prompt_len, _TARGET_TPB), _blocks(prompt_len, _DRAFT_TPB)
        self.target = _Pool(n_target + 5, _TARGET_HEADS, _TARGET_TPB, _TARGET_DIM)
        self.draft = _Pool(n_draft + 7, _DRAFT_HEADS, _DRAFT_TPB, _DRAFT_DIM, _DRAFT_WINDOW)
        self.target_table = _positional(n_target, 0, lambda o: o + 5)
        first = _window_start_block(max(reuse_prefix, prompt_len - _CTX_LAST_CHUNK), _DRAFT_TPB)
        self.draft_table = _positional(n_draft, first, lambda o: o + 7)
        self.target.fill(self.target_table)
        self.draft.fill(self.draft_table)
        for ordinal, slot in enumerate(self.draft_table):
            low = ordinal * _DRAFT_TPB
            if slot >= 0 and low < reuse_prefix:
                self.draft.array[slot][:, :, :, : min(reuse_prefix - low, _DRAFT_TPB)] = _SENTINEL
        draft = self.draft if with_draft else None
        self.rank_info = _rank_info("ctx", 2, 0, True, self.target, draft)
        self.sender = Sender.__new__(Sender)
        self.sender._registrar = PeerRegistrar(
            self.rank_info, KVRegionExtractorV1(self.rank_info.page_table)
        )
        self.sender._draft_kv_counters = DraftKvCounters("context")
        if with_draft:
            draft_ri = self.rank_info.draft_view()
            self.sender._draft_registrar = PeerRegistrar(
                draft_ri, KVRegionExtractorV1(draft_ri.page_table)
            )

    def register(self, gen_ri: RankInfo) -> None:
        """What the sender's REGISTER_RANK_INFO handler does, minus the transfer agent."""
        gen_ri = RankInfo.from_bytes(gen_ri.to_bytes())  # as the wire delivers it
        peer_draft_ri = check_draft_kv_peer(self.sender._draft_registrar, gen_ri)
        self.sender._registrar.register(gen_ri.instance_name, gen_ri.instance_rank, gen_ri)
        if peer_draft_ri is not None:
            self.sender._register_draft_peer(gen_ri, peer_draft_ri)
        else:
            self.sender._note_draft_peer_not_engaged(gen_ri)

    def chunk(self, *, with_draft=True) -> Chunk:
        return Chunk(
            block_ids_per_layer_groups=[self.target_table],
            kind_per_layer_group=[CacheKind.PAGED],
            token_range=TokenRange(start=0, end=self.prompt_len),
            is_last=True,
            draft_block_ids_per_layer_groups=[self.draft_table] if with_draft else None,
        )

    def write(self, gen, chunk, *, with_draft=True):
        """The write meta this rank builds for ``gen``'s request."""
        task = KVSendTask(
            chunk,
            DisaggregatedParams(disagg_request_id=_RID),
            slice_id=0,
            prompt_len=self.prompt_len,
        )
        return self.sender._build_kv_write_meta(task, gen.req_info(with_draft=with_draft))


class _Generation:
    """One generation TP rank (no attention DP): target and drafter heads split by TP."""

    def __init__(self, prompt_len, tp_size, tp_rank, with_draft=True):
        n_target, n_draft = _blocks(prompt_len, _TARGET_TPB), _blocks(prompt_len, _DRAFT_TPB)
        heads = max(1, _TARGET_HEADS // tp_size)
        self.target = _Pool(n_target + 2, heads, _TARGET_TPB, _TARGET_DIM)
        heads = max(1, _DRAFT_HEADS // tp_size)
        self.draft = _Pool(n_draft + 3, heads, _DRAFT_TPB, _DRAFT_DIM, _DRAFT_WINDOW)
        # Reversed slot order, so a pointer-arithmetic slip cannot pass by accident.
        self.target_table = _positional(n_target, 0, lambda o: n_target + 1 - o)
        first = _window_start_block(prompt_len, _DRAFT_TPB)
        self.draft_table = _positional(n_draft, first, lambda o: n_draft + 2 - o)
        draft = self.draft if with_draft else None
        self.rank_info = _rank_info("gen", tp_size, tp_rank, False, self.target, draft)

    def req_info(self, *, with_draft=True) -> RecvReqInfo:
        info = RecvReqInfo(
            sender_req_id=_RID,
            instance_name=self.rank_info.instance_name,
            instance_rank=self.rank_info.instance_rank,
            block_ids_per_layer_groups=[self.target_table],
            unique_rid=_RID,
            draft_block_ids_per_layer_groups=[self.draft_table] if with_draft else None,
        )
        return RecvReqInfo.from_bytes(info.to_bytes())  # as the wire delivers it


def _apply(write_meta) -> None:
    for src, dst, size in zip(write_meta.src_ptrs, write_meta.dst_ptrs, write_meta.sizes):
        ctypes.memmove(int(dst), int(src), int(size))


def _assert_target_only_write(meta, gen, prompt_len, gen_tp, rank):
    """``meta`` lands the feature-off target bytes and moves no draft byte."""
    ref_ctx = _Context(prompt_len, with_draft=False)
    ref_gen = _Generation(prompt_len, gen_tp, rank, with_draft=False)
    ref_ctx.register(ref_gen.rank_info)
    ref = ref_ctx.write(ref_gen, ref_ctx.chunk(with_draft=False), with_draft=False)
    _apply(meta)
    _apply(ref)
    assert np.array_equal(gen.target.array, ref_gen.target.array)
    assert (gen.draft.array == _SENTINEL).all()
    assert int(meta.sizes.sum()) == int(ref.sizes.sum())


class _Worker:
    """The drafter state the context side's forward left for the request, and the seeds."""

    def __init__(self, ctx_len=None, ctx_base=0):
        event = SimpleNamespace(synchronize=lambda: None)
        self.ready = {} if ctx_len is None else {_RID: (event, ctx_len, ctx_base)}
        self.seeds = {}

    def take_disagg_draft_ctx_ready(self, request_id):
        return self.ready.pop(request_id, None)

    def seed_disagg_draft_ctx(self, request_id, ctx_len, ctx_base, prompt_len):
        self.seeds[request_id] = (ctx_len, ctx_base, prompt_len)


def _transceiver(rank_info, worker) -> KvCacheTransceiverV2:
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._draft_ctx_owner = worker
    transceiver._draft_page_table = rank_info.draft_page_table
    transceiver._draft_kv_ctx_counters = DraftKvCounters("context")
    transceiver._draft_kv_gen_counters = DraftKvCounters("generation")
    return transceiver


def _context_decision(ctx, worker, style, chunk=None):
    """The context side's last-piece decision: (transceiver, request, chunk to publish)."""
    transceiver = _transceiver(ctx.rank_info, worker)
    params = DisaggregatedParams(disagg_request_id=_RID, schedule_style=style)
    request = SimpleNamespace(
        py_request_id=_RID,
        prompt_len=ctx.prompt_len,
        is_generation_only_request=False,
        py_disaggregated_params=params,
    )
    local = chunk if chunk is not None else ctx.chunk()
    extent = transceiver._await_draft_ctx(request, CacheExtent(name=_RID, local=local))
    return transceiver, request, extent.local


def _generation_request(prompt_len, style, ctx_request):
    """The generation request as the context side's response (or aux slot) delivers it."""
    params = DisaggregatedParams(disagg_request_id=_RID, schedule_style=style)
    request = SimpleNamespace(py_request_id=_RID, prompt_len=prompt_len)
    if style == DisaggScheduleStyle.CONTEXT_FIRST:
        params.draft_ctx_state = encode_draft_ctx_state(*ctx_request.py_draft_ctx_aux)
    else:
        request.py_draft_ctx_aux = ctx_request.py_draft_ctx_aux
    request.py_disaggregated_params = params
    return request


@pytest.mark.parametrize(
    "gen_tp, prompt_len, reuse_prefix, style",
    [
        (4, 4097, 0, DisaggScheduleStyle.GENERATION_FIRST),
        (8, 9000, 8200, DisaggScheduleStyle.CONTEXT_FIRST),
        (4, 33, 16, DisaggScheduleStyle.CONTEXT_FIRST),
    ],
)
def test_draft_window_lands_head_sliced_and_bitwise(gen_tp, prompt_len, reuse_prefix, style):
    """The window travels: the drafter reads the context's rows, the target bytes are unchanged.

    No other draft slot is touched, and the target pool holds exactly the feature-off bytes.
    ``reuse_prefix`` > 0 is a reuse hit: the drafter stored only the tail from the reused position
    on and reads past ``ctx_base = ceil(reuse_prefix / page)`` pages; generation seeds the same.
    """
    ctx = _Context(prompt_len, reuse_prefix=reuse_prefix)
    base = _blocks(reuse_prefix, _DRAFT_TPB)
    transceiver, ctx_request, chunk = _context_decision(ctx, _Worker(prompt_len, base), style)
    assert transceiver._draft_kv_ctx_counters.sent == 1
    assert ctx_request.py_draft_ctx_aux == (prompt_len, base, True)

    gen_request = _generation_request(prompt_len, style, ctx_request)
    assert KvCacheTransceiverV2._received_draft_ctx_state(gen_request) == (prompt_len, base)
    for rank in range(gen_tp):
        gen = _Generation(prompt_len, gen_tp, rank)
        ctx.register(gen.rank_info)
        meta = ctx.write(gen, chunk)
        ref_ctx = _Context(prompt_len, with_draft=False)
        ref_gen = _Generation(prompt_len, gen_tp, rank, with_draft=False)
        ref_ctx.register(ref_gen.rank_info)
        _apply(ref_ctx.write(ref_gen, ref_ctx.chunk(with_draft=False), with_draft=False))
        _apply(meta)
        assert meta.expected_transfers == gen_tp
        assert np.array_equal(gen.target.array, ref_gen.target.array)
        head = rank if gen_tp == 4 else rank // 2  # duplicate_kv_weight at TP8
        common = (ctx.draft_table >= 0) & (gen.draft_table >= 0)
        assert common.any() and (gen.draft_table >= 0).sum() == common.sum()
        for ordinal in np.flatnonzero(common):
            received = gen.draft.array[gen.draft_table[ordinal]]
            stored = ctx.draft.array[ctx.draft_table[ordinal]][:, :, head : head + 1]
            assert np.array_equal(received, stored), f"ordinal {ordinal}, rank {rank}"
            layer, kv, _, t, d = np.indices(received.shape)
            pos = ordinal * _DRAFT_TPB + t
            mask = pos >= reuse_prefix  # rows the drafter stored are f(...) exactly
            assert np.array_equal(received[mask], _value(layer, kv, head, pos, d)[mask])
        written = {int(gen.draft_table[o]) for o in np.flatnonzero(common)}
        for slot in range(gen.draft.array.shape[0]):
            if slot not in written:
                assert (gen.draft.array[slot] == _SENTINEL).all(), f"slot {slot} was written"

    worker = _Worker()
    gen_transceiver = _transceiver(gen.rank_info, worker)
    gen_transceiver._seed_draft_ctx(gen_request)
    assert worker.seeds[_RID] == (prompt_len, base, prompt_len)


@pytest.mark.parametrize(
    "ctx_len, ctx_base, hole, reason",
    [
        (None, 0, False, "no_store_event"),
        (0, 0, False, "ctx_len_mismatch"),  # the drafter stored nothing
        (4097, 200, False, "reuse_base"),  # a base past the prompt's pages
        (4097, 0, True, "page_mismatch"),  # a window page is missing
    ],
)
def test_a_window_that_cannot_be_served_moves_no_draft_byte(ctx_len, ctx_base, hole, reason):
    """The request still travels with its target bytes; the drafter starts empty."""
    ctx = _Context(4097)
    chunk = ctx.chunk()
    if hole:
        draft_table = ctx.draft_table.copy()
        draft_table[-1] = -1
        chunk = replace(chunk, draft_block_ids_per_layer_groups=[draft_table])
    transceiver, request, chunk = _context_decision(
        ctx, _Worker(ctx_len, ctx_base), DisaggScheduleStyle.GENERATION_FIRST, chunk
    )
    assert request.py_draft_ctx_aux == (0, 0, False)
    assert chunk.draft_block_ids_per_layer_groups is None
    assert transceiver._draft_kv_ctx_counters.fallback == {reason: 1}
    gen = _Generation(4097, 4, 1)
    ctx.register(gen.rank_info)
    _assert_target_only_write(ctx.write(gen, chunk), gen, 4097, 4, 1)


@pytest.mark.parametrize("ctx_draft", [False, True], ids=["gen_only", "ctx_only"])
def test_mixed_peers_degrade_to_target_only(ctx_draft):
    ctx = _Context(4097, with_draft=ctx_draft)
    gen = _Generation(4097, 4, 0, with_draft=not ctx_draft)
    ctx.register(gen.rank_info)  # never raises
    meta = ctx.write(gen, ctx.chunk(with_draft=ctx_draft), with_draft=not ctx_draft)
    _assert_target_only_write(meta, gen, 4097, 4, 0)
    assert ctx.sender._draft_kv_counters.fallback == {"peer_not_engaged": 1}


@pytest.mark.parametrize("mutate", ["fp16_vs_bf16", "pipeline_parallel", "none"])
def test_incompatible_draft_pools_are_refused(mutate):
    """Equal element sizes do not make BF16 and FP16 pools compatible; PP never ships a window."""
    ctx, gen = _Context(64), _Generation(64, 4, 0)
    ctx.rank_info.draft_pool_kv_dtype = "BF16"
    gen.rank_info.draft_pool_kv_dtype = "HALF" if mutate == "fp16_vs_bf16" else "BF16"
    gen_ri = RankInfo.from_bytes(gen.rank_info.to_bytes()).draft_view()
    if mutate == "pipeline_parallel":
        gen_ri = replace(gen_ri, pp_size=2)
    for a, b in ((ctx.rank_info.draft_view(), gen_ri), (gen_ri, ctx.rank_info.draft_view())):
        why = draft_peer_mismatch(a, b)
        assert (why is None) == (mutate == "none"), why
