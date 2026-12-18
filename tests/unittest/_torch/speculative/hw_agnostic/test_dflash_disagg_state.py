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
"""DFlash drafter state over a disaggregated KV transfer (TRTLLM_DFLASH_DISAGG_STATE=1).

The context side stages a request's dense arena slot, the transfer moves the staging slot as one
(src, dst, nbytes) fragment, and the generation side installs it into the arena slot the request
gets. The installed slot must equal the context slot bit for bit (K, V, ctx_len, base), which is
the slot an aggregated worker would hold after the same prefill; anything that cannot be installed
is counted and refused, never silently drafted from. The fragment copy here stands in for NIXL
(cudaMemcpy of the same pointers and size the sender appends to the KV write).
"""

import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.speculative import dflash
from tensorrt_llm._torch.speculative.dflash import (
    DFlashDisaggState,
    DFlashSpecMetadata,
    DFlashWorker,
    _disagg_state_chunk_bytes,
    disagg_state_registry,
)
from tensorrt_llm.llmapi import DFlashDecodingConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="staging slots live on the GPU"
)

L, CAP, NKV, HD = 2, 40, 2, 16
SLOTS = 4  # arena slots per worker (3 requests + the dummy)


def _memcpy(dst: int, src: int, nbytes: int) -> None:
    try:
        from cuda.bindings import runtime as cudart
    except ImportError:  # older cuda-python
        from cuda import cudart
    err = cudart.cudaMemcpy(dst, src, nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice)[0]
    assert int(err) == 0, err
    torch.cuda.synchronize()


def _worker(monkeypatch, fill: bool) -> DFlashWorker:
    monkeypatch.setenv("TRTLLM_DFLASH_WINDOWED_CTX_ARENA", "1")
    w = DFlashWorker(DFlashDecodingConfig(max_draft_len=7), Mapping())
    g = torch.Generator(device="cuda").manual_seed(1234)
    shape = (SLOTS, L, CAP, NKV, HD)
    if fill:
        w._ctx_k_buf = torch.randn(shape, generator=g, device="cuda").to(torch.bfloat16)
        w._ctx_v_buf = torch.randn(shape, generator=g, device="cuda").to(torch.bfloat16)
    else:
        w._ctx_k_buf = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
        w._ctx_v_buf = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    w._ctx_len = torch.zeros(SLOTS, dtype=torch.long, device="cuda")
    w._ctx_base = torch.zeros(SLOTS, dtype=torch.long, device="cuda")
    w._ctx_len_host = [0] * SLOTS
    w._ctx_base_host = [0] * SLOTS
    w._ctx_keep = 32
    w._ctx_buf_inited = True
    w._dummy_slot = SLOTS - 1
    w._free_slots.extend(range(SLOTS - 1))
    w._batch_to_slot = torch.zeros(SLOTS - 1, dtype=torch.long, device="cuda")
    return w


def _registry(slots: int = 4) -> tuple[DFlashDisaggState, list]:
    reg = []
    st = DFlashDisaggState()
    st.attach(lambda ptr, n: reg.append((ptr, n)))
    assert st.ensure_pool(L, CAP, NKV, HD, torch.bfloat16, default_slots=slots)
    # the whole fabric region is registered, from its chunk base (DFLASH_STATE_FABRIC_POOL); the pool is its prefix
    assert reg == [(st._fabric.base_ptr, st._fabric.size)]
    assert st.pool.data_ptr() == st._fabric.base_ptr and st._fabric.size >= st.pool.numel()
    assert st._fabric.size % _disagg_state_chunk_bytes() == 0
    return st, reg


def _ctx_side(monkeypatch, rid=7, ctx_len=1000, base=968):
    ctx_w = _worker(monkeypatch, fill=True)
    ctx_w._ctx_len_host[1], ctx_w._ctx_base_host[1] = ctx_len, base
    ctx_w._ctx_len[1], ctx_w._ctx_base[1] = ctx_len, base
    ctx, _ = _registry()
    ctx.capture(ctx_w, rid, 1)
    ctx.bind(rid, rid)
    return ctx_w, ctx


def _transfer(ctx, gen, sid_ctx, sid_gen):
    dst = gen.receive_slot(sid_gen)
    frag = ctx.fragment(sid_ctx, dst)
    assert frag is not None and frag[1] == dst[0] and frag[2] == dst[1] == ctx.slot_bytes
    _memcpy(frag[1], frag[0], frag[2])


def test_default_off(monkeypatch):
    monkeypatch.delenv("TRTLLM_DFLASH_DISAGG_STATE", raising=False)
    assert disagg_state_registry() is None
    from tensorrt_llm._torch.disaggregation.native.transfer import RecvReqInfo, _dflash_state

    assert _dflash_state() is None
    info = RecvReqInfo(1, "gen", 0, [np.array([3, -1], dtype=np.int64)], 1)
    import msgpack

    assert "dflash_state" not in msgpack.unpackb(info.to_bytes(), raw=False)
    back = RecvReqInfo.from_bytes(info.to_bytes())
    assert back.dflash_state is None
    info.dflash_state = [123, 456]
    assert RecvReqInfo.from_bytes(info.to_bytes()).dflash_state == [123, 456]


def test_installed_slot_equals_context_slot_bitwise(monkeypatch):
    ctx_w, ctx = _ctx_side(monkeypatch)
    gen_w = _worker(monkeypatch, fill=False)
    gen, _ = _registry()
    _transfer(ctx, gen, 7, 7)
    gen.received(7, rid=7)
    assert gen.install(gen_w, 7, 2) is True
    torch.cuda.synchronize()
    for a, b in ((ctx_w._ctx_k_buf, gen_w._ctx_k_buf), (ctx_w._ctx_v_buf, gen_w._ctx_v_buf)):
        assert torch.equal(b[2].view(torch.int16), a[1].view(torch.int16))
        assert int(b[0].abs().sum()) == 0 and int(b[1].abs().sum()) == 0  # other slots untouched
    assert gen_w._ctx_len_host[2] == 1000 and gen_w._ctx_base_host[2] == 968
    assert gen_w._ctx_len.tolist()[2] == 1000 and gen_w._ctx_base.tolist()[2] == 968
    assert gen.counters["installed"] == 1 and gen.counters["install_failed"] == 0
    free_before = len(gen._free)
    gen.poll()
    assert len(gen._free) == free_before + 1
    assert int(gen._hdr(0).abs().sum()) == 0  # released slots carry no header
    ctx.release_sent(7)
    assert len(ctx._free) == 4 and int(ctx._hdr(0).abs().sum()) == 0


def test_the_latest_capture_is_the_one_sent(monkeypatch):
    """Chunked prefill captures every chunk; the last chunk's state must travel."""
    ctx_w = _worker(monkeypatch, fill=True)
    ctx, _ = _registry()
    ctx_w._ctx_len_host[1], ctx_w._ctx_base_host[1] = 500, 0
    ctx.capture(ctx_w, 7, 1)
    ctx_w._ctx_k_buf[1].add_(1)
    ctx_w._ctx_len_host[1], ctx_w._ctx_base_host[1] = 900, 868
    ctx.capture(ctx_w, 7, 1)
    ctx.bind(7, 7)
    gen_w = _worker(monkeypatch, fill=False)
    gen, _ = _registry()
    _transfer(ctx, gen, 7, 7)
    gen.received(7, rid=7)
    assert gen.install(gen_w, 7, 0)
    torch.cuda.synchronize()
    assert torch.equal(gen_w._ctx_k_buf[0].view(torch.int16), ctx_w._ctx_k_buf[1].view(torch.int16))
    assert (gen_w._ctx_len_host[0], gen_w._ctx_base_host[0]) == (900, 868)
    assert ctx.counters["captured"] == 2 and len(ctx._free) == 3  # one staging slot per request


@pytest.mark.parametrize(
    "case, reason",
    [
        ("wrong_session", "header key"),
        ("nothing_arrived", "magic absent"),
        ("no_receive_slot", "no staging slot"),
        ("no_arena_slot", "no free drafter arena slot"),
        ("beyond_max_ctx", "above the drafter's logical max_ctx 999"),
    ],
)
def test_install_refuses_and_counts(monkeypatch, case, reason):
    ctx_w, ctx = _ctx_side(monkeypatch)
    gen_w = _worker(monkeypatch, fill=False)
    gen, _ = _registry()
    arena_slot = 2
    if case == "wrong_session":
        _transfer(ctx, gen, 7, 8)  # the slot published for session 8 got session 7's state
        gen.received(8, rid=8)
        rid = 8
    elif case == "nothing_arrived":
        gen.receive_slot(9)
        gen.received(9, rid=9)
        rid = 9
    elif case == "no_receive_slot":
        gen.received(10, rid=10)  # receive_slot never ran (pool exhausted)
        rid = 10
    elif case == "beyond_max_ctx":
        # the generation drafter's ctx_len ceiling below the context side's request
        _transfer(ctx, gen, 7, 7)
        gen.received(7, rid=7)
        rid = 7
        gen_w._max_ctx = 999  # the context side's ctx_len is 1000
    else:
        _transfer(ctx, gen, 7, 7)
        gen.received(7, rid=7)
        rid, arena_slot = 7, None
    warnings = []  # the TRT-LLM logger does not propagate to pytest's caplog
    monkeypatch.setattr(dflash.logger, "warning", lambda msg, *a, **k: warnings.append(str(msg)))
    assert gen.install(gen_w, rid, arena_slot) is False
    torch.cuda.synchronize()
    assert gen.counters["install_failed"] == 1 and gen.counters["installed"] == 0
    assert len(warnings) == 1 and "install FAILED" in warnings[0] and reason in warnings[0]
    assert int(gen_w._ctx_k_buf.abs().sum()) == 0 and gen_w._ctx_len_host == [0] * SLOTS
    assert len(gen._free) == 4 and int(gen.pool[:, :64].sum()) == 0


def test_install_at_the_drafter_ceiling_is_accepted(monkeypatch):
    """ctx_len equal to the generation drafter's logical max_ctx installs (the refusal is strictly above it)."""
    ctx_w, ctx = _ctx_side(monkeypatch)
    gen_w = _worker(monkeypatch, fill=False)
    gen_w._max_ctx = 1000
    gen, _ = _registry()
    _transfer(ctx, gen, 7, 7)
    gen.received(7, rid=7)
    assert gen.install(gen_w, 7, 2) is True
    torch.cuda.synchronize()
    assert gen_w._ctx_len_host[2] == 1000 and gen.counters["install_failed"] == 0


def test_install_refuses_above_a_lowered_ceiling(monkeypatch):
    """The real KV cache manager serves LESS than the probe (new < old): _refresh_served_length lowers _max_ctx, the
    published position ceiling keeps the larger value, and the install refusal follows _max_ctx."""
    from unittest.mock import MagicMock

    ctx_w, ctx = _ctx_side(monkeypatch)  # ctx_len 1000
    gen_w = _worker(monkeypatch, fill=False)
    gen_w._max_ctx, gen_w._compute_block_size, gen_w._ctx_cols = 1200, 8, CAP
    gen_w._ctx_served_manager = MagicMock(max_seq_len=1200)
    monkeypatch.setenv("TRTLLM_DFLASH_SERVED_LENGTH_FOLLOW", "1")  # opt-in
    drafter = MagicMock()
    drafter.config = MagicMock(max_position_embeddings=1 << 20)
    drafter._runtime_position_ceiling = dflash.dflash_position_ceiling(1200, 8, 7)
    metadata = MagicMock(spec=["kv_cache_manager"])
    metadata.kv_cache_manager = MagicMock(max_seq_len=999)
    gen_w._refresh_served_length(drafter, metadata)
    assert (
        gen_w._max_ctx == 999
        and drafter._runtime_position_ceiling == dflash.dflash_position_ceiling(1200, 8, 7)
    )
    gen, _ = _registry()
    _transfer(ctx, gen, 7, 7)
    gen.received(7, rid=7)
    warnings = []
    monkeypatch.setattr(dflash.logger, "warning", lambda msg, *a, **k: warnings.append(str(msg)))
    assert gen.install(gen_w, 7, 2) is False
    torch.cuda.synchronize()
    assert len(warnings) == 1 and "above the drafter's logical max_ctx 999" in warnings[0]
    assert gen_w._ctx_len_host == [0] * SLOTS and gen.counters["install_failed"] == 1


def test_requests_without_a_transfer_are_left_alone(monkeypatch):
    gen_w = _worker(monkeypatch, fill=False)
    gen, _ = _registry()
    assert gen.install(gen_w, 42, 0) is None  # warmup / aggregated request
    assert not gen.counters


def test_context_pool_exhaustion_is_counted_and_unbound_captures_reclaimed(monkeypatch):
    ctx_w = _worker(monkeypatch, fill=True)
    ctx, _ = _registry(slots=1)
    ctx.capture(ctx_w, 1, 0)
    ctx.capture(ctx_w, 2, 1)  # the only slot holds request 1's capture (fresh)
    assert ctx.counters["ctx_pool_exhausted"] == 1
    clock = [time.monotonic()]
    monkeypatch.setattr(dflash.time, "monotonic", lambda: clock[0])
    clock[0] += 31.0  # request 1 never bound (a warmup dummy): reclaimed on exhaustion
    ctx.capture(ctx_w, 2, 1)
    assert (
        ctx.counters["ctx_unbound_reclaimed"] == 1
        and 2 in ctx._ctx_by_req
        and 1 not in ctx._ctx_by_req
    )
    ctx.bind(2, 2)
    clock[0] += 1000.0
    ctx.capture(ctx_w, 3, 0)  # a bound capture is never reclaimed
    assert ctx.counters["ctx_pool_exhausted"] == 2 and ctx._ctx_by_key == {2: 0}


def test_unattached_registry_allocates_nothing_until_a_transfer_worker_attaches():
    st = DFlashDisaggState()
    assert st.ensure_pool(L, CAP, NKV, HD, torch.bfloat16, default_slots=2) is False
    assert st.pool is None
    reg = []
    st.attach(lambda ptr, n: reg.append(n))
    assert st.pool is not None and reg == [st._fabric.size]
    st.detach()
    reg2 = []
    st.attach(lambda ptr, n: reg2.append(n))  # the final executor's worker after KV estimation
    assert reg2 == [st._fabric.size]  # the same region again


def test_prepare_installs_on_first_slot_assignment(monkeypatch):
    ctx_w, ctx = _ctx_side(monkeypatch)
    gen_w = _worker(monkeypatch, fill=False)
    gen, _ = _registry()
    _transfer(ctx, gen, 7, 7)
    gen.received(7, rid=7)
    monkeypatch.setattr(dflash, "_DISAGG_STATE", gen)
    md = SimpleNamespace(
        request_ids=[7, 5],
        num_generations=2,
        batch_indices_cuda=torch.zeros(4, dtype=torch.int, device="cuda"),
        step_input_stager=None,
        _dflash_worker=gen_w,
    )
    DFlashSpecMetadata.prepare(md)
    torch.cuda.synchronize()
    slot = gen_w._req_to_slot[7]
    assert torch.equal(
        gen_w._ctx_k_buf[slot].view(torch.int16), ctx_w._ctx_k_buf[1].view(torch.int16)
    )
    assert gen_w._ctx_len_host[slot] == 1000 and gen_w._ctx_base_host[slot] == 968
    # The step defers the new slots' {slot: 0} resets into one write after the loop; the install must come after it, or
    # that write clobbers the installed length and base (host and device) and the request drafts from an empty window.
    assert gen_w._ctx_len.tolist()[slot] == 1000 and gen_w._ctx_base.tolist()[slot] == 968
    assert gen_w._ctx_len_host[gen_w._req_to_slot[5]] == 0  # no transfer: empty arena, not counted
    assert gen.counters["installed"] == 1 and gen.counters["install_failed"] == 0
    assert gen_w._batch_to_slot.tolist()[:2] == [slot, gen_w._req_to_slot[5]]


def test_sender_fragment_needs_one_writer(monkeypatch):
    monkeypatch.setenv("TRTLLM_DFLASH_DISAGG_STATE", "1")
    from tensorrt_llm._torch.disaggregation.native.transfer import RecvReqInfo, Sender

    ctx_w, ctx = _ctx_side(monkeypatch)
    monkeypatch.setattr(dflash, "_DISAGG_STATE", ctx)
    info = RecvReqInfo(7, "gen", 0, [], 7, dflash_state=[1 << 20, ctx.slot_bytes])
    assert Sender._dflash_state_fragment(7, info, expected_transfers=2) is None
    assert ctx.counters["ctx_multi_writer_skipped"] == 1
    frag = Sender._dflash_state_fragment(7, info, expected_transfers=1)
    assert frag == (ctx._slot_ptr(ctx._ctx_by_key[7]), 1 << 20, ctx.slot_bytes)
    bad = RecvReqInfo(7, "gen", 0, [], 7, dflash_state=[1 << 20, ctx.slot_bytes + 256])
    assert Sender._dflash_state_fragment(7, bad, expected_transfers=1) is None
    assert ctx.counters["ctx_dst_size_mismatch"] == 1


def test_kv_digest_compares_held_blocks_bitwise():
    from tensorrt_llm._torch.disaggregation.base import CacheKind
    from tensorrt_llm._torch.disaggregation.resource.page import BUFFER_ENTRY_DTYPE, PhysicalPool
    from tensorrt_llm._torch.disaggregation.transceiver import _KvDigest

    def table(pool_tensor):
        entries = np.array([(0, 0, 64), (1, 128, 64)], dtype=BUFFER_ENTRY_DTYPE)  # 2 layers, gap
        pool = PhysicalPool(
            base_address=pool_tensor.data_ptr(), slot_bytes=64, num_slots=8, slot_stride_bytes=256
        )
        lg = SimpleNamespace(
            kind=CacheKind.PAGED,
            pool_group_idx=0,
            pool_views=[SimpleNamespace(pool_idx=0, buffer_entries=entries)],
        )
        return SimpleNamespace(layer_groups=[lg], pool_groups=[SimpleNamespace(pools=[pool])])

    g = torch.Generator(device="cuda").manual_seed(7)
    ctx_pool = torch.randint(0, 255, (8 * 256,), generator=g, device="cuda", dtype=torch.uint8)
    gen_pool = torch.zeros_like(ctx_pool)
    ctx_ids = np.array([5, 2, -1], dtype=np.int64)  # ordinals 0, 1 held; 2 evicted (SWA)
    gen_ids = np.array([0, 6, 3], dtype=np.int64)
    for o in (0, 1):  # the transfer copies the buffer ranges only
        for off in (0, 128):
            s, d = ctx_ids[o] * 256 + off, gen_ids[o] * 256 + off
            gen_pool[d : d + 64] = ctx_pool[s : s + 64]
    gen_pool[64:128] = 9  # bytes between the buffer ranges of ordinal 0 never count
    dig = _KvDigest.__new__(_KvDigest)
    dig._weights = {}
    a = dig.blocks(table(ctx_pool), [ctx_ids])[0]
    b = dig.blocks(table(gen_pool), [gen_ids])[0]
    assert a["ords"] == [0, 1] and b["ords"] == [0, 1, 2]
    assert a["d"] == b["d"][:2]
    gen_pool[6 * 256 + 130] ^= 1  # one bit of layer 1 in ordinal 1
    c = dig.blocks(table(gen_pool), [gen_ids])[0]
    assert c["d"][0] == a["d"][0] and c["d"][1] != a["d"][1]


@pytest.mark.parametrize(
    "nbytes, max_piece", [(1 << 20, 65536), (1000, 65536), (65536 * 3 + 256, 65536), (4096, 100)]
)
def test_drafter_fragment_is_cut_into_kv_sized_pieces(nbytes, max_piece):
    from tensorrt_llm._torch.disaggregation.native.transfer import Sender

    src, dst, sizes = Sender._dflash_pieces(1 << 30, 1 << 31, nbytes, max_piece)
    assert int(sizes.sum()) == nbytes and (sizes[:-1] % 16 == 0).all()
    assert int(sizes.max()) <= max(16, min(max_piece, nbytes) // 16 * 16)
    assert (np.diff(src) == sizes[:-1]).all() and (dst - src == (1 << 31) - (1 << 30)).all()
    assert src[0] == 1 << 30
