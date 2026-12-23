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
"""Native trtllm-gen decode for MiniMax-M3's dense attention layers.

The kernel reads its pages from a flat sub-page view of the K/V pool, so both
halves of that addressing are covered here: the block-table expansion that
names this layer's K and V sub-pages, and the prepared-query TrtllmGenFmha call
itself against a PyTorch oracle. The call runs on a step's prepared attention
metadata whose cache manager is then swapped for a stub that holds the pool,
so the pool rooting and sub-page table conventions are exercised without
standing up a model.
"""

from __future__ import annotations

import contextlib
import math
from typing import Iterator, List

import pytest
import torch

import tensorrt_llm
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.trtllm_gen_dense_decode import (
    dense_decode_unsupported_reason,
    minimax_m3_trtllm_gen_dense_decode,
    subpage_block_table,
    uniform_subpages_per_slot,
    write_subpage_block_table,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm._utils import torch_dtype_to_binding
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

PAGE_SIZE = 32
HEAD_DIM = 128
# The bmm1 scale, spelled as run_msa_prefill_gqa spells it at q_scaling 1.
SM_SCALE = HEAD_DIM**-0.5


def _is_sm100f() -> bool:
    major, minor = torch.cuda.get_device_capability()
    return major == 10 and minor in (0, 3)


# --------------------------------------------------------------------------
# Block-table expansion
# --------------------------------------------------------------------------


def test_subpage_block_table_splits_k_and_v_rows():
    """Slot s lands at s * subpages_per_slot for K and one sub-page later for V."""
    slots = torch.tensor([[0, 3, 7], [2, 5, 11]], device="cuda", dtype=torch.int32)
    table = subpage_block_table(slots, subpages_per_slot=9)

    assert table.shape == (2, 2, 3)
    assert table.dtype == torch.int32
    assert table[:, 0].tolist() == [[0, 27, 63], [18, 45, 99]]
    assert table[:, 1].tolist() == [[1, 28, 64], [19, 46, 100]]


def test_subpage_block_table_reuses_one_buffer():
    """Every caller of a given shape gets the same arena block back.

    The table is therefore only valid until the next call, which is why it is
    rewritten in full each time rather than held across layers.
    """
    slots_a = torch.zeros((2, 4), device="cuda", dtype=torch.int32)
    slots_b = torch.full((2, 4), 5, device="cuda", dtype=torch.int32)
    first = subpage_block_table(slots_a, 4)
    second = subpage_block_table(slots_b, 4)

    assert first.data_ptr() == second.data_ptr()
    assert second[:, 0].tolist() == [[20] * 4] * 2


def test_write_subpage_block_table_fills_a_caller_owned_buffer():
    """prepare() stages the expansion into its own graph-stable buffer, so the
    in-place writer has to agree with the arena-backed helper."""
    slots = torch.tensor([[0, 3, 7], [2, 5, 11]], device="cuda", dtype=torch.int32)
    out = torch.empty((2, 2, 3), device="cuda", dtype=torch.int32)

    write_subpage_block_table(slots, 9, out)

    assert torch.equal(out, subpage_block_table(slots, 9))


class _PerLayerFactors:
    """Resident sub-page pools and host-only histories of a cache manager."""

    def __init__(self, factors: dict[int, int], offloaded: tuple[int, ...] = ()) -> None:
        self.layer_offsets = dict.fromkeys(factors, 0)
        self._factors = factors
        self._offloaded = frozenset(offloaded)

    def offloads_layer(self, layer_idx: int) -> bool:
        return layer_idx in self._offloaded

    def get_kv_subpage_pool(self, layer_idx: int, kv_layout: str = "HND") -> tuple[None, int]:
        assert not self.offloads_layer(layer_idx), "Host history is not a CUDA sub-page pool"
        return None, self._factors[layer_idx]


@pytest.mark.parametrize(
    "factors,offloaded,expected",
    [
        pytest.param({0: 2, 1: 2, 2: 2, 3: 2}, (), 2, id="agreeing"),
        # A pool that coalesces the sparse layers' index-K into their K/V blocks
        # gives those layers a different factor from the dense ones.
        pytest.param({0: 2, 1: 9, 2: 2, 3: 9}, (), 0, id="disagreeing"),
        pytest.param({0: 2, 1: 9, 2: 2, 3: 9}, (1, 3), 2, id="offloaded-sparse"),
        pytest.param({0: 2, 1: 9, 2: 4, 3: 9}, (1, 3), 0, id="resident-disagreement"),
        pytest.param({0: 9, 1: 9}, (0, 1), 0, id="all-offloaded"),
    ],
)
def test_uniform_subpages_per_slot(
    factors: dict[int, int], offloaded: tuple[int, ...], expected: int
) -> None:
    """prepare() expands the block table without naming a layer, so the factor
    must agree across resident pools without viewing host-only histories."""
    assert uniform_subpages_per_slot(_PerLayerFactors(factors, offloaded)) == expected


def test_uniform_subpages_per_slot_reports_zero_without_a_pool():
    """A manager with no sub-page pool leaves each dense layer to expand its
    own table, rather than being staged against a guessed factor."""

    class _NoPool:
        layer_offsets = {0: 0}

    assert uniform_subpages_per_slot(_NoPool()) == 0


# --------------------------------------------------------------------------
# Kernel parity against a PyTorch oracle
# --------------------------------------------------------------------------


class _StubManager:
    """What the call and the native op ask of the step's KV cache manager: the
    layer's sub-page pool, and the length bound the op's JIT warmup reads."""

    max_seq_len = 1024

    def __init__(self, pool: torch.Tensor, subpages_per_slot: int):
        self._pool = pool
        self._scale = subpages_per_slot

    def get_kv_subpage_pool(self, layer_idx: int, kv_layout: str = "HND"):
        assert kv_layout == "HND"
        return self._pool, self._scale


@contextlib.contextmanager
def _decode_metadata(stub: _StubManager, batch: int) -> Iterator[TrtllmAttentionMetadata]:
    """A prepared one-token decode step of batch requests whose KV cache manager is stub.

    The call reads the step's batch bound and runtime views off the metadata
    and the layer's pool off its manager, so a real cache prepares the step and
    the stub then takes its place.
    """
    manager = KVCacheManager(
        KvCacheConfig(max_tokens=1024, enable_block_reuse=False),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=1,
        num_kv_heads=1,
        head_dim=HEAD_DIM,
        tokens_per_block=PAGE_SIZE,
        max_seq_len=_StubManager.max_seq_len,
        max_batch_size=batch,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=torch_dtype_to_binding(torch.bfloat16),
    )
    try:
        request_ids = list(range(batch))
        manager.add_dummy_requests(request_ids, [PAGE_SIZE + 1] * batch)
        metadata = TrtllmAttentionMetadata(
            max_num_requests=batch,
            max_num_tokens=1024,
            kv_cache_manager=manager,
            num_contexts=0,
            seq_lens=torch.ones(batch, dtype=torch.int),
            request_ids=request_ids,
            prompt_lens=[PAGE_SIZE] * batch,
            kv_cache_params=KVCacheParams(
                use_cache=True, num_cached_tokens_per_seq=[PAGE_SIZE] * batch
            ),
        )
        metadata.prepare()
        metadata.kv_cache_manager = stub
        yield metadata
    finally:
        manager.shutdown()


def _reference_dense_decode(
    q: torch.Tensor,  # [total_q, num_heads, head_dim]
    pool: torch.Tensor,  # [num_subpages, num_kv_heads, page, head_dim]
    subpages_per_slot: int,
    block_table: torch.Tensor,  # [batch, max_blocks]
    seq_lens: torch.Tensor,  # [batch]
    decode_query_len: int,
    sm_scale: float,
) -> torch.Tensor:
    pool_f32 = pool.float()
    num_heads = q.shape[1]
    num_kv_heads = pool.shape[1]
    group = num_heads // num_kv_heads
    out = torch.zeros_like(q, dtype=torch.float32)
    positions = torch.arange(PAGE_SIZE, device=q.device)

    for req in range(block_table.shape[0]):
        kv_len_full = int(seq_lens[req])
        num_pages = (kv_len_full + PAGE_SIZE - 1) // PAGE_SIZE
        slots = [int(block_table[req, p]) for p in range(num_pages)]
        for intra in range(decode_query_len):
            token = req * decode_query_len + intra
            kv_len = kv_len_full - decode_query_len + intra + 1
            for kv_head in range(num_kv_heads):
                keys = torch.cat([pool_f32[s * subpages_per_slot, kv_head] for s in slots])
                values = torch.cat([pool_f32[s * subpages_per_slot + 1, kv_head] for s in slots])
                valid = torch.cat([p * PAGE_SIZE + positions < kv_len for p in range(num_pages)])
                q_rows = q[token, kv_head * group : (kv_head + 1) * group].float()
                logits = (q_rows @ keys.T) * sm_scale
                logits = logits.masked_fill(~valid[None, :], -float("inf"))
                probs = torch.softmax(logits, dim=-1)
                out[token, kv_head * group : (kv_head + 1) * group] = probs @ values
    return out


def _make_pool_inputs(
    seq_lens: List[int],
    num_heads: int,
    num_kv_heads: int,
    decode_query_len: int,
    subpages_per_slot: int,
    dtype: torch.dtype,
    seed: int = 0,
):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    batch = len(seq_lens)
    max_blocks = max((s + PAGE_SIZE - 1) // PAGE_SIZE for s in seq_lens)
    num_slots = batch * max_blocks + 3

    pool = torch.randn(
        (num_slots * subpages_per_slot, num_kv_heads, PAGE_SIZE, HEAD_DIM),
        device="cuda",
        generator=generator,
        dtype=torch.float32,
    ).to(dtype)
    # Slots are handed out non-contiguously, exactly as the block manager does.
    perm = torch.randperm(num_slots, generator=generator, device="cuda")[: batch * max_blocks]
    block_table = perm.reshape(batch, max_blocks).to(torch.int32)

    total_q = batch * decode_query_len
    q = torch.randn(
        (total_q, num_heads, HEAD_DIM), device="cuda", generator=generator, dtype=torch.float32
    ).to(torch.bfloat16)
    return q, pool, block_table, torch.tensor(seq_lens, device="cuda", dtype=torch.int32)


def _workspace() -> torch.Tensor:
    """An empty attention workspace; the native op grows it on first use."""
    return torch.empty((0,), dtype=torch.uint8, device="cuda")


def _run_dense(q, pool, subpages_per_slot, block_table, seq_lens, decode_query_len, **kwargs):
    out = torch.zeros_like(q, dtype=torch.bfloat16)
    stub = _StubManager(pool, subpages_per_slot)
    with _decode_metadata(stub, int(seq_lens.shape[0])) as metadata:
        minimax_m3_trtllm_gen_dense_decode(
            q,
            metadata,
            0,
            block_table,
            seq_lens,
            sm_scale=SM_SCALE,
            output=out,
            decode_query_len=decode_query_len,
            max_seq_len=int(seq_lens.max()),
            workspace=_workspace(),
            **kwargs,
        )
    return out


@pytest.mark.post_merge
@pytest.mark.skipif(not _is_sm100f(), reason="trtllm-gen decode kernels are SM100/SM103 only")
@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("num_heads,num_kv_heads", [(8, 1), (16, 2)], ids=["gqa8x1", "gqa16x2"])
@pytest.mark.parametrize("decode_query_len", [1, 2])
@pytest.mark.parametrize("subpages_per_slot", [2, 9])
def test_matches_reference(kv_dtype, num_heads, num_kv_heads, decode_query_len, subpages_per_slot):
    """Full-context decode against an fp32 oracle over the same shuffled pages.

    subpages_per_slot is 9 for a pool that coalesces index-K into the sparse
    layers' blocks and 2 for one that does not.
    """
    seq_lens = [PAGE_SIZE * 3, PAGE_SIZE + 5, PAGE_SIZE * 2 - 1]
    q, pool, block_table, seq_lens_t = _make_pool_inputs(
        seq_lens, num_heads, num_kv_heads, decode_query_len, subpages_per_slot, kv_dtype
    )
    out = _run_dense(q, pool, subpages_per_slot, block_table, seq_lens_t, decode_query_len)
    # The kernel runs Q in the KV dtype, so the oracle gets the same rounding.
    q_ref = q.to(kv_dtype).to(torch.float32) if kv_dtype == torch.float8_e4m3fn else q
    ref = _reference_dense_decode(
        q_ref, pool, subpages_per_slot, block_table, seq_lens_t, decode_query_len, SM_SCALE
    )
    tol = 6e-2 if kv_dtype == torch.float8_e4m3fn else 2e-2
    torch.testing.assert_close(out.float(), ref, rtol=tol, atol=tol)


@pytest.mark.post_merge
@pytest.mark.skipif(not _is_sm100f(), reason="trtllm-gen decode kernels are SM100/SM103 only")
def test_staged_subpage_table_is_used_only_when_the_factor_matches():
    """prepare() stages one expansion for every dense layer, so the kernel must
    take it when the factor agrees and expand its own when it does not; either
    way the answer is the same."""
    subpages_per_slot = 9
    seq_lens = [PAGE_SIZE * 3, PAGE_SIZE + 5]
    q, pool, block_table, seq_lens_t = _make_pool_inputs(
        seq_lens, 8, 1, 1, subpages_per_slot, torch.bfloat16, seed=11
    )
    staged = torch.empty(
        (block_table.shape[0], 2, block_table.shape[1]), device="cuda", dtype=torch.int32
    )
    write_subpage_block_table(block_table, subpages_per_slot, staged)

    args = (q, pool, subpages_per_slot, block_table, seq_lens_t, 1)
    expanded_here = _run_dense(*args)
    from_staged = _run_dense(*args, staged_subpage_table=staged, staged_subpages_per_slot=9)
    # A stale factor must be ignored rather than trusted: this table addresses
    # the wrong sub-pages entirely.
    wrong = torch.zeros_like(staged)
    ignored = _run_dense(*args, staged_subpage_table=wrong, staged_subpages_per_slot=2)

    torch.testing.assert_close(from_staged.float(), expanded_here.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(ignored.float(), expanded_here.float(), rtol=1e-3, atol=1e-3)


@pytest.mark.post_merge
@pytest.mark.skipif(not _is_sm100f(), reason="trtllm-gen decode kernels are SM100/SM103 only")
def test_cuda_graph_replay_tracks_inputs():
    """Replay must recompute from the live buffers, not reuse captured values."""
    seq_lens = [PAGE_SIZE * 2, PAGE_SIZE * 3]
    q, pool, block_table, seq_lens_t = _make_pool_inputs(
        seq_lens, 8, 1, 1, 9, torch.bfloat16, seed=7
    )
    out = torch.zeros_like(q, dtype=torch.bfloat16)
    workspace = _workspace()

    with _decode_metadata(_StubManager(pool, 9), 2) as metadata:

        def run():
            minimax_m3_trtllm_gen_dense_decode(
                q,
                metadata,
                0,
                block_table,
                seq_lens_t,
                sm_scale=SM_SCALE,
                output=out,
                decode_query_len=1,
                max_seq_len=PAGE_SIZE * 3,
                workspace=workspace,
            )

        # The pool pointer table must stay on the host when CUDA is the default.
        with torch.device("cuda"):
            run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph):
                run()
        torch.cuda.current_stream().wait_stream(stream)

        q.copy_(torch.randn_like(q, dtype=torch.float32).to(torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        replayed = out.clone()

        out.zero_()
        run()
        torch.cuda.synchronize()
    torch.testing.assert_close(replayed.float(), out.float(), rtol=2e-2, atol=2e-2)


def test_standalone_graph_workspace_never_moves(monkeypatch):
    """The modeling_v2 dense decode prepares its graph workspace outside capture (never in a graph's private pool),
    refuses capture without prior eager warmup, and retires replaced graph workspaces so captured pointers stay
    alive."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.attention import (
        m3_trtllm_gen_dense_decode as standalone,
    )

    monkeypatch.setattr(standalone, "_EAGER_WORKSPACES", {})
    monkeypatch.setattr(standalone, "_GRAPH_WORKSPACES", {})
    monkeypatch.setattr(standalone, "_CAPTURED_GRAPH_WORKSPACES", set())
    monkeypatch.setattr(standalone, "_RETIRED_GRAPH_WORKSPACES", [])
    device_index = torch.cuda.current_device()

    def workspace(capturing: bool) -> torch.Tensor:
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
        return standalone._standalone_workspace(device_index)

    with pytest.raises(RuntimeError, match="before CUDA graph capture"):
        workspace(True)

    eager = workspace(False)
    eager.resize_(512)
    standalone._sync_graph_workspace(device_index, eager)
    # Growth before any capture replaces the uncaptured buffer without retiring it.
    eager.resize_(1024)
    standalone._sync_graph_workspace(device_index, eager)
    assert standalone._RETIRED_GRAPH_WORKSPACES == []
    graph = workspace(True)
    assert graph is not eager and graph.numel() == 1024
    assert workspace(True) is graph
    graph_ptr = graph.data_ptr()

    assert workspace(False) is eager
    eager.resize_(4096)
    standalone._sync_graph_workspace(device_index, eager)
    larger = workspace(True)
    assert larger is not graph and larger.numel() == 4096
    assert graph.data_ptr() == graph_ptr
    retired = standalone._RETIRED_GRAPH_WORKSPACES
    assert len(retired) == 1 and retired[0] is graph


@pytest.mark.skipif(not _is_sm100f(), reason="trtllm-gen decode kernels are SM100/SM103 only")
def test_cuda_graph_replay_survives_counter_and_workspace_growth():
    """Growing the multi-CTA KV counter and standalone workspace on a larger eager call after capture must keep
    the captured small-batch graph's buffers alive and valid on replay, including across two independent graphs."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.attention.m3_trtllm_gen_dense_decode import (
        minimax_m3_trtllm_gen_dense_decode as standalone_dense_decode,
    )

    small_lens = [PAGE_SIZE * 2, PAGE_SIZE * 3]
    q_s, pool_s, bt_s, sl_s = _make_pool_inputs(small_lens, 8, 1, 1, 9, torch.bfloat16, seed=13)
    out_s = torch.zeros_like(q_s, dtype=torch.bfloat16)
    stub_s = _StubManager(pool_s, 9)

    large_lens = [PAGE_SIZE * 2] * 32
    q_l, pool_l, bt_l, sl_l = _make_pool_inputs(large_lens, 8, 1, 1, 9, torch.bfloat16, seed=17)
    out_l = torch.zeros_like(q_l, dtype=torch.bfloat16)
    stub_l = _StubManager(pool_l, 9)

    def run_small():
        standalone_dense_decode(
            q_s,
            stub_s,
            0,
            bt_s,
            sl_s,
            sm_scale=SM_SCALE,
            output=out_s,
            decode_query_len=1,
            max_seq_len=PAGE_SIZE * 3,
            max_num_requests=2,
        )

    with torch.device("cuda"):
        run_small()
    torch.cuda.synchronize()
    graphs = []
    for _ in range(2):
        g = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            with torch.cuda.graph(g):
                run_small()
        torch.cuda.current_stream().wait_stream(stream)
        graphs.append(g)

    # Destroy the first graph, then grow counters/workspaces via a much larger eager batch.
    del graphs[0]
    standalone_dense_decode(
        q_l,
        stub_l,
        0,
        bt_l,
        sl_l,
        sm_scale=SM_SCALE,
        output=out_l,
        decode_query_len=1,
        max_seq_len=PAGE_SIZE * 2,
        max_num_requests=64,
    )
    torch.cuda.synchronize()

    q_s.copy_(torch.randn_like(q_s, dtype=torch.float32).to(torch.bfloat16))
    graphs[0].replay()
    torch.cuda.synchronize()
    replayed = out_s.clone()

    out_s.zero_()
    run_small()
    torch.cuda.synchronize()
    torch.testing.assert_close(replayed.float(), out_s.float(), rtol=2e-2, atol=2e-2)


def test_fp8_scales_are_created_only_eagerly(monkeypatch):
    """The FP8 scale tensors are shared by every later call and graph of their key, so a key first seen under CUDA
    graph capture is refused (the fill would run only on that graph's replay), and a key created eagerly is reused
    under capture."""
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels import (
        trtllm_gen_dense_decode as dense,
    )

    device_index = torch.cuda.current_device()
    sm_scale = 0.0625
    dense._FP8_SCALES.pop((sm_scale, device_index), None)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="before CUDA graph capture"):
        dense._fp8_scales(sm_scale, device_index)
    monkeypatch.undo()

    bmm1, bmm2 = dense._fp8_scales(sm_scale, device_index)
    torch.testing.assert_close(
        bmm1.cpu(), torch.tensor([sm_scale, sm_scale * math.log2(math.e)], dtype=torch.float32)
    )
    torch.testing.assert_close(bmm2.cpu(), torch.ones(1, dtype=torch.float32))

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert dense._fp8_scales(sm_scale, device_index)[0] is bmm1


# --------------------------------------------------------------------------
# Gating
# --------------------------------------------------------------------------


def test_declines_unsupported_geometry():
    """Each unsupported geometry has to be caught before the kernel is reached.

    The verdict is a string because it is logged, so the assertions look for the
    distinguishing part of it rather than the whole message.
    """
    pool = torch.zeros((1, 1, PAGE_SIZE, 64), device="cuda", dtype=torch.bfloat16)
    assert "head_dim 64" in dense_decode_unsupported_reason(_StubManager(pool, 2), 64)

    class _NoPool:
        pass

    assert "flat sub-page pool" in dense_decode_unsupported_reason(_NoPool(), HEAD_DIM)


def test_accepts_the_m3_geometry():
    pool = torch.zeros((1, 1, PAGE_SIZE, HEAD_DIM), device="cuda", dtype=torch.bfloat16)
    assert dense_decode_unsupported_reason(_StubManager(pool, 2), HEAD_DIM) is None
