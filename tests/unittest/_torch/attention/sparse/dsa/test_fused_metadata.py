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
"""
Differential tests for the fused DSA decode-metadata Triton kernel.

The kernel in kernels.py collapses the eager metadata chain in
DSAtrtllmAttentionMetadata.on_update_kv_lens() into one launch. Its whole
contract is that the integer metadata it produces is BIT-IDENTICAL to that eager
chain -- a wrong index silently corrupts sparse attention. These tests assert
bit-exactness against the real eager helpers (build_req_idx_per_token +
_compute_slot_mappings + the two int64 generation cumsums) across the decode
regime the kernel must cover: batch sizes 1 / non-power-of-two / 256, next_n
1..8, FP8 and FP4 byte layouts, both ends of the block clamp, block ids whose
byte offsets exceed 2**31, and the stale negative-position case the eager cuda
path defends against.
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

# The kernel is Triton + CUDA only.
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fused DSA metadata kernel requires CUDA"
)

from tensorrt_llm._torch.attention.backends.sparse.dsa import (  # noqa: E402
    _compute_slot_mappings,
    build_req_idx_per_token,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa import metadata as dsa_metadata  # noqa: E402
from tensorrt_llm._torch.attention.backends.sparse.dsa.kernels import (  # noqa: E402
    fused_dsa_decode_metadata,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (  # noqa: E402
    _DG_SCHEDULE_BLOCK_KV,
    DSAtrtllmAttentionMetadata,
    _fused_dsa_meta_enabled,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata  # noqa: E402
from tensorrt_llm._utils import get_sm_version  # noqa: E402
from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata  # noqa: E402

DEVICE = "cuda"
INDEX_HEAD_DIM = 128
QUANT_BLOCK_SIZE = 128
TOKENS_PER_BLOCK = 64


def _eager_reference(
    seq_lens: torch.Tensor,
    kv_lens: torch.Tensor,
    block_offsets: torch.Tensor,
    num_tokens: int,
    index_head_dim: int,
    tokens_per_block: int,
    quant_block_size: int,
    data_bytes_per_token: int,
):
    """Reproduce the exact eager chain from on_update_kv_lens (cuda path)."""
    num_seqs = seq_lens.shape[0]
    start_positions = kv_lens - seq_lens

    req_idx = build_req_idx_per_token(seq_lens, num_tokens).to(torch.int32)
    req_indices = req_idx.to(torch.int64)
    seq_starts = torch.cumsum(seq_lens, dim=0, dtype=torch.int64) - seq_lens.to(torch.int64)
    token_offsets = (
        torch.arange(num_tokens, device=seq_lens.device, dtype=torch.int64)
        - seq_starts[req_indices]
    )
    global_positions = start_positions[req_indices] + token_offsets

    fp8, scale = _compute_slot_mappings(
        global_positions,
        block_offsets,
        req_indices,
        index_head_dim,
        tokens_per_block,
        quant_block_size,
        data_bytes_per_token=data_bytes_per_token,
    )

    gen_kv_indptr = torch.zeros(num_seqs + 1, dtype=torch.int64, device=seq_lens.device)
    gen_kv_indptr[1:] = torch.cumsum(kv_lens, dim=0, dtype=torch.int64)
    gen_cached = torch.zeros(num_seqs + 1, dtype=torch.int64, device=seq_lens.device)
    gen_cached[1:] = torch.cumsum(kv_lens - seq_lens, dim=0, dtype=torch.int64)
    return req_idx, fp8, scale, gen_kv_indptr, gen_cached


def _run_fused(
    seq_lens: torch.Tensor,
    kv_lens: torch.Tensor,
    block_offsets: torch.Tensor,
    num_tokens: int,
    max_query_len: int,
    index_head_dim: int,
    tokens_per_block: int,
    quant_block_size: int,
    data_bytes_per_token: int,
):
    """Allocate output buffers and invoke the fused kernel."""
    num_seqs = seq_lens.shape[0]
    req_idx = torch.full((num_tokens,), -1, dtype=torch.int32, device=DEVICE)
    slot_fp8 = torch.full((num_tokens,), -1, dtype=torch.int64, device=DEVICE)
    slot_scale = torch.full((num_tokens,), -1, dtype=torch.int64, device=DEVICE)
    gen_kv_indptr = torch.full((num_seqs + 1,), -1, dtype=torch.int64, device=DEVICE)
    gen_cached = torch.full((num_seqs + 1,), -1, dtype=torch.int64, device=DEVICE)

    fused_dsa_decode_metadata(
        seq_lens,
        kv_lens,
        block_offsets,
        req_idx,
        slot_fp8,
        slot_scale,
        gen_kv_indptr,
        gen_cached,
        num_tokens=num_tokens,
        max_query_len=max_query_len,
        tokens_per_block=tokens_per_block,
        index_head_dim=index_head_dim,
        quant_block_size=quant_block_size,
        data_bytes_per_token=data_bytes_per_token,
    )
    return req_idx, slot_fp8, slot_scale, gen_kv_indptr, gen_cached


def _assert_bit_identical(fused, eager):
    names = [
        "req_idx_per_token",
        "slot_mapping_fp8",
        "slot_mapping_scale",
        "gen_kv_indptr",
        "gen_cached_token_indptr",
    ]
    for name, f, e in zip(names, fused, eager):
        assert torch.equal(f, e), (
            f"{name} mismatch: {(f != e).sum().item()} / {e.numel()} elements differ"
        )


def _build_inputs(
    num_seqs: int,
    next_n: int,
    max_blocks: int,
    *,
    block_id_hi: int = 4096,
    start_block_lo: int = 0,
    start_block_hi=None,
    seed: int = 0,
):
    """Build (seq_lens, kv_lens, block_offsets) for a pure-decode step.

    Every generation request carries exactly next_n query tokens (the decode
    contract), so sum(seq_lens) == num_tokens and each seq_len == next_n.
    start position (cached length) is a random multiple-free offset in blocks.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    seq_lens = torch.full((num_seqs,), next_n, dtype=torch.int32)
    if start_block_hi is None:
        start_block_hi = max(1, max_blocks - (next_n // TOKENS_PER_BLOCK) - 2)
    # cached KV length per request; keep gpos < max_blocks * tpb for the no-clamp
    # cases by bounding the starting block.
    start_blocks = torch.randint(
        start_block_lo, max(start_block_lo + 1, start_block_hi), (num_seqs,), generator=gen
    )
    start_positions = start_blocks.to(torch.int32) * TOKENS_PER_BLOCK
    kv_lens = start_positions + seq_lens
    block_offsets = torch.randint(
        0, block_id_hi, (num_seqs, max_blocks), dtype=torch.int32, generator=gen
    )
    return seq_lens.to(DEVICE), kv_lens.to(DEVICE), block_offsets.to(DEVICE)


@pytest.mark.parametrize("num_seqs", [1, 3, 7, 256], ids=lambda v: f"bs{v}")
@pytest.mark.parametrize("next_n", [1, 2, 5, 8], ids=lambda v: f"nextn{v}")
@pytest.mark.parametrize("use_fp4", [False, True], ids=["fp8", "fp4"])
def test_fused_matches_eager(num_seqs, next_n, use_fp4):
    """Core differential check across the decode batch/next_n/quant matrix."""
    max_blocks = 32
    data_bytes_per_token = INDEX_HEAD_DIM // 2 if use_fp4 else INDEX_HEAD_DIM
    seq_lens, kv_lens, block_offsets = _build_inputs(
        num_seqs, next_n, max_blocks, seed=num_seqs * 100 + next_n
    )
    num_tokens = int(seq_lens.sum())

    fused = _run_fused(
        seq_lens,
        kv_lens,
        block_offsets,
        num_tokens,
        next_n,
        INDEX_HEAD_DIM,
        TOKENS_PER_BLOCK,
        QUANT_BLOCK_SIZE,
        data_bytes_per_token,
    )
    eager = _eager_reference(
        seq_lens,
        kv_lens,
        block_offsets,
        num_tokens,
        INDEX_HEAD_DIM,
        TOKENS_PER_BLOCK,
        QUANT_BLOCK_SIZE,
        data_bytes_per_token,
    )
    _assert_bit_identical(fused, eager)


def test_fused_clamp_active_matches_eager():
    """Stale positions past the block table exercise the upper clamp; both the
    fused kernel and the eager cuda path clamp block index to max_blocks - 1."""
    num_seqs, next_n, max_blocks = 4, 5, 8
    seq_lens = torch.full((num_seqs,), next_n, dtype=torch.int32, device=DEVICE)
    # start beyond the table so gpos // tpb >= max_blocks for every token.
    start_positions = torch.full((num_seqs,), max_blocks * TOKENS_PER_BLOCK + 3, dtype=torch.int32)
    kv_lens = (start_positions.to(DEVICE) + seq_lens).to(torch.int32)
    gen = torch.Generator(device="cpu").manual_seed(7)
    block_offsets = torch.randint(
        0, 4096, (num_seqs, max_blocks), dtype=torch.int32, generator=gen
    ).to(DEVICE)
    num_tokens = int(seq_lens.sum())

    for use_fp4 in (False, True):
        dbt = INDEX_HEAD_DIM // 2 if use_fp4 else INDEX_HEAD_DIM
        fused = _run_fused(
            seq_lens,
            kv_lens,
            block_offsets,
            num_tokens,
            next_n,
            INDEX_HEAD_DIM,
            TOKENS_PER_BLOCK,
            QUANT_BLOCK_SIZE,
            dbt,
        )
        eager = _eager_reference(
            seq_lens,
            kv_lens,
            block_offsets,
            num_tokens,
            INDEX_HEAD_DIM,
            TOKENS_PER_BLOCK,
            QUANT_BLOCK_SIZE,
            dbt,
        )
        _assert_bit_identical(fused, eager)


def test_fused_large_block_offset_int64():
    """Block ids large enough that byte offsets exceed 2**31 must not wrap: the
    load-bearing fp8/scale offsets are int64."""
    num_seqs, next_n, max_blocks = 2, 4, 16
    seq_lens = torch.full((num_seqs,), next_n, dtype=torch.int32, device=DEVICE)
    start_positions = torch.tensor([0, TOKENS_PER_BLOCK], dtype=torch.int32)
    kv_lens = (start_positions.to(DEVICE) + seq_lens).to(torch.int32)
    # block_stride = tpb * (data + scale) = 64 * (128 + 4) = 8448; ~300000 ids
    # push fp8 offsets well past 2**31.
    block_offsets = torch.full((num_seqs, max_blocks), 300000, dtype=torch.int32, device=DEVICE)
    num_tokens = int(seq_lens.sum())

    fused = _run_fused(
        seq_lens,
        kv_lens,
        block_offsets,
        num_tokens,
        next_n,
        INDEX_HEAD_DIM,
        TOKENS_PER_BLOCK,
        QUANT_BLOCK_SIZE,
        INDEX_HEAD_DIM,
    )
    eager = _eager_reference(
        seq_lens,
        kv_lens,
        block_offsets,
        num_tokens,
        INDEX_HEAD_DIM,
        TOKENS_PER_BLOCK,
        QUANT_BLOCK_SIZE,
        INDEX_HEAD_DIM,
    )
    assert fused[1].max().item() > 2**31  # slot_mapping_fp8 actually crossed the boundary
    _assert_bit_identical(fused, eager)


def test_fused_negative_gpos_matches_eager():
    """Stale kv_lens < seq_lens makes global positions negative. Triton lowers
    signed //,% to truncate-toward-zero, so the kernel normalizes the remainder
    to match torch's floor semantics (the eager cuda path clamps the quotient)."""
    num_seqs, next_n, max_blocks = 3, 4, 16
    seq_lens = torch.full((num_seqs,), next_n, dtype=torch.int32, device=DEVICE)
    # kv_lens < seq_lens -> start_positions < 0 -> some negative gpos.
    kv_lens = torch.tensor([1, 2, 0], dtype=torch.int32, device=DEVICE)
    gen = torch.Generator(device="cpu").manual_seed(11)
    block_offsets = torch.randint(
        0, 4096, (num_seqs, max_blocks), dtype=torch.int32, generator=gen
    ).to(DEVICE)
    num_tokens = int(seq_lens.sum())

    fused = _run_fused(
        seq_lens,
        kv_lens,
        block_offsets,
        num_tokens,
        next_n,
        INDEX_HEAD_DIM,
        TOKENS_PER_BLOCK,
        QUANT_BLOCK_SIZE,
        INDEX_HEAD_DIM,
    )
    eager = _eager_reference(
        seq_lens,
        kv_lens,
        block_offsets,
        num_tokens,
        INDEX_HEAD_DIM,
        TOKENS_PER_BLOCK,
        QUANT_BLOCK_SIZE,
        INDEX_HEAD_DIM,
    )
    _assert_bit_identical(fused, eager)


@pytest.mark.parametrize("num_seqs", [1, 2, 33], ids=lambda v: f"bs{v}")
@pytest.mark.parametrize("next_n", [1, 6], ids=lambda v: f"nextn{v}")
@pytest.mark.parametrize("use_fp4", [False, True], ids=["fp8", "fp4"])
@pytest.mark.parametrize("row_lens", [False, True], ids=["slots", "slots_and_rows"])
def test_fused_helix_options_match_eager(num_seqs, next_n, use_fp4, row_lens):
    """A Helix verify group: the launch addresses each token's rank-local slot and writes -1 where
    another CP rank owns the token, as ``_apply_helix_gen_ownership`` does, and with the row-length
    option each token's scoring-row length ``max(bound, 1)``. Eagerly, and from a CUDA graph
    replayed on new slots and bounds; nothing is written past the live tokens."""
    max_blocks = 32
    data_bytes_per_token = INDEX_HEAD_DIM // 2 if use_fp4 else INDEX_HEAD_DIM
    seq_lens, kv_lens, block_offsets = _build_inputs(
        num_seqs, next_n, max_blocks, seed=num_seqs * 100 + next_n
    )
    num_tokens = int(seq_lens.sum())
    gen = torch.Generator(device="cpu").manual_seed(7 * num_seqs + next_n)
    pad = -77
    local_slots = torch.empty(num_tokens, dtype=torch.int32, device=DEVICE)
    kv_bounds = torch.empty(num_tokens, dtype=torch.int32, device=DEVICE)
    req_idx = torch.full((num_tokens + 7,), pad, dtype=torch.int32, device=DEVICE)
    slot_fp8 = torch.full((num_tokens + 7,), pad, dtype=torch.int64, device=DEVICE)
    slot_scale = torch.full((num_tokens + 7,), pad, dtype=torch.int64, device=DEVICE)
    rows = torch.full((num_tokens + 7,), pad, dtype=torch.int32, device=DEVICE)
    gen_kv_indptr = torch.full((num_seqs + 1,), pad, dtype=torch.int64, device=DEVICE)
    gen_cached = torch.full((num_seqs + 1,), pad, dtype=torch.int64, device=DEVICE)

    def fill():
        kv_per_token = kv_lens.repeat_interleave(next_n).cpu()
        slot = (torch.rand(num_tokens, generator=gen) * kv_per_token).to(torch.int32)
        owned = torch.rand(num_tokens, generator=gen) < 0.6
        local_slots.copy_(torch.where(owned, slot, torch.full_like(slot, -1)))
        bound = (torch.rand(num_tokens, generator=gen) * (kv_per_token + 1)).to(torch.int32)
        bound[torch.rand(num_tokens, generator=gen) < 0.2] = 0
        kv_bounds.copy_(bound)

    def launch():
        fused_dsa_decode_metadata(
            seq_lens,
            kv_lens,
            block_offsets,
            req_idx[:num_tokens],
            slot_fp8[:num_tokens],
            slot_scale[:num_tokens],
            gen_kv_indptr,
            gen_cached,
            num_tokens=num_tokens,
            max_query_len=next_n,
            tokens_per_block=TOKENS_PER_BLOCK,
            index_head_dim=INDEX_HEAD_DIM,
            quant_block_size=QUANT_BLOCK_SIZE,
            data_bytes_per_token=data_bytes_per_token,
            helix_local_slots=local_slots,
            helix_kv_bounds=kv_bounds if row_lens else None,
            helix_row_lens=rows[:num_tokens] if row_lens else None,
        )

    def check():
        eager_req, _, _, eager_kv_indptr, eager_cached = _eager_reference(
            seq_lens,
            kv_lens,
            block_offsets,
            num_tokens,
            INDEX_HEAD_DIM,
            TOKENS_PER_BLOCK,
            QUANT_BLOCK_SIZE,
            data_bytes_per_token,
        )
        # The eager chain of _apply_helix_gen_ownership for a verify group.
        local = local_slots.to(torch.int64)
        owned = local >= 0
        fp8, scale = _compute_slot_mappings(
            local.clamp(min=0),
            block_offsets,
            eager_req.to(torch.int64),
            INDEX_HEAD_DIM,
            TOKENS_PER_BLOCK,
            QUANT_BLOCK_SIZE,
            data_bytes_per_token=data_bytes_per_token,
        )
        eager = (
            eager_req,
            torch.where(owned, fp8, -1),
            torch.where(owned, scale, -1),
            eager_kv_indptr,
            eager_cached,
        )
        fused = (
            req_idx[:num_tokens],
            slot_fp8[:num_tokens],
            slot_scale[:num_tokens],
            gen_kv_indptr,
            gen_cached,
        )
        _assert_bit_identical(fused, eager)
        if row_lens:
            assert torch.equal(rows[:num_tokens], kv_bounds.clamp(min=1))
        # Nothing past the live tokens, and no row lengths unless they were asked for.
        for tail in (req_idx[num_tokens:], slot_fp8[num_tokens:], slot_scale[num_tokens:]):
            assert bool((tail == pad).all())
        assert bool((rows[num_tokens if row_lens else 0 :] == pad).all())

    fill()
    launch()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for _ in range(3):
        fill()
        graph.replay()
        check()


def test_fused_helix_options_reject_bad_buffers():
    """The Helix buffers are int32 views of at least ``num_tokens`` entries; the bounds and the row
    lengths come together."""
    seq_lens, kv_lens, block_offsets = _build_inputs(2, 6, 32)
    num_tokens = int(seq_lens.sum())
    good = torch.zeros(num_tokens, dtype=torch.int32, device=DEVICE)

    def launch(**helix):
        _run_fused_with(seq_lens, kv_lens, block_offsets, num_tokens, **helix)

    with pytest.raises(ValueError, match="given together"):
        launch(helix_kv_bounds=good)
    with pytest.raises(ValueError, match="given together"):
        launch(helix_row_lens=good)
    with pytest.raises(ValueError, match="helix_local_slots"):
        launch(helix_local_slots=good.to(torch.int64))
    with pytest.raises(ValueError, match="helix_row_lens"):
        launch(helix_kv_bounds=good, helix_row_lens=good[:-1])


def _run_fused_with(seq_lens, kv_lens, block_offsets, num_tokens, **helix):
    num_seqs = seq_lens.shape[0]
    fused_dsa_decode_metadata(
        seq_lens,
        kv_lens,
        block_offsets,
        torch.empty(num_tokens, dtype=torch.int32, device=DEVICE),
        torch.empty(num_tokens, dtype=torch.int64, device=DEVICE),
        torch.empty(num_tokens, dtype=torch.int64, device=DEVICE),
        torch.empty(num_seqs + 1, dtype=torch.int64, device=DEVICE),
        torch.empty(num_seqs + 1, dtype=torch.int64, device=DEVICE),
        num_tokens=num_tokens,
        max_query_len=6,
        tokens_per_block=TOKENS_PER_BLOCK,
        index_head_dim=INDEX_HEAD_DIM,
        quant_block_size=QUANT_BLOCK_SIZE,
        data_bytes_per_token=INDEX_HEAD_DIM,
        **helix,
    )


_REFRESH_OUTPUTS = (
    "req_idx_per_token",
    "slot_mapping_fp8",
    "slot_mapping_scale",
    "gen_kv_indptr",
    "gen_cached_token_indptr",
    "kv_lens_expanded_cuda",
    "scheduler_metadata_buffer",
    "scheduler_metadata_buffer_full_next_n",
    "scheduler_metadata_buffer_expanded",
)


def _helix_verify_metadata(num_seqs, next_n, use_fp4, expanded, seed):
    """A stand-in ``DSAtrtllmAttentionMetadata`` of a pure-decode Helix verify group that holds what
    ``on_update_kv_lens`` reads and writes."""
    seq_lens, kv_lens, block_offsets = _build_inputs(num_seqs, next_n, 32, seed=seed)
    num_tokens = num_seqs * next_n
    gen = torch.Generator(device="cpu").manual_seed(seed)
    kv_per_token = kv_lens.repeat_interleave(next_n).cpu()
    slot = (torch.rand(num_tokens, generator=gen) * kv_per_token).to(torch.int32)
    owned = torch.rand(num_tokens, generator=gen) < 0.6
    bound = (torch.rand(num_tokens, generator=gen) * (kv_per_token + 1)).to(torch.int32)
    bound[torch.rand(num_tokens, generator=gen) < 0.2] = 0

    md = DSAtrtllmAttentionMetadata.__new__(DSAtrtllmAttentionMetadata)
    md.kv_cache_manager = SimpleNamespace(
        index_head_dim=INDEX_HEAD_DIM, indexer_k_dtype="fp4" if use_fp4 else "fp8"
    )
    md._seq_lens = seq_lens.cpu()
    md._seq_lens_cuda = seq_lens
    md.kv_lens_cuda = kv_lens
    md._num_tokens, md._num_ctx_tokens = num_tokens, 0
    md._num_generations, md._num_contexts = num_seqs, 0
    md.enable_helix = md._helix_spec_tokens_valid = True
    md.use_fp8_ds_mla = md.use_nvfp4_ds_mla = False
    md.enable_ragged_verification = False
    md.ragged_verify_lens = None
    md.expand_for_dsl = False
    md.key_shard_world = 1
    md.use_expanded_buffers_for_mtp = expanded
    # One scoring row per token of a request: next_n = 1 + max_draft_tokens.
    md.max_draft_tokens, md.runtime_tokens_per_gen_step = next_n - 1, 0
    md._indexer_compress_ratio = 1
    md._tokens_per_block = TOKENS_PER_BLOCK
    md.indexer_quant_block_size = QUANT_BLOCK_SIZE
    md.indexer_k_cache_block_offsets = block_offsets
    md.num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    md.helix_local_slots = torch.where(owned, slot, torch.full_like(slot, -1)).to(DEVICE)
    md.helix_kv_bounds = bound.to(DEVICE)
    md.kv_lens_cuda_2d = torch.zeros((num_seqs, next_n), dtype=torch.int32, device=DEVICE)
    md.req_idx_per_token = torch.zeros(num_tokens + 5, dtype=torch.int32, device=DEVICE)
    md.slot_mapping_fp8 = torch.zeros(num_tokens + 5, dtype=torch.int64, device=DEVICE)
    md.slot_mapping_scale = torch.zeros(num_tokens + 5, dtype=torch.int64, device=DEVICE)
    md.gen_kv_indptr = torch.zeros(num_seqs + 1, dtype=torch.int64, device=DEVICE)
    md.gen_cached_token_indptr = torch.zeros(num_seqs + 1, dtype=torch.int64, device=DEVICE)
    md.kv_lens_expanded_cuda = torch.zeros(num_tokens + 5, dtype=torch.int32, device=DEVICE)
    schedule = get_paged_mqa_logits_metadata(kv_lens.view(-1, 1), _DG_SCHEDULE_BLOCK_KV, md.num_sms)
    for name in _REFRESH_OUTPUTS[-3:]:
        setattr(md, name, torch.zeros_like(schedule))
    md._invalidate_pool_view_cache = Mock()
    md._compute_kv_lens_row_reorder = Mock()
    md.prepare_dense_topk_indices = Mock()
    return md


def _refresh(md, fused):
    """Run ``on_update_kv_lens`` on buffers that hold a marker, and return what it left in them."""
    for name in _REFRESH_OUTPUTS:
        getattr(md, name).fill_(-7)
    md.gen_kv_indptr[0] = md.gen_cached_token_indptr[0] = 0
    md._fused_dsa_meta_armed = False
    with (
        patch.object(TrtllmAttentionMetadata, "on_update_kv_lens"),
        patch.object(dsa_metadata, "_fused_dsa_meta_enabled", return_value=fused),
    ):
        md.on_update_kv_lens()
    torch.cuda.synchronize()
    assert md._fused_dsa_meta_armed == fused, "the refresh took the other path"
    return {name: getattr(md, name).clone() for name in _REFRESH_OUTPUTS}


@pytest.mark.skipif(get_sm_version() < 90, reason="the paged-MQA schedule needs DeepGEMM (SM90+)")
@pytest.mark.parametrize("num_seqs, next_n", [(1, 6), (5, 6), (3, 1)], ids=["bs1", "bs5", "nextn1"])
@pytest.mark.parametrize("use_fp4", [False, True], ids=["fp8", "fp4"])
@pytest.mark.parametrize("expanded", [False, True], ids=["rows_by_request", "rows_by_token"])
def test_helix_verify_group_refresh_fused_matches_eager(num_seqs, next_n, use_fp4, expanded):
    """``on_update_kv_lens`` of a Helix verify group leaves the same values in every buffer whether
    it takes the fused launch (the default) or the eager chain with ``_apply_helix_gen_ownership``
    (``TRTLLM_DISABLE_FUSED_DSA_METADATA=1``): the request index, the slot mappings with -1 for
    tokens of other ranks, the indptrs, the schedules and, with one scoring row per token, the row
    lengths."""
    md = _helix_verify_metadata(num_seqs, next_n, use_fp4, expanded, seed=11 * num_seqs + next_n)
    eager = _refresh(md, fused=False)
    fused = _refresh(md, fused=True)
    for name in _REFRESH_OUTPUTS:
        assert torch.equal(fused[name], eager[name]), name
    # The refresh wrote what the test reads: the mappings of the live tokens are not the marker.
    num_tokens = num_seqs * next_n
    assert bool((eager["req_idx_per_token"][:num_tokens] >= 0).all())
    assert bool((eager["slot_mapping_fp8"][:num_tokens] != -7).all())
    assert bool((eager["kv_lens_expanded_cuda"][:num_tokens] >= 1).all()) == expanded


@pytest.mark.parametrize(
    "value,expected",
    [("0", True), ("1", False), ("2", False), ("-1", False), ("garbage", False), ("", False)],
)
def test_meta_gate_values(monkeypatch, value, expected):
    """Only "0" enables fusion; any other explicit value disables it."""
    monkeypatch.setenv("TRTLLM_DISABLE_FUSED_DSA_METADATA", value)
    _fused_dsa_meta_enabled.cache_clear()
    try:
        assert _fused_dsa_meta_enabled() is expected
    finally:
        _fused_dsa_meta_enabled.cache_clear()


def test_meta_gate_unset(monkeypatch):
    """With the disable env var unset, fusion is enabled by default."""
    monkeypatch.delenv("TRTLLM_DISABLE_FUSED_DSA_METADATA", raising=False)
    _fused_dsa_meta_enabled.cache_clear()
    try:
        assert _fused_dsa_meta_enabled() is True
    finally:
        _fused_dsa_meta_enabled.cache_clear()


@pytest.mark.parametrize("initial,updated,expected", [("0", "1", True), ("1", "0", False)])
def test_meta_gate_cached(monkeypatch, initial, updated, expected):
    """The gate is read once and pinned; a mid-run env flip must not change it."""
    monkeypatch.setenv("TRTLLM_DISABLE_FUSED_DSA_METADATA", initial)
    _fused_dsa_meta_enabled.cache_clear()
    try:
        assert _fused_dsa_meta_enabled() is expected
        monkeypatch.setenv("TRTLLM_DISABLE_FUSED_DSA_METADATA", updated)
        assert _fused_dsa_meta_enabled() is expected  # cached, not re-read
    finally:
        _fused_dsa_meta_enabled.cache_clear()
