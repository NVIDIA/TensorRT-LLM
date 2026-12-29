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
"""The spec-decode step kernels reproduce the eager chains they replace."""

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from _torch.helpers import triton_num_compiled
from torch import nn

from tensorrt_llm._torch.models.modeling_dspark import _build_mla_block_fixup
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm._torch.speculative.spec_tail_kernels import (
    _paged_latent_prepare_kernel,
    _store_context_kv_paged_kernel,
    can_store_context_kv_paged,
    decode_draft_block_table,
    dflash_paged_latent_prepare,
    store_context_kv_paged,
    strict_accept,
)
from tensorrt_llm.llmapi.llm_args import DFlashDecodingConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels")


def _eager_strict_accept(target, draft, num_ctx, batch):
    k = draft.shape[-1]
    num_gens = batch - num_ctx
    accepted = torch.zeros((batch, k + 1), dtype=torch.int32, device="cuda")
    num_accepted = torch.ones(batch, dtype=torch.int32, device="cuda")
    accepted[:num_ctx, 0] = target[:num_ctx]
    gen_target = target[num_ctx:].reshape(num_gens, k + 1)
    num_accepted[num_ctx:] += torch.cumprod((draft == gen_target[:, :k]).int(), dim=-1).sum(1)
    accepted[num_ctx:] = gen_target
    return accepted, num_accepted


@pytest.mark.parametrize("num_ctx,num_gens", [(0, 1), (3, 0), (2, 5), (1, 130), (200, 7)])
@pytest.mark.parametrize("draft_len", [1, 3, 7])
def test_strict_accept_matches_eager(num_ctx, num_gens, draft_len):
    gen = torch.Generator(device="cuda").manual_seed(num_gens * 10 + draft_len)
    batch = num_ctx + num_gens
    target = torch.randint(
        0, 4, (num_ctx + num_gens * (draft_len + 1),), device="cuda", generator=gen
    )
    # A strided view, as the draft tokens of a wider buffer.
    wide = torch.randint(0, 4, (num_gens, draft_len + 2), device="cuda", generator=gen)
    draft = wide.to(torch.int32)[:, 1 : draft_len + 1]
    accepted, num_accepted = strict_accept(target, draft, num_ctx, batch)
    ref_accepted, ref_num = _eager_strict_accept(target, draft, num_ctx, batch)
    assert torch.equal(num_accepted, ref_num)
    assert torch.equal(accepted[:num_ctx, 0], ref_accepted[:num_ctx, 0])
    assert torch.equal(accepted[num_ctx:], ref_accepted[num_ctx:])


def test_strict_accept_one_variant_for_all_batches():
    """Serving changes the request counts every iteration: one compiled kernel serves them all."""

    from tensorrt_llm._torch.speculative import spec_tail_kernels

    caches = getattr(spec_tail_kernels._strict_accept_kernel, "device_caches", None)
    if caches is None:
        pytest.skip("this Triton has no JITFunction.device_caches")
    device = torch.cuda.current_device()
    draft_len = 5

    def run(num_ctx, num_gens, offset, row_stride, col_stride):
        target = torch.randint(0, 4, (num_ctx + num_gens * (draft_len + 1),), device="cuda")
        # The draft tokens as a view into a wider buffer: any start offset (pointer alignment),
        # row stride and column stride. Rows may overlap; the kernel only reads the draft.
        buffer = torch.randint(
            0,
            4,
            (offset + num_gens * row_stride + draft_len * col_stride,),
            device="cuda",
            dtype=torch.int32,
        )
        draft = buffer.as_strided((num_gens, draft_len), (row_stride, col_stride), offset)
        accepted, num_accepted = strict_accept(target, draft, num_ctx, num_ctx + num_gens)
        ref_accepted, ref_num = _eager_strict_accept(target, draft, num_ctx, num_ctx + num_gens)
        assert torch.equal(num_accepted, ref_num)
        assert torch.equal(accepted[num_ctx:], ref_accepted[num_ctx:])

    run(3, 0, 0, draft_len + 2, 1)
    variants = len(caches[device][0])
    for row_stride in (draft_len + 2, 16):
        for col_stride in (1, 2):
            for num_ctx, num_gens in [
                (1, 0),
                (16, 0),
                (17, 0),
                (0, 1),
                (0, 16),
                (2, 5),
                (1, 130),
                (200, 7),
            ]:
                for offset in (0, 1):
                    run(num_ctx, num_gens, offset, row_stride, col_stride)
    assert len(caches[device][0]) == variants


@pytest.mark.parametrize("block_offset", [0, 3])
def test_decode_draft_block_table_matches_eager(block_offset: int) -> None:
    """The decoded table is the clamped, divided layer-relative offsets
    (``src - block_offset``, with ``src`` left untouched); the count is each
    row's extent, one past its last backed entry, so a sliding window that
    released the low entries leaves the count covering the positions the row
    still addresses."""
    num_pools, rows, n_blocks, divisor = 2, 9, 3000, 6
    gen = torch.Generator(device="cuda").manual_seed(1)
    src = torch.randint(
        -(1 << 20), 1 << 20, (num_pools, rows + 3, 2, n_blocks), device="cuda", generator=gen
    )
    # About a quarter of the entries are the zero offset and a quarter the -1
    # of an unallocated block; besides, one row is all negative and one all zero.
    kind = torch.randint(0, 4, src.shape, device="cuda", generator=gen)
    src = torch.where(kind == 0, 0, torch.where(kind == 1, -1, src)).to(torch.int32)
    view = src[1, :rows, 0]
    view[0] = -torch.randint(1, 1 << 20, (n_blocks,), device="cuda", generator=gen).to(torch.int32)
    view[1] = 0
    view[2] = block_offset
    # A windowed row: entries 0..99 released, 100..139 backed, the rest unfunded.
    view[3] = -1
    view[3, 100:140] = (
        torch.arange(100, 140, device="cuda", dtype=torch.int32) * divisor + block_offset
    )
    assert bool((view < 0).float().mean() > 0.3) and bool((view == 0).float().mean() > 0.2)
    table = torch.full((rows + 3, n_blocks), -7, dtype=torch.int32, device="cuda")
    counts = torch.full((rows + 3,), -7, dtype=torch.long, device="cuda")
    original = src.clone()
    decode_draft_block_table(view, divisor, table, counts, block_offset=block_offset)
    assert torch.equal(src, original)
    encoded = view.to(torch.int64) - block_offset
    ordinals = torch.arange(1, n_blocks + 1, device="cuda")
    extent = torch.where(encoded >= 0, ordinals, 0).max(dim=1).values
    assert torch.equal(counts[:rows], extent)
    assert counts[3].item() == 140
    assert torch.equal(table[3, 100:140], torch.arange(100, 140, device="cuda", dtype=torch.int32))
    expected = encoded.clamp(min=0).div(divisor, rounding_mode="floor").to(torch.int32)
    assert torch.equal(table[:rows], expected)
    assert counts[0].item() == 0 and bool((table[0] == 0).all())
    assert counts[1].item() == (n_blocks if block_offset == 0 else 0)
    assert bool((table[1] == 0).all())
    assert counts[2].item() == n_blocks and bool((table[2] == 0).all())
    assert bool((table[rows:] == -7).all()) and bool((counts[rows:] == -7).all())


class _LatentDrafter(nn.Module):
    """The surface of a single-latent (MLA) drafter the worker's preparation reads."""

    _kv_factor = 1
    lilicorr = None

    def __init__(self, vocab, hidden, features, layers, head_dim, mask_token_id):
        super().__init__()
        gen = torch.Generator(device="cuda").manual_seed(5)
        bf16 = dict(device="cuda", dtype=torch.bfloat16)
        self.mask_token_id = mask_token_id
        self.fc = nn.Linear(features, hidden, bias=False, **bf16)
        self.fc.weight.data = torch.randn(hidden, features, generator=gen, **bf16) * 0.05
        self.hidden_norm = nn.RMSNorm(hidden, eps=1e-6, **bf16)
        embed = nn.Embedding(vocab, hidden, **bf16)
        embed.weight.data = torch.randn(vocab, hidden, generator=gen, **bf16)
        self.draft_model_full = SimpleNamespace(model=SimpleNamespace(embed_tokens=embed))
        self.latent_weight = torch.randn(layers * head_dim, hidden, generator=gen, **bf16) * 0.1
        self.layers, self.head_dim = layers, head_dim

    def project_target_hidden(self, hidden_states):
        return self.hidden_norm(self.fc(hidden_states.to(self.fc.weight.dtype)))

    def precompute_context_kv(self, projected, positions):
        latent = F.linear(projected, self.latent_weight).view(-1, self.layers, self.head_dim)
        latent = latent + (positions.view(-1, 1, 1) % 7).to(latent.dtype)
        latent[0, 0, 0] = -latent[0, 0, 0].abs() - 1  # a negative entry for the signed zero
        return latent.unsqueeze(2).contiguous(), None


def _paged_worker(draft_len, page_size, max_blocks, num_slots, layers, head_dim, max_ctx, gen):
    worker = DFlashWorker(DFlashDecodingConfig(max_draft_len=draft_len), Mapping())
    pages = num_slots * max_blocks
    # Nonzero contents, so that a write (even of a masked, zeroed latent) and a
    # missing or stray one are both visible.
    storage = (
        torch.rand((pages, layers, 1, 1, page_size, head_dim), device="cuda", generator=gen) + 0.5
    ).to(torch.bfloat16)
    pools = [storage[:, layer] for layer in range(layers)]
    worker._ctx_paged = True
    worker._ctx_kv_buf = pools
    worker._ctx_kv_ptrs = torch.tensor([p.data_ptr() for p in pools], device="cuda")
    worker._ctx_page_size = page_size
    worker._compute_block_size = draft_len
    worker._max_ctx = max_ctx
    worker._dummy_slot = num_slots - 1
    worker._ctx_len = torch.zeros(num_slots, dtype=torch.long, device="cuda")
    worker._batch_to_slot_buffer = SimpleNamespace(
        tensor=torch.zeros(num_slots - 1, dtype=torch.long, device="cuda")
    )
    perm = torch.randperm(pages, device="cuda", generator=gen).to(torch.int32)
    worker._ctx_block_tables = perm[: num_slots * max_blocks].view(num_slots, max_blocks).clone()
    worker._ctx_block_counts = torch.zeros(num_slots, dtype=torch.long, device="cuda")
    worker._ctx_base_pages = torch.zeros(num_slots, dtype=torch.long, device="cuda")
    worker._ctx_block_tables_read = torch.zeros_like(worker._ctx_block_tables)
    worker._resolved_mask_token_id = 3
    return worker, storage


@pytest.mark.parametrize("based", [False, True], ids=["no_base", "based"])
@pytest.mark.parametrize("draft_len", [3, 7])
def test_paged_latent_prepare_matches_eager(draft_len: int, based: bool) -> None:
    """The fused generation-step preparation matches the eager one, including
    the read view rebased past each slot's base pages: the advertised context,
    the rebased block-table rows and the block placement."""
    vocab, hidden, features, layers, head_dim = 100, 64, 128, 3, 96
    page_size, max_blocks, num_slots, max_ctx = 16, 6, 10, 70
    num_ctx_reqs, num_gens = 1, 6
    batch = num_ctx_reqs + num_gens
    width = draft_len + 1
    gen = torch.Generator(device="cuda").manual_seed(draft_len)
    worker, storage = _paged_worker(
        draft_len, page_size, max_blocks, num_slots, layers, head_dim, max_ctx, gen
    )
    drafter = _LatentDrafter(vocab, hidden, features, layers, head_dim, mask_token_id=3)

    # Rows: an ordinary request, one at the max_ctx ceiling, one whose context
    # outruns its pages, one with no pages, and two padding rows on the dummy slot.
    slots = torch.tensor([0, 2, 4, 1, 3, worker._dummy_slot, worker._dummy_slot], device="cuda")
    worker._batch_to_slot_buffer.tensor[:batch] = slots
    worker._ctx_len[:5] = torch.tensor([10, 3, 66, 5, 40], device="cuda")
    worker._ctx_block_counts[:batch] = torch.tensor([0, 3, 6, 2, 0, 1, 1], device="cuda")
    if based:
        # Slot 2 (row 2) advertises past its base, so its read row shifts by
        # it; slot 4 (row 3) advertises less than its base, reads nothing and
        # shifts only to the page holding its context. The dummy slot keeps 0.
        worker._ctx_base_pages[:5] = torch.tensor([0, 1, 1, 1, 2], device="cuda")
    num_accepted = torch.tensor([1, 2, width, 3, 1, 2, 1], dtype=torch.int32, device="cuda")
    accepted = torch.randint(
        0, vocab, (batch, width), dtype=torch.int32, device="cuda", generator=gen
    )
    num_ctx_tokens = 5
    captured = torch.randn(
        num_ctx_tokens + num_gens * width + 4, features, device="cuda", generator=gen
    )
    spec_metadata = SimpleNamespace(
        runtime_draft_len=draft_len,
        hidden_size=0,
        captured_hidden_states=captured,
        get_hidden_states=lambda n: captured[:n],
    )

    def attn_metadata():
        return SimpleNamespace(
            num_contexts=num_ctx_reqs,
            num_seqs=batch,
            num_ctx_tokens=num_ctx_tokens,
            _seq_lens_cuda=torch.full((batch,), 99, dtype=torch.int32, device="cuda"),
            _seq_lens=torch.full((batch,), 99, dtype=torch.int32),
        )

    def prepare(fused):
        w = copy.copy(worker)
        w._ctx_len = worker._ctx_len.clone()
        w._ctx_block_tables_read = worker._ctx_block_tables_read.clone()
        pool_storage = storage.clone()
        w._ctx_kv_buf = [pool_storage[:, layer] for layer in range(layers)]
        w._ctx_kv_ptrs = torch.tensor([p.data_ptr() for p in w._ctx_kv_buf], device="cuda")
        w._fused_gen_prepare_applies = lambda *_: fused
        md = attn_metadata()
        inputs = w.prepare_1st_drafter_inputs(
            input_ids=None,
            position_ids=None,
            hidden_states=captured,
            accepted_tokens=accepted,
            num_accepted_tokens=num_accepted,
            attn_metadata=md,
            spec_metadata=spec_metadata,
            draft_model=drafter,
            total_target_tokens=captured.shape[0],
        )
        return inputs, w._ctx_len, md, pool_storage

    eager, eager_len, eager_md, eager_pool = prepare(False)
    fused, fused_len, fused_md, fused_pool = prepare(True)

    for key in ("noise_embedding", "query_positions", "num_ctx_per_req", "first_prev_tokens"):
        assert torch.equal(fused[key], eager[key]), key
    assert torch.equal(fused["ctx_cache_batch_idx"], eager["ctx_cache_batch_idx"])
    assert torch.equal(fused_len, eager_len)
    assert torch.equal(fused_md._seq_lens_cuda, eager_md._seq_lens_cuda)
    assert torch.equal(fused_md._seq_lens, eager_md._seq_lens)
    # Tokens whose column is clamped into a short allocation share a
    # destination, and which of them lands last is unordered in both paths;
    # every other pool entry must match bit for bit.
    writers = {}
    old_len = worker._ctx_len.tolist()
    counts = worker._ctx_block_counts.tolist()
    for g in range(num_gens):
        row = num_ctx_reqs + g
        capacity = counts[row] * page_size
        for j in range(width):
            col = max(min(old_len[slots[row].item()] + j, capacity - 1), 0)
            page = worker._ctx_block_tables[row, col // page_size].item()
            writers.setdefault((page, col % page_size), []).append((g, j))
    shared = torch.zeros(storage.shape[0], page_size, dtype=torch.bool)
    written = torch.zeros(storage.shape[0], page_size, dtype=torch.bool)
    for (page, offset), tokens in writers.items():
        shared[page, offset] = len(tokens) > 1
        written[page, offset] = True
    entry_shape = (storage.shape[0], 1, 1, 1, page_size, 1)
    keep = ~shared.view(entry_shape).cuda()
    untouched = ~written.view(entry_shape).cuda()
    fused_bits, eager_bits = fused_pool.view(torch.int16), eager_pool.view(torch.int16)
    assert torch.equal(fused_bits * keep, eager_bits * keep)
    # Every entry outside this step's destinations keeps its contents, and
    # every destination is overwritten (a stored or a masked, zeroed latent).
    init_bits = storage.view(torch.int16)
    for bits in (fused_bits, eager_bits):
        assert torch.equal(bits * untouched, init_bits * untouched)
        changed = (bits != init_bits).any(dim=-1).flatten(1, 3).any(dim=1)
        assert bool(changed[written.cuda()].all())
    assert bool(shared.any()) and bool(untouched.any())

    rows = eager["ctx_cache_batch_idx"]
    read_rows = eager["ctx_page_table"].index_select(0, rows)
    assert torch.equal(fused["ctx_page_table"].index_select(0, rows), read_rows)
    if based:
        assert not torch.equal(read_rows, worker._ctx_block_tables.index_select(0, rows))
    fixup = _build_mla_block_fixup(
        eager["num_ctx_per_req"],
        read_rows.long(),
        draft_len,
        page_size,
    )
    placement = fused["block_placement"]
    assert eager["block_placement"] is None
    assert torch.equal(placement.pages, fixup.pages)
    assert torch.equal(placement.offsets, fixup.offsets)
    assert torch.equal(placement.seq_lens, fixup.seq_lens_i32)
    assert torch.equal(placement.kv_bounds, fixup.kv_bounds_i32)


def test_paged_latent_prepare_reuses_the_compiled_kernel_across_batches():
    page_size, max_blocks, max_batch, width = 16, 4, 32, 4
    slot_of_row = torch.arange(max_batch, device="cuda")
    ctx_len = torch.zeros(max_batch + 1, dtype=torch.int64, device="cuda")
    base_pages = torch.zeros(max_batch + 1, dtype=torch.int64, device="cuda")
    block_counts = torch.full((max_batch,), max_blocks, dtype=torch.int64, device="cuda")
    block_tables = torch.arange(max_batch * max_blocks, dtype=torch.int32, device="cuda")
    num_accepted = torch.ones(max_batch, dtype=torch.int32, device="cuda")
    accepted = torch.zeros((max_batch, width), dtype=torch.int32, device="cuda")
    seq_lens = torch.zeros(max_batch, dtype=torch.int32, device="cuda")

    def prepare(first_row, num_gens):
        dflash_paged_latent_prepare(
            num_accepted,
            accepted,
            slot_of_row[first_row : first_row + num_gens],
            ctx_len,
            base_pages,
            block_counts,
            block_tables.view(max_batch, max_blocks),
            seq_lens,
            first_row,
            dummy_slot=max_batch,
            max_ctx=page_size * max_blocks,
            page_size=page_size,
            block_size=width,
            width=width,
        )

    # One BLOCK_G (16); the first rows are 0, 1, multiples of 16 and neither,
    # and an odd first row misaligns the int64 slot view.
    batches = [(0, 9), (1, 16), (3, 12), (16, 16), (2, 9)]
    prepare(*batches[0])
    compiled = triton_num_compiled(_paged_latent_prepare_kernel)
    for batch in batches[1:]:
        prepare(*batch)
    assert triton_num_compiled(_paged_latent_prepare_kernel) == compiled


def _eager_store_context_kv_paged(k, v, pools, rows, positions, table, page_size):
    num_tokens = k.shape[0]
    if num_tokens == 0:
        return
    num_rows, max_blocks = table.shape
    rows_l = rows.long()
    pos_l = positions.long()
    blk_l = pos_l // page_size
    off_l = pos_l % page_size
    valid = (rows_l >= 0) & (rows_l < num_rows) & (pos_l >= 0) & (blk_l < max_blocks)
    pages = torch.where(
        valid,
        table[rows_l.clamp(0, num_rows - 1), blk_l.clamp(0, max_blocks - 1)].long(),
        torch.full_like(rows_l, -1),
    )
    valid = valid & (pages >= 0)
    idx = valid.nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return
    p = pages[idx]
    o = off_l[idx]
    for layer_idx in range(k.shape[1]):
        # Non-adjacent tensor indices (dims 0 and 3) move to dim 0 -> [M, Hkv, D].
        pools[layer_idx][p, 0, :, o, :] = k[idx, layer_idx]
        if v is not None:
            pools[layer_idx][p, 1, :, o, :] = v[idx, layer_idx]


@pytest.mark.parametrize("num_tokens", [0, 1, 7, 129])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("has_v", [True, False], ids=["kv", "latent"])
@pytest.mark.parametrize("storage_kind", ["arena", "pool"])
def test_store_context_kv_paged_matches_reference(
    num_tokens: int, dtype: torch.dtype, has_v: bool, storage_kind: str
) -> None:
    gen = torch.Generator(device="cuda").manual_seed(17)
    layers = 4
    kv_factor = 2 if has_v else 1
    num_heads = 3 if has_v else 1
    head_dim = 80
    page_size = 16
    num_rows = 4
    max_blocks = 12
    total_pages = num_rows * max_blocks

    perm = torch.randperm(total_pages, device="cuda", generator=gen).to(torch.int32)
    table = perm.view(num_rows, max_blocks).clone()
    rows = torch.arange(num_tokens, device="cuda", dtype=torch.int64) % num_rows
    # Unique (row, pos) per token so concurrent stores never alias.
    positions = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
    if num_tokens >= 7:
        # Exercise negative/out-of-bounds guards alongside valid tokens.
        positions[2] = -1
        table[0, 0] = -1

    # Non-contiguous source slice (trailing dim still contiguous).
    k_wide = torch.randn(
        (num_tokens, layers + 1, num_heads, head_dim), dtype=dtype, device="cuda", generator=gen
    )
    k = k_wide[:, :layers]
    v = (
        torch.randn(
            (num_tokens, layers + 1, num_heads, head_dim),
            dtype=dtype,
            device="cuda",
            generator=gen,
        )[:, :layers]
        if has_v
        else None
    )

    if storage_kind == "arena":
        buf = torch.zeros(
            (layers, total_pages, kv_factor, num_heads, page_size, head_dim),
            dtype=dtype,
            device="cuda",
        )
        ref = buf.clone()
        pools = buf
        ref_pools = ref
        pool_ptrs = None
    else:
        storage = torch.zeros(
            (total_pages, layers, kv_factor, num_heads, page_size, head_dim),
            dtype=dtype,
            device="cuda",
        )
        ref_storage = storage.clone()
        pools = [storage[:, layer_idx] for layer_idx in range(layers)]
        ref_pools = [ref_storage[:, layer_idx] for layer_idx in range(layers)]
        pool_ptrs = torch.tensor([p.data_ptr() for p in pools], dtype=torch.int64, device="cuda")

    assert can_store_context_kv_paged(k, v, pools, pool_ptrs, rows, positions, table, page_size)
    store_context_kv_paged(k, v, pools, pool_ptrs, rows, positions, table, page_size)
    _eager_store_context_kv_paged(k, v, ref_pools, rows, positions, table, page_size)

    for layer_idx in range(layers):
        torch.testing.assert_close(pools[layer_idx], ref_pools[layer_idx], rtol=0, atol=0)

    # Verify CUDA graph capture and replay.
    if num_tokens > 0:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            store_context_kv_paged(k, v, pools, pool_ptrs, rows, positions, table, page_size)
        k.normal_()
        if v is not None:
            v.normal_()
        for layer_idx in range(layers):
            pools[layer_idx].zero_()
            ref_pools[layer_idx].zero_()
        graph.replay()
        _eager_store_context_kv_paged(k, v, ref_pools, rows, positions, table, page_size)
        for layer_idx in range(layers):
            torch.testing.assert_close(pools[layer_idx], ref_pools[layer_idx], rtol=0, atol=0)


def test_store_context_kv_paged_matches_worker_and_flashinfer() -> None:
    """DFlashWorker._store_context_kv_paged matches FlashInfer append_paged_kv_cache."""
    from tensorrt_llm._torch.speculative.dflash_attention import get_dflash_paged_append

    try:
        append_paged_kv_cache = get_dflash_paged_append()
    except RuntimeError:
        pytest.skip("flashinfer is unavailable")

    gen = torch.Generator(device="cuda").manual_seed(23)
    layers, num_heads, head_dim, page_size = 3, 2, 64, 16
    num_slots, max_blocks = 3, 4
    total_pages = num_slots * max_blocks

    worker = DFlashWorker(DFlashDecodingConfig(max_draft_len=3), Mapping())
    storage = torch.zeros(
        (total_pages, layers, 2, num_heads, page_size, head_dim),
        dtype=torch.bfloat16,
        device="cuda",
    )
    ref_storage = storage.clone()
    worker._ctx_paged = True
    worker._ctx_kv_buf = [storage[:, i] for i in range(layers)]
    worker._ctx_kv_ptrs = torch.tensor(
        [p.data_ptr() for p in worker._ctx_kv_buf], dtype=torch.int64, device="cuda"
    )
    worker._ctx_page_size = page_size
    worker._ctx_block_tables = (
        torch.randperm(total_pages, device="cuda", generator=gen)
        .to(torch.int32)
        .view(num_slots, max_blocks)
    )
    worker._ctx_block_indptr = torch.arange(
        0, (num_slots + 1) * max_blocks, max_blocks, dtype=torch.int32, device="cuda"
    )
    worker._ctx_kv_last_page_len = torch.full(
        (num_slots,), page_size, dtype=torch.int32, device="cuda"
    )

    num_tokens = 19
    k = torch.randn(
        (num_tokens, layers, num_heads, head_dim),
        dtype=torch.bfloat16,
        device="cuda",
        generator=gen,
    )
    v = torch.randn_like(k)
    rows = torch.arange(num_tokens, device="cuda", dtype=torch.int64) % num_slots
    positions = torch.arange(num_tokens, device="cuda", dtype=torch.int64)

    worker._store_context_kv_paged(k, v, rows, positions)

    kv_indices, kv_indptr = worker._ctx_paged_index_args()
    rows_i32 = rows.to(torch.int32)
    positions_i32 = positions.to(torch.int32)
    for layer_idx in range(layers):
        append_paged_kv_cache(
            append_key=k[:, layer_idx].contiguous(),
            append_value=v[:, layer_idx].contiguous(),
            batch_indices=rows_i32,
            positions=positions_i32,
            paged_kv_cache=ref_storage[:, layer_idx],
            kv_indices=kv_indices,
            kv_indptr=kv_indptr,
            kv_last_page_len=worker._ctx_kv_last_page_len,
            kv_layout="HND",
        )
    torch.testing.assert_close(storage, ref_storage, rtol=0, atol=0)


def test_store_context_kv_paged_uses_64bit_page_offsets() -> None:
    """Page strides exceeding signed 32-bit element counts must not overflow."""
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 5 * (1 << 30):
        pytest.skip("insufficient GPU memory for 64-bit stride test")

    head_dim = 64
    page_size = 16
    page_elems = 2 * 1 * page_size * head_dim
    large_stride = 1 << 31
    storage = torch.empty(large_stride + page_elems, dtype=torch.bfloat16, device="cuda")
    storage[:page_elems].zero_()
    storage[large_stride:].zero_()
    pool = storage.as_strided(
        (2, 2, 1, page_size, head_dim),
        (large_stride, page_size * head_dim, page_size * head_dim, head_dim, 1),
    )
    pool_ptrs = torch.tensor([pool.data_ptr()], dtype=torch.int64, device="cuda")
    k = torch.ones((1, 1, 1, head_dim), dtype=torch.bfloat16, device="cuda")
    v = torch.full_like(k, 2)
    rows = torch.zeros(1, dtype=torch.int64, device="cuda")
    positions = torch.tensor([page_size], dtype=torch.int64, device="cuda")
    table = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")

    assert can_store_context_kv_paged(k, v, [pool], pool_ptrs, rows, positions, table, page_size)
    store_context_kv_paged(k, v, [pool], pool_ptrs, rows, positions, table, page_size)
    torch.testing.assert_close(pool[1, 0, 0, 0], k[0, 0, 0], rtol=0, atol=0)
    torch.testing.assert_close(pool[1, 1, 0, 0], v[0, 0, 0], rtol=0, atol=0)
    torch.testing.assert_close(pool[0], torch.zeros_like(pool[0]), rtol=0, atol=0)


def test_store_context_kv_paged_reuses_compiled_kernel() -> None:
    """Varying token counts, strides and pointer alignments reuse one compiled variant."""
    layers, num_heads, head_dim, page_size = 3, 2, 64, 16
    arena = torch.zeros(
        (layers, 16, 2, num_heads, page_size, head_dim), dtype=torch.bfloat16, device="cuda"
    )
    table = torch.arange(16, dtype=torch.int32, device="cuda").view(2, 8)

    def run(num_tokens: int, tok_offset: int, layer_pad: int) -> None:
        k_buf = torch.randn(
            (num_tokens + tok_offset + 1, layers + layer_pad, num_heads, head_dim),
            dtype=torch.bfloat16,
            device="cuda",
        )
        v_buf = torch.randn_like(k_buf)
        k = k_buf[tok_offset : tok_offset + num_tokens, :layers]
        v = v_buf[tok_offset : tok_offset + num_tokens, :layers]
        rows = torch.zeros(num_tokens + tok_offset, dtype=torch.int64, device="cuda")[tok_offset:]
        positions = torch.arange(num_tokens + tok_offset, dtype=torch.int64, device="cuda")[
            :num_tokens
        ]
        store_context_kv_paged(k, v, arena, None, rows, positions, table, page_size)

    run(1, 0, 0)
    compiled = triton_num_compiled(_store_context_kv_paged_kernel)
    for num_tokens, tok_offset, layer_pad in [(4, 1, 0), (16, 0, 1), (37, 1, 2), (64, 0, 0)]:
        run(num_tokens, tok_offset, layer_pad)
    assert triton_num_compiled(_store_context_kv_paged_kernel) == compiled


def test_can_store_context_kv_paged_rejects_unsupported_inputs() -> None:
    layers, num_heads, head_dim, page_size = 2, 2, 64, 16
    k = torch.zeros((4, layers, num_heads, head_dim), dtype=torch.bfloat16, device="cuda")
    v = torch.zeros_like(k)
    arena = torch.zeros(
        (layers, 4, 2, num_heads, page_size, head_dim), dtype=torch.bfloat16, device="cuda"
    )
    rows = torch.zeros(4, dtype=torch.int64, device="cuda")
    positions = torch.arange(4, dtype=torch.int64, device="cuda")
    table = torch.arange(4, dtype=torch.int32, device="cuda").view(1, 4)

    assert can_store_context_kv_paged(k, v, arena, None, rows, positions, table, page_size)
    # Unsupported dtype (FP32 / FP8).
    assert not can_store_context_kv_paged(
        k.float(), v.float(), arena.float(), None, rows, positions, table, page_size
    )
    # List of pools without pool_ptrs.
    pools = [arena[i] for i in range(layers)]
    assert not can_store_context_kv_paged(k, v, pools, None, rows, positions, table, page_size)
    # CPU tensors must fall back.
    assert not can_store_context_kv_paged(
        k.cpu(), v.cpu(), arena.cpu(), None, rows.cpu(), positions.cpu(), table.cpu(), page_size
    )
