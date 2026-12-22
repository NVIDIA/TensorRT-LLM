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
from tensorrt_llm._torch.modules.embedding import Embedding
from tensorrt_llm._torch.speculative.dflash import DFlashWorker, dflash_noise_block_embedding
from tensorrt_llm._torch.speculative.spec_tail_kernels import (
    _drafter_step_inputs_kernel,
    _paged_latent_prepare_kernel,
    decode_draft_block_table,
    dflash_drafter_step_inputs,
    dflash_paged_latent_prepare,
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


def _same_bits(actual, expected):
    """Same dtype, shape and bytes: a float compare would let -0.0 match +0.0 and fail on NaN."""
    return (
        actual.dtype == expected.dtype
        and actual.shape == expected.shape
        and torch.equal(
            actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
        )
    )


def _eager_step_inputs(
    embed, accepted, num_accepted, slots, ctx_len, max_ctx, mask_id, trained, block_size, width
):
    """The stock lines of DFlashWorker.prepare_1st_drafter_inputs' generation branch."""
    bonus_idx = (num_accepted - 1).clamp_min(0).long().unsqueeze(1)
    bonus = accepted.gather(1, bonus_idx).squeeze(1).long()
    ctx_len_gen = ctx_len[slots]
    j_block = torch.arange(block_size, dtype=torch.long, device="cuda")
    ctx_len_now = (ctx_len_gen + num_accepted.long()).clamp_(max=max_ctx)
    query_positions = ctx_len_now.unsqueeze(1) + j_block.unsqueeze(0)
    offsets = torch.arange(width, dtype=torch.long, device="cuda")
    ctx_positions = ctx_len_gen.unsqueeze(1) + offsets.unsqueeze(0)
    noise = dflash_noise_block_embedding(embed, bonus, mask_id, block_size, trained)
    return bonus, query_positions, ctx_positions, noise


def _embedding(vocab, hidden, dtype, variant, gen):
    emb = Embedding(
        num_embeddings=vocab,
        embedding_dim=hidden,
        dtype=dtype,
        use_gather_kernel=variant == "gather",
        use_masked_embedding_kernel=variant == "masked_kernel",
    ).cuda()
    with torch.no_grad():
        emb.weight.copy_(torch.randn((vocab, hidden), generator=gen, device="cuda").to(dtype))
        # Values a float conversion could change: a negative zero and a NaN.
        emb.weight[1, 0] = -0.0
        emb.weight[2, 1] = float("nan")
    return emb


_STEP_SHAPES = [
    # num_ctx, num_gens, width (K + 1), block_size, hidden, accepted / count / slot dtypes
    (0, 1, 4, 4, 64, torch.int32, torch.int32, torch.int64),
    (3, 5, 8, 8, 1040, torch.int64, torch.int32, torch.int64),
    (2, 17, 4, 7, 100, torch.int32, torch.int64, torch.int32),
    (1, 64, 8, 16, 256, torch.int64, torch.int64, torch.int64),
]


@pytest.mark.parametrize("variant", ["masked", "gather", "masked_kernel"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("trained", [False, True], ids=["mask_token", "trained_row"])
@pytest.mark.parametrize("shape", _STEP_SHAPES)
def test_drafter_step_inputs_match_the_stock_lines(shape, trained, dtype, variant):
    num_ctx, num_gens, width, block_size, hidden, acc_dtype, count_dtype, slot_dtype = shape
    vocab, num_slots, max_ctx = 1000, 80, 500
    gen = torch.Generator(device="cuda").manual_seed(num_gens * 100 + hidden)
    emb = _embedding(vocab, hidden, dtype, variant, gen)
    rows = num_ctx + num_gens
    # The generation rows of wider per-batch buffers, as the worker passes them. Tokens
    # include -1 and vocab (zero rows); counts include 0 (clamped) and the full width.
    accepted = torch.randint(-1, vocab + 1, (rows, width + 3), device="cuda", generator=gen)
    accepted = accepted.to(acc_dtype)[num_ctx:, :width]
    num_accepted = torch.randint(0, width + 1, (rows,), device="cuda", generator=gen)
    num_accepted = num_accepted.to(count_dtype)[num_ctx:]
    slots = ((torch.arange(rows, device="cuda") * 7 + 3) % num_slots).to(slot_dtype)[num_ctx:]
    ctx_len = torch.randint(0, max_ctx + 1, (num_slots,), device="cuda", generator=gen)
    ctx_len[slots[0].long()] = max_ctx
    trained_row = torch.randn(hidden, device="cuda", generator=gen).to(dtype) if trained else None
    # Without a trained row, an id outside the table gives zero rows.
    mask_id = 7 if trained or num_gens % 2 else vocab + 5

    fused = dflash_drafter_step_inputs(
        accepted,
        num_accepted,
        slots,
        ctx_len,
        max_ctx,
        emb.weight,
        trained_row,
        mask_id,
        block_size,
        width,
    )
    expected = _eager_step_inputs(
        emb,
        accepted,
        num_accepted,
        slots,
        ctx_len,
        max_ctx,
        mask_id,
        trained_row,
        block_size,
        width,
    )
    assert fused is not None
    for name, actual, ref in zip(("bonus", "query", "ctx", "noise"), fused, expected):
        assert _same_bits(actual, ref), name


def test_drafter_step_inputs_one_variant_for_all_batches():
    """Request counts, context offsets, block sizes and widths change; one kernel serves them."""
    vocab, hidden, num_slots, max_rows = 1000, 256, 80, 80
    table = torch.randn((vocab, hidden), device="cuda").to(torch.bfloat16)
    accepted = torch.randint(0, vocab, (max_rows, 9), device="cuda", dtype=torch.int32)
    num_accepted = torch.randint(1, 5, (max_rows,), device="cuda", dtype=torch.int32)
    slots = (torch.arange(max_rows, device="cuda") * 7 + 3) % num_slots
    ctx_len = torch.randint(0, 100, (num_slots,), device="cuda")

    def run(num_ctx, num_gens, width, block_size):
        rows = slice(num_ctx, num_ctx + num_gens)
        out = dflash_drafter_step_inputs(
            accepted[rows, :width],
            num_accepted[rows],
            slots[rows],
            ctx_len,
            4096,
            table,
            None,
            3,
            block_size,
            width,
        )
        assert out is not None

    # An odd first row misaligns the accepted, count and slot views.
    run(0, 1, 4, 4)
    compiled = triton_num_compiled(_drafter_step_inputs_kernel)
    for num_ctx, num_gens in [(0, 16), (1, 16), (3, 12), (16, 1), (17, 33), (2, 64)]:
        for width, block_size in [(4, 4), (8, 8), (5, 7), (8, 16)]:
            run(num_ctx, num_gens, width, block_size)
    assert triton_num_compiled(_drafter_step_inputs_kernel) == compiled


def test_drafter_step_inputs_in_a_cuda_graph():
    vocab, hidden, block_size, width, n, max_ctx = 1000, 128, 8, 8, 6, 4096
    gen = torch.Generator(device="cuda").manual_seed(0)
    emb = _embedding(vocab, hidden, torch.bfloat16, "masked", gen)
    accepted = torch.zeros((n, width), dtype=torch.int32, device="cuda")
    num_accepted = torch.ones(n, dtype=torch.int32, device="cuda")
    slots = torch.arange(n, device="cuda")
    ctx_len = torch.zeros(n, dtype=torch.int64, device="cuda")
    args = (accepted, num_accepted, slots, ctx_len, max_ctx, emb.weight, None, 3, block_size, width)
    dflash_drafter_step_inputs(*args)  # compiles outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = dflash_drafter_step_inputs(*args)
    for seed in range(3):
        g = torch.Generator(device="cuda").manual_seed(seed)
        accepted.copy_(torch.randint(-1, vocab + 1, (n, width), device="cuda", generator=g))
        num_accepted.copy_(torch.randint(0, width + 1, (n,), device="cuda", generator=g))
        ctx_len.copy_(torch.randint(0, 5000, (n,), device="cuda", generator=g))
        graph.replay()
        expected = _eager_step_inputs(
            emb, accepted, num_accepted, slots, ctx_len, max_ctx, 3, None, block_size, width
        )
        for actual, ref in zip(out, expected):
            assert _same_bits(actual, ref)


def test_drafter_step_inputs_decline_what_they_do_not_take():
    """None, and the worker runs its stock lines."""
    table = torch.randn((100, 64), device="cuda").to(torch.bfloat16)
    accepted = torch.zeros((4, 8), dtype=torch.int32, device="cuda")
    num_accepted = torch.ones(4, dtype=torch.int32, device="cuda")
    slots = torch.arange(4, device="cuda")
    ctx_len = torch.zeros(4, dtype=torch.int64, device="cuda")
    taken = (accepted, num_accepted, slots, ctx_len, 4096, table, None, 3, 8, 8)
    assert dflash_drafter_step_inputs(*taken) is not None

    def swap(index, value):
        args = list(taken)
        args[index] = value
        return args

    cases = {
        "no request": [accepted[:0], num_accepted[:0], slots[:0], *taken[3:]],
        "strided accepted columns": swap(0, accepted[:, ::2]),
        "float counts": swap(1, num_accepted.float()),
        "int32 ctx_len": swap(3, ctx_len.int()),
        "tensor max_ctx": swap(4, torch.tensor(4096)),
        "cpu table": swap(5, table.cpu()),
        "int8 table": swap(5, table.to(torch.int8)),
        "strided table": swap(5, table[:, ::2]),
        "mask row dtype": swap(6, torch.zeros(64, dtype=torch.float32, device="cuda")),
        "mask row shape": swap(6, torch.zeros((1, 64), dtype=torch.bfloat16, device="cuda")),
        "block wider than 64": swap(8, 65),
        "more than 64 target tokens": swap(9, 65),
    }
    for name, args in cases.items():
        assert dflash_drafter_step_inputs(*args) is None, name
