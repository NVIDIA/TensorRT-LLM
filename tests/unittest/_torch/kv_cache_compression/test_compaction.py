# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical KV-cache compaction: packed moves, protected tails, SWA windows,
and draft co-compaction, checked byte-exactly against torch oracles."""

from itertools import accumulate

import pytest
import torch

from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import KVLayout
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction.dense_kv_kernels import (
    build_dense_kv_copy,
)

from .conftest import encode_block_offsets as _encode_block_offsets
from .conftest import make_ramp_pools as _make_ramp_pools

requires_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="KV-cache compaction kernels require SM100",
)


def _compact(layout, pages, tails, *, kept_positions, source_lengths, prompt_lengths):
    """Exercise the native copy with fixed positions and per-request tail lengths."""
    keep_count = kept_positions.shape[-1]
    windows = tuple(layout.sliding_layers)

    def offsets(count):
        ends = list(accumulate((count + tail for tail in tails), initial=0))
        return torch.tensor(ends, dtype=torch.int32, device=pages.device)

    dense_offsets = offsets(keep_count)
    copy_tokens = build_dense_kv_copy(
        layout,
        block_offsets=_encode_block_offsets(pages),
        kept_positions=kept_positions.reshape(-1, keep_count),
        selected_counts=torch.full_like(source_lengths, keep_count),
        source_lengths=source_lengths,
        dense_destination_starts=prompt_lengths,
        dense_move_offsets=dense_offsets,
        protected_tail_capacity=max(tails),
        swa_move_offsets=torch.stack([offsets(w) for w in windows]) if windows else None,
        swa_destination_starts=(
            torch.stack([prompt_lengths + keep_count - w for w in windows]) if windows else None
        ),
    )
    copy_tokens(len(tails))
    return dense_offsets


def _logical_view(pool: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
    """Gather one request's pages into [K/V, head, token, dim] order."""
    num_kv_heads = int(pool.shape[2])
    head_dim = int(pool.shape[4])
    return pool.index_select(0, pages).permute(1, 2, 0, 3, 4).reshape(2, num_kv_heads, -1, head_dim)


@pytest.mark.parametrize("eviction_mode", ["union", "per_head", "per_layer_perhead"])
def test_eager_compaction_preserves_exact_selected_bytes_and_tail(eviction_mode):
    # Supported bf16 geometry; kept positions span all three pages so moves
    # cross page boundaries.
    device = torch.device("cuda", torch.cuda.current_device())
    request_count = 2
    num_layers = 2
    num_kv_heads = 2
    # Mixed prompt lengths prove per-request destination rebasing.
    prompt_lens = [2, 5]
    decode_keep_count = 4
    seq_len = 80
    tokens_per_block = 32
    pages_per_request = 3
    head_dim = 64
    protected_tails = [2, 1]
    page_tables = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32, device=device)
    initial_pools = _make_ramp_pools(num_layers, device=device)
    pools = [pool.clone() for pool in initial_pools]

    # Decode-only kept positions holding absolute positions.
    union_decode = torch.tensor(
        [[16, 32, 56, 72], [24, 40, 48, 64]], dtype=torch.int64, device=device
    )
    if eviction_mode == "union":
        keep = union_decode
        selection_rows = 1
    else:
        selection_rows = num_kv_heads if eviction_mode == "per_head" else num_layers * num_kv_heads
        keep = torch.empty(
            request_count,
            selection_rows,
            decode_keep_count,
            dtype=torch.int64,
            device=device,
        )
        for request in range(request_count):
            for row in range(selection_rows):
                keep[request, row] = torch.tensor(
                    sorted(
                        {
                            prompt_lens[request] + ((request + row + offset * 2) % 8) * 8
                            for offset in range(decode_keep_count)
                        }
                    ),
                    dtype=torch.int64,
                    device=device,
                )

    _compact(
        KVLayout(tuple(pools), (0, 0), (0, 1)),
        page_tables,
        protected_tails,
        kept_positions=keep.to(torch.int32),
        source_lengths=torch.tensor([seq_len, seq_len], dtype=torch.int32, device=device),
        prompt_lengths=torch.tensor(prompt_lens, dtype=torch.int32, device=device),
    )
    torch.cuda.synchronize(device)

    for layer, (before_pool, after_pool) in enumerate(zip(initial_pools, pools)):
        for request in range(request_count):
            prompt_len = prompt_lens[request]
            pages = page_tables[request].to(torch.long)
            before = (
                before_pool[pages]
                .permute(1, 2, 0, 3, 4)
                .reshape(2, num_kv_heads, pages_per_request * tokens_per_block, head_dim)
            )
            after = after_pool[pages].permute(1, 2, 0, 3, 4).reshape_as(before)
            assert torch.equal(after[:, :, :prompt_len], before[:, :, :prompt_len])
            for head in range(num_kv_heads):
                if eviction_mode == "union":
                    selected = keep[request]
                elif eviction_mode == "per_head":
                    selected = keep[request, head]
                else:
                    selected = keep[request, layer * num_kv_heads + head]
                tail = torch.arange(
                    seq_len,
                    seq_len + protected_tails[request],
                    dtype=torch.int64,
                    device=device,
                )
                source = torch.cat((selected, tail))
                destination = torch.arange(
                    prompt_len,
                    prompt_len + source.numel(),
                    dtype=torch.int64,
                    device=device,
                )
                assert torch.equal(
                    after[:, head].index_select(1, destination),
                    before[:, head].index_select(1, source),
                )


@requires_sm100
@pytest.mark.parametrize("per_layer", [False, True], ids=["shared", "per_layer"])
def test_eager_compaction_rebases_masked_swa_window_and_tail(per_layer):
    """Each sliding layer keeps its own recent window and the same in-flight tail."""
    device = torch.device("cuda", torch.cuda.current_device())
    dense_pages = torch.tensor([[2, 0, 1], [5, 3, 4]], dtype=torch.int32, device=device)
    swa_pages = torch.tensor([[1, 2, 0], [4, 5, 3]], dtype=torch.int32, device=device)
    initial = _make_ramp_pools(4, num_kv_heads=2, device=device)
    pools = [pool.clone() for pool in initial]
    keep = torch.tensor([[16, 32, 40, 56], [16, 24, 40, 48]], dtype=torch.int32, device=device)
    positions = torch.stack((keep, keep, keep + 1, keep + 1), dim=1) if per_layer else keep[:, None]
    lengths, tails = [64, 56], [2, 1]
    _compact(
        KVLayout(
            tuple(pools), (0, 0, 1, 1), dense_layers=(0, 1), sliding_layers={2: (2,), 4: (3,)}
        ),
        torch.stack((dense_pages, swa_pages)),
        tails,
        kept_positions=positions,
        source_lengths=torch.tensor(lengths, dtype=torch.int32, device=device),
        prompt_lengths=torch.tensor([2, 2], dtype=torch.int32, device=device),
    )
    for i, (length, tail) in enumerate(zip(lengths, tails, strict=True)):
        end = length + tail
        for layer in range(4):
            if layer >= 2:
                window = 2 if layer == 2 else 4
                pages, start = swa_pages[i], 6 - window
                source = torch.arange(length - window, end, device=device)
            else:
                pages, start = dense_pages[i], 2
                selected = positions[i, 2 * layer if per_layer else 0]
                source = torch.cat((selected, torch.arange(length, end, device=device)))
            before = _logical_view(initial[layer], pages.long())
            after = _logical_view(pools[layer], pages.long())
            assert torch.equal(after[:, :, :2], before[:, :, :2])
            assert torch.equal(
                after[:, :, start : start + source.numel()], before.index_select(2, source)
            )


def test_draft_moves_and_pack_match_keep_broadcast_and_tail_oracle():
    """A shared selection must use each cache's own pages, head count and tail."""
    draft_protected_tails = [1, 2]
    device = torch.device("cuda", torch.cuda.current_device())
    request_count = 2
    prompt_len = 2
    target_protected_tails = [2, 1]
    valid_seq_lens = [10, 9]

    target_tables = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32, device=device)
    draft_tables = torch.tensor([[1, 0, 2], [5, 4, 3]], dtype=torch.int32, device=device)
    target_pools = _make_ramp_pools(2, num_kv_heads=2, device=device)
    draft_pool = _make_ramp_pools(1, num_kv_heads=4, base=149, device=device)[0]
    assert target_pools[0].shape[2] != draft_pool.shape[2]
    initial_target = [pool.clone() for pool in target_pools]
    initial_draft = draft_pool.clone()

    keep = torch.tensor([[2, 4, 7, 9], [3, 5, 6, 8]], dtype=torch.int64, device=device)

    inputs = dict(
        kept_positions=keep.to(torch.int32),
        source_lengths=torch.tensor(valid_seq_lens, dtype=torch.int32, device=device),
        prompt_lengths=torch.full((request_count,), prompt_len, dtype=torch.int32, device=device),
    )
    _compact(
        KVLayout(tuple(target_pools), (0, 0), (0, 1)),
        target_tables,
        target_protected_tails,
        **inputs,
    )
    draft_offsets = _compact(
        KVLayout((draft_pool,), (0,), (0,)), draft_tables, draft_protected_tails, **inputs
    )
    torch.cuda.synchronize(device)

    # Reuse the same byte oracle across two target layers and the separate draft cache.
    for request, valid in enumerate(valid_seq_lens):
        for tables, tails, initial, moved in (
            (target_tables, target_protected_tails, initial_target, target_pools),
            (draft_tables, draft_protected_tails, [initial_draft], [draft_pool]),
        ):
            pages = tables[request].long()
            tail = torch.arange(valid, valid + tails[request], device=device)
            source = torch.cat((keep[request], tail))
            for before_pool, after_pool in zip(initial, moved, strict=True):
                before = _logical_view(before_pool, pages)
                after = _logical_view(after_pool, pages)
                assert torch.equal(after[:, :, :prompt_len], before[:, :, :prompt_len])
                assert torch.equal(
                    after[:, :, prompt_len : prompt_len + source.numel()],
                    before.index_select(2, source),
                )

    expected = accumulate((keep.shape[1] + n for n in draft_protected_tails), initial=0)
    assert draft_offsets.tolist() == list(expected)
