# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFly2's picks state: the rows the target publishes, which `DflyBlockIndices` reads back.

A state row is a row of a target step: every generation row and each context request's last row.
"""

import torch
from _target import core, requires_checkpoint

from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.cache_manager import Hyv4FlashCacheManager
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__default.dims import (  # noqa: E501
    dims,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__default.modeling import (  # noqa: E501
    Hyv4FlashCore,
    _picks_rows,
    _recent_rows,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__default.ops.spec.dfly_block_prepare import (  # noqa: E501
    BLOCK_WIDTH,
)
from tensorrt_llm._utils import get_sm_version

assert torch.cuda.is_available(), "the picks state is device memory"
assert get_sm_version() == 103, (
    f"the hyv4_flash target's entries are certified on sm_103, not {get_sm_version()}"
)

DEV = "cuda"
TOKENS_PER_BLOCK = 32
#: Long enough that a selection is the indexer's full top-k.
LONG = 2100


def _manager(num_layers: int, rows: int):
    """The real `draft_picks` accessor over a stand-in manager's fields."""
    manager = type("Manager", (), {})()
    manager.max_num_tokens = rows
    manager.tokens_per_block = TOKENS_PER_BLOCK
    manager._draft_picks = None
    manager.draft_picks = Hyv4FlashCacheManager.draft_picks.__get__(manager)
    manager.get_primary_pool_page_index_params = lambda layer: (num_layers, layer)
    return manager


def _step(ctx_lens, gen_lens, manager, kv_lens=None):
    """One target step's metadata: the row map and one disjoint run of pages per request."""
    row_request = [i for i, n in enumerate(ctx_lens) for _ in range(n)]
    row_request += [len(ctx_lens) + j for j, n in enumerate(gen_lens) for _ in range(n)]
    step = type("Step", (), {})()
    step.req_idx_per_token = torch.tensor(row_request, dtype=torch.int32, device=DEV)
    step.num_tokens = len(row_request)
    step.num_contexts = len(ctx_lens)
    step.num_ctx_tokens = sum(ctx_lens)
    lengths = list(ctx_lens) + list(gen_lens) if kv_lens is None else list(kv_lens)
    pages = [-(n // -TOKENS_PER_BLOCK) + 2 for n in lengths]
    table = torch.zeros(len(pages), max(pages), dtype=torch.int32, device=DEV)
    base = 0
    for request, count in enumerate(pages):
        table[request, :count] = torch.arange(base, base + count, dtype=torch.int32, device=DEV)
        base += count
    step.block_table = table
    step.kv_cache_manager = manager
    return step


def _capture(dims_, manager, md, positions, rows_arg):
    """Fill the state as one forward does: the decode path's selection, as pool rows, at the step's rows."""
    state = manager.draft_picks(
        dims_.draft_source_layers, dims_.index_topk, rows=rows_arg, device=torch.device(DEV)
    )
    rows = _picks_rows(md)
    stub = type("Core", (), {})()
    stub._pool_row = lambda md, layer: layer
    pool_rows = Hyv4FlashCore._pool_rows.__get__(stub)
    for layer in dims_.draft_source_layers:
        selection = _recent_rows(positions.to(torch.int32), dims_.index_topk)
        state.write(layer, pool_rows(md, layer, selection), rows)
    return state, rows


def test_the_row_rule_is_every_generation_row_and_each_context_tail():
    manager = _manager(num_layers=42, rows=64)
    assert _picks_rows(_step([3, 2], [6], manager)).tolist() == [2, 4] + list(range(5, 11))
    assert _picks_rows(_step([4, 1], [], manager)).tolist() == [3, 4]
    assert _picks_rows(_step([], [1, 1, 1], manager)).tolist() == [0, 1, 2]
    assert _picks_rows(_step([], [6, 6], manager)).tolist() == list(range(12))
    assert _picks_rows(_step([3], [1], manager)).tolist() == [2, 3]


@requires_checkpoint
def test_a_verify_blocks_rows_are_each_the_anchors_source():
    """64 requests x 6 rows: every block row holds its own request's picks, so any of them can be
    the anchor's source row `DflyBlockIndices` reads."""
    gens, width = 64, BLOCK_WIDTH
    states = gens * width
    d = dims(core())
    manager = _manager(d.num_layers, rows=states)
    md = _step([], [width] * gens, manager, kv_lens=[LONG] * gens)
    # Same positions in every request; their pages differ, so the pool rows differ.
    positions = torch.tensor(
        [LONG + j for _ in range(gens) for j in range(width)], dtype=torch.int64, device=DEV
    )
    state, rows = _capture(d, manager, md, positions, rows_arg=states)
    assert rows.tolist() == list(range(states))
    source_rows = torch.arange(gens, device=DEV) * width + torch.arange(gens, device=DEV) % width
    picks = state.history[0].index_select(0, source_rows)
    assert bool((picks >= 0).any(1).all()), "every request's source row carries picks"
    assert not bool((picks[0] == picks[1]).all()), "two requests' rows hold different pool rows"
