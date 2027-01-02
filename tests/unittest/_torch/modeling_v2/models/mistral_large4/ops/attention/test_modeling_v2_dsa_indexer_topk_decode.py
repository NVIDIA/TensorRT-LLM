# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU reference and guard tests for `ops/attention/dsa_indexer_topk_decode.py`."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_gvr_topk_prefill import (  # noqa: E501
    gvr_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    TOP_K,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.dsa_indexer_topk_decode import (  # noqa: E501
    build_decode_topk_selector,
    dsa_indexer_topk_decode,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="requires GB300/SM103 or VR200/SM107",
)

_VERIFY_COLUMNS = (20480, 1048584)
_VERIFY_ROWS = tuple(range(4, 65, 4))
_SELECTORS: dict[tuple[int, bool], object] = {}


def _selector(width: int, enable_verify: bool):
    key = (width, enable_verify)
    sel = _SELECTORS.get(key)
    if sel is None:
        dev = torch.cuda.current_device()
        sel = _SELECTORS[key] = build_decode_topk_selector(
            dev,
            width,
            TOP_K,
            verify_columns=_VERIFY_COLUMNS if enable_verify else None,
            verify_rows=_VERIFY_ROWS if enable_verify else (),
        )
    return sel


@pytest.mark.parametrize(
    "cell",
    dsa_indexer_topk_decode.CELLS,
    ids=[c.why[:48] for c in dsa_indexer_topk_decode.CELLS],
)
def test_dsa_indexer_topk_decode_cells(cell, certifying) -> None:  # noqa: F811
    certifying(dsa_indexer_topk_decode)
    spec = cell.spec
    next_n, batch, width = spec["next_n"], spec["batch"], spec["width"]
    rows = batch * next_n
    sel = _selector(width, spec["enable_verify"])
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    logits = torch.randn((rows, width), dtype=torch.float32, device="cuda", generator=gen)
    kv_lens = torch.randint(
        TOP_K + next_n, width + 1, (batch,), dtype=torch.int32, device="cuda", generator=gen
    )
    out = torch.full((rows, TOP_K), -1, dtype=torch.int32, device="cuda")
    aux_idx = torch.empty((rows, 2048 * 16), dtype=torch.int32, device="cuda")
    aux_val = torch.empty((rows, 2048 * 16), dtype=torch.float32, device="cuda")
    ref = dsa_indexer_topk_decode.reference(
        logits, kv_lens, out, next_n, aux_idx, aux_val, selector=sel
    )
    got = dsa_indexer_topk_decode(logits, kv_lens, out, next_n, aux_idx, aux_val, selector=sel)
    assert got is out
    assert torch.equal(got.sort(dim=-1).values, ref.sort(dim=-1).values)


def test_dsa_indexer_topk_decode_guard() -> None:
    sel = _selector(32768, True)
    logits = torch.zeros((4, 32768), dtype=torch.float32, device="cuda")
    kv_lens = torch.tensor([32769], dtype=torch.int32, device="cuda")
    out = torch.empty((4, TOP_K), dtype=torch.int32, device="cuda")
    aux_idx = torch.empty((4, 2048 * 16), dtype=torch.int32, device="cuda")
    aux_val = torch.empty((4, 2048 * 16), dtype=torch.float32, device="cuda")
    with validating(dsa_indexer_topk_decode), pytest.raises(ValueError, match="seq_lens"):
        dsa_indexer_topk_decode(logits, kv_lens, out, 4, aux_idx, aux_val, selector=sel)


def _assert_topk_set_matches(
    logits: torch.Tensor, kv_lens: torch.Tensor, got: torch.Tensor, ref: torch.Tensor
) -> None:
    rows = logits.shape[0]
    for r in range(rows):
        n_r = max(0, int(kv_lens[r // 4].item()) - 3 + (r % 4))
        valid = min(TOP_K, n_r)
        got_row = got[r]
        ref_row = ref[r]
        if valid < TOP_K:
            assert bool((got_row[valid:] == -1).all()), f"row {r}: tail not -1"
        if valid > 0:
            got_ids = got_row[:valid]
            assert bool(((got_ids >= 0) & (got_ids < n_r)).all()), f"row {r}: index out of range"
            assert got_ids.unique().numel() == valid, f"row {r}: duplicate winner indices"
            got_scores = logits[r, got_ids.long()].sort(descending=True).values
            ref_scores = logits[r, ref_row[:valid].long()].sort(descending=True).values
            assert torch.equal(got_scores, ref_scores), f"row {r}: top-k score set mismatch"


def test_dsa_indexer_topk_decode_gvr_ragged_and_varlen_cg() -> None:
    dev = torch.cuda.current_device()
    width = 32776
    stride = ((width + 255) // 256) * 256
    ws = gvr_workspace(torch.device("cuda", dev))
    sel = build_decode_topk_selector(
        dev,
        width,
        TOP_K,
        use_pdl=True,
        verify_columns=_VERIFY_COLUMNS,
        verify_rows=tuple(range(4, 145, 4)),
        gvr_workspace=ws,
    )
    assert sel.gvr_ragged_compiled is not None
    assert sel.gvr_workspace is ws
    assert sel.verify_compiled is not None

    gen = torch.Generator(device="cuda").manual_seed(2026)
    aux_idx = torch.empty((144, 2048 * 16), dtype=torch.int32, device="cuda")
    aux_val = torch.empty((144, 2048 * 16), dtype=torch.float32, device="cuda")

    # Exercise cluster-radix (rows=8), ragged split-K GVR (rows=16, 64, 128), and varlen GVR (rows=136).
    for rows, kv_list in (
        (8, [4096, 32000]),
        (16, [0, 3, 2048, 32776]),
        (64, [32776] + [4096] * 14 + [1024]),
        (128, [32776, 2049, 2048, 512] + [8192] * 28),
        (136, [32776, 1024] + [6144] * 32),
    ):
        raw = torch.randn((rows, stride), dtype=torch.float32, device="cuda", generator=gen)
        logits = raw[:, :width]
        if rows == 16:
            logits[0, :4] = 0.0
            logits[4, :8] = float("-inf")
            logits[8, :8] = float("inf")
            logits[12, :16] = 1e-40
        kv_lens = torch.tensor(kv_list, dtype=torch.int32, device="cuda")
        out = torch.full((rows, TOP_K), -99, dtype=torch.int32, device="cuda")
        ref = dsa_indexer_topk_decode.reference(
            logits, kv_lens, out, 4, aux_idx[:rows], aux_val[:rows], selector=sel
        )
        with validating(dsa_indexer_topk_decode):
            got = dsa_indexer_topk_decode(
                logits, kv_lens, out, 4, aux_idx[:rows], aux_val[:rows], selector=sel
            )
        assert got is out
        _assert_topk_set_matches(logits, kv_lens, got, ref)
        if rows >= 16:
            assert int(ws.count_nonzero().item()) == 0, f"dirty GVR workspace after rows={rows}"

    # Verify dynamic-kv_lens CUDA graph replay with zero capture allocations on both GVR paths
    # (including rows=140 never executed eagerly before capture to verify selector pre-warming).
    for rows in (64, 140):
        batch = rows // 4
        logits = torch.randn((rows, stride), dtype=torch.float32, device="cuda", generator=gen)[
            :, :width
        ]
        kv_lens = torch.full((batch,), width, dtype=torch.int32, device="cuda")
        out = torch.empty((rows, TOP_K), dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
        alloc_before = torch.cuda.memory_allocated()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            dsa_indexer_topk_decode(
                logits, kv_lens, out, 4, aux_idx[:rows], aux_val[:rows], selector=sel
            )
        assert torch.cuda.memory_allocated() == alloc_before
        for pattern in (
            [width] + [4096] * (batch - 1),
            [1] * batch,
            [28000, 2048, 0] + [12000] * (batch - 3),
        ):
            kv_lens.copy_(torch.tensor(pattern, dtype=torch.int32, device="cuda"))
            g.replay()
            ref = dsa_indexer_topk_decode.reference(
                logits, kv_lens, out, 4, aux_idx[:rows], aux_val[:rows], selector=sel
            )
            _assert_topk_set_matches(logits, kv_lens, out, ref)
            assert int(ws.count_nonzero().item()) == 0

    # Reduced-SM GPUs (e.g., 80-SM MIG B300) must still launch at least num_rows CTAs at rows=128.
    sel_80sm = build_decode_topk_selector(
        dev,
        width,
        TOP_K,
        sm_count=80,
        use_pdl=True,
        verify_columns=_VERIFY_COLUMNS,
        verify_rows=(64, 128),
        gvr_workspace=ws,
    )
    assert sel_80sm.gvr_ragged_compiled is not None
    assert sel_80sm.gvr_ragged_compiled.grid_ctas == 80
    logits_128 = torch.randn((128, stride), dtype=torch.float32, device="cuda", generator=gen)[
        :, :width
    ]
    kv_128 = torch.tensor([32776, 2049, 2048, 512] + [8192] * 28, dtype=torch.int32, device="cuda")
    out_128 = torch.full((128, TOP_K), -99, dtype=torch.int32, device="cuda")
    ref_128 = dsa_indexer_topk_decode.reference(
        logits_128, kv_128, out_128, 4, aux_idx[:128], aux_val[:128], selector=sel_80sm
    )
    dsa_indexer_topk_decode(
        logits_128, kv_128, out_128, 4, aux_idx[:128], aux_val[:128], selector=sel_80sm
    )
    _assert_topk_set_matches(logits_128, kv_128, out_128, ref_128)
    assert int(ws.count_nonzero().item()) == 0

    # Guard check on GVR path.
    bad_kv = torch.full((16,), width + 1, dtype=torch.int32, device="cuda")
    logits = torch.zeros((64, width), dtype=torch.float32, device="cuda")
    out = torch.empty((64, TOP_K), dtype=torch.int32, device="cuda")
    with validating(dsa_indexer_topk_decode), pytest.raises(ValueError, match="seq_lens"):
        dsa_indexer_topk_decode(logits, bad_kv, out, 4, aux_idx[:64], aux_val[:64], selector=sel)
