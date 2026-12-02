# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for ops/attention/m3_draft_attention_sm107: the Eagle3 drafter layer's attention against its float64
reference, on the runtime's own objects (``_m3_draft_runtime``: the target's hybrid NVFP4 manager with its one-model
Eagle3 draft layer, drafter ``TrtllmAttentionMetadata`` over the manager's FP8 draft view filled by its ``prepare()``,
the drafter's ``TrtllmAttention`` as ``M3Eagle3Draft`` builds it). Earlier rows go into the draft layer's cache through
the in-tree scatter at the slots the manager assigned; the call rotates and appends the step's own.

Shapes: the op's ``CELLS`` at the per-rank heads of the MiniMax-M3 sm_107 tp2 (32 Q / 2 KV) and tp8 (8 / 1) targets;
and, at tp2, the server's paged context FMHA (chunked prefill and speculative draft tokens set
``use_paged_context_fmha``; SM107 serves it through the thop paged-context kernel, no TRTLLM-Gen FMHA there) at
128-token pages: fresh contexts, chunked appends over a cached prefix (page-aligned or not), two contexts in one step
and mixed steps with generation rows beside the context, where the cached prefix's rows must also be left as they were.

Band, in BF16 ulps (2^-8) of each token's [heads x 128] row's largest magnitude (element) and of the relative RMS. The
reference reads the same FP8 cache rows the call attends, so what is left is the FP8 FMHA's own arithmetic: it takes
the rotated Q in E4M3 (rounding the reference's Q to E4M3 takes the RMS gap from ~9 to ~7 ulps) and rounds the softmax
probabilities before the PV product. Measured on GB300 over the cells (max element / RMS), tp2: 13.6 / 8.6 (4 x 4
rows), 9.9 / 7.2 (8 x 1), 20.4 / 7.7 (512 context rows); tp8: 14.8 / 8.7, 13.3 / 7.4, 19.1 / 7.7. The band leaves about
1.5x; a reference shifted by one row is far outside it.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_draft_attention_sm107 import (  # noqa: E501
    m3_draft_attention as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../..", "../..", "."]
from _m3_draft_runtime import check_draft_step  # noqa: E402 — needs the path declared above
from _m3_test_inputs import seed_of  # noqa: E402
from _validating import certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("m3_draft_attention requires a CUDA device", allow_module_level=True)

_ELEMENT_ULP = 30.0
_RMS_ULP = 12.0

#: Cached tokens per request of each cell, by (requests, rows per request); the cell gives the new rows.
_CACHED = {
    (2, 4): (200, 1000),
    (2, 1): (127, 2047),
    (1, None): (0,),
}

#: The paged-context cases at tp2: (name, cached tokens per request, new rows per request, context requests first).
_PAGED = [
    ("fresh_ctx_512", (0,), (512,), 1),
    ("append_1000_unaligned", (1000,), (700,), 1),
    ("append_1024_aligned", (1024,), (300,), 1),
    ("two_ctx_prefix_384", (0, 384), (257, 129), 2),
    ("prefix_ctx_beside_verify", (500, 200, 1000), (200, 4, 4), 1),
    ("fresh_ctx_beside_decode", (0, 200, 1000), (200, 1, 1), 1),
    ("fresh_ctx_beside_verify", (0, 200, 1000), (200, 4, 4), 1),
]


def _cell_case(tp, cell):
    spec = cell.spec
    context = spec.get("context")
    qlens = (context,) if context else (spec["qlen"],) * spec["reqs"]
    cached = _CACHED[spec["reqs"], spec.get("qlen")]
    assert len(cached) == spec["reqs"]
    return (f"tp{tp}-{cell.why[:40]}", tp, cached, qlens, 1 if context else 0, cell.why, False)


#: (id, tp, cached, new rows, context requests, seed text, paged context FMHA).
CASES = [_cell_case(tp, cell) for tp in (2, 8) for cell in op.CELLS] + [
    (f"tp2-paged-{name}", 2, cached, qlens, contexts, name, True)
    for name, cached, qlens, contexts in _PAGED
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_certified_cells(case, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    name, tp, cached, qlens, contexts, seed_text, paged = case
    if paged and get_sm_version() != 107:
        pytest.skip("the SM107 thop paged-context path (no TRTLLM-Gen FMHA)")
    check_draft_step(
        op,
        tp,
        name,
        cached,
        qlens,
        contexts,
        seed_of(seed_text),
        paged=paged,
        element_ulp=_ELEMENT_ULP,
        rms_ulp=_RMS_ULP,
        arm=None if paged else certifying,
    )
