# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the drafter boundary push (modeling.M3Eagle3Draft.arm_push) on one rank: the gemm/m3_draft_lowm entry
with ``ar``, as modeling calls it (the push variants of the shared split-K copy, kernels/gemm/m3_lowm_splitk, and of
the direct copy, ops/m3_lowm_direct), writes its output within the entry's band of its fp64 reference and stores
exactly the boundary all-reduce's canonical exchange words of that output: word (t, column pair) = bf16 lo | bf16 hi
<< 16 with -0.0 halves as +0.0, at parity * maxt * world * H / 2 + (t * world + rank) * H / 2 + column / 2, the parity
being the (t, column / (H / 8)) flag's low bit; every other word stays untouched. Both parities, at each certified
cell of the entry that a push serves (the 1-row direct and 4-row split-K o_proj / down)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.gemm.m3_draft_lowm import (  # noqa: E501
    m3_draft_lowm as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.gemm.m3_draft_lowm import (  # noqa: E501
    tactic_for,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import assert_within_ulp, certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("the push variants require a CUDA device", allow_module_level=True)

H, MAXT, EMPTY = 6144, 16, -2147483648


def _pushes(cell) -> bool:
    """The boundary linears (output width H, not the fc) on split-K or an even direct width: the calls arm_push arms."""
    (n, k), m = cell.spec["nk"], cell.spec["m"]
    kind, tactic = tactic_for(n, k, m)
    return n == H and k != 18432 and (kind == "s" or tactic[1] % 2 == 0)


PUSH_CELLS = [c for c in op.CELLS if _pushes(c)]


def _expected_words(y: torch.Tensor, flags: torch.Tensor, world: int, rank: int) -> torch.Tensor:
    m = y.shape[0]
    half = MAXT * world * (H // 2)
    ws = torch.full((2 * half,), EMPTY, dtype=torch.int32, device="cuda")
    h16 = y.contiguous().view(torch.int16)
    h16 = torch.where(h16 == -32768, torch.zeros_like(h16), h16)
    words = h16.view(torch.int32).view(m, H // 2)
    for t in range(m):
        for c in range(8):
            par = int(flags[t * 8 + c].item()) & 1
            lo = par * half + (t * world + rank) * (H // 2) + c * (H // 16)
            ws[lo : lo + H // 16] = words[t, c * (H // 16) : (c + 1) * (H // 16)]
    return ws


# Tolerance (output): element_ulp=2 (BF16 ulps of the row's largest magnitude), rms_ulp=0.1, the entry's band
# (_m3_draft_lowm_cases): kernel and reference multiply the same BF16 operands (exact in fp32); the kernel sums in fp32
# (the direct kernel one dot product in K order, the split-K kernel tensor-core blocks and then its partials), the
# reference in fp64, and both round once to BF16. The fp32 order difference, about sqrt(K) * 2^-24 of the O(1) partial
# sums (~6e-6 at K = 9216), is far below half a BF16 ulp, so the roundings differ by at most one ulp of the element --
# up to two units of the row scale in the row maximum's binade -- on a few in ten thousand elements (0.1 ulp RMS).
# Tolerance (exchange words): exact; the push does no floating point arithmetic on them: it packs the op's own BF16
# output into int32 words (-0.0 halves as +0.0) and stores them at the flag parity's offset.
@pytest.mark.parametrize("parity", [0, 1])
@pytest.mark.parametrize("cell", PUSH_CELLS, ids=[c.why[:44] for c in PUSH_CELLS])
def test_push_words_and_output(cell, parity, certifying) -> None:  # noqa: F811
    (n, k), m = cell.spec["nk"], cell.spec["m"]
    kind, tactic = tactic_for(n, k, m)
    world, rank = 2, 1
    g = torch.Generator(device="cuda").manual_seed(k + m + parity)
    x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    x[0, :8] = 0.0
    # Zero and signed-zero weight rows give zero outputs, which exercise the -0 canonicalization of the words.
    w = (torch.randn(H, k, generator=g, device="cuda") / k**0.5).to(torch.bfloat16)
    w[:4] = 0.0
    w[4:8] = -0.0
    flags = (
        torch.randint(0, 7, (MAXT * 8,), generator=g, device="cuda", dtype=torch.int32) * 2 + parity
    )
    ws = torch.full((2 * MAXT * world * (H // 2),), EMPTY, dtype=torch.int32, device="cuda")
    out = torch.full((m, H), float("nan"), dtype=torch.bfloat16, device="cuda")
    ar = (ws.data_ptr(), flags.data_ptr(), rank, world, MAXT)
    args = (
        x,
        w,
        out,
        kind,
        tactic,
        True,
        True,
        ar,
    )  # use_pdl, own_splitk, ar: as modeling calls the entry
    certifying(op)
    assert op(*args) is out
    torch.cuda.synchronize()
    assert_within_ulp(out, op.reference(*args), element_ulp=2.0, rms_ulp=0.1)
    assert torch.equal(ws, _expected_words(out, flags, world, rank)), "exchange words"
