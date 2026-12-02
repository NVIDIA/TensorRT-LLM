# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the uGPU target head (ops/gemm/m3_ugpu_head): the per-die split GEMM over the die-placed copy of the
head shard is within the tolerance below of its reference at the certified row counts, the placed copy is the head
weight exactly and leaves the module's weight unchanged; an in-place change of the weight makes the copy stale."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.gemm import (  # noqa: E501
    m3_ugpu_head as op,
)
from tensorrt_llm._torch.modules.linear import Linear

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("the uGPU head requires a CUDA device", allow_module_level=True)


def _locality():
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.m3_locality import (  # noqa: E501
        LocalityMap,
    )

    try:
        return LocalityMap.get(torch.cuda.current_device())
    except RuntimeError as err:  # one locality domain (not a two-die GPU)
        pytest.skip(f"no two locality domains: {err}")


@pytest.fixture(scope="module")
def placed():
    lm = _locality()
    head = Linear(op.HIDDEN, op.TARGET_SHARD, bias=False, dtype=torch.bfloat16)
    head.to("cuda")
    g = torch.Generator(device="cuda").manual_seed(20261015)
    with torch.no_grad():
        head.weight.copy_(
            (0.02 * torch.randn(op.TARGET_SHARD, op.HIDDEN, generator=g, device="cuda")).to(
                torch.bfloat16
            )
        )
    before = head.weight.detach().clone()
    x = torch.randn(16, op.HIDDEN, generator=g, device="cuda").to(torch.bfloat16)
    ugpu = op.prepare_head(head)
    assert ugpu is not None and ugpu.source is head.weight and op.current(ugpu, head.weight)
    return lm, head, ugpu, before, x


@pytest.mark.parametrize(
    "cell", op.m3_ugpu_head.CELLS, ids=[c.why[:44] for c in op.m3_ugpu_head.CELLS]
)
def test_certified_cells(placed, cell) -> None:
    m = cell.spec["m"]
    _, head, ugpu, before, x = placed
    # Tolerance: exact; placement does no floating point arithmetic (it copies the head rows into die-placed pages),
    # and the module's own weight is not touched.
    assert torch.equal(ugpu.weight, before)
    assert torch.equal(head.weight, before)
    got = op.m3_ugpu_head(x[:m], ugpu)
    torch.cuda.synchronize()
    # Tolerance: atol=2**-7, rtol=2**-7. The op and its reference are cuBLAS BF16 GEMMs over the same weight rows and
    # inputs, each accumulating in fp32 and rounding once to bf16; the half-N calls may pick another kernel than the
    # full-N call, so the fp32 sums can differ in order. With x ~ N(0, 1), w ~ 0.02 N(0, 1) and K = 6144 the outputs
    # are ~1.6 (row max ~8), so each fp32 add rounds by at most 2**-24 * 8: the two sums differ by ~sqrt(K) * 2**-24 * 8
    # ~ 4e-5 for independent roundings and by at most 2 * K * 2**-24 * 8 ~ 6e-3 < atol 2**-7 if every rounding of both
    # sides went the same way (atol also covers outputs that cancel toward zero). rtol 2**-7: that fp32 difference moves
    # the final bf16 rounding by at most one ulp, at most 2**-7 relative. A wrong or misplaced half is O(1) off.
    assert_close_to_reference(
        got, op.m3_ugpu_head.reference(x[:m], ugpu), atol=2**-7, rtol=2**-7, what="logits"
    )


def test_an_in_place_weight_change_makes_the_copy_stale(placed) -> None:
    _, head, ugpu, _, _ = placed
    assert op.current(ugpu, head.weight)
    with torch.no_grad():
        head.weight.add_(0)  # an in-place write bumps the version counter
    assert not op.current(ugpu, head.weight)
