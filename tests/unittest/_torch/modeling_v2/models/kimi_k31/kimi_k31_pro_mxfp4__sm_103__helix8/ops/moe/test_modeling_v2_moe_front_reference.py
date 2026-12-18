# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test (one rank) for the helix8 ``moe_front`` entry's plain-PyTorch ``reference``.

The entry's four-rank kernel is gated against ``reference`` (the tep target's ``test_modeling_v2_moe_front``); this
checks the reference itself against the native op it stands for, ``kimi_k3_noaux_tc_mxfp8_quant``, on the same FP32
router logits and BF16 latent: the same 16 experts per token with the weights of the same sigmoid scores, and the
same MXFP8 bytes and E8M0 scales.
"""

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not (IS_CUTLASS_DSL_AVAILABLE and torch.cuda.is_available()):
    pytest.skip("needs a GPU and the CuTe DSL", allow_module_level=True)
if torch.cuda.get_device_capability()[0] != 10:
    pytest.skip("the native op is SM10x only", allow_module_level=True)

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_mxfp4__sm_103__helix8.ops.moe.moe_front import (  # noqa: E402, E501
    HIDDEN,
    NUM_EXPERTS,
    SHARED_INTERMEDIATE,
    moe_front,
)

LATENT = 3584
SCALE = 2.5


def _operands(rows: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
    down = (torch.randn(LATENT, HIDDEN, device="cuda", generator=gen) * 0.02).to(torch.bfloat16)
    router = (torch.randn(NUM_EXPERTS, HIDDEN, device="cuda", generator=gen) * 0.02).to(
        torch.bfloat16
    )
    bias = (torch.rand(NUM_EXPERTS, device="cuda", generator=gen) - 0.5) * 0.19
    return x, down, router, bias


@pytest.mark.parametrize("rows", [1, 6, 14, 24, 32])
def test_reference_matches_the_native_route_and_quant(rows: int) -> None:
    x, down, router, bias = _operands(rows, seed=100 + rows)
    ids, weights, x_fp8, x_sf, shared = moe_front.reference(
        x, down, router, bias, SCALE, None, 4.0, 25.0
    )
    assert shared is None
    assert ids.dtype == torch.int32 and tuple(ids.shape) == (rows, 16)
    assert weights.dtype == torch.bfloat16 and x_fp8.dtype == torch.float8_e4m3fn
    assert x_sf.dtype == torch.uint8 and tuple(x_sf.shape) == (rows, LATENT // 32)

    # The operands the reference computes for itself: strict FP32 products (TF32 off), so the native op sees the
    # same logits and BF16 latent and any byte difference is the routing or quantization itself.
    with true_fp32_matmul():
        logits = x.float() @ router.float().t()
        latent = (x.float() @ down.float().t()).to(torch.bfloat16)
    n_ids, n_weights, n_fp8, n_sf = torch.ops.trtllm.kimi_k3_noaux_tc_mxfp8_quant(
        logits, bias, latent, SCALE
    )
    n_sf = n_sf.view(torch.uint8).reshape(rows, -1)

    # The routing: the same expert set per token; the weights of each expert agree to a BF16 step.
    order, n_order = ids.argsort(dim=-1), n_ids.argsort(dim=-1)
    assert torch.equal(ids.gather(1, order), n_ids.gather(1, n_order)), "expert sets differ"
    torch.testing.assert_close(
        weights.gather(1, order).float(), n_weights.gather(1, n_order).float(), rtol=1e-2, atol=0
    )
    # The quantization: the same scales and bytes.
    assert torch.equal(x_sf, n_sf), "E8M0 scales differ"
    assert torch.equal(x_fp8.view(torch.uint8), n_fp8.view(torch.uint8)), "MXFP8 bytes differ"


def test_reference_shared_expert_columns() -> None:
    """With the shared gate_up shard the reference also returns the SiTU of its product (BF16 [M, I])."""
    rows, inter = 8, SHARED_INTERMEDIATE // 4
    x, down, router, bias = _operands(rows, seed=7)
    gen = torch.Generator(device="cuda").manual_seed(8)
    shard = (torch.randn(2 * inter, HIDDEN, device="cuda", generator=gen) * 0.02).to(torch.bfloat16)
    *_, shared = moe_front.reference(x, down, router, bias, SCALE, shard, 4.0, 25.0)
    assert shared.dtype == torch.bfloat16 and tuple(shared.shape) == (rows, inter)
    assert torch.isfinite(shared.float()).all()
