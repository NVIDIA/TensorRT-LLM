# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP2CTX_GEN_FINALIZE: the TRTLLM-gen NVFP4 runner's unfinalized parts finalized with the shared expert's add
(``modeling._gen_finalize``) against the runner's own finalize followed by shared_output.add_(routed_output), within
BF16 rounding; on the TEP2 CTX expert shard (64 local experts of 128, top-4, INTER 3072) with in-kernel MiniMax2
routing, at decode-to-prefill rows, into a new tensor and (TP2CTX_SP_ADDOUT) into the SP boundary's slot."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

__extra_import_path__ = ["../../.."]
from _validating import assert_within_ulp  # noqa: E402 — needs the path declared above

H, INTER, E, E_LOCAL, TOP_K = 6144, 3072, 128, 64, 4
MINIMAX2_ROUTING = 5
ROUTED_SCALING = 2.0
FC31_INPUT_SCALE = 448.0 * 6.0 / 8.0
FC2_INPUT_SCALE = 448.0 * 6.0 / 24.0

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")


def _rand_e4m3(shape, gen):
    return torch.randint(0x30, 0x40, shape, dtype=torch.uint8, device="cuda", generator=gen).view(
        torch.float8_e4m3fn
    )


@pytest.fixture(scope="module")
def experts():
    from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4TRTLLMGenFusedMoEMethod

    gen = torch.Generator(device="cuda").manual_seed(20261109)
    w31 = torch.randint(
        0, 256, (E_LOCAL, 2 * INTER, H // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    w2 = torch.randint(
        0, 256, (E_LOCAL, H, INTER // 2), dtype=torch.uint8, device="cuda", generator=gen
    )
    module = SimpleNamespace(
        w3_w1_weight=w31,
        w2_weight=w2,
        w3_w1_weight_scale=_rand_e4m3((E_LOCAL, 2 * INTER, H // 16), gen),
        w2_weight_scale=_rand_e4m3((E_LOCAL, H, INTER // 16), gen),
        is_gated_activation=True,
        bias=False,
    )
    NVFP4TRTLLMGenFusedMoEMethod()._shuffle_all_experts(module)
    base = 1.5 / (FC31_INPUT_SCALE * 2.93 * 1.3 * H**0.5)
    fc31_alpha = base * (0.8 + 0.4 * torch.rand(E_LOCAL, device="cuda", generator=gen))
    fc2_alpha = (0.8 + 0.4 * torch.rand(E_LOCAL, device="cuda", generator=gen)) / (
        FC2_INPUT_SCALE * 2.93 * 1.3 * INTER**0.5
    )
    return SimpleNamespace(
        m=module,
        fc31_alpha=fc31_alpha,
        fc2_alpha=fc2_alpha,
        bias=(0.02 * torch.randn(E, device="cuda", generator=gen)).float(),
    )


def _moe(ex, x, logits, do_finalize):
    import tensorrt_llm._torch.custom_ops  # noqa: F401

    m = ex.m
    xq, xsf = torch.ops.trtllm.fp4_quantize(
        x, torch.tensor([FC31_INPUT_SCALE], device="cuda"), 16, False, False
    )
    out = torch.ops.trtllm.fp4_block_scale_moe_runner(
        logits, ex.bias, xq, xsf.view(torch.float8_e4m3fn).flatten(),
        m.w3_w1_weight, m.w3_w1_weight_scale, None, torch.full((E_LOCAL,), 1.702, device="cuda"),
        1.0 / ex.fc31_alpha, 7.0 / ex.fc31_alpha, m.w2_weight, m.w2_weight_scale, None,
        FC2_INPUT_SCALE * ex.fc31_alpha, ex.fc31_alpha, ex.fc2_alpha,
        E, TOP_K, None, None, INTER, 0, E_LOCAL, ROUTED_SCALING, MINIMAX2_ROUTING, do_finalize, 0,
    )  # fmt: skip
    return out


# MV2-EXCEPTION(unit-test): ModelCore configuration test: the TEP2 CTX expert shard's runner parts (their layout and
# MiniMax2 routing) through this target's _gen_finalize, against the runner's own finalize + shared add
@pytest.mark.parametrize(
    "rows,into_slot",
    [(37, False), (2560, False), (16384, False), (448, True), (16384, True)],
    ids=["new-37", "new-2560", "new-16384", "slot-448", "slot-16384"],
)
def test_gen_finalize_against_the_runner(experts, rows, into_slot):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2ctx import (  # noqa: E501
        modeling,
    )

    assert hasattr(family_ops(), "minimax_m31_moe_finalize"), (
        "the family library lacks minimax_m31_moe_finalize"
    )
    gen = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, H, device="cuda", generator=gen).to(torch.bfloat16)
    logits = torch.randn(rows, E, device="cuda", generator=gen).float()
    shared = (0.5 * torch.randn(rows, H, device="cuda", generator=gen)).to(torch.bfloat16)
    finalized = _moe(experts, x, logits, True)
    finalized = finalized[0] if isinstance(finalized, (list, tuple)) else finalized
    parts = _moe(experts, x, logits, False)
    ref = shared.clone().add_(finalized)
    if into_slot:
        slot = torch.empty(rows, H, dtype=torch.bfloat16, device="cuda")
        got = modeling._gen_finalize(rows, parts, shared.clone(), out=slot)
        # The slot kernel ran (a declined slot falls back to the native op's new tensor).
        assert got.data_ptr() == slot.data_ptr()
    else:
        got = modeling._gen_finalize(rows, parts, shared.clone())
    assert got.dtype == torch.bfloat16 and got.shape == (rows, H)
    # Tolerance: element_ulp=4, rms_ulp=0.5 (units of 2^-8 of each row's largest magnitude): both sides sum the top-4
    # weighted BF16 rows in fp32 (exact products), round to BF16, then add the shared row with a second BF16 rounding;
    # a different fp32 order moves each sum by at most 4 * 2^-24 of the row scale, so each rounding by at most one ulp
    # of the element (two units). A misread part (a wrong pair, weight or row) is a whole term.
    assert_within_ulp(got, ref, element_ulp=4.0, rms_ulp=0.5)
