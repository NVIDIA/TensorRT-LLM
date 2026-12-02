# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test (SM 10.7) for minimax_m3_sm107tp8_drafter_rope_fp8_kv, the TP8 drafter layer's one-launch generation
preprocess, at the rope mode the target pins: within one E4M3 code of the reference, the in-tree
``thop.trtllm_gen_generation_preprocess`` followed by the torch E4M3 cast of its BF16 query, on the query and on the
whole paged cache (the family's ``_m3_drafter_rope_fp8_kv_cases`` builds the cases).
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8 import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops import (  # noqa: E501
    m3_drafter_attn as drafter,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops import (  # noqa: E501
    m3_fullctx_decode as fullctx,
)

__extra_import_path__ = [
    "../../ops/attention",
    "~/tests/unittest/_torch/modeling_v2/models/minimax_m3",
]
from _m3_drafter_rope_fp8_kv_cases import (  # noqa: E402 — needs the path declared above
    CASES,
    RopeTarget,
    _case,
    _op,
    _preprocess,
    case_id,
)
from _m3_tolerance import assert_close_to_reference  # noqa: E402

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import has_op

if not torch.cuda.is_available():
    pytest.skip("the drafter preprocess op requires a CUDA device", allow_module_level=True)
if not has_op("minimax_m3_sm107tp8_drafter_rope_fp8_kv"):
    pytest.skip("minimax_m3_sm107tp8_drafter_rope_fp8_kv is not built", allow_module_level=True)

_TARGET = RopeTarget(
    drafter=drafter,
    fullctx=fullctx,
    recipes=modeling.FULLCTX_DECODE_RECIPES,
    rope_mode=modeling.DRAFTER_ROPE_MODE,
    kernel="minimax_m3_sm107tp8_drafter_rope_fp8_kv",
)


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_the_pinned_rope_mode_matches_the_preprocess(case) -> None:
    qlen, kv_lens, rotary, multi = case
    kv_lens = [max(n, qlen) for n in kv_lens]
    mpc = torch.cuda.get_device_properties(0).multi_processor_count
    params, pool = _case(_TARGET, qlen, kv_lens, rotary, multi, seed=7)
    start = pool.clone()
    q_ref = _preprocess(params, mpc)
    torch.cuda.synchronize()
    pool_ref = pool.clone()
    pool.copy_(start)
    q = _op(_TARGET, params, pool, _TARGET.rope_mode)
    torch.cuda.synchronize()
    # Tolerance: atol=2**-9, rtol=2**-3 (one E4M3 code): both rotate in fp32 and round once to E4M3 (the query via
    # BF16); the kernel's rope mode may sum the two products in another order or fused, which moves the fp32 result
    # by at most one fp32 rounding of |cos * x| (inputs <= ~510, |cos| <= ~5: under 2**-11 absolute, below the
    # E4M3 subnormal step 2**-9) and so the E4M3 rounding by at most one code (3 mantissa bits: 2**-3 of the
    # value). V and the untouched cache bytes are copies (exact, inside the band). Both casts saturate at 448. A
    # wrong slot, head or rotary width moves many codes.
    assert_close_to_reference(q.float(), q_ref.float(), atol=2**-9, rtol=2**-3, what="query")
    assert_close_to_reference(pool.float(), pool_ref.float(), atol=2**-9, rtol=2**-3, what="cache")
