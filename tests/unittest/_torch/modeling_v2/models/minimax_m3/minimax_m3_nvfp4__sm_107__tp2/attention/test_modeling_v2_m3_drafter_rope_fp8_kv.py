# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test (SM 10.7) for minimax_m3_sm107tp2_drafter_rope_fp8_kv, the TP2 drafter layer's one-launch generation
preprocess, at the rope mode the target pins: its E4M3 query and every byte it writes into the paged cache, compared
after dequantization with the reference this test builds, the in-tree ``thop.trtllm_gen_generation_preprocess``
followed by the torch E4M3 cast of its BF16 query, within one E4M3 code (the family's
``_m3_drafter_rope_fp8_kv_cases`` builds the cases). The one-request multi-token pass, which the target runs through
this kernel (``drafter.ROPE_ONE_REQUEST_MULTI``), is compared with the guarded preprocess the same way.

The kernel has no op wrapper (``m3_drafter_attn`` calls it directly), so it has no ``CELLS`` or ``reference`` of its
own; the cases are the family helper's.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2 import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops import (  # noqa: E501
    m3_drafter_attn as drafter,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops import (  # noqa: E501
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
if not has_op("minimax_m3_sm107tp2_drafter_rope_fp8_kv"):
    pytest.skip("minimax_m3_sm107tp2_drafter_rope_fp8_kv is not built", allow_module_level=True)

_TARGET = RopeTarget(
    drafter=drafter,
    fullctx=fullctx,
    recipes=modeling.FULLCTX_DECODE_RECIPES,
    rope_mode=modeling.DRAFTER_ROPE_MODE,
    kernel="minimax_m3_sm107tp2_drafter_rope_fp8_kv",
    one_request_multi=drafter.ROPE_ONE_REQUEST_MULTI,
)


def _check(q, q_ref, pool, pool_ref, start, what) -> None:
    """The query, and the cache bytes either side wrote, within one E4M3 code; every other cache byte untouched."""
    # Tolerance: atol=2**-9, rtol=2**-3 (one E4M3 code: 2**-3 of the value for normals, 2**-9 the smallest subnormal
    # step), compared after dequantization. The kernel and the reference rotate the same BF16 inputs with the same
    # fp32 cos / sin rows; x1 * cos - x2 * sin is summed with or without a fused multiply-add, which moves the fp32
    # result by at most one rounding of the larger product (2**-24 relative to it); that moves the BF16 rounding by at
    # most one ulp and the E4M3 rounding after it by at most one code. The unrotated columns and V are the same cast on
    # both sides; both saturate at 448. A wrong rotation pair, position or slot is many codes.
    assert_close_to_reference(
        q.float(), q_ref.float(), atol=2**-9, rtol=2**-3, what=f"{what} q", equal_nan=True
    )
    ours, ref, before = (t.contiguous().view(torch.uint8) for t in (pool, pool_ref, start))
    written = (ours != before) | (ref != before)
    assert_close_to_reference(
        ours[written].view(torch.float8_e4m3fn).float(),
        ref[written].view(torch.float8_e4m3fn).float(),
        atol=2**-9,
        rtol=2**-3,
        what=f"{what} cache",
        equal_nan=True,
    )


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_the_pinned_rope_mode_matches_the_preprocess(case) -> None:
    """The kernel at the target's pinned rope mode against the in-tree preprocess + cast, within one E4M3 code."""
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
    _check(q, q_ref, pool, pool_ref, start, case_id(case))


def test_one_request_multi_token_matches_the_guarded_preprocess() -> None:
    """The drafter's first pass at one request (several tokens): the in-tree preprocess places those rows by a
    workspace token map it does not build for one request, which the token-map guard (ops/m3_tokmap_guard) writes right
    before the call. After POISONING the map with a two-request call, the kernel is held to the guarded preprocess +
    cast; ``drafter.ROPE_ONE_REQUEST_MULTI`` rests on this."""
    if not _TARGET.one_request_multi:
        pytest.skip("this target keeps the guarded preprocess for one-request multi-token passes")
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import (  # noqa: E501
        m3_tokmap_guard as guard,
    )

    guard.install(torch.device("cuda"), 64, lambda rows: None)
    mpc = torch.cuda.get_device_properties(0).multi_processor_count
    for kv in (130, 8191, 131073, 165521):
        poison, _ = _case(_TARGET, 4, [131072, 4000], 128, True, seed=11)
        _preprocess(poison, mpc)
        params, pool = _case(_TARGET, 4, [kv], 128, True, seed=5)
        start = pool.clone()
        q_ref = _preprocess(params, mpc)
        torch.cuda.synchronize()
        pool_ref = pool.clone()
        pool.copy_(start)
        q = _op(_TARGET, params, pool, _TARGET.rope_mode)
        torch.cuda.synchronize()
        _check(q, q_ref, pool, pool_ref, start, f"one request, kv {kv}")
