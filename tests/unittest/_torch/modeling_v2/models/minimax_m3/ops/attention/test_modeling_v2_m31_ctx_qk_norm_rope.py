# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m31_ctx_qk_norm_rope entry of the MiniMax-M3.1-Flash sm_107 dep2ctx and tp2ctx targets:
the
in-place bf16 per-head Gemma RMSNorm + partial NeoX RoPE at the attention-DP heads (the main branch's 64 query and 4
KV heads, the index branch's 4 index heads and one index-K head) against the catalog's fp32 reference.

The band is the catalog test's for Gemma-norm cells at prefill token counts (each element within 0.125 + 1.6e-2 of
the reference, relative RMS within one bf16 ulp): the Gemma ``1 + w`` doubles the magnitudes, and the kernel's fast
sincos at positions up to the 16384-token context loses a little phase. V heads are untouched bit for bit.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m31_ctx_qk_norm_rope import (  # noqa: E501
    m31_ctx_qk_norm_rope as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import ULP, certifying  # noqa: E402, F401

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the sm_107 dep2ctx and tp2ctx targets run on SM107 only", allow_module_level=True)

MAX_POSITION = 16384
_NOT_OP_ARGS = ("tokens",)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    heads = spec["num_heads_q"] + spec["num_heads_k"] + spec["num_heads_v"]
    qkv = torch.randn(
        spec["tokens"], heads * spec["head_dim"], generator=g, device="cuda"
    ).bfloat16()
    q_w, k_w = (
        (torch.randn(spec["head_dim"], generator=g, device="cuda") * 0.1).bfloat16()
        for _ in range(2)
    )
    positions = torch.randint(
        0, MAX_POSITION, (spec["tokens"],), generator=g, device="cuda", dtype=torch.int32
    )
    kwargs = {k: v for k, v in spec.items() if k not in _NOT_OP_ARGS}
    kwargs.update(eps=1e-6, q_weight=q_w, k_weight=k_w, position_ids=positions)
    before = qkv.clone()
    certifying(op)
    ref = op.reference(before.clone(), **kwargs)
    out = op(qkv, **kwargs)
    assert out.data_ptr() == qkv.data_ptr(), "the op writes qkv in place and returns it"
    v_start = (spec["num_heads_q"] + spec["num_heads_k"]) * spec["head_dim"]
    assert torch.equal(out[:, v_start:], before[:, v_start:]), "V heads are not touched"
    o, r = out.float(), ref.float()
    torch.testing.assert_close(o, r, rtol=1.6e-2, atol=0.125)
    rel_rms = ((o - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt().clamp_min(1e-9)).item()
    assert rel_rms <= ULP[torch.bfloat16], f"relative RMS {rel_rms:.3e} exceeds 1 ulp"
