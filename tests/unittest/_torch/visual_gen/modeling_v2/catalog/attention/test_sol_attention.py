# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.sol_attention import sol_attention
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.sol_predictor import (
    SOL_BLOCK_SIZE,
    sol_predictor,
)

_SM_SCALE = 0.05
_TAU = 1.25


def _inputs(tokens: int, batch: int):
    """Q/K/V whose routing exercises both the exact and the approximated path.

    Keys carry a per-block centre (a repeating six-value pattern) along the
    all-ones direction, scaled so that approximated blocks keep a real share of
    the softmax mass. Blocks from the second 64-block route group on instead
    carry a centre along an orthogonal direction, and so do the q tiles there:
    those q tiles then score nothing in route group 0 above threshold, so the
    kernel's reload after a route group with no exact block runs.
    """
    shape = (batch, tokens, 2, 128)
    rng = torch.Generator(device="cuda").manual_seed(31)
    block = torch.arange(tokens, device="cuda") // SOL_BLOCK_SIZE
    pattern = torch.tensor([1, -1, 0.5, -0.5, 0.125, -0.125], device="cuda")
    ones = torch.ones(128, device="cuda")
    alternating = ones.clone()
    alternating[1::2] = -1
    tail = (block >= SOL_BLOCK_SIZE)[:, None]
    q_dir = torch.where(tail, alternating, ones)
    k_mean = torch.where(tail, alternating, 0.1 * pattern[block % 6][:, None] * ones)
    q = (q_dir[None, :, None] + torch.randn(shape, device="cuda", generator=rng) / 8).bfloat16()
    k = (k_mean[None, :, None] + torch.randn(shape, device="cuda", generator=rng) / 8).bfloat16()
    v = torch.randn(shape, dtype=q.dtype, device="cuda", generator=rng)
    return q, k, v


def _exact_blocks(q, k, v, thresh_type):
    """The reference route as a [batch, heads, q_tile, kv_block] bool mask."""
    bits, _, _ = sol_predictor.reference(
        q, k, v, tau=_TAU, sm_scale=_SM_SCALE, thresh_type=thresh_type
    )
    blocks = (q.shape[1] + SOL_BLOCK_SIZE - 1) // SOL_BLOCK_SIZE
    unpacked = (bits.long()[..., None] >> torch.arange(32, device=bits.device)) & 1
    return unpacked.flatten(-2)[..., :blocks].bool()


@pytest.mark.parametrize("cell", sol_attention.CELLS, ids=lambda cell: cell.why)
def test_sol_attention(cell):
    if not torch.cuda.is_available():
        pytest.skip("CuTe SOL attention requires CUDA")
    major, minor = torch.cuda.get_device_capability()
    if f"sm_{major}{minor}" not in sol_attention.ARCHS:
        pytest.skip(f"CuTe SOL attention has no kernel for SM{major}{minor}")
    tokens = cell.spec["tokens"]
    q, k, v = _inputs(tokens, cell.spec.get("batch", 1))
    kwargs = dict(tau=_TAU, thresh_type=cell.spec["thresh_type"], sm_scale=_SM_SCALE)
    sol_attention.is_valid(q, k, v, **kwargs)

    # The stimulus must reach the code paths the cell is for; otherwise the
    # comparison below passes without testing them.
    exact = _exact_blocks(q, k, v, cell.spec["thresh_type"])
    token_block = torch.arange(tokens, device="cuda") // SOL_BLOCK_SIZE
    probs = (torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * _SM_SCALE).softmax(-1)
    approximated = ~exact[:, :, token_block][..., token_block]
    approximated_mass = (probs * approximated).sum(-1).mean().item()
    assert approximated_mass > 0.05, (
        f"approximated blocks carry {approximated_mass:.1%} of the mass"
    )
    if exact.shape[-1] > SOL_BLOCK_SIZE:
        assert (~exact[..., :SOL_BLOCK_SIZE].any(-1)).any(), (
            "every q tile has an exact block in route group 0"
        )

    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import sol_attn as provider

    with patch.object(provider, "sol_attn", wraps=provider.sol_attn) as shared:
        actual = sol_attention(q, k, v, **kwargs)
    shared.assert_called_once()
    torch.testing.assert_close(
        actual,
        sol_attention.reference(q, k, v, **kwargs),
        rtol=0.02,
        atol=0.02,
    )
