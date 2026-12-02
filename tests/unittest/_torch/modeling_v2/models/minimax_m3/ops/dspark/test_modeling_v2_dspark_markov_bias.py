# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`ops/dspark/dspark_markov_bias` (TAILBK_SPEC S4L): its two launches around the bias GEMM (the prev-embedding
gather and the fp32 widen + add) against the in-tree batched biased-logits lines (prevs cat / casts,
markov_prev_embeddings, F.linear, fp32 widen + add), on the M3.1 TP8 shard (25008 columns, rank 256), K = 3 / 7,
batches 1..8, with out-of-vocab anchors (-1, V, a large id) and extreme logits; and the widen + add on contiguous and
padded-row logits."""

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.dspark import dspark_markov_bias as mb
from tensorrt_llm._torch.models.modeling_speculative import dspark_markov_step_bias
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="modeling_v2_dspark_markov_bias runs on sm_107 (Rubin) only",
)

V = 200064
R = 256
N = 25008


def _weights(seed=7):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w1 = (torch.randn(V, R, device="cuda", generator=g) * 0.05).bfloat16()
    w2 = (torch.randn(N, R, device="cuda", generator=g) * 0.05).bfloat16()
    return w1, w2


def _case(seed, B, K, kind="random"):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = (torch.randn(B, K, N, device="cuda", generator=g) * 4).bfloat16()
    if kind == "extremes":
        pool = torch.tensor([3.0e38, -3.0e38, 2.0**-133, -(2.0**-133), 0.0, -0.0, float("-inf"), 1.0],
                            device="cuda")  # fmt: skip
        logits = pool[
            torch.randint(0, pool.numel(), logits.shape, device="cuda", generator=g)
        ].bfloat16()
    first_prev = torch.randint(0, V, (B,), device="cuda", generator=g)
    tokens = torch.randint(0, V, (B, K), device="cuda", generator=g, dtype=torch.int32)
    if kind == "oov":
        first_prev[0] = -1
        if B > 1:
            first_prev[1] = V
        tokens[0, 0] = -1
        tokens[-1, K - 2] = V + 12345
    return logits, first_prev, tokens


def _reference(logits, first_prev, tokens, w1, w2):
    """The in-tree batched form (tp targets' _biased_shard_logits, fp32 + batched)."""
    shard = logits.float()
    B, K, n = shard.shape
    prevs = torch.cat([first_prev.view(B, 1), tokens[:, : K - 1].long()], dim=1)
    bias = dspark_markov_step_bias(prevs.reshape(-1), w1, w2).view(B, K, n)
    return shard + bias.to(shard.dtype)


def _fused(logits, first_prev, tokens, w1, w2, strided_by=None):
    B, K, n = logits.shape
    bias = F.linear(mb.prev_embeddings(first_prev, tokens, w1), w2)
    return mb.widen_add(logits, bias.view(B, K, n), strided_by=strided_by)


# Tolerance: atol=0, rtol=2**-23 (one fp32 ulp of the sum). The gather copies w1 rows (or a zero row) without
# arithmetic, so the bias GEMM gets the same operands as the in-tree lines' F.linear and returns the same bf16 bias;
# the only arithmetic left is logit.float() + bias.float(), which kernel and reference each round once to fp32, so a
# different rounding moves the sum by at most one ulp. A wrong gather row or a dropped bias is far outside this.
_ATOL, _RTOL = 0.0, 2.0**-23


@pytest.mark.parametrize("K", [3, 7])
@pytest.mark.parametrize("B", [1, 8])
@pytest.mark.parametrize("kind", ["random", "oov", "extremes"])
def test_bitwise_in_tree(B, K, kind):
    w1, w2 = _weights()
    for seed in range(3):
        logits, first_prev, tokens = _case(100 * seed + B * 10 + K, B, K, kind)
        assert mb.supports(logits, first_prev, tokens, w1)
        got = _fused(logits, first_prev, tokens, w1, w2)
        want = _reference(logits, first_prev, tokens, w1, w2)
        assert got.dtype == want.dtype == torch.float32
        assert_close_to_reference(got, want, atol=_ATOL, rtol=_RTOL, what=f"{kind} seed {seed}")


@pytest.mark.parametrize("n", [25008, 25004, 25001, 7])
def test_widen_add_vector_paths(n):
    """The widen + add at N % 8 == 0, N % 4 == 0 and odd N against torch's widen + add (tolerance above), on contiguous
    and armed padded rows (row stride N + 4 / N + 1)."""
    g = torch.Generator(device="cuda").manual_seed(n)
    B, K = 2, 7
    logits = (torch.randn(B, K, n, device="cuda", generator=g) * 4).bfloat16()
    bias = (torch.randn(B, K, n, device="cuda", generator=g) * 4).bfloat16()
    want = logits.float() + bias.float()
    assert_close_to_reference(
        mb.widen_add(logits, bias), want, atol=_ATOL, rtol=_RTOL, what=f"N {n}"
    )
    for pad in (4, 1):
        buf = torch.full((B * K, n + pad), float("nan"), dtype=torch.bfloat16, device="cuda")
        buf[:, :n].copy_(logits.view(B * K, n))
        view = buf[:, :n].view(B, K, n)
        got = mb.widen_add(view, bias, strided_by="a test target")
        assert_close_to_reference(got, want, atol=_ATOL, rtol=_RTOL, what=f"N {n} pad {pad}")
