# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's KDA prefill ops (``ops/ssm/kda_prefill_conv``, ``ops/ssm/kda_prefill``) at this ModelCore's
configuration on sm_107: 96 heads, the [q | k | v | g] GEMM rows as the convolution source, the beta columns of the
[f_a | b] GEMM, V2-padded conv and FP32 state pools, mixed fresh and continuing requests and the packed-prefill
schedule of ``KdaMetadata``. Both ops are compared with their references. The family tests drive the ops' own cells
on sm_100 / sm_103."""

import math
import zlib
from itertools import accumulate

import pytest
import torch

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.ssm.kda_prefill import (  # noqa: E402
    kda_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.ssm.kda_prefill_conv import (  # noqa: E402
    kda_prefill_conv,
)

__extra_import_path__ = ["../../../.."]
from _validating import validating  # noqa: E402

H, D = 96, 128
DIM = H * D
BFA = 224
LOWER_BOUND = -5.0
SLOT_PAD = 64


def _driven_here() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(not _driven_here(), reason="the ModelCore runs on sm_107")

CASES = {
    "decode-sized chunks of fresh and continuing requests": (
        (1, 17, 64, 5),
        (True, False, True, False),
    ),
    "one 2048-token continuation": ((2048,), (False,)),
    "a long fresh prompt beside a short continuation": ((1000, 33), (True, False)),
}


def _relative_max(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).abs().max() / expected.float().abs().max()).item()


@pytest.mark.parametrize("case", list(CASES))
@torch.no_grad()
def test_prefill_at_dep16_shapes(case: str) -> None:
    seq_lens, fresh = CASES[case]
    gen = torch.Generator(device="cuda").manual_seed(zlib.crc32(case.encode()) % 2**31)
    tokens, n = sum(seq_lens), len(seq_lens)

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen, device="cuda") * scale).to(dtype)

    slots_total = n + 3
    slots = torch.randperm(slots_total, generator=gen, device="cuda")[:n].to(torch.int32)
    has_init = torch.tensor([not f for f in fresh], device="cuda")
    starts = torch.tensor([0, *accumulate(seq_lens)], dtype=torch.int32, device="cuda")
    qkvg = randn(tokens, 4 * DIM)
    weight = randn(3 * DIM, 4, scale=0.4)
    conv_rows = torch.zeros(
        slots_total, 3 * DIM * 3 + SLOT_PAD, dtype=torch.bfloat16, device="cuda"
    )
    conv = conv_rows[:, : 3 * DIM * 3].view(slots_total, 3 * DIM, 3)
    conv.copy_(randn(slots_total, 3 * DIM, 3))

    conv_ref = conv.clone()
    with validating(kda_prefill_conv):
        q, k, v = kda_prefill_conv(qkvg, weight, conv, starts, slots, has_init, max(seq_lens))
    q_ref, k_ref, v_ref = kda_prefill_conv.reference(
        qkvg, weight, conv_ref, starts, slots, has_init, max(seq_lens)
    )
    for got, ref in ((q, q_ref), (k, k_ref), (v, v_ref)):
        assert _relative_max(got, ref) < 1.5e-2
    assert torch.equal(conv, conv_ref)

    bfa = randn(tokens, BFA)
    g = randn(tokens, DIM)
    state_rows = torch.zeros(slots_total, H * D * D + SLOT_PAD, device="cuda")
    state = state_rows[:, : H * D * D].view(slots_total, H, D, D)
    state.copy_(torch.randn(slots_total, H, D, D, generator=gen, device="cuda") * 0.05)
    state[slots[torch.tensor(fresh, device="cuda")].long()] = 0
    A_log = torch.log(torch.empty(H, device="cuda").uniform_(1, 16, generator=gen))
    dt_bias = torch.empty(DIM, device="cuda").uniform_(
        math.log(1e-3), math.log(1e-1), generator=gen
    )
    order = sorted(range(n), key=lambda i: (-seq_lens[i], i))
    chunks = list(accumulate(((length + 15) // 16 for length in seq_lens), initial=0))
    args = (
        q,
        k,
        v,
        g.view(1, tokens, H, D),
        bfa[:, D:BFA].unsqueeze(0),
        None,
        slots,
        starts.long(),
        A_log,
        dt_bias,
        D**-0.5,
        LOWER_BOUND,
        "bt16",
        max(seq_lens),
        torch.tensor(order, dtype=torch.int32, device="cuda"),
        torch.tensor(chunks, dtype=torch.int32, device="cuda"),
    )
    state_ref = state.clone()
    with validating(kda_prefill):
        o = kda_prefill(*args[:5], state, *args[6:])
    o_ref = kda_prefill.reference(*args[:5], state_ref, *args[6:])
    # The family entry's bands: BF16 tensor-core products in 16-token chunks against the FP32 recurrence.
    assert _relative_max(o, o_ref) < 2e-2
    assert _relative_max(state, state_ref) < 1e-2
