# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One copy kernel for the substep layout that GDP prefill hands to the recurrence.

GDP applies `m` Householder updates per token, and `gdp_recurrent` reads them as `m`
consecutive substeps. Substep `j` of token `t` reads key `k[t, j]`, value `v[t, j]` and gate
weight `beta[t, j]`. The first substep reads the token's log decay and the later ones a zero
log gate, which keeps the state. The last substep reads the token's query and the earlier ones
a zero query, whose outputs the caller drops. `gdp._prefill` builds this layout with
PyTorch operations; this op builds it in one launch.
"""

from __future__ import annotations

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.ssm.gdp_pack import pack_prefill
from ..spans import one_device, plain_bits

#: The GDP geometry of the checkpoint: three Householder updates per token, 128-wide keys and
#: 64-wide values. A rank holds 5 heads under 8-way tensor parallelism, 10 under 4-way tensor
#: parallelism and all 40 under attention data parallelism.
_CHECKPOINT = dict(m=3, dk=128, dv=64)
#: The heads of a rank: all 40 of the checkpoint under attention data parallelism.
MAX_HEADS = 40
#: The tokens of a step: `max_num_tokens` 8192, four times.
MAX_TOKENS = 32768
#: Elements between two tokens of an input: the convolved GDP projection that `gdp_mixer`
#: splits, 28160 wide at 40 heads, is far below it.
MAX_TOKEN_STRIDE = 2**20


class GdpPack(OpWrapper):
    """Return `(q, k, v, g, beta)` as `gdp_recurrent` reads them, each with `tokens * m` rows in
    `(token, substep)` order: `q[t * m + m - 1] = q[t]`, `g[t * m] = log_decay[t]`, zero for the
    other rows of `q` and `g`, `k[t * m + j] = k[t, j]`, `v[t * m + j] = v[t, j]` and
    `beta[t * m + j] = beta[t, j]` in FP32.

    BF16 `q` `[tokens, heads, dk]`, `k` `[tokens, m, heads, dk]`, `v` `[tokens, m, heads, dv]`
    and `beta` `[tokens, m, heads]`, and FP32 `log_decay` `[tokens, heads]`. Each may have any
    token stride, as the column split of the GDP projection gives them, with the rest of a token
    packed; when a step holds more than one token, the token strides are at most
    `MAX_TOKEN_STRIDE`. The results are new contiguous tensors in the dtypes of the inputs,
    except `beta`, which is FP32.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS = (
        Cell(
            why="one 2048-token prompt on a rank of 8-way tensor parallelism",
            spec=dict(lengths=(2048,), heads=5, resumed=(False,), **_CHECKPOINT),
        ),
        Cell(
            why="prompts of 1, 3, 63, 64, 65 and 195 tokens on a rank of 4-way tensor parallelism",
            spec=dict(
                lengths=(1, 3, 63, 64, 65, 195), heads=10, resumed=(False,) * 6, **_CHECKPOINT
            ),
        ),
        Cell(
            why="attention data parallelism keeps all 40 heads; a 2048-token and a 1-token prompt",
            spec=dict(lengths=(2048, 1), heads=40, resumed=(False, False), **_CHECKPOINT),
        ),
        Cell(
            why="the middle chunk of a chunked prefill resumes its slot beside a new prompt",
            spec=dict(lengths=(64, 65), heads=10, resumed=(True, False), **_CHECKPOINT),
        ),
        Cell(
            why="a one-token chunk of a resumed request, whose keys are one span of the projection",
            spec=dict(lengths=(1,), heads=40, resumed=(True,), **_CHECKPOINT),
        ),
    )

    note = """
    The kernel only moves values: each element is loaded and stored unchanged, and the zeros
    are +0.0, as `new_zeros` writes them. The one conversion, BF16 `beta` to FP32, is
    exact. The results are therefore bitwise equal to `reference`, and so is everything the
    recurrence computes from them. The layout does not depend on the state, the slots or the
    sequence bounds; the cells name them for the bit-identity test of `gdp._prefill`. The op
    allocates its results on the current stream, launches one program per token and reads
    nothing back to the host, so it can run under CUDA graph capture once a call outside the
    capture has compiled it.

    `is_valid` admits the deployment domain: the checkpoint's three updates of 128-wide keys and
    64-wide values a token, 1 to `MAX_HEADS` heads and at most `MAX_TOKENS` tokens. A program
    then copies at most 15360 key and 7680 value elements of a token, in at most 15 static
    steps of 1024 columns, with 32-bit column offsets below 2**14.
    """

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens, heads, dk = q.shape
        m, dv = v.shape[1], v.shape[-1]
        queries = q.new_empty(tokens * m, heads, dk)
        keys = k.new_empty(tokens * m, heads, dk)
        values = v.new_empty(tokens * m, heads, dv)
        gates = log_decay.new_empty(tokens * m, heads)
        betas = beta.new_empty(tokens * m, heads, dtype=torch.float32)
        pack_prefill[(tokens,)](
            q,
            k,
            v,
            log_decay,
            beta,
            queries,
            keys,
            values,
            gates,
            betas,
            q.stride(0),
            k.stride(0),
            v.stride(0),
            log_decay.stride(0),
            beta.stride(0),
            M=m,
            H=heads,
            DK=dk,
            DV=dv,
            BLOCK=1024,
            H_BLOCK=triton.next_power_of_2(heads),
            MH_BLOCK=triton.next_power_of_2(m * heads),
            num_warps=4,
        )
        return queries, keys, values, gates, betas

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The layout by indexing, in new contiguous tensors that share no byte with an input,
        as the op returns them."""
        tokens, heads, dk = q.shape
        m = v.shape[1]
        queries = q.new_zeros(tokens, m, heads, dk)
        queries[:, -1] = q
        gates = log_decay.new_zeros(tokens, m, heads)
        gates[:, 0] = log_decay
        return (
            queries.flatten(0, 1),
            k.flatten(0, 1).clone(memory_format=torch.contiguous_format),
            v.flatten(0, 1).clone(memory_format=torch.contiguous_format),
            gates.flatten(0, 1),
            beta.flatten(0, 1).to(torch.float32, copy=True),
        )

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
    ) -> None:
        tokens, heads, dk = q.shape
        m = v.shape[1]
        assert plain_bits(q, k, v, log_decay, beta), (
            "the kernel copies the stored bits: no negated or conjugated view"
        )
        assert (
            k.shape == (tokens, m, heads, dk)
            and v.dim() == 4
            and v.shape[:3] == (tokens, m, heads)
            and log_decay.shape == (tokens, heads)
            and beta.shape == (tokens, m, heads)
        ), "each token brings one query, m keys, values and gate weights, and one log decay"
        checkpoint = (_CHECKPOINT["m"], _CHECKPOINT["dk"], _CHECKPOINT["dv"])
        assert (m, dk, v.shape[-1]) == checkpoint and 1 <= heads <= MAX_HEADS, (
            "the op is certified on 1 to 40 heads of three 128-wide keys and 64-wide values"
        )
        assert tokens <= MAX_TOKENS, "a step holds at most 32768 tokens"
        assert (
            q.dtype == k.dtype == v.dtype == beta.dtype == torch.bfloat16
            and log_decay.dtype == torch.float32
        ), "the op takes BF16 queries, keys, values and gate weights, and FP32 log decays"
        inputs = (q, k, v, log_decay, beta)
        assert tokens <= 1 or all(x.stride(0) <= MAX_TOKEN_STRIDE for x in inputs), (
            "the token strides are at most 2**20 elements"
        )
        assert tokens == 0 or all(x[0].is_contiguous() for x in inputs), (
            "the kernel copies the rest of a token as one span"
        )
        assert one_device(*inputs), "the kernel reads every tensor on one device"


gdp_pack = GdpPack()
