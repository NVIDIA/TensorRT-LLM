# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""S9BVR: the standalone DSpark drafter's row-parallel all-reduce (each drafter layer's o_proj and MLP down
projection) on the MiniMax-M3.1-Flash tp2 and tp4 ModelCores: the one-shot all-reduce up to ``MAX_ONESHOT_ROWS`` rows,
the linear's own AUTO all-reduce above.

On these targets AUTO resolves to NCCL at every row count (the AR tuner's profiling of the custom tactics fails:
"Total failed profiling tactics: 14"), so the decode-step drafter all-reduces ran as the NCCL ring. SM107 TP4
[rows, 6144] BF16, a graph of 10 calls: 4 rows 16.46 -> 5.64 us per call, 32 rows 16.66 -> 6.46. Wider calls (the
drafter's context passes) keep AUTO. Never the two-shot all-reduce: 430 us at 4 rows on TP4. One-shot vs the fp32
sum: 2.0e-3 against NCCL's 3.9e-3 (a different reduction order: not bitwise against NCCL).

``install`` (load) puts ``DraftRowAllReduce`` on the drafter's row-parallel linears; each call runs the op.
"""

from __future__ import annotations

import torch
from torch import nn

from tensorrt_llm._torch.distributed import AllReduce, AllReduceStrategy
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode

#: The row bound of the one-shot all-reduce: the K3 c8 verify rows (8 x 4); the K7 drafter block up to 4 requests (28).
MAX_ONESHOT_ROWS = 32  # capacity: fixed

_HIDDEN = 6144  # the drafter's hidden size


class M31DraftAllReduce(OpWrapper):
    """``x`` [rows, hidden] BF16, this rank's partial sum of a drafter row-parallel linear -> the sum over the TP
    group: ``oneshot(x)`` (an ``AllReduce`` with the ONESHOT strategy) at ``rows <= MAX_ONESHOT_ROWS``, else
    ``auto(x)`` (the linear's own AUTO ``AllReduce``). Extra arguments go to the chosen communicator unchanged."""

    ARCHS = frozenset({Arch.SM_107})

    # The drafter's rows: its decode block is K7 = 7 rows per request (one-shot at 1..4 requests: 7 / 14 / 21 / 28 rows,
    # the rows the tp2 and tp4 runs log); its context passes take the prompt rows.
    CELLS: tuple[Cell, ...] = tuple(
        Cell(why=f"world {world}, {why}", spec=dict(world=world, m=m, hidden=_HIDDEN))
        for world in (2, 4)
        for m, why in (
            (7, "one-shot: one K7 request's block"),
            (28, "one-shot: four K7 requests"),
            (32, "one-shot: the row bound"),
            (35, "AUTO: five K7 requests, past the bound"),
            (112, "AUTO: sixteen K7 requests"),
            (448, "AUTO: sixty-four K7 requests"),
            (2048, "AUTO: a context pass chunk"),
        )
    )

    note = """
    The reduction order across ranks is the strategy's (one-shot Lamport or NCCL): not bitwise either way. `reference`
    sums the ranks' rows in fp32 in rank order with one bf16 rounding of the sum, so the op agrees within one bf16 ulp
    at the sum's magnitude.
    """

    def __call__(self, x: torch.Tensor, oneshot: AllReduce, auto: AllReduce, *args, **kwargs):
        rows = x.shape[0] if x.dim() > 1 else 1
        comm = oneshot if rows <= MAX_ONESHOT_ROWS else auto
        return comm(x, *args, **kwargs)

    def reference(self, xs, oneshot: AllReduce = None, auto: AllReduce = None):
        """``xs``: every rank's ``x`` in rank order (a collective's reference takes the group's inputs)."""
        return torch.stack([x.float() for x in xs]).sum(0).to(xs[0].dtype)

    def is_valid(
        self, x: torch.Tensor, oneshot: AllReduce, auto: AllReduce, *args, **kwargs
    ) -> None:
        # The one-shot kernel reads whole 16-byte vectors of a contiguous bf16 row block.
        assert x.dtype == torch.bfloat16, (
            f"x must be bf16 (the communicators' dtype), got {x.dtype}"
        )
        assert x.is_contiguous(), "x must be contiguous"
        assert x.shape[-1] % 8 == 0, (
            f"hidden {x.shape[-1]} is not a whole number of 16-byte vectors"
        )


m31_draft_allreduce = M31DraftAllReduce()


class DraftRowAllReduce(nn.Module):
    """A drafter row-parallel linear's all-reduce module, installed at load in place of its AUTO ``AllReduce``: it
    holds that communicator and a ONESHOT one over the same group and runs ``m31_draft_allreduce`` over them. The
    output buffer choice stays the original communicator's, so wider calls are unchanged."""

    def __init__(self, auto: AllReduce, dtype: torch.dtype):
        super().__init__()
        self.auto = auto
        self.oneshot = AllReduce(
            mapping=auto.mapping, strategy=AllReduceStrategy.ONESHOT, dtype=dtype
        )

    def uses_nccl_symmetric_memory_window(self) -> bool:
        return self.auto.uses_nccl_symmetric_memory_window()

    def forward(self, input: torch.Tensor, *args, **kwargs):
        return m31_draft_allreduce(input, self.oneshot, self.auto, *args, **kwargs)


def install(draft: nn.Module) -> int:
    """Put a ``DraftRowAllReduce`` on every row-parallel linear of ``draft`` whose all-reduce is AUTO over a TP group;
    returns how many (load time)."""
    n = 0
    for mod in draft.modules():
        ar = getattr(mod, "all_reduce", None)
        if (
            isinstance(mod, Linear)
            and mod.tp_mode == TensorParallelMode.ROW
            and isinstance(ar, AllReduce)
            and ar.strategy == AllReduceStrategy.AUTO
            and ar.mapping.tp_size > 1
        ):
            mod.all_reduce = DraftRowAllReduce(ar, mod.dtype)
            n += 1
    return n
