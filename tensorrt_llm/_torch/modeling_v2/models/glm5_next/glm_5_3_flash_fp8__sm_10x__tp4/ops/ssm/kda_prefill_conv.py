# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KDA prefill short convolution: the causal width-4 conv + SiLU of the packed ``[q | k | v]`` projection,
each sequence's conv history read from and written back to its slot of the live conv pool.

``KdaPrefillConvPlanned`` launches the same kernel with the same arguments for the layers of one step:
``plan_kda_prefill_conv`` derives the step's launch (grid, stream) once, and each layer's call passes its
operands and their outputs.
"""

from __future__ import annotations

from typing import Callable

import torch

import tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_custom_ops  # noqa: F401 -- registers trtllm::kda_prefill_conv
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Channels of one head (KDA's K = V); the op's q / k / v outputs are ``[1, T, H, 128]``.
_HEAD_DIM = 128


class KdaPrefillConv(OpWrapper):
    """``(q, k, v)`` = SiLU of the causal width-4 convolution of the packed projection, one launch.

    Sequence ``b`` is tokens ``starts[b]:starts[b + 1]`` of ``src``. Its raw inputs are preceded by a three-tap
    history: ``conv_state[slots[b]]`` (oldest tap first) when ``has_init[b]``, zeros otherwise. For channel ``c``
    and token ``t``, ``y[t, c] = silu(sum_j weight[c, j] * seq[t + j, c])`` over that history-prefixed sequence,
    tap 3 being token ``t`` itself. Channels ``[0, D)`` are q, ``[D, 2D)`` k and ``[2D, 3D)`` v (``D = H * 128``),
    returned as ``[1, T, H, 128]`` with head ``(c % D) // 128``. The slot's history becomes the last three entries
    of the history-prefixed sequence (raw bit copies), so a sequence shorter than three tokens keeps part of its
    old history (a fresh one, part zeros).

    Args:
        src: bf16 ``[T, >= 3D]`` token-major projection rows; columns past ``3D`` are ignored.
        weight: bf16 ``[3D, 4]`` conv taps of q, k and v stacked (``conv1d.weight.squeeze(1)``).
        conv_state: bf16 ``[slots, 3D, 3]`` live conv pool, updated in place; the slot stride is free.
        starts: int32 ``[B + 1]`` packed token offsets (``query_start_loc``).
        slots: int32 ``[B]`` unique pool slot of each sequence.
        has_init: bool ``[B]``, whether the sequence continues from its slot's history.
        max_seqlen: host int bound on the sequence lengths; it sizes the grid only (any value is correct).

    Returns:
        ``(q, k, v)``, new contiguous bf16 ``[1, T, H, 128]`` tensors, unnormalized.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    # GLM-5.3-Flash's KDA at TP4: 16 of 64 heads, 3D = 6144 channels. The op's own edges; the prefill steps the
    # shipped target runs are in this entry's test.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="sequences of 1, 2, 3 and 5 tokens: the new history mixes the old window with new inputs",
            spec=dict(
                heads=16,
                seq_lens=(1, 2, 3, 5),
                slots=(6, 0, 9, 3),
                has_init=(True, True, False, True),
                pool=10,
            ),
        ),
        Cell(
            why="lengths off the 32-token run and 8-token group edges, fresh and continuing slots",
            spec=dict(
                heads=16,
                seq_lens=(31, 33, 257, 100),
                slots=(2, 7, 4, 5),
                has_init=(False, True, True, False),
                pool=8,
            ),
        ),
        Cell(
            why="a [q | k | v | g] source row wider than the conv channels (row stride 4D, g columns ignored)",
            spec=dict(
                heads=16,
                seq_lens=(64, 17),
                slots=(1, 0),
                has_init=(True, False),
                pool=4,
                src_width=4 * 16 * _HEAD_DIM,
            ),
        ),
    )
    note = """
    Fused: conv, SiLU and the q / k / v split, no normalization (the prefill
    recurrence normalizes q and k). starts is int32 (query_start_loc); the
    recurrence that follows takes the int64 copy (query_start_loc_long).

    SiLU: for x >= -4 the kernel uses x/2 + x/2 * tanh.approx(x/2) (relative error
    at most about 2^-11 for x >= 0, absolute error under 1e-3 for -4 <= x < 0);
    groups of tokens with any smaller x are recomputed with an exact form. Taps
    accumulate in fp32 with exactly halved bf16 weights; one rounding to bf16.

    Every sequence of a call must name a distinct slot (two sequences on one slot
    race on its history). Fresh sequences need no reset: has_init=False reads a
    zero history and the write-back replaces the whole window. The kernel never
    reads max_seqlen on the device; it sizes the grid, and CTAs loop over the
    device-side run count, so an understated bound is still correct.

    The first call per layout compiles (CuTe DSL); warm it outside CUDA-graph
    capture. Token count, batch size and pool capacity are runtime extents.
    """

    def __call__(
        self,
        src: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        starts: torch.Tensor,
        slots: torch.Tensor,
        has_init: torch.Tensor,
        max_seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.kda_prefill_conv(
            src, weight, conv_state, starts, slots, has_init, max_seqlen
        )

    def reference(
        self,
        src: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        starts: torch.Tensor,
        slots: torch.Tensor,
        has_init: torch.Tensor,
        max_seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(q, k, v, conv_state as the call leaves it)``; mutates nothing.

        Taps in fp32 in tap order and an exact fp32 SiLU, rounded to bf16 once. ``max_seqlen`` only sizes the
        kernel's grid and is ignored.
        """
        channels, width = weight.shape
        history = width - 1
        heads = channels // (3 * _HEAD_DIM)
        tokens = src.shape[0]
        x = src[:, :channels].float()
        w = weight.float()
        y = torch.zeros(tokens, channels, dtype=torch.float32, device=src.device)
        states = conv_state.clone()
        bounds = starts.tolist()
        for seq, (slot, carry) in enumerate(zip(slots.tolist(), has_init.tolist())):
            lo, hi = bounds[seq], bounds[seq + 1]
            length = hi - lo
            if carry:
                prefix = conv_state[slot].float().t()
            else:
                prefix = x.new_zeros(history, channels)
            padded = torch.cat([prefix, x[lo:hi]], dim=0)
            acc = torch.zeros(length, channels, dtype=torch.float32, device=src.device)
            for tap in range(width):
                acc = acc + padded[tap : tap + length] * w[:, tap]
            y[lo:hi] = torch.nn.functional.silu(acc)
            states[slot] = padded[length : length + history].t().to(states.dtype)
        q, k, v = (
            part.reshape(1, tokens, heads, _HEAD_DIM).to(src.dtype)
            for part in y.split(channels // 3, dim=1)
        )
        return q, k, v, states

    def is_valid(
        self,
        src: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        starts: torch.Tensor,
        slots: torch.Tensor,
        has_init: torch.Tensor,
        max_seqlen: int,
    ) -> None:
        # The op checks dtypes, shapes, contiguity and storage overlap itself; it does not read the metadata
        # values on the host, and these are the ones it gets wrong silently.
        bounds = starts.tolist()
        assert (
            bounds[0] == 0
            and bounds[-1] == src.shape[0]
            and all(lo <= hi for lo, hi in zip(bounds, bounds[1:]))
        ), (
            "starts must monotonically partition the packed tokens: uncovered rows of q / k / v stay unwritten"
        )
        slot_list = slots.tolist()
        assert len(set(slot_list)) == len(slot_list), (
            "slots must be unique: two sequences on one slot race on its history"
        )
        assert all(0 <= slot < conv_state.shape[0] for slot in slot_list), (
            "slots must lie in the pool: slot -1 copies the raw inputs through unconvolved and other "
            "negative slots index the pool from its end"
        )


kda_prefill_conv = KdaPrefillConv()


class KdaPrefillConvPlan:
    """One step's ``kda_prefill_conv`` launch, for every KDA layer of the step (``plan_kda_prefill_conv``): the
    sequences' offsets, slots and flags, the grid ``trtllm::kda_prefill_conv`` sizes from the step's longest
    sequence, and the compiled kernel of each operand layout the step's layers present."""

    def __init__(
        self,
        tokens: int,
        heads: int,
        starts: torch.Tensor,
        slots: torch.Tensor,
        has_init: torch.Tensor,
        grid_y: int,
        tokens_per_warp: int,
    ) -> None:
        import cuda.bindings.driver as cuda

        self.tokens = tokens
        self.heads = heads
        self.starts = starts
        self.slots = slots
        self.has_init = has_init
        self.grid_y = grid_y
        self.tokens_per_warp = tokens_per_warp
        self.device = starts.device
        self.stream = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        self._kernels: dict[tuple, Callable[..., None]] = {}

    def kernel(
        self,
        src: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> Callable[..., None]:
        """The compiled kernel ``trtllm::kda_prefill_conv`` launches for these operands' layout."""
        from tensorrt_llm._torch.attention.kernels.blackwell.kimi_k3_kda import (
            fused_prefill_conv as conv,
        )

        align = conv._align
        key = (
            src.stride(0),
            conv_state.stride(),
            align(src),
            align(weight),
            align(conv_state),
            align(q),
            align(k),
            align(v),
        )
        fn = self._kernels.get(key)
        if fn is not None:
            return fn
        tensors = (src, weight, conv_state, self.starts, self.slots, self.has_init, q, k, v)
        assert all(
            sum((n - 1) * stride for n, stride in zip(t.shape, t.stride())) < 2**31 for t in tensors
        ), "KDA convolution tensor offsets must fit int32"
        sr = src.stride(0)
        ss = conv_state.stride()
        layouts = (
            conv._layout_key(src, dynamic_dim=0),
            conv._layout_key(weight),
            conv._layout_key(conv_state, dynamic_dim=0),
            conv._layout_key(self.starts, dynamic_dim=0),
            conv._layout_key(self.slots, dynamic_dim=0),
            conv._layout_key(self.has_init, dynamic_dim=0),
            *(conv._layout_key(t, dynamic_dim=1, dynamic_stride=0) for t in (q, k, v)),
        )
        fn = conv.compile_prefill_conv(
            src.device,
            layouts,
            self.tokens_per_warp,
            min(8, self.tokens_per_warp),
            conv.FORCE_D,
            conv.FORCE_W or 4,
            conv.FORCE_MB,
            src.stride(1) == 1 and sr % 8 == 0 and align(src) == 0,
            align(weight) == 0 and weight.is_contiguous(),
            all(align(t) == 0 and t.is_contiguous() for t in (q, k, v)),
            ss[1] == 3 and ss[2] == 1 and ss[0] % 8 == 0 and align(conv_state) == 0,
            self.slots.shape[0] > conv.MAX_GRID_YZ,
        )
        self._kernels[key] = fn
        return fn


def plan_kda_prefill_conv(
    *,
    tokens: int,
    heads: int,
    starts: torch.Tensor,
    slots: torch.Tensor,
    has_init: torch.Tensor,
    max_seqlen: int,
) -> KdaPrefillConvPlan:
    """The launch ``kda_prefill_conv(src, ..., max_seqlen)`` makes for ``tokens`` packed rows of
    ``slots.numel()`` sequences of ``heads`` heads: the tokens per warp and the grid it sizes from
    ``max_seqlen``. Host values only."""
    from tensorrt_llm._torch.attention.kernels.blackwell.kimi_k3_kda import (
        fused_prefill_conv as conv,
    )

    max_seqlen = int(max_seqlen)
    tokens_per_warp = conv.FORCE_L or conv._pick_tokens(heads, max(max_seqlen, 1), slots.shape[0])
    run_tokens = tokens_per_warp * (conv.FORCE_W or 4)
    seqlen_bound = max(1, min(max_seqlen, tokens))
    grid_y = min((seqlen_bound + run_tokens - 1) // run_tokens, conv.MAX_GRID_YZ)
    return KdaPrefillConvPlan(tokens, heads, starts, slots, has_init, grid_y, tokens_per_warp)


class KdaPrefillConvPlanned(OpWrapper):
    """``kda_prefill_conv`` of one KDA layer's context rows on the step's plan, into the given outputs: the same
    kernel, launch and arguments as ``trtllm::kda_prefill_conv``.

    Args:
        plan: the step's ``plan_kda_prefill_conv``.
        src: bf16 ``[T, >= 3D]`` projection rows (``T = plan.tokens``), as ``kda_prefill_conv``'s.
        weight: bf16 ``[3D, 4]`` taps; conv_state: the layer's bf16 ``[slots, 3D, 3]`` pool, updated in place.
        q, k, v: contiguous bf16 ``[1, T, H, 128]``, written.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="three sequences of 1, 40 and 700 tokens, one fresh: the step's grid from the longest",
            spec=dict(
                heads=16,
                seq_lens=(1, 40, 700),
                slots=(3, 0, 5),
                has_init=(True, False, True),
                pool=6,
            ),
        ),
        Cell(
            why="a [q | k | v | g] source row wider than the conv channels",
            spec=dict(
                heads=16,
                seq_lens=(64, 17),
                slots=(1, 0),
                has_init=(True, False),
                pool=4,
                src_width=4 * 16 * _HEAD_DIM,
            ),
        ),
    )
    note = """
    Bit for bit kda_prefill_conv's outputs and history write-back for the same
    operands: the kernel, its grid and its arguments are the ones that op picks.
    The plan holds the step's offsets, slots and flags; every call's src, q, k
    and v must have the plan's row count. The op checks nothing.
    """

    def __call__(
        self,
        plan: KdaPrefillConvPlan,
        src: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        plan.kernel(src, weight, conv_state, q, k, v)(
            src,
            weight,
            conv_state,
            plan.starts,
            plan.slots,
            plan.has_init,
            q,
            k,
            v,
            plan.grid_y,
            plan.stream,
        )

    def reference(
        self,
        plan: KdaPrefillConvPlan,
        src: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(q, k, v, conv_state as the call leaves it)``; mutates nothing. ``KdaPrefillConv.reference`` on the
        plan's offsets, slots and flags (the given outputs are ignored)."""
        return kda_prefill_conv.reference(
            src, weight, conv_state, plan.starts, plan.slots, plan.has_init, plan.tokens
        )

    def is_valid(
        self,
        plan: KdaPrefillConvPlan,
        src: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        # The kernel reads the plan's offsets against these operands: outputs of another row count are written
        # out of bounds or left partly unwritten.
        shape = (1, plan.tokens, plan.heads, _HEAD_DIM)
        assert src.shape[0] == plan.tokens, f"src has {src.shape[0]} rows, the plan {plan.tokens}"
        assert all(t.shape == shape and t.is_contiguous() for t in (q, k, v)), (
            f"q, k and v must be contiguous {shape}"
        )
        kda_prefill_conv.is_valid(
            src, weight, conv_state, plan.starts, plan.slots, plan.has_init, plan.tokens
        )


kda_prefill_conv_planned = KdaPrefillConvPlanned()
