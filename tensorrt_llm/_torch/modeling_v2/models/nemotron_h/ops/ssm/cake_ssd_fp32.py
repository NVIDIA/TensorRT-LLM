# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Experimental Ultra packed-varlen Cake SSD, with FP32 state at both boundaries."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ._cake_ssd_fp32_adapter import (
    HEAD_DIM,
    STATE_DIM,
    TEP4_HEADS,
    CakeSsdRunners,
    launch_cake_ssd_fp32,
)


class CakeSsdFp32(OpWrapper):
    """BF16 Mamba2 scan output plus FP32 final states, using explicit Cake backend.

    Local (H, G) is (64, 2) for TEP4 and (256, 8) for DEP4.
    ``x [1,T,H,64]``, ``B/C [1,T,G,128]``, ``D [H]`` and ``out`` are
    CUDA BF16. ``dt [1,T,H]`` and ``dt_bias [H]`` are BF16 or FP32.
    ``A [H]`` is FP32. Optional ``initial_states [N,H,64,128]`` is
    contiguous FP32. INT32 ``cu_seqlens [N+1]`` describes positive packed
    sequences covering T tokens. T is in [1,16384]. ``out`` is contiguous and
    token-major, while x/B/C may retain conv-output physical row strides.

    Per head h and its group g, dt'=softplus(dt+dt_bias):
    S'=exp(A*dt')*S + dt'*outer(x,B[g]); y=S'@C[g] + D*x.
    No z gate is applied. Each sequence starts from its own initial state,
    or zero. The caller owns fresh-row masking and persistent-state storage.
    """

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_100})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="tep4 fresh shard with strided convolution and projection inputs",
            spec=dict(lengths=(17, 3), heads=TEP4_HEADS, strided=True, dt_strided=True),
        ),
        Cell(
            why="tep4 carried and fresh sequences crossing a chunk boundary",
            spec=dict(
                lengths=(129, 7), heads=TEP4_HEADS, carried=True, strided=True, dt_strided=True
            ),
        ),
        Cell(why="fresh one-token context, less than a Cake tile", spec=dict(lengths=(1,))),
        Cell(
            why="fresh ragged sequences, each crossing a different partial-chunk boundary",
            spec=dict(lengths=(17, 3, 129), strided=True),
        ),
        Cell(
            why="carried FP32 states with a zero-masked fresh sequence, conv-output row strides",
            spec=dict(lengths=(1, 127, 3), carried=True, strided=True),
        ),
        Cell(
            why="129-token continuation past one full chunk, FP32 dt and bias",
            spec=dict(lengths=(129,), carried=True, dt_fp32=True),
        ),
        Cell(
            why="8192-token context envelope with full Ultra head/group geometry",
            spec=dict(lengths=(8192,), strided=True, large=True),
        ),
        Cell(
            why="8193-token fresh context with conv and projection row strides",
            spec=dict(lengths=(8193,), strided=True, dt_strided=True, large=True),
        ),
        Cell(
            why="16384-token fresh context with full Ultra geometry and physical row strides",
            spec=dict(lengths=(16384,), strided=True, dt_strided=True, large=True),
        ),
        Cell(
            why="16384-token ragged carried context with FP32 strided dt spans unequal chunk counts",
            spec=dict(
                lengths=(8193, 8191),
                carried=True,
                strided=True,
                dt_strided=True,
                dt_fp32=True,
                large=True,
            ),
        ),
    )

    note = """
    Explicit public FlashInfer SSDCombined(..., backend='cake',
    io_dtype=BF16, state_dtype=FP32); no generic env-controlled SSD route.
    Each engine owns separate runners per geometry, device, stream and initial state
    presence, matching Cake's constructor constraint. It forwards only
    cu_seqlens, not the incompatible chunk-index/offset triple. Inputs and
    states are passed explicitly; no request contents are cached by the entry.

    D is BF16 only and is never silently cast; any load-time copy belongs to
    the caller. FP32 dt_bias and A retain their values.

    The out buffer is passed directly to Cake; final states are FP32. The
    caller can then use unchanged FP16 stochastic state storage and runtime
    snapshots. That full model flow is not certified by this standalone op.
    The adapter reads metadata only, with no item/cpu/tolist or host copies.
    Cake may pack small flat-pointer inputs; it preserves physical x/B/C
    row strides. A graph must eagerly warm its runner workspace and program
    before capture. Calls use the input device's current CUDA stream.

    DEP4 SM100 cells through 16384 tokens passed against an independent sequential FP32 reference
    with the unchanged relative RMS and normalized-p99 budget 2*2^-8 and
    corresponding cosine gate. Strict near-identity FP32 state retention and
    a BF16-downgrade negative control separately test state I/O precision.
    Large cells preserve convolution row stride 18432 and projection-dt row
    stride 35072, with poisoned unused dt columns. Changed-input side-stream
    graphs cover both a small context and a full 16384-token ragged context.
    Across the reference comparisons, the largest output relative RMS was
    0.002486167, normalized p99 was 0.001923077 and minimum cosine was
    0.9999969006. Final-state relative RMS was at most 0.001674382,
    normalized p99 was 0.000785339 and cosine was at least 0.9999985695.
    The near-identity final state retained its FP32 value exactly; deliberately
    BF16-rounded initial state gave relative RMS 0.003891051 in its negative
    control. These results do not imply bitwise parity for general recurrence.
    First use can compile device programs and FFI launchers; warm every needed
    program/workspace before measurement or graph capture.

    Different recurrence reduction and exponential ordering can change results;
    FP32 state I/O does not imply bitwise equality with Triton SSD. NaN/Inf
    inputs, zero-length sequences, z gates, nondefault dt limits, and integrated
    prefix snapshots/SR5 are outside this entry's cells.

    At T=16384 the contiguous output's maximum element offset is
    16384*256*64-1=268435455 (<2^28). The conv-view storage's maximum offset
    is 16384*18432-1=301989887; the actual BF16 projection-dt view reaches
    (16384-1)*35072+255=574584831 elements, or 1149169663 bytes. All are
    below 2^31. FP32 dt at that same projection stride reaches 2298339327
    bytes, beyond signed-32-bit byte offsets. FlashInfer first packs any
    noncontiguous dt with Tensor.copy_ before its native launch, including
    dt already in FP32. The large FP32 cell and changed-input graph exercise
    this >2GiB source view with poisoned padding; native dt is contiguous
    with 4194304 FP32 elements (16MiB). One sequence
    state has 256*64*128=2097152 FP32 elements. At 40 positive sequences,
    the native segment bound ceil(T/128)+2*N is 208 and delta/cumsum each
    have at most 6815744 elements. INT32 cumulative lengths reach 16384;
    the 2^31/output-row-width boundary is 131072 tokens, outside this scope.
    Physical-stride bounds above are the tested Ultra layouts, not a promise
    for arbitrary larger storage strides. No index is converted through FP32.
    """

    def __call__(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
        initial_states: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        out: torch.Tensor,
        runners: CakeSsdRunners,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return launch_cake_ssd_fp32(
            x, dt, A, B, C, D, dt_bias, initial_states, cu_seqlens, out, runners
        )

    def reference(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
        initial_states: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        out: torch.Tensor,
        runners: CakeSsdRunners,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sequential FP32 recurrence, independent of either SSD implementation.

        ``out`` supplies the output shape only; this test reference allocates
        its own output. Reading cumulative lengths on the host is reference
        bookkeeping, not part of the served execution path.
        """
        boundaries = cu_seqlens.cpu().tolist()
        output = torch.empty(out.shape, dtype=torch.float32, device=x.device)
        finals = []
        heads = x.shape[2]
        group = torch.arange(heads, device=x.device) // (heads // B.shape[2])
        for sequence, (begin, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            state = (
                torch.zeros(heads, HEAD_DIM, STATE_DIM, dtype=torch.float32, device=x.device)
                if initial_states is None
                else initial_states[sequence].clone()
            )
            for token in range(begin, end):
                delta = torch.nn.functional.softplus(dt[0, token].float() + dt_bias.float())
                values = x[0, token].float()
                b = B[0, token].float()[group]
                c = C[0, token].float()[group]
                decay = torch.exp(delta * A)
                state = (
                    state * decay[:, None, None]
                    + (values * delta[:, None])[:, :, None] * b[:, None, :]
                )
                output[0, token] = (state * c[:, None, :]).sum(-1) + D.float()[:, None] * values
            finals.append(state)
        return output.to(torch.bfloat16), torch.stack(finals)

    def is_valid(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
        initial_states: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        out: torch.Tensor,
        runners: CakeSsdRunners,
    ) -> None:
        """Require exactly one packed sequence range per initial state."""
        offsets = cu_seqlens.tolist()
        assert len(offsets) >= 2 and offsets[0] == 0 and offsets[-1] == x.shape[1], (
            "cu_seqlens must cover the packed input"
        )
        assert all(a < b for a, b in zip(offsets, offsets[1:])), "invalid sequence lengths"
        if initial_states is not None:
            assert initial_states.shape[0] == len(offsets) - 1


cake_ssd_fp32 = CakeSsdFp32()
