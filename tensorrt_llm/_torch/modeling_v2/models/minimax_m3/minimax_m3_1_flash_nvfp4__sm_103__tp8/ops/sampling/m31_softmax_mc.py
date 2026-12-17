# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The spec sampler's softmax with its write pass on many CTAs per row (`minimax_m31_softmax_mc`,
kernels/minimaxM31/softmaxMcSm103.cu): FlashInfer's Path A softmax algorithm. It is not bit for bit
`flashinfer.sampling.softmax(logits, temperature)`: against FlashInfer 0.7.3 on a B300 most elements differ, by at
most about 5.4e-6 relative (72 ulp) at 1..8 rows of vocab 25008 and 200064, temperatures 1 and 0.7.

The target installs `softmax_mc` as the sampler's softmax override (`sampler/ops/flashinfer.set_softmax_override`);
it returns None, and the sampler keeps the stock FlashInfer call, whenever the op is not built or the input is outside
the kernel's contract (FlashInfer's Path A shapes: rows <= 128 and vocab >= 24576; here also rows <= `MAX_ROWS`).

Workspace: one partials buffer per device (`MAX_ROWS` x ceil(`MAX_VOCAB` / 8192) float2, 8 KB), kept for the life
of the process (CUDA graphs captured with it keep its address). Every launch overwrites what it reads, so it needs no
initialization. `prebuild` allocates it outside any CUDA-graph capture (the target calls it from
`cache_derived_state`, before the executor's warmup and captures); a call that finds no workspace allocates one when
the stream is not capturing, and inside a capture returns None (stock FlashInfer for that call) rather than allocating
from the graph's private pool. Calls that share it must be stream-ordered (the sampler's are).
"""

from __future__ import annotations

from typing import Optional, Union

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401: registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

# The write pass's CTAs per row (the output is the same bits at 4 / 8 / 16).
WRITE_CTAS = 16

# The rows the override takes: one request at draft length 7 (the draft's 7 rows and the verify's 8). Larger calls keep
# the stock kernel.
MAX_ROWS = 8

# FlashInfer's Path A bounds (OnlineSoftmax: batch <= 128 and d >= 24576); outside them FlashInfer takes its
# single-block Path B, which this kernel does not reproduce.
PATH_A_MAX_ROWS = 128
PATH_A_MIN_VOCAB = 24576
# FlashInfer's Path A slice (DEFAULT_SLICE_SIZE) and the widest vocab the workspace holds.
SLICE = 8192
MAX_VOCAB = 1 << 20

# The family op when the build carries it, decided once per process.
_STATE: dict = {}
# Per device index: the persistent partials workspace.
_WORKSPACES: dict = {}


def softmax_mc_op():
    """The family's `minimax_m31_softmax_mc` if this build carries it, else None."""
    if "op" not in _STATE:
        _STATE["op"] = getattr(family_ops(), "minimax_m31_softmax_mc", None)
    return _STATE["op"]


def partials_numel(rows: int, d: int) -> int:
    """fp32 elements of the partials workspace for rows x d (one float2 per row and 8192-wide slice)."""
    return 2 * rows * ((d + SLICE - 1) // SLICE)


def prebuild(device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
    """Allocate (once) the device's partials workspace for MAX_ROWS rows of up to MAX_VOCAB; must run outside a
    CUDA-graph capture. Returns it, or None when the op is not built or the stream is capturing."""
    if softmax_mc_op() is None:
        return None
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    if dev.index not in _WORKSPACES:
        if torch.cuda.is_current_stream_capturing():
            return None
        _WORKSPACES[dev.index] = torch.empty(
            partials_numel(MAX_ROWS, MAX_VOCAB), dtype=torch.float32, device=dev
        )
    return _WORKSPACES[dev.index]


class M31SoftmaxMc(OpWrapper):
    """The softmax with temperature of fp32 logits [rows, d] by FlashInfer's Path A algorithm (within about 5.4e-6
    relative of `flashinfer.sampling.softmax`, not bit for bit), on FlashInfer's Path A shapes (rows <= 128,
    d >= 24576): FlashInfer's Map kernel, then its Reduce kernel's prologue in each of
    `write_ctas` CTAs per row, each writing its share of the row (FlashInfer: one CTA writes the whole row).
    `temperature` is None (1.0), a Python number (one temperature) or an fp32 [rows] tensor (one per row), as
    FlashInfer takes it. `partials` is the persistent workspace of `prebuild`. `__call__` returns None (the caller
    keeps the stock call) for a non-fp32, non-contiguous or misaligned input, a width not divisible by 4, a shape
    outside Path A or the workspace, a temperature tensor that is not a contiguous fp32 [rows] tensor on logits'
    device, or when the op is not built."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="the draft's 7 rows at one request (vocab 200064)", spec=dict(rows=7, d=200064)),
        Cell(why="the verify's 8 rows at one request (vocab 200064)", spec=dict(rows=8, d=200064)),
        Cell(why="one row (the smallest grid)", spec=dict(rows=1, d=200064)),
    )

    note = """
    The Map kernel follows FlashInfer's, every write CTA reduces the same partials with the same cub
    BlockReduce<float2, 1024> and Float2SoftmaxReduceOp as FlashInfer's single Reduce CTA, and the per-element write
    keeps FlashInfer's source form; built with --use_fast_math. Its output is the same bits at any ``write_ctas``, but
    not FlashInfer 0.7.3's: it differs by at most about 5.4e-6 relative (measured on a B300).
    """

    def __call__(
        self,
        logits: torch.Tensor,
        temperature: Union[torch.Tensor, float, None],
        partials: Optional[torch.Tensor],
        write_ctas: int,
    ) -> Optional[torch.Tensor]:
        if (
            partials is None
            or not isinstance(logits, torch.Tensor)
            or not logits.is_cuda
            or logits.dtype != torch.float32
            or logits.dim() != 2
            or not logits.is_contiguous()
            or logits.shape[0] < 1
            or logits.shape[0] > PATH_A_MAX_ROWS
            or logits.shape[1] < PATH_A_MIN_VOCAB
            or logits.shape[1] % 4 != 0
            or logits.data_ptr() % 16 != 0
            or partials.device != logits.device
            or partials.numel() * partials.element_size()
            < 4 * partials_numel(logits.shape[0], logits.shape[1])
            or write_ctas < 1
            or write_ctas > 65535
        ):
            return None
        if temperature is None:
            temp_arr, temp_val = None, 1.0
        elif isinstance(temperature, torch.Tensor):
            if (
                temperature.dtype != torch.float32
                or temperature.dim() != 1
                or temperature.shape[0] != logits.shape[0]
                or not temperature.is_contiguous()
                or temperature.device != logits.device
            ):
                return None
            temp_arr, temp_val = temperature, 0.0
        elif isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
            temp_arr, temp_val = None, float(temperature)
        else:
            return None
        op = softmax_mc_op()
        if op is None:
            return None
        out = torch.empty_like(logits)
        op(logits, temp_arr, temp_val, partials, out, int(write_ctas))
        return out

    def reference(self, logits, temperature, partials=None, write_ctas=None) -> torch.Tensor:
        """FlashInfer's softmax (partials and write_ctas are ignored)."""
        import flashinfer.sampling

        return flashinfer.sampling.softmax(logits, temperature)

    def is_valid(self, logits, temperature, partials=None, write_ctas=None, **kwargs) -> None:
        assert logits.dtype == torch.float32 and logits.dim() == 2, "logits: fp32 [rows, d]"


m31_softmax_mc = M31SoftmaxMc()


def softmax_mc(
    logits: torch.Tensor, temperature: Union[torch.Tensor, float, None]
) -> Optional[torch.Tensor]:
    """The sampler's softmax override: FlashInfer's softmax of logits [rows, d] at temperature, or None (the sampler
    runs stock FlashInfer) when the op is not built, rows exceed MAX_ROWS, d exceeds MAX_VOCAB, no workspace can be had
    (first use inside a capture) or the input is outside the contract."""
    if not isinstance(logits, torch.Tensor) or not logits.is_cuda or logits.dim() != 2:
        return None
    rows = logits.shape[0]
    if rows < 1 or rows > MAX_ROWS or logits.shape[1] > MAX_VOCAB or softmax_mc_op() is None:
        return None
    partials = prebuild(logits.device)
    if partials is None:
        return None
    return m31_softmax_mc(logits, temperature, partials, WRITE_CTAS)
