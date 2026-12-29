# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GDP convolution of an MTP verify step in one launch, bitwise equal to `gdp._verify_conv`.

`gdp._verify_conv` convolves a verify step's candidates with one `causal_conv1d_update` call per
candidate position and copies each position's window into the request's intermediate row.
This op does the same in one launch on SM90.
"""

from __future__ import annotations

from typing import Any

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...gdp import _verify_conv
from ...kernels.ssm.causal_conv_verify import verify_conv
from ..spans import plain_bits, spans_apart

#: The convolution channels of one GDP head of the checkpoint: three 64-wide value rows, three
#: 128-wide key rows and one 128-wide query row. A rank convolves 5 heads under 8-way tensor
#: parallelism, 10 under 4-way tensor parallelism and all 40 under attention data parallelism.
_HEAD_CHANNELS = 3 * 64 + 4 * 128
#: Channels per program, one per thread of 4 warps, as the C++ kernel's 128-thread blocks.
_BLOCK = 128
#: The channels of a rank: all 40 heads of the checkpoint, 28160, under attention data
#: parallelism.
MAX_CHANNELS = 32768
#: The requests of a verify step, far above the deployment's `max_batch_size`.
MAX_REQUESTS = 1024
#: The tokens of a request's verify step, one and its drafts: the kernel unrolls one step each.
MAX_STEPS = 16
#: Elements between two candidate rows: the GDP projection, 30880 wide at 40 heads, is far
#: below it.
MAX_ROW_STRIDE = 2**20
#: Elements between two steps of a request's windows, so that a step times it stays below 2**30.
MAX_STEP_STRIDE = 2**26


def fits_kernel(
    raw: torch.Tensor,
    weight: torch.Tensor,
    cache: Any,
    slots: torch.Tensor,
    intermediate_rows: torch.Tensor,
    width: int,
) -> bool:
    """Whether the kernel computes the call; `_verify_conv` computes every other call.

    Reads shapes, dtypes and devices, never a tensor's values, so a captured step makes the
    choice it made at capture. The kernel takes BF16 or FP16 candidates whose weights, history
    and windows share their dtype (the C++ op rejects any other mix), 2 to 4 taps with a
    history of exactly `taps - 1` tokens (the C++ op's fast path; a longer history runs its
    general kernel, whose SiLU rounds otherwise), int32 slots, the only slots the C++ op
    reads, and tensors of one device. The kernel launches on the current CUDA device, which the
    caller makes the device of the tensors.
    """
    state = cache.conv
    windows = getattr(cache, "intermediate_conv_window", None)
    if windows is None or weight.dim() != 2 or raw.dim() != 2:
        return False
    channels, taps = weight.shape
    batch = slots.numel()
    tensors = (raw, weight, state, windows, slots, intermediate_rows)
    return (
        raw.dtype in (torch.bfloat16, torch.float16)
        and weight.dtype == state.dtype == windows.dtype == raw.dtype
        and slots.dtype == torch.int32
        and intermediate_rows.dtype in (torch.int32, torch.int64)
        and all(t.device == raw.device for t in tensors)
        and 2 <= taps <= 4
        and isinstance(width, int)
        and width >= 1
        and batch > 0
        and slots.dim() == 1
        and intermediate_rows.shape == (batch,)
        and raw.shape == (batch * width, channels)
        and state.dim() == 3
        and state.shape[1:] == (channels, taps - 1)
        and windows.dim() == 4
        and windows.shape[1] >= width
        and windows.shape[2:] == (channels, taps - 1)
    )


def _launch(
    raw: torch.Tensor,
    weight: torch.Tensor,
    cache: Any,
    slots: torch.Tensor,
    intermediate_rows: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Run the kernel on a call that `fits_kernel`."""
    batch, channels = slots.numel(), raw.shape[-1]
    state, windows = cache.conv, cache.intermediate_conv_window
    out = raw.new_empty(batch * width, channels)
    verify_conv[(batch, triton.cdiv(channels, _BLOCK))](
        raw,
        weight,
        state,
        slots,
        intermediate_rows,
        out,
        windows,
        channels,
        *raw.stride(),
        *weight.stride(),
        *state.stride(),
        *windows.stride(),
        slots.stride(0),
        intermediate_rows.stride(0),
        out.stride(0),
        STEPS=width,
        TAPS=weight.shape[-1],
        BLOCK=_BLOCK,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def _owns_its_elements(t: torch.Tensor) -> bool:
    """Whether no two elements of `t` share storage: taken in stride order, each dimension of
    more than one element steps past every element of the dimensions before it."""
    extent = 1
    for stride, size in sorted((s, n) for n, s in zip(t.shape, t.stride()) if n > 1):
        if stride < extent:
            return False
        extent += (size - 1) * stride
    return True


class CausalConvVerify(OpWrapper):
    """Convolve an MTP verify step's candidates as `gdp._verify_conv` does, in one launch.

    The arguments and the result are those of `_verify_conv`: `raw` `[batch * width, channels]`,
    the candidates of each request in order (`__call__` takes any strides; `is_valid` certifies
    rows of unit channel stride); `weight` `[channels, taps]`; `cache`
    with the committed history `conv` `[slots, channels, taps - 1]` and the windows
    `intermediate_conv_window` `[rows, >= width, channels, taps - 1]`; the requests' `slots` and
    `intermediate_rows`. Returns `[batch * width, channels]`: candidate `j` of request `b`,
    convolved with the `taps - 1` tokens before it and SiLU. Writes the window after candidate
    `j` to `intermediate_conv_window[intermediate_rows[b], j]` and leaves `conv` unchanged. A
    request with a negative slot is padding: its candidates come back unconvolved and every
    window of it is the history of slot 0.

    A call that `fits_kernel` rejects, or on a CPU tensor, runs `_verify_conv` itself. The
    reference and `is_valid` cover only the geometry that `fits_kernel` admits: a history of
    exactly `taps - 1` tokens, as the C++ fast path reads it. `is_valid` admits the deployment
    domain of that geometry: see the note.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS = (
        Cell(
            why="one request with four draft tokens on a rank of 4-way tensor parallelism",
            spec=dict(batch=1, steps=5, channels=10 * _HEAD_CHANNELS, taps=4, dtype=torch.bfloat16),
        ),
        Cell(
            why="eight requests of 4-way tensor parallelism; the last two pad a CUDA graph batch",
            spec=dict(
                batch=8,
                steps=5,
                channels=10 * _HEAD_CHANNELS,
                taps=4,
                dtype=torch.bfloat16,
                padding=(6, 7),
            ),
        ),
        Cell(
            why="six draft tokens of 8-way tensor parallelism, whose channels end in half a block",
            spec=dict(
                batch=3,
                steps=7,
                channels=5 * _HEAD_CHANNELS,
                taps=4,
                dtype=torch.bfloat16,
                padding=(1,),
            ),
        ),
        Cell(
            why="64 requests with one draft token under attention data parallelism, all 40 heads",
            spec=dict(
                batch=64,
                steps=2,
                channels=40 * _HEAD_CHANNELS,
                taps=4,
                dtype=torch.bfloat16,
                padding=(0, 63),
            ),
        ),
        Cell(
            why="an FP16 model keeps FP16 candidates, history and windows",
            spec=dict(
                batch=3,
                steps=5,
                channels=10 * _HEAD_CHANNELS,
                taps=4,
                dtype=torch.float16,
                padding=(2,),
            ),
        ),
        Cell(
            why="fewer channels than two blocks, with a ragged tail",
            spec=dict(batch=3, steps=2, channels=200, taps=4, dtype=torch.bfloat16),
        ),
        Cell(
            why="a three-tap convolution keeps two history tokens",
            spec=dict(batch=2, steps=3, channels=96, taps=3, dtype=torch.bfloat16, padding=(0,)),
        ),
        Cell(
            why="a two-tap convolution keeps one history token, in FP16",
            spec=dict(batch=2, steps=4, channels=130, taps=2, dtype=torch.float16),
        ),
    )

    note = """
    Each step runs the instructions of `causal_conv1d_update_kernel_sl1` (causalConv1d.cu), the
    kernel the C++ op launches for one token, `taps - 1` history tokens and SiLU without bias,
    in its order: an FMA chain over the taps from the oldest history token to the candidate,
    starting at +0.0; `ex2.approx.f32` of the negated sum times log2(e), as `__expf` compiles
    without fast math; `rcp.rn.f32` of one plus that, as `__frcp_rn`; the product with the sum;
    one round to the input dtype. Histories and windows keep the input's bits, so outputs and
    windows are bitwise equal to `_verify_conv`, apart from the payloads of NaN inputs. The
    reference computes the same chain exactly but `exp` with PyTorch, so outputs can differ
    from it by one unit in the last place.

    Requests must have distinct intermediate rows, no two windows may share storage, and the
    windows must not overlap an input the kernel reads: the candidates, the weights, the
    history, the slots or the rows. The history pool holds at least slot 0, which padding reads.
    The op allocates its result on the current stream, launches one program per request and
    128 channels and reads nothing back to the host, so it can run under CUDA graph capture
    once a call outside the capture has compiled the kernel for the step's width and taps.

    `is_valid` admits the deployment domain: at most `MAX_REQUESTS` requests of at most
    `MAX_STEPS` tokens of at most `MAX_CHANNELS` channels; candidate rows of unit channel
    stride at most `MAX_ROW_STRIDE` elements apart; dense weights; a history and windows of
    dense token windows, with window steps at most `MAX_STEP_STRIDE` elements apart. A launch
    is then at most 1024 by 256 programs, each of at most 16 unrolled steps. The kernel
    multiplies a tap or a step by its stride in 32 bits, and those products stay below 2**30.
    """

    def __call__(
        self,
        raw: torch.Tensor,
        weight: torch.Tensor,
        cache: Any,
        slots: torch.Tensor,
        intermediate_rows: torch.Tensor,
        width: int,
    ) -> torch.Tensor:
        if not (raw.is_cuda and fits_kernel(raw, weight, cache, slots, intermediate_rows, width)):
            return _verify_conv(raw, weight, cache, slots, intermediate_rows, width)
        return _launch(raw, weight, cache, slots, intermediate_rows, width)

    def reference(
        self,
        raw: torch.Tensor,
        weight: torch.Tensor,
        cache: Any,
        slots: torch.Tensor,
        intermediate_rows: torch.Tensor,
        width: int,
    ) -> torch.Tensor:
        """`_verify_conv` in PyTorch: the C++ fast path's FMA chain, exactly, and its SiLU with
        PyTorch's `exp`."""
        batch, channels = slots.numel(), raw.shape[-1]
        taps = weight.shape[-1]
        live = slots >= 0
        windows = cache.conv.index_select(0, slots.clamp_min(0).long())
        candidates = raw.reshape(batch, width, channels)
        weights = weight.double()
        outputs = []
        for step in range(width):
            token = candidates[:, step]
            inputs = torch.cat((windows, token.unsqueeze(-1)), dim=-1)
            # One FMA per tap, oldest first, from +0.0: the FP64 product of two 16-bit inputs is
            # exact, so the FP64 sum rounds to FP32 as the FMA does.
            acc = torch.zeros(batch, channels, device=raw.device)
            for tap in range(taps):
                acc = (acc.double() + weights[:, tap] * inputs[..., tap].double()).float()
            silu = (acc * (1.0 / (1.0 + torch.exp(-acc)))).to(raw.dtype)
            outputs.append(torch.where(live[:, None], silu, token))
            windows = torch.where(live[:, None, None], inputs[..., 1:], windows)
            cache.intermediate_conv_window[:, step].index_copy_(
                0, intermediate_rows.long(), windows
            )
        return torch.stack(outputs, dim=1).flatten(0, 1)

    def is_valid(
        self,
        raw: torch.Tensor,
        weight: torch.Tensor,
        cache: Any,
        slots: torch.Tensor,
        intermediate_rows: torch.Tensor,
        width: int,
    ) -> None:
        assert fits_kernel(raw, weight, cache, slots, intermediate_rows, width), (
            "the op is certified on the C++ fast path's geometry, a history of taps - 1 tokens,"
            " and tensors on one device"
        )
        windows, history = cache.intermediate_conv_window, cache.conv
        channels, taps = weight.shape
        assert plain_bits(raw, weight, history, windows, slots, intermediate_rows), (
            "the kernel reads the stored bits: no negated or conjugated view"
        )
        assert slots.numel() <= MAX_REQUESTS and width <= MAX_STEPS and channels <= MAX_CHANNELS, (
            "a step holds at most 1024 requests of at most 16 tokens of at most 32768 channels"
        )
        assert raw.stride(1) == 1 and raw.stride(0) <= MAX_ROW_STRIDE, (
            "the candidates are rows of unit channel stride at most 2**20 elements apart"
        )
        assert weight.stride() == (taps, 1), "the weights are dense"
        dense = (taps - 1, 1)
        assert history.stride()[1:] == dense and windows.stride()[2:] == dense, (
            "the history and the windows hold dense token windows"
        )
        assert windows.stride(1) <= MAX_STEP_STRIDE, (
            "the steps of a request's windows are at most 2**26 elements apart"
        )
        assert history.shape[0] > 0, "the history pool holds slot 0, which padding reads"
        assert _owns_its_elements(windows), "no two windows share storage"
        assert spans_apart(windows, history), (
            "the windows would overwrite the history the kernel reads"
        )
        assert all(spans_apart(windows, t) for t in (raw, weight, slots, intermediate_rows)), (
            "the windows would overwrite an input the kernel reads"
        )
        rows = intermediate_rows.long()
        assert rows.unique().numel() == rows.numel(), "each request writes its own windows"
        assert bool(((rows >= 0) & (rows < windows.shape[0])).all()), "rows index the windows"
        assert bool((slots < history.shape[0]).all()), "slots index the history pool"


causal_conv_verify = CausalConvVerify()
