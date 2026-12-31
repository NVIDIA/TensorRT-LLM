# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Final-logit tanh soft-cap, ``cap * tanh(x / cap)``: the Mistral Large 4 checkpoints'
``softmax_tanh_gating`` (30.0) applied to the gathered fp32 logits.

On SM103 with contiguous fp32 CUDA inputs and a finite non-zero ``cap``, the op
runs a single-launch Triton kernel (:func:`tanh_softcap_fp32_triton`) that uses
int64 element offsets and preserves subnormals to match PyTorch's rounding
sequence with one output allocation. On other architectures (including SM107)
or non-fp32 / non-contiguous / degenerate-cap inputs, it falls back to the
three-launch PyTorch expression ``torch.tanh(x / cap) * cap``.
"""

from __future__ import annotations

import math

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._tanh_softcap_kernel import (
    tanh_softcap_fp32_triton,
)

#: The checkpoint's vocabulary; the call site holds every rank's gathered row.
VOCAB_SIZE = 204800
#: ``softmax_tanh_gating`` in the checkpoint's config.
SOFTCAP = 30.0
#: The Mistral Large 4 NVFP4 target's token budget (``max_num_tokens``; the FP8
#: target's is 9216): the most rows a step can hand over when a context request
#: asks for its context logits.
MAX_NUM_TOKENS = 32768
#: The most rows whose 204800-wide logits stay below 2^31 elements.
INT32_ROWS = (2**31 - 1) // VOCAB_SIZE

_CKPT = dict(vocab=VOCAB_SIZE, dtype=torch.float32, cap=SOFTCAP)
_SM103_DEVICES: dict[int, bool] = {}


def _is_sm103(device: torch.device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _SM103_DEVICES.get(idx)
    if cached is None:
        cached = torch.cuda.get_device_capability(idx) == (10, 3)
        _SM103_DEVICES[idx] = cached
    return cached


class TanhSoftcap(OpWrapper):
    """`cap * tanh(x / cap)`, elementwise, any shape, a new tensor in `x`'s dtype.

    The three torch ops the reference implementation's logits processor runs,
    in its order, each rounding to `x.dtype`: `x / cap` (a Python-float divisor
    is applied on CUDA as `x * fl(1 / cap)`, bitwise), `torch.tanh`, `* cap`.

    Fusion boundary: the cap only. The lm_head projection, the vocabulary
    all-gather and the fp32 upcast before it are the caller's (the shell's
    logits processor); temperature, softmax and sampling after it are the
    sampler's.
    """

    ARCHS = frozenset({Arch.SM_103})

    # spec: rows, vocab, dtype, cap; values uniform over [lo, hi]. `graph` True
    # captures the call in a CUDA graph and checks a replay on fresh logits
    # written into the captured input, bitwise against an eager call on them;
    # False runs it eagerly. `windows` are (start, stop) row ranges whose output
    # must be bitwise the op run on those rows alone. A `large` cell reaches a
    # bound past the per-cell budget and carries pytest.mark.post_merge.
    #
    # Rows per call: one per sequence in the step (1..16, max_batch_size 16),
    # or, when a context request asks for its context logits, every token of
    # the step (up to max_num_tokens 32768). Decode steps are captured: the
    # gates capture 1/2/4/8/16 padded, the LLM API default 1..16 unpadded.
    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"decode graph batch {rows}: captured, replayed; |x| <= 400 crosses saturation",
            spec=dict(rows=rows, lo=-400.0, hi=400.0, graph=True, **_CKPT),
        )
        for rows in range(1, 17)
    ) + (
        Cell(
            why="context step, 3 requests: eager, one last-token row per request",
            spec=dict(rows=3, lo=-400.0, hi=400.0, graph=False, **_CKPT),
        ),
        Cell(
            why="16 rows over [-60, 60]: the bend, |x / cap| <= 2, nothing saturates",
            spec=dict(rows=16, lo=-60.0, hi=60.0, graph=False, **_CKPT),
        ),
        Cell(
            why="16 rows over [-1e-3, 1e-3]: relative precision where the cap is identity",
            spec=dict(rows=16, lo=-1e-3, hi=1e-3, graph=False, **_CKPT),
        ),
        Cell(
            why=f"context logits, {INT32_ROWS} rows: the most below 2^31 elements, "
            "leading and last rows bitwise; 26 GiB peak",
            spec=dict(
                rows=INT32_ROWS,
                lo=-400.0,
                hi=400.0,
                graph=False,
                windows=((0, 1), (0, 16), (0, 4096), (INT32_ROWS - 16, INT32_ROWS)),
                **_CKPT,
            ),
        ),
        Cell(
            why=f"context logits, {MAX_NUM_TOKENS} rows = max_num_tokens (large): 6.7e9 "
            "elements, past 2^31 and 2^32; 81 GiB peak",
            spec=dict(
                rows=MAX_NUM_TOKENS,
                lo=-400.0,
                hi=400.0,
                graph=False,
                windows=(
                    (0, 16),
                    (8184, 8200),
                    (10480, 10492),  # element 2^31 is row 10485, column 155648
                    (16376, 16392),
                    (20966, 20978),  # element 2^32 is row 20971, column 106496
                    (24568, 24584),
                    (MAX_NUM_TOKENS - 16, MAX_NUM_TOKENS),
                ),
                large=True,
                **_CKPT,
            ),
        ),
    )

    note = """
    Metadata consumed: none. Out-of-place; `x` is not mutated. On SM103 with
    contiguous fp32 CUDA inputs and a finite non-zero `cap`, one Triton launch
    allocates only the output tensor (1x input size: 12.5 MiB at 16 x 204800
    fp32, 25 GiB at 32768 x 204800) with int64 element indexing and subnormal
    preservation matching PyTorch's rounding sequence. On SM107 and all other
    fallback inputs, runs three PyTorch elementwise launches (up to 2x input
    size peak). Under CUDA-graph capture outputs come from the graph's pool and
    `cap` is passed by value. Rows are independent: a padded batch's dummy rows,
    nan or inf included, never reach the live ones, and a row's result does not
    depend on how many rows the call holds.

    `cap` is a Python float. A 0-d CUDA tensor `cap` would take torch's true
    division instead of the reciprocal multiply: within one ulp of it, not
    bitwise equal (measured); not a certified form.

    Numerics (fp32): at most 4 ulp from `reference` over every cell, under a
    derived 7.5 ulp bound (the test states the derivation). |x| >=
    270.327392578125 returns exactly +-30.0 (the fp32 tanh rounds to 1);
    +-inf -> +-30.0; nan -> nan; -0.0 -> -0.0. Inputs below 30 * 2^-126
    (about 3.5e-37) in magnitude pass through a subnormal quotient and lose
    relative precision (1e-40 -> 1.0001e-40), absolute error below 1e-43.

    `cap` must be finite and non-zero: `is_valid` refuses 0, +-inf and nan,
    which the op accepts and answers with zeros and nan (cap 0: every logit
    becomes +-0 and an exact 0 becomes nan; an infinite or nan cap: nan
    everywhere). A negative cap returns the |cap| result bitwise (tanh is odd).

    Hard limits (sm_103)
      x.numel()  int64 Triton offsets and grid cdiv(numel, 1024); boundary 2^31
                 elements (crossed from 10486 rows at width 204800) and 2^32
                 elements (32768 x 204800 = 6710886400 elements, 6553600 CTAs)

    Not certified: bf16/fp16 input (each step would round to the input dtype),
    non-contiguous input, a width other than 204800, torch.compile.
    """

    def __call__(self, x: torch.Tensor, cap: float) -> torch.Tensor:
        if (
            x.is_cuda
            and x.dtype == torch.float32
            and x.is_contiguous()
            and math.isfinite(cap)
            and cap != 0.0
            and _is_sm103(x.device)
        ):
            return tanh_softcap_fp32_triton(x, cap)
        return torch.tanh(x / cap) * cap

    def reference(self, x: torch.Tensor, cap: float) -> torch.Tensor:
        """The closed form in fp64, rounded once to `x.dtype`."""
        return (cap * torch.tanh(x.double() / cap)).to(x.dtype)

    def is_valid(self, x: torch.Tensor, cap: float) -> None:
        if not (math.isfinite(cap) and cap != 0.0):
            raise ValueError(
                f"tanh_softcap: cap must be finite and non-zero, got {cap!r}; "
                "a zero cap zeroes every logit and an infinite or nan one makes them nan"
            )


tanh_softcap = TanhSoftcap()
