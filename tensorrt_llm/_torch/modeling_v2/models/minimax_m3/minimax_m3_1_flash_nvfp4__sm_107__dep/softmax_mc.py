# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SOFTMAX_MC: the spec sampler's softmax, bitwise ``flashinfer.sampling.softmax(logits, temperature)``, through the
sampler's softmax override (``sampler/ops/flashinfer.set_softmax_override``).

Two in-tree SM107 operations, each FlashInfer's arithmetic on the shapes it takes:

* ``mv2_minimax_m3::minimax_m31_softmax_mc`` (kernels/minimaxM31/softmaxMcSm103.cu) at 1..128 rows, FlashInfer's Path A
  (rows <= 128, vocab >= 24576): FlashInfer's Map kernel, then its Reduce prologue in ``write_ctas`` CTAs per row (16 up
  to 12 rows, 8 up to 24, 4 up to 128), each writing its share of the row (FlashInfer: one CTA per row).
* ``mv2_minimax_m3::minimax_m31_softmax_pathb`` (thop/minimaxM31/minimaxM31SoftmaxPathBOp.cpp) at 129..448 rows of vocab
  200064, FlashInfer's Path B: one CTA per row with FlashInfer's ordered denominator recurrence and final CUB sum, warp
  integer maxima for the per-chunk max.

With 7 draft tokens the draft's 19..48 rows take the MC kernel and the verify's 152..384 rows take Path B, both bitwise
FlashInfer's softmax.

``softmax_mc`` returns None, and the sampler keeps the stock FlashInfer call, for any other shape, an input outside
the kernels' contract, a build without the operation, or a first MC call inside a graph capture.

BF16 logits: both operations also take BF16 rows with a unit inner stride
and a row stride divisible by 4 (16-byte aligned), widening each value exactly on load before the fp32 arithmetic, so
the probabilities are bitwise those of the fp32 widening of the same logits. A build whose operations predate that
fails ``bf16_ok``'s one-time probe, and BF16 logits then return None (stock FlashInfer, which widens them itself).

Workspace (MC only): one partials buffer per device (128 rows x ceil(2^20 / 8192) float2, 128 KiB), kept for the life
of the process (captured graphs keep its address). Every launch overwrites what it reads. ``prebuild`` allocates it
outside any capture.
"""

from __future__ import annotations

from typing import Optional, Union

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm.logger import logger

# FlashInfer's Path A bounds (OnlineSoftmax: batch <= 128 and d >= 24576), its slice, and the widest vocab the MC
# workspace holds.
MC_MAX_ROWS = 128
PATH_A_MIN_VOCAB = 24576
SLICE = 8192
MAX_VOCAB = 1 << 20
# (largest row count, write CTAs per row): a sweep at 25..128 rows (212 SMs, fp32 vocab 200064, write CTAs 2..8;
# bitwise at every count, as the split is elementwise): one wave of 1024-thread CTAs up to 70 rows (e.g. 64 rows 3:
# 39.7 -> 35.1 us per call), the measured best above.
WRITE_CTAS_BY_ROWS = (
    (12, 16),
    (24, 8),
    (26, 8),
    (35, 6),
    (42, 5),
    (52, 4),
    (70, 3),
    (80, 5),
    (104, 2),
    (MC_MAX_ROWS, 3),
)
# The Path-B operation's shapes.
PATHB_MIN_ROWS = 129
PATHB_MAX_ROWS = 448
PATHB_VOCAB = 200064

# The resolved operations, decided once per process.
_STATE: dict = {}
# Per device index: the MC partials workspace.
_WORKSPACES: dict = {}


def mc_op():
    """``mv2_minimax_m3::minimax_m31_softmax_mc`` when this build carries it, else None."""
    if "mc" not in _STATE:
        op = getattr(family_ops(), "minimax_m31_softmax_mc", None)
        _STATE["mc"] = op
        _STATE["mapk_ok"] = op is not None and "map_k" in str(op.default._schema)
    return _STATE["mc"]


def map_k(rows: int, bf16: bool) -> int:
    """Map slices per CTA (sweep at vocab 200064, 212 SMs, bitwise at every K): one slice up to 12 rows (the grid is
    already one wave), then 4 for fp32 logits (64 rows 35.8 -> 27.2 us per call, 80 rows 46.4 -> 34.2, 128 rows 75.2
    -> 54.2) and 2 for BF16 ones (64 rows 27.4 -> 21.5). 1 on a build whose op lacks map_k."""
    mc_op()
    if not _STATE.get("mapk_ok") or rows <= 12:
        return 1
    return 2 if bf16 else 4


def pathb_op():
    """``mv2_minimax_m3::minimax_m31_softmax_pathb`` when this build carries it, else None; never resolved inside a
    capture."""
    if "pathb" not in _STATE:
        if torch.cuda.is_current_stream_capturing():
            return None
        _STATE["pathb"] = getattr(family_ops(), "minimax_m31_softmax_pathb", None)
    return _STATE["pathb"]


def write_ctas(rows: int) -> int:
    """The MC kernel's write CTAs per row for a call of ``rows`` rows (1..MC_MAX_ROWS)."""
    for top, ctas in WRITE_CTAS_BY_ROWS:
        if rows <= top:
            return ctas
    return WRITE_CTAS_BY_ROWS[-1][1]


def partials_numel(rows: int, d: int) -> int:
    """fp32 elements of the MC partials for rows x d (one float2 per row and 8192-wide slice)."""
    return 2 * rows * ((d + SLICE - 1) // SLICE)


def prebuild(device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
    """Resolve both operations and allocate (once) the device's MC workspace; must run outside a graph capture.
    Returns the workspace, or None when the MC operation is not built or the stream is capturing."""
    pathb_op()
    if mc_op() is None:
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
            partials_numel(MC_MAX_ROWS, MAX_VOCAB), dtype=torch.float32, device=dev
        )
    return _WORKSPACES[dev.index]


def _temperature_args(temperature, logits: torch.Tensor):
    """``(temp_arr, temp_val)`` as both operations take FlashInfer's temperature, or None when it is outside their
    contract (anything but None, a Python number, or a contiguous fp32 [rows] tensor on logits' device)."""
    if temperature is None:
        return None, 1.0
    if isinstance(temperature, torch.Tensor):
        if (
            temperature.dtype != torch.float32
            or temperature.dim() != 1
            or temperature.shape[0] != logits.shape[0]
            or not temperature.is_contiguous()
            or temperature.device != logits.device
        ):
            return None
        return temperature, 0.0
    if isinstance(temperature, (int, float)) and not isinstance(temperature, bool):
        return None, float(temperature)
    return None


def bf16_ok(device: Optional[torch.device] = None) -> bool:
    """Whether this build's MC (and Path B) operation takes BF16 logits: probed once per process with a
    small call outside capture (a build without the BF16 path raises on the dtype check). False inside a capture
    before the probe ran."""
    if "bf16" in _STATE:
        return _STATE["bf16"]
    if torch.cuda.is_current_stream_capturing() or mc_op() is None:
        return False
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    ok = True
    try:
        part = prebuild(dev)
        x = torch.zeros((1, PATH_A_MIN_VOCAB), dtype=torch.bfloat16, device=dev)
        mc_op()(
            x,
            None,
            1.0,
            part,
            torch.empty((1, PATH_A_MIN_VOCAB), dtype=torch.float32, device=dev),
            1,
        )
        if pathb_op() is not None:
            xb = torch.zeros((PATHB_MIN_ROWS, PATHB_VOCAB), dtype=torch.bfloat16, device=dev)
            pathb_op()(
                xb,
                None,
                1.0,
                torch.empty((PATHB_MIN_ROWS, PATHB_VOCAB), dtype=torch.float32, device=dev),
            )
        torch.cuda.synchronize(dev)
    except RuntimeError as err:
        logger.info(
            f"[M3.1 DEP] SOFTMAX_MC: BF16 logits not supported by this build ({str(err)[:160]})"
        )
        ok = False
    _STATE["bf16"] = ok
    return ok


def _bf16_rows(logits: torch.Tensor) -> bool:
    return (
        logits.dtype == torch.bfloat16
        and logits.stride(1) == 1
        and logits.stride(0) >= logits.shape[1]
        and logits.stride(0) % 4 == 0
        and bf16_ok(logits.device)
    )


def route(rows: int, vocab: int) -> Optional[str]:
    """The operation a call of rows x vocab goes to ("pathb" / "mc"), or None for the stock call."""
    if PATHB_MIN_ROWS <= rows <= PATHB_MAX_ROWS and vocab == PATHB_VOCAB:
        return "pathb"
    if 1 <= rows <= MC_MAX_ROWS and PATH_A_MIN_VOCAB <= vocab <= MAX_VOCAB:
        return "mc"
    return None


def softmax_mc(
    logits: torch.Tensor, temperature: Union[torch.Tensor, float, None]
) -> Optional[torch.Tensor]:
    """The sampler's softmax override: FlashInfer's softmax of fp32 logits [rows, vocab] at ``temperature`` bit for
    bit, or None (stock FlashInfer)."""
    if (
        not isinstance(logits, torch.Tensor)
        or not logits.is_cuda
        or logits.dim() != 2
        or not ((logits.dtype == torch.float32 and logits.is_contiguous()) or _bf16_rows(logits))
        or logits.shape[1] % 4 != 0
        or logits.data_ptr() % 16 != 0
    ):
        return None
    rows, vocab = logits.shape
    path = route(rows, vocab)
    temps = None if path is None else _temperature_args(temperature, logits)
    if temps is None:
        return None
    temp_arr, temp_val = temps
    if path == "pathb":
        op = pathb_op()
        if op is None:
            return None
        out = torch.empty(logits.shape, dtype=torch.float32, device=logits.device)
        op(logits, temp_arr, temp_val, out)
        return out
    op = mc_op()
    partials = None if op is None else prebuild(logits.device)
    if partials is None:
        return None
    out = torch.empty(logits.shape, dtype=torch.float32, device=logits.device)
    k = map_k(rows, logits.dtype == torch.bfloat16)
    if k > 1:
        op(logits, temp_arr, temp_val, partials, out, write_ctas(rows), k)
    else:
        op(logits, temp_arr, temp_val, partials, out, write_ctas(rows))
    return out


def engagement() -> str:
    """The log line's state: what the override takes in this process."""
    if mc_op() is None:
        return "not taken: the op is not built; stock FlashInfer softmax"
    mapk = (
        "4 (fp32) / 2 (BF16) Map slices per CTA past 12 rows"
        if _STATE.get("mapk_ok")
        else "one Map slice per CTA (op without map_k)"
    )
    return (
        f"engaged (MC at 1..{MC_MAX_ROWS} rows, {mapk}; "
        f"Path B at {PATHB_MIN_ROWS}..{PATHB_MAX_ROWS} rows)"
    )


def log_engagement() -> None:
    logger.info(f"[M3.1 DEP] SOFTMAX_MC: {engagement()}")
