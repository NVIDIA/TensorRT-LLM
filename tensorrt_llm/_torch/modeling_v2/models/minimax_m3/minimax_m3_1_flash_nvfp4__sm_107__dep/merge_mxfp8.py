# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_MERGE_MXFP8: the o_proj of a layer LC2 serves takes its MXFP8 activation from the decode instead of quantizing.

Given the hand-off buffers, LC2's merge also writes each output row's MXFP8 form (E4M3 rows + UE8M0 scales in the
128x4-swizzled layout of ``trtllm::mxfp8_quantize(x, True)``): bitwise that quantize on every row of the step, and
bitwise FlashInfer's CuTe DSL quantize, the other tactic of the decode-graph ``mxfp8_quantize_gemm_autotuned``.
``lc2_decode.dep_lc2_decode`` publishes the pair in ``SLOT`` keyed by its output; ``DepMergeMxfp8LinearMethod`` takes
it when its input is that output and runs the GEMM the stock apply would run on the same operands
(``mxfp8_gemm_autotuned``, the same op key and tactics, in decode graphs). Every take clears the slot, and so does
every decode call; a miss is the stock apply. Each rank logs once per step width whether its o_proj took the hand-off
or missed a published one.

The step's scales fill whole 128-row tiles; LC2 does not write the rows past the step's (the quantize zero-fills them).
They scale only GEMM rows past the step's, which are not stored.

DEP_PROJ_CUTE: where DEP_PROJ_PIN engages the table for the projection (qkv_proj and o_proj, through their hand-offs),
the GEMM runs the pinned CuTe DSL tactic itself rather than the backend the decode-graph AutoTuner picked for the
bucket, which profiles with the weight L2-resident and can pick CUTLASS. Every FlashInfer CUTLASS tactic and the pinned
tactic write the same output bit for bit at these shapes, so only the time changes.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch

from tensorrt_llm._torch.custom_ops import torch_custom_ops as _tco
from tensorrt_llm._torch.custom_ops.torch_custom_ops import mxfp8_gemm_autotuned
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm import (
    mxfp8_cute_pinned_tactics as _pin,
)
from tensorrt_llm._torch.modules import linear as _linear
from tensorrt_llm._torch.modules.linear import Linear, MXFP8LinearMethod
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm._utils import mpi_rank
from tensorrt_llm.logger import logger

from . import gemm_provider as _provider
from . import oskn as _oskn

# The (outcome, detail) pairs already logged: one line per distinct step width an o_proj takes or misses the hand-off.
_LOGGED: set = set()


def _log_once(outcome: str, detail: str) -> None:
    if (outcome, detail) not in _LOGGED:
        _LOGGED.add((outcome, detail))
        logger.info(f"[M3.1 DEP] DEP_MERGE_MXFP8 {outcome}: {detail}")


#: The module attribute holding a projection's frozen pinned tactics (``mxfp8_cute_pinned_tactics.PinnedGemm``) for
#: its stock-apply calls: set at install by DEP_PROJ_PIN / DEP_DENSE_PIN.
STOCK_PIN_ATTR = "_m31_stock_pin"


def is_stock_mxfp8(method) -> bool:
    """Whether ``method`` is the stock MXFP8 apply: TRT-LLM's MXFP8LinearMethod, or the one a pin gave a plain
    projection (StockPinnedMxfp8LinearMethod, the stock apply at the frozen pinned tactic). A hand-off install takes
    either; the pin's handle stays on the module for the hand-off method's stock branch."""
    return type(method) in (MXFP8LinearMethod, StockPinnedMxfp8LinearMethod)


def stock_pinned(module: torch.nn.Module) -> bool:
    """Whether ``module``'s method consumes a frozen pinned-tactic handle (``set_stock_pin`` took)."""
    return STOCK_PIN_ATTR in module.__dict__ and isinstance(
        getattr(module, "quant_method", None), StockPinnedMxfp8LinearMethod
    )


def set_stock_pin(module: torch.nn.Module, handle: Optional[_pin.PinnedGemm]) -> Optional[str]:
    """Freeze ``handle`` as ``module``'s pinned tactics for its calls outside the MXFP8 hand-off (None clears it).
    A plain MXFP8LinearMethod projection takes StockPinnedMxfp8LinearMethod (the hand-off methods already consult
    the handle). Returns why ``module`` runs no pinned tactic (no handle, or a method that does not consult it), or
    None when its method consumes the handle."""
    if handle is None:
        module.__dict__.pop(STOCK_PIN_ATTR, None)
        return "no pinned tactic (the table is off, or not SM107)"
    method = getattr(module, "quant_method", None)
    if type(method) is MXFP8LinearMethod:
        method.__class__ = StockPinnedMxfp8LinearMethod
    elif not isinstance(method, StockPinnedMxfp8LinearMethod):
        return f"quant method {type(method).__name__} does not take the stock-apply pin"
    module.__dict__[STOCK_PIN_ATTR] = handle
    return None


#: LC2's output row at the attention-DP geometry: 4 KV heads x 16 query heads x head_dim 128.
WIDTH = 4 * 16 * 128
#: LC2's widest step (lc2_decode.MAX_ROWS).
MAX_ROWS = 448


def scale_bytes(rows: int, width: int = WIDTH) -> int:
    """The swizzled UE8M0 scales of ``rows`` rows of ``width``: whole 128-row tiles of whole 4-scale columns."""
    return (rows + 127) // 128 * 128 * ((width // 32 + 3) // 4 * 4)


class HandoffSlot:
    """The MXFP8 form of one BF16 output, for the next MXFP8 linear whose input is that output."""

    def __init__(self):
        self.pending: Optional[Tuple[int, int, torch.Tensor, torch.Tensor]] = None

    def publish(self, x: torch.Tensor, q8: torch.Tensor, sf: torch.Tensor) -> None:
        self.pending = (x.data_ptr(), x.shape[0], q8, sf)

    def clear(self) -> None:
        self.pending = None

    def take(self, x: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """(E4M3 rows, scales) if ``x`` is the published output, of the E4M3 rows' shape, else None; clears the
        slot."""
        pending, self.pending = self.pending, None
        if pending is None or x.dim() != 2:
            return None
        ptr, rows, q8, sf = pending
        if x.data_ptr() != ptr or x.shape[0] != rows or x.shape[1] != q8.shape[1]:
            return None
        return q8, sf


SLOT = HandoffSlot()

# Per device: (E4M3 [MAX_ROWS, WIDTH], scales of MAX_ROWS rows), allocated outside graph capture.
_BUFFERS: dict = {}


def reserve(device: torch.device) -> int:
    """Allocate the hand-off buffers on ``device`` (scales zeroed) once, outside any graph capture; returns their
    bytes."""
    if device not in _BUFFERS:
        _BUFFERS[device] = (
            torch.empty((MAX_ROWS, WIDTH), dtype=torch.float8_e4m3fn, device=device),
            torch.zeros((scale_bytes(MAX_ROWS),), dtype=torch.uint8, device=device),
        )
    q8, sf = _BUFFERS[device]
    return q8.numel() + sf.numel()


def buffers(rows: int, device: torch.device) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The (q8, sf) views a decode step of ``rows`` rows writes on ``device``, or None when none are reserved there."""
    full = _BUFFERS.get(device)
    if full is None or rows > MAX_ROWS:
        return None
    return full[0][:rows], full[1][: scale_bytes(rows)]


#: The unified MXFP8 backend the frozen handles stand in for.
_CUTE_DSL = ("flashinfer_cute_dsl",)


def _log_declined(handle, why: str) -> None:
    """One line per rank and projection the first time its handle is declined for ``why``."""
    key = ("handle declined", handle.caller, why)
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            f"[M3.1 DEP] rank {mpi_rank()}: {handle.caller}: frozen handle declined: {why}; stock route"
        )


class StockPinnedMxfp8LinearMethod(MXFP8LinearMethod):
    """MXFP8LinearMethod whose calls take the projection's frozen pinned tactics (``STOCK_PIN_ATTR``, set at install
    by DEP_PROJ_PIN / DEP_DENSE_PIN / DEP_LOW_M) where they cover the call; every other call is the stock apply. An
    installed pin gives a plain MXFP8 projection this class, and DepMergeMxfp8LinearMethod's calls outside its
    hand-off take the same route."""

    def _takes_flashinfer(self) -> bool:
        """Whether ``MXFP8LinearMethod.apply`` runs this call's GEMM on FlashInfer's MXFP8 runner."""
        return self.backend == "flashinfer" or (
            self.backend == "auto"
            and not is_torch_compiling()
            and (
                _linear._FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.get()
                or (
                    self._flashinfer_autotuned
                    and _linear._FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.get()
                )
            )
        )

    def _handle_route_open(
        self,
        module: Linear,
        handle,
        act: Optional[torch.Tensor] = None,
        act_sf: Optional[torch.Tensor] = None,
        rows: int = 0,
    ) -> bool:
        """Whether a call of ``rows`` rows (or of the MXFP8 rows ``act`` / ``act_sf``) may take the frozen ``handle``:
        only where the stock apply would run FlashInfer's CuTe DSL GEMM, as the fork point's pins and low-M route ran
        inside that runner. Outside the autotuner's passes and torch.compile:

        * the engine's unified MXFP8 choice (``uses_mxfp8_backend_autotune``, decode-graph capture): only when
          "flashinfer_cute_dsl" is an allowed backend of ``module`` and the tuned selection of this call's bucket is
          one of its tactics (an untuned bucket or another backend keeps the stock route);
        * FlashInfer's runner (``backend == "flashinfer"``, or the auto backend autotuned in decode-graph capture):
          when the module allows "flashinfer_cute_dsl"."""
        if is_torch_compiling() or _linear._FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.get():
            return False
        allowed = tuple(getattr(module, "mxfp8_allowed_backends", None) or _CUTE_DSL)
        if self.uses_mxfp8_backend_autotune:
            if _CUTE_DSL[0] not in allowed:
                _log_declined(handle, f"allowed backends {allowed}")
                return False
            m = rows if act is None else int(act.shape[0])
            k = int(module.weight.shape[1])
            if act is None:
                # Shapes only (no quantize launch): the tuner keys on the bucket.
                act = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=module.weight.device)
                act_sf = torch.empty(
                    (scale_bytes(m, k),), dtype=torch.uint8, device=module.weight.device
                )
            from tensorrt_llm._torch.custom_ops.mxfp8_gemm import MXFP8GemmUnifiedRunner

            tactic = _tco._choose_mxfp8_tactic(
                _tco._MXFP8_GEMM_AUTOTUNED_OP,
                MXFP8GemmUnifiedRunner(module.dtype, allowed),
                [act, act_sf, module.weight, module.weight_scale],
                tune=False,
            )
            backend = tactic[0] if isinstance(tactic, tuple) and tactic else None
            if backend != _CUTE_DSL[0]:
                _log_declined(handle, f"the unified selection is {backend or 'untuned'}")
                return False
            return True
        if not (
            self.backend == "flashinfer"
            or (
                self.backend == "auto"
                and _linear._FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.get()
                and self._flashinfer_autotuned
            )
        ):
            return False
        if _CUTE_DSL[0] not in allowed:
            _log_declined(handle, f"allowed backends {allowed}")
            return False
        return True

    def _stock_pinned(
        self, module: Linear, input: torch.Tensor, bias: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """A call outside the hand-off of a projection with frozen pinned tactics (``STOCK_PIN_ATTR``): the stock
        apply's quantize, then the handle's GEMM where the stock apply would run FlashInfer's CuTe DSL GEMM
        (``_handle_route_open``): the pinned tactic from the handle's row floor, FlashInfer's SM100 low-M runner below
        it up to 32 rows (the fork point's engine route for an opted-in model); None elsewhere (the stock apply)."""
        handle = module.__dict__.get(STOCK_PIN_ATTR)
        if (
            handle is None
            or not self.use_cutlass
            or input.dim() != 2
            or not handle.covers(int(input.shape[0]))
            or not self._handle_route_open(module, handle, rows=int(input.shape[0]))
        ):
            return None
        act_e4m3, act_sf = _linear.mxfp8_quantize_activation(input.contiguous())
        output = handle.run(act_e4m3, act_sf, module.weight, module.weight_scale, module.dtype)
        if output is None:
            return None
        return output if bias is None else output + bias

    def apply(self, module: Linear, input: torch.Tensor, bias: Optional[torch.Tensor]):
        output = self._stock_pinned(module, input, bias)
        return output if output is not None else super().apply(module, input, bias)


class DepMergeMxfp8LinearMethod(StockPinnedMxfp8LinearMethod):
    """MXFP8LinearMethod that runs its GEMM on the decode's MXFP8 hand-off when its input is the published LC2 output
    (the operands the stock apply would quantize, bit for bit); every other call is the stock apply. The GEMM half
    below is ``MXFP8LinearMethod.apply``'s; a change there must be made here too. A subclass takes another producer's
    hand-off by naming its slot, consumer, producer and log."""

    slot = SLOT
    consumer = "o_proj"
    producer = "decode"
    _log = staticmethod(_log_once)
    #: Set by a subclass for the call in flight when its layer's router fold GEMM runs beside this GEMM (the
    #: provider's low-M route then takes its beside-the-fold bands).
    beside_fold = False
    #: Set by a subclass for the call in flight when the GEMM's dependent reads nothing before its own PDL wait that
    #: this GEMM or a kernel beside it writes (the provider's early release).
    early_release = False

    def apply(self, module: Linear, input: torch.Tensor, bias: Optional[torch.Tensor]):
        pending = self.slot.pending
        prequant = self.slot.take(input) if pending is not None else None
        if pending is not None and prequant is None:
            self._log(
                "missed",
                f"{self.consumer} input {tuple(input.shape)} is not the {pending[1]}-row "
                f"{self.producer} output",
            )
        if prequant is None or not self.use_cutlass:
            # the stock apply, at the frozen pinned tactic where it covers the call
            return super().apply(module, input, bias)
        act_e4m3, act_sf = prequant
        # DEP_OSKN: an installed o_proj's zeroed output slot of the armed step (None elsewhere).
        zeroed = _oskn.slot(module, int(act_e4m3.shape[0]))
        # DEP_GEMM_PROVIDER first (o_proj / shared gate_up at the decode rows); None outside its routes.
        output = _provider.run(
            act_e4m3,
            act_sf,
            module.weight,
            module.weight_scale,
            module.dtype,
            zeroed,
            beside_fold=self.beside_fold,
            early_release=self.early_release,
        )
        via = ""
        if output is not None:
            via = (
                " (DEP_OSKN: split-K 2 into the zeroed slot)"
                if zeroed is not None and output.data_ptr() == zeroed.data_ptr()
                else " (DEP_GEMM_PROVIDER)"
            )
        # None outside DEP_PROJ_PIN's engagement of this projection, or for a shape / bucket the table does not hold.
        if output is None:
            output = _pin.run(act_e4m3, act_sf, module.weight, module.weight_scale, module.dtype)
            via = " (DEP_PROJ_CUTE: the pinned CuTe DSL tactic)" if output is not None else ""
        # Where FlashInfer's runner would run the GEMM: the projection's frozen handle (its pinned tactic, or
        # FlashInfer's SM100 low-M runner up to 32 rows), as on the stock branch.
        handle = module.__dict__.get(STOCK_PIN_ATTR)
        if (
            output is None
            and handle is not None
            and handle.covers(int(act_e4m3.shape[0]))
            and self._handle_route_open(module, handle, act_e4m3, act_sf)
        ):
            output = handle.run(act_e4m3, act_sf, module.weight, module.weight_scale, module.dtype)
            via = " (the frozen pinned handle)" if output is not None else ""
        self._log(
            "taken",
            f"{self.consumer} GEMM on the {self.producer}'s MXFP8 rows, {input.shape[0]} rows"
            + via,
        )
        if output is not None:
            return output if bias is None else output + bias
        if self.uses_mxfp8_backend_autotune:
            # Profiling is controlled by flashinfer_mxfp8_autotune.
            output = mxfp8_gemm_autotuned(
                act_e4m3,
                act_sf,
                module.weight,
                module.weight_scale,
                module.dtype,
                module.mxfp8_allowed_backends,
            )
        else:
            if self._takes_flashinfer():
                flashinfer_mxfp8 = self._flashinfer_mxfp8
                assert flashinfer_mxfp8 is not None
                output = flashinfer_mxfp8(
                    act_e4m3, act_sf, module.weight, module.weight_scale, module.dtype
                )
            else:
                gemm = (
                    torch.ops.trtllm.mxfp8_mxfp8_gemm_autotuned
                    if self.needs_native_autotune
                    else torch.ops.trtllm.mxfp8_mxfp8_gemm
                )
                output = gemm(
                    act_e4m3,
                    act_sf,
                    module.weight,
                    module.weight_scale,
                    module._mxfp8_alpha,
                    module.dtype,
                )
        if bias is not None:
            output = output + bias
        return output


def install(layers: Iterable[torch.nn.Module], serves) -> int:
    """Swap to ``DepMergeMxfp8LinearMethod`` the MXFP8 o_proj of each layer whose attention ``serves(attn)`` (LC2's
    decode hook is set); returns how many carry it, including any an earlier call swapped."""
    count = 0
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None or not serves(attn):
            continue
        method = getattr(getattr(attn, "o_proj", None), "quant_method", None)
        if is_stock_mxfp8(method):
            method.__class__ = DepMergeMxfp8LinearMethod
        if type(method) is DepMergeMxfp8LinearMethod:
            count += 1
    return count
