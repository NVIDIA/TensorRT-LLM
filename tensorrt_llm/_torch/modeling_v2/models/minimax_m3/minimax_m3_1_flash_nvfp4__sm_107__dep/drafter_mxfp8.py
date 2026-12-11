# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_DRAFTER_MXFP8: the DSpark drafter's four decoder-layer projections as MXFP8 GEMMs (vLLM's DEP drafter layout).

The drafter checkpoint ships qkv / o / gate_up / down as MXFP8 (E4M3 codes, one UE8M0 scale per 32 columns, dynamic
activation) and the stock drafter dequantizes them to BF16 at load, so every decode pass streams twice the weight bytes.
vLLM's DEP drafter runs them as MXFP8 GEMMs; this does the same on this target's kernels:

* qkv_proj / o_proj / gate_up_proj: ``trtllm::mxfp8_quantize`` of the BF16 rows + the family cuBLASLt MXFP8 GEMM at
  ``gemm_provider.CUBLASLT_ALGO66``;
* down_proj: the MLP's SwiGLU-OAI by ``swiglu_mxfp8`` (``silu_and_mul`` bit for bit, plus the MXFP8 form of its output)
  feeding the same cuBLASLt GEMM.

The weights' MXFP8 form is recovered from the BF16 weights (``ops.mxfp8_recover``: exact, checked to dequantize back to
the same BF16 bits, else the projection stays BF16); the BF16 weights stay for the rows this does not take and for the
context K/V projection, which keeps its fused BF16 weight. fc, the Markov / confidence heads and the LM heads are BF16
in the checkpoint and stay so. Rows: 1..MAX_ROWS (the draft block rows of a decode step, 7 per request, up to 64
requests a rank); LoRA, bias, under torch.compile, or a GEMM that declines run the stock BF16 path. From MIN_ROWS
rows the GEMM is cuBLASLt (MXFP8 quantize + cuBLASLt against the BF16 GEMM per projection at 336 / 392 / 448 rows,
cold weights: qkv -4.7 / -3.4 / -2.3, o -1.8 / -6.9 / -5.5, gate_up -6.6 / -7.1 / -11.1, down -4.3 / -9.9 / -6.8 us;
every measured row count from 133 to 448 wins on all four). Below MIN_ROWS it is FlashInfer's CuTe DSL MXFP8 GEMM at
its default tactic (non-split-K, deterministic; cuBLASLt's algorithm streams the weight slower than the BF16 GEMM
there) or the faster forms below: five-layer drafter chain against the BF16 projections, -58 / -51 / -68 / -73 us a
step at 7 / 14 / 21 / 28 rows.

The output is not the BF16 GEMM's (the MXFP8 activation: rel-L2 about 2.7e-2 against it): drafter-only precision,
gated on the natural acceptance length.
Engagement: the install line and one "[M3.1 DEP] MXDRAFT_DEP taken" line per projection kind and row count, from the
code doing the work.

Low-M and split-K forms (each keeps the same MXFP8 operands; the numerics of each are stated with it):

* DEP_DRAFT_SPLITK: the o_proj [6144, 8192] and down_proj [6144, 12288] (N / 128 = 48 output tiles leave cuBLASLt
  algo 66 bound by per-SM ingress at 48 CTAs) as the SM107 CuTe DSL MXFP8 GEMM with 2-way split-K at
  SPLITK_MIN_ROWS..SPLITK_MAX_ROWS (``gemm_provider.RUBIN_SPLIT_K2``: the two K halves reduce in a fixed order; one
  more bf16 rounding, rel-L2 2.9e-3 / 3.5e-3 against algo 66). The o_proj takes it only into an output its producer
  zero-filled (DRAFT_SPLITK_ZFOLD). With the FA4 window attention on the DEP4 accuracy pair: GSM8K strict 0.9659 vs
  0.9659, natural acceptance length on GSM8K -0.8 %. In-model drafter chain at 80 rows: 373.0 us a step against 389.6.
* DRAFT_SPLITK_ZFOLD: the kernel that writes a split-K GEMM's operand (``swiglu_mxfp8`` for down_proj,
  ``quantize_rows_mxfp8`` for o_proj) also zero-fills the GEMM's output, so the runner's own fill launch (one graph
  node between producer and GEMM, which blocks the GEMM's early PDL launch) goes away; the same reduce into zeros.
* DRAFT_ROWS_MXFP8: a projection that quantizes its own BF16 input does it with ``quantize_rows_mxfp8`` (bit for bit
  ``trtllm::mxfp8_quantize(x, True)``, PDL-launched): -2.6 / -3.0 us a step at 70 / 56 rows.
* DRAFT_SPLITK_PRESTAGE (with PDL): the split-K GEMMs load the weight of their first PRESTAGE_STAGES pipeline stages
  before they wait on their producer (the weight is a parameter no kernel of the step writes): bit for bit.
* DEP_DRAFT_LOWM: below MIN_ROWS the o_proj, down_proj and qkv_proj run the family low-M MXFP8 kernel
  (``m31_lowm_mx``: cluster split-K with a fixed-order FP32 reduction, the weight staged in tensor memory before the
  wait): o_proj -2.7, down_proj -3.6..-3.2, qkv_proj -1.4..-0.8 us a call at 7..28 rows; natural acceptance length and
  GSM8K match the CuTe DSL route within noise.
* DEP_LOWM_PREWAIT16 / DEP_DRAFT_LOWM_PRESTAGE: where the low-M kernel declines, ``m31_prewait_mx`` (FlashInfer's own
  low-M configuration with the first ring stages loaded before the wait) and the low-M kernel at split-K 1 with its
  deepest ring: both bit for bit FlashInfer's CuTe DSL GEMM.
* DRAFT_GATEUP_PREWAIT / DRAFT_SWIGLU_EPI (with PDL): the gate_up_proj below MIN_ROWS takes the same pre-wait form,
  and at 1..``m31_prewait_mx.MAX_ROWS`` rows runs with the SwiGLU + MXFP8 epilogue (``m31_prewait_mx.run_swiglu``) in
  place of the gate_up GEMM + ``swiglu_mxfp8`` (the routed MXFP8 gate_up weight is reordered in 64-row blocks once at
  install; every other MXFP8 gate_up call reads its output as it is, ``gate_up_block``): bit for bit, -0.9..-1.4 us a
  layer.
* DRAFT_SF_EMPTY: the down chain's scale buffer is not zero-filled where ``swiglu_mxfp8`` writes every byte of it.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.logger import logger

from .. import m31_mxfp8_cublaslt as _cublaslt
from .. import m31_rubin_mxfp8 as _rubin
from ..ops.mxfp8_recover import mxfp8_from_bf16, swizzle_sf
from . import draft_norm_fold as _fold
from .gemm_provider import CUBLASLT_ALGO66, RUBIN_SPLIT_K2
from .merge_mxfp8 import HandoffSlot, scale_bytes
from .ops import m31_lowm_mx as _lowm
from .ops import m31_prewait_mx as _prewait

TAG = "[M3.1 DEP] MXDRAFT_DEP"
#: The drafter block rows on cuBLASLt (MIN_ROWS..MAX_ROWS) and the band's floor (every draft block, 7 rows a request).
MIN_ROWS, MAX_ROWS = 33, 448
LOW_MIN_ROWS = 1

#: (N, K) of the split-K projections (DEP_DRAFT_SPLITK) and the shapes that take it only into a producer-zeroed output.
SPLITK_SHAPES = {(6144, 8192): "o_proj", (6144, 12288): "down_proj"}
SPLITK_FOLD_ONLY = {(6144, 8192)}
#: The draft block rows the split-K tactic serves (5..18 requests a rank at block 7).
SPLITK_MIN_ROWS, SPLITK_MAX_ROWS = 35, 126
PRESTAGE_STAGES = 4
#: (N, K) -> (projection, rows from which the weight is not staged in tensor memory, or None): DEP_DRAFT_LOWM.
DRAFT_LOWM_SHAPES = {
    (6144, 8192): ("o_proj", None),
    (6144, 12288): ("down_proj", 17),
    (9216, 6144): ("qkv_proj", None),
}
#: (N, K) -> (projection, smallest rows, largest rows) of DEP_LOWM_PREWAIT16 on the drafter.
DRAFT_PREWAIT_SHAPES = {
    (6144, 8192): ("o_proj", 1, 32),
    (6144, 12288): ("down_proj", 1, 32),
    (9216, 6144): ("qkv_proj", 1, 32),
    (24576, 6144): ("gate_up_proj", 1, 32),
}
#: (N, K) -> (projection, smallest rows, largest rows) of DEP_DRAFT_LOWM_PRESTAGE.
DRAFT_PRESTAGE_SHAPES = {
    (9216, 6144): ("qkv_proj", 17, 32),
}
#: DRAFT_SWIGLU_EPI: the epilogue reads the BF16 stage with 4 warps up to this many rows (8 above).
SWIGLU_FOUR_WARP_ROWS = 24
#: The attribute of a routed gate_up projection whose MXFP8 weight DRAFT_SWIGLU_EPI reordered: the inverse permutation.
SWIGLU_EPI_ATTR = "_m31_draft_swiglu_epi_inverse"
_SWIGLU_EPI_TAG = "[M3.1 DEP] DRAFT_SWIGLU_EPI"
#: DRAFT_SWIGLU_EPI outside its rows: ``route_mlp`` asks its gate_up call for the MXFP8 GEMM output in the weight's
#: interleaved order ([0]) and learns whether it got it ([1]), so ``swiglu_mxfp8`` reads it without a gather launch.
_RAW_GATE_UP = [False, False]
#: The drafter MLPs (by id) whose gate_up weight DRAFT_SWIGLU_EPI reordered.
_SWIGLU_EPI_MLPS: set = set()
#: The attribute an installed projection / MLP carries.
ATTR = "_m31_dep_mxdraft"
#: DRAFT_NORM_MXFP8 (draft_norm_mxfp8.py): the MXFP8 form of a drafter add + RMSNorm's output, for the routed qkv_proj /
#: gate_up_proj whose input is that output; the projection kinds that take it.
NORM_SLOT = HandoffSlot()
NORM_KINDS = ("qkv_proj", "gate_up_proj")
#: DRAFT_MERGE_MXFP8 (draft_merge_mxfp8.py): the MXFP8 form of a drafter DFlash merge's output, for the routed o_proj
#: whose input is that output.
MERGE_SLOT = HandoffSlot()
MERGE_KIND = "o_proj"
#: DRAFT_COMBINE_MXFP8 (draft_attn_fa4.py): the MXFP8 rows of the drafter window attention's output, written by its
#: split-KV combine, for the routed o_proj whose input is that output; COMBINE_ZERO[0] is the o_proj's split-K output
#: that the same launch zero-filled (None when it zero-filled none).
COMBINE_SLOT = HandoffSlot()
COMBINE_ZERO: list = [None]
#: K -> N of every routed o_proj weight (the combine sizes the o_proj's split-K output from it).
O_PROJ_SHAPES: dict = {}

_LOGGED: set = set()


def scale_alloc(width: int):
    """The allocator of a ``swiglu_mxfp8`` scale buffer of ``width`` columns: ``torch.empty`` (no fill launch) where the
    kernel writes every byte (its rows' scales and the 128-row padding's zero rows, in whole 4-scale columns), else
    ``torch.zeros``."""
    return torch.empty if width % 128 == 0 else torch.zeros


def min_rows() -> int:
    """The smallest drafter block this routes."""
    return LOW_MIN_ROWS


def _log_once(kind: str, rows: int, how: str) -> None:
    key = (kind, rows)
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(f"{TAG} taken: {kind} rows={rows} via {how}")


def _how(rows: int) -> str:
    gemm = "CuTe DSL MXFP8 GEMM" if rows < MIN_ROWS else "cuBLASLt algo 66"
    return f"quantize_rows_mxfp8 (DRAFT_ROWS_MXFP8) + {gemm}"


def served(x: torch.Tensor) -> bool:
    """Whether a projection input is one this takes: contiguous 16-byte-aligned 2-D BF16 CUDA rows in the band."""
    return (
        isinstance(x, torch.Tensor)
        and not is_torch_compiling()
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and min_rows() <= x.shape[0] <= MAX_ROWS
    )


def splitk_taken(rows: int, w8: torch.Tensor, folded: bool = False) -> bool:
    """Whether ``gemm`` routes ``rows`` rows times ``w8`` to the split-K tactic (unless its runner then declines);
    ``folded``: into an output the producer zero-filled (the SPLITK_FOLD_ONLY shapes need it)."""
    if not SPLITK_MIN_ROWS <= rows <= SPLITK_MAX_ROWS:
        return False
    return _splitk_taken_shape(rows, (int(w8.shape[0]), int(w8.shape[1])), folded)


def _splitk_taken_shape(rows: int, shape: Tuple[int, int], folded: bool) -> bool:
    if not SPLITK_MIN_ROWS <= rows <= SPLITK_MAX_ROWS:
        return False
    return (
        shape in SPLITK_SHAPES
        and (shape not in SPLITK_FOLD_ONLY or folded)
        and not _rubin.declined(*shape)
    )


def splitk_output(rows: int, w8: torch.Tensor) -> Optional[torch.Tensor]:
    """DRAFT_SPLITK_ZFOLD: the uninitialized BF16 [rows, N] a split-K ``gemm`` of ``w8`` takes as its output once the
    kernel before it has zero-filled it; None when the GEMM does not take split-K."""
    if not splitk_taken(rows, w8, folded=True):
        return None
    return torch.empty((rows, int(w8.shape[0])), dtype=torch.bfloat16, device=w8.device)


def splitk_prestage() -> Optional[int]:
    """The split-K GEMM's ``pdl_prestage`` (None: plain launch)."""
    return PRESTAGE_STAGES if get_env_enable_pdl() else None


def combine_buffers(
    rows: int, width: int, device: torch.device
) -> Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
    """For DRAFT_COMBINE_MXFP8: (uninitialized E4M3 [rows, width], scales, the o_proj split-K output to zero-fill or
    None) when a routed o_proj takes [rows, width] rows, else None."""
    n = O_PROJ_SHAPES.get(width)
    if n is None or not min_rows() <= rows <= MAX_ROWS or width % 128 != 0:
        return None
    q8 = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=device)
    sf = torch.empty(scale_bytes(rows, width), dtype=torch.uint8, device=device)
    zero = (
        torch.empty((rows, n), dtype=torch.bfloat16, device=device)
        if _splitk_taken_shape(rows, (n, width), folded=True)
        else None
    )
    return q8, sf, zero


def gemm(
    act_e4m3: torch.Tensor,
    act_sf: torch.Tensor,
    w8: torch.Tensor,
    w_sf: torch.Tensor,
    zeroed_output: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """[m, k] x [n, k]^T in BF16: the family cuBLASLt MXFP8 GEMM at algo 66 from MIN_ROWS rows, FlashInfer's CuTe DSL
    MXFP8 GEMM below (the low-M kernel first, DEP_DRAFT_LOWM, then its bit-for-bit forms DEP_LOWM_PREWAIT16 and
    DEP_DRAFT_LOWM_PRESTAGE where they serve); None when declined / not built.
    ``zeroed_output`` (from ``splitk_output``, zero-filled by the producer of ``act_e4m3``) is the split-K tactic's
    output; other paths ignore it."""
    rows = act_e4m3.shape[0]
    if rows < MIN_ROWS:
        lowm = DRAFT_LOWM_SHAPES.get((int(w8.shape[0]), int(w8.shape[1])))
        if lowm is not None:
            out = _lowm.run(
                act_e4m3,
                act_sf,
                w8,
                w_sf,
                TAG + " DEP_DRAFT_LOWM",
                staged=lowm[1] is None or rows < lowm[1],
            )
            if out is not None:
                return out
        pre = DRAFT_PREWAIT_SHAPES.get((int(w8.shape[0]), int(w8.shape[1])))
        if pre is not None and pre[1] <= rows <= pre[2] and get_env_enable_pdl():
            out = _prewait.run(act_e4m3, act_sf, w8, w_sf, TAG + " DEP_LOWM_PREWAIT16")
            if out is not None:
                return out
        band = DRAFT_PRESTAGE_SHAPES.get((int(w8.shape[0]), int(w8.shape[1])))
        if band is not None and band[1] <= rows <= band[2]:
            out = _lowm.run(
                act_e4m3, act_sf, w8, w_sf, TAG + " DEP_DRAFT_LOWM_PRESTAGE", deep_ring=True
            )
            if out is not None:
                return out
        return _cute_gemm(act_e4m3, act_sf, w8, w_sf)
    if splitk_taken(rows, w8, folded=zeroed_output is not None):
        kw = {} if zeroed_output is None else {"zeroed_output": zeroed_output}
        prestage = splitk_prestage()
        if prestage is not None:
            kw["pdl_prestage"] = prestage
        out = _rubin.run(
            act_e4m3, act_sf, w8, w_sf, RUBIN_SPLIT_K2, TAG + " DEP_DRAFT_SPLITK", **kw
        )
        if out is not None:
            return out
    return _cublaslt.run(act_e4m3, act_sf, w8, w_sf, CUBLASLT_ALGO66, TAG)


# Per routed weight shape [N, K]: the frozen low-M handle (``mxfp8_cute_pinned_tactics.PinnedGemm``) the CuTe DSL
# fallback takes, set at install by low_m_pin.
_LOW_M: dict = {}


def set_low_m(n: int, k: int, handle) -> None:
    """Freeze ``handle`` as the CuTe DSL fallback's low-M route for the routed [n, k] weights (None clears it)."""
    if handle is None:
        _LOW_M.pop((int(n), int(k)), None)
    else:
        _LOW_M[(int(n), int(k))] = handle


def _cute_gemm(
    act_e4m3: torch.Tensor, act_sf: torch.Tensor, w8: torch.Tensor, w_sf: torch.Tensor
) -> Optional[torch.Tensor]:
    """FlashInfer's CuTe DSL MXFP8 GEMM at its default tactic, or None where it is unavailable or raises eagerly."""
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import (
        IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE,
        FlashInferMXFP8GemmRunner,
    )

    if not IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE:
        return None
    # The projection's low-M handle (frozen at install by low_m_pin): FlashInfer's SM100 low-M runner up to 32 rows.
    handle = _LOW_M.get((int(w8.shape[0]), int(w8.shape[1])))
    if handle is not None and handle.covers(int(act_e4m3.shape[0])):
        out = handle.run(act_e4m3, act_sf, w8, w_sf, torch.bfloat16)
        if out is not None:
            return out
    try:
        return FlashInferMXFP8GemmRunner(torch.bfloat16).forward(
            [act_e4m3, act_sf, w8, w_sf], tactic=FlashInferMXFP8GemmRunner.CUTE_DSL
        )
    except Exception as err:  # noqa: BLE001 - eager probe: the projection keeps the BF16 path
        if torch.cuda.is_current_stream_capturing():
            raise
        logger.warning(f"{TAG}: CuTe DSL MXFP8 GEMM declined: {type(err).__name__}: {err}")
        return None


def _lowm_staged(w8: torch.Tensor, rows: int) -> bool:
    """Whether DEP_DRAFT_LOWM stages the weight of ``w8`` at ``rows`` rows (DRAFT_LOWM_SHAPES)."""
    lowm = DRAFT_LOWM_SHAPES.get((int(w8.shape[0]), int(w8.shape[1])))
    return lowm is None or lowm[1] is None or rows < lowm[1]


def _fold_producer(module, act, act_sf, w8, w_sf) -> Optional[torch.Tensor]:
    """DRAFT_NORM_FOLD: the low-M GEMM with the NORM_FOLD epilogue when the norm before ``module`` armed it."""
    rows = int(act.shape[0])
    if rows >= MIN_ROWS or (int(w8.shape[0]), int(w8.shape[1])) not in DRAFT_LOWM_SHAPES:
        return None
    return _fold.run_producer(module, act, act_sf, w8, w_sf, _lowm_staged(w8, rows))


def rows_kernel():
    """``quantize_rows_mxfp8``, imported on first use."""
    from ..kernels.megamoe.swiglu_mxfp8 import quantize_rows_mxfp8

    return quantize_rows_mxfp8


def quantize_gemm(x: torch.Tensor, w8: torch.Tensor, w_sf: torch.Tensor) -> Optional[torch.Tensor]:
    """The MXFP8 form of BF16 rows ``x`` (bit for bit ``trtllm::mxfp8_quantize(x, True)``, swizzled scales) times the
    MXFP8 weight: by ``quantize_rows_mxfp8`` (and, where the GEMM takes split-K, the zero-fill of its output in the same
    launch, DRAFT_SPLITK_ZFOLD), else, for a width that is not a multiple of 128, by the C++ op."""
    rows, width = int(x.shape[0]), int(x.shape[1])
    if width % 128 != 0:
        act, act_sf = torch.ops.trtllm.mxfp8_quantize(x, True)
        return gemm(act, act_sf, w8, w_sf)
    zero = splitk_output(rows, w8)
    act = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=x.device)
    act_sf = torch.empty(scale_bytes(rows, width), dtype=torch.uint8, device=x.device)
    rows_kernel()(
        x, act, act_sf, enable_pdl=get_env_enable_pdl(), **({} if zero is None else {"zero": zero})
    )
    if zero is None:
        return gemm(act, act_sf, w8, w_sf)
    out = gemm(act, act_sf, w8, w_sf, zeroed_output=zero)
    if isinstance(out, torch.Tensor) and out.data_ptr() == zero.data_ptr():
        _log_once(
            f"[{w8.shape[0]}, {w8.shape[1]}] (DRAFT_SPLITK_ZFOLD)",
            rows,
            "split-K output zero-filled by quantize_rows_mxfp8 (no fill launch)",
        )
    return out


def swiglu_kernel():
    """``swiglu_mxfp8``, imported on first use."""
    from ..kernels.megamoe.swiglu_mxfp8 import swiglu_mxfp8

    return swiglu_mxfp8


def swiglu_constants(mlp) -> Tuple[float, float, Optional[float]]:
    """(alpha, beta, limit) as ``torch.ops.trtllm.silu_and_mul`` applies the GatedMLP's SwiGLU settings."""
    alpha = 1.0 if mlp.swiglu_alpha is None else float(mlp.swiglu_alpha)
    beta = 0.0 if mlp.swiglu_beta is None else float(mlp.swiglu_beta)
    limit = mlp.swiglu_limit
    return alpha, beta, (float(limit) if limit is not None and limit > 0.0 else None)


def weight_form(linear) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(E4M3 codes, swizzled UE8M0 scales) of a bias-free BF16 projection whose weight is exactly an MXFP8
    dequantization with a K / 32 that is a multiple of 4, else None."""
    weight = getattr(linear, "weight", None)
    if weight is None or getattr(linear, "bias", None) is not None or weight.dim() != 2:
        return None
    if weight.shape[1] % 128 != 0:
        return None
    rec = mxfp8_from_bf16(weight.data)
    if rec is None:
        return None
    return rec[0], swizzle_sf(rec[1])


def route_linear(linear, kind: str) -> bool:
    """Wrap ``linear.apply_linear`` so the rows ``served`` admits take the MXFP8 GEMM; returns whether it is routed."""
    if getattr(linear, ATTR, None) is not None:
        return True
    form = weight_form(linear)
    if form is None:
        return False
    w8, w_sf = form
    original = linear.apply_linear

    slot, producer = (
        (NORM_SLOT, "norm")
        if kind in NORM_KINDS
        else (MERGE_SLOT, "merge")
        if kind == MERGE_KIND
        else (None, None)
    )
    item = "DRAFT_NORM_MXFP8" if producer == "norm" else "DRAFT_MERGE_MXFP8"

    def apply_linear(input, bias, lora_params=None, layer_idx=None, *, _o=original):
        out = _mxfp8_apply(input, bias, lora_params)
        if out is None:
            return _o(input, bias, lora_params, layer_idx)
        inverse = linear.__dict__.get(SWIGLU_EPI_ATTR)
        if inverse is None:
            return out
        if _RAW_GATE_UP[0]:
            _RAW_GATE_UP[1] = True
            return out
        # DRAFT_SWIGLU_EPI reordered the MXFP8 weight's rows: put the output columns back in gate | up order
        return out.index_select(-1, inverse)

    def _mxfp8_apply(input, bias, lora_params, *, _w8=w8, _sf=w_sf):
        if bias is None and not lora_params and served(input):
            rows = int(input.shape[0])
            combined = COMBINE_SLOT.take(input) if kind == MERGE_KIND else None
            if combined is not None:
                zero, COMBINE_ZERO[0] = COMBINE_ZERO[0], None
                out = (
                    _fold_producer(linear, *combined, _w8, _sf)
                    if zero is None and kind == MERGE_KIND
                    else None
                )
                if out is None:
                    out = gemm(*combined, _w8, _sf, zeroed_output=zero)
                if out is not None:
                    _log_once(
                        f"{kind} (DRAFT_COMBINE_MXFP8)",
                        rows,
                        "the attention combine's MXFP8 rows"
                        + (" + its zero-filled split-K output" if zero is not None else "")
                        + " + "
                        + _how(rows).split(" + ")[1],
                    )
                    return out
            handoff = slot.take(input) if slot is not None else None
            out = None
            if handoff is not None and slot is NORM_SLOT:
                # DRAFT_NORM_FOLD: the hand-off is a folded norm's (rows without the row scale)
                rec = _fold.pending(input)
                if rec is not None:
                    out = (
                        _fold.run_rstd(*handoff, _w8, _sf, rec, staged=_lowm_staged(_w8, rows))
                        if kind == "qkv_proj"
                        else None
                    )
                    if out is None:
                        handoff = _fold.materialize(input)
                    else:
                        _fold.clear_pending("qkv_proj ROW_RSTD", rows)
                        return out
            elif handoff is not None and kind == MERGE_KIND:
                out = _fold_producer(linear, *handoff, _w8, _sf)
            if out is None and handoff is not None:
                out = gemm(*handoff, _w8, _sf)
            if out is not None:
                _log_once(
                    f"{kind} ({item})",
                    rows,
                    f"{producer} hand-off + " + _how(rows).split(" + ")[1],
                )
                return out
            if kind == MERGE_KIND and _fold.armed_for(linear, rows):
                act, act_sf = torch.ops.trtllm.mxfp8_quantize(input, True)
                out = _fold_producer(linear, act, act_sf, _w8, _sf)
                if out is not None:
                    return out
            out = quantize_gemm(input, _w8, _sf)
            if out is not None:
                _log_once(kind, rows, _how(rows))
                return out
        return None

    linear.__dict__[ATTR] = (w8, w_sf)
    linear.apply_linear = apply_linear
    if kind == MERGE_KIND and isinstance(w8, torch.Tensor) and w8.dim() == 2:
        O_PROJ_SHAPES[int(w8.shape[1])] = int(w8.shape[0])
    return True


def mlp_decline_reason(mlp) -> Optional[str]:
    """Why a drafter MLP keeps the stock SwiGLU + BF16 down_proj, or None if it is the fused-gate_up SwiGLU GatedMLP
    whose down_proj is routed."""
    if getattr(mlp, "split_gate_up", False) or getattr(mlp, "activation", None) is not F.silu:
        return "not one fused gate_up_proj with a SwiGLU"
    down = getattr(mlp, "down_proj", None)
    if down is None or getattr(down, ATTR, None) is None:
        return "down_proj is not routed"
    if getattr(down, "tp_size", 1) > 1:
        return "down_proj is tensor-parallel (the chain would skip its all-reduce)"
    if down.weight.shape[1] % 128 != 0:
        return "the SwiGLU width is not a multiple of 128"
    return None


def route_mlp(mlp) -> bool:
    """Wrap ``mlp.forward`` so the rows ``served`` admits run gate_up_proj (routed or not), ``swiglu_mxfp8`` with its
    MXFP8 form, and the MXFP8 down GEMM; every other call is the stock forward. Returns whether it is routed."""
    if mlp.__dict__.get(ATTR) is not None:
        return True
    if mlp_decline_reason(mlp) is not None:
        return False
    w8, w_sf = mlp.down_proj.__dict__[ATTR]
    stock = mlp.forward

    def forward(
        x,
        all_rank_num_tokens=None,
        final_all_reduce_params=None,
        lora_params=None,
        *args,
        _stock=stock,
        _mlp=mlp,
        _w8=w8,
        _sf=w_sf,
        **kwargs,
    ):
        if bool(lora_params) or not served(x):
            return _stock(
                x, all_rank_num_tokens, final_all_reduce_params, lora_params, *args, **kwargs
            )
        out = _swiglu_epilogue(_mlp, x, _w8, _sf)
        if out is not None:
            return out
        _RAW_GATE_UP[0], _RAW_GATE_UP[1] = True, False
        try:
            h1 = _mlp.gate_up_proj(x)
        finally:
            interleaved, _RAW_GATE_UP[0], _RAW_GATE_UP[1] = _RAW_GATE_UP[1], False, False
        if interleaved and not (served(h1) and h1.shape[1] % 2 == 0):
            h1 = h1.index_select(-1, _mlp.gate_up_proj.__dict__[SWIGLU_EPI_ATTR])
            interleaved = False
        if served(h1) and h1.shape[1] % 2 == 0:
            rows, width = h1.shape[0], h1.shape[1] // 2
            h2 = torch.empty((rows, width), dtype=h1.dtype, device=h1.device)
            q = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=h1.device)
            sf = scale_alloc(width)(scale_bytes(rows, width), dtype=torch.uint8, device=h1.device)
            alpha, beta, limit = swiglu_constants(_mlp)
            zero = splitk_output(rows, _w8)
            swiglu_kernel()(
                h1,
                h2,
                q,
                sf,
                alpha=alpha,
                beta=beta,
                limit=limit,
                enable_pdl=get_env_enable_pdl(),
                **({} if zero is None else {"zero": zero}),
                # SWIGLU_BAND_READ: outside the epilogue's rows read the interleaved gate_up output as it is
                **({"gate_up_block": _prewait.GATE_UP_BLOCK} if interleaved else {}),
            )
            out = gemm(q, sf, _w8, _sf, **({} if zero is None else {"zeroed_output": zero}))
            if out is not None:
                _log_once(
                    "down_proj (swiglu_mxfp8)",
                    rows,
                    "swiglu_mxfp8"
                    + (" (SWIGLU_BAND_READ: interleaved gate_up read)" if interleaved else "")
                    + " + "
                    + _how(rows).split(" + ")[1],
                )
                if (
                    isinstance(out, torch.Tensor)
                    and zero is not None
                    and out.data_ptr() == zero.data_ptr()
                ):
                    _log_once(
                        "down_proj (DRAFT_SPLITK_ZFOLD)",
                        rows,
                        "split-K output zero-filled by swiglu_mxfp8 (no fill launch)",
                    )
                return out
            return _mlp.down_proj(
                h2, all_reduce_params=final_all_reduce_params, layer_idx=_mlp.layer_idx
            )
        h2 = _mlp._apply_activation(h1)
        return _mlp.down_proj(
            h2, all_reduce_params=final_all_reduce_params, layer_idx=_mlp.layer_idx
        )

    mlp.__dict__[ATTR] = (w8, w_sf)
    mlp.forward = forward
    return True


def swiglu_epi_decline_reason(mlp) -> Optional[str]:
    """Why DRAFT_SWIGLU_EPI leaves a routed drafter MLP's gate_up weight as it is, or None."""
    if not get_env_enable_pdl():
        return "PDL is off"
    form = getattr(getattr(mlp, "gate_up_proj", None), "__dict__", {}).get(ATTR)
    if form is None:
        return "gate_up_proj is not routed"
    w8, w_sf = form
    n, k = int(w8.shape[0]), int(w8.shape[1])
    if not w8.is_cuda or n % 256 or k % 128:
        return f"the gate_up weight [{n}, {k}] is not a CUDA weight of whole 256 x 128 tiles"
    if w_sf.numel() * w_sf.element_size() != n * (k // 32) or not w_sf.is_contiguous():
        return "the gate_up weight scales are not the unpadded swizzled layout"
    return None


def install_swiglu_epi(mlp) -> bool:
    """Reorder a routed drafter MLP's MXFP8 gate_up weight for DRAFT_SWIGLU_EPI once (a later call keeps it)."""
    linear = getattr(mlp, "gate_up_proj", None)
    if linear is not None and linear.__dict__.get(SWIGLU_EPI_ATTR) is not None:
        return True
    reason = swiglu_epi_decline_reason(mlp)
    if reason is not None:
        _log_once("gate_up_proj (DRAFT_SWIGLU_EPI not installed)", 0, reason)
        return False
    w8, w_sf = linear.__dict__[ATTR]
    if not _prebuild_swiglu(mlp, w8, w_sf):
        _log_once(
            "gate_up_proj (DRAFT_SWIGLU_EPI not installed)", 0, "the epilogue kernel did not build"
        )
        return False
    with torch.no_grad():
        _prewait.interleave_gate_up(w8, w_sf)
    perm = _prewait.gate_up_permutation(int(w8.shape[0]), w8.device)
    linear.__dict__[SWIGLU_EPI_ATTR] = torch.argsort(perm)
    _SWIGLU_EPI_MLPS.add(id(mlp))
    return True


def _swiglu_warps(rows: int) -> int:
    """The epilogue's transform warps at ``rows`` rows."""
    return 4 if rows <= SWIGLU_FOUR_WARP_ROWS else 8


#: One row count per (MMA tile, transform warps) the epilogue takes at 1..m31_prewait_mx.MAX_ROWS rows.
PREBUILD_ROWS = (1, 9, 17, SWIGLU_FOUR_WARP_ROWS + 1)


def _prebuild_swiglu(mlp, w8: torch.Tensor, w_sf: torch.Tensor) -> bool:
    """Compile every epilogue kernel variant the drafter MLP can take (one eager call per PREBUILD_ROWS on zero rows),
    so a CUDA graph capture at a row count no eager step ran finds it built; False where one does not build. Only the
    weight's shape and the SwiGLU constants select a variant, so this can run before the weight is reordered."""
    if not w8.is_cuda or torch.cuda.is_current_stream_capturing():
        return False
    k, width = int(w8.shape[1]), int(w8.shape[0]) // 2
    alpha, beta, limit = swiglu_constants(mlp)
    for rows in PREBUILD_ROWS:
        act = torch.zeros((rows, k), dtype=torch.float8_e4m3fn, device=w8.device)
        act_sf = torch.zeros(scale_bytes(rows, k), dtype=torch.uint8, device=w8.device)
        h2 = torch.empty((rows, width), dtype=torch.bfloat16, device=w8.device)
        q = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=w8.device)
        sf = torch.empty(scale_bytes(rows, width), dtype=torch.uint8, device=w8.device)
        if not _prewait.run_swiglu(
            act,
            act_sf,
            w8,
            w_sf,
            h2,
            q,
            sf,
            alpha,
            beta,
            limit,
            _SWIGLU_EPI_TAG,
            transform_warps=_swiglu_warps(rows),
        ):
            return False
    return True


def _swiglu_epilogue(
    mlp, x: torch.Tensor, w8: torch.Tensor, w_sf: torch.Tensor
) -> Optional[torch.Tensor]:
    """DRAFT_SWIGLU_EPI: the down_proj output of rows ``x`` with the SwiGLU in the gate_up GEMM's epilogue, on the
    norm's MXFP8 hand-off of ``x`` (else its own MXFP8 rows); None (the hand-off left as it was) where the route
    does not serve the call."""
    linear = mlp.gate_up_proj
    if linear.__dict__.get(SWIGLU_EPI_ATTR) is None:
        return None
    rows, k = int(x.shape[0]), int(x.shape[1])
    if not 1 <= rows <= _prewait.MAX_ROWS or not get_env_enable_pdl():
        return None
    gu8, gu_sf = linear.__dict__[ATTR]
    pending = NORM_SLOT.pending
    row_rstd = None
    if (
        pending is not None
        and pending[0] == x.data_ptr()
        and pending[1] == rows
        and pending[2].shape[1] == k
    ):
        act, act_sf, own = pending[2], pending[3], False
        # DRAFT_NORM_FOLD: the rows of a folded norm, scaled by its row scale in the epilogue
        row_rstd = _fold.pending(x)
    elif k % 128 == 0:
        act = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=x.device)
        act_sf = torch.empty(scale_bytes(rows, k), dtype=torch.uint8, device=x.device)
        rows_kernel()(x, act, act_sf, enable_pdl=True)
        own = True
    else:
        return None
    width = int(gu8.shape[0]) // 2
    h2 = torch.empty((rows, width), dtype=x.dtype, device=x.device)
    q = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=x.device)
    sf = scale_alloc(width)(scale_bytes(rows, width), dtype=torch.uint8, device=x.device)
    alpha, beta, limit = swiglu_constants(mlp)
    taken = _prewait.run_swiglu(
        act,
        act_sf,
        gu8,
        gu_sf,
        h2,
        q,
        sf,
        alpha,
        beta,
        limit,
        _SWIGLU_EPI_TAG,
        transform_warps=_swiglu_warps(rows),
        row_rstd=row_rstd,
    )
    if row_rstd is not None:
        if taken:
            _fold.clear_pending("gate_up SwiGLU", rows)
        else:
            # the stock norm first, then the epilogue (or the caller's path) on its rows
            NORM_SLOT.clear()
            act, act_sf = _fold.materialize(x)
            taken = _prewait.run_swiglu(
                act,
                act_sf,
                gu8,
                gu_sf,
                h2,
                q,
                sf,
                alpha,
                beta,
                limit,
                _SWIGLU_EPI_TAG,
                transform_warps=_swiglu_warps(rows),
            )
    if not taken:
        return None
    if not own:
        NORM_SLOT.clear()
    out = _fold_producer(mlp, q, sf, w8, w_sf)
    if out is None:
        out = gemm(q, sf, w8, w_sf)
    if out is None:
        return mlp.down_proj(h2, layer_idx=mlp.layer_idx)
    _log_once(
        "gate_up_proj + down_proj (DRAFT_SWIGLU_EPI)",
        rows,
        ("norm hand-off" if not own else "quantize_rows_mxfp8")
        + " + gate_up GEMM with the SwiGLU + MXFP8 epilogue + "
        + _how(rows).split(" + ")[1],
    )
    return out


def _probe(linear, kind: str) -> bool:
    """Whether cuBLASLt runs this projection's GEMM (eager calls at MIN_ROWS and at the band's floor, outside capture);
    CPU weights pass."""
    w8, w_sf = linear.__dict__[ATTR]
    if not w8.is_cuda or torch.cuda.is_current_stream_capturing():
        return True
    ok = True
    for rows in sorted({MIN_ROWS, max(min_rows(), 7)}, reverse=True):
        x = torch.zeros((rows, w8.shape[1]), dtype=torch.bfloat16, device=w8.device)
        ok = ok and quantize_gemm(x, w8, w_sf) is not None
    if not ok:
        logger.warning(
            f"{TAG}: {kind} [{w8.shape[0]}, {w8.shape[1]}] declined by cuBLASLt; it stays BF16"
        )
    return ok


def _unroute(linear) -> None:
    w8 = linear.__dict__.pop(ATTR, (None, None))[0]
    linear.__dict__.pop("apply_linear", None)
    if isinstance(w8, torch.Tensor) and O_PROJ_SHAPES.get(int(w8.shape[1])) == int(w8.shape[0]):
        O_PROJ_SHAPES.pop(int(w8.shape[1]))


def install(draft_model) -> Tuple[int, int]:
    """Route each drafter layer's qkv_proj / o_proj / gate_up_proj / down_proj (and the MLP's down chain) whose weight
    is an exact MXFP8 dequantization; compiles the SwiGLU kernel and probes each GEMM now (outside capture). Returns
    (projections routed, MLP down chains routed); (0, 0) with no drafter."""
    if draft_model is None:
        return 0, 0
    projections = mlps = 0
    for layer in getattr(getattr(draft_model, "model", None), "layers", []) or []:
        attn, mlp = getattr(layer, "self_attn", None), getattr(layer, "mlp", None)
        for kind, linear in (
            ("qkv_proj", getattr(attn, "qkv_proj", None)),
            ("o_proj", getattr(attn, "o_proj", None)),
            ("gate_up_proj", getattr(mlp, "gate_up_proj", None)),
            ("down_proj", getattr(mlp, "down_proj", None)),
        ):
            if linear is None or not route_linear(linear, kind):
                continue
            if not _probe(linear, kind):
                _unroute(linear)
                continue
            projections += 1
        if mlp is not None and route_mlp(mlp):
            mlps += 1
            install_swiglu_epi(mlp)
            down = mlp.down_proj
            if down.weight.is_cuda and not torch.cuda.is_current_stream_capturing():
                width = down.weight.shape[1]
                g = torch.zeros((1, 2 * width), dtype=torch.bfloat16, device=down.weight.device)
                h = torch.empty((1, width), dtype=torch.bfloat16, device=g.device)
                q = torch.empty((1, width), dtype=torch.float8_e4m3fn, device=g.device)
                sf = torch.zeros(scale_bytes(1, width), dtype=torch.uint8, device=g.device)
                alpha, beta, limit = swiglu_constants(mlp)
                swiglu_kernel()(
                    g,
                    h,
                    q,
                    sf,
                    alpha=alpha,
                    beta=beta,
                    limit=limit,
                    enable_pdl=get_env_enable_pdl(),
                )
    return projections, mlps


def engagement(counts: Tuple[int, int]) -> str:
    """The install line's state."""
    projections, mlps = counts
    if not projections:
        return "not installed (no drafter, or no projection is an exact MXFP8 dequantization)"
    return (
        f"MXFP8 on {projections} projections, swiglu_mxfp8 down chain on {mlps} MLPs "
        + (
            f"(DRAFT_SWIGLU_EPI: gate_up GEMM with the SwiGLU + MXFP8 epilogue on {len(_SWIGLU_EPI_MLPS)} "
            f"at 1..{_prewait.MAX_ROWS} rows) "
            if _SWIGLU_EPI_MLPS
            else ""
        )
        + f"(rows {min_rows()}..{MAX_ROWS}; cuBLASLt algo {list(CUBLASLT_ALGO66)} from {MIN_ROWS} rows, CuTe DSL "
        f"below; DEP_DRAFT_LOWM low-M kernel below {MIN_ROWS} rows on "
        f"{sorted(name for name, _ in DRAFT_LOWM_SHAPES.values())}; DEP_DRAFT_SPLITK 2-way on "
        f"{sorted(SPLITK_SHAPES.values())} at rows {SPLITK_MIN_ROWS}..{SPLITK_MAX_ROWS}"
        + (
            f", DRAFT_SPLITK_PRESTAGE (PDL, {PRESTAGE_STAGES} weight stages before the wait)"
            if splitk_prestage() is not None
            else ""
        )
        + ")"
    )
