# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_SHARED_MXFP8: the MoE shared expert's two MXFP8 GEMMs take their activations from the kernels before them
instead of quantizing.

* gate_up_proj (DEP_SHARED_GU_MXFP8): at a DEP_ROUTER_OPERAND site, the MoE layer's post-attention add + RMSNorm runs
  ``add_rmsnorm_replicated_mxfp8`` (kernels/megamoe), which also writes the normalized rows' MXFP8 form, and publishes
  it in ``GATE_UP_SLOT`` keyed by its output (``router_operand``).
* down_proj (DEP_SHARED_DOWN_MXFP8): the shared expert's SwiGLU runs ``swiglu_mxfp8`` (kernels/megamoe), which also
  writes its output's MXFP8 form, and publishes it in ``DOWN_SLOT`` keyed by that output.

The norm is bitwise FlashInfer's where ``megamoe_topk_reduce_add_rmsnorm_matches_flashinfer`` holds, the SwiGLU is
bitwise ``torch.ops.trtllm.silu_and_mul``, and both MXFP8 forms are bitwise both quantize tactics of the decode-graph
``mxfp8_quantize_gemm_autotuned``. Each consumer is a ``merge_mxfp8.DepMergeMxfp8LinearMethod`` on its slot, which runs
the GEMM the stock apply would run on the same operands when its input is the published output and the stock apply
otherwise. A norm call or a SwiGLU the kernels do not serve (more than MAX_ROWS rows, operands that are not contiguous
16-byte-aligned BF16 rows, torch.compile, LoRA) is stock and publishes nothing. Each rank logs once which producers
published and, per step width, whether a projection took the hand-off or missed a published one.

DEP_SHARED_PIN: both GEMMs run inside ``mxfp8_cute_pinned_tactics.engaged_for``, so the SM107 pinned CuTe DSL table
serves them at 33..64 rows (65..128 rows stay on DEP_GEMM_PROVIDER's cuBLASLt) through the table's run() in the
hand-off apply. Both take the table's entries: gate_up's own bucket-64 tactic GATE_UP_PIN ((128, 64), (1, 4), no swap,
prefetch, split 1) is the faster tactic for the GEMM alone behind the post-attention norm, not inside the full chain
(norm -> gate_up -> SwiGLU -> down), so gate_up carries no override (GATE_UP_PIN stays defined, unused). Every pinned
tactic is non-split-K, so the outputs are the default tactic's bit for bit. On DEP_SE_SIDE's side stream (``se_side``)
both GEMMs take the table's own 2-CTA-cluster entries instead (no gate_up override: a 4-CTA cluster cannot launch on
the side partition), still bitwise the default tactic.

SE_SWIGLU_EPI (exact): on DEP_SE_SIDE's side stream at 1..SE_SWIGLU_MAX_ROWS rows, the shared gate_up GEMM on the
norm's hand-off runs the pinned table's bucket-64 shape (2-CTA 256 x 64 tile, 2 x 1 cluster, swap-AB, split-K 1) with
the SwiGLU + MXFP8 epilogue (``m31_prewait_mx.run_swiglu``) instead of the GEMM then ``swiglu_mxfp8``: the same bits
(h, E4M3 rows and scales), one launch fewer. The install reorders the shared gate_up weight (and its scales) in 64-row
gate / up blocks once; every other gate_up call hands its interleaved output to ``swiglu_mxfp8`` as it is
(``gate_up_block``: the kernel reads gate / up from their 64-column blocks), so no gather back to gate | up order runs.
Side-partition microbenchmark (40 SMs, six layers' shared expert, us a layer vs the GEMM + SwiGLU pair): -1.83 at 1
row, -0.48 at 8, -0.27 at 16, -0.22 / -0.24 at 24, -0.21 / -0.24 at 32, +0.53..+0.56 at 47 / 48 / 64 (outside the
band). The block read: in-model DEP4 decode -502 / -448 / -378 us a step at 40 / 64 / 80 rows a rank.

Behind the SE_SWIGLU_EPI gate_up on the side stream, the shared down_proj runs ``m31_prewait_mx.run`` (FlashInfer's
low-M configuration, swap-AB, split-K 1, its first weight stages loaded before ``griddepcontrol.wait``) instead of the
pinned bucket-64 entry: the same K order into one FP32 accumulator, so bit for bit the pinned output (the weight never
depends on the gate_up). The gate_up epilogue kernel releases the down GEMM only at its exit; the pre-wait stages
overlap that exit.
"""

from __future__ import annotations

import inspect
import types
from typing import Callable, Iterable, Optional, Tuple

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm import (
    mxfp8_cute_pinned_tactics as _pin,
)
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.logger import logger

from . import se_side as _se_side
from .merge_mxfp8 import (
    MAX_ROWS,
    DepMergeMxfp8LinearMethod,
    HandoffSlot,
    is_stock_mxfp8,
    scale_bytes,
)
from .ops import m31_prewait_mx as _pw

#: The shared down_proj's weight stages before the PDL wait behind SE_SWIGLU_EPI.
SE_DOWN_PREWAIT_STAGES = _pw.DEFAULT_STAGES
_SE_DOWN_PREWAIT_TAG = "[M3.1 DEP] SE_DOWN_PREWAIT"
#: SE_SWIGLU_EPI's GEMM shape: the pinned table's bucket-64 entry of the shared gate_up (mma tile, cluster).
SE_SWIGLU_TILE = ((256, 64), (2, 1))
#: SE_SWIGLU_EPI's top row count (the side-partition microbenchmark loses from 47 rows).
SE_SWIGLU_MAX_ROWS = 32
_SE_SWIGLU_TAG = "[M3.1 DEP] SE_SWIGLU_EPI"
#: gate_up's own bucket-64 tactic, not engaged (it does not help inside the full chain); gate_up takes the table's.
GATE_UP_PIN = {(6144, 6144, 64): ((128, 64), (1, 4), False, True, 1)}

# The (outcome, detail) pairs already logged: one line per producer that publishes and per distinct step width a
# projection takes or misses the hand-off.
_LOGGED: set = set()


def _log_once(outcome: str, detail: str) -> None:
    if (outcome, detail) not in _LOGGED:
        _LOGGED.add((outcome, detail))
        logger.info(f"[M3.1 DEP] DEP_SHARED_MXFP8 {outcome}: {detail}")


GATE_UP_SLOT = HandoffSlot()
DOWN_SLOT = HandoffSlot()

# Marks a post-attention norm whose add + RMSNorm writes its shared expert's gate_up_proj hand-off.
_GATE_UP_NORM = "_m31_shared_gate_up_handoff"

# Per (device, width): (E4M3 [MAX_ROWS, width], scales of MAX_ROWS rows), allocated outside graph capture. The widths
# are the ones ``install`` recorded: the hidden size for gate_up_proj, the shared intermediate size for down_proj.
_BUFFERS: dict = {}
_WIDTHS: set = set()


def norm_kernel():
    """``add_rmsnorm_replicated_mxfp8``: the family CUDA C++ add + RMSNorm (NATIVE_ADD_RMSNORM,
    ``minimax_m3/ops/add_rmsnorm``, bitwise the CuTe DSL kernel it falls back to), imported on first use."""
    from ..ops.add_rmsnorm import add_rmsnorm_replicated_mxfp8

    return add_rmsnorm_replicated_mxfp8


def swiglu_kernel():
    """``swiglu_mxfp8``, imported on first use."""
    from ..kernels.megamoe.swiglu_mxfp8 import swiglu_mxfp8

    return swiglu_mxfp8


def swiglu_reads_gate_up_blocks() -> bool:
    """Whether ``swiglu_mxfp8`` reads an interleaved gate_up output (its ``gate_up_block`` argument): the SwiGLU
    epilogues reorder the gate_up weight only then, so every other call keeps a SwiGLU that reads its rows."""
    return "gate_up_block" in inspect.signature(swiglu_kernel()).parameters


def reserve(device: torch.device) -> int:
    """Allocate the hand-off buffers of every width ``install`` recorded on ``device`` (scales zeroed) once, outside
    any graph capture; returns their bytes."""
    total = 0
    for width in sorted(_WIDTHS):
        key = (device, width)
        if key not in _BUFFERS:
            _BUFFERS[key] = (
                torch.empty((MAX_ROWS, width), dtype=torch.float8_e4m3fn, device=device),
                torch.zeros((scale_bytes(MAX_ROWS, width),), dtype=torch.uint8, device=device),
            )
        q8, sf = _BUFFERS[key]
        total += q8.numel() + sf.numel()
    return total


def buffers(
    rows: int, width: int, device: torch.device
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The (q8, sf) views the MXFP8 form of ``rows`` rows of ``width`` goes to, or None when none are reserved."""
    full = _BUFFERS.get((device, width))
    if full is None or not 0 < rows <= MAX_ROWS:
        return None
    return full[0][:rows], full[1][: scale_bytes(rows, width)]


def _served_rows(x: torch.Tensor) -> bool:
    return (
        not is_torch_compiling()
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
    )


def gate_up_handoff(
    norm: torch.nn.Module, x: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The buffers the post-attention norm ``norm`` writes the MXFP8 form of its rows ``x`` to for its shared
    expert's gate_up_proj, or None when ``norm`` carries no hand-off or the rows do not fit it."""
    if not norm.__dict__.get(_GATE_UP_NORM, False) or not _served_rows(x):
        return None
    return buffers(x.shape[0], x.shape[1], x.device)


def publish_gate_up(x: torch.Tensor, handoff: Tuple[torch.Tensor, torch.Tensor]) -> None:
    """Publish the MXFP8 form ``handoff`` of the post-attention norm's rows ``x`` for the shared gate_up_proj."""
    _log_once("published", "post-attention add + RMSNorm")
    GATE_UP_SLOT.publish(x, *handoff)


class _DepSharedPinnedMxfp8LinearMethod(DepMergeMxfp8LinearMethod):
    """The hand-off apply inside DEP_SHARED_PIN's engagement of the pinned table, with ``pin_overrides`` ahead of it."""

    pin_overrides = None

    def apply(self, module, input: torch.Tensor, bias: Optional[torch.Tensor]):
        if _se_side.on_side():
            # DEP_SE_SIDE's 28-SM stream: the table's 2-CTA-cluster entries (a 4-CTA cluster cannot launch there),
            # from 1 row with the low band (bucket 64's entries, bitwise FlashInfer's own path below 33 rows).
            with _pin.engaged_for(
                f"DEP_SHARED_PIN {self.consumer} (DEP_SE_SIDE)",
                _se_side.SIDE_PIN_OVERRIDES,
                _se_side.side_pin_min_rows(),
            ):
                return super().apply(module, input, bias)
        with _pin.engaged_for(f"DEP_SHARED_PIN {self.consumer}", self.pin_overrides):
            return super().apply(module, input, bias)


class DepSharedGateUpMxfp8LinearMethod(_DepSharedPinnedMxfp8LinearMethod):
    """MXFP8LinearMethod that runs the shared gate_up_proj's GEMM on the post-attention norm's MXFP8 hand-off when
    its input is the published normalized rows; every other call is the stock apply."""

    slot = GATE_UP_SLOT
    consumer = "shared gate_up_proj"
    producer = "post-attention norm"
    pin_overrides = None  # not GATE_UP_PIN: it does not help inside the full chain
    _log = staticmethod(_log_once)


class DepSharedDownMxfp8LinearMethod(_DepSharedPinnedMxfp8LinearMethod):
    """MXFP8LinearMethod that runs the shared down_proj's GEMM on the SwiGLU's MXFP8 hand-off when its input is the
    published SwiGLU output; every other call is the stock apply."""

    slot = DOWN_SLOT
    consumer = "shared down_proj"
    producer = "SwiGLU"
    _log = staticmethod(_log_once)


def swiglu_constants(mlp: GatedMLP) -> Tuple[float, float, Optional[float]]:
    """(alpha, beta, limit) as ``torch.ops.trtllm.silu_and_mul`` applies the GatedMLP's SwiGLU settings: alpha 1 and
    beta 0 when unset, no clamp unless the limit is above 0."""
    alpha = 1.0 if mlp.swiglu_alpha is None else float(mlp.swiglu_alpha)
    beta = 0.0 if mlp.swiglu_beta is None else float(mlp.swiglu_beta)
    limit = mlp.swiglu_limit
    return alpha, beta, (float(limit) if limit is not None and limit > 0.0 else None)


def _shared_forward(
    self: GatedMLP,
    x: torch.Tensor,
    all_rank_num_tokens=None,
    final_all_reduce_params=None,
    lora_params: Optional[dict] = None,
    **kwargs,
) -> torch.Tensor:
    """``GatedMLP.forward`` on the path ``shared_decline_reason`` admits, the SwiGLU by ``swiglu_mxfp8`` with the
    down_proj hand-off where the kernel serves the rows; LoRA calls and the rows it does not serve are stock."""
    inverse = getattr(self, "_swiglu_epi_inverse", None)
    if bool(lora_params):
        if inverse is not None:
            raise RuntimeError(
                "SE_SWIGLU_EPI reordered this shared gate_up_proj's weight rows; LoRA is not served on it"
            )
        return GatedMLP.forward(
            self, x, all_rank_num_tokens, final_all_reduce_params, lora_params, **kwargs
        )
    if inverse is not None:
        h2 = _swiglu_epilogue(self, x)
        if h2 is not None:
            out = _down_prewait(self, h2)
            if out is not None:
                return out
            return self.down_proj(
                h2, all_reduce_params=final_all_reduce_params, layer_idx=self.layer_idx
            )
    h1 = self.gate_up_proj(x)
    handoff = (
        buffers(h1.shape[0], h1.shape[1] // 2, h1.device)
        if _served_rows(h1) and h1.shape[1] % 2 == 0
        else None
    )
    if handoff is None:
        if inverse is not None:
            # the gate_up weight's rows are interleaved: put the output columns back in gate | up order
            h1 = h1.index_select(-1, inverse)
        h2 = self._apply_activation(h1)
    else:
        alpha, beta, limit = swiglu_constants(self)
        h2 = torch.empty((h1.shape[0], h1.shape[1] // 2), dtype=h1.dtype, device=h1.device)
        # outside the epilogue's rows the pair reads the interleaved gate_up output as it is
        swiglu_kernel()(
            h1,
            h2,
            *handoff,
            alpha=alpha,
            beta=beta,
            limit=limit,
            enable_pdl=get_env_enable_pdl(),
            **({"gate_up_block": _pw.GATE_UP_BLOCK} if inverse is not None else {}),
        )
        _log_once(
            "published",
            "shared expert SwiGLU" + (" (interleaved gate_up read)" if inverse is not None else ""),
        )
        DOWN_SLOT.publish(h2, *handoff)
    return self.down_proj(h2, all_reduce_params=final_all_reduce_params, layer_idx=self.layer_idx)


def _swiglu_epilogue(mlp: GatedMLP, x: torch.Tensor) -> Optional[torch.Tensor]:
    """SE_SWIGLU_EPI: on the side stream, the SwiGLU of the shared gate_up GEMM on the norm's published MXFP8 rows of
    ``x``, computed in the GEMM's epilogue, its MXFP8 rows published for down_proj; None (nothing launched, the slot
    left as it was) where the epilogue route does not serve the call."""
    pending = GATE_UP_SLOT.pending
    if (
        not _se_side.on_side()
        or pending is None
        or x.dim() != 2
        or pending[0] != x.data_ptr()
        or pending[1] != x.shape[0]
        or pending[2].shape[1] != x.shape[1]
        or not 1 <= x.shape[0] <= SE_SWIGLU_MAX_ROWS
        or not get_env_enable_pdl()
    ):
        return None
    linear = mlp.gate_up_proj
    width = linear.weight.shape[0] // 2
    handoff = buffers(x.shape[0], width, x.device)
    if handoff is None:
        return None
    h2 = torch.empty((x.shape[0], width), dtype=x.dtype, device=x.device)
    alpha, beta, limit = swiglu_constants(mlp)
    if not _pw.run_swiglu(
        pending[2],
        pending[3],
        linear.weight,
        linear.weight_scale,
        h2,
        handoff[0],
        handoff[1],
        alpha,
        beta,
        limit,
        _SE_SWIGLU_TAG,
        tile=SE_SWIGLU_TILE,
    ):
        return None
    GATE_UP_SLOT.clear()
    _log_once("published", "shared gate_up GEMM with the SwiGLU epilogue (SE_SWIGLU_EPI)")
    DOWN_SLOT.publish(h2, *handoff)
    return h2


def _down_prewait(mlp: GatedMLP, h2: torch.Tensor) -> Optional[torch.Tensor]:
    """The shared down_proj on the SE_SWIGLU_EPI hand-off of ``h2`` by ``m31_prewait_mx.run``; None (the hand-off left
    pending for down_proj) where it does not serve the call."""
    linear = mlp.down_proj
    pending = DOWN_SLOT.pending
    if (
        pending is None
        or pending[0] != h2.data_ptr()
        or pending[1] != h2.shape[0]
        or linear.bias is not None
        or getattr(linear, "tp_size", 1) != 1
        or h2.dtype != torch.bfloat16
    ):
        return None
    out = _pw.run(
        pending[2],
        pending[3],
        linear.weight,
        linear.weight_scale,
        _SE_DOWN_PREWAIT_TAG,
        pdl_prestage=SE_DOWN_PREWAIT_STAGES,
    )
    if out is None:
        return None
    DOWN_SLOT.clear()
    _log_once("taken", "shared down_proj on the pre-wait kernel behind SE_SWIGLU_EPI")
    return out


def swiglu_epi_decline_reason(mlp: GatedMLP) -> Optional[str]:
    """Why SE_SWIGLU_EPI leaves a shared expert's gate_up weight as it is, or None."""
    if not swiglu_reads_gate_up_blocks():
        return "swiglu_mxfp8 does not read interleaved gate_up blocks"
    if not getattr(mlp.gate_up_proj.quant_method, "use_cutlass", False):
        return "the gate_up projection keeps the reference MXFP8 path (natural scale layout)"
    weight = getattr(mlp.gate_up_proj, "weight", None)
    scale = getattr(mlp.gate_up_proj, "weight_scale", None)
    if weight is None or scale is None or weight.dim() != 2 or weight.dtype != torch.float8_e4m3fn:
        return "the gate_up weight is not a 2-D MXFP8 weight"
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if n % 256 or k % 128 or not weight.is_cuda:
        return f"the gate_up weight [{n}, {k}] is not a CUDA weight of whole 256 x 128 tiles"
    if scale.numel() * scale.element_size() != n * (k // 32) or not scale.is_contiguous():
        return "the gate_up weight scales are not the unpadded swizzled layout"
    return None


def _install_swiglu_epi(mlp: GatedMLP) -> bool:
    """Reorder ``mlp``'s gate_up weight for SE_SWIGLU_EPI once (a later call keeps it as it is)."""
    if getattr(mlp, "_swiglu_epi_inverse", None) is not None:
        return True
    reason = swiglu_epi_decline_reason(mlp)
    if reason is not None:
        _log_once("SwiGLU epilogue not installed", reason)
        return False
    linear = mlp.gate_up_proj
    with torch.no_grad():
        _pw.interleave_gate_up(linear.weight.data, linear.weight_scale.data)
    perm = _pw.gate_up_permutation(int(linear.weight.shape[0]), linear.weight.device)
    mlp._swiglu_epi_inverse = torch.argsort(perm)
    return True


def swiglu_epi_layers() -> int:
    """How many shared experts SE_SWIGLU_EPI reordered."""
    return len(_SWIGLU_EPI_MLPS)


# The shared experts (by id) whose gate_up weight SE_SWIGLU_EPI reordered.
_SWIGLU_EPI_MLPS: set = set()


def _wrapped(module: torch.nn.Module, forward) -> bool:
    return getattr(module.__dict__.get("forward"), "__func__", None) is forward


def _mxfp8(linear: torch.nn.Module, method: type) -> bool:
    method_now = getattr(linear, "quant_method", None)
    return is_stock_mxfp8(method_now) or type(method_now) is method


def shared_decline_reason(mlp: Optional[torch.nn.Module]) -> Optional[str]:
    """Why the shared expert ``mlp`` keeps both stock quantizes, or None if it is the MXFP8 SwiGLU GatedMLP whose
    forward runs gate_up_proj, ``_apply_activation`` and down_proj."""
    if type(mlp) is not GatedMLP:
        return f"shared expert {type(mlp).__name__}"
    if mlp.split_gate_up or mlp.activation is not F.silu:
        return "the shared expert is not one fused gate_up_proj with a SwiGLU"
    if mlp._can_fuse_gate_up_swiglu() or mlp._can_fuse_swiglu_fp8_quant():
        return "the shared expert fuses its SwiGLU elsewhere"
    if mlp.down_proj.has_fp8_qdq or mlp.down_proj.has_w4a8_nvfp4_fp8:
        return "the shared expert's SwiGLU writes FP8"
    if not _mxfp8(mlp.gate_up_proj, DepSharedGateUpMxfp8LinearMethod) or not _mxfp8(
        mlp.down_proj, DepSharedDownMxfp8LinearMethod
    ):
        return "the shared expert's projections are not MXFP8"
    if mlp.down_proj.in_features % 128 != 0 or mlp.gate_up_proj.in_features % 128 != 0:
        return "the shared expert's widths are not multiples of 128"
    return None


def install(
    layers: Iterable[torch.nn.Module], router_site: Callable[[torch.nn.Module], bool]
) -> Tuple[int, int]:
    """Install the hand-offs on each MoE layer whose shared expert ``shared_decline_reason`` admits: the gate_up_proj
    one where ``router_site(layer)`` (its post-attention norm is a DEP_ROUTER_OPERAND site), the down_proj one
    everywhere. Returns how many layers carry each, (gate_up, down), including any an earlier call installed. Logs
    each distinct decline once."""
    gate_up = down = 0
    for layer in layers:
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is None:
            continue
        mlp = getattr(moe, "shared_experts", None)
        reason = shared_decline_reason(mlp)
        if reason is not None:
            _log_once("not installed", reason)
            continue
        # the norm hands the gate_up rows over (SE_SWIGLU_EPI needs that hand-off)
        norm_site = False
        norm = layer.post_attention_layernorm
        if not router_site(layer):
            _log_once(
                "gate_up_proj not installed",
                "the post-attention norm is not a DEP_ROUTER_OPERAND site",
            )
        elif norm.weight.numel() != mlp.gate_up_proj.in_features:
            _log_once(
                "gate_up_proj not installed",
                "the post-attention norm and the shared expert disagree on the width",
            )
        else:
            norm.__dict__[_GATE_UP_NORM] = True
            mlp.gate_up_proj.quant_method.__class__ = DepSharedGateUpMxfp8LinearMethod
            _WIDTHS.add(mlp.gate_up_proj.in_features)
            gate_up += 1
            norm_site = True
        if "forward" in mlp.__dict__ and not _wrapped(mlp, _shared_forward):
            _log_once("down_proj not installed", "the shared expert's forward is already replaced")
        else:
            mlp.forward = types.MethodType(_shared_forward, mlp)
            mlp.down_proj.quant_method.__class__ = DepSharedDownMxfp8LinearMethod
            _WIDTHS.add(mlp.down_proj.in_features)
            down += 1
            if norm_site and _install_swiglu_epi(mlp):
                _SWIGLU_EPI_MLPS.add(id(mlp))
    return gate_up, down
