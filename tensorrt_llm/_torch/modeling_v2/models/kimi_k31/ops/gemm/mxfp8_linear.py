# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 MXFP8 projections: parameter holders and SiTU MLP over native SM103 & Rubin GEMMs.

Used by SM103 NVFP4 targets for the ModelOpt NVFP4 checkpoint's MXFP8 KDA projections
(``q, k, v, g, b, f_a, o``) and MXFP8 shared experts (``gate, up, down``). Weights are stored as
E4M3 ``[out_local, in_local]`` with row-major UE8M0 ``weight_scale [out_local, in_local / 32]``,
relaid to flat R128c4 scales after weight loading.

On SM103 (when ``TRTLLM_K31_MXFP8_LOWM`` is enabled, the default):
* ``M <= 256`` routes directly to native SM103 low-M / mid-M / prequantized kernels
  (:mod:`...kernels.gemm.mxfp8_lowm_gemm`), consuming ``swizzled_scale`` with zero duplicate VRAM.
* ``M > 256`` quantizes activations with the PDL CuTe DSL quantizer
  (:mod:`...kernels.gemm.mxfp8_quantize_r128c4`), routing large DEP and TEP prefill shapes to
  FlashInfer ``mm_mxfp8`` where faster and CUTLASS ``mxfp8_mxfp8_gemm`` elsewhere.
* :class:`K31Mxfp8SituMLP` fuses SiTU + zero-memset MXFP8 quantization
  (:mod:`...kernels.activation.situ_and_mul_mxfp8`) into prequantized ``down_proj`` above the
  per-TP crossover (and at TP32 ``K = 192 -> 256`` via zero-copy weight padding at finalize).
"""

from __future__ import annotations

import functools
import os
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.activation.situ_and_mul_mxfp8 import (
    situ_and_mul_mxfp8,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.activation.situ_and_mul import situ_and_mul
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm.allreduce_module import (
    FUSION_NONE,
    allreduce_module,
    tp_allreduce,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import (
    k31_low_m_linear,
    low_m_choice,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans import (
    k31_low_m_shared_expert_plan,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (
    SF_VEC as MXFP8_SF_VEC,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_gemm import (
    _alpha,
    dequantize_mxfp8,
    mxfp8_scales_to_r128c4,
    rubin_mxfp8_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_linear import (
    N_MULTIPLE_SM103 as MXFP8_N_MULTIPLE,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.rubin_mxfp8_linear import (
    _quantize,
    rubin_mxfp8_linear,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping

if IS_CUTLASS_DSL_AVAILABLE:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.mxfp8_lowm_gemm import (
        MAX_M as MXFP8_LOWM_MAX_M,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.mxfp8_lowm_gemm import (
        can_run_mxfp8_lowm,
        can_run_mxfp8_preq,
        clear_mxfp8_weight_panels,
        is_weight_panels,
        mxfp8_lowm_enabled,
        run_mxfp8_lowm_gemm,
        run_mxfp8_lowm_prequantized,
        select_shared_verify_preq_tactic,
        select_shared_verify_tactic,
        unpack_mxfp8_weight_panels,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.mxfp8_quantize_r128c4 import (
        mxfp8_quantize_r128c4,
    )
else:
    MXFP8_LOWM_MAX_M = 256

    def mxfp8_lowm_enabled() -> bool:
        return False

    def can_run_mxfp8_lowm(*_args, **_kwargs) -> bool:
        return False

    def can_run_mxfp8_preq(*_args, **_kwargs) -> bool:
        return False


#: DEP shapes where FlashInfer ``mm_mxfp8(backend="cute-dsl")`` beats CUTLASS at M in (256, 8192]:
#: KDA qkvg / o_proj / bfa and shared-expert gate_up / down.
_FI_CUTEDSL_DEP_SHAPES = frozenset(
    {
        (49152, 7168),
        (7168, 12288),
        (12288, 7168),
        (7168, 6144),
        (224, 7168),
    }
)
#: TP16 & TP8 prefill shapes where FlashInfer ``mm_mxfp8(backend="cute-dsl")`` beats CUTLASS at
#: M in (256, 8192]: KDA qkvg / o_proj / bfa and shared-expert gate_up / down.
_FI_CUTEDSL_TEP_SHAPES = frozenset(
    {
        (3072, 7168),
        (7168, 768),
        (768, 7168),
        (7168, 384),
        (160, 7168),
        (6144, 7168),
        (7168, 1536),
        (1536, 7168),
    }
)
#: SM103 shapes routed to FlashInfer ``mm_mxfp8(backend="cute-dsl")`` at M > 256.
_FI_CUTEDSL_CTX_SHAPES = _FI_CUTEDSL_DEP_SHAPES | _FI_CUTEDSL_TEP_SHAPES
#: Shape where FlashInfer 4096-row subchunked ``mm_mxfp8(backend="cutlass")`` beats whole-M at M >= 12288.
_FI_SUB4K_CTX_SHAPE = (12288, 7168)
_FI_SUBCHUNK_ROWS = 4096
#: Opt-out toggle (default enabled) for materializing lossless BF16 ``gate_up_proj`` weights on
#: TP16 MXFP8 shared experts so ``nvfp4_moe_front`` folds shared gate/up + SiTU at ``M <= 16``.
ENV_MXFP8_SHARED_FRONT_FOLD = "TRTLLM_K31_MXFP8_SHARED_FRONT_FOLD"


def mxfp8_shared_front_fold_enabled() -> bool:
    """Return True unless ``TRTLLM_K31_MXFP8_SHARED_FRONT_FOLD`` is explicitly disabled."""
    return os.environ.get(ENV_MXFP8_SHARED_FRONT_FOLD, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


@functools.cache
def _flashinfer_mm_mxfp8_fns():
    """Return ``(flashinfer.mm_mxfp8, flashinfer.autotuner.autotune)`` or ``(None, None)``."""
    try:
        from flashinfer import mm_mxfp8
        from flashinfer.autotuner import autotune as fi_autotune

        return mm_mxfp8, fi_autotune
    except ImportError:
        return None, None


def _run_flashinfer_ctx_gemm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Run FlashInfer ``mm_mxfp8`` for SM103 prefill shapes where it outperforms CUTLASS."""
    if not mxfp8_lowm_enabled() or torch.compiler.is_compiling():
        return None
    m, k = act.shape
    n = weight.shape[0]
    if m <= MXFP8_LOWM_MAX_M:
        return None
    use_cdsl = (n, k) in _FI_CUTEDSL_CTX_SHAPES and m <= 8192
    use_sub4k = (n, k) == _FI_SUB4K_CTX_SHAPE and m >= 12288
    if not use_cdsl and not use_sub4k:
        return None
    mm_mxfp8, fi_autotune = _flashinfer_mm_mxfp8_fns()
    if mm_mxfp8 is None:
        return None
    if use_cdsl:
        with fi_autotune(tune_mode=False, skip_ops="mxfp8_gemm"):
            return mm_mxfp8(
                act,
                weight.t(),
                act_scale,
                weight_scale,
                out_dtype=torch.bfloat16,
                use_8x4_sf_layout=False,
                backend="cute-dsl",
            )
    cols = -(-(k // MXFP8_SF_VEC) // 4) * 4
    out = torch.empty((m, n), dtype=torch.bfloat16, device=act.device)
    for r0 in range(0, m, _FI_SUBCHUNK_ROWS):
        r1 = min(m, r0 + _FI_SUBCHUNK_ROWS)
        mm_mxfp8(
            act[r0:r1],
            weight.t(),
            act_scale[r0 * cols : -(-r1 // 128) * 128 * cols],
            weight_scale,
            out=out[r0:r1],
            out_dtype=torch.bfloat16,
            use_8x4_sf_layout=False,
            backend="cutlass",
        )
    return out


def mxfp8_quantize_activation(rows: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a contiguous 2-D BF16 activation ``[M, K]`` to E4M3 + swizzled R128c4 scales."""
    rows_c = rows.contiguous()
    if (
        IS_CUTLASS_DSL_AVAILABLE
        and not torch.compiler.is_compiling()
        and rows_c.is_cuda
        and rows_c.dtype == torch.bfloat16
        and rows_c.dim() == 2
        and rows_c.shape[1] % MXFP8_SF_VEC == 0
        and rows_c.data_ptr() % 16 == 0
        and get_sm_version() in (100, 103, 107)
    ):
        return mxfp8_quantize_r128c4(rows_c)
    return _quantize()(rows_c, True, MXFP8_SF_VEC)


def mxfp8_gemm_prequantized(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """Multiply a pre-quantized MXFP8 activation ``[M, K]`` by an MXFP8 weight ``[N, K]``."""
    if act.shape[0] == 0:
        return act.new_empty((0, weight.shape[0]), dtype=torch.bfloat16)
    if get_sm_version() == 103:
        if (
            IS_CUTLASS_DSL_AVAILABLE
            and not torch.compiler.is_compiling()
            and can_run_mxfp8_preq(act, act_scale, weight, weight_scale)
        ):
            return run_mxfp8_lowm_prequantized(act, act_scale, weight, weight_scale)
        from tensorrt_llm._torch.autotuner import AutoTuner

        if IS_CUTLASS_DSL_AVAILABLE:
            weight = unpack_mxfp8_weight_panels(weight)
        tuning = not torch.compiler.is_compiling() and AutoTuner.get().is_tuning_mode
        if not tuning:
            fi_out = _run_flashinfer_ctx_gemm(act, act_scale, weight, weight_scale)
            if fi_out is not None:
                return fi_out
        gemm = (
            torch.ops.trtllm.mxfp8_mxfp8_gemm_autotuned
            if tuning
            else torch.ops.trtllm.mxfp8_mxfp8_gemm
        )
        return gemm(act, act_scale, weight, weight_scale, _alpha(act.device), torch.bfloat16)
    return rubin_mxfp8_gemm(act, weight, act_scale, weight_scale)


def mxfp8_project(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, *, shared_verify: bool = False
) -> torch.Tensor:
    """``x @ weight.T`` over the leading dims of ``x`` for an E4M3 weight and its R128c4 scales."""
    rows = x.reshape(-1, x.shape[-1])
    if rows.shape[0] == 0:
        out = rows.new_empty((0, weight.shape[0]), dtype=torch.bfloat16)
    elif get_sm_version() == 103:
        rows_c = rows.contiguous()
        if (
            IS_CUTLASS_DSL_AVAILABLE
            and not torch.compiler.is_compiling()
            and can_run_mxfp8_lowm(rows_c, weight, scale)
        ):
            tactic = (
                select_shared_verify_tactic(rows_c.shape[0], *weight.shape)
                if shared_verify
                else None
            )
            out = run_mxfp8_lowm_gemm(rows_c, weight, scale, tactic=tactic)
        else:
            act, act_scale = mxfp8_quantize_activation(rows_c)
            out = mxfp8_gemm_prequantized(act, act_scale, weight, scale)
    else:
        out = rubin_mxfp8_linear(rows.contiguous(), weight, scale)
    return out.reshape(*x.shape[:-1], weight.shape[0])


def merge_mxfp8_projection_weights(
    modules: Sequence["K31Mxfp8Linear"],
    pad_rows_to: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Concatenate MXFP8 weights and row-major scales (zero-padding rows to ``pad_rows_to``).

    Each module's ``weight.data`` is repointed to its row slice of the fused E4M3 tensor, and the
    stacked scales are relaid to flat R128c4 order.
    """
    # A partial refit can leave some of the previous fused tensor's slices in panel order.
    weights = [module.row_major_weight().view(torch.uint8) for module in modules]
    scales = [module.weight_scale.data for module in modules]
    padding = (-sum(weight.shape[0] for weight in weights)) % pad_rows_to
    if padding:
        weights.append(weights[0].new_zeros((padding, weights[0].shape[1])))
        scales.append(scales[0].new_zeros((padding, scales[0].shape[1])))
    fused = torch.cat(weights, dim=0).contiguous().view(torch.float8_e4m3fn)
    offset = 0
    for module in modules:
        rows = module.weight.shape[0]
        module.weight.data = fused[offset : offset + rows]
        if IS_CUTLASS_DSL_AVAILABLE:
            clear_mxfp8_weight_panels(module.weight)
        offset += rows
    if fused.is_cuda and not torch.cuda.is_current_stream_capturing():
        _alpha(fused.device)
    return fused, mxfp8_scales_to_r128c4(torch.cat(scales, dim=0))


class K31Mxfp8Linear(nn.Module):
    """Parameter holder + op call for one MXFP8 projection.

    Holds ``weight [out_local, in_local]`` (E4M3) and ``weight_scale [out_local, in_local / 32]``
    (UE8M0, row-major) with optional column or row tensor-parallel sharding. :meth:`finalize_weights`
    relays ``weight_scale`` into the flat R128c4 buffer consumed by ``rubin_mxfp8_linear``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        mapping: Optional[Mapping] = None,
        tp_mode: Optional[str] = None,
        reduce_output: bool = True,
        allreduce_strategy=None,
    ) -> None:
        super().__init__()
        if tp_mode not in (None, "column", "row"):
            raise ValueError(f"tp_mode {tp_mode!r}: 'column', 'row' or None")
        self.mapping = mapping or Mapping()
        self.tp_size = self.mapping.tp_size
        self.tp_rank = self.mapping.tp_rank
        self.tp_mode = tp_mode
        split = self.mapping.tp_size if tp_mode is not None else 1
        sharded = in_features if tp_mode == "row" else out_features
        if sharded % split:
            raise ValueError(f"{sharded} features do not split evenly over {split} ranks")
        self.in_features = in_features // split if tp_mode == "row" else in_features
        self.out_features = out_features // split if tp_mode == "column" else out_features
        if self.in_features % MXFP8_SF_VEC:
            raise ValueError(
                f"{self.in_features} input features are not whole {MXFP8_SF_VEC}-value scale blocks"
            )
        self.weight = nn.Parameter(
            torch.empty(self.out_features, self.in_features, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        self.weight_scale = nn.Parameter(
            torch.empty(self.out_features, self.in_features // MXFP8_SF_VEC, dtype=torch.uint8),
            requires_grad=False,
        )
        self.reduce_output = tp_mode == "row" and reduce_output
        self.all_reduce = (
            tp_allreduce(self.mapping, allreduce_strategy, torch.bfloat16)
            if self.reduce_output
            else None
        )
        self.swizzled_scale: Optional[torch.Tensor] = None

    def row_major_weight(self) -> torch.Tensor:
        """Return the checkpoint layout, including for a slice of a fused projection."""
        if IS_CUTLASS_DSL_AVAILABLE:
            return unpack_mxfp8_weight_panels(self.weight)
        return self.weight

    def invalidate_weights(self) -> None:
        """Discard derived state before copying a new row-major weight."""
        if IS_CUTLASS_DSL_AVAILABLE:
            clear_mxfp8_weight_panels(self.weight)
        self.swizzled_scale = None

    def _save_to_state_dict(self, destination, prefix, keep_vars) -> None:
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if IS_CUTLASS_DSL_AVAILABLE and is_weight_panels(self.weight):
            destination[prefix + "weight"] = self.row_major_weight()

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        if prefix + "weight" in state_dict:
            self.invalidate_weights()
        elif prefix + "weight_scale" in state_dict:
            self.swizzled_scale = None
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def finalize_weights(self) -> None:
        """Relay the loaded row-major scales to the GEMM's R128c4 order on the weight's device."""
        if self.out_features % MXFP8_N_MULTIPLE:
            raise ValueError(
                f"{self.out_features} output rows: the MXFP8 GEMM takes multiples of "
                f"{MXFP8_N_MULTIPLE}; stack the projection with others"
            )
        if self.weight.is_cuda and not torch.cuda.is_current_stream_capturing():
            _alpha(self.weight.device)
        self.swizzled_scale = mxfp8_scales_to_r128c4(self.weight_scale.data)

    def forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        """``x @ weight.T`` over the leading dims of ``x``, reduced over TP when ``reduce`` is True."""
        assert self.swizzled_scale is not None, "MXFP8 projection used before finalize_weights"
        out = mxfp8_project(x, self.weight, self.swizzled_scale)
        if self.all_reduce is not None and reduce:
            out = allreduce_module(out, self.all_reduce, FUSION_NONE, None, None)
        return out


class K31Mxfp8SituMLP(nn.Module):
    """MXFP8 SiTU MLP for Kimi K3.1 shared experts: ``down_proj(situ_and_mul(gate_up_proj(x)))``.

    Matches ``K31SituMLP``'s forward and ``low_m_*`` interface so MoE paths can invoke either
    BF16 or MXFP8 shared experts uniformly.
    """

    _mxfp8_lowm: bool = True
    _situ_pdl: Optional[bool] = None
    _shared_verify: bool = False
    _shared_front_fold: bool = True
    _bf16_decode_max_rows: int = 0

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        mapping: Mapping,
        beta: float,
        linear_beta: float,
        tp_size: Optional[int] = None,
        reduce_output: bool = True,
        allreduce_strategy=None,
    ) -> None:
        super().__init__()
        if tp_size is not None:
            assert mapping.tp_size % tp_size == 0, (mapping.tp_size, tp_size)
            pp_size = mapping.pp_size * mapping.tp_size // tp_size
            mapping = Mapping(
                world_size=tp_size * pp_size,
                rank=mapping.rank,
                gpus_per_node=mapping.gpus_per_node,
                tp_size=tp_size,
                pp_size=pp_size,
                enable_attention_dp=mapping.enable_attention_dp,
            )
        self.beta = beta
        self.linear_beta = linear_beta
        self.gate_up_proj = K31Mxfp8Linear(
            hidden_size, 2 * intermediate_size, mapping=mapping, tp_mode="column"
        )
        self.down_proj = K31Mxfp8Linear(
            intermediate_size,
            hidden_size,
            mapping=mapping,
            tp_mode="row",
            reduce_output=reduce_output,
            allreduce_strategy=allreduce_strategy,
        )
        self._down_weight_padded: Optional[torch.Tensor] = None
        self._down_k_pad: int = 0
        self._front_gate_up_bf16_weight: Optional[torch.Tensor] = None
        self._low_m_down_bf16_weight: Optional[torch.Tensor] = None
        self._k31_low_m_plan = k31_low_m_shared_expert_plan(
            mapping.tp_size, mapping.enable_attention_dp
        )
        # Load-time switches (CODE_RULES ModelCore):
        # - _mxfp8_lowm: default on; set TRTLLM_K31_MXFP8_LOWM=0 to disable SM103 low-M MXFP8 path.
        # - _shared_front_fold: default on; set TRTLLM_K31_MXFP8_SHARED_FRONT_FOLD=0 to disable lossless BF16 weights.
        # - _bf16_decode_max_rows: on TEP (attention-TP, non-ADP) TP8/TP16/TP32, run shared experts in lossless BF16
        #   for M <= 256 (decode/verify) while keeping M > 256 (prefill) on MXFP8. Set
        #   TRTLLM_K31_NV_TEP_SHARED_BF16_MAX_ROWS=0 at load time to revert to MXFP8 for bisection.
        self._mxfp8_lowm = mxfp8_lowm_enabled()
        self._situ_pdl = get_env_enable_pdl()
        self._shared_front_fold = mxfp8_shared_front_fold_enabled()
        raw_bf16_rows = os.environ.get("TRTLLM_K31_NV_TEP_SHARED_BF16_MAX_ROWS", "").strip()
        self._bf16_decode_max_rows = (
            (int(raw_bf16_rows) if raw_bf16_rows else MXFP8_LOWM_MAX_M)
            if (not mapping.enable_attention_dp and mapping.tp_size in (8, 16, 32))
            else 0
        )

    def finalize_weights(self) -> None:
        """Relay gate_up and down MXFP8 scales to R128c4 order, build narrow-K pad if needed,
        and materialize lossless BF16 weights for TEP decode/verify and front-folding."""
        self.gate_up_proj.finalize_weights()
        self.down_proj.finalize_weights()
        self._down_weight_padded = None
        self._down_k_pad = 0
        k_real = self.down_proj.in_features
        if k_real % 128 != 0 and self.down_proj.weight.is_cuda:
            k_pad = ((k_real + 127) // 128) * 128
            w_pad = torch.zeros(
                (self.down_proj.out_features, k_pad),
                dtype=torch.uint8,
                device=self.down_proj.weight.device,
            )
            w_pad[:, :k_real] = self.down_proj.weight.data.view(torch.uint8)
            self._down_weight_padded = w_pad.view(torch.float8_e4m3fn)
            self._down_k_pad = k_pad
        self._front_gate_up_bf16_weight = None
        self._low_m_down_bf16_weight = None
        need_bf16_decode = self._bf16_decode_max_rows > 0 and mxfp8_shared_front_fold_enabled()
        need_front_fold = (
            self.gate_up_proj.tp_size in (16, 32)
            and not self.gate_up_proj.mapping.enable_attention_dp
            and mxfp8_shared_front_fold_enabled()
        )
        if (need_bf16_decode or need_front_fold) and not self.gate_up_proj.weight.is_meta:
            # Every finite E4M3 * 2^(e - 127) weight represents identically in BF16 with zero error.
            with torch.no_grad():
                self._front_gate_up_bf16_weight = (
                    dequantize_mxfp8(
                        self.gate_up_proj.weight.data, self.gate_up_proj.swizzled_scale
                    )
                    .to(torch.bfloat16)
                    .contiguous()
                )
                if (need_bf16_decode or self.gate_up_proj.tp_size == 32) and (
                    not self.down_proj.weight.is_meta
                ):
                    self._low_m_down_bf16_weight = (
                        dequantize_mxfp8(self.down_proj.weight.data, self.down_proj.swizzled_scale)
                        .to(torch.bfloat16)
                        .contiguous()
                    )

    def _use_fused_situ_preq(self, m: int) -> bool:
        """Return True when fused zero-memset ``situ_and_mul_mxfp8 -> preq down`` beats BF16 hand-off."""
        if self._down_weight_padded is not None:
            return True
        k_down = self.down_proj.in_features
        if k_down % 128 != 0:
            return False
        if k_down == 384:
            return m >= 16
        if k_down == 768:
            return m >= 33
        if k_down == 6144:
            return m >= 64 or (self._shared_verify and m in range(18, 61, 6))
        return m >= 33

    def activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """``situ_and_mul`` over the rows of ``[gate | up]`` (leading dims kept)."""
        return situ_and_mul(
            gate_up.reshape(-1, gate_up.shape[-1]), self.beta, self.linear_beta
        ).reshape(*gate_up.shape[:-1], gate_up.shape[-1] // 2)

    def forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        """MLP output; with ``reduce`` False returns this rank's unreduced partial."""
        assert (
            self.gate_up_proj.swizzled_scale is not None
            and self.down_proj.swizzled_scale is not None
        ), "MXFP8 shared MLP used before finalize_weights"
        rows = x.reshape(-1, x.shape[-1])
        m = rows.shape[0]
        if m == 0:
            return rows.new_empty(
                (*x.shape[:-1], self.down_proj.out_features), dtype=torch.bfloat16
            )
        if (
            m <= self._bf16_decode_max_rows
            and self._front_gate_up_bf16_weight is not None
            and self._low_m_down_bf16_weight is not None
        ):
            plan = self._k31_low_m_plan
            if (
                plan is not None
                and low_m_choice(plan, rows, self._front_gate_up_bf16_weight) is not None
            ):
                gate_up = k31_low_m_linear(rows, self._front_gate_up_bf16_weight, plan, True)
            else:
                gate_up = F.linear(rows, self._front_gate_up_bf16_weight)
            act = situ_and_mul(gate_up, self.beta, self.linear_beta)
            if (
                plan is not None
                and low_m_choice(plan, act, self._low_m_down_bf16_weight) is not None
            ):
                out = k31_low_m_linear(act, self._low_m_down_bf16_weight, plan, True)
            else:
                out = F.linear(act, self._low_m_down_bf16_weight)
            out = out.reshape(*x.shape[:-1], self.down_proj.out_features)
            if self.down_proj.all_reduce is not None and reduce:
                out = allreduce_module(out, self.down_proj.all_reduce, FUSION_NONE, None, None)
            return out
        gate_up = mxfp8_project(
            rows,
            self.gate_up_proj.weight,
            self.gate_up_proj.swizzled_scale,
            shared_verify=self._shared_verify,
        )
        if (
            get_sm_version() == 103
            and IS_CUTLASS_DSL_AVAILABLE
            and not torch.compiler.is_compiling()
            and self._mxfp8_lowm
            and rows.is_cuda
        ):
            if m <= MXFP8_LOWM_MAX_M and self._use_fused_situ_preq(m):
                down_w = (
                    self._down_weight_padded
                    if self._down_weight_padded is not None
                    else self.down_proj.weight
                )
                d_pad = self._down_k_pad if self._down_weight_padded is not None else None
                xq, xs = situ_and_mul_mxfp8(
                    gate_up,
                    self.beta,
                    self.linear_beta,
                    zero_padding=False,
                    use_pdl=self._situ_pdl,
                    d_pad=d_pad,
                )
                preq_tactic = (
                    select_shared_verify_preq_tactic(
                        m, self.down_proj.out_features, self.down_proj.in_features
                    )
                    if self._shared_verify and self._down_weight_padded is None
                    else None
                )
                out = run_mxfp8_lowm_prequantized(
                    xq, xs, down_w, self.down_proj.swizzled_scale, tactic=preq_tactic
                )
            elif m > MXFP8_LOWM_MAX_M and self.down_proj.in_features % 128 == 0:
                xq, xs = situ_and_mul_mxfp8(
                    gate_up, self.beta, self.linear_beta, zero_padding=True, use_pdl=self._situ_pdl
                )
                out = mxfp8_gemm_prequantized(
                    xq, xs, self.down_proj.weight, self.down_proj.swizzled_scale
                )
            else:
                act = situ_and_mul(gate_up, self.beta, self.linear_beta)
                out = mxfp8_project(
                    act,
                    self.down_proj.weight,
                    self.down_proj.swizzled_scale,
                    shared_verify=self._shared_verify,
                )
        else:
            act = situ_and_mul(gate_up, self.beta, self.linear_beta)
            out = mxfp8_project(act, self.down_proj.weight, self.down_proj.swizzled_scale)
        out = out.reshape(*x.shape[:-1], self.down_proj.out_features)
        if self.down_proj.all_reduce is not None and reduce:
            out = allreduce_module(out, self.down_proj.all_reduce, FUSION_NONE, None, None)
        return out

    def low_m_down(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        """MXFP8/BF16 down projection (drop-in parity with ``K31SituMLP.low_m_down``)."""
        rows = x.reshape(-1, x.shape[-1])
        if self._low_m_down_bf16_weight is not None and (
            rows.shape[0] <= self._bf16_decode_max_rows
            or (
                self.gate_up_proj.tp_size == 32
                and rows.shape[0] <= MXFP8_LOWM_MAX_M
                and (not reduce or self.down_proj.all_reduce is None)
                and self._shared_front_fold
            )
        ):
            plan = self._k31_low_m_plan
            if (
                plan is not None
                and low_m_choice(plan, rows, self._low_m_down_bf16_weight) is not None
            ):
                out = k31_low_m_linear(rows, self._low_m_down_bf16_weight, plan, True)
            else:
                out = F.linear(rows, self._low_m_down_bf16_weight)
            out = out.reshape(*x.shape[:-1], self.down_proj.out_features)
            if self.down_proj.all_reduce is not None and reduce:
                out = allreduce_module(out, self.down_proj.all_reduce, FUSION_NONE, None, None)
            return out
        return self.down_proj(x, reduce=reduce)

    def low_m_gate_up_act(self, x: torch.Tensor) -> torch.Tensor:
        """MXFP8/BF16 gate/up + SiTU activation (drop-in parity with ``K31SituMLP.low_m_gate_up_act``)."""
        rows = x.reshape(-1, x.shape[-1])
        if (
            self._front_gate_up_bf16_weight is not None
            and rows.shape[0] <= self._bf16_decode_max_rows
        ):
            plan = self._k31_low_m_plan
            if (
                plan is not None
                and low_m_choice(plan, rows, self._front_gate_up_bf16_weight) is not None
            ):
                gate_up = k31_low_m_linear(rows, self._front_gate_up_bf16_weight, plan, True)
            else:
                gate_up = F.linear(rows, self._front_gate_up_bf16_weight)
            return self.activation(gate_up.reshape(*x.shape[:-1], -1))
        return self.activation(self.gate_up_proj(x))

    def low_m_forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        """MXFP8 MLP forward (drop-in parity with ``K31SituMLP.low_m_forward``)."""
        return self.forward(x, reduce=reduce)
