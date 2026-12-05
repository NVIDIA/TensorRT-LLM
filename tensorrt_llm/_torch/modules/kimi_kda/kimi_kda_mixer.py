# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 KDA production frontend for the TensorRT-LLM PyTorch executor.

The checkpoint-visible projections, short convolutions, forget/beta gates,
and gated output norm mirror the HF ``KimiDeltaAttention`` structure. The
delta-rule inner loop dispatches to the optimized Blackwell prefill,
decode, and verification kernels, with explicit FLA fallbacks.

Cache ownership
---------------
The module reads and updates three short-convolution states in the combined
``[slots, 3D, W - 1]`` bf16 pool and one delta-rule recurrent state in the
``[slots, H, V, K]`` fp32 pool. It owns the ``AttentionMetadata`` split,
cache-slot indexing, and speculative-verification state handling directly.
"""

from __future__ import annotations

import functools
import math
import os
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List, NamedTuple, Optional, Tuple, Union

import torch
from fla.modules import ShortConvolution
from torch import nn

from ....models.modeling_utils import QuantConfig
from ....quantization import QuantAlgo
from ...attention.backends import AttentionMetadata
from ...cute_dsl_utils import sm_reserve
from ...distributed import AllReduce, AllReduceStrategy
from ...distributed.ops import (
    LamportPending,
    LamportResult,
    bf16_oproj_ar_finish_enabled,
    push_bf16_projection,
    push_fp8_projection,
)
from ...model_config import ModelConfig
from ...pyexecutor.breakable_cuda_graph import eager_on_graph, is_in_breakable_cuda_graph
from ...utils import get_model_extra_attrs
from ..linear import Linear
from ..low_m_gemm import planned_low_m_linear
from ..low_m_gemm_plans import kimi_k31_decode_plan
from ..mamba.causal_conv1d import causal_conv1d_fn
from ..mamba.fuse_elementwise_ops import extract_transpose_prefill_slice
from ..mamba.layernorm_gated import RMSNorm, rms_norm_gated_token_major
from ..mamba.recurrent_state_cache import reset_recurrent_state_rows
from ..multi_stream_utils import maybe_execute_in_parallel
from ._kda_kernels import KDAKernelDispatch, fused_kda_post_conv

if TYPE_CHECKING:
    from ..mamba.mamba2_metadata import Mamba2Metadata

if TYPE_CHECKING:
    from .kimi_k3_mamba_metadata import KDASnapshotPlan

_KDA_INDEXED_STATE_POOL_ENABLED = os.environ.get("TLLM_KDA_ENABLE_INDEXED_STATE_POOL", "1") == "1"
# Heuristic ported from SGLang's Blackwell cutoff:
# https://github.com/sgl-project/sglang/blob/e84bbf68efb683c9e2eef4168c5198042544599d/python/sglang/srt/models/kimi_k3.py#L946-L954
# It has not been tuned for TensorRT-LLM; benchmark and retune it for TRT-LLM's
# projection kernels. Verify intentionally counts B * num_steps because those
# flattened token rows form the projection GEMMs' M dimension.
_KDA_BFA_MULTISTREAM_MAX_ROWS = 128
# Kimi K3.1 verify projections with more rows than the aux-first minimum issue the [f_a | b] -> f_b chain on the
# aux stream before the qkvg GEMM: otherwise the gate GEMMs only get SMs once the wide qkvg GEMM drains and then
# hold up the verify kernel (GB300 TEP8 DSpark6 batch 16: verify start 6.8 us after the qkvg GEMM). Smaller
# batches run the planned qkvg GEMM better issued first: the minimum is 63 rows with 12+ heads per rank (TEP8),
# 32 with fewer (TEP16). Such batches also take the aux stream up to _KDA_AUX_FIRST_MAX_ROWS rows instead of
# _KDA_BFA_MULTISTREAM_MAX_ROWS. Same kernels on the same inputs: bitwise the default order.
_KDA_AUX_FIRST_MAX_ROWS = 256
# With the recurrent verify (BF16 full-rank gate): verify batches of up to _KDA_VERIFY_REC_FAB_MAX_REQUESTS
# requests compute beta and the forget gate with one k3_kda_fab_proj launch ([f_a | b], then f_b on its BF16 f_a) on
# the aux stream beside the QKVG GEMM, instead of the [f_a | b] GEMM, its split-K reduce and the f_b GEMM. The
# fused kernel accumulates in another order, so beta and the f_a it feeds to f_b can differ from the separate
# GEMMs by one BF16 rounding step (not bitwise). Larger batches keep the separate projections: the fused kernel's
# few CTAs lose to the split-K chain once its tile count grows.
_KDA_VERIFY_REC_FAB_MAX_REQUESTS = 4
# Decode verify computes beta and the forget gate with one fused CuTe kernel ([f_a | b]
# projection, then f_b on its BF16 f_a), sized to run next to the QKVG GEMM, for up to this
# many rows on the aux stream (full-rank output gate only).
_KDA_FAB_FUSED = os.environ.get("TRTLLM_K3_KDA_FAB_FUSED", "0") == "1"
_KDA_FAB_FUSED_MAX_ROWS = 256
# Decode verify without the forget-gate round trip (takes precedence over
# TRTLLM_K3_KDA_FAB_FUSED). Up to _KDA_FAB_FUSED_MAX_ROWS rows, k3_kda_fab runs in f_a mode
# (BF16 [f_a | b] only) next to the QKVG GEMM and the verify kernel computes the forget gate
# from f_a itself, when that kernel runs in one wave or the QKVG GEMM has left the low-M
# kernel (more rows than _KDA_FUSED_FB_LOWM_ROWS: DeepGEMM on every SM, which the full fab
# kernel slows down more). The f_b MMA costs every wave of the verify kernel, so multi-wave
# low-M batches keep the full fab kernel. Larger row counts run the [f_a | b] -> f_b chain on
# the aux stream as well, with f_b reading the strided f_a view directly.
_KDA_DECODE_FUSED_FAB = os.environ.get("TRTLLM_K3_KDA_DECODE_FUSED_FAB", "0") == "1"
_KDA_FUSED_FB_LOWM_ROWS = 224
# Launch the verify kernel as a programmatic dependent of the QKVG projection: its state, replay
# and weight loads run before griddepcontrol.wait. Defaults to TRTLLM_K3_KDA_DECODE_FUSED_FAB.
_KDA_DECODE_PDL = (
    os.environ.get("TRTLLM_K3_KDA_DECODE_PDL", "1" if _KDA_DECODE_FUSED_FAB else "0") == "1"
)
# A PDL launch always takes the v2 verify kernel, so with TRTLLM_K3_KDA_DECODE_PDL a multi-wave
# verify (more (head, request) tiles than SMs: DEP16 from 2 requests, TEP8 from 14) loses the
# two-CTA kernel (K3 GB300: b32 18.3 -> 16.1 us, b128 51.5 ->
# 41.9 us per layer with the two-CTA kernel). TRTLLM_K3_KDA_PDL_MULTIWAVE=0 (default) launches
# those grids without PDL so they keep the two-CTA kernel; 1 restores the PDL v2 launch. Both
# kernels give the same bits.
_KDA_PDL_MULTIWAVE = os.environ.get("TRTLLM_K3_KDA_PDL_MULTIWAVE", "0") == "1"


class _KdaPrequantizedCore(NamedTuple):
    """MXFP8 KDA core emitted by the fused verify epilogue.

    ``activation`` is the ``[tokens, H * V]`` E4M3 post-o_norm core and
    ``scale`` its UE8M0 1x128 scales in the flat uint8 R128c4 layout that
    ``o_proj.forward_prequantized`` consumes.
    """

    activation: torch.Tensor
    scale: torch.Tensor


@dataclass
class _KDAPrefillState:
    kernel_pool: torch.Tensor
    kernel_indices: torch.Tensor
    recurrent_in: torch.Tensor | None
    staged_state: torch.Tensor | None
    use_indexed_state: bool


def _use_fused_fab(
    x: torch.Tensor, bfa_weight: torch.Tensor, fb_weight: torch.Tensor, num_heads: int
) -> bool:
    """Whether ``trtllm::k3_kda_fab_proj`` is enabled and accepts these operands."""
    if not (_KDA_FAB_FUSED or _KDA_DECODE_FUSED_FAB):
        return False
    return _fab_accepts(x, bfa_weight, fb_weight, num_heads)


def _fab_accepts(
    x: torch.Tensor, bfa_weight: torch.Tensor, fb_weight: torch.Tensor, num_heads: int
) -> bool:
    """Whether ``trtllm::k3_kda_fab_proj`` accepts these operands (outside ``torch.compile``)."""
    if torch.compiler.is_compiling() or not x.is_contiguous():
        return False
    from ...attention.kernels.blackwell.kimi_k3_kda import k3_kda_fab

    return k3_kda_fab.can_use_k3_kda_fab(
        x.reshape(-1, x.shape[-1]), bfa_weight, fb_weight, num_heads
    )


def _disagg_role() -> str:
    """``TRTLLM_DISAGG_ROLE`` exported by trtllm-serve: "context", "generation" or "" (aggregated)."""
    return os.environ.get("TRTLLM_DISAGG_ROLE", "")


@functools.cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _verify_kernel_single_wave(num_heads: int, num_requests: int, device: torch.device) -> bool:
    """Whether ``kda_mtp_decode``'s v2 grid (value-row split, cluster pairs up to
    ``SPLIT_MAX_TILES`` tiles, or one CTA per tile) fits in one wave of one CTA per SM."""
    from ...custom_ops.cute_dsl_kimi_k3_kda_mtp_ops import verify_ctas

    index = device.index if device.index is not None else torch.cuda.current_device()
    ctas = verify_ctas(num_heads, num_requests, device, use_pdl=_KDA_DECODE_PDL)
    return ctas <= _num_sms(index)


def _verify_two_cta(num_heads: int, num_requests: int, device: torch.device) -> bool:
    """Whether ``kda_mtp_decode`` runs its two-CTA kernel: grids with more (head, request) tiles
    than SMs (the kernel's selection rule)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    return num_heads * num_requests > _num_sms(index)


def _use_fab_fa(
    x: torch.Tensor, bfa_weight: torch.Tensor, fb_weight: torch.Tensor, num_heads: int
) -> bool:
    """Whether the verify gate comes from ``trtllm::k3_kda_fab_fa`` + the in-kernel f_b.

    ``x`` is the ``[requests, steps, hidden]`` verify input."""
    if not _KDA_DECODE_FUSED_FAB or torch.compiler.is_compiling() or not x.is_contiguous():
        return False
    num_rows = x.shape[0] * x.shape[1]
    if num_rows <= _KDA_FUSED_FB_LOWM_ROWS and not _verify_kernel_single_wave(
        num_heads, x.shape[0], x.device
    ):
        return False
    if _verify_two_cta(num_heads, x.shape[0], x.device):
        # the two-CTA verify kernel reads the forget gate; the full fab kernel produces it
        return False
    if (
        fb_weight.dtype != torch.bfloat16
        or not fb_weight.is_contiguous()
        or tuple(fb_weight.shape) != (num_heads * 128, 128)
        or fb_weight.data_ptr() % 16
    ):
        return False
    from ...attention.kernels.blackwell.kimi_k3_kda import k3_kda_fab

    return k3_kda_fab.can_use_k3_kda_fab_fa(
        x.reshape(-1, x.shape[-1]), bfa_weight, num_heads, fb_weight
    )


def _o_proj_takes_mxfp8(o_proj: nn.Module) -> bool:
    """Whether ``o_proj`` takes the Rubin MXFP8 operand of the verify kernel's epilogue
    (``forward_prequantized``) rather than BF16."""
    return bool(getattr(o_proj, "supports_prequantized_input", False))


def _meta_safe_cast_dtype(
    module: nn.Module, dtype: torch.dtype, keep: Tuple[str, ...] = ()
) -> None:
    """Cast floating parameters while preserving meta-device construction.

    ``Module.to`` dispatches ``aten._to_copy``, which ``MetaInitMode`` rejects
    and would force the full model to fall back to eager CPU construction.
    Meta values are uninitialized, so dtype-only reallocation via
    ``empty_like`` is equivalent there; materialized tensors use ``to``.
    The module's own parameters named in ``keep`` stay in their dtype.
    """

    def _cast(tensor: torch.Tensor) -> torch.Tensor:
        if not tensor.is_floating_point():
            return tensor
        if tensor.is_meta:
            return torch.empty_like(tensor, dtype=dtype)
        return tensor.to(dtype=dtype)

    for child in module.children():
        if isinstance(child, Linear) and child.has_fp8_block_scales:
            continue
        child._apply(_cast)
    for name, param in module.named_parameters(recurse=False):
        if name in keep:
            continue
        # Pass the parameter, not param.data: reading .data detaches, and
        # MetaInitMode rejects aten.detach on a meta tensor, so casting the
        # module's own parameters under meta init raised MetaInitException
        # before _cast ever got to its is_meta branch.
        param.data = _cast(param)


def _stage_state_rows(ssm_pool: torch.Tensor, slot_indices: torch.Tensor) -> torch.Tensor:
    """Dense fp32 copy of the addressed recurrent-state rows.

    The fp32-only consumers (native decode/verification and FLA cores) run on
    this copy when the pool is bf16; ``_writeback_state_rows`` rounds it back into the pool.
    """
    return ssm_pool.index_select(0, slot_indices.long()).float()


def _writeback_state_rows(
    ssm_pool: torch.Tensor, slot_indices: torch.Tensor, rows: torch.Tensor
) -> None:
    """Scatter dense state rows back into the pool, rounded to the pool dtype."""
    ssm_pool.index_copy_(0, slot_indices.long(), rows.to(ssm_pool.dtype))


def _store_snapshot_conv_windows(
    conv_input: torch.Tensor,
    conv_pool: torch.Tensor,
    snapshot: "KDASnapshotPlan",
    token_major: bool,
) -> None:
    """Copy the raw convolution window ending before each snapshot point into its slot.

    ``conv_input`` is the pre-convolution projection, ``[3D, T]`` or with
    ``token_major`` ``[T, 3D]`` (or ``[T, 4D]`` with the gate columns last,
    which are not part of the window); ``conv_pool`` is ``[slots, 3D, W - 1]``. A
    snapshot point is at least one KDA chunk into its sequence's step, so the
    window never reaches the sequence's previous convolution state.
    """
    window = conv_pool.shape[-1]
    offsets = torch.arange(-window, 0, device=conv_input.device)
    token_indices = (snapshot.token_indices[:, None] + offsets).reshape(-1)
    if token_major:
        rows = conv_input[:, : conv_pool.shape[1]].index_select(0, token_indices)
        windows = rows.view(snapshot.num_snapshots, window, -1).transpose(1, 2)
    else:
        columns = conv_input.index_select(1, token_indices)
        windows = columns.view(-1, snapshot.num_snapshots, window).transpose(0, 1)
    conv_pool.index_copy_(0, snapshot.slots, windows.to(conv_pool.dtype))


def _kda_split_conv_sections(
    conv_state: torch.Tensor, dim: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a gathered ``[N, 3D, W - 1]`` convolution cache into Q/K/V."""
    return (
        conv_state[:, :dim].contiguous(),
        conv_state[:, dim : 2 * dim].contiguous(),
        conv_state[:, 2 * dim :].contiguous(),
    )


def _kda_expand_fla_conv_cache(conv_state: torch.Tensor) -> torch.Tensor:
    """Left-pad a production ``W - 1`` cache to FLA's full ``W`` window."""
    return torch.nn.functional.pad(conv_state, (1, 0))


def _extract_kda_extra_attrs(layer_idx: str):
    """Resolve the live attention metadata and KDA module for ``layer_idx``."""
    extra_attrs = get_model_extra_attrs()
    assert extra_attrs is not None, "Model extra attrs is not set"

    metadata_ref = extra_attrs.get("attention_metadata")
    assert metadata_ref is not None, "Attention metadata is not set"
    metadata = metadata_ref()
    assert isinstance(metadata, AttentionMetadata), "Metadata must be AttentionMetadata"

    kda_layers = extra_attrs.get("kda_layers")
    assert kda_layers is not None, "KDA layer registry is not set"
    kda_layer_ref = kda_layers.get(layer_idx)
    assert kda_layer_ref is not None, f"Cannot find KDA layer for layer {layer_idx}"
    kda_layer = kda_layer_ref()
    assert isinstance(kda_layer, KimiKDALinearAttention), "KDA layer must be KimiKDALinearAttention"
    return metadata, kda_layer


def kda_core_inplace(hidden_states: torch.Tensor, layer_idx: str, output: torch.Tensor) -> None:
    """Run the metadata-dependent KDA core and write it into ``output``.

    Rows past the live batch (prefill-graph padding) are zeroed: the buffer is graph-pool memory another
    capture may have left non-finite, and the rows reach the MoE router after ``o_proj``.
    """
    metadata, kda_layer = _extract_kda_extra_attrs(layer_idx)
    kda_layer._forward_impl(hidden_states, metadata, output=output)
    if output.shape[0] > metadata.num_tokens:
        output[metadata.num_tokens :].zero_()


maybe_bcg_kda_core_inplace = eager_on_graph(kda_core_inplace)


class KimiKDALinearAttention(nn.Module):
    """Production Kimi K3 KDA module with direct cache-pool ownership."""

    # TRTLLM_K3_L2PF_V2: set by the model to its prefetch controller's "attention_moe" fork of this
    # layer, called with the verify rows once the projections are issued.
    l2pf_attention_hook: Optional[Callable[[int], None]] = None

    def __init__(
        self,
        cfg,
        layer_idx: int,
        mapping=None,
        allreduce_strategy=AllReduceStrategy.AUTO,
        aux_stream: Optional[torch.cuda.Stream] = None,
        model_config: Optional[ModelConfig] = None,
        reduce_output: bool = True,
    ) -> None:
        super().__init__()
        lin = cfg.linear_attn_config
        self.hidden_size = cfg.hidden_size
        self.layer_idx = layer_idx
        self.head_dim = lin["head_dim"]
        self.head_k_dim = self.head_dim
        self.conv_size = lin["short_conv_kernel_size"]
        self.use_full_rank_gate = lin.get("use_full_rank_gate", True)
        self.gate_lower_bound = lin.get("gate_lower_bound", None)
        self.rms_norm_eps = cfg.rms_norm_eps
        self._use_indexed_ssm_pool = _KDA_INDEXED_STATE_POOL_ENABLED
        self._decode_gemm_plan = kimi_k31_decode_plan(cfg)
        # Kimi K3.1 (the config whose MLA layers carry a DSA indexer): K3.1-only verify schedules.
        self._is_k31 = getattr(cfg, "dsa_config", None) is not None

        if mapping is not None and mapping.tp_size > 1 and not mapping.enable_attention_dp:
            self._kda_tp_size = mapping.tp_size
        else:
            self._kda_tp_size = 1
        self._kda_tp_rank = mapping.tp_rank if self._kda_tp_size > 1 else 0
        # Recurrent verify (Kimi K3.1 disaggregated generation servers without attention DP, FP32
        # state, BF16 output with the fused gated RMSNorm): the fused verify runs kda_verify_rec, an
        # FP32 CUDA-core delta-rule recurrence over a cluster of CTAs per (head, request), instead of
        # the 3xTF32 chunk-form kernels; same contract and replay semantics, caches and conv windows,
        # outputs / committed state equal to FP32 rounding (not bitwise). It runs as a programmatic
        # dependent (state, replay entries, conv windows and weights loaded before
        # griddepcontrol.wait) that releases o_proj right after the wait and writes the core straight
        # into the caller's buffer. Attention-DP, context and aggregated servers keep the tensor-core
        # kernels.
        self._verify_rec = (
            mapping is not None
            and not mapping.enable_attention_dp
            and _disagg_role() == "generation"
        )
        # reduce_output=False returns the row-sharded o_proj partials; the
        # caller owns the reduction (helix_a2a reduce-scatters them).
        self._o_allreduce = (
            AllReduce(mapping=mapping, strategy=allreduce_strategy, dtype=torch.bfloat16)
            if self._kda_tp_size > 1 and reduce_output
            else None
        )
        # Set by the decoder layer for one forward (A_mid's in-place read): a pushed o_proj
        # all-reduce may be finished in place and returned as a LamportResult.
        self.ar_result_in_place = False
        # Set by the decoder layer for one forward (A_mid's fused finish): a pushed o_proj
        # all-reduce may be returned unfinished, as a LamportPending that A_mid finishes.
        self.ar_finish_deferred = False

        num_heads = lin["num_heads"]
        if num_heads % self._kda_tp_size != 0:
            raise ValueError(
                f"KDA num_heads {num_heads} not divisible by tp_size {self._kda_tp_size}"
            )
        self.num_heads = num_heads // self._kda_tp_size
        self._aux_first_min_rows = 63 if self.num_heads >= 12 else 32
        self.num_k_heads = self.num_heads
        projection_size = self.num_heads * self.head_dim
        self.proj_size = projection_size

        projection_quant_configs = (model_config.quant_config_dict or {}) if model_config else {}
        default_quant_config = (
            model_config.quant_config if model_config else None
        ) or QuantConfig()
        fp8_projections = ("q_proj", "k_proj", "v_proj", "g_proj", "o_proj")
        declared = [
            projection_quant_configs.get(name, default_quant_config).quant_algo
            for name in fp8_projections
        ]
        if any(algo is not None for algo in declared) and not all(
            algo == QuantAlgo.FP8_BLOCK_SCALES for algo in declared
        ):
            raise ValueError("KDA requires all q/k/v/g/o projections to be declared FP8 together")

        def projection(name: str, in_features: int, out_features: int) -> nn.Module:
            quant_config = projection_quant_configs.get(name, default_quant_config)
            if quant_config.quant_algo is None:
                return nn.Linear(in_features, out_features, bias=False)
            if in_features % 128 or out_features % 128:
                raise ValueError("KDA FP8 projection shards must be aligned to 128x128 blocks")
            return Linear(
                in_features,
                out_features,
                bias=False,
                dtype=torch.bfloat16,
                quant_config=quant_config,
                reduce_output=False,
                use_cute_dsl_blockscaling_mm=(
                    model_config.use_cute_dsl_blockscaling_mm if model_config else False
                ),
            )

        # Keep the logical projections separate for checkpoint-compatible
        # parameter names and portable fallbacks. After weight loading, the
        # Blackwell path aliases them into one fused QKVG weight buffer.
        self.q_proj = projection("q_proj", self.hidden_size, projection_size)
        self.k_proj = projection("k_proj", self.hidden_size, projection_size)
        self.v_proj = projection("v_proj", self.hidden_size, projection_size)
        self.q_conv1d = ShortConvolution(
            hidden_size=projection_size, kernel_size=self.conv_size, activation="silu"
        )
        self.k_conv1d = ShortConvolution(
            hidden_size=projection_size, kernel_size=self.conv_size, activation="silu"
        )
        self.v_conv1d = ShortConvolution(
            hidden_size=projection_size, kernel_size=self.conv_size, activation="silu"
        )

        self.A_log = nn.Parameter(
            torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16))
        )
        self.f_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.f_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)
        # dt_bias must be initialized: torch.empty heap garbage can contain
        # NaN bit patterns, which poison both the optimized and FLA gates in
        # randomly-constructed modules (parity tests) — TRTLLM-15204. This
        # matches FLA's KDA init (inverse-softplus of dt ~ LogUniform[1e-3,
        # 1e-1], fla/layers/kda.py) in its small-dt regime where
        # softplus(x) ≈ exp(x), expressed as a single uniform_ so it stays on
        # MetaInitMode's random-init allowlist (exp/expm1/clamp would raise
        # MetaInitException and force the full-CPU-init fallback). Checkpoint
        # loading overwrites the value either way.
        self.dt_bias = nn.Parameter(
            torch.empty(projection_size, dtype=torch.float32).uniform_(
                math.log(1e-3), math.log(1e-1)
            )
        )
        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)

        if self.use_full_rank_gate:
            self.g_proj = projection("g_proj", self.hidden_size, projection_size)
        else:
            self.g_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
            self.g_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)
        self.o_norm = RMSNorm(self.head_dim, eps=self.rms_norm_eps)
        if not self.o_norm.weight.is_meta:
            nn.init.ones_(self.o_norm.weight)
        self.o_proj = projection("o_proj", projection_size, self.hidden_size)
        # Installed together by the FP8 weight loader as the fused
        # [q | k | v | g] projection and its output-section metadata.
        self.qkvg_proj: Optional[nn.Module] = None
        self.qkvg_split_sizes: Optional[List[int]] = None
        # The checkpoint stores A_log and dt_bias in fp32 and the gate math
        # consumes them in fp32. Kimi K3 rounds them to bf16 with the rest of
        # the module; Kimi K3.1 (kda_fp32_gate_params) keeps the fp32 values.
        keep = ("A_log", "dt_bias") if getattr(cfg, "kda_fp32_gate_params", False) else ()
        _meta_safe_cast_dtype(self, torch.bfloat16, keep=keep)

        # The optimized decode/verify kernels specialize the Kimi K3
        # K == V == 128 shape. Other shapes must use the portable fallback.
        kernel_shape_ok = self.head_k_dim == 128 and self.head_dim == 128
        self._dispatch = KDAKernelDispatch(
            use_optimized_prefill=(
                os.getenv("TLLM_KDA_ENABLE_OPT_PREFILL", "1") == "1"
                and kernel_shape_ok
                and self.conv_size == 4
                and self.gate_lower_bound is not None
                and math.isfinite(self.gate_lower_bound)
                and self.gate_lower_bound < 0
            ),
            use_optimized_decode=kernel_shape_ok,
            use_optimized_verify=kernel_shape_ok,
        )
        # SMs kept out of the prefill's persistent grids for a kernel resident
        # for the whole step; fixed before the model is built.
        self._prefill_sm_reserve = sm_reserve()

        self._fuse_prefill_conv = True

        # Fused prefill/decode/verify projection weights, built after checkpoint
        # load. BF16 uses separate fused [q | k | v | g] and [f_a | b]
        # GEMMs; FP8 fuses QKVG from checkpoint codes/scales and keeps BFA BF16.
        # Low-rank BF16 gates instead use [q | k | v], [f_a | g_a | b],
        # and batched [f_b; g_b]. FP8 fusion remains full-rank only.
        self._qkvg_proj_weight: Optional[torch.Tensor] = None
        self._bfa_proj_weight: Optional[torch.Tensor] = None
        # Low-rank gate only: ``[2, head_dim, D]`` transposed view of the
        # stacked ``[f_b; g_b]`` weights for one batched GEMM.
        self._gate_b_t: Optional[torch.Tensor] = None
        self._w_q_t = self._w_k_t = self._w_v_t = None
        self._A_log_f32 = self._dt_bias_f32 = self._onorm_w_f32 = None
        # Fork/join state for overlapping the small [f_a | b] -> f_b chain
        # with the wide QKVG projection during CUDA-graph execution.
        self._projection_aux_stream = aux_stream
        self._projection_fork_event = torch.cuda.Event()
        self._projection_join_event = torch.cuda.Event()
        # Output buffer for the inplace-only ``trtllm::kda_decode`` op.
        self._o_dense: Optional[torch.Tensor] = None
        self._packed_conv_weight: Optional[torch.Tensor] = None
        self._mtp_conv_weights: Optional[Tuple[torch.Tensor, ...]] = None

        self.register_to_config = False
        self.layer_idx_str = str(layer_idx)
        if model_config is not None:
            kda_layers = model_config.extra_attrs.setdefault("kda_layers", {})
            suffix = 0
            while self.layer_idx_str in kda_layers:
                self.layer_idx_str = f"{layer_idx}_{suffix}"
                suffix += 1
            kda_layers[self.layer_idx_str] = weakref.ref(self)
            self.register_to_config = True

    def finalize_decode_weights(self) -> None:
        """Build fused projection weights and decode constants after weight load.

        1. Separate fused ``[q | k | v | g]`` and ``[f_a | b]`` projections.
           Keeping the wide qkvg output aligned avoids degrading its GEMM
           kernel selection with the small f_a and b tails. Source parameters
           are repointed to row views of the fused buffers, so prefill and
           verify paths keep using them without duplicate weight storage.
        2. Kernel-layout constants that ``_decode_via_optimized`` used to
           rebuild with ~6 device kernels per layer per decode step:
           transposed conv weights (bf16 ``[W, D]``) and fp32 copies of
           ``A_log`` / ``dt_bias`` / ``o_norm.weight``.
        """
        if self._dispatch.decode_kernel_path != "optimized":
            return
        if self.q_proj.weight.device.type != "cuda":
            return
        with torch.no_grad():
            if self.use_full_rank_gate:
                qkvg_modules = (
                    self.q_proj,
                    self.k_proj,
                    self.v_proj,
                    self.g_proj,
                )
                bfa_modules = (self.f_a_proj, self.b_proj)
            else:
                # Low-rank gate: the output gate's ``g_a`` rows ride with the
                # other head-independent projections reading the same input
                # (``[f_a | g_a | b]``), and ``[f_b; g_b]`` become one batched
                # GEMM over adjacent columns of that result.
                qkvg_modules = (self.q_proj, self.k_proj, self.v_proj)
                bfa_modules = (self.f_a_proj, self.g_a_proj, self.b_proj)
                gate_b = self._merge_projection_weights((self.f_b_proj, self.g_b_proj))
                self._gate_b_t = gate_b.view(2, self.proj_size, self.head_dim).transpose(1, 2)
            if all(isinstance(module, nn.Linear) for module in qkvg_modules):
                self._qkvg_proj_weight = self._merge_projection_weights(qkvg_modules)
            elif self.use_full_rank_gate and all(
                isinstance(module, Linear) and module.has_fp8_block_scales
                for module in qkvg_modules
            ):
                self.qkvg_proj = self._fuse_checkpoint_projections(qkvg_modules)
                self.qkvg_split_sizes = [module.out_features for module in qkvg_modules]
            self._bfa_proj_weight = self._merge_projection_weights(bfa_modules, pad_rows_to=8)
            self._build_decode_kernel_constants()

    @staticmethod
    def _fuse_checkpoint_projections(modules: tuple[Linear, ...]) -> Linear:
        """Fuse block-aligned checkpoint pairs before backend scale preparation."""
        if any(module.out_features % 128 for module in modules[:-1]):
            raise ValueError("KDA FP8 fusion boundaries must be aligned to 128 rows")
        first = modules[0]
        with torch.device(first.weight.device):
            fused = Linear(
                first.in_features,
                sum(module.out_features for module in modules),
                bias=False,
                dtype=torch.bfloat16,
                quant_config=first.quant_config,
                reduce_output=False,
                use_cute_dsl_blockscaling_mm=first.use_cute_dsl_blockscaling_mm,
            )
        offset = 0
        scale_offset = 0
        for module in modules:
            rows = module.weight.shape[0]
            fused.weight.data[offset : offset + rows].copy_(module.weight.data)
            offset += rows
            scale_rows = module.weight_scale.shape[0]
            fused.weight_scale.data[scale_offset : scale_offset + scale_rows].copy_(
                module.weight_scale.data
            )
            scale_offset += scale_rows
        fused.input_scale.data = first.input_scale.data
        fused.inv_input_scale.data = first.inv_input_scale.data
        # DeepGEMM resmooths codes in place. The model loader aliases the
        # projection views only after each scale grid has been prepared.
        return fused

    def _planned_projection(self, x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
        """The decode GEMM plan's kernel for ``x @ weight.T``, or None to keep F.linear.

        ``x`` may carry leading batch dims (speculative verify views the rows as
        ``[B, T, hidden]``); the plan runs on the flattened rows.
        """
        if self._decode_gemm_plan is None or not x.is_contiguous():
            return None
        out = planned_low_m_linear(self._decode_gemm_plan, x.reshape(-1, x.shape[-1]), weight)
        return None if out is None else out.view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def _merge_projection_weights(
        modules: tuple[nn.Linear, ...], pad_rows_to: int = 1
    ) -> torch.Tensor:
        """Concatenate linear weights and repoint the modules to row views."""
        weights = [module.weight.data for module in modules]
        padding = (-sum(weight.shape[0] for weight in weights)) % pad_rows_to
        if padding:
            weights.append(weights[0].new_zeros((padding, weights[0].shape[1])))
        fused = torch.cat(weights, dim=0).contiguous()
        offset = 0
        for module in modules:
            rows = module.weight.shape[0]
            module.weight.data = fused[offset : offset + rows]
            offset += rows
        return fused

    def _build_decode_kernel_constants(self) -> None:
        """Kernel-layout constants shared by BF16 and FP8 projections."""
        self._w_q_t = (
            self.q_conv1d.weight.detach().squeeze(1).transpose(0, 1).to(torch.bfloat16).contiguous()
        )
        self._w_k_t = (
            self.k_conv1d.weight.detach().squeeze(1).transpose(0, 1).to(torch.bfloat16).contiguous()
        )
        self._w_v_t = (
            self.v_conv1d.weight.detach().squeeze(1).transpose(0, 1).to(torch.bfloat16).contiguous()
        )
        self._A_log_f32 = self.A_log.detach().float().contiguous()
        self._dt_bias_f32 = self.dt_bias.detach().float().contiguous()
        self._onorm_w_f32 = self.o_norm.weight.detach().float().contiguous()
        # Build the fused-verify conv constants eagerly too, so the first
        # verify call never allocates (a capture-unsafe lazy allocation).
        self._build_mtp_conv_weights()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        reduce_output: bool = True,
    ) -> torch.Tensor:
        """Select the eager path or breakable-CUDA-graph path.

        ``reduce_output=False`` returns this rank's row-parallel ``o_proj``
        partial; the caller owns the TP reduction (sequence-parallel prefill
        reduce-scatters it).
        """
        if self.register_to_config and is_in_breakable_cuda_graph():
            core = hidden_states.new_empty(
                (hidden_states.shape[0], self.num_heads, self.head_dim),
                dtype=torch.bfloat16,
            )
            maybe_bcg_kda_core_inplace(hidden_states, self.layer_idx_str, core)
        else:
            core = self._forward_impl(hidden_states, attn_metadata)
            num_padding_rows = hidden_states.shape[0] - attn_metadata.num_tokens
            if num_padding_rows > 0:
                # A step padded for a prefill CUDA graph but run eagerly (graph warmup, or a bucket
                # without a capture): the core covers the live rows, the padding rows are zero.
                core = torch.cat([core, core.new_zeros((num_padding_rows,) + core.shape[1:])])
        return self._project_output(
            core,
            generation_only=attn_metadata.num_contexts == 0,
            reduce_output=reduce_output,
        )

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, _KdaPrequantizedCore]:
        """Run metadata-dependent KDA prefill/decode/verify dispatch.

        ``output`` is the BCG post-o_norm, pre-o_proj core buffer. When it
        is supplied, subpaths fill and return its corresponding slices;
        otherwise this method returns an allocated core tensor. A
        verify-only batch without ``output`` may instead return the fused
        verify epilogue's MXFP8 core (see ``forward_verify_fused``).
        """
        mamba_metadata = attn_metadata.mamba_metadata
        num_prefills = attn_metadata.num_contexts
        num_ctx_tokens = attn_metadata.num_ctx_tokens
        num_tokens = attn_metadata.num_tokens
        batch_size = attn_metadata.seq_lens.shape[0]
        state_indices = mamba_metadata.state_indices[:batch_size]
        cu_seqlens = mamba_metadata.query_start_loc_long[: num_prefills + 1]
        num_decodes = batch_size - num_prefills

        layer_cache = attn_metadata.kv_cache_manager.mamba_layer_cache(self.layer_idx)
        conv_pool = layer_cache.conv  # [slots, 3D, W - 1] bf16
        ssm_pool = layer_cache.temporal  # [slots, H, V, K] fp32 or bf16
        generation_state_indices = getattr(mamba_metadata, "generation_state_indices", None)
        if generation_state_indices is None:
            generation_state_indices = state_indices[num_prefills:]

        cores: List[torch.Tensor] = []
        if num_prefills > 0:
            prefill_core = self.forward_prefill(
                hidden_states[:num_ctx_tokens],
                cu_seqlens,
                mamba_metadata,
                num_prefills,
                conv_pool,
                ssm_pool,
                state_indices[:num_prefills],
                layer_cache,
                output=output[:num_ctx_tokens] if output is not None else None,
            )
            if output is None:
                cores.append(prefill_core)
        if num_decodes > 0:
            decode_rows = num_tokens - num_ctx_tokens
            if decode_rows == num_decodes:
                decode_core = self.forward_decode(
                    hidden_states[num_ctx_tokens:num_tokens],
                    conv_pool,
                    ssm_pool,
                    generation_state_indices,
                    mamba_metadata,
                    layer_cache,
                    ssm_state_indices=(
                        generation_state_indices if self._use_indexed_ssm_pool else None
                    ),
                    output=output[num_ctx_tokens:num_tokens] if output is not None else None,
                )
                if output is None:
                    cores.append(decode_core)
            else:
                # Speculative verification: each generation request carries
                # 1 + draft_len tokens (drafts are padded to the static max,
                # so T is uniform). Per-step states go to the manager's
                # SpeculativeState scratch buffers — never the live pools —
                # and kv_cache_manager.update_mamba_states() promotes the
                # accepted step after sampling.
                assert decode_rows % num_decodes == 0, (
                    f"ragged generation batch: {decode_rows} tokens for {num_decodes} requests"
                )
                verify_core = self.forward_verify(
                    hidden_states[num_ctx_tokens:num_tokens],
                    decode_rows // num_decodes,
                    layer_cache,
                    conv_pool,
                    ssm_pool,
                    generation_state_indices,
                    output=(output[num_ctx_tokens:num_tokens] if output is not None else None),
                    # The MXFP8 core cannot be concatenated with a prefill
                    # core, prefill-graph padding rows or stored into the BCG buffer.
                    allow_prequantized_output=(
                        output is None
                        and num_prefills == 0
                        and hidden_states.shape[0] == num_tokens
                    ),
                )
                if output is None:
                    cores.append(verify_core)
        if output is not None:
            return output
        return cores[0] if len(cores) == 1 else torch.cat(cores, dim=0)

    def _o_proj_pushes(self) -> bool:
        """Whether o_proj has the all-reduce push epilogue (``next_ar_push``)."""
        return hasattr(self.o_proj, "next_ar_push")

    def _o_proj_ar_push_target(self, rows: int, generation_only: bool):
        """Pushed all-reduces, generation-only batches: the Lamport push target o_proj stores its
        ``rows`` partials into (where the low-M GEMM serves it), or None. An o_proj without the
        push epilogue gets a deferred target only (the BF16 o_proj's deferred finish: a copy kernel
        pushes its output and A_mid finishes the call)."""
        pushes = self._o_proj_pushes()
        bf16_finish = (
            not pushes
            and self.ar_finish_deferred
            and bf16_oproj_ar_finish_enabled(rows, *self.o_proj.weight.shape)
        )
        if not (generation_only and self._o_allreduce is not None and (pushes or bf16_finish)):
            return None
        target = self._o_allreduce.lamport_push_target(
            rows,
            self.hidden_size,
            in_place=self.ar_result_in_place,
            deferred=self.ar_finish_deferred,
        )
        if target is not None and not pushes and not target.deferred:
            return None
        return target

    def _project_output(
        self,
        core: Union[torch.Tensor, _KdaPrequantizedCore],
        generation_only: bool = False,
        reduce_output: bool = True,
    ) -> torch.Tensor:
        """Project the post-o_norm KDA core and reduce TP partials (``reduce_output=False``:
        return this rank's partial, the caller reduces it)."""
        # Pushed all-reduces, generation-only batches: o_proj stores its partial straight into
        # the all-reduce's Lamport buffers where the low-M GEMM serves it.
        rows = core.activation.shape[0] if isinstance(core, _KdaPrequantizedCore) else core.shape[0]
        pushes = self._o_proj_pushes()
        ar_push = self._o_proj_ar_push_target(rows, generation_only)
        if pushes:
            self.o_proj.next_ar_push = ar_push
        if isinstance(core, _KdaPrequantizedCore):
            out = self.o_proj.forward_prequantized(core.activation, core.scale)
        else:
            core_2d = core.reshape(-1, self.proj_size)
            out = None
            if (
                ar_push is not None
                and not pushes
                and isinstance(self.o_proj, nn.Linear)
                and push_bf16_projection(core_2d, self.o_proj.weight, ar_push)
            ):
                # BF16 o_proj push GEMM: the GEMM stored its rows into the Lamport slots.
                out = ar_push.output
            if (
                out is None
                and ar_push is not None
                and not pushes
                and push_fp8_projection(core_2d, self.o_proj, ar_push)
            ):
                # FP8 o_proj push GEMM: the same for the FP8 block-scale o_proj.
                out = ar_push.output
            if (
                out is None
                and (ar_push is None or not pushes)
                and isinstance(self.o_proj, nn.Linear)
            ):
                out = self._planned_projection(core_2d, self.o_proj.weight)
            if out is None:
                out = self.o_proj(core_2d)
        if ar_push is not None and pushes:
            self.o_proj.next_ar_push = None
        if ar_push is not None and ar_push.pushed:
            # The decoder layer sets ar_result_in_place where A_mid reads the result from the
            # Lamport workspace (A_mid's in-place read): then this returns a LamportResult, or
            # with ar_finish_deferred (A_mid's fused finish) a LamportPending.
            out_shape = out.shape
            out = self._o_allreduce.finish_lamport_push(
                ar_push, in_place=self.ar_result_in_place, deferred=self.ar_finish_deferred
            )
            if not isinstance(out, (LamportResult, LamportPending)):
                out = out.view(out_shape)
        elif ar_push is not None and ar_push.deferred:
            # A_mid's fused finish: o_proj ran without the push epilogue (e.g. the MXFP8 GEMM
            # on the prequantized verify output); a copy kernel pushes it and A_mid finishes.
            self._o_allreduce.lamport_push_tensor(ar_push, out.reshape(ar_push.output.shape))
            out = self._o_allreduce.finish_lamport_push(ar_push, deferred=True)
        elif self._o_allreduce is not None and reduce_output:
            # Head-sharded TP: every rank ran its head shard on the same
            # local batch; sum the row-sharded o_proj partials.
            out = self._o_allreduce(out)
        return out

    def _has_kda_replay_caches(self, layer_cache) -> bool:
        """True when the manager allocated the fused-verify replay caches."""
        return bool(getattr(layer_cache, "has_kda_replay_caches", False))

    def _sync_kda_replay_conv_window(self, layer_cache, slot_indices, conv_pool) -> None:
        """Seed replay conv caches from the live committed conv pool.

        The fused verify kernel keeps its own extended fp32 dim-contiguous
        conv caches; their committed window (columns ``[0, W-1)``) must hold
        the live pool's ``W - 1`` raw inputs whenever prefill or plain decode
        advances it.
        """
        if not self._has_kda_replay_caches(layer_cache):
            return
        layer_cache.commit_conv_window(slot_indices, conv_pool)

    def _project_gate_inputs(
        self, x: torch.Tensor, fused_fab: bool = False, fab_fa: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """``(beta, forget_gate, onorm_g)`` from the fused ``[f_a | (g_a) | b]`` GEMM.

        ``onorm_g`` is the low-rank output gate ``g_b(g_a(x))`` (from the
        batched ``[f_b; g_b]`` GEMM) or ``None`` for the full-rank gate, whose
        output gate rides in the fused qkvg projection instead. Requires
        ``finalize_decode_weights`` to have published ``_bfa_proj_weight``.
        """
        hd, H = self.head_dim, self.num_heads
        if fab_fa:
            # ``trtllm::k3_kda_fab_fa`` (full-rank gate): ``(beta, f_a, None)``; the verify kernel
            # derives the forget gate from f_a. W_fb is warmed in L2 for its per-head load.
            fb_weight = self.f_b_proj.weight
            bfa = torch.ops.trtllm.k3_kda_fab_fa(
                x.reshape(-1, x.shape[-1]), self._bfa_proj_weight, H, fb_weight
            ).view(*x.shape[:-1], self._bfa_proj_weight.shape[0])
            return bfa[..., hd : hd + H], bfa[..., :hd], None
        if fused_fab:
            # ``trtllm::k3_kda_fab_proj``: [f_a | b] projection and f_b in one launch
            # (full-rank gate; see ``_use_fused_fab``).
            fb_weight = self.f_b_proj.weight
            beta, forget_gate = torch.ops.trtllm.k3_kda_fab_proj(
                x.reshape(-1, x.shape[-1]), self._bfa_proj_weight, fb_weight, H
            )
            return (
                beta.view(*x.shape[:-1], H),
                forget_gate.view(*x.shape[:-1], fb_weight.shape[0]),
                None,
            )
        bfa = torch.nn.functional.linear(x, self._bfa_proj_weight)
        if self.use_full_rank_gate:
            return bfa[..., hd : hd + H], self.f_b_proj(bfa[..., :hd]), None
        beta = bfa[..., 2 * hd : 2 * hd + H]
        lead = bfa.shape[:-1]
        # [N, 2, hd] -> [2, N, hd] strided view of the adjacent f_a / g_a
        # columns; cuBLAS takes the strided batch directly (no stack copy).
        pair = bfa[..., : 2 * hd].reshape(-1, 2, hd).transpose(0, 1)
        gates = torch.bmm(pair, self._gate_b_t)  # [2, N, D]
        return beta, gates[0].reshape(*lead, -1), gates[1].reshape(*lead, -1)

    def _project_packed_conv_input(
        self, x: torch.Tensor, x2d: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Project packed inputs for fused or portable convolution.

        Fused convolution consumes token-major ``[T, 3D]`` or ``[T, 4D]``
        projections. The portable path consumes ``[3D, T]``, channel-major
        when the transposed GEMM is aligned and otherwise a transposed view.

        Returns ``(packed_conv, onorm_g)``; ``onorm_g`` is None for
        configurations without a full-rank gate.
        """
        d = self.proj_size
        if self._dispatch.prefill_kernel_path == "optimized" and self._fuse_prefill_conv:
            if self._qkvg_proj_weight is not None:
                qkvg = torch.nn.functional.linear(x, self._qkvg_proj_weight)
            elif self.qkvg_proj is not None:
                qkvg = self.qkvg_proj(x)
            else:
                qkvg = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
            onorm_g = qkvg[..., 3 * d : 4 * d] if qkvg.shape[-1] == 4 * d else None
            return qkvg.squeeze(0), onorm_g
        if self._qkvg_proj_weight is not None:
            weight = self._qkvg_proj_weight
            # The transposed GEMM writes rows of T elements; cuBLAS's fast
            # kernels need each row to start on a 16-byte boundary and fall
            # back to a several-times-slower one otherwise. When aligned, the
            # channel-major result is still preferred: its in-place convolution
            # is faster than the channel-last one for single long sequences.
            if x2d.shape[0] * x2d.element_size() % 16 == 0:
                packed_conv = torch.mm(weight[: 3 * d], x2d.t())
            else:
                packed_conv = torch.nn.functional.linear(x2d, weight[: 3 * d]).t()
            onorm_g = (
                torch.nn.functional.linear(x, weight[3 * d : 4 * d])
                if self.use_full_rank_gate
                else None
            )
            return packed_conv, onorm_g

        onorm_g = None
        fused_qkvg = self.qkvg_proj
        if fused_qkvg is not None:
            qkvg = fused_qkvg(x)
            qkvg_split_sizes = self.qkvg_split_sizes
            if (
                self.use_full_rank_gate
                and qkvg_split_sizes is not None
                and len(qkvg_split_sizes) == 4
            ):
                onorm_g = qkvg[..., 3 * d : 4 * d]
        else:
            qkvg = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)

        # These have no transposed-output form, so they repack -- through the
        # fused kernel GDN and Mamba2 use here, not a strided copy.
        qkvg_2d = qkvg.squeeze(0)
        return (
            extract_transpose_prefill_slice(qkvg_2d, qkvg_2d.shape[0], 0, 3 * d),
            onorm_g,
        )

    def forward_prefill(
        self,
        x2d,
        cu_seqlens,
        mamba_metadata,
        num_prefills,
        conv_pool,
        ssm_pool,
        slot_indices,
        layer_cache=None,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from einops import rearrange

        if x2d.shape[0] == 0:
            reset_recurrent_state_rows(
                ssm_pool, slot_indices, mamba_metadata.has_initial_states[:num_prefills], conv_pool
            )
            self._sync_kda_replay_conv_window(layer_cache, slot_indices, conv_pool)
            return self._store_core(x2d.new_empty((0, self.num_heads, self.head_dim)), output)
        x = x2d.unsqueeze(0)  # [1, T, hidden]
        if self._dispatch.prefill_kernel_path == "optimized":
            # Metadata owns stable int32 indices; never convert per layer.
            slot_indices = mamba_metadata.state_indices[:num_prefills]

        packed_conv, onorm_g = self._project_packed_conv_input(x, x2d)

        # Mid-chunk snapshots: the recurrent state and convolution window of a
        # sequence after its first tokens of this step, stored in a separate
        # pool slot. The window is read before the convolution below, which
        # may overwrite its input in place.
        snapshot = getattr(mamba_metadata, "kda_snapshot", None)
        if snapshot is not None:
            _store_snapshot_conv_windows(
                packed_conv,
                conv_pool,
                snapshot,
                token_major=self._dispatch.prefill_kernel_path == "optimized"
                and self._fuse_prefill_conv,
            )

        # Initial states: present for continuation chunks (chunked prefill)
        # and for prefix-cache hits (block reuse), where the previous
        # conv/recurrent state was onboarded into this request's slot.
        has_init = mamba_metadata.has_initial_states[:num_prefills]
        prepared_state = self._prepare_prefill_state(
            cu_seqlens, mamba_metadata, num_prefills, ssm_pool, slot_indices, x2d.shape[0]
        )
        packed_conv = self._convolve_prefill(
            packed_conv,
            cu_seqlens,
            slot_indices,
            has_init,
            conv_pool,
            mamba_metadata,
            num_prefills,
        )

        if self._bfa_proj_weight is not None:
            beta, g, onorm_lowrank = self._project_gate_inputs(x)
            if onorm_g is None:
                onorm_g = onorm_lowrank
        else:
            g = self.f_b_proj(self.f_a_proj(x))
            beta = self.b_proj(x)
        g = rearrange(g, "... (h d) -> ... h d", d=self.head_dim)

        o = self.forward_prefill_core(
            packed_conv,
            g,
            beta,
            cu_seqlens,
            mamba_metadata,
            num_prefills,
            ssm_pool,
            slot_indices,
            _prepared_state=prepared_state,
        )
        # Fused-verify replay caches: seed the committed conv window so the
        # first verify round convolves the correct history (pending drafts
        # are zero for a fresh request, so the tail columns are unused).
        self._sync_kda_replay_conv_window(layer_cache, slot_indices, conv_pool)

        core = self._output_gate(x, o, onorm_g)
        return self._store_core(core, output)

    def _convolve_prefill(
        self,
        packed_conv: torch.Tensor,
        cu_seqlens: torch.Tensor,
        slot_indices: torch.Tensor,
        has_init: torch.Tensor,
        conv_pool: torch.Tensor,
        mamba_metadata: Mamba2Metadata,
        num_prefills: int,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convolve packed inputs and update the live convolution cache."""
        assert self._packed_conv_weight is not None
        if self._dispatch.prefill_kernel_path == "optimized" and self._fuse_prefill_conv:
            return torch.ops.trtllm.kda_prefill_conv(
                packed_conv,
                self._packed_conv_weight,
                conv_pool,
                mamba_metadata.query_start_loc[: num_prefills + 1],
                slot_indices,
                has_init,
                getattr(mamba_metadata, "kda_max_seqlen", packed_conv.shape[0]),
            )
        return causal_conv1d_fn(
            packed_conv,
            self._packed_conv_weight,
            query_start_loc=mamba_metadata.query_start_loc[: num_prefills + 1],
            cache_indices=mamba_metadata.state_indices[:num_prefills],
            has_initial_state=has_init,
            conv_states=conv_pool,
            activation="silu",
        )

    def _prepare_prefill_state(
        self,
        cu_seqlens: torch.Tensor,
        mamba_metadata,
        num_prefills: int,
        ssm_pool: torch.Tensor,
        slot_indices: torch.Tensor,
        num_tokens: int,
    ) -> _KDAPrefillState:
        """Prepare state at its original position before convolution/gate projection."""
        has_init = mamba_metadata.has_initial_states[:num_prefills]
        staged_state = None
        kernel_pool, kernel_indices = ssm_pool, slot_indices
        use_indexed_state = self._dispatch.can_use_indexed_prefill(
            state_pool=ssm_pool,
            state_indices=slot_indices,
            has_initial_states=has_init,
            cu_seqlens=cu_seqlens,
            num_sequences=num_prefills,
            num_tokens=num_tokens,
        )
        if self._dispatch.prefill_kernel_path == "optimized" and not use_indexed_state:
            raise ValueError("Unsupported FlashInfer KDA state layout or prepared metadata")
        recurrent_in = None
        if use_indexed_state:
            # The packed convolution clears fresh convolution rows itself.
            reset_recurrent_state_rows(kernel_pool, kernel_indices, has_init)
        elif getattr(mamba_metadata, "kda_snapshot", None) is not None:
            raise RuntimeError(
                "Kimi K3 KDA mid-chunk snapshots require the optimized indexed prefill path."
            )
        elif mamba_metadata.use_initial_states:
            # The FLA core carries the state in fp32 (no-op for fp32 pools).
            recurrent_in = (
                staged_state
                if staged_state is not None
                else _stage_state_rows(ssm_pool, slot_indices)
            )
            recurrent_in[~has_init] = 0

        return _KDAPrefillState(
            kernel_pool, kernel_indices, recurrent_in, staged_state, use_indexed_state
        )

    def forward_prefill_core(
        self,
        packed_conv: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        cu_seqlens: torch.Tensor,
        mamba_metadata,
        num_prefills: int,
        ssm_pool: torch.Tensor,
        slot_indices: torch.Tensor,
        *,
        _prepared_state: _KDAPrefillState | None = None,
    ) -> torch.Tensor:
        """Run post-convolution KDA and update the selected recurrent-state rows.

        ``packed_conv`` is BF16 ``[3 * H * D, tokens]``; ``g`` and ``beta``
        are raw logits with shapes ``[1, tokens, H, D]`` and ``[1, tokens, H]``.
        The state pool uses value-first ``[slots, H, D, D]`` storage.
        """
        state = _prepared_state
        if state is None:
            state = self._prepare_prefill_state(
                cu_seqlens,
                mamba_metadata,
                num_prefills,
                ssm_pool,
                slot_indices,
                packed_conv[0].shape[1] if isinstance(packed_conv, tuple) else packed_conv.shape[1],
            )
        kernel_pool, kernel_indices = state.kernel_pool, state.kernel_indices
        recurrent_in, staged_state = state.recurrent_in, state.staged_state
        snapshot = getattr(mamba_metadata, "kda_snapshot", None)
        use_indexed_state = state.use_indexed_state

        if isinstance(packed_conv, tuple):
            q, k, v = packed_conv
        else:
            q, k, v = fused_kda_post_conv(
                packed_conv,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                normalize_qk=False,
            )

        # The optimized kernel reads and writes the V-first pool directly;
        # the FLA core exchanges batch-dense recurrent states.
        lower_bound = self.gate_lower_bound
        o, final_state = self._dispatch.prefill_chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=self._A_log_f32 if self._A_log_f32 is not None else self.A_log,
            dt_bias=self._dt_bias_f32 if self._dt_bias_f32 is not None else self.dt_bias,
            scale=self.head_k_dim**-0.5,
            initial_state=None if use_indexed_state else recurrent_in,
            safe_gate=lower_bound is not None,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            state_pool=kernel_pool if use_indexed_state else None,
            state_indices=kernel_indices if use_indexed_state else None,
            max_seqlen=getattr(mamba_metadata, "kda_max_seqlen", 0),
            seq_order=getattr(mamba_metadata, "kda_seq_order", None),
            cu_chunks=getattr(mamba_metadata, "kda_cu_chunks", None),
            sm_reserve=self._prefill_sm_reserve,
            # The kernel updates the pool in place, so snapshots go to their pool rows.
            snapshot_rows=None if snapshot is None else snapshot.pool_rows,
            snapshot_chunks=None if snapshot is None else snapshot.chunks,
        )

        # The packed convolution persisted the live convolution pool in place.
        if final_state is not None:
            _writeback_state_rows(ssm_pool, slot_indices, final_state)
        else:
            assert use_indexed_state
            if staged_state is not None:
                _writeback_state_rows(ssm_pool, slot_indices, staged_state)
        return o

    def forward_decode(
        self,
        x2d,
        conv_pool,
        ssm_pool,
        slot_indices,
        mamba_metadata=None,
        layer_cache=None,
        ssm_state_indices=None,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Plain T=1 decode, fast path.

        Calls ``trtllm::kda_decode`` directly with kernel-native layouts
        (nsys 07-24: the reference path spent ~70 us/layer on glue around
        the 5 us kernel — 6 separate in-projection GEMV pairs, per-step
        re-transposition of constant weights, conv-window slice/roll
        copies, per-call torch.arange defaults, and redundant dtype
        casts):

        * one wide fused qkvg GEMV on the main stream, overlapped with the
          fused [f_a | b] GEMV and f_b GEMV on the auxiliary stream for
          CUDA-graph batches up to 128 tokens;
        * live packed conv and recurrent pools updated directly by slot;
        * constant tensors (transposed conv weights, fp32 A_log/dt_bias/
          o_norm weight) reused instead of rebuilt per step.

        The direct path requires stable int32 slot indices. Static or
        unsupported layouts route to ``forward_decode_fallback``.
        """
        if self._dispatch.decode_kernel_path != "optimized":
            ssm_state_indices = None
        has_qkvg_projection = self._qkvg_proj_weight is not None or self.qkvg_proj is not None
        if (
            self._dispatch.decode_kernel_path != "optimized"
            or not has_qkvg_projection
            or self._bfa_proj_weight is None
            or mamba_metadata is None
            or ssm_state_indices is None
        ):
            return self.forward_decode_fallback(
                x2d,
                conv_pool,
                ssm_pool,
                slot_indices,
                layer_cache,
                ssm_state_indices,
                output,
            )
        d = self.proj_size
        hd = self.head_dim
        H = self.num_heads
        B = x2d.shape[0]

        # The fused decode kernel updates fp32 state rows in place, addressing the
        # conv and state pools with the same slot indices. A bf16 pool is staged
        # through dense copies of the addressed rows (fp32 state, conv window as
        # is), the kernel runs in its batch-dense form on them and the rows are
        # written back (state rounded), which keeps the fused projections and
        # kernel-native layouts of this path instead of the portable fallback.
        staged_state = staged_conv = None
        slots_long = None
        kernel_state, kernel_state_indices, conv_src = ssm_pool, ssm_state_indices, conv_pool
        if ssm_pool.dtype != torch.float32:
            slots_long = slot_indices.long()
            staged_state = _stage_state_rows(ssm_pool, slots_long)
            staged_conv = conv_pool.index_select(0, slots_long)
            kernel_state, kernel_state_indices, conv_src = staged_state, None, staged_conv

        # kda_decode is inplace-only. BCG supplies its graph-owned core buffer;
        # eager decode uses a persistent buffer whose pointer remains stable
        # across CUDA graph captures.
        if output is not None:
            kda_out = output.view(B, 1, H, hd)
        else:
            if self._o_dense is None:
                if torch.cuda.is_current_stream_capturing():
                    return self.forward_decode_fallback(
                        x2d,
                        conv_pool,
                        ssm_pool,
                        slot_indices,
                        layer_cache,
                        ssm_state_indices,
                    )
                self._o_dense = torch.empty(
                    max(conv_pool.shape[0], B),
                    1,
                    H,
                    hd,
                    dtype=torch.bfloat16,
                    device=x2d.device,
                )
            else:
                assert self._o_dense.shape[0] >= B, (
                    f"KDA decode output buffer holds {self._o_dense.shape[0]} rows "
                    f"but the decode batch is {B}; reallocating would corrupt "
                    f"previously captured CUDA graphs"
                )
            kda_out = self._o_dense[:B]

        def _project_qkvg() -> torch.Tensor:
            if self._qkvg_proj_weight is not None:
                out = self._planned_projection(x2d, self._qkvg_proj_weight)
                if out is not None:
                    return out
                return torch.nn.functional.linear(x2d, self._qkvg_proj_weight)
            return self.qkvg_proj(x2d)

        projection_aux_stream = (
            self._projection_aux_stream if B <= _KDA_BFA_MULTISTREAM_MAX_ROWS else None
        )
        qkvg, (beta, g, onorm_lowrank) = maybe_execute_in_parallel(
            _project_qkvg,
            lambda: self._project_gate_inputs(x2d),
            self._projection_fork_event,
            self._projection_join_event,
            projection_aux_stream,
            disable_on_compile=True,
        )
        x_qkvg = qkvg[:, : 3 * d]
        onorm_g = qkvg[:, 3 * d : 4 * d] if self.use_full_rank_gate else onorm_lowrank

        # Section views retain the live pool's slot stride, including V2
        # manager padding. The kernel uses ssm_state_indices for both pools.
        cs_q = conv_src[:, :d]
        cs_k = conv_src[:, d : 2 * d]
        cs_v = conv_src[:, 2 * d :]

        o = self._dispatch.decode_kda(
            x_q=x_qkvg[:, :d].unflatten(-1, (H, hd)).unsqueeze(0),
            x_k=x_qkvg[:, d : 2 * d].unflatten(-1, (H, hd)).unsqueeze(0),
            x_v=x_qkvg[:, 2 * d : 3 * d].unflatten(-1, (H, hd)).unsqueeze(0),
            w_q_t=self._w_q_t,
            w_k_t=self._w_k_t,
            w_v_t=self._w_v_t,
            bias_q=None,
            bias_k=None,
            bias_v=None,
            cs_q=cs_q,
            cs_k=cs_k,
            cs_v=cs_v,
            A_log=self._A_log_f32,
            g=g.unflatten(-1, (H, hd)).unsqueeze(0),
            dt_bias=self._dt_bias_f32,
            beta=beta.unsqueeze(0),
            state=kernel_state,
            onorm_g=onorm_g.unflatten(-1, (H, hd)).unsqueeze(0),
            onorm_weight=self._onorm_w_f32,
            out=kda_out,
            ssm_state_indices=kernel_state_indices,
            scale=hd**-0.5,
            onorm_eps=self.o_norm.eps,
            lower_bound=self.gate_lower_bound,
            use_beta_sigmoid_in_kernel=True,
            verbose=False,
            update_conv_cache=True,
        )
        if staged_state is not None:
            conv_pool.index_copy_(0, slots_long, staged_conv)
            _writeback_state_rows(ssm_pool, slots_long, staged_state)
        # Fused-verify replay caches (spec decoding only): keep the
        # committed conv window in sync with the plain-decode advance.
        self._sync_kda_replay_conv_window(layer_cache, slot_indices, conv_pool)

        # decode_kda applies output gate/RMSNorm and returns the supplied
        # BCG buffer when out=kda_out, so both modes share the core contract.
        return o.view(B, H, hd)

    def forward_decode_fallback(
        self,
        x2d,
        conv_pool,
        ssm_pool,
        slot_indices,
        layer_cache=None,
        ssm_state_indices=None,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Portable or unfused decode with the production pool contract."""
        if output is not None:
            raise NotImplementedError(
                "Breakable CUDA graph KDA requires the optimized decode kernel"
            )
        from einops import rearrange

        d = self.proj_size
        slot_indices_long = slot_indices.long()
        x = x2d.unsqueeze(1)  # [B, 1, hidden]
        cs = conv_pool.index_select(0, slot_indices_long)
        conv_q, conv_k, conv_v = _kda_split_conv_sections(cs, d)
        if ssm_pool.dtype != torch.float32:
            # The decode kernel and the FLA core carry the state in fp32:
            # gather and widen the rows here, narrow on the write-back below.
            ssm_state_indices = None
        state = (
            ssm_pool
            if ssm_state_indices is not None
            else _stage_state_rows(ssm_pool, slot_indices_long)
        )

        q_proj = self.q_proj(x)
        k_proj = self.k_proj(x)
        v_proj = self.v_proj(x)
        g_hidden = self.f_b_proj(self.f_a_proj(x))
        beta = self.b_proj(x).float()

        if self._dispatch.decode_kernel_path == "optimized":
            onorm_g = self.g_proj(x) if self.use_full_rank_gate else self.g_b_proj(self.g_a_proj(x))

            def _kernel_input(value: torch.Tensor) -> torch.Tensor:
                return (
                    rearrange(value, "b t (h d) -> t b h d", h=self.num_heads, d=self.head_dim)
                    .to(dtype=torch.bfloat16)
                    .contiguous()
                )

            out = self._dispatch.decode_kda(
                x_q=_kernel_input(q_proj),
                x_k=_kernel_input(k_proj),
                x_v=_kernel_input(v_proj),
                w_q_t=self.q_conv1d.weight.detach()
                .squeeze(1)
                .transpose(0, 1)
                .to(torch.bfloat16)
                .contiguous(),
                w_k_t=self.k_conv1d.weight.detach()
                .squeeze(1)
                .transpose(0, 1)
                .to(torch.bfloat16)
                .contiguous(),
                w_v_t=self.v_conv1d.weight.detach()
                .squeeze(1)
                .transpose(0, 1)
                .to(torch.bfloat16)
                .contiguous(),
                bias_q=None,
                bias_k=None,
                bias_v=None,
                cs_q=conv_q,
                cs_k=conv_k,
                cs_v=conv_v,
                A_log=self.A_log.detach().float().contiguous(),
                g=_kernel_input(g_hidden),
                dt_bias=self.dt_bias.detach().float().contiguous(),
                beta=rearrange(beta, "b t h -> t b h").to(torch.bfloat16).contiguous(),
                state=state,
                onorm_g=_kernel_input(onorm_g),
                onorm_weight=self.o_norm.weight.detach().float().contiguous(),
                out=None,
                ssm_state_indices=ssm_state_indices,
                scale=self.head_k_dim**-0.5,
                onorm_eps=self.o_norm.eps,
                lower_bound=self.gate_lower_bound,
                use_beta_sigmoid_in_kernel=True,
                verbose=False,
                update_conv_cache=False,
            )
            new_conv_q = torch.cat([conv_q[:, :, 1:], q_proj.transpose(1, 2)], dim=-1)
            new_conv_k = torch.cat([conv_k[:, :, 1:], k_proj.transpose(1, 2)], dim=-1)
            new_conv_v = torch.cat([conv_v[:, :, 1:], v_proj.transpose(1, 2)], dim=-1)
        else:
            from fla.ops.kda import fused_recurrent_kda

            conv_q = _kda_expand_fla_conv_cache(conv_q)
            conv_k = _kda_expand_fla_conv_cache(conv_k)
            conv_v = _kda_expand_fla_conv_cache(conv_v)
            q, new_conv_q = self.q_conv1d(q_proj, cache=conv_q, output_final_state=True)
            k, new_conv_k = self.k_conv1d(k_proj, cache=conv_k, output_final_state=True)
            v, new_conv_v = self.v_conv1d(v_proj, cache=conv_v, output_final_state=True)
            q = rearrange(q, "... (h d) -> ... h d", d=self.head_k_dim)
            k = rearrange(k, "... (h d) -> ... h d", d=self.head_k_dim)
            v = rearrange(v, "... (h d) -> ... h d", d=self.head_dim)
            g = rearrange(g_hidden, "... (h d) -> ... h d", d=self.head_dim)
            out, state = fused_recurrent_kda(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                lower_bound=self.gate_lower_bound,
                state_v_first=True,
            )
            out = self._output_gate(x, out)
            new_conv_q = new_conv_q[:, :, 1:]
            new_conv_k = new_conv_k[:, :, 1:]
            new_conv_v = new_conv_v[:, :, 1:]

        conv_pool.index_copy_(
            0,
            slot_indices_long,
            torch.cat([new_conv_q, new_conv_k, new_conv_v], dim=1).to(conv_pool.dtype),
        )
        if ssm_state_indices is None:
            _writeback_state_rows(ssm_pool, slot_indices_long, state)
        # Fused-verify replay caches: keep the committed conv window in
        # sync with the plain-decode advance. NOTE: this path is only
        # correct for requests with no pending accepted drafts
        # (prev_num_accepted_tokens == 0); with drafts pending, the live
        # pools lag by the pending prefix and only the fused verify kernel
        # can advance them. The spec workers pad drafts to the static max,
        # so drafted batches always take the verify path.
        self._sync_kda_replay_conv_window(layer_cache, slot_indices, conv_pool)

        # FLA's gated norm is [tokens * heads, head_dim]; the optimized
        # fallback kernel is [B, 1, H, V]. Prefill returns [tokens, H, V],
        # so a mixed batch can cat the two cores only after this reshape.
        return self._store_core(out, output)

    def forward_verify(
        self,
        x2d,
        num_steps,
        layer_cache,
        conv_pool,
        ssm_pool,
        slot_indices,
        output: Optional[torch.Tensor] = None,
        allow_prequantized_output: bool = False,
    ) -> Union[torch.Tensor, _KdaPrequantizedCore]:
        """Speculative verification: advance each request ``num_steps``
        tokens (1 golden + ``num_steps - 1`` padded drafts).

        Two paths:

        * Fused (``trtllm::kda_mtp_decode``, when the manager allocated the
          KDA replay caches): one kernel launch replays the previous
          round's accepted drafts from the per-slot replay caches, then
          processes the new tokens, committing the recurrent state and conv
          windows **in place** after the golden token and caching the new
          drafts. ``update_mamba_states()`` afterwards only records the
          accepted count for the next round's replay.
        * Legacy (sequential per-step FLA): per-step states go to the
          manager's batch-row-indexed intermediate scratch buffers and
          ``update_mamba_states()`` promotes the accepted step's state
          after sampling.
        """
        if self._has_kda_replay_caches(layer_cache):
            assert self._dispatch.verify_kernel_path == "optimized", (
                "KDA replay caches are allocated but the fused verify "
                "kernel is unavailable; the legacy intermediate buffers "
                "were not allocated so there is no fallback"
            )
            return self.forward_verify_fused(
                x2d,
                num_steps,
                layer_cache,
                ssm_pool,
                slot_indices,
                output=output,
                allow_prequantized_output=allow_prequantized_output,
            )
        return self.forward_verify_sequential(
            x2d,
            num_steps,
            layer_cache,
            conv_pool,
            ssm_pool,
            slot_indices,
            output=output,
        )

    def _project_verify_inputs(
        self,
        x: torch.Tensor,
        num_rows: int,
        preserve_section_strides: bool = False,
        gate_from_fa: bool = False,
        rec_verify: bool = False,
    ) -> Optional[tuple]:
        """Project fused QKVG and [f_a | b] inputs for target verification.

        Returns ``(q, k, v, forget_gate, beta, onorm_g)``. With
        ``preserve_section_strides`` the q/k/v/gate sections stay strided
        views of the fused QKVG output (and beta of the fused ``[f_a | b]``
        output); the packed fused verify kernel reads them in place instead of
        paying one copy per section. With ``gate_from_fa`` a seventh element is
        appended: the BF16 ``f_a`` view when the f_a-mode fab kernel served
        these rows (``forget_gate`` is then ``None`` and the verify kernel
        computes it), else ``None``. ``rec_verify``: the verify runs ``kda_verify_rec``; batches of
        up to ``_KDA_VERIFY_REC_FAB_MAX_REQUESTS`` requests then take the fused fab kernel.
        """
        qkvg_weight = self._qkvg_proj_weight
        fused_qkvg = self.qkvg_proj
        if qkvg_weight is None and fused_qkvg is None:
            return None

        def _project_qkvg() -> torch.Tensor:
            if qkvg_weight is not None:
                out = self._planned_projection(x, qkvg_weight)
                if out is not None:
                    return out
                return torch.nn.functional.linear(x, qkvg_weight)
            return fused_qkvg(x)

        onorm_lowrank = None
        fab_fa = False
        if self._bfa_proj_weight is not None:
            fb_weight = self.f_b_proj.weight
            fab_fa = (
                gate_from_fa
                and self.use_full_rank_gate
                and _use_fab_fa(x, self._bfa_proj_weight, fb_weight, self.num_heads)
            )
            # Low-batch recurrent verify: the fused [f_a | b] -> f_b kernel beside the QKVG GEMM.
            rec_fab = rec_verify and x.shape[0] <= _KDA_VERIFY_REC_FAB_MAX_REQUESTS
            fused_fab = (
                not fab_fa
                and self.use_full_rank_gate
                and (
                    _use_fused_fab(x, self._bfa_proj_weight, fb_weight, self.num_heads)
                    or (
                        rec_fab
                        and _fab_accepts(x, self._bfa_proj_weight, fb_weight, self.num_heads)
                    )
                )
            )
            if fab_fa or fused_fab:
                max_rows = _KDA_FAB_FUSED_MAX_ROWS
            elif _KDA_DECODE_FUSED_FAB:
                # Large batches: the unfused chain still overlaps the (all-SM) QKVG GEMM better
                # than it runs after it.
                max_rows = num_rows
            else:
                max_rows = _KDA_BFA_MULTISTREAM_MAX_ROWS
            aux_first = (
                self._is_k31 and not (fab_fa or fused_fab) and num_rows > self._aux_first_min_rows
            )
            if aux_first:
                max_rows = max(max_rows, _KDA_AUX_FIRST_MAX_ROWS)
            projection_aux_stream = (
                self._projection_aux_stream if 0 < num_rows <= max_rows else None
            )
            qkvg, (beta, forget_gate, onorm_lowrank) = maybe_execute_in_parallel(
                _project_qkvg,
                lambda: self._project_gate_inputs(x, fused_fab=fused_fab, fab_fa=fab_fa),
                self._projection_fork_event,
                self._projection_join_event,
                projection_aux_stream,
                disable_on_compile=True,
                aux_first=aux_first,
            )
        else:
            qkvg = _project_qkvg()
            beta = self.b_proj(x)
            forget_gate = self.f_b_proj(self.f_a_proj(x))

        d = self.proj_size
        q_proj, k_proj, v_proj = qkvg[..., : 3 * d].split(d, dim=-1)
        qkvg_split_sizes = self.qkvg_split_sizes
        has_onorm_gate = self.use_full_rank_gate and (
            qkvg_weight is not None or (qkvg_split_sizes is not None and len(qkvg_split_sizes) == 4)
        )
        if has_onorm_gate:
            onorm_g = qkvg[..., 3 * d : 4 * d]
        elif onorm_lowrank is not None:
            onorm_g = onorm_lowrank
        else:
            onorm_g = None
        if not preserve_section_strides:
            q_proj, k_proj, v_proj = q_proj.contiguous(), k_proj.contiguous(), v_proj.contiguous()
            if onorm_g is not None:
                onorm_g = onorm_g.contiguous()
        if gate_from_fa:
            f_a = forget_gate if fab_fa else None
            return q_proj, k_proj, v_proj, None if fab_fa else forget_gate, beta, onorm_g, f_a
        return q_proj, k_proj, v_proj, forget_gate, beta, onorm_g

    def forward_verify_fused(
        self,
        x2d,
        num_steps,
        layer_cache,
        ssm_pool,
        slot_indices,
        output: Optional[torch.Tensor] = None,
        allow_prequantized_output: bool = False,
    ) -> Union[torch.Tensor, _KdaPrequantizedCore]:
        """Fused multi-token verify via ``trtllm::kda_mtp_decode``.

        Fused epilogue path (the output gate is available and the output-norm
        weights are finalized): the runtime packs ``num_steps`` new rows
        contiguously per request, so the kernel derives the row offsets from
        the request index and reads each request's pending accepted count
        from the slot-indexed replay pool (``packed_token_layout``). It also
        applies the gated RMSNorm in its epilogue (``fuse_output_norm``), so
        it returns the post-o_norm core directly. When
        ``allow_prequantized_output`` is set and ``o_proj`` accepts a
        prequantized activation (Rubin CuTe MXFP8 GEMM), the epilogue also
        quantizes the core to MXFP8 and ``_project_output`` hands it to
        ``o_proj.forward_prequantized``.

        Fallback path: the kernel indexes each request's new tokens at
        ``cu_seqlens[n] + num_accepted[n] + i``, so we pass
        ``cu_seqlens[n] = n * num_steps - num_accepted[n]``, which lands the
        kernel's reads and writes on the packed rows; the output gate runs in
        Python. A negative entry for request 0 is fine: ``bos`` is only used
        additively with a token offset ``>= num_accepted``.
        """
        num_generations = x2d.shape[0] // num_steps
        num_spec = num_steps - 1
        H = self.num_heads
        K = self.head_k_dim
        x = x2d.view(num_generations, num_steps, -1)  # [B, T, hidden]
        T_total = num_generations * num_steps

        can_fuse_output_norm = self._onorm_w_f32 is not None
        # The fused epilogue's MXFP8 output (Rubin CuTe scale layout) needs o_proj to take a
        # prequantized activation; the in-kernel forget gate runs on the BF16-output kernel.
        prequantized_output_ok = (
            allow_prequantized_output
            and output is None
            and _o_proj_takes_mxfp8(self.o_proj)
            and callable(getattr(self.o_proj, "forward_prequantized", None))
        )
        rec_verify = (
            can_fuse_output_norm
            and not prequantized_output_ok
            and self._use_verify_rec(ssm_pool, num_spec)
        )
        projections = self._project_verify_inputs(
            x,
            T_total,
            preserve_section_strides=can_fuse_output_norm,
            gate_from_fa=(_KDA_DECODE_FUSED_FAB or rec_verify)
            and can_fuse_output_norm
            and not prequantized_output_ok,
            rec_verify=rec_verify,
        )
        if self.l2pf_attention_hook is not None:
            self.l2pf_attention_hook(T_total)
        f_a = None
        if projections is None:
            q_proj = self.q_proj(x)
            k_proj = self.k_proj(x)
            v_proj = self.v_proj(x)
            forget_gate = self.f_b_proj(self.f_a_proj(x))
            beta_proj = self.b_proj(x)
            onorm_g = None
        else:
            q_proj, k_proj, v_proj, forget_gate, beta_proj, onorm_g = projections[:6]
            if len(projections) > 6:
                f_a = projections[6]
        fuse_output_norm = can_fuse_output_norm and onorm_g is not None
        if f_a is not None and not fuse_output_norm:
            # Only the fused-norm verify computes the forget gate from f_a.
            forget_gate = self.f_b_proj(f_a)
            f_a = None
        if not fuse_output_norm:
            # The legacy layout has only ever seen dense projections.
            q_proj, k_proj, v_proj = q_proj.contiguous(), k_proj.contiguous(), v_proj.contiguous()
            beta_proj = beta_proj.contiguous()
        x_q = q_proj.view(1, T_total, H, K)
        x_k = k_proj.view(1, T_total, H, K)
        x_v = v_proj.view(1, T_total, H, self.head_dim)
        # Raw gate / beta: the kernel applies dt_bias, A_log, the
        # lower-bound sigmoid gate, and the beta sigmoid itself.
        beta = beta_proj.view(1, T_total, H)
        g = None if forget_gate is None else forget_gate.view(1, T_total, H, K)

        w_q, w_k, w_v = self._get_mtp_conv_weights()
        verify_kwargs = dict(
            x_q=x_q,
            x_k=x_k,
            x_v=x_v,
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            cs_q=layer_cache.kda_conv_q,
            cs_k=layer_cache.kda_conv_k,
            cs_v=layer_cache.kda_conv_v,
            g=g,
            beta=beta,
            # .detach(): the CuTe DSL DLPack bridge rejects grad-tracking
            # tensors.
            A_log=self.A_log.detach(),
            dt_bias=self.dt_bias.detach(),
            recurrent_state=ssm_pool,
            k_cache=layer_cache.kda_k_cache,
            g_cache=layer_cache.kda_g_cache,
            v_cache=layer_cache.kda_v_cache,
            beta_cache=layer_cache.kda_beta_cache,
            ssm_state_indices=slot_indices,
            num_spec=num_spec,
            lower_bound=self.gate_lower_bound,
            scale=self.head_k_dim**-0.5,
        )

        if rec_verify and fuse_output_norm and (f_a is not None or g is not None):
            from ...attention.kernels.blackwell.kimi_k3_kda import kda_verify_rec

            rec_kwargs = {}
            if f_a is not None:
                # low-batch path: the forget gate bf16(f_a @ W_fb^T) inside the verify kernel
                verify_kwargs.pop("g")
                rec_kwargs.update(
                    g=None, fa=f_a.view(1, T_total, K), w_fb=self.f_b_proj.weight.detach()
                )
            core_out = None
            if output is not None and output.is_contiguous():
                core_out = output.view(1, T_total, H, self.head_dim)
            out = kda_verify_rec.kda_verify_rec(
                **verify_kwargs,
                **rec_kwargs,
                num_accepted_tokens=layer_cache.prev_num_accepted_tokens,
                onorm_g=onorm_g.view(1, T_total, H, self.head_dim),
                onorm_weight=self._onorm_w_f32,
                onorm_eps=self.o_norm.eps,
                out=core_out,
                use_pdl=True,
                trigger=1,
            )
            if core_out is not None:
                return output
            return self._store_core(out, output)

        if fuse_output_norm and f_a is not None:
            # Forget gate bf16(f_a @ W_fb^T) inside the verify kernel (BF16 output).
            verify_kwargs.pop("g")
            out = self._dispatch.mtp_verify_fused_fb(
                **verify_kwargs,
                fa=f_a.view(1, T_total, K),
                w_fb=self.f_b_proj.weight.detach(),
                num_accepted_tokens=layer_cache.prev_num_accepted_tokens,
                onorm_g=onorm_g.view(1, T_total, H, self.head_dim),
                onorm_weight=self._onorm_w_f32,
                onorm_eps=self.o_norm.eps,
                use_pdl=_KDA_DECODE_PDL,
            )
            return self._store_core(out, output)

        if fuse_output_norm:
            mxfp8_output = prequantized_output_ok
            two_cta = _verify_two_cta(H, num_generations, x2d.device)
            # PDL for this call, unless it would cost a multi-wave grid its two-CTA kernel.
            use_pdl = _KDA_DECODE_PDL and (_KDA_PDL_MULTIWAVE or not two_cta)
            out = self._dispatch.mtp_verify(
                **verify_kwargs,
                cu_seqlens=None,
                num_accepted_tokens=layer_cache.prev_num_accepted_tokens,
                packed_token_layout=True,
                onorm_g=onorm_g.view(1, T_total, H, self.head_dim),
                onorm_weight=self._onorm_w_f32,
                onorm_eps=self.o_norm.eps,
                fuse_output_norm=True,
                mxfp8_output=mxfp8_output,
                use_pdl=use_pdl and not mxfp8_output,
            )
            if mxfp8_output:
                return _KdaPrequantizedCore(*out)
            # Can be removed once the op writes the core in place.
            return self._store_core(out, output)

        pending = layer_cache.prev_num_accepted_tokens[
            slot_indices
        ]  # accepted drafts of the previous round, per req
        cu_seqlens = torch.arange(
            0, (num_generations + 1) * num_steps, num_steps, dtype=torch.int32, device=x2d.device
        )
        cu_seqlens[:num_generations].sub_(pending)

        out = self._dispatch.mtp_verify(
            **verify_kwargs,
            cu_seqlens=cu_seqlens,
            num_accepted_tokens=pending,
        )
        o = out.view(num_generations, num_steps, H, self.head_dim)
        core = self._output_gate(x, o, onorm_g)
        # Can be removed once attention writes the core in place.
        return self._store_core(core, output)

    def _use_verify_rec(self, ssm_pool: torch.Tensor, num_spec: int) -> bool:
        """Whether this verify runs ``kda_verify_rec`` (see ``_verify_rec``; Kimi K3.1 only)."""
        if not (self._verify_rec and self._is_k31) or torch.compiler.is_compiling():
            return False
        from ...attention.kernels.blackwell.kimi_k3_kda import kda_verify_rec

        return kda_verify_rec.supported(
            ssm_pool, num_spec, self.head_k_dim, self.head_dim, self.conv_size
        )

    def _build_mtp_conv_weights(self) -> None:
        """Prebuild packed-prefill and fused-verify convolution weights.

        Building them lazily at first use would allocate at runtime; under
        CUDA graph capture that would bake capture-pool pointers into the
        cached tensors.
        """
        conv_weights = tuple(
            conv.weight.detach().squeeze(1)
            for conv in (self.q_conv1d, self.k_conv1d, self.v_conv1d)
        )
        self._packed_conv_weight = torch.cat(conv_weights, dim=0).to(torch.bfloat16).contiguous()
        self._mtp_conv_weights = tuple(weight.float().contiguous() for weight in conv_weights)

    def _get_mtp_conv_weights(self) -> Tuple[torch.Tensor, ...]:
        """fp32 ``[dim, W]`` conv weights for the fused verify kernel,
        prebuilt by ``_build_mtp_conv_weights()``."""
        cached = self._mtp_conv_weights
        if cached is None:
            raise RuntimeError(
                "Kimi K3 fused-verify conv weights were not prebuilt; call "
                "_build_mtp_conv_weights() (done by load_weights() and by "
                "finalize_decode_weights()) "
                "after weight load and before the first verify step."
            )
        return cached

    def forward_verify_sequential(
        self,
        x2d,
        num_steps,
        layer_cache,
        conv_pool,
        ssm_pool,
        slot_indices,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sequential per-step FLA verification (legacy intermediate-buffer
        path). Live pools are read-only here; ``update_mamba_states()``
        commits the accepted step's state after sampling.
        """
        from einops import rearrange
        from fla.ops.kda import fused_recurrent_kda

        intermediate_conv = layer_cache.intermediate_conv_window
        intermediate_ssm = layer_cache.intermediate_ssm
        assert intermediate_conv is not None and intermediate_ssm is not None, (
            "speculative verification requires the cache manager's "
            "SpeculativeState (legacy intermediate-buffer path)"
        )

        d = self.proj_size
        num_generations = x2d.shape[0] // num_steps
        x = x2d.view(num_generations, num_steps, -1)  # [B, T, hidden]

        projections = self._project_verify_inputs(x, x2d.shape[0])
        if projections is None:
            q_proj_states = self.q_proj(x)
            k_proj_states = self.k_proj(x)
            v_proj_states = self.v_proj(x)
            g = self.f_b_proj(self.f_a_proj(x))
            beta = self.b_proj(x).float()
            onorm_g = None
        else:
            q_proj_states, k_proj_states, v_proj_states, g, beta, onorm_g = projections
            beta = beta.float()
        g = rearrange(g, "... (h d) -> ... h d", d=self.head_dim)

        # Gathered copies — mutated across steps, never written back to the
        # live pools.
        slot_indices_long = slot_indices.long()
        cs = conv_pool.index_select(0, slot_indices_long)
        conv_q, conv_k, conv_v = _kda_split_conv_sections(cs, d)
        conv_q = _kda_expand_fla_conv_cache(conv_q)
        conv_k = _kda_expand_fla_conv_cache(conv_k)
        conv_v = _kda_expand_fla_conv_cache(conv_v)
        state = _stage_state_rows(ssm_pool, slot_indices_long)

        step_outputs: List[torch.Tensor] = []
        for t in range(num_steps):
            # ShortConvolution.step updates the (gathered) caches in place.
            q_t, conv_q = self.q_conv1d(
                q_proj_states[:, t : t + 1], cache=conv_q, output_final_state=True
            )
            k_t, conv_k = self.k_conv1d(
                k_proj_states[:, t : t + 1], cache=conv_k, output_final_state=True
            )
            v_t, conv_v = self.v_conv1d(
                v_proj_states[:, t : t + 1], cache=conv_v, output_final_state=True
            )

            q_t = rearrange(q_t, "... (h d) -> ... h d", d=self.head_k_dim)
            k_t = rearrange(k_t, "... (h d) -> ... h d", d=self.head_k_dim)
            v_t = rearrange(v_t, "... (h d) -> ... h d", d=self.head_dim)

            o_t, state = fused_recurrent_kda(
                q=q_t,
                k=k_t,
                v=v_t,
                g=g[:, t : t + 1],
                beta=beta[:, t : t + 1],
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                lower_bound=self.gate_lower_bound,
                state_v_first=True,
            )
            step_outputs.append(o_t)

            # Batch-row indexed ([:num_generations] prefix), matching
            # update_mamba_states()'s intermediate_state_indices.
            intermediate_conv[:num_generations, t] = torch.cat(
                [conv_q[:, :, 1:], conv_k[:, :, 1:], conv_v[:, :, 1:]], dim=1
            ).to(intermediate_conv.dtype)
            intermediate_ssm[:num_generations, t] = state.to(intermediate_ssm.dtype)

        o = torch.cat(step_outputs, dim=1)  # [B, T, H, V]
        core = self._output_gate(x, o, onorm_g)
        # Can be removed once attention writes the core in place.
        return self._store_core(core, output)

    def _output_gate(
        self, x: torch.Tensor, o: torch.Tensor, onorm_g: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if onorm_g is not None:
            g_out = onorm_g
        elif self.use_full_rank_gate:
            g_out = self.g_proj(x)
        else:
            g_out = self.g_b_proj(self.g_a_proj(x))
        g_out = g_out.reshape(-1, self.num_heads, self.head_dim)
        o = rms_norm_gated_token_major(
            o.reshape(-1, self.head_dim),
            g_out,
            self.o_norm.weight,
            self.o_norm.eps,
            gate_activation="sigmoid",
        )
        return o

    def _store_core(self, core: torch.Tensor, output: Optional[torch.Tensor]) -> torch.Tensor:
        """Store a normalized KDA core for BCG's in-place kernel contract.

        This helper can be removed once the core attention output is produced
        in place.
        """
        core = core.reshape(-1, self.num_heads, self.head_dim)
        if output is None:
            return core
        # FusedRMSNormGated has no out= buffer, so prefill and verification
        # require this copy. Optimized decode writes output directly in-kernel.
        output.copy_(core)
        return output
