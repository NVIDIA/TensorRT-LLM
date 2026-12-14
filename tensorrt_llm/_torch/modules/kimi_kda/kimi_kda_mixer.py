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

import math
import os
import weakref
from typing import List, Optional, Tuple

import torch
from fla.modules import ShortConvolution
from torch import nn

from tensorrt_llm._utils import get_env_flag, get_sm_version
from tensorrt_llm.logger import logger

from ....models.modeling_utils import QuantConfig
from ....quantization import QuantAlgo
from ...attention_backend import AttentionMetadata
from ...distributed import AllReduce, AllReduceStrategy
from ...model_config import ModelConfig
from ...modules.multi_stream_utils import maybe_execute_in_parallel
from ...pyexecutor.breakable_cuda_graph import eager_on_graph, is_in_breakable_cuda_graph
from ...utils import get_model_extra_attrs
from .. import k3_ctx_host_trim as _host_trim
from ..kimi_k3_oproj_lamport import K3LamportDelta
from ..linear import Linear
from ..mamba.causal_conv1d import causal_conv1d_fn
from ..mamba.fuse_elementwise_ops import extract_transpose_prefill_slice
from ..mamba.layernorm_gated import RMSNorm, rms_norm_gated_token_major
from ..mamba.recurrent_state_cache import reset_recurrent_state_rows
from ._kda_flashinfer_prefill import (
    forward_prefill_flashinfer,
    forward_prefill_flashinfer_breakable,
    get_prefill_plan,
    run_prefill_core,
    select_flashinfer_prefill,
)
from ._kda_kernels import KDAKernelDispatch, copy_kda_replay_conv_window, fused_kda_post_conv

_KDA_INDEXED_STATE_POOL_ENABLED = os.environ.get("TLLM_KDA_ENABLE_INDEXED_STATE_POOL", "1") == "1"
# TRTLLM_K3_BCG_KDA_WHOLE=1 (read once at import): under the breakable prefill CUDA graph, run the
# whole KDA mixer (projections, o_proj and the all-reduce included) eagerly between graph segments
# instead of only its batch-dependent core. The break handles every prefill path of the mixer, so
# it is the fallback when the split FlashInfer prefill is not in use, and a switch to separate a
# core split problem from a plain breakable-graph problem. The model still declares its captured
# body context-only, so the engine replays no batch with generation requests in either mode.
_KDA_BCG_WHOLE_MIXER = get_env_flag("TRTLLM_K3_BCG_KDA_WHOLE", False)
# TRTLLM_K3_KDA_OUT_QUANT_DG=1 (read once at import; SM100/103 with DeepGEMM projections): the fused
# verify kernel quantizes its gated-norm output to E4M3 with DeepGEMM-packed UE8M0 scales in its
# epilogue and o_proj consumes the pair, instead of a separate quantize kernel after the verify
# kernel. Same E4M3 codes and scales as the standalone quantizer (the Rubin MXFP8-output epilogue
# computes them the same way; only the scale layout differs).
_KDA_OUT_QUANT_DG = get_env_flag("TRTLLM_K3_KDA_OUT_QUANT_DG", False)
# Heuristic ported from SGLang's Blackwell cutoff:
# https://github.com/sgl-project/sglang/blob/e84bbf68efb683c9e2eef4168c5198042544599d/python/sglang/srt/models/kimi_k3.py#L946-L954
# It has not been tuned for TensorRT-LLM; benchmark and retune it for TRT-LLM's
# projection kernels. Verify intentionally counts B * num_steps because those
# flattened token rows form the projection GEMMs' M dimension.
# TRTLLM_KDA_BFA_MULTISTREAM_MAX_ROWS overrides it (stream placement only: the
# same kernels on the same inputs), e.g. 256 keeps attention-DP decode buckets of
# up to 64 requests x 4 tokens on the side stream.
_KDA_BFA_MULTISTREAM_MAX_ROWS = int(os.environ.get("TRTLLM_KDA_BFA_MULTISTREAM_MAX_ROWS", "128"))
# TRTLLM_K3_KDA_FAB_FUSED=1 (read once at import): the fused verify computes beta and the forget
# gate with one CuTe launch (``cute_dsl_kernels/blackwell/k3_kda_fab.py``: the [f_a | b]
# projection, then f_b on its BF16 f_a) sized to run beside the q|k|v|g GEMM on the aux stream,
# so only where that stream is used (<= TRTLLM_KDA_BFA_MULTISTREAM_MAX_ROWS rows), for up to
# TRTLLM_K3_KDA_FAB_MAX_ROWS rows (default 128) and at most 16 heads (TP8), within the kernel's
# own limit (``can_use_k3_kda_fab``: 224 rows at Kimi K3's 12 heads per TP8 rank). It replaces the
# [f_a | b] GEMM, the split-K reduce and the f_b GEMM. Same BF16 inputs, FP32 accumulation and
# BF16 rounding of f_a, in another K order: beta and the forget gate can move by one BF16
# rounding step against cuBLAS (accuracy-gated).
_KDA_FAB_FUSED = get_env_flag("TRTLLM_K3_KDA_FAB_FUSED", False)
_KDA_FAB_FUSED_MAX_ROWS = int(os.environ.get("TRTLLM_K3_KDA_FAB_MAX_ROWS", "128"))


def _use_fused_fab(
    x: torch.Tensor, bfa_weight: torch.Tensor, fb_weight: torch.Tensor, num_heads: int
) -> bool:
    """Whether ``trtllm::k3_kda_fab_proj`` is enabled and accepts these operands."""
    if not _KDA_FAB_FUSED or torch.compiler.is_compiling() or not x.is_contiguous():
        return False
    x2d = x.reshape(-1, x.shape[-1])
    if x2d.shape[0] > min(_KDA_FAB_FUSED_MAX_ROWS, _KDA_BFA_MULTISTREAM_MAX_ROWS):
        return False
    from ...cute_dsl_kernels.blackwell import k3_kda_fab

    return k3_kda_fab.can_use_k3_kda_fab(x2d, bfa_weight, fb_weight, num_heads)


def _meta_safe_cast_dtype(module: nn.Module, dtype: torch.dtype) -> None:
    """Cast floating parameters while preserving meta-device construction.

    ``Module.to`` dispatches ``aten._to_copy``, which ``MetaInitMode`` rejects
    and would force the full model to fall back to eager CPU construction.
    Meta values are uninitialized, so dtype-only reallocation via
    ``empty_like`` is equivalent there; materialized tensors use ``to``.
    """

    def _cast(tensor: torch.Tensor) -> torch.Tensor:
        if not tensor.is_floating_point():
            return tensor
        # FP8 weights are quantized storage with their own block scale.
        if tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            return tensor
        if tensor.is_meta:
            return torch.empty_like(tensor, dtype=dtype)
        return tensor.to(dtype=dtype)

    for child in module.children():
        if isinstance(child, Linear) and child.has_fp8_block_scales:
            continue
        child._apply(_cast)
    for param in module.parameters(recurse=False):
        # Pass the parameter, not param.data: reading .data detaches, and
        # MetaInitMode rejects aten.detach on a meta tensor, so casting the
        # module's own parameters under meta init raised MetaInitException
        # before _cast ever got to its is_meta branch.
        param.data = _cast(param)


def _stage_state_rows(ssm_pool: torch.Tensor, slot_indices: torch.Tensor) -> torch.Tensor:
    """Dense fp32 copy of the addressed recurrent-state rows.

    The fp32-only consumers (indexed prefill kernel, fused decode kernel, FLA cores) run on
    this copy when the pool is bf16; ``_writeback_state_rows`` rounds it back into the pool.
    """
    return ssm_pool.index_select(0, slot_indices.long()).float()


def _writeback_state_rows(
    ssm_pool: torch.Tensor, slot_indices: torch.Tensor, rows: torch.Tensor
) -> None:
    """Scatter dense state rows back into the pool, rounded to the pool dtype."""
    ssm_pool.index_copy_(0, slot_indices.long(), rows.to(ssm_pool.dtype))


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
    """Resolve the live attention metadata and the KDA module registered as ``layer_idx``."""
    extra_attrs = get_model_extra_attrs()
    assert extra_attrs is not None, "Model extra attrs is not set"

    metadata_ref = extra_attrs.get("attention_metadata")
    assert metadata_ref is not None, "Attention metadata is not set"
    metadata = metadata_ref()
    assert isinstance(metadata, AttentionMetadata), "Metadata must be AttentionMetadata"

    kda_layers = extra_attrs.get("kda_layers")
    assert kda_layers is not None, "KDA layers are not registered"
    kda_layer_ref = kda_layers.get(layer_idx)
    assert kda_layer_ref is not None, f"Cannot find KDA layer for layer {layer_idx}"
    kda_layer = kda_layer_ref()
    assert isinstance(kda_layer, KimiKDALinearAttention), "Layer must be a KimiKDALinearAttention"
    return metadata, kda_layer


def kda_prefill_core_inplace(
    conv_input: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    layer_idx: str,
    output: torch.Tensor,
) -> None:
    """Run the batch-dependent FlashInfer prefill core of one KDA layer into ``output``."""
    metadata, kda_layer = _extract_kda_extra_attrs(layer_idx)
    kda_layer._run_prefill_core_breakable(conv_input, g, beta, metadata, output)


def kda_mixer_inplace(hidden_states: torch.Tensor, layer_idx: str, output: torch.Tensor) -> None:
    """Run one whole KDA mixer eagerly into ``output`` (``[rows, hidden]``)."""
    metadata, kda_layer = _extract_kda_extra_attrs(layer_idx)
    kda_layer._run_mixer_breakable(hidden_states, metadata, output)


maybe_bcg_kda_prefill_core_inplace = eager_on_graph(kda_prefill_core_inplace)
maybe_bcg_kda_mixer_inplace = eager_on_graph(kda_mixer_inplace)


class KimiKDALinearAttention(nn.Module):
    """Production Kimi K3 KDA module with direct cache-pool ownership."""

    def __init__(
        self,
        cfg,
        layer_idx: int,
        mapping=None,
        allreduce_strategy=AllReduceStrategy.AUTO,
        aux_stream: Optional[torch.cuda.Stream] = None,
        model_config: Optional[ModelConfig] = None,
        enable_pdl: Optional[bool] = None,
    ) -> None:
        super().__init__()
        lin = cfg.linear_attn_config
        self.hidden_size = cfg.hidden_size
        self.layer_idx = layer_idx
        # Registered by name so the breakable prefill CUDA graph can find the module again from
        # inside an eager break (see ``kda_prefill_core_inplace``).
        self.layer_idx_str = str(layer_idx)
        self.register_to_config = False
        if model_config is not None:
            kda_layers = model_config.extra_attrs.setdefault("kda_layers", {})
            suffix = 0
            # ``layer_idx`` is local to one attention stack; keep the first registration under
            # "<layer_idx>" and suffix later collisions so no stack overwrites another's entry.
            while self.layer_idx_str in kda_layers:
                self.layer_idx_str = f"{layer_idx}_{suffix}"
                suffix += 1
            kda_layers[self.layer_idx_str] = weakref.ref(self)
            self.register_to_config = True
        self.head_dim = lin["head_dim"]
        self.head_k_dim = self.head_dim
        self.conv_size = lin["short_conv_kernel_size"]
        self.use_full_rank_gate = lin.get("use_full_rank_gate", True)
        self.gate_lower_bound = lin.get("gate_lower_bound", None)
        self.rms_norm_eps = cfg.rms_norm_eps
        self._use_indexed_ssm_pool = _KDA_INDEXED_STATE_POOL_ENABLED

        if mapping is not None and mapping.tp_size > 1 and not mapping.enable_attention_dp:
            self._kda_tp_size = mapping.tp_size
        else:
            self._kda_tp_size = 1
        self._kda_tp_rank = mapping.tp_rank if self._kda_tp_size > 1 else 0
        self._o_allreduce = (
            AllReduce(mapping=mapping, strategy=allreduce_strategy, dtype=torch.bfloat16)
            if self._kda_tp_size > 1
            else None
        )

        num_heads = lin["num_heads"]
        if num_heads % self._kda_tp_size != 0:
            raise ValueError(
                f"KDA num_heads {num_heads} not divisible by tp_size {self._kda_tp_size}"
            )
        self.num_heads = num_heads // self._kda_tp_size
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

        self._fp8_resident_projections = all(
            algo == QuantAlgo.FP8_BLOCK_SCALES for algo in declared
        )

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
        _meta_safe_cast_dtype(self, torch.bfloat16)

        # The optimized decode/verify kernels specialize the Kimi K3
        # K == V == 128 shape. Other shapes must use the portable fallback.
        kernel_shape_ok = self.head_k_dim == 128 and self.head_dim == 128
        self._dispatch = KDAKernelDispatch(
            use_optimized_prefill=os.getenv("TLLM_KDA_ENABLE_OPT_PREFILL", "1") == "1",
            use_optimized_decode=kernel_shape_ok,
            use_optimized_verify=kernel_shape_ok,
            enable_pdl=enable_pdl,
        )
        # Opt-in FlashInfer prefill (TLLM_KDA_FLASHINFER_PREFILL=1). The default (0) keeps
        # the in-tree prefill above; decode and verify are shared. The mode and the fused
        # convolution are switches of the FlashInfer path (tests force them).
        self._kda_flashinfer_prefill = select_flashinfer_prefill(self)
        self._kda_fi_mode = "auto"
        self._kda_fi_fuse_conv = True

        # Fused prefill/decode/verify projection weights, built after checkpoint
        # load. BF16 uses separate fused [q | k | v | g] and [f_a | b]
        # GEMMs; FP8 fuses QKVG from checkpoint codes/scales and keeps BFA BF16.
        self._qkvg_proj_weight: Optional[torch.Tensor] = None
        self._bfa_proj_weight: Optional[torch.Tensor] = None
        self._w_q_t = self._w_k_t = self._w_v_t = None
        self._A_log_f32 = self._dt_bias_f32 = self._onorm_w_f32 = None
        # Fork/join state for overlapping the small [f_a | b] -> f_b chain
        # with the wide QKVG projection during CUDA-graph execution.
        self._projection_aux_stream = aux_stream
        self._projection_fork_event = torch.cuda.Event()
        self._projection_join_event = torch.cuda.Event()
        self._packed_conv_weight: Optional[torch.Tensor] = None
        self._mtp_conv_weights: Optional[Tuple[torch.Tensor, ...]] = None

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
        if self._dispatch.decode_kernel_path != "optimized" or not self.use_full_rank_gate:
            return
        if self.q_proj.weight.device.type != "cuda":
            return
        with torch.no_grad():
            qkvg_modules = (self.q_proj, self.k_proj, self.v_proj, self.g_proj)
            if all(isinstance(module, nn.Linear) for module in qkvg_modules):
                self._qkvg_proj_weight = self._merge_projection_weights(qkvg_modules)
            elif all(
                isinstance(module, Linear) and module.has_fp8_block_scales
                for module in qkvg_modules
            ):
                self.qkvg_proj = self.fuse_checkpoint_projections(qkvg_modules)
                self.qkvg_split_sizes = [module.out_features for module in qkvg_modules]
            self._bfa_proj_weight = self._merge_projection_weights(
                (self.f_a_proj, self.b_proj), pad_rows_to=8
            )
            self._build_decode_kernel_constants()

    @staticmethod
    def fuse_checkpoint_projections(modules: tuple[Linear, ...]) -> Linear:
        """Fuse block-aligned checkpoint pairs before backend scale preparation.

        Stacks the FP8 codes and K128 block-scale rows of ``modules`` (projections of the
        same input) along the output dimension. Also used for the Kimi K3 MLA
        ``[g_proj; kv_a_proj_with_mqa]`` projection.
        """
        if any(module.out_features % 128 for module in modules[:-1]):
            raise ValueError("FP8 projection fusion boundaries must be aligned to 128 rows")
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

    def accepts_prequantized_input(self) -> bool:
        """Whether ``forward(hidden_fp8=...)`` can feed the fused q|k|v|g projection directly.

        True when that projection is the FP8 weight-read GEMM with a prequantized entry point
        (Rubin CuTe DSL MXFP8, R128c4 UE8M0 1x128 activation scales). Only the fused
        verification path consumes the prequantized input; every other path ignores it.
        """
        proj = self.qkvg_proj
        return (
            self._qkvg_proj_weight is None
            and proj is not None
            and bool(getattr(proj, "supports_prequantized_input", False))
            and callable(getattr(proj, "forward_prequantized", None))
        ) or self._prequantized_deepgemm()

    def _prequantized_deepgemm(self) -> bool:
        """SM100/103: the attn_res kernel writes its FP8 output in DeepGEMM's packed scale layout
        (``TRTLLM_K3_ATTN_RES_FP8_DG``) and the fused q|k|v|g projection is the DeepGEMM one, so
        ``forward_prequantized_deepgemm`` consumes it (the input quantize kernel disappears)."""
        if get_sm_version() not in (100, 103):
            return False
        from ...cute_dsl_kernels.blackwell import k3_attn_res

        proj = self.qkvg_proj
        return bool(
            getattr(k3_attn_res, "SF_DEEPGEMM", False)
            and self._qkvg_proj_weight is None
            and proj is not None
            and getattr(proj, "supports_deepgemm_prequantized_gate", False)
            and callable(getattr(proj, "forward_prequantized_deepgemm", None))
        )

    def consumes_prequantized_input(self, attn_metadata, num_rows: int) -> bool:
        """Whether ``forward(hidden_fp8=...)`` feeds the prequantized operand on this batch.

        Only the fused speculative verification (``forward_verify_fused``: a pure-generation batch
        with more than one token per request, on layers with KDA replay caches) uses it; plain
        decode and the sequential verification quantize on their own, so an upstream epilogue that
        wrote the operand would be wasted.
        """
        if not self.accepts_prequantized_input():
            return False
        if getattr(attn_metadata, "num_contexts", 1) != 0:
            return False
        seq_lens = getattr(attn_metadata, "seq_lens", None)
        if seq_lens is None or num_rows == seq_lens.shape[0]:
            return False  # one token per request: forward_decode
        manager = getattr(attn_metadata, "kv_cache_manager", None)
        if manager is None:
            return False
        return self._has_kda_replay_caches(manager.mamba_layer_cache(self.layer_idx))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        hidden_fp8=None,
    ) -> torch.Tensor:
        """Select the eager path or the breakable-CUDA-graph path.

        Inside a breakable prefill CUDA graph (capture or replay) ``hidden_states`` has one row
        per padded token; the rows past ``attn_metadata.num_tokens`` are padding. The graph
        zero-fills what the eager break leaves untouched, so the padding rows come back as zeros
        and stay finite through the rest of the model.
        """
        if self.register_to_config and is_in_breakable_cuda_graph():
            return self._forward_breakable(hidden_states)
        return self._forward_eager(hidden_states, attn_metadata, hidden_fp8)

    def _forward_breakable(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Context rows only; the row-wise stages are captured and the batch-dependent core is not.

        With the FlashInfer prefill and its fused convolution (the padded batch needs the token-major
        layout) the input projections and the gated output projection (with its all-reduce) are
        graph-capturable; the state reset, convolution and chunk recurrence read the batch metadata
        and run eagerly between graph segments. Otherwise, or with ``TRTLLM_K3_BCG_KDA_WHOLE=1``,
        the whole mixer runs eagerly.
        """
        if self._kda_flashinfer_prefill and self._kda_fi_fuse_conv and not _KDA_BCG_WHOLE_MIXER:
            out = forward_prefill_flashinfer_breakable(
                self,
                hidden_states,
                lambda conv_input, g, beta, o: maybe_bcg_kda_prefill_core_inplace(
                    conv_input, g, beta, self.layer_idx_str, o
                ),
            )
            if self._o_allreduce is not None:
                # Head-sharded TP: sum the row-sharded o_proj partials (see ``_forward_eager``).
                out = self._o_allreduce(out)
            return out
        out = hidden_states.new_zeros((hidden_states.shape[0], self.hidden_size))
        maybe_bcg_kda_mixer_inplace(hidden_states, self.layer_idx_str, out)
        return out

    def _run_prefill_core_breakable(
        self,
        conv_input: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: torch.Tensor,
    ) -> None:
        """Eager break of the split FlashInfer prefill: fill ``output[:, :num_tokens]``.

        ``output`` is the graph-owned ``[1, rows, H, D]`` recurrence output, zero-filled by the
        graph; the padding rows are left untouched.
        """
        num_prefills = attn_metadata.num_contexts
        if attn_metadata.seq_lens.shape[0] != num_prefills:
            raise RuntimeError(
                "The split KDA prefill of the breakable CUDA graph serves context-only batches; "
                "the engine must not replay it for a batch with generation requests"
            )
        mamba_metadata = attn_metadata.mamba_metadata
        layer_cache = attn_metadata.kv_cache_manager.mamba_layer_cache(self.layer_idx)
        num_tokens = attn_metadata.num_tokens
        plan = get_prefill_plan(mamba_metadata, num_prefills) if _host_trim.KDA_VALIDATE else None
        o = run_prefill_core(
            self,
            conv_input,
            g,
            beta,
            (
                mamba_metadata.query_start_loc_long[: num_prefills + 1]
                if plan is None
                else plan.cu_seqlens
            ),
            mamba_metadata,
            num_prefills,
            layer_cache.conv,
            layer_cache.temporal,
            layer_cache,
            num_tokens=num_tokens,
            plan=plan,
        )
        output[:, :num_tokens].copy_(o)

    def _run_mixer_breakable(
        self, hidden_states: torch.Tensor, attn_metadata: AttentionMetadata, output: torch.Tensor
    ) -> None:
        """Eager break: the whole mixer into ``output[:num_tokens]`` (the graph zeroed the rest)."""
        num_tokens = attn_metadata.num_tokens
        out = self._forward_eager(hidden_states[:num_tokens], attn_metadata)
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"The breakable CUDA graph needs a tensor output, got {type(out)}")
        output[:num_tokens].copy_(out)

    def _forward_eager(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        hidden_fp8=None,
    ) -> torch.Tensor:
        """``hidden_states``: flattened ``[num_tokens, hidden]`` (ctx tokens
        first, then one token per generation request).

        ``hidden_fp8``: optional ``(act, scale)`` pair (``.act`` / ``.scale``) holding
        ``hidden_states`` already quantized for the fused q|k|v|g projection
        (``accepts_prequantized_input``); used by pure-generation verification batches.
        """
        # A prefill CUDA graph batch can carry padding rows after the tokens (eager forwards of
        # such a batch happen while the graphs are still being set up); they leave as zeros.
        # Metadata without a token count (module tests) describes an unpadded batch.
        num_rows = hidden_states.shape[0]
        num_tokens = getattr(attn_metadata, "num_tokens", num_rows)
        if num_rows != num_tokens:
            hidden_states = hidden_states[:num_tokens]
        mamba_metadata = attn_metadata.mamba_metadata
        num_prefills = attn_metadata.num_contexts
        num_ctx_tokens = attn_metadata.num_ctx_tokens
        batch_size = attn_metadata.seq_lens.shape[0]
        state_indices = mamba_metadata.state_indices[:batch_size]
        cu_seqlens = mamba_metadata.query_start_loc_long[: num_prefills + 1]
        num_decodes = batch_size - num_prefills

        layer_cache = attn_metadata.kv_cache_manager.mamba_layer_cache(self.layer_idx)
        conv_pool = layer_cache.conv  # [slots, 3D, W - 1] bf16
        ssm_pool = layer_cache.temporal  # [slots, H, V, K] fp32 (default) or bf16

        outputs: List[torch.Tensor] = []
        if num_prefills > 0:
            outputs.append(
                self.forward_prefill(
                    hidden_states[:num_ctx_tokens],
                    cu_seqlens,
                    mamba_metadata,
                    num_prefills,
                    conv_pool,
                    ssm_pool,
                    state_indices[:num_prefills],
                    layer_cache,
                )
            )
        if num_decodes > 0:
            decode_rows = hidden_states.shape[0] - num_ctx_tokens
            if decode_rows == num_decodes:
                outputs.append(
                    self.forward_decode(
                        hidden_states[num_ctx_tokens:],
                        conv_pool,
                        ssm_pool,
                        state_indices[num_prefills:],
                        mamba_metadata,
                        layer_cache,
                        ssm_state_indices=(
                            mamba_metadata.state_indices[num_prefills:batch_size]
                            if self._use_indexed_ssm_pool
                            else None
                        ),
                    )
                )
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
                outputs.append(
                    self.forward_verify(
                        hidden_states[num_ctx_tokens:],
                        decode_rows // num_decodes,
                        layer_cache,
                        conv_pool,
                        ssm_pool,
                        state_indices[num_prefills:],
                        # The prequantized rows cover the whole batch: only without context rows.
                        x2d_fp8=hidden_fp8 if num_prefills == 0 else None,
                    )
                )
        out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        if self._o_allreduce is not None and not isinstance(out, K3LamportDelta):
            # Head-sharded TP: every rank ran its head shard on the same
            # local batch; sum the row-sharded o_proj partials (an o_proj that
            # published into a Lamport mailbox leaves the sum to the attention
            # residual, TRTLLM_K3_OPROJ_LAMPORT).
            out = self._o_allreduce(out)
        if hidden_states.shape[0] != num_rows:
            out = torch.nn.functional.pad(out, (0, 0, 0, num_rows - hidden_states.shape[0]))
        return out

    def _has_kda_replay_caches(self, layer_cache) -> bool:
        """True when the manager allocated the fused-verify replay caches."""
        return getattr(layer_cache, "kda_k_cache", None) is not None

    def _sync_kda_replay_conv_window(self, layer_cache, slot_indices, conv_pool) -> None:
        """Seed replay conv caches from the live committed conv pool.

        The fused verify kernel keeps its own extended fp32 dim-contiguous
        conv caches; their committed window (columns ``[0, W-1)``) must hold
        the live pool's ``W - 1`` raw inputs whenever prefill or plain decode
        advances it.
        """
        if not self._has_kda_replay_caches(layer_cache):
            return
        copy_kda_replay_conv_window(
            conv_pool,
            layer_cache.kda_conv_q,
            layer_cache.kda_conv_k,
            layer_cache.kda_conv_v,
            slot_indices,
        )

    def _project_packed_conv_input(
        self, x: torch.Tensor, x2d: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Project the block input into the ``[3D, T]`` the convolution needs.

        Returns ``(packed_conv, onorm_g)``; ``onorm_g`` is None for
        configurations without a full-rank gate.
        """
        d = self.proj_size
        if self._qkvg_proj_weight is not None:
            # Transposing the GEMM skips the repack the paths below still need.
            weight = self._qkvg_proj_weight
            packed_conv = torch.mm(weight[: 3 * d], x2d.t())
            onorm_g = torch.nn.functional.linear(x, weight[3 * d : 4 * d])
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
    ) -> torch.Tensor:
        if self._kda_flashinfer_prefill:
            return forward_prefill_flashinfer(
                self,
                x2d,
                cu_seqlens,
                mamba_metadata,
                num_prefills,
                conv_pool,
                ssm_pool,
                slot_indices,
                layer_cache,
            )
        chunk_indices = getattr(mamba_metadata, "kda_chunk_indices", None)
        varlen_is_aligned = getattr(mamba_metadata, "kda_varlen_is_aligned", None)
        single_sequence_length = getattr(mamba_metadata, "kda_single_sequence_length", None)
        from einops import rearrange

        x = x2d.unsqueeze(0)  # [1, T, hidden]

        packed_conv, onorm_g = self._project_packed_conv_input(x, x2d)

        # Initial states: present for continuation chunks (chunked prefill)
        # and for prefix-cache hits (block reuse), where the previous
        # conv/recurrent state was onboarded into this request's slot.
        has_init = mamba_metadata.has_initial_states[:num_prefills]
        # The optimized prefill op updates fp32 V-first pool rows in place. A
        # bf16 pool is staged through a dense fp32 copy of the addressed rows
        # so prefill stays on that fixed-configuration kernel (the FLA
        # fallback autotunes its Triton kernels, so its results vary from run
        # to run); the copy is rounded back into the pool afterwards.
        staged_state = None
        kernel_pool, kernel_indices = ssm_pool, slot_indices
        if ssm_pool.dtype != torch.float32:
            staged_state = _stage_state_rows(ssm_pool, slot_indices)
            kernel_pool = staged_state
            kernel_indices = mamba_metadata._arange_buffer[:num_prefills]
        use_indexed_state = self._dispatch.can_use_indexed_prefill(
            state_pool=kernel_pool,
            state_indices=kernel_indices,
            has_initial_states=has_init,
            cu_seqlens=cu_seqlens,
            num_sequences=num_prefills,
            num_tokens=x2d.shape[0],
        )
        recurrent_in = None
        if use_indexed_state:
            reset_recurrent_state_rows(
                kernel_pool,
                kernel_indices,
                has_init,
            )
        else:
            # FLA chunk_kda autotunes its Triton kernels per process, so this path is not
            # bit-reproducible from run to run (the optimized indexed path is).
            logger.warning_once(
                "Kimi K3 KDA prefill is running the FLA chunk_kda fallback; its Triton kernels "
                "are autotuned per process, so results can differ slightly between runs.",
                key="kimi_k3_kda_prefill_fla_fallback",
            )
            if mamba_metadata.use_initial_states:
                # The FLA core carries the state in fp32 (no-op for fp32 pools).
                recurrent_in = (
                    staged_state
                    if staged_state is not None
                    else _stage_state_rows(ssm_pool, slot_indices)
                )
                recurrent_in[~has_init] = 0

        # Reuse GDN's packed variable-length causal convolution. It reads
        # and writes the live [slots, 3D, W - 1] pool directly and honors
        # has_initial_state for fresh versus continuation requests.
        assert self._packed_conv_weight is not None
        causal_conv1d_fn(
            packed_conv,
            self._packed_conv_weight,
            query_start_loc=mamba_metadata.query_start_loc[: num_prefills + 1],
            cache_indices=mamba_metadata.state_indices[:num_prefills],
            has_initial_state=has_init,
            conv_states=conv_pool,
            activation="silu",
        )

        # A single unaligned sequence on the optimized path needs its inputs
        # zero-padded to a chunk multiple. Produce Q/K/V/beta at that length
        # directly instead of padding copies; g needs no pad because the op
        # rebuilds g's sentinel tail from the real prefix.
        num_tokens = x2d.shape[0]
        chunk = 64
        padded_tokens = None
        if (
            use_indexed_state
            and num_prefills == 1
            and single_sequence_length is not None
            and single_sequence_length == num_tokens
            and num_tokens % chunk != 0
        ):
            padded_tokens = num_tokens + chunk - num_tokens % chunk

        if self._bfa_proj_weight is not None:
            bfa = torch.nn.functional.linear(x, self._bfa_proj_weight)
            f_a = bfa[..., : self.head_dim]
            beta = bfa[..., self.head_dim : self.head_dim + self.num_heads]
            g = self.f_b_proj(f_a)
        else:
            g = self.f_b_proj(self.f_a_proj(x))
            beta = self.b_proj(x)
        g = rearrange(g, "... (h d) -> ... h d", d=self.head_dim)

        if padded_tokens is not None:
            q, k, v, beta = fused_kda_post_conv(
                packed_conv,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                padded_tokens=padded_tokens,
                beta=beta,
            )
        else:
            beta = beta.float()
            q, k, v = fused_kda_post_conv(
                packed_conv,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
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
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            scale=self.head_k_dim**-0.5,
            initial_state=None if use_indexed_state else recurrent_in,
            safe_gate=lower_bound is not None,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            state_pool=kernel_pool if use_indexed_state else None,
            state_indices=kernel_indices if use_indexed_state else None,
            varlen_is_aligned=varlen_is_aligned,
            single_sequence_length=single_sequence_length,
        )

        # The packed convolution persisted the live convolution pool in place.
        if final_state is not None:
            _writeback_state_rows(ssm_pool, slot_indices, final_state)
        else:
            assert use_indexed_state
            if staged_state is not None:
                _writeback_state_rows(ssm_pool, slot_indices, staged_state)
        # Fused-verify replay caches: seed the committed conv window so the
        # first verify round convolves the correct history (pending drafts
        # are zero for a fresh request, so the tail columns are unused).
        self._sync_kda_replay_conv_window(layer_cache, slot_indices, conv_pool)

        return self._output_gate_and_proj(x, o, onorm_g)

    def forward_decode(
        self,
        x2d,
        conv_pool,
        ssm_pool,
        slot_indices,
        mamba_metadata=None,
        layer_cache=None,
        ssm_state_indices=None,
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
        if ssm_state_indices is not None:
            logger.info_once(
                "Kimi K3 KDA indexed recurrent-state pool path is active",
                key="kimi_k3_kda_indexed_state_pool",
            )
        else:
            logger.info_once(
                "Kimi K3 KDA static recurrent-state path is active", key="kimi_k3_kda_static_state"
            )
        has_qkvg_projection = (
            self._qkvg_proj_weight is not None or getattr(self, "qkvg_proj", None) is not None
        )
        if (
            not has_qkvg_projection
            or self._bfa_proj_weight is None
            or mamba_metadata is None
            or ssm_state_indices is None
        ):
            return self.forward_decode_fallback(
                x2d, conv_pool, ssm_pool, slot_indices, layer_cache, ssm_state_indices
            )

        d = self.proj_size
        hd = self.head_dim
        H = self.num_heads
        B = x2d.shape[0]

        # The fused decode kernel updates fp32 state rows in place, addressing the conv and
        # state pools with the same slot indices. A bf16 pool is staged through dense copies
        # of the addressed rows (fp32 state, conv window as is), the kernel runs in its
        # batch-dense form on them and the rows are written back (state rounded), which keeps
        # the fused projections and kernel-native layouts of this path instead of the
        # portable fallback.
        staged_state = staged_conv = None
        kernel_state, kernel_state_indices, conv_src = ssm_pool, ssm_state_indices, conv_pool
        if ssm_pool.dtype != torch.float32:
            slots_long = slot_indices.long()
            staged_state = _stage_state_rows(ssm_pool, slots_long)
            staged_conv = conv_pool.index_select(0, slots_long)
            kernel_state, kernel_state_indices, conv_src = staged_state, None, staged_conv

        def _project_qkvg() -> torch.Tensor:
            if self._qkvg_proj_weight is not None:
                return torch.nn.functional.linear(x2d, self._qkvg_proj_weight)
            # FP8-resident attention uses the loader's fused FP8
            # [q | k | v | g] GEMM instead of a BF16 fused weight.
            return self.qkvg_proj(x2d)

        def _project_bfa_and_fb() -> tuple[torch.Tensor, torch.Tensor]:
            bfa = torch.nn.functional.linear(x2d, self._bfa_proj_weight)
            f_a = bfa[:, :hd]
            beta = bfa[:, hd : hd + H]
            return beta, self.f_b_proj(f_a)

        projection_aux_stream = (
            self._projection_aux_stream if B <= _KDA_BFA_MULTISTREAM_MAX_ROWS else None
        )
        qkvg, (beta, g) = maybe_execute_in_parallel(
            _project_qkvg,
            _project_bfa_and_fb,
            self._projection_fork_event,
            self._projection_join_event,
            projection_aux_stream,
            disable_on_compile=True,
        )
        x_qkvg = qkvg[:, : 4 * d]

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
            onorm_g=x_qkvg[:, 3 * d :].unflatten(-1, (H, hd)).unsqueeze(0),
            onorm_weight=self._onorm_w_f32,
            out=None,
            ssm_state_indices=kernel_state_indices,
            cu_seqlens=mamba_metadata._arange_buffer[: B + 1],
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

        return self.o_proj(o.view(B, d))

    def forward_decode_fallback(
        self, x2d, conv_pool, ssm_pool, slot_indices, layer_cache=None, ssm_state_indices=None
    ) -> torch.Tensor:
        """Portable or unfused decode with the production pool contract."""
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
                cu_seqlens=None,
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
            out = self.o_proj(out.flatten(2))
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
            out = self._output_gate_and_proj(x, out).unsqueeze(1)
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

        return out.squeeze(1)

    def forward_verify(
        self, x2d, num_steps, layer_cache, conv_pool, ssm_pool, slot_indices, x2d_fp8=None
    ) -> torch.Tensor:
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
                x2d, num_steps, layer_cache, ssm_pool, slot_indices, x2d_fp8=x2d_fp8
            )
        return self.forward_verify_sequential(
            x2d, num_steps, layer_cache, conv_pool, ssm_pool, slot_indices
        )

    def _project_verify_inputs(
        self,
        x: torch.Tensor,
        num_rows: int,
        preserve_section_strides: bool = False,
        x_fp8=None,
    ) -> Optional[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            Optional[torch.Tensor],
        ]
    ]:
        """Project fused QKVG and [f_a | b] inputs for target verification.

        ``x_fp8``: ``x``'s rows already quantized for the fused FP8 q|k|v|g projection
        (``accepts_prequantized_input``); that projection then skips its quantize kernel and
        returns ``[num_rows, out]`` (the views below are taken per section either way).
        """
        qkvg_weight = self._qkvg_proj_weight
        fused_qkvg = self.qkvg_proj
        if qkvg_weight is None and fused_qkvg is None:
            return None
        if x_fp8 is not None and not self.accepts_prequantized_input():
            x_fp8 = None

        def _project_qkvg() -> torch.Tensor:
            if qkvg_weight is not None:
                return torch.nn.functional.linear(x, qkvg_weight)
            if x_fp8 is not None:
                if self._prequantized_deepgemm():
                    rows = x_fp8.act.shape[0]
                    padded = (rows + 3) // 4 * 4
                    words = x_fp8.scale.view(torch.int32)
                    scale = words.as_strided((rows, words.numel() // padded), (1, padded))
                    return fused_qkvg.forward_prequantized_deepgemm(x_fp8.act, scale)
                return fused_qkvg.forward_prequantized(x_fp8.act, x_fp8.scale)
            return fused_qkvg(x)

        bfa_weight = self._bfa_proj_weight
        if bfa_weight is not None:
            fb_weight = self.f_b_proj.weight
            fused_fab = _use_fused_fab(x, bfa_weight, fb_weight, self.num_heads)

            def _project_bfa_and_fb() -> tuple[torch.Tensor, torch.Tensor]:
                if fused_fab:
                    beta, forget_gate = torch.ops.trtllm.k3_kda_fab_proj(
                        x.reshape(-1, x.shape[-1]), bfa_weight, fb_weight, self.num_heads
                    )
                    return (
                        beta.view(*x.shape[:-1], self.num_heads),
                        forget_gate.view(*x.shape[:-1], fb_weight.shape[0]),
                    )
                bfa = torch.nn.functional.linear(x, bfa_weight)
                f_a = bfa[..., : self.head_dim]
                beta = bfa[..., self.head_dim : self.head_dim + self.num_heads]
                return beta, self.f_b_proj(f_a)

            # The fused kernel only runs where the aux stream is used (see _use_fused_fab).
            projection_aux_stream = (
                self._projection_aux_stream
                if 0 < num_rows <= _KDA_BFA_MULTISTREAM_MAX_ROWS
                else None
            )
            qkvg, (beta, forget_gate) = maybe_execute_in_parallel(
                _project_qkvg,
                _project_bfa_and_fb,
                self._projection_fork_event,
                self._projection_join_event,
                projection_aux_stream,
                disable_on_compile=True,
            )
        else:
            qkvg = _project_qkvg()
            beta = self.b_proj(x)
            forget_gate = self.f_b_proj(self.f_a_proj(x))

        d = self.proj_size
        q_proj, k_proj, v_proj = qkvg[..., : 3 * d].split(d, dim=-1)
        qkvg_split_sizes = self.qkvg_split_sizes
        has_onorm_gate = qkvg_weight is not None or (
            self.use_full_rank_gate and qkvg_split_sizes is not None and len(qkvg_split_sizes) == 4
        )
        onorm_g = qkvg[..., 3 * d : 4 * d] if has_onorm_gate else None
        if not preserve_section_strides:
            q_proj, k_proj, v_proj = (
                q_proj.contiguous(),
                k_proj.contiguous(),
                v_proj.contiguous(),
            )
            if onorm_g is not None:
                onorm_g = onorm_g.contiguous()
        return q_proj, k_proj, v_proj, forget_gate, beta, onorm_g

    def forward_verify_fused(
        self, x2d, num_steps, layer_cache, ssm_pool, slot_indices, x2d_fp8=None
    ) -> torch.Tensor:
        """Fused multi-token verify via ``trtllm::kda_mtp_decode``.

        The runtime packs ``num_steps`` new rows contiguously per request.
        The kernel derives those row offsets from the request index and
        reads each request's pending accepted count directly from the
        slot-indexed replay pool; no gathered pending vector or shifted
        ``cu_seqlens`` tensor is materialized.
        """
        num_decodes = x2d.shape[0] // num_steps
        num_spec = num_steps - 1
        H = self.num_heads
        K = self.head_k_dim
        x = x2d.view(num_decodes, num_steps, -1)  # [B, T, hidden]
        T_total = num_decodes * num_steps

        projections = self._project_verify_inputs(
            x, T_total, preserve_section_strides=True, x_fp8=x2d_fp8
        )
        if projections is None:
            q_proj = self.q_proj(x)
            k_proj = self.k_proj(x)
            v_proj = self.v_proj(x)
            forget_gate = self.f_b_proj(self.f_a_proj(x))
            beta_proj = self.b_proj(x)
            onorm_g = None
        else:
            q_proj, k_proj, v_proj, forget_gate, beta_proj, onorm_g = projections
        x_q = q_proj.view(1, T_total, H, K)
        x_k = k_proj.view(1, T_total, H, K)
        x_v = v_proj.view(1, T_total, H, self.head_dim)
        # Raw gate / beta: the kernel applies dt_bias, A_log, the
        # lower-bound sigmoid gate, and the beta sigmoid itself.
        g = forget_gate.view(1, T_total, H, K)
        beta = beta_proj.view(1, T_total, H)
        if onorm_g is None:
            raise RuntimeError(
                "optimized KDA MTP verify requires the fused QKVG output-gate section"
            )
        if self._onorm_w_f32 is None:
            raise RuntimeError("optimized KDA MTP verify requires finalized output-norm weights")
        # The fused epilogue emits the Rubin CuTe scale layout. SM100/103
        # keep the output BF16 and let the resident-weight DeepGEMM projection
        # quantize it, while SM107 can pass the prequantized pair through.
        mxfp8_output = self._fp8_resident_projections and bool(
            getattr(self.o_proj, "supports_prequantized_input", False)
        )
        # SM100/103: the DeepGEMM o_proj takes the E4M3 output with packed scales (opt-in).
        dg_output = (
            _KDA_OUT_QUANT_DG
            and get_sm_version() in (100, 103)
            and not mxfp8_output
            and self._fp8_resident_projections
            and H % 4 == 0
            and bool(getattr(self.o_proj, "supports_deepgemm_prequantized_input", False))
        )
        forward_prequantized = None
        if mxfp8_output:
            forward_prequantized = getattr(self.o_proj, "forward_prequantized", None)
            if not callable(forward_prequantized):
                raise RuntimeError(
                    "FP8-resident KDA MTP verify requires o_proj.forward_prequantized"
                )
        onorm_g_view = onorm_g.view(1, T_total, H, self.head_dim)

        w_q, w_k, w_v = self._get_mtp_conv_weights()
        lower_bound = self.gate_lower_bound

        out = self._dispatch.mtp_verify(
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
            # FP32 copies of A_log / dt_bias for the generated verify kernel
            # (TRTLLM_K3_KDA_VERIFY_KF), which reads them as float32: __init__
            # casts this module's parameters to BF16 (_meta_safe_cast_dtype).
            # Built once with the decode constants; the CuTe DSL kernels keep
            # reading the parameters above.
            A_log_f32=self._A_log_f32,
            dt_bias_f32=self._dt_bias_f32,
            recurrent_state=ssm_pool,
            k_cache=layer_cache.kda_k_cache,
            g_cache=layer_cache.kda_g_cache,
            v_cache=layer_cache.kda_v_cache,
            beta_cache=layer_cache.kda_beta_cache,
            ssm_state_indices=slot_indices,
            cu_seqlens=None,
            num_spec=num_spec,
            num_accepted_tokens=layer_cache.prev_num_accepted_tokens,
            packed_token_layout=True,
            lower_bound=lower_bound,
            scale=self.head_k_dim**-0.5,
            onorm_g=onorm_g_view,
            onorm_weight=self._onorm_w_f32,
            onorm_eps=self.o_norm.eps,
            fuse_output_norm=True,
            mxfp8_output=mxfp8_output or dg_output,
            sf_deepgemm=dg_output,
        )
        if dg_output:
            from ...custom_ops.cute_dsl_kimi_k3_kda_mtp_ops import deepgemm_scale_view

            act, scale_words = out
            return self.o_proj.forward_prequantized_deepgemm(
                act, deepgemm_scale_view(scale_words, T_total, H)
            )
        if mxfp8_output:
            if not isinstance(out, tuple):
                raise RuntimeError("MXFP8-output MTP KDA must return activation and scale")
            return forward_prequantized(*out)
        # The CuTe epilogue already applies gated RMSNorm. Keep the
        # projection independent so it can retain its own GEMM schedule.
        return self.o_proj(out.view(-1, self.proj_size))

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
        self, x2d, num_steps, layer_cache, conv_pool, ssm_pool, slot_indices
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
        num_decodes = x2d.shape[0] // num_steps
        x = x2d.view(num_decodes, num_steps, -1)  # [B, T, hidden]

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

            # Batch-row indexed ([:num_decodes] prefix), matching
            # update_mamba_states()'s intermediate_state_indices.
            intermediate_conv[:num_decodes, t] = torch.cat(
                [conv_q[:, :, 1:], conv_k[:, :, 1:], conv_v[:, :, 1:]], dim=1
            ).to(intermediate_conv.dtype)
            intermediate_ssm[:num_decodes, t] = state.to(intermediate_ssm.dtype)

        o = torch.cat(step_outputs, dim=1)  # [B, T, H, V]
        return self._output_gate_and_proj(x, o, onorm_g)

    def _output_gate_and_proj(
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
        return self.o_proj(o.reshape(-1, self.proj_size))
