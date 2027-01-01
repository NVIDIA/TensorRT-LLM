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
``[slots, H, V, K]`` FP32/BF16 pool, or a V2-owned packed 2FP4 checkpoint
for decode and DSpark verification replay. It owns the ``AttentionMetadata`` split,
cache-slot indexing, and speculative-verification state handling directly.
"""

from __future__ import annotations

import math
import os
import weakref
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Callable,
    List,
    Literal,
    NamedTuple,
    Optional,
    Protocol,
    Tuple,
    Union,
    cast,
)

import torch
from fla.modules import ShortConvolution
from torch import nn

from ....models.modeling_utils import QuantConfig
from ....quantization import QuantAlgo
from ...attention.backends import AttentionMetadata
from ...attention.metadata.core import TrtllmCoreMetadata
from ...cute_dsl_utils import sm_reserve
from ...distributed import AllReduce, AllReduceStrategy
from ...model_config import ModelConfig
from ...pyexecutor.breakable_cuda_graph import eager_on_graph, is_in_breakable_cuda_graph
from ...utils import get_model_extra_attrs
from ..linear import Linear
from ..mamba.causal_conv1d import causal_conv1d_fn
from ..mamba.causal_conv1d_triton import causal_conv1d_update as causal_conv1d_update_triton
from ..mamba.fuse_elementwise_ops import extract_transpose_prefill_slice
from ..mamba.layernorm_gated import RMSNorm, rms_norm_gated_token_major
from ..mamba.recurrent_state_cache import reset_recurrent_state_rows
from ..multi_stream_utils import maybe_execute_in_parallel
from ._kda_kernels import KDAKernelDispatch, fused_kda_post_conv, is_kda_verify_shape_supported
from .kimi_k3_mamba_metadata import KDAVerifyMode

if TYPE_CHECKING:
    from ...pyexecutor.kv_cache.mamba_cache_manager.legacy import (
        CppMambaHybridCacheManager,
        MambaCacheManager,
        PythonMambaCacheManager,
    )
    from .cache_manager import Kda2Fp4LayerCache, KDAReplayHost, KDAVerificationLayerCache
    from .kimi_k3_mamba_metadata import KimiK3MambaMetadata

    _KDACacheManager = KDAReplayHost | MambaCacheManager | CppMambaHybridCacheManager
    _VerifyCache = KDAVerificationLayerCache | PythonMambaCacheManager.SpeculativeState

_KDA_INDEXED_STATE_POOL_ENABLED = os.environ.get("TLLM_KDA_ENABLE_INDEXED_STATE_POOL", "1") == "1"
# Heuristic ported from SGLang's Blackwell cutoff:
# https://github.com/sgl-project/sglang/blob/e84bbf68efb683c9e2eef4168c5198042544599d/python/sglang/srt/models/kimi_k3.py#L946-L954
# It has not been tuned for TensorRT-LLM; benchmark and retune it for TRT-LLM's
# projection kernels. Verify intentionally counts B * num_steps because those
# flattened token rows form the projection GEMMs' M dimension.
_KDA_BFA_MULTISTREAM_MAX_ROWS = 128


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


class _FlaRecurrentKda(Protocol):
    """FLA recurrent kernel calls that request the final state."""

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        A_log: torch.Tensor | None = ...,
        dt_bias: torch.Tensor | None = ...,
        initial_state: torch.Tensor | None = ...,
        output_final_state: Literal[True],
        use_qk_l2norm_in_kernel: bool = ...,
        use_gate_in_kernel: bool = ...,
        use_beta_sigmoid_in_kernel: bool = ...,
        lower_bound: float | None = ...,
        state_v_first: bool = ...,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


def _get_fla_recurrent_kda() -> _FlaRecurrentKda:
    from fla.ops.kda import fused_recurrent_kda

    # FLA's input_guard annotation also includes its one-argument decorator factory.
    return cast(_FlaRecurrentKda, fused_recurrent_kda)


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
        if tensor.is_meta:
            return torch.empty_like(tensor, dtype=dtype)
        return tensor.to(dtype=dtype)

    for child in module.children():
        if isinstance(child, Linear) and child.has_fp8_block_scales:
            continue
        child._apply(_cast)
    for name, param in module.named_parameters(recurse=False):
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


def _packed_qkv_rows(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``[..., 3 * D]`` raw q|k|v rows: a view when the sections are adjacent
    column blocks of one projection, otherwise a concatenated copy."""
    packed = _adjacent_sections_view(q, k, v)
    return packed if packed is not None else torch.cat((q, k, v), dim=-1)


def _kda_split_conv_sections(
    conv_state: torch.Tensor, dim: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a gathered ``[N, 3D, W - 1]`` convolution cache into Q/K/V."""
    return (
        conv_state[:, :dim].contiguous(),
        conv_state[:, dim : 2 * dim].contiguous(),
        conv_state[:, 2 * dim :].contiguous(),
    )


def _adjacent_sections_view(*sections: torch.Tensor) -> Optional[torch.Tensor]:
    """``torch.cat(sections, -1)`` as a view when the sections already sit back to
    back in one buffer (strided slices of a fused projection), else None."""
    first = sections[0]
    offset = first.storage_offset()
    for section in sections:
        if section.stride() != first.stride() or section.storage_offset() != offset:
            return None
        if section.untyped_storage().data_ptr() != first.untyped_storage().data_ptr():
            return None
        offset += section.shape[-1]
    shape = (*first.shape[:-1], sum(section.shape[-1] for section in sections))
    return first.as_strided(shape, first.stride(), first.storage_offset())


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
    assert isinstance(metadata, (AttentionMetadata, TrtllmCoreMetadata)), (
        "Metadata must be AttentionMetadata or TrtllmCoreMetadata"
    )

    kda_layers = extra_attrs.get("kda_layers")
    assert kda_layers is not None, "KDA layer registry is not set"
    kda_layer_ref = kda_layers.get(layer_idx)
    assert kda_layer_ref is not None, f"Cannot find KDA layer for layer {layer_idx}"
    kda_layer = kda_layer_ref()
    assert isinstance(kda_layer, KimiKDALinearAttention), "KDA layer must be KimiKDALinearAttention"
    return metadata, kda_layer


def kda_core_inplace(hidden_states: torch.Tensor, layer_idx: str, output: torch.Tensor) -> None:
    """Run the metadata-dependent KDA core and write it into ``output``.

    Clear the unused tail of the post-normalization KDA core before projecting
    the full graph buffer, whose reused padding may be non-finite. This does
    not define padding from other graph breaks.
    """
    metadata, kda_layer = _extract_kda_extra_attrs(layer_idx)
    kda_layer._forward_impl(hidden_states, metadata, output=output)
    if output.shape[0] > metadata.num_tokens:
        output[metadata.num_tokens :].zero_()


maybe_bcg_kda_core_inplace = eager_on_graph(kda_core_inplace)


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
        reduce_output: bool = True,
    ) -> None:
        super().__init__()
        lin = cfg.linear_attn_config
        self.hidden_size = cfg.hidden_size
        self.layer_idx = layer_idx
        self.head_dim = lin["head_dim"]
        self.head_k_dim = self.head_dim
        self.conv_size = lin["short_conv_kernel_size"]
        if not 2 <= self.conv_size <= 4:
            raise ValueError(f"KDA supports convolution widths 2 through 4, got {self.conv_size}")
        self.use_full_rank_gate = lin.get("use_full_rank_gate", True)
        self.gate_lower_bound = lin.get("gate_lower_bound", None)
        self.rms_norm_eps = cfg.rms_norm_eps
        self._use_indexed_ssm_pool = _KDA_INDEXED_STATE_POOL_ENABLED

        if mapping is not None and mapping.tp_size > 1 and not mapping.enable_attention_dp:
            self._kda_tp_size = mapping.tp_size
        else:
            self._kda_tp_size = 1
        self._kda_tp_rank = mapping.tp_rank if self._kda_tp_size > 1 else 0
        # reduce_output=False returns the row-sharded o_proj partials; the
        # caller owns the reduction (helix_a2a reduce-scatters them).
        self._o_allreduce = (
            AllReduce(mapping=mapping, strategy=allreduce_strategy, dtype=torch.bfloat16)
            if self._kda_tp_size > 1 and reduce_output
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
        # Row counts for which ``qkvg_proj`` projects a prequantized (MXFP8) input bitwise like
        # its BF16 rows; set by ``accept_prequantized_qkvg_input`` when such a projection is
        # installed.
        self._qkvg_takes_prequantized: Optional[Callable[[int], bool]] = None
        _meta_safe_cast_dtype(self, torch.bfloat16)

        # The optimized prefill, decode, and fused verify kernels require K == V == 128
        # and a 4-tap convolution. Other shapes use the portable fallback.
        kernel_shape_ok = is_kda_verify_shape_supported(
            self.head_k_dim, self.head_dim, conv_kernel=self.conv_size
        )
        self._dispatch = KDAKernelDispatch(
            use_optimized_prefill=(
                os.getenv("TLLM_KDA_ENABLE_OPT_PREFILL", "1") == "1"
                and kernel_shape_ok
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
        self._verify_index_cache: dict = {}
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

    def validate_breakable_cuda_graph(self) -> None:
        """Validate KDA requirements before BCG capture."""
        if not self._use_indexed_ssm_pool:
            raise ValueError(
                "Kimi K3 breakable CUDA graph requires TLLM_KDA_ENABLE_INDEXED_STATE_POOL=1"
            )
        if self._dispatch.decode_kernel_path != "optimized" or not self.use_full_rank_gate:
            raise ValueError(
                "Kimi K3 breakable CUDA graph requires optimized KDA decode "
                "with head_dim=128 and use_full_rank_gate=True on a supported GPU"
            )
        if (
            self._qkvg_proj_weight is None and self.qkvg_proj is None
        ) or self._bfa_proj_weight is None:
            raise ValueError(
                "Kimi K3 breakable CUDA graph requires finalized QKVG/BFA decode weights"
            )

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
           ``A_log`` / ``dt_bias`` / ``o_norm.weight``; only built when the
           optimized decode kernel is in use.

        The fused projections serve every decode and verify path.
        """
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
            if self._dispatch.decode_kernel_path == "optimized":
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

    def accept_prequantized_qkvg_input(self, takes_prequantized: Callable[[int], bool]) -> None:
        """Declare that the fused q/k/v/g projection consumes the MXFP8 form of its input
        (``forward_prequantized``) for the row counts where ``takes_prequantized(num_rows)``."""
        self._qkvg_takes_prequantized = takes_prequantized

    def qkvg_takes_prequantized(self, num_rows: int) -> bool:
        """Whether the fused q/k/v/g projection consumes the MXFP8 form of ``num_rows`` rows
        (``accept_prequantized_qkvg_input``), in any batch."""
        return self._qkvg_takes_prequantized is not None and self._qkvg_takes_prequantized(num_rows)

    @staticmethod
    def _is_verify_only_batch(attn_metadata: AttentionMetadata) -> bool:
        """A generation-only batch of multi-token (speculative verify) requests: the batches
        whose fused q/k/v/g projection takes ``prequantized_input``."""
        return (
            attn_metadata.num_contexts == 0
            and attn_metadata.num_tokens != attn_metadata.seq_lens.shape[0]
        )

    def takes_prequantized_input(self, num_rows: int, attn_metadata: AttentionMetadata) -> bool:
        """Whether :meth:`forward` on ``num_rows`` rows consumes their MXFP8 form
        (``prequantized_input``): verify-only batches (:meth:`_is_verify_only_batch`) outside
        the breakable CUDA graph, without padding rows (the operand must cover exactly the
        batch's tokens), whose fused q/k/v/g projection takes a prequantized operand for that
        many rows. Not a ragged verify step, whose projection reads the rows of the uniform
        layout instead of the batch's. The producer and :meth:`forward` both decide by this
        method."""
        return (
            self._qkvg_takes_prequantized is not None
            and self._is_verify_only_batch(attn_metadata)
            and not getattr(attn_metadata, "is_ragged_verify", False)
            and attn_metadata.num_tokens == num_rows
            and not (self.register_to_config and is_in_breakable_cuda_graph())
            and self.qkvg_takes_prequantized(num_rows)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        prequantized_input: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Select the eager path or breakable-CUDA-graph path.

        ``prequantized_input``: the MXFP8 form ``(activation, scale)`` of ``hidden_states``
        (E4M3 and UE8M0 1x32 R128c4 scales, see :meth:`takes_prequantized_input`), which the
        fused q/k/v/g projection of the verify path then consumes instead of the BF16 rows.
        """
        if self.register_to_config and is_in_breakable_cuda_graph():
            core = hidden_states.new_empty(
                (hidden_states.shape[0], self.num_heads, self.head_dim),
                dtype=torch.bfloat16,
            )
            maybe_bcg_kda_core_inplace(hidden_states, self.layer_idx_str, core)
        else:
            core = self._forward_impl(
                hidden_states, attn_metadata, prequantized_input=prequantized_input
            )

        return self._project_output(core)

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        output: Optional[torch.Tensor] = None,
        prequantized_input: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Union[torch.Tensor, _KdaPrequantizedCore]:
        """Run metadata-dependent KDA prefill/decode/verify dispatch.

        ``output`` is the BCG post-o_norm, pre-o_proj core buffer. When it
        is supplied, subpaths fill and return its corresponding slices;
        otherwise this method returns an allocated core tensor. A
        verify-only batch without ``output`` may instead return the fused
        verify epilogue's MXFP8 core (see ``forward_verify_fused``).

        A ragged verify step (``attn_metadata.is_ragged_verify``: generation
        request ``i`` carries ``n_i`` rows instead of ``1 + draft_len``) is
        verified in the uniform layout and returns the core of its own rows.
        """
        mamba_metadata = attn_metadata.mamba_metadata
        num_prefills = attn_metadata.num_contexts
        num_ctx_tokens = attn_metadata.num_ctx_tokens
        num_tokens = attn_metadata.num_tokens
        batch_size = attn_metadata.seq_lens.shape[0]
        state_indices = mamba_metadata.state_indices[:batch_size]
        # Replay caches have slots of their own when the cache manager keeps
        # them in a separate pool; otherwise these are the state slots.
        replay_state_indices = mamba_metadata.replay_state_indices[:batch_size]
        cu_seqlens = mamba_metadata.kda_cu_seqlens
        if cu_seqlens is None or cu_seqlens.shape[0] != num_prefills + 1:
            cu_seqlens = mamba_metadata.query_start_loc_long[: num_prefills + 1]
        num_decodes = batch_size - num_prefills

        manager: _KDACacheManager = attn_metadata.kv_cache_manager
        layer_cache = manager.mamba_layer_cache(self.layer_idx)
        conv_pool = layer_cache.conv  # [slots, 3D, W - 1] bf16
        ssm_pool = layer_cache.temporal  # Dense FP32/BF16 state or a packed 2FP4 payload.
        generation_state_indices = mamba_metadata.generation_state_indices
        if generation_state_indices is None:
            generation_state_indices = state_indices[num_prefills:]
        generation_replay_state_indices = mamba_metadata.generation_replay_state_indices
        if generation_replay_state_indices is None:
            generation_replay_state_indices = replay_state_indices[num_prefills:]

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
                replay_slot_indices=replay_state_indices[:num_prefills],
            )
            if output is None:
                cores.append(prefill_core)
        if num_decodes > 0:
            decode_rows = num_tokens - num_ctx_tokens
            # A ragged verify step packs each request's verified rows, so its row count
            # does not tell plain decode from verification.
            ragged_verify = getattr(attn_metadata, "is_ragged_verify", False)
            # The KDA MTP replay's recurrent checkpoint lags its accepted
            # history, so every generation row, including a draft-free step,
            # goes through the replay.
            verify_mode = layer_cache.kda_verify_mode
            if verify_mode is KDAVerifyMode.REPLAY_2FP4:
                if ragged_verify or decode_rows % num_decodes:
                    raise ValueError("2FP4 DSpark requires uniform verification widths")
                fp4_host: "KDAReplayHost" = attn_metadata.kv_cache_manager
                fp4_cache: "Kda2Fp4LayerCache" = layer_cache
                decode_core = self.forward_decode_2fp4(
                    hidden_states[num_ctx_tokens:num_tokens],
                    conv_pool,
                    ssm_pool,
                    generation_state_indices,
                    generation_replay_state_indices,
                    fp4_host.get_replay_dummy_request_mask()[num_prefills:batch_size],
                    fp4_cache,
                    output=output[num_ctx_tokens:num_tokens] if output is not None else None,
                )
                if output is None:
                    cores.append(decode_core)
            elif (
                decode_rows == num_decodes
                and not ragged_verify
                and verify_mode is not KDAVerifyMode.MTP_REPLAY
            ):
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
                    replay_slot_indices=generation_replay_state_indices,
                )
                if output is None:
                    cores.append(decode_core)
            else:
                # Speculative verification: each generation request carries
                # 1 + draft_len tokens (drafts are padded to the static max,
                # so T is uniform; a ragged step is padded to that layout
                # below). Per-step states go to the manager's
                # SpeculativeState scratch buffers — never the live pools —
                # and kv_cache_manager.update_mamba_states() promotes the
                # accepted step after sampling.
                verify_states = hidden_states[num_ctx_tokens:num_tokens]
                verify_output = output[num_ctx_tokens:num_tokens] if output is not None else None
                kept_rows = None
                if ragged_verify:
                    # Request i verifies only its first n_i rows. Run the uniform layout
                    # with its last row repeated in the rows past n_i: only the golden
                    # token's state is committed (fused), the accepted step's promoted
                    # (sequential) or the accepted rows' history kept (MTP replay), and
                    # the accepted count is capped at n_i, so neither the outputs nor
                    # the per-draft records of the repeated rows are ever read.
                    ragged_cache: _VerifyCache = layer_cache
                    num_steps = ragged_cache.uniform_verify_steps
                    source_rows, kept_rows = attn_metadata.ragged_uniform_rows(num_steps)
                    verify_states = verify_states.index_select(0, source_rows)
                else:
                    assert decode_rows % num_decodes == 0, (
                        f"ragged generation batch: {decode_rows} tokens for {num_decodes} requests"
                    )
                    num_steps = decode_rows // num_decodes
                replay_kwargs = {}
                verify_state_indices = generation_state_indices
                verify_replay_indices = generation_replay_state_indices
                if verify_mode is KDAVerifyMode.MTP_REPLAY:
                    # Interleaved pairs let the replay load both slots of a row at once.
                    pairs = mamba_metadata.generation_slot_pairs
                    if pairs is not None:
                        verify_state_indices, verify_replay_indices = pairs[:, 0], pairs[:, 1]
                    replay_host: "KDAReplayHost" = attn_metadata.kv_cache_manager
                    dummy_mask = replay_host.get_replay_dummy_request_mask()
                    if dummy_mask is None:
                        raise RuntimeError("KDA MTP replay requires the dummy-request mask")
                    replay_kwargs["replay_is_dummy"] = dummy_mask[num_prefills:batch_size]
                verify_core = self.forward_verify(
                    verify_states,
                    num_steps,
                    layer_cache,
                    conv_pool,
                    ssm_pool,
                    verify_state_indices,
                    # The core of a ragged step is in the uniform layout, not the buffer's.
                    output=None if ragged_verify else verify_output,
                    # The MXFP8 core cannot be concatenated with a prefill
                    # core, stored into the BCG buffer or gathered by row.
                    allow_prequantized_output=(
                        output is None and num_prefills == 0 and not ragged_verify
                    ),
                    replay_slot_indices=verify_replay_indices,
                    # The MXFP8 input covers every row of a verify-only batch.
                    prequantized_input=(
                        prequantized_input
                        if self.takes_prequantized_input(hidden_states.shape[0], attn_metadata)
                        else None
                    ),
                    **replay_kwargs,
                )
                if ragged_verify:
                    ragged_core: torch.Tensor = verify_core
                    verify_core = self._store_core(
                        ragged_core.index_select(0, kept_rows), verify_output
                    )
                if output is None:
                    cores.append(verify_core)
        if output is not None:
            return output
        return cores[0] if len(cores) == 1 else torch.cat(cores, dim=0)

    def _project_output(self, core: Union[torch.Tensor, _KdaPrequantizedCore]) -> torch.Tensor:
        """Project the post-o_norm KDA core and reduce TP partials."""
        if isinstance(core, _KdaPrequantizedCore):
            out = self.o_proj.forward_prequantized(core.activation, core.scale)
        else:
            out = self.o_proj(core.reshape(-1, self.proj_size))
        if self._o_allreduce is not None:
            # Head-sharded TP: every rank ran its head shard on the same
            # local batch; sum the row-sharded o_proj partials.
            out = self._o_allreduce(out)
        return out

    def _sync_kda_replay_conv_window(
        self, layer_cache, slot_indices, conv_pool, replay_slot_indices=None
    ) -> None:
        """Seed replay conv caches from the live pool.

        The fused verify kernel keeps its own extended fp32 dim-contiguous
        conv caches; their committed window (columns ``[0, W-1)``) must hold
        the live pool's ``W - 1`` raw inputs whenever prefill or plain decode
        advances it. Pool row ``slot_indices[n]`` goes to replay row
        ``replay_slot_indices[n]`` (``slot_indices[n]`` when ``None``).
        """
        if layer_cache is None or layer_cache.kda_verify_mode is not KDAVerifyMode.FUSED_REPLAY:
            return
        layer_cache.commit_conv_window(slot_indices, conv_pool, replay_slot_indices)

    def _project_gate_inputs(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """``(beta, forget_gate, onorm_g)`` from the fused ``[f_a | (g_a) | b]`` GEMM.

        ``onorm_g`` is the low-rank output gate ``g_b(g_a(x))`` (from the
        batched ``[f_b; g_b]`` GEMM) or ``None`` for the full-rank gate, whose
        output gate rides in the fused qkvg projection instead. Requires
        ``finalize_decode_weights`` to have published ``_bfa_proj_weight``.
        """
        hd, H = self.head_dim, self.num_heads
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
        replay_slot_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from einops import rearrange

        if x2d.shape[0] == 0:
            reset_recurrent_state_rows(
                ssm_pool, slot_indices, mamba_metadata.has_initial_states[:num_prefills], conv_pool
            )
            self._sync_kda_replay_conv_window(
                layer_cache, slot_indices, conv_pool, replay_slot_indices
            )
            return self._store_core(x2d.new_empty((0, self.num_heads, self.head_dim)), output)
        x = x2d.unsqueeze(0)  # [1, T, hidden]
        if self._dispatch.prefill_kernel_path == "optimized":
            # Metadata owns stable int32 indices; never convert per layer.
            slot_indices = mamba_metadata.state_indices[:num_prefills]

        packed_conv, onorm_g = self._project_packed_conv_input(x, x2d)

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
        self._sync_kda_replay_conv_window(layer_cache, slot_indices, conv_pool, replay_slot_indices)

        core = self._output_gate(x, o, onorm_g)
        return self._store_core(core, output)

    def _convolve_prefill(
        self,
        packed_conv: torch.Tensor,
        cu_seqlens: torch.Tensor,
        slot_indices: torch.Tensor,
        has_init: torch.Tensor,
        conv_pool: torch.Tensor,
        mamba_metadata: KimiK3MambaMetadata,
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
                mamba_metadata.kda_max_seqlen or packed_conv.shape[0],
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
        packed_state = ssm_pool.dtype == torch.uint8
        if packed_state and self._dispatch.prefill_kernel_path == "optimized":
            # The kernel dequantizes and requantizes the checkpoint itself;
            # sequences without an initial state pass ~slot.
            kernel_indices = getattr(mamba_metadata, "kda_packed_state_indices", None)
            if kernel_indices is None:
                kernel_indices = torch.where(
                    has_init, slot_indices, torch.bitwise_not(slot_indices)
                )
        elif packed_state:
            from .kda_2fp4 import materialize_checkpoint

            staged_state = materialize_checkpoint(ssm_pool, slot_indices, has_init)
            kernel_pool = staged_state
            kernel_indices = mamba_metadata._arange_buffer[:num_prefills]
        use_indexed_state = self._dispatch.can_use_indexed_prefill(
            state_pool=kernel_pool,
            state_indices=kernel_indices,
            has_initial_states=has_init,
            cu_seqlens=cu_seqlens,
            num_sequences=num_prefills,
            num_tokens=num_tokens,
        )
        if self._dispatch.prefill_kernel_path == "optimized" and not use_indexed_state:
            raise ValueError("Unsupported FlashInfer KDA state layout or prepared metadata")
        recurrent_in = None
        if use_indexed_state:
            # The packed convolution clears fresh convolution rows itself, and
            # packed 2FP4 prefill starts ~slot rows from zero.
            if not packed_state:
                reset_recurrent_state_rows(kernel_pool, kernel_indices, has_init)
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
            cu_seqlens_cpu=mamba_metadata.kda_cu_seqlens_cpu,
            state_pool=kernel_pool if use_indexed_state else None,
            state_indices=kernel_indices if use_indexed_state else None,
            max_seqlen=mamba_metadata.kda_max_seqlen,
            seq_order=mamba_metadata.kda_seq_order,
            cu_chunks=mamba_metadata.kda_cu_chunks,
            sm_reserve=self._prefill_sm_reserve,
        )

        # The packed convolution persisted the live convolution pool in place;
        # the optimized kernel updated a packed 2FP4 checkpoint in place.
        if ssm_pool.dtype == torch.uint8:
            if staged_state is not None:
                from .kda_2fp4 import store_checkpoint

                store_checkpoint(
                    ssm_pool, slot_indices, final_state if final_state is not None else kernel_pool
                )
        elif final_state is not None:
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
        replay_slot_indices: Optional[torch.Tensor] = None,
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
                replay_slot_indices=replay_slot_indices,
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
        # outside BCG, reuse a single batch-sized buffer owned by mamba_metadata
        # across all KDA layers (stable pointer across CUDA graph captures,
        # never sized to the full state pool). Standalone callers with lightweight
        # test metadata fall back to a per-module buffer sized by max_batch_size.
        if output is not None:
            kda_out = output.view(B, 1, H, hd)
        else:
            get_shared = getattr(mamba_metadata, "get_shared_decode_output_buffer", None)
            if callable(get_shared):
                shared = get_shared(B, H, hd, dtype=torch.bfloat16, device=x2d.device)
                if shared is None:
                    return self.forward_decode_fallback(
                        x2d,
                        conv_pool,
                        ssm_pool,
                        slot_indices,
                        layer_cache,
                        ssm_state_indices,
                        replay_slot_indices=replay_slot_indices,
                    )
                self._o_dense = shared
            elif self._o_dense is None:
                if torch.cuda.is_current_stream_capturing():
                    return self.forward_decode_fallback(
                        x2d,
                        conv_pool,
                        ssm_pool,
                        slot_indices,
                        layer_cache,
                        ssm_state_indices,
                        replay_slot_indices=replay_slot_indices,
                    )
                meta_rows = getattr(mamba_metadata, "max_batch_size", None)
                rows = (
                    max(meta_rows, B)
                    if isinstance(meta_rows, int) and meta_rows > 0
                    else max(conv_pool.shape[0], B)
                )
                self._o_dense = torch.empty(
                    rows,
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
        self._sync_kda_replay_conv_window(layer_cache, slot_indices, conv_pool, replay_slot_indices)

        # decode_kda applies output gate/RMSNorm and returns the supplied
        # BCG buffer when out=kda_out, so both modes share the core contract.
        return o.view(B, H, hd)

    def forward_decode_2fp4(
        self,
        x2d: torch.Tensor,
        conv_pool: torch.Tensor,
        ssm_pool: torch.Tensor,
        slot_indices: torch.Tensor,
        replay_indices: torch.Tensor,
        dummy_mask: torch.Tensor,
        layer_cache: Kda2Fp4LayerCache,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fused Conv4, native checkpoint replay, and gated output norm.

        ``slot_indices`` address the packed checkpoints and Conv windows,
        ``replay_indices`` the requests' replay histories.
        """
        from .kda_2fp4 import replay

        if layer_cache.history is None:
            # A disaggregated context worker keeps no replay history. The
            # manager rejects its real generation requests in
            # prepare_resources, so every row here is an attention-DP padding
            # dummy that only keeps the ranks' collectives aligned; its Conv
            # and recurrent states are not advanced.
            return self._store_core(
                torch.zeros(
                    (x2d.shape[0], self.num_heads, self.head_dim),
                    dtype=torch.bfloat16,
                    device=x2d.device,
                ),
                output,
            )
        d, H, hd = self.proj_size, self.num_heads, self.head_dim

        def project_qkvg() -> torch.Tensor:
            if self._qkvg_proj_weight is not None:
                return torch.nn.functional.linear(x2d, self._qkvg_proj_weight)
            if self.qkvg_proj is not None:
                return self.qkvg_proj(x2d)
            inputs = (self.q_proj(x2d), self.k_proj(x2d), self.v_proj(x2d))
            if self.use_full_rank_gate:
                inputs += (self.g_proj(x2d),)
            return torch.cat(inputs, dim=-1)

        def project_gates() -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
            if self._bfa_proj_weight is not None:
                return self._project_gate_inputs(x2d)
            return self.b_proj(x2d), self.f_b_proj(self.f_a_proj(x2d)), None

        qkvg, (beta, g, onorm_lowrank) = maybe_execute_in_parallel(
            project_qkvg,
            project_gates,
            self._projection_fork_event,
            self._projection_join_event,
            self._projection_aux_stream if x2d.shape[0] <= _KDA_BFA_MULTISTREAM_MAX_ROWS else None,
            disable_on_compile=True,
        )
        onorm_g = qkvg[:, 3 * d : 4 * d] if self.use_full_rank_gate else onorm_lowrank
        if onorm_g is None:
            onorm_g = self.g_b_proj(self.g_a_proj(x2d))
        return replay(
            qkvg[:, : 3 * d],
            conv_pool,
            self._packed_conv_weight,
            g,
            beta,
            onorm_g.unflatten(-1, (H, hd)),
            self.o_norm.weight.detach(),
            ssm_pool,
            slot_indices,
            replay_indices,
            dummy_mask,
            layer_cache.history,
            self._A_log_f32,
            self._dt_bias_f32,
            self.gate_lower_bound,
            self.o_norm.eps,
            output=output,
        )

    def forward_decode_fallback(
        self,
        x2d,
        conv_pool,
        ssm_pool,
        slot_indices,
        layer_cache=None,
        ssm_state_indices=None,
        output: Optional[torch.Tensor] = None,
        replay_slot_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Portable or unfused decode with the production pool contract.

        ``output`` is the breakable-CUDA-graph core buffer; when supplied, the
        core is copied into it.
        """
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
            fused_recurrent_kda = _get_fla_recurrent_kda()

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
        self._sync_kda_replay_conv_window(layer_cache, slot_indices, conv_pool, replay_slot_indices)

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
        replay_slot_indices: Optional[torch.Tensor] = None,
        prequantized_input: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        replay_is_dummy: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, _KdaPrequantizedCore]:
        """Speculative verification: advance each request ``num_steps``
        tokens (1 golden + ``num_steps - 1`` padded drafts).

        ``slot_indices`` are the requests' recurrent-state slots and
        ``replay_slot_indices`` their slots in the KDA replay caches
        (``slot_indices`` when ``None``).

        Three paths:

        * MTP replay (``kda_mtp_replay``, when the manager keeps the KDA MTP
          replay histories): one launch per layer runs the Conv4 update and
          rebuilds each request's state from its recurrent checkpoint and
          accepted history, leaving both checkpoints untouched;
          ``update_mamba_states()`` afterwards commits every layer in one
          launch. ``replay_is_dummy`` marks the padding rows it skips.
        * Fused (``trtllm::kda_mtp_decode``, when the manager allocated the
          KDA replay caches): one kernel launch replays the previous
          round's accepted drafts from the per-slot replay caches, then
          processes the new tokens, committing the recurrent state and conv
          windows **in place** after the golden token and caching the new
          drafts. ``update_mamba_states()`` afterwards only records the
          accepted count for the next round's replay.
        * Legacy FLA (:meth:`forward_verify_fla`): per-step states go to the
          manager's batch-row-indexed intermediate scratch buffers and
          ``update_mamba_states()`` promotes the accepted step's state
          after sampling.
        """
        verify_mode = layer_cache.kda_verify_mode
        if verify_mode is KDAVerifyMode.MTP_REPLAY:
            return self.forward_verify_replay(
                x2d,
                num_steps,
                layer_cache,
                conv_pool,
                ssm_pool,
                slot_indices,
                replay_slot_indices,
                replay_is_dummy,
                output=output,
                prequantized_input=prequantized_input,
            )
        if verify_mode is KDAVerifyMode.FUSED_REPLAY:
            return self.forward_verify_fused(
                x2d,
                num_steps,
                layer_cache,
                ssm_pool,
                slot_indices,
                output=output,
                allow_prequantized_output=allow_prequantized_output,
                replay_slot_indices=replay_slot_indices,
                prequantized_input=prequantized_input,
            )
        return self.forward_verify_fla(
            x2d,
            num_steps,
            layer_cache,
            conv_pool,
            ssm_pool,
            slot_indices,
            output=output,
            prequantized_input=prequantized_input,
        )

    def _project_verify_inputs(
        self,
        x: torch.Tensor,
        num_rows: int,
        preserve_section_strides: bool = False,
        prequantized_input: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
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

        With ``preserve_section_strides`` the q/k/v/gate sections stay
        strided views of the fused QKVG output (and beta of the fused
        ``[f_a | b]`` output); the packed fused verify kernel reads them in
        place instead of paying one copy per section. The fused QKVG
        projection consumes ``prequantized_input`` (the MXFP8 form of ``x``)
        where it is given.
        """
        qkvg_weight = self._qkvg_proj_weight
        fused_qkvg = self.qkvg_proj
        if qkvg_weight is None and fused_qkvg is None:
            return None

        def _project_qkvg() -> torch.Tensor:
            if qkvg_weight is not None:
                return torch.nn.functional.linear(x, qkvg_weight)
            if prequantized_input is not None:
                return fused_qkvg.forward_prequantized(*prequantized_input).view(*x.shape[:-1], -1)
            return fused_qkvg(x)

        onorm_lowrank = None
        if self._bfa_proj_weight is not None:
            projection_aux_stream = (
                self._projection_aux_stream
                if 0 < num_rows <= _KDA_BFA_MULTISTREAM_MAX_ROWS
                else None
            )
            qkvg, (beta, forget_gate, onorm_lowrank) = maybe_execute_in_parallel(
                _project_qkvg,
                lambda: self._project_gate_inputs(x),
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
        replay_slot_indices: Optional[torch.Tensor] = None,
        prequantized_input: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Union[torch.Tensor, _KdaPrequantizedCore]:
        """Fused multi-token verify via ``trtllm::kda_mtp_decode``.

        The kernel addresses the recurrent state by ``slot_indices`` and the
        replay caches and accepted counts by ``replay_slot_indices``
        (``slot_indices`` when ``None``).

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
        if replay_slot_indices is None:
            replay_slot_indices = slot_indices
        num_generations = x2d.shape[0] // num_steps
        num_spec = num_steps - 1
        H = self.num_heads
        K = self.head_k_dim
        x = x2d.view(num_generations, num_steps, -1)  # [B, T, hidden]
        T_total = num_generations * num_steps

        can_fuse_output_norm = self._onorm_w_f32 is not None
        projections = self._project_verify_inputs(
            x,
            T_total,
            preserve_section_strides=can_fuse_output_norm,
            prequantized_input=prequantized_input,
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
        fuse_output_norm = can_fuse_output_norm and onorm_g is not None
        if not fuse_output_norm:
            # The legacy layout has only ever seen dense projections.
            q_proj, k_proj, v_proj = q_proj.contiguous(), k_proj.contiguous(), v_proj.contiguous()
            beta_proj = beta_proj.contiguous()
        x_q = q_proj.view(1, T_total, H, K)
        x_k = k_proj.view(1, T_total, H, K)
        x_v = v_proj.view(1, T_total, H, self.head_dim)
        # Raw gate / beta: the kernel applies dt_bias, A_log, the
        # lower-bound sigmoid gate, and the beta sigmoid itself.
        g = forget_gate.view(1, T_total, H, K)
        beta = beta_proj.view(1, T_total, H)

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
            # FP32 copies of A_log / dt_bias for the CUDA verify kernel, which
            # reads them as float32: __init__ casts this module's parameters to
            # BF16 (_meta_safe_cast_dtype). Built once with the decode constants;
            # the CuTe DSL kernels keep reading the parameters above.
            A_log_f32=self._A_log_f32,
            dt_bias_f32=self._dt_bias_f32,
            recurrent_state=ssm_pool,
            k_cache=layer_cache.kda_k_cache,
            g_cache=layer_cache.kda_g_cache,
            v_cache=layer_cache.kda_v_cache,
            beta_cache=layer_cache.kda_beta_cache,
            ssm_state_indices=slot_indices,
            replay_state_indices=replay_slot_indices,
            num_spec=num_spec,
            lower_bound=self.gate_lower_bound,
            scale=self.head_k_dim**-0.5,
        )

        if fuse_output_norm:
            mxfp8_output = (
                allow_prequantized_output
                and output is None
                and bool(getattr(self.o_proj, "supports_prequantized_input", False))
                and callable(getattr(self.o_proj, "forward_prequantized", None))
            )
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
            )
            if mxfp8_output:
                return _KdaPrequantizedCore(*out)
            # Can be removed once the op writes the core in place.
            return self._store_core(out, output)

        pending = layer_cache.prev_num_accepted_tokens[
            replay_slot_indices
        ]  # accepted drafts of the previous round, per req
        cu_seqlens = torch.arange(
            0, (num_generations + 1) * num_steps, num_steps, dtype=torch.int32, device=x2d.device
        )
        cu_seqlens[:num_generations].sub_(pending)

        replay_output: torch.Tensor = self._dispatch.mtp_verify(
            **verify_kwargs,
            cu_seqlens=cu_seqlens,
            num_accepted_tokens=pending,
        )
        o = replay_output.view(num_generations, num_steps, H, self.head_dim)
        core = self._output_gate(x, o, onorm_g)
        # Can be removed once attention writes the core in place.
        return self._store_core(core, output)

    def forward_verify_replay(
        self,
        x2d: torch.Tensor,
        num_steps: int,
        layer_cache,
        conv_pool: torch.Tensor,
        ssm_pool: torch.Tensor,
        slot_indices: torch.Tensor,
        replay_slot_indices: Optional[torch.Tensor],
        is_dummy: Optional[torch.Tensor],
        output: Optional[torch.Tensor] = None,
        prequantized_input: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Verify through ``kda_mtp_replay``; returns the post-o_norm core.

        The kernel reads the raw q|k|v rows of the fused projection in place,
        addresses the recurrent checkpoint and Conv window by ``slot_indices``
        and the histories by ``replay_slot_indices`` (``slot_indices`` when
        ``None``). ``num_steps`` may be smaller than the width the histories
        were sized for.
        """
        from tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_kda_mtp_replay import kda_mtp_replay

        from .cache_manager import KDA_MTP_REPLAY_HISTORY_SIZE

        if replay_slot_indices is None:
            replay_slot_indices = slot_indices
        if is_dummy is None:
            raise RuntimeError("KDA MTP replay requires the dummy-request mask")
        if self.conv_size != 4 or self.gate_lower_bound != -5.0:
            raise RuntimeError("KDA MTP replay requires Conv4 and gate_lower_bound=-5")
        if self._packed_conv_weight is None or self._A_log_f32 is None:
            raise RuntimeError("KDA MTP replay constants were not finalized")
        num_generations = x2d.shape[0] // num_steps
        H = self.num_heads
        x = x2d.view(num_generations, num_steps, -1)
        projections = self._project_verify_inputs(
            x,
            num_generations * num_steps,
            preserve_section_strides=True,
            prequantized_input=prequantized_input,
        )
        if projections is None:
            q_proj, k_proj, v_proj = self.q_proj(x), self.k_proj(x), self.v_proj(x)
            forget_gate = self.f_b_proj(self.f_a_proj(x))
            beta_proj = self.b_proj(x)
            onorm_g = None
        else:
            q_proj, k_proj, v_proj, forget_gate, beta_proj, onorm_g = projections
        if output is None:
            replay_output = x2d.new_empty(num_generations, num_steps, H, self.head_dim)
        else:
            replay_output = output.view(num_generations, num_steps, H, self.head_dim)
        kda_mtp_replay(
            raw_x=_packed_qkv_rows(q_proj, k_proj, v_proj),
            conv_weight=self._packed_conv_weight,
            conv_state=conv_pool,
            raw_g=forget_gate.reshape(num_generations, num_steps, H, self.head_k_dim).contiguous(),
            raw_beta=beta_proj.reshape(num_generations, num_steps, H),
            checkpoint=ssm_pool,
            state_indices=slot_indices,
            replay_indices=replay_slot_indices,
            is_dummy=is_dummy,
            history_k=layer_cache.history_k,
            history_u=layer_cache.history_u,
            history_G=layer_cache.history_G,
            history_len=layer_cache.prev_num_accepted_tokens,
            A_log=self._A_log_f32,
            dt_bias=self._dt_bias_f32,
            output=replay_output,
            candidate_x=layer_cache.candidate_x,
            history_window=KDA_MTP_REPLAY_HISTORY_SIZE,
        )
        core = self._output_gate(x, replay_output, onorm_g)
        # Can be removed once the replay writes the core in place.
        return self._store_core(core, output)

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

    def forward_verify_fla(
        self,
        x2d,
        num_steps,
        layer_cache,
        conv_pool,
        ssm_pool,
        slot_indices,
        output: Optional[torch.Tensor] = None,
        prequantized_input: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """FLA verification on the legacy intermediate-buffer path.

        Runs every request's steps in one batched launch
        (:meth:`_forward_verify_batched`) when the packed conv weight exists
        and the intermediate state dtype allows it, and per step otherwise.
        Live pools are read-only here; ``update_mamba_states()`` commits the
        accepted step's state after sampling.
        """
        from einops import rearrange

        fused_recurrent_kda = _get_fla_recurrent_kda()

        intermediate_conv = layer_cache.intermediate_conv_window
        intermediate_ssm = layer_cache.intermediate_ssm
        assert intermediate_conv is not None and intermediate_ssm is not None, (
            "speculative verification requires the cache manager's "
            "SpeculativeState (legacy intermediate-buffer path)"
        )
        if self._packed_conv_weight is not None and intermediate_ssm.dtype in (
            torch.float32,
            ssm_pool.dtype,
        ):
            return self._forward_verify_batched(
                x2d,
                num_steps,
                intermediate_conv,
                intermediate_ssm,
                conv_pool,
                ssm_pool,
                slot_indices,
                output=output,
            )

        d = self.proj_size
        num_generations = x2d.shape[0] // num_steps
        x = x2d.view(num_generations, num_steps, -1)  # [B, T, hidden]

        projections = self._project_verify_inputs(
            x, x2d.shape[0], prequantized_input=prequantized_input
        )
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

    def _forward_verify_batched(
        self,
        x2d,
        num_steps,
        intermediate_conv,
        intermediate_ssm,
        conv_pool,
        ssm_pool,
        slot_indices,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """All verify steps in one convolution and one recurrent launch.

        Same contract as the per-step loop of :meth:`forward_verify_fla`:
        the live pools are only read, and step ``t``'s convolution window and
        recurrent state land in ``intermediate_conv[:B, t]`` and
        ``intermediate_ssm[:B, t]`` for ``update_mamba_states()``.
        """
        from einops import rearrange
        from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd

        d = self.proj_size
        num_generations = x2d.shape[0] // num_steps
        num_tokens = num_generations * num_steps
        device = x2d.device
        x = x2d.view(num_generations, num_steps, -1)  # [B, T, hidden]

        projections = self._project_verify_inputs(x, x2d.shape[0], preserve_section_strides=True)
        if projections is None:
            qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
            g = self.f_b_proj(self.f_a_proj(x))
            beta = self.b_proj(x)
            onorm_g = None
        else:
            q_proj_states, k_proj_states, v_proj_states, g, beta, onorm_g = projections
            qkv = _adjacent_sections_view(q_proj_states, k_proj_states, v_proj_states)
            if qkv is None:
                qkv = torch.cat((q_proj_states, k_proj_states, v_proj_states), dim=-1)
            if onorm_g is not None:
                onorm_g = onorm_g.contiguous()

        batch_rows, state_rows, cu_seqlens = self._verify_index_tensors(
            num_generations, num_steps, intermediate_ssm.shape[1], device
        )
        # The convolution kernel slides the window it is given, so it runs on a
        # gathered copy of the rows; per-step windows go to intermediate_conv.
        conv_rows = conv_pool.index_select(0, slot_indices.long())
        conv_out = causal_conv1d_update_triton(
            qkv.transpose(1, 2),  # [B, 3D, T]
            conv_rows,
            self._packed_conv_weight,
            None,
            "silu",
            conv_state_indices=batch_rows,
            intermediate_conv_window=intermediate_conv,
            intermediate_state_indices=batch_rows,
        )
        q, k, v = fused_kda_post_conv(
            conv_out.transpose(1, 2).reshape(num_tokens, 3 * d).t(),
            num_heads=self.num_heads,
            head_dim=self.head_dim,
        )

        # Seed each request's initial state at (b, 0). The kernel carries the
        # state in FP32 and stores each step's result at (b, t).
        intermediate_ssm[:num_generations, 0].copy_(ssm_pool.index_select(0, slot_indices.long()))
        o, _ = fused_recurrent_kda_fwd(
            q=q,
            k=k,
            v=v,
            g=rearrange(g, "b t (h d) -> 1 (b t) h d", d=self.head_dim).contiguous(),
            beta=beta.reshape(1, num_tokens, -1).contiguous(),
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            initial_state=intermediate_ssm.view(-1, *intermediate_ssm.shape[2:]),
            scale=self.head_k_dim**-0.5,
            inplace_final_state=True,
            state_v_first=True,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=state_rows,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            lower_bound=self.gate_lower_bound,
        )
        core = self._output_gate(x, o.view(num_generations, num_steps, *o.shape[2:]), onorm_g)
        # Can be removed once attention writes the core in place.
        return self._store_core(core, output)

    def _verify_index_tensors(
        self, num_generations: int, num_steps: int, t_max: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batch rows, ``[B, T]`` intermediate-state rows and ``cu_seqlens`` for
        :meth:`_forward_verify_batched`, built once per shape so CUDA graph
        replays do not rerun them."""
        key = (num_generations, num_steps, t_max, device)
        cached = self._verify_index_cache.get(key)
        if cached is None:
            batch_rows = torch.arange(num_generations, device=device, dtype=torch.int32)
            state_rows = (
                batch_rows[:, None] * t_max
                + torch.arange(num_steps, device=device, dtype=torch.int32)[None, :]
            )
            cu_seqlens = torch.arange(
                0, num_generations * num_steps + 1, num_steps, device=device, dtype=torch.long
            )
            cached = (batch_rows, state_rows, cu_seqlens)
            self._verify_index_cache[key] = cached
        return cached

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
