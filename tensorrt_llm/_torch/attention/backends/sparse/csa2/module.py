# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 attention module for integration into the causal encoder/decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends.interface import PositionalEmbeddingParams, RopeParams
from tensorrt_llm._torch.attention.rotary_embedding import RotaryEmbedding
from tensorrt_llm._torch.custom_ops.mxfp8_gemm import MXFP8_DEFAULT_BACKENDS
from tensorrt_llm._torch.distributed import AllReduceStrategy
from tensorrt_llm._torch.modules.linear import (
    _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE,
    _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE,
    Linear,
    MXFP8LinearMethod,
    TensorParallelMode,
    mxfp8_gemm_backend_override,
    mxfp8_quantize_activation,
    uses_cute_dsl_mxfp8_quantization,
)
from tensorrt_llm._torch.modules.mhc.mhc_lowm import Csa2ObMhc, Csa2ObPartials
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.utils import MxFp8QuantizedTensor, is_torch_compiling, unswizzle_sf
from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter, is_sm_100f
from tensorrt_llm.functional import PositionEmbeddingType, RotaryScalingType
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.math_utils import pad_up
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

from ..deepseek_v4.module import project_sparse_attn_output
from .compressor import CSA2Compressor, bf16_projection
from .compute import NATIVE_COMPUTE, CSA2ComputeCapabilities
from .metadata import (
    _SWA_TILE,
    PREFETCH_STREAM,
    ROW_PUBLISH_STREAM,
    CSA2TrtllmMetadata,
    csa2_side_stream,
)
from .params import (
    CSA2BackendForwardArgs,
    CSA2ForwardState,
    CSA2Layout,
    CSA2Mode,
    CSA2Params,
    RowTransform,
    q_fp8_scale_exponent,
)
from .sm103_support import is_sm103_device, sm103_aux_supported

if TYPE_CHECKING:
    from .backend import CSA2TrtllmAttention

# GB300, cold L2: the dense CuTe DSL GEMM beats every native config of O-B (5120 x 8192) from
# 384 rows; below, a native config is faster.
_DENSE_O_B_MIN_ROWS = 384
# Fused decode steps of up to 64 rows prefetch the O-A / O-B weights into L2 on a side stream, from
# one-warp CTAs on the SMs the decode leaves free (SM100/SM103).
_PREFETCH_OUTPUT_MAX_ROWS = 64
_PREFETCH_OUTPUT_CTAS = 8
# 24 us: a CTA stops issuing then, so a prefetch that gets its SMs late never outlasts O-B.
_PREFETCH_OUTPUT_BUDGET_NS = 24000
# The fused decode splits a step's tokens over at most this many CTAs each (kMaxCombineSplits).
_DECODE_MAX_SPLITS = 8
# One-shot guard so multi-layer models do not repeat the inactive enable_mxfp8_splitk warning.
_WARNED_SPLITK_INACTIVE = False

# 8-column tiles per CTA of the small-M Q-A + KV and Q-B projections of full 16-row steps: half the
# CTAs, each loading the step's rows once for both (the same bits). Smaller steps take
# ``lowm_tiles``; one tile per CTA above 8 rows keeps more weight loads in flight.
_LOWM_QUERY_TILES = 2
_LOWM_TWO_TILE_MIN_ROWS = 16

# PrimTS decode steps below the fused FP8 Q projection's size take the small-step query paths
# (_prims_ts_small_step) up to this many heads per rank. Wider steps, such as 64-head DEP
# steps, keep the RoPE and PrimTS's query staging, as the selection bank and native plans
# they run read it.
_PRIMS_TS_SMALL_STEP_HEADS = 32


def _lowm_tiles(n: int, rows: int) -> int:
    if rows >= _LOWM_TWO_TILE_MIN_ROWS and n % (8 * _LOWM_QUERY_TILES) == 0:
        return _LOWM_QUERY_TILES
    from tensorrt_llm._torch.modules.low_m_gemm import lowm_tiles

    return lowm_tiles(n, rows)


def _lowm_query_mma_options(weight: torch.Tensor, rows: int) -> tuple[bool, bool] | None:
    """Use BF16 dequantization for the small SM107 QAKV and Q-B projections."""
    if get_sm_version() == 107 and 0 < rows <= 8 and weight.shape in ((1792, 5120), (4096, 1280)):
        return True, False
    return None


# Per (device, stream, format): the fused context kernel's O-A input buffers, grown to the largest
# forward. Each layer's attention kernel writes them and its O-A reads them on that stream before the
# next layer's kernel writes them again.
_O_A_INPUT_WORKSPACES: dict[tuple[int, int, bool], tuple[torch.Tensor, torch.Tensor]] = {}


def _o_a_input_buffers(
    device: torch.device, groups: int, rows: int, width: int, mxfp8: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 ``[groups, rows, width]`` O-A input buffers with FP32 ``[groups, width / 128, pad4(rows)]``
    scales, or with ``mxfp8`` swizzled UE8M0 ``[groups * pad128(rows) * width / 32]`` ones; per
    call while the stream captures (the graph pool owns them)."""
    data_shape = (groups, rows, width)
    if mxfp8:
        scale_shape, scale_dtype = (groups * pad_up(rows, 128) * width // 32,), torch.uint8
    else:
        scale_shape, scale_dtype = (groups, width // 128, (rows + 3) // 4 * 4), torch.float32
    if torch.cuda.is_current_stream_capturing():
        return (
            torch.empty(data_shape, dtype=torch.float8_e4m3fn, device=device),
            torch.empty(scale_shape, dtype=scale_dtype, device=device),
        )
    data_size, scale_size = groups * rows * width, torch.Size(scale_shape).numel()
    key = (device.index, torch.cuda.current_stream(device).cuda_stream, mxfp8)
    data, scale = _O_A_INPUT_WORKSPACES.get(key, (None, None))
    if data is None or data.numel() < data_size or scale.numel() < scale_size:
        from tensorrt_llm._torch.memory_buffer_utils import release_guard

        with release_guard():
            _O_A_INPUT_WORKSPACES.pop(key, None)
            del data, scale
        data = torch.empty(data_size, dtype=torch.float8_e4m3fn, device=device)
        scale = torch.empty(scale_size, dtype=scale_dtype, device=device)
        _O_A_INPUT_WORKSPACES[key] = (data, scale)
    return data[:data_size].view(data_shape), scale[:scale_size].view(scale_shape)


def release_o_a_input_workspaces(
    device_index: int | None = None, *, stream_handle: int | None = None
) -> None:
    """Release cached CSA2 O-A input workspaces for a device/stream or all entries.

    Args:
        device_index: CUDA device index to filter by, or ``None`` for all devices.
        stream_handle: Optional raw CUDA stream handle to filter by.
    """
    from tensorrt_llm._torch.memory_buffer_utils import release_guard

    with release_guard():
        if device_index is None and stream_handle is None:
            _O_A_INPUT_WORKSPACES.clear()
            return
        for key in list(_O_A_INPUT_WORKSPACES):
            if (device_index is None or key[0] == device_index) and (
                stream_handle is None or key[1] == stream_handle
            ):
                _O_A_INPUT_WORKSPACES.pop(key, None)


_NAN_ROWS: dict[tuple[int, int], torch.Tensor] = {}


def _unwritten_rows(device: torch.device, rows: int, columns: int) -> torch.Tensor:
    """BF16 ``[rows, columns]`` standing in for a tensor nothing writes or reads: one NaN row
    broadcast to every row."""
    key = (device.index, columns)
    row = _NAN_ROWS.get(key)
    if row is None:
        row = _NAN_ROWS[key] = torch.full(
            (1, columns), float("nan"), dtype=torch.bfloat16, device=device
        )
    return row.expand(rows, columns)


@dataclass
class _FP8Query:
    """Decode Q requested as RoPE'd unit-scale E4M3, plus its amax word for staging (``applied`` once made)."""

    positions: torch.Tensor
    quant_q: torch.Tensor
    word: torch.Tensor | None
    padded_rows: int = 0
    applied: bool = False


@dataclass
class MhcPrefillInput:
    """Transfer ownership of the deferred mHC values and swizzled scales to QKV-A."""

    pair: tuple[torch.Tensor, torch.Tensor] | None

    def take(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Consume this pair once. The decoder and attention frames retain only the empty holder."""
        from .projection import finalize_mhc_prefill_mxfp8_

        pair, self.pair = self.pair, None
        assert pair is not None
        finalize_mhc_prefill_mxfp8_(*pair)
        return pair


class DeepseekV41Attention(nn.Module):
    """Attention component with explicit CED and paged-cache inputs.

    The model supplies packed query positions, cache mappings, and RoPE
    parameters (plain SWA versus compressed YaRN). Decoder global projection
    can consume encoder states independently of the decoder's query/SWA rows.
    Native MXFP8 projections preserve checkpoint FP8 values and block scales.
    BF16 projections remain the default; cache quantization is independent.
    """

    backend: CSA2TrtllmAttention

    def __init__(
        self,
        layout: CSA2Layout,
        layer_idx: int,
        pos_embd_params: PositionalEmbeddingParams,
        hidden_size: int = 5120,
        num_heads: int = 64,
        head_dim: int = 512,
        rope_head_dim: int = 64,
        q_lora_rank: int = 1280,
        o_lora_rank: int = 1024,
        num_groups: int = 8,
        index_heads: int = 32,
        index_head_dim: int = 128,
        eps: float = 1e-20,
        mapping: Mapping | None = None,
        compute_backend: str = "auto",
        sparse_params: CSA2Params | None = None,
        projection_quantization: Literal["bf16", "mxfp8"] = "bf16",
        kv_cache_dtype: str = "auto",
        aux_stream: torch.cuda.Stream | None = None,
        allreduce_strategy: AllReduceStrategy = AllReduceStrategy.AUTO,
        use_cute_dsl_blockscaling_bmm: bool = False,
        use_cute_dsl_bf16_bmm: bool = False,
    ) -> None:
        super().__init__()
        if num_heads % num_groups or head_dim <= rope_head_dim:
            raise ValueError("Invalid CSA2 head/group geometry")
        mapping = mapping or Mapping()
        if mapping.has_pp() or mapping.cp_size != 1:
            raise ValueError(
                "CSA2 source state requires colocated layers; PP/CP transfer is not implemented"
            )
        if mapping.enable_attention_dp:
            # Match Attention's local projection mapping: every rank holds all
            # heads, so only the TP fields of this local mapping are meaningful
            # (pp_size only satisfies the world-size product). The model/cache
            # keep their original TP group for MoE and independent request state.
            mapping = Mapping(
                world_size=mapping.world_size,
                rank=mapping.rank,
                gpus_per_node=mapping.gpus_per_node,
                tp_size=1,
                pp_size=mapping.world_size,
                enable_attention_dp=True,
            )
        if num_heads % mapping.tp_size or num_groups % mapping.tp_size:
            raise ValueError("CSA2 heads and output groups must be divisible by TP size")
        if projection_quantization not in ("bf16", "mxfp8"):
            raise ValueError("CSA2 projection quantization must be bf16 or mxfp8")
        if sparse_params is not None and sparse_params.layout != layout:
            raise ValueError("CSA2 module and sparse parameters must use the same layout")
        sparse_params = sparse_params or CSA2Params(layout=layout, compute_backend=compute_backend)
        self.projection_quantization = projection_quantization
        self.use_cute_dsl_blockscaling_bmm = use_cute_dsl_blockscaling_bmm
        self.use_cute_dsl_bf16_bmm = use_cute_dsl_bf16_bmm
        self.dtype = torch.bfloat16
        self.aux_stream = aux_stream
        self._prepare_start = torch.cuda.Event() if aux_stream is not None else None
        self._prepare_done = torch.cuda.Event() if aux_stream is not None else None
        self._weights_done = torch.cuda.Event() if aux_stream is not None else None
        self._descriptors_done = torch.cuda.Event() if aux_stream is not None else None
        self._query_done = torch.cuda.Event() if aux_stream is not None else None
        self._touch_done = torch.cuda.Event() if aux_stream is not None else None
        self._qkv_done = torch.cuda.Event() if aux_stream is not None else None
        self._rows_done = torch.cuda.Event() if aux_stream is not None else None
        self._selection_start = torch.cuda.Event() if aux_stream is not None else None
        self._touch_sink = None
        # The caller's all-reduce parameters for O-B's TP reduction, set for one forward.
        self.o_b_all_reduce_params = None
        self._prefetch_events = None
        self._overlap_query_kv = True
        self._fuse_index_q = sparse_params.fuse_index_q
        if sparse_params.fuse_packed_output_rope and pos_embd_params.is_neox:
            raise ValueError("CSA2 packed output RoPE requires interleaved rotary channels")
        quant_config = None
        self._o_a_flashinfer = False
        if projection_quantization == "mxfp8":
            if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
                (10, 0),
                (10, 3),
                (10, 7),
                (12, 0),
            ):
                raise ValueError(
                    "CSA2 native MXFP8 projections require SM100/SM103/SM107/SM120; "
                    "SM121 has no FP8 block-scale BMM for the output projection"
                )
            if not hasattr(torch.ops.trtllm, "mxfp8_mxfp8_gemm"):
                raise RuntimeError("CSA2 native MXFP8 GEMM is not compiled")
            quant_config = QuantConfig(quant_algo=QuantAlgo.MXFP8)
            self._o_a_flashinfer = mxfp8_gemm_backend_override() == "flashinfer"
        if self._fuse_index_q and (
            projection_quantization != "mxfp8"
            or index_head_dim != 128
            or rope_head_dim != 64
            or pos_embd_params.is_neox
            or q_lora_rank % 128
        ):
            raise ValueError(
                "Fused CSA2 index Q requires native MXFP8, 128-aligned Q rank and interleaved 128D/64D RoPE"
            )
        self.mapping = mapping
        self.num_groups = num_groups
        self.layer = layout.layer(layer_idx)
        if self.layer.consumes_candidates:
            from .indexer import candidate_consumer_requirement

            missing = candidate_consumer_requirement(
                index_heads, index_head_dim, layout.candidate_block_size
            )
            if missing is not None:
                raise ValueError(
                    f"CSA2 layer {layer_idx} reindexes the candidates of layer "
                    f"{self.layer.candidate_source} (candidate_source_layer_id) with DeepGEMM "
                    f"sparse MQA logits, which need {missing}"
                )
        self.num_heads_tp = num_heads // mapping.tp_size
        self.qk_head_dim = self.v_head_dim = head_dim
        self.qk_rope_head_dim = rope_head_dim
        self.qk_nope_head_dim = head_dim - rope_head_dim
        self.n_local_groups = num_groups // mapping.tp_size
        self.o_lora_rank = o_lora_rank
        self.eps = eps
        from tensorrt_llm._torch.attention.backends.utils import create_attention

        self.layout = layout
        self.backend = create_attention(
            "TRTLLM",
            layer_idx,
            self.num_heads_tp,
            head_dim,
            num_kv_heads=1,
            sparse_params=sparse_params,
            # The raw dtype selects persistent SWA separately from compute staging.
            kv_cache_dtype=kv_cache_dtype,
        )
        from .backend import CSA2FlashInfer, CSA2FlashMLA
        from .prims_ts import CSA2PrimsTS

        helpers = {
            "prims_ts": CSA2PrimsTS,
            "flash_mla": CSA2FlashMLA,
            "flashinfer": CSA2FlashInfer,
        }
        helper = helpers.get(self.backend.compute_backend)
        self._compute_helper = None if helper is None else helper(self.backend)
        self.index_heads = index_heads
        self.index_head_dim = index_head_dim
        # Opt in to cutedsl_splitk on SM100/SM103 only when explicitly enabled via
        # CSA2SparseAttentionConfig.enable_mxfp8_splitk (default False). wq_a and wkv share
        # allowed backends so fused QKV-A decode remains eligible; FORCE_DETERMINISTIC=1
        # still disables Split-K at runtime via is_force_deterministic() / mxfp8_splitk_allowed().
        enable_splitk = bool(sparse_params is not None and sparse_params.enable_mxfp8_splitk)
        splitk_backends = (
            [*MXFP8_DEFAULT_BACKENDS, "cutedsl_splitk"]
            if projection_quantization == "mxfp8" and enable_splitk and is_blackwell_datacenter()
            else None
        )
        if enable_splitk and splitk_backends is None:
            global _WARNED_SPLITK_INACTIVE
            if not _WARNED_SPLITK_INACTIVE:
                _WARNED_SPLITK_INACTIVE = True
                logger.warning(
                    "[CSA2] enable_mxfp8_splitk=True has no effect on projection_quantization=%s "
                    "or non-SM100/SM103 hardware (requires MXFP8 projections and SM100/SM103).",
                    projection_quantization,
                )
        self.wq_a = Linear(
            hidden_size,
            q_lora_rank,
            bias=False,
            dtype=torch.bfloat16,
            quant_config=quant_config,
            mxfp8_allowed_backends=splitk_backends,
        )
        self.wq_b = Linear(
            q_lora_rank,
            num_heads * head_dim,
            bias=False,
            dtype=torch.bfloat16,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            quant_config=quant_config,
        )
        self._qb_default_backends = self.wq_b.mxfp8_allowed_backends
        self.wkv = Linear(
            hidden_size,
            head_dim,
            bias=False,
            dtype=torch.bfloat16,
            quant_config=quant_config,
            mxfp8_allowed_backends=splitk_backends,
        )
        self.q_norm = RMSNorm(hidden_size=q_lora_rank, eps=eps, dtype=torch.bfloat16)
        self.kv_norm = RMSNorm(hidden_size=head_dim, eps=eps, dtype=torch.bfloat16)
        self.register_buffer("_fused_qkv_weight", None, persistent=False)
        self.register_buffer("_fused_qkv_scale", None, persistent=False)
        self._fuse_qkv_projection = True
        self._fuse_prefill_projection = True
        self._fuse_q_norm_quant = True
        self._fuse_q_rope_projection = True
        # A context-only batch run by PrimTS or the fused context kernel projects Q to
        # unit-scale E4M3 only.
        self._unit_scale_context_query = True
        # The fused context Q projection hands the index-Q projection its MXFP8 latent.
        self._mxfp8_query_latent = True
        # From this many decode tokens of FP8 staging backends the Q-B GEMM writes RoPE'd
        # unit-scale FP8 Q (and its amax for staging) directly; staging and the fused decode
        # kernel then never read or quantize BF16 Q.
        self._fp8_q_projection = True
        self._fp8_q_min_tokens = 32
        self._fp8_q_word = None
        # Steps of at most SMALL_M_ROWS rows run the Q-B and index-Q projections on the small-M
        # warp-MMA kernel, and the grouped O-A projection as a split-K kernel on the BF16
        # attention output that streams the weight across all SMs.
        self._small_m_projection = True
        # Such decode-graph steps also project Q-A and KV with one small-M GEMM over the fused
        # weight, on the BF16 rows instead of their MXFP8 quantization, and an SWA or Reuse
        # layer's small-M Q-B then folds q_norm in.
        self._lowm_qkv_projection = True
        # The block-128 O-A of the fused context kernel's E4M3 output quantizes O-B's MXFP8
        # input in its epilogue.
        self._fuse_o_a_mxfp8 = True
        self.attn_sink = nn.Parameter(torch.zeros(self.num_heads_tp, dtype=torch.float32))
        # Use V4's grouped O-LoRA projection and inverse-RoPE implementation.
        self.o_a_proj = nn.Parameter(
            torch.empty(
                self.n_local_groups,
                o_lora_rank,
                num_heads * head_dim // num_groups,
                dtype=torch.float8_e4m3fn if quant_config is not None else torch.bfloat16,
            ),
            requires_grad=False,
        )
        self._o_a_fp8_block128 = False
        self.o_a_proj_dequant = None
        self.register_buffer("o_a_proj_scale", None)
        # O-A's UE8M0 scales per 1x32 for MXFP8 GEMMs: power-of-two 128-block scales repeated, or
        # the stored 32-block scales themselves.
        self.register_buffer("_o_a_mxfp8_scale", None, persistent=False)
        # The stored 32-block scales as linear [groups * rank, depth / 32] codes for the small-M
        # GEMM, where the MXFP8 O-A paths take the stored weights (SM103).
        self.register_buffer("_o_a_lowm_scale", None, persistent=False)
        self.register_buffer("_fp8_alpha", torch.ones(1, dtype=torch.float32), persistent=False)
        o_b_backends = splitk_backends
        if (
            projection_quantization == "mxfp8"
            and mapping.tp_size == 1
            and hidden_size == 5120
            and num_groups * o_lora_rank == 8192
        ):
            sm = get_sm_version()
            if sm == 103:
                o_b_backends = [*(splitk_backends or MXFP8_DEFAULT_BACKENDS), "cutedsl_sm103_ob"]
            elif sm == 107:
                o_b_backends = [*MXFP8_DEFAULT_BACKENDS, "cutedsl_sm107"]
        self.o_b_proj = Linear(
            num_groups * o_lora_rank,
            hidden_size,
            bias=False,
            dtype=torch.bfloat16,
            mapping=mapping,
            tensor_parallel_mode=TensorParallelMode.ROW,
            quant_config=quant_config,
            allreduce_strategy=allreduce_strategy,
            mxfp8_allowed_backends=o_b_backends,
        )
        self.rotary_emb = RotaryEmbedding(
            pos_embd_params.rope, head_dim=rope_head_dim, is_neox=pos_embd_params.is_neox
        )
        self.inverse_rotary_emb = RotaryEmbedding(
            pos_embd_params.rope,
            head_dim=rope_head_dim,
            is_neox=pos_embd_params.is_neox,
            inverse=True,
        )
        self.compressor = None
        if self.layer.mode == CSA2Mode.FULL:
            self.compressor = CSA2Compressor(hidden_size, head_dim, self.layer.compress_ratio, eps)
            self.index_wk = nn.Linear(head_dim, index_head_dim, bias=False, dtype=torch.bfloat16)
            self.index_k_norm = RMSNorm(hidden_size=index_head_dim, eps=eps, dtype=torch.bfloat16)
        if self.layer.mode in (CSA2Mode.FULL, CSA2Mode.REINDEX):
            self.index_wq_b = Linear(
                q_lora_rank,
                index_heads * index_head_dim,
                bias=False,
                dtype=torch.bfloat16,
                quant_config=quant_config,
            )
            self.index_weights_proj = nn.Linear(
                hidden_size, index_heads, bias=False, dtype=torch.bfloat16
            )
            self._index_weight_scale = index_head_dim**-0.5 * index_heads**-0.5
            # Candidate consumers' sparse MQA logits read BF16 head weights.
            self._index_weight_dtype = (
                torch.bfloat16 if self.layer.consumes_candidates else torch.float32
            )

    @classmethod
    def from_hf_config(
        cls,
        config: PretrainedConfig,
        layer_idx: int,
        mapping: Mapping | None = None,
        *,
        sparse_params: CSA2Params | None = None,
        projection_quantization: Literal["bf16", "mxfp8"] = "bf16",
        kv_cache_dtype: str = "auto",
        aux_stream: torch.cuda.Stream | None = None,
        allreduce_strategy: AllReduceStrategy = AllReduceStrategy.AUTO,
    ) -> DeepseekV41Attention:
        """Construct an attention component from the published text configuration.

        The CED model owns layer execution and passes its text_config here;
        this does not register the incomplete multimodal model with AutoModel.
        """
        layout = CSA2Layout.from_hf_config(config)
        rope = RopeParams.from_config(config)
        if layout.layer(layer_idx).compress_ratio:
            rope.theta = config.compress_rope_theta
            rope.scale_type = RotaryScalingType.yarn
            rope.mscale = 0.0
            rope.mscale_all_dim = 0.0
        else:
            rope.theta = config.rope_theta
            rope.scale_type = RotaryScalingType.none
            rope.scale = 1.0
        positional = PositionalEmbeddingParams(
            type=PositionEmbeddingType.rope_gptj,
            rope=rope,
            is_neox=False,
        )
        return cls(
            layout,
            layer_idx,
            positional,
            config.hidden_size,
            config.num_attention_heads,
            config.head_dim,
            config.qk_rope_head_dim,
            config.q_lora_rank,
            config.o_lora_rank,
            config.o_groups,
            config.index_n_heads,
            config.index_head_dim,
            config.rms_norm_eps,
            mapping=mapping,
            sparse_params=sparse_params,
            projection_quantization=projection_quantization,
            kv_cache_dtype=kv_cache_dtype,
            aux_stream=aux_stream,
            allreduce_strategy=allreduce_strategy,
        )

    def load_hf_weights(self, weights: dict[str, torch.Tensor], prefix: str = "") -> None:
        """Load one HF attention with validated FP8 scales and global TP shapes."""
        from .weights import load_attention_weights

        load_attention_weights(
            self,
            weights,
            prefix,
            self.num_groups,
            self.o_lora_rank,
            self.mapping.tp_size,
            self.mapping.tp_rank,
        )
        can_fuse_qkv = (
            self.projection_quantization == "mxfp8"
            and hasattr(self, "wq_a")
            and hasattr(self, "wkv")
            and self.wq_a.weight.shape[0] % 128 == 0
            and self.wkv.weight.shape[0] % 128 == 0
        )
        if can_fuse_qkv:
            existing_w = getattr(self, "_fused_qkv_weight", None)
            existing_s = getattr(self, "_fused_qkv_scale", None)
            expected_w_shape = (
                self.wq_a.weight.shape[0] + self.wkv.weight.shape[0],
                self.wq_a.weight.shape[1],
            )
            expected_s_shape = (
                self.wq_a.weight_scale.shape[0] + self.wkv.weight_scale.shape[0],
                *self.wq_a.weight_scale.shape[1:],
            )
            # On reload, wq_a and wkv are already row views into the fused buffers so
            # load_attention_weights copied the new bytes in place; preserve storage for CUDA graphs.
            if not (
                existing_w is not None
                and existing_s is not None
                and existing_w.shape == expected_w_shape
                and existing_s.shape == expected_s_shape
                and existing_w.dtype == self.wq_a.weight.dtype
                and existing_s.dtype == self.wq_a.weight_scale.dtype
                and existing_w.device == self.wq_a.weight.device
                and existing_s.device == self.wq_a.weight_scale.device
                and self.wq_a.weight.data.untyped_storage().data_ptr()
                == existing_w.untyped_storage().data_ptr()
                and self.wkv.weight.data.untyped_storage().data_ptr()
                == existing_w.untyped_storage().data_ptr()
                and self.wq_a.weight_scale.data.untyped_storage().data_ptr()
                == existing_s.untyped_storage().data_ptr()
                and self.wkv.weight_scale.data.untyped_storage().data_ptr()
                == existing_s.untyped_storage().data_ptr()
            ):
                # Each projection ends at a complete 128-row scale tile, so both become views of the
                # fused copy instead of keeping their own storage.
                weight = torch.cat((self.wq_a.weight, self.wkv.weight))
                scale = torch.cat((self.wq_a.weight_scale, self.wkv.weight_scale))
                rows, scale_rows = self.wq_a.weight.shape[0], self.wq_a.weight_scale.shape[0]
                self.wq_a.weight.data, self.wkv.weight.data = weight[:rows], weight[rows:]
                self.wq_a.weight_scale.data = scale[:scale_rows]
                self.wkv.weight_scale.data = scale[scale_rows:]
                self._fused_qkv_weight, self._fused_qkv_scale = weight, scale
        else:
            self._fused_qkv_weight = self._fused_qkv_scale = None

        new_o_a_mxfp8 = None
        if getattr(self, "_o_a_fp8_block128", False) and is_sm_100f():
            from .projection import mxfp8_weight_scale

            new_o_a_mxfp8 = mxfp8_weight_scale(self.o_a_proj_scale)
        elif (
            get_sm_version() == 103
            and self.projection_quantization == "mxfp8"
            and self.o_a_proj_scale is not None
            and self.o_a_proj_scale.dtype == torch.uint8
        ):
            # SM103 runs the stored 32-block O-A on the MXFP8 O-A paths: its swizzled UE8M0 scales
            # feed the grouped MXFP8 GEMM as they are, their linear codes the small-M GEMM.
            groups, rank, depth = self.o_a_proj.shape
            new_o_a_mxfp8 = self.o_a_proj_scale.reshape(groups, -1)
            codes = torch.cat(
                [unswizzle_sf(s, rank, depth, 32)[:rank, : depth // 32] for s in new_o_a_mxfp8]
            )
            if self._o_a_lowm_scale is not None and self._o_a_lowm_scale.shape == codes.shape:
                self._o_a_lowm_scale.copy_(codes)
            else:
                self._o_a_lowm_scale = codes.contiguous()
        existing_o_a_mxfp8 = getattr(self, "_o_a_mxfp8_scale", None)
        if (
            existing_o_a_mxfp8 is not None
            and new_o_a_mxfp8 is not None
            and existing_o_a_mxfp8.shape == new_o_a_mxfp8.shape
            and existing_o_a_mxfp8.dtype == new_o_a_mxfp8.dtype
            and existing_o_a_mxfp8.device == new_o_a_mxfp8.device
        ):
            existing_o_a_mxfp8.copy_(new_o_a_mxfp8)
        else:
            self._o_a_mxfp8_scale = new_o_a_mxfp8

    @property
    def takes_mxfp8_input(self) -> bool:
        """Whether this decode-graph forward projects the query and SWA rows with one fused MXFP8
        GEMM, whose quantized input the caller may supply (``forward(hidden_states_mxfp8=...)``);
        prefill checks its own eligibility."""
        return (
            _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.get()
            and self._fused_qkv_weight is not None
            and self._fuse_qkv_projection
            and self.wq_a.quant_method.tune_mxfp8_backends
            and self.wq_b.quant_method.tune_mxfp8_backends
            and self.wkv.quant_method.tune_mxfp8_backends
            and self.wq_a.mxfp8_allowed_backends == self.wkv.mxfp8_allowed_backends
        )

    def _can_fuse_prefill_weights(self) -> bool:
        return (
            getattr(self, "_fused_qkv_weight", None) is not None
            and self._fuse_prefill_projection
            and all(
                isinstance(linear.quant_method, MXFP8LinearMethod)
                and linear.quant_method.use_cutlass
                and linear.quant_method.backend in ("trtllm", "auto")
                for linear in (self.wq_a, self.wq_b, self.wkv)
            )
        )

    def _can_fuse_prefill_step(self, hidden_states: torch.Tensor) -> bool:
        return (
            hidden_states.shape[0] > 0
            and hidden_states.dtype == torch.bfloat16
            and not is_torch_compiling()
            and not _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.get()
            and not _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.get()
        )

    def _can_fuse_prefill_projection(self, hidden_states: torch.Tensor) -> bool:
        return self._can_fuse_prefill_weights() and self._can_fuse_prefill_step(hidden_states)

    def takes_mxfp8_prefill_input(self, residual: torch.Tensor) -> bool:
        """Whether the context QKV-A projection can use the MXFP8 output of the mHC boundary."""
        return (
            residual.shape[1:] == (4, 5120)
            and uses_cute_dsl_mxfp8_quantization(residual.shape[0])
            and is_sm103_device(residual.device)
            and self._can_fuse_prefill_projection(residual[:, 0])
        )

    def _supports_fused_query_rope(self) -> bool:
        from .backend import CSA2TrtllmAttention

        backend = self.backend
        return (
            isinstance(backend, CSA2TrtllmAttention)
            and self._fuse_q_rope_projection
            and self.qk_head_dim == 512
            and self.qk_rope_head_dim == 64
            and not self.rotary_emb.is_neox
            and self.wq_a.weight is not None
            and self.wq_a.weight.shape[0] % 128 == 0
            and self.wq_a.weight.shape[0] <= 8192
            and self._fuse_q_norm_quant
            # Native FP8 staging rescales the unit-scale E4M3 Q; PrimTS reads it as is.
            and (self._compute.reads_e4m3_query or backend.native_fp8)
            and isinstance(backend.sparse_params, CSA2Params)
            and not backend.sparse_params.use_packed_sparse_attention
            and self._can_fuse_prefill_weights()
            and is_sm_100f()
        )

    def prewarm_decode_kernels(self, max_num_tokens: int, verify_batches: bool) -> int:
        """Compile the fused query RoPE, FP8 fixup, and grouped MXFP8 O-A kernels before serving."""
        compiled = 0
        if (
            max_num_tokens >= 1024
            and self._supports_fused_query_rope()
            and self.wq_b.weight is not None
            and self.wq_b.weight.is_cuda
        ):
            from .query_projection import prewarm_query_gemm_rope

            compiled += prewarm_query_gemm_rope(
                self.wq_b.weight.device,
                quantize=True,
                fixup=self.backend.native_fp8 or self.backend.fused_context,
            )
        o_a_scale = getattr(self, "_o_a_mxfp8_scale", None)
        if (
            max_num_tokens > 0
            and (self._o_a_fp8_block128 or self._o_a_lowm_scale is not None)
            and o_a_scale is not None
            and self.o_a_proj is not None
            and self.o_a_proj.is_cuda
            and self.qk_nope_head_dim == 448
            and self.qk_rope_head_dim == 64
            and not self.inverse_rotary_emb.is_neox
        ):
            from .projection import prewarm_grouped_output_mxfp8

            compiled += prewarm_grouped_output_mxfp8(
                self.o_a_proj,
                o_a_scale,
                self._fp8_alpha,
                quantize_output=self._o_b_quantizes_mxfp8(),
                max_rows=max_num_tokens,
            )
        return compiled

    def _project_query_and_swa(
        self,
        hidden_states: torch.Tensor,
        *,
        decode_only: bool,
        query_stream: torch.cuda.Stream | None = None,
        late_stream: torch.cuda.Stream | None = None,
        fp8_query: _FP8Query | None = None,
        prequantized: MxFp8QuantizedTensor | MhcPrefillInput | None = None,
        swa_ready: torch.cuda.Event | None = None,
        smem_carveout: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``(qr, q, swa)``; ``swa_ready`` is recorded right after a small decode step's Q-A + KV
        projection (``_lowm_projects_qkv``); ``smem_carveout``: of the small-M GEMMs."""
        if not decode_only and self._can_fuse_prefill_projection(hidden_states):
            return self._project_prefill_query_and_swa(hidden_states, prequantized=prequantized)
        if (
            decode_only
            and hidden_states.dtype == torch.bfloat16
            and self._lowm_projects_qkv(hidden_states.shape[0])
        ):
            from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_linear

            # The small-M kernel reads the whole fused weight before it waits on the step's
            # hidden states, so the weight stream overlaps the kernels producing them.
            latent, swa = mxfp8_lowm_linear(
                hidden_states.contiguous(),
                self._fused_qkv_weight,
                self._fused_qkv_scale,
                split_n=self.wq_a.weight.shape[0],
                scale_swizzled=True,
                n_tiles=_lowm_tiles(self._fused_qkv_weight.shape[0], hidden_states.shape[0]),
                mma_options=_lowm_query_mma_options(self._fused_qkv_weight, hidden_states.shape[0]),
                smem_carveout=smem_carveout,
            )
            if swa_ready is not None:
                swa_ready.record()
            return self._project_decode_query(
                latent,
                swa,
                query_stream,
                late_stream=late_stream,
                fp8_query=fp8_query,
                smem_carveout=smem_carveout,
            )
        fused = decode_only and hidden_states.shape[0] > 0 and self.takes_mxfp8_input
        if not fused:
            qr = self.q_norm(self.wq_a(hidden_states))
            if late_stream is not None:
                late_stream.wait_stream(torch.cuda.current_stream(hidden_states.device))
                qr.record_stream(late_stream)
            with torch.cuda.stream(late_stream):
                q = self.wq_b(qr)
            return qr, q, None

        from tensorrt_llm._torch.custom_ops.torch_custom_ops import mxfp8_quantize_gemm_autotuned

        from .projection import projection_backends

        backends = projection_backends(hidden_states.shape[0], self.wq_a.mxfp8_allowed_backends)
        width = hidden_states.shape[1]
        if isinstance(prequantized, MxFp8QuantizedTensor):
            combined = mxfp8_quantize_gemm_autotuned(
                hidden_states.contiguous(),
                self._fused_qkv_weight,
                self._fused_qkv_scale,
                torch.bfloat16,
                backends,
                quantized=(prequantized.fp8_tensor, prequantized.scaling_factor),
            )
        elif width % 128 == 0 and width <= 8192:
            from .projection import mxfp8_quantize_rows, mxfp8_query_gemm

            # The row quantizer beats the native one at every step size. A small step's QKV-A
            # GEMM is latency bound: its weights head for L2 while the hidden states are quantized.
            weights = (self._fused_qkv_weight, self._fused_qkv_scale)
            quantized, scales = mxfp8_quantize_rows(
                hidden_states.contiguous(),
                prefetch=weights if self._small_m(hidden_states.shape[0]) else (),
            )
            combined = mxfp8_query_gemm(quantized, scales, *weights, allowed_backends=backends)
        else:
            combined = mxfp8_quantize_gemm_autotuned(
                hidden_states.contiguous(),
                self._fused_qkv_weight,
                self._fused_qkv_scale,
                torch.bfloat16,
                backends,
            )
        rank = self.wq_a.weight.shape[0]
        return self._project_decode_query(
            combined[:, :rank],
            combined[:, rank:],
            query_stream,
            late_stream=late_stream,
            fp8_query=fp8_query,
            smem_carveout=smem_carveout,
        )

    def _project_decode_query(
        self,
        latent: torch.Tensor,
        swa: torch.Tensor,
        query_stream: torch.cuda.Stream | None,
        *,
        late_stream: torch.cuda.Stream | None,
        fp8_query: _FP8Query | None,
        smem_carveout: int = 0,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        """``(qr, q, swa)`` of a decode step from its Q-A latent, on ``query_stream`` if given."""
        from .query_projection import fp8_query_single_tile_row

        if (
            query_stream is not None
            and fp8_query is not None
            and fp8_query_single_tile_row(latent.shape[0])
        ):
            # The FP8 Q-B GEMM of such a step leaves SMs to the KV-cache write and staging, so
            # only Q-B moves beside them: the norm stays on the QKV-A stream and starts as
            # QKV-A ends.
            late_stream, query_stream = query_stream, None
        if query_stream is not None:
            query_stream.wait_stream(torch.cuda.current_stream(latent.device))
            latent.record_stream(query_stream)
            if fp8_query is not None:
                fp8_query.quant_q.record_stream(query_stream)
        with torch.cuda.stream(query_stream):
            qr, q = self._project_query_latent(
                latent,
                tune=_FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.get(),
                late_stream=late_stream,
                fp8_query=fp8_query,
                smem_carveout=smem_carveout,
            )
        return qr, q, swa

    def takes_mxfp8_input_for(self, rows: int) -> bool:
        """:attr:`takes_mxfp8_input` for a forward of ``rows`` rows: not when the small-M Q-A + KV
        projection reads the BF16 rows instead."""
        return self.takes_mxfp8_input and not self._lowm_projects_qkv(rows)

    def _lowm_projects_qkv(self, rows: int) -> bool:
        """Whether a decode-graph small step projects Q-A and KV of ``rows`` BF16 rows with one
        small-M warp-MMA GEMM over the fused weight."""
        from tensorrt_llm._torch.modules.low_m_gemm import lowm_fp8_mma_fits

        return (
            self._lowm_qkv_projection
            and self._fused_qkv_weight is not None
            and self._fused_qkv_scale.dim() == 1
            and _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.get()
            and self._small_m(rows)
            and lowm_fp8_mma_fits(rows, *self._fused_qkv_weight.shape)
        )

    def _small_m(self, rows: int) -> bool:
        from .projection import SMALL_M_ROWS

        return getattr(self, "_small_m_projection", False) and 0 < rows <= SMALL_M_ROWS

    def _lowm_projects(self, linear: Linear, rows: int) -> bool:
        """Whether a decode-graph small step projects ``rows`` BF16 rows through ``linear`` on
        the small-M warp-MMA kernel, which reads the MXFP8 weights and their swizzled scales."""
        from tensorrt_llm._torch.modules.low_m_gemm import lowm_fp8_mma_fits

        from .projection import LOWM_MAX_WEIGHT_BYTES

        method = linear.quant_method
        return (
            _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.get()
            and self._small_m(rows)
            and isinstance(method, MXFP8LinearMethod)
            and method.use_cutlass
            and linear.bias is None
            and linear.weight_scale.dim() == 1
            and linear.weight.numel() <= LOWM_MAX_WEIGHT_BYTES
            and lowm_fp8_mma_fits(rows, *linear.weight.shape)
        )

    def _project_prefill_query_and_swa(
        self,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        quant_q: torch.Tensor | None = None,
        q_out: torch.Tensor | None = None,
        fp8_only: bool = False,
        latent_mxfp8: bool = False,
        swa_publish_target: tuple[torch.Tensor, torch.Tensor] | None = None,
        swa_published_flag: list[bool] | None = None,
        prequantized: MxFp8QuantizedTensor | MhcPrefillInput | None = None,
    ) -> tuple[
        torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor | None, torch.Tensor
    ]:
        """Return ``(qr, q, swa)``; with ``fp8_only`` Q lands only in ``quant_q`` and ``q`` is None.

        QKV-A consumes a single-use mHC pair. Otherwise it quantizes the BF16 input.

        With ``positions``, the Q-B GEMM applies RoPE and writes the BF16 Q into ``q_out``
        (allocated when None) plus its unit-scale E4M3 into ``quant_q`` when given. With
        ``latent_mxfp8`` (and the fused norm), ``qr`` is the normalized latent's MXFP8
        values and scales, as the index-Q projection consumes it, instead of BF16. When
        ``swa_publish_target`` is supplied on SM103, Q-Norm+MXFP8 and SWA K-Norm+RoPE+FP8
        scatter run in a single fused launch and ``swa_published_flag[0]`` is set to True.
        """
        from .projection import (
            dense_or_native_mxfp8_gemm,
            fused_qnorm_mxfp8_swa_scatter,
            native_mxfp8_gemm,
            rms_norm_mxfp8,
        )

        if isinstance(prequantized, MhcPrefillInput):
            quantized, scales = prequantized.take()
        else:
            quantized, scales = mxfp8_quantize_activation(hidden_states.contiguous())
        combined = native_mxfp8_gemm(
            self.wq_a,
            quantized,
            scales,
            weight=self._fused_qkv_weight,
            weight_scale=self._fused_qkv_scale,
        )
        del quantized, scales
        rank = self.wq_a.weight.shape[0]
        latent, swa = combined[:, :rank], combined[:, rank:]
        if self._fuse_q_norm_quant and rank % 128 == 0 and rank <= 8192:
            fused_res = None
            if (
                swa_publish_target is not None
                and latent_mxfp8
                and positions is not None
                and not self.rotary_emb.is_neox
                and rank == 1280
                and combined.shape[1] == 1792
            ):
                swa_pool_t, swa_slots_t = swa_publish_target
                fused_res = fused_qnorm_mxfp8_swa_scatter(
                    combined,
                    self.q_norm.weight,
                    self.q_norm.variance_epsilon,
                    self.kv_norm.weight,
                    self.kv_norm.variance_epsilon,
                    positions.reshape(-1).int(),
                    self.rotary_emb.rotary_cos_sin.view(-1, self.qk_rope_head_dim),
                    swa_pool_t,
                    swa_slots_t,
                )
            if fused_res is not None:
                quantized, scales = fused_res
                qr = quantized, scales
                if swa_published_flag is not None:
                    swa_published_flag[0] = True
            else:
                qr, quantized, scales = rms_norm_mxfp8(
                    latent,
                    self.q_norm.weight,
                    self.q_norm.variance_epsilon,
                    normalized=not latent_mxfp8,
                )
                if latent_mxfp8:
                    qr = quantized, scales
            if positions is not None and fp8_only:
                from .query_projection import fp8_query_gemm

                if not fp8_query_gemm(
                    quantized,
                    scales,
                    self.wq_b.weight,
                    self.wq_b.weight_scale,
                    self.wq_b._mxfp8_alpha,
                    positions.reshape(-1),
                    self.rotary_emb.rotary_cos_sin,
                    quant_q,
                ):
                    raise RuntimeError(
                        "CSA2 FP8 context query projection cannot compile in capture"
                    )
                q = None
            elif positions is not None:
                from .query_projection import query_gemm_rope

                q, _ = query_gemm_rope(
                    quantized,
                    scales,
                    self.wq_b.weight,
                    self.wq_b.weight_scale,
                    self.wq_b._mxfp8_alpha,
                    positions.reshape(-1),
                    self.rotary_emb.rotary_cos_sin,
                    quantize=quant_q is not None,
                    quant_q=quant_q,
                    out=q_out,
                )
            else:
                q = dense_or_native_mxfp8_gemm(self.wq_b, quantized, scales)
        else:
            qr = self.q_norm(latent)
            q = self.wq_b(qr)
        return qr, q, swa

    def _project_query_latent(
        self,
        latent: torch.Tensor,
        *,
        tune: bool,
        late_stream: torch.cuda.Stream | None = None,
        fp8_query: _FP8Query | None = None,
        smem_carveout: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``(qr, q)``; ``q`` is None once ``fp8_query`` received the projection."""
        rank = latent.shape[1]
        fused = self._fuse_q_norm_quant and rank % 128 == 0 and rank <= 8192
        # A small step's Q-B runs the small-M kernel on the BF16 rows, which the norm writes alone.
        small_m = fused and fp8_query is None and self._lowm_projects(self.wq_b, latent.shape[0])
        # Only the indexer reads the normalized latent; without it the small-M Q-B kernel
        # normalizes the rows itself.
        norm_in_q_b = (
            small_m
            and self.layer.mode not in (CSA2Mode.FULL, CSA2Mode.REINDEX)
            and latent.is_contiguous()
            and self.q_norm.weight.dtype == torch.bfloat16
        )
        quantized_inputs = None
        if norm_in_q_b:
            qr = None
            inputs = (latent,)
        elif small_m:
            from .projection import rms_norm_mxfp8

            qr, _, _ = rms_norm_mxfp8(
                latent, self.q_norm.weight, self.q_norm.variance_epsilon, quantize=False
            )
            inputs = (qr,)
        elif fused:
            from .projection import rms_norm_mxfp8

            # A small step's Q-B GEMM is latency bound: its weights head for L2 under the norm.
            prefetch = (
                (self.wq_b.weight, self.wq_b.weight_scale)
                if self._small_m(latent.shape[0]) and fp8_query is None
                else ()
            )
            qr, quantized, scales = rms_norm_mxfp8(
                latent, self.q_norm.weight, self.q_norm.variance_epsilon, prefetch=prefetch
            )
            quantized_inputs = inputs = (quantized, scales)
        else:
            qr = self.q_norm(latent)
            inputs = (qr,)
        if late_stream is not None:
            late_stream.wait_stream(torch.cuda.current_stream(latent.device))
            for tensor in inputs:
                tensor.record_stream(late_stream)
            if fp8_query is not None:
                fp8_query.quant_q.record_stream(late_stream)
        with torch.cuda.stream(late_stream):
            if quantized_inputs is not None and fp8_query is not None:
                from .query_projection import fp8_query_gemm

                fp8_query.applied = fp8_query_gemm(
                    *quantized_inputs,
                    self.wq_b.weight,
                    self.wq_b.weight_scale,
                    self.wq_b._mxfp8_alpha,
                    fp8_query.positions,
                    self.rotary_emb.rotary_cos_sin,
                    fp8_query.quant_q,
                    fp8_query.word,
                    output_padded_rows=fp8_query.padded_rows,
                    tune=tune,
                )
            if fp8_query is not None and fp8_query.applied:
                q = None
            elif small_m:
                from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_linear

                q = mxfp8_lowm_linear(
                    latent if norm_in_q_b else qr,
                    self.wq_b.weight,
                    self.wq_b.weight_scale,
                    scale_swizzled=True,
                    rms_norm=(
                        (self.q_norm.weight, self.q_norm.variance_epsilon) if norm_in_q_b else None
                    ),
                    n_tiles=_lowm_tiles(self.wq_b.weight.shape[0], latent.shape[0]),
                    mma_options=_lowm_query_mma_options(self.wq_b.weight, latent.shape[0]),
                    smem_carveout=smem_carveout,
                )
            elif quantized_inputs is not None:
                from .projection import mxfp8_query_gemm, projection_backends

                backends = self.wq_b.mxfp8_allowed_backends
                if backends is self._qb_default_backends:
                    backends = (*backends, "cublaslt")
                q = mxfp8_query_gemm(
                    *quantized_inputs,
                    self.wq_b.weight,
                    self.wq_b.weight_scale,
                    query_b=True,
                    tune=tune,
                    allowed_backends=projection_backends(latent.shape[0], backends),
                )
            else:
                q = self.wq_b(qr)
        return qr, q

    def _fp8_query_request(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, attn_metadata, direct: bool
    ) -> _FP8Query | None:
        """Ask the decode Q projection of an FP8-staging backend for the E4M3 Q that staging, the
        fused decode kernel or PrimTS consumes.

        Staging also takes Q's amax word; the fused decode kernel and PrimTS read the unit-scale
        Q as is, which is what PrimTS's own query quantization makes of the RoPE'd BF16 Q. A
        direct-decode forward reads the BF16 Q before its RoPE instead.
        """
        if not (
            not direct
            and getattr(self, "_fp8_q_projection", False)
            and attn_metadata.num_ctx_tokens == 0
            and hidden_states.shape[0] >= self._fp8_q_min_tokens
            and self.projection_quantization == "mxfp8"
            and self.qk_head_dim == 512
            and self.qk_rope_head_dim == 64
            and not self.rotary_emb.is_neox
            and (
                (
                    self.backend.native_fp8
                    and not self.backend.sparse_params.use_packed_sparse_attention
                )
                or (
                    self._compute.reads_e4m3_query
                    # The projection's E4M3 Q is unit-scale; a Q scale needs the BF16 Q.
                    and q_fp8_scale_exponent() == 0
                )
            )
            and positions.dtype in (torch.int32, torch.int64)
            and positions.is_contiguous()
            and is_sm_100f()
        ):
            return None
        word = None
        if self.backend.native_fp8 and (
            not self.backend.fused_decode
            or self._gen_fmha_decode(hidden_states.shape[0], attn_metadata)
        ):
            word = self._q_amax_word(hidden_states.device)
            if word is None:
                return None
        from tensorrt_llm._torch.modules.mxfp8_swapab import alloc_tma_padded

        quant_q, padded_rows = alloc_tma_padded(
            hidden_states.shape[0],
            self.num_heads_tp * self.qk_head_dim,
            dtype=torch.float8_e4m3fn,
            device=hidden_states.device,
        )
        return _FP8Query(positions.reshape(-1), quant_q, word, padded_rows=padded_rows)

    def _row_transform(self, positions, norm=None) -> RowTransform:
        """Norm and RoPE to apply while cache rows are quantized (interleaved RoPE only)."""
        rope = None
        if not self.rotary_emb.is_neox:
            table = self.rotary_emb.rotary_cos_sin.view(-1, self.qk_rope_head_dim)
            rope = (positions.reshape(-1).int(), table, self.qk_rope_head_dim)
        return RowTransform(norm=norm, rope=rope)

    def _prims_ts_small_step(self, q: torch.Tensor, positions: torch.Tensor, attn_metadata) -> bool:
        """Whether this forward is a PrimTS decode step below the fused FP8 Q projection's size,
        of at most ``_PRIMS_TS_SMALL_STEP_HEADS`` heads per rank.

        Such a step's attention reads only the unit-scale E4M3 Q that
        ``gptj_rope_e4m3_small_m`` writes from the BF16 Q, in place of the RoPE and PrimTS's
        query staging.
        """
        rows = q.shape[0]
        return (
            self._compute.reads_e4m3_query
            and not self.backend.sparse_params.use_packed_sparse_attention
            and attn_metadata.num_ctx_tokens == 0
            and 0 < rows < getattr(self, "_fp8_q_min_tokens", 0)
            and self.num_heads_tp <= _PRIMS_TS_SMALL_STEP_HEADS
            and not self.rotary_emb.is_neox
            and self.qk_rope_head_dim == 64
            and self.qk_head_dim == 512
            and q.dtype == torch.bfloat16
            and q.is_contiguous()
            and positions.dtype in (torch.int32, torch.int64)
            and positions.is_contiguous()
            and is_sm_100f()
        )

    def _rope_query(
        self, q: torch.Tensor, positions: torch.Tensor, amax: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, bool]:
        """RoPE of the attention query; small steps take the PDL kernel.

        That kernel also raises ``amax`` (an int32 word), when given, to the FP32 bits of the
        rotated ``amax(|q|)``. Returns the query and whether ``amax`` was raised.
        """
        positions = positions.reshape(-1)
        if (
            self._small_m(q.shape[0])
            and not self.rotary_emb.is_neox
            and self.qk_rope_head_dim == 64
            and q.is_contiguous()
            and positions.is_contiguous()
        ):
            from .projection import gptj_rope_small_m

            gptj_rope_small_m(q, positions, self.rotary_emb.rotary_cos_sin, amax)
            return q, amax is not None
        return self._rope(q, positions, self.num_heads_tp), False

    def _touch_output_weights(self, rows: int) -> bool:
        """Read a small step's O-A and O-B weights into L2 on the current (auxiliary) stream.

        The query stream is idle once Q is rotated, and staging plus attention give the
        reads time to finish before the output projection streams those weights.
        """
        linear = self.o_b_proj
        # The small-M kernels read their weights before they wait on attention.
        if self._lowm_o_a(rows) and self._lowm_projects(linear, rows):
            return False
        if not (
            self._small_m(rows)
            and (self._o_a_fp8_block128 or self._o_a_lowm_scale is not None)
            and self.o_a_proj.dtype == torch.float8_e4m3fn
            and isinstance(linear.quant_method, MXFP8LinearMethod)
            and linear.quant_method.use_cutlass
            and linear.weight.is_contiguous()
        ):
            return False
        if self._touch_sink is None:
            if torch.cuda.is_current_stream_capturing():
                return False
            # More CTAs shorten each weight-reading loop on SM107; the sink
            # sizes the grid and keeps every load live.
            ctas = 512 if get_sm_version() == 107 else 64
            self._touch_sink = torch.zeros(ctas, dtype=torch.int32, device=linear.weight.device)
        from .projection import l2_touch

        l2_touch((self.o_a_proj, linear.weight, linear.weight_scale), self._touch_sink)
        self._touch_done.record()
        return True

    def _output_prefetch_ctas(self, rows: int) -> int:
        """CTAs of the O-A/O-B weight prefetch beside a fused decode of ``rows`` rows (0: none)."""
        weights = (self.o_a_proj, self.o_b_proj.weight)
        if not (
            0 < rows <= _PREFETCH_OUTPUT_MAX_ROWS
            and is_blackwell_datacenter()
            # The prefetch moves 128x128-byte boxes.
            and all(
                w.dtype == torch.float8_e4m3fn
                and w.is_contiguous()
                and w.shape[-1] % 128 == 0
                and w.numel() // w.shape[-1] % 128 == 0
                for w in weights
            )
        ):
            return 0
        sms = torch.cuda.get_device_properties(weights[0].device).multi_processor_count
        # The decode CTAs need whole SMs and take at most this many.
        return max(0, min(_PREFETCH_OUTPUT_CTAS, sms - min(_DECODE_MAX_SPLITS, sms // rows) * rows))

    def _prefetch_output_weights(self, ctas: int) -> None:
        """Prefetch the O-A and O-B weights into L2 on a side stream from the fused decode's launch
        (``_prefetch_events[0]``, recorded by the backend) on; the model stream joins
        ``_prefetch_events[1]`` after the output projection."""
        from .projection import prefetch_output_weights

        decode_start, done = self._prefetch_events
        with torch.cuda.stream(csa2_side_stream(self.o_a_proj.device, PREFETCH_STREAM)):
            decode_start.wait()
            prefetch_output_weights(
                self.o_a_proj, self.o_b_proj.weight, ctas, _PREFETCH_OUTPUT_BUDGET_NS
            )
            done.record()

    def _q_amax_word(self, device: torch.device) -> torch.Tensor | None:
        """The int32 word Q's producer raises to Q's amax bits; staging consumes and clears it."""
        if self._fp8_q_word is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            self._fp8_q_word = torch.zeros(1, dtype=torch.int32, device=device)
        return self._fp8_q_word

    def _gen_fmha_decode(self, rows: int, attn_metadata) -> bool:
        """Whether a forward of ``rows`` rows attends its generation tile with the ``gen_fmha`` core
        (``backend.gen_fmha_serves``: a large decode step of an index-ratio-2 staging group's
        layer), which reads the tile from FP8 staging, instead of the fused decode kernel."""
        return self.backend.gen_fmha_serves(
            rows,
            attn_metadata.num_ctx_tokens,
            pad_up(0 if self.layer.mode == CSA2Mode.SWA else self.layout.index_topk, 128),
            self.attn_sink.device,
        )

    def _stages_native_fp8_generation(self, attn_metadata) -> bool:
        """Whether this forward's only tile is a generation tile on native FP8 staging."""
        return (
            attn_metadata.num_ctx_tokens == 0
            and self.backend.native_fp8
            and not self.backend.fused_decode
            and not self.backend.sparse_params.use_packed_sparse_attention
        )

    def _rope(self, x: torch.Tensor, positions: torch.Tensor, heads: int) -> torch.Tensor:
        # Incomplete compression groups publish no rows; the native RoPE
        # launcher requires a nonzero token grid.
        if x.shape[0] == 0:
            return x
        torch.ops.trtllm.mla_rope_inplace(
            x,
            positions.reshape(-1),
            self.rotary_emb.rotary_cos_sin,
            heads,
            x.shape[-1] - self.qk_rope_head_dim,
            self.qk_rope_head_dim,
            False,
            self.rotary_emb.is_neox,
        )
        return x

    # GB300 crossover where projecting M rows + fused gather-RMSNorm beats index_select + GEMM.
    _SM103_GATHER_RMSNORM_MIN_PCT = 65

    def _select_global_inputs(
        self,
        x: torch.Tensor,
        metadata: CSA2TrtllmMetadata,
        global_hidden_states: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        cand = metadata.global_source_gather_indices(self.layer.layer_idx, x, global_hidden_states)
        comp = self.compressor
        if (
            cand is not None
            and comp is not None
            and comp.ratio == 1
            and comp.head_dim == 512
            and not self.rotary_emb.is_neox
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() == 2
        ):
            from tensorrt_llm._torch.modules.rms_norm import IS_FLASHINFER_AVAILABLE

            from .compressor import COMPRESS_DECODE_MAX_ROWS

            norm = comp.norm
            ok = (
                IS_FLASHINFER_AVAILABLE
                and isinstance(norm, RMSNorm)
                and not norm.use_gemma
                and not norm.use_cuda_tile
                and not norm.return_hp_output
                and not (norm.is_nvfp4 and norm.nvfp4_scale is not None)
                and not norm.fp8_per_token_out
                and norm.fp8_scale is None
            )
            w = norm.weight if ok else None
            ok = (
                w is not None
                and w.is_cuda
                and w.device == x.device
                and w.is_contiguous()
                and w.dtype == torch.bfloat16
                and w.numel() == 512
                and w.data_ptr() % 16 == 0
                and cand.is_cuda
                and cand.device == x.device
                and cand.is_contiguous()
                and cand.dim() == 1
                and cand.dtype in (torch.int32, torch.int64)
            )
            n_sel = cand.numel() if ok else 0
            if (
                n_sel > COMPRESS_DECODE_MAX_ROWS
                and 100 * n_sel >= self._SM103_GATHER_RMSNORM_MIN_PCT * x.shape[0]
            ):
                if sm103_aux_supported(x.device.index):
                    return None, cand
        return metadata.select_global_source(self.layer.layer_idx, x, global_hidden_states), None

    def _prepare_global(
        self,
        hidden_states,
        global_hidden_states,
        compression,
        compressed_positions,
        *,
        global_source_indices=None,
    ):
        main_kv = index_k = None
        if self.compressor is not None:
            if compressed_positions is None:
                raise ValueError("Full CSA2 mode requires compressed positions")
            if global_source_indices is not None:
                proj = bf16_projection(self.compressor.wkv, hidden_states)
                w, eps = self.compressor.norm.weight, float(self.compressor.norm.variance_epsilon)
                ok = proj.is_cuda and proj.dtype == torch.bfloat16
                ok = ok and proj.shape == (hidden_states.shape[0], 512) and proj.stride(1) == 1
                if ok and proj.stride(0) % 16 == 0 and proj.data_ptr() % 32 == 0:
                    op = torch.ops.trtllm.csa2_gather_rmsnorm_bf16_d512_sm103
                    main_kv = op(proj, global_source_indices, w, eps)
                else:
                    main_kv = self.compressor.norm(proj.index_select(0, global_source_indices))
                return main_kv, bf16_projection(self.index_wk, main_kv)
            global_input = hidden_states if global_hidden_states is None else global_hidden_states
            if global_input.shape[0] == 0:
                if compressed_positions.numel() != 0:
                    raise ValueError("An empty CSA2 global source cannot publish compressed rows")
                # Pure replay reuses existing global/index caches. Do not
                # project cached prefix rows merely to discard their outputs.
                main_kv = global_input.new_empty((0, self.qk_head_dim))
                index_k = global_input.new_empty((0, self.index_head_dim))
            else:
                # An odd ratio-two replay boundary includes its last cached
                # raw token so this same compressor can rebuild partial state.
                # The index-K norm and both RoPEs run inside the cache writes
                # (see ``global_transforms``); the rows stay untransformed here.
                latent, index_k = self.compressor.project(global_input, compression, self.index_wk)
                main_kv = latent
                if self.rotary_emb.is_neox:
                    if index_k.shape[0]:
                        index_k = self.index_k_norm(index_k)
                    index_k = self._rope(index_k.unsqueeze(1), compressed_positions, 1).squeeze(1)
                    main_kv = self._rope(latent.unsqueeze(1), compressed_positions, 1).squeeze(1)
        return main_kv, index_k

    def global_transforms(self, compressed_positions):
        """Transforms applied while ``_prepare_global`` rows are written: main RoPE, index norm + RoPE."""
        if self.compressor is None or self.rotary_emb.is_neox:
            return None, None
        return (
            self._row_transform(compressed_positions),
            self._row_transform(
                compressed_positions,
                norm=(self.index_k_norm.weight, self.index_k_norm.variance_epsilon),
            ),
        )

    def prepare_global_cache(
        self, hidden_states: torch.Tensor, metadata: CSA2TrtllmMetadata
    ) -> None:
        """Publish a CED owner's full encoder rows before narrowing decoder queries."""
        layer_idx = self.layer.layer_idx
        if self.layer.mode != CSA2Mode.FULL or self.compressor is None:
            raise ValueError("Only a Full CSA2 layer can precompute global KV")
        if layer_idx in metadata.csa2_precomputed_kv_layers:
            raise ValueError("CSA2 global KV was already precomputed for this forward")
        source, gather_idx = self._select_global_inputs(hidden_states, metadata)
        main_kv, index_k = self._prepare_global(
            hidden_states,
            source,
            metadata.get_compression_batch(layer_idx),
            metadata.get_compressed_positions(layer_idx),
            global_source_indices=gather_idx,
        )
        metadata.kv_cache_manager.write_global(
            self.layer.kv_source,
            metadata.csa2_main_write_slots[self.layer.kv_source],
            main_kv,
            index_k,
            *self.global_transforms(metadata.get_compressed_positions(layer_idx)),
        )
        metadata.csa2_precomputed_kv_layers.add(layer_idx)

    def _prepare_auxiliary(
        self,
        hidden_states,
        global_hidden_states,
        compression,
        compressed_positions,
        *,
        skip_global: bool = False,
        skip_weights: bool = False,
        global_source_indices: torch.Tensor | None = None,
    ):
        main_kv, index_k = (
            (None, None)
            if skip_global
            else self._prepare_global(
                hidden_states,
                global_hidden_states,
                compression,
                compressed_positions,
                global_source_indices=global_source_indices,
            )
        )
        index_weights = None
        if self.layer.mode in (CSA2Mode.FULL, CSA2Mode.REINDEX) and not skip_weights:
            index_weights = self._project_index_weights(hidden_states)
        return index_weights, main_kv, index_k

    def _publish_rows(self, attn_metadata, swa, positions, compressed_positions, auxiliary) -> None:
        """Publish the entered layer's SWA (and a Full layer's global) rows on a side stream after
        Q-A + KV (``_qkv_done``) and the compressor (``_prepare_done``); ``_rows_done`` follows."""
        _, main_kv, index_k = auxiliary
        stream = csa2_side_stream(swa.device, ROW_PUBLISH_STREAM)
        with torch.cuda.stream(stream):
            self._qkv_done.wait()
            if self.layer.mode == CSA2Mode.FULL:
                self._prepare_done.wait()
            for tensor in (swa, positions, compressed_positions, main_kv, index_k):
                if tensor is not None:
                    tensor.record_stream(stream)
            main_transform, index_transform = self.global_transforms(compressed_positions)
            self.backend.publish_layer_rows(
                CSA2ForwardState(
                    metadata=attn_metadata,
                    swa_kv=swa,
                    main_kv=main_kv,
                    index_k=index_k,
                    swa_transform=self._row_transform(
                        positions, norm=(self.kv_norm.weight, self.kv_norm.variance_epsilon)
                    ),
                    main_transform=main_transform,
                    index_transform=index_transform,
                )
            )
            self._rows_done.record()

    def _project_index_weights(self, hidden_states):
        projected = bf16_projection(self.index_weights_proj, hidden_states)
        # One launch for ``(projected * scale).to(dtype)``, bit for bit.
        return torch.mul(
            projected,
            self._index_weight_scale,
            out=torch.empty(
                projected.shape, dtype=self._index_weight_dtype, device=projected.device
            ),
        )

    def _packs_index_q(self, rows: int, positions: torch.Tensor) -> bool:
        """Whether the index-query projection of a decode-graph step of ``rows`` rows packs the
        queries as the cache write would (``mxfp8_lowm_index_query``), off the index chain."""
        return (
            self.layer.mode in (CSA2Mode.FULL, CSA2Mode.REINDEX)
            and not self._fuse_index_q
            and not self.mapping.enable_attention_dp
            and is_blackwell_datacenter()
            and not self.rotary_emb.is_neox
            and self.index_head_dim == 128
            and self.qk_rope_head_dim == 64
            and positions.dtype == torch.int32
            and self._lowm_projects(self.index_wq_b, rows)
        )

    def _project_index_q(self, qr, positions):
        """Project BF16 or MXFP8 ``qr`` and return index queries and optional scales.

        The SM103 context path returns packed FP4 in int8 [M, 32, 64] and uint8 scales [M, 32, 4].
        """
        if self.layer.mode not in (CSA2Mode.FULL, CSA2Mode.REINDEX):
            return None, None
        if isinstance(qr, tuple):
            from .projection import mxfp8_linear_quantized

            query = mxfp8_linear_quantized(self.index_wq_b, *qr)
            query = query.reshape(-1, self.index_heads, self.index_head_dim)
            if (
                query.shape[0] >= 8192
                and query.shape[1:] == (32, 128)
                and self.qk_rope_head_dim == 64
                and not self.rotary_emb.is_neox
                and query.dtype == torch.bfloat16
                and query.is_contiguous()
                and query.data_ptr() % 32 == 0
                and positions.dtype == torch.int32
                and sm103_aux_supported(query.device)
                and (pack := getattr(torch.ops.trtllm, "csa2_index_rope_pack_sm103", None))
                is not None
            ):
                from .quantization import _query_outputs

                data, scales, _ = _query_outputs(query)
                pack(
                    query,
                    positions.reshape(-1).contiguous(),
                    self.rotary_emb.rotary_cos_sin,
                    data,
                    scales,
                )
                return data, scales
            return self._rope(query, positions, self.index_heads), None
        if self._fuse_index_q and qr.shape[0] <= 16:
            if qr.shape[0] == 0:
                return (
                    torch.empty((0, self.index_heads, 64), dtype=torch.int8, device=qr.device),
                    torch.empty((0, self.index_heads), dtype=torch.int32, device=qr.device),
                )
            from .kernel import csa2_indexer_q_gemm_rope_fp4

            packed, scale = csa2_indexer_q_gemm_rope_fp4(
                qr,
                self.index_wq_b.weight,
                self.index_wq_b.weight_scale,
                positions.reshape(-1),
                self.rotary_emb.rotary_cos_sin.view(-1, 64),
                self._fp8_alpha,
            )
            return packed.view(-1, self.index_heads, 64), scale.view(-1, self.index_heads)
        if self._packs_index_q(qr.shape[0], positions):
            from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_index_query

            return mxfp8_lowm_index_query(
                qr.contiguous(),
                self.index_wq_b.weight,
                self.index_wq_b.weight_scale,
                positions,
                self.rotary_emb.rotary_cos_sin.view(-1, 2, self.qk_rope_head_dim // 2),
            )
        if (
            self._lowm_projects(self.index_wq_b, qr.shape[0])
            and not self.rotary_emb.is_neox
            and positions.dtype == torch.int32
        ):
            from tensorrt_llm._torch.modules.low_m_gemm import mxfp8_lowm_linear

            # The kernel rotates in FP32 in its epilogue, before the single BF16 rounding.
            query: torch.Tensor = mxfp8_lowm_linear(
                qr.contiguous(),
                self.index_wq_b.weight,
                self.index_wq_b.weight_scale,
                rope=(
                    positions,
                    self.rotary_emb.rotary_cos_sin.view(-1, 2, self.qk_rope_head_dim // 2),
                    self.index_head_dim,
                ),
                scale_swizzled=True,
            )
            return query.view(-1, self.index_heads, self.index_head_dim), None
        query = self.index_wq_b(qr).reshape(-1, self.index_heads, self.index_head_dim)
        return self._rope(query, positions, self.index_heads), None

    def _lowm_o_a(self, rows: int) -> bool:
        """Whether a decode-graph small step's O-A runs on the small-M warp-MMA kernel, which
        rotates each head's RoPE channels back as it loads them."""
        from tensorrt_llm._torch.modules.low_m_gemm import default_k_warps, lowm_fp8_mma_fits

        from .projection import LOWM_MAX_WEIGHT_BYTES

        groups, rank, depth = self.o_a_proj.shape
        # The kernel multiplies FP8 weights by their block scales in BF16, which is exact only
        # for the power-of-two scales that also have an MXFP8 form.
        return (
            _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.get()
            and self._o_a_mxfp8_scale is not None
            and self.o_a_proj.numel() <= LOWM_MAX_WEIGHT_BYTES
            and lowm_fp8_mma_fits(rows, groups * rank, depth)
            and depth % self.qk_head_dim == 0
            and (depth // default_k_warps(depth)) % self.qk_head_dim == 0
        )

    def _o_b(self, x: torch.Tensor) -> torch.Tensor:
        """O-B with its TP reduction under the caller's all-reduce parameters."""
        return self.o_b_proj(x, all_reduce_params=self.o_b_all_reduce_params)

    def _reduce_o_b(self, projected: torch.Tensor) -> torch.Tensor:
        """The TP reduction of an O-B output computed outside the module, as ``_o_b`` runs it."""
        linear = self.o_b_proj
        if not linear.reduce_output:
            return projected
        return linear.all_reduce(projected, all_reduce_params=self.o_b_all_reduce_params)

    def _quantized_o_b(
        self,
        activation: torch.Tensor,
        scales: torch.Tensor,
        *,
        streamk_mhc: Csa2ObMhc | None = None,
        out: torch.Tensor | None = None,
        cute_min_rows: int | None = None,
        allowed_backends: tuple[str, ...] | None = None,
    ) -> torch.Tensor | Csa2ObPartials:
        from .projection import mxfp8_linear_quantized

        linear = self.o_b_proj
        if (
            streamk_mhc is not None
            and out is None
            and self.mapping.tp_size == 1
            and not self.mapping.enable_attention_dp  # Keep O-B tuning collectives matched.
            and not linear.reduce_output
            and linear.quant_method.uses_mxfp8_backend_autotune
            and "cutedsl_sm103_ob"
            in (linear.mxfp8_allowed_backends if allowed_backends is None else allowed_backends)
        ):
            partials = streamk_mhc.project([activation, scales, linear.weight, linear.weight_scale])
            if partials is not None:
                return partials
        return self._reduce_o_b(
            mxfp8_linear_quantized(
                linear,
                activation,
                scales,
                out=out,
                cute_min_rows=cute_min_rows,
                allowed_backends=allowed_backends,
            )
        )

    def _small_m_o_a_fits(self, output, positions) -> bool:
        """Whether ``_project_output_small_m`` projects ``output``."""
        rows = output.shape[0]
        positions = positions.reshape(-1)
        groups, rank, depth = self.o_a_proj.shape
        block128 = (
            self.o_a_proj_scale is not None
            and self.o_a_proj_scale.dtype == torch.float32
            and self.o_a_proj_scale.shape == (groups, rank // 128, depth // 128)
        )
        # The stored 32-block scales take the small-M GEMM only (no block-128 fallback).
        row_codes = (
            self._o_a_lowm_scale is not None
            and output.dtype == torch.bfloat16
            and self._lowm_o_a(rows)
        )
        return (
            self._small_m(rows)
            and self.o_a_proj.dtype == torch.float8_e4m3fn
            and (block128 or row_codes)
            and self.qk_nope_head_dim == 448
            and self.qk_rope_head_dim == 64
            and not self.inverse_rotary_emb.is_neox
            and output.numel() == rows * groups * depth
            and positions.dtype == torch.int32
            and positions.numel() == rows
            and positions.is_contiguous()
        )

    def _rope_tables_match(self) -> bool:
        """Whether the inverse RoPE's table is the forward one (one shared tensor), whose
        coefficients the direct decode holds."""
        table, inverse = self.rotary_emb.rotary_cos_sin, self.inverse_rotary_emb.rotary_cos_sin
        return (table.data_ptr(), table.shape, table.stride()) == (
            inverse.data_ptr(),
            inverse.shape,
            inverse.stride(),
        )

    def _o_a_takes_rotated_back(self, output, positions) -> bool:
        """Whether the direct decode writes ``output`` rotated back for an O-A on the small-M
        warp-MMA kernel, which then skips its inverse RoPE on load (SM100/SM103)."""
        return (
            is_blackwell_datacenter()
            and self.projection_quantization != "bf16"
            and (self._o_a_fp8_block128 or self._o_a_lowm_scale is not None)
            and output.dtype == torch.bfloat16
            and self._small_m_o_a_fits(output, positions)
            and self._lowm_o_a(output.shape[0])
            and self._rope_tables_match()
        )

    def _project_output_small_m(
        self,
        output,
        positions,
        rotated_back: bool = False,
        *,
        streamk_mhc: Csa2ObMhc | None = None,
    ) -> torch.Tensor | Csa2ObPartials | None:
        """O-A with inverse RoPE fused (unless the output is ``rotated_back`` already), then O-B,
        for a small step; None when not applicable."""
        rows = output.shape[0]
        positions = positions.reshape(-1)
        groups, rank, depth = self.o_a_proj.shape
        if not self._small_m_o_a_fits(output, positions):
            if rotated_back:
                raise ValueError("CSA2 rotated-back attention output needs the small-M O-A")
            return None
        from .projection import inverse_rope_block128_small_m, projection_backends

        # O-B consumes the latent quantized in the O-A reduction, then reduces across TP
        # as its forward would.
        linear = self.o_b_proj
        quantize = (
            isinstance(linear.quant_method, MXFP8LinearMethod)
            and linear.quant_method.use_cutlass
            and linear.bias is None
            and getattr(linear, "lora", None) is None
            and not is_torch_compiling()
            and not (linear.reduce_output and linear.use_fused_gemm_allreduce)
        )
        if output.dtype == torch.bfloat16 and self._lowm_o_a(rows):
            from tensorrt_llm._torch.modules.low_m_gemm import (
                fp8_grouped_lowm,
                lowm_tiles,
                mxfp8_lowm_linear,
            )

            # Both kernels load their weights before the PDL wait: O-B's stream in under O-A.
            latent = fp8_grouped_lowm(
                output.reshape(rows, -1).contiguous(),
                self.o_a_proj.view(groups * rank, depth),
                self.o_a_proj_scale.view(groups * rank // 128, depth // 128)
                if self._o_a_fp8_block128
                else self._o_a_lowm_scale,
                rank,
                inverse_rope=None
                if rotated_back
                else (
                    positions,
                    self.inverse_rotary_emb.rotary_cos_sin.view(-1, 2, self.qk_rope_head_dim // 2),
                    self.qk_head_dim,
                ),
                n_tiles=lowm_tiles(groups * rank, rows, rank),
            )
            if not (quantize and self._lowm_projects(linear, rows)):
                return self._o_b(latent)
            projected = mxfp8_lowm_linear(
                latent, linear.weight, linear.weight_scale, scale_swizzled=True
            )
            return self._reduce_o_b(projected)
        if rotated_back:
            raise ValueError("CSA2 rotated-back attention output needs the small-M O-A")
        o_lora = inverse_rope_block128_small_m(
            output.reshape(rows, -1),
            positions,
            self.inverse_rotary_emb.rotary_cos_sin,
            self.o_a_proj,
            self.o_a_proj_scale,
            name="csa2_o_a",
            quantize_output=quantize,
        )
        if not quantize:
            return self._o_b(o_lora)
        return self._quantized_o_b(
            *o_lora,
            streamk_mhc=streamk_mhc,
            allowed_backends=projection_backends(rows, linear.mxfp8_allowed_backends),
        )

    def _o_b_quantizes_mxfp8(self) -> bool:
        linear = self.o_b_proj
        return (
            isinstance(linear.quant_method, MXFP8LinearMethod)
            and linear.quant_method.use_cutlass
            and not linear.reduce_output
            and linear.bias is None
            and getattr(linear, "lora", None) is None
            and not is_torch_compiling()
        )

    def _project_output_mxfp8(
        self,
        output,
        positions,
        prequantized=None,
        out=None,
        *,
        streamk_mhc: Csa2ObMhc | None = None,
    ):
        """O-A as MXFP8 GEMMs with inverse RoPE fused into quantization, then O-B; else None.

        ``prequantized`` is the MXFP8 O-A input already made of ``output`` (which is then not read).
        O-B writes into ``out`` on the CuTe DSL route.
        """
        rows = output.shape[0]
        positions = positions.reshape(-1)
        groups, rank, depth = self.o_a_proj.shape
        if not (
            getattr(self, "_o_a_mxfp8_scale", None) is not None
            and rows > 0
            and self.qk_nope_head_dim == 448
            and self.qk_rope_head_dim == 64
            and not self.inverse_rotary_emb.is_neox
            and output.numel() == rows * groups * depth
            and positions.numel() == rows
        ):
            return None
        from .projection import grouped_output_mxfp8

        # Without a TP reduction, O-B consumes the latent quantized in the O-A epilogue.
        linear = self.o_b_proj
        quantize = self._o_b_quantizes_mxfp8()
        o_lora = grouped_output_mxfp8(
            output.reshape(rows, -1),
            positions.contiguous(),
            self.inverse_rotary_emb.rotary_cos_sin,
            self.o_a_proj,
            self._o_a_mxfp8_scale,
            self._fp8_alpha,
            quantize_output=quantize,
            prequantized=prequantized,
        )
        if o_lora is None:
            return None
        if not quantize:
            return self._o_b(o_lora)
        from .projection import projection_backends

        return self._quantized_o_b(
            *o_lora,
            streamk_mhc=streamk_mhc,
            cute_min_rows=_DENSE_O_B_MIN_ROWS,
            allowed_backends=projection_backends(rows, linear.mxfp8_allowed_backends),
            out=out,
        )

    def _project_prequantized_output(
        self, data, scale, out=None, *, streamk_mhc: Csa2ObMhc | None = None
    ):
        """O-A of block-128 E4M3 attention output emitting O-B's MXFP8 input, then O-B; else None.

        ``data`` ([groups, M, D] E4M3) and ``scale`` ([groups, D / 128, pad4(M)] FP32) are the
        fused context kernel's inverse-RoPE'd output, as ``project_sparse_attn_output`` reads it.
        O-B writes into ``out`` on the CuTe DSL route.
        """
        linear = self.o_b_proj
        groups, rank, depth = self.o_a_proj.shape
        if not (
            getattr(self, "_fuse_o_a_mxfp8", False)
            and self.o_a_proj.dtype == torch.float8_e4m3fn
            and self.o_a_proj_scale is not None
            and self.o_a_proj_scale.dtype == torch.float32
            and self.o_a_proj_scale.shape == (groups, rank // 128, depth // 128)
            and data.shape[1] > 0
            and isinstance(linear.quant_method, MXFP8LinearMethod)
            and linear.quant_method.use_cutlass
            and linear.bias is None
            and getattr(linear, "lora", None) is None
            and not is_torch_compiling()
            and not (linear.reduce_output and linear.use_fused_gemm_allreduce)
            and is_sm_100f()
        ):
            return None
        from .projection import grouped_output_block128_mxfp8

        o_lora = grouped_output_block128_mxfp8(
            data, scale, self.o_a_proj, self.o_a_proj_scale.contiguous()
        )
        return self._quantized_o_b(*o_lora, cute_min_rows=1024, out=out, streamk_mhc=streamk_mhc)

    def _project_output(
        self,
        output,
        positions,
        *,
        inverse_rope_applied: bool = False,
        prequantized=None,
        out=None,
        rotated_back: bool = False,
        streamk_mhc: Csa2ObMhc | None = None,
    ):
        if prequantized is not None:
            projected = self._project_prequantized_output(
                *prequantized, out=out, streamk_mhc=streamk_mhc
            )
            if projected is not None:
                return projected
            return project_sparse_attn_output(
                self, [output.flatten(1)], positions, prequantized=prequantized, o_b=self._o_b
            )
        if rotated_back:
            return self._project_output_small_m(output, positions, rotated_back=True)
        if self._o_a_fp8_block128 and inverse_rope_applied:
            raise ValueError("Grouped 128-block FP8 owns its fused inverse-RoPE/quantization")
        if self.projection_quantization == "bf16":
            if not inverse_rope_applied:
                return project_sparse_attn_output(
                    self, [output.flatten(1)], positions, o_b=self._o_b
                )
            grouped = output.reshape(output.shape[0], self.n_local_groups, -1)
            latent = output.new_empty((output.shape[0], self.n_local_groups, self.o_lora_rank))
            torch.ops.trtllm.bmm_out(
                grouped.transpose(0, 1), self.o_a_proj.transpose(1, 2), latent.transpose(0, 1)
            )
            return self._o_b(latent.flatten(1))
        if self._o_a_fp8_block128:
            projected = self._project_output_small_m(output, positions, streamk_mhc=streamk_mhc)
            if projected is None:
                projected = self._project_output_mxfp8(output, positions, streamk_mhc=streamk_mhc)
            if projected is not None:
                return projected
            # Preserve the existing inverse-RoPE/quantization/BMM path when
            # its 128-block contract fits; the packed reducer does not rotate.
            return project_sparse_attn_output(self, [output.flatten(1)], positions, o_b=self._o_b)
        if self.o_a_proj_scale is None:
            raise RuntimeError("Load CSA2 native grouped projection scales before forward")
        if output.shape[0] == 0:
            return output.new_empty((0, self.o_b_proj.out_features))
        if self._o_a_mxfp8_scale is not None and not inverse_rope_applied:
            projected = self._project_output_small_m(output, positions, streamk_mhc=streamk_mhc)
            if projected is None:
                projected = self._project_output_mxfp8(output, positions, streamk_mhc=streamk_mhc)
            if projected is not None:
                return projected
        if not inverse_rope_applied:
            torch.ops.trtllm.mla_rope_inplace(
                output,
                positions.reshape(-1),
                self.inverse_rotary_emb.rotary_cos_sin,
                self.num_heads_tp,
                self.qk_nope_head_dim,
                self.qk_rope_head_dim,
                True,
                self.inverse_rotary_emb.is_neox,
            )
        return self._project_grouped_mxfp8(output)

    def _project_grouped_mxfp8(
        self,
        output: torch.Tensor,
        prequantized: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Apply native block-32 O-A and O-B. Prequantized data and scales bypass BF16 output."""
        if prequantized is None:
            output = output.reshape(output.shape[0], self.n_local_groups, -1)
        projections = []
        for group in range(self.n_local_groups):
            if prequantized is None:
                data, scales = torch.ops.trtllm.mxfp8_quantize(output[:, group].contiguous(), True)
            else:
                data = prequantized[0][group]
                scales = prequantized[1].view(self.n_local_groups, -1)[group]
            if self._o_a_flashinfer:
                projection = torch.ops.trtllm.flashinfer_mm_mxfp8(
                    data, scales, self.o_a_proj[group], self.o_a_proj_scale[group], self.dtype
                )
            else:
                projection = torch.ops.trtllm.mxfp8_mxfp8_gemm(
                    data,
                    scales,
                    self.o_a_proj[group],
                    self.o_a_proj_scale[group],
                    self._fp8_alpha,
                    self.dtype,
                )
            projections.append(projection)
        return self._o_b(torch.cat(projections, dim=-1))

    @property
    def _compute(self) -> CSA2ComputeCapabilities:
        """The capabilities of this layer's compute provider: its helper, or the native one."""
        helper = self._compute_helper
        return NATIVE_COMPUTE if helper is None else helper

    @property
    def supports_row_split(self) -> bool:
        """Whether ``project_rows`` and ``attend_rows`` reproduce ``forward``.

        The native path and the PrimTS helper do; both attend the projected BF16 query rows.
        """
        return (
            not self.backend.sparse_params.use_packed_sparse_attention
            and self._compute.supports_row_split
        )

    def project_rows(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        """Row-wise projections of ``forward``; they read no metadata, so CUDA graphs can hold them.

        Returns ``(q, swa, index_q, index_q_scale, index_weights)`` for ``attend_rows``.
        """
        qr, q, swa = self._project_query_and_swa(hidden_states, decode_only=False)
        q, _ = self._rope_query(q.reshape(-1, self.num_heads_tp, self.qk_head_dim), positions)
        if swa is None:
            swa = self.wkv(hidden_states)
        if self.rotary_emb.is_neox:
            swa = self._rope(self.kv_norm(swa).unsqueeze(1), positions, 1).squeeze(1)
        index_q, index_q_scale = self._project_index_q(qr, positions)
        index_weights = self._prepare_auxiliary(hidden_states, None, None, None, skip_global=True)
        return (
            q,
            swa,
            index_q,
            index_q_scale,
            index_weights[0],
        )

    def attend_rows(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        q: torch.Tensor,
        swa: torch.Tensor,
        index_q: torch.Tensor | None,
        index_q_scale: torch.Tensor | None,
        index_weights: torch.Tensor | None,
        output: torch.Tensor,
        attn_metadata: CSA2TrtllmMetadata | None,
        rows: int,
    ) -> None:
        """Sparse attention of the first ``rows`` projected rows into ``output``; zero the rest.

        The metadata-driven remainder of ``forward``, including a Full layer's own global
        projection when it was not precomputed, through the attention ``forward`` uses for the
        same rows (``_direct_decode``): the direct decode, the PrimTS helper over packed KV, or
        the native backend.
        """
        if rows:
            layer_idx = self.layer.layer_idx
            compression = attn_metadata.get_compression_batch(layer_idx)
            compressed_positions = (
                attn_metadata.get_compressed_positions(layer_idx)
                if self.layer.mode == CSA2Mode.FULL
                else None
            )
            main_kv = index_k = None
            if (
                self.compressor is not None
                and layer_idx not in attn_metadata.csa2_precomputed_kv_layers
            ):
                live = hidden_states[:rows]
                main_kv, index_k = self._prepare_global(
                    live,
                    attn_metadata.select_global_source(layer_idx, live, None),
                    compression,
                    compressed_positions,
                )
            main_transform, index_transform = self.global_transforms(compressed_positions)
            state = CSA2ForwardState(
                metadata=attn_metadata,
                swa_kv=swa[:rows],
                index_q=None if index_q is None else index_q[:rows],
                index_q_scale=None if index_q_scale is None else index_q_scale[:rows],
                index_weights=None if index_weights is None else index_weights[:rows],
                main_kv=main_kv,
                index_k=index_k,
                swa_transform=None
                if self.rotary_emb.is_neox
                else self._row_transform(
                    positions[:rows], norm=(self.kv_norm.weight, self.kv_norm.variance_epsilon)
                ),
                main_transform=main_transform,
                index_transform=index_transform,
            )
            from tensorrt_llm._torch.attention.backends.interface import (
                AttentionForwardArgs,
                AttentionInputType,
            )

            num_ctx = attn_metadata.num_ctx_tokens
            # The projected query is already rotated, so the direct decode leaves it as is.
            direct = self._direct_decode(rows, attn_metadata, q.device)
            for start, end in ((0, num_ctx), (num_ctx, rows)):
                if start == end:
                    continue
                tile = q[start:end]
                metadata = self._tile_metadata(attn_metadata, tile, start)
                args = AttentionForwardArgs(
                    attention_input_type=(
                        AttentionInputType.context_only
                        if metadata.num_contexts
                        else AttentionInputType.generation_only
                    ),
                    attention_sinks=self.attn_sink,
                    output=output[start:end].flatten(1),
                    sparse_backend_args=CSA2BackendForwardArgs(
                        swa_cache_format=self.backend.swa_cache_format,
                        state=state,
                        query_start=start,
                    ),
                )
                if (
                    self._compute_helper is not None
                    and not direct
                    and not self.backend.runs_fused_context(metadata)
                ):
                    compute = (
                        self._compute_helper.forward_context
                        if metadata.num_contexts
                        else self._compute_helper.forward_generation
                    )
                    compute(tile.flatten(1), metadata, args)
                else:
                    self.backend.forward(tile.flatten(1), None, None, metadata, forward_args=args)
        if rows < output.shape[0]:
            output[rows:].zero_()

    def _direct_decode(
        self, rows: int, attn_metadata: CSA2TrtllmMetadata, device: torch.device
    ) -> bool:
        """Whether a forward of ``rows`` rows attends with the direct decode, which reads the
        packed pools without staging, compaction or a split-KV reduction and can apply the
        query RoPE in its launch: the generation-only forwards of the native provider and PrimTS
        that the backend admits."""
        extra_width = 0 if self.layer.mode == CSA2Mode.SWA else self.layout.index_topk
        return (
            attn_metadata.num_ctx_tokens == 0
            and self._compute.serves_direct_decode
            and not self.rotary_emb.is_neox
            and self.qk_rope_head_dim == 64
            and self.backend.direct_decode_serves(rows, 0, pad_up(extra_width, 128), device)
        )

    def _tile_metadata(
        self, attn_metadata: CSA2TrtllmMetadata, tile: torch.Tensor, start: int
    ) -> CSA2TrtllmMetadata:
        """Compute metadata of this layer's query tile ``tile`` ([rows, heads, 512]) from row
        ``start`` (``CSA2TrtllmAttention.query_tile_metadata``)."""
        return self.backend.query_tile_metadata(
            attn_metadata,
            tile,
            0 if self.layer.mode == CSA2Mode.SWA else self.layout.index_topk,
            query_start=start,
            layer_idx=self.layer.layer_idx,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: CSA2TrtllmMetadata,
        *,
        global_hidden_states: torch.Tensor | None = None,
        hidden_states_mxfp8: MxFp8QuantizedTensor | MhcPrefillInput | None = None,
        out: torch.Tensor | None = None,
        streamk_mhc: Csa2ObMhc | None = None,
    ) -> torch.Tensor | Csa2ObPartials:
        """Return [tokens, hidden_size] (or requested Stream-K FP32 partials for mHC).

        ``positions`` and ``compressed_positions`` are contiguous CUDA int32
        tensors. ``compressed_positions`` contains the first token position of each
        completed group. ``global_hidden_states`` is the encoder output when
        decoder global KV is prepared from more rows than its SWA replay.
        Decode can supply swizzled MXFP8 input for the fused projection (:attr:`takes_mxfp8_input`).
        Prefill consumes the mHC pair with the scaling rules of ``mxfp8_quantize_activation``
        (:meth:`takes_mxfp8_prefill_input`).
        """
        precomputed = self.layer.layer_idx in attn_metadata.csa2_precomputed_kv_layers
        compression = attn_metadata.get_compression_batch(self.layer.layer_idx)
        compressed_positions = (
            attn_metadata.get_compressed_positions(self.layer.layer_idx)
            if self.layer.mode == CSA2Mode.FULL
            else None
        )
        global_source, gi = (
            self._select_global_inputs(hidden_states, attn_metadata, global_hidden_states)
            if self.compressor is not None and not precomputed
            else (None, None)
        )
        overlap = (
            self.aux_stream is not None
            and do_multi_stream()
            and self.layer.mode in (CSA2Mode.FULL, CSA2Mode.REINDEX)
        )
        # A decode layer that runs no indexer and writes no MAIN rows has final
        # selections already; PrimTS compacts them beside the projections. A
        # single generation tile keeps the shared PrimTS arena serial.
        early_selection = (
            self.aux_stream is not None
            and do_multi_stream()
            and self.layer.mode in (CSA2Mode.SWA, CSA2Mode.REUSE)
            and attn_metadata.num_ctx_tokens == 0
            and hidden_states.shape[0] > 0
            and self._compute.prepares_early_selection
            and not self.backend.sparse_params.use_packed_sparse_attention
        )
        if early_selection:
            # The side-stream compaction reads this forward's SWA slots; the first layer
            # would otherwise resolve them later, at enter_layer, on this stream only.
            attn_metadata.resolve_swa_slots()
            self._selection_start.record()
        weights_stream = None
        side_weights = None
        auxiliary = (None, None, None)
        index_ready = None
        if overlap:
            if self.aux_stream.device != hidden_states.device:
                raise ValueError("CSA2 auxiliary stream must use the input CUDA device")
            attn_metadata.resolve_swa_slots()
            self._prepare_start.record()
            indexer = getattr(self.backend, "indexer", None)
            if (
                self.layer.mode == CSA2Mode.REINDEX
                and attn_metadata.num_ctx_tokens == 0
                and indexer is not None
                and indexer.prefetches_candidates(attn_metadata, hidden_states.shape[0])
            ):
                # The published candidates' index rows go to L2 while this layer projects.
                with torch.cuda.stream(csa2_side_stream(hidden_states.device, 1)):
                    self._prepare_start.wait()
                    indexer.prefetch_candidate_pages(attn_metadata)
                    self._descriptors_done.record()
                index_ready = self._descriptors_done
            if (
                self.layer.mode == CSA2Mode.FULL
                and (global_source is not None or gi is not None)
                and attn_metadata.num_ctx_tokens == 0
            ):
                # The index weights and the paged indexer descriptors need neither each other
                # nor the compressor's rows: in forwards without context tokens, derive them on
                # two more side streams next to the compression chain.
                weights_stream = csa2_side_stream(hidden_states.device)
                index_ready = self._weights_done
                descriptor_stream = None
                if indexer is not None:
                    descriptor_stream = csa2_side_stream(hidden_states.device, 1)
                    with torch.cuda.stream(descriptor_stream):
                        self._prepare_start.wait()
                        indexer.prepare_paged_descriptors(attn_metadata, hidden_states.shape[0])
                        self._descriptors_done.record()
                with torch.cuda.stream(weights_stream):
                    self._prepare_start.wait()
                    hidden_states.record_stream(weights_stream)
                    side_weights = self._project_index_weights(hidden_states)
                    if descriptor_stream is not None:
                        self._descriptors_done.wait()
                    self._weights_done.record()
            with torch.cuda.stream(self.aux_stream):
                self._prepare_start.wait()
                for t in (hidden_states, global_source, gi, compressed_positions):
                    if t is not None:
                        t.record_stream(self.aux_stream)
                auxiliary = self._prepare_auxiliary(
                    hidden_states,
                    global_source,
                    compression,
                    compressed_positions,
                    skip_global=precomputed,
                    skip_weights=weights_stream is not None,
                    global_source_indices=gi,
                )
                self._prepare_done.record()
            if weights_stream is not None:
                auxiliary = (side_weights, *auxiliary[1:])
        query_overlap = (
            self.aux_stream is not None
            and self._overlap_query_kv
            and do_multi_stream()
            and self.layer.mode in (CSA2Mode.SWA, CSA2Mode.REUSE)
            and attn_metadata.num_ctx_tokens == 0
            and hidden_states.shape[0] > 0
            and _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.get()
            and self.takes_mxfp8_input
            and self._compute.waits_query_ready
            and not self.backend.sparse_params.use_packed_sparse_attention
        )
        # Full/Reindex decode projects the attention query on the auxiliary stream after the
        # indexer inputs; staging (or PrimTS Q preparation) waits for it.
        late_query = (
            overlap
            and attn_metadata.num_ctx_tokens == 0
            and hidden_states.shape[0] > 0
            and self._compute.waits_query_ready
            and not self.backend.sparse_params.use_packed_sparse_attention
        )
        # Captured context tiles use generation FMHA instead of the shared Q/KV context scale.
        fused_query = (
            hidden_states.shape[0] >= 1024
            and attn_metadata.num_ctx_tokens >= 1024
            and not attn_metadata.is_cuda_graph
            and self._supports_fused_query_rope()
            and self._can_fuse_prefill_step(hidden_states)
            and not torch.cuda.is_current_stream_capturing()
        )
        # A direct-decode forward leaves the query RoPE to its attention launch.
        extra_width = 0 if self.layer.mode == CSA2Mode.SWA else self.layout.index_topk
        direct = self._direct_decode(hidden_states.shape[0], attn_metadata, hidden_states.device)
        # The query projections overlap the decode they release; at its split they can share SMs.
        projection_carveout = (
            self.backend.direct_decode_carveout(pad_up(extra_width, 128), hidden_states.device)
            if direct and query_overlap
            else 0
        )
        gen_fmha = self._gen_fmha_decode(hidden_states.shape[0], attn_metadata)
        # A small direct-decode step whose index-query projection packs the queries publishes the
        # layer's cache rows off the index chain (``_publish_rows``).
        publish_rows = (
            late_query
            and direct
            and hidden_states.dtype == torch.bfloat16
            and self._lowm_projects_qkv(hidden_states.shape[0])
            and self._packs_index_q(hidden_states.shape[0], positions)
        )
        if publish_rows:
            # On this stream: a slot resolution it may launch precedes the side stream's fork.
            attn_metadata.enter_layer(self.layer)
        # A fused context tile may supply grouped O-A inputs when the projection layout matches.
        rows = hidden_states.shape[0]
        native_context = (
            0 < attn_metadata.num_ctx_tokens == rows
            and getattr(self.backend, "fused_context", False)
            and self.backend.runs_fused_context(
                self._tile_metadata(
                    attn_metadata,
                    _unwritten_rows(
                        hidden_states.device, rows, self.num_heads_tp * self.qk_head_dim
                    ).view(rows, self.num_heads_tp, self.qk_head_dim),
                    0,
                )
            )
        )
        quant_q = q_amax = None
        unit_q = touched = swa_fused_done = False
        if fused_query:
            shape = (hidden_states.shape[0], self.num_heads_tp * self.qk_head_dim)
            quant_q = torch.empty(shape, dtype=torch.float8_e4m3fn, device=hidden_states.device)
            unwritten = _unwritten_rows(hidden_states.device, *shape)
            # A context-only batch run by PrimTS or the fused context kernel reads only the
            # E4M3 Q, which then stays at unit scale; the BF16 Q is never written. PrimTS
            # with a Q scale (``q_fp8_scale_exponent``) rounds its BF16 Q itself instead.
            unit_q = (
                getattr(self, "_unit_scale_context_query", False)
                and attn_metadata.num_ctx_tokens == shape[0]
                and (
                    native_context
                    or (self._compute.reads_e4m3_query and q_fp8_scale_exponent() == 0)
                )
            )
            q = (
                unwritten
                if unit_q
                else torch.empty(shape, dtype=self.dtype, device=hidden_states.device)
            )
            swa_publish_target = None
            latent_mxfp8 = getattr(self, "_mxfp8_query_latent", False)
            kv_mgr = attn_metadata.kv_cache_manager
            has_swa_fn = getattr(kv_mgr, "has_swa_cache", None)
            get_swa_fn = getattr(kv_mgr, "get_swa_buffer", None)
            from .projection import _sm103_norm_quant_supported

            if (
                latent_mxfp8
                and not self.rotary_emb.is_neox
                and self.backend.swa_cache_format == "swa"
                and self.layer.mode in (CSA2Mode.SWA, CSA2Mode.REUSE)
                and attn_metadata.num_ctx_tokens == shape[0]
                and callable(has_swa_fn)
                and callable(get_swa_fn)
                and has_swa_fn(self.layer.layer_idx)
                and _sm103_norm_quant_supported(hidden_states.device)
                and self.layer.layer_idx >= getattr(attn_metadata, "csa2_query_layer_start", 0)
                and self.layer.layer_idx > getattr(attn_metadata, "_csa2_last_layer", -1)
            ):
                attn_metadata.resolve_swa_slots()
                swa_publish_target = (
                    get_swa_fn(self.layer.layer_idx),
                    attn_metadata.csa2_swa_write_slots[self.layer.layer_idx],
                )
            # Only the index-Q projection reads the normalized latent, as MXFP8 operands.
            swa_pub_flag = [False]
            qr, _, swa = self._project_prefill_query_and_swa(
                hidden_states,
                positions=positions,
                quant_q=quant_q,
                q_out=q,
                fp8_only=unit_q,
                latent_mxfp8=latent_mxfp8,
                swa_publish_target=swa_publish_target,
                swa_published_flag=swa_pub_flag,
                prequantized=hidden_states_mxfp8,
            )
            swa_fused_done = swa_pub_flag[0]
            if swa_fused_done:
                attn_metadata.enter_layer(self.layer)
        else:
            fp8_query = self._fp8_query_request(hidden_states, positions, attn_metadata, direct)
            qr, q, swa = self._project_query_and_swa(
                hidden_states,
                decode_only=attn_metadata.num_ctx_tokens == 0,
                query_stream=self.aux_stream if query_overlap else None,
                late_stream=self.aux_stream if late_query else None,
                fp8_query=fp8_query,
                prequantized=hidden_states_mxfp8,
                swa_ready=self._qkv_done if publish_rows else None,
                smem_carveout=projection_carveout,
            )
            if publish_rows:
                self._publish_rows(attn_metadata, swa, positions, compressed_positions, auxiliary)
            if fp8_query is not None and fp8_query.applied:
                # Staging reads only the E4M3 Q; this BF16 Q keeps the shapes and is never read.
                quant_q = fp8_query.quant_q
                q_amax = fp8_query.word
                q = torch.empty(quant_q.shape, dtype=self.dtype, device=quant_q.device)
        # A small PrimTS decode step reads only the unit-scale E4M3 Q, which one launch rotates
        # and converts; the BF16 Q stays as projected.
        small_step = not (
            fused_query or quant_q is not None or direct
        ) and self._prims_ts_small_step(q, positions, attn_metadata)
        small_q = (
            torch.empty(
                (q.shape[0], self.num_heads_tp * self.qk_head_dim),
                dtype=torch.float8_e4m3fn,
                device=q.device,
            )
            if small_step
            else None
        )
        # CSA2 never applies V4's projected-Q per-head normalization.
        with torch.cuda.stream(self.aux_stream if query_overlap or late_query else None):
            q = q.reshape(-1, self.num_heads_tp, self.qk_head_dim)
            if small_q is not None:
                from .projection import gptj_rope_e4m3_small_m

                gptj_rope_e4m3_small_m(
                    q,
                    positions.reshape(-1),
                    self.rotary_emb.rotary_cos_sin,
                    small_q,
                    scale_exponent=q_fp8_scale_exponent(),
                )
                quant_q = small_q
            elif not fused_query and quant_q is None and not direct:
                word = (
                    self._q_amax_word(q.device)
                    if self._stages_native_fp8_generation(attn_metadata)
                    else None
                )
                q, raised = self._rope_query(q, positions, word)
                if raised:
                    q_amax = word
            if query_overlap:
                self._prepare_done.record()
                touched = self._touch_output_weights(q.shape[0])
            elif late_query:
                if publish_rows:
                    self._rows_done.wait()
                self._query_done.record()
        if query_overlap or late_query:
            q.record_stream(torch.cuda.current_stream(hidden_states.device))
        if swa is None:
            swa = self.wkv(hidden_states)
        swa_transform = None
        if self.rotary_emb.is_neox:
            swa = self._rope(self.kv_norm(swa).unsqueeze(1), positions, 1).squeeze(1)
        else:
            swa_transform = self._row_transform(
                positions, norm=(self.kv_norm.weight, self.kv_norm.variance_epsilon)
            )
        main_transform, index_transform = self.global_transforms(compressed_positions)
        index_q, index_q_scale = self._project_index_q(qr, positions)
        if overlap:
            # The cache write needs the compressor's rows (and the index weights unless they
            # were split onto the second side stream, which the indexer joins: ``index_ready``).
            self._prepare_done.wait()
            if publish_rows and self.layer.mode == CSA2Mode.FULL:
                # The indexer scores this step's index rows.
                self._rows_done.wait()
            current = torch.cuda.current_stream(hidden_states.device)
            for tensor in auxiliary:
                if tensor is not None:
                    tensor.record_stream(current)
        else:
            auxiliary = self._prepare_auxiliary(
                hidden_states,
                global_source,
                compression,
                compressed_positions,
                skip_global=precomputed,
                global_source_indices=gi,
            )
        index_weights, main_kv, index_k = auxiliary
        from tensorrt_llm._torch.attention.backends.interface import (
            AttentionForwardArgs,
            AttentionInputType,
        )

        # Only the actual packed path can consume these fields. Keep the
        # established grouped128 inverse-RoPE/FP8 quantizer preferred.
        inverse_rope_applied = (
            self.backend.sparse_params.fuse_packed_output_rope
            and self.backend.sparse_params.use_packed_sparse_attention
            and not self.inverse_rotary_emb.is_neox
            and not self._o_a_fp8_block128
            and self._o_a_mxfp8_scale is None
        )
        # A context-only batch run by the fused context kernel gets the grouped128 inverse-RoPE/FP8
        # projection input straight from that kernel (data, scale, positions, cos/sin).
        output_fp8 = None
        if (
            native_context
            and self._o_a_fp8_block128
            and self.o_a_proj.dtype == torch.float8_e4m3fn
            and not self.inverse_rotary_emb.is_neox
        ):
            from tensorrt_llm._torch.attention.mla import _is_cute_dsl_fp8_bmm_available

            if _is_cute_dsl_fp8_bmm_available():
                width = self.num_heads_tp // self.n_local_groups * self.qk_head_dim
                output_fp8 = (
                    *_o_a_input_buffers(q.device, self.n_local_groups, q.shape[0], width),
                    positions.reshape(-1),
                    self.inverse_rotary_emb.rotary_cos_sin,
                )
        from .backend import CSA2TrtllmAttention

        backend = self.backend
        native_mxfp8 = (
            native_context
            and self.projection_quantization == "mxfp8"
            and not self._o_a_fp8_block128
            and self.o_a_proj_scale is not None
            and not inverse_rope_applied
            and not self.inverse_rotary_emb.is_neox
            and positions.is_contiguous()
            and isinstance(backend, CSA2TrtllmAttention)
            and backend.fused_context_writes_mxfp8(unit_q, self.n_local_groups, q.get_device())
        )
        # Native SWA context, fused decode, gen_fmha and compatible PrimTS plans can write
        # MXFP8 projection inputs. Only consume the buffers when the writer marks them ready.
        output_mxfp8 = None
        if (
            not self._small_m(q.shape[0])
            and (native_mxfp8 or getattr(self, "_o_a_mxfp8_scale", None) is not None)
            and not self.inverse_rotary_emb.is_neox
            and positions.dtype == torch.int32
            and (
                native_mxfp8
                or (
                    attn_metadata.num_ctx_tokens == 0
                    and not direct
                    and (
                        self.backend.fused_decode
                        if not gen_fmha
                        else self.n_local_groups == 8 and positions.is_contiguous()
                    )
                )
                or (
                    (
                        (0 < attn_metadata.num_ctx_tokens == q.shape[0] and not native_context)
                        or (attn_metadata.num_ctx_tokens == 0 and positions.is_contiguous())
                    )
                    and self._compute.takes_mxfp8_output
                    and not inverse_rope_applied
                    # Only plans whose schedule can store it get the buffers; the others write BF16.
                    and self._compute.writes_mxfp8_output(
                        q.device, q.shape[0], _SWA_TILE + pad_up(extra_width, 128)
                    )
                )
            )
        ):
            groups, _, depth = self.o_a_proj.shape
            output_mxfp8 = (
                q.new_empty((groups, q.shape[0], depth), dtype=torch.float8_e4m3fn),
                q.new_empty(groups * pad_up(q.shape[0], 128) * depth // 32, dtype=torch.uint8),
                positions.reshape(-1),
                self.inverse_rotary_emb.rotary_cos_sin,
            )
        elif (
            native_context
            # The stored 32-block O-A on the MXFP8 O-A paths (its small-M codes exist).
            and self._o_a_lowm_scale is not None
            and self.o_a_proj.shape[::2] == (8, 4096)
            and (self.qk_nope_head_dim, self.qk_rope_head_dim) == (448, 64)
            and not self.inverse_rotary_emb.is_neox
            and positions.dtype in (torch.int32, torch.int64)
            and not self._small_m_o_a_fits(q, positions)
            # E4M3 tiles of at most 128 keys belong to the SM103 engine and the native branch above.
            and not (
                quant_q is not None
                and isinstance(backend, CSA2TrtllmAttention)
                and backend.fused_context_writes_mxfp8(True, self.n_local_groups, q.get_device())
            )
        ):
            # The fused context kernel writes the grouped MXFP8 O-A input of the stored 32-block
            # weights, which the BF16 output would otherwise take through inverse_rope_mxfp8.
            groups, _, depth = self.o_a_proj.shape
            output_mxfp8 = (
                *_o_a_input_buffers(q.device, groups, q.shape[0], depth, mxfp8=True),
                positions.reshape(-1).contiguous(),
                self.inverse_rotary_emb.rotary_cos_sin,
            )
        prefetch_ctas = (
            self._output_prefetch_ctas(q.shape[0])
            if output_mxfp8 is not None
            and not native_context
            and not gen_fmha
            and self.backend.fused_decode
            and do_multi_stream()
            else 0
        )
        if prefetch_ctas and self._prefetch_events is None:
            self._prefetch_events = (torch.cuda.Event(), torch.cuda.Event())
        rotated_back = direct and self._o_a_takes_rotated_back(q, positions)
        direct_h8_mxfp8 = None
        o_a_mxfp8_scale = getattr(self, "_o_a_mxfp8_scale", None)
        fp8_alpha = getattr(self, "_fp8_alpha", None)
        if (
            direct
            and self._compute_helper is None
            and getattr(self.backend, "swa_cache_format", None) == "swa"
            and getattr(self.backend, "compute_backend", "trtllm") != "prims_ts"
            and not rotated_back
            and attn_metadata.num_ctx_tokens == 0
            and q.dtype == torch.bfloat16
            and extra_width in (0, 512)
            and o_a_mxfp8_scale is not None
            and fp8_alpha is not None
            and (
                self.num_heads_tp,
                self.n_local_groups,
                self.qk_head_dim,
                self.qk_nope_head_dim,
                self.qk_rope_head_dim,
                *self.o_a_proj.shape[::2],
                self.layout.window_size,
            )
            == (8, 1, 512, 448, 64, 1, 4096, 128)
            and not self.inverse_rotary_emb.is_neox
            and self._rope_tables_match()
            and positions.dtype == torch.int32
            and positions.reshape(-1).is_contiguous()
            and not self._small_m_o_a_fits(q, positions)
        ):
            from .direct_decode import h8_sm103_enabled
            from .projection import grouped_output_mxfp8_ready

            if h8_sm103_enabled(q.get_device()) and grouped_output_mxfp8_ready(
                q.device,
                q.shape[0],
                self.o_a_proj,
                o_a_mxfp8_scale,
                fp8_alpha,
                self._o_b_quantizes_mxfp8(),
            ):
                direct_h8_mxfp8 = (
                    q.new_empty((1, q.shape[0], 4096), dtype=torch.float8_e4m3fn),
                    q.new_empty(pad_up(q.shape[0], 128) * 128, dtype=torch.uint8),
                )
        state = CSA2ForwardState(
            metadata=attn_metadata,
            swa_kv=swa,
            index_q=index_q,
            index_q_scale=index_q_scale,
            index_weights=index_weights,
            main_kv=main_kv,
            index_k=index_k,
            swa_transform=swa_transform,
            main_transform=main_transform,
            index_transform=index_transform,
            index_ready=index_ready,
            output_position_ids=positions if inverse_rope_applied else None,
            output_rotary_cos_sin=self.inverse_rotary_emb.rotary_cos_sin
            if inverse_rope_applied
            else None,
            output_fp8=output_fp8,
            output_mxfp8=output_mxfp8,
            direct_h8_mxfp8=direct_h8_mxfp8,
            query_rope=(positions.reshape(-1), self.rotary_emb.rotary_cos_sin) if direct else None,
            output_rope=rotated_back,
            decode_start=self._prefetch_events[0] if prefetch_ctas else None,
            rows_published=publish_rows or swa_fused_done,
        )
        if (
            output_fp8 is not None
            or (output_mxfp8 is not None and 0 < attn_metadata.num_ctx_tokens == q.shape[0])
            or direct_h8_mxfp8 is not None
        ):
            # The fused context kernel, a PrimTS context plan offered the grouped MXFP8 O-A
            # input (only plans that write it are), or the H8 MXFP8 kernel writes the O-A input
            # instead of the BF16 output.
            output = _unwritten_rows(q.device, q.shape[0], q[0].numel()).view(q.shape)
        else:
            output = torch.empty_like(q, memory_format=torch.contiguous_format)
        # One complete call per real phase. PrimTS reads persistent packed KV;
        # native context can share converted rows rather than expand per query.
        for start, end in (
            (0, attn_metadata.num_ctx_tokens),
            (attn_metadata.num_ctx_tokens, q.shape[0]),
        ):
            if start == end:
                continue
            tile = q[start:end]
            # Generation tiles the direct decode does not take read the packed pools with the
            # fused decode kernel, without staging.
            fused = (
                start >= attn_metadata.num_ctx_tokens
                and not direct
                and not gen_fmha
                and self.backend.fused_decode
            )
            metadata = None if fused else self._tile_metadata(attn_metadata, tile, start)
            args = AttentionForwardArgs(
                attention_input_type=(
                    AttentionInputType.context_only
                    if metadata is not None and metadata.num_contexts
                    else AttentionInputType.generation_only
                ),
                attention_sinks=self.attn_sink,
                output=None if direct_h8_mxfp8 is not None else output[start:end].flatten(1),
                sparse_backend_args=CSA2BackendForwardArgs(
                    swa_cache_format=self.backend.swa_cache_format,
                    state=state,
                    query_start=start,
                    query_ready=(
                        self._prepare_done
                        if query_overlap
                        else self._query_done
                        if late_query
                        else None
                    ),
                    late_query_ready=query_overlap,
                    selection_ready=self._selection_start if early_selection else None,
                    projected_quant_q=(
                        quant_q[start:end] if quant_q is not None and start == 0 else None
                    ),
                    projected_q_unit_scale=unit_q,
                    projected_q_amax=q_amax,
                ),
            )
            if fused:
                self.backend.forward_fused_decode(tile, args)
            elif self.backend.sparse_params.use_packed_sparse_attention:
                self.backend.forward_packed(tile.flatten(1), metadata, args)
            elif (
                self._compute_helper is not None
                and not direct
                # A context tile the fused context kernel serves runs it under PrimTS too.
                and not self.backend.runs_fused_context(metadata)
            ):
                compute = (
                    self._compute_helper.forward_context
                    if metadata.num_contexts
                    else self._compute_helper.forward_generation
                )
                compute(tile.flatten(1), metadata, args)
            else:
                self.backend.forward(tile.flatten(1), None, None, metadata, forward_args=args)
        if prefetch_ctas:
            self._prefetch_output_weights(prefetch_ctas)
        if out is not None:
            streamk_mhc = None
        if state.output_fp8_written:
            projected = self._project_output(
                output, positions, prequantized=output_fp8[:2], out=out, streamk_mhc=streamk_mhc
            )
        elif native_mxfp8 and state.output_mxfp8_written:
            projected = self._project_grouped_mxfp8(output, output_mxfp8[:2])
        # Every writer of the MXFP8 input says so; otherwise the attention wrote the BF16 output.
        elif (output_mxfp8 is not None and state.output_mxfp8_written) or (
            direct_h8_mxfp8 is not None
        ):
            preq = direct_h8_mxfp8 if direct_h8_mxfp8 is not None else output_mxfp8[:2]
            projected = self._project_output_mxfp8(
                output, positions, prequantized=preq, out=out, streamk_mhc=streamk_mhc
            )
            if projected is None:
                raise RuntimeError(
                    "Warm up the CSA2 grouped o_a projection before CUDA Graph capture"
                )
        else:
            if output.stride(0) == 0:
                raise RuntimeError("CSA2 fused context kernel did not write the O-A input")
            projected = self._project_output(
                output,
                positions,
                inverse_rope_applied=inverse_rope_applied,
                rotated_back=rotated_back,
                streamk_mhc=streamk_mhc,
            )
            if touched:
                torch.cuda.current_stream(hidden_states.device).wait_event(self._touch_done)
        if prefetch_ctas:
            torch.cuda.current_stream(hidden_states.device).wait_event(self._prefetch_events[1])
        if out is None or projected is out:
            return projected
        assert isinstance(projected, torch.Tensor)
        return out.copy_(projected)
