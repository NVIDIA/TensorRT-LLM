# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: Nemotron-3 Ultra 550B-A55B NVFP4 / sm_100 / dep4 -- self-contained modeling code.

A 108-block hybrid stack (48 Mamba2, 12 attention, 48 LatentMoE blocks, the order
read from the checkpoint's `layers_block_type`), every block pre-normed with its
own RMSNorm and added back to a bf16 residual stream:

* Mamba2: FP8 `in_proj` -> depthwise causal conv + SiLU over x|B|C -> SSD scan
  (chunked on context rows, one recurrence step on generation rows) -> gated
  grouped RMSNorm (gate before the norm) -> FP8 `out_proj`.
* attention: BF16 GQA with no positional encoding at all, FP8 KV cache.
* LatentMoE: an fp32 sigmoid router with a selection-only correction bias over
  the full hidden state; the 512 NVFP4 relu2 experts run in a 2048-wide latent
  space between two BF16 projections; an FP8 relu2 shared expert runs on the full
  hidden state beside them.

Each attention-DP rank runs its local requests through complete Attention,
Mamba and shared-expert blocks. Routed experts gather padded request rows
across the four ranks and reduce-scatter their latent contributions to the
request owner.

Each target is self-contained: it holds the per-layer weight views it reads,
passes every argument to every op at the call site, and shares no code with the
other targets.
"""

import os
from typing import TYPE_CHECKING, NamedTuple

import torch
from flashinfer.mamba import selective_state_update as flashinfer_ssu
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.distributed import allgather as allgather_payloads
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._router_index import (
    disable_v2_by_default,
    step_contract_enabled,
)
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (  # noqa: E501
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.gemm.cublas_scaled_mm import (  # noqa: E501
    cublas_scaled_mm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.moe.cute_dsl_nvfp4_moe_relu2 import (  # noqa: E501
    cute_dsl_nvfp4_moe_relu2,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.moe.fp4_block_scale_moe_relu2 import (  # noqa: E501
    ACT_TYPE_RELU2,
    fp4_block_scale_moe_relu2,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.norm.moe_add_rmsnorm import (
    can_fuse_moe_add_rmsnorm,
    moe_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.norm.rms_norm_gated_grouped import (  # noqa: E501
    rms_norm_gated_grouped,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.quantization.relu2_static_fp8 import (  # noqa: E501
    relu2_static_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.quantization.static_quantize_e4m3_per_tensor import (  # noqa: E501
    static_quantize_e4m3_per_tensor,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.cake_ssd_fp32 import (
    cake_ssd_fp32,  # noqa: E501
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.causal_conv1d_fwd import (  # noqa: E501
    causal_conv1d_fwd,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.causal_conv1d_update import (  # noqa: E501
    causal_conv1d_update,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.gather_initial_state_fp32 import (  # noqa: E501
    gather_initial_state_fp32,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.mamba_chunk_scan_combined import (  # noqa: E501
    mamba_chunk_scan_combined,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.selective_state_update import (  # noqa: E501
    selective_state_update,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.stochastic_state_store import (  # noqa: E501
    stochastic_state_store,
)
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.models.modeling_utils import DecoderModel
from tensorrt_llm._torch.modules.mamba.cache_manager import Mamba2LayerCache
from tensorrt_llm._torch.modules.mamba.causal_conv1d_triton import (
    causal_conv1d_update as verify_conv1d,
)
from tensorrt_llm._torch.modules.mamba.replay_selective_state_update import (
    replay_selective_state_update,
)
from tensorrt_llm._torch.modules.mamba.selective_state_update import (
    selective_state_update as verify_ssm,
)
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.logger import logger

from ..adp_moe_config import compact_moe_enabled
from ..adp_moe_layout import (
    AdpMoeLayout,
    gather_compact_moe_payloads,
    make_adp_moe_layout,
    restore_padded_moe_partials,
)
from . import weights as _weights
from .attention import ATTENTION_CONSTANTS, attention_step_args

if TYPE_CHECKING:
    from .breakable import BreakablePrefillTarget

# GB200 and B200 expose this compute capability.
_SM = (10, 0)

# Pre-routed: ids and weights come from the router below, so the runner's own routing
# never runs. The autotuner's warm-up still builds a dummy routing of this family
# (DeepSeekV3), which is why n_group / topk_group / routed_scaling_factor are numbers.
_ROUTING_DEEPSEEK_V3 = 2
# The runner reads the activation block scales as a linear buffer, not 128x4.
_SF_LINEAR = False
# An empty slot in the recurrent-state pools (padding rows of a captured batch).
_PAD_SLOT_ID = -1
_DT_LIMIT = (0.0, float("inf"))
# Keep fused producers and Cake within their common context-token envelope.
_FUSED_CONTEXT_MAX_TOKENS = 16384


class _Mamba(NamedTuple):
    """One Mamba2 block's weights, as the views the ops read."""

    in_w: torch.Tensor
    in_is: torch.Tensor
    in_ws: torch.Tensor
    conv_w: torch.Tensor
    conv_b: torch.Tensor
    A: torch.Tensor
    A_hd: torch.Tensor
    D: torch.Tensor
    D_hd: torch.Tensor
    D_cake: torch.Tensor | None
    dt_bias: torch.Tensor
    dt_bias_hd: torch.Tensor
    gnorm: torch.Tensor
    out_w: torch.Tensor
    out_is: torch.Tensor
    out_ws: torch.Tensor


class _Attention(NamedTuple):
    qkv: torch.Tensor
    o: torch.Tensor


class _Moe(NamedTuple):
    gate: torch.Tensor
    gate_bias: torch.Tensor
    fc1_lat: torch.Tensor
    fc2_lat: torch.Tensor
    sh_up: torch.Tensor
    sh_up_is: torch.Tensor
    sh_up_ws: torch.Tensor
    sh_down: torch.Tensor
    sh_down_is: torch.Tensor
    sh_down_ws: torch.Tensor
    fc1_w: torch.Tensor
    fc1_s: torch.Tensor
    fc2_w: torch.Tensor
    fc2_s: torch.Tensor
    x_global_scale: torch.Tensor
    out1_scale: torch.Tensor
    out1_gate_scale: torch.Tensor
    out2_scale: torch.Tensor


class _Bound(NamedTuple):
    """Everything taken off one KV cache manager: the attention layers' pool rows and the
    mamba layers' conv and SSM state pools."""

    cm: object
    pool_row: dict
    conv: dict
    ssm: dict
    verify_states: dict[int, Mamba2LayerCache]
    stochastic_rounding: bool
    philox_rounds: int
    seed_base: int


def _dp_pad_rows(md: AttentionMetadata, num_tokens: int, rank: int) -> int:
    counts = [int(count) for count in md.all_rank_num_tokens]
    assert len(counts) == 4 and counts[rank] == num_tokens, (
        f"ADP rank {rank} has {num_tokens} tokens, but metadata reports {counts}"
    )
    return max(counts) - num_tokens


def _cute_dsl_experts(
    layer: _Moe,
    quantized: torch.Tensor,
    scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    dims,
) -> torch.Tensor:
    """This rank's local expert window over pre-routed NVFP4 latent rows."""
    return cute_dsl_nvfp4_moe_relu2(
        hidden_states=quantized,
        hidden_states_scale=scales,
        topk_ids=topk_ids.to(torch.int32),
        topk_weights=topk_weights.to(torch.float32),
        fc1_w=layer.fc1_w,
        fc1_s=layer.fc1_s,
        fc1_alpha=layer.out1_gate_scale,
        fc2_w=layer.fc2_w,
        fc2_s=layer.fc2_s,
        fc2_alpha=layer.out2_scale,
        fc2_global_scale=layer.out1_scale[:1],
        num_experts=dims.num_experts,
        top_k=dims.top_k,
        local_expert_offset=dims.expert_offset,
        local_num_experts=dims.local_experts,
    )


def _compact_routed_experts(
    layer: _Moe, x: torch.Tensor, dims, mapping, *, layout: AdpMoeLayout | None = None
) -> torch.Tensor:
    """Route and quantize local padded rows before gathering the compact payloads."""
    logits = cublas_mm(x, layer.gate, out_dtype=torch.float32)
    topk_weights, topk_ids = noaux_tc_op(
        logits, layer.gate_bias, 1, 1, dims.top_k, dims.routed_scale
    )
    latent = cublas_mm(x, layer.fc1_lat)
    quantized, scales = fp4_quantize(
        latent, layer.x_global_scale, _weights.SF_BLOCK, False, _SF_LINEAR
    )
    payloads = [
        quantized.view(torch.uint8),
        scales.view(torch.uint8).view(x.shape[0], -1),
        topk_ids.to(torch.int32),
        topk_weights.to(torch.float32),
    ]
    if layout is None:
        quantized, scales, topk_ids, topk_weights = allgather_payloads(
            payloads, mapping, dim=0, sizes=None
        )
    else:
        quantized, scales, topk_ids, topk_weights = gather_compact_moe_payloads(
            payloads, layout, mapping
        )
    pieces = [
        _cute_dsl_experts(layer, q, sf, ids, weights, dims)
        for q, sf, ids, weights in zip(
            quantized.split(8192),
            scales.split(8192),
            topk_ids.split(8192),
            topk_weights.split(8192),
        )
    ]
    partial = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
    if layout is not None:
        partial = restore_padded_moe_partials(partial, layout)
        logger.info_once(
            "Ultra Modeling V2 ADP4 unpadded prefill MoE executed: "
            f"counts={layout.counts}, padded_rows={4 * layout.max_rows}, "
            f"expert_rows={layout.total_rows}",
            key="ultra_adp4_unpadded_prefill_moe_executed",
        )
    return partial


def _routed_experts(layer: _Moe, x: torch.Tensor, dims, backend: str) -> torch.Tensor:
    """Run the local EP window over gathered rows in bounded workspace chunks."""
    pieces = []
    for chunk in x.split(8192):
        logits = cublas_mm(chunk, layer.gate, out_dtype=torch.float32)
        topk_weights, topk_ids = noaux_tc_op(
            logits, layer.gate_bias, 1, 1, dims.top_k, dims.routed_scale
        )
        latent = cublas_mm(chunk, layer.fc1_lat)
        quantized, scales = fp4_quantize(
            latent, layer.x_global_scale, _weights.SF_BLOCK, False, _SF_LINEAR
        )
        if backend == "CUTEDSL":
            pieces.append(_cute_dsl_experts(layer, quantized, scales, topk_ids, topk_weights, dims))
            continue
        routed = fp4_block_scale_moe_relu2(
            routing_logits=None,
            routing_bias=None,
            hidden_states=quantized,
            hidden_states_scale=scales.view(torch.float8_e4m3fn),
            gemm1_weights=layer.fc1_w,
            gemm1_weights_scale=layer.fc1_s,
            gemm1_bias=None,
            gemm1_alpha=None,
            gemm1_beta=None,
            gemm1_clamp_limit=None,
            gemm2_weights=layer.fc2_w,
            gemm2_weights_scale=layer.fc2_s,
            gemm2_bias=None,
            output1_scale_scalar=layer.out1_scale,
            output1_scale_gate_scalar=layer.out1_gate_scale,
            output2_scale_scalar=layer.out2_scale,
            num_experts=dims.num_experts,
            top_k=dims.top_k,
            n_group=1,
            topk_group=1,
            intermediate_size=dims.moe_inter,
            local_expert_offset=dims.expert_offset,
            local_num_experts=dims.local_experts,
            routed_scaling_factor=dims.routed_scale,
            routing_method_type=_ROUTING_DEEPSEEK_V3,
            do_finalize=True,
            act_type=ACT_TYPE_RELU2,
            topk_weights=topk_weights.to(torch.bfloat16),
            topk_ids=topk_ids.to(torch.int32),
        )[0]
        pieces.append(routed)
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)


def _rounding_seeds(
    bound: _Bound, num_layers: int, phases: int, device: torch.device
) -> torch.Tensor | None:
    if not bound.stochastic_rounding:
        return None
    # CUDA Graph replays advance PyTorch's CUDA generator. Each rank has a
    # separate seed range, and each layer and writeback phase gets its own draw.
    return torch.randint(
        bound.seed_base,
        bound.seed_base + (1 << 60),
        (num_layers, phases),
        dtype=torch.int64,
        device=device,
    )


def _rounding_args(rand_seed: torch.Tensor | None, philox_rounds: int) -> dict:
    if rand_seed is None:
        return {}
    return {"rand_seed": rand_seed, "philox_rounds": philox_rounds}


def _verify_mamba(
    xbc: torch.Tensor,
    dt: torch.Tensor,
    layer: _Mamba,
    bound: _Bound,
    layer_idx: int,
    state_indices: torch.Tensor,
    attn_metadata: AttentionMetadata,
    out: torch.Tensor,
    dims,
    rand_seed: torch.Tensor | None,
) -> None:
    """Verify the candidate tokens and record state for the next accepted prefix."""
    batch = state_indices.numel()
    width = xbc.shape[0] // batch
    cache = bound.verify_states[layer_idx]
    intermediate_slots = bound.cm.intermediate_state_indices[:batch]
    xbc = verify_conv1d(
        xbc.reshape(batch, width, dims.conv_r).transpose(1, 2),
        bound.conv[layer_idx],
        layer.conv_w,
        layer.conv_b,
        activation="silu",
        conv_state_indices=state_indices,
        intermediate_conv_window=cache.intermediate_conv_window,
        intermediate_state_indices=intermediate_slots,
        pad_slot_id=_PAD_SLOT_ID,
    ).transpose(1, 2)
    intermediate_ssm = cache.intermediate_ssm
    if rand_seed is not None and intermediate_ssm is not None:
        # FlashInfer's verify kernels require dense channel dimensions.
        xbc = xbc.contiguous()
        # FlashInfer requires dt, D and dt_bias to share a dtype.
        dt = dt.to(layer.D.dtype)
    inner, group_width = dims.d_inner_r, dims.gn_r
    heads, head_dim = dims.heads_r, dims.head_dim_ssm
    groups, state_size = dims.groups_r, dims.ssm_state
    x = xbc[..., :inner].reshape(batch, width, heads, head_dim)
    dt = dt.reshape(batch, width, heads, 1).expand(batch, width, heads, head_dim)
    b = xbc[..., inner : inner + group_width].reshape(batch, width, groups, state_size)
    c = xbc[..., inner + group_width :].reshape(batch, width, groups, state_size)
    out = out.view(batch, width, heads, head_dim)
    state = bound.ssm[layer_idx]
    if intermediate_ssm is None:
        # Replay work items are already packed by generation row. The replay slots
        # can come from a separate pool, even when the recurrent state is shared.
        mm = attn_metadata.mamba_metadata
        nc = attn_metadata.num_contexts
        replay_selective_state_update(
            state,
            cache.old_x,
            cache.old_B,
            cache.old_dt,
            cache.old_dA_cumsum,
            cache.cache_buf_idx,
            cache.prev_num_accepted_tokens,
            x,
            dt,
            layer.A_hd,
            b,
            c,
            out,
            n_writes=mm.replay_n_writes,
            replay_work_items=mm.replay_work_items[:batch],
            state_batch_indices=state_indices,
            replay_batch_indices=mm.replay_state_indices[nc : nc + batch],
            D=layer.D_hd,
            dt_bias=layer.dt_bias_hd,
            dt_softplus=True,
            rand_seed=rand_seed,
            philox_rounds=bound.philox_rounds,
        )
        return

    update = verify_ssm if rand_seed is None else flashinfer_ssu
    update(
        state,
        x,
        dt,
        layer.A_hd,
        b,
        c,
        D=layer.D_hd,
        dt_bias=layer.dt_bias_hd,
        dt_softplus=True,
        state_batch_indices=state_indices,
        pad_slot_id=_PAD_SLOT_ID,
        out=out,
        disable_state_update=True,
        intermediate_states_buffer=intermediate_ssm,
        intermediate_state_indices=intermediate_slots,
        cache_steps=intermediate_ssm.shape[1],
        **_rounding_args(rand_seed, bound.philox_rounds),
    )


def _layer_views(core) -> list:
    """Per block, the views its forward reads, and the *next* block's input norm (the
    final norm after the last block) as the second element."""
    w = core.w
    d = core.dims
    hd = d.head_dim_ssm
    st = d.ssm_state
    views = []
    for i, kind in enumerate(d.kinds):
        if kind == "mamba":
            A = w[f"l{i}_A"]
            D = w[f"l{i}_D"]
            dtb = w[f"l{i}_dt_bias"]
            L = _Mamba(
                in_w=w[f"l{i}_in_proj_w"].t(),
                in_is=w[f"l{i}_in_proj_is"],
                in_ws=w[f"l{i}_in_proj_ws"],
                conv_w=w[f"l{i}_conv_w"],
                conv_b=w[f"l{i}_conv_b"],
                A=A,
                # The decode step reads per-(head, dim, state) A and per-(head, dim) D and
                # dt_bias; broadcast views, no copies.
                A_hd=A[:, None, None].expand(d.heads_r, hd, st),
                D=D,
                D_hd=D[:, None].expand(d.heads_r, hd),
                D_cake=core.cake_d.get(i),
                dt_bias=dtb,
                dt_bias_hd=dtb[:, None].expand(d.heads_r, hd),
                gnorm=w[f"l{i}_gnorm"],
                out_w=w[f"l{i}_out_proj_w"].t(),
                out_is=w[f"l{i}_out_proj_is"],
                out_ws=w[f"l{i}_out_proj_ws"],
            )
        elif kind == "attention":
            L = _Attention(qkv=w[f"l{i}_qkv_w"].t(), o=w[f"l{i}_o_w"].t())
        else:
            assert kind == "moe", kind
            fc1_is = w[f"l{i}_ex_fc1_is"]
            fc2_is = w[f"l{i}_ex_fc2_is"]
            fc1_ws2 = w[f"l{i}_ex_fc1_ws2"]
            fc2_ws2 = w[f"l{i}_ex_fc2_ws2"]
            L = _Moe(
                gate=w[f"l{i}_gate_w"].t(),
                gate_bias=w[f"l{i}_gate_b"],
                fc1_lat=w[f"l{i}_fc1_lat_w"].t(),
                fc2_lat=w[f"l{i}_fc2_lat_w"].t(),
                sh_up=w[f"l{i}_sh_up_w"].t(),
                sh_up_is=w[f"l{i}_sh_up_is"],
                sh_up_ws=w[f"l{i}_sh_up_ws"],
                sh_down=w[f"l{i}_sh_down_w"].t(),
                sh_down_is=w[f"l{i}_sh_down_is"],
                sh_down_ws=w[f"l{i}_sh_down_ws"],
                fc1_w=w[f"l{i}_ex_fc1_w"],
                fc1_s=w[f"l{i}_ex_fc1_s"].view(torch.float8_e4m3fn),
                fc2_w=w[f"l{i}_ex_fc2_w"],
                fc2_s=w[f"l{i}_ex_fc2_s"].view(torch.float8_e4m3fn),
                # FC1's activation global scale is one value per layer (asserted at load).
                x_global_scale=(1.0 / fc1_is[:1]).contiguous(),
                # The relu2 FC1 epilogue is C = out1 * relu(out1_gate * acc)^2: out1_gate
                # dequantizes FC1 (input scale x the expert's weight global scale) before
                # the activation, out1 is FC2's input quantization only. The SwiGlu
                # convention (out1 = out1_gate / FC2 input scale) zeroes this layer.
                out1_scale=(1.0 / fc2_is).contiguous(),
                out1_gate_scale=(fc1_is * fc1_ws2).contiguous(),
                out2_scale=(fc2_is * fc2_ws2).contiguous(),
            )
        nxt = w[f"l{i + 1}_norm"] if i + 1 < d.num_layers else w["final_norm"]
        views.append((L, nxt))
    return views


class NemotronUltraDep4ModelingV2(DecoderModel):
    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        requested = str(model_config.moe_backend_requested).upper()
        self.moe_backend = "CUTEDSL" if requested == "CUTEDSL" else "TRTLLM"
        self.compact_moe = compact_moe_enabled(self.moe_backend)
        self.unpad_prefill_moe = os.environ.get("TRTLLM_ULTRA_ADP4_UNPAD_MOE", "0") == "1"
        self.mamba_norm_fp8 = os.environ.get("TRTLLM_ULTRA_MAMBA_NORM_FP8", "0") == "1"
        self.shared_relu2_fp8 = os.environ.get("TRTLLM_ULTRA_SHARED_RELU2_FP8", "0") == "1"
        default_fusion = "1" if self.moe_backend == "CUTEDSL" else "0"
        self.moe_output_fusion = (
            os.environ.get("TRTLLM_ULTRA_MOE_OUTPUT_FUSION", default_fusion) == "1"
        )
        self.ssm_init_fusion = os.environ.get("TRTLLM_ULTRA_SSM_INIT_FUSION", "0") == "1"
        self.cake_ssd = os.environ.get("TRTLLM_ULTRA_CAKE_SSD", "0") == "1"
        self.cake_d: dict[int, torch.Tensor] = {}
        if self.compact_moe and self.moe_backend != "CUTEDSL":
            raise ValueError("Ultra ADP4 compact MoE exchange requires the CUTEDSL backend")
        if self.unpad_prefill_moe and not self.compact_moe:
            raise ValueError("Ultra ADP4 unpadded prefill MoE requires compact MoE exchange")
        if self.unpad_prefill_moe and mpi_disabled():
            raise ValueError(
                "Ultra ADP4 unpadded prefill MoE is validated with MPI collectives only"
            )
        logger.info(f"Ultra Modeling V2 ADP4 MoE backend={self.moe_backend}")
        logger.info(f"Ultra Modeling V2 ADP4 unpad_prefill_moe={self.unpad_prefill_moe}")
        logger.info(
            f"Ultra Modeling V2 ADP4 mamba_norm_fp8={self.mamba_norm_fp8}, "
            f"shared_relu2_fp8={self.shared_relu2_fp8}"
        )
        logger.info(f"Ultra Modeling V2 ADP4 moe_output_fusion={self.moe_output_fusion}")
        logger.info(f"Ultra Modeling V2 ADP4 ssm_init_fusion={self.ssm_init_fusion}")
        logger.info(f"Ultra Modeling V2 ADP4 cake_ssd={self.cake_ssd}")
        self.dims = _weights.MODEL_WEIGHTS.dims(self)
        self.w = _weights.MODEL_WEIGHTS.declare(self.dims)
        mapping = model_config.mapping
        self.dp_group = list(mapping.tp_group)
        self.dp_process_group = mapping.tp_group_pg.boxed() if mpi_disabled() else None
        self.aux_stream_dict = {}
        self._bound: "_Bound | None" = None
        self._binds = 0
        self._prefill: "PrefillTarget | None" = None
        self._decode: "DecodeTarget | None" = None
        self._breakable: "BreakablePrefillTarget | None" = None

    def moe_output_norm(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        phase: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.moe_output_fusion and can_fuse_moe_add_rmsnorm(
            routed, shared, residual, weight, eps
        ):
            result = moe_add_rmsnorm(routed, shared, residual, weight, eps)
            logger.info_once(
                f"Ultra Modeling V2 MoE output fusion executed ({phase})",
                key=f"ultra_moe_output_fusion_{phase}",
            )
            return result
        return flashinfer_fused_add_rmsnorm(routed + shared, residual, weight, eps)

    @property
    def mtp_layer_cls(self) -> type[nn.Module]:
        from .mtp import UltraMtpLayer

        return UltraMtpLayer

    def embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        return nn.functional.embedding(token_ids, self.w["embed"])

    def post_load_weights(self) -> None:
        """Construct the two targets, now that the weights are real.

        Called twice by the engine (the shell's hook, then the loader's module
        walk), so it rebuilds rather than accumulates. Must never run from
        `__init__`, where the containers are still meta.
        """
        # Both kv scales of the fp8 pool: unit, as the checkpoint declares them.
        self.kv_unit_scale = torch.ones(1, dtype=torch.float32, device="cuda")
        # The shared expert runs on this stream beside the routed experts.
        self.side_stream = torch.cuda.Stream()
        self.cake_d = {}
        if self.cake_ssd:
            # Cake requires BF16 D; decode and Triton retain the original FP32 values.
            d_fp32 = torch.stack([self.w[f"l{i}_D"] for i in self.dims.mamba_layers])
            d_bf16 = d_fp32.to(torch.bfloat16)
            if not torch.equal(d_fp32, d_bf16.to(torch.float32)):
                raise ValueError(
                    "TRTLLM_ULTRA_CAKE_SSD requires every Mamba D to roundtrip "
                    "exactly from FP32 through BF16"
                )
            self.cake_d = dict(zip(self.dims.mamba_layers, d_bf16.unbind(0)))
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)
        from .breakable import BreakablePrefillTarget

        self._breakable = BreakablePrefillTarget(self)

    def _bind_cache_manager(self, md) -> None:
        """Take every pool view this model reads from one KV cache manager.

        Called once per manager rather than once per model: with capacity
        estimation the engine builds a throwaway manager, warms up on it and then
        builds the real one under the same module, and a view held across the swap
        would dangle silently.
        """
        cm = md.kv_cache_manager
        assert cm is not None, "a paged KV cache is required"
        assert not (self._binds and torch.cuda.is_current_stream_capturing()), (
            f"the KV cache manager changed to {type(cm).__name__} during CUDA graph capture"
        )
        self._binds += 1
        d = self.dims
        for name in ("get_conv_states", "get_ssm_states", "layer_offsets"):
            assert hasattr(cm, name), (
                f"{type(cm).__name__} has no {name}: the runtime allocated no hybrid "
                "recurrent-state pool for this model"
            )
        # thop_attention addresses the KV pool by the layer's pool row; counting
        # attention layers instead would alias layers with finite, plausible output.
        pool_row = {i: cm.layer_offsets[i] for i in d.attn_layers}
        conv = {i: cm.get_conv_states(i) for i in d.mamba_layers}
        ssm = {i: cm.get_ssm_states(i) for i in d.mamba_layers}
        c0, s0 = conv[d.mamba_layers[0]], ssm[d.mamba_layers[0]]
        assert c0.shape[1:] == (d.conv_r, d.conv_kernel - 1), (
            f"conv state pool {tuple(c0.shape)}: expected [slots, {d.conv_r}, {d.conv_kernel - 1}]"
        )
        assert s0.shape[1:] == (d.heads_r, d.head_dim_ssm, d.ssm_state), (
            f"ssm state pool {tuple(s0.shape)}: expected "
            f"[slots, {d.heads_r}, {d.head_dim_ssm}, {d.ssm_state}]"
        )
        quant = self.model_config.quant_config
        ssm_dtype = quant.mamba_ssm_cache_dtype
        assert s0.dtype == ssm_dtype, f"SSM state pool has dtype {s0.dtype}, expected {ssm_dtype}"
        assert md.effective_beam_width == 1, "beam search is not implemented"
        assert md.cache_indirection is None, "beam search is not implemented"
        assert not md.is_cross, "cross attention is not implemented"
        verify_states = {}
        replay = False
        intermediate_bytes = 0
        if self.model_config.spec_config is not None:
            for layer in d.mamba_layers:
                cache = cm.mamba_layer_cache(layer)
                if cache.intermediate_conv_window is None:
                    raise RuntimeError("MTP requires the Mamba intermediate convolution cache")
                if cache.intermediate_ssm is None:
                    replay = True
                    if (
                        cache.old_x is None
                        or cache.old_B is None
                        or cache.old_dt is None
                        or cache.old_dA_cumsum is None
                        or cache.cache_buf_idx is None
                        or cache.prev_num_accepted_tokens is None
                    ):
                        raise RuntimeError(
                            "MTP requires Mamba SSM replay history or intermediate state"
                        )
                else:
                    assert cache.intermediate_ssm.dtype == ssm_dtype, (
                        f"MTP intermediate SSM state has dtype {cache.intermediate_ssm.dtype}, "
                        f"expected {ssm_dtype}"
                    )
                    intermediate_bytes += (
                        cache.intermediate_ssm.numel() * cache.intermediate_ssm.element_size()
                    )
                verify_states[layer] = cache
        logger.info(
            f"Ultra Modeling V2 Mamba cache uses SSM {s0.dtype}, convolution {c0.dtype}, "
            f"and {intermediate_bytes / (1 << 30):.2f} GiB of intermediate SSM state, "
            f"replay={replay}, stochastic_rounding={quant.mamba_ssm_stochastic_rounding}, "
            f"philox_rounds={quant.mamba_ssm_philox_rounds}"
        )
        self._bound = _Bound(
            cm,
            pool_row,
            conv,
            ssm,
            verify_states,
            quant.mamba_ssm_stochastic_rounding,
            quant.mamba_ssm_philox_rounds,
            self.model_config.mapping.tp_rank << 60,
        )

    def _select_target(self, attn_metadata) -> "PrefillTarget | DecodeTarget":
        """One host-side integer read: a mixed batch goes to prefill, so prefill is the
        general case and decode the specialization that may assume no context rows."""
        return self._decode if attn_metadata.num_contexts == 0 else self._prefill

    def forward(self, attn_metadata: AttentionMetadata, *args, **kwargs) -> torch.Tensor:
        """Bind the step's cache manager if it changed, then route the step."""
        if self._bound is None or attn_metadata.kv_cache_manager is not self._bound.cm:
            self._bind_cache_manager(attn_metadata)
        if is_in_breakable_cuda_graph():
            return self._breakable.forward(attn_metadata, *args, **kwargs)
        return self._select_target(attn_metadata).forward(attn_metadata, *args, **kwargs)


def _breakable_adp_prefill(feature: PrefillCudaGraph) -> bool:
    return feature.backend.value == "breakable" and feature.attention_dp


@PrefillCudaGraph.supported(when=_breakable_adp_prefill)
class PrefillTarget:
    """The general case: context rows, and possibly generation rows after them."""

    def __init__(self, core: NemotronUltraDep4ModelingV2) -> None:
        """Take the views and constants this target's forward reads, once, off the real weights."""
        self.core = core
        # Off unless TRTLLM_MODELING_V2_VALIDATE asks for it; read once here.
        self._contract_pending = step_contract_enabled()
        cfg = core.model_config.pretrained_config
        self._eps = cfg.layer_norm_epsilon
        self._norm0 = core.w["l0_norm"]
        self._layers = _layer_views(core)

    def _check_step_contract(self, md) -> None:
        """Opt-in first-forward fail-fast: the metadata fields this target consumes
        must exist (they are private trtllm surface). Calling `step_args` and reading
        the mamba fields is the check."""
        if not self._contract_pending:
            return
        try:
            attention_step_args(md)
            mm = md.mamba_metadata
            for name in ("state_indices", "has_initial_states", "query_start_loc", "seq_idx"):
                getattr(mm, name)
            mm.use_initial_states, mm.chunk_size  # noqa: B018 — read for the AttributeError
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        lora_params: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        core = self.core
        d = core.dims
        md = attn_metadata
        eps = self._eps
        bound = core._bound

        self._check_step_contract(md)
        step = attention_step_args(md)
        window = md.max_seq_len
        spec = kwargs.get("spec_metadata")
        verify = spec is not None and spec.runtime_draft_len > 0

        # Host-side batch split: context rows first, then single-token generation rows.
        nc = md.num_contexts
        nct = md.num_ctx_tokens
        ns = md.num_seqs
        mm = md.mamba_metadata
        si = mm.state_indices
        qsl = mm.query_start_loc
        hi = mm.has_initial_states
        use_init = mm.use_initial_states
        seq_idx = mm.seq_idx
        chunk_indices = mm.chunk_indices
        chunk_offsets = mm.chunk_offsets
        chunk = mm.chunk_size
        cake_ssd = core.cake_ssd and 0 < nct <= _FUSED_CONTEXT_MAX_TOKENS and chunk == 128
        si_ctx = si[:nc]
        si_gen = si[nc:ns]
        has_gen = ns > nc

        if inputs_embeds is None:
            h = nn.functional.embedding(input_ids, core.w["embed"])
        else:
            h = inputs_embeds
        num_tokens = h.shape[0]
        mamba_norm_fp8 = core.mamba_norm_fp8 and 0 < num_tokens <= _FUSED_CONTEXT_MAX_TOKENS
        shared_relu2_fp8 = core.shared_relu2_fp8 and 0 < num_tokens <= _FUSED_CONTEXT_MAX_TOKENS
        pad_rows = _dp_pad_rows(md, num_tokens, core.model_config.mapping.tp_rank)
        moe_layout = (
            make_adp_moe_layout(
                tuple(int(count) for count in md.all_rank_num_tokens), int(md.max_num_requests)
            )
            if core.unpad_prefill_moe
            else None
        )
        seeds = _rounding_seeds(bound, len(self._layers), 2, h.device)
        decode_ssm = selective_state_update if seeds is None else flashinfer_ssu
        attn_out = torch.empty([num_tokens, d.q_width_r], dtype=h.dtype, device=h.device)

        din, conv_c = d.d_inner_r, d.conv_r
        heads, hd, gn = d.heads_r, d.head_dim_ssm, d.gn_r
        groups, st = d.groups_r, d.ssm_state

        x = flashinfer_rmsnorm(h, self._norm0, eps)
        residual = h
        for i, (L, norm_next) in enumerate(self._layers):
            if isinstance(L, _Mamba):
                conv_state = bound.conv[i]
                ssm_state = bound.ssm[i]
                xq = static_quantize_e4m3_per_tensor(x, L.in_is)
                zxbcdt = cublas_scaled_mm(xq, L.in_w, L.in_is, L.in_ws, out_dtype=torch.bfloat16)
                z = zxbcdt[:, :din]
                xbc = zxbcdt[:, din : din + conv_c]
                dt = zxbcdt[:, din + conv_c :]
                y = torch.empty([num_tokens, heads, hd], dtype=h.dtype, device=h.device)

                # Context rows: varlen conv (seeding from and writing back the conv
                # state), then the chunked scan seeded from the SSM state where the
                # sequence has one, with each sequence's final state written back.
                # Channel-last views on both sides: the result is token-major
                # [nct, x|B|C], so x, B and C are column views of it.
                xbc_ctx = causal_conv1d_fwd(
                    xbc[:nct].t(),
                    L.conv_w,
                    L.conv_b,
                    conv_state,
                    qsl[: nc + 1],
                    si_ctx,
                    hi[:nc],
                    True,
                    _PAD_SLOT_ID,
                    torch.empty([nct, conv_c], dtype=h.dtype, device=h.device).t(),
                ).t()
                xs = xbc_ctx[:, :din].reshape(1, nct, heads, hd)
                Bm = xbc_ctx[:, din : din + gn].reshape(1, nct, groups, st)
                Cm = xbc_ctx[:, din + gn :].reshape(1, nct, groups, st)
                # A fresh row's slot still holds the previous request's state, which
                # the scan cannot tell apart from a carried one: zero it here.
                init = None
                if use_init:
                    # Keep scan computation in FP32 even when the persistent pool is FP16.
                    if core.ssm_init_fusion:
                        init = gather_initial_state_fp32(ssm_state, si_ctx, hi[:nc])
                        logger.info_once(
                            "Ultra Modeling V2 SSM initial-state fusion executed",
                            key="ultra_ssm_init_fusion_executed",
                        )
                    else:
                        init = ssm_state[si_ctx].to(torch.float32)
                        init.masked_fill_(~hi[:nc].view(nc, 1, 1, 1), 0)
                if cake_ssd:
                    assert L.D_cake is not None
                    _, final = cake_ssd_fp32(
                        xs,
                        dt[:nct].unsqueeze(0),
                        L.A,
                        Bm,
                        Cm,
                        L.D_cake,
                        L.dt_bias,
                        init,
                        qsl[: nc + 1],
                        y[:nct].view(1, nct, heads, hd),
                    )
                    logger.info_once(
                        "Ultra Modeling V2 ADP4 Cake SSD prefill executed: "
                        "TRTLLM_ULTRA_CAKE_SSD=1, BF16 D, FP32 initial/final state",
                        key="ultra_cake_ssd_prefill_executed",
                    )
                else:
                    final = mamba_chunk_scan_combined(
                        xs,
                        dt[:nct].unsqueeze(0),
                        L.A,
                        Bm,
                        Cm,
                        chunk,
                        L.D,
                        None,
                        L.dt_bias,
                        init,
                        seq_idx,
                        chunk_indices,
                        chunk_offsets,
                        qsl[: nc + 1],
                        True,
                        _DT_LIMIT,
                        y[:nct].view(1, nct, heads, hd),
                        False,
                        True,
                        torch.float32,
                    )
                    logger.info_once(
                        "Ultra Modeling V2 ADP4 Triton SSD prefill executed: "
                        f"TRTLLM_ULTRA_CAKE_SSD={int(core.cake_ssd)}, "
                        f"context_tokens={nct}, chunk_size={chunk}",
                        key=f"ultra_triton_ssd_prefill_executed_{int(core.cake_ssd)}",
                    )
                if seeds is None:
                    ssm_state[si_ctx] = final.to(ssm_state.dtype)
                else:
                    stochastic_state_store(
                        ssm_state, si_ctx, final, seeds[i, :1], bound.philox_rounds
                    )

                # Generation rows: one conv step and one recurrence step each.
                if has_gen:
                    rand_seed = None if seeds is None else seeds[i, 1:]
                    if verify:
                        _verify_mamba(
                            xbc[nct:], dt[nct:], L, bound, i, si_gen, md, y[nct:], d, rand_seed
                        )
                    else:
                        # Activates the generation rows of xBC in place inside zxbcdt.
                        xbc_gen = causal_conv1d_update(
                            xbc[nct:],
                            conv_state,
                            L.conv_w,
                            L.conv_b,
                            True,
                            None,
                            si_gen,
                            _PAD_SLOT_ID,
                        )
                        ng = num_tokens - nct
                        dt_gen = dt[nct:]
                        if rand_seed is not None:
                            dt_gen = dt_gen.to(L.D.dtype)
                        decode_ssm(
                            ssm_state,
                            xbc_gen[:, :din].reshape(ng, heads, hd),
                            dt_gen[:, :, None].expand(ng, heads, hd),
                            L.A_hd,
                            xbc_gen[:, din : din + gn].reshape(ng, groups, st),
                            xbc_gen[:, din + gn :].reshape(ng, groups, st),
                            D=L.D_hd,
                            z=None,
                            dt_bias=L.dt_bias_hd,
                            dt_softplus=True,
                            state_batch_indices=si_gen,
                            pad_slot_id=_PAD_SLOT_ID,
                            out=y[nct:],
                            **_rounding_args(rand_seed, bound.philox_rounds),
                        )

                yn = rms_norm_gated_grouped(
                    y.reshape(num_tokens, din),
                    z,
                    L.gnorm,
                    eps,
                    d.norm_group,
                    fp8_scale=L.out_is if mamba_norm_fp8 else None,
                )
                yq = yn if mamba_norm_fp8 else static_quantize_e4m3_per_tensor(yn, L.out_is)
                out = cublas_scaled_mm(yq, L.out_w, L.out_is, L.out_ws, out_dtype=torch.bfloat16)
            elif isinstance(L, _Attention):
                qkv = cublas_mm(x, L.qkv)
                attn_out = thop_attention(
                    q=qkv,
                    output=attn_out,
                    local_layer_idx=bound.pool_row[i],
                    num_heads=d.q_heads_r,
                    num_kv_heads=d.kv_heads,
                    head_size=d.head_dim,
                    attention_window_size=window,
                    kv_scale_orig_quant=core.kv_unit_scale,
                    kv_scale_quant_orig=core.kv_unit_scale,
                    **step,
                    **ATTENTION_CONSTANTS,
                )
                out = cublas_mm(attn_out, L.o)
            else:
                # The shared expert reads only x: run it on the side stream while the
                # routed experts run on the main one, joined before the sum.
                side = core.side_stream
                main = torch.cuda.current_stream()
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    sq = static_quantize_e4m3_per_tensor(x, L.sh_up_is)
                    u = cublas_scaled_mm(
                        sq, L.sh_up, L.sh_up_is, L.sh_up_ws, out_dtype=torch.bfloat16
                    )
                    if shared_relu2_fp8:
                        aq = relu2_static_fp8(u, L.sh_down_is)
                    else:
                        a = torch.square(torch.relu(u))
                        aq = static_quantize_e4m3_per_tensor(a, L.sh_down_is)
                    shared = cublas_scaled_mm(
                        aq, L.sh_down, L.sh_down_is, L.sh_down_ws, out_dtype=torch.bfloat16
                    )
                x_pad = nn.functional.pad(x, (0, 0, 0, pad_rows)) if pad_rows else x
                group, pg = core.dp_group, core.dp_process_group
                if core.compact_moe:
                    partial = _compact_routed_experts(
                        L, x_pad, d, core.model_config.mapping, layout=moe_layout
                    )
                else:
                    gathered = allgather(x_pad.contiguous(), None, group, pg)
                    partial = _routed_experts(L, gathered, d, core.moe_backend)
                latent = reducescatter(partial, None, group, pg)[:num_tokens]
                out = cublas_mm(latent, L.fc2_lat)
                main.wait_stream(side)
                x, residual = core.moe_output_norm(out, shared, residual, norm_next, eps, "prefill")
                continue
            x, residual = flashinfer_fused_add_rmsnorm(out, residual, norm_next, eps)
        return x


@PrefillCudaGraph.supported(when=_breakable_adp_prefill)
class DecodeTarget:
    """The specialization: routed to only when there are no context rows."""

    def __init__(self, core: NemotronUltraDep4ModelingV2) -> None:
        """Take the views and constants this target's forward reads, once, off the real weights."""
        self.core = core
        self._contract_pending = step_contract_enabled()
        cfg = core.model_config.pretrained_config
        self._eps = cfg.layer_norm_epsilon
        self._norm0 = core.w["l0_norm"]
        self._layers = _layer_views(core)

    def _check_step_contract(self, md) -> None:
        """Opt-in first-forward fail-fast: the metadata fields this target consumes
        must exist (they are private trtllm surface)."""
        if not self._contract_pending:
            return
        try:
            attention_step_args(md)
            md.mamba_metadata.state_indices  # noqa: B018 — read for the AttributeError
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        lora_params: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        core = self.core
        d = core.dims
        md = attn_metadata
        eps = self._eps
        bound = core._bound

        self._check_step_contract(md)
        step = attention_step_args(md)
        window = md.max_seq_len
        spec = kwargs.get("spec_metadata")
        verify = spec is not None and spec.runtime_draft_len > 0

        # Every row is one generation token of its own sequence.
        ns = md.num_seqs
        si = md.mamba_metadata.state_indices[:ns]

        if inputs_embeds is None:
            h = nn.functional.embedding(input_ids, core.w["embed"])
        else:
            h = inputs_embeds
        num_tokens = h.shape[0]
        mamba_norm_fp8 = core.mamba_norm_fp8 and 0 < num_tokens <= _FUSED_CONTEXT_MAX_TOKENS
        shared_relu2_fp8 = core.shared_relu2_fp8 and 0 < num_tokens <= _FUSED_CONTEXT_MAX_TOKENS
        pad_rows = _dp_pad_rows(md, num_tokens, core.model_config.mapping.tp_rank)
        moe_layout = (
            make_adp_moe_layout(
                tuple(int(count) for count in md.all_rank_num_tokens), int(md.max_num_requests)
            )
            if core.unpad_prefill_moe
            else None
        )
        seeds = _rounding_seeds(bound, len(self._layers), 1, h.device)
        decode_ssm = selective_state_update if seeds is None else flashinfer_ssu
        attn_out = torch.empty([num_tokens, d.q_width_r], dtype=h.dtype, device=h.device)

        din, conv_c = d.d_inner_r, d.conv_r
        heads, hd, gn = d.heads_r, d.head_dim_ssm, d.gn_r
        groups, st = d.groups_r, d.ssm_state

        x = flashinfer_rmsnorm(h, self._norm0, eps)
        residual = h
        for i, (L, norm_next) in enumerate(self._layers):
            if isinstance(L, _Mamba):
                conv_state = bound.conv[i]
                ssm_state = bound.ssm[i]
                xq = static_quantize_e4m3_per_tensor(x, L.in_is)
                zxbcdt = cublas_scaled_mm(xq, L.in_w, L.in_is, L.in_ws, out_dtype=torch.bfloat16)
                z = zxbcdt[:, :din]
                xbc = zxbcdt[:, din : din + conv_c]
                dt = zxbcdt[:, din + conv_c :]
                y = torch.empty([num_tokens, heads, hd], dtype=h.dtype, device=h.device)
                rand_seed = None if seeds is None else seeds[i]
                if verify:
                    _verify_mamba(xbc, dt, L, bound, i, si, md, y, d, rand_seed)
                else:
                    # Activates xBC in place inside zxbcdt.
                    xbc = causal_conv1d_update(
                        xbc, conv_state, L.conv_w, L.conv_b, True, None, si, _PAD_SLOT_ID
                    )
                    if rand_seed is not None:
                        dt = dt.to(L.D.dtype)
                    decode_ssm(
                        ssm_state,
                        xbc[:, :din].reshape(num_tokens, heads, hd),
                        dt[:, :, None].expand(num_tokens, heads, hd),
                        L.A_hd,
                        xbc[:, din : din + gn].reshape(num_tokens, groups, st),
                        xbc[:, din + gn :].reshape(num_tokens, groups, st),
                        D=L.D_hd,
                        z=None,
                        dt_bias=L.dt_bias_hd,
                        dt_softplus=True,
                        state_batch_indices=si,
                        pad_slot_id=_PAD_SLOT_ID,
                        out=y,
                        **_rounding_args(rand_seed, bound.philox_rounds),
                    )
                yn = rms_norm_gated_grouped(
                    y.reshape(num_tokens, din),
                    z,
                    L.gnorm,
                    eps,
                    d.norm_group,
                    fp8_scale=L.out_is if mamba_norm_fp8 else None,
                )
                yq = yn if mamba_norm_fp8 else static_quantize_e4m3_per_tensor(yn, L.out_is)
                out = cublas_scaled_mm(yq, L.out_w, L.out_is, L.out_ws, out_dtype=torch.bfloat16)
            elif isinstance(L, _Attention):
                qkv = cublas_mm(x, L.qkv)
                attn_out = thop_attention(
                    q=qkv,
                    output=attn_out,
                    local_layer_idx=bound.pool_row[i],
                    num_heads=d.q_heads_r,
                    num_kv_heads=d.kv_heads,
                    head_size=d.head_dim,
                    attention_window_size=window,
                    kv_scale_orig_quant=core.kv_unit_scale,
                    kv_scale_quant_orig=core.kv_unit_scale,
                    **step,
                    **ATTENTION_CONSTANTS,
                )
                out = cublas_mm(attn_out, L.o)
            else:
                # The shared expert reads only x: run it on the side stream while the
                # routed experts run on the main one, joined before the sum.
                side = core.side_stream
                main = torch.cuda.current_stream()
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    sq = static_quantize_e4m3_per_tensor(x, L.sh_up_is)
                    u = cublas_scaled_mm(
                        sq, L.sh_up, L.sh_up_is, L.sh_up_ws, out_dtype=torch.bfloat16
                    )
                    if shared_relu2_fp8:
                        aq = relu2_static_fp8(u, L.sh_down_is)
                    else:
                        a = torch.square(torch.relu(u))
                        aq = static_quantize_e4m3_per_tensor(a, L.sh_down_is)
                    shared = cublas_scaled_mm(
                        aq, L.sh_down, L.sh_down_is, L.sh_down_ws, out_dtype=torch.bfloat16
                    )
                x_pad = nn.functional.pad(x, (0, 0, 0, pad_rows)) if pad_rows else x
                group, pg = core.dp_group, core.dp_process_group
                if core.compact_moe:
                    partial = _compact_routed_experts(
                        L, x_pad, d, core.model_config.mapping, layout=moe_layout
                    )
                else:
                    gathered = allgather(x_pad.contiguous(), None, group, pg)
                    partial = _routed_experts(L, gathered, d, core.moe_backend)
                latent = reducescatter(partial, None, group, pg)[:num_tokens]
                out = cublas_mm(latent, L.fc2_lat)
                main.wait_stream(side)
                x, residual = core.moe_output_norm(out, shared, residual, norm_next, eps, "decode")
                continue
            x, residual = flashinfer_fused_add_rmsnorm(out, residual, norm_next, eps)
        return x


@disable_v2_by_default
class ModelingV2Nemotron3UltraNvfp4Sm100Dep4(
    SpecDecOneEngineForCausalLM[NemotronUltraDep4ModelingV2, PretrainedConfig]
):
    step_targets = (PrefillTarget, DecodeTarget)
    resets_recurrent_state_in_context = True
    moe_impls_honored = frozenset({"trtllm.trtllm_gen.fused_moe.nvfp4"})
    draft_moe_impls_honored = frozenset({"trtllm.cutlass.grouped_gemm.none"})

    def __init__(self, model_config: ModelConfig):
        cap = torch.cuda.get_device_capability()
        assert cap == _SM, (
            f"this target requires sm_{_SM[0]}{_SM[1]} only; the device is sm_{cap[0]}{cap[1]}"
        )
        cfg = model_config.pretrained_config
        super().__init__(
            NemotronUltraDep4ModelingV2(model_config),
            model_config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )

    def load_weights(self, weights, *args, **kwargs):
        _weights.MODEL_WEIGHTS.load(self, weights)

    def post_load_weights(self):
        # The loader has finished local checkpoint validation on every rank.
        if self.model.compact_moe:
            self.model.compact_moe = _weights.MODEL_WEIGHTS.can_exchange_quantized_inputs(
                self.model
            )
            if self.draft_model is not None:
                self.draft_model.mtp_layers[0].compact_moe = self.model.compact_moe
        super().post_load_weights()
        self.model.post_load_weights()

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        return_context_logits: bool = False,
        spec_metadata=None,
        resource_manager=None,
        **kwargs,
    ):
        """Refresh live metadata before the runtime enters a captured model body."""
        if is_in_breakable_cuda_graph():
            if (
                self.model._bound is None
                or attn_metadata.kv_cache_manager is not self.model._bound.cm
            ):
                self.model._bind_cache_manager(attn_metadata)
            self.model._breakable.begin_step(attn_metadata, spec_metadata)
        return super().forward(
            attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            return_context_logits=return_context_logits,
            spec_metadata=spec_metadata,
            resource_manager=resource_manager,
            **kwargs,
        )


@disable_v2_by_default
class ModelingV2Nemotron3UltraNvfp4Sm100Dep4CuteDsl(ModelingV2Nemotron3UltraNvfp4Sm100Dep4):
    """ADP4 with checkpoint-order CuteDSL NVFP4 routed expert operands."""

    moe_impls_honored = frozenset({"trtllm.cutedsl.grouped_gemm.nvfp4"})
