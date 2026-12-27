# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: Nemotron-3 Ultra 550B-A55B NVFP4 / sm_100 / tep4 -- self-contained modeling code.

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

tep4: every block's output is a per-rank partial sum (mamba and attention by
head, the shared expert by its intermediate split, the routed experts by EP
window) completed by one all-reduce over the 4 ranks.

The breakable prefill graph captures fixed-size projections and collectives.
The attention and Mamba boundaries read live sequence metadata on each replay.
"""

import os
from collections.abc import Mapping
from typing import Any, NamedTuple

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._router_index import (
    disable_v2_by_default,
    step_contract_enabled,
)
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention
from tensorrt_llm._torch.modeling_v2.catalog.comm.allreduce import allreduce, allreduce_group_args
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.graph.eager_on_graph import eager_on_graph
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (  # noqa: E501
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.gemm.cublas_scaled_mm import (  # noqa: E501
    cublas_scaled_mm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.moe.fp4_block_scale_moe_relu2 import (  # noqa: E501
    ACT_TYPE_RELU2,
    fp4_block_scale_moe_relu2,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.norm.rms_norm_gated_grouped import (  # noqa: E501
    rms_norm_gated_grouped,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.quantization.static_quantize_e4m3_per_tensor import (  # noqa: E501
    static_quantize_e4m3_per_tensor,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.causal_conv1d_fwd import (  # noqa: E501
    causal_conv1d_fwd,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.causal_conv1d_update import (  # noqa: E501
    causal_conv1d_update,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.mamba_chunk_scan_combined import (  # noqa: E501
    store_final_state,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.selective_state_update import (  # noqa: E501
    selective_state_update,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.stochastic_state_store import (  # noqa: E501
    stochastic_state_store,
)
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.models.modeling_utils import DecoderModel
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy
from tensorrt_llm.logger import logger

from ..adp_moe_config import moe_token_cap
from ..attention import ATTENTION_CONSTANTS, attention_step_args
from ..breakable import BreakableBoundaries
from ..cache import BoundCache, bind_cache_manager
from ..checkpoint import rms_norm_epsilon
from ..dummy_weights import restore_dummy_weight_invariants
from ..ops.ssm.cake_ssd_fp32 import CakeSsdRunners
from ..ops.ssm.gather_initial_state_fp32 import (
    gather_and_mask_initial_state,
    gather_initial_state_fp32,
)
from ..ops.ssm.prefill import prefill_scan, triton_prefill_warmup_tokens
from ..ops.ssm.verify_mamba import rounding_seeds, verify_mamba
from . import weights as _weights
from .mtp import freeze_mtp_policy

# GB200 and B200 expose this compute capability.
_SM = (10, 0)

# Pre-routed: ids and weights come from the router below, so the runner's own routing
# never runs. The autotuner's warm-up still builds a dummy routing of this family
# (DeepSeekV3), which is why n_group / topk_group / routed_scaling_factor are numbers.
_ROUTING_DEEPSEEK_V3 = 2
# An empty slot in the recurrent-state pools (padding rows of a captured batch).
_PAD_SLOT_ID = -1
# AUTO picks the one-shot / two-shot IPC kernels for decode-sized payloads and NCCL for
# large prefill payloads (it falls back to NCCL past the workspace); every strategy it
# can pick is certified at this target's row counts.
_ALLREDUCE_STRATEGY = AllReduceStrategy.AUTO
# The plain sum over the group (no fused residual or norm).
_AR_SUM = int(AllReduceFusionOp.NONE)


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
    D_cake: torch.Tensor | None
    D_hd: torch.Tensor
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


def _expert_chunk(layer: _Moe, x: torch.Tensor, d) -> torch.Tensor:
    """Quantize each chunk independently to keep the packed scale buffer flat."""
    logits = cublas_mm(x, layer.gate, out_dtype=torch.float32)
    topk_w, topk_ids = noaux_tc_op(logits, layer.gate_bias, 1, 1, d.top_k, d.routed_scale)
    # Routed experts in the latent space, this rank's EP window only.
    xl = cublas_mm(x, layer.fc1_lat)
    xl_q, xl_sf = fp4_quantize(
        xl, layer.x_global_scale, _weights.SF_BLOCK, sf_use_ue8m0=False, is_sf_swizzled_layout=False
    )
    return fp4_block_scale_moe_relu2(
        routing_logits=None,
        routing_bias=None,
        hidden_states=xl_q,
        hidden_states_scale=xl_sf.view(torch.float8_e4m3fn),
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
        num_experts=d.num_experts,
        top_k=d.top_k,
        n_group=1,
        topk_group=1,
        intermediate_size=d.moe_inter,
        local_expert_offset=d.expert_offset,
        local_num_experts=d.local_experts,
        routed_scaling_factor=d.routed_scale,
        routing_method_type=_ROUTING_DEEPSEEK_V3,
        do_finalize=True,
        act_type=ACT_TYPE_RELU2,
        topk_weights=topk_w.to(torch.bfloat16),
        topk_ids=topk_ids.to(torch.int32),
    )[0]


def _routed_experts(layer: _Moe, x: torch.Tensor, dims, token_cap: int) -> torch.Tensor:
    if x.shape[0] <= token_cap:
        return _expert_chunk(layer, x, dims)
    return torch.cat([_expert_chunk(layer, chunk, dims) for chunk in x.split(token_cap)], dim=0)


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
                D_cake=core.cake_d.get(i),
                D_hd=D[:, None].expand(d.heads_r, hd),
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
            if kind != "moe":
                raise ValueError(f"Unsupported Ultra block type {kind!r} at layer {i}")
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


class NemotronUltraTep4ModelingV2(DecoderModel):
    ar_args: dict[str, Any]

    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        self.dims = _weights.MODEL_WEIGHTS.dims(self)
        self.w = _weights.MODEL_WEIGHTS.declare(self.dims)
        mapping = model_config.mapping
        self.tp_group = list(mapping.tp_group)
        self.moe_token_cap = moe_token_cap(model_config)
        # Both switches default off. Enable the fused FP32 gather for cached prefixes.
        # Enable Cake on GB200 to accelerate supported prefill chunks.
        ssm_init_fusion = os.environ.get("TRTLLM_ULTRA_SSM_INIT_FUSION", "0") == "1"
        self.initial_state = (
            gather_initial_state_fp32 if ssm_init_fusion else gather_and_mask_initial_state
        )
        self.cake_runners = CakeSsdRunners()
        self.cake_ssd = os.environ.get("TRTLLM_ULTRA_CAKE_SSD", "0") == "1"
        self.cake_d: dict[int, torch.Tensor] = {}
        logger.info(f"Ultra Modeling V2 TEP4 ssm_init_fusion={ssm_init_fusion}")
        logger.info(f"Ultra Modeling V2 TEP4 cake_ssd={self.cake_ssd}")
        self.aux_stream_dict = {}
        self._bound: BoundCache | None = None
        self._prefill: "PrefillTarget | None" = None
        self._decode: "DecodeTarget | None" = None
        self._breakable: "BreakablePrefillTarget | None" = None

    @property
    def mtp_layer_cls(self) -> type[nn.Module]:
        from .mtp import UltraMtpLayer

        return UltraMtpLayer

    def embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        return nn.functional.embedding(token_ids, self.w["embed"])

    def initialize_dummy_state(self, low: float, high: float, seed: int) -> None:
        restore_dummy_weight_invariants(self.w)

    def post_load_weights(self) -> None:
        """Bind the targets to materialized weights during the loader's module walk."""
        # Both kv scales of the fp8 pool: unit, as the checkpoint declares them.
        self.kv_unit_scale = torch.ones(1, dtype=torch.float32, device=self.w["l0_norm"].device)
        # The shared expert runs on this stream beside the routed experts.
        self.side_stream = torch.cuda.Stream()
        self.cake_d = {}
        if self.cake_ssd and self.dims.mamba_layers:
            # Keep D in FP32 for Triton and decode. Cake needs an exact BF16 copy.
            d_fp32 = torch.stack([self.w[f"l{i}_D"] for i in self.dims.mamba_layers])
            d_bf16 = d_fp32.to(torch.bfloat16)
            if torch.equal(d_fp32, d_bf16.float()):
                self.cake_d = dict(zip(self.dims.mamba_layers, d_bf16.unbind(0), strict=True))
            else:
                logger.warning("Ultra TEP4 Mamba D loses precision in BF16, using Triton SSD")
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)
        self._breakable = BreakablePrefillTarget(self)

    # Read-only GMS loads map final weights and skip the full post-load walk.
    cache_derived_state = post_load_weights

    def _bind_cache_manager(self, md: AttentionMetadata) -> None:
        self._bound = bind_cache_manager(md, self.dims, self.model_config, self._bound)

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


def _breakable_tp_prefill(feature: PrefillCudaGraph) -> bool:
    return feature.backend.value == "breakable" and not feature.attention_dp


@PrefillCudaGraph.supported(when=_breakable_tp_prefill)
class PrefillTarget:
    """The general case: context rows, and possibly generation rows after them."""

    def __init__(self, core: NemotronUltraTep4ModelingV2) -> None:
        """Take the views and constants this target's forward reads, once, off the real weights."""
        self.core = core
        # Off unless TRTLLM_MODELING_V2_VALIDATE asks for it; read once here.
        self._contract_pending = step_contract_enabled()
        self._eps = rms_norm_epsilon(core.model_config.pretrained_config)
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
        si_ctx = si[:nc]
        si_gen = si[nc:ns]
        has_gen = ns > nc

        if inputs_embeds is None:
            h = nn.functional.embedding(input_ids, core.w["embed"])
        else:
            h = inputs_embeds
        num_tokens = h.shape[0]
        seeds = rounding_seeds(bound, len(self._layers), 2, h.device)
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
                    init = core.initial_state(ssm_state, si_ctx, hi[:nc])
                final = prefill_scan(
                    xs,
                    dt[:nct].unsqueeze(0),
                    L.A,
                    Bm,
                    Cm,
                    L.D,
                    L.dt_bias,
                    init,
                    qsl[: nc + 1],
                    y[:nct].view(1, nct, heads, hd),
                    mm,
                    cake_d=L.D_cake,
                    runners=core.cake_runners,
                )
                if seeds is None:
                    store_final_state(ssm_state, si_ctx, final)
                else:
                    stochastic_state_store(
                        ssm_state, si_ctx, final, seeds[i, :1], bound.philox_rounds
                    )

                # Generation rows: one conv step and one recurrence step each.
                if has_gen:
                    rand_seed = None if seeds is None else seeds[i, 1:]
                    if verify:
                        verify_mamba(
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
                        selective_state_update(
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
                            attn_metadata=md,
                            rand_seed=rand_seed,
                            philox_rounds=bound.philox_rounds,
                        )

                yn = rms_norm_gated_grouped(
                    y.reshape(num_tokens, din), z, L.gnorm, eps, d.norm_group
                )
                yq = static_quantize_e4m3_per_tensor(yn, L.out_is)
                out = cublas_scaled_mm(yq, L.out_w, L.out_is, L.out_ws, out_dtype=torch.bfloat16)
            elif isinstance(L, _Attention):
                qkv = cublas_mm(x, L.qkv)
                attn_out = thop_attention(
                    q=qkv,
                    output=attn_out,
                    local_layer_idx=bound.pool_row[i],
                    num_heads=d.q_heads_r,
                    num_kv_heads=1,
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
                    a = torch.square(torch.relu(u))
                    aq = static_quantize_e4m3_per_tensor(a, L.sh_down_is)
                    shared = cublas_scaled_mm(
                        aq, L.sh_down, L.sh_down_is, L.sh_down_ws, out_dtype=torch.bfloat16
                    )
                # Router: fp32 logits over the full hidden state (the bf16 router weight
                # is the fp32 one exactly), selection on sigmoid + correction bias,
                # weights from the unbiased sigmoid, renormalized and scaled.
                routed = _routed_experts(L, x, d, core.moe_token_cap)
                out = cublas_mm(routed, L.fc2_lat)
                main.wait_stream(side)
                out = out + shared
            out = allreduce(
                out,
                None,
                None,
                None,
                None,
                op=_AR_SUM,
                eps=eps,
                trigger_completion_at_end=True,
                **core.ar_args,
            )
            x, residual = flashinfer_fused_add_rmsnorm(out, residual, norm_next, eps)
        return x


@PrefillCudaGraph.supported(when=_breakable_tp_prefill)
class BreakablePrefillTarget(BreakableBoundaries):
    """Bucket-shaped arithmetic with metadata refreshed before every body replay."""

    def __init__(self, core: NemotronUltraTep4ModelingV2) -> None:
        super().__init__(core, _layer_views(core))

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        lora_params: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        core, d = self.core, self.core.dims
        h = (
            nn.functional.embedding(input_ids, core.w["embed"])
            if inputs_embeds is None
            else inputs_embeds
        )
        num_tokens = h.shape[0]
        if self._current_step().layout.active_tokens > num_tokens:
            raise ValueError("Ultra breakable bucket is smaller than the active token rows")
        logger.info_once(
            "Ultra Modeling V2 TEP4 breakable prefill body executed",
            key="ultra_tep4_breakable_prefill_body_executed",
        )
        seeds = rounding_seeds(core._bound, len(self._layers), 2, h.device)
        attn_out = torch.empty([num_tokens, d.q_width_r], dtype=h.dtype, device=h.device)
        eps = self._eps
        x = flashinfer_rmsnorm(h, self._norm0, eps)
        residual = h
        for i, (L, norm_next) in enumerate(self._layers):
            if isinstance(L, _Mamba):
                xq = static_quantize_e4m3_per_tensor(x, L.in_is)
                zxbcdt = cublas_scaled_mm(xq, L.in_w, L.in_is, L.in_ws, out_dtype=torch.bfloat16)
                y = torch.empty(
                    [num_tokens, d.heads_r, d.head_dim_ssm], dtype=h.dtype, device=h.device
                )
                seed = None if seeds is None else seeds[i]
                eager_on_graph(zxbcdt, y, seed, i, inner=self._mamba_core)
                yn = rms_norm_gated_grouped(
                    y.reshape(num_tokens, d.d_inner_r),
                    zxbcdt[:, : d.d_inner_r],
                    L.gnorm,
                    eps,
                    d.norm_group,
                )
                yq = static_quantize_e4m3_per_tensor(yn, L.out_is)
                out = cublas_scaled_mm(yq, L.out_w, L.out_is, L.out_ws, out_dtype=torch.bfloat16)
            elif isinstance(L, _Attention):
                qkv = cublas_mm(x, L.qkv)
                # Each TP rank stores one KV head for its query head group.
                eager_on_graph(qkv, attn_out, i, 1, inner=self._attention_core)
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
                    a = torch.square(torch.relu(u))
                    aq = static_quantize_e4m3_per_tensor(a, L.sh_down_is)
                    shared = cublas_scaled_mm(
                        aq, L.sh_down, L.sh_down_is, L.sh_down_ws, out_dtype=torch.bfloat16
                    )
                # Router: fp32 logits over the full hidden state (the bf16 router weight
                # is the fp32 one exactly), selection on sigmoid + correction bias,
                # weights from the unbiased sigmoid, renormalized and scaled.
                routed = _routed_experts(L, x, d, core.moe_token_cap)
                out = cublas_mm(routed, L.fc2_lat)
                main.wait_stream(side)
                out = out + shared
            out = allreduce(
                out,
                None,
                None,
                None,
                None,
                op=_AR_SUM,
                eps=eps,
                trigger_completion_at_end=True,
                **core.ar_args,
            )
            x, residual = flashinfer_fused_add_rmsnorm(out, residual, norm_next, eps)
        return x


@PrefillCudaGraph.supported(when=_breakable_tp_prefill)
class DecodeTarget:
    """The specialization: routed to only when there are no context rows."""

    def __init__(self, core: NemotronUltraTep4ModelingV2) -> None:
        """Take the views and constants this target's forward reads, once, off the real weights."""
        self.core = core
        self._contract_pending = step_contract_enabled()
        self._eps = rms_norm_epsilon(core.model_config.pretrained_config)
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
        seeds = rounding_seeds(bound, len(self._layers), 1, h.device)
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
                    verify_mamba(xbc, dt, L, bound, i, si, md, y, d, rand_seed)
                else:
                    # Activates xBC in place inside zxbcdt.
                    xbc = causal_conv1d_update(
                        xbc, conv_state, L.conv_w, L.conv_b, True, None, si, _PAD_SLOT_ID
                    )
                    if rand_seed is not None:
                        dt = dt.to(L.D.dtype)
                    selective_state_update(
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
                        attn_metadata=md,
                        rand_seed=rand_seed,
                        philox_rounds=bound.philox_rounds,
                    )
                yn = rms_norm_gated_grouped(
                    y.reshape(num_tokens, din), z, L.gnorm, eps, d.norm_group
                )
                yq = static_quantize_e4m3_per_tensor(yn, L.out_is)
                out = cublas_scaled_mm(yq, L.out_w, L.out_is, L.out_ws, out_dtype=torch.bfloat16)
            elif isinstance(L, _Attention):
                qkv = cublas_mm(x, L.qkv)
                attn_out = thop_attention(
                    q=qkv,
                    output=attn_out,
                    local_layer_idx=bound.pool_row[i],
                    num_heads=d.q_heads_r,
                    num_kv_heads=1,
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
                    a = torch.square(torch.relu(u))
                    aq = static_quantize_e4m3_per_tensor(a, L.sh_down_is)
                    shared = cublas_scaled_mm(
                        aq, L.sh_down, L.sh_down_is, L.sh_down_ws, out_dtype=torch.bfloat16
                    )
                routed = _routed_experts(L, x, d, core.moe_token_cap)
                out = cublas_mm(routed, L.fc2_lat)
                main.wait_stream(side)
                out = out + shared
            out = allreduce(
                out,
                None,
                None,
                None,
                None,
                op=_AR_SUM,
                eps=eps,
                trigger_completion_at_end=True,
                **core.ar_args,
            )
            x, residual = flashinfer_fused_add_rmsnorm(out, residual, norm_next, eps)
        return x


@disable_v2_by_default
class ModelingV2Nemotron3UltraNvfp4Sm100Tep4(
    SpecDecOneEngineForCausalLM[NemotronUltraTep4ModelingV2, PretrainedConfig]
):
    collective_policy = staticmethod(freeze_mtp_policy)
    step_targets = (PrefillTarget, BreakablePrefillTarget, DecodeTarget)
    resets_recurrent_state_in_context = True
    supports_periodic_conversation_snapshots = True
    mamba_prefill_fallback_tokens = triton_prefill_warmup_tokens
    # The family checks both sets of projections independently before routing.
    moe_expert_quant = "nvfp4"
    draft_moe_expert_quant = "none"
    moe_impls_honored = frozenset({"trtllm.trtllm_gen.fused_moe.nvfp4"})
    draft_moe_impls_honored = frozenset({"trtllm.cutlass.grouped_gemm.none"})

    def __init__(self, model_config: ModelConfig):
        cap = torch.cuda.get_device_capability()
        if cap != _SM:
            raise ValueError(f"Ultra requires sm_{_SM[0]}{_SM[1]}, got sm_{cap[0]}{cap[1]}")
        cfg = model_config.pretrained_config
        super().__init__(
            NemotronUltraTep4ModelingV2(model_config),
            model_config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )

    def load_weights(self, weights: Mapping[str, Any], *args: Any, **kwargs: Any) -> None:
        _weights.MODEL_WEIGHTS.load(self, weights)

    def finalize_collective_load(self) -> None:
        """Open the shared IPC workspace only after all ranks report a successful load."""
        # A cold AUTO workspace exchanges TP handles. A GMS peer can still fail
        # identity validation while this rank is running its local cache hooks.
        args = allreduce_group_args(self.model.model_config.mapping, int(_ALLREDUCE_STRATEGY))
        self.model.ar_args = args
        if self.draft_model is not None:
            for layer in self.draft_model.mtp_layers:
                layer.ar_args = args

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
