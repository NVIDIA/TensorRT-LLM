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
passes every argument to every op at the call site, and shares layer views with the breakable prefill target.
"""

import os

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
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (  # noqa: E501
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.gemm.cublas_scaled_mm import (  # noqa: E501
    cublas_scaled_mm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.norm.moe_add_rmsnorm import (
    fused_moe_output_norm,
    separate_moe_output_norm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.norm.rms_norm_gated_grouped import (  # noqa: E501
    MAX_FP8_NORM_ROWS,
    rms_norm_gated_grouped,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.quantization.relu2_static_fp8 import (  # noqa: E501
    relu2_static_fp8,
    supports_relu2_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.quantization.static_quantize_e4m3_per_tensor import (  # noqa: E501
    static_quantize_e4m3_per_tensor,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.cake_ssd_fp32 import (
    CakeSsdRunners,  # noqa: E501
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
from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.logger import logger

from ..adp_moe_config import moe_token_cap, selected_moe_backend
from ..attention import ATTENTION_CONSTANTS, attention_step_args
from ..ops.ssm.prefill import prefill_scan
from ..ops.ssm.verify_mamba import rounding_seeds, verify_mamba
from . import weights as _weights
from .breakable import BreakablePrefillTarget, _breakable_adp_prefill
from .exchange import exchange_policy, freeze_exchange_policy
from .layers import (
    _PAD_SLOT_ID,
    _Attention,
    _Bound,
    _compact_routed_experts,
    _dp_pad_rows,
    _layer_views,
    _Mamba,
    _routed_experts,
)

_SM = (10, 0)


class NemotronUltraDep4ModelingV2(DecoderModel):
    def __init__(self, model_config: ModelConfig):
        super().__init__(model_config)
        policy = exchange_policy(model_config)
        self.moe_token_cap = moe_token_cap(model_config)
        self.compact_required = policy.required
        self.moe_backend = selected_moe_backend(model_config)
        self.compact_moe = policy.compact
        # Both producers default off. Opt in on GB200 for the fused Mamba
        # norm/FP8 projection input and shared expert ReLU²/FP8 conversion.
        self.mamba_norm_fp8 = os.environ.get("TRTLLM_ULTRA_MAMBA_NORM_FP8", "0") == "1"
        self.shared_relu2_fp8 = os.environ.get("TRTLLM_ULTRA_SHARED_RELU2_FP8", "0") == "1"
        # CuTe DSL defaults to a fused MoE sum and RMSNorm. Disable to
        # compare against the separate sum, or opt in for TRTLLM-Gen.
        default_fusion = "1" if self.moe_backend == "CUTEDSL" else "0"
        self.moe_output_fusion = (
            os.environ.get("TRTLLM_ULTRA_MOE_OUTPUT_FUSION", default_fusion) == "1"
        )
        self.moe_output_norm = (
            fused_moe_output_norm if self.moe_output_fusion else separate_moe_output_norm
        )
        # Off by default. Enable the fused gather and fresh-state reset
        # for chunked prompts with recurrent prefix reuse.
        self.ssm_init_fusion = os.environ.get("TRTLLM_ULTRA_SSM_INIT_FUSION", "0") == "1"
        # Off by default. Use Cake for eligible GB200 prefill batches
        # when FlashInfer SSDCombined supports the FP32 state contract.
        self.cake_runners = CakeSsdRunners()
        self.cake_ssd = os.environ.get("TRTLLM_ULTRA_CAKE_SSD", "0") == "1"
        self.cake_d: dict[int, torch.Tensor] = {}
        logger.info(f"Ultra Modeling V2 ADP4 MoE backend={self.moe_backend}")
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

    @property
    def mtp_layer_cls(self) -> type[nn.Module]:
        from .mtp import UltraMtpLayer

        return UltraMtpLayer

    def embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        return nn.functional.embedding(token_ids, self.w["embed"])

    def post_load_weights(self) -> None:
        """Construct the two targets, now that the weights are real.

        Called by the loader's module walk after materialization. Must never
        run from `__init__`, where the containers are still meta.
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
            if torch.equal(d_fp32, d_bf16.to(torch.float32)):
                self.cake_d = dict(zip(self.dims.mamba_layers, d_bf16.unbind(0), strict=True))
            else:
                logger.warning(
                    "Ultra Mamba D is not exactly representable in BF16, using Triton SSD"
                )
                self.cake_ssd = False
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)

        self._breakable = BreakablePrefillTarget(self)

    # A GMS reader maps final tensors and skips the full post-load walk.
    cache_derived_state = post_load_weights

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
        si_ctx = si[:nc]
        si_gen = si[nc:ns]
        has_gen = ns > nc

        if inputs_embeds is None:
            h = nn.functional.embedding(input_ids, core.w["embed"])
        else:
            h = inputs_embeds
        num_tokens = h.shape[0]
        mamba_norm_fp8 = core.mamba_norm_fp8 and 0 < num_tokens <= MAX_FP8_NORM_ROWS
        shared_relu2_fp8 = core.shared_relu2_fp8 and supports_relu2_fp8(num_tokens)
        pad_rows = _dp_pad_rows(md, num_tokens, core.model_config.mapping.tp_rank)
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
                        L, x_pad, d, core.model_config.mapping, token_cap=core.moe_token_cap
                    )
                else:
                    gathered = allgather(x_pad.contiguous(), None, group, pg)
                    partial = _routed_experts(
                        L, gathered, d, core.moe_backend, token_cap=core.moe_token_cap
                    )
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
        mamba_norm_fp8 = core.mamba_norm_fp8 and 0 < num_tokens <= MAX_FP8_NORM_ROWS
        shared_relu2_fp8 = core.shared_relu2_fp8 and supports_relu2_fp8(num_tokens)
        pad_rows = _dp_pad_rows(md, num_tokens, core.model_config.mapping.tp_rank)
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
                        L, x_pad, d, core.model_config.mapping, token_cap=core.moe_token_cap
                    )
                else:
                    gathered = allgather(x_pad.contiguous(), None, group, pg)
                    partial = _routed_experts(
                        L, gathered, d, core.moe_backend, token_cap=core.moe_token_cap
                    )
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
    collective_policy = staticmethod(freeze_exchange_policy)
    step_targets = (PrefillTarget, BreakablePrefillTarget, DecodeTarget)
    resets_recurrent_state_in_context = True
    moe_impls_honored = frozenset({"trtllm.trtllm_gen.fused_moe.nvfp4"})
    draft_moe_impls_honored = frozenset({"trtllm.cutlass.grouped_gemm.none"})

    def __init__(self, model_config: ModelConfig):
        cap = torch.cuda.get_device_capability()
        if cap != _SM:
            raise ValueError(f"Ultra requires sm_{_SM[0]}{_SM[1]}, got sm_{cap[0]}{cap[1]}")
        cfg = model_config.pretrained_config
        super().__init__(
            NemotronUltraDep4ModelingV2(model_config),
            model_config=model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )

    def load_weights(self, weights, *args, **kwargs):
        _weights.MODEL_WEIGHTS.load(self, weights)

    def finalize_collective_load(self) -> None:
        """Negotiate after all readers, writers and local child initializers finish."""
        compact = _weights.MODEL_WEIGHTS.can_exchange_quantized_inputs(self.model)
        self.model.compact_moe = compact
        if self.draft_model is not None:
            self.draft_model.mtp_layers[0].compact_moe = compact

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
