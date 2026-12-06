# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-NVFP4 decode on sixteen GB300 (SM103) ranks: attention DP 16 with MegaMoE CuTe DSL expert parallelism.

The layers are the built-in DeepSeek-V3 / GLM layers (the same weights, kernels and precision). This target adds the
decode levers measured for this deployment, every one at the checkpoint's precision and bit for bit the built-in
path's MoE outputs:

* MegaMoE one-round push dispatch for the FC2-weighted GLM MoE (EP16 and EP32, buckets of at most 256 tokens per
  rank): one cross-rank round instead of the metadata-push router's three; FC1 reads the same bytes and the bf16
  combine is unchanged. Fence-free at both widths (tagged route and LL words), from 32 pusher CTAs at both.
* Speculative first-wave weight prefetch (with the one-round dispatch): while the kernel waits behind its router for
  the routing, its epilogue warps bulk-prefetch into L2 the FC1 weights the first wave will most likely claim (local
  experts in order, one token block each). HBM is otherwise idle there; the TMA tiles, their order and every output
  are unchanged, a wrong guess only costs L2 room.
* Sigmoid top-8 routing (one group) fused with the NVFP4 input quantization into one launch that writes the MegaMoE
  launch bucket: identical expert ids and order, NVFP4 rows, scales and routing weights (formed in double, as the
  noAuxTc kernel does) bit for bit.
* The MegaMoE schedule of DeepSeek-V4.1 Flash's small rungs for the decode buckets (<= 256 tokens per rank):
  cluster 4 (2 as fallback) with an atomic work counter instead of cluster 2 with a grid stride. The same
  256x128x256 tiles and K order, so the expert outputs are bit for bit the default schedule's.
* Padding rows routed nowhere: under attention DP every rank runs the graph of the fleet's busiest batch, and the
  CUDA-graph padding requests (and an idle rank's dummy) have identical inputs, so all their rows pick the same 8
  experts and the ranks that own them pace the step. The fused route+quant gives the rows past the live-row bound
  (``padding_rows``) expert -1, which the dispatch drops; the live rows' routes and outputs are unchanged.
* Room for the shared expert (EP16): the decode-bucket MegaMoE grid leaves 8 SMs free (``reserve_megamoe_sms``),
  so the BF16 shared expert's SiLU and FC2 on the aux stream run beside MegaMoE instead of after its grid sync; each
  work tile is still computed whole by one CTA, so the outputs are unchanged.
* The MoE layer tail in one kernel (``topk_reduce_add_rmsnorm``) in the decode buckets: the MegaMoE launch
  skips its top-k reduce, and one kernel reduces the combine plane with the top-k weights, adds the shared
  expert output and runs the next layer's residual add + RMSNorm, instead of the op's TopkReduce, PyTorch's
  BF16 add and FlashInfer's FusedAddRMSNorm. Same rounding points, so the new residual and the normalized
  rows are bit for bit the three kernels'. Only where that holds (``_moe_tail_fusion_applies``); every
  other forward runs the built-in tail.
* The DSA indexer scores the six-row MTP5 verify window in one pass over each request's indexer K cache (one
  128 x 192 MMA tile per 128 tokens instead of two atoms of three rows, which read the K cache twice), streamed
  evict-first so the logits stay in L2 for the top-k (``indexer.py``). Bit-identical logits; the top-k call is
  unchanged.

* Latency: the MTP draft head's greedy token in one launch per draft pass (``lt_draft_argmax.py``: the slice's
  first maximum, the key to the row's owner only, the maximum over the ranks), the token embedding in one launch
  (``lt_prologue.py``), the LM heads' exchanges as Lamport words with the target logits written in vocabulary order
  by the column exchange (``lt_exchange.py``, ``vocab_parallel_head.py``), the MTP layer's input in one launch
  (``lt_mtp_input.py``), the draft loop's integer glue in one launch each (``lt_draft_glue.py``), the target tokens
  of all-greedy decode-graph steps picked on the target head's vocabulary slices in one launch, without the logits
  exchange (``lt_sample.py``; its temperature mode stays off). All bit for bit.
"""

import types

import torch

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE, get_env_enable_pdl
from tensorrt_llm._torch.models.modeling_deepseekv3 import (
    DeepseekV3DecoderLayer,
    DeepseekV3Gate,
    Deepseekv3MoE,
    GlmMoeDsaForCausalLM,
)
from tensorrt_llm._torch.modules.multi_stream_utils import maybe_execute_in_parallel
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
    register_shape_tuned_megamoe_tactic,
    reserve_megamoe_sms,
)
from tensorrt_llm._torch.moe.fused_moe.mega_moe import TrtllmCutedslMegaMoeNvfp4Impl
from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_cute_dsl import DeferredTopkReduce
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_mega_moe_kernel import (  # noqa: E501
    enable_one_round_dispatch_fc2_weighted,
    enable_speculative_weight_prefetch,
)
from tensorrt_llm._torch.utils import EventType, is_torch_compiling
from tensorrt_llm.logger import logger

from .indexer import enable_one_pass_indexer
from .kernels import router_logits as sx_router

# DeepSeek-V4.1 Flash's SM103 small-rung tactic (tile, cluster, fallback cluster, schedule, work distribution,
# epilogue, 2-CTA, preferred clusters, fallback clusters, epilogue flag batches).
_DECODE_TACTIC = (
    [256, 128, 256],
    [4, 1, 1],
    [2, 1, 1],
    ("grouped", 512),
    "atomic_counter",
    "epi_warps",
    True,
    2,
    1,
    (1, 4),
)
_DECODE_MAX_TOKENS_PER_RANK = 256
# SMs the EP16 decode-bucket MegaMoE grid leaves to the aux stream (the BF16 shared expert's SiLU and FC2).
_EP16_RESERVED_SMS = 8
# The same at EP32 (with the shared expert forked after the router GEMM): its FC2 ended 2.1-2.4 us after MegaMoE at
# b2 / b4 and the tail waited for it. DEP32 paired ladder (98k, two pairs of 8 vs none on the same nodes):
# -0.171 / -0.162 / -0.088 / -0.060 ms at b2 / b3 / b4 / b6; 4, 12 and 16 SMs read the same within ~0.03 ms.
_EP32_RESERVED_SMS = 8
# From this EP width the shared expert forks to the aux stream after the router GEMM instead of before it: beside it,
# its split-K FC1 slows the router GEMM (cuBLAS split-K from 18 rows), which sits on the MoE's critical path. Same
# kernels on the same tensors (bitwise). EP32 b2 / b3 / b4: +0.00 / -0.20 / -0.27 ms; EP16 was
# mixed, so it keeps the fork before the gate.
_SHARED_FORK_AFTER_GATE_MIN_EP = 32


def _is_glm53_decode_key(key) -> bool:
    """GLM-5.3's routed experts at EP16 on SM103 in a decode bucket: top-8, 16 experts per rank, hidden 6144,
    intermediate 2048, top-k weights at FC2, standalone top-k reduce, BF16 combine (``_megamoe_problem_key``)."""
    return (
        key[0] == 103
        and key[1] == 16
        and key[2] == 8
        and key[3] == 16
        and key[4] == 6144
        and key[5] == 2048
        and key[7] <= _DECODE_MAX_TOKENS_PER_RANK
        and not key[9]
        and not key[13]
        and key[14] == "bf16"
    )


def _megamoe_backend(layer):
    """The layer's MegaMoE CuTe DSL backend, or None."""
    mlp = getattr(layer, "mlp", None)
    if not isinstance(mlp, Deepseekv3MoE):
        return None
    backend = getattr(mlp.experts, "backend", None)
    return backend if isinstance(backend, TrtllmCutedslMegaMoeNvfp4Impl) else None


def _next_norm_is_plain(norm) -> bool:
    """Whether ``norm(hidden_states, residual)`` runs FlashInfer's BF16 FusedAddRMSNorm (``RMSNorm.forward``)."""
    return (
        type(norm) is RMSNorm
        and IS_FLASHINFER_AVAILABLE
        and norm.nvfp4_scale is None
        and norm.fp8_scale is None
        and not norm.fp8_per_token_out
        and not norm.return_hp_output
        and not norm.use_cuda_tile
        and not norm.use_gemma
        and norm.weight.dtype == torch.bfloat16
    )


def _moe_tail_fusion_applies(
    layer, hidden_states, residual, all_rank_num_tokens, spec_metadata
) -> bool:
    """Whether this MoE forward may end with ``topk_reduce_add_rmsnorm``: attention DP over MegaMoE with
    EP > 1, a separate BF16 shared expert, one MegaMoE launch of a decode bucket (<= 256 tokens per rank),
    the next norm FlashInfer's plain BF16 add + RMSNorm, and no hidden states captured at this layer."""
    static_ok = layer.__dict__.get("_moe_tail_static_ok")
    if static_ok is None:
        mlp = layer.mlp
        backend = _megamoe_backend(layer)
        norm = layer.next_layer_layernorm
        static_ok = (
            backend is not None
            and backend.ep_size > 1
            and mlp.use_dp
            and mlp.shared_experts is not None
            and mlp.shared_output_scale is None
            and norm is not None
            and _next_norm_is_plain(norm)
            and tuple(norm.weight.shape) == (layer.hidden_size,)
            and norm.weight.is_contiguous()
        )
        if static_ok:
            # FlashInfer's CuTe DSL norm; imported only where the fusion may apply.
            from .topk_reduce_add_rmsnorm import topk_reduce_add_rmsnorm_matches_flashinfer

            static_ok = topk_reduce_add_rmsnorm_matches_flashinfer(
                norm.weight.device, layer.hidden_size
            )
        layer._moe_tail_static_ok = static_ok
    return (
        static_ok
        and not layer.fusion_config.PRE_MOE_FUSION
        and not layer.fusion_config.POST_MOE_FUSION
        and not is_torch_compiling()
        # Attached after load (setup_aliases); a quantizing norm is not the plain one.
        and _next_norm_is_plain(layer.next_layer_layernorm)
        and all_rank_num_tokens is not None
        and max(all_rank_num_tokens) <= _DECODE_MAX_TOKENS_PER_RANK
        and max(all_rank_num_tokens) <= layer.mlp.experts.moe_max_num_tokens
        and isinstance(hidden_states, torch.Tensor)
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and hidden_states.shape[1] == layer.hidden_size
        and residual.dtype == torch.bfloat16
        and residual.shape == hidden_states.shape
        and residual.is_contiguous()
        and not (spec_metadata is not None and spec_metadata.is_layer_capture(layer.layer_idx))
    )


def _shared_fork_after_gate(mlp) -> bool:
    """Whether this decode-bucket MoE runs the router GEMM before forking the BF16 shared expert to the aux stream
    (``_SHARED_FORK_AFTER_GATE_MIN_EP``); the router logits are the gate's own (``DeepseekV3Gate.forward``)."""
    return (
        _SHARED_FORK_AFTER_GATE_MIN_EP is not None
        and mlp.experts.backend.ep_size >= _SHARED_FORK_AFTER_GATE_MIN_EP
    )


_sx_router_checked = {}


def _gate_logits(mlp, hidden_states):
    """``mlp.gate(hidden_states)``, bit for bit; up to 16 rows by the router kernel (``kernels/router_logits.py``) where
    it serves the gate (``DeepseekV3Gate.forward``'s op path, BF16 [M, 6144] rows, the [256, 6144] weight), inside CUDA
    graph capture. The first eager call of each row count runs both and compares the logits' bytes; a row count first
    seen during graph capture, or one whose bytes differed, keeps the op."""
    gate = mlp.gate
    if (
        type(gate).forward is not DeepseekV3Gate.forward
        or gate._locality_domain_weight_shards is not None
        or gate.use_cute_dsl_bf16_gemm
        or not sx_router.can_run(hidden_states, gate.weight)
    ):
        return gate(hidden_states)
    rows = hidden_states.shape[0]
    ok = _sx_router_checked.get(rows)
    if ok is None:
        if torch.cuda.is_current_stream_capturing():
            return gate(hidden_states)
        pdl = bool(get_env_enable_pdl())
        sx_router.precompile(pdl)
        ref = gate(hidden_states)
        got = sx_router.router_logits(hidden_states, gate.weight, use_pdl=pdl)
        ok = bool(torch.equal(ref.view(torch.int32), got.view(torch.int32)))
        _sx_router_checked[rows] = ok
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 MegaMoE: router logits kernel for {rows} rows: byte check against "
            f"dsv3_router_gemm_op {'equal, engaged' if ok else 'DIFFERS, kept the op'}"
        )
        return ref
    if not ok or not torch.cuda.is_current_stream_capturing():
        # Eager calls keep the op: the kernel's Python launch costs ~27 us of host time against the op's ~14.
        return gate(hidden_states)
    return sx_router.router_logits(hidden_states, gate.weight, use_pdl=bool(get_env_enable_pdl()))


def _moe_with_deferred_topk_reduce(mlp, hidden_states, all_rank_num_tokens):
    """``Deepseekv3MoE.forward`` (attention DP, BF16 input) with the MegaMoE top-k reduce left to the caller.

    Returns ``(DeferredTopkReduce, shared_output)``, or the finished MoE output when the backend did not
    defer (then exactly the built-in ``shared_output.add_(routed_output)``).
    """

    def _compute_shared_output():
        return mlp.shared_experts(hidden_states)

    # EP32: the router GEMM runs before the shared expert forks to the aux stream (see _SHARED_FORK_AFTER_GATE_MIN_EP).
    router_logits = _gate_logits(mlp, hidden_states) if _shared_fork_after_gate(mlp) else None

    def _compute_routed_output():
        mlp.experts.backend.defer_next_topk_reduce(hidden_states.shape[0])
        if router_logits is None:
            return mlp.compute_routed_output(hidden_states, None, all_rank_num_tokens, True)
        # ``compute_routed_output`` on SM103 (no DP padding) with the gate's logits.
        return mlp.experts(
            hidden_states,
            router_logits,
            do_finalize=True,
            output_dtype=hidden_states.dtype,
            all_rank_num_tokens=all_rank_num_tokens,
            use_dp_padding=False,
        )

    routed_output, shared_output = maybe_execute_in_parallel(
        _compute_routed_output,
        _compute_shared_output,
        mlp.event_dict[EventType.Main],
        mlp.event_dict[EventType.MoeShared],
        mlp.aux_stream,
        disable_on_compile=True,
    )
    if isinstance(routed_output, DeferredTopkReduce):
        return routed_output, shared_output
    return shared_output.add_(routed_output)


_fused_tail_logged = False


def _forward_moe_fused_tail(self, hidden_states, attn_metadata, residual, spec_metadata=None):
    """``DeepseekV3DecoderLayer.forward_MoE`` with the MoE tail in one kernel where it is exact."""
    all_rank_num_tokens = attn_metadata.all_rank_num_tokens
    if not _moe_tail_fusion_applies(
        self, hidden_states, residual, all_rank_num_tokens, spec_metadata
    ):
        return DeepseekV3DecoderLayer.forward_MoE(
            self, hidden_states, attn_metadata, residual, spec_metadata
        )
    hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
    out = _moe_with_deferred_topk_reduce(self.mlp, hidden_states, all_rank_num_tokens)
    if isinstance(out, torch.Tensor):
        return self._apply_next_layer_layernorm(out, residual)
    deferred, shared_output = out
    if shared_output.dtype != torch.bfloat16 or tuple(shared_output.shape) != tuple(residual.shape):
        raise RuntimeError(
            f"GLM-5.3 MoE tail: shared expert output {shared_output.dtype} {tuple(shared_output.shape)} does not "
            f"match the residual {tuple(residual.shape)}"
        )
    if not shared_output.is_contiguous():
        shared_output = shared_output.contiguous()
    from .topk_reduce_add_rmsnorm import topk_reduce_add_rmsnorm

    norm = self.next_layer_layernorm
    topk_reduce_add_rmsnorm(
        deferred.plane,
        deferred.topk_idx,
        deferred.topk_weights,
        deferred.num_experts,
        shared_output,
        residual,
        norm.weight,
        norm.variance_epsilon,
        enable_pdl=get_env_enable_pdl(),
    )
    global _fused_tail_logged
    if not _fused_tail_logged:
        _fused_tail_logged = True
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 MegaMoE: fused MoE tail (top-k reduce + shared add + add-RMSNorm) "
            f"launched at layer {self.layer_idx}, {shared_output.shape[0]} rows, {deferred.num_experts} experts"
        )
    return shared_output, residual


class ModelingV2Glm53Nvfp4Sm103Dep16MegaMoe(GlmMoeDsaForCausalLM):
    """The built-in GLM-5.3 model with this deployment's MegaMoE decode levers on."""

    def __init__(self, model_config):
        # Before any MegaMoE kernel or symmetric workspace exists. EP16 and EP32: the dispatch is fence-free at both
        # (the fenced path's GPU-wide system fence stalled some decode steps); wider EP keeps the metadata-push router.
        one_round = model_config.mapping.moe_ep_size <= 32
        if one_round:
            enable_one_round_dispatch_fc2_weighted()
            # The first wave's FC1 weights stream into L2 while the routing is exchanged (one-round kernels only).
            enable_speculative_weight_prefetch()
        register_shape_tuned_megamoe_tactic(_is_glm53_decode_key, _DECODE_TACTIC)
        # SMs the decode-bucket grid leaves to the aux stream's shared-expert SiLU / FC2 (EP16, EP32).
        if model_config.mapping.moe_ep_size == 16:
            reserve_megamoe_sms(_EP16_RESERVED_SMS)
        elif model_config.mapping.moe_ep_size == 32:
            reserve_megamoe_sms(_EP32_RESERVED_SMS)
        super().__init__(model_config)
        megamoe = [m for m in self.modules() if isinstance(m, TrtllmCutedslMegaMoeNvfp4Impl)]
        fused = sum(int(module.enable_fused_sigmoid_route_quant()) for module in megamoe)
        skipped = sum(int(module.skip_padding_rows()) for module in megamoe)
        # The MoE tail in one kernel, on this model's own decoder layers (not the draft layers).
        tails = 0
        for layer in self.model.layers[: self.config.num_hidden_layers]:
            if (
                isinstance(layer, DeepseekV3DecoderLayer)
                and type(layer).forward_MoE is DeepseekV3DecoderLayer.forward_MoE
                and _megamoe_backend(layer) is not None
            ):
                layer.forward_MoE = types.MethodType(_forward_moe_fused_tail, layer)
                tails += 1
        # The indexer's verify-window scoring in one K-cache pass, on every built-in DSA indexer (MTP layers included).
        indexers = enable_one_pass_indexer(self)
        # Decode sparse MLA on the CuTe DSL kernel, per query row (sparse_mla.py), on every DSA layer.
        from .sparse_mla import adopt_attention_libraries

        sparse_mla_layers = adopt_attention_libraries(self)
        if sparse_mla_layers == 0:
            raise RuntimeError(
                "GLM-5.3 SM103 DEP16: found no DSA attention backend for the sparse MLA library"
            )
        logger.info(
            "modeling_v2 GLM-5.3 SM103 DEP16: per-row CuTe sparse MLA library on "
            f"{sparse_mla_layers} DSA attention backends"
        )
        # The attention BF16 projections (o_proj, q_b_proj, fused A) of 1-32-row calls on the weight-streaming
        # tcgen05 GEMM (attn_gemm.py): FP32 accumulation, one BF16 rounding, another summation order than cuBLAS.
        from .attn_gemm import enable_attention_stream_gemm

        stream_gemm_counts = enable_attention_stream_gemm(self)
        # q_b_proj right behind the q_a norm, the latent concat on the aux stream (proj_order.py; bit for bit).
        from .proj_order import enable_qb_before_cat

        qb_first = enable_qb_before_cat(self)
        # The MLA RoPE kernel ahead of w_uk, the q_nope FP8 rows from w_uk's epilogue (mla_qrope.py; bit for bit).
        from .mla_qrope import enable_rope_ahead_of_wuk

        rope_ahead = enable_rope_ahead_of_wuk(self)
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DEP16: MLA RoPE ahead of w_uk on {rope_ahead} MLA modules"
        )
        # The target LM head vocabulary-parallel over the attention-DP group (vocab_parallel_head.py): bit for bit the
        # full head's logits, ~1/world of its weight bytes per decode step.
        from .vocab_parallel_head import enable_vocab_parallel_target_head

        vocab_parallel_head = enable_vocab_parallel_target_head(self)
        # The MTP draft heads vocabulary-parallel over the whole group with peer-memory row and argmax gathers
        # (vocab_parallel_draft_head.py): the built-in draft tokens, 1/world of the head per draft step.
        from .vocab_parallel_draft_head import enable_vocab_parallel_draft_heads

        draft_heads = enable_vocab_parallel_draft_heads(self)
        # The generation-step attention-side small kernels fused where exact (dsa_decode.py): the q_a / kv_a
        # norms and the latent row in one kernel; on full-indexer layers the indexer RoPE, FP8 Q/K, head weights and
        # K-cache write in one kernel. Bit for bit the built-in kernels' outputs.
        from .dsa_decode import enable_fused_dsa_projection

        fused_projection = enable_fused_dsa_projection(self)
        # The post-attention residual add + RMSNorm one CTA per row (add_rmsnorm.py), FlashInfer's bits.
        from .add_rmsnorm import enable_post_attention_add_rmsnorm

        post_norms = enable_post_attention_add_rmsnorm(self, _next_norm_is_plain)
        # The MTP draft head's argmax, key exchange and own-row pick in one launch (lt_draft_argmax.py) and the
        # token embedding of the step and of every draft pass in one launch (lt_prologue.py). Bit for bit.
        from .lt_draft_argmax import enable_lt_draft_argmax
        from .lt_prologue import enable_one_launch_embedding

        lt_draft_argmax = enable_lt_draft_argmax(self)
        lt_embeddings = enable_one_launch_embedding(self)
        # The MTP layer's input (embedding + enorm + hnorm + cat) in one launch, FlashInfer's norm bits
        # (lt_mtp_input.py); the draft loop's step-0 gather ids and next new tokens in one launch each
        # (lt_draft_glue.py).
        from .lt_draft_glue import enable_draft_glue
        from .lt_mtp_input import enable_mtp_input_fusion

        lt_mtp_inputs = enable_mtp_input_fusion(self, _next_norm_is_plain)
        lt_draft_glue = enable_draft_glue(self)
        # Target tokens of all-greedy decode-graph steps on the vocabulary slices, no logits exchange
        # (lt_sample.py; greedy only: bit for bit torch.argmax of the gathered logits).
        from .lt_sample import enable_th_sampling

        lt_th_sampling = vocab_parallel_head and enable_th_sampling(self)
        # O48: the model's own layers' o_proj at 33-48 rows leaves its split-K reduce to that norm (attn_gemm.py;
        # bit for bit, checked on eager calls). Not the MTP layers: they pick rows between o_proj and the norm.

        o48_layers = 0  # O48 off (+0.036 / +0.039 ms at b6)
        # The step's block-table uploads (INDEX_KEY offsets, expanded page table, TopK table) skipped when the
        # device buffer already holds them (lt_boundary.py B2: the device state is the same bits).
        # On generation-only decode-graph replays, the eager DSA metadata work the graph rebuilds in-graph before
        # any reader (MQA-logits schedule, slot mappings, generation indptrs, req_idx) goes to host twins
        # (lt_boundary.py B, gated there on those steps).
        from .lt_boundary import enable_block_table_skip, enable_boundary_trim

        lt_block_tables = enable_block_table_skip()
        lt_boundary_trim = enable_boundary_trim()
        # The MTP draft passes that reuse the shared top-k run no indexer projection or K-cache write; the next
        # step's pass 0 rewrites those keys before any read (lt_draft_indexer.py). Tokens unchanged.
        from .lt_draft_indexer import enable_draft_indexer_skip

        lt_draft_indexer = enable_draft_indexer_skip(self)
        # R1b: the router GEMM at 17-96 rows on an mma.sync kernel (r1b_router.py, kernels/router_logits_mma.py)
        # in place of dsv3_router_gemm_op's cuBLAS split-K; FP32 accumulation, not bitwise to cuBLAS.
        from .r1b_router import enable_router_r1b

        enable_router_r1b(self)
        logger.info(
            "modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: one-round dispatch "
            f"{'on' if one_round else 'off'} (speculative first-wave weight prefetch with it), "
            f"fused sigmoid route+quant on {fused} MegaMoE layers, small-rung MegaMoE schedule for decode buckets, "
            f"padding rows routed nowhere on {skipped} MegaMoE layers, fused MoE tail on {tails} layers, "
            f"one-pass indexer scoring on {indexers} indexers, "
            f"stream_gemm attention projections {stream_gemm_counts}, "
            f"q_b ahead of the latent concat on {qb_first} layers, "
            f"target LM head vocabulary-parallel {'on' if vocab_parallel_head else 'off'}, "
            f"peer-memory vocabulary-parallel draft heads on {draft_heads} MTP heads, "
            f"fused DSA projection on {fused_projection} MLA modules, "
            f"one-CTA-per-row post-attention add + RMSNorm on {post_norms} layers, "
            f"one-launch draft argmax {'on' if lt_draft_argmax else 'off'}, "
            f"one-launch embedding on {lt_embeddings} tables, "
            f"one-launch MTP input on {lt_mtp_inputs} layers, "
            f"one-launch draft-loop glue {'on' if lt_draft_glue else 'off'}, "
            f"greedy target tokens on the vocabulary slices {'on' if lt_th_sampling else 'off'}, "
            f"o_proj 33-48-row split-K reduce in that norm on {o48_layers} layers, "
            f"unchanged block-table uploads skipped {'on' if lt_block_tables else 'off'}, "
            f"eager DSA metadata trimmed on decode-graph replays {'on' if lt_boundary_trim else 'off'}, "
            f"no indexer work in shared-top-k draft passes {'on' if lt_draft_indexer else 'off'}"
        )

    @property
    def runtime_hooks(self):
        """The speculative base's step-loop hooks plus prompts to owners.

        Under multi-rank MPI attention DP, rank 0 sends each admitted request's prompt only to the rank that owns it
        (RequestBroadcaster ``prompts_to_owners``) instead of broadcasting every prompt to every rank, so a long
        prompt's broadcast no longer delays the whole lockstep fleet's next step (DEP32 end-to-end runs showed
        late-start passes with the full-prompt broadcast). The executor applies it only where its own conditions hold
        (attention DP over the whole world, a router that reads no prompt tokens). Host data movement only: tokens
        unchanged."""
        import dataclasses

        from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

        base = super().runtime_hooks
        if base is None:
            return RuntimeHooks(prompts_to_owners=True)
        return dataclasses.replace(base, prompts_to_owners=True)
