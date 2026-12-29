# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import List, Optional, Tuple

import torch
from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

import tensorrt_llm.quantization.utils.fp4_utils as fp4_utils

from ..._utils import get_sm_version
from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if IS_CUTLASS_DSL_AVAILABLE:
    from .cute_dsl_custom_ops import GroupedGemmInputsHelper

# Keep module-level references to ordered-effect handles so FX/AOT dead-code
# elimination never strips cross-GPU synchronization ops that have no tensor outputs.
_ENGRAM_EFFECT_HANDLES: List[object] = []


def _register_fake():

    @torch.library.register_fake("trtllm::moe_rebalance_halo_r_submit_fused")
    def _(handle: int, routes: torch.Tensor, spin_cycles: int) -> None:
        return None

    @torch.library.register_fake("trtllm::moe_rebalance_halo_r_wait_routes")
    def _(handle: int, stream: int) -> None:
        return None

    @torch.library.register_fake("trtllm::moe_rebalance_halo_r_join")
    def _(handle: int) -> None:
        return None

    @torch.library.register_fake("trtllm::allreduce")
    def allreduce(
        input: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        scale: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        workspace: Optional[torch.Tensor],
        group: List[int],
        strategy: int,
        op: int,
        eps: float,
        trigger_completion_at_end: bool,
    ) -> List[torch.Tensor]:
        from tensorrt_llm.functional import AllReduceFusionOp
        if op == int(AllReduceFusionOp.NONE):
            return [torch.empty_like(input)]
        elif op == int(AllReduceFusionOp.RESIDUAL_RMS_NORM):
            norm_out = torch.empty_like(input)
            residual_out = torch.empty_like(input)
            return [norm_out, residual_out]
        elif op == int(AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8):
            quant_out = torch.empty_like(input, dtype=torch.float8_e4m3fn)
            residual_out = torch.empty_like(input)
            return [quant_out, residual_out]
        elif op == int(AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_FP8):
            norm_out = torch.empty_like(input)
            quant_out = torch.empty_like(input, dtype=torch.float8_e4m3fn)
            residual_out = torch.empty_like(input)
            return [norm_out, quant_out, residual_out]
        elif op == int(AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4):
            fp4_shape, scale_shape = fp4_utils.get_fp4_shape(input.shape, 16)
            quant_fp4 = input.new_empty(fp4_shape, dtype=torch.uint8)
            scale_fp4 = input.new_empty(scale_shape, dtype=torch.uint8)
            residual_out = torch.empty_like(input)
            return [quant_fp4, scale_fp4, residual_out]
        elif op == int(AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_NVFP4):
            fp4_shape, scale_shape = fp4_utils.get_fp4_shape(input.shape, 16)
            quant_fp4 = input.new_empty(fp4_shape, dtype=torch.uint8)
            scale_fp4 = input.new_empty(scale_shape, dtype=torch.uint8)
            norm_out = torch.empty_like(input)
            residual_out = torch.empty_like(input)
            return [norm_out, quant_fp4, scale_fp4, residual_out]
        else:
            return [torch.empty_like(input)]

    @torch.library.register_fake("trtllm::autotuned_allreduce")
    def _(
        input: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        scale: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        workspace: Optional[torch.Tensor],
        group: List[int],
        strategy: int,
        op: int,
        eps: float,
        trigger_completion_at_end: bool,
    ) -> List[torch.Tensor]:
        return allreduce(input, residual, norm_weight, scale, bias, workspace,
                         group, strategy, op, eps, trigger_completion_at_end)

    @torch.library.register_fake("trtllm::register_allreduce_tactic")
    def _(
        input: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        scale: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        workspace: Optional[torch.Tensor],
        group: List[int],
        op: int,
        bucket: int,
        tactic: int,
    ) -> None:
        return None

    @torch.library.register_fake("trtllm::clear_allreduce_tactic_cache")
    def _() -> None:
        return None

    @torch.library.register_fake("trtllm::allreduce_pg")
    @torch.library.register_fake("trtllm::allreduce_pg_by_name")
    def _(
        input: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_weight: Optional[torch.Tensor],
        scale: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        workspace: Optional[torch.Tensor],
        group: List[int],
        rank: int,
        pg,
        strategy: int,
        op: int,
        eps: float,
        trigger_completion_at_end: bool,
    ):
        return allreduce(input, residual, norm_weight, scale, bias, workspace,
                         group, strategy, op, eps, trigger_completion_at_end)

    @torch.library.register_fake("trtllm::allreduce_pg_warmup_by_name")
    def _(token: torch.Tensor, group: List[int], rank: int,
          group_name: str) -> torch.Tensor:
        return token

    # MNNVL Allreduce
    @torch.library.register_fake("trtllm::mnnvl_fusion_allreduce")
    def _(input,
          gamma,
          residual,
          epsilon,
          buffer,
          buffer_flags,
          rmsnorm_fusion,
          scale=None,
          fusion_op: int = 0,
          fp8_payload: bool = False,
          trigger_completion_at_end: bool = True):
        from tensorrt_llm.functional import AllReduceFusionOp
        op = AllReduceFusionOp(fusion_op)
        if op == AllReduceFusionOp.NONE and rmsnorm_fusion:
            op = AllReduceFusionOp.RESIDUAL_RMS_NORM

        if op == AllReduceFusionOp.NONE:
            return [torch.empty_like(input)]
        if op == AllReduceFusionOp.RESIDUAL_RMS_NORM:
            return [torch.empty_like(input), torch.empty_like(residual)]
        if op == AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8:
            quant_out = torch.empty_like(input, dtype=torch.float8_e4m3fn)
            return [quant_out, torch.empty_like(residual)]
        if op == AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_FP8:
            norm_out = torch.empty_like(input)
            quant_out = torch.empty_like(input, dtype=torch.float8_e4m3fn)
            return [norm_out, quant_out, torch.empty_like(residual)]
        if op == AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_NVFP4:
            fp4_shape, scale_shape = fp4_utils.get_fp4_shape(input.shape, 16)
            quant_fp4 = input.new_empty(fp4_shape, dtype=torch.uint8)
            scale_fp4 = input.new_empty(scale_shape, dtype=torch.uint8)
            return [quant_fp4, scale_fp4, torch.empty_like(residual)]
        if op == AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_NVFP4:
            fp4_shape, scale_shape = fp4_utils.get_fp4_shape(input.shape, 16)
            norm_out = torch.empty_like(input)
            quant_fp4 = input.new_empty(fp4_shape, dtype=torch.uint8)
            scale_fp4 = input.new_empty(scale_shape, dtype=torch.uint8)
            return [norm_out, quant_fp4, scale_fp4, torch.empty_like(residual)]
        return [torch.empty_like(input)]

    @torch.library.register_fake("trtllm::moe_allreduce")
    def _(residual, norm_weight, device_num_experts, scale_input,
          active_experts_token_input, token_input, workspace, rank, nranks,
          eps):
        norm_out = torch.empty_like(token_input)
        residual_out = torch.empty_like(residual)
        return [norm_out, residual_out]

    @torch.library.register_fake("trtllm::minimax_allreduce_rms")
    def _(input, norm_weight, workspace, rank, nranks, eps,
          trigger_completion_at_end):
        return torch.empty_like(input)

    @torch.library.register_fake("trtllm::minimax_allreduce_rms_qk")
    def _(q, k, norm_weight_q, norm_weight_k, workspace, rank, nranks, eps,
          trigger_completion_at_end):
        return [torch.empty_like(q), torch.empty_like(k)]

    @torch.library.register_fake("trtllm::deepseek_v4_q_norm")
    def _(q: torch.Tensor, num_heads: int, head_dim: int, eps: float):
        return torch.empty_like(q)

    @torch.library.register_fake("trtllm::attn_res_fwd")
    def _(
        layer_residual: torch.Tensor, block_residual: torch.Tensor,
        res_weight: torch.Tensor, rms_weight: torch.Tensor, rms_eps: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # layer_residual: [T, B, H] bf16; block_residual: [N - 1, T, B, H].
        num_candidates = block_residual.shape[0] + 1
        seq_len, batch_size = layer_residual.shape[0], layer_residual.shape[1]
        output = torch.empty_like(layer_residual)
        rsigma = layer_residual.new_empty((num_candidates, seq_len, batch_size),
                                          dtype=torch.float32)
        probs = layer_residual.new_empty((num_candidates, seq_len, batch_size),
                                         dtype=torch.float32)
        logits = layer_residual.new_empty((num_candidates, seq_len, batch_size),
                                          dtype=torch.float32)
        return output, rsigma, probs, logits

    @torch.library.register_fake("trtllm::attn_res_rmsnorm_fwd")
    def _(layer_residual: torch.Tensor, block_residual: torch.Tensor,
          res_weight: torch.Tensor, rms_weight: torch.Tensor,
          output_rms_weight: torch.Tensor, rms_eps: float,
          output_rms_eps: float) -> torch.Tensor:
        # layer_residual: [T, B, H] bf16; the op returns the normalized output
        # with the same shape/dtype/device.
        return torch.empty_like(layer_residual)

    @torch.library.register_fake("trtllm::attn_res_add_rmsnorm_fwd")
    def _(layer_residual: torch.Tensor, layer_residual_add: torch.Tensor,
          block_residual: torch.Tensor, res_weight: torch.Tensor,
          rms_weight: torch.Tensor, output_rms_weight: torch.Tensor,
          rms_eps: float,
          output_rms_eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
        # Returns (updated_layer_residual, output), both [T, B, H] like the
        # layer residual.
        return torch.empty_like(layer_residual), torch.empty_like(
            layer_residual)

    @torch.library.register_fake("trtllm::attn_res_add_rmsnorm_persistent_fwd")
    def _(layer_residual: torch.Tensor,
          layer_residual_add: Optional[torch.Tensor],
          block_residual: torch.Tensor,
          res_weight: torch.Tensor,
          rms_weight: torch.Tensor,
          output_rms_weight: torch.Tensor,
          rms_eps: float,
          output_rms_eps: float,
          sm_reserve: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        # Returns (updated_layer_residual, output), both [T, B, H]. The eager
        # implementation returns layer_residual itself as the first result when
        # layer_residual_add is None; that conditional aliasing cannot be
        # expressed in the schema, so the fake reports a fresh tensor, which is
        # what the schema promises. Callers on that branch must discard the
        # first result (they already do).
        return torch.empty_like(layer_residual), torch.empty_like(
            layer_residual)

    @torch.library.register_fake("trtllm::fused_inv_rope_fp8_quant_vllm_port")
    def _(o: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor,
          n_groups: int, heads_per_group: int, nope_dim: int, rope_dim: int,
          quant_group_size: int,
          is_neox: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        num_tokens, _, head_dim = o.shape
        d = heads_per_group * head_dim
        num_scale_blocks = d // quant_group_size
        tma_aligned_tokens = (num_tokens + 3) // 4 * 4
        fp8_buf = o.new_empty((n_groups, num_tokens, d),
                              dtype=torch.float8_e4m3fn)
        scale_buf = o.new_empty(
            (n_groups, num_scale_blocks, tma_aligned_tokens),
            dtype=torch.float32)
        return fp8_buf, scale_buf

    @torch.library.register_fake("trtllm::allgather")
    def allgather(input, sizes, group):
        if sizes is None:
            output_shape = (len(group) * input.shape[0], *input.shape[1:])
        else:
            output_shape = (sum(sizes), *input.shape[1:])
        return input.new_empty(output_shape)

    @torch.library.register_fake("trtllm::allgather_pg")
    @torch.library.register_fake("trtllm::allgather_pg_by_name")
    def _(input, sizes, group, process_group):
        return allgather(input, sizes, group)

    @torch.library.register_fake("trtllm::cublas_scaled_mm")
    def _(
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias,
        out_dtype,
        output_buffer_kind: int = 0,
        group: Optional[List[int]] = None,
        epilogue: int = 0,
        d_scale: Optional[torch.Tensor] = None,
    ):
        shape = [i for i in mat_a.shape]
        shape[-1] = mat_b.shape[-1]
        ret = mat_a.new_empty(shape, dtype=out_dtype)
        return ret

    @torch.library.register_fake("trtllm::cuda_scaled_mm")
    def _(
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        output_buffer_kind: int = 0,
        group: Optional[List[int]] = None,
    ):
        shape = [i for i in mat_a.shape]
        shape[-1] = mat_b.shape[-1]
        ret = mat_a.new_empty(shape, dtype=out_dtype)
        return ret

    @torch.library.register_fake("trtllm::cublas_mm")
    def _(mat_a,
          mat_b,
          bias,
          out_dtype,
          output_buffer_kind: int = 0,
          group: Optional[List[int]] = None):
        shape = list(mat_a.shape)
        shape[-1] = mat_b.shape[-1]
        ret = mat_a.new_empty(
            shape, dtype=out_dtype if out_dtype is not None else mat_a.dtype)
        return ret

    @torch.library.register_fake("trtllm::low_m_router_sm103")
    def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)

    if hasattr(torch.ops.trtllm, "sm103_fast_shared_fc2_ab"):

        @torch.library.register_fake("trtllm::sm103_fast_shared_fc2_ab")
        def _(hidden: torch.Tensor,
              w2: torch.Tensor,
              s2: torch.Tensor,
              ctas: int,
              enable_pdl: bool = True) -> torch.Tensor:
            return hidden.new_empty((hidden.shape[0], w2.shape[0]))

    @torch.library.register_fake("trtllm::dsv3_router_gemm_op")
    def _(mat_a, mat_b, bias, out_dtype):
        shape = list(mat_a.shape)
        shape[-1] = mat_b.shape[-1]
        ret = mat_a.new_empty(
            shape, dtype=out_dtype if out_dtype is not None else mat_a.dtype)
        return ret

    @torch.library.register_fake("trtllm::dsv3_router_latent_gemm_op")
    def _(input: torch.Tensor, gate_weight: torch.Tensor,
          down_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for tensor in (input, gate_weight, down_weight):
            torch._check(tensor.is_cuda and tensor.device == input.device)
            torch._check(tensor.dim() == 2 and tensor.dtype == torch.bfloat16)
            torch._check(tensor.is_contiguous())
            torch._check(tensor.stride(0) == 7168)
            torch._check(tensor.stride(1) == 1)
            torch._check(tensor.storage_offset() % 8 == 0)
        torch._check(input.shape[0] >= 1)
        torch._check(input.shape[0] <= 16)
        torch._check(input.shape[1] == 7168)
        torch._check(gate_weight.shape[0] == 896)
        torch._check(gate_weight.shape[1] == 7168)
        torch._check(down_weight.shape[0] == 3584)
        torch._check(down_weight.shape[1] == 7168)
        return (input.new_empty((input.shape[0], 896), dtype=torch.float32),
                input.new_empty((input.shape[0], 3584), dtype=torch.bfloat16))

    @torch.library.register_fake("trtllm::dsv3_fused_a_gemm_op")
    def _(mat_a, mat_b, bias, out_dtype):
        shape = list(mat_a.shape)
        shape[-1] = mat_b.shape[-1]
        ret = mat_a.new_empty(
            shape, dtype=out_dtype if out_dtype is not None else mat_a.dtype)
        return ret

    @torch.library.register_fake("trtllm::fp4_gemm")
    def _(
        mat1: torch.Tensor,
        mat2: torch.Tensor,
        mat1_scale: torch.Tensor,
        mat2_scale: torch.Tensor,
        global_scale: torch.Tensor,
        sf_use_ue8m0: bool,
        out_dtype=None,
    ):
        shape = list(mat1.shape)
        shape[-1] = mat2.shape[0]
        ret = mat1.new_empty(shape, dtype=out_dtype)
        return ret

    @torch.library.register_fake("trtllm::noaux_tc_op")
    def _(scores, scores_with_bias, n_group, topk_group, topk,
          routed_scaling_factor):
        shape = list(scores.shape)
        shape[-1] = topk
        return scores.new_empty(shape,
                                dtype=scores_with_bias.dtype), scores.new_empty(
                                    shape, dtype=torch.int32)

    @torch.library.register_fake("trtllm::kimi_k3_noaux_tc_mxfp8_quant")
    def _(scores, bias, hidden_states, routed_scaling_factor):
        num_tokens = scores.shape[0]
        return (
            scores.new_empty((num_tokens, 16), dtype=torch.int32),
            scores.new_empty((num_tokens, 16), dtype=torch.bfloat16),
            hidden_states.new_empty((num_tokens, 3584),
                                    dtype=torch.float8_e4m3fn),
            hidden_states.new_empty((num_tokens, 112), dtype=torch.uint8),
        )

    @torch.library.register_fake("trtllm::inplace_slice_copy")
    def _(dest, src, dim1_start, dim1_end):
        pass

    @torch.library.register_fake("trtllm::dwdp_fabric_gather")
    def _(dst_ptrs,
          src_ptrs,
          lines,
          row_starts,
          blocks_per_row,
          threads,
          use_tma=False):
        # Copies through raw device pointers; no return value.
        pass

    @torch.library.register_fake("trtllm::indexer_topk_prefill")
    def _(logits, row_starts, row_ends, indices, index_topk):
        # In-place operation, no return value (void function)
        pass

    @torch.library.register_fake("trtllm::indexer_topk_decode")
    def _(logits,
          seq_lens,
          indices,
          next_n,
          index_topk,
          compress_ratio=1,
          radix_aux_indices=None,
          radix_aux_logits=None,
          row_kv_lens=None):
        # In-place operation, no return value (void function)
        pass

    @torch.library.register_fake("trtllm::minimax_m3_select_blocks")
    def _(
        scores,
        n_valid_blocks,
        topk,
        init_blocks,
        local_blocks,
        head_major_output=False,
    ):
        del n_valid_blocks, init_blocks, local_blocks
        if head_major_output:
            return scores.new_empty((scores.shape[0], scores.shape[2], topk),
                                    dtype=torch.int32).permute(1, 0, 2)
        return scores.new_empty((scores.shape[2], scores.shape[0], topk),
                                dtype=torch.int32)

    @torch.library.register_fake("trtllm::kda_decode")
    def _(x_q: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor,
          w_q_t: torch.Tensor, w_k_t: torch.Tensor, w_v_t: torch.Tensor,
          bias_q: torch.Tensor, bias_k: torch.Tensor, bias_v: torch.Tensor,
          conv_state_q: torch.Tensor, conv_state_k: torch.Tensor,
          conv_state_v: torch.Tensor, a_log: torch.Tensor, g: torch.Tensor,
          dt_bias: torch.Tensor, beta: torch.Tensor, onorm_g: torch.Tensor,
          onorm_weight: torch.Tensor, ssm_state_indices: Optional[torch.Tensor],
          state: torch.Tensor, apply_onorm: bool, update_conv_cache: bool,
          use_lower_bound: bool, apply_beta_sigmoid: bool, lower_bound: float,
          scale: float, onorm_eps: float, output: torch.Tensor) -> None:
        # Inplace-only: the kernel writes into ``output``, so there is nothing
        # to allocate and nothing to return.
        return None

    @torch.library.register_fake("trtllm::csa2_sparse_context")
    def _(bank: torch.Tensor,
          q: torch.Tensor,
          q_scale: Optional[torch.Tensor],
          indices: torch.Tensor,
          lens: torch.Tensor,
          bmm1_scale: torch.Tensor,
          bmm2_scale: torch.Tensor,
          attn_sinks: Optional[torch.Tensor],
          output: torch.Tensor,
          output_scale: Optional[torch.Tensor] = None,
          positions: Optional[torch.Tensor] = None,
          rope_cos_sin: Optional[torch.Tensor] = None,
          full_swa_window: bool = False) -> None:
        # Writes ``output`` (and ``output_scale``) in place.
        return None

    @torch.library.register_fake("trtllm::csa2_sparse_decode")
    def _(q: torch.Tensor,
          swa_pool: torch.Tensor,
          swa_indices: torch.Tensor,
          main_pool: Optional[torch.Tensor],
          main_indices: Optional[torch.Tensor],
          main_page_table: Optional[torch.Tensor],
          token_requests: Optional[torch.Tensor],
          token_visible: Optional[torch.Tensor],
          main_page_size: int,
          main_max_positions: int,
          attn_sinks: torch.Tensor,
          softmax_scale: float,
          output: torch.Tensor,
          workspace: torch.Tensor,
          output_scale: Optional[torch.Tensor] = None,
          positions: Optional[torch.Tensor] = None,
          rope_cos_sin: Optional[torch.Tensor] = None) -> None:
        # Writes ``output`` (and ``output_scale``) in place and uses ``workspace`` as scratch.
        return None

    @torch.library.register_fake(
        "trtllm::csa2_fp4_paged_sparse_mqa_logits_sm103")
    def _(q: torch.Tensor, scales: torch.Tensor, pages: torch.Tensor,
          weights: torch.Tensor, schedule: torch.Tensor, blocks: int,
          num_sms: int, enable_pdl: bool) -> torch.Tensor:
        width = blocks * 8
        stride = ((width + 511) // 512) * 512
        return q.new_empty((q.shape[0], stride),
                           dtype=torch.bfloat16)[:, :width]

    @torch.library.register_fake("trtllm::csa2_gather_rmsnorm_bf16_d512_sm103")
    def _(src: torch.Tensor, indices: torch.Tensor, weight: torch.Tensor,
          eps: float) -> torch.Tensor:
        del weight, eps
        return src.new_empty((indices.numel(), 512))

    @torch.library.register_fake("trtllm::engram_adp_hash_exchange")
    def _(h0: torch.Tensor,
          h1: torch.Tensor,
          stride0: int,
          stride1: int,
          counts: torch.Tensor,
          state: torch.Tensor,
          ticket: torch.Tensor,
          peers: torch.Tensor,
          flags_byte_base: int,
          count: int,
          rank: int,
          grid: int,
          nranks: int,
          num_layers: int,
          capacity: int,
          heads: int,
          sleep_ns: int = 128,
          gathered: Optional[torch.Tensor] = None,
          max_count: int = 0,
          cuda_rlx: bool = False) -> None:
        return None

    @torch.library.register_fake("trtllm::engram_adp_owner_push")
    def _(weight: torch.Tensor,
          scale: torch.Tensor,
          offsets: torch.Tensor,
          counts: torch.Tensor,
          state: torch.Tensor,
          ticket: torch.Tensor,
          peers: torch.Tensor,
          rows_byte_base: int,
          flags_byte_base: int,
          max_count: int,
          num_rows: int,
          grid: int,
          rank: int,
          nranks: int,
          layer: int,
          num_layers: int,
          capacity: int,
          heads: int,
          local_heads: int,
          head_start: int,
          dim: int,
          rpt: int,
          mxfp4: bool,
          cuda_rlx: bool = False) -> None:
        return None

    @torch.library.register_fake("trtllm::engram_adp_receive_wait")
    def _(state: torch.Tensor,
          peers: torch.Tensor,
          local_rows_ptr: int,
          flags_byte_base: int,
          local_count: int,
          cols: int,
          rank: int,
          nranks: int,
          sleep_ns: int = 64,
          cuda_rlx: bool = False) -> torch.Tensor:
        return state.new_empty((local_count, cols), dtype=torch.bfloat16)

    @torch.library.register_fake("trtllm::engram_fused_gate_collapse_norm")
    def _(x_prev: Optional[torch.Tensor],
          hidden_in: torch.Tensor,
          post_mix: Optional[torch.Tensor],
          comb_mix: Optional[torch.Tensor],
          kv: Optional[torch.Tensor],
          gate_norm_prod: torch.Tensor,
          pre_mix: torch.Tensor,
          norm_weight: torch.Tensor,
          residual_out: torch.Tensor,
          y_bf16: Optional[torch.Tensor] = None,
          y_fp8: Optional[torch.Tensor] = None,
          y_sf: Optional[torch.Tensor] = None,
          token_mask: Optional[torch.Tensor] = None,
          engram_eps: float = 1e-5,
          norm_eps: float = 1e-6,
          valid_rows: int = -1,
          packed: Optional[torch.Tensor] = None,
          scales: Optional[torch.Tensor] = None,
          experts: Optional[torch.Tensor] = None,
          num_experts: int = 0) -> None:
        return None

    @torch.library.register_fake("trtllm::engram_gate_sm103")
    def _(hidden: torch.Tensor,
          kv: torch.Tensor,
          weight_prod: torch.Tensor,
          output: torch.Tensor,
          eps: float,
          add_residual: bool = True,
          use_pdl: bool = False) -> None:
        return None

    @torch.library.register_fake("trtllm::ep2_engram_lookup_direct_p2p")
    def _(weight: torch.Tensor,
          scale: torch.Tensor,
          ids: torch.Tensor,
          offsets: torch.Tensor,
          local_base_ptr: int,
          peer_base_ptr: int,
          slot_bytes: int,
          state: torch.Tensor,
          total_tokens: int,
          r0_tokens: int,
          my_rank: int,
          num_heads: int,
          head_start: int,
          local_heads: int,
          packed_row_bytes: int,
          max_ctas: int = 48,
          spin_ns: int = 16,
          mxfp4: bool = True) -> None:
        return None

    @torch.library.register_fake("trtllm::ep2_p2p_exchange_v256")
    def _(remote_src_ptr: int,
          remote_bytes: int,
          local_src_ptr: int,
          local_dst_ptr: int,
          local_bytes: int,
          recv_dst_ptr: int,
          recv_bytes: int,
          local_base_ptr: int,
          peer_base_ptr: int,
          slot_bytes: int,
          state: torch.Tensor,
          push_ctas: int = 128,
          spin_ns: int = 16,
          use_pdl: bool = True,
          timeout_ns: int = 0) -> None:
        torch._check(timeout_ns >= 0)
        return None

    @torch.library.register_fake("trtllm::ep2_p2p_wait")
    def _(local_base_ptr: int,
          peer_base_ptr: int,
          slot_bytes: int,
          spin_ns: int = 16,
          auto_ack: bool = False,
          device_idx: int = 0,
          expected_epoch: int = -1) -> None:
        return None

    @torch.library.register_fake("trtllm::ep2_p2p_release")
    def _(local_base_ptr: int,
          peer_base_ptr: int,
          slot_bytes: int,
          device_idx: int = 0,
          expected_epoch: int = -1) -> None:
        return None

    for op_name in (
            "ep2_p2p_wait",
            "ep2_p2p_release",
    ):
        op_overload = getattr(getattr(torch.ops.trtllm, op_name, None),
                              "default", None)
        if op_overload is not None:
            _ENGRAM_EFFECT_HANDLES.append(
                _register_effectful_op(op_overload, _EffectType.ORDERED))

    @torch.library.register_fake("trtllm::minimax_m3_fp8_indexer_qk_norm_rope")
    def minimax_m3_fp8_indexer_qk_norm_rope_fake(
        qk: torch.Tensor,
        index_k_cache: torch.Tensor,
        out_cache_loc: torch.Tensor,
        num_heads_q: int,
        head_dim: int,
        rotary_dim: int,
        eps: float,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        base: float,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Infer the specialized index-Q result without executing CUDA."""
        del index_k_cache, out_cache_loc, rotary_dim, eps, q_weight, k_weight
        del base, position_ids
        return qk.new_empty((qk.shape[0], num_heads_q, head_dim),
                            dtype=torch.float8_e4m3fn)

    @torch.library.register_fake("trtllm::fused_qk_norm_rope_to_fp8")
    def _(qkv: torch.Tensor, num_heads_q: int, num_heads_k: int,
          num_heads_v: int, head_dim: int, rotary_dim: int, eps: float,
          q_weight: torch.Tensor, k_weight: torch.Tensor, base: float,
          is_neox: bool, position_ids: torch.Tensor, factor: float, low: float,
          high: float, attention_factor: float, is_qk_norm: bool,
          use_gemma: bool, use_mrope: bool, mrope_section1: int,
          mrope_section2: int) -> torch.Tensor:
        """Infer FP8 QKV output geometry while preserving symbolic token counts."""
        del rotary_dim, eps, q_weight, k_weight, base, is_neox, position_ids
        del factor, low, high, attention_factor, is_qk_norm, use_gemma
        del use_mrope, mrope_section1, mrope_section2
        total_heads = num_heads_q + num_heads_k + num_heads_v
        return qkv.new_empty((qkv.shape[0], total_heads * head_dim),
                             dtype=torch.float8_e4m3fn)

    @torch.library.register_fake(
        "trtllm::minimax_m3_fp8_qk_norm_rope_kv_insert")
    def _(qkv: torch.Tensor, kv_cache: torch.Tensor,
          out_cache_loc: torch.Tensor, num_heads_q: int, num_heads_k: int,
          num_heads_v: int, head_dim: int, rotary_dim: int, eps: float,
          q_weight: torch.Tensor, k_weight: torch.Tensor, base: float,
          is_neox: bool, position_ids: torch.Tensor) -> torch.Tensor:
        """Infer FP8 query geometry without performing the KV-cache write."""
        del kv_cache, out_cache_loc, num_heads_k, num_heads_v, rotary_dim, eps
        del q_weight, k_weight, base, is_neox, position_ids
        return qkv.new_empty((qkv.shape[0], num_heads_q, head_dim),
                             dtype=torch.float8_e4m3fn)

    @torch.library.register_fake(
        "trtllm::minimax_m3_fp8_qkv_indexer_norm_rope_kv_insert")
    def _(
        packed: torch.Tensor,
        kv_cache: torch.Tensor,
        index_k_cache: torch.Tensor,
        out_cache_loc: torch.Tensor,
        num_heads_q: int,
        num_heads_kv: int,
        num_heads_index: int,
        head_dim: int,
        rotary_dim: int,
        eps: float,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        index_q_weight: torch.Tensor,
        index_k_weight: torch.Tensor,
        rotary_cos_sin: torch.Tensor,
        position_ids: torch.Tensor,
        index_out_cache_loc: Optional[torch.Tensor] = None,
        kv_cache_is_arena: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Infer main and index query shapes without mutating either cache."""
        del kv_cache, index_k_cache, out_cache_loc, num_heads_kv, rotary_dim
        del eps, q_weight, k_weight, index_q_weight, index_k_weight
        del rotary_cos_sin, position_ids, index_out_cache_loc, kv_cache_is_arena
        num_tokens = packed.shape[0]
        return (packed.new_empty((num_tokens, num_heads_q, head_dim),
                                 dtype=torch.float8_e4m3fn),
                packed.new_empty((num_tokens, num_heads_index, head_dim),
                                 dtype=torch.float8_e4m3fn))

    @torch.library.register_fake(
        "trtllm::minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert")
    def _(packed,
          kv_data_cache,
          kv_scale_cache,
          index_k_cache,
          out_cache_loc,
          kv_quant_scale,
          num_heads_q,
          num_heads_kv,
          num_heads_index,
          head_dim,
          rotary_dim,
          eps,
          q_weight,
          k_weight,
          index_q_weight,
          index_k_weight,
          rotary_cos_sin,
          position_ids,
          index_out_cache_loc=None,
          kv_cache_is_arena=False):
        del kv_data_cache, kv_scale_cache, index_k_cache, out_cache_loc
        del kv_quant_scale, num_heads_kv, rotary_dim, eps, q_weight, k_weight
        del index_q_weight, index_k_weight, rotary_cos_sin, position_ids
        del index_out_cache_loc, kv_cache_is_arena
        num_tokens = packed.shape[0]
        return (packed.new_empty((num_tokens, num_heads_q, head_dim),
                                 dtype=torch.float8_e4m3fn),
                packed.new_empty((num_tokens, num_heads_index, head_dim),
                                 dtype=torch.float8_e4m3fn))

    @torch.library.register_fake("trtllm::userbuffers_allreduce_finalize")
    def _(input, force_applying_finalize):
        return torch.empty_like(input)

    @torch.library.register_fake("trtllm::fp8_block_scaling_gemm_impl")
    def _(a, b, a_scale, b_scale):
        m = a.shape[0]
        n = b.shape[0]
        return a.new_empty((m, n), dtype=torch.bfloat16)

    @torch.library.register_fake("trtllm::gate_forward")
    def _(
        scores_in: torch.Tensor,
        bias: torch.Tensor,
        input_ids: torch.Tensor,
        tid2eid: torch.Tensor,
        out_weights: torch.Tensor,
        out_indices: torch.Tensor,
        topk: int,
        route_scale: float,
        is_hash: bool,
        image_mask: Optional[torch.Tensor] = None,
        vision_bias: Optional[torch.Tensor] = None,
    ) -> None:
        # In-place operation, no return value.
        pass

    @torch.library.register_fake("tensorrt_llm::quantize_e4m3_per_tensor")
    def _(input: torch.Tensor):
        scale_shape = [1] * input.dim()
        return (input.new_empty(input.shape, dtype=torch.float8_e4m3fn),
                input.new_empty(scale_shape, dtype=input.dtype))

    @torch.library.register_fake(
        "tensorrt_llm::static_quantize_e4m3_per_tensor")
    def _(input: torch.Tensor, scale: torch.Tensor):
        return torch.empty_like(input, dtype=torch.float8_e4m3fn), scale.clone()

    @torch.library.register_fake("tensorrt_llm::quantize_e4m3_activation")
    def _(activation: torch.Tensor):
        scale_shape = list(activation.shape[:-1]) + [1]
        return (activation.new_empty(activation.shape,
                                     dtype=torch.float8_e4m3fn),
                activation.new_empty(scale_shape, dtype=activation.dtype))

    @torch.library.register_fake("trtllm::fp4_quantize")
    def _fp4_quantize_fake(
        input: torch.Tensor,
        global_scale: torch.Tensor,
        sf_vec_size: int,
        sf_use_ue8m0=False,
        swizzled_layout=True,
    ):
        output_shape, scale_shape = fp4_utils.get_fp4_shape(
            input.shape, sf_vec_size, swizzled_layout)

        return (input.new_empty(output_shape, dtype=torch.uint8),
                global_scale.new_empty(scale_shape, dtype=torch.uint8))

    if hasattr(torch.ops.trtllm.fp4_quantize, "sm_budget"):

        @torch.library.register_fake("trtllm::fp4_quantize.sm_budget")
        def _(input: torch.Tensor,
              global_scale: torch.Tensor,
              sf_vec_size: int,
              sf_use_ue8m0: bool = False,
              swizzled_layout: bool = True,
              reserved_sms: int = 0):
            return _fp4_quantize_fake(input, global_scale, sf_vec_size,
                                      sf_use_ue8m0, swizzled_layout)

    if hasattr(torch.ops.trtllm.fp4_quantize, "into"):

        @torch.library.register_fake("trtllm::fp4_quantize.into")
        def _(input: torch.Tensor,
              globalScale: Optional[torch.Tensor],
              out: torch.Tensor,
              out_sf: torch.Tensor,
              isSfSwizzledLayout: bool = True,
              reserved_sms: int = 0) -> None:
            return None

    @torch.library.register_fake("trtllm::megamoe_stage_routes")
    def _(ids: torch.Tensor,
          weights: torch.Tensor,
          ids_out: torch.Tensor,
          weights_out: torch.Tensor,
          live_row_word: Optional[torch.Tensor] = None,
          live_ids: bool = True,
          rest: bool = True) -> None:
        return None

    @torch.library.register_fake("trtllm::megamoe_stage_inputs")
    def _(x: torch.Tensor,
          global_scale: torch.Tensor,
          x_fp4: torch.Tensor,
          x_sf: torch.Tensor,
          ids: torch.Tensor,
          weights: torch.Tensor,
          ids_out: torch.Tensor,
          weights_out: torch.Tensor,
          live_row_word: Optional[torch.Tensor] = None) -> None:
        return None

    @torch.library.register_fake("trtllm::fp4_quantize_with_reorder_residual")
    def _(
        X: torch.Tensor,
        input_scale: torch.Tensor,
        reorder_index: torch.Tensor,
        KE: int,
        is_act: bool,
    ):
        M = X.size(0)
        KQ = X.size(1)
        K = KQ + KE

        # QX shape: [M, K/2]
        QX = X.new_empty((M, K // 2), dtype=torch.uint8)

        # SFX shape: swizzled layout size for scale factors
        # isSfSwizzledLayout = True, sf_vec_size = 16
        SFSize = fp4_utils.pad_up(M, 128) * fp4_utils.pad_up(K // 16, 4)
        SFX = X.new_empty((SFSize, ), dtype=torch.uint8)

        return QX, SFX

    @torch.library.register_fake("trtllm::fp4_quantize_with_residual")
    def _(
        X: torch.Tensor,
        input_scale: torch.Tensor,
        KE: int,
        is_act: bool,
    ):
        M = X.size(0)
        KQ = X.size(1)
        K = KQ + KE

        # QX shape: [M, K/2]
        QX = X.new_empty((M, K // 2), dtype=torch.uint8)

        # SFX shape: swizzled layout size for scale factors
        # isSfSwizzledLayout = True, sf_vec_size = 16
        SFSize = fp4_utils.pad_up(M, 128) * fp4_utils.pad_up(K // 16, 4)
        SFX = X.new_empty((SFSize, ), dtype=torch.uint8)

        return QX, SFX

    @torch.library.register_fake("trtllm::mxfp8_quantize")
    def _(
        input: torch.Tensor,
        swizzled_layout: bool = True,
        alignment: int = 32,
    ):
        SF_VEC_SIZE = 32

        def pad_up(x, m: int):
            return (x + m - 1) // m * m

        m_val = 1
        for d in input.shape[:-1]:
            m_val = m_val * d

        k = input.shape[-1]
        padded_k = pad_up(k, alignment)

        out_shape = list(input.shape)
        out_shape[-1] = padded_k

        # Output tensor: float8_e4m3fn, last dim padded to alignment
        val_mxfp8 = input.new_empty(out_shape, dtype=torch.float8_e4m3fn)

        # Scale tensor: 1D uint8, size depends on swizzled vs linear layout
        cols = padded_k // SF_VEC_SIZE
        if swizzled_layout:
            sf_size = pad_up(m_val, 128) * pad_up(cols, 4)
        else:
            sf_size = m_val * cols

        scale_fp8_sf = input.new_empty((sf_size, ), dtype=torch.uint8)
        return val_mxfp8, scale_fp8_sf

    @torch.library.register_fake("trtllm::mxfp8_mxfp8_gemm")
    def _(
        act: torch.Tensor,
        actScale: torch.Tensor,
        weight: torch.Tensor,
        weightScale: torch.Tensor,
        globalScale: torch.Tensor,
        out_dtype: Optional[torch.dtype] = None,
    ):
        m = act.shape[0]
        n = weight.shape[0]
        dtype = out_dtype if out_dtype is not None else torch.bfloat16
        return act.new_empty((m, n), dtype=dtype)

    @torch.library.register_fake("trtllm::mxe4m3_mxe2m1_block_scale_moe_runner")
    def _(
        routing_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_bias: Optional[torch.Tensor],
        gemm1_alpha: Optional[torch.Tensor],
        gemm1_beta: Optional[torch.Tensor],
        gemm1_clamp_limit: Optional[torch.Tensor],
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        gemm2_bias: Optional[torch.Tensor],
        num_experts: int,
        top_k: int,
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        valid_hidden_size: Optional[int],
        valid_intermediate_size: Optional[int],
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        act_type: int,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        hidden_size = hidden_states.shape[1]
        out_hidden_size = valid_hidden_size if valid_hidden_size is not None else hidden_size

        if output is not None:
            return hidden_states.new_empty(0, dtype=output.dtype)

        return hidden_states.new_empty((num_tokens, out_hidden_size),
                                       dtype=torch.bfloat16)

    @torch.library.register_fake("trtllm::calculate_nvfp4_global_scale")
    def _(input: torch.Tensor, tokens_per_batch: Optional[torch.Tensor]):
        return input.new_empty((input.shape[:-1], 1), dtype=torch.float32)

    @torch.library.register_fake("trtllm::moe_comm")
    def _(
        inputs: List[torch.Tensor],
        send_rank_cum_sum: torch.Tensor,
        send_indices: torch.Tensor,
        recv_rank_cum_sum: torch.Tensor,
        recv_indices: torch.Tensor,
        all_workspaces: torch.Tensor,
        output_allocation_count: int,
        ep_rank: int,
        ep_size: int,
        need_zero_output: Optional[List[bool]],
    ):
        outputs = []
        for input_tensor in inputs:
            output_tensor = torch.empty(
                (output_allocation_count, input_tensor.shape[1]),
                dtype=input_tensor.dtype,
                device=input_tensor.device)
            outputs.append(output_tensor)
        return outputs

    @torch.library.register_fake("trtllm::moe_a2a_dispatch")
    def _(
        token_selected_experts: torch.Tensor,
        input_payloads: List[torch.Tensor],
        workspace: torch.Tensor,
        metainfo: torch.Tensor,
        runtime_max_tokens_per_rank: int,
        ep_rank: int,
        ep_size: int,
        top_k: int,
        num_experts: int,
        eplb_local_stats: Optional[torch.Tensor] = None,
        expert_id_payload_index: Optional[int] = None,
        invalid_token_expert_id: Optional[int] = None,
        enable_rank_mask: bool = False,
        active_rank_mask: Optional[torch.Tensor] = None,
        use_sentinel: bool = False,
    ) -> Tuple[List[torch.Tensor], int, torch.Tensor]:
        recv_tensors: List[torch.Tensor] = []
        for payload in input_payloads:
            elements_per_token = payload.shape[1]
            recv_tensors.append(
                payload.new_empty(
                    (ep_size, runtime_max_tokens_per_rank, elements_per_token)))

        if eplb_local_stats is None:
            eplb_gathered_stats = workspace.new_empty((0, ), dtype=torch.int32)
        else:
            eplb_gathered_stats = workspace.new_empty(
                (ep_size, eplb_local_stats.shape[0]), dtype=torch.int32)

        combine_payload_offset = 0
        return recv_tensors, combine_payload_offset, eplb_gathered_stats

    @torch.library.register_fake("trtllm::moe_a2a_combine")
    def _(
        payload: torch.Tensor,
        local_num_tokens: int,
        workspace: torch.Tensor,
        metainfo: torch.Tensor,
        runtime_max_tokens_per_rank: int,
        ep_rank: int,
        ep_size: int,
        top_k: int,
        combine_payload_offset: int,
        payload_in_workspace: bool,
        use_low_precision: bool = False,
        enable_rank_mask: bool = False,
        active_rank_mask: Optional[torch.Tensor] = None,
        use_sentinel: bool = False,
    ) -> torch.Tensor:
        return payload.new_empty((local_num_tokens, payload.shape[2]))

    @torch.library.register_fake("trtllm::moe_a2a_initialize")
    def _(
        workspace: torch.Tensor,
        metainfo: torch.Tensor,
        ep_rank: int,
        ep_size: int,
    ) -> None:
        return None

    @torch.library.register_fake("trtllm::moe_a2a_sanitize_expert_ids")
    def _(
        expert_ids: torch.Tensor,
        workspace: torch.Tensor,
        metainfo: torch.Tensor,
        ep_rank: int,
        invalid_expert_id: int,
    ) -> None:
        return None

    @torch.library.register_fake("trtllm::adaptive_eplb_route_into")
    def _(
        ids: torch.Tensor,
        counts: torch.Tensor,
        starts: torch.Tensor,
        slots: torch.Tensor,
        cumulative_shares: torch.Tensor,
        ep_rank: int,
        out: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        weights_out: Optional[torch.Tensor] = None,
        rows: Optional[torch.Tensor] = None,
        forwards: Optional[torch.Tensor] = None,
        enabled: Optional[torch.Tensor] = None,
        first: bool = True,
        live_row_word: Optional[torch.Tensor] = None,
        x: Optional[torch.Tensor] = None,
        x_global_scale: Optional[torch.Tensor] = None,
        x_fp4: Optional[torch.Tensor] = None,
        x_sf: Optional[torch.Tensor] = None,
    ) -> None:
        return None

    @torch.library.register_fake("trtllm::adaptive_eplb_record")
    def _(
        ids: torch.Tensor,
        rows: torch.Tensor,
        forwards: torch.Tensor,
        enabled: torch.Tensor,
        first: bool = True,
        live_row_word: Optional[torch.Tensor] = None,
    ) -> None:
        return None

    @torch.library.register_fake("trtllm::adaptive_eplb_solve_shares")
    def _(
        load_rows: torch.Tensor,
        layout: torch.Tensor,
        ep_size: int,
        costs: Optional[List[float]] = None,
    ) -> torch.Tensor:
        return layout.new_empty(layout.shape, dtype=torch.float64)

    @torch.library.register_fake("trtllm::moe_a2a_get_combine_payload_tensor")
    def _(
        workspace: torch.Tensor,
        metainfo: torch.Tensor,
        ep_rank: int,
        ep_size: int,
        runtime_max_tokens_per_rank: int,
        out_dtype: torch.dtype,
        hidden_size: int,
    ) -> torch.Tensor:
        return workspace.new_empty(
            (ep_size * runtime_max_tokens_per_rank, hidden_size),
            dtype=out_dtype)

    @torch.library.register_fake("trtllm::get_moe_commworkspace_size_per_rank")
    def _(ep_size: int):
        return 0

    @torch.library.register_fake("trtllm::set_moe_max_usable_sm_count")
    def _(max_sm_count: int):
        pass

    @torch.library.register_fake("trtllm::moe_load_balance_wait_gpu_stage")
    def _(single_layer_load_balancer_ptr: int):
        return torch.empty((1, ),
                           dtype=torch.int32,
                           device=torch.device("cuda"))

    @torch.library.register_fake("trtllm::moe_load_balance_set_cpu_stage")
    def _(single_layer_load_balancer_ptr: int):
        pass

    @torch.library.register_fake("trtllm::moe_load_balance_statistic")
    def _(gathered_raw_expert_ids: torch.Tensor, enabled: torch.Tensor,
          single_layer_load_balancer_ptr: int, is_first_stage: bool,
          is_last_stage: bool):
        pass

    @torch.library.register_fake(
        "trtllm::moe_hierarchical_statistic_local_device")
    def _(local_raw_expert_ids: torch.Tensor,
          local_expert_token_count: torch.Tensor, enabled: torch.Tensor,
          single_layer_load_balancer_ptr: int, is_first_stage: bool,
          is_last_stage: bool):
        pass

    @torch.library.register_fake("trtllm::moe_hierarchical_statistic_update")
    def _(global_expert_token_count: torch.Tensor, enabled: torch.Tensor,
          single_layer_load_balancer_ptr: int):
        pass

    @torch.library.register_fake("trtllm::moe_load_balance_routing")
    def _(single_layer_load_balancer_ptr: int,
          token_selected_experts: torch.Tensor, offset_by_ep_rank: bool):
        return torch.empty_like(token_selected_experts)

    @torch.library.register_fake("trtllm::memset_expert_ids")
    def _(experts_ids: torch.Tensor, recv_rank_count_cumsum: torch.Tensor,
          max_token_count_per_rank: int, top_k: int, invalid_expert_id: int,
          ep_size: int):
        pass

    @torch.library.custom_op("trtllm::group_rms_norm_base",
                             mutates_args=("outputs", ))
    def group_rms_norm_base(
        inputs: List[torch.Tensor],
        outputs: List[torch.Tensor],
        weights: List[torch.Tensor],
        eps: float,
        weight_bias: float,
    ) -> None:
        pass

    @group_rms_norm_base.register_fake
    def _(
        inputs: List[torch.Tensor],
        outputs: List[torch.Tensor],
        weights: List[torch.Tensor],
        eps: float,
        weight_bias: float,
    ) -> List[torch.Tensor]:
        return outputs

    @torch.library.custom_op("trtllm::group_rms_norm_large_batch",
                             mutates_args=("outputs", ))
    def group_rms_norm_large_batch(
        inputs: List[torch.Tensor],
        outputs: List[torch.Tensor],
        weights: List[torch.Tensor],
        eps: float,
        weight_bias: float,
    ) -> None:
        pass

    @group_rms_norm_large_batch.register_fake
    def _(
        inputs: List[torch.Tensor],
        outputs: List[torch.Tensor],
        weights: List[torch.Tensor],
        eps: float,
        weight_bias: float,
    ) -> List[torch.Tensor]:
        return outputs

    # Use groupRMSNormHeuristic which automatically selects between regular and large batch kernels
    @torch.library.custom_op("trtllm::group_rms_norm_heuristic",
                             mutates_args=("outputs", ))
    def group_rms_norm_heuristic(
        inputs: List[torch.Tensor],
        outputs: List[torch.Tensor],
        weights: List[torch.Tensor],
        eps: float,
        weight_bias: float,
    ) -> None:
        pass

    @group_rms_norm_heuristic.register_fake
    def _(
        inputs: List[torch.Tensor],
        outputs: List[torch.Tensor],
        weights: List[torch.Tensor],
        eps: float,
        weight_bias: float,
    ) -> List[torch.Tensor]:
        return outputs

    @torch.library.register_fake("trtllm::fused_sample_from_logits")
    def _(
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        seed: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
        greedy_threshold: float = 0.0,
    ) -> torch.Tensor:
        return logits.new_empty((logits.shape[0], ), dtype=torch.int32)

    @torch.library.register_fake("trtllm::fused_sample_from_logits_with_probs")
    def _(
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        seed: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
        greedy_threshold: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            logits.new_empty((logits.shape[0], ), dtype=torch.int32),
            logits.new_empty(logits.shape, dtype=torch.float32),
        )

    @torch.library.register_fake("trtllm::fused_sample_from_logits_into_slots")
    def _(
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        seed: Optional[torch.Tensor],
        offset: Optional[torch.Tensor],
        greedy_threshold: float,
        slot_probs: torch.Tensor,
        slot_ids: torch.Tensor,
        rows_per_request: int,
        skip_slot: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            logits.new_empty((logits.shape[0], ), dtype=torch.int32),
            logits.new_empty(logits.shape, dtype=torch.float32),
        )

    @torch.library.register_fake("trtllm::fused_compute_probs_from_logits")
    def _(
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        greedy_threshold: float = 0.0,
    ) -> torch.Tensor:
        return logits.new_empty(logits.shape, dtype=torch.float32)

    @torch.library.register_fake("trtllm::chain_speculative_sampling")
    def _(
        draft_probs: torch.Tensor,
        draft_token_ids: torch.Tensor,
        target_probs: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_draft = draft_token_ids.shape
        return (
            draft_token_ids.new_empty((batch_size, num_draft + 1)),
            draft_token_ids.new_empty((batch_size, )),
        )

    @torch.library.register_fake("trtllm::chain_speculative_sampling_slots")
    def _(
        slot_probs: torch.Tensor,
        slot_ids: torch.Tensor,
        draft_token_ids: torch.Tensor,
        target_probs: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
        draft_prob_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_draft = draft_token_ids.shape
        return (
            draft_token_ids.new_empty((batch_size, num_draft + 1)),
            draft_token_ids.new_empty((batch_size, )),
        )

    @torch.library.register_fake("trtllm::dspark_stage0_sm103")
    def _fake_dspark_stage0_sm103(
        bonus: torch.Tensor,
        start: torch.Tensor,
        embedding: torch.Tensor,
        frequencies: torch.Tensor,
        query_nope: torch.Tensor,
        query_rope: torch.Tensor,
        kv_nope: torch.Tensor,
        kv_rope: torch.Tensor,
        coefficients: torch.Tensor | None,
        block: int,
        hc: int,
        noise: int,
        modes: list[int],
        pdl: bool,
    ) -> list[torch.Tensor]:
        heads, nope = query_nope.shape[1:]
        rope = frequencies.shape[1]
        rows = block if coefficients is not None else 0
        return [
            embedding.new_empty((1, block, hc, embedding.shape[1])),
            bonus.new_empty((1, block)),
            frequencies.new_empty((1, 1, rope // 2, 2)),
            frequencies.new_empty((1, block, rope // 2, 2)),
            frequencies.new_empty((1, block, hc, 1)),
            embedding.new_empty((block, heads * (nope + rope))),
            embedding.new_empty((1, 8, nope + rope)),
            frequencies.new_empty((block, 2, rope // 2)),
            frequencies.new_empty((rows, hc, 1)),
            frequencies.new_empty((rows, hc, 1)),
            frequencies.new_empty((rows, hc, hc)),
        ]

    if hasattr(torch.ops.trtllm, "dsv4_draft_moe_sm103"):

        @torch.library.register_fake("trtllm::dsv4_draft_moe_sm103")
        def _draft_moe_sm103(
            x: torch.Tensor, scales: torch.Tensor, w1: torch.Tensor,
            s1: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor,
            clamp: Optional[torch.Tensor], ids: torch.Tensor,
            weights: torch.Tensor, offset: int, local: int,
            table: Optional[torch.Tensor]
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            rows = x.shape[0]
            # Each active expert needs one tile before any can fill another.
            routes = rows * 3
            used = torch.sym_min(local, routes)
            tiles = used + (routes - used) // 8
            output = weights.new_empty((tiles * 8, 5120))
            if table is not None:
                return output, weights.new_empty((0, 3)), ids.new_empty((0, 8))
            return output, weights.new_empty((0, 3)), ids.new_empty((rows, 3))

    if hasattr(torch.ops.trtllm, "dspark_markov_chain_sm103"):

        @torch.library.register_fake("trtllm::dspark_markov_chain_sm103")
        def _(base: torch.Tensor, w2: torch.Tensor, w1: torch.Tensor,
              bonus: torch.Tensor,
              next_tokens: bool) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            batch, hops, _ = base.shape
            tokens = base.new_empty((batch, hops), dtype=torch.int32)
            next_inputs = (base.new_empty(
                (batch, hops + 1), dtype=torch.int32) if next_tokens else None)
            return tokens, next_inputs

    @torch.library.register_fake(
        "trtllm::mtp_sampling_and_accepted_draft_tokens_op")
    def _(logits: torch.Tensor, draft_tokens: torch.Tensor,
          target_tokens: torch.Tensor, num_mtp_modules: int, batch_size: int,
          num_context_request: int, vocab_size: int):
        return logits.new_empty((batch_size, num_mtp_modules + 1),
                                dtype=torch.int32), logits.new_empty(
                                    (batch_size, ), dtype=torch.int32)

    @torch.library.register_fake("trtllm::sage_quantize")
    def _(query: Optional[torch.Tensor],
          key: torch.Tensor,
          value: torch.Tensor,
          cu_seqlens_q: Optional[torch.Tensor],
          cu_seqlens_kv: torch.Tensor,
          q_quant: Optional[torch.Tensor],
          k_quant: torch.Tensor,
          v_quant: torch.Tensor,
          q_scale: Optional[torch.Tensor],
          k_scale: torch.Tensor,
          v_scale: torch.Tensor,
          k_mean: Optional[torch.Tensor],
          v_mean: Optional[torch.Tensor],
          q_block_size: int,
          k_block_size: int,
          reuse_stats: bool = False) -> None:
        return None

    @torch.library.register_fake("trtllm::fp8_quantize_1x128")
    def _(input: torch.Tensor, use_ue8m0: bool = False):
        pad_m = fp4_utils.pad_up(input.shape[0], 4)
        blocked_n = (input.shape[1] + 127) // 128
        if get_sm_version() >= 100:
            sz = (blocked_n, input.shape[0])
        else:
            sz = (fp4_utils.pad_up(pad_m * blocked_n * 4, 128) // 4, )
        return torch.empty_like(input,
                                dtype=torch.float8_e4m3fn), input.new_empty(
                                    sz, dtype=torch.float)

    @torch.library.register_fake("trtllm::fused_cat_fp8")
    def _(pe: torch.Tensor, nope: torch.Tensor, use_ue8m0: bool = False):
        pe_dim = pe.shape[-1]
        nope_dim = nope.shape[-1]
        head_dim = pe_dim + nope_dim
        M = pe.numel() // pe_dim
        fp8_out = pe.new_empty((M, head_dim), dtype=torch.float8_e4m3fn)
        scale_out = pe.new_empty((M, 1), dtype=torch.float32)
        return fp8_out, scale_out

    @torch.library.register_fake("trtllm::fused_cat_fp4")
    def _(pe: torch.Tensor, nope: torch.Tensor):
        pe_dim = pe.shape[-1]
        nope_dim = nope.shape[-1]
        head_dim = pe_dim + nope_dim
        M = pe.numel() // pe_dim
        packed = pe.new_empty((M, head_dim // 2), dtype=torch.int8)
        scale = pe.new_empty((M, 1), dtype=torch.int32)
        return packed, scale

    @torch.library.register_fake("trtllm::fp8_quantize_1x128_packed_ue8m0")
    def _fp8_quantize_packed_fake(
        input: torch.Tensor,
        use_r128c4_layout: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = input.shape[0], input.shape[1]
        num_n_blocks = (k + 127) // 128
        num_packed_sf_k = (num_n_blocks + 3) // 4
        if use_r128c4_layout:
            m_padded = (m + 127) // 128 * 128
            sf_k_padded = ((k + 31) // 32 + 3) // 4 * 4
            scale = input.new_empty((m_padded * sf_k_padded), dtype=torch.uint8)
        else:
            m_aligned = (m + 3) // 4 * 4
            scale = input.new_empty_strided((m, num_packed_sf_k),
                                            (1, m_aligned),
                                            dtype=torch.int32)
        return torch.empty_like(input, dtype=torch.float8_e4m3fn), scale

    if hasattr(torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0, "sm_budget"):

        @torch.library.register_fake(
            "trtllm::fp8_quantize_1x128_packed_ue8m0.sm_budget")
        def _(input: torch.Tensor,
              use_r128c4_layout: bool = True,
              reserved_sms: int = 0):
            return _fp8_quantize_packed_fake(input, use_r128c4_layout)

    @torch.library.register_fake("trtllm::fp8_quantize_1x128_cutedsl_ue8m0")
    def _(input: torch.Tensor):
        m, k = input.shape
        padded_m = fp4_utils.pad_up(m, 128)
        sf_cols = fp4_utils.pad_up(k // 32, 4)
        return torch.empty_like(input,
                                dtype=torch.float8_e4m3fn), input.new_empty(
                                    (padded_m * sf_cols, ), dtype=torch.uint8)

    @torch.library.register_fake(
        "trtllm::silu_and_mul_fp8_quantize_1x128_packed_ue8m0")
    def _(input: torch.Tensor,
          swiglu_limit: Optional[float] = None,
          use_r128c4_layout: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        del swiglu_limit
        m, gate_up_k = input.shape
        k = gate_up_k // 2
        num_n_blocks = (k + 127) // 128
        num_packed_sf_k = (num_n_blocks + 3) // 4
        fp8_output = input.new_empty((m, k), dtype=torch.float8_e4m3fn)
        if use_r128c4_layout:
            m_padded = (m + 127) // 128 * 128
            sf_k_padded = ((k + 31) // 32 + 3) // 4 * 4
            scale = input.new_empty((m_padded * sf_k_padded), dtype=torch.uint8)
        else:
            m_aligned = (m + 3) // 4 * 4
            scale = input.new_empty_strided((m, num_packed_sf_k),
                                            (1, m_aligned),
                                            dtype=torch.int32)
        return fp8_output, scale

    @torch.library.register_fake("trtllm::causal_conv1d_fwd")
    def _(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias_: Optional[torch.Tensor],
        conv_states: Optional[torch.Tensor],
        query_start_loc: Optional[torch.Tensor],
        cache_indices: Optional[torch.Tensor],
        has_initial_state: Optional[torch.Tensor],
        silu_activation: bool,
        pad_slot_id: int,
        out: Optional[torch.Tensor] = None,
    ) -> None:
        pass

    @torch.library.register_fake("trtllm::gdn_verify")
    def _(
        qkv: torch.Tensor,
        z: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        fp8_scale: Optional[torch.Tensor],
        norm_eps: float,
        ssm_states: torch.Tensor,
        state_indices: torch.Tensor,
        old_u: torch.Tensor,
        old_k: torch.Tensor,
        old_g: torch.Tensor,
        cache_buf_idx: torch.Tensor,
        prev_num_accepted_tokens: torch.Tensor,
        replay_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dtype = torch.float8_e4m3fn if fp8_scale is not None else qkv.dtype
        return qkv.new_empty((qkv.shape[0], z.shape[1] * z.shape[2]),
                             dtype=dtype)

    @torch.library.register_fake("trtllm::causal_conv1d_update")
    def _(
        x: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        bias_: Optional[torch.Tensor],
        silu_activation: bool,
        cache_seqlens_: Optional[torch.Tensor],
        conv_state_indices_: Optional[torch.Tensor],
        pad_slot_id: int,
    ) -> None:
        pass

    @torch.library.register_fake("trtllm::moe_permute_op")
    def _(
        input: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        fc1_expert_weights: torch.Tensor,
        fc2_expert_weights: torch.Tensor,
        quant_scales: List[torch.Tensor],
        input_sf: Optional[torch.Tensor],
        num_experts_per_node: int,
        tp_size: int,
        tp_rank: int,
        ep_size: int,
        ep_rank: int,
        cluster_size: int,
        cluster_rank: int,
        min_latency_mode: bool,
        use_fp8_block_scaling: bool,
        skip_data_expand: bool = False,
    ):

        experts_per_token = token_selected_experts.shape[1]
        num_rows = input.shape[0]
        hidden_size = input.shape[1]

        num_moe_inputs = experts_per_token * num_rows

        unpermuted_token_selected_experts_tensor = token_selected_experts.new_empty(
            (num_moe_inputs, ), dtype=torch.int32)
        unpermuted_source_token_ids_tensor = token_selected_experts.new_empty(
            (num_moe_inputs, ), dtype=torch.int32)
        permuted_source_token_ids_tensor = token_selected_experts.new_empty(
            (num_moe_inputs, ), dtype=torch.int32)
        permuted_token_selected_experts_tensor = token_selected_experts.new_empty(
            (num_moe_inputs, ), dtype=torch.int32)
        permuted_data_tensor = input.new_empty((num_moe_inputs, hidden_size),
                                               dtype=torch.float32)
        expert_first_token_offset_tensor = token_selected_experts.new_empty(
            (num_experts_per_node + 1, ), dtype=torch.int64)
        permuted_token_final_scales_tensor = token_selected_experts.new_empty(
            (num_moe_inputs, ), dtype=torch.float32)
        src_to_dest_map_tensor = token_selected_experts.new_empty(
            (num_moe_inputs, ), dtype=torch.int32)

        return (
            unpermuted_token_selected_experts_tensor,
            unpermuted_source_token_ids_tensor,
            permuted_source_token_ids_tensor,
            permuted_token_selected_experts_tensor,
            permuted_data_tensor,
            expert_first_token_offset_tensor,
            permuted_token_final_scales_tensor,
            src_to_dest_map_tensor,
        )

    @torch.library.register_fake("trtllm::moe_finalize_scale_op")
    def _(
        gemm2_output: torch.Tensor,
        fc2_expert_biases: torch.Tensor,
        unpermuted_final_scales: torch.Tensor,
        unpermuted_row_to_permuted_row: torch.Tensor,
        expert_for_source_row: torch.Tensor,
        expert_first_token_offset_tensor: torch.Tensor,
        num_rows: torch.SymInt,
        hidden_size: torch.SymInt,
        unpadded_hidden_size: torch.SymInt,
        experts_per_token: int,
        num_experts_per_node: int,
        tp_size: int,
        tp_rank: int,
        ep_size: int,
        ep_rank: int,
    ):
        num_rows_val = int(num_rows)
        unpadded_hidden_size_val = int(unpadded_hidden_size)
        return gemm2_output.new_empty((num_rows_val, unpadded_hidden_size_val),
                                      dtype=gemm2_output.dtype)

    if IS_CUTLASS_DSL_AVAILABLE:

        @torch.library.register_fake("trtllm::moe_topk_sort")
        def _(
            routing_logits: torch.Tensor,
            routing_bias: Optional[torch.Tensor],
            num_experts: int,
            top_k: int,
            n_group: Optional[int],
            topk_group: Optional[int],
            local_expert_offset: int,
            local_num_experts: int,
            routed_scaling_factor: Optional[float],
            tile_tokens_dim: int,
            routing_method_type: int,
        ) -> List[torch.Tensor]:
            helper = GroupedGemmInputsHelper(
                num_experts=num_experts,
                top_k=top_k,
                num_local_experts=local_num_experts,
                local_expert_offset=local_expert_offset,
                tile_size=tile_tokens_dim,
            )
            num_tokens = routing_logits.size(0)
            device = routing_logits.device
            routing_bias_dtype = torch.bfloat16 if routing_bias is None else routing_bias.dtype
            max_num_tiles = helper.get_max_num_tiles(num_tokens)
            max_num_permuted_tokens = helper.get_max_num_permuted_tokens(
                num_tokens)
            tile_idx_to_expert_idx = torch.empty((max_num_tiles, ),
                                                 dtype=torch.int32,
                                                 device=device)
            tile_idx_to_mn_limit = torch.empty((max_num_tiles, ),
                                               dtype=torch.int32,
                                               device=device)
            expanded_idx_to_permuted_idx = torch.empty((num_tokens, top_k),
                                                       dtype=torch.int32,
                                                       device=device)
            permuted_idx_to_expanded_idx = torch.empty(
                (max_num_permuted_tokens, ), dtype=torch.int32, device=device)
            total_num_padded_tokens = torch.empty((1, ),
                                                  dtype=torch.int32,
                                                  device=device)
            num_non_exiting_tiles = torch.empty((1, ),
                                                dtype=torch.int32,
                                                device=device)
            from ..moe.fused_moe.routing import RoutingMethodType

            # MiniMax2 routing writes bf16 weights whatever the bias dtype.
            if routing_method_type == int(RoutingMethodType.MiniMax2):
                token_final_scales_dtype = torch.bfloat16
            else:
                token_final_scales_dtype = routing_bias_dtype
            new_token_final_scales = torch.empty((num_tokens, top_k),
                                                 dtype=token_final_scales_dtype,
                                                 device=device)
            return [
                tile_idx_to_expert_idx, tile_idx_to_mn_limit,
                expanded_idx_to_permuted_idx, permuted_idx_to_expanded_idx,
                total_num_padded_tokens, num_non_exiting_tiles,
                new_token_final_scales
            ]

        @torch.library.register_fake("trtllm::moe_sort")
        def _(
            token_selected_experts: torch.Tensor,
            token_final_scales: torch.Tensor,
            num_experts: int,
            top_k: int,
            local_expert_offset: int,
            local_num_experts: int,
            tile_tokens_dim: int,
        ) -> List[torch.Tensor]:
            helper = GroupedGemmInputsHelper(
                num_experts=num_experts,
                top_k=top_k,
                num_local_experts=local_num_experts,
                local_expert_offset=local_expert_offset,
                tile_size=tile_tokens_dim,
            )
            num_tokens = token_selected_experts.size(0)
            device = token_selected_experts.device
            max_num_tiles = helper.get_max_num_tiles(num_tokens)
            max_num_permuted_tokens = helper.get_max_num_permuted_tokens(
                num_tokens)
            tile_idx_to_expert_idx = torch.empty((max_num_tiles, ),
                                                 dtype=torch.int32,
                                                 device=device)
            tile_idx_to_mn_limit = torch.empty((max_num_tiles, ),
                                               dtype=torch.int32,
                                               device=device)
            expanded_idx_to_permuted_idx = torch.empty((num_tokens, top_k),
                                                       dtype=torch.int32,
                                                       device=device)
            permuted_idx_to_expanded_idx = torch.empty(
                (max_num_permuted_tokens, ), dtype=torch.int32, device=device)
            total_num_padded_tokens = torch.empty((1, ),
                                                  dtype=torch.int32,
                                                  device=device)
            num_non_exiting_tiles = torch.empty((1, ),
                                                dtype=torch.int32,
                                                device=device)
            return [
                tile_idx_to_expert_idx, tile_idx_to_mn_limit,
                expanded_idx_to_permuted_idx, permuted_idx_to_expanded_idx,
                total_num_padded_tokens, num_non_exiting_tiles
            ]

    @torch.library.register_fake("trtllm::moe_permute")
    def _(
        input: torch.Tensor,
        input_sf: Optional[torch.Tensor],
        tile_idx_to_mn_limit: torch.Tensor,
        permuted_idx_to_expanded_idx: torch.Tensor,
        num_non_exiting_tiles: torch.Tensor,
        tile_tokens_dim: int,
        top_k: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)
        permuted_output = torch.empty((max_num_permuted_tokens, input.size(1)),
                                      dtype=input.dtype,
                                      device=input.device)
        if input.dtype == torch.float4_e2m1fn_x2:
            hidden_size = input.size(1) * 2
            sf_vec_size = 16
            permuted_sf = torch.empty(
                (max_num_permuted_tokens * hidden_size // sf_vec_size, ),
                dtype=input_sf.dtype,
                device=input.device)
        else:
            permuted_sf = None
        return permuted_output, permuted_sf

    @torch.library.register_fake("trtllm::moe_unpermute")
    def _(
        permuted_input: torch.Tensor,
        expanded_idx_to_permuted_idx: torch.Tensor,
        topk_scales: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = expanded_idx_to_permuted_idx.size(0)
        output = torch.empty((num_tokens, permuted_input.size(1)),
                             dtype=permuted_input.dtype,
                             device=permuted_input.device)
        return output

    @torch.library.register_fake("trtllm::moe_swiglu")
    def _(
        input: torch.Tensor,
        tile_idx_to_mn_limit: torch.Tensor,
        num_non_exiting_tiles: torch.Tensor,
        tile_tokens_dim: int,
    ) -> torch.Tensor:
        output = torch.empty((input.size(0), input.size(1) // 2),
                             dtype=input.dtype,
                             device=input.device)
        return output

    @torch.library.register_fake("trtllm::moe_swiglu_nvfp4_quantize")
    def _(
        input: torch.Tensor,
        global_sf: float,
        tile_idx_to_mn_limit: torch.Tensor,
        num_non_exiting_tiles: torch.Tensor,
        tile_tokens_dim: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        max_num_permuted_tokens = input.size(0)
        interm_size = input.size(1) // 2
        sf_vec_size = 16
        output = torch.empty((max_num_permuted_tokens, interm_size // 2),
                             dtype=torch.float4_e2m1fn_x2,
                             device=input.device)
        output_sf = torch.empty(
            (max_num_permuted_tokens * interm_size // sf_vec_size, ),
            dtype=torch.uint8,
            device=input.device)
        return output, output_sf

    @torch.library.register_fake("trtllm::swiglu_nvfp4_quantize")
    def _(
        input: torch.Tensor,
        global_sf: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_tokens = input.size(0)
        interm_size = input.size(1) // 2
        output = input.new_empty((num_tokens, interm_size // 2),
                                 dtype=torch.float4_e2m1fn_x2)
        output_sf = input.new_empty((fp4_utils.pad_up(num_tokens, 128) *
                                     fp4_utils.pad_up(interm_size // 16, 4), ),
                                    dtype=torch.uint8)
        return output, output_sf

    @torch.library.register_fake("trtllm::moe_gelu")
    def _(
        input: torch.Tensor,
        tile_idx_to_mn_limit: torch.Tensor,
        num_non_exiting_tiles: torch.Tensor,
        tile_tokens_dim: int,
    ) -> torch.Tensor:
        return torch.empty_like(input)

    @torch.library.register_fake("trtllm::allgather_list")
    def allgather_list(input_list, sizes, group):
        assert len(input_list) > 0

        def create_output_tensor(i):
            shape = list(i.shape)
            if sizes is None:
                shape[0] *= len(group)
            else:
                shape[0] = sum(sizes)
            return i.new_empty(shape)

        return [create_output_tensor(i) for i in input_list]

    @torch.library.register_fake("trtllm::allgather_list_pg")
    @torch.library.register_fake("trtllm::allgather_list_pg_by_name")
    def _(input_list, sizes, group, process_group):
        return allgather_list(input_list, sizes, group)

    @torch.library.register_fake("trtllm::reducescatter")
    def reducescatter(input, sizes, group):
        import tensorrt_llm
        local_rank = tensorrt_llm.mpi_rank()

        shape = list(input.shape)
        if sizes is None:
            shape[0] = shape[0] // len(group)
        else:
            shape[0] = sizes[local_rank]
        return input.new_empty(shape)

    @torch.library.register_fake("trtllm::reducescatter_pg")
    def _(input, sizes, group, process_group):
        return reducescatter(input, sizes, group)

    @torch.library.register_fake("trtllm::reducescatter_pg_by_name")
    def _(input, sizes, group, rank, group_name):
        shape = list(input.shape)
        shape[0] = input.shape[0] // len(
            group) if sizes is None else sizes[rank]
        return input.new_empty(shape)

    @torch.library.register_fake("trtllm::reducescatter_list")
    @torch.library.register_fake("trtllm::reducescatter_list_pg")
    def _(input_list, sizes, group, process_group=None):
        return [reducescatter(value, sizes, group) for value in input_list]

    @torch.library.register_fake("trtllm::reducescatter_list_pg_by_name")
    def _(input_list, sizes, group, rank, group_name):

        def create_output(value):
            shape = list(value.shape)
            shape[0] = (value.shape[0] //
                        len(group) if sizes is None else sizes[rank])
            return value.new_empty(shape)

        return [create_output(value) for value in input_list]

    @torch.library.register_fake("trtllm::block_scale_interleave")
    def _(sf: torch.Tensor):
        rows = sf.shape[-2]
        cols = sf.shape[-1]
        expert_out_size = fp4_utils.pad_up(rows, 128) * fp4_utils.pad_up(
            cols, 4)
        num_experts = sf.shape[0] if len(sf.shape) == 3 else 1
        return sf.new_empty((num_experts * expert_out_size, ),
                            dtype=torch.uint8)

    @torch.library.register_fake("trtllm::block_scale_interleave_reverse")
    def _(sf: torch.Tensor):
        return torch.empty_like(sf, dtype=torch.uint8)

    @torch.library.register_fake("trtllm::moe_finalize_allreduce")
    def _(input, residual, norm_weight, expanded_idx_to_permuted_idx,
          shared_expert_output, expert_scale_factor, workspace, rank, nranks,
          eps) -> List[torch.Tensor]:
        return [
            torch.empty_like(residual),
            torch.empty_like(residual),
        ]

    @torch.library.register_fake("trtllm::renorm_moe_routing_op")
    def _(router_logits, topk, output_dtype: torch.dtype = None):
        num_tokens = router_logits.shape[0]
        sz = (num_tokens, topk)
        output_dtype = output_dtype or torch.float32
        return router_logits.new_empty(
            sz, dtype=torch.int32), router_logits.new_empty(sz,
                                                            dtype=output_dtype)

    @torch.library.register_fake("trtllm::default_moe_routing_op")
    def _(router_logits, topk, output_dtype: torch.dtype = None):
        num_tokens = router_logits.shape[0]
        sz = (num_tokens, topk)
        output_dtype = output_dtype or torch.float32
        return router_logits.new_empty(
            sz, dtype=torch.int32), router_logits.new_empty(sz,
                                                            dtype=output_dtype)

    @torch.library.register_fake("trtllm::alltoallv_tokens")
    def _(input: torch.Tensor, counts: list[int], group: list[int],
          rank: int) -> torch.Tensor:
        return input.new_empty((len(group), counts[rank], input.shape[1]))

    @torch.library.register_fake("trtllm::alltoall_helix")
    def _(input_list, group, num_lists):
        num_ranks = len(group)
        return [
            tensor.new_empty((num_ranks, *tensor.shape))
            for tensor in input_list[::num_ranks]
        ]

    @torch.library.register_fake("trtllm::alltoall_helix_native")
    def _(partial_o,
          softmax_stats,
          workspace,
          cp_rank,
          cp_size,
          zero_kv_mask=None,
          is_lse=False):
        # Returns outputs with same shapes as inputs
        return partial_o.new_empty(partial_o.shape), softmax_stats.new_empty(
            softmax_stats.shape)

    @torch.library.register_fake("trtllm::initialize_helix_workspace")
    def _(workspace, cp_rank, cp_size):
        # This op initializes workspace in-place and returns nothing
        return None

    @torch.library.register_fake("trtllm::ulysses_post_unscatter_qkv")
    def _(q_in, k_in, v_in, layout=0):
        # Per-tensor NHD-contig storage [B, P*Sp, H, D] (Q/K/V may differ in Sp/H for
        # cross-attn); layout=0 (HND) returns a transpose-view (HND-shape, NHD-stride).
        def _mk(t):
            P, B, Sp, H, D = t.shape
            base = t.new_empty((B, P * Sp, H, D))
            return base.transpose(1, 2) if layout == 0 else base

        return (_mk(q_in), _mk(k_in), _mk(v_in))

    @torch.library.register_fake("trtllm::ulysses_packed_qkv_post_unscatter")
    def _(qkv_in, layout=0):
        P, B, Sp, qkv_count, H, D = qkv_in.shape
        assert qkv_count == 3

        def _mk():
            base = qkv_in.new_empty((B, P * Sp, H, D))
            return base.transpose(1, 2) if layout == 0 else base

        return (_mk(), _mk(), _mk())

    @torch.library.register_fake("trtllm::helix_post_process")
    def _(gathered_o, gathered_stats, scale, is_lse=False):
        return gathered_o.new_empty(*gathered_o.shape[1:])

    @torch.library.register_fake("trtllm::helix_post_process_native")
    def _(gathered_o, gathered_stats, scale, cp_dim, is_lse=False):
        # Remove the dimension at cp_dim (context parallelism dimension)
        out_shape = list(gathered_o.shape)
        del out_shape[cp_dim]
        return gathered_o.new_empty(*out_shape)

    @torch.library.register_fake("trtllm::lm_head_argmax")
    def _(input: torch.Tensor, weight: torch.Tensor, vocab_offset: int,
          round_logits: bool, scratch: torch.Tensor,
          exchange_epoch: Optional[torch.Tensor], peer_buffers: List[int],
          exchange_words: int, rank: int, tokens: torch.Tensor):
        # Writes the greedy tokens into ``tokens`` in place.
        return None

    @torch.library.register_fake("trtllm::tinygemm2")
    def _(input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
        # input [M, K], weight [N, K], bias [N]
        # Output should be [M, N]
        m = input.shape[0]
        n = weight.shape[0]
        return input.new_empty((m, n), dtype=input.dtype)

    @torch.library.register_fake("trtllm::cuda_core_nvfp4_gemm")
    def _(mat_a: torch.Tensor,
          mat_b: torch.Tensor,
          scale_a: torch.Tensor,
          scale_b: torch.Tensor,
          alpha: torch.Tensor,
          bias: Optional[torch.Tensor],
          out_dtype: Optional[torch.dtype],
          output_buffer_kind: int = 0,
          group: Optional[List[int]] = None):
        # mat_a: [M, K/2], mat_b: [N, K/2]
        # Output should be [M, N] with dtype=out_dtype
        m = mat_a.shape[0]
        n = mat_b.shape[0]
        return mat_a.new_empty((m, n), dtype=out_dtype)

    @torch.library.register_fake("trtllm::marlin_nvfp4_gemm")
    def _(mat_a: torch.Tensor,
          mat_b: torch.Tensor,
          scale_a: torch.Tensor,
          scale_b: torch.Tensor,
          alpha: torch.Tensor,
          weight_global_scale: torch.Tensor,
          bias: Optional[torch.Tensor],
          out_dtype: Optional[torch.dtype],
          size_n: int,
          size_k: int,
          output_buffer_kind: int = 0,
          group: Optional[List[int]] = None):
        # mat_a: [M, K/2] FP4 packed (or BF16 when W4A16)
        # mat_b: Marlin-packed weights
        # Output: [M, size_n] with dtype=out_dtype
        m = mat_a.shape[0]
        return mat_a.new_empty((m, size_n), dtype=out_dtype)

    @torch.library.register_fake("trtllm::marlin_nvfp4_moe_gemm")
    def _(a: torch.Tensor,
          b_q_weight: torch.Tensor,
          b_scales: torch.Tensor,
          global_scale: torch.Tensor,
          workspace: torch.Tensor,
          sorted_token_ids: torch.Tensor,
          expert_ids: torch.Tensor,
          num_tokens_past_padded: torch.Tensor,
          topk_weights: torch.Tensor,
          moe_block_size: int,
          top_k: int,
          mul_topk_weights: bool,
          size_n: int,
          size_k: int,
          out_dtype: Optional[torch.dtype],
          use_fp32_reduce: bool = False):
        # a: [M, K] BF16, b_q_weight: [num_experts, ...] Marlin-packed FP4
        # Output: [M * top_k, size_n]
        m = a.shape[0]
        dtype = out_dtype if out_dtype is not None else torch.bfloat16
        return a.new_empty((m * top_k, size_n), dtype=dtype)

    @torch.library.register_fake("trtllm::gptq_marlin_repack")
    def _(b_q_weight: torch.Tensor,
          perm: torch.Tensor,
          size_k: int,
          size_n: int,
          num_bits: int,
          is_a_8bit: bool = False):
        pack_factor = 32 // num_bits
        tile_size = 16
        return b_q_weight.new_empty(
            (size_k // tile_size, size_n * tile_size // pack_factor),
            dtype=b_q_weight.dtype)

    @torch.library.register_fake("trtllm::reorder_helix_mla_kv")
    def _(gathered: torch.Tensor, cu_global: torch.Tensor,
          global_offsets: torch.Tensor, cu_local: torch.Tensor,
          local_offsets: torch.Tensor, rank_offsets: torch.Tensor,
          tokens_per_block: int, lora_size: int,
          rope_size: int) -> List[torch.Tensor]:
        # One output row per gathered row: the compressed KV and k_pe parts.
        num_tokens = gathered.shape[0]
        return [
            gathered.new_empty((num_tokens, lora_size)),
            gathered.new_empty((num_tokens, rope_size)),
        ]

    @torch.library.register_fake("trtllm::mla_rope_generation")
    def _(
        fused_q: Optional[torch.Tensor],
        q_pe: Optional[torch.Tensor],
        latent_cache: torch.Tensor,
        rotary_cos_sin: Optional[torch.Tensor],
        cu_q_seqlens: torch.Tensor,
        cu_kv_seqlens: torch.Tensor,
        fmha_scheduler_counter: torch.Tensor,
        mla_bmm1_scale: Optional[torch.Tensor],
        mla_bmm2_scale: Optional[torch.Tensor],
        quant_q_buffer: Optional[torch.Tensor],
        sequence_length: torch.Tensor,
        host_past_key_value_lengths: torch.Tensor,
        host_context_lengths: torch.Tensor,
        num_contexts: int,
        kv_cache_block_offsets: Optional[torch.Tensor],
        host_kv_cache_pool_pointers: Optional[torch.Tensor],
        host_kv_cache_pool_mapping: Optional[torch.Tensor],
        kv_scale_orig_quant: Optional[torch.Tensor],
        kv_scale_quant_orig: Optional[torch.Tensor],
        kv_cache_scale_orig_quant: Optional[torch.Tensor],
        out_scale: Optional[torch.Tensor],
        block_ids_per_seq: Optional[torch.Tensor],
        helix_tensor_params: List[Optional[torch.Tensor]],
        predicted_tokens_per_seq: int,
        layer_idx: int,
        num_heads: int,
        num_kv_heads: int,
        head_size: int,
        residual_dim: int,
        tokens_per_block: int,
        attention_window_size: int,
        beam_width: int,
        quant_mode: int,
        q_scaling: float,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        rope_append: bool,
        kv_norm_weight: Optional[torch.Tensor] = None,
        kv_norm_eps: float = 1e-6,
        precomputed_cu_seqlens: bool = False,
        precomputed_fmha_scheduler: bool = False,
        kv_only: bool = False,
        kv_done_elsewhere: bool = False,
        quant_scale_qkv: Optional[torch.Tensor] = None,
        # Declared by the schema in dsv3RopeOp.cpp; meta dispatch passes it
        # positionally, so the fake has to accept it.
        q_rope_applied: bool = False,
    ) -> None:
        # This is a fake implementation for shape inference
        # The actual operation modifies fused_q and q_pe in-place
        return None

    @torch.library.register_fake("trtllm::fused_add_rms_norm_quant")
    def _(
        input: torch.Tensor,
        residual: torch.Tensor,
        gamma: torch.Tensor,
        sf_scale: Optional[torch.Tensor],
        use_rms_norm: bool = True,
        eps: float = 1e-5,
        output_hp_norm: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
               Optional[torch.Tensor]]:
        m, n = input.shape
        # normed_output_fp4: [M, N/8] as int32 (8 FP4 values packed per int32)
        normed_output_fp4 = input.new_empty((m, n // 8), dtype=torch.int32)
        # output: [M, N] pre-norm output, same dtype as input
        output = input.new_empty((m, n), dtype=input.dtype)
        # sf_out: scale factors, swizzled layout
        sf_vec_size = 16
        sf_size = ((m + 127) // 128) * 128 * ((n // sf_vec_size + 3) // 4) * 4
        sf_out = input.new_empty((sf_size, ), dtype=torch.uint8)
        # high_precision_normed_output: [M, N] optional, only when output_hp_norm=True
        hp_output = input.new_empty(
            (m, n), dtype=input.dtype) if output_hp_norm else None
        return normed_output_fp4, output, sf_out, hp_output

    def _swizzled_sf_size(m: int, n: int, sf_vec_size: int = 16) -> int:
        # Mirrors tensorrt_llm::computeSwizzledLayoutSFSize: padUp(rows,128) *
        # padUp(cols,4), with cols = n / sf_vec_size (SFMatrix columns).
        cols = n // sf_vec_size
        padded_row = ((m + 127) // 128) * 128
        padded_col = ((cols + 3) // 4) * 4
        return padded_row * padded_col

    @torch.library.register_fake("trtllm::fused_add_rmsnorm_fp4_quantize")
    def _(
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        scale_factor: torch.Tensor,
        eps: float,
        return_norm_out: bool,
    ) -> List[torch.Tensor]:
        # quant_out: packed NVFP4 (E2M1x2) as uint8, last dim halved, leading
        # dims preserved. scale_out: swizzled E4M3 scale bytes. residual_out:
        # hidden+residual, a fresh tensor (the op does not mutate hidden_states).
        # When return_norm_out, the BF16 post-RMSNorm value leads the tuple.
        m = 1
        for d in hidden_states.shape[:-1]:
            m *= d
        k = hidden_states.shape[-1]
        quant_shape = (*hidden_states.shape[:-1], k // 2)
        quant_out = hidden_states.new_empty(quant_shape, dtype=torch.uint8)
        sf_out = hidden_states.new_empty((_swizzled_sf_size(m, k), ),
                                         dtype=torch.uint8)
        # Fresh allocations (new_empty), matching the real op's empty_cuda; not
        # empty_like, which would carry the input's layout in the trace.
        residual_out = hidden_states.new_empty(tuple(hidden_states.shape),
                                               dtype=hidden_states.dtype)
        if return_norm_out:
            norm_out = hidden_states.new_empty(tuple(hidden_states.shape),
                                               dtype=hidden_states.dtype)
            return [norm_out, quant_out, sf_out, residual_out]
        return [quant_out, sf_out, residual_out]

    @torch.library.register_fake("trtllm::fused_rmsnorm_fp4_quantize")
    def _(
        hidden_states: torch.Tensor,
        norm_weight: torch.Tensor,
        scale_factor: torch.Tensor,
        eps: float,
        return_norm_out: bool,
    ) -> List[torch.Tensor]:
        # Residual-less variant. quant_out / sf_out as above; norm_out (packed,
        # contiguous) leads the tuple when return_norm_out.
        m = 1
        for d in hidden_states.shape[:-1]:
            m *= d
        k = hidden_states.shape[-1]
        quant_shape = (*hidden_states.shape[:-1], k // 2)
        quant_out = hidden_states.new_empty(quant_shape, dtype=torch.uint8)
        sf_out = hidden_states.new_empty((_swizzled_sf_size(m, k), ),
                                         dtype=torch.uint8)
        if return_norm_out:
            norm_out = hidden_states.new_empty(tuple(hidden_states.shape),
                                               dtype=hidden_states.dtype)
            return [norm_out, quant_out, sf_out]
        return [quant_out, sf_out]

    @torch.library.register_fake("trtllm::fused_gated_rmsnorm_quant")
    def _(
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        group_size: int,
        eps: float = 1e-5,
        sf_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        m, n = x.shape
        # y_fp4: [M, N/8] as int32 (8 FP4 values packed per int32)
        y_fp4 = x.new_empty((m, n // 8), dtype=torch.int32)
        # sf_out: scale factors in swizzled layout
        sf_vec_size = 16
        sf_size = ((m + 127) // 128) * 128 * ((n // sf_vec_size + 3) // 4) * 4
        sf_out = x.new_empty((sf_size, ), dtype=torch.uint8)
        return y_fp4, sf_out

    @torch.library.register_fake("trtllm::fused_residual_norm_quant")
    def _(
        x: torch.Tensor,
        y: Optional[torch.Tensor],
        y_bias: Optional[torch.Tensor],
        gate: Optional[torch.Tensor],
        mode: int,
        weight: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        rows_per_batch: int,
        eps: float,
        inv_out_scale: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fake: x_out like x (empty without y) and e4m3 rows (empty in mode 0)."""
        x_out = torch.empty_like(x) if y is not None else x.new_empty(0)
        normed = (x.new_empty(x.shape, dtype=torch.float8_e4m3fn)
                  if mode != 0 else x.new_empty(0, dtype=torch.float8_e4m3fn))
        return x_out, normed

    @torch.library.register_fake("trtllm::fmha_dense_fp8")
    def _(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        scale_bmm1: Optional[torch.Tensor],
        scale_out: torch.Tensor,
        fp16_softmax: bool,
        out_dtype: torch.dtype,
    ):
        return q.new_empty(q.shape, dtype=out_dtype)

    @torch.library.register_fake("trtllm::fmha_paged_context_fp8")
    def _(
        q: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens_kv: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        out: torch.Tensor,
        scale_bmm1: torch.Tensor,
        scale_out: torch.Tensor,
        max_q_len: int,
        max_kv_len: int,
        head_dim_per_stage_kv: int,
        allow_nvrtc: bool = False,
    ) -> bool:
        # The fail-safe answer: whether a cubin exists is known only at run
        # time, and on False the caller runs FlashInfer, which is always valid.
        return False

    @torch.library.register_fake("trtllm::dit_v_amax")
    def _(qkv: torch.Tensor, num_heads: int, head_dim: int):
        return qkv.new_empty((1, ), dtype=torch.float32)

    @torch.library.register_fake("trtllm::fused_dit_qk_norm_rope_fp8")
    def _(
        qkv: torch.Tensor,
        num_heads: int,
        head_dim: int,
        eps: float,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_emb: torch.Tensor,
        sin_emb: torch.Tensor,
        interleave: bool,
        qk_mul: float,
        v_amax: Optional[torch.Tensor],
    ):
        shape = (qkv.shape[0], num_heads, head_dim)
        q8, k8, v8 = (qkv.new_empty(shape, dtype=torch.float8_e4m3fn)
                      for _ in range(3))
        return q8, k8, v8, qkv.new_empty((1, ), dtype=torch.float32)

    @torch.library.register_fake("trtllm::fused_adaptive_layernorm")
    def _(
        x: torch.Tensor,
        ln_weight: Optional[torch.Tensor],
        ln_bias: Optional[torch.Tensor],
        scale_msa: Optional[torch.Tensor],
        shift_msa: Optional[torch.Tensor],
        seq_len_per_batch: int,
        eps: float,
    ) -> torch.Tensor:
        return x.new_empty(x.shape, dtype=torch.bfloat16)

    @torch.library.register_fake("trtllm::fused_adaptive_layernorm_quant")
    def _(
        x: torch.Tensor,
        ln_weight: Optional[torch.Tensor],
        ln_bias: Optional[torch.Tensor],
        scale_msa: Optional[torch.Tensor],
        shift_msa: Optional[torch.Tensor],
        sf_scale: torch.Tensor,
        seq_len_per_batch: int,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        D = x.shape[-1]
        M = 1
        for d in x.shape[:-1]:
            M *= d
        y_fp4 = x.new_empty((M, D // 2), dtype=torch.uint8)
        _, scale_shape = fp4_utils.get_fp4_shape((M, D),
                                                 16,
                                                 is_swizzled_layout=True)
        sf_out = x.new_empty((scale_shape, ), dtype=torch.uint8)
        return y_fp4, sf_out

    @torch.library.register_fake("trtllm::fused_relu2_quantize")
    def _(
        input: torch.Tensor,
        sf_scale: torch.Tensor,
        sf_vec_size: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # input: 2D tensor [M, N] (bf16 or fp16)
        # output_fp4: [M, N/2] (packed FP4 values, 2 values per byte)
        # output_sf: swizzled scale factors
        output_shape, scale_shape = fp4_utils.get_fp4_shape(
            input.shape, sf_vec_size, is_swizzled_layout=True)
        output_fp4 = input.new_empty(output_shape, dtype=torch.uint8)
        output_sf = input.new_empty((scale_shape, ), dtype=torch.uint8)
        return output_fp4, output_sf

    @torch.library.register_fake(
        "trtllm::fused_dit_gate_resid_norm_shift_scale")
    def _(x,
          attn=None,
          gate_table=None,
          gate_ts=None,
          scale_table=None,
          scale_ts=None,
          shift_table=None,
          shift_ts=None,
          sf_scale=None,
          eps=1e-6,
          num_out=1):
        """Fake/meta for the unified fused DiT pre-block op (residual + gate +
        RMSNorm + (dual) shift_scale + optional NVFP4 quant). Fully functional:
        x is not mutated; for residual variants the new residual stream x_new is
        returned as output[0] (callers rebind). All outputs are freshly allocated.
        Optional list args default to None when the caller omits them.

        Returns (x_new prepended iff residual; mirrors the CUDA op):
          residual, num_out==0  -> [x_new]                                 (gate-residual only)
          residual, bf16        -> [x_new, out_0, ..., out_{N-1}]
          residual, quant       -> [x_new, fp4_0, sf_0, ..., fp4_{N-1}, sf_{N-1}]
          no-residual, bf16     -> [out_0, ..., out_{N-1}]
          no-residual, quant    -> [fp4_0, sf_0, ..., fp4_{N-1}, sf_{N-1}]   (128x4 SWIZZLED SF)
        """
        outs = []
        if attn is not None:  # residual: x_new = output[0]
            outs.append(torch.empty_like(x))
        if num_out <= 0:
            return outs
        if not sf_scale:  # None (omitted) or empty -> bf16 outputs
            outs.extend(torch.empty_like(x) for _ in range(num_out))
            return outs
        D = x.shape[-1]
        M = 1
        for d in x.shape[:-1]:
            M *= d
        _, scale_shape = fp4_utils.get_fp4_shape((M, D),
                                                 16,
                                                 is_swizzled_layout=True)
        for _ in range(num_out):
            outs.append(x.new_empty((M, D // 2), dtype=torch.uint8))
            outs.append(x.new_empty((scale_shape, ), dtype=torch.uint8))
        return outs

    @torch.library.register_fake("trtllm::convert_req_index_to_global")
    def _(req_id: torch.Tensor, block_table: torch.Tensor,
          token_indices: torch.Tensor, block_size: int, num_topk_tokens: int,
          stride_factor: int, layer_id: int) -> torch.Tensor:
        return torch.empty_like(token_indices)

    @torch.library.register_fake("trtllm::convert_req_index_to_global_grouped")
    def _(req_id: torch.Tensor, block_table: torch.Tensor,
          token_indices: torch.Tensor, block_size: int, num_topk_tokens: int,
          stride_factor: int, layer_ids: torch.Tensor) -> torch.Tensor:
        # Grouped fan-out: one [num_tokens, num_topk] slice per layer id.
        return token_indices.new_empty(
            (layer_ids.shape[0], *token_indices.shape))

    @torch.library.register_fake("trtllm::nvfp4_mla_kv_cache_gather")
    def _(host_pool_pointers: torch.Tensor, host_pool_mapping: torch.Tensor,
          global_indices: torch.Tensor, output: torch.Tensor,
          compact_indices: torch.Tensor, global_dequant_scale: torch.Tensor,
          layer_idx: int, residual_dim: int, num_pool_tokens: int) -> None:
        return None

    @torch.library.register_fake(
        "trtllm::nvfp4_mla_context_kv_cache_gather_direct")
    def _(data_pool: torch.Tensor, scale_pool: torch.Tensor,
          local_topk_indices: torch.Tensor, query_req_indices: torch.Tensor,
          compressed_kv_lengths: torch.Tensor, global_indices: torch.Tensor,
          output: torch.Tensor, global_dequant_scale: torch.Tensor,
          residual_dim: int, max_kv_tokens: int, num_pool_tokens: int) -> None:
        return None

    @torch.library.register_fake("trtllm::nvfp4_mla_context_kv_cache_gather")
    def _(host_pool_pointers: torch.Tensor, host_pool_mapping: torch.Tensor,
          local_topk_indices: torch.Tensor, query_req_indices: torch.Tensor,
          block_table: torch.Tensor, cu_kv_lengths: torch.Tensor,
          output: torch.Tensor, compact_indices: torch.Tensor,
          global_dequant_scale: torch.Tensor, layer_idx: int,
          total_kv_tokens: int, tokens_per_block: int, page_stride: int,
          layer_id: int, residual_dim: int, num_pool_tokens: int) -> None:
        return None

    @torch.library.register_fake("trtllm::indexer_k_cache_gather_op")
    def _(k_cache: torch.Tensor, slot_mapping_fp8: torch.Tensor,
          slot_mapping_scale: torch.Tensor, k_token_start: int, num_tokens: int,
          head_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # head_dim is payload bytes per token: 128 for FP8 or 64 for FP4
        # (two packed E2M1 codes per byte). k_fp8 holds raw gathered bytes
        # view-cast as float8_e4m3fn; the FP4 caller reinterprets as int8
        # with two packed values.
        k_fp8 = k_cache.new_empty([num_tokens, head_dim],
                                  dtype=torch.float8_e4m3fn)
        k_scale = k_cache.new_empty([num_tokens, 1], dtype=torch.float32)
        return k_fp8, k_scale

    @torch.library.register_fake("trtllm::allocate_output")
    def _(like: torch.Tensor,
          output_buffer_kind: int,
          group: Optional[List[int]],
          shape: Optional[List[int]] = None,
          out_dtype: Optional[torch.dtype] = None):
        out_shape = shape if shape is not None else list(like.shape)
        dtype = out_dtype if out_dtype is not None else like.dtype
        return like.new_empty(out_shape, dtype=dtype), output_buffer_kind

    @torch.library.register_fake("trtllm::allocate_output_with_nccl_window")
    def _(like: torch.Tensor,
          output_buffer_kind: int,
          group: Optional[List[int]],
          shape: Optional[List[int]] = None,
          out_dtype: Optional[torch.dtype] = None):
        out_shape = shape if shape is not None else list(like.shape)
        dtype = out_dtype if out_dtype is not None else like.dtype
        return like.new_empty(out_shape, dtype=dtype), output_buffer_kind, 0
