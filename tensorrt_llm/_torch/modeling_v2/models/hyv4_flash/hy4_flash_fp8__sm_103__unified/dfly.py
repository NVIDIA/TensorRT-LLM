# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bundled DFly2 speculative decoding drafter for ``hy4_flash_fp8__sm_103__unified``.

Implements Hy4-Flash's 5-layer bundled DFly2 speculative drafter (``model.dfly_layers.*``):

- Slot-0 MTP fusion combining anchor token embedding with target final-norm hidden state.
- 5 Gated-MLA + FP8 dense SwiGLU draft layers reusing target sparse layers
  ``[25, 29, 33, 37, 41]``'s read-only paged MLA KV cache and top-2048 selected indices via
  ``flashinfer_sparse_mla(..., return_lse=True, sinks=None)`` merged with 6x6 causal
  within-block draft attention and FP32 learnable sinks (folded once) via
  ``dfly_block_attn_merge``.
- 5-step autoregressive ``hidden_correction`` + FP32 vocab-parallel greedy argmax sharing the
  target's ``embed_tokens`` and ``lm_head``.
- Fused exact greedy / target-distribution verification (``strict_accept``) and CUDA-graph-safe
  selective ``EngramHistorySlots`` commit via ``engram_history_commit``.

Origin: adapted to TensorRT-LLM ModelingV2 from SGLang ``hunyuan_v4_flash_dfly.py`` /
``dfly_worker_v2.py`` (PR #51159) and AngelSpec ``dfly.py``.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (
    flashinfer_silu_and_mul,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.pyexecutor.sampler.ops import custom as fused_sampling
from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as flashinfer_sampling
from tensorrt_llm._torch.speculative.spec_tail_kernels import strict_accept

from .ops.activation.sigmoid_gate_mul import sigmoid_gate_mul
from .ops.attention.flashinfer_sparse_mla import DEFAULT_SOFTMAX_SCALE, flashinfer_sparse_mla
from .ops.engram.engram_hash_lookback import engram_history_commit
from .ops.gemm.fp8_blockwise_gemm import fp8_blockwise_gemm
from .ops.quantization.fp8_quantize_1x128 import fp8_quantize_1x128
from .ops.spec.dfly_block_attn_merge import dfly_block_attn_merge
from .weights import FP8_BLOCK, Hy4FlashDims, _param

_FP8_E4M3_MAX = 448.0


def _apply_gptj_rope_1d(
    q_absorbed: torch.Tensor,
    kv_a: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
) -> None:
    """In-place FP32 GPT-J interleaved 1D RoPE on trailing 64 dims of ``q_absorbed`` and ``kv_a``."""
    rows, heads, _ = q_absorbed.shape
    half = qk_rope_head_dim // 2
    cs = cos_sin_cache.index_select(0, positions)  # [R, 64] FP32
    cos = cs[:, :half]
    sin = cs[:, half:]

    q_pe = q_absorbed[:, :, kv_lora_rank:].float().view(rows, heads, half, 2)
    q0, q1 = q_pe[..., 0], q_pe[..., 1]
    c_q = cos.unsqueeze(1)
    s_q = sin.unsqueeze(1)
    q_rot = (
        torch.stack((q0 * c_q - q1 * s_q, q1 * c_q + q0 * s_q), dim=-1)
        .reshape(rows, heads, qk_rope_head_dim)
        .to(torch.bfloat16)
    )
    q_absorbed[:, :, kv_lora_rank:].copy_(q_rot)

    k_pe = kv_a[:, kv_lora_rank:].float().view(rows, half, 2)
    k0, k1 = k_pe[..., 0], k_pe[..., 1]
    k_rot = (
        torch.stack((k0 * cos - k1 * sin, k1 * cos + k0 * sin), dim=-1)
        .reshape(rows, qk_rope_head_dim)
        .to(torch.bfloat16)
    )
    kv_a[:, kv_lora_rank:].copy_(k_rot)


class DFlyLayerWeights(nn.Module):
    """Weights for one bundled DFly2 draft layer (Gated-MLA + FP8 dense SwiGLU MLP)."""

    def __init__(
        self,
        dims: Hy4FlashDims,
        layer_idx: int,
        target_layer_id: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.target_layer_id = target_layer_id
        self.local_heads = dims.dfly_local_heads

        h = dims.hidden_size
        qk_dim = dims.qk_nope_head_dim + dims.qk_rope_head_dim
        v_dim = dims.v_head_dim
        q_out = self.local_heads * qk_dim
        g_out = self.local_heads * v_dim
        inter_loc = dims.dfly_local_inter

        self.input_layernorm = _param((h,), torch.bfloat16, device)
        self.post_attention_layernorm = _param((h,), torch.bfloat16, device)
        self.post_proj_norm = _param((h,), torch.bfloat16, device)

        # Gated MLA projections (BF16 latent + FP8 128x128 q_b/linear_gate/o_proj)
        self.q_a_proj = _param((dims.q_lora_rank, h), torch.bfloat16, device)
        self.q_a_layernorm = _param((dims.q_lora_rank,), torch.bfloat16, device)
        self.kv_a_proj = _param(
            (dims.kv_lora_rank + dims.qk_rope_head_dim, h), torch.bfloat16, device
        )
        self.kv_a_layernorm = _param((dims.kv_lora_rank,), torch.bfloat16, device)
        self.kv_b_proj = _param(
            (self.local_heads * (dims.qk_nope_head_dim + v_dim), dims.kv_lora_rank),
            torch.bfloat16,
            device,
        )
        # Cast from BF16 on disk to FP32 at load time.
        self.learnable_sink_param = _param((self.local_heads,), torch.float32, device)

        self.q_b_proj = _param((q_out, dims.q_lora_rank), torch.float8_e4m3fn, device)
        self.q_b_proj_scale = _param(
            (q_out // FP8_BLOCK, dims.q_lora_rank // FP8_BLOCK), torch.float32, device
        )
        self.linear_gate = _param((g_out, h), torch.float8_e4m3fn, device)
        self.linear_gate_scale = _param(
            (g_out // FP8_BLOCK, h // FP8_BLOCK), torch.float32, device
        )
        self.o_proj = _param((h, g_out), torch.float8_e4m3fn, device)
        self.o_proj_scale = _param(
            (h // FP8_BLOCK, g_out // FP8_BLOCK), torch.float32, device
        )

        # Dense FP8 128x128 SwiGLU MLP: fused [gate; up] for flashinfer_silu_and_mul
        self.mlp_gate_up = _param((2 * inter_loc, h), torch.float8_e4m3fn, device)
        self.mlp_gate_up_scale = _param(
            ((2 * inter_loc) // FP8_BLOCK, h // FP8_BLOCK), torch.float32, device
        )
        self.mlp_down = _param((h, inter_loc), torch.float8_e4m3fn, device)
        self.mlp_down_scale = _param(
            (h // FP8_BLOCK, inter_loc // FP8_BLOCK), torch.float32, device
        )

        self.w_uk: Optional[torch.Tensor] = None
        self.w_uv: Optional[torch.Tensor] = None

    def post_load(self, dims: Hy4FlashDims) -> None:
        kv_b = self.kv_b_proj.data.view(
            self.local_heads, dims.qk_nope_head_dim + dims.v_head_dim, dims.kv_lora_rank
        )
        self.w_uk = kv_b[:, : dims.qk_nope_head_dim, :].contiguous()
        self.w_uv = kv_b[:, dims.qk_nope_head_dim :, :].transpose(1, 2).contiguous()


class Hy4FlashDFlyDrafter(nn.Module):
    """Bundled 5-layer DFly2 speculative drafter + fused verification/commit engine."""

    def __init__(
        self,
        dims: Hy4FlashDims,
        spec_config: Any,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.dims = dims
        self.max_draft_len = int(spec_config.max_draft_len)
        self.mask_token_id = (
            int(spec_config.mask_token_id)
            if getattr(spec_config, "mask_token_id", None) is not None
            else dims.dfly_mask_token_id
        )
        raw_target_ids = getattr(spec_config, "target_layer_ids", None)
        if raw_target_ids is not None:
            self.target_layer_ids: tuple[int, ...] = tuple(int(i) for i in raw_target_ids)
        else:
            self.target_layer_ids = dims.dfly_target_kv_layers
        self.num_layers = len(self.target_layer_ids)
        self.target_layer_to_slot: dict[int, int] = {
            lid: slot for slot, lid in enumerate(self.target_layer_ids)
        }

        h = dims.hidden_size
        hc_inter_loc = dims.dfly_local_hc_inter

        self.layers = nn.ModuleList(
            [
                DFlyLayerWeights(dims, i, self.target_layer_ids[i], device)
                for i in range(self.num_layers)
            ]
        )
        self.final_norm = _param((h,), torch.bfloat16, device)

        # Slot-0 MTP fusion (replicated BF16)
        self.mtp_enorm = _param((h,), torch.bfloat16, device)
        self.mtp_hnorm = _param((h,), torch.bfloat16, device)
        self.mtp_eh_proj = _param((h, 2 * h), torch.bfloat16, device)
        self.mtp_gate = _param((h,), torch.bfloat16, device)

        # Autoregressive hidden correction (TP-sharded BF16 SwiGLU)
        self.hc_hidden_norm = _param((h,), torch.bfloat16, device)
        self.hc_embed_norm = _param((h,), torch.bfloat16, device)
        self.hc_gate_up = _param((2 * hc_inter_loc, 2 * h), torch.bfloat16, device)
        self.hc_down = _param((h, hc_inter_loc), torch.bfloat16, device)

        # Static block-offset arange for CUDA-graph capture (rebuilt in post_load so meta-init
        # materialization cannot zero a registered buffer).
        self._block_offsets = torch.arange(
            self.max_draft_len + 1, dtype=torch.int64, device=device
        )

    def post_load(self) -> None:
        dev = self.final_norm.device
        self._block_offsets = torch.arange(self.max_draft_len + 1, dtype=torch.int64, device=dev)
        for layer in self.layers:
            layer.post_load(self.dims)

    def _vocab_parallel_greedy(
        self,
        hidden: torch.Tensor,
        lm_head: nn.Module,
        comm: Any,
    ) -> torch.Tensor:
        """Exact FP32 vocab-parallel greedy argmax matching full gathered FP32 logits bit-for-bit."""
        d = self.dims
        x = hidden.contiguous()
        rows = x.shape[0]
        if rows == 0:
            return torch.empty((0,), dtype=torch.int32, device=x.device)
        logits_local = cublas_mm(x, lm_head.weight.t(), out_dtype=torch.float32)
        local_max, local_arg = logits_local.max(dim=-1)
        local_ids = (local_arg + d.vocab_start).to(torch.int32)
        if d.attn_tp <= 1:
            return local_ids
        # Pack (FP32 bit pattern, int32 token id) so one int32 AllGather fetches both.
        packed = torch.stack((local_max.view(torch.int32), local_ids), dim=-1).contiguous()
        gathered = comm.allgather(packed).view(d.attn_tp, rows, 2)
        maxes = gathered[..., 0].view(torch.float32)
        ids = gathered[..., 1]
        best = maxes.argmax(dim=0)
        return ids.gather(0, best.unsqueeze(0)).squeeze(0).contiguous()

    def _sample_target_tokens(
        self,
        verify_hidden: torch.Tensor,
        lm_head: nn.Module,
        comm: Any,
        spec_metadata: Any,
    ) -> torch.Tensor:
        """Sample exact target tokens for every verification row (greedy or target distribution)."""
        if getattr(spec_metadata, "is_all_greedy_sample", True):
            return self._vocab_parallel_greedy(verify_hidden, lm_head, comm)
        logits = lm_head(verify_hidden)
        rows = logits.shape[0]
        temperatures = spec_metadata.temperatures[:rows]
        top_ks = spec_metadata.top_ks[:rows]
        top_ps = spec_metadata.top_ps[:rows]
        min_ps = spec_metadata.min_ps[:rows]
        seed = spec_metadata.seeds[:rows]
        offset = spec_metadata.offsets[:rows]
        mode = spec_metadata.advanced_sampling_mode
        if mode.is_fused:
            tokens = fused_sampling.fused_sample_from_logits(
                logits, temperatures, top_ks, top_ps, min_ps, seed=seed, offset=offset
            )
        else:
            top_ks, top_ps = flashinfer_sampling.resolve_advanced_sampling_filters(
                mode, top_ks, top_ps
            )
            tokens = flashinfer_sampling.sample_from_logits_op(
                logits, temperatures, top_ks, top_ps, seed=seed, offset=offset
            )
        return tokens.to(torch.int32)

    def _run_mtp_fusion(self, anchors: torch.Tensor, target_hidden: torch.Tensor) -> torch.Tensor:
        eps = self.dims.rms_norm_eps
        e_norm = flashinfer_rmsnorm(anchors.contiguous(), self.mtp_enorm, eps)
        h_norm = flashinfer_rmsnorm(target_hidden.contiguous(), self.mtp_hnorm, eps)
        fused = cublas_mm(torch.cat((e_norm, h_norm), dim=-1), self.mtp_eh_proj.t())
        return anchors + self.mtp_gate * fused

    def _run_hidden_correction(
        self,
        hidden: torch.Tensor,
        prev_embed: torch.Tensor,
        comm: Any,
    ) -> torch.Tensor:
        eps = self.dims.rms_norm_eps
        h_norm = flashinfer_rmsnorm(hidden.contiguous(), self.hc_hidden_norm, eps)
        e_norm = flashinfer_rmsnorm(prev_embed.contiguous(), self.hc_embed_norm, eps)
        gu = cublas_mm(torch.cat((h_norm, e_norm), dim=-1), self.hc_gate_up.t())
        act = flashinfer_silu_and_mul(gu)
        delta = cublas_mm(act, self.hc_down.t())
        if self.dims.attn_tp > 1:
            delta = comm.allreduce(delta)
        return hidden + delta

    def _run_draft_layer(
        self,
        dl: DFlyLayerWeights,
        hidden: torch.Tensor,
        draft_positions: torch.Tensor,
        hist_indices_r: torch.Tensor,
        hist_lengths_r: torch.Tensor,
        block_width: int,
        kvm: Any,
        sparse_cos_sin: torch.Tensor,
        mla_workspace: Any,
        comm: Any,
    ) -> torch.Tensor:
        d = self.dims
        rows = hidden.shape[0]
        h_local = dl.local_heads
        dev = hidden.device

        # 1. Pre-norm + latent projections
        x = flashinfer_rmsnorm(hidden, dl.input_layernorm, d.rms_norm_eps)
        q_a = cublas_mm(x, dl.q_a_proj.t())
        q_resid = flashinfer_rmsnorm(q_a, dl.q_a_layernorm, d.rms_norm_eps)
        kv_a = cublas_mm(x, dl.kv_a_proj.t())
        flashinfer_rmsnorm(
            kv_a[:, : d.kv_lora_rank],
            dl.kv_a_layernorm,
            d.rms_norm_eps,
            out=kv_a[:, : d.kv_lora_rank],
        )

        # 2. FP8 128x128 q_b_proj and output linear_gate
        q_resid_fp8, q_resid_scale = fp8_quantize_1x128(q_resid)
        q_b = fp8_blockwise_gemm(q_resid_fp8, dl.q_b_proj, q_resid_scale, dl.q_b_proj_scale)
        x_fp8, x_scale = fp8_quantize_1x128(x)
        gate_states = fp8_blockwise_gemm(x_fp8, dl.linear_gate, x_scale, dl.linear_gate_scale)

        # 3. Absorb q_nope [R, H_local, 192] -> [R, H_local, 512]
        q_b_3d = q_b.view(rows, h_local, d.qk_nope_head_dim + d.qk_rope_head_dim)
        q_absorbed = torch.empty(
            (rows, h_local, d.kv_lora_rank + d.qk_rope_head_dim),
            dtype=torch.bfloat16,
            device=dev,
        )
        bmm_out(
            q_b_3d[:, :, : d.qk_nope_head_dim].transpose(0, 1),
            dl.w_uk,
            out=q_absorbed[:, :, : d.kv_lora_rank].transpose(0, 1),
        )
        q_absorbed[:, :, d.kv_lora_rank :].copy_(q_b_3d[:, :, d.qk_nope_head_dim :])

        # 4. In-register 1D GPT-J RoPE (target KV cache is strictly read-only)
        _apply_gptj_rope_1d(
            q_absorbed,
            kv_a,
            draft_positions,
            sparse_cos_sin,
            d.kv_lora_rank,
            d.qk_rope_head_dim,
        )

        # 5. Read-only sparse MLA over target KV cache (base-2 LSE, sinks=None so sinks fold once)
        kv_4d = kvm.get_kv_cache_4d(dl.target_layer_id)
        if kv_4d.dtype == torch.float8_e4m3fn:
            q_hist = q_absorbed.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        else:
            q_hist = q_absorbed
        ws, cnt = mla_workspace.ensure_rows(rows, h_local)
        hist_out, hist_lse = flashinfer_sparse_mla(
            q_hist,
            kv_4d,
            hist_indices_r,
            hist_lengths_r,
            ws,
            cnt,
            bmm1_scale=DEFAULT_SOFTMAX_SCALE,
            bmm2_scale=1.0,
            sinks=None,
            return_lse=True,
        )

        # 6. Fused 6x6 causal within-block MLA + online-softmax history LSE merge + single sink fold
        # Pass unquantized BF16 q_absorbed (even under kv_fp8) and alias out=hist_out in-place.
        attn_latent = dfly_block_attn_merge(
            q_absorbed,
            kv_a,
            hist_out,
            hist_lse,
            sinks=dl.learnable_sink_param,
            softmax_scale=DEFAULT_SOFTMAX_SCALE,
            block_width=block_width,
            out=hist_out,
        )

        # 7. Expand V -> sigmoid_gate_mul -> FP8 o_proj -> TP AllReduce -> post_proj_norm -> residual
        attn_v = torch.empty((rows, h_local, d.v_head_dim), dtype=torch.bfloat16, device=dev)
        bmm_out(attn_latent.transpose(0, 1), dl.w_uv, out=attn_v.transpose(0, 1))
        gated = sigmoid_gate_mul(attn_v.reshape(rows, h_local * d.v_head_dim), gate_states)
        gated_fp8, gated_scale = fp8_quantize_1x128(gated)
        attn_out = fp8_blockwise_gemm(gated_fp8, dl.o_proj, gated_scale, dl.o_proj_scale)
        if d.attn_tp > 1:
            attn_out = comm.allreduce(attn_out)
        attn_out = flashinfer_rmsnorm(attn_out, dl.post_proj_norm, d.rms_norm_eps)
        hidden = hidden + attn_out

        # 8. Dense FP8 SwiGLU MLP (no post_fc2_norm) -> TP AllReduce -> residual
        mlp_in = flashinfer_rmsnorm(hidden, dl.post_attention_layernorm, d.rms_norm_eps)
        mlp_in_fp8, mlp_in_scale = fp8_quantize_1x128(mlp_in)
        gu = fp8_blockwise_gemm(mlp_in_fp8, dl.mlp_gate_up, mlp_in_scale, dl.mlp_gate_up_scale)
        act = flashinfer_silu_and_mul(gu)
        act_fp8, act_scale = fp8_quantize_1x128(act)
        mlp_out = fp8_blockwise_gemm(act_fp8, dl.mlp_down, act_scale, dl.mlp_down_scale)
        if d.attn_tp > 1:
            mlp_out = comm.allreduce(mlp_out)
        return hidden + mlp_out

    def propose(
        self,
        *,
        anchor_tokens: torch.Tensor,
        target_hidden: torch.Tensor,
        draft_base_pos: torch.Tensor,
        hist_indices_list: Sequence[torch.Tensor],
        hist_lengths_list: Sequence[torch.Tensor],
        kvm: Any,
        embed_tokens: torch.Tensor,
        lm_head: nn.Module,
        sparse_cos_sin: torch.Tensor,
        mla_workspace: Any,
        comm: Any,
        draft_len: int,
    ) -> torch.Tensor:
        """Draft ``draft_len`` tokens per request (``[B, draft_len]`` int32)."""
        bs = anchor_tokens.shape[0]
        dev = anchor_tokens.device
        if bs == 0 or draft_len == 0:
            return torch.empty((bs, draft_len), dtype=torch.int32, device=dev)

        width = draft_len + 1
        rows = bs * width
        h = self.dims.hidden_size

        # Build [anchor, MASK, ..., MASK] block tokens and fuse slot-0 with target hidden state.
        block_ids = torch.full((bs, width), self.mask_token_id, dtype=torch.int64, device=dev)
        block_ids[:, 0] = anchor_tokens.to(torch.int64)
        embeds = F.embedding(block_ids.reshape(rows), embed_tokens).view(bs, width, h)
        embeds[:, 0] = self._run_mtp_fusion(embeds[:, 0], target_hidden)
        hidden = embeds.reshape(rows, h)

        max_pos = sparse_cos_sin.shape[0] - 1
        draft_positions = (
            (draft_base_pos.to(torch.int64).unsqueeze(1) + self._block_offsets[:width].unsqueeze(0))
            .reshape(rows)
            .clamp(0, max_pos)
        )

        for l_idx, dl in enumerate(self.layers):
            hist_idx_b = hist_indices_list[l_idx]  # [B, topk]
            hist_len_b = hist_lengths_list[l_idx]  # [B]
            hist_idx_r = (
                hist_idx_b.unsqueeze(1).expand(bs, width, hist_idx_b.shape[-1]).reshape(rows, -1).contiguous()
            )
            hist_len_r = hist_len_b.unsqueeze(1).expand(bs, width).reshape(rows).contiguous()
            hidden = self._run_draft_layer(
                dl,
                hidden,
                draft_positions,
                hist_idx_r,
                hist_len_r,
                width,
                kvm,
                sparse_cos_sin,
                mla_workspace,
                comm,
            )

        hidden = flashinfer_rmsnorm(hidden, self.final_norm, self.dims.rms_norm_eps).view(
            bs, width, h
        )

        previous = anchor_tokens.to(torch.int32)
        drafts: list[torch.Tensor] = []
        for step_idx in range(draft_len):
            prev_emb = F.embedding(previous.to(torch.int64), embed_tokens)
            corrected = self._run_hidden_correction(hidden[:, step_idx + 1], prev_emb, comm)
            previous = self._vocab_parallel_greedy(corrected, lm_head, comm)
            drafts.append(previous)
        return torch.stack(drafts, dim=1).contiguous()

    def _commit_engram_history(
        self,
        *,
        core: Any,
        input_ids: torch.Tensor,
        step: Any,
        attn_metadata: AttentionMetadata,
        num_accepted_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
        gen_width: int,
    ) -> None:
        """CUDA-graph-safe selective commit of accepted tokens into ``EngramHistorySlots``."""
        d = self.dims
        if not d.engram_layer_ids_0based or step.num_tokens == 0:
            return
        ids = input_ids.reshape(-1)
        safe_pos = step.kv_positions.clamp(min=0)
        commit_end = core.engram_slots.commit_end_pos
        if num_contexts == 0:
            kv_lens = attn_metadata.kv_lens_cuda[:batch_size].to(torch.int32)
            commit_end[:batch_size].copy_(
                (kv_lens - gen_width + num_accepted_tokens).clamp(min=0)
            )
        else:
            assert step.ctx_end_positions is not None
            commit_end[:num_contexts].copy_(step.ctx_end_positions)
            num_gens = batch_size - num_contexts
            if num_gens > 0:
                gen_kv_lens = attn_metadata.kv_lens_cuda[num_contexts:batch_size].to(torch.int32)
                commit_end[num_contexts:batch_size].copy_(
                    (gen_kv_lens - gen_width + num_accepted_tokens[num_contexts:batch_size]).clamp(
                        min=0
                    )
                )
        engram_history_commit(
            ids,
            safe_pos,
            step.req_indices,
            core.engram_slots.req_slot,
            core.engram_lookup_table,
            core.engram_slots.hist,
            pad_id=d.engram_pad_id,
            commit_end_pos=commit_end,
        )

    def verify_and_draft(
        self,
        *,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        step: Any,
        attn_metadata: AttentionMetadata,
        spec_metadata: Any,
        core: Any,
        lm_head: nn.Module,
    ) -> dict[str, torch.Tensor]:
        """Run exact target verification, selective Engram commit, and 5-step DFly2 drafting."""
        if getattr(spec_metadata, "is_ragged_verify", False):
            raise ValueError(
                "hy4_flash_fp8__sm_103__unified DFly2 verifies a uniform draft width only"
            )

        dev = hidden_states.device
        batch_size = int(attn_metadata.num_seqs)
        num_contexts = int(getattr(attn_metadata, "num_contexts", 0))
        num_gens = batch_size - num_contexts
        draft_len = int(spec_metadata.runtime_draft_len)
        gen_width = draft_len + 1

        gather_ids = step.capture_gather_ids
        if gather_ids is None:
            verify_hidden = hidden_states
        else:
            verify_hidden = hidden_states.index_select(0, gather_ids)

        target_tokens = self._sample_target_tokens(verify_hidden, lm_head, core.comm, spec_metadata)

        if draft_len == 0:
            tokens = target_tokens[:batch_size].to(torch.int32).unsqueeze(1).contiguous()
            lens = torch.ones((batch_size,), dtype=torch.int32, device=dev)
            if step.engram_deferred_commit:
                self._commit_engram_history(
                    core=core,
                    input_ids=input_ids,
                    step=step,
                    attn_metadata=attn_metadata,
                    num_accepted_tokens=lens,
                    num_contexts=num_contexts,
                    batch_size=batch_size,
                    gen_width=1,
                )
            attn_metadata.use_spec_decoding = True
            return {
                "logits": torch.empty(max(int(input_ids.numel()), 1), 0, device=dev),
                "new_tokens": tokens,
                "new_tokens_lens": lens,
                "next_draft_tokens": torch.zeros((batch_size, 0), dtype=torch.int32, device=dev),
                "next_new_tokens": tokens.clone(),
            }

        if num_gens > 0:
            if spec_metadata.draft_tokens is None:
                draft_tokens = torch.zeros((num_gens, draft_len), dtype=torch.int32, device=dev)
            else:
                draft_tokens = spec_metadata.draft_tokens[: num_gens * draft_len].reshape(
                    num_gens, draft_len
                )
        else:
            draft_tokens = torch.empty((0, draft_len), dtype=torch.int32, device=dev)

        accepted_tokens, num_accepted_tokens = strict_accept(
            target_tokens, draft_tokens, num_contexts, batch_size
        )

        if step.engram_deferred_commit:
            self._commit_engram_history(
                core=core,
                input_ids=input_ids,
                step=step,
                attn_metadata=attn_metadata,
                num_accepted_tokens=num_accepted_tokens,
                num_contexts=num_contexts,
                batch_size=batch_size,
                gen_width=gen_width,
            )

        batch_idx = core._arange_i32[:batch_size].to(torch.int64)
        anchor_tokens = accepted_tokens[batch_idx, (num_accepted_tokens - 1).to(torch.int64)]

        if num_contexts == 0:
            source_in_gathered = batch_idx * gen_width + (num_accepted_tokens - 1).to(torch.int64)
        else:
            ctx_src = core._arange_i32[:num_contexts].to(torch.int64)
            if num_gens > 0:
                gen_idx = core._arange_i32[:num_gens].to(torch.int64)
                gen_src = (
                    num_contexts
                    + gen_idx * gen_width
                    + (num_accepted_tokens[num_contexts:batch_size] - 1).to(torch.int64)
                )
                source_in_gathered = torch.cat((ctx_src, gen_src), dim=0)
            else:
                source_in_gathered = ctx_src

        target_hidden = verify_hidden.index_select(0, source_in_gathered)
        rope_1d = (
            step.rope_positions.amax(dim=0)
            if step.rope_positions.ndim == 2
            else step.rope_positions
        )
        gathered_rope = rope_1d if gather_ids is None else rope_1d.index_select(0, gather_ids)
        draft_base_pos = gathered_rope.index_select(0, source_in_gathered).to(torch.int64) + 1

        assert step.captured_topk_indices is not None and step.captured_topk_lengths is not None
        hist_indices_list = [
            cap_idx.index_select(0, source_in_gathered) for cap_idx in step.captured_topk_indices
        ]
        hist_lengths_list = [
            cap_len.index_select(0, source_in_gathered) for cap_len in step.captured_topk_lengths
        ]

        next_draft_tokens = self.propose(
            anchor_tokens=anchor_tokens,
            target_hidden=target_hidden,
            draft_base_pos=draft_base_pos,
            hist_indices_list=hist_indices_list,
            hist_lengths_list=hist_lengths_list,
            kvm=attn_metadata.kv_cache_manager,
            embed_tokens=core.embed_tokens,
            lm_head=lm_head,
            sparse_cos_sin=core.sparse_cos_sin,
            mla_workspace=core.mla_workspace,
            comm=core.comm,
            draft_len=draft_len,
        )

        next_new_tokens = torch.cat((anchor_tokens.unsqueeze(1), next_draft_tokens), dim=1).contiguous()
        attn_metadata.use_spec_decoding = True
        return {
            "logits": torch.empty(max(int(input_ids.numel()), 1), 0, device=dev),
            "new_tokens": accepted_tokens,
            "new_tokens_lens": num_accepted_tokens,
            "next_draft_tokens": next_draft_tokens,
            "next_new_tokens": next_new_tokens,
        }


__all__ = [
    "DFlyLayerWeights",
    "Hy4FlashDFlyDrafter",
]
