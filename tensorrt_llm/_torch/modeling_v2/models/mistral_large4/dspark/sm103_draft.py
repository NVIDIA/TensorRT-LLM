# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused Triton DSpark draft backbone and Markov heads for SM103 Mistral Large 4 targets."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from tensorrt_llm._torch.distributed import allgather as tp_allgather
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (
    flashinfer_silu_and_mul,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.draft import (
    DraftModel as _BaseDraftModel,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark.vp_markov import (
    SoftcapVocabParallelHead,
    rnn_markov_chain_tokens,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.activation.tanh_softcap import (
    tanh_softcap,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.cute_dsl_allreduce_add_rmsnorm import (  # noqa: E501
    cute_dsl_allreduce_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark.draft_ops import (
    triton_draft_attention,
    triton_embed_draft_block,
    triton_latent_tail,
    triton_markov_gate,
    triton_markov_input,
    triton_markov_logits,
    triton_query_rope_tail,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.low_m_cublas_mm import (
    low_m_cublas_mm,
)

# Slot 0 of the symmetric logits gather workspace serves the target and slot 1 the draft.
_DRAFT_LOGITS_SLOT = 1


def _cublas_linear(x: torch.Tensor, w: torch.Tensor, bias=None) -> torch.Tensor:
    return low_m_cublas_mm(x, w.t(), bias, None)


def _run_parallel_in_capture(
    fn0,
    fn1,
    fork_ev: torch.cuda.Event,
    join_ev: torch.cuda.Event,
    side: torch.cuda.Stream,
):
    if not torch.cuda.is_current_stream_capturing():
        return fn0(), fn1()
    fork_ev.record()
    r0 = fn0()
    with torch.cuda.stream(side):
        fork_ev.wait()
        r1 = fn1()
        join_ev.record()
    join_ev.wait()
    return r0, r1


def _sm103_dspark_block(
    core,
    draft: "Sm103TpDraftModel | Sm103DepDraftModel",
    noise_embedding: torch.Tensor,
    query_positions: torch.Tensor,
    num_ctx_per_req: torch.Tensor,
    ctx_cache_batch_idx: torch.Tensor,
    ctx_kv_cache,
    ctx_page_table: torch.Tensor,
    *,
    is_tp: bool,
) -> torch.Tensor:
    """Three BF16 DSpark draft layers using fused Triton attention/tail ops on CUDA."""
    if not noise_embedding.is_cuda or ctx_page_table is None:
        raise RuntimeError("_sm103_dspark_block requires CUDA tensors and paged ctx_page_table")
    draft._build_fused_kv_buffers()
    draft._ensure_rope()
    draft._ensure_kv_stream(noise_embedding.device)
    batch, block, hidden = noise_embedding.shape
    rows = batch * block
    num_ctx_i32 = num_ctx_per_req.to(torch.int32)
    q_pos_flat = query_positions.reshape(-1)
    dtype, dev = noise_embedding.dtype, noise_embedding.device
    query = torch.empty((batch, block, core.heads, core.lat_dim), dtype=dtype, device=dev)
    values = torch.empty((rows, core.heads, core.v_dim), dtype=dtype, device=dev)
    residual = noise_embedding.reshape(rows, hidden).clone()
    normalized = torch.empty_like(residual) if is_tp else None
    x = flashinfer_rmsnorm(residual, draft._layers[0].attn_norm, core.eps)

    for i, layer in enumerate(draft._layers):

        def _compute_q():
            q = cublas_mm(x, layer.q, None, None).view(batch, block, core.heads, core.qk_dim)
            bmm_out(
                q[..., : core.nope].reshape(rows, core.heads, core.nope).transpose(0, 1),
                layer.k_b,
                query[..., : core.kv_lora].view(rows, core.heads, core.kv_lora).transpose(0, 1),
            )
            triton_query_rope_tail(
                q.view(rows, core.heads * core.qk_dim),
                q_pos_flat,
                draft._rope.indexer,
                query,
                nope=core.nope,
            )

        def _compute_kv():
            kv = low_m_cublas_mm(x, layer.kv_a, None, None)
            return triton_latent_tail(
                kv,
                layer.kv_norm.view(1, core.kv_lora),
                core.eps,
                q_pos_flat,
                draft._rope.indexer,
                kv.new_empty((batch, block, core.lat_dim)),
            )

        _, block_kv = _run_parallel_in_capture(
            _compute_q, _compute_kv, draft._kv_fork, draft._kv_join, draft._kv_stream
        )
        latent = triton_draft_attention(
            query,
            ctx_kv_cache[i][:, 0, 0],
            ctx_page_table,
            ctx_cache_batch_idx,
            num_ctx_i32,
            block_kv,
            core.softmax_scale,
            draft.window,
        )
        bmm_out(
            latent.reshape(rows, core.heads, core.kv_lora).transpose(0, 1),
            layer.v_b.transpose(1, 2),
            values.transpose(0, 1),
        )
        partial = cublas_mm(values.reshape(rows, -1), layer.out, None, None)
        if is_tp:
            o = cute_dsl_allreduce_add_rmsnorm(
                partial, residual, layer.ffn_norm, normalized, core._lamport
            )
        else:
            residual.add_(partial)
            o = flashinfer_rmsnorm(residual, layer.ffn_norm, core.eps)
        activated = flashinfer_silu_and_mul(cublas_mm(o, layer.gate_up, None, None))
        mlp = cublas_mm(activated, layer.down, None, None)
        if is_tp:
            x = cute_dsl_allreduce_add_rmsnorm(
                mlp, residual, layer.next_norm, normalized, core._lamport
            )
        else:
            residual.add_(mlp)
            x = flashinfer_rmsnorm(residual, layer.next_norm, core.eps)
    return x


class _Sm103DraftCommon(_BaseDraftModel):
    """Shared SM103 Triton DSpark draft methods (merged ``gate_up`` + fused ``kv_a``)."""

    def __init__(self, shell, draft_config):
        super().__init__(shell, draft_config)
        self._fused_kv_a = None
        self._fused_kv_norm = None
        self._kv_stream = None
        self._kv_fork = None
        self._kv_join = None

    def _ensure_kv_stream(self, device: torch.device) -> None:
        if self._kv_stream is None or self._kv_stream.device != device:
            self._kv_stream = torch.cuda.Stream(device=device)
            self._kv_fork = torch.cuda.Event()
            self._kv_join = torch.cuda.Event()

    def _build_fused_kv_buffers(self) -> None:
        if self._layers is not None:
            return
        w, core = self.core.w, self.core
        self._layers = []
        kv_a_rows = []
        kv_norms = []
        for i in range(self._num_attn_layers):
            prefix = f"l{i}_draft_"
            kv_b = w[prefix + "wkv_b"].view(core.heads, core.nope + core.v_dim, core.kv_lora)
            kv_a_rows.append(w[prefix + "wkv_a"])
            kv_norms.append(w[prefix + "kv_a_norm"])
            gate_up = torch.cat((w[prefix + "w1"], w[prefix + "w3"]), dim=0).contiguous().t()
            self._layers.append(
                SimpleNamespace(
                    attn_norm=w[prefix + "attn_norm"],
                    q=w[prefix + "wq"].t(),
                    kv_a=w[prefix + "wkv_a"].t(),
                    kv_norm=w[prefix + "kv_a_norm"],
                    k_b=kv_b[:, : core.nope].contiguous(),
                    v_b=kv_b[:, core.nope :].contiguous(),
                    out=w[prefix + "wo"].t(),
                    ffn_norm=w[prefix + "ffn_norm"],
                    gate=w[prefix + "w1"].t(),
                    up=w[prefix + "w3"].t(),
                    gate_up=gate_up,
                    down=w[prefix + "w2"].t(),
                    next_norm=(
                        w[f"l{i + 1}_draft_attn_norm"]
                        if i + 1 < self._num_attn_layers
                        else w["draft_final_norm"]
                    ),
                )
            )
        if kv_a_rows:
            self._fused_kv_a = torch.cat(kv_a_rows, dim=0).contiguous().t()
            self._fused_kv_norm = torch.stack(kv_norms, dim=0).contiguous()

    def embed_draft_block(self, anchors, block_size):
        weight = self.core.w["embed"]
        masks = self.core.w["draft_mask"]
        if anchors.is_cuda:
            return triton_embed_draft_block(anchors, weight, masks, block_size)
        return triton_embed_draft_block.reference(anchors, weight, masks, block_size)

    def precompute_context_kv(self, projected_hidden, positions):
        self._build_fused_kv_buffers()
        self._ensure_rope()
        core = self.core
        rows = projected_hidden.shape[0]
        out = projected_hidden.new_empty((rows, len(self._layers), 1, core.lat_dim))
        positions = positions.reshape(-1)
        if self._fused_kv_a is not None and self._fused_kv_norm is not None:
            kv = cublas_mm(projected_hidden, self._fused_kv_a, None, None)
            triton_latent_tail(
                kv,
                self._fused_kv_norm,
                core.eps,
                positions,
                self._rope.indexer,
                out,
            )
        return out, None


class Sm103TpDraftModel(_Sm103DraftCommon):
    """SM103 TP/TEP BF16 DSpark backbone and vocab-parallel RNN-Markov head."""

    @property
    def markov_vocab_size(self) -> int:
        return self.core.w["draft_markov_embedding"].shape[0]

    @property
    def markov_output_is_sharded(self) -> bool:
        return self.core.w["draft_markov_output"].shape[0] * self.core.tp_size == (
            self.markov_vocab_size
        )

    def logits_processor(self, hidden, lm_head, attn_metadata, gather):
        logits = self._shell.logits_processor(hidden, lm_head, attn_metadata, gather)
        return tanh_softcap(logits, self._shell.softcap)

    def project_target_hidden(self, hidden):
        w = self.core.w
        w_proj = w["draft_target_projection"]
        if w_proj.shape[1] == hidden.shape[1]:
            projected = cublas_mm(hidden, w_proj.t(), None, None)
            return flashinfer_rmsnorm(projected, w["draft_target_norm"], self.core.eps)
        k_shard = w_proj.shape[1]
        k_start = self.core.tp_rank * k_shard
        hidden_shard = hidden[:, k_start : k_start + k_shard].contiguous()
        partial = cublas_mm(hidden_shard, w_proj.t(), None, None)
        out = torch.empty_like(partial)
        return cute_dsl_allreduce_add_rmsnorm(
            partial, torch.zeros_like(partial), w["draft_target_norm"], out, self.core._lamport
        )

    def vocab_parallel_markov_tokens(
        self,
        local_block: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        vp_head: SoftcapVocabParallelHead,
    ) -> torch.Tensor:
        w = self.core.w
        return vp_head.rnn_markov_tokens(
            local_block,
            first_prev_tokens,
            hidden_states,
            w["draft_markov_embedding"],
            w["draft_joint"],
            w["draft_joint_bias"],
            w["draft_markov_output"],
            linear_fn=_cublas_linear,
            gate_fn=triton_markov_gate,
        )

    def vocab_parallel_markov_logits(
        self,
        local_block: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        hidden_states: torch.Tensor,
        vp_head: SoftcapVocabParallelHead,
    ) -> torch.Tensor:
        w = self.core.w
        w_out = w["draft_markov_output"]
        w_out_rows = (
            w_out
            if w_out.shape[0] == vp_head.shard_width
            else w_out[vp_head.col_base : vp_head.col_base + vp_head.shard_width]
        )
        local_biased = torch.empty(
            local_block.shape, dtype=torch.float32, device=local_block.device
        )
        rnn_markov_chain_tokens(
            local_block,
            first_prev_tokens,
            hidden_states,
            w["draft_markov_embedding"],
            w["draft_joint"],
            w["draft_joint_bias"],
            w_out_rows,
            vp_head.col_base,
            vp_head.exchange,
            softcap=vp_head.softcap,
            biased_out=local_biased,
            need_final_tokens=False,
            linear_fn=_cublas_linear,
            gate_fn=triton_markov_gate,
        )
        return tp_allgather(local_biased, self.core.model_config.mapping, dim=-1)

    def apply_markov_chain_logits(
        self,
        base_logits,
        first_prev_tokens,
        *,
        argmax_fn=None,
        vocab_slice=None,
        hidden_states,
        tp_exchange=None,
    ):
        if not base_logits.is_cuda:
            del argmax_fn, tp_exchange
            assert vocab_slice is None, vocab_slice
            return super().apply_markov_chain_logits(
                base_logits,
                first_prev_tokens,
                hidden_states=hidden_states,
            )
        w = self.core.w
        output = (
            w["draft_markov_output"]
            if vocab_slice is None
            else w["draft_markov_output"][vocab_slice]
        )
        if tp_exchange is not None:
            col_base = tp_exchange.tp_rank * base_logits.shape[-1]
            refined = torch.empty(base_logits.shape, dtype=torch.float32, device=base_logits.device)
            rnn_markov_chain_tokens(
                base_logits,
                first_prev_tokens,
                hidden_states,
                w["draft_markov_embedding"],
                w["draft_joint"],
                w["draft_joint_bias"],
                output,
                col_base,
                tp_exchange,
                softcap=None,
                biased_out=refined,
                need_final_tokens=False,
                linear_fn=_cublas_linear,
                gate_fn=triton_markov_gate,
            )
            return refined
        previous = first_prev_tokens.long()
        state = None
        refined = []
        for i in range(base_logits.shape[1]):
            emb_w = w["draft_markov_embedding"]
            valid = (previous >= 0) & (previous < emb_w.shape[0])
            emb = torch.nn.functional.embedding(previous.clamp(0, emb_w.shape[0] - 1), emb_w)
            emb = emb.masked_fill(~valid.unsqueeze(-1), 0)
            if state is None:
                state = torch.zeros_like(emb)
            joint = cublas_mm(
                torch.cat((state, emb, hidden_states[:, i]), dim=-1),
                w["draft_joint"].t(),
                w["draft_joint_bias"],
                None,
            )
            state, emitted = triton_markov_gate(joint, state)
            bias = cublas_mm(emitted, output.t(), None, None)
            logits = base_logits[:, i] + bias
            refined.append(logits)
            previous = logits.argmax(dim=-1) if argmax_fn is None else argmax_fn(logits)
        return torch.stack(refined, dim=1)


class Sm103DepDraftModel(_Sm103DraftCommon):
    """SM103 DEP BF16 DSpark backbone, single-launch softcap logits, and fused Markov head."""

    def logits_processor(self, hidden, lm_head, attn_metadata, gather):
        logits = self._shell.logits_processor(hidden, lm_head, attn_metadata, gather)
        return tanh_softcap(logits, self._shell.softcap)

    def apply_markov_chain_logits(
        self,
        base_logits,
        first_prev_tokens,
        *,
        argmax_fn=None,
        vocab_slice=None,
        hidden_states,
    ):
        if not base_logits.is_cuda:
            del argmax_fn
            assert vocab_slice is None, vocab_slice
            return super().apply_markov_chain_logits(
                base_logits,
                first_prev_tokens,
                hidden_states=hidden_states,
            )
        del argmax_fn
        assert vocab_slice is None, vocab_slice
        w = self.core.w
        output = w["draft_markov_output"]
        previous = first_prev_tokens.long()
        state = None
        refined = torch.empty_like(base_logits)
        for i in range(base_logits.shape[1]):
            joint = cublas_mm(
                triton_markov_input(
                    previous, w["draft_markov_embedding"], state, hidden_states[:, i]
                ),
                w["draft_joint"].t(),
                w["draft_joint_bias"],
                None,
            )
            state, emitted = triton_markov_gate(joint, state)
            bias = cublas_mm(emitted, output.t(), None, None)
            previous = triton_markov_logits(base_logits[:, i], bias, refined[:, i])
        return refined

    def apply_markov_chain_greedy(
        self,
        base_logits,
        first_prev_tokens,
        *,
        hidden_states,
    ):
        """Return greedy Markov draft tokens ``[num_gens, K]`` without full-vocab logit copy."""
        if not base_logits.is_cuda:
            logits = self.apply_markov_chain_logits(
                base_logits, first_prev_tokens, hidden_states=hidden_states
            )
            return logits.argmax(dim=-1)
        w = self.core.w
        output = w["draft_markov_output"]
        previous = first_prev_tokens.long()
        state = None
        steps = []
        for i in range(base_logits.shape[1]):
            joint = cublas_mm(
                triton_markov_input(
                    previous, w["draft_markov_embedding"], state, hidden_states[:, i]
                ),
                w["draft_joint"].t(),
                w["draft_joint_bias"],
                None,
            )
            state, emitted = triton_markov_gate(joint, state)
            bias = cublas_mm(emitted, output.t(), None, None)
            previous = triton_markov_logits(base_logits[:, i], bias, None)
            steps.append(previous)
        return torch.stack(steps, dim=1)
