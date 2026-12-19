# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-model MTP drafter of the Qwen3.6-27B-FP8 / sm_120 / tp4 target.

The checkpoint's ``mtp.*`` tensors are one gated full-attention decoder layer with a dense MLP in
front of which sits a projection of ``[norm(embed(ids)), norm(hidden)]`` (``fc``). With MTP-3 the
stock one-model worker (`speculative.get_spec_worker`, MTP-Eagle) runs that single layer three
times per step, feeding each pass the previous pass's hidden state and sampled token.

What this module gives the target (`modeling.py` attaches it in a few lines, see "Integration")::

    Qwen3527BMtpLayer      the drafter layer; the class the stock drafter (`MTPForCausalLM`) builds
                           through the target's ``mtp_layer_cls``: ``cls(model_config, layer_idx,
                           aux_stream_dict)``, then ``attach(host)`` once the weights are loaded
    Qwen3527BMtpHead       its ``shared_head``: last-token rows through this rank's LM-head shard
    MtpEmbedTokens         the ``embed_tokens`` the drafter hands the layer (reads the target's table)
    MtpHostServices        what the layer takes from the target: weights, geometry, the attention
                           metadata builder, the KV pool row of the draft layer, the TP reduction
    build_attention_step   the default ``MtpHostServices.attention_step`` (reads ``AttentionMetadata``)
    install_reduced_draft_head   hands the built reduced-vocabulary head to the worker

Per pass (``mtp.*`` names are the per-rank tensors of ``weights.py``)::

    e = allreduce(embed_shard(ids))                                # vocab-sharded table
    e = gemma_norm(e, pre_fc_norm_embedding);  h = gemma_norm(hidden, pre_fc_norm_hidden)
    x = allreduce(concat(e, h)[:, rank chunk] @ fc_shard.T)        # row-parallel fc, bf16
    x, r = gemma_add_rmsnorm(x, 0, input_layernorm)                # r = x
    x = allreduce(o_proj(sigmoid(gate) * attention(qkv_norm_rope(qkv_proj(x)))))
    x, r = gemma_add_rmsnorm(x, r, post_attention_layernorm)
    x = allreduce(down(silu_mul(gate_up(x))))
    x, r = gemma_add_rmsnorm(x, r, mtp.norm)                       # the shared head's norm
    return x

Layer arithmetic is the target layer's (same ops, same FP8 GEMM, same all-reduce), so a drafter
pass is numerically one more layer of the target. The fc weight is replicated by the loader; the
layer slices this rank's ``2 * hidden / tp`` columns once in ``attach`` (the replicated tensor is
popped from the host's dict).

Integration (target side)::

    # core (``Qwen3527BTp4ModelingV2``)
    @property
    def mtp_layer_cls(self):
        return Qwen3527BMtpLayer  # read by MTPForCausalLM


    aux_stream_dict = {}  # MTPForCausalLM passes it on
    embed_tokens = MtpEmbedTokens(
        lambda: self.w["embed_tokens.weight"], rank * vocab // tp, self._allreduce
    )
    # in post_load_weights, after load_weights and ``build_runtime``:
    services = MtpHostServices(
        weights=self.w,
        eps=self.eps,
        tp_size=tp,
        tp_rank=rank,
        heads_q=self.heads_q,
        heads_kv=self.heads_kv,
        head_dim=self.head_dim,
        rotary_dim=self.rotary_dim,
        mrope_section=self.mrope_section,
        cos_sin=self._cos_sin,
        fp8=self._fp8,
        allreduce=self._allreduce,
        attention_step=make_attention_step_builder(self._spec_params),
        pool_row=lambda md: md.kv_cache_manager.layer_offsets[self.num_layers],
    )
    for layer in draft_model.mtp_layers:
        layer.attach(services)
    install_reduced_draft_head(
        spec_worker, self.runtime.draft_head
    )  # None when the reduced head is off

The shell must be a ``SpecDecOneEngineForCausalLM`` (it builds the drafter and the worker); the
drafter's ``lm_head`` is the shell's and is never called: the head reads ``weights["lm_head.weight"]``
for this rank's vocabulary shard, the layout the worker's greedy sampler expects (TP argmax gather).

Needs from the engine: ``num_nextn_predict_layers == 1`` (one layer repeated ``max_draft_len`` times),
the draft layer present in the hybrid KV cache manager at ``layer_offsets[num_layers]`` (the layer
index the drafter assigns), and ``AttentionBatch.spec`` set (``make_spec_decode_params``) so the
verify pass's ``draft_len + 1`` rows per sequence run the XQA multi-token kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm.logger import logger

from .head.reduced_draft_head import ReducedVocabDraftHead
from .ops.activation.fused_sigmoid_mul_inplace import fused_sigmoid_mul_inplace
from .ops.activation.silu_mul import silu_mul
from .ops.attention.attention_bf16 import AttentionBatch, SpecDecodeParams, attention_bf16
from .ops.attention.qkv_gemma_rmsnorm_rope_gate import qkv_gemma_rmsnorm_rope_gate
from .ops.embedding.masked_embedding_gather import masked_embedding_gather
from .ops.norm.gemma_add_rmsnorm import gemma_add_rmsnorm

_P = "mtp.layers.0"


@dataclass
class AttentionStep:
    """What ``attention_bf16`` needs of one pass: the batch metadata and its row split."""

    batch: AttentionBatch
    num_contexts: int
    num_ctx_tokens: int
    rows_per_gen_seq: int


def build_attention_step(md, spec: Optional[SpecDecodeParams]) -> AttentionStep:
    """The pass's attention inputs from the engine's ``AttentionMetadata`` (the worker mutates it
    between passes: pass 0 carries the target's rows, later passes one row per sequence)."""
    rows = md.num_tokens
    num_gen = md.num_seqs - md.num_contexts
    return AttentionStep(
        batch=AttentionBatch(
            kv_lens=md.kv_lens_cuda_runtime,
            host_kv_lens=md.kv_lens_runtime,
            host_total_kv_lens=md.host_total_kv_lens,
            context_lengths=md.prompt_lens_cuda_runtime,
            host_context_lengths=md.prompt_lens_cpu_runtime,
            request_types=md.host_request_types,
            block_offsets=md.kv_cache_block_offsets,
            pool_pointers=md.host_kv_cache_pool_pointers,
            pool_mapping=md.host_kv_cache_pool_mapping,
            workspace=md.effective_workspace,
            max_num_requests=md.max_num_requests,
            max_seq_len=md.max_seq_len,
            tokens_per_block=md.tokens_per_block,
            spec=spec,
        ),
        num_contexts=md.num_contexts,
        num_ctx_tokens=md.num_ctx_tokens,
        rows_per_gen_seq=(rows - md.num_ctx_tokens) // max(num_gen, 1),
    )


def make_attention_step_builder(spec: Optional[SpecDecodeParams]) -> Callable[[Any], AttentionStep]:
    """``MtpHostServices.attention_step`` for the engine's metadata, with the engine-lifetime
    ``make_spec_decode_params`` object."""
    return lambda md: build_attention_step(md, spec)


@dataclass
class MtpHostServices:
    """What the drafter layer takes from the target; all of it exists once the weights are loaded.

    ``weights``: the per-rank dict of ``weights.py`` (``mtp.*``, ``embed_tokens.weight`` (the vocab shard),
    ``lm_head.weight``). ``fp8(x, name)``: the target's FP8 GEMM of ``name.weight`` /
    ``name.weight_scale``. ``allreduce(x)``: the TP sum. ``attention_step(md)``: see
    ``build_attention_step``. ``pool_row(md)``: the draft layer's row in the KV pool mapping.
    """

    weights: Dict[str, torch.Tensor]
    eps: float
    tp_size: int
    tp_rank: int
    heads_q: int
    heads_kv: int
    head_dim: int
    rotary_dim: int
    mrope_section: Tuple[int, int, int]
    cos_sin: torch.Tensor
    fp8: Callable[[torch.Tensor, str], torch.Tensor]
    allreduce: Callable[[torch.Tensor], torch.Tensor]
    attention_step: Callable[[Any], AttentionStep]
    pool_row: Callable[[Any], int]


class MtpEmbedTokens(nn.Module):
    """The ``embed_tokens`` of the target and of its drafters: a lookup in this rank's vocab shard of
    the table (ids outside the shard read as zero rows), then the TP sum, which gives every rank the
    full embedding. ``table()`` is read at call time, so a weight reload applies. ``vocab_start`` is
    the first token id of the shard; ``allreduce`` is the target's TP sum of a 2-D bf16 tensor."""

    def __init__(
        self,
        table: Callable[[], torch.Tensor],
        vocab_start: int,
        allreduce: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        super().__init__()
        self._table = table
        self._vocab_start = vocab_start
        self._allreduce = allreduce

    @property
    def weight(self) -> Optional[torch.Tensor]:
        return self._table()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        rows = masked_embedding_gather(input_ids.reshape(-1), self._table(), self._vocab_start)
        return self._allreduce(rows).reshape(*input_ids.shape, rows.shape[-1])


class Qwen3527BMtpHead(nn.Module):
    """The drafter's ``shared_head``: the layer applied ``mtp.norm`` already, so this takes the last
    row of every request (unless ``return_context_logits``) through this rank's LM-head shard and
    returns the shard's logits ``[rows, vocab / tp]``, which the worker's TP greedy sampler reduces.

    Not declared a plain projection (``plain_lm_head_projection``): the reduced-vocabulary head
    reaches the worker through ``install_reduced_draft_head``, and the fused BF16 head wraps the
    stock ``LMHead``, which this target does not have.
    """

    plain_lm_head_projection = False

    def __init__(self) -> None:
        super().__init__()
        self._host: Optional[MtpHostServices] = None

    def attach(self, host: MtpHostServices) -> None:
        self._host = host

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: Optional[nn.Module],
        attn_metadata,
        return_context_logits: bool = False,
    ) -> torch.Tensor:
        del lm_head  # the shell's head gathers the vocabulary; the sampler wants this rank's shard
        assert self._host is not None, "attach(host) before the head runs"
        if not return_context_logits:
            if attn_metadata is not None:
                last = torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
                hidden_states = hidden_states[last]
            else:
                hidden_states = hidden_states[-1].unsqueeze(0)
        return F.linear(hidden_states, self._host.weights["lm_head.weight"])


class Qwen3527BMtpLayer(nn.Module):
    """The MTP layer (see the module docstring). Holds no parameters: the weights stay in the
    target's dict, so the drafter adds no storage and a reload applies."""

    #: The stock drafter reads these class attributes of its layer class.
    uses_shared_lm_head = True

    @staticmethod
    def takes_kept_rows(model_config) -> bool:
        return False

    @staticmethod
    def promotes_target_state_beside(model_config) -> bool:
        return False

    def __init__(self, model_config, layer_idx: int, aux_stream_dict: Any = None) -> None:
        super().__init__()
        cfg = model_config.pretrained_config
        n_layers = int(cfg.num_hidden_layers)
        nextn = int(
            getattr(cfg, "num_nextn_predict_layers", None)
            or getattr(cfg, "mtp_num_hidden_layers", 0)
        )
        if nextn != 1:
            raise ValueError(f"the drafter repeats one MTP layer; the checkpoint has {nextn}")
        if layer_idx != n_layers:
            raise ValueError(
                f"the MTP layer's index is num_hidden_layers ({n_layers}), got {layer_idx}"
            )
        self.model_config = model_config
        self.layer_idx = layer_idx
        self.shared_head = Qwen3527BMtpHead()
        self._host: Optional[MtpHostServices] = None
        self._fc: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------ setup ---

    def attach(self, host: MtpHostServices) -> None:
        """Once, collectively, after the weights are loaded (before CUDA-graph capture): bind the
        target's services and cut this rank's columns of ``fc``."""
        w = host.weights
        hidden = w["embed_tokens.weight"].shape[1]
        fc = w["mtp.fc.weight"]
        if fc.shape == (hidden, 2 * hidden):
            cols = 2 * hidden // host.tp_size
            assert cols * host.tp_size == 2 * hidden
            shard = fc[:, host.tp_rank * cols : (host.tp_rank + 1) * cols].contiguous()
            w["mtp.fc.weight"] = shard
            fc = shard
        elif fc.shape != (hidden, 2 * hidden // host.tp_size):
            raise ValueError(f"mtp.fc.weight has shape {tuple(fc.shape)}")
        self._fc = fc
        self._host = host
        self.shared_head.attach(host)

    # ---------------------------------------------------------------- forward ---

    def _passes(self, input_ids, positions, hidden_states, md):
        """One drafter pass as a generator: yields each partial sum that needs the TP reduction and
        receives the reduced tensor; returns the normed hidden state. (`forward` drives it with the
        host's all-reduce; tests drive several ranks in lockstep.)"""
        host = self._host
        assert host is not None and self._fc is not None, "attach(host) before the layer runs"
        w, eps = host.weights, host.eps
        step = host.attention_step(md)

        table = w["embed_tokens.weight"]
        emb = yield masked_embedding_gather(input_ids, table, host.tp_rank * table.shape[0])
        zero = torch.zeros_like(emb)
        emb, _ = gemma_add_rmsnorm(emb, zero, w["mtp.pre_fc_norm_embedding.weight"], eps, False)
        hid = hidden_states.clone()
        hid, _ = gemma_add_rmsnorm(
            hid, torch.zeros_like(hid), w["mtp.pre_fc_norm_hidden.weight"], eps, False
        )
        cat = torch.cat([emb, hid], dim=-1)
        cols = cat.shape[1] // host.tp_size
        x = yield F.linear(cat[:, host.tp_rank * cols : (host.tp_rank + 1) * cols], self._fc)

        residual = torch.zeros_like(x)
        x, residual = gemma_add_rmsnorm(x, residual, w[f"{_P}.input_layernorm.weight"], eps, False)

        # Gated full attention (the target's full-attention layer).
        p = f"{_P}.self_attn"
        qkv = host.fp8(x, f"{p}.qkv_proj")
        qkv, gate = qkv_gemma_rmsnorm_rope_gate(
            qkv,
            w[f"{p}.q_norm.weight"],
            w[f"{p}.k_norm.weight"],
            host.cos_sin,
            positions,
            eps,
            host.heads_q,
            host.heads_kv,
            host.head_dim,
            host.rotary_dim,
            host.mrope_section,
        )
        attn = torch.empty(
            [x.shape[0], host.heads_q * host.head_dim], dtype=x.dtype, device=x.device
        )
        attention_bf16(
            qkv,
            attn,
            step.batch,
            layer_idx=host.pool_row(md),
            num_contexts=step.num_contexts,
            num_ctx_tokens=step.num_ctx_tokens,
            predicted_tokens_per_seq=max(step.rows_per_gen_seq, 1),
            num_heads=host.heads_q,
            num_kv_heads=host.heads_kv,
            head_size=host.head_dim,
        )
        fused_sigmoid_mul_inplace(attn, gate)
        x = yield host.fp8(attn, f"{p}.o_proj")

        x, residual = gemma_add_rmsnorm(
            x, residual, w[f"{_P}.post_attention_layernorm.weight"], eps, False
        )
        m = f"{_P}.mlp"
        x = yield host.fp8(silu_mul(host.fp8(x, f"{m}.gate_up")), f"{m}.down")
        x, residual = gemma_add_rmsnorm(x, residual, w["mtp.norm.weight"], eps, False)
        return x

    @staticmethod
    def _positions(position_ids: torch.Tensor) -> torch.Tensor:
        """mRoPE ids ``[3, T]``: the target's ``[3, 1, T]`` layout as is; plain ``[T]`` / ``[1, T]``
        ids (text only: all three sections equal) expanded."""
        if position_ids.dim() == 3 or (position_ids.dim() == 2 and position_ids.shape[0] == 3):
            return position_ids.reshape(3, -1)
        return position_ids.reshape(1, -1).expand(3, -1).contiguous()

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        embed_tokens: Optional[nn.Module],
        attn_metadata,
        all_rank_num_tokens=None,
        spec_metadata=None,
        kv_lens_increment: int = 0,
        **kwargs,
    ) -> torch.Tensor:
        """One drafter pass over the worker's rows. ``kv_lens_increment``: the draft loop's deferred
        ``attn_metadata.kv_lens_cuda[:n] += 1``, applied before anything reads the lengths.
        ``embed_tokens``, ``all_rank_num_tokens`` and the other loop kwargs (attention DP, row
        picking) are not used: this target has no attention DP and runs every row."""
        del embed_tokens, all_rank_num_tokens, kwargs
        if kv_lens_increment:
            attn_metadata.kv_lens_cuda[:kv_lens_increment] += 1
        gen = self._passes(input_ids, self._positions(position_ids), hidden_states, attn_metadata)
        out = _drive(gen, self._host.allreduce)
        if spec_metadata is not None:
            spec_metadata.maybe_capture_hidden_states(0, out, None)
        return out


def _drive(gen, reduce: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """Run a pass generator, reducing each yielded partial sum with ``reduce``."""
    try:
        partial = next(gen)
        while True:
            partial = gen.send(reduce(partial))
    except StopIteration as done:
        return done.value


class ReducedDraftHeadAdapter:
    """The worker's ``draft_head`` interface (``supports(rows)`` / ``sample(hidden, out)``) over the
    reduced-vocabulary head. The worker hands it the drafter's normed last rows and takes the
    greedy token ids (target vocabulary); the target still verifies the full vocabulary."""

    def __init__(self, head: ReducedVocabDraftHead, max_rows: int = 64) -> None:
        self._head = head
        self.max_rows = max_rows

    def supports(self, rows: int) -> bool:
        return 0 < rows <= self.max_rows

    def sample(
        self, hidden_states: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self._head.sample(hidden_states, out)


def install_reduced_draft_head(
    worker, head: Optional[ReducedVocabDraftHead], max_rows: int = 64
) -> None:
    """Set the worker's ``draft_head`` to the reduced head (no-op when the option is off). The
    worker takes it for greedy MTP-Eagle passes without guided decoding or advanced sampling and
    falls back to the shard logits otherwise."""
    if head is not None:
        worker.draft_head = ReducedDraftHeadAdapter(head, max_rows)
        if head.rank == 0:
            logger.info(
                f"reduced draft head installed on {type(worker).__name__}: {head.m} ids on rank 0, "
                f"up to {max_rows} rows (greedy MTP passes)"
            )
