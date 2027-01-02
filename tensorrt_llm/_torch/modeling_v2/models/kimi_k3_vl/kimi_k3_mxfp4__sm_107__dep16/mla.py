# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Kimi K3 MLA layer of this ModelCore (``K3GatedMLA``): 96 query heads per rank (attention DP), q_lora 1536,
kv_lora 512, a 64-wide rope slot that K3 leaves unrotated (``mla_use_nope``), nope / v 128, an output gate
``attn * sigmoid(x W_g^T)`` before ``o_proj``, and a BF16 latent cache of 576 elements per row in the KV cache
manager V2 (one dense pool per layer).

Every step starts with the fused ``[q_a 1536 | kv_a 512 | k_pe 64]`` projection. Then:

* Decode chain (generation-only steps of 1..64 rows with FGS on, :meth:`K3GatedMLA.k3_chain_begin`): the layer runs
  as one PDL chain of FGS slot edges, each kernel the report_valid / sentinel consumer of its inputs and an
  early-triggering producer of its output (``_ChainDecode``)::

    pre-attention mix --x_norm (2 readers)--> fused q_a | kv_a GEMM --qkv_a (3)--> q_a norm --q_a_norm--> q_b GEMM
                                         \\-> g_proj GEMM --g--> output gate          kv_a norm --kv_c--> latent append
    q_b --q (2)--> W_UK BMM --fused_q[..., :512]--> split-KV decode + reduction --attn_latent--> W_UV BMM --> gate
         \\-> latent append --fused_q[..., 512:], this step's cache rows--> split-KV decode
    output gate --gated--> o_proj --attn_o--> pre-MoE mix (mla.attn_o rows only, else a plain buffer)

  The step inputs of the decode (split-KV plan once per forward, the sentinel in this step's cache rows and in the
  partial LSE entries the reduction reads) run on the FGS reset stream beside the pre-attention mix; the chain joins
  that stream right before the latent append, the first writer of this step's cache rows.
* Other generation rows (FGS off, 65..128 rows, generation rows of a mixed step): the norms, q_b, the W_UK BMM beside
  the latent append on the auxiliary stream, the CuTe DSL MLA decode of the engine runner with this step's split-KV
  plan, the W_UV BMM, g_proj, the output gate and o_proj, each a plain launch.
* Context rows (no cached prefix): kv_b expands the latent into K nope and V by two BMMs, the context append writes
  the cache rows and K's rope columns, then the causal varlen CuTe DSL FMHA (vendored from FlashInfer).

The projections and BMMs run through ``ops/gemm/k3_cute_gemm``, which selects the FGS builds for slot operands.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import cutlass
import torch
from torch import nn

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLNVMlaDecodeBlackwellRunner
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm.mapping import Mapping

from ..common.multi_stream import maybe_execute_in_parallel
from ..ops.attention.cute_dsl_mla_decode import cute_dsl_mla_decode, workspace_bytes
from . import fgs
from .kernels.mla.mla_decode_fgs import LSE_PAD, LSE_TMA_SPLITS
from .ops.gemm.k3_cute_gemm import bmm, linear
from .ops.mla.mla_context_append import mla_context_append
from .ops.mla.mla_context_fmha import mla_context_fmha
from .ops.mla.mla_decode_fgs import mla_decode_fgs
from .ops.mla.mla_fill_lse_sentinel import mla_fill_lse_sentinel
from .ops.mla.mla_fill_rows_sentinel import mla_fill_rows_sentinel
from .ops.mla.mla_latent_append import mla_latent_append
from .ops.mla.mla_output_gate import mla_output_gate
from .ops.mla.mla_rmsnorm import mla_rmsnorm
from .ops.mla.mla_split_kv_plan import mla_split_kv_plan

#: The MLA shape the kernels of this layer are built for.
Q_LORA, KV_LORA, ROPE, NOPE, V_HEAD = 1536, 512, 64, 128, 128

X_NORM = "mla.x_norm"
QKV_A = "mla.qkv_a"
GATE = "mla.g"
Q_A_NORM = "mla.q_a_norm"
KV_C = "mla.kv_c"
Q = "mla.q"
FUSED_Q = "mla.fused_q"
ATTN_LATENT = "mla.attn_latent"
ATTN_OUT = "mla.attn_out"
GATED = "mla.gated"
ATTN_O = fgs.MLA_ATTN_O

# (edge, readers) in the launch order of the producers.
_EDGES = (
    (X_NORM, 2),
    (QKV_A, 3),
    (GATE, 1),
    (Q_A_NORM, 1),
    (KV_C, 1),
    (Q, 2),
    (FUSED_Q, 1),
    (ATTN_LATENT, 1),
    (ATTN_OUT, 1),
    (GATED, 1),
    (ATTN_O, 1),
)

# Up to this many rows g_proj launches after the reduction instead of right after the fused q_a | kv_a GEMM: at one
# row it is a multi-wave direct GEMM whose waves hold back every later launch of the attention path.
LATE_GPROJ_ROWS = 1
# Split-plan capacity (requests): the most the plan kernel serves.
_PLAN_CAPACITY = mla_split_kv_plan.MAX_REQUESTS

# Persistent buffers every MLA layer of a device shares, by (name, dtype, device). Layers run one after the other
# and the reduction of a layer is the last reader of the decode workspace before the next layer's split kernel.
_SHARED: Dict[tuple, torch.Tensor] = {}
# Keys of the shared buffers a CUDA graph captured: a larger buffer would free the memory the graph replays into.
_CAPTURED: set = set()


def _shared(name: str, numel: int, dtype: torch.dtype, device, zero: bool = False) -> torch.Tensor:
    key = (name, dtype, torch.device(device))
    buf = _SHARED.get(key)
    capturing = torch.cuda.is_current_stream_capturing()
    if buf is None or buf.numel() < numel:
        if capturing or key in _CAPTURED:
            raise RuntimeError(
                f"Kimi K3 MLA: the shared buffer {name!r} needs {numel} elements inside or after a CUDA graph "
                "capture; run the largest decode batch eagerly before the capture"
            )
        buf = (torch.zeros if zero else torch.empty)(numel, dtype=dtype, device=device)
        _SHARED[key] = buf
    if capturing:
        _CAPTURED.add(key)
    return buf[:numel]


def _aligned(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor``, or a contiguous copy when its pointer breaks the decode runner's 16-byte alignment."""
    if tensor.data_ptr() % 16 == 0:
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def _wave_clusters() -> int:
    runner = CuteDSLNVMlaDecodeBlackwellRunner
    return max(runner._get_max_active_blocks() // runner._CLUSTER_SHAPE_MNK[0], 1)


class _Weight(nn.Module):
    """One BF16 projection weight ``[out_features, in_features]`` (attention DP: never sharded)."""

    def __init__(self, out_features: int, in_features: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=dtype), requires_grad=False
        )

    def load_shard(self, weight: torch.Tensor, device: torch.device) -> torch.Tensor:
        """The whole checkpoint weight on ``device`` (attention DP keeps every head on every rank)."""
        return weight.to(device)


class _Norm(nn.Module):
    """An RMSNorm weight and its epsilon."""

    def __init__(self, width: int, eps: float, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=dtype), requires_grad=False)
        self.variance_epsilon = eps


class K3GatedMLA(nn.Module):
    """One Kimi K3 MLA layer (module docstring) under attention DP: every head on every rank, no output reduction.

    The decoder layer calls :meth:`k3_chain_begin` right before its pre-attention mix of a generation-only step; a
    returned lease is the x_norm slot the mix writes as an FGS producer, and the next :meth:`forward` runs the decode
    chain from that slot. Otherwise :meth:`forward` takes the normalized hidden states.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        rms_norm_eps: Optional[float] = None,
        dtype: Optional[torch.dtype] = None,
        layer_idx: int = 0,
        use_output_gate: bool = True,
        max_position_embeddings: int = 8192,
        model_config: ModelConfig,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
        mapping_with_cp: Optional[Mapping] = None,
    ) -> None:
        super().__init__()
        shape = (q_lora_rank, kv_lora_rank, qk_rope_head_dim, qk_nope_head_dim, v_head_dim)
        if shape != (Q_LORA, KV_LORA, ROPE, NOPE, V_HEAD):
            raise ValueError(
                f"Kimi K3 MLA (q_lora, kv_lora, rope, nope, v) = {shape}; the kernels serve "
                f"{(Q_LORA, KV_LORA, ROPE, NOPE, V_HEAD)}"
            )
        if not use_output_gate:
            raise ValueError("the Kimi K3 MLA kernels apply the output gate (mla_use_output_gate)")
        mapping = model_config.mapping
        if mapping_with_cp is not None or (mapping.tp_size > 1 and not mapping.enable_attention_dp):
            raise ValueError(
                "this Kimi K3 MLA runs attention DP: every head on every rank, no Helix"
            )
        if dtype not in (None, torch.bfloat16):
            raise ValueError(f"the Kimi K3 MLA projections are BF16, got {dtype}")
        dtype = torch.bfloat16
        if rms_norm_eps is None:
            rms_norm_eps = model_config.pretrained_config.rms_norm_eps
        # K3 leaves the rope slot unrotated, so no position table is built.
        del max_position_embeddings

        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self._attn_o: Optional[torch.Tensor] = None
        self.num_heads = num_heads
        self.num_heads_tp = num_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.softmax_scale = 1.0 / math.sqrt(self.qk_head_dim)

        heads = num_heads
        self.kv_a_proj_with_mqa = _Weight(
            q_lora_rank + kv_lora_rank + qk_rope_head_dim, hidden_size, dtype
        )
        self.q_a_layernorm = _Norm(q_lora_rank, rms_norm_eps, dtype)
        self.kv_a_layernorm = _Norm(kv_lora_rank, rms_norm_eps, dtype)
        self.q_b_proj = _Weight(heads * self.qk_head_dim, q_lora_rank, dtype)
        # Rows [all K nope | all V]; the loader also fills the absorption weights from it.
        self.kv_b_proj = _Weight(heads * (qk_nope_head_dim + v_head_dim), kv_lora_rank, dtype)
        self.k_b_proj_trans = nn.Parameter(
            torch.empty(heads, kv_lora_rank, qk_nope_head_dim, dtype=dtype), requires_grad=False
        )
        self.v_b_proj = nn.Parameter(
            torch.empty(heads, v_head_dim, kv_lora_rank, dtype=dtype), requires_grad=False
        )
        self.g_proj = _Weight(heads * v_head_dim, hidden_size, dtype)
        self.o_proj = _Weight(hidden_size, heads * v_head_dim, dtype)

        self.aux_stream = aux_stream_dict.get(AuxStreamType.Attention)
        self.ln_events = [torch.cuda.Event(), torch.cuda.Event()]
        # The decode chain armed by k3_chain_begin, run and cleared by the next forward.
        self._chain: Optional[_ChainDecode] = None

        window = fgs.span((fgs.MLA_CHAIN,))
        if window is not None:
            widths = {
                X_NORM: hidden_size,
                QKV_A: q_lora_rank + kv_lora_rank + qk_rope_head_dim,
                GATE: heads * v_head_dim,
                Q_A_NORM: q_lora_rank,
                KV_C: kv_lora_rank,
                Q: heads * self.qk_head_dim,
                FUSED_Q: heads * (kv_lora_rank + qk_rope_head_dim),
                ATTN_LATENT: heads * kv_lora_rank,
                ATTN_OUT: heads * v_head_dim,
                GATED: heads * v_head_dim,
                ATTN_O: hidden_size,
            }
            for name, _ in _EDGES:
                fgs.declare(name, widths[name], layer_idx, max_rows=window[1], min_rows=window[0])

    def k3_chain_begin(self, rows: int, attn_metadata: AttentionMetadata):
        """Arm this decode step's chain and return the x_norm slot lease the pre-attention mix writes, or None (the
        step runs :meth:`forward`'s stock path). Call right before the mix; no PDL launch that triggers early may
        come in between."""
        self._chain = None
        md = attn_metadata
        if (
            is_in_breakable_cuda_graph()
            or md.num_contexts != 0
            or md.num_generations != rows
            or md.num_tokens != rows
            or not fgs.on(fgs.MLA_CHAIN, rows)
        ):
            return None
        pool, pool_idx = self._layer_pool(md)
        decode = _ChainDecode.build(
            pool,
            md.kv_cache_block_offsets[pool_idx, :rows, 0, :],
            md.kv_lens_cuda_runtime[:rows].to(torch.int32),
            int(md.max_num_requests),
            self.num_heads,
        )
        if decode is None or not decode.acquire(rows):
            return None
        decode.launch_step_inputs()
        self._chain = decode
        return decode.leases[X_NORM]

    def forward(
        self,
        position_ids: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        """``o_proj`` of the gated attention output, ``[rows, hidden]``; ``position_ids`` is not read (no RoPE).
        After :meth:`k3_chain_begin` armed the chain, ``hidden_states`` is its x_norm slot and the output is the
        attn_o slot when ``mla.attn_o`` runs at these rows."""
        chain, self._chain = self._chain, None
        if chain is not None:
            return self._forward_chain(chain)
        return self._forward_stock(hidden_states, attn_metadata)

    def _forward_chain(self, chain: "_ChainDecode") -> torch.Tensor:
        leases = chain.leases
        x = chain.slot(X_NORM)
        rows = x.shape[0]
        heads, nope, kv_lora, q_lora = (
            self.num_heads,
            self.qk_nope_head_dim,
            self.kv_lora_rank,
            self.q_lora_rank,
        )

        qkv_a = chain.slot(QKV_A)
        linear(x, self.kv_a_proj_with_mqa.weight, qkv_a)
        g = chain.slot(GATE)
        late_gproj = rows <= LATE_GPROJ_ROWS
        if not late_gproj:
            linear(x, self.g_proj.weight, g)

        q_a_n = chain.slot(Q_A_NORM)
        kv_c = chain.slot(KV_C)
        norm = self.q_a_layernorm
        mla_rmsnorm(qkv_a[:, :q_lora], norm.weight, q_a_n, norm.variance_epsilon)
        fgs.consumed(leases[QKV_A])
        norm = self.kv_a_layernorm
        mla_rmsnorm(qkv_a[:, q_lora : q_lora + kv_lora], norm.weight, kv_c, norm.variance_epsilon)
        fgs.consumed(leases[QKV_A])

        q = chain.slot(Q).view(rows, heads, -1)
        linear(q_a_n, self.q_b_proj.weight, q.view(rows, -1))
        fused_q = chain.slot(FUSED_Q).view(rows, heads, -1)
        bmm(
            q[..., :nope].transpose(0, 1),
            self.k_b_proj_trans,
            fused_q[..., :kv_lora].transpose(0, 1),
        )
        torch.cuda.current_stream().wait_event(chain.prepared)
        mla_latent_append(
            q[..., nope:],
            kv_c,
            qkv_a[:, q_lora + kv_lora :],
            fused_q,
            chain.kv_pool,
            chain.page_rows,
            chain.kv_lens,
            True,
        )
        for name in (Q, KV_C, QKV_A):
            fgs.consumed(leases[name])

        latent = chain.slot(ATTN_LATENT)
        mla_decode_fgs(
            fused_q,
            latent,
            chain.kv_pool,
            chain.page_table,
            chain.kv_lens,
            chain.split_workspace,
            chain.lse,
            chain.split_kv,
            chain.plan,
            self.softmax_scale,
        )
        fgs.consumed(leases[FUSED_Q])
        if late_gproj:
            linear(x, self.g_proj.weight, g)
        attn_out = chain.slot(ATTN_OUT)
        bmm(
            latent.view(rows, heads, kv_lora).transpose(0, 1),
            self.v_b_proj,
            attn_out.view(rows, heads, self.v_head_dim).transpose(0, 1),
        )

        gated = chain.slot(GATED)
        mla_output_gate(attn_out, g, gated, True)
        fgs.consumed(leases[ATTN_OUT])
        fgs.consumed(leases[GATE])
        o = chain.slot(ATTN_O) if ATTN_O in leases else self._attn_o_rows(rows, gated)
        linear(gated, self.o_proj.weight, o)
        return o

    def _attn_o_rows(self, rows: int, like: torch.Tensor) -> torch.Tensor:
        """o_proj's output for rows above the ``mla.attn_o`` window. o_proj reads the gated slot without a grid
        wait, so it writes this layer's own buffer, never an allocator block an earlier kernel may still read."""
        if self._attn_o is None or self._attn_o.shape[0] < rows:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Kimi K3 MLA: run one eager decode forward before the CUDA graph capture"
                )
            self._attn_o = like.new_empty(max(rows, fgs.MLA_MAX_ROWS), self.hidden_size)
        return self._attn_o[:rows]

    def _forward_stock(self, hidden_states: torch.Tensor, md: AttentionMetadata) -> torch.Tensor:
        num_tokens = md.num_tokens
        num_ctx_tokens = md.num_ctx_tokens
        x = hidden_states[:num_tokens]
        qkv_a = linear(x, self.kv_a_proj_with_mqa.weight)
        q_a, compressed_kv, k_pe = qkv_a.split(
            [self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim], -1
        )
        q_norm, kv_norm = self.q_a_layernorm, self.kv_a_layernorm
        q_a, kv_c = maybe_execute_in_parallel(
            lambda: flashinfer_rmsnorm(q_a, q_norm.weight, q_norm.variance_epsilon),
            lambda: flashinfer_rmsnorm(compressed_kv, kv_norm.weight, kv_norm.variance_epsilon),
            self.ln_events[0],
            self.ln_events[1],
            self.aux_stream,
        )
        q = linear(q_a, self.q_b_proj.weight)

        attn = x.new_empty(hidden_states.shape[0], self.num_heads * self.v_head_dim)
        if md.num_contexts > 0:
            self._context(
                q[:num_ctx_tokens],
                kv_c[:num_ctx_tokens],
                k_pe[:num_ctx_tokens],
                md,
                attn[:num_ctx_tokens],
            )
        if md.num_generations > 0:
            self._generation(
                q[num_ctx_tokens:],
                kv_c[num_ctx_tokens:],
                k_pe[num_ctx_tokens:],
                md,
                attn[num_ctx_tokens:num_tokens],
            )
        if attn.shape[0] > num_tokens:
            # Padding rows of a padded step stay finite through the gate, o_proj and the MoE router.
            attn[num_tokens:].zero_()

        g = linear(hidden_states, self.g_proj.weight)
        gated = mla_output_gate(attn, g, None, False)
        return linear(gated, self.o_proj.weight)

    def _context(
        self,
        q: torch.Tensor,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        md: AttentionMetadata,
        out: torch.Tensor,
    ) -> None:
        """Fresh-prefill attention of the context requests into ``out`` ``[ctx tokens, H * v]``."""
        num_contexts = md.num_contexts
        new_lens = md.seq_lens[:num_contexts]
        if bool((md.kv_lens_runtime[:num_contexts] != new_lens).any()):
            raise NotImplementedError(
                f"Kimi K3 MLA layer {self.layer_idx}: a context request has cached tokens (chunked prefill or a "
                "reused prefix); this ModelCore runs fresh prefill only"
            )
        tokens = q.shape[0]
        heads, nope, rope, v, kv = (
            self.num_heads,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.kv_lora_rank,
        )
        w = self.kv_b_proj.weight
        w_k = w[: heads * nope].view(heads, nope, kv)
        w_v = w[heads * nope :].view(heads, v, kv)
        ckv = kv_c.unsqueeze(0).expand(heads, tokens, kv)
        k = q.new_empty(tokens, heads, nope + rope)
        bmm(ckv, w_k, k[..., :nope].transpose(0, 1))
        value = q.new_empty(tokens, heads, v)
        bmm(ckv, w_v, value.transpose(0, 1))

        pool, pool_idx = self._layer_pool(md)
        cu_seqlens = md.mla_prepare_ctx_cu_seqlens()
        max_seqlen = int(new_lens.max())
        mla_context_append(
            kv_c,
            k_pe,
            k,
            pool,
            md.kv_cache_block_offsets[pool_idx, :num_contexts, 0, :],
            md.kv_lens_cuda_runtime[:num_contexts],
            cu_seqlens,
            max_seqlen,
        )
        mla_context_fmha(
            q.view(tokens, heads, nope + rope),
            k,
            value,
            out.view(tokens, heads, v),
            cu_seqlens,
            max_seqlen,
            self.softmax_scale,
        )

    def _generation(
        self,
        q: torch.Tensor,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        md: AttentionMetadata,
        out: torch.Tensor,
    ) -> None:
        """Absorbed decode of the generation requests into ``out`` ``[gen tokens, H * v]``."""
        tokens = q.shape[0]
        num_contexts, batch = md.num_contexts, md.num_generations
        seq_len_q = tokens // batch
        heads, nope, rope, kv = (
            self.num_heads,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.kv_lora_rank,
        )
        q = q.view(tokens, heads, nope + rope)
        pool, pool_idx = self._layer_pool(md)
        page_rows = _aligned(
            md.kv_cache_block_offsets[pool_idx, num_contexts : num_contexts + batch, 0, :]
        )
        kv_lens = _aligned(
            md.kv_lens_cuda_runtime[num_contexts : num_contexts + batch].to(torch.int32)
        )
        fused_q = q.new_empty(tokens, heads, kv + rope)
        maybe_execute_in_parallel(
            lambda: bmm(
                q[..., :nope].transpose(0, 1),
                self.k_b_proj_trans,
                fused_q[..., :kv].transpose(0, 1),
            ),
            lambda: mla_latent_append(
                q[..., nope:], kv_c, k_pe, fused_q, pool, page_rows, kv_lens, False
            ),
            self.ln_events[0],
            self.ln_events[1],
            self.aux_stream,
        )
        plan = _metadata_split_plan(md, kv_lens, batch, seq_len_q, heads)
        workspace = _decode_workspace(md, heads, seq_len_q, kv)
        latent = q.new_empty(tokens, heads * kv)
        cute_dsl_mla_decode(
            fused_q,
            latent,
            pool,
            page_rows.transpose(0, 1),
            kv_lens,
            workspace,
            heads,
            seq_len_q,
            pool.shape[2],
            kv,
            rope,
            self.softmax_scale,
            int(md.max_num_requests),
            plan,
        )
        bmm(
            latent.view(tokens, heads, kv).transpose(0, 1),
            self.v_b_proj,
            out.view(tokens, heads, self.v_head_dim).transpose(0, 1),
        )

    def _layer_pool(self, md: AttentionMetadata) -> Tuple[torch.Tensor, int]:
        """This layer's dense latent pool and its pool index in ``kv_cache_block_offsets``."""
        manager = md.kv_cache_manager
        local = manager.layer_offsets[self.layer_idx]
        if getattr(manager, "_use_per_layer_page_tables", False):
            offset = int(manager.impl.get_page_index_converter(local, Role.KEY).layer_offset)
            if offset:
                raise NotImplementedError(
                    f"Kimi K3 MLA layer {self.layer_idx}: per-layer page tables with layer offset {offset}; the "
                    "kernels address this layer's pool with the block offsets as they are"
                )
        return manager.get_buffers(self.layer_idx), int(md.host_kv_cache_pool_mapping[local, 0])


def _metadata_split_plan(
    md: AttentionMetadata, kv_lens: torch.Tensor, batch: int, seq_len_q: int, heads: int
) -> Optional[torch.Tensor]:
    """This step's split-KV plan of the stock decode, planned by the step's first MLA layer and read by the others
    (the engine metadata keeps the buffer and its key, and drops the key when the KV lengths change). None (the
    tactic's uniform split) when it cannot be planned here."""
    if not 0 < batch <= _PLAN_CAPACITY:
        return None
    plan = md._cute_dsl_mla_split_plan
    capacity = max(int(md.max_num_requests), batch)
    if plan is None or plan.numel() < batch or plan.device != kv_lens.device:
        if torch.cuda.is_current_stream_capturing():
            return None
        plan = torch.empty(capacity, dtype=torch.int32, device=kv_lens.device)
        md._cute_dsl_mla_split_plan = plan
    rows = CuteDSLNVMlaDecodeBlackwellRunner.get_num_q_tiles(heads, seq_len_q)
    waves = _wave_clusters()
    key = (batch, rows, waves, kv_lens.data_ptr(), plan.data_ptr())
    if md._cute_dsl_mla_split_plan_key != key:
        mla_split_kv_plan(kv_lens, plan, batch, rows, waves)
        md._cute_dsl_mla_split_plan_key = key
    return plan[:batch]


def _decode_workspace(
    md: AttentionMetadata, heads: int, seq_len_q: int, kv_lora: int
) -> torch.Tensor:
    """The front of the attention workspace that the stock decode owns, grown outside a capture."""
    workspace = md.effective_workspace
    need = workspace_bytes(heads, seq_len_q, kv_lora, int(md.max_num_requests))
    numel = math.ceil(need / workspace.element_size())
    if workspace.numel() < numel:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Kimi K3 MLA: the attention workspace is smaller than the CuTe DSL decode needs inside a CUDA "
                "graph capture"
            )
        workspace.resize_((numel,))
    return workspace[:numel]


class _ChainDecode:
    """One MLA layer's slots and decode-step inputs, from :meth:`K3GatedMLA.k3_chain_begin` to its forward.

    The split-KV decode runs as the stock runner's default tactic with the chain's FGS roles; its workspace is the
    runner's layout with each partial LSE entry padded to ``LSE_PAD`` words (the reduction's TMA flag load)."""

    def __init__(
        self,
        kv_pool: torch.Tensor,
        page_rows: torch.Tensor,
        kv_lens: torch.Tensor,
        max_requests: int,
        heads: int,
    ) -> None:
        self.kv_pool, self.page_rows, self.kv_lens, self.heads = kv_pool, page_rows, kv_lens, heads
        # The kernels read the block offsets as the page table: the V2 pool is one dense pool per layer.
        self.page_table = page_rows.transpose(0, 1)
        batch = page_rows.shape[0]
        runner = CuteDSLNVMlaDecodeBlackwellRunner(
            cutlass.BFloat16, heads, 1, kv_pool.shape[2], max_requests
        )
        max_batch = max(batch, max_requests)
        lse_off, lse_size, split_off, split_size, _ = runner.get_workspace_layout(
            heads, 1, KV_LORA, max_batch, cutlass.Float32
        )
        split_size = -(-(split_size * (KV_LORA + LSE_PAD) // (KV_LORA + 1)) // 256) * 256
        ws = _shared(
            "mla_decode_workspace", split_off + split_size, torch.uint8, kv_pool.device, zero=True
        )
        lse = ws[lse_off : lse_off + lse_size].view(torch.float32).view(max_batch, 1, heads)
        self.lse = lse[:batch].permute(2, 1, 0)
        split_kv = runner.default_tactic(batch)[2]
        self.q_tiles = runner.get_num_q_tiles(heads, 1)
        split_rows = split_size // (runner._MMA_TILE_M * (KV_LORA + LSE_PAD) * 4)
        fitting = split_rows // (batch * self.q_tiles)
        use_workspace = split_kv > 1 and fitting >= 1
        self.split_kv = min(max(1, min(split_kv, fitting)), LSE_TMA_SPLITS)
        self.split_workspace = ws[split_off : split_off + split_size] if use_workspace else None
        self.plan_buf = (
            _shared("mla_split_plan", _PLAN_CAPACITY, torch.int32, kv_pool.device)[:batch]
            if use_workspace
            else None
        )
        self.plan: Optional[torch.Tensor] = None
        self.leases: Dict[str, object] = {}
        self.prepared: Optional[torch.cuda.Event] = None

    @classmethod
    def build(
        cls, kv_pool, page_rows, kv_lens, max_requests: int, heads: int
    ) -> Optional["_ChainDecode"]:
        if (
            kv_pool.dim() != 5
            or kv_pool.shape[1] != 1
            or kv_pool.shape[3] != 1
            or kv_pool.shape[-1] < KV_LORA + ROPE
            or kv_pool.dtype != torch.bfloat16
            or page_rows.dtype != torch.int32
            or kv_lens.shape[0] != page_rows.shape[0]
            or page_rows.shape[0] > _PLAN_CAPACITY
        ):
            return None
        return cls(kv_pool, page_rows, kv_lens, max_requests, heads)

    def acquire(self, rows: int) -> bool:
        """Acquire every slot of the layer's chain, or none."""
        window = (fgs.MLA_MIN_ROWS, fgs.MLA_MAX_ROWS)
        for name, readers in _EDGES:
            if name == ATTN_O and not fgs.slot_allowed(ATTN_O, rows):
                continue
            lease = fgs.acquire(name, rows, readers=readers, window=window)
            if lease is None:
                for held in self.leases.values():
                    fgs.release(held)
                self.leases = {}
                return False
            self.leases[name] = lease
        return True

    def slot(self, name: str) -> torch.Tensor:
        return self.leases[name].tensor

    def launch_step_inputs(self) -> None:
        """On the FGS reset stream: the split plan (once per forward), the sentinel in this step's cache rows and in
        the partial LSE entries the reduction reads. The reset stream forks where the pre-attention mix launches,
        behind the previous MLA layer's reduction, the last reader of the shared workspace and plan."""
        side = fgs.reset_stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            if self.split_workspace is not None:
                self.plan = self._split_plan()
            mla_fill_rows_sentinel(self.kv_pool, self.page_table, self.kv_lens, 1)
            if self.split_workspace is not None:
                mla_fill_lse_sentinel(
                    self.split_workspace,
                    self.heads,
                    self.q_tiles,
                    self.kv_lens,
                    self.split_kv,
                    self.plan,
                )
        self.prepared = torch.cuda.Event()
        self.prepared.record(side)

    def _split_plan(self) -> torch.Tensor:
        batch = self.plan_buf.shape[0]
        step = fgs.step_cache()
        key = ("mla_split_plan", self.kv_lens.data_ptr(), batch)
        plan = step.get(key)
        if plan is None:
            plan = step[key] = mla_split_kv_plan(
                self.kv_lens, self.plan_buf, batch, self.q_tiles, _wave_clusters()
            )
        return plan
