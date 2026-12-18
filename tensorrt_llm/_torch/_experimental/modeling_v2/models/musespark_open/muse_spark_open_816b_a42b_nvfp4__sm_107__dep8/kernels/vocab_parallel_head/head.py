# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``vocab_parallel_head``: the main LM head with the vocabulary split over the eight attention-DP ranks.

Under attention DP every rank of the built-in model holds the whole head (202,048 x 8,192
BF16, 3.31 GB) and streams all of it once per step for its own rows. Here rank ``r`` keeps
vocab rows ``[r*V/8, (r+1)*V/8)`` (25,256 x 8,192, 414 MB) and the head becomes a collective
over the eight ranks, per round of ``S`` slot rows per rank:

1. ``ops/head/lm_head_gather``: every rank's input rows (selected in the kernel as
   ``LogitsProcessor`` selects them) into every rank's X buffer (symmetric MNNVL memory);
2. ``catalog/gemm/cublas_mm``: ``Y = X[8S, H] @ W_shard^T``, one pass over 1/8 of the weight
   for the rows of all eight ranks -- cuBLAS without split-K, the same per-element K order
   as the built-in low-M head GEMM at 8..32 rows, so the logits are its bits there;
3. ``ops/head/lm_head_exchange`` (push): every rank receives its rows of every shard and
   writes its full-vocab rows through the epilogue table (the ``fused_softcap`` epilogue on
   all 65,536 BF16 values, FP32 out): the values the built-in head returns.

The round plan is agreed: when ``max(all_rank_num_tokens) <= 32`` (every decode graph; every
step that fits one round) it is one round of ``S`` = that maximum with no host collective;
otherwise one host all-gather of the per-rank row counts, then ``R = ceil(max / 32)`` rounds
of 32 (eager context, mixed and context-logits steps; the LM head runs eagerly after a
breakable prefill graph's body). A rank with no rows takes part in every round with 0 rows.
Every rank always takes this path: the full head is freed at load, so none can fall back.

The cuBLAS output ``Y`` is not in the MNNVL workspace: the push exchange reads ``Y`` only on
its own rank, at ``segment + y_off``, so the head passes the offset of the GEMM's output from
its own segment (a signed 64-bit byte offset) and no copy runs.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional, Tuple

import numpy as np
import torch
from torch import nn

from tensorrt_llm.logger import logger

from ...dispatch import TAG
from ...head import VOCAB_MULTIPLE

#: Slot rows per rank per round: the decode batch per rank (``max_batch_size`` 32).
ROWS_PER_ROUND = 32
#: CTAs per peer of the gather and of the push exchange (the exchange kernels' measured
#: defaults; each capped at SMs / tp so every CTA of a launch is co-resident).
GATHER_CHUNKS = 16
PUSH_CHUNKS = 24
#: A peer silent this long traps the waiting kernel (seconds; clock64 at ~2 GHz).
TIMEOUT_S = 300.0
# VOCAB_MULTIPLE (imported from ``head``, the composition precondition's module): the vocabulary must
# split into shards of whole 8-element vectors over 8 ranks.


def _align(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def epilogue_table(epilogue: Any, device: torch.device) -> torch.Tensor:
    """``epilogue`` evaluated on all 65,536 BF16 bit patterns, FP32, in bit order (eager only)."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"{TAG} dep8 vocab_parallel_head: the epilogue table is built before capture"
        )
    bits = torch.from_numpy(np.arange(65536, dtype=np.uint16).view(np.int16).copy())
    x = bits.to(device).view(torch.bfloat16).view(1, 65536)
    lut = epilogue(x).reshape(-1).to(torch.float32).contiguous()
    if lut.numel() != 65536:
        raise RuntimeError(f"{TAG} dep8 vocab_parallel_head: the epilogue must be elementwise")
    return lut


class Dep8VocabParallelHead(nn.Module):
    """The main LM head, vocab shard resident per rank; a collective over the TP group per call."""

    dep8_vocab_parallel = True

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype,
        mapping: Any,
        library: Any,
        device: torch.device,
    ) -> None:
        super().__init__()
        from tensorrt_llm._mnnvl_utils import MnnvlMemory

        tp, me = int(mapping.tp_size), int(mapping.tp_rank)
        if num_embeddings % tp or (num_embeddings // tp) % 8 or embedding_dim % 8:
            raise ValueError(
                f"{TAG} dep8 vocab_parallel_head: vocab {num_embeddings} / hidden "
                f"{embedding_dim} do not split over {tp} ranks"
            )
        if tp > library.max_tp:
            raise ValueError(f"{TAG} dep8 vocab_parallel_head: tp {tp} > {library.max_tp}")
        self.mapping = mapping
        self.tp, self.me = tp, me
        self.num_embeddings = num_embeddings
        self.embedding_dim = self.in_features = embedding_dim
        self.vocab_per_rank = self.out_features = num_embeddings // tp
        self.vocab_start = me * self.vocab_per_rank
        self.cap = ROWS_PER_ROUND
        self.weight = nn.Parameter(
            torch.empty((self.vocab_per_rank, embedding_dim), dtype=dtype, device=device),
            requires_grad=False,
        )
        self.register_parameter("bias", None)
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        gchunks = max(1, min(GATHER_CHUNKS, library.max_chunks, self.cap, sms // tp))
        while (self.cap + gchunks - 1) // gchunks > library.max_rows_per_chunk:
            gchunks += 1
        if gchunks * tp > sms or gchunks > library.max_chunks:
            raise ValueError(
                f"{TAG} dep8 vocab_parallel_head: {gchunks} gather chunks per peer exceed {sms} SMs"
            )
        pchunks = max(1, min(PUSH_CHUNKS, library.max_chunks, sms // tp))
        x_off = _align(library.header, 4096)
        y_off = x_off + _align(tp * self.cap * embedding_dim * 2, 4096)
        z_off = y_off + _align(tp * self.cap * self.vocab_per_rank * 2, 4096)
        size = z_off + _align(tp * self.cap * self.vocab_per_rank * 2, 4096)
        MnnvlMemory.initialize()
        self._mem = MnnvlMemory(mapping, size)
        ws = self._mem.as_torch_strided_tensor(torch.uint8)  # [tp, bytes] with the rank stride
        if ws.shape[0] != tp:
            raise RuntimeError(
                f"{TAG} dep8 vocab_parallel_head: MNNVL workspace has {ws.shape[0]} segments"
            )
        # The base tensor owns the DLPack capsule every view's storage releases through: keep it.
        self._ws = ws
        mine = ws[me]
        mine.zero_()
        x = (
            mine[x_off : x_off + tp * self.cap * embedding_dim * 2]
            .view(torch.bfloat16)
            .view(tp * self.cap, embedding_dim)
        )
        self.workspace = SimpleNamespace(
            lib=library,
            ws0=ws.data_ptr(),
            ws_stride=ws.stride(0),
            x_off=x_off,
            y_off=y_off,
            z_off=z_off,
            tp=tp,
            me=me,
            gather_chunks=gchunks,
            push_chunks=pchunks,
            vocab_per_rank=self.vocab_per_rank,
            timeout=int(TIMEOUT_S * 2.0e9),
            x=x,
            bytes=size,
        )
        self._segment = ws.data_ptr() + me * ws.stride(0)
        torch.cuda.synchronize(device)
        self._comm = MnnvlMemory.get_comm(mapping)
        self._comm.barrier()  # every segment is zero before the first epoch
        self.lut: Optional[torch.Tensor] = None

    @property
    def vocab_size_padded(self) -> int:
        return self.num_embeddings

    def set_epilogue(self, epilogue: Any) -> None:
        """Tabulate the elementwise epilogue (FP32 out) on all BF16 values; eager, once."""
        self.lut = epilogue_table(epilogue, self.weight.device)

    # ---- the plan ---------------------------------------------------------------------------------------
    def plan(self, n_rows: int, plan_tokens: Any) -> Tuple[int, int]:
        """``(S slot rows per rank per round, rounds)``, identical on every rank."""
        if plan_tokens:
            mx = max(int(t) for t in plan_tokens)
            if n_rows > mx:
                raise RuntimeError(
                    f"{TAG} dep8 vocab_parallel_head: {n_rows} rows > all_rank_num_tokens max {mx}"
                )
            if mx <= self.cap:
                return max(1, mx), (1 if mx > 0 else 0)
        if torch.cuda.is_current_stream_capturing():
            # No host collective inside a capture: under attention DP a decode graph replays only
            # when every rank pads to the same batch size, so the local row count is the common one.
            mx = n_rows
        else:
            mx = max(int(v) for v in self._comm.allgather(int(n_rows)))
        s = max(1, min(self.cap, mx))
        return s, ((mx + s - 1) // s if mx > 0 else 0)

    # ---- the collective -----------------------------------------------------------------------------------
    def run(
        self,
        hidden: torch.Tensor,
        n_rows: int,
        *,
        mode: int,
        row_off: int,
        seq_lens: Any,
        idx: Any,
        plan_tokens: Any,
        lut: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """``n_rows`` full-vocab rows: FP32 through ``lut``, or raw BF16 when ``lut`` is None."""
        from tensorrt_llm._torch._experimental.modeling_v2.catalog.gemm.cublas_mm import cublas_mm

        from ...ops.head.lm_head_exchange import lm_head_exchange
        from ...ops.head.lm_head_gather import lm_head_gather

        if (
            hidden.dtype != torch.bfloat16
            or hidden.stride(-1) != 1
            or hidden.shape[-1] != self.embedding_dim
        ):
            raise ValueError(
                f"{TAG} dep8 vocab_parallel_head: hidden states must be BF16 [*, "
                f"{self.embedding_dim}] with unit inner stride, got {hidden.dtype} "
                f"{tuple(hidden.shape)} {tuple(hidden.stride())}"
            )
        out = torch.empty(
            (n_rows, self.num_embeddings),
            dtype=torch.float32 if lut is not None else torch.bfloat16,
            device=hidden.device,
        )
        s, rounds = self.plan(n_rows, plan_tokens)
        ws = self.workspace
        weight_t = self.weight.t()
        for k in range(rounds):
            first = k * s
            rows_k = max(0, min(s, n_rows - first))
            x = lm_head_gather(hidden, mode, seq_lens, idx, row_off + first, rows_k, s, ws)
            y = cublas_mm(x, weight_t)
            # The push exchange reads Y only on this rank, at segment + y_off: point it at the
            # GEMM's output (a signed byte offset from this rank's segment).
            round_ws = SimpleNamespace(**vars(ws))
            round_ws.y_off = y.data_ptr() - self._segment
            lm_head_exchange(out[first:], lut, rows_k, s, round_ws)
        return out

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Full-vocab BF16 logits of ``input``'s rows (a collective, like every call of this head)."""
        x = input.reshape(-1, input.shape[-1])
        out = self.run(
            x, x.shape[0], mode=0, row_off=0, seq_lens=None, idx=None, plan_tokens=None, lut=None
        )
        return out.view(*input.shape[:-1], self.num_embeddings)

    def logits(
        self, hidden_states: torch.Tensor, attn_metadata: Any, return_context_logits: bool
    ) -> torch.Tensor:
        """The rows ``LogitsProcessor`` selects, through the epilogue table: the built-in processor's values."""
        from ...ops.head.lm_head_gather import MODE_INDEX, MODE_ROWS, MODE_SEQ_LENS

        lut = self.lut
        if lut is None:
            raise RuntimeError(
                f"{TAG} dep8 vocab_parallel_head: no epilogue table (set_epilogue at load)"
            )
        plan_tokens = (
            getattr(attn_metadata, "all_rank_num_tokens", None)
            if attn_metadata is not None
            else None
        )
        if return_context_logits:
            return self.run(
                hidden_states,
                hidden_states.shape[0],
                mode=MODE_ROWS,
                row_off=0,
                seq_lens=None,
                idx=None,
                plan_tokens=plan_tokens,
                lut=lut,
            )
        if attn_metadata is None:
            out = self.run(
                hidden_states,
                1,
                mode=MODE_ROWS,
                row_off=hidden_states.shape[0] - 1,
                seq_lens=None,
                idx=None,
                plan_tokens=plan_tokens,
                lut=lut,
            )
            return out[0]
        seq_lens = attn_metadata.seq_lens_cuda
        n = int(seq_lens.shape[0])
        if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous() and n <= self.cap:
            return self.run(
                hidden_states,
                n,
                mode=MODE_SEQ_LENS,
                row_off=0,
                seq_lens=seq_lens,
                idx=None,
                plan_tokens=plan_tokens,
                lut=lut,
            )
        last_tokens = torch.cumsum(seq_lens, dim=0, dtype=torch.long) - 1
        return self.run(
            hidden_states,
            n,
            mode=MODE_INDEX,
            row_off=0,
            seq_lens=None,
            idx=last_tokens,
            plan_tokens=plan_tokens,
            lut=lut,
        )


def refusal(lm_head: Any, model_config: Any) -> Optional[str]:
    """Why the built model's head cannot become vocab-parallel, or None (construction facts only)."""
    mapping = model_config.mapping
    if not mapping.enable_attention_dp or mapping.tp_size <= 1:
        return "the head is vocab-parallel over attention-DP ranks"
    if getattr(lm_head, "tp_mode", None) is not None:
        return "the LM head is already tensor-parallel"
    config = getattr(lm_head, "quant_config", None)
    if config is not None and config.layer_quant_mode.has_any_quant(exclude_kv_cache=True):
        return "the LM head is quantized"
    if getattr(lm_head, "dtype", torch.bfloat16) != torch.bfloat16:
        return f"the LM head dtype is {lm_head.dtype}"
    vocab = int(getattr(lm_head, "num_embeddings", 0))
    if vocab <= 0 or vocab % VOCAB_MULTIPLE:
        return f"vocab {vocab} is not a multiple of {VOCAB_MULTIPLE}"
    if getattr(getattr(model_config, "pretrained_config", None), "tie_word_embeddings", False):
        return "the word embeddings are tied to the head"
    if getattr(lm_head, "lora", None) is not None:
        return "the LM head carries LoRA"
    return None


def describe(head: Dep8VocabParallelHead) -> str:
    ws = head.workspace
    return (
        f"vocab rows [{head.vocab_start}, {head.vocab_start + head.vocab_per_rank}) of {head.num_embeddings} "
        f"on rank {head.me}/{head.tp}, {head.cap} rows per rank per round, push exchange, gather chunks "
        f"{ws.gather_chunks}, push chunks {ws.push_chunks}, MNNVL workspace {ws.bytes / 2**20:.1f} MiB/rank"
    )


def log_install(head: Dep8VocabParallelHead, full_bytes: int, released_bytes: int) -> None:
    logger.info(
        f"{TAG} dep8 vocab_parallel_head installed: {describe(head)}; the full head "
        f"({full_bytes / 2**20:.1f} MiB) released before KV-cache estimation (torch allocation "
        f"-{released_bytes / 2**20:.1f} MiB)"
    )
