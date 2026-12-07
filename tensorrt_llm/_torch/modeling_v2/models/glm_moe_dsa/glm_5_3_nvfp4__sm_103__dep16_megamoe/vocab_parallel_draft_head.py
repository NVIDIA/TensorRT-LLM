# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MTP draft heads of an attention-DP decode, vocabulary-parallel over the whole attention-DP group through peer memory.

With ``enable_lm_head_tp_in_adp`` every draft step projects the group's draft rows through a vocabulary slice of the
BF16 LM head (``DeepseekV3MTPHead``), with an NCCL all-gather of the rows before and an NCCL all-gather of each row's
(index, value) maximum after. The built-in group is capped at the GPUs of one node (``create_lm_head_tp_mapping``), so
on GB300 each rank streams a quarter of the 1.9 GB head per draft step (~75 us), and over the whole DEP32 group the
two NCCL all-gathers cost more than the smaller slice saves (measured +0.3 ms per step).

Here the slice is 1/world of the vocabulary and both exchanges are one-launch peer-memory all-gathers
(``LowLatencyAllGather``, NVLink-domain fabric memory): the rows before the GEMM, and after it each row's local first
maximum packed as one int64 key ``(orderable(value) << 32) | (0xFFFFFFFF - global index)``, whose maximum over the
ranks is the global first maximum. Every logit is the same GEMM of the same row and weight row, and the token is the
built-in path's choice (the lower index among equal values). Taken only where both gathers exist on every rank and
take the step's shards; otherwise the built-in path runs.
"""

import types
from typing import Optional

import torch

from tensorrt_llm._torch.distributed.ll_allgather import LowLatencyAllGather
from tensorrt_llm._torch.distributed.ll_exchange import pack_argmax_keys, unpack_argmax_tokens
from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers
from tensorrt_llm.logger import logger

# Largest per-rank shard of draft rows the peer-memory row gather takes (bytes): 21 BF16 rows of 6144.
_ROWS_SHARD_BYTES = 256 * 1024
# Largest per-rank shard of argmax keys (bytes): 8192 int64 keys.
_KEYS_SHARD_BYTES = 64 * 1024

_logged = False


def _gather(name: str, mapping, shard_bytes: int) -> Optional[LowLatencyAllGather]:
    buffers = PeerBuffers.create(
        mapping, LowLatencyAllGather.buffer_bytes(mapping.tp_size, shard_bytes)
    )
    if buffers is None:
        logger.warning(f"GLM-5.3 SM103 DEP: no peer memory for the draft-head {name} gather")
        return None
    return LowLatencyAllGather(
        mapping.tp_rank, mapping.tp_size, buffers.peer_ptrs, shard_bytes, keepalive=buffers
    )


class _DraftHeadGroup:
    def __init__(self, mapping, rows: LowLatencyAllGather, keys: LowLatencyAllGather):
        self.mapping = mapping
        self.rows = rows
        self.keys = keys

    def gather_rows(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """``[world * rows, hidden]`` (rank-major), or None when the gather does not take the shard (then no rank
        launches: the shapes agree across the group)."""
        x = x.contiguous()
        out = self.rows.gather(x.view(1, -1))
        if out is None:
            return None
        return out.view(self.mapping.tp_size * x.shape[0], x.shape[1])

    def argmax(self, logits: torch.Tensor) -> Optional[torch.Tensor]:
        """Global first-maximum token (int32) of every gathered row, from this rank's vocabulary slice ``logits``."""
        values, index = torch.max(logits, dim=-1)
        keys = pack_argmax_keys(
            values.float(), index.to(torch.int32), self.mapping.tp_rank * logits.shape[-1]
        )
        if not self.keys.supports(keys.view(1, -1)):
            return None
        every = self.keys.gather(keys.view(1, -1)).view(self.mapping.tp_size, -1)
        return unpack_argmax_tokens(every.amax(dim=0))


def _mtp_head_forward(self, hidden_states, lm_head, attn_metadata, return_context_logits=False):
    """``DeepseekV3MTPHead.forward`` under attention DP + LM-head TP with the row gather through peer memory and the
    vocabulary sliced over the whole group."""
    if not return_context_logits:
        if attn_metadata is not None:
            hidden_states = self.get_last_token_states(hidden_states, attn_metadata)
        else:
            hidden_states = hidden_states[-1].unsqueeze(0)
    grp = self._d32_draft_group
    gathered = grp.gather_rows(hidden_states)
    if gathered is None:
        return self._d32_builtin_forward(hidden_states, lm_head, attn_metadata, True)
    self.mapping_lm_head_tp = grp.mapping
    lm_head.gather_output = False
    try:
        logits = lm_head(gathered, mapping_lm_head_tp=grp.mapping, is_spec_decoding_head=True)
    finally:
        lm_head.gather_output = True
    return logits


def _greedy_draft_tokens(
    self, logits, spec_metadata=None, mapping_lm_head_tp=None, tokens_out=None, vocab_sharded=None
):
    """The worker's greedy draft sampler; for this target's head group the argmax goes through the peer-memory key
    gather (same tokens as the built-in (index, value) all-gather: the global first maximum)."""
    grp = self._d32_draft_group
    if (
        mapping_lm_head_tp is grp.mapping
        and logits.dim() == 2
        and logits.shape[0] % grp.mapping.tp_size == 0
    ):
        tokens = grp.argmax(logits)
        if tokens is not None:
            rows = logits.shape[0] // grp.mapping.tp_size
            return tokens[grp.mapping.tp_rank * rows : (grp.mapping.tp_rank + 1) * rows]
    kwargs = {}
    if tokens_out is not None:
        kwargs["tokens_out"] = tokens_out
    if vocab_sharded is not None:
        kwargs["vocab_sharded"] = vocab_sharded
    return self._d32_builtin_greedy(logits, spec_metadata, mapping_lm_head_tp, **kwargs)


def enable_vocab_parallel_draft_heads(model) -> int:
    """Install the peer-memory draft head on ``model``'s MTP heads and spec worker; returns the number of heads
    patched (0: built-in path). Collective over the attention-DP group: every rank calls it at the same point,
    outside CUDA-graph capture."""
    from tensorrt_llm._torch.models.modeling_deepseekv3 import DeepseekV3MTPHead

    mapping = model.model_config.mapping
    worker = getattr(model, "spec_worker", None)
    heads = [m for m in model.modules() if type(m) is DeepseekV3MTPHead]
    if (
        not mapping.enable_attention_dp
        or not getattr(mapping, "enable_lm_head_tp_in_adp", False)
        or mapping.tp_size < 2
        or mapping.tp_size & (mapping.tp_size - 1)
        or mapping.pp_size != 1
        or mapping.cp_size != 1
        or worker is None
        or not hasattr(worker, "greedy_sample_draft_with_tp_gather")
        or not heads
    ):
        return 0
    rows = _gather("rows", mapping, _ROWS_SHARD_BYTES)
    keys = _gather("keys", mapping, _KEYS_SHARD_BYTES)
    if rows is None or keys is None:
        return 0
    grp = _DraftHeadGroup(mapping, rows, keys)
    for head in heads:
        head._d32_draft_group = grp
        head._d32_builtin_forward = head.forward
        head.forward = types.MethodType(_mtp_head_forward, head)
    worker._d32_draft_group = grp
    worker._d32_builtin_greedy = worker.greedy_sample_draft_with_tp_gather
    worker.greedy_sample_draft_with_tp_gather = types.MethodType(_greedy_draft_tokens, worker)
    global _logged
    if not _logged:
        _logged = True
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 MegaMoE: MTP draft heads vocabulary-parallel over the {mapping.tp_size}-rank "
            f"attention-DP group (peer-memory row and key gathers over {rows.transport})"
        )
    return len(heads)
