# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention of the 16 attention layers on the target's own kernels
(``native_ops.attention_sm120``, built from ``csrc/attentionSm120Op.cpp``).

It takes the fused ``[Q | K | V]`` rows ``qkv_gemma_rmsnorm_rope_gate`` wrote (RoPE and the
q/k norms applied) and, for one engine step:

* context rows: K/V appended to the fp8 paged cache and Q quantized to fp8 (TensorRT-LLM's
  exported ``invokeQKVPreprocessing``), then the target's SM120 e4m3 head-256 causal
  paged-KV flash kernel (``csrc/fmha``: base-2 softmax, last q-tile split along KV for 1-3
  contexts, and on request the leading q-tiles left unwritten);
* generation rows: the new token's K/V appended, then the target's XQA decode kernel
  (``csrc/xqa``, compiled ahead of time) with the multi-block count capped at one CTA wave
  and the shared-prefix pass from ``shared_prefix_min_batch`` requests.

``AttentionSm120Buffers`` owns the op's workspace and its semaphores (zeroed once, kept for
the life of the KV cache binding: the decode kernel leaves them at zero). The ModelCore
builds them when it binds a KV cache manager and passes them on every call.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ... import native_ops


class AttentionSm120Buffers:
    """The op's workspace for up to ``max_tokens`` context tokens and ``max_seqs`` sequences
    per step, and its semaphores."""

    def __init__(self, max_tokens: int, max_seqs: int, device: torch.device) -> None:
        self.max_tokens = max_tokens
        self.max_seqs = max_seqs
        self.workspace = torch.empty(
            native_ops.attention_sm120_workspace_bytes(max_tokens, max_seqs),
            dtype=torch.uint8,
            device=device,
        )
        self.semaphores = torch.zeros(
            native_ops.attention_sm120_semaphore_words(max_seqs), dtype=torch.int32, device=device
        )


#: Per cell: `cached` tokens per sequence filled before the checked call, `new` rows each
#: sequence appends in it (or `split_short_by`: each context's rows short of the shortest
#: length this GPU splits the last q-tile at, plus `decode_rows` generation rows), the
#: context count, and the optional `shared_prefix` (whole pages one physical copy in every
#: page table), `decode_steps` and `skip_leading_q_tiles`. The test supplies the pool
#: geometry (24 / 4 / 256 heads, fp8-e4m3 pool, 32 tokens a page).
def _cell(why: str, **spec) -> Cell:
    return Cell(why=why, spec=spec)


# MV2-EXCEPTION(op): one call launches up to eight kernels -- the decoder-info build, the
# context QKV preprocess (KV-cache append, Q to fp8), the FMHA tiles, the last-tile split's
# merge, the generation QKV preprocess, the XQA shared-prefix pass and the XQA main
# kernel. The metadata build and the KV-cache append are helper kernels that must run with
# the attention they feed; split + merge is the fused FMHA's tail; and the context and
# generation halves share one engine metadata pass over the step, so the op cannot be
# split without exposing the engine's per-step metadata to the Target.
class AttentionSm120(OpWrapper):
    """Write the attention of ``qkv`` (``[tokens, 8192]`` bf16, ``Q | K | V`` with RoPE and
    the q/k norms applied) into ``output`` (``[tokens, 6144]`` bf16), appending this step's
    K/V to the fp8 paged cache first. Context rows (the first ``num_ctx_tokens``) attend
    causally over their cached prefix and themselves; each generation row over its whole
    history. ``layer_idx`` is the layer's row in the pool mapping."""

    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        _cell(
            "decode batch 8, one sequence over 2047 keys: the one-wave multi-block cap "
            "(11 blocks per sequence by the history rule, capped at 188 // (8 * 4) = 5), "
            "two steps on one set of semaphores",
            cached=(2047, 300, 31, 128, 512, 7, 200, 96),
            new=(1,) * 8,
            num_contexts=0,
            decode_steps=2,
        ),
        _cell(
            "decode, 4 sequences over 1500 to 31 keys: multi-block per sequence, two steps "
            "on one set of semaphores",
            cached=(1500, 900, 300, 31),
            new=(1, 1, 1, 1),
            num_contexts=0,
            decode_steps=2,
        ),
        _cell(
            "decode batch 8 sharing a 512-token prefix: the shared-prefix pass over two "
            "256-token tiles, then each sequence's own suffix",
            shared_prefix=512,
            cached=(552, 612, 519, 576, 513, 712, 545, 640),
            new=(1,) * 8,
            num_contexts=0,
        ),
        _cell(
            "decode batch 8 with nothing shared: the plain decode after the shared-prefix scan",
            cached=(64, 300, 31, 128, 512, 7, 200, 96),
            new=(1,) * 8,
            num_contexts=0,
        ),
        _cell(
            "prefill, one fresh 2048-row context: the target context FMHA",
            cached=(0,),
            new=(2048,),
            num_contexts=1,
        ),
        _cell(
            "prefill, a 1024-row chunk over a 1024-token cached prefix",
            cached=(1024,),
            new=(1024,),
            num_contexts=1,
        ),
        _cell(
            "prefill, three contexts of 1024, 1000 and 970 rows: the last q-tile split "
            "serves up to three contexts",
            cached=(0, 0, 0),
            new=(1024, 1000, 970),
            num_contexts=3,
        ),
        _cell(
            "mixed step: a 700-row context ahead of two decode rows",
            cached=(0, 300, 200),
            new=(700, 1, 1),
            num_contexts=1,
        ),
        # The skip cells' context lengths are the shortest this GPU splits, so the skip
        # runs on every CI part.
        _cell(
            "last layer, one context of the split length: leading q-tiles skipped",
            cached=(0,),
            split_short_by=(0,),
            num_contexts=1,
            skip_leading_q_tiles=True,
        ),
        _cell(
            "last layer, three contexts ending in one q-tile: leading q-tiles skipped",
            cached=(0, 0, 0),
            split_short_by=(0, 24, 54),
            num_contexts=3,
            skip_leading_q_tiles=True,
        ),
        _cell(
            "last layer, a mixed step: two contexts of the split length (the second 32 rows "
            "shorter over a cached 64) and a decode row, leading q-tiles skipped",
            cached=(0, 64, 300),
            split_short_by=(0, 32),
            decode_rows=1,
            num_contexts=2,
            skip_leading_q_tiles=True,
        ),
    )

    note = """
    Metadata consumed: the step's sequence and context lengths (device and host), the KV
    cache's block offsets, pool pointers and pool mapping, `tokens_per_block` (32) and
    `max_seq_len` (no sliding window). `buffers` is the op's workspace and semaphores,
    built once per KV cache binding.

    The C++ op rejects loudly: a non-contiguous or misshaped `qkv` / `output`, another page
    size, host tensors on the device, a step larger than `buffers` was sized for, more than
    one row per generation sequence.

    `FORCE_DETERMINISTIC` / `FORCE_ATTENTION_KERNEL_DETERMINISTIC` (read once per process)
    turn off the splits sized by the batch: single-block XQA, no shared-prefix pass, no
    last q-tile split.
    """

    def __call__(
        self,
        qkv: torch.Tensor,
        output: torch.Tensor,
        *,
        num_contexts: int,
        num_ctx_tokens: int,
        sequence_length: torch.Tensor,
        host_past_key_value_lengths: torch.Tensor,
        context_lengths: torch.Tensor,
        host_context_lengths: torch.Tensor,
        kv_cache_block_offsets: torch.Tensor,
        host_kv_cache_pool_pointers: torch.Tensor,
        host_kv_cache_pool_mapping: torch.Tensor,
        layer_idx: int,
        tokens_per_block: int,
        max_seq_len: int,
        kv_scale_orig_quant: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        buffers: AttentionSm120Buffers,
        q_scaling: float,
        skip_leading_q_tiles: bool,
        shared_prefix_min_batch: int,
    ) -> None:
        native_ops.attention_sm120(
            qkv,
            output,
            num_contexts,
            num_ctx_tokens,
            sequence_length,
            host_past_key_value_lengths,
            context_lengths,
            host_context_lengths,
            kv_cache_block_offsets,
            host_kv_cache_pool_pointers,
            host_kv_cache_pool_mapping,
            layer_idx,
            tokens_per_block,
            max_seq_len,
            kv_scale_orig_quant,
            kv_scale_quant_orig,
            buffers.workspace,
            buffers.max_tokens,
            buffers.max_seqs,
            buffers.semaphores,
            q_scaling,
            skip_leading_q_tiles,
            shared_prefix_min_batch,
        )

    def reference(self, qkv: torch.Tensor, output: torch.Tensor, **kwargs) -> None:
        raise NotImplementedError(
            "the test builds the reference: the catalog thop_attention reference over the "
            "K/V history its paged harness mirrored (test_modeling_v2_attention_sm120.py)"
        )

    def is_valid(
        self,
        qkv: torch.Tensor,
        output: torch.Tensor,
        *,
        num_contexts: int,
        num_ctx_tokens: int,
        sequence_length: torch.Tensor,
        host_past_key_value_lengths: torch.Tensor,
        context_lengths: torch.Tensor,
        host_context_lengths: torch.Tensor,
        kv_cache_block_offsets: torch.Tensor,
        host_kv_cache_pool_pointers: torch.Tensor,
        host_kv_cache_pool_mapping: torch.Tensor,
        layer_idx: int,
        tokens_per_block: int,
        max_seq_len: int,
        kv_scale_orig_quant: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        buffers: AttentionSm120Buffers,
        q_scaling: float,
        skip_leading_q_tiles: bool,
        shared_prefix_min_batch: int,
    ) -> None:
        # The kernels load element 0 of each KV scale and apply it to every head: a
        # per-head scale would be read as its first element, silently.
        for scale in (kv_scale_orig_quant, kv_scale_quant_orig):
            assert scale.numel() == 1, "the KV scales must be one element each"


attention_sm120 = AttentionSm120()
