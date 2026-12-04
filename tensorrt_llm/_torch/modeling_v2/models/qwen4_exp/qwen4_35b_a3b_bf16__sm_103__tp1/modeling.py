# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 ModelCore: Qwen4-35B-A3B (BF16) / sm_103 / tp1.

The checkpoint's BF16 weights as stored, on one GB300 rank. `routing.py` sends a
Qwen4ExpForConditionalGeneration whose weights carry no quantization here; `check_deployment`
then declines every checkpoint and engine choice this ModelCore does not run, so `auto` falls
back to the built-in implementation:

* the checkpoint: Qwen4-35B-A3B's text and vision shapes and settings (`_TEXT`, `_VISION`, read
  off the engine's normalized composite config), unquantized, run in bf16;
* the deployment: sm_103 at tp1, K/V in bf16, a bf16 Gated-DeltaNet state, no chunked prefill,
  no KV block reuse, KV cache manager V2, full-length attention windows, QSA at the checkpoint's
  indexer geometry, eager prefill (no prefill CUDA graph);
* speculation: none, or one-model MTP-Eagle (`MTPDecodingConfig` on a checkpoint with one MTP
  layer) as one linear chain over that layer at draft depth 1 or 3.

The structure is the family's NVFP4 target's (`qwen3_8_flash_next_nvfp4__sm_10x__default`),
copied and cut to one rank and BF16 experts, never imported. The shell
(`ModelingV2Qwen435bA3bBf16Sm103Tp1`) adopts the normalized text config and holds `lm_head`;
the core (`Qwen435bA3bBf16Core`, a `DecoderModel`) holds every other weight (`weights.py`),
the operands derived from them after load and the KV cache manager's pool views (`pool.py`).
`PrefillTarget` runs any step with context rows (eager), `DecodeTarget` a generation-only step
(the engine captures it in CUDA graphs, batches 1..max_batch_size). Every op is called with
every argument at its call site.

**One layer.** The residual is `hc_count` streams of `hidden` (`[T, 4 x 2048]`). Each
hyper-connection site is `qwen4_exp_hc_inject_norm` (the previous block's injection fused with
this site's grouped gemma norm; after a MoE block it also forms that block's output, `routed +
sigmoid(gate) * shared`) and then the mixer: the first projection over `[down; block_inject; 0]`
(`cublas_mm`, fp32 logits, 320 wide), `qwen4_exp_hc_lowrank_act`, and
`qwen4_exp_hc_up_gate_mean`. The mixer's output feeds the layer's mixer block -- full attention
(layers `i % 4 == 3`) or Gated DeltaNet -- and, at the MoE site, the MoE block. There is **no**
`model.language_model.norm.weight`: the stack-final mixer (no injection weight) is the final norm.

* **Full attention** (16 q / 2 kv heads of 256): one GEMM against the fused
  `[q | k | v | gate | index q, k | pad]` operand (9984 rows); gemma q/k norms and the partial
  (64 of 256) interleaved mRoPE of both planes in one launch (`qwen4_exp_qk_norm_rope`: the main
  q/k heads in place, the index query into its own buffer, both over the fp32 cos|sin table the
  engine builds for this rope); the QSA index branch (the raw
  index key and the 3-D positions stored into the paged index and position planes, every group
  of `compress_ratio` keys compressed with the 3-D interleaved mRoPE, as the built-in does) on
  every step; then dense paged GQA (`thop_attention`, which appends K/V) while every sequence of
  the step is at most `dense_threshold` (2048) tokens, else QSA sparse attention: the K/V append
  as this layer's own call, the index scores, the top-512 blocks, their expansion to tokens and
  sparse GQA over them. The sigmoid output gate multiplies in place, then o_proj.
* **Gated DeltaNet** (16 k / 32 v heads of 128): one GEMM against the fused
  `[q | k | v | z | a | b]` operand (12352 rows). Prefill: the fused causal conv + SiLU + q/k L2
  norm + gates pass and FlashInfer's chunked recurrence over the bf16 state pool. Decode: the
  conv step in place and the recurrence with the sigmoid-gated RMS norm in one streaming launch.
* **MoE** (256 experts, top-8, intermediate 512; one gated shared expert of 512): the router GEMM
  (bf16 logits) and the trtllm-gen BF16 runner entered with them (`bf16_moe_runner`: its own
  Renormalize routing; the weights in its BlockMajorK layout, built in `post_load_weights`). The
  shared expert's gate|up|gate-logit GEMM, SwiGLU and down run on a side stream. A decode step
  leaves the runner un-finalized and the next site's `qwen4_exp_hc_inject_norm` folds its top-8
  rows in.
* **PLE** (decoder layer 1, `ple_layer_ids` counts from one): before that layer's attention-side
  site, the n-gram ids (history in the PLE pool, reset at EOS) gather rows of the device-resident
  bf16 table (`ple_ngram_embed`), the key and value projections, and `ple_gate_conv_inject_norm`
  (the gate, the dilated depthwise conv over the paged conv state, the add into the streams and
  the site's grouped norm). Its hidden width is the operands' (`hc.shape[1] // hc_count`).

**One-model MTP-Eagle** (split mode). With a `speculative_config` the shell builds the engine's
MTP-Eagle worker (`get_spec_worker`) over `DraftModel`, whose one `MTPLayer` (the core's
`mtp_layer_cls`) the worker replays `max_draft_len` times, and the trunk runs every generation
request's `max_draft_len + 1` verify rows:

* **The draft layer** is the checkpoint's MTP module: `pre_fc_norm_embedding` (gemma RMS over
  `hidden`) on the next token's embedding, `pre_fc_norm_hidden` -- one gemma RMS over the whole
  `hc_count * hidden` residual, as the built-in's `Qwen4ExpMTP` -- on the trunk's stream,
  `fc_hidden` applied to each normed stream and `fc_embedding` broadcast-added to every one; then
  one more decoder layer (two hyper-connection sites, gated GQA over its own QSA indexer, the BF16
  MoE) at global layer `num_hidden_layers`, over the separate draft KV cache the worker swaps in
  (`pool.take_draft_pools`). Its `shared_head` is its own stack-final mixer and the trunk's
  `lm_head`; the embedding is the trunk's.
* **A verify step's Gated-DeltaNet rows** take the multi-token conv with per-step window
  snapshots and the stock Triton cached replay over the bf16 pool (`pool.take_verify_pools`, the
  manager's `GDNReplayState`): the replay commits a wrap inside the kernel below the manager's
  partitioned batch and leaves it to the manager's all-layer commit from there on, exactly as the
  stock layer hands it work items. The manager promotes the accepted conv windows.
* **What a verify row writes that the runtime does not roll back** -- the PLE n-gram history and
  conv state, every attention layer's QSA index-K plane and the shared position plane -- is
  staged during the forward and rewritten to the accepted prefix by `SpeculativeRollback`, which
  the spec worker calls after its draft loop.

**Vision** (`vision.py`): the shell builds the tower after load, checks a media request at
admission (`vision.validate_request`) and, on every step, runs the tower over the step's media
(`vision.multimodal_embeds`) and writes its rows over their placeholder rows of the token
embedding (`_splice_vision`). That embedding reaches the prefill target as `inputs_embeds`; the
token ids stay as the prompt holds them, placeholders included, because the PLE n-gram hash and
the MTP draft read them. Image and video tokens arrive with their 3-D mRoPE coordinates in
`position_ids` (the input processor's `mrope_position_ids`, which the engine slices per step):
the main rope, the index query's and the compressed index keys' rotate with all three
interleaved, and the position plane stores them.

Integration facts this file depends on:

1. The engine rebuilds the composite config and normalizes its text tower
   (`config_utils.load_pretrained_config`). The shell adopts that text config as
   `model_config.pretrained_config` before building the core, because the recurrent-state and
   PLE pool geometry are read from it.
2. `position_ids` arrives in the mRoPE layout (`[3, 1, T]`) even for text-only batches.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention.backends.fmha.phased import get_spec_decoding_position_offsets
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import (
    NoTarget,
    engine_kv_cache_quant_algo,
    step_contract_enabled,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.activation.fused_sigmoid_mul_inplace import (
    fused_sigmoid_mul_inplace,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.activation.silu_and_mul_rows import (
    silu_and_mul_rows,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_canonical_selection import (
    qsa_canonical_selection,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_expand_block_indices import (
    qsa_expand_block_indices,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_index_scores import (
    qsa_paged_index_scores,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_index_store import (
    qsa_paged_index_store,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_kv_store import (
    qsa_paged_kv_store,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_sparse_gqa import (
    qsa_paged_sparse_gqa,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_prefill_compress import (
    qsa_prefill_compress,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_rollback_planes import (
    plane_table,
    qsa_rollback_gather,
    qsa_rollback_restore,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_topk_select import (
    qsa_topk_select,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qwen4_exp_qk_norm_rope import (
    qwen4_exp_qk_norm_rope,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.spec_rollback_commit import (
    spec_rollback_commit,
    spec_rollback_stage,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.verify_step_setup import (
    _BLOCK_S as _VERIFY_SETUP_MAX_SEQS,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.verify_step_setup import (
    verify_step_setup,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_inject_norm import (
    qwen4_exp_hc_inject_norm,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_lowrank_act import (
    qwen4_exp_hc_lowrank_act,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_post_inject import (
    qwen4_exp_post_inject,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.fused_sigmoid_gate_mul_add import (
    fused_sigmoid_gate_mul_add,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.norm.flashinfer_gemma_rmsnorm import (
    flashinfer_gemma_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.norm.rms_norm_gated_token_major import (
    rms_norm_gated_token_major,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ple.ple_ngram_embed import ple_ngram_embed
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.causal_conv1d_triton_update import (
    causal_conv1d_triton_update,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.causal_conv1d_update import (
    causal_conv1d_update,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.cu_seqlens_from_seq_lens import (
    cu_seqlens_from_seq_lens,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.flashinfer_chunk_gated_delta_rule import (
    flashinfer_chunk_gated_delta_rule,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.fused_recurrent_gated_delta_rule_cached_replay_update import (  # noqa: E501
    fused_recurrent_gated_delta_rule_cached_replay_update,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.gdn_decode_rows_gated_norm import (
    gdn_decode_rows,
    gdn_decode_rows_gated_norm,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.gdn_prefill_conv_post import (
    gdn_prefill_conv_post,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModel, DecoderModelForCausalLM
from tensorrt_llm._torch.pyexecutor.model_loader import effective_mamba_ssm_cache_dtype
from tensorrt_llm._torch.speculative import get_spec_worker, should_use_separate_draft_kv_cache
from tensorrt_llm._torch.utils import is_gdn_replay_enabled
from tensorrt_llm.functional import RopeEmbeddingUtils
from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

from . import pool as _pool
from . import vision as _vision
from . import weights as _weights
from .ops.attention.thop_attention__r3 import thop_attention
from .ops.gemm.cublas_mm__r2 import cublas_mm
from .ops.hc.qwen4_exp_hc_up_gate_mean import qwen4_exp_hc_up_gate_mean
from .ops.moe.bf16_moe_runner import (
    bf16_moe_runner,
    gemm1_weights_from_checkpoint,
    gemm2_weights_from_checkpoint,
)
from .ops.ple.ple_gate_conv_inject_norm import ple_gate_conv_inject_norm

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

#: The GPU and the parallel layout (routing's `layout`) this ModelCore runs: one GB300 rank.
_ARCH = archs.SM_103
_LAYOUT = "tp1"

#: Draft depths of the one-model MTP-Eagle chain over the checkpoint's one MTP layer.
_MAX_DRAFT_LENS = (1, 3)

#: The recurrent-state cache dtype: bf16, what `mamba_ssm_cache_dtype: auto` resolves to for this
#: checkpoint (its `mamba_ssm_dtype` names the SSM compute dtype, not the cache's).
_SSM_STATE_DTYPE = torch.bfloat16

#: Speculative-config fields this ModelCore runs at their defaults only: a draft length that
#: changes at runtime, another acceptance rule or sampler, a combined drafter, a quantized draft
#: head or draft experts, another draft MoE backend.
_SPEC_FIELDS_AT_DEFAULT = (
    "max_concurrency",
    "draft_len_schedule",
    "acceptance_rate_threshold",
    "use_rejection_sampling",
    "allow_advanced_sampling",
    "use_relaxed_acceptance_for_thinking",
    "sa_config",
    "draft_lm_head_dtype",
    "draft_moe_dtype",
    "moe_backend",
)

# Qwen4-35B-A3B's text tower, field by field, as the engine's normalized `Qwen4ExpTextConfig`
# carries it (`_text_fields` reads it): every field that sizes a weight or changes what a
# same-shape checkpoint computes. Lists read as tuples; the rope fields come from the rope block;
# `mtp.` fields from the `mtp` block.
_TEXT = {
    # The stack: 40 layers of hidden 2048, every fourth full attention and the rest
    # Gated-DeltaNet, every one with a MoE block.
    "num_hidden_layers": 40,
    "hidden_size": 2048,
    "vocab_size": 248320,
    "tie_word_embeddings": False,
    "layer_types": (("linear_attention",) * 3 + ("full_attention",)) * 10,
    "full_attention_interval": 4,
    "decoder_sparse_step": 1,
    "mlp_only_layers": (),
    "rms_norm_eps": 1e-6,
    # Gated attention: 16 q / 2 kv heads of 256, no bias, a sigmoid output gate on every head
    # (`attn_output_gate`, absent, reads as gated).
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "attention_bias": False,
    "output_gate_type": "sigmoid",
    "attn_output_gate": True,
    # Rope: a quarter of the head, theta 1e7, interleaved mRoPE over 11 / 11 / 10, unscaled.
    "rope_type": "mrope",
    "rope_theta": 1e7,
    "partial_rotary_factor": 0.25,
    "mrope_section": (11, 11, 10),
    "mrope_interleaved": True,
    "factor": None,
    # The QSA indexer: 4 heads of 128 over one key head, top 2048 tokens of 4-token groups.
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    # Gated DeltaNet: 16 key / 32 value heads of 128, a 4-tap conv.
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    # MoE: 256 experts of 512, renormalized top 8, SiLU, one shared expert of 512.
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "norm_topk_prob": True,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "hidden_act": "silu",
    # Hyper-connections: four residual streams, a 256-wide low-rank mixer.
    "hc_count": 4,
    "hc_lowrank": 256,
    # PLE: the n-gram side path at `ple_layer_ids` (counted from 1), 3-grams hashed into 128 split
    # tables, 8 heads per n-gram.
    "ple_layer_ids": (2,),
    "ple_embed_dim": 2048,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 10_000_000,
    "make_ngram_vocab_size_divisible_by": 512,
    "split_ngram_parts": 128,
    # MTP: one full-attention layer on the trunk's embedding that reads the end of the stack.
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "mtp.num_hidden_layers": 1,
    "mtp.layer_types": ("full_attention",),
    "mtp.mtp_use_hidden_state_from_layer": None,
    "mtp.hybrid": True,
    "mtp.rope_theta": 1e7,
}

#: Fields read from the rope block (`rope_parameters`, else `rope_scaling`), the top level second.
_ROPE_FIELDS = (
    "rope_type",
    "rope_theta",
    "partial_rotary_factor",
    "mrope_section",
    "mrope_interleaved",
    "factor",
)
#: What a field the config omits reads as.
_ABSENT_READS_AS = {"attn_output_gate": True}

# Qwen4-35B-A3B's vision tower, as the normalized `Qwen4ExpVisionConfig` carries it: 27 blocks of
# 1152 (16 heads, MLP 4304), 16-pixel patches over 2 frames, 2x2 merge into the text hidden
# 2048, 48x48 learned positions, no deepstack mergers.
_VISION = {
    "depth": 27,
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_heads": 16,
    "hidden_act": "gelu_pytorch_tanh",
    "in_channels": 3,
    "patch_size": 16,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "out_hidden_size": 2048,
    "num_position_embeddings": 2304,
    "deepstack_visual_indexes": (),
}


def _field(block, name: str, default=None):
    """`block`'s `name` -- a mapping's entry or an object's attribute -- or `default` where it is
    absent or null; a list reads as a tuple."""
    value = block.get(name) if isinstance(block, dict) else getattr(block, name, None)
    value = default if value is None else value
    return tuple(value) if isinstance(value, list) else value


def _text_fields(text) -> dict:
    """`_TEXT`'s fields as `text` declares them."""
    rope = dict(getattr(text, "rope_parameters", None) or getattr(text, "rope_scaling", None) or {})
    rope.setdefault("rope_type", rope.get("type"))
    mtp = getattr(text, "mtp", None)
    fields = {}
    for name in _TEXT:
        if name.startswith("mtp."):
            fields[name] = _field(mtp, name.removeprefix("mtp."))
        elif name in _ROPE_FIELDS:
            fields[name] = _field(rope, name, _field(text, name))
        else:
            fields[name] = _field(text, name, _ABSENT_READS_AS.get(name))
    return fields


def _vision_fields(vision) -> dict:
    """`_VISION`'s fields as `vision` declares them."""
    return {name: _field(vision, name) for name in _VISION}


def _differs(declared: dict, implemented: dict) -> dict:
    return {k: v for k, v in declared.items() if v != implemented[k]}


# ------------------------------------------------------------------- the forward's constants ---

_PAD_SLOT_ID = -1
_SOFTPLUS_THRESHOLD = 20.0
_L2_NORM_EPS = 1e-6
#: The PLE gate's `sqrt(|<k, q>| / sqrt(hidden))` floor before its square root (the built-in's
#: `clamp_min(1e-6)`).
_PLE_CLAMP_MIN = 1e-6
_QSA_POSITION_AXES = _pool.QSA_POSITION_AXES
#: Rows of the fused hyper-connection first projection `[down; block_inject; 0]`: the live
#: `hc_lowrank + hc_count` rows (260) padded to a multiple of 64, so the fp32 logits row the
#: activation kernel reads is 320 wide (a whole number of 16-element vectors).
_HC_FIRST_ALIGN = 64
#: Rows after the shared expert's gate|up rows in its fused operand: the per-token gate's one
#: row, then zeros, so the GEMM's output row stays a whole number of 16-byte vectors.
_SH_GATE_ROWS = 8
#: Rows one routed-expert runner call carries: the runner's certified top (`max_num_tokens`
#: 8192). A larger step runs in chunks of it; every step is row-wise.
_MOE_MAX_ROWS = 8192  # capacity: fixed: the entry's certified rows
#: Elements of one score table: `qsa_paged_index_scores` writes its output rows with int32
#: index arithmetic (row times the table's width), so a call scores fewer rows than this over
#: the table's columns.
_SCORE_TABLE_ELEMENTS = 2**31

# QSA backend metadata buffers rebuilt every step. Their absence means the engine did not
# select the QSA metadata and the index plane would never be written.
_QSA_FIELDS = (
    "qsa_block_table",
    "qsa_req_idx_per_token",
    "qsa_logical_positions",
    "qsa_sequence_lengths",
    "qsa_visible_blocks",
    "qsa_topk_indices",
    "qsa_topk_row_starts",
)

# Fields read off `attn_metadata.mamba_metadata`. Absence is silent: a smoke run passes
# with no recurrent state at all.
_MAMBA_FIELDS = (
    "state_indices",
    "has_initial_states",
    "query_start_loc",
    "query_start_loc_long",
)

# thop_attention's constant arguments: in-kernel RoPE off (the rope runs before the op),
# causal mask, no MLA, sparse or cross surface.
_CALL_CONSTANTS = dict(
    output_sf=None,
    k=None,
    v=None,
    is_fused_qkv=True,
    update_kv_cache=True,
    attention_input_type=0,
    is_mla_enable=False,
    mask_type=1,
    q_scaling=1.0,
    attention_sinks=None,
    position_embedding_type=0,
    rotary_inv_freq=None,
    rotary_cos_sin=None,
    rope_dim=0,
    rope_base=10000.0,
    rope_scale_type=0,
    rope_scale=1.0,
    rope_short_m_scale=1.0,
    rope_long_m_scale=1.0,
    rope_max_positions=1024,
    rope_original_max_positions=1024,
    out_scale=None,
    latent_cache=None,
    q_pe=None,
    q_lora_rank=None,
    kv_lora_rank=None,
    qk_nope_head_dim=None,
    qk_rope_head_dim=None,
    v_head_dim=None,
    rope_append=None,
    chunked_prefill_buffer_batch_size=1,
    attention_chunk_size=None,
    softmax_stats_tensor=None,
    sparse_kv_indices=None,
    sparse_kv_offsets=None,
    sparse_attn_indices=None,
    sparse_attn_offsets=None,
    sparse_attn_indices_block_size=0,
    mrope_rotary_cos_sin=None,
    mrope_position_deltas=None,
    helix_position_offsets=None,
    helix_is_inactive_rank=None,
    cross_kv=None,
    relative_attention_bias=None,
    relative_attention_max_distance=0,
    kv_norm_weight=None,
    kv_norm_eps=1e-6,
    skip_correction_threshold=0.0,
)


class _Bound(NamedTuple):
    """What the core reads off one KV cache manager: the manager, its checked pool views
    (`pool.RankPools`) and, under MTP, the verify step's GDN buffers (`pool.VerifyPools`: the
    per-step conv windows, the rows `update_mamba_states` promotes them from, the cached replay's
    history and bookkeeping). Valid only for that manager."""

    cm: object
    pools: _pool.RankPools
    verify: _pool.VerifyPools | None = None


class _DraftBound(NamedTuple):
    """The draft layer's planes in the manager its draft step is handed (`pool.DraftPools`).
    Valid only for that manager."""

    cm: object
    pools: _pool.DraftPools


def _fuse_rows(parts, rows: int | None = None) -> torch.Tensor:
    """Concatenate `parts` (each `[r_i, K]`) into one `[rows, K]` tensor, zero rows past
    `sum(r_i)`, and rebind each part that is a parameter as its row view of it, so the fused
    operand costs no second copy of it and a reload into the parameter writes through."""
    live = sum(t.shape[0] for t in parts)
    rows = live if rows is None else rows
    assert rows >= live, (rows, live)
    pad = parts[0].new_zeros([rows - live, parts[0].shape[1]])
    fused = torch.cat([t.data for t in parts] + [pad], 0)
    start = 0
    for t in parts:
        n = t.shape[0]
        if isinstance(t, nn.Parameter):
            t.data = fused[start : start + n]
        start += n
    return fused


class Qwen435bA3bBf16Core(DecoderModel):
    """The text tower's weights, the operands derived from them and the pool views; the
    targets run a step over it."""

    # The prefill step runs eagerly (`check_deployment` declines a prefill CUDA graph).
    supports_prefill_cuda_graph = False

    def __init__(self, model_config: ModelConfig, composite_config: PretrainedConfig):
        """`composite_config` is passed in because the text sub-config adopted as
        `model_config.pretrained_config` carries neither the vision half nor the media
        token ids."""
        super().__init__(model_config)
        cfg = model_config.pretrained_config
        # One-model MTP-Eagle (`check_deployment` admits no other speculation): the checkpoint's
        # MTP module, built only when the engine asked for speculation.
        spec_config = getattr(model_config, "spec_config", None)
        self.mtp_enabled = spec_config is not None
        self.max_draft_len = spec_config.max_draft_len if self.mtp_enabled else 0
        # The most rows one forward carries, a draft step's included: sizes the draft layer's
        # unit injection weight (`_MtpWeights.unit_inject`).
        self.max_num_tokens = model_config.max_num_tokens
        capability = tuple(torch.cuda.get_device_capability())
        assert capability == _ARCH, (
            f"this ModelCore runs on sm_{_ARCH[0]}{_ARCH[1]}; the device is "
            f"sm_{capability[0]}{capability[1]}"
        )
        assert getattr(cfg, "model_type", None) == "qwen4_exp_text", (
            f"the core must be built on the normalized text config; got model_type "
            f"{getattr(cfg, 'model_type', None)!r}"
        )
        self.mapping = model_config.mapping
        assert self.mapping.world_size == 1, (
            f"this ModelCore holds the whole model on one rank; the mapping spans "
            f"{self.mapping.world_size}"
        )

        self.num_layers = cfg.num_hidden_layers
        self.hidden = cfg.hidden_size
        self.vocab = cfg.vocab_size
        self.eps = cfg.rms_norm_eps
        self.is_attn = [t == "full_attention" for t in cfg.layer_types]
        self.attn_layers = [i for i, a in enumerate(self.is_attn) if a]
        self.gdn_layers = [i for i, a in enumerate(self.is_attn) if not a]

        # ---- hyper-connections ------------------------------------------
        self.hc_count = cfg.hc_count
        self.hc_lowrank = cfg.hc_lowrank
        self.stream = self.hc_count * self.hidden
        live = self.hc_lowrank + self.hc_count
        self.hc_first_rows = -(-live // _HC_FIRST_ALIGN) * _HC_FIRST_ALIGN

        # ---- RoPE (partial, neox pairs, interleaved mRoPE) -----------------
        self.head_dim = cfg.head_dim
        rope = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None)
        self.theta = float(rope["rope_theta"])
        partial = float(rope.get("partial_rotary_factor", cfg.partial_rotary_factor))
        self.rotary_dim = int(self.head_dim * partial)
        section = tuple(int(s) for s in rope["mrope_section"])
        assert len(section) == 3 and sum(section) == self.rotary_dim // 2, (
            f"mrope_section {section} does not split the {self.rotary_dim // 2} rotary pairs"
        )
        self.mrope_section = section
        # Rows of the fp32 cos|sin table both ropes and the index compression read: every
        # position the built-in's table holds (`max_position_embeddings`, what an unset
        # `max_seq_len` resolves to) or the engine's `max_seq_len` where that is longer, plus the
        # rows a verify step's draft positions run past a request's last token, twice (the
        # overlap scheduler's widening).
        max_seq_len = getattr(model_config, "max_seq_len", None) or 0
        self.rope_rows = max(max_seq_len, cfg.max_position_embeddings) + 2 * _pool.MAX_VERIFY_WIDTH

        # ---- QSA sparse index ----------------------------------------------
        self.index_heads = cfg.indexer_n_heads
        self.index_kv_heads = cfg.indexer_kv_heads
        self.index_head_dim = cfg.indexer_head_dim
        self.token_topk = cfg.indexer_budget
        self.compress_ratio = cfg.indexer_compress_ratio
        self.block_topk = self.token_topk // self.compress_ratio
        # Dense-attention cutoff: QSA resolves max(token_topk, seq_len_threshold); checked
        # against the engine's value because the CUDA-graph runner splits its short and long
        # decode families on it.
        self.dense_threshold = self.token_topk
        sparse_cfg = getattr(model_config, "sparse_attention_config", None)
        assert getattr(sparse_cfg, "algorithm", None) == "qsa", (
            f"this ModelCore is a QSA sparse-attention assembly and the engine resolved "
            f"sparse_attention_config={sparse_cfg!r}; QSA is this architecture's own default"
        )
        qsa_params = sparse_cfg.to_sparse_params(pretrained_config=cfg)
        assert (
            qsa_params.index_n_heads,
            qsa_params.index_kv_heads,
            qsa_params.index_head_dim,
            qsa_params.token_topk,
            qsa_params.compress_ratio,
        ) == (
            self.index_heads,
            self.index_kv_heads,
            self.index_head_dim,
            self.token_topk,
            self.compress_ratio,
        ), (
            f"the engine lowered the QSA index geometry to {qsa_params!r}; the side caches "
            "are sized from the engine's copy and the kernels are called with this one"
        )
        assert qsa_params.dense_seq_len_threshold == self.dense_threshold, (
            f"the engine's resolved QSA cutoff is {qsa_params.dense_seq_len_threshold} and "
            f"this forward branches at {self.dense_threshold}: the runner captures its short "
            "decode graph family at the engine's number"
        )
        # The draft layer runs its indexer on every draft step (`check_deployment` declines
        # `index_share_for_mtp_iteration`).
        assert not qsa_params.mtp_index_share, (
            "the engine resolved QSA IndexShare for the MTP draft loop; this ModelCore runs the "
            "draft layer's indexer on every draft step"
        )
        self.index_width = (self.index_heads + self.index_kv_heads) * self.index_head_dim
        # The index query's `[q | k | v]` scratch for its norm + rope; the spare head is the
        # v slot the op needs but never reads.
        self.index_scratch_width = self.index_width + self.index_head_dim
        self.softmax_scale = 1.0 / math.sqrt(self.head_dim)

        # ---- full attention: the fused input projection's row ---------------
        self.heads_q = cfg.num_attention_heads
        self.heads_kv = cfg.num_key_value_heads
        self.q_width = self.heads_q * self.head_dim
        self.kv_width = self.heads_kv * self.head_dim
        self.qkv_width = self.q_width + 2 * self.kv_width
        # `[q | k | v | gate | index q, k | v slot]`: the leading packed QKV the main norm +
        # rope rewrites in place (it addresses a row as `(Hq + Hk + Hv) * head_dim` and never
        # touches the v heads, so everything after k is "v" to it), the output gate, the index
        # projection and one spare index head (the index rope's v slot).
        self.attn_in_width = self.qkv_width + self.q_width + self.index_scratch_width
        assert self.attn_in_width % self.head_dim == 0, self.attn_in_width
        self.attn_in_tail_heads = self.attn_in_width // self.head_dim - self.heads_q - self.heads_kv
        self.index_col = self.qkv_width + self.q_width

        # ---- gated deltanet ----------------------------------------------
        self.num_k_heads = cfg.linear_num_key_heads
        self.num_v_heads = cfg.linear_num_value_heads
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel = cfg.linear_conv_kernel_dim
        # Column widths of the one GDN input projection's output: [q|k|v | z | a | b], the
        # order `gdn_decode_rows_gated_norm` reads a row in.
        self.in_proj_split = (self.conv_dim, self.value_dim, self.num_v_heads, self.num_v_heads)

        # ---- MoE ----------------------------------------------------------
        self.num_experts = cfg.num_experts
        self.topk = cfg.num_experts_per_tok
        self.moe_inter = cfg.moe_intermediate_size
        self.shared_inter = cfg.shared_expert_intermediate_size

        # ---- PLE -----------------------------------------------------------
        # One-based in the config.
        self.ple_layer = list(cfg.ple_layer_ids)[0] - 1
        self.ngram_size = cfg.ngram_size
        self.ple_dilation = self.ngram_size
        self.ngram_vocab_divisor = cfg.make_ngram_vocab_size_divisible_by
        eos = cfg.eos_token_id
        self.eos_token_id = int(eos[0] if isinstance(eos, (list, tuple)) else eos)

        # ---- the MTP module -------------------------------------------------
        # Global layer index of the draft layer: the draft manager maps it there and the weight
        # table keys it there (`l{num_hidden_layers}_mtp_*`). Its rope base is its own block's,
        # which `check_deployment` pins to the trunk's, so it reads the trunk's rope tables.
        self.mtp_layer_idx = self.num_layers
        mtp_theta = _field(getattr(cfg, "mtp", None), "rope_theta", self.theta)
        assert float(mtp_theta) == self.theta, (
            f"the MTP module's rope base is {mtp_theta} and the trunk's {self.theta}; the draft "
            "layer reads the trunk's rope tables"
        )

        # ---- the vision half (the weight table declares the tower) ---------
        vcfg = getattr(composite_config, "vision_config", None)
        assert vcfg is not None, "the composite config carries no vision_config"
        self.vision_config = vcfg
        self.image_token_id = int(composite_config.image_token_id)
        self.video_token_id = int(composite_config.video_token_id)

        # Every weight; meta-init intercepts torch.empty.
        self.w = _weights.MODEL_WEIGHTS.declare(_weights.MODEL_WEIGHTS.dims(self))

        # Derived once after load (`post_load_weights`).
        self._fused: dict | None = None
        self._cos_sin: torch.Tensor | None = None
        self._ple_scale: torch.Tensor | None = None
        # The shared expert's stream (see `_moe_block`); made after load, because a stream
        # created inside a graph capture is not capturable.
        self._side_stream: torch.cuda.Stream | None = None
        self._prefill: "PrefillTarget | None" = None
        self._decode: "DecodeTarget | None" = None
        # Everything derived from the KV cache manager (`_bind_cache_manager`).
        self._bound: _Bound | None = None
        self._binds = 0
        # Set by `begin_step`, cleared by `forward`.
        self._step_begun = False
        # The MTP module's operands (`_mtp_views`); None with speculation off.
        self._mtp: "_MtpWeights | None" = None
        # The verify step's side-cache rollback, registered with the spec worker.
        self.spec_rollback: SpeculativeRollback | None = (
            SpeculativeRollback() if self.mtp_enabled else None
        )
        # The draft layer's own bind, keyed on the manager its draft step sees.
        self._draft_bound: _DraftBound | None = None

    # ---------------------------------------------------------------- load ---

    def _layer_prefixes(self) -> list[tuple[object, str]]:
        """`(key, parameter prefix)` of every decoder layer with MoE and hyper-connections:
        the trunk's `(i, "l{i}_")` and, with MTP, the draft layer's `("mtp", "l{n}_mtp_")`."""
        layers = [(i, f"l{i}_") for i in range(self.num_layers)]
        if self.mtp_enabled:
            layers.append(("mtp", f"l{self.mtp_layer_idx}_mtp_"))
        return layers

    def _fuse_operands(self) -> dict:
        """The fused GEMM operands, each parameter it is made of rebound as its row view:
        per attention layer `[q | k | v | gate | index | pad]`; per GDN layer
        `[q | k | v | z | a | b]`; per layer the shared expert's `[gate | up | gate logit | 0]`
        and each hyper-connection's first projection `[down; block_inject; 0]`, keyed
        `(layer, tag)` (`layer` is `"mtp"` for the draft layer, a full-attention layer) and
        `"fhc"` / `"mtp_fhc"` for the stack-final mixers. `q_proj` interleaves each head's q
        rows with its gate rows, so the attention operand copies those two halves."""
        w = self.w
        fused: dict = {}
        layers = self._layer_prefixes()
        attn = [(i, f"l{i}_") for i in self.attn_layers] + layers[self.num_layers :]
        for key, p in attn:
            q = w[f"{p}q_w"].data.reshape(self.heads_q, 2, self.head_dim, self.hidden)
            q_rows = q[:, 0].reshape(self.q_width, self.hidden)
            gate_rows = q[:, 1].reshape(self.q_width, self.hidden)
            fused[(key, "attn_in")] = _fuse_rows(
                (q_rows, w[f"{p}k_w"], w[f"{p}v_w"], gate_rows, w[f"{p}idx_qk_w"]),
                self.attn_in_width,
            )
        for i in self.gdn_layers:
            fused[(i, "in_proj")] = _fuse_rows(
                (w[f"l{i}_qkv_w"], w[f"l{i}_z_w"], w[f"l{i}_a_w"], w[f"l{i}_b_w"])
            )
        for key, p in layers:
            fused[(key, "sh_gug")] = _fuse_rows(
                (w[f"{p}sh_gate_w"], w[f"{p}sh_up_w"], w[f"{p}sh_logit_w"]),
                2 * self.shared_inter + _SH_GATE_ROWS,
            )
            for tag in ("ahc", "mhc"):
                fused[(key, tag)] = _fuse_rows(
                    (w[f"{p}{tag}_down"], w[f"{p}{tag}_inject"]), self.hc_first_rows
                )
        fused["fhc"] = _fuse_rows((w["fhc_down"],), self.hc_first_rows)
        if self.mtp_enabled:
            p = f"l{self.mtp_layer_idx}_mtp_"
            fused["mtp_fhc"] = _fuse_rows((w[f"{p}fhc_down"],), self.hc_first_rows)
        return fused

    def _expert_layout(self) -> None:
        """The routed experts in the runner's BlockMajorK layout, in place of the checkpoint's
        stacks (`bf16_moe_runner.gemm{1,2}_weights_from_checkpoint`), one layer at a time, the
        draft layer's included. A stack already converted (4-D) is left, so a second post-load
        pass is a no-op."""
        w = self.w
        for _, prefix in self._layer_prefixes():
            for name, convert in (
                ("fc1_w", gemm1_weights_from_checkpoint),
                ("fc2_w", gemm2_weights_from_checkpoint),
            ):
                p = w[f"{prefix}{name}"]
                if p.dim() == 3:
                    p.data = convert(p.data)
        if w["embed"].is_cuda:
            torch.cuda.empty_cache()

    def post_load_weights(self) -> None:
        """Derive what the targets read, then build them, now that the weights are real.

        Not an override (DecoderModel has no such hook); named for the shell hook. The loader's
        post-load walk and the shell both call it: every derivation is idempotent."""
        w = self.w
        device = w["embed"].device
        self._expert_layout()
        if self._fused is None:
            self._fused = self._fuse_operands()
        # Reconcile the table height against the checkpoint's id-space tensors: an index past
        # the end is a device-side assert that poisons the process.
        table_rows = w["ple_table"].shape[0]
        used_rows = int(w["ple_offs"][-1]) + int(w["ple_vocab"][-1])
        assert used_rows <= table_rows < used_rows + self.ngram_vocab_divisor, (
            f"the n-gram table has {table_rows} rows but its per-head offsets and vocabulary "
            f"sizes address {used_rows}, padded to a multiple of {self.ngram_vocab_divisor}"
        )
        # The table is stored bf16: its gather scale is one.
        self._ple_scale = torch.ones([1, 1, 1], dtype=w["ple_table"].dtype, device=device)
        self._cos_sin = self._rope_table(device)
        if self.mtp_enabled:
            self._mtp = _mtp_views(self)
        if device.type == "cuda":
            self._side_stream = torch.cuda.Stream(device=device)
        self._prefill = PrefillTarget(self)
        self._decode = DecodeTarget(self)

    def _rope_table(self, device) -> torch.Tensor:
        """The rope table both planes' norm + rope and the index compression read:
        `[rope_rows, rotary_dim]` fp32, the cos block then the sin block of the rotary pairs.

        Built by the engine's own table builder, the one the built-in implementation's rope
        and QSA indexer read (`RopeEmbeddingUtils.create_sinusoidal_positions_for_attention_plugin`:
        fp32 inverse frequencies and fp32 angles), so every row is the built-in's bit for bit;
        past position 32768 the angle's rounding is what the two would otherwise differ by."""
        rows, pairs = self.rope_rows, self.rotary_dim // 2
        _, packed = RopeEmbeddingUtils.create_sinusoidal_positions_for_attention_plugin(
            rows, self.rotary_dim, self.theta
        )
        # `[rows, pairs, (cos, sin)]` to `[rows, (cos | sin) x pairs]`.
        table = torch.from_numpy(packed).reshape(rows, pairs, 2).transpose(1, 2)
        return table.reshape(rows, self.rotary_dim).to(device).contiguous()

    # ---------------------------------------------------------------- bind ---

    def _bind_cache_manager(self, md, position_ids) -> None:
        """Bind the pool views of the step's KV cache manager, checked against the geometry
        the weights declare.

        Keyed on the manager, not a first-forward flag: capacity estimation builds a
        throwaway manager and then the real one on the same module, and a view held across
        the swap dangles silently. The contract checks re-run on every bind."""
        cm = md.kv_cache_manager
        assert cm is not None, "a paged KV cache is required"
        assert not (self._binds and torch.cuda.is_current_stream_capturing()), (
            f"the KV cache manager changed to {type(cm).__name__} during CUDA graph capture"
        )
        self._binds += 1
        missing = [name for name in _QSA_FIELDS if not hasattr(md, name)]
        assert not missing, (
            f"metadata fields missing: {missing}; the engine did not select QSA metadata"
        )
        assert position_ids.dtype == torch.int32, position_ids.dtype
        assert position_ids.dim() == 3 and position_ids.shape[0] == _QSA_POSITION_AXES, (
            f"expected the [{_QSA_POSITION_AXES}, 1, T] mRoPE position buffer, got "
            f"{tuple(position_ids.shape)}"
        )
        pools = {row[0] for row in md.host_kv_cache_pool_mapping.tolist()}
        assert pools <= {0, 1}, (
            f"KV addressing over {len(pools)} pools is not certified; layer->pool ids "
            f"{sorted(pools)}"
        )
        cfg = self.model_config.pretrained_config
        g = _pool.pool_geometry(
            cfg, tokens_per_block=md.tokens_per_block, dtype=self.w["embed"].dtype
        )
        # `qsa_topk_indices` rows are addressed as `block_topk`-wide rows.
        assert md.qsa_topk_indices.shape[1] == self.block_topk, (
            f"the engine sized the QSA selection buffer {md.qsa_topk_indices.shape[1]} wide "
            f"and this ModelCore selects {self.block_topk} blocks per row"
        )
        mm = md.mamba_metadata
        assert mm is not None and mm is not False, (
            "attn_metadata.mamba_metadata is absent: the runtime allocated no recurrent-state pool"
        )
        mm_missing = [name for name in _MAMBA_FIELDS if not hasattr(mm, name)]
        assert not mm_missing, f"mamba metadata fields missing: {mm_missing}"
        rank_pools = _pool.take_pools(cm, g, _pool.pool_layers(cfg))
        # No sliding window: the targets pass `max_seq_len` as the window.
        windows = cm.max_attention_window_vec
        attn_windows = {windows[off] for off in rank_pools.pool_idx.values()}
        assert attn_windows <= {None, md.max_seq_len}, (
            f"the attention layers' pool windows are {sorted(map(repr, attn_windows))}; a "
            "sliding window is not implemented here"
        )
        assert md.effective_beam_width == 1, "beam search is not implemented"
        assert md.cache_indirection is None, "beam search is not implemented"
        assert not md.is_cross, "cross attention is not implemented"
        verify = None
        if self.mtp_enabled:
            verify = _pool.take_verify_pools(cm, g, rank_pools, self.max_draft_len)
            _pool.require(
                cm,
                ("gdn_replay_partitioned", "use_gdn_cached_replay_all_layer_commit"),
                "hands the cached replay work items exactly when the manager commits all layers",
            )
            # Static for the manager's lifetime: every attention layer's index-K plane, which a
            # verify step's rollback gathers and restores.
            self.spec_rollback.set_index_planes(
                [rank_pools.index_cache[i] for i in self.attn_layers]
            )
        first_attn, first_gdn = self.attn_layers[0], self.gdn_layers[0]
        replay = (
            ""
            if verify is None
            else f", {verify.replay.prev_num_accepted_tokens.shape[0]} GDN replay slots"
        )
        print(
            f"modeling_v2 qwen4_35b_a3b_bf16 target: binds "
            f"{rank_pools.kv[first_attn].k.shape[0]} K/V pages, "
            f"{rank_pools.index_cache[first_attn].shape[0]} QSA index pages, "
            f"{rank_pools.conv[first_gdn].shape[0]} recurrent-state slots and "
            f"{rank_pools.ple_state[0].shape[0]} PLE slots{replay} (bind {self._binds})",
            flush=True,
        )
        self._bound = _Bound(cm, rank_pools, verify)

    def _draft_step_bind(self, md) -> _pool.DraftPools:
        """The draft layer's views in this draft step's manager, bound the first time a step
        sees that manager and checked on every call: the worker swaps the manager and the page
        tables in for the draft loop, and a page table still decoding the trunk's would read and
        write the trunk's pages. Never first bound under capture: the runner runs every captured
        batch shape eagerly first."""
        cm = md.kv_cache_manager
        assert cm is not None, "a paged KV cache is required"
        assert cm is not self._bound.cm, (
            "the draft step was handed the trunk's KV cache manager; at tp1 the engine gives the "
            "MTP layer a draft manager of its own (should_use_separate_draft_kv_cache)"
        )
        assert md.qsa_block_table is getattr(md, "qsa_draft_block_table", None), (
            "the draft step runs on the draft KV cache manager but qsa_block_table is not that "
            "manager's table: the engine's QSA metadata did not swap its page table in"
        )
        if self._draft_bound is None or cm is not self._draft_bound.cm:
            assert not torch.cuda.is_current_stream_capturing(), (
                f"the draft layer is not bound to KV cache manager {type(cm).__name__} and CUDA "
                "graph capture is active"
            )
            g = _pool.pool_geometry(
                self.model_config.pretrained_config,
                tokens_per_block=md.tokens_per_block,
                dtype=self.w["embed"].dtype,
            )
            draft = _pool.take_draft_pools(cm, g, self.mtp_layer_idx)
            print(
                f"modeling_v2 qwen4_35b_a3b_bf16 target: binds the draft layer to "
                f"{type(cm).__name__}: {draft.kv.k.shape[0]} K/V pages, "
                f"{draft.index_cache.shape[0]} QSA index pages",
                flush=True,
            )
            self._draft_bound = _DraftBound(cm, draft)
        draft = self._draft_bound.pools
        window = cm.max_attention_window_vec[draft.pool_idx]
        assert window is None or window == md.max_seq_len, (
            f"the MTP layer's pool window is {window!r} but this call passes max_seq_len "
            f"{md.max_seq_len} as the attention window; a sliding window is not implemented"
        )
        return draft

    # -------------------------------------------------------------- forward ---

    @property
    def mtp_layer_cls(self) -> type:
        """The MTP layer this ModelCore drafts with (the shell's `DraftModel` holds one), in
        place of the built-in one the drafter would build for the checkpoint's model type."""
        return MTPLayer

    def _select_target(self, attn_metadata) -> "PrefillTarget | DecodeTarget":
        """Which target runs this step: decode if `num_contexts == 0`, else prefill."""
        return self._decode if attn_metadata.num_contexts == 0 else self._prefill

    def begin_step(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None,
        position_ids: torch.IntTensor | None,
        inputs_embeds: torch.FloatTensor | None = None,
        lora_params: dict | None = None,
        spec_metadata=None,
    ) -> None:
        """Check what holds for every step, bind the cache manager, choose the target and
        let the prefill target prepare the step. The shell calls it before `forward`, on
        every step. `inputs_embeds` is the token embedding with the step's vision rows spliced
        in (`_splice_vision`) when the step carries media, else None; `input_ids` are the
        prompt's own ids either way."""
        assert self._prefill is not None and self._decode is not None, (
            "load_weights must run before forward"
        )
        assert position_ids is not None
        assert isinstance(attn_metadata, TrtllmAttentionMetadata)
        assert lora_params is None, "LoRA is not implemented by this ModelCore"
        # The PLE layer hashes token ids, so they are required on every step.
        assert input_ids is not None, "this ModelCore's PLE layer hashes token ids"
        # `spec_metadata` is present exactly when drafting. One-model MTP-Eagle captures no
        # trunk layer, so the trunk owes no capture hook.
        assert (spec_metadata is not None) == self.mtp_enabled, (
            f"spec_metadata {'arrived' if spec_metadata is not None else 'is absent'} but the "
            f"model was built with mtp_enabled={self.mtp_enabled}; the draft path and the "
            "weights it loads are decided at construction"
        )
        if self._bound is None or attn_metadata.kv_cache_manager is not self._bound.cm:
            self._bind_cache_manager(attn_metadata, position_ids)
        target = self._select_target(attn_metadata)
        if target is self._prefill:
            target.prepare(attn_metadata, input_ids, position_ids, spec_metadata)
        else:
            assert inputs_embeds is None, "a generation-only step carries vision rows"
        self._step_begun = True

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        lora_params: dict | None = None,
        **kwargs,
    ):
        """Run the step `begin_step` prepared on the target it chose. Returns the `[T, hidden]`
        stack-final mix that `lm_head` reads; under speculation the pair `(final, hc)`, `hc`
        the `[T, hc_count * hidden]` stream the MTP module reads."""
        assert self._step_begun, (
            "the shell calls begin_step before every forward; this forward has no prepared step"
        )
        self._step_begun = False
        return self._select_target(attn_metadata).forward(
            attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )


# --------------------------------------------------------------- weight views ---


class _LayerWeights(NamedTuple):
    """One trunk layer's weights as the views the ops read (GEMM operands are `.t()` views).
    Attention fields are None on a Gated-DeltaNet layer and vice versa."""

    ahc_norm: torch.Tensor
    ahc_first: torch.Tensor
    ahc_up: torch.Tensor
    mhc_norm: torch.Tensor
    mhc_first: torch.Tensor
    mhc_up: torch.Tensor
    attn_in: torch.Tensor | None
    o: torch.Tensor | None
    q_norm: torch.Tensor | None
    k_norm: torch.Tensor | None
    idx_qn: torch.Tensor | None
    idx_kn: torch.Tensor | None
    in_proj: torch.Tensor | None
    out: torch.Tensor | None
    conv_w: torch.Tensor | None
    a_log: torch.Tensor | None
    dt_bias: torch.Tensor | None
    gnorm: torch.Tensor | None
    router: torch.Tensor
    # The routed experts in the runner's layout: `[E, H / 64, 2I, 64]` and `[E, I / 64, H, 64]`.
    fc1_w: torch.Tensor
    fc2_w: torch.Tensor
    # `[gate | up | gate logit | 0]` (`_SH_GATE_ROWS`), and the down projection.
    sh_gug: torch.Tensor
    sh_dn: torch.Tensor


def _layer_views(core: Qwen435bA3bBf16Core) -> list[_LayerWeights]:
    """Every trunk layer's `_LayerWeights`, read off the realized and fused weights."""
    w, fused = core.w, core._fused
    layers = []
    for i in range(core.num_layers):
        attn: dict = dict(attn_in=None, o=None, q_norm=None, k_norm=None, idx_qn=None, idx_kn=None)
        gdn: dict = dict(in_proj=None, out=None, conv_w=None, a_log=None, dt_bias=None, gnorm=None)
        if core.is_attn[i]:
            attn = dict(
                attn_in=fused[(i, "attn_in")].t(),
                o=w[f"l{i}_o_w"].t(),
                q_norm=w[f"l{i}_q_norm"],
                k_norm=w[f"l{i}_k_norm"],
                idx_qn=w[f"l{i}_idx_qn"],
                idx_kn=w[f"l{i}_idx_kn"],
            )
        else:
            gdn = dict(
                in_proj=fused[(i, "in_proj")].t(),
                out=w[f"l{i}_out_w"].t(),
                # [conv_dim, 1, width] -> [conv_dim, width]: a view (unit width stride).
                conv_w=w[f"l{i}_conv_w"].reshape(core.conv_dim, core.conv_kernel),
                # fp32 as loaded (`weights.GATING_DTYPE`): the delta-rule entries index them as
                # `ptr + head`.
                a_log=w[f"l{i}_A_log"],
                dt_bias=w[f"l{i}_dt_bias"],
                gnorm=w[f"l{i}_gnorm"],
            )
        layers.append(
            _LayerWeights(
                ahc_norm=w[f"l{i}_ahc_norm"],
                ahc_first=fused[(i, "ahc")].t(),
                ahc_up=w[f"l{i}_ahc_up"].t(),
                mhc_norm=w[f"l{i}_mhc_norm"],
                mhc_first=fused[(i, "mhc")].t(),
                mhc_up=w[f"l{i}_mhc_up"].t(),
                **attn,
                **gdn,
                router=w[f"l{i}_router"].t(),
                fc1_w=w[f"l{i}_fc1_w"],
                fc2_w=w[f"l{i}_fc2_w"],
                sh_gug=fused[(i, "sh_gug")].t(),
                sh_dn=w[f"l{i}_sh_down_w"].t(),
            )
        )
    return layers


class _StackWeights(NamedTuple):
    """The weights outside the layer loop: the stack-final mixer (this checkpoint's final
    norm) and the PLE side path."""

    fhc_norm: torch.Tensor
    fhc_first: torch.Tensor
    fhc_up: torch.Tensor
    ple_key: torch.Tensor
    ple_val: torch.Tensor
    ple_nk_w: torch.Tensor
    ple_nq_w: torch.Tensor
    ple_nc_w: torch.Tensor
    ple_conv_w: torch.Tensor
    ple_mult: torch.Tensor
    ple_vocab: torch.Tensor
    ple_offs: torch.Tensor
    ple_table: torch.Tensor
    ple_scale: torch.Tensor


def _stack_views(core: Qwen435bA3bBf16Core) -> _StackWeights:
    w = core.w
    return _StackWeights(
        fhc_norm=w["fhc_norm"],
        fhc_first=core._fused["fhc"].t(),
        fhc_up=w["fhc_up"].t(),
        ple_key=w["ple_key_w"].t(),
        ple_val=w["ple_val_w"].t(),
        # The three PLE norm weights whole: the fused tail normalizes each stream inside one
        # program.
        ple_nk_w=w["ple_nk"],
        ple_nq_w=w["ple_nq"],
        ple_nc_w=w["ple_nc"],
        ple_conv_w=w["ple_conv_w"],
        ple_mult=w["ple_mult"],
        ple_vocab=w["ple_vocab"],
        ple_offs=w["ple_offs"],
        ple_table=w["ple_table"],
        ple_scale=core._ple_scale,
    )


class _MtpWeights(NamedTuple):
    """The MTP module's weights (keyed at its layer index, `num_hidden_layers`) as the views the
    ops read. `layer` is its decoder layer, a full-attention layer in the trunk's `_LayerWeights`
    form; the rest is the front end and the module's stack-final mixer (its `shared_head`).
    `unit_inject` is the front end's per-stream `x_h + x_e` as the first site's injection at unit
    weight."""

    layer: _LayerWeights
    pre_e_norm: torch.Tensor  # [hidden]: gemma RMS over the next token's embedding
    pre_h_norm: torch.Tensor  # [hc_count * hidden]: one gemma RMS over the whole residual
    fc_e: torch.Tensor
    fc_h: torch.Tensor
    unit_inject: torch.Tensor  # [max_num_tokens, hc_count] ones
    fhc_norm: torch.Tensor
    fhc_first: torch.Tensor
    fhc_up: torch.Tensor


def _mtp_views(core: Qwen435bA3bBf16Core) -> _MtpWeights:
    """Built after `_fuse_operands`, whose `"mtp"` operands it reads."""
    w, fused = core.w, core._fused
    p = f"l{core.mtp_layer_idx}_mtp_"
    layer = _LayerWeights(
        ahc_norm=w[f"{p}ahc_norm"],
        ahc_first=fused[("mtp", "ahc")].t(),
        ahc_up=w[f"{p}ahc_up"].t(),
        mhc_norm=w[f"{p}mhc_norm"],
        mhc_first=fused[("mtp", "mhc")].t(),
        mhc_up=w[f"{p}mhc_up"].t(),
        attn_in=fused[("mtp", "attn_in")].t(),
        o=w[f"{p}o_w"].t(),
        q_norm=w[f"{p}q_norm"],
        k_norm=w[f"{p}k_norm"],
        idx_qn=w[f"{p}idx_qn"],
        idx_kn=w[f"{p}idx_kn"],
        in_proj=None,
        out=None,
        conv_w=None,
        a_log=None,
        dt_bias=None,
        gnorm=None,
        router=w[f"{p}router"].t(),
        fc1_w=w[f"{p}fc1_w"],
        fc2_w=w[f"{p}fc2_w"],
        sh_gug=fused[("mtp", "sh_gug")].t(),
        sh_dn=w[f"{p}sh_down_w"].t(),
    )
    fc_h = w[f"{p}fc_h"]
    return _MtpWeights(
        layer=layer,
        pre_e_norm=w[f"{p}pre_e_norm"],
        pre_h_norm=w[f"{p}pre_h_norm"],
        fc_e=w[f"{p}fc_e"].t(),
        fc_h=fc_h.t(),
        unit_inject=torch.ones(
            [core.max_num_tokens, core.hc_count], dtype=fc_h.dtype, device=fc_h.device
        ),
        fhc_norm=w[f"{p}fhc_norm"],
        fhc_first=fused["mtp_fhc"].t(),
        fhc_up=w[f"{p}fhc_up"].t(),
    )


# ------------------------------------------------------------- shared blocks ---


def _hc_first(core, normed, first, with_inject):
    """A hyper-connection mixer's first half: the first projection over `[down; block_inject;
    0]` as fp32 logits, then the SiLU and injection activations. Returns `(low, inject)`;
    `inject` is None without `with_inject`."""
    logits = cublas_mm(normed, first, None, torch.float32)
    return qwen4_exp_hc_lowrank_act(
        logits, core.hc_lowrank, core.hc_count, with_inject, normed.dtype
    )


def _hc_mixer(core, normed, first, up, with_inject):
    """One hyper-connection mixer from the site's normed stream: `_hc_first`, then the up
    projection with the sigmoid gate and the stream mean in its epilogue. Returns
    `(mixed, inject)`; `inject` is None without `with_inject` (the stack-final mixer)."""
    low, inject = _hc_first(core, normed, first, with_inject)
    return qwen4_exp_hc_up_gate_mean(low, up, normed, core.hc_count), inject


def _shared_expert(core, x, L: _LayerWeights) -> tuple:
    """The shared expert and its per-token gate logit over `x`: `(shared, gate_logits)`. One
    GEMM forms gate|up and the gate logit (`sh_gug`'s extra rows)."""
    gug = cublas_mm(x, L.sh_gug)
    shared = cublas_mm(silu_and_mul_rows(gug, core.shared_inter), L.sh_dn)
    return shared, gug[:, 2 * core.shared_inter : 2 * core.shared_inter + 1]


def _routed_experts(core, x, L: _LayerWeights) -> torch.Tensor:
    """The routed experts over every row of `x`, finalized: the router's bf16 logits, then the
    runner entered with them (its own Renormalize routing, SwiGLU, the routing-weighted
    combine). Every step is row-wise, so `x` runs in chunks of the runner's certified rows."""
    rows = x.shape[0]
    parts = []
    for lo in range(0, rows, _MOE_MAX_ROWS):
        chunk = x[lo : min(rows, lo + _MOE_MAX_ROWS)]
        parts.append(
            bf16_moe_runner(
                cublas_mm(chunk, L.router),
                chunk,
                L.fc1_w,
                L.fc2_w,
                core.num_experts,
                core.topk,
                core.moe_inter,
                True,
            )
        )
    return parts[0] if len(parts) == 1 else torch.cat(parts, 0)


def _moe_block(core, x, L: _LayerWeights) -> tuple:
    """One MoE layer, left uncombined: `(routed, gate_logits, shared)`. The next
    `qwen4_exp_hc_inject_norm` forms `routed + sigmoid(gate_logits) * shared` inside its
    kernel. The shared expert runs on the core's side stream, concurrently with the routed
    path, and joins it before this returns."""
    main = torch.cuda.current_stream()
    side = core._side_stream
    # Fork: the side stream reads `x` only after everything queued on `main` so far. What it
    # allocates is consumed on `main` after the join below.
    side.wait_stream(main)
    with torch.cuda.stream(side):
        shared, gate_logits = _shared_expert(core, x, L)
    routed = _routed_experts(core, x, L)
    main.wait_stream(side)
    return routed, gate_logits, shared


def _attn_in_heads(core, proj):
    """The main q, k and v heads of the fused attention projection's output `proj`
    `[T, attn_in_width]`, as `[T, heads, head_dim]` views."""
    q, k, v, _ = torch.split(
        torch.reshape(proj, [proj.shape[0], core.attn_in_width // core.head_dim, core.head_dim]),
        [core.heads_q, core.heads_kv, core.heads_kv, core.attn_in_tail_heads - core.heads_kv],
        1,
    )
    return q, k, v


def _packed_q(core, qkv):
    """The query heads `[T, heads_q, head_dim]` of the compact `[T, qkv_width]` packed QKV."""
    heads = core.heads_q + 2 * core.heads_kv
    return torch.reshape(qkv, [qkv.shape[0], heads, core.head_dim])[:, : core.heads_q]


def _attention_rope(core, proj, index_scratch, L: _LayerWeights, pos3) -> None:
    """Both planes' gemma norm + rope in one launch, over the fp32 cos|sin table at every
    position the engine admits. The main q/k heads in place on the fused projection row; the
    index query read from the row's index columns, normalized and rotated into the q slots of
    the index scratch (`_index_query`). Both planes rotate with the 3-D interleaved mRoPE (the
    built-in's, on the index plane too). The raw index key stays in `proj` for the index
    plane's store; the scratch's k and v slots are not written."""
    qwen4_exp_qk_norm_rope(
        proj,
        _index_query(core, index_scratch),
        pos3,
        core._cos_sin,
        L.q_norm,
        L.k_norm,
        L.idx_qn,
        num_heads_q=core.heads_q,
        num_heads_k=core.heads_kv,
        head_dim=core.head_dim,
        index_heads=core.index_heads,
        index_head_dim=core.index_head_dim,
        index_q_col=core.index_col,
        rotary_dim=core.rotary_dim,
        eps=core.eps,
        mrope_section1=core.mrope_section[1],
        mrope_section2=core.mrope_section[2],
        index_mrope_section1=core.mrope_section[1],
        index_mrope_section2=core.mrope_section[2],
    )


def _index_query(core, index_scratch):
    """The normalized, rotated index query `[T, index_heads, index_head_dim]`: the q slots
    of the index scratch."""
    rows = index_scratch.shape[0]
    return torch.split(
        torch.reshape(
            index_scratch,
            [rows, core.index_heads + 2 * core.index_kv_heads, core.index_head_dim],
        ),
        [core.index_heads, core.index_kv_heads, core.index_kv_heads],
        1,
    )[0]


def _index_plane(core, proj, i, L: _LayerWeights, qsa, planes=None) -> None:
    """The QSA index branch of attention layer `i`: store the raw index key and the 3-D
    positions of `proj`'s rows into the paged index and position planes, then compress every
    group this step completes (mean of `compress_ratio` raw keys, the index k norm, the 3-D
    interleaved mRoPE at the group's first position). The raw key is stored before anything
    normalizes or rotates it, because the compression applies both itself. `planes` is
    `(index plane, position plane)` of the draft layer in its own manager; None means trunk
    layer `i`'s in the trunk's."""
    req_idx, logical, block_table, tokens_per_block, coords = qsa
    rows = proj.shape[0]
    token_k = torch.split(
        torch.reshape(
            proj[:, core.index_col : core.index_col + core.index_scratch_width],
            [rows, core.index_scratch_width // core.index_head_dim, core.index_head_dim],
        ),
        [core.index_heads, core.index_kv_heads, 1],
        1,
    )[1]
    if planes is None:
        pools = core._bound.pools
        planes = (pools.index_cache[i], pools.position_cache)
    index_cache, position_cache = planes
    qsa_paged_index_store(
        token_k,
        coords,
        index_cache,
        position_cache,
        req_idx,
        logical,
        block_table,
        tokens_per_block,
    )
    qsa_prefill_compress(
        logical_positions=logical,
        request_indices=req_idx,
        block_table=block_table,
        index_cache=index_cache,
        position_cache=position_cache,
        k_norm_weight=L.idx_kn,
        cos_sin=core._cos_sin,
        eps=core.eps,
        tokens_per_block=tokens_per_block,
        compress_ratio=core.compress_ratio,
        mrope_section=core.mrope_section,
    )


def _selection(
    core, scores, visible_blocks, logical, seq_lens_q, topk_indices, row_starts, out, live_cols=None
):
    """The selected token indices of `scores`' rows into `out` `[rows, token_topk +
    compress_ratio - 1]`: each row's canonical top-`block_topk` groups of its window (the
    exact top-k, then the canonical rewrite: the groups strictly above the budget's last
    score, then the highest-index ties, ascending, `-1` last), expanded to tokens. QSA's row
    starts are zero, so window-local and table indices agree. The rewrite reads only the
    columns of each row's window; a caller that knows a host-side bound on the windows passes
    it as `live_cols`."""
    qsa_topk_select(scores, row_starts, visible_blocks, topk_indices, index_topk=core.block_topk)
    if live_cols is not None:
        scores = scores[:, :live_cols]
    qsa_canonical_selection(scores, row_starts, visible_blocks, topk_indices)
    out.copy_(
        qsa_expand_block_indices(
            topk_indices,
            logical,
            seq_lens_q,
            compress_ratio=core.compress_ratio,
            token_topk=core.token_topk,
        )
    )


def _score_and_select(
    core,
    index_cache,
    q_index,
    block_table,
    logical,
    req_idx,
    tokens_per_block: int,
    parts,
    visible_blocks,
    seq_lens_q,
    topk_indices,
    row_starts,
    selected,
    live_cols,
) -> None:
    """Score each part's rows against the index cache and select into their rows of
    `selected` (`_selection`). A part is `(lo, hi, context_rows)`: a step's context rows score
    as query tiles, its generation rows row by row. A part's rows go in chunks of fewer than
    `_SCORE_TABLE_ELEMENTS / columns` rows; a row's scores and selection read only that row's
    query, position and request, so the chunks select what one call would."""
    columns = block_table.shape[1] * tokens_per_block // core.compress_ratio
    chunk = max(1, (_SCORE_TABLE_ELEMENTS - 1) // columns)
    for lo, hi, context_rows in parts:
        for a in range(lo, hi, chunk):
            b = min(a + chunk, hi)
            scores = qsa_paged_index_scores(
                q=q_index[a:b],
                index_cache=index_cache,
                block_table=block_table,
                query_positions=logical[a:b],
                request_indices=req_idx[a:b],
                tokens_per_block=tokens_per_block,
                compress_ratio=core.compress_ratio,
                only_visible_blocks=True,
                context_rows=context_rows,
            )
            _selection(
                core,
                scores,
                visible_blocks[a:b],
                logical[a:b],
                seq_lens_q[a:b],
                topk_indices[a:b],
                row_starts[a:b],
                selected[a:b],
                live_cols,
            )


def _sparse_gqa(core, kv, q, block_table, selected, request_indices, tpb, query_positions):
    """Sparse GQA over the layer's bf16 paged pool at the selected tokens. `query_positions`
    is a context row's bound on its scan (the prefill pair with `compress_ratio`), or None for
    generation rows."""
    return qsa_paged_sparse_gqa(
        q=q,
        k_cache=kv.k,
        v_cache=kv.v,
        block_table=block_table,
        selected_tokens=selected,
        request_indices=request_indices,
        tokens_per_block=tpb,
        softmax_scale=core.softmax_scale,
        query_positions=query_positions,
        compress_ratio=None if query_positions is None else core.compress_ratio,
        output_gate=None,
    )


def _copy_positions(position_ids: torch.Tensor) -> torch.Tensor:
    """A fresh contiguous int32 `[3, N]` copy of the step's mRoPE positions (the engine hands
    a slice of a larger buffer, whose row stride the rope rejects)."""
    pos3 = torch.empty(
        [_QSA_POSITION_AXES, position_ids.numel() // _QSA_POSITION_AXES],
        dtype=torch.int32,
        device=position_ids.device,
    )
    pos3.copy_(torch.reshape(position_ids, [_QSA_POSITION_AXES, -1]))
    return pos3


def _step_args(md: TrtllmAttentionMetadata, num_contexts, num_ctx_tokens) -> dict:
    """thop_attention's batch state off the prepared metadata. Tensors are engine-owned
    persistent buffers refreshed in place; Python ints are per-capture constants."""
    return dict(
        sequence_length=md.kv_lens_cuda_runtime,
        host_past_key_value_lengths=md.kv_lens_runtime,
        host_total_kv_lens=md.host_total_kv_lens,
        context_lengths=md.prompt_lens_cuda_runtime,
        host_context_lengths=md.prompt_lens_cpu_runtime,
        host_request_types=md.host_request_types_runtime,
        kv_cache_block_offsets=md.kv_cache_block_offsets,
        host_kv_cache_pool_pointers=md.host_kv_cache_pool_pointers,
        host_kv_cache_pool_mapping=md.host_kv_cache_pool_mapping,
        workspace=md.effective_workspace,
        tokens_per_block=md.tokens_per_block,
        max_num_requests=md.max_num_requests,
        max_context_length=md.max_context_length,
        max_seq_len=md.max_seq_len,
        # No sliding window: the full admitted length on every attention layer.
        attention_window_size=md.max_seq_len,
        num_contexts=num_contexts,
        num_ctx_tokens=num_ctx_tokens,
        trtllm_gen_jit_warmup=md.trtllm_gen_jit_warmup,
        use_paged_context_fmha=md.use_paged_context_fmha,
        beam_width=md.effective_beam_width,
        cache_indirection=md.cache_indirection,
        block_ids_per_seq=md.block_ids_per_seq,
        max_context_q_len_override=md.max_context_q_len_override,
        is_cross=md.is_cross,
        is_spec_decoding_enabled=md.is_spec_decoding_enabled,
        use_spec_decoding=md.use_spec_decoding,
        is_spec_dec_tree=md.is_spec_dec_tree,
        spec_decoding_generation_lengths=md.spec_decoding_generation_lengths,
        spec_decoding_position_offsets=get_spec_decoding_position_offsets(md),
        spec_decoding_packed_mask=md.spec_decoding_packed_mask,
        spec_decoding_bl_tree_mask_offset=md.spec_decoding_bl_tree_mask_offset,
        spec_decoding_bl_tree_mask=md.spec_decoding_bl_tree_mask,
        spec_decoding_target_max_draft_tokens=md.max_total_draft_tokens,
        spec_bl_tree_first_sparse_mask_offset_kv=md.spec_bl_tree_first_sparse_mask_offset_kv,
        num_sparse_topk=md.num_sparse_topk,
        flash_mla_tile_scheduler_metadata=md.flash_mla_tile_scheduler_metadata,
        flash_mla_num_splits=md.flash_mla_num_splits,
        max_num_sequences=md.max_num_sequences,
        force_prepare_spec_dec_tree_mask=md.force_prepare_spec_dec_tree_mask,
    )


def _verify_rows(core, spec_metadata, num_seqs: int, num_rows: int) -> tuple[int, bool]:
    """`(p, is_verify)` of a step's generation part: `num_rows` rows over `num_seqs`
    generation sequences, `p` per sequence -- 1 without speculation, else
    `runtime_draft_len + 1`. Host ints of the metadata, constants of a captured step. A draft
    step passes no `spec_metadata`: its rows are checked for shape only."""
    p = num_rows // num_seqs if num_seqs else 1
    assert p * num_seqs == num_rows, (
        f"{num_rows} generation rows do not divide over {num_seqs} generation sequences; a "
        "ragged per-sequence draft length can be expressed neither to the attention call nor "
        "to the multi-token recurrence"
    )
    assert core.mtp_enabled or p == 1, (
        f"{num_rows} generation rows over {num_seqs} generation sequences with speculation "
        "off; the base path implements one query token per generation sequence"
    )
    is_verify = spec_metadata is not None and num_seqs > 0 and p > 1
    if spec_metadata is not None and num_seqs > 0:
        declared = spec_metadata.runtime_draft_len + 1
        assert p == declared, (
            f"the batch carries {p} query rows per generation sequence but the worker's "
            f"runtime_draft_len says {declared}; the per-step conv snapshots and the replay "
            "history are sized from the second and written from the first"
        )
    if is_verify:
        width = core._bound.verify.replay.replay_step_width
        assert p == width, (
            f"a verify step of {p} rows a request; the cached replay runs {width} (no dynamic "
            "draft length)"
        )
    return p, is_verify


def _verify_state(core, mm, num_decodes: int, num_prefills: int = 0) -> tuple:
    """What a verify step's `_gdn_verify` reads besides the layer: the rows
    `update_mamba_states` promotes the conv windows from, the replay's work items and write
    counts, whether the kernel leaves its commit to the manager's all-layer commit, and the
    generation rows' replay slots (behind `num_prefills` context rows). Work items go to the
    kernel exactly when the manager runs its all-layer commit after the step -- the stock
    Gated-DeltaNet layer's condition (`gdn_replay_partitioned`), so a wrap is committed once."""
    cm = core._bound.cm
    verify = core._bound.verify
    assert verify is not None, "the trunk's bind took no verify buffers"
    partitioned = cm.gdn_replay_partitioned(num_decodes)
    all_layer = partitioned and bool(cm.use_gdn_cached_replay_all_layer_commit)
    work_items = mm.replay_work_items[:num_decodes] if partitioned else None
    n_writes = mm.replay_n_writes if partitioned else None
    replay_indices = mm.replay_state_indices[num_prefills : num_prefills + num_decodes]
    return (
        verify.state_indices[:num_decodes],
        work_items,
        n_writes,
        all_layer,
        replay_indices,
    )


def _gdn_verify(core, mq, a, b, i, L, si_d, n, p, verify) -> torch.Tensor:
    """The recurrent half of a verify step: `n` generation sequences of `p` rows, written so
    that the accepted prefix, unknown until the sampler has run, can be kept.

    The conv writes each row's window to the runtime's per-step buffer
    (`update_mamba_states` promotes the accepted one) besides advancing the pool; the cached
    replay rebuilds each slot's state from its checkpoint and pending history, runs the `p`
    rows and appends them to the history, so rejected rows cost nothing to undo. `mq` is the
    `[n * p, conv_dim]` q|k|v column view of the input projection, `a` and `b` its raw gate
    columns: the kernel applies `A_log`, `dt_bias` and the q/k L2 norm itself, and reads the
    gates as contiguous copies. Returns `[1, n * p, num_v_heads, head_v_dim]`."""
    int_idx, work_items, n_writes, all_layer, replay_indices = verify
    pools = core._bound.pools
    vp = core._bound.verify
    # [n*p, C] -> [n, C, p]: the multi-token conv reads channel-major.
    x3 = torch.transpose(torch.reshape(mq, [n, p, core.conv_dim]), 1, 2)
    conv_out = causal_conv1d_triton_update(
        x=x3,
        conv_state=pools.conv[i],
        weight=L.conv_w,
        bias=None,
        activation="silu",
        conv_state_indices=si_d,
        pad_slot_id=_PAD_SLOT_ID,
        # Snapshots, not the accepted-token roll.
        num_accepted_tokens=None,
        intermediate_conv_window=vp.conv_windows[i],
        intermediate_state_indices=int_idx,
    )
    # Back to token-major: one contiguous copy, which the kernel reads q/k/v from directly.
    mq_out = torch.reshape(torch.transpose(conv_out, 1, 2), [n * p, core.conv_dim])
    qv, kv, vv = torch.split(mq_out, [core.key_dim, core.key_dim, core.value_dim], 1)
    old_x, old_B, old_dt = vp.history[i]
    out = fused_recurrent_gated_delta_rule_cached_replay_update(
        q=torch.reshape(qv, [n, p, core.num_k_heads, core.head_k_dim]),
        k=torch.reshape(kv, [n, p, core.num_k_heads, core.head_k_dim]),
        v=torch.reshape(vv, [n, p, core.num_v_heads, core.head_v_dim]),
        g=torch.reshape(a.contiguous(), [n, p, core.num_v_heads]),
        beta=torch.reshape(b.contiguous(), [n, p, core.num_v_heads]),
        ssm_states=pools.ssm[i],
        state_indices=si_d,
        old_u=old_x,
        old_k=old_B,
        old_G=old_dt,
        old_beta=None,
        cache_buf_idx=vp.replay.cache_buf_idx,
        prev_num_accepted_tokens=vp.replay.prev_num_accepted_tokens,
        history_size=vp.replay.replay_history_size,
        scale=None,
        use_qk_l2norm_in_kernel=True,
        A_log=L.a_log,
        dt_bias=L.dt_bias,
        launch_with_pdl=False,
        replay_work_items=work_items,
        n_writes=n_writes,
        packed_qkv=mq_out,
        use_all_layer_commit=all_layer,
        output=None,
        replay_indices=replay_indices,
    )
    return torch.reshape(out, [1, n * p, core.num_v_heads, core.head_v_dim])


def _gdn_epilogue(core, out, z, L: _LayerWeights, num_tokens: int) -> torch.Tensor:
    """The gated RMS norm (sigmoid gate, plain non-gemma weight) and the output projection."""
    o = rms_norm_gated_token_major(
        torch.reshape(out, [-1, core.head_v_dim]),
        torch.reshape(z, [num_tokens, core.num_v_heads, core.head_v_dim]),
        weight=L.gnorm,
        eps=core.eps,
        fp8_scale=None,
        gate_activation="sigmoid",
    )
    o = torch.reshape(o, [num_tokens, core.value_dim])
    return cublas_mm(o, L.out)


def _ple_segments(md, mm, batch: int, gen_p: int) -> torch.Tensor:
    """The PLE launches' per-sequence segmentation `[batch + 1]` int64. Under speculation
    `query_start_loc_long` has one row per generation sequence, so with `gen_p > 1` it is
    rebuilt from `seq_lens_cuda`, which holds the true counts during the trunk forward."""
    if gen_p == 1:
        return mm.query_start_loc_long
    return cu_seqlens_from_seq_lens(md.seq_lens_cuda[:batch], torch.int64)


def _draft_embedding(input_ids: torch.Tensor, embed_tokens: torch.Tensor) -> torch.Tensor:
    """The MTP front end's token embedding. A draft loop's first call embeds every slot of each
    generation request's accepted tokens, and under rejection sampling the slots past a
    request's accepted count hold -1 (the in-tree `Embedding` masks such ids for the same
    reason). Those rows feed nothing the step keeps: attention is causal, the worker continues
    from each request's last accepted row, and the next step's first draft call rewrites their
    cache positions. So a negative id reads row 0 instead of past the table."""
    return nn.functional.embedding(input_ids.clamp_min(0), embed_tokens)


def _mtp_front(core, M: _MtpWeights, embed_tokens, input_ids, hidden_states) -> tuple:
    """The draft layer's front end and its attention-side hyper-connection site, as the
    built-in's `Qwen4ExpMTP.forward`: `pre_fc_norm_embedding` over the next token's embedding,
    `pre_fc_norm_hidden` as one gemma RMS over the trunk's whole `[T, hc_count * hidden]`
    residual, `fc_hidden` applied to each normed stream and `fc_embedding` broadcast-added to
    every one -- the site's injection at unit weight, bitwise the bf16 add -- then the site's
    grouped norm and mixer. Returns `(x, mixed, inject)`: the layer's residual, the mixed
    attention input and its injection weights."""
    rows = hidden_states.shape[0]
    assert rows <= M.unit_inject.shape[0], (
        f"a draft step of {rows} rows exceeds max_num_tokens {M.unit_inject.shape[0]}"
    )
    e = _draft_embedding(input_ids, embed_tokens)
    x_e = cublas_mm(flashinfer_gemma_rmsnorm(e, M.pre_e_norm, core.eps), M.fc_e)
    h_n = flashinfer_gemma_rmsnorm(hidden_states, M.pre_h_norm, core.eps)
    x_h = torch.reshape(
        cublas_mm(torch.reshape(h_n, [rows * core.hc_count, core.hidden]), M.fc_h),
        [rows, core.stream],
    )
    L = M.layer
    x, normed = qwen4_exp_hc_inject_norm(
        x_h, x_e, M.unit_inject[:rows], L.ahc_norm, core.eps, core.hc_count
    )
    mixed, inject = _hc_mixer(core, normed, L.ahc_first, L.ahc_up, True)
    return x, mixed, inject


def _mtp_tail(core, M: _MtpWeights, x, attn, inject) -> torch.Tensor:
    """The draft layer after its attention core: the gated output projection injected, the
    MoE-side site, the BF16 MoE (`routed + sigmoid(gate) * shared`, rounded once) and its
    injection. `attn` is the `[T, q_width]` gated attention output. Returns the residual
    un-collapsed: `MTPLayer.shared_head` owns the module's stack-final mixer."""
    L = M.layer
    x, normed = qwen4_exp_hc_inject_norm(
        x, cublas_mm(attn, L.o), inject, L.mhc_norm, core.eps, core.hc_count
    )
    mixed, inject = _hc_mixer(core, normed, L.mhc_first, L.mhc_up, True)
    routed, gate_logits, shared = _moe_block(core, mixed, L)
    return qwen4_exp_post_inject(x, fused_sigmoid_gate_mul_add(routed, gate_logits, shared), inject)


def _draft_step(core, md, rows: int) -> tuple:
    """A draft step's per-call state, projected on every call (the worker rewrites the metadata
    in place between draft steps): thop_attention's batch state, the draft layer's planes and
    the QSA row mapping. The step's rows are `md.num_tokens`, which the QSA mapping covers."""
    assert rows == md.num_tokens, (
        f"the draft step carries {rows} rows for a batch its metadata describes as "
        f"{md.num_tokens} tokens; the QSA row mapping covers the second"
    )
    draft = core._draft_step_bind(md)
    qsa = (
        md.qsa_req_idx_per_token[:rows],
        md.qsa_logical_positions[:rows],
        md.qsa_block_table,
        md.tokens_per_block,
    )
    return draft, qsa


def _live_score_columns(core, md, batch: int) -> int:
    """A host-side bound on every row's selection window in a step with context rows: the
    longest sequence's compressed length, with the widest verify step as slack."""
    longest = int(md.kv_lens_runtime[:batch].max()) if batch > 0 else 0
    return (longest + _pool.MAX_VERIFY_WIDTH) // core.compress_ratio + 1


# ------------------------------------------------------------------ prefill ---


class _PrefillStep(NamedTuple):
    """One step's host-side state, built by `PrefillTarget.prepare` and read by the forward.
    A new one replaces it every step, so nothing reads a previous step's."""

    num_tokens: int
    input_ids: torch.Tensor
    attn: dict
    gdn: tuple
    ple: tuple
    qsa: tuple
    # `_live_score_columns`: a bound on every row's selection window.
    live_cols: int
    # Whether the generation rows are a verify step's, staged for `SpeculativeRollback`.
    stage: bool


class PrefillTarget:
    """Any batch with context rows (`num_contexts > 0`), possibly with generation rows beside
    them: one token a sequence, or under MTP a verify step's `max_draft_len + 1`. Runs
    eagerly."""

    def __init__(self, core: Qwen435bA3bBf16Core) -> None:
        self.core = core
        # Off unless TRTLLM_MODELING_V2_VALIDATE asks.
        self._contract_pending = step_contract_enabled()
        self._layers = _layer_views(core)
        self._stack = _stack_views(core)
        # The step `prepare` built.
        self._step: _PrefillStep | None = None

    def _check_step_contract(self, md) -> None:
        """Opt-in first-forward fail-fast (TRTLLM_MODELING_V2_VALIDATE): calling `step_args`
        surfaces an upstream metadata rename here, not mid-forward."""
        if not self._contract_pending:
            return
        try:
            self.step_args(md)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def step_args(self, md: TrtllmAttentionMetadata) -> dict:
        """Project the prepared metadata onto thop_attention's batch state."""
        return _step_args(md, md.num_contexts, md.num_ctx_tokens)

    # --------------------------------------------------------------- blocks ---

    def _attention_block(self, x, i, L, proj_qkv, index_scratch, attn_out, pos3):
        """One gated GQA layer plus its QSA index branch. The four input projections are one
        GEMM against the fused operand; the norm + rope of both planes, then the cache writes,
        the selection and the attention core (`_attention_core`), which leaves the attention
        output in `attn_out`. The gate is read through its row stride."""
        core = self.core
        proj = cublas_mm(x, L.attn_in)
        gate = torch.split(proj, [core.qkv_width, core.q_width, core.index_scratch_width], 1)[1]
        _attention_rope(core, proj, index_scratch, L, pos3)
        self._attention_core(proj, proj_qkv, index_scratch, attn_out, i)
        fused_sigmoid_mul_inplace(attn_out, gate)
        return cublas_mm(attn_out, L.o)

    def _attention_core(self, proj, proj_qkv, index_scratch, attn_out, i) -> None:
        """The index plane's store and compression, the dense/sparse decision and the
        attention core over the step's rows, into `attn_out` `[T, q_width]`.

        The index plane advances on every step, including below the threshold, so a request
        growing past it finds its prefix compressed; above it the main K/V append becomes
        this layer's own call."""
        core = self.core
        L = self._layers[i]
        step = self._step
        (
            req_idx,
            logical,
            seq_lens_q,
            visible_blocks,
            topk_indices,
            topk_row_starts,
            block_table,
            tokens_per_block,
            coords,
            sparse,
        ) = step.qsa
        num_tokens = step.num_tokens
        _, k_dst, v_dst = _attn_in_heads(core, proj)
        # The packed `[q | k | v]` as one compact copy: the dense op reads it flat, and the
        # sparse GQA reads its query heads from it.
        qkv = proj_qkv
        qkv.copy_(proj[:, : core.qkv_width])
        pools = core._bound.pools
        if step.stage:
            core.spec_rollback.stage_index(pools.position_cache)
        _index_plane(core, proj, i, L, (req_idx, logical, block_table, tokens_per_block, coords))
        if sparse:
            kv = pools.kv[i]
            # Append the normalized, rotated K/V: nothing else writes the pool on this path,
            # and the selection reads the current token from it.
            qsa_paged_kv_store(
                k_dst, v_dst, kv.k, kv.v, req_idx, logical, block_table, tokens_per_block
            )
            q_index = _index_query(core, index_scratch)
            # The step's context rows come first, consecutive rows of a request, and score as
            # query tiles; its generation rows, one a request, score row by row. Each part
            # selects into its own rows.
            num_ctx = step.attn["num_ctx_tokens"]
            parts = [(0, num_ctx, True)]
            if num_ctx < num_tokens:
                parts.append((num_ctx, num_tokens, False))
            selected = torch.empty(
                [num_tokens, core.token_topk + core.compress_ratio - 1],
                dtype=torch.int32,
                device=proj.device,
            )
            _score_and_select(
                core,
                pools.index_cache[i],
                q_index,
                block_table,
                logical,
                req_idx,
                tokens_per_block,
                parts,
                visible_blocks,
                seq_lens_q,
                topk_indices,
                topk_row_starts,
                selected,
                step.live_cols,
            )
            # Context rows with the prefill pair (a bound on a row's scan), generation rows
            # without.
            for lo, hi, context_rows in parts:
                out = _sparse_gqa(
                    core,
                    kv,
                    _packed_q(core, qkv)[lo:hi],
                    block_table,
                    selected[lo:hi],
                    req_idx[lo:hi],
                    tokens_per_block,
                    logical[lo:hi] if context_rows else None,
                )
                attn_out[lo:hi].copy_(torch.reshape(out, [hi - lo, core.q_width]))
        else:
            thop_attention(
                q=qkv,
                output=attn_out,
                local_layer_idx=pools.pool_idx[i],
                num_heads=core.heads_q,
                num_kv_heads=core.heads_kv,
                head_size=core.head_dim,
                quant_mode=0,
                kv_scale_orig_quant=None,
                kv_scale_quant_orig=None,
                **step.attn,
                **_CALL_CONSTANTS,
            )

    def _gdn_block(self, x, i, L, core_out) -> torch.Tensor:
        """One Gated-DeltaNet layer over a batch with a context prefix: the one input
        projection GEMM (q|k|v, z, a and b are column views of its output), the recurrence
        (`_gdn_core`, into `core_out` `[1, T, num_v_heads, head_v_dim]`), and the gated-norm
        epilogue."""
        core = self.core
        proj = cublas_mm(x, L.in_proj)
        z = torch.split(proj, core.in_proj_split, 1)[1]
        self._gdn_core(proj, core_out, i)
        return _gdn_epilogue(core, core_out, z, L, x.shape[0])

    def _gdn_core(self, proj, out, i) -> None:
        """The recurrence over the step's rows. The context rows take one fused conv +
        post-conv pass (`_gdn_prefill_prep`) and FlashInfer's chunked recurrence, in place over
        the bf16 state pool; a mixed step's one-token generation rows the decode step's conv and
        recurrence, and a verify step's generation rows -- draft chains of unknown accepted
        length -- `_gdn_verify` (per-step conv windows and the cached replay). A context sequence
        carrying nothing starts from zeros without its pool slots being cleared: the conv pass
        reads no carried window for it, and the recurrence (`has_initial_state`) gathers zeros
        for it."""
        core = self.core
        L = self._layers[i]
        step = self._step
        (
            num_prefill_tokens,
            num_decode_tokens,
            si_p,
            si_all,
            si_d,
            hi_p,
            hi_all,
            qsl_p,
            qsl_all,
            qsl_long,
            qsl_long_p,
            num_decodes,
            gen_p,
            verify,
        ) = step.gdn
        num_tokens = step.num_tokens
        pools = core._bound.pools
        ssm_states = pools.ssm[i]
        mixed_qkv, _, a, b = torch.split(proj, core.in_proj_split, 1)

        if verify is not None:
            mq_p, mq_d = torch.split(mixed_qkv, [num_prefill_tokens, num_decode_tokens], 0)
            a_p, a_d = torch.split(a, [num_prefill_tokens, num_decode_tokens], 0)
            b_p, b_d = torch.split(b, [num_prefill_tokens, num_decode_tokens], 0)
            # The context rows as on a step without verify rows.
            q, k, v, g, beta = self._gdn_prefill_prep(mq_p, a_p, b_p, L, i, qsl_p, si_p, hi_p)
            flashinfer_chunk_gated_delta_rule(
                q,
                k,
                v,
                g,
                beta,
                scale=None,
                initial_state=ssm_states,
                initial_state_indices=si_p,
                inplace_indexed_state_update=True,
                output_final_state=False,
                cu_seqlens=qsl_long_p,
                head_first=False,
                use_qk_l2norm_in_kernel=False,
                output=out[:, :num_prefill_tokens],
                state_workspace=None,
                has_initial_state=hi_p,
                linear_gate=True,
            )
            out[:, num_prefill_tokens:num_tokens].copy_(
                _gdn_verify(core, mq_d, a_d, b_d, i, L, si_d, num_decodes, gen_p, verify)
            )
        elif num_decode_tokens > 0:
            mq_p, mq_d = torch.split(mixed_qkv, [num_prefill_tokens, num_decode_tokens], 0)
            a_p, b_p = a[:num_prefill_tokens], b[:num_prefill_tokens]
            q, k, v, g, beta = self._gdn_prefill_prep(mq_p, a_p, b_p, L, i, qsl_p, si_p, hi_p)
            causal_conv1d_update(
                x=mq_d,
                conv_state=pools.conv[i],
                weight=L.conv_w,
                bias=None,
                silu_activation=True,
                cache_seqlens=None,
                conv_state_indices=si_d,
                pad_slot_id=_PAD_SLOT_ID,
            )
            # The two halves run separate recurrences over disjoint slots and write disjoint
            # row ranges of the output.
            flashinfer_chunk_gated_delta_rule(
                q,
                k,
                v,
                g,
                beta,
                scale=None,
                initial_state=ssm_states,
                initial_state_indices=si_p,
                inplace_indexed_state_update=True,
                output_final_state=False,
                cu_seqlens=qsl_long_p,
                head_first=False,
                use_qk_l2norm_in_kernel=False,
                output=out[:, :num_prefill_tokens],
                state_workspace=None,
                has_initial_state=hi_p,
                linear_gate=True,
            )
            # The generation rows: the decode step's recurrence (without the gated norm,
            # which runs with the context rows' below) over their rows of the projection,
            # whose q/k/v columns the conv step rewrote; it computes both gates and the q/k
            # norm itself.
            gdn_decode_rows(
                proj[num_prefill_tokens:num_tokens],
                ssm_states,
                si_d,
                L.a_log,
                L.dt_bias,
                core.num_k_heads,
                core.head_k_dim,
                out[0, num_prefill_tokens:num_tokens].view(num_decode_tokens, core.value_dim),
            )
        else:
            q, k, v, g, beta = self._gdn_prefill_prep(
                mixed_qkv, a, b, L, i, qsl_all, si_all, hi_all
            )
            # q and k arrive L2-normalized; the recurrence must not repeat it.
            flashinfer_chunk_gated_delta_rule(
                q,
                k,
                v,
                g,
                beta,
                scale=None,
                initial_state=ssm_states,
                initial_state_indices=si_all,
                inplace_indexed_state_update=True,
                output_final_state=False,
                cu_seqlens=qsl_long,
                head_first=False,
                use_qk_l2norm_in_kernel=False,
                output=out[:, :num_tokens],
                state_workspace=None,
                has_initial_state=hi_all,
                linear_gate=True,
            )

    def _gdn_prefill_prep(self, mq, a, b, L, i, qsl, si, hi):
        """The context rows' recurrence inputs in one pass over `mq`, the token-major q|k|v
        column view of the projection: the causal conv against each sequence's carried
        window (published back to the pool), SiLU, the q|k|v split with q/k L2-normalized,
        and the decay/beta gates (the decay as the factor `exp(g)`, `linear_gate=True`)."""
        core = self.core
        return gdn_prefill_conv_post(
            x=mq,
            weight=L.conv_w,
            conv_states=core._bound.pools.conv[i],
            query_start_loc=qsl,
            cache_indices=si,
            has_initial_state=hi,
            a=a,
            b=b,
            A_log=L.a_log,
            dt_bias=L.dt_bias,
            num_k_heads=core.num_k_heads,
            head_k_dim=core.head_k_dim,
            num_v_heads=core.num_v_heads,
            head_v_dim=core.head_v_dim,
            pad_slot_id=_PAD_SLOT_ID,
            l2_norm_eps=_L2_NORM_EPS,
            softplus_threshold=_SOFTPLUS_THRESHOLD,
            linear_gate=True,
        )

    def _ple_block(self, hc) -> tuple:
        """The n-gram side path on its decoder layer, added into the stream and normalized
        for the layer's attention-side site. Returns `(hc, normed)`.

        Per-request stateful: ids become one `ngram_size`-wide window per token
        (predecessors from the paged id history); each window hashes to one row per head;
        rows gather bf16 vectors from one table (`ple_ngram_embed`); the key/value
        projections, the gate, a dilated depthwise short conv over a paged state, the residual
        add and the next site's grouped norm are `ple_gate_conv_inject_norm`. A sequence
        carrying nothing is seeded with `eos_token_id`.

        On a verify step the generation rows' pre-step pool rows and ids are staged before
        the first launch publishes, and the conv input the fused launch writes out after it,
        for `SpeculativeRollback` to rewrite both pools to the accepted prefix."""
        core = self.core
        S = self._stack
        step = self._step
        conv_states, ngram_pool, si_all, carry_all, qsl = step.ple
        num_tokens = step.num_tokens
        conv_input = None
        if step.stage:
            core.spec_rollback.stage_ple_verify(ngram_pool, conv_states, step.input_ids)
            conv_input = torch.empty_like(hc)
        ngram = ple_ngram_embed(
            step.input_ids,
            ngram_pool,
            si_all,
            carry_all,
            qsl,
            S.ple_table,
            S.ple_scale,
            S.ple_mult,
            S.ple_vocab,
            S.ple_offs,
            core.eos_token_id,
            num_tokens,
        )
        out = ple_gate_conv_inject_norm(
            hc,
            cublas_mm(ngram, S.ple_key),
            cublas_mm(ngram, S.ple_val),
            S.ple_nk_w,
            S.ple_nq_w,
            S.ple_nc_w,
            S.ple_conv_w,
            conv_states,
            si_all,
            qsl,
            self._layers[core.ple_layer].ahc_norm,
            core.eps,
            core.hc_count,
            _PLE_CLAMP_MIN,
            core.ple_dilation,
            _PAD_SLOT_ID,
            num_tokens,
            carry_all,
            conv_input=conv_input,
        )
        if step.stage:
            core.spec_rollback.stage_ple_conv_input(conv_input)
        return out

    # -------------------------------------------------------------- forward ---

    def prepare(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor,
        position_ids: torch.IntTensor,
        spec_metadata=None,
    ) -> None:
        """Everything this step reads from the host, kept for the forward as one
        `_PrefillStep`: the contract check, the attention op's per-step arguments and the
        batch's bookkeeping, built once and shared by every layer. Called by the core's
        `begin_step` on every step with context rows, before the forward."""
        core = self.core
        md = attn_metadata
        self._check_step_contract(md)
        attn_args = self.step_args(md)
        mm = md.mamba_metadata

        num_tokens = md.num_tokens
        assert input_ids.shape[0] == num_tokens, (
            f"the engine handed {input_ids.shape[0]} activation rows for a batch its metadata "
            f"describes as {num_tokens} tokens; this ModelCore runs no prefill CUDA graph"
        )
        batch = md.num_seqs
        num_prefills = md.num_contexts
        num_decodes = batch - num_prefills
        num_prefill_tokens = md.num_ctx_tokens
        num_decode_tokens = num_tokens - num_prefill_tokens
        # Rows per generation sequence: 1 without speculation, else `runtime_draft_len + 1`.
        gen_p, is_verify = _verify_rows(core, spec_metadata, num_decodes, num_decode_tokens)
        attn_args["predicted_tokens_per_seq"] = gen_p

        si_all = mm.state_indices[:batch]
        hi_all = mm.has_initial_states[:batch]
        si_p, si_d = torch.split(si_all, [num_prefills, num_decodes], 0)
        # The single-token decode kernel takes its slot vector through a 16-byte-aligned
        # pointer; the generation half of the int32 slot vector starts `num_prefills` rows
        # in, so one copy per step makes it aligned for every layer.
        si_d = torch.clone(si_d)
        hi_p = hi_all[:num_prefills]
        # `query_start_loc` covers the context prefix; `_long` the whole batch, and its prefix
        # the context rows' chunked recurrence when generation rows run beside them.
        qsl_all = mm.query_start_loc
        qsl_p = None if qsl_all is None else qsl_all[: num_prefills + 1]
        qsl_long = mm.query_start_loc_long
        qsl_long_p = qsl_long[: num_prefills + 1]
        gdn_state = (
            num_prefill_tokens,
            num_decode_tokens,
            si_p,
            si_all,
            si_d,
            hi_p,
            hi_all,
            qsl_p,
            qsl_all,
            qsl_long,
            qsl_long_p,
            num_decodes,
            gen_p,
            _verify_state(core, mm, num_decodes, num_prefills) if is_verify else None,
        )

        # PLE carry flags must cover the whole batch, but `has_initial_states` is filled for
        # the context prefix only; every generation sequence carries, so pad with True.
        ple_carry = nn.functional.pad(hi_p, [0, num_decodes], mode="constant", value=1.0)
        pools = core._bound.pools
        ple_qsl = _ple_segments(md, mm, batch, gen_p)
        ple_state = (pools.ple_state[0], pools.ple_state[1], si_all, ple_carry, ple_qsl)

        # Dense/sparse decision once per forward, from a host-side metadata read.
        sparse = batch > 0 and int(md.kv_lens_runtime[:batch].max()) > core.dense_threshold
        # The `[T, 3]` transpose of the `[3, 1, T]` position buffer, which the QSA position
        # plane stores.
        coords = torch.transpose(torch.reshape(position_ids, [_QSA_POSITION_AXES, -1]), 0, 1)
        qsa = (
            md.qsa_req_idx_per_token[:num_tokens],
            md.qsa_logical_positions[:num_tokens],
            md.qsa_sequence_lengths[:num_tokens],
            md.qsa_visible_blocks[:num_tokens],
            md.qsa_topk_indices[:num_tokens],
            md.qsa_topk_row_starts[:num_tokens],
            md.qsa_block_table,
            md.tokens_per_block,
            coords[:num_tokens],
            sparse,
        )

        # A verify step's generation rows write the PLE pools and the QSA side caches for
        # every draft row, accepted or not; `SpeculativeRollback` keeps what its commit needs
        # to undo the rejected ones. Reopened on every forward, so a step whose commit never
        # ran leaves nothing for the next one. Context rows are never staged.
        rollback = core.spec_rollback
        if rollback is not None:
            rollback.discard()
        if is_verify:
            rollback.begin(
                num_contexts=num_prefills,
                prefix_tokens=num_prefill_tokens,
                num_gens=num_decodes,
                rows_per_gen=gen_p,
                slots=si_d,
                request_indices=md.qsa_req_idx_per_token[num_prefill_tokens:num_tokens],
                logical_positions=md.qsa_logical_positions[num_prefill_tokens:num_tokens],
                block_table=md.qsa_block_table,
                tokens_per_block=md.tokens_per_block,
            )
        self._step = _PrefillStep(
            num_tokens=num_tokens,
            input_ids=input_ids,
            attn=attn_args,
            gdn=gdn_state,
            ple=ple_state,
            qsa=qsa,
            live_cols=_live_score_columns(core, md, batch),
            stage=is_verify,
        )

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor,
        position_ids: torch.IntTensor,
        inputs_embeds: torch.FloatTensor | None = None,
        **kwargs,
    ):
        """The step `prepare` built: the token embedding (`inputs_embeds`, the shell's with the
        step's vision rows spliced in, on a step with media), the 40 layers, and the
        stack-final mixer, whose `[T, hidden]` mix `lm_head` reads; under speculation with the
        `[T, stream]` residual it was collapsed from, which the MTP module reads."""
        core = self.core
        num_tokens = input_ids.shape[0]
        assert num_tokens == self._step.num_tokens, (
            f"the forward got {num_tokens} activation rows and prepare saw {self._step.num_tokens}"
        )
        pos3 = _copy_positions(position_ids)

        if inputs_embeds is None:
            h = nn.functional.embedding(input_ids, core.w["embed"])
        else:
            assert inputs_embeds.shape == (num_tokens, core.hidden), (
                f"inputs_embeds is {tuple(inputs_embeds.shape)} for {num_tokens} tokens of "
                f"hidden {core.hidden}"
            )
            h = inputs_embeds
        dt = h.dtype
        dev = h.device

        # Scratch shared by every layer that uses it; each layer rewrites it whole.
        proj_qkv = torch.empty([num_tokens, core.qkv_width], dtype=dt, device=dev)
        index_scratch = torch.empty([num_tokens, core.index_scratch_width], dtype=dt, device=dev)
        attn_out = torch.empty([num_tokens, core.q_width], dtype=dt, device=dev)
        gdn_out = torch.empty(
            [1, num_tokens, core.num_v_heads, core.head_v_dim], dtype=dt, device=dev
        )

        # The embedding repeated across the hc_count residual streams.
        hc_count = core.hc_count
        hc = torch.cat([h] * hc_count, -1)
        layers, S = self._layers, self._stack
        _, normed = qwen4_exp_hc_inject_norm(hc, None, None, layers[0].ahc_norm, core.eps, hc_count)
        for i, L in enumerate(layers):
            if i == core.ple_layer:
                # The previous MoE block is already injected; the PLE kernel adds its side path
                # into the stream and stores this site's normed stream.
                hc, normed = self._ple_block(hc)
            mixed, inject = _hc_mixer(core, normed, L.ahc_first, L.ahc_up, True)
            if core.is_attn[i]:
                block_out = self._attention_block(
                    mixed, i, L, proj_qkv, index_scratch, attn_out, pos3
                )
            else:
                block_out = self._gdn_block(mixed, i, L, gdn_out)
            hc, normed = qwen4_exp_hc_inject_norm(
                hc, block_out, inject, L.mhc_norm, core.eps, hc_count
            )
            mixed, inject = _hc_mixer(core, normed, L.mhc_first, L.mhc_up, True)
            next_norm = layers[i + 1].ahc_norm if i + 1 < len(layers) else S.fhc_norm
            # The MoE block output is formed inside the injection: routed + sigmoid(gate) *
            # shared, rounded once.
            routed, gate_logits, shared = _moe_block(core, mixed, L)
            hc, normed = qwen4_exp_hc_inject_norm(
                hc, routed, inject, next_norm, core.eps, hc_count, shared, gate_logits
            )
            del routed, gate_logits, shared
        # The stack-final mixer with no injection weight is the final norm.
        final, _ = _hc_mixer(core, normed, S.fhc_first, S.fhc_up, False)
        if not core.mtp_enabled:
            return final
        return final, hc

    # ------------------------------------------------------------- the draft ---

    def mtp_forward(
        self,
        embed_tokens: torch.Tensor,
        all_rank_num_tokens,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> torch.Tensor:
        """One draft step whose metadata still carries context rows: the draft loop's first
        (draft-extend) step of a batch with context rows, eager. Every row writes the layer's
        K/V and index planes; the worker reads one row per request from the result -- a context
        request's last, a generation request's last accepted -- so only `keep`, each context
        request's last row and then every generation row, goes on past those writes (the query
        side included on the sparse path; the dense call's metadata describes every row), and
        the other returned rows keep the layer's input stream.

        The draft layer's attention is the trunk prefill target's: the context rows score as
        query tiles and bound their sparse scan by their positions, the generation rows (`p` a
        request) score row by row. `all_rank_num_tokens` is attention DP's; tp1 has none."""
        core = self.core
        assert isinstance(attn_metadata, TrtllmAttentionMetadata)
        assert core._bound is not None, "the trunk's cache-manager bind has not run"
        md = attn_metadata
        rows = hidden_states.shape[0]
        assert input_ids.shape[0] == rows and hidden_states.shape[1] == core.stream, (
            f"the draft step got {input_ids.shape[0]} token ids and {tuple(hidden_states.shape)} "
            f"hidden states; the MTP module reads one {core.stream}-wide stream row per token"
        )
        step = self.step_args(md)
        num_ctx = md.num_ctx_tokens
        batch = md.num_seqs
        p, _ = _verify_rows(core, None, batch - md.num_contexts, rows - num_ctx)
        step["predicted_tokens_per_seq"] = p
        draft, (req_idx, logical, block_table, tpb) = _draft_step(core, md, rows)
        # The trunk's dense/sparse decision from the same host buffer: every draft step of one
        # engine forward takes the branch its trunk took.
        sparse = batch > 0 and int(md.kv_lens_runtime[:batch].max()) > core.dense_threshold
        M = core._mtp
        L = M.layer
        pos3 = _copy_positions(position_ids)
        coords = torch.transpose(pos3, 0, 1)

        x, mixed, inject = _mtp_front(core, M, embed_tokens, input_ids, hidden_states)
        proj = cublas_mm(mixed, L.attn_in)
        gate = torch.split(proj, [core.qkv_width, core.q_width, core.index_scratch_width], 1)[1]
        index_scratch = torch.empty(
            [rows, core.index_scratch_width], dtype=proj.dtype, device=proj.device
        )
        _attention_rope(core, proj, index_scratch, L, pos3)
        _, k_dst, v_dst = _attn_in_heads(core, proj)
        qkv = torch.empty([rows, core.qkv_width], dtype=proj.dtype, device=proj.device)
        qkv.copy_(proj[:, : core.qkv_width])
        _index_plane(
            core,
            proj,
            core.mtp_layer_idx,
            L,
            (req_idx, logical, block_table, tpb, coords),
            planes=(draft.index_cache, draft.position_cache),
        )
        keep = None
        if num_ctx > md.num_contexts:
            ctx_lens = md.seq_lens_cuda[: md.num_contexts].to(torch.long)
            keep = torch.cat(
                [
                    torch.cumsum(ctx_lens, 0) - 1,
                    torch.arange(num_ctx, rows, dtype=torch.long, device=x.device),
                ]
            )
        if sparse:
            kv = draft.kv
            qsa_paged_kv_store(k_dst, v_dst, kv.k, kv.v, req_idx, logical, block_table, tpb)
            # The rows that score and attend: `keep`, or every row when each context request
            # carries one row already.
            sel = keep if keep is not None else slice(None)
            q_rows = rows if keep is None else keep.shape[0]
            q_req, q_logical = req_idx[sel], logical[sel]
            selected = torch.empty(
                [q_rows, core.token_topk + core.compress_ratio - 1],
                dtype=torch.int32,
                device=proj.device,
            )
            scores = qsa_paged_index_scores(
                q=_index_query(core, index_scratch)[sel],
                index_cache=draft.index_cache,
                block_table=block_table,
                query_positions=q_logical,
                request_indices=q_req,
                tokens_per_block=tpb,
                compress_ratio=core.compress_ratio,
                only_visible_blocks=True,
                # One row per context request: no run of rows to share a key gather.
                context_rows=False,
            )
            _selection(
                core,
                scores,
                md.qsa_visible_blocks[:rows][sel],
                q_logical,
                md.qsa_sequence_lengths[:rows][sel],
                md.qsa_topk_indices[:q_rows],
                md.qsa_topk_row_starts[:rows][sel],
                selected,
                _live_score_columns(core, md, batch),
            )
            out = _sparse_gqa(
                core, kv, _packed_q(core, qkv)[sel], block_table, selected, q_req, tpb, q_logical
            )
            attn = torch.reshape(out, [q_rows, core.q_width])
        else:
            attn = thop_attention(
                q=qkv,
                output=torch.empty([rows, core.q_width], dtype=qkv.dtype, device=qkv.device),
                local_layer_idx=draft.pool_idx,
                num_heads=core.heads_q,
                num_kv_heads=core.heads_kv,
                head_size=core.head_dim,
                quant_mode=0,
                kv_scale_orig_quant=None,
                kv_scale_quant_orig=None,
                **step,
                **_CALL_CONSTANTS,
            )
            if keep is not None:
                attn = attn[keep]
        if keep is None:
            fused_sigmoid_mul_inplace(attn, gate)
            return _mtp_tail(core, M, x, attn, inject)
        fused_sigmoid_mul_inplace(attn, gate[keep])
        tail = _mtp_tail(core, M, x[keep], attn, inject[keep])
        return x.index_copy_(0, keep, tail)


# ------------------------------------------------------------------- decode ---


class DecodeTarget:
    """Generation-only batches (no context rows): one token per sequence, or under MTP a
    verify step's `max_draft_len + 1` and the draft steps, every op inside the captured decode
    graph. No host synchronization and no branch on device data: the branches below read host
    ints of the metadata, constants of a captured batch."""

    def __init__(self, core: Qwen435bA3bBf16Core) -> None:
        self.core = core
        # See PrefillTarget.__init__.
        self._contract_pending = step_contract_enabled()
        self._layers = _layer_views(core)
        self._stack = _stack_views(core)

    def _check_step_contract(self, md) -> None:
        """Opt-in first-forward fail-fast; see PrefillTarget._check_step_contract."""
        if not self._contract_pending:
            return
        try:
            self.step_args(md)
        except AttributeError as exc:
            raise AssertionError(f"attention metadata surface drifted: {exc}") from exc
        self._contract_pending = False

    def step_args(self, md: TrtllmAttentionMetadata) -> dict:
        """See PrefillTarget.step_args. Context counts are stated, not read: a decode-only
        CUDA graph would freeze whatever it read."""
        return _step_args(md, num_contexts=0, num_ctx_tokens=0)

    # --------------------------------------------------------------- blocks ---

    def _attention_block(self, x, i, L, qkv, index_scratch, attn_out, qsa, step, stage=False):
        """One gated GQA layer plus its QSA index branch for a generation-only batch: the
        fused input GEMM; the norm + rope of both planes; the index plane's store and
        compression; one compact copy of `[q | k | v]` for the dense op and the sparse GQA's
        query heads; then dense attention below the threshold, else the K/V append, the
        index scores, the selection and sparse GQA; the output gate in place and o_proj. A
        verify step's rows (`stage`) come `predicted_tokens_per_seq` a request, each scored and
        attended on its own, and their index slots are staged for `SpeculativeRollback` before
        the store."""
        core = self.core
        (
            req_idx,
            logical,
            seq_lens_q,
            visible_blocks,
            topk_indices,
            topk_row_starts,
            block_table,
            tokens_per_block,
            pos3,
            coords,
            sparse,
        ) = qsa
        num_tokens = x.shape[0]
        pools = core._bound.pools
        proj = cublas_mm(x, L.attn_in)
        qkv_view, gate, _ = torch.split(
            proj, [core.qkv_width, core.q_width, core.index_scratch_width], 1
        )
        _, k_dst, v_dst = _attn_in_heads(core, proj)
        _attention_rope(core, proj, index_scratch, L, pos3)
        if stage:
            core.spec_rollback.stage_index(pools.position_cache)
        _index_plane(core, proj, i, L, (req_idx, logical, block_table, tokens_per_block, coords))
        qkv.copy_(qkv_view)
        if sparse:
            kv = pools.kv[i]
            qsa_paged_kv_store(
                k_dst, v_dst, kv.k, kv.v, req_idx, logical, block_table, tokens_per_block
            )
            scores = qsa_paged_index_scores(
                q=_index_query(core, index_scratch),
                index_cache=pools.index_cache[i],
                block_table=block_table,
                query_positions=logical,
                request_indices=req_idx,
                tokens_per_block=tokens_per_block,
                compress_ratio=core.compress_ratio,
                only_visible_blocks=True,
                context_rows=False,
            )
            selected = torch.empty(
                [num_tokens, core.token_topk + core.compress_ratio - 1],
                dtype=torch.int32,
                device=proj.device,
            )
            _selection(
                core,
                scores,
                visible_blocks,
                logical,
                seq_lens_q,
                topk_indices,
                topk_row_starts,
                selected,
            )
            attn = _sparse_gqa(
                core,
                kv,
                _packed_q(core, qkv),
                block_table,
                selected,
                req_idx,
                tokens_per_block,
                None,
            )
            out = torch.reshape(attn, [num_tokens, core.q_width])
        else:
            out = thop_attention(
                q=qkv,
                output=attn_out,
                local_layer_idx=pools.pool_idx[i],
                num_heads=core.heads_q,
                num_kv_heads=core.heads_kv,
                head_size=core.head_dim,
                quant_mode=0,
                kv_scale_orig_quant=None,
                kv_scale_quant_orig=None,
                **step,
                **_CALL_CONSTANTS,
            )
        fused_sigmoid_mul_inplace(out, gate)
        return cublas_mm(out, L.o)

    def _hc_site(self, hc, block_out, inject, norm, first, up, with_inject, normed=None, moe=None):
        """One hyper-connection site: the previous block's injection (none after the PLE add),
        this site's grouped norm and its mixer. Returns `(hc, mixed, inject)`. `normed`, when
        given, is this site's grouped norm of `hc` already computed (the PLE tail's).

        After a MoE block `block_out` is its routed output and `moe` the `(gate_logits,
        shared, topk_weights, topk_rows)` `_moe` left uncombined: the site's kernel forms the
        block output itself; with the top-k pair `block_out` is the runner's permuted FC2 rows
        and that kernel also forms their finalize."""
        core = self.core
        gate_logits, shared, topk_w, topk_rows = moe if moe is not None else (None,) * 4
        if normed is None:
            hc, normed = qwen4_exp_hc_inject_norm(
                hc,
                block_out,
                inject,
                norm,
                core.eps,
                core.hc_count,
                shared,
                gate_logits,
                topk_w,
                topk_rows,
            )
        mixed, inject = _hc_mixer(core, normed, first, up, with_inject)
        return hc, mixed, inject

    def _moe(self, x, L: _LayerWeights, fold: bool) -> tuple:
        """One decode MoE block, left uncombined for the next site: `(routed, (gate_logits,
        shared, topk_weights, topk_rows))`. With `fold` the runner skips its finalize:
        `routed` is its permuted FC2 rows and the top-k pair its routing weights and index map,
        which the next site's kernel gathers; otherwise the pair is None and `routed` the
        finalized rows."""
        core = self.core
        if not fold:
            routed, gate_logits, shared = _moe_block(core, x, L)
            return routed, (gate_logits, shared, None, None)
        main = torch.cuda.current_stream()
        side = core._side_stream
        side.wait_stream(main)
        logits = cublas_mm(x, L.router)
        with torch.cuda.stream(side):
            shared, gate_logits = _shared_expert(core, x, L)
        rows, topk_w, topk_rows = bf16_moe_runner(
            logits, x, L.fc1_w, L.fc2_w, core.num_experts, core.topk, core.moe_inter, False
        )
        main.wait_stream(side)
        return rows, (gate_logits, shared, topk_w, topk_rows)

    def _gdn_block(self, x, i, L, si_all, verify=None, gen_p: int = 1) -> torch.Tensor:
        """One Gated-DeltaNet layer over a generation-only batch, one token per sequence: one
        GEMM for all four input projections (q|k|v, z, a and b are column views of its output),
        the conv step over the q|k|v columns in place, then the recurrence and the gated norm
        as one streaming launch that computes each (row, v-head) on its own, so a row's output
        and state do not depend on its batch.

        A verify step (`verify`, `gen_p` rows a sequence) takes `_gdn_verify` and the gated
        norm epilogue instead."""
        core = self.core
        pools = core._bound.pools
        proj = cublas_mm(x, L.in_proj)
        if verify is not None:
            num_tokens = x.shape[0]
            mixed_qkv, z, a, b = torch.split(proj, core.in_proj_split, 1)
            out = _gdn_verify(
                core, mixed_qkv, a, b, i, L, si_all, num_tokens // gen_p, gen_p, verify
            )
            return _gdn_epilogue(core, out, z, L, num_tokens)
        mixed_qkv = torch.split(proj, core.in_proj_split, 1)[0]
        causal_conv1d_update(
            x=mixed_qkv,
            conv_state=pools.conv[i],
            weight=L.conv_w,
            bias=None,
            silu_activation=True,
            cache_seqlens=None,
            conv_state_indices=si_all,
            pad_slot_id=_PAD_SLOT_ID,
        )
        # It computes both gates and the q/k L2 norm itself, at the softplus pair (1, 20) and
        # epsilon 1e-6 this ModelCore's constants name.
        o = gdn_decode_rows_gated_norm(
            proj,
            pools.ssm[i],
            si_all,
            L.a_log,
            L.dt_bias,
            L.gnorm,
            core.eps,
            core.num_k_heads,
            core.head_k_dim,
        )
        return cublas_mm(o, L.out)

    def _ple_block(self, hc, input_ids, ple_state, next_norm, stage=False) -> tuple:
        """The n-gram side path on its decoder layer, added into the stream and normalized
        for the layer's attention-side site. Returns `(hc, normed)`. The same steps as the
        prefill target's `_ple_block`, `rows` rows a sequence; every generation sequence carries
        its history by construction, so no carry flags are passed. A verify step (`stage`)
        stages what `SpeculativeRollback` rewrites the two pools from: both pools' pre-step rows
        before either launch publishes, and the conv input the second launch writes out."""
        core = self.core
        S = self._stack
        conv_states, ngram_pool, si_all, qsl, rows = ple_state
        if stage:
            core.spec_rollback.stage_ple_verify(ngram_pool, conv_states, input_ids)
        ngram = ple_ngram_embed(
            input_ids,
            ngram_pool,
            si_all,
            None,
            qsl,
            S.ple_table,
            S.ple_scale,
            S.ple_mult,
            S.ple_vocab,
            S.ple_offs,
            core.eos_token_id,
            rows,
        )
        conv_input = torch.empty_like(hc) if stage else None
        out = ple_gate_conv_inject_norm(
            hc,
            cublas_mm(ngram, S.ple_key),
            cublas_mm(ngram, S.ple_val),
            S.ple_nk_w,
            S.ple_nq_w,
            S.ple_nc_w,
            S.ple_conv_w,
            conv_states,
            si_all,
            qsl,
            next_norm,
            core.eps,
            core.hc_count,
            _PLE_CLAMP_MIN,
            core.ple_dilation,
            _PAD_SLOT_ID,
            rows,
            conv_input=conv_input,
        )
        if stage:
            core.spec_rollback.stage_ple_conv_input(conv_input)
        return out

    # -------------------------------------------------------------- forward ---

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        **kwargs,
    ):
        core = self.core
        md = attn_metadata
        self._check_step_contract(md)
        step = self.step_args(md)
        spec_metadata = kwargs.get("spec_metadata")
        mm = md.mamba_metadata
        # `coords` is the `[N, 3]` view of the engine's positions the position plane stores;
        # `pos3` the contiguous `[3, N]` copy the ropes read (built by `verify_step_setup` on a
        # verify step).
        coords = torch.transpose(torch.reshape(position_ids, [_QSA_POSITION_AXES, -1]), 0, 1)

        h = nn.functional.embedding(input_ids, core.w["embed"])
        num_tokens = h.shape[0]
        dt = h.dtype
        dev = h.device
        batch = md.num_seqs
        # Decode CUDA graphs pad with real dummy requests, so they are in the metadata.
        assert num_tokens == md.num_tokens, (
            f"the engine handed {num_tokens} activation rows for a generation batch its "
            f"metadata describes as {md.num_tokens} tokens"
        )
        # Rows per generation sequence: 1 without speculation, else `runtime_draft_len + 1`.
        gen_p, is_verify = _verify_rows(core, spec_metadata, batch, num_tokens)
        step["predicted_tokens_per_seq"] = gen_p
        si_all = mm.state_indices[:batch]
        verify = _verify_state(core, mm, batch) if is_verify else None
        pools = core._bound.pools

        # A verify step writes the PLE pools and the QSA side caches for every draft row;
        # `SpeculativeRollback` stages what its commit needs to undo the rejected ones (see
        # PrefillTarget.prepare). Every row here is a generation row. `verify_step_setup`
        # builds `pos3`, the PLE segmentation and the staging's slots, plane slots and index
        # rows in one launch; the PLE pools stage and commit in one launch each.
        rollback = core.spec_rollback
        if rollback is not None:
            rollback.discard()
        if is_verify and batch < _VERIFY_SETUP_MAX_SEQS and position_ids.stride(-1) == 1:
            pos3, ple_qsl, slots, pages, within, index_old = verify_step_setup(
                position_ids,
                md.seq_lens_cuda[:batch],
                si_all,
                md.qsa_req_idx_per_token[:num_tokens],
                md.qsa_logical_positions[:num_tokens],
                md.qsa_block_table,
                md.tokens_per_block,
                *rollback.index_planes,
            )
            rollback.begin_staged(
                num_gens=batch,
                rows_per_gen=gen_p,
                slots=slots,
                pages=pages,
                within=within,
                index_all=index_old,
            )
        else:
            pos3 = _copy_positions(position_ids)
            ple_qsl = _ple_segments(md, mm, batch, gen_p)
            if is_verify:
                rollback.begin(
                    num_contexts=0,
                    prefix_tokens=0,
                    num_gens=batch,
                    rows_per_gen=gen_p,
                    slots=si_all,
                    request_indices=md.qsa_req_idx_per_token[:num_tokens],
                    logical_positions=md.qsa_logical_positions[:num_tokens],
                    block_table=md.qsa_block_table,
                    tokens_per_block=md.tokens_per_block,
                    fused=True,
                )
        ple_state = (pools.ple_state[0], pools.ple_state[1], si_all, ple_qsl, gen_p)

        # Dense/sparse decision once per forward, from a host-side metadata read: a
        # per-capture constant matching the engine's short/long decode graph families.
        sparse = batch > 0 and int(md.kv_lens_runtime[:batch].max()) > core.dense_threshold
        qsa = (
            md.qsa_req_idx_per_token[:num_tokens],
            md.qsa_logical_positions[:num_tokens],
            md.qsa_sequence_lengths[:num_tokens],
            md.qsa_visible_blocks[:num_tokens],
            md.qsa_topk_indices[:num_tokens],
            md.qsa_topk_row_starts[:num_tokens],
            md.qsa_block_table,
            md.tokens_per_block,
            pos3,
            coords,
            sparse,
        )

        # Scratch shared by all attention layers: thop_attention overwrites `output` in place,
        # and the packed buffers are fully rewritten every layer.
        qkv = torch.empty([num_tokens, core.qkv_width], dtype=dt, device=dev)
        index_scratch = torch.empty([num_tokens, core.index_scratch_width], dtype=dt, device=dev)
        attn_out = torch.empty([num_tokens, core.q_width], dtype=dt, device=dev)

        hc_count = core.hc_count
        hc = torch.cat([h] * hc_count, -1)
        layers, S = self._layers, self._stack
        # Each block's output and injection go into the next site's kernel (`_hc_site`), after
        # an MoE block with its combine and its finalize (`fold`); before the PLE layer the
        # pending block is added here, the PLE tail taking the site's norm.
        block_out = inject = moe = normed = None
        for i, L in enumerate(layers):
            if i == core.ple_layer:
                if moe is not None:
                    block_out = fused_sigmoid_gate_mul_add(block_out, moe[0], moe[1])
                hc = qwen4_exp_post_inject(hc, block_out, inject)
                block_out = inject = moe = None
                hc, normed = self._ple_block(hc, input_ids, ple_state, L.ahc_norm, is_verify)
            hc, mixed, inject = self._hc_site(
                hc, block_out, inject, L.ahc_norm, L.ahc_first, L.ahc_up, True, normed, moe
            )
            normed = None
            if core.is_attn[i]:
                block_out = self._attention_block(
                    mixed, i, L, qkv, index_scratch, attn_out, qsa, step, is_verify
                )
            else:
                block_out = self._gdn_block(mixed, i, L, si_all, verify, gen_p)
            hc, mixed, inject = self._hc_site(
                hc, block_out, inject, L.mhc_norm, L.mhc_first, L.mhc_up, True
            )
            # The block before the PLE layer stays finalized and uncombined: the PLE tail
            # takes a plain injection.
            block_out, moe = self._moe(mixed, L, fold=i + 1 != core.ple_layer)
        # The stack-final site with no injection weight: its mix *is* the final norm.
        hc, final, _ = self._hc_site(
            hc, block_out, inject, S.fhc_norm, S.fhc_first, S.fhc_up, False, moe=moe
        )
        if not core.mtp_enabled:
            return final
        # `lm_head` reads the `[T, hidden]` mix; the MTP module reads the `[T, stream]` stream
        # it was collapsed from.
        return final, hc

    # ------------------------------------------------------------- the draft ---

    def mtp_forward(
        self,
        embed_tokens: torch.Tensor,
        all_rank_num_tokens,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> torch.Tensor:
        """One draft step over generation rows only: every draft step past the first in an
        engine forward (one row a request), and the first (`p` rows a request) when the batch
        had no context; inside the captured decode graph when the trunk step is. The draft
        layer's attention is the trunk decode target's, over the draft manager's planes: every
        row scored and attended on its own. `all_rank_num_tokens` is attention DP's; tp1 has
        none."""
        core = self.core
        assert isinstance(attn_metadata, TrtllmAttentionMetadata)
        assert core._bound is not None, "the trunk's cache-manager bind has not run"
        md = attn_metadata
        rows = hidden_states.shape[0]
        assert input_ids.shape[0] == rows and hidden_states.shape[1] == core.stream, (
            f"the draft step got {input_ids.shape[0]} token ids and {tuple(hidden_states.shape)} "
            f"hidden states; the MTP module reads one {core.stream}-wide stream row per token"
        )
        step = self.step_args(md)
        batch = md.num_seqs
        p, _ = _verify_rows(core, None, batch, rows)
        step["predicted_tokens_per_seq"] = p
        draft, (req_idx, logical, block_table, tpb) = _draft_step(core, md, rows)
        # The trunk's dense/sparse decision from the same host buffer: the worker advances only
        # the device KV lengths through the draft loop, so every draft step of one engine
        # forward takes the branch its trunk took, in the graph family the runner chose.
        sparse = batch > 0 and int(md.kv_lens_runtime[:batch].max()) > core.dense_threshold
        M = core._mtp
        L = M.layer
        pos3 = _copy_positions(position_ids)
        coords = torch.transpose(pos3, 0, 1)

        x, mixed, inject = _mtp_front(core, M, embed_tokens, input_ids, hidden_states)
        proj = cublas_mm(mixed, L.attn_in)
        qkv_view, gate, _ = torch.split(
            proj, [core.qkv_width, core.q_width, core.index_scratch_width], 1
        )
        index_scratch = torch.empty(
            [rows, core.index_scratch_width], dtype=proj.dtype, device=proj.device
        )
        _, k_dst, v_dst = _attn_in_heads(core, proj)
        _attention_rope(core, proj, index_scratch, L, pos3)
        _index_plane(
            core,
            proj,
            core.mtp_layer_idx,
            L,
            (req_idx, logical, block_table, tpb, coords),
            planes=(draft.index_cache, draft.position_cache),
        )
        qkv = torch.empty([rows, core.qkv_width], dtype=proj.dtype, device=proj.device)
        qkv.copy_(qkv_view)
        if sparse:
            kv = draft.kv
            qsa_paged_kv_store(k_dst, v_dst, kv.k, kv.v, req_idx, logical, block_table, tpb)
            scores = qsa_paged_index_scores(
                q=_index_query(core, index_scratch),
                index_cache=draft.index_cache,
                block_table=block_table,
                query_positions=logical,
                request_indices=req_idx,
                tokens_per_block=tpb,
                compress_ratio=core.compress_ratio,
                only_visible_blocks=True,
                context_rows=False,
            )
            selected = torch.empty(
                [rows, core.token_topk + core.compress_ratio - 1],
                dtype=torch.int32,
                device=proj.device,
            )
            _selection(
                core,
                scores,
                md.qsa_visible_blocks[:rows],
                logical,
                md.qsa_sequence_lengths[:rows],
                md.qsa_topk_indices[:rows],
                md.qsa_topk_row_starts[:rows],
                selected,
            )
            attn = torch.reshape(
                _sparse_gqa(
                    core, kv, _packed_q(core, qkv), block_table, selected, req_idx, tpb, None
                ),
                [rows, core.q_width],
            )
        else:
            attn = thop_attention(
                q=qkv,
                output=torch.empty([rows, core.q_width], dtype=qkv.dtype, device=qkv.device),
                local_layer_idx=draft.pool_idx,
                num_heads=core.heads_q,
                num_kv_heads=core.heads_kv,
                head_size=core.head_dim,
                quant_mode=0,
                kv_scale_orig_quant=None,
                kv_scale_quant_orig=None,
                **step,
                **_CALL_CONSTANTS,
            )
        fused_sigmoid_mul_inplace(attn, gate)
        return _mtp_tail(core, M, x, attn, inject)


# ------------------------------------------------------------ the MTP module ---


class MTPLayer:
    """The checkpoint's MTP module, replayed once per draft step by the spec worker: one more
    decoder layer (two hyper-connection sites, gated GQA over its own QSA indexer, the BF16
    MoE) behind a two-branch front end (`fc_embedding` over the next token's embedding,
    `fc_hidden` over the trunk's residual, one stream at a time). It returns the residual
    un-collapsed; `shared_head` owns the module's mixer. The step runs on the targets
    (`mtp_forward`), routed by the phase each call's metadata shows: the worker rewrites
    `attn_metadata` between draft steps, so one engine step's draft calls cross from prefill to
    decode.

    Not an `nn.Module`: the weights live in the core's `ParameterDict`, and a second
    registration would break the weight load's both-directions coverage."""

    def __init__(self, core: Qwen435bA3bBf16Core, logits_processor) -> None:
        self.core = core
        self.logits_processor = logits_processor

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        return self.forward(*args, **kwargs)

    def shared_head(self, hidden_states, lm_head, attn_metadata, return_context_logits):
        """The module's own head: its stack-final hyper-connection mixer (a gated mixer with
        its own parameters, not a plain RMS norm) over the grouped norm, then the trunk's
        `lm_head` through the shell's logits processor -- the built-in's `Qwen4ExpMTPHead`."""
        core = self.core
        M = core._mtp
        _, normed = qwen4_exp_hc_inject_norm(
            hidden_states, None, None, M.fhc_norm, core.eps, core.hc_count
        )
        final, _ = _hc_mixer(core, normed, M.fhc_first, M.fhc_up, False)
        return self.logits_processor.forward(final, lm_head, attn_metadata, return_context_logits)

    def forward(
        self,
        embed_tokens: torch.Tensor,
        all_rank_num_tokens,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> torch.Tensor:
        return self.core._select_target(attn_metadata).mtp_forward(
            embed_tokens,
            all_rank_num_tokens,
            input_ids,
            position_ids,
            hidden_states,
            attn_metadata,
            **kwargs,
        )


class DraftModel:
    """The container the spec worker reaches the drafter through: `mtp_layers` (`[0]`,
    MTP-Eagle replays one layer), `embed_tokens` and `lm_head`. `embed_tokens` resolves
    through the core on every read: this container is built while parameters are meta
    tensors, and materialization replaces the tensor objects."""

    def __init__(self, core: Qwen435bA3bBf16Core, lm_head, logits_processor) -> None:
        self.core = core
        self.mtp_layers = [core.mtp_layer_cls(core, logits_processor)]
        self.lm_head = lm_head

    @property
    def embed_tokens(self) -> torch.Tensor:
        return self.core.w["embed"]


class SpeculativeRollback:
    """The ModelCore's auxiliary speculative-state handler: it undoes what a verify step's
    rejected draft rows wrote into the side-cache planes the runtime's own state promotion
    does not cover: the PLE n-gram id history and dilated-conv state, each attention layer's
    QSA index-K plane and the shared QSA position plane. The Gated-DeltaNet state is not
    here: the runtime promotes it.

    For a generation request that accepted `a` rows (golden token included, `1 <= a <= p`)
    the commit rewrites the n-gram pool row to the id window of row `a - 1` minus its oldest
    id, the conv pool row to columns `[a, a + state_len)` of `[pre-step state | conv input of
    the request's p rows]`, and every index-K and position slot written by a row of ordinal
    `>= a` to its pre-verify contents.

    The targets stage during the forward (`begin` or `begin_staged`, then `stage_ple_verify`
    before the fused PLE launches and `stage_ple_conv_input` after them, and `stage_index`
    before each attention layer's store) and the spec worker calls `commit_speculative_states`
    after its draft loop, inside the same model forward. Everything staged is allocated by the
    forward and consumed by that forward's commit, so a captured graph holds both ends. A step
    opened with `fused` (the decode target's) stages the PLE pools with one
    `spec_rollback_stage` launch and commits with one `spec_rollback_commit` launch."""

    def __init__(self) -> None:
        self._pending: dict | None = None
        # (base addresses, page strides, plane count) of every attention layer's index-K
        # plane, once the cache manager is bound.
        self._planes: tuple | None = None

    def set_index_planes(self, planes: list) -> None:
        """Bind the attention layers' index-K planes (static for the manager's lifetime)."""
        ptrs, strides = plane_table(planes)
        self._planes = (ptrs, strides, len(planes))

    # ------------------------------------------------------------- staging ---

    def discard(self) -> None:
        """Drop whatever an earlier forward staged."""
        self._pending = None

    @property
    def index_planes(self) -> tuple | None:
        """`(base addresses, page strides, plane count)` of the bound index-K planes."""
        return self._planes

    def begin_staged(
        self,
        *,
        num_gens: int,
        rows_per_gen: int,
        slots: torch.Tensor,
        pages: torch.Tensor,
        within: torch.Tensor,
        index_all: torch.Tensor,
    ) -> None:
        """Open a generation-only verify step's staging from what `verify_step_setup`
        resolved: the requests' int64 recurrent slots, the rows' int64 QSA pages and offsets,
        and every bound index-K plane at them. The PLE staging and the commit are the
        one-launch ones (`begin(..., fused=True)`)."""
        n, p = num_gens, rows_per_gen
        assert n > 0 and p > 1, (
            f"a verify step stages generation requests carrying drafts; got {n} requests of "
            f"{p} rows"
        )
        assert pages.shape[0] == n * p and index_all.shape[1] == n * p, (
            f"{n} generation requests of {p} rows are {n * p} rows; got {pages.shape[0]} slots"
        )
        self._pending = dict(
            num_contexts=0,
            prefix=0,
            n=n,
            p=p,
            slots=slots,
            pages=pages,
            within=within,
            staged_layers=0,
            position=None,
            index_all=index_all,
            fused=True,
            ngram_stream=None,
        )

    def begin(
        self,
        *,
        num_contexts: int,
        prefix_tokens: int,
        num_gens: int,
        rows_per_gen: int,
        slots: torch.Tensor,
        request_indices: torch.Tensor,
        logical_positions: torch.Tensor,
        block_table: torch.Tensor,
        tokens_per_block: int,
        fused: bool = False,
    ) -> None:
        """Open a verify step's staging. The generation rows follow the `prefix_tokens`
        context rows as `num_gens` runs of `rows_per_gen`, so row `s * p + t` is ordinal `t`
        of generation request `s`. `slots` are those requests' recurrent slots;
        `request_indices` and `logical_positions` the generation rows' own. Each row's QSA
        slot is resolved here, as `qsa_paged_index_store` resolves it, and every index plane's
        slots are gathered before the trunk writes any of them."""
        n, p = num_gens, rows_per_gen
        assert n > 0 and p > 1, (
            f"a verify step stages generation requests carrying drafts; got {n} requests of "
            f"{p} rows"
        )
        assert logical_positions.shape[0] == n * p, (
            f"{n} generation requests of {p} rows are {n * p} rows; got "
            f"{logical_positions.shape[0]} positions"
        )
        assert self._planes is not None, "the attention layers' index planes are not bound"
        positions = logical_positions.to(torch.long)
        pages = block_table[request_indices.to(torch.long), positions // tokens_per_block]
        pages = pages.to(torch.long)
        within = positions % tokens_per_block
        ptrs, strides, count = self._planes
        self._pending = dict(
            num_contexts=num_contexts,
            prefix=prefix_tokens,
            n=n,
            p=p,
            slots=slots.to(torch.long),
            pages=pages,
            within=within,
            staged_layers=0,
            position=None,
            index_all=qsa_rollback_gather(ptrs, strides, pages, within, count),
            fused=fused,
            ngram_stream=None,
        )

    def stage_ple_verify(
        self, ngram_pool: torch.Tensor, conv_pool: torch.Tensor, input_ids: torch.Tensor
    ) -> None:
        """A verify step's PLE staging, before either pool is written: both pools, the
        generation slots' pre-step conv rows, and the n-gram candidates rebuilt from the slots'
        pre-step id history and the rows' ids. Row `t`'s history after the step is the last
        `context` ids of `[history | ids of rows 0..t]`."""
        pending = self._pending
        prefix, n, p = pending["prefix"], pending["n"], pending["p"]
        slots = pending["slots"]
        pending["ngram_pool"] = ngram_pool
        pending["conv_pool"] = conv_pool
        if pending["fused"]:
            pending["ngram_stream"], pending["conv_prev"] = spec_rollback_stage(
                ngram_pool, conv_pool, slots, input_ids[prefix : prefix + n * p], p
            )
            return
        pending["conv_prev"] = conv_pool[slots]
        context = ngram_pool.shape[1]
        ids = torch.reshape(input_ids[prefix : prefix + n * p], [n, p]).to(ngram_pool.dtype)
        stream = torch.cat([ngram_pool[slots], ids], 1)
        # Window k of the unfold is the history after k rows.
        pending["ngram_candidates"] = stream.unfold(1, context, 1)[:, 1:]

    def stage_ple_conv_input(self, conv_input: torch.Tensor) -> None:
        """The generation rows' conv input (`[T, C]`, token-major), as the fused PLE launch
        wrote it into a buffer the forward allocated for this staging alone. A mixed batch's
        rows are copied out, so its context prefix is not kept alive through the draft loop."""
        pending = self._pending
        prefix, n, p = pending["prefix"], pending["n"], pending["p"]
        conv_x = torch.reshape(conv_input[prefix : prefix + n * p], [n, p, -1])
        pending["conv_x"] = conv_x.clone() if prefix else conv_x

    def stage_index(self, position_cache: torch.Tensor) -> None:
        """Before an attention layer's index store: on the step's first attention layer (the
        first to write the shared plane) the generation rows' position slots. The index-K
        slots of every layer were gathered when the step was opened."""
        pending = self._pending
        if pending["position"] is None:
            pages, within = pending["pages"], pending["within"]
            pending["position"] = (position_cache, position_cache[pages, within])
        pending["staged_layers"] += 1

    # -------------------------------------------------------------- commit ---

    def commit_speculative_states(
        self,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor,
        num_contexts: int,
    ) -> None:
        """Rewrite the staged planes to the accepted prefix. Called by the spec worker."""
        pending, self._pending = self._pending, None
        if pending is None:
            return
        n, p = pending["n"], pending["p"]
        assert num_contexts == pending["num_contexts"], (
            f"the worker commits with {num_contexts} context requests and the forward staged "
            f"{pending['num_contexts']}"
        )
        assert state_indices.shape[0] == num_contexts + n, (
            f"the worker hands {state_indices.shape[0]} slots for a batch the forward staged "
            f"as {num_contexts} + {n} requests"
        )
        assert pending.get("conv_x") is not None and pending["staged_layers"] > 0, (
            "a verify step staged neither its PLE rows nor any attention layer; the forward "
            "did not run the staging it opened"
        )
        ptrs, strides, _ = self._planes
        position, position_old = pending["position"]
        pages, within = pending["pages"], pending["within"]
        if pending["fused"]:
            spec_rollback_commit(
                num_accepted_tokens[num_contexts : num_contexts + n],
                state_indices[num_contexts:],
                pending["ngram_pool"],
                pending["ngram_stream"],
                pending["conv_pool"],
                pending["conv_prev"],
                pending["conv_x"],
                position,
                position_old,
                pages,
                within,
                ptrs,
                strides,
                pending["index_all"],
            )
            return
        accepted = num_accepted_tokens[num_contexts : num_contexts + n].to(torch.long)
        slots = state_indices[num_contexts:].to(torch.long)
        rows = torch.arange(n, device=accepted.device)
        ngram_pool, conv_pool = pending["ngram_pool"], pending["conv_pool"]
        state_len = conv_pool.shape[-1]
        ngram_pool[slots] = pending["ngram_candidates"][rows, accepted - 1]
        # [n, C, state_len + p]; window k of the unfold is the state after k tokens.
        history = torch.cat([pending["conv_prev"], torch.transpose(pending["conv_x"], 1, 2)], 2)
        conv_pool[slots] = history.unfold(2, state_len, 1)[rows, :, accepted]
        # [n * p]: True at every ordinal the sampler rejected.
        rejected = torch.reshape(
            torch.arange(p, device=accepted.device).unsqueeze(0) >= accepted.unsqueeze(1), [-1]
        )
        qsa_rollback_restore(ptrs, strides, pages, within, rejected, pending["index_all"])
        position[pages, within] = torch.where(
            rejected[:, None], position_old, position[pages, within]
        )


class ModelingV2Qwen435bA3bBf16Sm103Tp1(
    DecoderModelForCausalLM[Qwen435bA3bBf16Core, PretrainedConfig]
):
    """Qwen4-35B-A3B (BF16) at tp1 on sm_103, without speculation or with one-model MTP-Eagle."""

    #: PLE seeds a fresh request's n-gram history and conv state in its prefill only, so the
    #: engine must not run a one-token prompt as a decode row.
    resets_recurrent_state_in_context = True

    @classmethod
    def get_preferred_kv_cache_manager_version(cls, pretrained_config=None) -> str:
        """Prefer KV cache manager V2: PLE state (`ple_layer_cache`) and QSA's index and
        position planes exist only there."""
        return "V2"

    @staticmethod
    def check_checkpoint(model_config: ModelConfig) -> tuple:
        """Raise `NoTarget` unless the checkpoint is the BF16 Qwen4-35B-A3B one; return its
        `(text_config, vision_config)`.

        Part of `check_deployment`; `route` also calls it alone before it hands an unquantized
        checkpoint this ModelCore declines for an engine choice to the family's FP8 target, so a
        different checkpoint is never taken for this one."""
        cfg = model_config.pretrained_config
        text = getattr(cfg, "text_config", None)
        vision = getattr(cfg, "vision_config", None)
        if text is None or vision is None:
            raise NoTarget(
                f"{type(cfg).__name__} carries no text_config/vision_config; the ModelCore reads "
                "both halves of the normalized Qwen4-Exp composite"
            )
        quant_config = model_config.quant_config
        declared = [
            name
            for name, config in (("config", cfg), ("text_config", text))
            if getattr(config, "quantization_config", None)
        ]
        if quant_config.quant_algo is not None or model_config.quant_config_dict or declared:
            raise NoTarget(
                f"a quantized checkpoint (quant_algo={quant_config.quant_algo}, per-layer "
                f"quantization {bool(model_config.quant_config_dict)}, quantization_config in "
                f"{declared or 'neither config'}); the ModelCore runs the BF16 weights as stored"
            )
        if model_config.torch_dtype != torch.bfloat16:
            raise NoTarget(
                f"the engine runs the model in {model_config.torch_dtype}; the ModelCore is bf16"
            )
        differs = _differs(_text_fields(text), _TEXT)
        if differs:
            raise NoTarget(
                f"the text tower declares {differs}; the ModelCore implements Qwen4-35B-A3B's "
                f"{ {k: _TEXT[k] for k in differs} }"
            )
        differs = _differs(_vision_fields(vision), _VISION)
        if differs:
            raise NoTarget(
                f"the vision tower declares {differs}; the ModelCore implements Qwen4-35B-A3B's "
                f"{ {k: _VISION[k] for k in differs} }"
            )
        return text, vision

    @staticmethod
    def check_deployment(
        model_config: ModelConfig,
        llm_args: TorchLlmArgs,
        layout: str,
        compute_capability: tuple[int, int],
    ) -> None:
        """Raise `NoTarget` for a checkpoint or an engine choice this ModelCore does not run.

        `route` calls it for an unquantized checkpoint once the GPU is one the family serves, the
        parallel layout (`layout`: routing's `layout`) is one it names and the draft path is
        one-model MTP-Eagle or none, before it returns this class; `auto` then falls back to the
        built-in implementation instead of failing in the build.
        """
        if tuple(compute_capability) != _ARCH or layout != _LAYOUT:
            major, minor = compute_capability
            raise NoTarget(
                f"sm_{major}{minor} at {layout}; Qwen4-35B-A3B (BF16) runs at "
                f"{_LAYOUT} on sm_{_ARCH[0]}{_ARCH[1]}"
            )
        text, vision = ModelingV2Qwen435bA3bBf16Sm103Tp1.check_checkpoint(model_config)

        # The caches.
        kv_cache_config = llm_args.kv_cache_config
        kv_cache_quant_algo = engine_kv_cache_quant_algo(model_config, llm_args)
        if kv_cache_quant_algo is not None:
            raise NoTarget(
                f"a {kv_cache_quant_algo} KV cache (kv_cache_config.dtype="
                f"{kv_cache_config.dtype!r}); the ModelCore stores K/V in bf16"
            )
        if kv_cache_config.enable_block_reuse:
            raise NoTarget(
                "kv_cache_config.enable_block_reuse: the ModelCore runs without KV block reuse"
            )
        if llm_args.enable_chunked_prefill:
            raise NoTarget("enable_chunked_prefill: the ModelCore prefills each prompt whole")
        if kv_cache_config.use_kv_cache_manager_v2 is False:
            raise NoTarget(
                "kv_cache_config.use_kv_cache_manager_v2=False: the PLE state and QSA's index "
                "and position planes exist in KV cache manager V2 only"
            )
        windows = kv_cache_config.max_attention_window
        full = llm_args.max_seq_len or model_config.max_seq_len or text.max_position_embeddings
        if windows is not None and any(w < full for w in windows):
            raise NoTarget(
                f"kv_cache_config.max_attention_window={windows}; the ModelCore implements no "
                "sliding window: every attention layer's window is max_seq_len"
            )
        state_dtype = effective_mamba_ssm_cache_dtype(
            model_config, kv_cache_config.mamba_ssm_cache_dtype
        )
        if state_dtype != _SSM_STATE_DTYPE or getattr(
            kv_cache_config, "mamba_ssm_stochastic_rounding", False
        ):
            raise NoTarget(
                f"a {state_dtype} recurrent-state cache (kv_cache_config.mamba_ssm_cache_dtype="
                f"{kv_cache_config.mamba_ssm_cache_dtype!r}, stochastic rounding "
                f"{getattr(kv_cache_config, 'mamba_ssm_stochastic_rounding', False)}); the "
                f"ModelCore keeps the Gated-DeltaNet state in {_SSM_STATE_DTYPE}, rounded to "
                "nearest"
            )

        # The engine's kernels and graphs around the forward.
        sparse = model_config.sparse_attention_config
        if getattr(sparse, "algorithm", None) != "qsa":
            raise NoTarget(
                f"sparse_attention_config={sparse!r}; the ModelCore runs QSA, the architecture's "
                "own sparse attention"
            )
        threshold = sparse.seq_len_threshold
        if (
            (threshold is not None and threshold > text.indexer_budget)
            or sparse.enable_heuristic_topk
            or sparse.index_share_for_mtp_iteration
        ):
            raise NoTarget(
                f"sparse_attention_config={sparse!r}; the ModelCore runs QSA at the checkpoint's "
                f"budget ({text.indexer_budget} tokens, dense below it), the exact top-k, and "
                "the indexer on every draft step"
            )
        if llm_args.attn_backend != "TRTLLM":
            raise NoTarget(
                f"attn_backend={llm_args.attn_backend!r}; the ModelCore reads the TRTLLM "
                "attention metadata"
            )
        if getattr(llm_args, "cache_transceiver_config", None) is not None:
            # A disaggregated generation worker binds the draft layer to the trunk's manager,
            # while this ModelCore expects a draft manager of its own at tp1.
            raise NoTarget(
                "cache_transceiver_config: the ModelCore does not run as a disaggregated worker; "
                "the built-in implementation does"
            )
        if str(model_config.moe_backend_requested).upper() != "AUTO":
            raise NoTarget(
                f"moe_config.backend={model_config.moe_backend_requested!r}; the ModelCore runs "
                "its routed experts on the kernels it chooses (AUTO)"
            )
        prefill_graph = str(llm_args.prefill_cuda_graph_backend.value)
        if prefill_graph != "disabled":
            raise NoTarget(
                f"prefill_cuda_graph_backend={prefill_graph!r}; the ModelCore runs the prefill "
                "step eagerly"
            )
        mm_config = llm_args.multimodal_config
        if mm_config is not None and mm_config.encoder_attention_backend:
            raise NoTarget(
                "multimodal_config.encoder_attention_backend="
                f"{mm_config.encoder_attention_backend}; the ModelCore's vision tower runs its "
                "own attention"
            )
        if getattr(mm_config, "vision_gpu_normalize", False):
            raise NoTarget(
                "multimodal_config.vision_gpu_normalize: the input processor then ships uint8 "
                "pixels, and the vision tower takes them normalized, in bf16"
            )

        # Speculation.
        spec = model_config.spec_config
        if spec is None:
            return
        mode = spec.spec_dec_mode
        if not isinstance(spec, MTPDecodingConfig) or not mode.is_mtp_eagle_one_model():
            raise NoTarget(
                f"speculative decoding {mode.name}; the ModelCore runs one-model "
                "MTP-Eagle or no speculative decoding"
            )
        if (
            spec.num_nextn_predict_layers not in (None, text.mtp_num_hidden_layers)
            or spec.uses_replacement_heads
        ):
            raise NoTarget(
                f"MTP heads other than the checkpoint's {text.mtp_num_hidden_layers} MTP layer "
                f"(num_nextn_predict_layers={spec.num_nextn_predict_layers}, speculative_model="
                f"{spec.speculative_model!r})"
            )
        if (
            spec.use_dynamic_tree
            or getattr(spec, "eagle_choices", None) is not None
            or spec.max_total_draft_tokens != spec.max_draft_len
        ):
            raise NoTarget(
                "an MTP draft other than one linear chain over the checkpoint's MTP layer"
            )
        if spec.max_draft_len not in _MAX_DRAFT_LENS:
            raise NoTarget(
                f"max_draft_len={spec.max_draft_len}; the ModelCore drafts at depth "
                f"{' or '.join(map(str, _MAX_DRAFT_LENS))}"
            )
        changed = {
            name: getattr(spec, name)
            for name in _SPEC_FIELDS_AT_DEFAULT
            if getattr(spec, name) != MTPDecodingConfig.model_fields[name].default
        }
        if changed:
            raise NoTarget(
                f"speculative_config sets {changed}; the ModelCore runs MTP with those at their "
                "defaults"
            )
        if not is_gdn_replay_enabled():
            raise NoTarget(
                "MTP with TRTLLM_USE_GDN_REPLAY=0: the ModelCore verifies its Gated-DeltaNet rows "
                "on the cached replay only; leave TRTLLM_USE_GDN_REPLAY unset"
            )

    def __init__(self, model_config: ModelConfig):
        cfg = model_config.pretrained_config
        assert cfg is not None
        # Adopt the engine-normalized text tower (`Qwen4ExpTextConfig`) as the model's config:
        # everything that sizes the pools reads `model_engine.model.model_config.
        # pretrained_config`. The swap is in place because the engine keeps its own reference
        # to this `ModelConfig`.
        text = getattr(cfg, "text_config", None)
        assert text is not None, (
            "this ModelCore is the language tower of the composite Qwen4-Exp export; "
            "pretrained_config carries no text_config"
        )
        assert getattr(text, "architectures", None) == ["Qwen4ExpForCausalLM"], (
            f"the text tower must be the normalized Qwen4-Exp text config; got architectures "
            f"{getattr(text, 'architectures', None)!r}"
        )
        composite = cfg
        model_config.pretrained_config = text
        super().__init__(
            Qwen435bA3bBf16Core(model_config, composite),
            config=model_config,
            hidden_size=text.hidden_size,
            vocab_size=text.vocab_size,
        )
        assert self.lm_head.weight.dtype == torch.bfloat16, (
            f"expected a bf16 lm_head; the shell built {self.lm_head.weight.dtype}"
        )
        # No separate draft checkpoint: the MTP module's weights are the checkpoint's own.
        self.draft_config = None
        # The speculative branch (split mode), built only when `speculative_config` asked for
        # it: the engine's MTP-Eagle worker over `DraftModel`.
        self.spec_config = getattr(model_config, "spec_config", None)
        self.draft_model = None
        self.spec_worker = None
        self.use_separate_draft_kv_cache = False
        if self.spec_config is not None:
            self.draft_model = DraftModel(self.model, self.lm_head, self.logits_processor)
            # Must match what the resource manager decided: the draft step is handed the draft
            # manager the engine built for the MTP layer.
            self.use_separate_draft_kv_cache = should_use_separate_draft_kv_cache(self.spec_config)
            self.spec_worker = get_spec_worker(
                self.spec_config,
                model_config,
                model_config.mapping,
                use_separate_draft_kv_cache=self.use_separate_draft_kv_cache,
            )
            assert self.spec_worker is not None, (
                f"the engine resolved no spec worker for spec_dec_mode "
                f"{self.spec_config.spec_dec_mode!r}"
            )
            self.spec_worker.set_draft_model(self.draft_model)
            # The PLE pools and the QSA side caches are written per verify row and nothing the
            # runtime owns rolls them back; the worker calls this after its draft loop, inside
            # the same forward.
            self.spec_worker.register_auxiliary_state_handler(self.model.spec_rollback)
        # Media placeholder ids for the executor; built lazily (`__init__` runs under meta
        # init).
        self._mm_token_ids_value = (self.model.image_token_id, self.model.video_token_id)
        self._mm_token_ids_cache: torch.Tensor | None = None
        # Built once the weights are real (`post_load_weights`).
        self.vision_tower: _vision.VisionTower | None = None

    @property
    def multimodal_token_ids(self) -> torch.Tensor:
        """Placeholder ids whose rows vision embeddings replace. This checkpoint's
        placeholders are in vocabulary, so the executor's out-of-vocabulary fallback would
        select nothing."""
        if self._mm_token_ids_cache is None:
            self._mm_token_ids_cache = torch.tensor(self._mm_token_ids_value, dtype=torch.int32)
        return self._mm_token_ids_cache

    @property
    def multimodal_data_device_paths(self) -> list[str]:
        """Tensors under `multimodal_data` the executor moves to the device. Absent, it moves
        everything, putting the `(t, h, w)` grids the tower reads on the host there too."""
        return list(_vision.DEVICE_PATHS)

    def validate_request(self, request) -> None:
        """Admission check, run by the executor on every new request: a media request the
        vision tower would assert on fails here as its own error (`vision.validate_request`);
        a text request returns at once."""
        _vision.validate_request(self.vision_tower, request)

    def _splice_vision(
        self, input_ids: torch.Tensor, rows: torch.Tensor, mm_token_indices: torch.Tensor
    ) -> torch.Tensor:
        """The step's token embedding `[T, hidden]` with the vision tower's `rows` (one per
        placeholder, in packed-batch order: `vision.multimodal_embeds`) written over the
        placeholder rows `mm_token_indices` of the prompt's own `input_ids`. The placeholders
        are in vocabulary, so every row is looked up first. `input_ids` is left as it is: the
        PLE n-gram hash and the MTP draft read the prompt's ids, placeholders included."""
        inputs_embeds = nn.functional.embedding(input_ids, self.model.w["embed"])
        inputs_embeds.index_copy_(0, mm_token_indices, rows)
        return inputs_embeds

    def forward(
        self,
        attn_metadata: AttentionMetadata,
        input_ids: torch.IntTensor | None = None,
        position_ids: torch.IntTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        return_context_logits: bool = False,
        spec_metadata=None,
        lora_params: dict | None = None,
        **kwargs,
    ):
        """One engine step: on a step with media the token embedding with the vision rows
        spliced in (`_splice_vision`), the core's `begin_step`, then the base forward with every
        argument it was handed (`resource_manager` stays in `**kwargs`). The base forward
        gathers the rows the sampler reads and runs `lm_head` over the core's stack-final
        mix. `input_ids` stays the prompt's own ids throughout.

        With a spec worker the shell owns the logits gather, as `SpecDecOneEngineForCausalLM`
        does (the rows the sampler verifies, `spec_metadata.gather_ids`, through the worker's
        `target_logits`), and hands the worker the trunk's ungathered stream rows, which the
        MTP module reads."""
        assert inputs_embeds is None, (
            "this ModelCore computes its token embedding itself; an engine-supplied "
            "inputs_embeds is not implemented"
        )
        vision = _vision.multimodal_embeds(self.vision_tower, kwargs)
        if vision is not None:
            inputs_embeds = self._splice_vision(input_ids, *vision)
        self.model.begin_step(
            attn_metadata,
            input_ids,
            position_ids,
            inputs_embeds=inputs_embeds,
            lora_params=lora_params,
            spec_metadata=spec_metadata,
        )
        if self.spec_worker is None:
            return super().forward(
                attn_metadata,
                input_ids,
                position_ids,
                inputs_embeds,
                return_context_logits,
                spec_metadata,
                lora_params,
                **kwargs,
            )
        final, hc = self.model(
            attn_metadata=attn_metadata,
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            lora_params=lora_params,
            spec_metadata=spec_metadata,
            **kwargs,
        )
        gather_ids = spec_metadata.gather_ids
        if (
            spec_metadata.skip_verify_row_gather
            and attn_metadata.num_contexts == 0
            and gather_ids.shape[0] == final.shape[0]
        ):
            # A generation-only step gathers every row in order.
            rows = final
        else:
            rows = final[gather_ids]
        logits = self.spec_worker.target_logits(
            rows,
            self.lm_head,
            self.logits_processor,
            attn_metadata,
            spec_metadata,
            self.draft_model,
        )
        return self.spec_worker(
            input_ids=input_ids,
            position_ids=position_ids,
            hidden_states=hc,
            logits=logits,
            attn_metadata=attn_metadata,
            spec_metadata=spec_metadata,
            draft_model=self.draft_model,
            resource_manager=kwargs.get("resource_manager"),
        )

    def load_weights(self, weights, *args, **kwargs):
        _weights.MODEL_WEIGHTS.load(self, weights)

    def post_load_weights(self):
        super().post_load_weights()
        self.model.post_load_weights()
        self.vision_tower = _vision.VisionTower(self.model.w, self.model.vision_config)
        self.vision_tower.warm_up()
