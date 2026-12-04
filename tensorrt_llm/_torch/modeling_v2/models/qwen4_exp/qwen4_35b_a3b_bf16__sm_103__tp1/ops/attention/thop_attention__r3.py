# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused attention core with fully explicit state: paged KV-cache append + masked FMHA.

This target's copy of the catalog entry `catalog/attention/thop_attention.py`, certified at the
calls qwen4_35b_a3b_bf16 makes. `__call__`, `reference`, `softmax_stats` and `is_valid` are the
catalog's, unchanged; `CELLS`, `ARCHS` and `note` are this target's.

Wraps ``FallbackFmha.attention``, which runs each phase on the first native
FMHA library that serves it. Every piece of batch state
and layer config arrives as an explicit argument; native runners are cached
by static configuration, device, and thread.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from tensorrt_llm._torch.attention.backends.fmha.fallback import FallbackFmha
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: attention_input_type. 0 is the standard append-and-attend path; 1 and 2 are
#: MLA's context and generation phases.
STANDARD, MLA_CONTEXT, MLA_GENERATION = 0, 1, 2

#: The engine's `max_seq_len` per unit (`py_executor_creator`): 5120, widened under one-model MTP
#: by `tokens_per_gen_step - 1` for the overlap scheduler, `get_num_extra_kv_tokens`
#: (`max_draft_len - 1`) and `tokens_per_gen_step - 1` again: 5122 at depth 1, 5128 at depth 3.
MAX_SEQ_LEN_CORE, MAX_SEQ_LEN_MTP, MAX_SEQ_LEN_MTP3 = 5120, 5122, 5128

#: `max_num_tokens`, the LLM API default the units keep: the most q rows one call carries.
MAX_NUM_TOKENS = 8192

#: The release deployment (`max_batch_size` 16, `max_num_tokens` 32768, MTP depth 3) with
#: `max_seq_len` 32768, or unset: `resolve_max_seq_len` then takes the checkpoint's
#: `max_position_embeddings`, 1048576, and one-model MTP3 widens it by 8 as above.
RELEASE_MAX_BATCH, RELEASE_MAX_NUM_TOKENS = 16, 32768
MAX_SEQ_LEN_RELEASE, MAX_SEQ_LEN_UNSET, MAX_SEQ_LEN_UNSET_MTP3 = 32768, 1048576, 1048584

#: qwen4_35b_a3b_bf16's full-attention call: the ten trunk layers (mapping rows 3, 7, ..., 39) and
#: the MTP draft layer over its separate draft KV cache. Packed-QKV causal GQA, 16 q / 2 kv heads
#: of 256 (8 q heads per kv head), over a bf16 pool of 32-token pages; rope, the q/k norms and the
#: sigmoid output gate run outside. `max_num_requests` is the engine's `max_batch_size`, which is
#: also the block-offset table's row count, so a cell's batch fills fewer rows than the table has.
QWEN4_35B_DENSE = dict(
    input_type=STANDARD,
    num_heads=16,
    num_kv_heads=2,
    head_size=256,
    v_head_dim=256,
    sinks=False,
    window=None,
    quant_mode=0,
    mask_type=1,
    tokens_per_block=32,
    max_num_requests=64,
    use_paged_context_fmha=True,
)


def _spread(batch: int, longest: int) -> tuple[int, ...]:
    """`batch` histories rising evenly from 1 to `longest` tokens: one-page, page-boundary and
    multi-page sequences in one step."""
    return tuple(1 + (longest - 1) * i // (batch - 1) for i in range(batch))


def _step(
    cached,
    new,
    num_contexts: int,
    p: int,
    max_seq_len: int,
    max_num_requests: int = QWEN4_35B_DENSE["max_num_requests"],
    max_num_tokens: int = MAX_NUM_TOKENS,
) -> dict:
    """One call: `cached` tokens already in the pool and `new` q rows per sequence, contexts
    first. `max_context_length` is the metadata's `min(max_seq_len, max_num_tokens)`, the
    block-offset row is `max_seq_len` in pages wide and the pool holds the step's pages plus 32
    it never writes."""
    tpb = QWEN4_35B_DENSE["tokens_per_block"]
    pages = sum(-(-(c + n) // tpb) for c, n in zip(cached, new))
    return dict(
        QWEN4_35B_DENSE,
        cached=tuple(cached),
        new=tuple(new),
        num_contexts=num_contexts,
        predicted_tokens_per_seq=p,
        max_seq_len=max_seq_len,
        max_num_requests=max_num_requests,
        max_num_tokens=max_num_tokens,
        max_context_length=min(max_seq_len, max_num_tokens),
        max_blocks_per_seq=-(-max_seq_len // tpb),
        num_blocks=pages + 32,
    )


def _release(cached, new, num_contexts: int, p: int, max_seq_len: int) -> dict:
    """A call of the release deployment: 16 block-offset rows, up to 32768 q rows."""
    return _step(
        cached,
        new,
        num_contexts,
        p,
        max_seq_len,
        max_num_requests=RELEASE_MAX_BATCH,
        max_num_tokens=RELEASE_MAX_NUM_TOKENS,
    )


class ThopAttention(OpWrapper):
    """Append this step's K/V to the paged cache, then attend over it.

    qwen4_35b_a3b_bf16 runs the native phased ``AttentionOp`` through
    ``FallbackFmha.attention`` as packed GQA over a bf16 pool, for its
    full-attention layers and its MTP draft layer.

    Writes rows `[:num_tokens]` of `output` and returns `output` -- the same
    buffer, mutated and handed back so a call site can show what it touched
    without allocating.
    """

    ARCHS = frozenset({Arch.SM_103})

    # Context steps are fresh (chunked prefill and block reuse are off), at most `max_num_tokens`
    # rows; decode is P = 1, the MTP verify P = 2 and the MTP3 verify P = 4, at 1..64 requests;
    # a mixed step carries its context requests ahead of its generation requests.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="prefill: fresh contexts of 70 and 33 rows on the paged-context path",
            spec=_step((0, 0), (70, 33), 2, 1, MAX_SEQ_LEN_CORE),
        ),
        Cell(
            why="prefill at max_num_tokens: fresh 5120- and 3072-row contexts, 8192 rows",
            spec=_step((0, 0), (5120, 3072), 2, 1, MAX_SEQ_LEN_CORE),
        ),
        Cell(
            why="decode P=1: one row per request over page-crossing histories 70 and 35",
            spec=_step((70, 35), (1, 1), 0, 1, MAX_SEQ_LEN_CORE),
        ),
        Cell(
            why="decode P=1 at 64 requests: histories 1..5119, KV to max_seq_len 5120",
            spec=_step(_spread(64, 5119), (1,) * 64, 0, 1, MAX_SEQ_LEN_CORE),
        ),
        Cell(
            why="MTP verify P=2 (max_draft_len 1): histories 70 and 35",
            spec=_step((70, 35), (2, 2), 0, 2, MAX_SEQ_LEN_MTP),
        ),
        Cell(
            why="MTP verify P=2 at 64 requests: histories 1..5118, 128 q rows",
            spec=_step(_spread(64, 5118), (2,) * 64, 0, 2, MAX_SEQ_LEN_MTP),
        ),
        Cell(
            why="MTP3 verify P=4 (max_draft_len 3): histories 70 and 35",
            spec=_step((70, 35), (4, 4), 0, 4, MAX_SEQ_LEN_MTP3),
        ),
        Cell(
            why="MTP3 verify P=4 at 64 requests: histories 1..5116, 256 q rows",
            spec=_step(_spread(64, 5116), (4,) * 64, 0, 4, MAX_SEQ_LEN_MTP3),
        ),
        Cell(
            why="mixed step: a fresh 4000-row context ahead of 63 decode rows over histories "
            "1..5119",
            spec=_step((0,) + _spread(63, 5119), (4000,) + (1,) * 63, 1, 1, MAX_SEQ_LEN_CORE),
        ),
        Cell(
            why="MTP3 verify P=4 at 64 requests over histories 1..5119: KV extents to 5123, "
            "the deepest row max_seq_len 5128 admits",
            spec=_step(_spread(64, 5119), (4,) * 64, 0, 4, MAX_SEQ_LEN_MTP3),
        ),
        # Up to 32 generation requests over histories of 1100 tokens or more split the KV range
        # across CTAs: the multi-CTA decode kernels, at each P.
        Cell(
            why="multi-CTA decode P=1 at 8 requests: histories 1..5119, KV split across CTAs",
            spec=_step(_spread(8, 5119), (1,) * 8, 0, 1, MAX_SEQ_LEN_CORE),
        ),
        Cell(
            why="multi-CTA decode P=1 at 32 requests: histories 1..5119, the largest batch "
            "that splits the KV range",
            spec=_step(_spread(32, 5119), (1,) * 32, 0, 1, MAX_SEQ_LEN_CORE),
        ),
        Cell(
            why="multi-CTA MTP verify P=2 at 32 requests: histories 1..5118, grouped Q16 tile",
            spec=_step(_spread(32, 5118), (2,) * 32, 0, 2, MAX_SEQ_LEN_MTP),
        ),
        Cell(
            why="multi-CTA MTP3 verify P=4 at 32 requests: histories 1..5116, grouped Q32 tile",
            spec=_step(_spread(32, 5116), (4,) * 32, 0, 4, MAX_SEQ_LEN_MTP3),
        ),
        Cell(
            why="MTP3 verify P=4 at 24 requests over short histories 1..200: the grouped Q16 "
            "tile at P=4",
            spec=_step(_spread(24, 200), (4,) * 24, 0, 4, MAX_SEQ_LEN_MTP3),
        ),
        Cell(
            why="MTP3 draft layer P=1 at 32 requests: histories 1..5127, KV to max_seq_len 5128",
            spec=_step(_spread(32, 5127), (1,) * 32, 0, 1, MAX_SEQ_LEN_MTP3),
        ),
        # The release deployment: dense attention runs while every sequence is at most 2048
        # tokens (the QSA top-k), at most 16 requests, 32768 q rows.
        Cell(
            why="release decode P=1 at 16 requests, max_seq_len 32768: histories 1..2047, KV to "
            "the 2048-token dense bound",
            spec=_release(_spread(16, 2047), (1,) * 16, 0, 1, MAX_SEQ_LEN_RELEASE),
        ),
        Cell(
            why="release MTP3 verify P=4 at 16 requests, max_seq_len unset (1048584 after the "
            "MTP3 widening): histories 1..2044, KV to 2048",
            spec=_release(_spread(16, 2044), (4,) * 16, 0, 4, MAX_SEQ_LEN_UNSET_MTP3),
        ),
        Cell(
            why="release prefill at max_num_tokens 32768: 16 fresh 2048-row contexts, "
            "max_seq_len unset (1048576), max_context_length 32768",
            spec=_release((0,) * 16, (2048,) * 16, 16, 1, MAX_SEQ_LEN_UNSET),
        ),
    )

    note = """
    Source: `FallbackFmha.attention` (`_torch/attention/backends/fmha/
    fallback.py`) hands each phase to the nanobind `thop.run_context` /
    `thop.run_generation`, which on sm_103 ran every cell on TRTLLM-Gen FMHA.
    Context phase: `fmhaSm103aKernel_QkvBfloat16OBfloat16H256PagedKvCausalP32
    VarSeqQ128Kv128StaticContext` (70 + 33 rows) and `...PersistentContext`
    (8192 rows, 32768 release prefill rows, and the 4000-row context of the
    mixed step), cubins in the wheel: no compile is logged for them.
    Generation phase: compiled for sm_103a through NVRTC at the first call of
    each kernel (the "TRTLLM-Gen FMHA generateAndCompileKernel took" warning,
    5.5-6.7 s each), so every generation cell ran the JIT path. Kernels
    compiled and driven across the 19 cells:
    - single-CTA `...DenseP32VarSeqQ8Kv256StaticSwapsAbForGen` (P = 1 at 2 and
      64 requests, mixed step's 63 decode rows, P = 2 and P = 4 at 2 requests);
    - single-CTA `...CausalP32VarSeqQ16Kv256StaticGroupedSwapsAbForGen` (P = 2
      at 64 requests; P = 4 at 24 requests over short histories 1..200);
    - single-CTA `...CausalP32VarSeqQ32Kv256StaticGroupedSwapsAbForGen` (P = 4
      at 64 requests);
    - multi-CTA `...DenseP32MultiCtasKvVarSeqQ8Kv256StaticSwapsAbForGen` (P = 1
      at 8 requests over histories 1..5119);
    - multi-CTA `...DenseP32MultiCtasKvCgaVarSeqQ8Kv256StaticSwapsAbForGen`
      (P = 1 at 32 requests at max_seq_len 5120 and 5128, and release P = 1 at
      16 requests, max_seq_len 32768);
    - multi-CTA `...CausalP32MultiCtasKvCgaVarSeqQ16Kv256StaticGroupedSwapsAb
      ForGen` (P = 2 at 32 requests over histories 1..5118);
    - multi-CTA `...CausalP32MultiCtasKvCgaVarSeqQ32Kv256StaticGroupedSwapsAb
      ForGen` (P = 4 at 32 requests over histories 1..5116, and release P = 4
      at 16 requests, max_seq_len 1048584).

    Band: the catalog's, 8 bf16 ulp element-wise against each row's max |ref|
    and 4 of relative RMS. Across all 19 cells the outputs use 0.157-0.250 of
    the element gate and 0.099-0.196 of the RMS gate. Each cell also measures
    the wrong models the band must separate, against atol 5e-3 + rtol 1.6e-2:
    q head h on kv head h % 2 instead of h // 8 sits 149.6x-631.5x outside, a
    draft or context row seeing its later siblings (full block) 51.1x-858.8x,
    a call that never read the pool (history dropped) 137.2x-518.3x.

    Index sizes: at the release envelope (`max_num_tokens` 32768, `max_seq_len`
    unset = 1048576, MTP3 widened by 8 to 1048584), `qkv` is at most
    32768 x 5120 = 1.68e8 elements (~12.8x below 2^31) and `block_offsets` is
    [1, 16, 2, 32769] = 1.05e6 int32 entries.

    `local_layer_idx` is the KV cache manager's mapping *row* -- the layer's
    `layer_offsets` entry -- and the pool-base shift comes from the row's
    layer column; an index computed by counting attention layers addresses a
    sibling's slabs and returns plausible output. The cells drive a
    single-layer pool at row 0, as the MTP draft layer's own draft KV cache
    is; the trunk's rows 3, 7, ..., 39 of the hybrid manager's 40-row mapping
    are not driven here (the catalog entry drives the same addressing at
    rows of Qwen3.8's 48-row mapping, at 24/2/256).

    `reference` covers the masked-softmax half. The append half -- that this
    step's K/V land in the right pool slots -- is what the test checks by
    reading the pool back bitwise, with every page and page tail no append
    should have written still zero.

    predicted_tokens_per_seq (P) is the q-row count of every generation
    sequence, token-major within it; the append writes all P and
    `sequence_length` must count them. P alone makes the within-block mask
    bottom-right causal: every `spec_decoding_*` tensor stays None and
    `is_spec_decoding_enabled` False, which is what sm_103 passes for a linear
    draft. Nothing checks q's row count against P.

    The kv head count moves the compiled decode kernel at fixed Hq and D
    (the catalog measured 24/2/256 on a VarSeqQ16 variant and 24/4/256 on
    VarSeqQ8), so 16/2/256, 8 q heads per kv head, is certified here as a
    geometry of its own and not by the catalog's 24/2/256 cells.

    `use_paged_context_fmha` is output-inert over a bf16 pool (the catalog
    measured it bitwise against the packed path with nothing cached); the
    cells run it on, as the target passes it. The sparse / skip-softmax
    arguments are bitwise inert in the standard configuration (catalog,
    24/2/256): passing them does not buy sparse attention, and this target's
    QSA sparse steps use their own ops.

    Not certified: multi-CTA Q8 at P = 2 (batches 1..8) and P = 4 (batches
    1..4) and multi-CTA grouped Q16 at P = 4 (batch 8) are not separate cells
    (probed earlier in a 99-batch sweep, all within 0.250 element / 0.200 RMS
    gate); the trunk's hybrid 40-row pool mapping (rows 3, 7, ..., 39) and
    full engine pool page counts (>100k pages); release MTP3 at explicit
    `max_seq_len` 32768 (widened to 32776) and MTP depth-1 draft `max_seq_len`
    5122; the vision tower's encoder mode (16/16/72, certified on the shared
    catalog entry); sm_100 and sm_107.

    Generation kernels JIT through NVRTC and find their headers with `pip show
    tensorrt_llm`: a `pip` on PATH that cannot see the install fails every
    generation call, and the first failure poisons the process ("Jitify fatal
    error: Uninitialized").
    """

    def __call__(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        output: torch.Tensor,
        output_sf: Optional[torch.Tensor],
        workspace: Optional[torch.Tensor],
        sequence_length: torch.Tensor,
        host_past_key_value_lengths: torch.Tensor,
        host_total_kv_lens: torch.Tensor,
        context_lengths: torch.Tensor,
        host_context_lengths: torch.Tensor,
        host_request_types: torch.Tensor,
        max_context_q_len_override: Optional[int],
        kv_cache_block_offsets: Optional[torch.Tensor],
        host_kv_cache_pool_pointers: Optional[torch.Tensor],
        host_kv_cache_pool_mapping: Optional[torch.Tensor],
        cache_indirection: Optional[torch.Tensor],
        kv_scale_orig_quant: Optional[torch.Tensor],
        kv_scale_quant_orig: Optional[torch.Tensor],
        out_scale: Optional[torch.Tensor],
        rotary_inv_freq: Optional[torch.Tensor],
        rotary_cos_sin: Optional[torch.Tensor],
        latent_cache: Optional[torch.Tensor],
        q_pe: Optional[torch.Tensor],
        block_ids_per_seq: Optional[torch.Tensor],
        attention_sinks: Optional[torch.Tensor],
        is_fused_qkv: bool,
        update_kv_cache: bool,
        predicted_tokens_per_seq: int,
        local_layer_idx: int,
        num_heads: int,
        num_kv_heads: int,
        head_size: int,
        tokens_per_block: Optional[int],
        max_num_requests: int,
        max_context_length: int,
        max_seq_len: int,
        attention_window_size: int,
        beam_width: int,
        mask_type: int,
        quant_mode: int,
        q_scaling: float,
        position_embedding_type: int,
        rope_dim: int,
        rope_base: float,
        rope_scale_type: int,
        rope_scale: float,
        rope_short_m_scale: float,
        rope_long_m_scale: float,
        rope_max_positions: int,
        rope_original_max_positions: int,
        use_paged_context_fmha: bool,
        attention_input_type: Optional[int],
        is_mla_enable: bool,
        chunked_prefill_buffer_batch_size: Optional[int],
        q_lora_rank: Optional[int],
        kv_lora_rank: Optional[int],
        qk_nope_head_dim: Optional[int],
        qk_rope_head_dim: Optional[int],
        v_head_dim: Optional[int],
        rope_append: Optional[bool],
        mrope_rotary_cos_sin: Optional[torch.Tensor],
        mrope_position_deltas: Optional[torch.Tensor],
        helix_position_offsets: Optional[torch.Tensor],
        helix_is_inactive_rank: Optional[torch.Tensor],
        attention_chunk_size: Optional[int],
        softmax_stats_tensor: Optional[torch.Tensor],
        is_spec_decoding_enabled: bool,
        use_spec_decoding: bool,
        is_spec_dec_tree: bool,
        spec_decoding_generation_lengths: Optional[torch.Tensor],
        spec_decoding_position_offsets: Optional[torch.Tensor],
        spec_decoding_packed_mask: Optional[torch.Tensor],
        spec_decoding_bl_tree_mask_offset: Optional[torch.Tensor],
        spec_decoding_bl_tree_mask: Optional[torch.Tensor],
        spec_bl_tree_first_sparse_mask_offset_kv: Optional[torch.Tensor],
        sparse_kv_indices: Optional[torch.Tensor],
        sparse_kv_offsets: Optional[torch.Tensor],
        sparse_attn_indices: Optional[torch.Tensor],
        sparse_attn_offsets: Optional[torch.Tensor],
        sparse_attn_indices_block_size: int,
        num_sparse_topk: Optional[int] = None,
        sparse_attn_kv_lens: Optional[torch.Tensor] = None,
        skip_softmax_threshold_scale_factor_prefill: Optional[float] = None,
        skip_softmax_threshold_scale_factor_decode: Optional[float] = None,
        skip_softmax_stat: Optional[torch.Tensor] = None,
        cu_q_seqlens: Optional[torch.Tensor] = None,
        cu_kv_seqlens: Optional[torch.Tensor] = None,
        fmha_scheduler_counter: Optional[torch.Tensor] = None,
        mla_bmm1_scale: Optional[torch.Tensor] = None,
        mla_bmm2_scale: Optional[torch.Tensor] = None,
        quant_q_buffer: Optional[torch.Tensor] = None,
        flash_mla_tile_scheduler_metadata: Optional[torch.Tensor] = None,
        flash_mla_num_splits: Optional[torch.Tensor] = None,
        sage_attn_num_elts_per_blk_q: int = 0,
        sage_attn_num_elts_per_blk_k: int = 0,
        sage_attn_num_elts_per_blk_v: int = 0,
        sage_attn_qk_int8: bool = False,
        num_contexts: int = 0,
        num_ctx_tokens: int = 0,
        trtllm_gen_jit_warmup: bool = False,
        aux_kv_cache_pool_ptr: Optional[int] = None,
        is_cross: bool = False,
        cross_kv: Optional[torch.Tensor] = None,
        relative_attention_bias: Optional[torch.Tensor] = None,
        relative_attention_max_distance: int = 0,
        spec_decoding_target_max_draft_tokens: Optional[int] = None,
        quant_scale_qkv: Optional[torch.Tensor] = None,
        dsv4_inv_rope_cos_sin_cache: Optional[torch.Tensor] = None,
        enable_dsv4_epilogue_fusion: bool = False,
        # Defaults match what the in-tree caller
        # (attention/backends/fmha/fallback.py) passes on a dense, non-sparse,
        # non-folded path -- which is the path both migrated targets are on.
        max_num_sequences: Optional[int] = None,
        force_prepare_spec_dec_tree_mask: bool = False,
        kv_norm_weight: Optional[torch.Tensor] = None,
        kv_norm_eps: float = 1e-6,
        skip_correction_threshold: float = 0.0,
    ) -> torch.Tensor:
        """Writes `output` in place and returns it -- the op destroys its
        prior contents in rows `[:num_tokens]`, so a caller that wants them
        has to have kept its own copy beforehand."""
        if is_mla_enable and q_lora_rank is None:
            raise ValueError("q_lora_rank must be an int for MLA; use 0 when there is no q-LoRA.")
        FallbackFmha.attention(
            q=q,
            k=k,
            v=v,
            output=output,
            output_sf=output_sf,
            workspace=workspace,
            sequence_length=sequence_length,
            host_past_key_value_lengths=host_past_key_value_lengths,
            host_total_kv_lens=host_total_kv_lens,
            context_lengths=context_lengths,
            host_context_lengths=host_context_lengths,
            host_request_types=host_request_types,
            max_context_q_len_override=max_context_q_len_override,
            kv_cache_block_offsets=kv_cache_block_offsets,
            host_kv_cache_pool_pointers=host_kv_cache_pool_pointers,
            host_kv_cache_pool_mapping=host_kv_cache_pool_mapping,
            cache_indirection=cache_indirection,
            kv_scale_orig_quant=kv_scale_orig_quant,
            kv_scale_quant_orig=kv_scale_quant_orig,
            out_scale=out_scale,
            rotary_inv_freq=rotary_inv_freq,
            rotary_cos_sin=rotary_cos_sin,
            latent_cache=latent_cache,
            q_pe=q_pe,
            block_ids_per_seq=block_ids_per_seq,
            attention_sinks=attention_sinks,
            is_fused_qkv=is_fused_qkv,
            update_kv_cache=update_kv_cache,
            predicted_tokens_per_seq=predicted_tokens_per_seq,
            local_layer_idx=local_layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            tokens_per_block=tokens_per_block,
            max_num_requests=max_num_requests,
            max_context_length=max_context_length,
            max_seq_len=max_seq_len,
            attention_window_size=attention_window_size,
            beam_width=beam_width,
            mask_type=mask_type,
            quant_mode=quant_mode,
            q_scaling=q_scaling,
            position_embedding_type=position_embedding_type,
            rope_dim=rope_dim,
            rope_base=rope_base,
            rope_scale_type=rope_scale_type,
            rope_scale=rope_scale,
            rope_short_m_scale=rope_short_m_scale,
            rope_long_m_scale=rope_long_m_scale,
            rope_max_positions=rope_max_positions,
            rope_original_max_positions=rope_original_max_positions,
            use_paged_context_fmha=use_paged_context_fmha,
            attention_input_type=attention_input_type,
            is_mla_enable=is_mla_enable,
            chunked_prefill_buffer_batch_size=chunked_prefill_buffer_batch_size,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            rope_append=rope_append,
            mrope_rotary_cos_sin=mrope_rotary_cos_sin,
            mrope_position_deltas=mrope_position_deltas,
            helix_position_offsets=helix_position_offsets,
            helix_is_inactive_rank=helix_is_inactive_rank,
            attention_chunk_size=attention_chunk_size,
            softmax_stats_tensor=softmax_stats_tensor,
            is_spec_decoding_enabled=is_spec_decoding_enabled,
            use_spec_decoding=use_spec_decoding,
            is_spec_dec_tree=is_spec_dec_tree,
            spec_decoding_generation_lengths=spec_decoding_generation_lengths,
            spec_decoding_position_offsets=spec_decoding_position_offsets,
            spec_decoding_packed_mask=spec_decoding_packed_mask,
            spec_decoding_bl_tree_mask_offset=spec_decoding_bl_tree_mask_offset,
            spec_decoding_bl_tree_mask=spec_decoding_bl_tree_mask,
            spec_bl_tree_first_sparse_mask_offset_kv=spec_bl_tree_first_sparse_mask_offset_kv,
            sparse_kv_indices=sparse_kv_indices,
            sparse_kv_offsets=sparse_kv_offsets,
            sparse_attn_indices=sparse_attn_indices,
            sparse_attn_offsets=sparse_attn_offsets,
            sparse_attn_indices_block_size=sparse_attn_indices_block_size,
            num_sparse_topk=num_sparse_topk,
            sparse_attn_kv_lens=sparse_attn_kv_lens,
            skip_softmax_threshold_scale_factor_prefill=skip_softmax_threshold_scale_factor_prefill,
            skip_softmax_threshold_scale_factor_decode=skip_softmax_threshold_scale_factor_decode,
            skip_softmax_stat=skip_softmax_stat,
            cu_q_seqlens=cu_q_seqlens,
            cu_kv_seqlens=cu_kv_seqlens,
            fmha_scheduler_counter=fmha_scheduler_counter,
            mla_bmm1_scale=mla_bmm1_scale,
            mla_bmm2_scale=mla_bmm2_scale,
            quant_q_buffer=quant_q_buffer,
            flash_mla_tile_scheduler_metadata=flash_mla_tile_scheduler_metadata,
            flash_mla_num_splits=flash_mla_num_splits,
            sage_attn_num_elts_per_blk_q=sage_attn_num_elts_per_blk_q,
            sage_attn_num_elts_per_blk_k=sage_attn_num_elts_per_blk_k,
            sage_attn_num_elts_per_blk_v=sage_attn_num_elts_per_blk_v,
            sage_attn_qk_int8=sage_attn_qk_int8,
            num_contexts=num_contexts,
            num_ctx_tokens=num_ctx_tokens,
            trtllm_gen_jit_warmup=trtllm_gen_jit_warmup,
            aux_kv_cache_pool_ptr=aux_kv_cache_pool_ptr,
            is_cross=is_cross,
            cross_kv=cross_kv,
            relative_attention_bias=relative_attention_bias,
            relative_attention_max_distance=relative_attention_max_distance,
            spec_decoding_target_max_draft_tokens=spec_decoding_target_max_draft_tokens,
            quant_scale_qkv=quant_scale_qkv,
            dsv4_inv_rope_cos_sin_cache=dsv4_inv_rope_cos_sin_cache,
            enable_dsv4_epilogue_fusion=enable_dsv4_epilogue_fusion,
            max_num_sequences=max_num_sequences,
            force_prepare_spec_dec_tree_mask=force_prepare_spec_dec_tree_mask,
            kv_norm_weight=kv_norm_weight,
            kv_norm_eps=kv_norm_eps,
            skip_correction_threshold=skip_correction_threshold,
        )
        return output

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_lens: Sequence[int],
        kv_lens: Sequence[int],
        num_heads: int,
        num_kv_heads: int,
        qk_head_dim: int,
        v_head_dim: int,
        softmax_scale: float,
        causal: bool = True,
        attention_sinks: Optional[torch.Tensor] = None,
        window: Optional[int] = None,
        e4m3_inputs: bool = False,
        out_scale: float = 1.0,
        e4m3_probabilities: bool = False,
    ) -> torch.Tensor:
        """Masked softmax attention over explicit per-sequence K/V, in fp32.

        The paged-cache exception to mirroring `__call__`, and the largest one:
        this op's output is a function of what the pool holds, and its 115
        arguments mostly say where to look. `k` and `v` are the gathered
        histories the call should have attended over; the test reads them out of
        the environment, which is the only place they exist.

        Causal is bottom-right aligned -- query `i` of a sequence sits at
        absolute position `kv_len - q_len + i`, which is what makes a decode
        step's single query attend to everything before it, and a P-token draft
        block's row `t` attend `[0, kv_len - P + t]`. With no KV cache, `k` and
        `v` are the call's own packed rows and `q_lens == kv_lens`.

        `attention_sinks` adds one per-head logit to the softmax *denominator*
        and drops it from the numerator, so the attention weights sum to less
        than one. It is not scaled by `softmax_scale`: the rival hypothesis that
        it is was measured and rejected, and the test still drives both so the
        distinction cannot quietly stop holding.

        `window` keeps only the newest `window` keys per query row. It is a pure
        mask -- the pool is shared with the full-attention layers and nothing is
        evicted -- which is why one cell can differ from another by this alone.

        `e4m3_inputs` rounds q, k and v through e4m3, which is what the fp8 path
        quantizes them to; `out_scale` is the second of that path's two
        dequantization factors, the first riding in `softmax_scale`.

        `e4m3_probabilities` rounds the softmax probabilities too, the value
        product's other operand on the standard configuration's fp8 kernels:
        `exp(score - row max)` scaled by e4m3's 448, rounded, unscaled, over a
        row sum kept in fp32. Measured as what those kernels compute: 0.22 bf16
        ulp RMS where the KV range fits one tile, 2.4 on a 200-token decode
        (the kernel rounds against each tile's running max, this against the
        row's), against 5-6 with the probabilities left in fp32 and 8 with them
        rounded unscaled. At kv scale 2.0 it is bitwise exact on a one-tile
        decode; at 1.5 nothing tried fits (4.2 ulp RMS at best). Not modelled
        with sinks.
        """
        rep = num_heads // num_kv_heads
        total_q = sum(q_lens)
        out = torch.full(
            (total_q, num_heads * v_head_dim), float("nan"), dtype=torch.float32, device=q.device
        )
        q_start = kv_start = 0
        for q_len, kv_len in zip(q_lens, kv_lens):
            if kv_len == 0:
                # The op leaves these rows undefined and the merge plans skip
                # them; saying so here keeps a caller from reading them.
                q_start += q_len
                continue
            q_seq = q[q_start : q_start + q_len].reshape(q_len, num_heads, qk_head_dim).float()
            k_seq = k[kv_start : kv_start + kv_len].reshape(kv_len, num_kv_heads, qk_head_dim)
            v_seq = v[kv_start : kv_start + kv_len].reshape(kv_len, num_kv_heads, v_head_dim)
            k_seq, v_seq = k_seq.float(), v_seq.float()
            if rep > 1:
                k_seq = k_seq.repeat_interleave(rep, dim=1)
                v_seq = v_seq.repeat_interleave(rep, dim=1)
            if e4m3_inputs:
                q_seq = q_seq.to(torch.float8_e4m3fn).float()
                k_seq = k_seq.to(torch.float8_e4m3fn).float()
                v_seq = v_seq.to(torch.float8_e4m3fn).float()

            scores = torch.einsum("ihd,jhd->hij", q_seq, k_seq) * softmax_scale
            keep = self._mask(q_len, kv_len, causal, window, q.device)
            scores = scores.masked_fill(~keep.unsqueeze(0), float("-inf"))

            if e4m3_probabilities:
                assert attention_sinks is None, "e4m3 probabilities are not modelled with sinks"
                weights = torch.exp(scores - scores.max(dim=-1, keepdim=True).values)
                e4m3_max = torch.finfo(torch.float8_e4m3fn).max
                rounded = (weights * e4m3_max).to(torch.float8_e4m3fn).float() / e4m3_max
                probs = rounded / weights.sum(dim=-1, keepdim=True)
            elif attention_sinks is None:
                probs = torch.softmax(scores, dim=-1)
            else:
                sink = attention_sinks.float().view(num_heads, 1)
                peak = torch.maximum(scores.max(dim=-1).values, sink)
                weights = torch.exp(scores - peak.unsqueeze(-1))
                probs = weights / (weights.sum(-1) + torch.exp(sink - peak)).unsqueeze(-1)

            out[q_start : q_start + q_len] = (
                torch.einsum("hij,jhd->ihd", probs, v_seq).reshape(q_len, -1) * out_scale
            )
            q_start += q_len
            kv_start += kv_len
        return out.to(q.dtype)

    def softmax_stats(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        q_lens: Sequence[int],
        kv_lens: Sequence[int],
        num_heads: int,
        num_kv_heads: int,
        qk_head_dim: int,
        softmax_scale: float,
        causal: bool = True,
        window: Optional[int] = None,
    ) -> torch.Tensor:
        """The second output the MLA chunked-prefill path writes, `[Tq, H, 2]`.

        Per (token, head): the row max of the scaled logits and the sum of
        `exp(logit - max)` over *this pass's* KV range. Separate from
        `reference` because it is one path's extra product, not part of what
        attention computes, and folding it in would make every other cell carry
        a return value it has no claim about.

        Rows of zero-KV sequences stay NaN, as the op leaves them.
        """
        rep = num_heads // num_kv_heads
        total_q = sum(q_lens)
        stats = torch.full(
            (total_q, num_heads, 2), float("nan"), dtype=torch.float32, device=q.device
        )
        q_start = kv_start = 0
        for q_len, kv_len in zip(q_lens, kv_lens):
            if kv_len == 0:
                q_start += q_len
                continue
            q_seq = q[q_start : q_start + q_len].reshape(q_len, num_heads, qk_head_dim).float()
            k_seq = k[kv_start : kv_start + kv_len].reshape(kv_len, num_kv_heads, qk_head_dim)
            k_seq = k_seq.float()
            if rep > 1:
                k_seq = k_seq.repeat_interleave(rep, dim=1)
            scores = torch.einsum("ihd,jhd->hij", q_seq, k_seq) * softmax_scale
            keep = self._mask(q_len, kv_len, causal, window, q.device)
            scores = scores.masked_fill(~keep.unsqueeze(0), float("-inf"))
            row_max = scores.max(dim=-1).values
            row_sum = torch.exp(scores - row_max.unsqueeze(-1)).sum(dim=-1)
            stats[q_start : q_start + q_len, :, 0] = row_max.transpose(0, 1)
            stats[q_start : q_start + q_len, :, 1] = row_sum.transpose(0, 1)
            q_start += q_len
            kv_start += kv_len
        return stats

    @staticmethod
    def _mask(q_len: int, kv_len: int, causal: bool, window: Optional[int], device) -> torch.Tensor:
        """`[q_len, kv_len]` keep-mask, bottom-right aligned."""
        if not causal and window is None:
            return torch.ones(q_len, kv_len, dtype=torch.bool, device=device)
        keep = torch.zeros(q_len, kv_len, dtype=torch.bool, device=device)
        offset = kv_len - q_len
        for i in range(q_len):
            high = offset + i + 1 if causal else kv_len
            low = 0 if window is None else max(0, high - window)
            keep[i, low:high] = True
        return keep

    def is_valid(
        self,
        *,
        num_heads: int,
        num_kv_heads: int,
        attention_sinks: Optional[torch.Tensor] = None,
        **unused_kwargs: object,
    ) -> None:
        """Keyword-only, because every call site passes keywords.

        The one entry that does not mirror `__call__`. This op takes 115
        arguments; naming all of them here would restate the signature without
        adding a claim, and `reference` cannot mirror it either -- it is the
        paged-cache exception and takes gathered K/V -- so there is no shared
        argument list left for the mirroring to preserve. `**unused_kwargs`
        absorbs the rest.
        """
        # A context-only call with a non-multiple returns without raising:
        # measured at 6q/4kv d128, only the first
        # `(num_heads // num_kv_heads) * num_kv_heads` head columns of output are
        # computed and the rest come back all-zero. The geometry cannot be left
        # for the op to reject.
        assert num_heads % num_kv_heads == 0, (
            f"num_heads ({num_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
        )
        # attention_sinks is consumed as a raw buffer of exactly num_heads fp32
        # values read from data_ptr(); only its dtype is validated by the op.
        # Measured: a stride-2 view whose values were correct produced silently
        # wrong output (the underlying memory is what gets read), a 32-element
        # tensor was read 64 elements deep past its end, a 128-element one had
        # its tail silently ignored, and an empty tensor silently disabled the
        # sink.
        if attention_sinks is not None:
            assert attention_sinks.is_contiguous() and attention_sinks.numel() == num_heads, (
                f"attention_sinks must be contiguous with exactly num_heads "
                f"({num_heads}) elements, got shape "
                f"{tuple(attention_sinks.shape)} contiguous="
                f"{attention_sinks.is_contiguous()}"
            )


thop_attention = ThopAttention()
