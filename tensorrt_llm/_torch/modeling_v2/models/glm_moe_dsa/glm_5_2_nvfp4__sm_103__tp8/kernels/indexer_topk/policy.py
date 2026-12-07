# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Eligibility policy of the indexer_topk indexer decode package (the index_selection contract).

This module imports only the standard library so the decision table can be
unit-tested without torch or the compiled extensions. Every input is a plain
host value that the caller reads from the native ``Indexer``, its ``TopK``
module, the DSA metadata and the tensors' dtypes/shapes before any indexer_topk kernel
runs; an ineligible call returns a reason and the caller keeps the native
path.

indexer_topk engages only inside the envelope that its GPU tests verify (sm_103, the
GLM-5.2 indexer shape, 64-token FP8 pages, ``next_n = 1 + K`` with K = 5,
up to four generation requests, the native self-sampling GVR selection,
indexer ``max_seq_len`` up to ``2**20 + 14``). Every precondition of the indexer_topk
kernel launch that the caller can observe on the host is checked here, so an
eligible call cannot fail after the decision.
"""

from dataclasses import dataclass
from typing import Tuple

# GPU-verified support envelope (the indexer_topk kernel tests on sm_103).
SUPPORTED_SM_VERSIONS = (103,)
SUPPORTED_NUM_HEADS = 32
SUPPORTED_HEAD_DIM = 128
SUPPORTED_TOKENS_PER_BLOCK = 64
# 1 target row + K = 5 MTP draft rows per request.
SUPPORTED_NEXT_N = 6
MAX_GENERATIONS = 8
# The indexer max_seq_len is the KV-cache manager's max_seq_len: the engine's
# net max_seq_len plus (tokens_per_gen_step - 1) with the overlap scheduler,
# plus (max_draft_len - 1) extra one-model KV tokens, plus
# (tokens_per_gen_step - 1). For K = 5 that slack is 5 + 4 + 5 = 14, so a 2**20
# net envelope serves an indexer max_seq_len of 2**20 + 14. Live KV lengths
# stay at or below it; the logits arena and the native TopK envelope are sized
# from it.
MTP_K5_MAX_SEQ_LEN_SLACK = 14
MAX_INDEXER_SEQ_LEN = (1 << 20) + MTP_K5_MAX_SEQ_LEN_SLACK
# The logits kernel computes 128-token tiles and loads both page IDs of every
# tile it computes, so a request whose last tile covers one page reads the
# table entry after that page. Requiring the table width to be a multiple of
# the pages per tile keeps that read inside the request's row for every KV
# length the row can describe.
KV_TILE_TOKENS = 128
SUPPORTED_INDEX_TOPK = 2048
SUPPORTED_COMPRESS_RATIO = 1
SUPPORTED_TOPK_DECODE_IMPL = "cute_dsl_gvr"

# Tensor formats of the indexer_topk launch: contiguous FP8 queries ``[tokens, H, D]``,
# contiguous fp32 per-head weights ``[tokens, H]``, fused uint8 K pages
# ``[pages, tokens_per_block, 1, D + 4]`` (D FP8 bytes plus one fp32 scale).
QUERY_DTYPE = "torch.float8_e4m3fn"
WEIGHTS_DTYPE = "torch.float32"
K_CACHE_DTYPE = "torch.uint8"
K_CACHE_SCALE_BYTES = 4


@dataclass(frozen=True)
class Decision:
    """Outcome of an indexer_topk eligibility check.

    Attributes:
        eligible: True when indexer_topk may replace the native logits + select region.
        reason: Short reason for a native fallback; empty when eligible.
    """

    eligible: bool
    reason: str = ""


def decide(
    *,
    sm_version: int,
    cute_dsl_available: bool,
    native_uses_cute_dsl_logits: bool,
    use_fp4_indexer: bool,
    use_gvr_emission: bool,
    needs_gvr_prior: bool,
    is_ragged_verify: bool,
    expanded_mtp_buffers: bool,
    in_mtp_draft_loop: bool,
    attention_dp: bool,
    topk_decode_impl: str,
    topk_self_sampling: bool,
    index_topk: int,
    compress_ratio: int,
    num_heads: int,
    head_dim: int,
    query_dtype: str,
    query_shape: Tuple[int, ...],
    query_contiguous: bool,
    weights_dtype: str,
    weights_shape: Tuple[int, ...],
    weights_contiguous: bool,
    k_cache_dtype: str,
    k_cache_shape: Tuple[int, ...],
    block_table_cols: int,
    max_seq_len: int,
    num_contexts: int,
    token_offset: int,
    num_gen_tokens: int,
    num_generations: int,
    uniform_verify_width: bool,
    max_generations: int = MAX_GENERATIONS,
) -> Decision:
    """Decide whether indexer_topk may run the GEN indexer logits + top-k region.

    Args:
        sm_version: Compute capability as an integer, e.g. 103.
        cute_dsl_available: Whether the CUTLASS DSL runtime is importable.
        native_uses_cute_dsl_logits: The indexer's
            ``use_cute_dsl_paged_mqa_logits`` flag.
        use_fp4_indexer: Whether the indexer K cache is MXFP4.
        use_gvr_emission: Whether the temporal GVR emission tier is enabled.
        needs_gvr_prior: Whether the decode top-k consumes a previous-step
            prior (temporal GVR engine).
        is_ragged_verify: Whether generation rows have per-request widths.
        expanded_mtp_buffers: The metadata ``use_expanded_buffers_for_mtp``
            flag; when set, the per-request schedule indexer_topk consumes is not built.
        in_mtp_draft_loop: Whether this forward is a draft step of the MTP loop.
        attention_dp: Whether attention data parallelism is enabled.
        topk_decode_impl: Value of the layer ``TopK.decode_implementation``.
        topk_self_sampling: The layer ``TopK.gvr_self_sampling`` flag.
        index_topk: Selected IDs per row (``TopK.top_k``).
        compress_ratio: Index compression ratio (``TopK.compress_ratio``).
        num_heads: Indexer heads ``H``.
        head_dim: Indexer head dimension ``D``.
        query_dtype: ``str(dtype)`` of the projected indexer queries.
        query_shape: Shape of the projected queries ``[tokens, H, D]``.
        query_contiguous: Whether the projected queries are contiguous.
        weights_dtype: ``str(dtype)`` of the per-head weights.
        weights_shape: Shape of the per-head weights ``[tokens, H]``.
        weights_contiguous: Whether the per-head weights are contiguous.
        k_cache_dtype: ``str(dtype)`` of the fused indexer K page view.
        k_cache_shape: Shape of the fused K page view
            ``[pages, tokens_per_block, 1, D + 4]``.
        block_table_cols: Columns (pages per request) of the indexer
            block table ``indexer_k_cache_block_offsets``.
        max_seq_len: Capture-stable indexer max sequence length.
        num_contexts: Context requests in this forward.
        token_offset: First generation row in the query/weight tensors.
        num_gen_tokens: Generation query rows in this call.
        num_generations: Generation requests in this call.
        uniform_verify_width: Whether every generation request has the same
            number of query rows (from the host ``seq_lens``).
        max_generations: Largest request count the caller's launch takes
            (``MAX_GENERATIONS`` for the all-rows launch; the request-sharded
            launch of ``decide_shard`` holds only a rank's share of the requests).

    Returns:
        The decision with a fallback reason when ineligible.
    """
    if sm_version not in SUPPORTED_SM_VERSIONS:
        return Decision(False, f"sm{sm_version} unsupported")
    if not cute_dsl_available:
        return Decision(False, "CUTLASS DSL unavailable")
    if not native_uses_cute_dsl_logits:
        return Decision(False, "native path is not CuTe-DSL paged-MQA logits")
    if use_fp4_indexer:
        return Decision(False, "FP4 indexer keys")
    if use_gvr_emission:
        return Decision(False, "GVR emission tier enabled")
    if needs_gvr_prior:
        return Decision(False, "temporal GVR prior in use")
    if is_ragged_verify:
        return Decision(False, "ragged verification")
    if expanded_mtp_buffers:
        return Decision(False, "expanded MTP buffers (no per-request schedule)")
    if in_mtp_draft_loop:
        return Decision(False, "MTP draft step (target layers only)")
    if attention_dp:
        return Decision(False, "attention data parallelism")
    if topk_decode_impl != SUPPORTED_TOPK_DECODE_IMPL or not topk_self_sampling:
        return Decision(
            False, f"top-k engine {topk_decode_impl} (self_sampling={topk_self_sampling})"
        )
    if index_topk != SUPPORTED_INDEX_TOPK:
        return Decision(False, f"index_topk {index_topk} != {SUPPORTED_INDEX_TOPK}")
    if compress_ratio != SUPPORTED_COMPRESS_RATIO:
        return Decision(False, f"index compress_ratio {compress_ratio}")
    if num_heads != SUPPORTED_NUM_HEADS:
        return Decision(False, f"num_heads {num_heads} != {SUPPORTED_NUM_HEADS}")
    if head_dim != SUPPORTED_HEAD_DIM:
        return Decision(False, f"head_dim {head_dim} != {SUPPORTED_HEAD_DIM}")
    k_cache_shape = tuple(k_cache_shape)
    if len(k_cache_shape) != 4 or k_cache_shape[2] != 1:
        return Decision(False, f"K cache view shape {k_cache_shape}")
    if k_cache_shape[1] != SUPPORTED_TOKENS_PER_BLOCK:
        return Decision(
            False, f"tokens_per_block {k_cache_shape[1]} != {SUPPORTED_TOKENS_PER_BLOCK}"
        )
    if k_cache_dtype != K_CACHE_DTYPE or k_cache_shape[3] != head_dim + K_CACHE_SCALE_BYTES:
        return Decision(
            False, f"K cache layout {k_cache_dtype} x {k_cache_shape[3]} bytes per token"
        )
    if query_dtype != QUERY_DTYPE:
        return Decision(False, f"query dtype {query_dtype}")
    if weights_dtype != WEIGHTS_DTYPE:
        return Decision(False, f"weights dtype {weights_dtype}")
    query_shape, weights_shape = tuple(query_shape), tuple(weights_shape)
    if (
        len(query_shape) != 3
        or query_shape[1:] != (num_heads, head_dim)
        or len(weights_shape) != 2
        or weights_shape[1] != num_heads
        or not query_contiguous
        or not weights_contiguous
    ):
        return Decision(False, f"query {query_shape} / weights {weights_shape} layout")
    if max_seq_len <= 0 or max_seq_len > MAX_INDEXER_SEQ_LEN:
        return Decision(False, f"indexer max_seq_len {max_seq_len} > {MAX_INDEXER_SEQ_LEN}")
    pages_per_tile = KV_TILE_TOKENS // k_cache_shape[1]
    if block_table_cols <= 0 or block_table_cols % pages_per_tile != 0:
        return Decision(
            False,
            f"block table width {block_table_cols} is not a multiple of {pages_per_tile} pages",
        )
    if num_contexts != 0:
        return Decision(False, "context requests in the same forward")
    if num_generations <= 0 or num_gen_tokens <= 0:
        return Decision(False, "no generation rows")
    if num_generations > max_generations:
        return Decision(False, f"{num_generations} generation requests > {max_generations}")
    if token_offset < 0 or token_offset + num_gen_tokens > min(query_shape[0], weights_shape[0]):
        return Decision(False, "generation rows exceed the query/weight tensors")
    if num_gen_tokens % num_generations != 0 or not uniform_verify_width:
        return Decision(False, "non-uniform verify width")
    next_n = num_gen_tokens // num_generations
    if next_n != SUPPORTED_NEXT_N:
        return Decision(False, f"next_n {next_n} != {SUPPORTED_NEXT_N}")
    return Decision(True)


# Request sharding (the ``indexer_topk_shard`` fast path). The indexer projections and the
# indexer K cache are replicated over the tensor-parallel ranks, so every rank would score and
# select the same rows. With sharding, rank ``r`` scores and selects only the rows of its
# contiguous share of the requests (``owned_requests``), with the same logits kernel and the same
# top-k launch (the full-batch launch, whose other rows are made short), and one multicast
# all-gather gives every rank every row.
#: Fewest generation requests the sharded launch takes. Below it the exchange (about 5 us) costs
#: what the logits save: the selection launch is the full-batch one and does not shrink. Measured
#: in-engine on GB300 TP8 at 96k context, MTP5, paired with the unsharded path (ms per step):
#: 2-4 requests flat (+0.03 / -0.05 / +0.01), 5 -0.10..-0.15, 6 -0.18, 7 -0.23, 8 -0.27..-0.32,
#: 12 -0.82, 16 -1.20.
SHARD_MIN_GENERATIONS = 5
#: Most generation requests the sharded launch takes (the decode prologue's batch domain); a rank
#: scores at most ``ceil(B / world)`` of them in one launch.
MAX_SHARD_GENERATIONS = 64
#: Tensor-parallel group sizes the exchange serves.
SHARD_WORLD_SIZES = (2, 4, 8)


def owned_requests(num_generations: int, world_size: int, rank: int) -> Tuple[int, int]:
    """The ``[lo, hi)`` generation requests that ``rank`` scores and selects.

    Contiguous shares whose sizes differ by at most one; the shares of the ranks tile
    ``[0, num_generations)`` in rank order. A rank may own none (``lo == hi``) when there are
    fewer requests than ranks.
    """
    if world_size <= 0 or not 0 <= rank < world_size or num_generations < 0:
        raise ValueError(f"rank {rank} of {world_size} with {num_generations} requests")
    return (rank * num_generations) // world_size, ((rank + 1) * num_generations) // world_size


def decide_shard(
    *, world_size: int, attention_dp: bool, num_generations: int, **kwargs
) -> Decision:
    """Decide whether the request-sharded variant may run the GEN logits + top-k region.

    Every input is a host fact identical on every rank of the tensor-parallel group, so every
    rank decides alike (the exchange is a collective). The envelope is ``decide``'s with the
    request bound raised to ``MAX_SHARD_GENERATIONS`` (a rank's launch holds only its share),
    from ``SHARD_MIN_GENERATIONS`` requests on, for a tensor-parallel group of
    ``SHARD_WORLD_SIZES`` ranks.

    Args:
        world_size: Ranks of the tensor-parallel group.
        attention_dp: Whether attention data parallelism is enabled.
        num_generations: Generation requests in this call.
        **kwargs: Every other keyword of ``decide``.

    Returns:
        The decision with a fallback reason when ineligible.
    """
    base = decide(
        attention_dp=attention_dp,
        num_generations=num_generations,
        max_generations=MAX_SHARD_GENERATIONS,
        **kwargs,
    )
    if not base.eligible:
        return base
    if world_size not in SHARD_WORLD_SIZES:
        return Decision(False, f"tensor-parallel size {world_size} not in {SHARD_WORLD_SIZES}")
    if num_generations < SHARD_MIN_GENERATIONS:
        return Decision(False, f"{num_generations} generation requests < {SHARD_MIN_GENERATIONS}")
    return Decision(True)
