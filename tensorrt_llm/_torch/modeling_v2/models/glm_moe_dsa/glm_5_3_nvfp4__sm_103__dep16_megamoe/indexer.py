# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSA indexer's decode scoring in one K-cache pass, streamed evict-first.

On the MTP5 verify step every request scores six query rows against its indexer K cache (32 heads, head dim 128,
FP8 keys with an FP32 scale per token, 64-token pages). The FP8 paged MQA logits kernel natively takes up to four
rows per request at once, so the built-in dispatch (``_pick_dsl_split``) cuts the six rows into two atoms of three
and reads every request's K cache twice. The kernel also builds for all six rows at once (one 128 x 192 MMA tile per
128 tokens, 384 of the 512 TMEM columns over its two warp groups), which reads each request's K cache once, and
``kv_cache_policy`` streams those loads evict-first so the logits it writes stay in L2 for the top-k that reads them
right after.

Exactness: every logit is the same arithmetic. A logit's Q.K dot products accumulate over the same K = 128 in the
same four MMA K steps for any N tile, and the epilogue reduces each row's 32 heads (ReLU, weight, sum, times the
token's K scale) in the same order whatever rows share the tile; the cache policy is a load hint. The logits are
bit-identical to the split's (checked at every row, 1-16 requests, 1k-180k tokens, mixed lengths and padding rows),
so the unchanged top-k (the same call, engine and launcher key) receives the same scores.

Launch order and top-k unroll (same arithmetic, same selected sets): the logits kernel carries PDL (``pdl=True``: its
TMA warps wait before the first predecessor-produced load, its math warps release the dependents after their last logits
store), so its pipeline and TMEM setup overlap the work ahead of it; the top-k launch carries PDL too (the engine's wait
at entry; ``_TOPK_PDL``); and at 1-18 and 33+ rows the self-sampling engine's one-wave slab sizes its unroll U for
256K-score rows, at most 4 (``_TOPK_U_REF_N``, ``_topk_kwargs``), instead of for the 1M envelope (U = 8 leaves 7/8 of a
CTA's threads idle on ~100K rows). Logits with PDL are bit for bit the logits without (15 / 15 microbenchmark cases,
every written column); any U selects the same index set (every case). The engine's emitted index order is not a function
of its input (atomics: the base repeats its own order in 0 / 15 cases), so the order is the base's own run-to-run
freedom. GB300 microbenchmark, device-timed over 256 logits sets of 98k-score rows (p50 / mean of the per-32-call max,
the EP32 step's slowest rank): 6 rows 18.82 / 24.20 -> 9.57 / 11.28 us, 12 rows 16.45 / 31.38 -> 11.42 / 24.78, 36 rows
17.22 / 19.33 -> 15.42 / 18.31; 24 rows (R = 6) keep U = 8 (U = 4: 11.71 / 17.79 vs 11.52 / 16.42). Split rows (1-32
rows: 4-24 CTAs per row) also sample twice as many scores for their threshold (``_TOPK_SPLIT_SAMPLES`` = 96 against the
tuned 48): with ~48 samples above the estimated threshold a row keeps fewer than k survivors about once in 200-300 calls
and re-streams (~100 us); the EP32 step waits for the slowest of 32 ranks every layer. Microbenchmark, 384 logits sets,
sfac 48 -> 96 (p50 / mean per-32 max / calls > 2x p50): 12 rows 13.70 / 25.53 / 2 -> 12.03 / 16.15 / 0, 24 rows
11.14 / 30.66 / 2 -> 12.74 / 14.89 / 0, 6 rows 11.42 / 15.88 -> 10.62 / 14.59; same sets in every case. Not taken:
raising the split gate to 36 rows (4 CTAs per row at b6): p50 17.2 -> 10.8 us but 4-5 of 256 calls take ~95-99 us
(per-32 max 44.7 vs 19.3), and the engine A/B read +0.125 ms per step at b6.

Default-on where it applies (``_applies``): FP8 indexer keys, CuTe DSL logits, a uniform six-row verify window
(32 heads, head dim 128, 64-token pages, no KV compression), the self-sampling or radix top-k (no temporal prior),
not a ragged verify. Every other indexer call runs the built-in path.
"""

import types

import cutlass
import cutlass.cute as cute
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits import FP8MQALogitsKernel
from tensorrt_llm._torch.memory_buffer_utils import get_memory_buffers
from tensorrt_llm.logger import logger

# createpolicy.fractional.L2::evict_first (fraction 1.0), the TMA cache-hint operand.
_L2_EVICT_FIRST = 0x12F0000000000000
_VERIFY_ROWS = 6
# Verify rows per request the one-pass scoring takes: MTP5 (6) and MTP6 (7); 7 rows give a 128 x 224 MMA tile.
_ONE_PASS_ROWS = (6, 7)


def _verify_rows(num_gen_tokens, num_generations):
    """The step's verify rows per request when the one-pass scoring takes that width, else 0."""
    if num_generations <= 0 or num_gen_tokens % num_generations:
        return 0
    rows = num_gen_tokens // num_generations
    return rows if rows in _ONE_PASS_ROWS else 0


_HEADS = 32
_HEAD_DIM = 128
_PAGE = 64
# The logits kernel computes 128 tokens per MMA tile and two tiles (one per math warp group) per task.
_SPLIT_KV = 256
# Self-sampling top-k: size the one-wave slab's unroll U for 256K-score rows (at most 4) instead of the engine's 1M
# envelope, where the plan splits a row over >= 8 CTAs (1-18 rows) or keeps one CTA per row (33+ rows).
_TOPK_U_REF_N = 1 << 18
# Self-sampling top-k: sampling factor of split rows (more samples, no re-stream tail; the tuned default is 48).
_TOPK_SPLIT_SAMPLES = 96
# Self-sampling top-k: split rows run as one cluster per row whose CTAs merge their survivors over DSMEM instead of a
# global slab. Rows -> CTAs per cluster: every row's cluster must be co-resident with the others (12 x 12, 18 x 8
# and 24 x 6 CTAs run in two waves on GB300), and fewer CTAs lengthen each CTA's pass, so the best measured size per row
# count; 0 keeps the global slab (19-32 rows: no size gained).
_TOPK_CLUSTER_ROWS = ((6, 6), (12, 8), (18, 6))
# The engine's own split route at 33-64 verify rows (DEP32 MTP6 b5 = 35 rows, DEP16 MTP6 b8 / b9 = 56 / 63), with
# the split rows' doubled sampling (the fix for the re-stream tail that kept an earlier 36-row split out). Same
# engine: the selected set is exact either way and the emitted order is the engine's freedom, as at 1-32 rows.
# Microbenchmark (synthetic scores on in-flight row lengths of end-to-end runs, 128 sets, 3 us PDL spin):
# 35 rows p50 26.5 -> 16.3 us, per-32 max 49.0 -> 31.1, uniform 175k 18.3 -> 12.2; 56 rows p50 28.6 -> 24.5, p90
# 47.0 -> 38.8, uniform 18.4 -> 16.4; calls over 2x p50 unchanged.
_TOPK_WIDE_SPLIT_ROWS = 64
# The top-k launch carries PDL (the engine waits at entry before any logits read; its consumer, the index convert, is
# a plain launch, so the engine's release at entry launches nothing early).
_TOPK_PDL = True


class _OnePassLogits:
    """FP8MQALogitsKernel over the whole verify window, K cache evict-first.

    The op's runner (``CuteDSLPagedMQALogitsRunner``) for one atom of ``next_n`` rows with the FP32 epilogue,
    accumulator and output, plus ``kv_cache_policy``. The logits go to the op's arena buffer, so the output address,
    row stride and footprint are the op's.
    """

    compiled = {}

    @classmethod
    def ready(cls, next_n, num_sms):
        return (next_n, num_sms) in cls.compiled

    @classmethod
    def compile(cls, next_n, num_sms):
        key = (next_n, num_sms)
        if key in cls.compiled:
            return cls.compiled[key]
        n = next_n * _HEADS
        sym_num_phys_blocks, sym_b, max_ctx = cute.sym_int(), cute.sym_int(), cute.sym_int()
        max_blocks_per_seq, num_ctas, sym_batch = cute.sym_int(), cute.sym_int(), cute.sym_int()
        kv_fake = cute.runtime.make_fake_tensor(
            cutlass.Uint8,
            (sym_num_phys_blocks, _PAGE * (_HEAD_DIM + 4)),
            stride=(cute.sym_int64(), 1),
        )
        q_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Uint8, (n, _HEAD_DIM, sym_b), stride_order=(1, 0, 2)
        )
        w_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (n, sym_b), stride_order=(0, 1)
        )
        logits_fake = cute.runtime.make_fake_tensor(
            cutlass.Float32, (cute.sym_int(), max_ctx), stride=(cute.sym_int64(), 1)
        )
        bt_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (sym_batch, max_blocks_per_seq), stride_order=(1, 0)
        )
        cl_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (sym_batch,), stride_order=(0,)
        )
        sm_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (num_ctas, 2), stride_order=(1, 0)
        )
        kernel = FP8MQALogitsKernel(
            block_kv=128,
            phys_block_kv=_PAGE,
            num_heads=_HEADS,
            head_dim=_HEAD_DIM,
            next_n=next_n,
            num_sms=num_sms,
            kv_cache_policy=_L2_EVICT_FIRST,
            pdl=True,
        )
        compiled = cute.compile(
            kernel,
            kv_fake,
            q_fake,
            w_fake,
            logits_fake,
            bt_fake,
            cl_fake,
            sm_fake,
            cutlass.Int32(1),
            cutlass.Int32(1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        cls.compiled[key] = compiled
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: the indexer scores the {next_n}-row verify window in one "
            f"K-cache pass (128 x {n} MMA tiles, K cache evict-first, PDL)"
        )
        return compiled

    @classmethod
    def run(
        cls, q, kv_cache, weights, context_lens, block_table, schedule, max_context_len, num_sms
    ):
        batch, next_n = q.shape[0], q.shape[1]
        n = next_n * _HEADS
        compiled = cls.compile(next_n, num_sms)
        q_3d = q.reshape(-1).as_strided((n, _HEAD_DIM, batch), (_HEAD_DIM, 1, n * _HEAD_DIM))
        w_2d = weights.reshape(-1).as_strided((n, batch), (1, n))
        num_phys_blocks = kv_cache.shape[0]
        logits = get_memory_buffers().get_buffer(
            [batch * next_n, -(-max_context_len // _SPLIT_KV) * _SPLIT_KV],
            torch.float32,
            buffer_name="cute_dsl_mqa_logits",
            reserve_buffer=torch.cuda.is_current_stream_capturing(),
        )[:, :max_context_len]
        compiled(
            kv_cache.reshape(num_phys_blocks, -1),
            q_3d.view(torch.uint8),
            w_2d,
            logits,
            block_table,
            context_lens,
            schedule,
            num_phys_blocks,
            batch,
        )
        return logits


def _applies(indexer, metadata, num_gen_tokens):
    """Whether this decode call is the uniform six-row verify window the one-pass scoring covers."""
    num_generations = metadata.num_generations
    if (
        indexer.use_fp4
        or not indexer.use_cute_dsl_paged_mqa_logits
        or indexer.compress_ratio != 1
        or indexer.n_heads != _HEADS
        or indexer.head_dim != _HEAD_DIM
        or indexer.top_k.needs_gvr_prior
        or indexer.use_gvr_emission
        or metadata.is_ragged_verify
        or getattr(metadata, "indexer_schedule_stale", False)
        or metadata.gen_indexer_kv_lens_cuda_runtime is None
        or num_generations <= 0
        or not _verify_rows(num_gen_tokens, num_generations)
    ):
        return False
    k_cache = metadata.kv_cache_manager.get_indexer_k_cache_buffers(indexer.layer_idx)
    if k_cache.dtype != torch.uint8 or tuple(k_cache.shape[1:]) != (_PAGE, 1, _HEAD_DIM + 4):
        return False
    # The kernel never compiles under CUDA-graph capture; the eager warmup forward of every graph batch compiles it.
    vr = _verify_rows(num_gen_tokens, num_generations)
    if (
        vr != _VERIFY_ROWS
        and torch.cuda.is_current_stream_capturing()
        and not _OnePassLogits.ready(vr, metadata.num_sms)
    ):
        raise RuntimeError(
            f"GLM-5.3 SM103 DEP16 MegaMoE: the {vr}-row one-pass indexer scoring was not compiled before CUDA-graph "
            "capture (its eager warmup forward compiles it)"
        )
    if torch.cuda.is_current_stream_capturing() and not _OnePassLogits.ready(vr, metadata.num_sms):
        logger.warning_once(
            "GLM-5.3 SM103 DEP16 MegaMoE: the one-pass indexer scoring is not compiled at CUDA-graph capture; "
            "this graph keeps the built-in split",
            key="glm53_dep16_one_pass_indexer_capture",
        )
        return False
    return True


def _fill_decode_topk_one_pass(
    self, metadata, q_fp8, weights, topk_indices_buffer, token_offset, num_gen_tokens
):
    """``Indexer._fill_decode_topk``: the generation rows' logits in one K-cache pass, then the built-in top-k call."""
    if not _applies(self, metadata, num_gen_tokens):
        return Indexer._fill_decode_topk(
            self, metadata, q_fp8, weights, topk_indices_buffer, token_offset, num_gen_tokens
        )
    num_contexts, num_generations = metadata.num_contexts, metadata.num_generations
    rows = slice(token_offset, token_offset + num_gen_tokens)
    seqs = slice(num_contexts, num_contexts + num_generations)
    indexer_max_seq_len = metadata.get_indexer_max_seq_len()
    logits = _OnePassLogits.run(
        q_fp8[rows].view(num_generations, num_gen_tokens // num_generations, *q_fp8.shape[1:]),
        metadata.kv_cache_manager.get_indexer_k_cache_buffers(self.layer_idx),
        weights[rows],
        metadata.gen_indexer_kv_lens_cuda_runtime,
        metadata.indexer_k_cache_block_offsets[seqs],
        metadata.scheduler_metadata_buffer,
        indexer_max_seq_len,
        metadata.num_sms,
    )
    # The built-in decode top-k call (sparse_attn_indexer) with the target's launch options (_topk_kwargs).
    self.top_k(
        logits,
        topk_indices_buffer[rows, :],
        is_prefill=False,
        sequence_lengths=metadata.kv_lens_cuda_runtime[seqs],
        scan_lengths=metadata.gen_indexer_kv_lens_cuda_runtime,
        row_kv_lens=metadata.ragged_row_kv_lens(num_gen_tokens),
        next_n=num_gen_tokens // num_generations,
        max_seq_len=indexer_max_seq_len,
        gvr_ext_kwargs=_topk_kwargs(num_gen_tokens),
        radix_aux_indices=metadata.radix_aux_indices,
        radix_aux_logits=metadata.radix_aux_logits,
    )
    return True


def _topk_kwargs(rows: int) -> dict:
    """The decode top-k's run_varlen options for ``rows`` verify rows: PDL, and the 256K unroll where it pays."""
    kwargs = {"gvr_pdl": True} if _TOPK_PDL else {}
    if rows <= 18 or rows > _TOPK_WIDE_SPLIT_ROWS:
        kwargs["gvr_u_ref_n"] = _TOPK_U_REF_N
    if 32 < rows <= _TOPK_WIDE_SPLIT_ROWS:
        # Rows of 33-64-row calls split over floor(wave / rows) CTAs each (4 at 35 rows, 2 at 56), sampling 96
        kwargs["gvr_split_rows"] = _TOPK_WIDE_SPLIT_ROWS
        kwargs["gvr_split_samples"] = _TOPK_SPLIT_SAMPLES
    if rows <= 32:
        kwargs["gvr_split_samples"] = _TOPK_SPLIT_SAMPLES
        for max_rows, cluster in _TOPK_CLUSTER_ROWS:
            if rows <= max_rows:
                kwargs["gvr_cluster_merge"] = cluster
                break
    return kwargs


#: The DSA backend's grouped top-k -> KV-pool slot remap of generation calls runs as a PDL Triton kernel
#: (index_convert.py; the C++ kernel launches without PDL: +1.0 us launch gap + 2.0 us on the decode chain per
#: full-indexer layer in a DEP32 nsys capture). Same int32 map, same outputs.
_PDL_INDEX_CONVERT = True


def enable_one_pass_indexer(model) -> int:
    """Give every built-in DSA indexer of ``model`` the one-pass verify scoring; returns how many."""
    count = 0
    for module in model.modules():
        if type(module) is Indexer and type(module)._fill_decode_topk is Indexer._fill_decode_topk:
            module._fill_decode_topk = types.MethodType(_fill_decode_topk_one_pass, module)
            count += 1
    if count and _PDL_INDEX_CONVERT:
        # The generation step's top-k -> KV-pool slot remap as a PDL kernel (index_convert.py).
        from .index_convert import install_pdl_index_convert

        install_pdl_index_convert()
    return count
