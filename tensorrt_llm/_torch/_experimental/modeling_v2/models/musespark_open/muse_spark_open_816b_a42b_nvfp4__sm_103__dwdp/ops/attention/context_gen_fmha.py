# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chunked-context attention of the global (NoPE) layers on the trtllm-gen *generation* kernel.

A context step of this workload is a chunk of new tokens per request on a long cached
prefix (five requests of 1,600 new tokens on 139,008 cached ones). The trtllm-gen context
kernel tiles each request's new rows per query head in 256-row tiles, so 1,600 rows pay for
1,792 (12 % padding). The generation kernel with grouped heads (``KeepsMmaAbForGen``,
``GroupsTokensHeadsQ``) packs the 8 query heads of a KV head with 16 tokens into one 128-row
tile -- 1,600 x 8 rows are exactly 100 tiles -- and applies the bottom-right causal mask of
multi-token generation, which is the chunked-context mask: query ``i`` of a request with
``q`` new tokens attends the keys ``< kv_len - q + 1 + i``. Same paged FP8 KV cache, same
e4m3 queries and scale words, same BF16 output.

This entry makes that call through flashinfer's trtllm-gen generation entry
(``flashinfer.decode.trtllm_batch_decode_with_kv_cache`` with variable query lengths:
``cum_seq_lens_q`` and ``max_q_len``), on the operands the engine's own context preprocess
(``thop.trtllm_gen_context_preprocess``) writes: the e4m3 queries, the per-layer pool view,
the ``[batch, 2, max pages]`` K/V page table (TensorRT-LLM's separate K and V indices), the
cumulative query lengths and the two scale words. ``bmm1_scale`` is the preprocess's
``[2]`` word -- the natural-exponent scale and its log2 form -- and the kernel is handed the
log2 form directly, as the engine's own runner hands it.

flashinfer launches generation calls in its multi-CTA-KV mode; when a call has fewer CTAs
than SMs (a short chunk) the kernel splits each request's KV over several CTAs and writes
partial results to the scratch at the start of ``workspace``. ``scratch_bytes`` is the
engine's own bound for that scratch (the sparse-attention route of the same kernel,
``AttentionOp::getFmhaMultiCtasKvScratchSize``) with a factor 2 of margin; ``is_valid``
refuses a smaller workspace, which the kernel would overrun silently.
"""

from __future__ import annotations

import math

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Query rows one CTA of the generation kernel holds at most (two 128-row tiles), the row
#: bound of the engine's multi-CTA-KV scratch.
MULTI_CTAS_KV_ROWS_PER_CTA = 256
#: The KV page width this entry is certified at (the served KV cache's tokens per block).
PAGE = 32
#: Head width and query heads per KV head the generation cubins are certified at.
HEAD_DIM = 64
GROUP = 8
LOG2E = 1.4426950408889634


def scratch_bytes(sm_count: int, head_dim: int = HEAD_DIM) -> int:
    """Bytes of the workspace a call needs: the multi-CTA-KV partial outputs (16-bit) and
    their two fp32 statistics per row for at most one CTA per SM of 256 rows (the engine's
    bound), times 2, plus alignment."""
    rows = MULTI_CTAS_KV_ROWS_PER_CTA * sm_count
    return 2 * (rows * 2 * 4 + rows * 2 * head_dim) + 4096


class ContextGenFmha(OpWrapper):
    """``out[t] = softmax(q_t K_r^T * bmm1) V_r * bmm2`` over request ``r``'s first
    ``kv_len_r - q_r + 1 + i`` keys, for row ``t`` = the ``i``-th new token of request ``r``.

    ``q`` is ``[tokens, H, D]`` e4m3, requests back to back (``cu_q_seqlens`` ``[B + 1]``
    int32); ``kv_pool`` the layer's ``[pages, G, page, D]`` e4m3 pool view, read as K and as
    V through ``block_tables`` ``[B, 2, max pages]`` int32 (row 0 K pages, row 1 V pages);
    ``seq_lens_kv`` ``[>= B]`` int32 the requests' KV lengths including the new tokens;
    ``bmm1_scale`` ``[2]`` fp32 ``{s, s * log2 e}``, ``bmm2_scale`` ``[1]`` fp32 (device
    words, as the context preprocess writes them); ``workspace`` uint8 of at least
    ``scratch_bytes`` for the device; ``counter`` the zero-initialized multi-CTA-KV counter
    buffer (the kernel resets it); ``out`` ``[tokens, H, D]`` BF16, written in place and
    returned. ``max_q_len`` / ``max_kv_len`` are the call's maxima.

    Fusion boundary: the K/V append, the e4m3 query and the scale words (the context
    preprocess) and its postprocess are outside.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = tuple(
        Cell(why=why, spec=dict(case=case))
        for case, why in (
            ("5x1600@139008", "the workload's context step: 5 chunks of 1,600 on 139,008 cached"),
            ("1x1600@139008", "one request: 800 CTAs, 3.8 waves"),
            ("2x1600@139008", "two requests"),
            ("5x1664@139008", "1,664 rows: 104 tiles, a chunk the context kernel pads to 1,792"),
            ("5x16@139008", "a 16-token last chunk: 80 CTAs, the KV split over CTAs"),
            ("5x64@139008", "a 64-token chunk"),
            ("5x240@139008", "a 240-token chunk"),
            ("5x1600@16384", "a shorter prefix"),
            ("5x480@16000", "a short chunk on a short prefix"),
            (
                "1600:139008+700:2000+1:500+333:64+1024:0",
                "mixed requests: one long prefix, short and zero prefixes, a 1-token chunk",
            ),
            ("3x1001@4097", "chunks that are not a multiple of 16 and a prefix not on a page edge"),
            ("1x8192@0", "no prefix: the causal diagonal is the whole call"),
        )
    )

    note = """
    Not bitwise to the trtllm-gen context kernel it replaces: another tiling of the softmax
    (rel-L2 0.2-0.7 % between the two on 33 measured cases, where the context kernel is
    0.4-0.8 % from an fp64 reference of the e4m3 queries and the generation kernel lower on
    every case the cost model routes). The test gates the op against the reference of its own inputs within a band, and
    the mask exactly: a key past a row's causal limit, and a stale page tail past a
    request's KV length, change no output bit. Deterministic.

    Called by the dep8 target's ``context_gen_fmha`` fast path on the 16 global layers'
    pure context steps where the cost model of ``kernels/context_gen_fmha`` predicts a gain
    over the context kernel (a long prefix: at least 4 x the chunk).
    """

    def __call__(
        self,
        q: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens_kv: torch.Tensor,
        cu_q_seqlens: torch.Tensor,
        max_q_len: int,
        max_kv_len: int,
        bmm1_scale: torch.Tensor,
        bmm2_scale: torch.Tensor,
        workspace: torch.Tensor,
        counter: torch.Tensor,
        out: torch.Tensor,
        enable_pdl: bool,
    ) -> torch.Tensor:
        import flashinfer

        flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            query=q,
            kv_cache=(kv_pool, kv_pool),
            workspace_buffer=workspace,
            block_tables=block_tables,
            seq_lens=seq_lens_kv,
            max_seq_len=max_kv_len,
            bmm1_scale=bmm1_scale.narrow(0, 0, 1),
            bmm2_scale=bmm2_scale,
            window_left=-1,
            out=out,
            kv_layout="HND",
            enable_pdl=enable_pdl,
            backend="trtllm-gen",
            q_len_per_req=None,
            max_q_len=max_q_len,
            cum_seq_lens_q=cu_q_seqlens,
            uses_shared_paged_kv_idx=False,
            bmm1_scale_log2=bmm1_scale.narrow(0, 1, 1),
            multi_ctas_kv_counter_buffer=counter,
        )
        return out

    def reference(
        self,
        q: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens_kv: torch.Tensor,
        cu_q_seqlens: torch.Tensor,
        max_q_len: int,
        max_kv_len: int,
        bmm1_scale: torch.Tensor,
        bmm2_scale: torch.Tensor,
        workspace: torch.Tensor,
        counter: torch.Tensor,
        out: torch.Tensor,
        enable_pdl: bool,
    ) -> torch.Tensor:
        """Softmax attention of every new row over its request's visible keys, the e4m3
        queries and cache values as given, true fp32 products (no TF32) accumulated over
        at most 32 rows at a time, rounded once to BF16. ``bmm1_scale[0]`` is the natural-
        exponent scale. ``max_q_len``, ``max_kv_len``, ``workspace``, ``counter``, ``out``
        and ``enable_pdl`` are ignored; returns a fresh ``[tokens, H, D]`` tensor."""
        from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import true_fp32_matmul

        tokens, heads, dim = q.shape
        kv_heads, page = kv_pool.shape[1], kv_pool.shape[2]
        group = heads // kv_heads
        s1 = float(bmm1_scale.reshape(-1)[0])
        s2 = float(bmm2_scale.reshape(-1)[0])
        cu = [int(x) for x in cu_q_seqlens.tolist()]
        result = torch.empty(tokens, heads, dim, dtype=torch.bfloat16, device=q.device)
        with true_fp32_matmul():
            for r in range(len(cu) - 1):
                first, last = cu[r], cu[r + 1]
                new = last - first
                if new == 0:
                    continue
                length = int(seq_lens_kv[r])
                pages = -(-length // page)
                k_ids = block_tables[r, 0, :pages].long()
                v_ids = block_tables[r, 1, :pages].long()
                k = kv_pool[k_ids].float().permute(1, 0, 2, 3).reshape(kv_heads, pages * page, dim)
                v = kv_pool[v_ids].float().permute(1, 0, 2, 3).reshape(kv_heads, pages * page, dim)
                k, v = k[:, :length], v[:, :length]
                keys = torch.arange(length, device=q.device)
                for start in range(0, new, 32):
                    stop = min(new, start + 32)
                    rows = stop - start
                    qq = q[first + start : first + stop].float().reshape(rows, kv_heads, group, dim)
                    qq = qq.permute(1, 0, 2, 3).reshape(kv_heads, rows * group, dim)
                    scores = torch.bmm(qq, k.transpose(1, 2)) * s1
                    limit = length - new + torch.arange(start, stop, device=q.device)
                    mask = keys[None, :] > limit[:, None]
                    mask = (
                        mask[:, None, :].expand(rows, group, length).reshape(rows * group, length)
                    )
                    scores = scores.masked_fill(mask[None], float("-inf"))
                    probs = torch.softmax(scores, dim=-1)
                    o = torch.bmm(probs, v) * s2
                    o = o.reshape(kv_heads, rows, group, dim).permute(1, 0, 2, 3)
                    result[first + start : first + stop] = o.reshape(rows, heads, dim).to(
                        torch.bfloat16
                    )
                del k, v
        return result

    def is_valid(
        self,
        q: torch.Tensor,
        kv_pool: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens_kv: torch.Tensor,
        cu_q_seqlens: torch.Tensor,
        max_q_len: int,
        max_kv_len: int,
        bmm1_scale: torch.Tensor,
        bmm2_scale: torch.Tensor,
        workspace: torch.Tensor,
        counter: torch.Tensor,
        out: torch.Tensor,
        enable_pdl: bool,
    ) -> None:
        """Inputs the call takes and answers wrongly, none raising on its own:

        * a workspace smaller than ``scratch_bytes`` -- a short call's multi-CTA-KV partials
          run past its end;
        * a log2 scale word that is not ``bmm1_scale[0] * log2 e`` -- the kernel reads only
          the log2 word, so its softmax would not be the one the natural word states;
        * a request with more new tokens than KV length, or maxima below a request's lengths
          -- the mask and the launch grid are derived from them;
        * a page table too short for a request's KV length -- the kernel reads past the row.
        """
        sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
        need = scratch_bytes(sm_count, q.shape[-1])
        have = workspace.numel() * workspace.element_size()
        if have < need:
            raise ValueError(
                f"context_gen_fmha: a workspace of {have} bytes, the call needs {need}"
            )
        natural, log2 = (float(x) for x in bmm1_scale.reshape(-1)[:2].tolist())
        if not math.isclose(log2, natural * LOG2E, rel_tol=2.0**-22):
            raise ValueError(
                f"context_gen_fmha: bmm1 scale words {natural} and {log2} are not s and s * log2 e"
            )
        cu = [int(x) for x in cu_q_seqlens.tolist()]
        lengths = [int(x) for x in seq_lens_kv[: len(cu) - 1].tolist()]
        news = [b - a for a, b in zip(cu, cu[1:])]
        for r, (new, length) in enumerate(zip(news, lengths)):
            if new < 0 or new > length:
                raise ValueError(
                    f"context_gen_fmha: request {r} has {new} new tokens and KV length {length}"
                )
            if -(-length // kv_pool.shape[2]) > block_tables.shape[-1]:
                raise ValueError(
                    f"context_gen_fmha: request {r}'s page table is shorter than its KV length"
                )
        if max(news) > max_q_len or max(lengths) > max_kv_len:
            raise ValueError("context_gen_fmha: max_q_len / max_kv_len below a request's lengths")


context_gen_fmha = ContextGenFmha()
