# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 attention-DP decode: the MLA RoPE kernel off the w_uk -> sparse MLA path (bit for bit).

The built-in absorbed-MLA generation (``MLA.forward_absorption_generation``) with an FP8 KV cache runs, after q_b:
the w_uk head BMM (``fused_q[..., :512]``, BF16), then the RoPE kernel (``applyMLARopeAndAssignQKVKernelGeneration``,
585 CTAs at 12 rows) that (a) rotates q_pe and writes it as FP8 into ``quant_q_buffer[..., 512:]``, (b) rotates k_pe
and appends the FP8 latent row to the paged KV cache, writes the bmm scales and sequence offsets, and (c) re-reads
the w_uk output and writes it as FP8 into ``quant_q_buffer[..., :512]``. (c) is 512 of the 585 CTAs and the only part
that needs w_uk; it is what puts the whole kernel (2.56 us PDL-effective at 12 rows) between w_uk and
sparse MLA.

Here the w_uk BMM (``stream_bmm``, already bit for bit cuBLAS's batched GEMM) also stores e4m3 of each BF16 output
element into ``quant_q_buffer[..., :512]`` from its epilogue (``out_fp8``: BF16 round, exact widening, then
``cvt.rn.satfinite.e4m3x2.f32``, which is ``quantCopy``'s unit-scale conversion), and the RoPE kernel runs with
``quant_scale_qkv`` (a unit scale, the value the kernel already uses when no scale is given) so its launcher drops
the q_nope rows from the grid (73 CTAs at 12 rows). Without (c) the RoPE kernel no longer reads w_uk's output, so it
runs before w_uk, right behind q_b, while w_uk's CTAs (PDL) already stream their weights. Every byte the attention
reads (FP8 Q, KV cache row, bmm scales) and the BF16 ``fused_q`` are the built-in's.

Where it applies (``_applies``): generation-only calls of the DSA MLA modules with a BF16 ``k_b_proj_trans``, the
TRTLLM backend's fused RoPE with an FP8 KV cache at unit Q scale, no Helix / FP4 MLA / mixed-precision rows, and a
w_uk call that ``attn_gemm`` serves on ``stream_bmm`` (1-32 rows, verified bit for bit on its first eager calls).
Every other call runs the built-in method.
"""

import types

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._torch.attention.mla import MLA, _uses_dense_fp4_mla
from tensorrt_llm._torch.modules.multi_stream_utils import (
    do_multi_stream,
    maybe_execute_in_parallel,
)
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.logger import logger

from . import attn_gemm
from . import sparse_mla as _smla

#: The RoPE kernel on the aux stream beside w_uk (True) or on the main stream ahead of it (False: measured
#: that order +0.045 / +0.085 ms at b2 / b4: the 73-CTA kernel is latency-bound, so moving it costs its full chain).
_ROPE_ON_AUX = True
_UNIT = {}
_STATS = {"calls": 0, "verified": 0, "fallback": 0}


def _unit_scale(device) -> torch.Tensor:
    t = _UNIT.get(device)
    if t is None:
        t = _UNIT[device] = torch.ones(1, dtype=torch.float32, device=device)
    return t


def _static_ok(mla) -> bool:
    ok = mla.__dict__.get("_la_qrope_ok")
    if ok is None:
        mqa = getattr(mla, "mqa", None)
        scale = getattr(mqa, "kv_scale_orig_quant", None)
        ok = bool(
            mqa is not None
            and hasattr(mqa, "mla_rope_generation")
            and getattr(mla, "k_b_proj_trans", None) is not None
            and mla.k_b_proj_trans.dtype == torch.bfloat16
            and tuple(mla.k_b_proj_trans.shape) == attn_gemm.W_UK
            and mla.k_b_proj_trans.is_contiguous()
            and getattr(mla, "v_b_proj", None) is not None
            and mla.v_b_proj.dtype == torch.bfloat16
            and mla.kv_lora_rank == 512
            and mla.qk_rope_head_dim == 64
            and mla.num_heads_tp == attn_gemm.W_UK[0]
            and mla.num_heads_tp_cp == mla.num_heads_tp
            and not mla.apply_rotary_emb
            and getattr(mla, "kv_cache_dtype", None) != "fp8_ds_mla"
            and not _uses_dense_fp4_mla(mla)
            and bool(getattr(mqa, "has_fp8_kv_cache", False))
            and not bool(getattr(mqa, "has_fp4_kv_cache", False))
            and getattr(mla, "_locality_domain_k_b_proj_trans_shards", None) is None
            # Both FP8 Q writers must agree on unit scale (the rope op is called without a Q scale).
            and (
                scale is None
                or (isinstance(scale, torch.Tensor) and bool(torch.all(scale == 1.0).item()))
            )
        )
        mla._la_qrope_ok = ok
    return ok


def _applies(mla, q, attn_metadata, latent_cache) -> bool:
    rows = q.shape[0]
    return (
        _static_ok(mla)
        and not is_torch_compiling()
        and latent_cache is not None
        and attn_metadata.num_contexts == 0
        and not getattr(attn_metadata, "has_mixed_precision_high_rows", False)
        and not mla._helix_v_up_before_exchange
        and attn_gemm.ROW_MIN <= rows <= attn_gemm.BMM_ROWS_MAX
        and attn_gemm._VERIFY.get((attn_gemm.W_UK, rows)) is not False
        and _CHECKED.get(rows) is not False
        and q.dtype == torch.bfloat16
    )


#: Eager calls per row count compared byte for byte with the built-in sequence before the path is trusted.
VERIFY_CALLS = 3
_CHECKED = {}
#: The 33-72-row query prepared outside the sparse MLA call (w_uk e4m3 epilogue + qrope_fp8 on the aux stream).
_Q_OUTSIDE = True
#: rows -> eager calls of that path whose query bytes matched the built-in RoPE kernel's (via _check_big), or False.
_CHECKED_BIG_Q = {}
#: Row counts whose path (query outside the call, declined, or not taken) was logged once, at warning level.
_QOUT_LOGGED = set()


def _needs_check(rows) -> bool:
    state = _CHECKED.get(rows, 0)
    return (
        state is not False and state < VERIFY_CALLS and not torch.cuda.is_current_stream_capturing()
    )


def _check_against_builtin(
    mla, q_nope_t, q_pe, latent_cache, attn_metadata, q_nope_out, quant_q, cu_rows, outs, vkey
):
    """On an eager call: the built-in w_uk (cuBLAS) and the built-in full RoPE kernel (q_nope rows included) into
    scratch buffers; the BF16 w_uk output, every FP8 Q byte, the bmm scales and the sequence offsets must be equal.
    (The built-in kernel rewrites the same KV cache row with the same bytes.)"""
    rows = q_nope_t.shape[1]
    dev = q_pe.device
    fused_ref = torch.empty(
        rows, mla.num_heads_tp, quant_q.shape[2], dtype=q_nope_out.dtype, device=dev
    )
    nope_ref = fused_ref[..., : mla.kv_lora_rank].transpose(0, 1)
    MLA._bmm_bf16_out(
        mla, q_nope_t, mla.k_b_proj_trans, mla.k_b_proj_trans.transpose(1, 2), nope_ref, None
    )
    quant_ref = torch.empty_like(quant_q)
    ref = [
        torch.empty(cu_rows, dtype=torch.int32, device=dev),
        torch.empty(cu_rows, dtype=torch.int32, device=dev),
        torch.empty(1, dtype=torch.uint32, device=dev),
        torch.empty(2, dtype=torch.float32, device=dev),
        torch.empty(1, dtype=torch.float32, device=dev),
    ]
    mla.mqa.mla_rope_generation(
        fused_ref,
        q_pe,
        latent_cache,
        attn_metadata,
        ref[0],
        ref[1],
        ref[2],
        ref[3],
        ref[4],
        quant_ref,
    )
    ok_bmm = attn_gemm._record_check(vkey, q_nope_out, nope_ref, "stream_bmm (w_uk + FP8 Q)")
    ok = (
        ok_bmm
        and torch.equal(quant_q, quant_ref)
        and torch.equal(outs[2].view(torch.int32), ref[3].view(torch.int32))
        and torch.equal(outs[3].view(torch.int32), ref[4].view(torch.int32))
        and torch.equal(
            outs[0][1 : attn_metadata.num_seqs + 1], ref[0][1 : attn_metadata.num_seqs + 1]
        )
    )
    if ok:
        _CHECKED[rows] = _CHECKED.get(rows, 0) + 1
    else:
        _CHECKED[rows] = False
        logger.warning(
            f"modeling_v2 GLM-5.3 SM103 DEP16: RoPE-ahead-of-w_uk differs from the built-in at {rows} rows "
            f"(w_uk {'equal' if ok_bmm else 'differs'}, FP8 Q bytes differing "
            f"{int((quant_q != quant_ref).sum())}); using the built-in for this row count"
        )
    return ok


# ---------------------------------------------------------------------------------------------------------------------
# The generation calls the 1-32-row path does not serve (33-72 rows, e.g. b6 = 36 MTP5 rows; w_uk runs on cuBLAS there),
# where the built-in runs w_uk, then the whole RoPE kernel (q_pe RoPE + q_nope e4m3 + KV half, 1170 CTAs at 36 rows) on
# the main stream, then the sparse MLA, which launches only ~0.2 us before the RoPE ends (nsys: RoPE 3.14 us effective,
# the sparse MLA's setup exposed). Here the RoPE kernel's KV half alone (``q_rope_applied``: k_pe RoPE + the FP8 latent
# row into the paged cache, the bmm scales, offsets; 9 CTA rows) runs on the aux stream right after the q_a / kv_a norm
# (``fork_kv_half``, from dsa_decode once the latent row exists), done during q_b; the built-in w_uk (cuBLAS); and the
# sparse MLA kernel converts the query itself (q_nope e4m3 from w_uk's BF16 output, q_pe RoPE + e4m3), bit for bit the
# RoPE kernel's bytes, joining the aux stream right before its launch. No RoPE kernel on the main stream.
# ---------------------------------------------------------------------------------------------------------------------
_KV_EARLY = True
#: Eager calls per row count compared byte for byte (query bytes, scales, offsets) with the built-in sequence.
_CHECKED_BIG = {}


def _applies_big(mla, rows, attn_metadata, latent_cache) -> bool:
    num_seqs = attn_metadata.num_seqs
    return (
        _KV_EARLY
        and _static_ok(mla)
        and not is_torch_compiling()
        and latent_cache is not None
        and latent_cache.dtype == torch.bfloat16
        and attn_metadata.num_contexts == 0
        and not getattr(attn_metadata, "has_mixed_precision_high_rows", False)
        and not getattr(attn_metadata, "is_ragged_verify", False)
        and not getattr(attn_metadata, "_helix_spec_tokens_valid", False)
        and not mla._helix_v_up_before_exchange
        and attn_gemm.BMM_ROWS_MAX < rows <= _smla.MAX_ROWS
        and num_seqs > 0
        and rows % num_seqs == 0
        and rows // num_seqs in _smla.PRECOMPILED_ROWS
        and _CHECKED_BIG.get(rows) is not False
    )


class _KvHalf:
    """The aux-stream KV half of one MLA call (``fork_kv_half``): its buffers and its completion event."""

    def __init__(self, rows, latent_ptr, bufs, event):
        self.rows, self.latent_ptr, self.bufs, self.event = rows, latent_ptr, bufs, event

    def join(self):
        if self.event is not None:
            self.event.wait()
            self.event = None


def fork_kv_half(mla, latent_cache, attn_metadata) -> None:
    """Launch this call's RoPE KV half on the aux stream (inline without multi-stream) where the call will take the
    path above; the sparse MLA call of the same module joins it (``_forward_absorption_generation_qrope``)."""
    stale = mla.__dict__.pop("_sm_kv_half", None)
    if stale is not None:
        stale.join()
    if not mla.__dict__.get("_sm_kv_early_ok", False) or latent_cache is None:
        return
    num_tokens = attn_metadata.num_tokens
    if latent_cache.shape[0] < num_tokens or not _applies_big(
        mla, num_tokens, attn_metadata, latent_cache
    ):
        return
    latent = latent_cache[:num_tokens]
    heads, width = mla.num_heads_tp, mla.kv_lora_rank + mla.qk_rope_head_dim
    dev = latent.device
    cu_rows = attn_metadata.num_seqs + 1
    bufs = (
        torch.empty(cu_rows, dtype=torch.int32, device=dev),
        torch.empty(cu_rows, dtype=torch.int32, device=dev),
        torch.empty(1, dtype=torch.uint32, device=dev),
        torch.empty(2, dtype=torch.float32, device=dev),
        torch.empty(1, dtype=torch.float32, device=dev),
        torch.empty(num_tokens, heads, width, dtype=torch.uint8, device=dev),
        torch.empty([num_tokens, heads, width], dtype=latent.dtype, device=dev),
    )
    cu_q, cu_kv, counter, bmm1, bmm2, quant_q, fused_q = bufs

    def _kv():
        # q_rope_applied: the Q blocks are not launched, so q_pe is never read (any [rows, heads, 64] view will do).
        mla.mqa.mla_rope_generation(
            fused_q,
            fused_q[..., mla.kv_lora_rank :],
            latent,
            attn_metadata,
            cu_q,
            cu_kv,
            counter,
            bmm1,
            bmm2,
            quant_q,
            q_rope_applied=True,
        )

    event = None
    if do_multi_stream() and mla.aux_stream is not None:
        evs = mla._sm_kv_events
        evs[0].record()
        with torch.cuda.stream(mla.aux_stream):
            evs[0].wait()
            _kv()
            evs[1].record()
        event = evs[1]
    else:
        _kv()
    mla._sm_kv_half = _KvHalf(num_tokens, latent.data_ptr(), bufs, event)


def _check_big(mla, q_pe, latent_cache, attn_metadata, fused_q, quant_q, cu_rows, outs) -> bool:
    """Eager: the built-in RoPE kernel (all of it, after the same w_uk) into scratch; the query bytes ``qrope_fp8``
    writes (the sparse MLA kernel's in-kernel arithmetic), the bmm scales and offsets must be equal. (The built-in
    kernel rewrites the same KV cache row with the same bytes.)"""
    rows = quant_q.shape[0]
    dev = quant_q.device
    quant_ref = torch.empty_like(quant_q)
    ref = [
        torch.empty(cu_rows, dtype=torch.int32, device=dev),
        torch.empty(cu_rows, dtype=torch.int32, device=dev),
        torch.empty(1, dtype=torch.uint32, device=dev),
        torch.empty(2, dtype=torch.float32, device=dev),
        torch.empty(1, dtype=torch.float32, device=dev),
    ]
    mla.mqa.mla_rope_generation(
        fused_q,
        q_pe,
        latent_cache,
        attn_metadata,
        ref[0],
        ref[1],
        ref[2],
        ref[3],
        ref[4],
        quant_ref,
    )
    ok = (
        torch.equal(quant_q, quant_ref)
        and torch.equal(outs[2].view(torch.int32), ref[3].view(torch.int32))
        and torch.equal(outs[3].view(torch.int32), ref[4].view(torch.int32))
        and torch.equal(
            outs[0][1 : attn_metadata.num_seqs + 1], ref[0][1 : attn_metadata.num_seqs + 1]
        )
    )
    if ok:
        _CHECKED_BIG[rows] = _CHECKED_BIG.get(rows, 0) + 1
    else:
        _CHECKED_BIG[rows] = False
        logger.warning(
            f"modeling_v2 GLM-5.3 SM103 DEP16: in-kernel query preparation differs from the built-in RoPE "
            f"at {rows} rows "
            f"(query bytes differing {int((quant_q != quant_ref).sum())}); using the built-in for this row count"
        )
    return ok


def _absorption_big(
    self, kvh, q, compressed_kv, k_pe, attn_metadata, output, position_ids, latent_cache, **kwargs
):
    num_tokens = q.shape[0]
    heads, width = self.num_heads_tp, self.kv_lora_rank + self.qk_rope_head_dim
    q_nope, q_pe = q.view([-1, heads, self.qk_head_dim]).split(
        [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
    )
    (
        cu_q_seqlens,
        cu_kv_seqlens,
        fmha_scheduler_counter,
        mla_bmm1_scale,
        mla_bmm2_scale,
        quant_q_buffer,
        fused_q,
    ) = kvh.bufs
    num_seqs = attn_metadata.num_seqs
    rows_per_seq = num_tokens // num_seqs
    kv_lens = attn_metadata.kv_lens_cuda_runtime[:num_seqs]
    cos_sin = self.mqa.rotary_cos_sin
    state = _CHECKED_BIG.get(num_tokens, 0)
    checking = (
        state is not False and state < VERIFY_CALLS and not torch.cuda.is_current_stream_capturing()
    )
    q_nope_out = fused_q[..., : self.kv_lora_rank].transpose(0, 1)
    # The query outside the sparse MLA call. w_uk on wsg_bmm also writes the q_nope e4m3 rows (its epilogue,
    # quantCopy's arithmetic) and the q_pe RoPE + e4m3 segment (``qrope_fp8`` without q_nope: the in-kernel
    # preparation's arithmetic) runs on the aux stream beside it, so the call loads Q by TMA instead of preparing it
    # in every CTA (in-engine stamps: setup -> Q ready 3.1 us with the in-kernel preparation, 1.5 without).
    # Same bytes in quant_q_buffer as the in-kernel path and the built-in RoPE kernel (checked below on eager calls).
    q_out = (
        _Q_OUTSIDE
        and attn_gemm.wsg_wuk_fp8_ready(num_tokens)
        and _CHECKED_BIG_Q.get(num_tokens) is not False
    )
    if q_out:
        done = [False]

        def _wuk():
            done[0] = attn_gemm.wsg_wuk_fp8(
                self,
                q_nope.transpose(0, 1),
                q_nope_out,
                quant_q_buffer[..., : self.kv_lora_rank].transpose(0, 1),
            )

        def _rope():
            _smla._kernel().qrope_fp8(q, cos_sin, kv_lens, quant_q_buffer, rows_per_seq)

        maybe_execute_in_parallel(
            _wuk, _rope, self.ln_events[0], self.ln_events[1], self.aux_stream
        )
        if num_tokens not in _QOUT_LOGGED:
            _QOUT_LOGGED.add(num_tokens)
            if done[0]:
                logger.warning(
                    f"modeling_v2 GLM-5.3 SM103 DEP16: query outside the sparse MLA call at {num_tokens} rows "
                    f"(layer {self.layer_idx}): w_uk e4m3 epilogue on wsg_bmm + q_pe RoPE beside it, Q by TMA"
                )
            else:
                logger.warning(
                    f"modeling_v2 GLM-5.3 SM103 DEP16: query outside the sparse MLA call declined at {num_tokens} rows "
                    f"(w_uk not on wsg_bmm); the in-kernel query preparation runs"
                )
        if not done[0]:
            # w_uk did not take the path (strides / not compiled): the built-in w_uk and the in-kernel preparation.
            self._bmm_bf16_out(
                q_nope.transpose(0, 1),
                self.k_b_proj_trans,
                self.k_b_proj_trans.transpose(1, 2),
                q_nope_out,
                self._locality_domain_k_b_proj_trans_shards,
            )
            q_out = False
    else:
        if _Q_OUTSIDE and num_tokens not in _QOUT_LOGGED:
            _QOUT_LOGGED.add(num_tokens)
            logger.warning(
                f"modeling_v2 GLM-5.3 SM103 DEP16: query outside the sparse MLA call not taken at {num_tokens} rows "
                f"(w_uk path ready {attn_gemm.wsg_wuk_fp8_ready(num_tokens)}, byte check "
                f"{_CHECKED_BIG_Q.get(num_tokens)}); the in-kernel query preparation runs"
            )
        # w_uk exactly as the built-in runs it (cuBLAS at these rows): fused_q[..., :512] BF16.
        self._bmm_bf16_out(
            q_nope.transpose(0, 1),
            self.k_b_proj_trans,
            self.k_b_proj_trans.transpose(1, 2),
            q_nope_out,
            self._locality_domain_k_b_proj_trans_shards,
        )
    if checking or not torch.cuda.is_current_stream_capturing():
        kvh.join()  # eager calls join right away; captured steps join at the sparse MLA launch
    if checking:
        if not q_out:
            _smla._kernel().qrope_fp8(
                q, cos_sin, kv_lens, quant_q_buffer, rows_per_seq, q_nope=fused_q
            )
        if not _check_big(
            self,
            q_pe,
            latent_cache,
            attn_metadata,
            fused_q,
            quant_q_buffer,
            num_seqs + 1,
            (cu_q_seqlens, cu_kv_seqlens, mla_bmm1_scale, mla_bmm2_scale),
        ):
            return MLA.forward_absorption_generation(
                self,
                q,
                compressed_kv,
                k_pe,
                attn_metadata,
                output,
                position_ids=position_ids,
                latent_cache=latent_cache,
                **kwargs,
            )
    _STATS["big"] = _STATS.get("big", 0) + 1
    if _STATS["big"] == 1:
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DEP16: MLA RoPE KV half forked after the latent norm "
            f"at layer {self.layer_idx}, {num_tokens} rows, query "
            f"{'outside the sparse MLA call' if q_out else 'prepared in the sparse MLA kernel'}"
        )
    if checking and q_out:
        _CHECKED_BIG_Q[num_tokens] = _CHECKED_BIG_Q.get(num_tokens, 0) + 1
    if kvh.event is not None:
        _smla.defer_join(kvh.event)
    if not q_out:
        _smla.defer_qrope(q, cos_sin, fused_q)
    attn_out_latent = self._attn_forward_gen(
        self.mqa,
        fused_q.view([num_tokens, heads * width]),
        None,
        None,
        position_ids,
        attn_metadata,
        attention_input_type=AttentionInputType.generation_only,
        out_scale=self.out_scale,
        latent_cache=latent_cache,
        q_pe=q_pe,
        cu_q_seqlens=cu_q_seqlens,
        cu_kv_seqlens=cu_kv_seqlens,
        fmha_scheduler_counter=fmha_scheduler_counter,
        mla_bmm1_scale=mla_bmm1_scale,
        mla_bmm2_scale=mla_bmm2_scale,
        quant_q_buffer=quant_q_buffer,
        helix_v_up=False,
        **kwargs,
    )
    # No attention launch consumed the hand-off: settle it (join + the query bytes) before the buffers go.
    _smla.finish_pending(quant_q_buffer, kv_lens, rows_per_seq)
    fused_q = None
    assert (
        attn_out_latent.shape[0] == q.shape[0]
        and attn_out_latent.shape[1] == self.num_heads_tp_cp * self.kv_lora_rank
    )
    attn_out_latent = attn_out_latent.view([-1, self.num_heads_tp_cp, self.kv_lora_rank])
    attn_output = output.view([num_tokens, self.num_heads_tp_cp, self.v_head_dim])
    self._bmm_bf16_out(
        attn_out_latent.transpose(0, 1),
        self.v_b_proj,
        self.v_b_proj.transpose(1, 2),
        attn_output.transpose(0, 1),
        self._locality_domain_v_b_proj_shards,
    )
    return output


def _forward_absorption_generation_qrope(
    self,
    q,
    compressed_kv,
    k_pe,
    attn_metadata,
    output,
    position_ids=None,
    latent_cache=None,
    **kwargs,
):
    """``MLA.forward_absorption_generation`` with the RoPE kernel ahead of w_uk and the q_nope FP8 rows written by
    w_uk's epilogue (see the module docstring); the built-in method wherever that does not apply."""
    kvh = self.__dict__.pop("_sm_kv_half", None)
    if kvh is not None:
        if (
            kvh.rows == q.shape[0]
            and latent_cache is not None
            and kvh.latent_ptr == latent_cache.data_ptr()
            and q.is_contiguous()
            and q.dtype == torch.bfloat16
            and q.shape[1] == self.num_heads_tp * self.qk_head_dim
            and _applies_big(self, q.shape[0], attn_metadata, latent_cache)
        ):
            return _absorption_big(
                self,
                kvh,
                q,
                compressed_kv,
                k_pe,
                attn_metadata,
                output,
                position_ids,
                latent_cache,
                **kwargs,
            )
        kvh.join()  # not this call's: the RoPE below (either path) rewrites the same KV bytes after it
    if not _applies(self, q, attn_metadata, latent_cache):
        return MLA.forward_absorption_generation(
            self,
            q,
            compressed_kv,
            k_pe,
            attn_metadata,
            output,
            position_ids=position_ids,
            latent_cache=latent_cache,
            **kwargs,
        )
    num_tokens = q.shape[0]
    heads, width = self.num_heads_tp, self.kv_lora_rank + self.qk_rope_head_dim
    q_nope, q_pe = q.view([-1, heads, self.qk_head_dim]).split(
        [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
    )
    num_seqs = attn_metadata.num_seqs
    cu_rows = (
        max(num_seqs, num_tokens) + 1
        if getattr(attn_metadata, "is_ragged_verify", False)
        else num_seqs + 1
    )
    dev = q.device
    cu_q_seqlens = torch.empty(cu_rows, dtype=torch.int32, device=dev)
    cu_kv_seqlens = torch.empty(cu_rows, dtype=torch.int32, device=dev)
    fmha_scheduler_counter = torch.empty(1, dtype=torch.uint32, device=dev)
    mla_bmm1_scale = torch.empty(2, dtype=torch.float32, device=dev)
    mla_bmm2_scale = torch.empty(1, dtype=torch.float32, device=dev)
    quant_q_buffer = torch.empty(num_tokens, heads, width, dtype=torch.uint8, device=dev)
    fused_q = torch.empty([num_tokens, heads, width], dtype=q.dtype, device=dev)

    # RoPE: q_pe -> FP8 rope segment, k_pe + latent -> FP8 KV cache, scales / offsets. Without the q_nope rows (unit
    # quant_scale_qkv) it does not read w_uk's output, so it runs on the aux stream beside w_uk (the fork / join the
    # built-in uses for its non-FP8 RoPE).
    def _rope():
        self.mqa.mla_rope_generation(
            fused_q,
            q_pe,
            latent_cache,
            attn_metadata,
            cu_q_seqlens,
            cu_kv_seqlens,
            fmha_scheduler_counter,
            mla_bmm1_scale,
            mla_bmm2_scale,
            quant_q_buffer,
            quant_scale_qkv=_unit_scale(dev),
        )

    # w_uk: [H, R, 192] x [H, 512, 192]^T -> fused_q[..., :512] (BF16) and quant_q_buffer[..., :512] (e4m3).
    q_nope_t = q_nope.transpose(0, 1)
    q_nope_out = fused_q[..., : self.kv_lora_rank].transpose(0, 1)
    q_nope_fp8 = quant_q_buffer[..., : self.kv_lora_rank].transpose(0, 1)
    sched = attn_gemm.bmm_schedule_for(attn_gemm.W_UK, num_tokens)

    def _wuk():
        attn_gemm._sg.stream_bmm(
            q_nope_t, self.k_b_proj_trans, q_nope_out, sched, out_fp8=q_nope_fp8
        )

    if _ROPE_ON_AUX:
        maybe_execute_in_parallel(
            _wuk, _rope, self.ln_events[0], self.ln_events[1], self.aux_stream
        )
    else:
        _rope()
        _wuk()
    vkey = (attn_gemm.W_UK, num_tokens)
    if _needs_check(num_tokens):
        if not _check_against_builtin(
            self,
            q_nope_t,
            q_pe,
            latent_cache,
            attn_metadata,
            q_nope_out,
            quant_q_buffer,
            cu_rows,
            (cu_q_seqlens, cu_kv_seqlens, mla_bmm1_scale, mla_bmm2_scale),
            vkey,
        ):
            _STATS["fallback"] += 1
            # Redo the whole call on the built-in path (the RoPE kernel and the cache write are idempotent).
            return MLA.forward_absorption_generation(
                self,
                q,
                compressed_kv,
                k_pe,
                attn_metadata,
                output,
                position_ids=position_ids,
                latent_cache=latent_cache,
                **kwargs,
            )
        _STATS["verified"] += 1
    _STATS["calls"] += 1
    if _STATS["calls"] == 1:
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DEP16: MLA RoPE ahead of w_uk, q_nope FP8 from w_uk's epilogue at layer "
            f"{self.layer_idx}, {num_tokens} rows"
        )

    fused_q = fused_q.view([num_tokens, heads * width])
    attn_out_latent = self._attn_forward_gen(
        self.mqa,
        fused_q,
        None,
        None,
        position_ids,
        attn_metadata,
        attention_input_type=AttentionInputType.generation_only,
        out_scale=self.out_scale,
        latent_cache=latent_cache,
        q_pe=q_pe,
        cu_q_seqlens=cu_q_seqlens,
        cu_kv_seqlens=cu_kv_seqlens,
        fmha_scheduler_counter=fmha_scheduler_counter,
        mla_bmm1_scale=mla_bmm1_scale,
        mla_bmm2_scale=mla_bmm2_scale,
        quant_q_buffer=quant_q_buffer,
        helix_v_up=False,
        **kwargs,
    )
    fused_q = None
    assert (
        attn_out_latent.shape[0] == q.shape[0]
        and attn_out_latent.shape[1] == self.num_heads_tp_cp * self.kv_lora_rank
    )
    attn_out_latent = attn_out_latent.view([-1, self.num_heads_tp_cp, self.kv_lora_rank])
    attn_output = output.view([num_tokens, self.num_heads_tp_cp, self.v_head_dim])
    self._bmm_bf16_out(
        attn_out_latent.transpose(0, 1),
        self.v_b_proj,
        self.v_b_proj.transpose(1, 2),
        attn_output.transpose(0, 1),
        self._locality_domain_v_b_proj_shards,
    )
    return output


def enable_rope_ahead_of_wuk(model: torch.nn.Module) -> int:
    """Route ``forward_absorption_generation`` of every MLA module of ``model`` (MTP layers included) through
    ``_forward_absorption_generation_qrope``; returns how many. The static checks run on the first call."""
    count = 0
    for module in model.modules():
        if isinstance(module, MLA) and getattr(module, "_stream_bmm_on", False):
            module.forward_absorption_generation = types.MethodType(
                _forward_absorption_generation_qrope, module
            )
            module._sm_kv_early_ok = True  # fork_kv_half's stash has a consumer
            module._sm_kv_events = (torch.cuda.Event(), torch.cuda.Event())
            count += 1
    return count


__all__ = ["enable_rope_ahead_of_wuk"]
