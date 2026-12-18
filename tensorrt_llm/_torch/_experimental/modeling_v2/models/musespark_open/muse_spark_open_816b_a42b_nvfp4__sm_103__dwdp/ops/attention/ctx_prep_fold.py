# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``MUSESPARK_OPEN_CTX_PREP_FOLD`` (default off): a context call's pre-attention chain in one launch.

Today every layer of a context pass runs, between the QKV projection and the FMHA, the catalog prep
(``preattn_prep_vec``: Q / K RMSNorm, query pre-scale, RoPE, BF16 out) and the context preprocess
(``thop.trtllm_gen_context_preprocess``: BuildDecoderInfo, then invokeQKVPreprocessing -- Q to e4m3 into the workspace,
K / V to e4m3 into the paged cache). With the knob, the prep is skipped (``preprocess_qkv`` hands the attention an
unwritten placeholder of the prep output's shape and the gate as a view of the projection, as ``prep_gate_inplace``
does) and the preprocess call is stood down for the one call (the ``thop`` of ``flashinfer_trtllm_gen`` swapped, as the
gen lever ``prep_append_fold`` does): ``ctx_prep_fold_kernel`` reads the raw projection and writes the bytes the
preprocess would (Q e4m3 in the workspace Q buffer, K / V e4m3 at the absolute token index kv_len - q_len + t, i.e.
block_tables[b][pos // 32] slot pos % 32, also on the sliding-window layers: their call passes cyclic window 2048, but
the served bytes sit at the absolute place and the evicted columns hold -1; the cumulative lengths, the
FMHA scale words, the tile counter), and the swap returns the same 12 outputs (workspace views, the pool / block-table
views of ``build_trtllm_gen_kv_cache_metadata``, max lengths, window_left).

Any call the swap cannot vouch for (``mismatch``) runs the prep for real and then the real preprocess with its output;
a call whose attention never reached the preprocess (another FMHA library) is run again on the real prep's output, so
the K / V and output it wrote from the placeholder are rewritten (counted, warned once).

``MUSESPARK_OPEN_CTX_PREP_FOLD=shadow``: the served path runs unchanged (real prep, real preprocess); after the real
preprocess, the fold runs over the same buffers and its bytes are compared with the call's: Q (the workspace Q buffer),
the K / V pages the call wrote, cu_q / cu_kv, bmm1 / bmm2; then the served bytes are put back (observational). Counters
per call; a mismatch logs the first few with byte counts.
"""

from __future__ import annotations

import contextlib
import os
from typing import Optional

import torch

from tensorrt_llm.logger import logger

ENV = "MUSESPARK_OPEN_CTX_PREP_FOLD"
#: Fewest rows a folded call has: above ``preattn_prep_vec``'s kernel switch (512), where ``prep_gate_inplace`` hands
#: the gate as a view of the projection.
MIN_ROWS = 513
#: The ``trtllm_gen_context_preprocess`` positional arity of the served ``flashinfer_trtllm_gen.run_context``.
NARGS = 44
TAG = "[DD ctx_prep_fold]"
#: The KV token index modulus the kernel applies: none (absolute index; see the module note).
ABSOLUTE = 1 << 30
#: Rows per program and warps (tuned on GB300: 64 x 4 and 32 x 2 fastest, every config bitwise; 16,384 rows 0.153 ms).
BLOCK_ROWS, WARPS = 64, 4


def mode() -> str:
    v = os.environ.get(ENV, "0").strip().lower()
    return {"1": "fold", "fold": "fold", "shadow": "shadow"}.get(v, "off")


class CtxFolded:
    __slots__ = (
        "qkv",
        "positions",
        "cos_sin",
        "eps",
        "q_scale",
        "hq",
        "hkv",
        "placeholder",
        "consumed",
        "fallback",
        "layer",
        "shadow",
        "prep_out",
    )

    def __init__(self, **kw):
        self.consumed = False
        self.fallback = None
        self.prep_out = None
        for k, v in kw.items():
            setattr(self, k, v)


class _CtxThop:
    """``flashinfer_trtllm_gen``'s ``thop`` for one call: the context preprocess answered by the fold."""

    def __init__(self, real, fold: "CtxPrepFold", folded: CtxFolded):
        self._real = real
        self._fold = fold
        self._folded = folded

    def __getattr__(self, name):
        return getattr(self._real, name)

    def trtllm_gen_context_preprocess(self, *args, **kwargs):
        fold, folded = self._fold, self._folded
        if not fold.ours(folded, args):  # not this call's input: the real op, untouched
            return self._real.trtllm_gen_context_preprocess(*args, **kwargs)
        reason = "a second call" if folded.consumed else fold.mismatch(folded, args, kwargs)
        if reason is not None:
            folded.fallback = reason
            out = fold.real_prep(folded)
            return self._real.trtllm_gen_context_preprocess(out, *args[1:], **kwargs)
        folded.consumed = True
        if folded.shadow:
            return fold.run_shadow(self._real, folded, args)
        return fold.run(folded, args)


class CtxPrepFold:
    """Shared by every attention module that runs ``preattn_prep_vec`` with the gate in place."""

    def __init__(self, how: str) -> None:
        from tensorrt_llm._torch.attention.backends.fmha import flashinfer_trtllm_gen as fi_gen
        from tensorrt_llm.bindings.internal import thop

        from .ctx_prep_fold_kernel import ctx_prep_fold as kernel

        self.fi = fi_gen
        self.thop = thop
        self.kernel = kernel
        self.shadow = how == "shadow"
        self.counts = {
            "folded": 0,
            "consumed": 0,
            "fallback": 0,
            "unconsumed": 0,
            "declined": 0,
            "shadow_calls": 0,
            "shadow_mismatch": 0,
        }
        self._layout = {}
        self._layout_nargs = None
        self._logged = set()
        logger.info(
            f"{TAG} {ENV}={os.environ.get(ENV)}: context calls of >= {MIN_ROWS} rows run "
            f"the prep and the context "
            f"preprocess's Q / K / V / metadata writes as one launch "
            f"({'SHADOW: served path unchanged, bytes compared' if self.shadow else 'FOLD'})"
        )

    # ------------------------------------------------------------------ decisions (host only)
    def decline(self, attention, qkv: torch.Tensor, position_ids, md) -> Optional[str]:
        rows = qkv.shape[0] if qkv.dim() == 2 else -1
        if rows < MIN_ROWS:
            return "rows"
        if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            return "capture"
        if getattr(md, "num_generations", 1) != 0 or getattr(md, "num_contexts", 0) != getattr(
            md, "num_seqs", -1
        ):
            return "not a pure context step"
        if int(getattr(md, "num_ctx_tokens", -1)) != rows:
            return "rows other than the step's context tokens"
        if getattr(md, "is_cross", False) or getattr(md, "kv_cache_block_offsets", None) is None:
            return "no paged KV"
        if attention._d8_prep_gate_inplace is not True or attention._d8_swaf_call is not None:
            return "prep not in place"
        if getattr(attention, "attn_backend", None) != "TRTLLM" or attention.head_dim != 64:
            return "backend"
        if (
            qkv.dtype != torch.bfloat16
            or qkv.stride(-1) != 1
            or qkv.shape[1] != 2 * (attention.q_size + attention.kv_size)
        ):
            return "projection"
        if not attention.skip_rope:
            cs = attention.rotary_emb.rotary_cos_sin
            if (
                position_ids is None
                or position_ids.numel() != rows
                or cs is None
                or cs.dtype != torch.float32
                or not cs.is_contiguous()
            ):
                return "rope operands"
        return None

    def prep(self, attention, qkv: torch.Tensor, position_ids):
        """``(placeholder, gate, folded)``: nothing launched."""
        rows = qkv.shape[0]
        hq, hkv = attention.num_heads, attention.num_key_value_heads
        rope = not attention.skip_rope
        placeholder = torch.empty((rows, (hq + 2 * hkv) * 64), dtype=qkv.dtype, device=qkv.device)
        gate = qkv[:, : 2 * hq * 64].view(rows, hq, 128)[:, :, 64:]
        folded = CtxFolded(
            qkv=qkv,
            positions=position_ids.reshape(-1) if rope else None,
            cos_sin=attention.rotary_emb.rotary_cos_sin if rope else None,
            eps=attention.q_norm.variance_epsilon,
            q_scale=attention.scale_query_by,
            hq=hq,
            hkv=hkv,
            placeholder=placeholder,
            layer=attention.layer_idx,
            shadow=self.shadow,
        )
        self.counts["folded"] += 1
        if self.shadow:  # the served prep runs as today; its output is the attention's input
            folded.prep_out = self.real_prep(folded)
            return folded.prep_out, gate, folded
        return placeholder, gate, folded

    def real_prep(self, folded: CtxFolded) -> torch.Tensor:
        """The served prep's BF16 output for the call (``preattn_prep_vec``, gate in place)."""
        if folded.prep_out is not None:
            return folded.prep_out
        from .preattn_prep_vec import preattn_prep_vec

        out, _gate = preattn_prep_vec(
            folded.qkv,
            folded.cos_sin,
            folded.positions,
            folded.hq,
            folded.hkv,
            folded.eps,
            folded.q_scale,
            False,
            gate_inplace=True,
        )
        folded.prep_out = out
        return out

    def scope(self, folded: CtxFolded):
        fi = self.fi

        @contextlib.contextmanager
        def swapped():
            real = fi.thop
            fi.thop = _CtxThop(real, self, folded)
            try:
                yield
            finally:
                fi.thop = real

        return swapped()

    # ------------------------------------------------------------------ the call
    @staticmethod
    def ours(folded: CtxFolded, args) -> bool:
        """Whether the call's input is this call's (the placeholder, or the real prep's output in shadow mode)."""
        want = folded.prep_out if folded.shadow else folded.placeholder
        x = args[0] if args else None
        return (
            isinstance(x, torch.Tensor)
            and want is not None
            and x.data_ptr() == want.data_ptr()
            and tuple(x.shape) == tuple(want.shape)
        )

    def mismatch(self, folded: CtxFolded, args, kwargs) -> Optional[str]:
        from tensorrt_llm.quantization.mode import QuantMode

        if kwargs or len(args) != NARGS:
            return f"{len(args)} positional / {len(kwargs)} keyword arguments"
        rows = folded.qkv.shape[0]
        mode_ = QuantMode(int(args[19]))
        checks = (
            (int(args[22]) != rows, "num_tokens"),
            (
                int(args[14]) != folded.hq or int(args[15]) != folded.hkv or int(args[16]) != 64,
                "heads",
            ),
            (int(args[17]) != 32, "page"),
            (not mode_.has_fp8_kv_cache() or mode_.has_fp4_kv_cache(), "not an FP8 cache"),
            (int(args[31]) != 0, "a rotary preprocess"),
            (int(args[34]) != 0, "chunked attention"),
            (args[35] is not True, "not FP8 context FMHA"),
            (bool(args[37]), "MLA"),
            (args[41] is not True, "no KV metadata"),
            (args[42] is not None or bool(args[43]), "cross"),
            (args[9] is not None, "an output scale"),
            (args[12] is not None, "mrope"),
            (int(args[40]) != 2, "kv factor"),
            (int(args[21]) <= 0, "cyclic window"),
            (
                int(args[25]) > int(args[4].shape[-1]) * int(args[17]),
                "a block table narrower than the KV length",
            ),
        )
        for failed, why in checks:
            if failed:
                return why
        return None

    def _layout_for(self, batch: int, rows: int, hq: int, rot: int, dtype) -> dict:
        key = (batch, rows, hq, rot, dtype)
        lay = self._layout.get(key)
        if lay is None:
            f = self.thop.get_trtllm_gen_context_workspace_layout
            base = (dtype, batch, rows, hq, 64, rot, True, True)
            try:
                lay = dict(f(*base))
            except TypeError:
                lay = dict(f(*base, False))
            self._layout[key] = lay
        return lay

    def outputs(self, folded: CtxFolded, args):
        """The 12 outputs of the real call for ``args`` (views; nothing launched) and the kernel's operands."""
        workspace, seq_lens, ctx_lens = args[1], args[2], args[3]
        offsets, pool_ptrs, pool_map = args[4], args[5], args[6]
        layer, hq, hkv, page = int(args[13]), int(args[14]), int(args[15]), int(args[17])
        quant_mode, cyclic = int(args[19]), int(args[21])
        rows, batch, max_q, max_kv = int(args[22]), int(args[23]), int(args[24]), int(args[25])
        rot, total_blocks, kv_factor = int(args[26]), int(args[39]), int(args[40])
        dtype = folded.qkv.dtype
        lay = self._layout_for(batch, rows, hq, rot, dtype)
        ws = workspace.view(torch.uint8).reshape(-1)

        def view(off, size, dt):
            return ws[int(lay[off]) : int(lay[off]) + int(lay[size])].view(dt)

        q = ws[int(lay["q_buf_offset"]) : int(lay["q_buf_offset"]) + rows * hq * 64].view(
            torch.float8_e4m3fn
        )
        q = q.view(rows, hq, 64)
        bmm1 = view("fmha_bmm1_scale_offset", "fmha_bmm1_scale_size", torch.float32)
        bmm2 = view("fmha_bmm2_scale_offset", "fmha_bmm2_scale_size", torch.float32)
        cu_q = view("cu_q_seqlens_offset", "cu_seqlens_size", torch.int32)
        cu_kv = view("cu_kv_seqlens_offset", "cu_seqlens_size", torch.int32)
        tile = ws[
            int(lay["fmha_tile_counter_offset"]) : int(lay["fmha_tile_counter_offset"]) + 4
        ].view(torch.int32)
        fws = ws[
            int(lay["trtllm_gen_workspace_offset"]) : int(lay["trtllm_gen_workspace_offset"])
            + int(lay["trtllm_gen_workspace_size"])
        ]
        kv_pool, tables, kv_scale_pool = self.thop.build_trtllm_gen_kv_cache_metadata(
            pool_ptrs,
            pool_map,
            offsets,
            layer,
            hkv,
            page,
            64,
            kv_factor,
            total_blocks,
            quant_mode,
            0,
            batch,
            dtype,
        )
        window_left = cyclic - 1 if 0 < cyclic < max_kv else -1
        outs = (
            q,
            kv_pool,
            tables,
            kv_scale_pool,
            bmm1,
            bmm2,
            fws,
            cu_q,
            cu_kv,
            max_q,
            max_kv,
            window_left,
        )
        return outs, (seq_lens, ctx_lens, batch, cyclic, tile)

    def launch(self, folded: CtxFolded, args, outs, extra):
        q, kv_pool, tables = outs[0], outs[1], outs[2]
        seq_lens, ctx_lens, batch, cyclic, tile = extra
        self.kernel(
            folded.qkv,
            folded.cos_sin,
            folded.positions,
            ctx_lens,
            kv_lens=seq_lens,
            batch=batch,
            block_tables=tables,
            pool=kv_pool,
            q8=q,
            num_q_heads=folded.hq,
            num_kv_heads=folded.hkv,
            eps=folded.eps,
            q_scale=folded.q_scale,
            cyc=ABSOLUTE,
            scale_orig_quant=args[7],
            scale_quant_orig=args[8],
            meta=(outs[7], outs[8], outs[4], outs[5], tile),
            bmm1_host=float(args[32]),
            block=BLOCK_ROWS,
            warps=WARPS,
        )

    def run(self, folded: CtxFolded, args):
        outs, extra = self.outputs(folded, args)
        self.launch(folded, args, outs, extra)
        return outs

    def run_shadow(self, real, folded: CtxFolded, args):
        """The real preprocess, then the fold's bytes compared with it (and written over it)."""
        outs = real.trtllm_gen_context_preprocess(*args)
        mine, extra = self.outputs(folded, args)
        seq_lens, ctx_lens, batch, cyclic, _tile = extra
        q_ref = (
            outs[0].reshape(-1).view(torch.uint8)[: folded.qkv.shape[0] * folded.hq * 64].clone()
        )
        b1_ref, b2_ref = outs[4].clone(), outs[5].clone()
        cq_ref, ckv_ref = outs[7][: batch + 1].clone(), outs[8][: batch + 1].clone()
        tables = outs[2]
        # the pages the call wrote: host lengths (one sync per shadow call)
        ql = ctx_lens[:batch].tolist()
        kl = seq_lens[:batch].tolist()
        cols_b, cols_c = [], []
        for b in range(batch):
            for c in range((kl[b] - ql[b]) // 32, (kl[b] - 1) // 32 + 1):
                cols_b.append(b)
                cols_c.append(c)
        ib = torch.tensor(cols_b, device=tables.device, dtype=torch.long)
        ic = torch.tensor(cols_c, device=tables.device, dtype=torch.long)
        blocks = torch.cat([tables[ib, 0, ic], tables[ib, 1, ic]]).long()
        pool_u8 = outs[1].view(torch.uint8)
        pages_ref = pool_u8.index_select(0, blocks)
        if mine[1].data_ptr() != outs[1].data_ptr() or not torch.equal(mine[2], outs[2]):
            raise RuntimeError(
                f"{TAG} shadow: the pool / block-table views differ from the real call's"
            )
        self.launch(folded, args, mine, extra)
        q_new = mine[0].reshape(-1).view(torch.uint8)
        pages_new = pool_u8.index_select(0, blocks)
        diff = {
            "q": int((q_new != q_ref).sum()),
            "kv": int((pages_new != pages_ref).sum()),
            "bmm1": int((mine[4].view(torch.int32) != b1_ref.view(torch.int32)).sum()),
            "bmm2": int((mine[5].view(torch.int32) != b2_ref.view(torch.int32)).sum()),
            "cu": int(
                (mine[7][: batch + 1] != cq_ref).sum() + (mine[8][: batch + 1] != ckv_ref).sum()
            ),
            "meta": [
                outs[9] == mine[9],
                outs[10] == mine[10],
                outs[11] == mine[11],
                outs[3] is None and mine[3] is None,
                outs[6].data_ptr() == mine[6].data_ptr(),
            ],
        }
        # observational: the served bytes are put back (the call proceeds on the real preprocess's state)
        pool_u8.index_copy_(0, blocks, pages_ref)
        q_new.copy_(q_ref)
        mine[4].copy_(b1_ref)
        mine[5].copy_(b2_ref)
        mine[7][: batch + 1].copy_(cq_ref)
        mine[8][: batch + 1].copy_(ckv_ref)
        self.counts["shadow_calls"] += 1
        bad = any(diff[k] for k in ("q", "kv", "bmm1", "bmm2", "cu")) or not all(diff["meta"])
        if bad:
            self.counts["shadow_mismatch"] += 1
            if self.counts["shadow_mismatch"] <= 8:
                logger.warning(
                    f"{TAG} shadow MISMATCH layer {folded.layer} rows {folded.qkv.shape[0]} batch {batch} "
                    f"cyclic {cyclic} max_kv {outs[10]}: {diff}"
                )
        n = self.counts["shadow_calls"]
        if n in (1, 10, 100) or n % 1000 == 0:
            logger.info(
                f"{TAG} shadow: {n} calls compared, {self.counts['shadow_mismatch']} with a differing byte "
                f"(last: layer {folded.layer} rows {folded.qkv.shape[0]} batch {batch} cyclic {cyclic} "
                f"window_left {outs[11]} pages {len(cols_b)})"
            )
        return outs

    def after(self, folded: CtxFolded) -> None:
        if folded.fallback is not None:
            self.counts["fallback"] += 1
            if folded.fallback not in self._logged:
                self._logged.add(folded.fallback)
                logger.warning(
                    f"{TAG} fallback ({folded.fallback}): the prep and the real preprocess ran"
                )
        elif folded.consumed:
            self.counts["consumed"] += 1
            if self.counts["consumed"] == 1:
                logger.info(
                    f"{TAG} first folded call consumed (layer {folded.layer}, {folded.qkv.shape[0]} rows)"
                )
        if self.counts["folded"] in (62, 620) or self.counts["folded"] % 6200 == 0:
            logger.info(f"{TAG} counts {self.counts}")

    def unconsumed(self, folded: CtxFolded) -> None:
        self.counts["unconsumed"] += 1
        if "unconsumed" not in self._logged:
            self._logged.add("unconsumed")
            logger.warning(
                f"{TAG} the attention of layer {folded.layer} did not reach the context preprocess after a "
                "folded prep: the call ran again on the real prep (K / V / output rewritten)"
            )

    def declined(self, reason: str) -> None:
        self.counts["declined"] += 1
        if reason not in self._logged and reason != "rows":
            self._logged.add(reason)
            logger.info(f"{TAG} declined: {reason}")
