# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 attention-residual mix with the residual add and the next RMSNorm fused (CuTe DSL ``AttnResMixKernel`` up
to 64 tokens, ``AttnResMixPipeKernel`` above)."""

from typing import Optional, Tuple, Union

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ... import fgs
from ...kernels.norm.attn_res_mix import attn_res_mix as _attn_res_mix

HIDDEN = 7168
#: Most candidates the kernels take (snapshots + the running prefix).
MAX_CANDIDATES = 12

_DECODE_ROWS = (1, 2, 16, 17, 63, 64, 65, 127, 128)
_PREFILL_ROWS = (213, 8192, 8256)
#: Up to this many tokens the norm rounds twice, as the engine's fused C++ kernel does; above, once, as FlashInfer
#: RMSNorm does.
KIMI_NORM_MAX_TOKENS = 1


def _norm_mode(tokens: int) -> str:
    return "kimi" if tokens <= KIMI_NORM_MAX_TOKENS else "flashinfer"


def _cell(why: str, tokens: int, candidates: int, **spec) -> Cell:
    base = dict(tokens=tokens, candidates=candidates, add=True, build="default")
    base.update(spec)
    return Cell(why=why, spec=base)


def _byte_span(t: torch.Tensor) -> Tuple[int, int]:
    """Start and end (exclusive) addresses of the bytes from the first to the last element of ``t``."""
    last = sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
    return t.data_ptr(), t.data_ptr() + (last + 1) * t.element_size()


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    (a0, a1), (b0, b1) = _byte_span(a), _byte_span(b)
    return a0 < b1 and b0 < a1


class AttnResMix(OpWrapper):
    """Mix each token's N = K + 1 candidates and normalize the mix; returns ``out`` or ``(updated, out)``.

    The candidates are the K rows of ``bank`` [K, M, H], then the prefix: ``prefix`` [M, H], or
    ``bf16(prefix + addend)`` with ``addend``, which is also stored to ``updated``. Each candidate's logit is
    ``rsqrt(mean(v^2) + eps) * sum(v * rms_weight * res_weight)``; the softmax of the logits weights the candidates
    and the mix is rounded to BF16. ``out`` is the RMSNorm of the mix with ``out_norm_weight``:
    ``bf16(f32(bf16(x * rstd)) * w)`` up to ``KIMI_NORM_MAX_TOKENS`` tokens, one rounding above.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        *(
            _cell(
                f"M={tokens}, N={n}: register kernel up to 64 rows, pipe kernel above"
                + ("; the norm rounds twice" if tokens <= KIMI_NORM_MAX_TOKENS else ""),
                tokens,
                n,
            )
            for tokens in _DECODE_ROWS + _PREFILL_ROWS
            for n in (2, 5, 9)
        ),
        *(
            _cell(f"M={tokens}, N={n}: snapshot layer (no add)", tokens, n, add=False)
            for tokens, n in ((1, 2), (16, 9), (300, 3), (8192, 9))
        ),
        _cell("M=1, N=12: the most candidates the kernels take", 1, 12),
        *(
            _cell(
                f"M={tokens}: FGS producer of the attention input (x_norm slot), no -0.0 stored",
                tokens,
                n,
                build="producer",
            )
            for tokens, n in ((1, 2), (8, 5), (64, 9))
        ),
        *(
            _cell(
                f"M={tokens}: pre-MoE mix as FGS producer, re-arms the previous mix slot ({rows})",
                tokens,
                n,
                build="producer_rearm",
                rearm_rows=rows,
            )
            for tokens, n, rows in ((1, 3, "rows"), (16, 5, "word"), (64, 9, "rows"))
        ),
        *(
            _cell(
                f"M={tokens}: pre-MoE mix as FGS consumer of a ready attention output",
                tokens,
                n,
                build="consumer",
                add=add,
            )
            for tokens, n, add in ((1, 2, True), (16, 9, False), (16, 5, True))
        ),
        _cell(
            "M=8: FGS consumer and producer in one launch (MLA attn_o slot into the mix slot)",
            8,
            5,
            build="consumer_producer_rearm",
            rearm_rows="rows",
        ),
        *(
            _cell(
                f"M={tokens}: pre-MoE mix as FGS consumer, bank and prefix rows from armed slots",
                tokens,
                n,
                build="consumer_rows",
                add=add,
            )
            for tokens, n, add in ((1, 3, False), (16, 5, True))
        ),
        _cell(
            "M=8: pre-attention mix stores updated into an armed slot, no -0.0 stored",
            8,
            5,
            build="pzo_updated",
        ),
    )
    note = """
    Every tensor is BF16, contiguous and 16-byte aligned; H = 7168 and
    2 <= N <= 12. bank may be a slice of a larger snapshot buffer; updated may
    be the next slot of that buffer. Fast-math rsqrt, softmax and reciprocal
    and the reduction order differ from torch in the last bits; each build is
    deterministic.

    The register kernel runs one token per 7-CTA (M <= 16) or 4-CTA cluster;
    above 64 tokens persistent CTAs stream the rows through a shared-memory
    ring. fgs_producer (register kernel only) releases its dependents at entry
    and stores whole 16-byte chunks through TMA, -0.0 mapped to +0.0.
    rearm_prev = (prev, rows, prev_rows) then stores -0.0 over the first M rows
    of prev (or prev_rows[0] rows) and M into rows, after its own stores.
    fgs_consumer reads the attention output (addend, else prefix) while its
    producer runs: TMA report_valid in the register kernel, a software poll in
    the pipe kernel; fgs_counters (int32 [4]) counts the re-reads.
    fgs_check_rows (register consumer) also lands the bank and prefix rows,
    then armed slots, by TMA report_valid; fgs_pzo_updated (register kernel)
    stores updated, an armed slot row, with -0.0 mapped to +0.0.
    Every build computes the same values. ARCHS lists sm_107 only: the tuning
    is Rubin's and the FGS builds need TMA report_valid.
    """

    def __call__(
        self,
        prefix: torch.Tensor,
        bank: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        eps: float,
        *,
        out_norm_weight: torch.Tensor,
        out_norm_eps: float,
        addend: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        updated: Optional[torch.Tensor] = None,
        fgs_consumer: bool = False,
        fgs_producer: bool = False,
        fgs_counters: Optional[torch.Tensor] = None,
        rearm_prev: Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
        fgs_check_rows: bool = False,
        fgs_pzo_updated: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        return _attn_res_mix(
            prefix,
            bank,
            res_weight,
            rms_weight,
            eps,
            addend=addend,
            out_norm_weight=out_norm_weight,
            out_norm_eps=out_norm_eps,
            norm_mode=_norm_mode(prefix.shape[0]),
            out=out,
            updated=updated,
            fgs_consumer=fgs_consumer,
            fgs_producer=fgs_producer,
            fgs_counters=fgs_counters,
            rearm_prev=rearm_prev,
            fgs_spin_limit=fgs.SPIN_LIMIT,
            fgs_check_rows=fgs_check_rows,
            fgs_pzo_updated=fgs_pzo_updated,
        )

    def reference(
        self,
        prefix: torch.Tensor,
        bank: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        eps: float,
        *,
        out_norm_weight: torch.Tensor,
        out_norm_eps: float,
        addend: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        updated: Optional[torch.Tensor] = None,
        fgs_consumer: bool = False,
        fgs_producer: bool = False,
        fgs_counters: Optional[torch.Tensor] = None,
        rearm_prev: Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
        fgs_check_rows: bool = False,
        fgs_pzo_updated: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """FP32 mix, one BF16 rounding of the mix and of the norm (two up to ``KIMI_NORM_MAX_TOKENS`` tokens);
        ``fgs_consumer``, ``fgs_counters`` and ``fgs_check_rows`` only schedule."""
        M, H = prefix.shape
        last = prefix if addend is None else (prefix.float() + addend.float()).to(torch.bfloat16)
        q = rms_weight.float() * res_weight.float()
        mix = torch.empty(M, H, dtype=torch.bfloat16, device=prefix.device)
        bank = bank.reshape(-1, M, H)
        for start in range(0, M, 1024):
            rows = slice(start, start + 1024)
            v = torch.cat((bank[:, rows], last[rows].unsqueeze(0))).float()
            logits = torch.rsqrt(v.square().mean(-1) + eps) * (v * q).sum(-1)
            mix[rows] = (torch.softmax(logits, 0).unsqueeze(-1) * v).sum(0).to(torch.bfloat16)
        x = mix.float()
        rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + out_norm_eps)
        if _norm_mode(M) == "kimi":
            y = (x * rstd).to(torch.bfloat16).float() * out_norm_weight.float()
        else:
            y = x * rstd * out_norm_weight.float()
        y = y.to(torch.bfloat16)
        if fgs_producer:
            y = torch.where(y == 0, torch.zeros_like(y), y)
        if fgs_producer or fgs_pzo_updated:
            last = torch.where(last == 0, torch.zeros_like(last), last)
        if out is not None:
            out.copy_(y)
            y = out
        if rearm_prev is not None:
            prev, rows_word, prev_rows = rearm_prev
            count = M if prev_rows is None else int(prev_rows[0])
            prev[:count].view(torch.int16).fill_(-0x8000)
            rows_word.fill_(M)
        if addend is None:
            return y
        if updated is not None:
            updated.copy_(last)
            last = updated
        return last, y

    def is_valid(
        self,
        prefix: torch.Tensor,
        bank: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        eps: float,
        *,
        out_norm_weight: torch.Tensor,
        out_norm_eps: float,
        addend: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        updated: Optional[torch.Tensor] = None,
        fgs_consumer: bool = False,
        fgs_producer: bool = False,
        fgs_counters: Optional[torch.Tensor] = None,
        rearm_prev: Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
        fgs_check_rows: bool = False,
        fgs_pzo_updated: bool = False,
    ) -> None:
        M, H = prefix.shape
        assert H == HIDDEN, f"hidden size {H}: the kernels are built for {HIDDEN}"
        if fgs_consumer:
            # The consumer may start before its producer ends: outputs must not alias its inputs.
            attn = addend if addend is not None else prefix
            written = (out, updated) if addend is not None else (out,)
            for t in written:
                assert t is None or not _overlaps(t, attn), "an output overlaps the input"


attn_res_mix = AttnResMix()
