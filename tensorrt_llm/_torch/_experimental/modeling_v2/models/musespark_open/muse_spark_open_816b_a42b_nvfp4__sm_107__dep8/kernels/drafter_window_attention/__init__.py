# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen lever ``drafter_window_attention``: the DFlash drafter's windowed block attention on the TEP target's window ops.

The image drafter (``DFlashForCausalLM``, VANILLA backend) calls its block attention through one attribute,
``_dflash_flash_attention`` (FlashAttention-2's ``flash_attn_with_kvcache``, set when the drafter is built). Its
windowed layers (DFlash 2: every layer, a two-sided 2,047-key window) are not GQA-packed, so FA2 re-reads the window
once per query head, and its split heuristic sizes from the arena capacity. The TEP4 target serves the same drafter
through ``ops/spec/dflash_window_attention`` (one request) and ``dflash_window_attention_wide`` (33..1,024 block rows:
5..128 requests at K = 7) of ``muse_spark_open_816b_a42b_nvfp4__sm_103__tep`` (its fast paths ``drafter_block_decode``
first part and ``wide_drafter_window_attention``); this lever routes the DEP8 drafter's calls to the same two ops,
imported from that target unchanged.

``DrafterWindowAttention`` replaces the attribute: a call the ops take (the image's keywords only, non-causal, a
bounded left window, the ops' geometry and operand checks) runs the wide op at ``WIDE_ROWS`` block rows and the
one-request op below; every other call goes to the wrapped built-in function argument for argument. The choice reads
shapes, dtypes and strides only (CUDA-graph safe, rank-local: no collective). Works on the in-place arena's
one-column-stride view (``speculative/dflash.py`` ``_init_ctx_inplace``): the ops index the cache by
``cache_batch_idx`` x the view's row stride.

Values: not bitwise FA2 (different split boundaries; the query heads of a KV head packed in one tile). The TEP target's
gate, kept: against a float64 evaluation of the same BF16 inputs, max error within one ulp of the row scale above
FA2's own and mean error within 10 % of it (at the DEP8 shape: B 16 / 24 / 32, max 1.97e-4 vs FA2
1.96e-4, mean 2.22e-5 vs 2.25e-5). Time per verify step (5 drafter layers, graph replay): B 24 1.61 -> 0.345 ms.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Optional

import torch

#: The package of the sm103 TEP target, whose window ops this lever calls unchanged.
TEP_PACKAGE = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep"
)
#: Block rows (requests x block) the wide op takes: its fast path's band (5..128 requests at K = 7).
WIDE_ROWS = (33, 1024)
#: The keywords the image drafter passes (``modeling_dflash`` ``dflash_forward``); any other goes to the built-in.
_KEYWORDS = frozenset(
    {"q", "k_cache", "v_cache", "cache_seqlens", "cache_batch_idx", "causal", "window_size"}
)


def ops():
    """``(one_request_module, wide_module)``: the TEP target's two window-attention op modules."""
    one = importlib.import_module(TEP_PACKAGE + ".ops.spec.dflash_window_attention")
    wide = importlib.import_module(TEP_PACKAGE + ".ops.spec.dflash_window_attention_wide")
    return one, wide


class DrafterWindowAttention:
    """``flash_attn_with_kvcache`` for the DFlash drafter, windowed block calls on the TEP window ops."""

    def __init__(self, builtin: Callable[..., torch.Tensor], enable_pdl: bool) -> None:
        self.builtin = builtin
        self.enable_pdl = bool(enable_pdl)
        self._one, self._wide = ops()
        #: Calls per op (host-side counters; the first call of each logs the engagement line).
        self.calls = {"wide": 0, "one": 0, "builtin": 0}

    def choice(
        self, q, k_cache, v_cache, cache_seqlens, cache_batch_idx, causal, window_size, extra
    ) -> str:
        """``"wide"``, ``"one"`` or ``"builtin"`` for a call; shapes, dtypes and strides only."""
        if extra or causal or cache_seqlens is None or cache_batch_idx is None:
            return "builtin"
        window = tuple(window_size)
        rows = q.shape[0] * q.shape[1] if q.dim() == 4 else -1
        if (
            WIDE_ROWS[0] <= rows <= WIDE_ROWS[1]
            and self._wide.wide_unsupported_reason(
                q, k_cache, v_cache, cache_seqlens, cache_batch_idx, window
            )
            is None
        ):
            return "wide"
        if (
            self._one.unsupported_reason(
                q, k_cache, v_cache, cache_seqlens, cache_batch_idx, window
            )
            is None
        ):
            return "one"
        return "builtin"

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_seqlens: Optional[torch.Tensor] = None,
        cache_batch_idx: Optional[torch.Tensor] = None,
        causal: bool = False,
        window_size: tuple = (-1, -1),
        **kwargs: Any,
    ) -> torch.Tensor:
        which = self.choice(
            q, k_cache, v_cache, cache_seqlens, cache_batch_idx, causal, window_size, kwargs
        )
        self.calls[which] += 1
        if self.calls[which] == 1:
            from tensorrt_llm.logger import logger

            from ...dispatch import TAG

            logger.info(
                f"{TAG} dep8 gen lever drafter_window_attention: first {which} call "
                f"(q {tuple(q.shape)}, window {tuple(window_size)}, causal {causal})"
            )
        if which == "builtin":
            return self.builtin(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                cache_seqlens=cache_seqlens,
                cache_batch_idx=cache_batch_idx,
                causal=causal,
                window_size=window_size,
                **kwargs,
            )
        op = (
            self._wide.dflash_window_attention_wide
            if which == "wide"
            else self._one.dflash_window_attention
        )
        return op(
            q,
            k_cache,
            v_cache,
            cache_seqlens,
            cache_batch_idx,
            tuple(window_size),
            None,
            self.enable_pdl,
        )


def wrap(draft_model: Any, enable_pdl: bool) -> Optional[str]:
    """Wrap ``draft_model``'s VANILLA block attention (idempotent). Returns None when it is (now) wrapped, else why
    it cannot be."""
    if getattr(draft_model, "dflash_attention_backend", None) != "VANILLA":
        return (
            f"the drafter's attention backend is "
            f"{getattr(draft_model, 'dflash_attention_backend', None)!r}, not VANILLA"
        )
    attention = getattr(draft_model, "_dflash_flash_attention", None)
    if attention is None:
        return "the drafter has no VANILLA block attention to wrap (it brings its own block decode)"
    if not isinstance(attention, DrafterWindowAttention):
        draft_model._dflash_flash_attention = DrafterWindowAttention(attention, enable_pdl)
    return None
