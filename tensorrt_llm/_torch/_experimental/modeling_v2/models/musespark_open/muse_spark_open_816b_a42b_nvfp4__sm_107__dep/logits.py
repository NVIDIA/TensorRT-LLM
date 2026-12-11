# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dep_logits_bf16``: the target LM head's BF16 logits go straight into the soft-cap kernel.

The built-in target logits processor (``MuseSparkOpenLogitsProcessor``) widens the LM head's
BF16 logits to FP32 in a copy of its own (``LogitsProcessor.forward``'s ``logits.float()``) and
then runs ``soft_capped_logits`` on that copy. The soft-cap kernel loads its input with
``.to(tl.float32)``, and widening BF16 to FP32 is exact, so handing it the BF16 logits gives the
same FP32 result without the copy: on a DEP rank's decode step that copy is one full pass over
``rows x vocabulary`` FP32 values (the largest elementwise launch of the step). Off CUDA, or for
non-contiguous logits, ``soft_capped_logits`` runs the torch chain, which widens first, as
before.

``DepLogitsBf16`` is a mixin re-classed in front of the processor's class; its ``forward`` is
``LogitsProcessor.forward`` (the row selection when context logits are not returned, then the
LM head) followed by the soft cap, without the separate widening. The T path's split sampler
(``t_path``) replaces this processor's forward with its own; the two do not install together.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

#: The built-in target logits processor the mixin goes in front of.
BUILTIN_PROCESSOR = "MuseSparkOpenLogitsProcessor"


class DepLogitsBf16:
    """``MuseSparkOpenLogitsProcessor`` mixin: the LM head's logits into the soft cap unwidened."""

    #: ``soft_capped_logits`` (``tensorrt_llm._torch.modules.logit_soft_cap``), set by ``install``.
    _dep_soft_cap: Optional[Callable] = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head,
        attn_metadata,
        return_context_logits: bool = False,
    ) -> torch.Tensor:
        if not return_context_logits:
            if attn_metadata is not None:
                last_tokens = torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
                hidden_states = hidden_states[last_tokens]
            else:
                hidden_states = hidden_states[-1]
        logits = lm_head(hidden_states)
        return self._dep_soft_cap(logits, self.logit_multiplier, self.soft_cap)


_CLASSES: dict = {}


def _with_mixin(base: type) -> type:
    """``base`` with ``DepLogitsBf16`` in front, one class per base."""
    if issubclass(base, DepLogitsBf16):
        return base
    if base not in _CLASSES:
        _CLASSES[base] = type(
            "DepLogitsBf16Over" + base.__name__, (DepLogitsBf16, base), {"__module__": __name__}
        )
    return _CLASSES[base]


def refusal(llm, split_sampler_selected: bool) -> Optional[str]:
    """Why ``install`` cannot re-class ``llm``'s target logits processor, or None."""
    if split_sampler_selected:
        return "the T path's split sampler (MUSESPARK_OPEN_DEP_T_PATH) replaces this processor"
    processor = getattr(llm, "logits_processor", None)
    if processor is None or type(processor).__name__ != BUILTIN_PROCESSOR:
        return f"the target logits processor is {type(processor).__name__}"
    return None


def install(llm, split_sampler_selected: bool, soft_cap: Callable) -> None:
    """Re-class ``llm``'s target logits processor with ``DepLogitsBf16``.

    ``soft_cap`` is ``soft_capped_logits``. Idempotent.

    Raises:
        ValueError: as ``refusal``; nothing changes then.
    """
    processor = getattr(llm, "logits_processor", None)
    if isinstance(processor, DepLogitsBf16):
        return
    reason = refusal(llm, split_sampler_selected)
    if reason is not None:
        raise ValueError(f"[musespark_open dep] dep_logits_bf16 cannot install: {reason}")
    processor.__class__ = _with_mixin(type(processor))
    processor._dep_soft_cap = soft_cap
