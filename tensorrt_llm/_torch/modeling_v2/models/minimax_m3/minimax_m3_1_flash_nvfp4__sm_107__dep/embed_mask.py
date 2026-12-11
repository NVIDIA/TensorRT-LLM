# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_EMBED_MASK: the token embedding's out-of-range masking in four launches instead of nine.

Under attention DP the embedding is the full table on every rank (``Embedding`` with ``tp_size`` 1), and its stock
forward (``pre_comm_embedding_ops``) still masks ids outside ``[0, V)`` (the speculative sampler pads with -1):
``get_masked_input_and_mask``'s seven elementwise ops, the gather of ``table[masked id]`` and a ``masked_fill_`` of the
masked rows. The installed forward gathers ``table[clamp(id, 0, V - 1)]`` and zeroes the rows whose clamped id differs
from the id: clamp, gather, compare, ``masked_fill_``. A valid id gathers its row in both forms and an invalid one gives
a zero row in both, so the output is the stock output bit for bit.
"""

from __future__ import annotations

import types
from typing import Optional

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modules.embedding import Embedding
from tensorrt_llm.logger import logger

from .kernels import m31_pre_glue as _pg

_LOGGED: set = set()
#: Whether PRE_GLUE1's kernels were prepared at install (the forward never compiles).
_PRE_GLUE_READY = [False]


def _log_once(outcome: str, detail: str) -> None:
    if (outcome, detail) not in _LOGGED:
        _LOGGED.add((outcome, detail))
        logger.info(f"[M3.1 DEP] DEP_EMBED_MASK {outcome}: {detail}")


def decline_reason(embedding: Optional[torch.nn.Module]) -> Optional[str]:
    """Why ``embedding`` keeps its stock forward, or None if it is the unsharded ``Embedding`` the forward serves."""
    if type(embedding) is not Embedding:
        return f"embedding {type(embedding).__name__}"
    if embedding.tp_size != 1:
        return f"the embedding is sharded over {embedding.tp_size} ranks"
    if embedding.weight.dim() != 2 or embedding.vocab_end_index != embedding.weight.shape[0]:
        return "the embedding table is not the whole vocabulary"
    if "forward" in embedding.__dict__ and not installed(embedding):
        return "its forward is already replaced"
    return None


def _forward(self: Embedding, input: torch.Tensor) -> torch.Tensor:
    """``Embedding.forward`` of an unsharded table: ``table[id]``, a zero row for an id outside ``[0, V)``."""
    if input.dtype not in (torch.int32, torch.int64):
        return Embedding.forward(self, input)
    fused = _pg.embed(input, self.weight) if _PRE_GLUE_READY[0] else None
    if fused is not None:
        _log_once("taken", f"{tuple(input.shape)} ids, one launch (PRE_GLUE1)")
        return fused
    clamped = input.clamp(0, self.weight.shape[0] - 1)
    output = F.embedding(clamped, self.weight)
    output.masked_fill_((clamped != input).unsqueeze(-1), 0)
    _log_once("taken", f"{tuple(input.shape)} ids")
    return output


def installed(embedding: torch.nn.Module) -> bool:
    return getattr(embedding.__dict__.get("forward"), "__func__", None) is _forward


def install(embedding: Optional[torch.nn.Module]) -> bool:
    """Install the four-launch forward on ``embedding`` where ``decline_reason`` admits it; returns whether it is on."""
    reason = decline_reason(embedding)
    if reason is not None:
        _log_once("not installed", reason)
        return False
    embedding.forward = types.MethodType(_forward, embedding)
    return True


def install_pre_glue() -> str:
    """PRE_GLUE1: compile and load its kernels outside capture, then serve the embedding forward above and
    ``decode_history_workspace`` (nvfp4_index_k.set_history_builder) with one launch each. Returns the engagement."""
    if not torch.cuda.is_available():
        return "off: no CUDA device"
    reason = _pg.prepare()
    if reason is not None:
        return f"off: {reason}"
    from ..msa.kernels import nvfp4_index_k as _nik

    _PRE_GLUE_READY[0] = True
    _nik.set_history_builder(_pg.history_workspace)
    return "on: reader history workspace and masked embedding in one launch each"


def engagement(on: bool) -> str:
    return "on: clamp + gather + compare + masked_fill" if on else "not installed"
