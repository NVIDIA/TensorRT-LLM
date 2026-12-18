# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rejection sampling on the slot-indexed draft probabilities, without the gather (``TRTLLM_RS_SLOT_CHAIN=1``).

The one-model rejection path gathers the generation requests' draft probabilities out of the slot buffer
(``spec_metadata.draft_probs[gen_slot_ids, :draft_len, :vocab]``: at 27 requests x 7 drafts x 202,048 FP32 that is a
153 MB read + 153 MB write, ~170 us per step on GB300, on the verify chain the main stream waits for) and hands
the copy to flashinfer's ``chain_speculative_sampling``, which then reads one probability per draft position and
at most one whole row per request.  ``rs_slot_chain.cu`` is that kernel with the copy replaced by an indirection:
batch row ``b`` reads row ``slot_ids[b]`` of the slot buffer.  Same template arguments, launch geometry, Philox
stream and arithmetic, built by flashinfer's own JIT spec (its sampling module's nvcc flags), so the emitted ids
and counts are bit for bit the stock path's.

Used only when the gather would be a plain slice of whole rows: draft and target vocabularies equal (no d2t
expansion), no ragged verification, ``stored_vocab`` the buffer's whole last dim, an FP32 contiguous buffer.
Anything else keeps the gather.  Off by default.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Optional, Tuple

import torch

ENV = "TRTLLM_RS_SLOT_CHAIN"


def enabled() -> bool:
    return os.environ.get(ENV, "0").strip().lower() in ("1", "true", "yes", "on")


class SlotRows:
    """The draft probabilities of the generation requests as (slot buffer, slot ids, draft length): a stand-in for
    ``buffer[slot_ids, :draft_len, :]`` that the rejection path reads in place.  ``shape`` / ``device`` / ``dtype``
    answer like the gathered tensor would."""

    def __init__(self, buffer: torch.Tensor, slot_ids: torch.Tensor, draft_len: int):
        self.buffer = buffer
        self.slot_ids = slot_ids
        self.draft_len = int(draft_len)

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (int(self.slot_ids.shape[0]), self.draft_len, int(self.buffer.shape[2]))

    @property
    def device(self) -> torch.device:
        return self.buffer.device

    @property
    def dtype(self) -> torch.dtype:
        return self.buffer.dtype

    def gather(self) -> torch.Tensor:
        """The stock copy (fallback)."""
        return self.buffer[self.slot_ids, : self.draft_len, :]


def usable(
    buffer: Optional[torch.Tensor],
    slot_ids: Optional[torch.Tensor],
    draft_len: int,
    stored_vocab: int,
    target_vocab: int,
    ragged: bool,
) -> bool:
    """Whether ``buffer[slot_ids, :draft_len, :stored_vocab]`` can be read in place (host-side shape checks only:
    capture safe)."""
    if not enabled() or buffer is None or slot_ids is None or ragged:
        return False
    return (
        buffer.is_cuda
        and buffer.dtype == torch.float32
        and buffer.dim() == 3
        and buffer.is_contiguous()
        and int(buffer.shape[2]) == int(stored_vocab) == int(target_vocab)
        and 0 < int(draft_len) <= int(buffer.shape[1])
        and slot_ids.dtype == torch.int64
        and slot_ids.dim() == 1
        and slot_ids.is_contiguous()
        and slot_ids.device == buffer.device
    )


@functools.lru_cache(maxsize=1)
def _module():
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import gen_jit_spec

    src = Path(__file__).with_name("rs_slot_chain.cu")
    spec = gen_jit_spec(
        "tllm_rs_slot_chain", [src], extra_include_paths=[jit_env.FLASHINFER_CSRC_DIR]
    )
    from .jit_op_cache import build_and_load  # TLLM_JIT_OP_CACHE: built once, loaded by later runs

    return build_and_load(spec, [src])


def prepare() -> None:
    """Build and load the kernel (outside any CUDA-graph capture)."""
    _module()


def _u64(v: int) -> int:
    v = int(v)
    return v - (1 << 64) if v >= (1 << 63) else v


def rejection_sampling_slots(
    rows: SlotRows,
    draft_token_ids: torch.Tensor,
    target_probs: torch.Tensor,
    deterministic: bool = True,
    seed=None,
    offset=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``rejection_sampling_one_model`` on ``rows`` read in place: ``(accepted_tokens [B, K+1] int32,
    emitted_draft_tokens + 1 [B] int32)``."""
    from flashinfer.sampling import _validate_and_convert_seed_offset

    buf = rows.buffer
    ids = draft_token_ids.int().contiguous()
    target = target_probs.float().contiguous()
    b, n = ids.shape
    vocab = int(target.shape[2])
    assert rows.shape == (b, n, vocab), f"slot rows {rows.shape} vs drafts {(b, n)} / vocab {vocab}"
    assert tuple(target.shape) == (b, n + 1, vocab)
    assert buf.stride(1) == vocab and buf.stride(2) == 1
    dev = buf.device
    out_ids = torch.empty((b, n + 1), dtype=torch.int32, device=dev)
    accepted = torch.zeros(b, dtype=torch.int32, device=dev)
    emitted = torch.zeros(b, dtype=torch.int32, device=dev)
    if seed is None or offset is None:
        from flashinfer.sampling import get_seed_and_offset

        seed, offset = get_seed_and_offset(b * (n + 1), None, dev)
    seed_arr, seed_val, offset_arr, offset_val = _validate_and_convert_seed_offset(
        seed, offset, dev, b
    )
    rc = _module().chain_speculative_sampling_slots(
        buf.data_ptr(),
        rows.slot_ids.data_ptr(),
        buf.stride(0),
        ids.data_ptr(),
        target.data_ptr(),
        out_ids.data_ptr(),
        accepted.data_ptr(),
        emitted.data_ptr(),
        b,
        n,
        vocab,
        bool(deterministic),
        seed_arr.data_ptr() if seed_arr is not None else 0,
        _u64(seed_val or 0),
        offset_arr.data_ptr() if offset_arr is not None else 0,
        _u64(offset_val or 0),
        torch.cuda.current_stream(dev).cuda_stream,
    )
    if int(rc) != 0:
        raise RuntimeError(f"rs_slot_chain: kernel launch failed (cudaError {int(rc)})")
    return out_ids, emitted + 1
