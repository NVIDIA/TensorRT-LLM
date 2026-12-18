# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rejection sampling on the slot rows with the vocabulary split over several CTAs per request.

``TRTLLM_RS_CHAIN_SPLIT=<splits>`` (default 0 = off; needs ``TRTLLM_RS_SLOT_CHAIN=1``, whose slot-row view it
reads). The slot chain (``rs_slot_chain.cu``) runs one 1,024-thread CTA per request -- 29 CTAs at the
served batch -- and walks the 202,048-entry rejected row twice, 50 chunks each, every chunk a load round trip plus
a block reduction: 80-90 us on GB300 in the served step. ``rs_chain_split.cu`` computes pass A's chunk sums with
``splits`` CTAs per request and finishes with one CTA per request that scans only the chunk the stock pass B stops
in, in one launch (the last CTA of a request to arrive finishes it); outputs bit for bit the slot chain's (see the
.cu header for the argument and the one undefined case).
Built through flashinfer's own JIT spec (the sampling module's nvcc flags), eagerly, like ``rs_slot_chain``.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Tuple

import torch

from .. import rs_slot_chain

ENV = "TRTLLM_RS_CHAIN_SPLIT"


def splits() -> int:
    try:
        return max(0, int(os.environ.get(ENV, "0").strip() or 0))
    except ValueError:
        raise ValueError(f"{ENV} must be an integer, got {os.environ.get(ENV)!r}") from None


def enabled() -> bool:
    return splits() > 1 and rs_slot_chain.enabled()


@functools.lru_cache(maxsize=1)
def _module():
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import gen_jit_spec

    src = Path(__file__).with_name("rs_chain_split.cu")
    spec = gen_jit_spec(
        "tllm_rs_chain_split", [src], extra_include_paths=[jit_env.FLASHINFER_CSRC_DIR]
    )
    from ..jit_op_cache import build_and_load  # TLLM_JIT_OP_CACHE: built once, loaded by later runs

    return build_and_load(spec, [src])


#: Requests one launch takes at most (the arrival counters' length).
MAX_REQUESTS = 4096
_COUNTERS = {}


def _counters(device: torch.device) -> torch.Tensor:
    """The device's arrival counters (zero; every launch leaves them zero). Allocated eagerly by ``prepare``."""
    key = device.index if device.index is not None else torch.cuda.current_device()
    c = _COUNTERS.get(key)
    if c is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "rs_chain_split: first call inside a CUDA-graph capture (call prepare() first)"
            )
        c = _COUNTERS[key] = torch.zeros(
            MAX_REQUESTS, dtype=torch.int32, device=torch.device("cuda", key)
        )
    return c


def prepare(device=None) -> None:
    """Build and load, and allocate the device's counters (outside any CUDA-graph capture)."""
    _module()
    _counters(
        torch.device(device)
        if device is not None
        else torch.device("cuda", torch.cuda.current_device())
    )


@functools.lru_cache(maxsize=8)
def _nchunks(vocab: int) -> int:
    return int(_module().chain_split_nchunks(int(vocab)))


def rejection_sampling_slots_split(
    rows: rs_slot_chain.SlotRows,
    draft_token_ids: torch.Tensor,
    target_probs: torch.Tensor,
    deterministic: bool = True,
    seed=None,
    offset=None,
    num_splits: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``rs_slot_chain.rejection_sampling_slots`` with the split kernels: ``(accepted_tokens [B, K+1] int32,
    emitted_draft_tokens + 1 [B] int32)``, bit for bit."""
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
    counts = torch.zeros(
        2, b, dtype=torch.int32, device=dev
    )  # accepted, emitted (one fill for both)
    accepted, emitted = counts[0], counts[1]
    assert b <= MAX_REQUESTS
    nchunks = _nchunks(vocab)
    part = torch.empty(b * nchunks, dtype=torch.float32, device=dev)
    counters = _counters(dev)
    if seed is None or offset is None:
        from flashinfer.sampling import get_seed_and_offset

        seed, offset = get_seed_and_offset(b * (n + 1), None, dev)
    seed_arr, seed_val, offset_arr, offset_val = _validate_and_convert_seed_offset(
        seed, offset, dev, b
    )
    rc = _module().chain_split_slots(
        buf.data_ptr(),
        rows.slot_ids.data_ptr(),
        buf.stride(0),
        ids.data_ptr(),
        target.data_ptr(),
        out_ids.data_ptr(),
        accepted.data_ptr(),
        emitted.data_ptr(),
        part.data_ptr(),
        counters.data_ptr(),
        b,
        n,
        vocab,
        int(num_splits or splits()),
        bool(deterministic),
        seed_arr.data_ptr() if seed_arr is not None else 0,
        rs_slot_chain._u64(seed_val or 0),
        offset_arr.data_ptr() if offset_arr is not None else 0,
        rs_slot_chain._u64(offset_val or 0),
        torch.cuda.current_stream(dev).cuda_stream,
    )
    if int(rc) != 0:
        raise RuntimeError(f"rs_chain_split: kernel launch failed (cudaError {int(rc)})")
    return out_ids, emitted + 1
