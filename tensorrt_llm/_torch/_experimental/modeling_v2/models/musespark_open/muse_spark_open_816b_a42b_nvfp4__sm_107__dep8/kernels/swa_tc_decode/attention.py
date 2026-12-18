# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``swa_tc_decode``: the sliding-window layers' DFlash verify-step FMHA on ``kernel.SwaTcDecodeKernel``.

On a pure decode step of ``MIN_REQUESTS`` (22) .. ``MAX_REQUESTS`` (32; up to ``MAX_REQUESTS_LIMIT`` = 40 through the
gen lever's ``MUSESPARK_OPEN_DEP8_SWA_TC_MAX_REQUESTS``) requests (no context request, beam 1) a sliding-window layer's
built-in attention reaches flashinfer's trtllm-gen generation FMHA through ``FlashInferTrtllmGenFmha.run_generation``,
the library the image's FMHA manager selects for these layers on GB300 (sm_103): the generation preprocess appends the
step's K/V, quantizes Q to E4M3 and writes the FMHA scales as fp32 device scalars, the V-tail zeroing and window-start
scrub run, then ``flashinfer.decode.trtllm_batch_decode_with_kv_cache`` attends (a persistent kernel: one CTA per
SM working through the (request, KV head) tasks). ``LayerSwaDecode.around`` keeps
that whole chain and replaces only the decode launch: for the duration of the layer's built-in call
(``Dep8Attention._attn_impl`` asks ``around`` as it asks ``global_verify_split_kv``'s ``LayerVerify`` on the global
layers), ``flashinfer`` as seen by ``flashinfer_trtllm_gen`` is ``global_verify_split_kv``'s stand-in
(``intercepting``), whose decode call checks the call against the case the kernel is written for (``SwaCall.decline``)
and launches ``kernel.swa_tc_decode`` on the call's own query, pool view, block tables, lengths and scales, writing the
call's ``out``. Any other call runs the real FMHA with the same arguments and is counted with its reason; a step outside
the request range is not intercepted at all (the built-in call, unchanged). The FMHA manager is not touched: a step
whose call never reaches the stand-in is counted as not called.

Why the range (GB300, one-layer graph replays of the served call shape, B requests of 20,000 + 37 b keys, median
per-kernel us trtllm-gen -> this kernel, and the relative L2 error against fp64 of each, x 1e-2;
measured): 20 32.2 -> 30.0 (2.60056 / 2.60090), 22 32.9 -> 30.3
(2.59306 / 2.59140), 24 32.8 -> 30.8 (2.60896 / 2.60836), 26 32.9 -> 30.8 (2.63386 / 2.63177), 28 33.4 -> 30.8
(2.61645 / 2.61293), 30 41.6 -> 31.2 (2.59450 / 2.59142), 32 41.9 -> 31.4 (2.61307 / 2.61154), 34 42.1 -> 31.7
(2.62450 / 2.62598), 36 42.3 -> 31.9 (2.60892 / 2.60945), 38 42.5 -> 32.2 (2.61075 / 2.61094), 39 50.2 -> 47.7
(2.60299 / 2.60225), 40 50.6 -> 48.4 (2.60284 / 2.60384). Faster at every batch from 20 (the trtllm-gen kernel steps
a wave at 30, this one at 39: 8 CTAs per request, two per SM); the error is the trtllm-gen kernel's to within 0.14 %
either way (each CTA's arithmetic does not depend on the batch: the batches differ in their random samples). The
default range is where the error is no larger than the trtllm-gen kernel's at every measured batch (22..32); 34, 36,
38 and 40 requests are 0.007..0.056 % above it, which a deployment may accept by raising ``max_requests``.

Numerics: the kernel's (``kernel`` docstring; not bitwise the trtllm-gen kernel: accuracy-gated -- error against an
fp64 attention no worse than the trtllm-gen kernel's on the measured shapes, and GSM8K + natural acceptance length in
a full run before serving uses it); deterministic; no cache byte changes.

Engagement: ``CENSUS`` counts on the host, per rank, the intercepted calls that launched the kernel and the fallbacks
by reason (eager calls and captures: a CUDA-graph replay runs what its capture decided) and logs one INFO line
``swa_tc_decode engagement on this rank`` every ``CENSUS_EVERY`` intercepted calls and a final one at exit; the first
launch on a rank logs ``swa_tc_decode in use``.
"""

from __future__ import annotations

import contextlib
from typing import Iterator, Optional

import torch

from tensorrt_llm.logger import logger

from ...dispatch import TAG
from ..global_verify_split_kv import attention as _verify
from . import kernel as _k

#: Fewest sequences of a pure decode step this path takes, the most by default and at most (per CUDA-graph batch
#: size, at capture; a typical configuration captures 1..40).
MIN_REQUESTS = 22
MAX_REQUESTS = 32
MAX_REQUESTS_LIMIT = 40
#: Query heads per KV head.
Q_PER_KV = 8
#: Intercepted calls (46 layers per step) between two engagement lines.
CENSUS_EVERY = 46000

CENSUS = _verify.VerifyCensus(
    every=CENSUS_EVERY, lever="swa_tc_decode", layer="a sliding-window layer"
)


def _misaligned(*tensors) -> bool:
    return any(t.data_ptr() % 16 for t in tensors)


class SwaCall:
    """One layer's decode FMHA call: what the stand-in checks, and what it did."""

    def __init__(self, min_requests: int = MIN_REQUESTS, max_requests: int = MAX_REQUESTS) -> None:
        self.min_requests = min_requests
        self.max_requests = max_requests
        self.launched = False
        self.fallback: Optional[str] = None

    def decline(self, kwargs: dict) -> Optional[str]:
        """Why this decode FMHA call is not the case the kernel is written for, or None. Host-side reads only."""
        if set(kwargs) != _verify.DECODE_KWARGS:
            return "other FMHA arguments"
        kv_cache, query, out = kwargs["kv_cache"], kwargs["query"], kwargs["out"]
        tables, seq_lens, q_len = (
            kwargs["block_tables"],
            kwargs["seq_lens"],
            kwargs["q_len_per_req"],
        )
        pool = kv_cache[0] if isinstance(kv_cache, tuple) and len(kv_cache) == 2 else None
        requests = seq_lens.numel() if isinstance(seq_lens, torch.Tensor) else 0
        checks = (
            (pool is None or kv_cache[1] is not pool, "not one K/V pool"),
            (
                pool is not None
                and (
                    pool.dtype != torch.float8_e4m3fn
                    or pool.dim() != 4
                    or tuple(pool.shape[1:]) != (_k.KV_HEADS, _k.PAGE, _k.HEAD_DIM)
                    or not pool.is_contiguous()
                ),
                "another cache view",
            ),
            (kwargs["window_left"] != _k.WINDOW - 1, "another window"),
            (kwargs["sinks"] is not None, "attention sinks"),
            (kwargs["kv_cache_sf"] is not None, "a scaled KV cache"),
            (kwargs["kv_layout"] != "HND", "another KV layout"),
            (kwargs["backend"] != "trtllm-gen", "another backend"),
            (
                kwargs["max_q_len"] is not None or kwargs["cum_seq_lens_q"] is not None,
                "ragged query lengths",
            ),
            (not isinstance(q_len, int) or q_len != _k.MAX_ROWS, "another query length"),
            (bool(kwargs["uses_shared_paged_kv_idx"]), "shared K/V page ids"),
            (
                not isinstance(query, torch.Tensor)
                or query.dtype != torch.float8_e4m3fn
                or tuple(query.shape)
                != (_k.MAX_ROWS * requests, Q_PER_KV * _k.KV_HEADS, _k.HEAD_DIM)
                or not query.is_contiguous(),
                "another query",
            ),
            (
                not isinstance(seq_lens, torch.Tensor)
                or seq_lens.dtype != torch.int32
                or seq_lens.dim() != 1
                or not self.min_requests <= requests <= self.max_requests,
                "another batch",
            ),
            (
                not isinstance(tables, torch.Tensor)
                or tables.dtype != torch.int32
                or tables.dim() != 3
                or tables.shape[0] < requests
                or tables.shape[1] != 2
                or tables.stride(2) != 1,
                "another block table",
            ),
            (
                not isinstance(out, torch.Tensor)
                or out.dtype != torch.bfloat16
                or isinstance(query, torch.Tensor)
                and out.numel() != query.numel()
                or not out.is_contiguous(),
                "another output",
            ),
        )
        for failed, reason in checks:
            if failed:
                return reason
        if _misaligned(query, pool, tables, seq_lens, out):
            return "a misaligned tensor"
        reason = _verify._scale_reason(kwargs)
        if reason is not None:
            return reason
        if _verify._capturing() and (
            _k.compiled_key(query.device.index, bool(kwargs["enable_pdl"])) not in _k._compiled_keys
        ):
            return "not compiled before this capture"
        return None

    def launch(self, kwargs: dict) -> None:
        _k.swa_tc_decode(
            kwargs["query"],
            kwargs["kv_cache"][0],
            kwargs["block_tables"],
            kwargs["seq_lens"],
            kwargs["bmm1_scale"],
            kwargs["bmm2_scale"],
            kwargs["out"],
            enable_pdl=bool(kwargs["enable_pdl"]),
        )
        self.launched = True
        logger.info_once(
            f"{TAG} dep8 swa_tc_decode in use: first SwaTcDecodeKernel launch on this rank "
            f"({'CUDA-graph capture' if _verify._capturing() else 'eager'}), {kwargs['seq_lens'].numel()} requests x "
            f"{kwargs['q_len_per_req']} rows, window {_k.WINDOW}",
            key="musespark_open.dep8.swa_tc_decode.first_launch",
        )


class LayerSwaDecode:
    """A sliding-window layer's verify-step decode FMHA path (``Dep8Attention._d8_verify``)."""

    def __init__(self, min_requests: int = MIN_REQUESTS, max_requests: int = MAX_REQUESTS) -> None:
        self.min_requests = int(min_requests)
        self.max_requests = int(max_requests)

    def takes(self, attn_metadata) -> bool:
        """A pure decode step of ``min_requests`` .. ``max_requests`` sequences, beam 1 (host reads only)."""
        return (
            getattr(attn_metadata, "num_contexts", 1) == 0
            and self.min_requests <= getattr(attn_metadata, "num_seqs", 0) <= self.max_requests
            and getattr(attn_metadata, "beam_width", 1) == 1
        )

    @contextlib.contextmanager
    def around(self, attention, attn_metadata) -> Iterator[None]:
        """The layer's built-in call; on the steps this path takes, with its decode FMHA call intercepted."""
        if not self.takes(attn_metadata):
            yield
            return
        call = SwaCall(self.min_requests, self.max_requests)
        with _verify.intercepting(call):
            yield
        CENSUS.record(call)


def layer_refusal(attention) -> Optional[str]:
    """Why a sliding-window layer's attention cannot take this path, or None (constructor facts only)."""
    reasons = [
        why
        for failed, why in (
            (not attention.is_sliding, "a global layer"),
            (
                attention.attention_window_size != _k.WINDOW,
                f"window {attention.attention_window_size}",
            ),
            (
                attention.num_key_value_heads != _k.KV_HEADS,
                f"{attention.num_key_value_heads} KV heads per rank",
            ),
            (
                attention.num_heads != Q_PER_KV * _k.KV_HEADS,
                f"{attention.num_heads} query heads per rank",
            ),
            (attention.head_dim != _k.HEAD_DIM, f"head_dim {attention.head_dim}"),
        )
        if failed
    ]
    return "; ".join(reasons) if reasons else None


def device_refusal(device_index: Optional[int] = None) -> Optional[str]:
    """Why this GPU does not run the path, or None: it is measured on GB300 (sm_103) only."""
    major, minor = torch.cuda.get_device_capability(device_index)
    if (major, minor) != (10, 3):
        return f"measured on GB300 (sm_103) only, this GPU is sm_{10 * major + minor}"
    return None


def precompile_builds(enable_pdl: bool) -> tuple:
    """Compile the kernel the verify steps launch on this device, outside any capture; returns its key."""
    return _k.precompile(torch.cuda.current_device(), bool(enable_pdl))
