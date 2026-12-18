# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``global_verify_split_kv``: the 16 global layers' DFlash verify-step FMHA on ``multi_request_split_kv``.

On a pure decode step of the DFlash composition (no context request, at least ``MIN_REQUESTS``
sequences (the measured crossover) of ``1 + max_draft_len`` query rows each, beam 1) a global layer's built-in attention
reaches flashinfer's trtllm-gen generation FMHA through ``FlashInferTrtllmGenFmha.run_generation``:
the generation preprocess appends the step's K/V and, with the FP8 KV cache, quantizes Q to E4M3
and writes the FMHA scales as fp32 device scalars, then
``flashinfer.decode.trtllm_batch_decode_with_kv_cache`` attends with one CTA per (request, KV head).
On sm_107 the image's manager does not list that library (``FlashInferTrtllmGenFmha._is_available``: SM100 /
SM103 only), so ``LayerVerify.around`` arms one for the call (``arm_verify``: the layer's ``Dep8FmhaManager``
selects ``Dep8VerifyFmha`` while it holds a call, as the sm_107 target puts its decode library in
front of the public ones) and the generation runs the library's own preprocess and decode FMHA call.
``LayerVerify`` keeps that call chain and replaces only the last launch: for the duration of the
layer's built-in call (``Dep8Attention._attn_impl`` asks ``LayerVerify.around`` when no context
route armed the call), ``flashinfer`` as seen by ``flashinfer_trtllm_gen`` is a stand-in whose
decode call checks the call against the plain case (``VerifyCall.decline``) and launches
``ops/attention/multi_request_split_kv`` -- a balanced page split of the batch over one CTA per SM
per pair of KV heads, then a combine -- on the call's own query, pool view, block tables and
lengths, writing the call's ``out``. Any other call runs the real FMHA with the same arguments and
is counted with its reason. The design (stand-in, plain case, kernel) is the sm_107 TEP target's
``kernels/multi_request_split_kv`` (served on its verify steps),
restated for the dep8 attention with all 16 KV heads of a rank.

Numerics: ``multi_request_split_kv``'s precise build (not bitwise the built-in FMHA: the same E4M3 Q,
K and V and the same device scales, P rounded to E4M3 at the built-in's 448 scale against the exact
running maximum, fp32 partials, fp32 combine); deterministic; no cache byte changes.

Engagement: ``CENSUS`` counts on the host, per rank, the intercepted calls that launched the kernel
and the fallbacks by reason (eager calls and captures: a CUDA-graph replay runs what its capture
decided) and logs one INFO line ``global_verify_split_kv engagement on this rank`` every
``CENSUS_EVERY`` intercepted calls and a final one at exit.
"""

from __future__ import annotations

import atexit
import contextlib
import inspect
import threading
from typing import Dict, Iterator, Optional

import torch

from tensorrt_llm.logger import logger

from ...dispatch import TAG
from ...ops.attention import multi_request_split_kv as _mr

#: Fewest sequences of a pure decode step this path intercepts: the crossover against the built-in
#: trtllm-gen FMHA at 8 query rows per request, at short and long contexts alike. GB300 keeps it: under
#: CUDA graphs this path is the faster one from this size up (an eager one-layer timing measures host
#: launch overhead, not the kernels).
MIN_REQUESTS = 6
#: Query rows per request the kernel is written for (one accepted token and up to seven drafts).
MAX_ROWS = _mr.MAX_ROWS
#: KV heads of a rank under attention DP (the checkpoint's global layers).
KV_HEADS = 16
#: The keyword arguments ``run_generation`` passes to the decode FMHA (and no others).
DECODE_KWARGS = frozenset(
    {
        "query",
        "kv_cache",
        "workspace_buffer",
        "block_tables",
        "seq_lens",
        "max_seq_len",
        "bmm1_scale",
        "bmm2_scale",
        "window_left",
        "out",
        "sinks",
        "kv_layout",
        "enable_pdl",
        "backend",
        "q_len_per_req",
        "max_q_len",
        "cum_seq_lens_q",
        "kv_cache_sf",
        "uses_shared_paged_kv_idx",
        "bmm1_scale_log2",
        "multi_ctas_kv_counter_buffer",
    }
)
#: Intercepted calls (16 layers per step) between two engagement lines.
CENSUS_EVERY = 16000


def _fi_gen():
    from tensorrt_llm._torch.attention.backends.fmha import flashinfer_trtllm_gen

    return flashinfer_trtllm_gen


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def decode_reachable() -> Optional[str]:
    """Why ``intercepting`` would not reach the built-in decode FMHA call, or None.

    ``FlashInferTrtllmGenFmha.run_generation`` must read ``flashinfer`` as a global of its own
    module, the one the swap replaces for one call.
    """
    fi_gen = _fi_gen()
    if getattr(fi_gen, "flashinfer", None) is None:
        return "flashinfer_trtllm_gen holds no flashinfer module"
    run_generation = inspect.unwrap(fi_gen.FlashInferTrtllmGenFmha.run_generation)
    if getattr(run_generation, "__globals__", None) is not vars(fi_gen):
        return "run_generation is not a function of flashinfer_trtllm_gen"
    return None


def _is_device_scalar(value, device) -> bool:
    return (
        isinstance(value, torch.Tensor)
        and value.dtype == torch.float32
        and value.numel() >= 1
        and value.device == device
    )


def _scale_reason(kwargs: dict) -> Optional[str]:
    """Why the call's FMHA scales are not an E4M3 query's fp32 device scalars, or None."""
    device = kwargs["query"].device
    bmm1, bmm2, log2 = kwargs["bmm1_scale"], kwargs["bmm2_scale"], kwargs["bmm1_scale_log2"]
    if not _is_device_scalar(bmm1, device) or not _is_device_scalar(bmm2, device):
        return "no fp32 device FMHA scales"
    if log2 is not None and not _is_device_scalar(log2, device):
        return "another bmm1_scale_log2"
    return None


class VerifyCall:
    """One layer's decode FMHA call: what the stand-in checks, and what it did."""

    def __init__(self, kv_heads: int = KV_HEADS) -> None:
        self.kv_heads = kv_heads
        self.launched = False
        self.fallback: Optional[str] = None

    def decline(self, kwargs: dict) -> Optional[str]:
        """Why this decode FMHA call is not the plain case, or None. Host-side reads only."""
        if set(kwargs) != DECODE_KWARGS:
            return "other FMHA arguments"
        kv_cache, query, out = kwargs["kv_cache"], kwargs["query"], kwargs["out"]
        tables, seq_lens, q_len = (
            kwargs["block_tables"],
            kwargs["seq_lens"],
            kwargs["q_len_per_req"],
        )
        pool = kv_cache[0] if isinstance(kv_cache, tuple) and len(kv_cache) == 2 else None
        heads = _mr.Q_PER_KV * self.kv_heads
        requests = seq_lens.numel() if isinstance(seq_lens, torch.Tensor) else 0
        checks = (
            (pool is None or kv_cache[1] is not pool, "not one K/V pool"),
            (
                pool is not None
                and (
                    pool.dtype != torch.float8_e4m3fn
                    or pool.dim() != 4
                    or tuple(pool.shape[1:]) != (self.kv_heads, _mr.PAGE, _mr.HEAD_DIM)
                    or not pool.is_contiguous()
                ),
                "another cache view",
            ),
            (kwargs["window_left"] != -1, "a window"),
            (kwargs["sinks"] is not None, "attention sinks"),
            (kwargs["kv_cache_sf"] is not None, "a scaled KV cache"),
            (kwargs["kv_layout"] != "HND", "another KV layout"),
            (kwargs["backend"] != "trtllm-gen", "another backend"),
            (
                kwargs["max_q_len"] is not None or kwargs["cum_seq_lens_q"] is not None,
                "ragged query lengths",
            ),
            (not isinstance(q_len, int) or not 1 <= q_len <= MAX_ROWS, "another query length"),
            (bool(kwargs["uses_shared_paged_kv_idx"]), "shared K/V page ids"),
            (
                not isinstance(query, torch.Tensor)
                or query.dtype != torch.float8_e4m3fn
                or query.dim() != 3
                or tuple(query.shape[1:]) != (heads, _mr.HEAD_DIM)
                or not isinstance(q_len, int)
                or query.shape[0] != q_len * requests,
                "another query",
            ),
            (
                not isinstance(seq_lens, torch.Tensor)
                or seq_lens.dtype != torch.int32
                or seq_lens.dim() != 1
                or not 2 <= requests <= _mr.MAX_REQUESTS,
                "another batch",
            ),
            (
                not isinstance(tables, torch.Tensor)
                or tables.dtype != torch.int32
                or tables.dim() != 3
                or tables.shape[0] < requests
                or tables.shape[1] != 2,
                "another block table",
            ),
            (
                not isinstance(out, torch.Tensor)
                or out.dtype != torch.bfloat16
                or isinstance(query, torch.Tensor)
                and out.numel() != query.numel(),
                "another output",
            ),
        )
        for failed, reason in checks:
            if failed:
                return reason
        reason = _scale_reason(kwargs)
        if reason is not None:
            return reason
        if _capturing() and (
            _mr.compiled_key(
                query.device.index,
                bool(kwargs["enable_pdl"]),
                self.kv_heads,
                0,
                q_fp8=True,
                device_scale=True,
                requests=requests,
            )
            not in _mr._compiled_keys
        ):
            return "not compiled before this capture"
        return None

    def launch(self, kwargs: dict) -> None:
        query = kwargs["query"]
        rows = query.shape[0]
        _mr.multi_request_split_kv(
            query.view(rows, -1),
            kwargs["kv_cache"][0],
            kwargs["block_tables"],
            kwargs["seq_lens"],
            kwargs["bmm1_scale"],
            kwargs["bmm2_scale"],
            kwargs["out"].view(rows, -1),
            window=0,
            enable_pdl=bool(kwargs["enable_pdl"]),
        )
        self.launched = True
        logger.info_once(
            f"{TAG} dep8 global_verify_split_kv in use: first multi_request_split_kv launch on this rank "
            f"({'CUDA-graph capture' if _capturing() else 'eager'}), {kwargs['seq_lens'].numel()} requests x "
            f"{kwargs['q_len_per_req']} rows, ring {_mr.ring_stages(query.device.index, 1)} pages on "
            f"sm{_mr.device_sm(query.device)}",
            key="musespark_open.dep8.global_verify_split_kv.first_launch",
        )


def _flashinfer_gen_fmha_class():
    from tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen import (
        FlashInferTrtllmGenFmha,
    )

    return FlashInferTrtllmGenFmha


def _make_verify_fmha_class():
    base = _flashinfer_gen_fmha_class()

    class Dep8VerifyFmha(base):
        """flashinfer's trtllm-gen library for an armed verify-step generation call: the engine's
        ``run_generation`` (preprocess + decode FMHA) with the decode FMHA call intercepted; never selected
        through the public path, never a context call."""

        #: The armed call (``LayerVerify.around``); None otherwise.
        d8_call = None
        #: Generation calls run.
        d8_runs = 0

        def _is_supported(self, *args, **kwargs) -> bool:
            return False

        def run_context(self, params) -> None:
            raise RuntimeError(
                f"{TAG} dep8 global_verify_split_kv: a context phase reached the verify library"
            )

        def run_generation(self, params) -> None:
            call = self.d8_call
            if call is None:
                raise RuntimeError(
                    f"{TAG} dep8 global_verify_split_kv: the verify library ran unarmed"
                )
            with intercepting(call):
                super().run_generation(params)
            self.d8_runs += 1

    return Dep8VerifyFmha


_VERIFY_FMHA = None


def verify_fmha_class():
    """``Dep8VerifyFmha`` (built on first use: the engine module imports here only)."""
    global _VERIFY_FMHA
    if _VERIFY_FMHA is None:
        _VERIFY_FMHA = _make_verify_fmha_class()
    return _VERIFY_FMHA


def arm_verify(backend):
    """Re-class ``backend``'s FMHA manager (idempotent) and give it a verify library; returns the library.

    Raises:
        RuntimeError: before the backend has a manager (weights not created).
        TypeError: if the manager is neither the engine's ``FmhaManager`` nor already ``Dep8FmhaManager``.
    """
    from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager

    from ..context_gen_fmha.library import Dep8FmhaManager

    manager = getattr(backend, "_fmha_manager", None)
    if manager is None:
        raise RuntimeError(
            f"{TAG} dep8 global_verify_split_kv: the backend has no FMHA manager yet"
        )
    if type(manager) is FmhaManager:
        manager.__class__ = Dep8FmhaManager
    elif type(manager) is not Dep8FmhaManager:
        raise TypeError(
            f"{TAG} dep8 global_verify_split_kv: unexpected FMHA manager {type(manager).__name__}"
        )
    lib = manager.d8_verify_lib
    if lib is None or lib.attn is not backend:
        lib = verify_fmha_class()(backend)
        manager.d8_verify_lib = lib
    return lib


class _DecodeStandIn:
    """``flashinfer.decode`` whose trtllm-gen decode call goes through ``call`` for one call."""

    def __init__(self, real, call: VerifyCall) -> None:
        self._real = real
        self._call = call

    def __getattr__(self, name: str):
        return getattr(self._real, name)

    def trtllm_batch_decode_with_kv_cache(self, *args, **kwargs):
        call = self._call
        reason = "a second call" if call.launched else None
        if reason is None:
            reason = "positional arguments" if args else call.decline(kwargs)
        if reason is not None:
            if call.fallback is None:
                call.fallback = reason
            return self._real.trtllm_batch_decode_with_kv_cache(*args, **kwargs)
        call.launch(kwargs)
        return None


class _FlashinferStandIn:
    """``flashinfer`` whose ``decode`` is ``_DecodeStandIn`` for one call."""

    def __init__(self, real, call: VerifyCall) -> None:
        self._real = real
        self.decode = _DecodeStandIn(real.decode, call)

    def __getattr__(self, name: str):
        return getattr(self._real, name)


def _one_launch(*args, **kwargs) -> None:
    """``_decode_launch_groups`` while intercepting: the decode FMHA is one call."""
    return None


@contextlib.contextmanager
def intercepting(call: VerifyCall) -> Iterator[None]:
    """Have ``run_generation``'s decode FMHA call go through ``call`` for the duration (one launch over
    the whole batch: the opt-in grouped decode launches are off for the duration)."""
    fi_gen = _fi_gen()
    real = fi_gen.flashinfer
    real_groups = getattr(fi_gen, "_decode_launch_groups", None)
    fi_gen.flashinfer = _FlashinferStandIn(real, call)
    if real_groups is not None:
        fi_gen._decode_launch_groups = _one_launch
    try:
        yield
    finally:
        fi_gen.flashinfer = real
        if real_groups is not None:
            fi_gen._decode_launch_groups = real_groups


class VerifyCensus:
    """Host counts of the intercepted calls on this rank: launched, and fallbacks by reason (``lever``'s lines,
    ``layer`` names the layers it intercepts)."""

    def __init__(
        self,
        every: int = CENSUS_EVERY,
        lever: str = "global_verify_split_kv",
        layer: str = "a global layer",
    ) -> None:
        self.every = int(every)
        self.lever = lever
        self.layer = layer
        self._lock = threading.Lock()
        self.calls = 0
        self.launched = 0
        self.not_called = 0
        self.fallbacks: Dict[str, int] = {}
        self._exit_hook = False

    def record(self, call: VerifyCall) -> None:
        with self._lock:
            self.calls += 1
            if call.launched:
                self.launched += 1
            elif call.fallback is not None:
                self.fallbacks[call.fallback] = self.fallbacks.get(call.fallback, 0) + 1
            else:
                self.not_called += 1
            due = self.calls % self.every == 0
        if call.fallback is not None:
            logger.warning_once(
                f"{TAG} dep8 {self.lever}: {self.layer}'s verify-step FMHA runs the built-in "
                f"kernel ({call.fallback})",
                key=f"musespark_open.dep8.{self.lever}.fallback.{call.fallback}",
            )
        if due:
            self.write("every")

    def line(self, why: str) -> str:
        fb = ",".join(f"{k}:{v}" for k, v in sorted(self.fallbacks.items())) or "-"
        frac = self.launched / self.calls if self.calls else 0.0
        return (
            f"{TAG} dep8 {self.lever} engagement on this rank ({why}): calls={self.calls} "
            f"launched={self.launched} engaged_frac={frac:.4f} not_called={self.not_called} fallbacks={fb}"
        )

    def write(self, why: str) -> None:
        logger.info(self.line(why))

    def arm_exit_line(self) -> None:
        if not self._exit_hook:
            atexit.register(lambda: self.calls and self.write("final"))
            self._exit_hook = True


CENSUS = VerifyCensus()


class LayerVerify:
    """A global layer's verify-step decode FMHA path (``Dep8Attention._d8_verify``)."""

    def __init__(self, kv_heads: int = KV_HEADS, min_requests: int = MIN_REQUESTS) -> None:
        self.kv_heads = int(kv_heads)
        self.min_requests = max(2, int(min_requests))

    def takes(self, attn_metadata) -> bool:
        """A pure decode step of at least ``min_requests`` sequences, beam 1 (host reads only)."""
        return (
            getattr(attn_metadata, "num_contexts", 1) == 0
            and getattr(attn_metadata, "num_seqs", 0) >= self.min_requests
            and getattr(attn_metadata, "beam_width", 1) == 1
        )

    @contextlib.contextmanager
    def around(self, attention, attn_metadata) -> Iterator[None]:
        """The layer's built-in call; on the steps this path takes, with the layer's manager handing the
        generation to the armed verify library, whose decode FMHA call is intercepted."""
        if not self.takes(attn_metadata):
            yield
            return
        call = VerifyCall(self.kv_heads)
        lib = arm_verify(attention.attn)
        before = lib.d8_runs
        lib.d8_call = call
        try:
            yield
        finally:
            lib.d8_call = None
        if lib.d8_runs != before + 1 and call.fallback is None and not call.launched:
            call.fallback = "the armed verify library did not run"
        CENSUS.record(call)


def layer_refusal(attention) -> Optional[str]:
    """Why a global layer's attention cannot take this path, or None (constructor facts only)."""
    reasons = [
        why
        for failed, why in (
            (attention.is_sliding, "a sliding-window layer"),
            (
                attention.num_key_value_heads != KV_HEADS,
                f"{attention.num_key_value_heads} KV heads per rank",
            ),
            (
                attention.num_heads != _mr.Q_PER_KV * KV_HEADS,
                f"{attention.num_heads} query heads per rank",
            ),
            (attention.head_dim != _mr.HEAD_DIM, f"head_dim {attention.head_dim}"),
        )
        if failed
    ]
    return "; ".join(reasons) if reasons else None


def precompile_builds(enable_pdl: bool) -> list:
    """Compile the build the verify steps launch (E4M3 Q, device scales, full attention), both
    request builds, on this device; outside any capture."""
    device_index = torch.cuda.current_device()
    return [
        _mr.precompile(
            device_index,
            bool(enable_pdl),
            KV_HEADS,
            0,
            q_fp8=True,
            device_scale=True,
            requests=requests,
        )
        for requests in _mr.REQUEST_BUILDS
    ]
