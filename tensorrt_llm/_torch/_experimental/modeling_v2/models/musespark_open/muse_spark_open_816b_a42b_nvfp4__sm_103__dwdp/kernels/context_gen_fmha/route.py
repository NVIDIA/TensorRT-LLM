# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``context_gen_fmha``: which context calls of a global layer take another kernel, decided per call.

``LayerContextFmha.choose`` is what ``attention.Dep8Attention._attn_impl`` asks on each of
the 16 global (NoPE, full-attention) layers after the decode path declined. It decides from
the live attention metadata only -- ``_attn_impl`` runs eagerly between the segments of a
breakable prefill CUDA graph, so a replayed bucket is decided on its real rows -- and
returns the kernel choice to run, or None (the built-in attention runs, bitwise as without
this path), for:

* the rank's step: context requests only (a step with generation rows keeps the built-in
  op, which serves both phases in one call), beam 1, not cross attention, no helix, no
  sparse attention, no encoder override, pages of 32 tokens;
* the operand: the fused BF16 QKV projection of every head, a BF16 output;
* the cost model (``prefers_generation_kernel``): a tile-count model of the two kernels, on
  the host maxima the engine's C++ FMHA dispatcher reads -- the
  longest new chunk and the longest KV length of the call;
* not inside a CUDA-graph capture (never true in serving: attention is eager there).

The chosen kernel then runs inside the built-in ``_attn_impl``: ``armed`` makes the
layer's FMHA manager hand that one call to ``library.Dep8ContextFmha`` -- the engine's
``FlashInferTrtllmGenFmha`` with its context call's FMHA replaced by the kernel choice --
so everything else the backend does for the call (output, workspace, window, scales) is
the engine's own, and checks that the library ran.

A kernel choice is an object with ``name``, ``prepare(lib, params)`` and
``attend(lib, params, prepared)``: ``prepare`` appends the call's K/V to the cache -- bytes
equal to the engine's context preprocess -- and returns the queries and scale words its
``attend`` reads; ``attend`` writes the BF16 output rows. The generation-kernel route
(``library.GenRouteKernel``) is the engine preprocess plus ``ops/attention/context_gen_fmha``.
A kernel with its own query rounding -- an owned kernel reading
``e4m3(Q * s * log2 e / c)`` with ``bmm1 = {s / c, 1}`` -- is another choice with its own
``prepare`` (the fold is a query store with another scale, the K/V append unchanged), added
in front of or in place of this one by its own fast path.
"""

from __future__ import annotations

import contextlib
from typing import Any, Iterator, Optional

import torch

from tensorrt_llm.logger import logger

from ...dispatch import TAG
from ...ops.attention.context_gen_fmha import GROUP, HEAD_DIM, PAGE
from ..global_decode_splitkv.decode import runtime_refusal

#: Minimum predicted relative gain of the generation kernel (a constant of this target; no
#: environment variable sets it).
MIN_GAIN = 0.015
#: Shortest chunk the generation route takes (one generation-kernel tile: 16 query tokens).
MIN_Q = 16
#: The generation kernel's cost per (query, key) pair relative to the context kernel's, ``a + b q / prefix``, per GPU
#: (SM number). sm107 (VR): fitted on a 21-case sweep, checked on 33 cases. sm103 (GB300): the context
#: kernel there (trtllm-gen ``fmhaSm103a...PersistentContext``) is relatively faster: on 41 calls (
#: both kernels forced through this route on a real layer, whole call) the implied factor is
#: 1.15-1.29 for chunks of >= 480 tokens, so ``a`` = 1.20; with it the decision equals the measured faster kernel on
#: every case the route considers (chunks of 16-8,192 on prefixes of 750-139,008). Calls the sm107 model gives the
#: generation kernel that run the context kernel on sm103: 1 x 1,600 @ 139,008 (6.76 -> 6.24 ms), the mixed call
#: 1,600:139,008 + 700:2,000 + ... (6.78 -> 6.24), 5 x 1,600 @ 6,400 (1.97 -> 1.77).
PAIR_COST: dict = {107: (1.045, 0.25), 103: (1.20, 0.25)}
#: Whether a context call may run the generation kernel at all (no: precision parity). flashinfer's
#: trtllm-gen generation launcher always allows the multi-CTA-KV split (``use_multi_block = true``,
#: trtllm_fmha_kernel_launcher.cu:258-261) and its autotuned kernel selection splits a call's KV across CTAs when the
#: grid is small; the split variant keeps 16-bit partial O (fmhaReduction.cu), where the reference kernel keeps FP32
#: to the BF16 output (one served rank: 48 MultiCtasKv launches next to 744 unsplit ones). The split cannot be predicted
#: from here, so no context call takes the generation route; the cost model and the route stay for an A/B (tests set
#: it).
GENERATION_ROUTE_FOR_CONTEXT: bool = False
# PAGE, HEAD_DIM, GROUP: the KV page width, head width and query heads per KV head the
# generation cubins are certified at for this route, imported from the op (a light module).


def prefers_generation_kernel(
    q_len: int, kv_len: int, min_gain: float = MIN_GAIN, sm: int = 107
) -> bool:
    """Whether the generation kernel is predicted to beat the context kernel on a call whose
    longest chunk is ``q_len`` new tokens and longest KV is ``kv_len`` (prefix = kv - q).

    The model, in double arithmetic.
    Per query head and request: the context kernel runs ``ceil(q / 256)`` tiles of 256 rows,
    tile ``t`` over ``prefix + min(q, 256 (t + 1))`` keys; the generation kernel ``q`` rows
    over ``prefix + (q + 1) / 2`` keys on average at ``1.045 + 0.25 q / prefix`` times the
    context kernel's cost per pair (fitted on a 21-case sweep, checked on 33 cases, where
    every routed case was faster) on sm107; on another GPU ``sm`` its ``PAIR_COST``. Only a prefix of
    at least ``4 q`` is considered.
    """
    q = float(q_len)
    prefix = float(kv_len) - q
    if q_len < MIN_Q or prefix < 4.0 * q:
        return False
    tiles = float((int(q_len) + 255) // 256)
    ctx_work = 256.0 * (tiles * prefix + 256.0 * tiles * (tiles - 1.0) / 2.0 + q)
    a, b = PAIR_COST[sm]
    gen_work = q * (prefix + (q + 1.0) / 2.0) * (a + b * q / prefix)
    return ctx_work >= gen_work * (1.0 + min_gain)


def context_refusal(attention: Any) -> Optional[str]:
    """Why ``context_gen_fmha`` cannot serve this layer's context steps, or None. Changes nothing.

    Reads only what the attention constructor fixes; the KV cache's quantization is set at
    weight creation and read at the first call (``runtime_refusal``).
    """
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

    backend = attention.attn
    reasons = [
        reason
        for failed, reason in (
            (
                attention.is_sliding or attention.uses_rope or attention.attention_window_size,
                "not a global NoPE layer",
            ),
            (attention.attn_backend != "TRTLLM", "not the TRTLLM attention backend"),
            (not isinstance(backend, TrtllmAttention), "the backend is not TrtllmAttention"),
            (getattr(backend, "is_mla_enable", False), "MLA"),
            (getattr(backend, "sparse_params", None) is not None, "sparse attention"),
            (getattr(backend, "position_embedding_type", 0) != 0, "RoPE inside the attention op"),
            (getattr(backend, "attention_chunk_size", None) not in (None, 0), "chunked attention"),
            (getattr(backend, "skip_correction_threshold", 0.0) > 0.0, "skip-correction"),
            (attention.sparse_attn_hooks is not None, "sparse attention hooks"),
            (attention.mapping.has_cp_helix(), "helix context parallelism"),
            (attention.head_dim != HEAD_DIM, f"head_dim is not {HEAD_DIM}"),
            (
                attention.num_key_value_heads <= 0
                or attention.num_heads != GROUP * attention.num_key_value_heads,
                f"not {GROUP} query heads per KV head",
            ),
        )
        if failed
    ]
    return "; ".join(reasons) if reasons else None


def engine_entries_missing() -> Optional[str]:
    """What the image lacks for this route, or None (``library.missing_engine_entries``, imported
    here lazily: the one name the composition's precondition and the installer call, and the seam
    a CPU test stands in)."""
    from .library import missing_engine_entries

    return missing_engine_entries()


def device_sm() -> int:
    """SM number of the current CUDA device (``(10, 3)`` -> 103)."""
    major, minor = torch.cuda.get_device_capability()
    return 10 * int(major) + int(minor)


def call_maxima(md: Any) -> tuple:
    """``(longest chunk, longest KV length)`` of a pure context step: the host lengths the
    engine hands its context call (``prompt_lens_cpu_runtime``, ``kv_lens_runtime``)."""
    n = md.num_contexts
    return int(md.prompt_lens_cpu_runtime[:n].max()), int(md.kv_lens_runtime[:n].max())


class LayerContextFmha:
    """One global layer's context route: its kernel choice, its context library (made at first
    use on the layer's backend) and counters the tests read."""

    def __init__(self, attention: Any, kernel: Any) -> None:
        self.kernel = kernel
        self.layer_idx = attention.layer_idx
        #: The GPU's SM number for ``PAIR_COST`` (read at the first decision; a GPU without its own constants uses
        #: sm107's).
        self.sm: Optional[int] = None
        #: ``library.Dep8ContextFmha`` on the layer's backend's current manager (last armed call).
        self.lib = None
        #: ``runtime_refusal`` at the first call: None (unknown), "" (serves) or the reason.
        self.refused: Optional[str] = None
        #: Calls routed / declined by the cost model (eager calls; tests read them).
        self.calls = 0
        self.declined = 0

    # ------------------------------------------------------------------
    def eligible(
        self, attention: Any, q: torch.Tensor, md: Any, output: Optional[torch.Tensor]
    ) -> bool:
        """Whether this call is a pure context step of the shape this route serves (the
        cost model aside). Reads the live metadata on the host only."""
        from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

        if not isinstance(md, TrtllmAttentionMetadata):
            return False
        if self.refused is None:
            self.refused = runtime_refusal(attention) or ""
            if self.refused:
                logger.warning(
                    f"{TAG} dep8 context_gen_fmha: layer {attention.layer_idx} runs the built-in "
                    f"attention: {self.refused}"
                )
        if self.refused:
            return False
        heads, kv_heads, dim = (
            attention.num_heads,
            attention.num_key_value_heads,
            attention.head_dim,
        )
        contexts = md.num_contexts
        return bool(
            contexts > 0
            and md.num_generations == 0
            and contexts == md.num_seqs
            and md.num_tokens == md.num_ctx_tokens
            and not md.is_cross
            and md.beam_width == 1
            and md.kv_cache_manager is not None
            and md.kv_cache_block_offsets is not None
            and md.max_context_q_len_override is None
            and getattr(md, "helix_position_offsets", None) is None
            and not getattr(md, "enable_helix", False)
            and not getattr(md, "num_sparse_topk", 0)
            and md.tokens_per_block == PAGE
            and q.dim() == 2
            and q.dtype == torch.bfloat16
            and q.shape[0] >= md.num_tokens
            and q.shape[1] == (heads + 2 * kv_heads) * dim
            and q.stride(1) == 1
            and (output is None or output.dtype == torch.bfloat16)
            and not attention._use_quantize_output()
            and not torch.cuda.is_current_stream_capturing()
        )

    def choose(self, attention: Any, q: torch.Tensor, md: Any, output: Optional[torch.Tensor]):
        """The kernel choice for this call, or None (the built-in attention runs)."""
        if not self.eligible(attention, q, md, output):
            return None
        if not GENERATION_ROUTE_FOR_CONTEXT:
            self.declined += 1
            logger.info_once(
                f"{TAG} dep8 context_gen_fmha: the generation route is off for context calls (its multi-CTA-KV split "
                "keeps 16-bit partial O; precision parity with the stock context kernel): the context kernel runs",
                key="musespark_open.dep8.context_gen_fmha.route_off",
            )
            return None
        q_len, kv_len = call_maxima(md)
        if self.sm is None:
            sm = device_sm()
            self.sm = sm if sm in PAIR_COST else 107
        if not prefers_generation_kernel(q_len, kv_len, sm=self.sm):
            self.declined += 1
            return None
        logger.info_once(
            f"{TAG} dep8 context_gen_fmha in use: layer {attention.layer_idx}, "
            f"{md.num_contexts} requests, longest chunk {q_len}, longest KV {kv_len}, "
            f"kernel {self.kernel.name}",
            key="musespark_open.dep8.context_gen_fmha.first_use",
        )
        return self.kernel

    # ------------------------------------------------------------------
    @contextlib.contextmanager
    def armed(self, attention: Any, kernel: Any) -> Iterator[None]:
        """Within the block, the layer's FMHA manager hands the next call to the context library
        with ``kernel``; afterwards it selects as before. Raises if the call did not reach the
        library (the engine took another path for an armed call)."""
        from .library import arm_manager

        # Every armed call: the backend rebuilds its manager when its quantization is updated
        # (weight creation), and the re-class must be on the manager it holds now.
        lib = self.lib = arm_manager(attention.attn)
        before = lib.d8_calls
        lib.d8_kernel = kernel
        try:
            yield
        finally:
            lib.d8_kernel = None
        if lib.d8_calls != before + 1:
            raise RuntimeError(
                f"{TAG} dep8 context_gen_fmha: layer {attention.layer_idx}: an armed call did not "
                f"run the context library ({lib.d8_calls - before} calls)"
            )
        self.calls += 1
