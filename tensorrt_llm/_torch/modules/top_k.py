# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reusable index-selection Top-K module for sparse inference paths."""

from __future__ import annotations

from enum import Enum
from typing import Any

import torch
import torch.nn as nn

from tensorrt_llm.logger import logger


class TopKImplementation(str, Enum):
    """Top-K implementations grouped by backend and algorithm."""

    TORCH = "torch"
    CUDA_RADIX = "cuda_radix"
    CUTE_DSL_RADIX = "cute_dsl_radix"
    CUTE_DSL_GVR = "cute_dsl_gvr"


_GVR_IMPLEMENTATIONS = {
    TopKImplementation.CUTE_DSL_GVR,
}
_MAX_RADIX_BLOCKS_PER_ROW = 10
# One 16-byte vector per copy, matching the Blackwell prefill op's contract.
_CUTE_DSL_PREFILL_COPY_BITS = 128
# logits dtypes the self-sampling GVR decode and prefill engines read natively
_SELFSAMPLING_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
# The CUDA radix decode's 16-bit entry has no split-work tier: from this width
# (its split-work threshold) on it rejects the rows, which take the FP32 entry.
_RADIX_16BIT_MAX_COLUMNS = 200_000


def _widen_to_fp32(scores: torch.Tensor, keep_row_stride: bool = False) -> torch.Tensor:
    """Exact FP32 copy of 16-bit scores in a row-major view with a float4-aligned row stride.

    ``keep_row_stride`` keeps a multirow view's row stride (rounded up to a float4
    multiple): the varlen decode launcher key includes the row stride, so the copy then
    finds the launcher an FP32 producer of the same layout warms. Otherwise the rows are
    packed. One temporary per call from the caching allocator (CUDA-graph safe, no host
    reads).
    """
    num_rows, width = scores.shape
    row_stride = max(scores.stride(0), width) if keep_row_stride and num_rows > 1 else width
    widened = torch.empty(
        (num_rows, (row_stride + 3) // 4 * 4),
        dtype=torch.float32,
        device=scores.device,
    )[:, :width]
    widened.copy_(scores)
    return widened


class TopK(nn.Module):
    """Select Top-K indices for sparse prefill and decode paths.

    GVR decode state is owned by the caller so it can be shared with the
    request metadata and retain a stable address across CUDA Graph replays.
    Native CUDA scratch is supplied by the caller so its lifetime follows the
    caller's eager or CUDA-graph metadata.
    """

    def __init__(
        self,
        top_k: int,
        *,
        prefill_implementation: TopKImplementation | None = None,
        decode_implementation: TopKImplementation | None = None,
        compress_ratio: int = 1,
        gvr_self_sampling: bool = True,
        gvr_deterministic: bool = False,
        gvr_sorting: str | None = None,
        wide_fp32_rows: bool = False,
        wide_cta_rows: bool = False,
        split_long_rows: bool = False,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.prefill_implementation = TopKImplementation(
            prefill_implementation or TopKImplementation.CUDA_RADIX
        )
        self.decode_implementation = TopKImplementation(
            decode_implementation or TopKImplementation.CUDA_RADIX
        )
        self.compress_ratio = compress_ratio
        # Second-level GVR dispatch for CUTE_DSL_GVR: True selects the
        # hint-free self-sampling engine, False the temporal-hint engine.
        self.gvr_self_sampling = gvr_self_sampling
        # self-sampling GVR only: deterministic selection / order, optional ascending rows
        self.gvr_deterministic = gvr_deterministic
        self.gvr_sorting = gvr_sorting
        # forwarded only when enabled so the default path's calls are unchanged
        self._gvr_det_kwargs = (
            {"deterministic": True, "sorting": gvr_sorting} if gvr_deterministic else {}
        )
        # Caller opt-ins for the CuTe DSL decode kernels, forwarded only when enabled: the radix op's
        # wide FP32-row configuration and split of short rows off the cluster launch, and the
        # self-sampling GVR engine's _WIDE_CTA_ROWS.
        self.wide_fp32_rows = wide_fp32_rows
        self.wide_cta_rows = wide_cta_rows
        self.split_long_rows = split_long_rows
        # emission-assisted GVR (opt-in via prepare_gvr_emission): the module
        # owns the closed-loop emission state; only reachable on the temporal
        # (gvr_self_sampling=False) V1 path.
        self._gvr_emission_state = None
        self._gvr_emission_route = None
        self._gvr_emission_armed = False

    @property
    def needs_gvr_prior(self) -> bool:
        """Return whether decode consumes previous-step Top-K indices."""
        return (
            self.decode_implementation == TopKImplementation.CUTE_DSL_GVR
            and not self.gvr_self_sampling
        )

    def forward(
        self,
        scores: torch.Tensor,
        output_indices: torch.Tensor,
        *,
        is_prefill: bool,
        row_starts: torch.Tensor | None = None,
        row_ends: torch.Tensor | None = None,
        sequence_lengths: torch.Tensor | None = None,
        scan_lengths: torch.Tensor | None = None,
        row_kv_lens: torch.Tensor | None = None,
        next_n: int = 1,
        max_seq_len: int | None = None,
        gvr_ext_kwargs: dict[str, Any] | None = None,
        radix_aux_indices: torch.Tensor | None = None,
        radix_aux_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Write prefill or decode Top-K indices into ``output_indices``.

        Args:
            scores: Top-K input scores with shape ``[num_rows, num_columns]``.
            output_indices: Int32 output with shape ``[num_rows, top_k]``.
            is_prefill: Whether to run the prefill implementation.
            row_starts: Per-row inclusive starts for prefill.
            row_ends: Per-row exclusive ends for prefill.
            sequence_lengths: Per-request logical KV lengths for decode.
            scan_lengths: Per-request score-column lengths for decode.
            row_kv_lens: Optional int32 logical KV lengths in uncompressed
                token units, with shape ``[num_rows]`` on ``scores.device``,
                for ragged decode. The kernel divides by ``compress_ratio``.
                When present, dispatches the CUDA radix kernel;
                uniform ``next_n`` implementations cannot represent this map.
            next_n: Number of decode rows per request.
            max_seq_len: Maximum decode score width used for GVR kernel tuning.
            gvr_ext_kwargs: GVR-only keyword arguments. ``gvr_prior_indices``
                is required by the temporal GVR path (``CUTE_DSL_GVR`` with
                ``gvr_self_sampling=False``). It is
                caller-owned int32 previous selection with shape
                ``[num_requests, top_k]`` on ``scores.device``. The
                self-sampling engine does not consume this state.
                ``gvr_row_order`` is an optional int32 request ordering with
                shape ``[num_requests]`` on the same device. Self-sampling
                decode accepts the scalar options ``gvr_pdl`` and ``gvr_r_cap``.
                The ``gvr_finalize`` and ``gvr_remap`` descriptors report completion
                through ``done``. Ascending order applies to local indices before
                remap. A fused-only request keeps local indices and reports
                ``done=False`` if the kernel cannot convert them.
            radix_aux_indices: Caller-owned int32 workspace for native CUDA
                Radix split work.
            radix_aux_logits: Caller-owned float32 workspace for native CUDA
                Radix split work.

        Returns:
            ``output_indices`` after the selected implementation writes it.
        """
        if is_prefill:
            assert row_starts is not None and row_ends is not None
            return self._forward_prefill(scores, row_starts, row_ends, output_indices)

        assert sequence_lengths is not None and scan_lengths is not None
        return self._forward_decode(
            scores,
            sequence_lengths,
            scan_lengths,
            row_kv_lens,
            output_indices,
            next_n,
            max_seq_len,
            gvr_ext_kwargs,
            radix_aux_indices,
            radix_aux_logits,
        )

    def _forward_prefill(
        self,
        scores: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        output_indices: torch.Tensor,
    ) -> torch.Tensor:
        if self.prefill_implementation == TopKImplementation.TORCH:
            return self._forward_prefill_torch(
                scores,
                row_starts,
                row_ends,
                output_indices,
            )
        if self.prefill_implementation == TopKImplementation.CUTE_DSL_GVR:
            # hint-free k derives from the output width; pin it to the module's k
            assert output_indices.shape[1] == self.top_k
            if (
                self.gvr_self_sampling
                and self.gvr_deterministic
                and scores.dtype in (torch.bfloat16, torch.float16)
            ):
                # The deterministic engine is FP32-only, as in decode. Widening before
                # the format gate keeps every 16-bit layout on that engine (the copy
                # is float4-aligned).
                logger.warning_once(
                    "deterministic self-sampling GVR prefill top-K received "
                    f"{scores.dtype} scores; widening them to FP32 for the "
                    "deterministic engine (one FP32 copy of the scores per call).",
                    key="selfsampling_topk_prefill_det_low_precision_widen",
                )
                scores = _widen_to_fp32(scores)
            if not self.gvr_self_sampling:
                # the temporal (hint) GVR engine has no prefill form
                logger.warning_once(
                    "temporal GVR has no prefill engine; using the CUDA radix prefill Top-K.",
                    key="gvr_temporal_prefill_radix",
                )
            elif scores.shape[1] <= self.top_k:
                # every row is short (nv <= k): the exact radix path emits the
                # identity/-1 answer without reading logits — cheaper than a
                # zero-work self-sampling launch. Deliberate, no warning.
                pass
            elif self._selfsampling_prefill_ok(scores):
                from ..kernels.blackwell.top_k import (
                    selfsampling_topk_prefill_ready,
                    selfsampling_topk_run_prefill,
                )

                if self._prefill_capturing(scores) and not selfsampling_topk_prefill_ready(
                    scores,
                    output_indices,
                    **({"deterministic": True} if self.gvr_deterministic else {}),
                ):
                    # the engine never JIT-compiles under capture; an engine
                    # missed by warmup takes the exact radix path in the graph
                    logger.warning_once(
                        "self-sampling GVR prefill engine is not compiled for this "
                        "shape and cannot JIT under CUDA graph capture; using the "
                        "CUDA radix prefill Top-K.",
                        key="selfsampling_topk_prefill_capture_radix",
                    )
                else:
                    logger.info_once(
                        "self-sampling GVR prefill top-K engaged "
                        f"(K={self.top_k}, cr={self.compress_ratio}, hint-free).",
                        key="selfsampling_topk_prefill_engaged",
                    )
                    # ks/ke are already in compressed column units; run_prefill
                    # writes the local (column - ks) frame with -1 pad and no
                    # host reads (envelope from scores.shape[1]).
                    selfsampling_topk_run_prefill(
                        scores, row_starts, row_ends, output_indices, **self._gvr_det_kwargs
                    )
                    return output_indices
            else:
                # engine hardware-format gate missed (e.g. a non-fp4 layer with
                # an odd DeepGEMM width): exact radix.
                logger.warning_once(
                    "self-sampling GVR prefill is selected but the scores do "
                    "not satisfy the engine's hardware-format gate "
                    f"(dtype={scores.dtype}, strides={tuple(scores.stride())}); "
                    "falling back to the CUDA radix prefill Top-K.",
                    key="selfsampling_topk_prefill_fallthrough",
                )
        elif self.prefill_implementation == TopKImplementation.CUTE_DSL_RADIX:
            # Keep the op's reread policy default; only its copy width is tuned.
            torch.ops.trtllm.cute_dsl_indexer_topk_prefill_blackwell(
                scores,
                row_starts,
                row_ends,
                output_indices,
                self.top_k,
                _CUTE_DSL_PREFILL_COPY_BITS,
            )
            return output_indices
        elif self.prefill_implementation != TopKImplementation.CUDA_RADIX:
            raise NotImplementedError(
                f"{self.prefill_implementation.value} does not support prefill Top-K"
            )
        if scores.dtype in (torch.bfloat16, torch.float16):
            # the CUDA radix prefill kernel reads FP32 scores only
            scores = _widen_to_fp32(scores)
        torch.ops.trtllm.indexer_topk_prefill(
            scores,
            row_starts,
            row_ends,
            output_indices,
            self.top_k,
        )
        return output_indices

    def _selfsampling_prefill_ok(self, scores: torch.Tensor) -> bool:
        """Engine format gate: fp32/bf16/fp16 row-major scores with a 16B-aligned
        row stride and base (the DeepGEMM prefill logits arena); the 16-bit
        engine needs K >= 8."""
        return (
            scores.dtype in _SELFSAMPLING_DTYPES
            and scores.stride(1) == 1
            and scores.stride(0) % (16 // scores.element_size()) == 0
            and scores.data_ptr() % 16 == 0
            and (scores.dtype == torch.float32 or self.top_k >= 8)
        )

    @staticmethod
    def _prefill_capturing(scores: torch.Tensor) -> bool:
        return scores.is_cuda and torch.cuda.is_current_stream_capturing()

    @staticmethod
    def _decode_capturing(scores: torch.Tensor) -> bool:
        return scores.is_cuda and torch.cuda.is_current_stream_capturing()

    def _forward_decode(
        self,
        scores: torch.Tensor,
        sequence_lengths: torch.Tensor,
        scan_lengths: torch.Tensor,
        row_kv_lens: torch.Tensor | None,
        output_indices: torch.Tensor,
        next_n: int,
        max_seq_len: int | None,
        gvr_ext_kwargs: dict[str, Any] | None,
        radix_aux_indices: torch.Tensor | None,
        radix_aux_logits: torch.Tensor | None,
    ) -> torch.Tensor:
        if gvr_ext_kwargs is not None:
            gvr_remap = gvr_ext_kwargs.get("gvr_remap")
            if isinstance(gvr_remap, dict):
                gvr_remap["done"] = False

        if row_kv_lens is not None:
            if (
                self.decode_implementation != TopKImplementation.CUDA_RADIX
                and not torch.compiler.is_dynamo_compiling()
            ):
                logger.info_once(
                    "Ragged per-row KV lengths require CUDA radix decode Top-K; "
                    f"using it instead of {self.decode_implementation.value}.",
                    key="ragged_decode_radix_fallback",
                )
            return self._forward_decode_radix(
                scores,
                sequence_lengths,
                scan_lengths,
                output_indices,
                next_n,
                radix_aux_indices,
                radix_aux_logits,
                row_kv_lens=row_kv_lens,
            )

        if self.decode_implementation == TopKImplementation.TORCH:
            return self._forward_decode_torch(scores, scan_lengths, output_indices, next_n)

        if self.decode_implementation in _GVR_IMPLEMENTATIONS:
            return self._forward_decode_gvr(
                scores,
                sequence_lengths,
                output_indices,
                next_n,
                max_seq_len=max_seq_len,
                radix_aux_indices=radix_aux_indices,
                radix_aux_logits=radix_aux_logits,
                **(gvr_ext_kwargs or {}),
            )

        return self._forward_decode_radix(
            scores,
            sequence_lengths,
            scan_lengths,
            output_indices,
            next_n,
            radix_aux_indices,
            radix_aux_logits,
        )

    def _forward_decode_radix(
        self,
        scores: torch.Tensor,
        sequence_lengths: torch.Tensor,
        scan_lengths: torch.Tensor,
        output_indices: torch.Tensor,
        next_n: int,
        radix_aux_indices: torch.Tensor | None,
        radix_aux_logits: torch.Tensor | None,
        row_kv_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        use_cute_dsl = (
            row_kv_lens is None
            and self.decode_implementation == TopKImplementation.CUTE_DSL_RADIX
            and not (self.compress_ratio > 1 and next_n > 1)
        )
        if use_cute_dsl:
            torch.ops.trtllm.cute_dsl_indexer_topk_decode(
                scores,
                scan_lengths,
                output_indices,
                self.top_k,
                next_n,
                **({"wide_fp32_rows": True} if self.wide_fp32_rows else {}),
                **({"split_long_rows": True} if self.split_long_rows else {}),
            )
            return output_indices

        radix_indices, radix_values = self._get_radix_workspace(
            scores, radix_aux_indices, radix_aux_logits
        )
        torch.ops.trtllm.indexer_topk_decode(
            scores,
            sequence_lengths,
            output_indices,
            next_n,
            self.top_k,
            compress_ratio=self.compress_ratio,
            radix_aux_indices=radix_indices,
            radix_aux_logits=radix_values,
            row_kv_lens=row_kv_lens,
        )
        return output_indices

    def _get_radix_workspace(
        self,
        scores: torch.Tensor,
        radix_aux_indices: torch.Tensor | None,
        radix_aux_logits: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if scores.dtype != torch.float32:
            # The C++ bf16/fp16 entry has no split-work tier or aux-buffer
            # arguments and rejects widths that would require split work.
            return None, None

        if radix_aux_indices is None or radix_aux_logits is None:
            raise ValueError(
                "Native CUDA Radix TopK requires radix_aux_indices and radix_aux_logits"
            )
        num_rows = scores.shape[0]
        return (
            radix_aux_indices[:num_rows, :_MAX_RADIX_BLOCKS_PER_ROW, : self.top_k],
            radix_aux_logits[:num_rows, :_MAX_RADIX_BLOCKS_PER_ROW, : self.top_k],
        )

    def _forward_decode_gvr(
        self,
        scores: torch.Tensor,
        sequence_lengths: torch.Tensor,
        output_indices: torch.Tensor,
        next_n: int,
        max_seq_len: int | None,
        radix_aux_indices: torch.Tensor | None,
        radix_aux_logits: torch.Tensor | None,
        gvr_prior_indices: torch.Tensor | None = None,
        gvr_row_order: torch.Tensor | None = None,
        gvr_pdl: bool = False,
        gvr_r_cap: int = 0,
        gvr_finalize: dict | None = None,
        gvr_remap: dict | None = None,
        gvr_workspace: torch.Tensor | None = None,
        gvr_adaptive_split: bool = False,
    ) -> torch.Tensor:
        if gvr_remap is not None:
            gvr_remap["done"] = False
        if self.decode_implementation == TopKImplementation.CUTE_DSL_GVR and self.gvr_self_sampling:
            assert max_seq_len is not None
            alignment_elements = 16 // scores.element_size()
            if (
                # engine hardware-format gate (falls through otherwise):
                # fp32/bf16/fp16 row-major scores with a 16B-aligned row stride
                # and base. Single-row batches derive their row window from
                # shape[1] (arena last-row safety), so that width must also
                # satisfy the alignment rule; otherwise run_varlen raises
                # instead of falling through.
                scores.dtype in _SELFSAMPLING_DTYPES
                and scores.stride(1) == 1
                and scores.stride(0) % alignment_elements == 0
                and scores.data_ptr() % 16 == 0
                and (scores.shape[0] > 1 or scores.shape[1] % alignment_elements == 0)
            ):
                # hint-free k derives from the output width; pin it to the module's k
                assert output_indices.shape[1] == self.top_k
                from ..kernels.blackwell.top_k import (
                    selfsampling_topk_run_varlen,
                    selfsampling_topk_varlen_ready,
                )

                if self.gvr_deterministic and scores.dtype is not torch.float32:
                    # The deterministic engine is FP32-only. Widen the 16-bit
                    # scores so the requested selection and order semantics
                    # hold; the 16-bit gate above (8-element row stride,
                    # 8-element single-row width) implies the FP32 alignment
                    # rule for the widened view, which keeps the row stride
                    # the launcher key (and the FP32 warmup) uses.
                    logger.warning_once(
                        "deterministic self-sampling GVR top-K received "
                        f"{scores.dtype} scores; widening them to FP32 for the "
                        "deterministic engine (one FP32 copy of the scores per call).",
                        key="selfsampling_topk_det_low_precision_widen",
                    )
                    scores = _widen_to_fp32(scores, keep_row_stride=True)
                # The module receives max_seq_len in compressed index space;
                # run_varlen's value is in KV-token space like sequence_lengths,
                # so multiply it back by the compression ratio.
                kv_max_seq_len = max_seq_len * self.compress_ratio
                active_remap = gvr_remap
                use_adaptive_split = bool(gvr_adaptive_split) and gvr_workspace is not None
                capture_blocked = False
                if self._decode_capturing(scores):
                    remap_bs = int(active_remap["block_size"]) if active_remap is not None else 0
                    remap_sort = (
                        bool(
                            self.gvr_deterministic
                            and self._gvr_det_kwargs.get("sorting") == "ascending"
                        )
                        if remap_bs > 0
                        else False
                    )
                    ready_common = {
                        "next_n": next_n,
                        "compress_ratio": self.compress_ratio,
                        "max_seq_len": kv_max_seq_len,
                        **({"deterministic": True} if self.gvr_deterministic else {}),
                        **({"wide_cta_rows": True} if self.wide_cta_rows else {}),
                        **({"pdl": True} if gvr_pdl else {}),
                        **({"r_cap": gvr_r_cap} if gvr_r_cap else {}),
                        **({"adaptive_split": True} if use_adaptive_split else {}),
                    }
                    if remap_bs > 0 and selfsampling_topk_varlen_ready(
                        scores,
                        output_indices,
                        **ready_common,
                        remap_block_size=remap_bs,
                        remap_sort=remap_sort,
                    ):
                        capture_blocked = False
                    elif selfsampling_topk_varlen_ready(
                        scores,
                        output_indices,
                        **ready_common,
                    ):
                        active_remap = None
                        capture_blocked = False
                    else:
                        capture_blocked = True
                if capture_blocked:
                    # the engine never JIT-compiles under capture; a launcher
                    # missed by warmup takes the exact radix path in the graph
                    logger.warning_once(
                        "self-sampling GVR decode engine is not compiled for this "
                        "shape and cannot JIT under CUDA graph capture; using the "
                        "CUDA radix decode Top-K"
                        + (
                            ", which does not apply the deterministic selection, order or sorting."
                            if self.gvr_deterministic
                            else "."
                        ),
                        key="selfsampling_topk_decode_capture_radix",
                    )
                else:
                    logger.info_once(
                        "self-sampling GVR top-K engaged "
                        f"(K={self.top_k}, cr={self.compress_ratio}, "
                        f"next_n={next_n}, hint-free).",
                        key="selfsampling_topk_engaged",
                    )
                    # Self-sampling GVR varlen engine: one launch for the batch;
                    # per-row n from device kv_lens, capture-stable tuning from
                    # the max-seq-len engine constant (no host reads).
                    selfsampling_topk_run_varlen(
                        scores,
                        sequence_lengths,
                        output_indices,
                        next_n=next_n,
                        compress_ratio=self.compress_ratio,
                        max_seq_len=kv_max_seq_len,
                        **({"workspace": gvr_workspace} if gvr_workspace is not None else {}),
                        **self._gvr_det_kwargs,
                        **({"wide_cta_rows": True} if self.wide_cta_rows else {}),
                        **({"pdl": True} if gvr_pdl else {}),
                        **({"r_cap": gvr_r_cap} if gvr_r_cap else {}),
                        **({"finalize": gvr_finalize} if gvr_finalize is not None else {}),
                        **({"remap": active_remap} if active_remap is not None else {}),
                        **({"adaptive_split": True} if use_adaptive_split else {}),
                    )
                    return output_indices
            else:
                logger.warning_once(
                    "self-sampling GVR is selected but the decode scores do not "
                    "satisfy the engine's hardware-format gate "
                    f"(dtype={scores.dtype}, strides={tuple(scores.stride())}); "
                    "falling back to the CUDA insertion/radix Top-K path.",
                    key="selfsampling_topk_fallthrough",
                )
            if scores.dtype in (torch.bfloat16, torch.float16) and (
                scores.shape[1] >= _RADIX_16BIT_MAX_COLUMNS
            ):
                scores = _widen_to_fp32(scores)
            radix_indices, radix_values = self._get_radix_workspace(
                scores, radix_aux_indices, radix_aux_logits
            )
            torch.ops.trtllm.indexer_topk_decode(
                scores,
                sequence_lengths,
                output_indices,
                next_n,
                self.top_k,
                compress_ratio=self.compress_ratio,
                radix_aux_indices=radix_indices,
                radix_aux_logits=radix_values,
            )
            return output_indices

        assert gvr_prior_indices is not None
        assert max_seq_len is not None
        # V1 temporal (DSL). Emission-assisted candidates (opt-in) are only
        # armed on this hint-first path; the self-sampling V2 path above never
        # arms them.
        emission_kwargs: dict = {}
        if self._gvr_emission_armed:
            state = self._gvr_emission_state
            num_rows = scores.shape[0]
            emission_kwargs = state.topk_ext_kwargs(
                self._gvr_emission_route,
                num_rows,
                state.block_max[:num_rows] if state.block_max is not None else None,
            )
            self._gvr_emission_armed = False
        torch.ops.trtllm.cute_dsl_gvr_topk_decode(
            scores,
            gvr_prior_indices,
            sequence_lengths,
            output_indices,
            self.top_k,
            next_n=next_n,
            compress_ratio=self.compress_ratio,
            max_seq_len=max_seq_len,
            order_row=gvr_row_order,
            **emission_kwargs,
        )
        return output_indices

    def prepare_gvr_emission(
        self,
        batch: int,
        n_comp: int,
        num_sms: int,
        gvr_prior_indices: torch.Tensor,
    ) -> dict:
        """Plan the emission-assisted GVR tier for this decode step.

        Returns the emission kwargs for the paged-MQA scoring op (empty
        when the planner declines this step); the matching consume-side
        kwargs are injected into the next GVR Top-K call automatically.
        Host arithmetic on engine-static shapes plus capturable device
        ops, so a captured graph bakes the tier and replays refresh the
        state buffers in place.

        Args:
            batch: Number of decode requests this step.
            n_comp: Engine-static compressed maximum sequence length.
            num_sms: Device SM count.
            gvr_prior_indices: Caller-owned previous-selection state;
                defines the emission state's row capacity and device.
        """
        # the emission/xstate writes are undeclared mutations (see the op's
        # schema note), so the tier is eager / CUDA-graph only
        if torch.compiler.is_dynamo_compiling():
            return {}
        from ..kernels.blackwell.top_k.gvr_emission import LIST_EMIT_MIN_N, GvrEmissionState

        if self._gvr_emission_state is None:
            self._gvr_emission_state = GvrEmissionState(
                max_rows=gvr_prior_indices.shape[0],
                top_k=self.top_k,
                device=gvr_prior_indices.device,
                enable_list_tier=n_comp >= LIST_EMIT_MIN_N,
                own_prior=False,
            )
        state = self._gvr_emission_state
        emit_tier, self._gvr_emission_route = state.plan(
            batch, n_comp, num_sms, compress_ratio=max(self.compress_ratio, 1)
        )
        self._gvr_emission_armed = self._gvr_emission_route.tier != "none"
        if emit_tier in ("counts", "list", "rungs"):
            state.update_seed_rows(batch, emit_tier)
        kwargs: dict = {}
        if emit_tier in ("counts", "list"):
            kwargs = state.indexer_emit_kwargs(emit_tier, batch)
        if self._gvr_emission_route.attach_block_max or emit_tier in ("counts", "list"):
            kwargs["block_max_out"] = state.ensure_block_max(n_comp)[:batch]
        return kwargs

    def reset_gvr_emission_rows(self, rows: slice) -> None:
        """Cold-start the emission closed-loop state for reused request
        slots (prefill-to-decode handoff): a zeroed xstate reads as
        invalid and routes those rows to the stock path in-kernel."""
        if self._gvr_emission_state is not None:
            self._gvr_emission_state.xstate[rows].zero_()

    def update_gvr_prior_from_prefill(
        self,
        output_indices: torch.Tensor,
        request_lengths: torch.Tensor,
        gvr_prior_indices: torch.Tensor | None,
        *,
        request_offset: int = 0,
    ) -> None:
        """Update GVR prior indices from each prefill request's last row.

        Args:
            output_indices: Int32 prefill selections with shape
                ``[num_prefill_rows, top_k]``.
            request_lengths: Per-request prefill row counts on
                ``output_indices.device``; a host tensor here makes the row
                gather a synchronous host-to-device copy.
            gvr_prior_indices: Int32 caller-owned state on
                ``output_indices.device`` with shape ``[capacity, top_k]``.
                The slice starting at ``request_offset`` is updated in place.
            request_offset: First request row to update in the prior state.
        """
        if not self.needs_gvr_prior:
            return
        assert gvr_prior_indices is not None
        last_rows = (torch.cumsum(request_lengths, dim=0) - 1).to(dtype=torch.long)
        num_requests = request_lengths.shape[0]
        gvr_prior_indices[request_offset : request_offset + num_requests].copy_(
            output_indices[last_rows]
        )

    def _forward_prefill_torch(
        self,
        scores: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        output_indices: torch.Tensor,
    ) -> torch.Tensor:
        output_indices.fill_(-1)
        selected_count = min(self.top_k, scores.shape[1])
        if selected_count == 0:
            return output_indices
        columns = torch.arange(scores.shape[1], device=scores.device).unsqueeze(0)
        valid = (columns >= row_starts.unsqueeze(1)) & (columns < row_ends.unsqueeze(1))
        selected = scores.masked_fill(~valid, float("-inf")).topk(selected_count, dim=-1).indices
        selected_valid = torch.gather(valid, 1, selected)
        selected = selected - row_starts.unsqueeze(1)
        selected = selected.masked_fill(~selected_valid, -1)
        output_indices[:, :selected_count].copy_(selected.to(torch.int32))
        return output_indices

    def _forward_decode_torch(
        self,
        scores: torch.Tensor,
        scan_lengths: torch.Tensor,
        output_indices: torch.Tensor,
        next_n: int,
    ) -> torch.Tensor:
        output_indices.fill_(-1)
        selected_count = min(self.top_k, scores.shape[1])
        if selected_count == 0:
            return output_indices
        positions = torch.arange(scores.shape[1], device=scores.device).unsqueeze(0)
        row_indices = torch.arange(scores.shape[0], device=scores.device) // next_n
        next_n_offsets = torch.arange(scores.shape[0], device=scores.device) % next_n
        row_ends = scan_lengths[row_indices] - next_n + next_n_offsets + 1
        valid = positions < row_ends.unsqueeze(1)
        selected = scores.masked_fill(~valid, float("-inf")).topk(selected_count, dim=-1).indices
        selected_valid = torch.gather(valid, 1, selected)
        selected = selected.masked_fill(~selected_valid, -1)
        output_indices[:, :selected_count].copy_(selected.to(torch.int32))
        return output_indices
