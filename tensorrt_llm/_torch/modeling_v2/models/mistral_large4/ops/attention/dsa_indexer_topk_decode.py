# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-level decode indexer top-k op dispatching across radix, cluster-radix, and TRT-LLM kernels.

Fixes compiled launchers and shape boundaries once at load (via :func:`build_decode_topk_selector`),
then dispatches every decode / verification step inside :class:`DsaIndexerTopkDecode` by static
input shape (``next_n``, row count, column count, dtype) so ModelCore and Target modules carry no
kernel-selection branches.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

import torch

from tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host import (
    _device_profile_key,
    _unpack_device_profile,
    _varlen_launcher,
)
from tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host import (
    run_varlen as selfsampling_topk_run_varlen,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.common import _TOPK_DECODE_COLUMNS
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._gvr_ragged_topk_decode import (
    MAX_REQS_PER_LAUNCH as GVR_RAGGED_MAX_REQS,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._gvr_ragged_topk_decode import (
    CompiledGvrRaggedTopk,
    build_gvr_ragged_topk,
    run_gvr_ragged_topk,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    DEFAULT_VERIFY_CLUSTERS,
    TOP_K,
    CompiledClusterRadixTopkDecode,
    CompiledRadixTopkDecode,
    cluster_radix_topk_decode,
    cute_dsl_radix_topk_decode,
    reachable_cluster_sizes,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    build as build_radix_topk_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    build_cluster_variants as build_cluster_topk_verify,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.indexer_topk_decode import (
    indexer_topk_decode,
)

__all__ = [
    "HIGHB_TOPK_BACKEND_ENV",
    "HIGHB_TOPK_BACKENDS",
    "CompiledDecodeTopkSelector",
    "DsaIndexerTopkDecode",
    "build_decode_topk_selector",
    "dsa_indexer_topk_decode",
    "requested_highb_topk_backend",
]

_GVR_RAGGED_MAX_ROWS = GVR_RAGGED_MAX_REQS * 4
# Load-time selector for the lossless FP32 decode-verify top-k backend when rows > 128 (mbs > 32
# with DSpark K=3, e.g. DEP16 high-batch long-context ragged workloads). Read once at model load.
# Default: "gvr_varlen" (single-pass varlen GVR kernel).
# When to change: set to "cluster_radix" (auto cluster ladder), "cluster_radix_c4", or
# "cluster_radix_c8" when serving high-batch ragged straggler workloads where clustered radix
# top-k outperforms GVR varlen on SM103.
HIGHB_TOPK_BACKEND_ENV = "TRTLLM_ML4_HIGHB_TOPK_BACKEND"
HIGHB_TOPK_BACKENDS = ("gvr_varlen", "cluster_radix", "cluster_radix_c4", "cluster_radix_c8")
_HIGHB_CLUSTER_OVERRIDE: dict[str, int] = {"cluster_radix_c4": 4, "cluster_radix_c8": 8}


def requested_highb_topk_backend(env: Mapping[str, str] | None = None) -> str:
    """Resolve the lossless FP32 high-B (``rows > 128``) decode verify top-k backend.

    Defaults to ``"gvr_varlen"``; set ``TRTLLM_ML4_HIGHB_TOPK_BACKEND`` to ``"cluster_radix"``
    (auto ladder), ``"cluster_radix_c4"``, or ``"cluster_radix_c8"`` to route ``rows > 128``
    through exact FP32 ``cluster_radix_topk_decode``.
    """
    source = os.environ if env is None else env
    raw = source.get(HIGHB_TOPK_BACKEND_ENV)
    if raw is None or not raw.strip():
        return "gvr_varlen"
    val = raw.strip().lower()
    if val not in HIGHB_TOPK_BACKENDS:
        raise ValueError(
            f"{HIGHB_TOPK_BACKEND_ENV} must be one of {HIGHB_TOPK_BACKENDS}, got {raw!r}"
        )
    return val


@dataclass(frozen=True)
class CompiledDecodeTopkSelector:
    """Load-time compiled launchers and fixed shape boundaries for :data:`dsa_indexer_topk_decode`."""

    top_k: int
    single_compiled: CompiledRadixTopkDecode | None = None
    verify_compiled: (
        CompiledClusterRadixTopkDecode | Mapping[int, CompiledClusterRadixTopkDecode] | None
    ) = None
    verify_columns: tuple[int, int] = (0, 0)
    verify_rows: tuple[int, ...] = ()
    gvr_ragged_compiled: CompiledGvrRaggedTopk | None = None
    gvr_workspace: torch.Tensor | None = None
    gvr_max_ctx_len: int = 0
    gvr_min_rows: int = 16
    gvr_use_pdl: bool = False
    highb_backend: str = "gvr_varlen"
    highb_verify_compiled: (
        CompiledClusterRadixTopkDecode | Mapping[int, CompiledClusterRadixTopkDecode] | None
    ) = None


def _warm_gvr_varlen_decode(
    device_id: int,
    max_ctx_len: int,
    top_k: int,
    rows_to_warm: tuple[int, ...],
    *,
    use_pdl: bool,
) -> None:
    """Pre-compile GVR varlen launchers for ``rows > 128`` ahead of CUDA graph capture."""
    if not rows_to_warm or max_ctx_len <= 0:
        return
    num_sms, sm_version = _unpack_device_profile(_device_profile_key(device_id))
    aligned_npad = ((max_ctx_len + 255) // 256) * 256
    npads = {aligned_npad}
    if max_ctx_len % 4 == 0:
        npads.add(max_ctx_len)
    for npad in sorted(npads):
        n_env = min(max(max_ctx_len, 1), npad)
        for num_rows in rows_to_warm:
            _varlen_launcher(
                num_rows,
                npad,
                top_k,
                n_env,
                4,
                1,
                num_sms,
                sm_version,
                det=False,
                wide_cta_rows=True,
                pdl=use_pdl,
                r_cap=0,
            )


def build_decode_topk_selector(
    device_id: int,
    max_ctx_len: int,
    top_k: int,
    *,
    sm_count: int | None = None,
    use_pdl: bool = False,
    verify_columns: tuple[int, int] | None = None,
    verify_rows: tuple[int, ...] = (),
    gvr_workspace: torch.Tensor | None = None,
    gvr_min_rows: int = 16,
    highb_backend: str | None = None,
) -> CompiledDecodeTopkSelector:
    """Compile all reachable decode top-k launchers for ``max_ctx_len`` once before capture."""
    resolved_highb = (
        requested_highb_topk_backend()
        if highb_backend is None
        else str(highb_backend).strip().lower()
    )
    if resolved_highb not in HIGHB_TOPK_BACKENDS:
        raise ValueError(
            f"highb_backend must be one of {HIGHB_TOPK_BACKENDS}, got {highb_backend!r}"
        )
    lo, hi = _TOPK_DECODE_COLUMNS
    single = (
        build_radix_topk_decode(device_id, next_n=1)
        if lo <= max_ctx_len <= hi and top_k == TOP_K
        else None
    )
    verify = None
    highb_verify = None
    v_cols = (0, 0)
    v_rows: tuple[int, ...] = ()
    gvr_ragged = None
    gvr_ws = None
    gvr_max_ctx = 0
    if verify_columns is not None:
        v_lo, v_hi = verify_columns
        if v_lo <= max_ctx_len <= v_hi and top_k == TOP_K:
            sms = (
                sm_count
                if sm_count is not None
                else torch.cuda.get_device_properties(device_id).multi_processor_count
            )
            v_cols = (v_lo, v_hi)
            v_rows = tuple(verify_rows)
            highb_rows = tuple(r for r in v_rows if r > _GVR_RAGGED_MAX_ROWS and r % 4 == 0)
            highb_uses_cluster = resolved_highb != "gvr_varlen"
            if gvr_workspace is not None:
                gvr_ws = gvr_workspace
                gvr_max_ctx = int(max_ctx_len)
                ragged_rows = tuple(
                    r for r in v_rows if gvr_min_rows <= r <= _GVR_RAGGED_MAX_ROWS and r % 4 == 0
                )
                if ragged_rows:
                    gvr_ragged = build_gvr_ragged_topk(
                        device_id, next_n=4, top_k=top_k, use_pdl=use_pdl, sm_count=sms
                    )
                if highb_rows and not highb_uses_cluster:
                    _warm_gvr_varlen_decode(
                        device_id, max_ctx_len, top_k, highb_rows, use_pdl=use_pdl
                    )
                cluster_rows = tuple(
                    r
                    for r in v_rows
                    if r < gvr_min_rows
                    or r % 4 != 0
                    or (highb_uses_cluster and r > _GVR_RAGGED_MAX_ROWS)
                )
            else:
                cluster_rows = v_rows
            if cluster_rows:
                clusters = reachable_cluster_sizes(
                    cluster_rows, max_ctx_len, sms, DEFAULT_VERIFY_CLUSTERS
                )
                override_cluster = _HIGHB_CLUSTER_OVERRIDE.get(resolved_highb)
                if override_cluster is not None and highb_rows:
                    clusters = tuple(sorted(set(clusters) | {override_cluster}))
                elif highb_uses_cluster and highb_rows:
                    # Include portable C=4/8 variants alongside the reachable ladder so high-B
                    # auto selection can pick C=4 on 152-SM SM103 even if low-B rows also exist.
                    clusters = tuple(sorted(set(clusters) | {4, 8}))
                verify = build_cluster_topk_verify(
                    device_id, next_n=4, clusters=clusters, use_pdl=use_pdl
                )
                if highb_uses_cluster and highb_rows:
                    highb_verify = (
                        verify[override_cluster] if override_cluster is not None else verify
                    )
    return CompiledDecodeTopkSelector(
        top_k=top_k,
        single_compiled=single,
        verify_compiled=verify,
        verify_columns=v_cols,
        verify_rows=v_rows,
        gvr_ragged_compiled=gvr_ragged,
        gvr_workspace=gvr_ws,
        gvr_max_ctx_len=gvr_max_ctx,
        gvr_min_rows=gvr_min_rows,
        gvr_use_pdl=use_pdl,
        highb_backend=resolved_highb,
        highb_verify_compiled=highb_verify,
    )


def _uses_gvr_ragged(
    logits: torch.Tensor, next_n: int, selector: CompiledDecodeTopkSelector
) -> bool:
    if (
        selector.gvr_ragged_compiled is None
        or selector.gvr_workspace is None
        or next_n != 4
        or logits.dtype != torch.float32
    ):
        return False
    rows, cols = logits.shape
    v_lo, v_hi = selector.verify_columns
    return (
        selector.gvr_min_rows <= rows <= _GVR_RAGGED_MAX_ROWS
        and rows % 4 == 0
        and rows in selector.verify_rows
        and v_lo <= cols <= v_hi
    )


def _uses_gvr_varlen(
    logits: torch.Tensor, next_n: int, selector: CompiledDecodeTopkSelector
) -> bool:
    if (
        selector.highb_backend != "gvr_varlen"
        or selector.gvr_workspace is None
        or selector.gvr_max_ctx_len <= 0
        or next_n != 4
        or logits.dtype != torch.float32
    ):
        return False
    rows, cols = logits.shape
    v_lo, v_hi = selector.verify_columns
    return (
        rows > _GVR_RAGGED_MAX_ROWS
        and rows % 4 == 0
        and rows in selector.verify_rows
        and v_lo <= cols <= v_hi
    )


def _uses_cluster_verify(
    logits: torch.Tensor, next_n: int, selector: CompiledDecodeTopkSelector
) -> bool:
    if selector.verify_compiled is None or next_n != 4 or logits.dtype != torch.float32:
        return False
    v_lo, v_hi = selector.verify_columns
    return logits.shape[0] in selector.verify_rows and v_lo <= logits.shape[1] <= v_hi


def _cluster_verify_compiled(
    logits: torch.Tensor, selector: CompiledDecodeTopkSelector
) -> CompiledClusterRadixTopkDecode | Mapping[int, CompiledClusterRadixTopkDecode]:
    if logits.shape[0] > _GVR_RAGGED_MAX_ROWS and selector.highb_verify_compiled is not None:
        return selector.highb_verify_compiled
    assert selector.verify_compiled is not None
    return selector.verify_compiled


def _uses_single_radix(
    logits: torch.Tensor, next_n: int, selector: CompiledDecodeTopkSelector
) -> bool:
    if next_n != 1 or selector.single_compiled is None or selector.top_k != TOP_K:
        return False
    if not isinstance(logits, torch.Tensor):
        return True
    lo, hi = _TOPK_DECODE_COLUMNS
    return (
        logits.dtype == torch.float32
        and logits.dim() == 2
        and logits.shape[0] > 0
        and lo <= logits.shape[1] <= hi
        and logits.stride(1) == 1
        and logits.shape[1] % 8 == 0
        and logits.stride(0) % 8 == 0
        and logits.data_ptr() % 32 == 0
    )


def _validate_gvr_decode(
    logits: torch.Tensor,
    kv_lens: torch.Tensor,
    indices: torch.Tensor,
    next_n: int,
    selector: CompiledDecodeTopkSelector,
) -> None:
    if logits.dtype != torch.float32 or not logits.is_cuda:
        raise ValueError(f"logits must be CUDA float32, got {logits.dtype} on {logits.device}")
    if logits.stride(1) != 1:
        raise ValueError(f"logits inner stride must be 1, got {logits.stride(1)}")
    rows, cols = logits.shape
    if rows % next_n != 0:
        raise ValueError(f"logits rows {rows} must be a multiple of next_n={next_n}")
    if kv_lens.dtype != torch.int32 or kv_lens.shape != (rows // next_n,):
        raise ValueError(
            f"seq_lens must be int32 [{rows // next_n}], got {tuple(kv_lens.shape)} {kv_lens.dtype}"
        )
    if (
        indices.dtype != torch.int32
        or indices.shape != (rows, selector.top_k)
        or not indices.is_contiguous()
    ):
        raise ValueError(
            f"indices must be contiguous int32 [{rows}, {selector.top_k}], "
            f"got {tuple(indices.shape)} {indices.dtype}"
        )
    if kv_lens.numel() and not torch.cuda.is_current_stream_capturing():
        if int(kv_lens.max()) > cols:
            raise ValueError(f"seq_lens max {int(kv_lens.max())} exceeds logits width {cols}")


class DsaIndexerTopkDecode(OpWrapper):
    """Select each decode / verification row's top-k indices using the compiled selector for its shape.

    Dispatches across:
    1. Dynamic ragged split-K GVR (``rows in [gvr_min_rows, 128]``) and single-pass GVR varlen
       (``rows > 128``) for DSpark verification (``next_n=4``) when a GVR workspace is bound;
    2. :data:`cluster_radix_topk_decode` for remaining DSpark verification rows (``next_n=4``)
       within the load-time compiled verify row/column envelope;
    3. :data:`cute_dsl_radix_topk_decode` for single-token decode (``next_n=1``) within
       ``_TOPK_DECODE_COLUMNS``;
    4. :data:`indexer_topk_decode` for all remaining decode/verify shapes.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="SM107 DSpark verify cluster radix path (next_n=4, batch=1, width=32768)",
            spec=dict(next_n=4, batch=1, width=32768, enable_verify=True),
        ),
        Cell(
            why="single-token CuTe DSL radix path (next_n=1, batch=8, width=32768)",
            spec=dict(next_n=1, batch=8, width=32768, enable_verify=True),
        ),
        Cell(
            why="short-context fallback to indexer_topk_decode (next_n=4, batch=2, width=8192)",
            spec=dict(next_n=4, batch=2, width=8192, enable_verify=True),
        ),
    )

    def __call__(
        self,
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        indices: torch.Tensor,
        next_n: int,
        aux_indices: torch.Tensor,
        aux_logits: torch.Tensor,
        *,
        selector: CompiledDecodeTopkSelector,
    ) -> torch.Tensor:
        if _uses_gvr_ragged(logits, next_n, selector):
            assert selector.gvr_ragged_compiled is not None
            assert selector.gvr_workspace is not None
            return run_gvr_ragged_topk(
                logits, kv_lens, indices, selector.gvr_workspace, selector.gvr_ragged_compiled
            )
        if _uses_gvr_varlen(logits, next_n, selector):
            assert selector.gvr_workspace is not None
            selfsampling_topk_run_varlen(
                logits,
                kv_lens,
                indices,
                next_n=next_n,
                compress_ratio=1,
                max_seq_len=selector.gvr_max_ctx_len,
                workspace=selector.gvr_workspace,
                wide_cta_rows=True,
                pdl=selector.gvr_use_pdl,
            )
            return indices
        if _uses_cluster_verify(logits, next_n, selector):
            compiled = _cluster_verify_compiled(logits, selector)
            return cluster_radix_topk_decode(
                logits, kv_lens, indices, aux_indices, aux_logits, compiled=compiled
            )
        if _uses_single_radix(logits, next_n, selector):
            assert selector.single_compiled is not None
            return cute_dsl_radix_topk_decode(
                logits, kv_lens, indices, next_n=1, compiled=selector.single_compiled
            )
        return indexer_topk_decode(
            logits, kv_lens, indices, next_n, selector.top_k, 1, aux_indices, aux_logits
        )

    def reference(
        self,
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        indices: torch.Tensor,
        next_n: int,
        aux_indices: torch.Tensor,
        aux_logits: torch.Tensor,
        *,
        selector: CompiledDecodeTopkSelector,
    ) -> torch.Tensor:
        if _uses_gvr_ragged(logits, next_n, selector) or _uses_gvr_varlen(logits, next_n, selector):
            return indexer_topk_decode.reference(
                logits, kv_lens, indices, next_n, selector.top_k, 1, aux_indices, aux_logits
            )
        if _uses_cluster_verify(logits, next_n, selector):
            compiled = _cluster_verify_compiled(logits, selector)
            return cluster_radix_topk_decode.reference(
                logits, kv_lens, indices, aux_indices, aux_logits, compiled=compiled
            )
        if _uses_single_radix(logits, next_n, selector):
            assert selector.single_compiled is not None
            return cute_dsl_radix_topk_decode.reference(
                logits, kv_lens, indices, next_n=1, compiled=selector.single_compiled
            )
        return indexer_topk_decode.reference(
            logits, kv_lens, indices, next_n, selector.top_k, 1, aux_indices, aux_logits
        )

    def is_valid(
        self,
        logits: torch.Tensor,
        kv_lens: torch.Tensor,
        indices: torch.Tensor,
        next_n: int,
        aux_indices: torch.Tensor,
        aux_logits: torch.Tensor,
        *,
        selector: CompiledDecodeTopkSelector,
    ) -> None:
        if _uses_gvr_ragged(logits, next_n, selector) or _uses_gvr_varlen(logits, next_n, selector):
            _validate_gvr_decode(logits, kv_lens, indices, next_n, selector)
            return
        if _uses_cluster_verify(logits, next_n, selector):
            compiled = _cluster_verify_compiled(logits, selector)
            cluster_radix_topk_decode.is_valid(
                logits, kv_lens, indices, aux_indices, aux_logits, compiled=compiled
            )
            return
        if _uses_single_radix(logits, next_n, selector):
            assert selector.single_compiled is not None
            cute_dsl_radix_topk_decode.is_valid(
                logits, kv_lens, indices, next_n=1, compiled=selector.single_compiled
            )
            return
        indexer_topk_decode.is_valid(
            logits, kv_lens, indices, next_n, selector.top_k, 1, aux_indices, aux_logits
        )


dsa_indexer_topk_decode = DsaIndexerTopkDecode()
