# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-level decode indexer top-k op dispatching across radix, cluster-radix, and TRT-LLM kernels.

Fixes compiled launchers and shape boundaries once at load (via :func:`build_decode_topk_selector`),
then dispatches every decode / verification step inside :class:`DsaIndexerTopkDecode` by static
input shape (``next_n``, row count, column count, dtype) so ModelCore and Target modules carry no
kernel-selection branches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.common import _TOPK_DECODE_COLUMNS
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
    "CompiledDecodeTopkSelector",
    "DsaIndexerTopkDecode",
    "build_decode_topk_selector",
    "dsa_indexer_topk_decode",
]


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


def build_decode_topk_selector(
    device_id: int,
    max_ctx_len: int,
    top_k: int,
    *,
    sm_count: int | None = None,
    use_pdl: bool = False,
    verify_columns: tuple[int, int] | None = None,
    verify_rows: tuple[int, ...] = (),
) -> CompiledDecodeTopkSelector:
    """Compile all reachable decode top-k launchers for ``max_ctx_len`` once before capture."""
    lo, hi = _TOPK_DECODE_COLUMNS
    single = (
        build_radix_topk_decode(device_id, next_n=1)
        if lo <= max_ctx_len <= hi and top_k == TOP_K
        else None
    )
    verify = None
    v_cols = (0, 0)
    v_rows: tuple[int, ...] = ()
    if verify_columns is not None:
        v_lo, v_hi = verify_columns
        if v_lo <= max_ctx_len <= v_hi and top_k == TOP_K:
            sms = (
                sm_count
                if sm_count is not None
                else torch.cuda.get_device_properties(device_id).multi_processor_count
            )
            clusters = reachable_cluster_sizes(
                verify_rows, max_ctx_len, sms, DEFAULT_VERIFY_CLUSTERS
            )
            verify = build_cluster_topk_verify(
                device_id, next_n=4, clusters=clusters, use_pdl=use_pdl
            )
            v_cols = (v_lo, v_hi)
            v_rows = tuple(verify_rows)
    return CompiledDecodeTopkSelector(
        top_k=top_k,
        single_compiled=single,
        verify_compiled=verify,
        verify_columns=v_cols,
        verify_rows=v_rows,
    )


def _uses_cluster_verify(
    logits: torch.Tensor, next_n: int, selector: CompiledDecodeTopkSelector
) -> bool:
    if selector.verify_compiled is None or next_n != 4 or logits.dtype != torch.float32:
        return False
    v_lo, v_hi = selector.verify_columns
    return logits.shape[0] in selector.verify_rows and v_lo <= logits.shape[1] <= v_hi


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


class DsaIndexerTopkDecode(OpWrapper):
    """Select each decode / verification row's top-k indices using the compiled selector for its shape.

    Dispatches across:
    1. :data:`cluster_radix_topk_decode` for DSpark verification (``next_n=4``) within the
       load-time compiled verify row/column envelope;
    2. :data:`cute_dsl_radix_topk_decode` for single-token decode (``next_n=1``) within
       ``_TOPK_DECODE_COLUMNS``;
    3. :data:`indexer_topk_decode` for all remaining decode/verify shapes.
    """

    ARCHS = frozenset({Arch.SM_107})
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
        if _uses_cluster_verify(logits, next_n, selector):
            assert selector.verify_compiled is not None
            return cluster_radix_topk_decode(
                logits, kv_lens, indices, aux_indices, aux_logits, compiled=selector.verify_compiled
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
        if _uses_cluster_verify(logits, next_n, selector):
            assert selector.verify_compiled is not None
            return cluster_radix_topk_decode.reference(
                logits, kv_lens, indices, aux_indices, aux_logits, compiled=selector.verify_compiled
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
        if _uses_cluster_verify(logits, next_n, selector):
            assert selector.verify_compiled is not None
            cluster_radix_topk_decode.is_valid(
                logits, kv_lens, indices, aux_indices, aux_logits, compiled=selector.verify_compiled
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
