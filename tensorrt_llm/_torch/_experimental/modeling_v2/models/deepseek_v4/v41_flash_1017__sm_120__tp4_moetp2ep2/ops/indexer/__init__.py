# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""cz-inference-engine's row-parallel CSA2 indexer (04989526): FP4 paged scoring + exact radix select.

``rowpar_decode_select`` / ``prefill_shared_select`` are the entry points the shared CSA2 indexer calls (see
INTEGRATION.md); both return ``None`` when the route does not apply.
"""

from .cand import prefill_candidate_scores
from .rowpar import RowParIndexerOverride, prefill_shared_select, rowpar_decode_select, warmup_decode
from .scores import paged_decode_scores, prefill_scores, unpack_index_rows
from .select import index_select

__all__ = [
    "RowParIndexerOverride",
    "index_select",
    "paged_decode_scores",
    "prefill_candidate_scores",
    "prefill_scores",
    "prefill_shared_select",
    "rowpar_decode_select",
    "unpack_index_rows",
    "warmup_decode",
]
