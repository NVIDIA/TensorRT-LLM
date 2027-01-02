# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Physical latent placement and selection sharing for the ML4 decode cache."""

from __future__ import annotations

import os
from collections.abc import Mapping as MappingABC
from collections.abc import Sequence
from dataclasses import dataclass

from tensorrt_llm._utils import normalize_disagg_role

# DSpark verifies the current token and three proposals. The overlap scheduler
# may reserve two steps plus the allocator's two extra tokens before a flush.
VERIFY_TOKENS = 4
MAX_INPUT_TOKENS = 2 * VERIFY_TOKENS + 2
INDEX_TOPK = 2048
SELECTION_WIDTH = VERIFY_TOKENS * INDEX_TOPK
LOGICAL_MAX_SEQ_LEN = 1 << 20
SPARSE_PAGE_TOKENS = 32
# Explicit opt-in for matched SM103 disaggregated CTX/GEN sparse KV offload, which must match
# across CTX and GEN peers and requires the sparse offload runtime prerequisites.
# Default: unset (ordinary dense KV cache manager on both CTX and GEN).
# When to change: set to one of SUPPORTED_SPARSE_HANDOFF_DEPTHS (3, 12, 24, 33, 39, 45) on both
# CTX and GEN peers when deploying disaggregated long-context sparse KV offload.
SPARSE_HANDOFF_DEPTH_ENV = "TRTLLM_ML4_GEN_SPARSE_HANDOFF_DEPTH"
# Controls async follower-layer C2C prefetch on a dedicated CUDA stream during sparse GEN decode.
# Default: enabled when SPARSE_HANDOFF_DEPTH_ENV is active; disabled in dense mode.
# When to change: set to "0" to force synchronous follower fetches when debugging or isolating
# stream-overlap issues; "1" is only valid when SPARSE_HANDOFF_DEPTH_ENV is set.
SPARSE_PREFETCH_FOLLOWERS_ENV = "TRTLLM_ML4_GEN_SPARSE_PREFETCH_FOLLOWERS"
SUPPORTED_SPARSE_HANDOFF_DEPTHS: tuple[int, ...] = (3, 12, 24, 33, 39, 45)
SUPPORTED_SPARSE_HANDOFF_DEPTH = SUPPORTED_SPARSE_HANDOFF_DEPTHS[0]


def requested_sparse_handoff_depth(env: MappingABC[str, str] | None = None) -> int | None:
    """Parse the explicit opt-in depth for matched SM103 ML4 CTX/GEN sparse handoff.

    Unset or empty keeps the ordinary dense manager on both sides. Any non-empty
    value must explicitly select one of ``SUPPORTED_SPARSE_HANDOFF_DEPTHS``
    (3, 12, 24, 33, 39, 45); zero or unsupported values fail loudly rather than
    falling back to dense.
    """
    source = os.environ if env is None else env
    raw = source.get(SPARSE_HANDOFF_DEPTH_ENV)
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        depth = int(text, 10)
    except ValueError as exc:
        raise ValueError(
            f"{SPARSE_HANDOFF_DEPTH_ENV} must be one of {SUPPORTED_SPARSE_HANDOFF_DEPTHS} "
            f"when set, got {raw!r}"
        ) from exc
    if depth not in SUPPORTED_SPARSE_HANDOFF_DEPTHS:
        raise ValueError(
            f"{SPARSE_HANDOFF_DEPTH_ENV} supports only depths "
            f"{SUPPORTED_SPARSE_HANDOFF_DEPTHS}, got {depth}"
        )
    return depth


def requested_sparse_prefetch_followers(
    env: MappingABC[str, str] | None = None,
    *,
    handoff_depth: int | None = None,
) -> bool:
    """Resolve whether SM103 ML4 GEN sparse follower prefetch is requested.

    When an active sparse handoff depth is selected (either passed via
    ``handoff_depth`` or set in ``TRTLLM_ML4_GEN_SPARSE_HANDOFF_DEPTH``),
    follower prefetch defaults to ``True`` when
    ``TRTLLM_ML4_GEN_SPARSE_PREFETCH_FOLLOWERS`` is unset or empty, honors
    ``'0'`` as an explicit opt-out (``False``), and honors ``'1'`` as ``True``.
    When no sparse handoff depth is active (default dense mode), unset, empty,
    or ``'0'`` returns ``False``, while ``'1'`` raises :class:`ValueError`. Any
    value other than ``'0'``, ``'1'``, or empty fails loudly with
    :class:`ValueError`.
    """
    source = os.environ if env is None else env
    raw = source.get(SPARSE_PREFETCH_FOLLOWERS_ENV)
    text = "" if raw is None else raw.strip()
    if text not in ("", "0", "1"):
        raise ValueError(
            f"{SPARSE_PREFETCH_FOLLOWERS_ENV} must be '0', '1', or empty when set, got {raw!r}"
        )
    if text == "0":
        return False
    depth = requested_sparse_handoff_depth(source) if handoff_depth is None else handoff_depth
    if text == "1":
        if depth is None:
            raise ValueError(
                f"{SPARSE_PREFETCH_FOLLOWERS_ENV}=1 requires {SPARSE_HANDOFF_DEPTH_ENV} to be set "
                f"to one of {SUPPORTED_SPARSE_HANDOFF_DEPTHS}"
            )
        return True
    return type(depth) is int and depth in SUPPORTED_SPARSE_HANDOFF_DEPTHS


def resolved_disagg_role(
    disagg_role: str | None = None, *, env: MappingABC[str, str] | None = None
) -> str | None:
    """Return ``'context'`` or ``'generation'`` when explicitly published, else ``None``."""
    if disagg_role is not None:
        return normalize_disagg_role(disagg_role)
    source = os.environ if env is None else env
    return normalize_disagg_role(source.get("TRTLLM_DISAGG_ROLE"))


def expected_dspark_manager_max_seq_len(*, disable_overlap_scheduler: bool = False) -> int:
    """Return the manager max_seq_len expanded by py_executor_creator for 1M DSpark K=3."""
    steps = 1 if disable_overlap_scheduler else 2
    headroom = steps * (VERIFY_TOKENS - 1) + (VERIFY_TOKENS - 2)
    return LOGICAL_MAX_SEQ_LEN + headroom


def scratch_elements(batch: int) -> tuple[int, ...]:
    """Int32 extents for one serial model, shared across graph profiles and groups.

    The three selection-width arrays hold union ordinals, their inverse map
    and the current member's attention slots. The remaining arrays are the
    current token write slots, request indices and per-request unit counts.
    """
    width = batch * SELECTION_WIDTH
    return width, width, width, batch * VERIFY_TOKENS, batch, batch


@dataclass(frozen=True, slots=True)
class Ml4SparseLayout:
    """Model-layer IDs in execution order, independent of native buffer order."""

    resident: tuple[int, ...]
    offloaded: tuple[int, ...]
    protected: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...]

    def selection_owners(self) -> dict[int, int | None]:
        """Singletons resolve independently. The first sparse member leads a shared run."""
        return {
            layer: group[0] if len(group) > 1 else None for group in self.groups for layer in group
        }


def plan_sparse_layout(
    sources: Sequence[int],
    indexers: Sequence[bool],
    *,
    depth: int = 0,
    layer_ids: Sequence[int] | None = None,
) -> Ml4SparseLayout:
    """Choose trailing independent owners, or validate an explicit set of model layers.

    A selection can cross the placement boundary. Its indexer still runs on
    the original full layer, even if the first sparse member comes later.
    """
    if not sources or len(sources) != len(indexers) or not indexers[0]:
        raise ValueError("ML4 requires one indexer flag per layer and a full first indexer")
    if any(
        not 0 <= source <= layer or sources[source] != source
        for layer, source in enumerate(sources)
    ):
        raise ValueError("ML4 KV sources must be current or earlier owners")
    owners = [i for i, source in enumerate(sources) if source == i]
    protected = {source for i, source in enumerate(sources) if source != i}
    eligible = [i for i in owners if i not in protected]
    if layer_ids is None:
        if type(depth) is not int or not 0 <= depth <= len(eligible):
            raise ValueError(f"ML4 offload depth must be in [0, {len(eligible)}]")
        selected = set(eligible[len(eligible) - depth :])
    else:
        if depth or any(type(i) is not int for i in layer_ids):
            raise ValueError("Specify either a depth or explicit integer ML4 layer IDs")
        selected = set(layer_ids)
        if len(selected) != len(layer_ids) or not selected.issubset(eligible):
            raise ValueError("ML4 offload requires distinct owners without KV sharers")
    if len(selected) == len(owners):
        raise ValueError("ML4 requires a resident latent pool")

    runs: dict[int, list[int]] = {}
    indexer = 0
    for layer, full in enumerate(indexers):
        if full:
            indexer = layer
        if layer in selected:
            runs.setdefault(indexer, []).append(layer)
    return Ml4SparseLayout(
        resident=tuple(i for i in owners if i not in selected),
        offloaded=tuple(sorted(selected)),
        protected=tuple(sorted(protected)),
        groups=tuple(tuple(members) for members in runs.values()),
    )
