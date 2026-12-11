# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attention-DP decode graphs sized by each rank's own batch (``TLLM_ADP_OWN_GRAPH``).

Under attention data parallelism every rank of the TP group runs its own requests, and
the decode CUDA graphs are keyed by batch size. By default every rank pads its batch with
dummy requests up to the largest batch over the ranks, so that all ranks replay a graph
of one size. A dummy row costs about as much device work as a real one (dense
projections, drafter, sampler, and the expert rows it sends through the MoE all-to-all),
and in a lock-step expert-parallel step the experts of every rank wait for those rows.

With ``TLLM_ADP_OWN_GRAPH`` set each rank pads only to its own captured size and replays
the graph of that size. The ranks still have to agree on the one thing their graphs
share: the layout of the MoE all-to-all, whose receive buffer is
``[ep_size, max tokens per rank]`` and whose per-sender row counts travel on the device
(the dispatch kernel's ``recv_counters``). So every graph is captured, and replayed, with
``all_rank_num_tokens`` set to a *layout*: the rank's own token count at its own index and
the layout's token count everywhere else. The layouts are the value of
``TLLM_ADP_OWN_GRAPH``: a comma-separated list of captured batch sizes, or ``1`` / ``on``
for the largest captured size alone (the largest size is always one of them). A step's
layout is the smallest one that holds the largest padded batch over the ranks, agreed
from the same per-step exchange
that already decides graph eligibility. The layout is part of the graph key, so a graph
captured for one layout never replays under another.

Ownership and agreement invariants (each rank's graph is its own; what crosses ranks is
fixed per layout):

* every rank of a step uses the same layout, because each derives it from the same
  gathered sizes (or, during capture, from the same forced layout);
* a rank's own row count never exceeds the layout (its padded size is a captured size no
  larger than the largest one over the ranks, and the layout holds that one);
* all ranks replay graphs or all run eagerly, decided by the existing eligibility
  exchange; an eager step keeps the real per-rank counts, as before;
* off (the variable unset or ``0``) changes nothing: no key field, no count rewrite, no
  extra capture.
"""

from __future__ import annotations

import bisect
import os
from typing import List, Optional, Sequence

from tensorrt_llm._torch.retired_env import check_retired_env

#: Environment variable that turns the own-size decode graphs on: ``1`` / ``on`` (the
#: largest captured size as the one layout) or the layouts as comma-separated batch sizes.
KNOB = "TLLM_ADP_OWN_GRAPH"
#: Retired switches of this feature and what replaced them; a set one raises.
RETIRED_KNOBS = {
    "TLLM_ADP_OWN_GRAPH_LAYOUTS": f"{KNOB}=<comma-separated batch sizes>",
    "TLLM_ADP_OWN_GRAPH_ABA": f"{KNOB} (the layouts are fixed per process)",
}

_ON = ("1", "on", "true", "yes")
_OFF = ("", "0", "off", "false", "no")


def layouts_value(environ: Optional[dict] = None) -> Optional[str]:
    """The layouts ``TLLM_ADP_OWN_GRAPH`` asks for: None when off, ``""`` for an on spelling
    (the largest captured size alone), else the comma-separated batch sizes.

    Raises:
        RetiredEnvError: for a set retired switch (``RETIRED_KNOBS``).
        ValueError: for a value that is neither an on or off spelling nor a comma-separated
            list of integers.
    """
    env = os.environ if environ is None else environ
    check_retired_env(RETIRED_KNOBS, env, context="[adp-own-graph]")
    value = str(env.get(KNOB, "")).strip().lower()
    if value in _ON:
        return ""
    if value in _OFF:
        return None
    items = [item.strip() for item in value.split(",")]
    if not all(item.isdigit() for item in items):
        raise ValueError(
            f"{KNOB}={value!r}: expected one of {_ON + _OFF[1:]} or comma-separated batch sizes"
        )
    return value


def enabled(environ: Optional[dict] = None) -> bool:
    """Whether ``TLLM_ADP_OWN_GRAPH`` asks for own-size decode graphs.

    Raises:
        ValueError: as ``layouts_value``.
    """
    return layouts_value(environ) is not None


def parse_layouts(value: Optional[str], supported_batch_sizes: Sequence[int]) -> List[int]:
    """The layouts (ascending batch sizes) from the value of ``TLLM_ADP_OWN_GRAPH``.

    An empty value gives the largest supported size alone. The largest supported size is
    always added, so every padded batch has a layout that holds it.

    Raises:
        ValueError: for an entry that is not an integer or not a captured batch size.
    """
    sizes = sorted(set(int(size) for size in supported_batch_sizes))
    if not sizes:
        return []
    layouts = {sizes[-1]}
    for item in (value or "").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            layout = int(item)
        except ValueError as error:
            raise ValueError(f"{KNOB}: {item!r} is not an integer") from error
        if layout not in sizes:
            raise ValueError(f"{KNOB}: {layout} is not a captured CUDA graph batch size {sizes}")
        layouts.add(layout)
    return sorted(layouts)


def layout_for(max_batch_size: int, layouts: Sequence[int]) -> int:
    """The smallest layout that holds ``max_batch_size`` rows-of-requests, or 0 if none."""
    index = bisect.bisect_left(list(layouts), max_batch_size)
    if index == len(layouts):
        return 0
    return int(layouts[index])


def layout_all_rank_num_tokens(
    gathered: Sequence[int], tp_rank: int, layout_num_tokens: int
) -> List[int]:
    """``all_rank_num_tokens`` of an own-size graph step: own count at ``tp_rank``, the
    layout's count elsewhere.

    Raises:
        ValueError: when the rank's own count exceeds the layout (the layout would not
            hold its rows) or ``tp_rank`` is outside ``gathered``.
    """
    if not 0 <= tp_rank < len(gathered):
        raise ValueError(f"tp_rank {tp_rank} outside the gathered counts {list(gathered)}")
    own = int(gathered[tp_rank])
    if own > layout_num_tokens:
        raise ValueError(
            f"{KNOB}: rank {tp_rank} holds {own} tokens, more than the layout's "
            f"{layout_num_tokens} (gathered {list(gathered)})"
        )
    counts = [int(layout_num_tokens)] * len(gathered)
    counts[tp_rank] = own
    return counts
