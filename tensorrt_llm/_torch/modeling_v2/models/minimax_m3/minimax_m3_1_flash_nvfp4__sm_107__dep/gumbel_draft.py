# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_GUMBEL_DRAFT: this target's use of the family Gumbel ancestral block sampler (``minimax_m3/ops/gumbel_draft``,
shared with the TP targets). The sampler, its contract and its lines are the family module's, tagged
``[M3.1 DEP] DEP_GUMBEL_DRAFT``."""

from __future__ import annotations

from ..ops import gumbel_draft as _family
from ..ops.gumbel_draft import (  # noqa: F401
    _STATE,
    block_outside_contract,
    block_sampler,
    draw_block,
)

_STATE.update(tag="[M3.1 DEP]", switch="DEP_GUMBEL_DRAFT", enabled=True)


def engagement() -> str:
    """The log line's state, under this target's tag (set again here: the family state is process-wide)."""
    _STATE.update(tag="[M3.1 DEP]", switch="DEP_GUMBEL_DRAFT", enabled=True)
    return _family.engagement()


def log_engagement() -> None:
    _STATE.update(tag="[M3.1 DEP]", switch="DEP_GUMBEL_DRAFT", enabled=True)
    _family.log_engagement()
