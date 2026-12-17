# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_VERIFY_NOGATHER: the verify rows of the target's hidden states for the logits processor without the identity
``hidden_states[spec_metadata.gather_ids]`` copy (``SpecDecOneEngineForCausalLM._verify_hidden_states``).

On a decode-only, non-ragged step every token is a verify row: the runner extends ``gather_ids`` with
``range(first, first + 1 + D)`` for each generation request in token order, so ``gather_ids`` is ``arange(rows)``
whenever it has one entry per row (a request with fewer gathered rows, such as a first-draft request, makes it shorter).
The head then reads the same rows of the same contiguous, equally aligned buffer, so the logits are the gathered ones
bit for bit; the step loses one gather launch and its boundary on the verify path. Shapes and host state only, so the
decision is fixed per captured graph.

Contract: no context requests, not a ragged verify, ``gather_ids`` with exactly one entry per row of a contiguous 2-D
``hidden_states`` whose data pointer is 256-byte aligned (as the gathered copy's); anything else gathers as before.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm.logger import logger

_ALIGN = 256
_LOGGED: set = set()


def outside_contract(hidden_states: torch.Tensor, attn_metadata, spec_metadata) -> Optional[str]:
    """Why the rows need the gather, or None when ``gather_ids`` is the identity (see the module docstring)."""
    if spec_metadata is None or getattr(spec_metadata, "gather_ids", None) is None:
        return "no gather_ids"
    if getattr(attn_metadata, "num_contexts", 1) != 0:
        return "context requests in the step"
    if getattr(spec_metadata, "is_ragged_verify", False):
        return "ragged verify"
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.dim() != 2:
        return "hidden states not 2-D"
    rows = int(hidden_states.shape[0])
    if rows == 0 or int(spec_metadata.gather_ids.shape[0]) != rows:
        return f"{int(spec_metadata.gather_ids.shape[0])} gathered of {rows} rows"
    if not hidden_states.is_contiguous() or hidden_states.data_ptr() % _ALIGN != 0:
        return "hidden states not contiguous and 256-byte aligned"
    return None


def verify_rows(hidden_states: torch.Tensor, attn_metadata, spec_metadata) -> torch.Tensor:
    """``hidden_states[spec_metadata.gather_ids]`` bit for bit: ``hidden_states`` itself when the gather is the
    identity, else the gather."""
    reason = outside_contract(hidden_states, attn_metadata, spec_metadata)
    key = reason if reason is not None else "taken"
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            "[M3.1 DEP] DEP_VERIFY_NOGATHER "
            + (
                f"not taken ({reason}); the rows are gathered"
                if reason is not None
                else f"taken: {int(hidden_states.shape[0])} verify rows without the gather_ids copy"
            )
        )
    if reason is not None:
        return hidden_states[spec_metadata.gather_ids]
    return hidden_states


def engagement() -> str:
    """The log line's state: what the hook does in this process."""
    return "engaged (decode-only verify rows without the identity gather_ids copy)"


def log_engagement() -> None:
    logger.info(f"[M3.1 DEP] DEP_VERIFY_NOGATHER: {engagement()}")
