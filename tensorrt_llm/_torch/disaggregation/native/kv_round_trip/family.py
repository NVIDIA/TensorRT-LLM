# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Conversation families and prompt-block digests of requests.

The requests of one agentic conversation family (a main conversation, its sub-agents and its side requests)
share long prompt prefixes and are routed to one context server. A family is the parent-session id of a request
(``subagent_affinity_id``, set by the disaggregated frontend for sub-agents and side requests), or its
conversation id when it has none: the key the conversation router places by. The admission prefilter skips the
probe of a waiting request whose family has no live record (``family_key``); the duplicate keep compares
per-block digests of the prompt tokens (``block_digests``).
"""

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

_EMPTY = np.zeros(0, dtype=np.uint64)
_WEIGHTS: Dict[int, np.ndarray] = {}


def _weights(n: int) -> np.ndarray:
    w = _WEIGHTS.get(n)
    if w is None:
        rng = np.random.default_rng(0x4B31_FA11)
        w = rng.integers(1, 1 << 63, size=n, dtype=np.uint64) | np.uint64(1)
        _WEIGHTS[n] = w
    return w


def family_key(req: Any) -> Optional[str]:
    """The conversation family of a request: its parent-session id, else its conversation id.

    Accepts an ``LlmRequest`` (``py_subagent_affinity_id``) or a queued executor request
    (``py_scheduling_params.subagent_affinity_id``). ``None`` for a dummy or multimodal request (its reuse tokens
    are not its prompt tokens) and for a request with neither id.
    """
    if getattr(req, "is_dummy_request", False) or getattr(req, "is_dummy", False):
        return None
    if getattr(req, "multimodal_hashes", None) is not None:
        return None
    parent = getattr(req, "py_subagent_affinity_id", None)
    if parent is None:
        parent = getattr(getattr(req, "py_scheduling_params", None), "subagent_affinity_id", None)
    if parent is not None:
        parent = str(parent).strip()
        if parent:
            return parent
    return conversation_id(req)


def conversation_id(req: Any) -> Optional[str]:
    """The conversation id of a request (its turns share it), or ``None``."""
    if getattr(req, "is_dummy_request", False) or getattr(req, "is_dummy", False):
        return None
    cid = getattr(getattr(req, "py_conversation_params", None), "conversation_id", None)
    if cid is None:
        return None
    cid = str(cid).strip()
    return cid or None


def prompt_tokens(req: Any) -> Tuple[Optional[Sequence[int]], int]:
    """The prompt tokens of a request and their count, or ``(None, 0)`` when they cannot be read.

    An ``LlmRequest`` gives a zero-copy view (``get_tokens_view``) where the native backend has one; a queued
    executor request gives its ``input_token_ids``.
    """
    prompt_len = getattr(req, "prompt_len", None)
    view = getattr(req, "get_tokens_view", None)
    if callable(view) and prompt_len is not None:
        return view(0), int(prompt_len)
    get = getattr(req, "get_tokens", None)
    if callable(get) and prompt_len is not None:
        return get(0), int(prompt_len)
    tokens = getattr(req, "input_token_ids", None)
    if tokens is None:
        return None, 0
    return tokens, len(tokens)


def block_digests(
    tokens: Optional[Sequence[int]], n_tokens: int, tokens_per_block: int
) -> np.ndarray:
    """A 64-bit digest of each full block of the first ``n_tokens`` tokens (a partial last block has none)."""
    if tokens is None or tokens_per_block <= 0:
        return _EMPTY
    n_full = max(0, min(int(n_tokens), len(tokens))) // tokens_per_block
    if n_full == 0:
        return _EMPTY
    n_keyed = n_full * tokens_per_block
    if isinstance(tokens, (list, tuple)):
        # A list from a copying read: convert its keyed head in one pass, without slicing it first.
        arr = np.fromiter(tokens, dtype=np.int32, count=n_keyed)
    else:
        arr = np.ascontiguousarray(np.asarray(tokens[:n_keyed]), dtype=np.int32)
    if tokens_per_block % 2 == 0:
        blocks = arr.view(np.uint64).reshape(n_full, tokens_per_block // 2)
    else:
        blocks = arr.astype(np.uint64).reshape(n_full, tokens_per_block)
    # Wraps modulo 2**64: a linear hash with fixed random odd weights.
    return np.einsum("ij,j->i", blocks, _weights(blocks.shape[1]))
