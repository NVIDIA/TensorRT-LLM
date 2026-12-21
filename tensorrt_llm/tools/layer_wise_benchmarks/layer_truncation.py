# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a model with only its first N decoder layers, for the layer-wise benchmark engine path.

Config: ``num_hidden_layers`` becomes N on the top-level config and on nested text / LLM configs,
and any list or tuple attribute whose length equals the original layer count (a per-layer
schedule such as ``layer_types``, also one level down in a dict attribute such as
``sparse_attention_config``) keeps its first N entries. Index lists (``full_attn_layers``) are
left as is; models filter them against ``num_hidden_layers``.

Checkpoint and per-layer quantization keys ``[...model.]layers.{i}....``: kept for ``i < N``;
layers stored past the original count (MTP / next-n modules at ``L..L+k-1``) move to
``N..N+k-1``; the rest are dropped.

``untruncated(config)`` shows the original fields to a check that pins the checkpoint's shape
(a modeling_v2 route).
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import re
from typing import Any, List, Optional, Tuple

_ORIGINAL_FIELDS_ATTR = "_lwb_original_fields"
_BUILD_FIELDS_ATTR = "_lwb_build_fields"
# Decoder layers sit under ``model.``, ``language_model.model.`` or ``model.language_model.``;
# other towers (``vision_tower.encoder.layers.``) are left alone.
_LAYER_KEY = re.compile(r"^((?:.*\b(?:language_)?model\.)?layers\.)(\d+)(\..*)$")
_LAYER_IN_PATTERN = re.compile(r"(\blayers\.)(\d+)\b")
_MODEL_LAYER_PREFIX = re.compile(r"(model\.layers\.|re:\^?model\\\.layers\\\.)(\d+)(?=\\?\.|\$?$)")
_NESTED = ("text_config", "llm_config", "language_config")


def _cut(value: Any, n: int, total: int) -> Any:
    """``value`` with its per-layer lists cut to ``n``, or ``value`` itself if it has none."""
    if isinstance(value, (list, tuple)) and len(value) == total:
        return type(value)(value[:n])
    if isinstance(value, dict):
        cut = {
            k: _cut(v, n, total) if isinstance(v, (list, tuple)) else v for k, v in value.items()
        }
        return cut if any(cut[k] is not value[k] for k in value) else value
    return value


def _truncate_one(config: Any, n: int) -> List[str]:
    total = getattr(config, "num_hidden_layers", None)
    if not isinstance(total, int) or total <= n:
        return []
    original = {"num_hidden_layers": total}
    for name, value in list(vars(config).items()):
        cut = value if name == "architectures" else _cut(value, n, total)
        if cut is not value:
            original[name] = value
            setattr(config, name, cut)
    config.num_hidden_layers = n
    setattr(config, _ORIGINAL_FIELDS_ATTR, original)
    return list(original)


def _with_nested(config: Any) -> list:
    return [c for c in (config, *(getattr(config, a, None) for a in _NESTED)) if c is not None]


def truncate_config(config: Any, n: int) -> List[str]:
    """Keep the first ``n`` decoder layers of ``config`` and its nested configs, in place.

    Returns the fields it cut (``text_config.layer_types``), empty if none had more than ``n``:
    a list is cut by its length alone, so the caller logs them.
    """
    cut = []
    for prefix, c in [("", config), *((f"{a}.", getattr(config, a, None)) for a in _NESTED)]:
        if c is not None:
            cut += [prefix + name for name in _truncate_one(c, n)]
    return cut


class _BuildFields(dict[str, Any]):
    """Only a benchmark retry can supply these fields. Ignore ordinary checkpoint metadata."""


def build_config(config: Any) -> Any:
    """Read a decoder config with its active layer count and schedules during a shape check."""
    fields = getattr(config, _BUILD_FIELDS_ATTR, None)
    if not isinstance(fields, _BuildFields):
        return config
    view = copy.copy(config)
    for name, value in fields.items():
        setattr(view, name, value)
    return view


@contextlib.contextmanager
def untruncated(config: Any):
    """Show the fields ``truncate_config`` changed on ``config`` and its nested configs as they were."""
    swapped = []
    try:
        for c in _with_nested(config):
            original = getattr(c, _ORIGINAL_FIELDS_ATTR, None)
            if not original or hasattr(c, _BUILD_FIELDS_ATTR):
                continue
            truncated = _BuildFields((name, getattr(c, name)) for name in original)
            setattr(c, _BUILD_FIELDS_ATTR, truncated)
            swapped.append((c, truncated))
            for name, value in original.items():
                setattr(c, name, value)
        yield
    finally:
        for c, truncated in swapped:
            delattr(c, _BUILD_FIELDS_ATTR)
            for name, value in truncated.items():
                setattr(c, name, value)


def checkpoint_num_layers(checkpoint_dir: Optional[str]) -> Optional[int]:
    """The decoder layer count the checkpoint's own ``config.json`` states."""
    if not checkpoint_dir:
        return None
    path = os.path.join(checkpoint_dir, "config.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        cfg = json.load(f)
    for nested in (cfg, *(cfg.get(a) or {} for a in _NESTED)):
        if isinstance(nested.get("num_hidden_layers"), int):
            return nested["num_hidden_layers"]
    return None


def renumber_layer_patterns(patterns: List[str], n: int, total: int) -> List[str]:
    """Move MTP exclusions with their weights. Ignore removed decoder rules at reused indices."""

    def renumber(m: re.Match[str]) -> str:
        i = int(m.group(2))
        return f"{m.group(1)}{i - total + n}" if i >= total else m.group(0)

    result = []
    for pattern in patterns:
        # A prefix glob at the first MTP index may already cover the original layer.
        if pattern == f"model.layers.{n}*" and not str(total).startswith(str(n)):
            continue
        # Drop only literal model.layers indices. Other patterns can match retained layers.
        layer = _MODEL_LAYER_PREFIX.match(pattern)
        if layer is None or "|" in pattern:
            result.append(_LAYER_IN_PATTERN.sub(renumber, pattern))
            continue
        if n <= int(layer[2]) < total:
            continue
        result.append(renumber(layer) + pattern[layer.end() :])
    return result


def filter_layer_keys(entries: Any, n: int, total: int) -> Tuple[int, int]:
    """Hide the decoder layers ``n..total-1`` of ``entries`` in place; returns (dropped, moved)."""
    if total <= n:
        return 0, 0
    dropped = 0
    moves = []
    # Item access only: the loader's lazy weights dict (ConsumableWeightsDict) has no pop.
    for key in list(entries.keys()):
        m = _LAYER_KEY.match(key)
        if m is None or int(m.group(2)) < n:
            continue
        i = int(m.group(2))
        if i < total:
            del entries[key]
            dropped += 1
        else:
            moves.append((key, f"{m.group(1)}{i - total + n}{m.group(3)}"))
    # Moved after every drop, all sources deleted before any write: a new name can be the name
    # of a dropped key or of another moved key (several next-n layers, n + k > total).
    values = [entries[key] for key, _ in moves]
    for key, _ in moves:
        del entries[key]
    for (_, new_key), value in zip(moves, values):
        entries[new_key] = value
    return dropped, len(moves)
