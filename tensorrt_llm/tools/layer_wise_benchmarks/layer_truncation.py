# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a contiguous decoder-layer window for the layer-wise benchmark engine.

Config: ``num_hidden_layers`` becomes ``stop - start`` on the top-level config and on nested text /
LLM configs, and any list or tuple attribute whose length equals the original layer count (a
per-layer schedule such as ``layer_types``, also one level down in a dict attribute such as
``sparse_attention_config``) keeps entries ``[start:stop]``. The Nemotron-H string
``hybrid_override_pattern`` is sliced the same way. ``first_k_dense_replace`` shifts to
``max(0, min(stop, k) - start)``. For prefix slices (``start == 0``), index lists
(``full_attn_layers``) are left as is because models filter them against ``num_hidden_layers``; for
middle windows (``start > 0``), ``full_attn_layers`` is shifted by ``-start`` and filtered to
``[0, stop - start)``.

Checkpoint and per-layer quantization keys ``[...model.]layers.{i}....``: kept for
``start <= i < stop`` (renumbered to ``i - start`` when ``start > 0``); layers stored past the
original count (MTP / next-n modules at ``L..L+k-1``) move to ``(stop - start)..(stop - start + k - 1)``;
the rest are dropped.

``untruncated(config)`` shows the original fields to a check that pins the checkpoint's shape
(a modeling_v2 route).
"""

from __future__ import annotations

import contextlib
import copy
import fnmatch
import json
import os
import re
from typing import Any, List, Optional, Tuple

_ORIGINAL_FIELDS_ATTR = "_lwb_original_fields"
_BUILD_FIELDS_ATTR = "_lwb_build_fields"
# Decoder layers sit under ``model.``, ``language_model.model.`` or ``model.language_model.``;
# other towers (``vision_tower.encoder.layers.``) are left alone.
_DECODER_LAYER_PREFIX = r"(?:.*\b(?:language_)?model\.)?layers\."
_LAYER_KEY = re.compile(rf"^({_DECODER_LAYER_PREFIX})(\d+)(\..*)$")
_LAYER_NAME = re.compile(rf"^({_DECODER_LAYER_PREFIX})(\d+)(?=\.|$)")
_LAYER_IN_PATTERN = re.compile(rf"^(\*?{_DECODER_LAYER_PREFIX})([^.]+)(.*)$")
_NESTED = ("text_config", "llm_config", "language_config")
_INDEX_LIST_ATTRS = ("full_attn_layers",)


def _cut(value: Any, stop: int, total: int, start: int = 0) -> Any:
    """``value`` with its per-layer lists sliced to ``[start:stop]``, or ``value`` itself."""
    if isinstance(value, (list, tuple)) and len(value) == total:
        return type(value)(value[start:stop])
    if isinstance(value, dict):
        cut = {
            k: _cut(v, stop, total, start) if isinstance(v, (list, tuple)) else v
            for k, v in value.items()
        }
        return cut if any(cut[k] is not value[k] for k in value) else value
    return value


def _truncate_one(config: Any, stop: int, start: int = 0) -> List[str]:
    total = getattr(config, "num_hidden_layers", None)
    if not isinstance(total, int):
        return []
    stop = min(stop, total)
    if start < 0 or start >= stop or (start == 0 and stop == total):
        return []
    width = stop - start
    original: dict[str, Any] = {"num_hidden_layers": total}
    for name, value in list(vars(config).items()):
        if name == "architectures":
            continue
        if name == "first_k_dense_replace" and isinstance(value, int):
            adjusted = max(0, min(stop, value) - start)
            if adjusted != value:
                original[name] = value
                setattr(config, name, adjusted)
            continue
        if start > 0 and name in _INDEX_LIST_ATTRS and isinstance(value, (list, tuple)):
            shifted = type(value)(
                i - start for i in value if isinstance(i, int) and start <= i < stop
            )
            if shifted != value:
                original[name] = value
                setattr(config, name, shifted)
            continue
        if name == "hybrid_override_pattern" and isinstance(value, str) and len(value) == total:
            cut = value[start:stop]
        else:
            cut = _cut(value, stop, total, start)
        if cut is not value:
            original[name] = value
            setattr(config, name, cut)
    config.num_hidden_layers = width
    setattr(config, _ORIGINAL_FIELDS_ATTR, original)
    return list(original)


def _with_nested(config: Any) -> list:
    return [c for c in (config, *(getattr(config, a, None) for a in _NESTED)) if c is not None]


def truncate_config(config: Any, n: int, start: int = 0) -> List[str]:
    """Keep decoder layers ``[start, n)`` of ``config`` and its nested configs, in place.

    Returns the fields it cut (``text_config.layer_types``), empty if unchanged:
    a list is cut by its length alone, so the caller logs them.
    """
    cut = []
    for prefix, c in [("", config), *((f"{a}.", getattr(config, a, None)) for a in _NESTED)]:
        if c is not None:
            cut += [prefix + name for name in _truncate_one(c, n, start)]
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


def original_layer_name(name: str, *, n: int, total: int, start: int) -> str:
    """Restore the checkpoint index of a retained decoder or MTP module."""
    match = _LAYER_NAME.match(name)
    if match is None:
        return name
    index = int(match.group(2))
    width = n - start
    original_index = index + (start if index < width else total - width)
    return f"{match.group(1)}{original_index}{name[match.end() :]}"


def renumber_layer_patterns(patterns: List[str], n: int, total: int, start: int = 0) -> List[str]:
    """Keep decoder exclusions for retained and MTP layers and remap their indices."""
    width = n - start
    remapped = []
    for pattern in patterns:
        if pattern.startswith("re:"):
            match = re.match(r"(re:\^?model\\\.layers\\\.)(\d+)(?=\\?\.|\$?$)", pattern)
            if match is not None and "|" not in pattern:
                index = int(match[2])
                if index >= total:
                    index = index - total + width
                elif start <= index < n:
                    index -= start
                else:
                    continue
                pattern = f"{match[1]}{index}{pattern[match.end():]}"
            remapped.append(pattern)
            continue
        match = _LAYER_IN_PATTERN.match(pattern)
        if match is None:
            remapped.append(pattern)
            continue
        prefix, seg, rest = match.group(1), match.group(2), match.group(3)
        if seg.isdigit():
            index = int(seg)
            if index >= total:
                new_index = index - total + width
            elif start <= index < n:
                new_index = index - start
            else:
                continue
            remapped.append(f"{prefix}{new_index}{rest}")
        elif pattern == f"model.layers.{n}*" and start == 0:
            if str(total).startswith(str(n)):
                remapped.append(pattern)
        elif seg.endswith("*") and seg[:-1].isdigit() and int(seg[:-1]) >= total:
            # ModelOpt MTP shorthand such as ``model.layers.78*`` (no dot before ``*``).
            new_index = int(seg[:-1]) - total + width
            remapped.append(f"{prefix}{new_index}*{rest}")
        elif seg == "*":
            remapped.append(pattern)
        elif any(ch in seg for ch in "*?["):
            # Partial wildcard over layer indices (e.g., ``model.layers.1*.mlp.experts``):
            # expand to the retained window indices it matches so callers that check
            # ``exclude_modules`` before loading (e.g., Qwen3 Next) still see them.
            suffix = ".*" if (not rest and seg.endswith("*")) else rest
            for index in range(start, n):
                if fnmatch.fnmatchcase(str(index), seg):
                    remapped.append(f"{prefix}{index - start}{suffix}")
        else:
            remapped.append(pattern)
    return remapped


def filter_layer_keys(entries: Any, n: int, total: int, start: int = 0) -> Tuple[int, int]:
    """Keep decoder layers ``[start, n)`` (renumbered to ``0..n-start-1``); returns (dropped, moved)."""
    stop = min(n, total)
    if start < 0 or start >= stop or (start == 0 and stop == total):
        return 0, 0
    width = stop - start
    dropped = 0
    moves = []
    # Item access only: the loader's lazy weights dict (ConsumableWeightsDict) has no pop.
    for key in list(entries.keys()):
        m = _LAYER_KEY.match(key)
        if m is None:
            continue
        i = int(m.group(2))
        if i < start or (stop <= i < total):
            del entries[key]
            dropped += 1
        elif i >= total:
            moves.append((key, f"{m.group(1)}{i - total + width}{m.group(3)}"))
        elif start > 0:
            moves.append((key, f"{m.group(1)}{i - start}{m.group(3)}"))
    # Moved after every drop, all sources deleted before any write: a new name can be the name
    # of a dropped key or of another moved key.
    values = [entries[key] for key, _ in moves]
    for key, _ in moves:
        del entries[key]
    for (_, new_key), value in zip(moves, values):
        entries[new_key] = value
    return dropped, len(moves)
