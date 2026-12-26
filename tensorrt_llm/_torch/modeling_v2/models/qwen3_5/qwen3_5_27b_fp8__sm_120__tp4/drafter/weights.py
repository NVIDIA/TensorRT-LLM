# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-rank loader of the Qwen3.6-27B DFlash drafter checkpoint (bf16 safetensors, TP split).

Each TP rank takes its own slices of the checkpoint and returns the tensors the drafter runs on.

Names (per rank, no module prefix; ``L`` is the layer index)::

    fc.weight                              bf16 [hidden, n_capture * hidden]   replicated
    hidden_norm.weight, norm.weight        bf16 [hidden]                       replicated
    layers.L.input_layernorm.weight        bf16 [hidden]
    layers.L.post_attention_layernorm.weight
    layers.L.self_attn.qkv_proj.weight     bf16 [(heads + 2 * kv_heads) / tp * head_dim, hidden]
                                           rows [q ; k ; v] of this rank's heads
    layers.L.self_attn.o_proj.weight       bf16 [hidden, heads / tp * head_dim]  (column split)
    layers.L.self_attn.q_norm.weight, k_norm.weight   bf16 [head_dim]
    layers.L.mlp.gate_up_proj.weight       bf16 [2 * inter / tp, hidden]  rows [gate ; up]
    layers.L.mlp.down_proj.weight          bf16 [hidden, inter / tp]      (column split)

The drafter checkpoint has no embedding or LM head: it drafts through the target's.

``Reader`` is anything with ``keys()`` and ``read(key, rows=None, cols=None)``: ``CheckpointReader`` (lazy, a
directory with ``model.safetensors`` or an index) or ``DictReader`` (tensors the engine already loaded).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple

import torch

from .config import DrafterDims


class CheckpointReader:
    """Lazy safetensors reader: ``read`` copies only the requested rows / columns."""

    def __init__(self, path: str) -> None:
        from safetensors import safe_open

        self._path = path
        index = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                self._file_of: Dict[str, str] = json.load(f)["weight_map"]
        else:
            single = os.path.join(path, "model.safetensors")
            with safe_open(single, "pt") as f:
                self._file_of = {k: "model.safetensors" for k in f.keys()}
        self._safe_open = safe_open
        self._open: Dict[str, Any] = {}

    def keys(self):
        return self._file_of.keys()

    def read(
        self, key: str, rows: Optional[slice] = None, cols: Optional[slice] = None
    ) -> torch.Tensor:
        fn = self._file_of[key]
        if fn not in self._open:
            self._open[fn] = self._safe_open(os.path.join(self._path, fn), "pt")
        sl = self._open[fn].get_slice(key)
        if rows is None and cols is None:
            return sl[:]
        if len(sl.get_shape()) == 1:
            assert cols is None
            return sl[rows]
        return sl[
            rows if rows is not None else slice(None), cols if cols is not None else slice(None)
        ]


class DictReader:
    """``Reader`` over in-memory tensors (the engine's loaded dict, tests)."""

    def __init__(self, tensors: Mapping[str, torch.Tensor]) -> None:
        self._t = tensors

    def keys(self):
        return self._t.keys()

    def read(self, key, rows=None, cols=None):
        t = self._t[key]
        if rows is None and cols is None:
            return t
        if t.dim() == 1:
            return t[rows]
        return t[
            rows if rows is not None else slice(None), cols if cols is not None else slice(None)
        ]


def weight_manifest(dims: DrafterDims) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
    """``{name: (shape, dtype)}`` of every per-rank tensor, without touching the checkpoint."""
    bf16 = torch.bfloat16
    h, d = dims.hidden, dims.head_dim
    m: Dict[str, Tuple[Tuple[int, ...], torch.dtype]] = {
        "fc.weight": ((h, dims.fc_in), bf16),
        "hidden_norm.weight": ((h,), bf16),
        "norm.weight": ((h,), bf16),
    }
    for i in range(dims.layers):
        p = f"layers.{i}."
        m[p + "input_layernorm.weight"] = ((h,), bf16)
        m[p + "post_attention_layernorm.weight"] = ((h,), bf16)
        m[p + "self_attn.qkv_proj.weight"] = ((dims.q_size + 2 * dims.kv_size, h), bf16)
        m[p + "self_attn.o_proj.weight"] = ((h, dims.q_size), bf16)
        m[p + "self_attn.q_norm.weight"] = ((d,), bf16)
        m[p + "self_attn.k_norm.weight"] = ((d,), bf16)
        m[p + "mlp.gate_up_proj.weight"] = ((2 * dims.inter_tp, h), bf16)
        m[p + "mlp.down_proj.weight"] = ((h, dims.inter_tp), bf16)
    return m


def _rank_slice(total: int, tp: int, rank: int) -> slice:
    n = total // tp
    return slice(rank * n, (rank + 1) * n)


def iter_rank_weights(
    reader, dims: DrafterDims, rank: int, device: torch.device | str = "cpu"
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Yield ``(name, tensor)`` of one rank, layer by layer, on ``device``."""
    tp = dims.tp_size
    if not 0 <= rank < tp:
        raise ValueError(f"rank {rank} outside tp_size {tp}")
    q_rows = _rank_slice(dims.heads * dims.head_dim, tp, rank)
    kv_rows = _rank_slice(dims.kv_heads * dims.head_dim, tp, rank)
    i_rows = _rank_slice(dims.inter, tp, rank)

    def get(key, rows=None, cols=None):
        return (
            reader.read(key, rows=rows, cols=cols)
            .to(device=device, dtype=torch.bfloat16)
            .contiguous()
        )

    for key in ("fc.weight", "hidden_norm.weight", "norm.weight"):
        yield key, get(key)
    for i in range(dims.layers):
        c, p = f"layers.{i}.", f"layers.{i}."
        yield p + "input_layernorm.weight", get(c + "input_layernorm.weight")
        yield p + "post_attention_layernorm.weight", get(c + "post_attention_layernorm.weight")
        a = c + "self_attn."
        yield (
            p + "self_attn.qkv_proj.weight",
            torch.cat(
                [
                    get(a + "q_proj.weight", rows=q_rows),
                    get(a + "k_proj.weight", rows=kv_rows),
                    get(a + "v_proj.weight", rows=kv_rows),
                ]
            ),
        )
        yield p + "self_attn.o_proj.weight", get(a + "o_proj.weight", cols=q_rows)
        yield p + "self_attn.q_norm.weight", get(a + "q_norm.weight")
        yield p + "self_attn.k_norm.weight", get(a + "k_norm.weight")
        m = c + "mlp."
        yield (
            p + "mlp.gate_up_proj.weight",
            torch.cat(
                [get(m + "gate_proj.weight", rows=i_rows), get(m + "up_proj.weight", rows=i_rows)]
            ),
        )
        yield p + "mlp.down_proj.weight", get(m + "down_proj.weight", cols=i_rows)


def load_rank_weights(
    reader, dims: DrafterDims, rank: int, device: torch.device | str = "cpu", strict: bool = True
) -> Dict[str, torch.Tensor]:
    """``iter_rank_weights`` collected into a dict; checks every tensor against ``weight_manifest`` and, with
    ``strict``, that the checkpoint holds no key the drafter does not consume."""
    out = dict(iter_rank_weights(reader, dims, rank, device))
    manifest = weight_manifest(dims)
    if set(out) != set(manifest):
        raise ValueError(
            f"drafter tensors differ from the manifest: {sorted(set(out) ^ set(manifest))[:8]}"
        )
    for name, (shape, dtype) in manifest.items():
        if tuple(out[name].shape) != shape or out[name].dtype != dtype:
            raise ValueError(
                f"{name}: got {tuple(out[name].shape)} {out[name].dtype}, expected {shape} {dtype}"
            )
    if strict:
        consumed = {"fc.weight", "hidden_norm.weight", "norm.weight"}
        for i in range(dims.layers):
            c = f"layers.{i}."
            consumed.update(
                c + s
                for s in (
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                    "self_attn.o_proj.weight",
                    "self_attn.q_norm.weight",
                    "self_attn.k_norm.weight",
                    "mlp.gate_proj.weight",
                    "mlp.up_proj.weight",
                    "mlp.down_proj.weight",
                )
            )
        extra = sorted(set(reader.keys()) - consumed)
        if extra:
            raise ValueError(
                f"the drafter checkpoint holds tensors this loader does not read: {extra[:8]}"
            )
    return out
