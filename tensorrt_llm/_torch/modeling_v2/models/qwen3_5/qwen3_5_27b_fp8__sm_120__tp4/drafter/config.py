# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dimensions of the Qwen3.6-27B DFlash drafter under a TP group, from the checkpoint's config.json.

The drafter is a 5-layer Qwen3-style bf16 decoder (hidden 5120, 32 query / 8 KV heads of 128, MLP 17408) plus
``fc`` (5 captured target layers, ``5 * hidden`` -> ``hidden``) and ``hidden_norm``. Under TP the query / KV
heads and the MLP intermediate are split across ranks; ``fc`` and the norms stay replicated.
The drafter has no embedding: it uses the target's, which is vocab-sharded.

Block attention per layer, as the engine's DFlash drafter resolves it: a sliding-window layer attends the block
causally over the last ``window`` positions; a full-attention layer attends the whole context and block without a
mask. ``layer_windows[i]`` is the flash-attn ``(left, right)`` window of layer i (``(-1, -1)`` none) and
``layer_causal[i]`` its causality.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple


def _get(cfg: Any, name: str, default: Any = None) -> Any:
    if isinstance(cfg, Mapping):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


#: The block size a drafter checkpoint is taken to be trained with when its config.json has no `block_size`.
DEFAULT_BLOCK_SIZE = 16


@dataclass(frozen=True)
class DrafterDims:
    hidden: int
    inter: int
    heads: int
    kv_heads: int
    head_dim: int
    layers: int
    eps: float
    rope_theta: float
    block_size: int
    mask_token_id: int
    target_layer_ids: Tuple[int, ...]
    layer_windows: Tuple[Tuple[int, int], ...]
    layer_causal: Tuple[bool, ...]
    vocab: int
    max_positions: int
    tp_size: int = 1

    @property
    def heads_tp(self) -> int:
        return self.heads // self.tp_size

    @property
    def kv_heads_tp(self) -> int:
        return self.kv_heads // self.tp_size

    @property
    def inter_tp(self) -> int:
        return self.inter // self.tp_size

    @property
    def q_size(self) -> int:
        return self.heads_tp * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.kv_heads_tp * self.head_dim

    @property
    def fc_in(self) -> int:
        return len(self.target_layer_ids) * self.hidden

    @classmethod
    def from_config(
        cls, cfg: Any, tp_size: int = 1, block_size: Optional[int] = None
    ) -> "DrafterDims":
        """``cfg``: the parsed ``config.json`` (dict) or an object with the same attributes."""
        dflash = _get(cfg, "dflash_config") or {}
        heads = int(_get(cfg, "num_attention_heads"))
        kv_heads = int(_get(cfg, "num_key_value_heads"))
        inter = int(_get(cfg, "intermediate_size"))
        for what, n in (
            ("num_attention_heads", heads),
            ("num_key_value_heads", kv_heads),
            ("intermediate_size", inter),
        ):
            if n % tp_size:
                raise ValueError(f"{what}={n} does not split over tp_size={tp_size}")
        layers = int(_get(cfg, "num_hidden_layers"))
        layer_types = list(_get(cfg, "layer_types") or ["full_attention"] * layers)
        if len(layer_types) != layers:
            raise ValueError(f"layer_types has {len(layer_types)} entries for {layers} layers")
        use_swa = bool(dflash.get("use_swa", _get(cfg, "use_sliding_window", False)))
        window = int(dflash.get("swa_window_size", _get(cfg, "sliding_window", 0)) or 0)
        if use_swa and window <= 0:
            raise ValueError("sliding-window attention needs a positive window size")
        windows, causal = [], []
        for kind in layer_types:
            if kind not in ("sliding_attention", "full_attention"):
                raise ValueError(f"unsupported drafter layer type {kind!r}")
            if use_swa and kind == "sliding_attention":
                windows.append((window - 1, window - 1))
                causal.append(True)
            else:
                windows.append((-1, -1))
                causal.append(False)
        trained_block = int(_get(cfg, "block_size", DEFAULT_BLOCK_SIZE))
        return cls(
            hidden=int(_get(cfg, "hidden_size")),
            inter=inter,
            heads=heads,
            kv_heads=kv_heads,
            head_dim=int(_get(cfg, "head_dim")),
            layers=layers,
            eps=float(_get(cfg, "rms_norm_eps", 1e-6)),
            rope_theta=float(_get(cfg, "rope_theta", 10000.0)),
            block_size=int(block_size or trained_block),
            mask_token_id=int(dflash["mask_token_id"]),
            target_layer_ids=tuple(int(i) for i in dflash["target_layer_ids"]),
            layer_windows=tuple(windows),
            layer_causal=tuple(causal),
            vocab=int(_get(cfg, "vocab_size")),
            max_positions=int(_get(cfg, "max_position_embeddings", 8192)),
            tp_size=tp_size,
        )
