# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An `Inkling2KVCacheManager` on the CPU for tests of its own logic.

`cpu_manager` builds one over a stubbed `MambaHybridCacheManagerV2` (no pools are allocated),
which records the arguments the manager passed it in `base_args` and keeps the deployment facts
that `KVCacheManagerV2` keeps. The step buffers the manager
allocates on the current CUDA device are allocated on the CPU instead, and the manager stages its
steps from pageable host tensors (`prefer_pinned`). `stub_pages` gives it the page indices the base
manager would return for a step's requests, and `give_slots` the state slots the base manager
would have given them.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4 import (
    cache,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping


def small_text_config(**overrides) -> SimpleNamespace:
    """Two layers (the second global) of the Inkling 2 text config, small enough for a CPU."""
    fields = dict(
        num_hidden_layers=2,
        local_layer_ids=[0],
        hidden_size=64,
        vocab_size=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        d_rel=16,
        rel_extent=64,
        sliding_window_size=64,
        sconv_kernel_size=4,
        n_layers_per_attn_res_block=6,
        n_routed_experts=8,
        num_experts_per_tok=2,
        intermediate_size=128,
        route_scale=8.0,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        final_logit_softcapping=30.0,
        qk_l2_clip_threshold=22.627416997969522,
        rel_l2_clip_threshold=8.0,
        log_scaling_alpha=0.1,
        log_scaling_n_floor=8192,
        rms_norm_eps=1e-6,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def cpu_manager(
    monkeypatch,
    *,
    max_batch_size: int = 4,
    tokens_per_block: int = 4,
    max_seq_len: int = 64,
    mapping=None,
    num_kv_heads=None,
    deployment: dict | None = None,
    **text_overrides,
) -> cache.Inkling2KVCacheManager:
    """The manager over a stubbed base, built as the engine builds it: block reuse off, the
    text config's layers and KV heads (or `num_kv_heads`). `deployment` holds the engine's other
    keywords: `is_disagg`, `disable_overlap_scheduler`, `gen_preemption_headroom`."""

    def base_init(self, *args, **kwargs):
        self.base_args = (args, kwargs)
        self.tokens_per_block = tokens_per_block
        self.max_seq_len = max_seq_len
        self.max_batch_size = kwargs["max_batch_size"]
        self.mapping = kwargs["mapping"]
        # `KVCacheManagerV2`'s defaults.
        self.is_disagg = kwargs.get("is_disagg", False)
        self._disable_overlap_scheduler = kwargs.get("disable_overlap_scheduler", False)
        self.gen_preemption_headroom = kwargs.get("gen_preemption_headroom", 0)
        self._request_id_to_state_index = {}

    monkeypatch.setattr(MambaHybridCacheManagerV2, "__init__", base_init)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for name in ("zeros", "full", "arange"):
        real = getattr(torch, name)
        monkeypatch.setattr(torch, name, lambda *a, _real=real, device=None, **kw: _real(*a, **kw))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cache, "prefer_pinned", lambda: False)
    text_config = small_text_config(**text_overrides)
    return cache.Inkling2KVCacheManager(
        KvCacheConfig(enable_block_reuse=False),
        "SELF",
        num_layers=text_config.num_hidden_layers,
        num_kv_heads=text_config.num_key_value_heads if num_kv_heads is None else num_kv_heads,
        pretrained_config=SimpleNamespace(text_config=text_config),
        mapping=mapping if mapping is not None else Mapping(world_size=1, tp_size=1, rank=0),
        max_batch_size=max_batch_size,
        **(deployment or {}),
    )


def give_slots(manager, slots: dict) -> None:
    """Have the base manager hold state slot `slots[r]` for request `r`."""
    manager._request_id_to_state_index.update(slots)


def stub_pages(manager, sliding, full) -> None:
    """Have the base manager return these page rows: `sliding[r]` and `full[r]` for request `r`
    (its id), -1 for a block a sliding layer recycled. A request holds `len(full[r])` blocks."""
    rows = {0: sliding, 1: full}

    def kind(layer_idx):
        return int(layer_idx in manager._global_layers)

    def flat(request_ids, num_blocks, layer_idx=None):
        out = [p for r, n in zip(request_ids, num_blocks) for p in rows[kind(layer_idx)][r][:n]]
        return torch.tensor(out, dtype=torch.int32)

    def indices(request_ids, layer_idx=None, num_blocks_per_seq=None):
        return [rows[kind(layer_idx)][r][:n] for r, n in zip(request_ids, num_blocks_per_seq)]

    manager.get_batch_cache_indices_flat = flat
    manager.get_batch_cache_indices = indices
    manager.kv_cache_map = {r: SimpleNamespace(num_blocks=len(row)) for r, row in enumerate(full)}
