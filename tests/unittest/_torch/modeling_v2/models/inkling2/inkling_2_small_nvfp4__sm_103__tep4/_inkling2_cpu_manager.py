# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An `Inkling2KVCacheManager` on the CPU for tests of its own logic.

`cpu_manager` builds one over a stubbed `KVCacheManagerV2` (no pools are allocated): the windows
and step buffers it allocates on the current CUDA device are allocated on the CPU instead. The
base manager's `prepare_resources` does nothing, and the manager stages its steps from pageable
host tensors (`prefer_pinned`). `stub_pages` gives it the page indices the base manager would
return for a step's requests.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4 import (
    cache,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2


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
    admissible: int = 8,
    max_batch_size: int = 4,
    tokens_per_block: int = 4,
    max_seq_len: int = 64,
    mapping=None,
    **text_overrides,
) -> cache.Inkling2KVCacheManager:
    """The manager over a stubbed base: block reuse off, `admissible` resident sequences, and a
    `prepare_resources` that only takes the requests' convolution slots."""

    def base_init(self, *args, **kwargs):
        self.enable_block_reuse = False
        self.max_admissible_sequences = admissible
        self.tokens_per_block = tokens_per_block
        self.max_seq_len = max_seq_len

    monkeypatch.setattr(KVCacheManagerV2, "__init__", base_init)
    monkeypatch.setattr(KVCacheManagerV2, "prepare_resources", lambda self, batch: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for name in ("zeros", "full", "arange"):
        real = getattr(torch, name)
        monkeypatch.setattr(torch, name, lambda *a, _real=real, device=None, **kw: _real(*a, **kw))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cache, "prefer_pinned", lambda: False)
    return cache.Inkling2KVCacheManager(
        pretrained_config=SimpleNamespace(text_config=small_text_config(**text_overrides)),
        mapping=mapping,
        max_batch_size=max_batch_size,
    )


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
