# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""atrium for TensorRT-LLM (PyTorch executor, KV cache manager v2).

TensorRT-LLM loads it through its KV pool hooks (``tensorrt_llm/_torch/pyexecutor/kv_hooks.py``): preset ``atrium``
(``kv_hooks_config: {hooks: atrium}``, ``TRTLLM_KV_HOOKS=atrium`` or ``TRTLLM_ATRIUM=1``) calls ``make_hooks(executor)``,
which applies the engine's atrium settings first (``settings``: the keys, their defaults). ``connector`` holds the hooks the
engine calls and is the only module that imports it; ``caps`` the capability record; ``rank`` the rank agent with its
parts as mixins; ``backend`` and ``seam`` / ``kvpools`` the GPU side over KV cache manager v2."""

__all__ = ["make_hooks"]


def make_hooks(executor):
    # the engine's kv_hooks_config settings into the environment before any module that reads one is imported
    from .settings import apply

    applied = apply(executor)
    from .connector import _log
    from .connector import make_hooks as _make

    if applied is not None:
        by = {s: sorted(n for n, (_, src) in applied.items() if src == s) for s in ("config", "default", "env")}
        _log().info(f"[atrium] settings from kv_hooks_config: {len(by['config'])} given, {len(by['default'])} role "
                    f"defaults, {len(by['env'])} kept from the environment {by['env']}")
    return _make(executor)
