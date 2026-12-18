# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A shared cache of the speculative-decoding ops that are JIT-built with flashinfer's spec (DFlash's
``tllm_rs_slot_chain`` and ``tllm_rs_chain_split``).

Why: flashinfer builds a JIT op into the process's JIT workspace, and each serving run starts from a fresh
workspace per rank, so every generation rank rebuilt both ops on every run (~35 s of each gen worker's start-up:
15 s + 20 s). With ``TLLM_JIT_OP_CACHE=<dir>`` (a directory shared across runs, writable), the built library is
kept there under a key of everything that decides its bytes -- the sources, the spec's flags and include dirs,
the flashinfer and CUDA versions and the GPU architecture -- and later runs load it instead of building. A
changed source is a new key: it is built once and cached again. Without the variable nothing changes.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

from tensorrt_llm.logger import logger

ENV = "TLLM_JIT_OP_CACHE"


def _key(spec, sources: Sequence[Path]) -> str:
    import flashinfer
    import torch

    h = hashlib.sha256()
    for src in sources:
        h.update(Path(src).read_bytes())
    for part in (
        getattr(spec, "extra_cflags", None),
        getattr(spec, "extra_cuda_cflags", None),
        getattr(spec, "extra_ldflags", None),
        getattr(spec, "extra_include_dirs", None),
    ):
        h.update(repr([str(x) for x in (part or [])]).encode())
    h.update(str(getattr(flashinfer, "__version__", "")).encode())
    h.update(str(torch.version.cuda).encode())
    if torch.cuda.is_available():
        h.update(repr(torch.cuda.get_device_capability()).encode())
    return h.hexdigest()[:20]


def build_and_load(spec, sources: Sequence[Path]) -> Any:
    """``spec.build_and_load()``, through the shared cache when ``TLLM_JIT_OP_CACHE`` names one."""
    root = os.environ.get(ENV, "").strip()
    if not root:
        return spec.build_and_load()
    try:
        cached = Path(root) / f"{spec.name}-{_key(spec, sources)}.so"
    except Exception as exc:  # noqa: BLE001 - the cache is an optimisation, never a new failure mode
        logger.warning(f"{ENV}: no cache key for {spec.name} ({exc!r}); building")
        return spec.build_and_load()
    if cached.exists():
        try:
            mod = spec.load(cached)
            logger.info(f"{ENV}: loaded {spec.name} from {cached}")
            return mod
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"{ENV}: could not load {cached} ({exc!r}); building")
    mod = spec.build_and_load()
    try:
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_name(f"{cached.name}.tmp{os.getpid()}")
        shutil.copy2(spec.get_library_path(), tmp)
        os.replace(tmp, cached)  # atomic: a concurrent reader sees the whole file or none
        logger.info(f"{ENV}: cached {spec.name} as {cached}")
    except OSError as exc:
        logger.warning(f"{ENV}: could not cache {spec.name} at {cached} ({exc!r})")
    return mod
