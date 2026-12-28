# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared pytest fixtures for direct rank-0 gRPC native extension modules."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType

import pytest

_BASE_ABSENT = frozenset(
    {
        "tensorrt_llm",
        "tensorrt_llm.bindings",
        "tensorrt_llm.bindings.internal",
    }
)
_SVC_CANDIDATES = (
    "tensorrt_llm.bindings.internal._direct_engine_service",
    "direct_engine_service_standalone",
)
_SVC_ABSENT = _BASE_ABSENT | frozenset(_SVC_CANDIDATES)
_RING_CANDIDATES = (
    "tensorrt_llm.bindings.internal._direct_ring",
    "direct_engine_service_standalone",
    "direct_ring_standalone",
)
_RING_ABSENT = _BASE_ABSENT | frozenset(_RING_CANDIDATES)


def _load_native_module(
    candidates: tuple[str, ...],
    allowed_absent: frozenset[str],
    *,
    internal_attr: str,
    required_symbol: str,
) -> ModuleType:
    for name in candidates:
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name not in allowed_absent:
                raise
            continue
        if hasattr(mod, required_symbol):
            return mod

    try:
        importlib.import_module("tensorrt_llm.bindings.internal")
    except ModuleNotFoundError as exc:
        if exc.name not in allowed_absent:
            raise
        pytest.skip(
            f"neither tensorrt_llm.bindings.internal.{internal_attr} "
            f"nor standalone direct gRPC bindings are available"
        )
        raise AssertionError("unreachable")

    pytest.fail(
        f"tensorrt_llm.bindings.internal imported without {internal_attr}. "
        "This build tree likely has a stale cached TRTLLM_ENABLE_ENGINE_GRPC=OFF; "
        "reconfigure with --clean or -DTRTLLM_ENABLE_ENGINE_GRPC=ON."
    )
    raise AssertionError("unreachable")


@pytest.fixture(scope="module")
def svc_mod() -> ModuleType:
    """Return the native direct gRPC engine service module."""
    return _load_native_module(
        _SVC_CANDIDATES,
        _SVC_ABSENT,
        internal_attr="_direct_engine_service",
        required_symbol="DirectGrpcServer",
    )


@pytest.fixture(scope="module")
def ring_mod() -> ModuleType:
    """Return the native direct gRPC lock-free ring bridge module."""
    loaded_svc = sys.modules.get("direct_engine_service_standalone")
    if loaded_svc is not None and hasattr(loaded_svc, "RingBridge"):
        return loaded_svc
    return _load_native_module(
        _RING_CANDIDATES,
        _RING_ABSENT,
        internal_attr="_direct_ring",
        required_symbol="RingBridge",
    )


@pytest.fixture(scope="module")
def native_mods(svc_mod: ModuleType, ring_mod: ModuleType) -> tuple[ModuleType, ModuleType]:
    """Return ``(ring_mod, svc_mod)`` for tests exercising both native layers."""
    return ring_mod, svc_mod
