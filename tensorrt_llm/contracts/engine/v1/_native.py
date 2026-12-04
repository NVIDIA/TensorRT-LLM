# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backend selection for the trtllm.engine.v1 wire codec.

``TLLM_SERVE_ENGINE_WIRE_BACKEND`` picks the codec used by ``wire_codec``:

* ``auto`` (default): the native module when it imports, otherwise pure Python
  (``wire_codec.parse_client_message`` stays on Python, see ``resolve``);
* ``cpp``: the native module, raising ``ImportError`` when it does not import;
* ``python``: pure Python.

The native module is ``tensorrt_llm.bindings.internal.engine_wire``, or the
standalone build of the same sources (``engine_wire_standalone``) when the
bindings module does not carry it. It is imported once, on first use.
"""

from __future__ import annotations

import importlib
import os
from types import ModuleType

BACKEND_ENV = "TLLM_SERVE_ENGINE_WIRE_BACKEND"
BACKENDS = ("auto", "cpp", "python")

_UNSET = object()
_native_module: ModuleType | None | object = _UNSET
_native_import_error: str = ""


def _import_native() -> ModuleType | None:
    global _native_import_error
    errors = []
    try:
        from tensorrt_llm.bindings.internal import engine_wire

        return engine_wire
    except ImportError as exc:
        errors.append(f"tensorrt_llm.bindings.internal.engine_wire: {exc}")
    try:
        return importlib.import_module("engine_wire_standalone")
    except ImportError as exc:
        errors.append(f"engine_wire_standalone: {exc}")
    _native_import_error = "; ".join(errors)
    return None


def native_module() -> ModuleType | None:
    """The native codec module, or None when it does not import."""
    global _native_module
    if _native_module is _UNSET:
        _native_module = _import_native()
    return _native_module if isinstance(_native_module, ModuleType) else None


def backend_name(value: str | None = None) -> str:
    """The configured backend: ``value``, else the environment, else ``auto``."""
    name = os.environ.get(BACKEND_ENV, "auto") if value is None else value
    name = name.strip().lower() or "auto"
    if name not in BACKENDS:
        raise ValueError(f"{BACKEND_ENV}={name!r}; expected one of {', '.join(BACKENDS)}")
    return name


def resolve(value: str | None = None, *, auto_native: bool = True) -> ModuleType | None:
    """The native module to use for ``value`` (see ``backend_name``), or None for Python.

    ``auto_native=False`` keeps ``auto`` on Python, for operations where the native
    codec is not faster than protobuf's own parser.
    """
    name = backend_name(value)
    if name == "python" or (name == "auto" and not auto_native):
        return None
    native = native_module()
    if native is None and name == "cpp":
        raise ImportError(
            f"{BACKEND_ENV}=cpp but the native engine_wire module does not import: "
            f"{_native_import_error}"
        )
    return native
