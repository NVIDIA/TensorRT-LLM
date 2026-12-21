# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stable internal facade for trtllm.engine.v1 (protocol v1.3) bindings."""

from __future__ import annotations

import json
import warnings
from importlib.resources import files

_MANIFEST = json.loads(
    files("tensorrt_llm.contracts.engine.v1").joinpath("manifest.json").read_text(encoding="utf-8")
)
PROTOCOL_MAJOR = int(_MANIFEST["protocol_version"]["major"])
PROTOCOL_MINOR = int(_MANIFEST["protocol_version"]["minor"])
TREE_DIGEST = str(_MANIFEST["tree_digest"])

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"^Protobuf gencode version .* at engine/v1/[A-Za-z0-9_]+\.proto\.",
        category=UserWarning,
    )
    try:
        from ._generated import (
            capabilities_pb2,
            common_pb2,
            control_pb2,
            disagg_pb2,
            output_pb2,
            request_pb2,
            session_pb2,
            stats_pb2,
        )
    except ModuleNotFoundError as exc:
        if exc.name and (
            exc.name == f"{__package__}._generated"
            or exc.name.startswith(f"{__package__}._generated.")
        ):
            raise ModuleNotFoundError(
                "Generated trtllm.engine.v1 protobuf bindings are missing under "
                "tensorrt_llm/contracts/engine/v1/_generated/. Build the package "
                "(scripts/build_wheel.py / pip install) or run "
                "`python3 scripts/generate_contract_protos.py`.",
                name=exc.name,
            ) from exc
        raise

__all__ = [
    "PROTOCOL_MAJOR",
    "PROTOCOL_MINOR",
    "TREE_DIGEST",
    "capabilities_pb2",
    "common_pb2",
    "control_pb2",
    "disagg_pb2",
    "output_pb2",
    "request_pb2",
    "session_pb2",
    "stats_pb2",
]
