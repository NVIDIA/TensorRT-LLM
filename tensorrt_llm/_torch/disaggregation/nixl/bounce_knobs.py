# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Valid agent_bounce_params keys. Must stay dependency-free: imported from the
llm_args validator, where the transfer-agent bindings may not be loadable."""

import os

# TRTLLM_NIXL_BOUNCE_* env-var names without the prefix and trailing _BYTES, lowercased.
# KEEP IN SYNC with kEnvKnobs in cpp/.../nixl_utils/bounce/BounceConfig.h (sync-tested).
AGENT_BOUNCE_PARAM_KEYS: frozenset = frozenset(
    {
        "max_chunk_size",
        "arena_allocation_granularity",
        "max_inflight_chunks_per_request",
        "copy_stream_count",
        "scatter_worker_count",
        "min_descriptor_count",
        "max_average_descriptor_size",
        "request_timeout_ms",
        "disable_fabric_memory",
        "enable_eager_gather",
        "use_zero_copy_arguments",
        "scatter_on_order_stream",
        "scatter_copy_engine",
        "scatter_blocking_sync",
        "copy_stream_priority",
    }
)


# Bounce knobs a model opts into (RuntimeHooks.bounce_scatter_on_order_stream): received KV is
# scattered on the execution stream, between forwards, the copy engines scatter where no order
# stream is registered (or it is unavailable), and the private copy streams take the default
# priority. Each key maps to (value, the TRTLLM_NIXL_BOUNCE_* variable that overrides it).
ORDER_STREAM_DEFAULTS: dict = {
    "scatter_on_order_stream": ("1", "TRTLLM_NIXL_BOUNCE_SCATTER_ON_ORDER_STREAM"),
    "scatter_copy_engine": ("1", "TRTLLM_NIXL_BOUNCE_SCATTER_COPY_ENGINE"),
    "copy_stream_priority": ("default", "TRTLLM_NIXL_BOUNCE_COPY_STREAM_PRIORITY"),
}
_model_defaults: dict = {}


# Applied by the engine from RuntimeHooks.bounce_scatter_on_order_stream before the transfer agent is created.
def set_model_scatter_on_order_stream(enabled: bool) -> None:
    """Apply (or drop) the order-stream defaults to transfer agents created from now on."""
    _model_defaults.clear()
    if enabled:
        _model_defaults.update(ORDER_STREAM_DEFAULTS)


def effective_agent_bounce_params(params) -> dict:
    """``params`` (agent_bounce_params) over the model's defaults: a default applies only where
    neither ``params`` nor its TRTLLM_NIXL_BOUNCE_* variable sets the knob, so the precedence stays
    dict > variable > model default > built-in default."""
    merged = {
        key: value
        for key, (value, env_name) in _model_defaults.items()
        if not os.environ.get(env_name)
    }
    merged.update(params or {})
    return merged


# Sizing constants mirrored from C++ bounce implementation (keep in sync):
# - BounceConfig::maxChunkSizeBytes / copyStreamCount (cpp/.../bounce/BounceConfig.h)
# - NixlTransferAgent::maybeInitBounce clamps & maxDescs = max(1024, chunk / 256) (cpp/.../transferAgent.cpp)
# - ExecPool::ExecPool per-descriptor scratch entry = 2 * uint64 + uint32 = 20B (cpp/.../bounce/ExecPool.cpp)
_DEFAULT_MAX_CHUNK_SIZE_BYTES = 32 << 20
_DEFAULT_COPY_STREAM_COUNT = 8
_MAX_COPY_STREAM_COUNT = 64
_MAX_UINT32 = (1 << 32) - 1
_PLAN_ENTRY_BYTES = 20  # 2 * sizeof(uint64_t) + sizeof(uint32_t)


def _parse_bounce_bool(raw: str) -> bool | None:
    val = str(raw).lower()
    if val in ("0", "false", "no", "off"):
        return False
    if val in ("1", "true", "yes", "on"):
        return True
    return None


def _parse_bounce_bytes(raw: str) -> int | None:
    s = str(raw).lower()
    if not s or not s[0].isascii() or not s[0].isdigit():
        return None
    idx = 0
    while idx < len(s) and s[idx].isascii() and s[idx].isdigit():
        idx += 1
    num = int(s[:idx])
    suffix = s[idx:]
    multipliers = {
        "": 1,
        "b": 1,
        "k": 1 << 10,
        "kb": 1 << 10,
        "kib": 1 << 10,
        "m": 1 << 20,
        "mb": 1 << 20,
        "mib": 1 << 20,
        "g": 1 << 30,
        "gb": 1 << 30,
        "gib": 1 << 30,
    }
    mult = multipliers.get(suffix)
    if mult is None:
        return None
    max_u64 = (1 << 64) - 1
    if num > max_u64 // mult:
        return None
    return num * mult


def _parse_bounce_u32(raw: str, *, max_value: int = _MAX_UINT32) -> int | None:
    s = str(raw)
    if not s or not s.isascii() or not s.isdigit():
        return None
    val = int(s)
    if val == 0 or val > max_value:
        return None
    return val


def estimate_bounce_device_bytes(
    agent_buffer_size_mb: int,
    agent_bounce_params: dict | None = None,
) -> int:
    """Estimate GPU device bytes allocated by C++ ``BounceArena`` and ``ExecPool``.

    Follows the same precedence (``agent_bounce_params`` > ``TRTLLM_NIXL_BOUNCE_*`` >
    built-in defaults) and chunk-size clamping as ``NixlTransferAgent::maybeInitBounce``.
    """
    if agent_buffer_size_mb <= 0:
        return 0
    arena_bytes = int(agent_buffer_size_mb) << 20
    params = effective_agent_bounce_params(agent_bounce_params)

    use_zero_copy = True
    env_zc = os.environ.get("TRTLLM_NIXL_BOUNCE_USE_ZERO_COPY_ARGUMENTS")
    if env_zc:
        parsed = _parse_bounce_bool(env_zc)
        if parsed is not None:
            use_zero_copy = parsed
    if "use_zero_copy_arguments" in params:
        parsed = _parse_bounce_bool(params["use_zero_copy_arguments"])
        if parsed is not None:
            use_zero_copy = parsed

    if use_zero_copy:
        return arena_bytes

    max_chunk = _DEFAULT_MAX_CHUNK_SIZE_BYTES
    env_chunk = os.environ.get("TRTLLM_NIXL_BOUNCE_MAX_CHUNK_SIZE_BYTES")
    if env_chunk:
        parsed_bytes = _parse_bounce_bytes(env_chunk)
        if parsed_bytes:
            max_chunk = parsed_bytes
    if "max_chunk_size" in params:
        parsed_bytes = _parse_bounce_bytes(params["max_chunk_size"])
        if parsed_bytes:
            max_chunk = parsed_bytes
    max_chunk = min(max_chunk, arena_bytes, _MAX_UINT32)

    copy_streams = _DEFAULT_COPY_STREAM_COUNT
    env_streams = os.environ.get("TRTLLM_NIXL_BOUNCE_COPY_STREAM_COUNT")
    if env_streams:
        parsed_u32 = _parse_bounce_u32(env_streams, max_value=_MAX_COPY_STREAM_COUNT)
        if parsed_u32 is not None:
            copy_streams = parsed_u32
    if "copy_stream_count" in params:
        parsed_u32 = _parse_bounce_u32(
            params["copy_stream_count"], max_value=_MAX_COPY_STREAM_COUNT
        )
        if parsed_u32 is not None:
            copy_streams = parsed_u32

    max_descs = max(1024, max_chunk // 256)
    exec_scratch_bytes = copy_streams * max_descs * _PLAN_ENTRY_BYTES
    return arena_bytes + exec_scratch_bytes
