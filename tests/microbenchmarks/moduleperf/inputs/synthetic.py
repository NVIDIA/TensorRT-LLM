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

"""Deterministic synthetic tensor builders.

All random data must be a pure function of the candidate identity and the run
seed.  torch is imported lazily inside builder functions so CSV validation and
candidate expansion remain usable on CPU-only control nodes without torch
installed.
"""

from __future__ import annotations

import hashlib
from typing import Any, Iterable, Optional, Sequence

from ..specs import canonical_json

_MAX_SEED = (1 << 31) - 1


def stable_seed(*parts: Any) -> int:
    """Derive a deterministic 31-bit positive seed from structured parts."""
    payload = canonical_json(list(parts)).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return 1 + (int.from_bytes(digest, "big") % (_MAX_SEED - 1))


def input_seed(candidate_id: str, random_seed: int, *, rank: int = 0) -> int:
    """Return the per-rank deterministic input seed for one candidate."""
    return stable_seed("moduleperf-input", candidate_id, int(random_seed), int(rank))


def distribute_tokens(total: int, world_size: int) -> list[int]:
    """Distribute global tokens evenly, spreading the remainder over low ranks."""
    if world_size <= 0:
        raise ValueError("world_size must be > 0")
    if total < 0:
        raise ValueError("total tokens must be >= 0")
    base, remainder = divmod(int(total), int(world_size))
    return [base + (1 if rank < remainder else 0) for rank in range(world_size)]


def validate_per_rank_tokens(
    values: Iterable[int], *, world_size: int, expected_total: int
) -> list[int]:
    """Validate an explicit per-rank token distribution."""
    out = [int(v) for v in values]
    if len(out) != int(world_size):
        raise ValueError(
            f"per-rank token list has length {len(out)}, expected world_size={world_size}"
        )
    if any(v < 0 for v in out):
        raise ValueError("per-rank token counts must be >= 0")
    if sum(out) != int(expected_total):
        raise ValueError(f"per-rank token counts sum to {sum(out)}, expected {expected_total}")
    return out


def per_rank_tokens(
    total: int, world_size: int, explicit: Optional[Iterable[int]] = None
) -> list[int]:
    """Return either the validated explicit distribution or the balanced split."""
    if explicit is not None:
        return validate_per_rank_tokens(explicit, world_size=world_size, expected_total=total)
    return distribute_tokens(total, world_size)


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "synthetic tensor construction requires torch; schema validation does not"
        ) from exc
    return torch


def torch_dtype(dtype: str | Any) -> Any:
    """Resolve a small closed set of dtype names without importing torch early."""
    torch = _require_torch()
    if not isinstance(dtype, str):
        return dtype
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "float8_e4m3fn": getattr(torch, "float8_e4m3fn", None),
        "int32": torch.int32,
        "int64": torch.int64,
        "uint8": torch.uint8,
    }
    resolved = mapping.get(dtype)
    if resolved is None:
        raise ValueError(f"unsupported or unavailable dtype {dtype!r}")
    return resolved


def make_generator(seed: int, device: str | Any = "cpu") -> Any:
    """Create a torch generator pinned to ``seed`` on the requested device type."""
    torch = _require_torch()
    device_type = device.type if hasattr(device, "type") else str(device).split(":", 1)[0]
    generator = torch.Generator(device=device_type)
    generator.manual_seed(int(seed))
    return generator


def randn_tensor(
    shape: Sequence[int],
    *,
    dtype: str | Any,
    device: str | Any,
    seed: int,
    scale: float = 1.0,
) -> Any:
    """Create a deterministic normal-distributed tensor."""
    torch = _require_torch()
    resolved_dtype = torch_dtype(dtype)
    generator = make_generator(seed, device)
    out = torch.randn(
        tuple(int(v) for v in shape), dtype=resolved_dtype, device=device, generator=generator
    )
    if scale != 1.0:
        out = out * float(scale)
    return out


def randint_tensor(
    shape: Sequence[int],
    *,
    low: int,
    high: int,
    dtype: str | Any,
    device: str | Any,
    seed: int,
) -> Any:
    """Create a deterministic integer tensor in ``[low, high)``."""
    torch = _require_torch()
    if high <= low:
        raise ValueError("high must be > low")
    generator = make_generator(seed, device)
    return torch.randint(
        int(low),
        int(high),
        tuple(int(v) for v in shape),
        dtype=torch_dtype(dtype),
        device=device,
        generator=generator,
    )


def zeros_tensor(shape: Sequence[int], *, dtype: str | Any, device: str | Any) -> Any:
    """Allocate a zero tensor without importing torch at module scope."""
    torch = _require_torch()
    return torch.zeros(tuple(int(v) for v in shape), dtype=torch_dtype(dtype), device=device)


def empty_tensor(shape: Sequence[int], *, dtype: str | Any, device: str | Any) -> Any:
    """Allocate an uninitialized tensor without importing torch at module scope."""
    torch = _require_torch()
    return torch.empty(tuple(int(v) for v in shape), dtype=torch_dtype(dtype), device=device)


__all__ = [
    "distribute_tokens",
    "empty_tensor",
    "input_seed",
    "make_generator",
    "per_rank_tokens",
    "randint_tensor",
    "randn_tensor",
    "stable_seed",
    "torch_dtype",
    "validate_per_rank_tokens",
    "zeros_tensor",
]
