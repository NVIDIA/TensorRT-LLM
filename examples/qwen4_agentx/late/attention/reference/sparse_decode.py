# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic, scalar contracts for three independent sparse-attention experiments."""

import heapq
import math
import struct


def striped_topk(score_words, visible, k=512, ranks=4, tile=64):
    """One row. Inputs are FP32 bit patterns in logical anchor order; output is the canonical ID list."""
    if not 0 <= visible <= len(score_words) or min(k, ranks, tile) <= 0:
        raise ValueError("invalid stripe geometry")
    shards = [[] for _ in range(ranks)]
    for gid, bits in enumerate(score_words[:visible]):
        if not 0 <= bits < 2**32:
            raise ValueError("expected 32-bit score words")
        signed = bits if bits < 2**31 else bits - 2**32
        shards[(gid // tile) % ranks].append((max(signed, 0), gid))
    # Each owner can hold ALL the winners. Resolve ties towards HIGH logical ID for this selector.
    gathered = (item for shard in shards for item in heapq.nlargest(k, shard))
    selected = sorted(gid for _, gid in heapq.nlargest(k, gathered))
    return selected + [-1] * (k - len(selected))


def split_attention(tiles):
    """One output channel. Each tile is an iterable of (base-2 score, value) for VALID positions."""
    pivot, mass, weighted = -math.inf, 0.0, 0.0
    for tile in tiles:
        if not tile:
            continue  # No exp2(-inf - -inf); a later tile may still be nonempty.
        high = max(pivot, max(score for score, _ in tile))
        correction = 0.0 if mass == 0 else 2 ** (pivot - high)
        mass = mass * correction
        weighted = weighted * correction
        for score, value in tile:
            weight = 2 ** (score - high)
            mass += weight
            weighted += weight * value
        pivot = high
    return weighted / mass if mass else 0.0


def bf16(value):
    (bits,) = struct.unpack("<I", struct.pack("<f", value))
    return struct.unpack("<f", struct.pack("<I", (bits + 32767 + ((bits >> 16) & 1)) & 0xFFFF0000))[
        0
    ]


def merge_gate(merged, gate):
    """Finite-input math oracle. Preserve the intermediate BF16 cast of the two-launch path."""
    z = math.exp(-abs(gate))
    sigmoid = 1 / (1 + z) if gate >= 0 else z / (1 + z)
    return bf16(bf16(merged) * sigmoid)


def verify_refresh(main, draft, scales, base_length, width, ratio):
    """Independent oracle for one-submit: two different live tables and four per-row fields."""
    if width != 4 or min(*scales, ratio) <= 0:
        raise ValueError("requires a single four-row verify request")

    def pages(values, scale):
        return tuple(v if v < 0 else v // scale for v in values)

    positions = tuple(range(base_length - width, base_length))
    return (
        pages(main, scales[0]),
        pages(draft, scales[1]),
        (0,) * width,
        positions,
        (base_length,) * width,
        tuple((p + 1) // ratio for p in positions),
    )
