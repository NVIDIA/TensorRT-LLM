# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference producer for the 256-word format consumed by packed_head.cu. Emits no files."""

import struct


def encode(words):
    if len(words) % 256:
        raise ValueError("incomplete BF16 tile")
    index, payload = [], bytearray()
    for offset in range(0, len(words), 256):
        tile = words[offset : offset + 256]
        if any(not 0 <= w <= 65535 for w in tile):
            raise ValueError("expected BF16 bit patterns")
        exps = [(w >> 7) & 255 for w in tile]
        nonzero = [e for e in exps if e]
        base = min(127, min(nonzero)) if nonzero else 1
        if nonzero and max(nonzero) - base > 14:
            base = 0  # wide exponent range: preserve every word verbatim
        units = len(payload) // 32
        if units >= 1 << 25:
            raise ValueError("offset does not fit the tile index")
        index.append((base << 25) | units)
        if not base:
            payload.extend(struct.pack("<256H", *tile))
            continue
        payload.extend(((w >> 8) & 128) | (w & 127) for w in tile)
        codes = [e - base + 1 if e else 0 for e in exps]
        payload.extend(a | (b << 4) for a, b in zip(codes[::2], codes[1::2]))
    return tuple(index), bytes(payload)


def decode_tile(header, payload):
    if not 0 <= header < 2**32:
        raise ValueError("invalid header")
    base, start = header >> 25, (header & ((1 << 25) - 1)) * 32
    end = start + (384 if base else 512)
    if end > len(payload):
        raise ValueError("tile exceeds the buffer")
    if not base:
        return struct.unpack_from("<256H", payload, start)
    result = []
    for j in range(256):
        literal = payload[start + j]
        code = (payload[start + 256 + j // 2] >> (4 * (j % 2))) & 15
        exp = base + code - 1 if code else 0
        result.append(((literal & 128) << 8) | (exp << 7) | (literal & 127))
    return tuple(result)
