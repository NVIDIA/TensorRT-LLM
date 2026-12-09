// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// For a packed tile only. The literal holds the original sign and seven mantissa bits.
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define PACKED_VOCAB_INLINE __host__ __device__ __forceinline__
#else
#define PACKED_VOCAB_INLINE inline
#endif
namespace packed_vocab
{
constexpr unsigned tile_words = 256, group_words = 8, offset_mask = (1u << 25) - 1;

PACKED_VOCAB_INLINE uint16_t pack_word(unsigned base, unsigned code, unsigned literal)
{
    unsigned const exponent = code ? base + code - 1 : 0;
    return static_cast<uint16_t>(((literal & 128u) << 8) | (exponent << 7) | (literal & 127u));
}

PACKED_VOCAB_INLINE uint16_t packed_lane(unsigned base, uint32_t low, uint32_t high, uint32_t codes, unsigned i)
{
    unsigned const literal = ((i < 4 ? low : high) >> (8 * (i & 3))) & 255u;
    return pack_word(base, (codes >> (4 * i)) & 15u, literal);
}

PACKED_VOCAB_INLINE uint16_t raw_lane(const uint32_t (&pair)[4], unsigned i)
{
    return static_cast<uint16_t>(pair[i / 2] >> (16 * (i & 1)));
}
} // namespace packed_vocab

#undef PACKED_VOCAB_INLINE
