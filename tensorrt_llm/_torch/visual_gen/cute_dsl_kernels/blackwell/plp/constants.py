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
"""Constants that the PLP launchers and kernels share. This module imports nothing, so that a
launcher can use it without the CuTe DSL."""

# Floating-point formats.
# Bit layout of a format: (exponent bits, mantissa bits). Each format also has a sign bit.
E2M1_BITS = (2, 1)
E4M3_BITS = (4, 3)
E5M2_BITS = (5, 2)
FP16_BITS = (5, 10)
FP32_BITS = (8, 23)


def _exponent_bias(bits) -> int:
    return (1 << (bits[0] - 1)) - 1


def _codes_per_octave(bits) -> int:
    """Number of values of a format in each factor of two. The bit pattern of a value, read as
    an integer, increases by this number each time the value doubles."""
    return 1 << bits[1]


def _largest_value(bits, top_is_nan: bool) -> float:
    """Largest finite magnitude of a format. With `top_is_nan`, the largest bit pattern of the
    format is a NaN."""
    exponent_bits, mantissa_bits = bits
    exponent = (1 << exponent_bits) - 1 - _exponent_bias(bits)
    mantissa = (1 << mantissa_bits) - 1 - (1 if top_is_nan else 0)
    return float(2**exponent * (1 + mantissa / (1 << mantissa_bits)))


# Largest magnitudes of the formats of the stored operands.
E4M3_MAX = _largest_value(E4M3_BITS, top_is_nan=True)
E2M1_MAX = _largest_value(E2M1_BITS, top_is_nan=False)
# Bits of an E2M1 code: the sign, the exponent and the mantissa.
E2M1_CODE_BITS = 1 + sum(E2M1_BITS)
E4M3_EXPONENT_BIAS = float(_exponent_bias(E4M3_BITS))
E4M3_CODES_PER_OCTAVE = float(_codes_per_octave(E4M3_BITS))
E5M2_EXPONENT_BIAS = float(_exponent_bias(E5M2_BITS))
E5M2_CODES_PER_OCTAVE = float(_codes_per_octave(E5M2_BITS))
FP16_EXPONENT_BIAS = float(_exponent_bias(FP16_BITS))
# The magnitude bits of an E4M3 byte are below its sign bit. The largest magnitude is a NaN.
E4M3_MAGNITUDE_MASK = (1 << sum(E4M3_BITS)) - 1
E4M3_NAN_MAGNITUDE = E4M3_MAGNITUDE_MASK
E4M3_MAGNITUDES = E4M3_MAGNITUDE_MASK + 1
# The mantissa bits of an FP32 value are below its exponent bits.
FP32_MANTISSA_BITS = FP32_BITS[1]
FP32_EXPONENT_MASK = (1 << FP32_BITS[0]) - 1
FP32_EXPONENT_BIAS = _exponent_bias(FP32_BITS)
# Bytes of a BF16 element and of the 16-byte vectors that the kernels load and store.
BF16_BYTES = 2
VECTOR_BYTES = 16
# Lower limit of a magnitude that the kernels divide by or take the logarithm of. It keeps
# the result finite when all inputs are zero.
DIVISION_EPS = 1e-30

# Geometry.
# Channels of an attention head.
HEAD_DIM = 128
# Rows and columns of a tile.
TILE = 128
# Value rows of a key tile in a packed K/V slot: one row for each channel, then
# EXTRA_VALUE_ROWS rows that the kernels use for sums over the keys of the tile.
EXTRA_VALUE_ROWS = 8
VALUE_ROWS = HEAD_DIM + EXTRA_VALUE_ROWS
# BF16 elements of a partial row of the last wave of work tiles: the values, then the FP32
# denominator, softmax reference and scale of the reference, rounded up to a multiple of a
# vector.
_PARTIAL_ROW_STATISTICS = 3
_VECTOR_ELEMENTS = VECTOR_BYTES // BF16_BYTES
PARTIAL_ROW_PITCH = (
    -(-(HEAD_DIM + _PARTIAL_ROW_STATISTICS * (4 // BF16_BYTES)) // _VECTOR_ELEMENTS)
    * _VECTOR_ELEMENTS
)
# Rows a query head has in a packed query tail.
PACKED_QUERY_ROWS_PER_HEAD = 32

# A tensor-core score of a row times the integer multiplier of the row is the score in steps
# of 1 / SCORE_STEPS of a factor of two of the probability. The NVFP4 kernel reads a number of
# steps as the bit pattern of an FP16 value, thus a factor of two is 2^(mantissa bits of FP16)
# steps.
SCORE_STEPS = float(1 << FP16_BITS[1])

# NVFP4 kernel.
# NVFP4 has one scale factor for each block of this many elements.
NVFP4_SF_VEC = 16
# Stored scale factor = true scale factor * SF_UNIT: a block of magnitude 1 uses the top of
# the E4M3 range and of the E2M1 range.
SF_UNIT = E4M3_MAX * E2M1_MAX
# FP8 PV: V is stored as E4M3 of v / v_scale * V8_SCALE.
V8_SCALE = E4M3_MAX
# Row pitch (BF16 elements) of the original K, V and Q rows: the channels and one vector of
# padding. Threads of a warp read the same columns of different rows in shared memory. The
# padding puts consecutive rows 4 banks apart, where a pitch of HEAD_DIM elements would put
# every row on the same bank.
ORIG_PITCH = HEAD_DIM + _VECTOR_ELEMENTS
# Paired operands: share of a left operand carried by its first block.
PAIR_FIRST_SHARE = 0.75
# Paired operands: right operands are packed at 1 / PAIR_HEADROOM of full scale so that their
# second block, which adds the first block's rounding error times its gain, stays inside the
# NVFP4 range.
PAIR_HEADROOM = 2.0
# Balanced operands: adjacent channel pairs of Q and K are transformed by a symmetric 2 x 2
# matrix and its inverse, estimated per KV head from up to BALANCE_TOKENS equally spaced rows
# with BALANCE_RIDGE of the mean variance added to each covariance, so that both operands of
# the pair have the same spread; the dot product is unchanged.
BALANCE_TOKENS = 64
BALANCE_RIDGE = 0.04
# Balanced operands: every 16-element block of both query codewords takes the stored scale,
# out of its largest magnitude times these factors, that rounds the block with the least
# squared error.
QUERY_SCALE_FITS = (0.9375, 1.0625)
# Key bias in the values: rows behind the value channels of a key tile; the first two hold the
# two E4M3 digits of V8_SCALE times the key's weight factor, the others are zero.
SUM_ROWS = 16
# Width of the BF16 operands of a bias product.
SEED_WIDTH = 16
# The integer multiplier of a row has at least this many bits.
ROW_MULT_BITS = 9
# The slot of a (KV head, key tile) that the attention kernel loads: the key codes, the key
# scales, then VALUE_ROWS value rows of TILE bytes. Offsets and sizes in bytes.
# A key is two blocks of HEAD_DIM E2M1 codes, with one scale byte for each NVFP4_SF_VEC codes.
PACKED_K_BYTES = TILE * (2 * HEAD_DIM * E2M1_CODE_BITS // 8)
PACKED_K_SCALES_BYTES = TILE * (2 * HEAD_DIM // NVFP4_SF_VEC)
PACKED_V_OFFSET = PACKED_K_BYTES + PACKED_K_SCALES_BYTES
PACKED_KV_SLOT = PACKED_V_OFFSET + VALUE_ROWS * TILE
