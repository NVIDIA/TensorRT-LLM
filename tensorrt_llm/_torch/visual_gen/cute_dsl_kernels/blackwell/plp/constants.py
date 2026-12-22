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

# Channels of an attention head.
HEAD_DIM = 128
# Rows and columns of a tile.
TILE = 128
# Largest magnitudes of the formats of the stored operands.
E4M3_MAX = 448.0
E2M1_MAX = 6.0
# The code of an FP8 value is its bit pattern read as an integer. The exponent bias is
# 2^(exponent bits - 1) - 1. The code increases by 2^(mantissa bits) each time the value doubles.
E4M3_EXPONENT_BIAS = 7.0
E4M3_CODES_PER_OCTAVE = 8.0
E5M2_EXPONENT_BIAS = 15.0
E5M2_CODES_PER_OCTAVE = 4.0

# Value rows of a key tile in a packed K/V slot: one row for each channel, then
# EXTRA_VALUE_ROWS rows that the kernels use for sums over the keys of the tile.
EXTRA_VALUE_ROWS = 8
VALUE_ROWS = HEAD_DIM + EXTRA_VALUE_ROWS
# BF16 elements of a partial row of the last wave of work tiles: the values, then the FP32
# denominator, softmax reference and scale of the reference (two elements each), rounded up to
# a multiple of 16 bytes.
PARTIAL_ROW_PITCH = -(-(HEAD_DIM + 3 * 2) // 8) * 8
# Rows a query head has in a packed query tail.
PACKED_QUERY_ROWS_PER_HEAD = 32

# A tensor-core score of a row times the integer multiplier of the row is the score in steps
# of 1 / SCORE_STEPS of a factor of two of the probability.
SCORE_STEPS = 1024.0

# NVFP4 kernel.
# Elements of a block that has one scale factor.
SF_VEC = 16
# Stored scale factor = true scale factor * SF_UNIT: a block of magnitude 1 uses the top of
# the E4M3 range and of the E2M1 range.
SF_UNIT = E4M3_MAX * E2M1_MAX
# FP8 PV: V is stored as E4M3 of v / v_scale * V8_SCALE.
V8_SCALE = E4M3_MAX
# Row pitch (BF16 elements) of the original K, V and Q rows. Threads of a warp read the same
# columns of different rows in shared memory; 272 B puts consecutive rows 4 banks apart, where
# 256 B would put every row on the same bank.
ORIG_PITCH = 136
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
# The slot of a (KV head, key tile) that the attention kernel loads: the key codes, 16 bytes
# of key scales for each key, then VALUE_ROWS value rows of TILE bytes. Offsets and sizes in
# bytes.
PACKED_K_BYTES = TILE * HEAD_DIM
PACKED_K_SCALES_BYTES = TILE * 16
PACKED_V_OFFSET = PACKED_K_BYTES + PACKED_K_SCALES_BYTES
PACKED_KV_SLOT = PACKED_V_OFFSET + VALUE_ROWS * TILE
