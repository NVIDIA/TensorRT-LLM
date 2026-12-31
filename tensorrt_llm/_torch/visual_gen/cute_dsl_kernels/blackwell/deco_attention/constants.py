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
"""Constants of the DeCo-Attention kernels that the host code and the kernel families share. What one family alone
uses (thread counts, ring depths, tilers, schedule constants) stays in its modules."""

import math
from typing import Any, NamedTuple

# The releases of nvidia-cutlass-dsl the kernels are validated with
VALIDATED_DSL_VERSIONS = ("4.8.0", "4.8.1")
# The alignment the launches assume of their pointers: of the address of a workspace and of every buffer offset in it
ALIGN = 256
# The default draw of the rows of a compensation basis takes one token in SAMPLE_FRAC, and at least twice the
# channels of the larger compensation term (never fewer than MIN_SAMPLE_ROWS).
SAMPLE_FRAC = 64
MIN_SAMPLE_ROWS = 1024
# A Gram matrix of the rows of a compensation basis whose trace is below this counts as zero, like the one of zero
# rows: the squares of its tokens are too close to the smallest FP32 to hold its directions
MIN_GRAM_TRACE = 2.0**-100
# Visual weight of the Gram matrices of a tagged sequence. The mean outer product of the sampled visual rows takes
# this weight. The mean outer product of the text and audio rows takes the remaining weight.
VISUAL_WEIGHT = 0.7

HEAD_DIM = 128  # channels of q, k, v and o per head
KEY_TILE = 128  # keys of a KV tile of the attention, and of a block of the preparation passes
INV_SQRT_HEAD_DIM = HEAD_DIM**-0.5
QK_BLOCK = 16  # channels of an NVFP4 block of Q' / K', which has one scale: a compensation term fills whole blocks
MXFP8_BLOCK = 32  # channels of an MXFP8 scale block (one UE8M0 scale per 32 E4M3 values)
# Supported QK quantization formats; "nvfp4" is the default.
QK_FORMATS = ("nvfp4", "mxfp8")
DEFAULT_QK = "nvfp4"
# Compensation: Q' and K' carry, after the rotated head channels, the r_q channels of the Q-residual term, the r_k
# channels of the K-residual term (multiples of QK_BLOCK; the rank of a call is the pair (r_q, r_k)) and zero blocks
# up to the compensation channels of the QK build.
COMP_CHANNELS = 64
MXFP8_COMP_CHANNELS = 64
# Fused Q/K smoothing (prepare: qk_smoothing=True) draws up to QK_SMOOTHING_SAMPLE_ROWS tokens per operand:
# QK_SMOOTHING_EDGE_ROWS leading, strided interior, and QK_SMOOTHING_EDGE_ROWS trailing tokens. It centers K by
# m_safe, which clamps the sampled mean toward zero at the sampled midrange. Next, it normalizes each sampled row by
# its square-mean-root scale (mean_d sqrt(|x_{i,d}|))^2 and takes per-channel peaks s_Q(c) and s_K(c). Channel c of Q
# is multiplied and (K - m_safe) is divided by clamp(sqrt((s_K(c) + eps) / (s_Q(c) + eps)), 1 / MAX_FACTOR, MAX_FACTOR).
# Dead channels keep d_c = 1.
QK_SMOOTHING_SAMPLE_ROWS = 512
QK_SMOOTHING_EDGE_ROWS = 64
QK_SMOOTHING_EPS = 1.0e-6
QK_SMOOTHING_MAX_FACTOR = 32.0
# Per-(batch, head) record of fused Q/K smoothing: d and 1 / d as BF16 [128] each, then rotated center c as FP32 [128].
TRANSFORM_BYTES = 1024
TRANSFORM_D, TRANSFORM_INV_D, TRANSFORM_CENTER = 0, 256, 512
QK_ROW_BYTES = 128  # a packed token row of NVFP4 Q' / K': room for 256 E2M1 codes
# The bases kinds of the two compensation terms: "shared", the leading eigenvectors of one weighted sum of the Gram
# matrices of Q and K; "separate", each term on the leading eigenvectors of the other operand's Gram matrix
BASES = ("shared", "separate")


class Lens(NamedTuple):
    """The valid lengths of a call, int32 [B] each (or their addresses), None where absent: seq bounds q, k and v
    (valid_seq_lens), kv bounds k and v (valid_kv_lens), q bounds q (valid_q_lens)."""

    seq: Any = None
    kv: Any = None
    q: Any = None

    @property
    def keys(self):
        """The lengths of k and v."""
        return self.kv if self.seq is None else self.seq

    @property
    def queries(self):
        """The lengths of q."""
        return self.q if self.seq is None else self.seq

    def map(self, fn):
        """Return the lengths with fn applied to each one given."""
        return Lens(*(None if x is None else fn(x) for x in self))


def key_tiles(s: int) -> int:
    return (s + KEY_TILE - 1) // KEY_TILE


def qk_channels(
    rank: tuple[int, int],
    qk: str = DEFAULT_QK,
    *,
    mxfp8_k: int = MXFP8_BLOCK,
) -> int:
    """Return the channels of Q' and K' of the QK build for `rank` and format `qk`.

    * "nvfp4": 192 (up to 64 compensation channels) or 256 (up to 128 compensation channels).
    * "mxfp8": 128 (uncompensated), 160 (up to 32 compensation channels on K=32 targets), or 192 (up to 64
      compensation channels, or any compensated rank on K=64 targets). mxfp8_k is the K of the MXFP8 QK MMA of the
      target (target.mxfp8_mma_k).
    """
    comp = rank[0] + rank[1]
    if qk == "mxfp8":
        if comp == 0:
            return HEAD_DIM
        if mxfp8_k == 64 or comp > MXFP8_BLOCK:
            return HEAD_DIM + MXFP8_COMP_CHANNELS
        return HEAD_DIM + MXFP8_BLOCK
    if qk == "nvfp4":
        wide = comp > COMP_CHANNELS
        return HEAD_DIM + (2 * COMP_CHANNELS if wide else COMP_CHANNELS)
    raise ValueError(f"unsupported QK format {qk!r}; expected one of {QK_FORMATS}")


def qk_row_bytes(channels: int, qk: str = DEFAULT_QK) -> int:
    """Return the byte stride per head of a Q' / K' token row in global memory.

    MXFP8 rows round up to a multiple of 64 bytes (128 or 192) so TMA and SMEM stay on 128B/64B swizzling
    (K_SW128/K_SW64). Trailing bytes past `channels` are neither written nor read.
    """
    if qk == "mxfp8":
        return ((channels + 63) // 64) * 64
    if qk == "nvfp4":
        return QK_ROW_BYTES
    raise ValueError(f"unsupported QK format {qk!r}; expected one of {QK_FORMATS}")


def qk_scale_atoms(channels: int, qk: str = DEFAULT_QK) -> int:
    """Return the 512-byte atoms of the Q' / K' scale factors of a tile of `channels` channels: one per 64 channels
    for NVFP4 (sf_vec_size=16) and one per 128 channels for MXFP8 (sf_vec_size=32)."""
    if qk == "mxfp8":
        return (channels + 127) // 128
    if qk == "nvfp4":
        return channels // 64
    raise ValueError(f"unsupported QK format {qk!r}; expected one of {QK_FORMATS}")


# The channels and the scale atoms of the QK build of COMP_CHANNELS compensation channels, the one build of the sm120
# family
QK_CHANNELS = HEAD_DIM + COMP_CHANNELS
QK_SCALE_ATOMS = qk_scale_atoms(QK_CHANNELS)
# T: the anchor of a softmax row (its running maximum) only moves, and O is only rescaled, when the maximum of a key
# tile exceeds it by more than T binades. The default of the attention's rescale threshold
RESCALE_THRESHOLD = 4.0
E4M3_MAX = 448.0  # the largest finite E4M3 value
# The rescale thresholds that the attention offers per PV format, the default first:
#   * "fp8": the thresholds up to the default. Its E4M3 P reaches 2^-(18 - T) of a row's anchor: a threshold above
#     the default would cut weights that the default keeps
#   * "nvfp4": thresholds above the default as well. Its P has a scale per block of keys
RESCALE_THRESHOLDS = {
    "fp8": (RESCALE_THRESHOLD, 0.0, 2.0),
    "nvfp4": (RESCALE_THRESHOLD, 0.0, 2.0, 6.0, 8.0),
}


# Mean bias (in log2) of the FP8-PV P landing: log2(1 / (2 ln^2 2)). Their LSE stores subtract it.
LSE_LANDING_BIAS_LOG2 = -math.log2(2.0 * math.log(2.0) ** 2)
# Mean bias (in log2) of the NVFP4-PV P landing: FP8 bias plus log2(sqrt(2) / 1.5). Its LSE store subtracts it.
LSE_LANDING_BIAS_LOG2_NVFP4 = LSE_LANDING_BIAS_LOG2 + 0.5 - math.log2(1.5)


def p_prescale_log2(rescale_threshold: float) -> int:
    """Return log2 of the E4M3 P of a score at the anchor of its row, floor(log2(448) - T) at the rescale threshold T:
    the P of a score T binades above the anchor is then within the E4M3 range. ValueError, while a kernel is traced,
    unless 0 <= T <= log2(448)."""
    if not 0.0 <= rescale_threshold <= math.log2(E4M3_MAX):
        raise ValueError(
            f"an E4M3 P takes a rescale threshold from 0 to log2({E4M3_MAX:g}), got {rescale_threshold!r}"
        )
    return int(math.log2(E4M3_MAX) - rescale_threshold)


E2M1_MAX = 6.0  # the largest E2M1 value
# the V scale is a power of two at or above the largest deviation from the block means over the code range; the block
# means are stored divided by that scale too, so the deviation maximum also takes |mean| times this factor, which
# keeps the scaled mean of a block of large equal values (deviation zero) below 2^102 in FP32, with room for the block
# sums of P (at most 128 keys at the P prescale) that the means MMA multiplies it by
V_MEAN_HEADROOM = 2.0**-90
# f32 subnormal ulps per log2 unit of the exp2 landing: the landed bits are the f16 pattern of 2^t
SUBNORMAL_ULPS = 1024
# log2(e) / sqrt(HEAD_DIM), the score prescale folded into Q': the scores arrive in the log2 units the kernels
# exponentiate, and the score scale stays a power of two
QPRE = 1.4426950408889634 / HEAD_DIM**0.5
