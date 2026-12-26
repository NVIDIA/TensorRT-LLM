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
"""The FP8-PV kernel of the sm120 family: NVFP4 QK with residual compensation, FP8 PV with V smoothing per 128-key tile.

Files (kernel.py describes the attention):
    prep.py      host chain of the preparation (the passes of ../prep and this kernel's V pass)
    v_pass.py    E4M3 V minus its means of every 128 keys: the V scan and V pass of the basis launch, or its own launch
    launch.py    host entry of the attention: launch plan, scratch, compile cache
    layout.py    shared-memory stages, key order and per-lane fragment addresses
    kernel.py    the attention kernel: stage ring and the CTA body of a whole unit or a key-range piece
    mma.py       the MMA phases: QK, transposed PV and means, zero-P skipping
    softmax.py   the P pass: I-ExpCast landing into E4M3, lazy rescale (threshold of T binades), row and block sums
    epilogue.py  output rows, partials of the split tail and their merge launch
    scan.py      the per-tile flags of a non-finite V or v_mean
The kernel takes sequences of at least one key tile (128 tokens).
"""

import torch

from ...common.hot_tile import hot_buffers, hot_tile
from ...constants import HEAD_DIM, QK_ROW_BYTES, QK_SCALE_ATOMS, Lens, key_tiles
from ...inputs import Compensation
from ...runtime import Layout, k_mean_buffer
from . import launch, prep


def layout(
    b: int,
    s: int,
    sk: int,
    h: int,
    nsm: int,
    rank: tuple[int, int],
    bases: str,
    qk_smoothing: bool = False,
) -> Layout:
    """Return the buffers of one call in their order in the workspace, name -> (dtype, shape), with T tiles of the
    s query tokens and of the sk key tokens."""
    q_tiles, tiles = key_tiles(s), key_tiles(sk)
    return {
        "q4": (torch.uint8, (b, s, h, QK_ROW_BYTES)),
        "k4": (torch.uint8, (b, sk, h, QK_ROW_BYTES)),
        "q_sf": (torch.uint8, (b, h, q_tiles, QK_SCALE_ATOMS, 512)),
        "k_sf": (torch.uint8, (b, h, tiles, QK_SCALE_ATOMS, 512)),
        "v8": (torch.float8_e4m3fn, (b, sk, h, HEAD_DIM)),
        "v_mean": (torch.bfloat16, (b, h, tiles * 8, HEAD_DIM)),
        "score_scale": (torch.float32, (1,)),
        "v8_scale": (torch.float32, (1,)),
        "v_flags": (torch.int32, (b, h, tiles)),
        **prep.scratch(b, s, sk, h, nsm, rank, bases, qk_smoothing),
        **launch.scratch(b, s, sk, h, nsm),
        **(hot_buffers(b, h, sk) if hot_tile(sk) else {}),
        # last: the other buffers keep their offsets with and without it
        **k_mean_buffer(b, h, qk_smoothing),
    }


def prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    buffers: dict[str, torch.Tensor],
    lens: Lens | None,
    comp: Compensation,
) -> None:
    """Run the preparation of this kernel (prep.run) on the buffers of a call, which may hold anything on entry."""
    # the four words of the basis launch must be zero when it starts; the V pass sets the flags of its tiles
    buffers["done"].zero_()
    buffers["v_flags"].zero_()
    prep.run(q, k, v, buffers, lens, comp)


def attention(
    buffers: dict[str, torch.Tensor],
    o: torch.Tensor,
    sk: int,
    lens: Lens | None,
    rescale_threshold: float,
    lse: torch.Tensor | None = None,
) -> None:
    """Run the attention of this kernel: BF16 o from the buffers that prepare has filled, with the sequence length sk
    of k and v, the lengths it took and the rescale threshold of the softmax, one of
    constants.RESCALE_THRESHOLDS["fp8"]; with lse, also the log2 LSE of every query row into FP32 [B, SQ, H]."""
    launch.run(buffers, o, sk, lens, rescale_threshold, lse)
