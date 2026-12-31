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
"""NVFP4-PV kernel of the sm120 family: NVFP4 QK with residual compensation, NVFP4 PV of V' in V's own channels.

Files:
    prep.py      host chain of the preparation (the passes of ../prep and this kernel's V pass)
    v_pass.py    V' = V minus its 16-key means in NVFP4: the V scan and V pass of the basis launch, or its own launch
    launch.py    host entry of the attention: launch plan, scratch, compile cache
    layout.py    the per-tile images of K', V' and their scales and means, which the preparation writes
    kernel.py    the attention kernel
    softmax.py   the P pass: anchors, block scales and the landing of the E2M1 elements
"""

import torch

from ...constants import QK_ROW_BYTES, QK_SCALE_ATOMS, Lens
from ...inputs import Compensation
from ...runtime import Layout, k_mean_buffer
from . import launch, prep
from .layout import STAGE, key_tiles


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
    """Return the buffers of one call in workspace order, name -> (dtype, shape): the operands, then the scratch.
    img holds per key tile of the sk keys the image of K', V', their scales and v_mean; zero past the keys."""
    return {
        "q4": (torch.uint8, (b, s, h, QK_ROW_BYTES)),
        "q_sf": (torch.uint8, (b, h, key_tiles(s), QK_SCALE_ATOMS, 512)),
        "img": (torch.uint8, (b * h * key_tiles(sk) * STAGE,)),
        "score_scale": (torch.float32, (1,)),
        "v4_scale": (torch.float32, (1,)),
        **prep.scratch(b, s, sk, h, nsm, rank, bases, qk_smoothing),
        **launch.scratch(b, s, sk, h, nsm),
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
    perm: torch.Tensor,
) -> None:
    """Run the preparation on the buffers of a call (layout): the operands from BF16 q, k, v. Every buffer may hold
    anything on entry; the counters of the basis launch and of the attention's split units, which must be zero when
    their launches start, are zeroed here. lens, comp: as in prep.run."""
    buffers["done"].zero_()
    launch.split_counters(buffers["split"]).zero_()
    prep.run(q, k, v, buffers, lens, comp, perm)


def attention(
    buffers: dict[str, torch.Tensor],
    o: torch.Tensor,
    sk: int,
    lens: Lens | None,
    rescale_threshold: float,
    lse: torch.Tensor | None = None,
) -> None:
    """Run the attention: BF16 o from the buffers of a call that prepare has filled; sk: the sequence length of k and
    v; lens: those of prepare, or None; rescale_threshold: the rescale threshold of the softmax, one of
    constants.RESCALE_THRESHOLDS["nvfp4"]; lse: None, or FP32 [B, SQ, H] for the log2 LSE of every query row."""
    launch.run(buffers, o, sk, lens, rescale_threshold, lse)
