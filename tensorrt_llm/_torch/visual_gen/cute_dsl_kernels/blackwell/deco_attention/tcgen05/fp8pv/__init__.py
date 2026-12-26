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
"""The FP8-PV kernel of the tcgen05 family: NVFP4 or MXFP8 QK with residual compensation and FP8 PV with V smoothing.

Files:
    prep.py      host chain of the preparation (the family's shared passes of ../prep and this kernel's V pass)
    v_pass.py    E4M3 V minus its means of every 128 keys
    launch.py    host entry of the attention: launch plan, scratch of the split launch, compile cache
    kernel.py    the kernel object: configuration, host-side setup of a launch, the CTA body
    load.py, mma.py, softmax.py, epilogue.py   the warp roles
    sched.py     work distribution inside a launch
    tuning.py    schedule constants per target
Attention:
    * The scores are exponentiated straight into E4M3 P (I-ExpCast), with a lazy rescale threshold of T binades, one
      of constants.RESCALE_THRESHOLDS["fp8"].
    * The row sum of P comes from the PV MMA; a BF16 MMA over the block sums of P adds the V means back, once per
      eight key tiles.
"""

import torch

from ... import target
from ...constants import (
    DEFAULT_QK,
    HEAD_DIM,
    Lens,
    key_tiles,
    qk_channels,
    qk_row_bytes,
    qk_scale_atoms,
)
from ...inputs import Compensation
from ...runtime import Layout, k_mean_buffer
from . import launch, prep


def _channels(rank: tuple[int, int], qk: str) -> int:
    return qk_channels(rank, qk, mxfp8_k=target.mxfp8_mma_k())


def layout(
    b: int,
    s: int,
    sk: int,
    h: int,
    rank: tuple[int, int],
    bases: str,
    nsm: int,
    qk: str = DEFAULT_QK,
    qk_smoothing: bool = False,
) -> Layout:
    """Return the buffers of one call in workspace order, name -> (dtype, shape): the operands, then the scratch."""
    q_tiles, k_tiles = key_tiles(s), key_tiles(sk)
    ch = _channels(rank, qk)
    rbytes = qk_row_bytes(ch, qk)
    atoms = qk_scale_atoms(ch, qk)
    return {
        "q4": (torch.uint8, (b, s, h, rbytes)),
        "k4": (torch.uint8, (b, sk, h, rbytes)),
        "q_sf": (torch.uint8, (b, h, q_tiles, atoms, 512)),
        "k_sf": (torch.uint8, (b, h, k_tiles, atoms, 512)),
        "v8": (torch.float8_e4m3fn, (b, sk, h, HEAD_DIM)),
        "v_mean": (torch.bfloat16, (b, h, k_tiles, HEAD_DIM)),
        "score_scale": (torch.float32, (1,)),
        "v8_scale": (torch.float32, (1,)),
        **prep.scratch(b, s, sk, h, rank, bases, qk, qk_smoothing),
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
    qk: str = DEFAULT_QK,
) -> None:
    """Run the preparation of this kernel on the buffers of a call (layout); the arguments as in prep.run."""
    flags = buffers.get("split_flags")
    if flags is not None:
        flags.zero_()
    prep.run(q, k, v, buffers, lens, comp, perm, qk)


def attention(
    buffers: dict[str, torch.Tensor],
    o: torch.Tensor,
    sk: int,
    rank: tuple[int, int],
    lens: Lens | None,
    rescale_threshold: float,
    qk: str = DEFAULT_QK,
    lse: torch.Tensor | None = None,
) -> None:
    """Run the attention of this kernel into BF16 o on the buffers that prepare filled; sk: the sequence length of k
    and v; lens: those prepare took; lse: None, or FP32 [B, SQ, H] for the log2 LSE of every query row."""
    launch.run(buffers, o, sk, _channels(rank, qk), lens, rescale_threshold, qk, lse)


basis = prep.basis
