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
"""DeCo-Attention for sm_120a (RTX PRO 6000): the kernel family built on the warp-level MMAs (mma.sync).

    workspace_size(b, s, sk, h, device, pv, rank, bases, qk, qk_smoothing)  # bytes of the workspace of a call
    prepare(q, k, v, workspace, pv, lens, comp, qk)  # q [B, SQ, H, 128], k, v [B, SK, Hkv, 128] -> buffers
    attention(buffers, o, sk, pv, rank, ...)              # the buffers -> BF16 o [B, SQ, H, 128]
    basis(buffers, pv, bases)                             # the compensation basis of the call

Kernels, one per PV format; a kernel package holds its attention, its V pass and the chain of its preparation:
    * The default "fp8" (fp8pv/) uses NVFP4 QK and FP8 PV with V smoothing.
    * "nvfp4" (nvfp4pv/) uses NVFP4 QK and NVFP4 PV.
Shared by the kernels:
    * ptx/: the inline PTX that the family alone issues; one module for what both kernels or the preparation use, one
      per kernel.
    * prep/: the preparation passes of Q and K, the basis launch that the V passes join and the host side that the
      preparation chains share. Q' and K' have 192 channels in NVFP4 (the 128 Hadamard-rotated channels, then the
      r_q channels of the Q-residual term, the r_k of the K-residual term and zero blocks up to 64), with their
      UE4M3 block scales and the score scale.
Compensation (rank = (r_q, r_k) and the bases kind; prep/chain.py):
    * The eigensolver delivers up to 64 directions per basis. The attention kernels do not depend on the rank or
      on the bases kind.
    * The basis of a call (runtime.Basis) is FP32 [B, H, directions, 128], the leading direction last: one tensor
      of max(r_q, r_k) directions for bases "shared", the two of r_q and r_k directions for "separate".
Calls:
    * With grouped=True, the caller has folded Q to Hkv heads. Each (batch, head) gets independent score and V
      scales, including all pieces of a split unit. The default keeps one pair of scales for the whole call.
    * With page_table, k and v are the HND planes [pages, Hkv, page_size, 128] of a single pool. The QK and V
      passes read these directly. The caller supplies any Gram matrices and K means needed by the eigensolver.
    * prepare and attention also take lens: the valid lengths (constants.Lens) on the device, read in place, or None.
    * The buffers of a call (the operands and the scratch of its launches) are views into the caller's workspace, laid
      out by the kernel package. A call writes every byte it reads: the workspace may hold anything.
    * Both calls enqueue their launches on the current stream. The rule of a CUDA graph capture is that of
      deco_attention.api (module docstring), which also checks the arguments of the callers. A kernel of this
      family compiles once per key: that of prep/chain.py (_compile) for a preparation chain, that of the
      launch.py of a kernel package for its attention.
"""

import torch

from ..constants import COMP_CHANNELS, DEFAULT_QK, KEY_TILE, Lens
from ..inputs import Compensation
from ..runtime import Basis, Layout, carve, check_caller_basis, num_sms, workspace_bytes
from . import fp8pv, nvfp4pv
from .prep import chain

__all__ = [
    "DEFAULT_PV",
    "DEFAULT_QK",
    "attention",
    "basis",
    "max_comp_channels",
    "min_seq_len",
    "prepare",
    "pv_formats",
    "qk_formats",
    "workspace_size",
]

# PV format -> the package of its kernel
_KERNELS = {"fp8": fp8pv, "nvfp4": nvfp4pv}
DEFAULT_PV = "fp8"


def pv_formats() -> tuple[str, ...]:
    """Return the PV formats of the kernels of this family."""
    return tuple(_KERNELS)


def qk_formats() -> tuple[str, ...]:
    """Return the QK formats of the kernels of this family."""
    return (DEFAULT_QK,)


def min_seq_len(pv: str) -> int:
    """Return the shortest sequence of the kernel of PV format pv: one key tile for "fp8", one token for "nvfp4"."""
    return {"fp8": KEY_TILE, "nvfp4": 1}[pv]


def max_comp_channels(qk: str = DEFAULT_QK) -> int:
    """Return the most compensation channels r_q + r_k of this family: those of its one QK build."""
    return COMP_CHANNELS


def _layout(
    pv: str,
    b: int,
    s: int,
    sk: int,
    h: int,
    nsm: int,
    rank: tuple[int, int],
    bases: str,
    qk_smoothing: bool = False,
    *,
    grouped: bool = False,
) -> tuple[Layout, int]:
    """Return the buffers of one call in workspace order (the layout of the kernel package of PV format pv) and
    their bytes."""
    layout = _KERNELS[pv].layout(b, s, sk, h, nsm, rank, bases, qk_smoothing, grouped=grouped)
    return layout, workspace_bytes(layout)


def workspace_size(
    b: int,
    s: int,
    sk: int,
    h: int,
    device: torch.device | str,
    pv: str,
    rank: tuple[int, int],
    bases: str,
    qk: str = DEFAULT_QK,
    qk_smoothing: bool = False,
    *,
    grouped: bool = False,
) -> int:
    """Return the bytes of the workspace of one call of this shape (s query and sk key tokens), rank, bases kind and
    qk_smoothing with the kernel of PV format pv on `device`."""
    return _layout(pv, b, s, sk, h, num_sms(device), rank, bases, qk_smoothing, grouped=grouped)[1]


def prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    workspace: torch.Tensor,
    pv: str,
    lens: Lens | None,
    comp: Compensation,
    qk: str = DEFAULT_QK,
    *,
    grouped: bool = False,
    page_table: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Return the buffers of the call (name -> tensor, views into the workspace), filled from raw BF16 q, k, v."""
    b, s, h, _ = q.shape
    if page_table is not None:
        comp.check_paged(grouped, k.shape[2])
    kernel = _KERNELS[pv]
    sk = k.shape[1] if page_table is None else page_table.shape[1] * k.shape[2]
    layout, _ = _layout(
        pv,
        b,
        s,
        sk,
        h,
        num_sms(q.device),
        comp.rank,
        comp.bases,
        comp.qk_smoothing,
        grouped=grouped,
    )
    buffers = carve(workspace, layout)
    if comp.basis is not None:
        check_caller_basis(comp.basis, chain.basis(buffers, comp.bases), workspace, layout)
    kernel.prepare(q, k, v, buffers, lens, comp, page_table=page_table)
    return buffers


def attention(
    buffers: dict[str, torch.Tensor],
    o: torch.Tensor,
    sk: int,
    pv: str,
    rank: tuple[int, int],
    lens: Lens | None,
    rescale_threshold: float,
    qk: str = DEFAULT_QK,
) -> None:
    """Write BF16 o [B, SQ, H, 128] from the buffers of prepare, with the lengths prepare took, on the current stream.
    sk: the sequence length of k and v."""
    _KERNELS[pv].attention(buffers, o, sk, lens, rescale_threshold)


def basis(buffers: dict[str, torch.Tensor], pv: str, bases: str) -> Basis:
    """Return the compensation basis that the eigensolver of prepare left in the buffers of a call: FP32
    [B, H, directions, 128] in the rotated frame, the leading direction last. Bases "shared": one tensor of
    max(r_q, r_k) directions; "separate": the two of the r_q directions of the Q-residual term and the r_k of the
    K-residual term."""
    return chain.basis(buffers, bases)
