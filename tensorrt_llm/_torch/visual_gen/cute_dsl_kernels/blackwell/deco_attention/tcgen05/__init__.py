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
"""DeCo-Attention on the tcgen05 targets (B200 sm_100a, GB300 sm_103a, Rubin sm_107a).

    workspace_size(b, s, sk, h, device, pv, rank, bases, qk, qk_smoothing)  # bytes of the workspace of a call
    prepare(q, k, v, workspace, pv, lens, comp, qk)  # q [B, SQ, H, 128], k, v [B, SK, Hkv, 128] -> buffers
    attention(buffers, o, sk, pv, rank, ...)              # the buffers -> BF16 o [B, SQ, H, 128]
    basis(buffers, pv, bases)                             # the compensation basis of the call

Kernels:
    * One kernel, of PV format "fp8" (fp8pv/): NVFP4 or MXFP8 QK with residual compensation and FP8 PV with V smoothing.
    * rank is the pair (r_q, r_k) of the compensation channels of the two terms, r_q + r_k at most
      max_comp_channels(qk): 128 for "nvfp4" (256-channel QK) and 64 for "mxfp8" (192-channel QK).
Files (what does not depend on the PV format is at this level):
    ptx.py   the inline PTX that the family alone issues
    tmem.py  tensor-memory loads and stores of register values
    qk.py    the NVFP4 and MXFP8 QK and their block-scaled layouts
    prep/    the preparation passes of Q and K: rotation, NVFP4 or MXFP8 codes and scales, compensation channels and
             basis
    fp8pv/   the kernel package: its attention, its V pass and the chain of its preparation
Calls:
    * The buffers of a call (operands and scratch of its launches) are views into the caller's workspace, laid out
      by the kernel package (its layout); a call writes every byte it reads, so the workspace may hold anything.
    * Every scale stays on the device, nothing reads device data back to the host and a call allocates nothing:
      prepare and attention capture into one CUDA graph.
    * The callers' arguments are checked by deco_attention.api, not here.
"""

import torch

from ..constants import COMP_CHANNELS, DEFAULT_QK, MXFP8_COMP_CHANNELS, QK_FORMATS, Lens
from ..inputs import Compensation
from ..runtime import Basis, carve, check_caller_basis, num_sms, workspace_bytes
from . import fp8pv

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
_KERNELS = {"fp8": fp8pv}
DEFAULT_PV = "fp8"


def pv_formats() -> tuple[str, ...]:
    """Return the PV formats of the kernels of this family."""
    return tuple(_KERNELS)


def qk_formats() -> tuple[str, ...]:
    """Return the QK formats of the kernels of this family."""
    return QK_FORMATS


def min_seq_len(pv: str) -> int:
    """Return the shortest sequence of the kernel of PV format pv: one token."""
    return 1


_MAX_COMP_CHANNELS = {"nvfp4": 2 * COMP_CHANNELS, "mxfp8": MXFP8_COMP_CHANNELS}


def max_comp_channels(qk: str = DEFAULT_QK) -> int:
    """Return the most compensation channels r_q + r_k of the compile target for QK format `qk`."""
    if qk not in _MAX_COMP_CHANNELS:
        raise ValueError(f"unsupported QK format {qk!r}; offered formats: {QK_FORMATS}")
    return _MAX_COMP_CHANNELS[qk]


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
    """Return the bytes of the workspace of one call of this shape (s query and sk key tokens), PV/QK format, rank,
    bases and qk_smoothing on `device`."""
    return workspace_bytes(
        _KERNELS[pv].layout(
            b, s, sk, h, rank, bases, num_sms(device), qk, qk_smoothing, grouped=grouped
        )
    )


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
    """Carve the buffers of a call from the workspace and fill the operands from raw q, k, v, on the current stream."""
    b, s, h, _ = q.shape
    if page_table is not None:
        comp.check_paged(grouped, k.shape[2])
    sk = k.shape[1] if page_table is None else page_table.shape[1] * k.shape[2]
    kernel = _KERNELS[pv]
    layout = kernel.layout(
        b,
        s,
        sk,
        h,
        comp.rank,
        comp.bases,
        num_sms(q.device),
        qk,
        comp.qk_smoothing,
        grouped=grouped,
    )
    buffers = carve(workspace, layout)
    if comp.basis is not None:
        check_caller_basis(comp.basis, kernel.basis(buffers, comp.bases), workspace, layout)
    kernel.prepare(q, k, v, buffers, lens, comp, qk, page_table=page_table)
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
    """Run the attention on the buffers of prepare into BF16 o [B, SQ, H, 128], on the current stream. sk: the sequence
    length of k and v."""
    _KERNELS[pv].attention(buffers, o, sk, rank, lens, rescale_threshold, qk)


def basis(buffers: dict[str, torch.Tensor], pv: str, bases: str) -> Basis:
    """Return the compensation basis that the eigensolver of prepare left in the buffers of a call: FP32
    [B, H, eig_directions(rank), 128] in the rotated frame, the leading direction last; one tensor, or with bases
    "separate" the two (basis of the Q-residual term, basis of the K-residual term)."""
    return _KERNELS[pv].basis(buffers, bases)
