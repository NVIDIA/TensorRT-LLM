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
"""Host API of the DeCo-Attention kernels: stateless functions on the current stream.

    workspace = torch.empty(workspace_size(batch, seq_len, heads), dtype=torch.uint8, device="cuda")
    out = torch.empty_like(q)
    attention(prepare(q, k, v, workspace), out)     # BF16 [B, SQ, H, 128] in and out

Grouped K/V heads:
    * k and v may hold fewer heads, BF16 [B, SK, Hkv, 128] with H a multiple of Hkv. Head h of q attends head
      h // (H / Hkv) of k and v, which the preparation reads in place. The operands and the workspace are those of
      H heads.

Cross-attention:
    * k and v may hold another sequence, BF16 [B, SK, Hkv, 128]. q and out keep [B, SQ, H, 128].
    * workspace_size takes seq_len_kv. The default draw samples the rows of Q over SQ and the rows of K over SK.
    * A cross-attention call takes valid_kv_lens and valid_q_lens in place of valid_seq_lens.

Workspace:
    * One flat buffer owned by the caller; a call keeps the operands of the attention and its scratch in it.
    * A call depends on nothing the buffer held before: one buffer serves calls of any shape that fits.
    * prepare returns the operands as views into it; they hold until the workspace is written again.

Kernels:
    * Family of the current GPU (target.kernel_family()): "tcgen05" on B200, GB300 and Rubin, "sm120" on RTX PRO 6000.
    * pv: None or "fp8" selects FP8 PV on all supported families. On sm120, "nvfp4" selects NVFP4 PV.
    * qk: None or "nvfp4" selects NVFP4 QK on all supported families. On tcgen05, "mxfp8" selects MXFP8 QK.
    * Sequences of at least min_seq_len(pv) tokens: one token, or one key tile of 128 for "fp8" on sm120.
    * A family package deco_attention/<family> exports DEFAULT_PV, DEFAULT_QK, pv_formats, qk_formats,
      max_comp_channels, min_seq_len, workspace_size, prepare, attention and basis; the functions here check the
      caller's arguments (ValueError), resolve the defaults and forward resolved values to it: the compensation of a
      call as inputs.Compensation, a basis as the tuple of its tensors (runtime.Basis).

Compensation (the switches of prepare; workspace_size takes rank, bases, qk and qk_smoothing):
    * rank: the channels (r_q, r_k) of the two compensation terms, multiples of 16 with r_q + r_k at most
      max_comp_channels(qk) (NVFP4: 128 on tcgen05, 64 on sm120; MXFP8: 64 on tcgen05). An int r is (r, r); None
      selects target.default_rank(qk) for each term. The Q-residual term compensates the rounding residual of Q on r_q
      directions, the K-residual term that of K on r_k directions; 0 drops a term.
    * bases: "shared" uses the leading eigenvectors of the sum of the trace-normalized Q and K Gram matrices.
      "separate" projects the Q residual onto the leading eigenvectors of Gk and the K residual onto those of Gq.
      With a single separate term only the other operand supplies its basis.
    * rows: the tokens the Gram matrices are estimated on, one tensor for both or a pair (rows of Q, rows of K).
    * grams: the Q and K Gram matrices computed by modality_grams for a packed multimodal sequence.
    * basis: Operands.basis of an earlier call of the same rank and bases, in place of the eigensolver.
    * attention takes rescale_threshold, one of rescale_thresholds(pv).
    * A pair (rank, rows, basis) is a tuple or a list of two.

LSE (attention: lse):
    * FP32 [B, SQ, H], contiguous on the device of q and disjoint from out: the log2 LSE of every query row,
      log2 sum_j 2^(log2(e) s_j) over its valid keys, s = q k^T / sqrt(128). Ring and Attention2D parallelism merge
      partial outputs with it.
    * It is that of the weights the output was normalized with (the P of the kernel), less the mean landing bias of
      the kernel (constants.LSE_LANDING_BIAS_LOG2, LSE_LANDING_BIAS_LOG2_NVFP4). A merge through it is exact for the
      kernel's own output. A query row past the valid query length, or a row without a valid key, gets -inf; its
      output is zero.
    * With qk_smoothing the scores are those of K - Operands.k_mean: add log2(e) q k_mean^T / sqrt(128) for the LSE
      of q k^T.

CUDA graphs:
    * Unmasked, untagged prepare and attention allocate nothing and can be captured directly. With key_tags or valid
      lengths, prepare derives its key permutation on the device, so capture it with torch.cuda.graph so PyTorch owns
      the temporary sort storage across replays; raw CUDA runtime capture raises RuntimeError.
    * A capture follows one eager call with the same shape and arguments. That call compiles the kernels of the call,
      each logged with its key, and builds the rotation, default rows, priority table, and unmasked key-order table;
      a first use of any of them under capture raises RuntimeError. A family lists what a kernel compiles for beside
      its key.
"""

from types import ModuleType
from typing import NamedTuple

import torch

from .._deco_eligibility import CROSS_ATTENTION_MIN_SEQ_LEN as CROSS_ATTENTION_MIN_SEQ_LEN
from .._deco_eligibility import HEAD_DIM as HEAD_DIM
from .._deco_eligibility import SELF_ATTENTION_MIN_SEQ_LEN as SELF_ATTENTION_MIN_SEQ_LEN
from .._deco_eligibility import ineligible_reason as ineligible_reason
from . import target
from .constants import BASES, DEFAULT_QK, RESCALE_THRESHOLDS, Lens
from .inputs import Compensation, _check_key_tags, check_perm, key_order, rank_pair, sample_rows
from .runtime import Basis


class Operands(NamedTuple):
    """What prepare returns and attention takes: the kernel (PV format, rank, QK format), the shape (batch, seq_len,
    heads) of q, the sequence length of k and v, and the buffers of the call, name -> view into the workspace (the
    operands and the scratch of the attention)."""

    pv: str
    rank: tuple[int, int]
    shape: tuple[int, int, int]
    seq_len_kv: int
    buffers: dict[str, torch.Tensor]
    lens: Lens | None = None
    basis: torch.Tensor | Basis | None = None
    qk: str = DEFAULT_QK
    # with qk_smoothing: the FP32 [B, H, 128] K centers (m_safe) that the preparation subtracted
    k_mean: torch.Tensor | None = None


def pv_formats() -> tuple[str, ...]:
    """Return the PV formats of the kernels of the current target, among "fp8" and "nvfp4" (module docstring)."""
    return target.family().pv_formats()


def qk_formats() -> tuple[str, ...]:
    """Return the QK formats of the kernels of the current target, among "nvfp4" and "mxfp8"."""
    return target.family().qk_formats()


def max_comp_channels(qk: str | None = None) -> int:
    """Return the most compensation channels r_q + r_k of the current target for QK format `qk` (None: default)."""
    resolved = target.resolve_qk(qk)
    return target.family().max_comp_channels(resolved)


def rescale_thresholds(pv: str | None = None) -> tuple[float, ...]:
    """Return the rescale thresholds that the attention of the kernel of PV format pv (None: the family's default)
    offers, the default first."""
    return RESCALE_THRESHOLDS[_family(pv)[1]]


def _family(pv: str | None, qk: str | None = None) -> tuple[ModuleType, str, str]:
    """Check pv and qk; return (family, resolved_pv, resolved_qk)."""
    family = target.family()
    if pv is None:
        pv = family.DEFAULT_PV
    elif pv not in family.pv_formats():
        raise ValueError(
            f"pv {pv!r} is not offered on {target.arch()}: the PV formats of this target are "
            f"{family.pv_formats()}"
        )
    resolved_qk = target.resolve_qk(qk)
    return family, pv, resolved_qk


def _terms(
    rank: int | tuple[int, int] | list[int] | None, bases: str, qk: str = DEFAULT_QK
) -> tuple[tuple[int, int], str, float]:
    """Resolve the rank, eigensolver variant and Q contribution for shared and single-operand bases."""
    if bases not in BASES:
        raise ValueError(f"bases {bases!r} is not one of {BASES}")
    rank = rank_pair(rank, qk)
    if bases == "separate" and not all(rank):
        return rank, "shared", 0.0 if rank[1] == 0 else 1.0
    return rank, bases, 0.5


def min_seq_len(pv: str | None = None) -> int:
    """Return the shortest sequence that the kernel of PV format pv (None: the family's default) takes."""
    family, pv, _ = _family(pv)
    return family.min_seq_len(pv)


def _check_seq_len(family: ModuleType, pv: str, seq_len: int) -> None:
    if seq_len < family.min_seq_len(pv):
        raise ValueError(
            f"pv {pv!r} on {target.arch()} takes sequences of at least {family.min_seq_len(pv)} tokens, "
            f"got {seq_len}"
        )


# The kernels move q, k, v and out through TMA descriptors and vector stores built on 256-byte aligned base addresses,
# the alignment of every allocation and of the workspace.
TENSOR_ALIGNMENT = 256


def token_rows(x: torch.Tensor) -> bool:
    """Whether the tokens of x [B, S, H, HEAD_DIM] are rows of HEAD_DIM H contiguous elements at one pitch, a multiple
    of the alignment, over the batch: a contiguous tensor, or a view of the fused projection [B, S, Hq + 2 Hkv, D]."""
    return (
        x.stride(3) == 1
        and x.stride(2) == HEAD_DIM
        and x.stride(1) >= x.shape[2] * HEAD_DIM
        and x.stride(1) % (TENSOR_ALIGNMENT // x.element_size()) == 0
        and x.stride(0) == x.shape[1] * x.stride(1)
    )


def _check(
    shape: tuple[int, ...] | None,
    device: torch.device | None,
    *,
    token_views: bool = False,
    **tensors: torch.Tensor,
) -> tuple[tuple[int, ...], torch.device]:
    """Check that the caller's tensors (name=tensor) are BF16 tensors of one shape [B, S, H, HEAD_DIM] (shape, or that
    of the first tensor for None) without an empty dimension, contiguous (token_views: or a view whose tokens are
    rows at one pitch, token_rows), on one device (device, or that of the first tensor), at 256-byte aligned
    addresses; return both."""
    for name, x in tensors.items():
        if (
            not torch.is_tensor(x)
            or x.dtype != torch.bfloat16
            or x.dim() != 4
            or x.shape[3] != HEAD_DIM
            or not (x.is_contiguous() or (token_views and token_rows(x)))
            or (shape is not None and tuple(x.shape) != shape)
        ):
            raise ValueError(
                f"{name} must be a contiguous BF16 tensor of shape "
                f"{list(shape) if shape else '[B, S, H, %d]' % HEAD_DIM}"
                + (" or a view of a fused projection with that shape" if token_views else "")
            )
        if x.numel() == 0:
            raise ValueError(
                f"{name} has an empty dimension; a sample without tokens is given by valid_seq_lens"
            )
        if x.data_ptr() % TENSOR_ALIGNMENT:
            raise ValueError(
                f"{name} must start at a {TENSOR_ALIGNMENT}-byte aligned address, as every allocation does: a view "
                f"into one at an offset that is not a multiple of {TENSOR_ALIGNMENT // 2} elements is not taken"
            )
        if device is not None and x.device != device:
            raise ValueError(f"{name} is on {x.device}, not on {device}")
        shape, device = tuple(x.shape), x.device
    return shape, device


def _read_in_place(x: object, dtype: torch.dtype, device: torch.device) -> bool:
    """Whether x is what the kernels read in place besides q, k and v: a contiguous tensor of a dtype on the device
    at a 16-byte aligned address."""
    return (
        torch.is_tensor(x)
        and x.dtype == dtype
        and x.device == device
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
    )


def _check_rows(
    name: str, rows: torch.Tensor, shape: tuple[int, ...], device: torch.device, per_sample: bool
) -> None:
    """Check a caller's rows: an int32 tensor that the kernels read in place (_read_in_place), not empty, [m] or,
    where per_sample allows it (a call with valid lengths), [B, m]."""
    if not _read_in_place(rows, torch.int32, device) or not (
        rows.dim() == 1 or (per_sample and rows.dim() == 2 and rows.shape[0] == shape[0])
    ):
        raise ValueError(
            f"{name} must be a contiguous int32 tensor on {device} at a 16-byte aligned address, one-dimensional "
            f"or, with valid lengths, [{shape[0]}, m]"
        )
    if rows.numel() == 0:
        raise ValueError(f"{name} must hold at least one token: the basis is estimated on them")


def _basis_tensors(
    basis: torch.Tensor | Basis | list[torch.Tensor],
    bases: str,
    shape: tuple[int, ...],
    device: torch.device,
) -> Basis:
    """Check a caller's basis and return the tuple of its tensors: for bases "shared" one FP32 tensor
    [B, H, directions, HEAD_DIM] that the kernels read in place (_read_in_place), for "separate" a pair of them (the
    family checks the directions and the place of a basis that overlaps the workspace)."""
    parts = (basis,) if bases == "shared" else basis
    if (
        not isinstance(parts, (tuple, list))
        or len(parts) != (1 if bases == "shared" else 2)
        or not all(
            _read_in_place(u, torch.float32, device)
            and u.dim() == 4
            and (u.shape[0], u.shape[1], u.shape[3]) == (shape[0], shape[2], HEAD_DIM)
            for u in parts
        )
    ):
        raise ValueError(
            f"basis must be Operands.basis of a call of this batch and heads with bases {bases!r}: "
            + ("one tensor" if bases == "shared" else "a pair of tensors")
            + f", contiguous FP32 [{shape[0]}, {shape[2]}, directions, {HEAD_DIM}] on {device} at a 16-byte "
            "aligned address"
        )
    return tuple(parts)


def workspace_size(
    batch: int,
    seq_len: int,
    heads: int,
    device: torch.device | str = "cuda",
    pv: str | None = None,
    rank: int | tuple[int, int] | None = None,
    *,
    bases: str = "shared",
    qk: str | None = None,
    qk_smoothing: bool = False,
    seq_len_kv: int | None = None,
) -> int:
    """Return the bytes of workspace that one call of this shape, PV/QK format, rank, bases and smoothing needs.

    * heads: the head count of q, also when k and v hold fewer heads.
    * seq_len_kv: the sequence length of k and v in cross-attention. None takes seq_len.
    """
    family, pv, qk = _family(pv, qk)
    if not isinstance(qk_smoothing, bool):
        raise ValueError(f"qk_smoothing must be a bool, got {qk_smoothing!r}")
    rank, bases, _ = _terms(rank, bases, qk)
    if seq_len_kv is None:
        seq_len_kv = seq_len
    _check_seq_len(family, pv, min(seq_len, seq_len_kv))
    return family.workspace_size(
        batch, seq_len, seq_len_kv, heads, device, pv, rank, bases, qk, qk_smoothing
    )


def prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    workspace: torch.Tensor,
    pv: str | None = None,
    rank: int | tuple[int, int] | list[int] | None = None,
    rows: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
    valid_seq_lens: torch.Tensor | None = None,
    *,
    bases: str = "shared",
    grams: torch.Tensor | None = None,
    basis: torch.Tensor | Basis | None = None,
    qk: str | None = None,
    qk_smoothing: bool = False,
    k_mean: torch.Tensor | None = None,
    valid_kv_lens: torch.Tensor | None = None,
    valid_q_lens: torch.Tensor | None = None,
    key_tags: torch.Tensor | None = None,
    perm: torch.Tensor | None = None,
) -> Operands:
    """Run the preparation: write the operands of the attention into the workspace and return them (views into it).

    Args:
        q, k, v: BF16 q [B, SQ, H, 128] and k, v [B, SK, Hkv, 128] on one device, at 256-byte aligned addresses (as
            every allocation and every view at an offset of a multiple of 128 elements is): contiguous, or the slices
            of a fused projection [B, SQ, Hq + 2 Hkv, 128], whose tokens the kernels read in place at the
            projection's pitch. SK is SQ outside cross-attention. H is a multiple of Hkv, and head h of q attends
            head h // (H / Hkv) of k and v.
        workspace: uint8 [>= workspace_size(B, SQ, H, device, pv, rank, bases=bases, qk=qk, qk_smoothing=qk_smoothing,
            seq_len_kv=SK)] on that device, 256-byte aligned, any content. The size from the head count H of q covers
            every Hkv that divides H.
        pv: PV format ("fp8" or "nvfp4", None selects the GPU default).
        rank, bases: the compensation channels and their bases (module docstring).
        rows: int32 [m] on that device at a 16-byte aligned address, not empty: the tokens the Gram matrices of Q and
            of K are estimated on; a pair (rows of Q, rows of K) gives each operand its own.
            * None selects the default draw, sample_rows(seq_len, device, rank=rank), when rank != (0, 0) and grams
              and basis are absent. Without compensation channels, rows is rejected (smoothing draws its own 512 rows).
            * A caller's draw should hold at least twice the channels of the larger term where the sequence has that
              many tokens, as the default draw does; the kernels clamp a row outside [0, SQ) to the sequence.
            * Cross-attention draws the rows of Q over SQ and the rows of K over SK by default. The kernels clamp a
              row of K to [0, SK).
        grams: FP32 [2, B, H, 128, 128] on the input device. The matrices of Q and K, in that order, are read in
            place before trace normalization and must lie outside the workspace. When qk_smoothing is True, grams must
            be mean outer products matching the sample weights of k_mean (as modality_grams and modality_k_mean
            produce); a supplied K Gram whose uncentered trace is below MIN_GRAM_TRACE counts as zero. Rejected when
            rank == (0, 0). Mutually exclusive with rows and basis.
        basis: None, or Operands.basis of an earlier call of this batch, heads, rank and bases: the preparation then
            runs no eigensolver and reads the tensors in place, and rows is not used.
            * Operands.basis of a call that computed its basis is a view into the workspace. A later call on that
              workspace keeps it only if it has the same shape, rank and bases and passes a basis itself: a call
              that computes its basis writes it to the same place, and any other call lays the workspace out anew.
              Nothing detects an overwritten view, so a basis that is to outlive other calls is cloned first.
            * A basis that overlaps the bytes of this call in the workspace must be the view of such a call
              (ValueError otherwise); a clone lies anywhere else.
        qk: QK format ("nvfp4" or "mxfp8", None selects the GPU default).
        qk_smoothing: True selects the fused Q/K smoothing of the preparation (constants.py). Over a deterministic
            stratified 512-row draw, K is safely centered by m_safe and each channel of Q is multiplied and that of K
            divided by a factor in [1/32, 32] that equalizes their token-normalized peaks, before rotation and
            quantization. Mutually exclusive with basis.
        k_mean: required when both qk_smoothing and grams are given: contiguous FP32 [B, H, 128] weighted mean of K
            on the input device, outside the workspace, used to center the supplied K Gram. Rejected when
            rank == (0, 0).
        valid_seq_lens: None (every batch element is full), or int32 [B] on that device at a 16-byte aligned address.
            * A call with valid_seq_lens is self-attention. Its q, k and v have one sequence length.
            * Batch element b has valid tokens on its first n = clamp(valid_seq_lens[b], 0, SQ) positions: it attends
              only its valid keys, its output rows from n on are zero, and q, k and v from n on have no influence.
            * The kernels read the tensor in place, also in the attention (it must hold until then); nothing reads it
              on the host.
            * The default draw is mapped into each valid prefix (row r stands for token floor(r n / SQ)); rows of the
              caller, [m] or [B, m] per batch element, are taken as given, and a row from n on stands for token n - 1.
              A caller's draw is therefore made within the valid tokens:
              sample_rows(seq_len, device, rank=rank, tokens=mask, rate=..., min_rows=...) with the bool mask
              [B, seq_len] of the valid prefixes, arange(seq_len) < valid_seq_lens[:, None]. Eager calls can reuse
              the draw for the same mask while its version counter matches. Inference tensors are sampled each time.
        valid_kv_lens, valid_q_lens: None, or int32 [B] like valid_seq_lens, for any SK: the valid keys and the valid
            queries of each batch element. Mutually exclusive with valid_seq_lens. Keys and queries past them have no
            influence, the output rows past the valid queries are zero, and so is every row of a batch element without
            valid keys. The default draw maps the rows of K into the valid keys, and those of Q into the valid queries.
        key_tags: None, or a 1-D integer tensor [SK] on the input device tagging each key modality (0 visual,
            positive other modalities, negative padding). Mutually exclusive with perm. Preparation gathers K and V in
            ``inputs.key_order`` order without changing exact attention.
        perm: None, or a 16-byte aligned contiguous int32 key permutation ``[1, SK]`` or ``[B, SK]`` on the input
            device (for example from ``inputs.key_order``). Mutually exclusive with key_tags. When valid_seq_lens or
            valid_kv_lens is given, the first n entries of each row must be a permutation of the n valid keys 0..n-1
            so padded keys stay past the valid prefix. When None, preparation derives ``perm`` via ``inputs.key_order``.
    """
    family, pv, qk = _family(pv, qk)
    if not isinstance(qk_smoothing, bool):
        raise ValueError(f"qk_smoothing must be a bool, got {qk_smoothing!r}")
    rank, bases, q_weight = _terms(rank, bases, qk)
    shape, device = _check(None, None, token_views=True, q=q)
    kv_shape, _ = _check(None, device, token_views=True, k=k, v=v)
    if kv_shape[0] != shape[0] or shape[2] % kv_shape[2]:
        raise ValueError(
            f"k and v must have the batch of q, {shape[0]}, and a head count that divides that of q, "
            f"{shape[2]}; got {[kv_shape[0], kv_shape[2]]}"
        )
    _check_seq_len(family, pv, min(shape[1], kv_shape[1]))
    if (
        not torch.is_tensor(workspace)
        or workspace.dtype != torch.uint8
        or workspace.dim() != 1
        or workspace.device != device
        or not workspace.is_contiguous()
    ):
        raise ValueError(f"workspace must be a contiguous one-dimensional uint8 tensor on {device}")
    lens = Lens(valid_seq_lens, valid_kv_lens, valid_q_lens)
    if lens.seq is not None and (lens.kv is not None or lens.q is not None):
        raise ValueError("valid_seq_lens excludes valid_kv_lens and valid_q_lens")
    for name, given in zip(Lens._fields, lens):
        if given is not None and not (
            _read_in_place(given, torch.int32, device) and tuple(given.shape) == shape[:1]
        ):
            raise ValueError(
                f"valid_{name}_lens must be a contiguous int32 tensor [{shape[0]}] on {device} at a 16-byte aligned "
                "address"
            )
    if lens.seq is not None and kv_shape[1] != shape[1]:
        raise ValueError("valid_seq_lens requires q, k and v of one sequence length")
    if all(given is None for given in lens):
        lens = None
    rows_q = rows_k = None
    compensated = rank != (0, 0)
    needs_stats = compensated
    if k_mean is not None and (not qk_smoothing or grams is None):
        raise ValueError("k_mean is only used when both qk_smoothing and grams are given")
    if grams is not None:
        if not needs_stats or rows is not None or basis is not None:
            raise ValueError(
                "grams requires compensation channels and cannot be combined with rows or basis"
            )
        gram_shape = (2, shape[0], shape[2], HEAD_DIM, HEAD_DIM)
        if not _read_in_place(grams, torch.float32, device) or tuple(grams.shape) != gram_shape:
            raise ValueError(
                f"grams must be a contiguous FP32 tensor {gram_shape} on {device} at a "
                "16-byte aligned address"
            )
        gram_start, workspace_start = grams.data_ptr(), workspace.data_ptr()
        if (
            gram_start < workspace_start + workspace.numel()
            and workspace_start < gram_start + grams.nbytes
        ):
            raise ValueError("grams overlaps the preparation workspace")
        if qk_smoothing:
            km_shape = (shape[0], shape[2], HEAD_DIM)
            if (
                k_mean is None
                or not _read_in_place(k_mean, torch.float32, device)
                or tuple(k_mean.shape) != km_shape
            ):
                raise ValueError(
                    f"qk_smoothing with grams requires k_mean as a contiguous FP32 tensor {km_shape} "
                    f"on {device} at a 16-byte aligned address"
                )
            k_mean_start = k_mean.data_ptr()
            if (
                k_mean_start < workspace_start + workspace.numel()
                and workspace_start < k_mean_start + k_mean.nbytes
            ):
                raise ValueError("k_mean overlaps the preparation workspace")
    elif basis is not None:
        if not compensated:
            raise ValueError(f"rank {rank} has no compensation channels and takes no basis")
        if qk_smoothing:
            raise ValueError("qk_smoothing cannot be combined with a caller-supplied basis")
        basis = _basis_tensors(basis, bases, shape, device)
    elif needs_stats:
        if rows is None:
            if compensated:
                rows_q = rows_k = sample_rows(shape[1], device, rank=rank)
                if kv_shape[1] != shape[1]:
                    rows_k = sample_rows(kv_shape[1], device, rank=rank)
        elif isinstance(rows, (tuple, list)):
            if len(rows) != 2:
                raise ValueError("rows must be one tensor or a pair (rows of Q, rows of K)")
            rows_q, rows_k = rows
            _check_rows("rows of Q", rows_q, shape, device, lens is not None)
            _check_rows("rows of K", rows_k, shape, device, lens is not None)
            if rows_q.dim() != rows_k.dim():
                raise ValueError(
                    "the rows of Q and of K must both be one-dimensional or both [B, m]"
                )
        else:
            _check_rows("rows", rows, shape, device, lens is not None)
            rows_q = rows_k = rows
    elif rows is not None:
        raise ValueError(f"rank {rank} has no compensation channels and takes no rows")
    map_rows = rows_q is not None and rows is None and lens is not None
    comp = Compensation(
        rank, bases, q_weight, rows_q, rows_k, map_rows, basis, grams, qk_smoothing, k_mean
    )
    if perm is not None:
        if key_tags is not None:
            raise ValueError("perm and key_tags cannot be combined")
        check_perm(perm, shape[0], kv_shape[1], device)
    else:
        if key_tags is not None:
            _check_key_tags(key_tags, kv_shape[1], device)
        perm = key_order(
            kv_shape[1],
            device,
            key_tags=key_tags,
            valid_kv_lens=None if lens is None else lens.keys,
        )
    buffers = family.prepare(q, k, v, workspace, pv, lens, comp, perm, qk)
    if compensated and basis is None:
        basis = family.basis(buffers, pv, bases)
    if basis is not None and len(basis) == 1:
        basis = basis[0]
    k_center = buffers["k_mean"] if qk_smoothing else None
    return Operands(pv, rank, shape[:3], kv_shape[1], buffers, lens, basis, qk, k_center)


def attention(
    operands: Operands,
    out: torch.Tensor,
    *,
    rescale_threshold: float | None = None,
    lse: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the attention on operands of prepare: fill and return out, contiguous BF16 [B, SQ, H, 128] on their device at
    a 256-byte aligned address. rescale_threshold: T of the online softmax, one of rescale_thresholds(pv) (None: the
    first): the anchor of a row moves, and its output is rescaled, when a key tile exceeds it by more than T binades.
    lse: None, or contiguous FP32 [B, SQ, H] on that device disjoint from out, filled with the log2 LSE of every
    query row (module docstring)."""
    if not isinstance(operands, Operands):
        raise ValueError("operands is not a result of prepare")
    offered = RESCALE_THRESHOLDS[operands.pv]
    if rescale_threshold is None:
        rescale_threshold = offered[0]
    elif isinstance(rescale_threshold, bool) or rescale_threshold not in offered:
        raise ValueError(
            f"rescale_threshold {rescale_threshold!r} is not offered for pv {operands.pv!r}: its thresholds are "
            f"{offered}"
        )
    device = next(iter(operands.buffers.values())).device
    _check((*operands.shape, HEAD_DIM), device, out=out)
    if lse is not None and (
        not torch.is_tensor(lse)
        or lse.dtype != torch.float32
        or tuple(lse.shape) != operands.shape
        or not lse.is_contiguous()
        or lse.device != device
    ):
        raise ValueError(
            f"lse must be a contiguous FP32 tensor of shape {list(operands.shape)} on {device}"
        )
    target.family().attention(
        operands.buffers,
        out,
        operands.seq_len_kv,
        operands.pv,
        operands.rank,
        operands.lens,
        float(rescale_threshold),
        operands.qk,
        lse,
    )
    return out
