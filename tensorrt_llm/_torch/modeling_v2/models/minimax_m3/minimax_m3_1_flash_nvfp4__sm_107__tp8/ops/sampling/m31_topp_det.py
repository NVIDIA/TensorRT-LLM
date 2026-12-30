# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TOPP_DET: the spec sampler's top-p renorm as one persistent C++ launch, exact vs FlashInfer's deterministic
``top_p_renorm_probs`` (``mv2_minimax_m3::minimax_m31_topp_renorm_det``, kernels/minimaxM31/toppRenormDetSm103.cu).

TOPP_DET v3 (``mv2_minimax_m3::minimax_m31_topp_renorm_det_v3``, kernels/minimaxM31/toppRenormDetV3Sm103.cu) is the same
renorm, bitwise v1.2's output, with the redundant per-CTA selection and a programmatic dependent launch. It is taken
when it is built unless
``TRTLLM_M31_DISABLE_TOPPDET_V3`` is set; v1.2 otherwise. ``TRTLLM_M31_DISABLE_TOPPDET_T3`` keeps v3 on its global
radix passes (no candidate list).

V4K8 (a library whose op takes ``list_path`` / ``wide_hist``, default on): the one-sync list path (pass 0 lists the
elements >= 2^-12; when the selected bucket lies at or above that edge every CTA finishes the selection, FlashInfer's
chain sums and the write from the list after one barrier) and 8 privatized pass histograms, both bitwise the same
output; ``TRTLLM_M31_DISABLE_TOPPDET_V4`` / ``TRTLLM_M31_DISABLE_TOPPDET_K8`` turn them off.

The target installs ``top_p_renorm_det`` as the sampler's top-p renorm override
(``sampler/ops/flashinfer.set_top_p_renorm_override``); it returns None, and the sampler keeps the stock FlashInfer
call, whenever the op is not built or the input is outside the kernel's contract.

Workspace: one zero-initialized byte buffer per device, ``MAX_ROWS`` rows of
``minimax_m31_topp_renorm_det_ws_bytes()``, kept for the life of the process (CUDA graphs captured with it keep its
address). The kernel leaves it ready for the next launch, so it is zeroed once. ``prebuild`` allocates it outside any
CUDA-graph capture (the target calls it from ``cache_derived_state``, before the executor's warmup and captures); a
call that finds no workspace allocates one when the stream is not capturing, and inside a capture returns None
(stock FlashInfer for that call) rather than allocating from the graph's private pool.
"""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm.logger import logger

from ...m31_switches import m31_disabled

# The largest CTA count per row (the persistent grid is rows x ctas_per_row 1024-thread CTAs, all co-resident).
MAX_CTAS_PER_ROW = 16

# TOPP_V6: on sm_107 the v3 renorm sums each chain straight from global memory (the same adds in the same order). Kill
# switch TRTLLM_M31_DISABLE_TOPP_V6=1 (the staged loop on every device), passed as the op's chain_prefetch argument.
TOPP_V6 = not m31_disabled("TOPP_V6")

# The rows the workspace holds and the override takes: one request at draft length 7 (the draft's 7 rows and the
# verify's 8). Larger calls keep the stock kernel.
MAX_ROWS = 8

# The op when it is built, decided once per process.
_STATE: dict = {}
# Per device index: the persistent workspace and the SM count.
_WORKSPACES: dict = {}
_SMS: dict = {}
# FOLD_F1: the (dst, slot_ids, k) the draft-block sampler armed for the next renorm (one-shot), and the last renorm's
# record of the rows it also wrote there (one-shot, read by the sampler's store).
_ROW_STORE: list = [None]
_ROWS_STORED: list = [None]
_ROW_STORE_LOGGED: set = set()


def arm_row_store(dst: torch.Tensor, slot_ids: torch.Tensor, k: int) -> None:
    """The next renorm of ``slot_ids.numel() * k`` rows also writes output row r to dst[slot_ids[r // k], r % k, :d]
    when its layout fits (``mv2_minimax_m3::minimax_m31_topp_renorm_det_v3_rows``)."""
    _ROW_STORE[0] = (dst, slot_ids, int(k))
    _ROWS_STORED[0] = None


def disarm_row_store() -> None:
    """Drops an unused arm and an unread record (the sampler's block is over)."""
    _ROW_STORE[0] = None
    _ROWS_STORED[0] = None


def rows_stored(dst: torch.Tensor, slot_ids: torch.Tensor, probs: torch.Tensor) -> bool:
    """Whether the last renorm's output is ``probs`` [n, k, d] and that launch also wrote it to dst[slot_ids, :k, :d]
    (one-shot)."""
    stored, _ROWS_STORED[0] = _ROWS_STORED[0], None
    return stored is not None and stored == _row_store_key(dst, slot_ids, probs)


def _row_store_key(dst, slot_ids, probs) -> tuple:
    return (
        probs.data_ptr(),
        tuple(probs.shape),
        dst.data_ptr(),
        tuple(dst.stride()),
        slot_ids.data_ptr(),
        slot_ids.numel(),
    )


def _row_store_fits(store, probs: torch.Tensor) -> bool:
    """The rows op's layout contract for (dst, slot_ids, k) and fp32 probs [rows, d]."""
    dst, slot_ids, k = store
    rows, d = probs.shape
    return (
        isinstance(dst, torch.Tensor)
        and isinstance(slot_ids, torch.Tensor)
        and k >= 1
        and rows % k == 0
        and dst.is_cuda
        and dst.dtype == torch.float32
        and dst.dim() == 3
        and dst.stride(2) == 1
        and dst.shape[1] >= k
        and dst.shape[2] >= d
        and dst.stride(0) % 4 == 0
        and dst.stride(1) % 4 == 0
        and dst.data_ptr() % 16 == 0
        and dst.device == probs.device
        and slot_ids.is_cuda
        and slot_ids.dtype == torch.int64
        and slot_ids.dim() == 1
        and slot_ids.is_contiguous()
        and slot_ids.numel() * k == rows
        and slot_ids.device == probs.device
    )


def _load_op(name: str):
    """``torch.ops.trtllm.<name>`` when this build carries it, else None."""
    return getattr(family_ops(), name, None)


def topp_det_op():
    """The renorm op this process uses, decided once: ``mv2_minimax_m3::minimax_m31_topp_renorm_det_v3`` when it is
    built and TOPPDET_V3 is not disabled, else ``mv2_minimax_m3::minimax_m31_topp_renorm_det`` when built, else None."""
    if "op" not in _STATE:
        op, ws, v3 = None, 0, False
        if not m31_disabled("TOPPDET_V3"):
            op = _load_op("minimax_m31_topp_renorm_det_v3")
            if op is not None:
                v3 = True
                ws = int(family_ops().minimax_m31_topp_renorm_det_v3_ws_bytes())
                logger.info("[M3.1] TOPP_DET v3 private op engaged (in-tree)")
        if op is None:
            op = _load_op("minimax_m31_topp_renorm_det")
            ws = int(family_ops().minimax_m31_topp_renorm_det_ws_bytes()) if op is not None else 0
        _STATE["op"], _STATE["ws_bytes"], _STATE["v3"] = op, ws, v3
        # v3's candidate-list radix passes (bitwise the same output) unless TOPPDET_T3 is disabled.
        _STATE["cand_list"] = v3 and not m31_disabled("TOPPDET_T3")
        # V4K8 (a library whose schema carries list_path / wide_hist): the one-sync list path and 8 privatized pass
        # histograms, both bitwise the same output, unless TOPPDET_V4 / TOPPDET_K8 is disabled.
        v4k8 = v3 and "list_path" in str(op.default._schema)
        _STATE["v4k8"] = v4k8
        _STATE["list_path"] = v4k8 and not m31_disabled("TOPPDET_V4")
        _STATE["wide_hist"] = v4k8 and not m31_disabled("TOPPDET_K8")
        if v3:
            logger.info(
                "[M3.1] TOPP_DET v3 T3 candidate-list fused passes: "
                f"{'on' if _STATE['cand_list'] else 'off'} (cap 4096)"
            )
            logger.info(
                f"[M3.1] TOPP_DET V4K8: list path {'on' if _STATE['list_path'] else 'off'}, "
                f"8 pass histograms {'on' if _STATE['wide_hist'] else 'off'}"
                f"{'' if v4k8 else ' (library without V4K8)'}"
            )
    return _STATE["op"]


def is_v3() -> bool:
    """Whether the engaged op is TOPP_DET v3."""
    topp_det_op()
    return _STATE["v3"]


def ws_bytes_per_row() -> int:
    """Workspace bytes per row (0 when the op is not built)."""
    topp_det_op()
    return _STATE["ws_bytes"]


def sm_count(device: torch.device) -> int:
    """The device's SM count, cached per device."""
    idx = torch.device(device).index
    idx = torch.cuda.current_device() if idx is None else idx
    if idx not in _SMS:
        _SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _SMS[idx]


def ctas_per_row(rows: int, sms: int) -> int:
    """The largest power of two <= MAX_CTAS_PER_ROW with ctas x rows <= sms (1 past that: one CTA per row needs no
    co-residency)."""
    g = MAX_CTAS_PER_ROW
    while g > 1 and g * rows > sms:
        g //= 2
    return g


def prebuild(device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
    """Allocate (once) the device's zeroed workspace for MAX_ROWS rows; must run outside a CUDA-graph capture.
    Returns it, or None when the op is not built or the stream is capturing."""
    if topp_det_op() is None:
        return None
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    if dev.index not in _WORKSPACES:
        if torch.cuda.is_current_stream_capturing():
            return None
        _WORKSPACES[dev.index] = torch.zeros(
            MAX_ROWS * ws_bytes_per_row(), dtype=torch.uint8, device=dev
        )
    return _WORKSPACES[dev.index]


class M31ToppDet(OpWrapper):
    """FlashInfer's ``top_p_renorm_probs(probs, top_p, is_deterministic=True)`` of fp32 probs [rows, d] with fp32
    per-row top_p [rows], bit for bit on every row with top_p < 1, in ONE launch of rows x ctas_per_row CTAs
    (FlashInfer's: five launches, apply on one CTA per row, slow on high-entropy rows). Rows with top_p >= 1 keep every
    element (FlashInfer drops tail buckets there in ~43% of rows, in both of its modes); their output is
    ``ftz(ftz(p) * norm)``. ``workspace`` is the persistent zeroed buffer of ``prebuild``. ``__call__`` returns None
    (the caller keeps the stock call) for a non-fp32, non-contiguous or misaligned input, a width not divisible by 4,
    a top_p that is not a contiguous fp32 [rows] tensor on probs' device, more rows than the workspace holds, or when
    the op is not built."""

    ARCHS = frozenset({Arch.SM_107})

    # The one-request calls at draft length 7 (8 row classes x 4 top_p modes), bitwise FlashInfer's deterministic
    # renorm.
    CELLS: tuple[Cell, ...] = (
        Cell(why="the K7 draft's 7 rows at c1 (vocab 200064)", spec=dict(rows=7, d=200064)),
        Cell(why="the K7 verify's 8 rows at c1 (vocab 200064)", spec=dict(rows=8, d=200064)),
        Cell(why="one row (the smallest grid, 16 CTAs)", spec=dict(rows=1, d=200064)),
    )

    note = """
    Exact by construction: the det histograms are integer (any aggregation order is FlashInfer's), the per-pass
    selection is FlashInfer's last-block code on them, and the kept sum is FlashInfer's 1024 per-thread chains into
    the same cub BlockReduce. Built with --use_fast_math, as FlashInfer's JIT builds it.
    """

    def __call__(
        self,
        probs: torch.Tensor,
        top_p: torch.Tensor,
        workspace: Optional[torch.Tensor],
        ctas_per_row: int,
        row_store: Optional[tuple] = None,
    ) -> Optional[torch.Tensor]:
        if (
            not isinstance(top_p, torch.Tensor)
            or workspace is None
            or not probs.is_cuda
            or probs.dtype != torch.float32
            or probs.dim() != 2
            or not probs.is_contiguous()
            or probs.shape[0] < 1
            or probs.shape[1] % 4 != 0
            or probs.data_ptr() % 16 != 0
            or top_p.dtype != torch.float32
            or top_p.dim() != 1
            or top_p.shape[0] != probs.shape[0]
            or not top_p.is_contiguous()
            or top_p.device != probs.device
            or workspace.device != probs.device
            or ctas_per_row < 1
            or 1024 % ctas_per_row != 0
        ):
            return None
        op = topp_det_op()
        if (
            op is None
            or workspace.numel() * workspace.element_size() < probs.shape[0] * ws_bytes_per_row()
        ):
            return None
        out = torch.empty_like(probs)
        rows_op = _load_op("minimax_m31_topp_renorm_det_v3_rows") if row_store is not None else None
        if rows_op is not None and _STATE["v4k8"] and _row_store_fits(row_store, probs):
            dst, slot_ids, k = row_store
            rows_op(
                probs,
                top_p,
                workspace,
                out,
                int(ctas_per_row),
                True,
                _STATE["cand_list"],
                _STATE["list_path"],
                _STATE["wide_hist"],
                dst,
                slot_ids,
                k,
                chain_prefetch=TOPP_V6,
            )
            stored = out.view(slot_ids.numel(), k, probs.shape[1])
            _ROWS_STORED[0] = _row_store_key(dst, slot_ids, stored)
            if (probs.shape[0], k) not in _ROW_STORE_LOGGED:
                _ROW_STORE_LOGGED.add((probs.shape[0], k))
                logger.info(
                    f"[M3.1 sm_107 tp8] FOLD_F1 taken: the renorm stores its {probs.shape[0]} rows into "
                    "their slot rows"
                )
            return out
        if is_v3():
            if _STATE["v4k8"]:
                op(
                    probs,
                    top_p,
                    workspace,
                    out,
                    int(ctas_per_row),
                    True,
                    _STATE["cand_list"],
                    _STATE["list_path"],
                    _STATE["wide_hist"],
                    chain_prefetch=TOPP_V6,
                )
            else:
                op(
                    probs,
                    top_p,
                    workspace,
                    out,
                    int(ctas_per_row),
                    True,
                    _STATE["cand_list"],
                    chain_prefetch=TOPP_V6,
                )
        else:
            op(probs, top_p, workspace, out, int(ctas_per_row))
        return out

    def reference(self, probs, top_p, workspace=None, ctas_per_row=None) -> torch.Tensor:
        """FlashInfer's deterministic renorm (rows with top_p < 1; workspace and ctas_per_row are ignored)."""
        import flashinfer.sampling

        return flashinfer.sampling.top_p_renorm_probs(probs, top_p, is_deterministic=True)

    def is_valid(
        self, probs, top_p, workspace=None, ctas_per_row=None, row_store=None, **kwargs
    ) -> None:
        assert probs.dtype == torch.float32 and probs.dim() == 2, "probs: fp32 [rows, d]"


m31_topp_det = M31ToppDet()


def top_p_renorm_det(probs: torch.Tensor, top_p: torch.Tensor) -> Optional[torch.Tensor]:
    """The sampler's top-p renorm override: the det renorm of probs [rows, d] at per-row top_p, or None (the sampler
    runs stock FlashInfer) when the op is not built, rows exceed MAX_ROWS, no workspace can be had (first use inside
    a capture) or the input is outside the contract. A row store armed for this call (``arm_row_store``) is consumed
    either way."""
    store, _ROW_STORE[0] = _ROW_STORE[0], None
    if not isinstance(top_p, torch.Tensor) or not probs.is_cuda or probs.dim() != 2:
        return None
    rows = probs.shape[0]
    if rows < 1 or rows > MAX_ROWS or topp_det_op() is None:
        return None
    workspace = prebuild(probs.device)
    if workspace is None:
        return None
    return m31_topp_det(
        probs, top_p, workspace, ctas_per_row(rows, sm_count(probs.device)), row_store=store
    )
