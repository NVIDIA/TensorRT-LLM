# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash 2 draft head's tail of a multi-request draft step, fused (``MUSESPARK_OPEN_DRAFT_HEAD_TAIL``).

On a sampled draft step of ``draft_head`` / ``draft_head_sampled`` (served: rs_fast's compact-q draft method, which
calls ``head.selector_lattice`` then ``head.draft_path_sample``) the chain after the drafter's LM-head shard GEMM is

    draft_shard_topk -> MNNVL FP32 all-reduce of the key halves -> hidden_projection (cuBLAS split-K + reduce)
    -> draft_topk_merge -> TF32 einsum -> draft_path_sample (one serial CTA per request through the K positions)

With the knob it is

    hidden_projection (first; forked under the LM-head GEMM by tep8_drafter_wide_gemms__SELECTOR_FORK_MAX_ROWS when set)
    -> select + one-shot multicast publish of the keys (``head_tail.cu``) -> merge (poll + exact top-k + operands)
    -> the same einsum -> draft_path_sample's lattice form (every (position, predecessor) row at once, then
    a one-warp walk)

Every value is the served chain's bit for bit: the keys and selections are integer, the merge reproduces torch.topk's
arrangement and bitonic network and the drafter transform's canonical keys / values table, the operands are exact
products, the einsum is the same call on tensors of the same shapes and strides, and the lattice draws each row with
the shipped sampler body on the same row, parameters, seed and offset (``head_tail.cu``, ``draft_path_sample.cuh``).

``MUSESPARK_OPEN_DRAFT_HEAD_TAIL``: unset / ``0`` (default): off, nothing is installed. ``1``: the fused tail on every
step it ``takes`` (rank-uniform facts: shapes, dtypes, B x K <= ``max_rows``). ``shadow``: the served chain decides,
the fused chain runs beside it and device counters record mismatches (``SHADOW_LINE``, logged every
``SHADOW_LOG_S`` seconds and at exit). ``MUSESPARK_OPEN_DRAFT_HEAD_TAIL__MAX_REQUESTS`` (default 16): the largest B.

Install (``install``, from the drafter's load after ``draft_head_sampled``) is collective over the TP group: the key
areas are fabric memory with a multicast address.
"""

from __future__ import annotations

import atexit
import os
import threading
import time
from pathlib import Path
from typing import Optional

import torch

from tensorrt_llm.logger import logger

TOP_K = 16
CHUNK = 4096
RANK_DIM = 256
MAX_WORLD = 8
#: Rows of one call the library takes (``head_tail.cu`` ``kMaxRows``).
LIBRARY_MAX_ROWS = 448
#: Merge CTAs per row (``head_tail.cu`` ``kMergeParts``): the merge counters hold rows x this.
MERGE_PARTS = 4
#: A poll waiting longer than this traps (a peer that never published).
POLL_TIMEOUT_S = 600
LIBRARY_NAME = "musespark_open_head_tail"
SOURCE = Path(__file__).resolve().parent / "head_tail.cu"
NVCC_FLAGS = ("-O3", "-lineinfo")
KNOB = "MUSESPARK_OPEN_DRAFT_HEAD_TAIL"
KNOB_MAX_REQUESTS = "MUSESPARK_OPEN_DRAFT_HEAD_TAIL__MAX_REQUESTS"
MODES = ("off", "on", "shadow")
SHADOW_LOG_S = 60.0
SHADOW_LINE = "[musespark_open] draft_head_tail shadow"
#: Shadow counters: steps compared, lattice mismatches (ids / unary / edges), sampler mismatches (tokens / proposal).
SHADOW_WORDS = 3

_LOCK = threading.Lock()
_LOADED: Optional[str] = None


def mode_from_env(env=os.environ) -> str:
    raw = env.get(KNOB, "0").strip().lower()
    mode = {"0": "off", "": "off", "off": "off", "1": "on", "on": "on", "shadow": "shadow"}.get(raw)
    if mode is None:
        raise ValueError(f"[musespark_open] {KNOB}={raw!r}: 0 | 1 | shadow")
    return mode


def max_requests_from_env(env=os.environ) -> int:
    raw = env.get(KNOB_MAX_REQUESTS, "16").strip()
    value = int(raw)
    if not 1 <= value <= 64:
        raise ValueError(f"[musespark_open] {KNOB_MAX_REQUESTS}={raw!r}: 1..64")
    return value


def load_library() -> str:
    """Build (if needed) and load the library once per process; its path."""
    global _LOADED
    with _LOCK:
        if _LOADED is None:
            from torch.utils.cpp_extension import load

            capability = torch.cuda.get_device_capability()
            if capability != (10, 7):
                raise RuntimeError(
                    f"the draft head tail is built for sm_107a, not sm_{capability[0]}{capability[1]}"
                )
            path = load(
                name=f"{LIBRARY_NAME}_sm107a",
                sources=[str(SOURCE)],
                extra_cuda_cflags=list(NVCC_FLAGS) + ["-gencode=arch=compute_107a,code=sm_107a"],
                is_python_module=False,
                verbose=False,
            )
            _LOADED = str(path) if path else LIBRARY_NAME
        return _LOADED


def chunks_of(shard: int) -> int:
    return (shard + CHUNK - 1) // CHUNK


def area_bytes(rows: int, world: int, shard: int) -> int:
    """Bytes of one key area: one 64-bit LL element per key of every (row, rank)."""
    return rows * world * chunks_of(shard) * TOP_K * 8


class DraftHeadTail:
    """This rank's fused draft-head tail: the key areas, the epoch counters, the launches."""

    def __init__(
        self,
        mapping,
        shard: int,
        device: torch.device,
        max_rows: int,
        *,
        emulated_world: Optional[int] = None,
        timeout_s: float = POLL_TIMEOUT_S,
    ) -> None:
        """Collective over the TP group of ``mapping``.

        ``emulated_world`` (tests only, no ``mapping``): one process stands in for that many ranks on a plain
        device buffer that is both the multicast and the receive area; ``select(..., rank=r)`` publishes rank
        ``r``'s keys with that rank's own select counters.
        """
        self.shard = int(shard)
        self.max_rows = int(max_rows)
        if not 1 <= self.max_rows <= LIBRARY_MAX_ROWS:
            raise ValueError(f"draft head tail: max_rows {max_rows} not in 1..{LIBRARY_MAX_ROWS}")
        self.chunks = chunks_of(self.shard)
        self.device = device
        self.pdl = True
        self.timeout_ns = int(timeout_s * 1e9)
        self.calls = 0
        self.shadow: Optional[torch.Tensor] = None
        if emulated_world is not None:
            self.world = int(emulated_world)
            self.rank = 0
            load_library()
            size = 2 * area_bytes(self.max_rows, self.world, self.shard)
            self._area = torch.zeros(size // 4, dtype=torch.int32, device=device)
            self._mc_ptr = self._uc_ptr = int(self._area.data_ptr())
            self.select_counters = [
                torch.zeros(self.max_rows * self.chunks, dtype=torch.int32, device=device)
                for _ in range(self.world)
            ]
            self.merge_counters = torch.zeros(
                self.max_rows * MERGE_PARTS, dtype=torch.int32, device=device
            )
            self._dry()
            torch.cuda.synchronize(device)
            return
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_workspace_all_succeeded,
        )

        self.world = int(mapping.tp_size)
        self.rank = int(mapping.tp_rank)
        self._comm = _get_mnnvl_workspace_comm(mapping)
        error: Optional[BaseException] = None
        try:
            if not 1 <= self.world <= MAX_WORLD:
                raise ValueError(
                    f"the draft head tail serves up to {MAX_WORLD} ranks, not {self.world}"
                )
            load_library()
        except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement
            error = exc
        if not _mnnvl_workspace_all_succeeded(self._comm, error is None):
            raise RuntimeError(
                "[musespark_open] draft head tail: the library failed to load on at least one rank"
                f"{f' (this rank: {error!r})' if error is not None else ''}"
            ) from error
        size = 2 * area_bytes(self.max_rows, self.world, self.shard)
        try:
            self._handle = _make_mnnvl_mcast_buffer(
                self._comm, size, mapping, mapping.is_multi_node()
            )
            self._uc = self._handle.get_uc_buffer(self.rank, (size // 4,), torch.int32, 0)
            self._mc = self._handle.get_mc_buffer((size // 4,), torch.int32, 0)
            self._mc_ptr = int(self._mc.data_ptr())
            self._uc_ptr = int(self._uc.data_ptr())
            with torch.cuda.device(device):
                self._uc.zero_()
                self.select_counters = [
                    torch.zeros(self.max_rows * self.chunks, dtype=torch.int32, device=device)
                ]
                self.merge_counters = torch.zeros(
                    self.max_rows * MERGE_PARTS, dtype=torch.int32, device=device
                )
                self._dry()
                torch.cuda.synchronize(device)
        except Exception as exc:  # noqa: BLE001
            error = exc
        if not _mnnvl_workspace_all_succeeded(self._comm, error is None):
            raise RuntimeError(
                "[musespark_open] draft head tail: the workspace failed on at least one rank"
                f"{f' (this rank: {error!r})' if error is not None else ''}"
            ) from error

    def _dry(self) -> None:
        dummy = torch.empty(1, self.shard, dtype=torch.bfloat16, device=self.device)
        torch.ops.musespark_open_head_tail.select(
            dummy, self.merge_counters, 0, 0, 0, 1, None, 0, 0, self.pdl, True
        )

    @property
    def area_bytes(self) -> int:
        return area_bytes(self.max_rows, self.world, self.shard)

    def takes(
        self,
        local_logits: torch.Tensor,
        block_hidden_states: torch.Tensor,
        selector,
        allreduce=None,
    ) -> bool:
        """Whether this draft step runs on the fused tail. Rank-uniform facts only."""
        if getattr(allreduce, "takes", None) is not None:
            # wide_draft_topk's exchange selects keys itself: its steps keep their own chain.
            return False
        if local_logits.dim() != 3 or local_logits.dtype != torch.bfloat16:
            return False
        requests, positions, shard = local_logits.shape
        return (
            shard == self.shard
            and 1 <= requests * positions <= self.max_rows
            and (
                (
                    block_hidden_states.dim() == 3
                    and tuple(block_hidden_states.shape[:2]) == (requests, positions)
                )
                or (
                    block_hidden_states.dim() == 2
                    and block_hidden_states.shape[0] == requests * positions
                )
            )
            and getattr(selector, "top_k", None) == TOP_K
            and tuple(selector.predecessor_codebook.shape) == (self.world * self.shard, RANK_DIM)
            and tuple(selector.successor_codebook.shape) == (self.world * self.shard, RANK_DIM)
        )

    def select(self, local: torch.Tensor, rank: Optional[int] = None, transform=None) -> None:
        """Publish this rank's top-16 keys of every chunk of ``local`` ``[rows, shard]``."""
        if local.stride(-1) != 1 or local.stride(0) % 8 or local.data_ptr() % 16:
            local = local.contiguous()
        r = self.rank if rank is None else int(rank)
        lo, hi = (0, 0) if transform is None else transform.band
        torch.ops.musespark_open_head_tail.select(
            local,
            self.select_counters[r if len(self.select_counters) > 1 else 0],
            self._mc_ptr,
            self.area_bytes,
            r,
            self.world,
            None if transform is None else transform.canon,
            int(lo),
            int(hi),
            self.pdl,
            False,
        )

    def merge(self, gate: torch.Tensor, anchor: torch.Tensor, selector, transform=None):
        """The merge of every rank's keys: ``(ids, unary, predecessors, successors)`` as ``draft_topk_merge``.

        Launched right after this rank's ``select`` on the same stream. The kernel reads ``gate``, ``anchor``,
        the codebooks and the values table before its grid-dependency wait, so their producers must precede that
        ``select`` launch on the stream (``lattice`` issues the projection first).
        """
        requests, positions = gate.shape[0], gate.shape[1]
        device = gate.device
        ids = torch.empty((requests, positions, TOP_K), dtype=torch.int64, device=device)
        unary = torch.empty((requests, positions, TOP_K), dtype=torch.float32, device=device)
        preds = torch.empty(
            (requests, positions, TOP_K, RANK_DIM), dtype=torch.float32, device=device
        )
        succs = torch.empty_like(preds)
        anchor = anchor.reshape(-1)
        if not anchor.is_contiguous():
            anchor = anchor.contiguous()
        torch.ops.musespark_open_head_tail.merge(
            self.merge_counters,
            self._uc_ptr,
            self.area_bytes,
            self.world,
            self.shard,
            gate,
            anchor,
            selector.predecessor_codebook,
            selector.successor_codebook,
            None if transform is None else transform.values,
            ids,
            unary,
            preds,
            succs,
            self.pdl,
            self.timeout_ns,
        )
        self.calls += 1
        return ids, unary, preds, succs

    def lattice(self, local_logits, block_hidden_states, anchor_tokens, selector, *, transform):
        """``head.selector_lattice``'s ``(edges, unary, ids)`` on the fused tail."""
        requests, positions, shard = local_logits.shape
        # The built-in selector's projection call, operand for operand; first, so that the merge may read the gate
        # before its wait (with the selector fork this joins the side stream here).
        gate = selector.hidden_projection(
            block_hidden_states.to(selector.hidden_projection.weight.dtype)
        )
        gate = gate.reshape(requests, positions, gate.shape[-1])
        if gate.stride(-1) != 1:
            gate = gate.contiguous()
        self.select(local_logits.reshape(requests * positions, shard), transform=transform)
        ids, unary, predecessors, successors = self.merge(
            gate, anchor_tokens, selector, transform=transform
        )
        # dflash2_score_edges' einsum on tensors of its shapes and strides: the same kernel.
        edges = torch.einsum("blpr,blcr->blpc", predecessors, successors)
        return edges, unary, ids

    # ---- shadow ----
    def shadow_compare(self, slot: int, *pairs) -> None:
        """Count one comparison: ``shadow[slot] += any(a != b bitwise)`` over the pairs (in-graph ops)."""
        bad = None
        for a, b in pairs:
            if a.dtype.is_floating_point:
                a, b = a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)
            diff = (a != b).any()
            bad = diff if bad is None else (bad | diff)
        self.shadow[slot] += bad.to(torch.int64)
        if slot == 1:
            self.shadow[0] += 1

    def shadow_read(self) -> list:
        from tensorrt_llm._utils import prefer_pinned

        host = torch.empty(SHADOW_WORDS, dtype=torch.int64, pin_memory=prefer_pinned())
        stream = torch.cuda.Stream(self.device)
        with torch.cuda.stream(stream):
            host.copy_(self.shadow, non_blocking=True)
        stream.synchronize()
        return host.tolist()


def _shadow_logger(tail: DraftHeadTail) -> None:
    def report():
        try:
            steps, lattice_bad, sample_bad = tail.shadow_read()
            logger.warning(
                f"{SHADOW_LINE}: steps {steps} lattice_mismatch {lattice_bad} sample_mismatch {sample_bad} "
                f"(rank {tail.rank})"
            )
        except Exception as exc:  # noqa: BLE001 - diagnostics only
            logger.warning(f"{SHADOW_LINE}: read failed ({exc!r})")

    def loop():
        while True:
            time.sleep(SHADOW_LOG_S)
            report()

    threading.Thread(target=loop, name="draft_head_tail_shadow", daemon=True).start()
    atexit.register(report)


def install(llm, mode: Optional[str] = None) -> bool:
    """Put ``llm``'s sampled (and greedy) draft-head lattice on the fused tail; return True when installed.

    Needs ``draft_head`` installed (and ``draft_head_sampled`` for the sampler stage). Collective over the TP
    group. ``mode`` defaults to ``MUSESPARK_OPEN_DRAFT_HEAD_TAIL``.
    """
    from . import head as _head

    mode = mode_from_env() if mode is None else mode
    if mode not in MODES:
        raise ValueError(f"[musespark_open] draft head tail: mode {mode!r} not in {MODES}")
    if mode == "off":
        return False
    worker = getattr(llm, "spec_worker", None)
    draft_model = getattr(llm, "draft_model", None)
    if not _head.installed(llm) or draft_model is None:
        raise ValueError(
            f"[musespark_open] {KNOB}={mode} needs the draft head (draft_head) installed"
        )
    selector = draft_model.candidate_selector
    shard = int(draft_model.lm_head.out_features)
    positions = int(getattr(worker, "max_draft_len", 7) or 7)
    rows = max_requests_from_env() * positions
    tail = DraftHeadTail(worker.mapping, shard, selector.predecessor_codebook.device, rows)
    if mode == "shadow":
        tail.shadow = torch.zeros(SHADOW_WORDS, dtype=torch.int64, device=tail.device)
        _shadow_logger(tail)
    _head._HEAD_TAIL = tail
    _head._HEAD_TAIL_SHADOW = mode == "shadow"
    _head.draft_path_sample.force_lattice = mode == "on"
    _head.draft_path_sample.shadow_tail = tail if mode == "shadow" else None
    logger.info(
        f"[musespark_open] draft_head_tail ({KNOB}={mode}): fused select / publish + merge + lattice path sample on "
        f"steps of up to {rows} draft rows (shard {shard}, tp {tail.world}, area {tail.area_bytes} B x 2, "
        f"library {load_library()})"
    )
    return True
