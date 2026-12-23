# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The work between two decode CUDA graphs as at most two launches.

The model declares both launches to the executor as its ``runtime_hooks``
(``make_runtime_hooks``; contract in ``tensorrt_llm/_torch/pyexecutor/runtime_hooks.py``).
Between two decode graphs the built-in executor issues, per step, 13 pinned
host-to-device copies, a pageable one, 12 index / copy kernels, 2 ``mul_`` and a
``sub`` that zero and fill the overlap-scheduler offsets,
``copyBatchBlockOffsetsToDeviceKernel`` (which reads the whole
``max_blocks_per_seq`` row of every pool from pinned memory with one CTA), 4
``index_copy_`` into the sampler store and 3 device-to-host copies of it: about
39 stream operations.

Prepare (``StepInputStaging``, which opens the model's step-input stager on
each step it accepts): while the executor prepares a steady decode step
(graph replay, generation rows only, every row carrying the previous step's
device tensors), the host-to-device
writes and the device-side gathers of the built-in prepare are recorded as
descriptors (``ops/runtime/step_commit.py``) and issued as one launch right
after the prepare. The recorded values are the built-in prepare's own: its
Python runs unchanged and only the device writes are rerouted. The block-offset
copy covers the columns a kernel can read, ``ceil(capacity / tokens_per_block) +
1`` per row, instead of the whole row. When the recorded writes cover the
replay's ``input_ids`` / ``position_ids`` prefix, the same launch also writes the
graph's static input buffers and the replay skips its two device-to-device
copies.

Sample (``SampleStoreWriter``, the model's sampler store writer): the sampler
store's four ``index_copy_`` and the three device-to-host snapshots become one
launch that writes the store rows and the pinned host snapshots directly.

Three levers of the plan (``make_runtime_hooks`` reads ``model._plan``) change where and
how much of this runs:

* ``step_loop_on_execution_stream`` declares
  ``RuntimeHooks.step_loop_on_execution_stream``: the executor's overlap loop
  then issues the sample launch and the next prepare launch on the execution
  stream, right behind the decode graph, instead of on its thread's stream
  behind two cross-stream waits per step.
* ``incremental_block_offsets`` makes the prepare launch copy
  only the block-table columns whose host page index changed since its last
  copy of that row (``_BlockOffsetsMemo``, which states when the memo is
  trusted); the readable columns hold the same words as with the full copy.
  A manager with attention-op pool groups (a paged drafter context: the target and the
  drafter in one ``KVCacheManagerV2``) is staged too, one table per group, as the
  manager's own copy writes it (upstream #21789). Its parameter ``POOL_GROUPS`` is an
  accepted alias with no effect (kept for existing environment files).
* ``pool_group_tail_marks`` (opt-in) bounds the copy of a KV cache manager with
  attention-op pool groups past the readable columns: each row of those tables must hold
  ``BAD_PAGE_INDEX`` there, and the copy fills only the columns a row may not already
  hold as that word (``_BlockTailMarks``) instead of every column to the row's end on
  every step. The device table holds the same words either way.

``step_loop_inline_commits`` (on top of both) changes how the launches are issued, with the
same words written:

* A launch whose descriptors fit a kernel parameter block carries its table
  there (``step_commit.StepStaging``'s ``inline_commit``).
* ``RuntimeHooks.overlap_offsets_applier``: in captured decode graphs the
  overlap scheduler's two offset adds run as one launch that releases its
  programmatic dependent at entry (``ops/runtime/overlap_offsets.py``).

Steps that do not qualify -- prefill or mixed batches, eager steps, graph
capture, dummies, any configuration outside the one ``StepInputStaging.ineligible``
accepts -- run the built-in code untouched. Within a qualifying step, a write
the stager cannot record (unsupported layout, or a staging block without room
for it; see ``StepStaging.room``) is given back to its caller after the writes
recorded so far are launched, and so is every later write of that step, so the
rest of the built-in prepare runs in its original order.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from typing import Any, Optional

import numpy as np
import torch

from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from .kernels.rs_sampler import rs as _rs
from .ops.runtime import overlap_offsets as _ia
from .ops.runtime import step_commit as _sc

#: Store slot count (one per request: the sampler's ``max_batch_size``) above
#: which the sample-store launch declines. A step records 3 descriptors per
#: slot (the host snapshot) and 4 per sampled slot, at most 3,584 here, well
#: within ``step_commit.MAX_DESCRIPTORS``; a step the staging block cannot
#: hold yet declines and the block grows.
_MAX_STORE_SLOTS = 512
#: Pinned host snapshot sets kept in rotation; a set is reused after this many steps.
_HOST_RING = 4
#: Staged prepares between two debug lines of the counters.
_COUNTS_EVERY = 2000

#: Bytes of one element of the sampler store (int32).
_INT32_BYTES = 4

_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)

#: Changed-column runs per block-table row recorded as separate descriptors; a row with
#: more runs is re-copied as one span from its first to its last changed column.
_MAX_BLOCK_RUNS = 4
#: ``BAD_PAGE_INDEX`` of ``tensorrt_llm.runtime.kv_cache_manager_v2``: a host page index
#: with no page, which the attention-op tables keep as their bad-page word.
BAD_PAGE = -1
#: MUSESPARK_OPEN_PDLC_STAGE_SLOT_IDS=1 (default off): the step-input window takes the speculative metadata's
#: slot-id table upload (``SpecMetadata._upload_batch_slot_ids``, 8 B per request) into its own launch whether or
#: not the fused rejection sampler is installed: the same bytes into the same buffer, written before the graph
#: replay on the same stream, instead of a separate pinned H2D copy. Unset = the default behaviour.
PDLC_STAGE_SLOT_IDS = os.environ.get("MUSESPARK_OPEN_PDLC_STAGE_SLOT_IDS", "") == "1"
#: The knob of ``incremental_block_offsets``'s ``POOL_GROUPS`` (the log lines name it).
POOL_GROUPS_KNOB = "MUSESPARK_OPEN_LEVER_INCREMENTAL_BLOCK_OFFSETS__POOL_GROUPS"

#: The reasons ``StepInputStaging.ineligible`` gives for every step of a configuration, not
#: for one step: under ``incremental_block_offsets`` each is reported as a decline of it.
CONFIG_DECLINES = frozenset(
    {
        "attention metadata type",
        "draft KV cache manager",
        "guided decoding",
        "mrope",
        "attention DP",
        "overlap scheduler off",
        "beam search",
        "helix",
        "pipeline parallelism",
    }
)
#: The block-offset copy's own declines that hold for a configuration, reported likewise.
BLOCK_DECLINES = frozenset({"block offsets: layout or manager mode", "block offsets: cross KV"})


def _addr(t: torch.Tensor, element_offset: int = 0) -> int:
    return t.data_ptr() + element_offset * t.element_size()


class _BlockOffsetsMemo:
    """The host page indices the staged block-offset copies last wrote, per device row.

    A ``BLOCKS`` descriptor writes ``K[i] = f(page[i])`` and ``V[i] = f(page[i]) +
    kv_offset`` into the device block table from the host page-index row, a pure
    function of the page index, the table's scale and its offset. So when a device
    row ``(table, seq)`` last received ``f`` of the host row ``row`` over columns
    ``[0, n)`` with the same scale and offset, and nothing else has written the
    device table since, re-copying a column whose page index is unchanged writes
    the word already there; ``changed_runs`` lists the others.

    Ownership. The device table ``dst`` has two writers: this stager's launches
    and the KV cache manager's own copy, which ``TrtllmAttentionMetadata.prepare``
    issues when no window records the write. The decoder runner opens a window
    (``StepInputStaging.begin_if_eligible``) right before its only
    ``_prepare_inputs`` call, so every native copy happens in a step the
    stager saw: one it found ineligible, or a window that declined the copy or
    was discarded. Each of those calls ``forget``. The memo is also reset when
    the manager, the attention metadata object or the table's storage (pointer
    and shape) is not the one of its last recording. The host row is read by
    the launch from pinned memory after the host recorded it; the executor waits
    for the step's prepare event before it changes the host page table again
    (``_wait_for_decoder_input_copy``), so the values compared here are the
    values the launch reads.
    """

    def __init__(self):
        self._scope: Optional[tuple] = None
        #: Per device row (table, seq): the page indices of columns [0, width) the recorded
        #: copies wrote (``_pages``), that width (``_width``; -1: nothing recorded) and the row's
        #: (host row, scale, kv_offset) (``_keys``). Arrays, so ``table_runs`` compares all of a
        #: step's rows at once; they grow to the largest (tables, seqs, columns) seen.
        self._pages = np.zeros((0, 0, 0), dtype=np.int32)
        self._width = np.zeros((0, 0), dtype=np.int64)
        self._keys = np.zeros((0, 0, 3), dtype=np.int64)

    def _clear(self) -> None:
        self._width[...] = -1

    def _reserve(self, tables: int, seqs: int, cols: int) -> None:
        """Grow the arrays to hold (tables, seqs) rows of ``cols`` columns, keeping their content."""
        t0, s0, c0 = self._pages.shape
        if tables <= t0 and seqs <= s0 and cols <= c0:
            return
        t1, s1, c1 = max(tables, t0), max(seqs, s0), max(cols, c0)
        pages = np.zeros((t1, s1, c1), dtype=np.int32)
        width = np.full((t1, s1), -1, dtype=np.int64)
        keys = np.zeros((t1, s1, 3), dtype=np.int64)
        pages[:t0, :s0, :c0] = self._pages
        width[:t0, :s0] = self._width
        keys[:t0, :s0] = self._keys
        self._pages, self._width, self._keys = pages, width, keys

    def forget(self) -> None:
        """Drop everything: the next recording copies every readable column."""
        self._scope = None
        self._clear()

    def open(self, manager: Any, dst: torch.Tensor, attn_metadata: Any) -> None:
        """Start a recording for ``dst``; resets the memo unless it last recorded this very table."""
        scope = (manager, attn_metadata, dst.data_ptr(), tuple(dst.shape))
        last = self._scope
        if (
            last is None
            or last[0] is not manager
            or last[1] is not attn_metadata
            or last[2:] != scope[2:]
        ):
            self._clear()
        self._scope = scope

    def width(self, table: int, seq: int) -> Optional[int]:
        """Columns of device row ``(table, seq)`` the recorded copies wrote, or None if unknown.

        Past them the row holds the words its writer left there: the bad-page word for an
        attention-op table, whose copy clears what its previous width covered.
        """
        if table >= self._width.shape[0] or seq >= self._width.shape[1]:
            return None
        width = int(self._width[table, seq])
        return None if width < 0 else width

    def changed_runs(
        self, table: int, seq: int, row: int, scale: int, kv_offset: int, pages: np.ndarray
    ) -> list[tuple[int, int]]:
        """Column runs ``[lo, hi)`` of ``pages`` (this step's first ``n`` page indices) to copy.

        Remembers ``pages`` as what the device row holds once the recorded copies have run.
        """
        n = pages.shape[0]
        self._reserve(table + 1, seq + 1, n)
        width = int(self._width[table, seq])
        if width < 0 or tuple(int(v) for v in self._keys[table, seq]) != (row, scale, kv_offset):
            runs = [(0, n)] if n else []
        else:
            m = min(width, n)
            runs = _runs_of(np.flatnonzero(pages[:m] != self._pages[table, seq, :m]), m, n)
        self._pages[table, seq, :n] = pages
        self._width[table, seq] = n
        self._keys[table, seq] = (row, scale, kv_offset)
        return runs

    def table_runs(
        self, keys: np.ndarray, pages: np.ndarray
    ) -> tuple[np.ndarray, list[list[list[tuple[int, int]]]]]:
        """``width`` and ``changed_runs`` of every (table, seq) row of one step at once.

        Args:
            keys: int64 ``[tables, seqs, 3]``, each row's (host row, scale, kv_offset).
            pages: int32 ``[tables, seqs, n]``, each row's first ``n`` host page indices.

        Returns:
            ``(widths, runs)``: int64 ``[tables, seqs]`` widths before this step (-1: none, as
            ``width``'s None) and ``runs[table][seq]``, ``changed_runs``' list for the row; the
            same values as calling ``width`` then ``changed_runs`` row by row, which this
            replaces: the rows are compared in one array operation and only the rows that
            changed build runs. Remembers ``pages`` as ``changed_runs`` does.
        """
        tables, seqs, n = pages.shape
        self._reserve(tables, seqs, n)
        widths = self._width[:tables, :seqs].copy()
        known = (widths >= 0) & (self._keys[:tables, :seqs] == keys).all(axis=-1)
        m = np.minimum(widths, n)
        diff = (pages != self._pages[:tables, :seqs, :n]) & (np.arange(n) < m[..., None])
        touched = ~known | diff.any(axis=-1) | (n > m)
        runs: list[list[list[tuple[int, int]]]] = [[[] for _ in range(seqs)] for _ in range(tables)]
        for t, q in zip(*np.nonzero(touched)):
            t, q = int(t), int(q)
            if not known[t, q]:
                runs[t][q] = [(0, n)] if n else []
            else:
                runs[t][q] = _runs_of(np.flatnonzero(diff[t, q]), int(m[t, q]), n)
        self._pages[:tables, :seqs, :n] = pages
        self._width[:tables, :seqs] = n
        self._keys[:tables, :seqs] = keys
        return widths, runs


def _runs_of(diff: np.ndarray, m: int, n: int) -> list[tuple[int, int]]:
    """``changed_runs``' runs of a known row: the changed columns ``diff`` below ``m`` as runs,
    ``[m, n)`` appended (or merged into a run ending at ``m``) when the row grew, one span past
    ``_MAX_BLOCK_RUNS`` runs."""
    runs = []
    if diff.size:
        cuts = np.flatnonzero(np.diff(diff) > 1)
        starts = np.concatenate(([diff[0]], diff[cuts + 1]))
        ends = np.concatenate((diff[cuts], [diff[-1]])) + 1
        runs = [(int(a), int(b)) for a, b in zip(starts, ends)]
    if n > m:
        if runs and runs[-1][1] == m:
            runs[-1] = (runs[-1][0], n)
        else:
            runs.append((m, n))
    if len(runs) > _MAX_BLOCK_RUNS:
        runs = [(runs[0][0], runs[-1][1])]
    return runs


class _BlockTailMarks:
    """Per row of a pool-group device block table: the first column from which the row holds
    ``BAD_PAGE_INDEX`` through its last column (``pool_group_tail_marks``).

    The pool-group copy writes a row's readable columns ``[0, cols)`` from the host row and
    must leave ``BAD_PAGE_INDEX`` in the others, as the manager's own copy does. A row whose
    columns from ``m`` on already hold that word needs only ``[cols, m)`` filled, and nothing
    when ``m <= cols``; once the copy has run the row holds the word from ``cols`` on. A row
    without a mark (a table first seen, or after ``forget``) is filled from ``cols`` to its
    end. So the steady-state fill is the drop of the batch's readable width, not the row
    width, and the launch's grid keeps the width of its longest readable copy.

    Ownership is ``_BlockOffsetsMemo``'s: the device table's writers are this stager's
    launches and the KV cache manager's own copy, every native copy happens in a step the
    stager saw, and each of those calls ``forget``. The marks describe device words, so they
    are kept per table storage (data pointer and shape; the entry holds the tensor, so its
    storage is not reused while marked), and marking a table drops the marks of every other
    table whose words overlap it: attention metadata of different batch sizes may take their
    tables from one buffer.
    """

    def __init__(self, max_tables: int = 16):
        self._max_tables = max_tables
        #: (data pointer, shape) -> (table, first byte, end byte, int64 marks [tables, rows]),
        #: least recently marked first.
        self._tables: dict[tuple[int, tuple], tuple[Any, int, int, np.ndarray]] = {}

    def forget(self) -> None:
        """Drop every mark: the next copy of each row fills every column past the readable ones."""
        self._tables.clear()

    def marks(self, dst: Any) -> np.ndarray:
        """The marks of ``dst`` ``[tables, rows, 2, columns]``, the row width where none is known.

        The returned int64 ``[tables, rows]`` array is the stored one: the caller writes the
        marks of the rows it records.
        """
        shape = tuple(dst.shape)
        key = (dst.data_ptr(), shape)
        entry = self._tables.pop(key, None)
        if entry is None:
            lo = dst.data_ptr()
            hi = lo + math.prod(shape) * dst.element_size()
            for other in [k for k, (_, a, b, _) in self._tables.items() if a < hi and lo < b]:
                del self._tables[other]
            entry = (dst, lo, hi, np.full(shape[:2], shape[3], dtype=np.int64))
        self._tables[key] = entry
        while len(self._tables) > self._max_tables:
            del self._tables[next(iter(self._tables))]
        return entry[3]


class _PrepareStager:
    """One step's window, the model's ``StepInputStager``: records the prepare-phase device
    writes (see the module docstring).

    Sets itself as ``step_input_stager`` on the runner, the attention metadata
    and the speculative metadata it is given for as long as the window is open,
    so the executor's call sites route their writes to it. After its first
    decline it declines every later write, so the rest of the prepare runs
    natively, in its original order.
    """

    def __init__(
        self,
        staging: _sc.StepStaging,
        counts: Counter,
        runner: Any,
        attn_metadata: Any,
        spec_metadata: Any,
        blocks_memo: Optional[_BlockOffsetsMemo] = None,
        plan: Any = None,
        stages_batch_slot_ids: bool = False,
        tail_marks: Optional[_BlockTailMarks] = None,
    ):
        self.staging = staging
        #: When set (``pool_group_tail_marks``), a pool-group copy without the changed-column
        #: memo fills only the columns past the readable ones that its rows may not already
        #: hold as ``BAD_PAGE_INDEX``; without it every column past the readable ones.
        self.tail_marks = tail_marks
        #: Whether ``copy`` takes the slot-id table upload (``StepInputStager``): with the
        #: ``rejection_sampler`` fast path installed (``rs.installed``).
        self.stages_batch_slot_ids = stages_batch_slot_ids
        self.counts = counts
        #: When set, ``block_offsets`` re-copies only the changed columns (``_BlockOffsetsMemo``).
        self.blocks_memo = blocks_memo
        #: The plan the configuration-level block-copy declines are reported to, or None.
        self.plan = plan
        self.runner = runner
        self.attn_metadata = attn_metadata
        self.declined: list[str] = []
        self.block_cols: Optional[int] = None
        self.block_seqs: int = 0
        self._static: Optional[tuple] = None
        # Writes into the buffers the graph replay copies into its static inputs:
        # name -> [(descriptor index, element offset, element count)].
        self._watch = {}
        for name in ("input_ids_cuda", "position_ids_cuda"):
            t = getattr(runner, name, None)
            if isinstance(t, torch.Tensor) and t.dtype == torch.int32 and t.is_contiguous():
                self._watch[name] = (t.data_ptr(), t.data_ptr() + t.numel() * 4)
        self.input_writes: dict[str, list[tuple[int, int, int]]] = {
            name: [] for name in self._watch
        }
        self._targets = tuple(t for t in (runner, attn_metadata, spec_metadata) if t is not None)
        for target in self._targets:
            target.step_input_stager = self

    def _close(self) -> None:
        for target in self._targets:
            target.step_input_stager = None

    def _dst(self, addr: int, nbytes: int) -> int:
        for name, (lo, hi) in self._watch.items():
            if lo <= addr < hi:
                self.input_writes[name].append((self.staging.num, (addr - lo) // 4, nbytes // 4))
        return addr

    def _decline(self, reason: str) -> bool:
        """Give a write back to the caller; issue what is recorded so far first so order holds."""
        self.declined.append(reason)
        self.staging.launch()
        return False

    def _after_decline(self) -> bool:
        """Whether a write of this window was declined: every later one is declined as well.

        The declined write's caller runs native device work that may read what
        later writes produce, so those writes must not wait for the launch at
        ``end``. Everything recorded was launched at the first decline.
        """
        return bool(self.declined)

    # StepInputStager -------------------------------------------------------

    def copy(self, dst: torch.Tensor, src: torch.Tensor) -> bool:
        """Record ``dst.copy_(src, non_blocking=True)`` (``StepInputStager.copy``).

        Returns:
            True if the write is recorded; False if it is declined (the caller
            copies), which every write after an earlier decline is.
        """
        if self._after_decline():
            return False
        if (
            not dst.is_cuda
            or src.is_cuda
            or not dst.is_contiguous()
            or dst.numel() != src.numel()
            or dst.element_size() * dst.numel() % 4
        ):
            return self._decline(
                f"copy {tuple(dst.shape)} {dst.dtype} <- {tuple(src.shape)} {src.dtype}"
            )
        if src.dtype != dst.dtype:
            if src.dtype not in _INT_DTYPES or dst.dtype not in _INT_DTYPES:
                return self._decline(f"copy dtype {src.dtype} -> {dst.dtype}")
            src = src.to(dst.dtype)
        payload = src.contiguous().reshape(-1).view(torch.uint8).numpy()
        if not self.staging.room(1, payload.nbytes, 1):
            return self._decline("staging block full")
        self.staging.copy_bytes(self._dst(dst.data_ptr(), payload.nbytes), payload)
        return True

    def overlap_inputs(
        self,
        runner: Any,
        *,
        new_tokens_device: torch.Tensor,
        new_tokens_lens_device: torch.Tensor,
        next_draft_tokens_device: torch.Tensor,
        previous_batch_indices: list[int],
        previous_pos_indices: list[int],
        num_tokens: int,
        num_draft_tokens: int,
        tokens_per_gen_step: int,
        num_extend_requests: int,
    ) -> bool:
        """The overlap-scheduler branch of the built-in prepare, as descriptors.

        Built-in: zero ``previous_pos_id_offsets_cuda`` and
        ``previous_kv_lens_offsets_cuda``; upload the previous slots and
        position indices; gather each previous request's ``T`` tokens and ``T - 1``
        drafts into ``input_ids_cuda`` / ``draft_tokens_cuda``; its accepted
        length into ``T`` position offsets and ``length - T`` into one KV-length
        offset. Here the zeroing covers exactly the words the gathers do not
        write, so one launch needs no order between them.

        Returns:
            True if the branch's writes are recorded; False if they are declined
            (the caller runs the branch), which they are after an earlier decline.
        """
        if self._after_decline():
            return False
        T = tokens_per_gen_step
        W = T - 1
        P = len(previous_batch_indices)
        E = num_extend_requests
        pos = runner.previous_pos_id_offsets_cuda
        kvo = runner.previous_kv_lens_offsets_cuda
        tensors = (
            new_tokens_device,
            new_tokens_lens_device,
            next_draft_tokens_device,
            pos,
            kvo,
            runner.input_ids_cuda,
            runner.draft_tokens_cuda,
        )
        if any((not t.is_cuda) or t.dtype != torch.int32 for t in tensors):
            return self._decline("previous tensors: not all int32 on device")
        if (
            new_tokens_device.dim() != 3
            or new_tokens_device.shape[2] < 1
            or new_tokens_device.shape[0] < T
        ):
            return self._decline(f"previous tensors: new_tokens {tuple(new_tokens_device.shape)}")
        if next_draft_tokens_device.dim() != 2 or (W > 0 and next_draft_tokens_device.shape[1] < W):
            return self._decline(
                f"previous tensors: next_draft {tuple(next_draft_tokens_device.shape)}"
            )
        if (
            new_tokens_lens_device.dim() != 1
            or E < P
            or not pos.is_contiguous()
            or not kvo.is_contiguous()
        ):
            return self._decline("previous tensors: lens / offsets layout")
        # The gathers below index new_tokens_lens by slot; the built-in branch indexes it
        # by previous_pos_indices, which is each previous slot repeated T times.
        if list(previous_pos_indices) != [
            slot for slot in previous_batch_indices for _ in range(T)
        ]:
            return self._decline(
                "previous tensors: position indices are not the slots repeated T times"
            )
        lo, hi = (E - P) * T, E * T
        if hi > pos.numel() or E > kvo.numel():
            return self._decline("previous tensors: offsets out of range")
        if num_tokens + P * T > runner.input_ids_cuda.numel() or (
            W > 0 and num_draft_tokens + P * W > runner.draft_tokens_cuda.numel()
        ):
            return self._decline("previous tensors: inputs out of range")
        # 4 zero fills, then per previous slot 3 or 4 gathers, plus the 2 index uploads.
        descriptors = 4 + (2 + P * (3 + (W > 0)) if P else 0)
        if not self.staging.room(descriptors, P * 4 + P * T * 4, 2 if P else 0):
            return self._decline("staging block full")

        st = self.staging
        dst = self._dst
        # Zero what the built-in `*= 0` zeroes and nothing below rewrites.
        for buf, a, b in (
            (pos, 0, lo),
            (pos, hi, pos.numel()),
            (kvo, 0, E - P),
            (kvo, E, kvo.numel()),
        ):
            if b > a:
                st.fill(dst(_addr(buf, a), (b - a) * 4), 1, b - a, 0)
        if P == 0:
            return True
        idx = torch.tensor(previous_batch_indices, dtype=torch.int32)
        st.copy_bytes(
            dst(_addr(runner.previous_batch_indices_cuda), P * 4), idx.view(torch.uint8).numpy()
        )
        pidx = torch.tensor(previous_pos_indices, dtype=torch.int32)
        st.copy_bytes(
            dst(_addr(runner.previous_pos_indices_cuda), P * T * 4),
            pidx.view(torch.uint8).numpy(),
        )
        nt_s0, nt_s1 = new_tokens_device.stride(0), new_tokens_device.stride(1)
        nd_s0, nd_s1 = next_draft_tokens_device.stride(0), next_draft_tokens_device.stride(1)
        lens_s0 = new_tokens_lens_device.stride(0)
        for j, slot in enumerate(previous_batch_indices):
            st.gather(
                dst(_addr(runner.input_ids_cuda, num_tokens + j * T), T * 4),
                1,
                _addr(new_tokens_device, slot * nt_s1),
                nt_s0,
                T,
            )
            if W > 0:
                st.gather(
                    dst(_addr(runner.draft_tokens_cuda, num_draft_tokens + j * W), W * 4),
                    1,
                    _addr(next_draft_tokens_device, slot * nd_s0),
                    nd_s1,
                    W,
                )
            lens_addr = _addr(new_tokens_lens_device, slot * lens_s0)
            st.gather(dst(_addr(pos, lo + j * T), T * 4), 1, lens_addr, 0, T)
            st.gather(dst(_addr(kvo, E - P + j), 4), 1, lens_addr, 0, 1, add=-T)
        return True

    def block_offsets(
        self,
        manager: Any,
        dst: torch.Tensor,
        request_ids: list[int],
        beam_width: int,
        num_contexts: int,
        num_seqs: int,
    ) -> bool:
        """``KVCacheManagerV2.copy_batch_block_offsets`` over the readable columns only.

        A row's kernels read block columns below ``ceil(kv_len / tokens_per_block)``,
        and ``kv_len`` never exceeds the request's allocated capacity, so the
        first ``ceil(capacity / tokens_per_block) + 1`` columns (the batch maximum)
        carry everything read; the built-in copy moves all ``max_blocks_per_seq``.

        The device table has one table per pool, or, for a manager with attention-op
        pool groups (life cycles that mix page sizes, as a target and a drafter in one
        manager), one per group: its life cycle's host rows at the group's scale and
        K/V offset, with ``BAD_PAGE_INDEX`` kept, as the manager's own copy writes them.

        Returns:
            True if the copy is recorded; False if it is declined (the caller
            copies), which it is after an earlier decline.
        """
        if self._after_decline():
            self._forget_blocks()
            return False
        host = getattr(manager, "host_kv_cache_block_offsets", None)
        if (
            host is None
            or getattr(manager, "sparse_metadata_batch", None) is not None
            or getattr(manager, "_use_per_layer_page_tables", True)
            or not dst.is_cuda
            or dst.dtype != torch.int32
            or host.dtype != torch.int32
            or not dst.is_contiguous()
            or not host.is_contiguous()
            or dst.dim() != 4
            or host.dim() != 4
            or dst.shape[2] != 2
            or dst.shape[3] != host.shape[3]
            or num_seqs > dst.shape[1]
            or beam_width > getattr(manager, "max_copy_beam_width", 0)
        ):
            return self._decline_blocks("block offsets: layout or manager mode")
        from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp

        if getattr(manager, "kv_cache_type", None) == CacheTypeCpp.CROSS:
            return self._decline_blocks("block offsets: cross KV")
        tokens_per_block = int(manager.tokens_per_block)
        num_blocks = host.shape[3]
        cols = 0
        for rid in request_ids:
            kv_cache = manager.kv_cache_map.get(rid)
            if kv_cache is None:
                return self._decline_blocks("block offsets: request without a KV cache")
            cols = max(cols, math.ceil(int(kv_cache.capacity) / tokens_per_block) + 1)
        cols = min(cols, num_blocks)
        copy_idx = manager.index_mapper.get_copy_index(request_ids, num_contexts, beam_width, False)
        rows = copy_idx.tolist()
        if len(rows) != num_seqs:
            return self._decline_blocks("block offsets: copy index length")
        # Per device table: (host pool, scale, K/V offset, word for a BAD_PAGE_INDEX page).
        groups = getattr(manager, "_attention_op_pool_groups", None)
        if groups is None:
            scales = [int(s) for s in manager._index_scale_ints]
            kv_offsets = [int(o) for o in manager.kv_offset.tolist()]
            tables = [(pool, scales[pool], kv_offsets[pool], 0) for pool in range(host.shape[0])]
        else:
            from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

            tables = [
                (int(g.pool_id), int(g.scale), int(g.kv_offset), BAD_PAGE_INDEX) for g in groups
            ]
        if dst.shape[0] != len(tables):
            return self._decline_blocks("block offsets: layout or manager mode")
        host_rows, dst_rows = host.shape[1], dst.shape[1]
        # A drafter in the manager reads its rows past the readable columns for their extent,
        # so attention-op tables hold the bad-page word there, as the manager's own copy writes.
        clear_tail = groups is not None
        memo = self.blocks_memo
        if memo is not None:
            memo.open(manager, dst, self.attn_metadata)
            # Every row of the step at once (table_runs): the widths and runs width /
            # changed_runs give row by row.
            pools = np.array([pool for pool, *_ in tables], dtype=np.int64)
            index = np.array(rows, dtype=np.int64)
            step_pages = host.numpy()[pools[:, None], index[None, :], 0, :cols]
            step_keys = np.empty((len(tables), len(rows), 3), dtype=np.int64)
            step_keys[..., 0] = index
            step_keys[..., 1] = np.array([scale for _, scale, _, _ in tables])[:, None]
            step_keys[..., 2] = np.array([kv_offset for _, _, kv_offset, _ in tables])[:, None]
            widths, step_runs = memo.table_runs(step_keys, step_pages)
        # ``pool_group_tail_marks``: per (table, seq), the column from which the device row is
        # known to hold the bad-page word (the row width where unknown). The memo's recorded
        # widths bound the fill instead where it is on.
        marks = None
        if self.tail_marks is not None:
            if clear_tail and memo is None:
                marks = self.tail_marks.marks(dst)
            else:
                # A per-pool copy, or the memo's, writes words the marks may describe.
                self.tail_marks.forget()
        # (table, seq, host row, column runs, columns past them to clear): one full-width run
        # per row without a memo.
        plan = []
        unchanged = 0
        for table, (pool, scale, kv_offset, _) in enumerate(tables):
            for seq, row in enumerate(rows):
                if memo is None:
                    runs, written = [(0, cols)], None
                else:
                    width = int(widths[table, seq])
                    written = None if width < 0 else width
                    runs = step_runs[table][seq]
                    unchanged += not runs
                if marks is not None:
                    written = int(marks[table, seq])
                tail = (cols, num_blocks if written is None else written) if clear_tail else (0, 0)
                plan.append((table, seq, row, runs, tail))
        num_descriptors = sum(len(runs) + 2 * (hi > lo) for *_, runs, (lo, hi) in plan)
        if not self.staging.room(num_descriptors):
            return self._decline_blocks("staging block full")
        st = self.staging
        copied = 0
        for table, seq, row, runs, (lo_tail, hi_tail) in plan:
            pool, scale, kv_offset, bad_page = tables[table]
            src = _addr(host, (pool * host_rows + row) * 2 * num_blocks)
            k = _addr(dst, (table * dst_rows + seq) * 2 * num_blocks)
            v = _addr(dst, ((table * dst_rows + seq) * 2 + 1) * num_blocks)
            for lo, hi in runs:
                st.blocks(
                    self._dst(k + lo * 4, (hi - lo) * 4),
                    self._dst(v + lo * 4, (hi - lo) * 4),
                    src + lo * 4,
                    hi - lo,
                    scale,
                    kv_offset,
                    bad_page,
                )
                copied += hi - lo
            if hi_tail > lo_tail:
                n = hi_tail - lo_tail
                st.fill(self._dst(k + lo_tail * 4, n * 4), 1, n, bad_page)
                st.fill(self._dst(v + lo_tail * 4, n * 4), 1, n, bad_page)
        if marks is not None:
            # Once the launch has run, the recorded rows hold the bad-page word from ``cols`` on.
            marks[:, :num_seqs] = cols
            filled = sum(max(hi - lo, 0) for *_, (lo, hi) in plan)
            self.counts["block tail columns filled"] += filled
            self.counts["block tail columns kept"] += (num_blocks - cols) * len(plan) - filled
        if memo is not None:
            self.counts["block columns copied"] += copied
            self.counts["block columns kept"] += cols * len(plan) - copied
            self.counts["block rows unchanged"] += unchanged
            self.counts["block rows"] += len(plan)
        self.block_cols = cols
        self.block_seqs = num_seqs
        return True

    def _forget_blocks(self) -> None:
        if self.blocks_memo is not None:
            self.blocks_memo.forget()
        if self.tail_marks is not None:
            self.tail_marks.forget()

    def _decline_blocks(self, reason: str) -> bool:
        """Decline the block-offset copy: the caller's native copy rewrites the table, so the memo resets."""
        self._forget_blocks()
        if self.blocks_memo is not None and self.plan is not None and reason in BLOCK_DECLINES:
            self.plan.declined("incremental_block_offsets", reason)
        return self._decline(reason)

    def end(self, inputs: dict) -> None:
        """Close the window and launch what it recorded (``StepInputStager.end``).

        Args:
            inputs: the prepared forward inputs. When the recorded writes cover
                the replay's ``input_ids`` / ``position_ids`` prefix, the same
                launch also writes the graph's static inputs (``static_inputs``).
        """
        self._close()
        mirrored = self._mirror_static_inputs(inputs)
        if mirrored is None:
            self.counts["static inputs copied by replay"] += 1
        self.staging.launch()
        self._static = mirrored
        if self.declined:
            self.counts["prepare partially declined"] += 1
            if self.counts["prepare partially declined"] <= 5:
                logger.info(f"[musespark_open] prepare staged with fallbacks: {self.declined}")
        self.counts["prepare staged"] += 1
        if self.counts["prepare staged"] % _COUNTS_EVERY == 0:
            logger.debug(f"[musespark_open] step input staging counts {dict(self.counts)}")
            rows_total = self.counts["block rows"]
            if rows_total:
                kept, copied = (
                    self.counts["block columns kept"],
                    self.counts["block columns copied"],
                )
                logger.info(
                    f"[musespark_open] block-offset memo: {self.counts['prepare staged']} prepares, "
                    f"rows unchanged {self.counts['block rows unchanged']}/{rows_total} "
                    f"({100.0 * self.counts['block rows unchanged'] / rows_total:.1f} %), "
                    f"columns kept {kept}/{kept + copied}"
                )

    def discard(self) -> None:
        """Close the window after a failed prepare; what it recorded and has not launched is
        dropped (``StepInputStager.discard``)."""
        self._close()
        self._static = None
        self._forget_blocks()
        self.counts["prepare aborted"] += 1

    def static_inputs(self) -> Optional[tuple]:
        """``(input_ids ptr, position_ids ptr, tokens)`` that ``end`` also wrote into the graph's
        static inputs, or None when the replay must copy them (``StepInputStager.static_inputs``).
        """
        return self._static

    def _mirror_static_inputs(self, inputs: dict) -> Optional[tuple]:
        """Also write the replay's static ``input_ids`` / ``position_ids`` in this launch.

        ``CUDAGraphRunner.replay`` copies ``input_ids_cuda[:n]`` and
        ``position_ids_cuda[:n]`` into the graph's static buffers. When this step's
        recorded descriptors wrote every one of those ``n`` words and nothing else
        wrote them, the same descriptors aimed at the static buffers produce the
        same words, and the replay may skip its two copies. Returns the
        ``(input_ids ptr, position_ids ptr, n)`` the replay must present, or ``None``.
        """
        runner = self.runner
        graph_runner = getattr(runner, "cuda_graph_runner", None)
        static = getattr(graph_runner, "shared_static_tensors", None) or {}
        input_ids, position_ids = inputs.get("input_ids"), inputs.get("position_ids")
        if (
            self.declined
            or getattr(self.attn_metadata, "padded_num_tokens", None) is not None
            or set(self.input_writes) != {"input_ids_cuda", "position_ids_cuda"}
            or not isinstance(input_ids, torch.Tensor)
            or not isinstance(position_ids, torch.Tensor)
            or input_ids.data_ptr() != runner.input_ids_cuda.data_ptr()
            or position_ids.data_ptr() != runner.position_ids_cuda.data_ptr()
            or position_ids.dim() != 2
            or "input_ids" not in static
            or "position_ids" not in static
            or static["position_ids"].dim() != 2
        ):
            return None
        n = input_ids.numel()
        targets = {
            "input_ids_cuda": static["input_ids"],
            "position_ids_cuda": static["position_ids"],
        }
        if any(
            t.numel() < n or not t.is_contiguous() or t.dtype != torch.int32
            for t in targets.values()
        ):
            return None
        desc = self.staging._desc_np
        rows = []
        for name, writes in self.input_writes.items():
            covered = sorted((off, off + cnt) for _, off, cnt in writes)
            end = 0
            for lo, hi in covered:
                if lo > end:
                    break
                end = max(end, hi)
            if end < n or any(off + cnt > n for _, off, cnt in writes):
                return None
            real = getattr(runner, name)
            for index, off, cnt in writes:
                row = desc[index].copy()
                if index >= self.staging.num or row[1] != _addr(real, off) or row[3] != cnt:
                    return None
                if row[0] in (_sc.KIND_GATHER, _sc.KIND_FILL) and row[6] != 1:
                    return None
                row[1] = _addr(targets[name], off)
                rows.append(row)
        if not self.staging.room(len(rows)):
            return None
        for row in rows:
            self.staging._add(*(int(v) for v in row))
        return (input_ids.data_ptr(), position_ids.data_ptr(), n)


class StepInputStaging:
    """The model's ``StepInputStagerSource``: one ``_PrepareStager`` window per eligible step."""

    def __init__(
        self,
        pp_size: int = 1,
        incremental_blocks: bool = False,
        plan: Any = None,
        inline_commit: bool = False,
        tail_marks: bool = False,
    ):
        """Allocate the pinned staging block.

        Args:
            pp_size: the model's pipeline-parallel size; any value above 1 is ineligible.
            incremental_blocks: re-copy only the changed block-table columns
                (``_BlockOffsetsMemo``, the ``incremental_block_offsets`` lever); otherwise
                every readable column, every step.
            plan: the model's plan (``dispatch.Plan``): ``begin_if_eligible`` counts its
                steps (``Plan.step``) and reports the steps ``incremental_block_offsets``
                declined (``Plan.declined``); None reports nothing.
            inline_commit: the staging block's ``inline_commit`` (``step_commit.StepStaging``).
            tail_marks: fill only the pool-group tables' tail columns a row may not already
                hold as ``BAD_PAGE_INDEX`` (``_BlockTailMarks``, the ``pool_group_tail_marks``
                lever); otherwise every column past the readable ones, every step.
        """
        self.pp_size = pp_size
        self.plan = plan
        self.staging = _sc.StepStaging(inline_commit=inline_commit)
        self.counts: Counter = Counter()
        self.blocks_memo: Optional[_BlockOffsetsMemo] = (
            _BlockOffsetsMemo() if incremental_blocks else None
        )
        self.tail_marks: Optional[_BlockTailMarks] = _BlockTailMarks() if tail_marks else None

    def ineligible(
        self,
        runner: Any,
        requests: Any,
        attn_metadata: Any,
        spec_metadata: Any,
        new_tensors_device: Any,
        graph_replay: bool,
        is_dummy: bool,
        enable_spec_decode: bool,
        promoted: Any,
    ) -> Optional[str]:
        """``None`` if this step's prepare may be staged, else why not."""
        from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
        from tensorrt_llm._torch.speculative.spec_sampler_base import SampleStateTensorsSpec

        cfg = runner._config
        checks = (
            (not graph_replay, "no graph replay"),
            (is_dummy, "dummy step"),
            (not enable_spec_decode, "no speculative decoding"),
            (bool(promoted), "promoted context rows"),
            (requests.num_context_requests > 0, "context rows"),
            (
                not isinstance(new_tensors_device, SampleStateTensorsSpec),
                "no previous spec tensors",
            ),
            (getattr(new_tensors_device, "next_draft_tokens", None) is None, "no previous drafts"),
            (
                not isinstance(attn_metadata, TrtllmAttentionMetadata)
                or type(attn_metadata).prepare is not TrtllmAttentionMetadata.prepare,
                "attention metadata type",
            ),
            (
                getattr(attn_metadata, "draft_kv_cache_manager", None) is not None,
                "draft KV cache manager",
            ),
            (runner.guided_decoder is not None, "guided decoding"),
            (cfg.use_mrope, "mrope"),
            (cfg.enable_attention_dp, "attention DP"),
            (cfg.disable_overlap_scheduler, "overlap scheduler off"),
            (runner.use_beam_search, "beam search"),
            (runner.mapping.has_cp_helix(), "helix"),
            (getattr(runner.mapping, "pp_size", 1) > 1 or self.pp_size > 1, "pipeline parallelism"),
            (spec_metadata is None, "no spec metadata"),
        )
        for failed, reason in checks:
            if failed:
                return reason
        return None

    def begin_if_eligible(
        self,
        runner: Any,
        requests: Any,
        attn_metadata: Any,
        spec_metadata: Any,
        new_tensors_device: Any,
        *,
        graph_replay: bool,
        is_dummy: bool,
        enable_spec_decode: bool,
        promoted: bool,
    ) -> Optional[_PrepareStager]:
        """Open this step's window, or keep the step native (``StepInputStagerSource``).

        Args:
            runner: the decoder runner about to prepare the step.
            requests: the step's scheduled requests.
            attn_metadata: the attention metadata the prepare fills.
            spec_metadata: the speculative metadata the prepare fills.
            new_tensors_device: the previous step's sampler outputs on the device.
            graph_replay: whether the step replays a captured CUDA graph.
            is_dummy: whether the step is a dummy step.
            enable_spec_decode: whether the step decodes speculatively.
            promoted: whether context rows were promoted into the graph batch.

        Returns:
            The window, already set as ``step_input_stager`` on the runner and
            both metadata objects; or None when ``ineligible`` names a reason
            (logged once per reason).

        First, on every forward: ``rs.on_step`` (the fused rejection-sampling
        counters and warnings, or the forced-acceptance guard; nothing when
        neither is active). The window takes the slot-id table upload only with
        the fused rejection sampling installed.
        """
        _rs.on_step(runner, requests, spec_metadata, is_dummy)
        reason = self.ineligible(
            runner,
            requests,
            attn_metadata,
            spec_metadata,
            new_tensors_device,
            graph_replay=graph_replay,
            is_dummy=is_dummy,
            enable_spec_decode=enable_spec_decode,
            promoted=promoted,
        )
        if self.plan is not None:
            self.plan.step()
        if reason is not None:
            # The native prepare of this step rewrites the block table.
            if self.tail_marks is not None:
                self.tail_marks.forget()
            if self.blocks_memo is not None:
                self.blocks_memo.forget()
                if reason in CONFIG_DECLINES and self.plan is not None:
                    self.plan.declined("incremental_block_offsets", f"step input staging: {reason}")
            key = f"prepare declined: {reason}"
            if not self.counts[key]:
                # Once per reason, so that a configuration change that declines every
                # step (e.g. a re-classed attention metadata) is visible in the log.
                detail = ""
                if reason == "attention metadata type":
                    meta = type(attn_metadata)
                    detail = f" ({meta.__module__}.{meta.__qualname__})"
                logger.info(
                    f"[musespark_open] step input staging declined for the first time: "
                    f"{reason}{detail}"
                )
            self.counts[key] += 1
            return None
        self.staging.reset()
        return _PrepareStager(
            self.staging,
            self.counts,
            runner,
            attn_metadata,
            spec_metadata,
            self.blocks_memo,
            self.plan,
            stages_batch_slot_ids=_rs.installed() or PDLC_STAGE_SLOT_IDS,
            tail_marks=self.tail_marks,
        )


class SampleStoreWriter:
    """The model's ``SamplerStoreWriter``: the store rows and the host snapshots in one launch."""

    def __init__(self, pp_size: int = 1, inline_commit: bool = False):
        """Allocate the two pinned staging blocks the steps alternate between.

        Args:
            pp_size: the model's pipeline-parallel size; any value above 1 declines,
                since the sampler's host snapshots are then sent asynchronously
                (``isend_object``), which the snapshot ring does not fence.
            inline_commit: the staging blocks' ``inline_commit`` (``step_commit.StepStaging``).
        """
        self.pp_size = pp_size
        self._staging = [
            _sc.StepStaging(inline_commit=inline_commit),
            _sc.StepStaging(inline_commit=inline_commit),
        ]
        self._turn = 0
        self._host_ring: list[Optional[tuple[torch.Tensor, ...]]] = [None] * _HOST_RING
        self._host_events: list[Optional[torch.cuda.Event]] = [None] * _HOST_RING
        self._host_turn = 0
        self.counts: Counter = Counter()
        #: ``record_store``'s layouts, one per set of store and host-snapshot tensors.
        self._layouts: dict = {}
        #: The store tensors whose dtype, device and layout were last checked, and the result.
        self._checked_stores: tuple = ()
        self._stores_reason: Optional[str] = None
        #: The last slot list found unique and inside the store, and the store's slot count.
        self._checked_slots: Optional[list] = None
        self._checked_num_slots = -1

    def store_and_copy_out(
        self,
        sampler: Any,
        slots: list[int],
        new_tokens: torch.Tensor,
        next_new_tokens: torch.Tensor,
        new_tokens_lens: torch.Tensor,
        next_draft_tokens: torch.Tensor,
        verify_lens: Optional[torch.Tensor],
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Write the store rows and the host snapshots in one launch; ``None`` to decline.

        Returns the host snapshots ``(new_tokens, new_tokens_lens, next_draft_tokens)``,
        each shaped like its store tensor, as the built-in ``_copy_to_host`` does.
        """
        store = sampler.store
        stores = (
            store.new_tokens,
            store.next_new_tokens,
            store.new_tokens_lens,
            store.next_draft_tokens,
        )
        outs = (new_tokens, next_new_tokens, new_tokens_lens, next_draft_tokens)
        reason = None
        if self.pp_size > 1:
            reason = "pipeline parallelism"
        elif verify_lens is not None:
            reason = "verify_lens"
        elif sampler._async_worker_active():
            reason = "async worker"
        elif not prefer_pinned():
            reason = "no pinned host memory"
        elif any((not t.is_cuda) or t.dtype != torch.int32 for t in outs):
            reason = "dtypes"
        elif (reason := self._check_stores(stores)) is not None:
            pass
        elif not self._slots_fit(slots, store.new_tokens_lens.shape[0]):
            reason = "slots"
        elif (
            new_tokens.dim() != 2
            or new_tokens.shape[1] != store.new_tokens.shape[0]
            or next_new_tokens.dim() != 2
            or next_new_tokens.shape[1] != store.next_new_tokens.shape[0]
            or next_draft_tokens.dim() != 2
            or next_draft_tokens.shape[1] != store.next_draft_tokens.shape[1]
            or new_tokens_lens.dim() != 1
            or any(o.shape[0] != len(slots) for o in outs)
            or store.new_tokens.dim() != 3
            or store.new_tokens.shape[2] != 1
            or store.next_new_tokens.dim() != 3
            or store.next_new_tokens.shape[2] != 1
        ):
            reason = "shapes"
        if reason is not None:
            self.counts[f"sample declined: {reason}"] += 1
            return None

        staging = self._staging[self._turn]
        self._turn ^= 1
        staging.reset()
        # 3 snapshot gathers per store slot, 4 store gathers per sampled slot.
        if not staging.room(3 * store.new_tokens_lens.shape[0] + 4 * len(slots)):
            self.counts["sample declined: staging block full"] += 1
            return None
        turn = self._host_turn
        self._host_turn = (turn + 1) % _HOST_RING
        if self._host_events[turn] is not None:
            self._host_events[turn].synchronize()
        ring = self._host_ring[turn]
        if ring is None or any(
            r.shape != s.shape for r, s in zip(ring, (stores[0], stores[2], stores[3]))
        ):
            # Pinned: the launch writes these host snapshots directly.
            ring = tuple(
                torch.empty_like(t, device="cpu", pin_memory=prefer_pinned())
                for t in (stores[0], stores[2], stores[3])
            )
            self._host_ring[turn] = ring
        self.record_store(staging, stores, stores, outs, ring, slots, self._layouts)
        staging.launch()
        # This turn's event was synchronized above, so it can be recorded again.
        event = self._host_events[turn]
        if event is None:
            event = torch.cuda.Event()
            self._host_events[turn] = event
        event.record()
        self.counts["sample staged"] += 1
        return ring

    def _check_stores(self, stores: tuple) -> Optional[str]:
        """Why the store tensors do not fit the launch, or None; re-checked only when they change.

        The sampler's store tensors live as long as the sampler, and a tensor's
        dtype, device, shape and strides do not change in place.
        """
        if len(stores) != len(self._checked_stores) or any(
            a is not b for a, b in zip(stores, self._checked_stores)
        ):
            if any((not t.is_cuda) or t.dtype != torch.int32 for t in stores):
                reason = "dtypes"
            elif any(not t.is_contiguous() for t in stores):
                reason = "store layout"
            elif stores[2].shape[0] > _MAX_STORE_SLOTS:
                reason = "too many slots"
            else:
                reason = None
            self._checked_stores, self._stores_reason = stores, reason
        return self._stores_reason

    def _slots_fit(self, slots: list, num_slots: int) -> bool:
        """Whether ``slots`` are distinct and inside the store; a repeat of the last good list is."""
        if num_slots == self._checked_num_slots and slots == self._checked_slots:
            return True
        if len(set(slots)) != len(slots) or (slots and (min(slots) < 0 or max(slots) >= num_slots)):
            return False
        self._checked_slots, self._checked_num_slots = list(slots), num_slots
        return True

    @staticmethod
    def record_store(staging, stores, targets, outs, host, slots, layouts=None) -> None:
        """Record the store-row gathers into ``targets`` and the snapshot gathers into ``host``.

        ``stores`` are the sampler's store tensors (the rows not sampled this step
        are snapshotted from them); ``targets`` receive the sampled rows. Every
        tensor is int32. Per sampled slot ``s`` (output row ``j``): four gathers
        of row ``j`` into the targets' slot ``s`` and three into the host
        snapshot's slot ``s``; per other slot, three gathers of the store's slot
        ``s`` into the host snapshot. No two descriptors write the same element
        and none reads what another writes, so their order does not matter.

        Everything but the output rows' addresses depends only on the store,
        target and host tensors, so it is a ``_StoreLayout`` built once per set
        of them (kept in ``layouts`` when given); a step selects its slots' rows
        of it and fills in the output addresses, in a few numpy operations.
        """
        key = (
            tuple(t.data_ptr() for t in stores + targets + host)
            + tuple(stores[0].shape[:2])
            + (stores[1].shape[0], stores[3].shape[1])
        )
        layout = None if layouts is None else layouts.get(key)
        if layout is None:
            layout = _StoreLayout(stores, targets, host)
            if layouts is not None:
                if len(layouts) >= 2 * _HOST_RING:
                    layouts.clear()
                layouts[key] = layout
        layout.record(staging, outs, slots)


class _StoreLayout:
    """The sample-store descriptors of one set of store, target and host tensors.

    ``sampled[s]`` holds slot ``s``'s seven descriptors when it is sampled, with
    the source address and stride left for the step's output row;
    ``others[s]`` its three snapshot descriptors when it is not. The table of
    the last slot list is kept: a step with the same slots in the same order
    (a steady batch) only rewrites the output rows' addresses in it.
    """

    def __init__(self, stores, targets, host):
        new_tokens, next_new_tokens, lens, drafts = stores
        t_new_tokens, t_next_new_tokens, t_lens, t_drafts = targets
        h_new_tokens, h_lens, h_drafts = host
        num_slots = lens.shape[0]
        Tn, Tnn, D = new_tokens.shape[0], next_new_tokens.shape[0], drafts.shape[1]
        s = np.arange(num_slots, dtype=np.int64)

        def at(t: torch.Tensor, width: int = 1) -> np.ndarray:
            return t.data_ptr() + s * (width * _INT32_BYTES)

        def rows(*descriptors) -> np.ndarray:
            """``[num_slots, len(descriptors), DESC_FIELDS]`` from (dst, dst_stride, src,
            src_stride, count) per descriptor; ``src`` may be 0 (filled per step)."""
            table = np.zeros((num_slots, len(descriptors), _sc.DESC_FIELDS), dtype=np.int64)
            table[..., 0] = _sc.KIND_GATHER
            for i, (dst, dst_stride, src, src_stride, count) in enumerate(descriptors):
                table[:, i, 1] = dst
                table[:, i, 2] = src
                table[:, i, 3] = count
                table[:, i, 4] = src_stride
                table[:, i, 6] = dst_stride
            return table

        self.num_slots = num_slots
        sampled = rows(
            (at(t_new_tokens), num_slots, 0, 0, Tn),
            (at(t_next_new_tokens), num_slots, 0, 0, Tnn),
            (at(t_lens), 1, 0, 0, 1),
            (at(t_drafts, D), 1, 0, 0, D),
            (at(h_new_tokens), num_slots, 0, 0, Tn),
            (at(h_lens), 1, 0, 0, 1),
            (at(h_drafts, D), 1, 0, 0, D),
        )
        others = rows(
            (at(h_new_tokens), num_slots, at(new_tokens), num_slots, Tn),
            (at(h_lens), 1, at(lens), 0, 1),
            (at(h_drafts, D), 1, at(drafts, D), 1, D),
        )
        # Descriptors of a zero count (an empty store dimension) record nothing.
        self.sampled_keep = sampled[0, :, 3] > 0
        self.others_keep = others[0, :, 3] > 0
        self.sampled = sampled[:, self.sampled_keep]
        self.others = others[:, self.others_keep]
        self.max_count = max(Tn, Tnn, D, 1)
        self._slots: Optional[list] = None
        self._table: Optional[np.ndarray] = None

    def record(self, staging, outs, slots) -> None:
        """Record this step's descriptors: ``outs`` row ``j`` is slot ``slots[j]``'s."""
        o_new_tokens, o_next_new_tokens, o_lens, o_drafts = outs
        order = [o_new_tokens, o_next_new_tokens, o_lens, o_drafts, o_new_tokens, o_lens, o_drafts]
        order = [o for o, keep in zip(order, self.sampled_keep) if keep]
        n = len(slots)
        if slots != self._slots:
            sampled = np.asarray(slots, dtype=np.int64)
            others = np.ones(self.num_slots, dtype=bool)
            others[sampled] = False
            self._table = np.concatenate(
                (
                    self.sampled[sampled].reshape(-1, _sc.DESC_FIELDS),
                    self.others[others].reshape(-1, _sc.DESC_FIELDS),
                )
            )
            self._slots = list(slots)
        table = self._table
        head = table[: n * len(order)].reshape(n, len(order), _sc.DESC_FIELDS)
        base = np.array([o.data_ptr() for o in order], dtype=np.int64)
        row_bytes = np.array([o.stride(0) * _INT32_BYTES for o in order], dtype=np.int64)
        head[:, :, 2] = base + np.arange(n, dtype=np.int64)[:, None] * row_bytes
        head[:, :, 4] = [o.stride(1) if o.dim() == 2 else 0 for o in order]
        staging.extend(table, self.max_count)


def make_runtime_hooks(model: Any) -> RuntimeHooks:
    """Build the executor hooks the model declares (its ``runtime_hooks``).

    Allocates the step-input stager's pinned staging block, then the sampler
    store writer's two blocks, then compiles the launch kernel, so all of it
    exists before any CUDA graph is captured.

    Args:
        model: the shell; both parts get its ``_mapping.pp_size`` (1 without one). Its plan
            (``_plan``) selects the parts (``deferred_input_prep``, ``sampler_store``) and the
            levers ``step_loop_on_execution_stream``, ``incremental_block_offsets``,
            ``pool_group_tail_marks`` and ``step_loop_inline_commits``; a model without one
            gets both parts and no lever.

    Returns:
        ``RuntimeHooks`` declaring the step-input stager (``StepInputStaging``) and the
        sampler store writer (``SampleStoreWriter``) the plan carries; under
        ``step_loop_inline_commits`` also the inline commit tables and the overlap offsets
        applier (``ops/runtime/overlap_offsets.py``, built and checked here).
    """
    pp_size = int(getattr(getattr(model, "_mapping", None), "pp_size", 1) or 1)
    plan = getattr(model, "_plan", None)
    stager = plan is None or plan.enabled("deferred_input_prep")
    writer = plan is None or plan.enabled("sampler_store")
    one_stream = plan is not None and plan.enabled("step_loop_on_execution_stream")
    incremental_blocks = plan is not None and plan.enabled("incremental_block_offsets")
    # POOL_GROUPS: an alias kept for existing environment files; the stager stages a pool-group
    # manager's tables whenever incremental_block_offsets is on (upstream #21789).
    pool_groups = incremental_blocks and int(
        plan.param("incremental_block_offsets", "POOL_GROUPS") or 0
    )
    if plan is not None:
        # Loud: a STEP parameter set on a lever that is off changes nothing.
        commit_v2 = plan.enabled("step_commit_v2")
        for lever, key, on in (
            ("incremental_block_offsets", "POOL_GROUPS", incremental_blocks),
            ("step_commit_v2", "OVERLAP_FOLD", commit_v2),
            ("step_commit_v2", "INLINE_COMMIT", commit_v2),
        ):
            if not on and int(plan.param(lever, key) or 0):
                logger.error(
                    f"[musespark_open] MUSESPARK_OPEN_LEVER_{lever.upper()}__{key} is set, but "
                    f"{lever} is off: the parameter has no effect"
                )
    inline_lever = plan is not None and plan.enabled("step_loop_inline_commits")
    # step_loop_inline_commits declares the fold with the early release and the inline commit
    # tables; without it, step_commit_v2's OVERLAP_FOLD (0: the two built-in adds) and
    # INLINE_COMMIT (0: the pinned-table kernel), whatever stream the step loop runs on.
    overlap_fold = 2 if inline_lever else 0
    inline_commit = inline_lever
    if plan is not None and not inline_lever and plan.enabled("step_commit_v2"):
        overlap_fold = int(plan.param("step_commit_v2", "OVERLAP_FOLD") or 0)
        if int(plan.param("step_commit_v2", "INLINE_COMMIT") or 0):
            from .ops.runtime import step_commit_inline as _sci

            if not _sci.available():
                raise RuntimeError(
                    "[musespark_open] MUSESPARK_OPEN_LEVER_STEP_COMMIT_V2__INLINE_COMMIT=1, but "
                    f"the inline commit kernel is unavailable: {_sci.unavailable_reason()}"
                )
            inline_commit = True
    tail_marks = plan is not None and plan.enabled("pool_group_tail_marks")
    hooks = RuntimeHooks(
        step_input_stager=(
            StepInputStaging(
                pp_size,
                incremental_blocks,
                plan,
                inline_commit=inline_commit,
                tail_marks=tail_marks,
            )
            if stager
            else None
        ),
        sampler_store_writer=(
            SampleStoreWriter(pp_size, inline_commit=inline_commit) if writer else None
        ),
        step_loop_on_execution_stream=one_stream,
        # Without step_loop_inline_commits or OVERLAP_FOLD: None, the two built-in adds.
        overlap_offsets_applier=_ia.build_applier(overlap_fold) if overlap_fold else None,
    )
    _sc.warm_up(inline_commit=inline_commit)
    logger.info(f"[musespark_open] step input staging of the slot-id table: {PDLC_STAGE_SLOT_IDS}")
    logger.info(
        f"[musespark_open] executor hooks: step input staging {'on' if stager else 'off'}, "
        f"sampler store writer {'on' if writer else 'off'}, pp_size={pp_size}, step loop on "
        f"the execution stream={one_stream}, incremental block offsets={incremental_blocks}, "
        + (
            f"{POOL_GROUPS_KNOB}=1 (alias: pool-group tables are always staged), "
            if pool_groups
            else ""
        )
        + f"pool-group tail marks={tail_marks}, inline commit tables={inline_commit}, "
        f"overlap offsets fold={hooks.overlap_offsets_applier is not None}"
    )
    return hooks
