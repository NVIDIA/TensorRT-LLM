# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``global_decode_dielocal``: the global layers' pure decode steps on the die-local kernel.

``LayerDecodeDielocal`` takes ``global_decode_splitkv``'s place on each of the 16 global layers
(``attention.Dep8Attention._attn_impl`` asks it first) and holds that layer's split-KV path
(``kernels.global_decode_splitkv.LayerDecode``) as its fallback: every call it does not take runs the
split-KV path, which itself falls back to the built-in attention. It decides from the live attention
metadata only, like the split-KV path (it runs eagerly between the segments of a breakable prefill
CUDA graph), and engages when, on top of the split-KV path's own conditions:

* the batch size is in ``ENGAGED_BATCHES``;
* the layer's pool is co-located (``kv_slot_colocate``: V = K + 128 KiB, ``kv_offset`` 4) and the
  layer's K page offset is the manager's third mapping column;
* the request capacity ``ceil(max_seq_len / 32)`` fits the merge (<= 4,608 blocks) and the block
  table, and the FP8 KV scale is 1.0 (the kernel applies no K/V scale);
* the pool's die tables are valid on this rank (``die_tables.learn_and_validate``, once per manager
  and pool, eagerly; a pool first met inside a CUDA-graph capture is declined for that call). The KV
  estimation's manager (``is_estimating_kv_cache``: the profiling pool, sized from the estimation's
  ``max_tokens`` and freed after its forwards) is never learned: one INFO line ``not engaged on the
  profiling pool on this rank``, and its forwards run the split-KV path. Any other refusal is the
  WARNING ``declined on this rank``.

Then ``decode_append_q8`` appends the step's K/V into the cache (the bytes the split-KV path and the
C++ op write) and copies the queries into a contiguous BF16 buffer (its query output in BF16, no KV
scale: an exact copy), and ``global_decode_dielocal`` runs the kernel on the pool in place: one kernel
node per layer (``k2::k_attnK``, the merge in its epilogue), with the L2 prefetch distance the
installer chose for this GPU from its board part number (``board.board_choice``: 2 on class-A boards,
0 on class-B and unknown ones; the bits do not depend on it).

``Engagement`` counts on the host, per rank, every forward (CUDA-graph replays included, the KV
estimation's excluded) and which of the in-band pure decode forwards the die-local path took; it logs
one INFO line ``global_decode_dielocal engagement on this rank`` every ``ENGAGEMENT_EVERY`` forwards
and a final one at shutdown (a served accuracy run reports the engaged fraction from it).
"""

from __future__ import annotations

import atexit
import threading
import weakref
from typing import Any, Dict, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from ...dispatch import TAG
from ...ops.attention.global_decode_dielocal import (
    COLOCATED_VOFF,
    HEAD_DIM,
    HEADS,
    KV_HEADS,
    MAX_BATCH,
    PAGE,
    PAGE_BYTES,
    Workspace,
    describe,
    fits_merge,
    make_workspace,
    nbcap_for,
)

#: Decode batch sizes the die-local kernel serves; the split-KV path serves the others. Its work
#: units are (request, 128-block chunk, head class, die role): 144 per request at 141,632 tokens
#: over two pipes per SM, so the grid's tail is a small fraction of a pipe's work from 16
#: requests on (estimate). A batch sweep measured this path faster than split-KV at every compared size
#: from 8 to 32; the band was kept as committed. The edge at 16 is a numerics boundary: a step of
#: 15 requests runs split-KV (e4m3 Q, fp8 P), one of 16 the die-local kernel (exact Q, f16 P),
#: 6.3-8.0 % rel-L2 apart on the same inputs; inside the band a request's row does not depend on
#: the batch (rows of 16- and 23-request calls equal the same requests' rows in a 32-request call).
ENGAGED_BATCHES = frozenset(range(16, MAX_BATCH + 1))

#: The verdict's reason for the KV estimation's manager (not a decline: the line is INFO).
PROFILING_POOL = "the KV estimation's manager (the profiling pool): not learned"

_LOCK = threading.Lock()
#: Per device: the one workspace every layer's launch uses.
_WORKSPACES: Dict[int, Workspace] = {}
#: Per (manager id, pool): (weak reference to the manager, pool base, verdict, flat pool view).
_POOLS: Dict[Tuple[int, int], tuple] = {}


def workspace_for(device: torch.device) -> Workspace:
    """The device's workspace (allocated on first use, outside any capture)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    with _LOCK:
        ws = _WORKSPACES.get(index)
        if ws is None:
            ws = make_workspace(device)
            _WORKSPACES[index] = ws
        return ws


#: Forwards (profiling excluded) between two periodic engagement lines; every line is cumulative from the
#: process start.
ENGAGEMENT_EVERY = 2000


class Engagement:
    """Host-side count of the forwards the die-local path serves on this rank: no device work, no sync.

    ``step`` runs from ``KvColocateMixin.copy_batch_block_offsets`` (``kernels.kv_slot_colocate.manager.
    STEP_OBSERVERS``; ``layers.install_global_decode_dielocal`` registers ``ENGAGEMENT`` there), which
    ``TrtllmAttentionMetadata.prepare`` calls once per forward that has a KV cache manager, CUDA-graph
    replays, warm-ups and captures included, unless a runtime stager takes the block-offset copy
    (``stager.block_offsets``; none here). It sorts each forward: the KV estimation's manager
    (``profiling``, never in a fraction), a batch with a context request (``context``), a pure decode outside
    ``ENGAGED_BATCHES`` (``decode_out_of_band``), or a pure decode in the band, counted per key (manager,
    block-offset buffer, batch). ``decided`` runs from ``LayerDecodeDielocal.forward`` on every call that
    executes Python (eager calls and the capture of a CUDA graph, never a replay) and records whether the
    die-local path took that call's key. A graph replay runs what its capture decided, so in-band forwards
    are resolved by their key's last recorded decision when a line is written: ``engaged``, ``declined``,
    or ``unresolved`` (no decision recorded). ``mixed_keys`` counts keys that saw both decisions (their
    forwards are all counted under the last one).

    One INFO line every ``every`` forwards, and a final one (``final=1``) from the shutdown of a manager
    whose forwards were counted or, failing that, at interpreter exit; key=value fields, cumulative.
    """

    def __init__(self, every: int = ENGAGEMENT_EVERY) -> None:
        self.every = int(every)
        self._lock = threading.Lock()
        self._exit_hook = False
        self.profiling = 0
        self.forwards = 0
        self.context = 0
        self.out_of_band = 0
        self.in_band: Dict[tuple, int] = {}
        self.decisions: Dict[tuple, bool] = {}
        self.mixed: set = set()
        #: ids of the (non-estimation) managers whose forwards were counted: their shutdown writes the final line.
        self.stepped: set = set()
        self.final_written = False

    def attach(self, observers: list) -> None:
        """Observe the co-located managers' forwards (``observers`` is their ``STEP_OBSERVERS``), once."""
        if self not in observers:
            observers.append(self)
        if not self._exit_hook:
            atexit.register(self._at_exit)
            self._exit_hook = True

    def step(self, manager: Any, dst: Any, num_contexts: int, num_seqs: int) -> None:
        """One forward's block-offset copy on ``manager`` into ``dst`` (host counts only)."""
        if getattr(manager, "is_estimating_kv_cache", False):
            self.profiling += 1
            return
        self.forwards += 1
        self.stepped.add(id(manager))
        if num_contexts:
            self.context += 1
        elif num_seqs not in ENGAGED_BATCHES:
            self.out_of_band += 1
        else:
            key = (id(manager), dst.data_ptr(), int(num_seqs))
            self.in_band[key] = self.in_band.get(key, 0) + 1
        if self.forwards % self.every == 0:
            self.write("every")

    def decided(self, md: Any, engaged: bool) -> None:
        """Whether the die-local path took this pure decode call (key: its manager, block-offset buffer, batch)."""
        manager = getattr(md, "kv_cache_manager", None)
        offsets = getattr(md, "kv_cache_block_offsets", None)
        if (
            manager is None
            or offsets is None
            or getattr(md, "num_contexts", 1)
            or getattr(manager, "is_estimating_kv_cache", False)
        ):
            return
        key = (id(manager), offsets.data_ptr(), int(md.num_seqs))
        old = self.decisions.get(key)
        if old is not engaged:
            if old is not None:
                self.mixed.add(key)
            self.decisions[key] = engaged

    def summary(self) -> Dict[str, Any]:
        """The fields of a line, in its order."""
        engaged = declined = unresolved = 0
        batches = []
        for key, n in list(self.in_band.items()):
            decision = self.decisions.get(key)
            if decision is None:
                unresolved += n
            elif decision:
                engaged += n
                batches.append(key[2])
            else:
                declined += n
        in_band = engaged + declined + unresolved
        decode = in_band + self.out_of_band
        return {
            "forwards": self.forwards,
            "context": self.context,
            "decode_out_of_band": self.out_of_band,
            "decode_in_band": in_band,
            "engaged": engaged,
            "declined": declined,
            "unresolved": unresolved,
            "mixed_keys": len(self.mixed),
            "engaged_frac_in_band": engaged / in_band if in_band else 0.0,
            "engaged_frac_decode": engaged / decode if decode else 0.0,
            "engaged_batches": f"{min(batches)}..{max(batches)}" if batches else "none",
            "profiling": self.profiling,
        }

    def line(self, final: bool, at: str) -> str:
        fields = " ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in self.summary().items()
        )
        return (
            f"{TAG} dep8 global_decode_dielocal engagement on this rank (host count of forwards, profiling "
            f"excluded): final={int(final)} at={at} band={min(ENGAGED_BATCHES)}..{max(ENGAGED_BATCHES)} {fields}"
        )

    def write(self, at: str) -> None:
        """Log a line: ``at`` = "every" (periodic), "shutdown" or "exit" (final: once, nothing after it)."""
        final = at != "every"
        with self._lock:
            if self.final_written:
                return
            if final:
                self.final_written = True
            text = self.line(final, at)
        logger.info(text)

    def shutdown(self, manager: Any) -> None:
        """The final line, from the shutdown of a manager whose forwards were counted (the KV estimation's
        manager and a manager that never ran a forward write nothing)."""
        if id(manager) in self.stepped and not getattr(manager, "is_estimating_kv_cache", False):
            self.write("shutdown")

    def _at_exit(self) -> None:
        if not self.final_written and self.forwards:
            try:
                self.write("exit")
            except Exception:  # the logger may be torn down at exit
                pass


#: This process's counter (``layers.install_global_decode_dielocal`` attaches it).
ENGAGEMENT = Engagement()


def _pool_flat(manager: Any, pool: int) -> Optional[torch.Tensor]:
    """The whole pool as a flat uint8 tensor from its base: the HND buffer of the pool's layer whose K
    page offset is 0 (that view spans the whole pool). With an odd number of 1 MiB slots it ends in a
    half 2 MiB page: the die tables cover the whole pages and label that half page with their spare
    entry (``die_tables.SPARE_PAGE_LABEL``)."""
    base = int(manager.kv_cache_pool_pointers[pool].reshape(-1)[0])
    for layer_idx, local in manager.layer_offsets.items():
        if (
            int(manager.kv_cache_pool_mapping[local][0]) != pool
            or manager.kv_layer_k_page_offset(local) != 0
        ):
            continue
        flat = manager.get_buffers(layer_idx, kv_layout="HND").view(torch.uint8).reshape(-1)
        if flat.data_ptr() != base:
            return None
        return flat
    return None


class LayerDecodeDielocal:
    """One global layer's die-local decode path, with the layer's split-KV path as its fallback."""

    def __init__(
        self,
        attention: Any,
        fallback: Any,
        append_op: Any,
        decode_op: Any,
        library: Any,
        *,
        prefetch: int,
    ) -> None:
        self.fallback = fallback
        self.append_op = append_op
        self.decode_op = decode_op
        self.library = library
        #: The kernel's L2 prefetch distance on this GPU (0 or 2; ``board.board_choice``), for every call and the
        #: boot self-test.
        self.prefetch = int(prefetch)
        self.sm_scale = fallback.sm_scale
        #: Calls served (eager calls only: a graph replay runs no host code). Tests read it.
        self.calls = 0
        #: Why the last call was declined ("" when it was served).
        self.last_decline = ""

    def forward(self, attention: Any, q: torch.Tensor, md: Any, output: Optional[torch.Tensor]):
        """The attention output ``[B, H * D]`` of this decode step, or None (built-in)."""
        out = self._forward(attention, q, md, output)
        ENGAGEMENT.decided(md, out is not None)
        if out is not None:
            self.last_decline = ""
            return out
        return self.fallback.forward(attention, q, md, output)

    def _decline(self, reason: str, key: str) -> None:
        self.last_decline = reason
        logger.warning_once(
            f"{TAG} dep8 global_decode_dielocal: {reason}; running global_decode_splitkv there",
            key=f"musespark_open.dep8.global_decode_dielocal.{key}",
        )

    # ------------------------------------------------------------------
    def _verdict(self, manager: Any, pool: int, capturing: bool) -> Optional[tuple]:
        """``(verdict, flat pool view)`` of ``manager``'s ``pool`` on this rank, cached per (manager,
        pool); None inside a capture before the pool's first eager verdict. On a hit it reads only the
        pool pointer (every eager call of the 16 layers comes here); the pool's local layers are
        scanned only when the tables are learned."""
        key = (id(manager), pool)
        base = int(manager.kv_cache_pool_pointers[pool].reshape(-1)[0])
        with _LOCK:
            entry = _POOLS.get(key)
        if entry is not None:
            ref, base0, verdict, flat = entry
            if ref() is manager and base0 == base:
                return verdict, flat
        if capturing:
            return None
        from .die_tables import Verdict, learn_and_validate

        flat = _pool_flat(manager, pool)
        # Allocated before any verdict, the profiling pool's included: the KV estimation's dummy forward
        # then accounts for the workspace the serving manager's decode steps use.
        workspace = workspace_for(torch.device("cuda", torch.cuda.current_device()))
        if getattr(manager, "is_estimating_kv_cache", False):
            verdict = Verdict(None, False, PROFILING_POOL, {})
            size = flat.numel() if flat is not None else 0
            logger.info(
                f"{TAG} dep8 global_decode_dielocal not engaged on the profiling pool on this rank: pool {pool}, "
                f"{size / 2**30:.2f} GiB (the KV estimation's manager, is_estimating_kv_cache): no die tables "
                "learned; its forwards run global_decode_splitkv, the serving manager's pool is checked at its "
                "first decode step"
            )
            with _LOCK:
                _POOLS[key] = (weakref.ref(manager), base, verdict, flat)
            return verdict, flat
        if flat is None:
            verdict = Verdict(None, False, "the pool has no layer view from its base", {})
        else:
            index_scale = int(manager.index_scales[pool])
            mapping = manager.kv_cache_pool_mapping
            local_layers = [loc for loc in range(mapping.shape[0]) if int(mapping[loc][0]) == pool]
            verdict = learn_and_validate(
                self.library,
                flat,
                index_scale * PAGE_BYTES,
                [manager.kv_layer_k_page_offset(local) for local in local_layers],
                self.sm_scale,
                workspace,
                self.prefetch,
            )
        line = describe(verdict.tables, verdict.record)
        if verdict.valid:
            logger.info(f"{TAG} dep8 global_decode_dielocal die tables valid on this rank: {line}")
        else:
            logger.warning(
                f"{TAG} dep8 global_decode_dielocal declined on this rank for pool {pool}: {verdict.reason} ({line}); "
                "the global layers run global_decode_splitkv"
            )
        with _LOCK:
            _POOLS[key] = (weakref.ref(manager), base, verdict, flat)
        return verdict, flat

    def _forward(self, attention: Any, q: torch.Tensor, md: Any, output: Optional[torch.Tensor]):
        from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

        from ..global_decode_splitkv.decode import runtime_refusal

        if not isinstance(md, TrtllmAttentionMetadata) or runtime_refusal(attention):
            return None
        batch = md.num_seqs
        manager = md.kv_cache_manager
        if (
            batch <= 0
            or md.num_contexts != 0
            or md.num_tokens != batch
            or manager is None
            or md.kv_cache_block_offsets is None
            or md.beam_width != 1
            or md.is_cross
            or md.enable_helix
            or md.use_spec_decoding
            or getattr(md.kv_cache_params, "num_extra_kv_tokens", 1)
            or md.max_context_q_len_override is not None
            or manager.tokens_per_block != PAGE
            or md.kv_lens_cuda_runtime.data_ptr() != md.kv_lens_cuda.data_ptr()
            or q.dim() != 2
            or q.dtype != torch.bfloat16
            or q.shape[0] < batch
            or q.shape[1] != (HEADS + 2 * KV_HEADS) * HEAD_DIM
            or q.stride(1) != 1
            or (output is not None and not output[:batch].is_contiguous())
            or attention._use_quantize_output()
            or (attention.num_heads, attention.num_key_value_heads, attention.head_dim)
            != (HEADS, KV_HEADS, HEAD_DIM)
        ):
            return None
        if batch not in ENGAGED_BATCHES:
            return None
        pools = getattr(manager, "kv_colocated_pools", None)
        if pools is None:
            self._decline("the KV cache manager is not kv_slot_colocate's", "manager")
            return None
        view = self.fallback._kv_view(attention, manager)
        if not view:
            return None
        local, pool, halves, _, _ = view
        if (
            pools().get(pool, 0) * PAGE_BYTES != COLOCATED_VOFF
            or int(manager.kv_offset[pool]) * PAGE_BYTES != COLOCATED_VOFF
        ):
            self._decline(f"pool {pool} is not co-located (V = K + {COLOCATED_VOFF} B)", "layout")
            return None
        window = manager.max_attention_window_vec[local]
        nbcap = nbcap_for(md.max_seq_len)
        offsets = md.kv_cache_block_offsets
        if (window is not None and window < md.max_seq_len) or pool >= offsets.shape[0]:
            return None
        table_rows = offsets[pool]
        if not fits_merge(nbcap) or nbcap > table_rows.shape[-1] or not table_rows.is_contiguous():
            self._decline(
                f"max_seq_len {md.max_seq_len}: {nbcap} blocks per request beyond the merge or the block "
                "table",
                "capacity",
            )
            return None
        capturing = torch.cuda.is_current_stream_capturing()
        if self.fallback.kv_scale is None:
            if capturing:
                return None
            self.fallback.kv_scale = float(attention.attn.kv_scale_quant_orig.reshape(-1)[0])
        if self.fallback.kv_scale != 1.0:
            self._decline(f"the FP8 KV scale is {self.fallback.kv_scale}, not 1.0", "kv_scale")
            return None
        found = self._verdict(manager, pool, capturing)
        if found is None:
            self._decline("first use of a pool inside a CUDA-graph capture", "capture")
            return None
        verdict, flat = found
        if not verdict.valid:
            self.last_decline = verdict.reason
            return None
        if capturing and torch.cuda.current_device() not in _WORKSPACES:
            return None
        workspace = workspace_for(q.device)
        k_page = manager.kv_layer_k_page_offset(local)
        q_rows = torch.empty((batch, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=q.device)
        out = output[:batch] if output is not None else q.new_empty((batch, HEADS * HEAD_DIM))
        self.append_op(
            q[:batch],
            halves,
            table_rows[:batch],
            md.kv_lens_cuda,
            q_rows,
            None,
            None,
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            PAGE,
            False,
            False,
        )
        self.decode_op(
            flat,
            table_rows[:batch, 0],
            md.kv_lens_cuda,
            q_rows,
            out,
            verdict.tables,
            workspace,
            k_page * PAGE_BYTES,
            COLOCATED_VOFF,
            PAGE_BYTES,
            nbcap,
            self.sm_scale,
            0,
            self.prefetch,
        )
        if not capturing:
            logger.info_once(
                f"{TAG} dep8 global_decode_dielocal in use: layer {attention.layer_idx}, batch {batch}, pool {pool}, "
                f"K page {k_page}, V = K + {COLOCATED_VOFF} B, capacity {nbcap} blocks, prefetch {self.prefetch}",
                key="musespark_open.dep8.global_decode_dielocal.first_use",
            )
        self.calls += 1
        return out
