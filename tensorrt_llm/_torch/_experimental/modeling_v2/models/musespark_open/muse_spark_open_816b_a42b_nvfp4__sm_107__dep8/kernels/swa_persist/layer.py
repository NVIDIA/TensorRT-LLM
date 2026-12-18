# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``swa_persist``: the sliding-window layers' pure decode steps as one ``k_swaf`` launch per layer.

``LayerSwaf`` is set on each of the 46 sliding-window layers (``attention.Dep8Attention._d8_swaf``).
The layer's ``forward`` asks ``LayerSwaf.plan`` once per call, before the QKV projection; a plan means
the fused path for that call: ``preprocess_qkv`` hands the raw projection through, ``_attn_impl`` runs
``k_swaf`` (prep, K/V append, window attention, norm-gate) and returns the output projection's input,
and no output gate runs after it. No plan means the S1 path, exactly as without this fast path: the
catalog ``preattn_prep``, the built-in attention op, ``attention_norm_gate``.

Where the decision is taken, and from what:

* inside a breakable prefill CUDA graph (capture or replay) the layer always takes the S1 path: the
  captured prep and norm-gate must be a function of the bucket, and the attention op between them runs
  eagerly on live metadata, so a decode-only rank whose rows ride a prefill bucket runs them through the
  S1 path as before (``is_in_breakable_cuda_graph``, constant for every capture and replay of a bucket);
* otherwise from the live attention metadata of the call, in the layer's ``forward``: the fused path
  takes a pure decode step on this rank -- no context request, one token per request, 1..32 requests,
  beam 1, no speculative decoding, no extra KV tokens, not cross attention, no helix -- on the KV cache
  manager V2 pool in its shared page-index layout with the layer's window and 32-token pages, the
  layer's FP8 KV scale 1 (read once, eagerly) and BF16 output to the output projection. A decode CUDA
  graph is captured from such a step and replays only pure decode steps of its batch size, so the
  captured decision holds for every replay: the kernel takes any KV lengths (it refuses no batch: its
  piece table holds the most pieces one CTA can get, and its launcher checks that bound), which is why
  no per-replay host check is needed or possible.

So a request's decode row is computed by ``k_swaf`` on pure decode steps outside a breakable prefill
graph and by the S1 path on mixed steps and on breakable-prefill replays: a numerics
boundary (not bitwise: the softmax probabilities are f16 in ``k_swaf``, e4m3 in the S1 FMHA; the e4m3 Q
and the appended K/V bytes are the same on both).

Engagement evidence: every launch adds one to a device counter (``Workspace.launches``; CTA 0 adds it
after its ``griddepcontrol.wait``), CUDA-graph replays included; the host counts the eager launches
and the captures, and ``engagement_line`` reads all three (one device read: call it outside a capture).
"""

from __future__ import annotations

import atexit
import threading
import weakref
from typing import Any, Dict, Optional, Tuple

import torch

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from ...dispatch import TAG
from ...ops.attention.swa_persist import (
    HEAD_DIM,
    HEADS,
    KV_HEADS,
    MAX_BATCH,
    PAGE,
    WIDTH,
    WINDOW,
    workspace_floats,
)

_LOCK = threading.Lock()


class Workspace:
    """One device's cross-CTA workspace (every layer's launch uses it: launches on one stream run their
    workspace reads after their ``griddepcontrol.wait``), zeroed at allocation; and the launch counter."""

    def __init__(self, device: torch.device) -> None:
        self.ws = torch.zeros(workspace_floats(MAX_BATCH), dtype=torch.float32, device=device)
        self.cnt = torch.zeros(MAX_BATCH * KV_HEADS, dtype=torch.int32, device=device)
        self.launches = torch.zeros(1, dtype=torch.int64, device=device)


_WORKSPACES: Dict[int, Workspace] = {}


def workspace_for(device: torch.device) -> Workspace:
    """The device's workspace; allocated on first use, which the installer makes (eagerly)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    with _LOCK:
        ws = _WORKSPACES.get(index)
        if ws is None:
            ws = Workspace(torch.device("cuda", index))
            _WORKSPACES[index] = ws
        return ws


#: Seconds between two periodic engagement lines (written from an eager forward's plan, never in a capture).
ENGAGEMENT_EVERY_S = 60.0


class Engagement:
    """Host counts of this rank's fused calls (eager launches, CUDA-graph captures by batch size) and of
    its S1-path calls by reason; the device counter holds every launch, replays included.

    ``maybe_log`` runs from every eager ``plan``: at most every ``ENGAGEMENT_EVERY_S`` seconds it logs one
    INFO line ``swa_persist engagement on this rank`` with the device count its previous call copied
    (an asynchronous copy into pinned memory, read once its event has completed: no synchronization),
    then starts the next copy. A graph replay runs no host code, so the line lags the device by at most
    one period of eager forwards; ``line`` (and the line at interpreter exit) reads the device directly."""

    def __init__(self) -> None:
        self.eager = 0
        self.captures: Dict[int, int] = {}
        self.s1: Dict[str, int] = {}
        self._exit_hook = False
        self._last = 0.0
        self._pending = None  # (pinned copy, event) of every workspace's counter

    def engaged(self, batch: int, capturing: bool) -> None:
        if capturing:
            self.captures[batch] = self.captures.get(batch, 0) + 1
            logger.info_once(
                f"{TAG} dep8 swa_persist engaged on this rank: captured into a decode CUDA graph at batch {batch}",
                key=f"musespark_open.dep8.swa_persist.capture.{batch}",
            )
        else:
            self.eager += 1
            logger.info_once(
                f"{TAG} dep8 swa_persist engaged on this rank: an eager pure decode step at batch {batch}",
                key="musespark_open.dep8.swa_persist.eager",
            )

    def s1_path(self, reason: str) -> None:
        self.s1[reason] = self.s1.get(reason, 0) + 1

    def maybe_log(self) -> None:
        """The periodic engagement line (eager forwards only; never inside a CUDA-graph capture)."""
        import time

        now = time.monotonic()
        if (
            now - self._last < ENGAGEMENT_EVERY_S
            or not _WORKSPACES
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        self._last = now
        try:
            pending = self._pending
            if pending is not None and pending[1].query():
                copied = {index: int(t.item()) for index, t in pending[0].items()}
                logger.info(self._describe(f"device_launches_at_previous_line={copied}"))
                pending = None
            if pending is None:
                copies = {}
                for index, ws in _WORKSPACES.items():
                    host = torch.empty(1, dtype=torch.int64, pin_memory=prefer_pinned())
                    host.copy_(ws.launches, non_blocking=True)
                    copies[index] = host
                event = torch.cuda.Event()
                event.record()
                self._pending = (copies, event)
        except Exception as error:  # noqa: BLE001 - a log line must never break a forward
            logger.warning_once(
                f"{TAG} dep8 swa_persist: engagement line not written: {error!r}",
                key="musespark_open.dep8.swa_persist.engagement_log",
            )

    def _describe(self, launches: str) -> str:
        captures = ",".join(f"{b}:{n}" for b, n in sorted(self.captures.items())) or "none"
        s1 = ",".join(f"{k}:{n}" for k, n in sorted(self.s1.items())) or "none"
        return (
            f"{TAG} dep8 swa_persist engagement on this rank: {launches} eager_launches={self.eager} "
            f"captured_layer_batches={captures} s1_path_calls={s1}"
        )

    def attach_exit_line(self) -> None:
        if not self._exit_hook:
            atexit.register(self._at_exit)
            self._exit_hook = True

    def line(self) -> str:
        """The engagement line: the device launch count of every workspace (one device read each)."""
        launches = {index: int(ws.launches.item()) for index, ws in sorted(_WORKSPACES.items())}
        return self._describe(f"device_launches={launches}")

    def _at_exit(self) -> None:
        try:
            if _WORKSPACES and torch.cuda.is_initialized():
                logger.info(self.line() + " final=1")
        except Exception:  # noqa: BLE001 - an exit-time log line must never raise
            pass


ENGAGEMENT = Engagement()


def engagement_line() -> str:
    """This rank's engagement line (reads the device counters: call it outside a CUDA-graph capture)."""
    return ENGAGEMENT.line()


def layer_refusal(attention: Any) -> Optional[str]:
    """Why ``swa_persist`` cannot serve this layer, or None. Reads what the attention module fixes in its
    constructor (so it holds under deferred weight creation); changes nothing."""
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

    from ...attention import Dep8Attention

    backend = getattr(attention, "attn", None)
    reasons = [
        reason
        for failed, reason in (
            (not getattr(attention, "is_sliding", False), "not a sliding-window layer"),
            (not getattr(attention, "uses_rope", False), "a sliding-window layer without RoPE"),
            (
                getattr(attention, "attention_window_size", None) != WINDOW,
                f"the window is not {WINDOW}",
            ),
            (
                getattr(attention, "attn_backend", None) != "TRTLLM",
                "not the TRTLLM attention backend",
            ),
            (not isinstance(backend, TrtllmAttention), "the backend is not TrtllmAttention"),
            (getattr(backend, "is_mla_enable", False), "MLA"),
            (getattr(backend, "sparse_params", None) is not None, "sparse attention"),
            (getattr(attention, "sparse_attn_hooks", None) is not None, "sparse attention hooks"),
            (attention.mapping.has_cp_helix(), "helix context parallelism"),
            (
                (attention.num_heads, attention.num_key_value_heads, attention.head_dim)
                != (HEADS, KV_HEADS, HEAD_DIM),
                f"not {HEADS} query and {KV_HEADS} key-value heads of width {HEAD_DIM}",
            ),
            (not attention.attn_output_gate, "no output gate"),
            (
                getattr(attention.qkv_proj, "out_features", None) != WIDTH,
                f"the QKV projection is not {WIDTH} wide",
            ),
            (
                getattr(attention.qkv_proj, "dtype", None) != torch.bfloat16,
                "the QKV projection is not BF16",
            ),
            (
                getattr(attention.o_proj, "in_features", None) != HEADS * HEAD_DIM,
                "the output projection's input width",
            ),
            (
                getattr(attention, "_d8_prep", None) is None,
                "preattn_prep is not installed on the layer",
            ),
            (
                getattr(attention, "_d8_norm_gate", None) is None,
                "attention_norm_gate is not installed on the layer",
            ),
            (
                getattr(attention, "_d8_decode", None) is not None,
                "the layer has a global decode path",
            ),
        )
        if failed
    ]
    for why in (Dep8Attention.prep_refusal(attention), Dep8Attention.norm_gate_refusal(attention)):
        if why is not None:
            reasons.append(why)
    return "; ".join(reasons) if reasons else None


def runtime_refusal(attention: Any) -> Optional[str]:
    """What the weights' creation decided against this path, or None: an FP8 KV cache (not FP4), an
    unquantized BF16 input to the output projection, and no Marlin output projection."""
    backend = attention.attn
    reasons = [
        reason
        for failed, reason in (
            (not getattr(backend, "has_fp8_kv_cache", False), "the KV cache is not FP8"),
            (getattr(backend, "has_fp4_kv_cache", False), "the KV cache is FP4"),
            (getattr(attention, "is_marlin_enabled", False), "Marlin output projection"),
            (
                attention._use_quantize_output(),
                "the attention output is quantized for the output projection",
            ),
        )
        if failed
    ]
    return "; ".join(reasons) if reasons else None


class LayerSwaf:
    """One sliding-window layer's fused decode path: its KV view per live manager, its FP8 KV scale."""

    def __init__(self, attention: Any, op: Any, enable_pdl: bool, workspace: Workspace) -> None:
        self.op = op
        self.enable_pdl = enable_pdl
        self.workspace = workspace
        self.window = int(attention.attention_window_size)
        self.eps_qk = float(attention.q_norm.variance_epsilon)
        self.q_scale = float(attention.scale_query_by)
        self.eps_o = float(attention.o_head_norm.variance_epsilon)
        self.sm_scale = attention.head_dim**-0.5 / attention.attn.q_scaling
        #: ``(weakref to the manager, pool base pointer, view or False)``
        self._kv = None
        #: The layer's FP8 KV scale (``kv_scale_quant_orig``), read once, eagerly.
        self.kv_scale: Optional[float] = None
        #: ``runtime_refusal`` at the first call: None (unknown), "" (serves) or the reason.
        self.refused: Optional[str] = None
        #: Eager launches of this layer (a graph replay runs no host code). Tests read it.
        self.calls = 0

    # ------------------------------------------------------------------
    def _kv_view(self, attention: Any, manager: Any):
        """``(layer in the manager, pool, half pages)`` or False; one entry for the live manager only
        (``global_decode_splitkv``'s rule: a weak reference plus the pool base pointer).

        The manager keeps at least the layer's window (its window for the layer is the layer's, a
        reuse-extended one or none): the block-offset row is indexed by absolute page ordinal, and the
        pages before the window read ``BAD_PAGE_INDEX`` -- the kernel reads only the window's pages."""
        entry = self._kv
        if entry is not None:
            ref, base0, view = entry
            if (ref() if ref is not None else None) is manager and (
                view is False
                or int(manager.kv_cache_pool_pointers[view[1]].reshape(-1)[0]) == base0
            ):
                return view
        self._kv = None
        view, base0 = False, None
        try:
            page = manager.tokens_per_block
            local = manager.layer_offsets[attention.layer_idx]
            # A local layer's pool mapping row: column 0 its pool, column 1 its position in the pool. Once
            # kv_slot_colocate's manager co-located any pool it writes a column 2 to every row: the layer's K
            # page offset from the pool base (what the rebuilt attention op, engine edit E2, adds to the pool
            # pointer), -1 for a layer of a pool kept in the image's order. Absent or -1: the image's
            # expression, the position x 2 (K, V) pages.
            row = [int(x) for x in manager.kv_cache_pool_mapping[local].tolist()]
            pool, layer_in_pool = row[0], row[1]
            k_page = row[2] if len(row) >= 3 and row[2] >= 0 else layer_in_pool * 2
            base0 = int(manager.kv_cache_pool_pointers[pool].reshape(-1)[0])
            base = base0 + k_page * page * KV_HEADS * HEAD_DIM
            kv_offset = int(manager.kv_offset[pool])
            window = manager.max_attention_window_vec[local]
            buffer = manager.get_buffers(attention.layer_idx, kv_layout="HND")
            if (
                page == PAGE
                and not getattr(manager, "_use_per_layer_page_tables", False)
                and buffer is not None
                and buffer.element_size() == 1
                and tuple(buffer.shape[1:]) == (2, KV_HEADS, PAGE, HEAD_DIM)
                and tuple(buffer.stride()[1:])
                == (KV_HEADS * PAGE * HEAD_DIM, PAGE * HEAD_DIM, HEAD_DIM, 1)
                and buffer.data_ptr() == base
                and kv_offset >= 1
                and (window is None or int(window) >= self.window)
            ):
                view = (local, pool, buffer.reshape(-1, KV_HEADS, PAGE, HEAD_DIM))
        except Exception as error:  # an unknown manager layout: keep the S1 path
            logger.warning(f"{TAG} dep8 swa_persist: layer {attention.layer_idx}: {error!r}")
        if view is False:
            logger.warning_once(
                f"{TAG} dep8 swa_persist: the KV cache layout is not the shared-page-index V2 pool with "
                f"{PAGE}-token pages keeping at least the {self.window}-token window this path reads; running "
                "the S1 path",
                key="musespark_open.dep8.swa_persist.layout",
            )
        try:
            ref = weakref.ref(manager)
        except TypeError:  # not weak-referenceable: resolved again on every call
            ref = None
        self._kv = (ref, base0, view)
        return view

    # ------------------------------------------------------------------
    def plan(
        self, attention: Any, position_ids: Any, hidden_states: Any, md: Any, kwargs: Dict[str, Any]
    ):
        """The fused call's inputs for this forward, or None (the S1 path). Reads the live metadata;
        launches nothing and allocates nothing."""
        from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
        from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph

        if is_in_breakable_cuda_graph():
            ENGAGEMENT.s1_path("breakable_prefill_graph")
            return None
        if torch.compiler.is_compiling() or not isinstance(md, TrtllmAttentionMetadata):
            ENGAGEMENT.s1_path("not_trtllm_eager_metadata")
            return None
        ENGAGEMENT.maybe_log()
        batch = md.num_seqs
        if md.num_contexts != 0 or batch <= 0:
            ENGAGEMENT.s1_path("context_rows")
            return None
        if self.refused is None:
            self.refused = runtime_refusal(attention) or ""
            if self.refused:
                logger.warning(
                    f"{TAG} dep8 swa_persist: layer {attention.layer_idx} runs the S1 path: {self.refused}"
                )
        why = self._decline(attention, position_ids, hidden_states, md, kwargs, batch)
        if why is not None:
            ENGAGEMENT.s1_path(why)
            logger.warning_once(
                f"{TAG} dep8 swa_persist declined on this rank (a pure decode step it does not take; the S1 "
                f"path runs): {why}",
                key=f"musespark_open.dep8.swa_persist.decline.{why}",
            )
            return None
        manager = md.kv_cache_manager
        view = self._kv_view(attention, manager)
        if not view:
            ENGAGEMENT.s1_path("kv_layout")
            return None
        _, pool, halves = view
        if pool >= md.kv_cache_block_offsets.shape[0]:
            ENGAGEMENT.s1_path("kv_layout")
            return None
        capturing = torch.cuda.is_current_stream_capturing()
        if self.kv_scale is None:
            if capturing:
                logger.warning_once(
                    f"{TAG} dep8 swa_persist: first call inside a CUDA-graph capture, before the FP8 KV scale "
                    "was read; that graph runs the S1 path",
                    key="musespark_open.dep8.swa_persist.capture_first",
                )
                ENGAGEMENT.s1_path("kv_scale_unread_in_capture")
                return None
            self.kv_scale = float(attention.attn.kv_scale_quant_orig.reshape(-1)[0])
        if self.kv_scale != 1.0:
            ENGAGEMENT.s1_path("kv_scale_not_1")
            logger.warning_once(
                f"{TAG} dep8 swa_persist: the FP8 KV scale is {self.kv_scale}, the kernel applies none; running the "
                "S1 path",
                key="musespark_open.dep8.swa_persist.kv_scale",
            )
            return None
        return (
            batch,
            position_ids.reshape(-1)[:batch],
            md.kv_lens_cuda[:batch],
            md.kv_cache_block_offsets[pool][:batch],
            halves,
            capturing,
        )

    def _decline(self, attention, position_ids, hidden_states, md, kwargs, batch) -> Optional[str]:
        """The reason a pure decode step on this rank is not the fused path's, or None."""
        if self.refused:
            return "runtime_refusal"
        if batch > MAX_BATCH:
            return "batch_above_32"
        if (
            md.num_tokens != batch
            or not isinstance(hidden_states, torch.Tensor)
            or hidden_states.shape[0] != batch
        ):
            return "not_one_token_per_request"
        if md.beam_width != 1 or md.is_cross or md.enable_helix or md.use_spec_decoding:
            return "beam_cross_helix_or_speculation"
        if (
            getattr(md.kv_cache_params, "num_extra_kv_tokens", 1)
            or md.max_context_q_len_override is not None
        ):
            return "extra_kv_tokens"
        if md.kv_cache_manager is None or md.kv_cache_block_offsets is None:
            return "no_kv_cache"
        if md.kv_lens_cuda_runtime.data_ptr() != md.kv_lens_cuda.data_ptr():
            return "kv_lens_runtime_buffer"
        if kwargs.get("lora_params") or kwargs.get("mrope_config") is not None:
            return "lora_or_mrope"
        if (
            not isinstance(position_ids, torch.Tensor)
            or position_ids.dtype != torch.int32
            or position_ids.numel() != batch
            or not position_ids.is_contiguous()
        ):
            return "position_ids"
        cos_sin = attention.rotary_emb.rotary_cos_sin
        if cos_sin is None or cos_sin.dtype != torch.float32 or not cos_sin.is_contiguous():
            return "rope_table"
        return None

    # ------------------------------------------------------------------
    def run(self, attention: Any, q: torch.Tensor, call: Tuple[Any, ...]) -> torch.Tensor:
        """``k_swaf`` on this call's projection ``q`` (the raw QKV projection the layer's
        ``preprocess_qkv`` handed through): the output projection's input ``[B, 8192]``."""
        batch, positions, seq_lens, block_offsets, halves, capturing = call
        if (
            q.dim() != 2
            or q.shape[0] < batch
            or q.shape[1] != WIDTH
            or q.dtype != torch.bfloat16
            or q.stride(1) != 1
        ):
            # preprocess_qkv handed the projection through, so the S1 path's prep has not run: there is no
            # correct way back from here. The installer checked the projection's width and dtype.
            raise RuntimeError(
                f"{TAG} dep8 swa_persist: layer {attention.layer_idx} got a {q.dtype} {tuple(q.shape)} projection"
            )
        ws = self.workspace
        out = q.new_empty((batch, HEADS * HEAD_DIM))
        self.op(
            q[:batch],
            attention.rotary_emb.rotary_cos_sin,
            positions,
            seq_lens,
            block_offsets,
            halves,
            out,
            ws.ws,
            ws.cnt,
            ws.launches,
            batch,
            self.window,
            self.eps_qk,
            self.q_scale,
            self.sm_scale,
            self.eps_o,
            self.enable_pdl,
        )
        if not capturing:
            self.calls += 1
        ENGAGEMENT.engaged(batch, capturing)
        return out
