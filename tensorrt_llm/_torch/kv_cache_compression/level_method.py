# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How a level method of KV cache manager v2 is exposed: as a KV-cache compression algorithm.

A level method decides which blocks sit in which cache level (a cache level is one hardware at one
precision: ``gpu.hi``, ``gpu.lo``, ``host.hi``, ``host.lo``, ``disk.hi``, ``disk.lo``). Mixed precision
"first N / last N", the hot / cold method and anything the KV cache compression layer writes are level
methods. A level method is found, built, bound and driven exactly as the two compression algorithms of
this package are (``quantization_for_cold_page``, ``triattention``); there is no second mechanism.

Author's guide
==============

What the user writes
--------------------

``kv_cache_compression_config: {algorithm: xxx, ...}`` names the method, with its parameters. That is
enough. ``kv_cache_config.level_mix`` may give the SHARES of the levels (``gpu_lo_fraction``,
``host_lo_fraction``, ``disk_lo_fraction``); a share that is left out is the method's own default. Nothing
else of ``level_mix`` is user configuration: which levels are built and which cells of the transition
matrix exist is declared by the method's class. Naming a method never changes a configuration object: the
level layout is derived where the KV cache managers are built, from the class and the shares
(``pyexecutor/kv_cache/level_mix_method.py``).

What to write
-------------

``xxx`` is the name of the algorithm; nothing in the KV cache manager, in the level-mix runtime or in
``level_policy/`` is edited. This is main's recipe for a compression algorithm:

1. ``tensorrt_llm/llmapi/llm_args.py``: ``class XxxLevelConfig(KvLevelMethodConfig)`` with
   ``algorithm: Literal["xxx"]`` and the options of the algorithm; add it to ``KvCacheCompressionConfigType``
   and export it from ``tensorrt_llm/llmapi/__init__.py``. (Optional: ``low_levels = ("gpu.lo",)`` on the
   config class repeats what the method's class declares, so that a ``level_mix`` that contradicts the
   method is refused before the model is loaded.)
   Regenerate ``scripts/generate_llm_args_golden_manifest.py`` and ``scripts/generate_trtllm_serve_schemas.py``,
   and add the class to the annotation of ``kv_cache_compression_config`` in
   ``tests/unittest/api_stability/references/llm.yaml``. (A run works without the regenerated files; the
   guards ``test_llmapi_config_telemetry_docs.py``, ``test_trtllm_serve_config_schemas.py`` and
   ``api_stability`` fail until they are regenerated.)
2. ``tensorrt_llm/_torch/pyexecutor/_util.py``, ``create_kv_cache_compression_manager``: one branch next to
   the other level methods (before the HELIX check), with a lazy import of the class::

       if config.algorithm == "xxx":
           from ..kv_cache_compression.xxx.xxx import XxxPolicy

           return XxxPolicy(
               config,
               pretrained_config=model_engine.model.model_config.pretrained_config,
               model_engine=model_engine,
           )

3. ``tensorrt_llm/_torch/kv_cache_compression/xxx/xxx.py``: ``class XxxPolicy(KvLevelPolicy)``.
4. Tests in ``tests/unittest/_torch/kv_cache_compression/test_xxx.py``; a section in
   ``docs/source/features/kv-cache-compression.md``; an example under ``examples/kv_cache_compression/``.

``age_out/age_out.py`` is the smallest complete example (it uses only names of this guide);
``first_last_n`` and ``least_recently_selected`` are the two algorithms that ship.

What the class declares
-----------------------

Class attributes; the KV cache manager reads them off the object before it builds its levels.

==========================  ==================================================================================
``requires_levels``         low-precision levels that must be built, e.g. ``(GPU_LO,)``
``requires_transfers``      level pairs the class calls ``transfer`` on, e.g. ``((GPU_HI, GPU_LO),)``. These are
                            the cells of the transition matrix the method DEFINES (as ``algorithm``)
``transition_overrides``    more cells with their kind: ``{(src, dst): "pressure" | "algorithm" | "both" |
                            "return"}``. Everything a method does not define is the base default: memory
                            pressure to the next deeper level of the page's own precision, and the way back
``kernel_reads``            the levels attention reads: ``(GPU_HI, GPU_LO)`` for a method that builds gpu.lo
                            (``kernel_writes`` stays ``(GPU_HI,)``: new tokens are written to gpu.hi)
``uses_block_counters``     counters of an attention reader the class reads, e.g. ``("selected",)``
``default_lo_fraction``     the method's own default shares, ``{"gpu": 0.7}``: hardware -> the low-precision
                            share of that hardware's KV budget. What the user writes in ``level_mix`` pins a
                            share. A default that is a rule (of the method's parameters and what the manager
                            knows, e.g. ``kv_cache_config.avg_seq_len``) overrides ``default_shares(manager)``
==========================  ==================================================================================

The declarations decide the layout. A method that declares ``gpu.lo`` (a level, or a cell that names it)
gets a low-precision GPU level; a low-precision GPU level that no method fills is a start-up error. A
method that declares NO low-precision level and no cell (it only observes, or steers the engine's own memory
pressure with retention hints) is turned on by configuration alone as well: it runs on the cache tiers the
user's host / disk settings give, exactly main's, and ``self.kv`` is bound on that manager.

What is called when, and what it receives
-----------------------------------------

``# main`` = a hook of ``KVCacheCompressionManager``, delivered by the executor's resource cycle as for
every compression algorithm; ``# level`` = added for level methods. The rows are in the order in which the
hooks of ONE request arrive.

==============================================  ==============================================================
``on_admission(request, info) -> bool``         # level, a NOTE. Told by the KV cache manager inside the
                                                scheduler's pass, after the engine's own admission passed: the
                                                first a method hears of a request (BEFORE ``on_request_init``).
                                                ``request``: the request object; ``info``: ``AdmissionInfo``.
                                                False = try again next pass. Default True: nothing waits
``on_request_resumed(request)``                 # level, a NOTE, by the manager, same pass: the KV cache is
                                                active (again). ``request``: the request object
``on_request_init(request)``                    # main, a NOTE. The executor's ``prepare_resources``, first
                                                prefill chunk of the request on this worker. Can repeat after
                                                a reverted batch: treat it as "this KV cache"
``on_generation_step_begin(batch)``             # main, a NOTE. Every pass, before the forward (the forward of
                                                the previous batch may still be in flight). ``batch``: the
                                                executor's ``ScheduledRequests``
``on_level_pressure(event)``                    # level, a NOTE. The executor's ``update_resources``, after a
                                                pass in which memory pressure, a return or a prefetch moved or
                                                dropped pages (``PressureEvent``; polled, after the fact); only
                                                for a class that overrides it
``on_step_end(requests, step)``                 # level. Every pass, after the commits. ``requests``: the
                                                running requests of the pass; ``step``: ``StepInfo``. BLOCKS
                                                MAY MOVE HERE. The default reports new commits to
                                                ``on_blocks_committed``
``on_blocks_committed(request, first, last)``   # level. From the default ``on_step_end``, for a class that
                                                overrides it. Blocks may move
``on_context_step_end(requests)``               # main. The requests whose last prefill chunk ran. Blocks may
                                                move
``on_generation_step_end(batch)``               # main. Every pass, also one with prefill only. Blocks may move
``on_request_suspended(request)``               # level, a NOTE, by the manager, when the scheduler suspends
                                                the request (what it does when memory is short); then
``on_locks_released(request_id, "suspended")``  # level, a NOTE: the request gave up its page locks
``on_request_last_step(request, step)``         # level. The executor's ``free_resources``, for a request that
                                                FINISHED (end token, stop word, length) or was cancelled, while its KV cache is
                                                still open and before ``on_request_finish``: the request's LAST
                                                DECISION POINT. ``step``: the ``StepInfo`` of the pass it ended
                                                in. BLOCKS MAY MOVE HERE. The default is a step end for this
                                                one request: ``on_step_end([request], step)``
``on_request_finish(request)``                  # main, a NOTE. The executor's ``free_resources``, before the
                                                KV cache manager frees the pages (also for a request that was
                                                cancelled, failed or paused). The request is not forgotten here
``forget_request(request_id)``                  # level, a NOTE, by the manager when it closes the KV cache
                                                (right after ``on_request_finish``; also for a first chunk the
                                                scheduler gave back, which is not a finished request): the
                                                place to drop per-request state. ONCE per request; then
``on_locks_released(request_id, "closed")``     # level, a NOTE, when the cache was active
==============================================  ==============================================================

- A method is told only about requests that passed admission. The executor's warm-up requests never do:
  their KV caches are created and closed without a hook.
- WHEN A BLOCK IS FIRST SEEN. ``on_step_end`` of a pass is handed the requests of that pass's batch that
  are still running, after the KV cache manager committed what the pass computed, and reads the live state
  through ``self.kv``. Without the overlap scheduler a block committed in pass N is seen at the step end of
  pass N. Under the overlap scheduler the executor processes batch N as "the previous batch" in pass N + 1:
  a block a PREFILL CHUNK of pass N committed is first seen at the step end of batch N, one pass after the
  chunk (in pass N already when the request was also in batch N - 1: that step end reads the live state); a
  block a generation step committed is committed and seen in the same sequence. A method that the manager
  drives itself (today's spelling) sees a prefill chunk's commit in pass N: under the executor's drive a
  move comes one pass later, which changes no token (a block is read at the level it is in).
- THE LAST PASS OF A REQUEST HAS NO STEP END. The executor frees a request that finished in a batch after
  the KV cache manager's update of that batch and BEFORE the batch's step end, so ``on_step_end`` never
  shows a request in the pass it ends in. A request that ends in the pass that prefilled it (one generated
  token) is never shown with committed blocks at all. ``on_request_last_step`` closes this: it is delivered
  when the executor frees a finished request, while the KV cache is still open, with the ``StepInfo`` that
  pass's step end gets, and its default body is ``on_step_end([request], step)``. So a method that decides
  in ``on_step_end`` or ``on_blocks_committed`` needs to know nothing of this order: every committed block
  of every request passes one of its decision points. A method that decides in main's
  ``on_context_step_end`` / ``on_generation_step_end`` (they arrive with the batch, after the request's KV
  cache is closed) overrides ``on_request_last_step`` and does its part for the one request there (as
  ``least_recently_selected`` does). A method that wants NO decision at a request's end overrides
  ``on_request_last_step`` with an empty body. A request that was CANCELLED gets its last step too (the
  executor ends it at the same place, and its blocks stay in the reuse tree). It is NOT delivered for a
  request that failed or timed
  out, that the executor frees to run it again later (a pause under memory pressure, a recompute), or that
  is being handed over to another server (disaggregated serving: from the snapshot of a hand-over until its
  end ``self.kv.is_running(request)`` is False and the request's blocks do not move): such a request gets
  no move. A policy the manager drives itself needs no last step (its step end comes right after the
  manager's commits, before the executor frees anything) and gets none.
- NOTES: something already happened, or the hook runs inside the scheduler's admission / suspend / resume
  path, where a method lowering precision would be an algorithm inside a memory-pressure path, or (main's
  ``on_request_init``, ``on_generation_step_begin`` and ``on_request_finish``) it is no decision point: a
  request of the batch may be in the middle of a step, or is ending whatever became of it. Nothing may
  move in a note, and it is enforced: for the length of a note the calls of ``self.kv`` that move pages
  (``transfer``, ``transfer_reuse``, ``transfer_queued``, ``prefetch``, ``prefetch_reuse``) move nothing,
  answer ``NOT_ALLOWED`` for every block (0 / False) and log one warning that names the hook. Page
  information and the hints stay available in every hook: ``set_retention``, ``set_move_lock`` and
  ``set_pressure_target`` write on pages and move none (the cold-page window marks the kept blocks of a
  request in ``on_generation_step_begin`` and ``on_request_resumed``, both notes, and in ``on_step_end``).
  Remember what you saw and move at the next ``on_step_end``.
- ``StepInfo`` and ``PressureEvent`` are defined once, in this module (``level_policy`` re-exports them).
  ``StepInfo``: ``index`` (passes so far), ``scheduled_batch`` (``context_requests``,
  ``generation_requests``), ``kind`` ("context", "generation" or "mixed") and ``attn_metadata`` (None: main's
  cycle hands a compression manager no attention metadata; a method that needs what attention selected reads
  a block counter).
- What a block's history was is the method's own book-keeping: page information has no age.
  ``on_blocks_committed`` and ``StepInfo.index`` give it (see ``age_out``).

What ``self.kv`` offers
-----------------------

A ``LevelApi`` (``level_policy/level_api.py``); None while the method is not bound, and then no hook is
called (the KV cache estimation build; a model family that cannot build a level the method needs).

- the levels and the transition matrix: ``levels()``, ``transition(src, dst)``, ``transfer_allowed(src,
  dst)``, ``layer_groups()``, ``tokens_per_block``, ``rewind_tail_tokens``;
- page information: ``is_running(request)``, ``num_committed_blocks(request)``,
  ``num_committed_tokens(request)``, ``blocks(request)`` (one row per block: level, status, committed,
  full, priority, ...), ``block_counters(request, name)``, ``reuse_blocks``, ``queued_pages``.
  ``BlockInfo.level`` is a level INDEX (-1: no page); ``transfer`` takes a level NAME;
  ``levels()[index].name`` joins the two. A request is the executor's request object or its id.
  ``self.committed_tokens(request)`` (a helper of the base class) is the committed length whose blocks are
  committed too: the length to count a window at the end of the sequence back from;
- ONE way to move pages on purpose: ``transfer({request: [blocks]}, level)`` -> per request one
  ``TransferResult`` per block (``MOVED``, ``ALREADY_THERE``, ``BUSY``, ``NO_SPACE``, ``NOT_ALLOWED``,
  ``NO_PAGE``). Valid exactly on the cells the method defined. Best effort: what cannot move stays where
  it is and can be asked again at a later step. A block several running requests hold moves for the method
  that asks (``set_move_lock`` keeps a block where it is; off by default);
- hints for the engine's own memory-pressure path: ``set_retention``, ``set_reuse_retention``,
  ``prefetch``.

The codec
---------

The low-precision levels of a manager take ONE codec. Main's provider protocol is asked of the method: the
KV cache manager calls the method's ``create_cold_page_codec(cache_config, runtime_dtype=..., pp_layers=...,
num_kv_heads_per_layer=..., head_dim_per_layer=..., is_draft=...)`` once per native manager it builds.

Which codec is used, the first that applies:

1. the codec object the method's own ``create_cold_page_codec`` returns (an override; THE METHOD'S OWN WINS);
2. else (the default body returns None) the codec of ``self.codec_provider``: the provider the method set in
   its constructor, or, when it set none, the model family's, which the executor's builder puts there (the
   record codec whose pages attention reads in place in the low GPU level).

So a method supplies a codec either by returning a codec object from ``create_cold_page_codec`` or by
setting ``self.codec_provider`` to a provider object of its own. Either way the codec callbacks
(``configure``, ``encode_cold_pages``, ``decode_cold_pages``) live on a separate object that references
neither the method nor a manager and never calls ``self.kv``: the native codec holds that object for as long
as the native manager lives, and it is called while the manager holds its lock. One limit: a low GPU level
is read in place by the model family's reader, which is attached to ``self.codec_provider`` and reads the
family's record format. With a low GPU level a method's own provider is therefore set as
``self.codec_provider`` and is (a subclass of) the family's provider class; a codec of another format is for
layouts whose low-precision levels are all below the GPU.

What is forbidden
-----------------

- Changing the physical KV length (``changes_physical_kv_length`` must stay False): only committed blocks
  change level.
- Making room. A request is admitted when it fits ``gpu.hi`` by itself, and memory pressure is the engine's
  own matter: it never asks a method and never waits for one. No precision decision in a memory-pressure
  path; a method steers pressure only with the hints.
- Moving blocks outside the hooks marked "blocks may move" (``on_step_end``, ``on_blocks_committed``,
  ``on_request_last_step``, ``on_context_step_end``, ``on_generation_step_end``; every other hook is a note,
  where it is refused), and moving a block the next steps still write: keep the last
  ``rewind_tail_tokens`` committed tokens of a request where they are.
- Touching the KV cache manager or its native manager directly: ``self.kv`` is the whole API.
- Being its own codec provider (see "The codec").

How the pieces of main carry it
-------------------------------

Nothing else finds, builds, binds or drives a level method.

==================================================  ==========================================================
main's piece                                        for a level method
==================================================  ==========================================================
config class in ``KvCacheCompressionConfigType``    ``KvLevelMethodConfig`` subclass, named by ``algorithm``
``create_kv_cache_compression_manager``             one branch per algorithm, before the HELIX check
``provides_cold_page_codec = True``                 the object is handed to ``KVCacheManagerV2(
                                                    cold_page_codec_provider=)`` before a pool exists; the
                                                    manager keeps it as ``_level_method``, reads its
                                                    declarations, asks it for its codec and goes on with
                                                    ``codec_provider`` (the family's)
``uses_iteration_lifecycle = True``                 registered as ``KV_CACHE_COMPRESSION_MANAGER``
``bind_kv_cache_managers``                          ``self.kv`` is created; the manager is given
                                                    ``ManagerEvents`` for its notes (for the object it
                                                    was built with as codec provider; a policy bound to a
                                                    manager by hand is driven by that manager until the
                                                    executor's cycle calls it for the first time)
``prepare / update / free_resources``               the executor's cycle; ``update_resources`` adds
                                                    ``on_level_pressure`` and ``on_step_end``,
                                                    ``free_resources`` adds ``on_request_last_step``
``shutdown``                                        drops the manager references
``extra_resource_managers`` (Python only)           a class outside the tree: a ready object under
                                                    ``KV_CACHE_COMPRESSION_MANAGER`` with ``executor_driven =
                                                    True`` set on it. It is bound to a manager that was built
                                                    without it, so it can use the levels and cells that
                                                    manager has, but cannot add levels, cells or a codec
==================================================  ==========================================================

Unit tests
----------

A manager built without an executor has no driver: the test plays the executor's part by hand, as
``test_kv_cache_compression_manager.py`` does for main. ``tests/unittest/_torch/pyexecutor/kv_cache/
test_level_method_interface.py`` has the pattern on the real manager classes: ``_built`` (the arguments, the
method object of main's factory, the export of the derived layout, the family's codec provider on the
object, the manager built with the object) and ``_prefill_pass`` / ``_generation_pass`` (the scheduler side
of a step, ``method.prepare_resources(batch)``, the forward, the manager's own update,
``method.update_resources(batch)``; ``method.free_resources(request)`` before the manager frees a request).
A request that ENDS is played in the executor's order (``test_level_method_last_step.py``): the sampler
finishes it (``request.finish_by(FinishReason.LENGTH, 0)``), the manager's updates of the pass, then
``method.free_resources(request)`` and the manager's ``free_resources(request)``, and only then
``method.update_resources(batch)``, the step end of the pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Sequence, Tuple

from ..pyexecutor.resource_manager import DataType, KVCacheCompressionManager

if TYPE_CHECKING:
    from ..pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from ..pyexecutor.llm_request import LlmRequest
    from ..pyexecutor.scheduler import ScheduledRequests

GPU_HI = "gpu.hi"
GPU_LO = "gpu.lo"


@dataclass(frozen=True)
class StepInfo:
    """What ``on_step_end`` is told about the step that just committed.

    THE one class (``level_policy`` re-exports it): a method receives the same fields whoever drives it.
    The executor's resource cycle gives the compression manager one call per pass, with the whole batch
    and no attention metadata, so ``attn_metadata`` is None there; the manager's own driver (today's
    spelling of a policy in ``kv_cache_config.level_mix``) calls once per context update and once per
    generation update and has the attention metadata of a generation update.
    """

    index: int  # passes (steps) the driver has delivered so far, from 1
    # The batch of the step: an object with ``context_requests`` and ``generation_requests`` (the executor's
    # ``ScheduledRequests``; a stand-in with the two lists under the manager's own driver).
    scheduled_batch: Optional[object] = None
    # "context" (prefill chunks only), "generation" (generation requests only) or "mixed" (both in one pass).
    kind: str = ""
    # The attention metadata of a generation update, when the driver has it; None from the executor's cycle.
    attn_metadata: Optional[object] = None


def step_kind(scheduled_batch: Optional[object]) -> str:
    """``StepInfo.kind`` of a batch: which kinds of requests it holds."""
    context = bool(getattr(scheduled_batch, "context_requests", None))
    generation = bool(getattr(scheduled_batch, "generation_requests", None))
    if context and generation:
        return "mixed"
    return "context" if context else "generation"


@dataclass(frozen=True)
class PressureEvent:
    """What memory pressure, returns and prefetch did since the previous step (``on_level_pressure``; after
    the fact). THE one class (``level_policy`` re-exports it).

    ``exact`` is False while the numbers come from the per-pool-group statistics of the native manager and
    not from its counters per (source, destination, life cycle, cause): a page is then booked to the first
    layer group of its pool group, the destination is the level's pressure target, and pages an algorithm
    moved with ``transfer`` are taken out by count.

    A page whose return level has no room is not put anywhere else (the request's resume fails for that pass,
    as when level 0 is short), so there is nothing like a "fallback" to report.
    """

    # (from level, to level, layer group) -> pages that pressure pushed down.
    moved: Mapping[Tuple[str, str, int], int] = field(default_factory=dict)
    # (level, layer group) -> pages that were dropped there.
    dropped: Mapping[Tuple[str, int], int] = field(default_factory=dict)
    # (level, layer group) -> pages that came up into the level because a request needed them.
    returned: Mapping[Tuple[str, int], int] = field(default_factory=dict)
    exact: bool = False


#: The hooks that are NOTES: something already happened, the hook runs inside the scheduler's admission /
#: suspend / resume path, or (the last three: main's hooks that the executor's cycle delivers) it is no
#: decision point. Nothing may move in them; the level API refuses a move for their length. Every other hook
#: is a decision point: ``on_step_end``, ``on_blocks_committed``, ``on_context_step_end``,
#: ``on_generation_step_end``, ``on_request_last_step``.
NOTE_HOOKS = (
    "on_admission",
    "on_request_resumed",
    "on_request_suspended",
    "on_locks_released",
    "forget_request",
    "on_level_pressure",
    "on_request_init",
    "on_generation_step_begin",
    "on_request_finish",
)


class ManagerEvents:
    """What the KV cache manager tells a level method that the executor drives.

    Four things happen inside the scheduler's pass and are no resource-manager call: a request is admitted,
    resumed, suspended, and a KV cache is closed (also for a first chunk the scheduler gave back, which is
    not a finished request). The manager's level-mix runtime tells them to the object registered with it;
    for an executor-driven method that object is this one. It forwards exactly these events and answers
    nothing for the step hooks, which the executor's cycle delivers to the method itself. It also gives the
    runtime what its state and trace say about the method (its name and counters).
    """

    def __init__(self, method: "LevelMethodExposure") -> None:
        self.method: Optional["LevelMethodExposure"] = method
        # The requests the method was told about (the manager's own admission passed for them). The
        # executor's warm-up requests are never admitted: their KV caches are closed without a word.
        self._known: set = set()
        self._closing: Optional[int] = None  # the known request whose KV cache is being closed

    def _note(self, hook: str, *args, **kwargs):
        """Deliver a note hook to the method: nothing may move for the length of the call (the level API
        answers NOT_ALLOWED and warns once, naming the hook)."""
        method = self.method
        tell = getattr(method, hook, None)
        if tell is None:
            return None
        guard = getattr(getattr(method, "kv", None), "in_note", None)
        if guard is None:
            return tell(*args, **kwargs)
        with guard(hook):
            return tell(*args, **kwargs)

    # ---- what the runtime reads ----

    @property
    def config(self) -> object:
        return getattr(self.method, "config", None)

    @property
    def kv(self) -> Optional[object]:
        return None if self.method is None else self.method.kv

    @property
    def executor_driven(self) -> bool:
        return True

    @property
    def _source(self) -> Optional[object]:
        # The runtime notes a generation step to a counter source no bound policy owns.
        return getattr(self.method, "_source", None)

    def stats(self) -> Dict[str, Any]:
        method = self.method
        if method is None:
            return {}
        stats = dict(method.stats())
        stats.update(method.driver_stats())
        stats["executor_last_steps"] = method.last_steps  # finished requests that got their last decision point
        return stats

    # ---- the step hooks: the executor's cycle delivers them to the method ----

    def on_request_init(self, request: object, **kwargs) -> None:
        # (The executor's cycle delivers on_request_init to the method.) The manager knows the request now.
        self._known.add(int(request.py_request_id))

    def on_step_end(self, requests: Sequence[object], step: Optional[object] = None, **kwargs) -> None:
        pass

    def on_generation_step_end(self, scheduled_batch: object, **kwargs) -> None:
        pass

    # (``on_level_pressure`` is set to the base class's own when the first object is created, see
    # ``LevelMethodExposure._tell_manager_events_only``.)

    # ---- the four events of the scheduler's pass ----

    def on_admission(self, request: object, info: object, **kwargs) -> bool:
        self._known.add(int(request.py_request_id))
        if getattr(self.method, "on_admission", None) is None:
            return True
        return bool(self._note("on_admission", request, info, **kwargs))

    def on_request_resumed(self, request: object, **kwargs) -> None:
        self._note("on_request_resumed", request, **kwargs)

    def on_request_suspended(self, request: object, **kwargs) -> None:
        self._note("on_request_suspended", request, **kwargs)

    def on_locks_released(self, request_id: Optional[int] = None, reason: str = "", **kwargs) -> None:
        if reason == "closed":
            # Only for a request the method was told about (forget_request, just before, decided).
            closing, self._closing = self._closing, None
            if request_id is None or closing != int(request_id):
                return
        self._note("on_locks_released", request_id, reason, **kwargs)

    def on_request_finish(self, request: object, **kwargs) -> None:
        # The manager closes the KV cache. ``on_request_finish`` itself is the executor's (free_resources).
        self.forget_request(int(request if isinstance(request, int) else request.py_request_id))

    def forget_request(self, request_id: int) -> None:
        """The manager closes the KV cache of ``request_id``. Told to the method once (the default
        ``on_request_finish`` of an executor-driven method does not forget: this call does), and only for a
        request the method was told about: not for a KV cache that never passed admission (the executor's
        warm-up requests)."""
        request_id = int(request_id)
        self._closing = None
        if request_id not in self._known:
            return
        self._known.discard(request_id)
        self._closing = request_id
        self._note("forget_request", request_id)


class LevelMethodExposure(KVCacheCompressionManager):
    """Main's side of a level method: a ``KVCacheCompressionManager`` with both capability flags.

    ``KvLevelPolicy`` (``level_policy/base.py``) derives from this class and adds the decision points; an
    algorithm subclasses ``KvLevelPolicy``. See the module docstring for the author's guide.
    """

    #: Registered as ``ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER``, bound and driven by the executor.
    uses_iteration_lifecycle = True
    #: Handed to ``KVCacheManagerV2(cold_page_codec_provider=)`` before any pool exists.
    provides_cold_page_codec = True
    #: What the KV cache manager and the executor's builder recognise a level method by (no import needed).
    is_level_method = True
    #: The level(s) the attention kernels write new tokens to. Always gpu.hi; any other value is reserved and
    #: refused at bind.
    kernel_writes: Tuple[str, ...] = (GPU_HI,)
    #: The level(s) attention reads. ``(GPU_HI, GPU_LO)`` needs a reader of gpu.lo on the manager.
    kernel_reads: Tuple[str, ...] = (GPU_HI,)
    #: The method's own default shares: hardware name ("gpu", "host", "disk") -> the low-precision share of
    #: that hardware's KV budget. What the user writes in ``kv_cache_config.level_mix`` pins a share; a
    #: hardware that is missing or None here takes the layout's own (0.7 of the GPU; the host and the disk
    #: follow the GPU's share). A method whose default is a rule overrides ``default_shares``.
    default_lo_fraction: Mapping[str, Optional[float]] = {}

    def __init__(self, config, *, pretrained_config=None) -> None:
        super().__init__(config, pretrained_config=pretrained_config)
        #: The level API; None = not bound to a manager with a level table: no hook is called.
        self.kv: Optional[object] = None
        #: The codec provider of the low-precision levels (main's provider protocol, on an object of its
        #: own). The executor's builder sets it to the model family's provider when the constructor left it
        #: None; a method that sets its own here keeps it. None on a manager = the lossless default for
        #: every level below level 0.
        self.codec_provider: Optional[object] = None
        #: True when the executor's resource cycle is the driver of the step hooks (the manager then tells
        #: only its four events): for the object a manager was built with, from main's bind on; for any
        #: bound object, from the first call of the cycle on; set it before the bind for an object that
        #: comes through ``extra_resource_managers``.
        self.executor_driven = False
        self._passes = 0  # executor passes seen (update_resources calls of a bound method)
        #: Finished requests that were given their last decision point (``on_request_last_step``).
        self.last_steps = 0
        self._cycle_calls = {"prepare_resources": 0, "update_resources": 0, "free_resources": 0}
        self._pressure_events = 0
        self._manager_events: Optional[ManagerEvents] = None

    # ---- the default shares of the levels ----

    def default_shares(self, manager: "KVCacheManagerV2") -> Mapping[str, Optional[float]]:
        """The method's default shares for ``manager`` (``default_lo_fraction``'s shape), asked when the
        manager decides its levels. A method whose default is a rule of its own parameters and of what the
        manager knows (tokens per block, the typical request of the deployment) overrides this, as main
        derives its pool split from ``kv_cache_config.avg_seq_len`` when ``pool_ratio`` is not given.

        The default body: ``default_lo_fraction``, with ONE rule on top for a method that builds gpu.lo:
        first the longest request the configuration allows must fit gpu.hi by itself (admission asks that of
        every request, and a low GPU level adds nothing to it), so gpu.lo takes no more than what that
        request leaves of the GPU KV budget (``share_left_by_the_longest_request``), and at least
        ``MIN_DEFAULT_GPU_LO_SHARE``. That is the plan; when the pools are built the manager checks it
        against the pages gpu.hi really has and gives gpu.hi more where it is short
        (``level_mix_wiring.fit_default_shares``, for the default of every method object)."""
        declared = dict(self.default_lo_fraction or {})
        fixed = declared.get("gpu")
        if not fixed or getattr(manager, "is_estimating_kv_cache", False):
            return declared
        rest, _longest = share_left_by_the_longest_request(manager)
        if rest is not None and rest < float(fixed):
            declared["gpu"] = max(MIN_DEFAULT_GPU_LO_SHARE, rest)
        return declared

    # ---- the codec (main's provider protocol): by default the model family's ----

    def create_cold_page_codec(
        self,
        cache_config: object,
        *,
        runtime_dtype: DataType,
        pp_layers: Sequence[int],
        num_kv_heads_per_layer: Sequence[int],
        head_dim_per_layer: Sequence[int],
        is_draft: bool = False,
    ) -> Optional[object]:
        """Main's provider protocol: the KV cache manager asks the method it was handed, once per native
        manager it builds, for the codec of its low-precision levels.

        Returns:
            The method's OWN codec object (what ``create_python_cold_page_codec`` returns for a separate
            callbacks object), which the manager then uses; or None (this default body): the manager takes
            the codec of ``self.codec_provider``, the model family's.
        """
        return None

    # ---- binding: the executor calls bind_kv_cache_managers after the managers exist ----

    def _bind_as_level_method(self, kv_cache_manager: "KVCacheManagerV2") -> bool:
        """Main's bind of a level method, called by ``KvLevelPolicy.bind_kv_cache_managers`` after main's own
        body. True when ``kv_cache_manager`` was built with this object as its codec provider (main's
        hand-over: it is the manager's level method), or when ``executor_driven`` was set on the object
        before the bind (main's second door, ``extra_resource_managers``): the bind is done here and the
        executor's resource cycle is the driver from the start. False for a policy that is bound to a
        manager by hand; that one is driven by the manager until the executor's cycle calls it for the first
        time.

        A manager that built no level table (the KV cache estimation build, a model family that runs with
        main's tiers only, the switch turned off) leaves the method inactive: ``self.kv`` stays None and no
        hook is called.

        Raises:
            ValueError: A level the method requires is not built, a transfer it requires is not a cell an
                algorithm may take, a block counter it reads is not registered, or it declares kernel reads
                or writes this version cannot serve.
        """
        if getattr(kv_cache_manager, "_level_method", None) is not self and not self.executor_driven:
            return False
        from tensorrt_llm.logger import logger

        from ..pyexecutor.kv_cache.level_mix_method import method_low_levels

        name = getattr(self.config, "algorithm", type(self).__name__)
        self.executor_driven = True
        has_level_table = getattr(kv_cache_manager, "_level_mix", None) is not None
        if not has_level_table:
            # The manager runs main's cache tiers. A method that declares a low-precision level, or reads
            # one, has nothing to work on there; one that declares none (it only observes, or steers the
            # engine's own memory pressure with retention hints) runs on main's tiers as they are.
            estimating = bool(getattr(kv_cache_manager, "is_estimating_kv_cache", False))
            needs = method_low_levels(self) or tuple(level for level in self.kernel_reads if level != GPU_HI)
            if estimating or needs:
                self.kv = None
                why = (
                    "the KV cache estimation build keeps one GPU cache level"
                    if estimating
                    else f"it built no level table and the method needs {list(needs)} (the model family "
                    "runs with main's cache tiers, or level-mix is off)"
                )
                logger.info(
                    f"Level method {name!r} ({type(self).__name__}) is inactive on "
                    f"{type(kv_cache_manager).__name__}: {why}; no hook is delivered"
                )
                return True
        if tuple(self.kernel_writes) != (GPU_HI,):
            raise ValueError(
                f"level method {name!r} declares kernel_writes={tuple(self.kernel_writes)!r}; new tokens are "
                f"written to {GPU_HI} only in this version (writing a low-precision level directly is reserved)."
            )
        runtime = getattr(kv_cache_manager, "_level_mix_mover", None)
        if GPU_LO in tuple(self.kernel_reads) and getattr(runtime, "reader", None) is None:
            raise ValueError(
                f"level method {name!r} declares kernel_reads={tuple(self.kernel_reads)!r}, but "
                f"{type(kv_cache_manager).__name__} attached no reader of {GPU_LO}."
            )
        from .level_policy.level_api import ManagerLevelApi

        if getattr(self, "_source", "no selection source") is None:
            # A method that reads the selection of sparse attention and was built without a source (main's
            # factory passes none) takes the one the manager's reader made for its runtime. Where the level API
            # registers the selection as the block counter "selected", the method's own bind takes it there.
            made = getattr(runtime, "_selection_source", None)
            if made is not None:
                self._source = made
        api = ManagerLevelApi(kv_cache_manager)
        self.bind_level_api(api)  # KvLevelPolicy: the checks of the declarations, then self.kv = api
        if not self._registered_with(kv_cache_manager):
            api.register_policy(self)
        self._tell_manager_events_only()
        levels = ", ".join(info.name for info in api.levels())
        logger.info(
            f"Level method {name!r} ({type(self).__name__}) is the executor's KV-cache compression manager "
            f"(ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER), bound to {type(kv_cache_manager).__name__} "
            f"(levels {levels}"
            + ("" if has_level_table else "; main's cache tiers: the method declares no low-precision level")
            + "). Delivered by the executor's resource cycle: on_request_init, on_generation_step_begin, "
            "on_level_pressure, on_step_end, on_blocks_committed, on_context_step_end, "
            "on_generation_step_end, on_request_last_step (a request that finished: its last decision "
            "point, before its KV cache is closed), on_request_finish. "
            "Blocks may move in on_step_end, on_blocks_committed, on_context_step_end, "
            "on_generation_step_end and on_request_last_step; every other hook is a note (the level API "
            "refuses a move in it): on_request_init, on_generation_step_begin, on_level_pressure, "
            "on_request_finish, and what the KV cache manager tells: on_admission, on_request_resumed, "
            "on_request_suspended, on_locks_released, forget_request"
        )
        return True

    def bind_level_api(self, api: object) -> None:
        """Start using ``api`` (``KvLevelPolicy`` checks the declarations first)."""
        self.kv = api

    def _registered_with(self, kv_cache_manager: "KVCacheManagerV2") -> bool:
        """Whether the manager's level-mix runtime already delivers its events to this object."""
        hooks = getattr(kv_cache_manager, "_level_hooks", None)
        if any(policy is self for policy in getattr(hooks, "policies", ())):
            return True
        return getattr(getattr(kv_cache_manager, "_level_mix_mover", None), "policy", None) is self

    def _tell_manager_events_only(self) -> None:
        """Give the manager's runtime ``ManagerEvents`` in place of this object: the executor's cycle delivers
        the step hooks, so the runtime must only forward the four events of the scheduler's pass."""
        manager = self.kv_cache_manager
        if manager is None or self.kv is None or self._manager_events is not None:
            return
        from .level_policy.base import KvLevelPolicy

        if getattr(ManagerEvents, "on_level_pressure", None) is None:
            # The runtime polls the pressure counters for a policy that overrides on_level_pressure. The method
            # polls them itself (update_resources), so its events object must not count as one.
            ManagerEvents.on_level_pressure = KvLevelPolicy.on_level_pressure
        events = ManagerEvents(self)
        swapped = False
        policies = getattr(getattr(manager, "_level_hooks", None), "policies", None)
        if policies is not None:
            for index, policy in enumerate(policies):
                if policy is self:
                    policies[index] = events
                    swapped = True
        runtime = getattr(manager, "_level_mix_mover", None)
        if runtime is not None and getattr(runtime, "policy", None) is self:
            runtime.set_level_policy(events)
            swapped = True
        if not swapped:
            self.kv.register_policy(events)
        self._manager_events = events

    def _driven_by_the_executor(self) -> None:
        """The executor's resource cycle called: it is the driver from now on (also for an object that came
        through ``extra_resource_managers`` and was bound to a built manager)."""
        if not self.executor_driven:
            self.executor_driven = True
            self._tell_manager_events_only()

    def shutdown(self) -> None:
        """Before the KV cache managers are shut down (``KvCacheCreator.teardown_managers``)."""
        events = self._manager_events
        if events is not None:
            # The manager's runtime stops telling this method its events.
            manager = self.kv_cache_manager
            policies = getattr(getattr(manager, "_level_hooks", None), "policies", None)
            if policies is not None:
                policies[:] = [policy for policy in policies if policy is not events]
            runtime = getattr(manager, "_level_mix_mover", None)
            if runtime is not None and getattr(runtime, "policy", None) is events:
                runtime.set_level_policy(None)
            events.method = None
            self._manager_events = None
        self.kv = None
        self.kv_cache_manager = None
        self.draft_kv_cache_manager = None
        reported = getattr(self, "_reported_blocks", None)
        if reported is not None:
            reported.clear()

    # ---- the executor's cycle: main's three calls. update_resources adds the step end, free_resources the
    #      last decision point of a request that finished ----

    def _deliver_note(self, hook: str, *args) -> None:
        """Deliver one of main's hooks that is no decision point (``on_request_init``,
        ``on_generation_step_begin``, ``on_request_finish``) as a NOTE: for its length the level API moves
        nothing, answers NOT_ALLOWED and warns once, naming the hook."""
        guard = getattr(self.kv, "in_note", None)
        if guard is None:
            getattr(self, hook)(*args)
            return
        with guard(hook):
            getattr(self, hook)(*args)

    def prepare_resources(self, scheduled_batch: "ScheduledRequests") -> None:
        if self.kv is None:
            return
        self._driven_by_the_executor()
        self._cycle_calls["prepare_resources"] += 1
        # Main's body (KVCacheCompressionManager.prepare_resources): on_request_init per first prefill chunk,
        # then on_generation_step_begin; each delivered as a note. The forward of the previous batch may be
        # in flight here (the overlap loop prepares batch N + 1 before batch N is processed), so nothing may
        # move.
        for request in scheduled_batch.context_requests:
            if request.is_first_context_chunk:
                self._deliver_note("on_request_init", request)
        self._deliver_note("on_generation_step_begin", scheduled_batch)

    def update_resources(
        self,
        scheduled_batch: "ScheduledRequests",
        attn_metadata: Optional[object] = None,
        kv_cache_dtype_byte_size: Optional[float] = None,
    ) -> None:
        if self.kv is None:
            return
        self._driven_by_the_executor()
        self._cycle_calls["update_resources"] += 1
        self._passes += 1
        runtime = getattr(self.kv_cache_manager, "_level_mix_mover", None)
        moved_before = int(getattr(runtime, "pages_moved", 0) or 0)
        if self._listens_to_pressure():
            event = self.pressure_event()  # polled counters; None when nothing changed
            if event is not None:
                self._pressure_events += 1
                guard = getattr(self.kv, "in_note", None)
                if guard is None:
                    self.on_level_pressure(event)
                else:
                    with guard("on_level_pressure"):  # a note: nothing may move
                        self.on_level_pressure(event)
        running = [
            request
            for request in scheduled_batch.all_requests()
            if not request.is_dummy_request and self.kv.is_running(request)
        ]
        self.on_step_end(
            running,
            step=StepInfo(
                index=self._passes,
                scheduled_batch=scheduled_batch,
                kind=step_kind(scheduled_batch),
                attn_metadata=None,  # main's cycle hands a compression manager no attention metadata
            ),
        )
        # main: on_context_step_end (the requests whose last chunk ran), on_generation_step_end
        super().update_resources(scheduled_batch, attn_metadata, kv_cache_dtype_byte_size)
        moved_now = int(getattr(runtime, "pages_moved", 0) or 0) - moved_before
        if moved_now and runtime is not None:
            # The runtime keeps the state and the trace of the levels: one record per pass that moved pages.
            runtime.record(moved_now, attn_metadata)

    def free_resources(self, request: "LlmRequest") -> None:
        if self.kv is None:
            return
        self._driven_by_the_executor()
        self._cycle_calls["free_resources"] += 1
        if self._gets_last_step(request):
            # The executor frees a finished request after the KV cache manager's update of the pass it ended
            # in and BEFORE that pass's step end (update_resources), which therefore never shows it. Its KV
            # cache is still open here (main frees the compression manager first): the request's last
            # decision point, with what that step end would have shown.
            self.last_steps += 1
            self.on_request_last_step(request, self._last_step_info(request))
        # Main's body (KVCacheCompressionManager.free_resources): on_request_finish, delivered as a note (it
        # comes for every request that is freed, also one that was cancelled, failed or paused: no decision
        # point; a request that finished had its last one just above). The KV cache manager closes the
        # request's KV cache right after (main frees the compression manager first) and tells forget_request
        # then, once.
        self._deliver_note("on_request_finish", request)

    def _gets_last_step(self, request: "LlmRequest") -> bool:
        """Whether the executor frees ``request`` because it FINISHED and the method may still decide about
        its blocks.

        Finished: generation is complete and every beam ended by its end token, a stop word or its length;
        or, on a context server of disaggregated serving, the hand-over of the request has completed (its
        prompt is computed and every byte is written to the generation server: the hold of the hand-over
        ended there, ``disaggregation/resource/levels.py: end_handover``), so that what the snapshot kept
        in level 0 can be lowered for the requests that reuse the prompt on this server.
        Also a request that was CANCELLED: the executor ends it where it ends a finished one (after the KV
        cache manager's update of the pass, before the step end), its blocks stay in the reuse tree, and a
        policy the manager drives has decided about them by then; without the last step the two spellings
        of one method would leave them at different levels (and the cold-page window would leave every block
        of a prompt that was cancelled in its prefill pass marked). Not a request that failed or timed out
        (it gets no move), and not one the executor
        frees to run it again later (a pause under memory pressure, a recompute: a move there would be an
        algorithm lowering precision inside a memory-pressure path). And the level API says the request is
        running: its KV cache is open and active, and it is not being handed over to another server
        (disaggregated serving: from the snapshot of a hand-over until its end ``is_running`` is False, the
        ONE condition that keeps the blocks of such a request where they are).
        """
        if getattr(request, "is_dummy_request", False) or getattr(request, "is_dummy", False):
            return False
        if getattr(request, "is_disagg_context_complete_state", False) is True:
            return bool(self.kv.is_running(request))
        if getattr(request, "is_generation_complete_state", False) is not True:
            return False
        if (
            getattr(request, "is_finished_without_error", False) is not True
            and getattr(request, "is_finished_due_to_cancellation", False) is not True
        ):
            return False
        return bool(self.kv.is_running(request))

    def _last_step_info(self, request: "LlmRequest") -> StepInfo:
        """The ``StepInfo`` of the pass ``request`` ended in, as the step end of that pass (which comes right
        after, without this request) is told it: the same index; the batch as two lists that hold this one
        request, in the list it was last scheduled in (a request that sampled once ended in the pass of its
        last prefill chunk)."""
        generation = int(getattr(request, "py_decoding_iter", 0) or 0) > 1
        # The executor's own batch type, as every other step end of the cycle gets it (a method may call
        # step.scheduled_batch.all_requests()).
        from ..pyexecutor.scheduler import ScheduledRequests

        batch = ScheduledRequests()
        if generation:
            batch.generation_requests.append(request)
        else:
            batch.context_requests_last_chunk.append(request)
        return StepInfo(
            index=self._passes + 1,
            scheduled_batch=batch,
            kind="generation" if generation else "context",
            attn_metadata=None,
        )

    # ---- the hooks this class delivers itself (KvLevelPolicy gives them their documented defaults) ----

    def on_step_end(self, requests: Sequence["LlmRequest"], step: Optional[StepInfo] = None, **kwargs) -> None:
        """Every pass, after the commits, with the running requests of the pass. Blocks may move."""

    def on_level_pressure(self, event: PressureEvent, **kwargs) -> None:
        """After a pass in which pressure, a return or a prefetch moved pages. A note: nothing may move."""

    def on_request_last_step(self, request: "LlmRequest", step: Optional[StepInfo] = None, **kwargs) -> None:
        """The last decision point of a request that finished, while its KV cache is still open. Blocks may
        move. The default is a step end for this one request."""
        self.on_step_end([request], step)

    def stats(self) -> Dict[str, Any]:
        """Counters of the method for the manager's level state and trace."""
        return {}

    def driver_stats(self) -> Dict[str, Any]:
        """Who drives the method and how often, for the manager's level state and trace."""
        return {
            "policy_class": type(self).__name__,
            "policy_driver": "executor" if self.executor_driven else "manager",
            "executor_passes": self._passes,
            "executor_prepare_calls": self._cycle_calls["prepare_resources"],
            "executor_free_calls": self._cycle_calls["free_resources"],
            "pressure_events": self._pressure_events,
        }

    # ---- polled pressure counters ----

    def _listens_to_pressure(self) -> bool:
        from .level_policy.base import KvLevelPolicy

        return type(self).on_level_pressure not in (
            LevelMethodExposure.on_level_pressure,
            KvLevelPolicy.on_level_pressure,
        )

    def pressure_event(self) -> Optional[PressureEvent]:
        """What pressure, returns and prefetch did since the previous call; None when nothing changed.

        Read from the native manager after the fact (the engine never calls a method from inside an
        eviction), by the hook delivery of the manager this method is bound to (``LevelHooks``): the native
        counters by (source, destination, life cycle, cause) where the level API uses the general native
        calls, else the differences of the per-pool-group statistics (``exact`` False).
        """
        hooks = getattr(self.kv_cache_manager, "_level_hooks", None)
        poll = getattr(hooks, "_pressure_event", None)
        return None if poll is None else poll()


#: The least share of the GPU KV budget the default shares of a level method give gpu.lo. When the longest
#: request the configuration allows leaves less, the budget cannot give that request and a gpu.lo: gpu.lo
#: takes this share, the longest request is what gpu.hi then holds, and the start-up says so in one sentence
#: (``level_mix_wiring.fit_default_shares``).
MIN_DEFAULT_GPU_LO_SHARE = 0.1
#: What the plan of the default shares adds to the longest request when it sets gpu.hi's bytes aside for it:
#: this share of its tokens (a large deployment then fits at the first build of the pools; the check against
#: the built pools is what guarantees it, so the plan gives nothing of gpu.lo away for a small one).
_LONGEST_REQUEST_MARGIN = 0.02


def share_left_by_the_longest_request(manager: "KVCacheManagerV2") -> tuple:
    """``(share of the GPU KV budget that is left when gpu.hi holds the longest request, that request's
    tokens)``; ``(None, 0)`` for a manager that does not know its GPU KV budget (one built without the
    level-mix decision of ``KVCacheManagerV2.__init__``).

    The plan every level method's default shares start from. The bytes are the manager's own answer for "the
    GPU quota that holds this many tokens" (``_gpu_quota_for_max_tokens``: every pool group, the fixed
    regions, the utilisation a resume may reach), for the longest request (the manager's ``max_seq_len``) with
    two percent on top (whole blocks), the tokens every allocation adds and two blocks of slack. What the
    pools then lose to their allocation units is not in it: the manager measures the built gpu.hi and corrects
    the share (``level_mix_wiring.fit_default_shares``).
    """
    quota = getattr(manager, "_level_mix_gpu_quota", None)
    longest = int(getattr(manager, "max_seq_len", 0) or 0)
    quota_for = getattr(manager, "_gpu_quota_for_max_tokens", None)
    if not quota or longest <= 0 or quota_for is None:
        return None, 0
    per_block = max(1, int(manager.tokens_per_block))
    kv_cache_config = getattr(manager, "_level_mix_kv_cache_config", None)
    utilisation = float(getattr(kv_cache_config, "max_util_for_resume", 1.0) or 1.0)
    extra = int(getattr(manager, "_kv_alloc_extra_tokens", 0) or 0) + 2 * per_block
    padded = -(-(longest + int(longest * _LONGEST_REQUEST_MARGIN)) // per_block) * per_block
    needed = int(quota_for(padded + extra, utilisation))
    return max(0.0, 1.0 - needed / float(quota)), longest


def method_cells(method: object) -> Dict[Tuple[str, str], str]:
    """The cells of the transition matrix a level method defines: the pairs it calls ``transfer`` on
    (``requires_transfers``, as algorithm cells), then its ``transition_overrides``."""
    cells = {(str(src), str(dst)): "algorithm" for src, dst in getattr(method, "requires_transfers", ())}
    for (src, dst), kind in dict(getattr(method, "transition_overrides", {}) or {}).items():
        cells[(str(src), str(dst))] = str(getattr(kind, "value", kind))
    return cells


def with_method_cells(settings: object, method: Optional[object]) -> object:
    """The level-mix settings of a plan with the cells the manager's level method declares on its class
    (the method object exists before the manager builds its levels: it is the codec provider). The user's
    ``rules.transitions`` win. Settings without the matrix fields are returned as they are."""
    cells = method_cells(method) if method is not None else {}
    if not cells or not hasattr(settings, "policy_cells"):
        return settings
    from dataclasses import replace

    merged = {f"{src}->{dst}": kind for (src, dst), kind in cells.items()}
    for pair, kind in dict(getattr(settings, "policy_cells", {}) or {}).items():
        merged.setdefault(str(pair) if isinstance(pair, str) else f"{pair[0]}->{pair[1]}", str(kind))
    return replace(settings, policy_cells=merged)
