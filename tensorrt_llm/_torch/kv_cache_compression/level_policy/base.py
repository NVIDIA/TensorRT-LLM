# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Base class of the level policies of KV cache manager v2: one method per decision point."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Sequence, Tuple

from ..level_method import LevelMethodExposure, PressureEvent, StepInfo  # the two classes are defined once, there
from .level_api import LevelApi, ManagerLevelApi, RequestRef, request_id_of

if TYPE_CHECKING:
    from ...pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from ...pyexecutor.llm_request import LlmRequest


@dataclass(frozen=True)
class AdmissionInfo:
    """What ``on_admission`` is told about a new request (the engine's own admission has passed)."""

    prompt_tokens: int
    # Tokens of the prompt found in the reuse tree, by the level name their page was at when the match
    # was taken (the coldest page of a block counts).
    reused_tokens_by_level: Mapping[str, int] = field(default_factory=dict)
    vetoes_so_far: int = 0  # how often policies answered False for this request already


class KvLevelPolicy(LevelMethodExposure):
    """The decision points of the cache levels, with the engine's own behaviour as the default.

    Every method below is one decision point. The default bodies do nothing beyond what the engine does
    today (``on_admission`` answers True, ``on_step_end`` reports new commits to ``on_blocks_committed``,
    ``on_request_last_step`` is a step end for the one request that finished, ``on_request_finish`` forgets
    the request), require no level and hold no precision logic: a manager
    driven by this class behaves exactly as one without a policy. An algorithm (mixed precision, the hot /
    cold method, anything from the KV cache compression layer) subclasses it, overrides the decision points
    it needs, and acts only through ``self.kv``, a :class:`LevelApi`: page information, ``transfer`` (valid
    exactly on the transition-matrix entries an algorithm may take), and the priority / retention hints.

    Memory pressure and the return of a page to a request are NOT decision points: they stay the engine's
    (the PRESSURE and RETURN entries of the transition matrix). The engine admits a request when it fits
    gpu.hi by itself and handles memory pressure as it does without a low-precision level; it never asks a
    policy for room and never waits for one, except in ``on_admission`` of a policy the user chose. So every
    move is best effort: what cannot move stays where it is. A policy steers pressure only with the hints
    and learns what it did afterwards (``on_level_pressure``).

    A NEW METHOD is written and exposed as ``kv_cache_compression/level_method.py`` (the author's guide)
    says: a config class in ``kv_cache_compression_config``, one branch of main's factory, a subclass of
    this class; the executor's resource cycle then drives it. What each hook receives and the order in
    which the hooks of a request arrive are in that guide's table. In short, for a request's first pass:

    ============================  ====================================================================
    ``on_admission(request, info)``  told by the KV cache manager in the scheduler's pass, after the
                                  engine's own admission passed: the FIRST hook a method hears of a
                                  request (before ``on_request_init``). A note
    ``on_request_resumed(request)``  the manager, same pass: the KV cache is active. A note
    ``on_request_init(request)``  the executor's ``prepare_resources`` (main's hook), first prefill chunk
    ``on_generation_step_begin``  the same call, every pass
    ``on_level_pressure(event)``  the executor's ``update_resources``, when the polled counters changed.
                                  A note
    ``on_step_end(requests, step)``  the same call, every pass: BLOCKS MAY MOVE; the default reports new
                                  commits to ``on_blocks_committed(request, first, last)``
    ``on_context_step_end``, ``on_generation_step_end``  main's two hooks, after it; blocks may move
    ``on_request_suspended(request)`` then ``on_locks_released(id, "suspended")``  the manager. Notes
    ``on_request_last_step(request, step)``  the executor's ``free_resources``, for a request that
                                  FINISHED or was cancelled (not failed, paused or being handed over), while
                                  its KV cache is still open: its LAST DECISION POINT, BLOCKS MAY MOVE.
                                  The step end of the pass a request ends in comes after the request
                                  was freed and never shows it; this hook does, with the same
                                  ``StepInfo``. The default calls ``on_step_end([request], step)``
    ``on_request_finish(request)``  the executor's ``free_resources`` (main's hook), before the pages go
    ``forget_request(id)`` then ``on_locks_released(id, "closed")``  the manager closes the KV cache:
                                  once per request the method was told about. Notes
    ============================  ====================================================================

    In a note nothing may move (the hook runs inside the scheduler's admission / suspend / resume path, or
    after the fact): the level API answers a move with ``NOT_ALLOWED`` there.

    A method that decides in ``on_step_end`` / ``on_blocks_committed`` sees every committed block of every
    request at one of its decision points and needs to know nothing of the executor's order: a request's
    passes arrive as step ends, and its last pass (also when that is the pass that prefilled it) as
    ``on_request_last_step``, whose default is that same step end for the one request.

    TODAY'S SPELLING ONLY (a policy written in ``kv_cache_config.level_mix.mode`` / ``policy`` with no
    ``kv_cache_compression_config``, and a policy bound to a manager by hand): the level-mix runtime of the
    manager creates the policy (``register_level_policy`` is its registry) and drives it itself, once per
    context update and once per generation update; ``on_request_init`` then comes from the manager, before
    ``on_admission``, and ``on_request_finish`` is the closing of the KV cache. That driver and the registry
    go when today's spelling becomes an alias of the method object; do not write a new method against them.
    """

    # Main's two capability flags are both True for a level method (LevelMethodExposure, a
    # KVCacheCompressionManager): the object main's factory builds for kv_cache_compression_config is handed
    # to the KV cache manager as its codec provider (where the manager reads the method's declarations) AND
    # registered as the executor's KV-cache compression manager, whose resource cycle then delivers the
    # step hooks. See kv_cache_compression/level_method.py (the author's guide).
    #: Levels that must be built for the policy to make sense (the base class needs none).
    requires_levels: Tuple[str, ...] = ()
    #: Level pairs the policy moves pages along with ``transfer``: the cells the policy DEFINES. A manager
    #: built from a configuration that names the policy generates its matrix with them (algorithm cells; a
    #: cell memory pressure also uses becomes BOTH); a policy bound to a built manager declares them then.
    #: Binding fails when a pair cannot be an ALGORITHM / BOTH entry (the user's rules set it otherwise).
    requires_transfers: Tuple[Tuple[str, str], ...] = ()
    #: Matrix entries the policy asks for, ``{(from, to): kind}``; applied when the manager is built from a
    #: configuration that names the policy. The user's ``rules.transitions`` win.
    transition_overrides: Mapping[Tuple[str, str], str] = {}
    #: Names of the block counters (``LevelApi.block_counters``) the policy reads; a counter that is
    #: created on demand starts counting when the policy is bound.
    uses_block_counters: Tuple[str, ...] = ()

    def __init__(self, config, *, pretrained_config=None, model_engine=None) -> None:
        if config.changes_physical_kv_length:
            # The base class copies this flag to the manager, where it switches off the commit of
            # generated blocks. Only committed blocks can change level.
            raise ValueError("a KV level policy must not change the physical KV length.")
        super().__init__(config, pretrained_config=pretrained_config)
        self.model_engine = model_engine
        self.kv: Optional[LevelApi] = None
        # Request id -> committed blocks already reported through on_blocks_committed.
        self._reported_blocks: Dict[int, int] = {}
        # The default on_step_end only looks at the requests when a subclass listens to the commits.
        self._reports_commits = type(self).on_blocks_committed is not KvLevelPolicy.on_blocks_committed

    # ---- binding ----

    def bind_kv_cache_managers(
        self,
        kv_cache_manager: "KVCacheManagerV2",
        draft_kv_cache_manager: Optional["KVCacheManagerV2"] = None,
    ) -> None:
        """Bind to a manager the compression-manager way: the policy gets a level API over it and the
        manager delivers its decision points from now on. Works on any ``KVCacheManagerV2``."""
        super().bind_kv_cache_managers(kv_cache_manager, draft_kv_cache_manager)
        if self._bind_as_level_method(kv_cache_manager):
            # Main's hand-over: the manager was built with this object as its codec provider, so the
            # executor's resource cycle drives it (LevelMethodExposure); the bind is done.
            return
        # The draft manager builds no low-precision GPU level in this version: nothing to bind.
        self.bind_level_api(ManagerLevelApi(kv_cache_manager))

    def bind_level_api(self, api: LevelApi) -> None:
        """Check what the policy requires against the levels and the transition matrix, then start using
        ``api``.

        Raises:
            ValueError: A required level is not built, a required transfer is not an entry an algorithm
                may take, or a block counter the policy reads is not registered.
        """
        built = [info.name for info in api.levels()]
        name = getattr(self.config, "name", type(self).__name__)
        missing = [level for level in self.requires_levels if level not in built]
        if missing:
            raise ValueError(f"level policy {name!r} needs level(s) {missing}, but level_mix built {built}.")
        for src, dst in self.requires_transfers:
            # A policy defines the cells it moves pages along. Named by the configuration, they are in the
            # matrix already; bound to a built manager, the policy declares them now.
            declare = getattr(api, "define_transfer", None)
            if not api.transfer_allowed(src, dst) and not (declare is not None and declare(src, dst)):
                kind = api.transition(src, dst)[0] if src in built and dst in built else "not built"
                raise ValueError(
                    f"level policy {name!r} moves blocks from {src} to {dst}, but level_mix does not allow "
                    f"that transfer: the transition matrix has it as {kind!r}, and an algorithm may only take "
                    "an 'algorithm' or 'both' entry (kv_cache_config.level_mix.rules.transitions)."
                )
        self.kv = api
        for counter in self.uses_block_counters:
            source = getattr(api, "block_counter_source", None)
            if counter not in api.block_counter_names() or (source is not None and source(counter) is None):
                raise ValueError(
                    f"level policy {name!r} reads the block counter {counter!r}, but no attention reader of "
                    f"this manager registered one; registered: {list(api.block_counter_names())}."
                )
        register = getattr(api, "register_policy", None)
        if register is not None:
            register(self)

    # ---- the decision points ----

    def on_admission(self, request: "LlmRequest", info: AdmissionInfo, **kwargs) -> bool:
        """Whether a new request may start now. False = the scheduler tries again on its next pass.

        Asked after the engine's own admission passed (the request fits gpu.hi by itself). The default,
        True, is today's engine: nothing waits. The manager stops asking after ``max_admission_vetoes``.
        """
        return True

    def on_request_resumed(self, request: RequestRef, **kwargs) -> None:
        """The KV cache of ``request`` is active (again).

        Its pages came back from the levels below along the RETURN entries of the matrix: a high-precision
        page into gpu.hi, a low-precision page into the level it is read in place. Nothing falls back: when
        that level has no room the resume fails (as when gpu.hi is short) and is tried again; a low page is
        decoded into gpu.hi only along a return cell a method defined. A note only: no block may move here.
        A policy that remembers where it left a request's blocks looks again (``self.kv.blocks``) and moves
        them at a later ``on_step_end``.
        """

    def on_step_end(self, requests: Sequence["LlmRequest"], step: Optional[StepInfo] = None, **kwargs) -> None:
        """The step's commits are done for these running requests (every prefill chunk and every
        generation step). Blocks may be moved from here, with ``self.kv.transfer``.

        The default reports the blocks each request committed since its last report through
        ``on_blocks_committed`` (only when a subclass overrides that method).
        """
        if not self._reports_commits:
            return
        for request in requests:
            request_id = request_id_of(request)
            committed = self.kv.num_committed_blocks(request)
            reported = self._reported_blocks.get(request_id, 0)
            if committed > reported:
                self._reported_blocks[request_id] = committed
                self.on_blocks_committed(request, reported, committed - 1)

    def on_blocks_committed(self, request: "LlmRequest", first_block: int, last_block: int, **kwargs) -> None:
        """Blocks ``first_block..last_block`` of a running request were committed (the last one may be a
        block that is not full). Blocks may be moved from here."""

    def on_request_last_step(self, request: "LlmRequest", step: Optional[StepInfo] = None, **kwargs) -> None:
        """The last decision point of a request that finished (the executor's drive). Blocks may move.

        The executor frees a finished request after the KV cache manager's update of the pass it ended in
        and before that pass's step end, so ``on_step_end`` never shows a request in its last pass; a
        request that ends in the pass that prefilled it (one generated token) is never shown with committed
        blocks at all. This hook is delivered in between, while the request's KV cache is still open, with
        the ``StepInfo`` that pass's step end gets (``step.scheduled_batch`` holds this one request).

        The default is a step end for this one request, ``on_step_end([request], step)``: a method that
        decides in ``on_step_end`` or ``on_blocks_committed`` overrides nothing. A method that decides in
        main's ``on_context_step_end`` / ``on_generation_step_end`` does its part for the request here.

        Delivered for a request that was cancelled as well (the executor ends it at the same place and its
        blocks stay in the reuse tree). Not delivered for a request that failed or timed out, that the
        executor frees to run
        it again later (a pause under memory pressure, a recompute), or that is being handed over to
        another server (``self.kv.is_running`` is False for it): nothing of such a request moves. Not
        delivered under the manager's own driver, whose step end comes before the executor frees anything.
        """
        self.on_step_end([request], step)

    def on_level_pressure(self, event: PressureEvent, **kwargs) -> None:
        """Memory pressure moved or dropped pages, or pages returned, since the last step. Called after the
        fact (the engine never asks a policy before it evicts); a note: nothing may move here."""

    def on_request_suspended(self, request: RequestRef, **kwargs) -> None:
        """The KV cache of ``request`` was suspended: its pages are no longer locked and pressure may take
        them. A note."""

    def on_locks_released(self, request_id: Optional[int] = None, reason: str = "", **kwargs) -> None:
        """A request gave up its page locks (``reason``: "suspended" or "closed"): pages it shared with a
        running request may be movable now. A note."""

    def on_request_finish(self, request: RequestRef, **kwargs) -> None:
        """The request finished (main's hook, from the executor's ``free_resources``, before the KV cache
        manager frees its pages; also for a request that was cancelled, failed or paused). The manager closes
        the request's KV cache right after and tells ``forget_request`` then, once: the place to drop
        per-request state. A decision about the request's blocks belongs in ``on_request_last_step``, which a
        request that finished gets right before this hook.

        Under the manager's own driver (today's spelling) this call IS the closing of the KV cache, so the
        default body forgets the request there."""
        if not self.executor_driven:
            self.forget_request(request_id_of(request))

    def forget_request(self, request_id: int) -> None:
        """Drop what the policy keeps for a request whose KV cache is being closed. Told once per request
        the method was told about (also for a first prefill chunk the scheduler gave back)."""
        self._reported_blocks.pop(request_id, None)

    def stats(self) -> Dict[str, Any]:
        """Counters of the policy for the manager's level-mix state and trace."""
        return {}

    # ---- helpers for subclasses ----

    def committed_tokens(self, request: RequestRef) -> int:
        """Committed length of ``request`` in tokens: the committed tokens whose block is committed.

        A window at the end of the sequence ("the last N tokens", the rewind tail) is counted back from
        this length. It is the smaller of two numbers, each too long by itself:

        - committed blocks x tokens per block: when committing stops, the cache commits the partial last
          block and counts it;
        - committed tokens: tokens are committed before their block is full.

        The length is never longer than the sequence, so such a window starts at the block asked for or
        earlier, never later. Counted in whole blocks it also leaves out a last block that is committed
        but not full, which cannot move.
        """
        return min(
            self.kv.num_committed_blocks(request) * self.kv.tokens_per_block,
            self.kv.num_committed_tokens(request),
        )

    _committed_tokens = committed_tokens  # the name before it was listed in the author's guide
