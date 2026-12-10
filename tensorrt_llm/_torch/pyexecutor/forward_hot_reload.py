# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit experimental hot reload at the executor's all-rank drain boundary.

No CUDA work runs on the RPC thread. Candidate hooks run on the inference
thread with its existing CUDA stream and inference communicator. The independent
control communicator only carries bounded point-to-point consensus messages.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Callable

RESULT_HISTORY_SIZE = 128
CONTROL_HANDLER = "forward_hot_reload"
ADAPTER_ENV = "TLLM_FORWARD_HOT_RELOAD_ADAPTER"
# Host opt-in (default off): keep the prefix cache across installs of candidates
# that declare FORWARD_HOT_RELOAD_KV_COMPATIBLE = True.
KEEP_PREFIX_CACHE_ENV = "TLLM_FORWARD_HOT_RELOAD_KEEP_PREFIX_CACHE"
STARTUP_ENV = (
    ADAPTER_ENV,
    "TLLM_FORWARD_HOT_RELOAD_STATELESS",
    "TLLM_FORWARD_HOT_RELOAD_TIMEOUT_S",
    KEEP_PREFIX_CACHE_ENV,
)


def _logger():
    """The TensorRT-LLM logger, imported lazily (unit tests load this file standalone)."""
    from tensorrt_llm.logger import logger

    return logger


def _state_module():
    """``forward_hot_reload_state``, imported lazily (a seam for standalone unit tests)."""
    from . import forward_hot_reload_state

    return forward_hot_reload_state


def _kv_cache_manager_v2_type():
    """``KVCacheManagerV2``, imported lazily: only the keep-cache opt-in needs it."""
    from .kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    return KVCacheManagerV2


class _PhaseClock:
    """Wall-clock phases of one hot reload operation on this rank, logged when it ends."""

    def __init__(self):
        self.phases = OrderedDict()
        self._t0 = None
        self.marks = {}

    def start(self):
        self.phases.clear()
        self.marks.clear()
        self._t0 = time.monotonic()

    def add(self, name, seconds):
        self.phases[name] = self.phases.get(name, 0.0) + seconds

    def mark(self, name):
        self.marks[name] = time.monotonic()

    def since(self, name):
        start = self.marks.get(name)
        return None if start is None else time.monotonic() - start

    def phase(self, name):
        clock = self

        class _Phase:
            def __enter__(self):
                self.start = time.monotonic()

            def __exit__(self, *exc):
                clock.add(name, time.monotonic() - self.start)
                return False

        return _Phase()

    def report(self, label):
        total = None if self._t0 is None else time.monotonic() - self._t0
        parts = ", ".join(f"{name}={value:.2f}s" for name, value in self.phases.items())
        _logger().info(
            f"Forward hot reload profile [{label}]: total="
            f"{'?' if total is None else f'{total:.2f}'}s | {parts}"
        )
        return dict(self.phases, total=total)


# One per process: every hot reload lifecycle call runs on the executor thread, one operation at a time.
PHASES = _PhaseClock()


def propagate_startup_environment(llm_args: Any) -> None:
    """Carry host opt-in through worker arguments, including reused MPI pools."""
    if llm_args is None:
        return
    overrides = dict(llm_args.env_overrides or {})
    added = False
    for name in STARTUP_ENV:
        if name not in overrides:
            overrides[name] = os.environ.get(name, "")
            added = True
    if added:
        llm_args.env_overrides = overrides


class ReloadRejected(RuntimeError):
    """All ranks rejected a candidate before mutating the installed forward."""


class RankReloadProtocol:
    """Execute one operation concurrently on every drained executor thread."""

    def __init__(
        self, session, transport, fence: Callable, timeout_s: float = 300, transaction_id=None
    ):
        self.session = session
        self.transport = transport
        self.fence = fence
        self.timeout_s = timeout_s
        self.transaction_id = transaction_id

    def run(self, command: dict | None, *, deadline: float | None = None) -> dict:
        deadline = time.monotonic() + self.timeout_s if deadline is None else deadline
        is_root = getattr(self.transport, "rank", 0) == 0
        timings = {}

        def exchange(phase, value):
            start = time.monotonic()
            result = self.transport.exchange(phase, value, deadline)
            timings[phase] = time.monotonic() - start
            return result

        try:
            command = exchange("command", command)[0]
            if command is None:
                raise RuntimeError("stale forward hot reload control request (no pending command)")
            action = command["action"]
            owner = command.get("transaction_id")
            ownership_error = None
            if action == "hold":
                if self.transaction_id is not None or owner != command["operation_id"]:
                    ownership_error = "Invalid hold transaction"
            elif owner != self.transaction_id:
                ownership_error = "Hot reload transaction differs across ranks"
            ownership = exchange("ownership", ownership_error)
            if any(error is not None for error in ownership):
                raise RuntimeError(f"Hot reload ownership rejected: {ownership}")
            if action in ("hold", "release"):
                status = self.session.status()
                error = None
                if status["state"] != "READY":
                    error = "Session is not READY"
                if action == "release" and status["active_version"] != command["expected_version"]:
                    error = "Installed version differs from release version"
                if error is None and is_root and time.monotonic() > deadline:
                    error = "TimeoutError: Forward hot reload timed out"
                outcomes = exchange(action, dict(error=error, status=status))
                if any(item["error"] is not None for item in outcomes):
                    raise RuntimeError(f"Hot reload {action} rejected: {outcomes}")
                return dict(
                    operation_id=command["operation_id"],
                    transaction_id=owner,
                    state="HELD" if action == "hold" else "READY",
                    active_version=status["active_version"],
                    ranks=[item["status"] for item in outcomes],
                    timings=timings,
                )
            if action not in ("install", "restore"):
                raise ValueError("Unknown hot reload action")
            error = None
            descriptor = None
            try:
                with PHASES.phase("prepare"):
                    if command["action"] == "install":
                        descriptor = self.session.prepare(command["source"], command["sha256"])
                    else:
                        descriptor = self.session.prepare_restore()
            except BaseException as exc:
                # Trusted candidate code can raise SystemExit/KeyboardInterrupt;
                # every peer must still receive this rank's phase outcome.
                error = f"{type(exc).__name__}: {exc}"
            prepared = exchange(
                "prepare", dict(error=error, version=descriptor.version if descriptor else None)
            )
            errors = [
                dict(rank=i, error=item["error"])
                for i, item in enumerate(prepared)
                if item["error"] is not None
            ]
            versions = {item["version"] for item in prepared if item["error"] is None}
            if errors or len(versions) != 1:
                if self.session.status()["state"] == "PREPARING":
                    self.session.abort_prepare()
                exchange("abort", True)
                raise ReloadRejected(f"Hot reload prepare rejected: {errors}; versions={versions}")
            error = None
            pre_warmup_exchanged = False
            pre_warmup_failed = False
            control_transport_error: list[BaseException] = []

            def agree_pre_warmup():
                nonlocal pre_warmup_exchanged, pre_warmup_failed
                pre_warmup_exchanged = True
                pre_warmup_failed = True
                pre = exchange("pre_warmup", dict(error=None))
                pre_errors = [
                    dict(rank=i, error=item["error"])
                    for i, item in enumerate(pre)
                    if item["error"] is not None
                ]
                if pre_errors:
                    raise RuntimeError(
                        f"Hot reload installation failed before warmup: {pre_errors}"
                    )
                pre_warmup_failed = False

            def keep_cache_exchange(phase: str, value: Any) -> list[Any]:
                try:
                    return exchange(phase, value)
                except BaseException as transport_exc:
                    control_transport_error.append(transport_exc)
                    raise

            adapter = getattr(self.session, "_adapter", None)
            set_control_allgather = getattr(adapter, "set_control_allgather", None)
            if callable(set_control_allgather):
                set_control_allgather(keep_cache_exchange)
            try:
                with PHASES.phase("install"):
                    self.session.install(before_warmup=agree_pre_warmup)
            except BaseException as exc:
                # Trusted candidate code can raise SystemExit/KeyboardInterrupt;
                # every peer must still receive this rank's phase outcome.
                error = f"{type(exc).__name__}: {exc}"
            finally:
                if callable(set_control_allgather):
                    set_control_allgather(None)
            if control_transport_error:
                raise control_transport_error[0]
            if not pre_warmup_exchanged:
                pre = exchange("pre_warmup", dict(error=error))
                pre_errors = [
                    dict(rank=i, error=item["error"])
                    for i, item in enumerate(pre)
                    if item["error"] is not None
                ]
                raise RuntimeError(f"Hot reload installation failed before warmup: {pre_errors}")
            if pre_warmup_failed:
                raise RuntimeError(error)
            if error is None and is_root and time.monotonic() > deadline:
                error = "TimeoutError: Forward hot reload timed out"
            installed = exchange("install", dict(error=error, status=self.session.status()))
            errors = [
                dict(rank=i, error=item["error"])
                for i, item in enumerate(installed)
                if item["error"] is not None
            ]
            if errors:
                raise RuntimeError(f"Hot reload installation failed: {errors}")
            # Every participant has the same installed version before any rank
            # advertises READY. Admission stays shut through the final exchange.
            self.session.publish_ready()
            statuses = exchange("ready", self.session.status())
            return dict(
                operation_id=command["operation_id"],
                sha256=command.get("sha256"),
                ranks=statuses,
                active_version=statuses[0]["active_version"],
                state="HELD" if owner else "READY",
                transaction_id=owner,
                timings=timings,
            )
        except ReloadRejected:
            raise
        except BaseException as error:
            # Closable only if READY or PREPARING: then no rank is mutating, as on a host fence.
            self.session.fail(error, release_on_close=True)
            self.fence(error)
            raise


# Extra time a peer waits for rank 0's broadcast beyond the shared deadline.
_PEER_GRACE_S = 5.0


class MPIControlTransport:
    """Bounded object exchanges without sharing inference MPI traffic."""

    def __init__(self, comm, rank: int, world_size: int, operation_id: str):
        self.comm, self.rank, self.world_size = comm, rank, world_size
        self.operation_id = operation_id

    @staticmethod
    def _pause(deadline):
        if time.monotonic() >= deadline:
            raise TimeoutError("Forward hot reload control coordination timed out")
        time.sleep(0.001)

    def _send(self, value, rank, tag, deadline):
        if self.rank == 0 and time.monotonic() >= deadline:
            raise TimeoutError("Forward hot reload control coordination timed out")
        request = self.comm.isend(value, dest=rank, tag=tag)
        while True:
            tested = request.test()
            completed = tested[0] if isinstance(tested, tuple) else tested
            if completed:
                return
            self._pause(deadline)

    def _recv(self, rank, tag, phase, deadline):
        if time.monotonic() >= deadline:
            raise TimeoutError("Forward hot reload control coordination timed out")
        while not self.comm.iprobe(source=rank, tag=tag):
            self._pause(deadline)
        message = self.comm.recv(source=rank, tag=tag)
        if message["operation_id"] != self.operation_id or message["phase"] != phase:
            raise RuntimeError("Stale or divergent forward hot reload control message")
        return message["value"]

    def exchange(self, phase, value, deadline):
        message = dict(operation_id=self.operation_id, phase=phase, value=value)
        if self.world_size == 1:
            return [value]
        if self.rank:
            self._send(message, 0, 0, deadline)
            # Rank 0's broadcast is never acked: wait a little longer so rank 0 always gives up first.
            return self._recv(0, 1, phase, deadline + _PEER_GRACE_S)
        values = [value]
        for rank in range(1, self.world_size):
            values.append(self._recv(rank, 0, phase, deadline))
        message["value"] = values
        for rank in range(1, self.world_size):
            self._send(message, rank, 1, deadline)
        return values

    def gather(self, phase: str, value: Any, deadline: float) -> list[Any] | None:
        if self.world_size <= 1:
            return [value]
        message = dict(operation_id=self.operation_id, phase=phase, value=value)
        if self.rank:
            self._send(message, 0, 0, deadline)
            return None
        values = [value]
        for rank in range(1, self.world_size):
            values.append(self._recv(rank, 0, phase, deadline))
        return values


class DecoderAdapter:
    """Built-in eager decoder and decode-graph lifecycle.

    Request state is reset by the owners that hold it: every forward-state owner
    reachable from the core (``forward_state_owners``), found at each reset, so
    the model declares nothing. A core with no owner needs the host's explicit
    statement that it keeps no state across steps (TLLM_FORWARD_HOT_RELOAD_STATELESS=1).
    Each optional feature is accepted on its own precondition: a PD transceiver
    with the idle contract, speculation drafted inside the target by a spec
    worker with a reset hook, and recurrent KV managers with a reset hook.
    Weights, derived weights and existing KV storage remain in place throughout
    recapture. PD installations require a held multi-endpoint transaction at
    the controller.
    """

    def __init__(self, executor):
        self.executor = executor
        self.engine = executor.model_engine
        self.core = getattr(self.engine.model, "model", None)
        if self.core is None:
            raise ValueError("Forward hot reload needs the core at model_engine.model.model")
        value = os.environ.get(KEEP_PREFIX_CACHE_ENV, "")
        if value not in ("", "0", "1"):
            raise ValueError(f"{KEEP_PREFIX_CACHE_ENV} must be 0 or 1")
        self._keep_cache_enabled = value == "1"
        # Per-install decision, made in begin_install on every rank alike.
        self._keep_cache_manager = None
        # A scope start failure, raised at the arm allgather every rank reaches.
        self._keep_cache_error = None
        self._install_report = None
        self._control_allgather = None

    def check_supported(self):
        executor, engine = self.executor, self.engine
        args = executor.llm_args
        owners = self._model_state_owners()
        base_reset = _state_module().ResettableForwardState.reset_forward_hot_reload_state
        for owner in owners:
            hook = getattr(type(owner), "reset_forward_hot_reload_state", None)
            if not callable(hook) or hook is base_reset:
                raise ValueError(
                    f"Forward state owner {type(owner).__name__} does not implement "
                    "reset_forward_hot_reload_state"
                )
        if owners:
            _logger().info(
                "Forward hot reload state owners: "
                + ", ".join(sorted({type(owner).__name__ for owner in owners}))
            )
        elif os.environ.get("TLLM_FORWARD_HOT_RELOAD_STATELESS") != "1":
            raise ValueError(
                "Forward hot reload found no forward-state owner on the core: implement "
                "reset_forward_hot_reload_state on the modules that keep request state "
                "(constructed by the end of startup warmup), or set "
                "TLLM_FORWARD_HOT_RELOAD_STATELESS=1 if the core keeps no request state "
                "across steps"
            )
        if getattr(args, "torch_compile_config", None) is not None:
            raise ValueError("Forward hot reload does not support torch.compile")
        if getattr(engine, "_torch_compile_backend", None) is not None:
            raise ValueError("Forward hot reload requires an eager core")
        if getattr(executor, "drafter", None):
            raise ValueError("Forward hot reload does not support a separate drafter")
        self._check_speculation()
        prefill = getattr(args, "prefill_cuda_graph_backend", None)
        if prefill is not None and str(getattr(prefill, "value", prefill)).lower() not in (
            "disabled",
            "none",
            "",
        ):
            raise ValueError("Forward hot reload supports ordinary decode graphs only")
        transceiver = getattr(executor, "kv_cache_transceiver", None)
        if transceiver is not None and not callable(
            getattr(transceiver, "is_forward_hot_reload_idle", None)
        ):
            raise ValueError("PD transceiver lacks the hot reload idle contract")
        for name in (
            "kv_connector_manager",
            "draft_model_engine",
            "dwdp_manager",
            "dense_dwdp_manager",
        ):
            if getattr(executor, name, None) is not None:
                raise ValueError(f"Forward hot reload does not support {name}")
        if getattr(args, "lora_config", None) is not None:
            raise ValueError("Forward hot reload does not support lora_config")
        # ModelEngine builds only decoder runners (encoder-decoder adds a cross KV
        # manager, refused below); an engine without one is not supported.
        if getattr(engine, "_runner", None) is None:
            raise ValueError("Forward hot reload requires an ordinary decoder runner")
        for kind, manager in executor.resource_manager.resource_managers.items():
            # Runtime initialization keeps draft/cross KV entries with None
            # when those pools are disabled. Only live owners carry state.
            if manager is None:
                continue
            resource = getattr(kind, "value", kind)
            if resource not in ("KV_CACHE_MANAGER", "SEQ_SLOT_MANAGER"):
                raise ValueError(f"Forward hot reload does not handle resource {resource}")
            if (
                getattr(manager, "keeps_recurrent_state", False)
                or getattr(manager, "is_linear_attention", False)
                or getattr(manager, "linear_attention_metadata", None) is not None
            ) and not callable(getattr(manager, "reset_forward_hot_reload_state", None)):
                raise ValueError("recurrent request state requires an owner reset hook")
            if getattr(manager, "_guard_page_value", None) is not None:
                raise ValueError("Forward hot reload does not support reserved KV guard pages")
        if self.core is not engine.model.model:
            raise ValueError("Forward hot reload core path model.model changed")
        modules = self.core.modules() if hasattr(self.core, "modules") else (self.core,)
        for module in modules:
            if hasattr(module, "_orig_mod") or hasattr(
                getattr(module, "forward", None), "_torchdynamo_orig_callable"
            ):
                raise ValueError("Compiled submodules require a custom adapter")

    def _model_state_owners(self):
        """Forward-state owners of the core; resource managers and the spec worker reset separately."""
        exclude = [
            m for m in self.executor.resource_manager.resource_managers.values() if m is not None
        ]
        worker = getattr(self.engine.model, "spec_worker", None)
        if worker is not None:
            exclude.append(worker)
        with PHASES.phase("owner_discovery"):
            return _state_module().forward_state_owners(self.core, exclude=exclude)

    def _check_speculation(self):
        # One-engine speculation whose drafter is embedded in the target and
        # whose spec worker owns a drained-state reset hook
        # (``reset_forward_hot_reload_state``; e.g. DSpark's DSv4DSparkWorker).
        # The worker sits outside the swapped core. Any separate drafter
        # engine, draft KV pool or spec resource manager is still refused by
        # the generic checks.
        for config in (
            getattr(self.engine, "spec_config", None),
            getattr(self.executor.llm_args, "speculative_config", None),
        ):
            if config is None:
                continue
            if getattr(config, "draft_is_embedded_in_target", False) is not True:
                raise ValueError(
                    "Forward hot reload supports only speculation drafted inside the target"
                )
        worker = getattr(self.engine.model, "spec_worker", None)
        if worker is not None and not callable(
            getattr(worker, "reset_forward_hot_reload_state", None)
        ):
            raise ValueError(
                "Forward hot reload with speculation requires a spec worker that "
                "implements reset_forward_hot_reload_state"
            )

    def install_report(self):
        """KV cache outcome of the last install; None while the opt-in is off."""
        return None if self._install_report is None else dict(self._install_report)

    def _forward_allgather(self):
        dist = getattr(self.executor, "dist", None)
        if dist is None or getattr(dist, "world_size", 1) <= 1:
            return None
        return dist.allgather

    def _keep_cache_blocker(self, kv_compatible):
        """Why this install cannot keep the prefix cache on this rank, or None."""
        if not kv_compatible:
            return "candidate does not declare FORWARD_HOT_RELOAD_KV_COMPATIBLE = True"
        manager = getattr(self.executor, "kv_cache_manager", None)
        if not isinstance(manager, _kv_cache_manager_v2_type()):
            return "KV cache manager is not KVCacheManagerV2"
        if getattr(self.executor, "enable_joint_kv_cache_reuse", False) or (
            getattr(self.executor, "draft_kv_cache_manager", None) is not None
        ):
            return "a separate draft KV cache is not covered"
        if not callable(getattr(self.engine, "warmup_without_kv_cleanup", None)):
            return "engine lacks warmup_without_kv_cleanup"
        return manager.forward_hot_reload_keep_cache_support()

    def begin_install(self, *, kv_compatible):
        """Decide, identically on every rank, whether this install keeps the prefix cache.

        Off by default: without the host opt-in nothing here runs a collective
        and install behaves exactly as before (full reset and pool scrub).
        """
        self._keep_cache_manager = None
        if not self._keep_cache_enabled:
            self._install_report = None
            return
        with PHASES.phase("install.begin_install"):
            self._plan_keep_cache(kv_compatible)

    def set_control_allgather(self, exchange: Callable[[str, Any], list[Any]] | None) -> None:
        """Bind/unbind the deadline-aware control exchange for keep-cache votes."""
        self._control_allgather = exchange

    def _keep_cache_allgather(self, phase: str) -> Callable[[Any], list[Any]] | None:
        control_exchange = getattr(self, "_control_allgather", None)
        if control_exchange is not None:
            return lambda value: control_exchange(phase, value)
        return self._forward_allgather()

    def _plan_keep_cache(self, kv_compatible):
        # Every rank must reach the allgather, even one whose check raises.
        try:
            reason = self._keep_cache_blocker(kv_compatible)
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"
        allgather = self._keep_cache_allgather("keep_cache_plan")
        if allgather is not None:
            reasons = list(allgather(reason))
            blocked = {rank: item for rank, item in enumerate(reasons) if item is not None}
            if blocked:
                reason = f"blocked on rank(s) {blocked}"
        if reason is None:
            self._keep_cache_manager = self.executor.kv_cache_manager
        self._install_report = dict(
            prefix_cache="planned" if reason is None else "reset", reason=reason
        )
        _logger().info(f"Forward hot reload KV cache plan: {self._install_report}")

    def retire_graphs(self):
        self._keep_cache_error = None
        if self._keep_cache_manager is not None:
            # Record the retired padding dummies' pages as they are freed.
            try:
                self._keep_cache_manager.begin_forward_hot_reload_keep_cache()
            except Exception as error:
                self._keep_cache_error = f"{type(error).__name__}: {error}"
        with PHASES.phase("install.retire_graphs"):
            self._retire_graphs()
        PHASES.mark("retired")

    def _retire_graphs(self):
        self.executor._synchronize_forward_hot_reload()
        runner = getattr(self.engine, "cuda_graph_runner", None)
        dummy_requests, managers = [], []
        if runner is not None:
            # clear() drops these references for resource-manager replacement;
            # here the pools persist, so retain the exact allocation owners.
            dummy_requests = [
                request for cache in runner._padding_dummy_caches() for request in cache.values()
            ]
            managers = runner._padding_dummy_managers(self.executor.resource_manager)
        self.engine._release_model_owned_cuda_graphs()
        self.engine._release_cuda_graphs()
        # No executable graph may still refer to a dummy before its KV/slots
        # are returned to the retained resource managers.
        for request in dummy_requests:
            for manager in managers:
                manager.free_resources(request)

    def note_install_step(self, step):
        # The session marks the end of the previous candidate's cleanup ("cleaned") and of the bind ("bound").
        PHASES.mark(step)

    def _note_candidate_hooks(self):
        # Between graph retirement and the first reset the session runs the previous
        # candidate's cleanup, binds the new forward and runs the candidate's prepare.
        elapsed = PHASES.since("retired")
        if elapsed is not None:
            PHASES.add("install.candidate_cleanup_bind_prepare", elapsed)
            retired, cleaned, bound = (PHASES.marks.get(k) for k in ("retired", "cleaned", "bound"))
            if cleaned is not None and bound is not None:
                PHASES.add("install.previous_candidate_cleanup", cleaned - retired)
                PHASES.add("install.bind", bound - cleaned)
                PHASES.add("install.candidate_prepare", time.monotonic() - bound)
            for key in ("retired", "cleaned", "bound"):
                PHASES.marks.pop(key, None)

    def _restore_remote_tail_adp(self) -> None:
        """Restore execution-only idle rows for remote-tail attention-DP workers."""
        if getattr(self.executor, "_enable_remote_tail_adp", False):
            self.executor._initialize_remote_tail_adp()
            runner = getattr(self.engine, "cuda_graph_runner", None)
            dummies = getattr(runner, "padding_dummy_requests", None)
            if isinstance(dummies, dict) and 0 not in dummies:
                raise RuntimeError(
                    "Remote-tail attention-DP idle rows were not restored after hot reload"
                )

    def _keep_cache_min_blocks(self, manager) -> int:
        """Bounded cold-LRU fallback floor (in blocks) for minimal capture/warmup on a full cache."""
        runner = getattr(self.engine, "cuda_graph_runner", None)
        graph_sizes = (
            getattr(self.engine, "cuda_graph_batch_sizes", ())
            if runner is not None and getattr(runner, "enabled", False)
            else ()
        )
        max_graph_bs = max((int(bs) for bs in graph_sizes), default=0)
        spec_cfg = getattr(self.engine, "spec_config", None)
        max_draft = int(getattr(spec_cfg, "max_draft_len", 0) or 0)
        per_draft_variants = 2 if getattr(spec_cfg, "confidence_cost_table_path", None) else 1
        remote_tail_dummies = (
            (max_draft + 1) * per_draft_variants
            if getattr(self.executor, "_enable_remote_tail_adp", False)
            else per_draft_variants
        )
        min_reqs = max(1, max_graph_bs, remote_tail_dummies)
        tokens_per_block = max(int(getattr(manager, "tokens_per_block", 128) or 128), 1)
        extra = int(getattr(manager, "_kv_alloc_extra_tokens", 0) or 0)
        capacity = max(1 + max_draft, 2) + extra + max_draft
        per_req_blocks = ((capacity + tokens_per_block - 1) // tokens_per_block + 1) * max(
            int(getattr(self.executor, "max_beam_width", 1) or 1), 1
        )
        return min_reqs * per_req_blocks

    def _run_counted_keep_cache_warmup(self) -> int:
        core = self.core
        has_instance_forward = "forward" in getattr(core, "__dict__", {})
        original_attr = core.__dict__["forward"] if has_instance_forward else None
        target = core.forward
        calls = 0

        def counted(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return target(*args, **kwargs)

        core.forward = counted
        try:
            self.engine.warmup_without_kv_cleanup(self.executor.resource_manager)
        finally:
            if has_instance_forward:
                core.forward = original_attr
            else:
                core.__dict__.pop("forward", None)
        return calls

    def warmup_and_capture(self):
        manager = self._keep_cache_manager
        if manager is None:
            metrics = getattr(self.engine, "_metrics", None)
            cleanup_before = _metric(metrics, "kv_cache_cleanup_seconds")
            with PHASES.phase("install.warmup_and_capture"):
                self.engine.warmup(self.executor.resource_manager)
                self._restore_remote_tail_adp()
                self.executor._synchronize_forward_hot_reload()
            cleanup = _metric(metrics, "kv_cache_cleanup_seconds")
            if cleanup is not None:
                # The engine accumulates this metric over every warmup of the process.
                PHASES.add(
                    "install.warmup_and_capture.kv_zero_fill", cleanup - (cleanup_before or 0.0)
                )
            return
        start = time.monotonic()
        try:
            allgather = self._keep_cache_allgather("keep_cache_arm")
            if self._keep_cache_error is not None:
                # Peers wait in their arm allgather; fail it on every rank.
                if allgather is not None:
                    allgather(self._keep_cache_error)
                raise RuntimeError(self._keep_cache_error)
            min_blocks = self._keep_cache_min_blocks(manager)
            try:
                manager.arm_forward_hot_reload_keep_cache(allgather, min_blocks=min_blocks)
            except TypeError:
                manager.arm_forward_hot_reload_keep_cache(allgather)
            # Run warmup without the full-pool KV scrub; the keep-cache scope
            # zeroes only the dummy pages used during warmup and graph capture.
            forwards = self._run_counted_keep_cache_warmup()
            if forwards < 1:
                raise RuntimeError(
                    "Keep-prefix-cache warmup executed zero validation forwards; "
                    "reclaimable KV slots are exhausted"
                )
            self._restore_remote_tail_adp()
        except BaseException:
            # The install fences; close the scope without zeroing so its error stays.
            self._keep_cache_manager = None
            self._install_report["prefix_cache"] = "failed"
            manager.end_forward_hot_reload_keep_cache(finish=False)
            raise
        finally:
            PHASES.add("install.warmup_and_capture", time.monotonic() - start)
        self._keep_cache_manager = None
        try:
            report = manager.end_forward_hot_reload_keep_cache()
        except BaseException:
            self._install_report["prefix_cache"] = "failed"
            raise
        self._install_report.update(report, prefix_cache="kept")
        _logger().info(f"Forward hot reload KV cache result: {self._install_report}")
        self.executor._synchronize_forward_hot_reload()

    def reset_state(self):
        self._note_candidate_hooks()
        with PHASES.phase("install.reset_state"):
            self._reset_owned_state(clear_prefix_cache=self._keep_cache_manager is None)

    def reset_captured_state(self):
        # Warmup preallocates a graph padding dummy KV cache. Its allocation
        # must remain open, so native clear_reusable_blocks is illegal here.
        # Prefix reuse was already invalidated before capture, or deliberately
        # kept (TLLM_FORWARD_HOT_RELOAD_KEEP_PREFIX_CACHE); only state mutated
        # by warmup needs another reset.
        with PHASES.phase("install.reset_captured_state"):
            self._reset_owned_state(clear_prefix_cache=False)

    def _reset_owned_state(self, *, clear_prefix_cache):
        import torch

        self.executor._synchronize_forward_hot_reload()
        # Captured model and recurrent pools may be inference tensors. Retain
        # their storage addresses while clearing them under PyTorch's required
        # inference context before and after graph capture.
        with torch.inference_mode():
            if clear_prefix_cache:
                with PHASES.phase("reset.prefix_cache"):
                    self.executor.reset_prefix_cache()
            with PHASES.phase("reset.managers"):
                for manager in self.executor.resource_manager.resource_managers.values():
                    reset = getattr(manager, "reset_forward_hot_reload_state", None)
                    if reset is not None:
                        reset()
            # Owners must exist once startup warmup has finished (check_supported
            # runs then); found again here so candidate-defined owners are reset too.
            owners = self._model_state_owners()
            with PHASES.phase("reset.model_owners"):
                _state_module().reset_forward_state(owners)
            worker = getattr(self.engine.model, "spec_worker", None)
            if worker is not None:
                with PHASES.phase("reset.spec_worker"):
                    worker.reset_forward_hot_reload_state()
        # reset_state also runs AFTER capture. No asynchronous state writes may
        # survive READY, even when a model uses auxiliary streams.
        self.executor._synchronize_forward_hot_reload()


class WorkerReloadControl:
    """Rank-zero RPC submission plus all-rank inference-thread execution."""

    def __init__(self, executor, adapter, runtime_factory=None):
        if runtime_factory is None:
            from .._experimental.forward_hot_reload import ForwardHotReload

            runtime_factory = ForwardHotReload
        self.executor = executor
        self.session = runtime_factory(adapter)
        self.timeout_s = float(os.environ.get("TLLM_FORWARD_HOT_RELOAD_TIMEOUT_S") or "300")
        if not 0 < self.timeout_s < 86400:
            raise ValueError("Hot reload timeout must be between 0 and 86400 seconds")
        self.comm = None
        self._pending = None
        # Set when the safe point starts: from then the install has its own timeout.
        self._safe_point_started = threading.Event()
        self._wait_cond = threading.Condition()
        self._safe_point_started_at: float | None = None
        self._safe_point_completed_at: float | None = None
        self._operations = OrderedDict()
        # Small ID/hash tombstones prevent re-execution after response eviction.
        # This metadata grows with the number of distinct experiments.
        self._consumed = {}
        self._status_lock = threading.Lock()
        self._operation_id = None
        self._phase = "READY"
        self._held_transaction = None
        self._last_release = None

    def hold(self, operation_id):
        """Drain this group and retain its admission gate for a PD transaction."""
        return self.submit("hold", operation_id, transaction_id=operation_id)

    def release(self, transaction_id, expected_version):
        """Reopen only the held transaction with the confirmed installed version."""
        operation_id = (
            "release-"
            + hashlib.sha256(repr((transaction_id, expected_version)).encode()).hexdigest()
        )
        return self.submit(
            "release",
            operation_id,
            transaction_id=transaction_id,
            expected_version=expected_version,
        )

    def close(self):
        """Release candidate ownership after executor threads have stopped."""
        executor = self.executor
        if executor is None:
            return
        pending = self._pending
        if pending is not None and not pending[1].is_set():
            # Its control request can no longer run; stop submit waiting on it.
            with self._wait_cond:
                pending[2]["error"] = "Forward hot reload controller closed"
                pending[1].set()
                self._wait_cond.notify_all()
        # A sleep RPC racing shutdown may hold the lock; do not wait forever.
        if not executor._sleep_wakeup_lock.acquire(timeout=self.timeout_s):
            raise RuntimeError("Forward hot reload close timed out on the sleep/wakeup lock")
        try:
            self.session.close()
        except BaseException as error:
            self.fence(error)
            raise
        else:
            self._pending = None
            self._operations.clear()
            self._consumed.clear()
            with self._status_lock:
                self._phase = "CLOSED"
            self.executor = None
            if self.comm is not None:
                self.comm.Free()
            self.comm = None
        finally:
            executor._sleep_wakeup_lock.release()

    def fence(self, error):
        with self._status_lock:
            self.session.fail(error, release_on_close=True)
            if self.executor is not None:
                # Admission only: the executor's own sleep state stays as it is.
                self.executor.executor_request_queue.fail_sleep_wakeup_transition()
            self._phase = "FAILED"

    def status(self):
        with self._status_lock:
            snapshot = self.session.status()
            # Local publication precedes the final all-rank ACK. Never expose
            # READY to an RPC reader while that ACK/admission release is pending.
            if snapshot["state"] == "READY" and self._phase != "READY":
                snapshot["state"] = self._phase
            return dict(
                snapshot,
                operation_id=self._operation_id,
                control_phase=self._phase,
                transaction_id=self._held_transaction,
            )

    def submit(
        self,
        action,
        operation_id,
        source=None,
        sha256=None,
        *,
        transaction_id=None,
        expected_version=None,
    ):
        executor = self.executor
        if executor is None:
            raise RuntimeError("Forward hot reload controller is closed")
        if executor.dist.rank != 0:
            raise RuntimeError("Hot reload RPC must target rank zero")
        if not isinstance(operation_id, str) or not operation_id or len(operation_id) > 128:
            raise ValueError("operation_id must be a nonempty string of at most 128 characters")
        if action == "install":
            if not isinstance(source, bytes):
                raise TypeError("Candidate source must be exact bytes")
            if hashlib.sha256(source).hexdigest() != sha256:
                raise ValueError("Candidate source SHA-256 mismatch")
        if action not in ("hold", "install", "restore", "release"):
            raise ValueError("Unknown hot reload action")
        fingerprint = (action, sha256, transaction_id, expected_version)
        with executor._sleep_wakeup_lock:
            if self.session.status()["state"] != "READY":
                raise RuntimeError("Forward hot reload worker is not READY")
            if not executor.executor_request_queue.can_enqueue_control_request():
                raise RuntimeError("Executor is shutting down")
            held = self._held_transaction
            if action == "hold":
                if held is not None and held != transaction_id:
                    raise RuntimeError("Another hot reload transaction is held")
                if held is None and operation_id in self._consumed:
                    raise RuntimeError("Expired hold transaction; use a new operation_id")
            elif action == "release":
                if held is None and self._last_release is not None:
                    previous_transaction, version, result = self._last_release
                    if (transaction_id, expected_version) == (previous_transaction, version):
                        return result
                if held is None or held != transaction_id:
                    raise RuntimeError("Release does not own the held transaction")
                if self.session.status()["active_version"] != expected_version:
                    raise RuntimeError("Release expected_version differs from installed version")
            elif held != transaction_id or (
                getattr(executor, "kv_cache_transceiver", None) is not None and held is None
            ):
                raise RuntimeError("PD install/restore requires the held transaction")
            previous = self._operations.get(operation_id)
            if previous is not None:
                self._operations.move_to_end(operation_id)
                if previous["fingerprint"] != fingerprint:
                    raise ValueError("operation_id was already used for different content")
                if previous["error"] is not None:
                    raise RuntimeError(previous["error"])
                return previous["result"]
            if operation_id in self._consumed:
                if self._consumed[operation_id] != fingerprint:
                    raise ValueError("operation_id was already used for different content")
                raise RuntimeError(
                    "Hot reload result expired; query status and use a new operation_id"
                )
            # Reject conflicting sleep transitions before reserving the ID.
            # The queue transition atomically rejects generation submissions
            # while preserving previously admitted work for the drain.
            if held is None:
                executor.executor_request_queue.begin_sleep_transition(())
            if action != "release":
                self._last_release = None
            record = dict(fingerprint=fingerprint, result=None, error=None)
            self._operations[operation_id] = record
            self._consumed[operation_id] = fingerprint
            if len(self._operations) > RESULT_HISTORY_SIZE:
                self._operations.popitem(last=False)
            command = dict(
                action=action,
                operation_id=operation_id,
                source=source,
                sha256=sha256,
                transaction_id=transaction_id,
                expected_version=expected_version,
            )
            done = threading.Event()
            self._submitted_at = time.monotonic()
            self._pending = (command, done, record)
            with self._wait_cond:
                self._safe_point_started.clear()
                self._safe_point_started_at = None
                self._safe_point_completed_at = None
            with self._status_lock:
                self._operation_id, self._phase = operation_id, "DRAINING"
            try:
                drain_deadline = time.monotonic() + self.timeout_s
                executor.executor_request_queue.enqueue_control_request(
                    drain=True,
                    control_id=operation_id,
                    strict_transfer_drain=True,
                    handler=CONTROL_HANDLER,
                )
                # The drain and the safe-point execution each get timeout_s, with
                # the install deadline measured strictly from safe-point entry.
                with self._wait_cond:
                    while not done.is_set() and not self._safe_point_started.is_set():
                        remaining = drain_deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self._wait_cond.wait(remaining)
                    started_at = self._safe_point_started_at
                    timed_out = not done.is_set() and started_at is None
                    if not timed_out and started_at is not None:
                        install_deadline = started_at + self.timeout_s
                        while not done.is_set():
                            remaining = install_deadline - time.monotonic()
                            if remaining <= 0:
                                break
                            self._wait_cond.wait(remaining)
                        completed_at = self._safe_point_completed_at
                        timed_out = not done.is_set() or (
                            completed_at is not None and completed_at > install_deadline
                        )
                if timed_out:
                    error = TimeoutError(
                        "Forward hot reload timed out; worker group restart required"
                    )
                    self.fence(error)
                    raise error
                if record["error"] is not None:
                    raise RuntimeError(record["error"])
                # fence() can run on another RPC thread while submit waits.
                # Serialize the final check and admission change against it.
                with self._status_lock:
                    if self.session.status()["state"] != "READY":
                        raise RuntimeError("Hot reload fenced before admission release")
                    if self._held_transaction is None:
                        executor.executor_request_queue.abort_sleep_transition()
                    if action == "release":
                        self._last_release = (transaction_id, expected_version, record["result"])
                return record["result"]
            except BaseException as error:
                record["error"] = str(error)
                with self._status_lock:
                    if self.session.status()["state"] == "READY" and self._held_transaction is None:
                        executor.executor_request_queue.abort_sleep_transition()
                raise
            finally:
                self._pending = None
                if self.session.status()["state"] == "READY":
                    with self._status_lock:
                        if self._phase != "FAILED":
                            self._phase = "HELD" if self._held_transaction else "READY"

    def execute_safe_point(self, operation_id: str) -> None:
        executor = self.executor
        started_at = time.monotonic()
        deadline = started_at + self.timeout_s
        pending = self._pending if executor.dist.rank == 0 else None
        command = pending[0] if pending else None
        with self._wait_cond:
            self._safe_point_started_at = started_at
            self._safe_point_started.set()
            self._wait_cond.notify_all()
        PHASES.start()
        submitted = getattr(self, "_submitted_at", None)
        if pending and submitted is not None:
            # Rank 0: from the RPC's control request to this all-rank drained safe point.
            PHASES.add("drain_wait", time.monotonic() - submitted)
        transport = MPIControlTransport(
            self.comm, executor.dist.rank, executor.dist.world_size, operation_id
        )
        protocol = RankReloadProtocol(
            self.session,
            transport,
            self.fence,
            timeout_s=self.timeout_s,
            transaction_id=self._held_transaction,
        )
        try:
            result = protocol.run(command, deadline=deadline)
            for phase, seconds in result.get("timings", {}).items():
                PHASES.add(f"exchange.{phase}", seconds)
            result["profile"] = PHASES.report(f"{result.get('state')} {operation_id[:24]}")
            expected_owner = result.get("transaction_id") if result["state"] == "HELD" else None
            with self._status_lock:
                if self.session.status()["state"] != "READY":
                    raise RuntimeError("Hot reload fenced before transaction publication")
                self._held_transaction = expected_owner
                self._phase = (
                    "HELD"
                    if self._held_transaction
                    else ("RELEASING" if executor.dist.rank == 0 else "READY")
                )
            # Publish transaction ownership on every rank, verify all ranks
            # agree on the published state, then gather terminal receipts
            # before rank zero acknowledges the RPC or reopens admission.
            published = transport.exchange("published", self.status(), deadline)
            for rank, rank_status in enumerate(published):
                expected_state = (
                    "HELD"
                    if expected_owner is not None
                    else ("RELEASING" if rank == 0 else "READY")
                )
                if (
                    rank_status.get("state") != expected_state
                    or rank_status.get("transaction_id") != expected_owner
                ):
                    raise RuntimeError(
                        f"Hot reload published status mismatch on rank {rank}: {rank_status}"
                    )
            transport.gather("acked", True, deadline)
            if pending:
                pending[2]["result"] = result
        except BaseException as error:
            if not isinstance(error, ReloadRejected):
                self.fence(error)
            if pending:
                pending[2]["error"] = str(error)
            if self.session.status()["state"] == "FAILED":
                raise
        finally:
            if pending:
                with self._wait_cond:
                    self._safe_point_completed_at = time.monotonic()
                    pending[1].set()
                    self._wait_cond.notify_all()


def _metric(metrics: dict[str, Any] | None, name: str) -> Any:
    """A timing metric the engine recorded (``timing_metric``), or None."""
    return metrics.get(name) if metrics is not None else None


def create_worker_reload_control(executor: Any) -> WorkerReloadControl | None:
    """Resolve the host startup opt-in; candidates cannot choose this factory."""
    specification = os.environ.get(ADAPTER_ENV)
    if not specification:
        return None
    if executor.dist.world_size > 1 and executor._disable_mpi:
        raise ValueError("Forward hot reload currently supports MPI workers, not multi-rank Ray")
    # The executor's drain vote covers the TP group only; this holds for every adapter.
    if executor.dist.pp_size != 1:
        raise ValueError("Forward hot reload does not support pipeline parallelism")
    if executor.dist.cp_size != 1:
        raise ValueError("Forward hot reload does not support context parallelism")
    if specification == "default":
        adapter = DecoderAdapter(executor)
    else:
        module_name, separator, factory_name = specification.partition(":")
        if not separator or not module_name or not factory_name:
            raise ValueError(f"{ADAPTER_ENV} must be default or module:factory")
        adapter = getattr(importlib.import_module(module_name), factory_name)(executor)
    adapter.check_supported()
    return WorkerReloadControl(executor, adapter)


def initialize_worker_reload_control(executor: Any, comm: Any = None) -> WorkerReloadControl | None:
    """Agree startup configuration and factory failures before communicator Dup.

    Every rank participates in the startup configuration exchange so disabled
    and enabled ranks fail cleanly on mismatch rather than stalling. No
    candidate or GPU lifecycle runs in these startup exchanges.
    """
    config = (
        tuple(os.environ.get(name, "") for name in STARTUP_ENV)
        if os.environ.get(ADAPTER_ENV)
        else ("",) * len(STARTUP_ENV)
    )
    if comm is not None:
        configurations = comm.allgather(config)
        if any(item != configurations[0] for item in configurations):
            raise RuntimeError("Forward hot reload startup configuration differs across ranks")
    if not config[0]:
        return None
    control, error = None, None
    try:
        control = create_worker_reload_control(executor)
    except (Exception, SystemExit) as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = comm.allgather(error) if comm is not None else [error]
    if any(item is not None for item in errors):
        raise RuntimeError(f"Forward hot reload adapter startup failed: {errors}")
    if comm is not None:
        control.comm = comm.Dup()
    return control
