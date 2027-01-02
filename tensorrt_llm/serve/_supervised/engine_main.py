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
"""Dedicated supervised EngineController process entry point (Mode 1: local MPI).

Spawned by ``ProcManager`` as::

    python -m tensorrt_llm.serve._supervised.engine_main \
        --engine-spec-fd <fd> --control-fd <fd>

Sole holder of ``owner_hmac_key_hex``. Never exposes an HTTP port, never
imports FastAPI/Uvicorn, and terminates cleanly on ``engine_shutdown``,
``control_fd`` EOF (parent supervisor death), or ``SIGTERM``/``SIGINT``.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import select
import signal
import sys
import threading
import time
from typing import Any, Callable, Mapping

from tensorrt_llm.logger import logger
from tensorrt_llm.serve._supervised.protocol import (
    ControlChannel,
    ProtocolError,
    make_fallback_fatal_frame,
    msg_engine_fatal,
    msg_engine_ready,
    read_json_fd,
)

# Explicit lifecycle states to avoid start/shutdown races and signal reentrancy.
_ST_PREPARING = "PREPARING"
_ST_STARTING = "STARTING"
_ST_RUNNING = "RUNNING"
_ST_STOPPING = "STOPPING"
_ST_STOPPED = "STOPPED"


class _LocalNodeMpiSession:
    """Single-node synchronous adapter for ``CachedModelLoader`` in Mode 1.

    In Mode 1 (local MPI), all ranks live on this host and share the same local
    filesystem / Hugging Face cache. ``CachedModelLoader`` submits a single
    download task through ``mpi_session.submit_sync`` when ``is_multi_gpu`` is
    True; running that task locally on the host resolves both target and
    speculative Hub models before ``EngineController`` spawns the MPI pool.
    """

    def submit_sync(self, task: Callable[..., Any], *args: Any, **kwargs: Any) -> list[Any]:
        return [task(*args, **kwargs)]


def _apply_engine_env_overrides(raw_llm_args: Mapping[str, Any]) -> None:
    """Validate and apply ``llm_args.env_overrides`` before TorchLlmArgs construction."""
    env_overrides = raw_llm_args.get("env_overrides")
    if not env_overrides:
        return
    if not isinstance(env_overrides, Mapping):
        raise ValueError("env_overrides must be a mapping")
    if any(str(name).startswith("TLLM_ENGINE_") for name in env_overrides):
        from tensorrt_llm.llmapi.engine_client._endpoint_config import (
            read_engine_endpoint,
            validate_engine_env_overrides,
        )

        validate_engine_env_overrides(
            env_overrides,
            process_endpoint=read_engine_endpoint(),
        )
    for k, v in env_overrides.items():
        os.environ[str(k)] = str(v)


def _prepare_worker_kwargs(engine_spec: Mapping[str, Any]) -> dict[str, Any]:
    """Reconstruct ``TorchLlmArgs`` and resolve the checkpoint for EngineController."""
    from tensorrt_llm.executor.startup_checks import (
        check_architecture_registered,
        check_quantization_compute_capability,
        check_visible_gpus,
    )
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.llmapi.llm_utils import CachedModelLoader
    from tensorrt_llm.tools.importlib_utils import import_custom_module_from_dir

    for module_dir in engine_spec.get("custom_module_dirs") or ():
        import_custom_module_from_dir(module_dir)

    raw_llm_args = dict(engine_spec["llm_args"])
    _apply_engine_env_overrides(raw_llm_args)
    raw_llm_args["backend"] = "pytorch"
    # Supervised strict mode requires postprocessing in frontends, never in worker.
    raw_llm_args["num_postprocess_workers"] = 0
    raw_llm_args["postprocess_tokenizer_dir"] = None
    llm_args = TorchLlmArgs(**raw_llm_args)

    from tensorrt_llm._torch.pyexecutor.connectors.registry import uses_connector

    if uses_connector(llm_args.kv_connector_config, "mooncake-store"):
        from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.settings import (
            apply_effective_settings,
        )

        apply_effective_settings(llm_args)

    # Fail fast before spawning MPI workers if GPUs on this node are insufficient.
    check_visible_gpus(llm_args.parallel_config, all_ranks_local=True)

    # Mode 1 is single-node local MPI: resolve Hub target and draft checkpoints
    # locally using _LocalNodeMpiSession so multi-GPU Hub IDs work cleanly.
    local_session = _LocalNodeMpiSession() if llm_args.parallel_config.is_multi_gpu else None
    model_loader = CachedModelLoader(
        llm_args,
        mpi_session=local_session,
        is_attached_frontend=False,
        metadata_only_download=False,
    )
    hf_model_dir = model_loader()
    check_quantization_compute_capability(llm_args)
    if hf_model_dir is not None:
        try:
            from transformers import AutoConfig

            hf_cfg = AutoConfig.from_pretrained(
                str(hf_model_dir),
                trust_remote_code=bool(getattr(llm_args, "trust_remote_code", False)),
            )
        except Exception:
            hf_cfg = None
        if hf_cfg is not None:
            check_architecture_registered(llm_args, hf_cfg)

    return {
        "llm_args": llm_args,
        "hf_model_dir": hf_model_dir,
        "is_llm_executor": True,
        "log_level": engine_spec.get("log_level", logger.level),
    }


def _default_controller_factory(
    engine_spec: Mapping[str, Any],
    on_worker_death: Callable[[BaseException], None],
) -> tuple[Any, dict[str, Any]]:
    from tensorrt_llm.executor.utils import SupervisedEngineConfig
    from tensorrt_llm.llmapi.engine_client.engine_controller import EngineController

    worker_kwargs = _prepare_worker_kwargs(engine_spec)
    llm_args = worker_kwargs["llm_args"]
    world_size = int(engine_spec.get("model_world_size", llm_args.parallel_config.world_size))

    supervised = SupervisedEngineConfig(
        ipc_dir=str(engine_spec["ipc_dir"]),
        request_addr=str(engine_spec["request_addr"]),
        result_addrs=tuple(engine_spec["result_addrs"]),
        control_addr=str(engine_spec["control_addr"]),
        owner_shutdown_addr=str(engine_spec["owner_shutdown_addr"]),
        hmac_key=bytes.fromhex(str(engine_spec["hmac_key_hex"])),
        rpc_hmac_key=bytes.fromhex(str(engine_spec["rpc_hmac_key_hex"])),
        owner_hmac_key=bytes.fromhex(str(engine_spec["owner_hmac_key_hex"])),
        engine_epoch=str(engine_spec["engine_epoch"]),
        bounded_send_timeout_ms=int(engine_spec.get("bounded_send_timeout_ms", 5000)),
        sndhwm=int(engine_spec.get("sndhwm", 1024)),
        rcvhwm=int(engine_spec.get("rcvhwm", 1024)),
    )

    controller = EngineController(
        config=supervised,
        model_world_size=world_size,
        on_worker_death=on_worker_death,
        startup_timeout_s=engine_spec.get("startup_timeout_s"),
        shutdown_timeout_s=float(engine_spec.get("shutdown_timeout_s", 60.0)),
    )
    return controller, worker_kwargs


def _send_fatal_safe(channel: ControlChannel, stage: str, code: str, message: str) -> None:
    try:
        frame = msg_engine_fatal(stage, code, message)
    except Exception:
        frame = make_fallback_fatal_frame("engine_fatal", stage)
    if not channel.send_raw(frame):
        channel.close()


def _extract_local_worker_identities(controller: Any) -> tuple[list[dict[str, int]], int | None]:
    """Best-effort extraction of local worker (pid, start_time) pairs and expected world size."""
    raw_world = getattr(controller, "model_world_size", None)
    expected_count = raw_world if isinstance(raw_world, int) and raw_world > 0 else None
    monitor = getattr(controller, "_processes", None)
    if monitor is None:
        return [], expected_count
    lock = getattr(monitor, "_lock", None)
    raw: list[Any] = []
    if lock is not None:
        with lock:
            raw.extend(getattr(monitor, "_pidfd_to_identity", {}).values())
            raw.extend(getattr(monitor, "_procfs_identities", ()))
    else:
        raw.extend(getattr(monitor, "_pidfd_to_identity", {}).values())
        raw.extend(getattr(monitor, "_procfs_identities", ()))
    identities: list[dict[str, int]] = []
    seen: set[int] = set()
    for ident in raw:
        pid = getattr(ident, "pid", None)
        start_time = getattr(ident, "start_time", None)
        if isinstance(pid, int) and pid > 0 and isinstance(start_time, int) and pid not in seen:
            seen.add(pid)
            identities.append({"pid": pid, "start_time": start_time})
    return identities, expected_count


def run_engine_process(
    engine_spec: Mapping[str, Any],
    channel: ControlChannel,
    *,
    controller_factory: Callable[
        [Mapping[str, Any], Callable[[BaseException], None]],
        tuple[Any, dict[str, Any]],
    ] = _default_controller_factory,
    prepare_eof_grace_s: float = 10.0,
) -> int:
    """Drive the EngineController lifecycle over ``channel`` and return an exit code."""
    stop_event = threading.Event()
    fatal_occurred = threading.Event()
    state_lock = threading.Lock()
    state_box: list[str] = [_ST_PREPARING]
    controller_holder: list[Any] = [None]
    cancelled: list[bool] = [False]
    main_tid = threading.get_ident()
    start_code_holder: list[Any] = [None]
    start_may_have_run: list[bool] = [False]
    start_exited = threading.Event()
    shutdown_started = threading.Event()
    shutdown_done = threading.Event()
    watcher_done = threading.Event()
    shutdown_wait_s = max(float(engine_spec.get("shutdown_timeout_s", 60.0)) + 15.0, 15.0)
    prepare_watchdog_timer: list[threading.Timer | None] = [None]

    def _invoke_start(start_fn: Callable[..., Any], kwargs: dict[str, Any]) -> bool:
        if cancelled[0]:
            return False
        start_may_have_run[0] = True
        start_fn(**kwargs)
        return True

    pre_start_codes = (run_engine_process.__code__, _invoke_start.__code__)

    def _main_in_pre_start_handoff() -> bool:
        if start_exited.is_set():
            return False
        frame = sys._current_frames().get(main_tid)
        if frame is None:
            return False
        if frame.f_code in pre_start_codes:
            return True
        target_code = start_code_holder[0]
        if target_code is not None:
            cur = frame
            while cur is not None:
                if cur.f_code is target_code:
                    return False
                if cur.f_code in pre_start_codes:
                    return True
                cur = cur.f_back
        return False

    # Self-pipe wakes the watcher thread immediately from signal handlers or exit.
    wake_r, wake_w = os.pipe()
    os.set_blocking(wake_r, False)
    os.set_blocking(wake_w, False)
    os.set_inheritable(wake_r, False)
    os.set_inheritable(wake_w, False)

    def _wake(byte: bytes = b"x") -> None:
        try:
            os.write(wake_w, byte)
        except OSError:
            pass

    def _arm_prepare_watchdog() -> None:
        if prepare_eof_grace_s <= 0:
            return
        with state_lock:
            if state_box[0] != _ST_PREPARING or prepare_watchdog_timer[0] is not None:
                return
            timer = threading.Timer(prepare_eof_grace_s, os._exit, args=(1,))
            timer.daemon = True
            prepare_watchdog_timer[0] = timer
        timer.start()

    def _cancel_prepare_watchdog() -> None:
        with state_lock:
            timer = prepare_watchdog_timer[0]
            prepare_watchdog_timer[0] = None
        if timer is not None:
            timer.cancel()

    def _run_controller_shutdown() -> None:
        do_shutdown = False
        ctrl = None
        with state_lock:
            cancelled[0] = True
            if not shutdown_started.is_set():
                shutdown_started.set()
                ctrl = controller_holder[0]
                state_box[0] = _ST_STOPPING
                do_shutdown = True
        if not do_shutdown:
            # Wait for whichever thread claimed shutdown to finish completely
            # (up to the full EngineController teardown budget, not 5s).
            if not shutdown_done.wait(timeout=shutdown_wait_s):
                logger.error("Timed out waiting for EngineController shutdown to complete")
                fatal_occurred.set()
            return
        try:
            if ctrl is not None:
                try:
                    ctrl.shutdown()
                except Exception as exc:
                    logger.error(f"EngineController shutdown error: {exc}")
                    fatal_occurred.set()
                failure = getattr(ctrl, "failure", None)
                if failure is not None:
                    logger.error(f"EngineController reported teardown failure: {failure}")
                    fatal_occurred.set()
        finally:
            with state_lock:
                state_box[0] = _ST_STOPPED
            shutdown_done.set()

    def _on_worker_death(error: BaseException) -> None:
        if stop_event.is_set():
            return
        fatal_occurred.set()
        code = type(error).__name__
        _send_fatal_safe(channel, "runtime", code, str(error) or code)
        stop_event.set()
        _wake(b"S")

    def _control_watcher() -> None:
        try:
            while not stop_event.is_set():
                has_buffered = not channel.closed and channel.has_buffered_message
                fds = [wake_r]
                if not channel.closed and not channel.eof:
                    fds.append(channel.fileno())
                try:
                    readable, _, _ = select.select(fds, [], [], 0.0 if has_buffered else 0.25)
                except (OSError, ValueError):
                    stop_event.set()
                    break
                if wake_r in readable:
                    try:
                        data = os.read(wake_r, 1024)
                    except OSError:
                        data = b""
                    if b"S" in data:
                        stop_event.set()
                        break
                if not channel.closed and (has_buffered or channel.fileno() in readable):
                    try:
                        msgs = channel.read_messages()
                    except ProtocolError as exc:
                        logger.error(f"EngineController control protocol error: {exc}")
                        fatal_occurred.set()
                        stop_event.set()
                        break
                    for msg in msgs:
                        if msg.get("type") == "engine_shutdown":
                            stop_event.set()
                            break
                    if channel.eof:
                        # Supervisor died or closed the channel -> self-terminate.
                        stop_event.set()
                        _arm_prepare_watchdog()
                        break
            # If controller has entered STARTING or RUNNING, cancel/shut it down
            # from this watcher thread so main thread is unblocked safely (no
            # signal-handler reentrancy deadlock!).
            with state_lock:
                cancelled[0] = True
                cur_state = state_box[0]
                can_shutdown = controller_holder[0] is not None and cur_state in (
                    _ST_STARTING,
                    _ST_RUNNING,
                )
            if can_shutdown:
                if cur_state == _ST_STARTING:
                    # Wait until main either aborts before calling start() or has
                    # entered controller.start(), preventing shutdown-before-start
                    # even across the CALL opcode boundary. Only bound the wait for
                    # non-Python C-builtin callables whose frame cannot be observed;
                    # for Python start() callables, never authorize shutdown() while
                    # main is still demonstrably in the pre-start handoff frame.
                    c_builtin_deadline = (
                        time.monotonic() + 2.0 if start_code_holder[0] is None else None
                    )
                    while _main_in_pre_start_handoff():
                        if (
                            c_builtin_deadline is not None
                            and time.monotonic() >= c_builtin_deadline
                        ):
                            break
                        time.sleep(0.001)
                    if start_exited.is_set() and not start_may_have_run[0]:
                        can_shutdown = False
                if can_shutdown:
                    _run_controller_shutdown()
            else:
                _arm_prepare_watchdog()
        finally:
            watcher_done.set()

    is_main = threading.current_thread() is threading.main_thread()
    prev_term = signal.getsignal(signal.SIGTERM) if is_main else None
    prev_int = signal.getsignal(signal.SIGINT) if is_main else None

    def _on_signal(_signum: int, _frame: Any) -> None:
        # Strictly async-signal-safe: only write 1 byte to self-pipe (no locks!).
        _wake(b"S")

    if is_main:
        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)

    watcher = threading.Thread(target=_control_watcher, name="engine-ctrl-watch", daemon=True)
    watcher.start()

    try:
        with contextlib.ExitStack() as stack:
            try:
                controller, worker_kwargs = controller_factory(engine_spec, _on_worker_death)
            except BaseException as exc:
                if not stop_event.is_set():
                    fatal_occurred.set()
                    code = type(exc).__name__
                    logger.error(f"EngineController preparation failed ({code}): {exc}")
                    _send_fatal_safe(channel, "startup", code, str(exc) or code)
                    stop_event.set()
                    _wake(b"S")
                controller = None
                worker_kwargs = {}

            if controller is not None and not stop_event.is_set():
                # Provision shared KV cache pool (e.g. Mooncake) for the engine's lifetime
                # when a kv_connector_config is configured, matching legacy serve.py.
                # Keep _prepare_watchdog armed through provisioning so control EOF
                # during pool setup cannot strand this process.
                llm_args_obj = worker_kwargs.get("llm_args")
                connector_cfg = getattr(llm_args_obj, "kv_connector_config", None)
                if connector_cfg is not None:
                    try:
                        from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import (
                            maybe_provision_pool,
                        )

                        stack.enter_context(maybe_provision_pool(connector_cfg))
                    except BaseException as exc:
                        if not stop_event.is_set():
                            fatal_occurred.set()
                            code = type(exc).__name__
                            logger.error(f"EngineController KV pool setup failed ({code}): {exc}")
                            _send_fatal_safe(channel, "startup", code, str(exc) or code)
                            stop_event.set()
                            _wake(b"S")
                        controller = None

            _cancel_prepare_watchdog()

            if controller is not None:
                # Atomically transition PREPARING -> STARTING unless stop already arrived.
                proceed = False
                _start = controller.start
                _start_code = getattr(getattr(_start, "__func__", _start), "__code__", None)
                if _start_code is None and callable(_start):
                    _start_code = getattr(getattr(_start, "__call__", None), "__code__", None)
                with state_lock:
                    if (
                        not cancelled[0]
                        and not stop_event.is_set()
                        and state_box[0] not in (_ST_STOPPING, _ST_STOPPED)
                    ):
                        start_code_holder[0] = _start_code
                        controller_holder[0] = controller
                        state_box[0] = _ST_STARTING
                        proceed = True

                if proceed:
                    started_ok = False
                    try:
                        started_ok = _invoke_start(_start, worker_kwargs)
                    except BaseException as exc:
                        if not stop_event.is_set():
                            fatal_occurred.set()
                            code = type(exc).__name__
                            logger.error(f"EngineController startup failed ({code}): {exc}")
                            _send_fatal_safe(channel, "startup", code, str(exc) or code)
                            stop_event.set()
                            _wake(b"S")
                        elif getattr(controller, "failure", None) is not None:
                            fatal_occurred.set()
                    finally:
                        start_exited.set()

                    if started_ok:
                        running = False
                        with state_lock:
                            if not stop_event.is_set() and state_box[0] not in (
                                _ST_STOPPING,
                                _ST_STOPPED,
                            ):
                                state_box[0] = _ST_RUNNING
                                running = True
                        if running:
                            epoch = str(engine_spec["engine_epoch"])
                            shm_token = getattr(controller, "response_shm_token", None)
                            worker_ids, expected_count = _extract_local_worker_identities(
                                controller
                            )
                            if not channel.send_raw(
                                msg_engine_ready(
                                    epoch,
                                    response_shm_token=shm_token,
                                    worker_identities=worker_ids or None,
                                    expected_worker_count=expected_count,
                                )
                            ):
                                logger.error("Failed to send engine_ready over control channel")
                                fatal_occurred.set()
                                stop_event.set()
                                _wake(b"S")
                            else:
                                # Wait until engine_shutdown, control_fd EOF, SIGTERM/SIGINT, or worker death.
                                stop_event.wait()
                        elif shutdown_started.is_set():
                            # Defensive: if start() completed concurrently with a
                            # racing shutdown(), run an idempotent shutdown pass so
                            # no worker can be left running.
                            try:
                                controller.shutdown()
                            except Exception as exc:
                                logger.error(f"Post-race EngineController shutdown error: {exc}")
                                fatal_occurred.set()
                # Ensure EngineController shuts down before exiting ExitStack (e.g. KV pool)
                # whenever start() actually ran or may have run.
                stop_event.set()
                _wake(b"S")
                if start_may_have_run[0]:
                    _run_controller_shutdown()
    finally:
        _cancel_prepare_watchdog()
        stop_event.set()
        _wake(b"S")
        if start_may_have_run[0]:
            _run_controller_shutdown()
        watcher.join(timeout=shutdown_wait_s)
        if is_main:
            if prev_term is not None:
                signal.signal(signal.SIGTERM, prev_term)
            if prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)
        channel.close()
        for fd in (wake_r, wake_w):
            try:
                os.close(fd)
            except OSError:
                pass
    return 1 if fatal_occurred.is_set() else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TensorRT-LLM supervised EngineController")
    parser.add_argument("--engine-spec-fd", type=int, required=True)
    parser.add_argument("--control-fd", type=int, required=True)
    args = parser.parse_args(argv)

    os.set_inheritable(args.engine_spec_fd, False)
    os.set_inheritable(args.control_fd, False)
    engine_spec = read_json_fd(args.engine_spec_fd, close=True)
    log_level = engine_spec.get("log_level")
    if isinstance(log_level, str) and log_level:
        logger.set_level(log_level)

    channel = ControlChannel.from_fd(args.control_fd)
    return run_engine_process(engine_spec, channel)


if __name__ == "__main__":
    sys.exit(main())
