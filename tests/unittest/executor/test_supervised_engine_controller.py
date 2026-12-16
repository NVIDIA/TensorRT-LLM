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

"""CPU tests for supervised worker startup, fixed result lanes and owner shutdown."""

import hashlib
import pickle
import threading
import time
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import zmq

from tensorrt_llm._startup_errors import is_worker_startup_error
from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec as wc
from tensorrt_llm.executor import worker as worker_mod
from tensorrt_llm.executor.ipc import IpcQueue
from tensorrt_llm.executor.utils import (
    ErrorResponse,
    PostprocWorkerConfig,
    SupervisedEngineConfig,
    namespace_client_id,
)
from tensorrt_llm.executor.zmq_wire import (
    ChannelTag,
    FrameAuthError,
    StrictProtoWireError,
    encode_cancel_batch,
    pack_raw_frame,
    unpack_raw_frame,
    worker_bridge,
)
from tensorrt_llm.executor.zmq_wire.control import ControlMethod, ZmqControlServer, _unpack_control
from tensorrt_llm.llmapi.engine_client import engine_controller as controller_mod
from tensorrt_llm.llmapi.engine_client.engine_controller import EngineController
from tensorrt_llm.llmapi.engine_client.executor import GenerationExecutor
from tensorrt_llm.llmapi.engine_client.grpc.capabilities import compute_local_tokenizer_fingerprint
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorFrontendProxy
from tensorrt_llm.llmapi.utils import ManagedThread

pytestmark = pytest.mark.cpu_only


class _Worker:
    await_response_task = worker_mod.GenerationExecutorWorker.await_response_task

    def __init__(self, **kwargs):
        self.engine = SimpleNamespace(_num_embeddings=32)
        self.llm_args = SimpleNamespace(max_batch_size=8)
        self.max_seq_len = 128
        self._await_response_helper = Mock(return_value=True)
        self.await_response_thread = ManagedThread(self.await_response_task, error_queue=Queue())
        self.cancelled = Queue()
        self._results = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def block_subordinates(self):
        pass

    def set_frontend_result_queues(self, queues):
        self.frontend_result_queues = queues

    def get_kv_cache_capacity(self):
        return {}

    def abort_request(self, handle):
        self.cancelled.put(handle)

    def _pop_result(self, handle):
        self._results.pop(handle, None)


@pytest.fixture
def session(monkeypatch, tmp_path):
    monkeypatch.setenv("TLLM_ENGINE_PROTO_MODE", "off")
    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)
    monkeypatch.setattr(wc, "_shm_root_dir", lambda: tmp_path)
    comm = SimpleNamespace(barrier=lambda: None, allgather=lambda item: [item])
    monkeypatch.setattr(worker_mod, "mpi_rank", lambda: 0)
    monkeypatch.setattr(worker_mod, "mpi_comm", lambda: comm)
    monkeypatch.setattr(worker_mod, "set_mpi_session_cpp", lambda _: None)
    threads = []

    def submit(task, **kwargs):
        future = Future()

        def run():
            try:
                future.set_result(task(**kwargs))
            except BaseException as exc:
                future.set_exception(exc)

        thread = threading.Thread(target=run, daemon=True)
        threads.append(thread)
        thread.start()
        return [future]

    def join_threads(timeout: float = 2.0) -> None:
        for thread in threads:
            thread.join(timeout=timeout)
            assert not thread.is_alive()

    yield SimpleNamespace(
        submit=Mock(side_effect=submit),
        shutdown=Mock(),
        shutdown_abort=Mock(),
        join=join_threads,
    )
    join_threads()


@pytest.mark.parametrize("num_lanes", [1, 4])
def test_owner_shutdown_and_lane_zero(session, num_lanes, tmp_path, monkeypatch):
    controller = EngineController(num_lanes=num_lanes, mpi_session=session)
    worker = _Worker()
    config = controller.config
    factory = Mock(return_value=worker)
    created_queues: dict[str, IpcQueue] = {}
    real_ipc_queue = worker_mod.IpcQueue

    def capture_ipc_queue(*args, **kwargs):
        queue = real_ipc_queue(*args, **kwargs)
        if kwargs.get("name"):
            created_queues[kwargs["name"]] = queue
        return queue

    monkeypatch.setattr(worker_mod, "IpcQueue", capture_ipc_queue)
    controller.start(worker_cls=factory, tokenizer=object())
    try:
        queues = session.submit.call_args.kwargs["worker_queues"]
        assert config.owner_hmac_key not in pickle.dumps(queues)
        assert config.owner_shutdown_addr.encode() not in pickle.dumps(queues)
        assert factory.call_args.kwargs["tokenizer"] is None
        assert factory.call_args.kwargs["hmac_key"] == config.rpc_hmac_key
        assert controller.response_shm_token == worker_bridge.get_worker_response_shm_token()
        assert controller.response_shm_token
        assert worker._await_response_helper.serve_engine_wire_mode == "strict"
        assert created_queues["worker_request_queue"].socket.rcvhwm == config.rcvhwm
        assert len(worker.frontend_result_queues) == num_lanes
        for lane in worker.frontend_result_queues:
            assert lane.queue.socket.sndhwm == config.sndhwm
            assert lane.queue.socket.immediate == 1
        info = controller.build_attach_info(0)
        assert "owner_hmac_key" not in info and "owner_shutdown_addr" not in info
        assert bytes.fromhex(info["rpc_hmac_key"]) == config.rpc_hmac_key
        assert bytes.fromhex(info["hmac_key"]) == config.hmac_key
        with pytest.raises(ValueError, match="launcher"):
            GenerationExecutorFrontendProxy(dict(info, mode="classic"), frontend_id=0)
        proxy = GenerationExecutor.create(model_world_size=1, _supervised_attach_info=info)
        try:
            proxy._start_dispatch_threads()
            assert proxy.dispatch_result_thread.is_alive()
            assert proxy._serve_engine_wire_mode == "strict"
            assert proxy.request_queue.socket.sndhwm == config.sndhwm
            assert proxy.result_queue.queue.socket.rcvhwm == config.rcvhwm
            assert proxy._proto_control_client is not None
            assert proxy.result_queue.queue._serve_engine_wire_strict
        finally:
            proxy.shutdown()
        assert not proxy.dispatch_result_thread.is_alive()
        assert proxy.request_queue.socket is None
        assert proxy.result_queue.queue.socket is None

        with wc.use_shm_token(controller.response_shm_token):
            location = wc.write_shm_bytes(b"orphan", prefix=wc._SHM_OUTPUT_PREFIX)
        path = tmp_path / location.name.lstrip("/")
        assert path.exists()

        def await_stop():
            assert worker.await_response_thread.stop_event.wait(5)
            return True

        worker._await_response_helper.side_effect = await_stop
        worker.await_response_thread.start()
    finally:
        controller.shutdown()
        controller.shutdown()
    assert not Path(config.ipc_dir).exists()
    assert not controller._monitor.is_alive()
    assert not path.exists()
    assert not worker.await_response_thread.is_alive()
    assert worker_bridge.get_worker_response_shm_token() is None
    session.shutdown.assert_called_once()
    session.shutdown_abort.assert_not_called()


@pytest.mark.parametrize("stuck", [False, True])
def test_shutdown_without_futures(session, stuck):
    submit = session.submit.side_effect

    remote_workers = []

    def submit_remote(task, **kwargs):
        remote_workers.extend(submit(task, **kwargs))
        return []

    session.submit.side_effect = submit_remote
    controller = EngineController(mpi_session=session, shutdown_timeout_s=0.5)
    worker = _Worker()
    release = threading.Event()
    entered = threading.Event()

    def publish():
        entered.set()
        return release.wait(5) if stuck else worker.await_response_thread.stop_event.wait(5)

    worker._await_response_helper.side_effect = publish
    controller.start(worker_cls=Mock(return_value=worker))
    worker.await_response_thread.start()
    try:
        assert entered.wait(2)
        controller.shutdown()
        assert not controller.mpi_futures
        if stuck:
            assert worker.await_response_thread.is_alive()
            assert not controller._owner_ack_received
            assert isinstance(controller.failure, TimeoutError)
            session.shutdown_abort.assert_called_once_with(grace=0, reason=controller.failure)
        else:
            assert controller.failure is None
            assert controller._owner_ack_received
            assert not worker.await_response_thread.is_alive()
            session.shutdown.assert_called_once_with(wait=False)
    finally:
        release.set()
        controller.shutdown()
        for future in remote_workers:
            future.result(timeout=2)


def test_duplicate_identities_ack(session, monkeypatch):
    put = IpcQueue.put
    get = IpcQueue.get
    replies = []

    def duplicate(queue, message, *args, **kwargs):
        if queue.name == "engine_init_status" and isinstance(message, tuple):
            put(queue, message, *args, **kwargs)
        return put(queue, message, *args, **kwargs)

    def record(queue, *args, **kwargs):
        reply = get(queue, *args, **kwargs)
        if queue.name == "worker_init_status_queue":
            replies.append(reply[0] if isinstance(reply, tuple) else reply)
        return reply

    monkeypatch.setattr(IpcQueue, "put", duplicate)
    monkeypatch.setattr(IpcQueue, "get", record)
    controller = EngineController(mpi_session=session, shutdown_timeout_s=2)
    controller.start(worker_cls=_Worker)
    controller.shutdown()
    assert controller.failure is None
    assert replies == ["IDENTITIES_ACK", "IDENTITIES_ACK", "READY_ACK"]


def test_frontend_privileges(session, monkeypatch):
    controller = EngineController(mpi_session=session)
    config = controller.config
    worker = _Worker()
    worker._results[42] = object()
    controller.start(worker_cls=Mock(return_value=worker))
    queue = IpcQueue((config.request_addr, config.hmac_key), is_server=False, socket_type=zmq.PUSH)
    try:
        worker.start_profile = Mock()
        worker.stop_profile = Mock()
        queues = Mock(wraps=IpcQueue)
        monkeypatch.setattr(worker_mod, "IpcQueue", queues)
        for request in (worker_mod.StartProfileRequest, worker_mod.StopProfileRequest):
            sub_tag, payload = worker_bridge.encode_profile_control_payload(
                request(ack_addr=("ipc://unused", b"key"))
            )
            frame = pack_raw_frame(ChannelTag.CONTROL_REQUEST, sub_tag, payload, config.hmac_key)
            with pytest.raises(worker_bridge.FrontendPermissionError):
                worker_bridge.worker_decode_raw_frame(frame, config.hmac_key, worker)
            queue.send_raw(frame)
        queue.send_raw(queue._sign_data(b"S"))
        queue.send_raw(pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, b"\xff", config.hmac_key))
        queue.put("invalid in strict mode")
        for tag, body in (
            (ChannelTag.SHUTDOWN_SENTINEL, b""),
            (
                ChannelTag.CLIENT_MESSAGE,
                encode_cancel_batch([7], all_flag=True).SerializeToString(),
            ),
        ):
            frame = pack_raw_frame(tag, 0, body, config.hmac_key)
            with pytest.raises(worker_bridge.FrontendPermissionError):
                worker_bridge.worker_decode_raw_frame(frame, config.hmac_key, worker)
            queue.send_raw(frame)
        worker_bridge.send_raw_proto(queue, ChannelTag.CLIENT_MESSAGE, 0, encode_cancel_batch([9]))
        assert worker.cancelled.get(timeout=3) == 9
        assert worker.cancelled.empty()
        worker.start_profile.assert_not_called()
        worker.stop_profile.assert_not_called()
        queues.assert_not_called()
        assert not controller.mpi_futures[0].done()
    finally:
        queue.close()
        controller.shutdown()


@pytest.mark.parametrize("unexpected", [False, True])
def test_publisher_failure_without_more_requests(session, monkeypatch, tmp_path, unexpected):
    died = threading.Event()
    controller = EngineController(
        num_lanes=3, mpi_session=session, on_worker_death=lambda _: died.set()
    )
    config = replace(controller.config, sndhwm=1, rcvhwm=1, bounded_send_timeout_ms=150)
    controller.config = config
    worker = _Worker()
    controller.start(worker_cls=Mock(return_value=worker))
    receivers = [
        IpcQueue(
            (addr, config.hmac_key),
            is_server=True,
            socket_type=zmq.PULL,
            socket_options={zmq.RCVHWM: 1},
            serve_engine_wire_strict=True,
        )
        for addr in config.result_addrs[:2]
    ]
    locations = []
    original_encode = worker_bridge._encode_lane_bytes

    def encode(*args, **kwargs):
        payload, written = original_encode(*args, **kwargs)
        with wc.use_shm_token(worker_bridge.get_worker_response_shm_token()):
            location = wc.write_shm_bytes(b"row")
        locations.append(location)
        return payload, [*written, location]

    def publish():
        if unexpected:
            raise ValueError("publisher crash")
        stalled = worker.frontend_result_queues[1].queue
        block = bytes(1024 * 1024)
        assert stalled.send_raw_noblock(block, timeout_ms=1000)
        for _ in range(32):
            if not stalled.send_raw_noblock(block, timeout_ms=20):
                break
        else:
            raise AssertionError("Stalled lane did not reach its queue limit")
        rows = [ErrorResponse(namespace_client_id(i, 1), "error", i + 1) for i in range(3)]
        worker_bridge.worker_publish_responses(worker, rows, mode="strict")

    monkeypatch.setattr(worker_bridge, "_encode_lane_bytes", encode)
    worker._await_response_helper.side_effect = publish
    try:
        worker.await_response_thread.start()
        assert died.wait(5)
        assert not worker.await_response_thread.is_alive()
        worker._await_response_helper.assert_called_once()
        if unexpected:
            assert isinstance(controller.failure, ValueError)
            assert str(controller.failure) == "publisher crash"
        else:
            assert isinstance(controller.failure, worker_bridge.BoundedSendTimeoutError)
            assert "lane 1" in str(controller.failure)
            assert len(locations) == 3
            assert wc.read_shm_bytes(locations[0]) == b"row"
            assert all(not (tmp_path / loc.name.lstrip("/")).exists() for loc in locations[1:])
            assert receivers[0].get(timeout=1).data
    finally:
        for receiver in receivers:
            receiver.close()
        controller.shutdown()
    assert all(not (tmp_path / loc.name.lstrip("/")).exists() for loc in locations)
    assert not controller._monitor.is_alive()
    assert not Path(config.ipc_dir).exists()


def test_classified_startup_error(session):
    controller = EngineController(mpi_session=session)
    with pytest.raises(RuntimeError, match="invalid checkpoint") as exc:
        controller.start(worker_cls=Mock(side_effect=ValueError("invalid checkpoint")))
    assert is_worker_startup_error(exc.value)
    assert isinstance(exc.value.__cause__, ValueError)
    session.shutdown_abort.assert_called_once()
    session.join()


def test_nonleader_failure_and_config_validation(session):
    failed = Future()
    failed.set_exception(RuntimeError("rank 1 failed"))
    session.submit = Mock(return_value=[Future(), failed])
    controller = EngineController(model_world_size=2, mpi_session=session)
    config = controller.config
    addrs = config.worker_queues(("status", b"key"))
    assert addrs.result_queue_addr == addrs.frontend_result_queue_addrs[0]
    assert config.owner_hmac_key not in pickle.dumps(addrs)
    with pytest.raises(ValueError):
        replace(config, owner_hmac_key=config.rpc_hmac_key)
    with pytest.raises(ValueError):
        replace(config, sndhwm=0)
    with pytest.raises(StrictProtoWireError):
        controller.start(postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=1))
    session.submit.assert_not_called()
    with pytest.raises(RuntimeError, match="rank 1 failed"):
        controller.start()
    session.shutdown_abort.assert_called_once()


def test_get_info_without_pickled_tokenizer(tmp_path: Path):
    worker = _Worker()
    worker._hf_model_dir = tmp_path
    (tmp_path / "config.json").write_text('{"bos_token_id":0,"pad_token_id":0,"eos_token_id":2}')
    (tmp_path / "generation_config.json").write_text('{"eos_token_id":[2,3]}')
    (tmp_path / "tokenizer.json").write_bytes(b"{}")
    worker.engine.stream_interval = 4
    worker.engine.is_encoder_decoder = True
    worker.llm_args.enable_chunked_prefill = True
    server = ZmqControlServer(worker, "inproc://info", b"test")
    worker.supervised_config = True
    server.prepare_metadata()
    caps = server._get_info().capabilities
    assert caps.model.chunked_prefill and caps.model.is_encoder_decoder
    assert caps.model.stream_interval == 4
    assert caps.model.HasField("pad_token_id") and caps.model.pad_token_id == 0
    assert caps.tokenizer.vocab_size == 0
    assert caps.model.vocab_size == 32
    for group in (caps.tokenizer, caps.model):
        assert list(group.eos_token_ids) == [2, 3]
        assert group.HasField("bos_token_id") and group.bos_token_id == 0
    digest = hashlib.sha256(b"{}").hexdigest().encode()
    assert (
        caps.tokenizer.files_sha256 == hashlib.sha256(b"tokenizer.json\0" + digest + b"\n").digest()
    )
    assert caps.stop.max_sequences == (2**31 - 1) // 7
    assert caps.stop.bad_sequences
    assert caps.sampling.temperature.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
    assert caps.logprobs.max_top_k > 0 and caps.logprobs.prompt.supported
    mode = SimpleNamespace(use_one_engine=lambda: True, is_sa=lambda: False)
    worker.llm_args.speculative_config = SimpleNamespace(spec_dec_mode=mode)
    features = SimpleNamespace(min_p=False, penalties=False, logit_edits=False, raw_logprobs=True)
    worker.engine.sampler = SimpleNamespace(sampling_capabilities=lambda: features)
    server.prepare_metadata()
    caps = server._get_info().capabilities
    assert caps.logprobs.HasField("max_top_k") and caps.logprobs.max_top_k == 0
    assert not caps.logprobs.prompt.supported
    assert list(caps.stop.min_tokens.values) == [0]
    assert list(caps.logprobs.modes) == [pb.request_pb2.LOGPROBS_MODE_RAW]
    assert caps.sampling.max_num_sequences == 1
    assert list(caps.sampling.min_p.values) == [0]
    assert not caps.stop.bad_sequences and not caps.sampling.logit_bias.supported
    assert (
        caps.sampling.repetition_penalty.kind
        == pb.capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY
    )
    features.min_p = features.penalties = True
    features.raw_logprobs = False
    server.prepare_metadata()
    caps = server._get_info().capabilities
    assert not caps.logprobs.HasField("max_top_k")
    assert not caps.logprobs.modes
    assert caps.sampling.min_p.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY
    assert caps.sampling.repetition_penalty.kind == pb.capabilities_pb2.PARAM_DOMAIN_KIND_ANY


def test_inline_wire_vectors():
    shutdown = bytes.fromhex(
        "530500000000bada9cee003f763fa2066e4dfe4298b31f43ab840e6e8727391d358a55b2b283"
    )
    assert pack_raw_frame(ChannelTag.SHUTDOWN_SENTINEL, 0, b"", b"key") == shutdown
    with pytest.raises(FrameAuthError):
        unpack_raw_frame(shutdown, b"wrong")
    control = bytes.fromhex(
        "530601000000000000000000002aaec7ba67395b2dc7d6131d2d1504e5f217b18e340a10ffc8418880096deb31d6"
    )
    assert _unpack_control(control, b"key") == (ControlMethod.GET_INFO, 42, b"")


def test_private_directory_and_invalid_limits(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    for kwargs in (
        {"num_lanes": 0},
        {"num_lanes": 1.5},
        {"sndhwm": 0},
        {"bounded_send_timeout_ms": -1},
    ):
        with pytest.raises(ValueError):
            SupervisedEngineConfig.allocate(**kwargs)
    assert not list(tmp_path.iterdir())
    config = SupervisedEngineConfig.allocate(ipc_dir=str(tmp_path / "engine"))
    assert Path(config.ipc_dir).stat().st_mode & 0o777 == 0o700
    config2 = SupervisedEngineConfig.allocate(ipc_dir=str(tmp_path / "engine"))
    endpoints1 = {
        config.request_addr,
        *config.result_addrs,
        config.control_addr,
        config.owner_shutdown_addr,
    }
    endpoints2 = {
        config2.request_addr,
        *config2.result_addrs,
        config2.control_addr,
        config2.owner_shutdown_addr,
    }
    assert endpoints1.isdisjoint(endpoints2)
    public = tmp_path / "public"
    public.mkdir()
    public.chmod(0o755)
    with pytest.raises(ValueError, match="private"):
        SupervisedEngineConfig.allocate(ipc_dir=str(public))


def test_shutdown_before_start(session):
    controller = EngineController(mpi_session=session)
    controller.shutdown()
    controller.shutdown()
    session.shutdown.assert_called_once()
    session.submit.assert_not_called()
    assert not Path(controller.config.ipc_dir).exists()
    with pytest.raises(RuntimeError, match="restart"):
        controller.start()


@pytest.mark.parametrize("stage", ["status", "pool", "ready"])
def test_cancel_startup(session, monkeypatch, stage):
    entered = threading.Event()
    controller = EngineController(mpi_session=session if stage == "ready" else None)

    def create_pool(**kwargs):
        entered.set()
        assert controller._stop.wait(3)
        return session

    pool = Mock(side_effect=create_pool)
    monkeypatch.setattr(controller_mod, "MpiPoolSession", pool)
    status = Mock()

    def create_status(**kwargs):
        if stage == "status":
            entered.set()
            assert controller._stop.wait(3)
        return status

    def poll(timeout):
        entered.set()
        assert controller._stop.wait(3)
        return False

    monkeypatch.setattr(controller_mod, "IpcQueue", create_status)
    status.poll.side_effect = poll
    session.submit = Mock(return_value=[Future()])
    errors = Queue()

    def start():
        try:
            controller.start()
        except RuntimeError as exc:
            errors.put(exc)

    starter = threading.Thread(target=start, daemon=True)
    starter.start()
    assert entered.wait(3)
    controller.shutdown()
    starter.join(timeout=2)
    assert not starter.is_alive()
    assert "cancelled" in str(errors.get_nowait())
    status.close.assert_called_once()
    if stage == "pool":
        pool.assert_called_once()
        session.shutdown.assert_called_once()
    else:
        pool.assert_not_called()
    if stage == "ready":
        session.submit.assert_called_once()
        session.shutdown_abort.assert_called_once()
    else:
        session.submit.assert_not_called()
    assert controller._monitor is None
    assert not Path(controller.config.ipc_dir).exists()


def test_startup_timeout(session, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(controller_mod.time, "monotonic", lambda: clock[0])

    def submit_and_expire(*args, **kwargs):
        clock[0] += 1.0
        return [Future()]

    session.submit = Mock(side_effect=submit_and_expire)
    controller = EngineController(mpi_session=session, startup_timeout_s=0.05)
    with pytest.raises(TimeoutError, match="startup"):
        controller.start()
    session.submit.assert_called_once()
    session.shutdown_abort.assert_called_once()
    assert not Path(controller.config.ipc_dir).exists()


@pytest.mark.parametrize("stage", ["status", "pool", "submit", "monitor"])
def test_startup_resource_failure(session, monkeypatch, stage):
    controller = EngineController(mpi_session=None if stage == "pool" else session)
    error = RuntimeError(f"failed {stage}")
    status = Mock()
    monkeypatch.setattr(
        controller_mod,
        "IpcQueue",
        Mock(return_value=status, side_effect=error if stage == "status" else None),
    )
    monkeypatch.setattr(controller_mod, "MpiPoolSession", Mock(side_effect=error))
    session.submit = Mock(return_value=[Future()], side_effect=error if stage == "submit" else None)
    monkeypatch.setattr(controller, "_wait_ready", Mock())
    monkeypatch.setattr(threading.Thread, "start", Mock(side_effect=error))
    with pytest.raises(RuntimeError, match=f"failed {stage}"):
        controller.start()
    controller.shutdown()
    if stage != "status":
        status.close.assert_called_once()
    if stage == "status":
        session.shutdown.assert_called_once()
    elif stage != "pool":
        session.shutdown_abort.assert_called_once()
    assert controller._monitor is None
    assert not Path(controller.config.ipc_dir).exists()


@pytest.mark.parametrize("failure", ["pending", "no_ack", "rank", "rank0", "manager", "future"])
def test_bounded_shutdown(session, monkeypatch, tmp_path, failure):
    controller = EngineController(mpi_session=session, model_world_size=2, shutdown_timeout_s=0.15)
    futures = [Future(), Future()]
    session.submit = Mock(return_value=futures)
    session.check_worker_error = Mock(return_value=None)
    session.abandon = Mock()
    monkeypatch.setattr(controller, "_wait_ready", Mock())
    controller.start()
    controller.response_shm_token = "deadbeef"
    with wc.use_shm_token(controller.response_shm_token):
        orphan = wc.write_shm_bytes(b"orphan", prefix=wc._SHM_OUTPUT_PREFIX)

    def sent(*args, **kwargs):
        futures[0].set_result(None)
        if failure in ("rank", "rank0"):
            dead = SimpleNamespace(rank=0 if failure == "rank0" else 1, pid=42)
            calls = [0]

            def fake_find_dead_worker(rank=None):
                calls[0] += 1
                if calls[0] == 1:
                    return None
                if rank is None or rank == dead.rank:
                    return dead
                return None

            controller._processes.find_dead_worker = Mock(side_effect=fake_find_dead_worker)
        elif failure == "no_ack":
            futures[1].set_result(None)
        elif failure == "manager":
            session.check_worker_error.side_effect = [None, RuntimeError("manager died")]
        elif failure == "future":
            futures[1].set_exception(RuntimeError("future failed"))
        return True

    sentinel = Mock(side_effect=sent)
    monkeypatch.setattr(controller_mod, "send_shutdown_sentinel", sentinel)
    began = time.monotonic()
    shutdown = threading.Thread(target=controller.shutdown, daemon=True)
    shutdown.start()
    shutdown.join(timeout=2)
    assert not shutdown.is_alive()
    assert time.monotonic() - began < 1
    sentinel.assert_called_once()
    session.abandon.assert_called_once()
    session.shutdown.assert_not_called()
    assert not controller._monitor.is_alive()
    assert not Path(controller.config.ipc_dir).exists()
    path = tmp_path / orphan.name.lstrip("/")
    if failure != "rank0" and not futures[1].done():
        assert path.exists()
        with wc.use_shm_token(controller.response_shm_token):
            late = wc.write_shm_bytes(b"late", prefix=wc._SHM_OUTPUT_PREFIX)
        futures[1].set_result(None)
        assert not (tmp_path / late.name.lstrip("/")).exists()
    assert not path.exists()
    if failure in ("pending", "no_ack"):
        assert isinstance(controller.failure, TimeoutError)
        assert session.check_worker_error.call_count >= 2
    elif failure == "rank0":
        assert "rank 0" in str(controller.failure)
    else:
        assert failure in str(controller.failure)


@pytest.mark.parametrize("contents", [None, "{", "unreadable"])
def test_legacy_get_info_skips_metadata(tmp_path, monkeypatch, contents):
    worker = _Worker()
    worker.supervised_config = None
    worker._hf_model_dir = tmp_path
    if contents:
        for name in ("config.json", "generation_config.json", "tokenizer.json"):
            (tmp_path / name).write_text(contents)
    server = ZmqControlServer(worker, "inproc://info", b"test")
    read_text = None
    if contents == "unreadable":
        read_text = Mock(side_effect=PermissionError())
        monkeypatch.setattr(Path, "read_text", read_text)
    server.prepare_metadata()
    caps = server._get_info().capabilities
    assert caps.model.vocab_size == 32
    assert not caps.HasField("tokenizer")
    assert not caps.HasField("sampling")
    if read_text is not None:
        read_text.assert_not_called()
    worker.supervised_config = True
    server.prepare_metadata()
    assert server._get_info().capabilities.tokenizer.vocab_size == 0


def test_fingerprint_parity_and_eos_union(tmp_path, monkeypatch):
    worker = _Worker()
    worker.supervised_config = True
    worker.engine.max_num_active_requests = 3
    worker._hf_model_dir = tmp_path
    (tmp_path / "config.json").write_text('{"eos_token_id":[9,2]}')
    (tmp_path / "generation_config.json").write_text('{"eos_token_id":[2,7]}')
    files = {
        "tokenizer.json": '{"model":{"vocab":{"a":0}},"added_tokens":[{"content":"b","id":1}]}',
        "tokenizer_config.json": '{"bos_token":"a","eos_token":"b"}',
        "generation_config.json": '{"eos_token_id":[5,1]}',
    }
    tokenizer = SimpleNamespace(vocab_size=2, bos_token_id=0, eos_token_id=1)
    fingerprints = []
    for index, names in enumerate((list(files), list(reversed(files)))):
        root = tmp_path / str(index)
        root.mkdir()
        for name in names:
            (root / name).write_text(files[name])
        worker._tokenizer_dir = root
        expected = compute_local_tokenizer_fingerprint(tokenizer, tmp_path, tokenizer_dir=root)
        server = ZmqControlServer(worker, "inproc://info", b"test")
        server.prepare_metadata()
        with monkeypatch.context() as patch:
            patch.setattr(
                Path, "open", Mock(side_effect=AssertionError("unexpected RPC disk access"))
            )
            caps = server._get_info().capabilities
        assert caps.tokenizer == expected.to_proto()
        assert caps.tokenizer.vocab_size == 2
        assert caps.model.vocab_size == 32
        assert len(caps.tokenizer.files_sha256) == 32
        assert list(caps.model.eos_token_ids) == [9, 2, 7, 1]
        assert caps.sampling.max_num_sequences == 3
        fingerprints.append(caps.tokenizer.files_sha256)
    assert fingerprints[0] == fingerprints[1]


def test_monitor_failure_after_ready(session, monkeypatch):
    controller = EngineController(mpi_session=session, shutdown_timeout_s=2)
    start = threading.Thread.start

    def fail_monitor(thread):
        if thread.name == "engine_monitor":
            raise RuntimeError("monitor failed")
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", fail_monitor)
    with pytest.raises(RuntimeError, match="monitor failed"):
        controller.start(worker_cls=_Worker)
    assert controller.mpi_futures[0].done()
    assert controller.mpi_futures[0].exception() is None
    assert controller._monitor is None
    assert not Path(controller.config.ipc_dir).exists()


def test_partial_worker_queue_setup(session, monkeypatch):
    controller = EngineController(mpi_session=session, num_lanes=2)
    queues = []

    def create_queue(*args, **kwargs):
        if kwargs["name"] == "worker_result_queue_1":
            raise RuntimeError("lane creation failed")
        queue = IpcQueue(*args, **kwargs)
        queues.append(queue)
        return queue

    monkeypatch.setattr(worker_mod, "IpcQueue", create_queue)
    monkeypatch.setattr(worker_mod, "FusedIpcQueue", create_queue)
    with pytest.raises(RuntimeError, match="lane creation failed"):
        controller.start(worker_cls=_Worker)
    assert len(queues) == 4
    assert all(queue.socket is None for queue in queues)
    assert not Path(controller.config.ipc_dir).exists()


@pytest.mark.parametrize("collective", [False, True])
def test_publisher_timeout_prevents_second_join(session, monkeypatch, tmp_path, collective):
    controller = EngineController(mpi_session=session, shutdown_timeout_s=2)
    worker = _Worker()
    thread = Mock()
    thread.is_alive.return_value = True
    worker.await_response_thread = thread
    controller.start(worker_cls=Mock(return_value=worker))
    with wc.use_shm_token(controller.response_shm_token):
        location = wc.write_shm_bytes(b"live", prefix=wc._SHM_OUTPUT_PREFIX)
    path = tmp_path / location.name.lstrip("/")
    controller.shutdown()
    assert worker._publisher_stop_timed_out
    assert isinstance(controller.failure, RuntimeError)
    # Publisher is still alive, so controller must not sweep its active SHM segment.
    assert path.exists()
    wc.unlink_shm(location)
    worker.rpc_server = None
    worker.doing_shutdown = False
    worker.llm_args.backend = "pytorch"
    worker._shutdown_rank_local = lambda: worker_mod.GenerationExecutorWorker._shutdown_rank_local(
        worker
    )
    monkeypatch.setattr(worker_mod, "uses_collective_shutdown", lambda _: collective)
    with pytest.raises(RuntimeError, match="publisher is still running"):
        worker_mod.GenerationExecutorWorker.shutdown(worker)
    thread.join.assert_called_once_with(timeout=worker_mod._AWAIT_RESPONSE_STOP_TIMEOUT_S)
    for lane in worker.frontend_result_queues:
        lane.close()
    worker_bridge.reset_worker_wire_state()


def test_worker_exit_failure_does_not_ack_owner(session):
    class _FailingExitWorker(_Worker):
        def __exit__(self, *args):
            raise RuntimeError("engine teardown failed")

    submitted = []
    real_submit = session.submit

    def submit_without_futures(task, **kwargs):
        submitted.extend(real_submit(task, **kwargs))
        return []

    session.submit = submit_without_futures
    controller = EngineController(mpi_session=session, shutdown_timeout_s=0.3)
    controller.start(worker_cls=_FailingExitWorker)
    controller.shutdown()
    assert not controller._owner_ack_received
    assert isinstance(controller.failure, TimeoutError)
    with pytest.raises(RuntimeError, match="engine teardown failed"):
        submitted[0].result(timeout=5)


@pytest.mark.parametrize("future_order", ["rank0_first", "rank1_first", "rank1_rank0_wedged"])
@pytest.mark.parametrize("wait_for_monitor", [True, False])
def test_nonleader_failure_still_stops_rank_zero(session, future_order, wait_for_monitor):
    rank1_future: Future = Future()
    rank2_future: Future = Future()
    rank0_futures: list[Future] = []
    real_submit = session.submit

    def submit_ranks(task, **kwargs):
        submitted = real_submit(task, **kwargs)
        rank0_futures.extend(submitted)
        if future_order == "rank0_first":
            return [*submitted, rank1_future]
        if future_order == "rank1_first":
            return [rank1_future, *submitted]
        return [rank1_future, *submitted, rank2_future]

    session.submit = Mock(side_effect=submit_ranks)
    session.abandon = Mock()
    died = threading.Event()
    controller = EngineController(
        mpi_session=session,
        model_world_size=1,
        shutdown_timeout_s=2.0,
        on_worker_death=lambda _exc: died.set(),
    )
    controller.start(worker_cls=_Worker)
    if not wait_for_monitor:
        # Stop the monitor first so shutdown() sees failure=None while rank 1 is already failed.
        controller._stop.set()
        controller._monitor.join(timeout=5)
        controller._stop.clear()
        assert controller.failure is None
    rank1_future.set_exception(RuntimeError("rank 1 died"))
    if wait_for_monitor:
        assert died.wait(3)
    controller.shutdown()
    assert controller._owner_ack_received
    rank0_futures[0].result(timeout=5)
    assert isinstance(controller.failure, RuntimeError)
    assert "rank 1 died" in str(controller.failure)
    session.abandon.assert_called_once()
    session.shutdown.assert_not_called()
    assert not Path(controller.config.ipc_dir).exists()


def test_rejects_wait_shutdown_session(session):
    session._wait_shutdown = True
    with pytest.raises(ValueError, match="wait_shutdown"):
        EngineController(mpi_session=session)


def test_encode_only_rejects_supervised_attach_info(monkeypatch):
    from tensorrt_llm._torch.pyexecutor import py_executor_creator
    from tensorrt_llm.llmapi.llm import BaseLLM, _TorchLLM

    base_build = Mock()
    create_encoder = Mock()
    monkeypatch.setattr(BaseLLM, "_build_model", base_build)
    monkeypatch.setattr(py_executor_creator, "create_encoder_executor", create_encoder)
    llm = _TorchLLM.__new__(_TorchLLM)
    llm._supervised_attach_info = {"mode": "supervised"}
    llm.args = SimpleNamespace(encode_only=True)
    with pytest.raises(ValueError, match="encode_only=True"):
        llm._build_model()
    base_build.assert_not_called()
    create_encoder.assert_not_called()


def test_attached_pre_shutdown_waits_for_inflight_submit_before_abort():
    from tensorrt_llm.executor.request import CancellingRequest, GenerationRequest
    from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorFrontendProxy
    from tensorrt_llm.sampling_params import SamplingParams

    proxy = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    proxy._results = {}
    proxy._thinking_lock = threading.Lock()
    proxy._thinking_requests = {}
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy.doing_shutdown = False
    proxy._serve_engine_wire_mode = "off"
    proxy._frontend_postproc_pool = None
    proxy._start_dispatch_threads = lambda: None
    proxy._handle_background_error = lambda: None
    proxy._get_next_client_id = lambda: 7
    proxy._get_logprob_params = lambda _req: None

    sent_events: list[str] = []
    entered_send = threading.Event()
    release_send = threading.Event()

    def fake_send_request(req):
        if isinstance(req, CancellingRequest):
            sent_events.append(f"cancel:{req.id}")
            return True
        entered_send.set()
        assert release_send.wait(5)
        sent_events.append(f"submit:{req.id}")
        return True

    proxy._send_request = fake_send_request
    request = GenerationRequest(prompt_token_ids=[1, 2], sampling_params=SamplingParams())

    submit_errors: list[BaseException] = []

    def run_submit():
        try:
            proxy.submit(request)
        except BaseException as exc:  # noqa: BLE001
            submit_errors.append(exc)

    submit_thread = threading.Thread(target=run_submit)
    submit_thread.start()
    assert entered_send.wait(5)

    shutdown_thread = threading.Thread(target=proxy.pre_shutdown)
    shutdown_thread.start()
    deadline = time.monotonic() + 2.0
    while not proxy.doing_shutdown and time.monotonic() < deadline:
        time.sleep(0.005)
    assert proxy.doing_shutdown
    assert sent_events == []

    release_send.set()
    submit_thread.join(timeout=5)
    shutdown_thread.join(timeout=5)
    assert not submit_thread.is_alive()
    assert not shutdown_thread.is_alive()
    assert submit_errors == []
    assert sent_events == ["submit:7", "cancel:7"]


def test_attached_pre_shutdown_timeout_rejects_late_submission_on_request_sender():
    import pickle
    from queue import Queue

    from tensorrt_llm.executor.request import CancellingRequest, GenerationRequest
    from tensorrt_llm.llmapi.engine_client.proxy import (
        GenerationExecutorFrontendProxy,
        _RequestSender,
    )
    from tensorrt_llm.sampling_params import SamplingParams

    sent_payloads: list[object] = []

    class _FakeQueue:
        def put(self, batch):
            for payload in batch:
                sent_payloads.append(pickle.loads(payload))

    sender = _RequestSender(
        _FakeQueue(), Queue(), serve_engine_wire_mode="off", batch_requests=False
    )
    proxy = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    proxy._results = {}
    proxy._thinking_lock = threading.Lock()
    proxy._thinking_requests = {}
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy.doing_shutdown = False
    proxy._serve_engine_wire_mode = "off"
    proxy._frontend_postproc_pool = None
    proxy._request_sender = sender
    proxy.request_queue = _FakeQueue()
    proxy._start_dispatch_threads = lambda: None
    proxy._handle_background_error = lambda: None
    proxy._get_next_client_id = lambda: 9
    proxy._get_logprob_params = lambda _req: None
    proxy._wait_inflight_submits = lambda timeout=0.0: None
    proxy._retire_postprocessed_result = lambda rid, res: proxy._results.pop(rid, None)

    entered_prompt_tail = threading.Event()
    release_prompt_tail = threading.Event()

    def slow_prompt_tail(_req):
        entered_prompt_tail.set()
        assert release_prompt_tail.wait(5)
        return None

    proxy._prompt_tail = slow_prompt_tail
    request = GenerationRequest(prompt_token_ids=[1, 2], sampling_params=SamplingParams())

    submit_errors: list[BaseException] = []

    def run_submit():
        try:
            proxy.submit(request)
        except BaseException as exc:  # noqa: BLE001
            submit_errors.append(exc)

    submit_thread = threading.Thread(target=run_submit)
    submit_thread.start()
    assert entered_prompt_tail.wait(5)

    # pre_shutdown times out immediately, closes submissions on _RequestSender, and sends cancel.
    proxy.pre_shutdown()
    assert sender._submissions_closed
    assert not proxy._send_request(request)

    release_prompt_tail.set()
    submit_thread.join(timeout=5)
    sender.close(timeout=5.0)
    assert not submit_thread.is_alive()
    assert len(submit_errors) == 1
    assert isinstance(submit_errors[0], Exception)
    assert len(sent_payloads) == 1
    assert isinstance(sent_payloads[0], CancellingRequest)
    assert sent_payloads[0].id == 9


def test_non_supervised_publisher_timeout_skips_unbounded_join(monkeypatch):
    thread = Mock()
    thread.is_alive.return_value = True
    worker = SimpleNamespace(
        engine=object(),
        rpc_server=None,
        _publisher_stop_timed_out=True,
        await_response_thread=thread,
        doing_shutdown=False,
        llm_args=SimpleNamespace(backend="pytorch"),
    )
    worker._shutdown_rank_local = lambda: worker_mod.GenerationExecutorWorker._shutdown_rank_local(
        worker
    )
    monkeypatch.setattr(worker_mod, "uses_collective_shutdown", lambda _: False)
    with pytest.raises(RuntimeError, match="publisher is still running"):
        worker_mod.GenerationExecutorWorker.shutdown(worker)
    thread.join.assert_not_called()


def test_nonleader_process_death_does_not_mask_rank_zero_death():
    import subprocess
    import sys

    from tensorrt_llm.executor.worker_process_monitor import (
        WorkerProcessMonitor,
        capture_worker_process_identity,
    )

    rank0 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.15)"])
    rank1 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.02)"])
    monitor = WorkerProcessMonitor()
    try:
        monitor.register(
            [
                capture_worker_process_identity(0, rank0.pid),
                capture_worker_process_identity(1, rank1.pid),
            ]
        )
        rank1.wait(timeout=5)
        first_dead = monitor.find_dead_worker()
        assert first_dead is not None and first_dead.rank == 1
        assert monitor.find_dead_worker(rank=0) is None
        rank0.wait(timeout=5)
        dead_rank0 = monitor.find_dead_worker(rank=0)
        assert dead_rank0 is not None and dead_rank0.rank == 0
    finally:
        monitor.close()
        rank0.wait(timeout=5)
        rank1.wait(timeout=5)
