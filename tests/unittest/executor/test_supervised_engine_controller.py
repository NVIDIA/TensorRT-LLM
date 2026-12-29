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
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue
from types import SimpleNamespace
from typing import Any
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
    supervised_config: Any = None
    _hf_model_dir: Any = None
    _tokenizer_dir: Any = None
    _publisher_stop_timed_out: bool = False
    rpc_server: Any = None
    doing_shutdown: bool = False
    start_profile: Any
    stop_profile: Any
    _shutdown_rank_local: Any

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
        assert isinstance(proxy, GenerationExecutorFrontendProxy)
        try:
            proxy._start_dispatch_threads()
            assert proxy.dispatch_result_thread is not None
            assert proxy.dispatch_result_thread.is_alive()
            assert proxy._serve_engine_wire_mode == "strict"
            assert proxy.request_queue is not None
            assert proxy.result_queue is not None
            assert proxy.request_queue.socket.sndhwm == config.sndhwm
            assert proxy.result_queue.queue.socket.rcvhwm == config.rcvhwm
            assert proxy._proto_control_client is not None
            assert proxy.result_queue.queue._serve_engine_wire_strict
        finally:
            proxy.shutdown()
        assert proxy.dispatch_result_thread is not None
        assert not proxy.dispatch_result_thread.is_alive()
        assert proxy.request_queue is not None
        assert proxy.result_queue is not None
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
    # Generated request-<12 hex> adds 21 bytes ("/request-" + 12 hex), so a
    # private directory > 86 bytes exceeds Linux's 107-byte AF_UNIX limit.
    pad_len = max(1, 94 - len(str(tmp_path.absolute())) - 1)
    long_dir = tmp_path / ("d" * pad_len)
    long_dir.mkdir(mode=0o700)
    with pytest.raises(ValueError, match="107-byte"):
        SupervisedEngineConfig.allocate(ipc_dir=str(long_dir))
    nonexistent_long = tmp_path / ("n" * pad_len)
    with pytest.raises(ValueError, match="107-byte"):
        SupervisedEngineConfig.allocate(ipc_dir=str(nonexistent_long))
    assert not nonexistent_long.exists()
    other_dir = tmp_path / "other"
    with pytest.raises(ValueError, match="ipc_dir"):
        SupervisedEngineConfig(
            ipc_dir=str(tmp_path / "engine"),
            request_addr=f"ipc://{other_dir}/request",
            result_addrs=(f"ipc://{tmp_path / 'engine'}/r0",),
            control_addr=f"ipc://{tmp_path / 'engine'}/control",
            owner_shutdown_addr=f"ipc://{tmp_path / 'engine'}/owner",
            engine_epoch="123456789abc",
            hmac_key=b"a",
            rpc_hmac_key=b"b",
            owner_hmac_key=b"c",
        )
    with pytest.raises(ValueError, match="absolute"):
        SupervisedEngineConfig(
            ipc_dir="relative_ipc_dir",
            request_addr=f"ipc://{tmp_path / 'engine'}/request",
            result_addrs=(f"ipc://{tmp_path / 'engine'}/r0",),
            control_addr=f"ipc://{tmp_path / 'engine'}/control",
            owner_shutdown_addr=f"ipc://{tmp_path / 'engine'}/owner",
            engine_epoch="123456789abc",
            hmac_key=b"a",
            rpc_hmac_key=b"b",
            owner_hmac_key=b"c",
        )
    with pytest.raises(ValueError, match="absolute"):
        SupervisedEngineConfig(
            ipc_dir=str(tmp_path / "engine"),
            request_addr="ipc://relative_ipc_dir/request",
            result_addrs=(f"ipc://{tmp_path / 'engine'}/r0",),
            control_addr=f"ipc://{tmp_path / 'engine'}/control",
            owner_shutdown_addr=f"ipc://{tmp_path / 'engine'}/owner",
            engine_epoch="123456789abc",
            hmac_key=b"a",
            rpc_hmac_key=b"b",
            owner_hmac_key=b"c",
        )
    base_attach = {
        "mode": "supervised",
        "lane_id": 0,
        "engine_epoch": "123456789abc",
        "model_world_size": 1,
        "request_addr": "ipc://relative_ipc_dir/request",
        "result_addrs": [f"ipc://{tmp_path / 'engine'}/r0"],
        "hmac_key": b"a".hex(),
        "control_addr": f"ipc://{tmp_path / 'engine'}/control",
        "rpc_hmac_key": b"b".hex(),
        "rcvhwm": 1,
        "sndhwm": 1,
        "bounded_send_timeout_ms": 100,
    }
    for bad_attach in (
        base_attach,
        dict(base_attach, dead_marker_path=""),
        dict(base_attach, dead_marker_path="relative/engine_dead-123456789abc"),
    ):
        proxy = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
        with pytest.raises(ValueError, match="dead_marker_path"):
            proxy.__init__(bad_attach, frontend_id=0)
        # Partially initialized frontend proxy must tear down cleanly in __del__/shutdown.
        proxy.shutdown()
    # Valid absolute dead_marker_path (even with nonexistent parent dir) + later init failure
    # must also tear down cleanly without AttributeError in shutdown()/__del__().
    from tensorrt_llm.executor.postproc_worker import PostprocWorkerConfig
    from tensorrt_llm.executor.zmq_wire import StrictProtoWireError

    postproc_proxy = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    with pytest.raises(StrictProtoWireError, match="postprocess"):
        postproc_proxy.__init__(
            dict(
                base_attach,
                request_addr=f"ipc://{tmp_path / 'missing_dir'}/request",
                dead_marker_path=str(tmp_path / "missing_dir" / "engine_dead-123456789abc"),
            ),
            frontend_id=0,
            postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=1),
        )
    postproc_proxy.shutdown()


def test_shutdown_before_start(session):
    controller = EngineController(mpi_session=session)
    controller.shutdown()
    controller.shutdown()
    session.shutdown.assert_called_once()
    session.submit.assert_not_called()
    assert not Path(controller.config.ipc_dir).exists()
    with pytest.raises(RuntimeError, match="restart"):
        controller.start()


@pytest.mark.parametrize(
    "stage",
    ["status", "pool", "pool_blocked", "submit", "submit_locked", "submit_error", "ready"],
)
def test_cancel_startup(session, monkeypatch, stage):
    entered = threading.Event()
    release_pool = threading.Event()
    pool_closed = threading.Event()
    release_submit = threading.Event()
    abort_entered = threading.Event()
    release_abort = threading.Event()
    submit_aborted = threading.Event()
    is_submit_stage = stage in ("submit", "submit_locked", "submit_error")
    controller = EngineController(
        mpi_session=session if (is_submit_stage or stage == "ready") else None,
        shutdown_timeout_s=0.15 if stage == "submit_locked" else 1.0,
    )

    def create_pool(**kwargs):
        entered.set()
        if stage == "pool_blocked":
            # Intentionally ignore controller._stop so pool creation stays blocked past shutdown.
            assert release_pool.wait(5)
            return session
        assert controller._stop.wait(3)
        return session

    if stage in ("pool", "pool_blocked"):
        session.shutdown = Mock(side_effect=lambda **kwargs: pool_closed.set())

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
    concurrent_abort = False
    abort_saw_submit_returned: list[bool] = []
    second_abort_entered = threading.Event()
    second_abort_waiting_for_lock = threading.Event()
    if is_submit_stage:
        abort_calls = 0
        in_abort = 0
        submit_returned = threading.Event()
        shared_lock = threading.Lock()
        if stage == "submit_locked":
            real_teardown_lock = controller._session_teardown_lock

            class _ObservedTeardownLock:
                def __enter__(self):
                    if not real_teardown_lock.acquire(blocking=False):
                        second_abort_waiting_for_lock.set()
                        real_teardown_lock.acquire()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    real_teardown_lock.release()
                    return False

            controller._session_teardown_lock = _ObservedTeardownLock()

        def blocking_submit(*args, **kwargs):
            if stage == "submit_locked":
                with shared_lock:
                    entered.set()
                    assert release_submit.wait(5)
                submit_returned.set()
                return [Future()]
            entered.set()
            # Intentionally ignore controller._stop so submit stays blocked past shutdown.
            assert release_submit.wait(5)
            submit_returned.set()
            if stage == "submit_error":
                raise RuntimeError("partial mpi submit failed")
            return [Future()]

        abort_state_lock = threading.Lock()

        def record_abort(*args, **kwargs):
            nonlocal abort_calls, in_abort, concurrent_abort
            if stage == "submit_locked":
                # Check concurrent entry BEFORE acquiring shared_lock so this test
                # actually verifies EngineController._session_teardown_lock.
                with abort_state_lock:
                    if in_abort != 0:
                        concurrent_abort = True
                        second_abort_entered.set()
                    in_abort += 1
                try:
                    with shared_lock:
                        with abort_state_lock:
                            abort_calls += 1
                            call_num = abort_calls
                            abort_saw_submit_returned.append(submit_returned.is_set())
                        if call_num == 1:
                            abort_entered.set()
                            assert release_abort.wait(5)
                        elif call_num >= 2:
                            submit_aborted.set()
                finally:
                    with abort_state_lock:
                        in_abort -= 1
                return
            abort_calls += 1
            abort_saw_submit_returned.append(submit_returned.is_set())
            if abort_calls >= 2:
                submit_aborted.set()

        session.submit = Mock(side_effect=blocking_submit)
        session.shutdown_abort = Mock(side_effect=record_abort)
    else:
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
    try:
        t0 = time.monotonic()
        controller.shutdown()
        shutdown_elapsed = time.monotonic() - t0
        starter.join(timeout=2)
        assert not starter.is_alive()
        assert "cancelled" in str(errors.get_nowait())
        status.close.assert_called_once()
        if stage == "pool":
            pool.assert_called_once()
            assert pool_closed.wait(3)
            session.shutdown.assert_called_once_with(wait=False)
        elif stage == "pool_blocked":
            pool.assert_called_once()
            assert shutdown_elapsed < 1.5
            release_pool.set()
            assert pool_closed.wait(3)
            session.shutdown.assert_called_once_with(wait=False)
        else:
            pool.assert_not_called()
        if stage == "submit_locked":
            session.submit.assert_called_once()
            assert shutdown_elapsed < 1.5
            release_submit.set()
            assert abort_entered.wait(3)
            # Wait until _run_submit has published _submit_done and actually
            # blocked on _session_teardown_lock before releasing abort 1.
            with controller._condition:
                assert controller._condition.wait_for(lambda: controller._submit_done, timeout=3)
            assert second_abort_waiting_for_lock.wait(timeout=3)
            assert not second_abort_entered.is_set()
            # Release the first abort so the serialized post-submit abort can proceed.
            release_abort.set()
            assert submit_aborted.wait(3)
            assert controller._submit_thread is not None
            controller._submit_thread.join(timeout=3)
            assert not controller._submit_thread.is_alive()
            assert not concurrent_abort
            assert session.shutdown_abort.call_count == 2
            assert abort_saw_submit_returned[-1] is True
        elif stage in ("submit", "submit_error"):
            session.submit.assert_called_once()
            assert session.shutdown_abort.call_count == 1
            release_submit.set()
            assert submit_aborted.wait(3)
            assert controller._submit_thread is not None
            controller._submit_thread.join(timeout=3)
            assert not controller._submit_thread.is_alive()
            assert session.shutdown_abort.call_count == 2
        elif stage == "ready":
            session.submit.assert_called_once()
            session.shutdown_abort.assert_called_once()
        else:
            session.submit.assert_not_called()
        assert controller._monitor is None
        assert not Path(controller.config.ipc_dir).exists()
    finally:
        release_pool.set()
        release_submit.set()
        release_abort.set()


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
    wait_ready = Mock()
    monkeypatch.setattr(controller, "_wait_ready", wait_ready)
    real_thread_start = threading.Thread.start

    def fail_monitor_start(thread_self):
        if stage == "monitor" and thread_self.name == "engine_monitor":
            raise error
        return real_thread_start(thread_self)

    monkeypatch.setattr(threading.Thread, "start", fail_monitor_start)
    with pytest.raises(RuntimeError, match=f"failed {stage}"):
        controller.start()
    controller.shutdown()
    if stage != "status":
        status.close.assert_called_once()
    if stage == "status":
        session.submit.assert_not_called()
        session.shutdown.assert_called_once()
    elif stage == "pool":
        session.submit.assert_not_called()
    else:
        session.submit.assert_called_once()
        session.shutdown_abort.assert_called_once()
    if stage == "monitor":
        wait_ready.assert_called_once()
    else:
        wait_ready.assert_not_called()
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
    import types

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
    proxy._handle_background_error = types.MethodType(lambda _self: None, proxy)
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

    entered_wait = threading.Event()
    real_wait_inflight = proxy._wait_inflight_submits

    def wait_inflight_with_signal(timeout: float = 5.0) -> None:
        entered_wait.set()
        real_wait_inflight(timeout=5.0)

    proxy._wait_inflight_submits = wait_inflight_with_signal
    shutdown_thread = threading.Thread(target=proxy.pre_shutdown)
    shutdown_thread.start()
    assert entered_wait.wait(5)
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
    import types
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
    proxy._handle_background_error = types.MethodType(lambda _self: None, proxy)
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
    import os
    import subprocess
    import sys

    from tensorrt_llm.executor.worker_process_monitor import (
        WorkerProcessMonitor,
        capture_worker_process_identity,
    )

    rank0 = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE,
    )
    rank1 = subprocess.Popen([sys.executable, "-c", "pass"])
    monitor = WorkerProcessMonitor()
    try:
        # In-process rank 0 cannot observe its own exit and must not trigger a deferred poll thread.
        monitor.register([capture_worker_process_identity(0, os.getpid())])
        assert not monitor.is_monitoring_rank(0)
        monitor.register(
            [
                capture_worker_process_identity(0, rank0.pid),
                capture_worker_process_identity(1, rank1.pid),
            ]
        )
        assert monitor.is_monitoring_rank(0)
        rank1.wait(timeout=5)
        first_dead = monitor.find_dead_worker()
        assert first_dead is not None and first_dead.rank == 1
        assert monitor.find_dead_worker(rank=0) is None
        assert rank0.stdin is not None
        rank0.stdin.close()
        rank0.wait(timeout=5)
        dead_rank0 = monitor.find_dead_worker(rank=0)
        assert dead_rank0 is not None and dead_rank0.rank == 0
    finally:
        monitor.close()
        if rank0.stdin is not None and not rank0.stdin.closed:
            rank0.stdin.close()
        for proc in (rank0, rank1):
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def test_watch_preserves_one_shot_worker_error_during_shutdown(session):
    real_submit = session.submit
    rank0_futures: list[Future] = []

    def submit_no_futures(task, **kwargs):
        rank0_futures.extend(real_submit(task, **kwargs))
        return []

    inject_fault = threading.Event()
    read_error = threading.Event()
    release_watch = threading.Event()
    delivered = False

    def one_shot_check():
        nonlocal delivered
        if not inject_fault.is_set() or threading.current_thread().name != "engine_monitor":
            return None
        if delivered:
            return None
        delivered = True
        read_error.set()
        assert release_watch.wait(5)
        return RuntimeError("remote rank 1 died")

    session.submit = Mock(side_effect=submit_no_futures)
    session.check_worker_error = Mock(side_effect=one_shot_check)
    death_callbacks: list[BaseException] = []
    controller = EngineController(
        mpi_session=session,
        model_world_size=1,
        shutdown_timeout_s=2.0,
        on_worker_death=death_callbacks.append,
    )
    controller.start(worker_cls=_Worker)
    try:
        inject_fault.set()
        assert read_error.wait(5)
        shutdown_thread = threading.Thread(target=controller.shutdown)
        shutdown_thread.start()
        assert controller._stop.wait(5)
        release_watch.set()
        shutdown_thread.join(timeout=5)
        assert not shutdown_thread.is_alive()
    finally:
        release_watch.set()
    rank0_futures[0].result(timeout=5)
    assert controller._owner_ack_received
    assert isinstance(controller.failure, RuntimeError)
    assert "remote rank 1 died" in str(controller.failure)
    assert death_callbacks == []
    session.shutdown_abort.assert_called_once()
    session.shutdown.assert_not_called()
    assert not Path(controller.config.ipc_dir).exists()


def test_leader_only_wait_reads_queued_ack_after_futures_complete(session):
    from queue import Empty

    controller = EngineController(mpi_session=session, shutdown_timeout_s=2.0)
    future: Future = Future()
    controller.mpi_futures = [future]
    hmac_key = controller.config.owner_hmac_key
    valid_ack = SimpleNamespace(data=pack_raw_frame(ChannelTag.SHUTDOWN_SENTINEL, 1, b"", hmac_key))
    owner = Mock(hmac_key=hmac_key)
    calls = 0

    def fake_get(timeout=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            # Worker sends ACK and completes its MPI future right as the poll times out.
            future.set_result(None)
            raise Empty()
        assert timeout == 0
        return valid_ack

    owner.get.side_effect = fake_get
    controller._wait_for_exit(time.monotonic() + 2.0, owner, leader_only=True)
    assert controller._owner_ack_received
    assert calls == 2

    controller_no_ack = EngineController(mpi_session=session, shutdown_timeout_s=2.0)
    done_future: Future = Future()
    done_future.set_result(None)
    controller_no_ack.mpi_futures = [done_future]
    empty_owner = Mock(hmac_key=hmac_key)
    empty_owner.get.side_effect = Empty()
    with pytest.raises(RuntimeError, match="without owner shutdown ACK"):
        controller_no_ack._wait_for_exit(time.monotonic() + 2.0, empty_owner, leader_only=True)

    controller_bad_ack = EngineController(mpi_session=session, shutdown_timeout_s=2.0)
    controller_bad_ack.mpi_futures = [done_future]
    bad_owner = Mock(hmac_key=hmac_key)
    bad_owner.get.return_value = SimpleNamespace(
        data=pack_raw_frame(ChannelTag.SHUTDOWN_SENTINEL, 0, b"", hmac_key)
    )
    with pytest.raises(StrictProtoWireError, match="Invalid owner shutdown ACK"):
        controller_bad_ack._wait_for_exit(time.monotonic() + 2.0, bad_owner, leader_only=True)


def test_attached_frontend_fails_pending_request_on_abrupt_rank_zero_loss(session):
    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import EngineDeadError
    from tensorrt_llm.sampling_params import SamplingParams

    rank0_futures: list[Future] = []
    worker_threads: list[threading.Thread] = []

    def submit_with_abrupt_loss(task, **kwargs):
        future: Future = Future()

        def run():
            try:
                result = task(**kwargs)
            except BaseException as exc:  # noqa: BLE001
                if not future.done():
                    future.set_exception(exc)
            else:
                if not future.done():
                    future.set_result(result)

        thread = threading.Thread(target=run, daemon=True)
        worker_threads.append(thread)
        thread.start()
        rank0_futures.append(future)
        return [future]

    session.submit = Mock(side_effect=submit_with_abrupt_loss)
    controller = EngineController(mpi_session=session, shutdown_timeout_s=2.0)
    received = threading.Event()

    class _NoReplyWorker(_Worker):
        def submit(self, request):
            received.set()
            return None

    controller.start(worker_cls=Mock(return_value=_NoReplyWorker()))
    info = controller.build_attach_info(0)
    proxy = GenerationExecutor.create(model_world_size=1, _supervised_attach_info=info)
    assert isinstance(proxy, GenerationExecutorFrontendProxy)
    try:
        assert proxy.check_health() is True
        request = GenerationRequest(prompt_token_ids=[1, 2, 3], sampling_params=SamplingParams())
        pending = proxy.submit(request)
        assert received.wait(5)
        # Simulate abrupt rank-0 death without sending any terminal response or sentinel frame.
        rank0_futures[0].set_exception(RuntimeError("rank 0 killed abruptly"))
        with pytest.raises(EngineDeadError):
            pending.result(timeout=5)
        assert proxy.check_health() is False
    finally:
        try:
            proxy.shutdown()
            # Because rank0_futures[0] was manually failed to emulate an abrupt kill,
            # send the owner stop sentinel and wait for the owner ACK so the in-process
            # worker thread exits reliably before joining.
            owner = IpcQueue(
                (controller.config.owner_shutdown_addr, controller.config.owner_hmac_key),
                is_server=False,
                socket_type=zmq.DEALER,
                socket_options={zmq.LINGER: 1000},
                serve_engine_wire_strict=True,
            )
            try:
                assert controller_mod.send_shutdown_sentinel(owner, strict=True, timeout_ms=1000)
                assert controller._try_read_owner_ack(owner, timeout=2.0)
            finally:
                owner.close()
            for thread in worker_threads:
                thread.join(timeout=5)
                assert not thread.is_alive()
        finally:
            controller.shutdown()


def test_supervised_frontend_bounds_request_backlog_and_send_timeout(tmp_path):
    from tensorrt_llm.executor.ipc import RawServeEngineFrame
    from tensorrt_llm.executor.utils import EngineDeadError
    from tensorrt_llm.llmapi.engine_client.proxy import _RequestSender

    hmac_key = b"k" * 32
    addr = f"ipc://{tmp_path}/stalled-req"
    # Bind a PULL socket and deliberately stop consuming so SNDHWM fills up.
    pull = IpcQueue(
        (addr, hmac_key),
        is_server=True,
        socket_type=zmq.PULL,
        socket_options={zmq.RCVHWM: 1},
        serve_engine_wire_strict=True,
    )
    push = IpcQueue(
        (addr, hmac_key),
        is_server=False,
        socket_type=zmq.PUSH,
        socket_options={zmq.SNDHWM: 1, zmq.LINGER: 0},
        serve_engine_wire_strict=True,
    )
    error_queue: Queue = Queue()
    timeout_notifications: list[TimeoutError] = []
    sender = _RequestSender(
        push,
        error_queue,
        serve_engine_wire_mode="strict",
        batch_requests=False,
        max_pending=2,
        send_timeout_ms=100,
        on_send_timeout=timeout_notifications.append,
    )
    try:
        payload = pack_raw_frame(ChannelTag.CLIENT_MESSAGE, 0, b"x" * 262144, hmac_key)
        dropped_count = 0

        def on_drop() -> None:
            nonlocal dropped_count
            dropped_count += 1

        rejected_submissions = 0
        deadline = time.monotonic() + 5.0
        while sender.is_alive() or rejected_submissions == 0:
            assert time.monotonic() < deadline
            accepted = sender.send(
                RawServeEngineFrame(payload),
                on_drop=on_drop,
                is_submission=True,
            )
            if not accepted:
                rejected_submissions += 1
                with sender._cond:
                    assert len(sender._pending) <= 4
                if sender.is_alive():
                    time.sleep(0.005)
            if not sender.is_alive() and rejected_submissions > 0:
                break
        assert rejected_submissions > 0
        assert dropped_count >= rejected_submissions
        assert not sender.is_alive()
        err = error_queue.get(timeout=2)
        assert isinstance(err, TimeoutError)
        assert len(timeout_notifications) == 1
        assert timeout_notifications[0] is err
    finally:
        sender.close(timeout=2.0)
        push.close()
        pull.close()

    # Deterministic check: total queue is bounded at 2 * max_pending (reserving cancel
    # capacity above max_pending) and duplicate cancels coalesce in place.
    entered_send = threading.Event()
    release_send = threading.Event()

    class _BlockingQueue:
        def send_raw_noblock(self, data, *, timeout_ms=None):
            entered_send.set()
            assert release_send.wait(5)
            return True

    ctrl_sender = _RequestSender(
        _BlockingQueue(),  # type: ignore[arg-type]
        Queue(),
        serve_engine_wire_mode="strict",
        batch_requests=False,
        max_pending=2,
        send_timeout_ms=5000,
    )
    try:
        frame = RawServeEngineFrame(b"frame")
        assert ctrl_sender.send(frame, is_submission=True) is True
        assert entered_send.wait(5)
        assert ctrl_sender.send(frame, is_submission=True) is True
        assert ctrl_sender.send(frame, is_submission=True) is True
        assert ctrl_sender.send(frame, is_submission=True) is False
        # Cancel band still accepts 2 distinct cancels and coalesces duplicates.
        assert ctrl_sender.send(frame, is_submission=False, dedup_key=("cancel", 42)) is True
        assert ctrl_sender.send(frame, is_submission=False, dedup_key=("cancel", 42)) is True
        assert ctrl_sender.send(frame, is_submission=False, dedup_key=("cancel", 43)) is True
        assert ctrl_sender.send(frame, is_submission=False, dedup_key=("cancel", 44)) is False
        with ctrl_sender._cond:
            assert len(ctrl_sender._pending) == 4
    finally:
        release_send.set()
        ctrl_sender.close(timeout=2.0)

    # Verify _handle_send_timeout wakes pending GenerationResults immediately without
    # requiring check_health(), and that supervised local background errors (both send
    # timeouts and non-timeout exceptions like StrictProtoWireError) preserve live SHM.
    from tensorrt_llm.executor.utils import supervised_request_shm_token
    from tensorrt_llm.executor.zmq_wire.transport import ENGINE_DEAD_SENTINEL_SUB_TAG
    from tensorrt_llm.llmapi.engine_client.proxy import _RequestSendTimeoutError
    from tensorrt_llm.llmapi.engine_client.zmq_wire import proxy_decode_raw_frame

    # Normal per-lane shutdown sentinels must never collide with ENGINE_DEAD_SENTINEL_SUB_TAG.
    hmac_key = b"k" * 32
    for lane_id in (0, 1, 2, 3, 7):
        normal_shutdown = pack_raw_frame(ChannelTag.SHUTDOWN_SENTINEL, lane_id, b"", hmac_key)
        assert proxy_decode_raw_frame(normal_shutdown, hmac_key, frontend_id=lane_id) is None
    unknown_dead = pack_raw_frame(
        ChannelTag.SHUTDOWN_SENTINEL, ENGINE_DEAD_SENTINEL_SUB_TAG, b"", hmac_key
    )
    assert proxy_decode_raw_frame(unknown_dead, hmac_key, frontend_id=0) is None
    unavail_frame = pack_raw_frame(
        ChannelTag.SHUTDOWN_SENTINEL,
        ENGINE_DEAD_SENTINEL_SUB_TAG,
        b"unavailable:rank 1 died",
        hmac_key,
    )
    with pytest.raises(EngineDeadError) as exc_unavail:
        proxy_decode_raw_frame(unavail_frame, hmac_key, frontend_id=0)
    assert getattr(exc_unavail.value, "_leader_confirmed_dead", None) is False
    leader_dead_frame = pack_raw_frame(
        ChannelTag.SHUTDOWN_SENTINEL,
        ENGINE_DEAD_SENTINEL_SUB_TAG,
        b"leader_dead:rank 0 exited",
        hmac_key,
    )
    with pytest.raises(EngineDeadError) as exc_leader:
        proxy_decode_raw_frame(leader_dead_frame, hmac_key, frontend_id=0)
    assert getattr(exc_leader.value, "_leader_confirmed_dead", None) is True

    fake_proxy = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    fake_proxy._is_supervised = True
    fake_proxy._engine_dead = False
    fake_proxy._worker_confirmed_dead = False
    fake_proxy._supervised_dead_marker_level = 0
    fake_proxy._fatal_error = None
    fake_proxy._frontend_postproc_pool = None
    fake_proxy._admission_lock = threading.Lock()
    fake_proxy._error_queue = Queue()
    fake_proxy.doing_shutdown = False
    fake_proxy.shutdown = Mock()
    fake_proxy.pre_shutdown = Mock()
    fake_proxy._frontend_id = 0
    fake_proxy._wire_session_key = object()
    fake_proxy._wire_decode_logged_handles = set()
    result_queue: Queue = Queue()
    fake_proxy._results = {1: SimpleNamespace(queue=result_queue)}
    cleanup_mock = Mock()
    fake_proxy._cleanup_proxy_pending_shm = cleanup_mock
    timeout_err = _RequestSendTimeoutError("backpressure timeout")
    fake_proxy._error_queue.put_nowait(timeout_err)
    fake_proxy._handle_send_timeout(timeout_err)
    woke = result_queue.get(timeout=1)
    assert isinstance(woke, EngineDeadError)
    assert isinstance(woke.root_cause, TimeoutError)
    cleanup_mock.assert_not_called()
    assert fake_proxy._worker_confirmed_dead is False
    # Consuming _error_queue via _handle_background_error must still preserve live SHM.
    with pytest.raises(TimeoutError, match="backpressure timeout"):
        fake_proxy._handle_background_error()
    cleanup_mock.assert_not_called()
    assert fake_proxy._worker_confirmed_dead is False

    # Non-timeout local background errors on a supervised frontend must also preserve SHM.
    local_err_proxy = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    local_err_proxy._is_supervised = True
    local_err_proxy._engine_dead = False
    local_err_proxy._worker_confirmed_dead = False
    local_err_proxy._fatal_error = None
    local_err_proxy._frontend_postproc_pool = None
    local_err_proxy._admission_lock = threading.Lock()
    local_err_proxy._error_queue = Queue()
    local_err_proxy.doing_shutdown = False
    local_err_proxy.pre_shutdown = Mock()
    local_err_queue: Queue = Queue()
    local_err_proxy._results = {1: SimpleNamespace(queue=local_err_queue)}
    local_cleanup = Mock()
    local_err_proxy._cleanup_proxy_pending_shm = local_cleanup
    local_err_proxy._error_queue.put_nowait(StrictProtoWireError("decode failure"))
    assert local_err_proxy._drain_error_queue() is True
    assert isinstance(local_err_queue.get(timeout=1), EngineDeadError)
    local_cleanup.assert_not_called()
    assert local_err_proxy._worker_confirmed_dead is False

    # Two-phase unavailable -> leader_dead through real dispatch_result_task() + check_health().
    marker = tmp_path / "engine_dead-test"
    marker.write_text("unavailable:rank 1 died", encoding="utf-8")
    fake_proxy._engine_dead_marker = marker
    empty_lane = SimpleNamespace(
        get=Mock(side_effect=Empty),
        queue=SimpleNamespace(hmac_key=hmac_key),
    )
    fake_proxy.result_queue = empty_lane
    # Dispatcher stays alive on unavailable: so it can consume a subsequent leader_dead:.
    assert fake_proxy.dispatch_result_task() is True
    cleanup_mock.assert_not_called()
    assert fake_proxy._worker_confirmed_dead is False
    # check_health() also observes the marker upgrade even though _fatal_error is already set.
    marker.write_text("leader_dead:rank 0 exited", encoding="utf-8")
    assert fake_proxy.check_health() is False
    cleanup_mock.assert_called_once()
    assert fake_proxy._worker_confirmed_dead is True
    assert fake_proxy.dispatch_result_task() is False

    # Verify real frame upgrade path: unavailable frame keeps dispatcher running; leader_dead stops it.
    frame_proxy = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    frame_proxy._is_supervised = True
    frame_proxy._engine_dead = False
    frame_proxy._worker_confirmed_dead = False
    frame_proxy._supervised_dead_marker_level = 0
    frame_proxy._engine_dead_marker = None
    frame_proxy._fatal_error = None
    frame_proxy._frontend_postproc_pool = None
    frame_proxy._admission_lock = threading.Lock()
    frame_proxy._error_queue = Queue()
    frame_proxy.doing_shutdown = False
    frame_proxy._frontend_id = 0
    frame_proxy._wire_session_key = object()
    frame_proxy._wire_decode_logged_handles = set()
    frame_res_q: Queue = Queue()
    frame_proxy._results = {1: SimpleNamespace(queue=frame_res_q)}
    frame_cleanup = Mock()
    frame_proxy._cleanup_proxy_pending_shm = frame_cleanup
    frames_iter = iter([RawServeEngineFrame(unavail_frame), RawServeEngineFrame(leader_dead_frame)])
    frame_proxy.result_queue = SimpleNamespace(
        get=Mock(side_effect=lambda timeout=None: next(frames_iter)),
        queue=SimpleNamespace(hmac_key=hmac_key),
    )
    assert frame_proxy.dispatch_result_task() is True
    assert isinstance(frame_res_q.get(timeout=1), EngineDeadError)
    frame_cleanup.assert_not_called()
    assert frame_proxy._worker_confirmed_dead is False
    assert frame_proxy.dispatch_result_task() is False
    frame_cleanup.assert_called_once()
    assert frame_proxy._worker_confirmed_dead is True

    # Also verify removed ipc_dir (controller tore down & deleted marker before dispatcher
    # polled, including after abandon() while rank 0 may still be alive) wakes pending
    # results and stops polling WITHOUT marking rank 0 dead or unlinking queued request SHM.
    gone_dir = tmp_path / "gone_ipc_dir"
    gone_proxy = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    gone_proxy._is_supervised = True
    gone_proxy._engine_dead = False
    gone_proxy._worker_confirmed_dead = False
    gone_proxy._supervised_dead_marker_level = 0
    gone_proxy._ipc_dir_removed = False
    gone_proxy._engine_dead_marker = gone_dir / "engine_dead-gone"
    gone_proxy._fatal_error = None
    gone_proxy._frontend_postproc_pool = None
    gone_proxy._admission_lock = threading.Lock()
    gone_proxy._error_queue = Queue()
    gone_proxy.doing_shutdown = False
    gone_res_q: Queue = Queue()
    gone_proxy._results = {1: SimpleNamespace(queue=gone_res_q)}
    gone_cleanup = Mock()
    gone_proxy._cleanup_proxy_pending_shm = gone_cleanup
    gone_proxy.result_queue = empty_lane
    assert gone_proxy.dispatch_result_task() is False
    gone_err = gone_res_q.get(timeout=1)
    assert isinstance(gone_err, EngineDeadError)
    assert "IPC directory removed" in str(gone_err.root_cause)
    gone_cleanup.assert_not_called()
    assert gone_proxy._worker_confirmed_dead is False
    assert gone_proxy._ipc_dir_removed is True

    # Verify unavailable: followed by ipc_dir removal also stops polling without unlinking SHM.
    unavail_then_gone_dir = tmp_path / "unavail_then_gone"
    unavail_then_gone_dir.mkdir()
    unavail_then_gone_marker = unavail_then_gone_dir / "engine_dead-utg"
    unavail_then_gone_marker.write_text("unavailable: rank 1 exited", encoding="utf-8")
    utg_proxy = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    utg_proxy._is_supervised = True
    utg_proxy._engine_dead = False
    utg_proxy._worker_confirmed_dead = False
    utg_proxy._supervised_dead_marker_level = 0
    utg_proxy._ipc_dir_removed = False
    utg_proxy._engine_dead_marker = unavail_then_gone_marker
    utg_proxy._fatal_error = None
    utg_proxy._frontend_postproc_pool = None
    utg_proxy._admission_lock = threading.Lock()
    utg_proxy._error_queue = Queue()
    utg_proxy.doing_shutdown = False
    utg_res_q: Queue = Queue()
    utg_proxy._results = {1: SimpleNamespace(queue=utg_res_q)}
    utg_cleanup = Mock()
    utg_proxy._cleanup_proxy_pending_shm = utg_cleanup
    utg_proxy.result_queue = empty_lane
    assert utg_proxy.dispatch_result_task() is True
    assert isinstance(utg_res_q.get(timeout=1), EngineDeadError)
    utg_cleanup.assert_not_called()
    assert utg_proxy._worker_confirmed_dead is False
    unavail_then_gone_marker.unlink()
    unavail_then_gone_dir.rmdir()
    assert utg_proxy.dispatch_result_task() is False
    utg_cleanup.assert_not_called()
    assert utg_proxy._worker_confirmed_dead is False
    assert utg_proxy._ipc_dir_removed is True

    # Verify publisher timeout still sweeps request-side SHM while preserving response SHM
    # (both when the future already failed and when it completes via done-callback).
    for deferred in (False, True):
        ctrl = EngineController(shutdown_timeout_s=1.0)
        resp_token = "resp" + ctrl.config.engine_epoch[:12]
        req_token = supervised_request_shm_token(ctrl.config.engine_epoch)
        ctrl.response_shm_token = resp_token
        ctrl._submitted = True
        with wc.use_shm_token(resp_token):
            resp_loc = wc.write_shm_bytes(b"response-payload")
        with wc.use_shm_token(req_token):
            req_loc = wc.write_shm_bytes(b"request-payload")
        resp_path = wc._shm_path_for_name(resp_loc.name)
        req_path = wc._shm_path_for_name(req_loc.name)
        assert resp_path.exists() and req_path.exists()
        try:
            pub_future: Future = Future()
            ctrl.mpi_futures = [pub_future]
            if not deferred:
                pub_future.set_exception(RuntimeError("await_response_thread did not stop"))
                ctrl._sweep_after_exit()
            else:
                ctrl._sweep_after_exit()
                assert req_path.exists() and resp_path.exists()
                pub_future.set_exception(RuntimeError("await_response_thread did not stop"))
            assert not req_path.exists()
            assert resp_path.exists()
        finally:
            if req_path.exists():
                wc.unlink_shm(req_loc)
            if resp_path.exists():
                wc.unlink_shm(resp_loc)
            if ctrl._directory is not None:
                ctrl._directory.cleanup()

    # Verify saturated cancel queue raises explicitly rather than silently dropping cancels.
    sat_proxy = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    sat_proxy._engine_dead = False
    sat_proxy._fatal_error = None
    sat_proxy.doing_shutdown = False
    sat_proxy._thinking_requests = {}
    sat_proxy._request_sender = SimpleNamespace(_closed=False)
    sat_proxy._send_request = Mock(return_value=False)
    with pytest.raises(RuntimeError, match="saturated"):
        sat_proxy.abort_request(99)
    sat_proxy._ensure_profile_ack_queue = Mock(return_value="ipc:///tmp/unused")
    with pytest.raises(RuntimeError, match="closed or saturated"):
        sat_proxy._profile_control_call("start", SimpleNamespace(request_id="p1"), 1.0)


def test_supervised_frontend_rejects_unsupported_metadata_getters(session):
    controller = EngineController(mpi_session=session, shutdown_timeout_s=2.0)
    controller.start(worker_cls=_Worker)
    info = controller.build_attach_info(0)
    proxy = GenerationExecutor.create(model_world_size=1, _supervised_attach_info=info)
    assert isinstance(proxy, GenerationExecutorFrontendProxy)
    try:
        for method_name in (
            "get_openengine_discovery",
            "get_disaggregated_params",
            "get_startup_metrics",
            "get_engine_config",
        ):
            with pytest.raises(NotImplementedError, match="supervised"):
                getattr(proxy, method_name)()
    finally:
        proxy.shutdown()
        controller.shutdown()


@pytest.mark.parametrize("frontend_first", [True, False])
def test_supervised_request_shm_reclaimed_in_both_shutdown_orders(session, frontend_first):
    import torch

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import EngineDeadError, supervised_request_shm_token
    from tensorrt_llm.inputs.multimodal import MultimodalParams
    from tensorrt_llm.sampling_params import SamplingParams

    worker_threads: list[threading.Thread] = []
    req1_received = threading.Event()
    release_worker = threading.Event()

    def submit_in_thread(task, **kwargs):
        future: Future = Future()

        def run():
            try:
                result = task(**kwargs)
            except BaseException as exc:  # noqa: BLE001
                if not future.done():
                    future.set_exception(exc)
            else:
                if not future.done():
                    future.set_result(result)

        thread = threading.Thread(target=run, daemon=True)
        worker_threads.append(thread)
        thread.start()
        return [future]

    session.submit = Mock(side_effect=submit_in_thread)

    class _BlockingThenCrashingWorker(_Worker):
        def submit(self, request):
            req1_received.set()
            release_worker.wait(5)
            # BaseException bypasses worker_main's except Exception sentinel broadcast,
            # matching an abrupt rank-0 kill where no lane shutdown frame is emitted.
            raise SystemExit(1)

    controller = EngineController(
        mpi_session=session,
        shutdown_timeout_s=2.0 if frontend_first else 0.0,
    )
    req_token = supervised_request_shm_token(controller.config.engine_epoch)
    shm_prefix = f"trtllm_se_{req_token}_"
    shm_root = wc._shm_root_dir()
    proxy = None
    try:
        controller.start(worker_cls=Mock(return_value=_BlockingThenCrashingWorker()))
        info = controller.build_attach_info(0)
        proxy = GenerationExecutor.create(model_world_size=1, _supervised_attach_info=info)
        assert isinstance(proxy, GenerationExecutorFrontendProxy)
        assert proxy._request_shm_token == req_token

        # Hold rank 0 inside request 1 so request 2 stays unread in the ZMQ request queue.
        req1 = GenerationRequest(prompt_token_ids=[1, 2], sampling_params=SamplingParams())
        proxy.submit(req1)
        assert req1_received.wait(5)

        # Request 2 carries a >256 KiB payload that spills to /dev/shm under req_token.
        req2 = GenerationRequest(
            prompt_token_ids=[3, 4],
            sampling_params=SamplingParams(),
            multimodal_params=MultimodalParams(
                multimodal_data={
                    "image": {"pixel_values": torch.zeros((300 * 1024,), dtype=torch.uint8)}
                }
            ),
        )
        pending_req2 = proxy.submit(req2)
        shm_files = [p for p in shm_root.iterdir() if p.name.startswith(shm_prefix)]
        assert len(shm_files) == 1
        shm_file = shm_files[0]

        if frontend_first:
            # Frontend shuts down while rank 0 is still alive: must NOT unlink live SHM.
            proxy.shutdown()
            proxy = None
            assert shm_file.exists()
            release_worker.set()
            for thread in worker_threads:
                thread.join(timeout=5)
                assert not thread.is_alive()
            controller.shutdown()
            assert not shm_file.exists()
        else:
            # Controller crashes & tears down with shutdown_timeout_s=0 (0 broadcasts)
            # and deletes ipc_dir before frontend shuts down.
            ipc_dir = Path(controller.config.ipc_dir)
            release_worker.set()
            for thread in worker_threads:
                thread.join(timeout=5)
                assert not thread.is_alive()
            controller.shutdown()
            assert not ipc_dir.exists()
            assert not shm_file.exists()
            # Frontend dispatcher detects removed ipc_dir and wakes pending_req2.
            with pytest.raises(EngineDeadError):
                pending_req2.result(timeout=5)
            proxy.shutdown()
            proxy = None
        assert not [p for p in shm_root.iterdir() if p.name.startswith(shm_prefix)]
    finally:
        release_worker.set()
        if proxy is not None:
            proxy.shutdown()
        controller.shutdown()
        for thread in worker_threads:
            thread.join(timeout=5)
        wc.sweep_shm_token(req_token)


def test_supervised_abandon_ipc_dir_removal_preserves_request_shm_until_worker_exit(session):
    """Abandoning on shutdown timeout deletes ipc_dir while rank 0 may still be running.

    The frontend must wake pending requests and stop polling without unlinking
    queued request SHM; the controller's deferred _sweep_after_exit callback
    reclaims the request SHM once rank 0's future completes.
    """
    import torch

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import EngineDeadError, supervised_request_shm_token
    from tensorrt_llm.inputs.multimodal import MultimodalParams
    from tensorrt_llm.sampling_params import SamplingParams

    req1_received = threading.Event()
    release_worker = threading.Event()
    worker_futures: list[Future] = []
    worker_threads: list[threading.Thread] = []

    def submit_in_thread(task, **kwargs):
        future: Future = Future()
        worker_futures.append(future)

        def run():
            try:
                future.set_result(task(**kwargs))
            except BaseException as exc:  # noqa: BLE001
                if not future.done():
                    future.set_exception(exc)

        thread = threading.Thread(target=run, daemon=True)
        worker_threads.append(thread)
        thread.start()
        return [future]

    session.submit = Mock(side_effect=submit_in_thread)
    session.abandon = Mock()

    class _SlowWorker(_Worker):
        def submit(self, request):
            req1_received.set()
            release_worker.wait(10)
            # Exit without reading req2 so controller's deferred sweep must reclaim req2's SHM.
            raise SystemExit(1)

    controller = EngineController(
        mpi_session=session,
        shutdown_timeout_s=0.1,
    )
    req_token = supervised_request_shm_token(controller.config.engine_epoch)
    shm_prefix = f"trtllm_se_{req_token}_"
    shm_root = wc._shm_root_dir()
    proxy = None
    try:
        controller.start(worker_cls=Mock(return_value=_SlowWorker()))
        ipc_dir = Path(controller.config.ipc_dir)
        info = controller.build_attach_info(0)
        proxy = GenerationExecutor.create(model_world_size=1, _supervised_attach_info=info)
        assert isinstance(proxy, GenerationExecutorFrontendProxy)
        assert proxy._request_shm_token == req_token

        proxy.submit(GenerationRequest(prompt_token_ids=[1, 2], sampling_params=SamplingParams()))
        assert req1_received.wait(5)

        req2 = GenerationRequest(
            prompt_token_ids=[3, 4],
            sampling_params=SamplingParams(),
            multimodal_params=MultimodalParams(
                multimodal_data={
                    "image": {"pixel_values": torch.zeros((300 * 1024,), dtype=torch.uint8)}
                }
            ),
        )
        pending_req2 = proxy.submit(req2)
        shm_files = [p for p in shm_root.iterdir() if p.name.startswith(shm_prefix)]
        assert len(shm_files) == 1
        shm_file = shm_files[0]

        # Controller shuts down while rank 0 stays running past shutdown_timeout_s:
        # controller abandons session and deletes ipc_dir, deferring SHM sweep.
        controller.shutdown()
        assert not ipc_dir.exists()
        assert not worker_futures[0].done()
        assert shm_file.exists()

        # Frontend detects removed ipc_dir, wakes pending request, and shuts down
        # WITHOUT unlinking the queued request SHM still readable by rank 0.
        with pytest.raises(EngineDeadError):
            pending_req2.result(timeout=5)
        assert proxy._worker_confirmed_dead is False
        proxy.shutdown()
        proxy = None
        assert shm_file.exists()

        # Once rank 0 actually exits, controller's deferred callback sweeps request SHM.
        release_worker.set()
        for thread in worker_threads:
            thread.join(timeout=5)
            assert not thread.is_alive()
        assert worker_futures[0].done()
        assert not shm_file.exists()
        assert not [p for p in shm_root.iterdir() if p.name.startswith(shm_prefix)]
    finally:
        release_worker.set()
        if proxy is not None:
            proxy.shutdown()
        controller.shutdown()
        for thread in worker_threads:
            thread.join(timeout=5)
        wc.sweep_shm_token(req_token)


@pytest.mark.parametrize("contention", ["pool", "dispatcher", "both"])
def test_mpi_abandoned_session_does_not_join_a_stalled_submit(contention):
    from tensorrt_llm.executor.mpi_session import MpiCommSession, MpiPoolSession, _Rank0Dispatcher

    cls = MpiPoolSession if contention == "pool" else MpiCommSession
    session = cls.__new__(cls)
    session.n_workers = 2
    session.mpi_pool = pool = Mock()
    pool._pool = None
    if isinstance(session, MpiCommSession):
        session._rank0_dispatcher = _Rank0Dispatcher()
        session.owns_mpi_pool = True
        lock = session._rank0_dispatcher.lock
    else:
        lock = session._get_submit_lock()

    closed = threading.Event()
    pool.shutdown.side_effect = lambda wait: closed.set()
    with lock.claim():
        session.release_exit_joins()
        with pytest.raises(RuntimeError, match="already shut down"):
            session.submit(abs, -1)
        # The deferred close must acquire both gates in shutdown order.
        outer = (
            session._get_shutdown_lock().claim()
            if isinstance(session, MpiCommSession) and contention == "both"
            else nullcontext()
        )
        with outer:
            teardown = threading.Thread(target=session.abandon, daemon=True)
            teardown.start()
            teardown.join(2)
            assert not teardown.is_alive()
        assert not closed.wait(0.3)
    assert closed.wait(2)
    pool.shutdown.assert_called_once_with(wait=False)


def test_mpi_abandoned_borrowers_do_not_defer_shared_shutdown():
    import weakref

    from tensorrt_llm.executor.mpi_session import MpiCommSession, _Rank0Dispatcher

    dispatcher = _Rank0Dispatcher()
    pool = Mock()
    refs = []
    with dispatcher.lock.claim():
        for _ in range(3):
            session = MpiCommSession.__new__(MpiCommSession)
            session.owns_mpi_pool = False
            session.mpi_pool = pool
            session._rank0_dispatcher = dispatcher
            session.abandon()
            refs.append(weakref.ref(session))
            del session
        assert not dispatcher.abandoned
        assert all(ref() is None for ref in refs)
        pool.shutdown.assert_not_called()


@pytest.mark.parametrize("nested", [False, True])
def test_mpi_external_submit_failure_preserves_live_leader(monkeypatch, nested):
    from tensorrt_llm.executor.mpi_session import MpiPoolSession, MpiSession

    class ExternalSession(MpiSession):
        def submit(self, *args, **kwargs):
            if nested:
                inner = MpiPoolSession.__new__(MpiPoolSession)
                inner.mpi_pool = None
                inner.submit(abs, -1)
            raise RuntimeError("leader may be running")

        submit_sync = Mock()
        shutdown = Mock()
        abort = Mock()
        abandon = Mock()

    session = ExternalSession()
    controller = EngineController(mpi_session=session)
    sweep = Mock()
    marker = Mock(return_value=True)
    monkeypatch.setattr(controller_mod, "sweep_shm_token", sweep)
    monkeypatch.setattr(controller, "_write_dead_marker", marker)
    with pytest.raises(
        RuntimeError, match="already shut down" if nested else "leader may be running"
    ):
        controller.start()
    session.abandon.assert_called_once()
    session.shutdown.assert_not_called()
    assert controller._publish_external_dir_shutdown_marker()
    assert marker.call_args.args[1].startswith(b"unavailable:")
    sweep.assert_not_called()


def test_mpi_pool_session_submit_vs_shutdown_is_atomic_across_ranks(monkeypatch):
    """MpiPoolSession.shutdown()/abandon() must not split a multi-rank submit().

    Verifies both direct concurrent submit()/abandon() and EngineController startup
    cancellation mid-submit on a 2-rank MpiPoolSession: either all ranks or zero
    ranks are submitted (never 1/2), and controller.shutdown() stays bounded.
    """
    from tensorrt_llm.executor.mpi_session import MpiPoolSession

    rank0_submitted = threading.Event()
    release_rank1 = threading.Event()
    pool_shutdown_called = threading.Event()
    submitted_ranks: list[int] = []
    pool_shutdown_wait_args: list[bool] = []

    class FakeTwoRankPool:
        def __init__(self):
            self._pool = SimpleNamespace(thread=None)
            self._shutdown = False

        def submit(self, fn, *args, **kwargs):
            idx = len(submitted_ranks)
            submitted_ranks.append(idx)
            if idx == 0:
                rank0_submitted.set()
                assert release_rank1.wait(5)
            return Future()

        def shutdown(self, wait=True):
            self._shutdown = True
            pool_shutdown_wait_args.append(wait)
            pool_shutdown_called.set()

    pool_session = MpiPoolSession.__new__(MpiPoolSession)
    pool_session.n_workers = 2
    pool_session._wait_shutdown = False
    pool_session._shutting_down = False
    pool_session.mpi_pool = FakeTwoRankPool()

    status = Mock()
    status.poll.return_value = False
    monkeypatch.setattr(controller_mod, "IpcQueue", lambda **kwargs: status)

    controller = EngineController(
        mpi_session=pool_session,
        model_world_size=2,
        shutdown_timeout_s=0.15,
    )
    errors: Queue = Queue()

    def start():
        try:
            controller.start()
        except BaseException as exc:  # noqa: BLE001
            errors.put(exc)

    starter = threading.Thread(target=start, daemon=True)
    starter.start()
    assert rank0_submitted.wait(3)
    try:
        t0 = time.monotonic()
        controller.shutdown()
        elapsed = time.monotonic() - t0
        # Controller shutdown must stay bounded even while abandon() waits on _submit_lock.
        assert elapsed < 1.5
        starter.join(timeout=2)
        assert not starter.is_alive()
        assert "cancelled" in str(errors.get_nowait())
        # Pool must NOT have been torn down mid-submit (between rank 0 and rank 1).
        assert pool_session.mpi_pool is not None
        assert pool_shutdown_wait_args == []
        # Release rank 1: submit completes all 2 ranks atomically, then abandon() tears down.
        release_rank1.set()
        assert controller._submit_thread is not None
        controller._submit_thread.join(timeout=3)
        assert not controller._submit_thread.is_alive()
        assert pool_shutdown_called.wait(3)
        deadline = time.monotonic() + 3.0
        while pool_session.mpi_pool is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(submitted_ranks) == 2
        assert pool_session.mpi_pool is None
        assert pool_shutdown_wait_args == [False]
        # Any subsequent submit after shutdown fails cleanly with zero new submissions.
        with pytest.raises(RuntimeError, match="already shut down"):
            pool_session.submit(lambda: None)
        assert len(submitted_ranks) == 2
    finally:
        release_rank1.set()


def test_mpi_pool_shutdown_rechecks_pool_dead_after_waiting_for_submit(monkeypatch):
    """release_exit_joins() firing while shutdown(wait=True) waits on _submit_lock or logs must force wait=False."""
    from tensorrt_llm.executor import mpi_session as mpi_session_mod
    from tensorrt_llm.executor.mpi_session import MpiPoolSession

    in_submit = threading.Event()
    release_submit = threading.Event()
    shutdown_waits: list[bool] = []

    class FakePool:
        def __init__(self):
            self._pool = SimpleNamespace(thread=None)

        def submit(self, fn, *args, **kwargs):
            in_submit.set()
            assert release_submit.wait(5)
            return Future()

        def shutdown(self, wait=True):
            shutdown_waits.append(wait)

    pool_session = MpiPoolSession.__new__(MpiPoolSession)
    pool_session.n_workers = 1
    pool_session._wait_shutdown = False
    pool_session._shutting_down = False
    pool_session.mpi_pool = FakePool()

    t_sub = threading.Thread(target=lambda: pool_session.submit(lambda: None), daemon=True)
    t_sub.start()
    assert in_submit.wait(3)

    t_sd = threading.Thread(target=lambda: pool_session.shutdown(wait=True), daemon=True)
    t_sd.start()
    # Wait briefly so t_sd enters shutdown() and blocks on _submit_lock with wait=True.
    time.sleep(0.05)
    pool_session.release_exit_joins()
    release_submit.set()
    t_sub.join(timeout=3)
    t_sd.join(timeout=3)
    assert not t_sub.is_alive() and not t_sd.is_alive()
    deferred = pool_session._deferred_shutdown_thread
    if deferred is not None:
        deferred.join(3)
        assert not deferred.is_alive()
    assert shutdown_waits == [False]

    # Also verify release_exit_joins() firing during logger.info() right before pool.shutdown().
    shutdown_waits.clear()
    pool_session2 = MpiPoolSession.__new__(MpiPoolSession)
    pool_session2.n_workers = 1
    pool_session2._wait_shutdown = False
    pool_session2._shutting_down = False
    pool_session2.mpi_pool = FakePool()

    orig_info = mpi_session_mod.logger.info

    def info_marks_dead(msg, *args, **kwargs):
        if "MpiPoolSession.shutdown: joining" in str(msg):
            pool_session2.release_exit_joins()
        return orig_info(msg, *args, **kwargs)

    monkeypatch.setattr(mpi_session_mod.logger, "info", info_marks_dead)
    pool_session2.shutdown(wait=True)
    assert shutdown_waits == [False]


def test_mpi_comm_shared_pool_shutdown_waits_for_concurrent_rank0_submit(monkeypatch):
    """Shared-pool MpiCommSession.shutdown(wait=True) must wait for all futures submitted under lock."""
    from tensorrt_llm.executor import mpi_session as mpi_session_mod
    from tensorrt_llm.executor.mpi_session import MpiCommSession

    in_worker_submit = threading.Event()
    release_worker_submit = threading.Event()
    shutdown_waiting_on_lock = threading.Event()
    futures_wait_entered = threading.Event()
    waiting_for_worker = threading.Event()
    rank0_future: Future = Future()
    worker_future: Future = Future()
    shutdown_done = threading.Event()

    dispatcher = mpi_session_mod._Rank0Dispatcher()
    original_wait = dispatcher.lock.condition.wait

    def observe_wait(*args, **kwargs):
        shutdown_waiting_on_lock.set()
        return original_wait(*args, **kwargs)

    monkeypatch.setattr(dispatcher.lock.condition, "wait", observe_wait)

    orig_futures_wait = mpi_session_mod.futures_wait

    def observed_futures_wait(fs, *args, **kwargs):
        captured = list(fs)
        if set(captured) == {rank0_future, worker_future}:
            futures_wait_entered.set()
        if captured == [worker_future]:
            waiting_for_worker.set()
        return orig_futures_wait(captured, *args, **kwargs)

    monkeypatch.setattr(mpi_session_mod, "futures_wait", observed_futures_wait)

    class FakePool:
        def submit(self, fn, *args, **kwargs):
            in_worker_submit.set()
            assert release_worker_submit.wait(5)
            return worker_future

    class FakeExecutor:
        def submit(self, fn, *args, **kwargs):
            return rank0_future

    comm_session = MpiCommSession.__new__(MpiCommSession)
    comm_session.n_workers = 2
    comm_session.owns_mpi_pool = False
    comm_session._shutting_down = False
    dispatcher.executor = FakeExecutor()
    comm_session._rank0_dispatcher = dispatcher
    comm_session.mpi_pool = FakePool()

    t_sub = threading.Thread(target=lambda: comm_session.submit(lambda: None), daemon=True)
    t_sd: threading.Thread | None = None
    try:
        t_sub.start()
        assert in_worker_submit.wait(3)

        def do_shutdown():
            comm_session.shutdown(wait=True)
            shutdown_done.set()

        t_sd = threading.Thread(target=do_shutdown, daemon=True)
        t_sd.start()
        assert shutdown_waiting_on_lock.wait(3)
        release_worker_submit.set()
        t_sub.join(timeout=3)
        assert not t_sub.is_alive()
        # Shutdown must enter futures_wait with the still-pending rank0_future.
        assert futures_wait_entered.wait(3)
        assert not rank0_future.done()
        assert not shutdown_done.is_set()
        rank0_future.set_result(None)
        assert waiting_for_worker.wait(3)
        assert not shutdown_done.is_set()
        worker_future.set_result(None)
        assert shutdown_done.wait(3)
        t_sd.join(timeout=3)
        assert not t_sd.is_alive()
    finally:
        release_worker_submit.set()
        if not rank0_future.done():
            rank0_future.set_result(None)
        if not worker_future.done():
            worker_future.set_result(None)
        if t_sub.ident is not None:
            t_sub.join(timeout=3)
        if t_sd is not None and t_sd.ident is not None:
            t_sd.join(timeout=3)


@pytest.mark.parametrize("external_dir", [False, True])
def test_supervised_late_frontend_encode_after_controller_sweep_unlinks_unsent_shm(
    tmp_path, monkeypatch, external_dir
):
    """Late frontend encoding across controller teardown must unlink unsent SHM via pre_send_check."""
    import torch

    from tensorrt_llm.executor.request import GenerationRequest
    from tensorrt_llm.executor.utils import EngineDeadError, supervised_request_shm_token
    from tensorrt_llm.inputs.multimodal import MultimodalParams
    from tensorrt_llm.llmapi.engine_client import zmq_wire as zw
    from tensorrt_llm.sampling_params import SamplingParams

    if external_dir:
        ext_ipc = tmp_path / "ext_ipc"
        ext_ipc.mkdir(mode=0o700)
        cfg = SupervisedEngineConfig.allocate(ipc_dir=str(ext_ipc))
        ctrl = EngineController(config=cfg, shutdown_timeout_s=0.1)
    else:
        ctrl = EngineController(shutdown_timeout_s=0.1)
    ctrl._owner_ack_received = True
    ctrl._submitted = True
    ipc_dir = Path(ctrl.config.ipc_dir)
    marker = ctrl._dead_marker_path()
    req_token = supervised_request_shm_token(ctrl.config.engine_epoch)
    shm_prefix = f"trtllm_se_{req_token}_"
    shm_root = wc._shm_root_dir()

    proxy = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    proxy._is_supervised = True
    proxy._engine_dead = False
    proxy._worker_confirmed_dead = False
    proxy._supervised_dead_marker_level = 0
    proxy._ipc_dir_removed = False
    proxy._engine_dead_marker = marker
    proxy._fatal_error = None
    proxy._frontend_postproc_pool = None
    proxy._admission_lock = threading.Lock()
    proxy._error_queue = Queue()
    proxy.doing_shutdown = False
    proxy._results = {}
    proxy._cleanup_proxy_pending_shm = Mock()

    orig_encode = zw.encode_generation_requests
    send_called = False
    created_after_sweep = False

    def controller_teardown_then_encode(*args, **kwargs):
        nonlocal created_after_sweep
        # Run full controller _teardown() (including ExitStack t_mark -> t_sweep)
        # BEFORE encoding so the request SHM is created after the controller sweep
        # and only the frontend's pre_send_check cleanup can remove it.
        ctrl._teardown()
        cmsg = orig_encode(*args, **kwargs)
        created_after_sweep = any(p.name.startswith(shm_prefix) for p in shm_root.iterdir())
        return cmsg

    def fail_if_send_called(*args, **kwargs):
        nonlocal send_called
        send_called = True
        return 1

    monkeypatch.setattr(zw, "encode_generation_requests", controller_teardown_then_encode)
    monkeypatch.setattr(zw, "send_raw_proto", fail_if_send_called)

    req = GenerationRequest(
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(),
        multimodal_params=MultimodalParams(
            multimodal_data={
                "image": {"pixel_values": torch.zeros((300 * 1024,), dtype=torch.uint8)}
            }
        ),
    )
    fake_queue = SimpleNamespace(hmac_key=b"k" * 32)
    try:
        with pytest.raises(EngineDeadError):
            zw.proxy_send_request(
                fake_queue,
                req,
                mode="strict",
                frontend_id=0,
                session_key=object(),
                shm_token=req_token,
                pre_send_check=proxy._check_supervised_send_allowed,
            )
        assert created_after_sweep
        assert not send_called
        if external_dir:
            assert ipc_dir.exists()
            assert marker.exists()
        else:
            assert not ipc_dir.exists()
        assert not [p for p in shm_root.iterdir() if p.name.startswith(shm_prefix)]
    finally:
        wc.sweep_shm_token(req_token)
        if ctrl._directory is not None:
            ctrl._directory.cleanup()


def test_supervised_abandon_without_mpi_futures_sweeps_shm_on_rank0_exit(tmp_path, monkeypatch):
    """Empty mpi_futures sessions must defer SHM sweep across full _teardown()."""
    from tensorrt_llm.executor.utils import supervised_request_shm_token

    monkeypatch.setattr(wc, "_shm_root_dir", lambda: tmp_path)
    ctrl = EngineController(shutdown_timeout_s=0.1)
    resp_token = "resp" + ctrl.config.engine_epoch[:12]
    req_token = supervised_request_shm_token(ctrl.config.engine_epoch)
    ctrl.response_shm_token = resp_token
    ctrl._submitted = True
    ctrl.mpi_futures = []  # Matches RemoteMpiCommSessionClient.submit()

    rank0_exited = threading.Event()
    monitor_closed = threading.Event()

    class _FakeMonitor:
        def is_monitoring_rank(self, rank: int) -> bool:
            return rank == 0

        def find_dead_worker(self, rank: int | None = None):
            if rank0_exited.is_set():
                return SimpleNamespace(rank=0, pid=12345)
            return None

        def close(self) -> None:
            monitor_closed.set()

    ctrl._processes = _FakeMonitor()
    with wc.use_shm_token(resp_token):
        resp_loc = wc.write_shm_bytes(b"remote-response")
    with wc.use_shm_token(req_token):
        req_loc = wc.write_shm_bytes(b"remote-request")
    resp_path = wc._shm_path_for_name(resp_loc.name)
    req_path = wc._shm_path_for_name(req_loc.name)
    try:
        # Exercise full _teardown() ExitStack so dynamic self._processes.close() resolution is verified.
        ctrl._teardown()
        assert not monitor_closed.is_set()
        assert req_path.exists() and resp_path.exists()

        rank0_exited.set()
        assert monitor_closed.wait(timeout=3)
        assert not req_path.exists()
        assert not resp_path.exists()
    finally:
        rank0_exited.set()
        if req_path.exists():
            wc.unlink_shm(req_loc)
        if resp_path.exists():
            wc.unlink_shm(resp_loc)
        if ctrl._directory is not None:
            ctrl._directory.cleanup()


def test_mpi_pool_abandon_during_lazy_first_submit_deregisters_manager_thread(monkeypatch):
    """abandon() during first submit() must still deregister a lazily created manager thread."""
    import sys

    from tensorrt_llm.executor.mpi_session import MpiPoolSession

    fake_reg: dict[object, int] = {}
    fake_lib = SimpleNamespace(THREADS_QUEUES=fake_reg)
    monkeypatch.setitem(sys.modules, "mpi4py.futures._lib", fake_lib)

    entered = threading.Event()
    release_submit = threading.Event()
    manager_thread = object()

    class LazyPool:
        def __init__(self):
            self._pool = None

        def submit(self, fn, *args, **kwargs):
            entered.set()
            assert release_submit.wait(5)
            fake_reg[manager_thread] = 1
            self._pool = SimpleNamespace(thread=manager_thread)
            return Future()

        def shutdown(self, wait=True):
            assert wait is False

    pool_session = MpiPoolSession.__new__(MpiPoolSession)
    pool_session.n_workers = 1
    pool_session._wait_shutdown = False
    pool_session._shutting_down = False
    pool_session.mpi_pool = LazyPool()

    t_sub = threading.Thread(target=lambda: pool_session.submit(lambda: None), daemon=True)
    t_sub.start()
    assert entered.wait(3)

    t_ab = threading.Thread(target=pool_session.abandon, daemon=True)
    t_ab.start()
    deadline = time.monotonic() + 3.0
    while not getattr(pool_session, "_pool_dead", False) and time.monotonic() < deadline:
        time.sleep(0.005)
    assert getattr(pool_session, "_pool_dead", False)

    release_submit.set()
    t_sub.join(timeout=3)
    t_ab.join(timeout=3)
    assert not t_sub.is_alive() and not t_ab.is_alive()
    assert manager_thread not in fake_reg


def test_supervised_thinking_continuation_dead_marker_no_lock_inversion(tmp_path):
    """_check_supervised_send_allowed() must be lock-free so continuation under _thinking_lock never deadlocks."""
    from tensorrt_llm.executor.utils import EngineDeadError

    marker = tmp_path / "engine_dead-locktest"
    marker.write_text("leader_dead: worker exited", encoding="utf-8")

    proxy = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    proxy._is_supervised = True
    proxy._engine_dead = False
    proxy._worker_confirmed_dead = False
    proxy._supervised_dead_marker_level = 0
    proxy._ipc_dir_removed = False
    proxy._engine_dead_marker = marker
    proxy._fatal_error = None
    proxy._admission_lock = threading.Lock()
    proxy._thinking_lock = threading.Lock()
    proxy._error_queue = Queue()
    proxy._results = {}
    proxy._frontend_postproc_pool = None
    proxy.doing_shutdown = False
    proxy._cleanup_proxy_pending_shm = Mock()

    admission_held = threading.Event()
    thinking_held = threading.Event()
    continuation_done = threading.Event()
    submit_done = threading.Event()

    def concurrent_submit_holder():
        with proxy._admission_lock:
            admission_held.set()
            assert thinking_held.wait(3)
            with proxy._thinking_lock:
                pass
        submit_done.set()

    def continuation_sender():
        assert admission_held.wait(3)
        with proxy._thinking_lock:
            thinking_held.set()
            # Must raise without acquiring _admission_lock (which thread 1 holds!).
            with pytest.raises(EngineDeadError):
                proxy._check_supervised_send_allowed()
        # Publish fatal state only AFTER releasing _thinking_lock.
        proxy._check_supervised_engine_dead_marker()
        continuation_done.set()

    t1 = threading.Thread(target=concurrent_submit_holder, daemon=True)
    t2 = threading.Thread(target=continuation_sender, daemon=True)
    t1.start()
    t2.start()
    assert submit_done.wait(3)
    assert continuation_done.wait(3)
    t1.join(timeout=3)
    t2.join(timeout=3)
    assert proxy._worker_confirmed_dead is True


def test_supervised_external_dir_teardown_publishes_marker_before_sweep_despite_stalled_monitor(
    tmp_path,
):
    """External-dir teardown must publish the dead marker BEFORE sweeping even if monitor notification stalled."""
    ext_ipc = tmp_path / "ext_stalled"
    ext_ipc.mkdir(mode=0o700)
    cfg = SupervisedEngineConfig.allocate(ipc_dir=str(ext_ipc))
    ctrl = EngineController(config=cfg, shutdown_timeout_s=0.0)
    ctrl._submitted = True
    ctrl.failure = RuntimeError("worker died")
    ctrl._close_session = Mock()

    events: list[str] = []
    monitor_stalled = threading.Event()
    release_monitor = threading.Event()
    orig_write = ctrl._write_dead_marker

    def tracked_write(level: int, message: bytes) -> bool:
        if threading.current_thread().name == "stalled_monitor":
            monitor_stalled.set()
            assert release_monitor.wait(5)
        events.append("publish")
        return orig_write(level, message)

    ctrl._write_dead_marker = tracked_write
    orig_sweep = ctrl._sweep_after_exit
    ctrl._sweep_after_exit = lambda: (events.append("sweep"), orig_sweep())

    stalled = threading.Thread(
        target=lambda: ctrl._notify_frontends_worker_death(ctrl.failure, leader_dead=True),
        name="stalled_monitor",
        daemon=True,
    )
    ctrl._monitor = stalled
    stalled.start()
    assert monitor_stalled.wait(3)
    try:
        ctrl._teardown()
        # Teardown MUST have published the marker BEFORE running _sweep_after_exit().
        assert events[:2] == ["publish", "sweep"], events
        assert ctrl._dead_marker_path().exists()
    finally:
        release_monitor.set()
        stalled.join(timeout=3)


def test_mpi_pool_release_exit_joins_three_thread_interleave(monkeypatch):
    """Publishing _pool_dead before inspecting mpi_pool prevents 3-thread leak across submit/release/shutdown."""
    import sys

    from tensorrt_llm.executor import mpi_session as mpi_mod
    from tensorrt_llm.executor.mpi_session import MpiPoolSession

    fake_reg: dict[object, int] = {}
    monkeypatch.setitem(
        sys.modules, "mpi4py.futures._lib", SimpleNamespace(THREADS_QUEUES=fake_reg)
    )

    first_submit = threading.Event()
    finish_submit = threading.Event()
    release_paused = threading.Event()
    resume_release = threading.Event()
    manager_thread = object()
    shutdown_waits: list[bool] = []

    orig_abandon = mpi_mod._abandon_mpi_pool_threads

    def hooked_abandon(pool):
        orig_abandon(pool)
        if threading.current_thread().name == "release_thread":
            release_paused.set()
            assert resume_release.wait(5)

    monkeypatch.setattr(mpi_mod, "_abandon_mpi_pool_threads", hooked_abandon)

    class LazyPool:
        def __init__(self):
            self._pool = None

        def submit(self, fn, *args, **kwargs):
            first_submit.set()
            assert finish_submit.wait(5)
            fake_reg[manager_thread] = 1
            self._pool = SimpleNamespace(thread=manager_thread)
            return Future()

        def shutdown(self, wait=True):
            shutdown_waits.append(wait)

    pool_session = MpiPoolSession.__new__(MpiPoolSession)
    pool_session.n_workers = 1
    pool_session._wait_shutdown = False
    pool_session._shutting_down = False
    pool_session.mpi_pool = LazyPool()

    t_sub = threading.Thread(target=lambda: pool_session.submit(lambda: None), daemon=True)
    t_sub.start()
    assert first_submit.wait(3)

    t_rel = threading.Thread(
        target=pool_session.release_exit_joins, name="release_thread", daemon=True
    )
    t_rel.start()
    assert release_paused.wait(3)

    # _pool_dead is already published before release_exit_joins finishes, so both
    # submit()'s finally and shutdown(wait=True) observe it and deregister.
    finish_submit.set()
    t_sub.join(timeout=3)
    assert not t_sub.is_alive()
    assert manager_thread not in fake_reg
    with pytest.raises(RuntimeError, match="already shut down"):
        pool_session.submit(abs, -1)

    pool_session.shutdown(wait=True)
    resume_release.set()
    t_rel.join(timeout=3)
    assert not t_rel.is_alive()
    assert shutdown_waits == [False]
    assert manager_thread not in fake_reg


def test_supervised_thinking_continuation_rollback_concurrent_death_wakes_once(tmp_path):
    """Thinking continuation rollback must never leave result absent from _results or wake it twice."""
    from tensorrt_llm.executor.utils import EngineDeadError

    marker = tmp_path / "engine_dead-rollback"
    marker.write_text("unavailable: worker died", encoding="utf-8")

    proxy = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    proxy._is_supervised = True
    proxy._serve_engine_wire_mode = "off"
    proxy._engine_dead = False
    proxy._worker_confirmed_dead = False
    proxy._supervised_dead_marker_level = 0
    proxy._ipc_dir_removed = False
    proxy._engine_dead_marker = marker
    proxy._fatal_error = None
    proxy._admission_lock = threading.Lock()
    proxy._thinking_lock = threading.Lock()
    proxy._error_queue = Queue()
    proxy._frontend_postproc_pool = None
    proxy._wire_decode_logged_handles = set()
    proxy.doing_shutdown = False
    proxy._cleanup_proxy_pending_shm = Mock()

    res_q: Queue = Queue()
    result = SimpleNamespace(request_id="req-1", queue=res_q, abort=Mock())
    death_notified = threading.Event()
    death_thread_holder: list[threading.Thread] = []

    class _SignalOnPutQueue(Queue):
        def put(self, item, *args, **kwargs):
            super().put(item, *args, **kwargs)
            death_notified.set()

    res_q = _SignalOnPutQueue()
    result.queue = res_q

    class _ConcurrentDeathDict(dict):
        """Triggers concurrent dead-marker publication from another thread right inside rollback pop()."""

        def pop(self, key, *args):
            if key == 2:
                t = threading.Thread(target=proxy._check_supervised_engine_dead_marker, daemon=True)
                death_thread_holder.append(t)
                t.start()
                assert death_notified.wait(timeout=5)
            return super().pop(key, *args)

    proxy._results = _ConcurrentDeathDict({1: result})

    continuation = SimpleNamespace(set_id=lambda _id: None)
    thinking_budget = SimpleNamespace(
        consume=lambda _res: (None, False, continuation),
        submitted=True,
        aborted=False,
        sequence_index=0,
    )
    proxy._thinking_requests = {"req-1": {1: thinking_budget}}
    proxy._get_next_client_id = lambda: 2
    proxy._send_request = Mock(side_effect=EngineDeadError(RuntimeError("worker died")))
    fake_response = SimpleNamespace(client_id=1)
    proxy.result_queue = SimpleNamespace(get=Mock(return_value=fake_response))

    assert proxy.dispatch_result_task() is True
    assert len(death_thread_holder) == 1
    death_thread_holder[0].join(timeout=5)
    assert not death_thread_holder[0].is_alive()
    assert proxy._engine_dead is True
    assert proxy._results == {}
    assert "req-1" not in proxy._thinking_requests

    woke = res_q.get(timeout=1)
    assert isinstance(woke, EngineDeadError)
    assert res_q.empty()

    # Subsequent frontend shutdown must not deliver a duplicate EngineDeadError.
    proxy._stop_dispatch_thread = Mock(return_value=True)
    proxy._dispatcher_exited = True
    proxy.result_queue.close = Mock()
    proxy.request_queue = SimpleNamespace(close=Mock())
    proxy._request_sender = None
    proxy._close_request_sender = Mock()
    proxy._abandon_request_queue_if_sender_alive = Mock(return_value=False)
    proxy._proto_admin_client = None
    proxy._proto_control_client = None
    proxy.rpc_client = None
    proxy._worker_process_monitor = None
    proxy._drain_error_queue = Mock()
    proxy.shutdown()
    assert res_q.empty()
    assert proxy._results == {}


def test_supervised_thinking_budget_cancel_saturation_fails_request_deterministically(monkeypatch):
    """Saturated cancel send and ordinary ErrorResponse must deliver once without id()-reuse aliasing."""
    from tensorrt_llm.executor.utils import EngineDeadError, ErrorResponse
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_mod

    # Deterministically force id() collisions across distinct result objects so
    # any proxy-level id-set deduplication would fail this test every time.
    monkeypatch.setattr(proxy_mod, "id", lambda _obj: 0xDEADBEEF, raising=False)

    proxy = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    proxy._is_supervised = True
    proxy._serve_engine_wire_mode = "off"
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy._admission_lock = threading.Lock()
    proxy._thinking_lock = threading.Lock()
    proxy._frontend_postproc_pool = None
    proxy._wire_decode_logged_handles = set()
    proxy.doing_shutdown = False
    proxy._cleanup_proxy_pending_shm = Mock()

    class _DeathDuringPutQueue(Queue):
        def put(self, item, *args, **kwargs):
            if isinstance(item, ErrorResponse):
                proxy._mark_engine_dead(
                    RuntimeError("concurrent sender failure"), unlink_pending_shm=False
                )
            super().put(item, *args, **kwargs)

    res_q: Queue = _DeathDuringPutQueue()
    result = SimpleNamespace(request_id="req-cancel-sat", queue=res_q)
    proxy._results = {7: result}
    thinking_budget = SimpleNamespace(
        consume=lambda _res: (None, True, None),
        submitted=True,
        aborted=False,
        sequence_index=0,
    )
    proxy._thinking_requests = {"req-cancel-sat": {7: thinking_budget}}
    proxy._send_request = Mock(return_value=False)
    proxy.result_queue = SimpleNamespace(get=Mock(return_value=SimpleNamespace(client_id=7)))

    assert proxy.dispatch_result_task() is True
    err = res_q.get(timeout=1)
    assert isinstance(err, ErrorResponse)
    assert "saturated" in err.error_msg
    assert res_q.empty()
    assert 7 not in proxy._results
    assert "req-cancel-sat" not in proxy._thinking_requests

    # Subsequent distinct result with colliding id() must still receive its terminal error
    # AND ordinary ErrorResponse racing with concurrent _mark_engine_dead() must deliver once.
    proxy._engine_dead = False
    next_q: Queue = Queue()
    next_result = SimpleNamespace(request_id="req-ordinary-err", queue=next_q)

    class _RaceOnOrdinaryErrorDict(dict):
        def get(self, key, default=None):
            val = super().get(key, default)
            if key == 9 and val is next_result and not proxy._engine_dead:
                proxy._mark_engine_dead(
                    RuntimeError("async sender failed"), unlink_pending_shm=False
                )
            return val

    proxy._results = _RaceOnOrdinaryErrorDict({9: next_result})
    proxy._thinking_requests = {}
    proxy.result_queue = SimpleNamespace(get=Mock(return_value=ErrorResponse(9, "worker error", 9)))
    assert proxy.dispatch_result_task() is True
    first_terminal = next_q.get(timeout=1)
    assert isinstance(first_terminal, EngineDeadError)
    assert next_q.empty()
    assert 9 not in proxy._results

    # Successful is_final=True response racing with concurrent _mark_engine_dead()
    # must also deliver at most one terminal item.
    from tensorrt_llm.executor.utils import ResponseWrapper

    proxy._engine_dead = False
    final_q: Queue = Queue()
    final_result = SimpleNamespace(request_id="req-final-race", queue=final_q)

    class _RaceOnFinalDict(dict):
        def get(self, key, default=None):
            val = super().get(key, default)
            if key == 11 and val is final_result and not proxy._engine_dead:
                proxy._mark_engine_dead(
                    RuntimeError("async sender failed on final"), unlink_pending_shm=False
                )
            return val

    proxy._results = _RaceOnFinalDict({11: final_result})
    final_resp = ResponseWrapper(
        SimpleNamespace(
            client_id=11,
            has_error=lambda: False,
            result=SimpleNamespace(is_final=True),
        )
    )
    proxy.result_queue = SimpleNamespace(get=Mock(return_value=final_resp))
    assert proxy.dispatch_result_task() is True
    assert isinstance(final_q.get(timeout=1), EngineDeadError)
    assert final_q.empty()
    assert 11 not in proxy._results

    # abort_request() failing due to queue saturation must NOT set thinking.aborted=True
    # (which would otherwise bypass thinking budget enforcement on subsequent tokens).
    proxy._engine_dead = False
    proxy._fatal_error = None
    proxy._request_sender = SimpleNamespace(_closed=False)
    active_thinking = SimpleNamespace(submitted=True, aborted=False)
    proxy._thinking_requests = {13: {13: active_thinking}}
    proxy._send_request = Mock(return_value=False)
    with pytest.raises(RuntimeError, match="saturated"):
        proxy.abort_request(13)
    assert active_thinking.aborted is False
    proxy._send_request = Mock(return_value=True)
    proxy.abort_request(13)
    assert active_thinking.aborted is True


def test_supervised_request_sender_async_transport_error_notifies_frontend():
    """Supervised _RequestSender must invoke fatal callback on non-timeout transport errors."""
    from tensorrt_llm.llmapi.engine_client.proxy import _RequestSender
    from tensorrt_llm.llmapi.engine_client.zmq_wire import RawServeEngineFrame

    err_q: Queue = Queue()
    notified: list[BaseException] = []
    notified_ev = threading.Event()
    dropped: list[str] = []

    def on_failure(exc: BaseException) -> None:
        notified.append(exc)
        notified_ev.set()

    broken_queue = SimpleNamespace(
        send_raw_noblock=Mock(side_effect=OSError("EPIPE")),
        queue=SimpleNamespace(hmac_key=b""),
    )
    sender = _RequestSender(
        broken_queue,
        err_q,
        max_pending=4,
        send_timeout_ms=100,
        on_send_timeout=on_failure,
    )
    try:
        assert sender.send(RawServeEngineFrame(b"frame"), on_drop=lambda: dropped.append("f1"))
        assert notified_ev.wait(3)
        assert len(notified) == 1 and isinstance(notified[0], OSError)
        assert dropped == ["f1"]
        assert isinstance(err_q.get(timeout=1), OSError)
    finally:
        sender.close(send_sentinel=False, timeout=1.0)


def test_supervised_frontend_proxy_gc_after_first_send_stops_sender_thread(session):
    """Weak callback in _RequestSender must allow GC/__del__ cleanup after first send."""
    import gc
    import weakref

    from tensorrt_llm.llmapi.engine_client.zmq_wire import RawServeEngineFrame

    controller = EngineController(mpi_session=session, shutdown_timeout_s=2.0)
    controller.start(worker_cls=_Worker)
    try:
        info = controller.build_attach_info(0)
        proxy = GenerationExecutor.create(model_world_size=1, _supervised_attach_info=info)
        assert isinstance(proxy, GenerationExecutorFrontendProxy)
        proxy_ref = weakref.ref(proxy)
        sender = proxy._request_sender
        assert sender is not None
        sent = threading.Event()
        sender._request_queue = SimpleNamespace(
            send_raw_noblock=lambda *_a, **_k: (sent.set(), True)[1],
            queue=SimpleNamespace(hmac_key=b""),
        )
        assert sender.send(RawServeEngineFrame(b"gc-probe"))
        assert sent.wait(3)
        sender_thread = sender._thread
        assert sender_thread is not None and sender_thread.is_alive()

        # Dropping the caller's reference without explicit shutdown() must GC proxy
        # and run __del__() -> shutdown(), stopping the sender thread.
        del sender
        del proxy
        gc.collect()
        assert proxy_ref() is None
        sender_thread.join(timeout=3)
        assert not sender_thread.is_alive()
    finally:
        controller.shutdown()


def test_supervised_publisher_timeout_completed_futures_hands_off_monitor_for_response_shm(
    tmp_path, monkeypatch
):
    """Completed futures with timed-out publisher must still hand off rank-0 monitor to sweep response SHM."""
    from tensorrt_llm.executor.utils import supervised_request_shm_token

    monkeypatch.setattr(wc, "_shm_root_dir", lambda: tmp_path)
    ctrl = EngineController(shutdown_timeout_s=0.1)
    resp_token = "resp" + ctrl.config.engine_epoch[:12]
    req_token = supervised_request_shm_token(ctrl.config.engine_epoch)
    ctrl.response_shm_token = resp_token
    ctrl._submitted = True
    done_future: Future = Future()
    done_future.set_exception(RuntimeError("await_response_thread did not stop within timeout"))
    ctrl.mpi_futures = [done_future]

    rank0_exited = threading.Event()
    monitor_closed = threading.Event()

    class _FakeMonitor:
        def is_monitoring_rank(self, rank: int) -> bool:
            return rank == 0

        def find_dead_worker(self, rank: int | None = None):
            if rank0_exited.is_set():
                return SimpleNamespace(rank=0, pid=34567)
            return None

        def close(self) -> None:
            monitor_closed.set()

    ctrl._processes = _FakeMonitor()
    with wc.use_shm_token(resp_token):
        resp_loc = wc.write_shm_bytes(b"pub-timeout-response")
    with wc.use_shm_token(req_token):
        req_loc = wc.write_shm_bytes(b"pub-timeout-request")
    resp_path = wc._shm_path_for_name(resp_loc.name)
    req_path = wc._shm_path_for_name(req_loc.name)
    try:
        ctrl._teardown()
        # Request SHM is swept immediately once futures complete; response SHM waits for rank 0 exit.
        assert not req_path.exists()
        assert resp_path.exists()
        assert not monitor_closed.is_set()

        rank0_exited.set()
        assert monitor_closed.wait(timeout=3)
        assert not resp_path.exists()
    finally:
        rank0_exited.set()
        if req_path.exists():
            wc.unlink_shm(req_loc)
        if resp_path.exists():
            wc.unlink_shm(resp_loc)
        if ctrl._directory is not None:
            ctrl._directory.cleanup()


def test_supervised_abandon_with_pending_mpi_futures_sweeps_shm_on_rank0_exit(
    tmp_path, monkeypatch
):
    """Pending wedged MPI futures must still hand off rank-0 monitor so SHM is swept once on exit."""
    from tensorrt_llm.executor.utils import supervised_request_shm_token

    monkeypatch.setattr(wc, "_shm_root_dir", lambda: tmp_path)
    ctrl = EngineController(shutdown_timeout_s=0.1)
    resp_token = "resp" + ctrl.config.engine_epoch[:12]
    req_token = supervised_request_shm_token(ctrl.config.engine_epoch)
    ctrl.response_shm_token = resp_token
    ctrl._submitted = True
    wedged_future: Future = Future()
    ctrl.mpi_futures = [wedged_future]

    rank0_exited = threading.Event()
    monitor_closed = threading.Event()

    class _FakeMonitor:
        def is_monitoring_rank(self, rank: int) -> bool:
            return rank == 0

        def find_dead_worker(self, rank: int | None = None):
            if rank0_exited.is_set():
                return SimpleNamespace(rank=0, pid=23456)
            return None

        def close(self) -> None:
            monitor_closed.set()

    ctrl._processes = _FakeMonitor()
    with wc.use_shm_token(resp_token):
        resp_loc = wc.write_shm_bytes(b"wedged-future-response")
    with wc.use_shm_token(req_token):
        req_loc = wc.write_shm_bytes(b"wedged-future-request")
    resp_path = wc._shm_path_for_name(resp_loc.name)
    req_path = wc._shm_path_for_name(req_loc.name)
    try:
        ctrl._teardown()
        assert not monitor_closed.is_set()
        assert req_path.exists() and resp_path.exists()

        # Rank 0 exits while MPI future stays permanently pending.
        rank0_exited.set()
        assert monitor_closed.wait(timeout=3)
        assert not req_path.exists()
        assert not resp_path.exists()
        # Late future completion after monitor-triggered sweep must be a safe no-op.
        wedged_future.set_result(None)
    finally:
        rank0_exited.set()
        if req_path.exists():
            wc.unlink_shm(req_loc)
        if resp_path.exists():
            wc.unlink_shm(resp_loc)
        if ctrl._directory is not None:
            ctrl._directory.cleanup()


def test_supervised_owned_dir_cleanup_failure_skips_sweep_and_marks_failed():
    """Controller-owned IPC dir cleanup failure must skip SHM sweep and mark controller FAILED."""
    from tensorrt_llm.llmapi.engine_client.engine_controller import _State

    ctrl = EngineController(shutdown_timeout_s=0.0)
    ctrl._submitted = True
    ctrl._owner_ack_received = True
    ctrl._close_session = Mock()
    ctrl._sweep_after_exit = Mock()
    close_processes = Mock()
    ctrl._processes = SimpleNamespace(
        find_dead_worker=lambda rank=None: None,
        close=close_processes,
    )
    real_dir = ctrl._directory
    ctrl._directory = SimpleNamespace(cleanup=Mock(side_effect=OSError("EBUSY")))
    try:
        ctrl._teardown()
        ctrl._sweep_after_exit.assert_not_called()
        close_processes.assert_called_once()
        assert isinstance(ctrl.failure, OSError)
        assert ctrl._state is _State.FAILED
    finally:
        if real_dir is not None:
            real_dir.cleanup()


def test_supervised_external_dir_marker_write_failure_skips_sweep_and_marks_failed(
    tmp_path, monkeypatch
):
    """External-dir teardown must not sweep SHM or report STOPPED if dead-marker publish fails."""
    import os as _os

    from tensorrt_llm.llmapi.engine_client.engine_controller import _State

    ext_ipc = tmp_path / "ext_enospc"
    ext_ipc.mkdir(mode=0o700)
    cfg = SupervisedEngineConfig.allocate(ipc_dir=str(ext_ipc))
    ctrl = EngineController(config=cfg, shutdown_timeout_s=0.0)
    ctrl._submitted = True
    ctrl._owner_ack_received = True
    ctrl._close_session = Mock()
    ctrl._sweep_after_exit = Mock()
    close_processes = Mock()
    ctrl._processes = SimpleNamespace(
        find_dead_worker=lambda rank=None: None,
        close=close_processes,
    )

    monkeypatch.setattr(_os, "replace", Mock(side_effect=OSError("ENOSPC")))

    ctrl._teardown()

    assert ctrl._dead_marker_published_level == 0
    assert not ctrl._dead_marker_path().exists()
    assert not ctrl._dead_marker_path().with_suffix(".tmp").exists()
    ctrl._sweep_after_exit.assert_not_called()
    close_processes.assert_called_once()
    assert isinstance(ctrl.failure, RuntimeError)
    assert ctrl._state is _State.FAILED


def test_mpi_pool_concurrent_shutdown_wait_blocks_until_worker_exit():
    """Concurrent MpiPoolSession.shutdown(wait=True) must block until teardown & worker exit complete."""
    from tensorrt_llm.executor.mpi_session import MpiPoolSession

    wait_exit_entered = threading.Event()
    release_wait_exit = threading.Event()
    caller1_done = threading.Event()
    caller2_done = threading.Event()

    class FakePool:
        def __init__(self):
            self.shutdown_calls: list[bool] = []

        def shutdown(self, wait=True):
            self.shutdown_calls.append(wait)

    session = MpiPoolSession.__new__(MpiPoolSession)
    session.n_workers = 1
    session._wait_shutdown = True
    session._pool_dead = False
    session._shutting_down = False
    session.mpi_pool = FakePool()

    def blocking_wait_workers_exit():
        wait_exit_entered.set()
        assert release_wait_exit.wait(5)

    session._wait_workers_exit = blocking_wait_workers_exit

    t1 = threading.Thread(
        target=lambda: (session.shutdown(wait=True), caller1_done.set()), daemon=True
    )
    t1.start()
    assert wait_exit_entered.wait(3)

    # wait=False returns immediately even while caller 1 is waiting for worker exit.
    session.shutdown(wait=False)

    # A concurrent wait=True caller must block until caller 1 completes _wait_workers_exit().
    wait_started = threading.Event()
    orig_done = session._get_shutdown_done()

    class _ObservedEvent:
        def wait(self, timeout=None):
            wait_started.set()
            return orig_done.wait(timeout=timeout)

        def set(self):
            return orig_done.set()

        def is_set(self):
            return orig_done.is_set()

    session._shutdown_done = _ObservedEvent()
    t2 = threading.Thread(
        target=lambda: (session.shutdown(wait=True), caller2_done.set()), daemon=True
    )
    t2.start()
    assert wait_started.wait(3)
    assert not caller2_done.is_set()

    release_wait_exit.set()
    assert caller1_done.wait(3)
    assert caller2_done.wait(3)
    t1.join(timeout=3)
    t2.join(timeout=3)


def test_mpi_comm_concurrent_shutdown_wait_blocks_until_rank0_futures_done():
    """Concurrent MpiCommSession.shutdown(wait=True) must block until shared-pool rank-0 futures finish."""
    from tensorrt_llm.executor.mpi_session import MpiCommSession, _Rank0Dispatcher

    rank0_future: Future = Future()
    caller1_done = threading.Event()
    caller2_done = threading.Event()
    wait_started = threading.Event()

    comm_session = MpiCommSession.__new__(MpiCommSession)
    comm_session.n_workers = 2
    comm_session.owns_mpi_pool = False
    comm_session._shutting_down = False
    comm_session._rank_futures = {rank0_future}
    comm_session._rank0_dispatcher = _Rank0Dispatcher()
    comm_session._rank0_dispatcher.executor = Mock()
    comm_session.mpi_pool = Mock()

    real_done = threading.Event()

    class _ObservedEvent:
        def wait(self, timeout=None):
            wait_started.set()
            return real_done.wait(timeout=timeout)

        def set(self):
            return real_done.set()

        def is_set(self):
            return real_done.is_set()

    comm_session._shutdown_done = _ObservedEvent()

    t1 = threading.Thread(
        target=lambda: (comm_session.shutdown(wait=True), caller1_done.set()), daemon=True
    )
    nowait_done = threading.Event()
    t_nowait: threading.Thread | None = None
    t2: threading.Thread | None = None
    try:
        t1.start()
        # Wait until caller 1 has transitioned _shutting_down under lock.
        deadline = time.monotonic() + 3.0
        while not comm_session._shutting_down and time.monotonic() < deadline:
            time.sleep(0.005)
        assert comm_session._shutting_down

        # wait=False returns immediately without blocking on caller 1 or rank0_future.
        t_nowait = threading.Thread(
            target=lambda: (comm_session.shutdown(wait=False), nowait_done.set()), daemon=True
        )
        t_nowait.start()
        assert nowait_done.wait(3)
        t_nowait.join(timeout=3)
        assert not t_nowait.is_alive()

        # Concurrent wait=True blocks until rank0_future completes.
        t2 = threading.Thread(
            target=lambda: (comm_session.shutdown(wait=True), caller2_done.set()), daemon=True
        )
        t2.start()
        assert wait_started.wait(3)
        assert not caller1_done.is_set()
        assert not caller2_done.is_set()

        rank0_future.set_result(None)
        assert caller1_done.wait(3)
        assert caller2_done.wait(3)
        t1.join(timeout=3)
        t2.join(timeout=3)
    finally:
        if not rank0_future.done():
            rank0_future.set_result(None)
        if t_nowait is not None and t_nowait.ident is not None:
            t_nowait.join(timeout=3)
        if t1.ident is not None:
            t1.join(timeout=3)
        if t2 is not None and t2.ident is not None:
            t2.join(timeout=3)


def test_supervised_dead_marker_uses_full_epoch_digest():
    """Two supervised engines in one ipc_dir sharing a 12-char epoch prefix must not collide."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="ep-") as tmp_dir:
        ipc_dir = Path(tmp_dir)
        cfg_a = SupervisedEngineConfig(
            ipc_dir=str(ipc_dir),
            request_addr=f"ipc://{ipc_dir}/req_a.sock",
            result_addrs=(f"ipc://{ipc_dir}/res_a_0.sock",),
            control_addr=f"ipc://{ipc_dir}/ctl_a.sock",
            hmac_key=b"a" * 32,
            rpc_hmac_key=b"b" * 32,
            owner_shutdown_addr=f"ipc://{ipc_dir}/own_a.sock",
            owner_hmac_key=b"c" * 32,
            engine_epoch="sharedprefix_engine_alpha",
        )
        cfg_b = SupervisedEngineConfig(
            ipc_dir=str(ipc_dir),
            request_addr=f"ipc://{ipc_dir}/req_b.sock",
            result_addrs=(f"ipc://{ipc_dir}/res_b_0.sock",),
            control_addr=f"ipc://{ipc_dir}/ctl_b.sock",
            hmac_key=b"d" * 32,
            rpc_hmac_key=b"e" * 32,
            owner_shutdown_addr=f"ipc://{ipc_dir}/own_b.sock",
            owner_hmac_key=b"f" * 32,
            engine_epoch="sharedprefix_engine_beta",
        )
        ctrl_a = EngineController(config=cfg_a, shutdown_timeout_s=0.1)
        ctrl_b = EngineController(config=cfg_b, shutdown_timeout_s=0.1)
        assert ctrl_a._dead_marker_path() != ctrl_b._dead_marker_path()

        # Verify fallback derivation in proxy matches EngineController._dead_marker_path().
        from tensorrt_llm.executor.utils import supervised_dead_marker_name

        assert ctrl_b._dead_marker_path() == Path(
            cfg_b.ipc_dir
        ).resolve() / supervised_dead_marker_name(cfg_b.engine_epoch)

        # Stopping engine A writes only A's marker; frontend B attaching without
        # explicit dead_marker_path derives B's marker via fallback and stays healthy.
        assert ctrl_a._write_dead_marker(1, b"engine A stopped")
        assert ctrl_a._dead_marker_path().exists()
        assert not ctrl_b._dead_marker_path().exists()

        attach_b = ctrl_b.build_attach_info(lane_id=0)
        attach_b.pop("dead_marker_path", None)
        worker_b = _Worker()
        worker_b.supervised_config = cfg_b
        server_b = ZmqControlServer(worker_b, cfg_b.control_addr, cfg_b.rpc_hmac_key)
        server_b.prepare_metadata()
        proxy_b: GenerationExecutorFrontendProxy | None = None
        try:
            server_b.start()
            try:
                proxy_b = GenerationExecutorFrontendProxy(attach_b, frontend_id=0)
                assert proxy_b._engine_dead_marker == ctrl_b._dead_marker_path()
                assert proxy_b.check_health() is True
                assert proxy_b._fatal_error is None
                assert ctrl_b._write_dead_marker(1, b"engine B stopped")
                assert proxy_b.check_health() is False
            finally:
                if proxy_b is not None:
                    proxy_b.shutdown()
        finally:
            server_b.close()


def test_mpi_sessions_wait_false_then_concurrent_wait_true_blocks_all_waiters():
    """After wait=False, concurrent wait=True callers must all block until underlying join completes."""
    from tensorrt_llm.executor.mpi_session import MpiCommSession, MpiPoolSession, _Rank0Dispatcher

    # 1. MpiPoolSession: simulate mpi4py clearing internal _pool on first wait=True.
    pool_join_entered = threading.Event()
    pool_join_release = threading.Event()

    class _Mpi4pyLikePool:
        def __init__(self):
            self._pool = object()
            self.wait_true_joins = 0

        def shutdown(self, wait=True):
            if not wait:
                return
            p = self._pool
            self._pool = None
            if p is not None:
                self.wait_true_joins += 1
                pool_join_entered.set()
                assert pool_join_release.wait(5)

    pool_session = MpiPoolSession.__new__(MpiPoolSession)
    pool_session.n_workers = 1
    pool_session._wait_shutdown = True
    pool_session._pool_dead = False
    pool_session._shutting_down = False
    fake_pool = _Mpi4pyLikePool()
    pool_session.mpi_pool = fake_pool
    exit_entered = threading.Event()
    exit_release = threading.Event()
    pool_session._wait_workers_exit = lambda: (exit_entered.set(), exit_release.wait(5))

    pool_session.shutdown(wait=False)
    assert not exit_entered.is_set()

    p1_done = threading.Event()
    p2_done = threading.Event()
    wait_done_observed = threading.Event()
    real_wait_done = pool_session._get_shutdown_wait_done()

    class _ObservedWaitEvent:
        def wait(self, timeout=None):
            wait_done_observed.set()
            return real_wait_done.wait(timeout=timeout)

        def set(self):
            return real_wait_done.set()

        def is_set(self):
            return real_wait_done.is_set()

    pool_session._shutdown_wait_done = _ObservedWaitEvent()
    pt1 = threading.Thread(
        target=lambda: (pool_session.shutdown(wait=True), p1_done.set()), daemon=True
    )
    pt1.start()
    assert pool_join_entered.wait(3)

    pt2 = threading.Thread(
        target=lambda: (pool_session.shutdown(wait=True), p2_done.set()), daemon=True
    )
    pt2.start()
    assert wait_done_observed.wait(3)
    assert not p1_done.is_set()
    assert not p2_done.is_set()

    pool_join_release.set()
    assert exit_entered.wait(3)
    assert not p1_done.is_set()
    assert not p2_done.is_set()

    exit_release.set()
    assert p1_done.wait(3)
    assert p2_done.wait(3)
    assert fake_pool.wait_true_joins == 1
    pt1.join(timeout=3)
    pt2.join(timeout=3)

    # 2. MpiCommSession (owned pool): same wait=False -> two concurrent wait=True guarantee.
    comm_join_entered = threading.Event()
    comm_join_release = threading.Event()

    class _OwnedCommPool:
        def __init__(self):
            self._pool = object()
            self.wait_true_joins = 0

        def shutdown(self, wait=True):
            if not wait:
                return
            p = self._pool
            self._pool = None
            if p is not None:
                self.wait_true_joins += 1
                comm_join_entered.set()
                assert comm_join_release.wait(5)

    comm_session = MpiCommSession.__new__(MpiCommSession)
    comm_session.n_workers = 2
    comm_session.owns_mpi_pool = True
    comm_session._shutting_down = False
    comm_session._abandoned = False
    comm_session._rank0_dispatcher = _Rank0Dispatcher()
    comm_session._rank0_dispatcher.executor = Mock()
    owned_pool = _OwnedCommPool()
    comm_session.mpi_pool = owned_pool

    comm_session.shutdown(wait=False)

    c1_done = threading.Event()
    c2_done = threading.Event()
    comm_wait_observed = threading.Event()
    real_comm_wait_done = comm_session._get_shutdown_wait_done()

    class _ObservedCommWaitEvent:
        def wait(self, timeout=None):
            comm_wait_observed.set()
            return real_comm_wait_done.wait(timeout=timeout)

        def set(self):
            return real_comm_wait_done.set()

        def is_set(self):
            return real_comm_wait_done.is_set()

    comm_session._shutdown_wait_done = _ObservedCommWaitEvent()
    ct1 = threading.Thread(
        target=lambda: (comm_session.shutdown(wait=True), c1_done.set()), daemon=True
    )
    ct1.start()
    assert comm_join_entered.wait(3)

    ct2 = threading.Thread(
        target=lambda: (comm_session.shutdown(wait=True), c2_done.set()), daemon=True
    )
    ct2.start()
    assert comm_wait_observed.wait(3)
    assert not c1_done.is_set()
    assert not c2_done.is_set()

    comm_join_release.set()
    assert c1_done.wait(3)
    assert c2_done.wait(3)
    assert owned_pool.wait_true_joins == 1
    ct1.join(timeout=3)
    ct2.join(timeout=3)


def test_mpi_comm_abandon_prevents_blocking_shutdown_and_del():
    """MpiCommSession.abandon() must prevent later shutdown(wait=True) and __del__ from blocking."""
    from tensorrt_llm.executor.mpi_session import MpiCommSession, _Rank0Dispatcher

    pending_rank0: Future = Future()
    comm_session = MpiCommSession.__new__(MpiCommSession)
    comm_session.n_workers = 2
    comm_session.owns_mpi_pool = False
    comm_session._shutting_down = False
    comm_session._abandoned = False
    comm_session._rank_futures = {pending_rank0}
    comm_session._rank0_dispatcher = _Rank0Dispatcher()
    comm_session._rank0_dispatcher.executor = Mock()
    comm_session.mpi_pool = Mock()
    abort_called = threading.Event()
    comm_session.abort = abort_called.set

    comm_session.abandon()
    # Neither subsequent shutdown(wait=True) nor shutdown_abort()/__del__() may block on pending_rank0.
    done = threading.Event()
    t = threading.Thread(
        target=lambda: (
            comm_session.shutdown(wait=True),
            comm_session.shutdown_abort(grace=0.5),
            done.set(),
        ),
        daemon=True,
    )
    t.start()
    assert done.wait(3)
    assert not abort_called.is_set()
    t.join(timeout=3)


def test_mpi_sessions_new_instance_concurrent_first_shutdown():
    """__new__-constructed sessions without pre-initialized locks/events must not deadlock on concurrent shutdown."""
    from tensorrt_llm.executor.mpi_session import MpiCommSession, MpiPoolSession, _Rank0Dispatcher

    for cls in (MpiPoolSession, MpiCommSession):
        barrier = threading.Barrier(4)
        session: Any = cls.__new__(cls)
        session.n_workers = 2
        session._shutting_down = False
        if cls is MpiPoolSession:
            session._wait_shutdown = False
            session._pool_dead = False
            session.mpi_pool = Mock()
        else:
            session.owns_mpi_pool = False
            session._rank0_dispatcher = _Rank0Dispatcher()
            session._rank0_dispatcher.executor = Mock()
            session.mpi_pool = Mock()

        errors: list[BaseException] = []

        def _worker():
            try:
                barrier.wait(timeout=3)
                session.shutdown(wait=True)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, daemon=True) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=3)
            assert not t.is_alive()
        assert not errors


def test_mpi_sessions_concurrent_shutdown_propagates_teardown_error():
    """When owner shutdown(wait=True) fails, concurrent wait=True callers must also observe the error."""
    from tensorrt_llm.executor.mpi_session import MpiCommSession, MpiPoolSession, _Rank0Dispatcher

    for cls in (MpiPoolSession, MpiCommSession):
        entered = threading.Event()
        release = threading.Event()

        class _FailingPool:
            def shutdown(self, wait=True):
                entered.set()
                assert release.wait(5)
                raise RuntimeError("pool teardown boom")

        session: Any = cls.__new__(cls)
        session.n_workers = 2
        session._shutting_down = False
        if cls is MpiPoolSession:
            session._wait_shutdown = False
            session._pool_dead = False
            session.mpi_pool = _FailingPool()
        else:
            session.owns_mpi_pool = True
            session._rank0_dispatcher = _Rank0Dispatcher()
            session._rank0_dispatcher.executor = Mock()
            session.mpi_pool = _FailingPool()

        owner_err: list[BaseException] = []
        waiter_err: list[BaseException] = []
        wait_observed = threading.Event()
        real_done = session._get_shutdown_done()

        class _ObservedDone:
            def wait(self, timeout=None):
                wait_observed.set()
                return real_done.wait(timeout=timeout)

            def set(self):
                return real_done.set()

            def is_set(self):
                return real_done.is_set()

        session._shutdown_done = _ObservedDone()

        def _owner():
            try:
                session.shutdown(wait=True)
            except BaseException as exc:
                owner_err.append(exc)

        def _waiter():
            try:
                session.shutdown(wait=True)
            except BaseException as exc:
                waiter_err.append(exc)

        t1 = threading.Thread(target=_owner, daemon=True)
        t1.start()
        assert entered.wait(3)

        t2 = threading.Thread(target=_waiter, daemon=True)
        t2.start()
        assert wait_observed.wait(3)

        release.set()
        t1.join(timeout=3)
        t2.join(timeout=3)
        assert len(owner_err) == 1 and "pool teardown boom" in str(owner_err[0])
        assert len(waiter_err) == 1 and "pool teardown boom" in str(waiter_err[0])

        # Subsequent shutdown_abort() must re-raise AND disarm its watchdog without calling abort().
        abort_called = threading.Event()
        session.abort = abort_called.set
        with pytest.raises(RuntimeError, match="pool teardown boom"):
            session.shutdown_abort(grace=0.1)
        assert not abort_called.wait(0.25)


@pytest.mark.parametrize("upgrade", [False, True])
def test_mpi_comm_fatal_rank_wakes_pool_owner(
    monkeypatch: pytest.MonkeyPatch, upgrade: bool
) -> None:
    """A borrowed session can lose rank zero while the owner waits for another rank."""
    from tensorrt_llm.executor.mpi_session import MpiCommSession, _Rank0Dispatcher

    dispatcher = _Rank0Dispatcher()
    leader, peer = Future(), Future()
    monkeypatch.setattr(dispatcher.executor, "submit", Mock(return_value=leader))
    pool = Mock()
    pool.submit.return_value = peer
    release = threading.Event()
    pool.shutdown.side_effect = lambda wait: wait and release.wait(5)
    owner = MpiCommSession.__new__(MpiCommSession)
    borrower = MpiCommSession.__new__(MpiCommSession)
    for session in (owner, borrower):
        session._rank0_dispatcher = dispatcher
        session.mpi_pool = pool
        session.n_workers = 2
        session.owns_mpi_pool = session is owner
    owner.comm = Mock()
    borrower.submit(abs, -1)
    if upgrade:
        owner.shutdown(wait=False)

    waiting = threading.Event()
    cond = owner._get_abandon_cond()
    wait = cond.wait

    def observe_wait(*args, **kwargs):
        waiting.set()
        return wait(*args, **kwargs)

    monkeypatch.setattr(cond, "wait", observe_wait)
    returned = threading.Event()

    def close() -> None:
        owner.shutdown_abort(grace=5)
        returned.set()

    closer = threading.Thread(target=close, daemon=True)
    try:
        closer.start()
        assert waiting.wait(3)
        leader.set_exception(SystemExit(1))
        assert returned.wait(2) and not peer.done()
        assert owner._shutdown_done.is_set() and owner._shutdown_wait_done.is_set()
        owner.comm.Abort.assert_not_called()
    finally:
        release.set()
        peer.set_result(None)
        closer.join(3)
        borrower.shutdown(wait=False)


def test_mpi_comm_abandon_wakes_in_flight_rank0_wait_without_abort():
    """abandon() called while shutdown_abort() is waiting on pending rank-0 futures must wake it cleanly."""
    from tensorrt_llm.executor.mpi_session import MpiCommSession, _Rank0Dispatcher

    pending_rank0: Future = Future()
    comm_session = MpiCommSession.__new__(MpiCommSession)
    comm_session.n_workers = 2
    comm_session.owns_mpi_pool = False
    comm_session._shutting_down = False
    comm_session._abandoned = False
    comm_session._rank_futures = {pending_rank0}
    comm_session._rank0_dispatcher = _Rank0Dispatcher()
    comm_session._rank0_dispatcher.executor = Mock()
    comm_session.mpi_pool = Mock()
    abort_called = threading.Event()
    comm_session.abort = abort_called.set

    # Phase 1: non-blocking shutdown leaves pending_rank0 recorded for wait upgrade.
    comm_session.shutdown(wait=False)

    # Phase 2: shutdown_abort() becomes wait-owner and blocks on pending_rank0.
    wait_entered = threading.Event()
    shutdown_returned = threading.Event()
    watchdog_entered = threading.Event()
    release_watchdog = threading.Event()
    watchdog_done = threading.Event()
    orig_wait = comm_session._wait_rank_futures
    orig_shutdown = comm_session.shutdown
    orig_abort_on_timeout = comm_session._abort_on_timeout

    def _observed_wait(futs):
        wait_entered.set()
        return orig_wait(futs)

    def _observed_shutdown(wait=True):
        try:
            return orig_shutdown(wait=wait)
        finally:
            if threading.current_thread() is t:
                shutdown_returned.set()

    def _gated_abort_on_timeout(fut, timeout, reason=None):
        watchdog_entered.set()
        assert release_watchdog.wait(5)
        try:
            return orig_abort_on_timeout(fut, 0.0, reason)
        finally:
            watchdog_done.set()

    comm_session._wait_rank_futures = _observed_wait
    comm_session.shutdown = _observed_shutdown
    comm_session._abort_on_timeout = _gated_abort_on_timeout
    sd_done = threading.Event()
    t = threading.Thread(
        target=lambda: (comm_session.shutdown_abort(grace=5.0), sd_done.set()), daemon=True
    )
    try:
        t.start()
        assert wait_entered.wait(3)
        assert watchdog_entered.wait(3)
        assert not shutdown_returned.is_set()

        # Phase 3: concurrent abandon() must wake the blocked wait-owner before watchdog fires.
        comm_session.abandon()
        assert shutdown_returned.wait(3)
        assert not pending_rank0.done()
        release_watchdog.set()
        assert watchdog_done.wait(3)
        assert sd_done.wait(3)
        t.join(timeout=3)
        assert not t.is_alive()
        assert not abort_called.is_set()
    finally:
        release_watchdog.set()
        if not pending_rank0.done():
            pending_rank0.set_result(None)
        t.join(timeout=3)
        comm_session._wait_rank_futures = orig_wait
        comm_session.shutdown = orig_shutdown
        comm_session._abort_on_timeout = orig_abort_on_timeout


@pytest.mark.parametrize("session_cls_name", ["MpiPoolSession", "MpiCommSession"])
def test_mpi_sessions_abandon_during_join_deregisters_saved_manager_thread(
    monkeypatch, session_cls_name
):
    """abandon() during a wedged join must wake shutdown_abort() cleanly and deregister the saved manager thread."""
    import sys

    from tensorrt_llm.executor.mpi_session import MpiCommSession, MpiPoolSession, _Rank0Dispatcher

    cls = MpiPoolSession if session_cls_name == "MpiPoolSession" else MpiCommSession
    fake_reg: dict[object, int] = {}
    monkeypatch.setitem(
        sys.modules, "mpi4py.futures._lib", SimpleNamespace(THREADS_QUEUES=fake_reg)
    )
    join_entered = threading.Event()
    join_release = threading.Event()
    join_exited = threading.Event()
    join_timed_out = threading.Event()
    shutdown_returned = threading.Event()
    watchdog_entered = threading.Event()
    release_watchdog = threading.Event()
    watchdog_done = threading.Event()
    fake_thread = object()
    fake_reg[fake_thread] = 1

    class _WedgedClearingJoinPool:
        def __init__(self):
            self._pool = SimpleNamespace(thread=fake_thread)

        def shutdown(self, wait=True):
            if not wait:
                return
            # Match mpi4py: clear self._pool BEFORE blocking in pool.join().
            self._pool = None
            join_entered.set()
            try:
                if not join_release.wait(10):
                    join_timed_out.set()
            finally:
                join_exited.set()

    session: Any = cls.__new__(cls)
    session.n_workers = 2
    session._shutting_down = False
    abort_called = threading.Event()
    session.abort = abort_called.set
    orig_abort_on_timeout = session._abort_on_timeout

    def _gated_abort_on_timeout(fut, timeout, reason=None):
        watchdog_entered.set()
        assert release_watchdog.wait(5)
        try:
            return orig_abort_on_timeout(fut, 0.0, reason)
        finally:
            watchdog_done.set()

    session._abort_on_timeout = _gated_abort_on_timeout
    if cls is MpiPoolSession:
        session._wait_shutdown = False
        session._pool_dead = False
        session.mpi_pool = _WedgedClearingJoinPool()
    else:
        session.owns_mpi_pool = True
        session._abandoned = False
        session._rank0_dispatcher = _Rank0Dispatcher()
        session._rank0_dispatcher.executor = Mock()
        session.mpi_pool = _WedgedClearingJoinPool()

    session.shutdown(wait=False)
    orig_shutdown = session.shutdown

    def _observed_shutdown(wait=True):
        try:
            return orig_shutdown(wait=wait)
        finally:
            if threading.current_thread() is t:
                shutdown_returned.set()

    session.shutdown = _observed_shutdown
    t = threading.Thread(target=lambda: session.shutdown_abort(grace=5.0), daemon=True)
    try:
        t.start()
        assert join_entered.wait(3)
        assert watchdog_entered.wait(3)
        shutdown_pool: Any = session._shutdown_pool
        assert shutdown_pool._pool is None

        # abandon() while pool.join() is STILL wedged (join_release NOT set) must
        # wake shutdown_abort() immediately, deregister fake_thread, and never call abort().
        session.abandon()
        assert shutdown_returned.wait(3)
        assert not join_exited.is_set()
        assert fake_thread not in fake_reg
        release_watchdog.set()
        assert watchdog_done.wait(3)
        t.join(timeout=3)
        assert not t.is_alive()
        assert not abort_called.is_set()
        join_release.set()
        assert join_exited.wait(3)
        assert not join_timed_out.is_set()
    finally:
        release_watchdog.set()
        join_release.set()
        t.join(timeout=3)
        session.shutdown = orig_shutdown
        session._abort_on_timeout = orig_abort_on_timeout


@pytest.mark.parametrize("trigger", ["abandon", "future_done"])
def test_mpi_session_watchdog_rechecks_abandon_and_done_before_abort(monkeypatch, trigger):
    """If abandon() or fut completion races with watchdog timeout logging, abort() must not fire."""
    from tensorrt_llm.executor import mpi_session as mpi_session_mod
    from tensorrt_llm.executor.mpi_session import MpiCommSession

    entered_log = threading.Event()
    release_log = threading.Event()
    abort_called = threading.Event()

    def _pausing_critical(*args, **kwargs):
        entered_log.set()
        assert release_log.wait(5)

    monkeypatch.setattr(mpi_session_mod.logger, "critical", _pausing_critical)

    session = MpiCommSession.__new__(MpiCommSession)
    session.n_workers = 2
    session.owns_mpi_pool = False
    session._shutting_down = False
    session._abandoned = False
    session._rank0_dispatcher = None
    session.mpi_pool = None
    session.abort = abort_called.set

    fut: Future = Future()
    killer = threading.Thread(target=session._abort_on_timeout, args=(fut, 0.02), daemon=True)
    killer.start()
    try:
        assert entered_log.wait(3)
        if trigger == "abandon":
            session.abandon()
        else:
            fut.set_result(None)
        release_log.set()
        killer.join(timeout=3)
        assert not killer.is_alive()
        assert not abort_called.is_set()
    finally:
        release_log.set()
        if not fut.done():
            fut.set_result(None)
        killer.join(timeout=3)


def test_mpi_shutdown_watchdog_retires_session_without_aborting_driver():
    from tensorrt_llm.executor.mpi_session import MpiCommSession, MpiPoolSession

    for cls in (MpiPoolSession, MpiCommSession):
        session = cls.__new__(cls)
        session.comm = Mock()
        session.mpi_pool = None
        session.n_workers = 1
        if isinstance(session, MpiCommSession):
            session.owns_mpi_pool = False
            session._rank0_dispatcher = None
        session._abort_on_timeout(Future(), 0)
        assert session._is_abandoned()
        session.comm.Abort.assert_not_called()


def test_mpi_sessions_abandon_serializes_with_watchdog_abort_lock():
    """release_exit_joins() must serialize with _abort_lock so abandon() never finishes before an in-flight abort()."""
    from tensorrt_llm.executor.mpi_session import MpiCommSession, MpiPoolSession

    for cls in (MpiPoolSession, MpiCommSession):
        abort_entered = threading.Event()
        abort_release = threading.Event()
        abandon_contended = threading.Event()
        abandon_done = threading.Event()
        real_abort_lock = threading.Lock()

        class _ObservedAbortLock:
            def __enter__(self):
                if not real_abort_lock.acquire(blocking=False):
                    abandon_contended.set()
                    real_abort_lock.acquire()
                return self

            def __exit__(self, exc_type, exc, tb):
                real_abort_lock.release()
                return False

        session: Any = cls.__new__(cls)
        session.n_workers = 2
        session._shutting_down = False
        session._abort_lock = _ObservedAbortLock()
        if cls is MpiPoolSession:
            session._wait_shutdown = False
            session._pool_dead = False
            session.mpi_pool = None
        else:
            session.owns_mpi_pool = False
            session._abandoned = False
            session._rank0_dispatcher = None
            session.mpi_pool = None

        def _blocking_abort():
            abort_entered.set()
            assert abort_release.wait(5)

        session._on_shutdown_timeout = _blocking_abort
        fut: Future = Future()
        killer = threading.Thread(target=session._abort_on_timeout, args=(fut, 0.01), daemon=True)
        t_ab: threading.Thread | None = None
        try:
            killer.start()
            assert abort_entered.wait(3)

            # While killer holds _abort_lock inside abort(), abandon() must block until abort completes.
            t_ab = threading.Thread(
                target=lambda: (session.abandon(), abandon_done.set()), daemon=True
            )
            t_ab.start()
            assert abandon_contended.wait(3)
            assert not abandon_done.is_set()

            abort_release.set()
            killer.join(timeout=3)
            assert abandon_done.wait(3)
            t_ab.join(timeout=3)
        finally:
            abort_release.set()
            killer.join(timeout=3)
            if t_ab is not None and t_ab.ident is not None:
                t_ab.join(timeout=3)


def test_mpi_sessions_nonblocking_shutdown_error_gc_produces_no_unraisable():
    """Failed shutdown(wait=False) followed by GC must not emit unraisable exceptions from __del__."""
    import gc
    import sys

    from tensorrt_llm.executor.mpi_session import MpiCommSession, MpiPoolSession, _Rank0Dispatcher

    unraisable: list[object] = []
    orig_hook = sys.unraisablehook
    sys.unraisablehook = unraisable.append
    try:
        for cls in (MpiPoolSession, MpiCommSession):

            class _FailingNonBlockingPool:
                def shutdown(self, wait=True):
                    raise RuntimeError("nonblocking teardown boom")

            session: Any = cls.__new__(cls)
            session.n_workers = 2
            session._shutting_down = False
            if cls is MpiPoolSession:
                session._wait_shutdown = False
                session._pool_dead = False
                session.mpi_pool = _FailingNonBlockingPool()
            else:
                session.owns_mpi_pool = True
                session._abandoned = False
                session._rank0_dispatcher = _Rank0Dispatcher()
                session._rank0_dispatcher.executor = Mock()
                session.mpi_pool = _FailingNonBlockingPool()

            with pytest.raises(RuntimeError, match="nonblocking teardown boom"):
                session.shutdown(wait=False)
            del session
            gc.collect()
    finally:
        sys.unraisablehook = orig_hook
    assert not unraisable


def test_supervised_late_mpi_submit_attaches_deferred_shm_sweep(session, monkeypatch):
    """Futures published after _sweep_after_exit sees an empty snapshot must still defer SHM sweep."""
    swept_req: list[str] = []
    swept_resp: list[str] = []
    both_swept = threading.Event()

    def record_req(token: str) -> None:
        swept_req.append(token)
        if swept_req and swept_resp:
            both_swept.set()

    def record_resp(token: str) -> None:
        swept_resp.append(token)
        if swept_req and swept_resp:
            both_swept.set()

    monkeypatch.setattr(controller_mod, "sweep_shm_token", record_req)
    monkeypatch.setattr(controller_mod, "sweep_worker_response_shm", record_resp)

    submit_entered = threading.Event()
    release_submit = threading.Event()
    late_future: Future = Future()

    def slow_submit(*args, **kwargs):
        submit_entered.set()
        assert release_submit.wait(5)
        return [late_future]

    session.submit = Mock(side_effect=slow_submit)
    session.shutdown_abort = Mock()

    ctrl = EngineController(mpi_session=session, shutdown_timeout_s=0.05)
    ctrl.response_shm_token = "resp_late_test"

    start_errors: Queue = Queue()

    def run_start():
        try:
            ctrl.start()
        except BaseException as exc:  # noqa: BLE001
            start_errors.put(exc)

    t_start = threading.Thread(target=run_start, daemon=True)
    t_start.start()
    assert submit_entered.wait(3)

    # Shutdown while session.submit() is still blocked so _sweep_after_exit sees
    # empty self.mpi_futures and registers _deferred_shm_attach.
    ctrl.shutdown()
    t_start.join(timeout=3)
    assert not t_start.is_alive()
    assert swept_req == []
    assert swept_resp == []

    # Release submit: late_future is published while still pending, so sweep stays deferred.
    release_submit.set()
    assert ctrl._submit_thread is not None
    ctrl._submit_thread.join(timeout=3)
    assert not ctrl._submit_thread.is_alive()
    assert swept_req == []
    assert swept_resp == []

    # Completing the late future triggers both request and response SHM sweeps.
    late_future.set_result(None)
    assert both_swept.wait(3)
    assert swept_req == [ctrl._request_shm_token]
    assert swept_resp == ["resp_late_test"]


def test_supervised_openai_server_get_server_info_succeeds_without_disagg():
    """OpenAIServer.get_server_info must succeed on non-disagg supervised frontends and still fail on disagg."""
    import asyncio
    import json
    from unittest.mock import AsyncMock

    from tensorrt_llm.serve.openai_server import OpenAIServer

    class _SupervisedGenerator:
        def __init__(self, *, with_disagg: bool):
            self.args = SimpleNamespace(
                max_batch_size=8,
                cache_transceiver_config=SimpleNamespace(backend="NIXL", kv_transfer_timeout_ms=100)
                if with_disagg
                else None,
                kv_cache_config=None,
            )

        @property
        def disaggregated_params(self):
            raise NotImplementedError(
                "get_disaggregated_params is not supported on supervised frontends"
            )

        @property
        def startup_metrics(self):
            raise NotImplementedError(
                "get_startup_metrics is not supported on supervised frontends"
            )

    class _FakeOpenAIServer(OpenAIServer):
        def __init__(self, *, with_disagg: bool):
            self.generator = _SupervisedGenerator(with_disagg=with_disagg)
            self._render_fingerprint = "fp-test"
            self._is_external_grpc_engine = lambda: False
            self._live_tokens_per_block = AsyncMock(return_value=None)

    non_disagg = _FakeOpenAIServer(with_disagg=False)
    resp = asyncio.run(non_disagg.get_server_info())
    assert resp.status_code == 200
    payload = json.loads(bytes(resp.body).decode("utf-8"))
    assert payload["disaggregated_params"] == {}
    assert payload["startup_metrics"] == {}
    assert payload["max_batch_size"] == 8

    disagg = _FakeOpenAIServer(with_disagg=True)
    with pytest.raises(NotImplementedError, match="supervised"):
        asyncio.run(disagg.get_server_info())


def test_mpi_sessions_abandon_before_join_still_stops_owned_resources():
    """Abandoning before _run_interruptible_join must still issue shutdown(wait=False) on owned resources."""
    from tensorrt_llm.executor.mpi_session import MpiCommSession, MpiPoolSession, _Rank0Dispatcher

    class _RecordingExecutor:
        def __init__(self):
            self.calls: list[bool] = []

        def shutdown(self, wait=True):
            self.calls.append(bool(wait))

    # 1. MpiPoolSession: abandon fires right before _run_interruptible_join.
    pool_exec = _RecordingExecutor()
    pool_session: Any = MpiPoolSession.__new__(MpiPoolSession)
    pool_session.n_workers = 2
    pool_session._wait_shutdown = False
    pool_session._pool_dead = False
    pool_session._shutting_down = False
    pool_session.mpi_pool = pool_exec
    orig_pool_join = pool_session._run_interruptible_join
    abandon_injected = threading.Event()

    def _pool_join_after_abandon(fn):
        pool_session.abandon()
        abandon_injected.set()
        return orig_pool_join(fn)

    pool_session._run_interruptible_join = _pool_join_after_abandon
    pool_session.shutdown(wait=True)
    assert abandon_injected.is_set()
    assert pool_exec.calls == [False]

    # 2. MpiCommSession (owned pool & dispatcher): both receive shutdown(wait=False), no blocking join.
    comm_pool = _RecordingExecutor()
    disp_exec = _RecordingExecutor()
    comm_owned: Any = MpiCommSession.__new__(MpiCommSession)
    comm_owned.n_workers = 2
    comm_owned.owns_mpi_pool = True
    comm_owned._shutting_down = False
    comm_owned._abandoned = False
    comm_owned._rank0_dispatcher = _Rank0Dispatcher()
    comm_owned._rank0_dispatcher.executor = disp_exec
    comm_owned.mpi_pool = comm_pool
    orig_comm_join = comm_owned._run_interruptible_join

    def _comm_join_after_abandon(fn):
        comm_owned.abandon()
        return orig_comm_join(fn)

    comm_owned._run_interruptible_join = _comm_join_after_abandon
    comm_owned.shutdown(wait=True)
    assert comm_pool.calls == [False]
    assert disp_exec.calls == [False]

    # 3. MpiCommSession (shared pool & dispatcher): neither shared resource is shut down.
    shared_pool = _RecordingExecutor()
    shared_disp_exec = _RecordingExecutor()
    comm_shared: Any = MpiCommSession.__new__(MpiCommSession)
    comm_shared.n_workers = 2
    comm_shared.owns_mpi_pool = False
    comm_shared._shutting_down = False
    comm_shared._abandoned = False
    comm_shared._rank0_dispatcher = _Rank0Dispatcher()
    comm_shared._rank0_dispatcher.executor = shared_disp_exec
    comm_shared.mpi_pool = shared_pool
    comm_shared.abandon()
    comm_shared.shutdown(wait=True)
    assert shared_pool.calls == []
    assert shared_disp_exec.calls == []


@pytest.mark.parametrize("owns_mpi_pool", [True, False])
def test_mpi_comm_abandon_unblocks_interpreter_exit_with_wedged_rank0_worker(owns_mpi_pool):
    """Blocked _Rank0Dispatcher worker and registered MPI pool manager must not hang exit after abandon()."""
    import subprocess
    import sys

    from tensorrt_llm.executor import mpi_session as mpi_session_mod

    mpi_session_path = str(Path(mpi_session_mod.__file__).resolve())
    executor_dir = str(Path(mpi_session_path).parent)
    pkg_root = str(Path(executor_dir).parent)

    script = f"""
import atexit
import importlib.util
import logging
import sys
import threading
import types
from types import SimpleNamespace

# Load the real mpi_session.py without importing torch/tensorrt/mpi4py so the
# subprocess tests interpreter shutdown deterministically instead of racing
# heavy package imports against the subprocess timeout.
def _pkg(name, path):
    m = types.ModuleType(name)
    m.__path__ = [path]
    sys.modules[name] = m
    return m

_pkg("tensorrt_llm", {pkg_root!r})
_pkg("tensorrt_llm.executor", {executor_dir!r})
_pkg("tensorrt_llm.bindings", {pkg_root!r})
_pkg("tensorrt_llm.llmapi", {pkg_root!r})

bootstrap = types.ModuleType("tensorrt_llm._bootstrap")
bootstrap._UNIFIED_CACHE_ENV_VARS = ()
bootstrap._clear_inherited_flashinfer_ccache = lambda *a, **k: None
sys.modules["tensorrt_llm._bootstrap"] = bootstrap

build_info = types.ModuleType("tensorrt_llm.bindings.BuildInfo")
build_info.ENABLE_MULTI_DEVICE = False
sys.modules["tensorrt_llm.bindings.BuildInfo"] = build_info

logger_mod = types.ModuleType("tensorrt_llm.logger")
logger_mod.logger = logging.getLogger("test_mpi_session_exit")
sys.modules["tensorrt_llm.logger"] = logger_mod

utils_mod = types.ModuleType("tensorrt_llm._utils")
utils_mod.global_mpi_rank = lambda: 0
utils_mod.mpi_rank = lambda: 0
sys.modules["tensorrt_llm._utils"] = utils_mod

llmapi_utils = types.ModuleType("tensorrt_llm.llmapi.utils")
llmapi_utils.logger_debug = lambda *a, **k: None
llmapi_utils.print_colored = lambda *a, **k: None
sys.modules["tensorrt_llm.llmapi.utils"] = llmapi_utils

if importlib.util.find_spec("zmq") is None:
    sys.modules["zmq"] = types.ModuleType("zmq")

spec = importlib.util.spec_from_file_location(
    "tensorrt_llm.executor.mpi_session", {mpi_session_path!r}
)
assert spec is not None and spec.loader is not None
mpi_session = importlib.util.module_from_spec(spec)
sys.modules["tensorrt_llm.executor.mpi_session"] = mpi_session
spec.loader.exec_module(mpi_session)
MpiCommSession = mpi_session.MpiCommSession
_Rank0Dispatcher = mpi_session._Rank0Dispatcher

started = threading.Event()
mgr_started = threading.Event()
never_set = threading.Event()

# Register a real wedged daemon pool manager thread in mpi4py's exit registry
# with an atexit handler mirroring mpi4py.futures._core._python_exit (works across Python 3.12-3.14+).
threads_queues = {{}}
sys.modules["mpi4py.futures._core"] = SimpleNamespace(THREADS_QUEUES=threads_queues)

def _wedged_pool_manager():
    mgr_started.set()
    never_set.wait()

mgr_thread = threading.Thread(target=_wedged_pool_manager, daemon=True)
threads_queues[mgr_thread] = object()
mgr_thread.start()
assert mgr_started.wait(5), "pool manager thread did not start"

def _fake_mpi4py_exit():
    for th in list(threads_queues):
        th.join()

atexit.register(_fake_mpi4py_exit)

class _RecordingSharedPool:
    def __init__(self, thread):
        self._pool = SimpleNamespace(thread=thread)
        self.shutdown_calls = []

    def shutdown(self, wait=True):
        self.shutdown_calls.append(wait)

pool = _RecordingSharedPool(mgr_thread)
dispatcher = _Rank0Dispatcher()
session = MpiCommSession.__new__(MpiCommSession)
session.n_workers = 2
session.owns_mpi_pool = {owns_mpi_pool!r}
session._shutting_down = False
session._abandoned = False
session._rank0_dispatcher = dispatcher
session.mpi_pool = pool

def _wedged_rank0():
    started.set()
    never_set.wait()

fut = dispatcher.executor.submit(_wedged_rank0)
session._rank_futures = {{fut}}
assert started.wait(5), "rank0 worker did not start"

session.abandon()
session.shutdown(wait=True)
assert mgr_thread not in threads_queues, "dead communicator pool manager remained registered for exit"
if {owns_mpi_pool!r}:
    assert pool.shutdown_calls == [False], f"owned pool must receive wait=False: {{pool.shutdown_calls}}"
else:
    assert pool.shutdown_calls == [], f"shared pool must stay open: {{pool.shutdown_calls}}"
    assert not getattr(dispatcher.executor, "_shutdown", False), "shared dispatcher must stay open"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}"


@pytest.mark.parametrize("owns_mpi_pool", [True, False])
def test_mpi_comm_release_exit_joins_during_first_submit_deregisters_late_threads(
    monkeypatch, owns_mpi_pool
):
    """release_exit_joins() racing with the first submit() must deregister lazily spawned worker threads."""
    import sys
    from concurrent.futures import ThreadPoolExecutor

    from tensorrt_llm.executor import mpi_session as mpi_session_mod
    from tensorrt_llm.executor.mpi_session import MpiCommSession

    fake_reg: dict[object, int] = {}
    monkeypatch.setitem(
        sys.modules, "mpi4py.futures._lib", SimpleNamespace(THREADS_QUEUES=fake_reg)
    )
    monkeypatch.setattr(
        mpi_session_mod, "_run_on_each_rank", lambda task, args, kwargs: task(*args, **kwargs)
    )

    pool_submit_entered = threading.Event()
    release_pool_submit = threading.Event()
    rank0_started = threading.Event()
    rank0_release = threading.Event()
    fake_pool_thread = object()

    class _LazyThreadPool:
        def __init__(self):
            self._pool = None

        def submit(self, fn, *args, **kwargs):
            pool_submit_entered.set()
            assert release_pool_submit.wait(5)
            # Lazily create manager thread AFTER release_exit_joins() already ran.
            self._pool = SimpleNamespace(thread=fake_pool_thread)
            fake_reg[fake_pool_thread] = 1
            f: Future = Future()
            f.set_result(None)
            return f

        def shutdown(self, wait: bool = True) -> None:
            pass

    tpe = ThreadPoolExecutor(max_workers=1)
    session: Any = MpiCommSession.__new__(MpiCommSession)
    session.n_workers = 2
    session.owns_mpi_pool = owns_mpi_pool
    session._shutting_down = False
    session._abandoned = False
    session._rank0_dispatcher = mpi_session_mod._Rank0Dispatcher()
    session._rank0_dispatcher.executor = tpe
    session.mpi_pool = _LazyThreadPool()

    def _blocking_rank0():
        rank0_started.set()
        rank0_release.wait(5)

    submit_done = threading.Event()
    t_sub = threading.Thread(
        target=lambda: (session.submit(_blocking_rank0), submit_done.set()), daemon=True
    )
    try:
        t_sub.start()
        assert pool_submit_entered.wait(3)
        # Non-owner calls release_exit_joins() BEFORE pool manager or rank-0 worker thread exists.
        session.release_exit_joins()
        release_pool_submit.set()
        assert submit_done.wait(3)
        assert rank0_started.wait(3)
        with pytest.raises(RuntimeError, match="already shut down"):
            session.submit(abs, -1)

        cft = sys.modules.get("concurrent.futures.thread")
        threads_queues = getattr(cft, "_threads_queues", {})
        for th in list(tpe._threads):
            assert th not in threads_queues
        assert fake_pool_thread not in fake_reg
    finally:
        release_pool_submit.set()
        rank0_release.set()
        t_sub.join(timeout=3)
        tpe.shutdown(wait=True)


def test_rank0_executor_releases_result_and_recovers_from_start_failure(monkeypatch):
    """_Rank0Executor must not retain task results while idle and must recover if Thread.start() fails."""
    import gc
    import weakref

    from tensorrt_llm.executor.mpi_session import _Rank0Executor

    # 1. Idle worker thread must not hold strong reference to the last returned result.
    class _Payload:
        pass

    executor = _Rank0Executor()
    try:
        fut = executor.submit(_Payload)
        ref = weakref.ref(fut.result(timeout=3))
        del fut
        # Without submitting any follow-up task, the idle worker must release the last result.
        deadline = time.monotonic() + 3.0
        while ref() is not None and time.monotonic() < deadline:
            gc.collect()
            time.sleep(0.005)
        assert ref() is None
    finally:
        executor.shutdown(wait=True)

    # 2. Failed Thread.start() must leave executor usable (no poison _thread) and shutdown-safe.
    orig_start = threading.Thread.start
    attempts = 0

    def _flaky_start(self):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise RuntimeError("transient thread start failure")
        return orig_start(self)

    monkeypatch.setattr(threading.Thread, "start", _flaky_start)
    # 2a. Failed start followed immediately by shutdown(wait=True) must not raise.
    failed_then_shutdown = _Rank0Executor()
    with pytest.raises(RuntimeError, match="transient thread start failure"):
        failed_then_shutdown.submit(lambda: 1)
    assert failed_then_shutdown._thread is None
    failed_then_shutdown.shutdown(wait=True)

    # 2b. Failed start followed by a retry submit must start the worker and run only the retry.
    executed: list[str] = []
    failing_exec = _Rank0Executor()
    try:
        with pytest.raises(RuntimeError, match="transient thread start failure"):
            failing_exec.submit(lambda: (executed.append("rejected"), 1)[1])
        assert failing_exec._thread is None
        assert (
            failing_exec.submit(lambda: (executed.append("retry"), 42)[1]).result(timeout=3) == 42
        )
        assert executed == ["retry"]
    finally:
        failing_exec.shutdown(wait=True)


def test_mpi_comm_submit_forwards_fn_kwarg_and_avoids_peer_desync_on_rank0_start_failure(
    monkeypatch,
):
    """Submit must forward keyword-only `fn` to rank 0 and never queue peer work if rank 0 fails to start."""
    from tensorrt_llm.executor import mpi_session as mpi_session_mod
    from tensorrt_llm.executor.mpi_session import MpiCommSession, _Rank0Dispatcher

    monkeypatch.setattr(
        mpi_session_mod, "_run_on_each_rank", lambda task, args, kwargs: task(*args, **kwargs)
    )

    peer_calls: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []

    class _FakePeerPool:
        # Match mpi4py 3.1.5 MPIPoolExecutor.submit(self, fn, *args, **kwargs) where
        # `fn` is NOT positional-only, so forwarding raw **kwargs with `fn=` would fail.
        def submit(self, fn, *args, **kwargs):
            peer_calls.append((fn, args, kwargs))
            f: Future = Future()
            f.set_result(fn(*args, **kwargs))
            return f

        def shutdown(self, wait: bool = True) -> None:
            pass

    # 1. Keyword-only `fn` reaches both rank 0 and peer tasks without TypeError,
    # and direct _Rank0Executor.submit(..., fn=...) also accepts `fn` as a keyword arg.
    def _kw_only_fn(*, fn: int) -> int:
        return fn * 10

    disp1 = _Rank0Dispatcher()
    session1: Any = MpiCommSession.__new__(MpiCommSession)
    session1.n_workers = 2
    session1.owns_mpi_pool = True
    session1._shutting_down = False
    session1._abandoned = False
    session1._rank0_dispatcher = disp1
    session1.mpi_pool = _FakePeerPool()
    try:
        results = session1.submit_sync(_kw_only_fn, fn=7)
        assert results == [70, 70]
        assert len(peer_calls) == 1
        assert disp1.executor.submit(_kw_only_fn, fn=7).result(timeout=3) == 70
    finally:
        session1.shutdown(wait=True)

    # 2. Failed rank-0 thread start must raise before queuing any peer copies so retry stays paired.
    peer_calls.clear()
    orig_start = threading.Thread.start
    unpublished = []

    def _fail_first_start(self):
        orig_start(self)
        if not unpublished:
            unpublished.append(self)
            raise KeyboardInterrupt("rank0 thread start failed")

    monkeypatch.setattr(threading.Thread, "start", _fail_first_start)

    disp2 = _Rank0Dispatcher()
    session2: Any = MpiCommSession.__new__(MpiCommSession)
    session2.n_workers = 2
    session2.owns_mpi_pool = True
    session2._shutting_down = False
    session2._abandoned = False
    session2._rank0_dispatcher = disp2
    session2.mpi_pool = _FakePeerPool()
    try:
        with pytest.raises(KeyboardInterrupt, match="rank0 thread start failed") as rejected:
            session2.submit(lambda tag: f"task-{tag}", "A")
        assert mpi_session_mod.is_pre_dispatch_failure(rejected.value)
        unpublished[0].join(timeout=2)
        assert not unpublished[0].is_alive()
        assert peer_calls == []
        assert disp2.executor._thread is None

        retry_results = session2.submit_sync(lambda tag: f"task-{tag}", "B")
        assert retry_results == ["task-B", "task-B"]
        assert len(peer_calls) == 1
        assert peer_calls[0][1][1] == ("B",)
        assert peer_calls[0][1][2] == {}
    finally:
        session2.shutdown(wait=True)


def test_get_info_tolerates_null_or_non_int_token_ids_and_stub_sampler(tmp_path: Path):
    worker = _Worker()
    worker._hf_model_dir = tmp_path
    (tmp_path / "config.json").write_text('{"bos_token_id":1,"pad_token_id":0,"eos_token_id":2}')
    (tmp_path / "generation_config.json").write_text(
        '{"bos_token_id":[1,2],"pad_token_id":null,"eos_token_id":2}'
    )
    (tmp_path / "tokenizer.json").write_bytes(b"{}")
    worker.llm_args.enable_chunked_prefill = True
    mode = SimpleNamespace(use_one_engine=lambda: True, is_sa=lambda: False)
    worker.llm_args.speculative_config = SimpleNamespace(spec_dec_mode=mode)
    worker.engine.sampler = object()
    server = ZmqControlServer(worker, "inproc://info-null", b"test")
    worker.supervised_config = True
    server.prepare_metadata()
    caps = server._get_info().capabilities
    assert caps.model.HasField("bos_token_id") and caps.model.bos_token_id == 1
    assert caps.model.HasField("pad_token_id") and caps.model.pad_token_id == 0
    assert caps.model.chunked_prefill
    assert caps.tokenizer.files_sha256
    assert list(caps.sampling.min_p.values) == [0]

    # Non-int/negative/out-of-range values across all sources must be ignored without aborting metadata.
    (tmp_path / "config.json").write_text(
        '{"bos_token_id":2147483648,"pad_token_id":true,"eos_token_id":2}'
    )
    (tmp_path / "generation_config.json").write_text('{"bos_token_id":"bad","pad_token_id":-1}')
    server.prepare_metadata()
    caps2 = server._get_info().capabilities
    assert not caps2.model.HasField("bos_token_id")
    assert not caps2.model.HasField("pad_token_id")
    assert caps2.model.chunked_prefill


def test_stop_workers_passes_bounded_positive_timeout_ms(session, monkeypatch):
    controller = EngineController(mpi_session=session, shutdown_timeout_s=2.0)
    seen_timeouts: list[int] = []

    def fake_send(_owner, *, strict=None, timeout_ms=500):
        assert strict is True
        seen_timeouts.append(timeout_ms)
        return True

    monkeypatch.setattr(controller_mod, "send_shutdown_sentinel", fake_send)
    monkeypatch.setattr(controller, "_wait_for_exit", Mock())
    controller._stop_workers(time.monotonic() + 5.0)
    controller._stop_workers(time.monotonic() + 0.12)
    controller._stop_workers(time.monotonic() - 1.0)
    assert seen_timeouts[0] == 500
    assert 0 < seen_timeouts[1] <= 120
    assert seen_timeouts[2] == 0


def test_attached_supervised_shutdown_abandons_deferred_result_queue():
    proxy: Any = GenerationExecutorFrontendProxy.__new__(GenerationExecutorFrontendProxy)
    proxy._is_supervised = True
    proxy.doing_shutdown = False
    proxy._fatal_error = None
    proxy._results = {}
    proxy._thinking_requests = {}
    proxy._thinking_lock = threading.Lock()
    proxy._admission_lock = threading.RLock()
    proxy._frontend_postproc_pool = None
    proxy._proto_admin_client = None
    proxy._proto_control_client = None
    proxy._dispatcher_exited = False
    proxy._result_queue_close_deferred = False
    proxy._request_sender = None
    proxy.request_queue = None
    proxy.rpc_client = None
    proxy._worker_process_monitor = None
    proxy._error_queue = None
    proxy._worker_confirmed_dead = False
    proxy._wait_inflight_submits = Mock()
    proxy._stop_dispatch_thread = Mock(return_value=False)
    proxy._close_request_sender = Mock()
    proxy._abandon_request_queue_if_sender_alive = Mock(return_value=False)
    proxy._check_supervised_engine_dead_marker = Mock()
    proxy._reset_proxy_wire_state = Mock()
    proxy.result_queue = SimpleNamespace(close=Mock(), abandon_on_del=Mock())

    proxy.shutdown()
    assert proxy._result_queue_close_deferred is True
    proxy.result_queue.close.assert_not_called()
    proxy.result_queue.abandon_on_del.assert_called_once()


def test_supervised_worker_exit_and_live_lanes_teardown(session, monkeypatch):
    # 1. Queue-close failure after owner shutdown still delivers the owner shutdown ACK first.
    real_ipc_queue = worker_mod.IpcQueue
    real_send_sentinel = worker_bridge.send_shutdown_sentinel
    events: list[str] = []
    ack_results: list[bool] = []

    def _recording_send_sentinel(queue_obj, sub_tag=0, **kwargs):
        res = real_send_sentinel(queue_obj, sub_tag=sub_tag, **kwargs)
        if sub_tag == 1:
            events.append("ack")
            ack_results.append(res)
        return res

    def _failing_request_close_queue(*args, **kwargs):
        q = real_ipc_queue(*args, **kwargs)
        if kwargs.get("name") == "worker_request_queue":
            real_close = q.close

            def _close_and_fail():
                q.close = real_close
                events.append("request_close")
                real_close()
                raise RuntimeError("request_queue close failed")

            q.close = _close_and_fail
        return q

    monkeypatch.setattr(worker_bridge, "send_shutdown_sentinel", _recording_send_sentinel)
    monkeypatch.setattr(worker_mod, "IpcQueue", _failing_request_close_queue)
    controller = EngineController(mpi_session=session, shutdown_timeout_s=2.0)
    worker = _Worker()
    controller.start(worker_cls=Mock(return_value=worker))
    controller.shutdown()
    assert events == ["ack", "request_close"]
    assert ack_results == [True]

    # 2. WorkerExit before notify_proxy_threads_to_quit with a dead await_response_thread
    # computes publisher_stopped=True, closes lanes, and skips ROUTER ACK when no owner connected.
    monkeypatch.setattr(worker_bridge, "send_shutdown_sentinel", real_send_sentinel)
    monkeypatch.setattr(worker_mod, "IpcQueue", real_ipc_queue)

    class _SuppressWorkerExit(_Worker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.await_response_thread = SimpleNamespace(is_alive=lambda: False)

        def __exit__(self, exc_type, exc_val, exc_tb):
            return exc_type is worker_mod.GenerationExecutorWorker.WorkerExit

        def abort_request(self, handle):
            raise worker_mod.GenerationExecutorWorker.WorkerExit()

    controller_we = EngineController(mpi_session=session, shutdown_timeout_s=2.0)
    worker_we = _SuppressWorkerExit()
    controller_we.start(worker_cls=Mock(return_value=worker_we))
    req_q = IpcQueue(
        (controller_we.config.request_addr, controller_we.config.hmac_key),
        is_server=False,
        socket_type=zmq.PUSH,
    )
    try:
        worker_bridge.send_raw_proto(req_q, ChannelTag.CLIENT_MESSAGE, 0, encode_cancel_batch([99]))
        # Worker must exit cleanly without ValueError("ROUTER socket requires identity").
        assert controller_we.mpi_futures[0].result(timeout=5) is None
        assert all(lane.queue.socket is None for lane in worker_we.frontend_result_queues)
    finally:
        req_q.close()
        controller_we.shutdown()

    # 3. Live publisher timeout abandons result lanes on GC instead of leaving them to __del__.
    controller2 = EngineController(mpi_session=session, shutdown_timeout_s=2.0)
    worker2 = _Worker()
    live_thread = Mock()
    live_thread.is_alive.return_value = True
    worker2.await_response_thread = live_thread
    controller2.start(worker_cls=Mock(return_value=worker2))
    controller2.shutdown()
    assert not controller2._owner_ack_received
    assert all(getattr(lane, "_skip_del_close", False) for lane in worker2.frontend_result_queues)
    for lane in worker2.frontend_result_queues:
        lane.close()
    worker_bridge.reset_worker_wire_state()


@pytest.mark.parametrize("outcome", ["healthy", "death", "closed", "poll_error", "busy"])
def test_mpi_remote_shutdown_checks_socket_after_ack(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    import weakref

    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient, RemoteWorkerDeath

    class StartupArgs:
        pass

    remote = object.__new__(RemoteMpiCommSessionClient)
    remote.addr = "unused"
    remote._is_shutdown = False
    remote._io_lock = threading.Lock()
    remote._pending_responses = []
    remote.queue = Mock()
    remote.queue.socket.closed = False
    remote.queue._prepare_data = lambda _: b"task"
    controller = EngineController(
        mpi_session=remote, shutdown_timeout_s=0.2 if outcome == "busy" else 2
    )
    owner = Mock(hmac_key=controller.config.owner_hmac_key)
    owner.get.return_value = SimpleNamespace(
        data=pack_raw_frame(ChannelTag.SHUTDOWN_SENTINEL, 1, b"", owner.hmac_key)
    )
    monkeypatch.setattr(controller_mod, "IpcQueue", Mock(side_effect=[Mock(), owner]))
    monkeypatch.setattr(controller_mod, "send_shutdown_sentinel", Mock(return_value=True))
    monkeypatch.setattr(controller, "_wait_ready", Mock())
    monkeypatch.setattr(controller, "_notify_frontends_worker_death", Mock())
    polled = threading.Event()
    replies: list[object] = [[42]]
    if outcome == "death":
        replies.append(RemoteWorkerDeath("RuntimeError", "late rank failure"))

    def poll(timeout: float) -> bool:
        assert threading.current_thread() is controller._submit_thread
        if not controller._owner_ack_received:
            polled.set()
            # This poll missed the frame that became readable with the ACK.
            if outcome != "busy":
                assert controller._remote_stop.wait(5)
            return False
        if outcome == "poll_error":
            raise zmq.ZMQError("cannot poll")
        return bool(replies)

    remote.queue.poll.side_effect = poll
    remote.queue.get.side_effect = lambda **kwargs: replies.pop(0)
    args = StartupArgs()
    ref = weakref.ref(args)
    controller.start(llm_args=args)
    try:
        del args
        if outcome == "busy":
            with remote._io_lock:
                controller.shutdown()
        else:
            assert polled.wait(5)
            if outcome == "healthy":
                assert ref() is None
            if outcome == "closed":
                remote.queue.socket = None
            controller.shutdown()
    finally:
        controller.shutdown()
        controller._submit_thread.join(2)
    assert not controller._submit_thread.is_alive()
    assert controller._owner_ack_received
    if outcome in ("healthy", "death"):
        assert remote.poll() == [42]
    if outcome == "healthy":
        assert controller.failure is None
        assert not remote._is_abandoned()
    else:
        assert remote._is_abandoned()
        if outcome == "death":
            assert "late rank failure" in str(controller.failure)
            assert "late rank failure" in str(remote.check_worker_error())
        elif outcome == "busy":
            assert isinstance(controller.failure, TimeoutError)
        elif outcome == "closed":
            assert isinstance(controller.failure, RuntimeError)
        else:
            assert isinstance(controller.failure, zmq.ZMQError)


@pytest.mark.parametrize("late", [False, True])
def test_mpi_certified_rejection_after_cancellation(monkeypatch, late: bool) -> None:
    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient

    entered, release = threading.Event(), threading.Event()
    remote = object.__new__(RemoteMpiCommSessionClient)
    remote._is_shutdown = False
    remote.queue = Mock()
    remote.addr = "unused"
    remote.shutdown = Mock()

    def refuse(*args) -> None:
        entered.set()
        assert release.wait(3)
        raise TypeError("serialization failed")

    remote.queue._prepare_data.side_effect = refuse
    controller = EngineController(mpi_session=remote, shutdown_timeout_s=0.1)
    markers = []
    swept = []
    monkeypatch.setattr(controller_mod, "IpcQueue", Mock())
    monkeypatch.setattr(controller_mod, "sweep_shm_token", lambda _: swept.append(markers[-1]))
    monkeypatch.setattr(
        controller, "_write_dead_marker", lambda level, msg: markers.append(level) or True
    )
    # Exercise the marker requirements of a caller-owned directory.
    directory = controller._directory
    controller._directory = None
    run_teardown = controller._run_session_teardown

    def before_close(close, deadline):
        if not late:
            release.set()
            controller._submit_thread.join(2)
        run_teardown(close, deadline)

    monkeypatch.setattr(controller, "_run_session_teardown", before_close)
    startup: Future = Future()

    def start() -> None:
        try:
            startup.set_result(controller.start())
        except BaseException as error:
            startup.set_exception(error)

    caller = threading.Thread(target=start, daemon=True)
    try:
        caller.start()
        try:
            assert entered.wait(2)
            controller.shutdown()
            with pytest.raises(RuntimeError, match="cancelled"):
                startup.result(2)
            if late:
                assert not swept
        finally:
            release.set()
            caller.join(2)
            assert not caller.is_alive()
        controller._submit_thread.join(2)
        assert not controller._submit_thread.is_alive()
        remote.queue.send_raw.assert_not_called()
        remote.shutdown.assert_called_once_with(wait=False)
        assert remote._is_abandoned() is late
        assert swept == [2]
    finally:
        directory.cleanup()
