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
import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensorrt_llm.llmapi import llm as llm_module
from tensorrt_llm.llmapi import mm_encoder as mm_encoder_module
from tensorrt_llm.llmapi.llm import _TorchLLM
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.llmapi.llm_utils import CachedModelLoader, ModelLoader
from tensorrt_llm.llmapi.mm_encoder import MultimodalEncoder
from tensorrt_llm.llmapi.utils import (AsyncQueue, _SyncQueue,
                                       download_hf_model,
                                       split_hf_repo_subfolder)

# isort: off
from .model_paths import llama_model_path
# isort: on


@pytest.mark.cpu_only
def test_load_hf_generation_config_dict_preserves_explicit_values(tmp_path):
    expected = {
        "temperature": 1.0,
        "top_p": 0.9,
    }
    (tmp_path / "generation_config.json").write_text(json.dumps(expected),
                                                     encoding="utf-8")

    assert ModelLoader.load_hf_generation_config_dict(tmp_path) == expected


@pytest.mark.cpu_only
def test_load_hf_generation_config_dict_returns_empty_without_file(tmp_path):
    assert ModelLoader.load_hf_generation_config_dict(tmp_path) == {}


@pytest.mark.cpu_only
def test_load_hf_generation_config_dict_returns_empty_for_malformed_json(
        tmp_path):
    (tmp_path / "generation_config.json").write_text("{", encoding="utf-8")

    assert ModelLoader.load_hf_generation_config_dict(tmp_path) == {}


@pytest.mark.cpu_only
def test_load_hf_generation_config_dict_returns_empty_for_json_array(tmp_path):
    (tmp_path / "generation_config.json").write_text("[1, 2]", encoding="utf-8")

    assert ModelLoader.load_hf_generation_config_dict(tmp_path) == {}


@pytest.mark.cpu_only
def test_cached_model_loader_returns_model_dir(tmp_path):
    llm_args = TorchLlmArgs(model=str(tmp_path), gpus_per_node=1)

    model_dir = CachedModelLoader(llm_args)()

    assert model_dir == tmp_path


@pytest.mark.cpu_only
def test_attached_model_loader_resolves_hub_on_nonzero_device(
        monkeypatch, tmp_path):
    args = TorchLlmArgs(model="example/model", gpus_per_node=1)
    loader = CachedModelLoader(args, is_attached_frontend=True)
    model = SimpleNamespace(is_hub_model=True,
                            model_name="example/model",
                            model_dir=None)
    monkeypatch.setattr("tensorrt_llm.llmapi.llm_utils.local_mpi_rank",
                        lambda: 1)
    download = MagicMock(return_value=tmp_path)
    monkeypatch.setattr("tensorrt_llm.llmapi.llm_utils.download_hf_model",
                        download)

    assert loader._download_hf_model_if_needed(
        model, revision="pinned-revision") == tmp_path
    assert model.model_dir == tmp_path
    download.assert_called_once_with("example/model", "pinned-revision")


@pytest.mark.cpu_only
@pytest.mark.parametrize("model, expected", [
    ("owner/repo", ("owner/repo", None)),
    ("owner/repo/dspark", ("owner/repo", "dspark")),
    ("owner/repo/a/b", ("owner/repo", "a/b")),
    ("/abs/missing/dir", ("/abs/missing/dir", None)),
    ("./rel/missing/dir", ("./rel/missing/dir", None)),
    ("owner//repo", ("owner//repo", None)),
    ("owner/repo/../other", ("owner/repo/../other", None)),
    ("owner/repo/./dspark", ("owner/repo/./dspark", None)),
])
def test_split_hf_repo_subfolder(model, expected):
    assert split_hf_repo_subfolder(model) == expected


@pytest.mark.cpu_only
def test_download_hf_model_fetches_only_the_subfolder(monkeypatch, tmp_path):
    (tmp_path / "dspark").mkdir()
    snapshot = MagicMock(return_value=str(tmp_path))
    monkeypatch.setattr("tensorrt_llm.llmapi.utils.snapshot_download", snapshot)

    assert download_hf_model("owner/repo/dspark",
                             "pinned-revision") == tmp_path / "dspark"
    assert snapshot.call_args.args == ("owner/repo", )
    assert snapshot.call_args.kwargs["allow_patterns"] == ["dspark/*"]
    assert snapshot.call_args.kwargs["revision"] == "pinned-revision"

    with pytest.raises(FileNotFoundError, match="no subfolder 'missing'"):
        download_hf_model("owner/repo/missing")


@pytest.mark.cpu_only
def test_download_hf_model_keeps_whole_repo_download(monkeypatch, tmp_path):
    snapshot = MagicMock(return_value=str(tmp_path))
    monkeypatch.setattr("tensorrt_llm.llmapi.utils.snapshot_download", snapshot)

    assert download_hf_model("owner/repo") == tmp_path
    assert snapshot.call_args.args == ("owner/repo", )
    assert snapshot.call_args.kwargs["ignore_patterns"] == ["original/**/*"]
    assert "allow_patterns" not in snapshot.call_args.kwargs


@pytest.mark.cpu_only
def test_torch_llm_build_passes_model_dir_to_executor(monkeypatch, tmp_path):
    llm = object.__new__(_TorchLLM)
    llm.args = TorchLlmArgs(model=str(tmp_path), gpus_per_node=1)
    llm.mpi_session = None
    llm._is_attached_frontend = False
    llm._executor_cls = MagicMock()

    monkeypatch.setattr(CachedModelLoader, "__call__", lambda self: tmp_path)
    monkeypatch.setattr(_TorchLLM, "_try_load_tokenizer", lambda self: None)
    monkeypatch.setattr(_TorchLLM, "_try_load_hf_model_config",
                        lambda self: None)
    monkeypatch.setattr(_TorchLLM,
                        "_reject_token_encoder_config_without_buckets",
                        lambda self: None)
    monkeypatch.setattr(_TorchLLM, "_try_load_generation_config",
                        lambda self: None)
    monkeypatch.setattr(_TorchLLM,
                        "_try_load_generation_config_explicit_values",
                        lambda self: {})
    monkeypatch.setattr(llm_module, "create_input_processor",
                        lambda *args, **kwargs: SimpleNamespace(tokenizer=None))
    monkeypatch.setattr(llm_module, "external_mpi_comm_available",
                        lambda world_size: False)

    llm._build_model()

    create_call = llm._executor_cls.create.call_args
    assert create_call.args == ()
    assert create_call.kwargs["hf_model_dir"] == tmp_path


@pytest.mark.cpu_only
def test_multimodal_encoder_build_passes_model_dir_to_executor(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    encoder = object.__new__(MultimodalEncoder)
    encoder.args = TorchLlmArgs(model=str(tmp_path),
                                gpus_per_node=1,
                                enable_tokenization_cache=True)
    encoder.mpi_session = None
    encoder._is_attached_frontend = False
    encoder._executor_cls = MagicMock()

    monkeypatch.setattr(CachedModelLoader, "__call__", lambda self: tmp_path)
    monkeypatch.setattr(MultimodalEncoder, "_try_load_tokenizer",
                        lambda self: None)
    create_processor = MagicMock(return_value=SimpleNamespace(tokenizer=None))
    monkeypatch.setattr(mm_encoder_module, "create_input_processor",
                        create_processor)
    monkeypatch.setattr(mm_encoder_module, "external_mpi_comm_available",
                        lambda world_size: False)

    encoder._build_model()

    assert create_processor.call_args.kwargs[
        "enable_tokenization_cache"] is True
    create_call = encoder._executor_cls.create.call_args
    assert create_call.args == ()
    assert create_call.kwargs["hf_model_dir"] == tmp_path


@pytest.fixture
def _mock_multi_gpu_init_failure_session(monkeypatch, tmp_path):
    from concurrent.futures import Future

    from tensorrt_llm.llmapi.engine_client import executor as executor_module

    def _make(error_message: str):
        failed_future = Future()
        failed_future.set_exception(RuntimeError(error_message))
        session = MagicMock()
        session.n_workers = 2
        session.submit.return_value = [failed_future, Future()]

        monkeypatch.setattr(llm_module, "MpiPoolSession",
                            lambda n_workers: session)
        monkeypatch.setattr(llm_module, "check_visible_gpus",
                            lambda *args, **kwargs: None)
        monkeypatch.setattr(llm_module, "get_spawn_proxy_process_env",
                            lambda: False)
        monkeypatch.setattr(executor_module, "external_mpi_comm_available",
                            lambda world_size: False)
        monkeypatch.setattr(executor_module, "need_spawn_mpi_workers",
                            lambda world_size: True)
        monkeypatch.setattr(CachedModelLoader, "__call__",
                            lambda self: tmp_path)
        if not torch.cuda.is_available():

            class _NoOpCudaStream:

                def __init__(self, *args, **kwargs):
                    pass

            monkeypatch.setattr(torch.cuda, "Stream", _NoOpCudaStream)
        return session

    return _make


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_external_session", [False, True])
def test_multi_gpu_llm_init_failure_aborts_only_owned_mpi_session(
        monkeypatch, tmp_path, _mock_multi_gpu_init_failure_session,
        use_external_session):
    from tensorrt_llm import LLM

    session = _mock_multi_gpu_init_failure_session("rank 1 init error")
    monkeypatch.setattr(llm_module, "external_mpi_comm_available",
                        lambda world_size: False)
    monkeypatch.setattr(_TorchLLM, "_try_load_tokenizer", lambda self: None)
    monkeypatch.setattr(_TorchLLM, "_try_load_hf_model_config",
                        lambda self: None)
    monkeypatch.setattr(_TorchLLM,
                        "_reject_token_encoder_config_without_buckets",
                        lambda self: None)
    monkeypatch.setattr(_TorchLLM, "_try_load_generation_config",
                        lambda self: None)
    monkeypatch.setattr(_TorchLLM,
                        "_try_load_generation_config_explicit_values",
                        lambda self: {})
    monkeypatch.setattr(llm_module, "check_quantization_compute_capability",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(llm_module, "check_architecture_registered",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(llm_module, "create_input_processor",
                        lambda *args, **kwargs: SimpleNamespace(tokenizer=None))

    llm_kwargs = dict(model=str(tmp_path),
                      tensor_parallel_size=2,
                      gpus_per_node=2)
    if use_external_session:
        llm_kwargs["_mpi_session"] = session

    with pytest.raises(RuntimeError, match="rank 1 init error"):
        LLM(**llm_kwargs)

    if not use_external_session:
        session.shutdown_abort.assert_called_once()
        called = [call[0] for call in session.mock_calls]
        assert called.index("shutdown_abort") < called.index(
            "release_exit_joins")
    else:
        session.shutdown_abort.assert_not_called()
        session.shutdown.assert_not_called()
        session.release_exit_joins.assert_called_once_with()


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_external_session", [False, True])
def test_multi_gpu_multimodal_encoder_init_failure_aborts_only_owned_mpi_session(
        monkeypatch, tmp_path, _mock_multi_gpu_init_failure_session,
        use_external_session):
    session = _mock_multi_gpu_init_failure_session("rank 1 mm init error")

    monkeypatch.setattr(mm_encoder_module, "external_mpi_comm_available",
                        lambda world_size: False)
    monkeypatch.setattr(MultimodalEncoder, "_try_load_tokenizer",
                        lambda self: None)
    monkeypatch.setattr(mm_encoder_module, "create_input_processor",
                        lambda *args, **kwargs: SimpleNamespace(tokenizer=None))

    enc_kwargs = dict(model=str(tmp_path),
                      tensor_parallel_size=2,
                      gpus_per_node=2)
    if use_external_session:
        enc_kwargs["_mpi_session"] = session

    with pytest.raises(RuntimeError, match="rank 1 mm init error"):
        MultimodalEncoder(**enc_kwargs)

    if not use_external_session:
        session.shutdown_abort.assert_called_once()
        called = [call[0] for call in session.mock_calls]
        assert called.index("shutdown_abort") < called.index(
            "release_exit_joins")
    else:
        session.shutdown_abort.assert_not_called()
        session.shutdown.assert_not_called()
        session.release_exit_joins.assert_called_once_with()


@pytest.mark.cpu_only
def test_LlmArgs_default_gpus_per_node():
    # default
    llm_args = TorchLlmArgs(model=llama_model_path)
    assert llm_args.gpus_per_node == torch.cuda.device_count()

    # set explicitly
    llm_args = TorchLlmArgs(model=llama_model_path, gpus_per_node=6)
    assert llm_args.gpus_per_node == 6


@pytest.mark.cpu_only
def test_AsyncQueue():
    queue = AsyncQueue()

    # put data to queue sync in a thread
    # async get data from queue in the current event loop
    # NOTE: the event loop in the two threads are different

    def put_data_to_queue():
        for i in range(10):
            time.sleep(0.1)
            queue.put(i)

    async def get_data_from_queue():
        for i in range(10):
            print(f"get: {queue.get()}")

    thread = threading.Thread(target=put_data_to_queue)
    thread.start()
    asyncio.run(get_data_from_queue())
    thread.join()


@pytest.mark.cpu_only
@pytest.mark.parametrize("batched", [False, True])
def test_async_queue_thread_notifications(batched):

    async def run():
        queues = [AsyncQueue(), AsyncQueue()]
        loop = asyncio.get_running_loop()

        async def consume(queue):
            return [await queue.get() for _ in range(10)]

        def produce(offset):
            for value in range(offset, offset + 10):
                for queue in queues:
                    if batched:
                        queue.sync_q.put_nowait(value)
                    else:
                        queue.sync_q.put(value)
            if batched:
                _SyncQueue.notify_many(loop, [q.sync_q for q in queues] * 2)

        for offset in (0, 10, 20):
            cancelled = asyncio.create_task(queues[0].get())
            await asyncio.sleep(0)
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            consumers = [asyncio.create_task(consume(q)) for q in queues]
            await asyncio.sleep(0)
            await asyncio.to_thread(produce, offset)
            values = await asyncio.wait_for(asyncio.gather(*consumers), 5)
            assert values == [list(range(offset, offset + 10))] * 2
            assert all(q.empty() for q in queues)
            # A late notification after draining must not strand the next get.
            await asyncio.to_thread(_SyncQueue.notify_many, loop,
                                    [q.sync_q for q in queues])
            await asyncio.sleep(0)

    asyncio.run(run())


@pytest.mark.cpu_only
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("state",
                         ["stopped", "closed", "close_during_schedule"])
def test_async_queue_notification_shutdown(batched, state, monkeypatch):
    loop = asyncio.new_event_loop()

    async def make_queue():
        return AsyncQueue()

    queue = loop.run_until_complete(make_queue())
    if state == "closed":
        loop.close()
    elif state == "close_during_schedule":
        monkeypatch.setattr(loop, "is_running", lambda: True)

        def close(*args):
            monkeypatch.setattr(loop, "is_running", lambda: False)
            loop.close()
            raise RuntimeError("Event loop is closed")

        monkeypatch.setattr(loop, "call_soon_threadsafe", close)
    try:
        with pytest.raises(AsyncQueue.EventLoopShutdownError):
            if batched:
                queue.sync_q.put_nowait(1)
                _SyncQueue.notify_many(loop, [queue.sync_q])
            else:
                queue.sync_q.put(1)
    finally:
        loop.close()
