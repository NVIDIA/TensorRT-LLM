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
@pytest.mark.parametrize(
    "case", ["embedded", "standalone", "ancestral", "metadata_only"])
def test_moe_replica_hub_draft_checked_after_download(monkeypatch, tmp_path,
                                                      case):
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig

    monkeypatch.setattr(
        "tensorrt_llm._torch.flashinfer_utils.IS_FLASHINFER_AVAILABLE", True)
    repo = "example/replica-draft"
    draft = tmp_path / "draft"
    draft.mkdir()
    key = "model.layers.0.weight" if case == "standalone" else "mtp.0.weight"
    (draft / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {
            key: "model.safetensors"
        }}))
    download = MagicMock(return_value=draft)
    monkeypatch.setattr("tensorrt_llm.llmapi.llm_utils.download_hf_model",
                        download)
    monkeypatch.setattr(llm_module, "mpi_disabled", lambda: False)
    # Use the real constructor and loader without creating an MPI pool.
    if case == "metadata_only":
        monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
        monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "localhost:8000")
    else:
        monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)
        monkeypatch.setenv("TLLM_EXECUTOR_ATTACH_INFO", "attached")

    class Loaded(Exception):
        pass

    def stop_after_loading(llm):
        assert llm.args.speculative_config.draft_is_embedded_in_target
        raise Loaded

    monkeypatch.setattr(_TorchLLM, "_try_load_tokenizer", stop_after_loading)
    spec = DSparkDecodingConfig(
        max_draft_len=5,
        speculative_model=repo,
        use_rejection_sampling=case == "ancestral",
        use_ancestral_draft_sampling=case == "ancestral")
    errors = {
        "standalone": "embedded DSpark",
        "ancestral": "ancestral draft sampling",
        "metadata_only": "resolved local DSpark",
    }
    with pytest.raises(Loaded if case == "embedded" else ValueError,
                       match=errors.get(case)):
        llm_module.LLM(model=str(tmp_path),
                       gpus_per_node=4,
                       tensor_parallel_size=8,
                       moe_expert_parallel_size=1,
                       moe_replica_size=3,
                       modeling_v2="off",
                       disable_mm_encoder=True,
                       skip_tokenizer_init=True,
                       speculative_config=spec)
    if case in ("ancestral", "metadata_only"):
        download.assert_not_called()
    else:
        download.assert_called_once_with(repo, None)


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
@pytest.mark.parametrize("mode", ["off", "require"])
@pytest.mark.parametrize("client", ["classic", "supervised", "remote", "owner"])
@pytest.mark.parametrize("gpus", [None, 4])
def test_replica_frontend_does_not_create_engine_mesh(monkeypatch, tmp_path,
                                                      mode, client, gpus):
    from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig

    monkeypatch.setattr(
        "tensorrt_llm._torch.flashinfer_utils.IS_FLASHINFER_AVAILABLE", True)
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    monkeypatch.setattr(llm_module, "mpi_disabled", lambda: True)
    monkeypatch.delenv("TLLM_ENGINE_ENDPOINT", raising=False)
    monkeypatch.delenv("TLLM_EXECUTOR_ATTACH_INFO", raising=False)
    monkeypatch.setattr(llm_module, "external_mpi_comm_available",
                        lambda size: False)
    monkeypatch.setattr(llm_module, "create_input_processor",
                        lambda *args, **kwargs: SimpleNamespace(tokenizer=None))
    for method in ("_try_load_hf_model_config", "_try_load_generation_config",
                   "_try_load_generation_config_explicit_values"):
        monkeypatch.setattr(_TorchLLM, method, lambda self: None)
    extra = {}
    if client == "classic":
        monkeypatch.setenv("TLLM_EXECUTOR_ATTACH_INFO", "attached")
    elif client == "supervised":
        extra["_supervised_attach_info"] = {"address": "test"}
    elif client == "remote":
        monkeypatch.setenv("TLLM_ENGINE_ENDPOINT", "localhost:8000")
    if gpus is not None:
        extra["gpus_per_node"] = gpus
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {
            "mtp.0.weight": "model.safetensors"
        }}))
    download = MagicMock(return_value=tmp_path)
    monkeypatch.setattr("tensorrt_llm.llmapi.llm_utils.download_hf_model",
                        download)
    executor = MagicMock()

    class ProxyCreated(Exception):
        pass

    executor.create.side_effect = ProxyCreated
    hub = client in ("classic", "supervised") and gpus is None
    spec = DSparkDecodingConfig(
        max_draft_len=5,
        speculative_model="example/draft" if hub else str(tmp_path))
    with pytest.raises(ValueError if client == "owner" else ProxyCreated,
                       match="requires MPI" if client == "owner" else None):
        _TorchLLM(model=str(tmp_path),
                  tensor_parallel_size=8,
                  moe_replica_size=3,
                  modeling_v2=mode,
                  disable_mm_encoder=True,
                  skip_tokenizer_init=True,
                  speculative_config=spec,
                  executor_cls=executor,
                  **extra)
    if client == "owner":
        executor.create.assert_not_called()
    else:
        assert executor.create.call_args.kwargs["model_world_size"] == 24
        assert executor.create.call_args.kwargs["mpi_session"] is None
    assert download.call_count == int(hub)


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
