# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import contextlib
import os
import pickle
import sys
from collections.abc import Iterator

import cloudpickle
import pytest
from defs.common import single_host_ucx_env
from defs.conftest import skip_no_hopper, skip_pre_hopper
# MPI in this pytest process starts at import time, with the process's own
# environment. MPIPoolExecutor applies env= in each worker after the worker's
# MPI_Init, so env= sets the UCX that the workers' KV transfer uses, not
# their MPI traffic.
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor

from tensorrt_llm import LLM, DisaggregatedParams, SamplingParams
from tensorrt_llm._utils import set_mpi_comm
from tensorrt_llm.executor.mpi_session import MpiPoolSession
from tensorrt_llm.llmapi import (CacheTransceiverConfig, CudaGraphConfig,
                                 KvCacheConfig, MpiCommSession)
from tensorrt_llm.llmapi.llm_args import Eagle3DecodingConfig, SchedulerConfig

# With the Ray orchestrator, workers spawned through MPI hang inside ray.init()
# on the Open MPI 5 shipped by the DLFW 26.08 base image: the raylet forked from
# an MPI-spawned process never answers its clients' RegisterClient requests.
# See https://nvbugs/6759021. The MPI orchestrator path is not affected.
pytestmark = pytest.mark.skipif(
    os.environ.get("TLLM_DISABLE_MPI") == "1",
    reason="Ray orchestrator: MPI-spawned workers hang in ray.init() on "
    "Open MPI 5, see https://nvbugs/6759021")


def _noop(x):
    return x


@pytest.fixture(scope="module", autouse=True)
def bootstrap_prte_dvm():
    """Spawn a trivial MPI worker once per module before any test runs.

    Open MPI 5 (DLFW 26.08) fails MPI.Publish_name with MPI_ERR_INTERN in a
    singleton-initialized process unless a PRRTE DVM is already running; the
    first dynamic spawn bootstraps that DVM for the rest of the process
    lifetime. Without this, whether these tests pass depends on whether an
    earlier test in the same pytest session happened to spawn MPI workers.
    See https://nvbugs/6770878.
    """
    with MPIPoolExecutor(max_workers=1) as executor:
        assert executor.submit(_noop, 1).result() == 1


@pytest.fixture(autouse=True)
def unpublish_port_after_test():
    """Unpublish 'my_port' after each test.

    Open MPI 5's PMIx name service appends publications instead of replacing
    them, and Lookup_name returns the oldest entry. A port left published by a
    previous test in the same pytest process therefore makes the next test's
    workers connect to a dead port, hanging the parent forever in
    MPI.COMM_SELF.Accept. See https://nvbugs/6759021.
    """
    yield
    try:
        port_name = MPI.Lookup_name('my_port')
    except MPI.Exception:
        # Nothing published: the test failed before mpi_publish_name().
        return
    MPI.Unpublish_name('my_port', port_name)
    MPI.Close_port(port_name)


cloudpickle.register_pickle_by_value(sys.modules[__name__])
MPI.pickle.__init__(
    cloudpickle.dumps,
    cloudpickle.loads,
    pickle.HIGHEST_PROTOCOL,
)

MPI_TAG = 9999
MPI_READY = MPI_TAG + 2
MPI_REQUEST = MPI_TAG
MPI_RESULT = MPI_TAG + 1
MPI_CANCEL = MPI_TAG + 3
MPI_STARTED = MPI_TAG + 4

MODEL_PATHS = {
    "DeepSeek-V3-Lite-fp8": "DeepSeek-V3-Lite/fp8",
    "TinyLlama-1.1B-Chat-v1.0": "llama-models-v2/TinyLlama-1.1B-Chat-v1.0",
    "Qwen3-8B-eagle3": "Qwen3/qwen3_8b_eagle3",
    "Qwen3-0.6B": "Qwen3/Qwen3-0.6B",
    "Llama-3.1-8B-Instruct": "llama-3.1-model/Llama-3.1-8B-Instruct/",
    "EAGLE3-LLaMA3.1-Instruct-8B": "EAGLE3-LLaMA3.1-Instruct-8B",
    "Qwen3-8B-FP8": "Qwen3/Qwen3-8B-FP8",
    "Qwen3-8B": "Qwen3/Qwen3-8B",
}


@contextlib.contextmanager
def mpi_worker_pool(
        env: dict[str, str],
        mpi_info: MPI.Info | None = None) -> Iterator[MPIPoolExecutor]:
    """Spawn the context and generation workers through ``MpiPoolSession``.

    Unless ``FLASHINFER_WORKSPACE_BASE`` is set explicitly or
    ``TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS=0`` turns isolation off, each
    worker gets its own FlashInfer workspace. An explicit
    ``FLASHINFER_CUBIN_DIR`` is shared by both workers; populate it before
    they start.

    Args:
        env: Variables to set in the workers, on top of those that
            ``MpiPoolSession`` forwards from this process.
        mpi_info: MPI info for spawning the workers; ``None`` for the
            defaults.

    Yields:
        The pool's executor, which runs each submitted task on an idle worker.
    """
    session = MpiPoolSession(n_workers=2, env_overrides=env, mpi_info=mpi_info)
    try:
        yield session.mpi_pool
    finally:
        session.shutdown()


def mpi_publish_name():
    port_name = None
    try:
        port_name = MPI.Open_port()
        MPI.Publish_name('my_port', port_name)
    except MPI.Exception as e:
        print(f"Error publishing port name: {e}")
        raise e
    except Exception as e:
        print(f"Unexpected error publishing port name: {e}")
        raise e

    return port_name


def mpi_initialize_intercomm(port_name):
    intercomm = None
    try:
        intercomm = MPI.COMM_SELF.Accept(port_name)
    except MPI.Exception as e:
        print(f"Error accepting intercomm: {e}", flush=True)
        raise
    except Exception as e:
        print(f"Unexpected error accepting intercomm: {e}", flush=True)
        raise
    return intercomm


def mpi_send_termination_request(intercomm):
    if intercomm is not None:
        # Send termination requests
        intercomm.send(None, dest=0, tag=MPI_REQUEST)
        intercomm.send(None, dest=1, tag=MPI_REQUEST)
        print("Sent termination requests to the workers.")
        # Collectively disconnect (workers do the same after they exit their
        # request loop). Without this, Open MPI 5 segfaults at MPI_Finalize in
        # ompi_dpm_dyn_finalize while trying to disconnect from the
        # already-exited workers.
        intercomm.Disconnect()


def mpi_wait_for_workers_ready(intercomm: MPI.Intercomm) -> None:
    """Drain every startup outcome before allowing requests or collective shutdown."""
    errors = []
    for _ in range(intercomm.Get_remote_size()):
        status = intercomm.recv(tag=MPI_READY)
        if isinstance(status, dict):
            errors.append(f"rank {status['rank']}: {status['error']}")
        else:
            print("Received ready signal.", flush=True)
    if errors:
        raise RuntimeError("Worker initialization failed: " + "; ".join(errors))


def model_path(model_name):
    llm_models_root = os.environ["LLM_MODELS_ROOT"]
    for name, path in MODEL_PATHS.items():
        if name in model_name:
            return os.path.join(llm_models_root, path)
    raise ValueError(f"Unknown model: {model_name}")


async def run_worker(kv_cache_config,
                     cache_transceiver_config,
                     pytorch_config,
                     model_name,
                     rank,
                     support_cancel=False,
                     preemption_events=None):
    assert isinstance(pytorch_config, dict)
    print(f"Running worker {rank}")
    try:
        port_name = MPI.Lookup_name('my_port')
        intercomm = MPI.COMM_WORLD.Connect(port_name)
    except MPI.Exception as e:
        print(f"Error publishing port name: {e}")
        raise e
    except Exception as e:
        print(f"Unexpected error publishing port name: {e}")
        raise e

    session = MPI.COMM_WORLD.Split(color=rank, key=0)
    set_mpi_comm(session)
    mpi_session = MpiCommSession(comm=session, n_workers=session.Get_size())

    try:
        llm = LLM(tensor_parallel_size=1,
                  model=model_name,
                  enable_chunked_prefill=False,
                  **pytorch_config,
                  _mpi_session=mpi_session,
                  kv_cache_config=kv_cache_config,
                  cache_transceiver_config=cache_transceiver_config)
        print(f"LLM created")
    except Exception as e:
        print(f"Error creating LLM: {e}", flush=True)
        intercomm.send({
            "rank": rank,
            "error": f"{type(e).__name__}: {e}"
        },
                       dest=0,
                       tag=MPI_READY)
        # Stay in the shutdown protocol so the parent can disconnect all peers.
        intercomm.recv(source=0, tag=MPI_REQUEST)
        intercomm.Disconnect()
        raise

    # Send ready signal
    print(f"Sending ready signal to main process")
    intercomm.send(intercomm.Get_rank(), dest=0, tag=MPI_READY)

    last_cached_tokens = 0
    print(f"Waiting for requests")
    while True:
        try:
            requests = intercomm.recv(source=MPI.ANY_SOURCE, tag=MPI_REQUEST)
            print(f"Received requests: {requests}")
            if requests is None:
                break

            # Handle special commands
            if requests == "GET_PREEMPTION_EVENTS":
                intercomm.send(preemption_events, dest=0, tag=MPI_RESULT)
                continue
            if requests == "GET_STATE":
                state = llm.get_data_transceiver_state()
                intercomm.send(state, dest=0, tag=MPI_RESULT)
                continue
            if requests == "GET_LAST_CACHED_TOKENS":
                intercomm.send(last_cached_tokens, dest=0, tag=MPI_RESULT)
                continue

            request_metas = []
            futures = []
            for i, request in enumerate(requests):
                print(f"Worker {rank}: submitting request {i}/{len(requests)}",
                      flush=True)
                streaming = request[3] if len(request) > 3 else False
                request_metas.append(streaming)
                futures.append(
                    llm.generate_async(request[0],
                                       sampling_params=request[1],
                                       disaggregated_params=request[2],
                                       streaming=streaming))
            print(f"Worker {rank}: all {len(futures)} requests submitted",
                  flush=True)

            if support_cancel:
                intercomm.send(len(futures), dest=0, tag=MPI_STARTED)
                cancel_indices = intercomm.recv(source=MPI.ANY_SOURCE,
                                                tag=MPI_CANCEL)
                if cancel_indices:
                    print(
                        f"Worker {rank}: cancelling {len(cancel_indices)} requests: {cancel_indices}",
                        flush=True)
                    for idx in cancel_indices:
                        futures[idx].abort()

                for i, future in enumerate(futures):
                    try:
                        print(
                            f"Worker {rank}: awaiting future {i}/{len(futures)}",
                            flush=True)
                        result = await future
                        print(f"Worker {rank}: got result {i}, sending",
                              flush=True)
                        intercomm.send(result.outputs, dest=0, tag=MPI_RESULT)
                    except Exception as e:
                        print(f"Worker {rank}: error on future {i}: {e}",
                              flush=True)
                        intercomm.send(str(e), dest=0, tag=MPI_RESULT)
            else:
                for i, future in enumerate(futures):
                    is_streaming = request_metas[i]
                    if is_streaming:
                        print(
                            f"Worker {rank}: awaiting streaming future {i}/{len(futures)}",
                            flush=True)
                        per_chunk_logits = []
                        chunk_idx = 0
                        async for _ in future:
                            out = future.outputs[0]
                            logits = out.generation_logits
                            shape = logits.shape if logits is not None else None
                            print(
                                f"Worker {rank}: streaming chunk {chunk_idx}, "
                                f"logits shape: {shape}",
                                flush=True)
                            per_chunk_logits.append(shape)
                            chunk_idx += 1
                        print(
                            f"Worker {rank}: got streaming result {i}, sending",
                            flush=True)
                        intercomm.send(per_chunk_logits, dest=0, tag=MPI_RESULT)
                    else:
                        try:
                            print(
                                f"Worker {rank}: awaiting future {i}/{len(futures)}",
                                flush=True)
                            result = await future
                            last_cached_tokens = getattr(
                                result, 'cached_tokens', 0)
                            print(
                                f"Worker {rank}: got result {i}, "
                                f"cached_tokens={last_cached_tokens}, sending",
                                flush=True)
                            intercomm.send(result.outputs,
                                           dest=0,
                                           tag=MPI_RESULT)
                        except Exception as e:
                            print(f"Worker {rank}: error on future {i}: {e}",
                                  flush=True)
                            intercomm.send(str(e), dest=0, tag=MPI_RESULT)
        except Exception as e:
            print(f"Unexpected error: {e}", flush=True)
            raise e

    # Collectively disconnect from the parent (which calls Disconnect in
    # mpi_send_termination_request); required on Open MPI 5, see there.
    print(f"Worker {rank}: disconnecting intercomm", flush=True)
    intercomm.Disconnect()


def send_requests_to_worker(requests, worker_rank, intercomm):
    print(f"Sending {len(requests)} requests to worker {worker_rank}")
    intercomm.send(requests, dest=worker_rank, tag=MPI_REQUEST)

    responses = []
    for _ in range(len(requests)):
        responses.append(intercomm.recv(source=worker_rank, tag=MPI_RESULT))
        print(f"Received response {responses[-1]} from worker {worker_rank}")
    return responses


def worker_entry_point(kv_cache_config,
                       cache_transceiver_config,
                       pytorch_config,
                       model_name,
                       rank,
                       support_cancel=False,
                       exercise_preemption=False):
    if exercise_preemption:
        from unittest.mock import patch

        from tensorrt_llm._torch.pyexecutor.scheduler.gen_preemption import \
            GenPreemption

        events = {"paused": 0, "resumed": 0}
        original_step = GenPreemption.step

        def step(controller, active_requests, *args, **kwargs):
            count = original_step(controller, active_requests, *args, **kwargs)
            events["resumed"] += len(controller.resumed_ids)
            if not events["paused"]:
                for req in active_requests:
                    if (req.is_generation_only_request
                            and not req.is_dummy_request
                            and req.py_decoding_iter >= 2):
                        # Force the policy event so this short GPU test verifies actual
                        # pause/resume scheduling without waiting for TTFT warmup.
                        controller._pause(req)
                        events["paused"] += 1
                        return count - 1
            return count

        with patch.object(GenPreemption, "step", step):
            return asyncio.run(
                run_worker(kv_cache_config,
                           cache_transceiver_config,
                           pytorch_config,
                           model_name,
                           rank,
                           preemption_events=events))
    return asyncio.run(
        run_worker(kv_cache_config,
                   cache_transceiver_config,
                   pytorch_config,
                   model_name,
                   rank,
                   support_cancel=support_cancel))


def verify_disaggregated(model: str,
                         generation_overlap: bool,
                         enable_cuda_graph: bool,
                         prompt: str,
                         gen_preemption: bool = False) -> None:
    worker_pytorch_configs = []

    # Context worker
    worker_pytorch_configs.append(
        dict(disable_overlap_scheduler=True,
             max_batch_size=1,
             max_num_tokens=64,
             max_seq_len=64,
             cuda_graph_config=CudaGraphConfig(
                 batch_sizes=[1]) if enable_cuda_graph else None))

    # Generation worker
    worker_pytorch_configs.append(
        dict(disable_overlap_scheduler=not generation_overlap,
             max_batch_size=1,
             max_num_tokens=64,
             max_seq_len=64,
             cuda_graph_config=CudaGraphConfig(
                 batch_sizes=[1]) if enable_cuda_graph else None))

    if gen_preemption:
        worker_pytorch_configs[1]["scheduler_config"] = SchedulerConfig(
            gen_preemption={"tpot_budget": 0.1})

    # Both engines share one GPU and process one short request at a time.
    # Disable prefix reuse so the reference cannot populate the transfer path.
    kv_cache_configs = [
        KvCacheConfig(max_tokens=128, enable_block_reuse=False)
        for _ in range(2)
    ]
    cache_transceiver_configs = [
        CacheTransceiverConfig(backend="DEFAULT") for _ in range(2)
    ]
    model_names = [model_path(model) for _ in range(2)]
    ranks = [0, 1]
    worker_args = list(
        zip(kv_cache_configs, cache_transceiver_configs, worker_pytorch_configs,
            model_names, ranks))

    if gen_preemption:
        worker_args = [(*args, False, rank == 1)
                       for rank, args in enumerate(worker_args)]
    port_name = mpi_publish_name()

    with mpi_worker_pool(
            env={
                **single_host_ucx_env(), "UCX_MM_ERROR_HANDLING":
                "y",
                **({
                    "TLLM_GEN_ADMISSION_TTFT_PERCENTILE": "90"
                } if gen_preemption else {})
            }) as executor:
        futures = []
        worker_arg = None
        try:
            for worker_arg in worker_args:
                future = executor.submit(worker_entry_point, *worker_arg)
                futures.append(future)
        except Exception as e:
            print(f"Error in worker {worker_arg}: {e}")
            raise e

        intercomm = None
        try:
            print("Launched all the workers.", flush=True)
            intercomm = mpi_initialize_intercomm(port_name)

            mpi_wait_for_workers_ready(intercomm)
            max_tokens = 25
            sampling_params = SamplingParams(max_tokens=max_tokens,
                                             ignore_eos=True,
                                             top_k=1)
            reference = send_requests_to_worker(
                [(prompt, sampling_params, None)], 0, intercomm)[0][0]
            assert len(reference.token_ids) == max_tokens

            requests = []
            requests.append((prompt, sampling_params,
                             DisaggregatedParams(request_type="context_only")))

            responses = send_requests_to_worker(requests, 0, intercomm)
            output = responses[0]
            print(f"Output: {output}")
            print(f"Output: {output[0].disaggregated_params}")
            assert output[0].disaggregated_params is not None
            print(f"Output: {output[0].disaggregated_params.request_type}")
            assert output[0].disaggregated_params.request_type == "context_only"
            assert output[0].token_ids[0] == reference.token_ids[0]
            assert len(output[0].token_ids) == 1

            generation_request_disagg_params = output[0].disaggregated_params
            generation_request_disagg_params.request_type = "generation_only"
            requests = []
            requests.append(
                (prompt, sampling_params, generation_request_disagg_params))

            responses = send_requests_to_worker(requests, 1, intercomm)
            output = responses[0]
            assert output[0].text == reference.text
            assert output[0].token_ids == reference.token_ids
            if gen_preemption:
                intercomm.send("GET_PREEMPTION_EVENTS", dest=1, tag=MPI_REQUEST)
                events = intercomm.recv(source=1, tag=MPI_RESULT)
                assert events["paused"] == 1
                assert events["resumed"] == 1
        finally:
            print("Sending termination request", flush=True)
            mpi_send_termination_request(intercomm)

            # Wait for all futures to complete
            print("Waiting for all workers to terminate. ", flush=True)
            for future in futures:
                future.result()
            print("All workers terminated.")


@skip_pre_hopper
@pytest.mark.parametrize("generation_overlap", [False, True])
def test_disaggregated_gen_preemption_greedy_parity(generation_overlap):
    verify_disaggregated("Qwen3-0.6B",
                         generation_overlap,
                         True,
                         "What is the capital of Germany?",
                         gen_preemption=True)


@skip_no_hopper
@pytest.mark.parametrize("model", ["DeepSeek-V3-Lite-fp8/fp8"])
@pytest.mark.parametrize("generation_overlap", [False, True])
@pytest.mark.parametrize("enable_cuda_graph", [False, True])
def test_disaggregated_simple_deepseek(model: str, generation_overlap: bool,
                                       enable_cuda_graph: bool) -> None:
    verify_disaggregated(model, generation_overlap, enable_cuda_graph,
                         "What is the capital of Germany?")


@skip_no_hopper
@pytest.mark.parametrize("model", ["Qwen3-8B-FP8"])
@pytest.mark.parametrize("generation_overlap", [False, True])
@pytest.mark.parametrize("enable_cuda_graph", [False, True])
def test_disaggregated_simple_qwen3(model: str, generation_overlap: bool,
                                    enable_cuda_graph: bool) -> None:
    verify_disaggregated(model, generation_overlap, enable_cuda_graph,
                         " What is the capital of China?")


@skip_pre_hopper
@pytest.mark.parametrize("model", ["DeepSeek-V3-Lite-fp8/fp8"])
@pytest.mark.parametrize("enable_cuda_graph", [False])
@pytest.mark.parametrize("generation_overlap", [False])
def test_disaggregated_llama_context_capacity(model, enable_cuda_graph,
                                              generation_overlap):
    # Test the case where the context worker capacity is exceeded and
    # needs to wait for the generation worker to complete.
    worker_pytorch_configs = []

    # Context worker
    worker_pytorch_configs.append(
        dict(
            disable_overlap_scheduler=True,
            cuda_graph_config=CudaGraphConfig() if enable_cuda_graph else None))

    # Generation worker
    worker_pytorch_configs.append(
        dict(
            disable_overlap_scheduler=not generation_overlap,
            cuda_graph_config=CudaGraphConfig() if enable_cuda_graph else None))

    kv_cache_configs = [
        KvCacheConfig(max_tokens=128, enable_block_reuse=False, dtype="auto")
        for _ in range(2)
    ]
    cache_transceiver_configs = [
        CacheTransceiverConfig(backend="DEFAULT") for _ in range(2)
    ]
    model_names = [model_path(model) for _ in range(2)]
    ranks = [0, 1]
    worker_args = list(
        zip(kv_cache_configs, cache_transceiver_configs, worker_pytorch_configs,
            model_names, ranks))

    port_name = mpi_publish_name()

    prompt = "European Union is a political and economic union of 27 countries. The European Union is headquartered in Brussels, Belgium. The first president of the European Union was Jean-Claude Juncker. The current president is Ursula von der Leyen. The European Union is a major economic and political entity."

    with mpi_worker_pool(env={
            **single_host_ucx_env(),
            "UCX_MM_ERROR_HANDLING": "y",
    }) as executor:
        futures = []
        worker_arg = None
        try:
            for worker_arg in worker_args:
                future = executor.submit(worker_entry_point, *worker_arg)
                futures.append(future)
        except Exception as e:
            print(f"Error in worker {worker_arg}: {e}")
            raise e

        intercomm = None
        try:
            print("Launched all the workers.")
            intercomm = mpi_initialize_intercomm(port_name)

            mpi_wait_for_workers_ready(intercomm)
            max_tokens = 25

            requests = []
            # Send 32 requests to make sure the context worker is saturated
            for _ in range(32):
                requests.append(
                    (prompt, SamplingParams(max_tokens=1, ignore_eos=True),
                     DisaggregatedParams(request_type="context_only")))

            intercomm.send(requests, dest=0, tag=MPI_REQUEST)

            for _ in range(len(requests)):
                output = intercomm.recv(source=0, tag=MPI_RESULT)
                assert output[0].disaggregated_params is not None
                assert output[
                    0].disaggregated_params.request_type == "context_only"
                assert len(output[0].token_ids) == 1

                generation_request_disagg_params = output[
                    0].disaggregated_params
                generation_request_disagg_params.request_type = "generation_only"
                requests = []
                requests.append((prompt,
                                 SamplingParams(max_tokens=max_tokens,
                                                ignore_eos=True),
                                 generation_request_disagg_params))

                intercomm.send(requests, dest=1, tag=MPI_REQUEST)
                output = intercomm.recv(source=1, tag=MPI_RESULT)

        except MPI.Exception as e:
            print(f"MPI Error")
            raise e
        finally:
            mpi_send_termination_request(intercomm)

            # Wait for all futures to complete
            for future in futures:
                future.result()
            print("All workers terminated.")


@skip_pre_hopper
@pytest.mark.parametrize("model", ["Qwen3-8B"])
@pytest.mark.parametrize("spec_dec_model_path", ["Qwen3-8B-eagle3"])
@pytest.mark.parametrize("generation_overlap", [False])
def test_disaggregated_spec_dec_batch_slot_limit(model, spec_dec_model_path,
                                                 generation_overlap):
    # Test whether the batch slots are properly released when using speculative decoding
    # with disaggregated serving.
    spec_dec_config = Eagle3DecodingConfig(
        speculative_model=model_path(spec_dec_model_path), max_draft_len=3)

    worker_pytorch_configs = []

    # Context worker
    worker_pytorch_configs.append(
        dict(disable_overlap_scheduler=True,
             speculative_config=spec_dec_config,
             max_batch_size=1))

    # Generation worker
    worker_pytorch_configs.append(
        dict(disable_overlap_scheduler=not generation_overlap,
             speculative_config=spec_dec_config,
             max_batch_size=1))

    kv_cache_configs = [
        KvCacheConfig(max_tokens=128,
                      enable_block_reuse=False,
                      free_gpu_memory_fraction=0.4) for _ in range(2)
    ]
    cache_transceiver_configs = [
        CacheTransceiverConfig(backend="DEFAULT") for _ in range(2)
    ]
    model_names = [model_path(model) for _ in range(2)]
    ranks = [0, 1]
    worker_args = list(
        zip(kv_cache_configs, cache_transceiver_configs, worker_pytorch_configs,
            model_names, ranks))

    port_name = mpi_publish_name()

    prompt = "What is the capital of Germany?"
    mpi_info = MPI.Info.Create()
    mpi_info.Set("oversubscribe", "true")
    worker_env = {
        **single_host_ucx_env(),
        "UCX_MM_ERROR_HANDLING": "y",
        "OMPI_MCA_rmaps_base_oversubscribe": "1",
    }
    with mpi_worker_pool(env=worker_env, mpi_info=mpi_info) as executor:
        futures = []
        worker_arg = None
        try:
            for worker_arg in worker_args:
                future = executor.submit(worker_entry_point, *worker_arg)
                futures.append(future)
        except Exception as e:
            print(f"Error in worker {worker_arg}: {e}")
            raise e

        intercomm = None
        try:
            print("Launched all the workers.")
            intercomm = mpi_initialize_intercomm(port_name)

            mpi_wait_for_workers_ready(intercomm)
            max_tokens = 25

            requests = []
            for _ in range(10):
                requests.append(
                    (prompt, SamplingParams(max_tokens=1, ignore_eos=True),
                     DisaggregatedParams(request_type="context_only")))

            intercomm.send(requests, dest=0, tag=MPI_REQUEST)

            for _ in range(len(requests)):
                output = intercomm.recv(source=0, tag=MPI_RESULT)
                assert output[0].disaggregated_params is not None
                assert output[
                    0].disaggregated_params.request_type == "context_only"
                assert len(output[0].token_ids) == 1

                generation_request_disagg_params = output[
                    0].disaggregated_params
                generation_request_disagg_params.request_type = "generation_only"
                requests = []
                requests.append((prompt,
                                 SamplingParams(max_tokens=max_tokens,
                                                ignore_eos=True),
                                 generation_request_disagg_params))

                intercomm.send(requests, dest=1, tag=MPI_REQUEST)
                output = intercomm.recv(source=1, tag=MPI_RESULT)

        except MPI.Exception as e:
            print(f"MPI Error")
            raise e
        finally:
            mpi_send_termination_request(intercomm)

            # Wait for all futures to complete
            for future in futures:
                future.result()
            print("All workers terminated.")


@pytest.mark.parametrize("model", ["Qwen3-8B"])
@pytest.mark.parametrize("spec_dec_model_path", ["Qwen3-8B-eagle3"])
def test_disaggregated_spec_dec_logprobs(model, spec_dec_model_path):
    """One-model speculative decoding scores every emitted token across the context/generation split.

    The context side scores the first token and hands it over in DisaggregatedParams; the generation side scores
    the rest. The result must equal an aggregated run of the same request: same tokens, the first logprob carried
    over unchanged, and the others within BF16 noise.

    The context and generation engines are separate processes (TP1 each, one-model Eagle3, KV transfer through the
    default cache transceiver) that share one GPU, as in the other tests of this file.
    """
    spec_dec_config = Eagle3DecodingConfig(
        speculative_model=model_path(spec_dec_model_path), max_draft_len=3)
    worker_pytorch_configs = [
        dict(disable_overlap_scheduler=True,
             speculative_config=spec_dec_config),
        dict(disable_overlap_scheduler=False,
             speculative_config=spec_dec_config),
    ]
    kv_cache_configs = [
        KvCacheConfig(max_tokens=512,
                      enable_block_reuse=False,
                      free_gpu_memory_fraction=0.4) for _ in range(2)
    ]
    cache_transceiver_configs = [
        CacheTransceiverConfig(backend="DEFAULT") for _ in range(2)
    ]
    model_names = [model_path(model) for _ in range(2)]
    worker_args = list(
        zip(kv_cache_configs, cache_transceiver_configs, worker_pytorch_configs,
            model_names, [0, 1]))

    port_name = mpi_publish_name()
    prompt = "What is the capital of Germany? Answer in one long sentence."
    max_tokens = 24
    sampling_params = SamplingParams(max_tokens=max_tokens,
                                     ignore_eos=True,
                                     top_k=1,
                                     logprobs=0,
                                     logprobs_simple_format=True)
    mpi_info = MPI.Info.Create()
    mpi_info.Set("oversubscribe", "true")
    worker_env = {
        **single_host_ucx_env(),
        "UCX_MM_ERROR_HANDLING": "y",
        "OMPI_MCA_rmaps_base_oversubscribe": "1",
    }
    with mpi_worker_pool(env=worker_env, mpi_info=mpi_info) as executor:
        futures = [
            executor.submit(worker_entry_point, *worker_arg)
            for worker_arg in worker_args
        ]
        intercomm = None
        try:
            intercomm = mpi_initialize_intercomm(port_name)
            mpi_wait_for_workers_ready(intercomm)

            reference = send_requests_to_worker(
                [(prompt, sampling_params, None)], 0, intercomm)[0][0]
            assert len(reference.logprobs) == len(reference.token_ids)

            ctx = send_requests_to_worker(
                [(prompt, sampling_params,
                  DisaggregatedParams(request_type="context_only"))], 0,
                intercomm)[0][0]
            params = ctx.disaggregated_params
            assert len(ctx.token_ids) == 1
            # The first token's logprob travels with it.
            assert params.first_gen_log_probs is not None
            first = float(params.first_gen_log_probs[0])
            assert first <= 0.0

            params.request_type = "generation_only"
            gen = send_requests_to_worker([(prompt, sampling_params, params)],
                                          1, intercomm)[0][0]
            assert gen.token_ids == reference.token_ids
            assert len(gen.logprobs) == len(gen.token_ids)
            assert gen.logprobs[0] == first
            diffs = [
                abs(a - b) for a, b in zip(gen.logprobs, reference.logprobs)
            ]
            assert max(diffs) < 0.5 and sum(diffs) / len(diffs) < 0.1, diffs
        finally:
            mpi_send_termination_request(intercomm)
            for future in futures:
                future.result()


@pytest.mark.parametrize("model", ["Qwen3-0.6B"])
@pytest.mark.parametrize("generation_overlap", [False, True])
def test_disaggregated_logprobs(model, generation_overlap):
    """Verify that logprobs propagate correctly from prefill to decode.

    Ensures first_gen_log_probs is carried in DisaggregatedParams
    so the generation_only worker receives one logprob per token.
    """
    worker_pytorch_configs = [
        dict(disable_overlap_scheduler=True),
        dict(disable_overlap_scheduler=not generation_overlap),
    ]

    kv_cache_configs = [KvCacheConfig(max_tokens=2048 * 8) for _ in range(2)]
    cache_transceiver_configs = [
        CacheTransceiverConfig(backend="DEFAULT") for _ in range(2)
    ]
    model_names = [model_path(model) for _ in range(2)]
    ranks = [0, 1]
    worker_args = list(
        zip(kv_cache_configs, cache_transceiver_configs, worker_pytorch_configs,
            model_names, ranks))

    port_name = mpi_publish_name()
    max_tokens = 10
    prompt = "What is the capital of Germany?"

    with mpi_worker_pool(env={
            **single_host_ucx_env(),
            "UCX_MM_ERROR_HANDLING": "y",
    }) as executor:
        futures = []
        worker_arg = None
        try:
            for worker_arg in worker_args:
                future = executor.submit(worker_entry_point, *worker_arg)
                futures.append(future)
        except Exception as e:
            print(f"Error in worker {worker_arg}: {e}")
            raise e

        intercomm = None
        try:
            intercomm = mpi_initialize_intercomm(port_name)
            mpi_wait_for_workers_ready(intercomm)

            # --- Context-only phase (prefill) with logprobs ---
            ctx_requests = [(prompt,
                             SamplingParams(max_tokens=max_tokens,
                                            ignore_eos=True,
                                            logprobs=1),
                             DisaggregatedParams(request_type="context_only"))]

            ctx_responses = send_requests_to_worker(ctx_requests, 0, intercomm)
            ctx_output = ctx_responses[0][0]

            assert ctx_output.disaggregated_params is not None
            assert ctx_output.disaggregated_params.request_type == "context_only"
            assert len(ctx_output.token_ids) == 1

            # The context phase must populate first_gen_log_probs.
            dp = ctx_output.disaggregated_params
            assert dp.first_gen_log_probs is not None, (
                "first_gen_log_probs should be populated by the context phase")
            assert len(dp.first_gen_log_probs) >= 1
            for lp_entry in dp.first_gen_log_probs:
                assert isinstance(lp_entry, dict)
                for token_id, logprob_obj in lp_entry.items():
                    assert isinstance(token_id, int)
                    assert logprob_obj.logprob <= 0.0, (
                        "Log probabilities must be non-positive")

            # --- Generation-only phase (decode) with logprobs ---
            dp.request_type = "generation_only"
            gen_requests = [(prompt,
                             SamplingParams(max_tokens=max_tokens,
                                            ignore_eos=True,
                                            logprobs=1), dp)]

            gen_responses = send_requests_to_worker(gen_requests, 1, intercomm)
            gen_output = gen_responses[0][0]

            # Without first_gen_log_probs propagation this either crashes
            # (AttributeError) or returns fewer logprobs than tokens.
            assert gen_output.logprobs is not None, (
                "Generation phase should return logprobs")
            assert len(gen_output.logprobs) == len(gen_output.token_ids), (
                f"Expected one logprob per token: got {len(gen_output.logprobs)}"
                f" logprobs for {len(gen_output.token_ids)} tokens")

            for pos_idx, lp_entry in enumerate(gen_output.logprobs):
                assert isinstance(
                    lp_entry, dict), (f"logprobs[{pos_idx}] should be a dict")
                for token_id, logprob_obj in lp_entry.items():
                    assert isinstance(token_id, int)
                    assert logprob_obj.logprob <= 0.0

        except Exception as e:
            print(f"Exception encountered: {e}", flush=True)
            raise e
        finally:
            mpi_send_termination_request(intercomm)
            for future in futures:
                future.result()


@pytest.mark.parametrize("model", ["Qwen3-0.6B"])
def test_disaggregated_cancel_gen_requests(model):
    # Test that cancelling generation requests on a saturated generation
    # worker completes without hangs or resource leaks.
    worker_pytorch_configs = []

    # Context worker
    worker_pytorch_configs.append(
        dict(disable_overlap_scheduler=True, cuda_graph_config=None))

    # Generation worker
    worker_pytorch_configs.append(dict(cuda_graph_config=None))

    kv_cache_configs = [
        KvCacheConfig(max_tokens=2048, enable_block_reuse=False)
        for _ in range(2)
    ]
    cache_transceiver_configs = [
        CacheTransceiverConfig(backend="DEFAULT") for _ in range(2)
    ]
    model_names = [model_path(model) for _ in range(2)]

    port_name = mpi_publish_name()

    prompt = "What is the capital of Germany?"
    num_requests = 16
    num_cancel = 8
    max_tokens = 50

    with mpi_worker_pool(env={
            **single_host_ucx_env(),
            "UCX_MM_ERROR_HANDLING": "y",
    }) as executor:
        futures = []
        try:
            futures.append(
                executor.submit(worker_entry_point, kv_cache_configs[0],
                                cache_transceiver_configs[0],
                                worker_pytorch_configs[0], model_names[0], 0))
            futures.append(
                executor.submit(worker_entry_point, kv_cache_configs[1],
                                cache_transceiver_configs[1],
                                worker_pytorch_configs[1], model_names[1], 1,
                                True))
        except Exception as e:
            print(f"Error submitting workers: {e}")
            raise e

        intercomm = None
        test_error = None
        try:
            print("Launched all workers.", flush=True)
            intercomm = mpi_initialize_intercomm(port_name)

            mpi_wait_for_workers_ready(intercomm)

            context_requests = []
            for _ in range(num_requests):
                context_requests.append(
                    (prompt, SamplingParams(max_tokens=1, ignore_eos=True),
                     DisaggregatedParams(request_type="context_only")))

            intercomm.send(context_requests, dest=0, tag=MPI_REQUEST)

            gen_requests = []
            for _ in range(num_requests):
                output = intercomm.recv(source=0, tag=MPI_RESULT)
                assert output[0].disaggregated_params is not None
                assert output[
                    0].disaggregated_params.request_type == "context_only"
                assert len(output[0].token_ids) == 1

                disagg_params = output[0].disaggregated_params
                disagg_params.request_type = "generation_only"
                gen_requests.append(
                    (prompt,
                     SamplingParams(max_tokens=max_tokens,
                                    ignore_eos=True), disagg_params))

            intercomm.send(gen_requests, dest=1, tag=MPI_REQUEST)

            num_started = intercomm.recv(source=1, tag=MPI_STARTED)
            assert num_started == num_requests
            print(f"Generation worker started {num_started} requests.")

            cancel_indices = list(range(num_cancel))
            intercomm.send(cancel_indices, dest=1, tag=MPI_CANCEL)
            print(f"Sent cancel for indices {cancel_indices}.")

            for i in range(num_requests):
                output = intercomm.recv(source=1, tag=MPI_RESULT)
                print(f"Received result {i}/{num_requests}.")

        except Exception as e:
            print(f"Exception encountered: {e}", flush=True)
            test_error = e
        finally:
            print("Sending termination request", flush=True)
            mpi_send_termination_request(intercomm)

            print("Waiting for all workers to terminate.", flush=True)
            for future in futures:
                try:
                    future.result()
                except Exception as e:
                    print(f"Worker failed: {e}", flush=True)
                    if test_error is None:
                        test_error = e
            print("All workers terminated.")
        if test_error is not None:
            raise test_error


@pytest.mark.parametrize("model", ["Qwen3-0.6B"])
@pytest.mark.parametrize("generation_overlap", [False, True])
def test_disaggregated_logits(model, generation_overlap):
    """Verify that generation logits propagate from prefill to decode in disagg."""
    worker_pytorch_configs = []

    # Context worker
    worker_pytorch_configs.append(dict(disable_overlap_scheduler=True))

    # Generation worker
    worker_pytorch_configs.append(
        dict(disable_overlap_scheduler=not generation_overlap))

    kv_cache_configs = [KvCacheConfig(max_tokens=2048 * 8) for _ in range(2)]
    cache_transceiver_configs = [
        CacheTransceiverConfig(backend="DEFAULT") for _ in range(2)
    ]
    model_names = [model_path(model) for _ in range(2)]
    ranks = [0, 1]
    worker_args = list(
        zip(kv_cache_configs, cache_transceiver_configs, worker_pytorch_configs,
            model_names, ranks))

    port_name = mpi_publish_name()

    prompt = "What is the capital of Germany?"
    max_tokens = 10

    with mpi_worker_pool(env={
            **single_host_ucx_env(),
            "UCX_MM_ERROR_HANDLING": "y",
    }) as executor:
        futures = []
        worker_arg = None
        try:
            for worker_arg in worker_args:
                future = executor.submit(worker_entry_point, *worker_arg)
                futures.append(future)
        except Exception as e:
            print(f"Error in worker {worker_arg}: {e}")
            raise e

        intercomm = None
        try:
            print("Launched all the workers.", flush=True)
            intercomm = mpi_initialize_intercomm(port_name)

            mpi_wait_for_workers_ready(intercomm)

            # --- Run aggregated request for reference ---
            agg_sp = SamplingParams(max_tokens=max_tokens,
                                    ignore_eos=True,
                                    return_generation_logits=True)
            agg_requests = [(prompt, agg_sp, None)]
            # Use context worker (rank 0) for aggregated request
            agg_responses = send_requests_to_worker(agg_requests, 0, intercomm)
            agg_output = agg_responses[0][0]
            agg_logits = agg_output.generation_logits
            assert agg_logits is not None, \
                "Aggregated request should produce generation_logits"
            print(f"Aggregated logits shape: {agg_logits.shape}")

            # --- Run disaggregated: context_only ---
            ctx_sp = SamplingParams(max_tokens=max_tokens,
                                    ignore_eos=True,
                                    return_generation_logits=True)
            ctx_requests = [(prompt, ctx_sp,
                             DisaggregatedParams(request_type="context_only"))]
            ctx_responses = send_requests_to_worker(ctx_requests, 0, intercomm)
            ctx_output = ctx_responses[0][0]
            dp = ctx_output.disaggregated_params

            assert dp is not None
            assert dp.request_type == "context_only"
            assert dp.first_gen_logits is not None, \
                "context_only should produce first_gen_logits"
            assert len(dp.first_gen_logits) > 0
            print(f"first_gen_logits[0] shape: {dp.first_gen_logits[0].shape}")

            # --- Run disaggregated: generation_only (non-streaming) ---
            dp.request_type = "generation_only"
            gen_sp = SamplingParams(max_tokens=max_tokens,
                                    ignore_eos=True,
                                    return_generation_logits=True)
            gen_requests = [(prompt, gen_sp, dp)]
            gen_responses = send_requests_to_worker(gen_requests, 1, intercomm)
            gen_output = gen_responses[0][0]
            gen_logits = gen_output.generation_logits

            assert gen_logits is not None, \
                "generation_only with first_gen_logits should produce " \
                "generation_logits"
            print(f"Disagg gen logits shape: {gen_logits.shape}, "
                  f"output tokens: {len(gen_output.token_ids)}")

            # Logits should cover all generated tokens (including the
            # first token whose logits were transferred from prefill).
            assert gen_logits.shape[0] == len(gen_output.token_ids), \
                (f"generation_logits length {gen_logits.shape[0]} != "
                 f"output token count {len(gen_output.token_ids)}")

            # --- Run disaggregated: generation_only (streaming) ---
            # Re-run context_only to get fresh disagg params.
            ctx_responses2 = send_requests_to_worker(ctx_requests, 0, intercomm)
            dp2 = ctx_responses2[0][0].disaggregated_params
            dp2.request_type = "generation_only"
            stream_sp = SamplingParams(max_tokens=max_tokens,
                                       ignore_eos=True,
                                       return_generation_logits=True)
            stream_requests = [(prompt, stream_sp, dp2, True)]
            stream_responses = send_requests_to_worker(stream_requests, 1,
                                                       intercomm)
            per_chunk_logits = stream_responses[0]
            print(f"Streaming per-chunk logits shapes: {per_chunk_logits}")
            assert len(per_chunk_logits) > 0, \
                "Expected at least one streaming chunk"
            assert per_chunk_logits[0] is not None, \
                ("First streaming chunk should have generation_logits "
                 "(first_gen_logits from prefill), but got None")

            # --- generation_only that its first token ends (max_tokens=1) ---
            # No decode step runs, so the response carries exactly the
            # transferred first token and its logits.
            ctx_responses3 = send_requests_to_worker(ctx_requests, 0, intercomm)
            dp3 = ctx_responses3[0][0].disaggregated_params
            dp3.request_type = "generation_only"
            single_sp = SamplingParams(max_tokens=1,
                                       ignore_eos=True,
                                       return_generation_logits=True)
            single_responses = send_requests_to_worker(
                [(prompt, single_sp, dp3)], 1, intercomm)
            single_output = single_responses[0][0]
            assert list(single_output.token_ids) == list(dp3.first_gen_tokens)
            assert single_output.finish_reason == "length"
            assert single_output.generation_logits is not None, \
                "max_tokens=1 generation_only should return the first token's logits"
            assert single_output.generation_logits.shape[0] == 1

            # --- generation_only whose first token is a stop token ---
            # The request stops by STOP_WORDS at that token, as aggregated
            # serving does: the stop token and its logits are trimmed, and no
            # decode step adds a token after it. ignore_eos would also drop
            # the stop words.
            ctx_responses4 = send_requests_to_worker(ctx_requests, 0, intercomm)
            dp4 = ctx_responses4[0][0].disaggregated_params
            dp4.request_type = "generation_only"
            first_token = dp4.first_gen_tokens[0]
            stop_sp = SamplingParams(max_tokens=max_tokens,
                                     ignore_eos=False,
                                     stop_token_ids=[first_token],
                                     return_generation_logits=True)
            stop_responses = send_requests_to_worker([(prompt, stop_sp, dp4)],
                                                     1, intercomm)
            stop_output = stop_responses[0][0]
            assert list(stop_output.token_ids) == []
            assert stop_output.finish_reason == "stop"
            assert stop_output.stop_reason == first_token
            assert stop_output.generation_logits.shape[0] == 0

        except Exception as e:
            print(f"Exception encountered: {e}", flush=True)
            raise e
        finally:
            print("Sending termination request", flush=True)
            mpi_send_termination_request(intercomm)

            print("Waiting for all workers to terminate. ", flush=True)
            for future in futures:
                future.result()
            print("All workers terminated.")


@pytest.mark.parametrize("model", ["Qwen3-0.6B"])
@pytest.mark.parametrize("generation_overlap", [False])
def test_arbitrary_kv_cache_transfer(model, generation_overlap):
    """Test KV cache transfer from the reuse tree.

    Flow:
    1. Worker 0 runs a normal generate to fill the KV cache reuse tree.
    2. Retrieve the data_transceiver_state from worker 0.
    3. Worker 1 sends a generation_only request using the state from step 2.
       The sender (worker 0) serves blocks directly from its reuse tree.
    """
    worker_pytorch_configs = []

    # Worker 0 (sender)
    worker_pytorch_configs.append(
        dict(disable_overlap_scheduler=True,
             cuda_graph_config=CudaGraphConfig()))

    # Worker 1 (receiver)
    worker_pytorch_configs.append(
        dict(disable_overlap_scheduler=not generation_overlap,
             cuda_graph_config=CudaGraphConfig()))

    kv_cache_configs = [
        KvCacheConfig(max_tokens=2048 * 8,
                      enable_block_reuse=True,
                      use_kv_cache_manager_v2=False) for _ in range(2)
    ]
    # Arbitrary transfer uses the C++ serialized DataTransceiverState protocol.
    cache_transceiver_configs = [
        CacheTransceiverConfig(backend="DEFAULT", transceiver_runtime="CPP")
        for _ in range(2)
    ]
    model_names = [model_path(model) for _ in range(2)]
    ranks = [0, 1]
    worker_args = list(
        zip(kv_cache_configs, cache_transceiver_configs, worker_pytorch_configs,
            model_names, ranks))

    port_name = mpi_publish_name()

    prompt = "What is the capital of Germany?"

    with mpi_worker_pool(env={
            **single_host_ucx_env(),
            "UCX_MM_ERROR_HANDLING": "y",
    }) as executor:
        futures = []
        worker_arg = None
        try:
            for worker_arg in worker_args:
                future = executor.submit(worker_entry_point, *worker_arg)
                futures.append(future)
        except Exception as e:
            print(f"Error in worker {worker_arg}: {e}")
            raise e

        intercomm = None
        try:
            print("Launched all the workers.", flush=True)
            intercomm = mpi_initialize_intercomm(port_name)

            mpi_wait_for_workers_ready(intercomm)

            # Normal generate on worker 0 to fill KV cache reuse tree
            print("Filling KV cache reuse tree on worker 0", flush=True)
            requests = [(prompt, SamplingParams(max_tokens=10,
                                                ignore_eos=True), None)]
            responses = send_requests_to_worker(requests, 0, intercomm)
            assert len(responses) == 1
            print(f"Worker 0 output: {responses[0][0].text}", flush=True)

            # Get data_transceiver_state from worker 0
            print("Getting data_transceiver_state from worker 0", flush=True)
            intercomm.send("GET_STATE", dest=0, tag=MPI_REQUEST)
            state = intercomm.recv(source=0, tag=MPI_RESULT)
            assert isinstance(state, bytes)
            assert len(state) > 0
            print(f"Got data_transceiver_state: {len(state)} bytes", flush=True)

            # generation_only on worker 1 using state from worker 0.
            # max_tokens=2 makes exactly one decode step run on the transferred
            # KV, so the test relies on the transfer delivering all prompt
            # tokens; with max_tokens=1 the first token alone ends the request
            # and no decode step reads the KV.
            print("Sending generation_only to worker 1", flush=True)
            DISAGG_REQ_ID = 42
            disagg_params = DisaggregatedParams(
                request_type="generation_only",
                opaque_state=state,
                first_gen_tokens=[0],
                disagg_request_id=DISAGG_REQ_ID,
            )
            requests = [(prompt, SamplingParams(max_tokens=2, ignore_eos=True),
                         disagg_params)]
            responses = send_requests_to_worker(requests, 1, intercomm)
            assert len(responses) == 1
            output = responses[0][0]
            print(f"Worker 1 output: {output.text}", flush=True)
            print(f"Worker 1 token_ids: {output.token_ids}", flush=True)
            assert len(output.token_ids) == 2, \
                "generation_only request should return max_tokens tokens"

            # Send a normal (non-disagg) request to worker 1 to verify
            # it still works properly after the KV cache transfer.
            print("Normal request on worker 1 after transfer", flush=True)
            requests = [(prompt, SamplingParams(max_tokens=10,
                                                ignore_eos=True), None)]
            responses = send_requests_to_worker(requests, 1, intercomm)
            assert len(responses) == 1
            output2 = responses[0][0]
            print(f"Worker 1 normal output: {output2.text}", flush=True)
            assert len(output2.token_ids) > 0, \
                "Normal request should produce output tokens after transfer"

            # Query cached_tokens from worker 1's normal request
            intercomm.send("GET_LAST_CACHED_TOKENS", dest=1, tag=MPI_REQUEST)
            cached1 = intercomm.recv(source=1, tag=MPI_RESULT)
            print(f"Worker 1 normal cached_tokens: {cached1}", flush=True)

            # Send a completely different prompt to worker 1 to confirm
            # cached_tokens is 0 when there is no reuse match.
            different_prompt = "Bonjour le monde, comment allez-vous aujourd'hui"
            print("Different prompt on worker 1 (no match expected)",
                  flush=True)
            requests = [(different_prompt,
                         SamplingParams(max_tokens=5, ignore_eos=True), None)]
            responses = send_requests_to_worker(requests, 1, intercomm)
            assert len(responses) == 1
            intercomm.send("GET_LAST_CACHED_TOKENS", dest=1, tag=MPI_REQUEST)
            cached2 = intercomm.recv(source=1, tag=MPI_RESULT)
            print(f"Worker 1 different prompt cached_tokens: {cached2}",
                  flush=True)
            # BOS token may be shared, so at most 1 cached token is expected
            assert cached2 <= 1, \
                f"Expected at most 1 cached token for unrelated prompt, got {cached2}"
            assert cached2 < cached1, \
                "Unrelated prompt should have fewer cached tokens than transferred prompt"

        except Exception as e:
            print(f"Exception encountered: {e}", flush=True)
            raise
        finally:
            print("Sending termination request", flush=True)
            mpi_send_termination_request(intercomm)

            print("Waiting for all workers to terminate. ", flush=True)
            for future in futures:
                future.result()
            print("All workers terminated.")


@pytest.mark.parametrize("model", ["Qwen3-0.6B"])
@pytest.mark.parametrize("generation_overlap", [False])
def test_arbitrary_kv_cache_transfer_missing_blocks(model, generation_overlap):
    """Test that missing-block transfers fail.

    When the receiver asks for blocks that don't exist on the sender,
    the sender must notify the receiver so the request surfaces a
    clear error instead of waiting for the hang detector.

    Flow:
    1. Worker 0 (sender) keeps an EMPTY KV cache reuse tree (no prior
       generate call). Its reuse tree therefore has no blocks matching
       any prompt the receiver might request.
    2. Retrieve the data_transceiver_state from worker 0.
    3. Worker 1 (receiver) sends a generation_only request using that
       state. The sender attempts to look up the receiver's prompt
       blocks in its empty reuse tree and fails with
       "Couldn't find the requested block in the reuse tree".
    4. The receiver surfaces the failure as an error string.
    """
    worker_pytorch_configs = []

    # Worker 0 (sender)
    worker_pytorch_configs.append(
        dict(disable_overlap_scheduler=True,
             cuda_graph_config=CudaGraphConfig()))

    # Worker 1 (receiver)
    worker_pytorch_configs.append(
        dict(disable_overlap_scheduler=not generation_overlap,
             cuda_graph_config=CudaGraphConfig()))

    kv_cache_configs = [
        KvCacheConfig(max_tokens=2048 * 8,
                      enable_block_reuse=True,
                      use_kv_cache_manager_v2=False) for _ in range(2)
    ]
    # Arbitrary transfer uses the C++ serialized DataTransceiverState protocol.
    cache_transceiver_configs = [
        CacheTransceiverConfig(backend="DEFAULT", transceiver_runtime="CPP")
        for _ in range(2)
    ]
    model_names = [model_path(model) for _ in range(2)]
    ranks = [0, 1]
    worker_args = list(
        zip(kv_cache_configs, cache_transceiver_configs, worker_pytorch_configs,
            model_names, ranks))

    port_name = mpi_publish_name()

    prompt = "What is the capital of Germany?"

    with mpi_worker_pool(env={
            **single_host_ucx_env(),
            "UCX_MM_ERROR_HANDLING": "y",
    }) as executor:
        futures = []
        worker_arg = None
        try:
            for worker_arg in worker_args:
                future = executor.submit(worker_entry_point, *worker_arg)
                futures.append(future)
        except Exception as e:
            print(f"Error in worker {worker_arg}: {e}")
            raise e

        intercomm = None
        try:
            print("Launched all the workers.", flush=True)
            intercomm = mpi_initialize_intercomm(port_name)

            mpi_wait_for_workers_ready(intercomm)

            # Get state from worker 0
            print("Getting data_transceiver_state from empty worker 0",
                  flush=True)
            intercomm.send("GET_STATE", dest=0, tag=MPI_REQUEST)
            state = intercomm.recv(source=0, tag=MPI_RESULT)
            assert isinstance(state, bytes)
            assert len(state) > 0
            print(f"Got data_transceiver_state: {len(state)} bytes", flush=True)

            # generation_only on worker 1 — sender has no blocks to serve.
            print("Sending generation_only to worker 1 (sender has no blocks)",
                  flush=True)
            DISAGG_REQ_ID = 43
            disagg_params = DisaggregatedParams(
                request_type="generation_only",
                opaque_state=state,
                first_gen_tokens=[0],
                disagg_request_id=DISAGG_REQ_ID,
            )
            requests = [(prompt, SamplingParams(max_tokens=10, ignore_eos=True),
                         disagg_params)]
            responses = send_requests_to_worker(requests, 1, intercomm)
            assert len(responses) == 1
            response = responses[0]
            print(f"Worker 1 response: {response}", flush=True)
            assert isinstance(response, str), \
                f"Expected error string when sender has no blocks, got: {response!r}"
            assert "cache transfer" in response.lower(), \
                f"Expected cache-transfer error, got: {response!r}"

            # Verify worker 1 still works for normal (non-disagg) requests
            # after the failed transfer attempt.
            print("Normal request on worker 1 after failed transfer",
                  flush=True)
            requests = [(prompt, SamplingParams(max_tokens=10,
                                                ignore_eos=True), None)]
            responses = send_requests_to_worker(requests, 1, intercomm)
            assert len(responses) == 1
            output = responses[0][0]
            print(f"Worker 1 normal output: {output.text}", flush=True)
            assert len(output.token_ids) > 0, \
                "Worker 1 should still serve normal requests after failed transfer"

        except Exception as e:
            print(f"Exception encountered: {e}", flush=True)
            raise
        finally:
            print("Sending termination request", flush=True)
            mpi_send_termination_request(intercomm)

            print("Waiting for all workers to terminate. ", flush=True)
            for future in futures:
                future.result()
            print("All workers terminated.")


if __name__ == "__main__":
    pytest.main()
