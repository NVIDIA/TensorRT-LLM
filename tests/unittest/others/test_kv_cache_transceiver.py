# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import multiprocessing
import os
import subprocess
import sys
import textwrap
import time
import uuid
import weakref
from pathlib import Path

import pytest
import torch

# Force a deterministic UCX/NIXL config regardless of what the cluster/CI
# injects; see disaggregated/test_kv_transfer.py for the full rationale.
os.environ["UCX_TLS"] = "^ib,gdr_copy"
os.environ["TRTLLM_NIXL_NUM_THREADS"] = "1"

import tensorrt_llm
import tensorrt_llm.bindings
import tensorrt_llm.bindings.executor as trtllm
from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import \
    create_kv_cache_transceiver
from tensorrt_llm._torch.distributed import Distributed
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import \
    CppMambaHybridCacheManager
from tensorrt_llm._torch.pyexecutor.llm_request import (LlmRequest,
                                                        LlmRequestState)
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.sampling_params import SamplingParams

AttentionTypeCpp = tensorrt_llm.bindings.internal.batch_manager.AttentionType
CacheTypeCpp = tensorrt_llm.bindings.internal.batch_manager.CacheType
LlmRequestType = tensorrt_llm.bindings.internal.batch_manager.LlmRequestType
DataType = tensorrt_llm.bindings.DataType
DEFAULT_KV_TRANSFER_TIMEOUT_S = (
    CacheTransceiverConfig.model_fields["kv_transfer_timeout_ms"].default /
    1000.0)
KV_TRANSFER_COMPLETION_MARGIN_S = 10.0


def create_kv_cache_manager(mapping,
                            dtype,
                            max_tokens=256,
                            max_seq_len=256,
                            max_batch_size=1,
                            attention_type=AttentionTypeCpp.DEFAULT,
                            enable_block_reuse=False):
    # MLA blocks hold one latent plane, as the production allocator lays them
    # out; other attention types hold a K and a V plane.
    cache_type = (CacheTypeCpp.SELFKONLY if attention_type
                  == AttentionTypeCpp.MLA else CacheTypeCpp.SELF)
    kv_cache_config = trtllm.KvCacheConfig(
        max_tokens=max_tokens, enable_block_reuse=enable_block_reuse)
    return KVCacheManager(kv_cache_config,
                          cache_type,
                          num_layers=1,
                          num_kv_heads=1,
                          head_dim=1,
                          tokens_per_block=8,
                          max_seq_len=max_seq_len,
                          max_batch_size=max_batch_size,
                          mapping=mapping,
                          dtype=dtype)


def fill_kv_cache_buffer(kv_cache_manager):
    with torch.no_grad():
        buffer = kv_cache_manager.get_buffers(0)
        random_values = torch.rand(buffer.shape,
                                   dtype=torch.float32,
                                   device=buffer.device)
        buffer.copy_(random_values)


def wait_for_transfer_completion(poll_fn,
                                 is_done_fn,
                                 timeout_s=DEFAULT_KV_TRANSFER_TIMEOUT_S +
                                 KV_TRANSFER_COMPLETION_MARGIN_S):
    """Poll until KV cache transfer completes or timeout expires.

    Args:
        poll_fn: Callable invoked each loop to drive transfer progress.
        is_done_fn: Callable returning True when transfer is complete.
        timeout_s: Seconds to wait before asserting failure.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        poll_fn()
        if is_done_fn():
            return
        time.sleep(0.01)
    poll_fn()
    assert is_done_fn(), "Timed out waiting for KV cache transfer completion"


def shutdown_transceivers(*transceivers):
    for transceiver in transceivers:
        transceiver.shutdown()


def get_context_completed_request_id(request, transceiver_runtime):
    if transceiver_runtime == "PYTHON":
        assert request.py_disaggregated_params is not None
        disagg_request_id = request.py_disaggregated_params.disagg_request_id
        assert disagg_request_id is not None
        return disagg_request_id
    return request.py_request_id


@pytest.fixture(scope="function")
def ctx_gen_kv_cache_dtype(request):
    if request.param == "ctx_fp8_gen_fp8":
        return DataType.FP8, DataType.FP8
    elif request.param == "ctx_fp16_gen_fp16":
        return DataType.HALF, DataType.HALF
    else:
        raise ValueError(f"Invalid config: {request.param}")


@pytest.mark.parametrize("wrapper_library", [
    pytest.param(library, id=library.name)
    for library in sorted((Path(tensorrt_llm.__file__).parent /
                           "libs").glob("libtensorrt_llm_*_wrapper.so"))
])
def test_cache_transceiver_wrapper_load_and_exit(wrapper_library: Path) -> None:
    # Match the package's torch-first loading of wheel-provided CUDA/NCCL
    # dependencies, then run static destructors in a fresh process.
    result = subprocess.run([
        sys.executable,
        "-c",
        textwrap.dedent("""
            import ctypes
            import os
            import resource
            import sys

            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            import torch

            host = ctypes.CDLL(sys.argv[1], mode=os.RTLD_GLOBAL | os.RTLD_NOW)
            try:
                wrapper = ctypes.CDLL(sys.argv[2], mode=os.RTLD_LOCAL | os.RTLD_NOW)
            except OSError as error:
                missing_runtime = (
                    "libtransfer_engine.so: cannot open shared object file: "
                    "No such file or directory"
                )
                if (os.path.basename(sys.argv[2]) == "libtensorrt_llm_mooncake_wrapper.so"
                        and str(error) == missing_runtime):
                    # Mooncake's C API runtime is optional at package import time.
                    sys.exit(77)
                raise
            """),
        wrapper_library.parent / "libtensorrt_llm.so",
        wrapper_library,
    ],
                            capture_output=True,
                            text=True,
                            timeout=30)
    if result.returncode == 77:
        pytest.skip(
            "Mooncake C API runtime not installed (libtransfer_engine.so)")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.timeout(120)
# Transfer code dispatches on element size, not dtype: one 1-byte and one
# 2-byte dtype cover it.
@pytest.mark.parametrize("ctx_gen_kv_cache_dtype",
                         ["ctx_fp8_gen_fp8", "ctx_fp16_gen_fp16"],
                         ids=["ctx_fp8_gen_fp8", "ctx_fp16_gen_fp16"],
                         indirect=True)
@pytest.mark.parametrize("attention_type",
                         [AttentionTypeCpp.DEFAULT, AttentionTypeCpp.MLA],
                         ids=["mha", "mla"])
@pytest.mark.parametrize("backend_runtime", [("NIXL", None), ("UCX", None)],
                         ids=["NIXL", "UCX"])
def test_kv_cache_transceiver_single_process(ctx_gen_kv_cache_dtype,
                                             attention_type, backend_runtime):
    backend, transceiver_runtime = backend_runtime
    tensorrt_llm.logger.set_level("info")
    # Init kv_cache manager and cache transceiver
    mapping = Mapping(world_size=1, rank=0)
    ctx_kv_cache_dtype, gen_kv_cache_dtype = ctx_gen_kv_cache_dtype
    kv_cache_manager_ctx = create_kv_cache_manager(
        mapping, ctx_kv_cache_dtype, attention_type=attention_type)
    kv_cache_manager_gen = create_kv_cache_manager(
        mapping, gen_kv_cache_dtype, attention_type=attention_type)

    cache_transceiver_config = CacheTransceiverConfig(
        backend=backend,
        transceiver_runtime=transceiver_runtime,
        max_tokens_in_buffer=512)
    dist = Distributed.get(mapping)
    kv_cache_transceiver_ctx = create_kv_cache_transceiver(
        mapping, dist, kv_cache_manager_ctx, attention_type,
        cache_transceiver_config)

    kv_cache_transceiver_gen = create_kv_cache_transceiver(
        mapping, dist, kv_cache_manager_gen, attention_type,
        cache_transceiver_config)

    try:
        planes_per_block = 1 if attention_type == AttentionTypeCpp.MLA else 2
        assert kv_cache_manager_ctx.get_buffers(0).shape[1] == planes_per_block
        fill_kv_cache_buffer(kv_cache_manager_ctx)

        # init ctx request
        sampling_params = SamplingParams()
        ctx_request = LlmRequest(
            request_id=0,
            max_new_tokens=1,
            input_tokens=list(range(256)),
            sampling_config=tensorrt_llm.bindings.SamplingConfig(
                sampling_params._get_sampling_config()),
            is_streaming=False,
            llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY)

        if transceiver_runtime == "PYTHON":
            disaggregated_params = tensorrt_llm.DisaggregatedParams(
                request_type="context_only",
                disagg_request_id=uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF)
            ctx_request.py_disaggregated_params = disaggregated_params

        kv_cache_manager_ctx.impl.add_sequence_batch(
            [(ctx_request.py_request_id, ctx_request.prompt_len, 1)],
            [ctx_request])
        # send ctx request
        kv_cache_transceiver_ctx.respond_and_send_async(ctx_request)

        # init gen request
        gen_request = LlmRequest(
            request_id=0,
            max_new_tokens=1,
            input_tokens=list(range(256)),
            sampling_config=tensorrt_llm.bindings.SamplingConfig(
                sampling_params._get_sampling_config()),
            is_streaming=False,
            llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
            context_phase_params=ctx_request.context_phase_params)

        if transceiver_runtime == "PYTHON":
            disaggregated_params = tensorrt_llm.DisaggregatedParams(
                request_type="generation_only",
                disagg_request_id=ctx_request.py_disaggregated_params.
                disagg_request_id,
                ctx_request_id=ctx_request.request_id,
                ctx_dp_rank=ctx_request.context_phase_params.ctx_dp_rank,
                ctx_info_endpoint=ctx_request.context_phase_params.
                disagg_info_endpoint,
                first_gen_tokens=ctx_request.context_phase_params.
                first_gen_tokens,
                draft_tokens=ctx_request.context_phase_params.draft_tokens)

            gen_request.py_disaggregated_params = disaggregated_params

        kv_cache_manager_gen.impl.add_sequence_batch(
            [(gen_request.py_request_id, gen_request.prompt_len, 1)],
            [gen_request])
        # send gen request
        kv_cache_transceiver_gen.request_and_receive_async(gen_request)

        completed_ctx_ids = set()

        def poll_transfers():
            completed, failed = (
                kv_cache_transceiver_ctx.check_context_transfer_status(1))
            assert failed == []
            completed_ctx_ids.update(completed)
            kv_cache_transceiver_gen.check_gen_transfer_status(1)

        expected_ctx_id = get_context_completed_request_id(
            ctx_request, transceiver_runtime)

        def transfers_done():
            return (expected_ctx_id in completed_ctx_ids and gen_request.state
                    == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE)

        wait_for_transfer_completion(poll_transfers, transfers_done)

        assert torch.equal(
            kv_cache_manager_gen.get_buffers(0),
            kv_cache_manager_ctx.get_buffers(0)), "different kv-cache values"
    finally:
        shutdown_transceivers(kv_cache_transceiver_gen,
                              kv_cache_transceiver_ctx)


@pytest.mark.timeout(40)
def test_cpp_nixl_hybrid_receive_counts_attention_and_recurrent_bytes():
    mapping = Mapping(world_size=1, rank=0)
    dist = Distributed.get(mapping)

    def manager():
        return CppMambaHybridCacheManager(
            mamba_d_state=8,
            mamba_d_conv=4,
            mamba_num_heads=4,
            mamba_n_groups=1,
            mamba_head_dim=8,
            mamba_num_layers=1,
            mamba_layer_mask=[True, False],
            mamba_cache_dtype=torch.float16,
            mamba_ssm_cache_dtype=torch.float16,
            kv_cache_config=KvCacheConfig(max_tokens=512,
                                          enable_block_reuse=False),
            kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.
            CacheType.SELF,
            num_layers=1,
            num_kv_heads=4,
            head_dim=64,
            tokens_per_block=32,
            max_seq_len=128,
            max_batch_size=1,
            mapping=mapping,
            dtype=DataType.HALF,
            layer_mask=[False, True],
        )

    context, generation = manager(), manager()
    config = CacheTransceiverConfig(backend="NIXL",
                                    transceiver_runtime="CPP",
                                    max_tokens_in_buffer=128)
    sampling_config = tensorrt_llm.bindings.SamplingConfig(
        SamplingParams()._get_sampling_config())

    def request(cache, direction, context_phase_params=None):
        req = LlmRequest(
            request_id=1,
            max_new_tokens=1,
            input_tokens=list(range(32)),
            sampling_config=sampling_config,
            is_streaming=False,
            llm_request_type=direction,
            context_phase_params=context_phase_params,
        )
        cache.impl.add_sequence_batch([(req.py_request_id, req.prompt_len, 1)],
                                      [req])
        return req

    sender = create_kv_cache_transceiver(mapping, dist, context,
                                         AttentionTypeCpp.DEFAULT, config,
                                         context)
    receiver = None
    try:
        receiver = create_kv_cache_transceiver(mapping, dist, generation,
                                               AttentionTypeCpp.DEFAULT, config,
                                               generation)
        ctx = request(context, LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY)
        ctx_attention = context.get_buffers(1)
        gen_attention = generation.get_buffers(1)
        ctx_attention.fill_(2)
        gen_attention.zero_()
        context.all_ssm_states.fill_(3)
        context.all_conv_states.fill_(4)
        torch.cuda.synchronize()
        sender.respond_and_send_async(ctx)
        gen = request(generation,
                      LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
                      ctx.context_phase_params)
        receiver.request_and_receive_sync(gen)
        assert gen.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
        assert (gen_attention == 2).any().item()
        assert (generation.all_ssm_states == 3).any().item()
        assert (generation.all_conv_states == 4).any().item()
        attention_bytes = ctx_attention[0].numel() * ctx_attention.element_size(
        )
        recurrent_bytes = context.ssm_bytes + context.conv_bytes
        assert gen.kv_cache_transfer_local_size == attention_bytes + recurrent_bytes
        assert not sender.check_context_transfer_status(1).error_request_ids
    finally:
        if receiver is not None:
            receiver.shutdown()
        sender.shutdown()


def _run_cpp_nixl_sync_transfer_stress():
    """Exercise repeated empty-to-nonempty sender transitions in a child."""
    request_count = 64
    prompt_len = 16
    mapping = Mapping(world_size=1, rank=0)
    dist = Distributed.get(mapping)
    manager_kwargs = {
        "max_tokens": request_count * prompt_len * 2,
        # This test validates transfer only, so no decode capacity is needed.
        "max_seq_len": prompt_len,
        "max_batch_size": request_count,
    }
    kv_cache_manager_ctx = create_kv_cache_manager(mapping, DataType.HALF,
                                                   **manager_kwargs)
    kv_cache_manager_gen = create_kv_cache_manager(mapping, DataType.HALF,
                                                   **manager_kwargs)
    cache_transceiver_config = CacheTransceiverConfig(backend="NIXL",
                                                      transceiver_runtime="CPP",
                                                      max_tokens_in_buffer=512)
    transceiver_ctx = create_kv_cache_transceiver(mapping, dist,
                                                  kv_cache_manager_ctx,
                                                  AttentionTypeCpp.DEFAULT,
                                                  cache_transceiver_config)
    transceiver_gen = create_kv_cache_transceiver(mapping, dist,
                                                  kv_cache_manager_gen,
                                                  AttentionTypeCpp.DEFAULT,
                                                  cache_transceiver_config)

    try:
        sampling_config = tensorrt_llm.bindings.SamplingConfig(
            SamplingParams()._get_sampling_config())
        ctx_requests = [
            LlmRequest(
                request_id=request_id,
                max_new_tokens=1,
                input_tokens=list(range(prompt_len)),
                sampling_config=sampling_config,
                is_streaming=False,
                llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY)
            for request_id in range(request_count)
        ]
        kv_cache_manager_ctx.impl.add_sequence_batch(
            [(request.py_request_id, request.prompt_len, 1)
             for request in ctx_requests], ctx_requests)
        fill_kv_cache_buffer(kv_cache_manager_ctx)

        transceiver_ctx.respond_and_send_async(ctx_requests[0])
        completed_ctx_ids = set()

        def poll_context_transfers():
            completed, failed = transceiver_ctx.check_context_transfer_status(1)
            assert failed == [], f"context transfers failed: {failed}"
            completed_ctx_ids.update(completed)

        for request_index, ctx_request in enumerate(ctx_requests):
            gen_request = LlmRequest(
                request_id=request_index,
                max_new_tokens=1,
                input_tokens=list(range(prompt_len)),
                sampling_config=sampling_config,
                is_streaming=False,
                llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
                context_phase_params=ctx_request.context_phase_params)
            kv_cache_manager_gen.impl.add_sequence_batch(
                [(gen_request.py_request_id, gen_request.prompt_len, 1)],
                [gen_request])

            transceiver_gen.request_and_receive_sync(gen_request)

            # Queue the next response immediately so its insertion can overlap
            # the previous response's sender-side cleanup.
            if request_index + 1 < request_count:
                transceiver_ctx.respond_and_send_async(
                    ctx_requests[request_index + 1])

            assert (gen_request.state ==
                    LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE)

            ctx_block_ids = kv_cache_manager_ctx.get_cache_indices(ctx_request)
            gen_block_ids = kv_cache_manager_gen.get_cache_indices(gen_request)
            assert torch.equal(
                kv_cache_manager_ctx.get_unique_primary_pool()[ctx_block_ids],
                kv_cache_manager_gen.get_unique_primary_pool()[gen_block_ids],
            ), f"different KV-cache values for request {request_index}"

            expected_ctx_id = ctx_request.py_request_id
            wait_for_transfer_completion(poll_context_transfers,
                                         lambda request_id=expected_ctx_id:
                                         request_id in completed_ctx_ids)
    finally:
        shutdown_transceivers(transceiver_gen, transceiver_ctx)


@pytest.mark.timeout(150)
def test_cpp_nixl_sync_transfer_stress():
    """C++ NIXL sync transfers must not lose sender wakeups between requests."""
    process = multiprocessing.get_context("spawn").Process(
        target=_run_cpp_nixl_sync_transfer_stress,
        name="cpp-nixl-sync-transfer-stress")
    process.start()
    process.join(timeout=120)
    try:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
            pytest.fail("C++ NIXL synchronous KV transfer stress test hung")
        assert process.exitcode == 0, (
            f"C++ NIXL synchronous KV transfer child exited with "
            f"code {process.exitcode}")
    finally:
        process.close()


@pytest.mark.timeout(120)
def test_reuse_tree_transfer_honors_cache_salt():
    """A reuse-tree transfer on the C++ transceiver matches the cache salt.

    KV cache manager V1 with block and partial reuse on the source: the
    sender finds the blocks in the reuse tree, where the cache salt is part
    of the key. A generation request that names a context request gets that
    request's blocks, whatever its own salt is. One that names no request
    gets stored blocks only with their salt.
    """
    mapping = Mapping(world_size=1, rank=0)
    dist = Distributed.get(mapping)
    kv_cache_manager_ctx = create_kv_cache_manager(mapping,
                                                   DataType.HALF,
                                                   max_batch_size=2,
                                                   enable_block_reuse=True)
    assert kv_cache_manager_ctx.enable_partial_reuse
    # Reuse is off on the generation worker, as for media without an identity.
    kv_cache_manager_gen = create_kv_cache_manager(mapping,
                                                   DataType.HALF,
                                                   max_batch_size=4)
    config = CacheTransceiverConfig(backend="DEFAULT",
                                    transceiver_runtime="CPP",
                                    max_tokens_in_buffer=512)
    transceiver_ctx = create_kv_cache_transceiver(mapping, dist,
                                                  kv_cache_manager_ctx,
                                                  AttentionTypeCpp.DEFAULT,
                                                  config)
    transceiver_gen = create_kv_cache_transceiver(mapping, dist,
                                                  kv_cache_manager_gen,
                                                  AttentionTypeCpp.DEFAULT,
                                                  config)
    sampling_config = tensorrt_llm.bindings.SamplingConfig(
        SamplingParams()._get_sampling_config())
    received = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE

    def add_request(manager,
                    request_id,
                    request_type,
                    cache_salt,
                    context_phase_params=None):
        request = LlmRequest(
            request_id=request_id,
            max_new_tokens=1,
            # Every request has the same tokens: two full blocks and a
            # partial one.
            input_tokens=list(range(20)),
            sampling_config=sampling_config,
            is_streaming=False,
            llm_request_type=request_type,
            context_phase_params=context_phase_params,
            cache_salt=cache_salt)
        manager.impl.add_sequence_batch(
            [(request.py_request_id, request.prompt_len, 1)], [request])
        return request

    def blocks(manager, request):
        return manager.get_unique_primary_pool()[manager.get_cache_indices(
            request)]

    try:
        fill_kv_cache_buffer(kv_cache_manager_ctx)
        ctx_requests = []
        for request_id, salt in enumerate(("private-0", "caller-1")):
            ctx_request = add_request(
                kv_cache_manager_ctx, request_id,
                LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY, salt)
            # As after prefill: with the first generated token appended, the
            # executor stores and pins the whole prompt before it sends.
            ctx_request.context_current_position = ctx_request.prompt_len
            ctx_request.add_new_token(0, 0)
            kv_cache_manager_ctx.store_blocks_for_reuse(ctx_request, True)
            transceiver_ctx.respond_and_send_async(ctx_request)
            ctx_requests.append(ctx_request)

        # Request 0: each worker gave the request its own private salt.
        # Request 1: the caller sent one salt to both workers.
        gen_requests = [
            add_request(kv_cache_manager_gen, ctx_request.py_request_id,
                        LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY, salt,
                        ctx_request.context_phase_params)
            for ctx_request, salt in zip(ctx_requests, ("private-gen",
                                                        "caller-1"))
        ]
        for gen_request in gen_requests:
            transceiver_gen.request_and_receive_async(gen_request)

        completed_ctx_ids = set()

        def poll_transfers():
            completed, failed = transceiver_ctx.check_context_transfer_status(1)
            assert failed == [], f"context transfers failed: {failed}"
            completed_ctx_ids.update(completed)
            transceiver_gen.check_gen_transfer_status(1)

        wait_for_transfer_completion(
            poll_transfers,
            lambda: len(completed_ctx_ids) == len(ctx_requests) and all(
                gen_request.state == received for gen_request in gen_requests))

        # Same tokens under two salts: each transfer delivers the blocks of
        # the context request it names.
        for ctx_request, gen_request, other in zip(ctx_requests, gen_requests,
                                                   reversed(ctx_requests)):
            got = blocks(kv_cache_manager_gen, gen_request)
            assert torch.equal(got, blocks(kv_cache_manager_ctx, ctx_request))
            assert not torch.equal(got, blocks(kv_cache_manager_ctx, other))

        # Without a context request the sender reads the reuse tree by the
        # requested key: only the salt of the stored blocks finds them.
        state = transceiver_ctx.get_data_transceiver_state()
        for request_id, (salt, found) in enumerate(
            (("private-0", True), (None, False)), start=len(ctx_requests)):
            gen_request = add_request(
                kv_cache_manager_gen, request_id,
                LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY, salt,
                trtllm.ContextPhaseParams([], request_id, state, None, None,
                                          None))
            transceiver_gen.request_and_receive_async(gen_request)
            wait_for_transfer_completion(
                lambda: transceiver_gen.check_gen_transfer_status(1),
                lambda: gen_request.state in
                (received, LlmRequestState.DISAGG_TRANS_ERROR))
            assert (gen_request.state == received) == found, salt
            assert torch.equal(blocks(kv_cache_manager_gen, gen_request),
                               blocks(kv_cache_manager_ctx,
                                      ctx_requests[0])) == found, salt
    finally:
        shutdown_transceivers(transceiver_gen, transceiver_ctx)


@pytest.mark.timeout(120)
def test_cancel_request_in_transmission():
    # Init kv_cache manager and cache transceiver
    mapping = Mapping(world_size=1, rank=0)
    dist = Distributed.get(mapping)
    ctx_kv_cache_dtype, gen_kv_cache_dtype = DataType.HALF, DataType.HALF
    kv_cache_manager_ctx = create_kv_cache_manager(mapping, ctx_kv_cache_dtype)
    kv_cache_manager_gen = create_kv_cache_manager(mapping, gen_kv_cache_dtype)

    cache_transceiver_config = CacheTransceiverConfig(backend="DEFAULT",
                                                      transceiver_runtime="CPP",
                                                      max_tokens_in_buffer=512)

    kv_cache_transceiver_ctx = create_kv_cache_transceiver(
        mapping, dist, kv_cache_manager_ctx, AttentionTypeCpp.DEFAULT,
        cache_transceiver_config)

    kv_cache_transceiver_gen = create_kv_cache_transceiver(
        mapping, dist, kv_cache_manager_gen, AttentionTypeCpp.DEFAULT,
        cache_transceiver_config)
    assert kv_cache_transceiver_ctx is not None
    assert kv_cache_transceiver_gen is not None

    fill_kv_cache_buffer(kv_cache_manager_ctx)

    # init ctx request
    sampling_params = SamplingParams()
    ctx_request = LlmRequest(
        request_id=0,
        max_new_tokens=1,
        input_tokens=list(range(256)),
        sampling_config=tensorrt_llm.bindings.SamplingConfig(
            sampling_params._get_sampling_config()),
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY)

    kv_cache_manager_ctx.impl.add_sequence_batch(
        [(ctx_request.py_request_id, ctx_request.prompt_len, 1)], [ctx_request])
    # send ctx request
    kv_cache_transceiver_ctx.respond_and_send_async(ctx_request)

    # wait for ctx request to be sent
    time.sleep(2)

    # cancel ctx request
    is_cancelled = kv_cache_transceiver_ctx.cancel_request(ctx_request)
    assert is_cancelled

    # init gen request
    gen_request = LlmRequest(
        request_id=0,
        max_new_tokens=1,
        input_tokens=list(range(256)),
        sampling_config=tensorrt_llm.bindings.SamplingConfig(
            sampling_params._get_sampling_config()),
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
        context_phase_params=ctx_request.context_phase_params)

    kv_cache_manager_gen.impl.add_sequence_batch(
        [(gen_request.py_request_id, gen_request.prompt_len, 1)], [gen_request])
    # send gen request
    kv_cache_transceiver_gen.request_and_receive_async(gen_request)

    wait_for_transfer_completion(
        lambda: kv_cache_transceiver_gen.check_gen_transfer_status(0),
        kv_cache_transceiver_gen.check_gen_transfer_complete)
    assert gen_request.state == LlmRequestState.DISAGG_TRANS_ERROR


@pytest.mark.timeout(120)
def test_async_transfer_keeps_llm_request_alive():
    """Async entry points must hold a strong shared_ptr to the LlmRequest.

    A regression to raw-pointer storage in mSenderFutures /
    mRequesterFutures lets Python GC the wrapper while a C++ status check
    still dereferences it.
    """
    mapping = Mapping(world_size=1, rank=0)
    dist = Distributed.get(mapping)
    kv_cache_manager_ctx = create_kv_cache_manager(mapping, DataType.HALF)
    kv_cache_manager_gen = create_kv_cache_manager(mapping, DataType.HALF)

    cache_transceiver_config = CacheTransceiverConfig(backend="DEFAULT",
                                                      transceiver_runtime="CPP",
                                                      max_tokens_in_buffer=512)
    transceiver_ctx = create_kv_cache_transceiver(mapping, dist,
                                                  kv_cache_manager_ctx,
                                                  AttentionTypeCpp.DEFAULT,
                                                  cache_transceiver_config)
    transceiver_gen = create_kv_cache_transceiver(mapping, dist,
                                                  kv_cache_manager_gen,
                                                  AttentionTypeCpp.DEFAULT,
                                                  cache_transceiver_config)

    fill_kv_cache_buffer(kv_cache_manager_ctx)

    sampling_params = SamplingParams()
    ctx_request = LlmRequest(
        request_id=0,
        max_new_tokens=1,
        input_tokens=list(range(256)),
        sampling_config=tensorrt_llm.bindings.SamplingConfig(
            sampling_params._get_sampling_config()),
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY)
    kv_cache_manager_ctx.impl.add_sequence_batch(
        [(ctx_request.py_request_id, ctx_request.prompt_len, 1)], [ctx_request])

    # Snapshot ctx refcount *before* submission. add_sequence_batch takes
    # std::reference_wrapper<LlmRequest> (no Python ref retained), so the
    # baseline here is clean and the +1 below isolates exactly the
    # shared_ptr captured by respond_and_send_async.
    ctx_ref = weakref.ref(ctx_request)
    baseline_ctx_refcount = sys.getrefcount(ctx_request)

    # respond_and_send_async also populates ctx_request.context_phase_params
    # as a side effect — gen_request below requires this to be non-empty.
    transceiver_ctx.respond_and_send_async(ctx_request)
    assert sys.getrefcount(ctx_request) == baseline_ctx_refcount + 1, (
        f"respond_and_send_async did not capture a shared_ptr<LlmRequest>; "
        f"refcount={sys.getrefcount(ctx_request)} "
        f"(expected baseline {baseline_ctx_refcount} + 1)")

    gen_request = LlmRequest(
        request_id=0,
        max_new_tokens=1,
        input_tokens=list(range(256)),
        sampling_config=tensorrt_llm.bindings.SamplingConfig(
            sampling_params._get_sampling_config()),
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
        context_phase_params=ctx_request.context_phase_params)
    kv_cache_manager_gen.impl.add_sequence_batch(
        [(gen_request.py_request_id, gen_request.prompt_len, 1)], [gen_request])

    gen_ref = weakref.ref(gen_request)
    baseline_gen_refcount = sys.getrefcount(gen_request)

    transceiver_gen.request_and_receive_async(gen_request)
    assert sys.getrefcount(gen_request) == baseline_gen_refcount + 1, (
        f"request_and_receive_async did not capture a shared_ptr<LlmRequest>; "
        f"refcount={sys.getrefcount(gen_request)} "
        f"(expected baseline {baseline_gen_refcount} + 1)")

    # Drop the external Python refs. After this, the only owners are the
    # nanobind-managed shared_ptr entries inside mSenderFutures /
    # mRequesterFutures.
    del ctx_request
    del gen_request
    gc.collect()

    assert ctx_ref() is not None, (
        "Sender-side LlmRequest was destroyed prematurely; "
        "respond_and_send_async must hold a strong shared_ptr while the "
        "sender future is in flight")
    assert gen_ref() is not None, (
        "Receiver-side LlmRequest was destroyed prematurely; "
        "request_and_receive_async must hold a strong shared_ptr while "
        "the requester future is in flight")

    # Re-acquire temporary strong refs for cleanup after proving the in-flight
    # futures owned the requests. Once a future is erased, the weakref may
    # legitimately clear.
    ctx_request = ctx_ref()
    gen_request = gen_ref()
    assert ctx_request is not None
    assert gen_request is not None

    # Drive the transfer to completion so the harness tears down cleanly.
    completed_ctx_ids = set()

    def poll_transfers():
        completed, failed = transceiver_ctx.check_context_transfer_status(1)
        assert failed == []
        completed_ctx_ids.update(completed)
        transceiver_gen.check_gen_transfer_status(1)

    def transfers_done():
        return (ctx_request.py_request_id in completed_ctx_ids
                and gen_request.state
                == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE)

    wait_for_transfer_completion(poll_transfers, transfers_done)


def _build_ctx_request_for_timeout_test(request_id: int) -> LlmRequest:
    sampling_params = SamplingParams()
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=1,
        input_tokens=list(range(256)),
        sampling_config=tensorrt_llm.bindings.SamplingConfig(
            sampling_params._get_sampling_config()),
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY)


@pytest.mark.timeout(60)
def test_kv_transfer_timeout_warns_once_per_request(capfd):
    """Observe-only timeout WARN must fire exactly once per stuck request.

    checkContextTransferStatus emits a TLLM_LOG_WARNING when elapsed time
    exceeds kv_transfer_timeout_ms; mTimedOutSenderIds dedup suppresses
    repeat emissions across subsequent polls of the same in-flight future.
    """
    mapping = Mapping(world_size=1, rank=0)
    dist = Distributed.get(mapping)
    kv_cache_manager_ctx = create_kv_cache_manager(mapping, DataType.HALF)

    cache_transceiver_config = CacheTransceiverConfig(
        backend="DEFAULT",
        transceiver_runtime="CPP",
        max_tokens_in_buffer=512,
        kv_transfer_timeout_ms=100)
    transceiver_ctx = create_kv_cache_transceiver(mapping, dist,
                                                  kv_cache_manager_ctx,
                                                  AttentionTypeCpp.DEFAULT,
                                                  cache_transceiver_config)

    fill_kv_cache_buffer(kv_cache_manager_ctx)

    ctx_request = _build_ctx_request_for_timeout_test(request_id=42)
    kv_cache_manager_ctx.impl.add_sequence_batch(
        [(ctx_request.py_request_id, ctx_request.prompt_len, 1)], [ctx_request])

    capfd.readouterr()  # drain prior noise

    transceiver_ctx.respond_and_send_async(ctx_request)
    time.sleep(0.3)  # > kv_transfer_timeout_ms

    transceiver_ctx.check_context_transfer_status(0)
    first = capfd.readouterr()
    marker = "Context KV cache transfer for request 42 exceeded configured timeout"
    # TLLM_LOG_WARNING writes to stdout; check first.out (not first.err).
    assert marker in first.out, (
        f"Expected observe-only WARN after timeout; stdout:\n{first.out}")
    assert first.out.count(marker) == 1, (
        f"WARN should fire exactly once per poll for a single stuck request; "
        f"got {first.out.count(marker)} emissions:\n{first.out}")

    transceiver_ctx.check_context_transfer_status(0)
    second = capfd.readouterr()
    assert marker not in second.out, (
        f"WARN re-emitted on a subsequent poll; dedup broken. "
        f"stdout:\n{second.out}")

    transceiver_ctx.cancel_request(ctx_request)


@pytest.mark.timeout(60)
def test_kv_transfer_timeout_silent_when_unset(capfd):
    """Without kv_transfer_timeout_ms the observe-only WARN must stay silent.

    The elapsed-time check is gated by the optional config field; absence
    of the field must short-circuit the WARN path even on a long-running
    transfer.
    """
    mapping = Mapping(world_size=1, rank=0)
    dist = Distributed.get(mapping)
    kv_cache_manager_ctx = create_kv_cache_manager(mapping, DataType.HALF)

    cache_transceiver_config = CacheTransceiverConfig(backend="DEFAULT",
                                                      transceiver_runtime="CPP",
                                                      max_tokens_in_buffer=512)
    transceiver_ctx = create_kv_cache_transceiver(mapping, dist,
                                                  kv_cache_manager_ctx,
                                                  AttentionTypeCpp.DEFAULT,
                                                  cache_transceiver_config)

    fill_kv_cache_buffer(kv_cache_manager_ctx)

    ctx_request = _build_ctx_request_for_timeout_test(request_id=99)
    kv_cache_manager_ctx.impl.add_sequence_batch(
        [(ctx_request.py_request_id, ctx_request.prompt_len, 1)], [ctx_request])

    capfd.readouterr()

    transceiver_ctx.respond_and_send_async(ctx_request)
    time.sleep(0.3)
    transceiver_ctx.check_context_transfer_status(0)

    out = capfd.readouterr()
    # TLLM_LOG_WARNING writes to stdout; check out.out (not out.err).
    assert "exceeded configured timeout" not in out.out, (
        f"Observe-only WARN must not fire when kv_transfer_timeout_ms is "
        f"unset; stdout:\n{out.out}")

    transceiver_ctx.cancel_request(ctx_request)


@pytest.mark.timeout(120)
def test_context_transfer_bounded_poll_keeps_request_in_progress(capfd):
    """A bounded transfer poll must not make a non-ready request terminal."""
    mapping = Mapping(world_size=1, rank=0)
    dist = Distributed.get(mapping)
    kv_cache_manager_ctx = create_kv_cache_manager(mapping, DataType.HALF)
    kv_cache_manager_gen = create_kv_cache_manager(mapping, DataType.HALF)

    cache_transceiver_config = CacheTransceiverConfig(
        backend="DEFAULT",
        transceiver_runtime="CPP",
        max_tokens_in_buffer=512,
        kv_transfer_timeout_ms=100,
        kv_transfer_sender_future_timeout_ms=10)
    transceiver_ctx = create_kv_cache_transceiver(mapping, dist,
                                                  kv_cache_manager_ctx,
                                                  AttentionTypeCpp.DEFAULT,
                                                  cache_transceiver_config)
    transceiver_gen = create_kv_cache_transceiver(mapping, dist,
                                                  kv_cache_manager_gen,
                                                  AttentionTypeCpp.DEFAULT,
                                                  cache_transceiver_config)

    fill_kv_cache_buffer(kv_cache_manager_ctx)

    ctx_request = _build_ctx_request_for_timeout_test(request_id=100)
    kv_cache_manager_ctx.impl.add_sequence_batch(
        [(ctx_request.py_request_id, ctx_request.prompt_len, 1)], [ctx_request])

    transceiver_ctx.respond_and_send_async(ctx_request)

    start = time.monotonic()
    completed_request_ids, error_request_ids = (
        transceiver_ctx.check_context_transfer_status(1))
    elapsed = time.monotonic() - start

    assert elapsed < 1.0, (
        f"Bounded poll should yield back to the executor quickly; "
        f"elapsed={elapsed:.3f}s")
    assert completed_request_ids == []
    assert error_request_ids == []
    assert ctx_request.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS

    sampling_params = SamplingParams()
    gen_request = LlmRequest(
        request_id=100,
        max_new_tokens=1,
        input_tokens=list(range(256)),
        sampling_config=tensorrt_llm.bindings.SamplingConfig(
            sampling_params._get_sampling_config()),
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
        context_phase_params=ctx_request.context_phase_params)

    kv_cache_manager_gen.impl.add_sequence_batch(
        [(gen_request.py_request_id, gen_request.prompt_len, 1)], [gen_request])

    capfd.readouterr()
    transceiver_gen.request_and_receive_async(gen_request)
    transceiver_gen.check_gen_transfer_status(0)
    out = capfd.readouterr()
    marker = "Generation KV cache transfer for request 100 exceeded configured timeout"
    assert marker not in out.out, (
        f"Generation transfer timeout WARN fired before the request had "
        f"actually timed out; stdout:\n{out.out}")

    completed_ctx_ids = set()

    def poll_transfers():
        completed, failed = transceiver_ctx.check_context_transfer_status(1)
        assert failed == []
        completed_ctx_ids.update(completed)
        transceiver_gen.check_gen_transfer_status(1)

    def transfers_done():
        return (ctx_request.py_request_id in completed_ctx_ids
                and gen_request.state
                == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE)

    wait_for_transfer_completion(poll_transfers, transfers_done)
