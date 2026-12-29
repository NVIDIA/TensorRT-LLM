# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transfer packed CSA2 owners and private SWA/compressor state through V2."""

import functools
import uuid
from collections.abc import Sequence
from contextlib import ExitStack
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest
import torch
from kv_transfer_harness import (
    MAX_BATCH_SIZE,
    MAX_SEQ_LEN,
    TOKENS_PER_BLOCK,
    VOCAB_SIZE,
    create_instance_transceivers,
    get_ctx_info_endpoint,
    run_concurrent,
    run_kv_transfer_test,
)
from test_deepseek_v4_kv_transfer import _init_pool_data
from utils.util import skip_pre_blackwell

from tensorrt_llm import DisaggregatedParams
from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import (
    CSA2CacheManager,
    CSA2CacheRole,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
from tensorrt_llm._torch.disaggregation.native import transfer as transfer_module
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.native.transfer import PeerIncompatibleError, RankInfoServer
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheLayerSpec,
    Role,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import ReusePolicy, _introspection

pytestmark = skip_pre_blackwell


def _managers(
    tp: int,
    pp: int,
    enable_dp: bool,
    layout: CSA2Layout,
    *,
    reuse: bool = False,
    remote_tail: bool = False,
    draft_stages: int = 0,
    kv_cache_dtype: str = "fp8_ds_mla",
) -> list[CSA2CacheManager]:
    assert pp == 1  # CSA2 PP remains explicitly unsupported.
    return [
        CSA2CacheManager(
            KvCacheConfig(
                max_gpu_total_bytes=64 << 20, enable_block_reuse=reuse, dtype=kv_cache_dtype
            ),
            CacheType.SELFKONLY,
            num_layers=len(layout.compress_ratios),
            tokens_per_block=TOKENS_PER_BLOCK,
            max_seq_len=MAX_SEQ_LEN,
            max_batch_size=MAX_BATCH_SIZE,
            max_num_tokens=MAX_SEQ_LEN * MAX_BATCH_SIZE,
            vocab_size=VOCAB_SIZE,
            dtype=DataType.BF16,
            mapping=Mapping(world_size=tp, rank=rank, tp_size=tp, enable_attention_dp=enable_dp),
            layout=layout,
            is_disagg=True,
            bounded_replay_on_generation=remote_tail,
            layer_specs=[
                KVCacheLayerSpec(
                    global_layer_id=len(layout.compress_ratios) + stage,
                    owner=KVCacheLayerOwner.DRAFT,
                    dtype=DataType.BF16,
                    num_kv_heads=1,
                    head_dim=512,
                    buffer_roles=(Role.KEY,),
                    sliding_window_size=129,
                    reuse_policy=ReusePolicy.PRIVATE,
                )
                for stage in range(draft_stages)
            ]
            or None,
        )
        for rank in range(tp)
    ]


def _init_csa2_pool_data(
    managers: Sequence[CSA2CacheManager],
    tp: int,
    *,
    seed_base: int = 0,
    fill_random: bool = True,
) -> None:
    # Attention-DP ranks own unrelated requests; distinct data makes a wrong
    # source rank observable even when every rank allocates the same page IDs.
    for rank, manager in enumerate(managers):
        seed = seed_base + (rank if manager.mapping.enable_attention_dp else rank // tp)
        _init_pool_data([manager], 1, seed_base=seed, fill_random=fill_random)


def _verify(
    request_lengths,
    ctx_managers,
    gen_managers,
    ctx_tp,
    ctx_pp,
    gen_tp,
    gen_pp,
    ctx_enable_dp,
    gen_enable_dp,
    ctx_request_ids,
    gen_request_ids,
    *,
    remote_tail_split=None,
) -> None:
    assert ctx_pp == gen_pp == 1
    for request, length in enumerate(request_lengths):
        source = ctx_managers[request % ctx_tp if ctx_enable_dp else 0]
        for rank, target in enumerate(gen_managers):
            if gen_enable_dp and request % gen_tp != rank:
                continue
            for layer in target.pp_layers:
                spec = target.layout.layer(layer)
                roles = [CSA2CacheRole.SWA]
                if spec.kv_source is not None:
                    roles.extend((CSA2CacheRole.GLOBAL, CSA2CacheRole.INDEX))
                    assert target.get_buffers(layer, CSA2CacheRole.GLOBAL).data_ptr() == (
                        target.get_buffers(spec.kv_source, CSA2CacheRole.GLOBAL).data_ptr()
                    )
                if spec.kv_source == layer and spec.compress_ratio == 2:
                    roles.extend((CSA2CacheRole.COMPRESSOR_KV, CSA2CacheRole.COMPRESSOR_SCORE))
                for role in roles:
                    if (
                        role == CSA2CacheRole.SWA
                        and remote_tail_split is not None
                        and layer >= remote_tail_split
                    ):
                        pages = target.get_cache_indices(gen_request_ids[request], layer, role)
                        data = target.get_buffers(layer, role)
                        assert all(
                            torch.count_nonzero(data[page]) == 0 for page in pages if page >= 0
                        )
                        continue
                    window = None
                    if role == CSA2CacheRole.SWA:
                        window = target._swa_retention(layer)
                    elif role not in (CSA2CacheRole.GLOBAL, CSA2CacheRole.INDEX):
                        window = target._window(2)
                    first = (
                        0 if window is None else max(0, (length + 1 - window) // TOKENS_PER_BLOCK)
                    )
                    end = (length + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK
                    source_pages = source.get_cache_indices(ctx_request_ids[request], layer, role)
                    target_pages = target.get_cache_indices(gen_request_ids[request], layer, role)
                    src = source.get_buffers(layer, role)
                    dst = target.get_buffers(layer, role)
                    assert src.shape[1:] == dst.shape[1:]
                    for logical in range(first, end):
                        assert source_pages[logical] >= 0 and target_pages[logical] >= 0, (
                            f"request={request}, layer={layer}, role={role.name}, "
                            f"logical={logical}, source_page={source_pages[logical]}, "
                            f"target_page={target_pages[logical]}"
                        )
                        # Compare all bytes, including packed main/index scales
                        # and both FP32 compressor state buffers.
                        torch.testing.assert_close(
                            dst[target_pages[logical]].view(torch.uint8),
                            src[source_pages[logical]].view(torch.uint8),
                            rtol=0,
                            atol=0,
                            msg=f"request={request}, layer={layer}, role={role.value}, page={logical}",
                        )


# Representative topologies pairing TP/DP shapes across both update modes and both
# kv_cache_dtype layouts without running the full 7 x 2 x 2 = 28 Cartesian product.
_SHARED_OWNER_SCENARIOS = [
    pytest.param(1, 1, False, False, False, "fp8", id="tp1-update_after-fp8"),
    pytest.param(1, 1, False, False, True, "fp8_ds_mla", id="tp1-update_before-fp8_ds_mla"),
    pytest.param(2, 1, False, False, True, "fp8", id="tp2_to_tp1-update_before-fp8"),
    pytest.param(1, 2, False, False, False, "fp8_ds_mla", id="tp1_to_tp2-update_after-fp8_ds_mla"),
    pytest.param(2, 2, False, False, True, "fp8", id="tp2_to_tp2-update_before-fp8"),
    pytest.param(4, 4, True, True, False, "fp8", id="dp4_to_dp4-update_after-fp8"),
    pytest.param(4, 4, True, True, True, "fp8_ds_mla", id="dp4_to_dp4-update_before-fp8_ds_mla"),
    pytest.param(4, 1, True, False, True, "fp8_ds_mla", id="dp4_to_tp1-update_before-fp8_ds_mla"),
    pytest.param(1, 4, False, True, False, "fp8", id="tp1_to_dp4-update_after-fp8"),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "ctx_tp,gen_tp,ctx_enable_dp,gen_enable_dp,update_before_transfer,kv_cache_dtype",
    _SHARED_OWNER_SCENARIOS,
)
def test_csa2_shared_owner_kv_transfer(
    ctx_tp: int,
    gen_tp: int,
    ctx_enable_dp: bool,
    gen_enable_dp: bool,
    update_before_transfer: bool,
    kv_cache_dtype: str,
) -> None:
    layout = CSA2Layout((0, 2, 2, 1, 1, 1), (1, 3), (1, 3, 4), candidate_source_layer_id=3)
    run_kv_transfer_test(
        ctx_tp=ctx_tp,
        ctx_pp=1,
        gen_tp=gen_tp,
        gen_pp=1,
        ctx_enable_dp=ctx_enable_dp,
        gen_enable_dp=gen_enable_dp,
        update_before_transfer=update_before_transfer,
        manager_factory=functools.partial(_managers, layout=layout, kv_cache_dtype=kv_cache_dtype),
        init_fn=_init_csa2_pool_data,
        verify_fn=_verify,
    )


@pytest.mark.parametrize("ctx_tp,gen_tp", [(1, 2), (2, 1)])
def test_csa2_shared_draft_kv_handoff(monkeypatch, ctx_tp, gen_tp):
    monkeypatch.setenv("TRTLLM_V41_DECODER_BOUNDED_REPLAY", "1")
    layout = CSA2Layout((0, 2, 2, 1, 1, 1), (1, 3), (1, 3, 4), candidate_source_layer_id=3)

    def verify(**kwargs):
        _verify(**kwargs)
        lengths = kwargs["request_lengths"]
        ctx_managers, gen_managers = kwargs["ctx_managers"], kwargs["gen_managers"]
        ctx_ids, gen_ids = kwargs["ctx_request_ids"], kwargs["gen_request_ids"]
        for target in gen_managers:
            target.compute_batch_page_tables(gen_ids, 0)
        for row, length in enumerate(lengths):
            source = ctx_managers[0]
            for target in gen_managers:
                for layer in target.draft_layer_ids:
                    src_pages = source.get_batch_cache_indices([ctx_ids[row]], layer)[0]
                    dst_pages = target.get_batch_cache_indices([gen_ids[row]], layer)[0]
                    converted = target.draft_page_table()[row, : len(dst_pages)]
                    torch.testing.assert_close(
                        converted,
                        torch.tensor(dst_pages, dtype=torch.int32, device=converted.device),
                        rtol=0,
                        atol=0,
                    )
                    src = source.get_buffers(layer, kv_layout="HND")
                    dst = target.get_buffers(layer, kv_layout="HND")
                    first = max(0, length + 1 - 129) // TOKENS_PER_BLOCK
                    end = (length + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK
                    for logical in range(first, end):
                        assert src_pages[logical] >= 0 and dst_pages[logical] >= 0
                        torch.testing.assert_close(
                            dst[dst_pages[logical]], src[src_pages[logical]], rtol=0, atol=0
                        )

    run_kv_transfer_test(
        ctx_tp=ctx_tp,
        ctx_pp=1,
        gen_tp=gen_tp,
        gen_pp=1,
        ctx_enable_dp=False,
        gen_enable_dp=False,
        update_before_transfer=True,
        manager_factory=functools.partial(_managers, layout=layout, draft_stages=3),
        init_fn=_init_csa2_pool_data,
        verify_fn=verify,
    )


@pytest.mark.timeout(120)
def test_csa2_draft_handoff_recovers_after_same_endpoint_rollout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRTLLM_V41_DECODER_BOUNDED_REPLAY", "0")
    recheck_delay_s = 120.0
    monkeypatch.setattr(transfer_module, "_PEER_INCOMPATIBILITY_RECHECK_S", recheck_delay_s)
    layout = CSA2Layout((0, 2, 2, 1, 1, 1), (1, 3), (1, 3, 4), candidate_source_layer_id=3)
    config = CacheTransceiverConfig(
        backend="NIXL", transceiver_runtime="PYTHON", max_tokens_in_buffer=512
    )
    prompt_len = 2 * TOKENS_PER_BLOCK

    def make_request(req_id: int, kind: LlmRequestType) -> LlmRequest:
        return LlmRequest(
            request_id=req_id,
            max_new_tokens=1,
            input_tokens=list(range(prompt_len)),
            sampling_config=SamplingConfig(),
            is_streaming=False,
            llm_request_type=kind,
        )

    with ExitStack() as workers:

        def start(draft_stages):
            (manager,) = _managers(1, 1, False, layout, draft_stages=draft_stages)
            workers.callback(manager.shutdown)
            (tc,) = create_instance_transceivers(1, 1, False, [manager], config)
            workers.callback(tc.shutdown)
            return manager, tc

        _, incompatible_ctx = start(0)
        target, gen = start(3)
        endpoint = get_ctx_info_endpoint(incompatible_ctx)
        assert endpoint
        gen_req = make_request(1, LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY)
        gen_req.py_disaggregated_params = DisaggregatedParams(
            ctx_request_id=0,
            ctx_dp_rank=0,
            ctx_info_endpoint=endpoint,
            disagg_request_id=uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF,
        )

        with pytest.raises(
            PeerIncompatibleError, match=r"layer count differs \(local=3, peer=0\)"
        ) as first:
            gen._transfer_worker.prepare_rank_info(gen_req)

        incompatible_ctx.shutdown()
        source, ctx = start(3)
        sender = ctx._transfer_worker
        sender._rank_info_server.shutdown()
        address = urlsplit(endpoint)
        sender._rank_info_server = RankInfoServer(
            sender._rank_info,
            addr=address.hostname,
            port=address.port,
            curve_auth=sender._curve_auth,
        )
        assert sender.rank_info_server_endpoint == endpoint

        with pytest.raises(PeerIncompatibleError) as cached:
            gen._transfer_worker.prepare_rank_info(gen_req)
        assert str(cached.value) == str(first.value)

        real_time = transfer_module.time
        clock = Mock(wraps=real_time)
        clock.monotonic.side_effect = lambda: real_time.monotonic() + recheck_delay_s
        monkeypatch.setattr(transfer_module, "time", clock)
        gen._transfer_worker.prepare_rank_info(gen_req)
        ctx_req = make_request(0, LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY)
        ctx_req.py_disaggregated_params = DisaggregatedParams(
            disagg_request_id=gen_req.py_disaggregated_params.disagg_request_id
        )
        assert source.prepare_context(ctx_req)
        assert source.resize_context(ctx_req, prompt_len)
        _init_csa2_pool_data([source], 1)
        ctx_req.context_current_position = prompt_len
        ctx_req.add_new_token(prompt_len, 0)
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [ctx_req]
        source.update_context_resources(batch)
        assert target.prepare_disagg_gen_init(gen_req)
        gen_req.context_current_position = prompt_len
        gen_req.add_new_token(prompt_len, 0)
        _init_csa2_pool_data([target], 1, fill_random=False)
        for stage, layer in enumerate(source.draft_layer_ids, start=1):
            source.get_buffers(layer, kv_layout="HND").fill_(stage)

        gen.request_and_receive_async(gen_req)
        ctx.respond_and_send_async(ctx_req)
        ctx.check_context_transfer_status(None, mark_complete=True)
        result = gen.check_gen_transfer_status(None)
        assert result.completed_request_ids == [gen_req.py_disaggregated_params.disagg_request_id]
        _verify([prompt_len], [source], [target], 1, 1, 1, 1, False, False, [0], [1])
        assert len(source.draft_layer_ids) == 3
        for layer in source.draft_layer_ids:
            src_pages = source.get_batch_cache_indices([0], layer)[0]
            dst_pages = target.get_batch_cache_indices([1], layer)[0]
            src = source.get_buffers(layer, kv_layout="HND")
            dst = target.get_buffers(layer, kv_layout="HND")
            window = target.get_layer_cache_spec(layer).sliding_window_size
            assert window is not None
            first = max(0, prompt_len + 1 - window) // TOKENS_PER_BLOCK
            end = prompt_len // TOKENS_PER_BLOCK
            for logical in range(first, end):
                src_page, dst_page = src_pages[logical], dst_pages[logical]
                assert src_page >= 0 and dst_page >= 0
                torch.testing.assert_close(dst[dst_page], src[src_page], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("local_dtype,peer_dtype", [("fp8", "fp8_ds_mla"), ("fp8_ds_mla", "fp8")])
def test_csa2_transfer_rejects_mismatched_swa_layout(local_dtype, peer_dtype):
    layout = CSA2Layout((0, 2, 2, 1, 1, 1), (1, 3), (1, 3, 4), candidate_source_layer_id=3)
    managers = _managers(1, 1, False, layout, kv_cache_dtype=local_dtype)
    try:
        managers.extend(_managers(1, 1, False, layout, kv_cache_dtype=peer_dtype))
        local = RankInfo.from_kv_cache_manager("local", managers[0], torch.cuda.current_device())
        peer = RankInfo.from_kv_cache_manager("peer", managers[1], torch.cuda.current_device())
        peer = RankInfo.from_bytes(peer.to_bytes())
        assert local.page_table is not None
        registrar = PeerRegistrar(local, KVRegionExtractorV1(local.page_table))
        # The SWA records of the two dtypes differ in size, so the peer is rejected when it
        # registers, before any request is admitted.
        with pytest.raises(ValueError, match=r"replicated view .* kv_cache_config\.dtype") as error:
            registrar.register(peer.instance_name, peer.instance_rank, peer)
        assert str(CSA2CacheRole.SWA.role) in str(error.value)
    finally:
        for manager in managers:
            manager.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.timeout(120)
@pytest.mark.parametrize("ctx_dtype,gen_dtype", [("fp8", "fp8_ds_mla"), ("fp8_ds_mla", "fp8")])
def test_csa2_receiver_rejects_mismatched_swa_layout_before_registering(
    monkeypatch: pytest.MonkeyPatch, ctx_dtype: str, gen_dtype: str
) -> None:
    """A generation worker rejects a context peer of another SWA record size unregistered.

    The rejection comes before the worker sends that peer its registration, and later
    requests fail on the cached rejection.
    """
    monkeypatch.setenv("TRTLLM_V41_DECODER_BOUNDED_REPLAY", "0")
    layout = CSA2Layout((0, 2, 2, 1, 1, 1), (1, 3), (1, 3, 4), candidate_source_layer_id=3)
    config = CacheTransceiverConfig(
        backend="NIXL", transceiver_runtime="PYTHON", max_tokens_in_buffer=512
    )

    with ExitStack() as workers:

        def start(kv_cache_dtype: str):
            (manager,) = _managers(1, 1, False, layout, kv_cache_dtype=kv_cache_dtype)
            workers.callback(manager.shutdown)
            (tc,) = create_instance_transceivers(1, 1, False, [manager], config)
            workers.callback(tc.shutdown)
            return tc

        ctx, gen = start(ctx_dtype), start(gen_dtype)
        endpoint = get_ctx_info_endpoint(ctx)
        assert endpoint
        gen_req = LlmRequest(
            request_id=1,
            max_new_tokens=1,
            input_tokens=list(range(2 * TOKENS_PER_BLOCK)),
            sampling_config=SamplingConfig(),
            is_streaming=False,
            llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
        )
        gen_req.py_disaggregated_params = DisaggregatedParams(
            ctx_request_id=0,
            ctx_dp_rank=0,
            ctx_info_endpoint=endpoint,
            disagg_request_id=uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF,
        )

        registrations: list[list[bytes]] = []
        orig_send = transfer_module.ZMQMessenger.send

        def spy_send(messenger, messages, *args, **kwargs):
            if messages and messages[0] == transfer_module.MessageType.REGISTER_RANK_INFO:
                registrations.append(list(messages))
            return orig_send(messenger, messages, *args, **kwargs)

        monkeypatch.setattr(transfer_module.ZMQMessenger, "send", spy_send)
        with pytest.raises(
            PeerIncompatibleError, match=r"replicated view .* kv_cache_config\.dtype"
        ) as first:
            gen._transfer_worker.prepare_rank_info(gen_req)
        assert str(CSA2CacheRole.SWA.role) in str(first.value)
        assert len(registrations) == 0
        with pytest.raises(PeerIncompatibleError) as cached:
            gen._transfer_worker.prepare_rank_info(gen_req)
        assert str(cached.value) == str(first.value)
        assert len(registrations) == 0


# Representative CED prefix-reuse scenarios covering all 11 (policy, remote_tail)
# states, the TP pairs 1->1, 2->1 and 1->2, and both fp8/fp8_ds_mla layouts.
_CED_PREFIX_REUSE_SCENARIOS = [
    # remote_tail=False (4 policies; hit at 1->1 exercises draft_stages=3 for both layouts,
    # and hit at 2->1 exercises local-tail Global prefix hit without draft layers)
    pytest.param(1, 1, "required", False, "fp8", id="tp1-required-local-fp8"),
    pytest.param(1, 1, "hit", False, "fp8", id="tp1-hit-local-fp8"),
    pytest.param(1, 1, "hit", False, "fp8_ds_mla", id="tp1-hit-local-fp8_ds_mla"),
    pytest.param(2, 1, "hit", False, "fp8_ds_mla", id="tp2_1-hit-local-fp8_ds_mla"),
    pytest.param(2, 1, "partial-eviction", False, "fp8", id="tp2_1-partial_eviction-local-fp8"),
    pytest.param(1, 2, "evicted", False, "fp8_ds_mla", id="tp1_2-evicted-local-fp8_ds_mla"),
    # remote_tail=True (all 7 policies across asymmetric TP and both dtypes)
    pytest.param(1, 1, "required", True, "fp8_ds_mla", id="tp1-required-remote-fp8_ds_mla"),
    pytest.param(2, 1, "required", True, "fp8", id="tp2_1-required-remote-fp8"),
    pytest.param(1, 2, "required-miss", True, "fp8", id="tp1_2-required_miss-remote-fp8"),
    pytest.param(
        1, 1, "required-no-reuse", True, "fp8_ds_mla", id="tp1-required_no_reuse-remote-fp8_ds_mla"
    ),
    pytest.param(2, 1, "hit", True, "fp8_ds_mla", id="tp2_1-hit-remote-fp8_ds_mla"),
    pytest.param(1, 2, "hit", True, "fp8", id="tp1_2-hit-remote-fp8"),
    pytest.param(1, 1, "partial-eviction", True, "fp8", id="tp1-partial_eviction-remote-fp8"),
    pytest.param(2, 1, "evicted", True, "fp8_ds_mla", id="tp2_1-evicted-remote-fp8_ds_mla"),
    pytest.param(1, 2, "miss", True, "fp8_ds_mla", id="tp1_2-miss-remote-fp8_ds_mla"),
    pytest.param(1, 1, "miss", True, "fp8", id="tp1-miss-remote-fp8"),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "ctx_tp,gen_tp,policy,remote_tail,kv_cache_dtype",
    _CED_PREFIX_REUSE_SCENARIOS,
)
def test_csa2_ced_transfer_with_generation_prefix_reuse(
    monkeypatch: pytest.MonkeyPatch,
    ctx_tp: int,
    gen_tp: int,
    policy: str,
    remote_tail: bool,
    kv_cache_dtype: str,
) -> None:
    """A Global hit cannot suppress missing Encoder or private Decoder transfers."""
    monkeypatch.setenv("TRTLLM_V41_DECODER_BOUNDED_REPLAY", "1")
    monkeypatch.setenv("TRTLLM_V41_ENCODER_REPLAY", "0" if policy.startswith("required") else "1")
    monkeypatch.delenv("TRTLLM_V41_BOUNDED_REPLAY_TOKENS", raising=False)
    replay_window = 140
    layout = CSA2Layout((0, 2, 2, 1, 1, 1), (1, 3), (1, 3, 4), candidate_source_layer_id=3)
    reuse = policy != "required-no-reuse"
    draft_stages = 3 if policy == "hit" and not remote_tail and ctx_tp == gen_tp == 1 else 0
    factory = functools.partial(
        _managers,
        layout=layout,
        reuse=reuse,
        remote_tail=remote_tail,
        kv_cache_dtype=kv_cache_dtype,
        draft_stages=draft_stages,
    )
    ctx_managers = factory(ctx_tp, 1, False)
    gen_managers = factory(gen_tp, 1, False)
    ctx_tcs, gen_tcs = [], []
    cached_tokens = 256
    prompt_len = cached_tokens + 1 + (replay_window if remote_tail else 0)
    cache_miss = policy in ("miss", "required-miss", "required-no-reuse")
    handoff = prompt_len - replay_window
    source_end = handoff if remote_tail else prompt_len

    def request(req_id, kind):
        return LlmRequest(
            request_id=req_id,
            max_new_tokens=2,
            input_tokens=[
                token + (1000 if req_id == 2 and cache_miss else 0) for token in range(prompt_len)
            ],
            sampling_config=SamplingConfig(),
            is_streaming=False,
            llm_request_type=kind,
        )

    def fill_pages(manager, req_id, end):
        # Distinct logical page/layer/role bytes catch shifted or omitted
        # transfers, while matching reused data across independent allocators.
        for (layer, _, role), virtual_layer in manager._layer_roles.items():
            pages = manager.get_cache_indices(req_id, layer, role)
            data = manager.get_buffers(layer, role)
            for logical, page in enumerate(pages[:end]):
                if page >= 0:
                    data[page].view(torch.uint8).fill_((virtual_layer * 17 + logical + 1) % 251)
        for stage, layer in enumerate(manager.draft_layer_ids):
            data = manager.get_buffers(layer, kv_layout="HND")
            for logical, page in enumerate(manager.get_batch_cache_indices([req_id], layer)[0]):
                if page >= 0:
                    data[page].view(torch.uint8).fill_(151 + stage * 17 + logical)

    try:
        ctx_req = request(0, LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY)
        gen_req = request(1, LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY)
        if remote_tail:
            for req, mode in ((ctx_req, "source"), (gen_req, "destination")):
                req.py_csa2_remote_tail_mode = mode
                req.py_csa2_remote_tail_start = handoff
                req.py_csa2_remote_tail_split = 3
        for manager in ctx_managers:
            assert manager._decoder_replay_window == replay_window
            assert manager.prepare_context(ctx_req)
            assert manager.resize_context(ctx_req, source_end)
            fill_pages(manager, 0, (source_end + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK)
        for manager in gen_managers:
            _init_pool_data([manager], 1, fill_random=False)
            missing = []
            if reuse:
                # An unrelated warm prefix exercises a real cache miss.
                warm = request(2, LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY)
                assert manager.prepare_context(warm)
                assert manager.resize_context(warm, cached_tokens)
                fill_pages(manager, 2, cached_tokens // TOKENS_PER_BLOCK)
                cache = manager.kv_cache_map[2]
                cache.commit(warm.get_tokens(0)[:cached_tokens])
                missing = (
                    list(manager._encoder_optional_groups[:1])
                    if policy == "partial-eviction"
                    else list(manager._encoder_optional_groups)
                    if policy == "evicted"
                    else []
                )
                if missing:
                    _introspection.drop_optional_pages(cache, cached_tokens, missing)
                manager.free_resources(warm)
            assert manager.prepare_disagg_gen_init(gen_req)
            cache = manager.kv_cache_map[1]
            assert cache.num_committed_tokens == (0 if cache_miss else cached_tokens)
            assert gen_req.py_ced_replay is None
            if not cache_miss:
                for group in manager._encoder_optional_groups:
                    assert cache.reuse_status[group].complete == (group not in missing)
            for (layer, _, role), virtual_layer in manager._layer_roles.items():
                group = manager.impl.get_layer_group_id(virtual_layer)
                restored = cache.reuse_status[group].complete
                data = manager.get_buffers(layer, role)
                for logical, page in enumerate(manager.get_cache_indices(1, layer, role)):
                    if page >= 0 and (
                        cache_miss
                        or not restored
                        or logical >= cached_tokens // TOKENS_PER_BLOCK
                        or (remote_tail and role == CSA2CacheRole.SWA and layer >= 3)
                    ):
                        data[page].zero_()
            for layer in manager.draft_layer_ids:
                data = manager.get_buffers(layer, kv_layout="HND")
                for page in manager.get_batch_cache_indices([1], layer)[0]:
                    if page >= 0:
                        data[page].zero_()

        config = CacheTransceiverConfig(
            backend="NIXL", transceiver_runtime="PYTHON", max_tokens_in_buffer=512
        )
        ctx_tcs = create_instance_transceivers(ctx_tp, 1, False, ctx_managers, config)
        gen_tcs = create_instance_transceivers(gen_tp, 1, False, gen_managers, config)
        transfer_id = uuid.uuid4().int & 0x7FFFFFFFFFFFFFFF
        ctx_req.py_disaggregated_params = DisaggregatedParams(disagg_request_id=transfer_id)
        gen_req.py_disaggregated_params = DisaggregatedParams(
            ctx_request_id=0,
            ctx_dp_rank=0,
            ctx_info_endpoint=get_ctx_info_endpoint(ctx_tcs[0]),
            disagg_request_id=transfer_id,
        )
        ctx_req.context_current_position = source_end
        gen_req.context_current_position = prompt_len
        assert ctx_req.context_remaining_length == 0
        for req in (ctx_req, gen_req):
            req.add_new_token(req.prompt_len, 0)
        if not reuse:
            batch = ScheduledRequests()
            batch.context_requests_last_chunk = [ctx_req]
            for manager in ctx_managers:
                manager.update_context_resources(batch)
                assert manager.kv_cache_map[0].history_length == source_end
        if remote_tail:
            first = max(0, handoff - layout.window_size) // TOKENS_PER_BLOCK
            for tc, manager in zip(gen_tcs, gen_managers):
                description = tc._describe_local(gen_req)
                assert description.token_range.end == handoff
                cache = manager.kv_cache_map[1]
                for layer in range(3):
                    group = manager.impl.get_layer_group_id(
                        manager._layer_roles[layer, 1, CSA2CacheRole.SWA]
                    )
                    holds_prefix = not cache_miss and cache.reuse_status[group].complete
                    # Missing optional groups must be requested even with a Global hit.
                    assert (description.block_ids_per_layer_groups[group][first] == -1) == (
                        holds_prefix
                    )
        for tc in gen_tcs:
            tc.request_and_receive_async(gen_req)
        for tc in ctx_tcs:
            tc.respond_and_send_async(ctx_req)
        run_concurrent(
            ctx_tcs, lambda tc: tc.check_context_transfer_status(None, mark_complete=True)
        )
        run_concurrent(gen_tcs, lambda tc: tc.check_gen_transfer_status(None))
        _verify(
            [handoff if remote_tail else prompt_len],
            ctx_managers,
            gen_managers,
            ctx_tp,
            1,
            gen_tp,
            1,
            False,
            False,
            [0],
            [1],
            remote_tail_split=3 if remote_tail else None,
        )
        if draft_stages:
            source = ctx_managers[0]
            first = max(0, prompt_len + 1 - 129) // TOKENS_PER_BLOCK
            end = (prompt_len + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK
            for target in gen_managers:
                for layer in target.draft_layer_ids:
                    src_pages = source.get_batch_cache_indices([0], layer)[0]
                    dst_pages = target.get_batch_cache_indices([1], layer)[0]
                    src = source.get_buffers(layer, kv_layout="HND")
                    dst = target.get_buffers(layer, kv_layout="HND")
                    for logical in range(first, end):
                        assert src_pages[logical] >= 0 and dst_pages[logical] >= 0
                        assert torch.count_nonzero(src[src_pages[logical]]) > 0
                        torch.testing.assert_close(
                            dst[dst_pages[logical]], src[src_pages[logical]], rtol=0, atol=0
                        )
    finally:
        for tc in ctx_tcs + gen_tcs:
            tc.shutdown()
        for manager in ctx_managers + gen_managers:
            manager.shutdown()
