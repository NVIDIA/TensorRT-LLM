# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock, PropertyMock, patch

import pytest
import torch
from _torch.pyexecutor.engine.runners.decoder.utils import decoder_config
from _torch.pyexecutor.engine_test_utils import DummyModel, kv_cache_manager

from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.dummy_requests import DummyRequestFactory
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType
from tensorrt_llm._torch.speculative.utils import get_draft_kv_cache_manager
from tensorrt_llm.llmapi.llm_args import (
    DecodingBaseConfig,
    DraftTargetDecodingConfig,
    KvCacheConfig,
    PARDDecodingConfig,
)


@pytest.mark.parametrize("config_cls", [DraftTargetDecodingConfig, PARDDecodingConfig])
@pytest.mark.parametrize(
    "draft_len", [None, 0, 3, 1], ids=["general", "cuda_graph_0", "cuda_graph_3", "cuda_graph_1"]
)
def test_warmup_builders_resynchronize_stale_draft_buffers(
    config_cls: type[DecodingBaseConfig], draft_len: int | None, monkeypatch
) -> None:
    spec = config_cls(max_draft_len=3, speculative_model="dummy", draft_len_schedule={1: 3, 4: 2})
    config = decoder_config(spec_config=spec)
    model = DummyModel(torch.half)
    requests = DummyRequestFactory(
        config=config,
        model=model,
        get_runtime_tokens_per_gen_step=spec.get_runtime_tokens_per_gen_step,
        release_request_state=None,
    )
    with kv_cache_manager(
        model=model,
        config=KvCacheConfig(max_tokens=258, use_kv_cache_manager_v2=True),
        max_num_tokens=258,
    ) as manager:
        monkeypatch.setattr(manager, "get_draft_kv_cache_view", lambda: manager)
        resource_manager = ResourceManager(
            {
                ResourceManagerType.KV_CACHE_MANAGER: manager,
                ResourceManagerType.DRAFT_KV_CACHE_MANAGER: manager,
            }
        )
        assert get_draft_kv_cache_manager(spec, resource_manager) is manager
        batch_size = 2
        if draft_len is None:
            expected_draft_len = config.max_draft_len
            warmup_request = requests.create_warmup_request(
                resource_manager,
                num_tokens=batch_size * spec.tokens_per_gen_step,
                num_gen_requests=batch_size,
            )
        else:
            expected_draft_len = draft_len
            warmup_request = requests.create_cuda_graph_warmup_request(
                resource_manager, batch_size, draft_len, max_seq_len=16
            )
        with requests.release_batch_context(warmup_request, resource_manager) as batch:
            assert batch is not None
            assert len(batch.generation_requests) == batch_size
            expected_buffer_width = spec.get_runtime_tokens_per_gen_step(expected_draft_len) - 1
            assert all(
                len(request.py_draft_tokens) == expected_buffer_width
                for request in batch.generation_requests
            )
            assert len(manager.kv_cache_map) == batch_size
        assert not manager.kv_cache_map


def _warmup_request_split(num_locality_domains: int):
    model = DummyModel(torch.half)
    requests = DummyRequestFactory(
        config=decoder_config(),
        model=model,
        get_runtime_tokens_per_gen_step=lambda draft_len: draft_len + 1,
        release_request_state=None,
    )
    with kv_cache_manager(model=model) as manager:
        manager.get_num_free_blocks = Mock(return_value=8)
        manager.max_seq_len = 2048
        manager.get_num_available_tokens = Mock(return_value=100)

        # update_draft_len() runs over the returned requests: it measures
        # py_draft_tokens and or-assigns py_needs_onehot_draft_probs, so the
        # stand-ins need real values rather than auto-created Mock attributes.
        def _dummy_request():
            return Mock(py_draft_tokens=[], py_needs_onehot_draft_probs=False)

        num_long = min(num_locality_domains, 4)
        manager.add_dummy_requests = Mock(
            side_effect=[
                [_dummy_request() for _ in range(4 - num_long)],
                [_dummy_request() for _ in range(num_long)],
            ]
        )
        resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: manager})
        with patch.object(
            KVCacheManagerV2,
            "num_locality_domains",
            new_callable=PropertyMock,
            return_value=num_locality_domains,
        ):
            requests.create_cuda_graph_warmup_request(
                resource_manager, batch_size=4, draft_len=0, max_seq_len=512
            )
        return manager.add_dummy_requests.call_args_list


def test_cuda_graph_warmup_request_split():
    short_call, long_call = _warmup_request_split(1)
    assert short_call.args[0] == [0, 1, 2]
    assert "locality_domain_ids" not in short_call.kwargs
    assert long_call.kwargs["request_ids"] == [3]
    assert long_call.kwargs["token_nums"] == [100]
    assert "locality_domain_ids" not in long_call.kwargs


@pytest.mark.cpu_only
def test_longest_dummy_request_raise_frees_fillers():
    model = DummyModel(torch.half)
    requests = DummyRequestFactory(
        config=decoder_config(),
        model=model,
        get_runtime_tokens_per_gen_step=lambda draft_len: draft_len + 1,
        release_request_state=None,
    )
    manager = Mock()
    manager.max_seq_len = 2048
    manager.get_num_available_tokens = Mock(return_value=100)
    manager.add_dummy_requests = Mock(
        side_effect=RuntimeError("Can't allocate new blocks. No free blocks left.")
    )
    resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: manager})
    fillers = [Mock(), Mock(), Mock()]
    with pytest.raises(RuntimeError, match="No free blocks left"):
        requests.add_longest_dummy_requests(
            resource_manager,
            fillers,
            batch_size=4,
            max_seq_len=512,
            runtime_draft_token_buffer_width=0,
            capture_sampling_params=None,
        )
    assert [call.args[0] for call in manager.free_resources.call_args_list] == fillers


@pytest.mark.cpu_only
def test_filler_dummy_request_raise_frees_context_requests():
    model = DummyModel(torch.half)
    requests = DummyRequestFactory(
        config=decoder_config(),
        model=model,
        get_runtime_tokens_per_gen_step=lambda draft_len: draft_len + 1,
        release_request_state=None,
    )
    manager = Mock()
    manager.context_swa_layer_limit = None
    manager.is_context_only_cache = False
    manager.get_num_free_blocks = Mock(return_value=8)
    context_request = Mock()
    manager.add_dummy_requests = Mock(
        side_effect=[[context_request], RuntimeError("Can't allocate new blocks.")]
    )
    resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: manager})
    with pytest.raises(RuntimeError, match="Can't allocate new blocks"):
        requests.create_cuda_graph_warmup_request(
            resource_manager,
            batch_size=4,
            draft_len=0,
            max_seq_len=512,
            context_token_nums=(8,),
        )
    assert [call.args[0] for call in manager.free_resources.call_args_list] == [context_request]


@pytest.mark.cpu_only
def test_filler_dummy_request_raise_attempts_every_context_release():
    model = DummyModel(torch.half)
    requests = DummyRequestFactory(
        config=decoder_config(),
        model=model,
        get_runtime_tokens_per_gen_step=lambda draft_len: draft_len + 1,
        release_request_state=None,
    )
    manager = Mock()
    manager.context_swa_layer_limit = None
    manager.is_context_only_cache = False
    manager.get_num_free_blocks = Mock(return_value=8)
    context_requests = [Mock(), Mock()]
    manager.add_dummy_requests = Mock(
        side_effect=[context_requests, RuntimeError("Can't allocate new blocks.")]
    )
    manager.free_resources = Mock(side_effect=[RuntimeError("target release failed"), None])
    draft_manager = Mock()
    resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: manager})
    with (
        patch(
            f"{DummyRequestFactory.__module__}.get_draft_kv_cache_manager",
            return_value=draft_manager,
        ),
        pytest.raises(RuntimeError, match="Can't allocate new blocks") as exc_info,
    ):
        requests.create_cuda_graph_warmup_request(
            resource_manager,
            batch_size=4,
            draft_len=0,
            max_seq_len=512,
            context_token_nums=(8, 8),
        )
    assert [call.args[0] for call in manager.free_resources.call_args_list] == context_requests
    assert [
        call.args[0] for call in draft_manager.free_resources.call_args_list
    ] == context_requests
    assert any("target release failed" in note for note in getattr(exc_info.value, "__notes__", []))


@pytest.mark.cpu_only
def test_longest_dummy_request_raise_attempts_every_filler_release():
    model = DummyModel(torch.half)
    requests = DummyRequestFactory(
        config=decoder_config(),
        model=model,
        get_runtime_tokens_per_gen_step=lambda draft_len: draft_len + 1,
        release_request_state=None,
    )
    manager = Mock()
    manager.max_seq_len = 2048
    manager.get_num_available_tokens = Mock(return_value=100)
    manager.add_dummy_requests = Mock(
        side_effect=RuntimeError("Can't allocate new blocks. No free blocks left.")
    )
    manager.free_resources = Mock(side_effect=[RuntimeError("target release failed"), None, None])
    draft_manager = Mock()
    draft_manager.get_num_available_tokens = Mock(return_value=100)
    resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: manager})
    fillers = [Mock(), Mock(), Mock()]
    with (
        patch(
            f"{DummyRequestFactory.__module__}.get_draft_kv_cache_manager",
            return_value=draft_manager,
        ),
        pytest.raises(RuntimeError, match="No free blocks left") as exc_info,
    ):
        requests.add_longest_dummy_requests(
            resource_manager,
            fillers,
            batch_size=4,
            max_seq_len=512,
            runtime_draft_token_buffer_width=0,
            capture_sampling_params=None,
        )
    assert [call.args[0] for call in manager.free_resources.call_args_list] == fillers
    assert [call.args[0] for call in draft_manager.free_resources.call_args_list] == fillers
    assert any("target release failed" in note for note in getattr(exc_info.value, "__notes__", []))


def _uniform_decode_factory_and_manager(**config_changes):
    model = DummyModel(torch.half)
    requests = DummyRequestFactory(
        config=decoder_config(**config_changes),
        model=model,
        get_runtime_tokens_per_gen_step=lambda draft_len: draft_len + 1,
        release_request_state=None,
    )
    requests._dummy_position_limit = lambda: None
    manager = Mock()
    manager.context_swa_layer_limit = None
    manager.is_context_only_cache = False
    manager.max_seq_len = 2048
    manager.add_dummy_requests = Mock(
        side_effect=lambda request_ids, **kwargs: [
            Mock(py_draft_tokens=[], py_needs_onehot_draft_probs=False) for _ in request_ids
        ]
    )
    resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: manager})
    return requests, manager, resource_manager


@pytest.mark.cpu_only
def test_uniform_decode_warmup_request_gives_every_row_the_same_context():
    requests, manager, resource_manager = _uniform_decode_factory_and_manager()
    batch = requests.create_uniform_decode_warmup_request(
        resource_manager, batch_size=4, draft_len=0, token_num=512
    )
    assert batch is not None
    assert len(batch.generation_requests) == 4
    call = manager.add_dummy_requests.call_args
    assert call.kwargs["request_ids"] == [0, 1, 2, 3]
    assert call.kwargs["token_nums"] == [512] * 4
    assert call.kwargs["is_gen"] is True


@pytest.mark.cpu_only
@pytest.mark.parametrize("runner_limit, manager_limit", [(1024, 2048), (2048, 1024)])
def test_uniform_decode_warmup_request_caps_at_lower_seq_len_limit(runner_limit, manager_limit):
    requests, manager, resource_manager = _uniform_decode_factory_and_manager(
        max_seq_len=runner_limit
    )
    manager.max_seq_len = manager_limit
    requests.create_uniform_decode_warmup_request(
        resource_manager, batch_size=2, draft_len=0, token_num=1 << 20
    )
    assert manager.add_dummy_requests.call_args.kwargs["token_nums"] == [1023] * 2


@pytest.mark.cpu_only
def test_uniform_decode_warmup_request_frees_rows_when_finish_raises():
    requests, manager, resource_manager = _uniform_decode_factory_and_manager()
    rows = [Mock(py_draft_tokens=[], py_needs_onehot_draft_probs=False) for _ in range(3)]
    manager.add_dummy_requests = Mock(return_value=rows)
    manager.free_resources = Mock(side_effect=[RuntimeError("cleanup boom"), None, None])
    requests._add_dummy_request_resources = Mock(side_effect=RuntimeError("no cross KV"))
    with pytest.raises(RuntimeError, match="no cross KV") as exc_info:
        requests.create_uniform_decode_warmup_request(
            resource_manager, batch_size=3, draft_len=0, token_num=64
        )
    assert [call.args[0] for call in manager.free_resources.call_args_list] == rows
    assert any("cleanup boom" in note for note in getattr(exc_info.value, "__notes__", ()))


@pytest.mark.cpu_only
def test_uniform_decode_warmup_request_frees_rows_once_when_release_fails():
    requests, manager, resource_manager = _uniform_decode_factory_and_manager()
    rows = [Mock(py_draft_tokens=[], py_needs_onehot_draft_probs=False) for _ in range(3)]
    manager.add_dummy_requests = Mock(return_value=rows)
    manager.free_resources = Mock(side_effect=[RuntimeError("cleanup boom"), None, None, None])
    requests._add_dummy_request_resources = Mock(return_value=False)
    with pytest.raises(RuntimeError, match="cleanup boom"):
        requests.create_uniform_decode_warmup_request(
            resource_manager, batch_size=3, draft_len=0, token_num=64
        )
    assert [call.args[0] for call in manager.free_resources.call_args_list] == rows


@pytest.mark.cpu_only
def test_release_batch_context_keeps_body_error_and_attempts_every_release():
    requests, manager, resource_manager = _uniform_decode_factory_and_manager()
    batch = requests.create_uniform_decode_warmup_request(
        resource_manager, batch_size=2, draft_len=0, token_num=64
    )
    assert batch is not None
    requests._free_dummy_request_resources = Mock(side_effect=RuntimeError("extra release failed"))
    with pytest.raises(RuntimeError, match="capture failure") as exc_info:
        with requests.release_batch_context(batch, resource_manager):
            raise RuntimeError("capture failure")
    assert [call.args[0] for call in manager.free_resources.call_args_list] == (
        batch.generation_requests
    )
    assert any("extra release failed" in note for note in getattr(exc_info.value, "__notes__", ()))


@pytest.mark.cpu_only
def test_release_batch_context_raises_release_error_after_clean_body():
    requests, manager, resource_manager = _uniform_decode_factory_and_manager()
    batch = requests.create_uniform_decode_warmup_request(
        resource_manager, batch_size=2, draft_len=0, token_num=64
    )
    assert batch is not None
    manager.free_resources = Mock(side_effect=[RuntimeError("release failed"), None])
    with pytest.raises(RuntimeError, match="release failed"):
        with requests.release_batch_context(batch, resource_manager):
            pass
    assert [call.args[0] for call in manager.free_resources.call_args_list] == (
        batch.generation_requests
    )


@pytest.mark.cpu_only
def test_uniform_decode_warmup_request_spreads_rows_across_locality_domains():
    requests, manager, resource_manager = _uniform_decode_factory_and_manager()
    manager.__class__ = KVCacheManagerV2
    manager.num_locality_domains = 2
    requests.create_uniform_decode_warmup_request(
        resource_manager, batch_size=4, draft_len=0, token_num=64
    )
    assert manager.add_dummy_requests.call_args.kwargs["locality_domain_ids"] == [0, 1, 0, 1]


def test_cuda_graph_warmup_request_split_per_locality_domain():
    # One longest request per domain, short requests dealt from domain 0.
    short_call, long_call = _warmup_request_split(2)
    assert short_call.args[0] == [0, 1]
    assert short_call.kwargs["locality_domain_ids"] == [0, 1]
    assert long_call.kwargs["request_ids"] == [2, 3]
    assert long_call.kwargs["token_nums"] == [100, 100]
    assert long_call.kwargs["locality_domain_ids"] == [0, 1]
