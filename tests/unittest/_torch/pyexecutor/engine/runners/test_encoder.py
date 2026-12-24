# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionMetadata,
    AttentionRuntimeFeatures,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention, TrtllmAttentionMetadata
from tensorrt_llm._torch.modules.linear import (
    FP8QDQLinearMethod,
    LinearMethodBase,
    NVFP4LinearMethod,
    W4A8MXFP4FP8LinearMethod,
    W4A8MXFP4MXFP8LinearMethod,
    W4A8NVFP4FP8LinearMethod,
    W8A16FP8LinearMethod,
)
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import EncoderCUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite
from tensorrt_llm._torch.pyexecutor.engine.runners import encoder as encoder_module
from tensorrt_llm._torch.pyexecutor.engine.runners.encoder import (
    EncoderConfig,
    EncoderPreparedInputs,
    EncoderRunner,
    resolve_scheduled_encoder_args,
)
from tensorrt_llm._torch.pyexecutor.engine.runners.encoder_decoder import EncoderStage
from tensorrt_llm._torch.pyexecutor.engine.runners.interface import PackedInputs, ScheduledInputs
from tensorrt_llm.llmapi.llm_args import (
    CudaGraphConfig,
    EncodeCudaGraphConfig,
    EncodeExtraInputSpec,
    PrefillCudaGraphBackend,
    TorchCompileConfig,
    TorchLlmArgs,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from tensorrt_llm._torch.attention.backends.interface import AttentionBackend

pytestmark = pytest.mark.cpu_only


def _encoder_config(
    graph_config: EncodeCudaGraphConfig | None,
    *,
    declares_feature_spec: bool,
    tp_size: int = 1,
    encoder_decoder: bool = False,
    attention_backend: type[AttentionBackend] = TrtllmAttention,
    max_batch_size: int = 8,
    max_num_tokens: int = 8 * 1_500,
    max_seq_len: int = 1_500,
) -> tuple[EncoderConfig, tuple[tuple[int, ...], torch.dtype, int]]:
    feature_spec = ((480_000,), torch.float32, 1_500)

    class _Model:
        model_config = SimpleNamespace(
            pretrained_config=SimpleNamespace(),
        )

        if declares_feature_spec:

            def encoder_graph_spec(self) -> tuple[tuple[int, ...], torch.dtype, int]:
                return feature_spec

    kwargs = dict(
        model=_Model(),
        mapping=SimpleNamespace(tp_size=tp_size, world_size=tp_size),
        graph_config=graph_config,
        max_batch_size=max_batch_size,
        max_num_tokens=max_num_tokens,
        max_seq_len=max_seq_len,
        max_beam_width=1,
        without_logits=False,
        attention_backend=attention_backend,
        enable_autotuner=False,
        is_encoder_decoder=encoder_decoder,
    )
    return EncoderConfig.create(**kwargs), feature_spec


@pytest.mark.parametrize(
    ("cuda_graph_config", "expected_encode_config"),
    [
        (None, False),
        (CudaGraphConfig(), False),
        (EncodeCudaGraphConfig(batch_sizes=[1], num_tokens=[16], seq_lens=[16]), True),
    ],
)
def test_encoder_runner_graph_config_comes_only_from_cuda_graph_config(
    cuda_graph_config: CudaGraphConfig | None,
    expected_encode_config: bool,
) -> None:
    """Encode-only takes its buckets from `cuda_graph_config`, never from
    `encoder_cuda_graph_config`."""
    llm_args = SimpleNamespace(
        cuda_graph_config=cuda_graph_config,
        encoder_cuda_graph_config=EncodeCudaGraphConfig(
            batch_sizes=[8],
            num_tokens=[64],
            seq_lens=[64],
        ),
        enable_autotuner=False,
    )
    model = object()
    mapping = object()
    dist = object()
    model_caller = Mock()
    runtime_features = AttentionRuntimeFeatures()
    runner_config = object()

    with (
        patch.object(EncoderConfig, "create", return_value=runner_config) as create_config,
        patch.object(EncoderRunner, "__init__", return_value=None) as init,
    ):
        runner = EncoderRunner.create(
            model,
            llm_args=llm_args,
            mapping=mapping,
            dist=dist,
            max_batch_size=4,
            max_num_tokens=16,
            max_seq_len=16,
            max_beam_width=1,
            model_caller=model_caller,
            attention_backend=TrtllmAttention,
            attention_runtime_features=runtime_features,
        )

    assert isinstance(runner, EncoderRunner)
    resolved = create_config.call_args.kwargs["graph_config"]
    assert resolved is (cuda_graph_config if expected_encode_config else None)
    init.assert_called_once_with(
        model,
        runner_config,
        mapping=mapping,
        dist=dist,
        moe_load_balancer=None,
        model_caller=model_caller,
        attention_runtime_features=runtime_features,
    )


@pytest.mark.parametrize(
    ("graph_config", "declares_feature_spec", "tp_size", "expected"),
    [
        (EncodeCudaGraphConfig(batch_sizes=[1, 2]), True, 1, "feature"),
        (
            EncodeCudaGraphConfig(batch_sizes=[1], num_tokens=[1_500], seq_lens=[1_500]),
            False,
            1,
            "token",
        ),
        (None, True, 1, "disabled"),
        (EncodeCudaGraphConfig(batch_sizes=[1]), True, 2, "disabled"),
    ],
)
def test_encoder_config_resolves_model_graph_contract(
    graph_config: EncodeCudaGraphConfig | None,
    declares_feature_spec: bool,
    tp_size: int,
    expected: str,
) -> None:
    config, feature_spec = _encoder_config(
        graph_config,
        declares_feature_spec=declares_feature_spec,
        tp_size=tp_size,
        encoder_decoder=True,
    )

    if expected == "feature":
        assert (config.feature_shape, config.feature_dtype, config.fixed_seq_len) == feature_spec
        assert config.cuda_graph_enabled
    else:
        assert (config.feature_shape, config.feature_dtype, config.fixed_seq_len) == (
            None,
            None,
            None,
        )
        assert config.cuda_graph_enabled == (expected == "token")


@pytest.mark.parametrize("layouts", [None, [[4]]])
def test_encoder_decoder_token_graph_config_requires_token_and_sequence_buckets(
    layouts: list[list[int]] | None,
) -> None:
    with pytest.raises(ValueError, match="num_tokens/max_num_token and seq_lens/max_seq_len"):
        _encoder_config(
            EncodeCudaGraphConfig(batch_sizes=[1, 2], multi_item_seq_lens=layouts),
            declares_feature_spec=False,
            encoder_decoder=True,
        )

    with pytest.raises(ValueError, match="seq_lens/max_seq_len unset"):
        _encoder_config(
            EncodeCudaGraphConfig(
                batch_sizes=[1, 2], num_tokens=[1_500], multi_item_seq_lens=layouts
            ),
            declares_feature_spec=False,
            encoder_decoder=True,
        )


def test_encoder_only_incomplete_graph_config_warns_and_stays_eager() -> None:
    with patch("tensorrt_llm._torch.pyexecutor.engine.runners.encoder.logger.warning") as warning:
        config, _ = _encoder_config(
            EncodeCudaGraphConfig(batch_sizes=[1, 2]),
            declares_feature_spec=False,
        )

    assert not config.is_encoder_decoder
    assert not config.cuda_graph_enabled
    assert warning.call_count == 1
    assert "stays eager" in warning.call_args.args[0]


def test_multi_item_graph_config_without_flashinfer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.attention.backends.flashinfer", None)
    config, _ = _encoder_config(
        EncodeCudaGraphConfig(multi_item_seq_lens=[[19, 20]]),
        declares_feature_spec=False,
    )

    assert not config.cuda_graph_enabled
    assert config.multi_item_seq_lens == ()


def test_eager_multi_item_backend_keeps_ordinary_token_graphs() -> None:
    with patch.object(TrtllmAttention, "support_multi_item_scoring", return_value=True):
        config, _ = _encoder_config(
            EncodeCudaGraphConfig(
                batch_sizes=[1], num_tokens=[4], seq_lens=[4], multi_item_seq_lens=[[4]]
            ),
            declares_feature_spec=False,
        )

    assert config.multi_item_seq_lens == ()
    assert config.cuda_graph_enabled
    assert config.cuda_graph_num_tokens == [4]
    assert config.cuda_graph_seq_lens == [4]


@pytest.mark.parametrize(
    ("layout", "valid"), [([4, 4, 4], False), ([21], False), ([20, 20], False), ([19, 20], True)]
)
def test_multi_item_graph_layout_limits(layout: list[int], valid: bool) -> None:
    from tensorrt_llm._torch.attention.backends.flashinfer import FlashInferAttention

    with nullcontext() if valid else pytest.raises(ValueError, match="multi_item_seq_lens exceed"):
        config, _ = _encoder_config(
            EncodeCudaGraphConfig(multi_item_seq_lens=[layout]),
            declares_feature_spec=False,
            attention_backend=FlashInferAttention,
            max_batch_size=2,
            max_seq_len=20,
            max_num_tokens=39,
        )
        assert config.cuda_graph_enabled
        assert config.multi_item_seq_lens == (tuple(layout),)


def test_encoder_only_attention_metadata_uses_runner_cache_indirection() -> None:
    from tensorrt_llm._torch.attention.backends.flashinfer import (
        FlashInferAttention,
        FlashInferAttentionMetadata,
    )

    cache_indirection = object()
    metadata = SimpleNamespace(
        block_ids_per_seq=object(),
        kv_block_ids_per_seq=object(),
    )
    runner = object.__new__(EncoderRunner)
    runner._model = SimpleNamespace(model_config=object())
    runner._config = SimpleNamespace(
        max_batch_size=128,
        max_num_tokens=131_072,
        max_seq_len=4096,
        max_beam_width=1,
        attention_backend=FlashInferAttention,
    )
    runner._attention_runtime_features = AttentionRuntimeFeatures()
    runner._mapping = object()
    runner._buffers = SimpleNamespace(cache_indirection=cache_indirection)
    runner._attn_metadata = None
    runner._encoder_config = SimpleNamespace(is_encoder_decoder=False)
    runner._encoder_cuda_graph_runner = Mock(
        enabled=True, config=SimpleNamespace(multi_item_seq_lens=((19, 20),))
    )
    runner._stage_encoder_tokens = Mock(return_value={})

    with patch.object(
        encoder_module,
        "build_attention_metadata",
        side_effect=[metadata, Mock(spec=FlashInferAttentionMetadata, workspace_buffer=None)],
    ) as build_metadata:
        actual = runner._setup_attention_metadata()
        runner._capture_multi_item_cuda_graphs()

    eager, graph = build_metadata.call_args_list
    assert actual is metadata
    assert eager.kwargs["cache_indirection"] is cache_indirection
    assert (eager.kwargs["max_batch_size"], eager.kwargs["max_num_tokens"]) == (128, 131_072)
    assert (graph.kwargs["max_batch_size"], graph.kwargs["max_num_tokens"]) == (2, 39)
    assert metadata.block_ids_per_seq is None
    assert metadata.kv_block_ids_per_seq is None


def test_encoder_decoder_attention_metadata_omits_decoder_cache_indirection() -> None:
    metadata = SimpleNamespace(
        block_ids_per_seq=object(),
        kv_block_ids_per_seq=object(),
    )
    runner = object.__new__(EncoderStage)
    runner._model = SimpleNamespace(model_config=object())
    runner._config = SimpleNamespace(
        max_batch_size=4,
        max_num_tokens=16,
        max_beam_width=2,
        attention_backend=TrtllmAttention,
    )
    runner._attention_runtime_features = AttentionRuntimeFeatures()
    runner._mapping = object()
    runner._encoder_config = SimpleNamespace(is_encoder_decoder=True)

    with patch.object(
        encoder_module,
        "build_attention_metadata",
        return_value=metadata,
    ) as build_metadata:
        runner._create_attention_metadata()

    assert build_metadata.call_args.kwargs["cache_indirection"] is None


def test_multi_item_batch_bypasses_regular_encoder_graph() -> None:
    """`maybe_get_cuda_graph` hands back a captured graph before it rejects multi-item
    scoring, and its rejection sits behind `_capture_allowed`, so the runner must refuse
    the batch itself or the replay would silently drop `multi_item_part_lens`."""
    runner = object.__new__(EncoderRunner)

    @contextmanager
    def pad_batch(inputs: dict[str, object], batch_size: int) -> Iterator[dict[str, object]]:
        yield dict(inputs)

    graph_runner = SimpleNamespace(
        pad_batch=pad_batch,
        # A captured hit: what a runtime batch matching a warmed key would get.
        maybe_get_cuda_graph=Mock(return_value=(object(), (1, 4, 4))),
        is_encoder_decoder=False,
    )
    runner._encoder_cuda_graph_runner = graph_runner
    inputs = {
        "input_ids": [11, 12, 13, 14],
        "seq_lens": [4],
        "multi_item_part_lens": [[1, 1]],
    }

    assert runner._prepare_encoder_graph_inputs(inputs, object()) is None
    graph_runner.maybe_get_cuda_graph.assert_not_called()


@pytest.mark.parametrize(
    ("input_ids", "sequence_lengths", "multi_item_part_lens", "message"),
    [
        ([1, 2], [], None, "at least one request"),
        ([1, 2], [1], None, "sum of seq_lens"),
        ([1, 2], [1, 1], [[1]], "provided for all requests or for none"),
        # A negative length passes the sum check and would reach attention metadata.
        ([1, 2], [3, -1], None, "must not be negative"),
        ([1, 2], [2], [[]], "at least two elements"),
        ([1, 2], [2], [[1]], "at least two elements"),
        ([1, 2, 3, 4], [4], [[1, -1, 1]], "lengths must not be negative"),
        ([1, 2, 3, 4], [4], [[1, 0]], "inconsistent with prompt length"),
    ],
)
def test_packed_inputs_reject_inconsistent_request_boundaries(
    input_ids: list[int],
    sequence_lengths: list[int],
    multi_item_part_lens: list[list[int]] | None,
    message: str,
) -> None:
    runner = object.__new__(EncoderRunner)

    with pytest.raises(ValueError, match=message):
        runner._prepare_inputs(PackedInputs(input_ids, sequence_lengths, multi_item_part_lens))


@pytest.mark.parametrize(
    "reserved_name",
    [
        "input_ids",
        "seq_lens",
        "multi_item_part_lens",
        "attn_metadata",
        "return_context_logits",
    ],
)
def test_encoder_runner_rejects_model_inputs_owned_by_the_runner(reserved_name: str) -> None:
    runner = object.__new__(EncoderRunner)
    runner._encoder_cuda_graph_runner = SimpleNamespace(enabled=False)

    with pytest.raises(ValueError, match=reserved_name):
        runner._prepare_inputs(PackedInputs([11, 12], [2], model_inputs={reserved_name: object()}))


def test_forward_packed_uses_encoder_device_until_execution_finishes() -> None:
    runner = _graph_enabled_runner()
    runner._model.extra_attrs = {}
    device = torch.device("cuda:0")
    runner._buffers = SimpleNamespace(input_ids_cuda=SimpleNamespace(device=device))
    steps = []

    @contextmanager
    def guard(selected: torch.device) -> Iterator[None]:
        assert selected == device
        steps.append("enter")
        yield
        steps.append("exit")

    runner._prepare_inputs = Mock(side_effect=lambda batch: steps.append("prepare"))
    staged = Mock()
    staged.record.side_effect = lambda: steps.append("record")
    runner._execute_prepared = Mock(side_effect=lambda *args, **kwargs: steps.append("execute"))
    with patch("torch.cuda.device", guard):
        runner.forward_packed(PackedInputs([11], [1]), inputs_staged=staged)

    assert steps == ["enter", "prepare", "record", "execute", "exit"]


def test_encoder_runner_forwards_model_inputs_to_eager_preparation() -> None:
    expected = EncoderPreparedInputs({}, sequence_lengths=[2])
    runner = object.__new__(EncoderRunner)
    runner._encoder_cuda_graph_runner = SimpleNamespace(enabled=False)
    runner._prepare_encoder_batch = Mock(return_value=expected)
    token_type_ids = torch.tensor([0, 1])

    actual = runner._prepare_inputs(
        PackedInputs([11, 12], [2], model_inputs={"token_type_ids": token_type_ids})
    )

    assert actual is expected
    runner._prepare_encoder_batch.assert_called_once_with(
        [11, 12],
        [2],
        multi_item_part_lens=None,
        model_inputs={"token_type_ids": token_type_ids},
        allow_cuda_graph=False,
    )


def test_encoder_stages_tokens_before_host_or_device_positions() -> None:
    class DevicePositions(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    runner = object.__new__(EncoderRunner)
    runner._buffers = SimpleNamespace(
        input_ids_cuda=torch.empty(3, dtype=torch.int),
        position_ids_cuda=torch.empty(3, dtype=torch.int),
    )
    copier = Mock(wraps=device_copy.DeviceCopier(device_copy.CopyPlan(), torch.device("cpu")))
    with (
        device_copy.active(copier),
        patch.object(encoder_module, "prefer_pinned", return_value=False),
    ):
        first = runner._stage_encoder_tokens([11, 12], [2], None, position_ids=[0, 1])
        assert first["input_ids"].tolist() == [11, 12]
        assert first["position_ids"].tolist() == [[0, 1]]
        positions = torch.tensor([2, 3]).as_subclass(DevicePositions)
        second = runner._stage_encoder_tokens([13, 14], [2], None, position_ids=positions)
        assert second["input_ids"].tolist() == [13, 14]
        assert second["position_ids"].tolist() == [[2, 3]]

    assert [call.args[0] for call in copier.copy.call_args_list] == [
        CopySite.ENCODER_INPUT_IDS,
        CopySite.ENCODER_POSITION_IDS,
        CopySite.ENCODER_INPUT_IDS,
        CopySite.ENCODER_POSITION_IDS_D2D,
    ]


class _PaddingSafeScorer(torch.nn.Module):
    supports_multi_item_padding = True


def _graph_enabled_runner(
    *, attention_backend: type[AttentionBackend] = TrtllmAttention
) -> EncoderRunner:
    """An EncoderRunner whose graph runner is enabled but has no declared extra inputs."""
    runner = object.__new__(EncoderRunner)
    runner._model = _PaddingSafeScorer()
    runner._encoder_cuda_graph_runner = SimpleNamespace(
        enabled=True,
        config=SimpleNamespace(multi_item_seq_lens=((4,),)),
        extra_input_specs=[],
        supports_metadata_type=EncoderCUDAGraphRunner.supports_metadata_type,
    )
    runner._config = SimpleNamespace(attention_backend=attention_backend)
    runner._prepare_encoder_batch = Mock(
        return_value=EncoderPreparedInputs({}, sequence_lengths=[2])
    )
    return runner


def test_encoder_runner_rejects_undeclared_tensor_input_when_graph_is_usable() -> None:
    runner = _graph_enabled_runner()

    with pytest.raises(ValueError, match="not declared"):
        runner._prepare_inputs(
            PackedInputs([11, 12], [2], model_inputs={"token_type_ids": torch.tensor([0, 1])})
        )


@pytest.mark.parametrize(("parts", "padding"), [([2, 3], [3, 3, 3, 0]), ([3, 3], [3, 3, 3])])
def test_multi_item_graph_pads_whole_items(parts: list[int], padding: list[int]) -> None:
    runner = _graph_enabled_runner()
    metadata = Mock()
    key = encoder_module.MultiItemEncoderKey((20,))
    runner._encoder_cuda_graph_runner.multi_item_graph_metadata = Mock(return_value=(metadata, key))
    runner._stage_encoder_tokens = Mock(return_value={})
    length = sum(parts) + len(parts)
    tokens = list(range(length))

    runner._prepare_inputs(PackedInputs(tokens, [length], [parts], gather_context_logits=True))

    metadata.update_multi_item_cuda_graph.assert_called_once_with([[*parts, *padding]])
    (padded,) = metadata.update_multi_item_cuda_graph.call_args.args[0]
    assert sum(padded) + len(padded) == 20
    assert max(padded[1:]) == 3
    runner._stage_encoder_tokens.assert_called_once_with(
        tokens + [0] * (20 - length), (20,), [padded]
    )


@pytest.mark.parametrize(
    ("method", "has_scale", "force_dynamic", "width", "expect_eager"),
    [
        (FP8QDQLinearMethod(), True, True, 8, True),
        (FP8QDQLinearMethod(), False, False, 8, True),
        (FP8QDQLinearMethod(), True, False, 8, False),
        (FP8QDQLinearMethod(), True, True, 4, False),
        (W8A16FP8LinearMethod(), False, False, 8, False),
        (NVFP4LinearMethod(), True, True, 8, True),
        (NVFP4LinearMethod(), True, False, 8, False),
        (W4A8NVFP4FP8LinearMethod(), False, False, 8, True),
        (W4A8MXFP4FP8LinearMethod(), True, False, 8, True),
        (W4A8MXFP4MXFP8LinearMethod(), False, False, 8, False),
    ],
)
def test_multi_item_graph_padding_with_activation_scales(
    method: LinearMethodBase, has_scale: bool, force_dynamic: bool, width: int, expect_eager: bool
) -> None:
    runner = _graph_enabled_runner()
    layer = torch.nn.Module()
    layer.quant_method = method
    layer.input_scale = torch.ones(1) if has_scale else None
    layer.force_dynamic_quantization = force_dynamic
    runner._model.add_module("proj", layer)
    metadata = Mock()
    key = encoder_module.MultiItemEncoderKey((width,))
    runner._encoder_cuda_graph_runner.multi_item_graph_metadata = Mock(return_value=(metadata, key))
    runner._stage_encoder_tokens = Mock(return_value={})
    tokens = [11, 12, 13, 14]

    prepared = runner._prepare_inputs(
        PackedInputs(tokens, [4], [[1, 1]], gather_context_logits=True)
    )

    if expect_eager:
        metadata.update_multi_item_cuda_graph.assert_not_called()
        runner._stage_encoder_tokens.assert_not_called()
        runner._prepare_encoder_batch.assert_called_once_with(
            tokens, [4], multi_item_part_lens=[[1, 1]], model_inputs={}, allow_cuda_graph=False
        )
    else:
        assert prepared.multi_item_graph_key == key
        runner._prepare_encoder_batch.assert_not_called()


def test_compiled_multi_item_scorer_keeps_its_padding_opt_in() -> None:
    runner = _graph_enabled_runner()
    runner._model = torch.compile(_PaddingSafeScorer(), backend="eager")
    key = encoder_module.MultiItemEncoderKey((8,))
    runner._encoder_cuda_graph_runner.multi_item_graph_metadata = Mock(return_value=(Mock(), key))
    runner._stage_encoder_tokens = Mock(return_value={})

    prepared = runner._prepare_inputs(
        PackedInputs([11, 12, 13, 14], [4], [[1, 1]], gather_context_logits=True)
    )

    assert prepared.multi_item_graph_key == key


@pytest.mark.parametrize("wrapped", [False, True])
def test_multi_item_padding_requires_the_concrete_scorer_to_opt_in(wrapped: bool) -> None:
    class CustomScorer(_PaddingSafeScorer):
        pass

    runner = _graph_enabled_runner()
    if wrapped:
        runner._model = torch.nn.Module()
        runner._model._orig_mod = _PaddingSafeScorer()
    else:
        runner._model = CustomScorer()
    metadata = Mock()
    key = encoder_module.MultiItemEncoderKey((8,))
    runner._encoder_cuda_graph_runner.multi_item_graph_metadata = Mock(return_value=(metadata, key))
    runner._stage_encoder_tokens = Mock()
    batch = PackedInputs([11, 12, 13, 14], [4], [[1, 1]], gather_context_logits=True)

    runner._prepare_inputs(batch)

    metadata.update_multi_item_cuda_graph.assert_not_called()
    runner._stage_encoder_tokens.assert_not_called()
    runner._prepare_encoder_batch.assert_called_once_with(
        batch.input_ids, [4], multi_item_part_lens=[[1, 1]], model_inputs={}, allow_cuda_graph=False
    )


def test_custom_scorer_requires_matching_python_item_boundaries() -> None:
    runner = _graph_enabled_runner()
    runner._model = torch.nn.Module()
    metadata = Mock(multi_item_part_lens=[[1, 3]])
    key = encoder_module.MultiItemEncoderKey((6,))
    runner._encoder_cuda_graph_runner.multi_item_graph_metadata = Mock(return_value=(metadata, key))
    runner._stage_encoder_tokens = Mock(return_value={})
    tokens = list(range(6))

    exact = runner._prepare_inputs(PackedInputs(tokens, [6], [[1, 3]], gather_context_logits=True))
    assert exact.multi_item_graph_key == key
    runner._prepare_inputs(PackedInputs(tokens, [6], [[2, 2]], gather_context_logits=True))

    metadata.update_multi_item_cuda_graph.assert_not_called()
    runner._stage_encoder_tokens.assert_called_once_with(tokens, (6,), [[1, 3]])
    runner._prepare_encoder_batch.assert_called_once_with(
        tokens, [6], multi_item_part_lens=[[2, 2]], model_inputs={}, allow_cuda_graph=False
    )


@pytest.mark.parametrize("gather_context_logits", [False, True])
def test_multi_item_graph_validates_declared_inputs_before_eager_fallback(
    gather_context_logits: bool,
) -> None:
    runner = _graph_enabled_runner()
    graph = runner._encoder_cuda_graph_runner
    graph.extra_input_specs = [
        EncodeExtraInputSpec(name="score_bias", shape=("batch_size",), dtype="float32")
    ]
    graph.multi_item_graph_metadata = Mock(return_value=(None, None))
    batch = PackedInputs(
        list(range(39)), [19, 20], [[3, 5, 8], [6, 12]], gather_context_logits=gather_context_logits
    )

    with pytest.raises(ValueError, match="missing model_kwargs.*score_bias"):
        runner._prepare_inputs(batch)
    batch.model_inputs.update(some_flag=True, score_bias=torch.ones(2, dtype=torch.int32))
    with pytest.raises(ValueError, match="score_bias.*dtype mismatch"):
        runner._prepare_inputs(batch)
    graph.multi_item_graph_metadata.assert_not_called()
    batch.model_inputs["score_bias"] = torch.ones(2)
    runner._prepare_inputs(batch)
    assert runner._prepare_encoder_batch.call_args.kwargs["model_inputs"] is batch.model_inputs
    assert runner._prepare_encoder_batch.call_args.kwargs["allow_cuda_graph"] is False


@pytest.mark.parametrize("parts", [None, [[1, 1]]])
def test_encoder_graph_declines_sparse_inputs_after_validating_all_fields(
    parts: list[list[int]] | None,
) -> None:
    runner = _graph_enabled_runner()
    graph = runner._encoder_cuda_graph_runner
    graph.extra_input_specs = [
        EncodeExtraInputSpec(name=name, shape=("num_tokens",), dtype="float32")
        for name in ("bias", "scale")
    ]
    key = encoder_module.MultiItemEncoderKey((4,))
    graph.multi_item_graph_metadata = Mock(return_value=(Mock(), key))
    runner._stage_encoder_tokens = Mock(return_value={})
    inputs = {"bias": torch.ones(4).to_sparse(), "scale": torch.ones(3)}
    batch = PackedInputs(
        [11, 12, 13, 14], [4], parts, model_inputs=inputs, gather_context_logits=True
    )

    with pytest.raises(ValueError, match="scale.*length"):
        runner._prepare_inputs(batch)
    inputs["scale"] = torch.ones(4)
    runner._prepare_inputs(batch)
    runner._prepare_encoder_batch.assert_called_once()
    assert runner._prepare_encoder_batch.call_args.kwargs["model_inputs"]["bias"] is inputs["bias"]
    assert runner._prepare_encoder_batch.call_args.kwargs["allow_cuda_graph"] is False
    graph.multi_item_graph_metadata.assert_not_called()

    inputs["bias"] = torch.arange(8, dtype=torch.float32)[::2]
    prepared = runner._prepare_inputs(batch)
    if parts is None:
        assert runner._prepare_encoder_batch.call_args.kwargs["allow_cuda_graph"] is True
    else:
        assert prepared.multi_item_graph_key == key


@pytest.mark.parametrize("gather_context_logits", [False, True])
def test_nested_multi_item_inputs_validate_rows_and_remaining_fields_before_eager(
    gather_context_logits: bool,
) -> None:
    runner = _graph_enabled_runner()
    graph = runner._encoder_cuda_graph_runner
    graph.extra_input_specs = [
        EncodeExtraInputSpec(name="bias", shape=("batch_size", 2), dtype="float32"),
        EncodeExtraInputSpec(name="scale", shape=("batch_size",), dtype="float32"),
    ]
    graph.multi_item_graph_metadata = Mock()
    inputs = {"bias": torch.nested.nested_tensor([torch.ones(2)]), "scale": torch.ones(2)}
    batch = PackedInputs(
        [11, 12, 13, 14],
        [4],
        [[1, 1]],
        model_inputs=inputs,
        gather_context_logits=gather_context_logits,
    )
    with pytest.raises(ValueError, match="scale.*length"):
        runner._prepare_inputs(batch)

    inputs["scale"] = torch.ones(1)
    with patch.object(runner, "_prepare_encoder_batch") as prepare:
        runner._prepare_inputs(batch)
    graph.multi_item_graph_metadata.assert_not_called()
    prepare.assert_called_once()
    assert prepare.call_args.kwargs["model_inputs"]["bias"] is inputs["bias"]
    assert prepare.call_args.kwargs["allow_cuda_graph"] is False

    inputs["bias"] = torch.nested.nested_tensor([torch.ones(3)])
    with pytest.raises(ValueError, match="bias.*shape mismatch"):
        runner._prepare_inputs(batch)


def test_disabled_multi_item_graph_skips_declared_inputs() -> None:
    runner = _graph_enabled_runner()
    graph = runner._encoder_cuda_graph_runner
    graph.enabled = False
    graph.extra_input_specs = [
        EncodeExtraInputSpec(name="score_bias", shape=("batch_size",), dtype="float32")
    ]
    graph.multi_item_graph_metadata = Mock()
    batch = PackedInputs([11, 12, 13, 14], [4], [[1, 1]], gather_context_logits=True)

    with patch.object(runner, "_prepare_encoder_batch") as prepare:
        runner._prepare_inputs(batch)

    graph.multi_item_graph_metadata.assert_not_called()
    prepare.assert_called_once_with(
        batch.input_ids, [4], multi_item_part_lens=[[1, 1]], model_inputs={}, allow_cuda_graph=False
    )


def test_multi_item_batch_runs_eagerly_without_context_logits() -> None:
    runner = _graph_enabled_runner()
    graph = runner._encoder_cuda_graph_runner
    graph.multi_item_graph_metadata = Mock(
        return_value=(Mock(), encoder_module.MultiItemEncoderKey((4,)))
    )
    runner._stage_encoder_tokens = Mock(return_value={})
    batch = PackedInputs([11, 12, 13, 14], [4], [[1, 1]], gather_context_logits=False)

    runner._prepare_inputs(batch)

    graph.multi_item_graph_metadata.assert_not_called()
    runner._prepare_encoder_batch.assert_called_once()
    assert runner._prepare_encoder_batch.call_args.kwargs["multi_item_part_lens"] == [[1, 1]]
    assert runner._prepare_encoder_batch.call_args.kwargs["allow_cuda_graph"] is False


@pytest.mark.parametrize("key", [None, encoder_module.MultiItemEncoderKey((4,))])
def test_multi_item_batch_runs_eagerly_with_undeclared_tensor(
    key: encoder_module.MultiItemEncoderKey | None,
) -> None:
    runner = _graph_enabled_runner()
    runner._encoder_cuda_graph_runner.multi_item_graph_metadata = Mock(
        return_value=(Mock() if key is not None else None, key)
    )
    model_inputs = {"token_type_ids": torch.tensor([0, 1, 0, 1])}

    runner._prepare_inputs(
        PackedInputs(
            [11, 12, 13, 14], [4], [[1, 1]], model_inputs=model_inputs, gather_context_logits=True
        )
    )

    assert runner._prepare_encoder_batch.call_args.kwargs["model_inputs"] is model_inputs
    assert runner._prepare_encoder_batch.call_args.kwargs["allow_cuda_graph"] is False


def test_unsupported_attention_backend_skips_extra_input_validation() -> None:
    """A backend that cannot replay encoder graphs keeps every call eager."""
    runner = _graph_enabled_runner(attention_backend=SimpleNamespace(Metadata=AttentionMetadata))

    runner._prepare_inputs(
        PackedInputs([11, 12], [2], model_inputs={"token_type_ids": torch.tensor([0, 1])})
    )

    assert runner._prepare_encoder_batch.call_args.kwargs["allow_cuda_graph"] is False


def test_encoder_graph_supports_only_trtllm_attention_metadata() -> None:
    class _TrtllmSubclassMetadata(TrtllmAttentionMetadata):
        pass

    assert EncoderCUDAGraphRunner.supports_metadata_type(TrtllmAttentionMetadata)
    assert EncoderCUDAGraphRunner.supports_metadata_type(_TrtllmSubclassMetadata)
    assert not EncoderCUDAGraphRunner.supports_metadata_type(AttentionMetadata)


def test_encoder_runner_forwards_eager_model_inputs_and_gathers_logits() -> None:
    metadata = SimpleNamespace(on_update_kv_lens=Mock())
    model_forward = Mock(return_value={"logits": torch.arange(12).reshape(3, 4)})
    runner = object.__new__(EncoderRunner)
    runner._model_caller = model_forward
    runner._config = SimpleNamespace(without_logits=False)
    inputs = {
        "input_ids": torch.tensor([1, 2, 3]),
        "position_ids": torch.tensor([[0, 1, 2]]),
        "token_type_ids": torch.tensor([0, 1, 1]),
        "attn_metadata": metadata,
    }

    outputs = runner._forward_step(
        inputs,
        gather_context_logits=True,
    )

    torch.testing.assert_close(outputs["logits"], torch.arange(12).reshape(3, 4))
    metadata.on_update_kv_lens.assert_called_once_with()
    model_forward.assert_called_once_with(**inputs, return_context_logits=True)


def test_encoder_capture_runs_warmup_then_capture_and_restores_phase() -> None:
    events: list[bool] = []

    @contextmanager
    def allow_capture() -> Iterator[None]:
        yield

    runner = object.__new__(EncoderRunner)
    runner._encoder_cuda_graph_runner = SimpleNamespace(
        enabled=True,
        is_warmup_only=False,
        allow_capture=allow_capture,
    )
    runner._run_encoder_capture_pass = Mock(
        side_effect=lambda *_: events.append(runner._encoder_cuda_graph_runner.is_warmup_only)
    )

    runner._capture_encoder_cuda_graphs(Mock(), Mock())

    assert events == [True, False]
    assert not runner._encoder_cuda_graph_runner.is_warmup_only


def test_token_graph_capture_and_replay_enter_moe_iteration_context() -> None:
    load_balancer = object()
    context_balancers: list[object | None] = []
    capture_forward_calls: list[dict[str, object]] = []

    @contextmanager
    def moe_context(balance: object | None) -> Iterator[None]:
        context_balancers.append(balance)
        yield

    class _GraphRunner:
        feature_mode = False
        is_warmup_only = False

        @staticmethod
        def needs_capture(key: tuple[int, int, int]) -> bool:
            return True

        @staticmethod
        def capture(
            key: tuple[int, int, int],
            forward: Callable[[dict[str, object]], dict[str, torch.Tensor]],
            inputs: dict[str, object],
        ) -> dict[str, torch.Tensor]:
            capture_forward_calls.append(inputs)
            return forward(inputs)

        @staticmethod
        def replay(key: tuple[int, int, int], inputs: dict[str, object]) -> dict[str, torch.Tensor]:
            return {"logits": torch.tensor([[2.0]])}

    runner = object.__new__(EncoderRunner)
    runner._moe_load_balancer = load_balancer
    runner._encoder_cuda_graph_runner = _GraphRunner()
    prepared = EncoderPreparedInputs(
        {"input_ids": object()},
        sequence_lengths=[1],
        graph_key=(1, 1, 1),
    )
    forward = Mock(return_value={"logits": torch.tensor([[1.0]])})

    with patch.object(encoder_module, "MoeLoadBalancerIterContext", side_effect=moe_context):
        outputs = runner._execute_encoder_cuda_graph(prepared, forward)

    torch.testing.assert_close(outputs["logits"], torch.tensor([[2.0]]))
    assert capture_forward_calls == [prepared.kwargs]
    assert context_balancers == [load_balancer, load_balancer]
    forward.assert_called_once_with(prepared.kwargs)


def _warmup_runner(*, world_size: int) -> EncoderRunner:
    runner = object.__new__(EncoderRunner)
    runner._dist = SimpleNamespace(world_size=world_size)
    runner._mapping = SimpleNamespace(dwdp_enabled=False)
    runner._buffers = SimpleNamespace(input_ids_cuda=torch.empty(0, dtype=torch.int32))
    runner._encoder_cuda_graph_runner = SimpleNamespace(
        enabled=True,
        config=SimpleNamespace(multi_item_seq_lens=()),
        build_capture_sequence_lengths=Mock(return_value=[1]),
        extra_input_specs=[],
    )
    runner._prepare_encoder_batch = Mock(
        return_value=EncoderPreparedInputs({}, sequence_lengths=[1])
    )
    return runner


def test_encoder_warmup_recovers_from_oom_when_not_distributed() -> None:
    runner = _warmup_runner(world_size=1)
    runner._execute_prepared = Mock(side_effect=[torch.OutOfMemoryError("OOM"), {}])

    with patch("torch.cuda.empty_cache") as empty_cache, patch("torch.cuda.synchronize"):
        runner._run_warmup_shapes([(2, 16, 8), (1, 8, 8)])

    assert runner._execute_prepared.call_count == 2
    empty_cache.assert_called_once_with()


def test_encoder_warmup_oom_is_fatal_when_distributed() -> None:
    runner = _warmup_runner(world_size=2)
    error = torch.OutOfMemoryError("OOM")
    runner._execute_prepared = Mock(side_effect=error)

    with patch("torch.cuda.empty_cache"), patch("torch.cuda.synchronize"):
        with pytest.raises(torch.OutOfMemoryError) as raised:
            runner._run_warmup_shapes([(2, 16, 8), (1, 8, 8)])

    assert raised.value is error
    runner._execute_prepared.assert_called_once_with(runner._prepare_encoder_batch.return_value)


@pytest.mark.parametrize("nested", [True, False])
def test_encoder_warmup_runs_nested_output_models_eagerly(nested: bool) -> None:
    runner = _warmup_runner(world_size=1)
    runner._model = SimpleNamespace(extra_attrs={})
    runner._config = SimpleNamespace(max_batch_size=2, max_num_tokens=8, max_seq_len=4)
    logits = torch.ones(5, 2)
    if nested:
        logits = torch.nested.nested_tensor([logits[:2], logits[2:]])
    runner._execute_prepared = Mock(return_value={"logits": logits})
    runner._run_autotuner_warmup = Mock()
    runner._capture_encoder_cuda_graphs = Mock()

    with (
        patch.object(encoder_module.AutoTuner, "get"),
        patch("torch.cuda.empty_cache"),
        patch("torch.cuda.synchronize"),
        patch.object(encoder_module.logger, "warning") as warning,
    ):
        runner.warmup()

    assert runner._encoder_cuda_graph_runner.enabled is not nested
    assert warning.called is nested


def test_encoder_warmup_stays_within_a_one_token_budget() -> None:
    runner = _warmup_runner(world_size=1)
    runner._encoder_cuda_graph_runner.build_capture_sequence_lengths = (
        EncoderCUDAGraphRunner.build_capture_sequence_lengths
    )
    runner._model = SimpleNamespace(extra_attrs={})
    runner._config = SimpleNamespace(max_batch_size=1, max_num_tokens=1, max_seq_len=4)
    runner._prepare_capture_inputs = Mock(
        return_value=EncoderPreparedInputs({}, sequence_lengths=[1])
    )
    runner._execute_prepared = Mock(return_value={"logits": torch.ones(1, 2)})
    runner._run_autotuner_warmup = Mock()
    runner._capture_encoder_cuda_graphs = Mock()

    with (
        patch.object(encoder_module.AutoTuner, "get"),
        patch("torch.cuda.empty_cache"),
        patch("torch.cuda.synchronize"),
    ):
        runner.warmup()

    warmup_batches = [call.args[0] for call in runner._prepare_capture_inputs.call_args_list]
    assert warmup_batches
    assert all(sum(batch) <= 1 for batch in warmup_batches)


def _capture_input_runner(extra_input_specs: list[EncodeExtraInputSpec]) -> EncoderRunner:
    runner = object.__new__(EncoderRunner)
    runner._encoder_cuda_graph_runner = SimpleNamespace(extra_input_specs=extra_input_specs)
    runner._prepare_encoder_batch = Mock(
        return_value=EncoderPreparedInputs({}, sequence_lengths=[3, 5])
    )
    return runner


def test_capture_inputs_build_zero_stand_ins_for_declared_extra_inputs() -> None:
    runner = _capture_input_runner(
        [
            EncodeExtraInputSpec(name="feat", shape=("batch_size", 40), dtype="int32"),
            EncodeExtraInputSpec(name="embeds", shape=("num_tokens", 768), dtype="float16"),
        ]
    )

    # 8 tokens across 2 requests, so swapping the two symbolic sizes would fail.
    runner._prepare_capture_inputs([3, 5])

    input_ids, sequence_lengths = runner._prepare_encoder_batch.call_args.args
    model_inputs = runner._prepare_encoder_batch.call_args.kwargs["model_inputs"]
    assert input_ids == [0] * 8
    assert sequence_lengths == [3, 5]
    assert set(model_inputs) == {"feat", "embeds"}
    for name, shape, dtype in (
        ("feat", (2, 40), torch.int32),
        ("embeds", (8, 768), torch.float16),
    ):
        stand_in = model_inputs[name]
        assert stand_in.shape == shape
        assert stand_in.dtype == dtype
        assert not stand_in.any()


def test_capture_inputs_without_declared_extra_inputs_pass_no_model_inputs() -> None:
    runner = _capture_input_runner([])

    runner._prepare_capture_inputs([3, 5])

    assert runner._prepare_encoder_batch.call_args.kwargs["model_inputs"] is None


@pytest.mark.parametrize("release_nccl_window_owners", [True, False])
def test_encoder_release_clears_owned_graph_backend(release_nccl_window_owners: bool) -> None:
    runner = object.__new__(EncoderRunner)
    runner._encoder_cuda_graph_runner = Mock()

    runner.release_graphs(release_nccl_window_owners=release_nccl_window_owners)

    runner._encoder_cuda_graph_runner.clear.assert_called_once_with(
        release_nccl_window_owners=release_nccl_window_owners
    )


def _scheduled_request(
    seq_slot: int,
    tokens: list[int],
    *,
    position_ids: list[int] | None = None,
    multimodal_data: dict | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        get_tokens=Mock(return_value=tokens),
        py_seq_slot=seq_slot,
        py_position_ids=position_ids,
        py_multimodal_data=multimodal_data,
    )


def _scheduled_inputs(requests: list[SimpleNamespace]) -> ScheduledInputs:
    return ScheduledInputs(
        batch=SimpleNamespace(context_requests=requests), gather_context_logits=True
    )


def test_scheduled_requests_pack_into_one_batch_with_filled_position_ids() -> None:
    first = _scheduled_request(3, [11, 12, 13])
    second = _scheduled_request(1, [21, 22], position_ids=[5, 6])

    packed = object.__new__(EncoderRunner)._pack_scheduled(_scheduled_inputs([first, second]))

    assert packed == PackedInputs(
        [11, 12, 13, 21, 22],
        [3, 2],
        model_inputs={"position_ids": [0, 1, 2, 5, 6]},
        gather_context_logits=True,
    )
    assert (first.py_batch_idx, second.py_batch_idx) == (3, 1)


def test_scheduled_requests_reject_multimodal_inputs() -> None:
    request = _scheduled_request(0, [1, 2], multimodal_data={"image": object()})

    with pytest.raises(ValueError, match="cannot carry multimodal inputs"):
        object.__new__(EncoderRunner)._pack_scheduled(_scheduled_inputs([request]))


def test_multi_item_replay_trims_each_slot_including_the_last() -> None:
    runner = object.__new__(EncoderRunner)
    runner._encoder_cuda_graph_runner = SimpleNamespace(get_graph_pool=Mock(return_value=None))
    logits = torch.arange(13).view(-1, 1)
    runner._execute_encoder_cuda_graph = Mock(return_value={"logits": logits})
    prepared = EncoderPreparedInputs(
        {},
        sequence_lengths=[4, 5],
        multi_item_graph_key=encoder_module.MultiItemEncoderKey((6, 7)),
    )

    output = runner._execute_prepared(prepared, gather_context_logits=True)

    logits.fill_(-1)
    assert output["logits"].flatten().tolist() == [0, 1, 2, 3, 6, 7, 8, 9, 10]


def test_encoder_graph_rejects_nested_outputs() -> None:
    runner = object.__new__(EncoderRunner)
    runner._encoder_cuda_graph_runner = SimpleNamespace(get_graph_pool=Mock(return_value=None))
    nested = torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])
    runner._execute_encoder_cuda_graph = Mock(return_value={"logits": nested})
    prepared = EncoderPreparedInputs({}, sequence_lengths=[2, 3], graph_key=(2, 8, 4))

    with pytest.raises(ValueError, match="require dense outputs"):
        runner._execute_prepared(prepared)


def test_scheduled_encoder_args_reject_extra_model_inputs() -> None:
    llm_args = TorchLlmArgs(
        model="dummy",
        cuda_graph_config=EncodeCudaGraphConfig(
            batch_sizes=[1],
            num_tokens=[8],
            seq_lens=[8],
            extra_model_inputs=[
                EncodeExtraInputSpec(name="token_type_ids", shape=("num_tokens",), dtype="int32")
            ],
        ),
    )

    with pytest.raises(ValueError, match="can only be supplied through LLM.encode"):
        resolve_scheduled_encoder_args(llm_args)


def test_scheduled_encoder_args_reject_multi_item_graphs() -> None:
    llm_args = TorchLlmArgs(
        model="dummy", cuda_graph_config=EncodeCudaGraphConfig(multi_item_seq_lens=[[4]])
    )
    with pytest.raises(ValueError, match=r"Multi-item encoder CUDA graphs require LLM\.encode\(\)"):
        resolve_scheduled_encoder_args(llm_args)


@pytest.mark.parametrize("backend", ["piecewise", "breakable"])
@pytest.mark.parametrize("mm_encoder_only", [False, True])
def test_scheduled_encoder_args_drop_prefill_cuda_graphs(
    backend: str, mm_encoder_only: bool
) -> None:
    llm_args = TorchLlmArgs(
        model="dummy", prefill_cuda_graph_backend=backend, mm_encoder_only=mm_encoder_only
    )

    with patch.object(encoder_module.logger, "warning") as warning:
        resolved = resolve_scheduled_encoder_args(llm_args)

    warning.assert_called_once()
    graph_setting = (
        "multimodal_config.encoder_cuda_graph"
        if mm_encoder_only
        else "cuda_graph_config=EncodeCudaGraphConfig(...)"
    )
    assert graph_setting in warning.call_args.args[0]
    assert "torch_compile_config still applies" not in warning.call_args.args[0]
    assert ("the default torch_compile_config is dropped" in warning.call_args.args[0]) == (
        backend == "piecewise"
    )
    assert resolved.prefill_cuda_graph_backend == PrefillCudaGraphBackend.DISABLED
    assert resolved.torch_compile_config is None
    assert llm_args.prefill_cuda_graph_backend == PrefillCudaGraphBackend(backend)


@pytest.mark.parametrize("mm_encoder_only", [False, True])
def test_scheduled_encoder_args_keep_explicit_compile_config(mm_encoder_only: bool) -> None:
    compile_config = TorchCompileConfig(max_num_streams=1)
    llm_args = TorchLlmArgs(
        model="dummy",
        prefill_cuda_graph_backend="piecewise",
        torch_compile_config=compile_config,
        mm_encoder_only=mm_encoder_only,
    )

    with patch.object(encoder_module.logger, "warning") as warning:
        resolved = resolve_scheduled_encoder_args(llm_args)

    warning.assert_called_once()
    assert "torch_compile_config still applies" in warning.call_args.args[0]
    assert resolved.prefill_cuda_graph_backend == PrefillCudaGraphBackend.DISABLED
    assert resolved.torch_compile_config == compile_config


def test_scheduled_encoder_args_keep_supported_settings() -> None:
    llm_args = TorchLlmArgs(model="dummy")

    assert resolve_scheduled_encoder_args(llm_args) is llm_args
