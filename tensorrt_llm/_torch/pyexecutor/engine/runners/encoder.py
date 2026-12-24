# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model runners for encoder-only and encoder-decoder encoder execution."""

from __future__ import annotations

import gc
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cached_property, partial
from typing import Any

import torch
from torch import nn
from typing_extensions import Self

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionBackend,
    AttentionMetadata,
    AttentionRuntimeFeatures,
    MultiItemCudaGraphMetadata,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.distributed import Distributed
from tensorrt_llm._torch.memory_buffer_utils import with_shared_pool
from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import (
    MoeLoadBalancer,
    MoeLoadBalancerIterContext,
)
from tensorrt_llm._torch.nccl_window_tensor_scope import discard_nccl_window_tensor_outputs
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import (
    _ENCODER_SOURCE_SEQ_LENS,
    EncoderCUDAGraphRunner,
    EncoderCUDAGraphRunnerConfig,
    EncoderKeyType,
    MultiItemCaptureSkip,
    MultiItemEncoderKey,
)
from tensorrt_llm._torch.pyexecutor.device_copy import CopySite
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager
from tensorrt_llm._torch.utils import torch_multi_arange, with_model_extra_attrs
from tensorrt_llm._utils import maybe_pin_memory, nvtx_range, prefer_pinned
from tensorrt_llm.llmapi.llm_args import (
    ENCODER_RESERVED_INPUT_NAMES,
    ENCODER_RUNNER_MANAGED_INPUTS,
    EncodeCudaGraphConfig,
    EncodeExtraInputSpec,
    PrefillCudaGraphBackend,
    TorchCompileConfig,
    TorchLlmArgs,
    validate_token_encoder_bucket_config,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ...config_utils import is_mla
from ..cuda_graph import (
    cuda_graph_capture,
    cuda_graph_disabled,
    filter_cuda_graph_batch_sizes,
    filter_cuda_graph_num_tokens,
    filter_cuda_graph_seq_lens,
)
from ..input_buffers import InputBuffers
from ..metadata import build_attention_metadata
from ..model_call import ModelCaller
from .interface import (
    PackedInputs,
    PreparedInputs,
    RunnerConfig,
    ScheduledInputs,
    ScheduledModelRunner,
)


@dataclass(frozen=True, kw_only=True)
class EncoderConfig(RunnerConfig):
    """Encoder-specific fields shared by runner configuration types."""

    enable_autotuner: bool
    cuda_graph_enabled: bool
    cuda_graph_padding_enabled: bool
    cuda_graph_batch_sizes: list[int]
    cuda_graph_num_tokens: list[int]
    cuda_graph_seq_lens: list[int]
    max_cuda_graph_batch_size: int
    max_cuda_graph_num_tokens: int
    is_encoder_decoder: bool
    use_fixed_sequence_slots: bool
    feature_shape: tuple[int, ...] | None = None
    feature_dtype: torch.dtype | None = None
    fixed_seq_len: int | None = None
    # Tensor kwargs the caller declared via EncodeCudaGraphConfig.extra_model_inputs
    # and will pass to LLM.encode(**model_kwargs).
    extra_model_inputs: list[EncodeExtraInputSpec] = field(default_factory=list)
    multi_item_seq_lens: tuple[tuple[int, ...], ...] = ()

    @classmethod
    def create(
        cls,
        *,
        model: nn.Module,
        mapping: Mapping,
        graph_config: EncodeCudaGraphConfig | None,
        max_batch_size: int,
        max_num_tokens: int,
        max_seq_len: int,
        max_beam_width: int,
        without_logits: bool,
        attention_backend: type[AttentionBackend],
        enable_autotuner: bool,
        is_encoder_decoder: bool,
    ) -> Self:
        """Resolve encoder settings and construct the concrete runner config."""
        batch_sizes = list(graph_config.batch_sizes or []) if graph_config is not None else []
        num_tokens = list(graph_config.num_tokens or []) if graph_config is not None else []
        seq_lens = list(graph_config.seq_lens or []) if graph_config is not None else []
        enable_padding = graph_config.enable_padding if graph_config is not None else False
        requested_layouts = graph_config.multi_item_seq_lens if graph_config else None
        multi_item_layouts = tuple(dict.fromkeys(map(tuple, requested_layouts or ())))

        unwrapped_model = getattr(model, "_orig_mod", model)
        graph_spec_fn = getattr(unwrapped_model, "encoder_graph_spec", None)
        model_graph_spec = graph_spec_fn() if graph_spec_fn is not None else None

        if multi_item_layouts:
            if (
                is_encoder_decoder
                or model_graph_spec is not None
                or mapping.world_size != 1
                or not attention_backend.support_multi_item_scoring()
                or not issubclass(attention_backend.Metadata, MultiItemCudaGraphMetadata)
                or is_mla(model.model_config.pretrained_config)
            ):
                logger.warning(
                    "Multi-item encoder CUDA graphs require a backend with fixed-layout "
                    "support and a single-device token encoder with logits, without MLA. "
                    "Multi-item capture is disabled."
                )
                multi_item_layouts = ()
            elif any(
                len(layout) > max_batch_size
                or max(layout) > max_seq_len
                or sum(layout) > max_num_tokens
                for layout in multi_item_layouts
            ):
                raise ValueError(
                    "multi_item_seq_lens exceed the encoder's batch, sequence or token limits"
                )

        if (
            graph_config is not None
            and model_graph_spec is None
            and (not multi_item_layouts or num_tokens)
        ):
            config_error = validate_token_encoder_bucket_config(
                num_tokens,
                seq_lens,
                stays_eager=not is_encoder_decoder,
            )
            if config_error is not None:
                if not is_encoder_decoder:
                    logger.warning(config_error)
                else:
                    raise ValueError(config_error)

        feature_shape = None
        feature_dtype = None
        fixed_seq_len = None
        if graph_config is not None and is_encoder_decoder and model_graph_spec is not None:
            if mapping.tp_size > 1:
                logger.warning(
                    "Feature-mode encoder CUDA graphs require TP=1; the encoder phase stays eager."
                )
            else:
                feature_shape, feature_dtype, fixed_seq_len = model_graph_spec

        filtered_batch_sizes = (
            filter_cuda_graph_batch_sizes(
                batch_sizes,
                max_batch_size,
                max_num_tokens,
                fixed_seq_len or 1,
                enable_padding,
            )
            if batch_sizes
            else []
        )
        filtered_num_tokens = (
            filter_cuda_graph_num_tokens(
                num_tokens,
                max_num_tokens,
                enable_padding,
            )
            if num_tokens
            else []
        )
        filtered_seq_lens = (
            filter_cuda_graph_seq_lens(
                seq_lens,
                max_seq_len,
                enable_padding,
            )
            if seq_lens
            else []
        )

        if feature_shape is not None:
            graph_shapes_available = bool(filtered_batch_sizes)
            if not graph_shapes_available:
                logger.warning(
                    "Feature-mode encoder CUDA graphs have no batch size within "
                    f"the {max_num_tokens} token budget; the encoder phase stays eager."
                )
                feature_shape = None
                feature_dtype = None
                fixed_seq_len = None
        elif model_graph_spec is not None:
            graph_shapes_available = False
            if graph_config is not None:
                logger.warning(
                    "This model consumes fixed-shape encoder features, but feature "
                    "CUDA graphs are unavailable; the encoder phase stays eager."
                )
        else:
            graph_shapes_available = bool(filtered_num_tokens and filtered_seq_lens)

        cuda_graph_enabled = graph_config is not None and (
            graph_shapes_available or bool(multi_item_layouts)
        )
        max_graph_batch_size = filtered_batch_sizes[-1] if filtered_batch_sizes else 0
        max_graph_num_tokens = (
            max_graph_batch_size * fixed_seq_len
            if feature_shape is not None
            else (filtered_num_tokens[-1] if filtered_num_tokens else 0)
        )
        return cls(
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            max_seq_len=max_seq_len,
            max_beam_width=max_beam_width,
            without_logits=without_logits,
            attention_backend=attention_backend,
            enable_autotuner=enable_autotuner,
            cuda_graph_enabled=cuda_graph_enabled,
            cuda_graph_padding_enabled=enable_padding,
            cuda_graph_batch_sizes=filtered_batch_sizes,
            cuda_graph_num_tokens=filtered_num_tokens,
            cuda_graph_seq_lens=filtered_seq_lens,
            max_cuda_graph_batch_size=max_graph_batch_size,
            max_cuda_graph_num_tokens=max_graph_num_tokens,
            is_encoder_decoder=is_encoder_decoder,
            use_fixed_sequence_slots=(
                is_encoder_decoder
                and hasattr(
                    model.model_config.pretrained_config,
                    "relative_attention_num_buckets",
                )
            ),
            feature_shape=feature_shape,
            feature_dtype=feature_dtype,
            fixed_seq_len=fixed_seq_len,
            extra_model_inputs=(
                list(graph_config.extra_model_inputs) if graph_config is not None else []
            ),
            multi_item_seq_lens=multi_item_layouts,
        )


@dataclass(frozen=True, kw_only=True)
class EncoderPreparedInputs(PreparedInputs):
    """Model arguments, original lengths, and graph selected during preparation."""

    sequence_lengths: list[int]
    graph_key: EncoderKeyType | None = None
    multi_item_graph_key: MultiItemEncoderKey | None = None


class EncoderMixin:
    """Shared no-KV-cache encoder mechanics.

    The concrete runners retain their own input and model-call contracts.
    This mixin owns encoder graph initialization, preparation, and capture
    mechanics. Concrete runners keep execution contexts and output semantics.
    """

    def _initialize_encoder(
        self,
        model: nn.Module,
        config: EncoderConfig,
        *,
        mapping: Mapping,
        dist: Distributed | None,
        moe_load_balancer: MoeLoadBalancer | None,
        attention_runtime_features: AttentionRuntimeFeatures,
    ) -> None:
        self._model = model
        self._mapping = mapping
        self._dist = dist
        self._moe_load_balancer = moe_load_balancer
        self._attention_runtime_features = attention_runtime_features
        self._config = config
        self._encoder_config = config
        self._initialize_encoder_cuda_graph()

    def _initialize_encoder_cuda_graph(self) -> None:
        """Construct the encoder backend from already resolved runner settings."""
        config = self._encoder_config
        self._encoder_cuda_graph_runner = EncoderCUDAGraphRunner(
            EncoderCUDAGraphRunnerConfig(
                use_cuda_graph=config.cuda_graph_enabled,
                cuda_graph_padding_enabled=config.cuda_graph_padding_enabled,
                cuda_graph_batch_sizes=config.cuda_graph_batch_sizes,
                cuda_graph_num_tokens=config.cuda_graph_num_tokens,
                cuda_graph_seq_lens=config.cuda_graph_seq_lens,
                max_cuda_graph_batch_size=config.max_cuda_graph_batch_size,
                max_cuda_graph_num_tokens=config.max_cuda_graph_num_tokens,
                max_num_tokens=self._config.max_num_tokens,
                max_seq_len=self._config.max_seq_len,
                is_encoder_decoder=config.is_encoder_decoder,
                use_fixed_sequence_slots=config.use_fixed_sequence_slots,
                feature_shape=config.feature_shape,
                feature_dtype=config.feature_dtype,
                fixed_seq_len=config.fixed_seq_len,
                cuda_graph_extra_inputs=config.extra_model_inputs,
                multi_item_seq_lens=config.multi_item_seq_lens,
                supports_token_graphs=(
                    not config.multi_item_seq_lens
                    or EncoderCUDAGraphRunner.supports_metadata_type(
                        config.attention_backend.Metadata
                    )
                ),
            )
        )
        if config.feature_shape is not None:
            logger.info(
                "Feature-mode encoder CUDA graphs enabled for batch sizes "
                f"{config.cuda_graph_batch_sizes} "
                f"(fixed_seq_len={config.fixed_seq_len}, "
                f"feature_shape={config.feature_shape})."
            )

        graph_runner = self._encoder_cuda_graph_runner
        # Temporary immutable settings for decoder capture and encoder scheduling.
        self._encoder_graph_shapes = (
            frozenset((bs, nt) for bs, nt, _ in graph_runner.capture_keys)
            if graph_runner.enabled
            else frozenset()
        )
        self._encoder_graph_batch_sizes = (
            tuple(graph_runner.supported_batch_sizes) if graph_runner.enabled else ()
        )
        # Token padding can target a limit between buckets; feature padding cannot.
        self._encoder_graph_pad_to_limit = (
            graph_runner.padding_enabled and not graph_runner.feature_mode
        )

    def _create_attention_metadata(
        self,
        *,
        cache_indirection: torch.Tensor | None = None,
        enable_context_mla_with_cached_kv: bool | None = None,
        max_num_heads_per_kv: int | None = None,
        multi_item_workspace: torch.Tensor | None = None,
        multi_item_layout: tuple[int, ...] | None = None,
    ) -> AttentionMetadata:
        if multi_item_layout is None:
            max_batch_size = self._config.max_batch_size
            max_num_tokens = self._config.max_num_tokens
        else:
            max_batch_size = len(multi_item_layout)
            max_num_tokens = sum(multi_item_layout)
        metadata = build_attention_metadata(
            self._model.model_config,
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            max_beam_width=self._config.max_beam_width,
            attention_backend=self._config.attention_backend,
            attention_runtime_features=self._attention_runtime_features,
            mapping=self._mapping,
            cache_indirection=cache_indirection,
            kv_cache_manager=None,
            enable_context_mla_with_cached_kv=enable_context_mla_with_cached_kv,
            max_num_heads_per_kv=max_num_heads_per_kv,
            multi_item_workspace=multi_item_workspace,
        )
        metadata.block_ids_per_seq = None
        metadata.kv_block_ids_per_seq = None
        return metadata

    def _is_distributed_forward(self) -> bool:
        dist = self._dist
        if dist is None:
            return False
        return dist.world_size > 1 or self._mapping.dwdp_enabled

    def _prepare_encoder_graph_inputs(
        self,
        inputs: dict[str, Any],
        metadata: AttentionMetadata,
    ) -> EncoderPreparedInputs | None:
        """Select and prepare a token encoder graph, leaving eager fallback to the caller."""
        runner = self._encoder_cuda_graph_runner
        sequence_lengths = inputs["seq_lens"]
        # `maybe_get_cuda_graph` returns an already-captured graph before it checks
        # for multi-item scoring, so refusing here is what keeps such a batch eager.
        if inputs.get("multi_item_part_lens") is not None:
            return None
        with runner.pad_batch(inputs, len(sequence_lengths)) as padded_inputs:
            graph_metadata, key = runner.maybe_get_cuda_graph(padded_inputs, metadata)
            if key is None:
                return None
            if runner.is_encoder_decoder:
                runner.retire_staging()
                model_inputs = runner.prepare_encoder_decoder_inputs(
                    padded_inputs, key, sequence_lengths
                )
            else:
                model_inputs = {**padded_inputs, "position_ids": padded_inputs.get("position_ids")}
            graph_metadata.prepare_encoder_cuda_graph_replay(model_inputs["seq_lens"], key[1])
            model_inputs["attn_metadata"] = graph_metadata
            return EncoderPreparedInputs(
                model_inputs,
                sequence_lengths=sequence_lengths,
                graph_key=key,
            )

    def _prepare_encoder_feature_graph_inputs(
        self,
        features: list[torch.Tensor],
        sequence_lengths: list[int],
        request_ids: list[int],
        build_metadata: Callable[[list[int], list[int]], AttentionMetadata],
    ) -> EncoderPreparedInputs | None:
        """Reuse feature graph metadata before allocating any eager metadata."""
        runner = self._encoder_cuda_graph_runner
        if not runner.enabled or not runner.feature_mode:
            return None

        fixed_seq_len = runner.config.fixed_seq_len
        for feature, sequence_length in zip(features, sequence_lengths):
            if (
                sequence_length != fixed_seq_len
                or tuple(feature.shape) != (1, *runner.config.feature_shape)
                or feature.dtype != runner.config.feature_dtype
            ):
                logger.warning_once(
                    "Encoder CUDA Graph request features do not match the "
                    "captured contract; the encoder phase stays eager.",
                    key="encoder_cuda_graph_feature_contract_warning",
                )
                return None
        graph_inputs = {"seq_lens": sequence_lengths, "input_features": features}
        with runner.pad_batch(graph_inputs, len(sequence_lengths)) as padded_inputs:
            padded_sequence_lengths = padded_inputs["seq_lens"]
            graph_metadata, key = runner.captured_graph_metadata(padded_inputs)
            if key is None:
                padded_request_ids = list(request_ids) + [
                    -(index + 1) for index in range(len(padded_sequence_lengths) - len(request_ids))
                ]
                eager_metadata = build_metadata(padded_sequence_lengths, padded_request_ids)
                graph_metadata, key = runner.maybe_get_cuda_graph(padded_inputs, eager_metadata)
            if key is None:
                return None
            padded_inputs["attn_metadata"] = graph_metadata
            if runner.needs_capture(key):
                padded_batch_size, padded_num_tokens, _ = key
                graph_metadata.prepare_encoder_cuda_graph_replay(
                    [fixed_seq_len] * padded_batch_size, padded_num_tokens
                )
            return EncoderPreparedInputs(
                padded_inputs,
                sequence_lengths=sequence_lengths,
                graph_key=key,
            )

    def _encoder_capture_shapes(self) -> Iterator[EncoderKeyType]:
        runner = self._encoder_cuda_graph_runner
        if runner.is_encoder_decoder:
            yield from sorted(runner.capture_keys, reverse=True)
            return

        batch_sizes = sorted(runner.config.cuda_graph_batch_sizes, reverse=True)
        num_tokens_list = sorted(runner.config.cuda_graph_num_tokens)
        seq_lens_list = sorted(runner.config.cuda_graph_seq_lens)
        for batch_size in batch_sizes:
            if batch_size > self._config.max_batch_size:
                continue
            for seq_len_index, max_seq_len in reversed(list(enumerate(seq_lens_list))):
                previous_seq_len = seq_lens_list[seq_len_index - 1] if seq_len_index > 0 else 0
                for token_index, num_tokens in reversed(list(enumerate(num_tokens_list))):
                    previous_num_tokens = num_tokens_list[token_index - 1] if token_index > 0 else 0
                    if (
                        num_tokens < previous_seq_len + batch_size
                        or previous_num_tokens >= batch_size * max_seq_len
                        or num_tokens > batch_size * max_seq_len
                        or max_seq_len > num_tokens
                    ):
                        continue
                    yield batch_size, num_tokens, max_seq_len

    @torch.inference_mode()
    def _capture_encoder_cuda_graphs(
        self,
        prepare_tokens: Callable[[list[int]], EncoderPreparedInputs],
        execute: Callable[[EncoderPreparedInputs], object],
        *,
        build_metadata: Callable[[list[int], list[int]], AttentionMetadata] | None = None,
    ) -> None:
        """Warm all encoder shapes before capturing any, using the same ordered pass."""
        runner = self._encoder_cuda_graph_runner
        if not runner.enabled:
            return
        with cuda_graph_capture(runner):
            runner.is_warmup_only = True
            self._run_encoder_capture_pass(prepare_tokens, execute, build_metadata)
            runner.is_warmup_only = False
            self._run_encoder_capture_pass(prepare_tokens, execute, build_metadata)

    def _run_encoder_capture_pass(
        self,
        prepare_tokens: Callable[[list[int]], EncoderPreparedInputs],
        execute: Callable[[EncoderPreparedInputs], object],
        build_metadata: Callable[[list[int], list[int]], AttentionMetadata] | None,
    ) -> None:
        runner = self._encoder_cuda_graph_runner
        operation = "warmup" if runner.is_warmup_only else "capture"
        num_processed = 0
        logger.info(f"Running encoder CUDA graph {operation} ...")
        for key in self._encoder_capture_shapes():
            if runner.is_encoder_decoder:
                sequence_lengths = runner.get_capture_warmup_sequence_lengths(key)
            else:
                sequence_lengths = runner.build_capture_sequence_lengths(*key)
            if sequence_lengths is None:
                continue
            logger.info(f"Encoder CUDA graph {operation}: key={key}")
            if runner.feature_mode:
                assert build_metadata is not None
                features = [
                    torch.zeros(
                        (1, *runner.config.feature_shape), dtype=runner.config.feature_dtype
                    )
                    for _ in sequence_lengths
                ]
                prepared = self._prepare_encoder_feature_graph_inputs(
                    features,
                    sequence_lengths,
                    list(range(len(sequence_lengths))),
                    build_metadata,
                )
            else:
                prepared = prepare_tokens(sequence_lengths)
            if prepared is None:
                continue
            if runner.is_warmup_only:
                with discard_nccl_window_tensor_outputs(
                    (runner.shared_static_tensors, prepared.kwargs)
                ):
                    execute(prepared)
            else:
                execute(prepared)
            torch.cuda.synchronize()
            num_processed += 1
        logger.info(f"Completed encoder CUDA graph {operation} for {num_processed} graph shape(s).")

    def _execute_encoder_cuda_graph(
        self,
        prepared: EncoderPreparedInputs,
        forward: Callable[[dict[str, Any]], object],
    ) -> object:
        """Capture or replay a prepared encoder graph; the caller owns output semantics."""
        runner = self._encoder_cuda_graph_runner
        key = prepared.multi_item_graph_key or prepared.graph_key
        assert key is not None
        # Only token encoder graphs participate in MoE load-balancer iterations.
        moe_load_balancer = None if runner.feature_mode else self._moe_load_balancer
        capture_outputs = None
        if runner.needs_capture(key):

            def capture_forward(inputs: dict[str, Any]) -> object:
                with MoeLoadBalancerIterContext(moe_load_balancer):
                    return forward(inputs)

            capture_outputs = runner.capture(key, capture_forward, prepared.kwargs)
        if runner.is_warmup_only:
            return capture_outputs
        with MoeLoadBalancerIterContext(moe_load_balancer):
            return runner.replay(key, prepared.kwargs)

    def release_graphs(self, *, release_nccl_window_owners: bool = True) -> None:
        self._encoder_cuda_graph_runner.clear(release_nccl_window_owners=release_nccl_window_owners)


class EncoderRunner(EncoderMixin, ScheduledModelRunner):
    """Run token encoder models through one execution core with two entry points.

    ``forward`` runs scheduled requests by packing them into the view that
    ``forward_packed`` runs for a batch its caller already packed. The runner
    knows nothing about decoder state, cross attention, or cross-KV resources.
    """

    def __init__(
        self,
        model: nn.Module,
        config: EncoderConfig,
        *,
        mapping: Mapping,
        dist: Distributed | None,
        moe_load_balancer: MoeLoadBalancer | None,
        model_caller: ModelCaller,
        attention_runtime_features: AttentionRuntimeFeatures,
    ) -> None:
        self._model_caller = model_caller
        if config.is_encoder_decoder:
            raise ValueError("EncoderRunner cannot run an encoder-decoder model.")
        self._buffers = InputBuffers.allocate(
            max_num_tokens=config.max_num_tokens,
            max_batch_size=config.max_batch_size,
            max_beam_width=config.max_beam_width,
            max_seq_len=config.max_seq_len,
            use_cache_indirection=config.attention_backend.Metadata is TrtllmAttentionMetadata,
        )
        self._initialize_encoder(
            model,
            config,
            mapping=mapping,
            dist=dist,
            moe_load_balancer=moe_load_balancer,
            attention_runtime_features=attention_runtime_features,
        )
        self._attn_metadata: AttentionMetadata | None = None

    @classmethod
    def create(
        cls,
        model: nn.Module,
        *,
        llm_args: TorchLlmArgs,
        mapping: Mapping,
        dist: Distributed | None,
        max_batch_size: int,
        max_num_tokens: int,
        max_seq_len: int,
        max_beam_width: int,
        model_caller: ModelCaller,
        attention_backend: type[AttentionBackend],
        attention_runtime_features: AttentionRuntimeFeatures,
        moe_load_balancer: MoeLoadBalancer | None = None,
    ) -> Self:
        """Build the runner for ``llm_args``.

        Encoder CUDA graphs come only from an ``EncodeCudaGraphConfig`` given as
        ``cuda_graph_config``; ``encoder_cuda_graph_config`` belongs to
        encoder-decoder models.
        """
        graph_config = llm_args.cuda_graph_config
        config = EncoderConfig.create(
            model=model,
            mapping=mapping,
            graph_config=graph_config if isinstance(graph_config, EncodeCudaGraphConfig) else None,
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            max_seq_len=max_seq_len,
            max_beam_width=max_beam_width,
            without_logits=False,
            attention_backend=attention_backend,
            enable_autotuner=llm_args.enable_autotuner,
            is_encoder_decoder=False,
        )
        return cls(
            model,
            config,
            mapping=mapping,
            dist=dist,
            moe_load_balancer=moe_load_balancer,
            model_caller=model_caller,
            attention_runtime_features=attention_runtime_features,
        )

    def _setup_attention_metadata(self) -> AttentionMetadata:
        if self._attn_metadata is None:
            self._attn_metadata = self._create_attention_metadata(
                cache_indirection=self._buffers.cache_indirection
            )
        return self._attn_metadata

    def _model_inputs_to_device(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Move host tensor model inputs of an encode-only inputs dict to the device.

        Only the eager path needs this, since it hands them straight to
        `forward()`. The graph path copies into static buffers instead, so
        callers should not have to pick a device based on whether a graph
        happened to be captured.
        """
        device = self._buffers.input_ids_cuda.device
        moved = {
            name: value.to(device=device, non_blocking=True)
            for name, value in inputs.items()
            if name not in ENCODER_RESERVED_INPUT_NAMES
            and isinstance(value, torch.Tensor)
            and value.device != device
        }
        return {**inputs, **moved} if moved else inputs

    def _prepare_encoder_inputs(
        self,
        input_ids: list[int] | torch.Tensor,
        sequence_lengths: list[int],
        *,
        position_ids: list[int] | torch.Tensor | None = None,
        multi_item_part_lens: list[list[int]] | None = None,
        model_inputs: dict[str, Any] | None = None,
    ) -> PreparedInputs:
        """Prepare one collected EncoderOnly batch for model execution."""
        model_inputs = model_inputs or {}
        batch_size = len(sequence_lengths)

        metadata = self._setup_attention_metadata()
        metadata.seq_lens = torch.tensor(sequence_lengths, dtype=torch.int)
        metadata.num_contexts = batch_size
        metadata.max_seq_len = self._config.max_seq_len
        metadata.request_ids = list(range(batch_size))
        if (
            multi_item_part_lens is not None
            and not self._config.attention_backend.support_multi_item_scoring()
        ):
            raise ValueError("The selected attention backend does not support multi-item scoring.")
        metadata.multi_item_part_lens = multi_item_part_lens
        metadata.prepare_encoder_only()

        staged = self._stage_encoder_tokens(
            input_ids, sequence_lengths, multi_item_part_lens, position_ids=position_ids
        )
        return PreparedInputs(
            {
                **self._model_inputs_to_device(model_inputs),
                **staged,
                "attn_metadata": metadata,
            }
        )

    def _stage_encoder_tokens(
        self,
        input_ids: list[int] | torch.Tensor,
        seq_lens: Sequence[int],
        multi_item_part_lens: list[list[int]] | None,
        *,
        position_ids: list[int] | torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Stage model tokens and positions in the encoder's stable device inputs."""
        actual_num_tokens = len(input_ids)
        if position_ids is None:
            position_ids = self._build_position_ids(
                seq_lens, actual_num_tokens, multi_item_part_lens
            )
        elif not isinstance(position_ids, torch.Tensor):
            position_ids = torch.tensor(position_ids, dtype=torch.int, pin_memory=prefer_pinned())

        input_ids_cpu = torch.tensor(
            input_ids,
            dtype=torch.int,
            pin_memory=prefer_pinned(),
        )
        input_ids_cuda = self._buffers.input_ids_cuda[:actual_num_tokens]
        position_ids_cuda = self._buffers.position_ids_cuda[:actual_num_tokens]
        device_copy.copy(CopySite.ENCODER_INPUT_IDS, input_ids_cuda, input_ids_cpu)
        position_site = (
            CopySite.ENCODER_POSITION_IDS_D2D
            if position_ids.is_cuda
            else CopySite.ENCODER_POSITION_IDS
        )
        device_copy.copy(position_site, position_ids_cuda, position_ids)
        return {"input_ids": input_ids_cuda, "position_ids": position_ids_cuda.unsqueeze(0)}

    def _reject_unsupported_model_inputs(self, model_inputs: dict[str, Any]) -> None:
        reserved_inputs = model_inputs.keys() & ENCODER_RUNNER_MANAGED_INPUTS
        if reserved_inputs:
            raise ValueError(
                f"Model inputs cannot override runner-managed fields: {sorted(reserved_inputs)}"
            )

    def _call_can_use_cuda_graph(self) -> bool:
        """Whether this call could replay an encoder CUDA graph at all.

        This check applies to ordinary encoder graphs. Multi-item layouts
        validate their declared inputs separately before graph lookup.
        """
        runner = self._encoder_cuda_graph_runner
        if not runner.enabled:
            return False
        if not runner.supports_metadata_type(self._config.attention_backend.Metadata):
            logger.warning_once(
                "Encoder CUDA graph only supports TrtllmAttentionMetadata; falling back to eager.",
                key="encoder_cuda_graph_backend_warning",
            )
            return False
        return True

    def _check_cuda_graph_model_inputs(
        self,
        model_inputs: dict[str, Any],
        *,
        num_packed_tokens: int,
        batch_size: int,
    ) -> bool:
        """Validate model inputs against the declared CUDA-graph extra inputs.

        Each declared `EncodeExtraInputSpec` is backed by a static buffer the
        runner copies into at replay, so every declared input must be present
        and be a tensor matching its spec.

        An undeclared *tensor* raises rather than falling back to eager, which
        would hide the lost speedup; an undeclared *non-tensor* cannot be
        captured at all -- a graph would freeze it to its capture-time value --
        so it forces this call eager.

        Returns:
            bool: whether the encoder CUDA graph can be used for this call.
        """
        runner = self._encoder_cuda_graph_runner
        specs_by_name = {spec.name: spec for spec in runner.extra_input_specs}
        declared_names = set(specs_by_name)
        provided_names = set(model_inputs)
        undeclared_names = provided_names - declared_names

        undeclared_tensor = sorted(
            name for name in undeclared_names if isinstance(model_inputs[name], torch.Tensor)
        )
        if undeclared_tensor:
            raise ValueError(
                "Encoder received tensor model_kwargs not declared in "
                f"cuda_graph_config.extra_model_inputs: {undeclared_tensor}. "
                "Add them to the spec or disable encoder CUDA graphs. "
                f"Declared inputs: {sorted(declared_names)}"
            )

        missing = sorted(declared_names - provided_names)
        if missing:
            raise ValueError(
                "Encoder is missing model_kwargs that were declared in "
                f"cuda_graph_config.extra_model_inputs: {missing}. "
                "Pass them as keyword arguments to encode()."
            )

        # Declared specs form a tensor contract that is enforced regardless of
        # whether this particular call ends up using the graph.
        can_stage = True
        for name, spec in specs_by_name.items():
            value = model_inputs[name]
            if not isinstance(value, torch.Tensor):
                raise ValueError(
                    f"Encoder model_kwarg {name!r} must be a torch.Tensor when "
                    f"encoder CUDA graphs are enabled, got {type(value).__name__}."
                )
            expected_dtype = spec.torch_dtype()
            if value.dtype != expected_dtype:
                raise ValueError(
                    f"Encoder model_kwarg {name!r} dtype mismatch: expected "
                    f"{expected_dtype} per EncodeExtraInputSpec.dtype={spec.dtype!r}, "
                    f"got {value.dtype}."
                )
            # Nested tensors can lack a global shape. Check each row without densifying.
            if value.is_nested:
                expected = spec.resolve_shape(num_tokens=num_packed_tokens, batch_size=batch_size)
                if (
                    value.dim() != len(expected)
                    or value.size(0) != expected[0]
                    or any(tuple(row.shape) != expected[1:] for row in value.unbind())
                ):
                    raise ValueError(
                        f"Encoder model_kwarg {name!r} nested shape mismatch: expected {expected}."
                    )
                can_stage = False
                continue
            if value.layout != torch.strided:
                can_stage = False
            if value.dim() != len(spec.shape):
                raise ValueError(
                    f"Encoder model_kwarg {name!r} rank mismatch: expected "
                    f"{len(spec.shape)} dims per EncodeExtraInputSpec.shape={spec.shape}, "
                    f"got shape={tuple(value.shape)}."
                )
            for axis, dim in enumerate(spec.shape):
                if dim == "num_tokens":
                    # Symbolic axis: must equal this batch's packed token count.
                    # The bucket range is checked at replay time.
                    if value.shape[axis] != num_packed_tokens:
                        raise ValueError(
                            f"Encoder model_kwarg {name!r} length {value.shape[axis]} "
                            f"along symbolic 'num_tokens' axis {axis} disagrees with "
                            f"the packed token count {num_packed_tokens}."
                        )
                elif dim == "batch_size":
                    # Symbolic axis: must equal the request count (one row per
                    # request). Padding to the bucket batch size happens in the runner.
                    if value.shape[axis] != batch_size:
                        raise ValueError(
                            f"Encoder model_kwarg {name!r} length {value.shape[axis]} "
                            f"along symbolic 'batch_size' axis {axis} disagrees with "
                            f"the request count {batch_size}."
                        )
                elif value.shape[axis] != int(dim):
                    raise ValueError(
                        f"Encoder model_kwarg {name!r} shape mismatch at axis {axis}: "
                        f"expected {int(dim)} per spec, got {value.shape[axis]}."
                    )

        # Validate every field before falling back for nested or sparse inputs.
        if not can_stage:
            return False

        undeclared_non_tensor = sorted(undeclared_names - set(undeclared_tensor))
        if undeclared_non_tensor:
            logger.warning_once(
                f"Encoder received non-tensor model_kwargs {undeclared_non_tensor}, "
                "which encoder CUDA graphs cannot capture; running this call "
                "eagerly. Declared tensor inputs still use the graph on "
                "tensor-only calls.",
                key="encode_non_tensor_model_kwargs_eager_fallback",
            )
            return False
        return True

    def _prepare_inputs(self, batch: PackedInputs) -> EncoderPreparedInputs:
        """Prepare a batch the caller already packed."""
        model_inputs = batch.model_inputs
        self._reject_unsupported_model_inputs(model_inputs)
        input_ids = batch.input_ids
        sequence_lengths = batch.sequence_lengths
        multi_item_part_lens = batch.multi_item_part_lens
        if not sequence_lengths:
            raise ValueError("Encoder execution requires at least one request.")
        if any(sequence_length < 0 for sequence_length in sequence_lengths):
            raise ValueError("Encoder sequence lengths must not be negative.")
        if sum(sequence_lengths) != len(input_ids):
            raise ValueError("The sum of seq_lens must equal the number of input_ids.")
        if multi_item_part_lens is not None:
            if len(multi_item_part_lens) != len(sequence_lengths):
                raise ValueError(
                    '"multi_item_part_lens" must either be provided for all requests or for none.'
                )
            for length, parts in zip(sequence_lengths, multi_item_part_lens, strict=True):
                if len(parts) < 2:
                    raise ValueError('"multi_item_part_lens" must have at least two elements.')
                if min(parts) < 0:
                    raise ValueError('"multi_item_part_lens" lengths must not be negative.')
                if sum(parts) + len(parts) != length:
                    raise ValueError('"multi_item_part_lens" inconsistent with prompt length.')
            runner = self._encoder_cuda_graph_runner
            declared_names = {spec.name for spec in runner.extra_input_specs}
            # Check configured fields even on a capture miss or a batch-indexed call.
            # Unrelated kwargs still pass through to the eager scorer.
            can_replay = runner.enabled and bool(runner.config.multi_item_seq_lens)
            if can_replay and declared_names:
                can_replay = self._check_cuda_graph_model_inputs(
                    {name: model_inputs[name] for name in declared_names if name in model_inputs},
                    num_packed_tokens=len(input_ids),
                    batch_size=len(sequence_lengths),
                )
            if can_replay and batch.gather_context_logits and model_inputs.keys() == declared_names:
                graph_inputs = self._prepare_multi_item_graph_inputs(
                    input_ids, sequence_lengths, multi_item_part_lens, model_inputs
                )
                if graph_inputs is not None:
                    return graph_inputs
        # A regular encoder graph would drop the multi-item attention mask.
        allow_cuda_graph = (
            multi_item_part_lens is None
            and self._call_can_use_cuda_graph()
            and self._check_cuda_graph_model_inputs(
                model_inputs,
                num_packed_tokens=len(input_ids),
                batch_size=len(sequence_lengths),
            )
        )
        return self._prepare_encoder_batch(
            input_ids,
            sequence_lengths,
            multi_item_part_lens=multi_item_part_lens,
            model_inputs=model_inputs,
            allow_cuda_graph=allow_cuda_graph,
        )

    def _prepare_encoder_batch(
        self,
        input_ids: list[int],
        sequence_lengths: list[int],
        *,
        multi_item_part_lens: list[list[int]] | None = None,
        model_inputs: dict[str, Any] | None = None,
        allow_cuda_graph: bool = True,
    ) -> EncoderPreparedInputs:
        inputs = {
            **(model_inputs or {}),
            "input_ids": input_ids,
            "seq_lens": sequence_lengths,
        }
        if multi_item_part_lens is not None:
            inputs["multi_item_part_lens"] = multi_item_part_lens
        graph_inputs = (
            self._prepare_encoder_graph_inputs(inputs, self._setup_attention_metadata())
            if allow_cuda_graph
            else None
        )
        if graph_inputs is not None:
            return graph_inputs
        prepared = self._prepare_encoder_inputs(
            input_ids,
            sequence_lengths,
            position_ids=inputs.get("position_ids"),
            multi_item_part_lens=multi_item_part_lens,
            model_inputs=inputs,
        )
        return EncoderPreparedInputs(
            prepared.kwargs,
            sequence_lengths=sequence_lengths,
        )

    @cached_property
    def _supports_multi_item_padding(self) -> bool:
        # torch.compile runs the scorer's own forward. Other wrappers must opt in themselves.
        scorer = self._model
        if type(scorer) is torch._dynamo.OptimizedModule:
            scorer = scorer._orig_mod
        return vars(type(scorer)).get("supports_multi_item_padding") is True

    @cached_property
    def _has_dynamic_per_tensor_scales(self) -> bool:
        """Check the loaded linear layers once, on the first padded graph hit."""
        from tensorrt_llm._torch.modules.linear import (
            FP8QDQLinearMethod,
            NVFP4LinearMethod,
            W4A8MXFP4FP8LinearMethod,
            W4A8NVFP4FP8LinearMethod,
        )

        for layer in self._model.modules():
            method = getattr(layer, "quant_method", None)
            # Weight-only and block-scaled subclasses use different activation paths.
            if type(method) is FP8QDQLinearMethod:
                if method.get_static_input_scale(layer) is None:
                    return True
            elif type(method) in (NVFP4LinearMethod, W4A8NVFP4FP8LinearMethod):
                if layer.input_scale is None or layer.force_dynamic_quantization:
                    return True
            elif type(method) is W4A8MXFP4FP8LinearMethod:
                return True
        return False

    def _prepare_multi_item_graph_inputs(
        self,
        input_ids: list[int],
        seq_lens: list[int],
        multi_item_part_lens: list[list[int]],
        model_inputs: dict[str, Any],
    ) -> EncoderPreparedInputs | None:
        runner = self._encoder_cuda_graph_runner
        metadata, key = runner.multi_item_graph_metadata(seq_lens)
        if key is None:
            return None
        assert metadata is not None

        needs_padding = tuple(seq_lens) != key.seq_lens
        # Python item boundaries are fixed at capture. Only device masks change on replay.
        supports_padding = self._supports_multi_item_padding
        if not supports_padding and (
            needs_padding or multi_item_part_lens != metadata.multi_item_part_lens
        ):
            return None
        # Dummy tokens can change the activation maximum used to quantize real tokens.
        if needs_padding and self._has_dynamic_per_tensor_scales:
            return None
        # The ordinary extra-input buffer only pads the end of a tensor.
        if needs_padding and any(
            spec.symbolic_dim()[0] == "num_tokens" for spec in runner.extra_input_specs
        ):
            return None

        padded_input_ids = input_ids
        padded_parts = multi_item_part_lens
        if needs_padding:
            padded_input_ids = []
            padded_parts = []
            offset = 0
            for width, length, parts in zip(
                key.seq_lens, seq_lens, multi_item_part_lens, strict=True
            ):
                padding = width - length
                padded_input_ids.extend(input_ids[offset : offset + length])
                padded_input_ids.extend([0] * padding)
                # Append whole dummy items after the original final delimiter.
                # Keep the maximum item length unchanged for the FlashInfer mask.
                dummy_width = max(parts[1:]) + 1
                full, tail = divmod(padding, dummy_width)
                padded_parts.append(
                    [*parts, *([dummy_width - 1] * full), *([tail - 1] if tail else [])]
                )
                offset += length

        # Only opted-in scorers can have changed the captured mask on a prior replay.
        if supports_padding:
            metadata.update_multi_item_cuda_graph(padded_parts)
        return EncoderPreparedInputs(
            {
                **self._stage_encoder_tokens(padded_input_ids, key.seq_lens, padded_parts),
                "attn_metadata": metadata,
                _ENCODER_SOURCE_SEQ_LENS: seq_lens,
                "model_inputs": model_inputs,
            },
            sequence_lengths=seq_lens,
            multi_item_graph_key=key,
        )

    def _build_position_ids(
        self,
        seq_lens: Sequence[int],
        actual_num_tokens: int,
        multi_item_part_lens: list[list[int]] | None,
    ) -> torch.Tensor:
        if multi_item_part_lens is None:
            position_ids = torch.cat(
                [torch.arange(seq_len, dtype=torch.int) for seq_len in seq_lens]
            )[:actual_num_tokens]
            return maybe_pin_memory(position_ids)

        if len(multi_item_part_lens) != len(seq_lens):
            raise ValueError(
                '"multi_item_part_lens" must either be provided for all prompts or for none.'
            )
        starts = torch.tensor(
            [
                start
                for request_part_lens in multi_item_part_lens
                for start in [0] + [request_part_lens[0]] * (len(request_part_lens) - 1)
            ],
            pin_memory=prefer_pinned(),
            dtype=torch.int32,
        ).to(device=self._buffers.position_ids_cuda.device, non_blocking=True)
        ends = torch.tensor(
            [
                end + 1
                for request_part_lens in multi_item_part_lens
                for end in [request_part_lens[0]]
                + [request_part_lens[0] + item_len for item_len in request_part_lens[1:]]
            ],
            pin_memory=prefer_pinned(),
            dtype=torch.int32,
        ).to(device=self._buffers.position_ids_cuda.device, non_blocking=True)
        return torch_multi_arange(
            starts=starts,
            ends=ends,
            output_length=actual_num_tokens,
        )

    @torch.inference_mode()
    @with_model_extra_attrs(lambda self: self._model.extra_attrs)
    def warmup(self, resource_manager: ResourceManager | None = None) -> None:
        del resource_manager
        AutoTuner.get()
        max_shape = (
            self._config.max_batch_size,
            self._config.max_num_tokens,
            self._config.max_seq_len,
        )
        warmup_shapes = [
            shape
            for shape in dict.fromkeys([(1, 1, 1), max_shape, (1, 2, 2)])
            if all(dim <= limit for dim, limit in zip(shape, max_shape))
        ]
        nested_outputs = self._run_warmup_shapes(warmup_shapes)
        graph_runner = self._encoder_cuda_graph_runner
        if nested_outputs and graph_runner.enabled:
            logger.warning(
                f"{type(self._model).__name__} returns nested tensor outputs, which encoder "
                "CUDA graphs cannot capture; running it eagerly."
            )
            graph_runner.enabled = False
        gc.collect()
        torch.cuda.empty_cache()
        self._run_autotuner_warmup()
        self._capture_encoder_cuda_graphs(
            self._prepare_capture_inputs,
            self._execute_prepared,
        )
        self._capture_multi_item_cuda_graphs()
        if graph_runner.config.multi_item_seq_lens:
            graph_runner.release_unused_extra_inputs()
        self._run_warmup_shapes(
            [
                (
                    self._config.max_batch_size,
                    self._config.max_num_tokens,
                    self._config.max_seq_len,
                )
            ]
        )

    def _capture_multi_item_cuda_graphs(self) -> None:
        runner = self._encoder_cuda_graph_runner
        if not runner.enabled or not runner.config.multi_item_seq_lens:
            return

        forward = partial(self._forward_step, gather_context_logits=True)
        # Layouts replay serially. Only the scratch workspace can be shared across plans.
        workspace = None
        for layout in runner.config.multi_item_seq_lens:
            metadata = self._create_attention_metadata(
                multi_item_workspace=workspace, multi_item_layout=layout
            )
            assert isinstance(metadata, MultiItemCudaGraphMetadata)
            workspace = metadata.workspace_buffer
            metadata.max_seq_len = self._config.max_seq_len
            parts = [[1, width - 3] for width in layout]
            metadata.prepare_multi_item_cuda_graph(list(layout), parts)
            inputs = self._stage_encoder_tokens([0] * sum(layout), layout, parts)
            capture_inputs = {
                **inputs,
                "attn_metadata": metadata,
                "seq_lens": list(layout),
                "multi_item_part_lens": parts,
            }
            with with_shared_pool(runner.get_graph_pool()):
                captured = runner.capture(MultiItemEncoderKey(layout), forward, capture_inputs)
            if captured is MultiItemCaptureSkip.NO_TOKEN_LOGITS:
                return

    def _prepare_capture_inputs(self, sequence_lengths: list[int]) -> EncoderPreparedInputs:
        num_tokens = sum(sequence_lengths)
        # Zero-filled stand-ins so each bucket captures the full forward
        # signature; capture depends only on shape and dtype, and real values
        # arrive via the replay copy.
        model_inputs = {
            spec.name: torch.zeros(
                spec.resolve_shape(num_tokens=num_tokens, batch_size=len(sequence_lengths)),
                dtype=spec.torch_dtype(),
            )
            for spec in self._encoder_cuda_graph_runner.extra_input_specs
        }
        return self._prepare_encoder_batch(
            [0] * num_tokens,
            sequence_lengths,
            model_inputs=model_inputs or None,
        )

    def _run_warmup_shapes(self, shapes: list[tuple[int, int, int]]) -> bool:
        """Run eager forwards at ``shapes``; return whether any output was a nested tensor."""
        nested_outputs = False
        with cuda_graph_disabled(self._encoder_cuda_graph_runner):
            for batch_size, num_tokens, max_seq_len in shapes:
                sequence_lengths = self._encoder_cuda_graph_runner.build_capture_sequence_lengths(
                    batch_size, num_tokens, max_seq_len
                )
                if sequence_lengths is None:
                    continue
                try:
                    logger.info(
                        "Encoder general warmup: "
                        f"bs={batch_size}, nt={num_tokens}, sl={max_seq_len}"
                    )
                    prepared = self._prepare_capture_inputs(sequence_lengths)
                    with discard_nccl_window_tensor_outputs(
                        (self._buffers.input_ids_cuda, prepared.kwargs)
                    ):
                        outputs = self._execute_prepared(prepared)
                    torch.cuda.synchronize()
                    nested_outputs |= any(
                        isinstance(value, torch.Tensor) and value.is_nested
                        for value in outputs.values()
                    )
                except torch.OutOfMemoryError:
                    if self._is_distributed_forward():
                        raise
                    logger.warning(
                        "OOM during encoder general warmup with "
                        f"bs={batch_size}, nt={num_tokens}, sl={max_seq_len}. "
                        "Skipping."
                    )
                    torch.cuda.empty_cache()
        return nested_outputs

    def _run_autotuner_warmup(self) -> None:
        if not self._encoder_config.enable_autotuner:
            return
        AutoTuner.get().setup_distributed_state(self._mapping, self._dist)
        logger.info("Running encoder autotuner warmup...")

        cache_path = os.environ.get("TLLM_AUTOTUNER_CACHE_PATH")
        with cuda_graph_disabled(self._encoder_cuda_graph_runner), autotune(cache_path=cache_path):
            sequence_lengths = self._encoder_cuda_graph_runner.build_capture_sequence_lengths(
                self._config.max_batch_size,
                self._config.max_num_tokens,
                self._config.max_seq_len,
            )
            if sequence_lengths is not None:
                prepared = self._prepare_capture_inputs(sequence_lengths)
                with discard_nccl_window_tensor_outputs(
                    (self._buffers.input_ids_cuda, prepared.kwargs)
                ):
                    self._execute_prepared(prepared)
                torch.cuda.synchronize()

        logger.info(
            f"[Encoder Autotuner] Cache size after warmup is {len(AutoTuner.get().profiling_cache)}"
        )
        AutoTuner.get().print_profiling_cache()

    @nvtx_range("encoder_forward")
    def _execute_prepared(
        self,
        prepared: EncoderPreparedInputs,
        *,
        gather_context_logits: bool = False,
        host_logits_inference_mode: bool | None = None,
    ) -> dict[str, Any]:
        forward = partial(
            self._forward_step,
            gather_context_logits=gather_context_logits,
        )
        graph_runner = self._encoder_cuda_graph_runner
        with with_shared_pool(graph_runner.get_graph_pool()):
            if prepared.graph_key is None and prepared.multi_item_graph_key is None:
                with MoeLoadBalancerIterContext(self._moe_load_balancer):
                    return forward(prepared.kwargs)
            graph_outputs = self._execute_encoder_cuda_graph(prepared, forward)
        if not isinstance(graph_outputs, dict):
            raise TypeError("Encoder CUDA Graph replay must return a dictionary.")
        outputs: dict[str, Any] = {}
        for name, value in graph_outputs.items():
            if isinstance(value, torch.Tensor):
                if value.is_nested:
                    raise ValueError(
                        f"Encoder CUDA graphs require dense outputs, but {name!r} is a "
                        "nested tensor; remove cuda_graph_config for this model."
                    )
                if name == "logits":
                    if prepared.multi_item_graph_key is not None:
                        layout = prepared.multi_item_graph_key.seq_lens
                        if tuple(prepared.sequence_lengths) != layout:
                            rows = [
                                slot[:length]
                                for slot, length in zip(
                                    value.split(layout), prepared.sequence_lengths, strict=True
                                )
                            ]
                            outputs[name] = torch.cat(rows, dim=0)
                            continue
                        if host_logits_inference_mode is not None:
                            # Finish the copy before another replay can overwrite the graph buffer.
                            with torch.inference_mode(host_logits_inference_mode):
                                outputs[name] = value.to("cpu", copy=True)
                            continue
                    else:
                        value = value[: len(prepared.sequence_lengths)]
                outputs[name] = value.clone()
            else:
                outputs[name] = value
        return outputs

    @torch.inference_mode()
    @with_model_extra_attrs(lambda self: self._model.extra_attrs)
    def forward_packed(
        self,
        inputs: PackedInputs,
        *,
        inputs_staged: torch.cuda.Event | None = None,
    ) -> dict[str, Any]:
        """Execute packed inputs with their requested output options.

        Args:
            inputs: The packed batch.
            inputs_staged: Recorded on the current stream once the host staging memory
                this runner reuses across calls has been consumed.
        """
        with torch.cuda.device(self._buffers.input_ids_cuda.device):
            prepared = self._prepare_inputs(inputs)
            if inputs_staged is not None:
                inputs_staged.record()
            return self._execute_prepared(
                prepared,
                gather_context_logits=inputs.gather_context_logits,
                host_logits_inference_mode=inputs.host_logits_inference_mode,
            )

    def forward(
        self,
        inputs: ScheduledInputs,
        *,
        resource_manager: ResourceManager,
        is_dummy: bool = False,
    ) -> dict[str, Any]:
        """Execute scheduled requests by packing them for ``forward_packed``."""
        del resource_manager, is_dummy
        return self.forward_packed(self._pack_scheduled(inputs), inputs_staged=inputs.inputs_staged)

    def _pack_scheduled(self, inputs: ScheduledInputs) -> PackedInputs:
        requests = inputs.batch.context_requests
        input_ids: list[int] = []
        sequence_lengths: list[int] = []
        for request in requests:
            if request.py_multimodal_data is not None:
                raise ValueError(
                    "Scheduled requests to a non-generation model cannot carry multimodal inputs."
                )
            prompt_tokens = request.get_tokens(0)
            input_ids.extend(prompt_tokens)
            sequence_lengths.append(len(prompt_tokens))
            request.py_batch_idx = request.py_seq_slot

        model_inputs: dict[str, Any] = {}
        if any(request.py_position_ids is not None for request in requests):
            position_ids: list[int] = []
            for request, sequence_length in zip(requests, sequence_lengths):
                if request.py_position_ids is None:
                    position_ids.extend(range(sequence_length))
                else:
                    position_ids.extend(request.py_position_ids)
            model_inputs["position_ids"] = position_ids
        return PackedInputs(
            input_ids,
            sequence_lengths,
            model_inputs=model_inputs,
            gather_context_logits=inputs.gather_context_logits,
        )

    def _forward_step(
        self,
        inputs: dict[str, Any],
        *,
        gather_context_logits: bool,
    ) -> dict[str, Any]:
        metadata = inputs.get("attn_metadata")
        if metadata is not None:
            metadata.on_update_kv_lens()

        outputs = self._model_caller(
            **inputs,
            return_context_logits=gather_context_logits,
        )
        if self._config.without_logits:
            return outputs
        if not isinstance(outputs, dict):
            outputs = {"logits": outputs}
        return outputs


def resolve_scheduled_encoder_args(llm_args: TorchLlmArgs) -> TorchLlmArgs:
    """Reject or drop the settings a scheduled non-generation model cannot honor."""
    graph_config = llm_args.cuda_graph_config
    if isinstance(graph_config, EncodeCudaGraphConfig) and graph_config.extra_model_inputs:
        raise ValueError(
            "cuda_graph_config.extra_model_inputs can only be supplied through LLM.encode(); "
            "scheduled requests to a non-generation model cannot provide them."
        )
    if isinstance(graph_config, EncodeCudaGraphConfig) and graph_config.multi_item_seq_lens:
        raise ValueError("Multi-item encoder CUDA graphs require LLM.encode().")
    if llm_args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.DISABLED:
        return llm_args
    update: dict[str, Any] = {"prefill_cuda_graph_backend": PrefillCudaGraphBackend.DISABLED}
    # Choosing piecewise fills in a default TorchCompileConfig, which would compile for nothing.
    drops_compile = llm_args.torch_compile_config == TorchCompileConfig()
    if drops_compile:
        update["torch_compile_config"] = None
    graph_setting = (
        "multimodal_config.encoder_cuda_graph"
        if llm_args.mm_encoder_only
        else "cuda_graph_config=EncodeCudaGraphConfig(...)"
    )
    logger.warning(
        f"prefill_cuda_graph_backend={llm_args.prefill_cuda_graph_backend.value!r} is ignored "
        "for non-generation models, which use encoder CUDA graphs "
        f"({graph_setting}) instead"
        + (
            "; the default torch_compile_config is dropped with it, so the model runs eagerly."
            if drops_compile
            else "; torch_compile_config still applies, without piecewise CUDA graphs."
            if llm_args.torch_compile_config is not None
            else "."
        )
    )
    return llm_args.model_copy(update=update)
