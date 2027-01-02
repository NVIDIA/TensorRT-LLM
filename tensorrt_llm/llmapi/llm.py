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

import atexit
import copy
import json
import math
import os
import secrets
import socket
import threading
import time
import weakref
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import (Any, Dict, List, Literal, Optional, Sequence, Tuple, Union,
                    cast, overload)

import torch
import transformers
from pydantic import TypeAdapter
from tqdm import tqdm
from transformers import PreTrainedTokenizerBase

from tensorrt_llm._utils import mpi_disabled
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.inputs.multimodal_data import MEDIA_MODALITIES
from tensorrt_llm.inputs.registry import (BaseMultimodalInputProcessor,
                                          InputProcessor, _mm_data_to_counts,
                                          enable_cache_split_encode)
from tensorrt_llm.kv_hints import KvHintsInput
from tensorrt_llm.llmapi import tracing
from tensorrt_llm.metrics.enums import MetricNames

from .._errors import ConfigInputError
from .._startup_errors import (classify_startup_error, log_startup_error,
                               mark_llm_initialized)
from .._utils import nvtx_range_debug
from .._whisper_logits import _WhisperSuppressTokensLogitsProcessor
from ..bindings import steady_clock_now
from ..conversation_params import ConversationParams
from ..disaggregated_params import (DisaggregatedParams, DisaggScheduleStyle,
                                    is_text_only_handoff)
from ..executor import (DetokenizedGenerationResultBase, GenerationExecutor,
                        GenerationResult, IterationResult, LoRARequest,
                        PostprocWorkerConfig, PromptAdapterRequest)
from ..executor._load_balance_env import (LAUNCH_QUEUES_ENV,
                                          configure_moe_launch_queues)
from ..executor.mpi_session import MpiPoolSession, external_mpi_comm_available
from ..executor.request import DEFAULT_REQUEST_PRIORITY, PostprocParams
from ..executor.startup_checks import (check_architecture_registered,
                                       check_quantization_compute_capability,
                                       check_visible_gpus)
from ..executor.utils import (RequestRejectedError, create_mpi_comm_session,
                              get_spawn_proxy_process_env)
from ..inputs import (GenerationInputs, PromptInputs, TokensPrompt,
                      create_input_processor, create_input_processor_with_hash,
                      maybe_compute_mm_embed_cumsum, prompt_inputs)
from ..inputs.multimodal import (_MM_SPAN_FIELDS, MultimodalInput,
                                 MultimodalParams, _as_cpu_tensor,
                                 _compute_mm_masks, _conflicting_mm_field,
                                 _mm_token_layout,
                                 _validate_multimodal_run_order)
from ..inputs.prompt_embeds import (PrebuiltPromptEmbeds, PromptEmbeds,
                                    build_prompt_embeds, multimodal_item_spans,
                                    multimodal_run_spans, remap_prompt_embeds)
from ..logger import logger
from ..mapping import CpType
from ..sampling_params import SamplingParams
from ..scheduling_params import SchedulingParams
from .engine_client.postprocessor_hook import (PostProcessorHook,
                                               load_post_processor_hook)
from .llm_args import (_RUNTIME_MEMORY_TYPES, ENCODER_RUNNER_MANAGED_INPUTS,
                       TORCH_LLMARGS_EXPLICIT_DOCSTRING,
                       TORCH_LLMARGS_REMOVED_ARGS, ExecutorMemoryType,
                       MoeConfig, RuntimeMemoryStatus, TorchLlmArgs,
                       validate_token_encoder_bucket_config)
from .llm_utils import CachedModelLoader, KvCacheRetentionConfig, ModelLoader
from .thinking_budget import (add_thinking_budget_logits_processor,
                              split_thinking_budget_processor)
from .tokenizer import TokenizerBase
# TODO[chunweiy]: move the following symbols back to utils scope, and remove the following import
from .utils import (append_docstring, exception_handler, logger_debug,
                    set_api_status)


@contextmanager
def _processor_option_errors(
        options: Mapping[str, Any] | None) -> Iterator[None]:
    """Classify rejections only while the processor applies request options."""
    try:
        yield
    except Exception as error:
        # Processors can reject options with model-specific exception types.
        if not options:
            raise
        reason = str(error) or type(error).__name__
        raise RequestRejectedError(f"mm_processor_kwargs: {reason}") from error


def _has_mm_handoff(handoff: Optional[DisaggregatedParams]) -> bool:
    return handoff is not None and (
        handoff.multimodal_embedding_handles is not None
        or handoff.multimodal_input_layout is not None
        or handoff.mrope_position_ids_handle is not None
        or handoff.mrope_position_deltas_handle is not None)


def _handoff_exports(
        handoff: Optional[DisaggregatedParams]) -> list[dict[str, Any]]:
    """Return the non-null IPC handle dicts carried by a handoff."""
    if handoff is None:
        return []
    return [
        handle for handle in (*(handoff.multimodal_embedding_handles or ()),
                              handoff.mrope_position_ids_handle,
                              handoff.mrope_position_deltas_handle)
        if handle is not None
    ]


def _release_unsubmitted_exports(
        multimodal_params: Optional[MultimodalParams],
        handoff: Optional[DisaggregatedParams]) -> None:
    """Release exports when frontend setup fails before ``_executor.generate_async``.

    Detaches exports owned by ``multimodal_params`` first so subsequent cleanup
    is idempotent, then matches them one-for-one against ``handoff`` so
    duplicate independent exports (e.g. two CPU handles for the same view) each
    receive their own release while an export shared across both views is
    released once.
    """
    detached: list[dict[str, Any]] = []
    if multimodal_params is not None:
        try:
            detached = multimodal_params._detach_handles()
        except Exception as error:
            logger.error(
                f"Failed to detach unsubmitted request exports: {error}")
    _release_unused_exports(detached, [])
    _release_unused_exports(_handoff_exports(handoff), detached)


def _release_unused_exports(handles: list[dict[str, Any]],
                            retained: list[dict[str, Any]]) -> None:
    """Match aliases one for one. Independent exports can have equal descriptors."""
    from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
    for handle in handles:
        if handle in retained:
            retained.remove(handle)
            continue
        try:
            SharedTensorContainer.release_dict(handle)
        except Exception as error:
            logger.error(
                f"Failed to release an unsubmitted request export: {error}")


class RequestOutput(DetokenizedGenerationResultBase, GenerationResult):
    """The output data of a completion request to the LLM.

    Attributes:
        request_id (int): The unique ID of the request.
        prompt (str, optional): The prompt string of the request.
        prompt_token_ids (List[int]): The token ids of the prompt.
        outputs (List[CompletionOutput]): The output sequences of the request.
        context_logits (torch.Tensor, optional): The logits on the prompt token ids.
        disaggregated_params (DisaggregatedParams, optional): Parameters for disaggregated serving, including multimodal embedding handles.
        finished (bool): Whether the whole request is finished.
        error (str, optional): The error message if this result completed with an error.
    """

    _prompt: Optional[str]

    def __init__(self) -> None:
        raise RuntimeError(
            f"{self.__class__.__name__} is designed to be instantiated using {self.__class__.__name__}._from_generation_result by GenerationExecutor. "
            f"Users are not expected to create {self.__class__.__name__} directly."
        )

    @classmethod
    def _from_generation_result(
        cls,
        generation_result: GenerationResult,
        prompt: Optional[str] = None,
        tokenizer: Optional[TokenizerBase] = None,
        post_processor_hook: Optional[PostProcessorHook] = None
    ) -> 'RequestOutput':
        inst = cls.__new__(cls)
        inst.__dict__.update(generation_result.__dict__)
        inst.tokenizer = tokenizer
        inst._streaming = generation_result._streaming
        inst._prompt = prompt
        # User post-processing hook; threaded onto the result the
        # user holds, where the in-proxy detok runs. None when unconfigured.
        inst._post_processor_hook = post_processor_hook
        return inst

    @property
    def prompt(self) -> Optional[str]:
        return self._prompt

    def _repr_fields(self):
        return [
            "request_id",
            "prompt",
            "prompt_token_ids",
            "outputs",
            "finished",
            "disaggregated_params",
        ]


@dataclass
class EncoderOutput:
    """Output from an encoder-only model.

    Attributes:
        logits (torch.Tensor): Model output tensor. Shape depends on model:
            - Classification: [num_classes]
            - Per-token scoring: [seq_len, num_labels]
            - Embeddings: [hidden_size]
        prompt_token_ids (List[int]): The tokenized input IDs.
        prompt (Optional[str]): The original text prompt, if provided as string.
    """
    logits: torch.Tensor
    prompt_token_ids: List[int]
    prompt: Optional[str] = None


def _contains_whisper_suppress_tokens_logits_processor(processor: Any) -> bool:
    if isinstance(processor, _WhisperSuppressTokensLogitsProcessor):
        return True
    if isinstance(processor, (list, tuple)):
        return any(
            _contains_whisper_suppress_tokens_logits_processor(item)
            for item in processor)
    processors = getattr(processor, "processors", None)
    if isinstance(processors, list):
        return any(
            _contains_whisper_suppress_tokens_logits_processor(item)
            for item in processors)
    return False


def _multimodal_params_have_encoder_features(
        multimodal_params: Optional["MultimodalParams"]) -> bool:
    """True when multimodal data carries an encoder feature tensor.

    Audio encoder-decoder models (e.g. Whisper) feed the encoder a feature
    tensor instead of token ids; its presence switches the prompt handling in
    ``_preprocess``. Keyed on the purpose-specific ``encoder_input_features``,
    not the generic HF ``input_features`` that decoder-only audio models emit.
    """
    if multimodal_params is None or multimodal_params.multimodal_data is None:
        return False
    audio_data = multimodal_params.multimodal_data.get("audio")
    return isinstance(audio_data,
                      dict) and "encoder_input_features" in audio_data


TORCH_LLM_DOCSTRING = TORCH_LLMARGS_EXPLICIT_DOCSTRING + """

    Attributes:
        tokenizer (tensorrt_llm.llmapi.tokenizer.TokenizerBase, optional): The tokenizer loaded by LLM instance, if any.
        llm_id (str): The unique ID of the LLM instance.
        disaggregated_params (dict): The disaggregated parameters of the LLM instance.
        startup_metrics (dict): The startup metrics reported by worker rank 0.
        fatal_error (BaseException, optional): The unrecoverable engine error the executor recorded, or None.
        shutdown_started (bool): Whether shutdown of the generation executor has begun.
        engine_dead (bool): Whether the engine is known dead (a worker died or a fatal error was recorded).
        executor_available (bool): Whether a generation executor is currently attached to this LLM.
"""


@dataclass
class PreprocessedInputs:
    """Media that still need encoding must come from `LLM.preprocess()`.

    Each result holds token IDs and optional multimodal parameters. Submit it
    once, directly or after serialization and restoration while the producing
    process is alive. You can build token-only inputs by hand.

    ``prompt_embeds`` (prototype) holds the snapshot of a request's
    ``prompt_embeds`` rows, placed on ``prompt_token_ids`` by
    ``LLM.preprocess()``; set it only from there and treat it as opaque.
    ``generate_async`` snapshots its rows again at submission.
    """

    prompt_token_ids: List[int]
    multimodal_params: Optional[MultimodalParams] = None
    encoder_input_token_ids: Optional[List[int]] = None
    prompt_embeds: Optional[PromptEmbeds] = None


def _context_first_decode(params: DisaggregatedParams | None) -> bool:
    return (params is not None and params.request_type == "generation_only"
            and params.schedule_style != DisaggScheduleStyle.GENERATION_FIRST)


def _empty_media(media: object) -> bool:
    return media is None or (isinstance(media, Mapping) and all(
        items is None or isinstance(items, (list, tuple)) and not items
        for items in media.values()))


def _normalize_decode_inputs(
    inputs: GenerationInputs | PreprocessedInputs,
    params: DisaggregatedParams | None,
) -> GenerationInputs | PreprocessedInputs:
    """Keep expanded IDs on the token path when the caller sends no media."""
    if (not _context_first_decode(params) or not isinstance(inputs, dict)
            or inputs.get("prompt_token_ids") is None):
        return inputs
    for key in ("multi_modal_data", "multi_modal_embeddings"):
        if key in inputs and _empty_media(inputs[key]):
            inputs = dict(inputs)
            del inputs[key]
    return inputs


def _context_mrope(params: DisaggregatedParams, prompt_len: int) -> dict:
    """Check the handle metadata. Admission checks the decoded positions."""
    ids = params.mrope_position_ids_handle
    delta = params.mrope_position_deltas_handle
    if ids is None and delta is None:
        return {}
    from tensorrt_llm._torch.shared_tensor import \
        _SharedTensorRebuildMethodRegistry

    portable = 0
    for handle, shape in ((ids, [3, 1, prompt_len]), (delta, [1, 1])):
        if (not isinstance(handle, dict) or handle.get("tensor_size") != shape
                or any(type(dim) is not int for dim in handle["tensor_size"])):
            raise ValueError(
                f"Expected mRoPE position IDs and deltas for {prompt_len} tokens"
            )
        method = handle.get("method_key")
        if (params.multimodal_input is None and method
                in (_SharedTensorRebuildMethodRegistry.REBUILD_CPU,
                    _SharedTensorRebuildMethodRegistry.REBUILD_CUDA)):
            # Only the worker can consume an older context worker's IPC lease.
            continue
        if (method != _SharedTensorRebuildMethodRegistry.REBUILD_BYTES
                or handle.get("dtype") not in ("torch.int32", "torch.int64")):
            raise ValueError("Expected portable integer mRoPE positions")
        length = math.prod(shape) * (4
                                     if handle["dtype"] == "torch.int32" else 8)
        data = handle.get("data")
        if not isinstance(data, str) or len(data) != (length + 2) // 3 * 4:
            raise ValueError("Invalid mRoPE payload length")
        portable += 1
    if portable and (portable != 2 or not prompt_len):
        raise ValueError("Expected two portable mRoPE tensors")
    return {
        "mrope_config": {
            "mrope_position_ids": copy.deepcopy(ids),
            "mrope_position_deltas": copy.deepcopy(delta),
        }
    }


def _matches_context(local: MultimodalInput | None, params: DisaggregatedParams,
                     prompt_len: int) -> bool:
    """Check local media against a required or supplied context identity."""
    context = params.multimodal_input
    return (local is not None and context is not None
            and bool(context.multimodal_hashes)
            and local.multimodal_hashes == context.multimodal_hashes
            and _conflicting_mm_field(local, context) is None
            and _conflicting_mm_field(context, params,
                                      (*_MM_SPAN_FIELDS, "multimodal_hashes"))
            is None and params.multimodal_prompt_length in (None, prompt_len))


def _context_identity(
        processor: InputProcessor | None, tokens: list[int],
        params: DisaggregatedParams) -> tuple[MultimodalInput | None, bool]:
    """Return the checked item identity and whether to isolate the request."""
    identity = params.multimodal_input
    length = params.multimodal_prompt_length
    if length is not None and (type(length) is not int
                               or length != len(tokens)):
        raise ValueError("Multimodal context prompt length mismatch")
    if identity is not None:
        # Recheck caller-owned lists and give the executor a separate snapshot.
        identity = replace(copy.deepcopy(identity))
        if (_conflicting_mm_field(identity, params, _MM_SPAN_FIELDS) or
            (params.multimodal_hashes is not None
             and identity.multimodal_hashes != params.multimodal_hashes)):
            raise ValueError("Inconsistent multimodal context identity")
        if any(
                len(digest) != 8 or any(
                    type(word) is not int or not -(2**31) <= word < 2**31
                    for word in digest)
                for digest in identity.multimodal_hashes):
            raise ValueError("Expected eight int32 words per multimodal digest")
        layout = _mm_token_layout(identity)
        _validate_multimodal_run_order(layout.multimodal_positions,
                                       layout.multimodal_item_run_cu_offsets,
                                       layout.multimodal_run_positions,
                                       layout.multimodal_run_lengths,
                                       len(tokens))
    elif params.multimodal_positions:
        # Older replies have item spans but no complete identity.
        if (params.multimodal_hashes is not None and len(
                params.multimodal_hashes) != len(params.multimodal_positions)):
            raise ValueError("Multimodal hash count does not match item spans")
        _validate_multimodal_run_order(None, None, params.multimodal_positions,
                                       params.multimodal_lengths, len(tokens))
        return None, True

    # A legacy sender can supply hashes or positions without any spans.
    legacy = bool(params.multimodal_hashes or params.mrope_position_ids_handle)
    if (identity is None and not legacy
            and params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST):
        # Without a context reply, placeholder IDs can be literal text.
        return None, False
    if not isinstance(processor, BaseMultimodalInputProcessor):
        if identity is not None:
            raise ValueError(
                "Cannot verify multimodal slots without a processor")
        return None, legacy
    mm_ids = processor.get_mm_token_ids()
    vocab = processor.get_vocab_size() if mm_ids is None else None
    if mm_ids is None and vocab is None:
        if identity is not None:
            raise ValueError("Cannot identify multimodal slots in this prompt")
        return None, legacy
    mask, slots, _ = _compute_mm_masks(_as_cpu_tensor(tokens), vocab, mm_ids,
                                       processor.get_mm_special_token_ids())
    if identity is None:
        return None, bool(slots.any())

    covered = torch.zeros_like(mask)
    vision_start = getattr(processor.config, "vision_start_token_id", None)
    for start, end in multimodal_run_spans(identity):
        # Prefill without an encoder layout can include the opening vision token.
        if (vision_start is not None and start + 1 < end
                and tokens[start] == vision_start and slots[start + 1]):
            mask[start] = True
        covered[start:end] = True
    if (slots & ~covered).any() or (covered & ~mask).any():
        raise ValueError(
            "Multimodal runs do not match the prompt's media slots")
    return identity, False


def _read_config_eos_token_id(
        model_dir: Optional[Union[str, Path]],
        hf_model_config: Any) -> Optional[Union[int, list[int]]]:
    """The EOS token id or ids a checkpoint's config.json names.

    The top level's `eos_token_id` is read, else its text config's. The file
    is read rather than the loaded config object, whose class may default a
    value the file does not set. Ids outside the vocabulary are dropped: its
    size comes from the loaded config, else from the file, and the check is
    skipped when neither gives one.
    """
    if model_dir is None:
        return None
    try:
        with open(Path(model_dir) / "config.json", encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(config, Mapping):
        return None
    eos_token_id = None
    for section in (config, config.get("text_config")):
        if isinstance(section,
                      Mapping) and section.get("eos_token_id") is not None:
            eos_token_id = section["eos_token_id"]
            break
    if eos_token_id is None:
        return None

    from .._torch.pyexecutor.config_utils import resolve_vocab_size
    vocab_size = None
    if hf_model_config is not None:
        vocab_size = resolve_vocab_size(hf_model_config)
    if vocab_size is None:
        for section in (config, *(config.get(key)
                                  for key in ("llm_config", "text_config",
                                              "language_config"))):
            if isinstance(section, Mapping) and isinstance(
                    section.get("vocab_size"), int):
                vocab_size = section["vocab_size"]
                break
    ids = eos_token_id if isinstance(eos_token_id, list) else [eos_token_id]
    ids = [
        i for i in ids
        if isinstance(i, int) and not isinstance(i, bool) and 0 <= i and (
            vocab_size is None or i < vocab_size)
    ]
    if not ids:
        return None
    return ids if isinstance(eos_token_id, list) else ids[0]


def _place_prompt_embeds(
        prompt_embeds: PromptEmbeds, original_ids: Sequence[int],
        expanded_ids: List[int], multimodal_params: Optional[MultimodalParams],
        disaggregated_params: Optional[DisaggregatedParams]) -> PromptEmbeds:
    """Move the positions from ``original_ids`` onto ``expanded_ids``.

    ``original_ids`` are a copy of the submitted ids, taken before input
    processing, which may edit the list in place. ``expanded_ids`` follow
    multimodal placeholder expansion; positions on multimodal rows are
    refused, and without media the ids must be unchanged.
    """
    if multimodal_params is None:
        if tuple(expanded_ids) != tuple(original_ids):
            # Positions index the submitted ids; a processor that truncates
            # them would shift every row.
            raise ValueError(
                "prompt_embeds positions index prompt_token_ids, which "
                "input processing changed (for example with "
                "truncate_prompt_tokens); pass the final ids instead.")
        return prompt_embeds
    multimodal_input = multimodal_params.multimodal_input
    if (multimodal_input is None and disaggregated_params is not None
            and disaggregated_params.request_type != "generation_only"):
        multimodal_input = disaggregated_params.multimodal_input_layout
    spans = ((multimodal_item_spans(multimodal_input),
              multimodal_run_spans(multimodal_input))
             if multimodal_input is not None else ([], []))
    return remap_prompt_embeds(prompt_embeds, original_ids, expanded_ids,
                               *spans)


def _resnapshot_prompt_embeds(snapshot: object,
                              prompt_token_ids: List[int]) -> PromptEmbeds:
    """Snapshot again the rows a ``PreprocessedInputs`` carries, at its positions.

    Its tensors stay writable after ``preprocess()``, and the digests key KV
    cache reuse, so the rows are copied and hashed again here.
    """
    if not isinstance(snapshot, PromptEmbeds) or snapshot.embeds is None:
        got = ("a PromptEmbeds without rows (an identity-only copy)" if
               isinstance(snapshot, PromptEmbeds) else type(snapshot).__name__)
        raise TypeError(
            "PreprocessedInputs.prompt_embeds must be the PromptEmbeds "
            f"LLM.preprocess() returned, got {got}.")
    positions = snapshot.positions
    if (positions.dtype != torch.int64 or positions.dim() != 1
            or positions.numel() == 0 or int(positions[0]) < 0
            or int(positions[-1]) >= len(prompt_token_ids) or bool(
                (positions[1:] <= positions[:-1]).any())):
        raise ValueError("PreprocessedInputs.prompt_embeds positions do not "
                         "fit its prompt_token_ids.")
    mask = torch.zeros(len(prompt_token_ids), dtype=torch.bool, device="cpu")
    mask[positions] = True
    _, rebuilt = build_prompt_embeds(prompt_token_ids, snapshot.embeds, mask)
    return rebuilt


def _carries_prompt_embeds(inputs: object) -> bool:
    """Whether a raw prompt dict carries prompt_embeds or prompt_embeds_mask."""
    return isinstance(
        inputs, dict) and (inputs.get("prompt_embeds") is not None
                           or inputs.get("prompt_embeds_mask") is not None)


def _check_prompt_embeds_execution_mode(llm: "BaseLLM") -> None:
    """Refuse prompt_embeds on an LLM that does not generate from a decoder-only model."""
    if llm.args.backend != "pytorch":
        raise ValueError(
            f"prompt_embeds is not supported with the {llm.args.backend} "
            "backend.")
    if (llm._is_encoder_decoder_model() or llm.args.mm_encoder_only
            or llm._encode_only):
        raise ValueError(
            "prompt_embeds requires a decoder-only generation model.")


class BaseLLM:
    """The base class for all LLM classes.
    """

    _supervised_attach_info: Optional[dict] = None
    _is_attached_frontend: bool = False
    _is_remote_engine_frontend: bool = False
    _tokenizer_dir: Optional[Path] = None
    _unresolved_tokenizer: str | None = None
    input_processor: InputProcessor | BaseMultimodalInputProcessor

    def __init__(self,
                 model: Union[str, Path],
                 tokenizer: Optional[Union[str, Path, TokenizerBase,
                                           PreTrainedTokenizerBase]] = None,
                 tokenizer_mode: Literal['auto', 'slow'] = 'auto',
                 skip_tokenizer_init: bool = False,
                 trust_remote_code: bool = False,
                 tensor_parallel_size: int = 1,
                 dtype: str = "auto",
                 revision: Optional[str] = None,
                 tokenizer_revision: Optional[str] = None,
                 **kwargs: Any) -> None:

        self._executor_cls = kwargs.pop("executor_cls", GenerationExecutor)
        enable_routing_load = kwargs.pop("_enable_routing_load", False)
        openengine_discovery = kwargs.pop("_openengine_discovery", None)
        self._orchestrator_type = kwargs.get("orchestrator_type", None)
        self._llm_id = None
        self._disaggregated_params: dict | None = None
        # dict containing startup metrics like weight loading time
        self._startup_metrics: dict | None = None

        log_level = logger.level
        logger.set_level("info")  # force display the backend

        try:
            env_overrides = kwargs.get("env_overrides", None)
            if env_overrides and any(
                    name.startswith("TLLM_ENGINE_") for name in env_overrides):
                from .engine_client._endpoint_config import \
                    validate_engine_env_overrides
                validate_engine_env_overrides(
                    env_overrides,
                    process_endpoint=os.getenv("TLLM_ENGINE_ENDPOINT"))
            launch_queues = os.environ.get(LAUNCH_QUEUES_ENV)
            # Rebalance validation and launch-queue setup read process state.
            # Apply caller overrides before either one observes that state.
            self._process_env_overrides(env_overrides)
            # Resolve remote/attached frontend mode immediately after applying
            # env_overrides so TorchLlmArgs validators do not probe local GPUs
            # via torch.cuda.device_count() on CPU-only remote frontends.
            attach_env = os.getenv("TLLM_EXECUTOR_ATTACH_INFO")
            endpoint_env = os.getenv("TLLM_ENGINE_ENDPOINT")
            supervised = getattr(self, "_supervised_attach_info",
                                 None) is not None
            if supervised and (attach_env or endpoint_env is not None):
                raise ValueError("Conflicting supervised attach settings")
            if attach_env and endpoint_env is not None:
                raise ValueError(
                    "TLLM_EXECUTOR_ATTACH_INFO and TLLM_ENGINE_ENDPOINT cannot "
                    "be set at the same time.")
            self._is_remote_engine_frontend = endpoint_env is not None
            self._is_attached_frontend = (bool(attach_env) or supervised
                                          or self._is_remote_engine_frontend)
            if self._is_remote_engine_frontend:
                from .engine_client._endpoint_config import \
                    validate_engine_endpoint

                # Validate remote settings before any tokenizer or model download.
                validate_engine_endpoint(endpoint_env)
                if "mm_encoder_only" in kwargs and TypeAdapter(
                        bool).validate_python(kwargs["mm_encoder_only"]):
                    raise ValueError("mm_encoder_only=True is not supported "
                                     "with TLLM_ENGINE_ENDPOINT.")
                if kwargs.get("post_processor_hook"):
                    raise ValueError("post_processor_hook is not supported "
                                     "with TLLM_ENGINE_ENDPOINT.")
                if kwargs.get("gen_prompt_tail_tokens") is not None:
                    raise ValueError("gen_prompt_tail_tokens is not supported "
                                     "with TLLM_ENGINE_ENDPOINT.")
            if (self._is_remote_engine_frontend
                    or supervised) and kwargs.get("gpus_per_node") is None:
                # Always set it to the whole parallel world so validation never probes
                # GPUs; invalid sizes are still rejected by the args validators.
                try:
                    world_size = (
                        int(tensor_parallel_size) *
                        int(kwargs.get("pipeline_parallel_size") or 1) *
                        int(kwargs.get("context_parallel_size") or 1))
                except (TypeError, ValueError):
                    world_size = 1
                kwargs["gpus_per_node"] = max(1, world_size)
            if kwargs.get("backend") == "pytorch":
                # This must precede TorchLlmArgs validators and GPU probes.
                moe_config = kwargs.get("moe_config")
                if isinstance(moe_config, dict):
                    moe_config = MoeConfig(**moe_config)
                    kwargs["moe_config"] = moe_config
                queue_overrides = configure_moe_launch_queues(
                    moe_config, env_overrides, initial_setting=launch_queues)
                if queue_overrides is not env_overrides:
                    kwargs["env_overrides"] = queue_overrides
                    env_overrides = queue_overrides

            backend = kwargs.get('backend', None)
            if backend == "pytorch":
                logger.info("Using LLM with PyTorch backend")
                llm_args_cls = TorchLlmArgs
                if self._orchestrator_type == "ray" or mpi_disabled():
                    self._orchestrator_type = "ray"
                    os.environ["TLLM_DISABLE_MPI"] = "1"
                    # Propagate to args construction
                    kwargs["orchestrator_type"] = "ray"

            else:
                raise ConfigInputError(
                    f"Unknown backend: {backend!r}. Supported backends are "
                    "'pytorch'.")

            # check the kwargs and raise ValueError directly
            valid_keys = set(
                list(llm_args_cls.model_fields.keys()) +
                ['_mpi_session', 'backend'])
            if issubclass(llm_args_cls, TorchLlmArgs):
                # Values are vetted by TorchLlmArgs._drop_removed_args.
                valid_keys |= TORCH_LLMARGS_REMOVED_ARGS
            for key in kwargs:
                if key not in valid_keys:
                    raise ValueError(
                        f"{self.__class__.__name__} got invalid argument: {key}"
                    )

            effective_tokenizer = tokenizer
            if self._is_remote_engine_frontend and not skip_tokenizer_init:
                from .llm_utils import resolve_remote_tokenizer_dir

                source = tokenizer
                if (source is None and
                    (tokenizer_revision is not None or
                     (kwargs.get("custom_tokenizer") and revision is not None))
                        and not Path(os.path.expanduser(model)).is_dir()):
                    source = model
                if isinstance(source, (str, Path)) and str(source).strip():
                    self._tokenizer_dir = resolve_remote_tokenizer_dir(
                        source,
                        model_spec=model,
                        revision=revision,
                        tokenizer_revision=tokenizer_revision,
                        trust_remote_code=trust_remote_code)
                    if self._tokenizer_dir is not None:
                        effective_tokenizer = self._tokenizer_dir
                    else:
                        self._unresolved_tokenizer = str(source).strip()

            self.args = llm_args_cls(model=model,
                                     tokenizer=effective_tokenizer,
                                     tokenizer_mode=tokenizer_mode,
                                     skip_tokenizer_init=skip_tokenizer_init,
                                     trust_remote_code=trust_remote_code,
                                     tensor_parallel_size=tensor_parallel_size,
                                     dtype=dtype,
                                     revision=revision,
                                     tokenizer_revision=tokenizer_revision,
                                     **kwargs)
            self.args._enable_routing_load = enable_routing_load
            self.args._openengine_discovery = openengine_discovery
            from tensorrt_llm.executor.checkpoint import (
                checkpoint_enabled, validate_checkpoint_config)
            if checkpoint_enabled(self.args.env_overrides):
                validate_checkpoint_config(self.args)

            self._capture_usage_startup(llm_args=self.args)

        except Exception as e:
            logger.error(
                f"Failed to parse the arguments for the LLM constructor: {e}")
            raise e

        finally:
            logger.set_level(log_level)  # restore the log level

        # Before the ranks these args go to are spawned and before the usage
        # report reads them, so that one description of the deployment reaches
        # both. Imported behind the check so that no other deployment loads
        # this connector's package, which pulls in its worker and scheduler.
        # The registry names every preset's module without importing any of
        # them, and tolerates an absent connector config.
        from .._torch.pyexecutor.connectors.registry import uses_connector
        if uses_connector(self.args.kv_connector_config, "mooncake-store"):
            from .._torch.pyexecutor.connectors.mooncake_store.settings import \
                apply_effective_settings
            apply_effective_settings(self.args)

        logger_debug(f"LLM.args.mpi_session: {self.args.mpi_session}\n",
                     "yellow")
        self.mpi_session = self.args.mpi_session
        # Keep the live session on LLM only. LLM args are passed to model-build
        # tasks and executor workers, and MpiSession objects are not pickleable.
        self.args.mpi_session = None
        self._owns_mpi_session = self.mpi_session is None

        # Build this LLM's post-processing hook for the in-proxy detok path (each
        # postproc worker builds its own). Resolving here fails fast on a bad
        # import path at startup rather than per-request.
        _post_processor_path = getattr(self.args, "post_processor_hook", None)
        self._post_processor_hook = (
            load_post_processor_hook(_post_processor_path)
            if _post_processor_path else None)

        # Attached serving frontends and external gRPC engine frontends connect
        # to an already-running engine: they must not spawn an MPI session or
        # probe local GPUs (see GenerationExecutor.create).
        if self.args.parallel_config.is_multi_gpu and not self._is_attached_frontend:
            if os.getenv("RAY_LOCAL_WORLD_SIZE") is None:
                # An LLM that creates its own MPI pool spawns every rank on this
                # node; Ray and external launches may spread them over nodes.
                check_visible_gpus(
                    self.args.parallel_config,
                    all_ranks_local=self.args.orchestrator_type != "ray"
                    and self.mpi_session is None
                    and not get_spawn_proxy_process_env())

            logger.info(
                f'start MpiSession with {self.args.parallel_config.world_size} workers'
            )
            # _owns_mpi_session is already True here: this branch only runs
            # when no external session was supplied.
            if not self.mpi_session:
                mpi_process_pre_spawned: bool = get_spawn_proxy_process_env()
                if not mpi_process_pre_spawned:
                    logger_debug("LLM create MpiPoolSession\n", "yellow")
                    self.mpi_session = MpiPoolSession(
                        n_workers=self.args.parallel_config.world_size)
                else:
                    logger_debug("LLM create MpiCommSession\n", "yellow")
                    self.mpi_session = create_mpi_comm_session(
                        self.args.parallel_config.world_size)

        try:
            self._executor: Optional[GenerationExecutor] = None
            self._encode_only: bool = False
            self._encoder_executor = None

            self._hf_model_dir: Optional[Path] = None
            self._hf_model_config = None
            # The EOS token id or ids config.json names, for a tokenizer and
            # a generation_config.json that name none.
            self._config_eos_token_id: Optional[Union[int, list[int]]] = None
            self._generation_config = None
            # Raw JSON preserves explicit keys; GenerationConfig fills defaults.
            self._generation_config_explicit_values: dict[str, Any] = {}

            self._build_model()

            # Only the selected IPC proxy knows the effective wire mode.
            # Strict protobuf cannot carry the torch.dtype fields in
            # VisionNormalization, so send host-normalized pixels instead.
            if (getattr(self._executor, "_serve_engine_wire_mode", "off")
                    == "strict" and isinstance(self.input_processor,
                                               BaseMultimodalInputProcessor)):
                self.input_processor._vision_gpu_normalize = False

        except Exception:
            # _owns_mpi_session is assigned before this try block, so it is
            # always present here.
            if self.mpi_session is not None and self._owns_mpi_session:
                self.mpi_session.shutdown()
            raise

        try:
            if self.args.otlp_traces_endpoint:
                tracing.init_tracer("trt.llm", self.args.otlp_traces_endpoint)
                logger.info(
                    f"Initialized OTLP tracer successfully, endpoint: {self.args.otlp_traces_endpoint}"
                )
        except Exception as e:
            logger.error(f"Failed to initialize OTLP tracer: {e}")

        exception_handler.register(self, 'shutdown')
        atexit.register(LLM._shutdown_wrapper, weakref.ref(self))

    def _capture_usage_startup(self, **context: Any) -> None:
        """Capture optional startup context without affecting model construction."""
        try:
            from tensorrt_llm.usage import record_llm_initialization_attempt
            from tensorrt_llm.usage.usage_lib import _capture_startup_context

            args = context.get("llm_args")
            if (args is not None and hasattr(self, "_usage_attempt_tracked")
                    and not self._usage_attempt_tracked):
                self._usage_attempt_tracked = record_llm_initialization_attempt(
                    args.telemetry_config)
            _capture_startup_context(**context)
        except Exception as exc:
            logger.debug("Usage telemetry startup capture failed: %s", exc)

    def _start_usage_reporting(self) -> None:
        """Start the success-only initial report and heartbeat stream."""
        try:
            import tensorrt_llm.usage as _usage

            telemetry_config = getattr(self.args, 'telemetry_config', None)
            # Promote UNKNOWN -> LLM_CLASS for direct Python API usage.
            # CLI commands set their specific context before LLM construction,
            # so this only fires for users calling LLM() directly.
            if (telemetry_config is not None and telemetry_config.usage_context
                    == _usage.UsageContext.UNKNOWN):
                telemetry_config = telemetry_config.model_copy(
                    update={"usage_context": _usage.UsageContext.LLM_CLASS})
            pretrained_config = self._hf_model_config
            if getattr(self, "_encoder_executor", None) is not None:
                try:
                    runtime_pretrained_config = (
                        self._encoder_executor.pretrained_config)
                    if runtime_pretrained_config is not None:
                        pretrained_config = runtime_pretrained_config
                except AttributeError:
                    # Missing runtime metadata must not suppress usage reporting.
                    pass
            _usage.report_usage(
                llm_args=self.args,
                pretrained_config=pretrained_config,
                telemetry_config=telemetry_config,
            )
        except Exception as exc:
            logger.debug("Usage telemetry setup failed: %s", exc)

    @property
    @set_api_status("beta")
    def llm_id(self) -> str:
        if self._llm_id is None:
            hostname = socket.gethostname()
            pid = os.getpid()
            timestamp = int(time.time() * 1000)
            self._llm_id = f"{hostname}-{pid}-{timestamp}"

        return self._llm_id

    @set_api_status("prototype")
    def get_data_transceiver_state(self) -> bytes:
        """Get the serialized DataTransceiverState for arbitrary KV cache transfer.

        Returns:
            bytes: Serialized DataTransceiverState, or empty bytes if no transceiver is configured.
        """
        if self._executor is None:
            return b""
        return self._executor.get_data_transceiver_state()

    @property
    @set_api_status("beta")
    def disaggregated_params(self) -> dict:
        if self._is_remote_engine_frontend:
            return self._executor.get_disaggregated_params(
            ) if self._executor else {}
        if self._disaggregated_params is None:
            self._disaggregated_params = self._executor.get_disaggregated_params(
            ) if self._executor else {}
        return self._disaggregated_params

    @property
    @set_api_status("beta")
    def startup_metrics(self) -> dict:
        """Cache and return rank-0 startup metrics.

        Returns:
            dict: The cached metrics, or an empty dict when metrics retrieval fails.
        """
        if self._startup_metrics is None:
            startup_metrics = self._executor.get_startup_metrics(
            ) if self._executor else {}
            if startup_metrics is None:
                return {}
            self._startup_metrics = startup_metrics
        return self._startup_metrics

    @staticmethod
    def _is_token_id_list(value: Any) -> bool:
        return isinstance(value, list) and all(
            isinstance(token, int) for token in value)

    @classmethod
    def _is_unbatched_inputs(cls, inputs: Any) -> bool:
        if inputs is None:
            return False
        if isinstance(inputs, str) or isinstance(inputs, dict):
            return True
        if cls._is_token_id_list(inputs):
            return True
        return False

    @classmethod
    def _is_unbatched_optional_inputs(cls, *values: Any) -> bool:
        for value in values:
            if value is None:
                continue
            return cls._is_unbatched_inputs(value)
        return True

    @classmethod
    def _item_at(cls,
                 maybe_batched: Any,
                 pos: int,
                 *,
                 token_ids_are_scalar: bool = False) -> Any:
        if maybe_batched is None:
            return None
        if token_ids_are_scalar and cls._is_token_id_list(maybe_batched):
            return maybe_batched
        if isinstance(maybe_batched, list):
            return maybe_batched[pos]
        return maybe_batched

    @staticmethod
    def _copy_prompt_inputs(inputs: PromptInputs) -> PromptInputs:
        if isinstance(inputs, dict):
            return dict(inputs)
        return inputs

    @classmethod
    def _normalize_token_ids(cls, token_ids: Any, name: str) -> List[int]:
        if cls._is_token_id_list(token_ids):
            return list(token_ids)
        if hasattr(token_ids, "tolist"):
            normalized = token_ids.tolist()
            if cls._is_token_id_list(normalized):
                return normalized
        raise TypeError(f"{name} must be a list of token ids.")

    def _is_encoder_decoder_model(self) -> bool:
        return bool(getattr(self._hf_model_config, "is_encoder_decoder", False))

    def _get_decoder_start_token_id(self) -> int:
        configs = [
            self._generation_config,
            self._hf_model_config,
            getattr(self._hf_model_config, "text_config", None),
        ]
        for attr_name in ("decoder_start_token_id", "bos_token_id"):
            for config in configs:
                token_id = getattr(config, attr_name, None)
                if token_id is not None:
                    return int(token_id)
        raise ValueError(
            "decoder_start_token_id is required for encoder-decoder models.")

    @staticmethod
    def _validate_prepared_media(params: MultimodalParams) -> None:
        data = params.multimodal_data or {}
        if data.get("multimodal_embedding") is not None or not any(
                data.get(key) is not None
                for key in (*MEDIA_MODALITIES, "input_image_embeds",
                            "input_audio_embeds")):
            return
        metadata = params.item_metadata
        if metadata is None and params.multimodal_input is None:
            return
        if metadata is None or not metadata.item_refs:
            raise ValueError(
                "Prepared media inputs require nonempty item_metadata.item_refs. "
                "Pass the result of LLM.preprocess().")
        metadata.validate()

    @overload
    def generate(
        self,
        inputs: GenerationInputs,
        sampling_params: Optional[Union[SamplingParams,
                                        List[SamplingParams]]] = None,
        use_tqdm: bool = True,
        lora_request: Optional[Union[LoRARequest,
                                     Sequence[LoRARequest]]] = None,
        prompt_adapter_request: Optional[Union[
            PromptAdapterRequest, Sequence[PromptAdapterRequest]]] = None,
        kv_cache_retention_config: Optional[Union[
            KvCacheRetentionConfig, Sequence[KvCacheRetentionConfig]]] = None,
        disaggregated_params: Optional[Union[
            DisaggregatedParams, Sequence[DisaggregatedParams]]] = None,
        scheduling_params: Optional[Union[SchedulingParams,
                                          List[SchedulingParams]]] = None,
        conversation_params: Optional[Union[ConversationParams,
                                            List[ConversationParams]]] = None,
        cache_salt: Optional[Union[str, Sequence[str]]] = None,
        priority: Union[float, List[float]] = DEFAULT_REQUEST_PRIORITY,
        kv_hints: Optional[Union[KvHintsInput,
                                 List[Optional[KvHintsInput]]]] = None,
    ) -> RequestOutput:
        ...

    @overload
    def generate(
        self,
        inputs: Union[GenerationInputs, Sequence[GenerationInputs]],
        sampling_params: Optional[Union[SamplingParams,
                                        List[SamplingParams]]] = None,
        use_tqdm: bool = True,
        lora_request: Optional[Union[LoRARequest,
                                     Sequence[LoRARequest]]] = None,
        prompt_adapter_request: Optional[Union[
            PromptAdapterRequest, Sequence[PromptAdapterRequest]]] = None,
        kv_cache_retention_config: Optional[Union[
            KvCacheRetentionConfig, Sequence[KvCacheRetentionConfig]]] = None,
        disaggregated_params: Optional[Union[
            DisaggregatedParams, Sequence[DisaggregatedParams]]] = None,
        scheduling_params: Optional[Union[SchedulingParams,
                                          List[SchedulingParams]]] = None,
        conversation_params: Optional[Union[ConversationParams,
                                            List[ConversationParams]]] = None,
        cache_salt: Optional[Union[str, Sequence[str]]] = None,
        priority: Union[float, List[float]] = DEFAULT_REQUEST_PRIORITY,
        kv_hints: Optional[Union[KvHintsInput,
                                 List[Optional[KvHintsInput]]]] = None,
    ) -> Union[RequestOutput, List[RequestOutput]]:
        ...

    def generate(
        self,
        inputs: Union[GenerationInputs, Sequence[GenerationInputs]],
        sampling_params: Optional[Union[SamplingParams,
                                        List[SamplingParams]]] = None,
        use_tqdm: bool = True,
        lora_request: Optional[Union[LoRARequest,
                                     Sequence[LoRARequest]]] = None,
        prompt_adapter_request: Optional[Union[
            PromptAdapterRequest, Sequence[PromptAdapterRequest]]] = None,
        kv_cache_retention_config: Optional[Union[
            KvCacheRetentionConfig, Sequence[KvCacheRetentionConfig]]] = None,
        disaggregated_params: Optional[Union[
            DisaggregatedParams, Sequence[DisaggregatedParams]]] = None,
        scheduling_params: Optional[Union[SchedulingParams,
                                          List[SchedulingParams]]] = None,
        conversation_params: Optional[Union[ConversationParams,
                                            List[ConversationParams]]] = None,
        cache_salt: Optional[Union[str, Sequence[str]]] = None,
        priority: Union[float, List[float]] = DEFAULT_REQUEST_PRIORITY,
        kv_hints: Optional[Union[KvHintsInput,
                                 List[Optional[KvHintsInput]]]] = None,
    ) -> Union[RequestOutput, List[RequestOutput]]:
        """Generate output for the given prompts in the synchronous mode.
        Synchronous generation accepts either single prompt or batched prompts.

        Args:
            inputs (tensorrt_llm.inputs.data.GenerationInputs, Sequence[tensorrt_llm.inputs.data.GenerationInputs]): The prompt text, token ids, or prompt embeddings.
                It can be single prompt or batched prompts.
            sampling_params (tensorrt_llm.sampling_params.SamplingParams, List[tensorrt_llm.sampling_params.SamplingParams], optional): The sampling params for the generation. Defaults to None.
                A default one will be used if not provided.
            use_tqdm (bool): Whether to use tqdm to display the progress bar. Defaults to True.
            lora_request (tensorrt_llm.executor.request.LoRARequest, Sequence[tensorrt_llm.executor.request.LoRARequest], optional):
                LoRA request to use for generation, if any. Defaults to None.
            prompt_adapter_request (tensorrt_llm.executor.request.PromptAdapterRequest, Sequence[tensorrt_llm.executor.request.PromptAdapterRequest], optional):
                Deprecated and scheduled for removal. Prompt adapters are unsupported by the PyTorch executor; omit this argument or pass None.
            kv_cache_retention_config (tensorrt_llm.bindings.executor.KvCacheRetentionConfig, Sequence[tensorrt_llm.bindings.executor.KvCacheRetentionConfig], optional):
                Configuration for the request's retention in the KV Cache. Defaults to None.
            disaggregated_params (tensorrt_llm.disaggregated_params.DisaggregatedParams, Sequence[tensorrt_llm.disaggregated_params.DisaggregatedParams], optional):
                Disaggregated parameters. Defaults to None.
            scheduling_params (tensorrt_llm.scheduling_params.SchedulingParams, List[tensorrt_llm.scheduling_params.SchedulingParams], optional):
                Scheduling parameters. Defaults to None.
            conversation_params (tensorrt_llm.conversation_params.ConversationParams, List[tensorrt_llm.conversation_params.ConversationParams], optional):
                Conversation parameters. Defaults to None.
            cache_salt (str, Sequence[str], optional): If specified, KV cache will be salted with the provided string to limit the kv cache reuse to the requests with the same string. Defaults to None.
            priority (float, List[float]): The scheduling priority for the request(s), in the range [0, 1]. Higher values indicate higher priority. Defaults to 0.5.
            kv_hints (tensorrt_llm.kv_hints.protocol.KvHintsInput, List[Optional[tensorrt_llm.kv_hints.protocol.KvHintsInput]], optional): Prototype typed or raw JSON KV hint metadata. A scalar repeats the same envelope and message_id for every prompt; an aligned list supplies per-prompt hints. Unknown versions, oversized envelopes and malformed hints are ignored at admission. Transporting hints does not execute actions. Defaults to None.

        Returns:
            Union[tensorrt_llm.llmapi.llm.RequestOutput, List[tensorrt_llm.llmapi.llm.RequestOutput]]: The output data of the completion request to the LLM.
        """
        unbatched = self._is_unbatched_optional_inputs(inputs)
        if inputs is not None and not unbatched:
            if isinstance(inputs[0], int):
                unbatched = True

        if unbatched and inputs is not None:
            inputs = [inputs]

        if inputs is None:
            request_inputs_list = [None]
        else:
            request_inputs_list = [prompt_inputs(i) for i in inputs]

        if isinstance(kv_hints,
                      list) and len(kv_hints) != len(request_inputs_list):
            raise ValueError(
                "kv_hints list length must match the number of prompts")

        if isinstance(priority, list):
            if len(priority) != len(request_inputs_list):
                raise ValueError(
                    f"priority list length ({len(priority)}) does not match "
                    f"number of prompts ({len(request_inputs_list)})")
            for p in priority:
                if not (0.0 <= p <= 1.0):
                    raise ValueError(
                        f"priority must be a float in [0.0, 1.0], got {p}")
        else:
            if not (0.0 <= priority <= 1.0):
                raise ValueError(
                    f"priority must be a float in [0.0, 1.0], got {priority}")

        if (len(request_inputs_list) > 1
                and isinstance(disaggregated_params, DisaggregatedParams)
                and _handoff_exports(disaggregated_params)):
            raise ValueError(
                "Batched generate() requires one DisaggregatedParams per "
                "prompt when carrying multimodal IPC handles.")
        if (isinstance(disaggregated_params, Sequence)
                and not isinstance(disaggregated_params, (str, bytes))):
            disaggregated_params = list(disaggregated_params)
            if len(disaggregated_params) != len(request_inputs_list):
                raise ValueError(
                    f"disaggregated_params length ({len(disaggregated_params)}) "
                    f"does not match number of prompts ({len(request_inputs_list)})"
                )

        futures = []
        for i, request_input in enumerate(request_inputs_list):
            future = self.generate_async(
                request_input,
                sampling_params=self._item_at(sampling_params, i),
                lora_request=self._item_at(lora_request, i),
                prompt_adapter_request=self._item_at(prompt_adapter_request, i),
                kv_cache_retention_config=self._item_at(
                    kv_cache_retention_config, i),
                disaggregated_params=self._item_at(disaggregated_params, i),
                scheduling_params=self._item_at(scheduling_params, i),
                conversation_params=self._item_at(conversation_params, i),
                cache_salt=self._item_at(cache_salt, i),
                priority=self._item_at(priority, i),
                kv_hints=self._item_at(kv_hints, i),
                streaming=False,
            )
            futures.append(future)

        for future in tqdm(futures,
                           desc="Processed requests",
                           dynamic_ncols=True,
                           disable=not use_tqdm):
            future.result()

        if unbatched:
            futures = futures[0]

        return futures

    @nvtx_range_debug("LLM.generate_async", color="green", category="LLM")
    def generate_async(
        self,
        inputs: Union[GenerationInputs, PreprocessedInputs],
        sampling_params: Optional[SamplingParams] = None,
        lora_request: Optional[LoRARequest] = None,
        prompt_adapter_request: Optional[PromptAdapterRequest] = None,
        streaming: bool = False,
        kv_cache_retention_config: Optional[KvCacheRetentionConfig] = None,
        disaggregated_params: Optional[DisaggregatedParams] = None,
        trace_headers: Optional[Mapping[str, str]] = None,
        _postproc_params: Optional[PostprocParams] = None,
        scheduling_params: Optional[SchedulingParams] = None,
        conversation_params: Optional[ConversationParams] = None,
        cache_salt: Optional[str] = None,
        priority: float = DEFAULT_REQUEST_PRIORITY,
        kv_hints: Optional[KvHintsInput] = None,
        _keep_prompt_int32: bool = False,
    ) -> RequestOutput:
        """Generate output for the given prompt in the asynchronous mode.
        Asynchronous generation accepts single prompt only.

        Args:
            inputs (Union[tensorrt_llm.inputs.data.GenerationInputs, tensorrt_llm.llmapi.llm.PreprocessedInputs]): The prompt text, token ids or prompt embeddings, or a `PreprocessedInputs` returned by `preprocess`. If the latter, tokenization and multimodal processing are skipped; prompt_embeds rows it carries are copied and hashed again.
            sampling_params (tensorrt_llm.sampling_params.SamplingParams, optional): The sampling params for the generation. Defaults to None.
                A default one will be used if not provided.
            lora_request (tensorrt_llm.executor.request.LoRARequest, optional): LoRA request to use for generation, if any. Defaults to None.
            prompt_adapter_request (tensorrt_llm.executor.request.PromptAdapterRequest, optional): Deprecated and scheduled for removal. Prompt adapters are unsupported by the PyTorch executor; omit this argument or pass None.
            streaming (bool): Whether to use the streaming mode for the generation. Defaults to False.
            kv_cache_retention_config (tensorrt_llm.bindings.executor.KvCacheRetentionConfig, optional): Configuration for the request's retention in the KV Cache. Defaults to None.
            disaggregated_params (tensorrt_llm.disaggregated_params.DisaggregatedParams, optional): Disaggregated parameters. Defaults to None.
            trace_headers (Mapping[str, str], optional): Trace headers. Defaults to None.
            scheduling_params (tensorrt_llm.scheduling_params.SchedulingParams, optional): Scheduling parameters. Defaults to None.
            conversation_params (tensorrt_llm.conversation_params.ConversationParams, optional): Conversation parameters. Defaults to None.
            cache_salt (str, optional): If specified, KV cache will be salted with the provided string to limit the kv cache reuse to the requests with the same string. Defaults to None.
            priority (float): The scheduling priority for the request, in the range [0, 1]. Higher values indicate higher priority. Defaults to 0.5.
            kv_hints (tensorrt_llm.kv_hints.protocol.KvHintsInput, optional): Prototype typed or raw JSON KV hint metadata from a trusted caller. Unknown versions, oversized envelopes and malformed hints are ignored at admission. Payloads are transported without executing actions or selecting a source. Defaults to None.

        Returns:
            tensorrt_llm.llmapi.llm.RequestOutput: The output data of the completion request to the LLM.

        Note:
            If this call raises during frontend setup before submitting to the executor,
            the multimodal exports carried by ``disaggregated_params`` (or
            ``inputs.multimodal_params``) are released; do not resubmit or release them.
        """
        restored_mrope = False
        multimodal_params = (inputs.multimodal_params if isinstance(
            inputs, PreprocessedInputs) else None)
        try:
            if self._encode_only:
                raise RuntimeError(
                    "generate_async() is not available when encode_only=True. "
                    "Use llm.encode() for encoder-only models.")

            # Check if the worker is shutting down
            if self._executor is None or self._executor.is_shutdown():
                raise RuntimeError("LLM is shutting down")

            sampling_params = self._prepare_sampling_params(sampling_params)

            # With pytorch backend, py_executor has logic to handle max_tokens of 1,
            # so set to 1 to avoid allocating unnecessary KV cache blocks for single request
            is_ctx_only = disaggregated_params is not None and disaggregated_params.request_type == "context_only"
            is_gen_only = disaggregated_params is not None and disaggregated_params.request_type == "generation_only"

            if is_ctx_only:
                if not (self._is_remote_engine_frontend or getattr(
                        self._executor, "is_external_grpc_engine", False)):
                    sampling_params.max_tokens = 1
                self._configure_bart_decoder_prefix(sampling_params)

            inputs = _normalize_decode_inputs(inputs, disaggregated_params)
            prompt_embeds = None
            submitted_ids: Tuple[int, ...] = ()
            if _carries_prompt_embeds(inputs):
                inputs, prompt_embeds = self._split_prompt_embeds(inputs)
                # Rows index these ids; a processor may edit the list in place.
                submitted_ids = tuple(inputs["prompt_token_ids"])
            elif (isinstance(inputs, PreprocessedInputs)
                  and inputs.prompt_embeds is not None):
                _check_prompt_embeds_execution_mode(self)
                prompt_embeds = _resnapshot_prompt_embeds(
                    inputs.prompt_embeds, inputs.prompt_token_ids)
                submitted_ids = tuple(inputs.prompt_token_ids)

            if (not is_gen_only and disaggregated_params is not None
                    and disaggregated_params.multimodal_embedding_handles
                    is not None
                    and disaggregated_params.multimodal_input_layout is None
                    and multimodal_params is not None
                    and multimodal_params.embeddings is None
                    and multimodal_params.item_metadata is not None):
                # Without an encoder layout, the expanded IDs cannot reconstruct
                # the original prompt. Use the prepared media and their positions.
                unused = _handoff_exports(disaggregated_params)
                mm_input = multimodal_params.multimodal_input
                disaggregated_params = replace(
                    disaggregated_params,
                    multimodal_hashes=mm_input.multimodal_hashes
                    if mm_input is not None else None,
                    multimodal_embedding_handles=None,
                    mrope_position_ids_handle=None,
                    mrope_position_deltas_handle=None)
                mrope = multimodal_params.multimodal_data.get("mrope_config")
                _release_unused_exports(unused, list((mrope or {}).values()))

            if (isinstance(inputs, PreprocessedInputs)
                    and inputs.encoder_input_token_ids is None
                    and (is_gen_only or
                         (disaggregated_params is None and
                          (prompt_embeds is not None
                           or isinstance(inputs.prompt_token_ids, list))))):
                prompt_token_ids = inputs.prompt_token_ids
                prompt = None
                encoder_input_token_ids = None
                if multimodal_params is not None:
                    self._validate_prepared_media(multimodal_params)
            else:
                (prompt_token_ids, prompt, multimodal_params,
                 encoder_input_token_ids) = self._preprocess(
                     inputs, sampling_params, disaggregated_params)

            if prompt_embeds is not None:
                prompt_embeds = _place_prompt_embeds(prompt_embeds,
                                                     submitted_ids,
                                                     prompt_token_ids,
                                                     multimodal_params,
                                                     disaggregated_params)
            if is_gen_only and disaggregated_params.prompt_embeds is not None:
                # The worker needs only the matching context identity.
                identity = disaggregated_params.prompt_embeds
                if (prompt_embeds is not None
                        and prompt_embeds.digest != identity.digest):
                    raise ValueError(
                        "prompt_embeds of a generation-only request must match "
                        "the context request's.")
                prompt_embeds = identity
            elif (is_gen_only and prompt_embeds is not None
                  and disaggregated_params.first_gen_tokens is not None):
                # The context result came from a plain-token prompt.
                raise ValueError(
                    "prompt_embeds of a generation-only request must match "
                    "the context request's.")

            if is_gen_only and disaggregated_params is not None:
                params = disaggregated_params
                local = multimodal_params.multimodal_input if multimodal_params else None
                data = (multimodal_params.multimodal_data
                        or {}) if multimodal_params else {}
                # An empty media map can still add a mask and block flag.
                has_media = (local is not None or bool(
                    data.keys() - {
                        "multimodal_embed_mask_cumsum",
                        "mm_bidirectional_blocks", "mrope_config"
                    }) or isinstance(inputs, dict)
                             and any(not _empty_media(inputs.get(key))
                                     for key in ("multi_modal_data",
                                                 "multi_modal_embeddings")))
                if has_media:
                    if (_context_first_decode(params)
                            or params.multimodal_input is not None):
                        private = not _matches_context(local, params,
                                                       len(prompt_token_ids))
                    else:
                        private = local is None
                elif (is_text_only_handoff(params)
                      and params.mrope_position_ids_handle is None
                      and params.mrope_position_deltas_handle is None):
                    private = False
                    if _context_first_decode(
                            params) and "mrope_config" not in data:
                        disaggregated_params = replace(
                            params,
                            multimodal_positions=None,
                            multimodal_lengths=None)
                else:
                    identity, private = _context_identity(
                        getattr(self, "input_processor", None),
                        prompt_token_ids, params)
                    # An HTTP frontend can preprocess the expanded IDs before submission.
                    if (_context_first_decode(params)
                            and multimodal_params is None and prompt is None
                            and encoder_input_token_ids is None
                            and (prompt_embeds is None
                                 or params.prompt_embeds is not None)):
                        data = _context_mrope(params, len(prompt_token_ids))
                        restored_mrope = bool(data)
                        if data or identity is not None:
                            multimodal_params = MultimodalParams(
                                multimodal_input=identity, multimodal_data=data)
                    elif identity is not None:
                        private = True
                if private:
                    # A later turn can never reuse this request's private KV.
                    cache_salt = secrets.token_hex(16)
                    conversation_params = None
                    if scheduling_params is not None and scheduling_params.subagent_affinity_id:
                        scheduling_params = replace(scheduling_params,
                                                    subagent_affinity_id=None)
                # Postprocessing workers relay these params with each output chunk.
                if (restored_mrope
                        or disaggregated_params.multimodal_input is not None
                        or disaggregated_params.multimodal_prompt_length
                        is not None):
                    disaggregated_params = replace(
                        disaggregated_params,
                        multimodal_input=None,
                        multimodal_prompt_length=None)
                    # The worker checks handle identity for local multimodal inputs.
                    if restored_mrope:
                        disaggregated_params.mrope_position_ids_handle = None
                        disaggregated_params.mrope_position_deltas_handle = None

            if (disaggregated_params is not None and not restored_mrope
                    and disaggregated_params.mrope_position_ids_handle is None
                    and disaggregated_params.mrope_position_deltas_handle
                    is None and multimodal_params is not None
                    and multimodal_params.multimodal_data is not None):
                mrope_config = multimodal_params.multimodal_data.get(
                    "mrope_config")
                if isinstance(mrope_config, dict):
                    mrope_position_ids = mrope_config.get("mrope_position_ids")
                    mrope_position_deltas = mrope_config.get(
                        "mrope_position_deltas")
                    if (mrope_position_ids is not None
                            and mrope_position_deltas is not None):
                        # Copy before attaching mRoPE handles so P -> D propagation
                        # never mutates a caller-owned DisaggregatedParams.
                        disaggregated_params = replace(
                            disaggregated_params,
                            mrope_position_ids_handle=mrope_position_ids,
                            mrope_position_deltas_handle=mrope_position_deltas,
                        )

            if (not self.args.mm_encoder_only
                    and disaggregated_params is not None
                    and disaggregated_params.multimodal_input_layout is not None
                    and (is_gen_only or
                         (multimodal_params is not None and
                          (multimodal_params.multimodal_input is not None
                           or "multimodal_embedding"
                           in multimodal_params.multimodal_data)))):
                disaggregated_params = replace(disaggregated_params,
                                               multimodal_input_layout=None)

            if (self.args.mm_encoder_only
                    and multimodal_params is not None and isinstance(
                        self.input_processor, BaseMultimodalInputProcessor)):
                encoder_layout = self.input_processor.get_disagg_prefill_inputs(
                    prompt_token_ids, multimodal_params)
                if encoder_layout is not None:
                    disaggregated_params = replace(
                        disaggregated_params or DisaggregatedParams(
                            request_type="context_and_generation"),
                        multimodal_input_layout=encoder_layout)

            arrival_time = steady_clock_now(
            ) if self.args.return_perf_metrics else None

            self._check_arguments(len(prompt_token_ids),
                                  sampling_params,
                                  is_gen_only=is_gen_only)
            if _postproc_params:
                _postproc_params.postproc_args.num_prompt_tokens = len(
                    prompt_token_ids)
        except BaseException:
            if (not restored_mrope and isinstance(inputs, PreprocessedInputs)
                    and inputs.prompt_embeds is not None):
                multimodal_params = inputs.multimodal_params
            _release_unsubmitted_exports(multimodal_params,
                                         disaggregated_params)
            raise
        result = self._executor.generate_async(
            prompt_token_ids,
            sampling_params=sampling_params,
            lora_request=lora_request,
            prompt_adapter_request=prompt_adapter_request,
            streaming=streaming,
            kv_cache_retention_config=kv_cache_retention_config,
            disaggregated_params=disaggregated_params,
            trace_headers=trace_headers,
            postproc_params=_postproc_params,
            multimodal_params=multimodal_params,
            scheduling_params=scheduling_params,
            conversation_params=conversation_params,
            cache_salt=cache_salt,
            arrival_time=arrival_time,
            encoder_input_token_ids=encoder_input_token_ids,
            priority=priority,
            kv_hints=kv_hints,
            prompt_embeds=prompt_embeds,
            keep_prompt_int32=_keep_prompt_int32,
        )

        if sampling_params.return_perf_metrics:
            result.metrics_dict.update(
                {MetricNames.ARRIVAL_TIMESTAMP: time.time()})

        return RequestOutput._from_generation_result(
            result,
            prompt,
            self.tokenizer,
            post_processor_hook=self._post_processor_hook)

    _PROMPT_EMBEDS_ALLOWED_KEYS = frozenset(
        ("prompt_token_ids", "prompt_embeds", "prompt_embeds_mask"))
    _PROMPT_EMBEDS_MULTIMODAL_KEYS = frozenset(
        ("multi_modal_data", "multi_modal_uuids", "mm_processor_kwargs"))

    def _split_prompt_embeds(
            self, inputs: Dict[str, Any]) -> Tuple[TokensPrompt, PromptEmbeds]:
        """Validate a prompt-embedding request and split off its rows.

        Execution-mode restrictions are enforced by the worker at admission.
        """
        if inputs.get("prompt_embeds") is None:
            raise ValueError("prompt_embeds_mask requires prompt_embeds.")
        multimodal = {
            key: inputs[key]
            for key in self._PROMPT_EMBEDS_MULTIMODAL_KEYS
            if inputs.get(key) is not None
        }
        if multimodal and isinstance(inputs["prompt_embeds"],
                                     PrebuiltPromptEmbeds):
            raise ValueError(
                "A PrebuiltPromptEmbeds cannot carry multi_modal_data; pass "
                "a prompt_embeds tensor with prompt_embeds_mask instead.")
        if multimodal and ("prompt_token_ids" not in inputs
                           or inputs.get("prompt_embeds_mask") is None):
            raise ValueError(
                "prompt_embeds with multi_modal_data needs prompt_token_ids and "
                "prompt_embeds_mask.")
        extra_keys = sorted(
            set(inputs) - self._PROMPT_EMBEDS_ALLOWED_KEYS -
            self._PROMPT_EMBEDS_MULTIMODAL_KEYS)
        if extra_keys:
            raise ValueError(
                f"prompt_embeds cannot be combined with {extra_keys}; pass "
                "finalized prompt_token_ids (with prompt_embeds_mask) instead.")
        _check_prompt_embeds_execution_mode(self)
        prompt_token_ids = inputs.get("prompt_token_ids")
        if prompt_token_ids is not None:
            prompt_token_ids = self._normalize_token_ids(
                prompt_token_ids, "prompt_token_ids")
        if isinstance(inputs["prompt_embeds"], PrebuiltPromptEmbeds):
            # trtllm-serve built it off its event loop and keeps no reference;
            # hashing it again would block there. Only its shape is checked.
            snapshot = inputs["prompt_embeds"]
            positions = snapshot.positions
            if (prompt_token_ids is None or snapshot.embeds is None
                    or inputs.get("prompt_embeds_mask") is not None
                    or positions.dim() != 1 or positions.numel() == 0
                    or tuple(snapshot.embeds.shape) != (positions.numel(),
                                                        snapshot.hidden_size)
                    or int(positions[0]) < 0
                    or int(positions[-1]) >= len(prompt_token_ids) or bool(
                        (positions[1:] <= positions[:-1]).any())):
                raise ValueError(
                    "A PrebuiltPromptEmbeds needs the prompt_token_ids it "
                    "was built for and no prompt_embeds_mask.")
            return TokensPrompt(prompt_token_ids=prompt_token_ids), snapshot
        prompt_token_ids, prompt_embeds = build_prompt_embeds(
            prompt_token_ids, inputs["prompt_embeds"],
            inputs.get("prompt_embeds_mask"))
        return TokensPrompt(prompt_token_ids=prompt_token_ids,
                            **multimodal), prompt_embeds

    def _preprocess(
        self,
        inputs: Optional[Union[PromptInputs, PreprocessedInputs]],
        sampling_params: SamplingParams,
        disaggregated_params: Optional[DisaggregatedParams] = None,
    ) -> Tuple[List[int], Optional[str], Optional[MultimodalParams],
               Optional[List[int]]]:
        """Preprocess raw prompts into token IDs and multimodal params.

        This is the CPU-heavy portion of generate_async (tokenization,
        multimodal processing, hash computation).

        Returns:
            `(prompt_token_ids, prompt, multimodal_params, encoder_input_token_ids)`
        """
        has_mm_handoff = _has_mm_handoff(disaggregated_params)
        prepared = None
        if isinstance(inputs, PreprocessedInputs):
            prepared = inputs
            if prepared.multimodal_params is not None:
                self._validate_prepared_media(prepared.multimodal_params)
            inputs = prepared.prompt_token_ids
            if prepared.multimodal_params is None and not has_mm_handoff:
                # Keep flat arrays intact for the executor's int32 buffer.
                inputs = TokensPrompt(prompt_token_ids=inputs)
            elif not isinstance(inputs, list):
                inputs = self._normalize_token_ids(inputs,
                                                   "inputs.prompt_token_ids")
        elif isinstance(inputs, dict):
            inputs = self._copy_prompt_inputs(inputs)
            if "encoder_inputs" in inputs:
                raise ValueError(
                    "encoder_inputs is not supported. Pass encoder input as "
                    "inputs.")
            if "encoder_input_token_ids" in inputs:
                raise ValueError(
                    "encoder_input_token_ids is not supported. Pass encoder "
                    "token IDs as inputs.")
            if "decoder_input_token_ids" in inputs:
                raise ValueError(
                    "decoder_input_token_ids is not supported. Pass decoder "
                    "token IDs as inputs.")

        if _carries_prompt_embeds(inputs):
            # Callers split the rows off first (_split_prompt_embeds); the
            # result here would drop them.
            raise ValueError("prompt_embeds must be split off before "
                             "tokenization.")

        if inputs is None or (isinstance(inputs, dict)
                              and "prompt" not in inputs
                              and "prompt_token_ids" not in inputs):
            raise TypeError(
                f"The inputs must be type str or list of int, but got {type(inputs)}"
            )

        if prepared is None or not isinstance(inputs, dict):
            inputs = prompt_inputs(inputs)

        if "multi_item_part_lens" in inputs:
            raise ValueError(
                "Multi-item scoring is only supported via LLM.encode().")

        # Detokenization for non-fast-path VLMs (prompt_token_ids + MM payload,
        # no prompt) is handled inside BaseMultimodalInputProcessor.__call__
        # and BaseMultimodalInputProcessor.attach_multimodal_embeddings, gated
        # on the `supports_token_id_mm_expansion` class flag.

        is_mm_disagg = (disaggregated_params is not None
                        and disaggregated_params.multimodal_embedding_handles
                        is not None)
        is_gen_only = (disaggregated_params is not None and
                       disaggregated_params.request_type == "generation_only")

        if (not is_gen_only
                and isinstance(inputs.get("prompt_token_ids"), tuple) and
            (has_mm_handoff or inputs.get("multi_modal_data") is not None
             or inputs.get("multi_modal_embeddings") is not None)):
            inputs["prompt_token_ids"] = list(inputs["prompt_token_ids"])
        if is_gen_only and is_mm_disagg and prepared is None:
            raise ValueError(
                "Generation-only mode should not need multimodal parameters")

        multimodal_params = None
        prompt = None
        # Only exports created here are released here; borrowed handoff
        # exports stay with the caller's cleanup.
        owns_exports = False
        export_handles = False

        # Prepared inputs skip the processor unless prefill needs encoder handles.
        if prepared is not None and (
                is_gen_only or not is_mm_disagg or
            (prepared.multimodal_params is not None and "multimodal_embedding"
             in prepared.multimodal_params.multimodal_data)):
            prompt_token_ids = inputs["prompt_token_ids"]
            multimodal_params = prepared.multimodal_params
        # This branch is applicable for Encode --> Prefill handoff scenario,
        # in E/P/D/ and E/PD settings. Prefill worker executes this code path.
        elif disaggregated_params is not None and is_mm_disagg and not is_gen_only:
            build_prefill_inputs = getattr(
                self.input_processor, "build_disagg_prefill_multimodal_inputs",
                None)
            if not getattr(self.input_processor, "support_mm_disagg",
                           False) or not callable(build_prefill_inputs):
                raise ValueError(
                    "Multimodal disaggregated inference is not supported for this model"
                )
            mm_handles = disaggregated_params.multimodal_embedding_handles
            layout_kwargs = {}
            if disaggregated_params.multimodal_input_layout is not None:
                layout_kwargs[
                    "encoder_inputs"] = disaggregated_params.multimodal_input_layout
            prompt_token_ids, multimodal_params = (build_prefill_inputs(
                inputs,
                mm_handles,
                mm_hashes=disaggregated_params.multimodal_hashes,
                **layout_kwargs))
            if not isinstance(multimodal_params, MultimodalParams):
                raise TypeError(
                    "build_disagg_prefill_multimodal_inputs must return "
                    "(prompt_token_ids, MultimodalParams)")
            mm_input = multimodal_params.multimodal_input
            uuids = inputs.get("multi_modal_uuids")
            local = prepared.multimodal_params if prepared is not None else None
            if (mm_input is not None and local is not None
                    and local.multimodal_input is not None):
                multimodal_params.multimodal_input = replace(
                    mm_input,
                    multimodal_uuids=local.multimodal_input.multimodal_uuids)
            elif mm_input is not None and isinstance(uuids, dict) and uuids:
                # The encoder supplies the digests. Local UUIDs label cache events.
                refs, _ = multimodal_params.get_item_layout()
                labels = {
                    (modality, i): uuid
                    for modality, values in uuids.items()
                    for i, uuid in enumerate(
                        values if isinstance(values, list) else [values])
                    if isinstance(uuid, str)
                }
                multimodal_params.multimodal_input = replace(
                    mm_input,
                    multimodal_uuids=[labels.get(ref) for ref in refs])
            prompt = inputs.get("prompt", None)
            # BaseWorker resolves embedding handles to local tensor views.
            multimodal_data = multimodal_params.multimodal_data
            if disaggregated_params.mrope_position_ids_handle is not None:
                if disaggregated_params.mrope_position_deltas_handle is None:
                    raise ValueError(
                        "mRoPE position IDs require position deltas")
                shape = disaggregated_params.mrope_position_ids_handle[
                    "tensor_size"]
                if tuple(shape) != (3, 1, len(prompt_token_ids)):
                    raise ValueError(
                        f"Encoder mRoPE shape {shape} does not match prefill prompt "
                        f"length {len(prompt_token_ids)}; preserve the encoder prompt layout"
                    )
                mrope_config = {}
                mrope_config[
                    "mrope_position_ids"] = disaggregated_params.mrope_position_ids_handle
                mrope_config[
                    "mrope_position_deltas"] = disaggregated_params.mrope_position_deltas_handle
                multimodal_data["mrope_config"] = mrope_config
            # Backfill multimodal_embed_mask_cumsum so downstream chunked-prefill
            # logic can slice the pre-computed embeddings correctly.
            maybe_compute_mm_embed_cumsum(
                prompt_token_ids, {"multimodal_data": multimodal_data},
                cast(BaseMultimodalInputProcessor, self.input_processor))
        # This condition is to ensure that this branch is not hit for models that expand
        # placeholder token IDs with MM data.
        elif ("prompt_token_ids" in inputs
              and (not has_mm_handoff or is_gen_only
                   or inputs["prompt_token_ids"] is not None)
              and inputs.get("multi_modal_data") is None
              and inputs.get("multi_modal_embeddings") is None):
            prompt_token_ids = inputs['prompt_token_ids']
            multimodal_data = {}
            # Restore the context reply at submission, also for preprocessed IDs.
            if (disaggregated_params is not None
                    and not _context_first_decode(disaggregated_params) and
                    disaggregated_params.mrope_position_ids_handle is not None):
                # ModelEngine assumes both are present when using mrope.
                if disaggregated_params.mrope_position_deltas_handle is None:
                    if not is_gen_only:
                        raise ValueError(
                            "mRoPE position IDs require position deltas")
                    raise RuntimeError(
                        "`mrope_position_ids_handle` and `mrope_position_deltas_handle` must both "
                        "be provided, or both `None`.")
                mrope_config = {}
                mrope_config[
                    "mrope_position_ids"] = disaggregated_params.mrope_position_ids_handle
                mrope_config[
                    "mrope_position_deltas"] = disaggregated_params.mrope_position_deltas_handle
                multimodal_data["mrope_config"] = mrope_config
            if multimodal_data:
                multimodal_params = MultimodalParams(
                    multimodal_data=multimodal_data)
        # This is the fast path for token IDs & MM data, as well as the slow path for text prompt and/or MM data,
        # for both encode or aggregated workers.
        elif "prompt" in inputs or ("prompt_token_ids" in inputs and
                                    (("multi_modal_data" in inputs
                                      or "multi_modal_embeddings" in inputs))):
            if 'multi_modal_data' in inputs:
                # Before the input processor: some (VILA) encode media themselves.
                if self.args.disable_mm_encoder and not is_gen_only:
                    counts = _mm_data_to_counts(inputs['multi_modal_data']
                                                or {})
                    if any(counts.get(key) for key in MEDIA_MODALITIES):
                        raise ValueError(
                            "This worker runs no multimodal encoder "
                            "(disable_mm_encoder=True). Send raw media to a "
                            "worker that encodes it.")
                input_processor_with_hash = create_input_processor_with_hash(
                    self.input_processor)
                with nvtx_range_debug(
                        "input_processor_with_hash"), _processor_option_errors(
                            inputs.get("mm_processor_kwargs")):
                    prompt_token_ids, extra_processed_inputs = input_processor_with_hash(
                        inputs, sampling_params)
            elif 'multi_modal_embeddings' in inputs:
                mm_embedding_info = inputs['multi_modal_embeddings']
                prompt_token_ids, extra_processed_inputs = cast(
                    BaseMultimodalInputProcessor,
                    self.input_processor).attach_multimodal_embeddings(
                        inputs, mm_embedding_info, sampling_params)
                maybe_compute_mm_embed_cumsum(
                    prompt_token_ids, extra_processed_inputs,
                    cast(BaseMultimodalInputProcessor, self.input_processor))
            else:
                with nvtx_range_debug(
                        "input_processor"), _processor_option_errors(
                            inputs.get("mm_processor_kwargs")):
                    prompt_token_ids, extra_processed_inputs = self.input_processor(
                        inputs, sampling_params)
            prompt = inputs.get(
                "prompt")  # This is the text prompt, if present.
            if extra_processed_inputs is not None:
                # Create unified MultimodalParams.
                multimodal_params = MultimodalParams(
                    multimodal_input=extra_processed_inputs.get(
                        'multimodal_input'),
                    multimodal_data=extra_processed_inputs.get(
                        'multimodal_data'),
                )
                # Only pass it if it has content
                if not multimodal_params.has_content():
                    multimodal_params = None
                else:
                    export_handles = True
        else:
            raise TypeError(
                f"The inputs must be type str or list of int, but got {type(inputs)}"
            )

        if (not is_gen_only and disaggregated_params is not None
                and disaggregated_params.multimodal_input_layout is not None):
            layout = disaggregated_params.multimodal_input_layout
            mm_input = multimodal_params.multimodal_input if multimodal_params else None
            starts, sizes = (layout.multimodal_run_positions,
                             layout.multimodal_run_lengths)
            if starts is None and sizes is None:
                # Without runs, each item span is one run.
                starts, sizes = (layout.multimodal_positions,
                                 layout.multimodal_lengths)
            _validate_multimodal_run_order(
                layout.multimodal_positions,
                layout.multimodal_item_run_cu_offsets, starts, sizes,
                len(layout.prompt_token_ids))
            typed_layout = None
            if (mm_input is not None and layout.item_types is not None
                    and prepared is not None):
                assert hasattr(self.input_processor,
                               "get_disagg_prefill_inputs")
                assert multimodal_params is not None
                typed_layout = self.input_processor.get_disagg_prefill_inputs(
                    prompt_token_ids, multimodal_params)
            # A prepared prompt is compared as supplied: the prefill builder
            # returns the layout's own IDs. A built-in list compares as it is;
            # checking and copying each token would cost milliseconds on a
            # long prompt.
            ids = (inputs["prompt_token_ids"]
                   if prepared is not None else prompt_token_ids)
            if type(ids) is not list:
                ids = self._normalize_token_ids(ids, "prompt_token_ids")
            if (ids != layout.prompt_token_ids or
                (typed_layout is not None
                 and _conflicting_mm_field(typed_layout, layout, vars(layout)))
                    or (mm_input is not None
                        and _conflicting_mm_field(mm_input, layout))):
                raise ValueError(
                    "Multimodal handoff differs from the processed prompt or item runs"
                )

        if export_handles:
            assert multimodal_params is not None
            # Convert to shared tensor handle to reduce IPC overhead
            multimodal_params.to_handle("multimodal_data")
            owns_exports = True

        if prepared is not None:
            if (prepared.multimodal_params is not None
                    and prepared.multimodal_params is not multimodal_params):
                _release_unused_exports(
                    prepared.multimodal_params._detach_handles(),
                    _handoff_exports(disaggregated_params))
            encoder_ids = prepared.encoder_input_token_ids
            if encoder_ids is not None:
                encoder_ids = self._normalize_token_ids(
                    encoder_ids, "inputs.encoder_input_token_ids")
                if self._is_encoder_decoder_model():
                    prompt_token_ids = self._get_decoder_prompt_token_ids(
                        sampling_params)
            return prompt_token_ids, prompt, multimodal_params, encoder_ids

        normalized_encoder_input_token_ids = None
        if self._is_encoder_decoder_model():
            if _multimodal_params_have_encoder_features(multimodal_params):
                # Audio encoder-decoder models (e.g. Whisper): the encoder reads
                # the feature tensor from multimodal data and the processor's
                # token ids are already the decoder prompt — leave both as-is.
                pass
            elif getattr(self.input_processor, "requires_encoder_features",
                         False):
                # Feature-driven encoder but no features: reject now, before the
                # request reaches the encoder step where feeding tokens as
                # encoder input would fail the whole co-scheduled batch.
                if owns_exports:
                    multimodal_params.release_handles()
                raise ValueError(
                    "This encoder-decoder model takes its encoder input from "
                    "multi_modal_data (e.g. audio), not from prompt tokens; "
                    "token-only prompts are not supported.")
            else:
                # Text encoder-decoder models (BART/T5): the tokenized prompt
                # feeds the encoder; the decoder starts from its start token
                # plus any forced decoder prefix (e.g. BART forced BOS).
                normalized_encoder_input_token_ids = prompt_token_ids
                try:
                    prompt_token_ids = self._get_decoder_prompt_token_ids(
                        sampling_params)
                except BaseException:
                    if owns_exports:
                        multimodal_params.release_handles()
                    raise

        return (prompt_token_ids, prompt, multimodal_params,
                normalized_encoder_input_token_ids)

    @set_api_status("prototype")
    def preprocess(
        self,
        inputs: GenerationInputs,
        sampling_params: Optional[SamplingParams] = None,
        disaggregated_params: Optional[DisaggregatedParams] = None,
    ) -> PreprocessedInputs:
        """Preprocess raw prompts into token IDs, multimodal parameters and prompt embeddings.

        For generation-only requests, pass the same ``disaggregated_params`` to
        this method and :meth:`generate_async`, as ``trtllm-serve`` and OpenEngine do.
        Without these parameters, generation treats state prepared from an
        empty media map as local input. This state can contain text positions
        even when prefill used image positions.

        Args:
            inputs (tensorrt_llm.inputs.data.GenerationInputs): The prompt text, token ids or prompt embeddings; it must be single prompt.
            sampling_params (tensorrt_llm.sampling_params.SamplingParams, optional): The sampling params for the generation. Defaults to None.
                A default one will be used if not provided.
            disaggregated_params (tensorrt_llm.disaggregated_params.DisaggregatedParams, optional): Disaggregated parameters. Defaults to None.

        Returns:
            tensorrt_llm.llmapi.llm.PreprocessedInputs: A preprocessed-inputs object that can be
                passed directly to :meth:`generate_async` as `inputs`.

        Note:
            If this call raises, the multimodal exports carried by
            ``disaggregated_params`` are released; do not resubmit or release them.
        """
        multimodal_params = None
        try:
            sampling_params = self._prepare_sampling_params(sampling_params)
            if (isinstance(inputs, PreprocessedInputs)
                    and inputs.multimodal_params is None
                    and not _has_mm_handoff(disaggregated_params)):
                # Only generate_async accepts prepared text prompts.
                prompt_inputs(inputs)
            inputs = _normalize_decode_inputs(inputs, disaggregated_params)
            prompt_embeds = None
            submitted_ids: Tuple[int, ...] = ()
            if _carries_prompt_embeds(inputs):
                inputs, prompt_embeds = self._split_prompt_embeds(inputs)
                # Rows index these ids; a processor may edit the list in place.
                submitted_ids = tuple(inputs["prompt_token_ids"])
            (prompt_token_ids, _prompt, multimodal_params,
             encoder_input_token_ids) = self._preprocess(
                 inputs,
                 sampling_params,
                 disaggregated_params,
             )
            if prompt_embeds is not None:
                prompt_embeds = _place_prompt_embeds(prompt_embeds,
                                                     submitted_ids,
                                                     prompt_token_ids,
                                                     multimodal_params,
                                                     disaggregated_params)
        except BaseException:
            _release_unsubmitted_exports(multimodal_params,
                                         disaggregated_params)
            raise

        return PreprocessedInputs(
            prompt_token_ids=prompt_token_ids,
            multimodal_params=multimodal_params,
            encoder_input_token_ids=encoder_input_token_ids,
            prompt_embeds=prompt_embeds,
        )

    @set_api_status("prototype")
    def encode(
        self,
        inputs: Union[PromptInputs, Sequence[PromptInputs]],
        add_special_tokens: bool = True,
        batch_indexed_model_output: bool = True,
        copy_logits_to_host: bool = True,
        return_raw_logits: bool = False,
        **model_kwargs: Any,
    ) -> Union[EncoderOutput, List[EncoderOutput], torch.Tensor]:
        """Encode inputs using an encoder-only model (PyTorch backend only).

        Only available when encode_only=True is set in the LLM constructor.

        Args:
            inputs (tensorrt_llm.inputs.data.PromptInputs, Sequence[tensorrt_llm.inputs.data.PromptInputs]): The prompt text or token ids.
                It can be a single prompt or batched prompts.
            add_special_tokens (bool): Whether to add special tokens (e.g., [CLS]/[SEP]) during tokenization. Defaults to True.
            batch_indexed_model_output (bool): If specified, assume batched model output indexed by request index, as opposed to token index. Defaults to True.
            copy_logits_to_host (bool): If set, copy logits from device to host. Otherwise, return a view into the on-device logits tensor. Defaults to True.
            return_raw_logits (bool): Whether to return the raw CPU logits tensor for the whole input batch. Defaults to False.
            model_kwargs (Any): Model-specific inputs passed through to the model's forward(). Examples:
                token_type_ids (BERT), inputs_embeds (reward models). Pass tensors where they already live (host or device).
                With encoder CUDA graphs enabled, every tensor kwarg must be declared in
                `cuda_graph_config.extra_model_inputs`: an undeclared tensor raises, and a non-tensor
                value runs that call eagerly.

        Returns:
            Union[tensorrt_llm.llmapi.llm.EncoderOutput, List[tensorrt_llm.llmapi.llm.EncoderOutput], torch.Tensor]:
            If return_raw_logits=True, returns the raw CPU logits tensor for the
            whole input batch. Otherwise, returns one EncoderOutput for a single
            input, or a list of EncoderOutput objects for batched inputs.

        Raises:
            RuntimeError: If encode_only mode is not enabled.
        """
        if not self._encode_only:
            raise RuntimeError("encode() requires encode_only=True. "
                               "Set encode_only=True in the LLM() constructor.")
        if self._encoder_executor is None:
            raise RuntimeError(
                "LLM is shut down or not initialized. Please recreate the LLM object."
            )

        unbatched = not isinstance(inputs, list)
        if not unbatched:
            if isinstance(inputs[0], int):
                unbatched = True
        if unbatched:
            inputs = [inputs]

        executor = self._encoder_executor
        max_seq_len = executor.max_seq_len
        max_num_tokens = executor.max_num_tokens
        max_batch_size = executor.max_batch_size

        if len(inputs) > max_batch_size:
            raise ValueError(
                f"Batch size ({len(inputs)}) exceeds max_batch_size "
                f"({max_batch_size}). Split inputs into smaller batches.")

        # Tokenize each input (reuses existing input_processor)
        token_ids_list = []
        sequence_lengths = []
        prompts = []
        sampling_params = SamplingParams(add_special_tokens=add_special_tokens)
        batch_multi_item_part_lens = []
        for inp in inputs:
            inp = prompt_inputs(inp)
            if _carries_prompt_embeds(inp):
                raise ValueError("prompt_embeds is not supported by encode().")
            if "prompt_token_ids" in inp:
                inp_tok = cast(TokensPrompt, inp)
                multi_item_part_lens = inp_tok.get("multi_item_part_lens")
                prompt_token_ids = inp_tok["prompt_token_ids"]
                if multi_item_part_lens is not None:
                    # validate lengths
                    if len(multi_item_part_lens) < 2:
                        raise ValueError(
                            "\"multi_item_part_lens\" must have at least two elements"
                        )
                    if sum(multi_item_part_lens) + len(
                            multi_item_part_lens) != len(prompt_token_ids):
                        raise ValueError(
                            "\"multi_item_part_lens\" inconsistent with prompt length"
                        )
                    batch_multi_item_part_lens.append(multi_item_part_lens)
                token_ids_list.append(prompt_token_ids)
                sequence_lengths.append(len(prompt_token_ids))
                prompts.append(None)
            elif "prompt" in inp:
                token_ids, _ = self.input_processor(inp, sampling_params)
                token_ids_list.append(token_ids)
                sequence_lengths.append(len(token_ids))
                prompts.append(inp["prompt"])
            else:
                raise TypeError(f"Unsupported input type: {type(inp)}")

        # Validate inputs against model capacity
        if sum(sequence_lengths) > max_num_tokens:
            raise ValueError(
                f"Total tokens ({sum(sequence_lengths)}) across the batch exceeds "
                f"max_num_tokens ({max_num_tokens}). Reduce batch size or "
                f"sequence lengths.")

        if max(sequence_lengths) > max_seq_len:
            raise ValueError(
                f"Max sequence length ({max(sequence_lengths)}) exceeds "
                f"max_seq_len ({max_seq_len}). Truncate the input or increase "
                f"max_seq_len.")

        flat_token_ids = [tid for tids in token_ids_list for tid in tids]

        # Build inputs dict — common + model-specific kwargs.
        # Filter keys that are supplied by EncoderRunner itself to avoid
        # "multiple values for keyword argument" errors.
        filtered_kwargs = {
            k: v
            for k, v in model_kwargs.items()
            if k not in ENCODER_RUNNER_MANAGED_INPUTS
        }

        forward_inputs = {
            'input_ids': flat_token_ids,
            'seq_lens': sequence_lengths,
            **filtered_kwargs,
        }

        forward_kwargs = {
            "gather_context_logits": not batch_indexed_model_output,
        }
        if batch_multi_item_part_lens:
            if len(batch_multi_item_part_lens) != len(inputs):
                raise ValueError(
                    "\"multi_item_part_lens\" must either be provided for all prompts or for none"
                )
            forward_inputs["multi_item_part_lens"] = batch_multi_item_part_lens

        # Single forward pass
        outputs = self._encoder_executor.batch_forward(forward_inputs,
                                                       **forward_kwargs)

        # Package as EncoderOutput.
        logits = outputs['logits']
        if copy_logits_to_host:
            logits = logits.cpu()
        if return_raw_logits:
            return logits
        results = []
        if batch_indexed_model_output:
            # NOTE: logits[i] assumes batch-indexed output (e.g., BERT classification
            # returns [batch_size, num_classes]). Per-token models that return packed
            # [total_tokens, hidden_size] use cumulative-sum slicing instead (cf. else).
            for i in range(len(token_ids_list)):
                results.append(
                    EncoderOutput(
                        logits=(logits[i] if len(token_ids_list) > 1
                                or logits.dim() > 1 else logits),
                        prompt_token_ids=token_ids_list[i],
                        prompt=prompts[i],
                    ))
        else:
            start_idx = 0
            for i, seq_len in enumerate(sequence_lengths):
                end_idx = start_idx + seq_len
                results.append(
                    EncoderOutput(
                        logits=logits[start_idx:end_idx],
                        prompt_token_ids=token_ids_list[i],
                        prompt=prompts[i],
                    ))
                start_idx = end_idx

        return results[0] if unbatched else results

    @set_api_status("beta")
    def get_stats(self, timeout: Optional[float] = 2) -> List[dict]:
        """Get iteration statistics from the runtime.
        To collect statistics, call this function after prompts have been submitted with LLM().generate().

        Args:
            timeout (float, optional): Max wait time in seconds when retrieving stats from queue. Defaults to 2.

        Returns:
            List[dict]: A list of runtime stats as dicts.
                e.g., [{"cpuMemUsage": ..., "iter": 0, ...}, {"cpuMemUsage": ..., "iter": 1, ...}]
        """
        if self._encode_only:
            raise RuntimeError(
                "get_stats() is not available when encode_only=True. "
                "Use llm.encode() for encoder-only models.")
        return self._executor.get_stats(timeout=timeout)

    @set_api_status("beta")
    def get_kv_cache_capacity(self) -> dict:
        """Get the runtime's static primary/GPU KV cache capacity.

        Raises:
            RuntimeError: If called when ``encode_only=True``.

        Returns:
            dict: KV cache capacity. The returned capacity covers the primary
                GPU KV cache pool only; CPU/host offload capacity is not
                included.
                e.g., {"maxNumBlocks": ..., "tokensPerBlock": ..., "maxNumTokens": ...}
        """
        if self._encode_only:
            raise RuntimeError(
                "get_kv_cache_capacity() is not available when "
                "encode_only=True. Use llm.encode() for encoder-only models.")
        return self._executor.get_kv_cache_capacity()

    @set_api_status("beta")
    def get_stats_async(self, timeout: Optional[float] = 2) -> IterationResult:
        """Get iteration statistics from the runtime.
        To collect statistics, you can call this function in an async coroutine or the /metrics endpoint (if you're using trtllm-serve)
        after prompts have been submitted.

        Args:
            timeout (float, optional): Max wait time in seconds when retrieving stats from queue. Defaults to 2.

        Returns:
            tensorrt_llm.llmapi.engine_client.result.IterationResult: An async iterable object containing runtime stats.
        """
        if self._encode_only:
            raise RuntimeError(
                "get_stats_async() is not available when encode_only=True. "
                "Use llm.encode() for encoder-only models.")
        return self._executor.aget_stats(timeout=timeout)

    @set_api_status("beta")
    def get_kv_cache_events(self, timeout: Optional[float] = 2) -> List[dict]:
        """Get iteration KV events from the runtime.

        KV events are used to track changes and operations within the KV Cache. Types of events:
            - KVCacheCreatedData: Indicates the creation of cache blocks.
            - KVCacheStoredData: Represents a sequence of stored blocks.
            - KVCacheRemovedData: Contains the hashes of blocks that are being removed from the cache.
            - KVCacheUpdatedData: Captures updates to existing cache blocks.

        To enable KV events:
            - set `event_buffer_max_size` to a positive integer in the `KvCacheConfig`.
            - set `enable_block_reuse` to True in the `KvCacheConfig`.

        Args:
            timeout (float, optional): Max wait time in seconds when retrieving events from queue. Defaults to 2.

        Returns:
            List[dict]: A list of runtime events as dict.
        """
        if self._encode_only:
            raise RuntimeError("get_kv_cache_events() is not available when "
                               "encode_only=True.")
        return self._executor.get_kv_events(timeout=timeout)

    @set_api_status("beta")
    def get_kv_cache_events_async(self,
                                  timeout: Optional[float] = 2
                                  ) -> IterationResult:
        """Get iteration KV events from the runtime.

        KV events are used to track changes and operations within the KV Cache. Types of events:
            - KVCacheCreatedData: Indicates the creation of cache blocks.
            - KVCacheStoredData: Represents a sequence of stored blocks.
            - KVCacheRemovedData: Contains the hashes of blocks that are being removed from the cache.
            - KVCacheUpdatedData: Captures updates to existing cache blocks.

        To enable KV events:
            - set `event_buffer_max_size` to a positive integer in the `KvCacheConfig`.
            - set `enable_block_reuse` to True in the `KvCacheConfig`.

        Args:
            timeout (float, optional): Max wait time in seconds when retrieving events from queue. Defaults to 2.

        Returns:
            tensorrt_llm.llmapi.engine_client.result.IterationResult: An async iterable object containing runtime events.
        """
        if self._encode_only:
            raise RuntimeError(
                "get_kv_cache_events_async() is not available when "
                "encode_only=True.")
        return self._executor.aget_kv_events(timeout=timeout)

    def _process_env_overrides(self,
                               env_overrides: Optional[dict[str, str]]) -> None:
        if env_overrides is None:
            return
        logger.info("Processing LLM API environment variable overrides")
        # TODO: If an env var is cached at import-time in code, overriding os.environ will
        # unfortunately not update wherever the var is used.
        # This is a known issue and only way to fix it is at every such usage to access it
        # from os.environ on-demand.
        for key, value in env_overrides.items():
            str_value = str(value)
            if key in os.environ:
                old_value = os.environ[key]
                os.environ[key] = str_value
                logger.info(f"Overriding {key}: '{old_value}' -> '{str_value}'")
            else:
                os.environ[key] = str_value
                logger.info(f"Setting {key}='{str_value}'")

    def _apply_generation_config_sampling_defaults(
            self, sampling_params: SamplingParams) -> None:
        if (self.args.backend == "pytorch"
                and self.args.generation_config == "auto"):
            sampling_params._apply_generation_config_defaults(
                self._generation_config_explicit_values)

    def _prepare_sampling_params(
            self,
            sampling_params: Optional[SamplingParams] = None) -> SamplingParams:
        if sampling_params is None:
            sampling_params = SamplingParams()
        if isinstance(sampling_params, SamplingParams):
            # An earlier result may still need its model's stop tokens for
            # detokenization. Refresh defaults on a copy when reusing parameters.
            if sampling_params._model_eos is not None:
                sampling_params = copy.copy(sampling_params)
            self._apply_generation_config_sampling_defaults(sampling_params)
            use_model_eos = sampling_params._uses_model_eos
            if not use_model_eos:
                # An override on a reused request also replaces its old extra EOS.
                sampling_params._reset_model_eos()
            if sampling_params.end_id is None or (use_model_eos and
                                                  self.tokenizer is not None):
                if self.tokenizer is None:
                    raise ValueError(
                        "tokenizer is required to reset end_id if it is None, or you can explicitly specify the end_id for sampling_params"
                    )
                sampling_params._setup(self.tokenizer,
                                       self._config_eos_token_id,
                                       self._generation_config)
            elif (sampling_params.stop is not None
                  or sampling_params.bad is not None):
                # An explicit end_id skips the end_id/pad_id/EOS defaults of
                # _setup, but the stop and bad strings still have to be
                # tokenized before the request is built.
                # A bare string needs the tokenizer even when it is empty;
                # an empty list does not.
                if self.tokenizer is None and any(
                        isinstance(words, str) or words
                        for words in (sampling_params.stop,
                                      sampling_params.bad)):
                    raise ValueError(
                        "tokenizer is required to tokenize the stop and bad strings of sampling_params"
                    )
                sampling_params._setup_word_ids(self.tokenizer)
            self._configure_bart_decoder_prefix(sampling_params)
            self._apply_whisper_token_suppression(sampling_params)
            add_thinking_budget_logits_processor(
                sampling_params,
                reasoning_parser=self.args.reasoning_parser,
                tokenizer=self.tokenizer,
            )
        else:
            raise TypeError(
                f"The sampling_params must be type SamplingParams or None, but got {type(sampling_params)}"
            )

        if sampling_params._stream_interval is None:
            sampling_params._stream_interval = getattr(self.args,
                                                       "stream_interval", 1)
        if not sampling_params.return_perf_metrics and self.args.return_perf_metrics:
            sampling_params.return_perf_metrics = True
            sampling_params._return_perf_metrics_from_llm_args = True
        return sampling_params

    def _get_decoder_prompt_token_ids(
            self, sampling_params: SamplingParams) -> List[int]:
        return [
            self._get_decoder_start_token_id(),
            *sampling_params._decoder_output_token_prefix,
        ]

    def _configure_bart_decoder_prefix(self,
                                       sampling_params: SamplingParams) -> None:
        sampling_params._decoder_output_token_prefix = ()

        if self.args.backend != "pytorch":
            return
        if getattr(self._hf_model_config, "model_type",
                   None) not in ("bart", "mbart"):
            return
        if self._generation_config is None:
            return

        forced_bos_token_id = getattr(self._generation_config,
                                      "forced_bos_token_id", None)
        if forced_bos_token_id is None:
            return

        if (sampling_params.max_tokens is not None
                and sampling_params.max_tokens <= 1):
            raise ValueError(
                "BART requires max_tokens >= 2 because its forced BOS token "
                "counts against the output token limit.")

        sampling_params._decoder_output_token_prefix = (forced_bos_token_id, )

    def _apply_whisper_token_suppression(
            self, sampling_params: SamplingParams) -> None:
        if self.args.backend != "pytorch":
            return
        if getattr(self._hf_model_config, "model_type", None) != "whisper":
            return
        if self._generation_config is None:
            return

        suppress_token_ids = getattr(self._generation_config, "suppress_tokens",
                                     None) or []
        begin_suppress_token_ids = getattr(self._generation_config,
                                           "begin_suppress_tokens", None) or []
        if not suppress_token_ids and not begin_suppress_token_ids:
            return

        existing = sampling_params.logits_processor
        if _contains_whisper_suppress_tokens_logits_processor(existing):
            return

        processor = _WhisperSuppressTokensLogitsProcessor(
            suppress_token_ids=suppress_token_ids,
            begin_suppress_token_ids=begin_suppress_token_ids)
        if existing is None:
            sampling_params.logits_processor = processor
        elif isinstance(existing, (list, tuple)):
            sampling_params.logits_processor = [*existing, processor]
        else:
            sampling_params.logits_processor = [existing, processor]

    def _check_one_model_speculative_sampling(
            self, sampling_params: SamplingParams) -> None:
        """Reject one-model-speculative-unsupported sampling before submission.

        SpecSampler.validate_request rejects these too, but it runs on the
        executor's admission path -- after the OpenAI frontend has answered 200
        and opened the response stream. The client then sees a broken stream
        instead of a status code, which it cannot tell apart from a network
        fault. Raising here, while generate_async is still synchronous, gets the
        request a structured 4xx with the same message.
        """
        spec_dec_mode = getattr(self.args.speculative_config, "spec_dec_mode",
                                None)
        # use_one_engine() is exactly the set of modes get_spec_decoder hands to
        # SpecSampler; the drafter-based modes keep TorchSampler, which
        # implements all of these.
        if spec_dec_mode is None or not spec_dec_mode.use_one_engine():
            return
        # The module rather than the symbol: the fully-qualified import runs to
        # 94 columns here, which isort (line_length 80) wraps with a backslash
        # and ruff (line-length 100) then reports as I001. Importing the module
        # is short enough that both leave it alone.
        from .._torch.speculative import spec_sampler_base

        executor = getattr(self, "_executor", None)
        wire_mode = getattr(executor, "_serve_engine_wire_mode", "off")
        if wire_mode == "strict":
            budget, callbacks = split_thinking_budget_processor(
                sampling_params.logits_processor)
            if budget is not None and not callbacks:
                # The proxy enforces the budget on the generated tokens and
                # requests simple generation logprobs when ranking best_of > n.
                sampling_params = copy.copy(sampling_params)
                sampling_params.logits_processor = None
                candidates = sampling_params.best_of or 1
                budget_limit = budget.thinking_token_budget
                if (isinstance(budget_limit, int)
                        and not isinstance(budget_limit, bool)
                        and budget_limit >= 0 and candidates > sampling_params.n
                        and sampling_params.logprobs is None):
                    sampling_params.logprobs = 0
                    sampling_params.logprobs_simple_format = True

        mode = getattr(self.args.speculative_config, "advanced_sampling_mode",
                       None)
        reason = spec_sampler_base.one_model_sampling_rejection_reason(
            sampling_params,
            fused_sampling=bool(mode is not None and mode.is_fused),
            logit_edits_unsupported=spec_sampler_base.
            logit_edits_unsupported_reason(self.args.speculative_config),
            target_logprobs_unsupported=spec_sampler_base.
            target_logprobs_unsupported_reason(self.args.speculative_config))
        if reason is None and sampling_params._begin_suppress_token_ids:
            reason = spec_sampler_base.UNSUPPORTED_LOGITS_POST_PROCESSOR_MSG
        if reason is not None:
            raise RequestRejectedError(reason)

    def _check_arguments(self, prompt_len: int, sampling_params: SamplingParams,
                         is_gen_only: bool) -> None:
        if self._is_remote_engine_frontend:
            # The frontend's own limits describe no engine; the gRPC proxy
            # validates each request against the engine's capabilities.
            return

        # Check prompt length against max_num_tokens to filter illegal requests.
        # Skip check for gen-only requests.
        if not self.args.enable_chunked_prefill and not is_gen_only:
            max_num_tokens = self.args.max_num_tokens
            parallel = self.args.parallel_config
            cp_size = parallel.cp_size
            if (cp_size > 1 and parallel.cp_config is not None
                    and parallel.cp_config.cp_type == CpType.ULYSSES):
                cp_size = 1
            if max_num_tokens and prompt_len > max_num_tokens * cp_size:
                raise RequestRejectedError(
                    f"The prompt length ({prompt_len / cp_size}) should not exceed "
                    f"max_num_tokens ({max_num_tokens})")
        self._check_one_model_speculative_sampling(sampling_params)

        if sampling_params.return_routed_experts and not (
                self.args.backend == "pytorch"
                and getattr(self.args, "enable_return_routed_experts", False)):
            raise ValueError(
                "`sampling_params.return_routed_experts=True` requires "
                "`LLM(enable_return_routed_experts=True)` on the PyTorch backend "
                "(Router Replay): routes are not captured otherwise.")

    def _build_model(self):
        model_loader = CachedModelLoader(
            self.args,
            mpi_session=self.mpi_session,
            is_attached_frontend=self._is_attached_frontend,
            metadata_only_download=self._is_remote_engine_frontend)
        self._hf_model_dir = model_loader()

    def _try_load_tokenizer(self) -> Optional[TokenizerBase]:
        if self.args.skip_tokenizer_init:
            return None

        if self.args.tokenizer is not None:
            assert isinstance(self.args.tokenizer, TokenizerBase)
            return self.args.tokenizer

        model_source = self._hf_model_dir if (
            self._is_remote_engine_frontend
            and self._hf_model_dir is not None) else self.args.model
        # TODO smor- need to refine what is the desired behavior if lora is enabled
        # in terms of the tokenizer initialization process
        if (hasattr(self.args, "backend") and self.args.backend == "pytorch"
                and self.args.lora_config is not None):
            num_lora_dirs = len(self.args.lora_config.lora_dir)
            if num_lora_dirs == 1:
                tokenizer_path = self.args.lora_config.lora_dir[0]
                try:
                    tokenizer = ModelLoader.load_hf_tokenizer(
                        tokenizer_path,
                        trust_remote_code=self.args.trust_remote_code,
                        use_fast=self.args.tokenizer_mode != 'slow')
                    if tokenizer is None:
                        tokenizer_path = model_source
                    else:
                        return tokenizer
                except Exception:
                    tokenizer_path = model_source
            else:
                tokenizer_path = model_source
        else:
            tokenizer_path = model_source
        return ModelLoader.load_hf_tokenizer(
            tokenizer_path,
            trust_remote_code=self.args.trust_remote_code,
            use_fast=self.args.tokenizer_mode != 'slow')

    @property
    def tokenizer(self) -> Optional[TokenizerBase]:
        if hasattr(self, "input_processor"):
            if hasattr(self.input_processor, "tokenizer"):
                return self.input_processor.tokenizer
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, tokenizer: TokenizerBase):
        self._tokenizer = tokenizer

    def _try_load_generation_config(
            self) -> Optional[transformers.GenerationConfig]:
        model_source = self._hf_model_dir if (
            self._is_remote_engine_frontend
            and self._hf_model_dir is not None) else self.args.model
        return ModelLoader.load_hf_generation_config(model_source)

    def _try_load_generation_config_explicit_values(self) -> dict[str, Any]:
        if self.args.backend != "pytorch" or self.args.generation_config != "auto":
            return {}
        model_dir = self._hf_model_dir or self.args.model
        return ModelLoader.load_hf_generation_config_dict(model_dir)

    def _try_load_hf_model_config(
            self) -> Optional[transformers.PretrainedConfig]:
        model_source = self._hf_model_dir if (
            self._is_remote_engine_frontend
            and self._hf_model_dir is not None) else self.args.model
        kwargs = {}
        # Native Mistral families with their own PretrainedConfig keep their
        # config in params.json rather than config.json; every other checkpoint
        # keeps the HF config lookup.
        checkpoint_format = getattr(self.args, "checkpoint_format", None)
        if checkpoint_format in (CheckpointFormat.MISTRAL,
                                 CheckpointFormat.MISTRAL_LARGE_3):
            from .._torch.models.checkpoints.mistral.config_loader import \
                is_mistral_native_config_checkpoint
            if is_mistral_native_config_checkpoint(model_source):
                kwargs["checkpoint_format"] = checkpoint_format
        return ModelLoader.load_hf_model_config(
            model_source,
            trust_remote_code=self.args.trust_remote_code,
            **kwargs)

    @set_api_status("prototype")
    def start_profile(self,
                      output_dir: Optional[str] = None,
                      num_steps: Optional[int] = None,
                      start_step: int = 0,
                      activities: Optional[List[str]] = None,
                      *,
                      with_stack: bool = False,
                      record_shapes: bool = True,
                      profile_memory: bool = False,
                      profile_prefix: Optional[str] = None) -> None:
        """Start iteration-scoped profiling of the backend engine.

        Mirrors the ``TLLM_PROFILE_START_STOP`` / ``TLLM_TORCH_PROFILE_TRACE``
        environment-variable behaviour but can be triggered at runtime (for
        example via the ``trtllm-serve`` ``/start_profile`` HTTP endpoint).

        Args:
            output_dir (str, optional): Directory where chrome traces
                are written on every rank (also accepts ``os.PathLike`` at
                runtime). If ``None``, falls back to the
                ``TLLM_TORCH_PROFILER_DIR`` environment variable and finally
                to a temporary directory created by rank 0 (peers reuse it
                when accessible and safe, or fall back to a local temporary
                directory). For a multi-node job, pass a shared directory
                visible to all ranks.
            num_steps (int, optional): Number of engine iterations to
                capture. When set, the engine stops the window automatically
                and ``stop_profile`` does not need to be called. When
                ``None``, profiling runs until ``stop_profile`` is called.
                Defaults to None.
            start_step (int): Iterations to skip before profiling. Defaults to 0.
            activities (List[str], optional): Case-insensitive activity names
                from CPU, GPU (alias CUDA), XPU, MEM, and CUDA_PROFILER.
                Defaults to CPU and GPU. Mixed XPU/non-XPU rank groups are
                unsupported. MEM enables memory profiling and selects CPU and
                GPU if no torch activity is specified. CUDA_PROFILER by itself
                uses only CUDA profiler start and stop markers for capture
                tools such as Nsight Systems.
            with_stack (bool): Record source stack traces. Defaults to False.
            record_shapes (bool): Record operator input shapes. Defaults to True.
            profile_memory (bool): Track tensor memory allocations. Defaults to False.
                Requires a torch activity or MEM.
            profile_prefix (str, optional): Prefix for each trace filename.
                Must be non-empty and contain no path separators, ``..``, or NUL bytes.
                The trace basename must fit within 240 UTF-8 bytes and the
                target filesystem's ``NAME_MAX``.
        """
        if not hasattr(self, "_executor") or self._executor is None:
            raise RuntimeError(
                "LLM executor is not initialized; cannot start profiling.")
        return self._executor.start_profile(output_dir=output_dir,
                                            num_steps=num_steps,
                                            start_step=start_step,
                                            activities=activities,
                                            with_stack=with_stack,
                                            record_shapes=record_shapes,
                                            profile_memory=profile_memory,
                                            profile_prefix=profile_prefix)

    @set_api_status("prototype")
    def stop_profile(self) -> None:
        """Cancel a scheduled profile or stop an active profile and flush its traces.

        For runtime windows, waits for all ranks to finish flushing and raises
        on timeout or export failure. For environment-var driven windows
        (``TLLM_PROFILE_START_STOP``), broadcasts the stop to all ranks and
        waits for rank 0's local window to finish (peer env windows stop at the
        same iteration without being awaited).
        """
        if not hasattr(self, "_executor") or self._executor is None:
            raise RuntimeError(
                "LLM executor is not initialized; cannot stop profiling.")
        return self._executor.stop_profile()

    @set_api_status("beta")
    def shutdown(self) -> None:
        try:
            self._shutdown_resources()
        finally:
            self._record_usage_shutdown()

    def _shutdown_resources(self) -> None:
        """Release executors and any LLM-owned MPI session."""
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.shutdown()
            if getattr(executor, "shutdown_complete", True) is not False:
                if getattr(self, "_executor", None) is executor:
                    self._executor = None

        encoder_executor = getattr(self, "_encoder_executor", None)
        if encoder_executor is not None:
            encoder_executor.shutdown()
            if getattr(encoder_executor, "shutdown_complete",
                       True) is not False:
                if getattr(self, "_encoder_executor", None) is encoder_executor:
                    self._encoder_executor = None

        if (getattr(self, "_executor", None) is None
                and getattr(self, "_encoder_executor", None) is None
                and getattr(self, "_owns_mpi_session", True)):
            mpi_session = getattr(self, "mpi_session", None)
            if mpi_session is not None:
                mpi_session.shutdown()
                if getattr(self, "mpi_session", None) is mpi_session:
                    self.mpi_session = None

    def _record_usage_shutdown(self) -> None:
        """Update the process counter at most once for this LLM object."""
        lifecycle_lock = getattr(self, "_usage_lifecycle_lock", None)
        if lifecycle_lock is None:
            return
        with lifecycle_lock:
            if not getattr(self, "_usage_lifecycle_active", False):
                return
            self._usage_lifecycle_active = False

        try:
            import tensorrt_llm.usage as _usage

            _usage.record_llm_shutdown()
        except Exception as exc:
            logger.debug(f"Usage telemetry shutdown tracking failed: {exc}")

    @set_api_status("prototype")
    def check_health(self) -> bool:
        """Check whether the LLM can serve requests.

        For ``encode_only=True`` the LLM is healthy while its encoder executor
        exists. Otherwise this delegates to the generation executor's
        ``check_health()``, which drains queued background errors (a fatal one
        is recorded, see ``fatal_error``, and starts executor shutdown) and,
        for the multi-process proxy, polls worker liveness. Without a
        generation executor (never built, or after ``shutdown()``) the LLM is
        unhealthy.

        Returns:
            bool: True if the LLM is healthy, False otherwise.
        """
        if self._encode_only:
            encoder_executor = getattr(self, "_encoder_executor", None)
            if encoder_executor is None:
                return False
            return (getattr(encoder_executor, "doing_shutdown", False)
                    is not True)
        executor = getattr(self, "_executor", None)
        if executor is not None:
            return executor.check_health()

        return False

    # Kept for one release for out-of-tree callers that look this name up
    # (ai-dynamo components/src/dynamo/trtllm/engine.py); use check_health().
    _check_health = check_health

    @property
    @set_api_status("prototype")
    def fatal_error(self) -> Optional[BaseException]:
        """The unrecoverable engine error the executor recorded, if any.

        None when no fatal error was recorded or the LLM has no generation
        executor (``encode_only=True``, or after ``shutdown()``).
        """
        executor = getattr(self, "_executor", None)
        return None if executor is None else executor.fatal_error

    @property
    @set_api_status("prototype")
    def shutdown_started(self) -> bool:
        """Whether shutdown of the generation executor has begun.

        True once ``shutdown()`` was called or the executor started shutting
        down after a fatal error. False for ``encode_only=True``, which has no
        generation executor.
        """
        executor = getattr(self, "_executor", None)
        if executor is None:
            return not getattr(self, "_encode_only", False)
        return executor.doing_shutdown

    @property
    @set_api_status("prototype")
    def engine_dead(self) -> bool:
        """Whether the engine is known dead (a worker died or a fatal error was recorded).

        False when the LLM has no generation executor (``encode_only=True``,
        or after ``shutdown()``).
        """
        executor = getattr(self, "_executor", None)
        return False if executor is None else executor.engine_dead

    @property
    @set_api_status("prototype")
    def executor_available(self) -> bool:
        """Whether a generation executor is currently attached to this LLM.

        False for ``encode_only=True``, before executor creation, or after
        ``shutdown()`` has released the executor. Remains True while the
        executor is still attached during graceful shutdown.
        """
        return getattr(self, "_executor", None) is not None

    @staticmethod
    def _shutdown_wrapper(self_ref):
        # Retrieve the instance if it still exists
        instance = self_ref()
        if instance is not None:
            instance.shutdown()

    def __enter__(self):
        return self

    def __exit__(
        self, exc_type, exc_value, traceback
    ) -> Literal[
            False]:  # https://github.com/microsoft/pyright/issues/7009#issuecomment-1894135045
        del exc_value, traceback
        self.shutdown()
        return False  # propagate exceptions

    def __getstate__(self):
        raise RuntimeError("LLM object can not be pickled.")

    def __del__(self):
        self.shutdown()


@append_docstring(TORCH_LLM_DOCSTRING)
class _TorchLLM(BaseLLM):
    """LLM class is the main class for running a LLM model using PyTorch backend.

    Parameters:
    """

    def __init__(self,
                 model: Union[str, Path],
                 tokenizer: Optional[Union[str, Path, TokenizerBase,
                                           PreTrainedTokenizerBase]] = None,
                 tokenizer_mode: Literal['auto', 'slow'] = 'auto',
                 skip_tokenizer_init: bool = False,
                 trust_remote_code: bool = False,
                 tensor_parallel_size: int = 1,
                 dtype: str = "auto",
                 revision: Optional[str] = None,
                 tokenizer_revision: Optional[str] = None,
                 **kwargs: Any) -> None:

        self._usage_lifecycle_active = False
        self._supervised_attach_info = kwargs.pop("_supervised_attach_info",
                                                  None)
        self._usage_lifecycle_lock = threading.Lock()
        telemetry_config = kwargs.get("telemetry_config")
        self._usage_attempt_tracked = False
        _usage = None
        # Telemetry: Track before construction so initialization failures are visible.
        try:
            import tensorrt_llm.usage as _usage

            self._usage_attempt_tracked = _usage.record_llm_initialization_attempt(
                telemetry_config,
                default_usage_context=_usage.UsageContext.LLM_CLASS.value,
            )
        except Exception as exc:
            logger.debug(
                f"Usage telemetry initialization tracking failed: {exc}")

        backend = kwargs.pop("backend", "pytorch")

        if self._usage_attempt_tracked:
            self._capture_usage_startup(
                requested=dict(kwargs,
                               backend=backend,
                               tensor_parallel_size=tensor_parallel_size,
                               dtype=dtype))

        try:
            # Validate that only arguments supported by the PyTorch backend are passed.
            self._validate_args_for_torch_backend(kwargs)

            super().__init__(model,
                             tokenizer,
                             tokenizer_mode,
                             skip_tokenizer_init,
                             trust_remote_code,
                             tensor_parallel_size,
                             dtype,
                             revision,
                             tokenizer_revision,
                             backend=backend,
                             **kwargs)
        except Exception as exc:
            info = log_startup_error(exc, "LLM initialization failed")
            if self._usage_attempt_tracked and _usage is not None:
                # An already logged failure (e.g. by the proxy) classifies the same.
                _usage.record_llm_initialization_failure(
                    (info or classify_startup_error(exc)).category)
            raise
        mark_llm_initialized()

        try:
            if not self._usage_attempt_tracked and _usage is not None:
                self._usage_attempt_tracked = _usage.record_llm_initialization_attempt(
                    getattr(self.args, 'telemetry_config', None),
                    default_usage_context=_usage.UsageContext.LLM_CLASS.value,
                )

            if self._usage_attempt_tracked:
                self._usage_lifecycle_active = _usage.record_llm_initialized()
        except Exception as exc:
            logger.debug(f"Usage telemetry completion tracking failed: {exc}")

        self._start_usage_reporting()

    @set_api_status("prototype")
    def _collective_rpc(
            self,
            method: str,
            args: tuple[Any, ...] = (),
            kwargs: Optional[dict] = None,
            non_block: bool = False,
            unique_reply_rank: Optional[int] = None,
            target_ranks: int | list[int] | None = None) -> list[Any]:
        """Execute an RPC call on all GPU workers. Currently, this is only supported for RayExecutor.

        Ray sleep must use :meth:`release` for group-wide coordination.

        Args:
            method (str): The name of the worker method to execute.
            args (tuple[Any, ...]): Positional arguments to pass to the worker method. Defaults to ().
            kwargs (dict, optional): Keyword arguments to pass to the worker method. Defaults to None.
            non_block (bool): Whether to block until all workers have completed the RPC call. Defaults to False.
            unique_reply_rank (int, optional): The rank of the worker that will be used to send the reply. Defaults to None.
            target_ranks (int | list[int], optional): The rank or ranks of the
                worker(s) that will be used to send the reply. Defaults to
                None.

        Returns:
            list[Any]: A list of results from each worker.
        """
        if self._encode_only:
            raise RuntimeError(
                "_collective_rpc() is not available when encode_only=True.")
        if hasattr(self._executor, 'collective_rpc'):
            return self._executor.collective_rpc(method, args, kwargs,
                                                 non_block, unique_reply_rank,
                                                 target_ranks)
        else:
            raise ValueError(
                f"Executor type {type(self._executor)} does not support collective RPC."
            )

    def _check_runtime_memory_enabled(self) -> None:
        if self.args.sleep_config is None:
            raise ValueError(
                "Runtime memory checkpointing is not enabled. Set sleep_config "
                "when constructing the LLM.")

    @staticmethod
    def _normalize_runtime_memory_tags(
        tags: Sequence[ExecutorMemoryType | str] | None,
        *,
        default_tags: Sequence[ExecutorMemoryType],
    ) -> list[ExecutorMemoryType]:
        if tags is None:
            return list(default_tags)
        if not tags:
            raise ValueError("Runtime memory tags must not be empty.")

        normalized = []
        seen = set()
        for tag in tags:
            try:
                memory_type = (tag if isinstance(tag, ExecutorMemoryType) else
                               ExecutorMemoryType(tag))
            except (TypeError, ValueError) as error:
                valid = ", ".join(item.value for item in _RUNTIME_MEMORY_TYPES)
                raise ValueError(
                    f"Invalid runtime memory tag {tag!r}. Expected one of: {valid}"
                ) from error
            if memory_type in (ExecutorMemoryType.INIT_KV_CACHE,
                               ExecutorMemoryType.INIT_EXTRA_RESOURCES):
                raise ValueError(
                    f"Runtime memory tag {memory_type.value!r} is an "
                    "initialization-only tag and cannot be released.")
            if memory_type not in seen:
                normalized.append(memory_type)
                seen.add(memory_type)
        return normalized

    @set_api_status("prototype")
    def get_memory_report(self) -> list[dict]:
        """Explain where the GPU workers' memory is going, as JSON-compatible records.

        Each report splits one worker process's GPU memory by purpose (KV
        cache, weights, runtime buffers, CUDA graphs, communication buffers,
        library overhead) so that the parts add up to what the process holds.
        In the monitor's full mode (``memory_monitor_config.mode='full'`` or
        ``TLLM_MEM_MONITOR=1``), reports also break down startup step by step
        and compare against the state after warmup.

        Every rank reports with the Ray executor. With the default MPI
        executor, every rank reports in full mode; otherwise rank 0 reports
        and every other rank is listed as not gathered.

        Returns:
            list[dict]: One record per rank, rank 0 first, with status and
            byte counts, or a reason when unavailable (not gathered, not answered in
            time, or the report could not be built). With
            ``encode_only=True`` the encoder runs in this process, and the one
            entry is this process's report.
        """
        if self._encode_only:
            from tensorrt_llm._torch.memory.monitor.triggers import (
                report_now, unavailable_report)

            report = report_now(tag="on_demand", rank=0, force=True, save=False)
            return [
                report or unavailable_report(
                    0, "the report could not be built; see this process's log")
            ]
        replies = self._collective_rpc("get_memory_report")
        return [
            report for reply in replies if reply for report in reply if report
        ]

    @set_api_status("prototype")
    def get_memory_status(self) -> RuntimeMemoryStatus:
        """Return the authoritative runtime-memory checkpoint status.

        Returns:
            tensorrt_llm.llmapi.llm_args.RuntimeMemoryStatus: The reconciled
            worker state, or the Ray driver's group gate during a transition.
        """
        self._check_runtime_memory_enabled()
        replies = self._collective_rpc("get_memory_status")
        statuses = [
            RuntimeMemoryStatus.model_validate(reply) for reply in replies
        ]
        if not statuses:
            raise RuntimeError("No worker returned runtime-memory status.")
        expected = statuses[0]
        if any(status != expected for status in statuses[1:]):
            raise RuntimeError(
                "Runtime-memory state diverged across workers: "
                f"{[status.model_dump(mode='json') for status in statuses]}")
        return expected

    @set_api_status("prototype")
    def release(
        self,
        tags: Sequence[ExecutorMemoryType | str] | None = None,
    ) -> None:
        """Checkpoint and release selected GPU runtime memory.

        Args:
            tags (Sequence[tensorrt_llm.llmapi.ExecutorMemoryType | str], optional):
                Memory types to release. When omitted, release every
                sleep-managed runtime memory type.

        Returns:
            None: The call returns after all selected memory has been released.
        """
        self._check_runtime_memory_enabled()
        normalized = self._normalize_runtime_memory_tags(
            tags, default_tags=_RUNTIME_MEMORY_TYPES)
        sleep_tags = [tag.value for tag in normalized]
        if self._orchestrator_type == "ray":
            if self._encode_only:
                raise RuntimeError(
                    "release() is not available when encode_only=True.")
            sleep = getattr(self._executor, "sleep", None)
            if not callable(sleep):
                raise ValueError("release() requires an active Ray executor.")
            sleep(sleep_tags)
        else:
            self._collective_rpc("sleep", (sleep_tags, ))

    @set_api_status("prototype")
    def resume(
        self,
        tags: Sequence[ExecutorMemoryType | str] | None = None,
    ) -> None:
        """Restore selected GPU runtime memory.

        Args:
            tags (Sequence[tensorrt_llm.llmapi.ExecutorMemoryType | str], optional):
                Memory types to restore. When omitted, restore every currently
                parked memory type.

        Returns:
            None: The call returns after all selected memory has been restored.
        """
        self._check_runtime_memory_enabled()
        status = self.get_memory_status()
        if status.state not in ("running", "parked"):
            raise RuntimeError(
                f"Cannot resume runtime memory while state is '{status.state}'."
            )
        normalized = self._normalize_runtime_memory_tags(
            tags, default_tags=status.parked_tags)
        if normalized:
            self._collective_rpc("wakeup",
                                 ([tag.value for tag in normalized], ))

    def _reject_token_encoder_config_without_buckets(self) -> None:
        """Reject a bucket-less token-encoder config before weights load.

        `ModelEngine.__init__` asks the instantiated model and keeps the
        last word; this asks the class its architecture resolves to. It defers
        wherever that class might not be the one the engine builds, so it can
        only reject earlier, never differently. A model that installs
        `encoder_graph_spec` at construction instead of declaring it on the
        class would be misjudged here; no in-tree model does.
        """
        config = self.args.encoder_cuda_graph_config
        # `checkpoint_loader`, a non-HF `checkpoint_format` and `model_kwargs`
        # all feed `checkpoint_loader.load_config()`, which is where the engine
        # gets its class from, so the on-disk architecture may not be the one
        # it builds. Decoder-only models are left to the engine too: its
        # "consumes packed tokens" wording would only confuse there.
        if (config is None or not self._is_encoder_decoder_model()
                or self.args.model_kwargs is not None
                or self.args.checkpoint_loader is not None or
                self.args.checkpoint_format not in (None, CheckpointFormat.HF)):
            return
        bucket_config_error = validate_token_encoder_bucket_config(
            config.num_tokens, config.seq_lens)
        if bucket_config_error is None:
            return
        architectures = getattr(self._hf_model_config, "architectures",
                                None) if self._hf_model_config else None
        if not architectures:
            return
        # Local: resolving an architecture imports its model module, which the
        # client process otherwise never loads.
        from tensorrt_llm._torch.models.modeling_utils import \
            get_registered_model_class
        model_cls = get_registered_model_class(architectures[0])
        # Unresolved, or a feature encoder that derives both dimensions itself.
        if model_cls is None or hasattr(model_cls, "encoder_graph_spec"):
            return
        raise ValueError(bucket_config_error)

    def _build_model(self):
        if (self._supervised_attach_info is not None
                and getattr(self.args, "encode_only", False) is True):
            raise ValueError("encode_only=True is not supported with "
                             "supervised attach info.")
        super()._build_model()
        # Tokenizer and config loading should be after calling model_loader(), since model_loader() may download the model from HF hub.
        # It should also be before bindings ExecutorConfig, which may depend on tokenizer info.
        self._tokenizer = self._try_load_tokenizer()
        self._hf_model_config = self._try_load_hf_model_config()
        self._config_eos_token_id = _read_config_eos_token_id(
            self._hf_model_dir, self._hf_model_config)
        self._capture_usage_startup(pretrained_config=self._hf_model_config)
        self._reject_token_encoder_config_without_buckets()
        self._generation_config = self._try_load_generation_config()
        self._generation_config_explicit_values = self._try_load_generation_config_explicit_values(
        )
        # The checkpoint's quantization config is merged by now; fail before
        # any worker loads weights. Skip local GPU / TRT-LLM model-registry
        # checks when attaching to an external trtllm.engine.v1 server, which
        # may run on a different host/GPU and serve custom architectures.
        if not self._is_remote_engine_frontend:
            check_quantization_compute_capability(self.args)
            check_architecture_registered(self.args, self._hf_model_config)

        # Multimodal special handling:
        # 1. Default load_tokenizer may fail because MM has different tokenizer configuration. Hence we initialize it inside input processor
        # 2. May need to modify model weights for MM (e.g., resize vocab embedding). We must do such operation via input processor's __init__
        checkpoint_format = getattr(self.args, "checkpoint_format", None)
        input_processor_kwargs = {}
        video_pruning_rate = self.args.multimodal_config.video_pruning_rate
        if video_pruning_rate is not None:
            input_processor_kwargs['video_pruning_rate'] = video_pruning_rate
        if self.args.multimodal_config.vision_gpu_normalize:
            input_processor_kwargs['vision_gpu_normalize'] = True
        if getattr(self.args, "mm_encoder_only", False):
            input_processor_kwargs['mm_encoder_only'] = True
        self.input_processor = create_input_processor(
            self._hf_model_dir,
            self.tokenizer,
            checkpoint_format,
            trust_remote_code=self.args.trust_remote_code,
            enable_tokenization_cache=self.args.enable_tokenization_cache,
            prompt_token_cache_config=self.args.prompt_token_cache_config,
            **input_processor_kwargs)
        self._tokenizer = self.input_processor.tokenizer
        if self.args.enable_tokenization_cache_split_encode:
            enable_cache_split_encode(self.input_processor)

        # Resolve encode_only mode (opt-in only)
        self._encode_only = (self.args.encode_only is True)

        if self._encode_only:
            if self._is_remote_engine_frontend:
                raise ValueError("encode_only=True is not supported with "
                                 "TLLM_ENGINE_ENDPOINT.")
            # Create ONLY the EncoderExecutor — skip decoder infrastructure.
            from tensorrt_llm._torch.pyexecutor.py_executor_creator import \
                create_encoder_executor
            self._encoder_executor = create_encoder_executor(
                llm_args=self.args,
                checkpoint_dir=str(self._hf_model_dir)
                if self._hf_model_dir else None,
            )
            logger.info(
                "encode_only=True: using EncoderExecutor. Only llm.encode() "
                "is available. generate()/generate_async() are not supported.")
            return  # Skip _executor creation

        # Hint: if this looks like an encoder model, suggest encode()
        if not self.args.encode_only and not self.args.mm_encoder_only:
            from tensorrt_llm._torch.model_config import ModelConfig
            architectures = getattr(self._hf_model_config, 'architectures',
                                    None) if self._hf_model_config else None
            if architectures and not ModelConfig.is_generation_model(
                    architectures):
                logger.info(
                    "Detected encoder-only model architecture (%s). Consider "
                    "using LLM(model=..., encode_only=True) with "
                    "llm.encode() for optimized batch-forward inference that "
                    "bypasses the decoder scheduler.", architectures[0])

        # Create the standard executor for generate()/generate_async()
        # TODO: revisit gather_context_logits
        return_logits = self.args.gather_generation_logits
        remote_kwargs: dict[str, Any] = {}
        if self._supervised_attach_info is not None:
            remote_kwargs[
                "_supervised_attach_info"] = self._supervised_attach_info
        if self._unresolved_tokenizer is not None:
            remote_kwargs["unresolved_tokenizer"] = self._unresolved_tokenizer
        if self._is_remote_engine_frontend and self._generation_config is not None:
            eos = self._generation_config.eos_token_id
            if eos is not None:
                eos_ids = (eos, ) if isinstance(eos, int) else tuple(eos)
                remote_kwargs["generation_eos_token_ids"] = eos_ids
        self._executor = self._executor_cls.create(
            model_world_size=self.args.parallel_config.world_size,
            mpi_session=self.mpi_session,
            reuse_mpi_comm=(self._supervised_attach_info is None
                            and external_mpi_comm_available(
                                self.args.parallel_config.world_size)),
            return_logits=return_logits,
            postproc_worker_config=PostprocWorkerConfig(
                num_postprocess_workers=self.args.num_postprocess_workers,
                postprocess_tokenizer_dir=self.args.postprocess_tokenizer_dir,
                post_processor_hook=self.args.post_processor_hook,
            ),
            is_llm_executor=True,
            hf_model_dir=self._hf_model_dir,
            tokenizer=self.tokenizer,
            tokenizer_dir=self._tokenizer_dir,
            llm_args=self.args,
            **remote_kwargs)

    def _validate_args_for_torch_backend(self, kwargs: dict) -> None:
        """Validate that only arguments supported by the PyTorch backend are passed.
        """
        # Values of removed args are vetted by TorchLlmArgs._drop_removed_args.
        accepted_keys = (set(TorchLlmArgs.model_fields.keys())
                         | TORCH_LLMARGS_REMOVED_ARGS
                         | {
                             '_mpi_session', '_enable_routing_load',
                             '_openengine_discovery', 'backend'
                         })

        # Check if any arguments not supported by the PyTorch backend are passed.
        unsupported_args = [key for key in kwargs if key not in accepted_keys]

        if unsupported_args:
            raise ConfigInputError(
                f"The following arguments are not supported by the PyTorch backend: {unsupported_args}."
            )


class LLM(_TorchLLM):

    def __init__(self,
                 model: Union[str, Path],
                 tokenizer: Optional[Union[str, Path, TokenizerBase,
                                           PreTrainedTokenizerBase]] = None,
                 tokenizer_mode: Literal['auto', 'slow'] = 'auto',
                 skip_tokenizer_init: bool = False,
                 trust_remote_code: bool = False,
                 tensor_parallel_size: int = 1,
                 dtype: str = "auto",
                 revision: Optional[str] = None,
                 tokenizer_revision: Optional[str] = None,
                 **kwargs: Any) -> None:
        super().__init__(model, tokenizer, tokenizer_mode, skip_tokenizer_init,
                         trust_remote_code, tensor_parallel_size, dtype,
                         revision, tokenizer_revision, **kwargs)


# sphinx will ignore the LLM's docstring if it is not explicitly set
LLM.__doc__ = \
    """LLM class is the main class for running a LLM model.

    For more details about the arguments, please refer to :class:`TorchLlmArgs`.

    Parameters:
""" + TORCH_LLM_DOCSTRING
