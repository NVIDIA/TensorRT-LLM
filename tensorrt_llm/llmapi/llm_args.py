# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import functools
import json
import math
import numbers
import os
import re
import types
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum, EnumMeta
from pathlib import Path
from typing import (TYPE_CHECKING, Annotated, Any, Callable, ClassVar, Dict,
                    List, Literal, NamedTuple, NoReturn, Optional, Set, Tuple,
                    Type, TypeAlias, TypeVar, Union, get_args, get_origin)

import torch
import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict
from pydantic import Field as PydanticField
from pydantic import (NonNegativeFloat, NonNegativeInt, PositiveInt,
                      PrivateAttr, SerializerFunctionWrapHandler, StrictInt,
                      TypeAdapter, ValidationInfo, field_validator,
                      model_serializer, model_validator)
from strenum import StrEnum
from transformers import PreTrainedTokenizerBase

from tensorrt_llm.checkpoint_format import CheckpointFormat

try:
    from ray.util.placement_group import PlacementGroup
except ImportError:
    PlacementGroup = None

from tensorrt_llm._torch.peft.lora.config import (
    LoraConfig, get_default_trtllm_modules_to_hf_modules)
from tensorrt_llm.bindings.internal.batch_manager import LinearCacheType

from .._errors import ConfigInputError
from .._utils import (_str_to_torch_dtype_dict, is_sm_100f, mpi_rank,
                      prefer_pinned)

# yapf: disable
# isort: off
from ..bindings.executor import (CacheTransceiverBackendType as _CacheTransceiverBackendType,
                                 CacheTransceiverConfig as _CacheTransceiverConfig,
                                 CapacitySchedulerPolicy as _CapacitySchedulerPolicy,
                                 ContextChunkingPolicy as _ContextChunkingPolicy,
                                 DecodingConfig,
                                 DynamicBatchConfig as _DynamicBatchConfig,
                                 KvCacheConfig as _KvCacheConfig,
                                 PeftCacheConfig as _PeftCacheConfig,
                                 SchedulerConfig as _SchedulerConfig) # isort: skip
from ..bindings.internal.algorithms import AgentTreeConfig as _AgentTreeConfig  # isort: skip
# isort: on

# yapf: enable
from ..logger import logger
from ..mapping import CpType, Mapping
from ..models.modeling_utils import QuantAlgo, QuantConfig
from ..sampling_params import BatchedLogitsProcessor
from ..tokenizer import TOKENIZER_ALIASES  # noqa: F401
from ..tokenizer import load_custom_tokenizer
from ..usage.config import UsageContext  # noqa: F401
from ..usage.config import TelemetryConfig, TelemetryField
from ..watermark.config import WatermarkConfig
from .tokenizer import TokenizerBase, tokenizer_factory
from .utils import (StrictBaseModel, generate_api_docs_as_docstring,
                    get_type_repr)

TypeBaseModel = TypeVar("T", bound=BaseModel)

# Serving input aliases are shared by runtime construction and editor schemas.
SERVE_CONFIG_ALIASES = {"hf_revision": "revision"}
SERVE_CLI_CONFIG_FIELDS = {
    "kv_cache_config": {
        "free_gpu_memory_fraction": "free_gpu_memory_fraction",
        "kv_cache_dtype": "dtype",
    },
    "multimodal_config": {
        "video_pruning_rate": "video_pruning_rate"
    },
}

if TYPE_CHECKING:
    # Runtime methods import QSA params locally to avoid loading the sparse
    # backend while llm_args is defining its public configuration models.
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.attention.backends.sparse.qsa import (
        QSASparseMetadataParams, QSASparseParams)
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.moe.fused_moe.moe_resolution import MoEImplRequest
    from tensorrt_llm._torch.virtual_memory import \
        RestoreMode as _VirtualMemoryRestoreMode
else:
    # RestoreMode is also used as a runtime base class below; the QSA names
    # appear only in quoted annotations and need no runtime placeholders.
    _VirtualMemoryRestoreMode = Enum


def Field(default: Any = ...,
          *,
          status: Optional[Literal["prototype", "beta", "deprecated"]] = None,
          telemetry: Optional[Union[bool, Dict[str, Any],
                                    TelemetryField]] = None,
          **kwargs: Any) -> Any:
    """Custom Field wrapper that adds status and telemetry metadata.

    Args:
        default: The default value for the field
        status: Optional status indicator that gets added to json_schema_extra.
            - None: Stable.
            - "beta": Recommended for use per the latest documentation.
            - "prototype": Not yet stable and subject to breaking changes; intended for experimentation only.
        telemetry: Optional field-local telemetry override for LLM API config
            capture. Type-safe fields (categorical/numeric) auto-enroll; pass
            telemetry=TelemetryField.categorical(...) to opt an otherwise unsafe
            categorical branch in with exact allowed values, or telemetry=False
            to opt a type-safe field out.
        **kwargs: All other arguments passed to the original Pydantic Field.
            json_schema_extra must be a dict when status or telemetry is set.

    Returns:
        A Pydantic FieldInfo object with extra metadata added to
        json_schema_extra if provided.
    """
    telemetry_explicit_exclude = telemetry is False
    telemetry_requested = telemetry is not None and not telemetry_explicit_exclude

    if status is not None or telemetry_requested or telemetry_explicit_exclude:
        trtllm_schema_extra: dict[str, Any] = {}
        json_schema_extra = kwargs.get('json_schema_extra')
        if json_schema_extra is None:
            json_schema_extra = {}
        if status is not None:
            trtllm_schema_extra['status'] = status
        if telemetry_explicit_exclude:
            # Honored opt-out sentinel: excludes a type-safe-but-sensitive field
            # from capture. Consumed by build_capture_manifest's selection rule.
            trtllm_schema_extra['telemetry'] = {"exclude": True}
        elif telemetry_requested:
            if isinstance(telemetry, TelemetryField):
                telemetry_metadata = telemetry.as_json_schema_extra()
            elif telemetry is True:
                telemetry_metadata = {}
            elif isinstance(telemetry, dict):
                telemetry_metadata = dict(telemetry)
            else:
                raise TypeError(
                    "telemetry must be bool, dict, or TelemetryField")
            trtllm_schema_extra['telemetry'] = telemetry_metadata
        if not isinstance(json_schema_extra, dict):
            raise TypeError(
                "json_schema_extra must be a dict when status or telemetry metadata is set"
            )
        kwargs['json_schema_extra'] = {
            **json_schema_extra,
            **trtllm_schema_extra
        }

    return PydanticField(default, **kwargs)


def _get_trtllm_json_schema_extra(field_info: Any) -> dict[str, Any]:
    json_schema_extra = getattr(field_info, "json_schema_extra", None)
    return json_schema_extra if isinstance(json_schema_extra, dict) else {}


class BaseCudaGraphConfig(StrictBaseModel):
    """Common configuration for CUDA graphs."""
    # List of batch sizes to create CUDA graphs for.
    batch_sizes: Optional[List[int]] = Field(
        default=None,
        description="List of batch sizes to create CUDA graphs for.")

    max_batch_size: NonNegativeInt = Field(
        default=0, description="Maximum batch size for CUDA graphs.")

    enable_padding: bool = Field(
        default=False,
        description=
        "If true, batches are rounded up to the nearest cuda_graph_batch_size. This is usually a net win for performance."
    )

    @model_validator(mode='after')
    def validate_base_cuda_graph_config(self) -> 'BaseCudaGraphConfig':
        """Validate CUDA graph configuration.

        Ensures that:
        1. If batch_sizes is provided, max_batch_size is derived as max(batch_sizes).
           If max_batch_size was already set it must be compatible (equal to max(batch_sizes));
           otherwise an error is raised.
        2. If only max_batch_size is provided, batch_sizes is generated from it.
        3. If neither is provided, a default max_batch_size of 128 is used.
        """
        if self.batch_sizes:
            self.batch_sizes = sorted(self.batch_sizes)
            derived_max = max(self.batch_sizes)
            if self.max_batch_size == 0:
                self.max_batch_size = derived_max
            elif self.max_batch_size != derived_max:
                raise ValueError(
                    "CudaGraphConfig.max_batch_size is incompatible with "
                    "CudaGraphConfig.batch_sizes. When both are provided, "
                    "max_batch_size must equal max(batch_sizes).\n"
                    f"CudaGraphConfig.batch_sizes: {self.batch_sizes}, "
                    f"max(batch_sizes): {derived_max}, "
                    f"CudaGraphConfig.max_batch_size: {self.max_batch_size}")
        else:
            max_batch_size = self.max_batch_size or 128
            generated_sizes = self._generate_cuda_graph_batch_sizes(
                max_batch_size, self.enable_padding)
            self.batch_sizes = generated_sizes
            self.max_batch_size = max_batch_size

        return self

    @staticmethod
    def _generate_cuda_graph_batch_sizes(max_batch_size: int,
                                         enable_padding: bool) -> List[int]:
        """Generate a list of batch sizes for CUDA graphs.

        Args:
            max_batch_size: Maximum batch size to generate up to
            enable_padding: Whether padding is enabled, which affects the batch size distribution

        Returns:
            List of batch sizes to create CUDA graphs for
        """
        if enable_padding:
            # Start with [1, 2, 4, 8, 16, 24, ..., 128] (multiples of 8)
            batch_sizes = [1, 2, 4] + [i * 8 for i in range(1, 17)]
            # Sliding 64: extend by increments of 64 up to max_batch_size
            while batch_sizes[-1] + 64 <= max_batch_size:
                batch_sizes.append(batch_sizes[-1] + 64)
        else:
            batch_sizes = list(range(1, 32)) + [32, 64, 128]
            # Add powers of 2 up to max_batch_size
            batch_sizes += [
                2**i for i in range(8, math.ceil(math.log(max_batch_size, 2)))
            ]

        # Filter and sort batch sizes for both branches
        batch_sizes = sorted(
            [size for size in batch_sizes if size <= max_batch_size])

        # Add max_batch_size if not already included
        if not batch_sizes or max_batch_size != batch_sizes[-1]:
            batch_sizes.append(max_batch_size)

        return batch_sizes


class DecodeCudaGraphConfig(BaseCudaGraphConfig):
    """CUDA graph configuration for decode requests."""

    mode: Literal["decode"] = Field(
        default="decode", description="CUDA graph configuration mode.")

    sampling_variants: Optional[List[Literal["greedy", "advanced", "temperature_only"]]] = Field(
        default=None,
        min_length=1,
        description=
        "Sampling variants captured as CUDA graphs with one-engine speculative "
        "decoding. 'greedy' serves decode batches whose requests all decode "
        "greedily and none asks for target logprobs; 'advanced' serves batches with a sampled request, one whose "
        "temperature, top-k, top-p or min-p does not resolve to greedy decoding "
        "(a seed or a penalty alone does not); 'temperature_only' serves sampled "
        "batches whose sampled requests are unseeded and set only a temperature of at least 1e-4, where the "
        "target tokens are sampled from vocabulary-sharded logits or a fused Blackwell BF16 Gumbel-Max "
        "target head: MTP-Eagle "
        "one-model decode with spec-decode fast paths, or with "
        "TLLM_SPEC_VOCAB_PARALLEL_TEMPERATURE=1 and an eligible vocabulary-sharded "
        "LM head. Both MTP-Eagle paths require tensor parallelism without attention DP, "
        "relaxed acceptance, guided decoding or watermark_config. Embedded "
        "DSpark drafts in the target checkpoint (the DeepSeek-V4 "
        "family) support this without pipeline parallelism: from vocabulary shards "
        "(with tensor parallelism, or with attention DP and enable_lm_head_tp_in_adp), "
        "or from a replicated BF16 LM head on Blackwell (SM100/SM103). Both need no rejection sampling or "
        "penalties; elsewhere the first capture rejects it. By default every "
        "variant the engine supports is captured. "
        "Without 'temperature_only', temperature-only batches use "
        "'advanced'. Without 'greedy', greedy batches use the sampled graphs "
        "('temperature_only' if listed, else 'advanced') and still decode "
        "greedily, but add sampling-parameter and RNG-state uploads, take the "
        "sampled path in eager steps too, can break exact ties differently on "
        "'advanced', and lose the argmax fast paths: with rejection sampling, "
        "argmax drafting and its LM-head-TP path, and the vocabulary-sharded "
        "target argmax where the model has one (models with the spec-decode fast "
        "paths and embedded DSpark drafts keep it by listing "
        "'temperature_only', unless they use rejection sampling; DFlash with "
        "tensor parallelism keeps its shard selection "
        "without rejection sampling and with advanced_sampling_mode "
        "'no_topk_no_topp'). Without 'advanced', a sampled batch that "
        "'temperature_only' does not serve runs eagerly; under attention DP the "
        "whole step then runs eagerly on every rank.",
        status="prototype")

    @field_validator("sampling_variants")
    @classmethod
    def validate_sampling_variants(
            cls, v: Optional[List[str]]) -> Optional[List[str]]:
        """Reject a repeated variant."""
        if v is not None and len(set(v)) != len(v):
            raise ValueError("sampling_variants must not repeat a variant")
        return v

    @staticmethod
    def _merge_schedule_keys(batch_sizes: List[int],
                             schedule: dict[int, int]) -> List[int]:
        """Merge draft_len_schedule keys into batch_sizes so that each schedule threshold has a corresponding CUDA graph.

        e.g. draft_len_schedule={100:4, 200:3, 300:2} adds 100, 200, 300
        into batch_sizes.

        Args:
            batch_sizes: Sorted list of existing CUDA graph batch sizes.
            schedule: draft_len_schedule mapping batch-size thresholds to
                draft lengths.

        Returns:
            Sorted, deduplicated list of batch sizes.
        """
        max_bs = batch_sizes[-1]
        extra = sorted(bs for bs in schedule if bs <= max_bs)
        if not extra:
            return batch_sizes

        merged = []
        i, j = 0, 0
        while i < len(batch_sizes) and j < len(extra):
            if batch_sizes[i] < extra[j]:
                merged.append(batch_sizes[i])
                i += 1
            elif batch_sizes[i] > extra[j]:
                merged.append(extra[j])
                j += 1
            else:
                merged.append(batch_sizes[i])
                i += 1
                j += 1
        merged.extend(batch_sizes[i:])
        merged.extend(extra[j:])
        return merged


# Symbolic dim names allowed in EncodeExtraInputSpec.shape; a spec uses exactly
# one. "num_tokens" resolves to the padded token bucket, "batch_size" to the
# padded request count (per-request features that ignore sequence length).
_ENCODE_EXTRA_INPUT_SYMBOLIC_DIMS: Tuple[str,
                                         ...] = ("num_tokens", "batch_size")

# Encode-only inputs the encoder runner builds itself; callers cannot supply them
# as model_kwargs.
ENCODER_RUNNER_MANAGED_INPUTS: frozenset[str] = frozenset({
    "input_ids",
    "seq_lens",
    "multi_item_part_lens",
    "attn_metadata",
    "return_context_logits",
})
# Names that may not be declared as extra model inputs. position_ids may be
# passed through (the runner consumes it) but cannot name an extra input.
ENCODER_RESERVED_INPUT_NAMES: frozenset[str] = (ENCODER_RUNNER_MANAGED_INPUTS
                                                | {"position_ids"})


class EncodeExtraInputSpec(StrictBaseModel):
    """Declares an extra encoder-forward tensor kwarg for CUDA graph capture.

    One spec is required for every tensor kwarg passed to
    `LLM.encode(..., **model_kwargs)` (e.g. `token_type_ids` for BERT). The
    runner backs each with a static buffer sized at the bucket maximum, and
    warmup captures every bucket with a zero-filled stand-in so the graph sees
    the full forward signature before the first real call.

    Only tensors can be declared: a non-tensor kwarg cannot be captured and
    instead forces that `encode()` call onto the eager path. Device is not part
    of the spec: pass tensors where they already live. Each replay copies them
    into the graph's buffer asynchronously, H2D for host tensors and D2D for
    device tensors.
    """

    name: str = Field(
        description="Kwarg name as it appears in the encoder forward() "
        "signature (e.g. \"token_type_ids\").")

    shape: Tuple[Union[Literal["num_tokens", "batch_size"], PositiveInt],
                 ...] = Field(
                     description="Tensor shape. Use exactly one symbolic dim "
                     "from {\"num_tokens\", \"batch_size\"}: \"num_tokens\" "
                     "scales with the packed token bucket (e.g. "
                     "token_type_ids), \"batch_size\" scales with the request "
                     "bucket (e.g. per-request features that are independent "
                     "of sequence length). Remaining dims must be positive "
                     "integer literals (e.g. hidden_size).")

    dtype: str = Field(
        description="Tensor dtype string accepted by tensorrt_llm "
        "(e.g. \"int32\", \"float32\", \"bfloat16\"). See "
        "`tensorrt_llm._utils._str_to_torch_dtype_dict` for the full list.")

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        if not value or not value.isidentifier():
            raise ValueError(
                f"EncodeExtraInputSpec.name must be a non-empty Python "
                f"identifier, got {value!r}")
        if value in ENCODER_RESERVED_INPUT_NAMES:
            raise ValueError(
                f"EncodeExtraInputSpec.name {value!r} is reserved by the "
                f"encode-only path. Reserved names: "
                f"{sorted(ENCODER_RESERVED_INPUT_NAMES)}")
        return value

    @field_validator("shape")
    @classmethod
    def _validate_shape(
            cls, value: Tuple[Union[str, int],
                              ...]) -> Tuple[Union[str, int], ...]:
        if not value:
            raise ValueError(
                "EncodeExtraInputSpec.shape must contain at least one "
                "dimension")
        symbolic_count = sum(
            1 for d in value
            if isinstance(d, str) and d in _ENCODE_EXTRA_INPUT_SYMBOLIC_DIMS)
        if symbolic_count != 1:
            raise ValueError(
                f"EncodeExtraInputSpec.shape must contain exactly one "
                f"symbolic dim from {_ENCODE_EXTRA_INPUT_SYMBOLIC_DIMS} "
                f"(a tensor may use \"num_tokens\" OR \"batch_size\", never "
                f"both), got shape={value} with {symbolic_count} symbolic dims")
        return value

    @field_validator("dtype")
    @classmethod
    def _validate_dtype(cls, value: str) -> str:
        if value not in _str_to_torch_dtype_dict:
            raise ValueError(
                f"EncodeExtraInputSpec.dtype {value!r} is not supported. "
                f"Supported dtypes: {sorted(_str_to_torch_dtype_dict)}")
        return value

    def resolve_shape(self, num_tokens: int,
                      batch_size: int) -> Tuple[int, ...]:
        """Substitute the symbolic dim with the matching size, leaving literals alone.

        Each spec uses exactly one symbolic dim (validated). The caller passes
        both candidate sizes; only the one this spec actually uses is consumed.
        """
        resolved: List[int] = []
        for d in self.shape:
            if d == "num_tokens":
                resolved.append(num_tokens)
            elif d == "batch_size":
                resolved.append(batch_size)
            else:
                resolved.append(int(d))
        return tuple(resolved)

    def symbolic_dim(self) -> Tuple[str, int]:
        """Return ``(name, axis)`` of the spec's single symbolic dim.

        The shape validator guarantees exactly one symbolic dim is present.
        """
        for axis, d in enumerate(self.shape):
            if isinstance(d, str) and d in _ENCODE_EXTRA_INPUT_SYMBOLIC_DIMS:
                return d, axis
        # Unreachable: validator enforces exactly-one occurrence.
        raise ValueError(
            f"EncodeExtraInputSpec.shape={self.shape} has no symbolic dim")

    def torch_dtype(self) -> torch.dtype:
        return _str_to_torch_dtype_dict[self.dtype]


class EncodeCudaGraphConfig(BaseCudaGraphConfig):
    """CUDA graph configuration for encode-only requests (``LLM.encode()``).

    A graph is captured at startup for every feasible combination of
    ``batch_sizes``, ``num_tokens`` and ``seq_lens``. A batch runs the graph
    for its (batch size, total tokens, longest request) shape, rounded up when
    ``enable_padding`` is set, and runs eagerly if no graph matches.

    Example::

        cuda_graph_config = EncodeCudaGraphConfig(
            batch_sizes=[1, 2, 4, 8],
            num_tokens=[128, 256, 512],
            seq_lens=[64, 128],
            enable_padding=True,
            extra_model_inputs=[
                EncodeExtraInputSpec(name="token_type_ids",
                                     shape=("num_tokens",),
                                     dtype="int32"),
            ],
        )
        llm = LLM(model, encode_only=True, cuda_graph_config=cuda_graph_config)
        # token_type_ids: one value per token, prompts packed in order.
        outputs = llm.encode(prompts, token_type_ids=token_type_ids)
    """

    mode: Literal["encode"] = Field(
        default="encode", description="CUDA graph configuration mode.")

    num_tokens: Optional[List[PositiveInt]] = Field(
        default=None,
        min_length=1,
        description=
        "List of total token counts (sum of all per-request sequence lengths "
        "in a batch) to create encoder CUDA graphs for. Required for an "
        "encoder that packs a variable number of tokens per request; ignored "
        "by an encoder whose input is a fixed-shape per-request feature "
        "tensor, which derives this from the model.")

    max_num_token: NonNegativeInt = Field(
        default=0,
        description="Maximum total number of tokens for encoder CUDA graphs. If "
        "`num_tokens` is provided, must equal max(num_tokens); otherwise "
        "`num_tokens` is generated from this value. Ignored by a fixed-shape "
        "feature encoder.")

    seq_lens: Optional[List[PositiveInt]] = Field(
        default=None,
        min_length=1,
        description=
        "List of max per-request sequence lengths to create encoder CUDA "
        "graphs for. Required for an encoder that packs a variable number of "
        "tokens per request; ignored by an encoder whose input is a "
        "fixed-shape per-request feature tensor, which derives this from the "
        "model.")

    max_seq_len: NonNegativeInt = Field(
        default=0,
        description=
        "Maximum per-request sequence length for encoder CUDA graphs. If "
        "`seq_lens` is provided, must equal max(seq_lens); otherwise "
        "`seq_lens` is generated from this value. Ignored by a fixed-shape "
        "feature encoder.")

    extra_model_inputs: List[EncodeExtraInputSpec] = Field(
        default_factory=list,
        description=
        "Tensor kwargs (beyond input_ids / position_ids) that LLM.encode() "
        "passes to the encoder forward() under CUDA graphs. Each is backed "
        "by a static buffer sized along its symbolic dim at the bucket "
        "maximum (`num_tokens` → `max(num_tokens)`, `batch_size` → "
        "`max(batch_sizes)`). With encoder CUDA graphs enabled, every tensor "
        "kwarg passed to encode() must be declared here, and every declared "
        "input must be passed on every call. Tensors may be on host or "
        "device.")

    @model_validator(mode='after')
    def validate_encoder_cuda_graph_config(self) -> 'EncodeCudaGraphConfig':
        # Encoder fields — only generate defaults when the user opted in by
        # setting at least one of num_tokens / max_num_token. Leaving both at
        # the defaults keeps encoder CUDA graphs disabled. Same for seq_lens / max_seq_len.
        if self.num_tokens:
            self.num_tokens = sorted(self.num_tokens)
            derived_max_nt = max(self.num_tokens)
            if self.max_num_token == 0:
                self.max_num_token = derived_max_nt
            elif self.max_num_token != derived_max_nt:
                raise ValueError(
                    "CudaGraphConfig.max_num_token is incompatible with "
                    "CudaGraphConfig.num_tokens. When both are provided, "
                    "max_num_token must equal max(num_tokens).\n"
                    f"CudaGraphConfig.num_tokens: {self.num_tokens}, "
                    f"max(num_tokens): {derived_max_nt}, "
                    f"CudaGraphConfig.max_num_token: {self.max_num_token}")
        elif self.max_num_token > 0:
            self.num_tokens = self._generate_cuda_graph_num_tokens(
                self.max_num_token, self.enable_padding)

        if self.seq_lens:
            self.seq_lens = sorted(self.seq_lens)
            derived_max_sl = max(self.seq_lens)
            if self.max_seq_len == 0:
                self.max_seq_len = derived_max_sl
            elif self.max_seq_len != derived_max_sl:
                raise ValueError(
                    "CudaGraphConfig.max_seq_len is incompatible with "
                    "CudaGraphConfig.seq_lens. When both are provided, "
                    "max_seq_len must equal max(seq_lens).\n"
                    f"CudaGraphConfig.seq_lens: {self.seq_lens}, "
                    f"max(seq_lens): {derived_max_sl}, "
                    f"CudaGraphConfig.max_seq_len: {self.max_seq_len}")
        elif self.max_seq_len > 0:
            self.seq_lens = self._generate_cuda_graph_seq_lens(
                self.max_seq_len, self.enable_padding)

        if self.extra_model_inputs:
            seen_names: Set[str] = set()
            for spec in self.extra_model_inputs:
                if spec.name in seen_names:
                    raise ValueError(
                        f"EncodeCudaGraphConfig.extra_model_inputs contains "
                        f"duplicate name {spec.name!r}")
                seen_names.add(spec.name)

        return self

    @staticmethod
    def _generate_cuda_graph_num_tokens(max_num_token: int,
                                        enable_padding: bool) -> List[int]:
        """Generate a list of total token counts for encoder CUDA graphs.

        Args:
            max_num_token: Maximum total tokens to generate up to.
            enable_padding: Whether padding is enabled, which affects the
                size distribution.

        Returns:
            List of total token counts to create encoder CUDA graphs for.
        """
        if enable_padding:
            # Coarser: aligned with piecewise CUDA graph capture sizes.
            sizes = [2**i for i in range(8)]  # 1, 2, 4 .. 128
            sizes += list(range(256, 3073, 256))  # 256, 512, ..., 3072
        else:
            # Finer: progressively coarser steps.
            sizes = [2**i for i in range(5)]  # 1, 2, 4 .. 16
            sizes += list(range(16, 65, 16))  # 16, 32, ..., 64
            sizes += list(range(96, 257, 32))  # 96, 128, ..., 256
            sizes += list(range(384, 1025, 128))  # 384, 512, ..., 1024
            sizes += list(range(1280, 3073, 256))  # 1280, 1536, ..., 3072

        # Beyond the base range: powers of 2 up to max_num_token.
        p = 4096
        while p < max_num_token:
            sizes.append(p)
            p *= 2

        sizes = sorted(set(s for s in sizes if s <= max_num_token))
        if not sizes or sizes[-1] != max_num_token:
            sizes.append(max_num_token)

        return sizes

    @staticmethod
    def _generate_cuda_graph_seq_lens(max_seq_len: int,
                                      enable_padding: bool) -> List[int]:
        """Generate a list of max per-request sequence lengths for encoder CUDA graphs.

        Args:
            max_seq_len: Maximum per-request sequence length to generate up to.
            enable_padding: Whether padding is enabled, which affects the
                size distribution.

        Returns:
            List of max sequence lengths to create encoder CUDA graphs for.
        """
        if enable_padding:
            # Coarser buckets for rounding up.
            sizes = [2**i for i in range(7)]  # 1, 2, 4 .. 64
            sizes += list(range(128, 1025, 128))  # 128, 256, ..., 1024
        else:
            # Finer: progressive steps for exact matching.
            sizes = list(range(1, 9))  # 1 .. 8
            sizes += list(range(16, 65, 8))  # 16, 24, ..., 64
            sizes += list(range(96, 257, 32))  # 96, 128, ..., 256
            sizes += list(range(320, 513, 64))  # 320, 384, 448, 512
            sizes += list(range(640, 1025, 128))  # 640, 768, 896, 1024

        # Beyond the base range: powers of 2 up to max_seq_len.
        p = 2048
        while p < max_seq_len:
            sizes.append(p)
            p *= 2

        sizes = sorted(set[Any | int](s for s in sizes if s <= max_seq_len))
        if not sizes or sizes[-1] != max_seq_len:
            sizes.append(max_seq_len)

        return sizes


def validate_token_encoder_bucket_config(
        num_tokens: Optional[List[int]],
        seq_lens: Optional[List[int]],
        *,
        stays_eager: bool = False) -> Optional[str]:
    """Why a packed-token encoder cannot capture with these buckets, or None.

    Answers for token encoders (T5, BART) only; a fixed-shape feature encoder
    derives both dimensions from the model, so the caller establishes which
    kind it has first. Returned rather than raised because callers differ:
    encode-only warns and stays eager (`stays_eager`), the rest raise.
    """
    missing = []
    if not num_tokens:
        missing.append("num_tokens/max_num_token")
    if not seq_lens:
        missing.append("seq_lens/max_seq_len")
    if not missing:
        return None
    head = (f"Encoder CUDA graph configuration has {' and '.join(missing)} "
            "unset. This model's encoder consumes packed tokens, so it needs "
            "both dimensions")
    if stays_eager:
        return f"{head}; the encode step stays eager."
    return (f"{head}: specify e.g. EncodeCudaGraphConfig(max_batch_size=64, "
            "num_tokens=[128, 256, 512], max_seq_len=128, "
            "enable_padding=True), or drop encoder_cuda_graph_config to run "
            "the encoder eagerly.")


# For CudaGraphConfig's backward compatibility
CudaGraphConfig = DecodeCudaGraphConfig

CudaGraphConfigInput: TypeAlias = Union[DecodeCudaGraphConfig,
                                        EncodeCudaGraphConfig]
CudaGraphConfigType: TypeAlias = Annotated[
    CudaGraphConfigInput,
    Field(discriminator="mode"),
]


class MultimodalEncoderCudaGraphConfig(StrictBaseModel):
    """CUDA graph capture for multimodal vision / audio encoders.

    Set `max_batch_size` to generate capture shapes automatically. Advanced users can instead
    specify `buckets`. Replay falls back to eager when no captured shape fits the live workload.

    NOTE: enabling this will lead to higher GPU memory usage. It is usually more beneficial for
    `buckets` corresponding to lesser compute.
    """

    max_batch_size: Optional[PositiveInt] = Field(
        default=None,
        description=
        ("Maximum number of encoder contexts per CUDA graph. Automatically captures every "
         "context count from 1 to this limit, with token capacities derived from the encoder "
         "token budget. Contexts are encoder sequences, such as image or video frame groups "
         "and audio chunks; they are not concurrent requests. Mutually exclusive with buckets."
         ),
        status="prototype",
    )

    max_num_tokens: Optional[PositiveInt] = Field(
        default=None,
        description=
        ("Optional total token capacity for automatically generated graphs. Defaults to "
         "encoder_max_num_tokens, or max_num_tokens when the encoder limit is unset. The "
         "encoder adapter defines token units and layout. Larger workloads run eagerly. "
         "Mutually exclusive with buckets."),
        status="prototype",
    )

    buckets: Optional[list[tuple[PositiveInt, PositiveInt]]] = Field(
        default=None,
        min_length=1,
        description=
        ("Explicit encoder graph buckets as `(total_tokens, num_contexts)` pairs. Each pair "
         "captures one graph sized for up to `total_tokens` real encoder tokens across exactly "
         "`num_contexts` real contexts."),
        status="prototype",
    )

    enable_padding: bool = Field(
        default=True,
        description=
        ("Capture a padded variant of each bucket so partial buckets can replay. Padding works "
         "only when the request has exactly the bucket's `num_contexts` real contexts and no "
         "more than the bucket's `total_tokens` real encoder tokens. The runner appends one "
         "dummy padding context and one reserved padding token internally, so bucket values "
         "should describe only the real workload."),
        status="prototype",
    )

    warmup_steps: PositiveInt = Field(
        default=2,
        description="Warmup iterations to run per bucket before capturing.",
        status="prototype",
    )

    enable_replay_stats: bool = Field(
        default=False,
        description=
        ("Log diagnostic details for encoder CUDA graph bucket hits and misses. "
         "When enabled, each request's bucket decision is logged at INFO."),
        status="prototype",
    )

    @model_validator(mode='after')
    def _normalize(self) -> 'MultimodalEncoderCudaGraphConfig':
        if self.buckets is None:
            if self.max_batch_size is None:
                raise ValueError("Set max_batch_size or explicit buckets.")
            return self
        if self.max_batch_size is not None or self.max_num_tokens is not None:
            raise ValueError("Explicit buckets cannot be combined with "
                             "max_batch_size or max_num_tokens.")
        for total_tokens, num_contexts in self.buckets:
            if total_tokens < num_contexts:
                raise ValueError("`buckets` entries must have total_tokens >= "
                                 "num_contexts.")
        self.buckets = sorted(set(self.buckets))
        return self


_BYTE_STRING_PATTERN = re.compile(r"^\s*(\d+)\s*([kmgt]i?b|b)?\s*$",
                                  re.IGNORECASE)
_BINARY_BYTE_UNITS: dict[Optional[str], int] = {
    None: 1,
    "b": 1,
    "kb": 1024,
    "kib": 1024,
    "mb": 1024**2,
    "mib": 1024**2,
    "gb": 1024**3,
    "gib": 1024**3,
    "tb": 1024**4,
    "tib": 1024**4,
}


def _parse_binary_byte_string(value: Any) -> Any:
    if not isinstance(value, str):
        return value

    match = _BYTE_STRING_PATTERN.fullmatch(value)
    if match is None:
        raise ValueError(
            "Byte strings must be non-negative integers with optional "
            "B/KB/MB/GB/TB or KiB/MiB/GiB/TiB suffix.")

    amount = int(match.group(1))
    unit = match.group(2)
    multiplier = _BINARY_BYTE_UNITS[unit.lower() if unit is not None else None]
    return amount * multiplier


class MultimodalEncoderSchedulingPolicy(StrEnum):
    """Selects how a model that supports item-level MM encoder scheduling runs its encoder.

    Ignored for models that do not support it (they always use legacy inline
    encode).
    """

    DISABLED = "DISABLED"
    """Legacy inline encode: the encoder runs inside the model forward, not as
    a separately scheduled step. Item scheduling and its byte budget are off."""

    DEFAULT = "DEFAULT"
    """Item scheduling (``MultimodalScheduler``): the executor encodes atomic
    MM items as a separate, budgeted step before prefill."""

    EAGER = "EAGER"
    """Item scheduling that advances encoder work for active requests before
    LLM capacity filtering (``MultimodalEagerEncoderScheduler``)."""


# Public attention backends a multimodal encoder can select.
EncoderAttentionBackend = Literal["VANILLA", "TRTLLM", "FLASHINFER"]


class MultimodalConfig(StrictBaseModel):
    """Multimodal model configuration."""

    vision_gpu_normalize: bool = Field(
        default=False,
        description=
        ("Normalize supported uint8 vision inputs on the GPU instead of the CPU. "
         "Applies only to models that opt in and whose processors preserve "
         "the required normalization settings and pixel layout. Unsupported "
         "inputs keep the existing CPU preprocessing path. False (default) "
         "disables GPU normalization."),
        status="prototype",
    )

    encoder_attention_backend: dict[str, EncoderAttentionBackend] | None = Field(
        default=None,
        description=
        ("TensorRT-LLM attention backend for each logical multimodal encoder, "
         "for example {'vision': 'FLASHINFER'}. Public values are VANILLA, TRTLLM, "
         "and FLASHINFER. Image and video share the vision encoder. Only encoders "
         "using TensorRT-LLM Attention support this option; encoders using fixed "
         "attention reject overrides at initialization. Omitted entries retain "
         "their model-specific defaults and the language model's attn_backend "
         "is unchanged. Unsupported encoders or backends raise an error."),
        status="prototype",
        telemetry=False,
    )

    encoder_data_parallel_size: PositiveInt | None = Field(
        default=None,
        description=
        ("Number of multimodal encoder replicas within the LLM tensor-parallel "
         "group. None preserves the model's existing encoder parallelism. An "
         "explicit value divides the group into this many replicas, each using "
         "tensor parallelism over tensor_parallel_size / encoder_data_parallel_size "
         "ranks, independently of LLM attention DP. Requires pipeline- and "
         "context-parallel sizes of 1."),
        status="prototype",
    )

    encoder_cuda_graph: dict[str, MultimodalEncoderCudaGraphConfig] | None = Field(
        default=None,
        description=
        ("CUDA graph capture for multimodal encoders, keyed by modality name. "
         "This config is not applied automatically - each model must read "
         "`model_config.multimodal_config.encoder_cuda_graph` and implement capture + replay "
         "via `MultimodalEncoderCudaGraphRunner` (see "
         "`tensorrt_llm/_torch/models/multimodal_encoder_graph.py`)."),
        status="prototype",
    )

    encoder_side_stream_max_ahead: NonNegativeInt = Field(
        default=0,
        description=
        ("Maximum number of pending multimodal requests whose encoder work can be prefetched "
         "on a side CUDA stream ahead of admission. 0 disables side-stream prefetch. "
         "Incompatible with encoder_cuda_graph because graph replay uses static buffers. "
         "Can be combined with encoder_cache_max_bytes; the two memory limits are additive."
         ),
        status="prototype",
    )

    encoder_cache_max_bytes: NonNegativeInt = Field(
        default=134_217_728,  # 128 MiB.
        description=
        ("Target capacity in bytes for reusable multimodal encoder embeddings; "
         "0 disables cross-request reuse. The capacity applies per rank; ranks "
         "do not share a cache. With item scheduling, encoder outputs "
         "still use the model-owned cache and its capacity is at least one legal "
         "encoder iteration; this value can make that cache larger. String values "
         "such as '512MB' and '1GiB' use binary units. Both inline encoding and "
         "item scheduling cache individual items, including those of "
         "mixed-modality requests. "
         "Compatible with side-stream prefetch, which requires inline encoding "
         "(item scheduling rejects it)."),
        status="prototype",
    )

    encoder_scheduling_policy: MultimodalEncoderSchedulingPolicy = Field(
        default=MultimodalEncoderSchedulingPolicy.DEFAULT,
        description=(
            "MM encoder scheduling policy for models that support item-level "
            "encoder scheduling. DISABLED: legacy inline encode (item "
            "scheduling and its byte budget off). DEFAULT: item scheduling. "
            "EAGER: item scheduling that advances encoder work for active "
            "requests before LLM capacity filtering. Ignored for models that "
            "do not support item scheduling. Item scheduling does not support "
            "pipeline parallelism yet: with pipeline_parallel_size > 1, "
            "DEFAULT (explicit or unset) logs a warning and falls back to "
            "legacy inline encode, while EAGER raises an error."),
        status="prototype",
    )

    video_pruning_rate: Optional[float] = Field(
        default=None,
        ge=0.0,
        lt=1.0,
        description=
        ("Pruning rate for video frames in multimodal models for Efficient Video Sampling (EVS). "
         "NOTE: this is currently only implemented in nemotron multimodal models. "
         "None (default) disables EVS, values in [0, 1) enable pruning."),
        status="prototype",
    )

    @field_validator('encoder_cache_max_bytes', mode='before')
    @classmethod
    def parse_encoder_cache_max_bytes(cls, value):
        return _parse_binary_byte_string(value)

    @field_validator('encoder_attention_backend', mode='before')
    @classmethod
    def normalize_encoder_attention_backend(cls, value: object) -> object:
        if isinstance(value, dict):
            return {
                name: backend.upper() if isinstance(backend, str) else backend
                for name, backend in value.items()
            }
        return value

    @model_validator(mode='after')
    def validate_encoder_optimization_compatibility(self) -> 'MultimodalConfig':
        if (self.encoder_cuda_graph is not None
                and self.encoder_side_stream_max_ahead > 0):
            raise ValueError(
                "multimodal_config.encoder_cuda_graph and "
                "multimodal_config.encoder_side_stream_max_ahead > 0 are "
                "mutually exclusive. Disable side-stream MM prefetch or "
                "disable MM encoder CUDA graphs.")
        # VANILLA derives segment boundaries on the host, so graph replay
        # would reuse the captured ones. Image and video share `vision`.
        graph_encoders = {
            "vision" if name in ("image", "video") else name
            for name in self.encoder_cuda_graph or ()
        }
        vanilla_graph_encoders = sorted(
            encoder for encoder, backend in (
                self.encoder_attention_backend or {}).items()
            if backend == "VANILLA" and encoder in graph_encoders)
        if vanilla_graph_encoders:
            raise ValueError(
                "multimodal_config.encoder_attention_backend selects VANILLA "
                f"for {vanilla_graph_encoders}, which does not support "
                "multimodal_config.encoder_cuda_graph. Select TRTLLM or "
                "FLASHINFER, or disable CUDA graphs for that encoder.")
        return self


class GuidedDecodingConfig(StrictBaseModel):

    class GuidedDecodingBackend(Enum):
        XGRAMMAR = 0
        LLGUIDANCE = 1

    backend: GuidedDecodingBackend = Field(
        default=GuidedDecodingBackend.XGRAMMAR,
        description="The backend for guided decoding config.")
    encoded_vocab: Optional[List[Union[str, bytes]]] = Field(
        default=None,
        description=
        "The encoded vocab for guided decoding config: each token's text, or "
        "its raw bytes for tokenizers whose tokens need not be valid UTF-8.")
    tokenizer_str: Optional[str] = Field(
        default=None,
        description="The tokenizer string for guided decoding config.")
    vocab_type: Optional[Literal["raw", "byte_fallback", "byte_level"]] = Field(
        default=None,
        description=
        "How encoded_vocab spells tokens (xgrammar VocabType) when no "
        "tokenizer_str is given to detect it from. Defaults to raw.")
    stop_token_ids: Optional[List[int]] = Field(
        default=None,
        description="The stop token ids for guided decoding config.")


class SparseKvCacheOffloadConfig(StrictBaseModel):
    """Memory sizing for sparse attention KV cache offload.

    With offload, the KV history a sparse attention layer selects from lives in
    host memory, and each request keeps a GPU cache of the units its selections
    name.
    """
    gpu_cache_factor: Optional[float] = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        status="prototype",
        description=
        "GPU cache size per request in multiples of the units selected by all query "
        "tokens in one decode step. A factor of 1 holds their selections and the units "
        "being written, rounded up to whole pages. With MTP, startup rejects a cache "
        "that cannot hold every query's selections and in-flight writes even when the "
        "selections are disjoint. A factor below 1 can fit if page rounding supplies "
        "the remaining entries. "
        "Larger values retain more history between steps. When unset, single-query "
        "decode retains two selections and multi-query decode retains one per query "
        "token. Multi-query decode caps "
        "retention at the device resolve limit.")
    host_history_size: Optional[NonNegativeInt] = Field(
        default=None,
        status="prototype",
        description=
        "Pinned host memory in bytes, per rank, for offloaded attention history "
        "and the staging buffers that publish it to the GPU. The KV cache "
        "manager holds the history pools within it, beside the GPU KV cache "
        "quota, which it does not lower; a size too small for the batches the "
        "manager must always hold, such as one max_seq_len request, is "
        "rejected. It is separate from kv_cache_config.host_cache_size, the "
        "host tier that evicted KV cache pages move to, and the two together "
        "must fit this rank's share of available host memory and the "
        "pinned-memory limit. When unset, the history pools come first: they "
        "may take the host memory automatic sizing may pin, beside the staging "
        "buffers and, unless kv_cache_config.host_cache_size or a disk tier is "
        "set, room in the host tier for one max_seq_len request. Either way it "
        "is an upper bound: the history pools share their slot count with the "
        "GPU KV cache pools, so they pin only what the GPU quota's slots pair "
        "with. When unset, the automatic host tier takes the host memory they "
        "leave, up to the GPU KV cache quota.")


class BaseSparseAttentionConfig(StrictBaseModel):
    """Configuration for sparse attention."""
    algorithm: str

    uses_dense_kv_cache: ClassVar[bool] = False
    """Whether the algorithm changes only the attention kernel and keeps the
    dense KV cache, so it gets the KV cache manager a dense model would get."""

    def supports_backend(self, backend: str) -> bool:
        """Override if the sparse attention algorithm does not support
        a subset of the possible backends.
        """
        return True

    def get_kv_cache_offload_config(
            self) -> Optional[SparseKvCacheOffloadConfig]:
        """Return the KV cache offload sizing, or None without offload.

        Override in algorithms that can offload attention history to host memory.
        """
        return None

    def to_sparse_params(self, **kwargs):
        """Lower user-facing config into SparseParams."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement SparseParams lowering.")

    def to_sparse_metadata_params(self, **kwargs):
        """Lower user-facing config into SparseMetadataParams."""
        return None

    def _resolve_checkpoint_defaults(
        self,
        pretrained_config: object,
    ) -> "BaseSparseAttentionConfig":
        """Return a runtime copy with checkpoint-derived fields populated."""
        return self


class _SparseKvCacheOffloadConfigMixin(StrictBaseModel):
    """Sizing and validation shared by backends with host-backed sparse history."""

    enable_kv_cache_offload: bool = Field(
        default=False,
        description=
        "Offload the KV history sparse attention selects from to host memory "
        "with KV cache manager V2: the MLA latent cache for DeepSeek sparse "
        "attention, the ratio-4 compressed cache for DeepSeek-V4, or the sparse "
        "layers' main K/V for MiniMax-M3. Each decode step fetches the units the "
        "indexer selects into a per-request GPU cache; index keys, sliding-window "
        "and other resident caches remain on GPU. Requires single-beam decode on "
        "a generation-only worker. DSA and DeepSeek-V4 also support fixed-length "
        "one-model MTP-Eagle. MiniMax-M3 requires single-token decode.",
        status="prototype",
    )
    kv_cache_offload_config: SparseKvCacheOffloadConfig = Field(
        default_factory=SparseKvCacheOffloadConfig,
        description=
        "GPU cache and host history sizing when enable_kv_cache_offload is enabled.",
        status="prototype",
    )

    @model_validator(mode="after")
    def _validate_offload_sizing(self) -> "_SparseKvCacheOffloadConfigMixin":
        sizing = self.kv_cache_offload_config
        # Serialized single-query configurations can carry their default factor of two.
        if not self.enable_kv_cache_offload and (
                sizing.gpu_cache_factor not in (None, 2.0)
                or sizing.host_history_size is not None):
            raise ValueError(
                "kv_cache_offload_config requires enable_kv_cache_offload=True."
            )
        return self

    def get_kv_cache_offload_config(
            self) -> Optional[SparseKvCacheOffloadConfig]:
        return self.kv_cache_offload_config if self.enable_kv_cache_offload else None


class SeqLenAwareSparseAttentionConfig(BaseSparseAttentionConfig):
    """Sparse attention config with sequence-length dependent behavior."""

    seq_len_threshold: Optional[int] = Field(
        default=None,
        description=
        "The sequence length threshold for separating short and long sequences."
    )

    def get_indices_block_size(self) -> int:
        return 1

    def needs_separate_short_long_cuda_graphs(self) -> bool:
        """Whether to capture separate CUDA graphs for short and long sequences."""
        return False


class QSASparseAttentionConfig(SeqLenAwareSparseAttentionConfig):
    """Configuration for QSA compressed query-selected attention."""

    algorithm: Literal["qsa"] = Field(
        default="qsa",
        description="Select QSA compressed query-selected sparse attention.",
    )
    seq_len_threshold: Optional[int] = Field(
        default=None,
        gt=0,
        description=(
            "The sequence length threshold separating dense and QSA attention. "
            "When omitted, it is resolved to token_topk after checkpoint "
            "geometry is loaded; an explicit value below token_topk is raised "
            "to token_topk because it cannot reduce attention work."),
    )
    enable_heuristic_topk: bool = Field(
        default=False,
        description=
        "Whether to enable the Guess-Verify-Refine (GVR) Top-K for the QSA "
        "indexer instead of the exact radix Top-K. QSA dispatches only the "
        "hint-free self-sampling engine, which requires Blackwell (SM100/103), "
        "the CUTLASS DSL, a compressed-group budget "
        "(indexer_budget / indexer_compress_ratio) in {512, 1024, 2048}, and "
        "an indexer_compress_ratio of 4. Falls back to the exact radix "
        "Top-K with a one-time warning when the prerequisites are not met.")
    index_share_for_mtp_iteration: Optional[bool] = Field(
        default=None,
        status="prototype",
        description=
        "Whether the MTP draft loop reuses the indexer selection captured by "
        "its draft-extend pass instead of re-running the indexer on every "
        "draft decode step. The query advances by at most max_draft_len "
        "positions, so the captured ranking is the one the indexer would "
        "recompute; compressed groups that complete during the loop are "
        "appended at lookup. When omitted, the checkpoint config supplies the "
        "value, defaulting to off.")
    # Index projection dimensions, compression, and selection budget are part
    # of the checkpoint contract rather than serving-time tuning knobs.
    _resolved_params: Optional["QSASparseParams"] = PrivateAttr(default=None)

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    def get_indices_block_size(self) -> int:
        """Expanded QSA selections address individual tokens, not cache blocks."""
        return 1

    def needs_separate_short_long_cuda_graphs(self) -> bool:
        """Capture distinct dense and sparse decode graph families."""
        return True

    def _resolve_checkpoint_defaults(
        self,
        pretrained_config: object,
    ) -> "QSASparseAttentionConfig":
        """Populate geometry before cache allocation and graph capture."""
        params = self.to_sparse_params(pretrained_config=pretrained_config)
        resolved = self.model_copy(
            update={
                "seq_len_threshold": params.dense_seq_len_threshold,
            })
        resolved._resolved_params = params
        return resolved

    @staticmethod
    def _checkpoint_value(pretrained_config: object,
                          checkpoint_name: str) -> int:
        checkpoint_value = getattr(pretrained_config, checkpoint_name, None)
        if checkpoint_value is not None:
            return int(checkpoint_value)
        raise ValueError(
            f"QSA requires {checkpoint_name!r} in the checkpoint config")

    def to_sparse_params(self, **kwargs: object) -> "QSASparseParams":
        from tensorrt_llm._torch.attention.backends.sparse.qsa import \
            QSASparseParams

        pretrained_config = kwargs.get("pretrained_config")
        if pretrained_config is None:
            if isinstance(self._resolved_params, QSASparseParams):
                return self._resolved_params
            raise ValueError(
                "QSA sparse geometry must be resolved from a checkpoint config")
        token_topk = self._checkpoint_value(pretrained_config, "indexer_budget")
        seq_len_threshold = (token_topk if self.seq_len_threshold is None else
                             int(self.seq_len_threshold))
        return QSASparseParams(
            index_n_heads=self._checkpoint_value(pretrained_config,
                                                 "indexer_n_heads"),
            index_kv_heads=self._checkpoint_value(pretrained_config,
                                                  "indexer_kv_heads"),
            index_head_dim=self._checkpoint_value(pretrained_config,
                                                  "indexer_head_dim"),
            token_topk=token_topk,
            compress_ratio=self._checkpoint_value(pretrained_config,
                                                  "indexer_compress_ratio"),
            seq_len_threshold=seq_len_threshold,
            enable_heuristic_topk=self.enable_heuristic_topk,
            mtp_index_share=self._mtp_index_share(pretrained_config),
        )

    def _mtp_index_share(self, pretrained_config: object) -> bool:
        """Resolve the draft-loop index-share opt-in from config or checkpoint."""
        if self.index_share_for_mtp_iteration is not None:
            return bool(self.index_share_for_mtp_iteration)
        return bool(
            getattr(pretrained_config, "index_share_for_mtp_iteration", False))

    def to_sparse_metadata_params(
            self, **kwargs: object) -> "QSASparseMetadataParams":
        from tensorrt_llm._torch.attention.backends.sparse.qsa import \
            QSASparseMetadataParams

        params = self.to_sparse_params(**kwargs)
        return QSASparseMetadataParams(
            token_topk=params.token_topk,
            compress_ratio=params.compress_ratio,
            mtp_index_share=params.mtp_index_share,
        )


class MiniMaxM3SparseAttentionConfig(_SparseKvCacheOffloadConfigMixin,
                                     BaseSparseAttentionConfig):
    """Configuration for MiniMax-M3 block-sparse attention.

    Drives the two-step sparse attention used by MiniMax-M3 layers 3..N:

      1. An index attention branch projects a per-head Q vector and a single
         replicated K vector, scores main K/V cache blocks, and selects the
         top-k blocks per (num_kv_heads, q_token) pair, with init_blocks forced
         at the head and local_blocks forced at the tail.
      2. A sparse GQA attention runs only over the selected blocks.

    At runtime one of the MiniMax-M3 sparse attention backends under
    tensorrt_llm._torch.attention.backends.sparse.minimax_m3 is selected. The
    chosen backend runs on top of a MiniMaxM3KVCacheManagerV2 that allocates a
    paged side index-K cache of shape [num_slots, 1, sparse_index_dim] parallel
    to the main K/V cache. The M3 checkpoint sets disable_index_value=True on
    every sparse layer, so no index V cache is allocated.
    """

    algorithm: Literal["minimax_m3"] = "minimax_m3"
    sparse_num_index_heads: PositiveInt = Field(
        default=4,
        description=
        "Global checkpoint index-attention head count. Index heads shard with "
        "their KV-head groups in both separate and fused projections.",
    )
    sparse_index_dim: int = Field(
        default=128,
        gt=0,
        description="Per-head index Q/K dimension.",
    )
    sparse_block_size: int = Field(
        default=128,
        description="Block size used by per-block scoring + top-k selection.",
    )
    sparse_topk_blocks: int = Field(
        default=16,
        description="Number of top-k blocks per (kv_head, q_token).")
    sparse_init_blocks: int = Field(
        default=0,
        description=
        "Number of leading blocks forced into the top-k regardless of score.",
    )
    sparse_local_blocks: int = Field(
        default=1,
        description=
        "Number of trailing blocks forced into the top-k regardless of score.",
    )
    sparse_score_type: Literal["max"] = Field(
        default="max",
        description="Per-block score reduction; the M3 checkpoint sets 'max'.",
    )
    sparse_disable_index_value: bool = Field(
        default=True,
        description="If True, skip the index V branch (M3 checkpoint default).",
    )
    indexer_kv_dtype: Literal["bf16", "fp8", "nvfp4"] = Field(
        default="bf16",
        description=
        "Storage and score-compute dtype for normalized index Q/K. 'fp8' uses "
        "unscaled E4M3 values with FP32 score accumulation and is supported only "
        "by the MSA implementation. 'nvfp4' stores index-K as packed NVFP4 pages "
        "(E2M1 with E4M3 16-element scales, no global scale; 72 bytes per token "
        "instead of 128) with E4M3 index-Q: decode scores the pages directly, "
        "prefill dequantizes them to E4M3 first. It is not exact against 'fp8' "
        "(it changes which blocks are selected). It is supported only by the "
        "MiniMax-M3.1-Flash Modeling V2 targets on the MSA implementation.",
        status="prototype",
    )
    fuse_qkv_index_projection: bool = Field(
        default=False,
        description=
        "Fuse Q/K/V and index-Q/index-K into one quantized projection. Index-Q "
        "is sharded with the KV heads and index-K is replicated. MSA batches "
        "also use a horizontal norm/RoPE/cache-insertion producer for prefill, "
        "mixed, and CUDA-graph decode execution. The MiniMax-M3-specific path "
        "requires the MSA implementation, indexer_kv_dtype='fp8' or 'nvfp4', and an FP8 "
        "or NVFP4 main KV cache. With enable_kv_cache_offload, layers with an "
        "NVFP4 main KV cache skip the producer and run the unfused norm, RoPE "
        "and cache writes.",
        status="prototype",
    )
    num_attention_heads: Optional[int] = Field(
        default=None,
        description=
        "Global number of attention (query) heads. When unset, it falls back "
        "to pretrained_config.num_attention_heads.",
    )
    num_key_value_heads: Optional[int] = Field(
        default=None,
        description=
        "Global number of key/value heads. When unset, it falls back to "
        "pretrained_config.num_key_value_heads, then to num_attention_heads.",
    )
    implementation: Literal["triton", "msa"] = Field(
        default="triton",
        description=
        "Sparse attention implementation: 'triton' legacy reference (default) "
        "or the recommended 'msa' backend. MSA requires an SM100 or SM103 GPU, "
        "the fmha_sm100 package, and sparse_block_size == 128. NVFP4 KV cache "
        "requires 'msa'; it uses MSA prefill and Triton sparse decode kernels.",
        status="prototype",
    )

    @model_validator(mode="after")
    def _validate_msa_configuration(self):
        if self.enable_kv_cache_offload:
            factor = self.kv_cache_offload_config.gpu_cache_factor
            if factor is not None and factor < 1:
                raise ValueError(
                    "gpu_cache_factor below 1 requires MTP with draft length >= 1."
                )
            if self.implementation != "msa":
                raise ValueError(
                    "MiniMax-M3 KV cache offload requires implementation='msa'."
                )
            if not self.sparse_disable_index_value:
                raise ValueError(
                    "MiniMax-M3 KV cache offload requires sparse_disable_index_value=True."
                )
            if self.sparse_topk_blocks != 16:
                raise ValueError(
                    "MiniMax-M3 KV cache offload requires sparse_topk_blocks=16, "
                    "the only value the 'msa' implementation supports; got "
                    f"{self.sparse_topk_blocks}.")
        if self.implementation == "msa" and self.sparse_block_size != 128:
            raise ValueError(
                "MiniMax-M3 'msa' implementation requires sparse_block_size == "
                f"128, got {self.sparse_block_size}.")
        if self.indexer_kv_dtype == "fp8" and self.implementation != "msa":
            raise ValueError(
                "MiniMax-M3 indexer_kv_dtype='fp8' currently requires the "
                "'msa' implementation.")
        if self.indexer_kv_dtype == "fp8" and not self.sparse_disable_index_value:
            raise ValueError("MiniMax-M3 indexer_kv_dtype='fp8' requires "
                             "sparse_disable_index_value=True.")
        if self.indexer_kv_dtype == "nvfp4" and not (
                self.fuse_qkv_index_projection
                and self.sparse_disable_index_value):
            raise ValueError("MiniMax-M3 indexer_kv_dtype='nvfp4' requires "
                             "fuse_qkv_index_projection=True and "
                             "sparse_disable_index_value=True.")
        if self.fuse_qkv_index_projection and self.implementation != "msa":
            raise ValueError(
                "MiniMax-M3 fuse_qkv_index_projection=True currently requires "
                "the 'msa' implementation.")
        if self.fuse_qkv_index_projection and self.indexer_kv_dtype not in (
                "fp8", "nvfp4"):
            raise ValueError(
                "MiniMax-M3 fuse_qkv_index_projection=True currently requires "
                "indexer_kv_dtype='fp8' or 'nvfp4'.")
        return self

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    def get_indices_block_size(self) -> int:
        return self.sparse_block_size

    def to_sparse_params(self, **kwargs):
        from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.common import \
            MiniMaxM3SparseParams

        return MiniMaxM3SparseParams(
            num_index_heads=self.sparse_num_index_heads,
            global_num_kv_heads=(
                self.to_sparse_metadata_params(**kwargs).global_num_kv_heads
                or None),
            sparse_index_dim=self.sparse_index_dim,
            block_size=self.sparse_block_size,
            topk=self.sparse_topk_blocks,
            init_blocks=self.sparse_init_blocks,
            local_blocks=self.sparse_local_blocks,
            score_type=self.sparse_score_type,
            disable_index_value=self.sparse_disable_index_value,
            implementation=self.implementation,
            indexer_kv_dtype=self.indexer_kv_dtype,
            fuse_qkv_index_projection=self.fuse_qkv_index_projection,
        )

    def to_sparse_metadata_params(self, **kwargs):
        """Lower into MiniMaxM3SparseMetadataParams for the attention metadata.

        Head counts resolve as this config, then pretrained_config, then a
        default; num_key_value_heads falls back to num_attention_heads. Setting
        them on the config lets tests skip building a pretrained_config.
        """
        from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.common import \
            MiniMaxM3SparseMetadataParams

        pretrained_config = kwargs.get("pretrained_config", None)

        def _value(name: str, default=None):
            value = getattr(self, name)
            if value is not None:
                return value
            if pretrained_config is not None:
                return getattr(pretrained_config, name, default)
            return default

        num_attention_heads = int(_value("num_attention_heads", 0))
        num_kv_heads = int(_value("num_key_value_heads", num_attention_heads))
        return MiniMaxM3SparseMetadataParams(
            global_num_q_heads=num_attention_heads,
            global_num_kv_heads=num_kv_heads,
            num_index_heads=self.sparse_num_index_heads,
            topk=self.sparse_topk_blocks,
        )


class RocketSparseAttentionConfig(SeqLenAwareSparseAttentionConfig):
    """Configuration for RocketKV sparse attention."""
    algorithm: Literal["rocket"] = Field(default="rocket")
    window_size: Optional[int] = Field(
        default=32, description="The window size for RocketKV.")
    kernel_size: Optional[int] = Field(
        default=63, description="The kernel size for RocketKV.")
    topr: Optional[Union[int, float]] = Field(default=128, description="Top-r")
    topk: Optional[int] = Field(default=64, description="Top-k")
    prompt_budget: Optional[int] = Field(default=2048,
                                         description="Prompt budget")
    page_size: Optional[int] = Field(default=4, description="Page size")
    kt_cache_dtype: Optional[str] = Field(default='float8_e5m2',
                                          choices=['bfloat16', 'float8_e5m2'],
                                          description="KT cache dtype",
                                          telemetry=TelemetryField.categorical(
                                              'bfloat16', 'float8_e5m2'))

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    def get_indices_block_size(self) -> int:
        return self.page_size

    def to_sparse_params(self, **kwargs):
        from tensorrt_llm._torch.attention.backends.sparse.rocket import \
            RocketKVParams

        def _value(name: str, default):
            value = getattr(self, name)
            return default if value is None else value

        return RocketKVParams(
            window_size=_value("window_size", 32),
            kernel_size=_value("kernel_size", 63),
            topr=_value("topr", 128),
            topk=_value("topk", 64),
            prompt_budget=_value("prompt_budget", 2048),
            page_size=_value("page_size", 4),
            kt_cache_dtype=_value("kt_cache_dtype", "float8_e5m2"),
        )

    def to_sparse_metadata_params(self, **kwargs):
        from tensorrt_llm._torch.attention.backends.sparse.rocket import \
            RocketKVMetadataParams

        def _value(name: str, default):
            value = getattr(self, name)
            return default if value is None else value

        return RocketKVMetadataParams(
            prompt_budget=_value("prompt_budget", 2048),
            window_size=_value("window_size", 32),
            page_size=_value("page_size", 4),
            topk=_value("topk", 64),
        )


class DeepSeekSparseAttentionConfig(_SparseKvCacheOffloadConfigMixin,
                                    SeqLenAwareSparseAttentionConfig):
    """Configuration for DeepSeek Sparse Attention."""
    algorithm: Literal["dsa"] = Field(default="dsa")
    index_n_heads: Optional[int] = Field(
        default=None, description="The number of heads for the indexer.")
    index_head_dim: Optional[int] = Field(
        default=None, description="The dimension of the indexer heads.")
    index_topk: Optional[int] = Field(default=None,
                                      description="The topk for the indexer.")
    indexer_max_chunk_size: Optional[int] = Field(
        default=None, description="The maximum chunk size for the indexer.")
    skip_indexer_for_short_seqs: bool = Field(
        default=True,
        description=
        "Whether to skip the MQA and Top-K in the indexer for short sequences.")
    use_cute_dsl_topk: bool = Field(
        default=False,
        description=
        "Whether to use CuTE DSL top-k kernel instead of the CUDA C++ indexer_topk_decode."
    )
    use_cute_dsl_paged_mqa_logits: bool = Field(
        default=True,
        description=
        "Whether to use the CuTe DSL paged MQA logits kernel on SM100-family "
        "GPUs instead of C++ DeepGEMM. Falls back to DeepGEMM off the SM100 "
        "family or when the cutlass-dsl package is missing.")
    q_split_threshold: int = Field(
        default=8192,
        description=
        "If number of packed tokens in prefill chunk exceeds this threshold, \
            q tokens will be evenly distributed across ranks for indexer computation. \
            If negative, q split will always be disabled.")
    indexer_rope_interleave: bool = Field(
        default=False,
        description="Whether to use interleaved RoPE layout for the indexer.")
    enable_heuristic_topk: bool = Field(
        default=False,
        description=
        "Whether to enable Guess-Verify-Refine (GVR) Top-K for the DSA decode "
        "indexer instead of the exact insertion/radix Top-K path. Currently "
        "supported for index_topk ∈ {512, 1024, 2048} on Blackwell (SM100+), "
        "with compress_ratio ∈ {1, 4} (DSv3.2 + DSv4 indexers). Falls back to "
        "the production insertion/radix Top-K path when prerequisites are not "
        "met. `use_self_sampling_topk` selects the GVR engine generation.")
    use_self_sampling_topk: bool = Field(
        default=True,
        description=
        "Select the GVR engine generation when enable_heuristic_topk is set: "
        "True (default) runs the hint-free self-sampling engine, which derives "
        "its search bracket from the current row and keeps no cross-step "
        "state; False runs the temporal-hint engines, which reuse the "
        "previous decode step's Top-K indices as hints. Ignored when "
        "enable_heuristic_topk is False.")
    use_gvr_emission: bool = Field(
        default=False,
        description=
        "Enable the emission-assisted block-skip optimization for the "
        "temporal-hint GVR engine. When set, the FP4 indexer epilogue emits "
        "per-block max logits so the GVR Top-K can skip whole blocks. Only "
        "takes effect with enable_heuristic_topk=True, use_self_sampling_topk="
        "False, and the FP4 paged-MQA-logits path; ignored otherwise. The "
        "self-sampling engine derives its bracket from the current row and "
        "does not use emission.")
    gvr_deterministic_topk: bool = Field(
        default=False,
        description=
        "Make the self-sampling GVR Top-K deterministic: the selected index "
        "set is {score > tau} plus the smallest indices among the ties at tau, "
        "and the output order is a fixed function of the input (decode and "
        "prefill). Costs about 0.2-3 us per Top-K launch. Only takes effect "
        "with enable_heuristic_topk=True and use_self_sampling_topk=True; "
        "ignored otherwise.")
    indexer_k_dtype: Literal["fp8", "fp4"] = Field(
        default="fp8",
        description=
        "Data type used for the indexer K cache. `fp8` stores one FP8 E4M3 "
        "byte per element with a per-128 float32 scale; `fp4` packs two FP4 "
        "E2M1 codes per byte with a per-32 UE8M0 exponent, halving the "
        "per-token indexer K footprint (132 B to 68 B at index_head_dim=128). "
        "`fp4` requires Blackwell+ (SM>=100) at runtime and "
        "index_head_dim=128.",
    )
    index_share_for_mtp_iteration: Optional[bool] = Field(
        default=None,
        status="prototype",
        description=
        "Reuse the indexer Top-K across MTP draft steps instead of recomputing "
        "it each step. Defaults to the model's HF config value.")

    @model_validator(mode="after")
    def _validate_kv_cache_offload(self) -> "DeepSeekSparseAttentionConfig":
        """Reject a non-positive top-k with offload; the shared mixin checks the sizing.

        ``index_topk`` may still be None here; the checkpoint fills it later.
        """
        if self.enable_kv_cache_offload:
            if self.index_topk is not None and self.index_topk <= 0:
                raise ValueError(
                    "KV cache offload requires a positive index_topk.")
        return self

    @model_validator(mode="after")
    def _validate_indexer_k_dtype(self):
        """Reject fp4 on pre-Blackwell or non-128 index_head_dim.

        DeepGEMM's fp8_fp4_mqa_logits / fp8_fp4_paged_mqa_logits kernels
        require SM>=100, and invokeFusedCatFp4 hard-asserts head_dim==128.
        Surface explicitly requested invalid configs as Pydantic errors so
        they fail fast instead of with a cryptic kernel-launch failure. The
        DeepSeek-V4 default falls back to fp8 on pre-Blackwell GPUs.

        The SM check is skipped when CUDA is unavailable (config
        construction on CPU-only hosts or at doc-gen time), leaving the
        runtime kernel assertion as the final line of defense.
        """
        if self.indexer_k_dtype == "fp4":
            if self.index_head_dim is not None and self.index_head_dim != 128:
                raise ValueError(
                    f"indexer_k_dtype='fp4' requires index_head_dim=128, "
                    f"got {self.index_head_dim}. Set indexer_k_dtype='fp8' "
                    f"for non-128 indexer head dims.")
            if torch.cuda.is_available():
                from tensorrt_llm._utils import get_sm_version
                sm = get_sm_version()
                if sm < 100:
                    if 'indexer_k_dtype' not in self.model_fields_set:
                        logger.warning(
                            "DeepSeek-V4 defaults indexer_k_dtype to 'fp4', "
                            f"but the current device is SM{sm}; falling back "
                            "to 'fp8'.")
                        self.indexer_k_dtype = "fp8"
                    else:
                        raise ValueError(
                            f"indexer_k_dtype='fp4' requires SM>=100 "
                            f"(Blackwell); current device is SM{sm}. Set "
                            f"indexer_k_dtype='fp8' for non-Blackwell GPUs.")
        return self

    @model_validator(mode="after")
    def _warn_heuristic_topk_unsupported(self):
        """Warn when GVR Top-K cannot accelerate the configured index_topk.

        This warning does not reject the configuration.

        The C++ ``indexer_topk_decode`` dispatcher silently falls back to the
        radix Top-K path for unsupported K, so without this warning a user may
        believe GVR is active when it is not. ``index_topk`` may still be None
        here (it is filled from the checkpoint later), so only validate
        concrete values.
        """
        supported_topk = (512, 1024, 2048)
        if (self.enable_heuristic_topk and self.index_topk is not None
                and self.index_topk not in supported_topk):
            logger.warning(
                f"enable_heuristic_topk=True but index_topk={self.index_topk} "
                f"is not in the GVR-supported set {supported_topk}; the indexer "
                f"will silently fall back to the radix Top-K path. Set "
                f"index_topk to one of {supported_topk} to use GVR.")
        return self

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    def needs_separate_short_long_cuda_graphs(self) -> bool:
        """Whether to capture separate CUDA graphs for short and long sequences.
        Use seq_len_threshold to determine the threshold for separating short and long sequences.
        """
        self.seq_len_threshold = self.index_topk
        return self.skip_indexer_for_short_seqs

    @staticmethod
    def _is_full_indexer_layer(pretrained_config, layer_idx) -> bool:
        """Whether a DSA layer runs its own indexer ("full") or reuses the
        previous full layer's top-k ("shared") -- cross-layer indexer sharing.

        Resolved from the HF config: index_topk_pattern, else
        index_topk_freq/index_skip_topk_offset. The MTP/nextn layer
        (>= num_hidden_layers) is always full. Defaults to full (a dense
        per-layer indexer, e.g. DeepSeek-V3.2).
        """
        if pretrained_config is None or layer_idx is None:
            return True
        n = getattr(pretrained_config, "num_hidden_layers", None)
        if n is not None and layer_idx >= n:
            return True  # MTP/nextn layer
        pattern = getattr(pretrained_config, "index_topk_pattern", None)
        if pattern is not None:
            is_full = not (layer_idx < len(pattern)
                           and str(pattern[layer_idx]).upper() == "S")
        else:
            freq = max(getattr(pretrained_config, "index_topk_freq", 1) or 1, 1)
            offset = getattr(pretrained_config, "index_skip_topk_offset", 2)
            is_full = (max(layer_idx - offset + 1, 0) % freq) == 0
        if layer_idx == 0 and not is_full:
            logger.warning(
                "DSA layer 0 resolved to 'shared' but has no prior full layer's "
                "top-k to reuse; forcing it to 'full'. Check index_topk_pattern."
            )
            is_full = True
        return is_full

    def to_sparse_params(self, **kwargs):
        from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAParams

        pretrained_config = kwargs.get("pretrained_config", None)

        def _value(name: str, default=None):
            value = getattr(self, name)
            if value is not None:
                return value
            if pretrained_config is not None:
                return getattr(pretrained_config, name, default)
            return default

        return DSAParams(
            index_n_heads=_value("index_n_heads"),
            index_head_dim=_value("index_head_dim"),
            index_topk=_value("index_topk"),
            indexer_max_chunk_size=self.indexer_max_chunk_size,
            skip_indexer_for_short_seqs=self.skip_indexer_for_short_seqs,
            use_cute_dsl_topk=self.use_cute_dsl_topk,
            use_cute_dsl_paged_mqa_logits=self.use_cute_dsl_paged_mqa_logits,
            q_split_threshold=self.q_split_threshold,
            indexer_rope_interleave=self.indexer_rope_interleave,
            enable_heuristic_topk=self.enable_heuristic_topk,
            use_self_sampling_topk=self.use_self_sampling_topk,
            use_gvr_emission=self.use_gvr_emission,
            gvr_deterministic_topk=self.gvr_deterministic_topk,
            indexer_k_dtype=self.indexer_k_dtype,
            is_full_indexer_layer=self._is_full_indexer_layer(
                pretrained_config, kwargs.get("layer_idx")),
            mtp_index_share=bool(_value("index_share_for_mtp_iteration",
                                        False)),
            enable_kv_cache_offload=self.enable_kv_cache_offload,
        )

    def to_sparse_metadata_params(self, **kwargs):
        from tensorrt_llm._torch.attention.backends.sparse.dsa import \
            DSAMetadataParams

        pretrained_config = kwargs.get("pretrained_config", None)

        def _value(name: str, default=None):
            value = getattr(self, name)
            if value is not None:
                return value
            if pretrained_config is not None:
                return getattr(pretrained_config, name, default)
            return default

        num_layers = getattr(pretrained_config, "num_hidden_layers", None)
        has_shared_indexer_layers = (num_layers is not None and any(
            not self._is_full_indexer_layer(pretrained_config, layer_idx)
            for layer_idx in range(num_layers)))

        return DSAMetadataParams(
            indexer_max_chunk_size=self.indexer_max_chunk_size or 32768,
            max_sparse_topk=_value("index_topk"),
            index_head_dim=_value("index_head_dim", 128),
            enable_indexer_skip=self.skip_indexer_for_short_seqs,
            enable_heuristic_topk=self.enable_heuristic_topk,
            use_self_sampling_topk=self.use_self_sampling_topk,
            use_gvr_emission=self.use_gvr_emission,
            gvr_deterministic_topk=self.gvr_deterministic_topk,
            use_cute_dsl_topk=self.use_cute_dsl_topk,
            use_cute_dsl_paged_mqa_logits=(self.use_cute_dsl_paged_mqa_logits),
            q_split_threshold=self.q_split_threshold,
            has_shared_indexer_layers=has_shared_indexer_layers,
            mtp_index_share=bool(_value("index_share_for_mtp_iteration",
                                        False)),
            enable_kv_cache_offload=self.enable_kv_cache_offload,
        )


class DeepSeekV4SparseAttentionConfig(DeepSeekSparseAttentionConfig):
    """Configuration for DeepSeek-V4 Sparse Attention."""
    algorithm: Literal["deepseek_v4"] = "deepseek_v4"
    index_head_dim: Optional[int] = Field(
        default=128,
        description="The dimension of the DeepSeek-V4 indexer heads.")
    indexer_k_dtype: Literal["fp8", "fp4"] = Field(
        default="fp4",
        description=
        "Data type used for the indexer K cache. DeepSeek-V4 defaults to "
        "`fp4` to reduce the per-token indexer K footprint on Blackwell+ "
        "(SM>=100). Set to `fp8` for the legacy FP8 indexer K cache path.",
    )

    skip_indexer_for_short_seqs: bool = Field(
        default=False,
        description=
        "Whether to skip the MQA and Top-K in the indexer for short sequences.")

    compress_ratios: List[int] = Field(
        default_factory=lambda: [1, 1, 4, 128, 4, 128, 4],
        description="The compress ratios of each layer. DeepSeek-V4 uses 0 "
        "for uncompressed/SWA-only layers; the LLM API config normalizes "
        "0 to 1, while checkpoint-facing semantics remain unchanged.")
    window_size: int = Field(
        default=128,
        description="The sliding window size in tokens for SWA layers.")
    index_topk: Optional[int] = Field(default=512,
                                      description="The top-k for the indexer.")

    @field_validator("index_head_dim")
    @classmethod
    def validate_index_head_dim(cls, index_head_dim):
        if index_head_dim is None:
            raise ValueError(
                "index_head_dim is required for DeepSeek-V4 sparse attention.")
        return index_head_dim

    @field_validator("compress_ratios")
    @classmethod
    def normalize_compress_ratios(cls, compress_ratios):
        if not compress_ratios:
            raise ValueError("compress_ratios must not be empty.")
        if any(ratio < 0 for ratio in compress_ratios):
            raise ValueError("compress_ratios must be non-negative.")
        return [1 if ratio == 0 else ratio for ratio in compress_ratios]

    @model_validator(mode="after")
    def _validate_deepseek_v4_kv_cache_offload(
            self) -> "DeepSeekV4SparseAttentionConfig":
        if self.enable_kv_cache_offload:
            if 4 not in self.compress_ratios:
                raise ValueError(
                    "DeepSeek-V4 KV cache offload requires a ratio-4 attention layer."
                )
            if self.index_topk is None or self.index_topk <= 0:
                raise ValueError(
                    "DeepSeek-V4 KV cache offload requires a positive index_topk."
                )
        return self

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    def needs_separate_short_long_cuda_graphs(self) -> bool:
        # DeepSeek-V4 does not support short/long CUDA graph separation.
        return False

    def to_sparse_params(self, **kwargs):
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import \
            DeepSeekV4Params

        pretrained_config = kwargs.get("pretrained_config", None)

        def _value(name: str, default=None):
            value = getattr(self, name)
            if value is not None:
                return value
            if pretrained_config is not None:
                return getattr(pretrained_config, name, default)
            return default

        return DeepSeekV4Params(
            index_n_heads=_value("index_n_heads"),
            index_head_dim=_value("index_head_dim"),
            index_topk=_value("index_topk"),
            indexer_max_chunk_size=self.indexer_max_chunk_size,
            skip_indexer_for_short_seqs=self.skip_indexer_for_short_seqs,
            use_cute_dsl_topk=self.use_cute_dsl_topk,
            use_cute_dsl_paged_mqa_logits=self.use_cute_dsl_paged_mqa_logits,
            q_split_threshold=self.q_split_threshold,
            indexer_rope_interleave=self.indexer_rope_interleave,
            enable_heuristic_topk=self.enable_heuristic_topk,
            use_self_sampling_topk=self.use_self_sampling_topk,
            use_gvr_emission=self.use_gvr_emission,
            gvr_deterministic_topk=self.gvr_deterministic_topk,
            indexer_k_dtype=self.indexer_k_dtype,
            compress_ratios=self.compress_ratios,
            window_size=self.window_size,
            enable_kv_cache_offload=self.enable_kv_cache_offload,
        )

    def to_sparse_metadata_params(self, **kwargs):
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import \
            DeepSeekV4MetadataParams

        pretrained_config = kwargs.get("pretrained_config", None)

        def _value(name: str, default=None):
            value = getattr(self, name)
            if value is not None:
                return value
            if pretrained_config is not None:
                return getattr(pretrained_config, name, default)
            return default

        return DeepSeekV4MetadataParams(
            indexer_max_chunk_size=self.indexer_max_chunk_size or 32768,
            max_sparse_topk=_value("index_topk"),
            index_head_dim=_value("index_head_dim", 128),
            enable_indexer_skip=self.skip_indexer_for_short_seqs,
            enable_heuristic_topk=self.enable_heuristic_topk,
            use_self_sampling_topk=self.use_self_sampling_topk,
            use_gvr_emission=self.use_gvr_emission,
            gvr_deterministic_topk=self.gvr_deterministic_topk,
            use_cute_dsl_topk=self.use_cute_dsl_topk,
            use_cute_dsl_paged_mqa_logits=(self.use_cute_dsl_paged_mqa_logits),
            q_split_threshold=self.q_split_threshold,
            compress_ratios=self.compress_ratios,
            window_size=self.window_size,
            enable_kv_cache_offload=self.enable_kv_cache_offload,
        )


class CSA2SparseAttentionConfig(BaseSparseAttentionConfig):
    """Use checkpoint-owned CSA2 geometry with the PyTorch sparse backend.

    The indexer geometry, index cache format and RoPE layout come from the
    checkpoint; the other fields are indexer runtime options.
    """
    algorithm: Literal["csa2"] = "csa2"
    use_fp8_staging: Optional[bool] = Field(
        default=None,
        status="prototype",
        description=
        "Stage CSA2 KV as E4M3 for native trtllm-gen on SM100-family. The "
        "per-tensor staging scale is a power of two derived every forward from "
        "the persistent pools' own group scales, so staged rows keep the E4M3 "
        "range they decode to. Left unset, staging turns on wherever that path "
        "is available: attn_backend=TRTLLM on an SM100-family GPU, an FP8 "
        "kv_cache_config.dtype, and no packed sparse attention. Set True to "
        "require it, which rejects a configuration that cannot serve it instead "
        "of falling back, or False to pin BF16 staging.")
    indexer_max_chunk_size: Optional[PositiveInt] = Field(
        default=None,
        status="prototype",
        description=
        "The most query rows one prefill indexer MQA call scores: consecutive "
        "requests share a call up to this many rows and longer requests are "
        "split. None uses 32768.")
    skip_indexer_for_short_seqs: bool = Field(
        default=True,
        status="prototype",
        description=
        "Whether a layer whose visible compressed positions all fit in the "
        "checkpoint's index_topk selects all of them instead of running the "
        "indexer MQA and Top-K.")
    use_cute_dsl_topk: bool = Field(
        default=True,
        status="prototype",
        description=
        "Whether to use the CuTe DSL radix Top-K kernel instead of the CUDA "
        "C++ radix Top-K on SM100-family GPUs.")
    use_cute_dsl_paged_mqa_logits: bool = Field(
        default=False,
        status="prototype",
        description=
        "Whether to score each CSA2 decode row on its own with the CuTe DSL "
        "paged MQA logits kernel on SM100-family GPUs. When off, DeepGEMM "
        "scores the rows; from four requests up, six 32-head rows per request "
        "run the CuTe DSL kernel as three 64-head rows. Required by "
        "use_gvr_emission.")
    q_split_threshold: int = Field(
        default=8192,
        status="prototype",
        description=
        "From this many query tokens, a prefill indexer call splits its "
        "queries evenly across the tensor-parallel ranks (not under attention "
        "DP). A negative value never splits.")
    enable_heuristic_topk: bool = Field(
        default=False,
        status="prototype",
        description=
        "Whether decode selects with the Guess-Verify-Refine (GVR) Top-K "
        "instead of the exact radix Top-K, on SM100-family GPUs with the CuTe "
        "DSL and a checkpoint index_topk of 512, 1024 or 2048; elsewhere "
        "decode keeps the radix Top-K. use_self_sampling_topk selects the GVR "
        "engine.")
    use_self_sampling_topk: bool = Field(
        default=True,
        status="prototype",
        description=
        "The GVR engine. True runs the hint-free self-sampling engine, which "
        "selects exactly and therefore also serves long prefill rows. False "
        "runs the temporal-hint engine in decode, which reuses the previous "
        "step's selection as hints, on full indexer layers only.")
    use_gvr_emission: bool = Field(
        default=False,
        status="prototype",
        description=
        "Let the temporal-hint GVR Top-K skip whole blocks using per-block "
        "maximum logits that the CuTe DSL paged MQA logits kernel emits. "
        "Requires enable_heuristic_topk=True, use_self_sampling_topk=False and "
        "use_cute_dsl_paged_mqa_logits=True; other combinations are rejected.")
    enable_mxfp8_splitk: bool = Field(
        default=False,
        status="prototype",
        description=
        "Opt in to non-deterministic hardware TMA BF16-reduce Split-K MXFP8 "
        "GEMM tactics in the CSA2 AutoTuner for low-M decode projections "
        "(wq_a, wkv, o_b_proj) on SM100/SM103. Disabled by default so all "
        "CSA2 MXFP8 projections remain deterministic and FP32-accumulated; "
        "also overridden to off when FORCE_DETERMINISTIC=1.")

    @model_validator(mode="after")
    def _validate_gvr_emission(self):
        if self.use_gvr_emission and (not self.enable_heuristic_topk
                                      or self.use_self_sampling_topk or
                                      not self.use_cute_dsl_paged_mqa_logits):
            raise ValueError(
                "use_gvr_emission requires enable_heuristic_topk=True, "
                "use_self_sampling_topk=False and "
                "use_cute_dsl_paged_mqa_logits=True")
        return self

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    def needs_separate_short_long_cuda_graphs(self) -> bool:
        # CSA2 skips the indexer inside its graphs instead of capturing a
        # separate short-sequence family.
        return False

    def to_sparse_params(self, **kwargs):
        from tensorrt_llm._torch.attention.backends.sparse.csa2.params import (
            CSA2Layout, CSA2Params)

        return CSA2Params(
            layout=CSA2Layout.from_hf_config(kwargs.get("pretrained_config")),
            use_fp8_staging=self.use_fp8_staging,
            skip_indexer_for_short_seqs=self.skip_indexer_for_short_seqs,
            use_cute_dsl_topk=self.use_cute_dsl_topk,
            use_cute_dsl_paged_mqa_logits=self.use_cute_dsl_paged_mqa_logits,
            enable_heuristic_topk=self.enable_heuristic_topk,
            use_self_sampling_topk=self.use_self_sampling_topk,
            use_gvr_emission=self.use_gvr_emission,
            enable_mxfp8_splitk=self.enable_mxfp8_splitk,
        )

    def to_sparse_metadata_params(self, **kwargs):
        from tensorrt_llm._torch.attention.backends.sparse.csa2.params import (
            CSA2Layout, CSA2MetadataParams)

        return CSA2MetadataParams(
            layout=CSA2Layout.from_hf_config(kwargs.get("pretrained_config")),
            indexer_max_chunk_size=(32768 if self.indexer_max_chunk_size is None
                                    else self.indexer_max_chunk_size),
            q_split_threshold=self.q_split_threshold,
        )


class SkipSoftmaxAttentionConfig(BaseSparseAttentionConfig):
    """Configuration for skip softmax attention."""
    algorithm: Literal["skip_softmax"] = Field(default="skip_softmax")
    uses_dense_kv_cache: ClassVar[bool] = True
    threshold_scale_factor: Optional[Union[float, Dict[str, float]]] = Field(
        default=None,
        description="The threshold scale factor for skip softmax attention.")
    target_sparsity: Optional[Union[float, Dict[str, float]]] = Field(
        default=None,
        description="Target sparsity for prefill and/or decode phases. "
        "Requires formula coefficients in the model's config.json. "
        "Ignored if threshold_scale_factor is also set.")
    uses_spcompress: bool = Field(
        default=False,
        description="Whether to enable spcompress (context phase, SM107 only).")

    @field_validator("target_sparsity")
    @classmethod
    def validate_target_sparsity(cls, target_sparsity):
        values = target_sparsity.values() if isinstance(
            target_sparsity, dict) else (target_sparsity, )
        for value in values:
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(
                    "target_sparsity must be in [0, 1] for Skip Softmax Attention."
                )
        return target_sparsity

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    def to_sparse_params(self, **kwargs):
        import fnmatch

        from tensorrt_llm._torch.attention.backends.sparse.skip_softmax import (
            SkipSoftmaxParams, SkipSoftmaxScheduler,
            skip_softmax_ignore_from_ckpt_sparse_attention_config,
            skip_softmax_target_sparsity_from_ckpt_sparse_attention_config)

        ckpt_sparse_attention_config = kwargs.get(
            "ckpt_sparse_attention_config", None)
        checkpoint_config = kwargs.get("checkpoint_config", None)
        if ckpt_sparse_attention_config is None and isinstance(
                checkpoint_config, dict):
            ckpt_sparse_attention_config = checkpoint_config.get(
                "sparse_attention_config", checkpoint_config)
        pretrained_config = kwargs.get("pretrained_config", None)
        if ckpt_sparse_attention_config is None and isinstance(
                pretrained_config, dict):
            ckpt_sparse_attention_config = pretrained_config.get(
                "sparse_attention_config", pretrained_config)
        if ckpt_sparse_attention_config is None and pretrained_config is not None:
            ckpt_sparse_attention_config = getattr(pretrained_config,
                                                   "sparse_attention_config",
                                                   None)
        module_names = []
        module_name = kwargs.get("module_name", None)
        if module_name is not None:
            module_names.append(str(module_name))
        layer_idx = kwargs.get("layer_idx", None)
        if layer_idx is not None:
            layer_idx = str(layer_idx)
            module_names.extend((
                f"model.layers.{layer_idx}.self_attn",
                f"model.layers.{layer_idx}.attention",
                f"layers.{layer_idx}.self_attn",
                f"layers.{layer_idx}.attention",
            ))
        if module_names:
            ignore = (skip_softmax_ignore_from_ckpt_sparse_attention_config(
                ckpt_sparse_attention_config) or ())
            if any(
                    fnmatch.fnmatch(name, pattern) for pattern in ignore
                    for name in module_names):
                return None

        target_sparsity = self.target_sparsity
        if target_sparsity is None:
            target_sparsity = skip_softmax_target_sparsity_from_ckpt_sparse_attention_config(
                ckpt_sparse_attention_config)
        if (self.threshold_scale_factor is None and target_sparsity is not None
                and not isinstance(ckpt_sparse_attention_config, dict)):
            raise ValueError(
                "sparse_attention_config with target_sparsity requires formula "
                "coefficients in the model's config.json "
                "(sparse_attention_config.config_groups.*."
                "threshold_scale_factor.{prefill,decode}.{a,b}), "
                "but sparse_attention_config was not found or was not dict type in config.json."
            )
        scheduler = (
            SkipSoftmaxScheduler.from_threshold_scale_factor(
                self.threshold_scale_factor) if self.threshold_scale_factor
            is not None else SkipSoftmaxScheduler.from_target_sparsity(
                target_sparsity,
                ckpt_sparse_attention_config=ckpt_sparse_attention_config))
        return SkipSoftmaxParams(scheduler=scheduler,
                                 uses_spcompress=self.uses_spcompress)


class MoeWarmupPlacementConfig(StrictBaseModel):
    """Expert placement learned online from a server's own traffic, in bounded swap rounds.

    The MoE layers stay static load-balancer layers: with ``num_slots`` equal to the expert count
    each expert keeps one slot, and extra slots per rank get copies of the hottest experts (no
    ``initial_global_assignments``). From ``start_step`` on, per-layer expert
    counters run on the GPU over the live rows of real requests; at ``start_step + k *
    interval_steps`` a round swaps slots between heavy and light ranks, at most
    ``max_moved_fraction`` of a layer's slots (moved GPU to GPU, in place); after
    ``max_migrations`` rounds the placement is frozen. Steps are the executor's forward steps.
    With ``decay < 1``, a large ``max_migrations`` and ``min_pos >= 2`` the placement keeps
    following the served decode traffic. Outputs equal those of any other placement except for
    the order of sums across EP ranks.
    """

    start_step: int = Field(
        ge=0,
        description="Executor step from which the expert counters run.",
        status="prototype")
    interval_steps: int = Field(
        ge=1,
        description="A placement round every this many steps after start_step.",
        status="prototype")
    max_migrations: int = Field(
        default=1,
        ge=1,
        description=
        "Rounds before the placement is frozen for the rest of the run.",
        status="prototype")
    min_rows: int = Field(
        default=0,
        ge=0,
        description=
        "A round with fewer rows counted since the previous one waits for the next boundary.",
        status="prototype")
    deadline_step: Optional[int] = Field(
        default=None,
        ge=0,
        description=
        "At this step a last round runs on the rows counted since the previous one (if any), "
        "then the placement is frozen.",
        status="prototype")
    planner: Literal["lpt", "cost"] = Field(
        default="lpt",
        description=
        "LPT uses route counts. Cost estimates MegaMoE work from active experts and routed picks. "
        "On SM103, cost automatically uses a 256-row model tile from 512 planning rows per rank "
        "in each pass, even without a target.",
        status="prototype")
    cost_min_batch_size_per_rank: Optional[PositiveInt] = Field(
        default=None,
        strict=True,
        le=2**31 - 1,  # Match the executor batch size type (SizeType32).
        description=
        "Requires planner='cost'. Specify a positive integer for the minimum planning batch per EP rank. "
        "This lower bound applies only to round max_migrations of the initial adaptation. "
        "Higher measured loads take precedence. None uses measured rows. "
        "An earlier deadline can freeze placement before this round. "
        "A deadline without fresh rows skips planning. The lower bound never applies during re-adaptation. "
        "Main uses one plus the draft length of rank zero's last counted forward. "
        "Other passes use their registered rows per request. "
        "Leave this field unset if draft length varies or steady load is unknown. "
        "A high minimum can increase migration work. Route counters and migration thresholds stay unchanged.",
        status="prototype")
    min_pos: int = Field(
        default=0,
        ge=0,
        description=
        "Count only the rows of generation requests that have generated at least this many "
        "tokens; 0 counts every live row, context rows included.",
        status="prototype")
    decay: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        description=
        "After each round every counter keeps this fraction of its value, so later rounds follow "
        "recent traffic.",
        status="prototype")
    max_moved_fraction: float = Field(
        default=0.1,
        gt=0.0,
        le=1.0,
        description=
        "A round swaps slots between heavy and light ranks, each swap only for a gain over "
        "min_gain, and moves at most this fraction of a layer's slots.",
        status="prototype")
    min_gain: float = Field(
        default=0.01,
        ge=0.0,
        description=
        "A swap must lower the heavier of its two ranks by more than this fraction of the mean "
        "rank load (0.01: 1%).",
        status="prototype")
    count_every_steps: int = Field(
        default=1,
        ge=1,
        description=
        "Count the routes of one forward in this many (lowers the host work of a placement that "
        "keeps learning).",
        status="prototype")
    min_round_gain: float = Field(
        default=0.0,
        ge=0.0,
        description=
        "A round whose plan lowers the slowest rank's load over the mean rank load, averaged over "
        "the layers, by fewer than this many percentage points (not a fraction, unlike min_gain) "
        "moves nothing; 0 turns the check off.",
        status="prototype")
    step_ema: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        allow_inf_nan=False,
        description=
        "Per-planned-round exponential smoothing factor over counter increments on rank 0; "
        "0 disables EMA and plans directly on the decayed counters.",
        status="prototype")
    drift_alpha: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description=
        "First-order extrapolation gain applied on rounds 2+ to each layer's round-to-round "
        "normalized routing distribution delta; 0 disables extrapolation.",
        status="prototype")

    @model_validator(mode="after")
    def _validate_cost_min_batch_size(self) -> "MoeWarmupPlacementConfig":
        if self.cost_min_batch_size_per_rank is not None and self.planner != "cost":
            raise ValueError(
                "cost_min_batch_size_per_rank requires planner='cost'")
        return self


class _MoeLoadBalancerConfigBase(StrictBaseModel):
    """Common slot layout and expert-parallel runtime state for EPLB."""

    num_slots: Optional[int] = Field(
        default=None,
        description=
        "Total number of expert slots across all EP ranks. Must be divisible by `ep_size`; each rank hosts `num_slots / ep_size` slots."
    )
    _ep_rank: Optional[int] = PrivateAttr(default=None)
    _ep_size: Optional[int] = PrivateAttr(default=None)

    def setup(self, ep_rank: int, ep_size: int) -> None:
        """Bind the process-local expert-parallel rank and size."""
        self._ep_rank = ep_rank
        self._ep_size = ep_size
        if self.num_slots is None:
            raise ValueError("`num_slots` cannot be None when calling setup().")
        if self.num_slots % ep_size != 0:
            raise ValueError(
                f"`num_slots` ({self.num_slots}) must be divisible by `ep_size` ({ep_size})."
            )

    @property
    def ep_rank(self) -> int:
        if self._ep_rank is None:
            raise AttributeError("ep_rank is not set. Call setup() first.")
        return self._ep_rank

    @property
    def ep_size(self) -> int:
        if self._ep_size is None:
            raise AttributeError("ep_size is not set. Call setup() first.")
        return self._ep_size

    @property
    def num_local_slots(self) -> int:
        if self.num_slots is None or self._ep_size is None:
            raise ValueError(
                "Cannot calculate `num_local_slots`. "
                "`num_slots` must be set and setup() must be called.")
        return self.num_slots // self._ep_size

    @property
    def slot_start(self) -> int:
        if self._ep_rank is None:
            raise ValueError(
                "Cannot calculate `slot_start`. Call setup() first.")
        return self._ep_rank * self.num_local_slots

    @property
    def slot_end(self) -> int:
        return self.slot_start + self.num_local_slots


class MoeLoadBalancerConfig(_MoeLoadBalancerConfigBase):
    """Configure the standard asynchronous EPLB implementation."""

    mode: Literal["standard"] = Field(
        default="standard",
        description=
        "EPLB mode. `standard` is static EPLB when `layer_updates_per_iter` is 0 and online EPLB otherwise. Configs without `mode` use `standard`.",
        status="prototype")
    initial_global_assignments: Optional[Dict[int, List[int]]] = Field(
        default=None,
        repr=False,
        description=
        "Initial expert placement keyed by MoE layer index. Each value has `num_slots` entries, gives the expert ID held by each global slot, and covers every expert."
    )
    layer_updates_per_iter: NonNegativeInt = Field(
        default=0,
        description=
        "Number of MoE layers whose expert placement is updated per iteration. 0 keeps the initial placement (static EPLB); a positive value enables online EPLB."
    )
    warmup_placement: Optional[MoeWarmupPlacementConfig] = Field(
        default=None,
        description=
        "Learn the expert placement online from the served traffic, in bounded swap "
        "rounds (see MoeWarmupPlacementConfig). Requires layer_updates_per_iter 0 and "
        "pure expert parallelism (moe_expert_parallel_size above 1 and equal to the "
        "world size, no MoE cluster parallelism) on a model the load balancer supports.",
        status="prototype")

    @model_validator(mode="after")
    def _validate_warmup_placement(self) -> "MoeLoadBalancerConfig":
        if self.warmup_placement is not None and self.layer_updates_per_iter > 0:
            raise ValueError(
                "warmup_placement re-places the experts of static layers and "
                "needs layer_updates_per_iter 0, got "
                f"{self.layer_updates_per_iter}")
        return self

    def get_layer_initial_global_assignments(
            self, layer_idx: int) -> Optional[List[int]]:
        if self.initial_global_assignments is None:
            return None
        if layer_idx not in self.initial_global_assignments:
            raise KeyError(
                f"layer_idx {layer_idx} not found in `initial_global_assignments`."
            )
        assignments = self.initial_global_assignments[layer_idx]
        if self.num_slots is None:
            raise ValueError(
                "`num_slots` is not set, cannot verify assignment length.")
        if len(assignments) != self.num_slots:
            raise ValueError(
                f"Assignment length ({len(assignments)}) for layer {layer_idx} "
                f"does not match `num_slots` ({self.num_slots}).")
        return assignments


# The HALO-R scheduler plans on CTA 0 and maps routes on the others.
_HALO_R_MIN_AUXILIARY_SMS = 2
# HALO-R's relay copy runs on the auxiliary SMs, one CTA each, so they bound its copy bandwidth.
_HALO_R_MAX_AUXILIARY_SMS = 16
# An unset `auxiliary_sms` gives HALO-R's relay copy the most SMs it supports.
_HALO_R_DEFAULT_AUXILIARY_SMS = _HALO_R_MAX_AUXILIARY_SMS
# An unset `helper_slot_mode` keeps HALO-R's helper experts resident per layer.
_HALO_R_DEFAULT_HELPER_SLOT_MODE = "per_layer_resident"
# HALO-Q's in-switch TMA copy runs on at most 8 SMs.
_HALO_Q_MAX_AUXILIARY_SMS = 8


class MoePerLayerDynamicLoadBalancerConfig(_MoeLoadBalancerConfigBase):
    """Configure per-layer dynamic EPLB with HALO-Q or HALO-R scheduling."""

    mode: Literal["per_layer_dynamic"] = Field(
        default="per_layer_dynamic",
        description=
        "EPLB mode. `per_layer_dynamic` replicates each MoE layer's hot experts into helper slots in every forward pass, planned from that layer's current routing.",
        status="prototype")
    num_slots: PositiveInt = Field(
        description=
        "Total number of expert slots across all EP ranks. Must be divisible by `ep_size` and greater than the number of experts. Each rank keeps its `num_experts / ep_size` resident experts and adds `(num_slots - num_experts) / ep_size` helper slots. Unlike standard EPLB, the helper slots are not static replicas: every forward pass refills them from that layer's routing; see `helper_slot_mode` for their storage.",
        status="prototype")
    auxiliary_sms: int = Field(
        default=4,
        ge=1,
        le=_HALO_R_MAX_AUXILIARY_SMS,
        description=
        "Number of SMs that the routed-input quantization and shared-expert FC12 kernels leave free for the kernel that runs the replica planner and then the copy of its plan on the copy stream, one CTA per SM: the HALO-Q scheduler and the in-switch TMA copy (1 to 8 SMs, 4 by default), or the HALO-R scheduler and its relay copy (2 to 16 SMs, 16 by default). Must be smaller than the device SM count.",
        status="prototype")
    helper_slot_mode: Literal["per_layer_resident", "shared_banks"] = Field(
        default="shared_banks",
        description=
        "Storage of the helper slots. `shared_banks` has all MoE layers alternate between two shared helper banks and copy every helper expert in every forward pass. `per_layer_resident` gives every MoE layer its own helper slots and skips copying an expert that a helper slot already holds from that layer's previous forward pass; it costs one helper set per MoE layer, about 6.4 GiB per GPU for DeepSeek-V4-Pro with 3 helper slots per rank. An unset value is `shared_banks`, or `per_layer_resident` with `planner: halo_r`.",
        status="prototype")
    planner: Literal["halo_q", "halo_r"] = Field(
        default="halo_q",
        description=
        "Replica planner and its helper-weight copy. `halo_q` plans hierarchical broadcast groups and copies helper weights with the TMA copy kernel. `halo_r` moves the routed tokens of each overloaded rank's hottest experts to the lowest-indexed ranks with room for them below the balanced load and copies those experts with a unicast relay over NVLink, in which each receiver pulls its share of the expert from the owner and writes it to every receiver. `halo_r` runs its scheduler and relay copy on `auxiliary_sms` CTAs (2 to 16, 16 by default), supports up to 4 helper slots per rank, an even EP size from 2 to 32 and at least 4 experts per rank.",
        status="prototype")

    @model_validator(mode="after")
    def validate_planner_auxiliary_sms(
            self) -> 'MoePerLayerDynamicLoadBalancerConfig':
        """Check each planner's needs on the shared per-layer fields and resolve its defaults.

        HALO-Q's TMA copy runs on at most 8 SMs; an unset `auxiliary_sms`
        keeps the field default of 4 and an unset `helper_slot_mode` the field
        default, `shared_banks`. HALO-R's scheduler plans on CTA 0 while the
        other CTAs map routes; an unset `auxiliary_sms` gives its relay copy 16
        SMs, and an unset `helper_slot_mode` is `per_layer_resident`. Values the
        user set are kept.
        """
        if self.planner != "halo_r":
            if self.auxiliary_sms > _HALO_Q_MAX_AUXILIARY_SMS:
                raise ValueError(
                    f"`planner: {self.planner}` supports `auxiliary_sms` up to "
                    f"{_HALO_Q_MAX_AUXILIARY_SMS}; got {self.auxiliary_sms}.")
            return self
        if "auxiliary_sms" not in self.model_fields_set:
            self.auxiliary_sms = _HALO_R_DEFAULT_AUXILIARY_SMS
            # The resolved default stays unset, like HALO-Q's field default.
            self.model_fields_set.discard("auxiliary_sms")
        if "helper_slot_mode" not in self.model_fields_set:
            self.helper_slot_mode = _HALO_R_DEFAULT_HELPER_SLOT_MODE
            self.model_fields_set.discard("helper_slot_mode")
        if self.auxiliary_sms < _HALO_R_MIN_AUXILIARY_SMS:
            raise ValueError(
                f"`planner: halo_r` requires `auxiliary_sms` >= "
                f"{_HALO_R_MIN_AUXILIARY_SMS}; got {self.auxiliary_sms}.")
        return self

    def validate_expert_capacity(self, num_experts: int) -> None:
        """Validate that every EP rank has at least one helper slot."""
        if self._ep_size is None:
            raise ValueError("Call setup() before validating expert capacity.")
        if num_experts <= 0:
            raise ValueError("`num_experts` must be positive.")
        if num_experts % self._ep_size != 0:
            raise ValueError(
                f"`num_experts` ({num_experts}) must be divisible by "
                f"`ep_size` ({self._ep_size}) for per-layer dynamic EPLB.")
        if self.num_slots <= num_experts:
            raise ValueError(
                f"`num_slots` ({self.num_slots}) must exceed `num_experts` "
                f"({num_experts}) for per-layer dynamic EPLB.")
        from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb.registry import \
            PER_LAYER_DYNAMIC_PLANNERS
        validate_config = PER_LAYER_DYNAMIC_PLANNERS[
            self.planner].validate_config
        if validate_config is not None:
            validate_config(num_slots=self.num_slots,
                            num_experts=num_experts,
                            ep_size=self._ep_size)


class MoeAdaptiveLoadBalancerConfig(_MoeLoadBalancerConfigBase):
    """Configure decode-time adaptive EPLB."""

    mode: Literal["adaptive"] = Field(
        default="adaptive",
        description=
        "EPLB mode. `adaptive` keeps one copy of every expert on its home slot and, while decoding, replicates hot experts into the remaining slots when the MoE backend's time model predicts that the replication repays its measured copy cost. Routing and statistics run inside CUDA graphs. Requires a MoE backend that supports adaptive EPLB (currently `MEGAMOE_CUTEDSL`).",
        status="prototype")
    num_slots: PositiveInt = Field(
        description=
        "Total number of expert slots across all EP ranks. Must be divisible by `ep_size` and at least the number of experts; the slots beyond one per expert hold replicas. A placement fills at most half of the replica slots (rounded up per rank); the other half stays empty so that every install has free slots to copy new replicas into.",
        status="prototype")
    balance: Literal["on", "off"] = Field(
        default="on",
        description=
        "`on` balances the decode steps. `off` runs every balanced MoE layer as without a load balancer, on the home slots that hold one copy of each expert: no replica, route table lookup or statistics, the backend's kernel of the expert count per rank.",
        status="prototype")
    rows_per_expert: PositiveInt = Field(
        default=512,
        description=
        "Routed rows a statistics window collects per expert before the policy decides. A window lasts as many forwards as the previous window's rows per forward need to reach it, so the counting noise of the per-expert load it measures is about 1/sqrt(rows_per_expert) (4.4 % at the default) at any batch size or draft length. That is a lower bound: measured on GB300 (DeepSeek-V4-Pro decode, EP16/EP32), a window's per-expert load differed from the next window's by about 6-11 % for varied prompts, and by up to about 30 % for one templated prompt set at large batches. The default is derived from the counting-noise bound, not tuned per model or platform.",
        status="prototype")
    time_model: Literal["auto", "off"] = Field(
        default="auto",
        description=
        "Where the MoE backend's decode time model comes from. `auto`: the calibration of this run (GPU, EP group, slots and decode kernels) cached under `calibration_cache_dir`, else one measured during the CUDA graph warmup, before capture, and cached. `off`: none. Adaptive EPLB stays off with a warning when the time model is off or no measured bucket passes its hold-out check; a bucket that fails it has no trusted model, so no layout decision is made while the batch runs in that bucket.",
        status="prototype")
    calibration_cache_dir: Optional[str] = Field(
        default=None,
        description=
        "Directory of the calibrations `time_model: auto` measures, one file per run identity, which rank 0 reads and writes; beside each, `<file>.times.json` keeps every bucket's design times to audit or replay its fit. Defaults to `adaptive_eplb` under `TRTLLM_CACHE_DIR`, where the autotuner keeps its cache; without either, or when the directory is not writable, a calibration lives in memory for the run only. After writing one, rank 0 deletes the oldest beyond the 32 newest by write time, each with its `.times.json`; only files that parse as calibrations count or are deleted, so a shared directory keeps everything else.",
        status="prototype")

    # ``yaml.safe_load`` reads the documented unquoted ``balance: off`` / ``time_model: off`` as
    # ``False`` (and ``balance: on`` as ``True``), as for ``MemoryMonitorConfig.mode``; ``bool`` is
    # checked because it is an ``int``. The schema admits the booleans too, so an editor agrees.
    @field_validator("balance",
                     mode="before",
                     json_schema_input_type=Union[Literal["on", "off"], bool])
    @classmethod
    def _balance_from_yaml_scalar(cls, value: object) -> object:
        """Read YAML's unquoted ``on`` and ``off`` as the switch."""
        if isinstance(value, bool):
            return "on" if value else "off"
        return value

    @field_validator("time_model",
                     mode="before",
                     json_schema_input_type=Union[Literal["auto", "off"],
                                                  Literal[False]])
    @classmethod
    def _time_model_from_yaml_scalar(cls, value: object) -> object:
        """Read YAML's unquoted ``off`` as ``off``; ``on`` names no time model, so it stays an error."""
        if value is False:
            return "off"
        return value

    def validate_expert_capacity(self, num_experts: int) -> None:
        """Validate that every EP rank homes as many experts and every expert has a slot."""
        if self._ep_size is None:
            raise ValueError("Call setup() before validating expert capacity.")
        if num_experts <= 0 or num_experts % self._ep_size != 0:
            raise ValueError(
                f"`num_experts` ({num_experts}) must be a positive multiple of "
                f"`ep_size` ({self._ep_size}) for adaptive EPLB.")
        if self.num_slots < num_experts:
            raise ValueError(
                f"`num_slots` ({self.num_slots}) must be at least `num_experts` "
                f"({num_experts}) for adaptive EPLB.")
        if self.balance == "off":  # no install copies a replica: the home slots suffice
            return
        least = self.least_slots(num_experts)
        if self.num_slots < least:
            raise ValueError(
                f"`num_slots` ({self.num_slots}) must be at least {least} for adaptive EPLB "
                f"with {num_experts} experts at `ep_size` {self._ep_size}: a layout leaves "
                "half of each rank's spare slots free, and with no free slot on a rank no "
                "install can copy a new replica there, so the layout freezes at its first one."
            )

    def least_slots(self, num_experts: int) -> int:
        """The fewest slots with which every planned layout leaves each rank a free slot.

        An install copies new replicas into free slots: the slots ``policy.active_slots`` leaves
        unfilled, searched one rank's worth of slots at a time.
        """
        if self._ep_size is None:
            raise ValueError("Call setup() before computing the least slots.")
        from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.policy import (
            ExpertGeometry, active_slots)
        slots = num_experts
        while active_slots(ExpertGeometry(num_experts, slots,
                                          self._ep_size)) >= slots:
            slots += self._ep_size
        return slots


MoeLoadBalancerConfigType = Annotated[
    Union[MoeLoadBalancerConfig, MoePerLayerDynamicLoadBalancerConfig,
          MoeAdaptiveLoadBalancerConfig],
    PydanticField(discriminator="mode"),
]
_MOE_LOAD_BALANCER_ADAPTER = TypeAdapter(MoeLoadBalancerConfigType)


def _normalize_load_balancer_config(value: Any) -> Any:
    """Preserve legacy standard-EPLB dictionaries that predate ``mode``."""
    if isinstance(value, dict) and "mode" not in value:
        return {"mode": "standard", **value}
    return value


def _parse_load_balancer_config(value: Any) -> MoeLoadBalancerConfigType:
    return _MOE_LOAD_BALANCER_ADAPTER.validate_python(
        _normalize_load_balancer_config(value))


def _resolve_load_balancer_config(value: Any) -> Any:
    """Resolve inline or YAML-backed EPLB input to its typed config."""
    if value is None or isinstance(value, _MoeLoadBalancerConfigBase):
        return value

    if isinstance(value, str):
        config_path = value
        if not os.path.exists(config_path):
            raise FileNotFoundError(
                f"MoE load balancer config file not found: {config_path}")
        try:
            with open(config_path) as f:
                value = yaml.safe_load(f)
            return _parse_load_balancer_config(value)
        except Exception as e:
            raise ValueError(
                f"Failed to load MoE load balancer config file: {config_path}: {e}"
            ) from e

    if isinstance(value, dict):
        try:
            return _parse_load_balancer_config(value)
        except Exception as e:
            raise ValueError(
                f"Failed to load MoE load balancer config: {value}: {e}") from e

    return value


_MoeBackend = Literal["AUTO", "CUTLASS", "CUTEDSL", "CUTEDSL_FC12", "TRTLLM",
                      "DEEPGEMM", "DENSEGEMM", "VANILLA", "TRITON", "MARLIN",
                      "MEGAMOE_DEEPGEMM", "MEGAMOE_CUTEDSL"]


def auto_moe_backend_for_load_balancer(
    load_balancer: Optional[Union[MoeLoadBalancerConfigType, str]]
) -> Literal["AUTO", "MEGAMOE_CUTEDSL"]:
    """The backend an ``AUTO`` MoE selection runs under ``load_balancer``.

    Only MegaMoE CuteDSL consumes per-layer dynamic EPLB plans, so ``AUTO``
    means ``MEGAMOE_CUTEDSL`` under that mode and stays ``AUTO`` otherwise,
    adaptive EPLB included. The target (``MoeConfig``) and drafts registered
    into the target's balancer resolve an ``AUTO`` of their own through this
    one rule, so the promotion it makes is per-layer dynamic EPLB's alone.
    Adaptive EPLB promotes the target's ``AUTO`` apart
    (``MoeConfig._check_adaptive_backend``): a draft that inherits the
    target's backend follows it, but an explicit draft ``AUTO``, or a draft
    next to a target ``moe_config.tactic``, resolves ``AUTO`` for its own
    weights and can stay plain EP outside the balancer. Set
    ``speculative_config.moe_tactic: cutedsl.mega_moe`` to run a compatible
    NVFP4 draft on MegaMoE.

    Args:
        load_balancer: The EPLB config the MoE layers register into, or None.
    """
    if getattr(load_balancer, "mode", None) == "per_layer_dynamic":
        return "MEGAMOE_CUTEDSL"
    return "AUTO"


_MOE_IMPL_CATALOG = (
    "the MoE implementation catalog of the MoE performance guide "
    "(https://nvidia.github.io/TensorRT-LLM/developer-guide/moe-perf-guide.html, "
    "docs/source/developer-guide/moe-perf-guide.md in the source tree)")


def _moe_tactic_request(tactic: str, field_name: str) -> "MoEImplRequest":
    """The implementations ``tactic`` names, read as MoE resolution reads it.

    Args:
        tactic: The tactic, stripped and lowercased.
        field_name: The config field, for error messages.

    Raises:
        ValueError: MoE resolution would refuse the tactic for any checkpoint.
    """
    # Imported on use: the registry fills only as the MoE implementations are
    # imported, and they import this module through ModelConfig, so a
    # module-level import would be circular.
    from tensorrt_llm._torch.moe.fused_moe.moe_resolution import \
        moe_impl_request
    try:
        return moe_impl_request(tactic=tactic)
    except ValueError as error:
        raise ValueError(
            f"{field_name}={tactic!r}: {error} (the implementation ids and "
            f"segment values are listed in {_MOE_IMPL_CATALOG})") from error


def _normalize_moe_tactic(tactic: Optional[str],
                          field_name: str) -> Optional[str]:
    """Check a MoE tactic and return it stripped and lowercased.

    Refuses what MoE resolution would refuse for any checkpoint; whether a
    match can serve the layers is known only once the model is loaded.
    """
    if tactic is None:
        return None
    normalized = tactic.strip().lower()
    _moe_tactic_request(normalized, field_name)
    return normalized


class MoeConfig(StrictBaseModel):
    """Configuration for MoE."""
    backend: _MoeBackend = Field(
        default='AUTO',
        description="MoE backend to use. "
        "Choosing a backend other than AUTO is planned for deprecation where tactic can "
        "replace it; which tactic does depends on the checkpoint's format (see tactic). "
        "AUTO selects default backend based on model. It currently doesn\'t always give the best choice for all scenarios. The capabilities of auto selection will be improved in future releases."
    )

    tactic: Optional[str] = Field(
        default=None,
        status="prototype",
        description=
        "MoE implementation to run for the target model; unrelated to "
        "the autotuner's kernel tactics. The recommended interface for choosing it. "
        "Takes an id 'provider.technique.kernel_name.quant' (e.g. "
        "'trtllm.cutlass.grouped_gemm.nvfp4') or any dotted subset of its segments "
        "(e.g. 'cutlass', 'mega_moe'); case-insensitive. The first match in catalog "
        "order that can serve a layer of the checkpoint's expert format runs, with no "
        "fallback; the matches must belong to one backend family. Requires backend "
        "AUTO. A backend family can span several techniques, so the tactic that "
        "replaces a backend depends on the format (CUTLASS also covers the "
        "hopper_grouped_gemm and triton FP8 block-scale implementations); VANILLA has "
        "none. Drafts and MTP layers are selected by speculative_config.moe_tactic; "
        "with both draft fields unset, a target tactic makes a draft resolve AUTO for "
        "its own weights instead of inheriting the target's backend. The ids, the "
        "shortest tactic naming each, and the segment values are listed in "
        f"{_MOE_IMPL_CATALOG}; a run logs the id of each MoE implementation it builds."
    )

    max_num_tokens: Optional[int] = Field(
        default=None,
        description=
        "If set, at most max_num_tokens tokens will be sent to torch.ops.trtllm.fused_moe at the same time. If the number of tokens exceeds max_num_tokens, the input tensors will be split into chunks and a for loop will be used."
    )

    load_balancer: Optional[Union[MoeLoadBalancerConfigType, str]] = Field(
        default=None,
        description=
        "Configuration for standard, per-layer dynamic or adaptive EPLB.")

    disable_finalize_fusion: bool = Field(
        default=False,
        description=
        "Disable FC2+finalize kernel fusion in CUTLASS MoE backend. Setting this to True recovers deterministic numerical behavior with top-k > 2."
    )

    megamoe_fuse_shared_expert: bool = Field(
        default=False,
        description=
        "Run a DeepSeek-V4 or DeepSeek-V4.1 model's single FP8 block-scale shared expert inside "
        "the fused MoE kernel. Fusion requires MEGAMOE_CUTEDSL on SM100 or SM103, attention DP and "
        "moe_tensor_parallel_size 1. The built-in implementation supports BF16 and 16e2m1xbf16 "
        "combine. DeepSeek-V4.1 Modeling V2 requires BF16 combine for fusion. Set modeling_v2 "
        'to "off" to select the built-in implementation. Fusion can increase latency at some '
        "batch sizes. See the MoE performance guide for other restrictions.",
        status="prototype",
    )

    use_low_precision_moe_combine: bool = Field(
        default=False,
        description=
        "Use lossy combine for NVFP4 expert outputs on supported backends. MegaMoE CuTeDSL targets "
        "use FP4 (16e2m1xbf16) where supported. MegaMoE drafts keep BF16. Measure accuracy and throughput."
    )

    @field_validator("load_balancer", mode="before")
    @classmethod
    def resolve_load_balancer_config(cls, value: Any) -> Any:
        return _resolve_load_balancer_config(value)

    @field_validator("tactic")
    @classmethod
    def validate_tactic_syntax(cls, tactic: Optional[str]) -> Optional[str]:
        """Check that ``tactic`` names an implementation; lowercase it."""
        return _normalize_moe_tactic(tactic, "moe_config.tactic")

    @model_validator(mode="after")
    def validate_tactic_excludes_backend(self) -> "MoeConfig":
        # AUTO doubles as "no backend chosen" here. The check reads the value
        # rather than ``model_fields_set``: model defaults are applied by
        # rebuilding the config from a full ``model_dump()``, which marks every
        # field as set. It goes with backend (see MoEImplRequest.backend_for).
        if self.tactic is not None and self.backend != "AUTO":
            raise ValueError(
                f"moe_config.backend={self.backend!r} and moe_config.tactic="
                f"{self.tactic!r} both choose the MoE implementation. Set only "
                "one: drop tactic to select by backend, or leave backend at "
                "AUTO to pin by tactic.")
        return self

    @model_validator(mode="after")
    def resolve_load_balancer_compatibility(self) -> "MoeConfig":
        """Resolve the backend required by per-layer dynamic EPLB.

        Also refuse a backend or tactic that cannot run adaptive EPLB.
        """
        if getattr(self.load_balancer, "mode", None) == "adaptive":
            self._check_adaptive_backend()
        required_backend = auto_moe_backend_for_load_balancer(
            self.load_balancer)
        if required_backend == "AUTO":
            return self
        if self.tactic is not None:
            # A tactic stays the whole request, and MoE resolution refuses
            # every match that does not consume per-layer dynamic EPLB plans.
            request = _moe_tactic_request(self.tactic, "moe_config.tactic")
            if not any(impl_cls.capabilities.supports_per_layer_dynamic_eplb
                       for impl_cls in request.impls):
                matched = request.impl_ids()
                raise ValueError(
                    "per-layer dynamic EPLB requires a moe_config.tactic that "
                    "matches an implementation consuming per-layer dynamic "
                    f"EPLB plans, such as one of backend {required_backend!r}; "
                    f"{self.tactic!r} matches {matched}, none of which does.")
            return self
        if self.backend == "AUTO":
            self.backend = required_backend
        elif self.backend != required_backend:
            raise ValueError("per-layer dynamic EPLB requires "
                             f"backend={required_backend!r}")
        return self

    def _check_adaptive_backend(self) -> None:
        """Refuse a backend or tactic under which no MoE layer can balance.

        The target's ``AUTO`` resolves to ``MEGAMOE_CUTEDSL``, as under
        per-layer dynamic EPLB: the architecture's own ``AUTO`` choice
        (``ModelConfig.resolve_moe_backend``) holds no implementation that
        supports adaptive EPLB. A layer MegaMoE CuteDSL cannot serve (an MTP
        layer in another format, say) runs as plain EP outside the balancer.
        A backend or tactic that excludes every such implementation would
        leave the balancer with no layer, so it is refused here, before the
        model loads.

        A draft that inherits the target's backend follows it onto MegaMoE.
        An explicit ``speculative_config.moe_backend: AUTO``, or a target
        ``moe_config.tactic`` with no draft override, resolves ``AUTO`` for
        the draft's own weights (``auto_moe_backend_for_load_balancer``), so
        an eligible NVFP4 draft can stay plain EP outside the balancer. Set
        ``speculative_config.moe_tactic: cutedsl.mega_moe`` to run it on
        MegaMoE.
        """
        supported = "MEGAMOE_CUTEDSL"
        fix = (f"Set moe_config.backend to {supported!r} or 'AUTO' (AUTO "
               f"selects {supported} for every layer it can serve), or drop "
               "moe_config.load_balancer to run without a load balancer.")
        why = (f"adaptive EPLB runs only on the {supported} MoE backend "
               "(NVFP4 experts, SM100 / SM103 / SM107): the balancer installs "
               "replicas into that backend's expert slots and routes through "
               "its route table")
        if self.tactic is not None:
            request = _moe_tactic_request(self.tactic, "moe_config.tactic")
            if not any(impl_cls.capabilities.supports_adaptive_eplb
                       for impl_cls in request.impls):
                matched = request.impl_ids()
                raise ValueError(
                    f"moe_config.tactic={self.tactic!r} matches {matched}, none "
                    f"of which supports adaptive EPLB; {why}. Use a tactic "
                    f"that matches {supported} (e.g. 'cutedsl.mega_moe'), or drop "
                    "moe_config.load_balancer.")
        elif self.backend == "AUTO":
            self.backend = supported
        elif self.backend != supported:
            raise ValueError(f"moe_config.backend={self.backend!r} cannot run "
                             f"adaptive EPLB: {why}. {fix}")


Nvfp4Backend = Literal['cutlass', 'cublaslt', 'cutedsl', 'cuda_core', 'marlin']

# `TOKENIZER_ALIASES` (alias -> full "module.ClassName" import path) lives in
# `tensorrt_llm.tokenizer`, where the built-in custom tokenizers register
# themselves, and is re-exported from here. It used to be duplicated here, and
# the copy drifted: it was missing every alias added after it, so
# `--custom_tokenizer <alias>` failed with "not enough values to unpack" for
# those. `custom_tokenizer` now resolves through `load_custom_tokenizer`, the
# same loader every other entry point uses.


class Nvfp4GemmConfig(StrictBaseModel):
    """Configuration for NVFP4 GEMM backend selection."""
    allowed_backends: List[Nvfp4Backend] = Field(
        default_factory=lambda: ['cutlass', 'cublaslt', 'cutedsl', 'cuda_core'],
        min_length=1,
        description="List of backends to consider for auto-selection.")


class AutoTunerNvMMHConfig(StrictBaseModel):
    """nvMatmulHeuristics (nvMMH) guidance for the CuTe DSL GEMM/BMM autotuner.

    CuTe DSL GEMM and BMM runners profile only the kernel configurations that
    nvMatmulHeuristics ranks highest for each problem shape, taking every
    field it models (CTA tile, cluster shape, split-K, rasterization order and
    swizzle) as returned, instead of profiling their full tactic space.
    ``max_tactics`` counts kernel configurations, not profiled tactics.
    """
    max_tactics: PositiveInt = Field(
        default=5,
        description=
        "Number of top-ranked nvMatmulHeuristics kernel configurations kept per GEMM/BMM shape. "
        "Each configuration expands into one tactic per combination of the knobs nvMatmulHeuristics "
        "does not model (e.g. SM107 prefetch, scheduler and mixed-cluster variants), so the number "
        "of profiled tactics can be several times max_tactics.")


class AttentionDpConfig(StrictBaseModel):
    """Configuration for attention DP."""
    enable_balance: bool = Field(default=False,
                                 description="Whether to enable balance.")
    enable_packed_sync: bool = Field(
        default=False,
        description="Pack the per-iteration attention-DP host collectives of "
        "the disaggregated executor loops (error and KV-timeout votes, rank "
        "state, can-queue and the CUDA-graph padding vector) into two "
        "fixed-width all-gathers. Inactive, with an info log naming the "
        "reason, in modes the packing does not cover (for example PP or CP, "
        "speculative decoding, KV connectors, an aggregated executor). Every "
        "rank must see the same value.")
    timeout_iters: int = Field(
        default=50, description="The number of iterations to timeout.")
    batching_wait_iters: int = Field(
        default=10,
        description="The number of iterations to wait for batching.")
    enable_kv_balanced_admission: bool = Field(
        default=False,
        description=
        "Admit generation-only requests by per-rank KV load. When True and "
        "the first 32 queued requests are all generation-only requests "
        "without an attention_dp_rank, the attention DP router chooses which "
        "of them to admit and which rank takes each, keeping the largest "
        "per-rank request count and KV token count low, instead of admitting "
        "them in queue order. Request priorities are respected, and a request "
        "passed over in 64 admitting rounds is admitted next. Useful on "
        "disaggregated generation workers. Has no effect with "
        "kv_cache_routing_conversation_affinity, or with "
        "enable_kv_cache_aware_routing when KV cache block reuse is enabled. "
        "You cannot combine it with enable_work_aware_routing.",
        status="prototype")
    enable_cuda_graph_bucket_routing: bool = Field(
        default=False,
        description=
        "Place a new request without an attention_dp_rank first on the "
        "attention-DP ranks whose next captured decode CUDA graph batch size "
        "is smallest, then by token load. Requires "
        "cuda_graph_config.enable_padding. Has no effect on requests placed "
        "by enable_kv_balanced_admission, on rounds with context-only or "
        "multi-return (child) requests, with "
        "kv_cache_routing_conversation_affinity, or when "
        "enable_kv_cache_aware_routing uses the KV cache-aware router (KV "
        "cache block reuse on, no helix context parallelism). It also has no "
        "effect when enable_work_aware_routing builds the work-aware router.",
        status="prototype")
    enable_kv_cache_aware_routing: bool = Field(
        default=False,
        description="Enable internal KV cache-aware routing for attention DP. "
        "When enabled, distributes requests among ranks within a single "
        "instance's attention DP group, routing them to the rank with the "
        "matching prefix KV cache to reduce redundant prefill computation.")
    kv_cache_routing_load_balance_weight: float = Field(
        default=1.0,
        description=
        "Weight (beta) for the load-balance term in KV cache-aware routing. "
        "Higher values prioritize load balance over cache affinity. "
        "Only used when enable_kv_cache_aware_routing is True.")
    kv_cache_routing_match_rate_threshold: float = Field(
        default=0.1,
        description=
        "Cache-affinity gate in KV cache-aware routing. For each request, "
        "match_len contributes to scoring only when max(match_len) / "
        "request_tokens across eligible ranks is strictly above this "
        "threshold; otherwise match_len is forced to 0 so routing is driven "
        "purely by load. Default 0.1 requires at least a 10% hit rate before "
        "cache affinity kicks in, which prevents a small universal prefix "
        "(e.g. a shared system prompt) from pinning all traffic to the "
        "first warm ranks. Set to 0.0 to honour any nonzero match. "
        "Only used when enable_kv_cache_aware_routing is True.")
    kv_cache_routing_fair_share_multiplier: float = Field(
        default=2.0,
        description=
        "Loose per-rank active-request cap in KV cache-aware routing, "
        "expressed as a multiplier of the ceil fair-share "
        "(ceil((total_active + new) / tp_size)). Once a rank hits this cap "
        "within a scheduling batch it is removed from the eligible set for "
        "the remainder of the batch. Default 2.0 permits a 2x slack so "
        "cache affinity can dominate while preventing runaway concentration "
        "on a single rank. Set to 1.0 for strict fair share. "
        "Only used when enable_kv_cache_aware_routing is True.")
    kv_cache_routing_cold_start_warmup: bool = Field(
        default=False,
        description=
        "Cold-start mitigation in KV cache-aware routing. When True, the "
        "first tp_size relaxed requests after router init are round-robined "
        "across ranks (bypassing cache-affinity scoring) so every rank "
        "caches the shared system prompt before scoring would otherwise pin "
        "all traffic to the first warm rank. Only useful when requests "
        "share a long system prefix; for diverse-prompt workloads this can "
        "scatter requests that would otherwise consolidate on a single warm "
        "rank, wasting prefill. Default False preserves pre-warmup routing. "
        "Only used when enable_kv_cache_aware_routing is True.")
    kv_cache_routing_account_for_in_transfer: bool = Field(
        default=False,
        description=
        "In-transfer load accounting in KV cache-aware routing. When True, "
        "requests still streaming KV to the GEN worker (tracked by the "
        "PyExecutor AsyncTransferManager but no longer in active_requests) "
        "are folded back into the per-rank load reported via RankState. "
        "This can improve balance under heavy disagg traffic but inflates "
        "num_active_requests reported upstream, which lets the inference "
        "loop's idle-fetch wait expire even when no requests are runnable "
        "and causes empty fetch cycles. Default False preserves the prior "
        "behaviour (fetch blocks when truly idle). "
        "Only used when enable_kv_cache_aware_routing is True.")
    kv_cache_routing_conversation_affinity: bool = Field(
        default=False,
        description=
        "Enable explicit conversation-affinity routing for attention DP. When "
        "True, the first request is placed by kv_cache_routing_new_conv_placement "
        "and every subsequent request carrying the same "
        "conversation_params.conversation_id is pinned to that conversation's "
        "first-turn rank. OpenAI requests use the body conversation_params as "
        "canonical; the serve edge only creates conversation_params from the "
        "X-Session-ID header when the body does not provide it. This keeps a "
        "multi-turn conversation's KV-cache prefix on one rank (maximizing "
        "block reuse, minimizing cross-rank migration). Unlike "
        "enable_kv_cache_aware_routing (affinity inferred from prefix-match "
        "length, which is lost when blocks are evicted), the conversation->rank "
        "map is explicit and survives eviction. The same placement policy is "
        "used when no conversation_id is available. Takes precedence "
        "over enable_kv_cache_aware_routing when both are set.")
    kv_cache_routing_max_sessions: int = Field(
        default=65536,
        description=
        "LRU cap on the conversation->rank map used by conversation-affinity "
        "routing. The oldest conversations are evicted once more than this many "
        "are tracked, bounding memory on long-running servers. Only used when "
        "kv_cache_routing_conversation_affinity is True.")
    kv_cache_routing_new_conv_placement: Literal[
        "round_robin", "least_queued", "least_tokens", "least_prefill"] = Field(
            default="round_robin",
            description=
            "Placement policy in conversation-affinity routing for requests "
            "with no pinned rank yet (first turn of a conversation, requests "
            "without a conversation_id, sticky overflow). 'round_robin' "
            "(default) rotates across eligible ranks. 'least_queued' chooses "
            "the fewest live requests. 'least_tokens' chooses the fewest active "
            "prompt tokens, including requests assigned in the current batch; "
            "ties use live request count, then the rotating rank cursor. "
            "Active prompt tokens estimate work, not cached KV residency. "
            "'least_prefill' is 'least_tokens' on the prefill still to compute: "
            "the remaining context of started requests, and for the others the "
            "prompt minus the conversation's previous prompt (all of it for a "
            "first turn). Existing conversation->rank pins are unaffected. Only "
            "used when kv_cache_routing_conversation_affinity is True.")
    kv_cache_routing_cached_token_weight: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        status="prototype",
        description="Fraction of cached or already processed prompt tokens "
        "to add to pending prefill work. Only used with conversation affinity "
        "and 'least_prefill' placement in the generic attention-DP router. "
        "Model-specific routers such as Kimi K3.1 ignore it. Zero disables "
        "weighting. Conversation pins and uncached estimates stay unchanged.")
    kv_cache_routing_cached_token_threshold: NonNegativeInt = Field(
        default=0,
        status="prototype",
        description=
        "Only used with a positive kv_cache_routing_cached_token_weight "
        "in the generic 'least_prefill' conversation router. Weight a prompt "
        "only when its total length exceeds this threshold in tokens. Zero "
        "includes all nonempty prompts.")
    kv_cache_routing_home_wait_rounds: Optional[PositiveInt] = Field(
        default=None,
        description=
        "Conversation-affinity routing: a returning conversation whose home "
        "rank is full waits for a slot there for up to this many scheduling "
        "rounds in which another rank had room, then overflows by "
        "kv_cache_routing_new_conv_placement (keeping its home rank). Later "
        "requests of the same admission group (priority) may pass a waiting "
        "one on any rank; later groups may pass it on other ranks only, not "
        "into its home rank. None overflows at once. Requires "
        "kv_cache_routing_conversation_affinity=True; not combinable with "
        "kv_cache_routing_strict_conversation_affinity.",
        status="prototype")
    kv_cache_routing_strict_conversation_affinity: bool = Field(
        default=False,
        description=
        "Admit a later turn of a conversation only on its conversation's rank. "
        "While that rank is at its active-request limit, the turn waits in the "
        "queue in arrival order and the requests behind it are still admitted, "
        "instead of overflowing to a rank that does not cache its prefix. Only "
        "used when kv_cache_routing_conversation_affinity is True.",
        status="prototype")
    kv_cache_routing_strict_affinity_max_wait_iters: NonNegativeInt = Field(
        default=0,
        description=
        "Scheduler iterations a turn may wait for its conversation's rank under "
        "kv_cache_routing_strict_conversation_affinity before it overflows to "
        "another rank; 0 waits without limit. Only used when "
        "kv_cache_routing_strict_conversation_affinity is True.",
        status="prototype")
    enable_work_aware_routing: bool = Field(
        default=False,
        description=
        "Route attention-DP requests by estimated uncached prefill instead of "
        "prompt length. A request's estimate is its prompt length minus the "
        "longest of its conversation's last 8 prompt lengths that does not "
        "exceed it. A request without conversation_params.conversation_id, or "
        "without such a length, counts its whole prompt. A rank's load is the "
        "prefill that its context requests have left, including requests that "
        "wait for an asynchronous connector load. Before the connector answers "
        "for a request's allocation, the request counts the smaller of its "
        "estimate and its remaining context. Afterwards, it counts its "
        "remaining context. New requests go, largest first, to the "
        "least-loaded rank with room below max_num_active_requests for each of "
        "their sequences. An n>1 request adds its estimate for each sequence. "
        "Use it on context servers whose KV cache connector saves the prompts "
        "they compute to a pool that every attention-DP rank loads from. For "
        "mooncake-store, that is role 'both' without host_tier_chain, on a "
        "disaggregated server. Without such a connector, the server logs a "
        "warning and routes by load. You cannot combine it with "
        "enable_kv_cache_aware_routing, kv_cache_routing_conversation_affinity "
        "or enable_kv_balanced_admission.",
        status="prototype")

    @model_validator(mode='after')
    def validate_attention_dp_config(self) -> 'AttentionDpConfig':
        if self.enable_balance:
            if self.batching_wait_iters < 0:
                raise ValueError(
                    "attention_dp_config.batching_wait_iters must be greater or equal to 0 when enable_balance is true"
                )
            if self.timeout_iters < 0:
                raise ValueError(
                    "attention_dp_config.timeout_iters must be greater or equal to 0 when enable_balance is true"
                )
        if self.kv_cache_routing_cached_token_weight:
            if (not self.kv_cache_routing_conversation_affinity
                    or self.kv_cache_routing_new_conv_placement
                    != "least_prefill"):
                logger.warning_once(
                    "kv_cache_routing_cached_token_weight requires conversation "
                    "affinity and 'least_prefill' placement.",
                    key="attention_dp_config.cached_token_weight")
        elif self.kv_cache_routing_cached_token_threshold:
            logger.warning_once(
                "kv_cache_routing_cached_token_threshold has no effect when "
                "kv_cache_routing_cached_token_weight is zero.",
                key="attention_dp_config.cached_token_threshold")
        if (self.kv_cache_routing_home_wait_rounds is not None
                and not self.kv_cache_routing_conversation_affinity):
            raise ValueError(
                "attention_dp_config.kv_cache_routing_home_wait_rounds requires "
                "kv_cache_routing_conversation_affinity=True")
        if (self.kv_cache_routing_strict_affinity_max_wait_iters
                and not self.kv_cache_routing_strict_conversation_affinity):
            logger.warning_once(
                "attention_dp_config.kv_cache_routing_strict_affinity_max_wait_iters "
                "is ignored without kv_cache_routing_strict_conversation_affinity.",
                key="attention_dp_config.strict_affinity_max_wait_iters")
        if (self.kv_cache_routing_strict_conversation_affinity
                and not self.kv_cache_routing_conversation_affinity):
            logger.warning_once(
                "attention_dp_config.kv_cache_routing_strict_conversation_affinity "
                "is ignored without kv_cache_routing_conversation_affinity.",
                key="attention_dp_config.strict_conversation_affinity")
        if (self.kv_cache_routing_home_wait_rounds is not None
                and self.kv_cache_routing_strict_conversation_affinity):
            raise ValueError(
                "attention_dp_config.kv_cache_routing_home_wait_rounds and "
                "kv_cache_routing_strict_conversation_affinity cannot be combined"
            )
        if self.enable_work_aware_routing and (
                self.enable_kv_cache_aware_routing
                or self.kv_cache_routing_conversation_affinity
                or self.enable_kv_balanced_admission):
            raise ValueError(
                "attention_dp_config.enable_work_aware_routing cannot be "
                "combined with enable_kv_cache_aware_routing, "
                "kv_cache_routing_conversation_affinity or "
                "enable_kv_balanced_admission")
        return self


class CpConfig(StrictBaseModel):
    """Configuration for context parallelism."""
    # TODO: given that multiple fields here are only used with specific cp_types, consider
    # making this a Pydantic discriminated union.
    cp_type: CpType = Field(default=CpType.ULYSSES,
                            description="Context parallel type.")
    tokens_per_block: Optional[int] = Field(
        default=None,
        description="Number of tokens per block. Used in HELIX parallelism.")
    use_nccl_for_alltoall: Optional[bool] = Field(
        default=None,
        description=
        "Whether to use NCCL for alltoall communication. Used in HELIX parallelism. Defaults to True."
    )
    fifo_version: Optional[int] = Field(
        default=None,
        description=
        "FIFO version for alltoall communication. Used in HELIX parallelism. Defaults to 2."
    )

    @field_validator("cp_type", mode="before")
    @classmethod
    def validate_cp_type(cls, v):
        """Normalize cp_type string to uppercase."""
        if v is None:
            return None
        if isinstance(v, str):
            return v.upper()
        return v


class _ParallelConfig(StrictBaseModel):
    """The model distribution configs for LLM."""
    tp_size: int = 1
    pp_size: int = 1
    cp_size: int = 1
    gpus_per_node: int = 8
    # Set default for MoE fields to -1 to trigger auto-calculation in Mapping
    moe_cluster_size: int = -1
    moe_tp_size: int = -1
    moe_ep_size: int = -1
    cp_config: Optional[CpConfig] = Field(default=None)
    pp_partition: Optional[List[int]] = Field(default=None)
    enable_attention_dp: bool = False
    enable_lm_head_tp_in_adp: bool = False

    _devices: Optional[List[int]] = PrivateAttr(default=None)

    @property
    def devices(self) -> List[int]:
        if self._devices is None:
            return list(range(self.world_size))
        return self._devices

    @devices.setter
    def devices(self, devices: List[int]):
        if len(devices) != self.world_size:
            raise ValueError(
                f"devices {devices} should have the same length as world_size {self.world_size}"
            )
        self._devices = devices

    @property
    def world_size(self) -> int:
        return self.tp_size * self.pp_size * self.cp_size

    @property
    def world_size_per_node(self) -> int:
        world_size = self.world_size
        total_nodes = math.ceil(world_size / self.gpus_per_node)
        return world_size // total_nodes  #TODO is this right?

    @world_size.setter
    def world_size(self, world_size: int):
        if world_size != self.tp_size * self.pp_size * self.cp_size:
            raise ValueError(
                f"world_size {world_size} should be equal to tp_size * pp_size * cp_size {self.tp_size * self.pp_size * self.cp_size} "
            )

    @property
    def is_multi_gpu(self) -> bool:
        return self.world_size > 1

    def to_mapping(self) -> Mapping:
        return Mapping(
            world_size=self.world_size,
            rank=mpi_rank(),
            gpus_per_node=self.gpus_per_node,
            tp_size=self.tp_size,
            pp_size=self.pp_size,
            pp_partition=self.pp_partition,
            cp_size=self.cp_size,
            # TODO: Mapping still uses cp_config as a dict; migrate to CpConfig
            # A cp_config takes effect only with context parallelism on: with
            # one CP rank the Mapping carries no cp_type, so the executor
            # (request merging, KV cache sizing, warmup) runs as without CP.
            cp_config=self.cp_config.model_dump(exclude_none=True)
            if self.cp_config and self.cp_size > 1 else {},
            enable_attention_dp=self.enable_attention_dp,
            enable_lm_head_tp_in_adp=self.enable_lm_head_tp_in_adp,
            moe_cluster_size=self.moe_cluster_size,
            moe_tp_size=self.moe_tp_size,
            moe_ep_size=self.moe_ep_size)


class CalibConfig(StrictBaseModel):
    """Calibration configuration."""
    device: Literal['cuda',
                    'cpu'] = Field(default='cuda',
                                   description="The device to run calibration.")
    calib_dataset: str = Field(
        default='cnn_dailymail',
        description="The name or local path of calibration dataset.")
    calib_batches: int = Field(
        default=512,
        description="The number of batches that the calibration runs.")
    calib_batch_size: int = Field(
        default=1, description="The batch size that the calibration runs.")
    calib_max_seq_length: int = Field(
        default=512,
        description="The maximum sequence length that the calibration runs.")
    random_seed: int = Field(
        default=1234, description="The random seed used for calibration.")
    tokenizer_max_seq_length: int = Field(
        default=2048,
        description=
        "The maximum sequence length to initialize tokenizer for calibration.")


class AdvancedSamplingMode(StrEnum):
    """Deploy-time specialization of the one-model advanced sampler.

    FULL    - per-row tensor top_k/top_p/min_p in one fused kernel (default; mixed
              per-request sampling). The only mode that accepts min_p.
    NO_TOPK - top_k disabled, top_p honored. Skips the top_k mask kernel.
    NO_TOPP - top_p disabled, top_k honored. Skips the top_p renorm kernel.
    NO_TOPK_NO_TOPP - both disabled (pure temperature sampling). Skips both kernels.
    """
    FULL = "full"
    NO_TOPK = "no_topk"
    NO_TOPP = "no_topp"
    NO_TOPK_NO_TOPP = "no_topk_no_topp"

    @property
    def skips_top_k(self) -> bool:
        """Single source of truth: does this mode disable the top_k filter?"""
        return self in (AdvancedSamplingMode.NO_TOPK,
                        AdvancedSamplingMode.NO_TOPK_NO_TOPP)

    @property
    def skips_top_p(self) -> bool:
        """Single source of truth: does this mode disable the top_p filter?"""
        return self in (AdvancedSamplingMode.NO_TOPP,
                        AdvancedSamplingMode.NO_TOPK_NO_TOPP)

    @property
    def is_fused(self) -> bool:
        """Whether this mode runs the fused kernel, and so accepts min_p."""
        return self is AdvancedSamplingMode.FULL


class _MTPDraftCheckpointType(StrEnum):
    """Internal description of where a one-model MTP drafter comes from."""

    UNRESOLVED = "unresolved"
    TARGET = "target"
    HEAD_REPLACEMENT = "head_replacement"
    EXTERNAL_DRAFT_MODEL = "external_draft_model"


RejectionSampleMethod = Literal["standard", "block"]


class DecodingBaseConfig(StrictBaseModel):
    if TYPE_CHECKING:

        # Each concrete config defines its own discriminator field.
        @property
        def decoding_type(self) -> str:
            ...

    max_draft_len: Optional[NonNegativeInt] = Field(
        default=None, description="The maximum number of draft tokens.")

    max_total_draft_tokens: Optional[int] = Field(
        default=None,
        description=
        "The number of draft tokens in the draft tokens tree. If it's a linear tree, each draft layer will "
        "only generate one draft token. In this case, max_draft_len == max_total_draft_tokens. If it's a static or "
        "dynamic tree, each draft layer may generate more than one draft token. In this case, "
        "max_total_draft_tokens >= max_draft_len.")

    speculative_model: Optional[Union[str, Path]] = Field(
        default=None,
        validation_alias=AliasChoices("speculative_model",
                                      "speculative_model_dir"),
        description=
        "The speculative (draft) model. Accepts either (1) a HuggingFace Hub model ID (e.g. 'yuhuili/EAGLE3-LLaMA3.1-Instruct-8B'), "
        "which will be automatically downloaded, or (2) a local filesystem path to a downloaded model directory. "
        "For one-model MTP, a non-target checkpoint provides either replacement MTP heads or a complete external "
        "draft model, depending on the target model implementation. Pointing it at the target checkpoint uses the "
        "target's embedded mtp.* weights.")

    moe_backend: Optional[_MoeBackend] = Field(
        default=None,
        description=
        ("MoE backend for a neural draft model or embedded MTP layers "
         "(PyTorch backend); ignored without a neural draft model. Values "
         "other than AUTO are planned for deprecation where moe_tactic can "
         "replace them. "
         "With this and moe_tactic unset, the draft inherits the target's "
         "backend, or resolves AUTO for its own weights when "
         "moe_config.tactic pins the target; set this to the target's "
         "former backend to keep the draft on that family. AUTO is MEGAMOE_CUTEDSL when "
         "the draft shares the target's per-layer dynamic EPLB. Nemotron-H "
         "embedded MTP layers must run VANILLA exactly when the target "
         "does."))

    moe_tactic: Optional[str] = Field(
        default=None,
        status="prototype",
        description=(
            "MoE implementation to run for a neural draft model or embedded "
            "MTP layers (PyTorch backend); ignored without a neural draft "
            "model. The recommended interface for choosing it. Takes the "
            "values of "
            "moe_config.tactic: an id 'provider.technique.kernel_name.quant' "
            "or any dotted subset of its segments. The ids, the shortest "
            "tactic naming each, and the segment values are listed in "
            f"{_MOE_IMPL_CATALOG}. Requires moe_backend unset or AUTO. Unset, "
            "the draft selects as moe_backend describes."))

    max_concurrency: Optional[PositiveInt] = Field(
        default=None,
        description=
        "When specified (>0), speculation will be disabled at batch sizes above this value. Otherwise, "
        "speculation will always be on. PyTorch backend only. "
        "Mutually exclusive with max_concurrency since draft_len_schedule implicitly supports max concurrency control."
    )

    draft_len_schedule: Optional[dict[int, int]] = Field(
        default=None,
        description=
        "Developer interface: dynamically adjust draft length based on active batch size in runtime."
        "Maps batch size to draft lengths."
        "For example: draft_len_schedule = {4:4, 8:2, 32:1}"
        " - Batch sizes 1-4:   use draft_len=4"
        " - Batch sizes 5-8:   use draft_len=2"
        " - Batch sizes 9-32:  use draft_len=1"
        " - Batch sizes 33+:   use draft_len=0 (implicit, speculation disabled). "
        "Mutually exclusive with max_concurrency since draft_len_schedule implicitly support max concurrency control."
    )

    load_format: Optional[str] = Field(
        default=None, description="The load format of the speculative model.")

    acceptance_rate_window_size: Optional[NonNegativeInt] = Field(
        default=None,
        description=
        "The rolling average window size (N) for acceptance rate across "
        "speculation-enabled decoding iterations. "
        "If not set or set to 0, the feature is disabled. PyTorch backend only."
    )

    acceptance_rate_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="The threshold for average true acceptance rate "
        "(accepted_draft_tokens / drafted_tokens); speculation will be "
        "disabled permanently once the rolling average over the last N "
        "speculation-enabled decoding iterations "
        "(N = acceptance_rate_window_size) drops below this value. ")

    use_rejection_sampling: bool = Field(
        default=False,
        status="prototype",
        description=
        "If true, enables rejection sampling for one-model speculative decoding "
        "paths when the batch contains any non-greedy request. All-greedy batches "
        "always take the argmax fast path regardless of this flag. Set to false "
        "(default) to use exact-match verification on non-greedy batches. "
        "The non-dynamic-tree one-model path requires FlashInfer.")

    rejection_sample_method: RejectionSampleMethod = Field(
        default="standard",
        status="prototype",
        description=
        "Verification rule of rejection sampling (use_rejection_sampling=True). "
        "'standard': token-level rejection sampling. 'block': block "
        "verification (Sun et al., 2024), which judges the drafted block "
        "jointly; lossless, and accepts at least as many tokens in expectation. "
        "Linear-chain one-model paths only: not supported with the dynamic "
        "tree, relaxed thinking acceptance or DSpark confidence scheduling.")

    allow_advanced_sampling: bool = Field(
        default=False,
        status="deprecated",
        description=
        "DEPRECATED: no-op kept for backward compatibility. Will be removed "
        "in a future release. Non-greedy sampling is now auto-detected per "
        "request; this flag no longer has any effect.")

    advanced_sampling_mode: AdvancedSamplingMode = Field(
        default=AdvancedSamplingMode.FULL,
        description=
        "Deploy-time specialization of the one-model advanced sampler that skips disabled "
        "filter kernels. FULL (default): per-row top_k/top_p/min_p in one fused kernel, the "
        "only mode accepting min_p. NO_TOPK: skip top_k. NO_TOPP: skip top_p. "
        "NO_TOPK_NO_TOPP: skip both.")

    enable_penalty: bool = Field(
        default=False,
        status="prototype",
        description=
        "If true, enables the occurrence penalties (repetition / presence / frequency), "
        "embedding_bias (logit_bias) and bad_words "
        "for one-model speculative decoding. Off by default because the penalties need a "
        "[num_seq_slots, vocab_size] occurrence-count workspace that is allocated up front "
        "(CUDA graphs capture fixed buffer addresses). While off, a request that asks for "
        "any of these is rejected at admission rather than silently decoded "
        "without them.")

    spec_dec_variant: PositiveInt = Field(
        default=1,
        description=
        "Version of the algorithm within its decoding_type family (e.g. DFlash "
        "1 vs. 2), for versions that share one decoding config. Resolved from "
        "the draft checkpoint where a family has versions. Do not set manually."
    )

    # If set, drafting uses greedy sampling, irrespective of sampling parameters.
    _allow_greedy_draft_tokens: bool = PrivateAttr(True)
    # Internal: record decoding_type alias used during parsing (for warnings).
    _decoding_type_alias: Optional[str] = PrivateAttr(default=None)
    # If set, drafting will use separate KV cache in one-model speculative decoding.
    _allow_separate_draft_kv_cache: bool = PrivateAttr(True)
    # If set, the draft model attends directly over the target model KV cache.
    _use_shared_kv_cache: bool = PrivateAttr(False)
    # Describes whether one-model MTP is embedded in the target, supplied as an MTP head replacement
    # checkpoint, or supplied as an external draft model.
    _mtp_draft_checkpoint_type: _MTPDraftCheckpointType = PrivateAttr(
        default=_MTPDraftCheckpointType.UNRESOLVED)
    # Internal: true when draft_len_schedule was auto-translated from max_concurrency.
    _translated_from_max_concurrency: bool = PrivateAttr(False)

    @field_validator('draft_len_schedule')
    @classmethod
    def validate_draft_len_schedule_and_sort(cls, v, info):
        """Validate and sort draft_len_schedule by batch size thresholds."""
        if v is not None:
            # Validate values
            for batch_size, draft_len in v.items():
                if batch_size < 1:
                    raise ValueError(
                        f"draft_len_schedule: batch size threshold must be >= 1, got {batch_size}"
                    )
                if draft_len < 0:
                    raise ValueError(
                        f"draft_len_schedule: draft length must be >= 0, got {draft_len}"
                    )

            # Enforce smallest schedule key maps to max_draft_len for consistency.
            smallest_batch_size = min(v.keys())
            max_draft_len = info.data.get('max_draft_len')
            if max_draft_len is not None and v[
                    smallest_batch_size] != max_draft_len:
                raise ValueError(
                    f"draft_len_schedule[{smallest_batch_size}] must equal max_draft_len "
                    f"because it is the smallest batch-size key. "
                    f"Got schedule[{smallest_batch_size}]={v[smallest_batch_size]}, "
                    f"but max_draft_len={max_draft_len}.")

            # Enforce all draft lengths <= max_draft_len
            if max_draft_len is not None:
                for batch_size, draft_len in v.items():
                    if draft_len > max_draft_len:
                        raise ValueError(
                            f"draft_len_schedule: all draft lengths must be <= max_draft_len. "
                            f"Got draft_len={draft_len} for batch_size={batch_size}, "
                            f"but max_draft_len={max_draft_len}.")

            # Return sorted dict (by batch size thresholds)
            # This ensures efficient lookup
            return dict(sorted(v.items(), key=lambda x: x[0]))
        return v

    @model_validator(mode='after')
    def validate_rejection_sampling_config(self):
        """Disable rejection sampling when SA-enhanced configurations are active.

        Only silently disable a default-inherited value; an explicit
        ``use_rejection_sampling=True`` is preserved so
        ``TorchLlmArgs.validate_speculative_config`` can raise for the
        unsupported SA combination.
        """
        if self.use_rejection_sampling and getattr(self, 'sa_config',
                                                   None) is not None:
            if "use_rejection_sampling" not in self.model_fields_set:
                self.use_rejection_sampling = False
        return self

    def resolve_from_checkpoint(self, trust_remote_code: bool = False) -> None:
        """Fill checkpoint-derived fields once ``speculative_model`` is local.

        Called by ``CachedModelLoader`` after it downloads a hub drafter, whose
        ``config.json`` validation could not read. A no-op unless a config
        reads defaults from the drafter checkpoint. ``trust_remote_code`` is
        the user's setting for loading the drafter config.
        """

    def _rejection_options_set(self) -> List[str]:
        """The rejection-sampling options set away from their defaults."""
        options = []
        if self.rejection_sample_method != "standard":
            options.append(
                f"rejection_sample_method={self.rejection_sample_method!r}")
        return options

    def _reject_rejection_options_with(self, setting: str) -> None:
        """Raise when a rejection-sampling option is set with ``setting``=True.

        The setting takes the drafts or their acceptance off the linear-chain
        rejection rule the options act on.
        """
        options = self._rejection_options_set()
        if options:
            raise ValueError(f"{' and '.join(options)} is not supported with "
                             f"{setting}=True.")

    @model_validator(mode='after')
    def validate_rejection_sampling_options(self) -> "DecodingBaseConfig":
        """The options act only through the rejection path."""
        options = self._rejection_options_set()
        if options and not self.use_rejection_sampling:
            raise ValueError(f"{' and '.join(options)} require(s) "
                             "use_rejection_sampling=True.")
        return self

    @model_validator(mode='before')
    @classmethod
    def _warn_deprecated_allow_advanced_sampling(cls, data):
        """Warn when users set the deprecated allow_advanced_sampling flag.

        Non-greedy sampling is now auto-detected per request and always
        available, so the flag is a no-op; warn loudly so callers update
        their configs before the flag is removed.
        """
        if isinstance(data, dict) and 'allow_advanced_sampling' in data:
            logger.warning(
                "DecodingBaseConfig: 'allow_advanced_sampling' is deprecated "
                "and will be removed in a future release. The flag has no "
                "effect — non-greedy sampling is now auto-detected per "
                "request.")
        return data

    @model_validator(mode='after')
    # 1. Validate that max_concurrency and draft_len_schedule are mutually exclusive.
    # 2. If max_concurrency is set, translate it to the corresponding draft_len_schedule.
    def validate_max_concurrency_and_draft_len_schedule_mutually_exclusive(
            self) -> "DecodingBaseConfig":
        if self.max_concurrency is not None and self.draft_len_schedule is not None:
            # Avoid ValueError during nested re-validation when only max_concurrency is set and draft_len_schedule is translated from max_concurrency
            if self._translated_from_max_concurrency:
                return self
            raise ValueError(
                "max_concurrency and draft_len_schedule are mutually exclusive. "
                "Use max_concurrency for a simple speculation cutoff, or "
                "draft_len_schedule for dynamic draft-length control.")

        if self.max_concurrency is None:
            return self

        if (self.max_draft_len is None
                or not self.spec_dec_mode.support_dynamic_draft_len()):
            return self

        self.draft_len_schedule = {
            int(self.max_concurrency): int(self.max_draft_len)
        }
        self._translated_from_max_concurrency = True

        return self

    def supports_backend(self, backend: str) -> bool:
        """Override if the speculation algorithm does not support
        a subset of the possible backends.
        """
        return True

    @field_validator("moe_tactic")
    @classmethod
    def validate_moe_tactic_syntax(cls,
                                   moe_tactic: Optional[str]) -> Optional[str]:
        """Check that ``moe_tactic`` names an implementation; lowercase it."""
        return _normalize_moe_tactic(moe_tactic,
                                     "speculative_config.moe_tactic")

    @model_validator(mode="after")
    def validate_moe_tactic_excludes_moe_backend(self) -> "DecodingBaseConfig":
        # None is this field's "no backend chosen". AUTO is accepted only to
        # mirror MoeConfig.validate_tactic_excludes_backend, a transitional
        # rule that goes when moe_backend is removed.
        names_no_implementation = self.moe_backend in (None, "AUTO")
        if self.moe_tactic is not None and not names_no_implementation:
            raise ValueError(
                f"speculative_config.moe_backend={self.moe_backend!r} and "
                f"speculative_config.moe_tactic={self.moe_tactic!r} both choose "
                "the draft MoE implementation. Set only one: drop moe_tactic to "
                "select by moe_backend, or leave moe_backend unset to pin by "
                "moe_tactic.")
        return self

    @property
    def uses_replacement_heads(self) -> bool:
        """Whether `speculative_model` contains replacement MTP heads."""
        if (not self.spec_dec_mode.is_mtp_one_model()
                or self.speculative_model is None):
            return False
        return (self._mtp_draft_checkpoint_type ==
                _MTPDraftCheckpointType.HEAD_REPLACEMENT)

    @property
    def uses_external_draft_model(self) -> bool:
        """Whether `speculative_model` contains an external draft model."""
        return (self.spec_dec_mode.is_mtp_one_model()
                and self._mtp_draft_checkpoint_type
                == _MTPDraftCheckpointType.EXTERNAL_DRAFT_MODEL)

    @property
    def needs_separate_draft_weights(self) -> bool:
        """Whether draft weights must be loaded from ``speculative_model``.

        This includes external draft models and MTP head replacement checkpoints.
        """
        return (self.spec_dec_mode.need_load_draft_weights()
                or self.uses_external_draft_model
                or self.uses_replacement_heads)

    @property
    def spec_dec_mode(self):
        # spec_dec_mode has more functionality than the raw decoding_mode string.
        from tensorrt_llm._torch.speculative.interface import \
            SpeculativeDecodingMode as TorchSpeculativeDecodingMode
        return TorchSpeculativeDecodingMode.from_string(
            self.decoding_type.upper())

    @functools.cached_property
    def is_linear_tree(self) -> bool:
        return self.max_draft_len == self.max_total_draft_tokens

    @property
    def tokens_per_gen_step(self) -> int:
        """Total tokens per gen request in one spec dec iteration (including golden token)."""
        return 1 + self.max_total_draft_tokens

    def get_runtime_tokens_per_gen_step(self, runtime_draft_len: int) -> int:
        """Total tokens per gen request for the current runtime draft length."""
        return 1 + runtime_draft_len

    def num_capture_layers(self) -> int:
        return 0


class MooncakeStoreConfig(StrictBaseModel):
    """How this server joins a Mooncake store pool.

    The settings every participant shares come from the master named by
    `pool`; what is left here is per-server. Setting this makes
    `trtllm-serve` render the Mooncake client config and export
    `MOONCAKE_CONFIG_PATH`; an inherited `MOONCAKE_CONFIG_PATH` wins.
    """
    pool: str = Field(
        ...,
        description="The pool to join: 'file://<path>' naming a manifest "
        "published by 'trtllm-serve mooncake_master --pool_file', or a "
        "master's 'host:port'. The manifest form also carries the settings "
        "every participant must agree on.")
    role: Literal["both", "producer", "consumer", "capacity"] = Field(
        "both",
        description="What this server does with the pool. 'both' reads and "
        "writes, 'producer' only writes, 'consumer' only reads, and "
        "'capacity' does neither: its ranks lend memory without registering "
        "any KV cache, so it needs no GPUDirect RDMA.")
    segment_size: Union[int, str] = Field(
        "16GiB",
        description="Host memory each of this server's ranks contributes to "
        "the pool, as a binary size ('16GiB') or a byte count; ambiguous "
        "units such as 'GB' are refused. A node's demand is ranks_on_node x "
        "segment_size, checked against available memory at startup. Zero "
        "lends nothing, leaving the server to use only capacity its peers "
        "hold.")
    transfer_batch_size: PositiveInt = Field(
        64, telemetry=False, description="Page keys per store call.")
    namespace: Optional[str] = Field(
        None,
        description="Key namespace, isolating this deployment's cache from "
        "others on the same pool. Bump it after any change to page layout or "
        "contents. Defaults to the pool manifest's.")
    model_key: str = Field(
        ...,
        telemetry=False,
        description="What the pool keys identify this checkpoint by. Two "
        "engines share cache only when they agree on it, and two that "
        "disagree read each other's pages as their own, so it has no default "
        "and must be unique per checkpoint.")
    stage_through_host: bool = Field(
        False,
        telemetry=False,
        description="Copy pages through a pinned host buffer instead of "
        "registering the KV pools with Mooncake. For a host whose HCA cannot "
        "pin GPU pages; costs a copy each way. Ignored when role is "
        "'capacity'. Pinned memory per direction is staging_buffer_bytes.")
    staging_buffer_bytes: Union[int, str] = Field(
        "1GiB",
        telemetry=False,
        description="Pinned host memory per transfer direction when "
        "stage_through_host is set, as a binary size ('512MiB') or a byte "
        "count; ambiguous units such as 'GB' are refused. It bounds how many "
        "pages one store call stages, not how large a page may be. With "
        "async_load the load direction's share is split evenly across "
        "async_load_workers. Counted per rank in the node memory check. "
        "Ignored without stage_through_host.")
    async_load: bool = Field(
        False,
        telemetry=False,
        status="prototype",
        description="Load a prefix the pool serves on background threads "
        "while the request waits outside the batch, instead of inside the "
        "executor iteration, so other requests keep computing during the "
        "transfer. A page that is gone by load time restarts only that "
        "request on a single rank or an attention-DP owner, and fails the "
        "server under tensor parallelism. Validated with "
        "disable_overlap_scheduler. Ignored unless role reads the pool "
        "('both' or 'consumer').")
    async_load_workers: PositiveInt = Field(
        1,
        telemetry=False,
        status="prototype",
        description="Background load threads per rank when async_load is "
        "set. Each has its own CUDA stream and, under stage_through_host, an "
        "equal share of staging_buffer_bytes.")
    egm_load_streams: PositiveInt = Field(
        2,
        telemetry=False,
        status="prototype",
        description="Copy threads that one asynchronous load spreads its "
        "pages over on an NVLink pool (protocol: nvlink), whose pages are EGM. "
        "Each thread copies on its own stream. 1 keeps a load on one stream. "
        "Ignored without EGM or async_load.")
    egm_direct_batch: Optional[PositiveInt] = Field(
        None,
        telemetry=False,
        status="prototype",
        description="Page keys per store call on the asynchronous load "
        "threads when the pool runs over EGM. None uses transfer_batch_size. "
        "Ignored without EGM or async_load.")
    soft_pin_ttl_ms: Optional[PositiveInt] = Field(
        None,
        telemetry=False,
        description="Soft-pin every page this server writes for this many "
        "milliseconds, so the master evicts the pool by age instead of "
        "refilling an eviction shortfall in shard order, which punches holes "
        "into prefixes still in use. Must not exceed the master's "
        "--max_kv_soft_pin_ttl (24 h by default), or every put is refused, "
        "and the master must allow evicting soft-pinned objects (Mooncake's "
        "default). Ignored unless the role writes; needs Mooncake 0.3.13 or "
        "newer.")
    group_blocks: bool = Field(
        False,
        telemetry=False,
        description="Put every page of a block (all layer groups and "
        "tensor-parallel shards) into one Mooncake eviction group, so the "
        "master evicts a block whole rather than leaving pages that hold "
        "space but can never hit. Mostly matters under tensor parallelism. "
        "Ignored unless the role writes; needs Mooncake 0.3.13 or newer.")
    stats_interval: Optional[float] = Field(
        None,
        gt=0,
        allow_inf_nan=False,
        telemetry=False,
        description="Seconds between per-rank info-level log lines counting "
        "prefix lookups stopped by a hole the pool evicted from a prefix it "
        "otherwise still holds, and timing each phase of a prefix load. "
        "Only a role that reads the pool counts anything. None disables the "
        "counters at no cost.")
    local_hostname: Optional[str] = Field(
        None,
        telemetry=False,
        description="Address this server's ranks register their segments "
        "under, for peers to reach them at. Derived by default from the "
        "interface that routes to the master. One value covers every rank, so "
        "only set it on a server whose ranks share a node.")
    run_dir: Optional[str] = Field(
        None,
        telemetry=False,
        description="Where this server keeps the Mooncake client config it "
        "renders and each rank's record of the segment it mounted. Required "
        "when a launcher starts one task per rank, as trtllm-llmapi-launch "
        "does, and must not be shared between servers. Defaults to a "
        "temporary directory removed at shutdown.")
    master_timeout: float = Field(
        60.0,
        telemetry=False,
        description="Seconds to wait for the pool manifest to appear and the "
        "master to accept connections. Raise it when the wait spans a "
        "container start on another node. Expiring fails the server at "
        "startup.")
    host_tier_chain: bool = Field(
        False,
        telemetry=False,
        description="Put the pool behind this server's host cache tier: "
        "nothing is written to the pool on compute, and a page the host tier "
        "drops is put to the pool instead. Covers prompt blocks only. Needs a "
        "host tier with no tier below it, a role that writes to the pool, and "
        "no cold-page codec. Multimodal requests are not put.")
    exclusive_pool: bool = Field(
        False,
        telemetry=False,
        description="With host_tier_chain, keep each block in one tier: a "
        "pool hit a synchronous load brought into GPU pages has its pool copy "
        "removed exclusive_delete_delay_s after the load, retried for 4.5 s "
        "more; an asynchronous load keeps it. A "
        "server that finds a block relies on the read lease its lookup takes "
        "(the master's --default_kv_lease_ttl, 10 s by default) to keep the "
        "block until it loads, and a removal the lease still refuses keeps the "
        "copy, so the lease must outlast that lookup-to-load gap and stay "
        "below exclusive_delete_delay_s.")
    exclusive_delete_delay_s: float = Field(
        12.0,
        gt=0,
        allow_inf_nan=False,
        telemetry=False,
        description="With exclusive_pool, seconds from a load to the first "
        "try at removing the loaded blocks' pool copies. Must exceed the "
        "master's --default_kv_lease_ttl, which refuses an earlier removal. "
        "A shorter delay keeps fewer blocks in two tiers at once.")

    local_reuse_backoff: Literal["off", "align"] = Field(
        "off",
        telemetry=False,
        description="How a local prefix match is handled under one-model "
        "speculative decoding, whose draft reads prompt tokens past each "
        "position and so backs every local reuse match off by that lookahead. "
        "'off' drops the backoff: local hits are used whole, and the draft KV "
        "at the tail of a reused block may belong to a different next token, "
        "which can lower draft acceptance. Strict acceptance preserves greedy "
        "output, but relaxed acceptance and seeded sampling can produce "
        "different text. "
        "'align' keeps the backoff and aligns the match down to a block "
        "boundary, so the pool serves the trimmed block (a transfer) along "
        "with the rest of the prefix. Has no effect without one-model "
        "speculative decoding or for a role that does not read the pool.")

    @model_validator(mode="after")
    def _check_host_tier_chain(self) -> "MooncakeStoreConfig":
        """An exclusive pool removes the copies of what the chain puts back."""
        if self.exclusive_pool and not self.host_tier_chain:
            raise ValueError(
                "mooncake_store.exclusive_pool needs host_tier_chain: true")
        return self

    @field_validator("segment_size", "staging_buffer_bytes", mode="after")
    @classmethod
    def _check_sizes(cls, value, info: ValidationInfo):
        """Reject a bad size here rather than in every rank after bringup."""
        from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import \
            parse_size
        name = info.field_name
        try:
            parsed = parse_size(value, strict_units=True)
        except ValueError as exc:
            raise ValueError(f"mooncake_store.{name}: {exc}")
        if name == "segment_size" and parsed < 0:
            raise ValueError(f"mooncake_store.segment_size: {value!r} is "
                             f"{parsed} bytes; it cannot be negative.")
        if name == "staging_buffer_bytes" and parsed <= 0:
            raise ValueError(f"mooncake_store.staging_buffer_bytes: {value!r} "
                             f"is {parsed} bytes; it must be positive.")
        return value


class KvCacheConnectorAdmissionConfig(StrictBaseModel):
    """Admission-time connector queries for the KVCacheManagerV2 scheduler.

    The scheduler asks a connector that declares
    `KvCacheConnectorScheduler.supports_admission_query` for a first context
    chunk's prefix during admission. It asks after it sizes the chunk and
    allocates its pages, and then books the pages that a shifting offer needs.
    Under enable_swa_scratch_reuse, or when a layer group has a sliding window,
    prepare_resources grows those pages instead. When the KV cache cannot give
    those pages, the scheduler still admits the chunk in that iteration. If
    prepare_resources cannot grow them either, it serves only the whole blocks
    that the chunk's pages hold.
    """
    max_uncharged_parks: NonNegativeInt = Field(
        default=0,
        status="prototype",
        description="The maximum number of first context chunks per scheduling "
        "iteration that the scheduler admits without a charge to "
        "max_num_tokens. Each such chunk has at least two KV blocks, and the "
        "connector loads its prefix asynchronously. These chunks still take a "
        "batch slot and keep their pages. The cap limits the batch slots, KV "
        "pages and store reads that they use in each iteration. It has an "
        "effect only with a connector that loads asynchronously, for example "
        "mooncake-store with async_load: true. 0 charges every chunk.")


class KvCacheConnectorConfig(StrictBaseModel):
    """Configuration for the KV Cache Connector.

    Can be configured either by specifying a named preset via ``connector``
    (e.g. ``"lmcache"``), or by providing explicit ``connector_module``,
    ``connector_scheduler_class``, and ``connector_worker_class`` fields.
    When ``connector`` is set, the module/class fields are auto-populated
    from the preset registry and can be omitted.
    """
    connector: Optional[str] = Field(
        None,
        description="Named connector preset (e.g. 'lmcache'). "
        "When set, connector_module/scheduler_class/worker_class are "
        "auto-populated from the preset registry.",
        telemetry=TelemetryField.categorical('lmcache', 'lmcache-mp', 'kvbm',
                                             'mooncake-store'))
    connector_module: Optional[str] = Field(
        None,
        description=
        "The import path to the connector module. It will be imported with `importlib.import_module`."
    )
    connector_scheduler_class: Optional[str] = Field(
        None, description="The class name of the scheduler within the module.")
    connector_worker_class: Optional[str] = Field(
        None, description="The class name of the worker within the module.")
    server_url: Optional[str] = Field(
        None,
        description="URL for an external connector server "
        "(e.g. 'tcp://localhost:5555'). Connectors that run in "
        "multi-process mode use this to reach the cache server.")
    mooncake_store: Optional[MooncakeStoreConfig] = Field(
        None,
        description="Pool topology for the 'mooncake-store' connector. When "
        "set, trtllm-serve provisions the pool during bringup instead of "
        "requiring MOONCAKE_CONFIG_PATH from an external script.")

    transfer_timeout_sec: float = Field(
        default=600.0,
        gt=0,
        allow_inf_nan=False,
        description="Deadline in seconds for an outstanding ADP KV connector "
        "transfer. Checked at polling gates; cannot interrupt blocking callbacks. "
        "Expiration fails all ADP owners and requires process restart. Unused without attention DP."
    )
    control_grace_sec: float = Field(
        default=60.0,
        gt=0,
        allow_inf_nan=False,
        description="Grace period in seconds for pending ADP KV connector "
        "transfers after cancellation or shutdown. Can only shorten the "
        "existing transfer deadline. Expiration fails all ADP owners and requires process restart. "
        "Unused without attention DP.")
    context_only: bool = Field(
        default=False,
        description="Declares a server that only runs context phases, i.e. a "
        "disaggregated context server. A connector that transfers KV is then "
        "allowed with DSpark speculative decoding: drafts are verified, and "
        "rejected, only on the generation server, so the page lists this "
        "connector tracks never shrink. Admission rejects, with a per-request error, any "
        "request that needs decode; context-only requests and beam-width-one "
        "requests with max_tokens=1 are accepted.")

    admission_query: Optional[KvCacheConnectorAdmissionConfig] = Field(
        default=None,
        status="prototype",
        description="Ask the connector for a first context chunk's prefix while "
        "the scheduler admits it, instead of after the batch is final. None "
        "keeps final-batch queries. {} enables admission queries and page "
        "booking, with no booking under enable_swa_scratch_reuse or with a "
        "sliding-window layer group. max_uncharged_parks > 0 also admits "
        "chunks that park for an asynchronous load without a token charge. "
        "Requires KVCacheManagerV2 and disable_overlap_scheduler=True, which "
        "the server checks at startup. It also needs context chunking: "
        "enable_chunked_prefill=True, or the chunking that "
        "kv_cache_config.block_reuse_config.enable_branch_snapshot forces on a "
        "model with SWA layers. Without chunking it has no effect. The "
        "executor ignores it and logs a warning under attention DP, for a "
        "capacity-only role, for prefix-reservation connectors, and for "
        "connectors without supports_admission_query.")

    @model_validator(mode="after")
    def _resolve_preset(self) -> "KvCacheConnectorConfig":
        from tensorrt_llm._torch.pyexecutor.connectors.registry import (
            CONNECTOR_REGISTRY, uses_connector)
        if self.connector is not None:
            preset = CONNECTOR_REGISTRY.get(self.connector)
            if preset is None:
                raise ValueError(
                    f"Unknown connector preset: {self.connector!r}. "
                    f"Known presets: {list(CONNECTOR_REGISTRY)}")
            for k, v in preset.items():
                if getattr(self, k) is None:
                    object.__setattr__(self, k, v)
        if self.connector_module is None:
            raise ValueError(
                "connector_module is required (set 'connector' to use a "
                "named preset, or provide connector_module explicitly)")
        if self.connector_scheduler_class is None:
            raise ValueError("connector_scheduler_class is required")
        if self.connector_worker_class is None:
            raise ValueError("connector_worker_class is required")
        if self.mooncake_store is not None and not uses_connector(
                self, "mooncake-store"):
            raise ValueError(
                "mooncake_store describes a Mooncake pool, but this config "
                f"resolves to connector_module={self.connector_module!r}. "
                "Set connector: mooncake-store, or drop mooncake_store.")
        return self


class StoreHostDonorLateAutoConfig(StrictBaseModel):
    """Size the late donation per GPU from a host-memory budget.

    After warmup each GPU (rank) lends
    ``max(0, host_budget_per_gpu - store_per_gpu - peak - margin_per_gpu
    - startup)``, where ``peak`` is ``head_process_peak_per_gpu`` on the head
    node (the node that runs the pool master and the frontend) and
    ``process_peak_per_gpu`` elsewhere, and ``startup`` is
    ``startup_size_per_node`` over this server's ranks on the node. The
    result is cut to the job's memory bound and rounded down to
    ``granularity`` per NUMA node. AUTO needs a bound: a cgroup v2
    memory.max above the process, or ``job_memory_limit``.
    """
    host_budget_per_gpu: Union[StrictInt, str] = Field(
        status="prototype",
        telemetry=False,
        description="Host memory one GPU may account for (store plus "
        "process), e.g. a quarter of the node's memory on a 4-GPU node.")
    store_per_gpu: Union[StrictInt, str] = Field(
        status="prototype",
        telemetry=False,
        description="Host store this GPU already holds outside the donor "
        "(the KV connector's global segment). Checked against "
        "global_segment_size in $MOONCAKE_CONFIG_PATH when that file is "
        "readable.")
    process_peak_per_gpu: Union[StrictInt, str] = Field(
        status="prototype",
        telemetry=False,
        description="Peak process memory per GPU on a node without the "
        "frontend, measured over a full run.")
    head_process_peak_per_gpu: Union[StrictInt, str] = Field(
        status="prototype",
        telemetry=False,
        description="Peak process memory per GPU on the head node, frontend "
        "included, measured over a full run.")
    margin_per_gpu: Union[StrictInt, str] = Field(
        "2560MiB",
        status="prototype",
        telemetry=False,
        description="Memory per GPU kept out of the donation.")
    head_hosts: Optional[List[str]] = Field(
        None,
        status="prototype",
        telemetry=False,
        description="Host names that count as head nodes. Default: the node "
        "the pool master runs on. A node whose role cannot be determined "
        "counts as a head node.")
    granularity: Union[StrictInt, str] = Field(
        "1GiB",
        status="prototype",
        telemetry=False,
        description="Each NUMA node's late share is rounded down to a "
        "multiple of this.")
    job_memory_limit: Optional[Union[StrictInt, str]] = Field(
        None,
        status="prototype",
        telemetry=False,
        description="Memory limit of this job on the node, checked against "
        "the host memory in use on the node, in addition to any cgroup v2 "
        "memory.max above this process. Device memory on GPU NUMA nodes is "
        "not counted; host pages placed there are. Required for 'auto' when "
        "no cgroup limit applies.")

    @field_validator("host_budget_per_gpu",
                     "store_per_gpu",
                     "process_peak_per_gpu",
                     "head_process_peak_per_gpu",
                     "margin_per_gpu",
                     "granularity",
                     "job_memory_limit",
                     mode="after")
    @classmethod
    def _check_size(cls, value, info: ValidationInfo):
        if value is None:
            return value
        from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import \
            parse_size
        try:
            parsed = parse_size(value, strict_units=True)
        except ValueError as exc:
            raise ValueError(
                f"store_host_donor.late_auto.{info.field_name}: {exc}")
        if parsed < 0:
            raise ValueError(f"store_host_donor.late_auto.{info.field_name}: "
                             f"{value!r} is negative")
        if info.field_name in ("host_budget_per_gpu", "granularity",
                               "job_memory_limit") and parsed == 0:
            raise ValueError(
                f"store_host_donor.late_auto.{info.field_name} must be > 0")
        return value

    @field_validator("head_hosts", mode="after")
    @classmethod
    def _check_head_hosts(cls, value):
        if value is None:
            return value
        hosts = [host.strip() for host in value]
        if not hosts or not all(hosts):
            raise ValueError("store_host_donor.late_auto.head_hosts must be a "
                             f"nonempty list of names, got {value}")
        return hosts


class StoreHostDonorLateMeasuredConfig(StrictBaseModel):
    """Size the late donation from measured host memory.

    After warmup, and on a context server after its first request, a
    background pass lends ``budget - usage - buffer`` every few minutes. The
    budget per GPU in use is ``min(MemTotal / GPUs on the node, cgroup
    memory.max / GPUs in use)``. The usage is the memory that reclaim cannot
    free. No pass lends while the usage slope to the job's end would use up
    the buffer. Lent memory is not taken back.
    """
    buffer_per_gpu: Union[StrictInt, str] = Field(
        "36GiB",
        status="prototype",
        telemetry=False,
        description="Host memory per GPU in use that is kept free and never "
        "lent, also for the growth still to come.")
    head_buffer_per_gpu: Union[StrictInt, str] = Field(
        "64GiB",
        status="prototype",
        telemetry=False,
        description="The same on the head node, which also runs the "
        "frontend and the pool master.")
    budget_per_gpu: Optional[Union[StrictInt, str]] = Field(
        None,
        status="prototype",
        telemetry=False,
        description="Optional cap on the host memory budget per GPU in use.")
    max_lent_per_node: Optional[Union[StrictInt, str]] = Field(
        None,
        status="prototype",
        telemetry=False,
        description="Optional cap on what all measured donors of this job on "
        "a node lend together.")
    head_hosts: Optional[List[str]] = Field(
        None,
        status="prototype",
        telemetry=False,
        description="Host names that count as head nodes. Default: the node "
        "the pool master runs on. A node whose role cannot be determined "
        "counts as a head node.")

    @field_validator("buffer_per_gpu",
                     "head_buffer_per_gpu",
                     "budget_per_gpu",
                     "max_lent_per_node",
                     mode="after")
    @classmethod
    def _check_size(cls, value, info: ValidationInfo):
        if value is None:
            return value
        from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import \
            parse_size
        try:
            parsed = parse_size(value, strict_units=True)
        except ValueError as exc:
            raise ValueError(
                f"store_host_donor.late_measured.{info.field_name}: {exc}")
        if parsed < 0 or (parsed == 0 and info.field_name == "budget_per_gpu"):
            raise ValueError(
                f"store_host_donor.late_measured.{info.field_name}: {value!r} "
                "is out of range")
        return value

    @field_validator("head_hosts", mode="after")
    @classmethod
    def _check_head_hosts(cls, value):
        if value is None:
            return value
        hosts = [host.strip() for host in value]
        if not hosts or not all(hosts):
            raise ValueError("store_host_donor.late_measured.head_hosts must "
                             f"be a nonempty list of names, got {value}")
        return hosts


class StoreHostDonorSsdTierConfig(StrictBaseModel):
    """An SSD tier for every EGM segment this server lends.

    Each EGM owner gets a part of the node's SSD capacity in proportion to its
    segment's share of dram_per_node, under a directory in root. Needs
    protocol 'nvlink' (EGM) and a Mooncake build with SSD offload.
    """
    root: str = Field(
        status="prototype",
        telemetry=False,
        description="Node-local directory the SSD tiers are created in. It "
        "must exist on every node.")
    node_capacity: Union[StrictInt, str] = Field(
        status="prototype",
        telemetry=False,
        description="SSD bytes all owners on a node may use together.")
    dram_per_node: Union[StrictInt, str] = Field(
        status="prototype",
        telemetry=False,
        description="EGM bytes all owners on a node lend together, which "
        "node_capacity is split over.")

    @field_validator("node_capacity", "dram_per_node", mode="after")
    @classmethod
    def _check_size(cls, value, info: ValidationInfo):
        from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import \
            parse_size
        try:
            parsed = parse_size(value, strict_units=True)
        except ValueError as exc:
            raise ValueError(
                f"store_host_donor.ssd_tier.{info.field_name}: {exc}")
        if parsed <= 0:
            raise ValueError(
                f"store_host_donor.ssd_tier.{info.field_name} must be > 0")
        return value


class StoreHostDonorConfig(StrictBaseModel):
    """Host memory, and optionally GPU memory, this server lends to a Mooncake store pool.

    The worker itself registers the memory with the pool's master, so no KV
    connector and no helper process is needed; a server that also runs the
    'mooncake-store' connector keeps its connector client separate. Each
    per-node size is split evenly over the node's CPU NUMA nodes and one of
    this server's ranks per NUMA node registers that share with its memory
    bound there (in a container this needs --cap-add SYS_NICE). Every server
    on a node lends the sizes, and in a disaggregated config a top-level
    store_host_donor is copied into every server section.
    TLLM_DISABLE_STORE_HOST_DONOR=1 turns it off.

    With protocol 'nvlink' the pool is an NVLink pool: every share is EGM
    (host memory the GPUs reach over NVLink-C2C and the NVLink fabric) on a
    Mooncake client of its own.
    """
    master: Optional[str] = Field(
        None,
        status="prototype",
        telemetry=False,
        description="The pool: a master's 'host:port', or the "
        "'file://<manifest>' a master published (as mooncake_store.pool). "
        "Defaults to $MOONCAKE_MASTER, then to $MOONCAKE_CONFIG_PATH.")
    protocol: Literal["rdma", "nvlink"] = Field(
        "rdma",
        status="prototype",
        telemetry=False,
        description="Transport the pool reaches this memory over; it must "
        "match the pool's. 'nvlink' lends EGM segments to an NVLink pool, "
        "each on a client of its own, and needs a Mooncake wheel with the EGM "
        "store pool. Not tcp: the pool commits a tcp segment only when it "
        "writes it, so room checks could not hold.")
    device_name: Optional[str] = Field(
        None,
        status="prototype",
        telemetry=False,
        description="RDMA devices, comma separated. Defaults to every active "
        "InfiniBand device at the host's highest link rate. Mooncake's own "
        "discovery ('auto-discovery', MC_MS_AUTO_DISC) and MC_FORCE_TCP are "
        "refused: they can register over tcp.")
    master_timeout: float = Field(
        60.0,
        gt=0,
        allow_inf_nan=False,
        status="prototype",
        telemetry=False,
        description="Seconds to wait for a 'file://' pool manifest to appear. "
        "Expiring fails the server at startup.")
    startup_size_per_node: Union[StrictInt, str] = Field(
        0,
        status="prototype",
        telemetry=False,
        description="Host bytes per node, for this server's ranks on it, "
        "registered while the model loads, as a binary size ('512GiB') or a "
        "byte count. Each server on a node lends this much.")
    late_size_per_node: Union[StrictInt, str] = Field(
        0,
        status="prototype",
        telemetry=False,
        description="Host bytes per node, for this server's ranks on it, "
        "registered after this server's ranks finished warmup and CUDA graph "
        "capture; other servers on the node may still be starting. 'auto' "
        "sizes it per GPU from the late_auto budget, or from measured memory "
        "with late_measured.")
    numa_nodes: Optional[List[NonNegativeInt]] = Field(
        None,
        status="prototype",
        telemetry=False,
        description="CPU NUMA nodes to split each node's sizes over. Defaults "
        "to every NUMA node with CPUs that this process may allocate on.")
    local_buffer_size: Union[StrictInt, str] = Field(
        "1GiB",
        status="prototype",
        telemetry=False,
        description="Transfer buffer of each donor client, on top of the "
        "lent sizes.")
    local_hostname: Optional[str] = Field(
        None,
        status="prototype",
        telemetry=False,
        description="Address the segments are registered under. Defaults to "
        "the interface that routes to the master.")
    late_mode: Literal["auto", "same_client", "new_client"] = Field(
        "auto",
        status="prototype",
        telemetry=False,
        description="How the late size is registered: mounted on the startup "
        "client ('same_client'), through a second client ('new_client'), or "
        "the former when the Mooncake bindings support it ('auto').")
    late_delay_seconds: NonNegativeFloat = Field(
        0.0,
        status="prototype",
        telemetry=False,
        description="0 registers the late size after warmup, before the "
        "executor starts serving. A positive value registers it that many "
        "seconds after the executor started, on a background thread.")
    late_auto: Optional[StoreHostDonorLateAutoConfig] = Field(
        None,
        status="prototype",
        telemetry=False,
        description="Budget the late size is computed from when "
        "late_size_per_node is 'auto'.")
    late_measured: Optional[StoreHostDonorLateMeasuredConfig] = Field(
        None,
        status="prototype",
        telemetry=False,
        description="Lend from measured host memory when late_size_per_node "
        "is 'auto'; an alternative to late_auto.")
    ssd_tier: Optional[StoreHostDonorSsdTierConfig] = Field(
        None,
        status="prototype",
        telemetry=False,
        description="Give every EGM segment this server lends an SSD tier.")
    hbm_lend_size_per_gpu: Union[StrictInt, str] = Field(
        0,
        status="prototype",
        telemetry=False,
        description="GPU memory each rank lends to the pool, as a binary size "
        "('64GiB') or a byte count. The rank allocates it after CUDA graph "
        "capture, from memory the KV cache leaves free. It needs a Mooncake "
        "binding whose mount_segment takes caller memory, or "
        "hbm_lend_bridge_path; startup refuses the setting otherwise.")
    hbm_lend_bridge_path: Optional[str] = Field(
        None,
        status="prototype",
        telemetry=False,
        description="A native bridge that mounts the GPU memory lend through "
        "the Mooncake client, for a Mooncake binding whose mount_segment "
        "cannot take caller memory. Build it for the Mooncake release this "
        "process imports with "
        "examples/disaggregated/mooncake_gpu_lend/build_bridge.sh; its build "
        "record (<path>.mooncake_store.sha256) must name the Mooncake store "
        "library this process loads.")

    @field_validator("startup_size_per_node",
                     "late_size_per_node",
                     "local_buffer_size",
                     "hbm_lend_size_per_gpu",
                     mode="after")
    @classmethod
    def _check_size(cls, value, info: ValidationInfo):
        from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import \
            parse_size
        if info.field_name == "late_size_per_node" and value == "auto":
            return value
        try:
            parsed = parse_size(value, strict_units=True)
        except ValueError as exc:
            raise ValueError(f"store_host_donor.{info.field_name}: {exc}")
        if parsed < 0:
            raise ValueError(f"store_host_donor.{info.field_name}: {value!r} "
                             "is negative")
        if info.field_name == "local_buffer_size" and parsed == 0:
            raise ValueError("store_host_donor.local_buffer_size must be > 0")
        return value

    @field_validator("numa_nodes", mode="after")
    @classmethod
    def _check_numa_nodes(cls, value):
        if value is not None and (not value or len(set(value)) != len(value)):
            raise ValueError("store_host_donor.numa_nodes must be a nonempty "
                             f"list without duplicates, got {value}")
        return value

    @model_validator(mode="after")
    def _check_lends_something(self) -> "StoreHostDonorConfig":
        from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.config import \
            parse_size
        if self.ssd_tier is not None and self.protocol != "nvlink":
            raise ValueError(
                "store_host_donor.ssd_tier gives EGM owners an SSD tier and "
                "needs protocol 'nvlink'.")
        auto = self.late_size_per_node == "auto"
        sizers = (self.late_auto is not None) + (self.late_measured is not None)
        if sizers != (1 if auto else 0):
            raise ValueError(
                "store_host_donor: late_size_per_node 'auto' takes exactly one "
                "of late_auto and late_measured; a fixed size takes neither.")
        if auto:
            return self
        if (parse_size(self.startup_size_per_node, strict_units=True) == 0
                and parse_size(self.late_size_per_node, strict_units=True) == 0
                and parse_size(self.hbm_lend_size_per_gpu,
                               strict_units=True) == 0):
            raise ValueError(
                "store_host_donor lends nothing: set startup_size_per_node, "
                "late_size_per_node and/or hbm_lend_size_per_gpu, or drop "
                "store_host_donor.")
        return self


class LayerwiseBenchmarksConfig(StrictBaseModel):
    """Configuration for layer-wise benchmarks calibration."""
    calibration_mode: Literal["NONE", "MARK", "COLLECT"] = Field(
        default="NONE",
        description=
        "Instruct the layer-wise benchmarks calibrator to work on MARK mode, or COLLECT mode",
        status="prototype")

    calibration_file_path: Optional[str] = Field(
        default=None,
        description=
        "The file path which the layer-wise benchmarks calibrator saves to or loads from",
        status="prototype")

    calibration_layer_indices: Optional[List[int]] = Field(
        default=None,
        description=
        "Layer indices to filter. If None, all layers are collected in COLLECT mode.",
        status="prototype")

    @model_validator(mode='after')
    def validate_calibration_file_path(self) -> 'LayerwiseBenchmarksConfig':
        if self.calibration_mode == "COLLECT" and not self.calibration_file_path:
            raise ValueError(
                f"Expect calibration_file_path not to be empty when work on {self.calibration_mode} mode"
            )
        return self


class EagleDecodingConfig(DecodingBaseConfig):
    decoding_type: Literal["Eagle"] = Field(default="Eagle")
    use_dynamic_tree: Optional[bool] = Field(
        default=False,
        description="Whether to use dynamic tree (Eagle-2 algorithm).")
    dynamic_tree_max_topK: Optional[int] = Field(
        default=None,
        description=
        "The topK value for each layer when dynamic tree is enabled. Required "
        "when use_dynamic_tree is True; ignored (with a warning) when "
        "use_dynamic_tree is False.")
    _num_draft_hidden_layers: Optional[int] = PrivateAttr(default=None)
    max_non_leaves_per_layer: Optional[int] = Field(
        default=None, description="The number of non-leaves in each layer.")
    eagle3_layers_to_capture: Optional[Set[int]] = Field(
        default=None,
        description=
        "Target model layer indices to capture hidden states from for the EAGLE3 draft model. Defaults to {1, num_layers//2-1, num_layers-4}."
    )
    eagle3_model_arch: Literal["llama3", "mistral_large3"] = Field(
        default="llama3",
        description="The model architecture of the eagle3 model.")
    spec_dec_variant: PositiveInt = Field(
        default=3,
        description=
        "Version of the EAGLE algorithm, 3 for EAGLE3 draft checkpoints. Do "
        "not set manually.")

    @model_validator(mode='after')
    def validate_eagle_config(self) -> 'EagleDecodingConfig':
        if self.max_draft_len is None or self.max_draft_len == 0:
            raise ValueError("max_draft_len must be > 0 for Eagle")

        if self.eagle3_model_arch == "mistral_large3" and self.eagle3_layers_to_capture is None:
            # FIXME find a better way to setup it.
            self.eagle3_layers_to_capture = {-1}

        # Dynamic tree is enabled only by an explicit use_dynamic_tree=True;
        # dynamic_tree_max_topK alone does not turn it on.
        if not self.use_dynamic_tree and self.dynamic_tree_max_topK is not None:
            logger.warning(
                "dynamic_tree_max_topK is set but use_dynamic_tree is False; "
                "ignoring dynamic_tree_max_topK and using the linear draft path."
            )
            self.dynamic_tree_max_topK = None

        # Dynamic tree logic
        if self.use_dynamic_tree:
            self._reject_rejection_options_with("use_dynamic_tree")
            if self.max_draft_len is None or self.max_draft_len <= 0:
                raise ValueError(
                    "max_draft_len should be provided, which indicates the number of drafter layers"
                )
            if self.dynamic_tree_max_topK is None or self.dynamic_tree_max_topK <= 0:
                raise ValueError(
                    "dynamic_tree_max_topK should be provided, which indicates the number of nodes to expand each time"
                )

            default_max_total_draft_tokens = self.dynamic_tree_max_topK * self.max_draft_len

            if self.max_total_draft_tokens is None:
                self.max_total_draft_tokens = default_max_total_draft_tokens
                logger.warning(
                    f"max_total_draft_tokens is not provided, use the default value {default_max_total_draft_tokens} (default_max_total_draft_tokens = dynamic_tree_max_topK * max_draft_len)"
                )
            elif not (self.max_draft_len <= self.max_total_draft_tokens <=
                      default_max_total_draft_tokens):
                raise ValueError(
                    f"max_total_draft_tokens ({self.max_total_draft_tokens}) must be in "
                    f"[max_draft_len ({self.max_draft_len}), dynamic_tree_max_topK * "
                    f"max_draft_len ({default_max_total_draft_tokens})]")

        # Linear tree
        if self.max_total_draft_tokens is None:
            self.max_total_draft_tokens = self.max_draft_len

        return self

    @model_validator(mode="after")
    def validate_speculative_model(self) -> 'EagleDecodingConfig':
        if self.speculative_model is None:
            raise ValueError("Draft model must be provided for EAGLE")
        return self

    @functools.cached_property
    def spec_dec_mode(self):
        from tensorrt_llm._torch.speculative.interface import \
            SpeculativeDecodingMode as TorchSpeculativeDecodingMode
        return TorchSpeculativeDecodingMode.EAGLE3_ONE_MODEL

    @functools.cached_property
    def num_capture_layers(self) -> int:
        """Returns the number of layers to capture of the target model.
        If eagle3_layers_to_capture is not None, return the length of the set.
        Otherwise, assume Eagle3 base set and return 3.
        """
        if self.eagle3_layers_to_capture is not None:
            return len(self.eagle3_layers_to_capture)
        return 3

    @functools.cached_property
    def is_linear_tree(self) -> bool:
        return not self.use_dynamic_tree


class SAEnhancerConfig(StrictBaseModel):
    """Configuration for the Suffix Automaton (SA) draft enhancer.

    Use this to combine SA pattern-matching drafting with another speculative
    decoding method (Eagle3, MTP, PARD).  When provided as ``sa_config`` on a
    decoding config, SA drafting is enabled and may override neural draft
    tokens when the suffix match length meets the *threshold*.

    For standalone SA speculative decoding (no neural drafter), use
    :class:`SADecodingConfig` instead.
    """

    threshold: PositiveInt = Field(
        default=4,
        description="Minimum suffix match length required for the SA output "
        "to override neural draft tokens.")
    enable_global_pool: bool = Field(
        default=False,
        description="When True, each request searches all active SA states "
        "for the longest match, not just its own. Improves acceptance rates "
        "when requests share common patterns.")


class Eagle3DecodingConfig(EagleDecodingConfig):
    decoding_type: Literal["Eagle3"] = Field(default="Eagle3")

    # Backs the dynamic-tree worker's pre-allocated, batch-indexed CUDA buffers
    # (draft_tokens_buffer, history_*_buffer, tree_mask_buffer, etc. in
    # Eagle3OneModelDynamicTreeWorker.__init__). This MUST equal the global
    # max_batch_size: the worker indexes those buffers with batch_idx in
    # [0, global_max_batch_size) at runtime with no bounds check, so any value
    # smaller than the global will OOB during warmup or generation as soon as
    # batch_idx exceeds this capacity (illegal memory access). It is therefore
    # exposed as a PrivateAttr -- not a user-tunable knob -- and is
    # auto-populated by py_executor_creator from the global max_batch_size.
    _max_batch_size: Optional[int] = PrivateAttr(default=None)

    sa_config: Optional[SAEnhancerConfig] = Field(
        default=None,
        status="beta",
        description="Optional Suffix Automaton configuration. When set, "
        "combines SA drafting with Eagle3 speculative decoding.")


class SaveHiddenStatesDecodingConfig(DecodingBaseConfig):
    decoding_type: Literal["SaveState"] = Field(default="SaveState")
    output_directory: str = Field(
        description=
        "Directory path where hidden states data files will be saved. The directory is created if it does not exist."
    )
    write_interval: int = Field(
        default=20,
        description=
        "Number of requests to process before writing accumulated hidden states to disk. Lower values write more frequently but may impact performance."
    )
    file_prefix: str = Field(
        default="data",
        description=
        "Prefix for output filenames. Files are saved as '<file_prefix>_<iteration>.pt' containing input_ids and hidden_state tensors."
    )
    eagle3_layers_to_capture: Optional[Set[int]] = Field(
        default=None,
        description=
        "Set of target model layer indices to capture hidden states from for EAGLE3 draft model training. "
        "Use -1 to indicate the final post-norm hidden state. If not provided, defaults to capturing 3 intermediate layers "
        "plus the post-norm hidden state. When provided, -1 is automatically added if not present."
    )

    max_total_draft_tokens: Optional[int] = Field(
        default=1,
        init=False,
        description=
        "Internal field, not user-configurable. Fixed to 1 since this mode captures hidden states without draft token generation."
    )

    _last_hidden_in_save: bool = PrivateAttr(default=True)

    def model_post_init(self, __context):
        self._last_hidden_in_save = True
        if self.eagle3_layers_to_capture is None or -1 not in self.eagle3_layers_to_capture:
            # This variable is queried to determine whether we should write the final hidden state
            # to the aux_hidden_states buffer.
            self._last_hidden_in_save = False
        elif len(self.eagle3_layers_to_capture) == 0:
            raise ValueError(
                "eagle3_layers_to_capture must be non-empty if provided")

    @functools.cached_property
    def spec_dec_mode(self):
        from tensorrt_llm._torch.speculative.interface import \
            SpeculativeDecodingMode as TorchSpeculativeDecodingMode
        return TorchSpeculativeDecodingMode.SAVE_HIDDEN_STATES

    @functools.cached_property
    def num_capture_layers(self):
        """Returns the number of layers to save.
        The following hidden states are saved:
        - If eagle3_layers_to_capture is None, save the eagle3 base set plus
        the post norm last hidden state.
        - Otherwise, save the specified layers plus the post norm last hidden state.

        The saved data will contain two tensors, hidden_states and aux_hidden_states.
        * hidden_states will contain the last post norm state.
        * aux_hidden_states will contain all other captured layers. The last hidden state
        will also be included in this tensor if you explicitly captured layer -1.

        Note that if you set layers to capture to {-1}, aux_hidden_states won't exist.
        """
        if self.eagle3_layers_to_capture is None:
            return 4
        return len(self.eagle3_layers_to_capture) + int(
            -1 not in self.eagle3_layers_to_capture)


class UserProvidedDecodingConfig(DecodingBaseConfig):
    decoding_type: Literal["User_Provided"] = Field(default="User_Provided")
    # Cannot use real type annotations due to circular imports
    drafter: object = Field(
        description=
        "User-provided Drafter instance implementing the prepare_draft_tokens() method for custom draft token generation. "
        "See tensorrt_llm/_torch/speculative/drafter.py for the Drafter base class interface."
    )  # Type is Drafter
    resource_manager: object = Field(
        default=None,
        description=
        "Optional user-provided BaseResourceManager instance for managing resources (memory, caches) during drafting. "
        "Called to prepare/free resources before/after target model forward passes."
    )  # Type is Optional[ResourceManager]

    @model_validator(mode="after")
    def set_max_total_draft_tokens(self):
        self.max_total_draft_tokens = self.max_draft_len  # Current UserProvided only supports linear tree
        return self


class NGramDecodingConfig(DecodingBaseConfig):
    """Configuration for NGram drafter speculative decoding."""
    decoding_type: Literal["NGram"] = Field(default="NGram")
    max_matching_ngram_size: PositiveInt = Field(
        default=2,
        description=
        "The length maximum of searching tokens (can be understood as length maximum of input tokens "
        "to search).")
    is_keep_all: bool = Field(
        default=True,
        description=
        "Whether to keep all candidate pattern-matches pairs, only one "
        "match is kept for each pattern if False.")
    is_use_oldest: bool = Field(
        default=True,
        description="Whether to provide the oldest match when pattern is hit, "
        "the newest one is provided if False.")
    is_public_pool: bool = Field(
        default=True,
        description="Whether to use a common pool for all requests, or the pool "
        "is private for each request if False.")

    @model_validator(mode="after")
    def validate_ngram_config(self):
        if self.max_draft_len is None or self.max_draft_len <= 0:
            raise ValueError("max_draft_len must be > 0 for NGram")
        self.max_total_draft_tokens = self.max_draft_len  # Current NGram only supports linear tree
        return self

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"


class SADecodingConfig(DecodingBaseConfig):
    """Configuration for standalone Suffix Automaton (SA) speculative decoding.

    Uses a GPU-native suffix automaton for pattern matching. Drafting runs
    inside the target model forward; supports CUDA graph and overlap scheduler.

    To combine SA with a neural drafter (Eagle3, MTP, PARD) instead of using
    it standalone, pass :class:`SAEnhancerConfig` via ``sa_config``.
    """
    decoding_type: Literal["SA"] = Field(default="SA")
    max_matching_ngram_size: int = Field(
        default=-1,
        description="Positive value (e.g., 3): fixed-size ngram matching. "
        "-1: longest possible match via suffix automaton. 0 is invalid.")
    enable_global_pool: bool = Field(
        default=False,
        description="When True, each request searches all active SA states "
        "for the longest match, not just its own. Improves acceptance rates "
        "when requests share common patterns. "
        "Limitations: at most 1024 concurrent slots; suffix matching is "
        "capped at 64 tokens per request.")

    global_pool_size: Optional[PositiveInt] = Field(
        default=None,
        description="Number of SA slots in the global pool. "
        "When None and enable_global_pool=True, defaults to "
        "max(64, max_batch_size) — a fixed-size pool independent of batch size. "
        "When set explicitly, must be >= max_batch_size. "
        "Completed requests' SA states are retained in the pool for "
        "cross-request search until the pool is full, at which point "
        "the oldest completed request is evicted. "
        "Only effective when enable_global_pool=True.")

    @model_validator(mode='after')
    def validate_sa_config(self):
        if self.max_matching_ngram_size == 0:
            raise ValueError(
                "max_matching_ngram_size must be > 0 (fixed ngram) or -1 (longest match). "
                "Got 0.")
        if self.enable_global_pool and self.max_matching_ngram_size != -1 and not (
                1 <= self.max_matching_ngram_size <= 64):
            raise ValueError(
                "max_matching_ngram_size must be -1 (longest match) or in [1, 64] "
                "when enable_global_pool is True. "
                f"Got {self.max_matching_ngram_size}.")
        if self.max_draft_len is None or self.max_draft_len <= 0:
            raise ValueError("max_draft_len must be > 0 for SA")
        if self.global_pool_size is not None:
            if self.global_pool_size < 1:
                raise ValueError("global_pool_size must be >= 1")
            if not self.enable_global_pool:
                raise ValueError(
                    "global_pool_size requires enable_global_pool=True")
        self.max_total_draft_tokens = self.max_draft_len
        return self

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"


class DraftTargetDecodingConfig(DecodingBaseConfig):
    decoding_type: Literal["Draft_Target"] = Field(default="Draft_Target")

    @model_validator(mode="after")
    def validate_draft_target_config(self):
        if self.max_draft_len is None or self.max_draft_len <= 0:
            raise ValueError("max_draft_len must be > 0 for DraftTarget")
        if self.speculative_model is None:
            raise ValueError(
                "speculative_model must be specified for DraftTarget")
        self.max_total_draft_tokens = self.max_draft_len  # Current DraftTarget only supports linear tree
        return self

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    @functools.cached_property
    def spec_dec_mode(self):
        from tensorrt_llm._torch.speculative.interface import \
            SpeculativeDecodingMode as TorchSpeculativeDecodingMode
        return TorchSpeculativeDecodingMode.DRAFT_TARGET_ONE_MODEL


class MTPDecodingConfig(DecodingBaseConfig):
    decoding_type: Literal["MTP"] = Field(default="MTP")
    use_relaxed_acceptance_for_thinking: bool = Field(
        default=False,
        description=
        "Enable relaxed acceptance during thinking phase for reasoning models. Accepts draft tokens matching any top-K candidate instead of exact top-1."
    )
    relaxed_topk: PositiveInt = Field(
        default=1,
        description=
        "Number of top candidate tokens to consider for relaxed acceptance. Draft token is accepted if it matches any of these."
    )
    relaxed_delta: NonNegativeFloat = Field(
        default=0.0,
        description=
        "Probability threshold for relaxed acceptance. Only candidates with prob >= (top-1 prob - delta) are kept."
    )
    use_mtp_vanilla: bool = Field(
        default=False,
        description=
        "Force vanilla MTP mode (sequential MTP layers). When False, uses EAGLE-style MTP for single-layer checkpoints."
    )
    use_dynamic_tree: bool = Field(
        default=False,
        description=
        "Enable EAGLE-style dynamic-tree drafting for one-model MTP. When True, "
        "each draft step expands dynamic_tree_max_topK candidates per node and the "
        "tree is verified against the target, instead of a linear chain.")
    dynamic_tree_max_topK: Optional[int] = Field(
        default=None,
        description=
        "Top-K candidates expanded per node per draft layer when use_dynamic_tree "
        "is enabled. Required when use_dynamic_tree is True; ignored (with a "
        "warning) when use_dynamic_tree is False.")

    draft_lm_head_dtype: Literal["auto", "mxfp8"] = Field(
        default="auto",
        status="prototype",
        description=
        "LM head that greedy MTP-Eagle drafts are sampled from. 'auto': the target LM head. 'mxfp8': an "
        "MXFP8 copy of the BF16 vocabulary-parallel head (SM 100 / SM 103 with the CuTe DSL, no attention "
        "DP), read by a fused GEMV + argmax for draft passes of up to 16 rows; it changes the drafts, so the "
        "acceptance length, but never the output.")

    draft_moe_dtype: Literal["auto", "nvfp4"] = Field(
        default="auto",
        status="prototype",
        description=
        "Routed experts of an MTP layer that the checkpoint keeps in BF16. 'auto': as loaded. 'nvfp4': quantized "
        "to NVFP4 at load time (weight scales from the weights, fixed activation scales) and run on the "
        "TRTLLM-gen MoE like the target layers; it changes the drafts, so the acceptance length, but never "
        "the output.")

    # Internal max batch size for dynamic-tree worker buffers.
    _max_batch_size: Optional[int] = PrivateAttr(default=None)

    sa_config: Optional[SAEnhancerConfig] = Field(
        default=None,
        status="beta",
        description="Optional Suffix Automaton configuration. When set, "
        "combines SA drafting with MTP speculative decoding.")

    # Internal field: number of MTP layers in the model checkpoint.
    # Auto-populated from pretrained_config by update_spec_config_from_model_config.
    # Do not set manually.
    num_nextn_predict_layers: Optional[int] = Field(
        default=None,
        init=False,
        description="Number of MTP layers in the model checkpoint. "
        "Auto-populated from the target pretrained config, or from "
        "speculative_model's config.json when MTP heads are loaded separately. "
        "Do not set manually.")

    begin_thinking_phase_token: NonNegativeInt = Field(
        default=128798,
        description=
        "Token ID marking start of thinking phase. Relaxed acceptance only applies within this phase."
    )
    end_thinking_phase_token: NonNegativeInt = Field(
        default=128799,
        description=
        "Token ID marking end of thinking phase. Strict acceptance resumes after this."
    )

    @model_validator(mode="before")
    @classmethod
    def _remap_deprecated_num_nextn_predict_layers(cls, data):
        if isinstance(data, dict) and "num_nextn_predict_layers" in data:
            logger.warning(
                "MTPDecodingConfig: 'num_nextn_predict_layers' is deprecated and will be "
                "removed in a future release. Use 'max_draft_len' instead.")
            if "max_draft_len" not in data:
                data = dict(data)
                data["max_draft_len"] = data.pop("num_nextn_predict_layers")
            else:
                data = dict(data)
                data.pop("num_nextn_predict_layers")
        return data

    @model_validator(mode="after")
    def set_max_total_draft_tokens(self):
        # None means update_spec_config_from_model_config resolves it from checkpoint.
        if self.max_draft_len is not None:
            if self.max_draft_len <= 0:
                raise ValueError("max_draft_len must be > 0 for MTP")

        # Dynamic tree is enabled only by an explicit use_dynamic_tree=True;
        # dynamic_tree_max_topK alone does not turn it on.
        if not self.use_dynamic_tree and self.dynamic_tree_max_topK is not None:
            logger.warning(
                "dynamic_tree_max_topK is set but use_dynamic_tree is False; "
                "ignoring dynamic_tree_max_topK and using the linear draft path."
            )
            self.dynamic_tree_max_topK = None

        if self.use_relaxed_acceptance_for_thinking:
            self._reject_rejection_options_with(
                "use_relaxed_acceptance_for_thinking")
        # Dynamic tree defaults max_total_draft_tokens to topK * max_draft_len.
        if self.use_dynamic_tree:
            self._reject_rejection_options_with("use_dynamic_tree")
            if self.max_draft_len is None:
                raise ValueError(
                    "max_draft_len must be set when use_dynamic_tree is True")
            if self.dynamic_tree_max_topK is None or self.dynamic_tree_max_topK <= 0:
                raise ValueError(
                    "dynamic_tree_max_topK must be > 0 when use_dynamic_tree is True"
                )
            default_max_total_draft_tokens = self.dynamic_tree_max_topK * self.max_draft_len
            if self.max_total_draft_tokens is None:
                self.max_total_draft_tokens = default_max_total_draft_tokens
                logger.warning(
                    f"max_total_draft_tokens is not provided, use the default value {default_max_total_draft_tokens} (default_max_total_draft_tokens = dynamic_tree_max_topK * max_draft_len)"
                )
            elif not (self.max_draft_len <= self.max_total_draft_tokens <=
                      default_max_total_draft_tokens):
                raise ValueError(
                    f"max_total_draft_tokens ({self.max_total_draft_tokens}) must be in "
                    f"[max_draft_len ({self.max_draft_len}), dynamic_tree_max_topK * "
                    f"max_draft_len ({default_max_total_draft_tokens})]")
        elif self.max_draft_len is not None:
            self.max_total_draft_tokens = self.max_draft_len  # linear chain
        return self

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    @property
    def num_capture_layers(self) -> int:
        # MTP_EAGLE_ONE_MODEL passes the target model's hidden_states straight
        # to the MTP layer (see Eagle3OneModelWorker.prepare_1st_drafter_inputs
        # / _run_draft_forward, both gated on self.is_mtp_eagle), so no capture
        # buffer is needed and we skip allocation to avoid disabling
        # post-MLP/MoE fusion via the layer-capture hook.
        return 0

    @property
    def spec_dec_mode(self):
        from tensorrt_llm._torch.speculative.interface import \
            SpeculativeDecodingMode as TorchSpeculativeDecodingMode

        # num_nextn_predict_layers is set from the model's pretrained config by
        # update_spec_config_from_model_config. Treat None (before model load) as 1.
        n = self.num_nextn_predict_layers if self.num_nextn_predict_layers is not None else 1
        if n == 1 and not self.use_mtp_vanilla:
            return TorchSpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL
        return TorchSpeculativeDecodingMode.MTP


def sparse_offload_speculation_error(
        spec_config: DecodingBaseConfig, *, allow_speculation: bool,
        max_batch_size: Optional[int]) -> Optional[str]:
    """Explain an unsupported speculative configuration before sizing offload buffers."""
    if not allow_speculation:
        return (
            "This sparse attention backend does not support speculative decoding with KV "
            "cache offload. Remove speculative_config or disable "
            "sparse_attention_config.enable_kv_cache_offload.")
    if not (isinstance(spec_config, MTPDecodingConfig)
            and spec_config.spec_dec_mode.is_mtp_eagle_one_model()
            and spec_config.max_total_draft_tokens == spec_config.max_draft_len
            and not spec_config.use_dynamic_tree):
        return (
            "Sparse KV cache offload is validated only with one-model MTP-Eagle drafting a linear chain. "
            "Use speculative_config.decoding_type MTP without use_mtp_vanilla or use_dynamic_tree, "
            "or disable sparse_attention_config.enable_kv_cache_offload.")
    if spec_config.draft_len_schedule and not (
            spec_config._translated_from_max_concurrency and max_batch_size
            is not None and spec_config.max_concurrency is not None
            and spec_config.max_concurrency >= max_batch_size):
        field = "max_concurrency" if spec_config._translated_from_max_concurrency else "draft_len_schedule"
    elif (spec_config.acceptance_rate_window_size
          or 0) > 0 and (spec_config.acceptance_rate_threshold or 0) > 0:
        field = "the acceptance-rate fallback"
    else:
        return None
    return (
        "Sparse KV cache offload does not support speculative decoding with a variable draft length. "
        f"Disable {field} or sparse_attention_config.enable_kv_cache_offload.")


class PARDDecodingConfig(DecodingBaseConfig):
    """Configuration for PARD (Parallel Draft) speculative decoding.

    PARD is a target-independent speculative decoding method that uses
    mask tokens to predict multiple draft tokens in parallel within a
    single forward pass.

    Key features:
    - Target-independent: doesn't use target model hidden states
    - Parallel prediction: all K draft tokens in one forward pass
    - Shared mask token: uses the same mask_token_id across all positions

    Reference: https://arxiv.org/pdf/2504.18583
    """
    mask_token_id: Optional[int] = Field(
        default=None,
        description=
        "The token ID used as a mask token for parallel draft prediction. "
        "If None, it will be read from the draft model config (typically vocab_size)."
    )

    decoding_type: Literal["PARD"] = Field(default="PARD")

    sa_config: Optional[SAEnhancerConfig] = Field(
        default=None,
        status="beta",
        description="Optional Suffix Automaton configuration. When set, "
        "combines SA drafting with PARD speculative decoding.")

    @model_validator(mode="after")
    def set_max_total_draft_tokens(self):
        self.max_total_draft_tokens = self.max_draft_len
        return self

    @property
    def tokens_per_gen_step(self) -> int:
        """PARD needs 2K tokens per gen request: K+1 accepted + K-1 masks."""
        return 2 * self.max_draft_len

    def get_runtime_tokens_per_gen_step(self, runtime_draft_len: int) -> int:
        """PARD needs 2K runtime tokens per gen request for logical draft length K."""
        return 1 if runtime_draft_len == 0 else 2 * runtime_draft_len

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    @functools.cached_property
    def spec_dec_mode(self):
        from tensorrt_llm._torch.speculative.interface import \
            SpeculativeDecodingMode as TorchSpeculativeDecodingMode
        return TorchSpeculativeDecodingMode.PARD


# Backbone fields a speculators drafter nests under transformer_layer_config.
# The rest of that dict (flex_attention_backend, use_cache, ...) is training
# configuration.
_SPECULATORS_BACKBONE_KEYS = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "hidden_act",
    "rms_norm_eps",
    "max_position_embeddings",
    "vocab_size",
    "attention_bias",
    "attention_dropout",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "initializer_range",
    "rope_parameters",
)
_SPECULATORS_DSPARK_HEAD_KEYS = (
    "markov_rank",
    "markov_head_type",
    "enable_confidence_head",
    "confidence_head_with_markov",
    "draft_vocab_size",
)


def is_speculators_dspark_config(config_dict: dict) -> bool:
    """Whether a drafter ``config.json`` is a speculators-format DSpark drafter.

    The vLLM speculators format (e.g. RedHatAI/Kimi-K3-speculator.dspark) has
    no top-level ``model_type``: it names the algorithm in
    ``speculators_model_type`` and nests the backbone under
    ``transformer_layer_config``.
    """
    return (config_dict.get("speculators_model_type") == "dspark"
            and isinstance(config_dict.get("transformer_layer_config"), dict))


def _resolve_speculators_dspark_layer_types(layer: dict, num_layers: int,
                                            causal_swa: bool) -> list[str]:
    """Derive per-layer attention types for a translated speculators DSpark config."""
    if not causal_swa:
        return ["full_attention"] * num_layers
    explicit = layer.get("layer_types")
    if explicit:
        return list(explicit)
    max_window_layers = layer.get("max_window_layers")
    if max_window_layers is not None:
        boundary = int(max_window_layers)
        return [
            "full_attention" if i < boundary else "sliding_attention"
            for i in range(num_layers)
        ]
    return ["sliding_attention"] * num_layers


def translate_speculators_dspark_config(config_dict: dict) -> dict:
    """Translate a speculators-format DSpark ``config.json`` for TRT-LLM.

    The result is the config TRT-LLM's GQA DSpark drafter reads. Any other
    config is returned unchanged.

    - The qwen3 backbone is flattened from ``transformer_layer_config``.
    - ``aux_hidden_state_layer_ids`` name the layer whose input is captured;
      ``target_layer_ids`` name the 0-indexed layer whose output is, so each id
      is one less.
    - Non-causal sliding windows are dropped (the drafter attention backends
      reject them); causal windows (explicit ``is_causal=True``, or
      ``sliding_window_non_causal is False`` when ``is_causal`` is not set,
      with ``use_sliding_window`` and ``sliding_window``) are preserved.
      An explicit ``is_causal`` takes precedence over ``sliding_window_non_causal``
      and is forwarded on the translated config.
    - The checkpoint's ``block_size`` is not carried over: the runtime block
      follows ``max_draft_len``.

    The weights need no renaming. Every config.json reader of the drafter
    (model config, spec config resolution, the context-buffer budget) goes
    through this function, so they all see the same drafter.
    """
    if not is_speculators_dspark_config(config_dict):
        return config_dict
    layer = config_dict["transformer_layer_config"]
    if layer.get("model_type") != "qwen3":
        raise ValueError(
            "speculators DSpark drafters are supported with a qwen3 backbone; "
            f"this one has model_type {layer.get('model_type')!r}")
    aux_layer_ids = config_dict.get("aux_hidden_state_layer_ids")
    if (not isinstance(aux_layer_ids, list) or not aux_layer_ids or any(
            type(layer_id) is not int or layer_id < 1
            for layer_id in aux_layer_ids)):
        raise ValueError(
            "a speculators DSpark drafter needs aux_hidden_state_layer_ids to be "
            "a non-empty list of positive integers (>= 1, excluding bool) "
            "(layer 0's input is the embedding output, which is not captured); "
            f"got {aux_layer_ids}")
    num_layers = layer["num_hidden_layers"]
    dflash_config = {
        "target_layer_ids": [layer_id - 1 for layer_id in aux_layer_ids]
    }
    if config_dict.get("mask_token_id") is not None:
        dflash_config["mask_token_id"] = config_dict["mask_token_id"]
    translated = {
        key: layer[key]
        for key in _SPECULATORS_BACKBONE_KEYS if key in layer
    }
    explicit_is_causal = config_dict.get("is_causal")
    if explicit_is_causal is None:
        explicit_is_causal = layer.get("is_causal")
    if explicit_is_causal is not None:
        declares_causal_window = bool(explicit_is_causal)
    else:
        declares_causal_window = (config_dict.get("sliding_window_non_causal")
                                  is False)
    causal_swa = (declares_causal_window
                  and bool(layer.get("use_sliding_window"))
                  and layer.get("sliding_window") is not None)
    translated.update(
        architectures=["Qwen3ForCausalLM"],
        model_type="qwen3",
        tie_word_embeddings=bool(config_dict.get("tie_word_embeddings", False)),
        torch_dtype=(config_dict.get("dtype") or config_dict.get("torch_dtype")
                     or "bfloat16"),
        use_sliding_window=causal_swa,
        sliding_window=int(layer["sliding_window"]) if causal_swa else None,
        max_window_layers=(int(layer["max_window_layers"]) if causal_swa
                           and layer.get("max_window_layers") is not None else
                           num_layers),
        layer_types=_resolve_speculators_dspark_layer_types(
            layer, num_layers, causal_swa),
        dflash_config=dflash_config,
    )
    if explicit_is_causal is not None:
        translated["is_causal"] = bool(explicit_is_causal)
    if causal_swa:
        translated["sliding_window_non_causal"] = False
    rope_theta = (layer.get("rope_parameters") or {}).get("rope_theta")
    if rope_theta is not None:
        translated["rope_theta"] = rope_theta
    for key in _SPECULATORS_DSPARK_HEAD_KEYS:
        if config_dict.get(key) is not None:
            translated[key] = config_dict[key]
    return translated


def dflash_context_attention_window(
        draft_config: "PretrainedConfig") -> Optional[int]:
    """Widest context-attention window over a DFlash/DSpark drafter's layers.

    Layers resolve as in ``DFlashForCausalLM``: the ``dflash_config`` SWA
    window by ``dspark_layer_window_size``, then the HF fields. None when any
    layer attends to its whole context, or when no layers are declared.
    """
    from tensorrt_llm._torch.pyexecutor.config_utils import (
        dspark_layer_window_size, get_layer_attention_window)
    dflash_cfg = getattr(draft_config, "dflash_config", None) or {}
    swa_window = int(dflash_cfg.get("swa_window_size", 0) or 0)
    use_swa = bool(dflash_cfg.get("use_swa", False)) and swa_window > 0
    layer_types = getattr(draft_config, "layer_types", None)
    num_layers = int(getattr(draft_config, "num_hidden_layers", 0) or 0)
    windows = []
    for layer_idx in range(num_layers):
        left, _ = dspark_layer_window_size(use_swa, swa_window, layer_types,
                                           layer_idx)
        if left >= 0:
            window = left + 1
        else:
            window = get_layer_attention_window(draft_config, layer_idx)
        if window is None:
            return None
        windows.append(window)
    return max(windows) if windows else None


def dspark_context_attention_window(model_dir: str,
                                    trust_remote_code: bool = False
                                    ) -> Optional[int]:
    """Widest context-attention window of a standalone DSpark drafter.

    Reads the config the drafter is built from (``load_pretrained_config``), so
    checkpoint formats normalize as at runtime. ``trust_remote_code`` is the
    user's setting: a checkpoint whose config needs remote code raises without
    it. An MLA-shaped drafter attends to its whole context, so it has no window.
    """
    from tensorrt_llm._torch.model_config import hf_remote_code_lock
    from tensorrt_llm._torch.pyexecutor.config_utils import (
        is_mla_dspark_drafter, load_pretrained_config)
    with hf_remote_code_lock():
        config = load_pretrained_config(model_dir,
                                        trust_remote_code=trust_remote_code)
    if is_mla_dspark_drafter(config):
        return None
    return dflash_context_attention_window(config)


def _draft_checkpoint_config(speculative_model) -> Optional[dict]:
    """The drafter checkpoint's ``config.json`` in TRT-LLM's form.

    None when it is not a readable local file.
    """
    if speculative_model is None:
        return None
    draft_config_path = os.path.join(str(speculative_model), "config.json")
    if not os.path.exists(draft_config_path):
        return None
    with open(draft_config_path) as f:
        return translate_speculators_dspark_config(json.load(f))


def _is_mla_dflash_drafter(draft_config: Optional[dict]) -> bool:
    """Whether a drafter ``config.json`` declares an MLA DFlash drafter."""
    return draft_config is not None and (draft_config.get("dflash_config")
                                         or {}).get("attention_mode") == "mla"


def is_lilicorr_checkpoint(architectures: Optional[List[str]],
                           dflash_config: dict) -> bool:
    """Whether a DFlash drafter checkpoint requires the LiLiCorr candidate scorer."""
    return bool(
        dflash_config.get("projector_type") == "lilicorr"
        or dflash_config.get("lilicorr_enabled", False)
        or "LiLiCorrDraftModel" in (architectures or []))


def is_dflash2_checkpoint(architectures: Optional[List[str]],
                          dflash_config: dict) -> bool:
    """Whether a DFlash drafter checkpoint declares DFlash 2 features."""
    return (
        int(dflash_config.get("conv_kernel_size", 0) or 0) > 0
        or int(dflash_config.get("selector_rank", 0) or 0) > 0
        or any("dflash2" in str(arch).lower().replace("_", "").replace("-", "")
               for arch in (architectures or [])))


class DFlashDecodingConfig(DecodingBaseConfig):
    """Configuration for DFlash speculative decoding.

    DFlash is a target-dependent speculative decoding method that uses
    hidden states from specific target model layers as cross-attention
    context in the draft model to predict multiple draft tokens in parallel.

    Key features:
    - Target-dependent: uses hidden states from target model layers
    - Parallel prediction: all K draft tokens in one forward pass
    - Cross-attention: draft model attends to target hidden states

    Reference: https://arxiv.org/pdf/2602.06036
    """
    mask_token_id: Optional[int] = Field(
        default=None,
        description=
        "The token ID used as a mask token for parallel draft prediction. "
        "If None, it will be read from the draft model config (dflash_config.mask_token_id)."
    )

    target_layer_ids: Optional[List[int]] = Field(
        default=None,
        description=
        "List of target model layer indices whose hidden states are captured "
        "for cross-attention in the draft model. If None, read from the draft "
        "model config (dflash_config.target_layer_ids).")

    context_recompute_tail: Optional[int] = Field(
        default=0,
        description=
        "Number of prompt-tail tokens to recompute through the target forward "
        "when a request takes a KV-cache prefix hit, so the drafter's "
        "hidden-state context covers them (reused tokens never pass a target "
        "forward, which otherwise degrades acceptance length exactly when "
        "prefix caching helps most). 0 (the default) disables the recompute: "
        "the feature is opt-in, because recomputing reused tokens trades TTFT "
        "and prefill throughput for acceptance length and disables "
        "KV-connector prefix loads for the recomputed span. None resolves "
        "from the draft model config: dflash_config.swa_window_size when the "
        "drafter's context attention is windowed (a tail of the window size "
        "reproduces the no-reuse drafter inputs exactly), else -1. -1 forces "
        "a full re-prefill on a hit. Prefix reuse ahead of the recomputed "
        "tail is kept. Requires chunked prefill and the all_reusable "
        "block-reuse policy, and sliding-window attention layers are "
        "unsupported on the V1 KV cache manager; the KV cache managers "
        "disable it with a warning otherwise.")

    decoding_type: Literal["DFlash"] = Field(default="DFlash")

    spec_dec_variant: Optional[PositiveInt] = Field(
        default=None,
        description=
        "Version of the DFlash algorithm: 2 for a DFlash 2 draft checkpoint, "
        "1 otherwise. None until the draft checkpoint's config.json has been "
        "read, which for a HF repo id happens only after download. Do not set "
        "manually.")

    attention_backend: Literal["VANILLA", "TRTLLM", "FA4"] = Field(
        default="VANILLA",
        description=
        "Attention backend for DFlash pooled-context cross-attention, independent "
        "of the drafter's standard attention modules. VANILLA uses FlashAttention "
        "with a contiguous context K/V cache and runs anywhere. TRTLLM uses "
        "TRTLLM-Gen FMHA (via FlashInfer) over a private paged context K/V cache "
        "and supports SM100/SM103 only. FA4 uses the flash-attn CuTe DSL kernels "
        "on the same paged cache and supports SM90 only.")

    skip_ctx_buffer_budget_check: bool = Field(
        default=False,
        description=
        "Skip the config-time check that the pooled-context K/V buffers fit in "
        "the memory left free after the KV-cache pool commits. The estimate is "
        "deliberately conservative; set this to proceed when you know the "
        "device has the headroom. The token-budget check is not affected.")

    @model_validator(mode="after")
    def set_max_total_draft_tokens(self):
        self.max_total_draft_tokens = self.max_draft_len
        return self

    def resolve_from_checkpoint(self, trust_remote_code: bool = False) -> None:
        """Fill unset fields from the draft checkpoint's ``config.json``.

        Must run once ``speculative_model`` names a local directory:
        ``target_layer_ids`` has no usable default, and without it no target
        hidden states are captured. Called from validation for a local path,
        and again from model loading once a HF repo id has been downloaded.
        Reads the JSON directly, so ``trust_remote_code`` is unused here.
        """
        if self.speculative_model is None:
            return
        draft_config_path = os.path.join(str(self.speculative_model),
                                         "config.json")
        if not os.path.exists(draft_config_path):
            return
        with open(draft_config_path) as f:
            draft_cfg = translate_speculators_dspark_config(json.load(f))
        dflash_cfg = draft_cfg.get("dflash_config", {})

        if self.target_layer_ids is None:
            layer_ids = dflash_cfg.get("target_layer_ids")
            if layer_ids is not None:
                self.target_layer_ids = layer_ids
        if self.mask_token_id is None:
            mask_id = dflash_cfg.get("mask_token_id")
            if mask_id is not None:
                self.mask_token_id = mask_id
        architectures = draft_cfg.get("architectures")
        self.spec_dec_variant = 2 if (
            is_dflash2_checkpoint(architectures, dflash_cfg)
            and not is_lilicorr_checkpoint(architectures, dflash_cfg)) else 1
        if self.context_recompute_tail is None:
            # Reached only when the user explicitly set None (the default is 0,
            # recompute off): auto-resolve the tail from the drafter geometry.
            # A windowed drafter can never attend to prompt context beyond
            # the most recent swa_window_size tokens (context K/V come
            # straight from projected target hidden states, so the receptive
            # field does not grow with drafter depth): recomputing that tail
            # reproduces the no-reuse drafter inputs exactly. A non-windowed
            # drafter needs the whole prompt, hence full re-prefill.
            swa_window = dflash_cfg.get("swa_window_size")
            if dflash_cfg.get("use_swa") and swa_window:
                self.context_recompute_tail = int(swa_window)
            else:
                self.context_recompute_tail = -1

        # The drafter is trained for one block size. Another size still runs,
        # but acceptance length drops, so warn rather than silently serving a
        # slower configuration.
        block_size = dflash_cfg.get("block_size")
        if block_size is not None and block_size != self.max_draft_len + 1:
            logger.warning(
                f"DFlash drafter {self.speculative_model} was trained with "
                f"block_size={block_size}, but max_draft_len="
                f"{self.max_draft_len} gives a runtime block size of "
                f"{self.max_draft_len + 1}. Set max_draft_len="
                f"{block_size - 1} to match the checkpoint; acceptance length "
                "is likely to be lower otherwise.")

    @property
    def tokens_per_gen_step(self) -> int:
        """DFlash only needs K+1 tokens per gen request (K drafts + 1 bonus).

        The draft produces its own mask queries internally; passing mask
        fillers through the target is pure wasted work at large batch size.
        """
        return self.max_draft_len + 1

    def get_runtime_tokens_per_gen_step(self, runtime_draft_len: int) -> int:
        """DFlash needs K+1 runtime tokens per gen request (K drafts + 1 bonus)."""
        return 1 + runtime_draft_len

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    @functools.cached_property
    def spec_dec_mode(self):
        from tensorrt_llm._torch.speculative.interface import \
            SpeculativeDecodingMode as TorchSpeculativeDecodingMode
        return TorchSpeculativeDecodingMode.DFLASH


class DSparkDecodingConfig(DecodingBaseConfig):
    """Configuration for DSpark speculative decoding.

    DSpark (DeepSeek) is a target-dependent, "semi-parallel" speculative
    decoding method. Like DFlash it captures hidden states from several target
    layers as cross-attention context and drafts a whole block in a single
    backbone forward, but it additionally refines the per-position draft logits
    with a lightweight sequential head (a low-rank Markov head, optionally an RNN
    head). A confidence head can score each draft position for verification
    scheduling without truncating the proposed block. Confidence scheduling is
    opt-in; the default configuration retains native full-block verification.

    Key features:
    - Target-dependent: captures hidden states from ``target_layer_ids``.
    - Semi-parallel: one block backbone forward + cheap sequential head refine.
    - Full-block proposals: confidence scoring does not change the draft tokens
      or the standard target-verification acceptance rule.

    Reference: DeepSeek DeepSpec (https://github.com/deepseek-ai/DeepSpec).
    """
    # Set when validation defaults block_size to max_draft_len before a hub
    # drafter's config.json is readable; resolve_draft_config_fields then
    # checks the downloaded checkpoint's block size.
    _block_size_defaulted: bool = PrivateAttr(default=False)

    mask_token_id: Optional[int] = Field(
        default=None,
        description=
        "Token ID used as the mask/noise token for parallel draft prediction. "
        "If None, read from the draft model config (dspark_noise_token_id).")

    target_layer_ids: Optional[List[int]] = Field(
        default=None,
        description=
        "Target model layer indices whose hidden states are captured for "
        "cross-attention in the draft model. If None, read from the draft model "
        "config (dspark_target_layer_ids).")

    block_size: Optional[PositiveInt] = Field(
        default=None,
        description=
        "Number of draft positions produced per block. If None, read from the "
        "draft model config (dspark_block_size). Should equal max_draft_len.")

    markov_rank: Optional[int] = Field(
        default=None,
        description=
        "Low-rank dimension of the Markov head logit-bias. If None, read from "
        "the draft model config (dspark_markov_rank). 0 disables the head.")

    markov_head_type: Optional[Literal["vanilla", "gated", "rnn"]] = Field(
        default=None,
        description=
        "Type of the sequential refinement head used within a block. If None, "
        "read from the draft model config (dspark_markov_head_type), "
        "defaulting to \"vanilla\".")

    context_recompute_tail: Optional[int] = Field(
        default=0,
        ge=-1,
        status="prototype",
        description=
        "Prompt-tail tokens to recompute through the target forward when a "
        "request takes a KV-cache prefix hit, so a standalone DSpark drafter "
        "gets context K/V for reused tokens. Acceptance drops on hits with "
        "or without a draft KV pool paired with the target's block reuse, so "
        "the tail trades TTFT for acceptance in either layout. 0 "
        "(default) disables it; -1 forces a full re-prefill on a hit; None "
        "resolves from the draft model config to the drafter's attention "
        "window when every layer's context attention is windowed, else -1 (0 "
        "for the embedded drafter). A disaggregated context server recomputes "
        "only when the draft layers share the target's KV cache manager, the "
        "one layout whose draft pages reach the generation server. A smaller tail trades acceptance length for TTFT. The V2 "
        "KV cache manager requires the all_reusable block-reuse policy; the "
        "V1 manager requires chunked prefill and no sliding-window target "
        "layers; otherwise the managers disable it with a warning. On "
        "recurrent-state targets a positive tail becomes -1 (full re-prefill).")

    use_ancestral_draft_sampling: bool = Field(
        default=False,
        status="prototype",
        description=
        "Sampled drafts of a standalone drafter with a Markov head are drawn "
        "ancestrally when the deployment drops the sampling filters "
        "(advanced_sampling_mode='no_topk_no_topp'): each position is sampled "
        "given the token drawn before it by a fused Triton chain, so the stored "
        "proposals are the drafter's joint distribution, which raises "
        "acceptance. If true, all other sampled drafts are drawn ancestrally "
        "too, at one sampler call per draft position. False (default) chains "
        "the Markov bias of the other sampled drafts through the greedy argmax "
        "and samples every position at once. "
        "Requires use_rejection_sampling=True; standalone drafters only, not "
        "supported with confidence scheduling.")

    enable_confidence_scheduling: bool = Field(
        default=False,
        description=
        "Enable confidence-guided selection of a measured verifier-token budget "
        "for decode-only batches. The full physical draft block is still "
        "proposed; target verification and acceptance rules are unchanged. "
        "Requires trained confidence-head weights and a cost table "
        "(confidence_cost_table_path). Native verification is kept whenever no "
        "compact budget is predicted to win by confidence_min_predicted_gain.",
        status="prototype")

    confidence_cost_table_path: Optional[str] = Field(
        default=None,
        description=
        "Path to a DSpark cost table: measured decode step times per physical "
        "K, rank-local CUDA-graph batch size and verifier-token budget. One "
        "file may hold several K values; the entry for max_draft_len is used. "
        "Generate one with `python -m tensorrt_llm.tools.dspark_profile_costs`. "
        "Required when enable_confidence_scheduling=True.",
        status="prototype")

    confidence_calibration_path: Optional[str] = Field(
        default=None,
        description=
        "Path to a JSON file with per-position temperature-scaling values "
        "(key 'sts_temperatures' or 'temperatures') used to calibrate the "
        "confidence head. A vector longer than max_draft_len is truncated to "
        "its first max_draft_len entries, so one file serves every K. If None, "
        "the raw sigmoid is used.",
        status="prototype")

    confidence_min_predicted_gain: NonNegativeFloat = Field(
        default=0.04,
        description=
        "Minimum predicted relative goodput gain (expected accepted tokens per "
        "millisecond) a compact verifier budget needs over native "
        "verification before it is selected. Larger values keep native "
        "verification more often.",
        status="prototype")

    enable_fused_confidence_scheduler: bool = Field(
        default=True,
        description=
        "Re-rank which draft positions are verified on the GPU, using the "
        "confidence of the block being verified rather than the previous "
        "step's host copy. The verifier budget is still chosen on the host. "
        "On by default; set False to rank on the host only, which drops a "
        "device pass and a full input rebuild on compact steps. Only used when "
        "enable_confidence_scheduling=True and the overlap scheduler is on; "
        "with disable_overlap_scheduler=True, ranking stays on the host.",
        status="prototype")

    decoding_type: Literal["DSpark"] = Field(default="DSpark")

    attention_backend: Literal["AUTO", "VANILLA", "TRTLLM", "CUTEDSL"] = Field(
        default="AUTO",
        description=
        "Block-decode attention backend for a standalone DSpark drafter (one "
        "shipped as its own checkpoint, not inside the target's mtp.* "
        "namespace). Ignored by the embedded DeepSeek-V4-Pro draft. Independent "
        "of the backend that builds the drafter's own attention modules.\n\n"
        "AUTO resolves per drafter family and is right unless you are pinning a "
        "kernel: TRTLLM for a GQA backbone, which degrades when its kernel is "
        "missing, and CUTEDSL for an MLA one, which raises. TRTLLM needs "
        "FlashInfer and SM100/SM103. CUTEDSL is MLA-only: one cute-dsl MLA "
        "decode pass over context and block, on SM100/SM103/SM107. Which "
        "kernel each name selects: MLADSparkForCausalLM.")

    context_kv_only: bool = Field(
        default=False,
        status="prototype",
        description=
        "On a disaggregated context server, fold the standalone DSpark "
        "drafter's projection into target hidden-state capture during prefill. "
        "Requires a target that declares support for projected capture and "
        "draft KV transfer. Leave disabled on generation servers.")

    context_kv_dtype: Literal["auto"] = Field(
        default="auto",
        status="prototype",
        description=
        "Use the standalone DSpark drafter's native context KV storage dtype. "
        "Only 'auto' is supported.")

    # Checkpoint adapters own the model-specific draft metadata. These runtime
    # attributes travel with the resolved config but are not public arguments.
    _draft_model_config: Optional[dict] = PrivateAttr(default=None)
    _draft_weights_in_target: bool = PrivateAttr(default=False)

    @property
    def needs_separate_draft_weights(self) -> bool:
        # Weight ownership is independent of the worker and its KV-cache layout.
        return not self._draft_weights_in_target

    @model_validator(mode="after")
    def validate_ancestral_draft_sampling(self) -> "DSparkDecodingConfig":
        """Ancestral drafting acts only on rejection-sampled drafts."""
        if self.use_ancestral_draft_sampling and not self.use_rejection_sampling:
            raise ValueError("use_ancestral_draft_sampling=True requires "
                             "use_rejection_sampling=True.")
        return self

    @model_validator(mode="after")
    def validate_confidence_scheduling(self):
        if not self.enable_confidence_scheduling:
            # A static config copied from a dynamic one may keep the
            # confidence paths; they are simply unused.
            return self

        if self.max_draft_len == 1:
            # Physical K1 has no smaller verifier window, so confidence
            # scheduling can only add control-path work. Resolve it to the
            # ordinary feature-off configuration before any runtime component
            # observes the config.
            logger.warning(
                "DSpark confidence scheduling has no compact tier below the "
                "native K1 layout; using the feature-off static K1 path.")
            self.enable_confidence_scheduling = False
            return self
        if (self.draft_len_schedule is not None
                or self.max_concurrency is not None):
            raise ValueError(
                "DSpark confidence scheduling cannot be combined with "
                "draft_len_schedule or max_concurrency: each one selects how "
                "many draft tokens a step verifies. Unset them or disable "
                "confidence scheduling.")
        if not self.confidence_cost_table_path:
            raise ValueError(
                "DSpark confidence scheduling requires confidence_cost_table_path. "
                "Generate a cost table with `python -m "
                "tensorrt_llm.tools.dspark_profile_costs` or point to an "
                "existing one; graph coverage and K are checked at engine "
                "start.")
        # Confidence scheduling admits greedy requests only under rejection
        # sampling, so none of these options would ever act.
        self._reject_rejection_options_with("enable_confidence_scheduling")
        if self.use_ancestral_draft_sampling:
            raise ValueError(
                "use_ancestral_draft_sampling=True is not supported "
                "with enable_confidence_scheduling=True.")
        return self

    @model_validator(mode="after")
    def set_max_total_draft_tokens(self):
        self.max_total_draft_tokens = self.max_draft_len
        return self

    @property
    def tokens_per_gen_step(self) -> int:
        """DSpark needs K+1 tokens per gen request (K drafts + 1 bonus).

        The draft produces its own mask queries internally; passing mask
        fillers through the target is pure wasted work at large batch size.
        """
        return self.max_draft_len + 1

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"

    def resolve_context_recompute_tail(self,
                                       trust_remote_code: bool = False) -> None:
        """Resolve ``context_recompute_tail: None`` from the drafter's window.

        The drafter's context K/V are per-token projections of target hidden
        states, so recomputing its attention window restores exactly its
        inputs; an unwindowed drafter resolves to -1, the embedded one to 0.
        Stays None until a hub drafter's ``config.json`` is downloaded
        (``resolve_from_checkpoint`` retries). ``trust_remote_code`` is the
        user's setting for reading the drafter config.
        """
        if self.context_recompute_tail is not None:
            return
        if self.speculative_model is None or self.draft_is_embedded_in_target:
            self.context_recompute_tail = 0
            return
        draft_config_path = os.path.join(str(self.speculative_model),
                                         "config.json")
        if not os.path.exists(draft_config_path):
            return
        try:
            window = dspark_context_attention_window(
                str(self.speculative_model), trust_remote_code)
        except Exception as error:
            raise ValueError(
                "context_recompute_tail=None resolves from the DSpark drafter "
                f"config at {self.speculative_model}, which failed to load "
                f"({error}). Set an explicit integer context_recompute_tail, or "
                "trust_remote_code=True if the config needs remote code."
            ) from error
        self.context_recompute_tail = int(window) if window else -1
        if window:
            reason = f"the drafter's {window}-token attention window"
        else:
            reason = ("the drafter has an unwindowed layer, so a prefix-cache "
                      "hit re-prefills the whole prompt")
        logger.info(f"DSpark context_recompute_tail resolved to "
                    f"{self.context_recompute_tail} ({reason}).")

    def resolve_draft_config_fields(self) -> None:
        """Fill unset ``target_layer_ids`` / ``mask_token_id`` / ``block_size`` /
        ``markov_rank`` from the drafter's ``config.json``, and reject a
        ``target_layer_ids`` override that does not match it.

        Runs during validation for a local drafter and again from
        ``resolve_from_checkpoint`` once a hub repo id is downloaded; without
        it no target hidden states are captured. A missing ``config.json`` is
        left for the later call. Once the drafter is local, a ``block_size``
        that validation defaulted to ``max_draft_len`` must match the
        checkpoint's, as it must for a drafter that was local at validation.
        """
        if self.speculative_model is None:
            return
        if self.context_kv_only and self.draft_is_embedded_in_target:
            raise ValueError(
                "context_kv_only requires a standalone DSpark drafter.")
        # Several checkpoint spellings are in the wild for the same knobs
        # and all are accepted here, because a key the reader misses is
        # not an error -- it silently falls back to a default and the
        # drafter degrades (a markov_rank read as 0 skips the Markov
        # head entirely, costing acceptance with no warning):
        #   - top-level ``dspark_*``  (DeepSeek-V4-Pro)
        #   - nested ``dflash_config``  (SpecForge / RadixArk drafters)
        #   - nested ``dspark_config``  (forward compatibility)
        #   - plain top-level keys  (TorchSpec drafters)
        # V4.1 wraps the language model settings in ``text_config``;
        # prefer that scope, retaining the top-level legacy fallback.
        draft_config_path = os.path.join(str(self.speculative_model),
                                         "config.json")
        if os.path.exists(draft_config_path):
            with open(draft_config_path) as f:
                draft_cfg = translate_speculators_dspark_config(json.load(f))
            text_cfg = draft_cfg.get("text_config") or {}

            def _dspark_get(
                    key: str,
                    top_level_key: str) -> Optional[Union[List[int], int]]:
                for scope in (text_cfg, draft_cfg):
                    for source, name in ((scope.get("dspark_config") or {},
                                          key), (scope.get("dflash_config")
                                                 or {}, key),
                                         (scope, top_level_key), (scope, key)):
                        value = source.get(name)
                        if value is not None:
                            return value
                return None

            # The checkpoint's ``dspark_target_layer_ids`` is
            # authoritative: it fixes both which target hidden states
            # were captured during draft training and the input width of
            # ``main_proj`` (hidden_size * num_capture_layers). If the
            # user leaves ``target_layer_ids`` unset we copy it verbatim
            # (order preserved, since the projection columns are
            # order-dependent). An explicit override that does not match
            # the checkpoint list exactly would either mismatch the
            # projection shape at runtime (different count) or feed the
            # draft hidden states it was not trained on (same count,
            # different layers), so reject it during validation.
            ckpt_layer_ids = _dspark_get("target_layer_ids",
                                         "dspark_target_layer_ids")
            if self.target_layer_ids is None:
                if ckpt_layer_ids is not None:
                    self.target_layer_ids = list(ckpt_layer_ids)
            elif ckpt_layer_ids is not None and list(
                    self.target_layer_ids) != list(ckpt_layer_ids):
                raise ValueError(
                    "DSpark target_layer_ids must match the checkpoint's "
                    "dspark_target_layer_ids exactly (the draft "
                    "projection weights are trained for that specific "
                    f"layer set); got override {self.target_layer_ids} "
                    f"but the checkpoint specifies {list(ckpt_layer_ids)}. "
                    "Leave target_layer_ids unset to use the checkpoint "
                    "value.")
            if self.mask_token_id is None:
                mask_id = _dspark_get("mask_token_id", "dspark_noise_token_id")
                if mask_id is not None:
                    self.mask_token_id = mask_id
            if self.block_size is None or self._block_size_defaulted:
                block_size = _dspark_get("block_size", "dspark_block_size")
                if block_size is not None:
                    if (self.block_size is not None
                            and int(block_size) != self.block_size):
                        raise ValueError(
                            "DSpark block_size must equal max_draft_len; the "
                            f"drafter checkpoint has block_size={block_size} "
                            f"and max_draft_len={self.max_draft_len}")
                    self.block_size = int(block_size)
                    self._block_size_defaulted = False
            if self.markov_rank is None:
                markov_rank = _dspark_get("markov_rank", "dspark_markov_rank")
                if markov_rank is not None:
                    self.markov_rank = markov_rank

    def resolve_from_checkpoint(self, trust_remote_code: bool = False) -> None:
        """Resolve the checkpoint-derived fields once a hub repo id is downloaded.

        Called by ``CachedModelLoader`` after it swaps the repo id for the
        local directory. The embedded-vs-standalone probe was memoized against
        the repo id, which it cannot read, so it is dropped and re-probed.
        The other checkpoint fields (``target_layer_ids`` and the rest), which
        validation could not read from a repo id, are filled here too.
        """
        self.__dict__.pop("draft_is_embedded_in_target", None)
        self.resolve_draft_config_fields()
        self.resolve_context_recompute_tail(trust_remote_code)
        if self.context_recompute_tail is None:
            logger.warning(
                f"DSpark drafter {self.speculative_model} has no readable "
                "config.json, so context_recompute_tail=None cannot resolve "
                "from its attention window; the KV cache managers treat it as "
                "-1 (a full re-prefill on every prefix-cache hit).")

    @functools.cached_property
    def draft_is_embedded_in_target(self) -> bool:
        """True for the embedded (DeepSeek-V4-Pro) flavour of the DSpark draft.

        DSpark ships in two shapes, and they need different runtime plumbing:

        - embedded: the draft is the ``mtp.*`` namespace of the *target*
          checkpoint. The V4 worker uses a rolling captured-context window,
          and the V4.1 worker uses draft pages in the target's CSA2 KV manager.
        - standalone: the draft is its own checkpoint with a registry-resolved
          backbone, served by ``DFlashWorker`` and its paged draft KV cache.

        Both are ``decoding_type: DSpark``, so every dispatch that must tell
        them apart -- draft-model builder, worker, spec metadata, and the
        separate-draft-KV-cache decision -- reads this one flag instead of
        re-deriving it. That is what keeps those decisions from drifting apart:
        a builder and a worker that disagree produce a draft model whose
        attributes the worker does not have.

        The probe is the weight index rather than a config field because the
        index is authoritative and cannot be left unset; ``model_type`` is the
        fallback for a checkpoint whose index file is absent. Resolution is
        memoized here and warmed during ``TorchLlmArgs`` validation, so the
        filesystem probe happens once in the main process -- not per rank, and
        never at forward or CUDA-graph-capture time.
        """
        ckpt_dir = self.speculative_model
        if ckpt_dir is None:
            return False
        ckpt_dir = str(ckpt_dir)

        for name in ("model.safetensors.index.json",
                     "pytorch_model.bin.index.json"):
            index = os.path.join(ckpt_dir, name)
            if not os.path.isfile(index):
                continue
            try:
                with open(index, encoding="utf-8") as f:
                    weight_map = json.load(f).get("weight_map", {})
            except (OSError, ValueError):
                break
            # An index that parsed is authoritative both ways. Falling through
            # to model_type here would classify a standalone V4-shaped drafter
            # as embedded, and that only surfaces much later, inside
            # count_dspark_stages.
            return any(re.match(r"^mtp\.\d+\.", key) for key in weight_map)

        config_path = os.path.join(ckpt_dir, "config.json")
        if os.path.isfile(config_path):
            try:
                with open(config_path, encoding="utf-8") as f:
                    return json.load(f).get("model_type") in (
                        "deepseek_v4", "deepseek_v41", "deepseek_v41_text")
            except (OSError, ValueError):
                return False
        return False

    @functools.cached_property
    def spec_dec_mode(self):
        from tensorrt_llm._torch.speculative.interface import \
            SpeculativeDecodingMode as TorchSpeculativeDecodingMode
        return TorchSpeculativeDecodingMode.DSPARK


class AutoDecodingConfig(DecodingBaseConfig):
    """Configuration for auto speculative decoding.

    This config will automatically select a good, draft-model free
    speculation algorithm with some heuristic.

    Attributes that are inherited from the base class are ignored.
    """

    decoding_type: Literal["AUTO"] = Field(default="AUTO")

    @model_validator(mode="after")
    def set_max_total_draft_tokens(self):
        self.max_total_draft_tokens = self.max_draft_len  # Current Auto only supports linear tree
        return self

    def supports_backend(self, backend: str) -> bool:
        return backend == "pytorch"


class PromptTokenCacheConfig(StrictBaseModel):
    """Token ids of earlier prompts, shared by all serving frontends of a node.

    A multi-turn prompt repeats the previous turn's prompt; frontends that support the
    cache tokenize only the text after the longest cached prefix. The ids always equal a
    full tokenization.
    """

    path: str = Field(
        description=
        "Directory for the cache on a node-local file system such as a tmpfs, created "
        "if missing. Every frontend of the server must use the same directory.",
        status="prototype")
    max_bytes: PositiveInt = Field(
        description=
        "Cap on the space the entries take in ``path``, each counted in whole "
        "file system blocks (pages on a tmpfs); the least recently used "
        "entries are evicted first.",
        status="prototype")


class PrometheusMetricsConfig(StrictBaseModel):
    """Configuration for Prometheus metrics collection.

    Groups all Prometheus-related parameters including custom histogram bucket
    boundaries for latency metrics.
    """

    e2e_request_latency_buckets: Optional[List[float]] = Field(
        default=None,
        description=
        "Custom histogram bucket boundaries (in seconds) for trtllm_e2e_request_latency_seconds. "
        "Defaults to built-in values when unset.",
        status="prototype")

    time_to_first_token_buckets: Optional[List[float]] = Field(
        default=None,
        description=
        "Custom histogram bucket boundaries (in seconds) for trtllm_time_to_first_token_seconds. "
        "Defaults to built-in values when unset.",
        status="prototype")

    time_per_output_token_buckets: Optional[List[float]] = Field(
        default=None,
        description=
        "Custom histogram bucket boundaries (in seconds) for trtllm_time_per_output_token_seconds. "
        "Defaults to built-in values when unset.",
        status="prototype")

    request_queue_time_buckets: Optional[List[float]] = Field(
        default=None,
        description=
        "Custom histogram bucket boundaries (in seconds) for trtllm_request_queue_time_seconds. "
        "Defaults to built-in values when unset.",
        status="prototype")

    request_prefill_time_buckets: Optional[List[float]] = Field(
        default=None,
        description=
        "Custom histogram bucket boundaries (in seconds) for trtllm_request_prefill_time_seconds. "
        "Defaults to built-in values when unset.",
        status="prototype")

    request_decode_time_buckets: Optional[List[float]] = Field(
        default=None,
        description=
        "Custom histogram bucket boundaries (in seconds) for trtllm_request_decode_time_seconds. "
        "Defaults to built-in values when unset.",
        status="prototype")

    request_inference_time_buckets: Optional[List[float]] = Field(
        default=None,
        description=
        "Custom histogram bucket boundaries (in seconds) for trtllm_request_inference_time_seconds. "
        "Defaults to built-in values when unset.",
        status="prototype")

    @field_validator(
        "e2e_request_latency_buckets",
        "time_to_first_token_buckets",
        "time_per_output_token_buckets",
        "request_queue_time_buckets",
        "request_prefill_time_buckets",
        "request_decode_time_buckets",
        "request_inference_time_buckets",
    )
    @classmethod
    def validate_histogram_buckets(cls, v: Optional[List[float]],
                                   info) -> Optional[List[float]]:
        """Validate that histogram bucket lists are non-empty and strictly increasing."""
        if v is None:
            return v
        if len(v) == 0:
            raise ValueError(
                f"{info.field_name} must not be empty when provided.")
        if any(a >= b for a, b in zip(v, v[1:])):
            raise ValueError(
                f"{info.field_name} must be strictly increasing, got {v}.")
        return v


class RayPlacementConfig(StrictBaseModel):
    """Configuration for Ray GPU workers placement.
    Currently, this config is only used with AsyncLLM for RL scenarios.
    """
    defer_workers_init: bool = Field(
        default=False,
        description="Defer Ray worker initialization until async setup.")

    placement_groups: Optional[List[Any]] = Field(
        default=None,
        description="List of Ray placement groups, one per node. "
        "Each element must be a ray.util.placement_group.PlacementGroup instance."
    )

    placement_bundle_indices: Optional[List[List[int]]] = Field(
        default=None,
        description=
        "List of lists of bundle indices. The outer list corresponds to "
        "`placement_groups`. Each inner list specifies the bundle indices to use within "
        "that placement group. For example, if `placement_groups=[pg1, pg2]`, "
        "`[[0, 1], [0, 1]]` assigns bundles 0 and 1 from `pg1` and bundles 0 and 1 from `pg2`."
    )

    per_worker_gpu_share: Optional[float] = Field(
        default=None,
        description="GPU fraction per worker for colocation scenarios. "
        "Example: 0.1 means 10 actors can share one GPU. Defaults to 1.0 (one actor per GPU)."
    )

    @model_validator(mode='after')
    def validate_ray_placement(self) -> 'RayPlacementConfig':
        has_pgs = self.placement_groups is not None
        has_indices = self.placement_bundle_indices is not None

        if has_pgs != has_indices:
            raise ValueError(
                "placement_groups and placement_bundle_indices must be provided together"
            )

        if has_pgs:
            if len(self.placement_groups) != len(self.placement_bundle_indices):
                raise ValueError(
                    f"placement_groups length ({len(self.placement_groups)}) must equal "
                    f"placement_bundle_indices length ({len(self.placement_bundle_indices)})"
                )
            if PlacementGroup is None:
                raise ValueError(
                    "Ray must be installed to use `placement_groups`")

            for i, pg in enumerate(self.placement_groups):
                if not isinstance(pg, PlacementGroup):
                    raise TypeError(
                        f"placement_groups[{i}] must be a Ray PlacementGroup, "
                        f"got {type(pg).__name__}")

        if self.per_worker_gpu_share is not None:
            if not (0 < self.per_worker_gpu_share <= 1.0):
                raise ValueError(
                    f"per_worker_gpu_share must be between 0 and 1.0, "
                    f"got {self.per_worker_gpu_share}")

        return self


class ExecutorMemoryType(StrEnum):
    """Types of GPU memory used by executor.

    These are used by the sleep/wakeup feature to target specific type of memory.
    """
    SAMPLER = "sampler"
    DRAFTER = "drafter"
    GUIDED_DECODER = "guided_decoder"
    SPEC_RESOURCES = "spec_resource_manager"
    INIT_KV_CACHE = "_no_capture_init_kv_cache"
    INIT_EXTRA_RESOURCES = "_no_capture_init_extra_resources"
    MODEL_EXTRA = "model_extra"
    EXTRA_RESOURCES = "executor_extra"
    KV_CACHE = "kv_cache"
    MODEL_ENGINE_MAIN = "model"
    MODEL_ENGINE_DRAFT = "draft_model"
    MODEL_WEIGHTS_MAIN = "model_weights"
    MODEL_WEIGHTS_DRAFT = "draft_model_weights"


_RUNTIME_MEMORY_TYPES = tuple(
    memory_type for memory_type in ExecutorMemoryType
    if memory_type not in (ExecutorMemoryType.INIT_KV_CACHE,
                           ExecutorMemoryType.INIT_EXTRA_RESOURCES))


class RuntimeMemoryStatus(StrictBaseModel):
    """Runtime-memory admission state and its terminal failure category."""

    state: Literal["running", "parking", "parked", "waking", "failed"] = Field(
        description="Current runtime-memory admission state.")
    parked_tags: list[ExecutorMemoryType] = Field(
        default_factory=list,
        description=
        "Memory tags that remain released, sorted lexicographically by value.")
    failure_reason: Literal["checkpoint", "sleep_wakeup"] | None = Field(
        default=None,
        description="Operation category that first closed admission permanently. "
        "None means no recorded terminal failure; this is not serving readiness."
    )

    @field_validator("parked_tags")
    @classmethod
    def sort_parked_tags(cls, parked_tags):
        return sorted(parked_tags, key=lambda tag: tag.value)


@dataclass
class _SleepConfigDefaultFactory:
    """Picklable replacement for ``lambda: default_mode`` in SleepConfig's defaultdict."""

    default_mode: Any

    def __call__(self) -> Any:
        return self.default_mode


# The memory monitor's bounds and defaults. The monitor's ``settings`` module
# keeps the same values for its environment variables; a test keeps the two
# equal, since this module cannot import the monitor at definition time.
#: Longest interval: a week, far below ``threading.TIMEOUT_MAX``.
_MEMORY_MONITOR_MAX_INTERVAL_S = 7 * 24 * 3600.0
_MEMORY_MONITOR_MIN_PERIODIC_INTERVAL_S = 1.0
_MEMORY_MONITOR_DEFAULT_OOM_INTERVAL_S = 60.0
_MEMORY_MONITOR_MAX_PERIODIC_FILES = 100


class MemoryMonitorConfig(StrictBaseModel):
    """Configuration for the GPU memory monitor.

    Each field corresponds to a ``TLLM_MEM_MONITOR*`` environment variable;
    a variable set to a non-blank value overrides the field, and
    ``TorchLlmArgs`` applies it when the arguments are validated. See
    ``docs/source/features/memory-monitor.md``.
    """

    mode: Literal["off", "oom", "full"] = Field(
        default="oom",
        description="'oom' reports out-of-memory errors that the executor's "
        "own error handling sees (including matching PyTorch allocator "
        "failures escaping startup), with component rows for a matching "
        "PyTorch snapshot; 'full' also records startup tags and live-block "
        "Python stacks, reports when startup completes, compares later reports "
        "with that point and reports out-of-memory errors seen anywhere in "
        "the process; 'off' produces no reports on its own. YAML's unquoted "
        "off and on (booleans) and 0 and 1 are read as 'off' and 'full'. "
        "Overridden by TLLM_MEM_MONITOR.")
    ranks: Optional[List[NonNegativeInt]] = Field(
        default=None,
        min_length=1,
        description="Ranks that report; all ranks when unset. Each must be "
        "below the job's world size. Overridden by TLLM_MEM_MONITOR_RANKS.")
    record_stacks: bool = Field(
        default=False,
        description="In 'full' mode, continue recording the Python stack of "
        "every live PyTorch allocation while serving (live startup allocations "
        "already carry Python stacks in full mode) so that unattributed "
        "PyTorch memory is broken down by the code that allocated it. Slows "
        "every PyTorch allocation while serving; meant for reproducing a "
        "problem. Overridden by TLLM_MEM_MONITOR_STACKS.")
    periodic_report_interval_s: Optional[float] = Field(
        default=None,
        ge=_MEMORY_MONITOR_MIN_PERIODIC_INTERVAL_S,
        le=_MEMORY_MONITOR_MAX_INTERVAL_S,
        allow_inf_nan=False,
        description="In 'full' mode, report every this many seconds while "
        "serving, at most once a week. Overridden by "
        "TLLM_MEM_MONITOR_INTERVAL, where 0 turns the periodic report off.")
    oom_report_interval_s: float = Field(
        default=_MEMORY_MONITOR_DEFAULT_OOM_INTERVAL_S,
        ge=0.0,
        le=_MEMORY_MONITOR_MAX_INTERVAL_S,
        allow_inf_nan=False,
        description="Minimum seconds between two out-of-memory reports, at "
        "most a week. Overridden by TLLM_MEM_MONITOR_OOM_INTERVAL.")
    report_dir: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Directory to which every report except on-demand ones "
        "is also written, one file per report. It is created readable by its "
        "owner only, and only the newest "
        f"{_MEMORY_MONITOR_MAX_PERIODIC_FILES} periodic reports of each rank "
        "and process are kept. Overridden by TLLM_MEM_MONITOR_DIR.")

    #: Fields whose value came from a ``TLLM_MEM_MONITOR*`` variable, so that
    #: messages name the variable rather than the field.
    _from_environment: frozenset = PrivateAttr(default_factory=frozenset)

    @field_validator("mode",
                     mode="before",
                     json_schema_input_type=Union[Literal["off", "oom", "full",
                                                          "0", "1"], bool,
                                                  Literal[0, 1]])
    @classmethod
    def _mode_from_yaml_scalar(cls, value: object) -> object:
        """Read YAML's unquoted ``off``/``on`` and ``0``/``1`` as modes.

        ``yaml.safe_load`` turns ``mode: off`` into ``False`` and ``mode: 1``
        into ``1``. ``bool`` is checked first because it is an ``int``.
        """
        if isinstance(value, bool):
            return "full" if value else "off"
        if isinstance(value, (int, str)) and str(value) in ("0", "1"):
            return "full" if str(value) == "1" else "off"
        return value


class SleepConfig(StrictBaseModel):
    """Configuration for the LLM sleep/wakeup feature."""

    restore_modes: dict[
        ExecutorMemoryType, Literal["NONE", "MEMSET", "CPU", "PINNED"]
        | _VirtualMemoryRestoreMode] = Field(
            default_factory=lambda: SleepConfig._make_defaulted_restore_modes(),
            description="Per-component RestoreMode for the sleep feature. "
            "Keys are ExecutorMemoryType values (e.g. 'model', 'kv_cache'), "
            "values can be RestoreMode names (NONE, MEMSET, CPU, PINNED) or "
            "RestoreMode enum values. "
            "Unlisted entries default to the suitable mode selected between "
            "PINNED and CPU.")

    DEFAULT_RESTORE_MODES: ClassVar[dict[str, str]] = {
        ExecutorMemoryType.KV_CACHE: "NONE",
    }

    @staticmethod
    def _normalize_restore_mode(
            value: str | _VirtualMemoryRestoreMode
    ) -> _VirtualMemoryRestoreMode:
        from tensorrt_llm._torch.virtual_memory import RestoreMode
        if isinstance(value, RestoreMode):
            return value
        if isinstance(value, str):
            try:
                return RestoreMode[value]
            except KeyError as e:
                valid = ", ".join(mode.name for mode in RestoreMode)
                raise ValueError(
                    f"invalid restore_mode: {value}. Expected one of: {valid}"
                ) from e
        raise ValueError(f"invalid restore_mode type: {type(value).__name__}")

    @staticmethod
    def _normalize_executor_memory_type(
            key: ExecutorMemoryType | str) -> ExecutorMemoryType:
        if isinstance(key, ExecutorMemoryType):
            return key
        if isinstance(key, str):
            try:
                return ExecutorMemoryType(key)
            except ValueError as e:
                valid = ", ".join(member.value for member in ExecutorMemoryType)
                raise ValueError(
                    f"invalid executor memory type: {key}. Expected one of: {valid}"
                ) from e
        raise ValueError(
            f"executor memory type must be ExecutorMemoryType or str, got {type(key).__name__}"
        )

    @classmethod
    def _make_defaulted_restore_modes(
        cls,
        cases: Optional[dict[ExecutorMemoryType,
                             str | _VirtualMemoryRestoreMode]] = None,
        *,
        default_mode: Optional[_VirtualMemoryRestoreMode] = None
    ) -> defaultdict[ExecutorMemoryType, _VirtualMemoryRestoreMode]:
        from tensorrt_llm._torch.virtual_memory import RestoreMode
        default_mode: _VirtualMemoryRestoreMode = default_mode or (
            RestoreMode.PINNED if prefer_pinned() else RestoreMode.CPU)

        if cases is None:
            cases = cls.DEFAULT_RESTORE_MODES
        normalized_cases = {
            cls._normalize_executor_memory_type(key):
            cls._normalize_restore_mode(value)
            for key, value in cases.items()
        }
        factory = _SleepConfigDefaultFactory(default_mode)
        return defaultdict(factory, normalized_cases)

    @field_validator('restore_modes', mode='plain')
    @classmethod
    def _validate_restore_modes(cls, v):
        if not isinstance(v, dict):
            raise ValueError(
                f"restore_modes must be dict, got {type(v).__name__}")

        default_mode = None
        if isinstance(v, defaultdict) and v.default_factory is not None:
            try:
                default_mode = cls._normalize_restore_mode(v.default_factory())
            except Exception as e:
                raise ValueError(
                    "restore_modes defaultdict default_factory must return a valid RestoreMode"
                ) from e

        return cls._make_defaulted_restore_modes(v, default_mode=default_mode)


class PybindMirror(ABC):
    """A class containing the utilities for mirroring Python classes to
    pybind classes.
    """

    @abstractmethod
    def _to_pybind(self):
        pass

    @staticmethod
    def maybe_to_pybind(ins):
        if isinstance(
                ins,
                PybindMirror) or type(ins).__class__ == PybindMirrorEnumMeta:
            return ins._to_pybind()
        return ins

    @staticmethod
    def mirror_pybind_fields(pybind_class):
        """Class decorator that ensures Python class fields mirror those of a C++ class.

        Args:
            pybind_class: The C++ class whose fields should be mirrored

        Returns:
            A decorator function that validates field mirroring
        """

        def decorator(cls):
            assert issubclass(cls, StrictBaseModel)
            # Get all non-private fields from the C++ class
            cpp_fields = PybindMirror.get_pybind_variable_fields(pybind_class)
            python_fields = set(cls.model_fields.keys())

            # Check if all C++ fields exist in the Python class
            for field in cpp_fields:
                if field not in python_fields:
                    raise ValueError(
                        f"Field {field} is not mirrored in Python class {cls.__name__} from C++ class {pybind_class.__name__}. Please update the class."
                    )

            # Return the original class
            return cls

        return decorator

    @staticmethod
    def get_pybind_enum_fields(pybind_class):
        """Get all the enum fields from the pybind class."""
        return [
            f for f in pybind_class.__members__.keys()
            if not f.startswith('_') and not callable(getattr(pybind_class, f))
        ]

    @staticmethod
    def mirror_pybind_enum(pybind_class):
        """Mirror the enum fields from the pybind class to the Python class."""

        def decorator(cls):
            assert issubclass(cls, Enum)
            cpp_fields = PybindMirror.get_pybind_enum_fields(pybind_class)
            python_fields = set(cls.__members__.keys())

            for field in cpp_fields:
                if field not in python_fields:
                    raise ValueError(
                        f"Field {field} is not mirrored in Python class {cls.__name__} from C++ class {pybind_class.__name__}. Please update the class."
                    )
            return cls

        return decorator

    @staticmethod
    def get_pybind_variable_fields(config_cls):
        """Get all the variable fields from the pybind class."""
        return [
            f for f in dir(config_cls)
            if not f.startswith('_') and not callable(getattr(config_cls, f))
        ]

    @staticmethod
    def pybind_equals(obj0, obj1):
        """Check if two pybind objects are equal."""
        assert type(obj0) is type(obj1)
        for field in PybindMirror.get_pybind_variable_fields(type(obj0)):
            if getattr(obj0, field) != getattr(obj1, field):
                return False
        return True

    @classmethod
    def from_pybind(cls: Type[TypeBaseModel],
                    pybind_instance: "PybindMirror") -> TypeBaseModel:
        """Construct an instance of the given class from the fields in the given
        pybind class instance.

        Args:
            cls: Type of the class to construct, must be a subclass of pydantic
                 BaseModel
            pybind_instance: Instance of the pybind class to construct from its
                             fields

        Notes:
            When a field value is None in the pybind class, but it's not
            optional and has a default value in the BaseModel class, it would
            get the default value defined in the BaseModel class.

        Returns:
            Instance of the given class, populated with the fields of the given
            pybind instance
        """  # noqa: D205
        assert issubclass(cls, BaseModel)

        # Some of the fields are optional in the C++ class but in python they aren't
        # optional and have a default value, so copy the value from C++ instance
        # only if it has a value, so otherwise the default value defined in the
        # python class would be set.
        def _is_optional_type(annotation: Any) -> bool:
            """Returns True if a type annotation represents an Optional type
            (Optional[X]) or a Union type that includes None (Union[X, Y, None]
            or X | Y | None).
            """  # noqa: D205
            origin = get_origin(annotation)
            args = get_args(annotation)

            # Union is for Optional[x]
            # UnionType is for the new | operation in Python 3.10+
            return (origin is Union
                    or origin is types.UnionType) and type(None) in args

        fields_non_optional_with_default_value_in_basemodel = {
            field_name
            for field_name, field_info in cls.model_fields.items()
            if not (_is_optional_type(field_info.annotation)
                    and field_info.is_required())
        }

        kwargs = {}
        cpp_fields = PybindMirror.get_pybind_variable_fields(
            type(pybind_instance))
        for field_name in cpp_fields:
            field_value = getattr(pybind_instance, field_name)
            if field_value is not None or field_name not in fields_non_optional_with_default_value_in_basemodel:
                kwargs[field_name] = field_value
        return cls(**kwargs)


class PybindMirrorMeta(type(PybindMirror)):
    pass


class PybindMirrorEnumMeta(EnumMeta, PybindMirrorMeta):
    """Combined metaclass for Enum and PybindMirror.  This is crucial."""


@PybindMirror.mirror_pybind_enum(_CapacitySchedulerPolicy)
class CapacitySchedulerPolicy(StrEnum, metaclass=PybindMirrorEnumMeta):
    MAX_UTILIZATION = "MAX_UTILIZATION"
    GUARANTEED_NO_EVICT = "GUARANTEED_NO_EVICT"
    STATIC_BATCH = "STATIC_BATCH"

    def _to_pybind(self):
        return getattr(_CapacitySchedulerPolicy, self.value)


@PybindMirror.mirror_pybind_enum(_ContextChunkingPolicy)
class ContextChunkingPolicy(StrEnum, metaclass=PybindMirrorEnumMeta):
    """Context chunking policy."""
    FIRST_COME_FIRST_SERVED = "FIRST_COME_FIRST_SERVED"
    EQUAL_PROGRESS = "EQUAL_PROGRESS"
    FORCE_CHUNK = "FORCE_CHUNK"

    def _to_pybind(self):
        return getattr(_ContextChunkingPolicy, self.value)


class WaitingQueuePolicy(StrEnum):
    """Waiting queue scheduling policy for managing pending requests."""

    FCFS = "fcfs"  # First-Come-First-Served
    PRIORITY = "priority"  # Higher request.priority value is served first; ties broken by FCFS


class ContextSchedulingPolicy(StrEnum):
    """Order in which the scheduler admits pending context requests."""

    FCFS = "fcfs"  # Arrival order
    # Fewest prompt tokens not covered by reusable KV cache first; ties in arrival order
    SHORTEST_UNCACHED_FIRST = "shortest_uncached_first"


@PybindMirror.mirror_pybind_fields(_DynamicBatchConfig)
class DynamicBatchConfig(StrictBaseModel, PybindMirror):
    """Dynamic batch configuration.

    Controls how batch size and token limits are dynamically adjusted at runtime.
    """
    enable_batch_size_tuning: bool = Field(
        default=True,
        description="Controls if the batch size should be tuned dynamically")

    enable_max_num_tokens_tuning: bool = Field(
        default=False,
        description="Controls if the max num tokens should be tuned dynamically"
    )

    dynamic_batch_moving_average_window: int = Field(
        default=128,
        description=
        "The window size for moving average of input and output length which is used to calculate dynamic batch size and max num tokens"
    )

    def _to_pybind(self):
        return _DynamicBatchConfig(
            enable_batch_size_tuning=self.enable_batch_size_tuning,
            enable_max_num_tokens_tuning=self.enable_max_num_tokens_tuning,
            dynamic_batch_moving_average_window=self.
            dynamic_batch_moving_average_window)


_PositiveFiniteFloat = Annotated[float,
                                 PydanticField(gt=0, allow_inf_nan=False)]
# Remote cache timeouts become C++ millisecond deadlines; 1e6 s (11.6 days) is
# far past any wait yet far inside their range.
_RemoteTimeoutSeconds = Annotated[
    float, PydanticField(gt=0, le=1e6, allow_inf_nan=False)]


class GenPreemptionConfig(StrictBaseModel):
    """GEN slot preemption on a disaggregated generation worker.

    When every slot is taken and the next waiting request is at risk of missing
    its TTFT target, a decode request is paused in place for it. Set at most
    one field to bound the TPOT cost (neither: off). Needs the auto GEN
    admission policy and the KV cache manager V2 scheduler.
    """
    tpot_budget: Optional[float] = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Allowed mean-TPOT increase from pauses, as a fraction "
        "(0.10 = +10%).",
        status="prototype")
    target_output_tps: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Per-request output tokens/s floor kept by about 80% of "
        "requests.",
        status="prototype")

    @model_validator(mode="after")
    def validate_one_bound(self) -> "GenPreemptionConfig":
        if self.tpot_budget is not None and self.target_output_tps is not None:
            raise ValueError(
                "gen_preemption: set tpot_budget or target_output_tps, not both"
            )
        return self

    @property
    def enabled(self) -> bool:
        return self.tpot_budget is not None or self.target_output_tps is not None


class ContextChunkCapConfig(StrictBaseModel):
    """Per-request cap on prompt tokens computed per step in KVCacheV2Scheduler."""
    max_tokens_per_request: PositiveInt = Field(
        description="Prompt tokens one context request computes at most per "
        "step while the cap applies. A capped chunk that ends before a forced "
        "snapshot point or the prompt end is rounded down to the chunk unit.")

    min_waiting_requests: NonNegativeInt = Field(
        default=24,
        description="The cap applies only in steps where at least this many "
        "context requests wait to be scheduled, so a request that runs alone "
        "still gets the whole step budget. 0 applies it in every step.")


@PybindMirror.mirror_pybind_fields(_SchedulerConfig)
class SchedulerConfig(StrictBaseModel, PybindMirror):
    capacity_scheduler_policy: CapacitySchedulerPolicy = Field(
        default=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
        description="The capacity scheduler policy to use")

    context_chunking_policy: Optional[ContextChunkingPolicy] = Field(
        default=None, description="The context chunking policy to use")

    dynamic_batch_config: Optional[DynamicBatchConfig] = Field(
        default=None,
        description=
        "The dynamic batch configuration used by the scheduler to adjust batch size "
        "and token limits at runtime. This option currently has no effect since the "
        "scheduler does not support dynamic batch adjustments in the pytorch backend."
    )

    waiting_queue_policy: WaitingQueuePolicy = Field(
        default=WaitingQueuePolicy.FCFS,
        description="The waiting queue scheduling policy")

    waiting_queue_max_wait_s: Optional[_PositiveFiniteFloat] = Field(
        default=None,
        description=(
            "With waiting_queue_policy='priority': a request that has waited "
            "this many seconds since it reached the server (in disaggregated "
            "serving, the orchestrator) goes ahead of every request that has "
            "not, oldest first. None: no cap. Keep it at or below the context "
            "servers' cache_transceiver_config.kv_transfer_timeout_ms, whose "
            "clock starts later (after prefill)."),
        status="prototype")

    use_python_scheduler: bool = Field(
        default=False,
        description="Use pure-Python scheduler instead of C++ scheduler.")

    enable_prefix_aware_scheduling: bool = Field(
        default=True,
        description=("Use KV prefix-reuse estimates for scheduler admission, "
                     "duplicate-request deferral, and token-budget decisions. "
                     "This is orthogonal to "
                     "kv_cache_config.enable_block_reuse."))

    gen_preemption: GenPreemptionConfig = Field(
        default_factory=GenPreemptionConfig,
        description="GEN slot preemption on disaggregated generation workers.",
        status="prototype")

    max_gen_init_admissions_per_pass: Optional[PositiveInt] = Field(
        default=None,
        description=(
            "Bounds how many disaggregated generation requests a rank admits "
            "per scheduling pass of the KV cache manager V2 scheduler (each "
            "admission allocates the request's KV cache); None admits all that "
            "fit. A bound trades the start latency of a burst of such requests "
            "for shorter passes, which every attention-DP rank waits for. KV "
            "cache manager V1 ignores it."),
        status="prototype")

    context_scheduling_policy: ContextSchedulingPolicy = Field(
        default=ContextSchedulingPolicy.FCFS,
        description=(
            "Order in which pending context requests are admitted: 'fcfs' "
            "(arrival order) or 'shortest_uncached_first' (fewest prompt "
            "tokens not covered by reusable KV cache first, which lowers "
            "TTFT under load at the cost of fairness). Only the KV cache "
            "manager V2 scheduler supports 'shortest_uncached_first'."),
        status="prototype")

    context_demote_uncached_tokens: Optional[NonNegativeInt] = Field(
        default=None,
        status="prototype",
        description="With chunked V2 prefill, demote requests whose estimated "
        "uncached token count exceeds this threshold. Estimates come from "
        "attention DP with conversation affinity or active work-aware routing, "
        "or from the prefix probe on disaggregated context workers without "
        "attention DP. Requests without estimates are not demoted but can wait behind "
        "an earlier started prefill. Zero disables demotion. None uses "
        "TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS (default 0).")

    context_demote_max_iters: Optional[NonNegativeInt] = Field(
        default=None,
        status="prototype",
        description="Maximum scheduling iterations to demote a long prefill "
        "before restoring its arrival order. Zero sets no limit. "
        "None uses TLLM_V2_CTX_DEMOTE_MAX_ITERS (default 0).")

    context_starvation_iterations: Optional[PositiveInt] = Field(
        default=None,
        description=(
            "With context_scheduling_policy='shortest_uncached_first', "
            "chunked prefill and a max_num_tokens budget: a context request "
            "pending for more than this many scheduler iterations takes up "
            "to a quarter of max_num_tokens of each iteration's budget "
            "ahead of the shortest-first order, oldest first. None "
            "disables it."),
        status="prototype")

    @model_validator(mode="after")
    def validate_waiting_queue_max_wait_s(self) -> 'SchedulerConfig':
        if (self.waiting_queue_max_wait_s is not None
                and self.waiting_queue_policy != WaitingQueuePolicy.PRIORITY):
            raise ValueError("scheduler_config.waiting_queue_max_wait_s "
                             "requires waiting_queue_policy='priority'")
        return self

    @model_validator(mode="after")
    def validate_context_starvation_iterations(self) -> 'SchedulerConfig':
        if (self.context_starvation_iterations is not None
                and self.context_scheduling_policy
                != ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST):
            raise ValueError(
                "context_starvation_iterations requires "
                "context_scheduling_policy='shortest_uncached_first'")
        return self

    context_srpt_max_wait_s: Optional[_PositiveFiniteFloat] = Field(
        default=None,
        status="prototype",
        description="With shortest-uncached-first aging on and ranks that "
        "schedule their own requests (attention DP), the seconds a context "
        "request waits before it goes ahead of the shortest-first order. None "
        "uses 120 s. KV cache manager V2 scheduler only; ignored otherwise.")

    context_chunk_cap: Optional[ContextChunkCapConfig] = Field(
        default=None,
        status="prototype",
        description="Cap the prompt tokens each context request computes per "
        "step while enough context requests wait. KV cache manager V2 "
        "scheduler with chunked prefill only; ignored otherwise. Disabled when "
        "unset.")

    def _to_pybind(self) -> _SchedulerConfig:
        return _SchedulerConfig(
            capacity_scheduler_policy=self.capacity_scheduler_policy._to_pybind(
            ),
            context_chunking_policy=self.context_chunking_policy._to_pybind()
            if self.context_chunking_policy else None,
            dynamic_batch_config=self.dynamic_batch_config._to_pybind()
            if self.dynamic_batch_config else None,
            enable_prefix_aware_scheduling=self.enable_prefix_aware_scheduling)


@PybindMirror.mirror_pybind_fields(_PeftCacheConfig)
class PeftCacheConfig(StrictBaseModel, PybindMirror):
    """Configuration for the PEFT cache."""
    num_host_module_layer: int = Field(
        default=0,
        description=
        "number of max sized 1-layer 1-module adapterSize=1 sets of weights that can be stored in host cache"
        ", affects host cache size and overrides value of host_cache_size")
    num_device_module_layer: int = Field(
        default=0,
        description=
        "number of max sized 1-layer 1-module sets of weights that can be stored in device cache"
        ", affects device cache size and overrides value of device_cache_percent"
    )
    optimal_adapter_size: int = Field(
        default=
        8,  # There are tests to keep the default value consistent with the pybind default value
        description="optimal adapter size used to set page width")
    max_adapter_size: int = Field(
        default=64,
        description="max supported adapter size. Used to compute minimum")
    num_put_workers: int = Field(
        default=1,
        description=
        "number of worker threads used to put weights into host cache")
    num_ensure_workers: int = Field(
        default=1,
        description=
        "number of worker threads used to copy weights from host to device")
    num_copy_streams: int = Field(
        default=1,
        description="number of streams used to copy weights from host to device"
    )
    max_pages_per_block_host: int = Field(
        default=24,
        description="Number of cache pages per allocation block (host)")
    max_pages_per_block_device: int = Field(
        default=8,
        description="Number of cache pages per allocation block (device)")
    device_cache_percent: float = Field(
        default=0.02,
        description=
        "Proportion of free device memory after engine load to use for cache, as a fraction from 0 to 1"
    )
    host_cache_size: int = Field(
        default=1024**3, description="size in bytes to use for host cache")
    lora_prefetch_dir: Optional[str] = Field(
        default=None,
        description=
        "folder to store the LoRA weights we hope to load during engine initialization, currently not supported"
    )

    def _to_pybind(self):
        return _PeftCacheConfig(
            num_host_module_layer=self.num_host_module_layer,
            num_device_module_layer=self.num_device_module_layer,
            optimal_adapter_size=self.optimal_adapter_size,
            max_adapter_size=self.max_adapter_size,
            num_put_workers=self.num_put_workers,
            num_ensure_workers=self.num_ensure_workers,
            num_copy_streams=self.num_copy_streams,
            max_pages_per_block_host=self.max_pages_per_block_host,
            max_pages_per_block_device=self.max_pages_per_block_device,
            device_cache_percent=self.device_cache_percent,
            host_cache_size=self.host_cache_size,
            lora_prefetch_dir=self.lora_prefetch_dir)


SpeculativeConfig: TypeAlias = Annotated[
    Union[
        DraftTargetDecodingConfig,
        Eagle3DecodingConfig,  # Must be before EagleDecodingConfig since it's a subclass
        EagleDecodingConfig,
        MTPDecodingConfig,
        NGramDecodingConfig,
        SADecodingConfig,
        UserProvidedDecodingConfig,
        SaveHiddenStatesDecodingConfig,
        PARDDecodingConfig,
        DFlashDecodingConfig,
        DSparkDecodingConfig,
        AutoDecodingConfig,
    ],
    Field(discriminator="decoding_type"),
]

SparseAttentionConfig: TypeAlias = Annotated[
    Union[
        QSASparseAttentionConfig,
        RocketSparseAttentionConfig,
        DeepSeekSparseAttentionConfig,
        DeepSeekV4SparseAttentionConfig,
        CSA2SparseAttentionConfig,
        SkipSoftmaxAttentionConfig,
        MiniMaxM3SparseAttentionConfig,
    ],
    Field(discriminator="algorithm"),
]


class KvCacheCompressionConfig(StrictBaseModel):
    """Config for KV-cache compression: a compression manager runs a KV-reduction
    algorithm (e.g. periodic token eviction) alongside KVCacheManagerV2.

    Kept separate from SparseAttentionConfig by design -- compression changes
    which KV is stored, not the attention computation. Iteration-driven methods
    use the resource-manager cycle; storage-bound managers provide a native
    codec that KVCacheManagerV2 retains and invokes. Concrete algorithms
    subclass this and add their parameters.
    """

    changes_physical_kv_length: ClassVar[bool] = False
    """Whether physical and logical KV lengths can diverge."""

    algorithm: str = Field(
        description=
        "Name of the KV-cache compression algorithm to run; selects which "
        "compression manager is built. Concrete algorithm configs subclass this "
        "and set the value.")

    def supports_block_reuse(self) -> bool:
        return False

    def supports_speculative_decoding(self) -> bool:
        return False


_TURBOQUANT_BITS = (2, 2.5, 3, 3.5, 4)
_NVFP4_COLD_PAGE_OPTIONS = frozenset(
    {"nvfp4_residual_dim", "scale_checkpoint_path"})
_TURBOQUANT_COLD_PAGE_OPTIONS = frozenset(
    {"turboquant_bits", "turboquant_seed"})


class ColdPageQuantizationCompressionConfig(KvCacheCompressionConfig):
    """Quantize Host and Disk KV pages without changing the active GPU cache."""

    algorithm: Literal["quantization_for_cold_page"] = Field(
        default="quantization_for_cold_page")
    quant: Literal["nvfp4", "turboquant"] = Field(
        default="nvfp4",
        description=
        "Quantization format stored in the compressed cache tier: nvfp4, or "
        "turboquant (prototype) for 2 to 4 bits per value.")
    skip_rope_quantization: bool = Field(
        default=False,
        status="prototype",
        description=
        "True: preserve the position-encoded (RoPE) part of each K vector in "
        "its original active-cache precision and quantize the rest. "
        "False (default): quantize both parts, using residual RoPE quantization "
        "for DeepSeek-V4 with nvfp4 when nvfp4_residual_dim is 64. "
        "An option to explore; measure its accuracy effect on your model.")
    nvfp4_residual_dim: Literal[0, 64] = Field(
        default=64,
        status="prototype",
        description=
        "64 (default): use two independently scaled FP4 components for the 64 "
        "DeepSeek-V4 target cold-page RoPE values: a main component and its "
        "residual. 0: use a single NVFP4 component. Only 0 and 64 are supported. "
        "Ignored for other models, draft caches, and when skip_rope_quantization "
        "preserves the original RoPE precision.")
    scale_checkpoint_path: Optional[str] = Field(
        default=None,
        min_length=1,
        telemetry=False,
        description=
        "Optional local ModelOpt NVFP4 checkpoint directory supplying per-layer "
        "K/V global scales. Omit it to use identity global scales.")
    mixed_precision_first_n: NonNegativeInt = Field(
        default=0,
        status="prototype",
        description=
        "Number of leading tokens per sequence kept unquantized in the cold tiers, "
        "in whole cache pages. Applies to full-attention layers; sliding-window "
        "layers are stored as ordinary cold pages.")
    mixed_precision_last_n: NonNegativeInt = Field(
        default=0,
        status="prototype",
        description=
        "Number of most recent tokens per sequence kept unquantized in the cold "
        "tiers, in whole cache pages. Applies to full-attention layers; "
        "sliding-window layers are stored as ordinary cold pages. Rejected when a "
        "sliding-window layer keeps the same tokens (its window is this value plus "
        "one, with the same sink pages): the high layers would share that layer's "
        "page group, which the cold-page codec cannot split.")
    turboquant_bits: float = Field(
        default=4.0,
        status="prototype",
        json_schema_extra={"enum": list(_TURBOQUANT_BITS)},
        description=
        "TurboQuant bits per quantized value: one of 2, 2.5, 3, 3.5, or 4. "
        "2, 3, and 4 are codebook bits per value, plus one BF16 scale per vector. "
        "2.5 and 3.5 follow the paper: a quarter of the channels, those with the "
        "largest energy, take one bit more than the rest, so that with two BF16 "
        "scales a 128-value vector takes 2.5 or 3.5 bits per value; they need "
        "quantized widths divisible by 64 and a head-major KV cache. TurboQuant "
        "minimizes the reconstruction error (the paper's TurboQuant-mse).")
    turboquant_seed: NonNegativeInt = Field(
        default=5,
        status="prototype",
        telemetry=False,
        description=
        "TurboQuant seed of the random rotation matrices; equal seeds give "
        "equal matrices in every process. Every seed has the "
        "same expected distortion; the default is one under which the "
        "all-equal vector, a common structured input, also gets a typical "
        "distortion.")

    @property
    def mixed_precision_high_window(self) -> Optional[tuple[int, int]]:
        """``(first_n, last_n)`` kept at the active precision, else None."""
        if self.mixed_precision_first_n or self.mixed_precision_last_n:
            return (self.mixed_precision_first_n, self.mixed_precision_last_n)
        return None

    @field_validator("turboquant_bits", mode="before")
    @classmethod
    def _validate_turboquant_bits(cls, value: object) -> float:
        # bool is an int subclass: reject it rather than read True as 1 bit.
        if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                or value not in _TURBOQUANT_BITS):
            raise ValueError("turboquant_bits must be one of 2, 2.5, 3, 3.5, "
                             f"or 4, got {value!r}")
        return float(value)

    @model_validator(mode="after")
    def _validate_format_options(
            self) -> "ColdPageQuantizationCompressionConfig":
        """Reject the options of the format not selected."""
        if self.quant == "turboquant":
            owner, unused = "nvfp4", _NVFP4_COLD_PAGE_OPTIONS
        else:
            owner, unused = "turboquant", _TURBOQUANT_COLD_PAGE_OPTIONS
        misplaced = sorted(self.model_fields_set & unused)
        if misplaced:
            verb = "applies" if len(misplaced) == 1 else "apply"
            raise ValueError(f"{', '.join(misplaced)} {verb} only to "
                             f"quant={owner!r}, not quant={self.quant!r}")
        return self

    @model_serializer(mode="wrap")
    def _serialize_selected_format(
            self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """Leave out the options of the format not selected.

        They always hold their defaults, and leaving them out keeps a dump
        valid input for this class.
        """
        data = handler(self)
        unused = (_NVFP4_COLD_PAGE_OPTIONS if self.quant == "turboquant" else
                  _TURBOQUANT_COLD_PAGE_OPTIONS)
        for name in unused:
            data.pop(name, None)
        return data

    def supports_block_reuse(self) -> bool:
        """Block reuse is unchanged because token identity is preserved."""
        return True

    def supports_speculative_decoding(self) -> bool:
        """Target and draft KVCMs encode their own cold pages independently."""
        return True


class TriAttentionKvCacheCompressionConfig(KvCacheCompressionConfig):
    """TriAttention KV-cache compression: periodic decode-time eviction.

    Scored by offline calibration (github.com/WeianMao/triattention; supply
    the official .pt via ``calibration_path``). Pure compression — decode
    runs the model's standard attention over the compacted cache.
    """

    changes_physical_kv_length: ClassVar[bool] = True

    algorithm: Literal["triattention"] = Field(default="triattention")
    eviction_mode: Literal["union", "per_head", "per_layer_perhead"] = Field(
        default="union",
        description=
        "Which token set each eviction round keeps. `union` (default) takes "
        "the union of each KV head's top-B and re-ranks it by the per-token max "
        "score; it matches the official base setting (per-head and "
        "per-layer-per-head pruning both off). `per_head` keeps a per-KV-head "
        "set shared across layers (mean of per-layer max); `per_layer_perhead` "
        "keeps a fully independent set per (layer, KV head).")
    normalize_scores: bool = Field(
        default=True,
        description="Z-normalize each head's scores over the decode region "
        "before selection (upstream default). `union` eviction requires True: "
        "its fused score+stats+union pipeline always normalizes.")
    budget: int = Field(
        default=2048,
        gt=0,
        description="Tokens kept at each periodic eviction; prompt tokens are "
        "always preserved on top.")
    beta: int = Field(
        default=128,
        gt=0,
        description="Eviction period in confirmed generation tokens (upstream "
        "`divide_length`): one speculative iteration may advance the counter "
        "by multiple accepted tokens; at most one eviction is coalesced per update."
    )
    calibration_path: str = Field(
        min_length=1,
        description="Path to the official TriAttention calibration `.pt` "
        "(produced by github.com/WeianMao/triattention). TRT-LLM does not "
        "compute calibration; it converts this file to the runtime schema at "
        "load.")

    def supports_block_reuse(self) -> bool:
        return True

    def supports_speculative_decoding(self) -> bool:
        return self.eviction_mode == "union"


KvCacheCompressionConfigType: TypeAlias = Annotated[
    Union[ColdPageQuantizationCompressionConfig,
          TriAttentionKvCacheCompressionConfig],
    Field(discriminator="algorithm"),
]


@PybindMirror.mirror_pybind_fields(_AgentTreeConfig)
class AgentTreeConfig(StrictBaseModel, PybindMirror):
    """Configuration for agent tree scheduling.

    Controls how agent requests are scheduled relative to regular chat requests.
    """
    agent_percentage: float = Field(
        default=0.0,
        description=
        "The percentage of agent requests to schedule. Defaults to 0.0. "
        "Should be between 0.0 and 1.0. -1.0 means random schedule between agent and chatbot."
    )
    agent_types: Optional[List[str]] = Field(
        default=None,
        description=
        "Types of agents to schedule (e.g. 'AgentDeepResearch', 'Researcher', 'MultiroundChat')."
    )
    agent_inflight_seq_num: int = Field(
        default=2**31 - 1,
        description="Max number of inflight sequences for agent requests.")

    def _to_pybind(self):
        return _AgentTreeConfig(
            agent_percentage=self.agent_percentage,
            agent_types=self.agent_types,
            agent_inflight_seq_num=self.agent_inflight_seq_num,
        )


class ReorderRequestPolicyConfig(StrictBaseModel):
    """Configuration for request reordering policy."""
    policy_name: Optional[Literal["AgentTree"]] = Field(
        default=None, description="The name of the request reordering policy.")
    policy_args: AgentTreeConfig = Field(
        default_factory=AgentTreeConfig,
        description="The arguments of the request reordering policy.")


_StrictPositiveInt = Annotated[StrictInt, PydanticField(gt=0)]
_StrictNonNegativeInt = Annotated[StrictInt, PydanticField(ge=0)]


class MambaStateConfig(StrictBaseModel):
    """Configuration for reusable Mamba recurrent-state snapshots."""

    kda_2fp4_replay: bool = Field(
        default=False,
        status="prototype",
        telemetry=True,
        description="Enable native NVFP4 KDA replay for one-token decode "
        "or DSpark verification with up to seven draft tokens. Checkpoints contain primary and residual FP4 "
        "values with E4M3 block scales. Prefill reads and writes the packed "
        "checkpoint; decode uses native NVFP4 checkpoint projections and "
        "BF16 K/U plus FP32 cumulative-G history of length 16. Requires "
        "Kimi KDA (Kimi K3 or GLM-5.3-Flash on their built-in models), "
        "SM100/SM103, and KV cache manager V2. Disabled by default.")

    periodic_snapshot_interval: NonNegativeInt = Field(
        default=0,
        status="prototype",
        telemetry=True,
        description=
        "The number of tokens between periodic snapshots in the Mamba "
        "prefix cache. Periodic snapshots are disabled by default; set this "
        "to a positive value to enable them.")

    additional_snapshot_offsets_from_start: List[_StrictPositiveInt] = Field(
        default_factory=list,
        status="prototype",
        telemetry=False,
        description=
        "Additional Mamba state snapshot offsets measured from the start "
        "of each prompt. Offsets beyond the prompt length are ignored. "
        "These snapshots require KV cache manager V2.")

    additional_snapshot_offsets_from_end: List[_StrictNonNegativeInt] = Field(
        default_factory=list,
        status="prototype",
        telemetry=False,
        description=
        "Additional Mamba state snapshot offsets measured backward from "
        "the end of each prompt. An offset of 0 selects the prompt end. "
        "Offsets that do not resolve inside the prompt are ignored. These "
        "snapshots require KV cache manager V2.")

    enable_branch_snapshot: bool = Field(
        default=False,
        status="deprecated",
        telemetry=False,
        exclude=True,
        description="Deprecated alias for "
        "kv_cache_config.block_reuse_config.enable_branch_snapshot. It takes "
        "effect only when block reuse is enabled.")

    cold_tier_states_per_request: Optional[_StrictPositiveInt] = Field(
        default=None,
        status="prototype",
        telemetry=False,
        description=
        "Recurrent states that one typical request (kv_cache_config.avg_seq_len "
        "tokens) keeps in the host and disk tiers of KV cache manager V2, which "
        "split their quota between recurrent-state and attention pages by it. "
        "None keeps the GPU tier's split, whose typical request counts the live "
        "state and every retained snapshot. A cold tier holds released "
        "conversations, which mostly come back through their latest endpoint, "
        "so a small value (1 or 2) gives more of the tier to attention pages. "
        "Takes effect only with block reuse and a host or disk tier.")


class KVEventsConfig(StrictBaseModel):
    """Configuration for streaming (push-based) KV cache event publishing."""

    enable_kv_cache_events: bool = Field(
        default=False,
        description=
        "Whether to produce and publish KV cache events over the streaming (push) path."
    )
    publisher: Optional[Literal["null", "zmq"]] = Field(
        default=None,
        description=
        "Publisher implementation. Defaults to 'zmq' when events are enabled and 'null' otherwise."
    )
    endpoint: str = Field(
        default="tcp://*:5557",
        min_length=1,
        description=
        "Base ZeroMQ endpoint the publisher binds. Each attention-DP rank binds "
        "base_port+rank, so co-located engines (e.g. disaggregated prefill and "
        "decode on one host) must use distinct base ports.")
    replay_endpoint: Optional[str] = Field(
        default=None,
        min_length=1,
        description=
        "Optional base ZeroMQ endpoint used to replay KV cache events. Ranks apply "
        "the same global base_port+rank convention as `endpoint`. Only ranks sharing a "
        "host contend for a port, so the two base ports must be at least "
        "ranks-per-host apart or a rank's replay bind collides with another rank's "
        "publish bind on that host.")
    buffer_steps: int = Field(
        default=10_000,
        gt=0,
        description="Number of previously published batches retained for replay."
    )
    hwm: int = Field(default=100_000,
                     gt=0,
                     description="ZeroMQ publisher socket high-water mark. "
                     "0 means unlimited in ZeroMQ, so it is disallowed here.")
    max_queue_size: int = Field(
        default=100_000,
        gt=0,
        description="Maximum number of batches queued for background publishing. "
        "Must be positive; 0 would make the queue unbounded.")
    topic: str = Field(
        default="",
        description="ZeroMQ subscription topic used for KV cache event batches."
    )

    def model_post_init(self, __context) -> None:
        if self.publisher is None:
            self.publisher = "zmq" if self.enable_kv_cache_events else "null"


class BlockReuseConfig(StrictBaseModel):
    """Configuration for KV cache block reuse policies."""

    @model_validator(mode="before")
    @classmethod
    def _reject_renamed_block_reuse_policy(cls, data: Any) -> Any:
        if isinstance(data, dict) and "block_reuse_policy" in data:
            raise ValueError(
                "'kv_cache_config.block_reuse_config.block_reuse_policy' was "
                "renamed to 'kv_cache_config.block_reuse_config.policy'.")
        return data

    policy: Literal["all_reusable", "per_request", "per_conversation"] = Field(
        default="all_reusable",
        status="prototype",
        description="KV cache manager v2 block reuse policy. "
        "'all_reusable' commits reusable blocks after every context chunk; "
        "'per_request' commits them only after the final context chunk; "
        "'per_conversation' uses 'per_request' commits and retains committed "
        "SWA-window blocks and Mamba stable-boundary state for up to "
        "`max_num_turns` completed turns. All reusable blocks remain "
        "subject to normal cache eviction. "
        "Requests without conversation params use 'per_request' behavior. When "
        "'all_reusable' and SWA scratch reuse are both enabled, only non-scratch "
        "blocks are committed for reuse.")

    max_num_turns: PositiveInt = Field(
        default=1,
        status="prototype",
        description=
        "Maximum number of completed conversation turns whose committed SWA-window "
        "blocks and Mamba stable-boundary state are retained by KV cache manager v2. "
        "Only used when "
        "`policy` is 'per_conversation'.")

    drop_extended_turns: bool = Field(
        default=False,
        status="prototype",
        description=
        "With policy 'per_conversation', drop a retained turn as soon as a "
        "later turn of the same conversation extends it (its committed tokens "
        "are a prefix of the later turn's), instead of waiting for it to age "
        "out of `max_num_turns`. Turns that are not extended keep their state "
        "until the `max_num_turns` cap drops the oldest. This helps when one "
        "conversation id carries several branches, such as subagents that "
        "share their parent's id: a subagent's turns no longer push out the "
        "parent's state. Set `max_num_turns` to at least the number of "
        "branches to keep.")

    swa_endpoint_rewind_tokens: NonNegativeInt = Field(
        default=0,
        status="prototype",
        description="Extra tokens before the final SWA window whose cache blocks "
        "receive higher eviction priority, together with sink blocks. Zero "
        "disables the entire endpoint-priority callback. Positive values require "
        "KV cache manager v2, block reuse enabled, and policy='all_reusable'. "
        "This preference does not guarantee residency or change attention windows "
        "or prefix matching. Dummy and draft requests are excluded.")

    enable_branch_snapshot: bool = Field(
        default=False,
        status="prototype",
        description=
        "Keep reusable state where a request's prompt diverges from the prefix "
        "cache, so later requests sharing that prefix can reuse up to the fork. "
        "For sliding-window attention (SWA), the SWA window at the fork is "
        "committed. This helps when only the SWA window at a chunk end is kept: "
        "policy 'per_request' or 'per_conversation', or SWA scratch reuse. The "
        "fork is aligned down to a block boundary and becomes a forced context "
        "chunk boundary. SWA layers skip this with joint target/draft KV cache "
        "reuse. For hybrid Mamba models, the recurrent state is snapshotted at "
        "the fork. If no periodic or additional snapshot point applies to the "
        "prompt, the prompt end is snapshotted as a fallback. Requires KV cache "
        "manager v2 and block reuse.")

    @model_validator(mode="after")
    def validate_swa_endpoint_policy(self) -> 'BlockReuseConfig':
        if self.swa_endpoint_rewind_tokens > 0 and self.policy != "all_reusable":
            raise ValueError(
                "block_reuse_config.swa_endpoint_rewind_tokens requires "
                "block_reuse_config.policy='all_reusable'.")
        return self

    @model_validator(mode="after")
    def validate_drop_extended_turns_policy(self) -> 'BlockReuseConfig':
        """Reject drop_extended_turns outside the per_conversation policy."""
        if self.drop_extended_turns and self.policy != "per_conversation":
            raise ValueError("block_reuse_config.drop_extended_turns requires "
                             "block_reuse_config.policy='per_conversation'.")
        return self


class KvPoolRebalanceConfig(StrictBaseModel):
    """Tuning for the KV cache manager v2 pool rebalance auto-tuner.

    Only used when ``kv_cache_config.enable_kv_pool_rebalance`` is True.
    """

    min_sampled_kv_caches: int = Field(
        default=2000,
        ge=0,
        status="prototype",
        description=
        "Minimum number of sampled (closed) KvCaches observed before the auto-tuner "
        "will consider making an adjustment.")

    cooldown_secs: float = Field(
        default=120.0,
        ge=0,
        allow_inf_nan=False,
        status="prototype",
        description=
        "Minimum time, in seconds, between successive rebalance adjustments.")

    target_ratio_update_interval: int = Field(
        default=100,
        gt=0,
        status="prototype",
        description=
        "Number of newly sampled KvCaches between recomputations of the target "
        "pool-group ratios.")

    ratio_tolerance: float = Field(
        default=0.25,
        gt=0,
        allow_inf_nan=False,
        status="prototype",
        description=
        "How far a pool group's current ratio may drift from its target before a "
        "rebalance is triggered, as a fraction of the smaller of the two. The "
        "comparison is symmetric, so 0.25 means a rebalance is triggered once one of "
        "the two exceeds the other by more than 25%.")

    moving_average_decay: float = Field(
        default=0.9999,
        gt=0,
        lt=1,
        allow_inf_nan=False,
        status="prototype",
        description=
        "Decay factor for the exponential moving averages (reused length, capacity, "
        "history length) used to compute target pool ratios. Higher values react more "
        "slowly to change.")

    check_interval: int = Field(
        default=10,
        gt=0,
        status="prototype",
        description=
        "Number of PyExecutor iterations between checks of whether a pool rebalance "
        "should be attempted.")


# Donors publish host memory in chunks of this many bytes (remote_donor.py).
REMOTE_CACHE_CHUNK_BYTES = 1 << 30
# Default of RemoteCacheConfig.donor_reserve_size.
REMOTE_CACHE_DONOR_RESERVE_BYTES = 24 << 30
# One RemoteCacheConfig.ucx_devices entry, stripped: a name without ':' or ',',
# then optionally ':' or ':1' (NIXL's UCX backend uses port 1 of each device).
_UCX_DEVICE_ENTRY = r"\s*[^\s,:][^,:]*(:1?)?\s*"
REMOTE_CACHE_UCX_DEVICES_PATTERN = (
    rf"^{_UCX_DEVICE_ENTRY}(,{_UCX_DEVICE_ENTRY})*$")


class RemoteNixlTransportConfig(StrictBaseModel):
    """Remote cache transport over one-sided NIXL RDMA."""

    kind: Literal["nixl"] = Field(
        default="nixl",
        status="prototype",
        description="Selects this transport. Every rank sharing `directory` "
        "must use the same transport.")

    ucx_devices: Optional[str] = Field(
        default=None,
        pattern=REMOTE_CACHE_UCX_DEVICES_PATTERN,
        status="prototype",
        description=
        "Comma-separated UCX devices of the remote level's and the donor's NIXL "
        "agents (for example 'mlx5_0:1'), each '<device>' or '<device>:1' "
        "(NIXL's UCX backend uses port 1); '{GPU}' is replaced by the rank's "
        "physical GPU index. None uses the process's UCX environment.")

    transfer_timeout_s: _RemoteTimeoutSeconds = Field(
        default=30.0,
        status="prototype",
        description=
        "Seconds one batch of page transfers of a remote level may take before "
        "the level fails, e.g. on a donor that died. At most 1e6.")

    num_workers: Optional[PositiveInt] = Field(
        default=None,
        le=64,
        status="prototype",
        description=
        "Optional worker thread count passed to the remote level's NIXL "
        "transfer agent (`backend_params['num_workers']`). None keeps NIXL's "
        "default (1).")


class RemoteFabricTransportConfig(StrictBaseModel):
    """Remote cache transport over CUDA fabric memory.

    Claimants in the same multi-node NVLink domain copy it over NVLink.
    """

    kind: Literal["fabric"] = Field(
        status="prototype",
        description="Selects this transport. Every rank sharing `directory` "
        "must use the same transport.")

    donor_reserve_size: NonNegativeInt = Field(
        default=REMOTE_CACHE_DONOR_RESERVE_BYTES,
        status="prototype",
        description=
        "Bytes of free plus reclaimable memory each host NUMA node keeps for "
        "the processes on it while a donation is placed. Chunks go to the GPU's "
        "node first, then to the others; a donation that does not fit is "
        "published short.")

    compact_host_memory: bool = Field(
        default=False,
        status="prototype",
        description=
        "Before a node that refuses a donated chunk is left, run up to 64 "
        "reclaim-and-compact passes on it (fault in and release node-bound "
        "huge pages under a per-node lock that donors on one host take in "
        "turn), so fragmented or page-cache-filled memory can still take the "
        "donation. False publishes what fits and leaves compaction to the job "
        "prolog.")


RemoteTransportConfig: TypeAlias = Annotated[
    Union[RemoteNixlTransportConfig, RemoteFabricTransportConfig],
    Field(discriminator="kind"),
]


class RemoteDonorConfig(StrictBaseModel):
    """Host memory this rank donates to remote cache levels."""

    size: int = Field(
        ge=REMOTE_CACHE_CHUNK_BYTES,
        status="prototype",
        description=
        "Bytes donated for the lifetime of the process, in whole 1 GiB chunks "
        "(a remainder below one chunk is not donated; the rank logs the size "
        "it donates).")

    ranks: Optional[List[_StrictNonNegativeInt]] = Field(
        default=None,
        status="prototype",
        description=
        "Per-server MPI ranks (`mapping.rank`) that donate host memory to "
        "remote cache levels (default None: all ranks donate). Ranks outside "
        "this list skip donation, and automatic host-tier sizing subtracts "
        "only donating co-located ranks. When using "
        "`remote_cache_config.level.expected.num_donors`, set it to the count "
        "of donating ranks across all servers.")

    @field_validator("ranks", mode="after")
    @classmethod
    def _check_ranks(cls, value):
        if value is not None and (not value or len(set(value)) != len(value)):
            raise ValueError(
                "remote_cache_config.donor.ranks must be a nonempty list "
                f"without duplicates, got {value}")
        return value


class RemoteExpectedDonorsConfig(StrictBaseModel):
    """The job's donors and claims, which only the launcher can count."""

    num_donors: PositiveInt = Field(
        status="prototype",
        description="Number of donating ranks the job starts.")

    claim_size: PositiveInt = Field(
        status="prototype",
        description="Bytes all ranks of the job claim from `directory` together."
    )


class RemoteLevelConfig(StrictBaseModel):
    """This rank's remote cache level, in chunks of donated memory."""

    size: PositiveInt = Field(
        status="prototype",
        description=
        "Bytes of the level. Pages are stored as the cold tiers store them: "
        "byte copies, or encoded by a lossy cold-page codec "
        "(kv_cache_compression_config) when one is set. It takes the disk "
        "level's place, so it cannot be combined with `disk_cache_size`.")

    pool_ratio: Optional[List[_PositiveFiniteFloat]] = Field(
        default=None,
        min_length=1,
        status="prototype",
        description=
        "Split of `size` across layer groups, one positive weight per layer "
        "group in KV cache manager v2 layer-group ID order (normalized). None "
        "follows the hot tier's split.")

    expected: Optional[RemoteExpectedDonorsConfig] = Field(
        default=None,
        status="prototype",
        description=
        "With it, the rank waits until these donors have reported and fails "
        "at once if they cannot cover the claims, instead of after a claim "
        "wait.")

    donor_wait_timeout_s: _RemoteTimeoutSeconds = Field(
        default=900.0,
        status="prototype",
        description=
        "Seconds the rank waits for donors, applied to each wait on its own: "
        "for the expected donors to report, and for each chunk claim. Donors "
        "publish while their own servers start, so this bounds the job's "
        "startup skew per wait, not in total. At most 1e6.")

    io_threads: NonNegativeInt = Field(
        default=0,
        le=256,
        status="prototype",
        description=
        "Worker threads for asynchronous host-concluded (NIXL) remote cache "
        "I/O (0 to 256). 0 keeps NIXL transfers synchronous on the caller "
        "thread; values > 0 run a per-manager background worker pool with "
        "reads prioritized ahead of required writes and write-through. Only "
        "supported with the `nixl` transport. Operates independently of "
        "`write_through` and `keep_copy_after_restore`.")

    keep_copy_after_restore: bool = Field(
        default=False,
        status="prototype",
        description=
        "Keep a committed page's remote copy after restoring it, so its next "
        "eviction back to the remote level reuses the slot without writing. "
        "Keep False (exclusive mode) for capacity-constrained or peer-donated "
        "RAM remote tiers comparable in size to local host memory: retained "
        "copies duplicate pages still resident in upper tiers and displace "
        "unique remote-only pages, reducing effective total capacity, prefix "
        "reuse, and throughput. Intended for oversized remote tiers (much "
        "larger than host memory) or write-bandwidth-limited backends.")

    write_through: bool = Field(
        default=False,
        status="prototype",
        description="Copy pages evicted GPU -> host to free remote slots in the "
        "background, behind restores and required writes. Requires the `nixl` "
        "transport and `io_threads > 0`; logs a warning and disables itself "
        "if there is no host cache tier right above this remote level. Keep "
        "False (exclusive mode) for capacity-constrained or peer-donated RAM "
        "remote tiers comparable in size to local host memory: duplicate "
        "copies consume remote slots up to `protected_copy_fraction` and "
        "reduce usable capacity and prefix reuse. Only enable when remote "
        "capacity greatly exceeds host memory and write bandwidth limits "
        "eviction; asynchronous NIXL I/O (`io_threads > 0`) works with "
        "`write_through=False`.")

    protected_copy_fraction: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        status="prototype",
        description=
        "Share of this remote level's slots (0 to 1) that retained copies "
        "(from `keep_copy_after_restore` or `write_through`) may hold ahead "
        "of pages whose only copy is in the remote level. When full, copies "
        "beyond this share are dropped before unique remote-only pages, and "
        "write-through makes no copy beyond it. 1.0 protects copies ahead of "
        "all unique remote-only pages (which can fill a RAM-sized remote tier "
        "with duplicates of host memory); use lower values — or keep both "
        "retention options False — when remote capacity, not write bandwidth, "
        "limits reuse.")

    staging_buffer_size: NonNegativeInt = Field(
        default=0,
        status="prototype",
        description=
        "Pinned host staging buffer size in bytes for remote page transfers. "
        "0 uses the default (64 MiB). Larger sizes let more asynchronous NIXL "
        "batches stay in flight concurrently without stalling on staging "
        "reclamation.")


class RemoteCacheConfig(StrictBaseModel):
    """KV cache manager v2 remote cache level in host memory that other ranks donate.

    A rank with `level` gets a cache level below the host tier whose slots live
    in memory that ranks with `donor` publish in `directory`.
    """

    directory: str = Field(
        min_length=1,
        status="prototype",
        description=
        "Rendezvous directory, on a file system every rank of the job sees, where "
        "donors publish their memory and remote cache levels claim chunks of it. "
        "Environment variables are expanded, and one that is not set is an "
        "error; the directory is created if missing. Use one directory per job."
    )

    transport: RemoteTransportConfig = Field(
        default_factory=RemoteNixlTransportConfig,
        status="prototype",
        description=
        "How pages move: {kind: nixl} (one-sided NIXL RDMA, the default) or "
        "{kind: fabric} (CUDA fabric memory copied over NVLink).")

    donor: Optional[RemoteDonorConfig] = Field(
        default=None,
        status="prototype",
        description="This rank's donation; None donates nothing.")

    level: Optional[RemoteLevelConfig] = Field(
        default=None,
        status="prototype",
        description="This rank's remote cache level; None gives it none.")

    @model_validator(mode="after")
    def validate_remote_cache(self) -> 'RemoteCacheConfig':
        if self.donor is None and self.level is None:
            raise ValueError(
                "remote_cache_config needs a `donor`, a `level`, or both")
        if self.level is not None:
            if self.level.io_threads > 0 and self.transport.kind != "nixl":
                raise ValueError(
                    "remote_cache_config.level.io_threads > 0 is only "
                    "supported with the `nixl` transport")
            if self.level.write_through and (self.transport.kind != "nixl"
                                             or self.level.io_threads == 0):
                raise ValueError(
                    "remote_cache_config.level.write_through requires the "
                    "`nixl` transport with `io_threads > 0`")
        return self


# Mixed-precision KV dtype: "mixed_<low dtype>_<high dtype>". The
# first/last tokens and the attention inputs use the second dtype;
# the full history is stored in the first. Requires KV cache manager V2.
_MIXED_PRECISION_KV_DTYPE = re.compile(
    r"^mixed_(?P<low>nvfp4)_(?P<high>fp8|float16|bfloat16)$")
_MIXED_PRECISION_KV_DTYPES = tuple(f"mixed_nvfp4_{high}"
                                   for high in ("fp8", "float16", "bfloat16"))


class MixedPrecisionKV(NamedTuple):
    """Layout of a mixed-precision KV cache, parsed from KvCacheConfig."""
    low: str
    high: str
    first_n: int
    last_n: int


@PybindMirror.mirror_pybind_fields(_KvCacheConfig)
class KvCacheConfig(StrictBaseModel, PybindMirror):
    """Configuration for the KV cache."""
    enable_block_reuse: bool = Field(
        default=True,
        description=
        "Controls if KV cache blocks can be reused for different requests.")
    max_tokens: Optional[int] = Field(
        default=None,
        description=
        "The maximum number of tokens that should be stored in the KV cache. If both `max_tokens` and `free_gpu_memory_fraction` are specified, memory corresponding to the minimum will be used."
    )
    max_attention_window: Optional[List[int]] = Field(
        default=None,
        min_length=1,
        description=
        "Size of the attention window for each sequence. Only the last tokens will be stored in the KV cache. If the number of elements in `max_attention_window` is less than the number of layers, `max_attention_window` will be repeated multiple times to the number of layers."
    )
    sink_token_length: Optional[int] = Field(
        default=None,
        description=
        "Deprecated and ignored on the PyTorch backend. StreamingLLM is not supported "
        "by the PyTorch attention kernels — any non-None value has no effect and "
        "will be silently dropped before reaching the executor.",
        deprecated=True)
    free_gpu_memory_fraction: Optional[float] = Field(
        default=0.9,
        ge=0,
        le=1,
        description=
        "The fraction of GPU memory fraction that should be allocated for the KV cache. Default is 90%. If both `max_tokens` and `free_gpu_memory_fraction` are specified, memory corresponding to the minimum will be used."
    )
    host_cache_size: Optional[int] = Field(
        default=None,
        description=
        "Size of the host cache in bytes. If both `max_tokens` and `host_cache_size` are specified, memory corresponding to the minimum will be used."
    )
    host_cache_bind_to_gpu_numa_node: bool = Field(
        default=False,
        description=
        "Allocate the host cache tier only on the GPU's host NUMA node, reclaiming page "
        "cache there instead of spilling to another node. Startup fails on every rank when "
        "the GPU reports no host NUMA node or that node cannot hold the tiers of all "
        "co-located ranks. Only used by KV cache manager v2 in the PyTorch backend.",
        status="prototype")
    disk_cache_size: Optional[NonNegativeInt] = Field(
        default=None,
        description=
        "Size of the disk cache in bytes. Only used by KV cache manager v2 in the PyTorch backend."
    )
    disk_cache_path: Optional[str] = Field(
        default=None,
        description=
        "Directory used for disk KV cache files. Must be set when `disk_cache_size` is positive."
    )
    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    remote_cache_config: Optional[RemoteCacheConfig] = Field(
        default=None,
        status="prototype",
        description=
        "KV cache manager v2 remote cache level in host memory that other ranks "
        "donate (usually generation ranks to context ranks). None disables it.")
    disk_io_threads: NonNegativeInt = Field(
        default=0,
        le=256,
        status="prototype",
        description=
        "Worker threads for asynchronous disk KV cache I/O. The pool is process-wide: the first KV cache manager "
        "that sets a nonzero value starts it for the life of the process, and later values, including 0, do not "
        "change it. Without a pool, each disk transfer is a blocking read/write loop in a CUDA host callback, "
        "and CUDA may run host callbacks one at a time, so disk transfers can serialize. Only used by KV "
        "cache manager v2 with a disk cache.")
    disk_keep_copy_after_restore: bool = Field(
        default=False,
        status="prototype",
        description=
        "Keep a reusable block's disk copy after restoring it from disk, so evicting it to disk again writes "
        "nothing. Only used by KV cache manager v2 with a disk cache.")
    disk_write_through: bool = Field(
        default=False,
        status="prototype",
        description=
        "When a reusable block is evicted from GPU to host, also copy it to disk in the background, so its "
        "later host-to-disk eviction writes nothing. Copies use free disk space only and are written after "
        "restores and evictions. Requires `disk_io_threads` > 0. Only used by KV cache manager v2 with a disk "
        "cache.")
    disk_protected_copy_fraction: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        status="prototype",
        description=
        "Share of the disk cache that the copies kept by `disk_keep_copy_after_restore` and `disk_write_through` "
        "may hold ahead of blocks stored only on disk. When the disk is full, copies beyond this share are dropped "
        "before any of those blocks, and write-through makes no copy beyond it. 1.0 keeps copies ahead of all of "
        "them, which saves the most writes; lower values keep more distinct blocks on disk when disk capacity, "
        "not write bandwidth, limits reuse. Only used by KV cache manager v2 with a disk cache."
    )
    cross_kv_cache_fraction: Optional[float] = Field(
        default=None,
        description=
        "The fraction of the KV Cache memory should be reserved for cross attention. If set to p, self attention will use 1-p of KV Cache memory and cross attention will use p of KV Cache memory. Defaults to None (unset); must be set when using an encoder-decoder model and must not be set otherwise."
    )
    cold_tier_offload_min_priority: Optional[int] = Field(
        default=None,
        description=
        "Minimum priority for offloading unreferenced blocks from the hot tier to cold tiers. "
        "Blocks with priority at or above this value can be offloaded. Defaults to 30 when unset."
    )
    secondary_offload_min_priority: Optional[int] = Field(
        default=None,
        status="deprecated",
        deprecated="Use cold_tier_offload_min_priority instead.",
        telemetry=False,
        exclude=True,
        description="Deprecated alias for cold_tier_offload_min_priority.")
    event_buffer_max_size: int = Field(
        default=0,
        description=
        "Maximum size of the event buffer. If set to 0, the event buffer will not be used."
    )
    attention_dp_events_gather_period_ms: int = Field(
        default=5,
        description=
        "The period in milliseconds to gather attention DP events across ranks."
    )
    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    kv_events_config: Optional[KVEventsConfig] = Field(
        default=None,
        status="prototype",
        description=
        "Streaming (push-based) KV cache event publishing (KV cache manager V2 only). When set, "
        "each rank publishes its own events directly (e.g. over ZeroMQ) instead "
        "of the buffered event_buffer_max_size gather/poll path.")
    enable_partial_reuse: bool = Field(
        default=True,
        description=
        "Whether blocks that are only partially matched can be reused.")
    copy_on_partial_reuse: bool = Field(
        default=True,
        description=
        "Whether partially matched blocks that are in use can be reused after copying them."
    )
    use_uvm: bool = Field(default=False,
                          description="Whether to use UVM for the KV cache.")
    max_gpu_total_bytes: NonNegativeInt = Field(
        default=0,
        description=
        "The maximum size in bytes of GPU memory that can be allocated for the KV cache. If both `max_gpu_total_bytes` and `free_gpu_memory_fraction` are specified, memory corresponding to the minimum will be allocated."
    )

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    iteration_stats_interval: PositiveInt = Field(
        default=1,
        description=
        "How often (in iterations) to collect per-iteration KV cache statistics. "
        "A value of 1 means every iteration; a value of N means every Nth iteration. "
        "Between collections, the C++ deltas accumulate, so the reported deltas cover N iterations."
    )

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    dtype: str = Field(
        default="auto",
        description=
        "The data type for the KV cache. 'auto' (default) leaves the checkpoint's "
        "own KV-cache quantization metadata untouched (quant_config.kv_cache_quant_algo "
        "is inherited as-is); 'fp8', 'fp8_ds_mla', or 'nvfp4' override it explicitly. "
        "'fp8_ds_mla' selects the packed FP8 cache used by sparse MLA on SM90/SM120/SM121. "
        "'mixed_nvfp4_<dtype>' (prototype) stores the full KV history in NVFP4 and "
        "keeps the first and last N tokens of every sequence in <dtype> "
        "('fp8', 'float16' or 'bfloat16'), N from mixed_precision_first_n and "
        "mixed_precision_last_n; requires KV cache manager V2. "
        "Resolved at "
        "LLM-construction time, including when set via trtllm-serve "
        "--extra_llm_api_options.",
        telemetry=TelemetryField.categorical("auto", "float16", "bfloat16",
                                             "float32", "fp8", "fp8_ds_mla",
                                             "nvfp4",
                                             *_MIXED_PRECISION_KV_DTYPES))

    mixed_precision_first_n: NonNegativeInt = Field(
        default=256,
        status="prototype",
        description=
        "Mixed-precision KV only: number of leading tokens per sequence kept at the "
        "mixed-precision high dtype (the second part of the mixed dtype). Tokens are kept in "
        "whole cache pages.")

    mixed_precision_last_n: NonNegativeInt = Field(
        default=256,
        status="prototype",
        description=
        "Mixed-precision KV only: number of most recent tokens per sequence kept at "
        "the mixed-precision high dtype (the second part of the mixed dtype). Tokens are kept "
        "in whole cache pages.")

    mixed_precision_reuse: Literal["default", "strict", "recompute"] = Field(
        default="default",
        status="prototype",
        description=
        "Block reuse of a cached prefix whose high-precision copy of its last N tokens was evicted "
        "(mixed-precision KV and the cold-page first/last-N window). 'default' reuses the prefix "
        "down to its last block boundary and reads those tokens from the history (the "
        "low-precision pool, or with the cold-page window the layer's own pages) until they leave "
        "the window, so they keep the history's precision. 'recompute' reuses the prefix only up "
        "to before them and recomputes them in high precision, reading the N tokens before them "
        "from the history. 'strict' reuses the prefix only where its high-precision copy is "
        "complete and recomputes the rest; without first-N sink tokens, reuse is always strict."
    )

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    mamba_ssm_cache_dtype: Literal[
        "auto", "float16", "bfloat16", "float32", "int8"] = Field(
            default="auto",
            description=
            "The data type to use for the Mamba SSM cache. If set to 'auto', the data type will be inferred from the model config. "
            "'int8' is accepted only when the modeling_v2 target that claims the model declares its "
            "state-pool layout; it is refused otherwise.")

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    mamba_ssm_stochastic_rounding: bool = Field(
        default=False,
        description=
        "Enable stochastic rounding for Mamba SSM state updates. Only applicable with float16 cache dtype."
    )

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    mamba_ssm_philox_rounds: int = Field(
        default=10,
        ge=1,
        description=
        "Number of Philox rounds for stochastic rounding PRNG. Higher values give better randomness "
        "but increase compute cost. Only used when mamba_ssm_stochastic_rounding is enabled."
    )

    tokens_per_block: int = Field(default=32,
                                  description="The number of tokens per block.")

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    mamba_state_cache_interval: Optional[NonNegativeInt] = Field(
        default=None,
        status="deprecated",
        telemetry=False,
        exclude=True,
        description=
        "Deprecated alias for mamba_state_config.periodic_snapshot_interval.")

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    mamba_state_config: MambaStateConfig = Field(
        default_factory=MambaStateConfig,
        description="Configuration for reusable Mamba state snapshots.")

    use_kv_cache_manager_v2: bool | Literal["auto"] = Field(
        default=True,
        status="prototype",
        description=
        "Whether to use the KV cache manager v2 (experimental). Defaults to "
        "True. Set False to select V1 for models that support it. 'auto' uses "
        "the model-specific preference and falls back to False when the model "
        "does not declare one. V1 is deprecated as of TensorRT-LLM 1.4 "
        "(2026-11) and will be removed after the 3-month migration period.")

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    enable_swa_scratch_reuse: bool = Field(
        default=False,
        status="prototype",
        description=
        "Whether KV cache manager v2 uses SWA scratch reuse during prefill.")

    kv_cache_event_hash_algo: Literal[
        "auto", "v1_block_key", "v2_sha256", "v2_sha256_64"] = Field(
            default="auto",
            status="prototype",
            description=
            "The block hash algorithm used by KV cache manager events. "
            "'auto' uses the native hash for each KV cache manager. "
            "Explicit V2 hash choices are ignored with a warning by the V1 "
            "KV cache manager.")

    max_util_for_resume: float = Field(
        default=0.95,
        gt=0,
        le=1,
        status="prototype",
        description=
        "The maximum utilization of the KV cache for resume. Default is 95%. Only used when using KV cache manager v2 (experimental)."
    )

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    defer_generation_only_release: bool = Field(
        default=False,
        status="prototype",
        description="Release the KV cache of a finished generation-only request "
        "(disaggregated generation server) after the next forward is enqueued, "
        "so that the host-side release overlaps GPU work. The pages return one "
        "iteration later, or as soon as the scheduler runs out of pages, before "
        "it suspends or recompute-pauses a running request. Their KV cache events "
        "are published one iteration later too, "
        "or in the same iteration when the server goes idle. Requires KV cache manager v2 and the overlap scheduler "
        "without pipeline parallelism.")

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    disagg_gen_prealloc_tokens: _StrictNonNegativeInt = Field(
        default=0,
        status="prototype",
        description=
        "Extra KV cache tokens preallocated on disaggregated generation "
        "admission (default 0 disables preallocation). Consumed as credit "
        "across early decode steps, returning speculative rewind tokens to "
        "credit instead of shrinking preallocated blocks; falls back to the "
        "base target and reclaims unused preallocated blocks on demand under "
        "tight GPU memory. Only used by KV cache manager v2 (non-draft, "
        "without block reuse, pipeline parallelism, helix CP, sparse KV "
        "offload, SWA scratch reuse, history-managing KV compression, or a "
        "custom gen-init admission gate); ignored with a warning on "
        "unsupported generation worker configurations.")

    enable_kv_pool_rebalance: bool = Field(
        default=False,
        status="prototype",
        description=
        "Opt in to the KVCacheManagerV2 auto-tuner (``adjust()``) for "
        "rebalancing pool-group ratios between iterations. When True the "
        "PyExecutor calls ``adjust()`` opportunistically; the auto-tuner "
        "itself remains gated by the ``kv_pool_rebalance_config`` thresholds "
        "(2000 samples / 120s by default). When False (default) the rebalance "
        "hook is skipped entirely and pool ratios remain at their "
        "warmup-derived values. Beta: enable at your own risk. Only used when "
        "using KV cache manager v2 (experimental). This option is incompatible "
        "with dtype='fp8_ds_mla' and with CSA2 sparse attention.")

    kv_pool_rebalance_config: KvPoolRebalanceConfig = Field(
        default_factory=KvPoolRebalanceConfig,
        status="prototype",
        description=
        "Tuning for the KVCacheManagerV2 pool rebalance auto-tuner. Only used when "
        "``enable_kv_pool_rebalance`` is True.")

    disk_prefetch_num_reqs: int = Field(
        default=0,
        ge=0,
        description=
        "Number of queued context requests to prefetch disk-tier KV cache blocks to host for. "
        "Set to 0 to disable prefetch. Only effective with KV cache manager v2 and block reuse enabled."
    )

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    fp8_context_mla_kv_len_cap: Optional[int] = Field(
        default=None,
        status="prototype",
        description=
        "Override, in tokens, for the max summed attended-KV length (total_kv_len) per forward step that "
        "the context-MLA attention workspace is reserved and scheduled for. Applies to backends "
        "that declare attended-KV workspace, including dense FP8-KV and NVFP4-KV MLA and sparse "
        "MLA gathers. None (default) requests the never-stall worst case "
        "min(max_batch_size, max_num_tokens) * max_seq_len; the memory budget may reduce the "
        "admitted capacity. The override is floored at max_seq_len and capped at that worst case. "
        "Smaller values may leave more memory for KV cache, but the reserve cannot drop below the backend's "
        "staging floor after crediting staging actually measured during profiling. An override "
        "below that floor still limits admission without necessarily freeing more memory. "
        "Takes effect only when the estimator reserves this workspace: block reuse without "
        "chunked prefill, or chunked prefill whose staging profiling could not measure. "
        "It is ignored otherwise, including on decode-only workers. "
        "The scheduler defers context requests whose summed attended KV exceeds the admitted cap."
    )

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    pool_ratio: Optional[List[float]] = Field(
        default=None,
        min_length=1,
        status="prototype",
        description="Initial hot-tier byte ratios by layer group for KV cache "
        "manager v2. Values map to KVCacheManagerV2 layer-group ID order and "
        "must sum to 1.0. Cold tiers preserve the implied slot-count ratios. Hybrid Mamba "
        "models and DeepSeek-V4 use this directly, so avg_seq_len does not take "
        "effect when this is set.")

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    avg_seq_len: Optional[PositiveInt] = Field(
        default=None,
        status="prototype",
        description=
        "Average total sequence length of the serving workload, used to build the "
        "KV cache manager v2 typical step for hybrid Mamba models and DeepSeek-V4. "
        "Hybrid Mamba models warn and fall back to half of max_seq_len when this is "
        "unset. This does not take effect when pool_ratio is set.")

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    block_reuse_config: BlockReuseConfig = Field(
        default_factory=BlockReuseConfig,
        status="prototype",
        description="KV cache manager v2 configuration for block reuse policies."
    )

    # This is a pure python field, not a pybind field. It is only for the Pytorch backend.
    enable_disagg_completion_reservation: bool = Field(
        default=False,
        status="prototype",
        description=
        "Reserve logical GPU KV capacity for completion on a disaggregated "
        "server using KV cache manager v2, no host or disk tier, beam width 1, "
        "one pipeline stage, and full attention on every layer. Explicit V1 "
        "or offload configurations are rejected; other unmet conditions are "
        "logged and disable reservation. Context-only requests reserve their "
        "remaining prompt; every decoding request also reserves output growth, "
        "including local full requests. Bounds are capped at idle pool capacity. "
        "A deferred request holds back later admissions while admitted work "
        "continues. No pages are allocated early. A connector can enable this "
        "policy through requires_completion_reservation.")

    @model_validator(mode='after')
    def validate_disagg_completion_reservation(self) -> 'KvCacheConfig':
        """Reject configuration-only incompatibilities before loading the model."""
        if self.enable_disagg_completion_reservation:
            if self.use_kv_cache_manager_v2 is False:
                raise ValueError(
                    "enable_disagg_completion_reservation requires use_kv_cache_manager_v2=True"
                )
            if self.host_cache_size is not None and self.host_cache_size > 0:
                raise ValueError(
                    "enable_disagg_completion_reservation requires host_cache_size=0"
                )
            if self.disk_cache_size:
                raise ValueError(
                    "enable_disagg_completion_reservation requires no disk cache tier"
                )
        return self

    def _to_pybind(self):
        config = _KvCacheConfig(
            enable_block_reuse=self.enable_block_reuse,
            max_tokens=self.max_tokens,
            max_attention_window=self.max_attention_window,
            free_gpu_memory_fraction=self.free_gpu_memory_fraction,
            host_cache_size=self.host_cache_size,
            cross_kv_cache_fraction=self.cross_kv_cache_fraction,
            secondary_offload_min_priority=self.cold_tier_offload_min_priority,
            event_buffer_max_size=self.event_buffer_max_size,
            enable_partial_reuse=self.enable_partial_reuse,
            copy_on_partial_reuse=self.copy_on_partial_reuse,
            use_uvm=self.use_uvm,
            attention_dp_events_gather_period_ms=self.
            attention_dp_events_gather_period_ms,
            max_gpu_total_bytes=self.max_gpu_total_bytes)
        return config

    @model_validator(mode='after')
    def migrate_legacy_offload_min_priority(self) -> 'KvCacheConfig':
        legacy = self.__dict__.get('secondary_offload_min_priority')
        if legacy is None:
            return self
        if (self.cold_tier_offload_min_priority is not None
                and self.cold_tier_offload_min_priority != legacy):
            raise ValueError(
                "cold_tier_offload_min_priority and secondary_offload_min_priority "
                "must match when both are set.")
        logger.warning(
            "'kv_cache_config.secondary_offload_min_priority' is deprecated; "
            "use 'kv_cache_config.cold_tier_offload_min_priority' instead.")
        self.cold_tier_offload_min_priority = legacy
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == 'secondary_offload_min_priority':
            super().__setattr__('cold_tier_offload_min_priority', value)
        elif (name == 'cold_tier_offload_min_priority'
              and 'secondary_offload_min_priority' in self.model_fields_set):
            self.__dict__['secondary_offload_min_priority'] = value

    @field_validator('free_gpu_memory_fraction')
    @classmethod
    def validate_free_gpu_memory_fraction(cls, v: float):
        """Validates that the fraction is between 0.0 and 1.0."""
        if not 0 <= v <= 1:
            raise ValueError(
                "kv_cache_config.free_gpu_memory_fraction must be a float between 0 and 1"
            )
        return v

    @field_validator('cross_kv_cache_fraction')
    @classmethod
    def validate_cross_kv_cache_fraction(cls, v: Optional[float]):
        if v is None:
            return v
        if not 0 <= v <= 1:
            raise ValueError(
                "kv_cache_config.cross_kv_cache_fraction must be a float between 0 and 1"
            )
        return v

    @field_validator('dtype')
    @classmethod
    def validate_dtype(cls, v: str):
        v = v.lower()
        if v in ("auto", "fp8", "fp8_ds_mla",
                 "nvfp4") or v in _str_to_torch_dtype_dict.keys():
            return v
        if _MIXED_PRECISION_KV_DTYPE.match(v):
            return v

        raise ValueError(
            'kv_cache_config.dtype must be one of "auto", "fp8", "fp8_ds_mla", '
            '"nvfp4", "mixed_nvfp4_<fp8|float16|bfloat16>", or valid '
            'torch.dtype string')

    @property
    def mixed_precision_kv(self) -> Optional[MixedPrecisionKV]:
        """Layout of a mixed-precision KV cache, else None."""
        match = _MIXED_PRECISION_KV_DTYPE.match(self.dtype)
        if match is None:
            return None
        return MixedPrecisionKV(match["low"], match["high"],
                                self.mixed_precision_first_n,
                                self.mixed_precision_last_n)

    @model_validator(mode='after')
    def reject_fp8_ds_mla_pool_rebalance(self) -> 'KvCacheConfig':
        """Reject resizing while packed sparse-MLA pool views are fixed."""
        if self.dtype == "fp8_ds_mla" and self.enable_kv_pool_rebalance:
            raise ValueError(
                "kv_cache_config.dtype='fp8_ds_mla' is incompatible with "
                "kv_cache_config.enable_kv_pool_rebalance=True because packed "
                "sparse-MLA pool views are fixed at cache-manager construction time."
            )
        return self

    @field_validator('max_gpu_total_bytes')
    @classmethod
    def validate_max_gpu_total_bytes(cls, v: int):
        if v < 0:
            raise ValueError(
                "kv_cache_config.max_gpu_total_bytes must be non-negative")
        return v

    @model_validator(mode='after')
    def migrate_legacy_mamba_interval(self) -> 'KvCacheConfig':
        """Copy the deprecated Mamba interval into its nested replacement."""
        if self.mamba_state_cache_interval is None:
            return self
        if ("periodic_snapshot_interval"
                in self.mamba_state_config.model_fields_set):
            raise ValueError("Cannot set both "
                             "'kv_cache_config.mamba_state_cache_interval' and "
                             "'kv_cache_config.mamba_state_config."
                             "periodic_snapshot_interval'.")
        logger.warning(
            "'kv_cache_config.mamba_state_cache_interval' is deprecated; use "
            "'kv_cache_config.mamba_state_config."
            "periodic_snapshot_interval' instead.")
        self.mamba_state_config = self.mamba_state_config.model_copy(
            update={
                "periodic_snapshot_interval": self.mamba_state_cache_interval
            })
        return self

    @model_validator(mode='after')
    def validate_swa_endpoint_rewind(self) -> 'KvCacheConfig':
        if self.block_reuse_config.swa_endpoint_rewind_tokens > 0:
            if not self.enable_block_reuse:
                raise ValueError(
                    "block_reuse_config.swa_endpoint_rewind_tokens requires "
                    "kv_cache_config.enable_block_reuse=True.")
            if self.use_kv_cache_manager_v2 is False:
                raise ValueError(
                    "block_reuse_config.swa_endpoint_rewind_tokens requires "
                    "kv_cache_config.use_kv_cache_manager_v2=True.")
        return self

    @model_validator(mode='after')
    def migrate_mamba_branch_snapshot(self) -> 'KvCacheConfig':
        """Copy the deprecated Mamba branch snapshot flag into block_reuse_config.

        Runs before validate_branch_snapshot. The old flag had no effect
        without block reuse, so it is not copied then rather than rejected.
        """
        if not self.mamba_state_config.enable_branch_snapshot:
            return self
        if ("enable_branch_snapshot" in self.block_reuse_config.model_fields_set
                and not self.block_reuse_config.enable_branch_snapshot):
            raise ValueError(
                "Cannot set both 'kv_cache_config.mamba_state_config."
                "enable_branch_snapshot=True' and 'kv_cache_config."
                "block_reuse_config.enable_branch_snapshot=False'.")
        logger.warning(
            "'kv_cache_config.mamba_state_config.enable_branch_snapshot' is "
            "deprecated; use 'kv_cache_config.block_reuse_config."
            "enable_branch_snapshot' instead.")
        if self.enable_block_reuse:
            self.block_reuse_config = self.block_reuse_config.model_copy(
                update={"enable_branch_snapshot": True})
        return self

    @model_validator(mode='after')
    def validate_branch_snapshot(self) -> 'KvCacheConfig':
        if self.block_reuse_config.enable_branch_snapshot:
            if not self.enable_block_reuse:
                raise ValueError(
                    "block_reuse_config.enable_branch_snapshot requires "
                    "kv_cache_config.enable_block_reuse=True.")
            if self.use_kv_cache_manager_v2 is False:
                raise ValueError(
                    "block_reuse_config.enable_branch_snapshot requires "
                    "kv_cache_config.use_kv_cache_manager_v2=True.")
        return self

    @model_validator(mode='after')
    def validate_disk_cache_config(self):
        if self.disk_cache_size is not None and self.disk_cache_size > 0:
            if not self.disk_cache_path:
                raise ValueError(
                    "kv_cache_config.disk_cache_path must be set when disk_cache_size is positive"
                )
            if not os.path.isdir(self.disk_cache_path):
                raise ValueError(
                    f"kv_cache_config.disk_cache_path {self.disk_cache_path} does not exist or is not a directory"
                )
        if self.disk_write_through and self.disk_io_threads == 0:
            raise ValueError(
                "kv_cache_config.disk_write_through requires disk_io_threads > 0"
            )
        disk_options = [
            name for name, value in (
                ("disk_io_threads", self.disk_io_threads > 0),
                ("disk_keep_copy_after_restore",
                 self.disk_keep_copy_after_restore),
                ("disk_write_through", self.disk_write_through),
                ("disk_protected_copy_fraction",
                 self.disk_protected_copy_fraction != 1.0),
            ) if value
        ]
        if disk_options:
            if not self.disk_cache_size:
                raise ValueError(
                    f"kv_cache_config.{', '.join(disk_options)} requires disk_cache_size > 0"
                )
            if self.use_kv_cache_manager_v2 is False:
                raise ValueError(
                    f"kv_cache_config.{', '.join(disk_options)} requires use_kv_cache_manager_v2"
                )
            if not self.enable_block_reuse and (
                    self.disk_keep_copy_after_restore
                    or self.disk_write_through):
                logger.warning(
                    "kv_cache_config.disk_keep_copy_after_restore and disk_write_through have no effect with "
                    "enable_block_reuse=False: they act only on reusable blocks."
                )
            if (self.disk_protected_copy_fraction != 1.0
                    and not (self.disk_keep_copy_after_restore
                             or self.disk_write_through)):
                logger.warning(
                    "kv_cache_config.disk_protected_copy_fraction has no effect without "
                    "disk_keep_copy_after_restore or disk_write_through: there are no disk copies to limit."
                )
        return self

    @model_validator(mode='after')
    def validate_remote_cache_config(self) -> 'KvCacheConfig':
        remote = self.remote_cache_config
        if remote is None:
            return self
        if self.use_kv_cache_manager_v2 is False:
            raise ValueError("kv_cache_config.remote_cache_config requires "
                             "use_kv_cache_manager_v2")
        if remote.level is not None and self.disk_cache_size:
            raise ValueError(
                "kv_cache_config.remote_cache_config.level and "
                "disk_cache_size cannot both be set: the remote level takes the "
                "disk level's place")
        if remote.level is not None and self.enable_kv_pool_rebalance:
            raise ValueError(
                "kv_cache_config.remote_cache_config.level and "
                "enable_kv_pool_rebalance cannot both be set: a rebalance "
                "would claim donor chunks while every request waits")
        return self

    @model_validator(mode='after')
    def validate_defer_generation_only_release(self) -> 'KvCacheConfig':
        if (self.defer_generation_only_release
                and self.use_kv_cache_manager_v2 is False):
            raise ValueError(
                "kv_cache_config.defer_generation_only_release requires "
                "kv_cache_config.use_kv_cache_manager_v2=True.")
        return self

    @model_validator(mode='after')
    def validate_kda_2fp4_replay(self) -> 'KvCacheConfig':
        if self.mamba_state_config.kda_2fp4_replay:
            if self.use_kv_cache_manager_v2 is False:
                raise ValueError(
                    "KDA 2FP4 replay requires KV cache manager V2.")
            if self.enable_kv_pool_rebalance:
                raise ValueError(
                    "KDA 2FP4 replay requires enable_kv_pool_rebalance=False.")
        return self

    @model_validator(mode='after')
    def validate_v2_host_scheduling_options(self) -> 'KvCacheConfig':
        if (self.use_kv_cache_manager_v2 is False
                and self.disagg_gen_prealloc_tokens > 0):
            raise ValueError(
                "kv_cache_config.disagg_gen_prealloc_tokens requires "
                "kv_cache_config.use_kv_cache_manager_v2=True.")
        return self

    @model_validator(mode='after')
    def validate_mamba_snapshot_offsets(self) -> 'KvCacheConfig':
        state_config = self.mamba_state_config
        has_additional_snapshots = bool(
            state_config.additional_snapshot_offsets_from_start
            or state_config.additional_snapshot_offsets_from_end)
        if (has_additional_snapshots and self.use_kv_cache_manager_v2 is False):
            raise ValueError(
                "kv_cache_config.mamba_state_config additional snapshot "
                "offsets require kv_cache_config.use_kv_cache_manager_v2=True.")
        if (state_config.enable_branch_snapshot
                and self.use_kv_cache_manager_v2 is False):
            raise ValueError(
                "kv_cache_config.mamba_state_config.enable_branch_snapshot "
                "requires kv_cache_config.use_kv_cache_manager_v2=True.")
        return self

    @field_validator('max_attention_window')
    @classmethod
    def validate_max_attention_window(cls, v: Optional[List[int]]):
        if v is None:
            return v

        if not isinstance(v, list) or len(v) == 0:
            raise ValueError(
                "kv_cache_config.max_attention_window must be a non-empty list of positive integers"
            )
        for i in v:
            if not isinstance(i, int):
                raise ValueError(
                    "kv_cache_config.max_attention_window must contain only integers"
                )
            if i <= 0 and i not in [LinearCacheType.RECURRENT_STATES.value]:
                raise ValueError(
                    "kv_cache_config.max_attention_window values must be positive or LinearCacheType.RECURRENT_STATES.value"
                )
        return v

    @model_validator(mode='after')
    def validate_mixed_precision_retention(self) -> 'KvCacheConfig':
        """Require at least one token per sequence in the mixed-precision high dtype."""
        if (self.mixed_precision_kv is not None and self.mixed_precision_first_n
                == self.mixed_precision_last_n == 0):
            raise ValueError(
                "Mixed-precision KV requires mixed_precision_first_n or "
                "mixed_precision_last_n to be greater than zero.")
        return self

    @field_validator('pool_ratio')
    @classmethod
    def validate_pool_ratio(cls, v: Optional[List[float]]):
        if v is None:
            return v
        if any(r <= 0 for r in v):
            raise ValueError(
                "kv_cache_config.pool_ratio values must be positive")
        if not math.isclose(sum(v), 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(
                "kv_cache_config.pool_ratio values must sum to 1.0")
        return v


# Legacy env-var selectors for the "DEFAULT" cache-transceiver backend,
# ordered by priority. Single source of truth shared with
# _torch/disaggregation/kv_cache_transceiver.py.
_CACHE_TRANSCEIVER_BACKEND_ENV_VARS = (
    ("TRTLLM_USE_NIXL_KVCACHE", "NIXL"),
    ("TRTLLM_USE_UCX_KVCACHE", "UCX"),
    ("TRTLLM_USE_MOONCAKE_KVCACHE", "MOONCAKE"),
    ("TRTLLM_USE_MPI_KVCACHE", "MPI"),
)


@PybindMirror.mirror_pybind_fields(_CacheTransceiverConfig)
class CacheTransceiverConfig(StrictBaseModel, PybindMirror):
    """Configuration for the cache transceiver."""

    _rank_info_auth_key: Optional[bytes] = PrivateAttr(default=None)

    backend: Optional[Literal[
        "DEFAULT", "UCX", "NIXL", "MOONCAKE", "MPI"]] = Field(
            default=None,
            description=
            "The communication backend type to use for the cache transceiver.")

    transceiver_runtime: Optional[Literal["CPP", "PYTHON", "auto"]] = Field(
        default="PYTHON",
        description=
        "The runtime implementation. 'PYTHON' (default) selects the Python "
        "transceiver, while 'CPP' selects the C++ transceiver and requires "
        "kv_cache_config.use_kv_cache_manager_v2=False with a model that "
        "supports V1. 'auto' adopts "
        "the model's preferred runtime when it declares one; otherwise it "
        "selects the Python transceiver, falling back to the C++ transceiver "
        "only when this config itself rules it out (non-NIXL backend or a "
        "null kv_transfer_timeout_ms) — any other incompatibility fails at "
        "transceiver creation. The fallback is decided independently on "
        "each server and is only logged, not surfaced, so keep context and "
        "generation server configurations consistent. None is equivalent "
        "to 'CPP'. 'auto' is resolved on the PyTorch backend's standard "
        "model-loading path. The C++ transceiver ('CPP' and None) is "
        "deprecated as of TensorRT-LLM 1.4 (2026-11) and will be removed "
        "after the 3-month migration period.")

    max_tokens_in_buffer: Optional[int] = Field(
        default=None,
        description="The max number of tokens the transfer buffer can fit.")

    kv_transfer_timeout_ms: Optional[PositiveInt] = Field(
        default=60000,
        description=
        "KV cache transfer timeout in milliseconds. Blocking sender waits use "
        "it as an absolute deadline; blocking receive task waits use it per "
        "task. The Python V2 transceiver requires a finite value; None remains "
        "available to other runtimes. It is distinct from the sender future "
        "wait slice.")

    kv_transfer_sender_future_timeout_ms: Optional[PositiveInt] = Field(
        default=1000,
        description=
        "Duration in milliseconds of each bounded sender future wait slice "
        "while polling KV transfer completion. It does not set the overall "
        "transfer deadline.")

    kv_transfer_poll_interval_ms: Optional[PositiveInt] = Field(
        default=5000,
        description=
        "Bounded wait interval in milliseconds for polling KV transfer "
        "progress when active transfers block disaggregated admission.")

    kv_cache_bounce_size_mb: int = Field(
        default=0,
        ge=0,
        description=
        "Size in MiB of the KV-cache bounce buffer in the C++ NIXL transfer "
        "agent; 0 (default) turns it off and KV fragments are written "
        "directly with standard NIXL. A positive value allocates one buffer "
        "of this size per rank, shared by send and receive. Use a power of "
        "two such as 256, 512 or 1024; for other values only the largest "
        "power of two that fits is used. For an eligible write, the sender "
        "gathers the fragments into the buffer and sends them in chunks, "
        "and the receiver scatters them into its KV cache. By default a "
        "write is eligible only with >= 1024 descriptors averaging <= 16 KiB "
        "(typical when context and generation split attention heads "
        "differently); agent_bounce_params changes that. Set it on both "
        "context and generation servers; if either side has 0, the pair "
        "uses standard NIXL. If either side's buffer is smaller than "
        "max_chunk_size (32 MiB by default), both sides must use the same "
        "size, or the pair uses standard NIXL. Requires the Python (v2) "
        "transceiver with the C++ NIXL agent; on a build without bounce "
        "support (libzmq) a positive value fails at startup. The C++ "
        "transceiver and the pure-Python NIXL agent ignore it with a "
        "warning.")

    enable_pipelined_transfer: bool = Field(
        default=False,
        description=
        "Transfer each completed prefill chunk's KV cache while later chunks "
        "compute. Requires Python NIXL, generation-first scheduling, chunked "
        "prefill, pipeline_parallel_size=1, context_parallel_size=1 on both "
        "peers, beam_width=1, no Mamba/hybrid cache, and block reuse disabled "
        "or set to all_reusable. Invalid static settings fail at startup; "
        "per-request constraints reject the request.")

    agent_bounce_buffer_enable: bool = Field(
        default=False,
        status="deprecated",
        description=
        "DEPRECATED: no-op kept so existing configs still parse; it will be "
        "removed in a future release. kv_cache_bounce_size_mb > 0 alone "
        "enables the C++ transfer-agent bounce buffer, and 0 disables it.")

    agent_bounce_params: Optional[Dict[str, str]] = Field(
        default=None,
        description=
        "Expert tuning knobs for the C++ transfer-agent bounce pipeline; see "
        "tensorrt_llm/_torch/disaggregation/nixl/bounce_knobs.py for the valid "
        "keys. Byte-valued knobs accept a KB/MB/GB suffix (e.g. '32MB'). "
        "Precedence: this dict > environment variable > built-in default. "
        "Requires kv_cache_bounce_size_mb > 0. request_timeout_ms and the "
        "effective chunk size (max_chunk_size, capped by the buffer size) "
        "must match between context and generation. "
        "max_average_descriptor_size=0 stops this worker from sending "
        "through the buffer, but it still allocates the buffer and receives "
        "bounced writes; set kv_cache_bounce_size_mb=0 to turn the feature "
        "off.")

    nixl_progress_thread_delay_us: Optional[NonNegativeInt] = Field(
        default=None,
        le=2_147_483_647,
        description=
        "Event-wait timeout in microseconds for the NIXL progress thread on "
        "the Python (v2) transceiver with the C++ NIXL bindings agent (ignored "
        "on the deprecated C++ transceiver and pure-Python NIXL agent). When "
        "None (default), resolves to 2000 us on UCX and 0 us on LIBFABRIC. On "
        "UCX, the progress thread arms worker event fds and waits in poll() "
        "for the value rounded up to whole milliseconds, so armed worker "
        "events wake immediately and active status checks progress UCX "
        "directly, avoiding idle CPU spin-polling. On LIBFABRIC, a positive "
        "value sleeps for that duration after each idle pass, which can add "
        "latency. Upper bound 2,147,483,647 matches NIXL UCX's signed 32-bit "
        "poll timeout. Set to 0 for zero-timeout spin-polling; scoped per "
        "agent so remote-cache NIXL agents keep 0 us polling.")

    nixl_num_workers: Optional[PositiveInt] = Field(
        default=None,
        le=256,
        description=
        "Number of shared UCX workers for the C++ NIXL transfer agent on the "
        "Python (v2) transceiver (ignored on the deprecated C++ transceiver, "
        "pure-Python NIXL agent, and non-UCX backends such as LIBFABRIC). "
        "Added on top of dedicated TRTLLM_NIXL_NUM_THREADS workers when "
        "num_threads > 0 so shared workers are never clamped to 1. When None "
        "(default), falls back to TRTLLM_NIXL_NUM_WORKERS (raw total UCX "
        "worker count) if set, otherwise the backend default (1 shared "
        "worker). An explicit positive integer overrides "
        "TRTLLM_NIXL_NUM_WORKERS.")

    enable_nixl_numa_affinity: bool = Field(
        default=False,
        description=
        "Opt-in NUMA pinning for NIXL agent and backend initialization "
        "(spawned NIXL progress, listener, and UCX threads) to the host NUMA "
        "node local to the rank's GPU, intersected with the calling thread's "
        "existing CPU affinity mask (fail-closed if disjoint). Applies to the "
        "Python (v2) transceiver with the C++ NIXL bindings agent only when "
        "worker-level NUMA affinity is opted out "
        "(TLLM_NUMA_AWARE_WORKER_AFFINITY=0); when worker-level affinity is "
        "active (unset or 1), the worker policy already governs thread "
        "placement and setting this flag to True logs a one-time warning and "
        "has no effect.")

    @field_validator('agent_bounce_params', mode='before')
    @classmethod
    def coerce_agent_bounce_params_to_str(cls, v):
        """Coerce agent_bounce_params values to strings (YAML often yields ints/bools)."""
        if v is None:
            return v
        if not isinstance(v, dict):
            raise ValueError(
                f"agent_bounce_params must be a dict of str to str, got "
                f"{type(v).__name__}")
        return {str(k): str(val) for k, val in v.items()}

    @model_validator(mode='after')
    def validate_bounce_config(self) -> 'CacheTransceiverConfig':
        # Deprecated no-op: warn only on True. An explicit False looks like the
        # default after apply_model_defaults_to_llm_args re-validates
        # model_dump(), and warning_once keeps that re-validation from
        # repeating the warning.
        if self.agent_bounce_buffer_enable:
            logger.warning_once(
                "cache_transceiver_config.agent_bounce_buffer_enable is "
                "deprecated and ignored: kv_cache_bounce_size_mb > 0 alone "
                "enables the C++ transfer-agent bounce buffer. Remove the "
                "field; it will be deleted in a future release.",
                key="cache_transceiver_config.agent_bounce_buffer_enable")
        if self.agent_bounce_params:
            if self.kv_cache_bounce_size_mb == 0:
                raise ValueError(
                    "agent_bounce_params tunes the C++ transfer-agent bounce "
                    "buffer, but kv_cache_bounce_size_mb is 0 (bounce "
                    "disabled); set a positive capacity or drop the params.")
            # Lazy: importing tensorrt_llm._torch at module scope is circular.
            from tensorrt_llm._torch.disaggregation.nixl.bounce_knobs import \
                AGENT_BOUNCE_PARAM_KEYS
            unknown = sorted(
                set(self.agent_bounce_params) - AGENT_BOUNCE_PARAM_KEYS)
            if unknown:
                raise ValueError(
                    f"Unknown agent_bounce_params key(s) {unknown}; valid keys "
                    f"are {sorted(AGENT_BOUNCE_PARAM_KEYS)}.")
        return self

    def _resolve_default_backend(self) -> Tuple[Optional[str], Optional[str]]:
        """Effective backend after resolving "DEFAULT" against legacy env vars.

        Returns (effective_backend, env_var) where env_var is the legacy
        environment variable that determined the choice, or None when the
        backend was explicit or no env var was set (NIXL fallback).
        """
        if self.backend != "DEFAULT":
            return self.backend, None
        for env_var, backend in _CACHE_TRANSCEIVER_BACKEND_ENV_VARS:
            if os.getenv(env_var) == "1":
                return backend, env_var
        return "NIXL", None

    def _to_pybind(self):
        # Python-transceiver-only option.
        return _CacheTransceiverConfig(
            backend=_CacheTransceiverBackendType.from_string(self.backend),
            max_tokens_in_buffer=self.max_tokens_in_buffer,
            kv_transfer_timeout_ms=self.kv_transfer_timeout_ms,
            kv_transfer_sender_future_timeout_ms=self.
            kv_transfer_sender_future_timeout_ms,
            kv_transfer_poll_interval_ms=self.kv_transfer_poll_interval_ms)


@dataclass
class _ModelWrapper:
    model: Union[str, Path]

    def __post_init__(self):
        if not self.model:
            raise ValueError("model should be provided.")
        assert isinstance(self.model,
                          (str, Path)), f"Invalid model: {self.model}"

        model_dir = Path(self.model)

        if model_dir.exists() and model_dir.is_dir():
            self.model = model_dir

    @property
    def is_hub_model(self) -> bool:
        return not self.is_local_model

    @property
    def is_local_model(self) -> bool:
        return isinstance(self.model, Path)

    @property
    def model_dir(self) -> Path:
        assert self.is_local_model, f"model_dir is only available for local model, {self.model}."
        return self.model

    @model_dir.setter
    def model_dir(self, model_dir: Union[str, Path]):
        model_dir = Path(model_dir)
        assert model_dir.exists() and model_dir.is_dir(
        ), f"model_dir is not a valid path, {model_dir}"
        self.model = model_dir

    @property
    def model_name(self) -> Union[str, Path]:
        return self.model if isinstance(self.model, str) else None


class DwdpConfig(StrictBaseModel):
    """Configuration for Distributed Weight Data Parallelism (DWDP).

    DWDP accelerates the context (prefill) phase of disaggregated MoE serving
    by combining data parallelism with NVLink-based expert weight sharing.
    Each worker holds a subset of experts locally and asynchronously prefetches
    the remaining experts from peer workers via CUDA VMM + MNNVL fabric
    handles (composite virtual-address layout with zero-copy local mapping and
    P2P remote prefetch slots), enabling fully asynchronous execution
    across ranks without synchronization barriers.

    Currently supported with the CuteDSL MoE backend and NVFP4 quantization
    on MNNVL-connected multi-GPU systems (e.g., GB200).

    Dense DWDP (enable_dense) also shards the replicated dense weights of the
    MoE decoder layers, over the DWDP group or, without expert DWDP
    (enable_experts=False), over the attention-DP or Ulysses context-parallel ranks of one instance.
    """
    enable_experts: bool = Field(
        default=True,
        description=
        "Expert DWDP: each worker of the DWDP group stores a range of the "
        "routed experts and prefetches the others from its peers. Set it to "
        "False, with enable_dense, for dense DWDP alone on one attention-DP "
        "instance (enable_attention_dp with tensor_parallel_size > 1) or one "
        "Ulysses context-parallel instance (context_parallel_size > 1 at "
        "tensor_parallel_size 1), whose dense weights are then sharded over "
        "those ranks; the expert DWDP fields (dwdp_size, num_groups, "
        "num_experts_per_worker, num_prefetch_experts, contention_opt, "
        "num_prefetch_slots) must then keep their defaults.",
        status="prototype")
    enable_dense: bool = Field(
        default=False,
        description=
        "Dense DWDP: row-shard the replicated dense weights of the MoE decoder "
        "layers (attention, shared expert, router and the other dense weights "
        "of the MoE block) over the DWDP group, or without expert DWDP over the "
        "attention-DP or Ulysses context-parallel ranks of the instance, and "
        "gather each layer into small staging slots two layers ahead of its "
        "use, which frees most of them for the KV cache. Only for models whose "
        "decoder provides dense DWDP roots (Kimi-K3), on context servers "
        "(trtllm-serve refuses it on generation servers and warns without "
        "--server_role CONTEXT / TRTLLM_DISAGG_ROLE=context). Every server of "
        "the group must set the same value. Requires eager execution (no CUDA "
        "graphs, torch.compile or prefill CUDA graphs), no sleep or LoRA, no "
        "speculative config except DSpark with context_kv_only=True, locality "
        "domains off, pipeline_parallel_size=1 and FABRIC peer handles.",
        status="prototype")
    copy_mode: Optional[Literal["per_slice", "batched", "gather"]] = Field(
        default=None,
        description=
        "The transfer of every DWDP copy, the expert prefetch and the dense "
        "gathers alike: per_slice (one copy-engine copy per slice), batched "
        "(one batched copy-engine copy per layer) or gather (the SM fabric "
        "gather kernel, which keeps SMs from the compute kernels while it "
        "runs). None keeps the default selection: the expert prefetch uses "
        "per_slice, batched with contention_opt, or gather when the "
        "TRTLLM_DWDP_PREFETCH_GATHER environment variable is set (deprecated: "
        "set copy_mode instead); dense copies follow the expert transfer, and "
        "dense DWDP without expert DWDP uses batched. contention_opt requires "
        "batched or None.",
        status="prototype")
    gather_kernel: Optional[Literal["register", "tma"]] = Field(
        default=None,
        description=
        "The kernel of the SM fabric gather (copy_mode='gather'): register "
        "(16-byte loads through registers) or tma (bulk copies staged in "
        "shared memory, which needs SM90 or newer and enough opt-in shared "
        "memory; without them the gather falls back to register with a "
        "warning). None keeps the TRTLLM_DWDP_GATHER_KERNEL environment "
        "variable (deprecated: set gather_kernel instead), and register when "
        "it is unset. Requires copy_mode='gather'.",
        status="prototype")
    dwdp_size: int = Field(default=1,
                           description="The number of GPUs per DWDP group.")
    num_groups: int = Field(
        default=1,
        description=
        "The number of DWDP groups. Total workers = num_groups * dwdp_size.")
    num_experts_per_worker: NonNegativeInt = Field(
        default=0,
        description=
        "The number of routed experts each worker stores in a strided expert "
        "partition, where worker r stores the experts from "
        "r * num_prefetch_experts. Leave both fields at 0 (the default) for "
        "the balanced partition: every worker stores floor or ceil of "
        "num_experts / dwdp_size contiguous experts, and no expert is stored "
        "twice.")
    num_prefetch_experts: NonNegativeInt = Field(
        default=0,
        description=
        "The stride between the first experts of consecutive workers in a "
        "strided expert partition (not a number of prefetched experts). Equal "
        "to num_experts_per_worker for disjoint ranges, smaller for ranges "
        "that overlap. Leave both fields at 0 for the balanced partition.")
    contention_opt: bool = Field(
        default=False,
        description=
        "Enable limited-contention prefetch optimization. Uses batched "
        "memcpy with round-robin slice ordering across peers and a 2 MiB "
        "slice granularity to reduce NVLink contention.")
    num_prefetch_slots: int = Field(
        default=2,
        ge=2,
        description=
        "The number of expert prefetch buffer slots. Each slot holds the "
        "remote experts of one MoE layer; more slots let the prefetch run "
        "further ahead of the MoE compute, at the cost of device memory that "
        "is then not available to the KV cache.")

    @model_validator(mode="after")
    def _validate_modes(self) -> 'DwdpConfig':
        """Expert DWDP, dense DWDP or both, and settings that fit the choice.

        Without expert DWDP the expert fields keep their defaults;
        contention_opt, which selects batched copies, rules out another
        copy_mode; and gather_kernel needs the gather.
        """
        if not self.enable_experts and not self.enable_dense:
            raise ValueError(
                "DwdpConfig: enable_experts and enable_dense are both False, so "
                "DWDP has nothing to distribute; enable either or remove "
                "dwdp_config.")
        if not self.enable_experts:
            expert_fields = ("dwdp_size", "num_groups",
                             "num_experts_per_worker", "num_prefetch_experts",
                             "contention_opt", "num_prefetch_slots")
            changed = [
                f"{name}={getattr(self, name)!r}" for name in expert_fields
                if getattr(self, name) != type(self).model_fields[name].default
            ]
            if changed:
                raise ValueError(
                    f"DwdpConfig: {', '.join(changed)} configure expert DWDP, "
                    "but enable_experts=False turns it off; leave them at "
                    "their defaults (dense DWDP alone shards over the "
                    "attention-DP ranks of the instance) or set "
                    "enable_experts=True.")
        if self.contention_opt and self.copy_mode not in (None, "batched"):
            raise ValueError(
                "DwdpConfig: contention_opt=True selects batched copies, but "
                f"copy_mode={self.copy_mode!r}; set copy_mode='batched' or "
                "leave contention_opt off.")
        if self.gather_kernel is not None and self.copy_mode != "gather":
            raise ValueError(
                "DwdpConfig: gather_kernel selects the kernel of the SM "
                f"gather, but copy_mode={self.copy_mode!r}; set "
                "copy_mode='gather' or leave gather_kernel unset.")
        return self

    @model_validator(mode="after")
    def _validate_expert_partition(self) -> 'DwdpConfig':
        """Both partition fields 0 (balanced) or both positive (strided).

        Whether a strided pair fits the model's routed experts is checked
        when the model is built, where their count is known.
        """
        size = self.num_experts_per_worker
        stride = self.num_prefetch_experts
        if (size == 0) != (stride == 0):
            raise ValueError(
                f"DwdpConfig: num_experts_per_worker={size} and "
                f"num_prefetch_experts={stride}: set both (a strided expert "
                f"partition) or leave both at 0 (the balanced partition).")
        return self


def _validate_expert_dwdp_launch(args: 'TorchLlmArgs') -> None:
    """The launch rules of expert DWDP (``TorchLlmArgs.validate_dwdp_launch``).

    Every rank of a DWDP group must be a complete, unsharded model replica
    that owns one slice of the experts: a disaggregated context worker with
    tensor parallel size 1, or aggregated serving with attention DP over all
    of it. Pipeline and context parallelism are rejected even under attention
    DP, since pairing ranks that hold different layers as DWDP peers gives
    wrong expert weights rather than an error.
    """
    dwdp_size = args.dwdp_config.dwdp_size
    if dwdp_size <= 1:
        raise ValueError(f"DWDP requires dwdp_size > 1, got {dwdp_size}.")
    if args.pipeline_parallel_size > 1 or args.context_parallel_size > 1:
        raise ValueError(
            "DWDP requires each rank to be a complete model replica, so "
            "pipeline and context parallelism are not supported, but got "
            f"pipeline_parallel_size={args.pipeline_parallel_size}, "
            f"context_parallel_size={args.context_parallel_size}.")
    # Attention DP spans the whole tensor-parallel group (Mapping.dp_size).
    if args.tensor_parallel_size > 1 and not args.enable_attention_dp:
        raise ValueError(
            "DWDP requires each rank to be a complete model replica: use "
            "tensor_parallel_size=1 (disaggregated context worker) or "
            "enable_attention_dp=True (aggregated serving), but got "
            f"tensor_parallel_size={args.tensor_parallel_size} without "
            "attention DP.")
    # The host issues the expert prefetch as the MoE layers run, and the last
    # layers of a pass already prefetch the next pass; a replayed CUDA graph
    # would bind buffer slots the host schedule does not track.
    if args.cuda_graph_config is not None:
        raise ValueError(
            "DWDP does not support CUDA graphs; set cuda_graph_config=None.")


#: The two launch shapes dense DWDP runs in; every mode rejection names both.
_DENSE_DWDP_MODES = (
    "runs either with expert DWDP (dwdp_config.enable_experts=True, "
    "dwdp_size > 1, tensor_parallel_size=1, disable_overlap_scheduler=True) or "
    "without it on an attention-DP instance (dwdp_config.enable_experts=False, "
    "enable_attention_dp=True, tensor_parallel_size > 1) or a Ulysses CP "
    "instance (dwdp_config.enable_experts=False, context_parallel_size > 1, "
    "tensor_parallel_size=1)")


def _validate_dense_dwdp_launch(args: 'TorchLlmArgs') -> None:
    """The launch rules of dense DWDP (``TorchLlmArgs.validate_dwdp_launch``).

    With expert DWDP the dense rows are sharded over the DWDP group, with
    tensor parallel size 1 and the overlap scheduler off, as expert DWDP runs.
    Without it every rank of an attention-DP instance (tensor parallel size
    > 1) or Ulysses CP instance (cp_config.cp_type=ULYSSES, tensor parallel
    size 1) holds the same dense weights, so the rows are sharded over that
    group and the overlap scheduler may stay on. In both modes:

    * no ``cuda_graph_config`` or ``torch_compile_config``, and prefill CUDA
      graphs disabled: the per-layer hooks need eager single-stream execution,
      since they keep host-side slot state and order the copies and the weight
      reads with stream events in every forward;
    * no ``sleep_config``: the moved weights live in the staging slots and the
      row store, outside the memory pools that sleep and wake-up manage;
    * no ``lora_config``, and no ``speculative_config`` except a DSpark drafter
      with ``context_kv_only=True``: other speculative configs read layer
      weights outside the layer's read window, while ``context_kv_only`` folds
      draft projection into target prefill hidden-state capture;
    * ``enable_locality_domains`` off: locality domains make ``Linear`` and
      ``MLA`` keep ``_locality_domain_*`` shard copies of their weights, which
      dense DWDP does not move, so they would stay replicated;
    * pipeline parallel size 1: every rank of the group holds every layer.
    """

    def reject_mode(actual: str) -> NoReturn:
        raise ValueError(
            f"Dense DWDP (dwdp_config.enable_dense) {_DENSE_DWDP_MODES}, but "
            f"this launch has {actual}. Change the launch configuration or set "
            "dwdp_config.enable_dense=False.")

    def reject(requirement: str, actual: str) -> NoReturn:
        raise ValueError(
            f"Dense DWDP (dwdp_config.enable_dense) requires {requirement}, "
            f"but {actual}. Change the launch configuration or set "
            "dwdp_config.enable_dense=False.")

    tp_size = args.tensor_parallel_size
    cp_size = args.context_parallel_size
    if args.dwdp_config.enable_experts:
        if tp_size != 1:
            reject_mode(f"expert DWDP with tensor_parallel_size={tp_size}")
        if not args.disable_overlap_scheduler:
            reject_mode("expert DWDP with disable_overlap_scheduler=False")
    elif cp_size > 1:
        cp_type = (args.cp_config.cp_type
                   if args.cp_config is not None else None)
        if cp_type != CpType.ULYSSES:
            reject("cp_config.cp_type=ULYSSES with context_parallel_size > 1",
                   f"cp_config.cp_type={cp_type}")
        if args.enable_attention_dp:
            reject(
                "enable_attention_dp=False with Ulysses context parallelism "
                "(the dense group is the context-parallel group)",
                "enable_attention_dp=True")
        if tp_size != 1:
            reject("tensor_parallel_size=1 with Ulysses context parallelism",
                   f"tensor_parallel_size={tp_size}")
    elif cp_size != 1:
        reject("context_parallel_size >= 1", f"context_parallel_size={cp_size}")
    else:
        if not args.enable_attention_dp:
            reject_mode("no expert DWDP and enable_attention_dp=False")
        if tp_size <= 1:
            reject_mode(f"no expert DWDP and tensor_parallel_size={tp_size}")
    for name in ("cuda_graph_config", "torch_compile_config"):
        if getattr(args, name) is not None:
            reject(f"{name}=None", f"{name} is set")
    prefill_graphs = args.prefill_cuda_graph_backend
    if prefill_graphs != PrefillCudaGraphBackend.DISABLED:
        reject(
            f"prefill_cuda_graph_backend='{PrefillCudaGraphBackend.DISABLED}'",
            f"prefill_cuda_graph_backend='{prefill_graphs}'")
    for name in ("sleep_config", "lora_config"):
        if getattr(args, name) is not None:
            reject(f"{name}=None", f"{name} is set")
    spec = args.speculative_config
    if spec is not None and not (isinstance(spec, DSparkDecodingConfig)
                                 and spec.context_kv_only):
        reject(
            "speculative_config=None or a DSpark drafter with "
            "context_kv_only=True",
            f"speculative_config is a {type(spec).__name__}" +
            (" with context_kv_only=False" if isinstance(
                spec, DSparkDecodingConfig) else ""))
    if args.enable_locality_domains:
        reject("enable_locality_domains=False", "enable_locality_domains=True")
    if args.pipeline_parallel_size != 1:
        reject("pipeline_parallel_size=1",
               f"pipeline_parallel_size={args.pipeline_parallel_size}")


class BaseLlmArgs(StrictBaseModel):
    """Base class for the LLM arguments. It contains all the common arguments."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    # Internal serving policy, carried with the pickled args to every worker.
    # Deliberately absent from the public LLM configuration/telemetry schema.
    _enable_routing_load: bool = PrivateAttr(default=False)
    _openengine_discovery: dict[str, str | int] | None = PrivateAttr(
        default=None)

    # Explicit arguments
    model: Union[str, Path] = Field(
        description=
        "The path to the model checkpoint or the model name from the Hugging Face Hub."
    )

    tokenizer: Optional[Union[
        str, Path, TokenizerBase, PreTrainedTokenizerBase]] = Field(
            description=
            "The path to the tokenizer checkpoint or the tokenizer name from the Hugging Face Hub.",
            default=None)

    tokenizer_mode: Literal['auto', 'slow'] = Field(
        default='auto',
        description="The mode to initialize the tokenizer.",
        json_schema_extra={"type": "Literal['auto', 'slow']"})

    custom_tokenizer: Optional[str] = Field(
        default=None,
        description="Specify a custom tokenizer implementation. Accepts either: "
        "(1) a built-in alias (e.g., 'deepseek_v32'), or "
        "(2) a Python import path (e.g., 'tensorrt_llm.tokenizer.deepseek_v32.DeepseekV32Tokenizer'). "
        "The tokenizer class must implement 'from_pretrained(path, **kwargs)' and the TokenizerBase interface.",
        status="prototype")

    post_processor_hook: Optional[str] = Field(
        default=None,
        description=
        "Python import path of a user post-processing hook applied after "
        "detokenization and before the per-endpoint response formatter (e.g. "
        "'my_pkg.guardrail.MyPostProcessorHook'). The class must be importable and "
        "picklable, take no constructor arguments, and be callable as "
        "'__call__(chunk) -> verdict' (see tensorrt_llm.llmapi.engine_client.postprocessor_hook). "
        "It runs once per output, per streaming chunk, and may rewrite, "
        "suppress, or terminate the output; it owns its own per-request state.",
        status="prototype")

    skip_tokenizer_init: bool = Field(
        default=False,
        description="Whether to skip the tokenizer initialization.")

    trust_remote_code: bool = Field(
        default=False, description="Whether to trust the remote code.")

    tensor_parallel_size: int = Field(default=1,
                                      description="The tensor parallel size.")

    dtype: str = Field(
        default="auto",
        description="The data type to use for the model. When 'auto' "
        "(default), it is read from the HF config.json ('dtype', or the "
        "deprecated 'torch_dtype'); for composite/VLM configs it falls "
        "back to the nested text_config.dtype. Defaults to bfloat16 if "
        "none is found.",
        telemetry=TelemetryField.categorical("auto", "float16", "bfloat16",
                                             "float32"))

    revision: Optional[str] = Field(
        default=None, description="The revision to use for the model.")

    tokenizer_revision: Optional[str] = Field(
        default=None, description="The revision to use for the tokenizer.")

    # Below are all remaining arguments

    model_kwargs: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional parameters overriding model config defaults. "
        "Precedence: (1) model_kwargs, (2) model config file, (3) model config class defaults. "
        "Unknown keys are ignored",
        status="prototype")

    pipeline_parallel_size: int = Field(
        default=1, description="The pipeline parallel size.")

    context_parallel_size: int = Field(default=1,
                                       description="The context parallel size.")

    gpus_per_node: Optional[int] = Field(
        default=None,
        description="The number of GPUs per node.",
        status="beta",
        validate_default=True)

    moe_cluster_parallel_size: Optional[int] = Field(
        default=None,
        description="The cluster parallel size for MoE model's expert weights.",
        status="deprecated")

    moe_tensor_parallel_size: Optional[int] = Field(
        default=None,
        description="The tensor parallel size for MoE model's expert weights.")

    moe_expert_parallel_size: Optional[int] = Field(
        default=None,
        description="The expert parallel size for MoE model's expert weights.")

    enable_attention_dp: bool = Field(
        default=False,
        description="Enable attention data parallel.",
        status="beta")

    enable_lm_head_tp_in_adp: bool = Field(
        default=False,
        description=
        "Enable LM head TP in attention dp. Under DSpark it also shards the "
        "target verify head over the attention-DP ranks of a node, for greedy "
        "and temperature-only CUDA-graph decode steps of up to 256 rows per "
        "rank.",
        status="prototype")

    pp_partition: Optional[List[int]] = Field(
        default=None,
        description=
        "Pipeline parallel partition, a list of each rank's layer number.",
        status="prototype")

    cp_config: Optional[CpConfig] = Field(
        default=None,
        description="Context parallel config.",
        status="prototype")

    load_format: Literal['auto', 'dummy'] = Field(
        default='auto',
        description="The format to load the model.",
        json_schema_extra={"type": "Literal['auto', 'dummy']"})

    # LoRA arguments
    enable_lora: bool = Field(default=False, description="Enable LoRA.")

    lora_config: Optional[LoraConfig] = Field(
        default=None, description="LoRA configuration for the model.")

    # Several options from ExecutorConfig, expanded here for less hierarchy
    kv_cache_config: KvCacheConfig = Field(default_factory=KvCacheConfig,
                                           description="KV cache config.")

    enable_chunked_prefill: bool = Field(default=False,
                                         description="Enable chunked prefill.")

    guided_decoding_backend: Optional[Literal["xgrammar", "llguidance"]] = Field(
        default=None,
        description=
        "Guided decoding backend. llguidance is supported in PyTorch backend only."
    )

    guided_decoding_rank_split: bool = Field(
        default=False,
        status="prototype",
        description=
        "Split the guided decoding bitmask build across the tensor parallel ranks of one node: each rank fills "
        "its share of the rows and the ranks exchange them through shared host memory, instead of every rank "
        "building all rows. Needs guided_decoding_backend, tensor_parallel_size > 1, one node, no attention data "
        "parallelism, no pipeline or context parallelism, and DSpark speculative decoding. "
        "Useful when the grammars are complex (for example JSON schemas with many properties or bounded strings) "
        "and many guided requests run together, so that building the mask takes longer than the target forward "
        "step. With simple grammars (enum, regular expression, small schemas) or fast targets it brings no "
        "benefit.")

    batched_logits_processor: Optional[object] = Field(
        default=None,
        description="Batched logits processor.",
        json_schema_extra={
            "type": f"Optional[{get_type_repr(BatchedLogitsProcessor)}]"
        })

    iter_stats_max_iterations: Optional[int] = Field(
        default=None,
        ge=-1,
        description=
        "The maximum number of iterations for iter stats. Set to -1 to keep all iteration stats. "
        "Set to 0 to disable iteration stats in the TensorRT executor.",
        status="prototype")

    request_stats_max_iterations: Optional[int] = Field(
        default=None,
        ge=-1,
        description=
        "The maximum number of iterations for request stats. Set to -1 to keep all request stats. "
        "Set to 0 to disable request stats.",
        status="prototype")

    # A handful of options from PretrainedConfig
    peft_cache_config: Optional[PeftCacheConfig] = Field(
        default=None, description="PEFT cache config.", status="prototype")

    scheduler_config: SchedulerConfig = Field(default_factory=SchedulerConfig,
                                              description="Scheduler config.",
                                              status="prototype")

    cache_transceiver_config: Optional[CacheTransceiverConfig] = Field(
        default=None,
        description="Cache transceiver config.",
        status="prototype")

    # Sparse attention config
    sparse_attention_config: Optional[SparseAttentionConfig] = Field(
        default=None,
        description="Sparse attention config.",
        status="prototype")

    # KV cache compression config (separate from sparse attention: changes which
    # KV is stored, not the attention computation).
    kv_cache_compression_config: Optional[KvCacheCompressionConfigType] = Field(
        default=None,
        description="KV-cache compression config; None disables compression.",
        status="prototype")

    # Speculative decoding parameters
    speculative_config: Optional[SpeculativeConfig] = Field(
        default=None, description="Speculative decoding config.")

    max_batch_size: Optional[int] = Field(default=2048,
                                          description="The maximum batch size.")

    # generation constraints
    max_input_len: Optional[int] = Field(
        default=1024, description="The maximum input length.")

    max_seq_len: Optional[int] = Field(
        default=None, description="The maximum sequence length.")

    max_beam_width: Optional[int] = Field(default=1,
                                          description="The maximum beam width.")

    max_num_tokens: Optional[int] = Field(
        default=8192, description="The maximum number of tokens.")

    gather_generation_logits: bool = Field(
        default=False,
        description="Gather generation logits.",
        status="prototype")

    # private fields those are unstable and just for internal use
    num_postprocess_workers: int = Field(
        default=0,
        description=
        "The number of processes used for postprocessing the generated tokens, including detokenization.",
        status="prototype")

    postprocess_tokenizer_dir: Optional[str] = Field(
        default=None,
        description="The path to the tokenizer directory for postprocessing.",
        status="prototype")

    num_serve_frontends: int = Field(
        default=1,
        ge=1,
        # = executor.utils.MAX_NUM_FRONTENDS (cannot be imported here);
        # test_multi_frontend_routing pins the two together.
        le=64,
        description=
        "The number of HTTP or OpenEngine frontend processes serving one executor. Used by "
        "trtllm-serve: values > 1 run additional attached frontend processes "
        "that share the serving port via SO_REUSEPORT (classic IPC executor "
        "path only).",
        status="prototype")

    serve_frontend_affinity_port_stride: Optional[PositiveInt] = Field(
        default=None,
        description=
        "With num_serve_frontends=K > 1: frontend i (0 is the launcher) also "
        "listens on its own port, port + stride * (i + 1), so a client can "
        "send every turn of a conversation to the same frontend process. A "
        "disaggregated server does so for context requests that carry a "
        "conversation id when its context_servers section sets the same "
        "num_serve_frontends and serve_frontend_affinity_port_stride.",
        status="prototype")

    serve_graceful_shutdown_timeout_s: Optional[PositiveInt] = Field(
        default=None,
        description=
        "Used by trtllm-serve: how many seconds the OpenAI HTTP server of an "
        "LLM, embedding or multimodal-encoder server waits after a shutdown "
        "signal for request handlers that are still running (uvicorn's "
        "timeout_graceful_shutdown), in every frontend process. Handlers "
        "still running then are cancelled and the server shuts down as "
        "usual, so a handler waiting for a final response that never comes "
        "cannot hold the shutdown up. None waits for every handler.",
        status="prototype")

    reasoning_parser: Optional[str] = Field(
        default=None,
        description="The parser to separate reasoning content from output.",
        status="prototype",
        # Plugins can register arbitrary names. Only report explicitly reviewed keys.
        telemetry=TelemetryField.categorical(
            'auto', 'deepseek-r1', 'poolside_v1', 'laguna', 'qwen3', 'qwen3_5',
            'minimax_m2', 'minimax_m2_append_think', 'nano-v3', 'gemma4',
            'kimi_k2', 'kimi_k25', 'k-exaone', 'beam_harmony_text',
            'deepseek_v4', 'deepseek_v41', 'glm', 'glm45', 'glm47',
            'glm_moe_dsa', 'inkling', 'kimi_k3', 'kimi_k31', 'minimax_m3',
            'mistral_large_4', 'musespark', 'nemotron-v3', 'qwen4', 'ergo'))

    # TODO[Superjomn]: To deprecate this config.
    decoding_config: Optional[object] = Field(
        default=None,
        description="The decoding config.",
        json_schema_extra={
            "type": "Optional[tensorrt_llm.llmapi.llm_args.DecodingConfig]"
        },
        status="deprecated",
        deprecated="Use speculative_config instead.",
    )

    mpi_session: Optional[object] = Field(
        default=None,
        description="The optional MPI session to use for this LLM instance.",
        json_schema_extra={"type": "Optional[MpiSession]"},
        exclude=True,
        alias="_mpi_session")

    otlp_traces_endpoint: Optional[str] = Field(
        default=None,
        description="Target URL to which OpenTelemetry traces will be sent.",
        alias="otlp_traces_endpoint",
        status="prototype")

    backend: Optional[str] = Field(
        default=None,
        description="The backend to use for this LLM instance.",
        exclude_json_schema=True,  # hide from API references
        validate_default=True,
        status="deprecated",
        telemetry=TelemetryField.categorical('pytorch'))

    return_perf_metrics: bool = Field(
        default=False,
        description=
        "Allow serving responses to include per-request performance metrics when "
        "the request sets X-TRTLLM-return-metrics: 1.",
        status="prototype")

    per_request_spec_decode_stats: bool = Field(
        default=False,
        description=
        "Include per-request speculative-decoding acceptance statistics on each "
        "response choice. Server-side opt-in only: unlike return_perf_metrics "
        "this needs no per-request header, so benchmarking clients that "
        "discover the payload by shape do not have to know they are talking to "
        "TensorRT-LLM. Deliberately independent of return_perf_metrics, which "
        "also mounts the Prometheus endpoint. PyTorch backend only.",
        status="prototype")

    perf_metrics_output_dir: Optional[str] = Field(
        default=None,
        description="Directory for per-process performance metrics JSONL "
        "files. Setting this enables collection even when "
        "return_perf_metrics is false.",
        status="prototype",
        telemetry=False)

    perf_metrics_max_requests: NonNegativeInt = Field(
        default=0,
        description=
        "Deprecated compatibility field. Completed per-request metrics are no "
        "longer retained in memory.",
        status="deprecated")

    prometheus_metrics_config: Optional[PrometheusMetricsConfig] = Field(
        default=None,
        description="Configuration for Prometheus metrics collection, including "
        "custom histogram bucket boundaries.",
        status="prototype")

    enable_energy_metrics: bool = Field(
        default=False,
        description=
        "Enable GPU energy monitoring via NVML. When enabled, the server exposes an /energy_metrics endpoint that reports cumulative GPU energy consumption in joules.",
        status="prototype")

    orchestrator_type: Optional[Literal["rpc", "ray"]] = Field(
        default=None,
        description=
        "The orchestrator type to use. Defaults to None, which uses MPI.",
        status="prototype",
    )

    env_overrides: Optional[Dict[str, str]] = Field(
        default=None,
        description=
        "[EXPERIMENTAL] Environment variable overrides. NOTE: import-time-cached env vars in the code won't update unless the code fetches them from os.environ on demand.",
        status="prototype")

    telemetry_config: TelemetryConfig = Field(
        default_factory=TelemetryConfig,
        description="Telemetry configuration (opt-out, usage context).",
        status="prototype")

    @field_validator('env_overrides',
                     mode='before',
                     json_schema_input_type=Optional[Dict[str, Any]])
    @classmethod
    def coerce_env_overrides_to_str(cls, v):
        """Coerce env_overrides values to strings for os.environ compatibility."""
        if v is None:
            return v
        return {str(k): str(val) for k, val in v.items()}

    _parallel_config: Optional[_ParallelConfig] = PrivateAttr(default=None)

    @property
    def parallel_config(self) -> _ParallelConfig:
        return self._parallel_config

    @property
    def speculative_model(self) -> Optional[Union[str, Path]]:
        return self.speculative_config.speculative_model if self.speculative_config is not None else None

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]):
        with open(yaml_path, "r") as f:
            config_dict = yaml.safe_load(f)
        if config_dict is None:
            config_dict = {}
        elif not isinstance(config_dict, dict):
            raise ConfigInputError("Configuration file root must be a mapping.")
        return cls(**config_dict)

    @field_validator("gpus_per_node", mode='before')
    @classmethod
    def validate_gpus_per_node(cls, v, info):
        if os.getenv("RAY_LOCAL_WORLD_SIZE") is not None:
            return info.data.get("tensor_parallel_size")
        if v is None:
            logger.warning(
                f"Using default gpus_per_node: {torch.cuda.device_count()}")
            v = torch.cuda.device_count()
        return v

    @model_validator(mode="after")
    def normalize_optional_fields_to_defaults(self):
        """Normalize certain fields to their declared default values in case a user explicitly sets them to None.

        This is necessary because downstream code expects these fields to be non-None.
        At the same time, we still need to accept None as a valid value to avoid a breaking change.
        """
        for field_name in (
                "max_batch_size",
                "max_input_len",
                "max_beam_width",
                "max_num_tokens",
        ):
            if getattr(self, field_name) is None:
                field_info = self.__class__.model_fields.get(field_name)
                if field_info is not None and field_info.default is not None:
                    setattr(self, field_name, field_info.default)
        return self

    @model_validator(mode="after")
    def validate_parallel_config(self):
        if self.moe_cluster_parallel_size is None:
            self.moe_cluster_parallel_size = -1

        if self.moe_tensor_parallel_size is None:
            self.moe_tensor_parallel_size = -1

        if self.moe_expert_parallel_size is None:
            self.moe_expert_parallel_size = -1

        self._parallel_config = _ParallelConfig(
            tp_size=self.tensor_parallel_size,
            pp_size=self.pipeline_parallel_size,
            cp_size=self.context_parallel_size,
            gpus_per_node=self.gpus_per_node,
            moe_cluster_size=self.moe_cluster_parallel_size,
            moe_tp_size=self.moe_tensor_parallel_size,
            moe_ep_size=self.moe_expert_parallel_size,
            enable_attention_dp=self.enable_attention_dp,
            enable_lm_head_tp_in_adp=self.enable_lm_head_tp_in_adp,
            pp_partition=self.pp_partition,
            cp_config=self.cp_config)
        return self

    @model_validator(mode="after")
    def validate_and_init_tokenizer(self):
        """Initialize tokenizer based on configuration."""
        if self.skip_tokenizer_init:
            # The post-processing hook is a text-based guardrail
            # and needs detokenized text to inspect; without a tokenizer it could
            # never run, so reject the combination rather than silently disabling
            # the guardrail (mirrors the harmony fail-fast in OpenAIServer).
            if self.post_processor_hook is not None:
                raise ValueError(
                    "post_processor_hook is not supported together with "
                    "skip_tokenizer_init: the post-processing hook operates on "
                    "detokenized text, which is unavailable when the tokenizer "
                    "is skipped.")
            self.tokenizer = None
        elif self.custom_tokenizer:
            # IPC workers receive the tokenizer object that was already loaded
            # in the parent LLM process. Reuse TRT-LLM tokenizer wrappers as-is.
            if isinstance(self.tokenizer, TokenizerBase):
                return self
            # A raw HF tokenizer object would bypass the requested custom
            # wrapper, so keep rejecting that combination.
            if isinstance(self.tokenizer, PreTrainedTokenizerBase):
                raise ValueError(
                    "Cannot use custom_tokenizer when tokenizer is already a tokenizer object. "
                    "Please specify a tokenizer path or leave it as None to load from model path."
                )

            # Use tokenizer path if specified, otherwise use model path.
            load_path = self.tokenizer if self.tokenizer else self.model
            # The one loader for aliases and import paths; it raises
            # ValueError("Failed to load custom tokenizer ...") on failure.
            self.tokenizer = load_custom_tokenizer(
                self.custom_tokenizer,
                load_path,
                trust_remote_code=self.trust_remote_code,
                use_fast=self.tokenizer_mode != 'slow')
        else:
            self.tokenizer = tokenizer_factory(
                self.tokenizer,
                trust_remote_code=self.trust_remote_code,
                use_fast=self.tokenizer_mode != 'slow')
        return self

    @model_validator(mode="after")
    def validate_runtime_args(self):
        if self.max_batch_size is not None and self.max_num_tokens is not None:
            if self.max_batch_size > self.max_num_tokens:
                logger.warning(
                    f"max_batch_size [{self.max_batch_size}] should be less than or equal to max_num_tokens [{self.max_num_tokens}]"
                )
        return self

    @model_validator(mode="after")
    def validate_lora_config_consistency(self):
        if self.lora_config:
            if len(self.lora_config.lora_dir) == 0:
                # TODO [TRTLLM-5173]
                logger.warning(
                    "lora_dir is empty, so custom embedding or lm head will not be applied."
                )

        if (self.enable_lora and self.lora_config is not None
                and self.backend == 'pytorch'):
            logger.warning(
                f"enable_lora is ignored when lora_config is provided for {self.backend} backend."
            )

        if self.lora_config is not None:
            if len(self.lora_config.lora_dir) == 0 and len(
                    self.lora_config.lora_target_modules) == 0:
                logger.warning(
                    "Both lora_dir and lora_target_modules are empty, so all LoRA modules will be expected. "
                    "This will lead to serious memory consumption. Please provide either lora_dir or lora_target_modules if this behavior is not what you expect."
                )
                default_trtllm_modules_to_hf_modules = get_default_trtllm_modules_to_hf_modules(
                )
                self.lora_config.lora_target_modules = list(
                    default_trtllm_modules_to_hf_modules.keys())

        if self.lora_config is not None and self.backend == 'pytorch':
            if self.lora_config.cuda_graph_specialize_lora and self.enable_attention_dp:
                raise ValueError(
                    "LoRA CUDA graph specialization cannot be used when attention DP is enabled."
                )

        return self

    @model_validator(mode="after")
    def validate_peft_cache_config(self):
        if self.peft_cache_config is not None and self.peft_cache_config.lora_prefetch_dir is not None:
            raise ValueError(
                f"lora_prefetch_dir was set to '{self.peft_cache_config.lora_prefetch_dir}' "
                "while LoRA prefetch is not supported")
        return self

    def get_runtime_sizes(self, ) -> Tuple[int, int, int, int]:
        return (
            self.max_beam_width,
            self.max_num_tokens,
            self.max_seq_len,
            self.max_batch_size,
        )


class CheckpointIOPolicy(StrEnum):
    """Strategy for reading checkpoint weights and transferring them to GPU."""

    AUTO = "auto"
    NATIVE = "native"
    RANK_STRIPED_READ_AHEAD = "rank_striped_read_ahead"
    MODEL_STREAMER = "model_streamer"


class LoadFormat(Enum):
    AUTO = 0
    # Initialize all weights randomly.
    DUMMY = 1
    # Only load the multimodal(vision) encoder weights
    VISION_ONLY = 2
    # Load weights through GPU Memory Service.
    GMS = 3


class ModelExpressConfig(StrictBaseModel):
    """Prototype configuration for ModelExpress (MX) weight transfer."""

    server_url: Optional[str] = Field(
        default=None,
        description="URL of the MX (ModelExpress) server for P2P weight "
        "transfer. When set together with checkpoint_format='MX', enables "
        "GPU-to-GPU weight transfer from a running source instance, bypassing "
        "disk I/O. When the server is unreachable, loading falls back to the "
        "standard HuggingFace checkpoint path.",
        status="prototype",
    )

    server_query_timeout_s: Optional[NonNegativeInt] = Field(
        default=None,
        description="Deprecated and ignored. ModelExpress performs one source "
        "discovery query and falls back to native checkpoint loading when no "
        "compatible source is immediately available.",
        status="deprecated",
        deprecated=True)

    preshard_strategy: str = Field(
        default="per_module",
        description="How to inform TRT-LLM that MX-delivered weights are already "
        "TP-sharded for the local rank. Only 'per_module' is supported in "
        "this MX-only PR; 'global' requires LoadFormat.PRESHARDED.",
        status="prototype",
        telemetry=TelemetryField.categorical('per_module'))

    @model_validator(mode="after")
    def validate_preshard_strategy(self) -> 'ModelExpressConfig':
        if self.preshard_strategy not in ("per_module", "global"):
            raise ValueError(
                f"mx_config.preshard_strategy must be 'per_module' or 'global', "
                f"got '{self.preshard_strategy}'.")
        if self.preshard_strategy == "global":
            raise ValueError(
                "mx_config.preshard_strategy='global' requires "
                "LoadFormat.PRESHARDED, which is not yet available in "
                "TRT-LLM main. Use preshard_strategy='per_module' instead.")
        return self


class GmsConfig(StrictBaseModel):
    """Prototype configuration for GPU Memory Service (GMS) weight sharing.

    Composes orthogonally with ``checkpoint_format`` on ``TorchLlmArgs``:
    GMS controls *where* weights live (a node-shared GPU memory pool
    so multiple TRT-LLM instances zero-copy share the same bytes),
    while ``checkpoint_format`` controls *how* they get there (HF disk,
    MX P2P, etc.). Effective only when ``TorchLlmArgs.load_format ==
    LoadFormat.GMS``; setting any non-default field here without that
    load_format triggers a warning via :meth:`TorchLlmArgs.validate_gms_config`.

    Two roles are decided at connect time by the GMS daemon, not by
    config:

    - **RW (writer)**: the first instance loads weights into the pool
      via the normal checkpoint-loader pipeline, then commits them.
    - **RO (reader)**: subsequent instances zero-copy materialize the
      already-committed layout — no disk I/O, no per-instance copies.

    See :class:`tensorrt_llm._torch.memory.gpu_memory_backend.GMSBackend`
    for the integration adapter and the ``LoadFormat.GMS`` branch in
    ``ModelLoader.load`` for orchestration.
    """

    socket_path: Optional[str] = Field(
        default=None,
        description="Unix domain socket path of the GPU Memory Service. "
        "When unset, the GMS library resolves its default per-device path.",
        status="prototype",
    )

    mode: Literal["auto", "rw", "ro"] = Field(
        default="auto",
        description="GMS operating mode: 'auto' requests RW or RO, 'rw' "
        "requires writer mode, and 'ro' requires read-only mode.",
        status="prototype")

    tag: str = Field(
        default="weights",
        description="Tag identifying the model weight set in the GMS memory "
        "pool. Defaults to 'weights' to match the GMS library convention. "
        "The tag must uniquely identify a compatible model/parallelism "
        "layout for a given GMS daemon; reusing a tag for different weights "
        "can make RO readers attach to the wrong pool.",
        status="prototype",
    )

    @model_validator(mode="after")
    def validate_gms_config(self) -> 'GmsConfig':
        """Enforce non-empty :attr:`tag`.

        :attr:`mode` is enforced by its ``Literal`` type annotation —
        Pydantic rejects out-of-set values at field validation, before
        this validator runs, so the JSON schema/docs are self-describing
        (enum) without a duplicated whitelist here.  This validator only
        enforces the non-empty / non-whitespace contract on :attr:`tag`,
        which the type system can't express.

        Raises:
            ValueError: If ``tag`` is empty / whitespace-only.

        Returns:
            ``self`` (Pydantic ``model_validator`` contract).
        """
        if not self.tag or not self.tag.strip():
            raise ValueError(
                f"gms_config.tag must be a non-empty string, got {self.tag!r}.")
        return self


class PrefillCudaGraphBackend(StrEnum):
    """CUDA graph implementation used for prefill requests."""

    DISABLED = "disabled"
    PIECEWISE = "piecewise"
    BREAKABLE = "breakable"


_DEFAULT_PREFILL_CAPTURE_NUM_TOKENS = [2**i for i in range(8)
                                       ] + [i for i in range(256, 3073, 256)]
_PER_LAYER_DYNAMIC_EPLB_PREFILL_CAPTURE_TOKENS = 8192


class EngramFabricConfig(StrictBaseModel):
    """Share DeepSeek-V4.1 host Engram tables across one NVLink domain."""

    role: Optional[Literal["gen_export", "ctx_import"]] = Field(
        default=None,
        description=
        "Infer the direction from the server role. Set it explicitly outside serving."
    )
    # Require literal, nonempty components other than "." and "..".
    directory: str = Field(
        pattern=r"^(?:/(?:\.{0,2}[^./$\x00]|\.\.\.)[^/$\x00]*)+/?$",
        description=
        "Absolute path to a private shared directory for this launch.")
    num_export_shards: Optional[int] = Field(
        default=None,
        strict=True,
        ge=1,
        description=
        "Generation shard count. Context workers use their Engram exchange size."
    )
    discovery_timeout_s: float = Field(
        default=60.0,
        strict=True,
        ge=0,
        le=3600,
        allow_inf_nan=False,
        description=
        "Maximum polling time per context table in seconds. Zero checks once.")

    def for_server(self, server_role: Optional[str]) -> "EngramFabricConfig":
        """Resolve the role without changing a shared configuration."""
        if server_role is None:
            if self.role is None:
                raise ValueError(
                    "Set engram_config.fabric_sharing.role outside disaggregated serving"
                )
            return self
        expected = "gen_export" if server_role == "generation" else "ctx_import"
        if self.role is not None and self.role != expected:
            raise ValueError(
                f"engram_config.fabric_sharing.role={self.role} conflicts with --server_role {server_role}"
            )
        return self if self.role else self.model_copy(update={"role": expected})

    def shard_count(self, exchange_size: int) -> int:
        """Check the layout before allocating the table."""
        count = self.num_export_shards
        if self.role == "ctx_import":
            if count is not None and count != exchange_size:
                raise ValueError(
                    f"num_export_shards={count} must match context Engram exchange size {exchange_size}"
                )
            return exchange_size
        if self.role != "gen_export" or count is None or exchange_size % count:
            raise ValueError(
                f"Set num_export_shards to a divisor of generation Engram exchange size {exchange_size}"
            )
        return count


class EngramRuntimeConfig(StrictBaseModel):
    """Runtime settings for the Engram module."""

    fabric_sharing: Optional[EngramFabricConfig] = Field(
        default=None,
        description="Share host Engram tables over MNNVL. Disabled by default.")


class TorchCompileConfig(StrictBaseModel):
    """Configuration for torch.compile."""
    enable_fullgraph: bool = Field(
        default=True,
        description="Enable full graph compilation in torch.compile.")

    compile_only_piecewise_graphs: bool = Field(
        default=False,
        description="Compile only forwards eligible for piecewise prefill "
        "CUDA graphs, while generation-only forwards, prefill graph misses, "
        "and auxiliary kernel warmup forwards remain eager. Enabling this "
        "will speed up startup, but might lead to degraded performance or "
        "inconsistent output in specific configurations.",
        status="prototype")

    enable_inductor: bool = Field(
        default=False, description="Enable inductor backend in torch.compile.")

    enable_piecewise_cuda_graph: bool = Field(
        default=False,
        description="Deprecated. Use prefill_cuda_graph_backend='piecewise' "
        "instead.")

    capture_num_tokens: Optional[List[PositiveInt]] = Field(
        default=None,
        description="Deprecated. Use prefill_capture_num_tokens instead.")

    @field_validator('capture_num_tokens')
    @classmethod
    def validate_capture_num_tokens(cls, v):
        if v is None:
            return v
        return sorted(set(v), reverse=True)

    enable_userbuffers: bool = Field(
        default=True,
        description=
        "When torch compile is enabled, userbuffers is enabled by default.")

    max_num_streams: PositiveInt = Field(
        default=3,
        description=
        "The maximum number of CUDA streams to use for torch.compile.")


def _check_removed_sampler_type(value: Any) -> None:
    """Validate a value passed to the removed ``sampler_type`` argument.

    ``auto`` and ``TorchSampler`` always resolved to TorchSampler, so dropping
    the argument honors them. ``TRTLLMSampler`` cannot be honored: callers
    asking for it tune the rest of their configuration to its conventions, so
    substituting TorchSampler would silently run a mismatched configuration.
    """
    if value in ("auto", "TorchSampler"):
        logger.warning(
            f"'sampler_type' was removed (got {value!r}) and is ignored; "
            "TorchSampler is the only sampler. Remove the argument to silence "
            "this warning.")
        return
    raise ValueError(
        f"'sampler_type' was removed and {value!r} is no longer available; "
        "TorchSampler is the only sampler. Drop the argument, and make sure "
        "the surrounding configuration targets TorchSampler -- notably "
        "`logprobs=0` for the sampled token's logprob and a real `end_id`, "
        "which differ from the TRTLLMSampler conventions.")


# Arguments removed from `TorchLlmArgs` but still accepted on input, so that
# integrations pinned to an older TRT-LLM keep constructing. Declaring one here
# is enough: the pre-pydantic kwarg gates in `llm.py` consult
# `TORCH_LLMARGS_REMOVED_ARGS`, and `_drop_removed_args` runs the check below.
_TORCH_LLMARGS_REMOVED_ARG_CHECKS: Dict[str, Callable[[Any], None]] = {
    "sampler_type": _check_removed_sampler_type,
}

TORCH_LLMARGS_REMOVED_ARGS = frozenset(_TORCH_LLMARGS_REMOVED_ARG_CHECKS)


def generation_prompt_readers(
        args: 'TorchLlmArgs',
        *,
        allow_context_parallelism: bool = False) -> list[str]:
    """List engine features that need full prompt IDs during generation.

    Only the Helix broadcaster can reconstruct positions for a split prompt.
    """
    spec = args.speculative_config
    transceiver = args.cache_transceiver_config
    full_prompt_readers = {
        "KV cache block reuse":
        args.kv_cache_config.enable_block_reuse,
        "KV cache events":
        args.kv_cache_config.event_buffer_max_size > 0,
        "a KV cache connector":
        args.kv_connector_config is not None,
        "routed-expert capture":
        args.enable_return_routed_experts,
        "context parallelism":
        not allow_context_parallelism and args.context_parallel_size > 1,
        # AUTO resolves to the SA drafter when the executor is created.
        "the SA / NGram / AUTO drafters":
        isinstance(spec, (SADecodingConfig, NGramDecodingConfig,
                          SaveHiddenStatesDecodingConfig, AutoDecodingConfig))
        or getattr(spec, "sa_config", None) is not None,
        # V1 can replay a paused request's prefill from its prompt ids.
        "KV cache manager V1":
        args.kv_cache_config.use_kv_cache_manager_v2 is False,
        # The C++ transceiver keys KV transfers on the prompt ids.
        "a cache transceiver runtime other than PYTHON":
        transceiver is not None and transceiver.backend is not None
        and transceiver.transceiver_runtime != "PYTHON",
    }
    return [name for name, on in full_prompt_readers.items() if on]


class ExecutorRuntimeConfig(StrictBaseModel):
    """Configure executor I/O scheduling and streaming response delivery."""

    stagger_stream_interval: bool = Field(
        default=False,
        description="Spread periodic stream responses across decoding iterations "
        "by request ID. Keep the first content and final emission rules.")
    stage_responses: bool = Field(
        default=False,
        description=
        "With overlap and pipeline parallel size 1, publish responses "
        "at the next GPU wait without changing request intake. This can add "
        "one iteration. Early first tokens bypass staging.")
    rank0_io_gate_ms: int = Field(
        default=0,
        ge=0,
        le=30,
        description="Maximum delay in milliseconds for rank-zero MPI worker I/O "
        "during a forward or sampling launch. Requires overlap and pipeline "
        "parallel size 1. Zero disables the gate. A positive value replaces "
        "the intake wait of enable_client_io_during_gpu_wait but preserves "
        "its response staging.")
    packed_postproc: bool = Field(
        default=False,
        description="Forward packed stream updates from attention DP peers to "
        "MPI worker-side IPC postprocessing workers. Requires the engine "
        "protocol mode to be off and num_postprocess_workers above zero.")


class TorchLlmArgs(BaseLlmArgs):
    # PyTorch backend specific configurations
    generation_config: Literal["auto", "trtllm"] = Field(
        default="trtllm",
        description=
        "Controls whether sampling defaults are loaded from the model's "
        "generation_config.json. 'auto' applies supported values when the "
        "request does not specify them; 'trtllm' preserves TRT-LLM defaults. "
        "Precedence is request values, generation_config.json values, then "
        "TRT-LLM defaults.",
        status="prototype",
        json_schema_extra={"type": "Literal['auto', 'trtllm']"})

    garbage_collection_gen0_threshold: int = Field(
        default=20000,
        description=
        "Threshold for Python garbage collection of generation 0 objects. "
        "Lower values trigger more frequent garbage collection.",
        status="beta")

    cuda_graph_config: Optional[CudaGraphConfigType] = Field(
        default_factory=CudaGraphConfig,
        description="CUDA graph config. If true, use CUDA graphs for decoding. \
        CUDA graphs are only created for the batch sizes in cuda_graph_config.batch_sizes, \
        and are enabled for batches that consist of decoding requests *only* \
        (the reason is that it's hard to capture a single graph with prefill requests \
        since the input shapes are a function of the sequence lengths).\
         Note that each CUDA graph can use up to 200 MB of extra memory.",
        status="beta")

    encoder_cuda_graph_config: Optional[EncodeCudaGraphConfig] = Field(
        default=None,
        description=(
            "CUDA graph configuration for the encoder forward pass of an "
            "encoder-decoder model. Use `cuda_graph_config` for the decoder "
            "and this field for the encoder. Encoder CUDA graphs require "
            "`encoder_max_batch_size` to be set."),
        status="prototype")

    enable_encoder_decoder_mixed_cuda_graph: bool = Field(
        default=True,
        description=(
            "Enable the mixed-batch CUDA graph performance optimization for "
            "encoder-decoder models. The graph handles decoder iterations "
            "containing both context and generation requests. It is enabled "
            "by default when both `cuda_graph_config` and "
            "`encoder_cuda_graph_config` produce usable graph shapes."),
        status="prototype")

    @field_validator('cuda_graph_config',
                     mode='before',
                     json_schema_input_type=Optional[CudaGraphConfigInput])
    @classmethod
    def infer_cuda_graph_config_mode(cls, v):
        if isinstance(v, dict) and "mode" not in v:
            encoder_keys = {
                "num_tokens", "max_num_token", "seq_lens", "max_seq_len"
            }
            v = dict(v)
            v["mode"] = "encode" if any(k in v and v[k] not in (None, 0)
                                        for k in encoder_keys) else "decode"
        return v

    multimodal_config: MultimodalConfig = Field(
        default_factory=MultimodalConfig,
        description="Multimodal model configuration.",
        status="prototype")

    @field_validator('multimodal_config',
                     mode='before',
                     json_schema_input_type=Optional[MultimodalConfig])
    @classmethod
    def init_multimodal_config(cls, v):
        # The field is non-Optional, but callers (e.g. the multimodal
        # quickstart) pass None to mean "unset". Coerce None back to the
        # default so it does not fail type validation.
        if v is None:
            return MultimodalConfig()
        return v

    attention_dp_config: Optional[AttentionDpConfig] = Field(
        default=None,
        description="Optimized load-balancing for the DP Attention scheduler.",
        status="beta")

    disable_overlap_scheduler: bool = Field(
        default=False,
        description="Disable the overlap scheduler.",
        status="beta")

    enable_return_routed_experts: bool = Field(
        default=False,
        description=
        "Router Replay (R3): capture per-token pre-EPLB logical top-k MoE expert "
        "ids so they can be returned on outputs (per request via "
        "SamplingParams.return_routed_experts), for train/inference routing "
        "alignment in MoE reinforcement learning. Zero overhead when disabled. "
        "Separated-routing MoE backends only.",
        status="beta")

    watermark_config: Optional[WatermarkConfig] = Field(
        default=None,
        description=
        "Enables statistical text watermarking of generated tokens (Gumbel-max). "
        "Requests may opt out with SamplingParams.watermarking=False unless "
        "allow_request_opt_out is False. Greedy and beam-search requests cannot "
        "carry a watermark and are generated normally. The key is a secret and "
        "must match at detection time (see tensorrt_llm.watermark).",
        status="prototype")

    lm_head_output_dtype: Literal["auto", "float32"] = Field(
        default="auto",
        description=
        "Output dtype written by the LM head GEMM. 'auto' uses the model "
        "dtype before logits are upcast to float32. 'float32' writes the "
        "float32 accumulator directly, avoiding intermediate bf16/fp16 "
        "rounding of logits before logprob computation. Weights and inputs "
        "remain in the model dtype. Only supported for unquantized LM heads "
        "of decoder-only models.",
        status="prototype",
        json_schema_extra={"type": "Literal['auto', 'float32']"})

    moe_config: MoeConfig = Field(default_factory=MoeConfig,
                                  description="MoE config.",
                                  status="beta")

    nvfp4_gemm_config: Nvfp4GemmConfig = Field(
        default_factory=Nvfp4GemmConfig,
        description="NVFP4 GEMM backend config.",
        status="beta")

    dwdp_config: Optional[DwdpConfig] = Field(
        default=None,
        description="DWDP (Distributed Weight Data Parallelism) config.",
        status="prototype")

    encoder_max_batch_size: Optional[int] = Field(
        default=None,
        description=
        ("Maximum number of top-level encoder inputs processed in one "
         "iteration. For encoder-decoder models, each encoder request counts "
         "as one input, and encoder requests beyond it wait for later "
         "iterations. For multimodal models, each atomic image, video, or "
         "other encoder item counts as one input, even if it expands into "
         "multiple internal attention sequences. For encoder-decoder models, "
         "it also limits encoder CUDA graph batch sizes. Falls back to "
         "`max_batch_size` when unset."),
        status="prototype")

    encoder_max_num_tokens: Optional[int] = Field(
        default=None,
        description=
        ("Maximum number of encoder tokens. For encoder-decoder models, this "
         "limits the total encoder tokens of the requests encoded in one "
         "iteration: encoder requests beyond it wait for later iterations, "
         "and a request whose encoder tokens alone exceed it is rejected. It "
         "also limits encoder CUDA graph total-token buckets. For multimodal "
         "models, it limits encoder attention tokens scheduled in one "
         "iteration and is shared across all encoded modalities. It falls "
         "back to `max_num_tokens` when unset. Because an atomic multimodal "
         "item cannot be split, the effective budget is raised to the "
         "model's largest atomic item when necessary."),
        status="prototype")

    @model_validator(mode="before")
    @classmethod
    def _drop_removed_args(cls, data: Any) -> Any:
        """Drop removed arguments; their checks reject unserviceable values."""
        if not isinstance(data, dict):
            return data
        removed = TORCH_LLMARGS_REMOVED_ARGS.intersection(data)
        if not removed:
            return data
        data = dict(data)
        for key in sorted(removed):
            _TORCH_LLMARGS_REMOVED_ARG_CHECKS[key](data.pop(key))
        return data

    @field_validator("encoder_max_batch_size", "encoder_max_num_tokens")
    @classmethod
    def validate_encoder_runtime_sizes(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v <= 0:
            raise ValueError("must be a positive integer when set")
        return v

    @model_validator(mode="after")
    def validate_encoder_cuda_graph_config(self) -> 'TorchLlmArgs':
        if self.encoder_cuda_graph_config is None:
            return self
        if self.encode_only:
            raise ValueError(
                "Use cuda_graph_config=EncodeCudaGraphConfig(...) when "
                "encode_only=True; encoder_cuda_graph_config is for "
                "encoder-decoder models.")
        if self.encoder_max_batch_size is None:
            raise ValueError(
                "encoder_cuda_graph_config requires encoder_max_batch_size.")
        # `num_tokens` / `seq_lens` are checked by the model engine rather than
        # here: an encoder whose input is a fixed-shape per-request feature
        # tensor derives both from the model, and only the engine knows which
        # kind of encoder the model has. It still raises for the token encoders
        # that require them.
        return self

    @model_validator(mode="after")
    def validate_watermark_config(self) -> 'TorchLlmArgs':
        spec = self.speculative_config
        if (self.watermark_config is not None and spec is not None
                and spec.spec_dec_mode.is_dspark()):
            raise ValueError(
                "watermark_config is not supported with DSpark speculative "
                "decoding: its ragged verification windows cannot be "
                "watermarked. Use another speculation mode or drop "
                "watermark_config.")
        if (self.watermark_config is not None and spec is not None and getattr(
                spec, "rejection_sample_method", "standard") == "block"):
            raise ValueError(
                "watermark_config is not supported with "
                "rejection_sample_method='block': the watermark redraws the "
                "token after the accepted drafts from the token-level "
                "rejection residual, which block verification does not use.")
        return self

    attn_backend: str = Field(
        default='TRTLLM',
        description="Attention backend to use.",
        status="beta",
        # Recognized values mirror get_attention_backend dispatch in
        # tensorrt_llm/_torch/attention/backends/utils.py.
        telemetry=TelemetryField.categorical("VANILLA", "TRTLLM", "FLASHINFER"))

    enable_mla_skip_correction: bool = Field(
        default=False,
        description=
        ("Enable threshold-based skip-correction for trtllm-gen MLA attention "
         "kernels on SM100 and SM103. When enabled, "
         "mla_skip_correction_threshold controls the optimization threshold."),
        status="prototype")

    mla_skip_correction_threshold: float = Field(
        default=8.0,
        gt=0.0,
        le=32.0,
        description=
        ("Threshold for threshold-based skip-correction. This is used only "
         "when enable_mla_skip_correction is True. The default is 8. The maximum "
         "supported value depends on the selected kernel's BMM2 dtype: 8 for "
         "E4M3, 15 for FP16, and 32 for BF16."),
        status="prototype")

    @model_validator(mode="after")
    def validate_mla_skip_correction_config(self) -> 'TorchLlmArgs':
        if self.enable_mla_skip_correction and self.attn_backend.upper(
        ) != "TRTLLM":
            raise ValueError(
                "enable_mla_skip_correction requires attn_backend='TRTLLM'.")
        return self

    sampler_force_async_worker: bool = Field(
        default=False,
        description="Force usage of the async worker in the sampler for D2H "
        "copies, even if confidential compute is not active. Normally, the "
        "async worker should only be used when confidential compute is active. "
        "This argument is provided to enable it for testing purposes, "
        "irrespective of confidential compute state.",
        status="prototype")

    enable_in_graph_sampling: bool = Field(
        default=False,
        description="Opt-in in-graph sampling: capture part of the "
        "sampling work into the model's CUDA graph and run it there, instead "
        "of eagerly after the forward. The sampler itself is unchanged; only "
        "where its work runs differs. Batches whose sampling cannot be "
        "captured are unaffected and keep the eager path. This captures an "
        "additional set of CUDA graphs at startup, which makes warmup "
        "noticeably slower and costs extra memory, in exchange for lower "
        "per-step sampling overhead.",
        status="prototype")

    enable_speculative_beam_history_d2h: bool = Field(
        default=False,
        description="Opt-in beam-search optimization: skip per-step "
        "beam-history D2H copies on likely-non-terminal steps via a "
        "host-side predictor and route the remaining copies through a "
        "private side stream. Mispredictions fall back to a synchronous "
        ".cpu(), preserving correctness but breaking overlap on that step. "
        "Incompatible with the async D2H worker "
        "(sampler_force_async_worker=True or confidential compute).",
        status="prototype")

    enable_early_first_token_response: bool = Field(
        default=False,
        description=
        "Under the overlap scheduler, emit the first-token response ahead of "
        "the next sample step to reduce TTFT. No effect when the overlap "
        "scheduler is disabled.",
        status="prototype")

    enable_low_latency_host_dispatch: bool = Field(
        default=False,
        description="Use low-latency spin-wait mode for CUDA host task dispatch "
        "(cudaLaunchHostFunc_v2 with cudaHostTaskSpinWait). "
        "Reduces callback latency at the cost of a CPU core spinning while "
        "waiting for the GPU event. Requires CUDA 13.2+; on older CUDA "
        "versions, falls back to the default blocking mode and logs a "
        "one-time warning.",
        status="prototype")

    enable_iter_perf_stats: bool = Field(
        default=False,
        description="Enable iteration performance statistics.",
        status="prototype")

    enable_tokenization_cache: bool = Field(
        default=False,
        description=
        "Cache the tokenization of recent prompts so that a prompt extending a cached one only tokenizes its tail, which speeds up multi-turn serving with long prompts. Requires a fast tokenizer and applies only to prompts tokenized with add_special_tokens=False and no truncation. The output is identical to tokenizing the whole prompt.",
        status="prototype")

    enable_tokenization_cache_split_encode: bool = Field(
        default=False,
        description=
        "With enable_tokenization_cache, the cache cuts the text that it tokenizes before occurrences of the "
        "tokenizer's BOS token. The fast tokenizer encodes the pieces in parallel in one call. This helps only "
        "when a prompt contains the BOS token many times. Each piece but the last holds at least one eighth of "
        "the text. At startup, the cache checks a probe string against the tokenizer's own call. It checks the "
        "first prompt the same way. If either check fails, the cache tokenizes whole texts. Only the LLM's input "
        "processor applies this option; the disaggregated router and trtllm-render do not.",
        status="prototype")

    prompt_token_cache_config: Optional[PromptTokenCacheConfig] = Field(
        default=None,
        description=
        "Prompt token ids shared by all serving frontends of a node, for multi-turn prompts. "
        "Used only by the DeepSeek-V4.1 input processor (checkpoints with a vision tower), where "
        "it takes precedence over enable_tokenization_cache; other input processors ignore it "
        "with a warning.",
        status="prototype")

    enable_iter_req_stats: bool = Field(
        default=False,
        description=
        "If true, enables per request stats per iteration. Must also set enable_iter_perf_stats to true to get request stats.",
        status="prototype")

    iter_perf_stats_interval: PositiveInt = Field(
        default=1,
        description=
        "Build an iteration statistics record only every N executor iterations "
        "when enable_iter_perf_stats is true, which reduces the host overhead "
        "of collecting the statistics (including the per-request statistics of "
        "enable_iter_req_stats). A value of 1 builds a record every iteration. "
        "With N > 1, numCompletedRequests, numNewActiveRequests and the KV "
        "cache iteration deltas of skipped iterations are carried into a later "
        "record, so their totals stay exact but can be reported late. Without "
        "attention DP, one extra record is emitted when the last active "
        "request finishes in a skipped iteration; with attention DP, what is "
        "left after the last record of a busy period is reported when the "
        "executor resumes. All other fields describe only the sampled "
        "iteration, except gpuMemUsage, which by default is refreshed at most "
        "once every 2 seconds (so it can lag by up to 2 seconds and miss brief "
        "memory spikes that start and end between reads, even when N = 1; see "
        "iter_perf_stats_gpu_mem_refresh_iters). "
        "Prometheus counters built from sampled fields (e.g. speculative "
        "decoding draft and accepted token totals) reach only about 1/N of the "
        "true totals, and gauges such as KV cache utilization refresh every N "
        "iterations. With enable_iter_req_stats, requests that finish in a "
        "skipped iteration get no requestStats entry. With print_iter_log, the "
        "iteration log likewise prints only on every Nth iteration, and a "
        "printed line's num_fetched counts the requests fetched since the "
        "previous line.",
        status="prototype")

    iter_perf_stats_gpu_mem_refresh_iters: int = Field(
        default=0,
        ge=-1,
        description=
        "How the gpuMemUsage of the iteration statistics is refreshed. 0 reads "
        "the device at most once every 2 seconds. N > 0 reads it on the "
        "iterations that are a multiple of N, so that attention-DP ranks read "
        "it on the same iteration; use a multiple of iter_perf_stats_interval. "
        "-1 never reads it and reports 0.",
        status="prototype")

    wait_device_before_request_release: bool = Field(
        default=False,
        description=
        "Under the overlap scheduler without attention DP, wait for the device "
        "before a finished request's KV cache, sampler and drafter state are "
        "freed, because the next step may still be running on the GPU. Turn it "
        "on when a tensor-parallel rank stalls in an all-reduce after requests "
        "finish. It costs one device synchronization per finished request; the "
        "tokens are unchanged.",
        status="prototype")

    print_iter_log: bool = Field(
        default=False,
        description="Print the iteration log: every iteration, or every "
        "iter_perf_stats_interval iterations while enable_iter_perf_stats is true.",
        status="beta")

    executor_runtime_config: Optional[ExecutorRuntimeConfig] = Field(
        default=None,
        description=
        "Optional executor I/O scheduling and response delivery settings.",
        status="prototype")

    enable_client_io_during_gpu_wait: bool = Field(
        default=False,
        description=
        "With overlap and pipeline parallel size 1, publish responses and "
        "parse new requests during GPU waits. Either can take one extra "
        "iteration. Early first tokens bypass staging. A positive "
        "executor_runtime_config.rank0_io_gate_ms replaces the intake wait "
        "but preserves response staging.",
        status="prototype")

    engram_config: Optional[EngramRuntimeConfig] = Field(
        default=None,
        description="Runtime settings for DeepSeek-V4.1 Engram tables.",
        status="prototype")

    gen_prompt_tail_tokens: Optional[int] = Field(
        default=None,
        ge=256,  # The Engram lookback and stop-sequence tails, with margin.
        description="On a disaggregated generation server, send an eligible "
        "generation-only request to the workers with only its last N prompt "
        "ids and the number of ids left out: the KV cache comes from the "
        "context server, and the workers read the prompt length but only ids "
        "near its end. Requests that read their full prompt (penalties, "
        "prompt logprobs, logits processors, beams, multimodal input, ...) "
        "keep it. Not allowed with KV cache block reuse, KV cache events, a "
        "KV cache connector, routed-expert capture, context parallelism, the "
        "SA / NGram / AUTO drafters, KV cache manager V1 or a cache "
        "transceiver runtime other than PYTHON. None sends full prompts.",
        status="prototype")

    batch_wait_timeout_ms: NonNegativeFloat = Field(
        default=0,
        description=
        "If greater than 0, the request queue might wait up to batch_wait_timeout_ms to receive max_batch_size requests, if fewer than max_batch_size requests are currently available. If 0, no waiting occurs.",
        status="prototype")

    batch_wait_timeout_iters: NonNegativeInt = Field(
        default=0,
        description=
        "Maximum number of iterations the scheduler will wait to accumulate new coming requests for improved GPU utilization efficiency. If greater than 0, the scheduler will delay batch processing to gather more requests up to the specified iteration limit. If 0, disables timeout-iters-based batching delays. Context is held only while generation requests are scheduled and the scheduled tokens stay below batch_wait_max_tokens_ratio * max_num_tokens, so a hold needs batch_wait_max_tokens_ratio > 0. Each request is held for at most this many iterations in total and is never held again once released, so continuation chunks of a chunked prompt are not held.",
        status="prototype")

    batch_wait_max_tokens_ratio: float = Field(
        default=0,
        ge=0,
        le=1,
        description=
        "Token accumulation threshold ratio for batch scheduling optimization. If greater than 0, the scheduler will accumulate requests locally until the total token count reaches batch_wait_max_tokens_ratio * max_num_tokens. This mechanism enhances GPU utilization efficiency by ensuring adequate batch sizes. If 0, disables token-based batching delays.",
        status="prototype")

    bounded_replay_on_generation: bool = Field(
        default=False,
        description=
        ("Run the DeepSeek-V4.1 bounded decoder replay tail on the generation "
         "worker in disaggregated serving. Configure both worker roles alike."),
        status="prototype",
        telemetry=False)

    torch_compile_config: Optional[TorchCompileConfig] = Field(
        default=None, description="Torch compile config.", status="prototype")

    prefill_cuda_graph_backend: PrefillCudaGraphBackend = Field(
        default=PrefillCudaGraphBackend.DISABLED,
        description="CUDA graph implementation used for prefill requests. "
        "Defaults to disabled.",
        status="prototype")

    prefill_capture_num_tokens: Optional[List[int]] = Field(
        default=None,
        description=
        "Token-count buckets captured by the selected prefill CUDA graph implementation.",
        status="prototype")

    enable_autotuner: bool = Field(
        default=True,
        description=
        "Enable autotuner for all tunable ops. This flag is for debugging purposes only, and the performance may significantly degrade if set to false.",
        status="prototype")

    autotuner_nvmmh_config: Optional[AutoTunerNvMMHConfig] = Field(
        default=None,
        description=
        "Use nvMatmulHeuristics to shrink the CuTe DSL GEMM/BMM autotuning search space to its top-ranked kernel configurations. None profiles every tactic.",
        status="prototype")

    use_fine_grained_sync: bool = Field(
        default=False,
        description=
        "Enable fine-grained synchronization for MoE kernels on SM107. The FC1 producer kernel signals "
        "per-tile completion flags in device memory and the FC2 consumer kernel waits on them, so the "
        "two GEMMs overlap instead of serializing at kernel launch boundaries.",
        status="prototype")

    enable_layerwise_nvtx_marker: bool = Field(
        default=False,
        description="If true, enable layerwise nvtx marker.",
        status="beta")

    load_format: Union[str, LoadFormat] = Field(
        default=LoadFormat.AUTO,
        description=
        "How to load the model weights. By default, detect the weight type from the model checkpoint.",
        telemetry=TelemetryField.categorical("auto", "dummy", "vision_only",
                                             "gms"))

    enable_min_latency: bool = Field(
        default=False,
        description=
        "If true, enable min-latency mode. Currently only used for Llama4.",
        status="beta")

    # TODO: make this a per-request parameter
    stream_interval: PositiveInt = Field(
        default=1,
        description=
        "The iteration interval to create responses under the streaming mode. "
        "Set this to a larger value when the batch size is large, which helps reduce the streaming overhead."
    )

    force_dynamic_quantization: bool = Field(
        default=False,
        description="If true, force dynamic quantization. Defaults to False.",
        status="prototype")

    allreduce_strategy: Optional[Literal[
        'AUTO', 'NCCL', 'UB', 'MINLATENCY', 'ONESHOT', 'TWOSHOT',
        'LOWPRECISION', 'MNNVL',
        'NCCL_SYMMETRIC']] = Field(default='AUTO',
                                   description="Allreduce strategy to use.",
                                   status="beta")

    mnnvl_allreduce_fp8_payload: bool = Field(
        default=False,
        description=
        "Lossy. MNNVL two-shot all-reduces fused with a residual RMSNorm (BF16, hidden size a multiple of "
        "1024, TP 2/4/8) exchange E4M3 values with one FP32 scale per 256 elements instead of BF16, which "
        "halves the NVLink bytes of both stages.",
        status="prototype")

    replicate_embedding: bool = Field(
        default=False,
        description=
        "Keep the whole embedding table on every tensor-parallel rank instead of a vocabulary shard, so a "
        "lookup needs no all-reduce (costs vocab_size x hidden_size more memory per GPU). Used by "
        "Qwen3-Next / Qwen3.5 models without attention DP.",
        status="prototype")

    checkpoint_loader: Optional[object] = Field(
        default=None,
        description=
        "The checkpoint loader to use for this LLM instance. You may use a custom checkpoint loader by subclassing "
        "`BaseCheckpointLoader` and providing an instance of the subclass here to load weights from a custom "
        "checkpoint format.\n"
        "If neither checkpoint_format nor checkpoint_loader are provided, checkpoint_format will be set to HF "
        "and the default HfCheckpointLoader will be used.\n"
        "If checkpoint_format and checkpoint_loader are both provided, checkpoint_loader will be ignored.",
        json_schema_extra={
            "type":
            "Optional[tensorrt_llm._torch.models.checkpoints.BaseCheckpointLoader]"
        },
        status="prototype",
    )

    checkpoint_format: Union[CheckpointFormat, str, None] = Field(
        default=None,
        telemetry=False,
        description=
        "The checkpoint loader format to use. Built-in formats use CheckpointFormat; custom registered formats accept strings. "
        "`MX` selects ModelExpress as an opportunistic P2P "
        "loading path and falls back to loading the provided Hugging Face checkpoint; it does not require "
        "converting that checkpoint to an MX-specific format. You may use a custom checkpoint format by subclassing "
        "`BaseCheckpointLoader` and registering it with `register_checkpoint_loader`.\n"
        "If neither checkpoint_format nor checkpoint_loader are provided, checkpoint_format will be set to HF "
        "and the default HfCheckpointLoader will be used.\n"
        "If checkpoint_format and checkpoint_loader are both provided, checkpoint_loader will be ignored.",
        status="prototype",
    )

    checkpoint_io_policy: CheckpointIOPolicy = Field(
        default=CheckpointIOPolicy.AUTO,
        description=
        "Controls checkpoint storage I/O independently of checkpoint format. "
        "'auto' selects rank-striped read-ahead for compatible built-in "
        "PyTorch/HF loads and selects native I/O otherwise. "
        "'native' starts no background readers: it prefetches the checkpoint "
        "into the page cache when host memory allows, then maps each "
        "SafeTensors file one time. "
        "'rank_striped_read_ahead' lets node-local ranks read disjoint "
        "SafeTensors extents while native mapping, materialization, and H2D "
        "continue. For 'auto' and 'rank_striped_read_ahead', incompatible "
        "configurations select native I/O before optimized reader or "
        "collective setup, and runtime-ineligible loads fall back to native "
        "before model mutation. 'model_streamer' streams the SafeTensors "
        "tensors that each node needs to GPU with Run:ai Model Streamer. It "
        "requires a model that implements plan_model_streamer_load(), "
        "load_format='AUTO', the built-in HF checkpoint loader, and "
        "runai-model-streamer>=0.18.0, which TensorRT-LLM does not install. It "
        "never falls back: an unsupported configuration raises an error.",
        status="prototype",
    )

    @property
    def is_partial_model_loading(self) -> bool:
        """Whether model overrides request loading only part of the model."""
        return (self.model_kwargs is not None
                and "num_hidden_layers" in self.model_kwargs)

    mx_config: ModelExpressConfig = Field(
        default_factory=ModelExpressConfig,
        description="ModelExpress (MX) P2P checkpoint loading config.",
        status="prototype",
    )

    gms_config: GmsConfig = Field(
        default_factory=GmsConfig,
        description="GPU Memory Service (GMS) weight sharing config.",
        status="prototype",
    )

    kv_connector_config: Optional[KvCacheConnectorConfig] = Field(
        default=None,
        description="The config for KV cache connector.",
        status="prototype",
    )

    store_host_donor: Optional[StoreHostDonorConfig] = Field(
        default=None,
        description="Host memory this server lends to a Mooncake store pool, "
        "registered by the worker itself; needs no KV connector.",
        status="prototype",
        telemetry=False,
    )

    mm_encoder_only: bool = Field(
        default=False,
        description=
        "Only load/execute the vision encoder part of the full model. Defaults to False.",
        status="prototype")

    disable_mm_encoder: bool = Field(
        default=False,
        description=
        "Run no multimodal (e.g. vision) encoder on this worker. Prefill "
        "requests with raw image, video or audio input are rejected; "
        "attached embeddings are accepted when the model supports them. "
        "Many multimodal models also skip building and loading the encoder, "
        "which saves its GPU memory for the KV cache pool. "
        "TLLM_MULTIMODAL_DISAGGREGATED=1 sets this on every worker except "
        "the encoder worker (mm_encoder_only). Defaults to False.",
        status="prototype")

    encode_only: bool = Field(
        default=False,
        description=
        "Set to True to use the batch-forward encode() path, which runs a "
        "single forward pass and returns the model output directly, bypassing "
        "the scheduler and autoregressive loop. Works for encoder-only "
        "models (BERT, RoBERTa, reward models) and decoder models used in "
        "single-prefill mode (e.g., extracting embeddings). When False "
        "(default), uses the standard generate() path.",
        status="prototype")

    ray_worker_extension_cls: Optional[str] = Field(
        default=None,
        description="The full worker extension class name including module path. "
        "Allows users to extend the functions of the RayGPUWorker class.",
        status="prototype")

    ray_placement_config: Optional[RayPlacementConfig] = Field(
        default=None,
        description=
        "Placement config for RayGPUWorker. Only used with AsyncLLM and orchestrator_type='ray'.",
        exclude=True,
        status="prototype")

    ray_worker_nsight_options: Optional[dict[str, str]] = Field(
        default=None,
        description="Nsight options.",
        status="prototype",
    )

    sleep_config: Optional[SleepConfig] = Field(
        default=None,
        description="Configuration for the LLM sleep feature. "
        "Sleep feature requires extra setup that may slow down model loading. "
        "Only enable it if you intend to use this feature.",
        status="prototype")

    memory_monitor_config: Optional[MemoryMonitorConfig] = Field(
        default=None,
        description="Configuration for the GPU memory monitor, which explains "
        "out-of-memory errors. Unset uses the defaults: a report when GPU "
        "memory runs out, and nothing else.",
        status="prototype")

    reorder_policy_config: Optional[ReorderRequestPolicyConfig] = Field(
        default=None,
        description="The request reordering policy to use.",
        status="prototype",
    )

    enable_resource_governor: bool = Field(
        default=False,
        description="Enable the resource governor for runtime cache management "
        "operations such as KV cache truncation. This adds a per-iteration "
        "broadcast collective.",
        status="prototype")

    # fp8 cute dsl configs
    use_cute_dsl_blockscaling_mm: bool = Field(
        default=False,
        description="If true, use CuTe DSL fp8 blockscaling mm implementation.",
        status="prototype")
    use_cute_dsl_blockscaling_bmm: bool = Field(
        default=False,
        description="If true, use CuTe DSL fp8 blockscaling bmm implementation.",
        status="prototype")
    # bf16 cute dsl configs
    enable_locality_domains: bool = Field(
        default=False,
        description=
        "Enable locality domain execution for supported PyTorch backend ops.",
        status="prototype")

    use_cute_dsl_bf16_bmm: bool = Field(
        default=False,
        description=
        "If true, use CuTe DSL BF16 BMM on Blackwell (SM100/SM103) and Rubin (SM107), "
        "including the DeepSeek-V4 o_a projection on Rubin when DSL support and "
        "dimension alignment permit. Defaults to false; automatically enabled "
        "with pipeline_parallel_size > 1 on SM100/SM103/SM107.",
        status="prototype")
    use_cute_dsl_bf16_gemm: bool = Field(
        default=False,
        description=
        "If true, use CuTe DSL BF16 persistent GEMM for Linear layers on Blackwell "
        "(SM100/SM103) and Rubin (SM107) when supported. Defaults to false; "
        "automatically enabled with pipeline_parallel_size > 1 on SM100/SM103/SM107.",
        status="prototype")

    # PrivateVars
    _quant_config: Optional[QuantConfig] = PrivateAttr(default=None)

    max_stats_len: int = Field(
        default=1000,
        ge=-1,
        description=
        "The max number of performance statistic entries. Set to -1 to keep all entries. "
        "Set to 0 to use a minimum buffer size of 1.",
        status="prototype",
    )

    @field_validator('max_stats_len')
    @classmethod
    def normalize_max_stats_len(cls, v):
        if v == -1:
            return v
        return max(v, 1)

    layer_wise_benchmarks_config: LayerwiseBenchmarksConfig = Field(
        default_factory=LayerwiseBenchmarksConfig,
        description="Configuration for layer-wise benchmarks calibration.",
        status="prototype")

    @property
    def quant_config(self) -> QuantConfig:
        if self._quant_config is None:
            self._quant_config = QuantConfig()
        return self._quant_config

    @quant_config.setter
    def quant_config(self, value: QuantConfig):
        self._quant_config = value

    modeling_v2: Literal["off", "auto", "require"] = Field(
        default="auto",
        status="prototype",
        description=
        "Whether to build the model from a modeling_v2 target (experimental) "
        "instead of the built-in implementation. 'off' never does. 'auto' "
        "uses a target when one claims this deployment and falls back to the "
        "built-in implementation otherwise. 'require' raises instead of "
        "falling back.",
        json_schema_extra={"type": "Literal['off', 'auto', 'require']"})

    # TODO: remove backend later
    backend: Literal["pytorch"] = Field(
        default="pytorch",
        description="The backend to use for this LLM instance.",
        exclude_json_schema=True,
        status="deprecated")

    @field_validator('load_format', mode='before')
    @classmethod
    def convert_load_format(cls, v):
        if isinstance(v, LoadFormat):
            return v
        # ``bool`` is a subclass of ``int`` in Python, so without an
        # explicit bool check ``load_format=True/False`` would silently
        # coerce to ``LoadFormat(1) == LoadFormat.DUMMY`` /
        # ``LoadFormat(0) == LoadFormat.AUTO``. Reject early so callers
        # who pass a misread boolean flag get an actionable error
        # instead of a silently wrong checkpoint-load mode.
        if isinstance(v, bool):
            raise ValueError(f"Invalid LoadFormat: {v}")
        if isinstance(v, int):
            return LoadFormat(v)
        load_format = v.upper()
        if load_format not in LoadFormat.__members__:
            raise ValueError(f"Invalid LoadFormat: {v}")
        return LoadFormat[load_format]

    # Extra resource managers to use in addition to the KV cache manager.
    # Each manager's prepare_resources method is called before the forward pass,
    # and update_resources() is called after the pass finishes. free_resources()
    # is called when a request finishes. The KV cache manager is guaranteed to
    # be invoked after all of these extra managers in all stages.
    _extra_resource_managers: Dict[str,
                                   object] = PrivateAttr(default_factory=dict, )

    @property
    def extra_resource_managers(self) -> Dict[str, object]:
        return self._extra_resource_managers

    @extra_resource_managers.setter
    def extra_resource_managers(self, value: Dict[str, object]) -> None:
        self._extra_resource_managers = value

    @model_validator(mode="after")
    def validate_gen_preemption(self) -> 'TorchLlmArgs':
        # PP has multiple in-flight microbatches, so removing a request needs
        # stage-coordinated draining. Attention DP routes independent request
        # sets across ranks, so a rank-0 clock alone cannot synchronize victims
        # and admission capacity. The controller supports one shared batch.
        if self.scheduler_config.gen_preemption.enabled and (
                self.pipeline_parallel_size > 1 or self.enable_attention_dp):
            raise ValueError(
                "GEN slot preemption (scheduler_config.gen_preemption) does "
                "not support pipeline parallelism or attention DP.")
        return self

    @model_validator(mode="after")
    def warn_waiting_queue_max_wait_s(self) -> 'TorchLlmArgs':
        scheduler = self.scheduler_config
        transceiver = self.cache_transceiver_config
        if (scheduler.waiting_queue_max_wait_s is not None
                and transceiver is not None
                and transceiver.kv_transfer_timeout_ms is not None
                and scheduler.waiting_queue_max_wait_s * 1000
                > transceiver.kv_transfer_timeout_ms):
            logger.warning(
                "scheduler_config.waiting_queue_max_wait_s "
                f"({scheduler.waiting_queue_max_wait_s} s) exceeds "
                "cache_transceiver_config.kv_transfer_timeout_ms "
                f"({transceiver.kv_transfer_timeout_ms} ms): a request passed "
                "over that long may find its context server's KV transfer "
                "timed out.")
        return self

    @model_validator(mode="after")
    def validate_defer_generation_only_release(self) -> 'TorchLlmArgs':
        if self.kv_cache_config.defer_generation_only_release and (
                self.disable_overlap_scheduler
                or self.pipeline_parallel_size > 1):
            raise ValueError(
                "kv_cache_config.defer_generation_only_release is used only "
                "by the overlap scheduler loop, which needs "
                "disable_overlap_scheduler=False and pipeline_parallel_size=1.")
        return self

    @model_validator(mode="after")
    def validate_kda_2fp4_speculation(self) -> 'TorchLlmArgs':
        """KDA 2FP4 replay verifies a linear DSpark chain of one width per step."""
        spec = self.speculative_config
        if not self.kv_cache_config.mamba_state_config.kda_2fp4_replay or spec is None:
            return self
        if not isinstance(spec, DSparkDecodingConfig):
            raise ValueError(
                "KDA 2FP4 speculative decoding currently supports DSpark only")
        if not 2 <= spec.tokens_per_gen_step <= 8:
            raise ValueError("KDA 2FP4 DSpark requires 1..7 draft tokens")
        if spec.enable_confidence_scheduling:
            raise ValueError(
                "KDA 2FP4 DSpark does not support "
                "speculative_config.enable_confidence_scheduling: its "
                "verification needs one draft width for every request of a step"
            )
        return self

    @model_validator(mode="after")
    def reject_csa2_kv_pool_rebalance(self) -> 'TorchLlmArgs':
        """Reject resizing while CSA2 pool views and captured decode descriptors are fixed."""
        if (isinstance(self.sparse_attention_config, CSA2SparseAttentionConfig)
                and self.kv_cache_config.enable_kv_pool_rebalance):
            raise ValueError(
                "sparse_attention_config.algorithm='csa2' is incompatible with "
                "kv_cache_config.enable_kv_pool_rebalance=True because CSA2 pool "
                "views and captured decode descriptors are fixed at cache-manager "
                "construction time.")
        return self

    @model_validator(mode="after")
    def validate_gen_prompt_tail_tokens(self) -> 'TorchLlmArgs':
        """Prompt-tail transport needs an engine that reads no full prompt."""
        if self.gen_prompt_tail_tokens is None:
            return self
        enabled = generation_prompt_readers(self)
        if enabled:
            raise ValueError(
                "gen_prompt_tail_tokens sends generation workers only the "
                f"prompt tail, but {', '.join(enabled)} read full prompts")
        return self

    @model_validator(mode="after")
    def resolve_memory_monitor_environment(self) -> 'TorchLlmArgs':
        """Fold the ``TLLM_MEM_MONITOR*`` variables into ``memory_monitor_config``.

        Read once, in the process that builds the arguments, so that every
        rank and the ``trtllm-serve`` frontend get the same settings with
        them instead of reading their own environment. An invalid variable,
        or a rank filter that selects none of the job's ranks, is reported
        and ignored.
        """
        from tensorrt_llm._torch.memory.monitor.settings import \
            resolve_environment
        self.memory_monitor_config = resolve_environment(
            self.memory_monitor_config, self.parallel_config.world_size)
        return self

    @model_validator(mode="after")
    def validate_memory_monitor_ranks(self) -> 'TorchLlmArgs':
        """Reject a memory monitor rank filter naming ranks the job lacks.

        Such a filter would turn the monitor off on every rank without a
        word. A rank filter from ``TLLM_MEM_MONITOR_RANKS`` that selects
        none of them is ignored instead, by
        :meth:`resolve_memory_monitor_environment`.
        """
        config = self.memory_monitor_config
        if config is None or config.ranks is None:
            return self
        world_size = self.parallel_config.world_size
        outside = sorted(rank for rank in config.ranks if rank >= world_size)
        if outside:
            raise ValueError(
                f"memory_monitor_config.ranks {outside} are not ranks of this "
                f"job, which has {world_size} (0-{world_size - 1}).")
        return self

    @model_validator(mode="after")
    def validate_encoder_modes(self) -> 'TorchLlmArgs':
        if self.encode_only and self.mm_encoder_only:
            raise ValueError(
                "encode_only and mm_encoder_only are mutually exclusive. "
                "Use encode_only=True for LLM.encode(), or use "
                "MultimodalEncoder/mm_encoder_only for multimodal encoder "
                "execution.")
        if self.disable_mm_encoder and self.mm_encoder_only:
            raise ValueError(
                "disable_mm_encoder and mm_encoder_only are mutually "
                "exclusive: one skips the multimodal encoder, the other runs "
                "only the multimodal encoder.")
        # Encoder/prefill disaggregation: only the encoder worker encodes media.
        if (not self.mm_encoder_only and not self.disable_mm_encoder
                and os.getenv("TLLM_MULTIMODAL_DISAGGREGATED", "0") == "1"):
            logger.info("Setting disable_mm_encoder=True because "
                        "TLLM_MULTIMODAL_DISAGGREGATED=1.")
            self.disable_mm_encoder = True
        return self

    @model_validator(mode="after")
    def validate_mixed_precision_kv(self) -> 'TorchLlmArgs':
        """Reject what the mixed-precision KV cache and the cold-page window do not support."""
        hot = self.kv_cache_config.mixed_precision_kv is not None
        cold = getattr(self.kv_cache_compression_config,
                       "mixed_precision_high_window", None) is not None
        if not hot and not cold:
            return self
        feature = "Mixed-precision KV" if hot else "Mixed-precision cold pages"
        if cold and self.kv_cache_config.dtype == "fp8_ds_mla":
            # The sparse backends return that layout's indices before the redirect.
            raise ValueError(
                f"{feature} do not support kv_cache_config.dtype='fp8_ds_mla'.")
        if self.kv_cache_config.use_kv_cache_manager_v2 is not True:
            raise ValueError(
                f"{feature} requires kv_cache_config.use_kv_cache_manager_v2=True."
            )
        # Case-insensitive like get_attention_backend; FlashInfer indexes whole pages.
        backends = "TRTLLM" if cold else "TRTLLM and FLASHINFER"
        if self.attn_backend.upper() not in backends.split(" and "):
            raise ValueError(
                f"{feature} supports the {backends} attention backend"
                f"{'' if cold else 's'}; got attn_backend={self.attn_backend!r}."
            )
        # The connector layout maps every cache layer to one model layer; the
        # mixed-precision high layers break that mapping.
        if self.kv_connector_config is not None:
            raise ValueError(
                f"{feature} is not supported together with a KV connector.")
        if self.sleep_config is not None:
            raise ValueError(
                f"{feature} with sleep_config is not supported; "
                "pool restoration for this configuration has not been qualified."
            )
        sparse = self.sparse_attention_config
        if sparse is not None and sparse.algorithm not in ("dsa",
                                                           "deepseek_v4"):
            raise ValueError(
                f"{feature} supports the dsa and deepseek_v4 sparse "
                f"attention algorithms; got {sparse.algorithm!r}.")
        if cold and sparse is not None and sparse.enable_kv_cache_offload:
            # Sparse KV cache offload reads the selected rows from its own
            # arena, which the redirect to the high layer does not cover.
            raise ValueError(
                f"{feature} is not supported together with sparse KV cache "
                "offload (enable_kv_cache_offload).")
        if hot and self.kv_cache_compression_config is not None:
            raise ValueError(
                "Mixed-precision KV (kv_cache_config.dtype=mixed_*) cannot be "
                "combined with kv_cache_compression_config.")
        if self.max_beam_width != 1:
            raise ValueError(f"{feature} requires single-beam execution.")
        if getattr(self.speculative_config, "use_dynamic_tree", False):
            raise ValueError(
                f"{feature} does not support dynamic-tree speculative "
                "decoding, which moves accepted KV rows inside the cache pools."
            )
        return self

    @model_validator(mode="after")
    def validate_rocket_sparse_attention(self) -> 'TorchLlmArgs':
        """Reject runtime features that RocketKV sparse attention does not support."""
        if not isinstance(self.sparse_attention_config,
                          RocketSparseAttentionConfig):
            return self
        unsupported = []
        if self.enable_chunked_prefill:
            unsupported.append("enable_chunked_prefill")
        if self.speculative_config is not None:
            unsupported.append("speculative_config")
        if (self.cache_transceiver_config is not None
                and self.cache_transceiver_config.backend is not None):
            unsupported.append(
                "cache_transceiver_config (disaggregated serving)")
        if self.kv_cache_compression_config is not None:
            unsupported.append("kv_cache_compression_config")
        if self.kv_cache_config.enable_block_reuse:
            unsupported.append("kv_cache_config.enable_block_reuse")
        if self.kv_cache_config.enable_swa_scratch_reuse:
            unsupported.append("kv_cache_config.enable_swa_scratch_reuse")
        if self.max_beam_width is not None and self.max_beam_width > 1:
            unsupported.append("max_beam_width > 1 (beam search)")
        if unsupported:
            raise ValueError("RocketKV sparse attention does not support " +
                             ", ".join(unsupported) + ".")
        return self

    @model_validator(mode="after")
    def normalize_disabled_mm_encoder_cache(self) -> 'TorchLlmArgs':
        if (self.disable_mm_encoder
                and self.multimodal_config.encoder_cache_max_bytes != 0):
            logger.info(
                "Setting multimodal_config.encoder_cache_max_bytes to 0 "
                "because disable_mm_encoder=True.")
            # The cache defaults to enabled, so disabling the encoder must override it to also
            # disable an unused cache. Although `multimodal_config` is unlikely to be used
            # standalone outside of a `TorchLlmArgs` instance, we make a copy to be safe.
            self.multimodal_config = self.multimodal_config.model_copy(
                update={"encoder_cache_max_bytes": 0})
        return self

    @model_validator(mode="after")
    def _validate_encoder_data_parallel(self) -> 'TorchLlmArgs':
        mm_config = self.multimodal_config
        size = mm_config.encoder_data_parallel_size
        if size is None:
            return self
        if self.pipeline_parallel_size != 1 or self.context_parallel_size != 1:
            raise ValueError(
                "Explicit multimodal encoder parallelism requires "
                "pipeline_parallel_size == 1 and context_parallel_size == 1.")
        if self.tensor_parallel_size % size:
            raise ValueError(
                "multimodal_config.encoder_data_parallel_size must divide "
                f"tensor_parallel_size ({self.tensor_parallel_size}), got {size}."
            )
        if self.orchestrator_type == "ray" and 1 < size < self.tensor_parallel_size:
            raise ValueError(
                "With orchestrator_type='ray', encoder_data_parallel_size must "
                f"be 1 or tensor_parallel_size ({self.tensor_parallel_size}), got {size}."
            )
        shared_tp = self.enable_attention_dp and size < self.tensor_parallel_size
        if self.mm_encoder_only and (shared_tp or
                                     (size > 1
                                      and not self.enable_attention_dp)):
            raise ValueError(
                "Multimodal encoder parallelism across ranks does not support "
                "mm_encoder_only yet.")
        return self

    @model_validator(mode="after")
    def validate_encode_only_store_host_donor(self) -> 'TorchLlmArgs':
        if self.encode_only and self.store_host_donor is not None:
            raise ValueError(
                "store_host_donor is not supported with encode_only: the "
                "encoder executor never starts the donor.")
        return self

    @model_validator(mode="after")
    def _validate_guided_decoding_rank_split(self) -> 'TorchLlmArgs':
        if not self.guided_decoding_rank_split:
            return self
        unmet = [
            reason for ok, reason in (
                (self.guided_decoding_backend is not None,
                 "guided_decoding_backend to be set"),
                (isinstance(self.speculative_config, DSparkDecodingConfig),
                 "speculative_config to be DSpark"),
                (self.tensor_parallel_size > 1, "tensor_parallel_size > 1"),
                (not self.enable_attention_dp, "enable_attention_dp to be off"),
                (self.pipeline_parallel_size == 1
                 and self.context_parallel_size == 1,
                 "pipeline_parallel_size == 1 and context_parallel_size == 1"),
            ) if not ok
        ]
        if unmet:
            raise ValueError("guided_decoding_rank_split requires " +
                             ", ".join(unmet) + ".")
        return self

    @model_validator(mode="after")
    def validate_encode_only_torch_compile_config(self) -> 'TorchLlmArgs':
        if (self.encode_only and self.torch_compile_config is not None
                and self.torch_compile_config.enable_piecewise_cuda_graph):
            raise ValueError(
                "encode_only does not support piecewise CUDA graph in "
                "TorchCompileConfig. Use cuda_graph_config for encoder CUDA "
                "graphs or disable enable_piecewise_cuda_graph.")
        return self

    def _validate_dspark_confidence_environment(self) -> None:
        """Reject configurations confidence scheduling cannot honour.

        Every check here guards a path that would otherwise degrade *silently*:
        the run comes up, produces plausible text, and either never takes the
        ragged path at all or takes it with a kernel that mis-attributes rows.
        A hard error at construction is the only signal that survives.
        """
        speculative_config = self.speculative_config
        if (getattr(speculative_config, "acceptance_rate_window_size", None)
                and getattr(speculative_config, "acceptance_rate_threshold",
                            None) is not None):
            raise ValueError(
                "DSpark confidence scheduling does not support the acceptance-"
                "rate gate (acceptance_rate_window_size / "
                "acceptance_rate_threshold): once the gate disables "
                "speculation, the last step's verify windows would remain in "
                "use, and the gate measures acceptance over all drafted "
                "tokens rather than the verified ones. Unset both fields or "
                "disable confidence scheduling.")
        cuda_graph_config = self.cuda_graph_config
        if self.context_parallel_size > 1:
            raise ValueError(
                "DSpark confidence scheduling requires context_parallel_size=1; "
                "the exact-shape policy does not coordinate CP groups.")
        if self.pipeline_parallel_size > 1:
            raise ValueError(
                "speculative_config.enable_confidence_scheduling=True does not yet "
                "support pipeline parallelism. The PP executor's pipelined "
                "microbatches do not provide the single-iteration host-input "
                "lifetime boundary required by ragged verification staging. "
                "Set pipeline_parallel_size=1 or disable confidence scheduling."
            )
        if self.guided_decoding_backend is not None:
            raise ValueError(
                "speculative_config.enable_confidence_scheduling=True does not yet "
                "support guided decoding. Guided-decoder bitmasks are laid "
                "out with one uniform speculative stride; applying them to "
                "packed per-request verify windows would shift every request "
                "after the first short window. Disable guided decoding or "
                "disable confidence scheduling.")
        if self.enable_lora or self.lora_config is not None:
            raise ValueError(
                "speculative_config.enable_confidence_scheduling=True does not yet "
                "support LoRA. LoRA metadata expands generation requests "
                "with one uniform speculative stride, which cannot represent "
                "packed per-request verify windows. Disable LoRA or disable "
                "confidence scheduling.")
        if self.enable_locality_domains:
            raise ValueError(
                "speculative_config.enable_confidence_scheduling=True does not yet "
                "support locality domains. Fork-join attention splits the "
                "generation rows between the domains by request, which "
                "cannot represent packed per-request verify windows. Set "
                "enable_locality_domains=False or disable confidence "
                "scheduling.")
        # `fit_ragged_verify_lens` plans against the padded row count and
        # reserves tokens for the CUDA-graph padding rows, so it presumes those
        # rows exist. With padding off, `_get_padded_batch` adds none: the batch
        # then carries a token total that keys into a graph nobody captured and
        # drops to eager on every ragged step -- which costs far more than the
        # trimmed tokens save -- while real requests were still shrunk to leave
        # room for padding that never arrived.
        if cuda_graph_config is None:
            raise ValueError(
                "speculative_config.enable_confidence_scheduling=True requires "
                "cuda_graph_config to be set with enable_padding=True. Ragged "
                "verification fits each step's token total onto a captured "
                "CUDA-graph bucket; with no graphs there is no bucket to fit "
                "and every step would silently run eager.")
        if not cuda_graph_config.enable_padding:
            raise ValueError(
                "speculative_config.enable_confidence_scheduling=True requires "
                "cuda_graph_config.enable_padding=True (it defaults to False). "
                "The ragged token budget is planned against the padded batch "
                "size and reserves tokens for the padding rows; without padding "
                "those rows never appear, so the step's token total misses its "
                "captured bucket and falls out of graph replay.")
        if getattr(self.moe_config.load_balancer, "mode",
                   None) == "per_layer_dynamic":
            raise ValueError(
                "DSpark confidence scheduling does not support per-layer dynamic "
                "EPLB because it disables the required CUDA graphs.")

        sparse_attention_config = self.sparse_attention_config
        if sparse_attention_config is not None:
            # Both recover "which request is this row" from a fixed next_n --
            # GVR indexes its previous-step top-k hint by request and strides it
            # by next_n, and the CuTe-DSL kernel takes next_n as a compile-time
            # constant and JIT cache key. Neither can express per-request
            # windows. The C++ launcher already refuses the combination
            # (indexerTopK.cu, "ragged rowKvLens is incompatible with the GVR
            # preIdx hint"), but that fires deep in a decode step; say so here.
            incompatible = [
                name for name in ("enable_heuristic_topk", "use_cute_dsl_topk")
                if getattr(sparse_attention_config, name, False)
            ]
            if incompatible:
                raise ValueError(
                    "speculative_config.enable_confidence_scheduling=True is "
                    "incompatible with sparse_attention_config."
                    f"{' / '.join(incompatible)}=True: those top-k paths "
                    "reconstruct each row's request and window position from a "
                    "single batch-wide next_n, which a ragged batch does not "
                    "have. Disable them, or disable confidence scheduling.")
            # Not an error: the DSL paged-MQA-logits path is structurally
            # uniform too, but the expanded (one row per query token) path it
            # falls back to is numerically equivalent, and it is the default on
            # DeepSeek-V4 anyway. Still worth saying out loud, since the knob
            # will read as honoured otherwise.
            if getattr(sparse_attention_config, "use_cute_dsl_paged_mqa_logits",
                       False):
                logger.warning(
                    "sparse_attention_config.use_cute_dsl_paged_mqa_logits=True "
                    "is ignored on ragged-verification steps: the DSL kernel "
                    "broadcasts one KV length per request across a fixed next_n. "
                    "Those steps use the expanded DeepGEMM path instead, which "
                    "is numerically equivalent.")

    @model_validator(mode="after")
    def normalize_prefill_cuda_graph_config(self) -> 'TorchLlmArgs':
        """Normalize legacy piecewise CUDA graph options into prefill fields."""
        backend_is_explicit = "prefill_cuda_graph_backend" in self.model_fields_set
        buckets_are_explicit = "prefill_capture_num_tokens" in self.model_fields_set
        compile_config = self.torch_compile_config
        legacy_buckets_are_explicit = (compile_config is not None
                                       and "capture_num_tokens"
                                       in compile_config.model_fields_set)

        if compile_config is not None and compile_config.enable_piecewise_cuda_graph:
            if (backend_is_explicit and self.prefill_cuda_graph_backend
                    != PrefillCudaGraphBackend.PIECEWISE):
                raise ValueError(
                    "torch_compile_config.enable_piecewise_cuda_graph conflicts "
                    "with prefill_cuda_graph_backend")
            logger.warning(
                "TorchCompileConfig.enable_piecewise_cuda_graph is deprecated; "
                "use prefill_cuda_graph_backend='piecewise' instead.")
            self.prefill_cuda_graph_backend = PrefillCudaGraphBackend.PIECEWISE

        legacy_buckets = (compile_config.capture_num_tokens
                          if compile_config is not None else None)
        if legacy_buckets_are_explicit:
            logger.warning(
                "TorchCompileConfig.capture_num_tokens is deprecated; use "
                "prefill_capture_num_tokens instead.")
            if (legacy_buckets is not None and buckets_are_explicit
                    and self.prefill_capture_num_tokens is not None
                    and sorted(set(legacy_buckets)) != sorted(
                        set(self.prefill_capture_num_tokens))):
                raise ValueError(
                    "torch_compile_config.capture_num_tokens conflicts with "
                    "prefill_capture_num_tokens")
            if not buckets_are_explicit and legacy_buckets is not None:
                self.prefill_capture_num_tokens = list(legacy_buckets)

        if (compile_config is not None
                and compile_config.compile_only_piecewise_graphs):
            if self.prefill_cuda_graph_backend != PrefillCudaGraphBackend.PIECEWISE:
                raise ValueError(
                    "torch_compile_config.compile_only_piecewise_graphs requires "
                    "prefill_cuda_graph_backend='piecewise'")

        if self.prefill_cuda_graph_backend != PrefillCudaGraphBackend.DISABLED:
            if self.prefill_capture_num_tokens is None:
                self.prefill_capture_num_tokens = list(
                    _DEFAULT_PREFILL_CAPTURE_NUM_TOKENS)
            if self.encode_only:
                raise ValueError(
                    "encode_only does not support prefill CUDA graphs")

        if self.prefill_cuda_graph_backend == PrefillCudaGraphBackend.PIECEWISE:
            if self.torch_compile_config is None:
                self.torch_compile_config = TorchCompileConfig()
        elif self.prefill_cuda_graph_backend == PrefillCudaGraphBackend.BREAKABLE:
            if self.torch_compile_config is not None:
                raise ValueError(
                    "breakable prefill CUDA graph does not support torch_compile_config"
                )
            if self.enable_lora or self.lora_config is not None:
                raise ValueError(
                    "breakable prefill CUDA graph does not support LoRA")

        return self

    def _kv_cache_estimation_runs(self) -> bool:
        """Whether the executor will profile a forward to size the KV pool.

        Mirrors the config-time-knowable conditions of
        ``KvCacheCreator.try_prepare_estimation``: the
        ``TRTLLM_SKIP_KV_CACHE_ESTIMATION`` env var, a VANILLA target
        attention backend, and context parallelism other than Ulysses or aggregated
        Helix all skip estimation.
        Encoder-decoder targets also skip it but are only known from the
        model config at load time; they are treated as estimating here,
        which errs toward the looser arena budget.
        """
        if os.environ.get("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "0") == "1":
            return False
        if self.attn_backend == "VANILLA":
            return False
        if self.context_parallel_size > 1 and self.cp_config is not None:
            if self.cp_config.cp_type == CpType.ULYSSES:
                return True
            # Estimation profiles aggregated Helix only; disaggregated Helix
            # sizes the pool by fraction.
            is_disagg = (self.cache_transceiver_config is not None
                         and self.cache_transceiver_config.backend is not None)
            if self.cp_config.cp_type != CpType.HELIX or is_disagg:
                return False
        return True

    def _dflash_helix_sampling_layout(self) -> bool:
        return (self.context_parallel_size > 1 and self.cp_config is not None
                and self.cp_config.cp_type == CpType.HELIX
                and self.tensor_parallel_size == 1
                and not self.enable_attention_dp)

    def _validate_dflash_target(self, config: "ModelConfig") -> None:
        """Check sampling and the drafter's context budget after the target is resolved."""
        spec = config.spec_config
        if not isinstance(spec, (DFlashDecodingConfig, DSparkDecodingConfig)):
            return

        from tensorrt_llm._torch.pyexecutor.runtime_hooks import \
            class_runtime_hooks

        target = config.modeling_v2_target
        dflash_policy = class_runtime_hooks(target).dflash_policy
        if isinstance(spec, DSparkDecodingConfig):
            if spec.context_kv_only:
                from tensorrt_llm._torch.pyexecutor._util import _disagg_role

                if not dflash_policy.supports_context_kv_only:
                    name = target.__name__ if target is not None else "the default target"
                    raise ValueError(
                        f"DSpark context_kv_only is not supported by {name}. "
                        "Unset speculative_config.context_kv_only.")
                if _disagg_role(self) != "context":
                    raise ValueError(
                        "DSpark context_kv_only requires a disaggregated context server. "
                        "Unset speculative_config.context_kv_only on generation servers."
                    )
            if self.context_parallel_size <= 1 or not spec.use_rejection_sampling:
                return
            mla = standalone_mla = False
            sampled_helix = (self.cp_config is not None
                             and self.cp_config.cp_type == CpType.HELIX
                             and not spec.draft_is_embedded_in_target)
        else:
            mla = _is_mla_dflash_drafter(
                _draft_checkpoint_config(spec.speculative_model))
            standalone_mla = mla and not spec._use_shared_kv_cache
            sampled_helix = standalone_mla and self._dflash_helix_sampling_layout(
            )

        if (self.context_parallel_size > 1 and spec.use_rejection_sampling
                and not (sampled_helix
                         and dflash_policy.supports_helix_rejection_sampling)):
            if "use_rejection_sampling" in spec.model_fields_set:
                raise ValueError(
                    "use_rejection_sampling=True is not supported for this configuration: "
                    f"context parallelism is active and the target does not support sampled {spec.decoding_type}."
                )
            spec.use_rejection_sampling = False

        if mla:
            from tensorrt_llm._torch.pyexecutor._util import is_disagg_enabled

            uses_pages = dflash_policy.uses_paged_context
            paged = (standalone_mla
                     and self.kv_cache_config.use_kv_cache_manager_v2 is True
                     and uses_pages is not None and uses_pages(
                         config.mapping,
                         is_disagg_enabled(self.cache_transceiver_config)))
            self._validate_dflash_ctx_budget(uses_paged_context=paged,
                                             spec_config=spec)

    def _validate_dflash_ctx_budget(
            self,
            memory_budget_bytes: Optional[int] = None,
            *,
            uses_paged_context: Optional[bool] = None,
            spec_config: Optional[DFlashDecodingConfig] = None) -> None:
        """Fail at config time on DFlash setups that would die late.

        Delegates to ``validate_dflash_ctx_buffer_budget``: the token-budget
        rule (``max_batch_size * (1 + max_draft_len) <= max_num_tokens``) and
        the pooled-context K/V buffer fit, both of which otherwise fail only
        once the model is loaded and the first forward runs.

        The buffer budget depends on when the arena is allocated relative to
        the KV-cache pool (``_kv_cache_estimation_runs``). With estimation
        (the default) the arena is allocated inside the estimation forward,
        before the pool is sized, so it must fit the device total less the
        runtime overhead, the estimated per-rank weight footprint (checkpoint
        shard bytes on disk divided across TP x PP ranks) and a reserve for
        activations and CUDA graphs; ``free_gpu_memory_fraction`` bounds the
        pool that is sized afterwards, not the arena. With estimation skipped
        the pool commits first as ``free_gpu_memory_fraction`` of the
        post-load memory, and the arena gets ``(1 - fraction)`` of that. See
        ``derive_dflash_ctx_memory_budget_bytes`` for both forms. The check
        is only enforced when the KV pool is sized by fraction (an explicit
        ``kv_cache_config.max_tokens`` cap can leave more headroom than the
        fraction implies) and when a CUDA device is visible.
        ``memory_budget_bytes`` overrides the derivation (tests).
        """
        from tensorrt_llm._torch.pyexecutor.scheduler.gen_preemption import \
            unsupported_headroom_reason
        from tensorrt_llm._torch.speculative.dflash import (
            derive_dflash_ctx_memory_budget_bytes,
            estimate_checkpoint_weight_bytes, validate_dflash_ctx_buffer_budget)

        spec_cfg: DFlashDecodingConfig = spec_config if spec_config is not None else self.speculative_config

        # Token budget: max_batch_size * (1 + max_draft_len) must fit
        # max_num_tokens or the config corrupts memory at engine init. Under
        # the stock defaults (max_batch_size=2048, max_num_tokens=8192) this is
        # violated for any max_draft_len >= 4, so a plain
        # DFlashDecodingConfig(max_draft_len=7) would fail at construction.
        # When max_batch_size was not set explicitly, clamp it to what fits and
        # warn; an explicitly-set max_batch_size is left to hard-fail in the
        # validator below rather than silently overridden.
        K = spec_cfg.max_draft_len
        if (self.max_num_tokens is not None and self.max_batch_size is not None
                and "max_batch_size" not in self.model_fields_set):
            tokens_per_req = 1 + K
            if self.max_batch_size * tokens_per_req > self.max_num_tokens:
                clamped = self.max_num_tokens // tokens_per_req
                if clamped >= 1:
                    logger.warning(
                        f"DFlash: max_batch_size ({self.max_batch_size}) x (1 "
                        f"+ max_draft_len ({K})) exceeds max_num_tokens "
                        f"({self.max_num_tokens}); clamping max_batch_size to "
                        f"{clamped}. Set max_num_tokens explicitly to raise "
                        "it.")
                    self.max_batch_size = clamped
                # clamped < 1 means not even one request fits; leave
                # max_batch_size so the validator below raises with the
                # actionable token-budget message.

        draft_config = _draft_checkpoint_config(spec_cfg.speculative_model)

        arena_before_pool = self._kv_cache_estimation_runs()
        # The target decides where MLA context lives. Until routing, only check
        # the token budget for an MLA drafter. A pooled target checks both here.
        if (spec_cfg.skip_ctx_buffer_budget_check or uses_paged_context
                or (uses_paged_context is None
                    and _is_mla_dflash_drafter(draft_config))):
            memory_budget_bytes = None
        elif memory_budget_bytes is None:
            kv_fraction = self.kv_cache_config.free_gpu_memory_fraction
            if (kv_fraction is not None
                    and self.kv_cache_config.max_tokens is None
                    and torch.cuda.is_available()):
                total = torch.cuda.get_device_properties(0).total_memory
                per_rank_weight_bytes = None
                checkpoint_bytes = estimate_checkpoint_weight_bytes(
                    str(self.model))
                if checkpoint_bytes is not None:
                    weight_shards = max(
                        1,
                        self.tensor_parallel_size * self.pipeline_parallel_size)
                    per_rank_weight_bytes = checkpoint_bytes // weight_shards
                memory_budget_bytes = derive_dflash_ctx_memory_budget_bytes(
                    total,
                    kv_fraction,
                    per_rank_weight_bytes,
                    arena_before_pool=arena_before_pool)

        validate_dflash_ctx_buffer_budget(
            max_batch_size=self.max_batch_size,
            max_num_tokens=self.max_num_tokens,
            max_seq_len=self.max_seq_len,
            max_draft_len=spec_cfg.max_draft_len,
            attention_backend=spec_cfg.attention_backend,
            draft_config=draft_config,
            tp_size=self.tensor_parallel_size,
            memory_budget_bytes=memory_budget_bytes,
            arena_before_pool=arena_before_pool,
            gen_preemption_enabled=(self.scheduler_config.gen_preemption.enabled
                                    and unsupported_headroom_reason(
                                        self.scheduler_config.gen_preemption,
                                        self) is None),
            seq_slot_micro_batches=self.pipeline_parallel_size,
        )

    @model_validator(mode="after")
    def validate_speculative_config(self):
        sparse = self.sparse_attention_config
        if isinstance(sparse, _SparseKvCacheOffloadConfigMixin
                      ) and self.speculative_config is None:
            factor = sparse.kv_cache_offload_config.gpu_cache_factor
            if factor is not None and factor < 1:
                raise ValueError(
                    "gpu_cache_factor below 1 requires MTP with draft length >= 1."
                )
        if self.speculative_config:
            # AUTO resolves after the checkpoint is loaded. The cache manager validates
            # that resolved mode before allocating any offload buffers.
            if (isinstance(sparse, _SparseKvCacheOffloadConfigMixin)
                    and sparse.enable_kv_cache_offload and not isinstance(
                        self.speculative_config, AutoDecodingConfig)):
                error = sparse_offload_speculation_error(
                    self.speculative_config,
                    allow_speculation=isinstance(sparse,
                                                 DeepSeekSparseAttentionConfig),
                    max_batch_size=self.max_batch_size)
                if error:
                    raise ValueError(error)
            if not self.speculative_config.supports_backend(self.backend):
                raise ValueError(
                    f"Speculation type {self.speculative_config.decoding_type} does not "
                    f"support backend {self.backend}")

            if isinstance(self.speculative_config, NGramDecodingConfig):
                logger.warning_once(
                    "NGramDecodingConfig (decoding_type 'NGram') is deprecated "
                    "and will be removed in January 2027. Use SADecodingConfig "
                    "(decoding_type 'SA', suffix automaton speculative "
                    "decoding) instead.",
                    key="deprecated_ngram_decoding_config")
            elif isinstance(self.speculative_config,
                            UserProvidedDecodingConfig):
                logger.warning_once(
                    "UserProvidedDecodingConfig (decoding_type "
                    "'User_Provided') is deprecated and will be removed in "
                    "January 2027.",
                    key="deprecated_user_provided_decoding_config")

            # If user passed decoding_type: Eagle on pytorch, convert to Eagle3 with warning
            if type(self.speculative_config) is EagleDecodingConfig:
                logger.warning(
                    "speculative_config.decoding_type 'Eagle' is not supported on the PyTorch backend; only 'Eagle3' is supported. "
                    "'Eagle' is treated as 'Eagle3' for backward compatibility. "
                    "EAGLE (v1/v2) draft checkpoints are incompatible with Eagle3—use an Eagle3 draft model."
                )
                # Convert EagleDecodingConfig to Eagle3DecodingConfig
                eagle_data = self.speculative_config.model_dump(
                    exclude={"decoding_type"})
                self.speculative_config = Eagle3DecodingConfig(**eagle_data)

            if isinstance(self.speculative_config, DSparkDecodingConfig):
                spec_cfg = self.speculative_config
                if not spec_cfg.max_draft_len:
                    raise ValueError("DSpark max_draft_len must be > 0; got "
                                     f"{spec_cfg.max_draft_len}")
                from .._torch.models.checkpoints.dspark_config import \
                    resolve_dspark_checkpoint
                resolve_dspark_checkpoint(spec_cfg, self.model)
                # Helix needs the resolved checkpoint before it reads the
                # cached draft type. An implicit draft uses the target's mtp.* weights.
                if spec_cfg.speculative_model is None:
                    spec_cfg.speculative_model = self.model
                    if not spec_cfg.draft_is_embedded_in_target:
                        raise ValueError(
                            "speculative_config.speculative_model is unset, "
                            "which means 'load the draft from the target "
                            "checkpoint', but the target has no mtp.* draft "
                            "weights. Point speculative_model at a standalone "
                            "DSpark drafter checkpoint directory.")

            if self.speculative_config.use_rejection_sampling:
                # Supported paths: Eagle3 one-model, MTP-Eagle one-model,
                # vanilla MTP, PARD, DFlash, DraftTarget one-model. Classify by
                # spec-dec mode; MTP-Eagle one-model shares the Eagle3 one-model
                # worker/metadata/sampler, so it rides the same unified
                # production/acceptance path.
                #
                # Every supported path runs a neural draft head that yields a
                # per-token proposal distribution q(x). Rejection sampling needs
                # q to form min(1, p/q) and the (p - q)+ residual correction, so
                # retrieval-based drafters that emit only token ids with no q are
                # excluded: NGram is simply absent from this whitelist, and SA
                # (sa_config) is rejected below via rs_sa_active.
                from tensorrt_llm._torch.speculative.interface import \
                    SpeculativeDecodingMode as TorchSpeculativeDecodingMode

                spec_mode = self.speculative_config.spec_dec_mode
                is_supported = (isinstance(self.speculative_config,
                                           Eagle3DecodingConfig)
                                or spec_mode == TorchSpeculativeDecodingMode.MTP
                                or spec_mode.is_mtp_eagle_one_model()
                                or spec_mode.is_pard() or spec_mode.is_dflash()
                                or spec_mode.is_dspark()
                                or spec_mode.is_draft_target_one_model())

                # Combinations that break the proposal-distribution invariant.
                # SA is gated for every method; relaxed / parallel / guided gates
                # apply only to the newly wired methods (vanilla MTP, PARD,
                # DFlash, DraftTarget one-model).
                is_new_rejection_method = (
                    spec_mode == TorchSpeculativeDecodingMode.MTP
                    or spec_mode.is_pard() or spec_mode.is_dflash()
                    or spec_mode.is_dspark()
                    or spec_mode.is_draft_target_one_model())
                # Plain tensor parallelism is supported (the draft path
                # all-gathers vocab-sharded draft logits before rejection, see
                # SpecWorkerBase.maybe_gather_sharded_draft_logits).
                # Attention DP is supported: each rank holds full-vocab draft
                # logits for its own requests (the LM-head-TP fast path is
                # bypassed for advanced sampling, and is_all_greedy_sample is
                # group-synchronized so the LM-head-TP group's collectives stay
                # uniform -- see SpecMetadata.group_all_greedy_sample). Only
                # context parallelism remains gated.
                # The resolved Helix target decides whether its standalone DFlash/DSpark
                # worker can verify vocabulary shards. A hub drafter may still be unresolved.
                defer_helix = False
                if spec_mode.is_dflash() and self._dflash_helix_sampling_layout(
                ):
                    draft = _draft_checkpoint_config(
                        self.speculative_config.speculative_model)
                    defer_helix = draft is None or _is_mla_dflash_drafter(draft)
                elif (isinstance(self.speculative_config, DSparkDecodingConfig)
                      and self.modeling_v2 != "off"
                      and self.context_parallel_size > 1
                      and self.cp_config is not None
                      and self.cp_config.cp_type == CpType.HELIX):
                    defer_helix = not self.speculative_config.draft_is_embedded_in_target
                rs_parallel_active = self.context_parallel_size > 1 and not defer_helix
                # Guided decoding is allowed with rejection sampling for DSpark
                # only. Its verification runs against the grammar-masked target,
                # which keeps rejection sampling lossless for any draft
                # distribution q, and its workers sample the draft block
                # unmasked and roll the grammar matcher back after
                # verification; unit tests cover both workers. PARD, DFlash
                # and the other methods stay gated: nothing covers their
                # guided path with rejection sampling yet, and lifting the
                # gate for them is a follow-up.
                rs_guided_active = (self.guided_decoding_backend is not None
                                    and not spec_mode.is_dspark())
                rs_sa_active = getattr(self.speculative_config, "sa_config",
                                       None) is not None
                rs_relaxed_active = getattr(
                    self.speculative_config,
                    "use_relaxed_acceptance_for_thinking", False)
                # Eagle3 dynamic-tree rejection records at most kMaxTriedPerLevel
                # (=32, cpp/.../speculativeDecoding/dynamicTreeKernels.cu) tried
                # siblings per level; dynamic_tree_max_topK > 32 yields a wrong
                # correction distribution, so cap supported topK at 32.
                _DYNAMIC_TREE_REJECTION_MAX_TOPK = 32
                rs_dynamic_tree_active = getattr(self.speculative_config,
                                                 "use_dynamic_tree", False)
                tree_topk = None
                if rs_dynamic_tree_active:
                    tree_config: EagleDecodingConfig | MTPDecodingConfig = self.speculative_config
                    tree_topk = tree_config.dynamic_tree_max_topK
                rs_dynamic_tree_topk_unsupported = ((
                    tree_topk or 0) > _DYNAMIC_TREE_REJECTION_MAX_TOPK)
                mtp_unsupported_combo = (
                    rs_sa_active or rs_dynamic_tree_topk_unsupported
                    or (is_new_rejection_method and
                        (rs_relaxed_active or rs_parallel_active
                         or rs_guided_active)))

                if not is_supported or mtp_unsupported_combo:
                    # Explicit opt-in raises; a default-inherited value is
                    # silently disabled for backward compatibility.
                    explicitly_set = "use_rejection_sampling" in \
                        self.speculative_config.model_fields_set
                    if explicitly_set:
                        reasons = []
                        if not is_supported:
                            reasons.append(
                                f"spec mode {spec_mode.name} is not a supported "
                                "rejection-sampling path (supported: the Eagle3 "
                                "one-model path, vanilla MTP, PARD, DFlash, DSpark, and "
                                "DraftTarget one-model)")
                        if rs_sa_active:
                            reasons.append("SA (sa_config) is active")
                        if rs_dynamic_tree_topk_unsupported:
                            reasons.append(
                                "dynamic_tree_max_topK="
                                f"{tree_topk}"
                                " exceeds the dynamic-tree rejection kernel limit "
                                f"of {_DYNAMIC_TREE_REJECTION_MAX_TOPK} tried "
                                "siblings per level")
                        if is_new_rejection_method:
                            if rs_relaxed_active:
                                reasons.append(
                                    "relaxed-thinking acceptance is enabled")
                            if rs_parallel_active:
                                reasons.append(
                                    "context parallelism is active (the draft "
                                    "path resolves only the global argmax, "
                                    "not full distributions)")
                            if rs_guided_active:
                                reasons.append("guided decoding is enabled")
                        raise ValueError(
                            "use_rejection_sampling=True is not supported for "
                            f"this configuration: {'; '.join(reasons)}.")
                    self.speculative_config.use_rejection_sampling = False
                elif self.speculative_config.use_rejection_sampling:
                    # The one-model spec workers require FlashInfer, which the
                    # advanced sampling modes other than FULL sample through;
                    # fail fast if it is missing.
                    from tensorrt_llm._torch.flashinfer_utils import \
                        IS_FLASHINFER_AVAILABLE
                    if not IS_FLASHINFER_AVAILABLE:
                        raise ValueError(
                            "use_rejection_sampling=True requires FlashInfer, "
                            "which is not available in this environment. "
                            "Install flashinfer-python or set "
                            "use_rejection_sampling=False.")
                # The enabled paths (Eagle3, vanilla MTP, PARD, DFlash,
                # DraftTarget one-model) share the SpecMetadata slot-indexed
                # dispatch.

            if isinstance(self.speculative_config, PARDDecodingConfig):
                assert self.speculative_config.max_draft_len > 0, "PARD max_draft_len must be > 0"

            if isinstance(self.speculative_config, DFlashDecodingConfig):
                if (self.cache_transceiver_config is not None
                        and self.cache_transceiver_config.backend is not None):
                    # The transceiver moves the target KV cache, but the
                    # drafter's context is built from target hidden states
                    # during prefill and is not transferred with it, so a
                    # generation server drafts without the prompt. Drafts are
                    # verified against the target, so this costs acceptance
                    # rather than correctness: warn, do not reject.
                    logger.warning(
                        "DFlash acceptance is degraded under disaggregated "
                        "serving: the cache transceiver moves the target KV "
                        "cache, but the drafter's context is built during "
                        "prefill and is not transferred, so a generation "
                        "server drafts without the prompt context. Output is "
                        "unaffected; expect a lower acceptance rate than the "
                        "same configuration run aggregated.")
                assert self.speculative_config.max_draft_len > 0, "DFlash max_draft_len must be > 0"
                # A Hugging Face repo id is not readable yet: both calls below
                # then run without the drafter's config.json (the budget check
                # covers only the token budget), and CachedModelLoader repeats
                # both after the drafter is downloaded.
                self.speculative_config.resolve_from_checkpoint()
                self._validate_dflash_ctx_budget()

            if isinstance(self.speculative_config, DSparkDecodingConfig):
                spec_cfg = self.speculative_config
                # Warm the embedded-vs-standalone probe here, while we are in
                # the main process and the checkpoint path is known local. The
                # flag then travels with the config, so no rank repeats the
                # filesystem read and nothing probes at forward time.
                if (spec_cfg.draft_is_embedded_in_target
                        and spec_cfg.use_ancestral_draft_sampling):
                    raise ValueError(
                        "use_ancestral_draft_sampling=True is not supported with a "
                        "drafter embedded in the target checkpoint.")
                spec_cfg.resolve_draft_config_fields()
                if spec_cfg.block_size is None:
                    spec_cfg.block_size = spec_cfg.max_draft_len
                    spec_cfg._block_size_defaulted = True
                if spec_cfg.block_size <= 0:
                    raise ValueError(
                        "DSpark block_size must be greater than zero")
                if spec_cfg.block_size != spec_cfg.max_draft_len:
                    raise ValueError(
                        "DSpark block_size must equal max_draft_len; got "
                        f"block_size={spec_cfg.block_size} and "
                        f"max_draft_len={spec_cfg.max_draft_len}")
                # Before the KV cache managers read it: an unresolved None
                # means a full re-prefill there. A hub repo id resolves after
                # download (resolve_from_checkpoint).
                spec_cfg.resolve_context_recompute_tail(self.trust_remote_code)
                if spec_cfg.enable_confidence_scheduling:
                    self._validate_dspark_confidence_environment()

            if isinstance(self.speculative_config, SADecodingConfig):
                pool_size = self.speculative_config.global_pool_size
                if pool_size is not None and self.max_batch_size is not None:
                    if pool_size < self.max_batch_size:
                        raise ValueError(
                            f"global_pool_size ({pool_size}) must be >= "
                            f"max_batch_size ({self.max_batch_size})")

            if isinstance(self.speculative_config,
                          SaveHiddenStatesDecodingConfig):
                logger.warning(
                    "SaveHiddenStatesDecodingConfig is active, setting max_batch_size to 1, disabling overlap scheduler, and setting cuda_graph_config to None"
                )
                self.max_batch_size = 1
                self.disable_overlap_scheduler = True
                self.cuda_graph_config = None
                self.speculative_config.max_draft_len = 1
            elif isinstance(self.speculative_config, DraftTargetDecodingConfig):
                assert self.speculative_config.max_draft_len > 0
                assert self.speculative_config.speculative_model is not None, "Draft model must be specified."

            # If speculative_config.draft_len_schedule is provided, cuda_graph_config.enable_padding is automatically set to True.
            # Also we add the draft_len_schedule keys into batch_sizes for better cuda graph coverage in dynamic draft length.
            if (self.cuda_graph_config is not None
                    and self.speculative_config.draft_len_schedule is not None):
                if not self.cuda_graph_config.enable_padding:
                    logger.info(
                        "Automatically enabling cuda_graph_config.enable_padding "
                        "because draft_len_schedule is set.")
                    self.cuda_graph_config.enable_padding = True
                self.cuda_graph_config.batch_sizes = CudaGraphConfig._merge_schedule_keys(
                    self.cuda_graph_config.batch_sizes,
                    self.speculative_config.draft_len_schedule)
                logger.debug(
                    f"draft_len_schedule keys added to cuda_graph_config.batch_sizes, current batch_sizes: {self.cuda_graph_config.batch_sizes}"
                )

        else:
            self.decoding_config = None

        return self

    @model_validator(mode="after")
    def validate_cuda_graph_sampling_variants(self) -> 'TorchLlmArgs':
        """Reject sampling variants that these arguments already rule out."""
        variants = getattr(self.cuda_graph_config, "sampling_variants", None)
        if variants is None:
            return self
        spec_config = self.speculative_config
        # AUTO becomes suffix-automaton decoding, a one-engine mode, when the executor starts.
        if spec_config is None or not (
                isinstance(spec_config, AutoDecodingConfig)
                or spec_config.spec_dec_mode.use_one_engine()):
            raise ValueError(
                "cuda_graph_config.sampling_variants applies to one-engine "
                "speculative decoding only")
        if getattr(spec_config, "enable_confidence_scheduling", False):
            raise ValueError(
                "cuda_graph_config.sampling_variants does not apply with confidence "
                "scheduling, which plans each step's CUDA graph before the step's "
                "sampling variant is known")
        if "temperature_only" not in variants:
            return self
        from tensorrt_llm._torch.speculative.interface import \
            supports_sharded_target_sampling

        # An embedded DSpark draft samples temperature-only target tokens without PP:
        # from vocabulary shards (TP > 1 or ADP with enable_lm_head_tp_in_adp) or from a
        # replicated BF16 head via the fused Blackwell Gumbel-Max epilogue.
        dspark_temperature = False
        if spec_config.spec_dec_mode.is_dspark():
            dspark_config: DSparkDecodingConfig = spec_config
            dspark_temperature = (dspark_config.draft_is_embedded_in_target
                                  and self.pipeline_parallel_size == 1)
        # Batches never select temperature_only with rejection sampling,
        # penalties or a watermark.
        if (spec_config.use_rejection_sampling or spec_config.enable_penalty
                or self.watermark_config is not None
                or not (dspark_temperature or supports_sharded_target_sampling(
                    spec_config,
                    types.SimpleNamespace(
                        tp_size=self.tensor_parallel_size,
                        enable_attention_dp=self.enable_attention_dp)))):
            raise ValueError(
                "cuda_graph_config.sampling_variants lists 'temperature_only', which "
                "needs MTP-Eagle one-model decoding with tensor parallelism and without "
                "attention DP or relaxed acceptance, or an embedded DSpark draft without "
                "pipeline parallelism, and no rejection sampling, penalties or watermark_config"
            )
        return self

    @model_validator(mode="after")
    def validate_executor_runtime_config(self) -> 'TorchLlmArgs':
        config = self.executor_runtime_config
        if config is None:
            return self
        if ((config.stage_responses or config.rank0_io_gate_ms)
                and (self.disable_overlap_scheduler
                     or self.pipeline_parallel_size > 1)):
            logger.warning("stage_responses and rank0_io_gate_ms require the "
                           "overlap scheduler and pipeline_parallel_size=1.")
        if config.packed_postproc and (not self.enable_attention_dp
                                       or not self.num_postprocess_workers):
            logger.warning("packed_postproc requires attention DP and IPC "
                           "postprocessing workers on the MPI worker.")
        if self.orchestrator_type == "ray" and (config.rank0_io_gate_ms
                                                or config.packed_postproc):
            logger.warning(
                "rank0_io_gate_ms and packed_postproc require an MPI worker.")
        return self

    @model_validator(mode="after")
    def validate_early_first_token_response(self) -> 'TorchLlmArgs':
        if not self.enable_early_first_token_response:
            return self
        if self.disable_overlap_scheduler:
            logger.warning(
                "enable_early_first_token_response is relevant only when the "
                "overlap scheduler is enabled; disabling it because "
                "disable_overlap_scheduler is True.")
            self.enable_early_first_token_response = False
            return self
        is_disagg = (self.cache_transceiver_config is not None
                     and self.cache_transceiver_config.backend is not None)
        if is_disagg:
            logger.warning(
                "enable_early_first_token_response is supported only for "
                "aggregated workloads; disabling it because "
                "cache_transceiver_config is configured.")
            self.enable_early_first_token_response = False
        return self

    @field_validator("checkpoint_format", mode="before")
    @classmethod
    def convert_checkpoint_format(
            cls, value: CheckpointFormat | str | None
    ) -> CheckpointFormat | str | None:
        if isinstance(value, str):
            try:
                return CheckpointFormat(value)
            except ValueError:
                # Custom loader registrations can define additional formats.
                return value
        return value

    @model_validator(mode="after")
    def validate_checkpoint_format(self):
        if self.checkpoint_format is not None and self.checkpoint_loader is not None:
            logger.warning(
                "checkpoint_format and checkpoint_loader are both provided, "
                "checkpoint_loader will be ignored.")
            self.checkpoint_loader = None

        if self.checkpoint_format is None and self.checkpoint_loader is None:
            logger.info(
                "neither checkpoint_format nor checkpoint_loader were provided, "
                "checkpoint_format will be set to HF.")
            self.checkpoint_format = CheckpointFormat.HF

        # Older Beam recipes named the former checkpoint loader explicitly.
        if self.checkpoint_format == "beam_nvfp4":
            if self.modeling_v2 != "require":
                raise ValueError(
                    "Beam NVFP4 checkpoint loading requires modeling_v2='require'"
                )
            self.checkpoint_format = CheckpointFormat.HF
        return self

    # NOTE: `validate_checkpoint_format()` must be placed before this function, as this
    # function depends on the default checkpoint_format that it resolves.
    # The order is enforced when Pydantic runs after-validators.
    @model_validator(mode="after")
    def validate_model_streamer_config(self) -> 'TorchLlmArgs':
        if self.checkpoint_io_policy != CheckpointIOPolicy.MODEL_STREAMER:
            return self
        if self.load_format != LoadFormat.AUTO:
            raise ValueError(
                "checkpoint_io_policy='model_streamer' requires load_format='AUTO'"
            )
        if self.checkpoint_loader is not None or self.checkpoint_format != CheckpointFormat.HF:
            raise ValueError(
                "checkpoint_io_policy='model_streamer' requires the built-in HF "
                "checkpoint loader (checkpoint_format='HF')")
        if self.is_partial_model_loading:
            raise ValueError(
                "checkpoint_io_policy='model_streamer' does not support partial model loading"
            )
        return self

    @model_validator(mode="after")
    def validate_mx_config(self) -> 'TorchLlmArgs':
        # When MX is the active checkpoint format and the user did not
        # explicitly set ``mx_config.server_url``, honor the ``MODEL_EXPRESS_URL``
        # env var that the upstream ``modelexpress`` library reads. This
        # lets orchestrators configure MX via the environment while keeping
        # the resolved value visible on ``llm_args.mx_config.server_url``.
        if self.checkpoint_format == CheckpointFormat.MX and self.mx_config.server_url is None:
            env_url = os.environ.get("MODEL_EXPRESS_URL")
            if env_url:
                logger.info(
                    "mx_config.server_url not set; using MODEL_EXPRESS_URL=%s "
                    "from environment.", env_url)
                self.mx_config.server_url = env_url

        if self.mx_config.server_url is not None and self.checkpoint_format != CheckpointFormat.MX:
            logger.warning(
                "mx_config.server_url is set but checkpoint_format is '%s', not "
                "'MX'. The MX config will be ignored. Set "
                "checkpoint_format='MX' to enable MX P2P weight transfer.",
                self.checkpoint_format)
        return self

    @model_validator(mode="after")
    def validate_gms_config(self) -> 'TorchLlmArgs':
        """Warn when GMS settings are provided without enabling GMS load.

        Catches the most common misconfiguration: a user customizes
        :attr:`gms_config` (e.g. sets a custom ``socket_path`` or
        ``mode``) but forgets to set ``load_format='GMS'``, in which
        case the entire GMS config is silently ignored. We emit a
        warning so the user notices at config time instead of
        debugging "why are my workers not zero-copy sharing weights?"
        afterwards.

        Detection is by deviation from defaults: any of
        ``socket_path != None``, ``mode != 'auto'``, or
        ``tag != 'weights'`` triggers the warning when
        ``load_format != LoadFormat.GMS``. This is intentionally a
        warning (not an error) so callers that pre-populate config
        objects from templates aren't broken.

        Returns:
            ``self`` (Pydantic ``model_validator`` contract).
        """
        gms_config_is_non_default = (self.gms_config.socket_path is not None
                                     or self.gms_config.mode != "auto"
                                     or self.gms_config.tag != "weights")
        if gms_config_is_non_default and self.load_format != LoadFormat.GMS:
            load_format: LoadFormat = self.load_format
            logger.warning(
                "gms_config is set but load_format is '%s', not 'GMS'. "
                "The GMS config will be ignored. Set load_format='GMS' to "
                "enable GPU Memory Service.", load_format.name)
        return self

    @model_validator(mode="after")
    def validate_gms_locality_domain_compat(self) -> 'TorchLlmArgs':
        """Reject localized weights that cannot be shared through the GMS pool."""
        if self.load_format == LoadFormat.GMS and self.enable_locality_domains:
            raise ValueError(
                "LoadFormat.GMS is incompatible with enable_locality_domains=True. "
                "Localized weights are allocated outside the shared GMS pool. "
                "Disable enable_locality_domains or use LoadFormat.AUTO.")
        return self

    @model_validator(mode="after")
    def validate_gms_moe_compat(self) -> 'TorchLlmArgs':
        """Reject GMS when MoE load balancing owns extra device state.

        Load-balancer state is currently allocated after GMS commits its
        shared layout, so read-only peers cannot safely restore that state.
        """
        if (self.load_format == LoadFormat.GMS and self.moe_config is not None
                and self.moe_config.load_balancer is not None):
            raise ValueError(
                "LoadFormat.GMS is incompatible with moe_config.load_balancer "
                "because load-balancer device state is not included in the "
                "committed GMS layout. Disable moe_config.load_balancer or "
                "use LoadFormat.AUTO.")
        return self

    @model_validator(mode="after")
    def validate_load_balancer(self) -> 'TorchLlmArgs':
        self.moe_config.load_balancer = _resolve_load_balancer_config(
            self.moe_config.load_balancer)
        self.moe_config.resolve_load_balancer_compatibility()
        return self

    @model_validator(mode="after")
    def validate_per_layer_dynamic_eplb_cuda_graph(self) -> 'TorchLlmArgs':
        """Restrict CUDA graphs with per-layer dynamic EPLB.

        Decode CUDA graphs are off. Prefill graphs must be breakable, whose
        eager breaks leave the MoE layers in captured segments. A planner whose
        layers join them through the parent MoE graph (HALO-Q) needs its fixed
        capture bucket under attention DP. HALO-R's layer calls hand the device
        a constant READY value and route target, so it needs neither.
        """
        load_balancer = self.moe_config.load_balancer
        if not isinstance(load_balancer, MoePerLayerDynamicLoadBalancerConfig):
            return self
        if self.prefill_cuda_graph_backend == PrefillCudaGraphBackend.PIECEWISE:
            raise ValueError(
                "per-layer dynamic EPLB does not support piecewise prefill CUDA graphs"
            )
        if self.prefill_cuda_graph_backend == PrefillCudaGraphBackend.BREAKABLE:
            from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb.registry import \
                PER_LAYER_DYNAMIC_PLANNERS
            planner = PER_LAYER_DYNAMIC_PLANNERS[load_balancer.planner]
            if not planner.supports_breakable_prefill_cuda_graphs:
                capturable_planners = " or ".join(
                    f"planner='{name}'"
                    for name, spec in PER_LAYER_DYNAMIC_PLANNERS.items()
                    if spec.supports_breakable_prefill_cuda_graphs)
                raise ValueError(
                    "per-layer dynamic EPLB does not support breakable prefill "
                    f"CUDA graphs except with {capturable_planners}")
            bucket = _PER_LAYER_DYNAMIC_EPLB_PREFILL_CAPTURE_TOKENS
            if planner.uses_parent_moe_graph and (
                    self.prefill_capture_num_tokens != [bucket]
                    or not self.enable_attention_dp):
                raise ValueError(
                    "per-layer dynamic EPLB with breakable prefill requires "
                    f"prefill_capture_num_tokens=[{bucket}] and enable_attention_dp=True"
                )
        if self.cuda_graph_config is not None:
            logger.warning(
                "per-layer dynamic EPLB does not support decode CUDA "
                "graphs; setting cuda_graph_config to None.")
            self.cuda_graph_config = None
        return self

    @model_validator(mode='after')
    def sync_quant_config_with_kv_cache_config_dtype(self) -> 'TorchLlmArgs':
        if self.kv_cache_config is None:
            return self

        assert self.quant_config is not None
        if self.kv_cache_config.dtype == "auto":
            return self
        elif self.kv_cache_config.dtype in ('fp8', 'fp8_ds_mla',
                                            'mixed_nvfp4_fp8'):
            self.quant_config.kv_cache_quant_algo = QuantAlgo.FP8
        elif self.kv_cache_config.dtype == 'nvfp4':
            self.quant_config.kv_cache_quant_algo = QuantAlgo.NVFP4
        elif self.kv_cache_config.dtype in ('mixed_nvfp4_float16',
                                            'mixed_nvfp4_bfloat16'):
            # The first/last tokens stay in the model dtype: no KV quantization.
            self.quant_config.kv_cache_quant_algo = None
        else:
            logger.warning(
                f"Cannot sync quant_config.kv_cache_quant_algo with kv_cache_config.dtype of {self.kv_cache_config.dtype}, "
                "please update the validator")

        return self

    @model_validator(mode='after')
    def validate_helix_tokens_per_block(self) -> 'TorchLlmArgs':
        """Validate that cp_config.tokens_per_block matches kv_cache_config.tokens_per_block when HELIX parallelism is active."""
        if self.context_parallel_size == 1 or self.cp_config is None:
            return self

        cp_type = self.cp_config.cp_type
        if cp_type == CpType.HELIX:
            cp_tokens_per_block = self.cp_config.tokens_per_block
            if cp_tokens_per_block is not None:
                kv_tokens_per_block = self.kv_cache_config.tokens_per_block
                assert cp_tokens_per_block == kv_tokens_per_block, (
                    f"When HELIX parallelism is active, cp_config.tokens_per_block ({cp_tokens_per_block}) "
                    f"must match kv_cache_config.tokens_per_block ({kv_tokens_per_block})."
                )

        return self

    @model_validator(mode='after')
    def validate_cp_type_with_context_parallelism(self) -> 'TorchLlmArgs':
        """Check the CP layout. Model selection determines which models implement Ulysses."""
        if self.context_parallel_size <= 1:
            return self
        cp_type = self.cp_config.cp_type if self.cp_config is not None else None
        if cp_type not in (CpType.HELIX, CpType.ULYSSES):
            raise ValueError(
                f"context_parallel_size {self.context_parallel_size} requires "
                f"cp_config.cp_type HELIX or ULYSSES, got {cp_type!r}.")
        return self

    def warn_on_unstable_feature_usage(self) -> 'TorchLlmArgs':
        """Warn on unstable feature usage."""
        set_fields = self.model_dump(exclude_unset=True).keys()

        for field_name in set_fields:
            field_info = self.model_fields.get(field_name)

            if not field_info:
                continue

            status = _get_trtllm_json_schema_extra(field_info).get(
                'status', None)

            if status in ('beta', 'prototype'):
                logger.warning(
                    f"The '{field_name}' knob is a '{status}' feature. "
                    "It is not recommended for production use and may change or be removed.",
                )

        return self

    @model_validator(mode='after')
    def validate_ray_worker_extension_cls(self) -> 'TorchLlmArgs':
        if self.ray_worker_extension_cls is not None and self.orchestrator_type != "ray":
            raise ValueError(
                "ray_worker_extension_cls is only supported with orchestrator_type='ray'"
            )
        return self

    @model_validator(mode='after')
    def validate_ray_placement_config(self) -> 'TorchLlmArgs':
        if self.ray_placement_config is not None and self.orchestrator_type != "ray":
            raise ValueError(
                "ray_placement_config is only supported with orchestrator_type='ray'"
            )
        return self

    @model_validator(mode='after')
    def validate_cute_dsl_bf16(self) -> 'TorchLlmArgs':
        if (not (self.use_cute_dsl_bf16_bmm and self.use_cute_dsl_bf16_gemm)
                and self.pipeline_parallel_size > 1 and is_sm_100f()):
            logger.info("Automatically enabling CuTe DSL BF16 BMM and GEMM for "
                        "SM100/SM103/SM107 with pipeline_parallel_size > 1.")
            self.use_cute_dsl_bf16_bmm = True
            self.use_cute_dsl_bf16_gemm = True

        # Skipped without a visible GPU (attached serving frontends, CPU-only hosts).
        if ((self.use_cute_dsl_bf16_bmm or self.use_cute_dsl_bf16_gemm)
                and torch.cuda.is_available()):
            major, minor = torch.cuda.get_device_capability()
            sm = major * 10 + minor
            if sm < 100:
                raise ValueError(
                    f"use_cute_dsl_bf16_bmm and use_cute_dsl_bf16_gemm are only "
                    f"supported on SM >= 100 (Blackwell or newer), but current device has "
                    f"sm {sm}.")
        return self

    @model_validator(mode='after')
    def validate_speculative_beam_history_d2h(self) -> 'TorchLlmArgs':
        if (self.enable_speculative_beam_history_d2h
                and self.sampler_force_async_worker):
            raise ValueError(
                "enable_speculative_beam_history_d2h is incompatible with "
                "sampler_force_async_worker=True; the speculative path "
                "bypasses the sampler's async D2H worker.")
        return self

    @model_validator(mode='after')
    def validate_dwdp_launch(self) -> 'TorchLlmArgs':
        """Refuse a DWDP launch that these arguments alone rule out.

        Expert DWDP (``dwdp_config.enable_experts``) and dense DWDP
        (``dwdp_config.enable_dense``) each constrain the parallel layout and
        the execution features (``_validate_expert_dwdp_launch``,
        ``_validate_dense_dwdp_launch``), so a launch they cannot serve fails
        when its arguments are built, before any worker starts. What only a worker
        can tell (the host's peer handles, the MPI backend, the gather op, the
        MoE backend and the model) is checked when the executor is created.
        """
        config = self.dwdp_config
        if config is None:
            return self
        if config.enable_experts:
            _validate_expert_dwdp_launch(self)
        if config.enable_dense:
            _validate_dense_dwdp_launch(self)
        return self


def build_cli_config(config_name: str, **values: Any) -> BaseModel:
    """Construct a nested LLM config from its flat serving CLI options."""
    config_type = TorchLlmArgs.model_fields[config_name].annotation
    fields = SERVE_CLI_CONFIG_FIELDS[config_name]
    return config_type(**{
        fields[name]: value
        for name, value in values.items()
    })


def update_llm_args_with_extra_dict(
        llm_args: Dict,
        llm_args_dict: Dict,
        extra_llm_api_options: Optional[str] = None,
        explicit_cli_keys: Optional[Set[str]] = None) -> Dict:
    """Merge YAML overrides into a CLI-derived llm_args dict.

    If `explicit_cli_keys` is provided, those CLI flag names override any
    conflicting YAML values. CLI flags whose name does not match the
    LlmArgs field name (e.g. `--free_gpu_memory_fraction` constructs
    `kv_cache_config.free_gpu_memory_fraction`) are mapped to the nested
    field they target.

    If `explicit_cli_keys` is None, YAML wins on conflicts.
    """
    llm_args_dict = dict(llm_args_dict)

    # CLI scalar -> nested KvCacheConfig field. Callers add the CLI scalar
    # name to `explicit_cli_keys` to make it win over YAML's same-named
    # field inside `kv_cache_config:`.
    cli_to_kv_cache_field = SERVE_CLI_CONFIG_FIELDS["kv_cache_config"] | {
        "enable_block_reuse": "enable_block_reuse",
    }
    explicit_cli_keys = explicit_cli_keys or set()

    for alias, name in SERVE_CONFIG_ALIASES.items():
        if alias in llm_args_dict:
            llm_args_dict.setdefault(name, llm_args_dict.pop(alias))

    # Deep merge kv_cache_config to prevent partial YAML kv_cache_config from replacing the complete kv_cache_config
    if 'kv_cache_config' in llm_args and 'kv_cache_config' in llm_args_dict:
        base_kv_config = llm_args['kv_cache_config']
        if isinstance(base_kv_config, KvCacheConfig):
            base_kv_config = base_kv_config.model_dump(exclude_unset=True)
        merged = base_kv_config | llm_args_dict['kv_cache_config']
        for cli_name, kv_field in cli_to_kv_cache_field.items():
            if cli_name in explicit_cli_keys and kv_field in base_kv_config:
                merged[kv_field] = base_kv_config[kv_field]
        llm_args_dict['kv_cache_config'] = merged

    # Deep merge telemetry_config: YAML can override fields like `disabled`,
    # but `usage_context` is determined by the CLI entry point and must not
    # be overridden by user config. When `--telemetry/--no-telemetry` was
    # typed explicitly, CLI's `disabled` wins over YAML.
    if 'telemetry_config' in llm_args and 'telemetry_config' in llm_args_dict:
        yaml_tc = llm_args_dict['telemetry_config']
        if not isinstance(yaml_tc, (dict, TelemetryConfig)):
            # YAML value is null / false / etc. — drop it so the CLI default
            # is preserved by the field_mapping coercion step below.
            del llm_args_dict['telemetry_config']
        else:
            base_tc = llm_args['telemetry_config']
            if isinstance(base_tc, TelemetryConfig):
                base_tc = base_tc.model_dump(exclude_unset=True)
            if isinstance(yaml_tc, TelemetryConfig):
                yaml_tc = yaml_tc.model_dump(exclude_unset=True)
            # Drop on a copy: the dict branch aliases the caller's nested
            # telemetry_config mapping.
            yaml_tc = {k: v for k, v in yaml_tc.items() if k != 'usage_context'}
            merged = base_tc | yaml_tc
            if "telemetry" in explicit_cli_keys and 'disabled' in base_tc:
                merged['disabled'] = base_tc['disabled']
            llm_args_dict['telemetry_config'] = merged

    if 'multimodal_config' in llm_args_dict:
        yaml_mm = llm_args_dict['multimodal_config']
        if yaml_mm is None:
            yaml_mm = {}
        if isinstance(yaml_mm, MultimodalConfig):
            yaml_mm = yaml_mm.model_dump(exclude_unset=True)
        if isinstance(yaml_mm, dict):
            base_mm = llm_args.get('multimodal_config', {})
            if isinstance(base_mm, MultimodalConfig):
                base_mm = base_mm.model_dump(exclude_unset=True)
            if not isinstance(base_mm, dict):
                base_mm = {}
            merged = dict(base_mm) | dict(yaml_mm)
            for cli_name, field in SERVE_CLI_CONFIG_FIELDS[
                    "multimodal_config"].items():
                if cli_name in explicit_cli_keys and field in base_mm:
                    merged[field] = base_mm[field]
            llm_args_dict['multimodal_config'] = merged

    # Drop YAML keys claimed by explicit CLI flags so the outer merge below
    # cannot overwrite them. Warn only when the CLI value actually differs from
    # the YAML value, so users who relied on the previous "YAML wins" behavior
    # are notified that CLI now takes precedence.
    if explicit_cli_keys:
        overridden = sorted(
            k for k in llm_args_dict
            if k in explicit_cli_keys and llm_args.get(k) != llm_args_dict[k])
        if overridden:
            logger.warning(
                f"Explicit CLI flag(s) {overridden} override the value(s) set "
                f"in the YAML config; CLI takes precedence.")
        llm_args_dict = {
            k: v
            for k, v in llm_args_dict.items() if k not in explicit_cli_keys
        }

    field_mapping = {
        "quant_config": QuantConfig,
        "calib_config": CalibConfig,
        "decoding_config": DecodingConfig,
        "lora_config": LoraConfig,
        "moe_config": MoeConfig,
        "nvfp4_gemm_config": Nvfp4GemmConfig,
        "attention_dp_config": AttentionDpConfig,
        "reorder_policy_config": ReorderRequestPolicyConfig,
        "kv_cache_config": KvCacheConfig,
        "dwdp_config": DwdpConfig,
        "multimodal_config": MultimodalConfig,
        "telemetry_config": TelemetryConfig,
    }
    for field_name, field_type in field_mapping.items():
        if field_name in llm_args_dict:
            # Preserve explicit nulls; LlmArgs validates whether the field is optional.
            if llm_args_dict[field_name] is not None:
                llm_args_dict[field_name] = field_type(
                    **llm_args_dict[field_name])
            if field_name in llm_args:
                extra_llm_str = f" because it's specified in {extra_llm_api_options}" if extra_llm_api_options else ""
                logger.info(
                    f"Configuration overrides {field_name}{extra_llm_str}")

    llm_args = llm_args | llm_args_dict

    return llm_args


def update_llm_args_with_extra_options(
        llm_args: Dict,
        extra_llm_api_options: str,
        explicit_cli_keys: Optional[Set[str]] = None) -> Dict:
    if extra_llm_api_options is not None:
        with open(extra_llm_api_options, 'r') as f:
            llm_args_dict = yaml.safe_load(f)
        if llm_args_dict is None:
            llm_args_dict = {}
        elif not isinstance(llm_args_dict, dict):
            raise ConfigInputError("Configuration file root must be a mapping.")
        llm_args = update_llm_args_with_extra_dict(
            llm_args,
            llm_args_dict,
            extra_llm_api_options,
            explicit_cli_keys=explicit_cli_keys)
    return llm_args


LlmArgs = TorchLlmArgs

TORCH_LLMARGS_EXPLICIT_DOCSTRING = generate_api_docs_as_docstring(TorchLlmArgs,
                                                                  indent=' ' *
                                                                  4)
