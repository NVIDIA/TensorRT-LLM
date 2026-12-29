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

import array
import os
import uuid
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Union

import numpy as np
import torch

from tensorrt_llm.inputs.multimodal import MultimodalParams
from tensorrt_llm.inputs.prompt_embeds import PromptEmbeds
from tensorrt_llm.kv_hints import KvHintsInput
from tensorrt_llm.kv_hints.protocol import snapshot_kv_hints

from ..conversation_params import ConversationParams
from ..disaggregated_params import DisaggregatedParams
from ..llmapi.llm_utils import KvCacheRetentionConfig
from ..sampling_params import SamplingParams
from ..scheduling_params import SchedulingParams

if TYPE_CHECKING:
    from ..llmapi.engine_client.result import GenerationResultBase
    from ..tokenizer import TransformersTokenizer

__all__ = [
    "DEFAULT_REQUEST_PRIORITY",
    "LoRARequest",
    "PromptAdapterRequest",
    "GenerationRequest",
    "TruncateKVCacheRequest",
    "CancellingRequest",
    "StartProfileRequest",
    "StopProfileRequest",
    "PostprocArgs",
    "PostprocParams",
    "PROFILE_EXPORT_FAILED",
]

# Mirrors C++ executor.h Request::kDefaultPriority
DEFAULT_REQUEST_PRIORITY: float = 0.5

PROFILE_ALREADY_IN_PROGRESS = "Profiling is already in progress"
PROFILE_START_TIMEOUT = ("start_profile: timed out waiting for worker ack")
PROFILE_STOP_TIMEOUT_S = 30.0
PROFILE_STOP_TIMEOUT = (
    "stop_profile: the profile window did not finish in time; "
    "its trace may still be written")
PROFILE_EXPORT_FAILED = "stop_profile: trace export failed"


def profile_trace_filename(profile_id: str, rank: int,
                           prefix: str | None) -> str:
    filename = f"trtllm-trace-{profile_id}-rank-{rank}.json"
    return f"{prefix}-{filename}" if prefix else filename


def validate_profile_prefix(prefix: str | None) -> str | None:
    if prefix is None:
        return None
    if not isinstance(prefix, str) or not prefix or any(
            part in prefix for part in ("/", "\\", "..", "\0")):
        raise ValueError(
            "profile_prefix must be a non-empty string without path separators, "
            "'..', or NUL bytes.")

    # Reserve space for the timestamp, random ID and a rank up to INT32_MAX.
    filename = profile_trace_filename("0000000000-00000000", 2147483647, prefix)
    if len(filename.encode("utf-8")) > 240:
        raise ValueError(
            "profile_prefix must keep the trace basename within 240 UTF-8 bytes."
        )
    return prefix


@dataclass(kw_only=True)
class PostprocArgs:
    first_iteration: bool = True
    num_prompt_tokens: Optional[int] = None
    # Subtracted from num_prompt_tokens when reporting usage. Lets servers
    # exclude generation-prompt stub tokens the vendor accounting treats as
    # pending output (e.g. Kimi K3's 3-token channel opener) without changing
    # what the model sees. num_prompt_tokens itself is overwritten by the
    # executor on the postproc-worker path, so the offset must be separate.
    num_prompt_tokens_offset: int = 0
    tokenizer: Optional["TransformersTokenizer"] = None
    ctx_usage: Optional[Any] = None
    # Per-request speculative-decoding acceptance stats. Set on the base so
    # every endpoint's args subclass inherits one opt-in path. Mirrors the
    # server's per_request_spec_decode_stats setting; there is no per-request
    # opt-in, so clients need send nothing.
    return_spec_decode_stats: bool = False
    # Fixed per-step draft bound, or None when draft_len_schedule makes it vary
    # by batch size. Sizes the emitted acceptance histogram so its length is a
    # function of configuration rather than of what a request happened to hit.
    spec_decode_num_spec_tokens: Optional[int] = None


@dataclass(kw_only=True)
class PostprocParams:
    post_processor: Optional[Callable[["GenerationResultBase", PostprocArgs],
                                      Any]] = None
    postproc_args: Optional[PostprocArgs] = None


@dataclass(slots=True)
class LoRARequest:
    """ Request for a LoRA adapter. """
    lora_name: str
    lora_int_id: int
    lora_path: str = ""
    lora_ckpt_source: str = "hf"

    def __post_init__(self):
        if self.lora_ckpt_source not in ["hf", "nemo"]:
            raise ValueError(
                f"lora_ckpt_source must be 'hf' or 'nemo', got '{self.lora_ckpt_source}'"
            )

    @property
    def adapter_id(self):
        return self.lora_int_id

    @property
    def name(self):
        return self.lora_name

    @property
    def path(self):
        return self.lora_path

    @property
    def ckpt_source(self):
        return self.lora_ckpt_source


@dataclass(slots=True)
class PromptAdapterRequest:
    """
    Deprecated compatibility container for unsupported prompt adapters.
    """
    prompt_adapter_name: str
    prompt_adapter_id: int
    prompt_adapter_local_path: str = ""

    def __post_init__(self):
        if not os.path.exists(self.prompt_adapter_local_path):
            raise RuntimeError(
                f"prompt_adapter_local_path ({self.prompt_adapter_local_path}) does not exist."
            )

    @property
    def adapter_id(self):
        return self.prompt_adapter_id

    @property
    def name(self):
        return self.prompt_adapter_name

    @property
    def local_path(self):
        return self.prompt_adapter_local_path


class GenerationRequest:
    """A single submission, including any one-shot tensor exports.

    Submit each export only once. RPC and Ray reclaim rejected inputs before
    sending. A transport error or interruption can occur after dispatch.
    Do not replay the request or release its handles, including saved copies,
    after calling submit. The worker can still need them.

    Copies of a CPU export must preserve trtllm_export_id. Each independent
    export requires its own ID, even for the same view. Legacy CPU inputs
    without IDs support a single dictionary per storage per submission.
    Pass the same object everywhere or re-export before making copies.
    """

    # Mirrors C++ Request::Impl::kMaxCacheSaltLength
    MAX_CACHE_SALT_LEN: int = 256

    def __init__(
        self,
        prompt_token_ids: Union[torch.Tensor, np.ndarray,
                                Union[List[int], List[List[int]]]],
        sampling_params: SamplingParams,
        lora_request: Optional[LoRARequest] = None,
        prompt_adapter_request: Optional[PromptAdapterRequest] = None,
        streaming: bool = False,
        kv_cache_retention_config: Optional[KvCacheRetentionConfig] = None,
        disaggregated_params: Optional[DisaggregatedParams] = None,
        trace_headers: Optional[Mapping[str, str]] = None,
        postproc_params: Optional[PostprocParams] = None,
        multimodal_params: Optional[MultimodalParams] = None,
        scheduling_params: Optional[SchedulingParams] = None,
        conversation_params: Optional[ConversationParams] = None,
        cache_salt: Optional[str] = None,
        arrival_time: Optional[float] = None,
        encoder_input_token_ids: Optional[Union[torch.Tensor, np.ndarray,
                                                list]] = None,
        priority: float = DEFAULT_REQUEST_PRIORITY,
        kv_hints: Optional[KvHintsInput] = None,
        prompt_embeds: Optional[PromptEmbeds] = None,
        keep_prompt_int32: bool = False,
    ):
        if prompt_adapter_request is not None:
            warnings.warn(
                "prompt_adapter_request is deprecated and will be removed in a future release. "
                "Prompt adapters are unsupported; omit this argument or pass None.",
                DeprecationWarning,
                stacklevel=2,
            )
        if isinstance(prompt_token_ids, list):
            self.prompt_token_ids = prompt_token_ids
        elif isinstance(prompt_token_ids, array.array):
            self._prompt_token_ids = None
            self._prompt_token_ids_i32 = np.array(prompt_token_ids,
                                                  dtype=np.int32,
                                                  order="C")
        elif isinstance(prompt_token_ids, (torch.Tensor, np.ndarray)):
            if prompt_token_ids.ndim == 1:
                # A flat array goes straight into the int32 wire buffer that
                # __setstate__ also produces, so neither this process nor the
                # pickle path builds one Python int per token; the list is
                # materialized lazily by the `prompt_token_ids` property.
                if isinstance(prompt_token_ids, torch.Tensor):
                    prompt_token_ids = prompt_token_ids.cpu().numpy()
                self._prompt_token_ids = None
                # Always a copy: the caller may reuse or mutate its array.
                self._prompt_token_ids_i32 = np.array(prompt_token_ids,
                                                      dtype=np.int32,
                                                      order="C")
            else:
                self.prompt_token_ids = prompt_token_ids.tolist()
        else:
            raise TypeError(
                f"prompt_token_ids ({prompt_token_ids}) should be an instance of torch.Tensor, np.ndarray or list"
            )

        # NOTE: Exercise caution when adding memory intense attributes, because the current implementation might lead to leaks without manual cleanup.
        # Refer to https://github.com/NVIDIA/TensorRT-LLM/pull/5029#discussion_r2141859873 for details.
        self.sampling_params = sampling_params
        self.postproc_params = postproc_params
        self.lora_request = lora_request
        self.prompt_adapter_request = prompt_adapter_request
        self.streaming = streaming
        self.multimodal_params = multimodal_params
        self.kv_cache_retention_config = kv_cache_retention_config
        self.id: Optional[int] = None
        self.disaggregated_params = disaggregated_params
        self.trace_headers = trace_headers
        self.scheduling_params = scheduling_params
        self.conversation_params = conversation_params
        self.kv_hints = snapshot_kv_hints(kv_hints)
        self.prompt_embeds = prompt_embeds
        if keep_prompt_int32:
            # The caller relays the prompt as int32 bytes (a disaggregated
            # context server's prompt_token_ids_b64). Encode it once, here: on
            # the pickle transport __getstate__ sends these immutable bytes to
            # the worker, and the relay reads the same bytes through
            # _prompt_int32_bytes. The proto/ZMQ codec encodes the prompt
            # itself.
            buf = self.__dict__.get("_prompt_token_ids_i32")
            if buf is not None:
                self._prompt_token_ids_wire = buf.tobytes()
            else:
                encoded = GenerationRequest._enc_tokens(
                    self.__dict__.get("_prompt_token_ids"))
                if type(encoded) is tuple:
                    self._prompt_token_ids_wire = encoded[1]
        self._checkpoint_validation_token: str | None = None
        if cache_salt is not None:
            if not isinstance(cache_salt, str):
                raise TypeError(
                    f"cache_salt must be str or None, got {type(cache_salt).__name__}"
                )
            # The C++ side validates against UTF-8 byte length, so do the same here
            # (Python `len()` would count Unicode code points, which can pass this
            # guard but fail at C++ dispatch for non-ASCII salts).
            cache_salt_byte_len = len(cache_salt.encode("utf-8"))
            if cache_salt_byte_len > self.MAX_CACHE_SALT_LEN:
                raise ValueError(
                    f"cache_salt UTF-8 byte length ({cache_salt_byte_len}) "
                    f"exceeds the maximum supported length "
                    f"({self.MAX_CACHE_SALT_LEN}).")
        self.cache_salt = cache_salt
        self.arrival_time = arrival_time
        self.encoder_input_token_ids = self._normalize_optional_token_ids(
            encoder_input_token_ids, "encoder_input_token_ids")
        if not (0.0 <= priority <= 1.0):
            raise ValueError(
                f"priority must be a float in [0.0, 1.0], got {priority}")
        self.priority = priority

    @staticmethod
    def _normalize_optional_token_ids(token_ids: Optional[Union[torch.Tensor,
                                                                np.ndarray,
                                                                list]],
                                      name: str) -> Optional[list]:
        if token_ids is None:
            return None
        if isinstance(token_ids, list):
            return token_ids
        if isinstance(token_ids, (torch.Tensor, np.ndarray)):
            return token_ids.tolist()
        raise TypeError(
            f"{name} ({token_ids}) should be an instance of torch.Tensor, np.ndarray or list"
        )

    def set_id(self, id):
        assert self.id is None, f"Request ID is already set: {self.id}"
        self.id = id
        return self

    # --- int32 token-id wire serialization + LAZY list materialization ----------
    # Pickling a flat list[int] on the hot proxy->worker RPC-submit path emits one
    # PyLong frame per token (O(ISL)). Encode token-ids as int32 bytes for the wire.
    # On decode we DO NOT eagerly rebuild the list: stash the int32 ndarray in
    # `_prompt_token_ids_i32` (the C++ Request ctor memcpy's it -- see
    # base_worker._enqueue_request) and leave the backing `_prompt_token_ids` None.
    # The list is built lazily (and cached) by the `prompt_token_ids` property below
    # only if a consumer actually reads it (e.g. prompt-logprobs).
    # Plain decode never reads it -> the O(ISL) `.tolist()` never runs.
    #
    # NOTE: implemented as a *property* (scoped to this one name), NOT a class-level
    # __getattr__. A __getattr__ is invoked by the interpreter on EVERY missing
    # attribute access on the object -- hasattr()/getattr(default) probes, copy/
    # pickle dunder lookups, duck-typing -- each paying a Python frame + an
    # AttributeError raise. A property has identical lazy-materialize behavior with
    # zero blast radius on any other attribute.
    _I32 = "\x00i32be"
    _I32_ARRAY_TYPECODE: Optional[str] = ("i" if array.array("i").itemsize == 4
                                          else None)
    _accepts_external_tensor_results: bool = False

    # Prompt-tail transport (llmapi/engine_client/prompt_tail.py): a frontend sets
    # ``_prompt_tail_tokens`` on an eligible request so that ``__getstate__``
    # ships only that many trailing ids; the receiving side records the number
    # of ids left out in ``_prompt_trimmed_prefix``.
    _wire_generated_only: bool = False
    _decoded_from_proto_wire: bool = False
    _wire_effective_max_tokens: Optional[int] = None
    _prompt_tail_tokens: int = 0
    _prompt_trimmed_prefix: int = 0

    @property
    def prompt_len(self) -> int:
        """Prompt length, counting ids the prompt-tail transport left out."""
        buf = self.__dict__.get("_prompt_token_ids_i32")
        ids = buf if buf is not None else self.__dict__.get("_prompt_token_ids")
        return self._prompt_trimmed_prefix + (len(ids)
                                              if ids is not None else 0)

    @property
    def prompt_token_ids(self):
        if self._prompt_trimmed_prefix:
            raise RuntimeError(
                f"Request {self.id} carries only its last prompt ids "
                f"({self._prompt_trimmed_prefix} left out by "
                "gen_prompt_tail_tokens); the full prompt is not "
                "available on the worker")
        ptids = self.__dict__.get("_prompt_token_ids")
        if ptids is None:
            buf = self.__dict__.get("_prompt_token_ids_i32")
            if buf is not None:
                ptids = buf.tolist()
                self._prompt_token_ids = ptids  # cache
        # Writers assign a new list through the setter, which drops the int32
        # buffer and the kept bytes, the forms the worker and the relay read
        # first. No code edits this list in place, so neither goes stale:
        # test_no_code_edits_a_prompt_list_in_place pins that.
        return ptids

    @prompt_token_ids.setter
    def prompt_token_ids(self, value):
        self._prompt_token_ids = value
        # base_worker hands the int32 buffer to the engine when it exists, and
        # __getstate__ sends the kept bytes, so a replaced prompt must not leave
        # the old tokens behind in either.
        self._prompt_token_ids_i32 = None
        self.__dict__.pop("_prompt_token_ids_wire", None)

    @property
    def num_prompt_tokens(self) -> int:
        """Prompt length, read off the int32 buffer when the list was never built.

        Metrics and tracing need only the length; going through
        `prompt_token_ids` would materialize the O(ISL) list the buffer avoids.
        """
        ptids = self.__dict__.get("_prompt_token_ids")
        if ptids is not None:
            return self._prompt_trimmed_prefix + len(ptids)
        buf = self.__dict__.get("_prompt_token_ids_i32")
        return self._prompt_trimmed_prefix + (0 if buf is None else len(buf))

    def _prompt_int32_bytes(self) -> Optional[bytes]:
        """The flat prompt as int32 bytes, without converting Python ints.

        A disaggregated context server relays the prompt to the generation
        server as these bytes (``prompt_token_ids_b64``). A request built with
        ``keep_prompt_int32`` returns the bytes pickling sends its worker. A
        request that holds its prompt as an int32 buffer returns its bytes.
        Any other request, and one that holds only its prompt's tail, returns
        None.
        """
        if self._prompt_trimmed_prefix:
            return None
        wire = self.__dict__.get("_prompt_token_ids_wire")
        if wire is not None:
            return wire
        buf = self.__dict__.get("_prompt_token_ids_i32")
        return None if buf is None else buf.tobytes()

    @staticmethod
    def _enc_tokens(v):
        # flat list[int] -> (_I32, int32 bytes); leave None / list[list[int]] /
        # ndarray untouched.
        if type(v) is list and (len(v) == 0 or type(v[0]) is int):
            typecode = GenerationRequest._I32_ARRAY_TYPECODE
            if typecode is not None:
                try:
                    return (GenerationRequest._I32, array.array(typecode,
                                                                v).tobytes())
                except (OverflowError, TypeError):
                    pass
            return (GenerationRequest._I32,
                    np.asarray(v, dtype=np.int32).tobytes())
        return v

    def __copy__(self) -> "GenerationRequest":
        # Copying locally must retain the full prompt and wire hints. The
        # serialization hooks deliberately trim and encode the prompt.
        request = object.__new__(type(self))
        request.__dict__ = self.__dict__.copy()
        return request

    def __getstate__(self):
        state = self.__dict__.copy()
        # The public Mapping can be a read-only proxy that pickle cannot encode.
        if state.get("trace_headers") is not None:
            state["trace_headers"] = dict(state["trace_headers"])
        buf = state.pop("_prompt_token_ids_i32", None)
        wire = state.pop("_prompt_token_ids_wire", None)
        tail = state.pop("_prompt_tail_tokens", 0)
        ptids = state.get("_prompt_token_ids")
        if tail:
            ids = buf if buf is not None else ptids
            tail_ids = np.ascontiguousarray(ids[len(ids) - tail:],
                                            dtype=np.int32)
            state["_prompt_token_ids"] = (GenerationRequest._I32,
                                          tail_ids.tobytes())
            state["_prompt_trimmed_prefix"] = len(ids) - tail
        elif wire is not None:
            # The bytes kept at construction for the relay: the worker gets the
            # same immutable bytes, and pickling does not convert the prompt.
            state["_prompt_token_ids"] = (GenerationRequest._I32, wire)
        elif ptids is not None:
            state["_prompt_token_ids"] = GenerationRequest._enc_tokens(ptids)
        elif buf is not None:
            # not yet materialized -> encode the buffer's bytes directly
            state["_prompt_token_ids"] = (GenerationRequest._I32, buf.tobytes())
        return state

    def __setstate__(self, state):
        state.setdefault("kv_hints", None)
        state.setdefault("prompt_embeds", None)
        state.setdefault("_checkpoint_validation_token", None)
        buf = None
        pt = state.get("_prompt_token_ids")
        if type(pt) is tuple and len(
                pt) == 2 and pt[0] == GenerationRequest._I32:
            buf = np.frombuffer(pt[1], dtype=np.int32)
            state["_prompt_token_ids"] = None  # leave None -> lazy via property
        self.__dict__.update(state)
        self._prompt_token_ids_i32 = buf


class TruncateKVCacheRequest:

    def __init__(self, messages_to_retain: List[int], messages: List[int]):
        self.messages_to_retain = messages_to_retain
        self.messages = messages


class CancellingRequest:
    """The request to cancel a generation."""

    def __init__(self, id: int):
        self.id = id


class StartProfileRequest:
    """Request the IPC worker to start runtime profiling.

    Carries the same arguments as ``LLM.start_profile`` / the HTTP
    ``/start_profile`` endpoint so the worker can forward them to
    ``PyExecutor.start_profile``.
    """

    def __init__(self,
                 output_dir=None,
                 num_steps=None,
                 start_step: int = 0,
                 activities=None,
                 ack_addr=None,
                 *,
                 with_stack: bool = False,
                 record_shapes: bool = True,
                 profile_memory: bool = False,
                 profile_prefix: Optional[str] = None,
                 request_id: str | None = None):
        self.output_dir = output_dir
        self.num_steps = num_steps
        self.start_step = start_step
        self.activities = activities
        self.with_stack = with_stack
        self.record_shapes = record_shapes
        self.profile_memory = profile_memory
        self.profile_prefix = profile_prefix
        # (endpoint, hmac_key) of the proxy's ack channel. The proxy only
        # binds that socket when profiling is first requested, so the
        # address travels with the request rather than being handed to the
        # worker at startup.
        self.ack_addr = ack_addr
        self.request_id = uuid.uuid4().hex if request_id is None else request_id


class StopProfileRequest:
    """Request the IPC worker to stop runtime profiling."""

    def __init__(self, ack_addr=None, *, request_id: str | None = None):
        # See StartProfileRequest.ack_addr.
        self.ack_addr = ack_addr
        self.request_id = uuid.uuid4().hex if request_id is None else request_id
