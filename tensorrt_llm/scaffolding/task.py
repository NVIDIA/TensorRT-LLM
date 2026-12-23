# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Union

import openai
import torch

from tensorrt_llm.llmapi.engine_client.result import TokenLogprobs

from .result import ScaffoldingOutput

if TYPE_CHECKING:
    from .trace_replay.execution_trace import TraceEvent


@dataclass
class Task:
    if TYPE_CHECKING:
        _profiling_in_progress: bool = field(init=False)
        _tracing_in_progress: bool = field(init=False)

    # Scaffolding delivers the task to the Worker by worker_tag.
    worker_tag: str | Enum | None = field(default=None)
    worker_failed: bool = field(default=False,
                                init=False,
                                repr=False,
                                compare=False)

    # For streaming output.
    streaming_output_flag: bool = field(default=False)
    streaming_output_list: list[Any] = field(default_factory=list)

    # Reserve for custom input params.
    custom_input_params: Optional[dict] = None

    # Reserve for custom output params.
    custom_output_params: Optional[dict] = None

    @staticmethod
    def create_from_prompt(prompt: str) -> "Task":
        pass

    def create_scaffolding_output(self) -> ScaffoldingOutput:
        pass

    def create_scaffolding_output_stream(self) -> List[ScaffoldingOutput]:
        pass


class TaskStatus(Enum):
    SUCCESS = "success"
    WORKER_NOT_SUPPORTED = "worker_not_supported"
    WORKER_EXECEPTION = "worker_exception"


REQUEST_METADATA_FIELDS = (
    "llm_request_params",
    "request_id",
    "ttft_s",
    "latency_s",
    "usage_prompt_tokens",
    "usage_completion_tokens",
)


@dataclass
class GenerationTask(Task):
    if TYPE_CHECKING:
        _explicit_fields: set[str] = field(init=False)
        _initializing: bool = field(init=False)

    # input field
    input_tokens: Optional[List[int]] = None
    input_str: Optional[str] = None
    skip_tokenizer: bool = False
    skip_detokenizer: bool = False

    # sampling params for openai
    # Ordered by official OpenAI API documentation
    # https://platform.openai.com/docs/api-reference/completions/create
    # The special case is `num_logprobs`, its original name si `logprobs` but conflicted by the result field
    best_of: Optional[int] = None
    echo: Optional[bool] = False
    frequency_penalty: Optional[float] = 0.0
    logit_bias: Optional[Dict[str, float]] = None
    num_logprobs: Optional[int] = None
    max_tokens: Optional[int] = None
    min_tokens: Optional[int] = None
    n: int = 1
    presence_penalty: Optional[float] = 0.0
    seed: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = field(default_factory=list)
    suffix: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    user: Optional[str] = None
    ignore_eos: bool = False

    # sampling params
    top_k: Optional[int] = None
    return_context_logits: Optional[bool] = False

    # Controllers can use their own enum members as keys in ScaffoldingLlm.workers.
    worker_tag: str | Enum | None = None

    # result field
    output_str: Optional[str] = None
    output_tokens: Optional[List[int]] = None
    finish_reason: Optional[str] = None
    llm_request_params: Optional[Dict[str, Any]] = None
    # TODO: support openai API format context logits
    context_logits: Optional[torch.Tensor] = None
    # TODO: don't not use TokenLogprobs for general support
    logprobs: Optional[TokenLogprobs] = None
    customized_result_fields: Dict[str, Any] = field(default_factory=dict)

    # Per-request timing + usage captured by streaming OpenAI workers.
    # ``ttft_s`` is the wall-time from request submission to the first
    # server chunk carrying a token (prefill + first decode token + in-flight
    # scheduler wait); ``latency_s`` is wall-time to the final chunk (full
    # generation). ``usage_completion_tokens`` / ``usage_prompt_tokens`` come
    # from the server's ``usage`` chunk (``stream_options.include_usage``)
    # and are the authoritative per-request token counts — the
    # ``/v1/completions`` endpoint does not stream ``token_ids`` when
    # ``detokenize`` is on, so ``len(output_tokens)`` alone is unreliable.
    # TPOT (tokens-per-output-token) is derived downstream as
    # ``(latency_s - ttft_s) / (usage_completion_tokens - 1)``, matching
    # SemiAnalysis's InferenceMAX ``intvty`` definition.
    ttft_s: Optional[float] = None
    latency_s: Optional[float] = None
    usage_completion_tokens: Optional[int] = None
    usage_prompt_tokens: Optional[int] = None

    # Server-side request id captured from the OpenAI client's streaming
    # chunks (every chunk's ``chunk.id`` field).  Trace-replay clients use
    # this to correlate response-carried per-request metrics and attach
    # KV-cache statistics
    # (``num_reused_blocks`` / ``num_missed_blocks`` / ``free_num_blocks``)
    # to the per-LLM-call row in the step JSON.  ``None`` until the worker
    # observes the first chunk (or when not running against an
    # OpenAI-compatible server, e.g. the in-process executor path).
    request_id: Optional[str] = None

    def __new__(cls, *args: Any, **kwargs: Any):
        obj = super().__new__(cls)
        explicit = set(kwargs.keys())
        if args:
            init_fields = [f.name for f in fields(cls) if f.init]
            explicit.update(init_fields[:len(args)])
        object.__setattr__(obj, "_explicit_fields", explicit)
        object.__setattr__(obj, "_initializing", True)
        return obj

    def __post_init__(self) -> None:
        object.__setattr__(self, "_initializing", False)

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if (not self.__dict__.get("_initializing", False)
                and name in GenerationTask.__dataclass_fields__):
            self.__dict__.setdefault("_explicit_fields", set()).add(name)

    @staticmethod
    def create_from_prompt(prompt: str) -> "GenerationTask":
        return GenerationTask(input_str=prompt)

    def clear_request_metadata(self) -> None:
        """Discard the result and request metadata from a previous generation."""
        self.worker_failed = False
        for name in REQUEST_METADATA_FIELDS:
            setattr(self, name, None)
        self.__dict__.pop("result", None)

    def copy_for_generation(self) -> GenerationTask:
        """Start an independent candidate with the same prompt and settings."""
        explicit_fields = set(self.__dict__.get("_explicit_fields", ()))
        candidate = copy.copy(self)
        candidate.__dict__["_explicit_fields"] = set(explicit_fields)
        candidate.clear_request_metadata()
        candidate.output_str = None
        candidate.output_tokens = None
        candidate.finish_reason = None
        candidate.context_logits = None
        candidate.logprobs = None
        candidate.custom_output_params = None
        candidate.customized_result_fields = {}
        candidate.streaming_output_list = []
        if isinstance(candidate, StreamGenerationTask):
            candidate.request_handle = None
            candidate.end_flag = False
            candidate.cancel_flag = False
        candidate.__dict__["_explicit_fields"] = explicit_fields
        return copy.deepcopy(candidate)

    def copy_output_from(self, source: GenerationTask) -> None:
        """Copy a selected generation without replacing the original prompt."""
        self.worker_failed = source.worker_failed
        self.output_str = source.output_str
        self.output_tokens = source.output_tokens
        self.finish_reason = source.finish_reason
        self.context_logits = source.context_logits
        self.logprobs = source.logprobs
        for name in REQUEST_METADATA_FIELDS:
            setattr(self, name, getattr(source, name))
        self.custom_output_params = copy.copy(source.custom_output_params)
        self.customized_result_fields = source.customized_result_fields.copy()
        if hasattr(source, "result"):
            self.result = source.result
        else:
            self.__dict__.pop("result", None)

    def create_scaffolding_output(self) -> ScaffoldingOutput:
        meta = None
        # Export only public metadata. Worker objects stay on the task.
        if self.customized_result_fields:
            meta = {
                key: self.customized_result_fields[key]
                for key in ("swebench_model_patch", "swebench_summary",
                            "vote_policy_to_answer", "output_token_num")
                if key in self.customized_result_fields
            } or None
        return ScaffoldingOutput(self.output_str, self.output_tokens, meta)


@dataclass
class StreamGenerationTask(GenerationTask):
    # input field
    # if the flag is set to True, the worker will cancel the generation work
    cancel_flag: Optional[bool] = field(default=False)
    # the task will be returned to the controller with at least new streaming_step tokens
    # if the streaming_step is set to 0,
    # the task will be returned to the controller immediately with
    # new tokens that have already been generated.
    streaming_step: Optional[int] = field(default=1)

    # result field
    # worker set this field and identify the same task by this field
    request_handle: Any = field(default=None)
    # worker set this field to True when the generation is finished
    end_flag: bool = field(default=False)

    @staticmethod
    def create_from_generation_task(task: GenerationTask,
                                    streaming_step) -> "StreamGenerationTask":
        stream_task = StreamGenerationTask()
        for k, v in task.__dict__.items():
            stream_task.__dict__[k] = set(
                v) if k == "_explicit_fields" else v
        stream_task.streaming_step = streaming_step
        return stream_task


@dataclass
class RewardTask(Task):
    # input field
    input_tokens: Optional[List[int]] = field(default=None)
    input_str: Optional[str] = field(default=None)


@dataclass
class RoleMessage:
    role: Optional[str] = field(default=None)
    content: Optional[str] = field(default=None)

    def __str__(self) -> str:
        return json.dumps({
            "role": self.role,
            "content": self.content,
        })

    def __repr__(self) -> str:
        return f"{self.role}: {self.content}\n"

    def to_dict(self) -> Dict[str, Any]:
        return {"role": self.role, "content": self.content}


@dataclass
class UserMessage(RoleMessage):

    def __init__(self, content: str):
        super().__init__(role="user", content=content)


@dataclass
class AssistantMessage(RoleMessage):
    reasoning: Optional[str] = field(default=None)
    reasoning_content: Optional[str] = field(default=None)
    tool_calls: Optional[List[
        openai.types.chat.ChatCompletionMessageFunctionToolCall]] = field(
            default=None)
    # Set by the chat worker for the completion that produced this message;
    # not sent in ``to_dict()`` (OpenAI message schema).
    finish_reason: Optional[str] = field(default=None)

    def __init__(
        self,
        content: str,
        reasoning: Optional[str] = None,
        reasoning_content: Optional[str] = None,
        tool_calls: Optional[List[
            openai.types.chat.ChatCompletionMessageFunctionToolCall]] = None,
        finish_reason: Optional[str] = None,
    ):
        super().__init__(role="assistant", content=content)
        self.reasoning = reasoning
        self.reasoning_content = reasoning_content
        self.tool_calls = tool_calls
        self.finish_reason = finish_reason

    def __str__(self) -> str:
        return json.dumps({
            "role":
            "assistant",
            "content":
            self.content,
            "reasoning":
            self.reasoning,
            "reasoning_content":
            self.reasoning_content,
            "tool_calls": [{
                "id": tool.id,
                "type": "function",
                "function": {
                    "name": tool.function.name,
                    "arguments": tool.function.arguments,
                },
            } for tool in self.tool_calls]
            if self.tool_calls is not None else None,
        })

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role":
            "assistant",
            "content":
            self.content,
            "tool_calls": [{
                "id": tool.id,
                "type": "function",
                "function": {
                    "name": tool.function.name,
                    "arguments": tool.function.arguments,
                },
            } for tool in self.tool_calls]
            if self.tool_calls is not None else None,
        }


@dataclass
class SystemMessage(RoleMessage):

    def __init__(self, content: str):
        super().__init__(role="system", content=content)


@dataclass
class ToolMessage(RoleMessage):

    def __init__(
        self,
        content: str,
        tool_call_id: str,
        *,
        trace_stdout: Optional[str] = None,
        trace_stderr: Optional[str] = None,
    ):
        super().__init__(role="tool", content=content)
        self.tool_call_id = tool_call_id
        self.trace_stdout = trace_stdout
        self.trace_stderr = trace_stderr

    def __str__(self) -> str:
        return json.dumps({
            "role": "tool",
            "content": self.content,
            "tool_call_id": self.tool_call_id,
        })

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "role": "tool",
            "content": self.content,
            "tool_call_id": self.tool_call_id,
        }
        if self.trace_stdout is not None:
            d["trace_stdout"] = self.trace_stdout
        if self.trace_stderr is not None:
            d["trace_stderr"] = self.trace_stderr
        return d


class ToolDescription:

    def __init__(self, name: str, description: str, parameters: Dict[str, Any]):
        self.name = name
        self.description = description
        self.parameters = parameters

    def to_dict(self) -> Dict[str, Any]:
        pass


class OpenAIToolDescription(ToolDescription):

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.parameters,
                },
            },
        }


@dataclass
class ChatTask(StreamGenerationTask):
    if TYPE_CHECKING:
        reasoning_tokens_num: int = field(init=False)

    messages: list[RoleMessage] = field(default_factory=list)
    tools: Any = field(default=None)

    # for token counting
    enable_token_counting: bool = field(default=False)
    prompt_tokens_num: int = field(default=0)
    completion_tokens_num: int = field(default=0)

    # for sub request marker
    sub_request_markers: list[tuple[str, int]] = field(default_factory=list)
    unique_id: Optional[int] = field(default=None)

    def messages_to_dict_content(self,
                                 start_index: int = 0
                                 ) -> list[Mapping[str, str]]:
        ret = []
        for message in self.messages[start_index:]:
            if message.content is not None:
                ret.append(message.to_dict())
        return ret

    def add_message(self, message: RoleMessage):
        self.messages.append(message)

    def add_messages(self, messages: list[RoleMessage]):
        self.messages.extend(messages)

    def last_assistant_content(self) -> str:
        """Return the latest assistant message content, or empty if none."""
        for message in reversed(self.messages):
            if isinstance(message, AssistantMessage):
                return message.content or ""
        return ""

    @staticmethod
    def create_from_prompt(
        user_prompt: Optional[str],
        system_prompts: Optional[list[SystemMessage]] = None,
        tools: Optional[Any] = None,
    ) -> "ChatTask":
        task = ChatTask()
        if system_prompts is not None:
            task.messages.extend(system_prompts)
        if user_prompt is not None:
            task.add_message(UserMessage(user_prompt))
        task.tools = tools
        return task

    @staticmethod
    def create_from_messages(messages: list[RoleMessage],
                             tools: Optional[Any] = None) -> "ChatTask":
        task = ChatTask()
        task.messages = messages
        task.tools = tools
        return task


@dataclass
class MCPCallTask(Task):
    # mcp inputs
    tool_call_id: Optional[str] = field(default=None)
    tool_name: Optional[str] = field(default=None)
    args: Optional[dict] = field(default=None)

    # result field
    result_str: Optional[str] = None
    result_stdout: Optional[str] = None
    result_stderr: Optional[str] = None

    @staticmethod
    def create_mcptask(tool_call_id: str, tool_name: str, args: dict,
                       worker_tag: str) -> "MCPCallTask":
        task = MCPCallTask()
        task.tool_call_id = tool_call_id
        task.tool_name = tool_name
        task.args = args
        task.worker_tag = worker_tag
        return task


@dataclass
class DropKVCacheTask(Task):
    messages_to_retain: list[RoleMessage] = field(default_factory=list)
    chat_task: ChatTask = field(default=None)

    def __init__(self, chat_task: ChatTask, worker_tag: str):
        self.worker_tag = worker_tag

        self.messages_to_retain = []
        self.chat_task = chat_task

        # Only the leading system prompt is reusable across agent tasks.
        # The engine uses its token count as a prefix boundary, so do not
        # collect system messages occurring after task-specific context.
        for message in chat_task.messages:
            if message.role != "system":
                break
            self.messages_to_retain.append(message)


@dataclass
class TokenizeTask(Task):
    content: Optional[str] = None
    event: Optional[TraceEvent] = None
    token_count: Optional[int] = None
    tokenize_error: Optional[str] = None
