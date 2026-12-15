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
"""Per-model extension hooks for the OpenAI-compatible serving layer.

A model whose serving behavior goes beyond the generic request path registers
a :class:`ServingExtension` here instead of adding name-conditioned branches
to ``openai_protocol.py`` / ``openai_server.py``. Lookups are keyed two ways:

- by the checkpoint's top-level ``model_type`` for chat-request preprocessing
  and the other per-model hooks (:func:`apply_model_chat_extensions`,
  :func:`get_serving_extension`), and
- by reasoning-parser name for tool validation and structured-output placement
  (:func:`validate_tools_for`, :func:`structured_output_format_for`).

Built-in extensions live in :mod:`tensorrt_llm.serve.extensions`; importing
that package registers them. The hook lookup functions import it on first use so
the registry is populated wherever it is consulted (``openai_protocol`` reaches
it from ``to_sampling_params`` without going through ``openai_server``). The
import is deferred to call time because the built-ins import
``openai_protocol``, which imports this module.
"""

import enum
import importlib
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Literal, Optional

if TYPE_CHECKING:
    from xgrammar.structural_tag import StructuralTag

    from tensorrt_llm.sampling_params import GuidedDecodingParams
    from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest
    from tensorrt_llm.serve.tool_parser.base_tool_parser import BaseToolParser


# "template": the chat template asks for a tool call; "grammar": a mandatory
# tool-call grammar enforces it; "prefer_grammar": the grammar when the request
# can carry one (xgrammar, request-level tools, a rendered chat prompt),
# otherwise the template; "native": the extension's own grammar (see
# ``ServingExtension.forced_tool_call_decoding``).
RequiredToolChoiceMode = Literal["template", "grammar", "prefer_grammar", "native"]


class OutputMode(enum.Enum):
    """How a model's generated output is turned into an API response."""

    # Detokenized text goes through the tool and reasoning parsers.
    TEXT = "text"
    # Raw token ids go through the Harmony adapter (gpt-oss).
    HARMONY_TOKENS = "harmony_tokens"


class ServingExtension:
    """Per-model serving behavior consulted by the OpenAI-compatible server.

    Subclasses override the hooks they need; the defaults match the generic
    serving path.
    """

    # Part of the rendering fingerprint: bump it when a revision of the extension changes
    # the prompt it renders, so prepared requests from the older revision are refused.
    render_version: int = 2

    # The tokenizer EOS is protocol framing when the chat renderer keeps special tokens.
    omit_chat_eos: bool = False

    # Chat-message parsing: keep an assistant tool call's arguments string verbatim when it is
    # not valid JSON, and keep the ``tools`` a system message declares.
    lenient_tool_call_arguments: bool = False
    keeps_message_tools: bool = False

    # The format of the ids the server gives this model's tool calls
    # (``make_tool_call_id``); None keeps the server's choice.
    tool_call_id_type: Optional[str] = None

    # Whether this model's chats are rendered without a Jinja chat template, so
    # a server-level ``chat_template`` is ignored with a warning.
    ignores_server_chat_template: bool = False

    def render_prompt(
        self, request: "ChatCompletionRequest", res: Any = None
    ) -> Optional[List[int]]:
        """Render ``request`` into prompt token ids, or ``None`` for the default.

        ``None`` means "use the generic chat-template rendering". A model whose
        prompt is not a chat-template string (gpt-oss/Harmony) returns its own
        token ids here. ``res`` is the render resources handle of the caller.
        """
        return None

    def output_mode(self) -> OutputMode:
        """How this model's output is consumed; see :class:`OutputMode`."""
        return OutputMode.TEXT

    def allows_required_tool_choice(self) -> bool:
        """Whether ``tool_choice="required"`` is honored for this model.

        Models that cannot enforce it reject the request instead of silently
        degrading to ``"auto"``.
        """
        return False

    def serialize_tool(self, tool) -> Dict[str, Any]:
        """Dump one request tool into the dict handed to the chat template.

        Optional fields that are not read unconditionally by generic Jinja
        templates (such as ``strict``) are omitted when unset or ``null`` so
        they do not leak into rendered tool JSON. ``parameters`` and
        ``description`` are always preserved (``null`` when unset): generic
        Jinja templates read them by name (e.g. ``tool.function.parameters |
        tojson`` or ``tool.function.description | tojson``) and fail with an
        ``Undefined`` serialization error when missing. Every field the client
        set is kept as sent.
        """
        unset = {
            name
            for name, value in tool.function
            if value is None and name not in ("parameters", "description")
        }
        return tool.model_dump(exclude={"function": unset})

    def serialize_tool_with_resources(self, tool, res: Any) -> Dict[str, Any]:
        """Like :meth:`serialize_tool`, with render resources ``res`` when needed."""
        return self.serialize_tool(tool)

    def validate_tools(self, tools: Optional[List[Any]]) -> None:
        """Raise ValueError if the active parser cannot support request tools."""

    def dynamic_tools(self, messages) -> List[Dict[str, Any]]:
        """Tool declarations carried on messages rather than on the request."""
        return []

    def prompt_tokens_excluded_from_usage(
        self,
        *,
        add_generation_prompt: bool,
        pre_tokenized: bool,
        request_chat_template: Optional[str],
    ) -> int:
        """Number of trailing rendered prompt tokens not reported as prompt usage.

        Routes ask through ``RenderResources.prompt_tokens_excluded_from_usage``,
        which answers zero without asking when the server has a ``--chat_template``.

        Args:
            add_generation_prompt: Whether the prompt ends in the template's
                generation prompt.
            pre_tokenized: Whether the client supplied the prompt token ids, so
                that no prompt is rendered.
            request_chat_template: The request-level chat template, if any.
        """
        return 0

    def apply_chat_extensions(self, request) -> None:
        """Preprocess a ``ChatCompletionRequest`` before template rendering.

        Mutates ``request`` in place, deriving chat-template kwargs from
        request-level fields. The default passes a ``reasoning_effort`` the
        client set (or one the server injected into ``chat_template_kwargs`` and
        listed in ``injected_chat_template_kwargs``, such as Anthropic
        ``output_config.effort``) through :meth:`normalize_reasoning_effort` and
        stores the result as ``chat_template_kwargs["reasoning_effort"]``, the
        key chat templates and custom tokenizers read an effort from. One
        written directly by the client in ``chat_template_kwargs`` wins without
        normalization; a normalized result of ``None``, empty, or ``"none"``
        (which asks for no reasoning rather than for a level) is omitted. An
        extension that maps the field onto its model's own controls overrides
        this without calling it; other overrides call it.
        """
        kwargs = request.chat_template_kwargs or {}
        injected = list(request.injected_chat_template_kwargs or ())
        if "reasoning_effort" in kwargs:
            if "reasoning_effort" not in injected:
                return
            effort = kwargs["reasoning_effort"]
            if not isinstance(effort, str):
                return
            normalized = self.normalize_reasoning_effort(effort.lower())
            if not isinstance(normalized, str) or not normalized or normalized == "none":
                updated = {k: v for k, v in kwargs.items() if k != "reasoning_effort"}
                request.chat_template_kwargs = updated or None
                remaining = [k for k in injected if k != "reasoning_effort"]
                request.injected_chat_template_kwargs = remaining or None
            else:
                request.chat_template_kwargs = {**kwargs, "reasoning_effort": normalized}
            return
        # The field defaults to Harmony's LOW, so only an effort the client set counts.
        if "reasoning_effort" not in request.model_fields_set:
            return
        effort = getattr(request.reasoning_effort, "value", request.reasoning_effort)
        if not isinstance(effort, str):
            return
        # Harmony's ReasoningEffort values are capitalized; templates compare lower-case names.
        effort = self.normalize_reasoning_effort(effort.lower())
        if not isinstance(effort, str) or not effort or effort == "none":
            return
        request.chat_template_kwargs = {**kwargs, "reasoning_effort": effort}
        # Derived from an API field, so the unused-kwargs guard must not reject it
        # for a template that does not read it.
        request.injected_chat_template_kwargs = sorted({*injected, "reasoning_effort"})

    def apply_chat_extensions_with_resources(self, request, res: Any) -> None:
        """Like :meth:`apply_chat_extensions`, with render resources ``res`` when needed."""
        self.apply_chat_extensions(request)

    def required_tool_choice_mode(self) -> Optional[RequiredToolChoiceMode]:
        """Return the required-tool policy; boolean permission selects template enforcement."""
        return "template" if self.allows_required_tool_choice() else None

    def build_required_structural_tag(
        self, parser: "BaseToolParser", tools: List[Any], *, thinking: bool
    ) -> Optional["StructuralTag"]:
        """Grammar that forces a tool call for ``tool_choice="required"``; the tool parser's by default."""
        return parser.build_required_structural_tag(tools, thinking=thinking)

    def normalize_reasoning_effort(self, effort: str) -> Optional[str]:
        """Map a protocol-level effort onto what this model's template accepts.

        Applied to efforts the serve itself derives from API fields (a
        top-level `reasoning_effort`, Anthropic `output_config.effort`,
        Responses `reasoning.effort`), never to a `chat_template_kwargs`
        value the client wrote. Returning `None` drops the kwarg so the
        template default applies. The default forwards the value unchanged.
        """
        return effort

    def forced_tool_call_decoding(
        self,
        request: "ChatCompletionRequest",
        tokenizer: Any,
        *,
        tool_parser: Optional[str],
        guided_decoding_backend: Optional[str],
    ) -> Optional["GuidedDecodingParams"]:
        """Guided decoding that forces the call a required or named ``tool_choice`` asks for.

        ``None`` leaves the request to the generic paths: the named-tool begin
        prefix and the mode :meth:`required_tool_choice_mode` returns. A model
        whose own grammar describes its tool-call format returns that grammar
        instead; it replaces both, and cannot be combined with a client-supplied
        guided-decoding setting. Raises ``ValueError`` for a server configuration
        the grammar cannot be built for.
        """
        return None

    def structured_output_format(
        self, content: Dict[str, Any], chat_template_kwargs: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Structural-tag ``format`` dict wrapping ``content``.

        ``content`` is the guided-decoding constraint (json_schema / regex /
        grammar) to be placed relative to the model's reasoning markup.
        Returning ``None`` applies the raw grammar from the first generated
        token instead of a structural tag.
        """
        return None

    def decision_unavailable_reason(self) -> Optional[str]:
        """Return why this model cannot serve first-token decision reads, or None if supported."""
        return None

    def decision_chat_template_kwargs(self) -> Dict[str, Any]:
        """Extra chat-template kwargs needed so the generation prompt lands at the answer token."""
        return {}


_BY_MODEL_TYPE: Dict[str, ServingExtension] = {}
_BY_REASONING_PARSER: Dict[str, ServingExtension] = {}
_BUILTINS_PACKAGE = "tensorrt_llm.serve.extensions"
_builtins_loaded = False


def load_builtin_extensions() -> None:
    """Import the built-in extension package once so it self-registers.

    Servers call this at startup so a broken extension module fails the server
    start instead of the first request that needs it.
    """
    global _builtins_loaded
    if _builtins_loaded:
        return
    importlib.import_module(_BUILTINS_PACKAGE)
    _builtins_loaded = True


_load_builtin_extensions = load_builtin_extensions


def register_serving_extension(
    *, model_types: Iterable[str] = (), reasoning_parsers: Iterable[str] = ()
):
    """Class decorator registering one instance under the given keys.

    Example::

        @register_serving_extension(model_types=("my_model",), reasoning_parsers=("my_parser",))
        class MyServingExtension(ServingExtension): ...
    """

    def decorator(cls):
        instance = cls()
        for key in model_types:
            _BY_MODEL_TYPE[key] = instance
        for key in reasoning_parsers:
            _BY_REASONING_PARSER[key] = instance
        return cls

    return decorator


_DEFAULT_EXTENSION = ServingExtension()


def get_serving_extension(model_type: Optional[str]) -> ServingExtension:
    """Extension registered for ``model_type``, or the all-defaults extension.

    The default extension matches the generic serving path, so callers can
    consult the hooks unconditionally instead of branching on a model name.
    """
    _load_builtin_extensions()
    extension = _BY_MODEL_TYPE.get(model_type) if model_type else None
    return _DEFAULT_EXTENSION if extension is None else extension


def apply_model_chat_extensions(request, model_type: Optional[str]) -> None:
    """Run the registered chat-request preprocessing hook, if any."""
    _load_builtin_extensions()
    extension = _BY_MODEL_TYPE.get(model_type) if model_type else None
    if extension is not None:
        extension.apply_chat_extensions(request)


def normalize_reasoning_effort(effort: str, model_type: Optional[str]) -> Optional[str]:
    """Run the effort normalizer registered for `model_type`; identity if none."""
    _load_builtin_extensions()
    extension = _BY_MODEL_TYPE.get(model_type) if model_type else None
    return effort if extension is None else extension.normalize_reasoning_effort(effort)


def validate_tools_for(reasoning_parser: Optional[str], tools: Optional[List[Any]]) -> None:
    """Validate tools against the active reasoning parser before generation."""
    _load_builtin_extensions()
    extension = _BY_REASONING_PARSER.get(reasoning_parser) if reasoning_parser else None
    if extension is not None:
        extension.validate_tools(tools)


def structured_output_format_for(
    reasoning_parser: Optional[str],
) -> Optional[Callable[[Dict[str, Any], Optional[Dict[str, Any]]], Optional[Dict[str, Any]]]]:
    """Structured-output hook registered for ``reasoning_parser``, or None."""
    _load_builtin_extensions()
    extension = _BY_REASONING_PARSER.get(reasoning_parser) if reasoning_parser else None
    return None if extension is None else extension.structured_output_format


def required_tool_choice_mode(model_type: Optional[str]) -> Optional[RequiredToolChoiceMode]:
    """Return required-tool handling for native chat, or None if unsupported."""
    _load_builtin_extensions()
    extension = _BY_MODEL_TYPE.get(model_type) if model_type else None
    return None if extension is None else extension.required_tool_choice_mode()
