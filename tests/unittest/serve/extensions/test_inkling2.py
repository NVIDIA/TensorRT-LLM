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
"""CPU-only unit tests for the Inkling 2 serving extension.

The Inkling 2 chat template reads its thinking effort from `chat_template_kwargs.reasoning_effort`
only. The extension routes the request-level field to that kwarg, and the efforts the serve derives
from other API fields too. The rendering tests read the checkpoint's tokenizer files from
LLM_MODELS_ROOT and skip without them.
"""

import os

import pytest
from test_common.llm_data import llm_models_root

from tensorrt_llm.serve.api.anthropic.adapter import convert_anthropic_request
from tensorrt_llm.serve.api.anthropic.protocol import AnthropicMessagesRequest
from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest, ResponsesRequest
from tensorrt_llm.serve.render import RenderResources, render_chat
from tensorrt_llm.serve.responses_utils import reasoning_chat_template_kwargs
from tensorrt_llm.serve.serving_extensions import (
    apply_model_chat_extensions,
    get_serving_extension,
    normalize_reasoning_effort,
)
from tensorrt_llm.tokenizer import load_hf_tokenizer

# The L0 CPU stage invokes registered files with `-m cpu_only`.
pytestmark = pytest.mark.cpu_only

USER_MSG = {"role": "user", "content": "hello"}
CHECKPOINT = "Inkling-2-Small"

# The chat template's `effort_map`, restated independently of the extension: every name it
# accepts, with the level it renders. The protocol efforts are all among these names.
TEMPLATE_LEVELS = {
    "none": "0",
    "minimal": "0.1",
    "low": "0.2",
    "medium": "0.7",
    "high": "0.9",
    "xhigh": "0.99",
    "max": "0.99",
}
EFFORTS = list(TEMPLATE_LEVELS)

# A template in the Inkling 2 style: it reads the effort and no thinking toggle.
TEMPLATE_EFFORT_ONLY = (
    "{%- if reasoning_effort is defined %}Effort: {{ reasoning_effort }}.{%- endif %}"
    "{%- for message in messages %}{{ message['content'] }}{%- endfor %}"
)


def make_request(**kwargs) -> ChatCompletionRequest:
    kwargs.setdefault("model", "inkling2")
    kwargs.setdefault("messages", [USER_MSG])
    return ChatCompletionRequest(**kwargs)


def apply(model_type: str = "inkling2", **kwargs) -> ChatCompletionRequest:
    request = make_request(**kwargs)
    apply_model_chat_extensions(request, model_type)
    return request


def test_registered_for_the_inkling2_model_type() -> None:
    # Through `tensorrt_llm/serve/extensions/__init__.py`, the import the server makes.
    assert type(get_serving_extension("inkling2")).__name__ == "Inkling2ServingExtension"


class TestChatCompletionsEffort:
    @pytest.mark.parametrize("effort", EFFORTS)
    def test_top_level_effort_reaches_the_template_kwargs(self, effort: str) -> None:
        request = apply(reasoning_effort=effort)
        assert request.chat_template_kwargs == {"reasoning_effort": effort}
        assert request.injected_chat_template_kwargs == ["reasoning_effort"]

    def test_capitalized_harmony_effort_is_lower_cased(self) -> None:
        # The harmony enum's values are capitalized; the template knows only lower-case names.
        request = apply(reasoning_effort="High")
        assert request.chat_template_kwargs == {"reasoning_effort": "high"}
        assert request.injected_chat_template_kwargs == ["reasoning_effort"]

    def test_default_effort_is_not_derived(self) -> None:
        # The field defaults to LOW; a client that never sent it keeps the template's default.
        assert apply().chat_template_kwargs is None

    def test_explicit_null_effort_is_not_derived(self) -> None:
        assert apply(reasoning_effort=None).chat_template_kwargs is None

    @pytest.mark.parametrize(
        "fields",
        [
            dict(reasoning_effort="none", chat_template_kwargs={"reasoning_effort": 0.5}),
            # Nor does the flag a serve adapter injects for `thinking: disabled` replace it.
            dict(
                chat_template_kwargs={"enable_thinking": False, "reasoning_effort": 0.5},
                injected_chat_template_kwargs=["enable_thinking"],
            ),
        ],
        ids=["top_level_effort", "injected_disabled_thinking"],
    )
    def test_client_kwarg_wins_and_stays_verbatim(self, fields: dict) -> None:
        expected = dict(fields["chat_template_kwargs"])
        request = apply(**fields)
        assert request.chat_template_kwargs == expected
        assert "reasoning_effort" not in (request.injected_chat_template_kwargs or [])

    def test_other_client_kwargs_are_kept(self) -> None:
        request = apply(reasoning_effort="low", chat_template_kwargs={"foo": "bar"})
        assert request.chat_template_kwargs == {"foo": "bar", "reasoning_effort": "low"}

    @pytest.mark.parametrize(("injected", "expected"), [("HIGH", "high"), ("max", "max")])
    def test_injected_effort_is_normalized(self, injected: str, expected: str) -> None:
        request = apply(
            chat_template_kwargs={"reasoning_effort": injected},
            injected_chat_template_kwargs=["reasoning_effort"],
        )
        assert request.chat_template_kwargs == {"reasoning_effort": expected}

    def test_injected_unknown_effort_is_dropped(self) -> None:
        # The template would reject it; dropping it leaves the template's default.
        request = apply(
            chat_template_kwargs={"reasoning_effort": "ultra"},
            injected_chat_template_kwargs=["reasoning_effort"],
        )
        assert request.chat_template_kwargs == {}

    def test_client_written_kwarg_is_not_normalized(self) -> None:
        request = apply(chat_template_kwargs={"reasoning_effort": "HIGH"})
        assert request.chat_template_kwargs == {"reasoning_effort": "HIGH"}

    def test_client_written_thinking_flag_selects_no_effort(self) -> None:
        # Only the flag a serve adapter injects stands for `thinking: disabled`.
        request = apply(chat_template_kwargs={"enable_thinking": False})
        assert request.chat_template_kwargs == {"enable_thinking": False}

    @pytest.mark.parametrize("effort", ["high", "ultra"])
    def test_injected_disabled_thinking_wins_over_an_injected_effort(self, effort: str) -> None:
        request = apply(
            chat_template_kwargs={"enable_thinking": False, "reasoning_effort": effort},
            injected_chat_template_kwargs=["enable_thinking", "reasoning_effort"],
        )
        assert request.chat_template_kwargs == {
            "enable_thinking": False,
            "reasoning_effort": "none",
        }
        assert request.injected_chat_template_kwargs == ["enable_thinking", "reasoning_effort"]

    @pytest.mark.parametrize(
        "fields",
        [
            dict(reasoning_effort="High"),
            dict(
                chat_template_kwargs={"enable_thinking": False},
                injected_chat_template_kwargs=["enable_thinking"],
            ),
        ],
        ids=["top_level_effort", "injected_disabled_thinking"],
    )
    def test_a_second_pass_changes_nothing(self, fields: dict) -> None:
        # A disaggregated router applies the extension, and then its worker applies it again.
        request = apply(**fields)
        first = (dict(request.chat_template_kwargs), list(request.injected_chat_template_kwargs))
        apply_model_chat_extensions(request, "inkling2")
        assert (request.chat_template_kwargs, request.injected_chat_template_kwargs) == first
        assert first[1].count("reasoning_effort") == 1


class TestAnthropicMessagesEffort:
    def convert(self, **fields) -> dict:
        request = AnthropicMessagesRequest(
            model="inkling2", max_tokens=64, messages=[{"role": "user", "content": "hi"}], **fields
        )
        chat = convert_anthropic_request(request)
        apply_model_chat_extensions(chat, "inkling2")
        return chat.chat_template_kwargs or {}

    @pytest.mark.parametrize(("effort", "expected"), [("max", "max"), ("Low", "low")])
    def test_output_config_effort_is_normalized(self, effort: str, expected: str) -> None:
        assert self.convert(output_config={"effort": effort})["reasoning_effort"] == expected

    def test_thinking_disabled_turns_thinking_off(self) -> None:
        # The template reads no `enable_thinking`; effort `none` is how it turns thinking off.
        assert self.convert(thinking={"type": "disabled"})["reasoning_effort"] == "none"

    @pytest.mark.parametrize("effort", ["high", "ultra"])
    def test_thinking_disabled_wins_over_an_explicit_effort(self, effort: str) -> None:
        # The template has one control, so an effort would turn thinking back on.
        kwargs = self.convert(thinking={"type": "disabled"}, output_config={"effort": effort})
        assert kwargs["reasoning_effort"] == "none"

    def test_adaptive_thinking_keeps_the_template_default(self) -> None:
        assert "reasoning_effort" not in self.convert(thinking={"type": "adaptive"})


class TestResponsesEffort:
    def kwargs_for(self, effort: str, **fields) -> dict:
        request = ResponsesRequest(
            model="inkling2", input="hello", reasoning={"effort": effort}, **fields
        )
        return reasoning_chat_template_kwargs(
            request, template_source=TEMPLATE_EFFORT_ONLY, model_type="inkling2"
        )

    @pytest.mark.xfail(
        strict=True,
        reason="the Responses path turns `none` into `thinking: false`, which this template does "
        "not read; the guide points Responses clients to the kwarg",
    )
    def test_none_turns_reasoning_off(self) -> None:
        assert self.kwargs_for("none").get("reasoning_effort") == "none"

    def test_the_kwarg_turns_reasoning_off(self) -> None:
        # The workaround the guide gives: `ResponsesRequest` keeps the undeclared field as an extra.
        kwargs = self.kwargs_for("none", chat_template_kwargs={"reasoning_effort": "none"})
        assert kwargs["reasoning_effort"] == "none"

    def test_normalizer_drops_unknown_names(self) -> None:
        assert normalize_reasoning_effort("ultra", "inkling2") is None
        assert normalize_reasoning_effort("XHigh", "inkling2") == "xhigh"


@pytest.fixture(scope="module")
def resources() -> RenderResources:
    root = llm_models_root()
    if root is None:
        pytest.skip("LLM_MODELS_ROOT is not available")
    path = os.path.join(root, CHECKPOINT)
    if not os.path.isdir(path) or not os.listdir(path):
        pytest.skip(f"{CHECKPOINT} is not under LLM_MODELS_ROOT")
    tokenizer = load_hf_tokenizer(path)
    assert tokenizer is not None, f"could not load a tokenizer from {path}"
    return RenderResources.from_tokenizer(tokenizer, model_type="inkling2")


def _render(resources: RenderResources, request: ChatCompletionRequest) -> str:
    rendered = render_chat(request, resources, tokenize=False)
    assert isinstance(rendered.text, str) and rendered.text
    return rendered.text


class TestRenderedEffort:
    @pytest.mark.parametrize("effort", EFFORTS)
    def test_request_level_effort_renders_its_level(
        self, resources: RenderResources, effort: str
    ) -> None:
        text = _render(resources, make_request(reasoning_effort=effort))
        assert f"Thinking effort level: {TEMPLATE_LEVELS[effort]}<" in text
        assert text == _render(
            resources, make_request(chat_template_kwargs={"reasoning_effort": effort})
        )

    def test_capitalized_effort_renders_its_level(self, resources: RenderResources) -> None:
        text = _render(resources, make_request(reasoning_effort="Low"))
        assert f"Thinking effort level: {TEMPLATE_LEVELS['low']}<" in text

    def test_without_an_effort_the_template_default_applies(
        self, resources: RenderResources
    ) -> None:
        assert "Thinking effort level: 0.9<" in _render(resources, make_request())

    def test_anthropic_disabled_thinking_renders_level_zero(
        self, resources: RenderResources
    ) -> None:
        chat = convert_anthropic_request(
            AnthropicMessagesRequest(
                model="inkling2",
                max_tokens=64,
                messages=[{"role": "user", "content": "hi"}],
                thinking={"type": "disabled"},
            )
        )
        assert "Thinking effort level: 0<" in _render(resources, chat)
