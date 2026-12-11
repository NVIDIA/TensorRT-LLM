import pytest
from pydantic import ValidationError

from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest, CompletionRequest


@pytest.mark.parametrize(
    "request_cls, fields",
    [
        (CompletionRequest, {"model": "test", "prompt": "hello"}),
        (
            ChatCompletionRequest,
            {"model": "test", "messages": [{"role": "user", "content": "hello"}]},
        ),
    ],
)
@pytest.mark.parametrize("stop", ["", ["done", ""]])
def test_empty_stop_string_is_rejected(request_cls, fields, stop):
    with pytest.raises(ValidationError, match="stop strings must not be empty"):
        request_cls(**fields, stop=stop)


@pytest.mark.parametrize("stop", [None, [], "done", ["done"]])
def test_valid_stop_strings_are_accepted(stop):
    CompletionRequest(model="test", prompt="hello", stop=stop)
