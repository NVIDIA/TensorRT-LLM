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
@pytest.mark.parametrize("field", ["n", "best_of"])
@pytest.mark.parametrize("value", [0, 17, 1000000])
def test_completion_fanout_is_bounded(request_cls, fields, field, value):
    with pytest.raises(ValidationError):
        request_cls(**fields, **{field: value})


@pytest.mark.parametrize("field", ["n", "best_of"])
def test_completion_fanout_boundary_is_accepted(field):
    CompletionRequest(model="test", prompt="hello", **{field: 16})
