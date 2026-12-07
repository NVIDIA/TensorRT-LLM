from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models.modeling_llava_next import LlavaNextInputProcessor


def test_postprocess_rejects_four_dimensional_features():
    processor = object.__new__(LlavaNextInputProcessor)
    processor._config = SimpleNamespace(
        image_token_index=7, text_config=SimpleNamespace(hidden_size=4)
    )

    with pytest.raises(ValueError, match="2-D or 3-D"):
        processor._postprocess(torch.tensor([7]), [torch.zeros(1, 2, 3, 4)])


@pytest.mark.parametrize("feature", [torch.zeros(2, 4), torch.zeros(1, 2, 4)])
def test_postprocess_accepts_supported_feature_ranks(feature):
    processor = object.__new__(LlavaNextInputProcessor)
    processor._config = SimpleNamespace(
        image_token_index=7, text_config=SimpleNamespace(hidden_size=4)
    )

    _, flattened, lengths = processor._postprocess(torch.tensor([7]), [feature])
    assert flattened.shape == (2, 4)
    assert lengths == [2]
