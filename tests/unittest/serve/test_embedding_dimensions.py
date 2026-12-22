# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for model-specific embedding dimensions and response encoding."""

from __future__ import annotations

import array
import base64
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch
from transformers import BertConfig, Qwen3Config

if TYPE_CHECKING:
    from test_common.serve.app_factory import ServeTestEnv
    from test_common.serve.fakes import FakeEncodeOnlyLLM

    from tensorrt_llm.serve.openai_server import OpenAIServer

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def embedding_server(serve_env: ServeTestEnv) -> OpenAIServer:
    from test_common.serve.app_factory import AggConfig

    from tensorrt_llm.llmapi.disagg_utils import ServerRole

    return serve_env.build_openai_server(AggConfig(role=ServerRole.EMBEDDING))


@pytest.fixture
def encoder(embedding_server: OpenAIServer) -> FakeEncodeOnlyLLM:
    from test_common.serve.fakes import FakeEncodeOnlyLLM

    generator = embedding_server.generator
    assert isinstance(generator, FakeEncodeOnlyLLM)
    return generator


@pytest.mark.parametrize("hidden_size", [1024, 2560, 4096])
def test_qwen3_embedding_dimension_limits(hidden_size: int) -> None:
    from tensorrt_llm.serve.serving_extensions import get_serving_extension

    config = Qwen3Config(architectures=["Qwen3ForTextEmbedding"], hidden_size=hidden_size)
    extension = get_serving_extension("qwen3")
    for dimensions in (32, hidden_size):
        extension.validate_embedding_dimensions(dimensions, config)
    for dimensions in (31, hidden_size + 1):
        with pytest.raises(ValueError, match=f"between 32 and {hidden_size}"):
            extension.validate_embedding_dimensions(dimensions, config)


@pytest.mark.parametrize(
    ("dimensions", "encoding_format"),
    [(32, "float"), (256, "base64"), (1024, "float")],
)
def test_qwen3_embedding_dimensions_preserve_order_and_normalize(
    serve_env: ServeTestEnv,
    embedding_server: OpenAIServer,
    encoder: FakeEncodeOnlyLLM,
    monkeypatch: pytest.MonkeyPatch,
    dimensions: int,
    encoding_format: str,
) -> None:
    config = Qwen3Config(architectures=["Qwen3ForTextEmbedding"], hidden_size=1024)
    encoder._encoder_executor.pretrained_config = config
    vectors = [
        torch.arange(1, 1025, dtype=torch.float32).to(torch.bfloat16),
        torch.arange(1024, 0, -1, dtype=torch.float32).to(torch.bfloat16),
    ]
    original = [vector.clone() for vector in vectors]
    monkeypatch.setattr(
        embedding_server.generator,
        "encode",
        Mock(return_value=[SimpleNamespace(logits=vector) for vector in vectors]),
    )
    client = serve_env.client(embedding_server.app)
    response = client.post(
        "/v1/embeddings",
        json={
            "model": "public-model-alias",
            "input": [[1, 2], [3]],
            "dimensions": dimensions,
            "encoding_format": encoding_format,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert [item["index"] for item in body["data"]] == [0, 1]
    assert body["usage"] == {"prompt_tokens": 3, "total_tokens": 3}
    for item, vector, before in zip(body["data"], vectors, original):
        embedding = item["embedding"]
        if encoding_format == "base64":
            packed = base64.b64decode(embedding)
            assert len(packed) == dimensions * 4
            embedding = array.array("f", packed).tolist()
        actual = torch.tensor(embedding)
        expected = before[:dimensions].float()
        expected = expected / expected.norm()
        assert actual.numel() == dimensions
        torch.testing.assert_close(actual.norm(), torch.tensor(1.0))
        torch.testing.assert_close(actual, expected)
        assert torch.equal(vector, before)


@pytest.mark.parametrize(
    ("config", "dimensions", "message"),
    [
        (
            Qwen3Config(architectures=["Qwen3ForTextEmbedding"], hidden_size=1024),
            31,
            "between 32 and 1024",
        ),
        (
            Qwen3Config(architectures=["Qwen3ForTextEmbedding"], hidden_size=1024),
            1025,
            "between 32 and 1024",
        ),
        (BertConfig(architectures=["BertForSequenceClassification"]), 1, "Matryoshka"),
        (
            Qwen3Config(architectures=["Qwen3ForTextReranking"], hidden_size=1024),
            256,
            "Matryoshka",
        ),
    ],
)
def test_invalid_embedding_dimensions_do_not_encode(
    serve_env: ServeTestEnv,
    embedding_server: OpenAIServer,
    encoder: FakeEncodeOnlyLLM,
    monkeypatch: pytest.MonkeyPatch,
    config: BertConfig | Qwen3Config,
    dimensions: int,
    message: str,
) -> None:
    encoder._encoder_executor.pretrained_config = config
    encode = Mock(side_effect=AssertionError("Invalid input must not reach the encoder."))
    monkeypatch.setattr(embedding_server.generator, "encode", encode)
    client = serve_env.client(embedding_server.app)
    response = client.post(
        "/v1/embeddings",
        json={"model": "public-model-alias", "input": [[1]], "dimensions": dimensions},
    )
    assert response.status_code == 400
    assert message in response.json()["message"]
    encode.assert_not_called()


def test_omitted_dimensions_preserve_classifier_logits(
    serve_env: ServeTestEnv,
    embedding_server: OpenAIServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vector = torch.tensor([3.0, -4.0])
    monkeypatch.setattr(
        embedding_server.generator,
        "encode",
        Mock(return_value=[SimpleNamespace(logits=vector)]),
    )
    client = serve_env.client(embedding_server.app)
    response = client.post("/v1/embeddings", json={"model": "public-model-alias", "input": [[1]]})
    assert response.status_code == 200
    assert response.json()["data"][0]["embedding"] == [3.0, -4.0]
