import os
import tempfile

import openai
import pytest
import yaml

from ..model_paths import get_model_path
from .openai_server import RemoteOpenAIServer

pytestmark = pytest.mark.threadleak(enabled=False)

MODEL = "Qwen3/Qwen3-8B"
PROMPT = "What is the capital of Germany? Answer in one long sentence."
MAX_TOKENS = 24


def _server(extra_options: dict):
    """A server for MODEL; yields it after writing ``extra_options`` to its LLM API options file."""
    kv_cache = {"free_gpu_memory_fraction": 0.3}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "extra_llm_api_options.yaml")
        with open(path, "w") as f:
            yaml.dump({"kv_cache_config": kv_cache, **extra_options}, f)
        args = ["--backend", "pytorch", "--extra_llm_api_options", path]
        with RemoteOpenAIServer(get_model_path(MODEL), args) as server:
            yield server


@pytest.fixture(scope="module")
def spec_server():
    eagle3 = {
        "decoding_type": "Eagle3",
        "max_draft_len": 3,
        "speculative_model_dir": get_model_path("Qwen3/qwen3_8b_eagle3"),
    }
    yield from _server({"speculative_config": eagle3})


@pytest.fixture(scope="module")
def plain_server():
    yield from _server({})


async def _chat(client):
    completion = await client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT}],
        max_completion_tokens=MAX_TOKENS,
        temperature=0.0,
        logprobs=True,
        extra_body={"ignore_eos": True},
    )
    return [(c.token, c.logprob) for c in completion.choices[0].logprobs.content]


async def _completion(client):
    completion = await client.completions.create(
        model=MODEL,
        prompt=PROMPT,
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        logprobs=1,
        extra_body={"ignore_eos": True},
    )
    return completion.choices[0].logprobs.token_logprobs


def _assert_close(spec, plain):
    diffs = [abs(a - b) for a, b in zip(spec, plain)]
    assert len(spec) == len(plain) == MAX_TOKENS
    assert all(lp <= 0.0 for lp in spec)
    assert max(diffs) < 0.5 and sum(diffs) / len(diffs) < 0.1, diffs


@pytest.mark.asyncio(loop_scope="module")
async def test_speculative_decoding_logprobs_match_a_plain_server(spec_server, plain_server):
    """A speculative server returns, for every emitted token, the logprob a plain server gives it, through the
    chat and the completions endpoints; only top-k alternatives are unavailable."""
    spec_client, plain_client = spec_server.get_async_client(), plain_server.get_async_client()
    spec, plain = await _chat(spec_client), await _chat(plain_client)
    assert [t for t, _ in spec] == [t for t, _ in plain]
    _assert_close([lp for _, lp in spec], [lp for _, lp in plain])
    _assert_close(await _completion(spec_client), await _completion(plain_client))

    with pytest.raises(openai.BadRequestError, match="sampled token"):
        await spec_client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": PROMPT}],
            max_completion_tokens=4,
            logprobs=True,
            top_logprobs=5,
        )
