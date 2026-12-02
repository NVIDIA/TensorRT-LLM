# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read candidate probabilities from a generation model or a checkpoint decision head."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio
import torch

from tensorrt_llm.executor.utils import (
    RequestError,
    context_length_exceeded_message,
    is_context_length_exceeded_message,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve.encode_batcher import InputTooLongError
from tensorrt_llm.serve.render.decisions import (
    DecisionRequestError,
    ReadQuestion,
    RenderedDecision,
    render_decisions,
)
from tensorrt_llm.serve.render.resources import RenderResources

if TYPE_CHECKING:
    from tensorrt_llm.serve.openai_server import OpenAIServer

__all__ = [
    "DecisionReader",
    "DecisionRequestError",
    "ReadQuestion",
    "ReadResult",
    "decision_reader",
    "score_decision_questions",
]


@dataclass
class ReadResult:
    probabilities: list[float]
    input_tokens: int
    output_tokens: int = 0
    label_mass: float | None = None
    cached_tokens: int = 0


@dataclass(frozen=True)
class DecisionReader:
    """How a deployment reads candidate scores.

    ``pplx`` holds the decision configuration of a checkpoint with a classification head. Without
    it, the generation model's next-token logits are read within ``max_context`` tokens.
    """

    pplx: dict | None = None
    max_context: int | None = None


def _pplx_config(path: Path) -> dict | None:
    config_path = path / "decision_config.json"
    if not config_path.is_file():
        return None
    try:
        config = json.loads(config_path.read_text())
        temperature = float(config["temperature"])
        supported = (
            config.get("attention_mode") == "noncausal_full_attention"
            and config.get("pooling") == "last"
            and len(config.get("codes", ())) == 255
            and len(config.get("token_ids", ())) == 255
            and 0 < temperature < math.inf
            and (path / "readout.safetensors").is_file()
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"unreadable decision checkpoint configuration: {exc!r}") from exc
    if not supported:
        raise ValueError("unsupported decision checkpoint configuration")
    return config


def decision_reader(server: OpenAIServer) -> DecisionReader | None:
    """Return how this server reads candidate scores, or None when it cannot serve decisions."""
    if getattr(server, "use_harmony", False) or getattr(server, "tokenizer", None) is None:
        return None
    generator = server.generator
    model_dir = getattr(generator, "_hf_model_dir", None)
    try:
        config = _pplx_config(Path(model_dir)) if model_dir else None
    except ValueError as exc:
        logger.warning(f"/v1/systemone and /v1/decisions are off: {exc}")
        return None
    if config is not None:
        executor = getattr(generator, "_encoder_executor", None)
        model_config = getattr(executor, "pretrained_config", None)
        architectures = getattr(model_config, "architectures", None) or ()
        if server.encode_batcher is None or "PplxDeciderForDecision" not in architectures:
            logger.warning(
                "/v1/systemone and /v1/decisions are off: serve this decision checkpoint "
                "with trtllm-serve embeddings"
            )
            return None
        return DecisionReader(pplx=config)
    if server.encode_batcher is not None:
        # An embedding checkpoint without a decision head.
        return None
    args = getattr(generator, "args", None)
    max_context = getattr(args, "max_seq_len", None)
    if max_context is not None:
        max_context *= getattr(args, "context_parallel_size", 1)
    return DecisionReader(max_context=max_context)


def _distribution(logits: torch.Tensor, indices: list[int], temperature: float) -> list[float]:
    selected = logits.float()[indices]
    if not torch.isfinite(selected).all():
        raise RuntimeError("the model returned non-finite candidate logits")
    # Shift before applying the temperature so a small, positive temperature cannot overflow.
    return torch.softmax((selected.double() - selected.max()) / temperature, dim=0).tolist()


async def _generate_read(server, row: RenderedDecision) -> ReadResult:
    params = SamplingParams(
        max_tokens=1,
        return_generation_logits=True,
        detokenize=False,
        add_special_tokens=False,
        ignore_eos=True,
    )
    request = server.generator.generate_async(row.token_ids, params)
    try:
        result = await request
    except asyncio.CancelledError:
        request.abort()
        raise
    output = result.outputs[0]
    if output.generation_logits is None or output.generation_logits.shape[0] != 1:
        raise RuntimeError("the model did not return first-token logits")
    logits = output.generation_logits[0, : server._logit_bias_vocab_size()].float()
    probabilities = _distribution(logits, row.label_ids, 1.0)
    mass = logits.log_softmax(dim=-1)[row.label_ids].exp().sum().item()
    if not math.isfinite(mass):
        raise RuntimeError("the model returned a non-finite vocabulary distribution")
    return ReadResult(
        probabilities,
        len(result.prompt_token_ids),
        len(output.token_ids),
        min(1.0, mass),
        result.cached_tokens,
    )


async def _pplx_read(server, row: RenderedDecision, config: dict) -> ReadResult:
    indices = row.code_indices
    if indices is None or row.label_ids != [config["token_ids"][i] for i in indices]:
        raise ValueError("the tokenizer answer codes do not match the checkpoint readout")
    try:
        result = await server.encode_batcher.submit(row.token_ids)
    except InputTooLongError as exc:
        raise DecisionRequestError(str(exc), context_length=True) from exc
    logits = result.logits.flatten()
    if logits.numel() != len(config["codes"]):
        raise RuntimeError("the checkpoint did not return the configured decision head")
    distribution = _distribution(logits, indices, float(config["temperature"]))
    return ReadResult(distribution, len(row.token_ids))


async def score_decision_questions(
    server: OpenAIServer, reader: DecisionReader, state: Any, questions: list[ReadQuestion]
) -> list[ReadResult]:
    config = reader.pplx
    max_context = reader.max_context

    async def read(index: int, row: RenderedDecision) -> ReadResult:
        try:
            if config is not None:
                return await _pplx_read(server, row, config)
            if max_context is not None and len(row.token_ids) >= max_context:
                raise DecisionRequestError(
                    context_length_exceeded_message(max_context, len(row.token_ids)),
                    context_length=True,
                )
            try:
                return await _generate_read(server, row)
            except RequestError as exc:
                if not is_context_length_exceeded_message(str(exc)):
                    raise
                raise DecisionRequestError(str(exc), context_length=True) from exc
        except Exception as exc:
            if isinstance(exc, DecisionRequestError):
                exc.index = index
            rendering.cancel()
            raise

    rows = render_decisions(
        RenderResources.from_server(server), state, questions, config["codes"] if config else None
    )
    pending = []
    try:
        with anyio.CancelScope() as rendering:
            async for row in rows:
                pending.append(asyncio.create_task(read(len(pending), row)))
                # Submit this row before starting the next render.
                await asyncio.sleep(0)
        return await asyncio.gather(*pending)
    finally:
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await rows.aclose()
