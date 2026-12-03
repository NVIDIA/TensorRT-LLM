# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read candidate probabilities from a generation model or a checkpoint decision head."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio
import jinja2
import torch

from tensorrt_llm.executor.utils import (
    RequestError,
    context_length_exceeded_message,
    is_context_length_exceeded_message,
)
from tensorrt_llm.llmapi.llm_args import AutoDecodingConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve.encode_batcher import InputTooLongError
from tensorrt_llm.serve.render.decisions import (
    DecisionRequestError,
    ReadQuestion,
    RenderedDecision,
    control_marker_token_ids,
    probe_decision_template,
    render_decisions,
)
from tensorrt_llm.serve.render.resources import RenderResources

if TYPE_CHECKING:
    from fastapi import Request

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
    it, the generation model's next-token logits are read up to ``max_prompt_tokens`` prompt tokens
    (reporting ``max_context`` in context-length errors).
    """

    pplx: dict[str, Any] | None = None
    max_context: int | None = None
    max_prompt_tokens: int | None = None
    label_cache: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)


def _pplx_config(path: Path) -> dict[str, Any] | None:
    config_path = path / "decision_config.json"
    if not config_path.is_file():
        return None
    try:
        config = json.loads(config_path.read_text())
        if not isinstance(config, dict):
            raise TypeError("decision_config.json must be a JSON object")
        temperature = float(config["temperature"])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"unreadable decision checkpoint configuration: {exc!r}") from exc

    failures: list[str] = []
    if config.get("attention_mode") != "noncausal_full_attention":
        failures.append("attention_mode must be 'noncausal_full_attention'")
    if config.get("pooling") != "last":
        failures.append("pooling must be 'last'")
    codes = config.get("codes")
    if not isinstance(codes, list) or len(codes) != 255:
        failures.append("codes must have 255 entries")
    token_ids = config.get("token_ids")
    if not isinstance(token_ids, list) or len(token_ids) != 255:
        failures.append("token_ids must have 255 entries")
    if not (0 < temperature < math.inf):
        failures.append("temperature must be finite and positive")
    if not (path / "readout.safetensors").is_file():
        failures.append("missing readout.safetensors")
    if failures:
        raise ValueError(f"unsupported decision checkpoint configuration: {'; '.join(failures)}")
    return config


def _prompt_bounds(args: Any) -> tuple[int | None, int | None]:
    """Return ``(max_context_to_report, max_prompt_tokens)`` for a generation server."""
    cp = max(args.context_parallel_size, args.parallel_config.cp_size)
    seq_bound: tuple[int, int] | None = None
    if args.max_seq_len is not None:
        seq_limit = args.max_seq_len * cp
        seq_bound = (seq_limit, seq_limit - 1)
    num_bound: tuple[int, int] | None = None
    if not args.enable_chunked_prefill and args.max_num_tokens:
        num_limit = args.max_num_tokens * cp
        num_bound = (num_limit, num_limit)
    if seq_bound is not None and num_bound is not None:
        return seq_bound if seq_bound[1] <= num_bound[1] else num_bound
    if seq_bound is not None:
        return seq_bound
    if num_bound is not None:
        return num_bound
    return None, None


def decision_reader(server: OpenAIServer) -> DecisionReader | None:
    """Return how this server reads candidate scores, or None when it cannot serve decisions."""
    if server.use_harmony or server.tokenizer is None:
        return None
    res = RenderResources.from_server(server)
    unavailable = res.extension.decision_unavailable_reason()
    if unavailable is not None:
        logger.warning(f"/v1/systemone and /v1/decisions are off: {unavailable}")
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
        try:
            probe_decision_template(res)
        except (ValueError, jinja2.TemplateError) as exc:
            logger.warning(f"/v1/systemone and /v1/decisions are off: {exc}")
            return None
        return DecisionReader(pplx=config)
    if server.encode_batcher is not None:
        # An embedding checkpoint without a decision head.
        return None
    # VisualGen and MultimodalEncoder servers never mount decision endpoints; narrow
    # ``args`` from the generator union so generation fields are read directly.
    args: Any = generator.args
    spec = args.speculative_config
    if spec is not None and (
        isinstance(spec, AutoDecodingConfig) or spec.spec_dec_mode.use_one_engine()
    ):
        # AUTO becomes suffix-automaton decoding, a one-engine mode, when the executor starts.
        reason = "one-model speculative decoding does not return generation logits"
    elif args.num_postprocess_workers > 0:
        reason = "postprocess workers do not accept generation logits"
    elif (args.max_beam_width or 1) > 1:
        reason = (
            f"decision reads run at beam width 1 and this server requires {args.max_beam_width}"
        )
    else:
        reason = None
    if reason is not None:
        logger.warning(f"/v1/systemone and /v1/decisions are off: {reason}")
        return None
    try:
        probe_decision_template(res)
    except (ValueError, jinja2.TemplateError) as exc:
        logger.warning(f"/v1/systemone and /v1/decisions are off: {exc}")
        return None
    max_context, max_prompt_tokens = _prompt_bounds(args)
    return DecisionReader(max_context=max_context, max_prompt_tokens=max_prompt_tokens)


def _distribution(logits: torch.Tensor, indices: list[int], temperature: float) -> list[float]:
    selected = logits.float()[indices]
    if not torch.isfinite(selected).all():
        raise RuntimeError("the model returned non-finite candidate logits")
    # Shift before applying the temperature so a small, positive temperature cannot overflow.
    return torch.softmax((selected.double() - selected.max()) / temperature, dim=0).tolist()


def _grouped_distribution(logits: torch.Tensor, groups: list[list[int]]) -> list[float]:
    flat = [tid for group in groups for tid in group]
    selected = logits.float()[flat]
    if not torch.isfinite(selected).all():
        raise RuntimeError("the model returned non-finite candidate logits")
    scores = torch.stack([torch.logsumexp(logits.double()[group], dim=0) for group in groups])
    return torch.softmax(scores - scores.max(), dim=0).tolist()


async def _generate_read(
    server: OpenAIServer,
    row: RenderedDecision,
    *,
    raw_request: Request | None = None,
    control_markers: dict[int, str] | None = None,
) -> ReadResult:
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
    if raw_request is not None:
        await server._extract_metrics(result, raw_request)
    output = result.outputs[0]
    if output.generation_logits is None or output.generation_logits.shape[0] != 1:
        raise RuntimeError("the model did not return first-token logits")
    logits = output.generation_logits[0, : server._logit_bias_vocab_size()].float()
    if row.label_groups is not None:
        probabilities = _grouped_distribution(logits, row.label_groups)
    else:
        probabilities = _distribution(logits, row.label_ids, 1.0)
    if control_markers:
        top_id = int(torch.argmax(logits).item())
        if (
            top_id in control_markers
            and top_id not in row.label_ids
            and logits[top_id].item() > logits[row.label_ids].max().item()
        ):
            raise RuntimeError(
                f"the model opened a control token ({control_markers[top_id]!r}) at the answer position"
            )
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


async def _pplx_read(
    server: OpenAIServer, row: RenderedDecision, config: dict[str, Any]
) -> ReadResult:
    indices = row.code_indices
    if indices is None or row.label_ids != [config["token_ids"][i] for i in indices]:
        raise ValueError("the tokenizer answer codes do not match the checkpoint readout")
    assert server.encode_batcher is not None
    try:
        result = await server.encode_batcher.submit(row.token_ids)
    except InputTooLongError as exc:
        raise DecisionRequestError(str(exc), context_length=True) from exc
    logits = result.logits.flatten()
    if logits.numel() != len(config["codes"]):
        raise RuntimeError("the checkpoint did not return the configured decision head")
    distribution = _distribution(logits, indices, float(config["temperature"]))
    return ReadResult(distribution, len(row.token_ids))


def _is_prompt_limit_error(message: str) -> bool:
    return (
        is_context_length_exceeded_message(message) or "should not exceed max_num_tokens" in message
    )


async def score_decision_questions(
    server: OpenAIServer,
    reader: DecisionReader,
    state: Any,
    questions: list[ReadQuestion],
    *,
    raw_request: Request | None = None,
) -> list[ReadResult]:
    """Render and score all decision questions in request order.

    Args:
        server: Running :class:`OpenAIServer` providing generation or embedding execution.
        reader: Selected :class:`DecisionReader` describing the model readout and prompt bounds.
        state: Shared evidence text or JSON value.
        questions: Normalized decision questions in request order.
        raw_request: Optional FastAPI request used to record per-read server metrics.

    Returns:
        Per-question :class:`ReadResult` instances aligned with ``questions``.
    """
    config = reader.pplx
    max_context = reader.max_context
    max_prompt_tokens = (
        reader.max_prompt_tokens
        if reader.max_prompt_tokens is not None
        else (max_context - 1 if max_context is not None else None)
    )
    tokenizer = getattr(server, "tokenizer", None)
    inner_tokenizer = getattr(tokenizer, "tokenizer", tokenizer) if tokenizer is not None else None
    markers = (
        control_marker_token_ids(inner_tokenizer)
        if config is None
        and inner_tokenizer is not None
        and hasattr(inner_tokenizer, "get_added_vocab")
        else None
    )

    async def read(index: int, row: RenderedDecision) -> ReadResult:
        try:
            if config is not None:
                return await _pplx_read(server, row, config)
            if max_prompt_tokens is not None and len(row.token_ids) > max_prompt_tokens:
                reported = max_context if max_context is not None else max_prompt_tokens
                raise DecisionRequestError(
                    context_length_exceeded_message(reported, len(row.token_ids)),
                    context_length=True,
                )
            try:
                if raw_request is not None or markers:
                    return await _generate_read(
                        server, row, raw_request=raw_request, control_markers=markers
                    )
                return await _generate_read(server, row)
            except RequestError as exc:
                if not _is_prompt_limit_error(str(exc)):
                    raise
                raise DecisionRequestError(str(exc), context_length=True) from exc
        except Exception as exc:
            if isinstance(exc, DecisionRequestError):
                exc.index = index
            rendering.cancel()
            raise

    rows = render_decisions(
        RenderResources.from_server(server),
        state,
        questions,
        config["codes"] if config else None,
        label_cache=reader.label_cache,
    )
    pending: list[asyncio.Task[ReadResult]] = []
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
