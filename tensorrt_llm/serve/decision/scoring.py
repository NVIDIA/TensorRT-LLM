# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read candidate probabilities from a generation model or a checkpoint decision head."""

from __future__ import annotations

import asyncio
import math
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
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
from tensorrt_llm.mapping import CpType
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve.encode_batcher import InputTooLongError
from tensorrt_llm.serve.render.decisions import (
    DecisionRequestError,
    LargePromptEncodeGate,
    ReadQuestion,
    RenderedDecision,
    _control_pattern,
    added_vocab_ids,
    control_marker_token_ids,
    probe_decision_template,
    read_added_tokens,
    render_generation_decisions,
    resolve_template_source,
)
from tensorrt_llm.serve.render.mammoth_decision import (
    MAMMOTH_MAX_SEQ_LEN,
    MAMMOTH_SYSTEM_PROMPT,
    load_mammoth_decision_config,
    render_mammoth_decisions,
    verify_mammoth_slots,
)
from tensorrt_llm.serve.render.pplx_decision import (
    _PPLX_SYSTEM,
    PPLX_DECIDER_ARCHITECTURE,
    PPLX_DECIDER_NUM_LABELS,
    load_pplx_decision_config,
    render_pplx_decisions,
)
from tensorrt_llm.serve.render.resources import RenderResources

if TYPE_CHECKING:
    from fastapi import Request

    from tensorrt_llm.serve.openai_server import OpenAIServer

__all__ = [
    "DecisionControlTokenError",
    "DecisionReadout",
    "DecisionRequestError",
    "GenerationLogitsReadout",
    "MammothReadout",
    "PplxHeadReadout",
    "ReadQuestion",
    "ReadResult",
    "decision_reader",
    "score_decision_questions",
]


class DecisionControlTokenError(RuntimeError):
    """Raised when the model's top next token at the answer position is a control marker."""


@dataclass
class ReadResult:
    probabilities: list[float]
    input_tokens: int
    output_tokens: int = 0
    label_mass: float | None = None
    cached_tokens: int = 0


def _distribution(logits: torch.Tensor, indices: list[int], temperature: float) -> list[float]:
    selected = logits[indices].float()
    if not torch.isfinite(selected).all():
        raise RuntimeError("the model returned non-finite candidate logits")
    # Shift before applying the temperature so a small, positive temperature cannot overflow.
    return torch.softmax((selected.double() - selected.max()) / temperature, dim=0).tolist()


def _grouped_distribution(logits: torch.Tensor, groups: list[list[int]]) -> list[float]:
    flat = [tid for group in groups for tid in group]
    selected = logits[flat].float()
    if not torch.isfinite(selected).all():
        raise RuntimeError("the model returned non-finite candidate logits")
    scores = torch.stack([torch.logsumexp(logits[group].double(), dim=0) for group in groups])
    return torch.softmax(scores - scores.max(), dim=0).tolist()


def _normalize_eos_ids(eos: Any) -> frozenset[int]:
    if isinstance(eos, int) and not isinstance(eos, bool):
        return frozenset({eos})
    if isinstance(eos, (list, tuple, set, frozenset)):
        return frozenset(tid for tid in eos if isinstance(tid, int) and not isinstance(tid, bool))
    return frozenset()


def _generator_eos_ids(generator: Any) -> frozenset[int]:
    gen_config = getattr(generator, "_generation_config", None)
    return _normalize_eos_ids(getattr(gen_config, "eos_token_id", None)) | _normalize_eos_ids(
        getattr(generator, "_config_eos_token_id", None)
    )


def _is_prompt_limit_error(message: str) -> bool:
    return (
        is_context_length_exceeded_message(message) or "should not exceed max_num_tokens" in message
    )


def _prompt_bounds(args: Any) -> tuple[int | None, int | None]:
    """Return ``(max_context_to_report, max_prompt_tokens)`` for a generation server."""
    cp = max(args.context_parallel_size, args.parallel_config.cp_size)
    if cp > 1 and args.cp_config is not None and args.cp_config.cp_type == CpType.ULYSSES:
        cp = 1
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


class DecisionReadout(ABC):
    """Interface for a model-specific candidate-probability readout."""

    max_choices: int

    @abstractmethod
    def render(
        self, res: RenderResources, state: Any, questions: list[ReadQuestion]
    ) -> AsyncGenerator[RenderedDecision, None]:
        """Yield rendered prompt and candidate label IDs for each question in order."""

    @abstractmethod
    async def read(
        self,
        server: OpenAIServer,
        row: RenderedDecision,
        *,
        raw_request: Request | None = None,
    ) -> ReadResult:
        """Score one rendered question against the loaded backend."""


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
    prompt_input: Any = (
        {
            "prompt_token_ids": row.token_ids,
            "attention_block_prefix_len": row.attention_block_prefix_len,
        }
        if row.attention_block_prefix_len is not None
        else row.token_ids
    )
    if row.cache_salt is not None:
        request = server.generator.generate_async(prompt_input, params, cache_salt=row.cache_salt)
    else:
        request = server.generator.generate_async(prompt_input, params)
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
        probabilities = _distribution(logits, row.label_ids, row.temperature)
    top_val, top_idx = torch.max(logits, dim=0)
    if not torch.isfinite(top_val):
        raise RuntimeError("the model returned a non-finite vocabulary distribution")
    if control_markers:
        top_id = int(top_idx.item())
        if (
            top_id in control_markers
            and top_id not in row.label_ids
            and top_val.item() > logits[row.label_ids].max().item()
        ):
            raise DecisionControlTokenError(
                f"the model opened a control token ({control_markers[top_id]!r}) at the answer position"
            )
    weights = (logits - top_val).exp()
    total_weight = weights.sum().item()
    label_weight = weights[row.label_ids].sum().item()
    if not (math.isfinite(total_weight) and total_weight > 0 and math.isfinite(label_weight)):
        raise RuntimeError("the model returned a non-finite vocabulary distribution")
    mass = label_weight / total_weight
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


@dataclass(frozen=True)
class GenerationLogitsReadout(DecisionReadout):
    """Read candidate probabilities from first-token generation logits."""

    max_context: int | None = None
    max_prompt_tokens: int | None = None
    label_cache: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)
    control_pattern: re.Pattern[str] | None = field(default=None, compare=False, repr=False)
    control_pattern_ready: bool = field(default=False, compare=False, repr=False)
    control_markers: dict[int, str] | None = field(default=None, compare=False, repr=False)
    added_token_ids: frozenset[int] | None = field(default=None, compare=False, repr=False)
    large_encode_gate: LargePromptEncodeGate = field(
        default_factory=LargePromptEncodeGate, compare=False, repr=False
    )
    max_choices: int = 255

    @classmethod
    def _capability_unavailable_reason(
        cls, server: OpenAIServer, res: RenderResources
    ) -> str | None:
        """Return template-independent reasons ``server`` cannot serve generation-logit reads."""
        if getattr(server, "use_harmony", False) or getattr(server, "tokenizer", None) is None:
            return "Harmony or tokenizer-less server"
        unavailable = res.extension.decision_unavailable_reason()
        if unavailable is not None:
            return unavailable
        if getattr(server, "encode_batcher", None) is not None:
            return "embedding checkpoint without a decision head"
        if getattr(res.hf_config, "is_encoder_decoder", False) or getattr(
            getattr(server.generator, "_hf_model_config", None), "is_encoder_decoder", False
        ):
            return "encoder-decoder models are not supported for decision reads"
        # VisualGen and MultimodalEncoder servers never mount decision endpoints; narrow
        # ``args`` from the generator union so generation fields are read directly.
        args: Any = server.generator.args
        spec = args.speculative_config
        if spec is not None and (
            isinstance(spec, AutoDecodingConfig) or spec.spec_dec_mode.use_one_engine()
        ):
            # AUTO becomes suffix-automaton decoding, a one-engine mode, when the executor starts.
            return "one-model speculative decoding does not return generation logits"
        if args.num_postprocess_workers > 0:
            return "postprocess workers do not accept generation logits"
        if (args.max_beam_width or 1) > 1:
            return (
                f"decision reads run at beam width 1 and this server requires {args.max_beam_width}"
            )
        return None

    @classmethod
    def unavailable_reason(cls, server: OpenAIServer, res: RenderResources) -> str | None:
        """Return why ``server`` cannot serve generation-logit decision reads, or ``None``."""
        reason = cls._capability_unavailable_reason(server, res)
        if reason is not None:
            return reason
        try:
            probe_decision_template(res)
        except (ValueError, TypeError, jinja2.TemplateError) as exc:
            return str(exc)
        return None

    def _effective_prompt_limit(self) -> int | None:
        if self.max_prompt_tokens is not None:
            return self.max_prompt_tokens
        return self.max_context - 1 if self.max_context is not None else None

    def render(
        self, res: RenderResources, state: Any, questions: list[ReadQuestion]
    ) -> AsyncGenerator[RenderedDecision, None]:
        return render_generation_decisions(
            res,
            state,
            questions,
            label_cache=self.label_cache,
            controls=self.control_pattern,
            controls_ready=self.control_pattern_ready,
            added_ids=self.added_token_ids,
            max_prompt_tokens=self._effective_prompt_limit(),
            max_context=self.max_context,
            large_encode_gate=self.large_encode_gate,
        )

    async def read(
        self,
        server: OpenAIServer,
        row: RenderedDecision,
        *,
        raw_request: Request | None = None,
    ) -> ReadResult:
        limit = self._effective_prompt_limit()
        if limit is not None and len(row.token_ids) > limit:
            reported = self.max_context if self.max_context is not None else limit
            raise DecisionRequestError(
                context_length_exceeded_message(reported, len(row.token_ids)),
                context_length=True,
            )
        markers = self.control_markers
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


@dataclass(frozen=True)
class PplxHeadReadout(DecisionReadout):
    """Read calibrated candidate probabilities from a PPLX-Decider classification head."""

    config: dict[str, Any]
    max_input_tokens: int | None = field(default=None, compare=False, repr=False)
    control_pattern: re.Pattern[str] | None = field(default=None, compare=False, repr=False)
    control_pattern_ready: bool = field(default=False, compare=False, repr=False)
    added_token_ids: frozenset[int] | None = field(default=None, compare=False, repr=False)
    large_encode_gate: LargePromptEncodeGate = field(
        default_factory=LargePromptEncodeGate, compare=False, repr=False
    )
    max_choices: int = PPLX_DECIDER_NUM_LABELS

    @classmethod
    def try_from_server(
        cls, server: OpenAIServer, res: RenderResources
    ) -> tuple[PplxHeadReadout | None, str | None]:
        """Attempt to build a PPLX readout for ``server``.

        Returns ``(readout, None)`` when mounted, ``(None, reason)`` when a PPLX checkpoint is
        present but misconfigured, or ``(None, None)`` when ``server`` is not a PPLX checkpoint.
        """
        generator = server.generator
        model_dir = getattr(generator, "_hf_model_dir", None)
        try:
            config = load_pplx_decision_config(Path(model_dir)) if model_dir else None
        except ValueError as exc:
            return None, str(exc)
        if config is None:
            return None, None
        executor = getattr(generator, "_encoder_executor", None)
        model_config = getattr(executor, "pretrained_config", None)
        architectures = getattr(model_config, "architectures", None) or ()
        if server.encode_batcher is None or PPLX_DECIDER_ARCHITECTURE not in architectures:
            return None, "serve this decision checkpoint with trtllm-serve embeddings"
        try:
            probe_decision_template(res, check_assistant_turn=False, system=_PPLX_SYSTEM)
        except (ValueError, TypeError, jinja2.TemplateError) as exc:
            return None, str(exc)
        inner_tokenizer = getattr(res.tokenizer, "tokenizer", res.tokenizer)
        template_source = resolve_template_source(res)
        added_tokens = read_added_tokens(inner_tokenizer)
        return (
            cls(
                config=config,
                max_input_tokens=getattr(server.encode_batcher, "_max_input_len", None),
                control_pattern=_control_pattern(
                    inner_tokenizer,
                    template_source=template_source,
                    added_tokens=added_tokens,
                ),
                control_pattern_ready=True,
                added_token_ids=added_vocab_ids(inner_tokenizer, added_tokens=added_tokens),
            ),
            None,
        )

    def render(
        self, res: RenderResources, state: Any, questions: list[ReadQuestion]
    ) -> AsyncGenerator[RenderedDecision, None]:
        return render_pplx_decisions(
            res,
            state,
            questions,
            self.config["codes"],
            controls=self.control_pattern,
            controls_ready=self.control_pattern_ready,
            added_ids=self.added_token_ids,
            max_input_tokens=self.max_input_tokens,
            large_encode_gate=self.large_encode_gate,
        )

    async def read(
        self,
        server: OpenAIServer,
        row: RenderedDecision,
        *,
        raw_request: Request | None = None,
    ) -> ReadResult:
        return await _pplx_read(server, row, self.config)


@dataclass(frozen=True)
class MammothReadout(DecisionReadout):
    """Read calibrated candidate probabilities from a Mammoth-1 block-bidirectional checkpoint."""

    slot_ids: list[int]
    temperatures: dict[str, float] = field(default_factory=dict)
    max_context: int = MAMMOTH_MAX_SEQ_LEN
    max_prompt_tokens: int = MAMMOTH_MAX_SEQ_LEN
    control_pattern: re.Pattern[str] | None = field(default=None, compare=False, repr=False)
    control_pattern_ready: bool = field(default=False, compare=False, repr=False)
    control_markers: dict[int, str] | None = field(default=None, compare=False, repr=False)
    large_encode_gate: LargePromptEncodeGate = field(
        default_factory=LargePromptEncodeGate, compare=False, repr=False
    )
    max_choices: int = 255

    @classmethod
    def try_from_server(
        cls, server: OpenAIServer, res: RenderResources
    ) -> tuple[MammothReadout | None, str | None]:
        """Attempt to build a Mammoth-1 readout for ``server``.

        Returns ``(readout, None)`` when mounted, ``(None, reason)`` when a Mammoth checkpoint is
        present but misconfigured, or ``(None, None)`` when ``server`` is not a Mammoth checkpoint.
        """
        generator = server.generator
        model_dir = getattr(generator, "_hf_model_dir", None)
        try:
            config = load_mammoth_decision_config(Path(model_dir)) if model_dir else None
        except ValueError as exc:
            return None, str(exc)
        if config is None:
            return None, None
        reason = GenerationLogitsReadout._capability_unavailable_reason(server, res)
        if reason is not None:
            return None, reason
        try:
            probe_decision_template(res, check_assistant_turn=False, system=MAMMOTH_SYSTEM_PROMPT)
        except (ValueError, TypeError, jinja2.TemplateError) as exc:
            return None, str(exc)
        inner_tokenizer = getattr(res.tokenizer, "tokenizer", res.tokenizer)
        try:
            slot_ids = verify_mammoth_slots(inner_tokenizer, int(config["n_slots"]))
        except ValueError as exc:
            return None, str(exc)
        args: Any = generator.args
        srv_max_context, srv_max_prompt = _prompt_bounds(args)
        trained_limit = int(config["max_seq_len"])
        max_context = (
            min(trained_limit, srv_max_context) if srv_max_context is not None else trained_limit
        )
        max_prompt_tokens = (
            min(trained_limit, srv_max_prompt) if srv_max_prompt is not None else trained_limit
        )
        template_source = resolve_template_source(res)
        added_tokens = read_added_tokens(inner_tokenizer)
        return (
            cls(
                slot_ids=slot_ids,
                temperatures=dict(config["temperatures"]),
                max_context=max_context,
                max_prompt_tokens=max_prompt_tokens,
                control_pattern=_control_pattern(
                    inner_tokenizer,
                    template_source=template_source,
                    added_tokens=added_tokens,
                ),
                control_pattern_ready=True,
                control_markers=control_marker_token_ids(
                    inner_tokenizer,
                    template_source=template_source,
                    extra_eos_ids=_generator_eos_ids(generator),
                    added_tokens=added_tokens,
                ),
                max_choices=min(255, len(slot_ids)),
            ),
            None,
        )

    def render(
        self, res: RenderResources, state: Any, questions: list[ReadQuestion]
    ) -> AsyncGenerator[RenderedDecision, None]:
        return render_mammoth_decisions(
            res,
            state,
            questions,
            self.slot_ids,
            temperatures=self.temperatures,
            controls=self.control_pattern,
            controls_ready=self.control_pattern_ready,
            max_prompt_tokens=self.max_prompt_tokens,
            max_context=self.max_context,
            large_encode_gate=self.large_encode_gate,
        )

    async def read(
        self,
        server: OpenAIServer,
        row: RenderedDecision,
        *,
        raw_request: Request | None = None,
    ) -> ReadResult:
        if len(row.token_ids) > self.max_prompt_tokens:
            raise DecisionRequestError(
                context_length_exceeded_message(self.max_context, len(row.token_ids)),
                context_length=True,
            )
        try:
            return await _generate_read(
                server, row, raw_request=raw_request, control_markers=self.control_markers
            )
        except RequestError as exc:
            if not _is_prompt_limit_error(str(exc)):
                raise
            raise DecisionRequestError(str(exc), context_length=True) from exc


def decision_reader(server: OpenAIServer) -> DecisionReadout | None:
    """Return how this server reads candidate scores, or None when it cannot serve decisions."""
    if getattr(server, "use_harmony", False) or getattr(server, "tokenizer", None) is None:
        return None
    res = RenderResources.from_server(server)
    pplx_readout, pplx_reason = PplxHeadReadout.try_from_server(server, res)
    if pplx_readout is not None:
        return pplx_readout
    if pplx_reason is not None:
        logger.warning(f"/v1/systemone and /v1/decisions are off: {pplx_reason}")
        return None
    mammoth_readout, mammoth_reason = MammothReadout.try_from_server(server, res)
    if mammoth_readout is not None:
        return mammoth_readout
    if mammoth_reason is not None:
        logger.warning(f"/v1/systemone and /v1/decisions are off: {mammoth_reason}")
        return None
    if getattr(server, "encode_batcher", None) is not None:
        return None
    reason = GenerationLogitsReadout.unavailable_reason(server, res)
    if reason is not None:
        logger.warning(f"/v1/systemone and /v1/decisions are off: {reason}")
        return None
    args: Any = server.generator.args
    max_context, max_prompt_tokens = _prompt_bounds(args)
    inner_tokenizer = getattr(res.tokenizer, "tokenizer", res.tokenizer)
    template_source = resolve_template_source(res)
    added_tokens = read_added_tokens(inner_tokenizer)
    return GenerationLogitsReadout(
        max_context=max_context,
        max_prompt_tokens=max_prompt_tokens,
        control_pattern=_control_pattern(
            inner_tokenizer,
            template_source=template_source,
            added_tokens=added_tokens,
        ),
        control_pattern_ready=True,
        control_markers=control_marker_token_ids(
            inner_tokenizer,
            template_source=template_source,
            extra_eos_ids=_generator_eos_ids(server.generator),
            added_tokens=added_tokens,
        ),
        added_token_ids=added_vocab_ids(inner_tokenizer, added_tokens=added_tokens),
    )


async def score_decision_questions(
    server: OpenAIServer,
    reader: DecisionReadout,
    state: Any,
    questions: list[ReadQuestion],
    *,
    raw_request: Request | None = None,
) -> list[ReadResult]:
    """Render and score all decision questions in request order.

    Args:
        server: Running :class:`OpenAIServer` providing generation or embedding execution.
        reader: Selected :class:`DecisionReadout` for the loaded model.
        state: Shared evidence text or JSON value.
        questions: Normalized decision questions in request order.
        raw_request: Optional FastAPI request used to record per-read server metrics.

    Returns:
        Per-question :class:`ReadResult` instances aligned with ``questions``.
    """

    async def read(index: int, row: RenderedDecision) -> ReadResult:
        try:
            return await reader.read(server, row, raw_request=raw_request)
        except Exception as exc:
            if isinstance(exc, DecisionRequestError):
                exc.index = index
            rendering.cancel()
            raise

    rows = reader.render(RenderResources.from_server(server), state, questions)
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
