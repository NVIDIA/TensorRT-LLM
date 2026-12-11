# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FLUX.3-klein text encoder of the sm_107 target, loaded and run as the built-in (V1) pipeline
loads and runs it (``Flux3Pipeline.load_standard_components``, ``_tokenize`` and
``_encode_prompt``).

The Qwen3-VL model of the diffusers ``text_encoder/`` folder in the pipeline dtype, trimmed on
the host after the deepest of ``HIDDEN_STATE_LAYERS`` (``trim_for_text``: final norm dropped,
vision tower removed), then moved to the device; its ``AutoProcessor`` applies the chat
template. A prompt is right-padded to its window (``padded_text_length``: a multiple of 80
tokens, at most ``TEXT_MAX_TOKENS``), padding tokens sit at position id
``PADDING_POSITION_ID``, and the selected hidden states are stacked along channels,
``[1, L, 8 * 2560]`` in the encoder's dtype. The forward runs eagerly (``encode_prompt``), or,
with ``text_rms_norm`` (on by default), as a CUDA graph per warmup text window
(``TextEncoderGraphs``).

Levers (``levers.py``), each keeping the context bitwise:

- ``text_rms_norm`` (on by default: ``levers.DEFAULT``): every Qwen3-VL RMSNorm of the language
  model runs the ``text_rms_norm`` op (``ops/norm``): two Triton kernels around ATen's mean
  that reproduce the eager body bit for bit, three launches instead of eight. It takes a bf16
  encoder (the default leaves it out for another pipeline dtype). The op is opaque to
  torch.compile, so with it the pipeline also runs the encoder as the sm_120 target does:
  torch.compile'd (``dynamic=False``, ``emulate_precision_casts``) and captured at warmup as
  one CUDA graph per warmup text window, each kept only if its replay is bitwise the eager
  forward (``TextEncoderGraphs``). A window without a graph, and a prompt that fills its
  window (no padding), run eagerly.
- ``copy_removals``: the selected hidden states are concatenated along channels by one
  ``torch.cat`` (``encode_prompt(..., cat=True)``) instead of stack, permute and reshape.
"""

from __future__ import annotations

import time
from typing import AbstractSet, Any, Callable, Dict, Sequence, Set, Tuple

import torch
from torch import Tensor, nn
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

# V1 imports (each listed in the FLUX.3 V1 dependency test): the text conditioning recipe.
from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import (
    HIDDEN_STATE_LAYERS,
    PADDING_POSITION_ID,
    TEXT_MAX_TOKENS,
    padded_text_length,
    trim_for_text,
)

#: torch.compile options of the CUDA-graphed forward (the sm_120 target's): Inductor keeps
#: eager's bf16 roundings and captures no CUDA graph of its own (``TextEncoderGraphs`` does).
_COMPILE_OPTIONS = {"emulate_precision_casts": True, "triton.cudagraphs": False}


class _TextRMSNorm(nn.Module):
    """A Qwen3-VL RMSNorm (same weight and epsilon) run as the ``text_rms_norm`` op."""

    def __init__(
        self, norm: Callable[[Tensor, Tensor, float], Tensor], weight: nn.Parameter, eps: float
    ) -> None:
        super().__init__()
        self.norm = norm
        self.weight = weight
        self.variance_epsilon = eps

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x, self.weight, self.variance_epsilon)


def _use_text_rms_norm(text_encoder: nn.Module) -> None:
    """Replace every Qwen3-VL RMSNorm of the language model by ``_TextRMSNorm``."""
    # Imported here, so the default path neither imports the op's Triton kernels nor
    # registers the op.
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm

    from ..ops.norm.text_rms_norm import text_rms_norm

    language_model = text_encoder.model.language_model
    for name, module in list(language_model.named_modules()):
        if isinstance(module, Qwen3VLTextRMSNorm):
            parent, _, child = name.rpartition(".")
            language_model.get_submodule(parent).add_module(
                child, _TextRMSNorm(text_rms_norm, module.weight, module.variance_epsilon)
            )


def load(
    text_encoder_dir: str,
    dtype: torch.dtype,
    device: torch.device,
    levers: AbstractSet[str] = frozenset(),
) -> Tuple[nn.Module, Any]:
    """The trimmed Qwen3-VL model (on ``device``, eval) and its processor."""
    if "text_rms_norm" in levers and dtype != torch.bfloat16:
        raise ValueError(f"lever text_rms_norm takes a bf16 text encoder, got {dtype}")
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(text_encoder_dir, dtype=dtype)
    # Trimmed on the host, so the dropped layers and vision tower never reach the GPU.
    trim_for_text(text_encoder, max(HIDDEN_STATE_LAYERS))
    if "text_rms_norm" in levers:
        _use_text_rms_norm(text_encoder)
    processor = AutoProcessor.from_pretrained(text_encoder_dir)
    return text_encoder.to(device).eval(), processor


def tokenize(processor: Any, prompt: str) -> Tuple[Tensor, Tensor]:
    """Token ids and attention mask, each [1, L], of the chat-templated, right-padded prompt."""
    text = processor.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    tokenizer = processor.tokenizer
    num_tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=TEXT_MAX_TOKENS)[
        "input_ids"
    ].shape[1]
    length = padded_text_length(num_tokens)
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        padding_side="right",
        truncation=True,
        max_length=length,
    )
    return inputs["input_ids"], inputs["attention_mask"]


def _hidden_context(
    model: nn.Module, dtype: torch.dtype, input_ids: Tensor, attention_mask: Tensor, cat: bool
) -> Tensor:
    """``encode_prompt``'s forward on device ids and mask: the eager body and the compiled,
    CUDA-graphed one (``TextEncoderGraphs``). No host reads, no syncs."""
    position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None].masked_fill(
        attention_mask == 0, PADDING_POSITION_ID
    )
    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        output_hidden_states=True,
        use_cache=False,
    )
    if cat:
        selected = [output.hidden_states[k] for k in HIDDEN_STATE_LAYERS]
        return torch.cat(selected, dim=-1).to(dtype)
    stacked = torch.stack([output.hidden_states[k] for k in HIDDEN_STATE_LAYERS], dim=1)
    stacked = stacked.to(dtype)
    batch, num_layers, length, hidden = stacked.shape
    return stacked.permute(0, 2, 1, 3).reshape(batch, length, num_layers * hidden)


@torch.inference_mode()
def encode_prompt(
    text_encoder: nn.Module, input_ids: Tensor, attention_mask: Tensor, cat: bool = False
) -> Tensor:
    """Stacked HIDDEN_STATE_LAYERS hidden states [1, L, layers * hidden], text encoder dtype.

    ``cat`` (``copy_removals``) builds the same layer-major channels with one ``torch.cat``.
    """
    device = text_encoder.device
    input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
    return _hidden_context(text_encoder.model, text_encoder.dtype, input_ids, attention_mask, cat)


class TextEncoderGraphs:
    """``encode_prompt`` of one loaded text encoder, replayed from a CUDA graph per captured
    text window: the sm_120 target's ``Flux3KleinTextEncoder`` warmup / encode mechanism.

    ``capture`` (pipeline warmup, once per window) compiles the forward (``_hidden_context``;
    ``torch.compile``, ``dynamic=False``, ``_COMPILE_OPTIONS``) at the window, runs it twice and
    once on a side stream, captures it as a CUDA graph, and keeps the graph only if its replay
    is bitwise ``encode_prompt`` on the capture prompt and on another prompt of the window.
    ``encode`` copies a prompt's ids and mask into the graph's inputs, replays it and returns a
    copy of its context; a window without a graph runs ``encode_prompt`` eagerly, as before.

    The compiled region reads nothing on the host (the positions and the 4D mask are built on
    the device), so one graph serves every padded prompt of its window. A prompt that fills its
    window (mask all ones) runs eagerly: eager Transformers then drops the mask and runs causal
    SDPA, while the compiled trace always applies the 4D mask, another SDPA kernel and so not
    the same bits.

    A graph bakes in the weights' addresses: the encoder stays where it was loaded (routing
    declines CPU offload). Build this only on an encoder whose RMSNorms run the
    ``text_rms_norm`` op, which keeps Inductor from fusing and reordering their reductions.
    """

    def __init__(self, text_encoder: nn.Module, cat: bool = False) -> None:
        self.text_encoder = text_encoder
        self.cat = cat
        model, dtype = text_encoder.model, text_encoder.dtype

        def forward(input_ids: Tensor, attention_mask: Tensor) -> Tensor:
            return _hidden_context(model, dtype, input_ids, attention_mask, cat)

        self._forward = torch.compile(forward, dynamic=False, options=dict(_COMPILE_OPTIONS))
        #: Captured window -> (graph, static ids, static mask, static context).
        self._graphs: Dict[int, Tuple[torch.cuda.CUDAGraph, Tensor, Tensor, Tensor]] = {}
        #: Windows that stay eager: their capture failed or did not replay bitwise.
        self._eager: Set[int] = set()

    @torch.inference_mode()
    def capture(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        checks: Sequence[Tuple[Tensor, Tensor]] = (),
    ) -> Tuple[bool, str]:
        """Capture the window of one tokenized prompt (``tokenize``: ids and mask [1, L]), once.

        The replay is checked against ``encode_prompt`` on that prompt and on each of
        ``checks`` (other tokenized prompts) of the same window, whose ids, mask and positions
        differ from the captured ones; a prompt that ``encode`` would not replay (another
        window, or no padding) is skipped.

        Returns whether the window replays a graph, and what happened (for the log). A failed
        capture, a replay that is not bitwise ``encode_prompt``, or fewer than two checked
        prompts (the second shows that the replay reads its inputs) leaves the window eager.
        """
        length = input_ids.shape[1]
        if length in self._graphs:
            return True, f"T={length} already captured"
        if length in self._eager:
            return False, f"T={length} stays eager"
        start = time.time()
        stream = torch.cuda.current_stream()
        mismatch = None
        checked = 0
        try:
            entry = self._capture(input_ids, attention_mask)
            for ids, mask in ((input_ids, attention_mask), *checks):
                if not _replays(entry, ids, mask):
                    continue
                expected = encode_prompt(self.text_encoder, ids, mask, cat=self.cat)
                replayed = self._replay(entry, ids, mask)
                checked += 1
                if not _bitwise_equal(replayed, expected):
                    mismatch = (int(mask.sum()), _max_abs_diff(replayed, expected))
                    break
        except Exception as error:  # noqa: BLE001 - a failed capture leaves the window eager
            # A capture that fails in capture_end leaves its capture stream current.
            torch.cuda.set_stream(stream)
            self._eager.add(length)
            return False, (
                f"CUDA graph capture of T={length} failed ({type(error).__name__}: {error}); "
                "that window runs eagerly"
            )
        if mismatch is not None:
            self._eager.add(length)
            return False, (
                f"the T={length} CUDA graph is not bitwise the eager encoder on a prompt of "
                f"{mismatch[0]} tokens (max abs diff {mismatch[1]:g}); that window runs eagerly"
            )
        if checked < 2:
            self._eager.add(length)
            return False, (
                f"the T={length} CUDA graph was checked on {checked} prompt(s), not 2; "
                "that window runs eagerly"
            )
        self._graphs[length] = entry
        return True, (
            f"captured T={length} (torch.compile + CUDA graph; replay bitwise the eager encoder "
            f"on {checked} prompt(s)) in {time.time() - start:.1f}s"
        )

    @torch.inference_mode()
    def encode(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """``encode_prompt(text_encoder, input_ids, attention_mask, cat)``: a replay of the
        window's graph when it has one and the prompt is padded, else the eager forward."""
        entry = self._graphs.get(input_ids.shape[1])
        if entry is None or not _replays(entry, input_ids, attention_mask):
            return encode_prompt(self.text_encoder, input_ids, attention_mask, cat=self.cat)
        return self._replay(entry, input_ids, attention_mask)

    def _capture(
        self, input_ids: Tensor, attention_mask: Tensor
    ) -> Tuple[torch.cuda.CUDAGraph, Tensor, Tensor, Tensor]:
        """Compile and warm the window (twice, then once on a side stream), then capture it,
        as the sm_120 target's ``Flux3KleinTextEncoder.warmup``."""
        device = self.text_encoder.device
        if device.type != "cuda":
            raise RuntimeError(f"the text encoder is on {device}, not a CUDA device")
        # The side stream, the capture and the synchronize below use the current device.
        if device.index is not None and device.index != torch.cuda.current_device():
            raise RuntimeError(
                f"the text encoder is on {device}, the current CUDA device is "
                f"cuda:{torch.cuda.current_device()}"
            )
        static_ids = input_ids.to(device, copy=True)
        static_mask = attention_mask.to(device, copy=True)
        for _ in range(2):
            self._forward(static_ids, static_mask)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self._forward(static_ids, static_mask)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            static_context = self._forward(static_ids, static_mask)
        torch.cuda.synchronize()
        return graph, static_ids, static_mask, static_context

    @staticmethod
    def _replay(
        entry: Tuple[torch.cuda.CUDAGraph, Tensor, Tensor, Tensor],
        input_ids: Tensor,
        attention_mask: Tensor,
    ) -> Tensor:
        graph, static_ids, static_mask, static_context = entry
        static_ids.copy_(input_ids, non_blocking=True)
        static_mask.copy_(attention_mask, non_blocking=True)
        graph.replay()
        # A copy, laid out as the eager context: the next replay overwrites the graph's output.
        return static_context.clone(memory_format=torch.contiguous_format)


def _replays(
    entry: Tuple[torch.cuda.CUDAGraph, Tensor, Tensor, Tensor],
    input_ids: Tensor,
    attention_mask: Tensor,
) -> bool:
    """Whether a prompt replays the graph: its ids and mask copy into the graph's inputs as they
    are (same shapes and dtypes), and it has padding. A prompt that fills its window (mask all
    ones) does not: eager Transformers then skips the mask and runs causal SDPA, which the
    compiled trace (it always applies the 4D mask) does not reproduce bit for bit. The mask is
    the tokenizer's host tensor, so this reads no device memory."""
    _, static_ids, static_mask, _ = entry
    return (
        input_ids.shape == static_ids.shape
        and input_ids.dtype == static_ids.dtype
        and attention_mask.shape == static_mask.shape
        and attention_mask.dtype == static_mask.dtype
        and not bool(attention_mask.all())
    )


def _bitwise_equal(a: Tensor, b: Tensor) -> bool:
    """Whether two tensors hold the same shape, dtype and bytes."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _max_abs_diff(a: Tensor, b: Tensor) -> float:
    """Largest absolute difference of two same-shape tensors (inf when the shapes differ)."""
    if a.shape != b.shape:
        return float("inf")
    return (a.float() - b.float()).abs().max().item()
