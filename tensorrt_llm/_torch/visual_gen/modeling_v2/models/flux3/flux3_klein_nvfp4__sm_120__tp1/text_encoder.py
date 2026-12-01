# SPDX-FileCopyrightText: Copyright (c) 2026 Black Forest Labs, Inc.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FLUX.3-klein text encoder as this target serves it.

The conditioning is V1's (``pipeline_flux3``): the Qwen3-VL language model of the diffusers
``text_encoder/`` folder, trimmed after the deepest of ``HIDDEN_STATE_LAYERS``
(``trim_for_text``: final norm dropped, vision tower removed); the chat-templated prompt
right-padded to a multiple of ``TEXT_PAD_MULTIPLE`` tokens (``padded_text_length``, at most
``TEXT_MAX_TOKENS``), padding tokens at position id ``PADDING_POSITION_ID``; the selected hidden
states stacked along channels, ``[L, 8 * 2560]`` bf16.

What differs is how it runs: the forward is torch.compile'd (``dynamic=False``,
``emulate_precision_casts``) with every Qwen3-VL RMSNorm replaced by the bitwise-exact
``text_rms_norm`` op, and the first bucket (``TEXT_PAD_MULTIPLE`` tokens, which covers short
prompts) is captured as a CUDA graph at warmup and replayed per prompt. A longer prompt runs
its bucket's compiled code without a graph (compiled on first use).

The weights must stay on one CUDA device (the graph bakes in their addresses), so this
encoder cannot be offloaded; routing declines CPU offload.
"""

from __future__ import annotations

import time

import torch
from torch import Tensor

# V1 imports (listed in the FLUX.3 V1 dependency test): the text conditioning recipe.
from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import (
    HIDDEN_STATE_LAYERS,
    PADDING_POSITION_ID,
    TEXT_MAX_TOKENS,
    TEXT_PAD_MULTIPLE,
    padded_text_length,
    trim_for_text,
)
from tensorrt_llm.logger import logger

from ..ops.norm.text_rms_norm import text_rms_norm

_COMPILE_OPTIONS = {"emulate_precision_casts": True, "triton.cudagraphs": False}


class _TextRMSNorm(torch.nn.Module):
    def __init__(self, weight: torch.nn.Parameter, eps: float) -> None:
        super().__init__()
        self.weight = weight
        self.variance_epsilon = eps

    def forward(self, x: Tensor) -> Tensor:
        return text_rms_norm(x, self.weight, self.variance_epsilon)


class Flux3KleinTextEncoder(torch.nn.Module):
    """Prompt -> bf16 context ``[L, len(HIDDEN_STATE_LAYERS) * hidden]``."""

    def __init__(self, text_encoder_dir: str, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm

        self.dtype = dtype
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(text_encoder_dir, dtype=dtype)
        # On the host, so the dropped layers and the vision tower never reach the GPU.
        trim_for_text(self.model, max(HIDDEN_STATE_LAYERS))
        self.processor = AutoProcessor.from_pretrained(text_encoder_dir)

        lm = self.model.model.language_model
        for name, module in list(lm.named_modules()):
            if isinstance(module, Qwen3VLTextRMSNorm):
                parent, _, child = name.rpartition(".")
                lm.get_submodule(parent).add_module(
                    child, _TextRMSNorm(module.weight, module.variance_epsilon)
                )
        self._forward_tensors = torch.compile(
            self._forward_tensors, dynamic=False, options=_COMPILE_OPTIONS
        )
        # The warmed bucket's graph: (graph, static ids, static mask, static output).
        self._graph: tuple | None = None
        self._warm_lengths: set[int] = set()

    @property
    def device(self) -> torch.device:
        return self.model.device

    def tokenize(self, prompt: str) -> tuple[Tensor, Tensor]:
        """Token ids and attention mask, each ``[1, L]`` (CPU), of the chat-templated prompt
        right-padded to its window: V1's two tokenizer calls (count, then pad to
        ``padded_text_length``) in one."""
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        tokenizer = self.processor.tokenizer
        ids = tokenizer(text, truncation=True, max_length=TEXT_MAX_TOKENS)["input_ids"]
        real = len(ids)
        pad = padded_text_length(real) - real
        input_ids = torch.tensor([ids + [tokenizer.pad_token_id] * pad], dtype=torch.long)
        attention_mask = torch.tensor([[1] * real + [0] * pad], dtype=torch.long)
        return input_ids, attention_mask

    @torch.inference_mode()
    def warmup(self) -> None:
        """Compile the ``TEXT_PAD_MULTIPLE`` bucket and capture it as a CUDA graph (once).

        The compiled region has no host reads (positions and the 4D mask are built on
        device), so the graph is data-independent; its output is cloned per replay.
        """
        if self._graph is not None:
            return
        device = self.device
        if device.type != "cuda":
            raise RuntimeError("the FLUX.3 klein text encoder must be on a CUDA device")
        t0 = time.time()
        input_ids, attention_mask = self.tokenize("warmup")
        if input_ids.shape[1] != TEXT_PAD_MULTIPLE:
            raise RuntimeError("the warmup prompt must fit the first text window")
        input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
        for _ in range(2):
            self._forward_tensors(input_ids, attention_mask)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._forward_tensors(input_ids, attention_mask)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            out = self._forward_tensors(input_ids, attention_mask)
        torch.cuda.synchronize()
        self._graph = (graph, input_ids, attention_mask, out)
        self._warm_lengths.add(TEXT_PAD_MULTIPLE)
        logger.info(
            f"FLUX.3 text encoder: captured bucket T={TEXT_PAD_MULTIPLE} in {time.time() - t0:.1f}s"
        )

    def _forward_tensors(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None].masked_fill(
            attention_mask == 0, PADDING_POSITION_ID
        )
        out = self.model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            use_cache=False,
        )
        stacked = torch.cat([out.hidden_states[k] for k in HIDDEN_STATE_LAYERS], dim=-1)
        return stacked.to(self.dtype)

    @torch.inference_mode()
    def encode(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """``[L, layers * hidden]`` context of one tokenized prompt (``tokenize``)."""
        if self._graph is not None and input_ids.shape[1] == self._graph[1].shape[1]:
            graph, static_ids, static_mask, out = self._graph
            static_ids.copy_(input_ids, non_blocking=True)
            static_mask.copy_(attention_mask, non_blocking=True)
            graph.replay()
            return out[0].clone()
        length = input_ids.shape[1]
        if length not in self._warm_lengths:
            self._warm_lengths.add(length)
            logger.info(f"FLUX.3 text encoder: bucket T={length} not captured; compiles on use")
        device = self.device
        return self._forward_tensors(input_ids.to(device), attention_mask.to(device))[0].clone()
