# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Qwen3.5-2B as the frozen text encoder of Praxis-1.

The prompt gets no chat template. The tokens are padded on the right to a multiple of 32, the encoder
returns ``hidden_states[-3]`` (the output of decoder layer 21 of 24, before the final norm), and the
padding is trimmed again. A blank prompt is encoded as one space. The states of recent prompts are
cached, within a budget of retained bytes.
"""

import json
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from pathlib import Path

import torch
from torch import Tensor, nn

HIDDEN_LAYER = -3
PAD_TO_MULTIPLE_OF = 32
# Bytes the prompt cache retains. A Qwen3.5-2B state takes 4 KiB per token in bf16 and is kept with
# its padding to 32 tokens, so 64 MiB holds the blank caption plus 32 prompts of up to ~480 tokens
# each, next to ~54 GB of model weights.
CACHE_BYTES = 64 << 20
_SINGLE_FILE = "model.safetensors"
_INDEX_FILE = "model.safetensors.index.json"
# The text tower's weights in the multimodal Qwen3.5 checkpoint; vision and MTP weights are skipped.
_LANGUAGE_PREFIX = "model.language_model."


def language_weights(path: Path) -> Iterator[tuple[str, Tensor]]:
    """The text tower of a Qwen3.5 checkpoint under the parameter names of ``Qwen3_5TextModel``.

    The weights are ``model.safetensors`` if present; else the shards that
    ``model.safetensors.index.json`` names, each key read from the shard the index assigns it; else
    the only ``*.safetensors`` file.
    """
    from safetensors import safe_open

    for shard, keys in _weight_shards(path).items():
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            if keys is None:
                keys = [key for key in handle.keys() if key.startswith(_LANGUAGE_PREFIX)]
            else:
                missing = sorted(set(keys) - set(handle.keys()))
                if missing:
                    raise ValueError(f"{shard} lacks {missing[:8]}, which {_INDEX_FILE} maps to it")
            for key in keys:
                yield key[len(_LANGUAGE_PREFIX) :], handle.get_tensor(key)


def _weight_shards(path: Path) -> Mapping[Path, list[str] | None]:
    """The files to read, with the text-tower keys an index assigns to each (None: every key)."""
    single = path / _SINGLE_FILE
    if single.is_file():
        return {single: None}
    index = path / _INDEX_FILE
    if index.is_file():
        shards: dict[Path, list[str]] = {}
        for key, name in json.loads(index.read_text())["weight_map"].items():
            shard = Path(name)
            if shard.is_absolute() or ".." in shard.parts:
                raise ValueError(f"{index} names shard {name!r} outside {path}")
            if key.startswith(_LANGUAGE_PREFIX):
                shards.setdefault(path / shard, []).append(key)
        return shards
    files = sorted(path.glob("*.safetensors"))
    if len(files) != 1:
        raise ValueError(
            f"{path} holds neither {_SINGLE_FILE} nor {_INDEX_FILE}, and {len(files)} "
            f"*.safetensors files instead of one: {[file.name for file in files]}"
        )
    return {files[0]: None}


class _PromptCache:
    """States by prompt, least recently used first, within a budget of retained bytes.

    The retained bytes are those of the allocations behind the cached tensors, each counted once
    however many entries share it. A tensor whose allocation exceeds the budget is not kept.
    """

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.nbytes = 0
        self._entries: OrderedDict[str, tuple[Tensor, tuple[torch.device, int]]] = OrderedDict()
        # Size and number of entries of each retained allocation.
        self._allocations: dict[tuple[torch.device, int], list[int]] = {}

    def get(self, text: str) -> Tensor | None:
        entry = self._entries.get(text)
        if entry is None:
            return None
        self._entries.move_to_end(text)
        return entry[0]

    def put(self, text: str, tensor: Tensor) -> None:
        if text in self._entries:
            self._drop(text)
        storage = tensor.untyped_storage()
        key = (storage.device, storage.data_ptr())
        if key not in self._allocations:
            size = storage.nbytes()
            if size > self.max_bytes:
                return
            while self.nbytes + size > self.max_bytes:
                self._drop(next(iter(self._entries)))
            self._allocations[key] = [size, 0]
            self.nbytes += size
        self._allocations[key][1] += 1
        self._entries[text] = (tensor, key)

    def _drop(self, text: str) -> None:
        _, key = self._entries.pop(text)
        allocation = self._allocations[key]
        allocation[1] -= 1
        if allocation[1] == 0:
            del self._allocations[key]
            self.nbytes -= allocation[0]


class PraxisTextEncoder(nn.Module):
    """Encodes a prompt to ``(1, S, hidden)`` states and keeps those of recent prompts.

    Args:
        model: The Qwen3.5 text model.
        tokenizer: Its tokenizer.
        cache_bytes: Bytes of states the cache may retain (see :data:`CACHE_BYTES`).
    """

    def __init__(self, model: nn.Module, tokenizer, *, cache_bytes: int = CACHE_BYTES) -> None:
        super().__init__()
        self.model = model.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self._cache = _PromptCache(cache_bytes)

    @classmethod
    def from_pretrained(
        cls, path: str | Path, *, device: torch.device, dtype: torch.dtype = torch.bfloat16
    ) -> "PraxisTextEncoder":
        from transformers import AutoConfig, AutoTokenizer, Qwen3_5TextModel

        path = Path(path)
        config = AutoConfig.from_pretrained(str(path), local_files_only=True)
        text_config = getattr(config, "text_config", config)
        with torch.device(device):
            model = Qwen3_5TextModel(text_config).to(dtype)
        # The cast rounds the rotary frequencies to dtype. Use float32 ones computed on the CPU, as
        # transformers' from_pretrained computes them: computed on CUDA, they differ in the last bits.
        model.rotary_emb = type(model.rotary_emb)(text_config).to(device)
        state = dict(language_weights(path))
        missing, unexpected = model.load_state_dict(state, strict=False)
        # Rotary inverse frequencies are buffers the checkpoint does not hold.
        missing = [k for k in missing if not k.endswith("inv_freq")]
        if missing or unexpected:
            raise ValueError(
                f"Qwen3.5 text weights in {path} do not match Qwen3_5TextModel: "
                f"missing {missing[:8]}, unexpected {unexpected[:8]}"
            )
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        return cls(model, tokenizer)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.no_grad()
    def encode(self, prompt: str) -> Tensor:
        """States of the prompt tokens ``(1, S, hidden)``; a blank prompt is one space."""
        text = prompt if prompt.strip() else " "
        states = self._cache.get(text)
        if states is None:
            states = self._encode(text)
            self._cache.put(text, states)
        return states

    def _encode(self, text: str) -> Tensor:
        batch = self.tokenizer(
            text=[text],
            padding=True,
            truncation=False,
            add_special_tokens=True,
            return_attention_mask=True,
            pad_to_multiple_of=PAD_TO_MULTIPLE_OF,
            padding_side="right",
            return_tensors="pt",
        )
        input_ids = batch["input_ids"].to(self.device)
        mask = batch["attention_mask"].to(self.device)
        out = self.model(input_ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
        return out.hidden_states[HIDDEN_LAYER][:, : int(mask.sum())]
