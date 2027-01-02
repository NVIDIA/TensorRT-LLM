# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Gemma 4 KV-shared layers on the last rows of a prefill: HF comparisons, fallbacks, E4B timing."""

import copy
import os
import statistics
import time
import unittest
import unittest.mock
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple

import pytest
import torch
from _gemma_test_utils import build_gemma4_kv_cache_manager
from transformers import Gemma4TextConfig

from tensorrt_llm._torch.attention.backends import AttentionMetadata
from tensorrt_llm._torch.attention.backends import trtllm as trtllm_backend
from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models import modeling_gemma4
from tensorrt_llm._torch.models.modeling_gemma4 import (
    KV_SHARED_LAST_ROWS_ENV,
    Gemma4DecoderLayer,
    Gemma4ForCausalLM,
)
from tensorrt_llm._torch.utils import get_global_attrs
from tensorrt_llm._utils import is_sm_100f

if TYPE_CHECKING:
    from transformers.cache_utils import DynamicCache

    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

_TRTLLM_GEN_TOKENS_PER_BLOCK = 32

# Small model with the head sizes of E2B: 256 in sliding layers and 512 in full layers.
GEMMA4_E2B_REAL_DIMS_CONFIG = {
    "model_type": "gemma4_text",
    "vocab_size": 1024,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 6,
    "num_attention_heads": 8,
    "num_key_value_heads": 1,
    "head_dim": 256,
    "global_head_dim": 512,
    "num_global_key_value_heads": None,
    "hidden_activation": "gelu_pytorch_tanh",
    "max_position_embeddings": 1024,
    "rms_norm_eps": 1e-6,
    "sliding_window": 128,
    "attention_k_eq_v": False,
    "enable_moe_block": False,
    "num_kv_shared_layers": 0,
    "hidden_size_per_layer_input": 0,
    "use_double_wide_mlp": False,
    "final_logit_softcapping": None,
    "use_bidirectional_attention": None,
    "rope_parameters": {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": {
            "rope_type": "proportional",
            "partial_rotary_factor": 0.25,
            "rope_theta": 1000000.0,
        },
    },
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": True,
}

# E2B/E4B layer pattern at real head dims: PLE, and KV sharing with the double-wide MLP. Layers
# 8-11 read the K/V of layer 7 (sliding) and layer 5 (full).
GEMMA4_KV_SHARED_PLE_CONFIG = {
    **GEMMA4_E2B_REAL_DIMS_CONFIG,
    "num_hidden_layers": 12,
    "num_kv_shared_layers": 4,
    "hidden_size_per_layer_input": 32,
    "vocab_size_per_layer_input": 1024,
    "use_double_wide_mlp": True,
}

# Text geometry of google/gemma-4-E4B-it with a small vocabulary: 42 layers, the last 18 of
# them KV-shared. About 4 billion parameters.
GEMMA4_E4B_GEOMETRY_CONFIG = {
    **GEMMA4_E2B_REAL_DIMS_CONFIG,
    "hidden_size": 2560,
    "intermediate_size": 10240,
    "num_hidden_layers": 42,
    "num_key_value_heads": 2,
    "max_position_embeddings": 4096,
    "sliding_window": 512,
    "num_kv_shared_layers": 18,
    "hidden_size_per_layer_input": 256,
    "vocab_size_per_layer_input": 1024,
}


class _LayerRows(NamedTuple):
    """Row counts of one decoder layer call; None for an input the layer did not receive."""

    is_kv_shared: bool
    hidden_states: int
    per_layer_input: int | None
    pre_normed: int | None
    output: int
    # Whether the layer's fused tail also returned the input norm of the next layer.
    returns_next_input_norm: bool


@contextmanager
def _record_decoder_layer_rows(model: Gemma4ForCausalLM) -> Iterator[list[_LayerRows]]:
    """Record the row counts every decoder layer of ``model`` receives and returns, in call order."""
    records: list[_LayerRows] = []

    def record(layer: Gemma4DecoderLayer, args: tuple, kwargs: dict, output: object) -> None:
        def rows(tensor: torch.Tensor | None) -> int | None:
            return None if tensor is None else tensor.shape[0]

        hidden_states = output[0] if isinstance(output, tuple) else output
        records.append(
            _LayerRows(
                is_kv_shared=layer.is_kv_shared_layer,
                hidden_states=kwargs["hidden_states"].shape[0],
                per_layer_input=rows(kwargs.get("per_layer_input")),
                pre_normed=rows(kwargs.get("pre_normed")),
                output=hidden_states.shape[0],
                returns_next_input_norm=isinstance(output, tuple),
            )
        )

    hooks = [layer.register_forward_hook(record, with_kwargs=True) for layer in model.model.layers]
    try:
        yield records
    finally:
        for hook in hooks:
            hook.remove()


def _prepare_gemma4_step(
    attn_backend: str,
    kv_cache_manager: "KVCacheManagerV2",
    request_ids: list[int],
    token_ids: list[torch.Tensor],
    num_cached_tokens: list[int],
    num_contexts: int,
    prompt_lens: list[int] | None = None,
    attn_metadata: AttentionMetadata | None = None,
    chunked_prefill: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, AttentionMetadata]:
    """Build the inputs of one step and its attention metadata; call ``prepare()`` before a forward.

    Args:
        token_ids: The new tokens of every sequence, context sequences first.
        num_cached_tokens: The tokens every sequence already holds in the KV cache.
        num_contexts: The number of context sequences.
        prompt_lens: The prompt length of every sequence; by default its number of new tokens.
        attn_metadata: The metadata of an earlier step to update; by default the step gets its own.
        chunked_prefill: Let later steps on the new metadata have a context with a cached prefix.

    Returns:
        (input_ids [num_tokens], position_ids [1, num_tokens], attention metadata).
    """
    from tensorrt_llm._torch.attention.backends.utils import get_attention_backend

    seq_lens = [ids.numel() for ids in token_ids]
    device = token_ids[0].device
    position_ids = torch.cat(
        [
            torch.arange(cached, cached + seq_len, dtype=torch.int32, device=device)
            for cached, seq_len in zip(num_cached_tokens, seq_lens, strict=True)
        ]
    ).unsqueeze(0)
    step_fields = dict(
        seq_lens=torch.tensor(seq_lens, dtype=torch.int),
        num_contexts=num_contexts,
        kv_cache_params=KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=list(num_cached_tokens)
        ),
        request_ids=list(request_ids),
        prompt_lens=list(prompt_lens if prompt_lens is not None else seq_lens),
    )
    if attn_metadata is None:
        attn_metadata = get_attention_backend(attn_backend).Metadata(
            # A context with a cached prefix needs paged context attention.
            runtime_features=AttentionRuntimeFeatures(
                chunked_prefill=chunked_prefill or any(num_cached_tokens[:num_contexts])
            ),
            max_num_requests=len(request_ids),
            max_num_tokens=max(8192, sum(seq_lens)),
            kv_cache_manager=kv_cache_manager,
            **step_fields,
        )
    else:
        for name, value in step_fields.items():
            setattr(attn_metadata, name, value)
    return torch.cat(token_ids), position_ids, attn_metadata


class TestGemma4KvSharedLastRows(unittest.TestCase):
    """Gemma 4 with the KV-shared layers on the last row of every sequence."""

    _get_kv_cache_manager = staticmethod(build_gemma4_kv_cache_manager)

    def _assert_most_elems_close(
        self,
        actual: torch.Tensor,
        ref: torch.Tensor,
        atol: float = 0.5,
        rtol: float = 0.5,
        max_failed_frac: float = 0.01,
    ) -> None:
        matches = torch.isclose(actual, ref, atol=atol, rtol=rtol)
        failed = (~matches).float().mean().item()
        self.assertLessEqual(
            failed,
            max_failed_frac,
            f"{failed * 100:.2f}% of elements differ (max {max_failed_frac * 100}%)",
        )

    def _make_hf_and_trt_models(
        self,
        config_dict: dict,
        attn_backend: str = "FLASHINFER",
    ) -> tuple[torch.nn.Module, Gemma4ForCausalLM, Gemma4TextConfig]:
        """Create paired HF and TRT-LLM models with shared weights."""
        from transformers import Gemma4ForCausalLM as HFGemma4

        from tensorrt_llm._torch.models.checkpoints.hf.gemma4_weight_mapper import (
            Gemma4HfWeightMapper,
        )

        config = Gemma4TextConfig(**config_dict)
        dtype = config.torch_dtype
        device = torch.device("cuda")

        hf_model = HFGemma4(config).to(dtype).to(device).eval()
        model_config = ModelConfig(
            pretrained_config=config,
            attn_backend=attn_backend,
        )
        trt_model = Gemma4ForCausalLM(model_config).to(dtype).to(device)

        wm = Gemma4HfWeightMapper()
        wm.init_model_and_config(trt_model, model_config)
        trt_model.load_weights(hf_model.state_dict(), wm)

        return hf_model, trt_model, config

    @staticmethod
    def _last_rows_backends() -> list[str]:
        """Attention backends that serve Q-only KV-shared layers on this GPU."""
        return ["FLASHINFER", "TRTLLM"] if is_sm_100f() else ["FLASHINFER"]

    @staticmethod
    def _token_ids(*token_ids: int) -> torch.Tensor:
        return torch.tensor(token_ids, dtype=torch.int32, device="cuda")

    def _make_last_rows_models(
        self, config_dict: dict, attn_backend: str
    ) -> tuple[torch.nn.Module, Gemma4ForCausalLM, Gemma4TextConfig]:
        """Paired HF and TRT-LLM models, the TRT-LLM one with the switch on.

        Its layer scalars are FP32, as a loaded checkpoint leaves them: the fused layer tails
        then hand the next layer its input norm.
        """
        with unittest.mock.patch.dict(os.environ, {KV_SHARED_LAST_ROWS_ENV: "1"}):
            hf, trt, config = self._make_hf_and_trt_models(config_dict, attn_backend=attn_backend)
        self.assertTrue(trt.kv_shared_last_rows_enabled)
        for layer in trt.model.layers:
            layer.layer_scalar = layer.layer_scalar.float()
        return hf, trt, config

    def _run_step(
        self,
        model: Gemma4ForCausalLM,
        attn_backend: str,
        kv_cache_manager: "KVCacheManagerV2",
        request_ids: list[int],
        token_ids: list[torch.Tensor],
        num_cached_tokens: list[int],
        num_contexts: int,
        prompt_lens: list[int] | None = None,
        *,
        return_context_logits: bool = False,
        attn_metadata: AttentionMetadata | None = None,
    ) -> tuple[torch.Tensor, list[_LayerRows]]:
        """Run one step of ``model`` (see ``_prepare_gemma4_step``).

        Returns:
            The logits and the row counts of every decoder layer call.
        """
        input_ids, position_ids, attn_metadata = _prepare_gemma4_step(
            attn_backend,
            kv_cache_manager,
            request_ids,
            token_ids,
            num_cached_tokens,
            num_contexts,
            prompt_lens,
            attn_metadata,
        )
        with torch.inference_mode(), _record_decoder_layer_rows(model) as layer_rows:
            attn_metadata.prepare()
            previous_metadata = get_global_attrs().attention_metadata
            logits = model.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                attn_metadata=attn_metadata,
                return_context_logits=return_context_logits,
            )
        # A later consumer of the same metadata must see the original packed step.
        self.assertIs(get_global_attrs().attention_metadata, previous_metadata)
        self.assertEqual(attn_metadata.num_contexts, num_contexts)
        self.assertEqual(attn_metadata.num_generations, len(request_ids) - num_contexts)
        self.assertEqual(attn_metadata.num_tokens, input_ids.numel())
        self.assertEqual(
            attn_metadata.num_ctx_tokens, sum(ids.numel() for ids in token_ids[:num_contexts])
        )
        return logits, layer_rows

    def _assert_layer_rows(
        self, layer_rows: list[_LayerRows], num_tokens: int, num_kv_shared_rows: int
    ) -> None:
        """Every KV-writing layer ran on ``num_tokens`` rows and every KV-shared layer on
        ``num_kv_shared_rows``."""
        self.assertEqual([rows.is_kv_shared for rows in layer_rows], [False] * 8 + [True] * 4)
        has_input_norm = False
        for layer_idx, rows in enumerate(layer_rows):
            expected = num_kv_shared_rows if rows.is_kv_shared else num_tokens
            with self.subTest(layer_idx=layer_idx):
                self.assertEqual(rows.hidden_states, expected)
                self.assertEqual(rows.per_layer_input, expected)
                # The input norm that the previous layer handed over follows the rows.
                self.assertEqual(rows.pre_normed, expected if has_input_norm else None)
                self.assertEqual(rows.output, expected)
            has_input_norm = rows.returns_next_input_norm

    def _hf_last_token_logits(
        self,
        hf_model: torch.nn.Module,
        hf_cache: "DynamicCache",
        token_ids: torch.Tensor,
        num_cached_tokens: int,
    ) -> torch.Tensor:
        """HF logits [1, vocab] of the last of ``token_ids``, appended to ``hf_cache``."""
        position_ids = torch.arange(
            num_cached_tokens,
            num_cached_tokens + token_ids.numel(),
            dtype=torch.int32,
            device=token_ids.device,
        ).unsqueeze(0)
        with torch.inference_mode():
            hf_out = hf_model(
                input_ids=token_ids.unsqueeze(0),
                position_ids=position_ids,
                past_key_values=hf_cache,
                use_cache=True,
            )
        return hf_out.logits[:, -1].float()

    @torch.no_grad()
    def test_kv_shared_last_rows_context_then_generation(self) -> None:
        """Two context sequences of different lengths, then a generation step: logits match HF."""
        from transformers.cache_utils import DynamicCache

        prompts = [
            self._token_ids(100, 200, 300, 400, 500, 600, 700, 800, 150, 250, 350),
            self._token_ids(101, 201, 301, 401, 501, 601, 701),
        ]
        prompt_lens = [ids.numel() for ids in prompts]
        next_tokens = [self._token_ids(900), self._token_ids(901)]
        for attn_backend in self._last_rows_backends():
            with self.subTest(attn_backend=attn_backend):
                torch.random.manual_seed(42)
                hf, trt, config = self._make_last_rows_models(
                    deepcopy(GEMMA4_KV_SHARED_PLE_CONFIG), attn_backend
                )
                kv_cache_manager = self._get_kv_cache_manager(config, num_blocks=8, batch_size=2)
                try:
                    kv_cache_manager.add_dummy_requests([1, 2], [n + 1 for n in prompt_lens])
                    hf_caches = [DynamicCache(), DynamicCache()]

                    logits, layer_rows = self._run_step(
                        trt, attn_backend, kv_cache_manager, [1, 2], prompts, [0, 0], 2
                    )
                    self._assert_layer_rows(layer_rows, sum(prompt_lens), 2)
                    self.assertEqual(logits.shape, (2, config.vocab_size))
                    for i, prompt in enumerate(prompts):
                        self._assert_most_elems_close(
                            logits[i : i + 1],
                            self._hf_last_token_logits(hf, hf_caches[i], prompt, 0),
                        )

                    logits, layer_rows = self._run_step(
                        trt,
                        attn_backend,
                        kv_cache_manager,
                        [1, 2],
                        next_tokens,
                        prompt_lens,
                        0,
                        prompt_lens,
                    )
                    self._assert_layer_rows(layer_rows, 2, 2)
                    for i, next_token in enumerate(next_tokens):
                        self._assert_most_elems_close(
                            logits[i : i + 1],
                            self._hf_last_token_logits(
                                hf, hf_caches[i], next_token, prompt_lens[i]
                            ),
                        )
                finally:
                    kv_cache_manager.shutdown()

    @torch.no_grad()
    def test_kv_shared_last_rows_keeps_every_row_where_read(self) -> None:
        """All layers keep all rows where a consumer can read them.

        These are context logits, the KV cache sizing, a direct ``Gemma4TextModel.forward`` and a
        model without the switch. Other steps send one row per sequence to the KV-shared layers.
        """
        prompts = [
            self._token_ids(100, 200, 300, 400, 500, 600, 700, 800, 150, 250, 350),
            self._token_ids(101, 201, 301, 401, 501, 601, 701),
        ]
        num_tokens = sum(ids.numel() for ids in prompts)
        for attn_backend in self._last_rows_backends():
            with self.subTest(attn_backend=attn_backend):
                torch.random.manual_seed(42)
                _, trt, config = self._make_last_rows_models(
                    deepcopy(GEMMA4_KV_SHARED_PLE_CONFIG), attn_backend
                )
                kv_cache_manager = self._get_kv_cache_manager(config, num_blocks=8, batch_size=2)
                try:
                    kv_cache_manager.add_dummy_requests([1, 2], [ids.numel() for ids in prompts])
                    step = (trt, attn_backend, kv_cache_manager, [1, 2], prompts, [0, 0], 2)

                    logits, layer_rows = self._run_step(*step)
                    self._assert_layer_rows(layer_rows, num_tokens, 2)
                    self.assertEqual(logits.shape, (2, config.vocab_size))
                    # The fused tail of the last KV-writing layer hands the first KV-shared layer
                    # its input norm, which has one row per sequence too.
                    self.assertTrue(layer_rows[7].returns_next_input_norm)
                    self.assertEqual(layer_rows[8].pre_normed, 2)

                    logits, layer_rows = self._run_step(*step, return_context_logits=True)
                    self._assert_layer_rows(layer_rows, num_tokens, num_tokens)
                    self.assertEqual(logits.shape, (num_tokens, config.vocab_size))

                    # The sizing of the KV cache must measure the peak of a step with all rows.
                    with unittest.mock.patch.object(
                        kv_cache_manager, "is_estimating_kv_cache", True
                    ):
                        _, layer_rows = self._run_step(*step)
                    self._assert_layer_rows(layer_rows, num_tokens, num_tokens)

                    # Gemma4AssistantForCausalLM.forward_draft_step calls the text model this way.
                    input_ids, position_ids, attn_metadata = _prepare_gemma4_step(*step[1:])
                    with torch.inference_mode(), _record_decoder_layer_rows(trt) as layer_rows:
                        attn_metadata.prepare()
                        hidden_states = trt.model(
                            attn_metadata=attn_metadata,
                            input_ids=input_ids,
                            position_ids=position_ids,
                        )
                    self._assert_layer_rows(layer_rows, num_tokens, num_tokens)
                    self.assertEqual(hidden_states.shape, (num_tokens, config.hidden_size))

                    # A model built without the variable keeps every row.
                    with unittest.mock.patch.dict(os.environ):
                        os.environ.pop(KV_SHARED_LAST_ROWS_ENV, None)
                        _, default_trt, _ = self._make_hf_and_trt_models(
                            deepcopy(GEMMA4_KV_SHARED_PLE_CONFIG), attn_backend=attn_backend
                        )
                    self.assertFalse(default_trt.kv_shared_last_rows_enabled)
                    logits, layer_rows = self._run_step(default_trt, *step[1:])
                    self._assert_layer_rows(layer_rows, num_tokens, num_tokens)
                    self.assertEqual(logits.shape, (2, config.vocab_size))
                finally:
                    kv_cache_manager.shutdown()

    @torch.no_grad()
    def test_kv_shared_last_rows_restores_metadata(self) -> None:
        """The step metadata is the same object state after the block, also after an exception."""
        fields = (
            "_num_contexts",
            "_num_generations",
            "_num_ctx_tokens",
            "_num_tokens",
            "host_request_types_runtime",
            "host_total_kv_lens",
        )
        prompts = [self._token_ids(*range(1, 12)), self._token_ids(*range(20, 27))]
        config = Gemma4TextConfig(**deepcopy(GEMMA4_KV_SHARED_PLE_CONFIG))
        for attn_backend in self._last_rows_backends():
            kv_cache_manager = self._get_kv_cache_manager(config, num_blocks=8, batch_size=2)
            try:
                kv_cache_manager.add_dummy_requests([1, 2], [ids.numel() for ids in prompts])
                _, _, metadata = _prepare_gemma4_step(
                    attn_backend, kv_cache_manager, [1, 2], prompts, [0, 0], 2
                )
                metadata.prepare()
                self.assertTrue(metadata.can_present_last_rows())
                before = {name: getattr(metadata, name, None) for name in fields}
                active = get_global_attrs().attention_metadata
                for raises in (False, True):
                    with self.subTest(attn_backend=attn_backend, raises=raises):
                        # The block must not hide the exception of a layer.
                        outcome = (
                            self.assertRaisesRegex(RuntimeError, "layer failure")
                            if raises
                            else nullcontext()
                        )
                        with outcome, metadata.presented_last_rows() as view:
                            self.assertEqual(
                                (view.num_contexts, view.num_generations, view.num_tokens),
                                (0, 2, 2),
                            )
                            if raises:
                                raise RuntimeError("layer failure")
                        for name, value in before.items():
                            self.assertIs(getattr(metadata, name, None), value, name)
                        self.assertIs(get_global_attrs().attention_metadata, active)
                if attn_backend == "FLASHINFER":
                    failure = RuntimeError("prepare failure")
                    with (
                        unittest.mock.patch.object(type(metadata), "prepare", side_effect=failure),
                        self.assertRaisesRegex(RuntimeError, "prepare failure"),
                        metadata.presented_last_rows(),
                    ):
                        pass
                    self.assertIs(get_global_attrs().attention_metadata, active)
            finally:
                kv_cache_manager.shutdown()

    @torch.no_grad()
    def test_kv_shared_last_rows_backend_exclusions(self) -> None:
        """Each condition alone makes a backend refuse a step that it accepts without it."""
        # A second sequence length tensor makes the metadata a cross-attention one.
        cross_seq_lens = torch.ones(2, dtype=torch.int)
        exclusions = {
            "FLASHINFER": {
                "kv_cache_manager": None,
                "_seq_lens_kv": cross_seq_lens,
                "is_cuda_graph": True,
                "_is_shared_kv_draft_view": True,
                "_is_separate_kv_draft_view": True,
                "_uses_full_generation_page_table": True,
                "_has_mixed_precision_staging": lambda: True,
                # A generation request with two queries.
                "_num_tokens": 9,
            },
            "TRTLLM": {
                "kv_cache_manager": None,
                "_seq_lens_kv": cross_seq_lens,
                "cross": object(),
                "is_cuda_graph": True,
                "beam_width": 2,
                "use_spec_decoding": True,
                "enable_helix": True,
                "locality_domain_enabled": True,
                "enable_flash_mla": True,
                "fp4_mla_state": object(),
                "_num_tokens": 9,
            },
        }
        token_ids = [self._token_ids(*range(1, 8)), self._token_ids(900)]
        config = Gemma4TextConfig(**deepcopy(GEMMA4_KV_SHARED_PLE_CONFIG))
        for attn_backend in self._last_rows_backends():
            kv_cache_manager = self._get_kv_cache_manager(config, num_blocks=8, batch_size=2)
            try:
                kv_cache_manager.add_dummy_requests([1, 2], [7, 8])
                _, _, metadata = _prepare_gemma4_step(
                    attn_backend, kv_cache_manager, [1, 2], token_ids, [0, 7], 1, [7, 7]
                )
                metadata.prepare()
                self.assertTrue(metadata.can_present_last_rows())
                for name, value in exclusions[attn_backend].items():
                    with (
                        self.subTest(attn_backend=attn_backend, exclusion=name),
                        unittest.mock.patch.object(metadata, name, value),
                    ):
                        self.assertFalse(metadata.can_present_last_rows())
                if attn_backend == "TRTLLM":
                    with unittest.mock.patch.object(
                        trtllm_backend, "step_planning_fmha_lib_classes", lambda: (object,)
                    ):
                        self.assertFalse(metadata.can_present_last_rows())
                    # A sparse or MLA subclass keeps state that the view does not change.
                    subclass_metadata = copy.copy(metadata)
                    subclass_metadata.__class__ = type("_Subclass", (type(metadata),), {})
                    self.assertFalse(subclass_metadata.can_present_last_rows())
                self.assertTrue(metadata.can_present_last_rows())
            finally:
                kv_cache_manager.shutdown()

    @torch.no_grad()
    def test_kv_shared_last_rows_matches_full_path(self) -> None:
        """Last-token logits equal the last rows of the context logits of a step with all rows.

        The steps are a context-only step, a mixed step and a context step over cached tokens.
        The prompts span several KV cache pages. One config has a sliding window shorter than the
        prompts. The last row then reads a window that ends in the tokens of its own step.

        One metadata object serves all steps with the switch, as in the executor. The requests and
        the KV lengths change in each step, and the last step has a smaller batch.
        """
        prompt_a = self._token_ids(*((7 + 37 * i) % 1000 for i in range(70)))
        prompt_b = self._token_ids(*((11 + 41 * i) % 1000 for i in range(45)))
        next_token_a = self._token_ids(900)
        prompt_c = self._token_ids(*((13 + 43 * i) % 1000 for i in range(70)))
        num_cached_c = 40
        # (request_ids, token_ids, num_cached_tokens, num_contexts, prompt_lens) of the steps under
        # comparison, in run order: request 1 prefills in the first and generates in the second.
        steps = {
            "context_only": ([1, 2], [prompt_a, prompt_b], [0, 0], 2, None),
            "mixed": (
                [3, 1],
                [prompt_b, next_token_a],
                [0, prompt_a.numel()],
                1,
                [prompt_b.numel(), prompt_a.numel()],
            ),
            "cached_context": ([4], [prompt_c[num_cached_c:]], [num_cached_c], 1, None),
        }
        for attn_backend in self._last_rows_backends():
            for use_double_wide_mlp, sliding_window in ((True, 128), (False, 128), (True, 16)):
                config_dict = deepcopy(GEMMA4_KV_SHARED_PLE_CONFIG)
                config_dict["use_double_wide_mlp"] = use_double_wide_mlp
                config_dict["sliding_window"] = sliding_window
                torch.random.manual_seed(42)
                _, trt, config = self._make_last_rows_models(config_dict, attn_backend)
                kv_cache_manager = self._get_kv_cache_manager(config, num_blocks=16, batch_size=4)
                try:
                    kv_cache_manager.add_dummy_requests(
                        [1, 2, 3, 4],
                        [
                            prompt_a.numel() + 1,
                            prompt_b.numel(),
                            prompt_b.numel(),
                            prompt_c.numel(),
                        ],
                    )
                    # The first part of prompt C is in the KV cache before its second part runs.
                    self._run_step(
                        trt, attn_backend, kv_cache_manager, [4], [prompt_c[:num_cached_c]], [0], 1
                    )
                    _, _, reused_metadata = _prepare_gemma4_step(
                        attn_backend,
                        kv_cache_manager,
                        *steps["context_only"],
                        chunked_prefill=True,
                    )
                    cached_view = None
                    for name, step in steps.items():
                        token_ids = step[1]
                        num_tokens = sum(ids.numel() for ids in token_ids)
                        seq_lens = torch.tensor([ids.numel() for ids in token_ids], device="cuda")
                        last_rows = seq_lens.cumsum(0) - 1
                        with self.subTest(
                            attn_backend=attn_backend,
                            use_double_wide_mlp=use_double_wide_mlp,
                            sliding_window=sliding_window,
                            step=name,
                        ):
                            # Both runs write the same K/V: the KV-shared layers write none.
                            full_logits, layer_rows = self._run_step(
                                trt,
                                attn_backend,
                                kv_cache_manager,
                                *step,
                                return_context_logits=True,
                            )
                            self._assert_layer_rows(layer_rows, num_tokens, num_tokens)
                            last_rows_logits, layer_rows = self._run_step(
                                trt,
                                attn_backend,
                                kv_cache_manager,
                                *step,
                                attn_metadata=reused_metadata,
                            )
                            self._assert_layer_rows(layer_rows, num_tokens, len(token_ids))
                            if attn_backend == "FLASHINFER":
                                view = reused_metadata._last_rows_metadata
                                self.assertIsNotNone(view)
                                self.assertIs(view, cached_view or view)
                                cached_view = view
                            torch.testing.assert_close(
                                last_rows_logits, full_logits[last_rows], atol=0.05, rtol=0.05
                            )
                finally:
                    kv_cache_manager.shutdown()

    @pytest.mark.high_cuda_memory
    @torch.no_grad()
    def test_kv_shared_last_rows_prefill_speedup(self) -> None:
        """The switch makes a context step of 8 x 2048 tokens at least 1.4 times faster.

        The model has the E4B geometry, with 18 KV-shared layers. The floor comes from SM103 runs
        on the TRTLLM backend, which measured 1.59 to 1.61.
        """
        if not is_sm_100f():
            self.skipTest("the TRTLLM backend serves Gemma 4 only on SM100-family GPUs")
        num_seqs, seq_len, warmup_steps, timed_steps = 8, 2048, 3, 10
        attn_backend = "TRTLLM"
        config = Gemma4TextConfig(**deepcopy(GEMMA4_E4B_GEOMETRY_CONFIG))
        torch.random.manual_seed(42)
        with unittest.mock.patch.dict(os.environ, {KV_SHARED_LAST_ROWS_ENV: "1"}):
            model = Gemma4ForCausalLM(
                ModelConfig(pretrained_config=config, attn_backend=attn_backend)
            ).cuda()
        for parameter in model.parameters():
            if parameter.ndim >= 2:
                torch.nn.init.normal_(parameter, std=0.02)
            else:
                parameter.uniform_(0.5, 1.5)
        num_layers, num_kv_shared_layers = config.num_hidden_layers, config.num_kv_shared_layers
        num_tokens = num_seqs * seq_len

        kv_cache_manager = self._get_kv_cache_manager(
            config,
            num_blocks=num_seqs * (seq_len // _TRTLLM_GEN_TOKENS_PER_BLOCK + 1),
            tokens_per_block=_TRTLLM_GEN_TOKENS_PER_BLOCK,
            batch_size=num_seqs,
        )
        self.addCleanup(kv_cache_manager.shutdown)
        request_ids = list(range(num_seqs))
        kv_cache_manager.add_dummy_requests(request_ids, [seq_len] * num_seqs)
        token_ids = list(
            torch.randint(
                0, config.vocab_size, (num_seqs, seq_len), dtype=torch.int32, device="cuda"
            )
        )
        input_ids, position_ids, attn_metadata = _prepare_gemma4_step(
            attn_backend, kv_cache_manager, request_ids, token_ids, [0] * num_seqs, num_seqs
        )

        def run_step(last_rows_only: bool) -> tuple[float, list[_LayerRows]]:
            """Seconds of one context step that returns last-token logits, and its layer rows."""
            model.kv_shared_last_rows_enabled = last_rows_only
            with torch.inference_mode(), _record_decoder_layer_rows(model) as rows:
                attn_metadata.prepare()
                torch.cuda.synchronize()
                start = time.perf_counter()
                logits = model.forward(
                    input_ids=input_ids, position_ids=position_ids, attn_metadata=attn_metadata
                )
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
            self.assertEqual(logits.shape, (num_seqs, config.vocab_size))
            return seconds, rows

        num_kv_writing_layers = num_layers - num_kv_shared_layers
        for _ in range(warmup_steps):
            _, last_rows_layers = run_step(last_rows_only=True)
            _, full_rows = run_step(last_rows_only=False)
            self.assertEqual(
                [rows.hidden_states for rows in last_rows_layers],
                [num_tokens] * num_kv_writing_layers + [num_seqs] * num_kv_shared_layers,
            )
            self.assertEqual([rows.hidden_states for rows in full_rows], [num_tokens] * num_layers)

        last_rows_seconds, full_seconds = [], []
        for _ in range(timed_steps):
            full_seconds.append(run_step(last_rows_only=False)[0])
            last_rows_seconds.append(run_step(last_rows_only=True)[0])
        full_median = statistics.median(full_seconds)
        last_rows_median = statistics.median(last_rows_seconds)
        speedup = full_median / last_rows_median
        print(
            f"\nkv_shared_last_rows prefill, {attn_backend}, {num_seqs} x {seq_len} tokens, "
            f"median of {timed_steps} steps: switch off {full_median * 1e3:.2f} ms, "
            f"on {last_rows_median * 1e3:.2f} ms, off / on {speedup:.3f}"
        )
        self.assertGreaterEqual(speedup, 1.4)


_ELIGIBLE_STEP = dict(
    num_contexts=1,
    num_tokens=8,
    num_seqs=2,
    padded_num_tokens=None,
    kv_cache_manager=SimpleNamespace(is_estimating_kv_cache=False),
)


@pytest.mark.parametrize(
    "metadata, arguments, expected",
    [
        ({}, {}, True),
        ({"num_contexts": 0}, {}, False),
        ({"num_tokens": 2}, {}, False),
        ({"padded_num_tokens": 16}, {}, False),
        ({"kv_cache_manager": SimpleNamespace(is_estimating_kv_cache=True)}, {}, False),
        ({"can_present_last_rows": lambda: False}, {}, False),
        ({}, {"return_context_logits": True}, False),
        ({}, {"spec_metadata": object()}, False),
        ({}, {"has_local_mask": True}, False),
        ({}, {"has_lora": True}, False),
    ],
)
def test_kv_shared_last_rows_step_guards(metadata: dict, arguments: dict, expected: bool) -> None:
    """Each condition alone keeps all rows of a step that is eligible without it."""
    step = unittest.mock.Mock(
        spec=AttentionMetadata,
        **{**_ELIGIBLE_STEP, "can_present_last_rows": lambda: True, **metadata},
    )
    call = dict(
        return_context_logits=False, spec_metadata=None, has_local_mask=False, has_lora=False
    )
    model = SimpleNamespace(kv_shared_last_rows_enabled=True)
    assert Gemma4ForCausalLM._reads_last_rows_only(model, step, **{**call, **arguments}) is expected
    model.kv_shared_last_rows_enabled = False
    assert not Gemma4ForCausalLM._reads_last_rows_only(model, step, **call)


@pytest.mark.parametrize("name", ["is_torch_compiling", "is_in_breakable_cuda_graph"])
def test_kv_shared_last_rows_graph_guards(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Compiled forwards, graph captures and metadata v2 keep all rows."""
    step = unittest.mock.Mock(
        spec=AttentionMetadata, **_ELIGIBLE_STEP, can_present_last_rows=lambda: True
    )
    model = SimpleNamespace(kv_shared_last_rows_enabled=True)
    reads_last_rows_only = partial(
        Gemma4ForCausalLM._reads_last_rows_only,
        model,
        return_context_logits=False,
        spec_metadata=None,
        has_local_mask=False,
        has_lora=False,
    )
    assert reads_last_rows_only(step)
    assert not reads_last_rows_only(SimpleNamespace(**_ELIGIBLE_STEP))
    monkeypatch.setattr(modeling_gemma4, name, lambda: True)
    assert not reads_last_rows_only(step)


@pytest.mark.parametrize(
    "value, num_kv_writing_layers, spec_worker, attention_dp, expected",
    [
        ("1", 8, None, False, True),
        ("true", 8, None, False, True),
        ("0", 8, None, False, False),
        ("1", 12, None, False, False),
        ("1", 8, object(), False, False),
        ("1", 8, None, True, False),
    ],
)
def test_kv_shared_last_rows_switch(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
    num_kv_writing_layers: int,
    spec_worker: object | None,
    attention_dp: bool,
    expected: bool,
) -> None:
    """The switch has no effect on a model that always keeps all rows."""
    monkeypatch.setenv(KV_SHARED_LAST_ROWS_ENV, value)
    model = SimpleNamespace(
        model=SimpleNamespace(num_kv_writing_layers=num_kv_writing_layers, layers=[None] * 12),
        spec_worker=spec_worker,
        model_config=SimpleNamespace(mapping=SimpleNamespace(enable_attention_dp=attention_dp)),
    )
    assert Gemma4ForCausalLM._resolve_kv_shared_last_rows(model) is expected
