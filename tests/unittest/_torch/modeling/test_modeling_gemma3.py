# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from copy import deepcopy
from dataclasses import dataclass
from unittest.mock import patch

import pytest
import torch
from _torch.helpers import make_hf_hybrid_cache_for_tests
from parameterized import parameterized
from transformers import Gemma3Config
from transformers import Gemma3ForCausalLM as HFGemma3ForCausalLM
from transformers import Gemma3TextConfig

import tensorrt_llm
from tensorrt_llm._torch.attention.backends import (AttentionMetadata,
                                                    FlashInferAttentionMetadata)
from tensorrt_llm._torch.attention.backends.utils import get_attention_backend
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.hf.gemma3_weight_mapper import \
    Gemma3HfWeightMapper
from tensorrt_llm._torch.models.modeling_gemma3 import (
    _MIN_COMPACT_IMAGE_MASK_EFFECTIVE_TOKENS, Gemma3ForCausalLM,
    _use_compact_image_mask_for_lengths)
from tensorrt_llm._torch.models.modeling_gemma3vl import Gemma3VLM
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import \
    KVCacheManagerV2
from tensorrt_llm.inputs.multimodal import MultimodalParams
from tensorrt_llm.llmapi.llm_args import (CacheTransceiverConfig, KvCacheConfig,
                                          KvCacheConnectorConfig, SleepConfig,
                                          TorchLlmArgs)
from tensorrt_llm.llmapi.llm_utils import apply_model_defaults_to_llm_args
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo

GEMMA3_1B_CONFIG = {
    "architectures": ["Gemma3ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attn_logit_softcapping": None,
    "bos_token_id": 2,
    "cache_implementation": "hybrid",
    "eos_token_id": [1, 106],
    "final_logit_softcapping": None,
    "head_dim": 256,
    "hidden_activation": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "initializer_range": 0.02,
    "intermediate_size": 6912,
    "max_position_embeddings": 32768,
    "model_type": "gemma3_text",
    "num_attention_heads": 4,
    "num_hidden_layers": 6,
    "num_key_value_heads": 1,
    "pad_token_id": 0,
    "query_pre_attn_scalar": 256,
    "rms_norm_eps": 1e-06,
    "rope_local_base_freq": 10000,
    "rope_scaling": None,
    "rope_theta": 1000000,
    "sliding_window": 4,
    "sliding_window_pattern": 6,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.50.0.dev0",
    "use_cache": True,
    "vocab_size": 262144
}

GEMMA3_27B_CONFIG = {
    "architectures": ["Gemma3ForConditionalGeneration"],
    "boi_token_index": 255999,
    "eoi_token_index": 256000,
    "eos_token_id": [1, 106],
    "image_token_index": 262144,
    "initializer_range": 0.02,
    "mm_tokens_per_image": 256,
    "model_type": "gemma3",
    "text_config": {
        "head_dim": 128,
        "hidden_size": 5376,
        "intermediate_size": 21504,
        "model_type": "gemma3_text",
        "num_attention_heads": 32,
        "num_hidden_layers": 6,
        "num_key_value_heads": 16,
        "query_pre_attn_scalar": 168,
        "rope_scaling": {
            "factor": 8.0,
            "rope_type": "linear"
        },
        "sliding_window": 4,
        "sliding_window_pattern": 6,
    },
    "torch_dtype": "bfloat16",
    "transformers_version": "4.50.0.dev0",
    "vision_config": {
        "hidden_size": 1152,
        "image_size": 896,
        "intermediate_size": 4304,
        "model_type": "siglip_vision_model",
        "num_attention_heads": 16,
        "num_hidden_layers": 27,
        "patch_size": 14,
        "vision_use_head": False
    }
}

GEMMA3_VLM_TINY_CONFIG = {
    "architectures": ["Gemma3ForConditionalGeneration"],
    "boi_token_index": 255,
    "eoi_token_index": 256,
    "eos_token_id": [1, 106],
    "image_token_index": 257,
    "initializer_range": 0.02,
    "mm_tokens_per_image": 4,
    "model_type": "gemma3",
    "text_config": {
        "head_dim": 128,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "max_position_embeddings": 1024,
        "model_type": "gemma3_text",
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "query_pre_attn_scalar": 128,
        "rms_norm_eps": 1e-06,
        "rope_local_base_freq": 10000,
        "rope_theta": 1000000,
        "sliding_window": 4,
        "sliding_window_pattern": 2,
        "vocab_size": 512,
    },
    "torch_dtype": "bfloat16",
    "vision_config": {
        "hidden_size": 256,
        "image_size": 56,
        "intermediate_size": 512,
        "model_type": "siglip_vision_model",
        "num_attention_heads": 4,
        "num_hidden_layers": 1,
        "patch_size": 14,
        "vision_use_head": False,
    },
}


@dataclass(repr=False)
class Scenario:
    backend: str
    config_name: str

    def __repr__(self) -> str:
        return f"backend:{self.backend.lower()}_config:{self.config_name.lower()}"


class TestGemma3(unittest.TestCase):

    def get_kv_cache_manager(self,
                             dtype: torch.dtype,
                             config: Gemma3TextConfig,
                             tokens_per_block: int,
                             max_seq_len: int,
                             batch_size: int,
                             num_blocks: int,
                             max_attention_window=None,
                             mapping=None):
        if dtype == torch.half:
            kv_cache_dtype = tensorrt_llm.bindings.DataType.HALF
        elif dtype == torch.bfloat16:
            kv_cache_dtype = tensorrt_llm.bindings.DataType.BF16
        else:
            raise ValueError("Invalid dtype")

        if mapping is None:
            mapping = Mapping(world_size=1, tp_size=1, rank=0)
        kv_cache_config = KvCacheConfig(
            enable_block_reuse=False,
            enable_partial_reuse=False,
            copy_on_partial_reuse=False,
            max_tokens=num_blocks * tokens_per_block,
            max_attention_window=max_attention_window)
        kv_cache_manager = KVCacheManagerV2(
            kv_cache_config,
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
            num_layers=config.num_hidden_layers,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=batch_size,
            mapping=mapping,
            dtype=kv_cache_dtype,
        )
        return kv_cache_manager

    def test_gemma3_sanity(self):

        # Using 1B config for sanity test.
        config_dict = deepcopy(GEMMA3_1B_CONFIG)
        gemma3_config = Gemma3TextConfig.from_dict(config_dict)

        dtype = gemma3_config.torch_dtype
        device = torch.device('cuda')

        model_config = ModelConfig(pretrained_config=gemma3_config)
        gemma3 = Gemma3ForCausalLM(model_config).to(device)

        input_ids = torch.tensor([100, 200, 300, 400, 500, 600, 700, 800],
                                 dtype=torch.int,
                                 device=device)

        context_sequence_lengths = [3, 2, 1]
        sequence_lengths = context_sequence_lengths + [1, 1]
        past_seen_tokens = [0, 0, 0, 62, 75]
        request_ids = list(range(len(sequence_lengths)))
        token_nums = (torch.tensor(past_seen_tokens) +
                      torch.tensor(sequence_lengths)).tolist()
        prompt_lens = token_nums[:3] + past_seen_tokens[3:]

        num_blocks = 100
        tokens_per_block = 128
        max_seq_len = num_blocks * tokens_per_block
        batch_size = len(context_sequence_lengths) + 2
        kv_cache_manager = self.get_kv_cache_manager(
            dtype=dtype,
            config=gemma3_config,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
            num_blocks=num_blocks)
        kv_cache_manager.add_dummy_requests(request_ids, token_nums)

        metadata_cls = get_attention_backend(model_config.attn_backend).Metadata
        attn_metadata = metadata_cls(
            seq_lens=torch.tensor(sequence_lengths, dtype=torch.int),
            num_contexts=len(context_sequence_lengths),
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=past_seen_tokens,
            ),
            kv_cache_manager=kv_cache_manager,
            request_ids=request_ids,
            prompt_lens=prompt_lens,
            max_num_requests=len(context_sequence_lengths) + 2,
            max_num_tokens=8192,
        )

        position_ids = []
        for i, tokens in enumerate(past_seen_tokens):
            seq_len = context_sequence_lengths[i] if i < len(
                context_sequence_lengths) else 1
            position_id = torch.arange(tokens,
                                       tokens + seq_len,
                                       device=input_ids.device)
            position_ids.append(position_id)

        position_ids = torch.cat(position_ids).unsqueeze(0)

        with torch.inference_mode():
            attn_metadata.prepare()
            logits = gemma3.forward(input_ids=input_ids,
                                    position_ids=position_ids,
                                    attn_metadata=attn_metadata)

        self.assertEqual(len(past_seen_tokens), logits.shape[0])

        with torch.inference_mode():
            attn_metadata.prepare()
            logits = gemma3.forward(input_ids=input_ids,
                                    position_ids=position_ids,
                                    attn_metadata=attn_metadata,
                                    return_context_logits=True)
        self.assertEqual(input_ids.shape, logits.shape[:-1])

        kv_cache_manager.shutdown()

    def _verify_params_flushed_upon_prepare(self,
                                            attn_metadata: AttentionMetadata):
        # This check is valid only for FlashInferAttentionMetadata. It checks that the PlanParams specific
        # to forward call with custom mask exist right after the forward call and are flushed upon prepare.
        if isinstance(attn_metadata, FlashInferAttentionMetadata):
            # Right after forward call with custom mask, plan_params will have non-trivial attention_mask_data.
            # One for global-prefill, other for local-prefill.
            self.assertEqual(len(attn_metadata._plan_params_to_wrappers), 2)
            for plan_params in attn_metadata._plan_params_to_wrappers.keys():
                assert plan_params.attention_mask_data is not None
            # Prepare should flush the params with non-trivial attention_mask_data.
            attn_metadata.prepare()
            self.assertEqual(len(attn_metadata._plan_params_to_wrappers), 0)

    # Allow room for small fraction of elements to fail. This is to mitigate flakiness.
    def _assert_most_elems_close(self, actual_value, ref_value, atol, rtol,
                                 max_failed_fraction):
        matches = torch.isclose(actual_value, ref_value, atol=atol, rtol=rtol)
        failed_fraction = (~matches).float().mean().item()
        assert failed_fraction <= max_failed_fraction, (
            f"Exceeded tolerance: {failed_fraction*100:.2f}% of elements differ more than allowed "
            f"(max allowed {max_failed_fraction*100:.2f}%)")

    @parameterized.expand([
        Scenario(backend="TRTLLM", config_name="1B"),
        Scenario(backend="VANILLA", config_name="1B"),
        Scenario(backend="FLASHINFER", config_name="1B"),
        Scenario(backend="TRTLLM", config_name="27B"),
        Scenario(backend="VANILLA", config_name="27B"),
        Scenario(backend="FLASHINFER", config_name="27B"),
    ], lambda testcase_func, param_num, param:
                          f"{testcase_func.__name__}[{param.args[0]}]")
    @torch.no_grad()
    def test_gemma3_allclose_to_hf(self, scenario: Scenario) -> None:
        """
        Compare output to HF.
        """
        backend = scenario.backend
        config_name = scenario.config_name
        metadata_cls = get_attention_backend(backend).Metadata

        torch.random.manual_seed(0)

        # Select the appropriate config based on the scenario
        if config_name == "1B":
            config_dict = deepcopy(GEMMA3_1B_CONFIG)
        elif config_name == "27B":
            config_dict = deepcopy(GEMMA3_27B_CONFIG)
        else:
            raise ValueError(f"Unknown config_name: {config_name}")

        if config_name == "27B":
            gemma3_config = Gemma3Config.from_dict(config_dict)
            gemma3_config.text_config.torch_dtype = gemma3_config.torch_dtype
            gemma3_config = gemma3_config.text_config
        else:
            gemma3_config = Gemma3TextConfig.from_dict(config_dict)

        dtype = gemma3_config.torch_dtype
        device = torch.device('cuda')

        num_blocks = 2
        tokens_per_block = 128
        max_seq_len = num_blocks * tokens_per_block
        batch_size = 2

        hf_gemma3 = HFGemma3ForCausalLM(gemma3_config).to(dtype).to(
            device).eval()
        hf_cache = make_hf_hybrid_cache_for_tests(
            gemma3_config,
            max_batch_size=1,
            max_cache_len=10,
            device=device,
            dtype=dtype,
        )

        model_config = ModelConfig(pretrained_config=gemma3_config,
                                   attn_backend=backend)
        gemma3 = Gemma3ForCausalLM(model_config).to(dtype).to(device)
        weight_mapper = Gemma3HfWeightMapper()
        weight_mapper.init_model_and_config(gemma3, model_config)
        gemma3.load_weights(hf_gemma3.state_dict(), weight_mapper)

        kv_cache_manager = self.get_kv_cache_manager(
            dtype=dtype,
            config=gemma3_config,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
            num_blocks=num_blocks)
        self.addCleanup(kv_cache_manager.shutdown)

        # Context phase.
        input_ids = torch.tensor([100, 200, 300, 400, 500, 600, 700, 800],
                                 dtype=torch.int32,
                                 device=device)
        num_cached_tokens_per_seq = [0]
        request_ids = [1]
        token_nums = [input_ids.size(-1) + 2]
        prompt_lens = [input_ids.size(-1)]
        kv_cache_manager.add_dummy_requests(request_ids, token_nums)

        attn_metadata = metadata_cls(
            seq_lens=torch.tensor([input_ids.size(-1)], dtype=torch.int),
            num_contexts=1,
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=num_cached_tokens_per_seq,
            ),
            max_num_requests=batch_size,
            max_num_tokens=8192,
            kv_cache_manager=kv_cache_manager,
            request_ids=request_ids,
            prompt_lens=prompt_lens,
        )
        position_ids = [torch.arange(0, input_ids.size(-1), dtype=torch.int32)]
        position_ids = torch.cat(position_ids).unsqueeze(0).cuda()

        # This helps us better test the custom masking utils for Gemma3 VLM as well
        # as SWA plumbing for FlashInfer. All tokens being text tokens should yield
        # same results as using global or local attention for appropriate layers.
        if backend == "FLASHINFER":
            image_token_mask = torch.tensor(
                [False, False, False, False, False, False, False, False],
                device=device)
        else:
            image_token_mask = None

        with torch.inference_mode():
            attn_metadata.prepare()
            logits = gemma3.forward(input_ids=input_ids,
                                    position_ids=position_ids,
                                    attn_metadata=attn_metadata,
                                    image_token_mask=image_token_mask)
            ref = hf_gemma3.forward(input_ids=input_ids.unsqueeze(0),
                                    position_ids=position_ids,
                                    past_key_values=hf_cache,
                                    use_cache=True)
            self._assert_most_elems_close(actual_value=logits,
                                          ref_value=ref.logits[:, -1].float(),
                                          atol=0.4,
                                          rtol=0.4,
                                          max_failed_fraction=0.001)
            self._verify_params_flushed_upon_prepare(attn_metadata)

            if backend in ("FLASHINFER", "TRTLLM"):
                # Reuse this model/cache setup to compare both representations
                # for actual image tokens, including local and global layers.
                img_mask = torch.tensor(
                    [False, True, True, True, False, False, False, False],
                    device=device)
                dense = gemma3.forward(input_ids=input_ids,
                                       position_ids=position_ids,
                                       attn_metadata=attn_metadata,
                                       image_token_mask=img_mask,
                                       return_context_logits=True)
                with patch(
                        "tensorrt_llm._torch.models.modeling_gemma3._MIN_COMPACT_IMAGE_MASK_EFFECTIVE_TOKENS",
                        1), patch.object(
                            gemma3,
                            "get_attention_mask",
                            side_effect=AssertionError("Dense mask allocated")):
                    compact = gemma3.forward(input_ids=input_ids,
                                             position_ids=position_ids,
                                             attn_metadata=attn_metadata,
                                             image_token_mask=img_mask,
                                             return_context_logits=True)
                # Reuse this model test's multilayer BF16 comparison policy.
                self._assert_most_elems_close(actual_value=compact,
                                              ref_value=dense,
                                              atol=0.4,
                                              rtol=0.4,
                                              max_failed_fraction=0.001)
                if backend == "TRTLLM":
                    # Verify a kv_cache_config.max_attention_window cap on global
                    # layers is honored by TRTLLM's compact variable-window bounds
                    # and matches the dense TRTLLM path.
                    global_window_cap = 3
                    capped_windows = [
                        global_window_cap if not layer.self_attn.is_sliding else
                        gemma3_config.sliding_window
                        for layer in gemma3.model.layers
                    ]
                    capped_kv_mgr = self.get_kv_cache_manager(
                        dtype=dtype,
                        config=gemma3_config,
                        tokens_per_block=tokens_per_block,
                        max_seq_len=max_seq_len,
                        batch_size=batch_size,
                        num_blocks=num_blocks,
                        max_attention_window=capped_windows)
                    try:
                        capped_kv_mgr.add_dummy_requests(
                            request_ids, token_nums)
                        capped_meta = metadata_cls(
                            seq_lens=torch.tensor([input_ids.size(-1)],
                                                  dtype=torch.int),
                            num_contexts=1,
                            kv_cache_params=KVCacheParams(
                                use_cache=True,
                                num_cached_tokens_per_seq=[0],
                            ),
                            max_num_requests=batch_size,
                            max_num_tokens=8192,
                            kv_cache_manager=capped_kv_mgr,
                            request_ids=request_ids,
                            prompt_lens=prompt_lens,
                        )
                        capped_meta.prepare()
                        # Use a 5-token image span (> sliding_window=4 and >
                        # global_window_cap=3) so the starts assertion separates
                        # strict global capping (starts[5]==3) from image widening.
                        long_img_mask = torch.tensor(
                            [False, True, True, True, True, True, False, False],
                            device=device)
                        dense_capped = gemma3.forward(
                            input_ids=input_ids,
                            position_ids=position_ids,
                            attn_metadata=capped_meta,
                            image_token_mask=long_img_mask,
                            return_context_logits=True)
                        global_layer = next(layer
                                            for layer in gemma3.model.layers
                                            if not layer.self_attn.is_sliding)
                        orig_global_attn_forward = global_layer.self_attn.forward
                        observed_global_starts = []

                        def _capture_global_starts(*args, **kwargs):
                            observed_global_starts.append(
                                kwargs.get("variable_window_token_starts"))
                            return orig_global_attn_forward(*args, **kwargs)

                        with patch(
                                "tensorrt_llm._torch.models.modeling_gemma3._MIN_COMPACT_IMAGE_MASK_EFFECTIVE_TOKENS",
                                1), patch.object(
                                    gemma3,
                                    "get_attention_mask",
                                    side_effect=AssertionError(
                                        "Dense mask allocated")), patch.object(
                                            global_layer.self_attn,
                                            "forward",
                                            side_effect=_capture_global_starts):
                            compact_capped = gemma3.forward(
                                input_ids=input_ids,
                                position_ids=position_ids,
                                attn_metadata=capped_meta,
                                image_token_mask=long_img_mask,
                                return_context_logits=True)
                        expected_global_starts = torch.clamp(
                            torch.arange(input_ids.size(-1),
                                         device=device,
                                         dtype=torch.int32) -
                            global_window_cap + 1,
                            min=0)
                        assert len(observed_global_starts) == 1
                        assert observed_global_starts[0] is not None
                        assert int(observed_global_starts[0][5].item()) == 3
                        torch.testing.assert_close(observed_global_starts[0],
                                                   expected_global_starts)
                        self._assert_most_elems_close(
                            actual_value=compact_capped,
                            ref_value=dense_capped,
                            atol=0.4,
                            rtol=0.4,
                            max_failed_fraction=0.001)
                    finally:
                        capped_kv_mgr.shutdown()

                    # Also verify two distinct global-layer caps (W=3 on layer 2,
                    # W=5 on layer 5) across two packed contexts ([8, 6]) in one
                    # forward pass, checking per-layer starts and position restart
                    # at the first row of context 2.
                    if config_name == "1B":
                        multi_cfg_dict = deepcopy(GEMMA3_1B_CONFIG)
                        multi_cfg_dict["sliding_window_pattern"] = 3
                        multi_cfg = Gemma3TextConfig.from_dict(multi_cfg_dict)
                        multi_model_cfg = ModelConfig(
                            pretrained_config=multi_cfg, attn_backend=backend)
                        multi_gemma3 = Gemma3ForCausalLM(multi_model_cfg).to(
                            dtype).to(device)
                        multi_weight_mapper = Gemma3HfWeightMapper()
                        multi_weight_mapper.init_model_and_config(
                            multi_gemma3, multi_model_cfg)
                        multi_gemma3.load_weights(hf_gemma3.state_dict(),
                                                  multi_weight_mapper)
                        multi_caps = [4, 4, 3, 4, 4, 5]
                        multi_global_layers = [
                            layer for layer in multi_gemma3.model.layers
                            if not layer.self_attn.is_sliding
                        ]
                        assert [
                            layer.self_attn.layer_idx
                            for layer in multi_global_layers
                        ] == [2, 5]
                        multi_kv_mgr = self.get_kv_cache_manager(
                            dtype=dtype,
                            config=multi_cfg,
                            tokens_per_block=tokens_per_block,
                            max_seq_len=max_seq_len,
                            batch_size=2,
                            num_blocks=4,
                            max_attention_window=multi_caps)
                        try:
                            ctx_lens = [8, 6]
                            multi_kv_mgr.add_dummy_requests(
                                [1, 2], [ctx_len + 2 for ctx_len in ctx_lens])
                            packed_ids = torch.tensor(
                                [
                                    100, 200, 300, 400, 500, 600, 700, 800, 110,
                                    210, 310, 410, 510, 610
                                ],
                                dtype=torch.int32,
                                device=device,
                            )
                            packed_pos = torch.cat([
                                torch.arange(ctx_len, dtype=torch.int32)
                                for ctx_len in ctx_lens
                            ]).unsqueeze(0).to(device)
                            packed_img_mask = torch.tensor(
                                [
                                    False, True, True, True, True, True, True,
                                    False, False, True, True, True, True, False
                                ],
                                device=device,
                            )
                            packed_meta = metadata_cls(
                                seq_lens=torch.tensor(ctx_lens,
                                                      dtype=torch.int),
                                num_contexts=2,
                                kv_cache_params=KVCacheParams(
                                    use_cache=True,
                                    num_cached_tokens_per_seq=[0, 0],
                                ),
                                max_num_requests=2,
                                max_num_tokens=8192,
                                kv_cache_manager=multi_kv_mgr,
                                request_ids=[1, 2],
                                prompt_lens=ctx_lens,
                            )
                            packed_meta.prepare()
                            packed_dense = multi_gemma3.forward(
                                input_ids=packed_ids,
                                position_ids=packed_pos,
                                attn_metadata=packed_meta,
                                image_token_mask=packed_img_mask,
                                return_context_logits=True,
                            )
                            observed_by_layer: dict[int, torch.Tensor] = {}

                            def _wrap_global(layer):
                                orig_fwd = layer.self_attn.forward

                                def _wrapped(*args, **kwargs):
                                    observed_by_layer[
                                        layer.self_attn.layer_idx] = kwargs.get(
                                            "variable_window_token_starts")
                                    return orig_fwd(*args, **kwargs)

                                return _wrapped

                            with patch(
                                    "tensorrt_llm._torch.models.modeling_gemma3._MIN_COMPACT_IMAGE_MASK_EFFECTIVE_TOKENS",
                                    1), patch.object(
                                        multi_gemma3,
                                        "get_attention_mask",
                                        side_effect=AssertionError(
                                            "Dense mask allocated")
                                    ), patch.object(
                                        multi_global_layers[0].self_attn,
                                        "forward",
                                        side_effect=_wrap_global(
                                            multi_global_layers[0])
                                    ), patch.object(
                                        multi_global_layers[1].self_attn,
                                        "forward",
                                        side_effect=_wrap_global(
                                            multi_global_layers[1])):
                                packed_compact = multi_gemma3.forward(
                                    input_ids=packed_ids,
                                    position_ids=packed_pos,
                                    attn_metadata=packed_meta,
                                    image_token_mask=packed_img_mask,
                                    return_context_logits=True,
                                )
                            for layer_idx, cap in ((2, 3), (5, 5)):
                                expected_packed = torch.cat([
                                    torch.clamp(
                                        torch.arange(ctx_len,
                                                     device=device,
                                                     dtype=torch.int32) - cap +
                                        1,
                                        min=0,
                                    ) for ctx_len in ctx_lens
                                ])
                                got = observed_by_layer[layer_idx]
                                assert got is not None
                                # First row of second context (index 8) restarts at 0.
                                assert int(got[8].item()) == 0
                                torch.testing.assert_close(got, expected_packed)
                            expected_packed_shape = (sum(ctx_lens),
                                                     multi_cfg.vocab_size)
                            assert packed_dense.shape == expected_packed_shape
                            assert packed_compact.shape == expected_packed_shape
                            self._assert_most_elems_close(
                                actual_value=packed_compact,
                                ref_value=packed_dense,
                                atol=0.4,
                                rtol=0.4,
                                max_failed_fraction=0.001,
                            )
                        finally:
                            multi_kv_mgr.shutdown()

                        # Also verify a non-identity cache layer_offsets mapping
                        # (PP rank 1 owning layers [3, 4, 5] at local slots
                        # [0, 1, 2]) runs the real decoder forward, delivers
                        # global layer 5's cap from local slot 2 to layer 5's
                        # attention forward (not global index 5 or local key 2),
                        # and matches dense TRTLLM logits.
                        pp_kv_mgr = self.get_kv_cache_manager(
                            dtype=dtype,
                            config=multi_cfg,
                            tokens_per_block=tokens_per_block,
                            max_seq_len=max_seq_len,
                            batch_size=2,
                            num_blocks=4,
                            max_attention_window=[4, 4, 5, 4, 4, 3],
                            mapping=Mapping(world_size=2, pp_size=2, rank=1),
                        )
                        try:
                            assert pp_kv_mgr.layer_offsets == {3: 0, 4: 1, 5: 2}
                            assert list(pp_kv_mgr.max_attention_window_vec) == [
                                4, 4, 3
                            ]
                            pp_kv_mgr.add_dummy_requests(
                                [1, 2], [ctx_len + 2 for ctx_len in ctx_lens])
                            pp_meta = metadata_cls(
                                seq_lens=torch.tensor(ctx_lens,
                                                      dtype=torch.int),
                                num_contexts=2,
                                kv_cache_params=KVCacheParams(
                                    use_cache=True,
                                    num_cached_tokens_per_seq=[0, 0],
                                ),
                                max_num_requests=2,
                                max_num_tokens=8192,
                                kv_cache_manager=pp_kv_mgr,
                                request_ids=[1, 2],
                                prompt_lens=ctx_lens,
                            )
                            pp_meta.prepare()
                            pp_gemma3 = Gemma3ForCausalLM(multi_model_cfg).to(
                                dtype).to(device)
                            pp_weight_mapper = Gemma3HfWeightMapper()
                            pp_weight_mapper.init_model_and_config(
                                pp_gemma3, multi_model_cfg)
                            pp_gemma3.load_weights(hf_gemma3.state_dict(),
                                                   pp_weight_mapper)
                            pp_gemma3.model.layers = torch.nn.ModuleList(
                                list(pp_gemma3.model.layers)[3:])
                            pp_layer5 = pp_gemma3.model.layers[-1]
                            assert pp_layer5.self_attn.layer_idx == 5
                            assert not pp_layer5.self_attn.is_sliding
                            orig_pp_layer5_fwd = pp_layer5.self_attn.forward
                            observed_pp_layer5_starts: list[torch.Tensor
                                                            | None] = []

                            def _observe_pp_layer5_starts(*args, **kwargs):
                                observed_pp_layer5_starts.append(
                                    kwargs.get("variable_window_token_starts"))
                                return orig_pp_layer5_fwd(*args, **kwargs)

                            pp_dense = pp_gemma3.forward(
                                input_ids=packed_ids,
                                position_ids=packed_pos,
                                attn_metadata=pp_meta,
                                image_token_mask=packed_img_mask,
                                return_context_logits=True,
                            )
                            with patch(
                                    "tensorrt_llm._torch.models.modeling_gemma3._MIN_COMPACT_IMAGE_MASK_EFFECTIVE_TOKENS",
                                    1), patch.object(
                                        pp_gemma3,
                                        "get_attention_mask",
                                        side_effect=AssertionError(
                                            "Dense mask allocated")
                                    ), patch.object(
                                        pp_layer5.self_attn,
                                        "forward",
                                        side_effect=_observe_pp_layer5_starts):
                                pp_compact = pp_gemma3.forward(
                                    input_ids=packed_ids,
                                    position_ids=packed_pos,
                                    attn_metadata=pp_meta,
                                    image_token_mask=packed_img_mask,
                                    return_context_logits=True,
                                )
                            assert len(observed_pp_layer5_starts) == 1
                            got_pp_layer5 = observed_pp_layer5_starts[0]
                            assert got_pp_layer5 is not None
                            expected_pp_layer5 = torch.cat([
                                torch.clamp(
                                    torch.arange(ctx_len,
                                                 device=device,
                                                 dtype=torch.int32) - 3 + 1,
                                    min=0,
                                ) for ctx_len in ctx_lens
                            ])
                            assert int(got_pp_layer5[8].item()) == 0
                            torch.testing.assert_close(got_pp_layer5,
                                                       expected_pp_layer5)
                            assert pp_dense.shape == expected_packed_shape
                            assert pp_compact.shape == expected_packed_shape
                            self._assert_most_elems_close(
                                actual_value=pp_compact,
                                ref_value=pp_dense,
                                atol=0.4,
                                rtol=0.4,
                                max_failed_fraction=0.001,
                            )
                        finally:
                            pp_kv_mgr.shutdown()
                # Restore the text prefill cache used by the HF decode comparison.
                gemma3.forward(input_ids=input_ids,
                               position_ids=position_ids,
                               attn_metadata=attn_metadata,
                               image_token_mask=image_token_mask)

        # Generation phase.
        gen_input_ids = torch.tensor([900], dtype=torch.int, device=device)
        num_cached_tokens_per_seq = [input_ids.size(-1)]
        attn_metadata = metadata_cls(
            seq_lens=torch.tensor([gen_input_ids.size(-1)], dtype=torch.int),
            num_contexts=0,
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=num_cached_tokens_per_seq,
            ),
            kv_cache_manager=kv_cache_manager,
            request_ids=request_ids,
            prompt_lens=prompt_lens,
            max_num_requests=batch_size,
            max_num_tokens=8192,
        )

        gen_position_ids = [
            torch.arange(input_ids.size(-1),
                         input_ids.size(-1) + gen_input_ids.size(-1))
        ]
        gen_position_ids = torch.cat(gen_position_ids).unsqueeze(0).cuda()
        with torch.inference_mode():
            attn_metadata.prepare()
            logits = gemma3.forward(input_ids=gen_input_ids,
                                    position_ids=gen_position_ids,
                                    attn_metadata=attn_metadata)
            ref = hf_gemma3.forward(input_ids=gen_input_ids.unsqueeze(0),
                                    position_ids=gen_position_ids,
                                    past_key_values=hf_cache,
                                    use_cache=True,
                                    cache_position=torch.LongTensor(
                                        [input_ids.size(-1)]).to(device),
                                    last_cache_position=input_ids.size(-1) + 1)
            self._assert_most_elems_close(actual_value=logits,
                                          ref_value=ref.logits[:, -1].float(),
                                          atol=0.4,
                                          rtol=0.4,
                                          max_failed_fraction=0.001)

            if backend == "TRTLLM":
                kv_cache_manager.add_dummy_requests([2], [input_ids.size(-1)])
                mixed_ids = torch.cat([
                    input_ids,
                    torch.tensor([901], dtype=torch.int32, device=device),
                ])
                mixed_pos = torch.cat([
                    torch.arange(0,
                                 input_ids.size(-1),
                                 dtype=torch.int32,
                                 device=device),
                    torch.tensor([input_ids.size(-1) + 1],
                                 dtype=torch.int32,
                                 device=device),
                ]).unsqueeze(0)
                mixed_meta = metadata_cls(
                    seq_lens=torch.tensor([input_ids.size(-1), 1],
                                          dtype=torch.int),
                    num_contexts=1,
                    kv_cache_params=KVCacheParams(
                        use_cache=True,
                        num_cached_tokens_per_seq=[0, input_ids.size(-1) + 1],
                    ),
                    kv_cache_manager=kv_cache_manager,
                    request_ids=[2, 1],
                    prompt_lens=[input_ids.size(-1),
                                 input_ids.size(-1)],
                    max_num_requests=batch_size,
                    max_num_tokens=8192,
                )
                mixed_img_mask = torch.tensor([
                    False, True, True, True, False, False, False, False, False
                ],
                                              device=device)
                mixed_meta.prepare()
                mixed_dense = gemma3.forward(
                    input_ids=mixed_ids,
                    position_ids=mixed_pos,
                    attn_metadata=mixed_meta,
                    image_token_mask=mixed_img_mask,
                    return_context_logits=True,
                )
                with patch(
                        "tensorrt_llm._torch.models.modeling_gemma3._MIN_COMPACT_IMAGE_MASK_EFFECTIVE_TOKENS",
                        1), patch.object(
                            gemma3,
                            "get_attention_mask",
                            side_effect=AssertionError("Dense mask allocated")):
                    mixed_compact = gemma3.forward(
                        input_ids=mixed_ids,
                        position_ids=mixed_pos,
                        attn_metadata=mixed_meta,
                        image_token_mask=mixed_img_mask,
                        return_context_logits=True,
                    )
                self._assert_most_elems_close(actual_value=mixed_compact,
                                              ref_value=mixed_dense,
                                              atol=0.4,
                                              rtol=0.4,
                                              max_failed_fraction=0.001)

    def test_gemma3_attention_mask(self):
        # Check the real routing boundary before constructing this test's model.
        self.assertEqual(_MIN_COMPACT_IMAGE_MASK_EFFECTIVE_TOKENS, 8192)
        for lengths, expected in (([], False), ([0], False), ([8191], False),
                                  ([8192], True), ([8192, 1], False)):
            self.assertEqual(_use_compact_image_mask_for_lengths(lengths),
                             expected)
        config_dict = deepcopy(GEMMA3_1B_CONFIG)
        gemma3_config = Gemma3TextConfig.from_dict(config_dict)

        dtype = gemma3_config.torch_dtype
        device = torch.device('cuda')

        model_config = ModelConfig(pretrained_config=gemma3_config,
                                   attn_backend="FLASHINFER")
        gemma3 = Gemma3ForCausalLM(model_config).to(device)

        input_ids = torch.tensor([100, 200, 300, 400, 500, 600, 700, 800],
                                 dtype=torch.int,
                                 device=device)

        # This initial setup is to populate KV cache so that attn_metadata has the info
        # needed for generating mask.
        context_sequence_lengths = [3, 2, 1]
        sequence_lengths = context_sequence_lengths + [1, 1]
        past_seen_tokens = [0, 0, 0, 2, 1]
        request_ids = list(range(len(sequence_lengths)))
        token_nums = (torch.tensor(past_seen_tokens) +
                      torch.tensor(sequence_lengths)).tolist()
        prompt_lens = token_nums[:3] + past_seen_tokens[3:]

        num_blocks = 100
        tokens_per_block = 128
        max_seq_len = num_blocks * tokens_per_block
        batch_size = len(context_sequence_lengths) + 2
        kv_cache_manager = self.get_kv_cache_manager(
            dtype=dtype,
            config=gemma3_config,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
            num_blocks=num_blocks)
        kv_cache_manager.add_dummy_requests(request_ids, token_nums)

        metadata_cls = get_attention_backend(model_config.attn_backend).Metadata
        assert metadata_cls == FlashInferAttentionMetadata
        attn_metadata = metadata_cls(
            seq_lens=torch.tensor(sequence_lengths, dtype=torch.int),
            num_contexts=len(context_sequence_lengths),
            kv_cache_params=KVCacheParams(
                use_cache=True,
                num_cached_tokens_per_seq=past_seen_tokens,
            ),
            kv_cache_manager=kv_cache_manager,
            request_ids=request_ids,
            prompt_lens=prompt_lens,
            max_num_requests=len(context_sequence_lengths) + 2,
            max_num_tokens=8192,
        )
        attn_metadata.prepare()

        # First sample has 2 image tokens, second sample has 2 image tokens, third sample has none.
        image_token_mask = torch.tensor(
            [True, True, False, True, True, True, False, False], device=device)
        causal_mask = gemma3.get_attention_mask(
            image_token_mask=image_token_mask, attn_metadata=attn_metadata)
        # Causal mask for context request 1.
        ctx_request_1_mask = torch.tensor(
            [[True, True, False], [True, True, False], [True, True, True]],
            device=device)
        # Causal mask for context request 2.
        ctx_request_2_mask = torch.tensor([[True, True], [True, True]],
                                          device=device)
        # Causal mask for context request 3.
        ctx_request_3_mask = torch.tensor([[True]], device=device)

        expected_causal_mask = torch.cat([
            ctx_request_1_mask.flatten(),
            ctx_request_2_mask.flatten(),
            ctx_request_3_mask.flatten(),
        ],
                                         dim=0)
        torch.testing.assert_close(causal_mask, expected_causal_mask)

        with patch(
                "tensorrt_llm._torch.models.modeling_gemma3._MIN_COMPACT_IMAGE_MASK_EFFECTIVE_TOKENS",
                1), patch.object(gemma3.config,
                                 "sliding_window", 2), patch.object(
                                     gemma3.model,
                                     "forward") as packed, patch.object(
                                         gemma3.logits_processor, "forward"):
            gemma3.forward(attn_metadata,
                           input_ids=input_ids,
                           image_token_mask=image_token_mask)
        bounds = packed.call_args.kwargs
        offset = 0
        for length in context_sequence_lengths:
            rows = slice(offset, offset + length)
            keys = torch.arange(length, device=device)[None, :]
            ends = bounds["variable_window_token_ends"][rows, None]
            for kind, window in (("local", 2), ("global", None)):
                starts = bounds[f"{kind}_variable_window_token_starts"][rows,
                                                                        None]
                expected = gemma3.get_context_mask(image_token_mask[rows],
                                                   window)
                torch.testing.assert_close((keys >= starts) & (keys <= ends),
                                           expected)
            offset += length

    def single_image_mask_test_helper(
            self, effective_sliding_window: int) -> torch.Tensor:
        config_dict = deepcopy(GEMMA3_1B_CONFIG)
        gemma3_config = Gemma3TextConfig.from_dict(config_dict)
        device = torch.device('cuda')
        model_config = ModelConfig(pretrained_config=gemma3_config,
                                   attn_backend="FLASHINFER")
        gemma3 = Gemma3ForCausalLM(model_config).to(device)

        image_token_mask = torch.tensor(
            [False, False, True, True, True, True, False, False], device=device)
        return gemma3.get_context_mask(
            image_token_mask=image_token_mask,
            effective_sliding_window=effective_sliding_window)

    @parameterized.expand([
        "global",
        "sliding_window_larger_than_seq",
        "sliding_window_equal_to_seq",
    ], lambda testcase_func, param_num, param:
                          f"{testcase_func.__name__}[{param.args[0]}]")
    def test_gemma3_global_context_mask_single_image(self,
                                                     test_name: str) -> None:
        device = torch.device('cuda')
        effecive_sliding_window_map = {
            # For global mask, don't mention sliding window size.
            "global": None,
            # For a sliding window larger than sequence length, the local mask is the same as the global mask.
            "sliding_window_larger_than_seq": 10,
            # For a sliding window same as sequence length, the local mask is the same as the global mask.
            "sliding_window_equal_to_seq": 8,
        }
        effective_sliding_window = effecive_sliding_window_map[test_name]
        attention_mask = self.single_image_mask_test_helper(
            effective_sliding_window=effective_sliding_window)
        # Text tokens attend to each other in causal fashion. Image tokens attend in causal fashion
        # as well as to all other image tokens.
        expected_attention_mask = torch.tensor(
            [[1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0],
             [1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0],
             [1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0],
             [1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1]],
            device=device).bool()
        torch.testing.assert_close(attention_mask, expected_attention_mask)

    def test_gemma3_local_context_mask_single_image(self) -> None:
        device = torch.device('cuda')
        attention_mask = self.single_image_mask_test_helper(
            effective_sliding_window=2)
        expected_attention_mask = torch.tensor(
            [[1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0],
             [0, 1, 1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1, 0, 0],
             [0, 0, 1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1, 0, 0],
             [0, 0, 0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 0, 0, 1, 1]],
            device=device).bool()
        torch.testing.assert_close(attention_mask, expected_attention_mask)

    def multi_image_mask_test_helper(
            self, effective_sliding_window: int) -> torch.Tensor:
        config_dict = deepcopy(GEMMA3_1B_CONFIG)
        gemma3_config = Gemma3TextConfig.from_dict(config_dict)
        device = torch.device('cuda')
        model_config = ModelConfig(pretrained_config=gemma3_config,
                                   attn_backend="FLASHINFER")
        gemma3 = Gemma3ForCausalLM(model_config).to(device)

        # 4 images with 4, 3, 2, 2 tokens respectively.
        image_token_mask = torch.tensor(
            [
                # text blob.
                False,
                False,
                # image1 blob.
                True,
                True,
                True,
                True,
                # text blob.
                False,
                False,
                # image2 blob.
                True,
                True,
                True,
                # text blob.
                False,
                False,
                # image3 blob.
                True,
                True,
                # text blob.
                False,
                False,
                # image4 blob.
                True,
                True,
                # text blob.
                False,
            ],
            device=device)
        return gemma3.get_context_mask(
            image_token_mask=image_token_mask,
            effective_sliding_window=effective_sliding_window)

    @parameterized.expand([
        "global",
        "sliding_window_larger_than_seq",
        "sliding_window_equal_to_seq",
    ], lambda testcase_func, param_num, param:
                          f"{testcase_func.__name__}[{param.args[0]}]")
    def test_gemma3_global_context_mask_multi_image(self,
                                                    test_name: str) -> None:
        device = torch.device('cuda')
        effecive_sliding_window_map = {
            # Don't mention sliding window size for global mask.
            "global": None,
            # For a sliding window larger than sequence length, the local mask is the same as the global mask.
            "sliding_window_larger_than_seq": 25,
            # For a sliding window same as sequence length, the local mask is the same as the global mask.
            "sliding_window_equal_to_seq": 20,
        }
        effective_sliding_window = effecive_sliding_window_map[test_name]

        # Text tokens attend to each other in causal fashion. Image tokens attend in causal fashion
        # as well as to all other image tokens.
        expected_attention_mask = torch.tensor(
            [
                # text blob.
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                # image1 blob.
                [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                # text blob.
                [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                # image2 blob.
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                # text blob.
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
                # image3 blob.
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
                # text blob.
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
                # image4 blob.
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                # text blob.
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            ],
            device=device).bool()
        attention_mask = self.multi_image_mask_test_helper(
            effective_sliding_window=effective_sliding_window)
        torch.testing.assert_close(attention_mask, expected_attention_mask)

    def test_gemma3_local_context_mask_multi_image(self) -> None:
        device = torch.device('cuda')
        attention_mask = self.multi_image_mask_test_helper(
            effective_sliding_window=3)

        # Text tokens attend to each other in causal fashion. Image tokens attend in causal fashion
        # as well as to all other image tokens.
        expected_attention_mask = torch.tensor(
            [
                # text blob.
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                # image1 blob.
                [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                # text blob.
                [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                # image2 blob.
                [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                # text blob.
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
                # image3 blob.
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
                # text blob.
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0],
                # image4 blob.
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
                # text blob.
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
            ],
            device=device).bool()
        torch.testing.assert_close(attention_mask, expected_attention_mask)

    @staticmethod
    def _init_gemma3_vlm_weights(vlm: Gemma3VLM) -> None:
        with torch.no_grad():
            for name, param in vlm.named_parameters():
                if not param.is_floating_point():
                    continue
                if "norm" in name and name.endswith(".weight"):
                    param.fill_(1.0)
                elif name.endswith(".bias"):
                    param.zero_()
                else:
                    torch.nn.init.normal_(param, mean=0.0, std=0.02)

    def _run_gemma3_vlm_steps(self, vlm: Gemma3VLM, backend: str,
                              gemma3_config: Gemma3Config,
                              pixel_values: torch.Tensor):
        device = torch.device("cuda")
        text_config = gemma3_config.text_config
        dtype = gemma3_config.torch_dtype
        metadata_cls = get_attention_backend(backend).Metadata
        tokens_per_block = 128
        num_blocks = 8
        kv_cache_manager = self.get_kv_cache_manager(
            dtype=dtype,
            config=text_config,
            tokens_per_block=tokens_per_block,
            max_seq_len=num_blocks * tokens_per_block,
            batch_size=3,
            num_blocks=num_blocks)
        try:
            text_ids = torch.tensor([10, 20, 30, 40],
                                    dtype=torch.int32,
                                    device=device)
            img_tok = gemma3_config.image_token_index
            mm_ids = torch.tensor(
                [10, 20, img_tok, img_tok, img_tok, img_tok, 30, 40],
                dtype=torch.int32,
                device=device)
            kv_cache_manager.add_dummy_requests(
                [1, 2, 3],
                [text_ids.numel() + 1,
                 mm_ids.numel() + 1,
                 mm_ids.numel()])

            # 1. Text-only context forward (engine warmup path).
            text_meta = metadata_cls(
                seq_lens=torch.tensor([text_ids.numel()], dtype=torch.int),
                num_contexts=1,
                kv_cache_params=KVCacheParams(use_cache=True,
                                              num_cached_tokens_per_seq=[0]),
                kv_cache_manager=kv_cache_manager,
                request_ids=[1],
                prompt_lens=[text_ids.numel()],
                max_num_requests=3,
                max_num_tokens=128,
            )
            text_pos = torch.arange(text_ids.numel(),
                                    dtype=torch.int32,
                                    device=device).unsqueeze(0)
            with torch.inference_mode():
                text_meta.prepare()
                text_logits = vlm.forward(attn_metadata=text_meta,
                                          input_ids=text_ids,
                                          position_ids=text_pos)

            # 2. Image+text context forward (custom bidirectional mask path).
            mm_meta = metadata_cls(
                seq_lens=torch.tensor([mm_ids.numel()], dtype=torch.int),
                num_contexts=1,
                kv_cache_params=KVCacheParams(use_cache=True,
                                              num_cached_tokens_per_seq=[0]),
                kv_cache_manager=kv_cache_manager,
                request_ids=[2],
                prompt_lens=[mm_ids.numel()],
                max_num_requests=3,
                max_num_tokens=128,
            )
            mm_pos = torch.arange(mm_ids.numel(),
                                  dtype=torch.int32,
                                  device=device).unsqueeze(0)
            mm_params = [
                MultimodalParams(
                    multimodal_data={"image": {
                        "pixel_values": pixel_values
                    }})
            ]
            with torch.inference_mode():
                mm_meta.prepare()
                mm_ctx_logits = vlm.forward(attn_metadata=mm_meta,
                                            input_ids=mm_ids,
                                            position_ids=mm_pos,
                                            return_context_logits=True,
                                            multimodal_params=mm_params)

                # 3. Generation decode step after image prefill.
                gen_ids = torch.tensor([50], dtype=torch.int32, device=device)
                gen_meta = metadata_cls(
                    seq_lens=torch.tensor([1], dtype=torch.int),
                    num_contexts=0,
                    kv_cache_params=KVCacheParams(
                        use_cache=True,
                        num_cached_tokens_per_seq=[mm_ids.numel()]),
                    kv_cache_manager=kv_cache_manager,
                    request_ids=[2],
                    prompt_lens=[mm_ids.numel()],
                    max_num_requests=3,
                    max_num_tokens=128,
                )
                gen_pos = torch.tensor([[mm_ids.numel()]],
                                       dtype=torch.int32,
                                       device=device)
                gen_meta.prepare()
                gen_logits = vlm.forward(attn_metadata=gen_meta,
                                         input_ids=gen_ids,
                                         position_ids=gen_pos)

                # 4. Mixed batch: image context (req 3) + decode row (req 1).
                mixed_ids = torch.cat([
                    mm_ids,
                    torch.tensor([50], dtype=torch.int32, device=device),
                ])
                mixed_pos = torch.cat([
                    torch.arange(mm_ids.numel(),
                                 dtype=torch.int32,
                                 device=device),
                    torch.tensor([text_ids.numel()],
                                 dtype=torch.int32,
                                 device=device),
                ]).unsqueeze(0)
                mixed_meta = metadata_cls(
                    seq_lens=torch.tensor([mm_ids.numel(), 1], dtype=torch.int),
                    num_contexts=1,
                    kv_cache_params=KVCacheParams(
                        use_cache=True,
                        num_cached_tokens_per_seq=[0, text_ids.numel()]),
                    kv_cache_manager=kv_cache_manager,
                    request_ids=[3, 1],
                    prompt_lens=[mm_ids.numel(),
                                 text_ids.numel()],
                    max_num_requests=3,
                    max_num_tokens=128,
                )
                mixed_meta.prepare()
                mixed_dense_logits = vlm.forward(attn_metadata=mixed_meta,
                                                 input_ids=mixed_ids,
                                                 position_ids=mixed_pos,
                                                 return_context_logits=True,
                                                 multimodal_params=mm_params)

                # 5. Mixed batch via compact variable-window bounds (no dense mask).
                with patch(
                        "tensorrt_llm._torch.models.modeling_gemma3._MIN_COMPACT_IMAGE_MASK_EFFECTIVE_TOKENS",
                        1), patch.object(
                            vlm.llm,
                            "get_attention_mask",
                            side_effect=AssertionError("Dense mask allocated")):
                    mixed_compact_logits = vlm.forward(
                        attn_metadata=mixed_meta,
                        input_ids=mixed_ids,
                        position_ids=mixed_pos,
                        return_context_logits=True,
                        multimodal_params=mm_params)
            return (text_logits, mm_ctx_logits, gen_logits, mixed_dense_logits,
                    mixed_compact_logits)
        finally:
            kv_cache_manager.shutdown()

    def test_gemma3_vlm_attention_backend_and_parity(self) -> None:
        config_fi = Gemma3Config.from_dict(deepcopy(GEMMA3_VLM_TINY_CONFIG))
        config_trt = Gemma3Config.from_dict(deepcopy(GEMMA3_VLM_TINY_CONFIG))
        dtype = config_fi.torch_dtype
        device = torch.device("cuda")

        with torch.random.fork_rng(devices=[device]):
            torch.default_generator.manual_seed(0)
            torch.cuda.manual_seed(0)
            # Use the documented lowercase spelling for FlashInfer to verify
            # canonical uppercase backend propagation to the text sub-config.
            vlm_fi = Gemma3VLM(
                ModelConfig(
                    pretrained_config=config_fi,
                    attn_backend="flashinfer")).to(dtype).to(device).eval()
            self._init_gemma3_vlm_weights(vlm_fi)
            vlm_fi.siglip_tower.setup_attn_metadata(max_num_tokens=32)

            vlm_trt = Gemma3VLM(
                ModelConfig(pretrained_config=config_trt,
                            attn_backend="TRTLLM")).to(dtype).to(device).eval()
            vlm_trt.siglip_tower.setup_attn_metadata(max_num_tokens=32)
            vlm_trt.load_state_dict(vlm_fi.state_dict())

            vision_cfg = config_fi.vision_config
            pixel_values = torch.randn(1,
                                       3,
                                       vision_cfg.image_size,
                                       vision_cfg.image_size,
                                       dtype=dtype,
                                       device=device)

        self.assertEqual(vlm_fi.llm.model_config.attn_backend, "FLASHINFER")
        self.assertEqual(vlm_fi.siglip_tower.model_config.attn_backend,
                         "TRTLLM")

        text_fi, mm_fi, gen_fi, mixed_dense_fi, mixed_compact_fi = (
            self._run_gemma3_vlm_steps(vlm_fi, "FLASHINFER", config_fi,
                                       pixel_values))
        text_trt, mm_trt, gen_trt, mixed_dense_trt, mixed_compact_trt = (
            self._run_gemma3_vlm_steps(vlm_trt, "TRTLLM", config_trt,
                                       pixel_values))

        self.assertEqual(vlm_trt.llm.model_config.attn_backend, "TRTLLM")
        self.assertEqual(vlm_trt.siglip_tower.model_config.attn_backend,
                         "TRTLLM")

        vocab_size = config_fi.text_config.vocab_size
        for text_out, mm_out, gen_out, mixed_d, mixed_c in (
            (text_fi, mm_fi, gen_fi, mixed_dense_fi, mixed_compact_fi),
            (text_trt, mm_trt, gen_trt, mixed_dense_trt, mixed_compact_trt),
        ):
            self.assertEqual(text_out.shape, (1, vocab_size))
            self.assertEqual(mm_out.shape, (8, vocab_size))
            self.assertEqual(gen_out.shape, (1, vocab_size))
            self.assertEqual(mixed_d.shape, (9, vocab_size))
            self.assertEqual(mixed_c.shape, (9, vocab_size))
            self.assertTrue(torch.isfinite(text_out).all())
            self.assertTrue(torch.isfinite(mm_out).all())
            self.assertTrue(torch.isfinite(gen_out).all())
            self.assertTrue(torch.isfinite(mixed_d).all())
            self.assertTrue(torch.isfinite(mixed_c).all())

        for actual, ref in (
            (text_trt, text_fi),
            (mm_trt, mm_fi),
            (gen_trt, gen_fi),
            (mixed_dense_trt, mixed_dense_fi),
            (mixed_compact_trt, mixed_compact_fi),
            (mixed_compact_trt, mixed_dense_trt),
        ):
            self._assert_most_elems_close(actual_value=actual.float(),
                                          ref_value=ref.float(),
                                          atol=0.4,
                                          rtol=0.4,
                                          max_failed_fraction=0.001)


@pytest.mark.cpu_only
def test_gemma3_vlm_rejects_unsupported_attn_backend() -> None:
    gemma3_config = Gemma3Config.from_dict(deepcopy(GEMMA3_VLM_TINY_CONFIG))
    model_config = ModelConfig(pretrained_config=gemma3_config,
                               attn_backend="VANILLA")
    with pytest.raises(ValueError, match=r"TRTLLM.*FLASHINFER"):
        Gemma3VLM(model_config)


@pytest.mark.cpu_only
def test_gemma3_vlm_rejects_nvfp4_kv_cache_on_trtllm() -> None:
    gemma3_config = Gemma3Config.from_dict(deepcopy(GEMMA3_VLM_TINY_CONFIG))
    model_config = ModelConfig(
        pretrained_config=gemma3_config,
        attn_backend="TRTLLM",
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4),
    )
    with pytest.raises(ValueError, match=r"FP8 or unquantized KV cache"):
        Gemma3VLM(model_config)


@pytest.mark.cpu_only
def test_gemma3_vlm_rejects_swa_scratch_reuse() -> None:
    for use_v2 in (True, "auto"):
        args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config={
                "enable_swa_scratch_reuse": True,
                "enable_block_reuse": False,
                "use_kv_cache_manager_v2": use_v2,
            },
        )
        with pytest.raises(ValueError, match="enable_swa_scratch_reuse"):
            Gemma3VLM.get_model_defaults(args)

    for runtime in ("auto", "PYTHON"):
        args = TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config={
                "enable_swa_scratch_reuse": True,
                "enable_block_reuse": False,
                "use_kv_cache_manager_v2": "auto",
            },
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL",
                transceiver_runtime=runtime,
            ),
        )
        with pytest.raises(ValueError, match="enable_swa_scratch_reuse"):
            Gemma3VLM.get_model_defaults(args)

    allowed_cases = [
        TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config={
                "enable_swa_scratch_reuse": False,
                "enable_block_reuse": False,
            },
        ),
        TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config={
                "enable_swa_scratch_reuse": True,
                "enable_block_reuse": False,
                "use_kv_cache_manager_v2": False,
            },
        ),
        TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config={
                "enable_swa_scratch_reuse": True,
                "enable_block_reuse": False,
                "use_kv_cache_manager_v2": True,
            },
            sleep_config=SleepConfig(),
        ),
        TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config={
                "enable_swa_scratch_reuse": True,
                "enable_block_reuse": False,
                "use_kv_cache_manager_v2": "auto",
            },
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL",
                transceiver_runtime="CPP",
            ),
        ),
        TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config={
                "enable_swa_scratch_reuse": True,
                "enable_block_reuse": False,
                "use_kv_cache_manager_v2": "auto",
            },
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL",
                transceiver_runtime=None,
            ),
        ),
        TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config={
                "enable_swa_scratch_reuse": True,
                "enable_block_reuse": False,
                "use_kv_cache_manager_v2": "auto",
            },
            cache_transceiver_config=CacheTransceiverConfig(
                backend="UCX",
                transceiver_runtime="auto",
            ),
        ),
    ]
    for args in allowed_cases:
        assert Gemma3VLM.get_model_defaults(args) == {
            "kv_cache_config": {
                "enable_block_reuse": False
            }
        }


@pytest.mark.cpu_only
def test_gemma3_vlm_model_defaults_block_reuse(tmp_path) -> None:
    default_args = TorchLlmArgs(model="/tmp/dummy_model")
    assert default_args.kv_cache_config.enable_block_reuse is True
    apply_model_defaults_to_llm_args(default_args,
                                     Gemma3VLM.get_model_defaults(default_args))
    assert default_args.kv_cache_config.enable_block_reuse is False

    override_args = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config={"enable_block_reuse": True},
    )
    apply_model_defaults_to_llm_args(
        override_args, Gemma3VLM.get_model_defaults(override_args))
    assert override_args.kv_cache_config.enable_block_reuse is True

    exempt_cases = [
        TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config={
                "block_reuse_config": {
                    "swa_endpoint_rewind_tokens": 16,
                    "policy": "all_reusable",
                },
            },
        ),
        TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config={
                "block_reuse_config": {
                    "enable_branch_snapshot": True,
                },
            },
        ),
        TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_connector_config=KvCacheConnectorConfig(
                connector_module="dummy_mod",
                connector_scheduler_class="DummySched",
                connector_worker_class="DummyWorker",
            ),
        ),
        TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config={
                "use_kv_cache_manager_v2": True,
                "disk_cache_path": str(tmp_path),
                "disk_cache_size": 64 * 1024 * 1024,
                "disk_io_threads": 1,
                "disk_write_through": True,
            },
        ),
        TorchLlmArgs(
            model="/tmp/dummy_model",
            kv_cache_config={
                "use_kv_cache_manager_v2": True,
                "disk_cache_path": str(tmp_path),
                "disk_cache_size": 64 * 1024 * 1024,
                "disk_keep_copy_after_restore": True,
            },
        ),
    ]
    for exempt_args in exempt_cases:
        defaults = Gemma3VLM.get_model_defaults(exempt_args)
        assert defaults == {}
        apply_model_defaults_to_llm_args(exempt_args, defaults)
        assert exempt_args.kv_cache_config.enable_block_reuse is True

    # Explicit user enable_block_reuse=False must remain honored even with disk options.
    explicit_false_disk = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config={
            "use_kv_cache_manager_v2": True,
            "enable_block_reuse": False,
            "disk_cache_path": str(tmp_path),
            "disk_cache_size": 64 * 1024 * 1024,
            "disk_io_threads": 1,
            "disk_write_through": True,
        },
    )
    apply_model_defaults_to_llm_args(
        explicit_false_disk, Gemma3VLM.get_model_defaults(explicit_false_disk))
    assert explicit_false_disk.kv_cache_config.enable_block_reuse is False


@pytest.mark.cpu_only
def test_eval_and_quickstart_preserve_block_reuse_defaults(tmp_path) -> None:
    import importlib.util
    import pickle
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from click.testing import CliRunner

    from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
    from tensorrt_llm.commands import eval as eval_cmd
    from tensorrt_llm.usage import config as _telemetry_config

    class _StopAtLlm(Exception):

        def __init__(self, kwargs: dict):
            self.kwargs = kwargs

    def _capture_eval(cli_args: list[str]) -> dict:
        captured: dict = {}

        def _fake_llm(**kwargs):
            captured.update(kwargs)
            raise _StopAtLlm(kwargs)

        runner = CliRunner()
        with patch.object(eval_cmd,
                          "profiler"), patch.object(eval_cmd,
                                                    "PyTorchLLM",
                                                    side_effect=_fake_llm):
            result = runner.invoke(eval_cmd.main, cli_args)
        assert isinstance(
            result.exception,
            _StopAtLlm), (f"Unexpected CLI result: exit={result.exit_code}, "
                          f"exc={result.exception!r}, out={result.output!r}")
        return captured

    def _run_loader(pretrained_cfg, llm_args: TorchLlmArgs) -> TorchLlmArgs:
        model_cfg = ModelConfig(pretrained_config=pretrained_cfg)
        fake_loader = SimpleNamespace(
            load_config=lambda *args, **kwargs: model_cfg)
        resolved, _ = ModelLoader.load_config_with_defaults(
            str(tmp_path), llm_args, fake_loader)
        return resolved

    gemma_cfg = Gemma3Config()
    gemma_cfg.architectures = ["Gemma3ForConditionalGeneration"]
    qwen_next_cfg = SimpleNamespace(model_type="qwen3_next",
                                    architectures=["Qwen3NextForCausalLM"])
    qwen35_dense_vl_cfg = SimpleNamespace(
        model_type="qwen3_5",
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config=SimpleNamespace(model_type="qwen3_5_text",
                                    architectures=["Qwen3_5ForCausalLM"]),
    )
    qwen35_moe_vl_cfg = SimpleNamespace(
        model_type="qwen3_5_moe",
        architectures=["Qwen3_5MoeForConditionalGeneration"],
        text_config=SimpleNamespace(model_type="qwen3_5_moe_text",
                                    architectures=["Qwen3_5MoeForCausalLM"]),
    )
    ds_v41_cfg = SimpleNamespace(model_type="deepseek_v3",
                                 architectures=["DeepseekV41ForCausalLM"])

    # 1. trtllm-eval with omitted --disable_kv_cache_reuse lets Gemma3VLM apply
    #    enable_block_reuse=False (including after pickle round-trip to workers),
    #    while explicit YAML enable_block_reuse: true wins and CLI
    #    --disable_kv_cache_reuse overrides conflicting YAML.
    eval_default_args = TorchLlmArgs(
        **_capture_eval(["--model", "/tmp/dummy_model", "gsm8k"]))
    eval_default_unpickled = pickle.loads(pickle.dumps(eval_default_args))
    _run_loader(gemma_cfg, eval_default_unpickled)
    assert eval_default_unpickled.kv_cache_config.enable_block_reuse is False

    conflict_yaml = tmp_path / "enable_reuse.yaml"
    conflict_yaml.write_text("kv_cache_config:\n  enable_block_reuse: true\n",
                             encoding="utf-8")
    eval_yaml_true = TorchLlmArgs(**_capture_eval([
        "--model",
        "/tmp/dummy_model",
        "--extra_llm_api_options",
        str(conflict_yaml),
        "gsm8k",
    ]))
    _run_loader(gemma_cfg, eval_yaml_true)
    assert eval_yaml_true.kv_cache_config.enable_block_reuse is True

    eval_explicit_cli = TorchLlmArgs(**_capture_eval([
        "--model",
        "/tmp/dummy_model",
        "--disable_kv_cache_reuse",
        "--extra_llm_api_options",
        str(conflict_yaml),
        "gsm8k",
    ]))
    _run_loader(gemma_cfg, eval_explicit_cli)
    assert eval_explicit_cli.kv_cache_config.enable_block_reuse is False

    # 2. Quoted YAML values behave like their unquoted equivalents for Gemma3VLM,
    #    irrelevant Mamba snapshot intervals keep Gemma3VLM reuse off, and
    #    Gemma3-relevant reuse options (rewind, prefetch, retention policy)
    #    keep reuse on.
    gemma_quoted_false_yaml = tmp_path / "gemma_quoted_false.yaml"
    gemma_quoted_false_yaml.write_text(
        "kv_cache_config:\n"
        "  use_kv_cache_manager_v2: true\n"
        "  block_reuse_config:\n"
        '    enable_branch_snapshot: "false"\n',
        encoding="utf-8",
    )
    gemma_quoted_false = TorchLlmArgs(**_capture_eval([
        "--model",
        "/tmp/dummy_model",
        "--extra_llm_api_options",
        str(gemma_quoted_false_yaml),
        "gsm8k",
    ]))
    _run_loader(gemma_cfg, gemma_quoted_false)
    assert gemma_quoted_false.kv_cache_config.enable_block_reuse is False

    gemma_quoted_rewind_yaml = tmp_path / "gemma_quoted_rewind.yaml"
    gemma_quoted_rewind_yaml.write_text(
        "kv_cache_config:\n"
        "  use_kv_cache_manager_v2: true\n"
        "  block_reuse_config:\n"
        "    policy: all_reusable\n"
        '    swa_endpoint_rewind_tokens: "16"\n',
        encoding="utf-8",
    )
    gemma_quoted_rewind = TorchLlmArgs(**_capture_eval([
        "--model",
        "/tmp/dummy_model",
        "--extra_llm_api_options",
        str(gemma_quoted_rewind_yaml),
        "gsm8k",
    ]))
    _run_loader(gemma_cfg, gemma_quoted_rewind)
    assert gemma_quoted_rewind.kv_cache_config.enable_block_reuse is True

    gemma_mamba_interval_yaml = tmp_path / "gemma_mamba_interval.yaml"
    gemma_mamba_interval_yaml.write_text(
        "kv_cache_config:\n"
        "  use_kv_cache_manager_v2: true\n"
        "  mamba_state_config:\n"
        "    periodic_snapshot_interval: 128\n",
        encoding="utf-8",
    )
    gemma_mamba_interval = TorchLlmArgs(**_capture_eval([
        "--model",
        "/tmp/dummy_model",
        "--extra_llm_api_options",
        str(gemma_mamba_interval_yaml),
        "gsm8k",
    ]))
    _run_loader(gemma_cfg, gemma_mamba_interval)
    assert gemma_mamba_interval.kv_cache_config.enable_block_reuse is False

    # 3. Non-Gemma models in trtllm-eval keep identical behavior to main:
    #    Qwen3Next (branch, periodic, quoted periodic, fixed offsets, inactive
    #    cp_size=1 HELIX) AND composite Qwen3.5 dense & MoE VLMs preserve
    #    enable_block_reuse=True, while explicit False (YAML or CLI) still wins.
    qwen_snapshot_yamls = {
        "branch": ("kv_cache_config:\n"
                   "  use_kv_cache_manager_v2: true\n"
                   "  mamba_state_config:\n"
                   "    periodic_snapshot_interval: 128\n"
                   "  block_reuse_config:\n"
                   "    enable_branch_snapshot: true\n"),
        "periodic": ("kv_cache_config:\n"
                     "  use_kv_cache_manager_v2: true\n"
                     "  mamba_state_config:\n"
                     "    periodic_snapshot_interval: 128\n"),
        "quoted_periodic": ("kv_cache_config:\n"
                            "  use_kv_cache_manager_v2: true\n"
                            "  mamba_state_config:\n"
                            '    periodic_snapshot_interval: "128"\n'),
        "from_start": ("kv_cache_config:\n"
                       "  use_kv_cache_manager_v2: true\n"
                       "  mamba_state_config:\n"
                       "    additional_snapshot_offsets_from_start: [128]\n"),
        "from_end": ("kv_cache_config:\n"
                     "  use_kv_cache_manager_v2: true\n"
                     "  mamba_state_config:\n"
                     "    additional_snapshot_offsets_from_end: [0]\n"),
        "inactive_helix_cp1": ("context_parallel_size: 1\n"
                               "cp_config:\n"
                               "  cp_type: HELIX\n"
                               "kv_cache_config:\n"
                               "  use_kv_cache_manager_v2: true\n"
                               "  mamba_state_config:\n"
                               "    periodic_snapshot_interval: 128\n"),
    }
    for name, body in qwen_snapshot_yamls.items():
        yfile = tmp_path / f"qwen3_next_{name}.yaml"
        yfile.write_text(body, encoding="utf-8")
        eval_qwen_args = TorchLlmArgs(**_capture_eval([
            "--model",
            "/tmp/dummy_model",
            "--extra_llm_api_options",
            str(yfile),
            "gsm8k",
        ]))
        _run_loader(qwen_next_cfg, eval_qwen_args)
        assert eval_qwen_args.kv_cache_config.enable_block_reuse is True

    # Composite Qwen3.5 dense and MoE VLM checkpoints through ModelLoader.
    for vl_name, vl_cfg in (("dense", qwen35_dense_vl_cfg),
                            ("moe", qwen35_moe_vl_cfg)):
        eval_vl_args = TorchLlmArgs(**_capture_eval([
            "--model",
            "/tmp/dummy_model",
            "--extra_llm_api_options",
            str(tmp_path / "qwen3_next_periodic.yaml"),
            "gsm8k",
        ]))
        _run_loader(vl_cfg, eval_vl_args)
        assert eval_vl_args.kv_cache_config.enable_block_reuse is True, vl_name

    # Explicit YAML enable_block_reuse: false and CLI --disable_kv_cache_reuse
    # must still win over snapshot rules.
    explicit_false_yaml = tmp_path / "qwen3_next_explicit_false.yaml"
    explicit_false_yaml.write_text(
        "kv_cache_config:\n"
        "  use_kv_cache_manager_v2: true\n"
        "  enable_block_reuse: false\n"
        "  mamba_state_config:\n"
        "    periodic_snapshot_interval: 128\n",
        encoding="utf-8",
    )
    eval_yaml_false = TorchLlmArgs(**_capture_eval([
        "--model",
        "/tmp/dummy_model",
        "--extra_llm_api_options",
        str(explicit_false_yaml),
        "gsm8k",
    ]))
    _run_loader(qwen_next_cfg, eval_yaml_false)
    assert eval_yaml_false.kv_cache_config.enable_block_reuse is False

    eval_cli_false = TorchLlmArgs(**_capture_eval([
        "--model",
        "/tmp/dummy_model",
        "--disable_kv_cache_reuse",
        "--extra_llm_api_options",
        str(tmp_path / "qwen3_next_periodic.yaml"),
        "gsm8k",
    ]))
    _run_loader(qwen_next_cfg, eval_cli_false)
    assert eval_cli_false.kv_cache_config.enable_block_reuse is False

    # 4. DeepSeek-V4.1 replay-enabled defaults:
    #    - in trtllm-eval, disk_write_through, disk_keep_copy_after_restore,
    #      disk_prefetch_num_reqs=2, policy="per_request", and
    #      policy="per_conversation" (max_num_turns=4) all preserve reuse=True;
    #    - in direct Python API, telemetry_config.usage_context ("unknown" OR
    #      "cli_eval") NEVER alters KV-cache behavior (both resolve False).
    with patch(
            "tensorrt_llm._torch.models.modeling_deepseekv41."
            "decoder_bounded_replay_enabled",
            return_value=True):
        ds_eval_cases = {
            "disk_write_through": ("kv_cache_config:\n"
                                   "  use_kv_cache_manager_v2: true\n"
                                   f"  disk_cache_path: {tmp_path}\n"
                                   "  disk_cache_size: 67108864\n"
                                   "  disk_io_threads: 1\n"
                                   "  disk_write_through: true\n"),
            "disk_keep_copy_after_restore":
            ("kv_cache_config:\n"
             "  use_kv_cache_manager_v2: true\n"
             f"  disk_cache_path: {tmp_path}\n"
             "  disk_cache_size: 67108864\n"
             "  disk_io_threads: 1\n"
             "  disk_keep_copy_after_restore: true\n"),
            "disk_prefetch": ("kv_cache_config:\n"
                              "  use_kv_cache_manager_v2: true\n"
                              "  host_cache_size: 67108864\n"
                              f"  disk_cache_path: {tmp_path}\n"
                              "  disk_cache_size: 67108864\n"
                              "  disk_io_threads: 1\n"
                              "  disk_prefetch_num_reqs: 2\n"),
            "policy_per_request": ("kv_cache_config:\n"
                                   "  use_kv_cache_manager_v2: true\n"
                                   "  block_reuse_config:\n"
                                   "    policy: per_request\n"),
            "policy_per_conversation": ("kv_cache_config:\n"
                                        "  use_kv_cache_manager_v2: true\n"
                                        "  block_reuse_config:\n"
                                        "    policy: per_conversation\n"
                                        "    max_num_turns: 4\n"),
        }
        for name, body in ds_eval_cases.items():
            yfile = tmp_path / f"ds_v41_{name}.yaml"
            yfile.write_text(body, encoding="utf-8")
            eval_ds = TorchLlmArgs(**_capture_eval([
                "--model",
                "/tmp/dummy_model",
                "--extra_llm_api_options",
                str(yfile),
                "gsm8k",
            ]))
            _run_loader(ds_v41_cfg, eval_ds)
            assert eval_ds.kv_cache_config.enable_block_reuse is True, name

        for usage_ctx in (_telemetry_config.UsageContext.UNKNOWN,
                          _telemetry_config.UsageContext.CLI_EVAL):
            direct_ds = TorchLlmArgs(
                model="/tmp/dummy_model",
                telemetry_config=_telemetry_config.TelemetryConfig(
                    disabled=True, usage_context=usage_ctx),
                kv_cache_config={
                    "use_kv_cache_manager_v2": True,
                    "disk_cache_path": str(tmp_path),
                    "disk_cache_size": 64 * 1024 * 1024,
                    "disk_io_threads": 1,
                    "disk_write_through": True,
                },
            )
            _run_loader(ds_v41_cfg, direct_ds)
            assert direct_ds.kv_cache_config.enable_block_reuse is False

    # 5. Direct Python API with active Helix CP (cp_size=2, cp_type=HELIX) keeps
    #    enable_block_reuse=False regardless of telemetry usage_context.
    helix_defaults = {
        "kv_cache_config": {
            "enable_block_reuse": False,
            "tokens_per_block": 64,
        },
    }
    for usage_ctx in (_telemetry_config.UsageContext.UNKNOWN,
                      _telemetry_config.UsageContext.CLI_EVAL):
        direct_helix = TorchLlmArgs(
            model="/tmp/dummy_model",
            context_parallel_size=2,
            cp_config={"cp_type": "HELIX"},
            telemetry_config=_telemetry_config.TelemetryConfig(
                disabled=True, usage_context=usage_ctx),
            kv_cache_config={
                "use_kv_cache_manager_v2": True,
                "disk_cache_path": str(tmp_path),
                "disk_cache_size": 64 * 1024 * 1024,
                "disk_io_threads": 1,
                "disk_write_through": True,
                "mamba_state_config": {
                    "periodic_snapshot_interval": 128,
                },
            },
        )
        apply_model_defaults_to_llm_args(direct_helix, helix_defaults)
        assert direct_helix.kv_cache_config.enable_block_reuse is False

    # 6. Gemma3VLM direct API honors active V2 disk_prefetch_num_reqs (usable
    #    host destination + colder disk/remote source) and V2 non-default
    #    block_reuse_config.policy, while keeping reuse off when prefetch or
    #    retention policy cannot operate (V1, GPU-only V2, host-only V2,
    #    disk-only V2 with host_cache_size=0, donor-only remote V2, or V1 with
    #    per_request / per_conversation policy).
    for extra_kv in (
        {
            "use_kv_cache_manager_v2": True,
            "host_cache_size": 64 * 1024 * 1024,
            "disk_cache_path": str(tmp_path),
            "disk_cache_size": 64 * 1024 * 1024,
            "disk_io_threads": 1,
            "disk_prefetch_num_reqs": 2,
        },
        {
            "use_kv_cache_manager_v2": True,
            "disk_cache_path": str(tmp_path),
            "disk_cache_size": 64 * 1024 * 1024,
            "disk_io_threads": 1,
            "disk_prefetch_num_reqs": 2,
        },
        {
            "use_kv_cache_manager_v2": True,
            "host_cache_size": -1,
            "disk_cache_path": str(tmp_path),
            "disk_cache_size": 64 * 1024 * 1024,
            "disk_io_threads": 1,
            "disk_prefetch_num_reqs": 2,
        },
        {
            "use_kv_cache_manager_v2": True,
            "host_cache_size": 0,
            "disk_cache_path": str(tmp_path),
            "disk_cache_size": 64 * 1024 * 1024,
            "disk_keep_copy_after_restore": True,
            "disk_protected_copy_fraction": 0.0,
        },
        {
            "use_kv_cache_manager_v2": True,
            "host_cache_size": 64 * 1024 * 1024,
            "disk_cache_path": str(tmp_path),
            "disk_cache_size": 64 * 1024 * 1024,
            "disk_io_threads": 1,
            "disk_prefetch_num_reqs": 2,
            "disk_protected_copy_fraction": 0.0,
        },
        {
            "use_kv_cache_manager_v2": True,
            "remote_cache_config": {
                "directory": str(tmp_path),
                "level": {
                    "size": 64 * 1024 * 1024,
                },
            },
            "disk_prefetch_num_reqs": 2,
        },
        {
            "use_kv_cache_manager_v2": True,
            "block_reuse_config": {
                "policy": "per_request",
            },
        },
        {
            "use_kv_cache_manager_v2": True,
            "block_reuse_config": {
                "policy": "per_conversation",
                "max_num_turns": 4,
            },
        },
    ):
        gemma_exempt = TorchLlmArgs(model="/tmp/dummy_model",
                                    kv_cache_config=extra_kv)
        _run_loader(gemma_cfg, gemma_exempt)
        assert gemma_exempt.kv_cache_config.enable_block_reuse is True

    for inactive_kv in (
        {
            "use_kv_cache_manager_v2": False,
            "disk_prefetch_num_reqs": 2,
        },
        {
            "use_kv_cache_manager_v2": True,
            "disk_prefetch_num_reqs": 2,
        },
        {
            "use_kv_cache_manager_v2": True,
            "host_cache_size": 64 * 1024 * 1024,
            "disk_prefetch_num_reqs": 2,
        },
        {
            "use_kv_cache_manager_v2": True,
            "host_cache_size": 0,
            "disk_cache_path": str(tmp_path),
            "disk_cache_size": 64 * 1024 * 1024,
            "disk_prefetch_num_reqs": 2,
        },
        {
            "use_kv_cache_manager_v2": True,
            "host_cache_size": 0,
            "disk_cache_path": str(tmp_path),
            "disk_cache_size": 64 * 1024 * 1024,
            "disk_io_threads": 1,
            "disk_write_through": True,
        },
        {
            "use_kv_cache_manager_v2": True,
            "host_cache_size": 64 * 1024 * 1024,
            "disk_cache_path": str(tmp_path),
            "disk_cache_size": 64 * 1024 * 1024,
            "disk_io_threads": 1,
            "disk_write_through": True,
            "disk_protected_copy_fraction": 0.0,
        },
        {
            "use_kv_cache_manager_v2": True,
            "remote_cache_config": {
                "directory": str(tmp_path),
                "donor": {
                    "size": 1024**3,
                },
            },
            "disk_prefetch_num_reqs": 2,
        },
        {
            "use_kv_cache_manager_v2": False,
            "block_reuse_config": {
                "policy": "per_request",
            },
        },
        {
            "use_kv_cache_manager_v2": False,
            "block_reuse_config": {
                "policy": "per_conversation",
                "max_num_turns": 4,
            },
        },
    ):
        gemma_inactive = TorchLlmArgs(model="/tmp/dummy_model",
                                      kv_cache_config=inactive_kv)
        _run_loader(gemma_cfg, gemma_inactive)
        assert gemma_inactive.kv_cache_config.enable_block_reuse is False

    # 7. quickstart_advanced.setup_llm (used by quickstart_multimodal.py):
    #    omitted --disable_kv_cache_reuse lets Gemma3VLM disable reuse WITHOUT
    #    mutating a shared KvCacheConfig reused by a subsequent non-Gemma load,
    #    and model_copy(update={"enable_block_reuse": True}) clears the
    #    launcher-default tag so Gemma3VLM honors the explicit choice.
    qa_path = (Path(__file__).resolve().parents[4] / "examples" / "llm-api" /
               "quickstart_advanced.py")
    spec = importlib.util.spec_from_file_location("_quickstart_advanced_test",
                                                  qa_path)
    assert spec is not None and spec.loader is not None
    qa_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qa_mod)

    captured_qa: list[dict] = []

    def _fake_qa_llm(**kwargs):
        captured_qa.append(kwargs)
        return SimpleNamespace()

    with patch.object(qa_mod, "LLM", side_effect=_fake_qa_llm):
        with patch.object(sys, "argv", [
                "quickstart_advanced.py",
                "--model_dir",
                "/tmp/dummy_model",
        ]):
            qa_mod.setup_llm(qa_mod.parse_arguments())
        with patch.object(sys, "argv", [
                "quickstart_advanced.py",
                "--model_dir",
                "/tmp/dummy_model",
                "--disable_kv_cache_reuse",
        ]):
            qa_mod.setup_llm(qa_mod.parse_arguments())

    assert len(captured_qa) == 2
    shared_qa_kv = captured_qa[0]["kv_cache_config"]
    qa_gemma_args = TorchLlmArgs(model="/tmp/dummy_model",
                                 kv_cache_config=shared_qa_kv)
    _run_loader(gemma_cfg, qa_gemma_args)
    assert qa_gemma_args.kv_cache_config.enable_block_reuse is False
    # Shared KvCacheConfig must still retain its original explicit fields.
    assert "enable_block_reuse" in shared_qa_kv.model_fields_set

    # Reusing the exact same shared KvCacheConfig object for DeepSeek must still
    # resolve enable_block_reuse=True.
    with patch(
            "tensorrt_llm._torch.models.modeling_deepseekv41."
            "decoder_bounded_replay_enabled",
            return_value=True):
        qa_ds_args = TorchLlmArgs(model="/tmp/dummy_model",
                                  kv_cache_config=shared_qa_kv)
        _run_loader(ds_v41_cfg, qa_ds_args)
        assert qa_ds_args.kv_cache_config.enable_block_reuse is True

    # Explicit override on a copy of a launcher-tagged KvCacheConfig (via dict,
    # UserDict, MappingProxyType, or attribute assignment) must win over
    # Gemma3VLM's default.
    from collections import UserDict
    from types import MappingProxyType

    for update_map in (
        {
            "enable_block_reuse": True
        },
            UserDict({"enable_block_reuse": True}),
            MappingProxyType({"enable_block_reuse": True}),
    ):
        copied_explicit_true = shared_qa_kv.model_copy(update=update_map)
        qa_gemma_explicit = TorchLlmArgs(model="/tmp/dummy_model",
                                         kv_cache_config=copied_explicit_true)
        _run_loader(gemma_cfg, qa_gemma_explicit)
        assert qa_gemma_explicit.kv_cache_config.enable_block_reuse is True

    assigned_explicit_true = shared_qa_kv.model_copy()
    assigned_explicit_true.enable_block_reuse = True
    qa_gemma_assigned = TorchLlmArgs(model="/tmp/dummy_model",
                                     kv_cache_config=assigned_explicit_true)
    _run_loader(gemma_cfg, qa_gemma_assigned)
    assert qa_gemma_assigned.kv_cache_config.enable_block_reuse is True

    qa_explicit_kv = captured_qa[1]["kv_cache_config"]
    assert qa_explicit_kv.enable_block_reuse is False

    # 8. Production telemetry config capture requires exact KvCacheConfig type
    #    (not a subclass) and must capture kv_cache_config fields from both
    #    eval.main and quickstart_advanced.setup_llm without leaking the
    #    private launcher-default marker.
    import json

    from tensorrt_llm.usage.llmapi_config import collect_llm_api_config_payloads

    eval_telemetry_args = TorchLlmArgs(
        **_capture_eval(["--model", "/tmp/dummy_model", "gsm8k"]))
    qa_telemetry_args = TorchLlmArgs(model="/tmp/dummy_model",
                                     kv_cache_config=shared_qa_kv)
    qa_edited_args = TorchLlmArgs(model="/tmp/dummy_model",
                                  kv_cache_config=assigned_explicit_true)
    qa_disabled_args = TorchLlmArgs(model="/tmp/dummy_model",
                                    kv_cache_config=qa_explicit_kv)
    for label, telemetry_args, expected_reuse in (
        ("eval_omitted", eval_telemetry_args, True),
        ("quickstart_omitted", qa_telemetry_args, True),
        ("quickstart_edited", qa_edited_args, True),
        ("quickstart_disabled", qa_disabled_args, False),
    ):
        assert type(telemetry_args.kv_cache_config) is KvCacheConfig, label
        cfg_json, meta_json = collect_llm_api_config_payloads(telemetry_args)
        captured_cfg = json.loads(cfg_json)
        captured_meta = json.loads(meta_json)
        assert captured_meta["capture_succeeded"] is True, label
        assert captured_cfg[
            "kv_cache_config.enable_block_reuse"] is expected_reuse, label
        assert "kv_cache_config.free_gpu_memory_fraction" in captured_cfg, label
        assert "_enable_block_reuse_from_launcher_default" not in cfg_json, (
            label)
