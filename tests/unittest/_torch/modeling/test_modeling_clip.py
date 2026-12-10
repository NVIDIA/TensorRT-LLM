# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass

import torch
from parameterized import parameterized
# Import CLIP specific classes from HF
from transformers import CLIPVisionConfig
from transformers import CLIPVisionModel as HFCLIPVisionModel
from transformers import LlavaNextConfig

from tensorrt_llm._torch.model_config import ModelConfig
# Import TRT-LLM CLIP model
from tensorrt_llm._torch.models.modeling_clip import CLIPVisionModel
from tensorrt_llm._torch.models.modeling_llava_next import LlavaNextVisionModel
from tensorrt_llm.inputs.multimodal import MultimodalParams

# Default CLIP config from HF (https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/clip/configuration_clip.py#L144-L172)
CLIP_CONFIG = {
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "num_channels": 3,
    "image_size": 224,
    "patch_size": 32,
    "hidden_act": "quick_gelu",
    "layer_norm_eps": 1e-5,
    "attention_dropout": 0.0,
    "initializer_range": 0.02,
    "initializer_factor": 1.0,
}

ACCURACY_CONFIG = {
    torch.float16: (1e-2, 1e-2),
}

# Mirror the engine's ``encoder_max_num_tokens`` runtime budget. The encoder
# ``AttentionMetadata`` is sized once at load to this maximum; each forward
# re-preps it with the real per-image sequence lengths.
_ENCODER_TEST_MAX_NUM_TOKENS = 8192


@dataclass(repr=False)
class Scenario:
    backend: str
    num_images: int
    dtype: torch.dtype  # Add dtype to scenario

    def __repr__(self) -> str:
        return f"backend:{self.backend.lower()}_num_images:{self.num_images}_dtype:{self.dtype}"


class TestCLIPVisionModel(unittest.TestCase):

    def setUp(self):
        super().setUp()
        torch.random.manual_seed(720)

    @torch.inference_mode()
    def test_llava_next_skips_last_clip_layer(self):
        vision_config = CLIPVisionConfig(hidden_size=64,
                                         intermediate_size=128,
                                         num_attention_heads=1,
                                         num_hidden_layers=2,
                                         image_size=32,
                                         patch_size=16,
                                         dtype=torch.float16)
        config = LlavaNextConfig(vision_config=vision_config,
                                 text_config={"hidden_size": 64},
                                 image_grid_pinpoints=[[32, 32]],
                                 dtype=torch.float16)
        tower = LlavaNextVisionModel(
            ModelConfig(pretrained_config=config)).cuda().eval()
        clip = tower.vision_model
        clip.setup_attn_metadata(max_num_tokens=16)
        clip.load_weights(HFCLIPVisionModel(vision_config).state_dict())
        pixels = torch.randn(2, 3, 32, 32, dtype=torch.float16, device="cuda")
        attn_metadata = clip.prepare_attn_metadata(2)
        states = clip(pixels, attn_metadata=attn_metadata)
        self.assertEqual(len(states), vision_config.num_hidden_layers + 1)

        layers = list(clip.vision_model.encoder.layers)
        executed = []
        with ExitStack() as hooks:
            for layer in layers:
                hooks.enter_context(
                    layer.register_forward_hook(
                        lambda module, *_: executed.append(module)))
            for index, count in ((0, 0), (1, 1), (-1, len(layers))):
                with self.subTest(hidden_state_index=index):
                    executed.clear()
                    state, = clip(pixels,
                                  attn_metadata=attn_metadata,
                                  hidden_state_index=index)
                    torch.testing.assert_close(state,
                                               states[index],
                                               rtol=0,
                                               atol=0)
                    self.assertEqual(executed, layers[:count])
        for index in (3, -4):
            with self.subTest(
                    hidden_state_index=index), self.assertRaises(IndexError):
                clip(pixels,
                     attn_metadata=attn_metadata,
                     hidden_state_index=index)

        params = MultimodalParams(
            multimodal_data={
                "image": {
                    "pixel_values": pixels.unsqueeze(0),
                    "image_sizes": torch.tensor([[32, 32]]),
                }
            })
        selected = []
        last_layer = layers[-1]
        with last_layer.register_forward_hook(
                lambda *_: self.fail("LLaVA-NeXT executed the last CLIP layer")
        ), tower.mm_projector.register_forward_pre_hook(
                lambda _, args: selected.append(args[0])):
            tower([params])
        patches, = selected
        torch.testing.assert_close(patches, states[-2][:, 1:], rtol=0, atol=0)

    @parameterized.expand([
        Scenario(backend="VANILLA", num_images=2, dtype=torch.float16),
        Scenario(backend="TRTLLM", num_images=2, dtype=torch.float16),
        Scenario(backend="TRTLLM", num_images=21, dtype=torch.float16),
    ], lambda testcase_func, param_num, param:
                          f"{testcase_func.__name__}[{param.args[0]}]")
    def test_clip_vision_allclose_to_hf(self, scenario: Scenario):
        """Compare output to HF"""
        backend = scenario.backend
        num_images = scenario.num_images
        dtype = scenario.dtype
        device = torch.device('cuda')

        # Create configs
        config_dict = deepcopy(CLIP_CONFIG)
        hf_config = CLIPVisionConfig.from_dict(config_dict)

        # Prepare HF model
        hf_model = HFCLIPVisionModel(hf_config).to(dtype).to(device).eval()

        # Prepare tllm pytorch model
        model_config = ModelConfig(
            pretrained_config=hf_config,
            attn_backend=backend,
        )

        tllm_model = CLIPVisionModel(model_config).to(dtype).to(device)
        # Engine normally calls this after model load; standalone tests must do it themselves.
        tllm_model.setup_attn_metadata(
            max_num_tokens=_ENCODER_TEST_MAX_NUM_TOKENS)
        # Use the load_weights method we are testing
        tllm_model.load_weights(hf_model.state_dict())

        # Prepare inputs - create random pixel values for images
        batch_size = num_images
        pixel_values = torch.rand(batch_size,
                                  hf_config.num_channels,
                                  hf_config.image_size,
                                  hf_config.image_size,
                                  device=device,
                                  dtype=dtype)

        # Run HF inference
        with torch.inference_mode():
            hf_outputs = hf_model(
                pixel_values=pixel_values,
                output_attentions=False,
                output_hidden_states=True)  # Get hidden states for comparison

        # Run TRT-LLM inference
        attn_metadata = tllm_model.prepare_attn_metadata(batch_size)
        tllm_outputs = tllm_model(
            pixel_values=pixel_values,
            attn_metadata=attn_metadata,
        )

        # Compare outputs
        rtol, atol = ACCURACY_CONFIG[dtype]

        # Compare all hidden states
        self.assertEqual(len(tllm_outputs), len(hf_outputs.hidden_states))

        for i, (hf_hs, tllm_hs) in enumerate(
                zip(hf_outputs.hidden_states,
                    tllm_outputs)):  # Iterate through tllm_outputs directly
            self.assertEqual(hf_hs.shape, tllm_hs.shape,
                             f"Shape mismatch for hidden state {i}")
            torch.testing.assert_close(
                hf_hs.float(),
                tllm_hs.float(),
                rtol=rtol,
                atol=atol,
                msg=
                f"FAILED: TRT-LLM and HF hidden_states mismatch for {dtype} with {num_images} images at layer {i}"
            )
            print(
                f"PASSED: TRT-LLM and HF hidden_states match for {dtype} with {num_images} images at layer {i}"
            )


if __name__ == "__main__":
    unittest.main()
