# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Tests for Kimi K2.5 multimodal model (KimiK25ForConditionalGeneration).

TestKimiK25Structure — structural tests (no forward pass, no checkpoint needed):
  - Composite config parsing (text_config + vision_config)
  - VLM model creation (LLM backbone + vision encoder + projector)
  - Decorator stack (@register_auto_model, @register_input_processor, etc.)
  - Input processor token counting for images, multi-image, and video
  - Multi-image and video input processing through the full __call__ path

TestKimiK25AutoModelRegistration — model registry verification:
  - KimiK25ForConditionalGeneration is registered in MODEL_CLASS_MAPPING

TestKimiK25E2ESmoke — E2E smoke test (requires GPU + checkpoint):
  - Text, image, and video generation through the full multimodal pipeline
  - Uses the NVFP4 checkpoint with 4x GPU

The focused forward test retains production MLA dimensions but reduces the
vocabulary and layer count. It compares text and attached-embedding context
forwards without loading a checkpoint.
"""

import os
import sys
import tempfile
import unittest
from copy import deepcopy
from types import SimpleNamespace
from typing import Optional, Tuple
from unittest import mock

import numpy as np
import pytest
import torch
from _torch.modeling.test_modeling_multimodal import (
    check_multimodal_constructor_admission,
    tiny_text_config,
)
from transformers import AutoTokenizer, PretrainedConfig
from utils.llm_data import llm_models_root
from utils.util import skip_pre_blackwell_unittest

import tensorrt_llm
from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.base_weight_loader import ConsumableWeightsDict
from tensorrt_llm._torch.models.modeling_kimi_k25 import (
    KimiK25ForConditionalGeneration,
    KimiK25InputProcessor,
    KimiK25VisionModel,
    _frames_to_chunks,
)
from tensorrt_llm._torch.models.modeling_utils import MetaInitMode, get_registered_model_class
from tensorrt_llm._torch.modules.layer_norm import LayerNorm
from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm._torch.modules.mlp import MLP
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm._utils import torch_dtype_to_binding
from tensorrt_llm.inputs import create_input_processor
from tensorrt_llm.inputs.multimodal import MultimodalParams
from tensorrt_llm.llmapi.llm_args import KvCacheConfig

# ---------------------------------------------------------------------------
# Model path — needed for tokenizer / processor loading
# ---------------------------------------------------------------------------
_KIMI_K25_MODEL_DIR = str(os.path.join(llm_models_root(), "Kimi-K2.5-NVFP4"))

# ---------------------------------------------------------------------------
# Small composite config (matches real config.json structure)
# ---------------------------------------------------------------------------
KIMI_K25_SMALL_CONFIG = {
    "architectures": ["KimiK25ForConditionalGeneration"],
    "model_type": "kimi_k25",
    "torch_dtype": "bfloat16",
    "media_placeholder_token_id": 163605,
    "pad_token_id": 163839,
    "bos_token_id": 163584,
    "eos_token_id": 163585,
    "use_unified_vision_chunk": True,
    "video_placeholder": "<|kimi_k25_video_placeholder|>",
    "tie_word_embeddings": False,
    "text_config": {
        "architectures": ["DeepseekV3ForCausalLM"],
        "model_type": "deepseek_v3",
        "torch_dtype": "bfloat16",
        "hidden_size": 7168,
        "num_hidden_layers": 2,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "intermediate_size": 1024,
        "vocab_size": 163840,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "rope_theta": 10000.0,
        # MLA parameters (production dimensions required by kernel)
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        # MoE (minimal)
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 256,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        "topk_method": "noaux_tc",
        "scoring_func": "sigmoid",
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": True,
        "n_group": 1,
        "topk_group": 1,
        "num_nextn_predict_layers": 0,
        "tie_word_embeddings": False,
        "rope_scaling": None,
        "_name_or_path": _KIMI_K25_MODEL_DIR,
    },
    "vision_config": {
        "vt_hidden_size": 128,
        "vt_num_hidden_layers": 2,
        "vt_num_attention_heads": 4,
        "vt_intermediate_size": 512,
        "mm_hidden_size": 128,
        "text_hidden_size": 7168,
        "patch_size": 14,
        "merge_kernel_size": [2, 2],
        "merge_type": "sd2_tpool",
        "mm_projector_type": "patchmerger",
        "projector_hidden_act": "gelu",
        "projector_ln_eps": 1e-5,
        "video_attn_type": "spatial_temporal",
        "pos_emb_type": "divided_fixed",
        "init_pos_emb_height": 64,
        "init_pos_emb_width": 64,
        "init_pos_emb_time": 4,
    },
    "_name_or_path": _KIMI_K25_MODEL_DIR,
}


def _create_temp_video(
    num_frames: int = 8, size: Tuple[int, int] = (224, 224), fps: int = 2
) -> Optional[str]:
    """Create a temporary mp4 video file with random frames.

    The TRT-LLM input processor pre-decodes video files into frames using
    decord or cv2 before passing them to the HF processor. This helper
    creates a valid mp4 file for testing that pipeline.

    Tries cv2 (OpenCV) first, then imageio as fallback.

    Returns:
        Path to the temporary mp4 file, or None if no video writer is available.
    """
    h, w = size
    frames = [np.random.randint(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(num_frames)]
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)

    # Try cv2 (OpenCV) — most likely available in NVIDIA environments
    try:
        import cv2

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # pyrefly: ignore [missing-attribute]
        writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
        for frame in frames:
            # cv2 expects BGR
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        # Verify the file is non-empty
        if os.path.getsize(path) > 0:
            return path
    except Exception:
        pass

    # Fallback: try imageio + pyav
    try:
        import imageio.v3 as iio

        iio.imwrite(path, frames, fps=fps, plugin="pyav")
        return path
    except Exception:
        pass

    try:
        import imageio as iio

        iio.imwrite(path, np.stack(frames), fps=fps)
        return path
    except Exception:
        pass

    os.unlink(path)
    return None


def _build_hf_config():
    """Build the composite HF config with nested text_config object."""
    config_dict = deepcopy(KIMI_K25_SMALL_CONFIG)
    text_dict = config_dict.pop("text_config")
    vision_dict = config_dict.pop("vision_config")
    text_config = PretrainedConfig.from_dict(text_dict)
    config = PretrainedConfig.from_dict(config_dict)
    config.text_config = text_config
    config.vision_config = vision_dict
    return config


@pytest.mark.post_merge
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_kimi_k25_forward_with_attached_embeddings():
    config = _build_hf_config()
    vocab_size = 32
    num_tokens = 4
    config.media_placeholder_token_id = vocab_size - 1
    for token_config in (config, config.text_config):
        token_config.vocab_size = vocab_size
        token_config.pad_token_id = None
        token_config.bos_token_id = 1
        token_config.eos_token_id = 2
    config.text_config.num_hidden_layers = 1
    config.text_config.max_position_embeddings = 32
    config.vision_config["vt_num_hidden_layers"] = 1
    config.vision_config["init_pos_emb_height"] = 2
    config.vision_config["init_pos_emb_width"] = 2
    model_config = ModelConfig(
        pretrained_config=config,
        attn_backend="TRTLLM",
        max_num_tokens=num_tokens,
        max_seq_len=32,
    )
    model_cls = get_registered_model_class("KimiK25ForConditionalGeneration")
    assert model_cls is KimiK25ForConditionalGeneration

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(42)
        model = KimiK25ForConditionalGeneration(model_config)
        # pyrefly: ignore [missing-argument]
        model = model.to(device="cuda", dtype=torch.bfloat16).eval()
        for name, parameter in model.named_parameters():
            if parameter.ndim > 1:
                parameter.normal_(mean=0.0, std=0.02)
            elif name.endswith("weight"):
                parameter.fill_(1.0)
            else:
                parameter.zero_()
        model.llm.setup_aliases()
        for layer in model.llm.model.layers:
            # Use MLA's direct path without an executor custom-op registry.
            layer.self_attn.register_to_config = False

        # Native MLA context attention requires a backed latent KV pool.
        cache_manager = KVCacheManager(
            KvCacheConfig(max_tokens=64, enable_block_reuse=False),
            tensorrt_llm.bindings.internal.batch_manager.CacheType.SELFKONLY,
            num_layers=1,
            num_kv_heads=1,
            head_dim=config.text_config.kv_lora_rank + config.text_config.qk_rope_head_dim,
            tokens_per_block=64,
            max_seq_len=64,
            max_batch_size=1,
            mapping=model_config.mapping,
            dtype=torch_dtype_to_binding(torch.bfloat16),
        )
        requests = None
        try:
            requests = cache_manager.add_dummy_requests([0], [num_tokens])
            assert requests is not None and len(requests) == 1
            metadata = TrtllmAttentionMetadata(
                max_num_requests=1,
                max_num_tokens=num_tokens,
                num_contexts=1,
                seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
                request_ids=[0],
                prompt_lens=[num_tokens],
                kv_cache_manager=cache_manager,
                kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[0]),
                kv_layout="HND",
            )
            input_ids = torch.tensor([1, 4, 7, 9], device="cuda", dtype=torch.int32)
            position_ids = torch.arange(num_tokens, device="cuda", dtype=torch.int32)
            metadata.prepare()
            text_logits = model(
                attn_metadata=metadata,
                input_ids=input_ids,
                position_ids=position_ids,
                return_context_logits=True,
            )
            embeddings = model.llm.model.embed_tokens(input_ids)
            placeholder_ids = torch.full_like(input_ids, config.media_placeholder_token_id)
            mm_indices = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
            text_indices = torch.empty(0, device="cuda", dtype=torch.int64)

            def forward_attached(attached_embeddings):
                metadata.prepare()
                return model(
                    attn_metadata=metadata,
                    input_ids=placeholder_ids,
                    position_ids=position_ids,
                    return_context_logits=True,
                    multimodal_params=[
                        MultimodalParams(
                            multimodal_data={"multimodal_embedding": attached_embeddings}
                        )
                    ],
                    mm_token_indices=mm_indices,
                    text_token_indices=text_indices,
                )

            multimodal_logits = forward_attached(embeddings)
            changed_logits = forward_attached(model.llm.model.embed_tokens(input_ids + 1))
            for logits in (text_logits, multimodal_logits, changed_logits):
                assert logits.shape == (num_tokens, vocab_size)
                assert logits.dtype == torch.float32
                assert torch.isfinite(logits).all()
            torch.testing.assert_close(multimodal_logits, text_logits, atol=1e-2, rtol=1e-2)
            assert not torch.allclose(changed_logits, multimodal_logits, atol=1e-2, rtol=1e-2)

            decoder_bypassed_logits = model.llm.lm_head(model.llm.model.norm(embeddings)).float()
            assert not torch.allclose(text_logits, decoder_bypassed_logits, atol=1e-2, rtol=1e-2)
        finally:
            try:
                for request in requests or []:
                    cache_manager.free_resources(request)
            finally:
                cache_manager.shutdown()


@pytest.mark.cpu_only
def test_multimodal_constructor_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    # The DeepSeek decoder allocates CUDA streams even with zero layers.
    monkeypatch.setattr(torch.cuda, "Stream", mock.MagicMock())
    config = PretrainedConfig(
        text_config=PretrainedConfig(**tiny_text_config()),
        vision_config=dict(vt_hidden_size=16, vt_num_hidden_layers=0, vt_num_attention_heads=1),
    )
    check_multimodal_constructor_admission("KimiK25ForConditionalGeneration", config)


@pytest.mark.cpu_only
def test_kimi_video_chunk_token_budgets():
    processor = KimiK25InputProcessor.__new__(KimiK25InputProcessor)
    processor._config = SimpleNamespace()
    processor._media_placeholder_token_id = 99
    processor._tokenizer = mock.Mock(return_value={"input_ids": torch.tensor([[99, 99, 99]])})
    vision = mock.Mock(media_proc_cfg={"temporal_merge_kernel_size": 4})
    vision.preprocess.return_value = {"grid_thws": torch.tensor([[4, 4, 6], [1, 2, 2], [1, 4, 2]])}
    processor._processor = SimpleNamespace(image_processor=vision, media_processor=vision)
    frames = np.zeros((5, 16, 32, 3), dtype=np.uint8)

    ids, extra = processor.call_with_text_prompt(
        {
            "prompt": "<|kimi_k25_video_placeholder|>" * 2,
            "multi_modal_data": {"video": [frames, frames[:1]]},
        },
        sampling_params=None,
    )

    chunks = vision.preprocess.call_args.args[0]
    assert [len(chunk["video_chunk"]) for chunk in chunks] == [4, 1, 1]
    metadata = MultimodalParams(multimodal_data=extra["multimodal_data"]).item_metadata
    assert metadata is not None
    assert metadata.item_refs == (("video", 0), ("video", 1))
    assert metadata.output_embedding_lengths == (7, 2)
    assert ids == [99] * 9


@pytest.mark.cpu_only
@pytest.mark.parametrize("opening", ["media_begin", "media_start"])
def test_kimi_chat_template_image_with_video(opening):
    processor = KimiK25InputProcessor.__new__(KimiK25InputProcessor)
    processor._config = SimpleNamespace()
    processor._media_placeholder_token_id = 99
    processor._tokenizer = mock.Mock(return_value={"input_ids": torch.tensor([[99, 99]])})
    vision = mock.Mock(media_proc_cfg={})
    vision.preprocess.return_value = {"grid_thws": torch.tensor([[1, 2, 4], [1, 2, 2]])}
    processor._processor = SimpleNamespace(image_processor=vision, media_processor=vision)
    image_marker = f"<|{opening}|>image<|media_content|><|media_pad|><|media_end|>"
    frame = np.zeros((16, 32, 3), dtype=np.uint8)

    ids, extra = processor.call_with_text_prompt(
        {
            "prompt": f"<|kimi_k25_video_placeholder|> then {image_marker}",
            "multi_modal_data": {"image": [frame], "video": [[frame]]},
        },
        sampling_params=None,
    )

    assert processor._tokenizer.call_args.args[0].endswith(f" then {image_marker}")
    metadata = MultimodalParams(multimodal_data=extra["multimodal_data"]).item_metadata
    assert metadata is not None
    assert metadata.item_refs == (("video", 0), ("image", 0))
    assert metadata.output_embedding_lengths == (2, 1)
    assert ids == [99] * 3

    # Two shared markers do not say which one is the video.
    with pytest.raises(ValueError, match="pass mm_item_order or mark each video with"):
        processor.call_with_text_prompt(
            {
                "prompt": f"<|{opening}|><|media_pad|><|media_end|>" * 2,
                "multi_modal_data": {"image": [frame], "video": [[frame]]},
            },
            sampling_params=None,
        )


@pytest.mark.cpu_only
def test_kimi_failed_opencv_decode_removes_its_temporary_file(monkeypatch, tmp_path):
    import cv2

    from tensorrt_llm._torch.models import modeling_kimi_k25

    class FailingCapture:
        def __init__(self, path):
            assert os.path.getsize(path) == 4

        def get(self, prop):
            raise cv2.error("decode failed")

        def release(self):
            raise cv2.error("release failed")  # The file goes all the same.

    monkeypatch.setitem(sys.modules, "decord", None)  # Take the OpenCV path.
    monkeypatch.setattr(cv2, "VideoCapture", FailingCapture)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(cv2.error, match="release failed"):
        modeling_kimi_k25._decode_video(b"clip", 2.0)
    assert not list(tmp_path.iterdir())


@pytest.mark.cpu_only
def test_kimi_rejects_images_without_placeholders():
    processor = KimiK25InputProcessor.__new__(KimiK25InputProcessor)
    processor._config = SimpleNamespace()
    processor._media_placeholder_token_id = 99
    processor._processor = mock.Mock(
        return_value={
            "input_ids": torch.tensor([[7, 99]]),
            "grid_thws": torch.tensor([[1, 2, 2], [1, 2, 2]]),
        }
    )
    image = np.zeros((16, 16, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="1 media placeholders for 2 media chunks"):
        processor.call_with_text_prompt(
            {
                "prompt": "<|media_begin|>image<|media_content|><|media_pad|><|media_end|>",
                "multi_modal_data": {"image": [image, image]},
            },
            sampling_params=None,
        )


class TestKimiK25Structure(unittest.TestCase):
    """Structural tests for Kimi K2.5 — no forward pass."""

    def test_config_parsing(self):
        """Composite config has correct nested structure."""
        config = _build_hf_config()

        self.assertEqual(config.model_type, "kimi_k25")
        self.assertEqual(config.media_placeholder_token_id, 163605)
        self.assertTrue(hasattr(config, "text_config"))
        self.assertTrue(hasattr(config, "vision_config"))

        # text_config is a PretrainedConfig object (not dict)
        self.assertIsInstance(config.text_config, PretrainedConfig)
        self.assertEqual(config.text_config.hidden_size, 7168)
        self.assertEqual(config.text_config.vocab_size, 163840)
        self.assertEqual(config.text_config.num_hidden_layers, 2)
        self.assertFalse(config.text_config.tie_word_embeddings)

        # vision_config is a plain dict
        self.assertIsInstance(config.vision_config, dict)
        self.assertEqual(config.vision_config["patch_size"], 14)

    def test_model_instantiation(self):
        """KimiK25ForConditionalGeneration creates LLM backbone + vision encoder."""
        config = _build_hf_config()
        model_config = ModelConfig(pretrained_config=config)

        model = KimiK25ForConditionalGeneration(model_config)

        # LLM backbone exists
        self.assertTrue(hasattr(model, "llm"))
        self.assertTrue(hasattr(model.llm, "model"))
        self.assertTrue(hasattr(model.llm.model, "embed_tokens"))
        self.assertTrue(hasattr(model.llm.model, "layers"))
        self.assertEqual(len(model.llm.model.layers), 2)

        # Vision encoder exists
        self.assertTrue(hasattr(model, "mm_encoder"))
        self.assertIsInstance(model.mm_encoder, KimiK25VisionModel)

        # Projector exists on vision encoder
        self.assertTrue(hasattr(model.mm_encoder, "mm_projector"))

        # Media placeholder token ID
        self.assertEqual(model._media_placeholder_token_id, 163605)

    @pytest.mark.cpu_only
    def test_language_weights_preserve_checkpoint_dir(self):
        """The text backbone retains metadata needed for shard streaming."""
        weights = ConsumableWeightsDict({"language_model.foo": object()})
        weights.checkpoint_dir = "/checkpoint"
        mm_encoder = torch.nn.Module()
        mm_encoder.load_weights = mock.Mock()
        model = SimpleNamespace(
            _LANG_PREFIX="language_model.",
            mm_encoder=mm_encoder,
            llm=mock.Mock(),
            _ensure_mm_encoder=lambda: None,
        )

        KimiK25ForConditionalGeneration.load_weights(model, weights)

        lm_weights = model.llm.load_weights.call_args.args[0]
        self.assertIsInstance(lm_weights, ConsumableWeightsDict)
        self.assertEqual(lm_weights.checkpoint_dir, "/checkpoint")
        self.assertEqual(lm_weights.checkpoint_prefix, "language_model.")
        self.assertIn("foo", lm_weights)

    def test_vision_encoder_uses_trtllm_modules(self):
        """Vision blocks reuse TRT-LLM normalization, attention, linear, and MLP modules."""
        config = _build_hf_config()
        model_config = ModelConfig(pretrained_config=config)
        model = KimiK25ForConditionalGeneration(model_config)

        block = model.mm_encoder.encoder.blocks[0]
        self.assertIsInstance(block.norm0, LayerNorm)
        self.assertIsInstance(block.norm1, LayerNorm)
        self.assertIsInstance(block.attn, Attention)
        self.assertIsInstance(block.attn.qkv_proj, Linear)
        self.assertIsInstance(block.attn.o_proj, Linear)
        self.assertIsInstance(block.mlp, MLP)
        self.assertIsInstance(model.mm_encoder.encoder.final_layernorm, LayerNorm)
        self.assertIsInstance(model.mm_encoder.mm_projector.pre_norm, LayerNorm)
        self.assertIsInstance(model.mm_encoder.mm_projector.proj[0], Linear)
        self.assertIsInstance(model.mm_encoder.mm_projector.proj[2], Linear)

    def test_vision_encoder_deferred_under_meta_init(self):
        """MetaInitMode must not retain a vision encoder with meta tensors."""
        config = _build_hf_config()
        model_config = ModelConfig(pretrained_config=config)

        with MetaInitMode():
            model = KimiK25ForConditionalGeneration(model_config)

        self.assertIsNone(model.mm_encoder)

    def test_frames_to_chunks_uses_original_frame_indices_for_timestamps(self):
        """Pre-sampled VideoData frames keep timestamps from the original video."""
        from PIL import Image

        frames = np.arange(4 * 8 * 16 * 3, dtype=np.uint8).reshape(4, 8, 16, 3)
        chunks, prompt = _frames_to_chunks(
            frames,
            temporal_merge_kernel_size=2,
            fps=10.0,
            frame_indices=[0, 5, 9, 12],
        )

        decoded = [frame for chunk in chunks for frame in chunk["video_chunk"]]
        self.assertTrue(all(isinstance(frame, Image.Image) for frame in decoded))
        np.testing.assert_array_equal(np.stack(decoded), frames)
        self.assertIn("00:00:00.000<|media_begin|>video", prompt)
        self.assertIn("00:00:00.900<|media_begin|>video", prompt)
        self.assertNotIn("00:00:00.200<|media_begin|>video", prompt)

    def test_frames_to_chunks_rejects_invalid_timestamp_mode(self):
        """Timestamp formatting matches HF behavior by rejecting unknown modes."""
        from PIL import Image

        frames = [Image.new("RGB", (16, 16), color=(0, 0, 0))]

        with self.assertRaisesRegex(ValueError, "Invalid timestamp mode"):
            _frames_to_chunks(frames, timestamp_mode="invalid")

    def test_config_alignment(self):
        """__init__ aligns model.config with the LLM backbone's text_config."""
        config = _build_hf_config()
        model_config = ModelConfig(pretrained_config=config)
        model = KimiK25ForConditionalGeneration(model_config)

        # After __init__, model.config should be the text_config
        self.assertEqual(model.config.hidden_size, 7168)
        self.assertEqual(model.config.vocab_size, 163840)

    def test_multimodal_data_device_paths(self):
        """multimodal_data_device_paths returns expected keys for image and video."""
        config = _build_hf_config()
        model_config = ModelConfig(pretrained_config=config)
        model = KimiK25ForConditionalGeneration(model_config)

        paths = model.multimodal_data_device_paths
        # Image paths
        self.assertIn("image.pixel_values", paths)
        self.assertIn("image.image_grid_thw", paths)
        # Video paths (MoonViT3d supports spatial-temporal attention)
        self.assertIn("video.pixel_values_videos", paths)
        self.assertIn("video.video_grid_thw", paths)

    @unittest.skipUnless(
        os.path.isdir(_KIMI_K25_MODEL_DIR), f"Model dir not found: {_KIMI_K25_MODEL_DIR}"
    )
    def test_input_processor_creation(self):
        """Input processor can be created from the checkpoint directory."""
        tokenizer = AutoTokenizer.from_pretrained(_KIMI_K25_MODEL_DIR, trust_remote_code=True)
        processor = create_input_processor(_KIMI_K25_MODEL_DIR, tokenizer=tokenizer)

        self.assertIsInstance(processor, KimiK25InputProcessor)
        self.assertEqual(processor.get_vocab_size(), 163840)

    @unittest.skipUnless(
        os.path.isdir(_KIMI_K25_MODEL_DIR), f"Model dir not found: {_KIMI_K25_MODEL_DIR}"
    )
    def test_input_processor_text_only(self):
        """Input processor handles text-only inputs without error."""
        tokenizer = AutoTokenizer.from_pretrained(_KIMI_K25_MODEL_DIR, trust_remote_code=True)
        processor = create_input_processor(_KIMI_K25_MODEL_DIR, tokenizer=tokenizer)

        token_ids, extra = processor(
            {"prompt": "Hello, world!"},
            sampling_params=None,
        )
        self.assertIsInstance(token_ids, list)
        self.assertGreater(len(token_ids), 0)

    @unittest.skipUnless(
        os.path.isdir(_KIMI_K25_MODEL_DIR), f"Model dir not found: {_KIMI_K25_MODEL_DIR}"
    )
    def test_input_processor_get_mm_token_ids(self):
        """get_mm_token_ids returns the media_placeholder_token_id."""
        tokenizer = AutoTokenizer.from_pretrained(_KIMI_K25_MODEL_DIR, trust_remote_code=True)
        processor = create_input_processor(_KIMI_K25_MODEL_DIR, tokenizer=tokenizer)
        assert isinstance(processor, KimiK25InputProcessor)

        mm_ids = processor.get_mm_token_ids()
        self.assertIsNotNone(mm_ids)
        self.assertEqual(mm_ids.tolist(), [163605])

    @unittest.skipUnless(
        os.path.isdir(_KIMI_K25_MODEL_DIR), f"Model dir not found: {_KIMI_K25_MODEL_DIR}"
    )
    @pytest.mark.cpu_only
    def test_input_processor_num_tokens_various_resolutions(self):
        """The expanded prompt follows NaViT resizing and spatial merging."""
        from PIL import Image

        tokenizer = AutoTokenizer.from_pretrained(_KIMI_K25_MODEL_DIR, trust_remote_code=True)
        processor = create_input_processor(_KIMI_K25_MODEL_DIR, tokenizer=tokenizer)
        assert isinstance(processor, KimiK25InputProcessor)
        counts = {}
        for size in [(224, 224), (448, 448), (896, 448), (448, 896), (2048, 2048), (28, 28)]:
            ids, _ = processor(
                {
                    "prompt": "<|media_begin|><|media_pad|><|media_end|>",
                    "multi_modal_data": {"image": [Image.new("RGB", size)]},
                },
                sampling_params=None,
            )
            counts[size] = ids.count(163605)

        self.assertEqual(counts[224, 224], 64)
        self.assertEqual(counts[448, 448], 256)
        self.assertGreater(counts[896, 448], 0)
        self.assertEqual(counts[896, 448], counts[448, 896])
        self.assertTrue(0 < counts[2048, 2048] <= 256 * 256)
        self.assertGreaterEqual(counts[28, 28], 1)

    @unittest.skipUnless(
        os.path.isdir(_KIMI_K25_MODEL_DIR), f"Model dir not found: {_KIMI_K25_MODEL_DIR}"
    )
    @pytest.mark.cpu_only
    def test_input_processor_multi_image(self):
        """Input processor handles multi-image input and expands placeholders correctly."""
        from PIL import Image

        tokenizer = AutoTokenizer.from_pretrained(_KIMI_K25_MODEL_DIR, trust_remote_code=True)
        processor = create_input_processor(_KIMI_K25_MODEL_DIR, tokenizer=tokenizer)
        assert isinstance(processor, KimiK25InputProcessor)

        img1 = Image.new("RGB", (224, 224), color=(128, 0, 0))
        img2 = Image.new("RGB", (448, 448), color=(0, 128, 0))

        expected_tokens_img1, expected_tokens_img2 = 64, 256

        # Build prompt with two images via multi_modal_data
        prompt = (
            "<|media_begin|><|media_pad|><|media_end|>"
            "<|media_begin|><|media_pad|><|media_end|>"
            "Describe both images."
        )
        token_ids, extra = processor(
            {
                "prompt": prompt,
                "multi_modal_data": {
                    "image": [img1, img2],
                },
            },
            sampling_params=None,
        )

        self.assertIsInstance(token_ids, list)
        self.assertGreater(len(token_ids), 0)

        # Verify multimodal_data contains image data
        mm_data = extra.get("multimodal_data", {})
        self.assertIn("image", mm_data)
        self.assertIn("pixel_values", mm_data["image"])

        # Count how many placeholder tokens appear in the expanded output.
        # Each image's single <|media_pad|> should be expanded to N copies.
        placeholder_count = sum(1 for t in token_ids if t == 163605)
        self.assertEqual(
            placeholder_count,
            expected_tokens_img1 + expected_tokens_img2,
            f"Expected {expected_tokens_img1} + {expected_tokens_img2} = "
            f"{expected_tokens_img1 + expected_tokens_img2} placeholder tokens "
            f"for two images, got {placeholder_count}",
        )

    @unittest.skipUnless(
        os.path.isdir(_KIMI_K25_MODEL_DIR), f"Model dir not found: {_KIMI_K25_MODEL_DIR}"
    )
    @pytest.mark.cpu_only
    def test_mixed_media_digest_owns_its_expanded_tokens(self):
        from PIL import Image

        from tensorrt_llm.inputs.registry import create_input_processor_with_hash

        tokenizer = AutoTokenizer.from_pretrained(_KIMI_K25_MODEL_DIR, trust_remote_code=True)
        assert tokenizer is not None
        processor = create_input_processor(_KIMI_K25_MODEL_DIR, tokenizer=tokenizer)
        assert isinstance(processor, KimiK25InputProcessor)
        wrapped = create_input_processor_with_hash(processor)
        marker = "<|media_begin|><|media_pad|><|media_end|>"
        media = {
            "image": [Image.new("RGB", (224, 224))],
            "video": [[Image.new("RGB", (448, 448))] * 4],
        }
        lengths = {}
        for modality in media:
            ids, _ = wrapped(
                {"prompt": marker, "multi_modal_data": {modality: media[modality]}}, None
            )
            lengths[modality] = ids.count(processor._media_placeholder_token_id)
        self.assertNotEqual(lengths["image"], lengths["video"])

        order = ("video", "image")
        _, extra = wrapped(
            {
                "prompt_token_ids": tokenizer.encode(marker * 2, add_special_tokens=False),
                "multi_modal_data": media,
                "multi_modal_uuids": {m: [m] for m in order},
                "mm_item_order": [{"modality": m, "index": 0} for m in order],
            },
            None,
        )
        record = extra["multimodal_input"]
        self.assertEqual(record.multimodal_uuids, list(order))
        self.assertEqual(record.multimodal_run_lengths, [lengths[m] for m in order])

    @unittest.skipUnless(
        os.path.isdir(_KIMI_K25_MODEL_DIR), f"Model dir not found: {_KIMI_K25_MODEL_DIR}"
    )
    @pytest.mark.cpu_only
    def test_kimi_uses_a_prompt_with_one_marker_per_video_chunk_as_written(self):
        from PIL import Image

        from tensorrt_llm.inputs.registry import create_input_processor_with_hash

        tokenizer = AutoTokenizer.from_pretrained(_KIMI_K25_MODEL_DIR, trust_remote_code=True)
        processor = create_input_processor(_KIMI_K25_MODEL_DIR, tokenizer=tokenizer)
        assert isinstance(processor, KimiK25InputProcessor)
        wrapped = create_input_processor_with_hash(processor)
        pad = processor._media_placeholder_token_id
        placeholder = "<|kimi_k25_video_placeholder|>"
        chunk = "<|media_begin|>video<|media_content|><|media_pad|><|media_end|>"
        clip = [Image.new("RGB", (448, 448))] * 4  # Four frames make one chunk.

        def run(prompt, frames):
            ids, extra = wrapped({"prompt": prompt, "multi_modal_data": {"video": [frames]}}, None)
            return ids, extra["multimodal_input"].multimodal_hashes

        ids, digests = run(placeholder, clip)
        self.assertEqual(run("<|media_pad|>", clip), ([pad] * ids.count(pad), digests))
        written = f"00:00:00.000{chunk}00:00:02.000{chunk}00:00:04.000{chunk}"
        self.assertEqual(run(written, clip * 3), run(placeholder, clip * 3))

        # One marker cannot hold three chunks.
        with self.assertRaisesRegex(ValueError, "1 media placeholders for 3 media chunks"):
            run("<|media_pad|>", clip * 3)
        # Next to a video placeholder, the shared marker holds the other clip.
        framed = "<|media_begin|><|media_pad|><|media_end|>"
        marked = [
            wrapped({"prompt": prompt, "multi_modal_data": {"video": [clip, clip * 3]}}, None)[0]
            for prompt in (placeholder * 2, placeholder + framed)
        ]
        self.assertEqual(*marked)

        def two(prompt, second=clip, **order):
            request = {"prompt": prompt, "multi_modal_data": {"video": [clip, second]}, **order}
            ids, extra = wrapped(request, None)
            record = extra["multimodal_input"]
            return ids.count(pad), record.multimodal_hashes, record.multimodal_lengths

        # A marker for the first video only: the other one follows as written.
        for marker in (placeholder, framed):
            self.assertEqual(two(marker + "<|media_pad|>"), two(placeholder * 2))
        self.assertEqual(
            two(placeholder + "<|media_pad|>" * 3, clip * 3), two(placeholder * 2, clip * 3)
        )
        # An item order names the video of the marker and of the written chunk.
        order = {"mm_item_order": [{"modality": "video", "index": i} for i in (1, 0)]}
        self.assertEqual(
            two(placeholder + "<|media_pad|>", clip * 3, **order),
            two(placeholder * 2, clip * 3, **order),
        )
        # Any other prompt marks every item or none of them. A pad before the
        # marker would take the chunk of the first video.
        rule = "1 media markers for 2 media items; mark every image and video"
        with self.assertRaisesRegex(ValueError, rule):
            two("<|media_pad|>" + placeholder)
        with self.assertRaisesRegex(ValueError, "2 media placeholders for 4 media chunks"):
            two(placeholder + "<|media_pad|>", clip * 3)

    @unittest.skipUnless(
        os.path.isdir(_KIMI_K25_MODEL_DIR), f"Model dir not found: {_KIMI_K25_MODEL_DIR}"
    )
    @pytest.mark.cpu_only
    def test_input_processor_video(self):
        """Input processor handles video input and produces video multimodal data.

        MoonViT3d uses spatial-temporal attention for video. The TRT-LLM
        input processor pre-decodes video files into temporal chunks using
        decord or cv2, then passes them to the HF processor as video_chunk
        items (bypassing the HF processor's mecord dependency).
        """
        from tensorrt_llm.inputs.registry import create_input_processor_with_hash

        tokenizer = AutoTokenizer.from_pretrained(_KIMI_K25_MODEL_DIR, trust_remote_code=True)
        processor = create_input_processor(_KIMI_K25_MODEL_DIR, tokenizer=tokenizer)

        video_path = _create_temp_video(num_frames=8, size=(224, 224))
        if video_path is None:
            self.skipTest("cv2/imageio not available to create temp video")

        try:
            # Use the video_placeholder token. The input processor's
            # decoder splits the video into temporal chunks
            # and replaces the placeholder with per-chunk timestamp prompts,
            # each containing <|media_pad|>.
            prompt = "<|kimi_k25_video_placeholder|>Describe this video."
            token_ids, extra = processor(
                {
                    "prompt": prompt,
                    "multi_modal_data": {
                        "video": [video_path],
                    },
                },
                sampling_params=None,
            )

            self.assertIsInstance(token_ids, list)
            self.assertGreater(len(token_ids), 0)

            # Verify multimodal_data contains pixel data under "image" key.
            # MoonViT3d processes images and video chunks identically, so
            # all media (including video) goes under the "image" key.
            mm_data = extra.get("multimodal_data", {})
            self.assertIn(
                "image",
                mm_data,
                "Expected 'image' key in multimodal_data for video input (MoonViT3d unified path)",
            )
            self.assertIn("pixel_values", mm_data["image"])

            with open(video_path, "rb") as clip:
                wrapped_ids, wrapped_extra = create_input_processor_with_hash(processor)(
                    {"prompt": prompt, "multi_modal_data": {"video": clip.read()}}, None
                )
            self.assertEqual(wrapped_ids, token_ids)
            torch.testing.assert_close(
                wrapped_extra["multimodal_data"]["image"]["pixel_values"],
                mm_data["image"]["pixel_values"],
                rtol=0,
                atol=0,
            )

            # The expanded token_ids should contain placeholder tokens
            placeholder_count = sum(1 for t in token_ids if t == 163605)
            self.assertGreater(
                placeholder_count, 0, "Video input should expand placeholders to vision tokens"
            )
        finally:
            os.unlink(video_path)

    @unittest.skipUnless(
        os.path.isdir(_KIMI_K25_MODEL_DIR), f"Model dir not found: {_KIMI_K25_MODEL_DIR}"
    )
    def test_input_processor_mixed_image_and_video(self):
        """Input processor handles mixed image + video input in one request."""
        from PIL import Image

        tokenizer = AutoTokenizer.from_pretrained(_KIMI_K25_MODEL_DIR, trust_remote_code=True)
        processor = create_input_processor(_KIMI_K25_MODEL_DIR, tokenizer=tokenizer)

        # One image
        img = Image.new("RGB", (224, 224), color=(128, 128, 128))

        # One short video file
        video_path = _create_temp_video(num_frames=8, size=(224, 224))
        if video_path is None:
            self.skipTest("cv2/imageio not available to create temp video")

        try:
            # Image uses the standard media placeholder; video uses the
            # video_placeholder which gets expanded to per-chunk prompts.
            prompt = (
                "<|media_begin|><|media_pad|><|media_end|>"
                "<|kimi_k25_video_placeholder|>"
                "Describe the image and the video."
            )
            token_ids, extra = processor(
                {
                    "prompt": prompt,
                    "multi_modal_data": {
                        "image": [img],
                        "video": [video_path],
                    },
                },
                sampling_params=None,
            )

            self.assertIsInstance(token_ids, list)
            self.assertGreater(len(token_ids), 0)

            mm_data = extra.get("multimodal_data", {})
            # All media (images + video chunks) are unified under "image"
            # key because MoonViT3d processes them identically.
            self.assertIn("image", mm_data, "Expected 'image' key for mixed input")
            self.assertIn("pixel_values", mm_data["image"])

            # Placeholder tokens should be expanded for both modalities
            placeholder_count = sum(1 for t in token_ids if t == 163605)
            self.assertGreater(
                placeholder_count, 0, "Mixed input should produce expanded placeholder tokens"
            )
        finally:
            os.unlink(video_path)


class TestKimiK25AutoModelRegistration(unittest.TestCase):
    """Verify KimiK25ForConditionalGeneration is registered in MODEL_CLASS_MAPPING."""

    def test_auto_model_registered(self):
        """KimiK25ForConditionalGeneration must be in the model registry."""
        from tensorrt_llm._torch.models.modeling_utils import MODEL_CLASS_MAPPING

        cls = MODEL_CLASS_MAPPING.get("KimiK25ForConditionalGeneration")
        self.assertIsNotNone(cls, "KimiK25ForConditionalGeneration not in MODEL_CLASS_MAPPING")
        self.assertIs(cls, KimiK25ForConditionalGeneration)

    def test_prefers_python_transceiver(self):
        """Kimi-K2.5 defaults to the Python KV-cache transceiver in disagg."""
        self.assertEqual(
            KimiK25ForConditionalGeneration.get_preferred_transceiver_runtime(), "PYTHON"
        )


# ---------------------------------------------------------------------------
# E2E Smoke Test — requires GPU + model checkpoint
# ---------------------------------------------------------------------------
# Quick end-to-end verification that Kimi-K2.5 NVFP4 loads and generates
# correctly with text, image, and video inputs. Not an accuracy benchmark.


def _save_solid_image(color: tuple, width: int = 224, height: int = 224) -> str:
    """Create a solid-colour image and return the temp file path."""
    from PIL import Image

    img = Image.new("RGB", (width, height), color=color)
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    img.save(path)
    return path


def _build_text_input(model_path: str, prompt: str, tokenizer=None, processor=None) -> dict:
    """Build a text-only input with chat template applied."""
    from transformers import AutoProcessor as _AutoProcessor

    from tensorrt_llm.inputs import prompt_inputs
    from tensorrt_llm.inputs.utils import apply_chat_template
    from tensorrt_llm.llmapi.llm_utils import ModelLoader

    if tokenizer is None:
        tokenizer = ModelLoader.load_hf_tokenizer(model_path, use_fast=True)
    if processor is None:
        processor = _AutoProcessor.from_pretrained(
            model_path, use_fast=True, trust_remote_code=True
        )
    text = apply_chat_template(
        model_type="kimi_k25",
        tokenizer=tokenizer,
        processor=processor,
        conversation=[{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        mm_placeholder_counts=[{}],
    )
    return prompt_inputs({"prompt": text})


def _build_image_input(model_path: str, prompt: str, image_paths: list) -> dict:
    """Build a multimodal input dict using the framework's standard loader."""
    from tensorrt_llm.inputs import prompt_inputs
    from tensorrt_llm.inputs.utils import default_multimodal_input_loader

    modality = "image" if len(image_paths) == 1 else "multiple_image"
    inputs = default_multimodal_input_loader(
        tokenizer=None,
        model_dir=model_path,
        model_type="kimi_k25",
        modality=modality,
        prompts=[prompt],
        media=image_paths,
        image_data_format="pil",
    )
    return prompt_inputs(inputs[0])


@pytest.mark.threadleak(enabled=False)
@unittest.skipUnless(
    os.path.isdir(_KIMI_K25_MODEL_DIR),
    f"Model dir not found: {_KIMI_K25_MODEL_DIR}",
)
@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.device_count() >= 4,
    "Requires at least 4 GPUs",
)
@skip_pre_blackwell_unittest
class TestKimiK25E2ESmoke(unittest.TestCase):
    """E2E smoke test for Kimi-K2.5 NVFP4 (requires 4x Blackwell GPU + checkpoint).

    Sends text-only, image, and video requests through the multimodal
    pipeline to verify model loading, vision encoding, and text generation
    work end-to-end.
    """

    MODEL_PATH = _KIMI_K25_MODEL_DIR

    @classmethod
    def setUpClass(cls):
        from transformers import AutoProcessor as _AutoProcessor

        from tensorrt_llm import LLM
        from tensorrt_llm.llmapi import KvCacheConfig
        from tensorrt_llm.llmapi.llm_utils import ModelLoader

        kv_cache_config = KvCacheConfig(
            free_gpu_memory_fraction=0.80,
        )
        cls.llm = LLM(
            cls.MODEL_PATH,
            max_num_tokens=16384,
            kv_cache_config=kv_cache_config,
            tensor_parallel_size=4,
            trust_remote_code=True,
        )
        cls._tokenizer = ModelLoader.load_hf_tokenizer(cls.MODEL_PATH, use_fast=True)
        cls._processor = _AutoProcessor.from_pretrained(
            cls.MODEL_PATH, use_fast=True, trust_remote_code=True
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "llm") and cls.llm is not None:
            cls.llm.shutdown()

    def test_text_arithmetic(self):
        """Text-only: basic arithmetic."""
        from tensorrt_llm.llmapi import SamplingParams

        inp = _build_text_input(
            self.MODEL_PATH,
            "What is 2 + 3? Answer with a single number.",
            self._tokenizer,
            self._processor,
        )
        result = self.llm.generate(inp, sampling_params=SamplingParams(max_tokens=1024))
        text_out = result.outputs[0].text
        print(f"[text-arithmetic] {text_out!r}")
        self.assertGreater(len(text_out), 0, "Text generation produced empty output")

    def test_text_reasoning(self):
        """Text-only: reasoning (9.11 vs 9.9)."""
        from tensorrt_llm.llmapi import SamplingParams

        inp = _build_text_input(
            self.MODEL_PATH,
            "which one is bigger, 9.11 or 9.9? think carefully.",
            self._tokenizer,
            self._processor,
        )
        result = self.llm.generate(inp, sampling_params=SamplingParams(max_tokens=1024))
        text_out = result.outputs[0].text
        print(f"[text-reasoning] {text_out!r}")
        self.assertGreater(len(text_out), 0, "Reasoning produced empty output")
        self.assertIn("9.9", text_out, f"Expected '9.9' as the bigger number, got: {text_out!r}")

    def test_single_image(self):
        """Single image: solid red."""
        from tensorrt_llm.llmapi import SamplingParams

        red_path = _save_solid_image((255, 0, 0))
        try:
            inp = _build_image_input(
                self.MODEL_PATH, "What color is this image? Answer in one word.", [red_path]
            )
            result = self.llm.generate(inp, sampling_params=SamplingParams(max_tokens=1024))
            img_out = result.outputs[0].text
            print(f"[single-image-red] {img_out!r}")
            self.assertIn("red", img_out.lower(), f"Expected 'red', got: {img_out!r}")
        finally:
            os.unlink(red_path)

    def test_batch_images(self):
        """Batch images: red, green, blue."""
        from tensorrt_llm.llmapi import SamplingParams

        colors = [((255, 0, 0), "red"), ((0, 255, 0), "green"), ((0, 0, 255), "blue")]
        color_paths = [_save_solid_image(rgb) for rgb, _ in colors]
        try:
            prompts = [
                _build_image_input(
                    self.MODEL_PATH, "What color is this image? Answer in one word.", [p]
                )
                for p in color_paths
            ]
            results = self.llm.generate(prompts, sampling_params=SamplingParams(max_tokens=1024))
            for res, (_, name) in zip(results, colors):
                out = res.outputs[0].text
                print(f"[batch-{name}] {out!r}")
                self.assertIn(name, out.lower(), f"Expected '{name}', got: {out!r}")
        finally:
            for p in color_paths:
                os.unlink(p)

    def test_multi_image(self):
        """Multi-image: red + blue (different sizes)."""
        from tensorrt_llm.llmapi import SamplingParams

        red_path = _save_solid_image((255, 0, 0), 224, 224)
        blue_path = _save_solid_image((0, 0, 255), 448, 448)
        try:
            inp = _build_image_input(
                self.MODEL_PATH, "What colors are in these two images?", [red_path, blue_path]
            )
            result = self.llm.generate(inp, sampling_params=SamplingParams(max_tokens=1024))
            multi_out = result.outputs[0].text
            print(f"[multi-image] {multi_out!r}")
            self.assertGreater(len(multi_out), 0, "Multi-image produced empty output")
        finally:
            os.unlink(red_path)
            os.unlink(blue_path)

    def test_url_image(self):
        """URL image: Kimi logo from HuggingFace."""
        import urllib.request

        from tensorrt_llm.llmapi import SamplingParams

        _LOGO_URL = "https://huggingface.co/moonshotai/Kimi-K2.5/resolve/main/figures/kimi-logo.png"
        logo_path = None
        try:
            fd, logo_path = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            urllib.request.urlretrieve(_LOGO_URL, logo_path)
            inp = _build_image_input(self.MODEL_PATH, "Describe this image in detail.", [logo_path])
            result = self.llm.generate(inp, sampling_params=SamplingParams(max_tokens=1024))
            logo_out = result.outputs[0].text
            print(f"[url-image-logo] {logo_out!r}")
            self.assertGreater(len(logo_out), 0, "Logo image produced empty output")
        except urllib.error.URLError as e:
            self.skipTest(f"URL download failed: {e}")
        finally:
            if logo_path and os.path.isfile(logo_path):
                os.unlink(logo_path)

    def test_url_video(self):
        """URL video: demo from HuggingFace, passed as file path to input processor."""
        import urllib.request

        from tensorrt_llm.inputs import prompt_inputs
        from tensorrt_llm.llmapi import SamplingParams

        _VIDEO_URL = (
            "https://huggingface.co/moonshotai/Kimi-K2.5/resolve/main/figures/demo_video.mp4"
        )
        video_tmp = None
        try:
            fd, video_tmp = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            urllib.request.urlretrieve(_VIDEO_URL, video_tmp)
        except urllib.error.URLError as e:
            if video_tmp and os.path.isfile(video_tmp):
                os.unlink(video_tmp)
            self.skipTest(f"Video download failed: {e}")

        try:
            # Build prompt with chat template directly via tokenizer,
            # bypassing default_multimodal_input_loader which doesn't
            # support video file paths. The input processor's __call__
            # handles the clip's native frame sampling.
            text = self._tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": "<|kimi_k25_video_placeholder|>Describe the video in detail.",
                    }
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            inp = prompt_inputs(
                {
                    "prompt": text,
                    "multi_modal_data": {"video": [video_tmp]},
                }
            )
            # This test passes a video file path (str) rather than pre-decoded
            # PIL frames, on purpose: it exercises the same code path used by
            # trtllm-serve when a client uploads a raw video to the OpenAI API
            # (KimiK25InputProcessor.decode_videos handles file paths / bytes
            # natively).
            #
            # Earlier image tests in this shared-LLM class set
            # multimodal_hashing_supported. Reset it so this request starts
            # from the first-request state, whatever ran before it.
            assert isinstance(self.llm.input_processor, KimiK25InputProcessor)
            saved = self.llm.input_processor.multimodal_hashing_supported
            self.llm.input_processor.multimodal_hashing_supported = None
            try:
                result = self.llm.generate(inp, sampling_params=SamplingParams(max_tokens=4096))
            finally:
                self.llm.input_processor.multimodal_hashing_supported = saved
            video_out = result.outputs[0].text
            print(f"[url-video] {video_out!r}")
            self.assertGreater(len(video_out), 0, "Video produced empty output")
        finally:
            if video_tmp and os.path.isfile(video_tmp):
                os.unlink(video_tmp)
