# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import pytest
from torch import Tensor
from transformers import AutoConfig, AutoTokenizer
from utils.llm_data import llm_models_root

from tensorrt_llm import MultimodalEncoder
from tensorrt_llm._torch.models.modeling_qwen3vl import \
    Qwen3VLInputProcessorBase
from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm.inputs import default_multimodal_input_loader
from tensorrt_llm.inputs.utils import load_image, load_video

test_data_root = Path(
    os.path.join(llm_models_root(), "multimodals", "test_data"))
example_images = [
    str(test_data_root / "seashore.png"),
    str(test_data_root / "inpaint.png"),
    str(test_data_root / "61.jpg"),
]
example_videos = [
    str(test_data_root / "OAI-sora-tokyo-walk.mp4"),
    str(test_data_root / "world.mp4"),
]


def _assert_handoff_layout(encoder, disagg_params, modality, num_tokens):
    """The encoder handoff covers each media token of the prompt once."""
    layout = disagg_params.multimodal_input_layout
    assert layout.multimodal_embedding_lengths == [num_tokens]
    marker = getattr(encoder.input_processor.config, f"{modality}_token_id")
    positions = [
        i for i, token in enumerate(layout.prompt_token_ids) if token == marker
    ]
    covered = [
        i for start, length in zip(layout.multimodal_run_positions,
                                   layout.multimodal_run_lengths)
        for i in range(start, start + length)
    ]
    assert covered == positions
    assert len(covered) == num_tokens
    (digest, ) = disagg_params.multimodal_hashes
    assert len(digest) == 8


@pytest.fixture(scope="function")
def multimodal_model_configs():
    """Get multimodal model configurations for testing."""
    model_configs = {
        'qwen3-vl': {
            'hf_model_dir': 'Qwen/Qwen3-VL-2B-Instruct',
            'model_dir': llm_models_root() / "Qwen3" / "Qwen3-VL-2B-Instruct",
            'model_type': 'qwen3_vl',
        },
    }
    return model_configs


@pytest.mark.parametrize("model_key", [
    "qwen3-vl",
])
def test_item_metadata_matches_image_encoder_output(model_key,
                                                    multimodal_model_configs):
    """Test that the item metadata predicts the correct number of image tokens.

    This test verifies that get_mm_item_metadata correctly predicts the number
    of image tokens by comparing against actual encoder output shapes.
    Tests all example images in a single test run.
    """
    # Get model configuration
    if model_key not in multimodal_model_configs:
        pytest.skip(f"Skipping test for {model_key} - model not available")

    model_config = multimodal_model_configs[model_key]
    encoder_model_dir = model_config['model_dir']
    model_type = model_config['model_type']

    # Test configuration
    max_batch_size = len(example_images)  # Batch size to handle all test images

    encoder = None

    try:
        encoder = MultimodalEncoder(model=encoder_model_dir,
                                    max_batch_size=max_batch_size)

        # Load model configuration and create input processor once
        model_config_dict = AutoConfig.from_pretrained(encoder_model_dir,
                                                       trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(encoder_model_dir,
                                                  trust_remote_code=True)

        # Create input processor once
        if model_type == 'qwen3_vl':
            input_processor = Qwen3VLInputProcessorBase(
                model_path=encoder_model_dir,
                config=model_config_dict,
                tokenizer=tokenizer,
                trust_remote_code=True)
        else:
            pytest.fail(f"Unsupported model type: {model_type}")

        # Prepare batch inputs with all 3 images
        prompts = ["dummy"] * len(example_images)  # One prompt per image
        media = example_images  # All image URLs

        # Prepare inputs and get actual embeddings for all images
        inputs = default_multimodal_input_loader(tokenizer=tokenizer,
                                                 model_dir=encoder_model_dir,
                                                 model_type=model_type,
                                                 modality="image",
                                                 prompts=prompts,
                                                 media=media,
                                                 image_data_format="pt")

        # Get actual embeddings from encoder (batch processing)
        encoder_outputs = encoder.generate(inputs)
        assert len(encoder_outputs) == len(
            example_images
        ), f"Expected {len(example_images)} encoder outputs, got {len(encoder_outputs)}"

        for image_idx, test_image in enumerate(example_images):

            # Get test image dimensions
            test_image = load_image(test_image, format="pt")
            assert isinstance(test_image, Tensor)
            image_height, image_width = test_image.shape[-2:]

            # Get actual embedding tensor for this image
            disagg_params = encoder_outputs[image_idx].disaggregated_params
            assert disagg_params is not None
            mm_embedding_handles = disagg_params.multimodal_embedding_handles
            assert mm_embedding_handles is not None
            assert len(mm_embedding_handles) == 1
            actual_embedding = SharedTensorContainer.from_dict(
                mm_embedding_handles[0]).get_local_view()

            # The first dimension should be the number of image tokens
            actual_num_tokens = actual_embedding.shape[0]

            # Get predicted number of tokens from the item metadata
            if model_type == 'qwen3_vl':
                ids, extra = input_processor(inputs[image_idx], None)
                predicted_num_tokens = input_processor.get_mm_item_metadata(
                    ids, extra["multimodal_data"]).output_embedding_lengths[0]
            else:
                raise ValueError(f"Unsupported model type: {model_type}")

            # The key assertion: predicted should match actual
            assert predicted_num_tokens == actual_num_tokens, \
                f"Token count mismatch for {model_key} with image {image_idx} ({image_width}x{image_height}): " \
                f"predicted={predicted_num_tokens}, actual={actual_num_tokens}"

            # Additional validation: ensure we got reasonable token counts
            assert actual_num_tokens > 0, f"Got zero image tokens for {model_key} image {image_idx}"
            assert actual_embedding.ndim >= 2, f"Expected at least 2D embedding, got {actual_embedding.ndim}D"
            _assert_handoff_layout(encoder, disagg_params, "image",
                                   actual_num_tokens)

    finally:
        # Cleanup resources
        if encoder is not None:
            del encoder


@pytest.mark.parametrize("model_key", [
    "qwen3-vl",
])
def test_item_metadata_matches_video_encoder_output(model_key,
                                                    multimodal_model_configs):
    """Test that the item metadata predicts the correct number of video tokens.

    This test verifies that get_mm_item_metadata correctly predicts the number
    of video tokens by comparing against actual encoder output shapes.
    Tests all example videos in a single test run.
    """
    # Get model configuration
    if model_key not in multimodal_model_configs:
        pytest.skip(f"Skipping test for {model_key} - model not available")

    model_config = multimodal_model_configs[model_key]
    encoder_model_dir = model_config['model_dir']
    model_type = model_config['model_type']

    # Test configuration
    max_batch_size = len(example_videos)  # Batch size to handle all test videos

    encoder = None

    try:
        encoder = MultimodalEncoder(model=encoder_model_dir,
                                    max_batch_size=max_batch_size)

        # Load model configuration and create input processor once
        model_config_dict = AutoConfig.from_pretrained(encoder_model_dir,
                                                       trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(encoder_model_dir,
                                                  trust_remote_code=True)

        # Create input processor once
        if model_type == 'qwen3_vl':
            input_processor = Qwen3VLInputProcessorBase(
                model_path=encoder_model_dir,
                config=model_config_dict,
                tokenizer=tokenizer,
                trust_remote_code=True)
        else:
            pytest.fail(f"Unsupported model type: {model_type}")

        # Prepare batch inputs with all 3 images
        prompts = ["dummy"] * len(example_videos)  # One prompt per video
        media = example_videos  # All video URLs

        # Prepare inputs and get actual embeddings for all images
        inputs = default_multimodal_input_loader(tokenizer=tokenizer,
                                                 model_dir=encoder_model_dir,
                                                 model_type=model_type,
                                                 modality="video",
                                                 prompts=prompts,
                                                 media=media,
                                                 image_data_format="pt")

        # Get actual embeddings from encoder (batch processing)
        encoder_outputs = encoder.generate(inputs)
        assert len(encoder_outputs) == len(
            example_videos
        ), f"Expected {len(example_videos)} encoder outputs, got {len(encoder_outputs)}"

        for video_idx, test_video in enumerate(example_videos):

            # Get test video dimensions
            video_data = load_video(test_video, num_frames=8, format="pil")
            # load_video returns VideoData with frames and metadata
            video_width, video_height = video_data.frames[0].size

            # Get actual embedding tensor for this image
            disagg_params = encoder_outputs[video_idx].disaggregated_params
            assert disagg_params is not None
            mm_embedding_handles = disagg_params.multimodal_embedding_handles
            assert mm_embedding_handles is not None
            assert len(mm_embedding_handles) == 1
            actual_embedding = SharedTensorContainer.from_dict(
                mm_embedding_handles[0]).get_local_view()

            # The first dimension should be the number of image tokens
            actual_num_tokens = actual_embedding.shape[0]

            # Get predicted number of tokens from the item metadata
            if model_type == 'qwen3_vl':
                ids, extra = input_processor(inputs[video_idx], None)
                predicted_num_tokens = input_processor.get_mm_item_metadata(
                    ids, extra["multimodal_data"]).output_embedding_lengths[0]
            else:
                raise ValueError(f"Unsupported model type: {model_type}")

            # The key assertion: predicted should match actual
            assert predicted_num_tokens == actual_num_tokens, \
                f"Token count mismatch for {model_key} with video {video_idx} ({video_width}x{video_height}): " \
                f"predicted={predicted_num_tokens}, actual={actual_num_tokens}"

            # Additional validation: ensure we got reasonable token counts
            assert actual_num_tokens > 0, f"Got zero video tokens for {model_key} video {video_idx}"
            assert actual_embedding.ndim >= 2, f"Expected at least 2D embedding, got {actual_embedding.ndim}D"
            _assert_handoff_layout(encoder, disagg_params, "video",
                                   actual_num_tokens)

    finally:
        # Cleanup resources
        if encoder is not None:
            del encoder
