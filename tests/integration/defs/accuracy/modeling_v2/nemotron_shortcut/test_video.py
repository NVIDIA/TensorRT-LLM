# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tensorrt_llm import SamplingParams
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm.inputs.multimodal_data import VideoData

from ._engine import shared_precision_params, shortcut_text_engine


@pytest.mark.parametrize("precision", ["nvfp4"])
def test_decoded_video_frames(model_root, precision, tmp_path):
    import cv2
    from transformers import AutoTokenizer

    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.input_processor import (
        ShortcutInputProcessor,
    )
    from tensorrt_llm.inputs.media_io import VideoMediaIO
    from tensorrt_llm.inputs.multimodal import MultimodalServerConfig
    from tensorrt_llm.inputs.registry import (
        create_input_processor,
        create_input_processor_with_hash,
    )

    model = model_root / precision
    if not model.is_dir():
        pytest.skip(f"Checkpoint unavailable: {model}")
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    assert tokenizer is not None
    processor = create_input_processor(str(model), tokenizer, video_pruning_rate=0.5)
    assert isinstance(processor, ShortcutInputProcessor)
    text = {"prompt": "A photo of"}
    assert processor({**text, "multi_modal_data": {"video": []}}, SamplingParams()) == processor(
        text, SamplingParams()
    )
    frames = np.zeros((8, 56, 56, 3), dtype=np.uint8)
    frames[:, :, :, :] = np.arange(8)[:, None, None, None]
    clip = tmp_path / "frames.avi"
    fourcc = getattr(cv2, "VideoWriter_fourcc")(*"MJPG")
    writer = cv2.VideoWriter(str(clip), fourcc, 4, (56, 56))
    try:
        assert writer.isOpened()
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    media_config = MultimodalServerConfig(media_io_kwargs=processor.get_preferred_media_io_kwargs())
    decoded = VideoMediaIO.create(media_config.media_io_kwargs["video"], {}).load_bytes(
        clip.read_bytes()
    )
    indices = decoded.metadata["frames_indices"]
    # Eight frames at 4 FPS, sampled by the shared reader at 2 FPS.
    assert len(decoded.frames) == len(indices) == 4
    request = {
        "prompt": "<nemo:video> Describe.",
        "multi_modal_data": {"video": [decoded]},
    }
    options = SamplingParams(add_special_tokens=False)
    plain = create_input_processor(str(model), tokenizer)
    raw_ids, raw_extra = create_input_processor_with_hash(plain)(request, options)
    prompt = tokenizer.decode(raw_ids, skip_special_tokens=False)
    for n, index in enumerate(indices, 1):
        assert f"Frame {n} sampled at {index / 4:.2f} seconds" in prompt

    ids, extra = create_input_processor_with_hash(processor)(request, options)
    # EVS keeps other patches of the clip, so the clip has another item digest.
    digest, raw_digest = (e["multimodal_input"].multimodal_hashes for e in (extra, raw_extra))
    assert len(digest) == len(raw_digest) == 1 and digest != raw_digest
    data = extra["multimodal_data"]["video"]
    patch = processor.config.image_token_id
    template = data["templates"][0]
    # Four 2x2 frames contribute 16 projected patches. EVS keeps half.
    assert template.count(patch) == 16
    assert ids.count(patch) == len(template) - 8
    patches = data["patches"].reshape(4, 16, -1)
    for actual, frame in zip(patches, decoded.frames, strict=True):
        expected, _ = processor.preprocess_image(frame)
        assert actual.equal(expected)


@pytest.mark.parametrize("precision_tp", shared_precision_params("nvfp4", include_sm90_tp8=False))
@pytest.mark.parametrize("rate", [0.0, 0.5], ids=["unpruned", "evs"])
def test_evs_conditioned_video(model_root, precision_tp, rate, record_property):
    precision, tp = precision_tp
    model = model_root / precision
    with shortcut_text_engine(
        model,
        tp=tp,
        disable_mm_encoder=False,
        multimodal_config={"video_pruning_rate": rate},
        max_batch_size=1,
        max_seq_len=2048,
        max_num_tokens=2048,
        cuda_graph_config=None,
        enable_chunked_prefill=False,
        kv_cache_config={
            "use_kv_cache_manager_v2": True,
            "enable_block_reuse": False,
        },
    ) as llm:
        # Check the Rubin image path with the same labels and model load as the EVS video case.
        modalities = ("video", "image") if rate and archs.is_sm107() else ("video",)
        question = "Is the foreground subject a person or a cat? Answer with one word."
        prompts = {}
        for modality in modalities:
            content = [{"type": modality}, {"type": "text", "text": question}]
            prompts[modality] = llm.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        assets = Path(__file__).resolve().parents[6] / "examples/visual_gen"
        for name, filename in (
            ("cat", "cat_piano.png"),
            ("person", "serve/media/woman_skyline_original_720p.jpeg"),
        ):
            with Image.open(assets / filename) as source:
                image = source.convert("RGB")
                image.thumbnail((224, 224), Image.Resampling.LANCZOS)
                frame = np.asarray(image)
            frames = np.stack([np.roll(frame, shift, axis=1) for shift in range(8)])
            video = VideoData(frames=frames, metadata={"fps": 2.0, "total_num_frames": 8})
            sampling = SamplingParams(temperature=0, top_k=1, max_tokens=16)
            labels = {"person", "woman", "human"} if name == "person" else {"cat", "kitten"}
            for modality, prompt in prompts.items():
                item = video if modality == "video" else image
                output = llm.generate(
                    {"prompt": prompt, "multi_modal_data": {modality: [item]}},
                    sampling,
                )
                reply = output.outputs[0]
                record_property(f"{name}_{modality}", (reply.text, list(reply.token_ids)))
                assert reply.text.strip().casefold().rstrip(".!") in labels, (modality, reply.text)
