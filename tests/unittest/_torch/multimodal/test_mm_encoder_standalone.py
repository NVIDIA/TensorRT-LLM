# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import dataclasses
import functools
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Generator

import numpy as np
import pytest
import torch
from test_common.moe_tactics import fp8_block_scales_moe_config
from utils.llm_data import llm_models_root

from tensorrt_llm import MultimodalEncoder
from tensorrt_llm._torch.disaggregation.encoder_output import (
    release_encoder_exports, release_encoder_result, take_encoder_exports)
from tensorrt_llm._torch.models.modeling_qwen2vl import Qwen2_5_VLModel
from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VLModelBase
from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm.inputs import TextPrompt, default_multimodal_input_loader
from tensorrt_llm.inputs.multimodal import apply_mm_hashes
from tensorrt_llm.inputs.multimodal_data import VideoData
from tensorrt_llm.llmapi import (CacheTransceiverConfig, CompletionOutput,
                                 DisaggregatedParams, KvCacheConfig)
from tensorrt_llm.llmapi.llm import LLM, SamplingParams

test_data_root = Path(
    os.path.join(llm_models_root(), "multimodals", "test_data"))
example_images = [
    str(test_data_root / "seashore.png"),
    str(test_data_root / "inpaint.png"),
    str(test_data_root / "61.jpg"),
]

_QWEN_3_VL_DIR = llm_models_root() / "Qwen3" / "Qwen3-VL-2B-Instruct"
_QWEN_3_VL_30B_A3B_FP8_DIR = llm_models_root(
) / "Qwen3" / "Qwen3-VL-30B-A3B-Instruct-FP8"
_QWEN_2_5_VL_3B_DIR = llm_models_root() / "Qwen2.5-VL-3B-Instruct"

_FAKE_QWEN3_VL_30B_A3B_FP8_SENTINEL = "qwen3_vl_30b_a3b_fp8_fake"
_FAKE_CHECKPOINT_MARKER = ".tllm_fake_checkpoint"
_MAX_MODEL_INIT_WORKERS = 3


def _instantiate_models(*initializers):
    if not initializers:
        return ()
    # Any test in this file builds at most a prefill LLM, a decode LLM, and a multimodal encoder, so cap workers at 3.
    with ThreadPoolExecutor(max_workers=min(_MAX_MODEL_INIT_WORKERS,
                                            len(initializers))) as executor:
        futures = [executor.submit(init) for init in initializers]
    # ThreadPoolExecutor.__exit__ waits for every future; all are done by here.
    if all(f.exception() is None for f in futures):
        return tuple(f.result() for f in futures)
    # One or more constructors failed: release any already-built LLM workers before surfacing the error.
    for f in futures:
        if f.exception() is not None:
            continue
        shutdown = getattr(f.result(), "shutdown", None)
        if shutdown is not None:
            with suppress(Exception):
                shutdown()
    raise next(f.exception() for f in futures if f.exception() is not None)


def _create_llm(
    model_dir: Path,
    pd_disagg: bool,
    disable_overlap_scheduler: bool = False,
) -> LLM:
    cache_transceiver_cfg = CacheTransceiverConfig(
        backend="DEFAULT") if pd_disagg else None
    kv_cache_config = KvCacheConfig(
        enable_block_reuse=False,  # Disable for output 1:1 matching check
        free_gpu_memory_fraction=0.2,
    )
    return LLM(
        model=model_dir,
        backend='pytorch',
        kv_cache_config=kv_cache_config,
        moe_config=fp8_block_scales_moe_config(),
        trust_remote_code=True,
        cache_transceiver_config=cache_transceiver_cfg,
        disable_overlap_scheduler=disable_overlap_scheduler,
        max_batch_size=1,  # fix batch size to reduce non-determinism in tests
        **_get_fake_checkpoint_kwargs(model_dir),
    )


def _create_llm_initializers(model_dir: Path, pd_disagg: bool):
    initializers = [
        functools.partial(_create_llm,
                          model_dir,
                          pd_disagg,
                          disable_overlap_scheduler=pd_disagg)
    ]
    if pd_disagg:
        initializers.append(functools.partial(_create_llm, model_dir,
                                              pd_disagg))
    return initializers


def _create_mm_disagg_llm(
    model_dir: Path,
    enable_block_reuse: bool,
    disable_overlap_scheduler: bool = False,
    force_kv_cache_manager_v2: bool = False,
) -> LLM:
    kv_cache_kwargs = {
        "enable_block_reuse": enable_block_reuse,
        "free_gpu_memory_fraction": 0.2,
    }
    if enable_block_reuse:
        kv_cache_kwargs["event_buffer_max_size"] = 1024
    if force_kv_cache_manager_v2:
        kv_cache_kwargs["use_kv_cache_manager_v2"] = True

    kv_cache_config = KvCacheConfig(**kv_cache_kwargs)
    if force_kv_cache_manager_v2:
        cache_transceiver_cfg = CacheTransceiverConfig(
            backend="NIXL",
            transceiver_runtime="PYTHON",
        )
    else:
        cache_transceiver_cfg = CacheTransceiverConfig(backend="DEFAULT")
    return LLM(model=model_dir,
               kv_cache_config=kv_cache_config,
               trust_remote_code=True,
               cache_transceiver_config=cache_transceiver_cfg,
               disable_overlap_scheduler=disable_overlap_scheduler,
               max_batch_size=1)


def _get_encoder_max_batch_size(model_dir: Path) -> int:
    # Qwen3-VL vision encoders output different embeddings based on this value.
    # The test only passes with this set to 1.
    if (model_dir in [_QWEN_3_VL_DIR] or _is_fake_checkpoint(model_dir)):
        return 1
    return 3


# Unlike the other models, we cannot fit a multimodal encoder + 2 copies of the LLM on a single
# H100 GPU in CI. We therefore resort to creating a slimmed down version of the model with less
# layers.
def _get_fake_qwen3_vl_30b_a3b_config() -> dict:
    config_path = _QWEN_3_VL_30B_A3B_FP8_DIR / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Qwen3-VL-30B-A3B config not found: {config_path}")
    with open(config_path, "r") as f:
        config = json.load(f)
    config = copy.deepcopy(config)
    config["text_config"]["num_hidden_layers"] = 2
    return config


def _create_fake_qwen3_vl_30b_a3b_fp8_dir(
    tmp_path_factory: pytest.TempPathFactory,
    assets_dir: Path,
) -> Path:
    if not assets_dir.exists():
        raise FileNotFoundError(f"Base model dir not found: {assets_dir}")

    fake_dir = tmp_path_factory.mktemp("qwen3_vl_30b_a3b_fp8_fake")

    for item in assets_dir.iterdir():
        if item.name == "config.json":
            continue
        target = fake_dir / item.name
        if target.exists():
            continue
        os.symlink(item, target, target_is_directory=item.is_dir())

    config_path = fake_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(_get_fake_qwen3_vl_30b_a3b_config(), f, indent=2)

    (fake_dir /
     _FAKE_CHECKPOINT_MARKER).write_text("Synthetic checkpoint for CI tests.\n")
    return fake_dir


def _get_fake_checkpoint_kwargs(model_dir: Path) -> dict:
    if (model_dir / _FAKE_CHECKPOINT_MARKER).exists():
        return {"load_format": "dummy"}
    return {}


def _is_fake_checkpoint(model_dir: Path) -> bool:
    return (model_dir / _FAKE_CHECKPOINT_MARKER).exists()


@pytest.mark.parametrize(
    "prompts,expected_num_duplicates",
    [
        # Full reuse: same media + same prompts
        # All blocks are reused, thus no duplicates
        (["Describe the natural environment in the image."] * 2, 0),
        # Partial reuse: same media + different prompts
        # Prefix blocks are reused, thus 2 duplicates
        ([
            "Describe the natural environment in the image.",
            "What objects can you see in the image?",
            "Describe the weather in the image.",
        ], 2),
    ])
def test_kv_event_mm_keys_with_reuse(prompts, expected_num_duplicates):
    """Test mm_keys in KV cache events with cache reuse scenarios.

    This test verifies:
    1. KV cache events contain mm_keys for multimodal blocks
    2. mm_keys have the expected structure (hash + start_offset)
    3. Cache reuse behavior based on media and prompts:
       - Same media + same prompts: full reuse (0 duplicate offsets)
       - Same media + different prompts: partial reuse (prefix blocks reused)
    """
    encoder_model_dir = _QWEN_3_VL_DIR

    max_tokens = 16
    free_gpu_memory_fraction = 0.2

    # Use same image for all prompts
    media = [example_images[0]] * len(prompts)

    sampling_params = SamplingParams(max_tokens=max_tokens)
    kv_cache_config = KvCacheConfig(
        enable_block_reuse=True,
        free_gpu_memory_fraction=free_gpu_memory_fraction,
        event_buffer_max_size=1024,  # Enable KV cache events
        use_kv_cache_manager_v2=True,
    )
    moe_config = fp8_block_scales_moe_config()

    llm = LLM(model=encoder_model_dir,
              backend='pytorch',
              kv_cache_config=kv_cache_config,
              moe_config=moe_config,
              max_batch_size=1)

    inputs = _load_inputs(llm, prompts, media)

    with llm:
        # Generate for each input separately to test KV cache reuse
        for inp in inputs:
            _ = llm.generate([inp], sampling_params=sampling_params)

        time.sleep(0.5)  # Wait for events to be dispatched
        events = llm.get_kv_cache_events(10)

    # Extract mm_keys offsets from stored events
    mm_keys_offsets = []
    for event in events:
        if event and event.get("data", {}).get("type") == "stored":
            for block in event["data"].get("blocks", []):
                if block.get("mm_keys"):
                    for mm_key in block["mm_keys"]:
                        assert "hash" in mm_key, "mm_key should have 'hash' field"
                        assert "start_offset" in mm_key, "mm_key should have 'start_offset' field"
                        mm_keys_offsets.append(mm_key["start_offset"])

    num_duplicates = len(mm_keys_offsets) - len(set(mm_keys_offsets))
    assert num_duplicates == expected_num_duplicates, (
        f"Expected {expected_num_duplicates} duplicate mm_keys offsets, "
        f"got {num_duplicates}. Offsets: {mm_keys_offsets}")


@pytest.mark.threadleak(enabled=False)
def test_attached_embeddings_reuse_only_identical_embeddings() -> None:
    """Prompts that differ only in their attached image embeddings must not
    share image KV blocks, while an identical request still reuses them."""
    with open(_QWEN_3_VL_DIR / "config.json") as f:
        config = json.load(f)
    # Random rows stand in for encoder output: the prompt layout depends only
    # on their shape and grid, and the two images differ only in content.
    width = config["text_config"]["hidden_size"] * (
        1 + len(config["vision_config"]["deepstack_visual_indexes"]))
    side = 16 * config["vision_config"]["spatial_merge_size"]
    generator = torch.Generator().manual_seed(0)
    embeddings = [{
        "mm_embeddings":
        torch.randn(256, width, generator=generator).to(torch.bfloat16).cuda(),
        "image_grid_thw": [1, side, side],
    } for _ in range(2)]
    kv_cache_config = KvCacheConfig(
        enable_block_reuse=True,
        free_gpu_memory_fraction=0.2,
        use_kv_cache_manager_v2=True,
    )
    with LLM(model=_QWEN_3_VL_DIR,
             kv_cache_config=kv_cache_config,
             max_batch_size=1) as llm:
        first, second = _load_inputs(llm, ["Describe the image."] * 2,
                                     media=None,
                                     mm_embeddings=embeddings)
        sampling_params = SamplingParams(max_tokens=16)
        llm.generate([first], sampling_params=sampling_params)
        second_after_first = llm.generate([second],
                                          sampling_params=sampling_params)[0]
        first_again = llm.generate([first], sampling_params=sampling_params)[0]
        tokens_per_block = llm.args.kv_cache_config.tokens_per_block

    prompt_token_ids = list(first_again.prompt_token_ids)
    assert list(second_after_first.prompt_token_ids) == prompt_token_ids
    first_image_token = prompt_token_ids.index(config["image_token_id"])
    assert second_after_first.cached_tokens <= first_image_token
    reusable_tokens = (len(prompt_token_ids) -
                       1) // tokens_per_block * tokens_per_block
    assert first_again.cached_tokens >= reusable_tokens


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_attached_embedding_digest_does_not_depend_on_device(
        dtype: torch.dtype) -> None:
    """A CUDA embedding hashes through a host copy to the CPU digest."""
    embedding = torch.arange(24, dtype=torch.float32).reshape(4, 6).to(dtype)

    on_cuda = apply_mm_hashes({"image": [embedding.cuda()]}).hashes
    on_cpu = apply_mm_hashes({"image": [embedding]}).hashes

    assert on_cuda == on_cpu


@pytest.mark.parametrize("model_cls", [Qwen2_5_VLModel, Qwen3VLModelBase])
def test_device_prompt_positions_are_bounded_at_admission(
        model_cls: type) -> None:
    """Positions handed over on the device are checked like host positions."""
    model = object.__new__(model_cls)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(text_config=SimpleNamespace(
        max_position_embeddings=1000))
    positions = torch.zeros(3, 1, 4, dtype=torch.long, device="cuda")

    def request(highest: int, generation_only: bool = False) -> SimpleNamespace:
        """A request whose prompt positions reach ``highest``."""
        positions[:, :, -1] = highest
        return SimpleNamespace(is_generation_only_request=generation_only,
                               py_multimodal_data={
                                   "mrope_config": {
                                       "mrope_position_ids": positions
                                   }
                               })

    model.validate_request(request(999))
    with pytest.raises(ValueError, match="outside the model's rotary table"):
        model.validate_request(request(1000))
    # Its prefill worker checked a generation-only request.
    model.validate_request(request(1000, generation_only=True))


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(_QWEN_3_VL_DIR, id="qwen3_vl_2b"),
        pytest.param(_FAKE_QWEN3_VL_30B_A3B_FP8_SENTINEL,
                     id="qwen3_30b_a3b_fp8"),
    ],
)
def model_dir(request, tmp_path_factory: pytest.TempPathFactory) -> Path:
    if request.param == _FAKE_QWEN3_VL_30B_A3B_FP8_SENTINEL:
        return _create_fake_qwen3_vl_30b_a3b_fp8_dir(tmp_path_factory,
                                                     _QWEN_3_VL_DIR)
    return request.param


def _expected_mm_event_hashes(inp: TextPrompt,
                              use_kv_cache_manager_v2: bool) -> set[str]:
    """Return item digests for V2 events and optional UUID labels for V1."""
    result = apply_mm_hashes(inp["multi_modal_data"],
                             inp.get("multi_modal_uuids"))
    expected = set()
    for modality, hashes in result.hashes.items():
        uuids = result.uuids[modality] if result.uuids is not None else None
        for index, digest in enumerate(hashes):
            uuid = uuids[index] if uuids is not None else None
            expected.add(
                digest if use_kv_cache_manager_v2 or uuid is None else uuid)
    return expected


@pytest.mark.parametrize("use_kv_cache_manager_v2", [False, True])
@pytest.mark.parametrize("use_uuids", [False, True])
def test_kv_event_mm_keys_with_uuid(use_uuids, use_kv_cache_manager_v2):
    """V2 emits digest plus UUID; V1 preserves the UUID as its hash label."""
    encoder_model_dir = _QWEN_3_VL_DIR

    max_tokens = 16
    free_gpu_memory_fraction = 0.2

    # Use different images to generate different prompts
    prompts = ["Describe the natural environment in the image."]
    media = [example_images[0]]

    # Define UUIDs if testing with them
    test_uuid = "my-test-image-uuid-12345"

    sampling_params = SamplingParams(max_tokens=max_tokens)
    kv_cache_config = KvCacheConfig(
        enable_block_reuse=True,
        free_gpu_memory_fraction=free_gpu_memory_fraction,
        event_buffer_max_size=1024,
        use_kv_cache_manager_v2=use_kv_cache_manager_v2,
    )

    llm = LLM(model=encoder_model_dir,
              backend='pytorch',
              kv_cache_config=kv_cache_config,
              max_batch_size=1)

    # Load inputs with or without UUIDs
    if use_uuids:
        # Create inputs with multi_modal_uuids
        inputs = _load_inputs_with_uuids(llm, prompts, media, [test_uuid])
    else:
        inputs = _load_inputs(llm, prompts, media)

    expected_hashes = set().union(*[
        _expected_mm_event_hashes(inp, use_kv_cache_manager_v2)
        for inp in inputs
    ])

    with llm:
        for inp in inputs:
            _ = llm.generate([inp], sampling_params=sampling_params)

        # Wait for KV cache events to be dispatched asynchronously
        time.sleep(0.5)
        events = llm.get_kv_cache_events(50)

    # Extract mm_keys from stored events
    mm_keys_found = []
    for event in events:
        if event and event.get("data", {}).get("type") == "stored":
            for block in event["data"].get("blocks", []):
                mm_keys_found.extend(block.get("mm_keys", []))

    # Verify mm_keys were found (multimodal model should have them)
    assert len(mm_keys_found) > 0, "Expected mm_keys in stored events"

    assert {mm_key["hash"] for mm_key in mm_keys_found} == expected_hashes
    expected_uuids = {test_uuid
                      } if use_uuids and use_kv_cache_manager_v2 else set()
    assert {mm_key["uuid"]
            for mm_key in mm_keys_found if "uuid" in mm_key} == expected_uuids


def _load_inputs_with_uuids(llm: LLM, prompts, media, uuids):
    """Load inputs with multi_modal_uuids for testing.

    This function uses the same processing pipeline as _load_inputs but adds
    multi_modal_uuids to the processed inputs.
    """
    # Use the standard loader to get properly processed inputs with image tokens
    inputs = _load_inputs(llm, prompts, media)

    # Add multi_modal_uuids to the processed inputs
    for inp, uuid in zip(inputs, uuids):
        inp["multi_modal_uuids"] = {"image": [uuid]}

    return inputs


@pytest.mark.parametrize("use_kv_cache_manager_v2", [False, True])
@pytest.mark.parametrize("uuids", [
    ["custom-uuid-first", None],
    ["uuid-img-a", "uuid-img-b"],
    [None, None],
])
def test_kv_event_mm_keys_with_partial_uuids(uuids, use_kv_cache_manager_v2):
    """Check each item's event identity when only some items have UUIDs."""
    encoder_model_dir = _QWEN_3_VL_DIR

    max_tokens = 16
    free_gpu_memory_fraction = 0.2

    # Two different images with potentially mixed UUIDs
    prompt = "Describe both images in detail."
    images = [example_images[0], example_images[1]]

    sampling_params = SamplingParams(max_tokens=max_tokens)
    kv_cache_config = KvCacheConfig(
        enable_block_reuse=True,
        free_gpu_memory_fraction=free_gpu_memory_fraction,
        event_buffer_max_size=1024,
        use_kv_cache_manager_v2=use_kv_cache_manager_v2,
    )

    llm = LLM(model=encoder_model_dir,
              backend='pytorch',
              kv_cache_config=kv_cache_config,
              max_batch_size=1)

    # Load input using the multimodal input loader directly for multiple images per prompt
    config_path = os.path.join(llm._hf_model_dir, 'config.json')
    with open(config_path, 'r') as f:
        model_config = json.load(f)
    model_type = model_config['model_type']

    inputs = default_multimodal_input_loader(tokenizer=llm.tokenizer,
                                             model_dir=llm._hf_model_dir,
                                             model_type=model_type,
                                             modality="multiple_image",
                                             prompts=[prompt],
                                             media=[images],
                                             image_data_format="pt")

    # Add multi_modal_uuids to the processed input
    inputs[0]["multi_modal_uuids"] = {"image": uuids}
    inp = inputs[0]
    expected_hashes = _expected_mm_event_hashes(inp, use_kv_cache_manager_v2)

    with llm:
        _ = llm.generate([inp], sampling_params=sampling_params)

        # Wait for KV cache events to be dispatched asynchronously
        time.sleep(0.5)
        events = llm.get_kv_cache_events(50)

    # Collect all unique mm_key hashes from stored events
    mm_key_hashes = set()
    mm_key_uuids = set()
    for event in events:
        if event and event.get("data", {}).get("type") == "stored":
            for block in event["data"].get("blocks", []):
                if block.get("mm_keys"):
                    for mm_key in block["mm_keys"]:
                        mm_key_hashes.add(mm_key["hash"])
                        if "uuid" in mm_key:
                            mm_key_uuids.add(mm_key["uuid"])

    # Verify we got mm_keys
    assert len(mm_key_hashes) > 0, "Expected mm_keys in stored events"

    assert mm_key_hashes == expected_hashes
    assert mm_key_uuids == ({uuid
                             for uuid in uuids if uuid is not None}
                            if use_kv_cache_manager_v2 else set())


@pytest.mark.parametrize("use_kv_cache_manager_v2", [False, True])
def test_kv_event_mm_keys_with_uuid_multiple_prompts(use_kv_cache_manager_v2):
    """Check MM event identities across multiple requests with distinct UUIDs."""
    encoder_model_dir = _QWEN_3_VL_DIR

    max_tokens = 16
    free_gpu_memory_fraction = 0.2

    # Multiple prompts, each with its own image and UUID
    prompts = [
        "Describe the natural environment in the image.",
        "What objects can you see in the image?",
        "Describe the weather in the image.",
    ]
    media = [example_images[0], example_images[1], example_images[2]]
    uuids = ["uuid-image-seashore", "uuid-image-inpaint", "uuid-image-61"]

    sampling_params = SamplingParams(max_tokens=max_tokens)
    kv_cache_config = KvCacheConfig(
        enable_block_reuse=True,
        free_gpu_memory_fraction=free_gpu_memory_fraction,
        event_buffer_max_size=2048,
        use_kv_cache_manager_v2=use_kv_cache_manager_v2,
    )

    llm = LLM(model=encoder_model_dir,
              backend='pytorch',
              kv_cache_config=kv_cache_config,
              max_batch_size=1)

    # Load inputs with UUIDs for each prompt
    inputs = _load_inputs(llm, prompts, media)

    # Add multi_modal_uuids to each input
    for inp, uuid in zip(inputs, uuids):
        inp["multi_modal_uuids"] = {"image": [uuid]}

    expected_hashes = set().union(*[
        _expected_mm_event_hashes(inp, use_kv_cache_manager_v2)
        for inp in inputs
    ])

    with llm:
        # Generate for each input separately
        for inp in inputs:
            _ = llm.generate([inp], sampling_params=sampling_params)

        # Wait for KV cache events to be dispatched asynchronously
        time.sleep(0.5)
        events = llm.get_kv_cache_events(50)

    # Collect all unique mm_key hashes from stored events
    mm_key_hashes = set()
    mm_key_uuids = set()
    for event in events:
        if event and event.get("data", {}).get("type") == "stored":
            for block in event["data"].get("blocks", []):
                if block.get("mm_keys"):
                    for mm_key in block["mm_keys"]:
                        mm_key_hashes.add(mm_key["hash"])
                        if "uuid" in mm_key:
                            mm_key_uuids.add(mm_key["uuid"])

    # Verify we got mm_keys
    assert len(mm_key_hashes) > 0, "Expected mm_keys in stored events"

    assert mm_key_hashes == expected_hashes
    assert mm_key_uuids == (set(uuids) if use_kv_cache_manager_v2 else set())


@pytest.mark.parametrize("use_kv_cache_manager_v2", [False, True])
def test_kv_event_mm_keys_with_very_long_uuid(use_kv_cache_manager_v2):
    """Long UUIDs remain intact in V1 labels and V2 UUID fields."""
    encoder_model_dir = _QWEN_3_VL_DIR

    max_tokens = 16
    free_gpu_memory_fraction = 0.2

    prompt = "Describe the natural environment in the image."

    # Create UUIDs of varying lengths, including very long ones
    # Normal UUID (36 chars): standard format
    # Medium UUID (80 chars): exceeds 64-byte hash representation
    # Very long UUID (200+ chars): stress test for string handling
    long_uuid_80 = "sku-product-image-" + "a" * 62  # 80 chars total
    very_long_uuid_200 = (
        "enterprise-asset-management-system/region/us-east-1/bucket/media-assets/"
        "category/electronics/subcategory/smartphones/brand/example-brand/"
        "product-line/flagship-series/sku/SKU-2024-FLAGSHIP-PRO-MAX-256GB-MIDNIGHT-BLACK"
    )  # ~200 chars

    # Use 2 images with different long UUIDs
    images = [example_images[0], example_images[1]]
    uuids = [long_uuid_80, very_long_uuid_200]

    sampling_params = SamplingParams(max_tokens=max_tokens)
    kv_cache_config = KvCacheConfig(
        enable_block_reuse=True,
        free_gpu_memory_fraction=free_gpu_memory_fraction,
        event_buffer_max_size=1024,
        use_kv_cache_manager_v2=use_kv_cache_manager_v2,
    )

    llm = LLM(model=encoder_model_dir,
              backend='pytorch',
              kv_cache_config=kv_cache_config,
              max_batch_size=1)

    # Load input using the multimodal input loader for multiple images
    config_path = os.path.join(llm._hf_model_dir, 'config.json')
    with open(config_path, 'r') as f:
        model_config = json.load(f)
    model_type = model_config['model_type']

    inputs = default_multimodal_input_loader(tokenizer=llm.tokenizer,
                                             model_dir=llm._hf_model_dir,
                                             model_type=model_type,
                                             modality="multiple_image",
                                             prompts=[prompt],
                                             media=[images],
                                             image_data_format="pt")

    # Add very long UUIDs
    inputs[0]["multi_modal_uuids"] = {"image": uuids}
    inp = inputs[0]
    expected_hashes = _expected_mm_event_hashes(inp, use_kv_cache_manager_v2)

    with llm:
        _ = llm.generate([inp], sampling_params=sampling_params)

        # Wait for KV cache events to be dispatched asynchronously
        time.sleep(0.5)
        events = llm.get_kv_cache_events(50)

    # Collect all unique mm_key hashes from stored events
    mm_key_hashes = set()
    mm_key_uuids = set()
    for event in events:
        if event and event.get("data", {}).get("type") == "stored":
            for block in event["data"].get("blocks", []):
                if block.get("mm_keys"):
                    for mm_key in block["mm_keys"]:
                        mm_key_hashes.add(mm_key["hash"])
                        if "uuid" in mm_key:
                            mm_key_uuids.add(mm_key["uuid"])

    # Verify we got mm_keys
    assert len(mm_key_hashes) > 0, "Expected mm_keys in stored events"

    assert mm_key_hashes == expected_hashes
    assert mm_key_uuids == (set(uuids) if use_kv_cache_manager_v2 else set())


@pytest.fixture(scope="module",
                params=[
                    pytest.param(False, id="no_pd_disagg"),
                    pytest.param(True, id="pd_disagg"),
                ])
def pd_disagg(request) -> bool:
    return request.param


@pytest.fixture(scope="module")
def llms(model_dir: Path,
         pd_disagg: bool) -> Generator[tuple[LLM, LLM | None], None, None]:
    """Get LLM for prefill and, if disagg, separate LLM for decode."""
    instances = _instantiate_models(
        *_create_llm_initializers(model_dir, pd_disagg))
    llm = instances[0]
    llm_decode = instances[1] if pd_disagg else None
    with ExitStack() as stack:
        stack.enter_context(llm)
        if llm_decode is not None:
            stack.enter_context(llm_decode)
        yield (llm, llm_decode)


@pytest.fixture(scope="module")
def llms_and_encoder(
    model_dir: Path,
    pd_disagg: bool,
) -> Generator[tuple[tuple[LLM, LLM | None], MultimodalEncoder], None, None]:
    """Get LLM instances and a multimodal encoder, initialized in parallel."""
    # Several tests need these instances live together; building them as one fixture lets setup overlap.
    encoder_max_batch_size = _get_encoder_max_batch_size(model_dir)
    initializers = _create_llm_initializers(model_dir, pd_disagg)
    initializers.append(
        functools.partial(
            MultimodalEncoder,
            model=model_dir,
            max_batch_size=encoder_max_batch_size,
            **_get_fake_checkpoint_kwargs(model_dir),
        ))
    instances = _instantiate_models(*initializers)
    llm = instances[0]
    llm_decode = instances[1] if pd_disagg else None
    encoder = instances[-1]

    with ExitStack() as stack:
        stack.enter_context(llm)
        if llm_decode is not None:
            stack.enter_context(llm_decode)
        stack.enter_context(encoder)
        yield (llm, llm_decode), encoder


@pytest.fixture(scope="module")
def llm_and_chunked_llm(
    model_dir: Path,
    pd_disagg: bool,
) -> Generator[tuple[LLM, LLM], None, None]:
    """Get the baseline LLM and a chunked-prefill LLM, initialized in parallel."""
    assert not pd_disagg

    # Use a separate engine so chunked-prefill settings cannot affect the baseline reference LLM.
    create_chunked_llm = functools.partial(
        LLM,
        model=model_dir,
        backend="pytorch",
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False,
            free_gpu_memory_fraction=0.2,
        ),
        moe_config=fp8_block_scales_moe_config(),
        trust_remote_code=True,
        max_batch_size=1,
        enable_chunked_prefill=True,
        max_num_tokens=256,
        **_get_fake_checkpoint_kwargs(model_dir),
    )

    llm, chunked_llm = _instantiate_models(
        _create_llm_initializers(model_dir, pd_disagg)[0],
        create_chunked_llm,
    )

    with llm, chunked_llm:
        yield llm, chunked_llm


def _load_inputs(llm: LLM, prompts, media, mm_embeddings=None):
    # Load model configuration
    config_path = os.path.join(llm._hf_model_dir, 'config.json')
    assert os.path.exists(
        config_path), f"Model config not found at {config_path}"

    with open(config_path, 'r') as f:
        model_config = json.load(f)
    model_type = model_config['model_type']

    # Prepare multimodal inputs
    inputs = default_multimodal_input_loader(tokenizer=llm.tokenizer,
                                             model_dir=llm._hf_model_dir,
                                             model_type=model_type,
                                             modality="image",
                                             prompts=prompts,
                                             media=media,
                                             mm_embeddings=mm_embeddings,
                                             image_data_format="pt")
    # Validate inputs structure
    assert len(inputs) == len(
        prompts), f"Expected {len(prompts)} inputs, got {len(inputs)}"
    return inputs


def _assert_handles_are_different(x: dict | None, y: dict | None) -> None:
    # Helper function for checking that two SharedTensorContainer dict representations of the same
    # underlying data are different. Certain metadata should stay the same (basically those describing
    # the tensor's contents), while others should actually differ (those pertaining to the underlying
    # storage).
    matching_keys = [
        "device_uuid",
        "dtype",
        "event_sync_required",
        "method_key",
        "requires_grad",
        # NOTE: this assumes the workers are on the same physical device, which is the case in
        # the tests in this file since `LLM` API does not expose a way to select the device ID.
        "storage_device",
        "storage_size_bytes",
        "tensor_offset",
        "tensor_size",
        "tensor_stride",
    ]
    optional_matching_keys = [
        "host_id",
    ]

    different_keys = [
        "event_handle",
        "ref_counter_handle",
        "ref_counter_offset",
        "storage_handle",
        "storage_offset_bytes",
    ]

    required_keys = set(matching_keys + different_keys)
    assert x.keys() == y.keys()
    assert required_keys <= x.keys(
    ) <= required_keys | set(optional_matching_keys)

    for key in matching_keys:
        assert x[key] == y[key]
    for key in optional_matching_keys:
        if key in x:
            assert x[key] == y[key]
    for key in different_keys:
        assert x[key] != y[key]


@pytest.mark.threadleak(enabled=False)
def test_single_request_chat_multiple_images(
    pd_disagg: bool,
    llms_and_encoder: tuple[tuple[LLM, LLM | None], MultimodalEncoder],
):
    """Test processing a single request with multiple images.

    This test verifies that encoder (pass mm_embeddings) + LLM API produces identical
    results to standard llm generation (pass raw image) by comparing outputs.
    """
    (llm, llm_decode), encoder = llms_and_encoder

    # Test configuration
    max_tokens = 64

    # Test data - OpenAI chat completion format
    prompts = ["Compare these 2 images."]
    media = [example_images[0], example_images[1]]

    # Sampling configuration
    sampling_params = SamplingParams(max_tokens=max_tokens)

    # Prepare multimodal inputs
    inputs = _load_inputs(llm, prompts, media)

    # Generate reference output with raw multimodal inputs
    outputs_ref = llm.generate(inputs, sampling_params=sampling_params)

    # Validate reference outputs
    assert outputs_ref is not None, "Reference generation returned None"
    assert len(outputs_ref) == len(
        prompts
    ), f"Expected {len(prompts)} reference outputs, got {len(outputs_ref)}"
    for i, output in enumerate(outputs_ref):
        assert len(
            output.outputs
        ) > 0, f"Reference generation has no output text for input {i}"

    # Prepare inputs for llm (pass mm_embeddings)
    # Process multimodal data using encoder (pass mm_embeddings)
    encoder_outputs = encoder.generate(inputs)

    # Generate output using llm (pass mm_embeddings)
    ep_disaggregated_params = encoder_outputs[0].disaggregated_params

    assert ep_disaggregated_params is not None, "Encoder output disaggregated params is None"
    ep_disaggregated_params.request_type = "context_and_generation" if not pd_disagg else "context_only"

    outputs = llm.generate(inputs,
                           sampling_params=sampling_params,
                           disaggregated_params=ep_disaggregated_params)

    if pd_disagg:
        # Generation using llm_decode
        assert len(outputs) == 1
        pd_disaggregated_params = outputs[0].disaggregated_params

        ep_handle = ep_disaggregated_params.mrope_position_ids_handle
        pd_handle = pd_disaggregated_params.mrope_position_ids_handle
        assert type(ep_handle) is type(pd_handle)
        if ep_handle is not None:
            _assert_handles_are_different(ep_handle, pd_handle)
        pd_disaggregated_params.request_type = "generation_only"
        sampling_params = SamplingParams(max_tokens=max_tokens)
        # remove multimodal data from input as decoder worker doesn't need it
        inputs[0]['multi_modal_data'] = None
        # use prompt token ids from encoder output
        inputs[0]['prompt_token_ids'] = outputs[0].prompt_token_ids

        outputs = llm_decode.generate(
            inputs,
            sampling_params=sampling_params,
            disaggregated_params=pd_disaggregated_params)

    # Validate outputs
    assert len(outputs) == len(
        prompts), f"Expected {len(prompts)} outputs, got {len(outputs)}"
    for i, output in enumerate(outputs):
        assert len(
            output.outputs) > 0, f"generation has no output text for input {i}"

    # Compare outputs - they should match exactly
    assert len(outputs_ref) == len(
        outputs
    ), f"Number of outputs don't match: {len(outputs_ref)} vs {len(outputs)}"

    for i, (ref_output, test_output) in enumerate(zip(outputs_ref, outputs)):
        # Cannot compare prompts as decoder worker would void it
        #assert ref_output.prompt == test_output.prompt, \
        #    f"Prompts don't match for output {i}:\nReference: {ref_output.prompt!r}\nTest: {test_output.prompt!r}"

        # Compare number of generated outputs
        assert len(ref_output.outputs) == len(test_output.outputs), \
            f"Number of generated outputs don't match for output {i}: {len(ref_output.outputs)} vs {len(test_output.outputs)}"

        # Compare generated text and other attributes
        for j, (ref_gen, test_gen) in enumerate(
                zip(ref_output.outputs, test_output.outputs)):
            assert ref_gen.text == test_gen.text, \
                f"Generated text doesn't match for output {i}, generation {j}:\nReference: {ref_gen.text!r}\nTest: {test_gen.text!r}"

            # Compare token IDs if available
            if hasattr(ref_gen, 'token_ids') and hasattr(test_gen, 'token_ids'):
                assert ref_gen.token_ids == test_gen.token_ids, \
                    f"Token IDs don't match for output {i}, generation {j}"

            # Compare log probabilities if available
            if hasattr(ref_gen, 'logprobs') and hasattr(test_gen, 'logprobs'):
                assert ref_gen.logprobs == test_gen.logprobs, \
                    f"Log probabilities don't match for output {i}, generation {j}"


@pytest.mark.parametrize("model_dir", [pytest.param(_QWEN_3_VL_DIR)],
                         indirect=True)
@pytest.mark.parametrize("pd_disagg", [False], indirect=True)
@pytest.mark.parametrize("frame_counts", [(8, ), (40, ), (8, 8)])
@pytest.mark.threadleak(enabled=False)
def test_video_encoder_handoff_preserves_timestamps(llms_and_encoder,
                                                    frame_counts):
    """E/PD must consume the same timestamped prompt as aggregated inference."""
    (llm, _), encoder = llms_and_encoder
    videos = []
    for count in frame_counts:
        indices = np.linspace(0, 239, count).astype(int).tolist()
        frames = []
        for index in indices:
            frame = np.zeros((224, 224, 3), dtype=np.uint8)
            frame[:, :, 0 if index < 120 else 2] = 255
            frames.append(frame)
        videos.append(
            VideoData(frames=frames,
                      metadata={
                          "fps": 24.0,
                          "total_num_frames": 240,
                          "duration": 10.0,
                          "frames_indices": indices,
                      }))
    prompt = llm.tokenizer.apply_chat_template(
        [{
            "role":
            "user",
            "content": [
                *({
                    "type": "video"
                } for _ in videos),
                {
                    "type": "text",
                    "text": "Describe the events and their times in seconds."
                },
            ]
        }],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = {
        "prompt": prompt,
        "multi_modal_data": {
            "video": videos
        },
        "mm_processor_kwargs": {
            "do_sample_frames": False
        }
    }
    sampling = SamplingParams(temperature=0, top_k=1, max_tokens=64)
    reference = llm.generate_async(copy.deepcopy(inputs),
                                   sampling_params=sampling).result()
    encoded = encoder.generate_async(copy.deepcopy(inputs)).result()
    handoff = encoded.disaggregated_params
    # Prefill owns the handoff's exports once it is submitted; until then a
    # failure releases them here.
    try:
        assert handoff.multimodal_input_layout.prompt_token_ids == reference.prompt_token_ids
        assert handoff.mrope_position_ids_handle["tensor_size"][-1] == len(
            reference.prompt_token_ids)
        # A second encode keeps the handoff below opened only by prefill.
        _check_exported_mrope(llm, encoder, inputs)
        # Exercise a wire round trip without resending the raw video to prefill.
        handoff = DisaggregatedParams(
            **json.loads(json.dumps(dataclasses.asdict(handoff))))
    except BaseException:
        release_encoder_result(encoded)
        raise
    handoff.request_type = "context_and_generation"
    output = llm.generate_async({
        "prompt": prompt
    },
                                sampling_params=sampling,
                                disaggregated_params=handoff).result()
    assert output.prompt_token_ids == reference.prompt_token_ids
    assert output.outputs[0].token_ids == reference.outputs[0].token_ids


def _synthetic_videos(frame_counts: tuple[int, ...]) -> list[VideoData]:
    """Red-then-blue clips sampled from a 240-frame, 24 fps source."""
    videos = []
    for count in frame_counts:
        indices = np.linspace(0, 239, count).astype(int).tolist()
        frames = []
        for index in indices:
            frame = np.zeros((224, 224, 3), dtype=np.uint8)
            frame[:, :, 0 if index < 120 else 2] = 255
            frames.append(frame)
        videos.append(
            VideoData(frames=frames,
                      metadata={
                          "fps": 24.0,
                          "total_num_frames": 240,
                          "duration": 10.0,
                          "frames_indices": indices,
                      }))
    return videos


def _video_inputs(llm: LLM, videos: list[VideoData]) -> dict:
    """Chat prompt with one placeholder per video, plus the raw videos."""
    # Older Qwen2.5-VL checkpoints ship a text-only tokenizer chat template;
    # the processor loads the multimodal one from chat_template.json.
    input_processor: Any = llm.input_processor
    prompt = input_processor.processor.apply_chat_template(
        [{
            "role":
            "user",
            "content": [
                *({
                    "type": "video"
                } for _ in videos),
                {
                    "type": "text",
                    "text": "Describe the events and their times in seconds."
                },
            ]
        }],
        tokenize=False,
        add_generation_prompt=True,
    )
    return {
        "prompt": prompt,
        "multi_modal_data": {
            "video": videos
        },
        "mm_processor_kwargs": {
            "do_sample_frames": False
        }
    }


def _check_exported_mrope(llm: LLM, encoder: MultimodalEncoder,
                          inputs: dict) -> None:
    """The encoder's exported MRoPE tensors equal the raw request's, value for value.

    Encodes `inputs` once more and releases every export it does not open.
    """
    embeddings, mrope = take_encoder_exports(
        encoder.generate_async(
            copy.deepcopy(inputs)).result().disaggregated_params)
    unopened = [*embeddings, *mrope]
    try:
        _, raw = llm.input_processor(copy.deepcopy(inputs), SamplingParams())
        for name, handle in zip(("mrope_position_ids", "mrope_position_deltas"),
                                mrope,
                                strict=True):
            view = SharedTensorContainer.from_dict(handle).get_local_view()
            unopened.remove(handle)
            values = view.cpu()
            expected = raw["multimodal_data"]["mrope_config"][name]
            assert values.tolist() == expected.tolist(), name
    finally:
        release_encoder_exports(unopened)


def _encoded_inputs(llm: LLM, encoder: MultimodalEncoder, inputs: dict) -> dict:
    """The same request with its media encoded by `encode_media`.

    Checks that the request gets the MRoPE positions of the raw one.
    """
    external = {
        "prompt":
        inputs["prompt"],
        "multi_modal_embeddings":
        encoder.encode_media(inputs["multi_modal_data"],
                             inputs.get("mm_processor_kwargs")),
    }
    processor: Any = llm.input_processor
    _, raw = processor(copy.deepcopy(inputs), SamplingParams())
    request = copy.deepcopy(external)
    _, attached = processor.attach_multimodal_embeddings(
        request, request["multi_modal_embeddings"], SamplingParams())
    for name in ("mrope_position_ids", "mrope_position_deltas"):
        expected = raw["multimodal_data"]["mrope_config"][name]
        actual = attached["multimodal_data"]["mrope_config"][name]
        assert actual.tolist() == expected.tolist(), name
    return external


# Qwen2.5-VL checkpoints leave frame sampling off, so only Qwen3-VL plans frames.
@pytest.mark.parametrize("model_dir, planned", [
    pytest.param(_QWEN_3_VL_DIR, False, id="delivered_frames-qwen3_vl"),
    pytest.param(_QWEN_3_VL_DIR, True, id="planned_frames-qwen3_vl"),
    pytest.param(_QWEN_2_5_VL_3B_DIR, False, id="delivered_frames-qwen2_5_vl"),
],
                         indirect=["model_dir"])
@pytest.mark.parametrize("pd_disagg", [False], indirect=True)
@pytest.mark.threadleak(enabled=False)
def test_external_video_embeddings_match_raw_video(llms_and_encoder: tuple[
    tuple[LLM, LLM | None], MultimodalEncoder], planned: bool) -> None:
    """Videos encoded by `encode_media` reproduce the raw request.

    A complete clip is resampled by the checkpoint's frame plan, which the
    exported timing must follow; a sparse clip keeps its delivered frames.
    """
    (llm, _), encoder = llms_and_encoder
    if planned:
        clip = np.zeros((48, 224, 224, 3), dtype=np.uint8)
        clip[24:, :, :, 2] = 255
        videos = [
            VideoData(frames=list(clip),
                      metadata={
                          "fps": 24.0,
                          "total_num_frames": 48,
                          "frames_indices": list(range(48)),
                      })
        ]
        inputs = _video_inputs(llm, videos)
        del inputs["mm_processor_kwargs"]
    else:
        inputs = _video_inputs(llm, _synthetic_videos((8, 12)))
    sampling = SamplingParams(temperature=0, top_k=1, max_tokens=48)
    reference = llm.generate_async(copy.deepcopy(inputs),
                                   sampling_params=sampling).result()

    external = _encoded_inputs(llm, encoder, inputs)
    _check_exported_mrope(llm, encoder, inputs)
    processor: Any = llm.input_processor
    if planned:
        # The checkpoint's plan samples fewer frames than were delivered.
        plan = processor.processor.video_processor
        frames = min(max(int(48 / 24.0 * plan.fps), plan.min_frames),
                     plan.max_frames, 48)
        assert frames != 48
        item = external["multi_modal_embeddings"]["video"][0]
        assert len(item["frames_indices"]) == frames
        assert item["video_grid_thw"][0] * plan.temporal_patch_size == frames
    for item in external["multi_modal_embeddings"]["video"]:
        assert item["mm_embeddings"].device.type == "cpu"
        # The host copy keeps the encoder's dtype.
        assert item["mm_embeddings"].dtype == processor.dtype
        assert item["encoder_identity"] == processor.encoder_identity
    output = llm.generate_async(external, sampling_params=sampling).result()
    assert output.prompt_token_ids == reference.prompt_token_ids
    assert output.outputs[0].token_ids == reference.outputs[0].token_ids
    # Inputs prepared from stamped items carry the identity to submission.
    prepared = llm.preprocess(copy.deepcopy(external))
    assert prepared.encoder_identity == processor.encoder_identity
    output = llm.generate_async(prepared, sampling_params=sampling).result()
    assert output.prompt_token_ids == reference.prompt_token_ids
    assert output.outputs[0].token_ids == reference.outputs[0].token_ids


@pytest.mark.parametrize("model_dir", [
    pytest.param(_QWEN_3_VL_DIR, id="qwen3_vl"),
    pytest.param(_QWEN_2_5_VL_3B_DIR, id="qwen2_5_vl"),
],
                         indirect=True)
@pytest.mark.parametrize("pd_disagg", [False], indirect=True)
@pytest.mark.threadleak(enabled=False)
def test_external_image_embeddings_match_raw_images(
        llms_and_encoder: tuple[tuple[LLM, LLM | None],
                                MultimodalEncoder]) -> None:
    """Images encoded by `encode_media` reproduce the raw request."""
    (llm, _), encoder = llms_and_encoder
    inputs = _load_inputs(llm, ["Compare these 2 images."],
                          [example_images[0], example_images[1]])[0]
    sampling = SamplingParams(temperature=0, top_k=1, max_tokens=48)
    reference = llm.generate_async(copy.deepcopy(inputs),
                                   sampling_params=sampling).result()

    external = _encoded_inputs(llm, encoder, inputs)
    assert len(external["multi_modal_embeddings"]["image"]) == 2
    output = llm.generate_async(external, sampling_params=sampling).result()
    assert output.prompt_token_ids == reference.prompt_token_ids
    assert output.outputs[0].token_ids == reference.outputs[0].token_ids


def _greedy_tokens_before_first_tie(output: CompletionOutput,
                                    min_margin: float = 0.25) -> list[int]:
    """Greedy tokens generated before the first top-2 logprob near-tie."""
    tokens = []
    for token, candidates in zip(output.token_ids, output.logprobs):
        assert isinstance(candidates, dict)
        best, runner_up = sorted((c.logprob for c in candidates.values()),
                                 reverse=True)[:2]
        if best - runner_up < min_margin:
            break
        tokens.append(token)
    return tokens


@pytest.fixture(scope="module")
def chunked_reuse_llm(model_dir: Path) -> Generator[LLM, None, None]:
    """Chunked prefill with small chunks and KV block reuse enabled."""
    with LLM(
            model=model_dir,
            backend="pytorch",
            kv_cache_config=KvCacheConfig(enable_block_reuse=True,
                                          free_gpu_memory_fraction=0.2),
            trust_remote_code=True,
            max_batch_size=1,
            enable_chunked_prefill=True,
            max_num_tokens=64,
            **_get_fake_checkpoint_kwargs(model_dir),
    ) as llm:
        yield llm


@pytest.mark.parametrize("model_dir", [pytest.param(_QWEN_3_VL_DIR)],
                         indirect=True)
@pytest.mark.parametrize("pd_disagg", [False], indirect=True)
@pytest.mark.threadleak(enabled=False)
def test_external_video_embeddings_chunked_prefill_and_reuse(
        llms_and_encoder: tuple[tuple[LLM, LLM | None], MultimodalEncoder],
        chunked_reuse_llm: LLM) -> None:
    """Chunked prefill and KV reuse key attached video by content.

    Small chunks split frame groups; a replay reuses the cached prompt; a
    different embedding with the identical prompt text reuses nothing past
    the text before the video.
    """
    (llm, _), encoder = llms_and_encoder
    videos = _synthetic_videos((8, ))
    inputs = _video_inputs(llm, videos)
    external = _encoded_inputs(llm, encoder, inputs)
    sampling = SamplingParams(temperature=0, top_k=1, max_tokens=32, logprobs=2)

    reference = chunked_reuse_llm.generate_async(
        copy.deepcopy(inputs), sampling_params=sampling).result()
    # 64-token chunks over a ~250-token prompt end inside frame groups.
    assert len(reference.prompt_token_ids) > 2 * 64
    first = chunked_reuse_llm.generate_async(copy.deepcopy(external),
                                             sampling_params=sampling).result()
    second = chunked_reuse_llm.generate_async(
        copy.deepcopy(external), sampling_params=sampling).result()

    assert first.prompt_token_ids == reference.prompt_token_ids
    # The answer's timestamps include exact bf16 ties between digits, which
    # either input may break differently; greedy tokens match up to the first.
    untied = _greedy_tokens_before_first_tie(reference.outputs[0])
    assert len(untied) >= 4
    assert first.outputs[0].token_ids[:len(untied)] == untied
    # KV before the first embedding slot does not depend on the video.
    text_prefix = reference.prompt_token_ids.index(
        llm.input_processor.config.video_token_id)
    # The replay reuses KV past the text before the video.
    assert second.cached_tokens > text_prefix
    assert second.outputs[0].token_ids[:len(untied)] == untied
    item = external["multi_modal_embeddings"]["video"][0]
    changed_content = copy.deepcopy(external)
    changed_content["multi_modal_embeddings"]["video"][0]["mm_embeddings"] = (
        item["mm_embeddings"] * 1.01)
    result = chunked_reuse_llm.generate_async(
        changed_content, sampling_params=sampling).result()
    assert result.prompt_token_ids == reference.prompt_token_ids
    assert result.cached_tokens <= text_prefix


@pytest.mark.parametrize("model_dir", [pytest.param(_QWEN_3_VL_DIR)],
                         indirect=True)
@pytest.mark.parametrize("pd_disagg", [True], indirect=True)
@pytest.mark.threadleak(enabled=False)
def test_pd_disagg_with_image_input(
    model_dir: Path,
    pd_disagg: bool,
    llms: tuple[LLM, LLM | None],
):
    """Test P/D disagg with image input."""
    llm, llm_decode = llms
    assert llm_decode is not None, "Disaggregated decode worker required."

    prompts = ["Describe the image."]
    media = [example_images[-1]]
    sampling_params = SamplingParams(max_tokens=32, temperature=0)

    # Reference outputs: use desired `max_tokens`.
    inputs = _load_inputs(llm, prompts, media)
    outputs_ref = llm.generate(inputs, sampling_params=sampling_params)
    assert outputs_ref is not None and len(outputs_ref) == len(prompts)

    # Prefill: `max_tokens=0`.
    prefill_disagg_params = DisaggregatedParams(request_type="context_only")
    outputs = llm.generate(inputs,
                           sampling_params=SamplingParams(max_tokens=0,
                                                          temperature=0),
                           disaggregated_params=prefill_disagg_params)
    assert len(outputs) == 1
    pd_disaggregated_params = outputs[0].disaggregated_params
    pd_disaggregated_params.request_type = "generation_only"

    # Decode: use desired `max_tokens`.
    decode_inputs = [{
        "prompt": inputs[0]["prompt"],
        "multi_modal_data": None,
        "prompt_token_ids": outputs[0].prompt_token_ids,
    }]
    outputs_pd = llm_decode.generate(
        decode_inputs,
        sampling_params=sampling_params,
        disaggregated_params=pd_disaggregated_params)

    assert len(outputs_pd) == len(prompts)
    for i, (ref_output, test_output) in enumerate(zip(outputs_ref, outputs_pd)):
        assert len(ref_output.outputs) == len(test_output.outputs), \
            f"Number of generated outputs don't match for output {i}: {len(ref_output.outputs)} vs {len(test_output.outputs)}"
        for j, (ref_gen, test_gen) in enumerate(
                zip(ref_output.outputs, test_output.outputs)):
            assert ref_gen.text == test_gen.text, \
                f"Generated text doesn't match for output {i}, generation {j}:\nReference: {ref_gen.text!r}\nTest: {test_gen.text!r}"


@pytest.mark.parametrize("pd_disagg", [False], indirect=True)
@pytest.mark.parametrize(
    "model_dir,use_mm_embeddings,pass_embeddings_through_loader",
    [
        # Keep Qwen rows on the raw path here; Qwen image-embedding attach is
        # covered by dedicated input-processor and OpenAI image_embeds tests.
        pytest.param(_QWEN_3_VL_DIR, False, False, id="qwen3_vl_2b-raw_inputs"),
        pytest.param(_FAKE_QWEN3_VL_30B_A3B_FP8_SENTINEL,
                     False,
                     False,
                     id="qwen3_30b_a3b_fp8-raw_inputs"),
    ],
    indirect=["model_dir"])
@pytest.mark.threadleak(enabled=False)
def test_multi_request_batch_chat(
    model_dir: Path,
    llms_and_encoder: tuple[tuple[LLM, LLM | None], MultimodalEncoder],
    use_mm_embeddings: bool,
    pass_embeddings_through_loader: bool,
):
    """Test batching multiple multimodal requests and verify encoder path matches raw path.

    This mirrors test_single_image_chat but with a batch of size 3. It also tests passing
    embeddings alongside the prompt ("multi_modal_embeddings"), as well as the embedding
    handling within default_multimodal_input_loader.
    """
    (llm, llm_decode), encoder = llms_and_encoder
    assert llm_decode is None, "Disagg support not implemented in test case"
    assert use_mm_embeddings or not pass_embeddings_through_loader

    max_tokens = 64

    prompts = [
        "Describe the natural environment in the image.",
        "Describe the object and weather condition in the image.",
        "Describe the traffic condition on the road in the image.",
    ]
    media = [example_images[0], example_images[1], example_images[2]]

    sampling_params = SamplingParams(max_tokens=max_tokens)

    inputs = _load_inputs(llm, prompts, media)

    # Reference with raw inputs
    outputs_ref = llm.generate(inputs, sampling_params=sampling_params)
    assert outputs_ref is not None and len(outputs_ref) == len(prompts)
    for i, output in enumerate(outputs_ref):
        assert len(
            output.outputs
        ) > 0, f"Reference generation has no output text for input {i}"

    # Encoder path
    encoder_outputs = encoder.generate(inputs)
    if use_mm_embeddings:
        for input, encoder_output in zip(inputs, encoder_outputs):
            disagg_params = encoder_output.disaggregated_params
            assert disagg_params is not None
            mm_embed_handles = disagg_params.multimodal_embedding_handles
            assert mm_embed_handles is not None
            # `mm_embed_handles` is list of handles (one per multimodal item).
            # Reconstruct and concatenate all embeddings for this request.
            mm_embeds = [
                SharedTensorContainer.from_dict(handle).get_local_view()
                for handle in mm_embed_handles
            ]
            mm_embed = torch.cat(mm_embeds,
                                 dim=0) if len(mm_embeds) > 1 else mm_embeds[0]
            input["multi_modal_embeddings"] = {"image": mm_embed}

        if pass_embeddings_through_loader:
            # Test embedding support in default_multimodal_input_loader
            inputs_with_embeddings = _load_inputs(
                llm,
                prompts,
                media=None,
                mm_embeddings=[
                    input["multi_modal_embeddings"]["image"] for input in inputs
                ],
            )
            for input, input_with_embedding in zip(inputs,
                                                   inputs_with_embeddings):
                assert isinstance(input, dict)
                assert isinstance(input_with_embedding, dict)
                assert (set(input.keys())
                        ^ set(input_with_embedding.keys())) == {
                            "multi_modal_data", "mm_item_order"
                        }
                assert set(input_with_embedding.keys()) == set(
                    ["prompt", "multi_modal_embeddings"])
                assert input["prompt"] == input_with_embedding["prompt"]
                assert list(input["multi_modal_embeddings"].keys()) == ["image"]
                assert list(
                    input_with_embedding["multi_modal_embeddings"].keys()) == [
                        "image"
                    ]
                mm_embed, = input_with_embedding["multi_modal_embeddings"][
                    "image"]
                torch.testing.assert_close(
                    mm_embed, input["multi_modal_embeddings"]["image"])
            inputs = inputs_with_embeddings  # perform inference with embeddings returned by input loader

        extra_kwargs = {}
    else:
        for eo in encoder_outputs:
            eo.disaggregated_params.request_type = "context_and_generation"
        extra_kwargs = dict(disaggregated_params=[
            eo.disaggregated_params for eo in encoder_outputs
        ])
    outputs = llm.generate(inputs,
                           sampling_params=sampling_params,
                           **extra_kwargs)

    assert len(outputs) == len(prompts)
    for i, output in enumerate(outputs):
        assert len(
            output.outputs) > 0, f"generation has no output text for input {i}"

    # Compare
    for i, (ref_output, test_output) in enumerate(zip(outputs_ref, outputs)):
        assert len(ref_output.outputs) == len(test_output.outputs), \
            f"Number of generated outputs don't match for output {i}: {len(ref_output.outputs)} vs {len(test_output.outputs)}"
        for j, (ref_gen, test_gen) in enumerate(
                zip(ref_output.outputs, test_output.outputs)):
            assert ref_gen.text == test_gen.text, \
                f"Generated text doesn't match for output {i}, generation {j}:\nReference: {ref_gen.text!r}\nTest: {test_gen.text!r}"


@pytest.mark.threadleak(enabled=False)
def test_pd_disagg_multimodal_with_block_reuse():
    """Smoke-test P-D disagg with multimodal input and enable_block_reuse=True.

    This exercises the exact crash path (fromReuseTree with multimodal
    extraKeys) without needing a separate encoder.
    """
    model_dir = _QWEN_3_VL_DIR

    prompts = ["Describe the image."]
    media = [example_images[0]]
    sampling_params = SamplingParams(max_tokens=16, temperature=0)

    create_llm = functools.partial(_create_mm_disagg_llm,
                                   model_dir,
                                   enable_block_reuse=True)

    llm_prefill, llm_decode = _instantiate_models(
        functools.partial(create_llm, disable_overlap_scheduler=True),
        create_llm,
    )

    inputs = _load_inputs(llm_prefill, prompts, media)

    with llm_prefill, llm_decode:
        # P: prefill (context_only) with raw multimodal input
        prefill_params = DisaggregatedParams(request_type="context_only")
        outputs = llm_prefill.generate(inputs,
                                       sampling_params=SamplingParams(
                                           max_tokens=0, temperature=0),
                                       disaggregated_params=prefill_params)
        assert len(outputs) == 1

        # D: decode (generation_only)
        pd_params = outputs[0].disaggregated_params
        pd_params.request_type = "generation_only"
        decode_inputs = [{
            "prompt": inputs[0]["prompt"],
            "multi_modal_data": None,
            "prompt_token_ids": outputs[0].prompt_token_ids,
        }]
        decode_outputs = llm_decode.generate(decode_inputs,
                                             sampling_params=sampling_params,
                                             disaggregated_params=pd_params)
        assert len(decode_outputs) == 1
        assert len(decode_outputs[0].outputs) > 0

        # Second request (same image) — triggers reuse tree lookup
        prefill_params2 = DisaggregatedParams(request_type="context_only")
        outputs2 = llm_prefill.generate(inputs,
                                        sampling_params=SamplingParams(
                                            max_tokens=0, temperature=0),
                                        disaggregated_params=prefill_params2)
        assert len(outputs2) == 1

        pd_params2 = outputs2[0].disaggregated_params
        pd_params2.request_type = "generation_only"
        decode_inputs2 = [{
            "prompt": inputs[0]["prompt"],
            "multi_modal_data": None,
            "prompt_token_ids": outputs2[0].prompt_token_ids,
        }]
        decode_outputs2 = llm_decode.generate(decode_inputs2,
                                              sampling_params=sampling_params,
                                              disaggregated_params=pd_params2)
        assert len(decode_outputs2) == 1
        assert len(decode_outputs2[0].outputs) > 0

        time.sleep(0.5)
        events = llm_prefill.get_kv_cache_events(50)
        stored = [
            e for e in events if e and e.get("data", {}).get("type") == "stored"
        ]
        assert len(stored) > 0


@pytest.mark.parametrize(
    "prompts",
    [
        # Full reuse: same media + same prompts
        ["Describe the natural environment in the image."] * 2,
        # Partial reuse: same media + different prompts
        [
            "Describe the natural environment in the image.",
            "What objects can you see in the image?",
        ],
    ])
@pytest.mark.threadleak(enabled=False)
def test_epd_disagg_mm_hash_kv_cache_reuse(prompts):
    """Test mm_hashes pipe through the full E-P-D disaggregated path with KV cache block reuse.

    Full flow per request:
      Encoder (E) → context_only prefill (P) → generation_only decode (D)

    With enable_block_reuse=True, the second request for the same image should
    reuse KV cache blocks whose keys match the mm_hashes from the first request.

    Verifies:
    1. MultimodalEncoder produces consistent mm_hashes for the same image
    2. mm_hashes propagate through DisaggregatedParams → prefill → KV cache events
    3. KV cache events contain mm_keys with correct hash + start_offset structure

    Uses the 2B model so all three instances (encoder + prefill + decode)
    fit in GPU memory simultaneously.  The PD-only test
    (test_pd_disagg_multimodal_with_block_reuse) covers the 30B model.
    """
    encoder_model_dir = _QWEN_3_VL_DIR

    max_tokens = 16
    media = [example_images[0]] * len(prompts)

    create_llm = functools.partial(_create_mm_disagg_llm,
                                   encoder_model_dir,
                                   enable_block_reuse=True,
                                   force_kv_cache_manager_v2=True)

    llm_prefill, encoder, llm_decode = _instantiate_models(
        functools.partial(create_llm, disable_overlap_scheduler=True),
        functools.partial(MultimodalEncoder,
                          model=encoder_model_dir,
                          max_batch_size=1),
        create_llm,
    )

    inputs = _load_inputs(llm_prefill, prompts, media)

    with llm_prefill, encoder, llm_decode:
        all_ep_hashes = []
        for inp in inputs:
            # E: encode
            encoder_outputs = encoder.generate([inp])
            ep_params = encoder_outputs[0].disaggregated_params
            assert ep_params is not None, "Encoder should produce disaggregated_params"
            assert ep_params.multimodal_embedding_handles is not None
            assert ep_params.multimodal_hashes is not None
            all_ep_hashes.append(ep_params.multimodal_hashes)

            # P: prefill (context_only)
            ep_params.request_type = "context_only"
            prefill_outputs = llm_prefill.generate(
                [inp],
                sampling_params=SamplingParams(max_tokens=0),
                disaggregated_params=ep_params)
            assert len(prefill_outputs) == 1

            # D: decode (generation_only)
            pd_params = prefill_outputs[0].disaggregated_params
            pd_params.request_type = "generation_only"
            decode_inputs = [{
                "prompt":
                inp["prompt"],
                "multi_modal_data":
                None,
                "prompt_token_ids":
                prefill_outputs[0].prompt_token_ids,
            }]
            decode_outputs = llm_decode.generate(
                decode_inputs,
                sampling_params=SamplingParams(max_tokens=max_tokens),
                disaggregated_params=pd_params)
            assert len(decode_outputs) == 1
            assert len(decode_outputs[0].outputs) > 0

        # Same image should yield identical hashes across requests
        for h in all_ep_hashes[1:]:
            assert h == all_ep_hashes[0], (
                f"Same image should produce identical mm_hashes, "
                f"got {all_ep_hashes}")

        time.sleep(0.5)
        events = llm_prefill.get_kv_cache_events(50)

    stored_events = [
        e for e in events if e and e.get("data", {}).get("type") == "stored"
    ]
    mm_keys_offsets = []
    for event in stored_events:
        for block in event["data"].get("blocks", []):
            if block.get("mm_keys"):
                for mm_key in block["mm_keys"]:
                    assert "hash" in mm_key, "mm_key should have 'hash' field"
                    assert "start_offset" in mm_key, "mm_key should have 'start_offset' field"
                    mm_keys_offsets.append(mm_key["start_offset"])

    assert len(mm_keys_offsets) > 0, (
        "Expected mm_keys in stored events from the E-P-D disagg path")

    num_unique = len(set(mm_keys_offsets))
    assert num_unique >= 1, (
        f"Expected at least 1 unique mm_keys offset, got {num_unique}. "
        f"Offsets: {mm_keys_offsets}")


@pytest.mark.parametrize("model_dir", [pytest.param(_QWEN_3_VL_DIR)],
                         indirect=True)
@pytest.mark.parametrize("pd_disagg", [False], indirect=True)
@pytest.mark.threadleak(enabled=False)
def test_chunked_prefill_multimodal_smoke(
    model_dir: Path,
    pd_disagg: bool,
    llm_and_chunked_llm: tuple[LLM, LLM],
):
    """Smoke-test chunked prefill with a Qwen VL model.

    Enabling chunked prefill with a low `max_num_tokens` forces multimodal
    contexts to be split across multiple forward calls.  This exercises the
    code path in Qwen3VL's `_get_requests_with_mm_data` where
    `multimodal_embedding` is checked on the *second* chunk after
    `get_multimodal_embeddings` has already concatenated the list of tensors
    into a single tensor.

    We intentionally do NOT assert that the generated text matches a reference
    because chunked prefill can introduce subtle non-determinism in the output
    (different chunking boundaries shift floating-point accumulation order).
    The goal here is only to verify that the engine does not crash.
    """
    llm, chunked_llm = llm_and_chunked_llm

    prompts = [
        "Describe the natural environment in the image.",
    ]
    media = [example_images[0]]

    sampling_params = SamplingParams(max_tokens=64)
    inputs = _load_inputs(llm, prompts, media)

    outputs = chunked_llm.generate(inputs, sampling_params=sampling_params)

    # Verify the engine produced output without crashing.
    assert outputs is not None, "Generation returned None"
    assert len(outputs) == len(prompts)
    for i, output in enumerate(outputs):
        assert len(output.outputs) > 0, (f"No output text for input {i}")
        assert len(
            output.outputs[0].text) > 0, (f"Empty output text for input {i}")


@pytest.mark.threadleak(enabled=False)
def test_pd_disagg_multimodal_no_reuse_when_disabled():
    """Verify P-D disagg multimodal works correctly with enable_block_reuse=False.

    Sends the same image twice via P-D disagg and checks that both requests
    complete successfully with consistent outputs, confirming the no-reuse
    path processes each request independently and correctly.
    """
    model_dir = _QWEN_3_VL_DIR

    prompts = ["Describe the image."]
    media = [example_images[0]]
    sampling_params = SamplingParams(max_tokens=16, temperature=0)

    create_llm = functools.partial(_create_mm_disagg_llm,
                                   model_dir,
                                   enable_block_reuse=False,
                                   force_kv_cache_manager_v2=True)

    llm_prefill, llm_decode = _instantiate_models(
        functools.partial(create_llm, disable_overlap_scheduler=True),
        create_llm,
    )

    inputs = _load_inputs(llm_prefill, prompts, media)

    with llm_prefill, llm_decode:
        for req_num in range(2):
            prefill_params = DisaggregatedParams(request_type="context_only")
            outputs = llm_prefill.generate(inputs,
                                           sampling_params=SamplingParams(
                                               max_tokens=0, temperature=0),
                                           disaggregated_params=prefill_params)
            assert len(outputs) == 1

            pd_params = outputs[0].disaggregated_params
            pd_params.request_type = "generation_only"
            decode_inputs = [{
                "prompt": inputs[0]["prompt"],
                "multi_modal_data": None,
                "prompt_token_ids": outputs[0].prompt_token_ids,
            }]
            decode_outputs = llm_decode.generate(
                decode_inputs,
                sampling_params=sampling_params,
                disaggregated_params=pd_params)
            assert len(decode_outputs) == 1
            assert len(decode_outputs[0].outputs) > 0
            text = decode_outputs[0].outputs[0].text
            assert len(text) > 0, f"[req {req_num}] empty output"


def _encode_images(model_dir: Path, attn_backend: str,
                   media: list[list[str]]) -> list[torch.Tensor]:
    encoder = MultimodalEncoder(model=model_dir,
                                attn_backend=attn_backend,
                                max_batch_size=len(media))
    with encoder:
        inputs = _load_inputs(encoder, ["Describe the image."] * len(media),
                              media)
        outputs = encoder.generate(inputs)
        embeddings = []
        for output in outputs:
            handles = output.disaggregated_params.multimodal_embedding_handles
            assert handles is not None
            embeddings.append(
                torch.cat([
                    SharedTensorContainer.from_dict(
                        handle).get_local_view().float().cpu()
                    for handle in handles
                ]))
    return embeddings


@pytest.mark.threadleak(enabled=False)
def test_encoder_flashinfer_attention_matches_trtllm():
    """The encoder-only engine runs with FLASHINFER attention and matches TRTLLM."""
    # get_attention_backend() falls back to TRTLLM when FlashInfer cannot be
    # imported, which would turn this test into a TRTLLM self-comparison.
    pytest.importorskip("flashinfer")
    if not _QWEN_2_5_VL_3B_DIR.is_dir():
        pytest.skip(f"Checkpoint not found: {_QWEN_2_5_VL_3B_DIR}")
    media = [[image] for image in example_images]
    reference = _encode_images(_QWEN_2_5_VL_3B_DIR, "TRTLLM", media)
    flashinfer = _encode_images(_QWEN_2_5_VL_3B_DIR, "FLASHINFER", media)

    assert len(flashinfer) == len(reference) == len(media)
    for ref, test in zip(reference, flashinfer):
        assert test.shape == ref.shape
        cos = torch.nn.functional.cosine_similarity(ref.flatten(),
                                                    test.flatten(),
                                                    dim=0)
        assert cos.item() > 0.99, f"cosine similarity {cos.item():.6f}"
