# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import os

import numpy as np
import pytest
import torch
from _cosmos3_test_utils import COSMOS3_BASE_CONFIG, Cosmos3MropeTestBase, Cosmos3Scenario
from test_modeling_multimodal import MultimodalForwardInputs
from utils.llm_data import llm_models_root

from tensorrt_llm._torch.configs import Cosmos3Config
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.hf.cosmos3_weight_mapper import Cosmos3HfWeightMapper
from tensorrt_llm._torch.models.checkpoints.hf.weight_loader import HfWeightLoader
from tensorrt_llm._torch.models.modeling_cosmos3 import Cosmos3InputProcessor, Cosmos3Model
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.inputs import media_io
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


def cosmos3_nano_checkpoint(root=None) -> str:
    """Resolve the Nano checkpoint under LLM_MODELS_ROOT.

    The CI cache stores it as ``Cosmos3-Nano``. A ``nvidia/Cosmos3-Nano`` layout
    (see ``tests/test_common/llm_data.py``) is also accepted.
    """
    if root is None:
        root = llm_models_root()
    if root is None:
        return ""
    for relative in ("Cosmos3-Nano", os.path.join("nvidia", "Cosmos3-Nano")):
        candidate = os.path.join(root, relative)
        if os.path.isdir(os.path.join(candidate, "transformer")):
            return candidate
    return os.path.join(root, "Cosmos3-Nano")


COSMOS3_NANO_PATH = cosmos3_nano_checkpoint()

COSMOS3_TEST_CONFIG = copy.deepcopy(COSMOS3_BASE_CONFIG)
COSMOS3_TEST_CONFIG["_name_or_path"] = COSMOS3_NANO_PATH


class _FakeVideoCapture:
    def __init__(self, frame_count: int, fps: float) -> None:
        self._frames = [
            np.full((2, 2, 3), frame_idx % 256, dtype=np.uint8) for frame_idx in range(frame_count)
        ]
        self._fps = fps
        self._next_frame_idx = 0
        self._grabbed_frame_idx = -1

    def isOpened(self) -> bool:  # noqa: N802
        return True

    def get(self, prop: int) -> float:
        if prop == _FakeCv2.CAP_PROP_FRAME_COUNT:
            return float(len(self._frames))
        if prop == _FakeCv2.CAP_PROP_FPS:
            return self._fps
        raise AssertionError(f"Unexpected capture property: {prop}")

    def grab(self) -> bool:
        if self._next_frame_idx >= len(self._frames):
            return False
        self._grabbed_frame_idx = self._next_frame_idx
        self._next_frame_idx += 1
        return True

    def retrieve(self, _scratch: np.ndarray | None) -> tuple[bool, np.ndarray]:
        return True, self._frames[self._grabbed_frame_idx]

    def release(self) -> None:
        pass


class _FakeCv2:
    CAP_PROP_FRAME_COUNT = 1
    CAP_PROP_FPS = 2
    COLOR_BGR2RGB = 3

    def __init__(self, frame_count: int, fps: float = 30.0) -> None:
        self._frame_count = frame_count
        self._fps = fps

    def VideoCapture(self, _video: str) -> _FakeVideoCapture:  # noqa: N802
        return _FakeVideoCapture(self._frame_count, self._fps)

    def cvtColor(  # noqa: N802
        self,
        source: np.ndarray,
        conversion: int,
        *,
        dst: np.ndarray,
    ) -> np.ndarray:
        assert conversion == self.COLOR_BGR2RGB
        dst[...] = source[..., ::-1]
        return dst


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "prepared_frame_count",
    [
        pytest.param(8, id="below-shared-ten-frame-default"),
        pytest.param(64, id="above-shared-ten-frame-default"),
    ],
)
def test_cosmos3_preserves_prepared_video_frame_count(
    monkeypatch: pytest.MonkeyPatch, prepared_frame_count: int
) -> None:
    media_io_kwargs = Cosmos3InputProcessor.__new__(
        Cosmos3InputProcessor
    ).get_preferred_media_io_kwargs()
    assert media_io_kwargs == {"video": {"num_frames": -1, "fps": -1}}

    monkeypatch.setattr(media_io, "_get_cv2", lambda: _FakeCv2(prepared_frame_count))
    decoded_video = media_io._load_video_by_cv2("prepared-video.mp4", **media_io_kwargs["video"])

    assert isinstance(decoded_video.frames, np.ndarray)
    assert decoded_video.frames.shape[0] == prepared_frame_count
    assert decoded_video.metadata["frames_indices"] == list(range(prepared_frame_count))


class TestCosmos3(Cosmos3MropeTestBase):
    def setUp(self):
        if not os.path.isdir(os.path.join(COSMOS3_NANO_PATH, "transformer")):
            self.skipTest(f"Cosmos3-Nano checkpoint not found at {COSMOS3_NANO_PATH}")
        super().setUp()
        self._load_trtllm_checkpoint_weights(self.trtllm_model)

    def _load_trtllm_checkpoint_weights(self, model: Cosmos3Model) -> None:
        weight_mapper = Cosmos3HfWeightMapper()
        weight_mapper.init_model_and_config(model, self.hf_config)
        weights = HfWeightLoader().load_weights(
            model.llm_checkpoint_dir,
            model.model_config.mapping,
        )
        model.load_weights(weights, weight_mapper)

    def setup_scenario(self, scenario: Cosmos3Scenario):
        super().setup_scenario(scenario)
        if scenario.disable_fuse_rope:
            self.trtllm_model, self.model_config = self.create_trtllm_model(
                load_weights=False,
                disable_fuse_rope=True,
            )
            self._load_trtllm_checkpoint_weights(self.trtllm_model)

    def assert_outputs_finite(self, outputs: torch.Tensor) -> None:
        self.assertIsNotNone(outputs)
        self.assertTrue(
            torch.isfinite(outputs).all().item(),
            "forward outputs contain non-finite values",
        )

    def run_trtllm_forward(
        self, trtllm_inputs: MultimodalForwardInputs, use_cuda_graph: bool = False
    ) -> torch.Tensor:
        logits = super().run_trtllm_forward(trtllm_inputs, use_cuda_graph=use_cuda_graph)
        self.assert_outputs_finite(logits)
        return logits

    @pytest.mark.skipif(
        not torch.cuda.is_available() or get_sm_version() != 90,
        reason="Cosmos3 cached prefill requires the SM90 paged context kernel",
    )
    @torch.inference_mode()
    def test_cached_image_prefill_matches_full(self) -> None:
        self.setup_scenario(Cosmos3Scenario(modality="image", kv_cache_reuse=True))
        prompts, media = self.get_raw_test_inputs("image")
        ids, params = self.get_raw_trtllm_inputs("image", prompts, media)
        offset = ids.numel() - 1
        assert offset > 0

        full = self.get_trtllm_inputs(ids, params)
        positions = full["position_ids"][..., -1:].clone()
        assert not torch.equal(positions, full["position_ids"][..., :1])
        expected = self.run_trtllm_forward(full).clone()

        cached = self.get_trtllm_inputs(ids[-1:], params, num_cached_tokens_per_seq=[offset])
        torch.testing.assert_close(cached["position_ids"], positions, rtol=0, atol=0)
        self.compare_outputs(self.run_trtllm_forward(cached), expected)

    def get_model_config(self):
        return COSMOS3_TEST_CONFIG

    def get_trtllm_model_class(self):
        return Cosmos3Model

    def get_hf_model_class(self):
        return None

    def get_weight_mapper_class(self):
        return Cosmos3HfWeightMapper

    def get_model_type(self):
        return "cosmos3"

    def get_model_config_class(self):
        return Cosmos3Config

    @property
    def skip_hf_inference(self) -> bool:
        # The pinned transformers (5.5.x) does not register the Cosmos3
        # architecture, so there is no upstream HF model class to diff
        # against; we exercise the TRT-LLM path only here.
        return True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cosmos3_init_preserves_caller_quant_config():
    """Building Cosmos3Model must not mutate the caller's quant_config."""
    hf_config = Cosmos3Config.from_dict(copy.deepcopy(COSMOS3_TEST_CONFIG))
    quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8)
    model_config = ModelConfig(
        pretrained_config=hf_config,
        quant_config=quant_config,
        skip_create_weights_in_init=True,
    )

    model = Cosmos3Model(model_config)

    # Outer LLM keeps the caller's quant_config unchanged (same object, same FP8 KV-cache setting).
    assert model.model_config.quant_config is quant_config
    assert model.model_config.quant_config.kv_cache_quant_algo == QuantAlgo.FP8

    # Vision encoder operates on an independent copy whose quant settings have been reset to the
    # defaults (no quantization).
    assert model.mm_encoder.model_config.quant_config is not quant_config
    assert model.mm_encoder.model_config.quant_config.kv_cache_quant_algo is None
    assert model.mm_encoder.model_config.quant_config.quant_algo is None
