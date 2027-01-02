# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
import torch
from safetensors.torch import save_file

from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.longlive.checkpoint import (
    CHECKPOINT_FILE,
    HF_ID,
    HF_REVISION,
    PIPELINE_NAME,
    load_denoiser_weights,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.longlive.denoiser import KV, LongLiveDenoiser
from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
from tensorrt_llm._torch.visual_gen.pipeline_registry import PIPELINE_REGISTRY, AutoPipeline
from tensorrt_llm.visual_gen.args import VisualGenArgs

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    ("local_vae", "enable"), [(False, None), (True, None), (False, False), (False, True)]
)
def test_native_checkpoint_routing(tmp_path: Path, local_vae: bool, enable: bool | None) -> None:
    if local_vae:
        (tmp_path / "vae").mkdir()
        (tmp_path / "vae" / "config.json").write_text("{}")
    with ZipFile(tmp_path / CHECKPOINT_FILE, mode="w") as archive:
        archive.writestr("longlive2_merged_generator/data.pkl", b"")
    assert AutoPipeline._detect_from_checkpoint(str(tmp_path)) == PIPELINE_NAME
    options = {} if enable is None else {"enable": enable}
    args = VisualGenArgs(model=str(tmp_path), torch_compile_config=options)
    original_compile_config = args.torch_compile_config.model_dump()
    original_fields = args.torch_compile_config.model_fields_set.copy()
    config = DiffusionPipelineConfig.from_pretrained(str(tmp_path), args=args)
    assert config.torch_compile.enable is bool(enable)
    assert args.torch_compile_config.model_dump() == original_compile_config
    assert args.torch_compile_config.model_fields_set == original_fields
    assert (
        AutoPipeline.resolve_class(config, str(tmp_path))
        is PIPELINE_REGISTRY[PIPELINE_NAME].pipeline_cls
    )
    assert CHECKPOINT_FILE in PIPELINE_REGISTRY[PIPELINE_NAME].download_patterns


@pytest.mark.parametrize("quantization_metadata", [None, "{"])
def test_safetensors_metadata_takes_precedence_over_longlive(
    tmp_path: Path, quantization_metadata: str | None
) -> None:
    """Keep native LTX routing when a LongLive archive shares the directory."""
    with ZipFile(tmp_path / CHECKPOINT_FILE, mode="w") as archive:
        archive.writestr("longlive2_merged_generator/data.pkl", b"")
    save_file({}, tmp_path / "auxiliary.safetensors")
    metadata = {"transformer": {"num_layers": 4}, "vae": {}}
    file_metadata = {"config": json.dumps(metadata)}
    if quantization_metadata is not None:
        file_metadata["quantization_config"] = quantization_metadata
    save_file(
        {"weight": torch.zeros(1)},
        tmp_path / "ltx-2.safetensors",
        metadata=file_metadata,
    )
    assert AutoPipeline._detect_from_checkpoint(str(tmp_path)) == "LTX2Pipeline"
    if quantization_metadata is not None:
        with pytest.raises(ValueError, match="Config not found"):
            DiffusionPipelineConfig.from_pretrained(str(tmp_path))
        return

    config = DiffusionPipelineConfig.from_pretrained(str(tmp_path))
    assert config.primary_pretrained_config.num_layers == 4
    assert config.extra_attrs["monolithic_safetensors_config"] == metadata


@pytest.mark.parametrize("metadata", [{}, {"transformer": {}}])
def test_unrecognized_safetensors_keeps_longlive_defaults(tmp_path: Path, metadata: dict) -> None:
    with ZipFile(tmp_path / CHECKPOINT_FILE, mode="w") as archive:
        archive.writestr("longlive2_merged_generator/data.pkl", b"")
    save_file(
        {"weight": torch.zeros(1)},
        tmp_path / "unrecognized.safetensors",
        metadata={"config": json.dumps(metadata)},
    )

    config = DiffusionPipelineConfig.from_pretrained(str(tmp_path))

    assert (
        AutoPipeline.resolve_class(config, str(tmp_path))
        is PIPELINE_REGISTRY[PIPELINE_NAME].pipeline_cls
    )
    assert config.torch_compile.enable is False
    assert "monolithic_safetensors_config" not in config.extra_attrs


@pytest.mark.parametrize("revision", [None, "explicit-revision"])
def test_hub_checkpoint_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, revision: str | None
) -> None:
    def download(model: str, *, allow_patterns: list[str], revision: str) -> Path:
        assert model == HF_ID
        assert allow_patterns == [CHECKPOINT_FILE]
        assert revision == expected_revision
        return tmp_path

    expected_revision = revision or HF_REVISION
    monkeypatch.setattr(
        "tensorrt_llm._torch.visual_gen.pipeline_loader.download_hf_partial", download
    )
    loader = PipelineLoader(VisualGenArgs(model=HF_ID, revision=revision), device="cpu")
    assert loader._resolve_checkpoint_dir(HF_ID) == str(tmp_path)


@pytest.fixture
def native_checkpoint() -> dict[str, object]:
    return {
        "generator": {"model.weight": torch.ones(1)},
        "checkpoint_format": "longlive_generator_merged_lora",
        "model_name": "Wan2.2-TI2V-5B",
        "dtype": "bfloat16",
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_name", "different-model"),
        ("checkpoint_format", "unmerged"),
        ("dtype", "float16"),
        ("dtype", torch.ones(2)),
        ("generator", {}),
        ("generator", {"model.weight": 1}),
        ("generator", {"weight": torch.ones(1)}),
        ("generator", {1: torch.ones(1)}),
    ],
)
def test_checkpoint_rejects_invalid_fields(
    tmp_path: Path, native_checkpoint: dict, field: str, value: object
) -> None:
    torch.save({**native_checkpoint, field: value}, tmp_path / CHECKPOINT_FILE)
    with pytest.raises(ValueError, match=field):
        load_denoiser_weights(str(tmp_path))


def test_chunk_cache_preserves_first_block_and_commits_clean_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = torch.Generator().manual_seed(17)
    model = LongLiveDenoiser(dim=24, ffn_dim=32, heads=2, layers=1, text_dim=16, channels=2)
    prompt = torch.randn((1, 8, 16), generator=generator)
    chunks = torch.randn((5, 1, 2, 2, 4, 4), generator=generator)
    caches = model.new_cache(prompt)
    committed = []

    def expected_history(current: KV) -> KV:
        keys, values = zip(committed[0], committed[3], committed[4], current, strict=True)
        return torch.cat(keys, dim=1), torch.cat(values, dim=1)

    with torch.inference_mode():
        for index, chunk in enumerate(chunks):
            rope = model.rotary(chunk, index * chunk.shape[2])
            flow = model(chunk, torch.tensor(999), rope, caches)
            assert flow.shape == chunk.shape
            assert len(caches[0].history) == min(index, 3)
            model(chunk, torch.tensor(0), rope, caches, commit=True)
            committed.append(caches[0].history[-1])

        chunk = chunks[-1]
        rope = model.rotary(chunk, len(chunks) * chunk.shape[2])
        timestep = torch.tensor(999)
        flow = model(chunk, timestep, rope, caches)
        reference_history = Mock(side_effect=expected_history)
        monkeypatch.setattr(caches[0], "with_current", reference_history)
        expected_flow = model(chunk, timestep, rope, caches)
        reference_history.assert_called_once()
        torch.testing.assert_close(flow, expected_flow)

    assert [id(kv) for kv in caches[0].history] == [id(committed[i]) for i in (0, 3, 4)]
    assert not model.new_cache(prompt)[0].history


# Compare NVlabs/LongLive 9fe46db samples from chunks five and six at timestep 999.
# FP32 checks numerics; BF16 allows the rounding differences between CPU SDPA kernels.
@pytest.mark.parametrize(
    ("dtype", "expected", "atol"),
    [
        pytest.param(
            torch.float32,
            [
                [
                    0.12083898484706879,
                    1.7884260416030884,
                    -0.062148962169885635,
                    0.482710599899292,
                    -0.110216423869133,
                    -0.21233126521110535,
                    -3.940554141998291,
                    0.37762126326560974,
                ],
                [
                    -1.5852371454238892,
                    0.7249970436096191,
                    1.1607457399368286,
                    -0.1485951542854309,
                    0.6328964829444885,
                    -0.2966948449611664,
                    -3.1689229011535645,
                    -0.12892641127109528,
                ],
            ],
            1e-4,
            id="fp32",
        ),
        pytest.param(
            torch.bfloat16,
            [
                [
                    0.1181640625,
                    1.7890625,
                    -0.06982421875,
                    0.470703125,
                    -0.125,
                    -0.2333984375,
                    -3.9375,
                    0.388671875,
                ],
                [
                    -1.5859375,
                    0.734375,
                    1.15625,
                    -0.1669921875,
                    0.640625,
                    -0.302734375,
                    -3.171875,
                    -0.11181640625,
                ],
            ],
            0.1,
            id="bf16",
        ),
    ],
)
def test_attention_matches_upstream_after_eviction(
    dtype: torch.dtype, expected: list[list[float]], atol: float
) -> None:
    generator = torch.Generator().manual_seed(21)
    model = (
        LongLiveDenoiser(
            dim=24, ffn_dim=32, heads=2, layers=2, text_dim=16, freq_dim=24, channels=2
        )
        .eval()
        .to(dtype)
    )
    indices = [0, 7, 13, 22, 31, 44, 53, 63]
    observed = []
    with torch.inference_mode():
        for _, parameter in sorted(model.named_parameters()):
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.25)
        prompt = torch.randn((1, 8, 16), generator=generator, dtype=dtype)
        caches = model.new_cache(prompt)
        for chunk in range(6):
            latent = torch.randn((1, 2, 8, 2, 2), generator=generator, dtype=dtype)
            rotary = model.rotary(latent, chunk * 8)
            if chunk >= 4:
                flow = model(latent, torch.tensor(999), rotary, caches)
                assert flow is not None
                observed.append(flow.flatten()[indices])
            model(latent, torch.tensor(0), rotary, caches, commit=True)

    torch.testing.assert_close(
        torch.stack(observed), torch.tensor(expected, dtype=dtype), atol=atol, rtol=0
    )
