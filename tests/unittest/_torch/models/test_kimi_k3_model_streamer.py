# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test the Kimi K3 ``plan_model_streamer_load()`` methods.

`_run_model_streamer()` and the streaming helpers in ``models/checkpoints/model_streamer/model_loading.py``
have their own tests in ``tests/unittest/_torch/pyexecutor/``. These tests build
the Kimi K3 plans and check what they name and how they load it, running them
through `_run_model_streamer()` with a fake streamer where the load matters.
"""

import itertools
import json
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from tensorrt_llm._torch.models.checkpoints.model_streamer import model_loading as model_streamer
from tensorrt_llm._torch.models.checkpoints.model_streamer.model_loading import ModelStreamerPlan

pytestmark = pytest.mark.cpu_only

# Every test imports the Kimi K3 model modules, which need fla.
pytest.importorskip("fla")


def _expert_layer(key: str) -> int:
    return int(key.split(".layers.")[1].split(".")[0])


def _multimodal_wrapper(
    llm: Any, mm_encoder: torch.nn.Module | None, *, disable_mm_encoder: bool = False
) -> Any:
    """Return an object that runs the Kimi K3 VL loading methods on fake parts."""
    from tensorrt_llm._torch.models.modeling_kimi_k3_vl import KimiK3ForConditionalGeneration

    class Wrapper:
        llm: Any
        mm_encoder: torch.nn.Module | None
        model_config: SimpleNamespace
        _LANG_PREFIX = KimiK3ForConditionalGeneration._LANG_PREFIX
        _ensure_mm_encoder = KimiK3ForConditionalGeneration._ensure_mm_encoder
        load_weights = KimiK3ForConditionalGeneration.load_weights
        plan_model_streamer_load = KimiK3ForConditionalGeneration.plan_model_streamer_load
        validate_multimodal_request_data = (
            KimiK3ForConditionalGeneration.validate_multimodal_request_data
        )

    model = Wrapper()
    model.llm = llm
    model.mm_encoder = mm_encoder
    model.model_config = SimpleNamespace(disable_mm_encoder=disable_mm_encoder)
    return model


def test_multimodal_wrapper_adds_vision_group() -> None:
    text_group = ({"language_model.weight"}, lambda tensors: None)

    class TextModel:
        def plan_model_streamer_load(self, checkpoint_keys: set[str]) -> ModelStreamerPlan:
            self.planned_keys = checkpoint_keys
            return ModelStreamerPlan(groups=[text_group])

    class VisionModel(torch.nn.Module):
        def __init__(self, config: Any) -> None:
            super().__init__()
            self.config = config

        def load_weights(self, weights: dict[str, torch.Tensor]) -> None:
            self.loaded_weights = weights

    # The model loader builds the model under MetaInitMode, which defers the vision encoder.
    model = _multimodal_wrapper(TextModel(), None)
    model._VISION_MODEL_CLS = VisionModel
    model._vlm_pretrained_config = object()
    checkpoint_keys = {"language_model.weight", "vision_tower.weight", "mm_projector.weight"}

    plan = model.plan_model_streamer_load(checkpoint_keys)

    # The plan builds the deferred vision encoder from the saved VLM config.
    assert isinstance(model.mm_encoder, VisionModel)
    assert model.mm_encoder.config.pretrained_config is model._vlm_pretrained_config
    assert model.llm.planned_keys == checkpoint_keys
    # One plan, so the text and vision tensors stream in one session.
    assert plan.groups[0] is text_group
    [(vision_keys, load_vision)] = plan.groups[1:]
    assert vision_keys == {"vision_tower.weight", "mm_projector.weight"}
    assert load_vision == model.mm_encoder.load_weights

    # A checkpoint without vision tensors cannot fill the vision encoder.
    with pytest.raises(KeyError):
        model.plan_model_streamer_load({"language_model.weight"})


def test_multimodal_wrapper_text_only_skips_vision() -> None:
    text_plan = ModelStreamerPlan(groups=[({"language_model.model.weight"}, lambda tensors: None)])

    class TextModel:
        def plan_model_streamer_load(self, checkpoint_keys: set[str]) -> ModelStreamerPlan:
            return text_plan

        def load_weights(self, weights: dict[str, torch.Tensor]) -> None:
            self.loaded_weights = weights

    text = TextModel()
    model = _multimodal_wrapper(text, None, disable_mm_encoder=True)
    plan = model.plan_model_streamer_load({"language_model.model.weight", "vision_tower.weight"})
    assert plan is text_plan
    assert len(plan.groups) == 1
    assert model.mm_encoder is None

    model.load_weights(
        {
            "language_model.model.weight": torch.tensor([1]),
            "vision_tower.weight": torch.tensor([2]),
        }
    )
    assert set(text.loaded_weights) == {"model.weight"}
    assert model.mm_encoder is None

    # The executor runs this check before it schedules a request.
    image = {"image": {"pixel_values": torch.zeros(1)}}
    with pytest.raises(ValueError, match="disable_mm_encoder"):
        model.validate_multimodal_request_data(image)
    _multimodal_wrapper(text, None).validate_multimodal_request_data(image)


@pytest.mark.parametrize("needs_layer_finalize", [True, False])
def test_streamer_expert_loading_matches_regular_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, needs_layer_finalize: bool
) -> None:
    from tensorrt_llm._torch.models.modeling_kimi_k3_loader import _EXPERT_LAYERS_PER_BATCH
    from tensorrt_llm._torch.models.modeling_kimi_linear import KimiLinearForCausalLM

    prefix = "language_model."
    kinds = ("weight", "weight_scale")
    weight_names = ("w1", "w2", "w3")
    num_layers = 2 * _EXPERT_LAYERS_PER_BATCH + 1
    # Expert 1 is owned by another rank; local slot 0 holds expert 2.
    local_expert_ids = (2, 0)
    generator = torch.Generator().manual_seed(0)
    checkpoint = {
        f"{prefix}model.layers.{layer}.block_sparse_moe.experts.{expert}.{weight}.{kind}": (
            torch.randn(2, generator=generator)
        )
        for layer in range(num_layers)
        for expert in range(3)
        for weight in weight_names
        for kind in kinds
    }
    # Only expert 2 stores the optional tensor, so the loaders see it present
    # in local slot 0 and absent in local slot 1.
    for layer in range(num_layers):
        checkpoint[
            f"{prefix}model.layers.{layer}.block_sparse_moe.experts.2.w1.pre_quant_scale"
        ] = torch.randn(2, generator=generator)

    def build() -> tuple[
        Any, list[tuple[str, int]], dict[tuple[str, int, int], dict[str, torch.Tensor]]
    ]:
        """Return a model harness with fake expert backends that record every load."""
        events: list[tuple[str, int]] = []
        loads: dict[tuple[str, int, int], dict[str, torch.Tensor]] = {}

        def load_expert(
            backend: Any,
            base: str,
            expert_idx: int,
            slot: int,
            get_tensor: Callable[[str], torch.Tensor],
            get_optional_tensor: Callable[[str], torch.Tensor | None],
        ) -> None:
            loaded = {
                f"{weight}.{kind}": get_tensor(f"{base}.{expert_idx}.{weight}.{kind}").clone()
                for weight in weight_names
                for kind in kinds
            }
            pre_quant_scale = get_optional_tensor(f"{base}.{expert_idx}.w1.pre_quant_scale")
            if pre_quant_scale is not None:
                loaded["w1.pre_quant_scale"] = pre_quant_scale.clone()
            assert (base, expert_idx, slot) not in loads, "expert slot loaded twice"
            loads[(base, expert_idx, slot)] = loaded
            backend.loaded_slots.add(slot)

        spec = SimpleNamespace(
            kinds=kinds,
            loader=load_expert,
            loaded_slots_attr="loaded_slots",
            needs_layer_finalize=needs_layer_finalize,
            optional_suffixes=("w1.pre_quant_scale",),
        )

        class Backend:
            def __init__(self, layer: int) -> None:
                self.layer = layer
                self.loaded_slots = set()
                self.expert_size_per_partition = len(local_expert_ids)
                self.quant_method = SimpleNamespace(
                    prepare_streaming_expert_load=lambda backend: events.append(
                        ("prepare", backend.layer)
                    )
                )

            def process_weights_after_loading(self) -> None:
                events.append(("finalize", self.layer))

        class Harness:
            plan_model_streamer_load = KimiLinearForCausalLM.plan_model_streamer_load
            checkpoint_name_plan = KimiLinearForCausalLM.checkpoint_name_plan
            _load_expert_slices = KimiLinearForCausalLM._load_expert_slices
            _validate_checkpoint_keys = KimiLinearForCausalLM._validate_checkpoint_keys

            def __init__(self) -> None:
                self.model = SimpleNamespace(
                    layers=[
                        SimpleNamespace(
                            is_moe=True,
                            is_kda=True,
                            block_sparse_moe=SimpleNamespace(
                                local_expert_ids=list(local_expert_ids),
                                expert_ckpt_spec=spec,
                                routed_experts=SimpleNamespace(backend=Backend(layer)),
                            ),
                        )
                        for layer in range(num_layers)
                    ]
                )
                self.model_config = SimpleNamespace(
                    mapping=SimpleNamespace(rank=0, world_size=1),
                    pretrained_config=SimpleNamespace(_name_or_path=None),
                )

            def parameters(self) -> Iterator[torch.Tensor]:
                return iter([torch.empty(0)])

            def _trunk_parameters(self) -> dict[str, torch.nn.Parameter]:
                return {}

            def _trunk_param_loader(self, name_map: dict[str, str]) -> Callable[..., None]:
                return lambda name, param, weights: None

            def _attention_fp8_linears(self) -> list[Any]:
                return []

            def _finalize_weight_load(self, num_params: int, num_moe_layers: int) -> None:
                pass

        return Harness(), events, loads

    regular, regular_events, regular_loads = build()
    _, _, expert_jobs = regular.checkpoint_name_plan(prefix)
    regular._load_expert_slices(dict(checkpoint), expert_jobs)

    # The regular loader also streams the experts from the shard files of a
    # safetensors index. Odd layers go to the second file. The w1 tensors of
    # layer 0, expert 2 go there too, so that expert reads both files.
    files = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
    split_expert_w1 = f"{prefix}model.layers.0.block_sparse_moe.experts.2.w1."
    weight_map = {
        name: files[int(_expert_layer(name) % 2 == 1 or name.startswith(split_expert_w1))]
        for name in checkpoint
    }
    for file_name in files:
        save_file(
            {name: value for name, value in checkpoint.items() if weight_map[name] == file_name},
            tmp_path / file_name,
        )
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    class CheckpointWeights(dict):
        """Weights that name their checkpoint directory, like the lazy HF weights."""

        checkpoint_dir = str(tmp_path)

    from_files, from_files_events, from_files_loads = build()
    _, _, file_expert_jobs = from_files.checkpoint_name_plan(prefix)
    # The dict is empty, so the load fails if it does not read the shard files.
    from_files._load_expert_slices(CheckpointWeights(), file_expert_jobs)

    streamed, streamed_events, streamed_loads = build()
    streamed_batches: list[set[str]] = []

    def stream(
        weight_map: dict[str, str],
        batches: list[set[str]],
        consume: Callable[[str, torch.Tensor], None],
        *,
        is_distributed: bool,
    ) -> dict[str, float | int]:
        assert not is_distributed
        for batch in batches:
            streamed_batches.append(set(batch))
            # Interleave layers, so every layer in a batch starts before any finishes.
            by_layer = defaultdict(list)
            for name in sorted(batch):
                by_layer[_expert_layer(name)].append(name)
            for names in itertools.zip_longest(*by_layer.values()):
                for name in names:
                    if name is not None:
                        consume(name, checkpoint[name])
        return {}

    monkeypatch.setattr(model_streamer, "_stream_batched_tensors", stream)
    monkeypatch.setattr(
        model_streamer,
        "_get_weight_source_map",
        lambda _: dict.fromkeys(checkpoint, "model.safetensors"),
    )
    model_streamer._run_model_streamer(streamed, "/checkpoint", rank=0, world_size=1)

    assert len(regular_loads) == num_layers * len(local_expert_ids)
    assert sum("w1.pre_quant_scale" in tensors for tensors in regular_loads.values()) == num_layers
    for loads in (from_files_loads, streamed_loads):
        assert loads.keys() == regular_loads.keys()
        for job, tensors in regular_loads.items():
            assert loads[job].keys() == tensors.keys()
            for name, value in tensors.items():
                assert torch.equal(loads[job][name], value), (job, name)

    expected_events = (
        sorted((event, layer) for layer in range(num_layers) for event in ("finalize", "prepare"))
        if needs_layer_finalize
        else []
    )
    assert sorted(regular_events) == expected_events
    assert sorted(from_files_events) == expected_events
    assert sorted(streamed_events) == expected_events
    assert [len({_expert_layer(name) for name in batch}) for batch in streamed_batches] == [
        _EXPERT_LAYERS_PER_BATCH,
        _EXPERT_LAYERS_PER_BATCH,
        1,
    ]
    # The rank streams only its own experts. Expert 1 belongs to another rank.
    assert set().union(*streamed_batches) == {
        name for name in checkpoint if ".experts.1." not in name
    }
    prepared, peak = set(), 0
    for event, layer in streamed_events:
        if event == "prepare":
            prepared.add(layer)
        else:
            prepared.discard(layer)
        peak = max(peak, len(prepared))
    assert peak == (_EXPERT_LAYERS_PER_BATCH if needs_layer_finalize else 0)
