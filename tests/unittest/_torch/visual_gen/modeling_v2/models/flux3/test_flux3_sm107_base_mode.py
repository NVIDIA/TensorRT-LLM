# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the FLUX.3 sm_107 target's Klein Base mode (no GPU, no package).

* Mode: the Base pipeline refuses a flow-map checkpoint and builds the Base DiT
  (``Flux3KleinBaseTransformer``), which has no target-time embedder, takes no
  ``target_timestep`` and at most two packed samples.
* Weights: the Base DiT loads a tensor set without ``ref_time_in`` and refuses one with it; the
  distilled DiT still requires it.
* On a tiny Base DiT (real embedders, timestep embedding, modulations, RoPE tables and joint
  packing; row-wise stand-in blocks that mix rows within each sample bound, and a stand-in
  output norm): the text and reference streams ``prepare_static_inputs`` runs once per request
  give the in-step streams' output bitwise; two packed samples (conditional first) give each
  sample's one-sample output, in sample order, with every block bounded per sample;
  ``copy_removals`` changes no value and keeps both halves of a guided call.
* Levers: the Base DiT takes the pipeline's levers as they are; the CUDA graph's
  step-invariant inputs add the prepared streams.
* Attention: two packed samples of one length attend as one batched SDPA (V1's equal-segment
  path), bitwise; other bounds per sample.
* The Klein Base log line is written by the Base pipeline's constructor only.

V1 parity of the Base pipeline's guidance, ``forward`` and denoise loop is in
``test_flux3_v1_parity.py``; the routing in ``test_flux3_routing.py``.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1 import (  # noqa: E501
    levers,
    pipeline,
    transformer,
    weights,
)
from tensorrt_llm._torch.visual_gen.models.flux3 import pipeline_flux3 as v1
from tensorrt_llm._torch.visual_gen.models.flux3 import transformer_flux3
from tensorrt_llm._torch.visual_gen.models.flux3.packed import pack
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent

pytestmark = pytest.mark.cpu_only

DEVICE = torch.device("cpu")
IMAGE, IMAGE_COND, TEXT = transformer.IMAGE, transformer.IMAGE_COND, transformer.TEXT
BASE_DIT = transformer.Flux3KleinBaseTransformer
BASE_PIPELINE = pipeline.Flux3KleinBaseNvfp4Sm107Tp1Pipeline
_TARGET = Path(pipeline.__file__).resolve().parent
_HIDDEN = 64
#: Image tokens of a tiny sample (3 x 4 latent patches) and reference tokens (2 x 3).
_IMAGE_TOKENS, _COND_TOKENS = 12, 6


def _config():
    """A tiny DiT: no blocks of its own (``_tiny`` appends stand-ins), 128-wide RoPE."""
    return SimpleNamespace(
        hidden_size=_HIDDEN,
        num_heads=1,
        depth=0,
        depth_single_blocks=0,
        mlp_ratio=1.0,
        eps=1e-6,
        axes_dim=(32, 32, 32, 32),
        theta=10000,
        timestep_channels=256,
        context_in_dim=16,
        in_channels={IMAGE: 8, IMAGE_COND: 8},
    )


class _RowMixBlock(nn.Module):
    """Stands in for a mode or joint block: each row plus its sample's mean row (within
    ``sample_bounds``), modulated and gated; records the bounds of every call."""

    def __init__(self):
        super().__init__()
        self.bounds = []

    def forward(self, x, rotary_emb, mod, sample_bounds):
        assert len(rotary_emb) == 3
        self.bounds.append(tuple(sample_bounds))
        shift, scale, gate = mod
        mixed = torch.cat(
            [
                x[:, start:end].mean(1, keepdim=True).expand(-1, end - start, -1)
                for start, end in sample_bounds
                if end > start
            ],
            dim=1,
        )
        return x + gate * ((1 + scale) * (x + mixed) + shift)


class _ScaleNorm(nn.Module):
    """Stands in for the output norm (TRT-LLM's LayerNorm is a compiled op): x * (1 + vec)."""

    def forward(self, x, vec):
        return x * (1 + vec.unsqueeze(1))


_STACKS = ("image_mode_blocks", "image_cond_mode_blocks", "txt_mode_blocks")


def _tiny(enabled_levers=frozenset()):
    """A tiny Base DiT with seeded parameters (the same for every call) and stand-in blocks."""
    model = BASE_DIT(_config(), enabled_levers)
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_((torch.randn(parameter.shape, generator=g) * 0.1).to(parameter.dtype))
    for stack in (*_STACKS, "single_transformer_blocks"):
        getattr(model, stack).append(_RowMixBlock())
    model.norm_out = _ScaleNorm()
    return model


def _samples(text_lengths, edit: bool):
    """One sample per text length: the same image noise (and reference), its own text."""
    g = torch.Generator().manual_seed(12)
    image = (
        torch.randn(_IMAGE_TOKENS, 8, generator=g).to(torch.bfloat16),
        v1._prepare_image_ids(3, 4, DEVICE),
    )
    cond = (
        torch.randn(_COND_TOKENS, 8, generator=g).to(torch.bfloat16),
        v1._prepare_image_ids(2, 3, DEVICE, l_coord=-1),
    )
    samples = []
    for length in text_lengths:
        text = torch.randn(length, 16, generator=g).to(torch.bfloat16)
        sample = {IMAGE: image, TEXT: (text, v1._prepare_text_ids(length, DEVICE))}
        if edit:
            sample[IMAGE_COND] = cond
        samples.append(sample)
    return samples


def _step(model, samples, *, prepared_streams: bool = True, timestep: float = 0.75):
    """One Klein Base step as the pipeline calls it (prepared text and reference streams), or
    with every stream computed in the step."""
    inputs = pack(samples, model.packed_channels).kwargs()
    if prepared_streams:
        call = pipeline._base_transformer_inputs(inputs, model.prepare_static_inputs(**inputs))
    else:
        tables = transformer.Flux3KleinTransformer.prepare_static_inputs(model, **inputs)
        call = {"layout": inputs["layout"], **tables}
        for name, lengths in inputs["layout"]:
            if any(lengths):
                call[f"x_{name}"] = inputs[f"x_{name}"]
    call["timestep"] = torch.tensor(timestep)
    return model(**call)[f"x_{IMAGE}"]


def _assert_bitwise(actual, expected) -> None:
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


# -- mode ---------------------------------------------------------------------------------------


def test_base_pipeline_refuses_a_flow_map_checkpoint() -> None:
    self = SimpleNamespace(config=SimpleNamespace(flow_map=True), levers=frozenset())
    with pytest.raises(ValueError, match="without a flow map"):
        BASE_PIPELINE._init_transformer(self)


def test_base_pipeline_builds_the_base_dit(monkeypatch) -> None:
    warnings = []
    monkeypatch.setattr(pipeline, "_dit_config", lambda pretrained_config: _config())
    monkeypatch.setattr(pipeline.logger, "warning", lambda *message: warnings.append(message))
    lossless = levers.parse("lossless")
    self = SimpleNamespace(config=SimpleNamespace(flow_map=False), levers=lossless)
    BASE_PIPELINE._init_transformer(self)
    assert type(self.transformer) is BASE_DIT
    assert self.levers == self.transformer.levers == lossless
    assert warnings == []


def test_base_dit_has_no_target_time_embedder() -> None:
    def target_time_parameters(model):
        return [n for n, _ in model.named_parameters() if n.startswith("target_timestep_")]

    base = BASE_DIT(_config())
    assert base.target_timestep_embedder is None
    assert not target_time_parameters(base)
    assert target_time_parameters(transformer.Flux3KleinTransformer(_config()))


def test_base_dit_takes_no_target_time_and_at_most_two_samples() -> None:
    model = _tiny()
    layout = ((IMAGE, (_IMAGE_TOKENS,)), (IMAGE_COND, (0,)), (TEXT, (8,)))
    with pytest.raises(ValueError, match="no flow map"):
        model(layout=layout, timestep=torch.tensor(0.5), target_timestep=torch.zeros(1))
    layout = ((IMAGE, (_IMAGE_TOKENS,) * 3), (IMAGE_COND, (0,) * 3), (TEXT, (8,) * 3))
    with pytest.raises(ValueError, match="two for classifier-free guidance"):
        model(layout=layout, timestep=torch.tensor(0.5))


# -- weights ------------------------------------------------------------------------------------


def _package(model, *, ref_time_in: bool) -> dict:
    """A tensor set (BFL names) for a blockless DiT of ``_config()``."""
    g = torch.Generator().manual_seed(13)
    hidden = _HIDDEN

    def tensor(*shape):
        return torch.randn(*shape, generator=g).to(torch.bfloat16)

    package = {
        "emb_in.image.weight": tensor(hidden, model.in_channels[IMAGE]),
        "emb_in.image_cond.weight": tensor(hidden, model.in_channels[IMAGE_COND]),
        "txt_in.weight": tensor(hidden, model.context_in_dim),
        "time_in.in_layer.weight": tensor(hidden, model.timestep_channels),
        "time_in.out_layer.weight": tensor(hidden, hidden),
        "final_layer.image.adaLN_modulation.1.weight": tensor(2 * hidden, hidden),
        "final_layer.image.linear.weight": tensor(model.in_channels[IMAGE], hidden),
    }
    for stage in ("early", "single"):
        for mode in ("image", "image_cond", "txt"):
            package[f"{stage}_stream_modulations.{mode}.lin.weight"] = tensor(3 * hidden, hidden)
    if ref_time_in:
        package["ref_time_in.in_layer.weight"] = tensor(hidden, model.timestep_channels)
        package["ref_time_in.out_layer.weight"] = tensor(hidden, hidden)
    return package


def test_base_dit_loads_a_package_without_ref_time_in() -> None:
    model = BASE_DIT(_config())
    package = _package(model, ref_time_in=False)
    weights.load(model, package)
    _assert_bitwise(model.timestep_embedder.linear_1.weight, package["time_in.in_layer.weight"])
    _assert_bitwise(model.context_embedder.weight, package["txt_in.weight"])


def test_base_dit_refuses_ref_time_in() -> None:
    model = BASE_DIT(_config())
    with pytest.raises(ValueError, match="package tensors no parameter reads"):
        weights.load(model, _package(model, ref_time_in=True))


def test_distilled_dit_still_requires_ref_time_in() -> None:
    model = transformer.Flux3KleinTransformer(_config())
    with pytest.raises(ValueError, match="has no tensor ref_time_in"):
        weights.load(model, _package(model, ref_time_in=False))
    package = _package(model, ref_time_in=True)
    weights.load(model, package)
    _assert_bitwise(
        model.target_timestep_embedder.linear_1.weight, package["ref_time_in.in_layer.weight"]
    )


# -- the tiny Base DiT ----------------------------------------------------------------------------


@pytest.mark.parametrize("text_lengths", [(8,), (8, 8), (8, 20)], ids=["one", "equal", "unequal"])
@pytest.mark.parametrize("edit", [False, True], ids=["t2i", "edit"])
@torch.inference_mode()
def test_prepared_streams_are_the_in_step_streams(edit, text_lengths) -> None:
    model = _tiny()
    samples = _samples(text_lengths, edit)
    inputs = pack(samples, model.packed_channels).kwargs()
    prepared = model.prepare_static_inputs(**inputs)
    streams = [TEXT] + ([IMAGE_COND] if edit else [])
    for name in streams:
        for field in transformer.STATIC_STREAM_FIELDS:
            assert f"_flux3_{name}_{field}" in prepared, (name, field)
    # The image stream runs per step: none of its stream fields is prepared. (A key-prefix test
    # would also match the reference stream, ``_flux3_image_cond_*``.)
    assert not any(
        f"_flux3_{IMAGE}_{field}" in prepared for field in transformer.STATIC_STREAM_FIELDS
    )
    _assert_bitwise(_step(model, samples), _step(model, samples, prepared_streams=False))


@pytest.mark.parametrize("text_lengths", [(8, 8), (8, 20)], ids=["equal", "unequal"])
@pytest.mark.parametrize("edit", [False, True], ids=["t2i", "edit"])
@torch.inference_mode()
def test_two_samples_are_each_sample_in_order(edit, text_lengths) -> None:
    model = _tiny()
    samples = _samples(text_lengths, edit)
    both = _step(model, samples)
    n = _IMAGE_TOKENS
    assert both.shape == (2 * n, 8)
    # The halves differ: each sample's image rows mix with its own text.
    assert not torch.equal(both[:n], both[n:])
    # Every joint block call is bounded per sample: image, references, text.
    lengths = [n + (_COND_TOKENS if edit else 0) + length for length in text_lengths]
    assert model.single_transformer_blocks[0].bounds[0] == (
        (0, lengths[0]),
        (lengths[0], lengths[0] + lengths[1]),
    )
    assert model.image_mode_blocks[0].bounds[0] == ((0, n), (n, 2 * n))

    for index, sample in enumerate(samples):
        alone = _step(model, [sample])
        torch.testing.assert_close(
            both[index * n : (index + 1) * n].float(), alone.float(), rtol=3e-2, atol=3e-2
        )
    swapped = _step(model, samples[::-1])
    torch.testing.assert_close(swapped[:n].float(), both[n:].float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(swapped[n:].float(), both[:n].float(), rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("text_lengths", [(8,), (8, 20)], ids=["one", "two"])
@pytest.mark.parametrize("edit", [False, True], ids=["t2i", "edit"])
@torch.inference_mode()
def test_copy_removals_changes_no_value(edit, text_lengths) -> None:
    samples = _samples(text_lengths, edit)
    default = _step(_tiny(), samples)
    removed = _step(_tiny({"copy_removals"}), samples)
    assert default.shape == (len(text_lengths) * _IMAGE_TOKENS, 8)
    _assert_bitwise(removed, default)


# -- levers -------------------------------------------------------------------------------------


def test_static_stream_fields_are_v1s_joint_fields() -> None:
    assert transformer.STATIC_STREAM_FIELDS == transformer_flux3._JOINT_FIELDS


def test_base_graph_reusable_inputs_add_the_prepared_streams() -> None:
    base, distilled = pipeline._BASE_GRAPH_REUSABLE_INPUTS, pipeline._GRAPH_REUSABLE_INPUTS
    assert distilled <= base
    assert base - distilled == {
        f"_flux3_{stream}_{field}"
        for stream in (IMAGE_COND, TEXT)
        for field in transformer.STATIC_STREAM_FIELDS
    }
    # The image stream changes at every step.
    assert not any(name.startswith(f"_flux3_{IMAGE}_tokens") for name in base)


@pytest.mark.parametrize("graph_copy_skip", [False, True])
def test_base_graph_runner_takes_the_base_inputs(graph_copy_skip, monkeypatch) -> None:
    registered = []
    runner = SimpleNamespace(register_reusable_inputs=lambda names: registered.append(names))
    monkeypatch.setattr(pipeline.BasePipeline, "_setup_cuda_graphs", lambda self: None)
    self = object.__new__(BASE_PIPELINE)
    self._cuda_graph_runners = {PipelineComponent.TRANSFORMER.value: runner}
    self.levers = frozenset({"graph_copy_skip"} if graph_copy_skip else ())
    BASE_PIPELINE._setup_cuda_graphs(self)
    if graph_copy_skip:
        # The distilled set first, then the Base set, which replaces it.
        assert registered[-1] == pipeline._BASE_GRAPH_REUSABLE_INPUTS
    else:
        assert registered == []


# -- attention ----------------------------------------------------------------------------------


def _bf16_block(hidden: int = 256, heads: int = 2) -> transformer._Block:
    return transformer._Block(hidden, heads, 2 * hidden, 1e-6, nvfp4=False)


def _per_sample(block, q, k, v, sample_bounds):
    output = torch.zeros_like(q)
    for start, end in sample_bounds:
        if end > start:
            output[:, start:end] = block._sdpa(q[:, start:end], k[:, start:end], v[:, start:end])
    return output


def _batched(block, q, k, v, samples: int):
    """V1's equal-segment attention (``Flux3Attention.attend_projected``): the packed rows as a
    batch of ``samples`` segments through one SDPA."""
    shape = (samples, -1, block.heads, block.head_dim)
    q, k, v = (x.reshape(shape).transpose(1, 2) for x in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=block.scale)
    return out.transpose(1, 2).reshape(1, -1, block.heads * block.head_dim)


@pytest.mark.parametrize(
    "sample_bounds,batched",
    [
        (((0, 24), (24, 48)), 2),
        (((0, 16), (16, 32), (32, 48)), 3),
        (((0, 20), (20, 48)), None),
        (((0, 24), (24, 47)), None),
    ],
    ids=["two-equal", "three-equal", "two-unequal", "short"],
)
def test_attend_projected_batches_equal_samples_as_v1(sample_bounds, batched) -> None:
    block = _bf16_block()
    g = torch.Generator().manual_seed(14)
    q, k, v = (torch.randn(1, 48, 256, generator=g) for _ in range(3))
    actual = block._attend_projected(q, k, v, sample_bounds)
    per_sample = _per_sample(block, q, k, v, sample_bounds)
    assert actual.shape == q.shape and actual.dtype == q.dtype
    if batched is None:
        assert torch.equal(actual, per_sample)
    else:
        assert torch.equal(actual, _batched(block, q, k, v, batched))
        torch.testing.assert_close(actual, per_sample, rtol=1e-5, atol=1e-5)


# -- logging ------------------------------------------------------------------------------------


def test_base_mode_log_line_is_the_base_pipelines_only() -> None:
    assert pipeline.BASE_MODE_LOG == "FLUX.3 sm_107 target: Klein Base mode"
    sources = [path.read_text() for path in sorted(_TARGET.rglob("*.py"))]
    assert sum(source.count(pipeline.BASE_MODE_LOG) for source in sources) == 1
    users = set()
    for top in ast.parse((_TARGET / "pipeline.py").read_text()).body:
        if isinstance(top, ast.ClassDef):
            scopes = [(top.name, item) for item in top.body]
        else:
            scopes = [(None, top)]
        for owner, scope in scopes:
            for node in ast.walk(scope):
                if (
                    isinstance(node, ast.Name)
                    and node.id == "BASE_MODE_LOG"
                    and isinstance(node.ctx, ast.Load)
                ):
                    users.add((owner, getattr(scope, "name", None)))
    assert users == {(BASE_PIPELINE.__name__, "__init__")}
