# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check Kimi K3 checkpoint shards for one logical rank on a single GPU."""

import itertools
import math
import random
from collections.abc import Callable

import pytest
import torch

pytest.importorskip("fla")

from tensorrt_llm._torch.configs.kimi_linear import KimiLinearConfig  # noqa: E402
from tensorrt_llm._torch.model_config import ModelConfig  # noqa: E402
from tensorrt_llm._torch.models.checkpoints.model_streamer import (  # noqa: E402
    model_loading as model_streamer,
)
from tensorrt_llm._torch.models.modeling_kimi_linear import KimiLinearForCausalLM  # noqa: E402
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP  # noqa: E402
from tensorrt_llm._utils import is_sm_100f  # noqa: E402
from tensorrt_llm.functional import AllReduceStrategy  # noqa: E402
from tensorrt_llm.mapping import Mapping  # noqa: E402
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig  # noqa: E402

_SHAPES = {
    "q_a_proj": (1536, 128),
    "kv_a_proj_with_mqa": (576, 128),
    "q_b_proj": (8 * 192, 1536),
    "kv_b_proj": (8 * 256, 512),
    "g_proj": (8 * 128, 128),
    "o_proj": (128, 8 * 128),
}


def _config(
    fp8: bool, *, mapping: Mapping, prefix: str, deferred: bool, cute_bmm: bool
) -> ModelConfig:
    return ModelConfig(
        pretrained_config=KimiLinearConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=8,
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            rms_norm_eps=1e-6,
            attn_res_block_size=1,
            mla_use_output_gate=True,
            max_position_embeddings=128,
            torch_dtype=torch.bfloat16,
            linear_attn_config={"kda_layers": [], "full_attn_layers": [1], "num_heads": 8},
        ),
        mapping=mapping,
        quant_config=QuantConfig(),
        quant_config_dict={
            f"{prefix}model.layers.0.self_attn.{name}": QuantConfig(
                quant_algo=QuantAlgo.FP8_BLOCK_SCALES, group_size=128
            )
            for name in _SHAPES
        }
        if fp8
        else None,
        skip_create_weights_in_init=deferred,
        use_cute_dsl_blockscaling_mm=True,
        use_cute_dsl_blockscaling_bmm=cute_bmm,
        # Loading executes no collectives; avoid allocating multi-GPU IPC buffers.
        allreduce_strategy=AllReduceStrategy.NCCL,
    )


def load_mla_checkpoint(
    model: KimiLinearForCausalLM,
    projections: dict[str, torch.Tensor],
    prefix: str,
    *,
    random_gate_up: bool = False,
) -> dict[str, torch.Tensor]:
    # Supply a synthetic one-layer checkpoint through the public model loader,
    # and return it.
    weights = mla_checkpoint(model, projections, prefix, random_gate_up=random_gate_up)
    model.load_weights(weights)
    return weights


def mla_checkpoint(
    model: KimiLinearForCausalLM,
    projections: dict[str, torch.Tensor],
    prefix: str,
    *,
    random_gate_up: bool = False,
) -> dict[str, torch.Tensor]:
    """Build a one-layer checkpoint: the given attention projections, other weights zero.

    With ``random_gate_up``, the dense MLP's gate_proj and up_proj hold different
    random values instead of zeros.
    """
    name_map, _, _ = model.checkpoint_name_plan(prefix)
    config = model.model_config.pretrained_config
    assert config is not None
    params = dict(model.named_parameters())
    generator = torch.Generator().manual_seed(7)
    weights = {}
    for name, key in name_map.items():
        param = params[name]
        if name.endswith("gate_up_proj.weight"):
            for source in ("gate_proj", "up_proj"):
                shape = (config.intermediate_size, config.hidden_size)
                weights[key.replace("gate_up_proj", source)] = (
                    torch.randn(shape, generator=generator).to(param.dtype)
                    if random_gate_up
                    else torch.zeros(shape, dtype=param.dtype)
                )
        else:
            shape = param.shape
            if name == "lm_head.weight":
                shape = (config.vocab_size, config.hidden_size)
            elif name.endswith(".mlp.down_proj.weight"):
                shape = (config.hidden_size, config.intermediate_size)
            weights[key] = torch.zeros(shape, dtype=param.dtype)
    weights.update(
        {f"{prefix}model.layers.0.self_attn.{name}": value for name, value in projections.items()}
    )
    return weights


def _weights(fp8: bool, *, scale_name: str = "weight_scale") -> dict:
    generator = torch.Generator().manual_seed(123)
    result = {}
    for name, shape in _SHAPES.items():
        weight = torch.randn(shape, generator=generator)
        result[f"{name}.weight"] = weight.to(torch.float8_e4m3fn if fp8 else torch.bfloat16)
        if fp8:
            # Deliberately non-power-of-two scales, with the ModelOpt singleton axes.
            grid = tuple(math.ceil(dim / 128) for dim in shape)
            scale = 0.002 + torch.rand(grid, generator=generator) * 0.001
            result[f"{name}.{scale_name}"] = scale[:, None, :, None]
    return result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("prefix", ["", "language_model."])
@pytest.mark.parametrize("deferred,cute_bmm", [(False, True), (True, False)])
@pytest.mark.parametrize(
    "fp8,scale_name", [(False, "weight_scale"), (True, "weight_scale"), (True, "weight_scale_inv")]
)
@pytest.mark.parametrize("tp,cp,adp", [(1, 1, False), (2, 1, False), (2, 2, False), (2, 1, True)])
def test_checkpoint_loads_fp8_mla_values(
    prefix: str,
    deferred: bool,
    cute_bmm: bool,
    fp8: bool,
    scale_name: str,
    tp: int,
    cp: int,
    adp: bool,
) -> None:
    # Use the last logical rank to exercise nonzero TP/CP shard offsets.
    rank = tp * cp - 1
    mapping = Mapping(
        world_size=tp * cp,
        tp_size=tp,
        cp_size=cp,
        rank=rank,
        cp_config={"cp_type": "HELIX"} if cp > 1 else None,
        enable_attention_dp=adp,
    )
    with torch.device("cuda"):
        model = KimiLinearForCausalLM(
            _config(fp8, mapping=mapping, prefix=prefix, deferred=deferred, cute_bmm=cute_bmm)
        )
    attention = model.model.layers[0].self_attn.mixer
    weights = _weights(fp8, scale_name=scale_name)
    checkpoint = load_mla_checkpoint(model, weights, prefix, random_gate_up=True)
    effective_tp = 1 if adp else tp
    tp_rank = 0 if adp else mapping.tp_rank
    heads = 8 // effective_tp
    head_start = tp_rank * heads
    v_start = head_start + mapping.cp_rank * heads // cp
    v_end = v_start + heads // cp
    expected_a = torch.cat(
        (weights["q_a_proj.weight"].float(), weights["kv_a_proj_with_mqa.weight"].float())
    )
    torch.testing.assert_close(attention.kv_a_proj_with_mqa.weight.float().cpu(), expected_a)
    kv_b = weights["kv_b_proj.weight"].float().view(8, 256, 512)
    k, v = kv_b.split(128, dim=1)
    expected_k = k[head_start : head_start + heads]
    expected_v = v[head_start : head_start + heads]
    torch.testing.assert_close(
        attention.kv_b_proj.weight.float().cpu(),
        torch.cat((expected_k.flatten(0, 1), expected_v.flatten(0, 1))),
    )
    torch.testing.assert_close(attention.k_b_proj_trans.float().cpu(), expected_k.transpose(1, 2))
    torch.testing.assert_close(attention.v_b_proj.float().cpu(), v[v_start:v_end])
    if not fp8:
        assert (
            attention.v_b_proj.untyped_storage().data_ptr()
            == attention.kv_b_proj.weight.untyped_storage().data_ptr()
        )
    for name in ("q_b_proj", "g_proj", "o_proj"):
        expected = weights[f"{name}.weight"].float()
        if name == "q_b_proj":
            expected = expected[head_start * 192 : (head_start + heads) * 192]
        elif name == "g_proj":
            expected = expected[v_start * 128 : v_end * 128]
        else:
            expected = expected[:, v_start * 128 : v_end * 128]
        torch.testing.assert_close(getattr(attention, name).weight.float().cpu(), expected)
        if fp8:
            scale = weights[f"{name}.{scale_name}"].squeeze(1).squeeze(-1)
            if name == "q_b_proj":
                scale = scale[head_start * 192 // 128 : (head_start + heads) * 192 // 128]
            elif name == "g_proj":
                scale = scale[v_start:v_end]
            else:
                scale = scale[:, v_start:v_end]
            torch.testing.assert_close(getattr(attention, name).weight_scale.cpu(), scale)
    # The dense MLP's fused gate_up_proj holds this rank's TP shard of the
    # checkpoint's gate_proj rows, then the same shard of its up_proj rows.
    mlp = model.model.layers[0].mlp
    assert isinstance(mlp, GatedMLP)
    gate_up = mlp.gate_up_proj
    rows = gate_up.weight.shape[0] // 2
    shard = slice(gate_up.tp_rank * rows, (gate_up.tp_rank + 1) * rows)
    (gate_key,) = (key for key in checkpoint if key.endswith(".mlp.gate_proj.weight"))
    up_key = gate_key.replace("gate_proj", "up_proj")
    torch.testing.assert_close(
        gate_up.weight[:rows].cpu(), checkpoint[gate_key][shard], rtol=0, atol=0
    )
    torch.testing.assert_close(
        gate_up.weight[rows:].cpu(), checkpoint[up_key][shard], rtol=0, atol=0
    )
    if fp8:
        assert attention.v_b_proj.dtype == torch.float8_e4m3fn
        expected_scale = (
            torch.cat(
                (weights[f"q_a_proj.{scale_name}"], weights[f"kv_a_proj_with_mqa.{scale_name}"])
            )
            .squeeze(1)
            .squeeze(-1)
        )
        torch.testing.assert_close(attention.kv_a_proj_with_mqa.weight_scale.cpu(), expected_scale)
        scales = weights[f"kv_b_proj.{scale_name}"].view(8, 2, 4)
        torch.testing.assert_close(
            attention.k_b_proj_trans_scale.cpu(),
            scales[head_start : head_start + heads, :1].transpose(1, 2),
        )
        torch.testing.assert_close(attention.v_b_proj_scale.cpu(), scales[v_start:v_end, 1:])
        local_scales = scales[head_start : head_start + heads]
        torch.testing.assert_close(
            attention.kv_b_proj.weight_scale.cpu(),
            torch.cat((local_scales[:, :1].flatten(0, 1), local_scales[:, 1:].flatten(0, 1))),
        )
        expect_dequant = is_sm_100f() and not cute_bmm
        assert (attention.k_b_proj_trans_dequant is not None) == expect_dequant
        assert (attention.v_b_proj_dequant is not None) == expect_dequant
        if expect_dequant:
            expanded = scales.repeat_interleave(128, dim=1).repeat_interleave(128, dim=2)
            reference_k, reference_v = (kv_b * expanded).split(128, dim=1)
            for loaded, expected in (
                (
                    attention.k_b_proj_trans_dequant,
                    reference_k[head_start : head_start + heads].transpose(1, 2),
                ),
                (attention.v_b_proj_dequant, reference_v[v_start:v_end]),
            ):
                torch.testing.assert_close(loaded.cpu(), expected.to(loaded.dtype))


def zero_storage(model: torch.nn.Module) -> None:
    """Zero every parameter and buffer, so elements that no loader writes compare equal."""
    for tensor in itertools.chain(model.parameters(), model.buffers()):
        data = tensor.data
        (data.view(torch.uint8) if data.element_size() == 1 else data).zero_()


def same_bytes(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        return False
    return torch.equal(
        actual.detach().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().contiguous().reshape(-1).view(torch.uint8),
    )


def assert_same_weights(actual: torch.nn.Module, expected: torch.nn.Module) -> None:
    """Assert that two models have the same parameters and buffers, byte for byte."""
    for kind, expected_tensors, actual_tensors in (
        ("parameter", dict(expected.named_parameters()), dict(actual.named_parameters())),
        ("buffer", dict(expected.named_buffers()), dict(actual.named_buffers())),
    ):
        assert actual_tensors.keys() == expected_tensors.keys(), kind
        for name, value in expected_tensors.items():
            assert same_bytes(actual_tensors[name], value), f"{kind} {name}"


def model_streamer_load(
    monkeypatch: pytest.MonkeyPatch, model: torch.nn.Module, weights: dict[str, torch.Tensor]
) -> None:
    """Load ``weights`` into ``model`` with `_run_model_streamer()` on one rank.

    The tensors arrive out of checkpoint order, so the inputs of a group arrive apart.
    """
    shuffle = random.Random(0).shuffle

    def stream(
        weight_map: dict[str, str],
        batches: list[set[str]],
        consume: Callable[[str, torch.Tensor], None],
        *,
        is_distributed: bool,
    ) -> dict[str, float | int]:
        for batch in batches:
            names = sorted(batch)
            shuffle(names)
            for name in names:
                consume(name, weights[name].cuda())
        return {}

    monkeypatch.setattr(model_streamer, "_stream_batched_tensors", stream)
    monkeypatch.setattr(
        model_streamer,
        "_get_weight_source_map",
        lambda _: dict.fromkeys(weights, "model.safetensors"),
    )
    # This process stands in for one rank, so _run_model_streamer() gathers no other ranks.
    model_streamer._run_model_streamer(model, "/checkpoint", rank=0, world_size=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("prefix", ["", "language_model."])
@pytest.mark.parametrize(
    "fp8,scale_name,cute_bmm",
    [
        (False, "weight_scale", True),
        (True, "weight_scale_inv", True),
        (True, "weight_scale", False),
    ],
)
@pytest.mark.parametrize("tp", [1, 2])
def test_model_streamer_matches_regular_loader(
    monkeypatch: pytest.MonkeyPatch,
    prefix: str,
    fp8: bool,
    scale_name: str,
    cute_bmm: bool,
    tp: int,
) -> None:
    mapping = Mapping(world_size=tp, tp_size=tp, rank=tp - 1)

    def build() -> KimiLinearForCausalLM:
        with torch.device("cuda"):
            model = KimiLinearForCausalLM(
                _config(fp8, mapping=mapping, prefix=prefix, deferred=False, cute_bmm=cute_bmm)
            )
        zero_storage(model)
        return model

    regular = build()
    projections = _weights(fp8, scale_name=scale_name)
    weights = mla_checkpoint(regular, projections, prefix)
    # Give the zero placeholders distinct values so every loaded tensor is checked.
    projection_keys = {f"{prefix}model.layers.0.self_attn.{name}" for name in projections}
    generator = torch.Generator().manual_seed(7)
    for key in sorted(weights.keys() - projection_keys):
        value = weights[key]
        weights[key] = torch.randn(value.shape, generator=generator).to(value.dtype)
    regular.load_weights(dict(weights))

    streamed = build()
    model_streamer_load(monkeypatch, streamed, weights)

    assert_same_weights(streamed, regular)
