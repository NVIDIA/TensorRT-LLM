# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real Qwen3-VL layer-50 parity with full-world and subset text-encoder TP."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from _torch.visual_gen.modeling_v2.models.minimax_h3.components.test_minimax_h3_transformer import (
    _initialize_weights,
    _make_model_config,
)
from test_common.visual_gen.h3_loading import minimax_h3_checkpoint_path
from transformers import Qwen2TokenizerFast
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

from tensorrt_llm._torch.visual_gen.checkpoints import WeightLoader
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    H3PaddingDelivery,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.linear import (
    TensorParallelSubgroup,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.sequence_sharder import (
    H3SequenceSharder,
    shard_refiner_inputs,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.transformer import (
    MiniMaxH3Transformer3DModel,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.text_encoder_tp import (
    MiniMaxH3TensorParallelTextEncoder,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.packing import (
    MINIMAX_H3_TEXT_ENCODER_LAYER,
    MINIMAX_H3_TEXT_TAG,
    build_packed_sequence,
    build_row_timesteps,
)
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent


def _assert_projection_shards(
    candidate: MiniMaxH3TensorParallelTextEncoder,
    reference: Qwen3VLTextModel,
    group: dist.ProcessGroup,
    rank: int,
) -> None:
    mapping = candidate.reduce.mapping
    assert isinstance(mapping, TensorParallelSubgroup)
    assert mapping.tp_size == 2
    assert mapping.tp_rank == rank
    assert mapping.tp_group == [0, 1]
    assert mapping.tp_group_pg is group
    assert mapping.tp_group_name == group.group_name
    assert dist.get_world_size(mapping.tp_group_pg) == 2
    assert dist.get_rank(mapping.tp_group_pg) == rank
    torch.testing.assert_close(
        candidate.embedding, reference.embed_tokens.weight.chunk(2, dim=0)[rank], rtol=0, atol=0
    )
    assert len(candidate.layers) == MINIMAX_H3_TEXT_ENCODER_LAYER == 50
    for layer, hf_layer in zip(candidate.layers, reference.layers):
        projections = (layer.qkv_proj, layer.o_proj, layer.gate_up_proj, layer.down_proj)
        expected_qkv = torch.cat(
            [
                projection.weight.chunk(2, dim=0)[rank]
                for projection in (
                    hf_layer.self_attn.q_proj,
                    hf_layer.self_attn.k_proj,
                    hf_layer.self_attn.v_proj,
                )
            ],
            dim=0,
        )
        expected_gate_up = torch.cat(
            [
                projection.weight.chunk(2, dim=0)[rank]
                for projection in (hf_layer.mlp.gate_proj, hf_layer.mlp.up_proj)
            ],
            dim=0,
        )
        expected_weights = (
            expected_qkv,
            hf_layer.self_attn.o_proj.weight.chunk(2, dim=1)[rank],
            expected_gate_up,
            hf_layer.mlp.down_proj.weight.chunk(2, dim=1)[rank],
        )
        for projection, expected in zip(projections, expected_weights):
            torch.testing.assert_close(projection.weight, expected, rtol=0, atol=0)


def _assert_parity(actual: torch.Tensor, expected: torch.Tensor, label: str, limit: float) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    diff = actual.float() - expected.float()
    norm = expected.float().norm()
    assert norm > 0
    rel_l2 = (diff.norm() / norm).item()
    cosine = torch.nn.functional.cosine_similarity(
        actual.float().flatten(), expected.float().flatten(), dim=0
    ).item()
    stats = (
        f"H3 {label} dtype={actual.dtype} shape={tuple(actual.shape)} "
        f"relative_l2={rel_l2} cosine={cosine} max_abs={diff.abs().max().item()}"
    )
    print(stats)
    assert rel_l2 < limit and cosine > 0.999, stats


@torch.inference_mode()
def _check_first_dit_step(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Hold the denoiser, timestep and latents fixed, changing only the text embedding."""
    device = actual.device
    config = _make_model_config(
        text_dim=actual.shape[-1],
        num_layers=2,
        num_refiner_layers=1,
        hidden_size=32,
        attention_head_dim=16,
        ffn_dim=32,
    )
    model = MiniMaxH3Transformer3DModel(config).to(device).eval()
    _initialize_weights(model, scale=0.05)
    layout = build_packed_sequence(
        torch.full((actual.shape[1],), MINIMAX_H3_TEXT_TAG),
        num_latent_frames=2,
        latent_height=2,
        latent_width=2,
        num_audio_latents=3,
        patch_size=config.pretrained_config.patch_size,
    )
    times, indices = build_row_timesteps(layout, 0.0, 0.0, 0.1, 1.0)
    rng = torch.Generator().manual_seed(11)
    video = torch.randn(1, layout.video_indices.numel(), 2, generator=rng).to(device)
    audio = torch.randn(1, layout.audio_indices.numel(), 3, generator=rng).to(device)

    def step(embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = model(
            hidden_states=video,
            audio_hidden_states=audio,
            encoder_hidden_states=embedding,
            timestep=torch.tensor([1.0], device=device),
            conditioning_timesteps=times.to(device),
            timestep_indices=indices.to(device),
            token_tags=layout.token_tags.to(device),
            position_ids=layout.position_ids.to(device),
            video_indices=layout.video_indices.to(device),
            audio_indices=layout.audio_indices.to(device),
            text_indices=layout.text_indices.to(device),
            return_dict=False,
        )

        assert isinstance(outputs, tuple) and len(outputs) == 2
        return outputs

    for stream, got, ref in zip(("video", "audio"), step(actual), step(expected)):
        _assert_parity(got, ref, f"first DiT step {stream}", 1e-2)


@torch.no_grad()
def _check_released_prompt(rank: int, device: torch.device, group: dist.ProcessGroup) -> None:
    """Compare released layer-50 embeddings under TP2 with TP1 (T1) on identical prompt IDs.

    Check the Ulysses refiner's mask and row order at an odd sequence length.
    """
    checkpoint = minimax_h3_checkpoint_path()
    tokenizer = Qwen2TokenizerFast.from_pretrained(
        checkpoint, subfolder=PipelineComponent.TOKENIZER, local_files_only=True
    )
    ids = tokenizer(
        "A woman smiles and waves in a sunlit park, with birds chirping.",
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids.to(device)
    if ids.shape[1] % 2 == 0:
        ids = ids[:, :-1]
    length = ids.shape[1]
    assert length > 1

    mapping = TensorParallelSubgroup(size=2, rank=rank, group=group)
    weights = WeightLoader(components=PipelineComponent.TEXT_ENCODER).load_weights(
        checkpoint, mapping
    )
    candidate = MiniMaxH3TensorParallelTextEncoder.from_pretrained_config(
        checkpoint, mapping, device
    )
    candidate.load_weights(weights)
    assert candidate.reduce.mapping.tp_size == 2
    assert candidate.reduce.mapping.tp_group_pg is group
    actual = candidate.encode(ids)
    del candidate

    expected = torch.empty_like(actual)
    if rank == 0:
        reference = MiniMaxH3TensorParallelTextEncoder.from_pretrained_config(
            checkpoint, TensorParallelSubgroup(size=1, rank=0, group=None), device
        )
        reference.load_weights(weights)
        baseline = reference.encode(ids)
        assert baseline.shape == actual.shape and baseline.dtype == actual.dtype
        expected.copy_(baseline)
        del reference
    del weights
    dist.broadcast(expected, src=0, group=group)
    assert actual.dtype == torch.bfloat16 and actual.shape[:2] == (1, length)
    # BF16 reduction order differs across the 50 TP-sharded layers.
    _assert_parity(actual, expected, f"text encoder TP2 rank={rank}", 3e-2)

    vgm = VisualGenMapping(world_size=2, rank=rank, ulysses_size=2)
    sharder = H3SequenceSharder(vgm, num_attention_heads=2)
    local, mask, _ = shard_refiner_inputs(actual, sharder, H3PaddingDelivery.MASK)
    assert mask is not None and mask.shape == (1, length + 1)
    assert mask[:, :length].all() and not mask[:, length].any()
    restored = sharder.gather(local, dim=1, unpad_to=length)
    torch.testing.assert_close(restored, actual)
    if rank == 0:
        _check_first_dit_step(restored, expected)


def _worker(rank: int, rendezvous: str, world_size: int, released: bool) -> None:
    torch.cuda.set_device(rank)
    from tensorrt_llm._torch.distributed.initialization import init_torch_distributed
    from tensorrt_llm._torch.distributed.pg_utils import new_process_group

    init_torch_distributed(
        backend="nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=180),
    )
    try:
        # Every rank creates the subgroup; only ranks 0 and 1 encode. Idle ranks
        # never enter TP collectives, exposing accidental world-sized reductions.
        group = (
            dist.group.WORLD
            if world_size == 2
            else new_process_group(ranks=[0, 1], timeout=timedelta(seconds=180))
        )
        if released:
            _check_released_prompt(rank, torch.device("cuda", rank), group)
        elif rank < 2:
            device = torch.device("cuda", rank)
            torch.manual_seed(19807)
            config = Qwen3VLTextConfig(
                vocab_size=128,
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=51,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                max_position_embeddings=128,
                attention_dropout=0.0,
                rope_scaling={
                    "rope_type": "default",
                    "mrope_section": [16, 8, 8],
                    "mrope_interleaved": True,
                },
            )
            config._attn_implementation = "eager"
            reference = Qwen3VLTextModel(config)
            # pyrefly: ignore [missing-argument]
            reference = reference.to(device=device, dtype=torch.bfloat16).eval()
            mapping = TensorParallelSubgroup(size=2, rank=rank, group=group)
            candidate = MiniMaxH3TensorParallelTextEncoder(config, mapping, device)
            # Use the released conditional-generation checkpoint's language-model
            # prefix and the real loader, including the unused final decoder layer.
            candidate.load_weights(
                {
                    f"model.language_model.{name}": value
                    for name, value in reference.state_dict().items()
                }
            )
            _assert_projection_shards(candidate, reference, group, rank)
            with torch.inference_mode():
                for seq_len in (1, 7, 19):
                    input_ids = ((torch.arange(seq_len, device=device) * 17 + 3) % 128)[None]
                    position_ids = torch.arange(seq_len, device=device).view(1, 1, -1)
                    outputs = reference(
                        input_ids=input_ids,
                        position_ids=position_ids.expand(3, 1, -1),
                        use_cache=False,
                        output_hidden_states=True,
                        return_dict=True,
                    )
                    # With 51 HF layers, hidden_states[50] is the unnormalized
                    # output of the first 50, not the final RMSNorm output.
                    expected = outputs.hidden_states[MINIMAX_H3_TEXT_ENCODER_LAYER]
                    first_layer_outputs: list[torch.Tensor] = []
                    handle = candidate.layers[0].register_forward_hook(
                        lambda module, args, output: first_layer_outputs.append(
                            output[0] + output[1]
                        )
                    )
                    try:
                        actual = candidate.encode(input_ids)
                    finally:
                        handle.remove()
                    torch.testing.assert_close(
                        first_layer_outputs[0].unsqueeze(0),
                        outputs.hidden_states[1],
                        rtol=2e-2,
                        atol=5e-3,
                    )
                    assert actual.shape == (1, seq_len, config.hidden_size)
                    assert actual.dtype == torch.bfloat16
                    assert torch.isfinite(actual).all()
                    # BF16 GEMM and fused residual/RMSNorm rounding accumulates
                    # across 50 layers, even without TP. Keep a tighter first-layer
                    # check above and bound both outliers and aggregate error here.
                    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=8e-2)
                    relative_error = (
                        actual.float() - expected.float()
                    ).norm() / expected.float().norm()
                    assert relative_error < 3e-2, relative_error.item()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world_size, released",
    [
        pytest.param(2, False, id="tp2_world2"),
        pytest.param(4, False, id="tp2_world4"),
        pytest.param(2, True, id="tp2_world2_checkpoint"),
    ],
)
def test_minimax_h3_text_encoder_tp(
    tmp_path, monkeypatch: pytest.MonkeyPatch, world_size: int, released: bool
) -> None:
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size} CUDA GPUs")
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    mp.spawn(
        _worker, args=((tmp_path / "rendezvous").as_uri(), world_size, released), nprocs=world_size
    )
