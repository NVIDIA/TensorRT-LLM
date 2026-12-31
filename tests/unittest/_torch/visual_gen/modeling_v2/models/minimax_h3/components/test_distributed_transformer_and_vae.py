# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real NCCL coverage of H3 TP, Ulysses padding and distributed spatial VAE tiles."""

import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from diffusers import AutoencoderKLMiniMaxH3

from tensorrt_llm._torch.visual_gen.config import (
    DiffusionModelConfig,
    create_attention_metadata_state,
)
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
    ulysses_attention as h3_ulysses,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    H3CuteFMHAAttention,
    H3FA4Attention,
    H3VanillaAttention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.runtime import (
    H3AttentionRuntime,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.tiled_vae import (
    TiledAutoencoderKLMiniMaxH3,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.transformer import (
    MiniMaxH3Transformer3DModel,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.ulysses_attention import (
    H3UlyssesAttention,
    wrap_parallel_attention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.pipeline import (
    MiniMaxH3Pipeline,
)
from tensorrt_llm._torch.visual_gen.parallel.ce_transport import _peer_atomics_error
from tensorrt_llm._torch.visual_gen.parallel.token_sharded_tp import TokenShardedTP
from tensorrt_llm._torch.visual_gen.pipeline import _PipelineUlyssesCEContext
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.visual_gen.args import AttentionConfig, DeCoQuantAttentionConfig, ParallelConfig

__extra_import_path__ = ["../../../.."]


@pytest.fixture
def run_h3_ranks(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    # Restore the scoped import after pytest collection before exposing its
    # package root to spawn. This keeps the pool shared with the pytest hooks.
    from multi_gpu._worker_pool import run_distributed

    # Spawn unpickles the pool entry point and the H3 task by module name.
    # In importlib mode pytest leaves both package roots off sys.path.
    parents = Path(__file__).resolve().parents
    for root in (parents[4], parents[2]):  # multi_gpu and minimax_h3
        if str(root) not in sys.path:
            monkeypatch.syspath_prepend(str(root))

    def launch(world_size: int, check: Callable, *args, **kwargs) -> None:
        run_distributed(
            world_size,
            check,
            *args,
            dist_backend="nccl",
            timeout=300,
            preload=("tensorrt_llm",),
            **kwargs,
        )

    return launch


def _make_model_config(
    backend: str = "VANILLA", async_ulysses: bool = False
) -> DiffusionModelConfig:
    parallel = (
        ParallelConfig(ulysses_size=2, async_ulysses=True) if async_ulysses else ParallelConfig()
    )
    # DECO is CUTEDSL under a DeCo-Attention recipe. The recipe uses non-default channels and sampling.
    head_dim = 128 if backend in ("FA4", "TRTLLM", "FLASHINFER", "DECO") else 16
    attention = (
        AttentionConfig(
            backend="CUTEDSL",
            quant_attention_config=DeCoQuantAttentionConfig(
                qk_dtype="nvfp4",
                v_dtype="fp8",
                q_channels=16,
                k_sample_rate=1 / 4,
            ),
        )
        if backend == "DECO"
        else AttentionConfig(backend=backend)
    )
    return DiffusionModelConfig(
        pretrained_config=SimpleNamespace(
            num_attention_heads=2,
            attention_head_dim=head_dim,
            hidden_size=2 * head_dim,
            num_layers=2,
            num_refiner_layers=1,
            ffn_dim=32,
            in_channels=2,
            audio_in_channels=3,
            patch_size=(1, 1, 1),
            text_dim=5,
            freq_dim=8,
            time_embed_hidden_dim=12,
            time_embed_dim=6,
            rope_freq_dim=16 if head_dim == 128 else 1,
            rope_theta=10000.0,
            norm_eps=1e-5,
            qk_norm_eps=1e-5,
            final_norm_eps=1e-5,
        ),
        quant_config=QuantConfig(),
        mapping=Mapping(),
        attention=attention,
        attention_metadata_state=create_attention_metadata_state(),
        parallel=parallel,
    )


def _inputs(device: torch.device, num_video: int) -> dict[str, torch.Tensor]:
    """The inputs of a packed sequence: one text row, one audio row and num_video video rows, so
    that two ranks need padding for an odd num_video."""
    n = num_video + 2
    tags = torch.tensor([1, 2] + [0] * num_video, device=device)
    return {
        "hidden_states": torch.randn(1, num_video, 2, device=device),
        "audio_hidden_states": torch.randn(1, 1, 3, device=device),
        "encoder_hidden_states": torch.randn(1, 1, 5, device=device),
        "timestep": torch.tensor([1.0], device=device),
        "conditioning_timesteps": torch.tensor([0.0, 0.75], device=device),
        "token_tags": tags,
        "timestep_indices": torch.arange(n, device=device) % 2,
        "position_ids": torch.stack(
            (
                torch.arange(n, device=device) // 2,
                torch.arange(n, device=device) % 2,
                tags,
            ),
            dim=1,
        ),
        "video_indices": torch.arange(2, n, device=device),
        "audio_indices": torch.tensor([1], device=device),
        "text_indices": torch.tensor([0], device=device),
    }


def _split_fused_qkv(state: dict[str, torch.Tensor], keys) -> dict[str, torch.Tensor]:
    """Translate a fused-QKV state dict to the separate to_q / to_k / to_v layout of async Ulysses."""
    out = {}
    for key in keys:
        if key in state:
            out[key] = state[key]
            continue
        prefix, name = key.rsplit(".", 2)[0], key.rsplit(".", 2)[1]
        q, k, v = state[f"{prefix}.qkv_proj.weight"].chunk(3, dim=0)
        out[key] = {"to_q": q, "to_k": k, "to_v": v}[name]
    return out


class _TileDecoder(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Tile-dependent values expose wrong ordering and overlap blending.
        # Per batch entry, like the ViT decoder: the single-rank path batches tiles.
        mean = x.mean(dim=tuple(range(1, x.ndim)), keepdim=True)
        return (x + mean).repeat_interleave(2, -2).repeat_interleave(2, -1)


def _make_vae() -> TiledAutoencoderKLMiniMaxH3:
    vae = TiledAutoencoderKLMiniMaxH3.__new__(TiledAutoencoderKLMiniMaxH3)
    torch.nn.Module.__init__(vae)
    vae.spatial_compression_ratio = 2
    vae.use_tiling = True
    vae.tile_sample_min_height = vae.tile_sample_min_width = 8
    vae.tile_sample_min_overlap_height = vae.tile_sample_min_overlap_width = 2
    vae.post_quant_conv = torch.nn.Conv3d(1, 1, 1)
    vae.decoder = _TileDecoder()
    return vae


def _logic_h3_ulysses_and_parallel_vae(
    rank: int,
    world_size: int,
    backend: str,
    async_ulysses: bool = False,
    tp_size: int = 1,
    ulysses_size: int = 2,
    head_plan: str | None = None,
    token_sharded: bool = False,
) -> None:
    assert world_size == tp_size * ulysses_size
    device = torch.device("cuda", rank)
    torch.manual_seed(42)
    config = _make_model_config(backend)
    config.pretrained_config.num_attention_heads = 4
    reference = MiniMaxH3Transformer3DModel(config).to(device).eval()
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if "norm" in name and name.endswith("weight"):
                parameter.fill_(1)
            else:
                parameter.normal_(0, 0.02)
    config = _make_model_config(backend, async_ulysses)
    if head_plan is not None:
        config.parallel = ParallelConfig(ulysses_size=ulysses_size, ulysses_head_plan=head_plan)
    config.pretrained_config.num_attention_heads = 4
    vgm = VisualGenMapping(
        world_size=world_size,
        rank=rank,
        tp_size=tp_size,
        ulysses_size=ulysses_size,
        parallel_vae_size=2,
    )
    config.visual_gen_mapping = vgm
    config.mapping = vgm.to_llm_mapping()
    ce_context = None
    if backend in ("VANILLA", "FA4") and not async_ulysses and head_plan is not None:
        ce_context = _PipelineUlyssesCEContext(device)
    runtime = H3AttentionRuntime()
    runtime.ulysses_ce_context = ce_context
    token_tp = None
    if token_sharded:
        config.parallel = ParallelConfig(tp_size=tp_size, tp_layout="token_sharded")
        token_tp = TokenShardedTP.from_model_config(config)
    candidate = (
        MiniMaxH3Transformer3DModel(config, attention_runtime=runtime, token_tp=token_tp)
        .to(device)
        .eval()
    )
    assert "_ulysses_ce_context" not in config.attention_metadata_state
    if async_ulysses:
        candidate.load_state_dict(_split_fused_qkv(reference.state_dict(), candidate.state_dict()))
    else:
        checkpoint = {}
        for name, parameter in reference.state_dict().items():
            if ".qkv_proj." in name:
                prefix, suffix = name.split("qkv_proj.", maxsplit=1)
                for projection, value in zip(("to_q", "to_k", "to_v"), parameter.chunk(3, dim=0)):
                    checkpoint[f"{prefix}{projection}.{suffix}"] = value
            elif ".gate_up_proj." in name:
                prefix, suffix = name.split("gate_up_proj.", maxsplit=1)
                gate, up = parameter.chunk(2, dim=0)
                checkpoint[f"{prefix}net.0.proj.{suffix}"] = torch.cat((up, gate), dim=0)
            else:
                checkpoint[name.replace(".ff.down_proj.", ".ff.net.2.")] = parameter
        candidate.load_weights(checkpoint)
    assert candidate.transformer_blocks[0].attn.local_num_attention_heads == 4 // tp_size
    assert candidate.transformer_blocks[0].adaln_proj.linear.weight.shape == (
        reference.transformer_blocks[0].adaln_proj.linear.weight.shape
    )
    if tp_size > 1:
        assert sum(p.numel() for p in candidate.parameters()) < sum(
            p.numel() for p in reference.parameters()
        )
    # Five packed rows and one text row both require padding for two ranks. DeCo-Attention takes
    # sequences of at least 8192 rows, so its sequence has 8193. The ranks see the padded row in
    # the mask and build the tagged Q/K Grams over the padded tags, which the one-rank reference
    # does not; the outputs then differ within the error of the quantized attention.
    inputs = _inputs(device, 8191 if backend == "DECO" else 3)
    tolerance = {"rtol": 0.0, "atol": 1e-2} if backend == "DECO" else {"rtol": 2e-3, "atol": 2e-3}
    if ce_context is not None:
        ce_context.prepare()
    try:
        with torch.inference_mode():
            expected = reference(**inputs)
            if backend == "DECO":
                from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention

                prepare, calls = deco_attention.prepare, []
                local_heads = 4 // ulysses_size

                def recording(q: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                    assert q.shape == (1, 8194, local_heads, 128) and kwargs["rows"] is None
                    assert args[4] == (16, deco_attention.default_rank())
                    grams = kwargs["grams"]
                    k_mean = kwargs["k_mean"]
                    assert (
                        grams.shape == (2, 1, local_heads, 128, 128)
                        and grams.dtype == torch.float32
                        and k_mean is not None
                        and k_mean.shape == (1, local_heads, 128)
                        and k_mean.dtype == torch.float32
                    )
                    calls.append(
                        (
                            kwargs["valid_seq_lens"],
                            bool(torch.isfinite(grams).all() and torch.isfinite(k_mean).all()),
                        )
                    )
                    return prepare(q, *args, **kwargs)

                with (
                    patch.object(deco_attention, "prepare", recording),
                    patch.object(
                        deco_attention.inputs,
                        "modality_grams_and_k_mean",
                        wraps=deco_attention.inputs.modality_grams_and_k_mean,
                    ) as build_grams,
                ):
                    actual = candidate(**inputs)
                # Every joint block sees the whole padded sequence for its head shard; only the
                # padded row is excluded, and the bases come from the tagged Grams.
                assert len(calls) == len(candidate.transformer_blocks) == build_grams.call_count
                # At S=8194 the 1,024-row floor sets Q to 1,024 rows, while K takes 1/4 of the
                # sequence (2,048 rows).
                for call in build_grams.call_args_list:
                    assert (call.kwargs["q_rows"], call.kwargs["k_rows"]) == (1024, 2048)
                for lens, finite_grams in calls:
                    assert lens.tolist() == [8193] and finite_grams
            elif ce_context is not None and backend == "VANILLA":
                with patch.object(
                    h3_ulysses,
                    "ulysses_ce_exchange",
                    wraps=h3_ulysses.ulysses_ce_exchange,
                ) as ce_exchange:
                    actual = candidate(**inputs)
                masks = [call.kwargs["key_padding_mask"] for call in ce_exchange.call_args_list]
                assert [mask.flatten().tolist() for mask in masks] == [
                    [True, False],
                    [True] * 5 + [False],
                    [True] * 5 + [False],
                ]
            else:
                actual = candidate(**inputs)
                if token_tp is not None:
                    assert token_tp.plan.local_rows == 3  # five packed rows padded to six
    finally:
        if ce_context is not None:
            ce_context.close()
        if token_tp is not None:
            token_tp.close()
    torch.testing.assert_close(actual.sample, expected.sample, **tolerance)
    torch.testing.assert_close(actual.audio_sample, expected.audio_sample, **tolerance)
    if token_sharded:
        return  # The VAE does not use the transformer's TP layout.
    # Exercise the same VAE group and real gathers, including an idle tail rank
    # (3x3 tiles) and the fewer-tiles-than-ranks fallback.
    torch.manual_seed(43)
    vae = _make_vae().to(device).eval()
    for shape in ((2, 2), (10, 10), (7, 10)):
        z = torch.randn(1, 1, 3, *shape, device=device)
        with torch.inference_mode():
            expected_video = AutoencoderKLMiniMaxH3._decode_clip(vae, z)
            vae.tile_parallel_group = vgm.vae_group
            actual_video = vae._decode_clip(z)
        torch.testing.assert_close(actual_video, expected_video, rtol=0, atol=0)
    dist.barrier()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two CUDA GPUs")
@pytest.mark.parametrize("async_ulysses", [False, True], ids=["nccl", "async"])
@pytest.mark.parametrize("backend", ["VANILLA", "FA4", "TRTLLM", "FLASHINFER", "DECO"])
def test_h3_ulysses_and_parallel_vae(
    backend: str, async_ulysses: bool, run_h3_ranks, require_deco_kernels
) -> None:
    if backend == "TRTLLM" and torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("TRTLLM H3 requires SM100 or SM103")
    if backend == "FA4" and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("FA4 requires SM100 or newer")
    if backend == "DECO":
        require_deco_kernels()
        if torch.cuda.get_device_capability(1) != torch.cuda.get_device_capability(0):
            pytest.skip("DeCo-Attention on two GPUs needs two GPUs of one model")
    if torch.cuda.device_count() < 2:
        pytest.skip(f"Test requires 2 GPUs, only {torch.cuda.device_count()} available")
    run_h3_ranks(2, _logic_h3_ulysses_and_parallel_vae, backend, async_ulysses)


def _logic_h3_deco_ulysses_quant_exclusions(
    rank: int,
    world_size: int,
    mode: str,
    async_ulysses: bool,
) -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
        H3DeCoAttention,
        H3DeCoUnquantizedAttention,
        H3ScheduledQuantAttention,
        H3StepContext,
    )

    device = torch.device("cuda", rank)

    def _build_config(distributed: bool) -> DiffusionModelConfig:
        cfg = _make_model_config("DECO", async_ulysses=distributed and async_ulysses)
        cfg.pretrained_config.num_attention_heads = 4
        recipe = cfg.attention.quant_attention_config
        assert isinstance(recipe, DeCoQuantAttentionConfig)
        if mode == "ignore":
            recipe = recipe.model_copy(update={"ignore": ["transformer_blocks.0.attn"]})
        else:
            recipe = recipe.model_copy(update={"ignore_steps": [0]})
        cfg.attention = AttentionConfig(backend="CUTEDSL", quant_attention_config=recipe)
        if distributed:
            vgm = VisualGenMapping(
                world_size=world_size,
                rank=rank,
                tp_size=1,
                ulysses_size=world_size,
                parallel_vae_size=1,
            )
            cfg.visual_gen_mapping = vgm
            cfg.mapping = vgm.to_llm_mapping()
        return cfg

    torch.manual_seed(42)
    ref_cfg = _build_config(distributed=False)
    reference = MiniMaxH3Transformer3DModel(ref_cfg).to(device).eval()
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if "norm" in name and name.endswith("weight"):
                parameter.fill_(1)
            else:
                parameter.normal_(0, 0.02)

    cand_cfg = _build_config(distributed=True)
    candidate = MiniMaxH3Transformer3DModel(cand_cfg).to(device).eval()
    if async_ulysses:
        candidate.load_state_dict(_split_fused_qkv(reference.state_dict(), candidate.state_dict()))
    else:
        candidate.load_state_dict(reference.state_dict())

    b0_inner = candidate.transformer_blocks[0].attn.attn.inner
    b1_inner = candidate.transformer_blocks[1].attn.attn.inner
    if mode == "ignore":
        assert isinstance(b0_inner, H3DeCoUnquantizedAttention)
        assert isinstance(b1_inner, H3DeCoAttention)
    else:
        assert isinstance(b0_inner, H3ScheduledQuantAttention)
        assert isinstance(b1_inner, H3ScheduledQuantAttention)
        assert isinstance(b0_inner.quantized, H3DeCoAttention)
        assert isinstance(b0_inner.unquantized, H3DeCoUnquantizedAttention)

    # Odd packed length (1 text + 1 audio + 11 video = 13 -> padded to 14 across 2 Ulysses ranks).
    inputs = _inputs(device, 11)
    with torch.inference_mode():
        if mode == "ignore":
            expected = reference(**inputs)
            actual = candidate(**inputs)
            torch.testing.assert_close(actual.sample, expected.sample, rtol=2e-3, atol=2e-3)
            torch.testing.assert_close(
                actual.audio_sample, expected.audio_sample, rtol=2e-3, atol=2e-3
            )
        else:
            with (
                patch.object(
                    b0_inner.unquantized, "forward", wraps=b0_inner.unquantized.forward
                ) as unquant_spy,
                patch.object(
                    b0_inner.quantized, "forward", wraps=b0_inner.quantized.forward
                ) as quant_spy,
            ):
                for ignored in (True, False):
                    step_ctx = H3StepContext(attention_quant_ignored=ignored)
                    assert b0_inner.resolve_adapter(step_ctx) is (
                        b0_inner.unquantized if ignored else b0_inner.quantized
                    )
                    unquant_before, quant_before = unquant_spy.call_count, quant_spy.call_count
                    expected = reference(**inputs, step_context=step_ctx)
                    actual = candidate(**inputs, step_context=step_ctx)
                    assert unquant_spy.call_count - unquant_before == int(ignored)
                    assert quant_spy.call_count - quant_before == int(not ignored)
                    torch.testing.assert_close(actual.sample, expected.sample, rtol=2e-3, atol=2e-3)
                    torch.testing.assert_close(
                        actual.audio_sample, expected.audio_sample, rtol=2e-3, atol=2e-3
                    )
    dist.barrier()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two CUDA GPUs")
@pytest.mark.parametrize("async_ulysses", [False, True], ids=["nccl", "async"])
@pytest.mark.parametrize("mode", ["ignore", "ignore_steps"])
def test_h3_deco_ulysses_quant_exclusions(
    mode: str,
    async_ulysses: bool,
    run_h3_ranks: Callable[..., None],
    require_deco_kernels: Callable[..., torch.device],
) -> None:
    require_deco_kernels()
    if torch.cuda.device_count() < 2:
        pytest.skip(f"Test requires 2 GPUs, only {torch.cuda.device_count()} available")
    if torch.cuda.get_device_capability(1) != torch.cuda.get_device_capability(0):
        pytest.skip("DeCo-Attention on two GPUs needs two GPUs of one model")
    run_h3_ranks(2, _logic_h3_deco_ulysses_quant_exclusions, mode, async_ulysses)


def _logic_h3_partial_vae_groups(rank: int, world_size: int) -> None:
    device = torch.device("cuda", rank)
    for size in (1, 2, 3, 4):
        vgm = VisualGenMapping(world_size=4, rank=rank, ulysses_size=4, parallel_vae_size=size)
        torch.manual_seed(43)
        pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
        torch.nn.Module.__init__(pipeline)
        pipeline.pipeline_config = SimpleNamespace(
            parallel=SimpleNamespace(parallel_vae_size=size),
            visual_gen_mapping=vgm,
        )
        pipeline.vae = _make_vae().to(device).eval()
        # Two tiles per decoder call: several gathers per clip, the last one padded.
        pipeline.vae.max_tiles_per_decoder_call = 2
        pipeline.setup_parallel_vae()
        assert pipeline._parallel_vae_enabled == (size > 1)
        assert (pipeline.vae.tile_parallel_group is not None) == (size > 1 and rank < size)
        for shape in ((2, 2), (10, 10), (7, 10)):
            z = torch.randn(1, 1, 3, *shape, device=device)
            calls = []

            def decode_video(latents):
                calls.append("video")
                return pipeline.vae._decode_clip(latents)

            def decode_audio(latents):
                calls.append("audio")
                return latents + 1

            with torch.inference_mode():
                expected = AutoencoderKLMiniMaxH3._decode_clip(pipeline.vae, z)
                actual, audio = pipeline.decode_latents(
                    z,
                    decode_video,
                    extra_latents={"audio": (z, decode_audio)},
                )
            if rank < size:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(audio, z + 1, rtol=0, atol=0)
                assert calls == ["video", "audio"]
            else:
                assert actual is None and audio is None
                assert not calls
            # Non-VAE ranks can finish early; all ranks must remain alive
            # until the VAE group's collectives finish.
            dist.barrier()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires four CUDA GPUs")
def test_h3_partial_vae_groups(run_h3_ranks) -> None:
    if torch.cuda.device_count() < 4:
        pytest.skip(f"Test requires 4 GPUs, only {torch.cuda.device_count()} available")
    run_h3_ranks(4, _logic_h3_partial_vae_groups)


class _SumAttention:
    num_heads = 2
    head_dim = 16
    heads_first = False

    def support_fused_qkv(self) -> bool:
        return False

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        return q + k + v


def _logic_h3_ulysses_head_groups(rank: int, world_size: int, backend: str) -> None:
    if backend == "FA4":
        from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import flash_attention_4

        with patch.object(
            flash_attention_4,
            "flash_attention_4",
            wraps=flash_attention_4.flash_attention_4,
        ) as attn:
            _logic_h3_ulysses_and_parallel_vae(rank, world_size, backend, head_plan="per_head")
        calls = [call for call in attn.call_args_list if call.kwargs["seqused_k"] is not None]
        for call, valid in zip(calls, (1, 1, 5, 5, 5, 5), strict=True):
            q = call.args[0]
            assert q.dtype == torch.bfloat16 and q.shape[:3] == (1, valid + 1, 1)
            assert call.kwargs["seqused_k"].tolist() == [valid]
        return

    with patch.object(
        F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
    ) as attn:
        _logic_h3_ulysses_and_parallel_vae(rank, world_size, backend, head_plan="whole")

    # The unsharded reference is unpadded. Each distributed SDPA call receives the
    # full local head group and mask for the text refiner or a joint block.
    calls = [call for call in attn.call_args_list if call.kwargs["attn_mask"] is not None]
    for call, valid in zip(calls, (1, 5, 5), strict=True):
        q = call.args[0]
        assert q.dtype == torch.bfloat16 and q.shape[:3] == (1, 2, valid + 1)
        assert call.kwargs["attn_mask"].flatten().tolist() == [True] * valid + [False]

    # The H3 V2 catalog route remains active across a non-fullgraph compile break.
    from torch._dynamo.testing import CompileCounterWithBackend

    group = dist.group.WORLD
    context = _PipelineUlyssesCEContext(torch.device("cuda", rank))
    exchange = context.get_exchange(group, "per_head")
    grouped = H3UlyssesAttention(_SumAttention(), group, ce_exchange=exchange, head_plan="per_head")
    other = H3UlyssesAttention(_SumAttention(), group, ce_exchange=exchange, head_plan="per_head")
    native = H3UlyssesAttention(_SumAttention(), group, None)
    counter = CompileCounterWithBackend("eager")

    def compiled_call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return grouped.forward(q * 1, k, v) + 0

    context.prepare()
    try:
        torch.manual_seed(73 + rank)
        q, k, v = [
            torch.randn(1, 3, 2 * world_size, 16, device="cuda", dtype=torch.bfloat16)
            for _ in range(3)
        ]
        with torch.inference_mode():
            expected = native.forward(q, k, v)
            actual = torch.compile(compiled_call, backend=counter, fullgraph=False)(q, k, v)
        assert counter.frame_count >= 1
        assert grouped._ce_warmed_shapes
        assert not other._ce_warmed_shapes
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        context.close()

    single_head_inner = _SumAttention()
    single_head_inner.num_heads = 1
    torch.manual_seed(74 + rank)
    single_head_qkv = [
        torch.randn(1, 3, world_size, 16, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    native = H3UlyssesAttention(single_head_inner, group, None)
    with torch.inference_mode():
        reference = native.forward(*single_head_qkv)
    for plan in ("whole", "per_head", "auto"):
        context = _PipelineUlyssesCEContext(torch.device("cuda", rank))
        exchange = context.get_exchange(group, plan)
        grouped = H3UlyssesAttention(single_head_inner, group, ce_exchange=exchange, head_plan=plan)
        context.prepare()
        try:
            with (
                torch.inference_mode(),
                patch.object(exchange, "acquire", wraps=exchange.acquire) as acquire,
            ):
                actual = grouped.forward(*single_head_qkv)
            assert acquire.call_count == (0 if plan == "auto" else 1)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        finally:
            context.close()

    # Exercise two real H3 Vanilla attention groups at a supported BF16 width.
    context = _PipelineUlyssesCEContext(torch.device("cuda", rank))
    exchange = context.get_exchange(group, "4,4")
    inner = H3VanillaAttention(num_heads=8, head_dim=16)
    grouped = H3UlyssesAttention(inner, group, ce_exchange=exchange, head_plan="4,4")
    native = H3UlyssesAttention(inner, group)
    context.prepare()
    try:
        torch.manual_seed(75 + rank)
        qkv = [
            torch.randn(1, 3, 8 * world_size, 16, device="cuda", dtype=torch.bfloat16)
            for _ in range(3)
        ]
        mask = torch.tensor([[True] * (3 * world_size - 1) + [False]], device="cuda")
        with torch.inference_mode():
            reference = native.forward(*qkv, key_padding_mask=mask)
            with patch.object(
                F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
            ) as sdpa:
                actual = grouped.forward(*qkv, key_padding_mask=mask)
        assert [call.args[0].shape[1] for call in sdpa.call_args_list] == [4, 4]
        torch.testing.assert_close(actual, reference, rtol=2e-3, atol=2e-3)
    finally:
        context.close()

    # Without the BF16 SDPA width floor, this shape would split into (1, 1).
    context = _PipelineUlyssesCEContext(torch.device("cuda", rank))
    exchange = context.get_exchange(group, "auto")
    context.prepare()
    try:
        assert exchange.sm_count > 0
        local_rows = exchange.sm_count * 256 // world_size
        vanilla = H3UlyssesAttention(
            H3VanillaAttention(num_heads=2, head_dim=16),
            group,
            ce_exchange=exchange,
            head_plan="auto",
        )
        qkv = [
            torch.empty(1, local_rows, 2 * world_size, 16, device="cuda", dtype=torch.bfloat16)
            for _ in range(3)
        ]
        with (
            torch.inference_mode(),
            patch.object(
                exchange,
                "acquire",
                side_effect=AssertionError("narrow CE group acquired"),
            ) as acquire,
        ):
            assert vanilla._try_head_groups(*qkv, {}) is None
        acquire.assert_not_called()
    finally:
        context.close()


@pytest.mark.parametrize(
    "plan,severity",
    [("per_head", logger.WARNING), ("2,1", logger.WARNING), ("auto", logger.INFO)],
)
@pytest.mark.cpu_only
def test_h3_unsupported_ce_plan_logs_native_fallback_once(plan: str, severity: str) -> None:
    """The V2 wrapper keeps CUTEDSL on native Ulysses and reports CE ineligibility."""

    config = SimpleNamespace(
        attention=SimpleNamespace(
            backend="CUTEDSL", quant_attention_config=None, sparse_attention_config=None
        ),
        attention_metadata_state={},
        parallel=SimpleNamespace(ulysses_head_plan=plan),
    )
    inner = H3CuteFMHAAttention(None, num_heads=2, head_dim=16)
    mapping = SimpleNamespace(ulysses_size=2, ulysses_group=object())
    with (
        patch.object(dist, "get_world_size", return_value=2),
        patch.object(dist, "get_rank", return_value=0),
        patch.object(logger, "_appeared_keys", set()),
        patch.object(logger, "log", wraps=logger.log) as emitted,
    ):
        for _ in range(2):
            wrapped = wrap_parallel_attention(
                inner,
                visual_gen_mapping=mapping,
                async_ulysses=False,
                config=config,
            )
            assert isinstance(wrapped, H3UlyssesAttention)
            assert wrapped.ce_exchange is None
    logged = [call for call in emitted.call_args_list if "Ulysses CE" in str(call)]
    assert len(logged) == 1
    assert logged[0].args[0] == severity
    assert ("head plan" if plan != "auto" else "auto") in str(logged[0])
    assert "CUTEDSL" in str(logged[0])


@pytest.mark.cpu_only
def test_h3_auto_with_too_few_heads_skips_ce_setup() -> None:
    config = SimpleNamespace(
        attention=SimpleNamespace(
            backend="VANILLA", quant_attention_config=None, sparse_attention_config=None
        ),
        parallel=SimpleNamespace(ulysses_head_plan="auto"),
    )
    mapping = SimpleNamespace(ulysses_size=2, ulysses_group=object())
    runtime = H3AttentionRuntime()
    runtime.ulysses_ce_context = SimpleNamespace(
        get_exchange=lambda *_: pytest.fail("CE exchange created for an unsplittable plan")
    )
    with (
        patch.object(dist, "get_world_size", return_value=2),
        patch.object(dist, "get_rank", return_value=0),
    ):
        wrapped = wrap_parallel_attention(
            H3VanillaAttention(num_heads=2, head_dim=16),
            visual_gen_mapping=mapping,
            async_ulysses=False,
            config=config,
            runtime=runtime,
        )
    assert isinstance(wrapped, H3UlyssesAttention)
    assert wrapped.ce_exchange is None


@pytest.mark.parametrize("backend", ["VANILLA", "FA4"])
@pytest.mark.cpu_only
def test_h3_explicit_head_plan_validated_during_construction(backend: str) -> None:
    exchange = object()
    plan = "4,4" if backend == "VANILLA" else "2,1"
    config = SimpleNamespace(
        attention=SimpleNamespace(
            backend=backend, quant_attention_config=None, sparse_attention_config=None
        ),
        attention_metadata_state={},
        parallel=SimpleNamespace(ulysses_head_plan=plan),
        torch_compile=SimpleNamespace(enable=False, enable_fullgraph=False),
    )
    mapping = SimpleNamespace(ulysses_size=2, ulysses_group=object())
    runtime = H3AttentionRuntime()
    runtime.ulysses_ce_context = SimpleNamespace(get_exchange=lambda *_: exchange)
    head_dim = 128 if backend == "FA4" else 16
    with patch.object(dist, "get_world_size", return_value=2):
        adapter = H3FA4Attention if backend == "FA4" else H3VanillaAttention
        valid = adapter(num_heads=8 if backend == "VANILLA" else 3, head_dim=head_dim)
        wrapped = wrap_parallel_attention(
            valid,
            visual_gen_mapping=mapping,
            async_ulysses=False,
            config=config,
            runtime=runtime,
        )
        assert isinstance(wrapped, H3UlyssesAttention)
        assert wrapped.ce_exchange is exchange
        if backend == "VANILLA":
            config.parallel.ulysses_head_plan = "per_head"
            with pytest.raises(ValueError, match="at least 4"):
                wrap_parallel_attention(
                    valid,
                    visual_gen_mapping=mapping,
                    async_ulysses=False,
                    config=config,
                    runtime=runtime,
                )
            config.parallel.ulysses_head_plan = plan
        invalid = adapter(num_heads=7 if backend == "VANILLA" else 2, head_dim=head_dim)
        with pytest.raises(ValueError, match=f"sum to {invalid.num_heads}"):
            wrap_parallel_attention(
                invalid,
                visual_gen_mapping=mapping,
                async_ulysses=False,
                config=config,
                runtime=runtime,
            )


@pytest.mark.parametrize("backend", ["VANILLA", "FA4"])
def test_h3_ulysses_head_groups(backend: str, run_h3_ranks: Callable[..., None]) -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("H3 copy-engine Ulysses requires two GPUs")
    devices = [torch.cuda.get_device_properties(rank) for rank in range(2)]
    gpu_specs = {(device.major, device.minor, device.multi_processor_count) for device in devices}
    if len(gpu_specs) != 1 or (devices[0].major, devices[0].minor) not in ((10, 0), (10, 3)):
        pytest.skip("H3 copy-engine Ulysses requires two matching SM100 or SM103 GPUs")
    member_ids = [str(device.uuid) for device in devices]
    for rank in range(2):
        with torch.cuda.device(rank):
            reason = _peer_atomics_error(member_ids)
        if reason.startswith("native peer atomics unavailable"):
            pytest.skip(reason)
        assert not reason, reason
    run_h3_ranks(2, _logic_h3_ulysses_head_groups, backend)


def test_h3_token_sharded_tensor_parallel(run_h3_ranks) -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires two CUDA GPUs")
    run_h3_ranks(
        2,
        _logic_h3_ulysses_and_parallel_vae,
        "VANILLA",
        tp_size=2,
        ulysses_size=1,
        token_sharded=True,
    )


@pytest.mark.parametrize("tp_size,ulysses_size", [(2, 1), (4, 1), (2, 2)])
@pytest.mark.parametrize("backend", ["VANILLA", "FA4", "TRTLLM", "FLASHINFER"])
def test_h3_tensor_parallel(tp_size: int, ulysses_size: int, backend: str, run_h3_ranks) -> None:
    world_size = tp_size * ulysses_size
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size} CUDA GPUs")
    if backend == "TRTLLM" and torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("TRTLLM H3 requires SM100 or SM103")
    if backend == "FA4" and torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("FA4 requires SM100 or newer")
    run_h3_ranks(
        world_size,
        _logic_h3_ulysses_and_parallel_vae,
        backend,
        tp_size=tp_size,
        ulysses_size=ulysses_size,
    )
