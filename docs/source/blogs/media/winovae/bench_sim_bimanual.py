# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Time paired 901-frame Sim-Bimanual generation runs on one B300."""

from __future__ import annotations

import argparse
import functools
import json
import os
import statistics
import time
from pathlib import Path

import torch

from tensorrt_llm import VisualGen, VisualGenArgs
from tensorrt_llm._torch.visual_gen.models.cosmos3 import pipeline_sim
from tensorrt_llm._torch.visual_gen.models.wan.vae_loader import _load_native_vae
from tensorrt_llm._torch.visual_gen.models.wan.wan_vae import (
    WanVAE,
    WanVAEConfig,
    _channels_last_3d_if_needed,
    unpatchify,
)
from tensorrt_llm._torch.visual_gen.models.wan.wino_vae import WinoVae
from tensorrt_llm.visual_gen.params import MediaRef, VisualGenParams


class _StreamingWanVAE(WanVAE):
    """Run stock BF16 Wan decoder chunks with a clip-long causal cache."""

    def __init__(self, config: WanVAEConfig) -> None:
        super().__init__(config)
        self._stream_cache = None
        self._first_chunk = True

    def decode_stream_start(self) -> None:
        self._stream_cache = [None] * self._cached_conv_counts["decoder"]
        self._first_chunk = True

    def decode_stream_step(self, latents: torch.Tensor) -> torch.Tensor:
        latents = latents.to(self.dtype)
        latents = _channels_last_3d_if_needed(latents)
        features = self.post_quant_conv(latents)
        frames = self.decoder(
            features,
            feat_cache=self._stream_cache,
            feat_idx=[0],
            first_chunk=self._first_chunk,
        )
        self._first_chunk = False
        if self.config.patch_size is not None:
            frames = unpatchify(frames, patch_size=self.config.patch_size)
        return torch.clamp(_channels_last_3d_if_needed(frames), min=-1.0, max=1.0)

    def decode_stream_end(self) -> None:
        self._stream_cache = None


class _NormalizedInputDecoder(pipeline_sim._ChunkDecoder):
    """Apply the native latent de-normalization before submitting each chunk."""

    def __init__(self, pipe: pipeline_sim.Cosmos3SimPipeline, frame_count: int) -> None:
        self._pipe = pipe
        super().__init__(pipe.vae, None, frame_count)

    def submit(self, chunk: torch.Tensor) -> None:
        super().submit(self._pipe._scale_latents_for_decode(chunk))


@torch.inference_mode()
def _verify_native_stream(vae: _StreamingWanVAE) -> float:
    # The whole-clip native decoder uses the same first-frame and two-frame boundaries.
    device = next(vae.parameters()).device
    gen = torch.Generator(device=device).manual_seed(126)
    latents = torch.randn(
        (1, vae.config.z_dim, 5, 30, 52), generator=gen, dtype=vae.dtype, device=device
    )
    expected = vae.decode(latents, temporal_chunk_size=2).sample
    vae.decode_stream_start()
    try:
        observed = torch.cat(
            [
                vae.decode_stream_step(latents[:, :, part])
                for part in (slice(0, 1), slice(1, 3), slice(3, 5))
            ],
            dim=2,
        )
    finally:
        vae.decode_stream_end()
    error = (observed.float() - expected.float()).norm() / expected.float().norm()
    result = float(error.item())
    if not result <= 0.003:
        raise RuntimeError(f"Native streaming adapter failed parity (relative L2 {result})")
    return result


def _load_bf16_vae(
    self: pipeline_sim.Cosmos3SimPipeline, checkpoint_dir: str, device: torch.device
) -> _StreamingWanVAE:
    vae = _load_native_vae(_StreamingWanVAE, checkpoint_dir, device, torch.bfloat16)
    parity = _verify_native_stream(vae)
    torch.cuda.empty_cache()
    print(f"SIMBENCH adapter={type(vae).__name__} dtype={vae.dtype} native_rel_l2={parity}")
    return vae


def _start_bf16_chunk_decoder(
    self: pipeline_sim.Cosmos3SimPipeline, num_latent_frames: int
) -> _NormalizedInputDecoder | None:
    if not self._streams_decode():
        return None
    if self._decode_device is not None:
        raise RuntimeError("This benchmark compares single-GPU streaming decode.")
    return _NormalizedInputDecoder(self, self._pixel_frames(num_latent_frames))


# VisualGen uses multiprocessing spawn, so install this adapter on re-import in the worker.
if __name__ == "__mp_main__" and "WINO_SIM_BENCH_BACKEND" in os.environ:
    backend = os.environ["WINO_SIM_BENCH_BACKEND"]
    if backend == "bf16_wan":
        pipeline_sim.Cosmos3SimPipeline._load_vae = _load_bf16_vae
        pipeline_sim.Cosmos3SimPipeline._start_chunk_decode = _start_bf16_chunk_decoder
    elif backend == "winovae":
        load_wino = pipeline_sim.Cosmos3SimPipeline._load_vae

        @functools.wraps(load_wino)
        def _load_verified_wino(self, *args, **kwargs) -> WinoVae:
            vae = load_wino(self, *args, **kwargs)
            if type(vae) is not WinoVae:
                raise TypeError(type(vae))
            print(f"SIMBENCH adapter={type(vae).__name__} dtype={vae.dtype} options={vae.options}")
            return vae

        pipeline_sim.Cosmos3SimPipeline._load_vae = _load_verified_wino
    else:
        raise ValueError(backend)


def _request_params(
    engine: VisualGen, spec: dict, image: Path, trajectory: dict
) -> VisualGenParams:
    params = engine.default_params
    params.image_reference = [MediaRef(content=str(image), format="path")]
    params.frame_rate = float(spec["fps"])
    params.seed = int(spec["seed"])
    params.extra_params.update(
        action_mode="forward_dynamics",
        domain_name=trajectory["domain_names"],
        action_chunk_size=int(spec["num_frames"]) - 1,
        action=trajectory["action"],
        use_guardrails=False,
        output_type="video",
        enable_audio=False,
    )
    return params


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("bf16_wan", "winovae"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--request", type=Path, required=True, help="JSON with prompt, fps, seed and num_frames"
    )
    parser.add_argument("--image", type=Path, required=True, help="Initial RGB image at 832 by 480")
    parser.add_argument(
        "--actions", type=Path, required=True, help="Normalized JSON with action and domain_names"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.warmups < 0 or args.repeat < 1:
        parser.error("--warmups must be nonnegative and --repeat must be positive")

    spec = json.loads(args.request.read_text())
    trajectory = json.loads(args.actions.read_text())
    image = args.image.resolve(strict=True)
    expected_shape = (901, 480, 832, 3)
    if (
        spec["num_frames"] != expected_shape[0]
        or len(trajectory["action"]) != expected_shape[0] - 1
        or len(trajectory["domain_names"]) != len(trajectory["action"])
    ):
        parser.error("Expected 901 frames and 900 action rows with one domain name per row")
    if torch.cuda.device_count() != 1 or "B300" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected one visible NVIDIA B300 GPU")
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["WINO_SIM_BENCH_BACKEND"] = args.backend

    engine = VisualGen(model=args.checkpoint, args=VisualGenArgs.from_yaml(args.config))
    timings = []
    try:
        with (args.output / "samples.jsonl").open("w", buffering=1) as samples:
            for iteration in range(args.warmups + args.repeat):
                params = _request_params(engine, spec, image, trajectory)
                start = time.perf_counter()
                output = engine.generate(inputs=spec["prompt"], params=params)
                elapsed = time.perf_counter() - start
                if output.error:
                    raise RuntimeError(output.error)
                shape = tuple(output.video.shape)
                if shape not in (expected_shape, (1, *expected_shape)):
                    raise ValueError(f"Generated {shape}, expected one clip of {expected_shape}")
                phase = "warmup" if iteration < args.warmups else "timed"
                line = json.dumps(
                    {"iteration": iteration, "phase": phase, "wall_s": elapsed, "shape": shape}
                )
                print(line, flush=True)
                samples.write(line + "\n")
                if phase == "timed":
                    timings.append(elapsed)
                del output
    finally:
        engine.shutdown()
    print(f"{args.backend}: median generation latency {statistics.median(timings):.3f} s")


if __name__ == "__main__":
    main()
