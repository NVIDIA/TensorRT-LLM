<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cosmos3-Nano-Sim-Transfer

The offline pipeline converts one precomputed depth, segmentation (`seg`), edge,
or blur video and a text prompt into RGB video. It uses the checkpoint's four-step
stochastic sampler, one latent frame at a time. No starting RGB frame is required.
This implementation targets single-GPU BF16 inference with eager execution.
Synthetic warmup is skipped even when compilation resolutions or frame counts
are configured, because generation requires a real control clip.

Install PyAV (`pip install av`) and the system `ffmpeg` encoder before running.

```bash
TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1 python examples/visual_gen/models/cosmos3_sim_transfer.py \
  --model nvidia/Cosmos3-Nano-Sim-Transfer \
  --control example1_depth.mp4 --hint depth \
  --prompt example1_upsampled_prompt.json \
  --height 640 --width 640 --num-frames 600 --fps 30 --seed 42 \
  --window-frames 30 --sink-frames 3 --no-emphasize-control \
  --output depth_rgb.mp4
```

The example accepts either a plain text prompt, a structured JSON caption, or the
published example1 wrapper containing a `prompt` field. Input assets are available
in the model's [sample data](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer/tree/main/assets/sample_data).
The command disables guardrails for comparison with the reference runtime;
omit the environment variable to use installed Cosmos guardrails.

For example2 edge/blur, use the corresponding control and prompt files, `--height
480 --width 832 --num-frames 121 --seed 2025`, and leave control emphasis enabled.
Generation parameters and encoded control bytes are passed through the existing
`VisualGen` API; the example demonstrates the complete request.

## Bounded history

`window_frames` counts latent-frame pairs, including sink frames and the current
frame. Each pair contains control and clean RGB KV; the text KV is retained
separately. Before each new pair, the pipeline keeps the first `sink_frames` pairs
and the most recent `window_frames - sink_frames - 1` pairs. Noisy denoising KV is
never committed. RoPE positions remain absolute after eviction. The default is a
30-frame window with three sinks, matching the vLLM comparison configuration.
Require `0 <= sink_frames < window_frames`.

Text is encoded once per request. `max_prompt_tokens` defaults to 4096; oversized
prompts are rejected without truncation. Every request starts a fresh cache.
This is an offline API: the full control clip and completed output video still
occupy memory proportional to clip length, while attention history stays bounded.

## Validation

CPU tests cover exact sink/recent-pair retention over repeated eviction, empty-tail
windows, prompt metadata, segmentation label preservation, and fractional depth
resizing. A single-GPU pre-merge test runs the standalone edge example through
the public API and compares frames 0, 60, and 120 to pinned vLLM-Omni reference
images using LPIPS (mean <= 0.10, maximum <= 0.15). Its 31 latent frames cross the
30-frame eviction boundary. The reference provenance and inputs live under
`tests/integration/defs/examples/visual_gen/test_data/sim_transfer`.
The GPU test expects the checkpoint at
`$LLM_MODELS_ROOT/Cosmos3-Nano-Sim-Transfer`.
