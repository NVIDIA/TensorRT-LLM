<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Cosmos3-Nano-Sim-Transfer

The offline pipeline converts one precomputed depth, segmentation (`seg`), edge,
or blur video and a text prompt into RGB video. It uses the checkpoint's four-step
stochastic sampler, one latent frame at a time. No starting RGB frame is required.
This implementation targets single-GPU BF16 inference with eager execution.
Synthetic warmup is skipped even when compilation resolutions or frame counts
are configured, because generation requires a real control clip.

Install PyAV (`pip install 'av>=16,<20'`) and the system `ffmpeg` encoder before running.

```bash
TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1 python examples/visual_gen/models/cosmos3/cosmos3_sim_transfer.py \
  --model nvidia/Cosmos3-Nano-Sim-Transfer \
  --control example1_depth.mp4 --hint depth \
  --prompt example1_upsampled_prompt.json \
  --height 640 --width 640 --num-frames 600 --fps 30 --seed 42 \
  --kv_cache_inference_size 30 --attention_sink_size 3 --no-emphasize-control \
  --output_path depth_rgb.mp4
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

Set engine-level `pipeline_config.kv_cache_inference_size` and
`pipeline_config.attention_sink_size` through `--visual_gen_args` YAML or the
example's corresponding flags. An omitted value comes from the checkpoint
(51 and 1 in the pinned export). The window counts latent-frame pairs, including
sinks and the current frame; require `0 <= attention_sink_size <= kv_cache_inference_size - 2`.
The runtime always evicts beyond this window, even though the export declares
`conditioning.no_eviction=true`. The **30/3 settings above are an explicit
vLLM-Omni comparison recipe**, not checkpoint defaults.

Text KV stays resident. Before each new frame pair, the cache keeps the first sink
pairs and the most recent remaining pairs. Only clean control/RGB KV is committed;
noisy denoising KV uses scratch space. Absolute rotary positions do not change
when old frames are evicted. Each request starts with a fresh cache.
Short clips reserve KV storage only for their latent-frame count, up to the history window.

The prompt limit uses the family parameter `extra_params.max_sequence_length`;
oversized prompts fail instead of being truncated. Supported request controls
and defaults are declared in the pipeline's `extra_param_specs`.

When both dimensions are omitted, the control header selects a patch-aligned
480-tier size with at most 3% aspect-ratio distortion. Explicit dimensions must
also meet that limit; specify both or neither. When frame count and FPS are
omitted, the output uses the control's FPS. An explicit frame count keeps the
configured FPS unless the request also specifies FPS. Direct `forward` calls
with omitted FPS use the control header.

This offline API stores the full control clip and completed output video, so
these still occupy memory proportional to clip length. Attention history is bounded.
Before decoding, the pipeline caps source frames at 3840x2160 pixels and resized
control storage at 4 GiB (counted as RGB FP32). These are allocation limits, not
a guarantee that every admitted request fits available device memory.
Streaming, multi-GPU execution, quantization, sparse attention, CUDA graphs,
torch.compile and denoiser cache acceleration are unsupported; incompatible
engine configurations fail at startup. Use the dedicated example in this guide.

## Shared YAML configuration

The dedicated example accepts `--visual_gen_args sim_transfer.yaml`. Use the same
file with `trtllm-serve nvidia/Cosmos3-Nano-Sim-Transfer --visual_gen_args sim_transfer.yaml`:

```yaml
torch_compile_config:
  enable: false
cuda_graph_config:
  enable: false
attention_config:
  backend: TRTLLM
pipeline_config:
  kv_cache_inference_size: 30
  attention_sink_size: 3
```

The existing VisualGen serving API carries encoded control media through
`extra_params`, for example `{"edge": {"control": "<base64-encoded video bytes>",
"control_weight": 1.0}}`. Send one control and a text prompt; never a local filesystem
path as control bytes. See the family serving guide for the request endpoint and
media encoding contract. The offline example is the validated entry point for this PR.

## Validation

CPU tests cover request contracts, real video headers and resize semantics,
prompt limits, padding, seed wrapping, and exact cache contents across eviction.
The single-GPU pre-merge test exercises this example across an eviction boundary
and compares against pinned vLLM-Omni images. Its sampled frames and acceptance
thresholds are defined in `test_visual_gen_sim_transfer.py`; reference settings
and hashes live in `test_data/sim_transfer/provenance.json` beside that test.
The GPU test expects the checkpoint at
`$LLM_MODELS_ROOT/Cosmos3-Nano-Sim-Transfer` and the pinned official sample files
in the Hugging Face cache (pre-download them for offline runs).

The example requests the TRTLLM attention backend. Text self-attention uses
TRTLLM kernels; the generator selects the shared cuDNN fused attention backend
because its text and frame history make K/V longer than Q. Explicit VANILLA
attention remains available as a correctness reference.
Sim-Transfer shares cuDNN graphs across layers within each request and releases them when the request ends.
Distinct prompt lengths do not accumulate graphs in the process cache.
