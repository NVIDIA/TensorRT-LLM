<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Visual generation evaluation

**Table of contents**

- [Image generation evaluation](#image-generation-evaluation)
  - [Qwen Image Bench](#qwen-image-bench)
- [Video generation evaluation](#video-generation-evaluation)
  - [Generate references and targets](#generate-references-and-targets)
  - [LPIPS](#lpips)
  - [PSNR and SSIM](#psnr-and-ssim)

  - [Latent RMSE](#latent-rmse)

`image_generation_eval` and `video_generation_eval` use separate generator and evaluator configurations:

* `--config generator.yaml` configures the VisualGen generator and its
  `generation_params` (for example, seed, resolution, frame count, and inference steps).
* `--evaluator-options evaluator.yaml` configures the scoring evaluator.
  Its accepted keys depend on the selected evaluator; unknown keys are rejected.

Both commands require `--prompts` and `--output-dir`. The prompt file accepts
one prompt per line, a JSON list in a file ending in `.json`, or JSONL records such as:

```json
{"id": 1, "prompt": "A red fox walking through snow"}
{"id": 2, "prompt": "A cat sitting on a windowsill"}
```

Integer IDs are accepted and converted to strings internally. IDs label results;
video filenames follow zero-based prompt order, not the ID value.

Use `--num-samples N` to evaluate only the first N prompts.

## Image generation evaluation

### Qwen Image Bench

`image_generation_eval` generates images and scores them with Qwen Image Bench.
Pass the generator checkpoint with `--model` and the evaluator checkpoint with
`--evaluator`. The evaluator currently requires a local checkpoint directory
containing `config.json`; its directory name must contain `qwen-image-bench`
(case-insensitive, with underscores also accepted in place of hyphens).

```bash
trtllm-eval --model /path/to/image-model image_generation_eval \
  --config generator.yaml \
  --evaluator /path/to/Qwen-Image-Bench \
  --evaluator-options qwen-image-bench.yaml \
  --prompts prompts.jsonl \
  --output-dir results
```

The evaluator YAML is optional; omit `--evaluator-options` to use all defaults.
For example, this file specifies the default token budgets and sampling settings:

```yaml
max_tokens: 4096
max_num_tokens: 8192
max_seq_len: 8192
kv_cache_max_tokens: 8192
max_batch_size: 1
temperature: 0.0
top_k: 1
top_p: 1.0
repetition_penalty: 1.05
```

All supported evaluator YAML keys are listed below. These configure the evaluator,
not the image generator.

| Key | Default | Meaning |
| --- | --- | --- |
| `image_data_format` | `pt` | Format passed to the image loader for image paths; the default loads PyTorch image tensors. |
| `max_tokens` | `4096` | Maximum generated tokens per evaluator response for a dimension. |
| `max_num_tokens` | `8192` | Evaluator runtime token budget per scheduling iteration. |
| `max_seq_len` | `8192` | Maximum evaluator sequence length, including input and generated tokens. |
| `kv_cache_max_tokens` | `8192` | Maximum tokens allocated to the evaluator's KV cache. |
| `max_batch_size` | `1` | Evaluator runtime batch capacity; this does not change the number of images generated per prompt. |
| `temperature` | `0.0` | Evaluator sampling temperature. |
| `top_k` | `1` | Evaluator top-k sampling setting. |
| `top_p` | `1.0` | Evaluator nucleus-sampling setting. |
| `repetition_penalty` | `1.05` | Evaluator sampling repetition penalty. |
| `use_fast_processor` | `false` | Request the fast Hugging Face processor implementation. |
| `trust_remote_code` | `false` | Allow custom checkpoint code when loading the evaluator model and processor. |
| `enable_block_reuse` | `false` | Enable evaluator KV-cache block reuse. |
| `include_raw_outputs` | `false` | Retain raw dimension responses in the evaluator's Python result objects. The image-generation CLI report does not currently serialize these raw responses. |

Do not put `model`, `type`, or `backend` in this YAML; use `--evaluator`
for the checkpoint. LPIPS options such as `reference_dir`, `generated_dir`,
`net`, and `device` are not Qwen Image Bench options. This evaluator scores
the generated image against its prompt and evaluation criteria, without a
reference image directory.

Select dimensions with repeated `--criteria` flags, not YAML entries. Available
values are `Quality`, `Aesthetics`, `Alignment`, `Real-world Fidelity`, and
`Creative Generation`. All five are evaluated when `--criteria` is omitted;
quote dimension names containing spaces on the command line.

## Video generation evaluation

### Generate references and targets

The target checkpoint always comes from root `--model`; a `model` field in
the target `--config` does not select a different checkpoint. Only
`--reference-config` can override the reference checkpoint with `model`,
otherwise it uses root `--model`.


LPIPS, PSNR, SSIM, and latent RMSE compare a target against a reference. To generate both in one
command, supply the following inputs:

| Input | CLI option | Purpose |
| --- | --- | --- |
| Target model | `--model` | Checkpoint used for target generation; placed before the subcommand. |
| Target generation YAML | `--config` | Target runtime settings and `generation_params`. |
| Reference generation YAML | `--reference-config` | Baseline runtime settings and `generation_params`; optional `model` selects the reference checkpoint instead of root `--model`. |
| Evaluation YAML | `--evaluator-options` | Optional metric settings; omit to use defaults. |
| Prompt list | `--prompts` | The same ordered prompts are used for both generations. |
| Report directory | `--output-dir` | Destination for JSON reports. |

Choose the metric with `--evaluator lpips`, `psnr`, `ssim`, or `rmse`. With these
inputs, the toolkit handles reference generation, target generation, artifact
pairing, scoring, aggregation, and report writing. No separate baseline-generation
script or manually populated reference directory is needed. Both models run in
the current TRTLLM installation; the reference YAML does not select a different
TRTLLM version. Generation settings are independent, so the target config does
not inherit settings from the reference config.

For any video evaluator, pass `--reference-config baseline.yaml` to generate the
baseline as part of evaluation. This YAML uses the same VisualGen arguments and
`generation_params` structure as the target `--config`, with an optional `model`
field (defaults to the root `--model`). Specify the same prompts, seed, dimensions,
frame count, and scheduler settings in both configurations for a controlled
comparison; only change the model settings you intend to evaluate. Each side's
actual generation parameters are recorded in `results.json`.

For example, create `baseline.yaml` with your BF16 generation settings, and
`target.yaml` with identical generation parameters plus dynamic FP8 quantization:

```yaml
# baseline.yaml (model is optional)
model: /path/to/MiniMax-H3
generation_params:
  seed: 42
  height: 256
  width: 256
  num_frames: 124
  frame_rate: 24
  num_inference_steps: 4
```

Copy those generation parameters into `target.yaml` and add:

```yaml
quant_config:
  quant_algo: FP8_BLOCK_SCALES
  dynamic: true
```

For LPIPS, an optional evaluation config can select the scoring backbone and
device (these values are also the defaults):

```yaml
# lpips.yaml
net: alex
device: cpu
```

```bash
trtllm-eval --model /path/to/MiniMax-H3 video_generation_eval \
  --config target.yaml \
  --reference-config baseline.yaml \
  --evaluator lpips \
  --evaluator-options lpips.yaml \
  --prompts prompts.json \
  --output-dir results/lpips \
  --artifacts-dir comparisons
```

For PSNR, SSIM, and RMSE, there are currently no additional scoring options in this mode.
Omit `--evaluator-options`, or pass an `rmse.yaml` containing an empty mapping:

```yaml
# rmse.yaml
{}
```

```bash
trtllm-eval --model /path/to/MiniMax-H3 video_generation_eval \
  --config target.yaml \
  --reference-config baseline.yaml \
  --evaluator rmse \
  --evaluator-options rmse.yaml \
  --prompts prompts.json \
  --output-dir results/rmse \
  --artifacts-dir comparisons
```

Keep `--config` after `video_generation_eval`: it is a subcommand option.
Each invocation scores one metric; select the desired metric with `--evaluator`.

LPIPS, PSNR, and SSIM compare decoded video frames; they do not score audio. RMSE automatically requests
latent outputs for both passes. The command generates one reference and one target
per prompt: it finishes the reference pass and closes that model before loading
the target, so both models do not need to fit in GPU memory simultaneously.
This two-pass mode supports internally spawned workers, but rejects external
multi-rank `torchrun`/`srun` launches before generation. For those launches,
generate the baseline separately and supply `reference_dir` instead.

`--artifacts-dir comparisons` retains both sets of artifacts in a unique
`comparisons/trtllm-eval-*/reference/` and `target/` directory, using prompt-order
filenames (`0000.mp4` for decoded-video metrics, `0000.safetensors` for RMSE). Omitting
`--artifacts-dir` uses temporary storage that is removed after evaluation, including
on failure. Reports remain in `--output-dir`; `artifacts_retained` indicates
whether the artifact paths in the report are still available. Explicitly retained
artifacts are kept on failure as well, for inspection.

`--evaluator-options` is optional with `--reference-config`; use it for LPIPS
`net`/`device` overrides. Do not combine reference generation with `reference_dir`
or `generated_dir` in that YAML. Existing-directory evaluation is unchanged and
still uses `reference_dir` as described below. `--artifacts-dir` applies only to
reference-generation mode.

### LPIPS

Select LPIPS with `video_generation_eval --evaluator lpips`. To generate the
reference automatically, use [Generate references and targets](#generate-references-and-targets)
above; the evaluator YAML is optional in that mode.

To use existing baseline videos instead, omit `--reference-config` and supply
an `--evaluator-options` YAML file:

```yaml
reference_dir: baselines
generated_dir: generated  # Optional: score existing videos instead of generating them.
net: alex                 # Optional; default: alex.
device: cpu               # Optional; default: cpu.
```

| Key | Default | Meaning |
| --- | --- | --- |
| `reference_dir` | Required without `--reference-config` | Existing directory containing the baseline MP4 videos; omit when generating references. |
| `generated_dir` | Omitted | Existing directory containing videos to score. When supplied, generation is skipped. The root CLI still requires `--model`, but does not load it in this mode. |
| `net` | `alex` | LPIPS backbone: `alex`, `vgg`, or `squeeze`. Keep the backbone consistent when comparing scores across runs. |
| `device` | `cpu` | PyTorch device used for scoring, such as `cpu`, `cuda`, or `cuda:0`. |

Directory paths may be absolute or relative to the evaluator YAML's directory.
Files in both directories must be named by zero-based prompt order:
`0000.mp4`, `0001.mp4`, and so on. The first prompt in the example above maps
to `0000.mp4`, regardless of its `id`. Every selected prompt needs a numbered
reference and, in existing-video mode, a numbered generated video. Missing files
fail validation before model loading. Keep prompt order consistent with both directories.

To generate and score videos, omit `generated_dir` from the evaluator YAML
(the minimal file is just `reference_dir: baselines`), then supply the generator:

```bash
trtllm-eval --model /path/to/video-model video_generation_eval \
  --config generator.yaml \
  --evaluator lpips \
  --evaluator-options lpips.yaml \
  --prompts prompts.jsonl \
  --output-dir results
```

Generation defaults to seed `42` when `generation_params.seed` is omitted or null;
an explicitly configured seed is preserved and used for every prompt.
Produce baselines with the same seed and generation parameters (including resolution,
frame count, and inference steps); matching the seed alone does not ensure comparable outputs.
The effective generation parameters, including the seed, are recorded in `results.json`.

To score existing videos using the YAML above:

```bash
trtllm-eval --model /path/to/video-model video_generation_eval \
  --evaluator lpips \
  --evaluator-options lpips.yaml \
  --prompts prompts.jsonl \
  --output-dir results
```

Without `--reference-config`, new videos are saved as `results/generated_videos/0000.mp4`, etc. A supplied
`generated_dir` is an input directory, not a destination for new generation.
Both modes write `results.json` and `results.jsonl` under `--output-dir`.
Completed scores are flushed to `results.jsonl` after each video, so they survive
a later failure; `results.json` is written only when the entire run succeeds.
Generation rejects output paths that overlap reference videos.

LPIPS requires the `lpips` and OpenCV packages, plus cached or downloadable
backbone weights. Generating MP4s also requires an encoder such as FFmpeg.
The evaluator scores decoded frame pairs individually and averages their distances;
lower is better. Reference and generated videos must have equal frame rates,
frame counts, and dimensions. Empty videos and non-finite scores are rejected;
frames are not resized, trimmed, or temporally aligned. The reported aggregate is
the mean of the per-video scores; the command does not apply a quality threshold.

### PSNR and SSIM

Select `--evaluator psnr` or `--evaluator ssim` to compare decoded RGB video
frames on CPU, without learned weights. Both use the same prompt-order MP4
pairing, generation path, and JSON/JSONL reports as LPIPS. Audio is not scored.
To generate both references and targets, follow
[Generate references and targets](#generate-references-and-targets) and select
`--evaluator psnr` or `--evaluator ssim`; `--evaluator-options` can be omitted.

Without `--reference-config`, supply the existing baseline directory in the
evaluator YAML:

```yaml
# pixel-metric.yaml
reference_dir: baselines
generated_dir: candidates  # Optional: omit to generate candidates with --model/--config.
```

```bash
trtllm-eval --model /path/to/video-model video_generation_eval \
  --evaluator psnr \
  --evaluator-options pixel-metric.yaml \
  --prompts prompts.json \
  --output-dir results/psnr
```

Use `--evaluator ssim` and a separate output directory for SSIM.
Relative media directories resolve against the evaluator YAML directory.
Files must be named `0000.mp4`, `0001.mp4`, etc., in prompt order.
Without `--reference-config`, these evaluators accept only `reference_dir` and optional `generated_dir`;
LPIPS-specific `net` and `device` options are rejected.

Higher scores indicate closer agreement. Each video score is the arithmetic
mean of frame scores; the report aggregate is the arithmetic mean of video
scores (each prompt has equal weight). Frames are processed one pair at a time.
FPS, frame counts, and dimensions must match; empty or unreadable videos fail.

- **PSNR**: float64 RGB mean squared error with pixel range 255, reported in dB.
  Normalized MSE is floored at `1e-12`, giving identical frames a finite
  **120 dB** score and keeping reports valid JSON. The video score averages
  frame PSNR values, rather than computing PSNR from whole-video MSE.
- **SSIM**: float64 per-channel SSIM with an 11×11 Gaussian window, sigma 1.5,
  population covariance, K1=0.01, K2=0.03, and pixel range 255. Scores average
  valid windows (five border pixels excluded) and all three RGB channels.
  Frames must be at least 11×11. Identical frames score 1; negative scores are
  possible for anticorrelated structure.

These metrics measure decoded pixel agreement, including codec effects; they
do not measure latent drift or establish perceptual quality on their own.

### Latent RMSE

`--evaluator rmse` measures numerical drift in **final denoising latents**, before
VAE decoding. It reports `video_latent_rmse` and, when present, `audio_latent_rmse`
separately: `sqrt(mean((candidate - reference)**2))`. Arithmetic uses CPU float64;
the summary is the arithmetic mean of per-prompt RMSE values, not a pooled RMSE.
Lower is closer to the reference, but this is not a perceptual quality score.

The generator must support `extra_params.output_type: latent` (including MiniMax
H3). The evaluator selects this option automatically during generation. Latent
files use prompt order (`0000.safetensors`, `0001.safetensors`, ...), with named
`video_latent` and optional `audio_latent` tensors. Decoded videos and tensors
saved from normal decoded outputs are not valid latent baselines. Both sides
must contain the same modalities and exact shapes; no resizing or truncation is
performed. Empty tensors and nonfinite values are rejected.

RMSE generation requires explicit positive integer `height` and `width` under
`generation_params` in the target `--config` and, when used, `--reference-config`.
Both configs are checked before generation starts; automatic canvas selection
is not supported in this mode. Scoring existing latent files does not require
a generation config.

Each latent file also stores the original generation parameters `height`,
`width`, `num_frames`, and `fps` in its safetensors metadata header. All four
must match before scoring, even when packed tensor shapes are identical.
These are the resolved input settings, not model-internal adjustments such as
frame-count rounding. Files without this metadata must be regenerated with
`save_latents(output, path, params)`; the CLI supplies it automatically.

To generate both H3 BF16 reference latents and dynamic FP8 target latents
automatically, use the RMSE command in
[Generate references and targets](#generate-references-and-targets). There is no
need to save baseline tensors separately.

Alternatively, to reuse existing BF16 baseline latents, omit
`--reference-config` and configure their directory:

```yaml
# rmse.yaml
reference_dir: /path/to/bf16_latents
# Optional: score already generated latent files instead of generating them.
# generated_dir: /path/to/fp8_latents
```

```yaml
# fp8.yaml
quant_config:
  quant_algo: FP8_BLOCK_SCALES
  dynamic: true
generation_params:
  seed: 42
  height: 768
  width: 1344
  num_frames: 124
  frame_rate: 24
  num_inference_steps: 50
```

To generate and score:

```bash
trtllm-eval --model /path/to/MiniMax-H3 video_generation_eval \
  --evaluator rmse --config fp8.yaml --evaluator-options rmse.yaml \
  --prompts prompts.json --output-dir results/fp8
```

New tensors are saved in `results/fp8/generated_latents/`, with per-prompt scores
and generation parameters in the JSON reports. To score existing tensors, set
`generated_dir` in `rmse.yaml` and omit `--config`; the root command still requires
`--model`, although it does not load that model in existing-file mode.

To create a reusable baseline, run once with `--reference-config bf16.yaml`
and `--artifacts-dir /path/to/artifacts`, then set `reference_dir` to the
reported `/path/to/artifacts/trtllm-eval-*/reference/` directory for later
targets. This uses the same configuration loading and default seed (42) as
normal evaluation; no separate baseline-generation script is needed.

Use the same prompt order, seed, dimensions, frame count, scheduler settings,
conditioning, model revision, and runtime settings on both sides, changing only
the intended quantization setting. File pairing validates shapes and modalities;
it cannot prove that independently supplied baselines used matching settings.
H3 latent output excludes fixed conditioning rows and retains the final scheduler
outputs for video and audio. It does not compare intermediate denoising steps or
teacher-forced trajectories.


H3 returns float32 packed video latents `[B, rows, C*p]` and audio latents
`[B, rows, C]`; the public list-input API removes the batch axis for each
item. Latent outputs have no frame/audio rates. The RMSE writer stores
`video_latent`/`audio_latent` keys plus the generation metadata; generic
`VisualGenOutput.save(...safetensors)` and serving tensor payloads use a
different schema and cannot be used directly as RMSE reference files.
