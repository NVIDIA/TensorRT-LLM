# Cosmos3 Text(+Image)-to-Video(+Audio) generation

Cosmos3 supports the following generation modes from a single checkpoint:

- **T2V** — text-to-video (`prompts/t2v.json`).
- **T2I** — text-to-image (`prompts/t2i.json`); emits a still frame (use `--output_type image` / a non-video `--output_path`).
- **I2V / TI2V** — image-conditioned video (`prompts/i2v.json`). Condition on a reference frame via the prompt file's `vision_path` or `--image_path`. The image may be a local path, a `file://` / `http(s)://` URL, or a `data:` URI.
- **V2V** — video-conditioned video (`prompts/v2v.json`). Condition on a reference video via `--video_path` (a local MP4/AVI file). Only the first (or last, per `condition_video_keep`) `max(condition_video_latent_indexes) * 4 + 1` input frames condition the output (5 by default); the encoded bytes pass through and each worker decodes just that window on NVDEC (see [Media I/O dependencies](#media-io-dependencies)). Validated for Nano / Super only.
- **Transfer** — control-video conditioning (`edge`/`blur`/`depth`/`seg`/`wsm` hints via `--extra_params`). The control constrains structure frame by frame; the prompt supplies appearance. `edge` and `blur` are auto-computed from `--video_path`; any hint also accepts a precomputed control clip (`{"edge": "control.mp4"}` — the example reads it and sends encoded bytes, the same contract as the `video` reference). Multiple hints compose (each adds a full control-token copy of the video sequence); long videos run chunked (93 frames/chunk, stitched on overlap frames) — but only past the first chunk, so raise `num_frames` above the pipeline default to generate one: it bounds how many frames are decoded from the inputs, and so how long the output can be. A single-hint request picks up that hint's tuned defaults — guidance scale and control guidance — for whichever of those it leaves unset; a request with several hints does not combine them and runs at the generic video guidance scale with control guidance 1.0. Flow shift is the request's value, else 10.0 (see [Sampling schedule](#sampling-schedule)). The active hint names are also appended to the prompt as a one-sentence control-adherence directive; pass `"emphasize_control_in_prompt": false` to suppress it for clean baselines or ablations.
- **T2AV** — text-to-video with synchronized audio (`prompts/t2av.json` with `enable_audio: true`, or pass `--enable_audio`). Combine with a `vision_path` for image-conditioned audio-video (TI2AV).
- **Action** — policy / forward dynamics / inverse dynamics generation (`--action_mode` selects the generic workflow; a checkpoint carrying a `policy` manifest selects policy automatically). `inverse_dynamics` reads its observation clip from `--video_path` (MP4/AVI, decoded on worker NVDEC like V2V). State-conditioned policy requests supply the current model-space state through `action`; the model pipeline does not perform robot-protocol conversion. Action and audio generation are mutually exclusive. A predicted trajectory has no representation in a video container, so action runs are saved as `safetensors` or `pt`, keeping the rollout and the action tensor in one payload. Over `trtllm-serve`, checkpoint-selected Policy also makes `format=auto` resolve to `safetensors`, so `format` may be omitted; generic Action requests that explicitly set `action_mode` may likewise leave `format=auto`.

## Checkpoints

Pass the Hub ID or local path via `--model`:

- [`nvidia/Cosmos3-Nano`](https://huggingface.co/nvidia/Cosmos3-Nano)
- [`nvidia/Cosmos3-Super`](https://huggingface.co/nvidia/Cosmos3-Super)
- [`nvidia/Cosmos3-Super-Text2Image-4Step`](https://huggingface.co/nvidia/Cosmos3-Super-Text2Image-4Step) — DMD2-distilled text-to-image: fixed 4-step schedule with classifier-free guidance baked into the weights. Steps/guidance are read from the checkpoint; conflicting request values are rejected. Use with `../../configs/cosmos3-t2i-1gpu.yaml`.
- [`nvidia/Cosmos3-Super-Image2Video-4Step`](https://huggingface.co/nvidia/Cosmos3-Super-Image2Video-4Step) — DMD2-distilled image-to-video: same fixed 4-step, guidance-baked-in contract. The default omni video shape (720p × 189 frames) needs more device memory than one H200 provides; use a higher-memory GPU, such as Blackwell, or `../../configs/cosmos3-super-4gpu-hopper.yaml` on a single 4-GPU Hopper node. This checkpoint declares `default_use_system_prompt: true` in its `model_index.json`, which the pipeline applies automatically (override with `--use_system_prompt` / `--no-use_system_prompt`).
- [`nvidia/Cosmos3-Edge`](https://huggingface.co/nvidia/Cosmos3-Edge) — 4B Nemotron-dense backbone with no audio tower. 480p-native defaults (832×480 × 121 frames, 50 UniPC steps on the checkpoint-declared native flow schedule with shift 3.0, guidance 5.0; T2I defaults to 640×640), so no dedicated config is needed. The model card validates 256p/480p, 50–150 frames, and 12–30 FPS; requests outside that envelope run with an advisory log.
- [`nvidia/Cosmos3-Edge-Policy-DROID`](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID) — state-conditioned DROID policy on the Edge Nemotron-dense backbone. Its `checkpoint.json` selects policy mode and supplies the 32-action horizon, 15 FPS, and `droid_lerobot` domain. TensorRT-LLM supplies the remaining reference recipe: an 8-D current state followed by 32 generated 8-D joint-position/gripper actions, 33 rollout frames, four UniPC steps at flow shift 5, guidance 3 only at the highest-noise step, empty unconditional text, and the native Cosmos3 VAE. The prompt and observation layout remain request-owned; no RoboLab/OpenPI adapter runs in the model pipeline.
- [`nvidia/Cosmos3-Nano-Sim-Bimanual`](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Bimanual) — autoregressive simulator for bimanual manipulation: a first frame plus a recorded action trajectory produce the video the actions cause (`--action_mode forward_dynamics`). The video is generated chunk by chunk: the frames of a chunk attend to each other, to the prompt and to the finished frames before the chunk, which a paged K/V cache holds. The rollout settings are read from the checkpoint: the chunk size, the fixed few-step schedule (guidance baked in), the history window, and the embodiment table (for each robot body its name, its domain id and the number of values in an action row). A request names the embodiment with `domain_name` or `domain_id`. Either may be one value, or one per action row for a trajectory that switches embodiment; the pipeline resolves names against the checkpoint's table. A request that names none gets the checkpoint's default embodiment. Action values are sent already in the checkpoint's normalized space. Each latent frame after the first takes `action_tokens_per_frame` action rows (4 in this checkpoint), so send a multiple of that: rows left over at the end are dropped. As in the other Cosmos3 action modes, a forward-dynamics request's length is `action_chunk_size + 1` frames and `num_frames` is not read; the HTTP API's limit on `num_frames` therefore does not bound it. A request that is a prompt alone takes the Cosmos3 request defaults for its size and length (1280×720, 189 frames); send `height`, `width` and `num_frames` to choose otherwise. A request that sends no `frame_rate` runs at 15 fps, with or without an action trajectory, as in the reference vLLM-Omni pipeline; the model card's examples send 30. Its prompt is used as given: unlike Nano, Super and Edge, this checkpoint does not get the duration and resolution sentences appended unless the request sets `use_duration_template` or `use_resolution_template` to `true`. The prompt, in its chat template, is cut to `max_sequence_length` tokens (counting the template's two closing tokens); a result longer than the checkpoint's text cache (`text_cache_max_len` tokens) is rejected. A request is a prompt alone, or forward dynamics from a first frame: the other action modes, transfer controls, a reference video, audio and image output are rejected when the request is validated, and `VisualGen.extra_param_specs` lists the parameters this checkpoint takes. Use with `../../configs/cosmos3-nano-sim-1gpu.yaml`: the default attention backend cannot read the K/V cache (see [Deployment configs](#deployment-configs)). The guidance is in the weights, so a negative prompt (the example script sends its default one) is not used. A statically quantized FP8 checkpoint is refused when the pipeline loads. Guardrails apply as for every Cosmos3 checkpoint.

### Static FP8 checkpoints

Statically quantized (ModelOpt) FP8 builds of Nano, Super, and the two 4-Step
distilled checkpoints (`Cosmos3-Super-Text2Image-4Step`,
`Cosmos3-Super-Image2Video-4Step`) run on this path. Quantization is detected
from the checkpoint's own metadata, so nothing has to be declared on the
command line. The weights live on the `fp8` branch of the same repos as the
BF16 builds rather than under a separate model ID, so select them with
`--revision`:

```bash
python cosmos3.py --model nvidia/Cosmos3-Nano --revision fp8 \
    --prompt_file prompts/t2v.json \
    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml

# FP8 distilled 4-step text-to-image
python cosmos3.py --model nvidia/Cosmos3-Super-Text2Image-4Step --revision fp8 \
    --prompt_file prompts/t2i.json --output_type image \
    --visual_gen_args ../../configs/cosmos3-t2i-1gpu.yaml

# FP8 distilled 4-step image-to-video
python cosmos3.py --model nvidia/Cosmos3-Super-Image2Video-4Step --revision fp8 \
    --prompt_file prompts/i2v.json
```

`nvidia/Cosmos3-Super` works the same way. A local checkout of that branch is
equally fine; pass its directory to `--model` and omit `--revision`.

[`nvidia/Cosmos3-Edge-FP8`](https://huggingface.co/nvidia/Cosmos3-Edge-FP8) is
the same static ModelOpt FP8 recipe on the Edge Nemotron-dense backbone, but it
is published as its own repository rather than an `fp8` revision. Pass that ID
(or a local checkout) to `--model` and do not set `--revision`. It has no audio
tower. Its `diffusion_step_policy` runs W8A16 on the first 3 and last 3
denoising steps and keeps W8A8 in between; the reasoner tower stays W8A16.
Sampling stays on the Edge defaults (832×480, shift 3.0, guidance 5.0 for
video). The checkpoint's quantization metadata records the calibration
sampler, which is not the inference recipe.

`../../configs/cosmos3-fp8-1gpu.yaml` carries the same `revision: fp8` for callers
that would rather set it in the config than on the command line.

Static FP8 runs on a single GPU or with Tensor Parallel, Ulysses, and CFG
parallelism (alone or combined); only Attention2D/ring context parallelism is
refused, with an explicit error. Note that CFG parallelism is irrelevant to the
distilled checkpoints — they bake guidance into the weights (guidance 1.0, one
branch per step).

Nano, Super, and the distilled checkpoints have an audio tower for T2AV and
TI2AV. Edge-FP8 has no audio tower. See the [Reasoner serving examples](../../../models/core/cosmos3/README.md)
for standalone static-FP8 Reasoner setup.

For T2AV, use the same audio-enabled prompt as BF16 with the FP8 checkpoint:

```bash
python cosmos3.py --model nvidia/Cosmos3-Nano --revision fp8 \
    --prompt_file prompts/t2av.json \
    --visual_gen_args ../../configs/cosmos3-fp8-1gpu.yaml \
    --output_path cosmos3_fp8_t2av.mp4
```

Substitute `nvidia/Cosmos3-Super` for Super. For a local FP8 checkpoint, pass its
directory as `--model` and omit `--revision`; the config's revision is ignored
for local paths.

## Guardrails

Guardrails are enabled by default (required by the [NVIDIA Open Model License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license)). Install and authenticate as follows:

```bash
pip install cosmos_guardrail==0.3.2
pip uninstall -y opencv-python
pip install opencv-python-headless
```

Accept the terms for the guardrail checkpoint at https://huggingface.co/nvidia/Cosmos-1.0-Guardrail and set a valid `HF_TOKEN` (the checkpoint is downloaded automatically on first run).

The generator checks this dependency at startup, including for BF16 and FP8.
Per-request `use_guardrails: false` (or `--disable_guardrails` in the example)
does not bypass startup: without `cosmos_guardrail`, set the environment
variable below before starting the engine if you take responsibility for
deployment without guardrails.

To run without guardrails (you are responsible for safe deployment):

```bash
export TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1
```

## Media I/O dependencies

- Saving `.mp4` output, including video with audio, requires the `ffmpeg` CLI on `PATH` (`apt-get install -y ffmpeg`). An explicit `output.save("output.mp4")` raises if ffmpeg is unavailable. Only automatic format selection falls back to `.avi`, which drops audio. This applies to BF16 and FP8.
- Decoding MP4/AVI reference videos (V2V) happens in the worker processes on NVDEC via PyNvVideoCodec, a declared TensorRT-LLM dependency — nothing extra to install. Tested combinations: H.264 in MP4 and H.264 in AVI; other containers/codecs/profiles depend on the demuxer and the GPU's NVDEC capabilities and are best-effort.
- Transfer's `edge`/`blur` controls are derived on the GPU from the reference video — nothing extra to install. Precomputed controls (`depth`/`seg`/`wsm`, or a precomputed `edge`/`blur`) are decoded like any other reference video.

## Deployment configs

See `examples/visual_gen/configs/`:

- `cosmos3-nano-1gpu.yaml` — 1 GPU
- [cosmos3-super-4gpu.yaml](../../configs/cosmos3-super-4gpu.yaml) — default for 4 Blackwell GPUs (B200 / B300), CFG + Ulysses + parallel VAE
- [cosmos3-super-4gpu-hopper.yaml](../../configs/cosmos3-super-4gpu-hopper.yaml) — 4 Hopper GPUs (H200), tensor parallel + Ulysses + parallel VAE to reduce per-GPU memory use
- `cosmos3-t2i-1gpu.yaml` — 1 GPU, text-to-image deployments (base or distilled): warms the deployed 1024×1024 single-frame shape instead of the omni video shape.
- `cosmos3-nano-sim-1gpu.yaml` — 1 GPU, `Cosmos3-Nano-Sim-Bimanual`. Selects an attention backend that can read the K/V cache (`CUDNN`; `TRTLLM` is the other one) and turns on CUDA graphs for the chunk forward. Warmup sends requests as clients do, with a first frame of each size listed under `compilation_config.resolutions`: 832×480, the first frame of the example below. Each size is warmed twice: with a first frame and action rows, and as a prompt alone at exactly that size. A size above the checkpoint's 480p canvas is scaled to fit it for the first-frame request but not for the prompt-alone one, which runs the full-size rollout and leaves less memory for the K/V cache. List the first-frame sizes your clients send: CUDA graphs are captured for these sizes and no others. A request of another size is served without CUDA graphs, every time, and its first request compiles kernels; this includes a request that is a prompt alone at its default 1280×720 unless that size is listed. A script that generates once can set `compilation_config.skip_warmup: true`: the first request of each frame size then captures that size's graphs and compiles its kernels, the graphs are kept, so their memory grows with every new frame size, and the K/V cache is sized from the memory free when the first request starts instead of from the measured peak. Nothing of that request exists yet when the cache takes its share, so its prompt pass, CUDA graphs and decode buffers have to fit in what the share leaves: lower `kv_cache_free_gpu_memory_fraction` when skipping warmup. The Sim settings are `pipeline_config` keys, fixed for the lifetime of the engine:
  - `kv_cache_free_gpu_memory_fraction` — the share of the GPU memory left after the warmup requests' peak that the K/V cache takes. With `skip_warmup`, the share of the memory free when the first request starts.
  - `kv_cache_inference_size: 64` with `attention_sink_size: 8` — the history window the cosmos-framework example runs this checkpoint with: a chunk being denoised sees the first 8 latent frames of the video, the 55 finished frames before the chunk, and every frame of the chunk itself. Remove both keys to run what the checkpoint declares. With a window, the cache does not limit how long a request may be, but the window has to fit the cache at the request's frame size, or the request is refused. With full history it does: a request whose frames do not fit the cache is refused.
  - `vae_decode_device` (commented out in the file) — a second GPU, such as `cuda:1`, that decodes each finished chunk while the rollout continues; the generator's GPU then holds the VAE's encoder alone. Without it, the chunk is decoded on the generator's GPU before the next one denoises. Either way the decode happens during the rollout, so the request metrics count it under `denoise`; `post_denoise` is left with the video guardrail when guardrails are on. With component offloading or parallel VAE decode, chunks are not decoded during the rollout: the whole video is decoded after it, under `post_denoise`. Component offloading needs `cuda_graph_config.enable: false`; the two are refused together.
- `cosmos3-nano-transfer-auto-1gpu.yaml` (1 GPU), `cosmos3-nano-transfer-auto-fa4-compile-1gpu.yaml` (1 GPU, experimental torch.compile), `cosmos3-nano-transfer-auto-4gpu.yaml` (4 GPU, CFG 2 x Ulysses 2) — multiview transfer (`nvidia/Cosmos3-Nano-Transfer-Auto`); see [Multiview transfer](#multiview-transfer-cosmos3_multiviewpy) and [Measuring multiview performance](#measuring-multiview-performance).
- `cosmos3-nano-sim-auto-1gpu.yaml` (1 GPU) — multiview causal generation (`nvidia/Cosmos3-Nano-Sim-Auto`); see [Multiview causal generation](#multiview-causal-generation-cosmos3-nano-sim-auto).

Example prompts live under `prompts/` (mirroring `cosmos3-internal/inputs/omni`).

### Prompt inputs

`--prompt` and `--negative_prompt` each accept **either literal text or a path to a
prompt file**, chosen by whether the value names an existing file. `--prompt_file`
and `--negative_prompt_file` accept a path only and fail if the file is missing, so
use those when a silent fallback to literal text would be a bug (scripts, CI).

A prompt file may hold any of three shapes:

| Shape | Example | Notes |
|---|---|---|
| Omni prompt object | `prompts/t2v.json` | `prompt` plus optional `model_mode`, `vision_path`, `enable_audio`, which supply defaults for the matching flags |
| Omni object with structured prompt | `prompts/action_policy.json` | the nested `prompt` object is serialized as the exact model input while retaining request options such as `vision_path` |
| Structured caption | a checkpoint's `assets/example_i2v_prompt.json` | the object *is* the caption; carries no options |
| Plain text | any `.txt` | used verbatim |

Structured captions are what the model cards ship and what the checkpoints were
tuned on; they give noticeably cleaner output than a one-line summary.
`--negative_prompt` defaults to `cosmos3_negative_prompt.json` in this directory.
The bundled Action prompts contain the caption metadata for their documented
domain and 16:9 reference. Update the nested timing and canvas fields along with
the action text when using a different domain or reference aspect ratio.

## Usage

```bash
# T2V: text-to-video
python cosmos3.py --model nvidia/Cosmos3-Nano \
    --prompt_file prompts/t2v.json \
    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml

# I2V/TI2V: image-conditioned video (vision_path is read from the prompt file;
# local path, file://, http(s):// URL, or data: URI are all accepted)
python cosmos3.py --model nvidia/Cosmos3-Nano \
    --prompt_file prompts/i2v.json \
    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml

# I2V with an explicit conditioning image (overrides the prompt file)
python cosmos3.py --model nvidia/Cosmos3-Nano \
    --prompt_file prompts/i2v.json \
    --image_path https://example.com/frame.jpg \
    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml

# V2V: video-conditioned video (continues the first frames of --video_path).
# Best results when the prompt describes the input video — e.g. continue a
# T2V output reusing its original prompt. Output size follows the source's
# aspect ratio (the closest supported bucket) unless the request sets
# height/width; the reference is center-cropped to whatever size is chosen.
python cosmos3.py --model /path/to/Cosmos3-Nano \
    --prompt_file prompts/v2v.json \
    --video_path /path/to/Cosmos3-Nano/assets/example_i2v_output.mp4 \
    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml

# T2AV: text-to-video with synchronized audio
python cosmos3.py --model nvidia/Cosmos3-Nano \
    --prompt_file prompts/t2av.json \
    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml

# T2I: text-to-image
python cosmos3.py --model nvidia/Cosmos3-Nano \
    --prompt_file prompts/t2i.json \
    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml \
    --output_path output.png

# T2I, distilled 4-step checkpoint (use the T2I config so warmup runs the
# image shape; steps/guidance come from the checkpoint automatically)
python cosmos3.py --model nvidia/Cosmos3-Super-Text2Image-4Step \
    --prompt_file prompts/t2i.json \
    --visual_gen_args ../../configs/cosmos3-t2i-1gpu.yaml \
    --output_type image \
    --output_path output.png

# I2V, distilled 4-step checkpoint on one node with 4 H200 GPUs. Steps,
# guidance, and the system-prompt default come from the checkpoint; the config
# supplies the parallel deployment for the default 720p x 189-frame shape.
python cosmos3.py --model nvidia/Cosmos3-Super-Image2Video-4Step \
    --prompt "The camera slowly pans right across the scene" \
    --image_path https://example.com/frame.jpg \
    --visual_gen_args ../../configs/cosmos3-super-4gpu-hopper.yaml \
    --output_path output.mp4

# Transfer: control-video conditioning — structure from the control video,
# appearance from the prompt. edge/blur are computed from --video_path.
python cosmos3.py --model nvidia/Cosmos3-Nano \
    --prompt "The same scene rendered as a photorealistic video, sharp detail." \
    --video_path /path/to/reference.mp4 \
    --extra_params '{"edge": true}' \
    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml

# Transfer with a fully synthetic control (no assets): generate an edge-map
# video of a bouncing ball, then let the prompt paint it photoreal.
# Keep synthetic controls edge-style: the blur hint expects the low
# frequencies of natural video, and flat synthetic color fields degrade
# generation. Temporal exposure swings (e.g. pulsing global light) do not
# transfer — express lighting spatially or in the prompt instead.
python generate_bouncing_ball_control.py --out_dir ./ball_control
python cosmos3.py --model nvidia/Cosmos3-Nano \
    --prompt "A photorealistic beach ball with colorful panels bouncing between the walls of an enclosed room, studio lighting." \
    --extra_params '{"edge": "./ball_control/control.mp4"}' \
    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml

# Multi-hint transfer: edge pins the layout, blur pins the palette/lighting.
# Hints must describe the same underlying video as each other and the prompt.
python cosmos3.py --model nvidia/Cosmos3-Nano \
    --prompt "The same scene, ultra sharp, professional photography." \
    --video_path /path/to/reference.mp4 \
    --extra_params '{"edge": true, "blur": true}' \
    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml

# Cosmos3-Edge image-to-video (480p-native defaults: 832x480 x 121 frames).
# Reproduces the model-card sample: the checkpoint ships a structured prompt and
# its own negative prompt alongside the conditioning image. Fetch them with
#   hf download nvidia/Cosmos3-Edge --local-dir Cosmos3-Edge
python cosmos3.py --model nvidia/Cosmos3-Edge \
    --prompt Cosmos3-Edge/assets/example_i2v_prompt.json \
    --negative_prompt Cosmos3-Edge/assets/negative_prompt.json \
    --image_path Cosmos3-Edge/assets/example_i2v_input.jpg \
    --output_path output.mp4

# Inline prompt (--prompt or a JSON file path)
python cosmos3.py --model nvidia/Cosmos3-Nano \
    --prompt "A cute puppy playing with a ball in a park" \
    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml

# Action — policy (first frame + instruction -> predicted action + rollout video)
python cosmos3.py --model nvidia/Cosmos3-Nano \
    --prompt_file prompts/action_policy.json \
    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml \
    --action_mode policy \
    --domain_name bridge_orig_lerobot \
    --raw_action_dim 10 \
    --output_path policy_rollout.safetensors \
    --action_output_path policy_action.json

# Edge DROID policy. The checkpoint manifest selects policy mode, so
# --action_mode is optional. observation.png must already be the DROID concat
# view (wrist on top, left/right exterior views below). current_state.json is
# [joint_0, ..., joint_6, gripper] in the model's convention; the reference
# RoboLab client maps its gripper value with 1 - value before/after inference.
# Edit the action description in the prompt file for each request.
python cosmos3.py --model nvidia/Cosmos3-Edge-Policy-DROID \
    --prompt_file prompts/action_edge_policy_droid.json \
    --image_path /path/to/observation.png \
    --action_json current_state.json \
    --negative_prompt "" \
    --output_path droid_policy.safetensors \
    --action_output_path droid_policy.action.json

# Action — forward dynamics (first frame + action trajectory -> rollout video)
# action_trajectory.json is a [T, D] list of lists; D is the embodiment's action
# width (9 for av) and a mismatch is rejected.
python cosmos3.py --model nvidia/Cosmos3-Nano \
    --prompt_file prompts/action_forward_dynamics.json \
    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml \
    --action_mode forward_dynamics \
    --domain_name av \
    --action_json action_trajectory.json \
    --output_path forward_dynamics.safetensors

# Cosmos3 Nano Sim — forward dynamics over the causal K/V cache (first frame +
# recorded actions -> the video they cause). actions.json is either [T, D] rows
# (D the checkpoint's row width for the embodiment) or the object
# {"action": [T, D], "domain_names": [T]}; other keys of the object are ignored.
# The per-row names let the trajectory switch embodiment: the pipeline resolves
# them against the checkpoint's embodiment table, and they replace --domain_name.
# --action_chunk_size is the number of rows (900 here: a 901-frame video) and
# --frame_rate the rate they were recorded at (30 fps here). Left out, both fall
# back to the domain preset, and [T, D] rows past the preset length are cut.
# With per-row names, --action_chunk_size must equal the number of names.
# --num_frames is not read in an action mode: the video has --action_chunk_size + 1 frames.
python cosmos3.py --model nvidia/Cosmos3-Nano-Sim-Bimanual \
    --prompt "Smooth out a messy brown shorts with both arms and spread it flat." \
    --visual_gen_args ../../configs/cosmos3-nano-sim-1gpu.yaml \
    --image_path first_frame_832x480.png \
    --action_mode forward_dynamics \
    --domain_name agibotworld \
    --action_json actions.json \
    --action_chunk_size 900 \
    --frame_rate 30 \
    --output_path sim_rollout.safetensors

# Action — inverse dynamics (video -> predicted action)
python cosmos3.py --model nvidia/Cosmos3-Nano \
    --prompt_file prompts/action_inverse_dynamics.json \
    --video_path /path/to/observation_clip.mp4 \
    --visual_gen_args ../../configs/cosmos3-nano-1gpu.yaml \
    --action_mode inverse_dynamics \
    --domain_name bridge_orig_lerobot \
    --raw_action_dim 10 \
    --output_path inverse_video.safetensors \
    --action_output_path inverse_action.json
```

## Sampling schedule

Without a selection, each mode samples its own grid. On Nano and Super, T2V, I2V
and T2I use the checkpoint's Karras grid, and V2V and transfer use the Diffusers
shifted-linear flow grid. Edge uses its checkpoint-declared linear flow grid in
every mode.

A request that sends no `flow_shift` runs at 10.0 for V2V and transfer, and at 3.0
for T2I and for Edge video. These values stand in for the `flow_shift` of 1.0 in
the published scheduler configs, which those configs' own grid never reads. A
checkpoint whose scheduler config carries any other `flow_shift` runs at its own
value, and T2V and I2V on Nano and Super always take the checkpoint's.

`extra_params.sigma_grid` selects a grid explicitly for base
(non-distilled) checkpoints:

| `sigma_grid` | Grid | `flow_shift` |
|---|---|---|
| `"karras"` | The checkpoint's Karras levels | Not used; an explicit value is rejected |
| `"native"` | The Cosmos framework's shifted-linear flow grid | Used; resolved shift when omitted |
| `"diffusers"` | The Diffusers UniPC shifted-linear flow grid | Used; resolved shift when omitted |

Selecting a linear grid does not change the shift: pass `flow_shift` with it.
A `flow_shift` so extreme that the grid's sigmas are not finite, strictly
decreasing and below 1 is rejected with an error before denoising starts.
To sample the way the Cosmos framework does, request its grid and shift
explicitly; the examples below select that schedule, they do not change any
default:

```bash
# Video modes (T2V, I2V, V2V, transfer): the framework's video schedule
python cosmos3.py --model nvidia/Cosmos3-Nano \
    --prompt_file prompts/t2v.json \
    --visual_gen_args ../configs/cosmos3-nano-1gpu.yaml \
    --extra_params '{"sigma_grid": "native", "flow_shift": 10.0}'

# T2I: the framework's image schedule
python cosmos3.py --model nvidia/Cosmos3-Nano \
    --prompt_file prompts/t2i.json \
    --visual_gen_args ../configs/cosmos3-nano-1gpu.yaml \
    --output_path output.png \
    --extra_params '{"sigma_grid": "native", "flow_shift": 3.0}'
```

Distilled 4-step checkpoints sample a fixed schedule from the checkpoint and
reject `sigma_grid`; omit both `sigma_grid` and `flow_shift` for them. A
`flow_shift` sent without `sigma_grid` to a mode that samples the Karras grid has
no effect, and the server logs a warning.

## Multiview transfer (`cosmos3_multiview.py`)

[`nvidia/Cosmos3-Nano-Transfer-Auto`](https://huggingface.co/nvidia/Cosmos3-Nano-Transfer-Auto)
generates one video per camera of a driving rig in a single pass. The request has no prompt:
each camera carries its own caption, WSM control video and (for `image2video` /
`video2video`) conditioning video, sent in `extra_params["multiview"]`. `cosmos3_multiview.py`
takes one caption, control video and vision video per camera (same order as `--cameras`) and
writes `<output_dir>/<camera>.mp4` per camera. With the checkpoint's own sample data:

```bash
SAMPLE=/path/to/Cosmos3-Nano-Transfer-Auto/assets/sample_data/daytime_scene
CAMERAS="camera_cross_right_120fov camera_front_wide_120fov camera_cross_left_120fov"
python cosmos3_multiview.py --model /path/to/Cosmos3-Nano-Transfer-Auto \
    --visual_gen_args ../../configs/cosmos3-nano-transfer-auto-1gpu.yaml \
    --cameras $CAMERAS \
    --captions $(for c in $CAMERAS; do echo $SAMPLE/captions/$c.json; done) \
    --control_videos $(for c in $CAMERAS; do echo $SAMPLE/wsm/$c.mp4; done) \
    --vision_videos $(for c in $CAMERAS; do echo $SAMPLE/rgb/$c.mp4; done) \
    --negative_prompt_file $SAMPLE/captions/negative_prompt.txt \
    --model_mode image2video --height 480 --width 832 --num_frames 61 --seed 0 \
    --guidance_scale 3 --output_dir multiview_output

# The same request on one node with 4 GPUs (CFG 2 x Ulysses 2): only the config changes.
python cosmos3_multiview.py --model /path/to/Cosmos3-Nano-Transfer-Auto \
    --visual_gen_args ../../configs/cosmos3-nano-transfer-auto-4gpu.yaml \
    --cameras $CAMERAS \
    --captions $(for c in $CAMERAS; do echo $SAMPLE/captions/$c.json; done) \
    --control_videos $(for c in $CAMERAS; do echo $SAMPLE/wsm/$c.mp4; done) \
    --vision_videos $(for c in $CAMERAS; do echo $SAMPLE/rgb/$c.mp4; done) \
    --negative_prompt_file $SAMPLE/captions/negative_prompt.txt \
    --model_mode image2video --height 480 --width 832 --num_frames 61 --seed 0 \
    --guidance_scale 3 --output_dir multiview_output
```

A caption file is plain text or a structured caption JSON, whose first chunk is used. Flags
not given fall back to the pipeline defaults (`VisualGen.default_params`). The
[Sampling schedule](#sampling-schedule) parameters above (`sigma_grid`, top-level
`flow_shift`) do not apply to this pipeline: it samples flow UniPC with the shift given as
`flow_shift` inside `extra_params["multiview"]`.

### Joint camera + LiDAR transfer

The same checkpoint also generates a LiDAR range-view clip together with the camera videos. A
joint request adds `extra_params["lidar"]` and `extra_params["wsm"] = {}` to the multiview
request (`text2video` or `image2video`, a WSM control on every camera):

- `lidar.control`: the HD-map LiDAR control as `bytes` (the file contents,
  `Path(p).read_bytes()`), either a prepared range-map tar archive (it records the source
  camera frame of every sweep) or a safetensors file with a `frames` tensor (sweep IDs are then
  derived from the camera and LiDAR rates). The format is identified from the bytes. A
  `torch.save` tensor file records no sweep IDs and is rejected.
- `lidar.condition` (optional): a measured LiDAR clip as `bytes` (a range-map tar archive, or a
  `torch.save` tensor clip when the control is a safetensors file) whose first
  `lidar.num_conditional_sweeps` sweeps (default 1) stay fixed.

A range-map tar archive may also be gzip-, bzip2- or xz-compressed or use pre-POSIX headers,
and a `torch.save` clip may use the legacy (non-zip) format.

File paths are not accepted (`control_path` / `condition_path` are rejected).

The number of sweeps follows the camera frame count and the checkpoint's LiDAR rate (10 Hz: 20
sweeps for 61 frames at 30 fps). The result carries the camera videos in `video` and the range
view in `lidar`: `range_m` (float32 `[T, 128, 1800]`, metres, 0 on dropped rays), `intensity`
(float16, `[0, 1]`) and `frame_ids` (int64 `[T]`), each with a leading batch axis. No video
container holds a range view, so save the output as a tensor payload, where the LiDAR tensors
are stored as `lidar.range_m`, `lidar.intensity` and `lidar.frame_ids`:

```python
extra_params = {
    "multiview": multiview,  # as above, with model_mode text2video or image2video
    "wsm": {},
    "lidar": {"control": Path(f"{SAMPLE}/lidar/control.tar").read_bytes()},
}
output = visual_gen.generate(inputs="", params=VisualGenParams(..., extra_params=extra_params))
output.save("joint.safetensors")  # video, frame_rate and lidar.* in one file
```

Over `trtllm-serve`, send `lidar.control` and `lidar.condition` as plain single-line base64
strings (no `data:` URI prefix), which the server decodes to bytes.
`POST /v1/videos/generations` with `extra_params.lidar` returns a `safetensors` payload when
`format` is `auto`; `pt` also works, and an encoder format such as `mp4` is rejected with 400. An
invalid LiDAR request (for example invalid base64, or bytes of an unsupported or corrupt
format) is a 400 as well.

### Measuring multiview performance

The commands below measure multiview performance on one B200 node with the request above
(3 cameras, 480p, 61 frames, image2video with control), 35 steps, guidance 3, seed 0,
guardrails off. `--num_runs 2` runs it twice and prints, per run,
the wall time of `generate()` and the CUDA-event time of the denoising loop (rank 0) divided by
the step count (s/step; one step is both CFG branches plus the sampler update). Run 1 pays the
first-request costs such as torch.compile (when enabled), kernel JIT and CUDA-graph capture
(when enabled), which repeats of the identical request do not pay again; compare s/step with
run 2. CUDA graphs are keyed on the cameras, each camera's caption length, and other request
settings such as the resolution, frame count, mode, control presence, and fps; at most four are
kept per transformer runner (Linear `quant_config.ignore_steps` adds a separate BF16 runner, so
one rank can keep eight), so a request that changes any of these captures new graphs on its first
step. These configs run no warmup
(`skip_warmup: true`, and the multiview pipeline has no default warmup shapes), so no
autotuning pass runs (`torch_compile_config.enable_autotune` has no effect for these runs).
`TLLM_VISUAL_GEN_LOG_CUDA_MEMORY=1` makes every worker log its peak `torch.cuda` allocation per
request; the line is logged at info level, so it also needs `TLLM_LOG_LEVEL=info`.

```bash
export TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1 TLLM_VISUAL_GEN_LOG_CUDA_MEMORY=1 TLLM_LOG_LEVEL=info
MODEL=/path/to/Cosmos3-Nano-Transfer-Auto
SAMPLE=$MODEL/assets/sample_data/daytime_scene
CAMERAS="camera_cross_right_120fov camera_front_wide_120fov camera_cross_left_120fov"
mv_bench() {  # <config> [extra flags]
    python cosmos3_multiview.py --model $MODEL --visual_gen_args ../../configs/$1 \
        --cameras $CAMERAS \
        --captions $(for c in $CAMERAS; do echo $SAMPLE/captions/$c.json; done) \
        --control_videos $(for c in $CAMERAS; do echo $SAMPLE/wsm/$c.mp4; done) \
        --vision_videos $(for c in $CAMERAS; do echo $SAMPLE/rgb/$c.mp4; done) \
        --negative_prompt_file $SAMPLE/captions/negative_prompt.txt \
        --model_mode image2video --height 480 --width 832 --num_frames 61 \
        --num_inference_steps 35 --guidance_scale 3 --seed 0 \
        --num_runs 2 --output_dir multiview_perf "${@:2}"
}
# 1 GPU, validated path (VANILLA / PyTorch SDPA attention, torch.compile off, eager)
mv_bench cosmos3-nano-transfer-auto-1gpu.yaml
# 1 GPU, FA4 multiview attention + torch.compile (torch.compile is experimental)
mv_bench cosmos3-nano-transfer-auto-fa4-compile-1gpu.yaml
# 1 GPU, 720p (1280x720 bucket), validated path
mv_bench cosmos3-nano-transfer-auto-1gpu.yaml --height 720 --width 1280
# 4 GPUs on one node, CFG parallel 2 x Ulysses 2 (the script starts the 4 workers itself)
OMP_NUM_THREADS=1 mv_bench cosmos3-nano-transfer-auto-4gpu.yaml
```

Multi-GPU runs should set `OMP_NUM_THREADS=1` (or another per-worker limit): each worker
otherwise sizes its CPU thread pool for the whole machine, and the denoising loop can become
CPU-bound and much slower. Single-GPU runs (one worker) do not set it.

Other configurations change one of these settings: `attention_config.backend` (`FA4`, `CUDNN`,
`FLASHINFER`; opt-in, supported backends), `cuda_graph_config.enable` (experimental, including with
`VANILLA` attention on 1 GPU: component tests on small random-weight models, run with
torch.compile off, compare it with eager for `VANILLA`/`FA4`/`CUDNN` attention and for
Ulysses parallelism 2; combined with torch.compile, it is not covered by these tests; refused
with CFG parallelism and with `FLASHINFER`), torch.compile (experimental; it needs both
`pipeline_config: {enable_torch_compile: true}` and `torch_compile_config.enable: true`, as
`cosmos3-nano-transfer-auto-fa4-compile-1gpu.yaml` sets), or `parallel_config.cfg_size` / `ulysses_size` (`ulysses_size` above 2 is experimental).
With 3 cameras, the `FA4`, `CUDNN`, and `FLASHINFER` attention backends reach up to about 1.8x the
reference's own run-to-run spread on front-camera LPIPS (1.00-1.07x with 1 camera).
torch.compile and `ulysses_size` 4 fall outside the
validated numerical tolerance against the reference on one perceptual metric (front-camera LPIPS;
these comparisons against the reference were measured outside CI, and no CI test checks them).
Higher `ulysses_size` values are untested. Each new CUDA graph key costs two eager forwards plus
a capture on its first step. The key holds the tensor shapes (camera count, resolution, frame
count), the camera ids, each camera's caption length, the conditioning frames (set by the mode),
whether a control video is given, the fps,
the checkpoint's multi-camera attention policy, with LiDAR the clean sweeps of the LiDAR target
and, when configured, the step precision, attention quantization and sparse-attention phase. A
replay saves
about 0.3-1.2% of a step, so graphs suit workloads that repeat the same key; at most four
graphs are kept per transformer runner (eight per rank with separate BF16 and quantized runners
for Linear `quant_config.ignore_steps`).

## Multiview causal generation (Cosmos3-Nano-Sim-Auto)

[`nvidia/Cosmos3-Nano-Sim-Auto`](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Auto) takes the
same multiview requests as Cosmos3-Nano-Transfer-Auto, so `cosmos3_multiview.py` runs it unchanged.
It is a causal, distilled model: it generates the latent frames chunk by chunk (the conditioning
frame, then three latent frames per chunk) with a fixed 4-step sampler, and every chunk reads a
rolling key/value memory of the first chunk and the previous chunk instead of the whole video.
Requests are `image2video` with a control video per camera; the sampler fixes
`num_inference_steps` to 4 and `guidance_scale` to 1, and a negative prompt or `flow_shift` is rejected. The
pipeline defaults (`VisualGen.default_params`) already set these values:

```bash
SAMPLE=/path/to/Cosmos3-Nano-Transfer-Auto/assets/sample_data/daytime_scene
CAMERAS="camera_cross_right_120fov camera_front_wide_120fov camera_cross_left_120fov"
python cosmos3_multiview.py --model /path/to/Cosmos3-Nano-Sim-Auto \
    --visual_gen_args ../../configs/cosmos3-nano-sim-auto-1gpu.yaml \
    --cameras $CAMERAS \
    --captions $(for c in $CAMERAS; do echo $SAMPLE/captions/$c.json; done) \
    --control_videos $(for c in $CAMERAS; do echo $SAMPLE/wsm/$c.mp4; done) \
    --vision_videos $(for c in $CAMERAS; do echo $SAMPLE/rgb/$c.mp4; done) \
    --model_mode image2video --height 480 --width 832 --num_frames 93 --seed 0 \
    --output_dir sim_auto_output
```

The Cosmos3-Nano-Sim-Auto pipeline runs eager, on 1 GPU or with Ulysses parallelism
(`parallel_config.ulysses_size: 2`; every rank keeps only its own attention heads of the rolling
memory). It rejects CFG parallelism (there is no unconditional branch), `ulysses_size` above 2,
CUDA graphs, `quant_config.ignore_steps` / `quant_attention_config.ignore_steps`, and
`pipeline_config` `enable_torch_compile: true` when `torch_compile_config.enable` is on (its default).

It also generates the LiDAR range view: add `extra_params["lidar"]` and `extra_params["wsm"] = {}`
as in [Joint camera + LiDAR transfer](#joint-camera--lidar-transfer). Every chunk then also holds
the LiDAR sweeps up to its last camera frame. The model reads at most one measured sweep, so
`lidar.num_conditional_sweeps` above 1 is rejected.
