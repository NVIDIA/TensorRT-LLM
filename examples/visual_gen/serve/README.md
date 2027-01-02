<!--
SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Visual Generation API Examples

This directory contains example scripts that demonstrate how to use the TensorRT-LLM Visual Generation API endpoints for image and video generation.

## Overview

These examples show how to interact with the visual generation server using both the OpenAI Python SDK and standard HTTP requests. The API provides endpoints for:

- **Image Generation**: Text-to-image generation (T2I)
- **Video Generation**:
  - Text-to-video generation (T2V) - generate videos from text prompts only
  - Text+Image-to-video generation (TI2V) - generate videos from text + reference image
  - Video-to-video generation (V2V) - generate videos from a reference video
  - Cosmos3 Transfer control-video and Action generation
  - Cosmos3 video generation with synchronized audio
  - Both synchronous and asynchronous modes supported
  - Multipart/form-data support for file uploads
- **Video Management**: Retrieving and deleting generated videos
- [Interactive sessions over WebSocket](#interactive-sessions-over-websocket) for pipelines that implement lockstep sessions

For online benchmarking, see [Benchmarking VisualGen](../../../tensorrt_llm/serve/scripts/BENCHMARKING_VISUAL_GEN.md).

## Prerequisites

Before running these examples, ensure you have:

1. **Command-line dependencies**: Install [jq](https://jqlang.github.io/jq/) for the Cosmos3 examples that build JSON request bodies and extract prompts:

   ```bash
   # Ubuntu/Debian
   apt-get install jq
   ```

   **Optional**: For better video compression (H.264/MP4), install [ffmpeg](https://ffmpeg.org/):
   ```bash
   # Ubuntu/Debian
   apt-get install ffmpeg
   ```
   If ffmpeg is not available, the server will use a pure Python encoder that outputs MJPEG/AVI format. See [FFmpeg download page](https://ffmpeg.org/download.html) for installation instructions on other platforms.

2. **Server Running**: The TensorRT-LLM visual generation server must be running
   ```bash
   trtllm-serve <path to your model> --visual_gen_args <path to config yaml>
   ```

   e.g.

   ```bash
   trtllm-serve $LLM_MODEL_DIR/Wan2.1-T2V-1.3B-Diffusers --visual_gen_args ./configs/wan21.yml
   trtllm-serve $LLM_MODEL_DIR/Wan2.2-T2V-A14B-Diffusers --visual_gen_args ./configs/wan22.yml
   trtllm-serve $LLM_MODEL_DIR/FLUX.1-dev --visual_gen_args ./configs/flux1.yml
   # flux2.yml sets ulysses_size: 2 and therefore needs 2 GPUs; every other
   # config in ./configs/ runs on a single GPU.
   trtllm-serve $LLM_MODEL_DIR/FLUX.2-dev --visual_gen_args ./configs/flux2.yml
   trtllm-serve $LLM_MODEL_DIR/LTX-2/ --visual_gen_args ./configs/ltx2.yml
   trtllm-serve $LLM_MODEL_DIR/Qwen-Image --visual_gen_args ./configs/qwen_image.yml

   # Cosmos3 — configs live one directory up, shared with the offline examples
   trtllm-serve nvidia/Cosmos3-Nano --visual_gen_args ../configs/cosmos3-nano-1gpu.yaml

   # Run server on background:
   trtllm-serve $LLM_MODEL_DIR/Wan2.1-T2V-1.3B-Diffusers --visual_gen_args ./configs/wan21.yml > /tmp/serve.log 2>&1 &

   ## Check if the server is setup
   tail -f /tmp/serve.log

   ```
   LTX-2 needs a Gemma3 text encoder. `./configs/ltx2.yml` relies on the
   built-in default (`google/gemma-3-12b-it`); to point at a local copy, set
   `pipeline_config.text_encoder_path` — a nested key, not a top-level one:

   ```yaml
   pipeline_config:
     text_encoder_path: /path/to/gemma-3-12b-it
   ```

## Examples

Current supported & tested models:

1. WAN T2V/I2V for video generation (t2v, ti2v, delete_video)
2. FLUX.1 for image generation (t2i)
3. FLUX.2 for image generation (t2i)
4. LTX-2 for video generation with audio (t2v, ti2v)
5. Qwen-Image for image generation (t2i)
6. [Cosmos3](#cosmos3-t2v--i2v--v2v--transfer--action--t2av--t2i) for video (t2v, i2v/ti2v, v2v), Transfer, Action, synchronized audio-video (t2av), and image (t2i) generation

### 1. Synchronous Image Generation (`sync_image_gen.py`)

Demonstrates synchronous text-to-image generation using the OpenAI SDK. Supports FLUX.1 and FLUX.2.

**Features:**
- Generates images from text prompts
- Supports configurable model and image size
- Returns base64-encoded images or URLs
- Saves generated images to disk

**Usage:**
```bash
# FLUX.2 (default)
python sync_image_gen.py

# FLUX.1
python sync_image_gen.py --model flux1

# Custom server and prompt
python sync_image_gen.py --base-url http://your-server:8000/v1 --prompt "A sunset"
```

**API Endpoint:** `POST /v1/images/generations`

**Output:** Saves generated image to `output_generation.png` (or numbered files for multiple images)

---

### 2. Synchronous Video Generation with T2V and TI2V Modes (`sync_video_gen.py`)

Demonstrates synchronous video generation using direct HTTP requests. Waits for completion and returns the video file directly.

**Features:**
- **T2V Mode**: Generate videos from text prompts only
- **TI2V Mode**: Generate videos from text + reference image (multipart/form-data)
- Waits for video generation to complete before returning
- Returns video file directly in response
- Command-line interface for easy testing

**Usage:**

```bash
# Text-to-Video (T2V) - No reference image
python sync_video_gen.py --mode t2v \
    --prompt "A cute cat playing with a ball in the park" \
    --duration 4.0 --fps 24 --size 256x256

# Text+Image-to-Video (TI2V) - With reference image
## Note: longer duration and higher size will lead to much longer waiting time
python sync_video_gen.py --mode ti2v \
    --prompt "She turns around and smiles, then slowly walks out of the frame" \
    --image ./media/woman_skyline_original_720p.jpeg \
    --duration 4.0 --fps 24 --size 512x512

# Custom parameters
python sync_video_gen.py --mode t2v \
    --prompt "A serene sunset over the ocean" \
    --duration 5.0 --fps 30 --size 512x512 \
    --output my_video.mp4

# LTX-2: Text-to-Video (generates video with audio)
python sync_video_gen.py --mode t2v \
    --model ltx2 \
    --prompt "A cute cat playing with a ball in the park" \
    --duration 5.0 --fps 24 --size 1280x720

# LTX-2: Image-to-Video
python sync_video_gen.py --mode ti2v \
    --model ltx2 \
    --prompt "She turns around and smiles, then slowly walks out of the frame" \
    --image ./media/woman_skyline_original_720p.jpeg \
    --duration 5.0 --fps 24 --size 1280x720
```

**Command-Line Arguments:**
- `--mode` - Generation mode: `t2v` or `ti2v` (default: t2v)
- `--prompt` - Text prompt for video generation (required)
- `--image` - Path to reference image (required for ti2v mode)
- `--base-url` - API server URL (default: http://localhost:8000/v1)
- `--model` - Model name (default: wan). Use `ltx2` for LTX-2.
- `--duration` - Video duration in seconds (default: 4.0)
- `--fps` - Frames per second (default: 24)
- `--size` - Video resolution in WxH format (default: 256x256)
- `--output` - Output video file path (default: output_sync.mp4)

**API Endpoint:** `POST /v1/videos/sync`

**API Details:**
- T2V uses JSON `Content-Type: application/json`
- TI2V uses multipart/form-data `Content-Type: multipart/form-data` with file upload

**Output:** Saves generated video to specified output file

---

### 3. Async Video Generation with T2V and TI2V Modes (`async_video_gen.py`)

**NEW**: Enhanced async video generation supporting both Text-to-Video (T2V) and Text+Image-to-Video (TI2V) modes.

**Features:**
- **T2V Mode**: Generate videos from text prompts only (JSON request)
- **TI2V Mode**: Generate videos from text + reference image (multipart/form-data with file upload)
- Command-line interface for easy testing
- Automatic mode detection
- Comprehensive parameter control

**Usage:**

```bash
# Text-to-Video (T2V) - No reference image
python async_video_gen.py --mode t2v \
    --prompt "A cool cat on a motorcycle in the night" \
    --duration 4.0 --fps 24 --size 256x256

# Text+Image-to-Video (TI2V) - With reference image
python async_video_gen.py --mode ti2v \
    --prompt "She turns around and smiles, then slowly walks out of the frame" \
    --image ./media/woman_skyline_original_720p.jpeg \
    --duration 4.0 --fps 24 --size 512x512

# Custom parameters
python async_video_gen.py --mode t2v \
    --prompt "A serene sunset over the ocean" \
    --duration 5.0 --fps 30 --size 512x512 \
    --output my_video.mp4

# LTX-2: Async Text-to-Video (generates video with audio)
python async_video_gen.py --mode t2v \
    --model ltx2 \
    --prompt "A cool cat on a motorcycle in the night" \
    --duration 5.0 --fps 24 --size 1280x720

# LTX-2: Async Image-to-Video
python async_video_gen.py --mode ti2v \
    --model ltx2 \
    --prompt "She turns around and smiles, then slowly walks out of the frame" \
    --image ./media/woman_skyline_original_720p.jpeg \
    --duration 5.0 --fps 24 --size 1280x720
```

**Command-Line Arguments:**
- `--mode` - Generation mode: `t2v` or `ti2v` (default: t2v)
- `--prompt` - Text prompt for video generation (required)
- `--image` - Path to reference image (required for ti2v mode)
- `--base-url` - API server URL (default: http://localhost:8000/v1)
- `--model` - Model name (default: wan). Use `ltx2` for LTX-2.
- `--duration` - Video duration in seconds (default: 4.0)
- `--fps` - Frames per second (default: 24)
- `--size` - Video resolution in WxH format (default: 256x256)
- `--output` - Output video file path (default: output_async.mp4)

**API Details:**
- T2V uses JSON `Content-Type: application/json`
- TI2V uses multipart/form-data `Content-Type: multipart/form-data` with file upload

**Output:** Saves generated video to specified output file

---

### 4. Video Deletion (`delete_video.py`)

Demonstrates the complete lifecycle of video generation and deletion.

**Features:**
- Creates a test video generation job
- Waits for completion
- Deletes the generated video
- Verifies deletion by attempting to retrieve the deleted video
- Tests error handling for non-existent videos

**Usage:**
```bash
# Use default localhost server
python delete_video.py

# Specify custom server URL
python delete_video.py http://your-server:8000/v1
```

**API Endpoints:**
- `POST /v1/videos` - Create video job
- `GET /v1/videos/{video_id}` - Check video status
- `DELETE /v1/videos/{video_id}` - Delete video

**Test Flow:**
1. Create video generation job
2. Wait for completion
3. Delete the video
4. Verify video returns `NotFoundError`
5. Test deletion of non-existent video

---

## Interactive sessions over WebSocket

[`streaming_session.py`](streaming_session.py) replays a short sequence of
inputs against a **session-capable, lockstep pipeline with host outputs**.
The server requires a pipeline that declares session support. This example
requires a pipeline that returns one result per action. The standard
full-clip pipelines do not provide this interface. Start the server with
`--visual_gen_streaming`. This flag enables VisualGen and registers
`/v1/sessions` on the same port as the HTTP API. A YAML file with
`session_config` also requires this flag.

```bash
trtllm-serve "$MODEL" --visual_gen_args "$CONFIG" --visual_gen_streaming
```

The client needs NumPy and websockets. Save a request as `session.json`.
This illustration assumes a pipeline declaring a single queued list input
called `action`. Use the field names, types and shapes for your pipeline.

```json
{
  "open": {"prompt": "Move the cube to the left"},
  "steps": [{"action": [0.5, -0.25]}, {"action": [0.0, 0.25]}]
}
```

```bash
python streaming_session.py session.json --url ws://localhost:8000/v1/sessions
```

- Add `--image first.png` to send a local first image as base64. For explicit
  roles or multiple references, put `image_reference` in `open` instead.
- Each step supplies all queued inputs together. The client reads any declared
  initial observation before submitting the first step. For a tensor input it
  converts a JSON array to the declared dtype and checks the exact shape
  before sending little-endian, C-order bytes.
- For exact integer actions, use unquoted JSON integers such as `9007199254740993`.
  The JSON parser reads numbers with a decimal point or exponent as binary64.
  These numbers can round or underflow to zero before the client checks the tensor.
- `--max-message-mib` sets the **client receive limit per message** before
  connecting (64 MiB in this example). The client checks each declared output
  against that limit. Size it for the largest stream in a result using
  `prod(max_shape) * dtype.itemsize`. Multiple streams and queued messages
  can use more memory in total. Use `--timeout` to change the client's default
  120-second I/O timeout.

Wait for `opened` before sending `submit` or `close`. Send the complete `submit` message
and its binary inputs. Wait for `admitted` or `rejected` before sending the
next command. You can read results while you wait. The `queue_depth` setting
counts admitted input sets. It does not allow multiple unanswered submits.
Sending ahead can prevent the server from reading keepalive replies.

### Session access and timeouts

Protect both HTTP requests and WebSocket upgrades at your gateway or in an
ASGI middleware class. A class passed with `--middleware` must check both
`http` and `websocket` scopes. With `--visual_gen_streaming`, the server
rejects HTTP-only async middleware functions and `BaseHTTPMiddleware`
subclasses at startup. Enabling streaming does not authenticate clients.
The route refuses WebSocket handshakes with an `Origin` header (HTTP 403).
To support browsers, configure a trusted gateway to validate each origin
against its allowlist before it removes that header. Authenticate the client
separately. Configure the gateway to close stalled connections.

Send the complete `open` message within 30 seconds after the WebSocket
handshake. Otherwise the server sends an `invalid_request` error and closes
the connection with code 1008. This deadline applies only to the first
message. To cancel initialization, disconnect the WebSocket. The engine can
remain busy until the worker finishes cleanup. Retry later if you receive
`unavailable`. An early `close` command causes `invalid_request` and code 1008.

After `opened`, send `close` and wait for `closed` before you reuse the
instance. A concurrent `done` can end the session first. The server allows
30 seconds total for any pending submit reply to become ready and for the
worker to confirm release. Socket writes have a separate timeout.
If the deadline expires or the worker exits, the server sends
an `internal` error and closes the connection with code 1011. The engine
can continue cleanup after a timeout. Another client can take the instance
after release.

In the YAML file, `session_config.idle_timeout` sets the engine idle limit
(default 10 seconds). Set it to `null` to disable the idle limit.
In multi-rank deployments, the collective timeout still applies.
When only the client can make progress, an idle
timeout can end the session during a slow transfer. The
`session_config.delivery_slots` setting limits outstanding results (default 2).
With `parallel_config.ulysses_head_plan`, the streaming engine sends generation
requests one at a time. Set `batching_config.max_batch_size` to 1 to avoid
waiting for batch partners.

### Session limits and recovery

- The server accepts up to 16 MiB per incoming WebSocket message. This limit
  includes the `open` message with any base64 media and each binary input.
  The transport can close an oversized message with code 1009.
- Each tensor must match the declared shape and dtype. Variable-length binary
  inputs in one `submit` share a 16 MiB budget. The server drains an
  over-budget submit and returns `rejected`. You can correct it and retry.
- An active session reserves its model instance. Other generation requests
  to that instance receive HTTP 503. Close the session when you finish.
- The server requires host output streams and JSON-compatible live defaults.
  It rejects a session if a declared input tensor exceeds the message limit.
  Send only 0 or 1 for each byte of a boolean tensor.
- A busy engine or capacity limit closes the connection with code 1013.
  Engine shutdown can return 1001. On a `rejected` reply, check `reason`.
  Correct `invalid` inputs, retry `queue_full` after the next advance, and
  stop submitting on `ended`.
- Read all streams in each result before you use it. The server finishes a
  copied result even if the engine releases the original slot. If a result
  expires before the copy finishes, `done.error` identifies the lost sequence.
  Check this field even after a normal close.
- The server aborts a write that stalls for 30 seconds and attempts a 1011
  close. A stalled client might receive neither a terminal message nor the
  close frame. Discard incomplete results and reconnect.

### Process results in Python

To process media in Python, pass a callback to `run_session`. It receives a
complete result header and read-only NumPy arrays backed by received bytes.
The example accepts numeric and boolean NumPy dtypes.

```python
import asyncio
import json
from pathlib import Path

from streaming_session import run_session

def show(header, outputs):
    for name, array in outputs.items():
        print(header["advance_index"], name, array.shape)

request = json.loads(Path("session.json").read_text())
timings = asyncio.run(run_session(
    "ws://localhost:8000/v1/sessions", request["open"], request["steps"], show
))
```

The final JSON line reports `opened_ms` and `initial_ms` from sending the open
request. Each `step_ms` covers the submit through receipt of all its media.
For a final advance without media, the timer stops at `done`.
The initial time is null if the pipeline declares no initial observation.
The client checks admission indices, result positions, payload sizes and
terminal errors. A failed step can end with `done.error` and WebSocket close
code 1000. In that case the script exits with an error and omits the timing
summary. A finite session ends with `done`. After a short replay the client
requests `close` unless it already received `done`. It accepts `closed` or a
concurrent `done`.

## Cosmos3 (T2V / I2V / V2V / Transfer / Action / T2AV / T2I)

Cosmos3 uses request fields to select the modes supported by the loaded
generator checkpoint:

| Mode | Endpoint | What selects it |
|------|----------|-----------------|
| T2V — text-to-video | `/v1/videos/sync`, `/v1/videos` | default |
| I2V / TI2V — image-conditioned video | same | `image_reference` |
| V2V — video-conditioned video | same | `video_reference` |
| Transfer — control-video generation | same | a control hint in `extra_params` |
| Action — policy / forward / inverse dynamics | same | `extra_params.action_mode`, or a checkpoint-selected Policy mode; returns a tensor payload |
| T2AV — video with synchronized audio | same | `extra_params: {"enable_audio": true}` |
| T2I — text-to-image | `/v1/images/generations` | `extra_params: {"output_type": "image"}` |

See the [Cosmos3 model README](../models/cosmos3/README.md) for
[checkpoint selection and memory requirements](../models/cosmos3/README.md#checkpoints),
[deployment configs](../models/cosmos3/README.md#deployment-configs),
[guardrail setup](../models/cosmos3/README.md#guardrails),
[static FP8](../models/cosmos3/README.md#static-fp8-checkpoints), and offline usage.
For supported request keys, inspect
[`VisualGen.extra_param_specs`](#model-specific-extra_params) on the loaded model.

### Starting the server

Cosmos3 deployment configs live in `../configs/` (one level up from here) and
are shared with the offline examples:

```bash
# 1 GPU Nano
trtllm-serve nvidia/Cosmos3-Nano --visual_gen_args ../configs/cosmos3-nano-1gpu.yaml

# Blackwell default: 4 B200/B300 GPUs (Super)
trtllm-serve nvidia/Cosmos3-Super --visual_gen_args ../configs/cosmos3-super-4gpu.yaml

# 1 GPU text-to-image deployment: warms the 1024x1024 single-frame shape
# instead of the omni video shape
trtllm-serve nvidia/Cosmos3-Super-Text2Image-4Step --visual_gen_args ../configs/cosmos3-t2i-1gpu.yaml

# Hopper: 4 H200 GPUs on one node for distilled image-to-video
trtllm-serve nvidia/Cosmos3-Super-Image2Video-4Step --visual_gen_args ../configs/cosmos3-super-4gpu-hopper.yaml

# 1 GPU Edge generator: no YAML is needed, but select the VisualGen runtime
trtllm-serve nvidia/Cosmos3-Edge --enable_visual_gen

# 1 GPU DROID policy: the checkpoint supplies its Policy deployment recipe
trtllm-serve nvidia/Cosmos3-Edge-Policy-DROID --enable_visual_gen

# 1 GPU Nano Sim Bimanual: action-conditioned video generated chunk by chunk
trtllm-serve nvidia/Cosmos3-Nano-Sim-Bimanual --visual_gen_args ../configs/cosmos3-nano-sim-1gpu.yaml
```

A local checkpoint directory works in place of any Hub ID.
For a Hub FP8 checkpoint, pass the FP8 YAML described in the model README to
`--visual_gen_args`.

### Per-mode requests

Cosmos3 supplies defaults for the universal generation controls, so `prompt`
alone is a complete T2V request. Conditioned modes additionally require their
reference, control, or action inputs. The examples pass the shape explicitly to
show what is being asked for.

**T2V — text-to-video**

```bash
curl -X POST "http://localhost:8000/v1/videos/sync" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A cute puppy playing with a ball in a park",
    "size": "1280x720",
    "num_frames": 189,
    "fps": 24
  }' \
  -o cosmos3_t2v.mp4
```

**I2V / TI2V — image-conditioned video**

```bash
curl -X POST "http://localhost:8000/v1/videos/sync" \
  -F "prompt=She turns around and smiles, then slowly walks out of the frame" \
  -F "image_reference=@./media/woman_skyline_original_720p.jpeg" \
  -F "size=1280x720" \
  -F "num_frames=189" \
  -F "fps=24" \
  -o cosmos3_i2v.mp4
```

**V2V — video-conditioned video**

Upload an MP4 or AVI through `video_reference`:

```bash
curl -X POST "http://localhost:8000/v1/videos/sync" \
  -F "prompt=Continue the same scene with smooth natural motion" \
  -F "video_reference=@/path/to/reference.mp4" \
  -F "num_frames=189" \
  -F "fps=24" \
  -o cosmos3_v2v.mp4
```

**Transfer — control-video generation**

Transfer preserves structure from a control video while the prompt determines
appearance. This request computes an edge hint from the uploaded video:

```bash
curl -X POST "http://localhost:8000/v1/videos/sync" \
  -F "prompt=The same scene rendered as a photorealistic video, sharp detail" \
  -F "video_reference=@/path/to/reference.mp4" \
  -F 'extra_params={"edge":true}' \
  -o cosmos3_transfer.mp4
```

**Action — policy / forward dynamics / inverse dynamics**

Action requests return both the rollout video and action trajectory in a tensor
payload. Leave `format` as `auto` or request `safetensors` / `pt` explicitly;
`mp4` and `avi` cannot carry the action tensor and are rejected.

Policy predicts an action trajectory and rollout from the first frame plus an
instruction:

```bash
curl -X POST "http://localhost:8000/v1/videos/sync" \
  -F "prompt=Pick up the pear and place it into the bag in the shopping cart" \
  -F "image_reference=@/path/to/first_frame.jpg" \
  -F 'extra_params={"action_mode":"policy","domain_name":"bridge_orig_lerobot"}' \
  -F "format=safetensors" \
  -o cosmos3_action_policy.safetensors
```

Forward dynamics generates a rollout from the first frame and a supplied action
trajectory. Supply `action_trajectory.json` as a list of action vectors for the
selected domain:

```bash
ACTION_PARAMS=$(
  jq -cn --slurpfile trajectory ./action_trajectory.json \
    '{action_mode:"forward_dynamics",domain_name:"av",action:$trajectory[0]}'
)

curl -X POST "http://localhost:8000/v1/videos/sync" \
  -F "prompt=The vehicle follows the supplied steering and throttle trajectory" \
  -F "image_reference=@/path/to/first_frame.jpg" \
  -F "extra_params=${ACTION_PARAMS}" \
  -F "format=safetensors" \
  -o cosmos3_action_forward.safetensors
```

Inverse dynamics predicts the action trajectory from an observation clip:

```bash
curl -X POST "http://localhost:8000/v1/videos/sync" \
  -F "prompt=Recover the robot action trajectory from this observation clip" \
  -F "video_reference=@/path/to/observation_clip.mp4" \
  -F 'extra_params={"action_mode":"inverse_dynamics","domain_name":"bridge_orig_lerobot"}' \
  -F "format=safetensors" \
  -o cosmos3_action_inverse.safetensors
```

**Cosmos3 Edge Policy DROID**

The dedicated `nvidia/Cosmos3-Edge-Policy-DROID` checkpoint selects Policy mode
and its DROID defaults automatically. Prepare the observation image and
model-space state as shown in the [model examples](../models/cosmos3/README.md#usage).

```bash
prompt=$(jq -c '.prompt' ../models/cosmos3/prompts/action_edge_policy_droid.json)

curl -X POST "http://localhost:8000/v1/videos/sync" \
  -F "prompt=${prompt}" \
  -F "image_reference=@/path/to/droid_observation.png" \
  -F 'extra_params={"action":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]}' \
  -o droid_policy.safetensors
```

With this checkpoint, omitting `format` returns a `safetensors` payload.

**Cosmos3 Nano Sim Bimanual — forward dynamics, chunk by chunk**

Start the server with the Sim config from
[Starting the server](#starting-the-server). The request carries
the first frame and the action trajectory. `actions.json` here is the object
`{"action": [T, D], "domain_names": [T]}`: one row of action values and one
embodiment name per row. The pipeline resolves the names against the
checkpoint's embodiment table; `domain_name` may also be a single name.
`action_chunk_size` is the number of action rows and `fps` the rate they were
recorded at.

```bash
jq -n --rawfile image <(base64 -w0 first_frame.png) --slurpfile sim actions.json '{
    prompt: "Smooth out a messy brown shorts with both arms and spread it flat.",
    image_reference: {content: $image, format: "base64"},
    fps: 30,
    extra_params: {
      action_mode: "forward_dynamics",
      action: $sim[0].action,
      domain_name: $sim[0].domain_names,
      action_chunk_size: ($sim[0].action | length)
    }
  }' > sim_request.json

curl -X POST "http://localhost:8000/v1/videos/sync" \
  -H "Content-Type: application/json" \
  -d @sim_request.json \
  -o sim_rollout.safetensors
```

The tensor payload contains `video` and `action`. Setting `action_mode` makes
`format=auto` resolve to `safetensors`, so `format` may be omitted. A tensor
file is the only form the result takes: `"format": "mp4"` or `"avi"` is
rejected with HTTP 400. `video` is stored as uint8 `[T, H, W, 3]`, so the file
grows with the rollout: about 1.08 GB for 901 frames at 832x480 (900 action
rows). See [Tensor-format consumer contract](#tensor-format-consumer-contract)
for reading it.

**T2AV — video with synchronized audio**

Cosmos3-Nano and Cosmos3-Super support video generation with synchronized
audio. Start the generator with the appropriate config from
[Starting the server](#starting-the-server), then set `enable_audio: true` in
the request below.

```bash
curl -X POST "http://localhost:8000/v1/videos/sync" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A cute puppy playing with a ball in a park",
    "size": "1280x720",
    "num_frames": 189,
    "fps": 24,
    "extra_params": {"enable_audio": true}
  }' \
  -o cosmos3_t2av.mp4
```

Add an `image_reference` for image-conditioned audio-video (TI2AV). In
multipart form-data, `extra_params` is sent as a JSON-encoded string:
`-F 'extra_params={"enable_audio": true}'`.

See [Media I/O dependencies](../models/cosmos3/README.md#media-io-dependencies)
for FFmpeg setup. To download tensors, use `format: "safetensors"` or `"pt"`.

**T2I — text-to-image**

Text-to-image goes to the image endpoint. Cosmos3 switches to its image-mode
defaults and generates a single frame:

```bash
curl -s -X POST "http://localhost:8000/v1/images/generations" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A medium shot of a modern robotics research laboratory",
    "size": "1024x1024",
    "response_format": "b64_json",
    "extra_params": {"output_type": "image"}
  }' \
  | python3 -c "import base64,json,sys; sys.stdout.buffer.write(base64.b64decode(json.load(sys.stdin)['data'][0]['b64_json']))" \
  > cosmos3_t2i.png
```

With the default `"response_format": "url"` the response carries a
`/v1/images/{image_id}/content` URL to download instead.

### Notes

- **Guardrail blocks** return HTTP 500 on the synchronous video and image
  endpoints (`Video generation failed` or `Image generation failed`). For
  async `POST /v1/videos`, submission returns HTTP 202. Poll
  `GET /v1/videos/{video_id}` for `status: "failed"` with the error
  `Video generation failed: output.video is None`.
- **Distilled checkpoints** (`...-4Step`) fix their step count and guidance;
  simplest is to omit `num_inference_steps` and `guidance_scale`. A value that
  matches the checkpoint is accepted, a conflicting one returns HTTP 400 naming
  the value it requires.
- **Structured prompts**: send a structured caption from the model card as the
  `prompt` string, and the offline example's
  [negative prompt](../models/cosmos3/cosmos3_negative_prompt.json) as
  `negative_prompt` — JSON-shaped prompts are re-parsed, so formatting does not
  matter.

---

## API Configuration

All examples use the following default configuration:

- **Base URL**: `http://localhost:8000/v1`
- **API Key**: `"tensorrt_llm"` (authentication token)
- **Timeout**: 300 seconds for async operations

You can customize these by:
1. Passing the base URL as a command-line argument
2. Modifying the default parameters in each script's function

## Common Parameters

### Image Generation
- `prompt`: Text description (required)
- `n`: Number of images to generate
- `size`: Image dimensions in `WxH` format (e.g., `"512x512"`, `"1024x1024"`) — or use the structured pair `width` + `height` (both required when sent)
- `seed`: Random seed; `null` / omitted means the engine draws a fresh seed
- `num_inference_steps`, `guidance_scale`, `max_sequence_length`, `negative_prompt`: per-request denoise controls (override pipeline defaults when sent)
- `extra_params`: model-specific overflow as a JSON object (see "Model-Specific `extra_params`" below). Unknown keys are rejected by the executor.
- `response_format`: `"url"` (default; HTTP URL to `/content`), `"b64_json"` (inline base64), or `"path"` (server-side on-disk path, for co-located clients)
- `format`: Generation content encoding. Image encoders: `"png"`, `"webp"`, `"jpeg"`. Tensor formats: `"safetensors"`, `"pt"`.
- Accept-and-warn OpenAI-shape fields (no engine semantic): `model`, `quality`, `style`, `user`. Sending `quality`/`style` logs a server-side WARNING; sending `model` warns on mismatch. None of these change generation behavior.

### Image Editing
- Send input images in one of two mutually exclusive fields (PNG or JPEG only; at most 16 images, 50 MiB per image, and 256 MiB total):
  - `image`: OpenAI's field. Accepts base64 strings in JSON or uploaded files in a multipart request.
  - `image_reference`: JSON `{content, format, role}` object or a list of them, where `format` is `"path"` (a server-side file under `TRTLLM_MEDIA_ALLOWED_INPUT_DIR`) or `"base64"`. `format: "url"` is rejected with HTTP 400.
    ```json
    {"prompt": "make it a watercolor", "image_reference": {"content": "/data/inputs/photo.png", "format": "path"}}
    ```

### Video Generation
- `prompt`: Text description (required)
- `size` / `width` / `height`: same convention as image
- `seconds`: Duration in seconds (engine multiplies by `frame_rate` to derive `num_frames` when the latter is absent)
- `frame_rate` (canonical) or `fps` (alias): frames per second
- `num_frames`: when set, wins over the `seconds * frame_rate` derivation
- `seed`, `num_inference_steps`, `guidance_scale`, `max_sequence_length`, `negative_prompt`: per-request denoise controls
- `image_reference`, `video_reference`, `audio_reference`: reference image(s) for I2V/TI2V, video(s) for V2V, audio(s). In JSON each takes a `{content, format, role}` object or a list of them; a multipart file upload needs no `format`.
  - `format` declares how to read `content`: `"path"` (a server-side file under `TRTLLM_MEDIA_ALLOWED_INPUT_DIR`, as a bare path or a `file://` URI; at most 200 MiB per file and 512 MiB across the `path` references of one request, so send a larger file as a multipart upload), `"url"` (`http(s)`), or `"base64"` (or a `data:` URI). It is required in JSON, where `"bytes"` is rejected — upload the file instead.

    ```json
    {"image_reference": {"content": "iVBORw0KGgoAAAANSUhEUg...", "format": "base64"}}
    ```

  - `"path"` reads a file on the *server*, so it is only meaningful for a co-located client. It is refused unless the server is started with `TRTLLM_MEDIA_ALLOWED_INPUT_DIR=<directory>`, and then only a regular file inside that directory is read. `"url"` is fetched through the SSRF-guarded loader (private-address block, redirect re-validation, timeout, size cap).
  - `format` here is the *input* wire form; the top-level `format` selects the *output* encoding.
  - `role` disambiguates a model that accepts the same modality in more than one role — Wan 2.1 I2V takes a first frame and an optional last frame. Roles and lists need a JSON body; a multipart upload is a single file with no role.

    ```json
    {"image_reference": [
      {"content": "<base64>", "format": "base64", "role": "first_frame"},
      {"content": "<base64>", "format": "base64", "role": "last_frame"}
    ]}
    ```

  - **Supported formats**: PNG and JPEG images; MP4 and AVI video, with H.264 the tested codec and others best-effort. HEIF/AVIF are not supported.
- `input_reference` (deprecated): a single image or video reference, routed by content signature to I2V or V2V. A JSON request carries base64 bytes and a multipart request uploads the file; it is ignored when `image_reference` / `video_reference` is also given. Prefer the typed fields.
- `extra_params`: model-specific overflow (see below)
- `response_format`: `"file"` (default; `FileResponse` byte download) or `"path"` (server-side output path JSON, for co-located clients)
- `format`: Generation content encoding. Video encoders: `"mp4"`, `"avi"`, `"auto"`. Tensor formats: `"safetensors"`, `"pt"` (carries every generated tensor, including video, audio, or action, plus scalar metadata in one payload).
- `x264_preset`, `x264_crf`: libx264 preset and constant rate factor (0 to 51) of this request's MP4. The server rejects them with HTTP 400 when the output is not an MP4.

> **`response_format="path"`** (image and video) returns absolute server-side file paths under the server's media-storage directory (`TRTLLM_MEDIA_STORAGE_PATH`), for clients co-located with the server (shared filesystem). Enabled by default; set `TRTLLM_MEDIA_DISABLE_PATH_RESPONSE=1` to reject `path` requests with HTTP 400; a VisualGen server refuses to start if the variable holds any value other than `0`, `1` or empty. The former name `TRTLLM_DISALLOW_LOCAL_MEDIA_PATH` is no longer read: a VisualGen server started with it set to a value other than `0` or empty refuses to start and names the new variable. A reference sent with `format="path"` is governed separately, by `TRTLLM_MEDIA_ALLOWED_INPUT_DIR`.

#### Media-storage directory

Generated media is written under `TRTLLM_MEDIA_STORAGE_PATH`, whatever `response_format` the request asks for — a `file` download is served from a file written there first.

| `TRTLLM_MEDIA_STORAGE_PATH` | Where media lands |
|---|---|
| set | the directory named, as given |
| unset, or set to an empty string | `$CWD/trtllm_generated/<yymmdd-hhmmss>/`, a new directory per server |
| unset, and the working directory cannot be written | a temporary directory |

The stamped directory keeps one run's output separable from the next, and lets two servers on one node write side by side. The server logs the directory it settled on as it starts, which is the way to find the fallback one. Nothing removes any of it: media accumulates until you delete it. A server killed while it saves can also leave a hidden `.visual_gen_save_*` directory there, which is safe to delete once no server writes to that directory. A server killed while it publishes a batch can also leave part of the batch under its final names, or an empty file at a final name where the file system has no hard links.

#### Tensor-format consumer contract

When `format="safetensors"` or `format="pt"`, the payload bundles every populated tensor (`image` / `video` / `audio` / `action`) and the scalar metadata (`frame_rate`, `audio_sample_rate`) into one file.

- **`pt`**: `torch.load(buf, weights_only=True)` returns a dict with the tensor keys and the scalars as native Python values.
- **`safetensors`**: `safetensors.torch.load(bytes)` returns a dict with the tensor keys and each scalar as a 0-d tensor under the same key — call `.item()` to unbox (e.g. `loaded["frame_rate"].item()`). The same scalars are also written to the safetensors file header as strings; `safe_open(path, framework="pt").metadata()` exposes them in that form for consumers that prefer header access.

#### Unknown-field policy

The visual-gen endpoints reject unknown top-level fields with HTTP 422 (`extra="forbid"`). Anything model-specific belongs inside `extra_params`. Sending `output_format`, top-level `guidance_rescale`, or — for video — top-level `n` returns 422 with the offending field named in the error body.

#### Model-specific `extra_params`

Use the Python API to discover accepted keys for a loaded pipeline:

```python
generator = VisualGen(model="...")
print(generator.extra_param_specs)   # {key: ExtraParamSchema(type=..., range=..., default=..., description=...)}
```

Examples:
- **LTX-2**: `stg_scale`, `stg_blocks`, `modality_scale`, `guidance_rescale`, `output_type`, ...
- **Wan 2.2 A14B**: `guidance_scale_2`, `boundary_ratio`
- **Wan 2.1 / Flux**: no model-specific `extra_params` declared

> **Note:** LTX-2 generates video **with audio**. Its Gemma3 text encoder defaults to
> `google/gemma-3-12b-it`; override it with `pipeline_config.text_encoder_path` in
> `ltx2.yml` when serving from a local copy.

## Quick Reference - curl Examples

### Text-to-Video (JSON)
```bash
curl -X POST "http://localhost:8000/v1/videos" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A cool cat on a motorcycle",
    "seconds": 4.0,
    "fps": 24,
    "size": "256x256"
  }'
```

### Text-to-Video with LTX-2 (JSON, generates video with audio)
```bash
curl -X POST "http://localhost:8000/v1/videos" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ltx2",
    "prompt": "A cool cat on a motorcycle",
    "seconds": 5.0,
    "fps": 24,
    "size": "1280x720"
  }'
```

### Text+Image-to-Video (Multipart with File Upload)
```bash
curl -X POST "http://localhost:8000/v1/videos" \
  -F "prompt=She turns around and smiles" \
  -F "image_reference=@./media/woman_skyline_original_720p.jpeg" \
  -F "seconds=4.0" \
  -F "fps=24" \
  -F "size=256x256" \
  -F "guidance_scale=5.0"
```

### Omni inputs: text, image, video, and audio

A single request can combine `prompt`, `image_reference`, `video_reference`, and
`audio_reference`. This contract applies to any model that declares the relevant
reference slots; unsupported modalities and model-specific reference limits are
rejected. Both `/v1/videos` and `/v1/videos/sync` accept JSON reference objects
(or lists of objects) and multipart uploads. Repeat a multipart reference field
for multiple files. Uploads and JSON reference objects/lists can also be mixed
under the same field, preserving their order within that modality.

Start the server with a model and configuration that support the requested
combination of inputs. Follow that model's setup instructions for media-decoding
dependencies, supported formats, and sample rates. For example:

```bash
curl -X POST "http://localhost:8000/v1/videos" \
  -F 'prompt=Animate the subject using the reference motion and sound.' \
  -F 'image_reference=@./subject.png' \
  -F 'image_reference=@./style.png' \
  -F 'video_reference=@./motion.mp4' \
  -F 'audio_reference=@./sound.wav'
```

Reference roles, count limits, and cross-modality ordering are defined by the
loaded model. Pass any supported model-specific options through `extra_params`.

### Check Video Status
```bash
curl -X GET "http://localhost:8000/v1/videos/{video_id}"
```

The async job's `status` advances `queued` → `generating` (model inference) → `postprocessing` (encode the media and/or write the output file) → `completed`. The `generating` → `postprocessing` transition marks the end of inference; poll for `completed` to download via `/content`.

### Download Video
```bash
# The server returns either MP4 (with ffmpeg) or AVI (without ffmpeg)
# Check the Content-Type header to determine the format
curl -X GET "http://localhost:8000/v1/videos/{video_id}/content" -o output.mp4

# Or use -J -O to let curl use the server-provided filename
curl -X GET "http://localhost:8000/v1/videos/{video_id}/content" -J -O
```

### Delete Video
```bash
curl -X DELETE "http://localhost:8000/v1/videos/{video_id}"
```

## API Endpoints Summary

| Endpoint | Method | Mode | Content-Type | Purpose |
|----------|--------|------|--------------|---------|
| `/v1/videos` | POST | Async | JSON or Multipart | Create video job |
| `/v1/videos/sync` | POST | Sync | JSON or Multipart | Generate video or tensor payload synchronously |
| `/v1/videos/{id}` | GET | - | - | Get video status/metadata |
| `/v1/videos/{id}/content` | GET | - | - | Download video file |
| `/v1/videos/{id}` | DELETE | - | - | Delete video |
| `/v1/videos` | GET | - | - | List all videos |
| `/v1/images/generations` | POST | - | JSON | Generate images (T2I) |

**Note:** Both `/v1/videos` (async) and `/v1/videos/sync` (sync) support:
- **JSON**: Standard text-to-video (T2V)
- **Multipart/Form-Data**: Image- or video-conditioned generation with file upload
- **Cosmos3 model-specific modes**: Transfer, Action, and synchronized audio-video through `extra_params`

## Error Handling

All examples include comprehensive error handling:

- Connection errors (server not running)
- API errors (invalid parameters, model not found)
- Timeout errors (generation taking too long)
- Resource errors (video not found for deletion)

Errors are displayed with full stack traces for debugging.

## Output Files

Generated files are saved to the current working directory:

- `output_generation.png` - Synchronous image generation (`sync_image_gen.py`)
- `output_sync.mp4` or `output_sync.avi` - Synchronous video generation (`sync_video_gen.py`)
- `output_async.mp4` or `output_async.avi` - Asynchronous video generation (`async_video_gen.py`)

**Note:** You can customize output filenames using the `--output` parameter in all scripts.

## Video Encoding

The server supports two video encoding modes:

| Encoder | Format | Requirements | Features |
|---------|--------|--------------|----------|
| **FFmpeg (H.264)** | MP4 | ffmpeg installed | Better compression, audio support |
| **Pure Python (MJPEG)** | AVI | None (built-in) | No external dependencies |

The server automatically selects the best available encoder. The example scripts detect the actual format from the server response and adjust the output filename extension accordingly.
