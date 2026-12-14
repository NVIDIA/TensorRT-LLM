# Visual Generation (Beta)

```{note}
This feature is in **beta** stage. APIs, supported models, and optimization options are
actively evolving and may change in future releases.
```

## Background

Visual generation models based on diffusion transformers (DiT) have become the standard for high-quality image and video synthesis. These models iteratively denoise latent representations through a learned transformer backbone, then decode the final latents with a VAE to produce pixels.

TensorRT-LLM **VisualGen** provides a unified inference stack for diffusion models, with a pipeline architecture separate from the LLM inference path. Key capabilities include:

- A shared pipeline abstraction covering the denoising loop, guidance strategies, and component loading.
- Pluggable attention backends: PyTorch SDPA (`VANILLA`), TRT-LLM kernels (`TRTLLM`), cuDNN fused SDPA (`CUDNN`), FlashInfer FP16/BF16 dense prefill (`FLASHINFER`), TRT-LLM CuTe DSL kernels (`CUTEDSL`, Blackwell-class GPUs), and Flash Attention 4 (`FA4`).
- Quantization support (dynamic and static) using the [ModelOpt](https://github.com/NVIDIA/TensorRT-Model-Optimizer) configuration format.
- Quantized attention support: see [VisualGen Quantized Attention](../features/visualgen-quantized-attention.md).
- Sparse attention support: see [VisualGen Sparse Attention](../features/visualgen-sparse-attention.md).
- Multi-GPU parallelism (CFG parallel, Ulysses sequence parallel, Tensor parallelism).
- **Step caching** — three runtime caching backends (**TeaCache**, **Cache-DiT** and **SeaCache**) that skip transformer computation on steps where the step-to-step change is small.
- CPU offloading to reduce peak GPU memory usage.
- `trtllm-serve` integration with OpenAI-compatible API endpoints for image and video generation.

## Supported Models

| HuggingFace Model ID | Tasks |
|---|---|
| `black-forest-labs/FLUX.1-dev` | Text-to-Image |
| `black-forest-labs/FLUX.2-dev` | Text-to-Image |
| `black-forest-labs/flux-3-image-klein-base` | Text-to-Image, Image-to-Image |
| `black-forest-labs/flux-3-image-klein` | Text-to-Image, Image-to-Image |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Text-to-Video |
| `Wan-AI/Wan2.1-T2V-14B-Diffusers` | Text-to-Video |
| `FastVideo/Wan2.1-VSA-T2V-14B-720P-Diffusers` | Text-to-Video (VSA) |
| `Wan-AI/Wan2.1-I2V-14B-480P-Diffusers` | Image-to-Video |
| `Wan-AI/Wan2.1-I2V-14B-720P-Diffusers` | Image-to-Video |
| `Wan-AI/Wan2.2-T2V-A14B-Diffusers` | Text-to-Video |
| `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | Image-to-Video |
| `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | Text-to-Video, Image-to-Video |
| `FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers` | Text-to-Video (3-step distilled) |
| `Lightricks/LTX-2` | Text-to-Video (with Audio), Image-to-Video (with Audio) |
| `Lightricks/LTX-2.3` | Text-to-Video (with Audio), Video-to-Video (with Audio) |
| `FastVideo/FastVideo-FastH3-8-Step-V2` | Text-to-Video (with Audio, 8-step distilled) |
| `Qwen/Qwen-Image` | Text-to-Image |
| `Qwen/Qwen-Image-2512` | Text-to-Image |
| `Qwen/Qwen-Image-Layered` | Image-to-Image |
| `Qwen/Qwen-Image-Edit-2511` | Image Editing (text+images-to-image) |
| `nvidia/Cosmos3-Nano` | Text-to-Image, Text-to-Video, Image-to-Video |
| `nvidia/Cosmos3-Super` | Text-to-Image, Text-to-Video, Image-to-Video |
| `nvidia/Cosmos3-Super-Text2Image-4Step` | Text-to-Image (DMD2-distilled, fixed 4-step schedule) |
| `nvidia/Cosmos3-Super-Image2Video-4Step` | Image-to-Video (DMD2-distilled, fixed 4-step schedule) |
| `nvidia/Cosmos3-Edge` | Text-to-Image, Text-to-Video, Image-to-Video (Nemotron-dense backbone, 480p-native) |
| `nvidia/Cosmos3-Edge-FP8` | Text-to-Image, Text-to-Video, Image-to-Video (static ModelOpt FP8, W8A8/W8A16 step policy) |
| `nvidia/Cosmos3-Nano-Sim-Bimanual` | Action-conditioned video (forward dynamics from a first frame and an action trajectory, generated chunk by chunk over a K/V cache) |
| `nvidia/Cosmos3-Nano-Transfer-Auto` | Multi-camera Text-to-Video, Image-to-Video, Video-to-Video, each with optional per-camera control videos (transfer) |
| `nvidia/Cosmos3-Nano-Sim-Auto` | Multi-camera Image-to-Video with per-camera control videos, generated chunk by chunk (causal, fixed 4-step schedule) |
| `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v` | Text-to-Video |
| `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v` | Text-to-Video |
| `MiniMaxAI/MiniMax-H3`\* | Text-to-Video, First/Last-Frame-to-Video, Reference-to-Video (all with Audio) |
| `zai-org/GLM-Image` | Text-to-Image |

\* The published [MiniMax-H3 checkpoint license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) restricts use by territory. Obtain legal approval before downloading or running the weights.


Models are auto-detected from the checkpoint directory. Diffusers-format models are detected via `model_index.json` (or `modular_model_index.json` for modular pipelines); LTX-2 monolithic safetensors checkpoints are detected via embedded metadata. The `AutoPipeline` registry selects the appropriate pipeline class automatically.

### Feature Matrix

| Model | FP8 blockwise | NVFP4 | TeaCache | Cache-DiT\*\*\* | SeaCache | CPU Offloading | CFG Parallelism | Ulysses Parallelism | Parallel VAE | CUDA Graph | torch.compile | trtllm-serve | Attention2D | Ring Attention | Tensor Parallelism\* | Text Encoder TP | SOL-Attn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **FLUX.1** | Yes | Yes | Yes | Yes | No | No | No | Yes | No | Yes | Yes | Yes | Yes | Yes | Yes | No | No |
| **FLUX.2** | Yes | Yes | Yes | Yes | No | No | No | Yes | No | Yes | Yes | Yes | Yes | Yes | Yes | No | No |
| **FLUX 3 Klein Base** | Yes | Yes | No | Yes | No | No | Yes | Yes | No | Yes | Yes | Yes | No | No | Yes | No | Yes |
| **FLUX 3 Klein** | Yes | Yes | No | Yes | No | No | No | Yes | No | Yes | Yes | Yes | No | No | Yes | No | Yes |
| **Wan 2.1** | Yes | Yes | Yes | Yes | No | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | No | Yes |
| **Wan 2.1 VSA** | Yes | Yes | Yes | Yes | No | Yes | Yes | Yes | Yes | Yes | Yes | Yes | No | No | Yes | No | Yes |
| **Wan 2.2** | Yes | Yes | Yes | Yes | No | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | No | Yes |
| **FastWan 2.2** | Yes | Yes | No | No | No | No | No | No | No | Yes | Yes | Yes | No | No | No | No | No |
| **LTX-2** | Yes | Yes | Yes | Yes | No | No | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | No | No | Yes |
| **LTX-2.3** | Yes | Yes | No | No | No | No | No | Yes | Yes | Yes | Yes | Yes | No | No | No | No | No |
| **MiniMax-H3**† | Yes | Yes | No | No | Yes | Yes | No | Yes | Yes | No | Yes | Yes | No | No | Yes | Yes | No |
| **FastH3**‡ | Yes | Yes | No | No | No | No | No | No | No | No | Yes | Yes | No | No | No | No | No |
| **Qwen-Image** | Yes | Yes | Yes | Yes | No | No | Yes | Yes | No | Yes | Yes | Yes | Yes | Yes | No | No | No |
| **Qwen-Image-Layered** | Yes | No | No | Yes | No | No | No | No | No | Yes | Yes | Yes | No | No | No | No | No |
| **Qwen-Image-Edit-2511** | Yes | Yes | No | No | No | No | Yes | Yes | No | Yes | Yes | Yes | No | No | No | No | No |
| **Cosmos3**\*\*\*\* | Yes\*\*\*\*\*\*\* | Yes\*\*\*\*\*\*\* | No | No | Yes\*\* | Yes\*\*\*\*\*\*\*\*\* | Yes | Yes\*\*\*\*\*\*\*\* | Yes\*\*\*\*\*\*\*\* | Sim-Bimanual, Transfer-Auto and Sim-Auto only\*\*\*\*\* | Yes\*\*\*\*\*\*\*\* | Yes | No | No | Yes\*\*\*\*\*\* | No | No |
| **HunyuanVideo 1.5** | Yes | Yes | No | No | No | No | No | No | No | No | No | Yes | No | No | No | No | No |
| **GlmImage** | Yes | Yes | No | No | No | No | No | No | No | No | No | Yes | No | No | No | No | No |

\* Wan 2.1 and Wan 2.2 (not VSA) also support a token-sharded TP layout (prototype), enabled with `parallel_config.tp_layout: token_sharded`; see [Multi-GPU Parallelism](#multi-gpu-parallelism).

\*\* SeaCache on Cosmos3: single-GPU base (non-distilled) checkpoints, multi-frame video generation without audio, action or transfer controls; see [SeaCache](#seacache). Step caching does not apply to the multi-camera Cosmos3-Nano-Transfer-Auto pipeline: loading fails with an error when any cache backend is configured.

\*\*\* With CUDA graphs on, Cache-DiT caches blocks only on FLUX.1 and FLUX.2, which capture each block as its own graph. Other models capture the whole transformer forward, so Cache-DiT caches nothing; disable `cuda_graph_config.enable` to use Cache-DiT with them. See [VisualGen CUDA Graphs](../features/visualgen-cuda-graph.md).

\*\*\*\* `nvidia/Cosmos3-Nano-Sim-Bimanual` generates the video chunk by chunk over a K/V cache instead of denoising the whole clip, and needs the `CUDNN` or `TRTLLM` attention backend. For this checkpoint, Ulysses parallelism, CUDA Graph and `trtllm-serve` are supported. Tensor parallelism, CFG parallelism and static FP8 checkpoints are refused at load. SeaCache and torch.compile do not apply: SeaCache rejects few-step checkpoints, and torch.compile covers a forward path the chunked generation does not run. The remaining columns have not been validated on this checkpoint.

† MiniMax-H3 Ulysses supports `VANILLA`, `FA4`, unquantized `FLASHINFER`, `TRTLLM` without a quantized recipe or `skip_softmax`, and `CUTEDSL` with DeCo-Attention (`algorithm: deco_attention`); other recipes fail at load. On `TRTLLM` sparse routes, a per-tensor FP8 recipe runs routed calls unquantized; use a block-scaled Sage recipe to quantize Q/K/V. `TRTLLM` attention on MiniMax-H3 is restricted to SM100 and SM103.

‡ FastH3 runs text-to-video only on one GPU with VSA (`TRTLLM` by default, or `CUTEDSL` on Blackwell up to 4096 tiles) using the checkpoint's `fastvideo_inference.json` schedule.

\*\*\*\*\* Among Cosmos3 checkpoints, CUDA graphs are supported by Cosmos3-Nano-Sim-Bimanual (see \*\*\*\*) and, experimentally, by the multi-camera pipelines (Cosmos3-Nano-Transfer-Auto and Cosmos3-Nano-Sim-Auto; see their sections for what is validated). The single-view `Cosmos3OmniMoTPipeline` (used by Cosmos3-Nano, Cosmos3-Super and Cosmos3-Edge) refuses them, with or without CPU offloading: loading fails with an error when `cuda_graph_config.enable` is set. Multi-camera CUDA graphs are experimental in every combination, including `VANILLA` attention on 1 GPU: component tests on small random-weight models, run with torch.compile disabled, compare them with eager for `VANILLA`, `FA4`, and `CUDNN` attention on 1 GPU and for Ulysses parallelism 2 on 2 GPUs, but none is validated end to end. The multi-camera pipeline refuses CUDA graphs with CFG parallelism (`cfg_size: 2`) and with `FLASHINFER` attention. CUDA graphs combined with torch.compile (`pipeline_config` `enable_torch_compile: true` with `torch_compile_config.enable: true`) are not covered by these tests. Each new graph key costs two eager forwards plus a capture on its first step; see the multi-camera notes below.

\*\*\*\*\*\* Tensor Parallelism does not apply to Cosmos3-Nano-Transfer-Auto: its multi-camera transformer rejects `tp_size > 1`; use CFG and Ulysses parallelism instead.

\*\*\*\*\*\*\* FP8 blockwise and NVFP4 are not validated for the multi-camera Cosmos3-Nano-Transfer-Auto pipeline.

\*\*\*\*\*\*\*\* For Cosmos3-Nano-Transfer-Auto, see the multi-camera notes below. Parallel VAE is not supported for Cosmos3-Nano-Transfer-Auto: loading fails with an error when `parallel_vae_size` is above 1.

\*\*\*\*\*\*\*\*\* For Cosmos3-Nano-Transfer-Auto, `cpu_offload_config.enable` alone offloads nothing: the multi-camera pipeline defines no default offload stages. Set `cpu_offload_config.stages` from its offloadable components, `vae` and, when the guardrails are enabled, `text_guardrail` and `video_guardrail`; its transformer cannot be offloaded. The GPU arena that offloaded stages load into is sized to the largest stage and stays allocated, so offloading only `vae` saves no GPU memory.

The multi-camera attention of Cosmos3-Nano-Transfer-Auto merges its same-camera and cross-camera passes by log-sum-exp. It runs on the configured `attention_config.backend` when that backend is `FA4`, `FLASHINFER`, or `CUDNN` and no quantized or sparse attention recipe is set. Otherwise, including the default `VANILLA` and `TRTLLM` and also `CUTEDSL`, it runs on PyTorch SDPA. `FA4`, `FLASHINFER`, and `CUDNN` are opt-in, supported backends for the multi-camera attention; their outputs are not bitwise identical to the default path. With 3 cameras, their front-camera LPIPS against the official code is up to about 1.8x the official code's own run-to-run spread (1.00-1.07x with 1 camera); this comparison was measured outside CI. A one-camera request has no cross-camera pass and runs the standard Cosmos3 generation attention on the configured backend (`TRTLLM` falls back to `VANILLA`). With `CUDNN`, each camera caption length not seen before in the process builds one cuDNN graph for the same-camera pass, at most one per camera per request. On B200 a build takes about 40 ms, once, on that request's first denoising step. Each graph keeps about 0.14 MiB of device memory and up to about 1.3 MiB of host memory. The graphs are not evicted. The pipeline rejects `FLASHINFER` with CUDA graphs; use `FA4` or `CUDNN` instead (CUDA graphs with these backends are experimental). Cosmos3 does not support `CUTEDSL` with Ulysses.

The following Cosmos3-Nano-Transfer-Auto paths are experimental: Ulysses parallelism with `ulysses_size` above 2, and torch.compile. torch.compile and Ulysses parallelism at `ulysses_size` 4 fall outside the validated numerical tolerance against the reference on one perceptual metric (front-camera LPIPS; this comparison against the reference was measured outside CI, and no CI test checks it). Higher `ulysses_size` values are untested. The multi-camera pipeline therefore runs eager unless its `pipeline_config` key `enable_torch_compile` is `true` (default `false`; `VisualGen.pipeline_config(model)` lists it) and `torch_compile_config.enable` is `true`: both must be on to compile it. The validated path is `VANILLA` (PyTorch SDPA) multi-camera attention (`attention_config.backend: VANILLA`), eager (torch.compile not enabled), on 1 GPU or with `parallel_config.cfg_size: 2`, `parallel_config.ulysses_size: 2`, or both. The shipped `examples/visual_gen/configs/cosmos3-nano-transfer-auto-1gpu.yaml` and `examples/visual_gen/configs/cosmos3-nano-transfer-auto-4gpu.yaml` set these values. Validated requests use per-camera control videos; requests without control videos are not validated for output quality. Multi-camera CUDA graphs (`cuda_graph_config.enable`) are experimental and not part of the validated (eager) path, including with `VANILLA` attention on 1 GPU: component tests on small random-weight models match eager for `VANILLA`, `FA4`, and `CUDNN` attention on 1 GPU and for Ulysses parallelism 2 on 2 GPUs, but none of these combinations is validated end to end. The pipeline refuses CUDA graphs with CFG parallelism (`cfg_size: 2`). These component tests run with torch.compile disabled; CUDA graphs combined with torch.compile (`pipeline_config` `enable_torch_compile: true` with `torch_compile_config.enable: true`) are experimental and not covered by them. CUDA graphs are keyed on the cameras, each camera's caption length, and other request settings such as the resolution, frame count, mode, control presence, and fps; at most four are kept per transformer runner (Linear `quant_config.ignore_steps` adds a separate BF16 runner, so one rank can keep eight), so a request that changes any of these captures new graphs on its first step. Each new key costs two eager forwards plus a capture on that step, and a replay saves about 0.3-1.2% of a step, so CUDA graphs suit workloads that repeat the same key. `TRTLLM` and `CUTEDSL` are not validated for Cosmos3-Nano-Transfer-Auto: the multi-camera attention falls back to SDPA, but the caption (text-tower) self-attention runs on the configured backend.

With CFG or Ulysses parallelism, an error raised on some ranks but not all after the camera inputs are agreed across ranks (denoising, which runs the transformer and its CFG and Ulysses collectives), for example a CUDA out-of-memory error on one rank, leaves the other ranks waiting in a collective until the process-group timeout; the server must then be restarted.

Each Cosmos3-Nano-Transfer-Auto warmup shape set in `compilation_config` (`resolutions` and `num_frames`) runs one text2video request with a control video on all 11 rig cameras, so a configured shape must fit 11 cameras in GPU memory. The warmup key holds only the height, width and frame count, so requests with other camera sets or without control videos are not covered by the warmup.

Cosmos3-Nano-Sim-Auto, the causal distilled counterpart of Cosmos3-Nano-Transfer-Auto, takes the same `extra_params.multiview` requests (below) and generates the latent frames chunk by chunk: the conditioning frame, then three latent frames per chunk, each chunk denoised by a fixed 4-step sampler while it reads a rolling key/value memory of the first and the previous chunk. It accepts `image2video` requests with a control video on every camera, `num_inference_steps` 4 and `guidance_scale` 1 (the pipeline defaults) and no `per_view_negative_prompt` or `flow_shift`; anything else is rejected. It runs on 1 GPU or with Ulysses parallelism (`parallel_config.ulysses_size: 2`), on the multi-camera attention backends described above; loading fails with an error when CFG parallelism, a `ulysses_size` above 2, `quant_config.ignore_steps` or `quant_attention_config.ignore_steps` are configured. Requests outside this surface are rejected at submission (HTTP 400 over `trtllm-serve`) when they break the `extra_params.multiview` rules above; a `num_inference_steps` or `guidance_scale` other than the defaults is rejected when the request runs. `examples/visual_gen/configs/cosmos3-nano-sim-auto-1gpu.yaml` sets the validated path (`VANILLA` attention, eager). CUDA graphs (`cuda_graph_config.enable`) and torch.compile (`pipeline_config` `enable_torch_compile: true` with `torch_compile_config.enable: true`, as `examples/visual_gen/configs/cosmos3-nano-sim-auto-compile-1gpu.yaml` sets) are experimental; loading fails with an error when torch.compile is combined with `torch_compile_config.enable_fullgraph: true`, because the rolling-memory write is a graph break. A chunk's CUDA graph is keyed on the chunk's layout (its frame count, the chunks in the rolling memory, which memory frames fall in the cross-camera window) and not on its position in the video, so the later chunks of a rollout replay one graph; a 30 fps rollout captures at most six graphs and the pipeline keeps up to eight. With CUDA graphs on, the rolling memory keeps its buffers between requests of the same size. CUDA graphs give the eager output bit for bit, on 1 GPU and with Ulysses parallelism 2, and save 2-5% of the denoising time of a repeated request; the first request of a new size also pays the captures. torch.compile shortens the denoising of a repeated request by about a quarter after a compile on the first request, and its output is not bitwise equal to eager: the causal rollout carries the compiled kernels' bf16 differences from chunk to chunk, as it does the differences between two attention backends. These measurements were made outside CI (one B200, 3 cameras, 480p, `VANILLA`; see the example README).

Cosmos3-Nano-Transfer-Auto takes its cameras in `extra_params.multiview`: `model_mode` plus `views`, a list of `{camera_key, caption, control, vision}`. `control` and `vision` are encoded video bytes or a uint8 `[T, H, W, 3]` tensor. Encoded bytes must be an MP4 or AVI container (checked by header) whose frame size is at most 3840 x 2160 pixels (width times height, read from the stream before any frame is decoded), and the size the cover resize to the request `height` x `width` scales that frame to before cropping must also be at most 3840 x 2160 pixels (every bucket admits any source with an aspect ratio between 1:5 and 5:1). A uint8 tensor is held to the same cover-resize limit, checked on its frame size before any frame is resized. The video is decoded 8 frames at a time, each batch resized to the request size before the next is decoded; a stream that ends before the frames the request reads although its container declares them, or whose decoded frames differ from its declared size, is rejected. When PyNvVideoCodec loads in the process that submits the request, each encoded camera video is also demuxed on the CPU at submission (container only, no frame is decoded), so a video that cannot be demuxed or whose coded frame size is over the limit is rejected before the request is queued; the cover-resize limit is checked when the request runs, before the video decoder is opened, and corruption that shows only when frames are decoded is found while decoding. The Python API reports these errors as exceptions: `generate` and `generate_async` raise `ValueError` for a request rejected at submission, and for a request with a single string prompt that fails when it runs, `generate` (or the result of `generate_async`) raises `ValueError` for unusable camera media and `RuntimeError` when the GPU video decoder cannot be opened for a video the CPU demuxer reads (an unsupported codec or profile cannot be told apart from a decoder or driver failure there); with a list of prompts, nothing is raised for such a failure and each returned output reports it in its `error` field. Over `trtllm-serve`, a request rejected at submission gets HTTP 400 on both `/v1/videos` and `/v1/videos/sync`; for a request that fails when it runs, `/v1/videos/sync` returns 400 for unusable camera media and 500 when the video decoder cannot be opened, and a `/v1/videos` job ends `failed`. Over `trtllm-serve` (JSON), `control` and `vision` are plain single-line (unwrapped) base64 strings of the encoded video, without a `data:` URI prefix. The API server decodes these base64 strings, for every camera, without a size limit; deployments should set a request-body size limit, in a reverse proxy or in ASGI middleware added with `trtllm-serve --middleware`. The request `prompt` is required by the API and must be empty, because every camera brings its own caption. Each caption, and `per_view_negative_prompt` (which becomes every camera's unconditional caption), may take at most 4096 tokens, including its system prompt and the chat-template tokens (a caption is counted before the camera header, metadata and control sentence are added, the negative prompt before metadata is added; a `per_view_negative_prompt` string that parses as a JSON object is counted as its serialized JSON, with every non-ASCII character escaped as `\uXXXX`); a longer one is rejected, never truncated, when the request is submitted if the submitting process can load the checkpoint's `text_tokenizer` (over `trtllm-serve`, with HTTP 400 on both routes), else when it runs. The output is one video holding every camera's frames back to back in `views` order (`V * T` frames for `V` cameras of `T` frames each, where `T` is the request `num_frames` rounded up to the next `1 + 4k`). A minimal JSON request to `POST /v1/videos/sync` (as base64 strings, optionally add `control` to every camera, or to none, and add `vision` to every camera for `image2video` and `video2video`):

```json
{
  "prompt": "",
  "seed": 0,
  "extra_params": {
    "multiview": {
      "model_mode": "text2video",
      "views": [
        {"camera_key": "camera_front_wide_120fov", "caption": "A car drives down a city street."}
      ]
    }
  }
}
```

SOL-Attn is a runtime sparse-attention feature of the `TRTLLM` and `CUTEDSL` backends (bfloat16 self-attention with `head_dim=128` on SM100/SM103); it needs no dedicated checkpoint. Video Sparse Attention (VSA) requires a VSA-fine-tuned checkpoint and is therefore listed as its own model, `Wan 2.1 VSA`. See [VisualGen Sparse Attention](../features/visualgen-sparse-attention.md) for both.

## Quick Start

Here is a simple example to generate a video with Wan 2.1:

```bash
python examples/visual_gen/quickstart_example.py
```

To learn more about VisualGen, see [`examples/visual_gen/`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/visual_gen) for more examples including text-to-image, image-to-video, and batch generation.

### Usage with `trtllm-serve`

The `trtllm-serve` command automatically detects diffusion models (by the presence of `model_index.json`) and launches an OpenAI-compatible visual generation server with image and video generation endpoints.

See [`examples/visual_gen/serve/`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/visual_gen/serve) for server launch instructions, example configurations, and API usage.

### Serving Endpoints

When served via `trtllm-serve`, the following OpenAI-compatible endpoints are available:

| Endpoint | Method | Purpose |
|---|---|---|
| `/v1/images/generations` | POST | Synchronous image generation |
| `/v1/images/edits` | POST | Image editing |
| `/v1/videos` | POST | Asynchronous video generation |
| `/v1/videos/sync` | POST | Synchronous video generation |
| `/v1/videos/generations` | POST | Deprecated alias of `/v1/videos/sync` (kept for back-compat) |
| `/v1/videos/{id}` | GET | Video status / metadata |
| `/v1/videos/{id}/content` | GET | Download generated video |
| `/v1/videos/{id}` | DELETE | Delete generated video |
| `/v1/videos` | GET | List all videos |

The asynchronous `/v1/videos` job advances through `GET /v1/videos/{id}`: `queued` → `generating` (model inference) → `postprocessing` (encode the media and/or write the output file) → `completed`. The `generating` → `postprocessing` transition marks the end of inference; the video is downloadable via `/content` once `completed`.

`response_format="path"` returns the generated file's server-side path (under `TRTLLM_MEDIA_STORAGE_PATH`) for co-located clients, enabled by default. Set `TRTLLM_MEDIA_DISABLE_PATH_RESPONSE=1` to reject such requests with HTTP 400; a VisualGen server refuses to start if the variable holds any value other than `0`, `1` or empty. The former name `TRTLLM_DISALLOW_LOCAL_MEDIA_PATH` is no longer read: a VisualGen server started with it set to a value other than `0` or empty refuses to start and names the new variable. A reference sent with `format="path"` is the other direction, the server reading a file: it is read only when the server is started with `TRTLLM_MEDIA_ALLOWED_INPUT_DIR=<directory>` and the file is a regular file inside that directory, the same policy `/v1/chat/completions` applies to local media URLs. See the [serve examples](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/visual_gen/serve) for the full `response_format` reference.

MP4 output needs an `ffmpeg` with the libx264 encoder on the server's `PATH`; check that your runtime has one. The server encodes MP4s with the libx264 preset from `TRTLLM_VIDEO_ENCODING_X264_PRESET` (default `medium`) and constant rate factor 23. A video request can set either for its own MP4 with `x264_preset` and `x264_crf` (0 to 51). The server rejects a request that sets them for an output that is not an MP4 with HTTP 400. An AVI that ffmpeg encodes uses the preset from `TRTLLM_VIDEO_ENCODING_X264_PRESET` and CRF 23. Without ffmpeg, the server writes AVI as Motion JPEG. `VisualGenOutput.save` refuses an invalid `x264_preset` or `x264_crf` on a save that encodes a video (MP4 or AVI), and applies valid values only to the MP4 files that it writes. Image and tensor saves ignore them. An invalid `TRTLLM_VIDEO_ENCODING_X264_PRESET` stops `trtllm-serve` before the model loads. Slower presets can increase the encode time. Lower CRF values can increase the file size. On a server that clients can reach directly, limit these fields at your gateway.

### VisualGen work records

The server writes each work record at INFO level as a tag followed by a JSON object on one line.
Each object includes the integer `schema_version`. Version 1 uses the fields below. Readers should ignore additional fields.
The records omit prompts and model paths.
The server writes non-finite numbers as the JSON strings `"Infinity"`, `"-Infinity"` and `"NaN"` to distinguish them from `null`.

| Tag | When the server writes the record | Fields |
| --- | --- | --- |
| `visual_gen_args` | Once at startup, after the server resolves its settings and removes free-form text from the record | Every `VisualGenArgs` field except `model`, `revision` and `runtime_lora_config`, plus `runtime_lora_enabled` |
| `visual_gen_engine` | On rank 0 when the pipeline is ready | `pipeline`, `world_size`, `ulysses_size`, `tp_size`, `cfg_size`, `dit_dtypes`, `attention_backend`, `quant_algo`, `quant_algos`, `quant_attention`, `sparse_attention`, `step_cache`, `lora`, `cpu_offload`, `torch_compile`, `cuda_graphs` |
| `visual_gen_request` | After the server submits a `/v1/videos` or `/v1/videos/sync` request to the engine | `job_id`, `request_id` |
| `visual_gen_denoise` | On rank 0 after a pipeline call, including failures, once per request in the batch. `StreamingVisualGen` requests write none | `request_id`, `seed`, `width`, `height`, `num_frames`, `fps`, `from_output`, `num_inference_steps`, `completed`, `total`, `loops` |

Use `request_id` to match a job to its denoise record. A `request_id` is unique only within one VisualGen engine lifetime, so join records within one server's log, between two `visual_gen_args` startup records. This example links job `video_abc` to request 7.

```text
visual_gen_request: {"job_id": "video_abc", "request_id": 7, "schema_version": 1}
```

The attention fields of `visual_gen_engine` give the pipeline's attention settings. Some layers, such as cross-attention layers, can run on another backend or without sparse attention.
When `from_output` is true, the dimensions, frame count and frame rate describe the output.
If the output carries no frame rate, `fps` is the requested value, which the server also uses to save the video.
Otherwise, the record uses the request values after the server applies defaults.
`num_inference_steps` is the requested step count. `completed` and `total` count completed and scheduled steps across all denoise loops.
`total` is `null` if a loop with an unknown step count stops early.
If the server cannot write a `visual_gen_engine` or `visual_gen_denoise` record, it logs a warning and continues the load or the request.

### Reference Inputs

Qwen-Image-Layered supports BF16 image-conditioned layer decomposition through
`trtllm-serve` image-edit routing. It returns one RGBA image per generated layer;
set `extra_params.save_layers_to_grid` to `true` to pack layers into one saveable
image grid. FP8 block-scale quantization and Cache-DiT are supported; NVFP4,
TeaCache, the attention-parallel backends (CFG, Ulysses, Attention2D, ring), VSA,
and Tensor Parallelism are not enabled for this pipeline yet.

Conditioning references are supplied through the typed fields `image_reference`, `video_reference`, and `audio_reference`. Each field takes a single reference or a list. A reference is `MediaRef(content=..., format=...)`, and `format` is required.

| `format` | Content | Notes |
|---|---|---|
| `path` | A local file readable by the coordinator process | Bare path or `file://` URI. Over HTTP, only a regular file under `TRTLLM_MEDIA_ALLOWED_INPUT_DIR`, of at most 200 MiB, and at most 512 MiB across the `path` references of one request; send a larger file as a multipart upload. |
| `url` | An `http(s)` URL | Fetched on the coordinator through the SSRF-guarded loader. |
| `base64` | Base64 text | A `data:` URI is also accepted. |
| `bytes` | Raw `bytes` | Python API only. |

Every pipeline declares the reference slots and roles it accepts through `ref_slot_specs`, and a request is validated against that declaration before generation begins. References are resolved to raw bytes on the coordinator, so a worker never needs a filesystem shared with the client.

Most models take a single reference whose role is unambiguous:

```python
from tensorrt_llm import VisualGen
from tensorrt_llm.visual_gen import MediaRef

vg = VisualGen(model="Wan-AI/Wan2.2-TI2V-5B-Diffusers")
params = vg.default_params
params.image_reference = MediaRef(content="start.png", format="path")
output = vg.generate(inputs="the scene comes alive with gentle motion", params=params)
```

Models that accept the same modality in more than one role need `role`. Wan 2.1 I2V takes a first frame and an optional last frame:

```python
from tensorrt_llm import VisualGen
from tensorrt_llm.visual_gen import MediaRef

vg = VisualGen(model="Wan-AI/Wan2.1-I2V-14B-480P-Diffusers")
params = vg.default_params
params.image_reference = [
    MediaRef(content="start.png", format="path", role="first_frame"),
    MediaRef(content="end.png", format="path", role="last_frame"),
]
```

FLUX.2, FLUX 3 and Qwen-Image-Edit accept a list of reference images on `image_reference`.

The same fields carry references over `trtllm-serve`; see [`examples/visual_gen/serve/`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/visual_gen/serve) for request examples.

## FLUX 3 Notes

- FLUX 3 encodes the prompt as given, without prompt upsampling. Write full scene captions, or
  upsample offline with `black-forest-labs/flux-3-image-klein-pup`.
- `pipeline_config.variant: nvfp4` or `fp8r` loads BFL's pre-quantized transformer weights.
  Loading by Hugging Face ID downloads both variants. To download one, fetch
  `modular_model_index.json`, `transformer/config.json`, `text_encoder/*`, `vae/*` and
  `variants/<variant>/*`, then pass the local directory.
- `nvfp4` and `fp8r` checkpoints, and load-time `FP8_PER_CHANNEL_PER_TOKEN`, run fused GEMM
  kernels on SM100/SM103/SM107 (these need `TRTLLM_ENABLE_PDL=1`, the default) and, for `nvfp4`,
  on SM120/SM121 at `tp_size` 1. `TRTLLM_DISABLE_FLUX3_FUSED_KERNELS=1` turns them and the
  fused AdaLN off.
- `TRTLLM_FLUX3_PRIMS_TS_AUTOTUNE=1` autotunes the fused `fp8r` GEMMs during warmup and caches the
  tactics in `TRTLLM_FLUX3_PRIMS_TS_CACHE_DIR` (default `~/.cache/tensorrt_llm/flux3_prims_ts`),
  which every rank must be able to read.
- SOL-Attn is recommended with `tau: 1.0` and `disabled_until_timestep: 0.96`. It requires
  `parallel_config.ulysses_size: 1`.
- For VC-Attention, set `algorithm: vc_attention` with `repair_budget: 0.005` to run faster
  than the default tile means at unchanged quality; see [VC-Attention](../features/visualgen-quantized-attention.md#vc-attention-in-the-trtllm-backend).
  The tile means require `parallel_config.ulysses_size: 1`.
- The checkpoints ship only `modular_model_index.json`, so `trtllm-serve` needs
  `--visual_gen_args` or `--enable_visual_gen`.
- 16-bit grayscale PNG references without alpha are rejected; rescale them to 8 bits first.
- Each request takes one prompt and returns one image (`n` / `num_images_per_prompt` must be 1),
  and requests are not dynamically batched.
- Under Ulysses, `ulysses_size` must divide the output and total reference token counts (one
  token per 16x16 pixels, after reference resizing).

## Optimizations

### Quantization

VisualGen supports both **dynamic quantization** (on-the-fly at weight-loading time from BF16 checkpoints) and **static quantization** (loading pre-quantized checkpoints with embedded scales). Both modes use the [ModelOpt](https://github.com/NVIDIA/TensorRT-Model-Optimizer) `quantization_config` format.

Configure via `VisualGenArgs.quant_config` (YAML or programmatic):

```yaml
quant_config:
  quant_algo: FP8        # or FP8_BLOCK_SCALES, NVFP4
  dynamic: true
```

```python
from tensorrt_llm import VisualGenArgs
args = VisualGenArgs(model="/path/to/model", quant_config={"quant_algo": "FP8", "dynamic": True})
```

Omit `quant_config` for BF16/FP16 baseline.

#### Layer and step exclusions

Use `ignore` to keep selected Linear layers, including attention projections,
in BF16/FP16 at every step:

```yaml
quant_config:
  quant_algo: FP8_BLOCK_SCALES
  dynamic: true
  ignore: ["transformer_blocks.0.*", "transformer_blocks.2.*", "transformer_blocks.4.*"]
```

Or use `ignore_steps` to run all Linear layers without quantization at selected steps:

```yaml
quant_config:
  quant_algo: NVFP4
  dynamic: true
  ignore_steps: [0, 1]
```

Nonempty layer and step exclusion lists cannot be combined. Step 0 is the first
denoising step. In two-stage generation, numbering continues across stages:
with 8 steps in Stage 1, `ignore_steps: [9]` selects Stage 2's second step.
Each new generation starts at 0; indices outside the actual total step count
raise an error.

Step exclusions require a BF16/FP16 checkpoint and load-time quantization (`dynamic: true`).
Pre-quantized checkpoints are not supported. Step exclusions cannot be combined
with diffusion caching or runtime LoRA fusion.
With Python `LinearQuantConfig`, a nonempty `ignore_steps` list enables load-time
quantization automatically; without it, typed configurations retain static loading.
They retain both BF16 and quantized Linear weights: roughly 1.5 times the BF16
weight storage for FP8, or 1.3 times for NVFP4 including scales, before auxiliary
buffers and loading peaks. These ratios describe weights, not total pipeline memory.
LoRA-modified stages also retain their own changed weights.
LTX-2 refinement follows its native LoRA precision policy: NVFP4 LoRA targets
can use merged BF16 weights.

Attention kernels use the same numbering with their own `ignore_steps` list;
see [attention layer and step exclusions](../features/visualgen-quantized-attention.md#layer-and-step-exclusions).

#### Wan VAE NVFP4

The VAE can represent a substantial fraction of end-to-end latency in distilled
video-generation pipelines with few denoising steps. Blackwell Tensor Cores offer
up to four times the peak NVFP4 compute throughput of BF16, making VAE Conv3d
operators an important optimization target. FP4 VAE replaces eligible native VAE
Conv3d operators with NVFP4 weight-and-activation kernels while retaining BF16
outputs.

Linear-layer, attention, and VAE quantization are selected independently. Use
`quant_config` for transformer linear layers,
`attention_config.quant_attention_config` for attention, and
`vae_config.quant_conv_config` for VAE convolutions.
NVFP4 VAE execution currently supports native Wan-family VAEs on SM100 and
SM103 GPUs. Unsupported pipelines and algorithms fail before
pipeline construction. On an unsupported device, an explicit NVFP4 request
fails; checkpoint-driven NVFP4 instead uses dequantized BF16 operators.

By default, `vae_config.quant_conv_config` is unset (`None`) and VAE
convolutions follow the checkpoint metadata. A high-precision checkpoint
remains high precision. A packed NVFP4 checkpoint selects NVFP4 execution
automatically and reuses any valid calibrated activation scales; layers without
one derive it dynamically.

To quantize eligible Wan Conv3d layers from a high-precision checkpoint and
derive activation scales dynamically, use the shorthand configuration:

```yaml
vae_config:
  quant_conv_config:
    quant_algo: NVFP4
    dynamic: true
```

The `quant_conv_config.dynamic` shorthand sets both weight and activation
modes. Configure them independently when their sources differ. For example,
packed NVFP4 weights with rank-local dynamic activation scales use:

```yaml
vae_config:
  quant_conv_config:
    quant_algo: NVFP4
    config_groups:
      default:
        weights:
          dynamic: false
        input_activations:
          dynamic: true
```

`weights.dynamic: true` requires high-precision checkpoint weights, while
`false` requires packed NVFP4 weights. `input_activations.dynamic: false`
requires a valid calibrated checkpoint scale for every selected convolution;
`true` derives rank-local activation scales at runtime. Do not specify both the
top-level shorthand and `config_groups`.

The optional `ignore` list excludes matching VAE modules. With a
high-precision checkpoint, excluded convolutions remain in BF16. With a packed
NVFP4 checkpoint, their weights can only be dequantized back to BF16; the
original high-precision weights cannot be recovered.

See the [Model Optimizer diffusion example](https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/diffusers#wan-22-vae-nvfp4-conv3d-implicit-gemm)
for a Wan 2.2 VAE NVFP4 calibration and checkpoint-generation recipe.

### Runtime LoRA

VisualGen can preload a local LoRA adapter at startup and fuse its deltas into transformer weights before warmup, CUDA graph capture, and cache acceleration setup. Configure this through `VisualGenArgs.runtime_lora_config` in Python or YAML:

```yaml
runtime_lora_config:
  path: /path/to/adapter-or-safetensors
  target_components:
    - transformer
```

```python
from tensorrt_llm import VisualGenArgs
from tensorrt_llm.visual_gen import RuntimeLoRAConfig

args = VisualGenArgs(
    model="/path/to/model",
    runtime_lora_config=RuntimeLoRAConfig(
        path="/path/to/adapter-or-safetensors",
        target_components=["transformer"],
    ),
)
```

The loader accepts safetensors adapters that use Comfy/Kohya-style `lora_down` / `lora_up` keys or PEFT-style `lora_A` / `lora_B` keys. It applies `.alpha` tensors when present, and reads `lora_alpha` from a colocated `adapter_config.json` for PEFT adapters. `scale` multiplies the resulting alpha/rank factor.

By default, `strict=True` raises when adapter tensors cannot be matched, have unsupported shapes, or partially apply to the selected transformer component. Set `target_components` explicitly for pipelines with multiple transformer components. Runtime LoRA cannot target a transformer component with weight quantization enabled, and startup fusion does not support per-request adapter switching.

### Static FP8 Block Fusions (Wan)

For Wan 2.1 and Wan 2.2 text-to-video checkpoints with static per-tensor FP8 linear layers, `pipeline_config: {enable_fp8_block_fusions: true}` fuses each transformer block's epilogues: the projection biases and the FFN GELU run in cuBLASLt GEMM epilogues (GELU with FP8 output), and the gated residual, LayerNorm/AdaLN and FP8 quantization between projections run in one row kernel. With the FP8 Q/K/V producer on SM107, attention also writes FP8 output for `to_out`. The key defaults to `false` and takes `true` or `false` only.

The key belongs to `WanPipeline` (Wan 2.1 / 2.2 T2V and Wan 2.2 TI2V-5B). The image-to-video and FastWan pipelines do not register it and reject it at load as an unknown `pipeline_config` key.

The fusions apply only when every site supports them: static per-tensor FP8 on the cuBLAS path, a hidden size that is a multiple of 1024 up to 8192, and no tensor parallelism, VSA, per-token timestep embeddings (TI2V-5B) or async Ulysses. Blocks that do not qualify run unfused, and a warning lists the reasons with their block counts.

Accuracy was validated end to end on Rubin (SM107) with the Wan 2.2 T2V A14B static FP8 checkpoint and the per-tensor FP8 attention recipe on the `TRTLLM` backend. The fusions also run on other GPUs with FP8 GEMMs and with BF16 attention; there they are covered by unit tests against the unfused block only.

```yaml
pipeline_config:
  enable_fp8_block_fusions: true
```

### Quantized Attention

In addition to linear-layer quantization, VisualGen exposes multiple backend-specific **quantized-attention** recipes that operate inside the attention kernel. They are configured through `AttentionConfig.quant_attention_config` and can be enabled independently with any linear layer configuration.  See [VisualGen Quantized Attention](../features/visualgen-quantized-attention.md) for the full recipe table, the V scale-granularity trade-off, and the block-scaled MXFP8 / NVFP4 recipes.

### CUDA Graphs

VisualGen CUDA graphs capture transformer forward calls during denoising and replay them for later steps with compatible inputs. See [VisualGen CUDA Graphs](../features/visualgen-cuda-graph.md) for capture scope, graph keys, and sparse-attention phase behavior.

### Step Caching

All caching backends are configured through `VisualGenArgs.cache_config`. The backend is selected by the `cache_backend` discriminator field.

FastWan 2.2 is a 3-step distilled model; step caching is not applicable.

#### TeaCache

TeaCache caches transformer outputs when timestep embeddings change slowly between denoising steps, skipping redundant computation. Enable via `VisualGenArgs.cache_config` (YAML or programmatic):

```yaml
cache_config:
  cache_backend: teacache
  teacache_thresh: 0.2
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `teacache_thresh` | float | `0.2` | Accumulated timestep-embedding distance threshold. A step is skipped when the accumulated polynomial-rescaled L1 change stays below this value; higher values cache more aggressively (more speedup, possible quality loss). The example configs use `0.6` for FLUX.1 and `0.2` for all other supported models. |
| `use_ret_steps` | bool | `false` | Enable retention-step caching variant. |
| `coefficients` | list[float] | per-model | Polynomial coefficients used by the TeaCache decision function. When not supplied, filled automatically at load time if a built-in coefficient table matches the checkpoint; otherwise, set explicitly. |

Wan 2.2 and LTX-2 have no built-in TeaCache coefficient tables. Set
`cache_config.coefficients` explicitly for LTX-2 and Wan 2.2 TI2V-5B. Wan 2.2
A14B models require both `cache_config.coefficients` for the high-noise
transformer and `cache_config.coefficients_2` for the low-noise transformer.

#### Cache-DiT

Cache-DiT uses residual-difference gating (`DBCache`) to adaptively skip transformer blocks, with optional TaylorSeer polynomial prediction and step-computation mask (`SCM`).

Enable via `VisualGenArgs.cache_config`:

```yaml
cache_config:
  cache_backend: cache_dit
```

```python
from tensorrt_llm import VisualGenArgs
from tensorrt_llm.visual_gen import CacheDiTConfig

args = VisualGenArgs(
    model="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    cache_config=CacheDiTConfig(
        residual_diff_threshold=0.20,
        max_continuous_cached_steps=4,
    ),
)
```

**Commonly used parameters:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `Fn_compute_blocks` | int | `1` | Number of leading transformer blocks that are always fully computed at every denoising step (Fn in the Cache-DiT paper). |
| `Bn_compute_blocks` | int | `0` | Number of trailing transformer blocks used for prediction refinement (Bn). |
| `max_warmup_steps` | int | `4` | Initial denoising steps that always run a full forward pass; caching is disabled for this many steps at the start. |
| `max_cached_steps` | int | `-1` | Total cap on cached (skipped) steps across the run; `-1` means unlimited. |
| `max_continuous_cached_steps` | int | `3` | Maximum consecutive cached steps before a forced full-compute step is inserted. `-1` means unlimited. |
| `residual_diff_threshold` | float | `0.24` | L1-distance threshold for DBCache residual gating. Increase to cache more aggressively (higher speedup, potential quality loss); decrease for more conservative caching. |
| `enable_taylorseer` | bool | `false` | Enable TaylorSeer calibration. Uses Taylor series expansion to approximate hidden states at cached steps, improving output quality over plain residual reuse. |
| `taylorseer_order` | int | `1` | Polynomial order for TaylorSeer (1–4). Only used when `enable_taylorseer=true`. |
| `scm_steps_mask_policy` | str \| None | `None` | Named step-computation mask policy from the `cache_dit` library (`"slow"`, `"medium"`, `"fast"`, `"ultra"`). |
| `scm_steps_policy` | `"dynamic"` \| `"static"` | `"dynamic"` | Execution policy for the SCM mask; only active when `scm_steps_mask_policy` is set. |
| `force_refresh_step_hint` | int \| None | `None` | Step index at which a forced full-compute pass is injected (useful for scheduled quality checkpoints). |
| `force_refresh_step_policy` | `"once"` \| `"repeat"` | `"once"` | Whether `force_refresh_step_hint` fires only on the first call (`"once"`) or at that interval repeatedly (`"repeat"`). |

**Wan 2.2 dual-transformer note:** Wan 2.2 uses two expert transformers (high-noise and low-noise stacks). All `CacheDiTConfig` parameters apply to both stacks, except `max_warmup_steps` and `max_cached_steps`: the low-noise stack always uses fixed internal caps (`max_warmup_steps=2`, `max_cached_steps=20`) regardless of user config.

#### SeaCache

[SeaCache](https://arxiv.org/abs/2602.18993) decides per denoising step whether the generator transformer stack must run. It compares spectrally filtered input latents between steps: the filter keeps the content expected to survive denoising at the current noise level. While the accumulated relative change stays below `threshold`, the stack is skipped and its output residual is predicted by linear extrapolation from the last two computed steps (or reused from the only computed step so far). The first `max_warmup_steps` steps (at least one) and the last step are always computed.

```yaml
cache_config:
  cache_backend: seacache
  threshold: 0.25
  max_warmup_steps: 12
  max_continuous_cached_steps: 2
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `threshold` | float | `0.25` | Accumulated relative-L1 change of the filtered latents below which a step reuses the cache; larger values skip more steps (more speedup, possible quality loss). |
| `max_warmup_steps` | int | `12` | Leading denoising steps that always run the full stack; the first step always does. Skipping early, high-noise steps can change the scene's composition. |
| `max_continuous_cached_steps` | int | `2` | Maximum number of consecutive cached steps before a full step is forced; `-1` removes the limit and `0` disables caching. |

For Cosmos3, SeaCache supports single-view base checkpoints on a single GPU (not the multi-camera Cosmos3-Nano-Transfer-Auto). Loading fails with an error when it is combined with multi-GPU parallelism, CUDA graphs, CPU offloading, a checkpoint's per-step precision policy, or a distilled few-step checkpoint. Text-to-image (single-frame) requests and requests with audio, action or transfer controls run uncached.

MiniMax-H3 supports SeaCache for text-to-video with audio on one GPU. It requires resident weights and fixed Linear precision. VC-Attention V grouping (`repair_budget: 0`) is incompatible with caching. Requests with keyframes, references, or sparse attention bypass the cache. The shared defaults can skip too many steps for MiniMax-H3 and affect both video and audio quality. A lower threshold and a limit of one consecutive cached step reduce this risk.

### Sparse Attention

Attention dominates a denoising step at high resolution or long video length. VisualGen ships three sparse attention algorithms, all configured through `attention_config.sparse_attention_config` and all served by the `TRTLLM` and `CUTEDSL` attention backends:

- **Skip Softmax Attention** (`algorithm: skip_softmax`) skips negligible softmax blocks inside the FlashAttention-style kernel. It is plug-and-play for existing checkpoints; a ModelOpt-calibrated checkpoint can additionally map a `target_sparsity` to the kernel threshold.
- **SOL Attention** (`algorithm: sol_attn`) routes attention blocks at runtime: blocks whose scores stand out are computed exactly and the rest are folded in from compact K/V proxies. It needs no dedicated checkpoint and applies to bfloat16 self-attention with `head_dim=128` on SM100/SM103 GPUs.
- **Video Sparse Attention (VSA)** (`algorithm: vsa`) combines a coarse mean-pooled branch with a top-K block-sparse fine branch and requires a VSA-fine-tuned checkpoint such as [`FastVideo/Wan2.1-VSA-T2V-14B-720P-Diffusers`](https://huggingface.co/FastVideo/Wan2.1-VSA-T2V-14B-720P-Diffusers).

Skip Softmax and SOL share the `disabled_until_timestep` schedule that keeps the high-noise prefix dense, and every algorithm participates in the CUDA Graph key so dense and sparse phases never share a graph. Configuration, requirements and Python/YAML examples for each algorithm are in [VisualGen Sparse Attention](../features/visualgen-sparse-attention.md).

### CPU Offloading

CPU offloading stages move selected Wan, Cosmos3 T2V, and MiniMax-H3 pipeline components between CPU and GPU to reduce peak GPU memory usage; enable it with `cpu_offload_config.enable: true`.

### Multi-GPU Parallelism

Configured under `VisualGenArgs.parallel_config`. Modes can be combined:

- **CFG Parallelism** (`cfg_size: 2`): Splits positive/negative guidance prompts across GPUs. FLUX.1 and FLUX.2 use embedded guidance without a separate negative prompt path; CFG parallelism is not applicable to them, to the distilled FLUX 3 Klein or to the distilled FastWan 2.2 model. FLUX 3 Klein Base uses it when `guidance_scale` is not 1.
- **Ulysses Parallelism** (`ulysses_size: N`): Splits the sequence dimension across GPUs for longer sequences.
    - **Head grouping** (`ulysses_head_plan`): Setting a non-null plan requires `ulysses_size > 1`. With `async_ulysses: false`, the default `null` keeps the model's sync Ulysses path (NCCL, or MiniMax-H3 peer-write where eligible). Set `auto` to select copy-engine head groups from the input shape and GPU SM count, with fallback to the NCCL all-to-all when copy engines are ineligible. `whole`, `per_head`, and an explicit split request copy engines on supported attention paths and report an error if an eligible copy-engine call cannot run. With seven local heads, `whole` runs one group of seven, `per_head` runs seven groups of one, and `"2,3,2"` runs groups of two, three, and two. Explicit widths must cover all local heads and may include one `rest` alongside positive widths, as in `"1,rest"`. These examples describe plan syntax; valid splits also depend on the backend. For BF16 Vanilla attention, each split group must have at least four local heads: narrower groups changed PyTorch SDPA reduction and rounding on measured B300 H3 shapes. `auto` skips those splits and uses the NCCL all-to-all if it selects one whole group; an explicit narrow split fails when the layer is built. `whole` remains available with fewer than four local heads. Supported dense attention paths on single-node SM100/SM103 groups use copy engines in eager execution. V1 paths also support VisualGen-managed CUDA graphs after warmup; MiniMax-H3 V2 currently rejects full-generation CUDA graphs. With the default `torch_compile_config.enable_fullgraph: false`, the exchange runs outside the compiled graph while the surrounding block stays compiled. Full-graph compilation (`enable_fullgraph: true`) and Ulysses groups smaller than the distributed world make copy engines ineligible. `auto` falls back to the NCCL all-to-all with one INFO log when CE is ineligible. On a CE-capable layer, an ineligible call with an explicit plan errors before the exchange. A backend without a copy-engine adapter uses the NCCL all-to-all with one WARNING for an explicit plan.
      With V1 CUDA graphs, warm up enough CE scratch for the largest request you intend to serve: captured pool addresses cannot grow. A later request needing more CE scratch falls back to the NCCL all-to-all for `auto` and errors with an explicit CE plan.
    - **Async Ulysses A2A pipeline** (`async_ulysses: true` in `parallel_config`): Overlaps per-rank V/Q/K projection compute with the cross-rank all-to-all on a dedicated side stream. Requires `ulysses_size > 1`, `ulysses_head_plan: null`, and an NVLink-connected GPU domain (uses PyTorch `_SymmetricMemory` with CUDA IPC for peer pushes; not currently supported across nodes without MNNVL). Currently wired for WAN, LTX-2 and MiniMax-H3 self-attention. MiniMax-H3 async is validated in BF16 only; FP8/NVFP4 combinations remain unvalidated.
    - **MiniMax-H3 peer-write exchange** (sync Ulysses with `ulysses_head_plan: null`, selected by rule; `pipeline_config: {ulysses_peer_write: false}` keeps the all-to-all for every layer): an `FA4` layer whose Ulysses group is the whole world of 2, 4 or 8 ranks, all on GPUs of one architecture (SM100, SM103 or SM107), placed either on one node or on several nodes of one multi-node NVLink domain in which every rank can export and import fabric memory, writes Q/K/V and the attention output straight into its peers' receive buffers instead of running the all-to-all. Every other layer, group or call keeps the all-to-all. Across nodes, the receive buffers are reserved once at load for a fixed packed-row budget, set by the maximum output canvas and duration with room for keyframes and context, and do not grow; a longer sequence keeps the all-to-all. A rank that cannot export or import fabric memory is found before the memory is shared, and every rank then keeps the all-to-all. A driver error on one rank inside the sharing itself, while exporting or mapping memory, cannot be agreed: the other ranks wait until the process group's timeout (`init_process_group`; 10 minutes by default for NCCL) and the worker processes have to be restarted. A rank that fails alone during an exchange also requires a restart. A deployment that cannot accept these failure modes sets `pipeline_config: {ulysses_peer_write: false}`. The key belongs to the MiniMax-H3 pipelines, defaults to `true` and takes `true` or `false` only; other models reject it at load as an unknown `pipeline_config` key.

      With the MiniMax-H3 BF16 configuration, the cross-host receive buffers reserve about 3.12 GiB per rank at Ulysses size 2, 1.56 GiB at size 4, and 0.78 GiB at size 8.

- **Parallel VAE** (`parallel_vae_size: N`): Parallelizes the final VAE decode (constraint: `parallel_vae_size ≤ world_size`). WAN/Cosmos3 shard along a spatial axis; LTX-2, LTX-2.3, and MiniMax-H3 distribute independent tiles.
- **Context Parallel (CP)** — Partitions the sequence into shards so that each rank computes partial attention. Requires an LSE-capable attention backend (`FA4`, `CUTEDSL` without DeCo-Attention, `CUDNN` or `FLASHINFER`); with the `TRTLLM` per-tensor FP8 recipe on SM107, CP layers run on `CUDNN` FP8. CP can be composed with Ulysses, giving a total sequence-parallel (SP) degree = `cp_size · ulysses_size`. The CP degree depends on the implementation below:
    - **Attention2D** (`attn2d_size: [N, M]`): Shards the sequence axis across an `N × M` device mesh (CP degree = `N · M`; total SP degree = `N · M · ulysses_size`).
    - **Ring Attention** (`ring_size: N`): Shards the sequence axis across a 1D ring of `N` ranks, streaming K/V blocks (CP degree = `N`; total SP degree = `N · ulysses_size`; mutually exclusive with Attention2D).
- **Tensor Parallelism** (`tp_size: N`): Splits attention heads and transformer MLPs across GPUs for faster compute and reduced memory usage.
    - **Token-sharded TP** (`tp_layout: token_sharded` in `parallel_config`, prototype): Keeps the residual stream sharded by tokens across the TP group, so each all-reduce becomes a reduce-scatter plus an all-gather and the norms, modulation and quantization between projections run on `1/tp_size` of the tokens. Requires `tp_size > 1`; composes with CFG parallelism, not with Ulysses, Ring Attention, Attention2D or VSA. Supported for Wan 2.1 and Wan 2.2. Static (calibrated) NVFP4 checkpoints all-gather the activations between projections as NVFP4 and `FP8_BLOCK_SCALES` checkpoints on SM100-family GPUs (the DeepGEMM path) as FP8 with per-token block scales; other models all-gather BF16.
- **Text encoder tensor parallelism** (`text_encoder_tp_size: N`): MiniMax-H3
  only. Shards the Qwen3-VL text encoder over the first N ranks for text-only
  prompt encoding, then broadcasts prompt embeddings to the remaining VisualGen
  ranks. This does not enable DiT tensor parallelism for MiniMax-H3.

For multi-node execution, VisualGen relies on the external launcher to terminate
the remaining ranks when any rank exits. `torchrun` provides this behavior. With
SLURM, launch the VisualGen rank group with `srun --kill-on-bad-exit=1`; without
this option, surviving ranks can continue running and retain GPU memory after a
peer or the coordinator exits.

## Experimental Features

### Sleep/Wake for VisualGen Models (currently supported for MiniMax H3)

Sleep/wake lets a worker switch between large checkpoints on one GPU without
keeping every model's weights on the device or repeatedly loading checkpoints
from disk. An idle MiniMax-H3 pipeline backs its persistent GPU allocations in
host RAM and releases their GPU memory. Wake restores them at their original
addresses without reloading or requantizing the checkpoint.

This feature is disabled by default and available only through the internal,
single-GPU H3 pipeline. Support for other VisualGen models may be added in the
future. It is not exposed through public `VisualGen`, HTTP, or Dynamo controls.
Enable it explicitly during loading:

```python
pipeline = PipelineLoader(args).load(sleep_restore_mode="PINNED")
pipeline.sleep()
pipeline.wake_up()
```

`CPU` uses pageable host backing; `PINNED` uses pinned host backing. Host backups
remain allocated after wake by default and are reused on later sleeps. Budget host RAM for
each instance's captured allocation pool, which can include cached loading and
quantization buffers in addition to weights. This is process-local offload:
the process, CUDA context, host memory, and node must remain alive.

Set `sleep_release_host_backup=True` alongside `sleep_restore_mode` when loading
to free the instance's host backups before wake returns. This synchronous cleanup
can increase wake latency, and each subsequent sleep must allocate fresh backups.
Host RAM must still hold the full backup while asleep. The default is `False`.

Sleep rejects new generation and waits for the active call to finish before
releasing memory. Sleep/wake transitions are serialized per instance; overlapping
generation calls are rejected rather than queued. A failed transition prevents
further generation and requires restarting the worker. Callers manage external
request queues and must not access model tensors directly during transitions.
Warmup and inference allocations are outside the captured pool; live outputs and
the CUDA context remain on the GPU, so sleep does not reduce GPU usage to zero.

Sleep/wake requires `world_size=1`. H3 sleep cannot be combined with CUDA graphs,
CPU stage offloading, cache acceleration, or runtime LoRA. Other pipelines retain
their ordinary loading behavior and reject explicit sleep requests unless they
implement the internal loading hook and generation coordination.

Validation covers lifecycle and allocator regressions, unchanged default loading
for tiny Wan/FLUX checkpoints, and checkpoint-backed H3 restoration of video,
audio, and parameter addresses. Full-model sleep coverage is FP8 text-to-video/audio
with pinned backing; keyframe-conditioned, Ref2VA, and non-FP8 sleep configurations remain
unvalidated. The checkpoint-backed regression is
`tests/integration/defs/visual_gen/modeling_v2/minimax_h3/h3_pipeline/test_minimax_h3_sleep.py`.

## Developer Guide

### Architecture Overview

The VisualGen module lives under `tensorrt_llm._torch.visual_gen`. At a high level, the inference flow is:

1. **Config** — User-facing `VisualGenArgs` (CLI / YAML) is merged with checkpoint metadata into `DiffusionModelConfig`.
2. **Pipeline creation & loading** — `AutoPipeline` detects the model type from `model_index.json`, instantiates the matching `BasePipeline` subclass, and loads weights (with optional dynamic quantization) and standard components (VAE, text encoder, tokenizer, scheduler).
3. **Execution** — `DiffusionExecutor` coordinates multi-GPU inference via worker processes communicating over ZeroMQ IPC.

Key components:

| Component | Location | Role |
|---|---|---|
| `VisualGen` | `tensorrt_llm/visual_gen/__init__.py` | High-level API: manages workers, `generate()` / `generate_async()` |
| `DiffusionExecutor` | `visual_gen/executor.py` | Worker process: loads pipeline, processes requests via ZeroMQ |
| `BasePipeline` | `visual_gen/pipeline.py` | Base class: denoising loop, CFG handling, step caching (TeaCache / Cache-DiT / SeaCache), CUDA graph |
| `AutoPipeline` | `visual_gen/pipeline_registry.py` | Factory: auto-detects model type, selects pipeline class |
| `PipelineLoader` | `visual_gen/pipeline_loader.py` | Resolves checkpoint, loads config/weights, creates pipeline |
| Step cache controllers and accelerators | `visual_gen/cache/` | Runtime caching for TeaCache, Cache-DiT, and SeaCache |
| `WeightLoader` | `visual_gen/checkpoints/` | Loads transformer weights from safetensors/bin |

VisualGen is a parallel inference subsystem within TensorRT-LLM. It shares low-level primitives (`Mapping`, `QuantConfig`, `Linear`, `RMSNorm`, `ZeroMqQueue`, `TrtllmAttention`) but has its own executor, scheduler (diffusers-based), request types, and pipeline architecture separate from the LLM autoregressive decode path.

### Implementing a New Diffusion Model

Adding a new model (e.g., a hypothetical "MyDiT") requires four steps. The framework handles weight loading, parallelism, quantization, and serving automatically once the pipeline is registered.

#### 1. Create the Transformer Module

Create the DiT backbone in `tensorrt_llm/_torch/visual_gen/models/mydit/transformer_mydit.py`. It should be an `nn.Module` that:

- Uses existing modules (e.g., `Attention` with configurable attention backend, `Linear` for builtin linear ops) wherever possible.
- Implements `load_weights(weights: Dict[str, torch.Tensor])` to map checkpoint weight names to module parameters.

#### 2. Create the Pipeline Class

Create a pipeline class extending `BasePipeline` in `tensorrt_llm/_torch/visual_gen/models/mydit/`. Override methods for transformer initialization, component loading, and inference. `BasePipeline` provides the denoising loop, CFG handling, and TeaCache integration — your pipeline only needs to implement model-specific logic. See `WanPipeline` for a reference implementation.

#### 3. Register the Pipeline

Use the `@register_pipeline("MyDiTPipeline")` decorator on your pipeline class to register it in the global `PIPELINE_REGISTRY`. Make sure to export it from `models/__init__.py`.

#### 4. Update AutoPipeline Detection

In `pipeline_registry.py`, add detection logic for your model's `_class_name` in `model_index.json`.

After these steps, the framework automatically handles:

- Weight loading with optional dynamic quantization via `PipelineLoader`
- Multi-GPU execution via `DiffusionExecutor`
- Cache acceleration (if you call `self._setup_cache_acceleration(self.transformer, coefficients=...)` in `post_load_weights()`; supports both TeaCache and Cache-DiT via `VisualGenArgs.cache_config`)
- Serving via `trtllm-serve` with the full endpoint set
