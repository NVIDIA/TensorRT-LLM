# MiniMax-H3 on Rubin: optimized configs and results

NVIDIA VR200 (Rubin, SM 107), one node of 4 GPUs. TensorRT-LLM VisualGen. Two recipes: NVFP4 mixed and FP8 mixed. All configurations (shipping BF16, NVFP4 mixed, and FP8 mixed) were measured out of the box at 50 sampler steps in the `feat/minimax-h3-rubin` release container (`1.4.0a0.dev202611260037`) on both VR200 (SM 107) and Blackwell GB300 (SM 103).

## TL;DR

Two recipes serve MiniMax-H3 text-to-video-with-audio on Rubin. The NVFP4 mixed recipe has the lowest measured latency: speedup ratio `S = 2.36×` on one GPU and `2.13×` on four over shipping BF16 at 50 sampler steps (the upstream default). It keeps the 30 Linear groups with the largest output error in BF16 and runs the other 248 block Linears in NVFP4. The FP8 mixed recipe is the quality-first one: checkpoint `nvidia/MiniMax-H3-FP8`, static per-tensor FP8 with eight blocks keeping their main Linears in BF16. It reads `S = 2.11×` on one GPU and `2.04×` on four, with lower median LPIPS against BF16 in both cells (`0.361 / 0.374` against `0.510 / 0.525` for NVFP4 mixed). Quality at 50 steps is measured by LPIPS against BF16 (section 4.4). `S = T_base / T_new`; time reduction `Δ % = (1 − T_new / T_base) × 100`. The FP8 mixed recipe runs a static FP8 scenario on both topologies: the SM 107 one on one GPU and the packed FP8 Ulysses one on four.

| Configuration | What it is | 1 GPU: wall s (S, Δ %) | 4 GPUs: wall s (S, Δ %) | LPIPS median vs BF16 at 50 steps (1 GPU / 4 GPUs) |
| --- | --- | ---: | ---: | ---: |
| **NVFP4 mixed recipe** | static NVFP4 checkpoint (`nvidia/MiniMax-H3-NVFP4`) with block scales on 248 block Linears, 30 Linear groups kept in BF16, SM 107 dense FP8 attention (`trtllm-gen-fp16sm` selected via `backend: CUDNN` + FP8 Q/K/V), fused step kernels, FP8 tiled VAE decoder | 28.06 (2.36×, 57.7 %) | 8.83 (2.13×, 53.0 %) | 0.510 / 0.525 |
| **FP8 mixed recipe** | static per-tensor FP8 checkpoint `nvidia/MiniMax-H3-FP8`, with eight blocks keeping their main Linears in BF16. One GPU: SM 107 static FP8 scenario (`trtllm-gen-fp16sm`, fused kernels, FP8 tiled VAE decoder). Four GPUs: four-GPU static FP8 scenario (synchronous Ulysses 4 with packed FP8 exchange; `trtllm-gen-fp16sm` on SM 107 and dense cuDNN FP8 on SM 103) | 31.41 (2.11×, 52.6 %) | 9.21 (2.04×, 50.9 %) | 0.361 / 0.374 |
| **Shipping BF16 (baseline)** | BF16 weights, CuTeDSL attention on one GPU and FlashAttention-4 one CTA (`FA_DISABLE_2CTA=1` measured reference) on four, `torch.compile` on, CUDA graphs off | 66.29 (1.00×, 0 %) | 18.80 (1.00×, 0 %) | reference |

- **Workload and topology**: the 38k shape (768 × 1344, 124 frames, 5.2 s, 50 sampler steps, 38,169 tokens) on one node with 4 GPUs, defined in sections 2 and 3. The one-GPU numbers are the communication-free control. Timing uses one request (the shipped request JSON, seed 42); quality uses twelve prompts.
- **One branch carries both recipes**: `feat/minimax-h3-rubin` of `NVIDIA/TensorRT-LLM`. The release container built from that branch (`nvcr.io/nvidia/tensorrt-llm/release:feat-minimax-h3-rubin-1.4.0a0.dev202611260037`) carries the wheel, cuDNN, and the deployment files, so deployment needs no build. It uses the standard serving path: `trtllm-serve` with a YAML, a request JSON, and the benchmark client that ships with TensorRT-LLM (section 0).
- **Branch state**: the scenarios are on the side branch and not merged to `main` yet; section 5.5 lists what is mirrored from pull requests and what exists only on the branch.
- **Blackwell reference**: GB300 (4 × GB300 per node), measured in the same release container with the same request and checkpoints. On one GPU and on four-GPU NVFP4, GB300 runs the family pipeline (the SM 107 scenarios require SM 107); on four-GPU FP8, GB300 runs the four-GPU static FP8 scenario (`minimax-h3-fp8-4gpu.yaml`). On GB300, `S` is `1.78×` on one GPU and `1.60×` on four for NVFP4 mixed, and `1.54×` / `1.61×` for FP8 mixed. VR200 over GB300 is `1.61×` (1 GPU) and `1.59×` (4 GPUs) on shipping BF16, `2.15×` and `2.11×` on NVFP4 mixed, and `2.21×` and `2.03×` on FP8 mixed.

## Contents

- [0. Quick start: NVFP4 mixed and FP8 mixed recipes](#0-quick-start-nvfp4-mixed-and-fp8-mixed-recipes)
- [1. Summary](#1-summary)
- [2. Workloads](#2-workloads)
- [3. Topologies](#3-topologies)
- [4. Results detail](#4-results-detail)
- [5. Configs](#5-configs)
- [6. Optimizations](#6-optimizations)
- [7. Sources](#7-sources)

---

## 0. Quick start: NVFP4 mixed and FP8 mixed recipes

Serve the NVFP4 mixed or FP8 mixed recipe on one node with 4 Rubin (VR200) GPUs, using the release container and the standard server and client. Nothing is built or patched: the container is used as shipped.

1. **Container.** Use the TensorRT-LLM release container built from the `feat/minimax-h3-rubin` branch (`aarch64`); `$IMAGE` below is its published tag (or the latest `feat-minimax-h3-rubin-*` release tag on NGC). It carries the SM 107 wheel, compatible cuDNN, and the deployment files under `/app/tensorrt_llm`, so there is no clone and no build. The verification ran the image under a Slurm container runtime; the Docker commands below are the equivalent and were not part of that run:

```bash
# once: pull the image
export IMAGE="nvcr.io/nvidia/tensorrt-llm/release:feat-minimax-h3-rubin-1.4.0a0.dev202611260037"
export S="/path/to/storage"   # storage root holding checkpoints and output directory
docker pull "$IMAGE"

# terminal 1: launch the container (steps 2 to 5 run inside it from /app/tensorrt_llm)
docker run --rm -it --name trtllm-h3 --gpus all --ipc=host -e S -v "$S:$S" "$IMAGE" bash

# terminal 2 (from host): enter the same running container for client commands
docker exec -it trtllm-h3 bash
```

2. **`ffmpeg`, for MP4 responses with synchronized audio.** The base release image omits `ffmpeg`. Without it, a synchronous `/v1/videos/sync` MP4 request returns HTTP 400 (`"MP4 (H.264) format requires ffmpeg to be installed"`), and the benchmark client's default server-side AVI/MJPEG fallback drops the audio track. Install `ffmpeg` before the server starts (requires root, network access, and a writable container):

```bash
# inside the container, before the server starts
apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y ffmpeg
```

Nothing else is installed: the wheel and cuDNN in the image are used as they are, with no build and no cuDNN override.

3. **Checkpoints (section 5.4).**

> **License notice:** The published [MiniMax-H3 checkpoint license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) restricts use by territory and applies to both the base BF16 weights and quantized derivative checkpoints. Obtain legal approval **before downloading or running** the weights.

Three Diffusers-layout directories under `$S`; only `transformer/` differs from the BF16 checkpoint, while the text encoder, VAEs, and processor match the BF16 checkpoint:

| Variable | Checkpoint ID | Content |
| --- | --- | --- |
| `MODEL_BF16` | `MiniMaxAI/MiniMax-H3` | the BF16 checkpoint, baseline |
| `MODEL_NVFP4` | `nvidia/MiniMax-H3-NVFP4` | ModelOpt static NVFP4 mixed export: block scales on 248 block Linears, the 30 Linear groups with the largest output error kept in BF16; self-contained Diffusers directory |
| `MODEL_FP8` | `nvidia/MiniMax-H3-FP8` | ModelOpt static FP8 per-tensor export of `transformer/` with eight blocks keeping their main Linears in BF16; self-contained Diffusers directory |

```bash
# inside the container (terminal 1)
export MODEL_NVFP4="$S/MiniMax-H3-NVFP4"
export MODEL_FP8="$S/MiniMax-H3-FP8"
```

4. **The YAML and the environment.** Four server files ship in the image under `/app/tensorrt_llm/examples/visual_gen/configs/` and on the branch: `minimax-h3-nvfp4-sm107-4gpu.yaml`, `minimax-h3-nvfp4-sm107-1gpu.yaml`, `minimax-h3-fp8-4gpu.yaml`, and `minimax-h3-fp8-sm107-1gpu.yaml` (section 5.1 prints the YAML schema). They hold `VisualGenArgs` fields only: `backend: CUDNN` with FP8 Q/K and V, `torch.compile` on, CUDA graphs off, the 768 × 1344 × 124 warmup shape, and `pipeline_config.visual_gen_scenario: require`, which activates the optimized scenario and refuses to start if the checkpoint, GPU, or settings do not match. Do not add a `quant_config`: the checkpoint supplies its own exported static scale tensors and `quantization_config` exclusion metadata.

```bash
# server environment (terminal 1)
# CPU threads: recommended; unset, OpenMP starts one thread per core and four-GPU latency regresses ~9 %
export OMP_NUM_THREADS=8
# used for the reported four-GPU Ulysses measurements (both NVFP4 and FP8)
export NCCL_PROTO=Simple NCCL_MIN_CTAS=64 NCCL_MAX_CTAS=64
# required (enforced by the resolver) for one-GPU FP8 mixed on SM 107 only
# export NVIDIA_TF32_OVERRIDE=0
```

5. **Serve and send the request: one YAML, one request JSON, standard commands.** The server is `trtllm-serve` with the checkpoint directory and the YAML. A request is the JSON file posted to the OpenAI-style video endpoint: `POST /v1/videos/sync` returns the MP4; `POST /v1/videos` returns a job id to poll at `GET /v1/videos/{id}` and fetch at `GET /v1/videos/{id}/content`. No custom benchmark script is involved.

```bash
# terminal 1 (inside container, from /app/tensorrt_llm): NVFP4 mixed on 4 GPUs
trtllm-serve "$MODEL_NVFP4" \
  --visual_gen_args examples/visual_gen/configs/minimax-h3-nvfp4-sm107-4gpu.yaml \
  --port 8000

# (alternative for FP8 mixed on 4 GPUs)
# trtllm-serve "$MODEL_FP8" \
#   --visual_gen_args examples/visual_gen/configs/minimax-h3-fp8-4gpu.yaml \
#   --port 8000

# terminal 2 (inside container): prepare output dir and send one synchronous MP4 request (requires ffmpeg, step 2)
export OUT="$S/minimax-h3-out"
mkdir -p "$OUT"
curl -fS http://localhost:8000/v1/videos/sync -H "Content-Type: application/json" \
  -d @examples/visual_gen/requests/minimax-h3-768x1344x124.json -o "$OUT/output.mp4"

# terminal 2 (inside container): timing with the benchmark client that ships with TensorRT-LLM
python -m tensorrt_llm.serve.scripts.benchmark_visual_gen \
  --workload examples/visual_gen/requests/minimax-h3-768x1344x124-workload.yaml \
  --port 8000 --max-concurrency 1 --num-requests 3 --num-gpus 4 \
  --save-result --save-detailed --result-dir "$OUT"
```

Four GPUs and one GPU use the same commands. The server takes the GPUs it can see: four visible GPUs with `configs/minimax-h3-nvfp4-sm107-4gpu.yaml` (or `minimax-h3-fp8-4gpu.yaml`), one with `configs/minimax-h3-nvfp4-sm107-1gpu.yaml` (or `minimax-h3-fp8-sm107-1gpu.yaml` plus `NVIDIA_TF32_OVERRIDE=0`) and `--num-gpus 1`; there is no `mpirun` and no launcher script. On a multi-GPU node, select one GPU with `export CUDA_VISIBLE_DEVICES=0` before starting the server and skip the `NCCL_*` line. The client sends one uncounted probe request first, which absorbs first-call overhead, then the three timed requests. Add `--output-media-dir "$OUT/media/"` to save outputs.

**What was and was not run.** Every command of steps 2 to 5 was verified inside the release container on one VR200 node with 4 GPUs and on one GPU (`CUDA_VISIBLE_DEVICES=0`). With step 2 (`ffmpeg`) applied in a writable container, the synchronous MP4 request returned HTTP 200 with an MP4 on four GPUs and on one. The benchmark client completed its requests as shipped; by default it uses `--response-format path` (measuring server-side encoding and returning the file locator rather than transferring MP4 bytes; pass `--response-format file --format mp4` with `ffmpeg` installed to measure MP4 byte transfer with audio). Not run: the Docker commands of step 1 (verification used a Slurm container runtime). `OMP_NUM_THREADS=8` in step 4 matters on four GPUs (leaving it unset ran ~9 % slower).

```yaml
# examples/visual_gen/requests/minimax-h3-768x1344x124-workload.yaml
backend: openai-videos
common_params:
  width: 1344
  height: 768
  num_frames: 124
  frame_rate: 24
  num_inference_steps: 50
  seed: 42
requests:
  - prompt_file: minimax-h3-768x1344x124.json   # reads only the "prompt" field from the JSON
```

6. **Read the results.** The client prints a table of `e2e_latency` and client-observed `gen_latency` (mean, median, std, min, max, percentiles) and `--save-result` writes the same as JSON; `--save-detailed` adds server-measured phase timings per request. Compare `timings.server_gen.median` (from `--save-detailed`) against the in-process generation walls in section 4 (`gen_latency` additionally includes client submission and 0.1 s polling overhead; `e2e_latency` adds encoding and response handling).

**Files.** All six files ship in the image under `/app/tensorrt_llm/examples/visual_gen/` and on the branch under `examples/visual_gen/`: `configs/minimax-h3-nvfp4-sm107-4gpu.yaml`, `configs/minimax-h3-nvfp4-sm107-1gpu.yaml`, `configs/minimax-h3-fp8-4gpu.yaml`, `configs/minimax-h3-fp8-sm107-1gpu.yaml`, `requests/minimax-h3-768x1344x124.json`, and `requests/minimax-h3-768x1344x124-workload.yaml`. They hold no cluster paths; the checkpoint directory is the only site-specific argument. For another size, change `width` and `height` together in **all three** files: the request JSON, `common_params` in the workload YAML, and `compilation_config.resolutions` in the server YAML (all divisible by 32) so startup warmup compiles the target shape.

---

## 1. Summary

MiniMax-H3 (text-to-video-with-audio, 50-block transformer over a packed video + audio + text sequence) is served with TensorRT-LLM VisualGen. Three configurations are compared on the same workload and topologies, the BF16 baseline and two recipes:

- **Shipping BF16 (baseline)**: BF16 weights on the same source tree, CuTeDSL BF16 attention on one GPU and FlashAttention-4 with one CTA (`FA_DISABLE_2CTA=1` measured reference; the branch defaults to 2-CTA on SM 103 and SM 107 unless overridden) under Ulysses, `torch.compile` on, CUDA graphs off.
- **NVFP4 mixed**: checkpoint `nvidia/MiniMax-H3-NVFP4`, static NVFP4 on 248 block Linears, 30 Linear groups with the largest output error kept in BF16, SM 107 dense FP8 attention (`trtllm-gen-fp16sm` default, selected via `backend: CUDNN` + FP8 Q/K/V), fused step kernels, and FP8 tiled VAE decoder. One YAML key selects all of it: `pipeline_config.visual_gen_scenario: require`.
- **FP8 mixed (quality first)**: checkpoint `nvidia/MiniMax-H3-FP8`, a static per-tensor FP8 export keeping eight blocks' main Linears in BF16. On one SM 107 GPU, `visual_gen_scenario: require` selects `MiniMaxH3Fp8Sm107U1Pipeline` (`trtllm-gen-fp16sm` FP8 attention, fused kernels, FP8 tiled VAE decoder; requires `NVIDIA_TF32_OVERRIDE=0` from process start). On four GPUs (SM 103 or SM 107), the same key selects `MiniMaxH3Fp8U4Pipeline` (synchronous Ulysses 4 with packed FP8 exchange; `trtllm-gen-fp16sm` with Direct FP8 output on SM 107, dense `cuDNN` FP8 on SM 103).

**Headline table**: the 38k workload (768 × 1344, 124 frames, 5.2 s) on one GPU and on four, measured out of the box in the `feat/minimax-h3-rubin` release container (`1.4.0a0.dev202611260037`). Generation wall in seconds is the median of timed runs, with `S = T(BF16) / T(configuration)` and `Δ % = (1 − T(configuration) / T(BF16)) × 100` on the same topology.

| Topology | Configuration | GB300 s (S) | VR200 (Rubin, SM 107) s (S, Δ %) | VR200 vs GB300 |
| --- | --- | ---: | ---: | ---: |
| 1 GPU | Shipping BF16 | 107.01 (1.00×) | 66.29 (1.00×, 0 %) | 1.61× |
| 1 GPU | NVFP4 mixed | 60.22 (1.78×) | 28.06 (2.36×, 57.7 %) | 2.15× |
| 1 GPU | FP8 mixed | 69.53 (1.54×) | 31.41 (2.11×, 52.6 %) | 2.21× |
| 4 GPUs (U4) | Shipping BF16 (`FA4 1-CTA` reference) | 29.91 (1.00×) | 18.80 (1.00×, 0 %) | 1.59× |
| 4 GPUs (U4) | NVFP4 mixed | 18.65 (1.60×) | 8.83 (2.13×, 53.0 %) | 2.11× |
| 4 GPUs (U4) | FP8 mixed | 18.67 (1.61×\*) | 9.21 (2.04×\*, 50.9 %) | 2.03× |

*\*4-GPU FP8 mixed ran `minimax-h3-fp8-4gpu.yaml` on both platforms in its own job, paired against same-job BF16 (`18.76 s` on VR200, `30.07 s` on GB300).*

---

## 2. Workloads

**Scope.** One workload, the 38k shape: 768 × 1344, 124 frames at 24 fps (5.2 s), 50 sampler steps (49 transformer calls), seed 42. The transformer sequence is 38,169 tokens per step: 37,296 video, 414 audio, and 459 text. The 459 text tokens are the prompt length of the shipped request JSON; prompt length changes the sequence by about 1 %. Timing uses that one request; quality uses the twelve prompts.

| Setting | 38k |
| --- | --- |
| Resolution (H × W) | 768 × 1344 |
| Frames / fps | 124 / 24 |
| Clip length | 5.2 s |
| Transformer tokens | 38,169 (37,296 video + 414 audio + 459 text) |
| Sampler steps (transformer calls) | 50 (49) |
| Seed | 42 |
| Audio | synchronized 32 kHz stereo |

Request file: `requests/minimax-h3-768x1344x124.json` under `examples/visual_gen/` on the branch. Prompts carry the H3 format as one text field (`integrated_multimodal_description: …`, `overall_soundscape: …`, `non_diegetic_music: …`). Width and height must be divisible by 32, so the 720p-class size is 1344 × 768, not 1280 × 720. Other shapes are out of scope for this document.

**Quality set (details and numbers in section 4.4)**: twelve prompts at the deployment setting, 768 × 1344 × 124 frames, seed 42, 50 sampler steps, generated once per configuration on one GPU and on four. Metric: LPIPS against the BF16 clip of the same deployment.

---

## 3. Topologies

**Scope.** The deployment target is one server with 4 Rubin (VR200) GPUs: Ulysses sequence parallel 4 with parallel VAE 4, all on one node. One GPU is the communication-free control and is measured with the same request. Two-node serving is out of scope.

| Topology | Layout | Attention under Ulysses | Per-topology rule |
| --- | --- | --- | --- |
| **U1** | 1 server × 1 GPU | n/a | the full path as defined in section 1 |
| **U4** | 1 server × 4 GPUs, one node, Ulysses sequence parallel 4 (each GPU holds a quarter of the tokens; attention heads are exchanged with an all-to-all over NVLink), parallel VAE 4 | SM 107: `trtllm-gen-fp16sm` over packed FP8 Q/K/V (with capability-checked Direct FP8 output on FP8 U4); SM 103 FP8 U4: dynamic `cuDNN` FP8 | the one-GPU configuration with `ulysses_size: 4` and `parallel_vae_size: 4`, plus the three `NCCL_*` variables (section 0 step 4); nothing else changes |

Out of scope here: two GPUs on one node and eight GPUs across two nodes (the optimized scenarios accept `ulysses_size` 1 or 4 only). Tensor parallelism, CFG parallelism, and ring attention are not part of any configuration.

---

## 4. Results detail

**Protocol**: 50 sampler steps in the `feat/minimax-h3-rubin` release container (`1.4.0a0.dev202611260037`); one warm-up and timed generations per launch. `S = T_base / T_new`; `Δ % = (1 − T_new / T_base) × 100`. The wall is the pipeline generation time of an in-process run, with no HTTP and no video encode (section 0 step 6 for the server-side benchmark metric).

### 4.1 1 GPU (U1)

| 38k, 1 GPU | Shipping BF16 s | NVFP4 mixed s (S, Δ %) | FP8 mixed s (S, Δ %) |
| --- | ---: | ---: | ---: |
| **VR200 (Rubin, SM 107)** | 66.29 | 28.06 (2.36×, 57.7 %) | 31.41 (2.11×, 52.6 %) |

Where the time goes: attention and the quantized GEMMs carry the result; the fusions, the FP8 tiled VAE decoder, and the pre-loop changes add the rest (section 6 lists every optimization). The NVFP4 mixed recipe runs NVFP4 GEMMs on 248 block Linears and BF16 GEMMs on the 30 groups it keeps in BF16; FP8 mixed runs static FP8 GEMMs on 42 blocks and BF16 main Linears on 8 blocks.

### 4.2 4 GPUs, one node (U4)

| 38k, 4 GPUs | Shipping BF16 s (`FA4 1-CTA` reference) | NVFP4 mixed s (S, Δ %) | FP8 mixed s (S, Δ %) |
| --- | ---: | ---: | ---: |
| **VR200 (Rubin, SM 107)** | 18.80 | 8.83 (2.13×, 53.0 %) | 9.21 (2.04×, 50.9 %) |

Scaling efficiency from one GPU to four (`1-GPU wall / (4 × 4-GPU wall)`): `88.2 %` for shipping BF16, `79.4 %` for NVFP4 mixed (`28.06 / (4 × 8.83)`), and `85.3 %` for FP8 mixed (`31.41 / (4 × 9.21)`). The quantized configurations lose more scaling efficiency than BF16 because the Ulysses all-to-all exchange does not shrink as fast as the compute kernels.

### 4.3 Blackwell reference

GB300 is the Blackwell reference: one node of 4 × GB300, with the same request, checkpoints, and release container as Rubin. On 1-GPU and 4-GPU NVFP4, GB300 runs the family pipeline (the SM 107 scenarios require SM 107); on 4-GPU FP8, GB300 runs the four-GPU static FP8 scenario (`minimax-h3-fp8-4gpu.yaml`, `MiniMaxH3Fp8U4Pipeline`).

- **NVFP4 mixed on GB300**: `60.22 s` on 1 GPU (`S = 1.78×`, `Δ 43.7 %`) and `18.65 s` on 4 GPUs (`S = 1.60×`, `Δ 37.6 %`) against shipping BF16 at `107.01 s` and `29.91 s`; median LPIPS vs BF16 is `0.445` and `0.448`.
- **FP8 mixed on GB300**: `69.53 s` on 1 GPU (`S = 1.54×`, `Δ 35.0 %`) and `18.67 s` on 4 GPUs (`S = 1.61×` vs same-job BF16 `30.07 s`, `Δ 37.9 %`); median LPIPS vs BF16 is `0.355` and `0.319`.
- **VR200 over GB300**: `1.61×` (1 GPU) and `1.59×` (4 GPUs) on shipping BF16, `2.15×` and `2.11×` on NVFP4 mixed, and `2.21×` and `2.03×` on FP8 mixed. Part-to-part ratios compare different systems and carry node-to-node variance.

### 4.4 Quality position

**Quality set and metrics.** Twelve prompts at the deployment setting (768 × 1344, 124 frames, seed 42, 50 sampler steps); each configuration is compared with the BF16 clip of the same deployment, one GPU against one GPU and four against four.

**LPIPS**: perceptual distance (124-frame AlexNet features) to the BF16 clip, per prompt; 0 means the same video and lower is closer. It measures how far the draw moved, not whether frames are degraded, so it ranks configurations and gives no pass or fail verdict.

| Configuration | VR200 1-GPU median LPIPS vs BF16 | VR200 4-GPU median LPIPS vs BF16 | GB300 1-GPU / 4-GPU median LPIPS vs BF16 |
| --- | ---: | ---: | ---: |
| **NVFP4 mixed** | 0.510 | 0.525 | 0.445 / 0.448 |
| **FP8 mixed** | 0.361 | 0.374 | 0.355 / 0.319 |

**Reading**: FP8 mixed has the lower median LPIPS against BF16 in every cell (`0.361 / 0.374` on VR200 against `0.510 / 0.525` for NVFP4 mixed). Choose FP8 mixed where closeness to BF16 matters more than speed; NVFP4 mixed leads on latency (`28.06 s / 8.83 s` vs `31.41 s / 9.21 s`).

**Note on SM 107 FP8 attention**: On SM 107, both optimized scenarios default to the `trtllm-gen-fp16sm` dense FP8 FMHA kernel (unit-scale FP16 softmax) for lowest latency. On certain visually sensitive prompts, this kernel can show larger perceptual drift relative to dynamic FP8 `cuDNN` attention (which is used on SM 103).

---

## 5. Configs

### 5.1 Server YAML

```yaml
attention_config:
  backend: CUDNN
  quant_attention_config:
    qk_dtype: fp8          # Q and K cast to e4m3 with per-tensor scales
    v_dtype: fp8
torch_compile_config:
  enable: true
cuda_graph_config:
  enable: false
parallel_config:           # one GPU: 1 / 1
  ulysses_size: 4
  parallel_vae_size: 4
compilation_config:
  resolutions: [[768, 1344]]
  num_frames: [124]
  skip_warmup: false
pipeline_config:
  visual_gen_scenario: require
```

- **NVFP4 mixed**: this is `configs/minimax-h3-nvfp4-sm107-4gpu.yaml`; `configs/minimax-h3-nvfp4-sm107-1gpu.yaml` differs only in `ulysses_size: 1` and `parallel_vae_size: 1`. Linear layers run from the checkpoint's static scales: NVFP4 weights with static activation scales on 248 block Linears; the 30 Linear groups kept unquantized and AdaLN projections stay BF16, while the time embedder and unquantized audio/video input and output projections stay FP32. The BF16 baseline uses `backend: CUTEDSL` on one GPU and FA4 with one CTA (`FA_DISABLE_2CTA=1` reference) on four, with no quantized attention and no scenario.
- **FP8 mixed**: `configs/minimax-h3-fp8-sm107-1gpu.yaml` (one GPU) and `configs/minimax-h3-fp8-4gpu.yaml` (four GPUs), with the same fields as the YAML above. On one SM 107 GPU with `nvidia/MiniMax-H3-FP8`, `visual_gen_scenario: require` selects `MiniMaxH3Fp8Sm107U1Pipeline` and requires `NVIDIA_TF32_OVERRIDE=0` from process start:
  `NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0 trtllm-serve "$MODEL_FP8" --visual_gen_args examples/visual_gen/configs/minimax-h3-fp8-sm107-1gpu.yaml --port 8000`
  On four GPUs, `configs/minimax-h3-fp8-4gpu.yaml` selects `MiniMaxH3Fp8U4Pipeline` (on SM 103 or SM 107).

### 5.2 Scenario selection and overrides

One key selects the optimized pipeline: `pipeline_config: {visual_gen_scenario: require}`. `off` (the default) runs the family pipeline and leaves the scenario modules unloaded; `auto` uses the scenario when every requirement holds and the family pipeline otherwise; `require` uses the scenario or stops with an error that names the unmet requirement. Deploy with `require` so a silent fallback cannot change latency.

The resolver in `tensorrt_llm/_torch/visual_gen/models/minimax_h3/scenarios.py` tries routes in order:

1. **NVFP4 mixed (`MiniMaxH3Nvfp4Sm107U1U4Pipeline`)**: SM 107 GPU; pre-quantized NVFP4 or mixed-precision checkpoint; `backend: CUDNN` with `qk_dtype: fp8` and `v_dtype: fp8`; `ulysses_size` 1 or 4; `tp_size: 1`; synchronous Ulysses; `dynamic_weight_quant: false`. Do not add `quant_config: {quant_algo: NVFP4}`: that override selects dynamic activation quantization and discards the checkpoint's exclusion list.
2. **FP8 mixed, one GPU (`MiniMaxH3Fp8Sm107U1Pipeline`)**: SM 107 GPU with 212 SMs; `NVIDIA_TF32_OVERRIDE=0` from process start; pre-quantized static per-tensor FP8 checkpoint (BF16 activations, each block's four main Linears all FP8 or all BF16 with at least one FP8 block, no main-block `attention_precision` override); `backend: CUDNN` with `qk_dtype: fp8` and `v_dtype: fp8`; `ulysses_size`, `tp_size`, and `parallel_vae_size` all 1; `torch_compile` on and whole-model CUDA graphs off; no CPU offload, runtime LoRA, diffusion cache, or `minimax_h3_scenario` overrides.
3. **FP8 mixed, four GPUs (`MiniMaxH3Fp8U4Pipeline`)**: SM 103 or SM 107 GPUs; 4 synchronous Ulysses ranks (`ulysses_size: 4`, `tp_size: 1`, `cp_size: 1`); 56 heads of width 128; pre-quantized static per-tensor FP8 checkpoint (BF16 activations, no `attention_precision` override); dense `backend: CUDNN` with `qk_dtype: fp8` and `v_dtype: fp8`; whole-model CUDA graphs off; no CPU offload, runtime LoRA, diffusion cache, or `minimax_h3_scenario` overrides.

Overrides go under `pipeline_config: {minimax_h3_scenario: {...}}`. Those fields apply to the NVFP4 mixed scenario and default to the measured recipe, so deployment sets none of them; the FP8 mixed scenarios accept no overrides; the full list with defaults is in [`examples/visual_gen/minimax_h3_sm107_stack.md`](minimax_h3_sm107_stack.md). The first valid selection freezes the configuration for the process, so compare variants in separate processes.

Environment summary: `OMP_NUM_THREADS=8` (recommended) and, on four GPUs, the three `NCCL_*` variables (section 0 step 4). FP8 mixed on one SM 107 GPU additionally requires `NVIDIA_TF32_OVERRIDE=0`. `FA_DISABLE_2CTA=1` applies only to the four-GPU BF16 measured reference.

### 5.3 Static FP8 scale table (not used in this scope)

The scenario default is `fp8_scale_fusion: qkstatic` and needs no external scale table.

### 5.4 Checkpoints

| Name | Format | Producer | License / Status |
| --- | --- | --- | --- |
| `MiniMaxAI/MiniMax-H3` | BF16 | MiniMax | [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) (territory restrictions apply; obtain legal approval before download/use) |
| `nvidia/MiniMax-H3-NVFP4` | ModelOpt PTQ: static NVFP4 weights and static activation scales on 248 block Linears; 30 Linear groups with largest measured output error kept in BF16 | ModelOpt export | Derivative under the MiniMax H3 Community License (carries `NOTICE`); obtained separately from the container |
| `nvidia/MiniMax-H3-FP8` | ModelOpt PTQ: per-tensor static e4m3 weights and input scales on 42 blocks' Linears, with eight blocks keeping their main Linears in BF16 | ModelOpt export | Derivative under the MiniMax H3 Community License (carries `NOTICE`); obtained separately from the container |

### 5.5 Code state

| Item | Value |
| --- | --- |
| **Integration branch** | `feat/minimax-h3-rubin` in `NVIDIA/TensorRT-LLM`, a side branch of `main`. The release container (`1.4.0a0.dev202611260037`) is built from its tip. The merge to `main` is tracked separately. |
| **Environment** | the release image as shipped, with no wheel install, no cuDNN override on `LD_LIBRARY_PATH`, and no `PYTHONPATH` overlay; `OMP_NUM_THREADS=8`; on four GPUs `NCCL_PROTO=Simple`, `NCCL_MIN_CTAS=64`, `NCCL_MAX_CTAS=64`; `NVIDIA_TF32_OVERRIDE=0` for one-GPU FP8 on SM 107. The base image omits `ffmpeg` (section 0 step 2). |
| **Verification** | scenario device tests on the branch; out-of-the-box timing and 12-prompt LPIPS in the release container for BF16, NVFP4 mixed, and FP8 mixed across 1-GPU and 4-GPU VR200 and GB300 (section 4); HTTP serving verified end to end (section 0). |
| **Not on `main`** | all of it. Open PRs mirrored on the branch include `#21089` (static NVFP4 checkpoint loading), `#21275` (FA4 2-CTA for MiniMax-H3), and `#19738` (cuDNN FP8 attention on SM 107). Branch-only additions include dense FP8 FMHA with strided inputs and skip-correction threshold, SM107a FP16-softmax FMHA cubins, pre-quantized FP8 attention inputs with packed Ulysses exchange, MiniMax-H3 specialization hooks, the NVFP4 and FP8 scenario packages (`minimax_h3_nvfp4__sm_107__u1_u4/`, `minimax_h3_fp8__sm_107__u1/`, `minimax_h3_fp8__sm_103_107__u4/`), mixed-precision checkpoint loading, docs, and tests. |
| **Not used in these recipes** | sparse attention, whole-pipeline CUDA graphs, eight GPUs or two nodes. |

Under `visual_gen_scenario: require`, a missing scenario admission requirement stops the launch with an error that names it rather than falling back silently to the family pipeline.

---

## 6. Optimizations

What is in the recipes and where it lives. On the branch, `visual_gen_scenario: require` selects the applicable rows automatically.

| Optimization | Path | What it does | Where it lives |
| --- | --- | --- | --- |
| **Static NVFP4 mixed checkpoint** | NVFP4 mixed | 248 block Linears as NVFP4 weights with static activation scales (cuBLASLt); 30 sensitive Linear groups kept in BF16 | `#21089`, ModelOpt export |
| **Static FP8 mixed checkpoint** | FP8 mixed | 42 blocks' Linears as per-tensor static e4m3; 8 blocks keep main Linears in BF16 | `#21089`, ModelOpt export |
| **Dense FP8 per-tensor attention** | Both | Q, K, V cast to e4m3; SM 107 defaults to `trtllm-gen-fp16sm` (with capability-checked Direct FP8 output on 4-GPU SM 107 FP8 blocks), SM 103 FP8 U4 runs dynamic `cuDNN` FP8 | `#19738` + branch (`denseFp8FmhaOp.cpp`, `backends/cudnn.py`) |
| **FA4 2-CTA default (BF16 fallback)** | BF16 / fallback | 2-CTA FlashAttention-4 kernel requested by default on SM 103/SM 107 | `#21275` |
| **QK-norm + RoPE + FP8 cast fusion** | Both | Single-pass norm + RoPE + FP8 quantization on the SM 107 static-Q/K path (dynamic SM 103 U4 packs quantized Q/K/V after norm/RoPE) | branch (`fused_fp8_qk.py`, `qkv_exchange.py`) |
| **Producer-fused NVFP4 quantize & residual fold** | NVFP4 mixed | AdaLN-norm → NVFP4 quantize, SwiGLU → NVFP4 quantize, attention-output NVFP4 quantize, and MLP residual fold as coalesced Triton kernels | branch (`fused_quant.py`, `fused_out_quant.py`) |
| **SM 107 FP8 fused block kernels** | FP8 mixed (SM 107) | Triton fused AdaLN+quant (`adaln.py`) and FP8/BF16 `tcgen05` fused GateUp+SwiGLU, Down+residual, and AttnOut+residual kernels | branch (`minimax_h3_fp8__sm_107__u1/`, `minimax_h3_fp8__sm_103_107__u4/`) |
| **Packed Ulysses QKV & output exchange** | Both (U4) | Packs quantized FP8 Q/K/V into one all-to-all buffer; output exchange sends NVFP4 codes/scales on eligible NVFP4 projections and FP8 on FP8 blocks | branch (`minimax_h3_nvfp4__sm_107__u1_u4/`, `minimax_h3_fp8__sm_103_107__u4/`) |
| **NVLink `symm_mem` scalar reductions** | Both (U4, SM 107) | Symmetric-memory scalar reduction for V `amax` (FP8 U4 falls back to NCCL automatically if unavailable; NVFP4 U4 supports explicit `amax_allreduce: nccl`) | branch (`minimax_h3_nvfp4__sm_107__u1_u4/`, `minimax_h3_fp8__sm_103_107__u4/`) |
| **FP8 tiled Video VAE + component CUDA graphs** | Both | Shared FP8 tiled Video VAE decoder; NVFP4 uses Video VAE and text-prefill component graphs, while FP8 U1/U4 adds Video VAE chunk graphs and a capture-guarded Audio VAE CUDA graph | branch (`vae_decoder_fp8.py`, `vae_opt.py`) |

---

## 7. Sources

- **Code**: branch [`feat/minimax-h3-rubin`](https://github.com/NVIDIA/TensorRT-LLM/tree/feat/minimax-h3-rubin) of `NVIDIA/TensorRT-LLM`.
- **Scenario requirements, environment, and NVFP4 override settings**: [`examples/visual_gen/minimax_h3_sm107_stack.md`](minimax_h3_sm107_stack.md) and [`tensorrt_llm/_torch/visual_gen/models/minimax_h3/scenarios.py`](../../tensorrt_llm/_torch/visual_gen/models/minimax_h3/scenarios.py).
- **Deployment files** (under `examples/visual_gen/`):
  - `configs/minimax-h3-nvfp4-sm107-1gpu.yaml`
  - `configs/minimax-h3-nvfp4-sm107-4gpu.yaml`
  - `configs/minimax-h3-fp8-sm107-1gpu.yaml`
  - `configs/minimax-h3-fp8-4gpu.yaml`
  - `requests/minimax-h3-768x1344x124.json`
  - `requests/minimax-h3-768x1344x124-workload.yaml`
- **Pull requests in `NVIDIA/TensorRT-LLM`**: `#21089` (static NVFP4 checkpoint loading), `#21275` (FA4 2-CTA for MiniMax-H3), `#19738` (cuDNN FP8 attention on SM 107), `#22749` (whole-block BF16 checkpoints in the static FP8 scenario), `#22814` (four-GPU static FP8 scenario and FP8 YAML files).
- **Base model**: [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3).
