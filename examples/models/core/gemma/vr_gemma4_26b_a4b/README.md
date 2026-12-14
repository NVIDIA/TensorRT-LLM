# Gemma 4 26B-A4B on Vera Rubin (VR200 NVL72) with TensorRT-LLM: serving recipe

This folder contains the serving recipe for Gemma 4 26B-A4B on Vera Rubin: the container image, the checkpoints, the exact TensorRT-LLM launch command and server options, and the benchmark client command for four workloads
(NVFP4 and FP8 checkpoints, each with 8k input / 1k output and 128k input / 1k output tokens).
Everything uses the **unmodified public image** `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc5.dev202611240007` and public models. The recipe is server options and environment variables only; there are no source patches. Benchmark results are not part of this folder.

## Recipe at a glance

| | |
|---|---|
| Engine image | `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc5.dev202611240007` (public, NGC), unmodified |
| Checkpoints | NVFP4: `nvidia/Gemma-4-26B-A4B-NVFP4` (revision `a19cfe00`), public on Hugging Face. FP8: produced from `google/gemma-4-26B-A4B-it` (revision `4d7ae498`) with NVIDIA Model Optimizer, see [`quantization/`](quantization/) |
| MTP drafter | `google/gemma-4-26B-A4B-it-assistant` (revision `6e5aaaf4`), public on Hugging Face |
| Server | one single-GPU TensorRT-LLM server (tensor-parallel size 1) per workload, FlashInfer attention backend, FP8 KV cache, CUDA graphs with padding, MTP speculative decoding with the drafter above |
| Client | aiperf 0.8.0 and transformers 5.16.0 (PyPI, installed by `client.sh` when it starts); synthetic fixed-length prompts with `ignore_eos` and greedy sampling (`temperature: 0`), number of requests = a multiple of the concurrency as set in each `client.sh` (5x for NVFP4 8k/1k, 5x for FP8 8k/1k, 4x for NVFP4 128k/1k, 4x for FP8 128k/1k), warm-up = concurrency |
| Correctness check | before the benchmark, `client.sh` asks the server for 17 × 19 with greedy decoding and records whether the answer contains 323 |

## Workloads

| Folder | Workload | Checkpoint | Server and client concurrency |
|---|---|---|---|
| [`nvfp4-8k1k`](recipes/nvfp4-8k1k/) | NVFP4 8k in / 1k out | NVFP4 | 896 |
| [`fp8-8k1k`](recipes/fp8-8k1k/) | FP8 8k in / 1k out | FP8 | 896 |
| [`nvfp4-128k1k`](recipes/nvfp4-128k1k/) | NVFP4 128k in / 1k out | NVFP4 | 96 |
| [`fp8-128k1k`](recipes/fp8-128k1k/) | FP8 128k in / 1k out | FP8 | 96 |

Settings that differ from the reference server configuration (the complete options are in each folder's `server.sh`):

| Workload | Changes |
|---|---|
| NVFP4 8k/1k | fine-grained sync (`use_fine_grained_sync: true`), token budget per iteration `max_num_tokens: 65536`, MTP speculative decoding with draft length 4 (`speculative_config`), KV block reuse off (`enable_block_reuse: false`) |
| FP8 8k/1k | fine-grained sync (`use_fine_grained_sync: true`), token budget per iteration `max_num_tokens: 65536`, MTP speculative decoding with draft length 4 (`speculative_config`), KV block reuse off (`enable_block_reuse: false`) |
| NVFP4 128k/1k | fine-grained sync (`use_fine_grained_sync: true`), token budget per iteration `max_num_tokens: 32768`, MTP speculative decoding with draft length 3 (`speculative_config`), KV block reuse off (`enable_block_reuse: false`) |
| FP8 128k/1k | fine-grained sync (`use_fine_grained_sync: true`), unchunked prefill (`enable_chunked_prefill: false`, `max_num_tokens: 133120`), MTP speculative decoding with draft length 4 (`speculative_config`), KV block reuse off (`enable_block_reuse: false`) |

## Prerequisites

- Slurm with Pyxis/enroot on Vera Rubin nodes (whole-node allocations, 4 GPUs per node), and internet access from the container for the client's `pip install`, or a pre-built client image.
- A Hugging Face hub cache `<HF_HUB>` on shared storage that holds the NVFP4 checkpoint and the drafter. With `HF_HUB_CACHE=<HF_HUB>`: `hf download nvidia/Gemma-4-26B-A4B-NVFP4 --revision a19cfe00be84568a6867111c9a68c9c44fdcffe6` and `hf download google/gemma-4-26B-A4B-it-assistant --revision 6e5aaaf4c42b98394530b8fda2e95cadd65c151c`. The scripts mount the whole hub directory read-only because snapshot files are symlinks into `blobs/`.
- For the FP8 workloads, an FP8 checkpoint directory `<FP8_CKPT>` on shared storage, produced once with [`quantization/quantize_fp8.sh`](quantization/quantize_fp8.sh).
- A writable directory `<RUNS>` on shared storage for run directories (logs and aiperf artifacts).

## FP8 checkpoint

The FP8 workloads use a checkpoint quantized from `google/gemma-4-26B-A4B-it` with NVIDIA Model Optimizer (`examples/hf_ptq/hf_ptq.py`, `--qformat fp8 --kv_cache_qformat fp8_cast --calib_size 512`, default calibration data), at commit `90f560dc` of `github.com/NVIDIA/Model-Optimizer`, run in the image `nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc1.dev202610190007`.

```bash
hf download google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52
git clone https://github.com/NVIDIA/Model-Optimizer && git -C Model-Optimizer checkout 90f560dce1c5c424b283aa172cb63dcb35f9587e
# inside the container, on one GPU, with internet access for the calibration data:
SRC=<snapshot dir of google/gemma-4-26B-A4B-it> OUT=<FP8_CKPT> MODELOPT=$PWD/Model-Optimizer bash quantization/quantize_fp8.sh
```

## Run

```bash
export SLURM_ACCOUNT=<account> SLURM_PARTITION=<partition> HF_HUB=<HF_HUB> RUNS=<RUNS>
export FP8_CKPT=<FP8_CKPT>                        # FP8 workloads only
bash scripts/run_point.sh recipes/nvfp4-8k1k      # one workload: one Slurm job on one node
bash scripts/run_all.sh                           # all four workloads
```

Each `recipes/<workload>/` folder holds `job.sbatch` (submit this), `server.sh` (the TensorRT-LLM launch and its server options) and `client.sh` (aiperf and the correctness check). A run writes `results.jsonl` with one `RESULT` line from aiperf into its run directory.

## Layout

- `recipes/<workload>/`: `job.sbatch`, `server.sh`, `client.sh` for each of the four workloads.
- `scripts/`: `run_point.sh` (submit one workload) and `run_all.sh` (submit all).
- `quantization/`: `quantize_fp8.sh`, the FP8 quantization of the base model.
- [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md): engine notes for anyone extending the runs.
