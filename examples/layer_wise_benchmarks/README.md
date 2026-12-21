# Layer-wise Benchmarks

This tool profiles individual layers of LLM models to help understand the performance characteristics of each layer and compare layer-wise benchmarks with end-to-end profiling results.

Only a contiguous slice of transformer layers runs under `nsys` — no full model, no scheduler, no decoding loop. The resulting trace is post-processed into a per-module, per-kernel breakdown. Each profiled iteration calls `model.forward(position_ids, hidden_states, attn_metadata, residual)` directly, with embedding, LM head, sampling, and KV admission stripped out, so the GPU work in the trace comes only from the target layers.

## Code layout

| Where | What it owns |
|-------|--------------|
| `examples/layer_wise_benchmarks/` (this directory) | CLI (`run.py`), launchers (`run.sh`, `mpi_launch.sh`, `slurm_*.sh`), parsers (`parse.py`, `parse_e2e.py`, `correlation.py`), HTML templates, sample configs. |
| `tensorrt_llm/tools/layer_wise_benchmarks/` | Runtime library: `Runner`, `EngineRunner` (engine backend), `Calibrator`, `mark_ranges()`. Handles model construction, KV-cache setup, and MoE routing manipulation. |

The example directory is thin glue; the library does the real work.

### How the files coordinate

```text
   config_ctx.yaml / config_gen.yaml  +  CLI flags
                       │
                       ▼
       mpi_launch.sh  ──►  run.sh  ──►  nsys profile python3 run.py
                                                       │
                                                       │  uses tensorrt_llm.tools.layer_wise_benchmarks:
                                                       │    Runner, Calibrator, mark_ranges()
                                                       ▼
                                    profiles/report_np<N>_rank<K>.nsys-rep
                                                       │
                                                       ▼
                                                   parse.py
                                                       │
                                                       ▼
                                  stdout  +  CSV  +  HTML breakdown  +  JSON
```

- **`mpi_launch.sh`** / **`slurm_launch.sh`** — rank dispatch; sets `RANK` and `WORLD_SIZE`.
- **`run.sh`** — wraps `python3 run.py` with `nsys profile` and writes `profiles/report_np<N>_rank<K>.nsys-rep`.
- **`run.py`** — drives one rank: builds the `Runner`, runs prefill (GEN only) and warmup, then loops through the profiled iterations with NVTX ranges.
- **`parse.py`** — exports the `.nsys-rep` to SQLite via `nsys export`, then aggregates kernels grouped by NVTX module ranges (`MLA`, `MoE`, `GatedMLP`, …) into the breakdown reports.

The same flow extends to end-to-end correlation; see [Performance alignment](#performance-alignment-between-end-to-end-performance-and-layer-wise-benchmarks).

## Generate profiles

### Run with OpenMPI

**Step 1:** Start a container using Docker, Enroot, or other container runtimes. Please refer to `../../jenkins/current_image_tags.properties` for the Docker image URI.

**Step 2:** In the container, install `tensorrt_llm`:

```bash
pip install -e ../..
```

**Step 3:** In the container, run benchmarks and generate profiles:

```bash
# Run DeepSeek-R1 NVFP4
NP=4 ./mpi_launch.sh ./run.sh config_ctx.yaml
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml

# Run with weights loaded (requires a local model directory)
NP=4 ./mpi_launch.sh ./run.sh config_ctx.yaml --model "$LLM_MODELS_ROOT/DeepSeek-R1/DeepSeek-R1-0528-FP4-v2" --load-format AUTO
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml --model "$LLM_MODELS_ROOT/DeepSeek-R1/DeepSeek-R1-0528-FP4-v2" --load-format AUTO

# Run DeepSeek-V3.2-Exp
NP=4 ./mpi_launch.sh ./run.sh config_ctx.yaml --model deepseek-ai/DeepSeek-V3.2-Exp --tokens-per-block 64 --moe-backend DEEPGEMM
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml --model deepseek-ai/DeepSeek-V3.2-Exp --tokens-per-block 64 --moe-backend DEEPGEMM --moe-backend-for-prefill DEEPGEMM

# Run DeepSeek-V3.2-Exp with 32k context length
NP=4 ./mpi_launch.sh ./run.sh config_ctx.yaml --model deepseek-ai/DeepSeek-V3.2-Exp --tokens-per-block 64 --moe-backend DEEPGEMM --batch-size 1 --seq-len-q 32769
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml --model deepseek-ai/DeepSeek-V3.2-Exp --tokens-per-block 64 --moe-backend DEEPGEMM --moe-backend-for-prefill DEEPGEMM --seq-len-kv-cache 32769

# Run with attention TP
NP=4 ./mpi_launch.sh ./run.sh config_ctx.yaml --no-enable-attention-dp
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml --no-enable-attention-dp

# Run with attention TP and TRTLLMGen
NP=4 ./mpi_launch.sh ./run.sh config_ctx.yaml --no-enable-attention-dp --moe-backend TRTLLM
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml --no-enable-attention-dp --moe-backend TRTLLM

# Run with MTP3
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml --batch-size 32 --seq-len-q 4

# Run 4 layers
NP=4 ./mpi_launch.sh ./run.sh config_ctx.yaml --layer-indices 5,6,7,8
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml --layer-indices 5,6,7,8

# Scale DEP=16 to 4 GPUs: reduces the number of experts
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml --scaled-from 16 --moe-backend CUTEDSL

# Scale TEP=16 to 4 GPUs: reduces the number of attention heads and experts
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml --scaled-from 16 --no-enable-attention-dp

# Run Nemotron-3-Nano
NP=1 ./mpi_launch.sh ./run.sh config_ctx.yaml --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 --layer-indices 4,5,6 --mamba-ssm-cache-dtype float16
NP=1 ./mpi_launch.sh ./run.sh config_gen.yaml --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 --layer-indices 4,5,6 --mamba-ssm-cache-dtype float16

# Run Qwen3-Next
NP=2 ./mpi_launch.sh ./run.sh config_ctx.yaml --model Qwen/Qwen3-Next-80B-A3B-Instruct --layer-indices 6,7 --no-enable-attention-dp --mamba-ssm-cache-dtype float16 --batch-size 4
NP=2 ./mpi_launch.sh ./run.sh config_gen.yaml --model Qwen/Qwen3-Next-80B-A3B-Instruct --layer-indices 6,7 --no-enable-attention-dp --mamba-ssm-cache-dtype float16 --batch-size 512

# Run Kimi K3 (KimiLinear: KDA + MLA hybrid), $K3 being a local checkpoint directory.
# Layer indices are 0-based, so 4,5,6,7 is three KDA layers followed by one full-attention
# (MLA) layer -- one full period of the 3:1 pattern. Layer 0 is the only dense layer.
# --moe-backend must be TRTLLM: the SiTU routed experts support only TRTLLM and
# MEGAMOE_DEEPGEMM, the config files default to CUTLASS, and of those two only TRTLLM is in
# the balance-method whitelist -- MEGAMOE_DEEPGEMM additionally needs
# --balance-method NotModified.
# The attn-residual snapshot stack grows one entry every attn_res_block_size (12) layers and
# is seeded from layer_indices[0], so a slice at 0,1,2,3 measures a cheaper attn_res than one
# at 48,49,50,51.
NP=4 ./mpi_launch.sh ./run.sh config_ctx.yaml --model $K3 --layer-indices 4,5,6,7 --tokens-per-block 64 --moe-backend TRTLLM
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml --model $K3 --layer-indices 4,5,6,7 --tokens-per-block 64 --moe-backend TRTLLM --seq-len-q 1

# Run Kimi K3 with 3 draft tokens per step (seq_len_q = 1 + 3). --spec-max-draft-len makes
# the cache manager allocate the KDA multi-token verify buffers; without it the run stops
# with an error. No sampler exists here, so no draft is ever accepted.
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml --model $K3 --layer-indices 4,5,6,7 --tokens-per-block 64 --moe-backend TRTLLM --batch-size 32 --seq-len-q 4 --spec-max-draft-len 3

# Run Kimi K3 at the serving parallelism (DEP16, see examples/kimi_k3/eval_extra_llm_options.yaml)
NP=16 ./mpi_launch.sh ./run.sh config_gen.yaml --model $K3 --layer-indices 4,5,6,7 --tokens-per-block 64 --moe-backend TRTLLM --seq-len-q 1 --moe-max-num-tokens 33024 --use-low-precision-moe-combine

# Run DeepSeek-V4 with MegaMoE, $DSV4 being a local checkpoint directory, as three arms:
# load balancer off, per-layer dynamic EPLB (num_slots = experts + helper slots per rank * EP,
# here 384 + 3 * 8), and perfectly balanced routing with the load balancer off (the upper
# bound for any MoE load balancer). MEGAMOE_CUTEDSL is not in the balance-method whitelist,
# so the arms use --balance-method NotModified. DeepSeek-V4 needs --tokens-per-block 128 or
# 256, and --max-seq-len above 256 (an assert in its sparse-attention top-k); 512 is tested.
# MEGAMOE_COMBINE_FORMAT=16e2m1xbf16 selects the FP4 combine. A slice may start mid-model
# (here 7,8).
NP=8 ./mpi_launch.sh -x MEGAMOE_COMBINE_FORMAT=16e2m1xbf16 ./run.sh config_ctx.yaml --model $DSV4 --layer-indices 7,8 --tokens-per-block 128 --batch-size 64 --seq-len-q 128 --max-seq-len 512 --moe-backend MEGAMOE_CUTEDSL --balance-method NotModified
NP=8 ./mpi_launch.sh -x MEGAMOE_COMBINE_FORMAT=16e2m1xbf16 ./run.sh config_ctx.yaml --model $DSV4 --layer-indices 7,8 --tokens-per-block 128 --batch-size 64 --seq-len-q 128 --max-seq-len 512 --moe-backend MEGAMOE_CUTEDSL --balance-method NotModified --moe-load-balancer eplb_per_layer_dynamic.yaml
NP=8 ./mpi_launch.sh -x MEGAMOE_COMBINE_FORMAT=16e2m1xbf16 -x ENABLE_PERFECT_ROUTER=expert_ids ./run.sh config_ctx.yaml --model $DSV4 --layer-indices 7,8 --tokens-per-block 128 --batch-size 64 --seq-len-q 128 --max-seq-len 512 --moe-backend MEGAMOE_CUTEDSL --balance-method NotModified
# with eplb_per_layer_dynamic.yaml holding:
#   mode: per_layer_dynamic
#   num_slots: 408
# Per-layer dynamic EPLB runs without CUDA graphs only, and online standard EPLB is not
# supported on a layer slice; the runner rejects both.
# To replay the routing of an end-to-end run, add --replay-file-path (see "Performance
# alignment" below) to the first two arms only. Both arms record and replay expert IDs, so
# one recording, for example made with the load balancer off, drives both. Replay overrides
# the expert IDs that ENABLE_PERFECT_ROUTER=expert_ids substitutes, so run the third arm
# without it; run.py rejects that combination. Replay with MEGAMOE_CUTEDSL and the CTX
# phase is untested.
# Without replay every timed iteration reruns the same inputs, so the per-layer dynamic arm
# plans the same placement each time: after warmup its helper slots already hold the planned
# experts and the copies are skipped. That arm then times HALO-Q and the plan sync with
# almost no helper copies, a best case. Run this arm with replay to include the copies;
# compare the per-layer dynamic and balanced arms end to end.

# Run Kimi K3.1 (modeling_v2 target, engine backend, see "Engine backend" below): the first 4
# layers at the serving tep8 recipe, batch sizes 1-8 and KV 1k/8k in one run; set
# llm_args.speculative_config.speculative_model in the config to the DFlash2 drafter checkpoint
# first. K3.1 needs at least 4 layers (layer 3 is the first MLA layer, which DSA requires).
NP=8 ./mpi_launch.sh ./run.sh config_gen_k31_engine.yaml --model $K31
# Layers 4..7 = the difference of this run and the one above
NP=8 ./mpi_launch.sh ./run.sh config_gen_k31_engine.yaml --model $K31 --layer-indices 0,1,2,3,4,5,6,7
# Kimi K3.1 MXFP4 on GB300 (SM103): the tep8 perf target over 2 nodes, the drafter path set in the config
NP=8 ./mpi_launch.sh ./run.sh config_gen_k31_mxfp4_engine.yaml --model $K31_MXFP4

# DeepSeek-V4.1-Flash-1017-NVFP4 on GB300. DSV41 points at the local checkpoint on each rank.
NP=4 ./mpi_launch.sh ./run.sh config_gen_dsv41_engine.yaml --model "$DSV41"
NP=4 ./mpi_launch.sh ./run.sh config_gen_dsv41_engine.yaml --model "$DSV41" --layer-indices 0,1,2,3
NP=4 ./mpi_launch.sh ./run.sh config_gen_dsv41_engine.yaml --model "$DSV41" --layer-indices "$(seq -s, 0 24)"
NP=4 ./mpi_launch.sh ./run.sh config_ctx_dsv41_engine.yaml --model "$DSV41"
NP=8 ./mpi_launch.sh ./run.sh config_gen_dsv41_tep8_dspark_engine.yaml --model "$DSV41"

# Run with DeepEP A2A
NP=4 ./mpi_launch.sh -x TRTLLM_FORCE_COMM_METHOD=DEEPEP ./run.sh config_ctx.yaml --moe-backend CUTEDSL
NP=4 ./mpi_launch.sh -x TRTLLM_FORCE_COMM_METHOD=DEEPEP ./run.sh config_gen.yaml --moe-backend CUTEDSL

# Run with imbalanced ranks: in addition to activating all experts, the specified ratio of tokens is sent to rank 0
# Note: if balance ratio is 0, the "activate all experts" behavior is not applied
NP=4 ./mpi_launch.sh ./run.sh config_ctx.yaml --balance-method ImbalancedRanks --balance-ratio 0.5
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml --balance-method ImbalancedRanks --balance-ratio 0.5

# Run with imbalanced experts and balanced ranks: in addition to activating all experts, the specified ratio of tokens is sent to the front experts on each rank
NP=4 ./mpi_launch.sh ./run.sh config_ctx.yaml --balance-method ImbalancedExperts --balance-ratio 0.5
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml --balance-method ImbalancedExperts --balance-ratio 0.5
```

### Engine backend

A modeling_v2 target (Kimi K3.1 on SM107, for example) runs its layers as one forward over its own caches and metadata, so `model.model.layers[i]` does not exist. For such models `--backend engine` builds the first N layers through the serving executor and runs a generation or prefill step; `--backend auto` (the default) picks it where a modeling_v2 target is built: `modeling_v2: require` in `llm_args` on a routed architecture, or an architecture with no built-in model (K3.1); built-in models stay on the layers backend. The run flow, the CLI and the output stay the same.

- **Weights:** `load_format` defaults to `AUTO` here: modeling_v2 targets (K3.1 among them) prepare their decode weights while loading the checkpoint, so a `DUMMY` build fails at the first forward.
- **Layers:** `layer_indices` must be `0..N-1`. The config, the checkpoint and the ModelOpt per-layer quantization config are cut to the first N layers while the model loads, and nothing else is built. A window `[a, b)` is the difference of two runs.
- **Serving settings:** the executor is built from `TorchLlmArgs` derived from the options above (parallelism, `max_batch_size`, `max_seq_len`, `kv_cache_dtype`, …) and merged with `llm_args` (a mapping in the config file, or `--llm-args <yaml>`). Speculative decoding, sparse attention and MoE backend come from there, as in serving.
- **CUDA graphs:** with `use_cuda_graph` the executor captures `batch_size` during its warmup. Each measured step must replay a captured graph, or the run stops: an eager step runs other kernels.
- **Shapes:** In GEN, every request has `seq_len_kv_cache` cached tokens and `seq_len_q` tokens per step (1 + the draft length the speculative config sets). In CTX, every request is a fresh prompt of `seq_len_q` tokens. Disable decode and prefill graphs (`prefill_cuda_graph_backend: disabled`). Use `seq_len_kv_cache: 0`, no drafter and enough sequence capacity for one output token.
- **Data:** every cache pool (KV, indexer, recurrent state) is refilled with the same seeded random bytes before each problem size, and input token ids are seeded random. Use `--align-kv-pages` for repeatable logical history on supported models. A physical pool seed alone does not account for page rotation.
- **Timing:** with graphs, the reported time runs from just before the CUDA graph replay to the end of the step; a second line reports the step including the engine's host-side input preparation. Eager timing spans the engine forward including input preparation.
- **Startup:** the executor's warmup JIT-compiles kernels, autotunes and captures graphs before the first step. Keep `max_num_tokens` at its default (`max(batch_size) * max(seq_len_q)`): the autotuner tunes every bucket up to it, and a serving-sized 8192 adds minutes. Put several `batch_size` / `seq_len_kv_cache` values in one run instead of one run per shape; the graph of each batch size is captured once at startup. To reuse work across runs, point `TLLM_AUTOTUNER_CACHE_PATH` at a file (a per-rank cache is loaded at startup and saved at exit) and keep the JIT caches (`TRTLLM_CACHE_DIR`, `TRITON_CACHE_DIR`, `CUTE_DSL_CACHE_DIR`, a per-rank `DG_JIT_CACHE_DIR`) on persistent storage instead of node-local `/tmp`.
- **Routing:** a target whose route pins the checkpoint's full shape (its layer count) is routed on the original config; the truncated one is built.
- **Targets:** run on Kimi K3.1 NVFP4 SM107, Kimi K3.1 MXFP4 SM103 (tep8), gpt-oss-120b (tp1, tp4 with EP4), DeepSeek-R1-0528 NVFP4 (tp4 with EP4; N ≥ 4), GLM-5.2 NVFP4 SM103 (tep4) and GLM-5.3-Flash NVFP4 tp4. GLM-5.2 needs `kv_cache_config: {enable_block_reuse: true}` in `llm_args`: its warmup takes the cached-KV context path, and this backend turns block reuse off by default. GLM-5.3-Flash FP8 tp4 and NVFP4 SM100 default / MTP-fused build a prefix too (checked by unit tests, not run on GPU); Qwen3.8-Flash-Next needs N ≥ 2.
- **Not supported:** `--scaled-from`, `--balance-method` other than `NotModified`, cached-prefix or chunked CTX measurements.
- **Known gaps:** DFlash2 maps every request of the benchmark batch to the drafter's empty slot, so the drafter part of the step is cheaper than in serving. The benchmark registers a CUDA-graph pre-replay hook, so a model whose Engram hook is fused only when it is the sole hook (`CUDAGraphRunner.fusible_engram_hook`) runs it unfused here.

#### DeepSeek-V4.1 Flash on GB300

The text-only SM103 examples use real checkpoint weights, CSA2, KV manager V2 and
`fp8_ds_mla` (scaled SWA records). The TP4 example splits experts four ways.
Its full 40-layer run includes the vocabulary head. A four-layer prefix exercises
the first Engram and CSA2 owner. A 25-layer prefix also exercises candidate reuse
from layer 20 at layer 24. Prefix differences include any change in dispatch,
routing and fixed overhead. They are estimates of a window's cost.

For two nodes of four GPUs in one NVLink domain, launch one rank per GPU with
the same model path, scripts and environment on both nodes. TEP8 uses attention TP8
and MoE TP4 × EP2. The checkpoint includes a DSpark drafter whose taps at 37–39
require all 40 target layers. Use `seq_len_q: 6` for a five-token proposal.
To profile the target alone, remove `llm_args.speculative_config` and set
`seq_len_q: 1` together. Do not set `--spec-max-draft-len` for this engine.
The initial verification tokens and KV contents are synthetic. The check
validates proposal shape and vocabulary bounds. A step does not measure an
acceptance rate, generated-token throughput or service latency.

Use `--align-kv-pages` with the engine backend to seed each buffer by global layer,
cache role, request ID and logical block. The same history is generated for shared
layers even if the prefix changes pool packing or physical slots rotate. This option requires
GEN, GPU-only KV manager V2 pools, no recurrent state and block reuse disabled.
For speculative decoding it supports the embedded V4.1 DSpark worker with shared
KV, fixed draft width, attention TP and overlap scheduling disabled. Each
generation request uses a distinct live slot. The runner resets draft positions
before each replay of the same synthetic verification step.

### Run with Slurm

> Tips:
> 1. If you have a running Slurm job, you can set the environment variable by running `export SLURM_JOB_ID=<job_id>` and skip Step 1.
> 2. Further, if you have already installed `tensorrt_llm` in the Slurm job, you can also skip Step 2. Just run Step 3 with `export CONTAINER_NAME=<name>` specified. If you don't know the container name, run `export CONTAINER_NAME=$(./slurm_query_container_name.sh)` to get it.

**Step 1:** On the controller node, allocate one or multiple nodes, and export the `SLURM_JOB_ID`:

```bash
export SLURM_JOB_ID=$(NODES=4 TIME=02:00:00 ./slurm_alloc.sh)
```

Please set the variables in `./slurm_alloc.sh` before running.

**Step 2:** Start a container and install `tensorrt_llm`. Run the following command on the controller node:

```bash
./slurm_init_containers.sh
```

This script uses the image recorded in `../../jenkins/current_image_tags.properties`. The image will be downloaded to `../../enroot/` once.

> Tip: If you want to change the image, there is no need to reallocate Slurm jobs. Just start another container by running Step 2 with `export CONTAINER_NAME=<new_name>`, and Step 3 will run in the container specified by the `CONTAINER_NAME` environment variable.

**(Optional) Get an interactive shell**

```bash
NODES=1 NP=1 ./slurm_launch.sh --overlap --pty middleware/exclude_slurm_envs bash
```

The `--overlap` option allows this shell to share the node with other jobs. The middleware enables nested MPI process spawning from within Slurm jobs.

You may compile C++ extensions in the interactive shell:

```bash
cd ../..
export CCACHE_DIR=$(realpath cpp/.ccache)
python3 scripts/build_wheel.py --cuda_architectures native --no-venv --skip_building_wheel -G Ninja --use_ccache --clean
```

**Step 3:** Run benchmarks to generate profiles. Run the following command on the controller node, where `NODES` &le; the number of allocated nodes:

```bash
# Run DeepSeek-R1 NVFP4 with wide EP
NODES=4 NP=16 ./slurm_launch.sh ./run.sh config_gen.yaml --moe-backend CUTEDSL

# Run with TRTLLMGen
NODES=4 NP=16 ./slurm_launch.sh ./run.sh config_gen.yaml --moe-backend TRTLLM

# Run with DeepEPLowLatency
NODES=4 NP=16 TRTLLM_FORCE_COMM_METHOD=DEEPEPLOWLATENCY ./slurm_launch.sh ./run.sh config_gen.yaml --moe-backend CUTEDSL

# You can run 4-GPU and 8-GPU tasks without reallocating the Slurm job
NODES=1 NP=4 ./slurm_launch.sh ./run.sh config_ctx.yaml
NODES=2 NP=8 ./slurm_launch.sh ./run.sh config_gen.yaml
```

### Batched run

By specifying a list for `--batch-size` on the command line (or `batch_size` in the YAML file), the script runs multiple configurations in a single process. This significantly reduces the total runtime because it avoids repeated library initialization and model initialization.

Supported list arguments:
- `--batch-size` (or `batch_size` in YAML)
- `--seq-len-q` (or `seq_len_q` in YAML)
- `--seq-len-kv-cache` (or `seq_len_kv_cache` in YAML)
- `--balance-ratio` (or `balance_ratio` in YAML)

Command-line arguments are comma-separated, for example, `--batch-size 1,2,4`. Values in the YAML file are lists, for example, `batch_size: [1, 2, 4]`.

Run with OpenMPI:

```bash
NP=4 ./mpi_launch.sh ./run.sh config_ctx.yaml --batch-size 1,2,4 --seq-len-q 1024,8192
NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml --scaled-from 16 --moe-backend CUTEDSL --batch-size 32,64,128,256,512 --seq-len-q 1,2,3,4
```

## Parse profiles

Run the following command in the container:

```bash
# Parse the profile at the default directory
python3 parse.py --world-size 4

# Specify the file path
python3 parse.py --file-path profiles/report_np4_rank0.nsys-rep
python3 parse.py --profile-dir ./profiles --world-size 4 --rank 0

# Parse a specific module. The module must appear exactly once in each run.
python3 parse.py --world-size 4 --module MoE
```

You will receive four reports, each containing kernel timing statistics grouped by module:
1. A printed report on stdout
2. A CSV report at `profiles/report_np4_rank0.csv`
3. An HTML report at `profiles/report_np4_rank0.html`
4. A JSON report at `profiles/report_np4_rank0.json` (for correlation analysis)

## Performance alignment between end-to-end performance and layer-wise benchmarks

A complete example can be found in `sample_performance_alignment.sh`. Below is an overview of the main steps.

```text
       E2E (trtllm-bench / trtllm-serve)                  Layer-wise (run.py)
       ─────────────────────────────────                  ───────────────────

  Step 1: COLLECT mode, with CUDA Graphs ──► calibration_data.json ──┐
            │                                                        │
            ▼                                                        ▼
       report_e2e_collect_rank<K>.nsys-rep              Step 3: run.py --replay-file-path
            │                                                        │
            │                                                        ▼
  Step 2: MARK mode, eager (no graphs)                report_np<N>_rank<K>.nsys-rep
            │                                                        │
            ▼                                                        │
       report_e2e_mark_rank<K>.nsys-rep                              │
            │                                                        │
            ▼                                                        ▼
  Step 4: parse_e2e.py ────────► JSON      Step 4: parse.py ───────► JSON
                                   |                 |
                                   ▼                 ▼
                                  Step 5: correlation.py
                                                │
                                                ▼
                                         correlation.html
```

Two E2E traces are required because the two pieces of information cannot be captured together: routing data must come from the CUDA Graphs run (the production execution path), while iteration- and layer-level NVTX boundaries are only visible in the eager run (NVTX ranges are not re-emitted on graph replay). All three runs (both E2E captures and the layer-wise replay) must share `TLLM_AUTOTUNER_CACHE_PATH` so the same kernel tactics are selected.

1. Run end-to-end serving in **COLLECT** mode and capture nsys profiles. This step generates a calibration file.

   Requirements:

   1. Add the following fields to `config.yaml`.

      ```yaml
      layer_wise_benchmarks_config:
          calibration_mode: COLLECT
          calibration_file_path: profiles/calibration_data.json
      ```

   2. Set `TLLM_PROFILE_START_STOP` to a range that captures some iterations (typically tens of iterations) of the GEN phase. Ensure that every iteration has the same batch size. Capture 5 extra iterations at the beginning, because the first 5 iterations are treated as warm-ups and will be dropped by the parser by default. Calibration data is collected for the iterations `[start, stop)`, i.e. the stop iteration itself is not collected.

   3. Capture per-rank nsys profiles; each rank should produce a separate file.

      Place `nsys profile` after `mpirun` or `srun`. To minimize profiling overhead and file size, there is no need to capture samples or GPU metrics.

      Trace the whole process instead of gating the collection with `-c cudaProfilerApi`: recent nsys versions export kernels launched by CUDA graphs that were instantiated before the capture range opened without runtime correlation, which breaks `parse_e2e.py`, and stopping the collection mid-run can hang the executor (the engine captures its CUDA graphs during warmup, before any capture range can open). `parse_e2e.py` selects the analyzed iterations via `--start-iter`/`--stop-iter` instead.

      If you use `trtllm-serve` or `trtllm-bench`, use the following command order. If you use `examples/disaggregated/slurm/benchmark/submit.py`, setting `gen_profile_range` is sufficient.

      ```bash
      NP=$NP ./mpi_launch.sh middleware/mpi_env_from_ompi \
      nsys profile \
          -t "${NSYS_CUDA_TRACE_MODE:-cuda-sw},nvtx" -s none \
          --cpuctxsw none --cuda-event-trace false \
          --cuda-graph-trace node \
          -o profiles/report_e2e_collect_rank%q{RANK}.nsys-rep \
          --force-overwrite true \
      trtllm-llmapi-launch \
      trtllm-bench \
          --model ...
      ```

   4. For more accurate results, set the same `TLLM_AUTOTUNER_CACHE_PATH` for all steps. The autotuner cache file should be generated in Step 1 and reused in Steps 2 and 3.

2. If the end-to-end serving uses CUDA Graphs, run Step 1 again in **MARK** mode without CUDA Graphs and capture nsys profiles.

   The differences from Step 1 are as follows:

   1. Add the following fields to `config.yaml`.

      ```yaml
      cuda_graph_config: null
      layer_wise_benchmarks_config:
          calibration_mode: MARK
      ```

   2. Change the paths of profiles. The recommended argument is `-o profiles/report_e2e_mark_rank%q{RANK}.nsys-rep`.

3. Run layer-wise benchmarks with the calibration file obtained by Step 1.

   ```bash
   NP=4 ./mpi_launch.sh ./run.sh config_gen.yaml \
       --model "$LLM_MODELS_ROOT/DeepSeek-R1/DeepSeek-R1-0528-FP4-v2" \
       --load-format AUTO \
       --layer-indices 5,6,7 \
       --batch-size 32 \
       --seq-len-q 1 \
       --seq-len-kv-cache 2090 \
       --balance-method NotModified \
       --replay-file-path profiles/calibration_data.json \
       --replay-start-iter 47 \
       --replay-stop-iter 66
   ```

   Argument explanations:

   | Argument/Parameter | Explanation |
   | ------------------ | ----------- |
   | `NP=4` | Should match the end-to-end run. |
   | `--load-format AUTO` | Instructs the benchmark to load model weights instead of using random weights. |
   | `--layer-indices 5,6,7` | A list of contiguous layers to calibrate. |
   | `--batch-size 32` | Should match the end-to-end run. |
   | `--seq-len-q 1` | Should match (1 + MTP) of the end-to-end run. |
   | `--seq-len-kv-cache 2090` | An estimate of the average context length for the captured iterations. The first 5 iterations should be excluded from this estimate because they will be dropped by the parser. |
   | `--replay-file-path` | The calibration file obtained from Step 1. |
   | `--replay-start-iter` and `--replay-stop-iter` | Both inclusive. The calibration file contains the end-to-end `TLLM_PROFILE_START_STOP` iterations `[start, stop)`. Do not replay the first 5 iterations because they will be dropped by the parser. |

4. Parse end-to-end profiles with `parse_e2e.py`, and parse layer-wise benchmarks profiles with `parse.py`.

   ```bash
   seq 0 $((NP - 1)) | xargs -I% python3 parse_e2e.py \
       --eager-trace profiles/report_e2e_mark_rank%.nsys-rep \
       --graph-trace profiles/report_e2e_collect_rank%.nsys-rep \
       --layer-indices 5,6,7 \
       --warmup-times 5 \
       --start-iter 42 \
       --stop-iter 66 \
       -o profiles/report_e2e_collect_rank%.json
   seq 0 $((NP - 1)) | xargs -I% python3 parse.py \
       --world-size $NP \
       --rank %
   ```

5. Run `correlation.py` to generate the correlation report.

   ```bash
   python3 correlation.py \
       --reference profiles/report_e2e_collect_rank0.json \
       $(seq 1 $((NP - 1)) | xargs -I% echo "--target profiles/report_e2e_collect_rank%.json") \
       $(seq 0 $((NP - 1)) | xargs -I% echo "--target profiles/report_np${NP}_rank%.json") \
       -o profiles/correlation.html
   ```

   The report can be found at `profiles/correlation.html`.

Limitations:

1. Pipeline parallelism is not supported.
2. Only the CUTEDSL, CUTLASS, DEEPGEMM and TRTLLM MoE backends are supported.
3. Only tested with the GEN phase and attention DP.

## Developer utilities

1. Reduce startup time when debugging a model
   1. Set autotuner cache, prune autotuner tactics, or disable autotuner
      1. Set autotuner cache: set the `TLLM_AUTOTUNER_CACHE_PATH=autotuner_cache/cache` environment variable. Use this at your own risk; you may need to delete the cache if `NP` changes or the code changes
      2. Prune CuTe DSL GEMM/BMM autotuner sweep with nvMatmulHeuristics: add the `--enable-autotuner-nvmmh` option
      3. Disable autotuner: add the `--no-enable-autotuner` option
   2. Disable nsys profiling: set the `PROFILE=0` environment variable
2. Capture more information
   1. Enable GPU metrics: set the `GPU_METRICS=1` environment variable
   2. Enable backtrace: set the `BACKTRACE=1` environment variable
3. Select the CUDA tracing mode

   `run.sh` and `sample_performance_alignment.sh` use software CUDA tracing
   (`cuda-sw`) by default. Software tracing preserves CUDA graphs and
   per-kernel/NVTX events, but can add profiling overhead.
   Set `NSYS_CUDA_TRACE_MODE=cuda` to opt into Nsight's default mode, which uses
   lower-overhead hardware tracing on supported GPUs.
   Use the same tracing mode for end-to-end captures correlated with these profiles.

## Troubleshooting

1. Error `no MoE implementation can serve this layer` or `fp8 blockscale gemm only support Hopper` on Blackwell.

   The default MoE backend "CUTLASS" does not support FP8 weights. Please choose the same MoE backend as your end-to-end config. A typical solution is to add the `--moe-backend DEEPGEMM` (or `TRTLLM`, `CUTEDSL`) option. The prefill runner that GEN builds to fill the KV cache needs no option: `--moe-backend-for-prefill` defaults to `AUTO`, which resolves a backend for the checkpoint and GPU.

2. Error `huggingface_hub.errors.HfHubHTTPError: 429 Client Error: Too Many Requests for url: https://huggingface.co/nvidia/DeepSeek-R1-0528-FP4-v2/resolve/main/config.json`.

   Please use a local model through the `--model` option, or follow Hugging Face's instructions: "We had to rate limit your IP. To continue using our service, create a HF account or login to your existing account, and make sure you pass a HF_TOKEN if you're using the API."

3. Error `Routing results are not replaced` with a MoE backend that routes inside the kernel.

   `--balance-method` overrides routing in Python, so it needs the top-k to be computed outside the MoE kernel. Under attention DP that is always the case; with `--no-enable-attention-dp` the top-k can be fused into the kernel instead. Either add `-x TLLM_TRTLLMGEN_FORCE_SEPARATED_ROUTING=1` or set `--balance-method NotModified`.

4. Error `Kimi K3 needs --spec-max-draft-len N for seq_len_q N+1`.

   Kimi K3's multi-token verify path reads speculative KDA state buffers that the cache manager only allocates when it is built with a speculative config. Add `--spec-max-draft-len` equal to `seq_len_q - 1`. Note that the harness has no sampler, so no draft is ever accepted and the result is the zero-acceptance corner of the verify kernel, not a steady-state number.

5. Error `AttributeError: 'KimiLinearConfig' object has no attribute 'n_routed_experts'` with `--scaled-from`.

   Weak scaling rewrites `n_routed_experts`, which Kimi K3's config does not have (it uses `num_experts`). `--scaled-from` is not supported for this model.

6. Numbers look plausible but a factor of ~10 too slow on a hybrid model.

   Several model fast paths fall back silently. Check these lines in the rank-0 log:

   - `KDA kernel dispatch: prefill=optimized decode=optimized verify=optimized`
   - `fused prefill/decode/verify projections on <N> KDA layers` — `N` must equal the number of KDA layers in `--layer-indices`; `0` means every KDA layer is running the reference path (~70 us/layer of glue around a ~5 us kernel)
   - `Mamba Cache (kda-replay) is allocated` — only with `--spec-max-draft-len`; without it the legacy per-step verify buffers are used instead

   For reference, Kimi K3 on 4 GPUs (DEP4, one GB200 node) with `--layer-indices 4,5,6,7` and `--load-format DUMMY` runs ~60 ms per CTX iteration at `--batch-size 1 --seq-len-q 8193`, and ~4.2 ms per GEN iteration at `--batch-size 32 --seq-len-q 4 --seq-len-kv-cache 8193 --spec-max-draft-len 3`.

7. Error `DeepseekV4CacheManager requires tokens_per_block in [128, 256]` or `add_dummy_requests could not allocate KV cache` with DeepSeek-V4.

   The DeepSeek-V4 cache manager only takes 128- or 256-token blocks, while the config files set `tokens_per_block: 32`. It also splits the KV cache budget across several pools, so it needs 3x the default headroom to register every dummy request. Add `--tokens-per-block 128 --kv-pool-headroom 3`.
