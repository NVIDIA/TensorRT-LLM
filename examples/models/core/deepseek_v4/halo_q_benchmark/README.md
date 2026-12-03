<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# HALO-Q context throughput on GB200

This opt-in run measures offline DeepSeek-V4-Pro **NVFP4** prefill on four
4-GPU GB200 nodes in one NVLink multicast domain. Each rank has 24 home
experts and two helper slots. The configuration uses the default HALO-Q
planner, which also works on builds predating the planner selector. The
8,192-token prefill graph serves real
short GSM8K prompts, with one output token per request and 12,288 requests
in flight. Output tokens/s/GPU therefore equals requests/s/GPU. The workload
comes from [PR #21373](https://github.com/NVIDIA/TensorRT-LLM/pull/21373).

Use two immutable TensorRT-LLM image builds on the same nodes, one known
good and one under test. Set `REFERENCE_IMAGE` and `CANDIDATE_IMAGE` to the
Slurm container image paths or digests, `REFERENCE_ID` and `CANDIDATE_ID` to
their commits or image digests, and `RESULTS` to a new directory on a shared
volume. Start at the repository root. Prepare the input once with PyArrow and
Hugging Face Tokenizers installed. The two original GSM8K main split parquet
files and the NVFP4 model must be available locally.

```bash
set -euo pipefail
RECIPE="$PWD/examples/models/core/deepseek_v4/halo_q_benchmark"
MODEL="$LLM_MODELS_ROOT/DeepSeek-V4-Pro-NVFP4"
mkdir -p "$RESULTS"
RESULTS=$(realpath "$RESULTS")
python3 "$RECIPE/benchmark.py" prepare "$MODEL" \
  "$LLM_MODELS_ROOT/datasets/openai/gsm8k/main" "$RESULTS/gsm8k.jsonl"
```

In the four-node allocation, run three pairs. Both builds use the same
input, configuration, GPU nodes and automatic tactic search. Clearing the
persistent tactic cache setting lets each fresh process exercise its own
profiling inputs during warmup. The code and data mounts below allow the
installed wheel in each image to supply the runtime.

```bash
export CUDA_SCALE_LAUNCH_QUEUES=4x MEGAMOE_TACTIC_AUTOTUNE=1
export MEGAMOE_COMBINE_FORMAT=16e2m1xbf16 TRTLLM_WORKER_DISABLE_GC=1 TRTLLM_PROXY_BATCH_REQUESTS=1
unset TLLM_AUTOTUNER_CACHE_PATH ENABLE_PERFECT_ROUTER PYTHONPATH
measure() {
  srun --nodes=4 --ntasks=16 --ntasks-per-node=4 --mpi=pmix --kill-on-bad-exit=1 \
    --container-image="$1" --container-workdir=/tmp \
    --container-mounts="$RECIPE:$RECIPE:ro,$MODEL:$MODEL:ro,$RESULTS:$RESULTS" \
    trtllm-llmapi-launch python3 "$RECIPE/benchmark.py" measure \
    "$MODEL" "$RESULTS/gsm8k.jsonl" "$RESULTS/$3" --build-id "$2"
}
for pair in 1 2 3; do
  if [[ $pair == 2 ]]; then
    measure "$CANDIDATE_IMAGE" "$CANDIDATE_ID" "candidate-$pair"
    measure "$REFERENCE_IMAGE" "$REFERENCE_ID" "reference-$pair"
  else
    measure "$REFERENCE_IMAGE" "$REFERENCE_ID" "reference-$pair"
    measure "$CANDIDATE_IMAGE" "$CANDIDATE_ID" "candidate-$pair"
  fi
done
python3 "$RECIPE/benchmark.py" compare --reference "$RESULTS"/reference-{1,2,3} \
  --candidate "$RESULTS"/candidate-{1,2,3} --max-drop-pct "$MAX_DROP_PCT"
```

Choose `MAX_DROP_PCT` from repeated known-good versus known-good runs on the
target system and the slowdown the lane should catch. The comparison exits
nonzero if the median paired throughput ratio falls below that budget or a
run is incomplete or mismatched. Each measurement creates a new directory.
Keep the reports and build IDs for review. The historical PR used a separate
Blackwell MegaMoE kernel change and precomputed tactic caches, so establish
the reference on the builds and tuning policy used here.
