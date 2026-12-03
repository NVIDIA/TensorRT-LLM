<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# HALO-Q context throughput on GB200

This opt-in run measures offline DeepSeek-V4-Pro **NVFP4** prefill on four
4-GPU GB200 nodes in one NVLink multicast domain. It exercises the default
HALO-Q planner with two helper slots per rank, an 8,192-token prefill graph
and 12,288 requests in flight. Each request produces one output token, so
output tokens/s/GPU equals requests/s/GPU. [Original benchmark](https://github.com/NVIDIA/TensorRT-LLM/pull/21373)

Use two immutable TensorRT-LLM image builds on the same nodes, one known
good and one under test. Set `REFERENCE_IMAGE` and `CANDIDATE_IMAGE` to the
Slurm container image paths or digests, `REFERENCE_ID` and `CANDIDATE_ID` to
their commits or image digests, and `RESULTS` to a new directory on a shared
volume. Start at the repository root. The default workload uses the train
and test questions from GSM8K, repeated 64 times. Prepare it once with
PyArrow and Hugging Face Tokenizers, or place an alternative one-token
`trtllm-bench` JSONL dataset in the results directory and set `DATASET` to it.

```bash
set -euo pipefail
RECIPE="$PWD/examples/models/core/deepseek_v4/halo_q_benchmark"
MODEL="$LLM_MODELS_ROOT/DeepSeek-V4-Pro-NVFP4"
mkdir -p "$RESULTS"
RESULTS=$(realpath "$RESULTS")
DATASET="$RESULTS/gsm8k.jsonl"
python3 "$RECIPE/benchmark.py" prepare "$MODEL" \
  "$LLM_MODELS_ROOT/datasets/openai/gsm8k/main" "$DATASET"
```

Run three pairs in the four-node allocation. Each build searches for tactics
during warmup. Both builds use the same dataset, checkpoint, configuration
and GPU nodes within each pair.

```bash
export CUDA_SCALE_LAUNCH_QUEUES=4x MEGAMOE_TACTIC_AUTOTUNE=1
export MEGAMOE_COMBINE_FORMAT=16e2m1xbf16 TRTLLM_WORKER_DISABLE_GC=1 TRTLLM_PROXY_BATCH_REQUESTS=1
unset TLLM_AUTOTUNER_CACHE_PATH ENABLE_PERFECT_ROUTER PYTHONPATH
measure() {
  srun --nodes=4 --ntasks=16 --ntasks-per-node=4 --mpi=pmix --kill-on-bad-exit=1 \
    --container-image="$1" --container-workdir=/tmp \
    --container-mounts="$RECIPE:$RECIPE:ro,$MODEL:$MODEL:ro,$RESULTS:$RESULTS" \
    trtllm-llmapi-launch python3 "$RECIPE/benchmark.py" measure \
    "$MODEL" "$DATASET" "$RESULTS/$3" --build-id "$2"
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
  --candidate "$RESULTS"/candidate-{1,2,3}
```

By default the comparison reports the throughput change and accepts one or more
matched pairs. To gate on performance, calibrate an acceptable drop using repeated
runs of the known-good build, then pass `--max-drop-pct` with that percentage and
at least three pairs. A median drop beyond the budget fails the check. Incomplete
or mismatched measurements are errors in both modes.
