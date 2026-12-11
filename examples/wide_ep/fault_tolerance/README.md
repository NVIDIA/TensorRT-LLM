# Wide-EP Fault Tolerance Failover Benchmark

This directory provides a self-contained multi-node fault-injection and failover
benchmark harness for Wide Expert Parallelism (Wide-EP) fault-tolerant serving
in TensorRT-LLM.

## Files

| File | Role |
|---|---|
| `config_deepseek_r1_ft.yaml` | Reference DEP16 serving configuration for DeepSeek-R1 FP4 with `enable_wide_ep_fault_tolerance: true` |
| `run_slurm_failover.sh` | Parameterized Slurm launcher that starts one `_llmapi_node_supervisor` per node, runs the fault injector loop, and drives `failover_benchmark.py` |
| `failover_benchmark.py` | Benchmark driver supporting `matrix` (closed-loop failure/rejoin cycles) and `openloop` (continuous Poisson traffic with scripted cascading faults) |
| `stream_client.py` | Strict SSE wrapper around `tensorrt_llm.serve.scripts.benchmark_serving` that records per-chunk timestamps and flags HTTP errors, SSE error events, or truncated streams |
| `inject_fault.py` | Local-node fault injector supporting `crash` (`SIGKILL` rank), `hang` (`SIGSTOP` rank), and `node` (`SIGKILL` all local ranks while keeping the supervisor alive) |

## Prerequisites

1. A multi-node NVLink Slurm cluster (for example, 4× GB200 NVL72 nodes with
   `--segment=4` and IMEX enabled).
2. A TensorRT-LLM container image built from the Wide-EP fault tolerance branch.
3. A supported MoE model checkpoint accessible from all nodes (for example,
   DeepSeek-R1 FP4).

## Quick Start

Submit a 4-node closed-loop failover matrix (`crash`, `node`, `hang`):

```bash
sbatch -N 4 --gpus-per-node=4 --segment=4 --time=01:30:00 \
  --export=ALL,CONTAINER_IMAGE=/path/to/trtllm.sqsh,MODEL_DIR=/path/to/DeepSeek-R1-FP4 \
  examples/wide_ep/fault_tolerance/run_slurm_failover.sh
```

Run a quick 1-kill smoke check (`crash` + `node`):

```bash
sbatch -N 4 --gpus-per-node=4 --segment=4 --time=00:45:00 \
  --export=ALL,CONTAINER_IMAGE=/path/to/trtllm.sqsh,MODEL_DIR=/path/to/DeepSeek-R1-FP4,EXTRA_DRIVER_ARGS="--kinds crash,node --kills 1 --settle-s 60 --cycle-s 300" \
  examples/wide_ep/fault_tolerance/run_slurm_failover.sh
```

Run an open-loop Poisson load test with cascading faults:

```bash
sbatch -N 4 --gpus-per-node=4 --segment=4 --time=01:30:00 \
  --export=ALL,CONTAINER_IMAGE=/path/to/trtllm.sqsh,MODEL_DIR=/path/to/DeepSeek-R1-FP4,MODE=openloop \
  examples/wide_ep/fault_tolerance/run_slurm_failover.sh
```

## Readout (`results/summary.json`)

For each injected fault, `failover_benchmark.py` records:

- **`failed` / `total` and `streamed_continued_full`**: client-visible request
  survival across the fault (including requests already mid-stream at kill time).
- **`kill_to_commit_s`**: time from signal delivery to the authority committing
  the degraded membership generation.
- **`outage_s` and `kill_to_first_token_s`**: longest inter-chunk serving gap
  across all active streams around the fault.
- **`phases_degraded`**: median per-rank breakdown of the restore path parsed
  from server logs (`quiesce`, `communicators`, `remap`, `load_experts`, `kv_cache`,
  `resume`).
- **`commit_to_rejoin_s` and `rejoin_pause_s`**: time until restarted ranks
  rejoin active serving and the client-visible pause during admission.
- **`healthy_tok_s` vs. `degraded_tok_s`** (in `matrix` mode) or
  **`backlog_drain_s`** (in `openloop` mode).
