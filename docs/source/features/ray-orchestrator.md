# Ray Orchestrator

## Motivation
The **Ray orchestrator** uses [Ray](https://docs.ray.io/en/latest/index.html) instead of MPI to manage workers for single- and multi-node inference. It’s a first step toward making TensorRT-LLM a better fit for Reinforcement Learning from Human Feedback (RLHF) workflows. For RLHF, Ray can dynamically spawn and reconnect distributed inference actors, each with its own parallelism strategy. MPI remains the default in TensorRT-LLM.


## Basic Usage
To use Ray orchestrator, you need to first install Ray.
```shell
cd examples/ray_orchestrator
pip install -r requirements.txt
```

To run a simple `TP=2` example with a Hugging Face model:

```shell
python llm_inference_distributed_ray.py
```

This example is the same as in `/examples/llm-api`, with the only change being `orchestrator_type="ray"` on `LLM()`. Other examples can be adapted similarly by toggling this flag.


## Features
Currently available:
- Generate text asynchronously (refer to [llm_inference_async_ray.py](source:examples/ray_orchestrator/llm_inference_async_ray.py))
- Multi-node inference (refer to [multi-node README](source:examples/ray_orchestrator/multi_nodes/README.md))
- Disaggregated serving (refer to [disagg README](source:examples/ray_orchestrator/disaggregated/README.md))

*Initial testing has been focused on LLaMA and DeepSeek variants. Please open an Issue if you encounter problems with other models so we can prioritize support.*

## Roadmap
- Performance optimization
- Integration with RLHF frameworks, such as [Verl](https://github.com/volcengine/verl) and [NVIDIA NeMo-RL](https://github.com/NVIDIA-NeMo/RL).

## Weight Refit and CUDA Graphs

`WorkerExtension.update_weights` replaces the weights of a running model. Most models
refresh their weights in place, so their CUDA graphs stay valid.

A refit of an NVFP4 or W4A16 NVFP4 MoE model on the FlashInfer B12x backend moves memory
that the CUDA graphs address. The final `update_weights(None)` call thus releases the
decode and prefill graphs and captures them again. These rules apply to such a model:

- The capture needs all ranks to be idle, because it fills the KV cache with zeros.
- If requests or KV transfers are in flight, batches run without CUDA graphs after the
  refit. An in-flight refit (`drain=False`) at each training step thus keeps decode eager.
- The next refit that finds all ranks idle captures the graphs. To capture them between
  refits, call `WorkerExtension.reset_prefix_cache` on all ranks. This call waits for the
  active requests to finish.
- The capture needs free GPU memory for the graphs. If it fails, `update_weights(None)`
  raises the error. The next refit or `reset_prefix_cache` call tries the capture again.
- Resume all runtime memory before `update_weights(None)`. The call raises an error if
  memory is parked. See [Runtime Memory Checkpointing](sleep-wakeup.md).

A framework that runs the refit hooks itself must do these steps on every rank, in one
control action:

1. Call `finalize_weight_update()`.
2. Call `finish_weight_update()`.
3. Call `engine.refresh_cuda_graphs_after_refit()`. If a previous step fails on a rank,
   call it on that rank with `failed=True`.

## Architecture
This feature introduces new classes such as [RayExecutor](source:tensorrt_llm/llmapi/engine_client/ray_executor.py) and [RayGPUWorker](source:tensorrt_llm/executor/ray/gpu_worker.py) for Ray actor lifecycle management and distributed inference. In Ray mode, collective ops run on [torch.distributed](https://docs.pytorch.org/tutorials/beginner/dist_overview.html) without MPI. We welcome contributions to improve and extend this support.

![Ray orchestrator architecture](https://github.com/NVIDIA/TensorRT-LLM/raw/main/docs/source/media/ray_orchestrator_architecture.jpg)

## Environment Variables

| Variable | Default | Meaning |
|---|---|---|
| `TLLM_DISABLE_MPI` | unset | `1` runs without MPI. The Ray orchestrator sets it on its workers. |
| `TLLM_RAY_FORCE_LOCAL_CLUSTER` | `0` | `1` always starts a new local Ray cluster instead of attaching to an existing one. |
| `TRTLLM_RAY_PER_WORKER_GPUS` | `1.0` | GPUs reserved for each worker actor. A fraction lets several actors share one GPU (colocated use). `ray_placement_config.per_worker_gpu_share` takes precedence. |
| `TRTLLM_RAY_BUNDLE_INDICES` | unset | Comma-separated placement-group bundle indices, one per rank (unique, in range). Must be set from inside a Ray placement group. `ray_placement_config` takes precedence. |
| `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES`, `RAY_DEDUP_LOGS` | set by the orchestrator (`1`, `0`) | Keep Ray from restricting `CUDA_VISIBLE_DEVICES` per worker and from collapsing duplicate log lines across ranks. Export them yourself before `ray start` on a manually launched cluster, as the [multi-node example](source:examples/ray_orchestrator/multi_nodes/run_cluster.sh) does. |
| `TLLM_CUDA_OBJECT_COLLECTIVES` | `1` | Without MPI, small Python-object collectives (attention-DP votes, response gathers) are staged through CUDA tensors on dedicated NCCL communicators. `0` falls back to the gloo CPU backend. Must be identical on every rank. |
| `TLLM_REFIT_DEDUP_MODULES` | `1` | During RL weight refit, each module's refit hook runs once even if a `torch.compile` wrapper exposes it twice. `0` disables this, for bisecting. |
