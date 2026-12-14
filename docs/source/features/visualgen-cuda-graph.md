# VisualGen CUDA Graphs (Beta)

```{note}
This feature is in **beta** stage. APIs, supported models, and optimization options are actively evolving and may change in future releases.
```

- [Overview](#overview)
- [Configuration](#configuration)
- [Capture Scope](#capture-scope)
- [Graph Keys](#graph-keys)
- [Extra Keys](#extra-keys)
- [Capture and Replay](#capture-and-replay)
- [Implementation Notes](#implementation-notes)

## Overview

VisualGen CUDA graphs reduce Python and CUDA launch overhead during the denoising loop by capturing transformer forward calls and replaying them for later denoising steps with compatible inputs.

This is separate from LLM generation-only CUDA graphs and from the PyTorch backend's torch.compile / Piecewise CUDA Graph flow. VisualGen pipelines have their own `CUDAGraphRunner` because diffusion inference has a different execution shape: a fixed denoising loop, model-specific transformer inputs, optional cache acceleration, and optional multi-component pipelines.

## Configuration

CUDA graph capture is controlled by `VisualGenArgs.cuda_graph_config`:

```yaml
cuda_graph_config:
  enable: true
```

The public option is intentionally small. Warmup shapes are configured through `CompilationConfig`, which is shared with torch.compile warmup.

## Capture Scope

VisualGen captures transformer component forward calls, not the full pipeline.

Captured:

- `transformer.forward` for the primary diffusion transformer.
- Additional transformer components such as `transformer_2` when a pipeline has multiple transformer stages.

Not captured:

- Prompt encoding.
- Scheduler step logic.
- VAE decode.
- Python-side denoising-loop control flow.
- TeaCache cache-hit decisions.

TeaCache wraps on top of the CUDA graph wrapper. When TeaCache decides a step must compute, it calls the graphed transformer forward. When TeaCache skips a step, no transformer graph replay is needed for that step.

With Cache-DiT, FLUX.1 and FLUX.2 capture each transformer block as its own graph instead of `transformer.forward`, so Cache-DiT decides which blocks run between replays. Other pipelines keep the whole-forward graph, which freezes one cache decision: Cache-DiT then caches nothing, and a warning is logged.

## Graph Keys

Each captured graph is stored under a graph key. The default key contains tensor shapes from the wrapped `model.forward` arguments and keyword arguments.

A graph key is a tuple of named key parts. Shape key parts are derived by the runner, for example `("hidden_states", (1, 4096, 3072))`. Extra key parts can be registered by the model when a non-shape forward input changes graph-visible behavior.

This separation matters because tensor shapes alone are not always enough. If two forwards have the same shapes but different graph-visible behavior, they must not share a captured graph.

## Extra Keys

Models add non-shape graph-key contributors through `BaseDiffusionModel.register_cuda_graph_extra_key_fns()`. The hook receives the model's `CUDAGraphRunner`, or a `ModelForwardContext` with per-block graphs; implementations call its `register_extra_key_fn(name, fn)` to register a named callback.

During key construction, the runner calls each registered callback with the same `*args` and `**kwargs` passed to the wrapped `model.forward`. If the callback returns a non-`None` hashable value, the runner appends `(name, value)` to the graph key. If it returns `None`, that key part is omitted for the current call.

Use an extra key when a forward input affects captured kernels or control flow but is not already represented by tensor shapes. For example, [Skip Softmax Attention](visualgen-sparse-attention.md) can require separate CUDA graphs across its dense and sparse phases even when tensor shapes are identical. The base `BaseDiffusionModel` implementation registers a callback through `runner.register_extra_key_fn(...)` for this case.

Subclasses can override `register_cuda_graph_extra_key_fns()` to add model-specific contributors. They should call `super()` unless they intentionally replace the shared registrations. This changes graph capture partitioning without exposing internal CUDA graph keys as public model-forward arguments.

## Capture and Replay

Linear `ignore_steps` uses a separate graph runner for each Transformer instance.
Attention `ignore_steps` adds the attention quantization state to the graph key.
Warmup covers the configured combinations.

Whole-forward capture is lazy:

1. On the first call with a new graph key, VisualGen runs a short warmup, captures a CUDA graph, and stores static input buffers for that key.
2. On later calls with the same key, VisualGen copies new tensor values into the static buffers in place and replays the captured graph.
3. On a call with a different key, VisualGen captures a separate graph.

This means the first denoising step for a new shape or phase pays capture cost. Later matching steps replay the graph.

Per-block graphs are captured only during warmup, or during the first request when warmup is disabled. A request whose block inputs warmup did not produce, such as another resolution, `n > 1`, a non-default `max_sequence_length` or a FLUX.2 edit, runs those blocks without graphs and logs a warning.

When a pipeline has multiple transformer components that do not execute concurrently, VisualGen can share a CUDA graph memory pool across their runners so graph memory can be reused between components.

## Implementation Notes

The base runner is implemented in `tensorrt_llm/_torch/visual_gen/cuda_graph_runner.py`. Model components can participate by overriding or extending `BaseDiffusionModel.register_cuda_graph_extra_key_fns()` when they need model-specific graph-key behavior.

Most VisualGen models use the base runner, which understands flat tensor arguments. LTX-2 uses a model-specific runner because its transformer forward accepts `Modality` dataclasses and other structured inputs that need custom keying, cloning, and replay copying. The multi-camera Cosmos3 pipeline (Cosmos3-Nano-Transfer-Auto) uses `Cosmos3MultiviewCUDAGraphRunner`, which keeps at most `MAX_GRAPHS` (4) graphs per transformer runner (Linear `quant_config.ignore_steps` adds a separate BF16 runner, so one rank can keep eight) and, after each successful capture beyond that, evicts the least recently used graph with the device constants only it reads; the pipeline refuses CUDA graphs with the `FLASHINFER` attention backend and with CFG parallelism (`cfg_size: 2`), and allows them with Ulysses parallelism alone. Its graph key includes the tensor shapes (camera count, resolution, frame count), the camera ids, each camera's caption length, the conditioning frames (set by the mode), whether a control video is given, the fps, the checkpoint's multi-camera attention policy and, when configured, the step precision, attention quantization and sparse-attention phase; each new key costs two eager forwards plus a capture on its first step, and a replay saves about 0.3-1.2% of a step, so multi-camera graphs suit workloads that repeat the same key. The causal Cosmos3-Nano-Sim-Auto pipeline uses the same runner with up to eight graphs: a chunk forward is keyed on its chunk layout and on the rolling memory buffers it reads in place (kept between requests of the same size), each replay copies in the chunk's rotary table, and the capture of a forward that writes the memory restores the memory rows that its eager warmup forwards overwrote.

Model authors should add an extra key function or a custom runner whenever non-shape forward inputs affect graph-visible execution. Otherwise, CUDA graph replay may reuse a graph captured for incompatible behavior.
