# Checkpoint Loading

The PyTorch backend provides a flexible and extensible infrastructure for loading model checkpoints from different formats, such as HuggingFace (HF). This system allows you to load models from various sources (e.g., HuggingFace or custom formats) by implementing the required components, such as the checkpoint’s weight loader, mapper, and configuration parser.

## Table of Contents
1. [Overview](#overview)
2. [Core Components](#core-components)
3. [Built-in Checkpoint Formats](#built-in-checkpoint-formats)
4. [Using Checkpoint Loaders](#using-checkpoint-loaders)
5. [Creating Custom Checkpoint Loaders](#creating-custom-checkpoint-loaders)
6. [Checkpoint I/O Policies](#checkpoint-io-policies)
7. [Releasing the Page Cache After Loading](#releasing-the-page-cache-after-loading)
8. [Startup Telemetry](#startup-telemetry)

## Overview

The checkpoint loading design is built around a plugin-like architecture that is separated into four distinct components:

- **Checkpoint Loaders**: Orchestrate the loading process for specific formats
- **Config Loaders**: Handle model configuration parsing and validation
- **Weight Loaders**: Manage the actual loading of model weights from storage into memory
- **Weight Mappers**: Map and transform loaded weights to TensorRT LLM model's definition

This modular design allows for easy extension to support new checkpoint formats while maintaining backward compatibility and performance optimizations. By separating the checkpoint loading components into four different subcomponents, any user can employ any relevant previous work while also introducing their own custom checkpoint-specific components.

If one wishes to support a new checkpoint format, they must implement all four components.
Likewise, if the format shares some components with an already supported framework (e.g., HF), only the custom-specific components need to be implemented.

## Core Components

### BaseCheckpointLoader

The `BaseCheckpointLoader` is the central base interface for all checkpoint loading required operators. It provides a unified API regardless of the underlying checkpoint format. This interface is responsible for holding and exposing all objects required for the loading and parsing process.

**Key Methods:**
- `load_config(checkpoint_dir, **kwargs)`: Loads and returns a `ModelConfig` object
- `load_weights(checkpoint_dir, mapping, **kwargs)`: Loads and returns a dictionary of weights
- `get_initialized_weight_mapper(model, config)`: Returns a runtime initialized weight mapper for the model
- `cleanup()`: Releases resources and cleans up internal state

### BaseConfigLoader

Responsible for loading model configurations from checkpoint directories and parsing them into TRTLLM `ModelConfig`:

```python
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.base_config_loader import BaseConfigLoader

class CustomConfigLoader(BaseConfigLoader):
    def load(self, checkpoint_dir: str, **kwargs) -> ModelConfig:
        # Load and parse configuration from your custom format
        pretrained_config = self._get_pretrained_config(checkpoint_dir, **kwargs)

        return ModelConfig(
            pretrained_config=pretrained_config,
            # Add other ModelConfig parameters as needed
        )

    def _get_pretrained_config(self, checkpoint_dir, **kwargs):
        ...

```

### BaseWeightLoader

Handles the loading of model weights from storage:

```python
from typing import Any
from tensorrt_llm.mapping import Mapping
from tensorrt_llm._torch.models.checkpoints.base_weight_loader import BaseWeightLoader

class CustomWeightLoader(BaseWeightLoader):
    def load_weights(self, checkpoint_dir: str, mapping: Mapping, **kwargs) -> dict[str, Any]:
        weights = {}
        # Load weights from your custom format into `weights`
        return weights
```

### BaseWeightMapper

Transforms weights between different naming conventions and applies model-specific transformations into TRTLLM model's object.

## Built-in Checkpoint Formats

Select a format with `checkpoint_format` in the LLM API or the YAML config:

| `checkpoint_format` | Checkpoint it loads |
|---|---|
| `HF` (default) | Hugging Face checkpoint |
| `mistral` | Mistral native checkpoint |
| `mistral_large_3` | Mistral Large 3 native checkpoint |
| `MX` | ModelExpress peer-to-peer (P2P) weight transfer with Hugging Face checkpoint as fallback |

### HuggingFace Format

Currently, HF checkpoint loader is the primary built-in format, supporting:

- **Weights loading** (`.safetensors/.bin/.pth`) - Loading HF compatible weights from disk
- **Configuration parser** - Parsing HF stored configuration information to TRTLLM `ModelConfig` object
- **Weights Mapping** - Converting HF weights into TRTLLM compatible representation
- **Weights Streaming** - Support experimental weight streaming options (see [Checkpoint I/O Policies](#checkpoint-io-policies))

### Mistral Native Format

`checkpoint_format: mistral` loads checkpoints in Mistral's own layout: a
`params.json` config and `consolidated*.safetensors` weights.

### Mistral Large 3 Format

`checkpoint_format: mistral_large_3` reads the same layout as `mistral`. It
uses the Mistral Large 3 weight mapper for every architecture in the
checkpoint, including the multimodal `PixtralForConditionalGeneration`
wrapper.

### ModelExpress (MX) Loading Path

ModelExpress (MX) is a P2P weight transfer service that lets one GPU transfer
its loaded weights to another, skipping slow weight loading on the second GPU from storage.
This checkpoint option checks for MX service first for P2P weight transfer, and
falls back to loading from HuggingFace checkpoint if MX is not available.
For MX service details, see [ModelExpress (MX) Checkpoint Loading](./model-express.md).

## Using Checkpoint Loaders

### Basic Usage

There are two main approaches to trigger the use of checkpoint loading objects.

The first approach, through llm-api, as shown in the following example:

```python
from tensorrt_llm import LLM

hf_model_dir = "llama-models-v2/llama-v2-13b-hf"

llm = LLM(model=hf_model_dir)
```

In this example, `HfCheckpointLoader` will be selected by default.

To explicitly set the checkpoint loader, you need to call the required checkpoint-specific loader

```python
from tensorrt_llm import LLM
from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_loader import HfCheckpointLoader

hf_model_dir = "llama-models-v2/llama-v2-13b-hf"

llm = LLM(model=hf_model_dir,
          checkpoint_loader=HfCheckpointLoader())
```

Similarly, if one wants to use a basic implemented checkpoint loader, but with a specific subcomponent, they can provide any specific subcomponent upon need

```python
from tensorrt_llm import LLM
from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_loader import HfCheckpointLoader

hf_model_dir = "llama-models-v2/llama-v2-13b-hf"

llm = LLM(model=hf_model_dir,
          checkpoint_loader=HfCheckpointLoader(weight_loader=MyCustomWeightLoader()))
```

In the second approach, one can directly use the components of the checkpoint loading.

```python
from tensorrt_llm._torch.models.checkpoints.hf.gemma3_weight_mapper import \
    Gemma3HfWeightMapper
from tensorrt_llm._torch.models.modeling_gemma3 import Gemma3ForCausalLM

gemma3 = Gemma3ForCausalLM(model_config)
weight_mapper = Gemma3HfWeightMapper()
weight_mapper.init_model_and_config(gemma3, model_config)
gemma3.load_weights(hf_gemma3.state_dict(), weight_mapper)
```
## Creating Custom Checkpoint Loaders

To support a new checkpoint format, you need to implement all four components. This section provides minimal templates for each component.

### When to Create Custom Components

- **Complete New Format**: Implement all four components when supporting a completely new checkpoint format
- **Custom Weight Storage**: Only implement a custom weight loader if you have a unique weight storage format (e.g., custom binary format, database storage, etc.)
- **Custom Configuration**: Only implement a custom config loader if your configuration format cannot be parsed by existing parsers.
- **Custom Weight Mapping**: Only implement a custom weight mapper if your model has unique weight naming or transformation requirements that are checkpoint-specific.

### Step 1: Create the Checkpoint Loader

```python
from typing import Optional
from tensorrt_llm._torch.models.checkpoints.base_checkpoint_loader import BaseCheckpointLoader
from tensorrt_llm._torch.models.checkpoints.base_config_loader import BaseConfigLoader
from tensorrt_llm._torch.models.checkpoints.base_weight_loader import BaseWeightLoader
from tensorrt_llm._torch.models.checkpoints.base_weight_mapper import BaseWeightMapper
from tensorrt_llm._torch.models.modeling_utils import register_checkpoint_loader

@register_checkpoint_loader("CUSTOM_FORMAT")
class CustomCheckpointLoader(BaseCheckpointLoader):
    def __init__(self,
                 *,
                 weight_loader: Optional[BaseWeightLoader] = None,
                 weight_mapper: Optional[BaseWeightMapper] = None,
                 config_loader: Optional[BaseConfigLoader] = None):
        if weight_loader is None:
            self._weight_loader = self.get_default_weight_loader()
        else:
            self._weight_loader = weight_loader
        if config_loader is None:
            self._config_loader = self.get_default_config_loader()
        else:
            self._config_loader = config_loader
        self._weight_mapper = weight_mapper
        self._checkpoint_format = "CUSTOM_FORMAT"

    def get_default_weight_loader(self) -> BaseWeightLoader:
        return CustomWeightLoader()

    def get_default_config_loader(self) -> BaseConfigLoader:
        return CustomConfigLoader()

    def cleanup(self) -> None:
        if self._weight_mapper is not None:
            self._weight_mapper.cleanup()
            self._weight_mapper = None
        if self._weight_loader is not None:
            self._weight_loader.cleanup()
            self._weight_loader = None
        if self._config_loader is not None:
            self._config_loader.cleanup()
            self._config_loader = None

    @property
    def weight_loader(self) -> BaseWeightLoader:
        return self._weight_loader

    @property
    def weight_mapper(self) -> Optional[BaseWeightMapper]:
        return self._weight_mapper

    @weight_mapper.setter
    def weight_mapper(self, value: BaseWeightMapper) -> None:
        self._weight_mapper = value

    @property
    def config_loader(self) -> BaseConfigLoader:
        return self._config_loader

    @property
    def checkpoint_format(self) -> str:
        return self._checkpoint_format
```

### Step 2: Create the Checkpoint Weight Loader

```python
from typing import Any
from tensorrt_llm.mapping import Mapping
from tensorrt_llm._torch.models.checkpoints.base_weight_loader import BaseWeightLoader
from tensorrt_llm._torch.models.modeling_utils import register_checkpoint_weight_loader

@register_checkpoint_weight_loader("CUSTOM_FORMAT")
class CustomWeightLoader(BaseWeightLoader):
    def load_weights(self, checkpoint_dir: str, mapping: Mapping, **kwargs) -> dict[str, Any]:
        """
        Load weights from your custom format.
        Args:
            checkpoint_dir: Directory containing checkpoint files
            mapping: A mapping object containing the distributed configuration.
            **kwargs: Additional loading parameters
        Returns:
            Dictionary mapping parameter names to tensors
        """
        weights = {}

        # Implement your custom weight loading logic here
        # Examples:
        # - Load from custom binary files
        # - Load from databases
        # - Load from compressed archives
        # - Apply custom preprocessing

        return weights
```

### Step 3: Create the Checkpoint Config Loader

```python
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.base_config_loader import BaseConfigLoader
from tensorrt_llm._torch.models.modeling_utils import register_config_loader

@register_config_loader("CUSTOM_FORMAT")
class CustomConfigLoader(BaseConfigLoader):
    def load(self, checkpoint_dir: str, **kwargs) -> ModelConfig:
        """
        Load and parse configuration from your custom format.
        Args:
            checkpoint_dir: Directory containing configuration files
            **kwargs: Additional loading parameters
        Returns:
            ModelConfig object containing parsed configuration
        """
        # Load your custom configuration format
        # Examples:
        # - Parse YAML/TOML files
        # - Convert from proprietary formats

        pretrained_config = self._load_pretrained_config(checkpoint_dir, **kwargs)

        return ModelConfig(
            pretrained_config=pretrained_config,
            # Add other ModelConfig parameters as needed
        )

    def _load_pretrained_config(self, checkpoint_dir: str, **kwargs):
        """Load the raw configuration from your custom format."""
        pass
```

### Step 4: Create the Checkpoint Weight Mapper

```python
from torch import nn
from tensorrt_llm._torch.models.checkpoints.base_weight_mapper import BaseWeightMapper
from tensorrt_llm._torch.models.modeling_utils import register_mapper

@register_mapper("CUSTOM_FORMAT")
class CustomWeightMapper(BaseWeightMapper):
    def __init__(self):
        super().__init__()
        # Define any weight transformation callbacks
        self._callbacks = [
            # Add your custom weight transformation functions
            # self._custom_transform_function,
        ]

    def map_weights(self) -> None:
        """
        Define mappings between source and target weight names.
        """
        self.mapping.update({
            # Map source names to target names
            # 'target_module_name': ['source_param1', 'source_param2'],
            # Example: 'qkv_proj': ['q_proj', 'k_proj', 'v_proj']
        })

    def apply_callbacks(self, module: nn.Module, module_name: str,
                        module_names_breakdown: list[str],
                        weights: dict) -> list[dict]:
        """
        Apply weight transformations for modules that require special handling.
        Args:
            module: The target module
            module_name: The specific module name being processed
            module_names_breakdown: Module path components
            weights: Source weights dictionary
        Returns:
            List of transformed weight dictionaries
        """
        module_weights = []

        for new_name in self._mapping[module_name]:
            # Filter weights for this specific parameter
            fw = self.filter_weights(
                '.'.join(module_names_breakdown + [new_name]), weights)

            # Apply transformation callbacks
            for callback in self._callbacks:
                fw = callback(module, new_name, fw)

            module_weights.append(fw)

        return module_weights

    def should_skip_module(self, module_name: str) -> bool:
        """
        Define which modules should be skipped during loading.
        """
        # Add logic to skip specific modules based on your requirements
        # Examples:
        # - Skip LoRA-specific modules
        # - Skip temporary/auxiliary modules

        return super().should_skip_module(module_name)
```

Note: when creating a custom mapper, you can either define a checkpoint-format-specific mapper. For example:

```python
@register_mapper("CUSTOM_FORMAT")
class CustomWeightMapper(BaseWeightMapper)
```

Alternatively, you can define a checkpoint-model-specific mapper. For example:

```python
@register_mapper("CUSTOM_FORMAT", "Gemma3ForCausalLM")
class CustomWeightMapper(BaseWeightMapper)
```

By setting the model name, the registered mapper will be associated with the specific model.

## Checkpoint I/O Policies

The experimental `checkpoint_io_policy` option controls how the built-in HF
loader reads SafeTensors files from storage into GPU memory. It provides
options to speed up weight loading via efficient streaming from storage.

- `native`: It reads nothing in advance. It maps each file one time, and loads
  each tensor to GPU through a view of that mapping. Each rank reads the bytes
  of a tensor from storage when it loads that tensor, so there could be many
  read contentions. For the model families that load their checkpoint lazily,
  each rank reads only the tensors that it loads.
- `prefetch`: It reads the checkpoint files into the OS page cache, and then
  loads the weights as `native` does. The ranks of a node read different files
  at the same time. Without MPI, as under Ray, the processes of a node divide
  the files by GPU index. A process with no file reports `native`. If no
  process reads a file, the model reads that file on demand. It reads the
  files only when they fit in the available host memory,
  minus some headroom, and `TLLM_OVERRIDE_LAYER_NUM` is not set. The ranks of
  a node must also find the same files. Otherwise it loads the weights as
  `native` does. If a rank cannot read its files, the load continues, and the
  model reads those files on demand. The page cache of the read files stays
  until the model has copied the weights.
- `read_ahead`: It divides the checkpoint files into pieces and
  reads each piece into the OS page cache while copying tensors to GPU at the
  same time. This assumes most tensors being copied are from the OS page cache.
  It runs only when the bytes that a node reads fit in the available host
  memory, minus some headroom. Otherwise it falls back to `prefetch`. The bytes
  that a node reads are as follows:
  - Whole files, when the whole checkpoint fits in that memory.
  - Whole files, when a rank on the node loads the full model, with no
    pipeline parallelism (PP) and no expert parallelism (EP).
  - Only the byte ranges of the tensors that the ranks on the node load, when
    the whole checkpoint does not fit and each rank loads a part of the model.
    A rank loads the decoder layers of its PP stage and the experts of its EP
    rank. With the MoE load balancer, a rank can load each expert, so EP does
    not decrease the byte ranges. Each node reads the tensors that have no
    decoder layer and no expert in their name.

  Inside a memory-limited cgroup, file-backed page cache charged to it, such as
  checkpoints that earlier loads left cached, counts as available, as it does
  for host memory, because the kernel reclaims it before the cgroup runs out
  of memory.
  On cgroup v2, page cache that a child of a limited cgroup protects with
  `memory.min` or `memory.low` does not count under that limit, because
  reclaim for the limit keeps it or takes it last.
  `prefetch` uses the same available host memory and headroom.

  `rank_striped_read_ahead` is another name for `read_ahead`.
- `auto` (default): use `read_ahead` when the load supports it, and `prefetch`
  otherwise. This rule does not always select the fastest policy. The fastest
  policy can change with the storage, the checkpoint and the parallelism. To
  compare the policies for a load, run the load with `prefetch` and then with
  `read_ahead`. Compare the time to load the weights.
- `model_streamer` (prototype): It streams the SafeTensors files that each
  node needs to GPU using NVIDIA DSX AI Factory
  [Model Streamer](https://github.com/dsx-ai-factory/model-streamer). See
  [Model Streamer](#model-streamer) for more details.

GMS loads (`load_format='GMS'`) and MX loads (`checkpoint_format='MX'` or an
explicit `MXCheckpointLoader`) use `native` for `auto`, `prefetch` and
`read_ahead`. In these loads, some ranks do not read the checkpoint files, so
they cannot join the collectives of `prefetch` and `read_ahead`. A weight loader
that derives from `HfWeightLoader` also uses `native` in these loads.

Apart from built-in HF checkpoint and built-in checkpoint loader, to enable
`read_ahead`, the following must all be true:
- `load_format` is `auto`.
- All of the model is set to be loaded (no partial model loading).
- The checkpoint uses SafeTensors files.

### Re-reads in `read_ahead`

The OS can drop read-ahead pages from the page cache before their tensors are
copied to GPU, for example when a Lustre client cancels its aged DLM locks.
When the node then takes major page faults while copying tensors to GPU, the
reader threads read their pieces into the page cache again. Each such re-read
is a refresh.

- Wait between refreshes: after the first refresh, the next refresh starts at
  least 10 seconds after the previous one completes. The wait then grows to 20
  and 40 seconds, up to 60 seconds. A warning is logged once when the wait
  reaches 60 seconds. The wait limits how often refreshes run, not how many
  refreshes run.
- Fault checks during the wait: the reader still checks page faults every 5
  seconds. A burst of faults queues one refresh, which starts when the wait
  ends.
- Memory check: before each refresh, the reader checks again that the
  available host memory can hold the bytes that the node reads plus the
  startup headroom. If the check fails, or the reader cannot read the memory status,
  the refresh stays queued and the reader checks again at later polls. A
  warning is logged once each time a refresh starts to wait on memory. This
  check is conservative and does not reserve memory: memory charged to a
  cgroup that is not file-backed page cache, such as process memory, can defer
  a refresh even when only a small part of the checkpoint is missing from the
  page cache.
- Tensor copies to GPU continue while a refresh waits.

### Model Streamer

With `checkpoint_io_policy=model_streamer`, NVIDIA DSX AI Factory Model
Streamer is used to stream weights directly from SafeTensors files to each node.
This is usually faster than the above I/O policies. It requires Model Streamer
0.18.0 or later, via `pip install "tensorrt-llm[model-streamer]"`.
Support for this policy among the existing LLM models is limited. We are in the
process of expanding it.

Two modes of Model Streamer are supported:
- Non-distributed mode: set the environment variable `RUNAI_STREAMER_DIST=0`,
  and it streams the tensor weights to each GPU independently.
- Intra-node distributed mode (the default): the GPUs of a node collaborate on
  weight streaming via a `torch.distributed` group.

`model_streamer` does not fall back to another policy if the policy fails due
to an unsupported configuration or an I/O error.

### Logs

Each rank logs one line per checkpoint read (draft checkpoint loading has
its own line):

```text
Checkpoint I/O policy: requested=auto, selected=read_ahead, activated=True, effective=read_ahead, fallback_reason=none.
```

- `requested`: the configured policy.
- `selected`: the policy chosen by TRTLLM before loading started. Various checks like
config incompatibility could lead to a `prefetch` or `native` fallback.
- `activated`: whether the background reader threads in `read_ahead`
started.
- `effective`: the final policy that read the checkpoint. If there is a runtime issue
like communication error, it could fall back to `native`. It is also `native` when
a rank of the node did not read its share of the files in `prefetch`.
- `fallback_reason`: why loading used a different policy, or why `prefetch` did
not read the files first. When both apply, it gives both causes, separated by `;`.

Prototype use of Model Streamer has its own logs for debugging:

```text
Model Streamer metrics for rank <rank>: model_streamer_seconds=<seconds>, model_streamer_node_tensors=<count>, model_streamer_node_bytes=<bytes>, model_streamer_batches=<count>, model_streamer_rank_tensors=<count>
```

- `model_streamer_seconds`: the time to stream all batches.
- `model_streamer_node_tensors` and `model_streamer_node_bytes`: what the node
  streamed for all its ranks.
- `model_streamer_batches`: the number of batches that the model's plan asked for.
- `model_streamer_rank_tensors`: the tensors that this rank loads.

The `/server_info` response also reports the five checkpoint I/O policy fields
in `startup_metrics.model_loader`: `checkpoint_io_policy` for the target
checkpoint read, and `draft_checkpoint_io_policy` for a separate draft
checkpoint read. The value can be `null` when the built-in HF weight loader did not
read the checkpoint from storage, for example with `model_streamer`, preloaded
weights, a custom weight loader, or a GMS reader.

## Releasing the Page Cache After Loading

Once the weights are loaded, the checkpoint files stay in the host's page cache
until the kernel needs the memory or the file system drops them. A Lustre client
drops a file's cached pages once its lock has been idle for
`ldlm.namespaces.*.lru_max_age`. When that is 10 minutes, the drop of a few
hundred GB, and the kernel's compaction of the freed memory, can land about 10
minutes into serving, where host threads that touch pages under migration stall.

`TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE` moves both into startup:
- unset or `0` (the `ModelLoader` default, preserving host page cache for
  non-serving `LLM(...)` runs): off.
- `1`: always drop after loading.
- `auto`: drop Lustre-backed checkpoint files (resolving symlinks) when this node's Lustre
  client expires idle locks within 10 minutes (`lru_max_age <= 600000` ms, the
  default of Lustre 2.16 and later clients).

Once every rank of the server on a node has finished loading, rank 0 of the node
advises the kernel to drop (`POSIX_FADV_DONTNEED`) the page cache of the
top-level files of every directory the load read checkpoint files from: the
checkpoint (or a multimodal model's LLM checkpoint) and a separate draft model.
If the files total at least 1 GiB, it then waits, up to 120 s, until page
migration (`pgmigrate_success` in `/proc/vmstat`) settles. Loads that read no checkpoint
files, such as GMS read-only instances and ModelExpress P2P receivers, drop
nothing. The time spent is reported as the
`checkpoint_page_cache_release_seconds` startup metric.

- A later restart reads the checkpoint from storage again.
- Other servers on the node that read the same files are not coordinated with.
- The setting is ignored when MPI is disabled (`TLLM_DISABLE_MPI=1`, as under Ray).

PyTorch `trtllm-serve <model>` (HTTP and `--grpc`) and `disaggregated_mpi_worker`
propagate the effective `TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE` setting through
`env_overrides` so existing MPI workers see the same mode as rank 0: an explicit
server YAML `env_overrides` value takes precedence, then the CLI process
environment, then the default (`auto`, or `0` when `disaggregated_mpi_worker`
hosts multiple server instances on the same physical node). Encoder subcommands
(`embeddings`, `rerank`, and `mm_embedding_serve`) keep `ModelLoader`'s default
of `0`. If you launch multiple
separate `trtllm-serve` processes on one physical host (for example, single-node
disaggregated serving with separate processes or multiple replicas sharing a
checkpoint), setting `TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE=0` prevents one
server from dropping pages another is still reading (at the risk of a
lock-expiry drop ~10 minutes into serving on short-lock Lustre), whereas `1` or
`auto` moves the drop into startup for co-launched servers at the cost of a
re-read by the slower loader (a server started while another is already serving
runs its release during that peer's serving). Perf-sanity sets `1` for its GB300
servers on short-lock Lustre nodes (`lru_max_age <= 600000` ms), defaults DWDP
context instances to `0` unless the job's environment sets
`TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE`, and gives single-node disaggregated
(`hardware.single_node: true`) servers the job's value if exported, else `1` on
short-lock GB300 nodes, else `0`. A
server's YAML `env_vars` / `env_overrides`, then the job's environment, take
precedence.

`trtllm-bench` sets it to `1` through `env_overrides`, so that a later drop of
the checkpoint's pages does not land in its measurement. A value in the
environment or in the `--config` file's `env_overrides` takes precedence; `0`
keeps the page cache.

## Startup Telemetry

CI perf-sanity runs that upload telemetry record how each server loaded its
checkpoint, so startup comparisons can account for the loader that ran.

The primary model's finalized policy is also published as
`startup_metrics.model_loader.checkpoint_io_policy` in `/server_info`.
This detached snapshot is captured after weight-session finalization, before a
separate draft checkpoint can reuse the loader. It preserves activation even
when a subsequent advisory read failure makes the effective policy native.
HF-derived formats such as Mistral also report observed `prefetch` or
`native` disk loads; this does not enable rank-striped read-ahead for those formats.
MX disk loads, also with an explicit `MXCheckpointLoader`, report `native`.
GMS writers using the built-in HF disk path capture the observed policy after
target materialization, before draft loading; GMS readers remain unknown.
Unsupported, preloaded, or unobserved paths report an explicit unknown (`null`),
not an inferred native policy. The collector prefers this structured primary
status; only older runtimes without the field use `legacy_logs` fallback.
Draft statuses do not override the structured primary status.

Use the following fields to qualify a comparison (with `ctx_` or `gen_`
prefixes for disaggregated server roles):

- `s_checkpoint_io_policy_source`: `server_info`, `legacy_logs`, or `unknown`.
- `b_checkpoint_io_policy_complete`: every expected server provided one valid
  structured primary policy. Legacy log attribution is not considered complete.
- `b_startup_metrics_timing_complete`: every expected server provided finite,
  nonnegative preparation, population, finalization, and total model-loading
  times. The existing collection-complete flag only checks successful fetches
  and server counts; it does not imply these fields were present.

CI records include image provenance so startup comparisons can account for
runtime-environment differences instead of attributing them to the loader.
This describes the benchmark environment, not which images customers deploy.

The existing `s_runtime_image`, `s_runtime_image_source`,
`s_runtime_image_digest`, and `s_runtime_image_identity_strength` fields
describe the original OCI/base-image reference selected for the test
container, not the Jenkins dispatcher image. A valid digest-pinned reference
reports `digest_pinned` for that OCI reference only; a tagged reference reports
`reference_only` with an unknown digest. Missing provenance remains `unknown`.

Enroot may launch a derived fat `.sqsh` with dependencies and TRT-LLM already
installed. These fields do not identify or verify that derived artifact or
the environment after package installation. A tag hash or `.sqsh` cache
filename is not a content digest. Group comparisons by the recorded base
reference as well as model/configuration, GPU and parallelism, but do not
treat matching base references as proof of identical runtime environments.
Final launch-artifact provenance remains a separate follow-up.

These additions do not change loader policy or add startup collectives. Timing
remains rank-0-based per server, and failed launches are not comprehensively
persisted. Native counterfactual eligibility, checkpoint fingerprints,
slowest-rank timing, and process-launch-to-first-token measurement remain
separate follow-ups.
