# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MM encoder item scheduling for decoder-family multimodal engines.

The second driving surface of a multimodal LLM: the executor encodes
scheduler-selected multimodal items through an LRU read-through cache under a
byte budget before each decode step. This is a capability facet, orthogonal to
the runner family axis -- it has no warmup or graph-capture phase.
"""

import sys
import weakref
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any

import torch
from torch import nn

from tensorrt_llm._torch.attention.rotary_embedding import MRotaryEmbedding
from tensorrt_llm._torch.hostfunc import drain_captured_hostfuncs
from tensorrt_llm._torch.models.modeling_multimodal_encoder import MultimodalEncoderMixin
from tensorrt_llm._torch.models.modeling_multimodal_mixin import (
    MultimodalEncoderContractError,
    MultimodalModelMixin,
    _active_encoder_layout,
    resolve_mm_encoder_embedding_dtype,
    use_mrope,
)
from tensorrt_llm._torch.models.modeling_multimodal_utils import (
    _concat_embeddings,
    raw_media_modalities,
)
from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
from tensorrt_llm._torch.models.multimodal_encoder_data_parallel import (
    EncoderDpStatus,
    raise_shared_system_error,
)
from tensorrt_llm._torch.nccl_window_tensor_scope import discard_nccl_window_tensor_outputs
from tensorrt_llm._torch.tensor_lru_cache import TensorLRUCache
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.inputs.multimodal import (
    MultimodalParams,
    MultimodalRuntimeData,
    _Unset,
    get_multimodal_item_metadata,
    strip_mm_encoder_inputs,
)
from tensorrt_llm.inputs.multimodal_data import MEDIA_MODALITIES
from tensorrt_llm.inputs.registry import (
    BaseMultimodalDummyInputsBuilder,
    BaseMultimodalInputProcessor,
    InputProcessor,
)
from tensorrt_llm.llmapi.llm_args import (
    MultimodalEncoderCudaGraphConfig,
    MultimodalEncoderSchedulingPolicy,
    TorchLlmArgs,
)
from tensorrt_llm.logger import logger

from ..llm_request import LlmRequest, MultimodalEncoderRequestError, get_mm_items_for_chunk


def resolve_mm_encoder_token_budget(base_budget: int, model_max_atomic_item_tokens: int) -> int:
    """Keep the model's largest indivisible MM item schedulable."""
    return max(base_budget, model_max_atomic_item_tokens)


def validate_mm_encoder_scheduling_compatibility(
    llm_args: TorchLlmArgs, item_scheduling_enabled: bool
) -> None:
    """Validate item-scheduling combinations after model capability is known."""
    policy = llm_args.multimodal_config.encoder_scheduling_policy
    if not item_scheduling_enabled:
        return
    if llm_args.pipeline_parallel_size > 1:
        raise ValueError(
            "MM encoder item scheduling does not yet support pipeline "
            "parallelism; set pipeline_parallel_size=1 or "
            "encoder_scheduling_policy=DISABLED"
        )
    if llm_args.multimodal_config.encoder_side_stream_max_ahead > 0:
        raise ValueError(
            "MM encoder item scheduling does not yet support side-stream "
            "prefetch (multimodal_config.encoder_side_stream_max_ahead > 0); "
            "set encoder_scheduling_policy=DISABLED or "
            "encoder_side_stream_max_ahead=0"
        )
    if policy != MultimodalEncoderSchedulingPolicy.EAGER:
        return
    if llm_args.enable_attention_dp:
        raise ValueError(
            "multimodal_config.encoder_scheduling_policy=EAGER does not yet "
            "support attention DP (enable_attention_dp=True)"
        )
    cache_transceiver_config = llm_args.cache_transceiver_config
    if cache_transceiver_config is not None and cache_transceiver_config.backend is not None:
        raise ValueError(
            "multimodal_config.encoder_scheduling_policy=EAGER does not yet "
            "support disaggregated serving (cache_transceiver_config)"
        )


def is_multimodal(model: nn.Module, input_processor: InputProcessor) -> bool:
    """True iff this engine drives a multimodal model.

    Primary signal: ``MultimodalModelMixin`` is the canonical marker --
    multimodal LM classes inherit from it. Until every model has migrated
    (Mistral done; Qwen-VL, Nemotron, Gemma, Phi-4-MM, etc. pending), fall back
    to whether the input processor subclasses ``BaseMultimodalInputProcessor``,
    which every multimodal model necessarily provides at the data boundary.

    TODO(TRTLLM-13542): Once all multimodal models inherit
    ``MultimodalModelMixin``, drop the input-processor fallback so the model
    class itself is the single source of truth.
    """
    if isinstance(model, MultimodalModelMixin):
        return True
    return isinstance(input_processor, BaseMultimodalInputProcessor)


def mm_encoder_disabled(model: nn.Module) -> bool:
    """``disable_mm_encoder`` as the built model's config holds it.

    Text-only Modeling V2 targets set it on their own config, so readers after construction
    take it from the model rather than from the LLM arguments.
    """
    return bool(getattr(getattr(model, "model_config", None), "disable_mm_encoder", False))


def keeps_text_prefill_body(model: nn.Module) -> bool:
    """Whether breakable prefill graphs replay the model's text body on ``input_ids`` unchanged.

    True for a text LLM and for a multimodal wrapper with ``disable_mm_encoder`` and no
    local encoder. Other multimodal models stage their inputs through
    ``MultimodalModelMixin.prepare_breakable_cuda_graph_inputs``. The engine's startup check
    and the decoder runner both decide with this, reading ``disable_mm_encoder`` from the
    built model's config, so they pick the same body.
    """
    if isinstance(model, DecoderModelForCausalLM):
        return True
    decoder = getattr(model, "llm", None)
    if not mm_encoder_disabled(model) or not isinstance(decoder, DecoderModelForCausalLM):
        return False
    if getattr(model.model_config, "modeling_v2_target", None) is not None:
        # A routed V2 target builds no tower with disable_mm_encoder.
        return True
    # Some built-in wrappers still run media projections with disable_mm_encoder.
    # A decoder and its positional helper can replay IDs without staging embeddings.
    return all(
        child is decoder or isinstance(child, MRotaryEmbedding) for child in model.children()
    )


def check_layer_registries_in_language_model(model: nn.Module, language_model: nn.Module) -> None:
    """Raise if a layer registry that the custom ops read holds a layer outside ``language_model``.

    Under breakable prefill graphs the custom-op path covers the whole model forward, encoders
    included. The custom ops find their layers in ``extra_attrs["*_layers"]`` and run them with
    the decoder's attention metadata, so an encoder layer left there (e.g. ``Attention``
    without ``register_to_config=False``) would get the wrong metadata. The registries are
    read as ``ModelCaller`` binds them: the model's ``extra_attrs`` updated with its
    ``ModelConfig``'s.
    """
    extra_attrs = {
        **getattr(model, "extra_attrs", {}),
        **getattr(getattr(model, "model_config", None), "extra_attrs", {}),
    }
    language_model_layers = {id(module) for module in language_model.modules()}
    for registry_name, registry in extra_attrs.items():
        if not registry_name.endswith("_layers") or not isinstance(registry, Mapping):
            continue
        for layer_name, layer_ref in registry.items():
            layer = layer_ref() if isinstance(layer_ref, weakref.ref) else None
            if layer is None or id(layer) in language_model_layers:
                continue
            module_names = {id(module): name for name, module in model.named_modules()}
            module_name = module_names.get(id(layer), "a module outside the model")
            raise ValueError(
                "breakable prefill CUDA graph runs the layers in "
                f"extra_attrs[{registry_name!r}] with the language model's metadata, but layer "
                f"{layer_name!r} ({module_name}, {type(layer).__name__}) is not in the language "
                "model; build encoder layers with register_to_config=False"
            )


def _validate_multimodal_input(model: nn.Module, mm_data: dict) -> None:
    """Check prefill media and embeddings against a worker without a local encoder.

    A routed Modeling V2 worker counts each media entry as encoder input. It also checks
    embeddings when it has its encoder. Other models count only encoder inputs, because
    attached embeddings can come with metadata such as grids.
    """
    model = getattr(model, "_orig_mod", model)
    config = getattr(model, "model_config", None)
    if config is None:
        return
    routed = getattr(config, "modeling_v2_target", None) is not None

    if mm_encoder_disabled(model):
        if routed:
            media = [modality for modality in MEDIA_MODALITIES if mm_data.get(modality) is not None]
        else:
            media = raw_media_modalities(mm_data)
        if media:
            raise ValueError(
                f"{type(model).__name__} has no local multimodal encoder for {', '.join(media)}"
            )
    elif not routed:
        return
    if mm_data.get("multimodal_embedding") is not None and not getattr(
        model, "support_mm_disagg", False
    ):
        raise ValueError(
            f"{type(model).__name__} does not accept precomputed multimodal embeddings "
            "in this configuration"
        )


def mm_item_scheduling_enabled(llm_args: TorchLlmArgs, model: nn.Module) -> bool:
    """Whether the item-scheduling wiring is engaged this run.

    Item scheduling is declared once, as a model capability (the ``MultimodalModelMixin``
    ClassVar). This is the actionable flag derived from it: the engine stores it because
    the executor and the scheduler wrap both read it back off the engine, and the setup
    below, the scheduler wrap and the executor encoder step must all agree. Both
    ``disable_mm_encoder`` (read from the built model's config) and a ``DISABLED`` policy
    keep the capability but run only the base LLM scheduler.

    Item scheduling does not yet support pipeline parallelism. Under PP, ``DEFAULT`` falls
    back to inline encode with a warning; ``EAGER`` stays engaged so that
    ``validate_mm_encoder_scheduling_compatibility`` rejects it. This keys on the policy
    value, not ``model_fields_set``: applying model defaults marks every field as set.
    """
    mm_config = getattr(llm_args, "multimodal_config", None)
    policy = (
        mm_config.encoder_scheduling_policy
        if mm_config is not None
        else MultimodalEncoderSchedulingPolicy.DEFAULT
    )
    enabled = (
        isinstance(model, MultimodalModelMixin)
        and not mm_encoder_disabled(model)
        and model.supports_mm_encoder_item_scheduling
        and policy != MultimodalEncoderSchedulingPolicy.DISABLED
    )
    if (
        enabled
        and llm_args.pipeline_parallel_size > 1
        and policy == MultimodalEncoderSchedulingPolicy.DEFAULT
    ):
        logger.warning_once(
            "MM encoder item scheduling does not yet support pipeline parallelism; "
            "falling back to inline MM encoding. Set "
            "multimodal_config.encoder_scheduling_policy=DISABLED to select it explicitly.",
            key="mm_encoder_item_scheduling_pp_fallback",
        )
        return False
    return enabled


def maybe_bind_mrope_delta_cache(model: nn.Module, num_seq_slots: int) -> torch.Tensor | None:
    """Bind the same engine-owned delta pool to the target and any one-engine drafter.

    Returns None without binding when neither uses mRoPE deltas.
    """
    if not use_mrope(model):
        return None
    consumers = [
        consumer
        for consumer in (model, getattr(model, "draft_model", None))
        if consumer is not None and getattr(consumer, "uses_mrope_deltas", False) is True
    ]
    if not consumers:
        return None
    deltas = torch.zeros(num_seq_slots + 1, dtype=torch.int32, device="cuda")
    for consumer in consumers:
        consumer.bind_mrope_deltas(deltas)
    return deltas


def validate_mrope_positions(
    request: LlmRequest,
    mrope_config: Mapping[str, torch.Tensor],
    table_size: int,
    decode_lookahead: int,
    *,
    can_finish_disagg_on_first_token: bool,
) -> None:
    """Check all prompt axes and stop decoding at the end of the rotary table."""
    # Helix decode uses global prompt positions even when this rank owns only a slice.
    prompt_length = request.total_input_len_cp
    positions = mrope_config.get("mrope_position_ids")
    delta = mrope_config.get("mrope_position_deltas")
    # LLM API P/D generation and E/PD prefill workers get these on the device. Skip the check
    # there: a host read on the executor thread would wait for the in-flight forward. gRPC
    # prepared decode restores host tensors, so its decode is capped here.
    if any(value is not None and value.device.type != "cpu" for value in (positions, delta)):
        return
    if positions is None or positions.numel() == 0:
        first, last = 0, prompt_length - 1
    else:
        lowest, highest = torch.aminmax(positions)
        first, last = int(lowest), int(highest)
        if (
            request.is_generation_only_request
            and delta is not None
            and last + 1 != prompt_length + int(delta.item())
        ):
            raise ValueError("Inconsistent mRoPE positions and delta")
    if first < 0 or last >= table_size:
        raise ValueError(
            f"M-RoPE positions [{first}, {last}] of the prompt exceed the model's rotary table "
            f"[0, {table_size}). Check the video source clock or shorten the prompt."
        )
    needs_disagg_decode_check = request.is_generation_only_request and (
        request.py_beam_width != 1 or not can_finish_disagg_on_first_token
    )
    if request.max_new_tokens > 1 or needs_disagg_decode_check:
        decode_start = prompt_length + (int(delta.item()) if delta is not None else 0)
        # Prefill produces the first token, and the final sampled token is never forwarded.
        # Decode forwards decode_start + max_new_tokens - 2 at most, plus the lookahead tokens.
        fitting = table_size + 1 - decode_start - decode_lookahead
        if request.is_generation_only_request and decode_start <= table_size:
            # The first token came from the context worker: end there when no decode step fits.
            fitting = max(fitting, 1)
        if decode_start < 0 or fitting < (2 if needs_disagg_decode_check else 1):
            raise ValueError(
                f"M-RoPE positions from {decode_start} exceed the model's rotary table "
                f"[0, {table_size}) for the decode steps of this request. Shorten the prompt."
            )
        if request.max_new_tokens > fitting:
            # As max_tokens defaults to max_seq_len - prompt_len, stop at the table's end.
            logger.debug(
                f"Request {request.py_request_id}: capping max_new_tokens from "
                f"{request.max_new_tokens} to {fitting} to fit the M-RoPE rotary table."
            )
            request.max_new_tokens = request.py_max_new_tokens = fitting


def mm_encoder_cache_enabled(model: nn.Module) -> bool:
    """Whether the multimodal encoder cache is active for this model."""
    return isinstance(model, MultimodalModelMixin) and model.encoder_cache_active


def setup_mm_encoder_cuda_graphs(
    model: nn.Module,
    graph_configs: Mapping[str, MultimodalEncoderCudaGraphConfig] | None = None,
    *,
    max_num_tokens: int | None = None,
) -> None:
    """Validate local encoder capabilities, then capture graphs before KV sizing.

    Args:
        model: Loaded model whose local encoders have already initialized their metadata.
        graph_configs: Model-wide modality configs. Validate against all local towers together;
            models without local encoders may delegate encoding to another process.
        max_num_tokens: Encoder token budget before any scheduling-only increase for large items.
            Supplies the default capture capacity for automatic configs in each tower.
    """
    encoders = [module for module in model.modules() if isinstance(module, MultimodalEncoderMixin)]
    if graph_configs is not None and encoders:
        supported_modalities = {
            module.encoder_cuda_graph_modality
            for module in encoders
            if module.encoder_cuda_graph_modality is not None
        }
        unsupported = set(graph_configs) - supported_modalities
        if unsupported:
            raise ValueError(
                f"Unsupported multimodal encoder CUDA graph modalities: {sorted(unsupported)}. "
                f"Supported modalities: {sorted(supported_modalities)}."
            )
    for module in encoders:
        module.enable_blocks_cuda_graph(max_num_tokens=max_num_tokens)


def _set_mm_encoder_capacity(model: nn.Module, max_num_tokens: int, batch_size: int) -> None:
    # A local encoder may own a separate model config from its wrapper.
    towers = getattr(model, "mm_encoders", None)
    if isinstance(towers, nn.ModuleDict):
        encoders = towers.values()
    else:
        encoders = [m for m in model.children() if isinstance(m, MultimodalEncoderMixin)]
        encoders.append(getattr(model, "mm_encoder", None))
    for owner in (model, *encoders):
        attrs = getattr(getattr(owner, "model_config", None), "extra_attrs", None)
        if attrs is not None:
            attrs.update(encoder_max_num_tokens=max_num_tokens, encoder_batch_size=batch_size)


def _mm_max_call_tokens(model: nn.Module) -> int:
    """The largest single call that a Modeling V2 tower declares, or 0."""
    towers = getattr(model, "mm_encoders", None)
    if not isinstance(towers, nn.ModuleDict):
        return 0
    return max((getattr(tower, "max_call_tokens", 0) for tower in towers.values()), default=0)


def _mm_max_tokens_per_item(
    model: nn.Module, input_processor: BaseMultimodalDummyInputsBuilder, **budget: int | None
) -> dict[str, int]:
    """Combine each local tower's legal item sizes, defaulting to processor geometry."""
    specs = getattr(model, "mm_encoder_specs", None)
    if not specs:
        return input_processor.get_mm_max_tokens_per_item(**budget)

    sizes = {}
    processor_sizes = None
    towers = model.mm_encoders
    assert isinstance(towers, nn.ModuleDict)
    for name, tower in towers.items():
        if hasattr(tower, "get_mm_max_tokens_per_item"):
            bounds = tower.get_mm_max_tokens_per_item(input_processor, **budget)
        else:
            if processor_sizes is None:
                processor_sizes = input_processor.get_mm_max_tokens_per_item(**budget)
            bounds = processor_sizes
        sizes.update({m: bounds[m] for m in specs[name].modalities if m in bounds})
    return sizes


def _mm_dummy_data(
    model: nn.Module,
    input_processor: BaseMultimodalDummyInputsBuilder,
    modality: str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build the dummy with the same tower that supplied the item's geometry."""
    for name, spec in getattr(model, "mm_encoder_specs", {}).items():
        if modality in spec.modalities:
            tower = model.mm_encoders[name]
            if hasattr(tower, "get_dummy_mm_data"):
                return tower.get_dummy_mm_data(input_processor, **kwargs)
            break
    return input_processor.get_dummy_mm_data(**kwargs)


def setup_mm_encoder_attn_metadata(
    model: nn.Module,
    input_processor: InputProcessor,
    encoder_max_num_tokens: int,
    attention_metadata_capacity: dict[str, int] | None,
    *,
    encoder_batch_size: int | None = None,
) -> None:
    """Construct AttentionMetadata for any multimodal encoders inside the loaded model,
    using the engine's encoder token budget (``encoder_max_num_tokens``, falling back to
    the LLM-side ``max_num_tokens``).

    Mirrors ``DecoderMetadata.setup_attention`` for the LLM backbone: encoders opt in by inheriting
    ``MultimodalEncoderMixin``, and the engine drives the construction so the sizes match
    the resolved encoder token budget rather than being hardcoded inside each encoder's
    ``__init__``. The optional per-segment capacity combines the encoder token budget with
    the input processor's largest supported item.

    Runs for every multimodal model, not just item-scheduled ones, so it is a module-level
    function rather than a ``MultimodalItemScheduler`` method: the scheduler is ``None``
    whenever item scheduling is off.
    """
    config = getattr(model, "model_config", None)
    if isinstance(model, MultimodalModelMixin) or getattr(config, "mm_encoder_only", False):
        # Use the configured limits until a startup dummy has actually run.
        if encoder_batch_size is None:
            encoder_batch_size = getattr(config, "max_batch_size", None) or sys.maxsize
        _set_mm_encoder_capacity(model, encoder_max_num_tokens, encoder_batch_size)
    encoders = [module for module in model.modules() if isinstance(module, MultimodalEncoderMixin)]
    if not encoders:
        return

    max_seq_len = encoder_max_num_tokens
    if isinstance(input_processor, BaseMultimodalDummyInputsBuilder):
        max_tokens_per_item = _mm_max_tokens_per_item(model, input_processor)
        if max_tokens_per_item:
            max_seq_len = max(max_seq_len, max(max_tokens_per_item.values()))

    for module in encoders:
        setup_kwargs: dict[str, Any] = dict(max_num_tokens=encoder_max_num_tokens)
        encoder_max_seq_len = max_seq_len
        if attention_metadata_capacity is not None:
            setup_kwargs["attention_metadata_capacity"] = attention_metadata_capacity
        graph_config = module.encoder_cuda_graph_config
        if graph_config is not None:
            graph_tokens = (
                max(tokens for tokens, _ in graph_config.buckets)
                if graph_config.buckets is not None
                else graph_config.max_num_tokens
            )
            if graph_tokens is not None:
                encoder_max_seq_len = max(max_seq_len, graph_tokens)
        module.setup_attn_metadata(**setup_kwargs)
        module.set_attn_max_seq_len(encoder_max_seq_len)


def resolve_bytes_per_mm_encoder_embedding(model: MultimodalModelMixin) -> int:
    """Bytes occupied by one multimodal encoder output embedding.

    Models can override the width and dtype for packed encoder outputs. Fall back to
    the text width when a worker cannot expose the encoder embedding width.
    """
    element_size = resolve_mm_encoder_embedding_dtype(model).itemsize
    embedding_dim = None
    try:
        embedding_dim = model.embedding_dim
    except (AttributeError, NotImplementedError):
        pass
    if embedding_dim is not None:
        return embedding_dim * element_size
    try:
        return model.text_embedding_layer.weight.shape[-1] * element_size
    except (AttributeError, NotImplementedError):
        pass
    pretrained = model.model_config.pretrained_config
    hidden_size = getattr(pretrained, "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(getattr(pretrained, "text_config", None), "hidden_size", None)
    if hidden_size is None:
        raise ValueError(
            "Cannot derive the MM embedding row size: the model "
            "implements neither embedding_dim/embedding_dtype nor "
            "text_embedding_layer, and its pretrained config exposes "
            "no (text_config.)hidden_size"
        )
    return hidden_size * element_size


def resolve_mm_encoder_output_budget(
    input_processor: BaseMultimodalDummyInputsBuilder,
    encoder_max_num_tokens: int,
    model: MultimodalModelMixin,
) -> tuple[int, int]:
    """Resolve ``(output_budget_bytes, bytes_per_embedding)`` for resident MM encoder outputs.

    Encoder attention tokens and output embeddings use different units:
    ``encoder_max_num_tokens`` bounds pre-merge encoder attention tokens in one encoder
    iteration, while the input processor converts that runtime capacity into a
    model-specific upper bound on aggregate post-encoder embeddings. The byte budget is
    that embedding capacity multiplied by bytes per encoder embedding; the LLM-side
    ``max_num_tokens`` does not participate.

    It is the minimum capacity of the unified encoder-output cache and is reserved during
    KV-capacity estimation. Optional reuse may make the same cache larger. Admission rejects a
    request whose outputs that must be resident at once exceed this budget: the items in one
    context chunk unit with chunking, its complete embedding without.

    The embedding capacity is validated before the model is consulted, so a processor that
    cannot report one raises regardless of what the model implements.
    """
    max_output_embeddings = input_processor.get_max_mm_encoder_output_embeddings(
        encoder_max_num_tokens
    )
    if max_output_embeddings is None or max_output_embeddings <= 0:
        raise ValueError(
            "A model with MM encoder item scheduling must implement "
            "get_max_mm_encoder_output_embeddings() and return a positive "
            "aggregate embedding capacity"
        )
    bytes_per_embedding = resolve_bytes_per_mm_encoder_embedding(model)
    return max_output_embeddings * bytes_per_embedding, bytes_per_embedding


def _cast_rows(rows: torch.Tensor, dtype: torch.dtype | None) -> torch.Tensor:
    """Cast rows to ``dtype``; host rows land in pinned memory, ready for the H2D copy."""
    if dtype is None or rows.dtype == dtype:
        return rows
    if rows.is_cuda:
        return rows.to(dtype)
    return torch.empty(rows.shape, dtype=dtype, pin_memory=prefer_pinned()).copy_(rows)


def slice_attached_embedding(
    multimodal_data: dict[str, Any] | None,
    runtime: MultimodalRuntimeData | None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any] | None:
    """Return a per-forward copy holding only this forward's rows of an attachment.

    An attachment is a precomputed embedding on a request without raw media;
    encoder outputs stored on a raw request are left to the model's gather.
    The request keeps the full attachment, so a host attachment puts at most
    one forward's rows on the device, as with encoder outputs; a device
    attachment stays resident with its producer until prefill ends. A list
    attachment stays a list of per-item views of the window, so the batch
    joins it on the device. The rows are cast to ``dtype`` when given. The
    attachment is returned whole when there is no runtime row placement
    (one-shot prefill uses every row), when its items sit on different
    devices, or when its rows do not fill the prompt's embedding slots,
    which the consumer then reports.
    """
    if not isinstance(multimodal_data, dict):
        return multimodal_data
    embedding = multimodal_data.get("multimodal_embedding")
    if embedding is None or runtime is None:
        return multimodal_data
    if any(multimodal_data.get(modality) is not None for modality in ("image", "video", "audio")):
        return multimodal_data
    is_list = isinstance(embedding, (list, tuple))
    pieces = list(embedding) if is_list else [embedding]
    if not pieces or not all(isinstance(piece, torch.Tensor) for piece in pieces):
        return multimodal_data
    if len({piece.device for piece in pieces}) > 1:
        return multimodal_data
    if sum(piece.shape[0] for piece in pieces) != runtime.total_embeds_in_request:
        return multimodal_data
    start = runtime.num_cached_mm_tokens
    end = start + runtime.num_mm_tokens_in_chunk
    rows = []
    offset = 0
    for piece in pieces:
        if offset >= end:
            break
        piece_end = offset + piece.shape[0]
        if start < piece_end:
            rows.append(_cast_rows(piece[max(start - offset, 0) : end - offset], dtype))
        offset = piece_end
    if not rows:
        rows = [_cast_rows(pieces[0][:0], dtype)]
    multimodal_data = dict(multimodal_data)
    multimodal_data["multimodal_embedding"] = rows if is_list else rows[0]
    multimodal_data["multimodal_embedding_is_chunk"] = True
    return multimodal_data


class MultimodalItemScheduler:
    """Encodes scheduler-selected MM items through the unified output cache.

    Constructed once, at engine startup, and only when item scheduling is engaged. It
    holds no reference to the engine: everything it reads is passed in.

    It also carries the budgets ``create`` resolved, which the engine copies back onto
    itself because they are external contract (``_util.py`` and ``py_executor.py`` read
    them off the engine). ``encoder_max_num_tokens`` may exceed the value handed to
    ``create``: an atomic MM item cannot be split, so the budget is raised to the model's
    largest profiled item.

    The budget fields default to ``None`` so the item path can be exercised without a
    resolution pass; nothing outside ``create`` sets them.
    """

    def __init__(
        self,
        *,
        model: MultimodalModelMixin,
        input_processor: BaseMultimodalDummyInputsBuilder | None = None,
        attention_metadata_capacity: dict[str, int] | None = None,
        encoder_max_num_tokens: int | None = None,
        encoder_batch_size: int | None = None,
        output_budget_bytes: int | None = None,
        bytes_per_embedding: int | None = None,
        collective: bool = False,
        defer_encoder_input_transfer: bool = False,
    ) -> None:
        self.model = model
        self.input_processor = input_processor
        self.attention_metadata_capacity = attention_metadata_capacity
        self.encoder_max_num_tokens = encoder_max_num_tokens
        self.encoder_batch_size = encoder_batch_size
        self.output_budget_bytes = output_budget_bytes
        self.bytes_per_embedding = bytes_per_embedding
        # Read from the eager model: whole-model torch.compile wraps the engine's model later.
        self.collective = collective
        """Every TP rank must enter each encoder step to share one encoder TP pass."""
        self._defer_encoder_input_transfer = defer_encoder_input_transfer

    @classmethod
    def maybe_create(
        cls,
        *,
        llm_args: TorchLlmArgs,
        model: nn.Module,
        input_processor: BaseMultimodalDummyInputsBuilder,
        encoder_max_num_tokens: int | None,
    ) -> "MultimodalItemScheduler | None":
        """Build the scheduler if this run engages item scheduling, else ``None``.

        The whole decision -- policy resolution, the capability predicate, the
        feature-combination validation and the budget resolution -- lives here rather than
        in the engine, which only records what comes back.

        The validation runs whether or not scheduling is engaged: it reads
        ``llm_args.multimodal_config`` before its own early return, so a run with no
        multimodal config raises here exactly as it did inline.
        """
        enabled = mm_item_scheduling_enabled(llm_args, model)
        mm_config = llm_args.multimodal_config
        if mm_config.encoder_data_parallel_size is not None and isinstance(
            model, MultimodalModelMixin
        ):
            layout = _active_encoder_layout(model)
            if layout is None:
                return None
            if layout.collective and not enabled:
                raise ValueError(
                    "Encoder TP with attention DP requires MM encoder item scheduling."
                )
            if layout.distributes_items or layout.collective:
                for name, configured in (
                    ("encoder_cuda_graph", mm_config.encoder_cuda_graph is not None),
                    (
                        "encoder_side_stream_max_ahead > 0",
                        mm_config.encoder_side_stream_max_ahead > 0,
                    ),
                ):
                    if configured:
                        raise ValueError(
                            f"Multimodal encoder parallelism across ranks does not support {name} yet."
                        )
        validate_mm_encoder_scheduling_compatibility(llm_args, enabled)
        if not enabled:
            return None
        assert isinstance(model, MultimodalModelMixin)  # narrowed by the predicate
        return cls.create(
            model=model,
            input_processor=input_processor,
            encoder_max_num_tokens=encoder_max_num_tokens,
            configured_encoder_max_num_tokens=llm_args.encoder_max_num_tokens,
        )

    @classmethod
    def create(
        cls,
        *,
        model: MultimodalModelMixin,
        input_processor: BaseMultimodalDummyInputsBuilder,
        encoder_max_num_tokens: int | None,
        configured_encoder_max_num_tokens: int | None,
    ) -> "MultimodalItemScheduler":
        """Resolve the encoder budgets and build the scheduler.

        Item scheduling bounds four distinct MM encoder resources. They are owned in
        different places and measured in different units, so they are enumerated here once:

        * (A) encoder batch cardinality -- ``encoder_batch_size``, counting atomic MM items
          rather than model-internal attention sequences.
        * (B) encoder-forward workspace -- ``encoder_max_num_tokens``, in encoder attention
          tokens, clamped up to the largest atomic item; profiled by a direct full-budget
          encoder warmup.
        * (C) resident output bytes -- ``output_budget_bytes``, the maximum post-encoder
          embeddings produced by one legal encoder iteration, converted to bytes. Enforced
          by the scheduler; any capacity not materialized by warmup is reserved in
          KV-capacity estimation.
        * (D) reuse cache bytes -- ``encoder_cache_max_bytes`` may make the same
          ``TensorLRUCache`` larger than (C); it does not create a second pool.

        Prefill needs only the items in its current prompt window and releases an item after
        consuming it, so with context chunking the items in one context chunk unit must fit
        (C). Without chunking, admission rejects a request whose complete MM embedding exceeds (C).
        """
        if encoder_max_num_tokens is None:
            raise ValueError(
                "MM encoder item scheduling requires a token budget; set "
                "encoder_max_num_tokens or max_num_tokens"
            )
        max_tokens_per_item = _mm_max_tokens_per_item(model, input_processor)
        if not max_tokens_per_item:
            raise ValueError(
                "MM encoder item scheduling requires maximum-size multimodal profiling inputs"
            )
        if any(value <= 0 for value in max_tokens_per_item.values()):
            raise ValueError("get_mm_max_tokens_per_item() must return positive token counts")
        model_max_atomic_item_tokens = max(max_tokens_per_item.values())
        encoder_token_budget_base = encoder_max_num_tokens
        effective_encoder_token_budget = resolve_mm_encoder_token_budget(
            encoder_token_budget_base, model_max_atomic_item_tokens
        )
        if effective_encoder_token_budget > encoder_max_num_tokens:
            logger.warning_once(
                f"encoder_max_num_tokens={encoder_max_num_tokens} "
                "is smaller than the model's largest profiled atomic "
                f"multimodal item ({model_max_atomic_item_tokens}); "
                f"using {model_max_atomic_item_tokens} as the "
                "effective encoder runtime budget.",
                key="raise_encoder_max_num_tokens_for_atomic_item",
            )
            encoder_max_num_tokens = effective_encoder_token_budget

        attention_metadata_capacity = input_processor.get_mm_encoder_attention_metadata_capacity(
            encoder_max_num_tokens
        )
        if attention_metadata_capacity is not None:
            if not attention_metadata_capacity or any(
                value <= 0 for value in attention_metadata_capacity.values()
            ):
                raise ValueError(
                    "get_mm_encoder_attention_metadata_capacity() must "
                    "return nonempty positive capacities or None"
                )
        logger.info(
            "Multimodal encoder token budget: "
            f"configured={configured_encoder_max_num_tokens}, "
            f"base={encoder_token_budget_base}, "
            f"effective={encoder_max_num_tokens}, "
            f"model_atomic_max={model_max_atomic_item_tokens}, "
            "attention_capacity="
            f"{attention_metadata_capacity}."
        )
        output_budget_bytes, bytes_per_embedding = resolve_mm_encoder_output_budget(
            input_processor, encoder_max_num_tokens, model
        )

        layout = _active_encoder_layout(model)
        return cls(
            model=model,
            input_processor=input_processor,
            attention_metadata_capacity=attention_metadata_capacity,
            encoder_max_num_tokens=encoder_max_num_tokens,
            output_budget_bytes=output_budget_bytes,
            bytes_per_embedding=bytes_per_embedding,
            collective=layout is not None and layout.collective,
            # Replicated requests can select their encoder DP share on the host.
            # With attention DP, only the request owner stages inputs for sharing.
            defer_encoder_input_transfer=layout is not None
            and layout.distributes_items
            and not layout.collective,
        )

    @property
    def encoder_cache(self) -> TensorLRUCache[Any] | None:
        """The one model-owned encoder-output cache used by item scheduling."""
        return self.model._multimodal_encoder_cache

    def item_cache_keys(self, request: LlmRequest) -> list[Hashable] | None:
        """Return stable per-item cache keys, or ``None`` for request-local keys."""
        # Request inputs do not change after admission. Cache these keys so a
        # multi-iteration request does not rebuild them every time.
        state = request.py_mm_encoder_state
        if state is not None and not isinstance(state.stable_item_cache_keys, _Unset):
            return state.stable_item_cache_keys
        mm_data = request.py_multimodal_data
        try:
            item_metadata = get_multimodal_item_metadata(mm_data)
        except (TypeError, ValueError) as error:
            raise MultimodalEncoderRequestError(str(error)) from error
        # encoder_cache_max_bytes=0 also keeps live requests from sharing outputs.
        multimodal_config = getattr(
            getattr(self.model, "model_config", None), "multimodal_config", None
        )
        keys = (
            None
            if multimodal_config is None
            or multimodal_config.encoder_cache_max_bytes == 0
            or item_metadata is None
            or item_metadata.output_embedding_lengths is None
            else (
                self.model.build_encoder_cache_item_keys(
                    request.multimodal_hashes,
                    item_metadata.item_refs,
                    item_metadata.output_embedding_lengths,
                    request.cache_salt,
                )
            )
        )
        if state is not None:
            state.stable_item_cache_keys = keys
        return keys

    @staticmethod
    def _to_request_error(
        error: Exception, request_ids: Iterable[int]
    ) -> MultimodalEncoderRequestError | None:
        """Scope a request-level encoder error to ``request_ids``; ``None`` for a system error."""
        if isinstance(error, MultimodalEncoderRequestError):
            return error
        if isinstance(error, MultimodalEncoderContractError):
            request_error = MultimodalEncoderRequestError(str(error), request_ids=request_ids)
            request_error.__cause__ = error
            return request_error
        return None

    @torch.inference_mode()
    def forward_items(
        self,
        requests: list[LlmRequest],
        scheduled_items: dict[int, list[int]],
    ) -> None:
        """Encode selected producer items into their reserved cache entries.

        With a shared encoder pass, every TP rank enters, also with no items.
        A request error then fails only this rank's producers, and a system
        error on any rank makes every rank raise the same ``EncoderDpError``.
        """
        if not isinstance(self.model, MultimodalModelMixin):
            raise TypeError("Item-level MM scheduling requires MultimodalModelMixin")
        if not scheduled_items and not self.collective:
            return
        encoder_cache = self.encoder_cache
        if encoder_cache is None:
            raise RuntimeError("MM item scheduling requires a model-owned encoder cache")

        # A batch-level error cannot be traced to one output, so fail only the
        # scheduled producers. Requests that only share a scheduled entry keep
        # their references, and the next scheduling pass picks a new producer.
        producer_request_ids = scheduled_items.keys()
        prepare_error: Exception | None = None
        request_error: MultimodalEncoderRequestError | None = None
        try:
            encoder_inputs, output_targets, scheduled_cache_keys = self._prepare_items(
                requests, scheduled_items
            )
        except Exception as error:
            request_error = self._to_request_error(error, producer_request_ids)
            if not self.collective:
                raise request_error or error
            # This rank sends nothing, but still takes part in the shared pass.
            prepare_error = error
            encoder_inputs, output_targets, scheduled_cache_keys = [], [], set()
        if self.collective:
            # One CPU exchange per step shares which ranks have inputs and
            # which failed to prepare them, before any encoder TP work.
            status = (
                EncoderDpStatus.of(prepare_error)
                if request_error is None
                else EncoderDpStatus.REQUEST_ERROR
            )
            rows = self.model._exchange_encoder_status([int(bool(encoder_inputs)), status])
            raise_shared_system_error([row[1] for row in rows], prepare_error)
            if not any(row[0] for row in rows):
                if request_error is not None:
                    raise request_error
                return

        def requests_using_cache_keys(cache_keys: set[Hashable]) -> set[int]:
            return {
                request.request_id
                for request in requests
                if request.py_mm_encoder_state is not None
                and any(
                    cache_key in cache_keys
                    for cache_key in request.py_mm_encoder_state.item_cache_keys
                    if cache_key is not None
                )
            }

        # The encoder can hold the GIL while it waits on the device, so the host functions of the
        # previous graph replay must run first.
        drain_captured_hostfuncs()

        # The vision tower runs outside ModelCaller, so its TP all-reduces can
        # return NCCL window tensors here. The cache stores clones, so every
        # window lease produced by this batch ends with the scope. Request-level
        # failures, including this rank's own preparation failure, are raised
        # only after the scope has closed normally: a failed scope would
        # quarantine this batch's window buffers for the communicator's
        # lifetime while the executor keeps serving.
        pending_error = request_error
        # The embedding weight anchors the CUDA scope when this rank may have no CUDA
        # inputs: before deferred transfers, and on an empty rank of a shared pass.
        scope_inputs = (
            (encoder_inputs, self.model.text_embedding_layer.weight)
            if self._defer_encoder_input_transfer or self.collective
            else encoder_inputs
        )
        with discard_nccl_window_tensor_outputs(scope_inputs):
            outputs = []
            try:
                if self._defer_encoder_input_transfer:
                    outputs = self.model._forward_multimodal_encoder_items(
                        encoder_inputs, transfer_local_inputs=self._transfer_encoder_inputs
                    )
                elif self.collective:
                    caps = getattr(getattr(self.model, "model_config", None), "extra_attrs", {})
                    outputs = self.model._forward_multimodal_encoder_items(
                        encoder_inputs,
                        max_tokens=caps.get("encoder_max_num_tokens", self.encoder_max_num_tokens),
                        max_items=caps.get("encoder_batch_size", self.encoder_batch_size),
                    )
                else:
                    outputs = self.model.forward_multimodal_encoder_items(encoder_inputs)
            except Exception as error:
                pending_error = self._to_request_error(error, producer_request_ids)
                if pending_error is None:
                    raise
            if pending_error is None and len(outputs) != len(output_targets):
                pending_error = MultimodalEncoderRequestError(
                    "MM item encoder must return one output per item",
                    request_ids=producer_request_ids,
                )

            if pending_error is None:
                expected_dtype, expected_width = self._embedding_dtype_and_width()

                # Validate the entire batch before publishing any output. Otherwise a
                # bad later item could leave earlier items READY and later requests
                # admitted to prefill without committed outputs.
                for output, (item_idx, cache_key, expected_rows) in zip(
                    outputs, output_targets, strict=True
                ):
                    if (
                        not isinstance(output, torch.Tensor)
                        or output.shape != (expected_rows, expected_width)
                        or output.dtype != expected_dtype
                    ):
                        actual = (
                            f"a {output.dtype} tensor with shape {tuple(output.shape)}"
                            if isinstance(output, torch.Tensor)
                            else type(output).__name__
                        )
                        pending_error = MultimodalEncoderRequestError(
                            f"MM item {item_idx} must produce a {expected_dtype} tensor "
                            f"with shape ({expected_rows}, {expected_width}), got {actual}",
                            request_ids=requests_using_cache_keys({cache_key}),
                        )
                        break

            if pending_error is None:
                for output, (_, cache_key, _) in zip(outputs, output_targets, strict=True):
                    encoder_cache.commit(cache_key, output)
        if pending_error is not None:
            raise pending_error

        # Every scheduled key is now committed. One pass over the requests
        # also marks the items of requests that only share a committed entry.
        # Raw inputs stay on the request until its prefill completes: a later
        # item may still need encoding, and a released item is encoded again
        # if the request restarts its prefill.
        for request in requests:
            state = request.py_mm_encoder_state
            if state is not None:
                state.mark_cache_keys_ready(scheduled_cache_keys)

    def _embedding_dtype(self) -> torch.dtype:
        """Return the dtype of one MM encoder output."""
        return resolve_mm_encoder_embedding_dtype(self.model)

    def _embedding_dtype_and_width(self) -> tuple[torch.dtype, int]:
        """Return the dtype and row width of one MM encoder output."""
        expected_dtype = self._embedding_dtype()
        return expected_dtype, self.bytes_per_embedding // expected_dtype.itemsize

    def _prepare_items(
        self,
        requests: list[LlmRequest],
        scheduled_items: dict[int, list[int]],
    ) -> tuple[
        list[tuple[MultimodalParams, Sequence[int], str]],
        list[tuple[int, Hashable, int]],
        set[Hashable],
    ]:
        """Prepare local producer inputs without publishing cache entries."""
        request_by_id = {request.request_id: request for request in requests}
        encoder_items = []
        output_targets: list[tuple[int, Hashable, int]] = []
        scheduled_cache_keys: set[Hashable] = set()

        for request_id, item_indices in scheduled_items.items():
            request = request_by_id.get(request_id)
            if request is None:
                raise MultimodalEncoderRequestError(
                    f"Scheduled MM request {request_id} is no longer active",
                    request_ids={request_id},
                )
            state = request.py_mm_encoder_state
            if state is None:
                raise MultimodalEncoderRequestError(
                    f"Scheduled MM request {request_id} has no encoder item state",
                    request_ids={request_id},
                )
            multimodal_param = MultimodalParams(
                multimodal_data=request.py_multimodal_params.multimodal_data
            )
            embedding_lengths = state.embedding_lengths
            for item_idx in item_indices:
                cache_key = state.item_cache_keys[item_idx]
                if cache_key is None:
                    raise MultimodalEncoderRequestError(
                        f"Scheduled MM item {item_idx} has no cache key",
                        request_ids={request_id},
                    )
                scheduled_cache_keys.add(cache_key)
                encoder_items.append((multimodal_param, item_idx))
                output_targets.append((item_idx, cache_key, embedding_lengths[item_idx]))

        encoder_inputs = self.model.prepare_multimodal_encoder_inputs(encoder_items)
        if not self._defer_encoder_input_transfer:
            self._transfer_encoder_inputs(param for param, _, _ in encoder_inputs)
        return encoder_inputs, output_targets, scheduled_cache_keys

    def _transfer_encoder_inputs(self, encoder_inputs: Iterable[MultimodalParams]) -> None:
        for encoder_input in encoder_inputs:
            encoder_input.to_device(
                "multimodal_data",
                "cuda",
                pin_memory=prefer_pinned(),
                target_keywords=getattr(self.model, "multimodal_data_device_paths", None),
            )

    def build_multimodal_data_for_llm(
        self, request: LlmRequest, runtime: MultimodalRuntimeData | None = None
    ) -> dict[str, Any] | None:
        """Attach only the cached embedding rows consumed by this prefill chunk.

        The request keeps its original metadata and cache references. The
        returned per-forward payload marks its tensor as already chunk-local
        so the common gather can also slice any full-request peers in a batch.
        Only the items whose rows the chunk uses must be ready; earlier items
        may already be released and later items not yet encoded.
        """
        state = request.py_mm_encoder_state
        if state is None:
            if not getattr(self.model, "slices_attached_embeddings", True):
                return request.py_multimodal_data
            return slice_attached_embedding(
                request.py_multimodal_data, runtime, self._embedding_dtype()
            )
        encoder_cache = self.encoder_cache
        if encoder_cache is None:
            raise RuntimeError("MM request state requires an encoder cache")

        if runtime is None:
            item_indices = list(range(state.num_items))
            start, end = 0, None
        else:
            item_indices = get_mm_items_for_chunk(
                request, runtime.past_seen_token_num, runtime.chunk_end_pos
            )
            start = runtime.num_cached_mm_tokens
            end = start + runtime.num_mm_tokens_in_chunk
            # Make the row range relative to the first used item.
            first_row = sum(state.embedding_lengths[: item_indices[0]]) if item_indices else 0
            start -= first_row
            end -= first_row

        segments: list[torch.Tensor] = []
        for item_idx in item_indices:
            cache_key = state.item_cache_keys[item_idx]
            segment = (
                encoder_cache.get(cache_key, record_stats=False)
                if state.item_ready[item_idx]
                else None
            )
            if segment is None:
                raise MultimodalEncoderRequestError(
                    f"MM request {request.request_id} reached prefill before the encoder "
                    f"output of item {item_idx} was ready",
                    request_ids={request.request_id},
                )
            segments.append(segment)

        multimodal_data = dict(request.py_multimodal_data or {})
        # Requests served only by cache hits skip `forward_items`, and raw
        # inputs stay on the request until its prefill completes. Drop them
        # from this copy to keep them off the device; the cached outputs
        # replace them.
        strip_mm_encoder_inputs(multimodal_data)
        if segments:
            # Slice before joining: a long request must not copy all of its
            # cached output for every small LLM chunk. One segment stays a view.
            # TODO: Remove the remaining current-chunk join at the common LLM
            # fusion boundary in the separate embedding-materialization follow-up.
            embedding = _concat_embeddings(segments, start=start, end=end)
        else:
            # A chunk without MM rows still attaches an empty embedding so the
            # model does not encode this request inline.
            dtype, width = self._embedding_dtype_and_width()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            embedding = torch.empty((0, width), dtype=dtype, device=device)
        multimodal_data["multimodal_embedding"] = embedding
        multimodal_data["multimodal_embedding_is_chunk"] = True
        return multimodal_data
