# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

import contextlib
import copy
import itertools
import sys
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cached_property, partial, wraps
from inspect import getattr_static
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Dict,
    Hashable,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    final,
)

import torch
from torch.utils._pytree import tree_flatten

from tensorrt_llm._torch.distributed import Distributed, allgather
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.tensor_lru_cache import TensorLRUCache
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalInput,
    MultimodalItemMetadata,
    MultimodalItemPartition,
    MultimodalParams,
    MultimodalRuntimeData,
    get_multimodal_item_metadata,
    select_multimodal_fields,
    validate_multimodal_output_lengths,
)
from tensorrt_llm.inputs.multimodal_data import MEDIA_MODALITIES
from tensorrt_llm.logger import logger

from ..hostfunc import hostfuncs_pending
from ..nccl_window_tensor_scope import discard_nccl_window_tensor_outputs
from ..pyexecutor.runtime_hooks import DEFAULT_RUNTIME_HOOKS, RuntimeHooks, runtime_hooks_of
from .modeling_multimodal_utils import (
    _concat_embeddings,
    _normalize_encoder_embeddings,
    _store_chunked_prefill_embeddings,
    apply_prompt_embeds_overlay,
    find_input_mm_embeds,
    fuse_input_embeds,
    get_multimodal_embeddings,
    has_multimodal_input,
)
from .multimodal_encoder_data_parallel import (
    EncoderDpError,
    EncoderParallelLayout,
    MultimodalEncoderContractError,
    encoder_dp_error_guard,
    execute_encoder_dp_items,
    iter_encoder_rank_inputs,
    release_error_frames,
)


def _assemble_multimodal_encoder_embeddings(
    item_tensors: Dict[int, torch.Tensor], total_items: int
) -> torch.Tensor:
    """Copy prompt-ordered item embeddings into one contiguous tensor."""
    ordered = [item_tensors[i] for i in range(total_items)]
    first = ordered[0]
    if any(
        output.shape[1:] != first.shape[1:]
        or output.dtype != first.dtype
        or output.device != first.device
        for output in ordered[1:]
    ):
        raise ValueError(
            "MM encoder items for one request must have matching output shape, dtype, and device"
        )

    # The copy is intentional even for one item: cache hits alias cache-owned
    # storage, while this result must be independently owned by the request.
    return torch.cat([output.detach() for output in ordered], dim=0)


@dataclass(frozen=True)
class MultimodalEncoderSpec:
    """A tower, its checkpoint key prefix, and the modalities it encodes."""

    cls: type[torch.nn.Module]
    weight_prefix: str
    modalities: tuple[str, ...]


@dataclass(frozen=True)
class EncoderGroup:
    """Modalities served by one tower.

    The default builder calls the tower separately for each modality and
    compatible input shape. A custom builder controls its group's input
    layout: it batches in modality order and, within a modality, in request
    order and then payload-local item order.
    """

    modalities: Tuple[str, ...]
    """Ordered modality names that share this encoder. Defines the row
    layout of the encoder output tensor: first all items of
    `modalities[0]`, then all items of `modalities[1]`, etc."""

    encoder_fn: Callable[..., torch.Tensor]
    """Encoder call invoked as `encoder_fn(**build_batched_input(params))`.
    Returns a single tensor with one row per embedding, laid out per the
    contract above. When those rows are already in prompt order, the
    framework may return a row slice of this tensor without a copy, so it
    must not alias storage that a later call overwrites (for example, a CUDA
    graph's static output buffer); clone such outputs before returning
    them."""

    build_batched_input: Optional[Callable[[List[MultimodalParams]], Dict[str, Any]]] = None
    """Builds the kwargs dict passed to `encoder_fn`. Responsible for
    concatenating raw per-item tensors from `multimodal_data` across
    requests in the order described above. By default, the runtime batches
    the fields declared in the modality's input partitions."""


_before_group_tower = ContextVar[Callable[[], None] | None]("mm_before_group_tower", default=None)


def _run_group_tower(group: EncoderGroup, inputs: dict[str, Any]) -> torch.Tensor:
    before_tower = _before_group_tower.get()
    if before_tower is not None:
        before_tower()
    return group.encoder_fn(**inputs)


def _encoder_fields(
    data: dict[str, Any], partitions: dict[str, MultimodalItemPartition], item_count: int
) -> dict[str, tuple[int | None, Any]]:
    fields = {}
    for key, (axis, lengths) in partitions.items():
        value = data.get(key)
        if value is None:
            continue
        if axis is not None:
            if isinstance(value, torch.Tensor):
                if not -value.ndim <= axis < value.ndim:
                    raise MultimodalEncoderContractError(f"Invalid item axis {axis} for {key}")
                axis %= value.ndim
                size = value.shape[axis]
            elif isinstance(value, (list, tuple)) and axis == 0:
                size = len(value)
            else:
                raise MultimodalEncoderContractError(f"Invalid item axis {axis} for {key}")
            if (size if lengths is None else len(lengths)) != item_count:
                raise MultimodalEncoderContractError(
                    f"The {key} item count does not match the request's item metadata"
                )
            if lengths is not None and sum(lengths) != size:
                raise MultimodalEncoderContractError(
                    "Packed field size does not match its item lengths"
                )
        fields[key] = (axis, value)
    return fields


def _same_shared_value(left: Any, right: Any) -> bool:
    # A peer reconstructing transferred inputs may see separate objects for
    # fields that alias on the owner. TP peers must choose identical batches.
    if left is right and _before_group_tower.get() is None:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        # Comparing distinct CUDA tensors by value would synchronize the host.
        return (
            left.device.type == right.device.type == "cpu"
            and left.dtype == right.dtype
            and torch.equal(left, right)
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _same_shared_value(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same_shared_value(left[k], right[k]) for k in left
        )
    return isinstance(left, (int, float, str, bytes)) and left == right


def _tensor_list_layout(value: Sequence[Any]) -> set[tuple[Any, ...]]:
    layouts = set()
    for item in value:
        if isinstance(item, torch.Tensor):
            layouts.add((item.dtype, item.device, item.shape))
        elif isinstance(item, (list, tuple, dict)):
            leaves, structure = tree_flatten(item)
            tensors = tuple(
                (v.dtype, v.device, v.shape) for v in leaves if isinstance(v, torch.Tensor)
            )
            if tensors:
                layouts.add((structure, tensors))
    return layouts


def _compatible_field(first: tuple[int | None, Any], second: tuple[int | None, Any]) -> bool:
    axis, left = first
    other_axis, right = second
    if axis != other_axis or type(left) is not type(right):
        return False
    if axis is None:
        return _same_shared_value(left, right)
    if isinstance(left, torch.Tensor):
        return (
            left.dtype == right.dtype
            and left.device == right.device
            and left.shape[:axis] == right.shape[:axis]
            and left.shape[axis + 1 :] == right.shape[axis + 1 :]
        )
    return _tensor_list_layout(left) == _tensor_list_layout(right)


def _build_batched_input(fields: list[dict[str, tuple[int | None, Any]]]) -> dict[str, Any]:
    """Combine already placed fields, preserving singleton storage."""
    inputs = {}
    for key, (axis, first) in fields[0].items():
        if axis is None or len(fields) == 1:
            inputs[key] = first
        elif isinstance(first, torch.Tensor):
            inputs[key] = torch.cat([payload[key][1] for payload in fields], dim=axis)
        else:
            inputs[key] = type(first)(item for payload in fields for item in payload[key][1])
    return inputs


def _encoder_batch_slices(
    sizes: Iterable[tuple[int | None, int]], max_tokens: int, max_items: int
) -> Iterator[slice]:
    start = end = tokens = items = 0
    for index, (cost, count) in enumerate(sizes):
        if cost is None:
            cost = max_tokens + 1  # An unknown-size payload takes a call of its own.
        if index > start and (tokens + cost > max_tokens or items + count > max_items):
            yield slice(start, index)
            start = index
            tokens = items = 0
        tokens += cost
        items += count
        end = index + 1
    if end > start:
        yield slice(start, end)


def _encoder_payload_size(
    param: MultimodalParams, modalities: tuple[str, ...]
) -> tuple[int | None, int]:
    metadata = param.item_metadata
    assert metadata is not None  # Group members have already supplied an output layout.
    indices = [i for i, (m, _) in enumerate(metadata.item_refs) if m in modalities]
    costs = metadata.encoder_token_lengths
    return (sum(costs[i] for i in indices) if costs is not None else None, len(indices))


def _custom_encoder_batches(
    params: list[MultimodalParams],
    modalities: tuple[str, ...],
    model: object | None,
    max_tokens: int,
    max_items: int,
) -> Iterator[list[MultimodalParams]]:
    # Standalone towers use the same partition-based selector as the item scheduler.
    selector = model if isinstance(model, MultimodalModelMixin) else MultimodalModelMixin()
    members = []
    sizes = []
    for param in params:
        cost, count = _encoder_payload_size(param, modalities)
        if count > 1 and cost is not None and (count > max_items or cost > max_tokens):
            metadata = param.item_metadata
            assert metadata is not None and metadata.encoder_token_lengths is not None
            refs = metadata.item_refs
            indices = [i for i, (m, _) in enumerate(refs) if m in modalities]
            if all(metadata.input_partitions.get(refs[i][0]) for i in indices):
                # Later assembly expects each modality in its original payload order.
                indices.sort(key=lambda i: (modalities.index(refs[i][0]), refs[i][1]))
                for i in indices:
                    members.append((param, i))
                    sizes.append((metadata.encoder_token_lengths[i], 1))
                continue
        members.append((param, None))
        sizes.append((cost, count))

    for span in _encoder_batch_slices(sizes, max_tokens, max_items):
        if span.start == 0 and span.stop == len(members):
            yield params
            continue
        batch = []
        for intact, run in itertools.groupby(members[span], key=lambda item: item[1] is None):
            if intact:
                batch.extend(param for param, _ in run)
            else:
                batch.extend(
                    view for view, _, _ in selector.prepare_multimodal_encoder_inputs(list(run))
                )
        yield batch


def _validate_encoder_output_length(out: torch.Tensor, expected: int) -> None:
    if out.shape[0] != expected:
        raise MultimodalEncoderContractError(
            f"MM encoder returned {out.shape[0]} embeddings, item metadata expects {expected}"
        )


def _encode_modality(
    group: EncoderGroup,
    modality: str,
    params: list[MultimodalParams],
    max_tokens: int,
    max_items: int,
) -> torch.Tensor:
    """Batch compatible payloads and return their embeddings in request and local item order."""
    fields = []
    output_lengths = []
    request_indices = []
    owner = getattr(group.encoder_fn, "__self__", None)
    derive_partitions = getattr(owner, "get_multimodal_item_partitions", None)
    for request_index, param in enumerate(params):
        refs, lengths = param.get_item_layout()
        data = param.multimodal_data.get(modality)
        if data is None:
            continue
        item_lengths = [(i, n) for (m, i), n in zip(refs, lengths, strict=True) if m == modality]
        if not item_lengths:
            continue
        metadata = param.item_metadata
        assert metadata is not None
        partitions = metadata.input_partitions.get(modality)
        if derive_partitions is not None and data.keys() - (partitions or {}).keys():
            defaults = derive_partitions(param, modality)
            if defaults is not None:
                partitions = {**defaults, **(partitions or {})}
        if partitions is None:
            raise MultimodalEncoderContractError(
                f"The {modality} payload declares no input partitions"
            )
        payload = _encoder_fields(data, partitions, len(item_lengths))
        # A single request may carry a list of items with different shapes.
        if any(
            axis == 0 and isinstance(value, (list, tuple)) and len(_tensor_list_layout(value)) > 1
            for axis, value in payload.values()
        ):
            for index, length in sorted(item_lengths):
                request_indices.append(request_index)
                fields.append(
                    {
                        key: (axis, partitions[key].select(value, [index]))
                        for key, (axis, value) in payload.items()
                    }
                )
                output_lengths.append(length)
        else:
            request_indices.append(request_index)
            fields.append(payload)
            output_lengths.append(sum(length for _, length in item_lengths))

    batches: list[list[int]] = []
    for index, candidate in enumerate(fields):
        for batch in batches:
            first = fields[batch[0]]
            if first.keys() == candidate.keys() and all(
                _compatible_field(first[key], value) for key, value in candidate.items()
            ):
                batch.append(index)
                break
        else:
            batches.append([index])

    bounded_batches = []
    for batch in batches:
        # A heterogeneous request can contribute several fields of the same shape.
        # Apply capacity at request boundaries within this compatible batch.
        members = []
        sizes = []
        for i, indices in itertools.groupby(batch, key=request_indices.__getitem__):
            members.append(list(indices))
            sizes.append(_encoder_payload_size(params[i], (modality,)))
        for span in _encoder_batch_slices(sizes, max_tokens, max_items):
            bounded_batches.append(list(itertools.chain.from_iterable(members[span])))
    pieces = {}
    for batch in bounded_batches:
        out = _run_group_tower(group, _build_batched_input([fields[i] for i in batch]))
        lengths = [output_lengths[i] for i in batch]
        _validate_encoder_output_length(out, sum(lengths))
        if len(bounded_batches) == 1:
            return out
        pieces.update(zip(batch, out.split(lengths), strict=True))
    return torch.cat([pieces[i] for i in range(len(output_lengths))])


def _lengths_by_modality(
    item_layouts: Sequence[tuple[Sequence[tuple[str, int]], Sequence[int]]],
    modalities: Tuple[str, ...],
) -> Dict[str, List[int]]:
    """Split resolved output lengths into each group's payload-local order.

    Layouts describe whole requests, so only modalities in this encoder
    group contribute lengths (for example, image/video in a vision group
    while the same request's audio is handled by another group).

    Encoders batch in payload order, which can differ from prompt order.
    Modality-local indices restart for each request. For example::

        item_layouts = [
            ([("image", 1), ("video", 0), ("image", 0)], [20, 30, 10]),
            ([("audio", 0), ("image", 0)], [40, 50]),
        ]
        modalities = ("image", "video")
        # Result: {"image": [10, 20, 50], "video": [30]}

    These lengths split encoder outputs before restoring prompt order.
    """
    by_modality: Dict[str, List[int]] = {m: [] for m in modalities}
    for item_refs, lengths in item_layouts:
        if not item_refs:
            continue
        modality = item_refs[0][0]
        if (
            len(item_refs) == len(lengths)
            and modality in by_modality
            and all(
                item_modality == modality and index == expected
                for expected, (item_modality, index) in enumerate(item_refs)
            )
        ):
            by_modality[modality].extend(lengths)
            continue
        request_lengths: dict[str, list[tuple[int, int]]] = {m: [] for m in modalities}
        for (modality, index), length in zip(item_refs, lengths, strict=True):
            if modality in request_lengths:
                request_lengths[modality].append((index, length))
        for modality, indexed_lengths in request_lengths.items():
            by_modality[modality].extend(length for _, length in sorted(indexed_lengths))
    return by_modality


def _reorder_embeds_by_manifest(
    item_layouts: Sequence[tuple[Sequence[tuple[str, int]], Sequence[int]]],
    per_modality_embeds: Dict[str, torch.Tensor],
    per_modality_lengths: Dict[str, List[int]] | None = None,
) -> torch.Tensor:
    """Slice per-modality tensors item-by-item and concat in prompt order.

    If only one modality has items and every request lists them in encoder
    order, that modality's tensor is returned as is, without a copy.
    """
    if per_modality_lengths is None:
        per_modality_lengths = _lengths_by_modality(item_layouts, tuple(per_modality_embeds))
    populated_modalities = [
        (modality, embedding)
        for modality, embedding in per_modality_embeds.items()
        if per_modality_lengths.get(modality)
    ]
    if len(populated_modalities) == 1:
        modality, embedding = populated_modalities[0]
        prompt_order_matches_encoder = True
        for item_refs, _ in item_layouts:
            item_indices = [
                index for item_modality, index in item_refs if item_modality == modality
            ]
            if item_indices != list(range(len(item_indices))):
                prompt_order_matches_encoder = False
                break
        if prompt_order_matches_encoder:
            # A group with one populated modality already emits request and
            # item rows in prompt order. Empty peer modalities (for example,
            # video in an image-only Qwen batch) do not require a reorder.
            return embedding

    per_modality_row_starts: Dict[str, List[int]] = {
        m: list(itertools.accumulate(lens, initial=0)) for m, lens in per_modality_lengths.items()
    }

    slices: List[torch.Tensor] = []
    # Item indices are per-request per-modality; advance a cursor to
    # translate it into a global item index within `per_modality_embeds`.
    per_modality_cursor: Dict[str, int] = {m: 0 for m in per_modality_embeds}
    for item_refs, _ in item_layouts:
        req_counts: Dict[str, int] = {}
        for m, item_index in item_refs:
            if m not in per_modality_embeds:
                continue
            i = per_modality_cursor[m] + item_index
            starts = per_modality_row_starts[m]
            slices.append(per_modality_embeds[m][starts[i] : starts[i + 1]])
            req_counts[m] = req_counts.get(m, 0) + 1
        for m, c in req_counts.items():
            per_modality_cursor[m] += c
    if not slices:
        # Preserve encoder dtype/device and width when no item contributes rows.
        if per_modality_embeds:
            return torch.cat(list(per_modality_embeds.values()), dim=0)
        return torch.empty(0)
    return torch.cat(slices, dim=0)


def encode_multimodal_by_groups(
    mm_encoder_groups: Sequence["EncoderGroup"],
    multimodal_params: Sequence[MultimodalParams],
    model: object | None = None,
) -> torch.Tensor:
    """Run each group's encoder over its batched items and reorder into
    per-request prompt order.

    With the default builder, each call receives compatible items of one
    modality. Custom builders keep their group layout. The framework restores
    prompt order using the output lengths and item references in the request.

    Shared entry point for both the aggregated (`MultimodalModelMixin`) and
    mm-encoder-only (`Qwen3VisionModelBase.forward`) paths so the ordering
    contract lives in one place.
    """
    config = getattr(model, "model_config", None)
    attrs = getattr(config, "extra_attrs", {})
    max_tokens = attrs.get(
        "encoder_max_num_tokens", getattr(config, "max_num_tokens", None) or sys.maxsize
    )
    max_items = attrs.get("encoder_batch_size", sys.maxsize)
    per_modality_embeds: Dict[str, torch.Tensor] = {}
    per_modality_lengths: Dict[str, List[int]] = {}
    item_layouts = [mp.get_item_layout() for mp in multimodal_params]
    for group in mm_encoder_groups:
        group_params = []
        group_layouts = []
        for mp, layout in zip(multimodal_params, item_layouts, strict=True):
            if any(mp.multimodal_data.get(m) is not None for m in group.modalities):
                if not layout[0]:
                    raise MultimodalEncoderContractError(
                        "MM item metadata with output lengths is required for grouped encoding"
                    )
                group_params.append(mp)
                group_layouts.append(layout)
        if not group_params:
            continue
        lengths = _lengths_by_modality(group_layouts, group.modalities)
        per_modality_lengths.update(lengths)
        if group.build_batched_input is None:
            for modality in group.modalities:
                if lengths[modality]:
                    per_modality_embeds[modality] = _encode_modality(
                        group, modality, group_params, max_tokens, max_items
                    )
            continue
        pieces = {m: [] for m in group.modalities}
        for batch in _custom_encoder_batches(
            group_params, group.modalities, model, max_tokens, max_items
        ):
            out = _run_group_tower(group, group.build_batched_input(batch))
            batch_lengths = (
                lengths
                if batch is group_params
                else _lengths_by_modality(
                    [param.get_item_layout() for param in batch], group.modalities
                )
            )
            cursor = 0
            for m in group.modalities:
                total = sum(batch_lengths[m])
                pieces[m].append(out[cursor : cursor + total])
                cursor += total
            _validate_encoder_output_length(out, cursor)
        for m, outputs in pieces.items():
            per_modality_embeds[m] = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
    return _reorder_embeds_by_manifest(item_layouts, per_modality_embeds, per_modality_lengths)


if TYPE_CHECKING:
    from ..pyexecutor.guided_decoder import CapturableGuidedDecoder
    from ..pyexecutor.llm_request import LlmRequest


_MM_DATA_INPUT_MODALITY_KEYS = frozenset({"audio", "image", "video"})
_MM_AUX_STREAM: Optional[tuple[int, torch.cuda.Stream]] = None
_MM_ENCODER_CACHE_LOG_NAME = "mm_encoder_cache"


def _item_refs_cover_inputs(mm_data: dict, metadata: MultimodalItemMetadata) -> bool:
    modalities = {modality for modality, _ in metadata.item_refs}
    return all(
        modality in modalities
        for modality in _MM_DATA_INPUT_MODALITY_KEYS
        if mm_data.get(modality) is not None
    )


def _use_tower_item_layout(
    model: "MultimodalModelMixin", params: Sequence[MultimodalParams]
) -> bool:
    layout = _active_encoder_layout(model)
    if layout is None:
        return False
    if layout.distributes_items:
        return True
    return bool(params) and all(
        (metadata := param.item_metadata) is not None
        and metadata.output_embedding_lengths
        and param.multimodal_data.get("multimodal_embedding") is None
        and _item_refs_cover_inputs(param.multimodal_data, metadata)
        for param in params
    )


@dataclass
class _LocalEncoderCall:
    """A local hook call whose caller owns placement and timing."""

    model: "MultimodalModelMixin"
    keep_modality_outputs: bool = False
    outputs: list[torch.Tensor] | None = None


_local_encoder_call = ContextVar[_LocalEncoderCall | None]("mm_local_encoder_call", default=None)


@contextlib.contextmanager
def _local_encoder(
    model: "MultimodalModelMixin", *, keep_modality_outputs: bool = False
) -> Iterator[_LocalEncoderCall]:
    call = _LocalEncoderCall(model, keep_modality_outputs)
    token = _local_encoder_call.set(call)
    try:
        yield call
    finally:
        _local_encoder_call.reset(token)


def _get_per_modality_tower_embeddings(
    model: "MultimodalModelMixin",
    *,
    encoder_forward_fn: Callable[[Sequence[MultimodalParams]], torch.Tensor],
    multimodal_params: list[MultimodalParams],
) -> list[torch.Tensor]:
    """Pass inline towers' separate modality outputs to the existing cache and chunk handler."""

    def encode(params: list[MultimodalParams]) -> torch.Tensor | list[torch.Tensor]:
        if _use_tower_item_layout(model, params):
            return encoder_forward_fn(params)

        with _local_encoder(model, keep_modality_outputs=True) as call:
            primary = encoder_forward_fn(params)
        if call.outputs is None:
            return primary
        if call.outputs:
            # A model hook can transform the primary tensor after the tower returns.
            call.outputs[0] = primary
        return call.outputs

    return get_multimodal_embeddings(encode, multimodal_params)


def _encode_per_modality_tower(
    model: "MultimodalModelMixin",
    tower_forward: Callable[[list[MultimodalParams]], torch.Tensor | list[torch.Tensor]],
    modalities: Sequence[str],
    params: list[MultimodalParams],
) -> torch.Tensor:
    """Return the local tower's embeddings in prompt order."""
    call = _local_encoder_call.get()
    if call is not None and call.model is model and call.keep_modality_outputs:
        call.outputs = _normalize_encoder_embeddings(tower_forward(params))
        return call.outputs[0] if call.outputs else torch.empty(0)
    if not _use_tower_item_layout(model, params):
        return get_multimodal_embeddings(tower_forward, params)[0]

    outputs = _normalize_encoder_embeddings(tower_forward(params))
    if model.mm_encoder_groups:
        # Grouped towers already restore the selected items to prompt order.
        (embeddings,) = outputs
        return embeddings
    active = (m for m in modalities if any(p.multimodal_data.get(m) is not None for p in params))
    return _reorder_embeds_by_manifest(
        [param.get_item_layout() for param in params], dict(zip(active, outputs, strict=True))
    )


def _require_encoder_dp_metadata(mm_data: dict | None) -> MultimodalItemMetadata:
    metadata = get_multimodal_item_metadata(mm_data)
    if (
        metadata is None
        or not metadata.output_embedding_lengths
        or not _item_refs_cover_inputs(mm_data or {}, metadata)
    ):
        raise MultimodalEncoderContractError(
            "Encoder data parallelism requires item records with output_embedding_lengths "
            "for every raw input modality."
        )
    return metadata


def _built_encoder_layout(model: "MultimodalModelMixin") -> EncoderParallelLayout | None:
    return model.model_config._mm_encoder_parallel_layout


def _active_encoder_layout(model: "MultimodalModelMixin") -> EncoderParallelLayout | None:
    """Return a layout only for a configured model that built an encoder."""
    if getattr(model, "supports_mm_encoder_data_parallel", False) is not True:
        return None
    return _built_encoder_layout(model) if model._encoder_dp_configured else None


def _has_encoder_dp_config(config: ModelConfig | None) -> bool:
    mm_config = getattr(config, "multimodal_config", None)
    return getattr(mm_config, "encoder_data_parallel_size", None) is not None


class _PropertyConfigAllocator:
    """Resolve a config property after the most-derived constructor has installed its backing."""

    def __init__(self, new):
        self.new = new

    def __get__(self, instance, owner):
        new = self.new

        # Class decorators can generate the initializer after the class is defined.
        @wraps(owner.__init__ if new is object.__new__ else new)
        def allocate(cls, *args, **kwargs):
            init = cls.__init__
            if (
                vars(cls).get("__new__") is self
                and getattr(init, "_encoder_dp_owner", None) is not cls
            ):

                @wraps(init)
                def initialize(model, *args, **kwargs):
                    init(model, *args, **kwargs)
                    if type(model) is cls:
                        model._encoder_dp_configured = _has_encoder_dp_config(
                            getattr(model, "model_config", None)
                        )

                initialize._encoder_dp_owner = cls
                cls.__init__ = initialize
            if new is object.__new__:
                return new(cls)
            return new(cls, *args, **kwargs)

        return allocate


def make_multimodal_encoder_model_config(model_config: ModelConfig) -> ModelConfig:
    """Resolve encoder TP/DP independently of the language model mapping.

    An omitted encoder setting preserves existing model-specific behavior.
    Explicit DP divides the LLM TP group into encoder TP subgroups. The copied
    config shares the engine's module registry with the language model.
    """
    encoder_config = copy.deepcopy(
        model_config, {id(model_config.extra_attrs): model_config.extra_attrs}
    )
    if not _has_encoder_dp_config(model_config):
        return encoder_config
    layout = EncoderParallelLayout.from_config(model_config)
    # Only workers that build an encoder publish a layout for item scheduling.
    model_config._mm_encoder_parallel_layout = layout
    return encoder_config.copy_with(mapping=layout.mapping)


def _build_request_multimodal_input(
    request: "LlmRequest", cache_enabled: bool
) -> Optional[MultimodalInput]:
    """Build the encoder-cache key metadata carried by one request."""
    if not cache_enabled:
        return None
    params = getattr(request, "py_multimodal_params", None)
    if params is not None and params.multimodal_input is not None:
        return params.multimodal_input
    hashes = request.multimodal_hashes
    if hashes is None:
        return None
    multimodal_input = MultimodalInput.from_components(
        hashes,
        request.multimodal_positions,
        request.multimodal_lengths,
        mm_item_run_cu_offsets=request.multimodal_item_run_cu_offsets,
        mm_run_positions=request.multimodal_run_positions,
        mm_run_lengths=request.multimodal_run_lengths,
    )
    if params is not None:
        params.multimodal_input = multimodal_input
    return multimodal_input


def _get_mm_aux_stream(max_prefetch_ahead: int = 0) -> Optional[torch.cuda.Stream]:
    """Return the side CUDA stream used for multimodal encoder prefetch.

    Returns `None` when side-stream prefetch is disabled, CUDA is unavailable,
    or the current stream is being captured. The cache intentionally keeps only
    one stream because executor processes are expected to run on one current
    CUDA device; if the current device changes, the cached stream is replaced.
    """
    global _MM_AUX_STREAM

    if max_prefetch_ahead <= 0:
        return None
    if not torch.cuda.is_available():
        return None
    if torch.cuda.is_current_stream_capturing():
        return None

    device = torch.cuda.current_device()
    if _MM_AUX_STREAM is None or _MM_AUX_STREAM[0] != device:
        _MM_AUX_STREAM = (device, torch.cuda.Stream(device=device))
        logger.warning_once(
            f"Using multimodal encoder side stream on CUDA device {device} "
            f"with encoder_side_stream_max_ahead={max_prefetch_ahead}. "
            "This may increase peak GPU memory usage because raw multimodal "
            "encoder inputs and computed embeddings can be resident before "
            "request prefill.",
            key=f"mm_aux_stream_used_device_{device}",
        )
    return _MM_AUX_STREAM[1]


@contextlib.contextmanager
def _run_on_aux_stream(aux_stream: torch.cuda.Stream) -> Iterator[torch.cuda.Event]:
    """Run a block on `aux_stream` independently of the caller stream.

    Yields a CUDA event recorded on `aux_stream` when the block exits. Callers
    can wait on that event from another stream before consuming tensors written
    in the block.

    No entrance barrier is enforced: cross-iter MM encoder prefetch operates on
    data disjoint from the current iteration's batch, so serializing aux-stream
    work behind the caller stream would eliminate the overlap this stream
    exists for.
    """
    exit_event = torch.cuda.Event()
    with torch.cuda.stream(aux_stream):
        try:
            yield exit_event
        finally:
            # Keep the sync point valid even if the block raises after queuing
            # aux-stream work.
            exit_event.record()


@dataclass(frozen=True)
class PreparedLlmInputs:
    """Prepared inputs returned by `MultimodalModelMixin`."""

    input_ids: Optional[torch.Tensor]
    inputs_embeds: Optional[torch.Tensor]
    extra_embeds: Sequence[torch.Tensor] = ()


@dataclass(frozen=True)
class EncoderCachePartition:
    """Per-item cache partition for a single `MultimodalParams`.

    `hits` maps item index to its cached embedding row-block; `miss_indices` lists item
    indices that still require encoder work; `keys` is aligned to item order so miss
    embeddings can be written back after they are computed.

    `keys` always spans every item in the request -- full embedding assembly needs the total
    item count, and misses are written back by item index. `hits` and `miss_indices` instead
    cover only `looked_up`, the indices the caller asked about. The item scheduler passes the
    subset it picked for this iteration, so items it has no budget for yet are not touched: an
    LRU `get` refreshes recency, and probing an item the caller cannot encode would reorder
    eviction against items that are actually in flight.
    """

    hits: Dict[int, torch.Tensor]
    miss_indices: list[int]
    keys: list[Hashable]
    looked_up: list[int]

    @property
    def is_full_hit(self) -> bool:
        return bool(self.looked_up) and not self.miss_indices

    @property
    def is_full_miss(self) -> bool:
        return bool(self.looked_up) and not self.hits


def _run_encoder_on_replica(
    model: "MultimodalModelMixin", params: Sequence[MultimodalParams]
) -> torch.Tensor:
    """Run an already assigned batch, or a full local workspace profiling batch."""
    with _local_encoder(model):
        return model._run_multimodal_encoder(params)


class MultimodalModelMixin:
    """Template-method mixin for PyTorch multimodal causal LM models.

    Concrete model forwards can call `prepare_multimodal_inputs` while keeping their explicit
    language-model delegation.

    Models that support encoder data parallelism build their towers from the encoder config
    and run them through `_run_multimodal_encoder`. The shared path assigns the items to
    replicas and returns their embeddings in prompt order.

    Current limitations:

    * The persistent multimodal encoder cache stores per-item embeddings for the items in the
      common item record, across modalities. A `MultimodalParams` object carrying a modality
      payload that the record does not list bypasses the cache.
    * A partially cached `MultimodalParams` is handled by encoding only its miss items
      and interleaving cached items back in original per-item order. The default
      `build_multimodal_encoder_input` selects fields declared by
      `get_multimodal_item_partitions`. Undeclared models retain legacy stacked/packed inference.
    """

    llm_requires_input_ids: ClassVar[bool] = False
    """Pass the original IDs and active multimodal embeddings to a decoder that places them."""

    supports_vision_gpu_normalize: ClassVar[bool] = False
    """Whether the model accepts processor-described raw vision pixels."""

    supports_encoder_cache: ClassVar[bool] = False
    """Whether the model's production forward path uses the persistent encoder cache."""

    fuses_prompt_embeds: ClassVar[bool] = True
    """Whether ``forward`` takes ``prompt_embeds_overlay`` and applies it after multimodal fusion."""

    supports_mm_encoder_item_scheduling: ClassVar[bool] = False
    """Whether the model supports item-level MM encoder scheduling: it implements the item-encode
    forward and pairs with a processor that overrides
    `BaseMultimodalInputProcessor.get_mm_item_metadata`. This is the executor-layer gate for
    item scheduling."""

    supports_multimodal_breakable_cuda_graph: ClassVar[bool] = False
    """Whether text and media steps can replay one breakable prefill graph of the language model.

    Set this to True on the wrapper when `prepare_breakable_cuda_graph_inputs` stages every
    per-step input the language model reads. The decoder must accept `inputs_embeds` without
    host-dependent work. The engine checks the decoder class.
    """

    supports_mm_encoder_data_parallel: ClassVar[bool] = False

    uses_dynamic_encoder_groups: ClassVar[bool] = False
    """The local hook builds encoder groups from its inputs."""

    # TODO: Move capability declarations into the planned single
    # SupportsMultimodal Protocol; keep shared execution in this mixin
    # and encoder attention-metadata setup in MultimodalEncoderMixin.
    supported_encoder_attention_backends: ClassVar[dict[str, frozenset[str]]] = {}
    """Public backends by logical encoder; an empty set marks fixed attention."""

    _inputs_embeds_conflict: ClassVar[tuple[type[Exception], str] | None] = (
        ValueError,
        "MultimodalModelMixin.forward received both caller-supplied inputs_embeds "
        "and multimodal-derived inputs_embeds. These paths are mutually exclusive; "
        "pass at most one.",
    )
    model_config: ModelConfig
    _encoder_dp_configured: bool = False
    _multimodal_encoder_cache: Optional[TensorLRUCache] = None
    _encoder_forward_context: Callable[[], contextlib.AbstractContextManager[None]] | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.supports_mm_encoder_data_parallel and isinstance(
            getattr(cls, "model_config", None), property
        ):
            prior = getattr_static(cls, "__new__")
            new = prior.new if isinstance(prior, _PropertyConfigAllocator) else cls.__new__
            cls.__new__ = _PropertyConfigAllocator(new)

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "model_config" and self.supports_mm_encoder_data_parallel:
            self._encoder_dp_configured = _has_encoder_dp_config(value)

    @classmethod
    def _cast_multimodal_encoder_dtype(
        cls,
        module: torch.nn.Module,
        dtype: torch.dtype,
    ) -> torch.nn.Module:
        """Cast a multimodal encoder dtype without materializing meta tensors."""

        def convert(tensor: torch.Tensor) -> torch.Tensor:
            if not (tensor.is_floating_point() or tensor.is_complex()):
                return tensor
            if tensor.device == torch.device("meta"):
                return torch.empty_like(tensor, dtype=dtype)
            return tensor.to(dtype=dtype)

        return module._apply(convert)

    mm_encoder_groups: Sequence[EncoderGroup] = ()
    """Groups of modalities that share an encoder call.

    Inline and standalone encoders pass these groups to `encode_multimodal_by_groups`.
    Set them on the class, or on the instance when `encoder_fn` binds to an instance method.
    For media that need encoding in a declared group, request admission requires
    exact per-item output lengths.
    """

    @property
    def multimodal_data_device_paths(self) -> list[str] | None:
        """Use tower declarations even on workers without local encoders."""
        specs = getattr(type(self), "mm_encoders", None)
        if not specs:
            return None
        towers = (
            self.mm_encoders.values() if self.mm_encoders else (spec.cls for spec in specs.values())
        )
        declarations = [getattr(tower, "multimodal_data_device_paths", None) for tower in towers]
        if all(paths is None for paths in declarations):
            return None
        return list(
            dict.fromkeys(path for paths in declarations if paths is not None for path in paths)
        )

    def _active_encoders(self, data: dict) -> list[str]:
        remaining = {m for m in MEDIA_MODALITIES if data.get(m) is not None}
        active = []
        for name in self.mm_encoders:
            modalities = type(self).mm_encoders[name].modalities
            if any(data.get(m) is not None for m in modalities):
                active.append(name)
                remaining.difference_update(modalities)
        if remaining:
            raise ValueError(f"No local multimodal encoder supports {sorted(remaining)}")
        return active

    def _encode_request(self, param: MultimodalParams) -> torch.Tensor:
        active = self._active_encoders(param.multimodal_data)
        if not active:
            raise ValueError("Raw multimodal inputs require a local encoder for their modalities.")
        if len(active) == 1:
            return self.mm_encoders[active[0]](param)

        refs, lengths = param.get_item_layout()
        if not refs:
            raise ValueError(
                "Encoding a request with multiple towers requires item_refs and output embedding lengths"
            )
        items = {}
        for name in active:
            modalities = type(self).mm_encoders[name].modalities
            tower_items = {
                index: length
                for index, ((modality, _), length) in enumerate(zip(refs, lengths, strict=True))
                if modality in modalities
            }
            embeds = self.mm_encoders[name](param)
            items.update(zip(tower_items, embeds.split(list(tower_items.values())), strict=True))
        if len(items) != len(refs):
            raise ValueError("item_refs must identify items from the request's active encoders")
        return _assemble_multimodal_encoder_embeddings(items, len(refs))

    def encode_multimodal_inputs(
        self, multimodal_params: Sequence[MultimodalParams]
    ) -> torch.Tensor:
        """Encode the selected requests in batch order and their items in prompt order."""
        if not hasattr(type(self), "mm_encoders"):
            groups = self.mm_encoder_groups
            if not groups:
                raise NotImplementedError
            return encode_multimodal_by_groups(groups, multimodal_params, self)
        embeds = [self._encode_request(param) for param in multimodal_params]
        return embeds[0] if len(embeds) == 1 else torch.cat(embeds)

    def validate_request(self, request: "LlmRequest") -> None:
        """Validate the prompt against the local towers declared by the model."""
        encoders = getattr(self, "mm_encoders", None)
        if not encoders:
            return
        if request.py_multimodal_data:
            self._active_encoders(request.py_multimodal_data)
        for tower in encoders.values():
            validate = getattr(tower, "validate_request", None)
            if validate is not None:
                validate(request)

    def validate_multimodal_request_data(self, mm_data: dict) -> None:
        """Admission-time validation of one request's multimodal payload.

        Called from `PyExecutor._validate_request` before activation; raise
        `ValueError` to reject just this request. Conditions a model would
        reject inside `forward` belong here instead: a forward-time failure
        is handled batch-wide and fails every request scheduled alongside
        the bad one. Overrides should call `super().validate_multimodal_request_data(mm_data)`
        to retain the length check for declared encoder groups.
        """
        if mm_data.get("multimodal_embedding") is None and any(
            mm_data.get(modality) is not None
            for group in self.mm_encoder_groups
            for modality in group.modalities
        ):
            validate_multimodal_output_lengths(mm_data)

    @final
    def _run_multimodal_encoder(
        self,
        multimodal_params: Sequence[MultimodalParams],
    ) -> torch.Tensor:
        """Return the encoder embeddings for these requests in prompt order."""
        call = _local_encoder_call.get()
        if call is not None and call.model is self:
            return self.encode_multimodal_inputs(multimodal_params)
        layout = _active_encoder_layout(self)
        if layout is not None and layout.distributes_items:
            return _concat_embeddings(
                self._encode_multimodal_inputs_dp(multimodal_params, self.encode_multimodal_inputs)
            )
        if self._encoder_forward_context is None:
            return self._call_local_encoder(
                self.encode_multimodal_inputs, multimodal_params, layout
            )
        with self._encoder_forward_context():
            return self._call_local_encoder(
                self.encode_multimodal_inputs, multimodal_params, layout
            )

    def _call_local_encoder(
        self,
        encode: Callable[[Sequence[MultimodalParams]], torch.Tensor],
        params: Sequence[MultimodalParams],
        layout: EncoderParallelLayout | None,
    ) -> torch.Tensor:
        """Share preparation and validation failures before each encoder TP call."""
        if (
            layout is None
            or layout.tp_size == 1
            or not (self.uses_dynamic_encoder_groups or self.mm_encoder_groups)
        ):
            return encode(params)
        exchange = self._exchange_encoder_status
        if layout.dp_size > 1:
            # Replicas can receive different numbers of local tower calls.
            exchange = partial(Distributed.get(layout.mapping).tp_allgather_int64, prefer_cpu=True)
        try:
            with contextlib.ExitStack() as phase:
                phase.enter_context(encoder_dp_error_guard(exchange))

                def before_tower() -> None:
                    # Close the prior phase only after the next tower's inputs are ready.
                    # A peer failing between calls closes its phase with the exception.
                    phase.close()
                    phase.enter_context(encoder_dp_error_guard(exchange))

                token = _before_group_tower.set(before_tower)
                try:
                    return encode(params)
                finally:
                    _before_group_tower.reset(token)
        except EncoderDpError as error:
            if layout.dp_size == 1:
                raise
            # Only this replica has agreed on the error. Let the outer guard
            # share it with every replica before the output gather.
            raise RuntimeError(str(error)) from error

    def prepare_multimodal_encoder_inputs(
        self,
        selected_items: Sequence[tuple[MultimodalParams, int]],
    ) -> list[tuple[MultimodalParams, Sequence[int], str]]:
        """Slice the requested items in scheduler order before the input transfer."""
        return self._prepare_multimodal_encoder_inputs(selected_items)

    def _prepare_multimodal_encoder_inputs(
        self,
        selected_items: Sequence[tuple[MultimodalParams, int]],
        *,
        reuse_prepared_runs: bool = False,
    ) -> list[tuple[MultimodalParams, Sequence[int], str]]:
        """Build selected item encoder inputs before the caller performs H2D.

        Adjacent items from the same request and modality are sliced in one
        call. That is not just tidier: the packed-layout slicer splits the
        request's whole pixel payload and concatenates the chosen pieces, so
        slicing item-by-item re-splits the payload N times and copies each
        item separately.

        Args:
            selected_items: `(request params, item index)` pairs in scheduler-selected order.
            reuse_prepared_runs: Allow reusing a previously sliced param when its full run
                is selected in order.

        Returns:
            Tuples of `(sliced encoder params, per-item embedding row counts, modality)`, in
            input order. Flattening the row-count lists recovers the per-item sequence.
        """
        encoder_inputs: list[tuple[MultimodalParams, Sequence[int], str]] = []
        for (
            multimodal_param,
            run_indices,
            modality,
            item_metadata,
        ) in self._runs_by_request_modality(selected_items):
            item_refs = item_metadata.item_refs
            if reuse_prepared_runs and run_indices == list(range(len(item_refs))):
                encoder_inputs.append(
                    (multimodal_param, item_metadata.output_embedding_lengths, modality)
                )
                continue
            # The two slicers take different index spaces. The raw-tensor
            # slicer indexes the modality's own payload, so it gets the
            # modality-local indices (plus the modality, which also lets it
            # slice out of an interleaved request); the parallel metadata is
            # prompt-ordered across modalities, so it gets the global ones.
            try:
                residual = self.build_multimodal_encoder_input(
                    multimodal_param,
                    [item_refs[i][1] for i in run_indices],
                    modality=modality,
                )
                self._apply_metadata_slice(
                    residual, multimodal_param, run_indices, item_metadata=item_metadata
                )
            except MultimodalEncoderContractError:
                raise
            except (KeyError, IndexError, TypeError, ValueError) as error:
                raise MultimodalEncoderContractError(
                    f"Invalid multimodal encoder item input: {error}"
                ) from error
            encoder_inputs.append(
                (
                    residual,
                    residual.item_metadata.output_embedding_lengths,
                    modality,
                )
            )
        return encoder_inputs

    @staticmethod
    def _runs_by_request_modality(
        selected_items: Sequence[tuple[MultimodalParams, int]],
    ) -> Iterator[tuple[MultimodalParams, list[int], str, MultimodalItemMetadata]]:
        """Split scheduler order into maximal same-request, same-modality runs.

        Only adjacent items merge, preserving scheduler order. Reuse the item
        metadata validated at the input boundary or executor admission.
        """
        run_param: Optional[MultimodalParams] = None
        run_modality: Optional[str] = None
        run_metadata: Optional[MultimodalItemMetadata] = None
        run_indices: list[int] = []
        for multimodal_param, item_idx in selected_items:
            try:
                metadata = (
                    run_metadata
                    if multimodal_param is run_param
                    else multimodal_param.item_metadata
                )
            except (TypeError, ValueError) as error:
                raise MultimodalEncoderContractError(str(error)) from error
            if metadata is None or metadata.output_embedding_lengths is None:
                raise MultimodalEncoderContractError(
                    "MM item metadata with output lengths is required for item encoding"
                )
            if item_idx < 0 or item_idx >= len(metadata.item_refs):
                raise MultimodalEncoderContractError(
                    f"MM item index {item_idx} is out of range for {len(metadata.item_refs)} item(s)"
                )
            modality = metadata.item_refs[item_idx][0]
            if run_indices and (multimodal_param is not run_param or modality != run_modality):
                yield run_param, run_indices, run_modality, run_metadata
                run_indices = []
            run_param, run_modality, run_metadata = multimodal_param, modality, metadata
            run_indices.append(item_idx)
        if run_indices:
            yield run_param, run_indices, run_modality, run_metadata

    def forward_multimodal_encoder_items(
        self,
        encoder_inputs: Sequence[tuple[MultimodalParams, Sequence[int], str]],
    ) -> list[torch.Tensor]:
        """Encode prepared inputs and return one tensor per item in scheduler order."""
        return self._forward_multimodal_encoder_items(encoder_inputs)

    def _forward_multimodal_encoder_items(
        self,
        encoder_inputs: Sequence[tuple[MultimodalParams, Sequence[int], str]],
        *,
        max_tokens: Optional[int] = None,
        max_items: Optional[int] = None,
        transfer_local_inputs: Callable[[Iterable[MultimodalParams]], None] | None = None,
    ) -> list[torch.Tensor]:
        """Forward prepared MM encoder inputs in scheduler item order.

        Args:
            encoder_inputs: Tuples returned by `prepare_multimodal_encoder_inputs`. Consecutive
                inputs with the same modality or a shared custom builder are encoded together.
            max_tokens: Encoder input tokens of one encoder step.
            max_items: Items of one encoder step. With a shared encoder TP pass, the batches of
                several ranks run as one encoder call while they fit both limits together.
            transfer_local_inputs: Stages this DP replica's inputs after placement when provided.

        Returns:
            One encoder output tensor **per item** (not per input tuple). Each tensor has the
            declared embedding row count and retains scheduler input order.
        """
        layout = _active_encoder_layout(self)
        if layout is None or not layout.collective:
            if layout is not None and layout.distributes_items and encoder_inputs:
                return self._encode_prepared_multimodal_items(
                    encoder_inputs, transfer_local_inputs=transfer_local_inputs
                )
            return self._forward_multimodal_encoder_items_local(encoder_inputs)

        outputs: list[torch.Tensor] = []
        owner_error: MultimodalEncoderContractError | None = None
        # Visit one bounded group of owners' batches at a time. Cache state and
        # returned embeddings remain on the rank that owns the original requests.
        for group in iter_encoder_rank_inputs(
            encoder_inputs,
            mapping=self.model_config.mapping,
            exchange_status=self._exchange_encoder_status,
            max_tokens=max_tokens,
            max_items=max_items,
        ):
            try:
                group_outputs = self._forward_shared_encoder_group(group)
            except MultimodalEncoderContractError as error:
                # Only this rank's requests fail; the later groups still run.
                # The error's frames must not keep this group's buffers alive.
                owner_error = release_error_frames(error)
            else:
                if group_outputs is not None:
                    outputs = group_outputs
                # This rank's outputs keep at most one group's outputs alive.
                del group_outputs
            # Drop this group's inputs before the next group's are allocated.
            del group
        if owner_error is not None:
            raise owner_error
        return outputs

    def _forward_shared_encoder_group(
        self,
        group: Sequence[tuple[int, Sequence[tuple[MultimodalParams, Sequence[int], str]]]],
    ) -> Optional[list[torch.Tensor]]:
        """Encode a group of owners' batches on every rank.

        Returns this rank's outputs, or ``None`` when it owns no batch in the
        group. A request error fails only the owner's requests: every rank
        gets the error, and only the owner raises it. An error in a group of
        several owners cannot be traced to one owner, so every rank then
        encodes each owner alone.
        """
        tp_rank = self.model_config.mapping.tp_rank
        encoder_inputs = [encoder_input for _, inputs in group for encoder_input in inputs]
        # Encoder DP assigns the whole batch to replicas. Shared encoder TP
        # combines adjacent inputs when they use the same tower builder.
        if self._encoder_parallel_layout.distributes_items:
            runs = [encoder_inputs]
            encode = self._encode_prepared_multimodal_items
        else:
            runs = self._encoder_item_runs(encoder_inputs)
            encode = self._encode_multimodal_item_run
        shared_outputs: list[torch.Tensor] = []
        try:
            for run in runs:
                with encoder_dp_error_guard(self._exchange_encoder_status):
                    shared_outputs.extend(encode(run))
        except MultimodalEncoderContractError:
            shared_outputs.clear()
            if len(group) == 1:
                if group[0][0] == tp_rank:
                    raise
                return None
            outputs, own_error = None, None
            for entry in group:
                try:
                    entry_outputs = self._forward_shared_encoder_group([entry])
                except MultimodalEncoderContractError as error:
                    # Keep going: the other ranks still encode the later owners.
                    own_error = release_error_frames(error)
                else:
                    outputs = entry_outputs if entry_outputs is not None else outputs
            if own_error is not None:
                raise own_error
            return outputs
        start = 0
        for owner, inputs in group:
            num_items = sum(len(lengths) for _, lengths, _ in inputs)
            if owner == tp_rank:
                own_outputs = shared_outputs[start : start + num_items]
                if len(group) == 1:
                    return own_outputs
                # Copy this rank's embeddings so the group's output can be
                # freed before the next group runs.
                return list(torch.cat(own_outputs).split([o.shape[0] for o in own_outputs]))
            start += num_items
        return None

    def _encoder_item_runs(
        self, encoder_inputs: Sequence[tuple[MultimodalParams, Sequence[int], str]]
    ) -> Iterator[list[tuple[MultimodalParams, Sequence[int], str]]]:
        run = []
        for entry in encoder_inputs:
            modality = entry[2]
            if (
                run
                and run[-1][2] != modality
                and not any(
                    group.build_batched_input is not None
                    and run[-1][2] in group.modalities
                    and modality in group.modalities
                    for group in self.mm_encoder_groups
                )
            ):
                yield run
                run = []
            run.append(entry)
        if run:
            yield run

    def _encode_multimodal_item_run(
        self, run: Sequence[tuple[MultimodalParams, Sequence[int], str]]
    ) -> list[torch.Tensor]:
        embeddings = self._run_multimodal_encoder([param for param, _, _ in run])
        lengths = [n for _, item_lengths, _ in run for n in item_lengths]
        expected_length = sum(lengths)
        if embeddings.shape[0] != expected_length:
            raise MultimodalEncoderContractError(
                f"MM encoder output length {embeddings.shape[0]} does not "
                f"match the {expected_length} rows declared by the selected items"
            )
        return list(embeddings.split(lengths))

    def _forward_multimodal_encoder_items_local(
        self,
        encoder_inputs: Sequence[tuple[MultimodalParams, Sequence[int], str]],
    ) -> list[torch.Tensor]:
        return [
            output
            for run in self._encoder_item_runs(encoder_inputs)
            for output in self._encode_multimodal_item_run(run)
        ]

    @property
    def multimodal_token_ids(self) -> Optional[Sequence[int] | torch.Tensor]:
        """Return placeholder token ids in `input_ids` replaced by MM embeds.

        These are sentinel token positions whose text embeddings are replaced
        by multimodal embeddings. Return `None` to use the out-of-vocabulary
        sentinel behavior in `fuse_input_embeds`.
        """
        return None

    @property
    def text_embedding_layer(self):
        """Return the token embedding layer used by `fuse_input_embeds`.

        Defaults to the language model's `model.embed_tokens`.
        """
        return self.language_model.model.embed_tokens

    def prepare_breakable_cuda_graph_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Normalize language-model body inputs for breakable prefill graph capture and replay.

        Text and multimodal calls both pass `[num_tokens, hidden_size]` embeddings from
        `text_embedding_layer`, so they share one captured body. Models with other per-step
        body inputs extend this hook.
        """
        prepared_inputs = dict(inputs)
        if prepared_inputs.get("inputs_embeds") is None:
            input_ids = prepared_inputs.get("input_ids")
            if input_ids is None:
                raise ValueError("Breakable multimodal prefill requires token IDs or embeddings")
            prepared_inputs["inputs_embeds"] = self.text_embedding_layer(input_ids)
        prepared_inputs["input_ids"] = None
        return prepared_inputs

    def breakable_cuda_graph_input_buffers(self) -> tuple[torch.Tensor, ...]:
        """Return buffers that prepared body inputs view and that the model writes before each
        body call. Breakable prefill graphs read them in place instead of a staged copy."""
        return ()

    @property
    def embedding_dim(self) -> int:
        """Width of a multimodal embedding stored in the encoder cache."""
        return self.text_embedding_layer.embedding_dim

    @property
    def slices_attached_embeddings(self) -> bool:
        """Whether input preparation may attach only a forward's rows of an attachment.

        A model whose gather recomputes the row layout of raw requests in the
        same batch after the executor counted it opts out.
        """
        return True

    @property
    def embedding_dtype(self) -> torch.dtype:
        """Dtype of a multimodal embedding stored in the encoder cache."""
        return self.text_embedding_layer.weight.dtype

    @property
    def _has_local_encoder(self) -> bool:
        """Whether this worker can produce multimodal embeddings locally."""
        encoders = getattr(self, "mm_encoders", None)
        if encoders is not None:
            return bool(encoders)
        # Wrappers can also own a single tower or implement encoding directly.
        return getattr(self, "mm_encoder", self) is not None

    @cached_property
    def _encoder_parallel_layout(self) -> EncoderParallelLayout:
        """Use the tower's layout, or the LLM mapping on a worker without one."""
        layout = _built_encoder_layout(self)
        return layout if layout is not None else EncoderParallelLayout(self.model_config.mapping)

    def _allgather_encoder_dp_output(
        self, tensor: torch.Tensor, row_counts: list[int]
    ) -> torch.Tensor:
        mapping = self.model_config.mapping
        tp_size = self._encoder_parallel_layout.tp_size
        if tp_size > 1:
            # Encoder TP ranks hold identical outputs. Send one copy per DP
            # replica rather than multiplying the gathered output by TP size.
            if mapping.tp_rank % tp_size:
                tensor = tensor[:0]
            row_counts = [
                size if rank % tp_size == 0 else 0 for size in row_counts for rank in range(tp_size)
            ]
        return allgather(tensor, mapping, dim=0, sizes=row_counts)

    def _exchange_encoder_status(self, values: Sequence[int]) -> Sequence[Sequence[int]]:
        """Gather a small int vector from every TP rank. Row ``r`` is rank ``r``'s.

        Encoder data parallelism shares status and errors with it. It runs on
        the CPU, so it does not wait for encoder CUDA work and still works
        after a CUDA error.
        """
        return Distributed.get(self.model_config.mapping).tp_allgather_int64(
            values, prefer_cpu=True
        )

    @staticmethod
    def _encoder_dp_items(
        multimodal_params: Sequence[MultimodalParams],
    ) -> tuple[list[tuple[MultimodalParams, int | None]], list[int], list[int]]:
        """Return the `(param, item index)`, cost, and output length for each DP item.

        The cost is the item's physical encoder input tokens. A request without
        encoder token lengths stays one atomic item (index `None`) and uses its
        output embedding count as the cost. The producer and admission
        boundaries already validated the item metadata.
        """
        items: list[tuple[MultimodalParams, int | None]] = []
        costs: list[int] = []
        row_counts: list[int] = []
        for param in multimodal_params:
            metadata = _require_encoder_dp_metadata(param.multimodal_data)
            lengths = metadata.output_embedding_lengths
            assert lengths is not None
            if metadata.encoder_token_lengths is None:
                items.append((param, None))
                costs.append(sum(lengths))
                row_counts.append(sum(lengths))
                continue
            items.extend((param, index) for index in range(len(lengths)))
            costs.extend(metadata.encoder_token_lengths)
            row_counts.extend(lengths)
        return items, costs, row_counts

    def _prepare_encoder_dp_inputs(
        self,
        items: Sequence[tuple[MultimodalParams, int | None]],
        *,
        reuse_prepared_runs: bool,
    ) -> list[MultimodalParams]:
        """Slice this replica's items with one call; atomic requests pass through whole."""
        local_params: list[MultimodalParams] = []
        selected: list[tuple[MultimodalParams, int]] = []
        for param, index in items:
            if index is not None:
                selected.append((param, index))
                continue
            local_params.extend(
                p
                for p, _, _ in self._prepare_multimodal_encoder_inputs(
                    selected, reuse_prepared_runs=reuse_prepared_runs
                )
            )
            selected.clear()
            local_params.append(param)
        local_params.extend(
            p
            for p, _, _ in self._prepare_multimodal_encoder_inputs(
                selected, reuse_prepared_runs=reuse_prepared_runs
            )
        )
        return local_params

    def _encode_prepared_multimodal_items(
        self,
        encoder_inputs: Sequence[tuple[MultimodalParams, Sequence[int], str]],
        *,
        transfer_local_inputs: Callable[[Iterable[MultimodalParams]], None] | None = None,
    ) -> list[torch.Tensor]:
        return self._encode_multimodal_inputs_dp(
            [param for param, _, _ in encoder_inputs],
            lambda params: _run_encoder_on_replica(self, params),
            prepared_runs=True,
            transfer_local_inputs=transfer_local_inputs,
        )

    def _encode_multimodal_inputs_dp(
        self,
        multimodal_params: Sequence[MultimodalParams],
        encode_local: Callable[[Sequence[MultimodalParams]], torch.Tensor],
        *,
        prepared_runs: bool = False,
        transfer_local_inputs: Callable[[Iterable[MultimodalParams]], None] | None = None,
    ) -> list[torch.Tensor]:
        """Encode this replica's share and gather the embeddings in prompt order."""
        items, costs, row_counts = self._encoder_dp_items(multimodal_params)
        layout = self._encoder_parallel_layout
        width = self.embedding_dim
        empty_output = torch.empty(
            (0, width),
            dtype=self.embedding_dtype,
            device=self.text_embedding_layer.weight.device,
        )

        def prepare_local(indices: list[int]) -> Callable[[], torch.Tensor]:
            params = self._prepare_encoder_dp_inputs(
                [items[index] for index in indices], reuse_prepared_runs=prepared_runs
            )
            if transfer_local_inputs is not None:
                transfer_local_inputs(params)
            return lambda: self._call_local_encoder(encode_local, params, layout)

        encoder_context = self._encoder_forward_context
        with contextlib.ExitStack() as encoder_scope:

            def start_encoder_timer() -> None:
                if encoder_context is not None:
                    encoder_scope.enter_context(encoder_context())

            outputs = execute_encoder_dp_items(
                costs,
                row_counts,
                layout=layout,
                prepare_local=prepare_local,
                exchange_status=self._exchange_encoder_status,
                allgather=self._allgather_encoder_dp_output,
                empty_output=empty_output,
                on_prepared=start_encoder_timer if encoder_context is not None else None,
            )

        # An unsplittable request occupies one DP slot. The cache and
        # scheduler still consume one view per logical item.
        item_outputs: list[torch.Tensor] = []
        for (param, index), output in zip(items, outputs, strict=True):
            if index is None:
                _, lengths = param.get_item_layout()
                item_outputs.extend(output.split(lengths, dim=0))
            else:
                item_outputs.append(output)
        return item_outputs or [empty_output]

    @property
    def encoder_cache_active(self) -> bool:
        """Whether the persistent encoder cache is active for this model.

        Single source of truth shared by:

        * the in-iter consume path
        * the side-stream prefetch dispatch
        * the engine's cache-related gate
        * the KV-cache memory reservation.

        Reuse requires an opted-in model, a local encoder and a positive capacity.
        """
        if not self.supports_encoder_cache or not self._has_local_encoder:
            return False
        multimodal_config = self.model_config.multimodal_config
        return multimodal_config is not None and multimodal_config.encoder_cache_max_bytes > 0

    def select_multimodal_params(
        self,
        multimodal_params: Sequence[MultimodalParams],
        num_context_requests: int,
    ) -> Sequence[MultimodalParams]:
        """Select the params that participate in multimodal encoder work.

        Returns the context-slice params with active multimodal content. Helpers below
        this method (`get_multimodal_embeddings`, `find_input_mm_embeds`,
        `fuse_input_embeds`) operate on the returned list and therefore see
        only `has_content()` params. Models overriding this hook must
        preserve that invariant.
        """
        # Models with declared towers encode only media or attached embeddings. Other
        # wrappers can consume model-specific metadata in their own encoder paths.
        declared_towers = hasattr(type(self), "mm_encoders")
        return [
            param
            for param in list(multimodal_params)[:num_context_requests]
            if param.has_content()
            and (
                param.multimodal_runtime is None
                or param.multimodal_runtime.num_mm_tokens_in_chunk != 0
            )
            and (not declared_towers or has_multimodal_input(param.multimodal_data))
        ]

    @property
    def language_model(self) -> torch.nn.Module:
        """Return the inner language model that receives prepared inputs.

        Defaults to `self.llm`, where the multimodal wrappers build it.
        """
        try:
            return self.llm
        except AttributeError:
            raise NotImplementedError from None

    # Wrappers opt in once ``forward`` applies ``prompt_embeds_overlay`` after
    # multimodal fusion and the ids they pass on handle prompt-embedding rows.
    supports_prompt_embeds: ClassVar[bool] = False

    def prompt_embeds_config_unsupported_reason(self) -> Optional[str]:
        """Refuse what the language model refuses."""
        from .modeling_utils import prompt_embeds_unsupported_reason

        return prompt_embeds_unsupported_reason(self.language_model)

    @property
    def runtime_hooks(self) -> RuntimeHooks:
        """Return the inner language model's step-loop hooks."""
        try:
            language_model = self.language_model
        except NotImplementedError:
            return DEFAULT_RUNTIME_HOOKS
        return runtime_hooks_of(language_model)

    @property
    def vocab_size_padded(self) -> int:
        """Return the inner language model's padded vocabulary size."""
        return self.language_model.vocab_size_padded

    @property
    def samples_from_vocab_shards(self) -> bool:
        """Whether the inner model's speculative worker samples greedy and temperature-only
        target rows from vocabulary shards; wrappers of such a model override this."""
        return False

    def infer_max_seq_len(self) -> int:
        """Return the inner language model's maximum sequence length."""
        return self.language_model.infer_max_seq_len()

    def set_guided_decoder(self, guided_decoder: "CapturableGuidedDecoder") -> bool:
        """Install a guided decoder on the inner language model.

        Returns False when the inner model does not support guided decoding,
        matching the contract ModelEngine.set_guided_decoder() expects.
        """
        inner = self.language_model
        if not hasattr(inner, "set_guided_decoder"):
            return False
        return inner.set_guided_decoder(guided_decoder)

    def get_language_model_extra_forward_kwargs(
        self,
        *,
        attn_metadata: Any,
        raw_input_ids: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        mm_inputs: PreparedLlmInputs,
        **forward_kwargs: Any,
    ) -> dict[str, Any]:
        """Return model-specific arguments for the inner language-model forward.

        The attention metadata identifies context and generation requests in this batch.
        """
        return {}

    def get_language_model_forward_kwargs(
        self,
        *,
        attn_metadata: Any,
        input_ids: Optional[torch.Tensor],
        raw_input_ids: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        inputs_embeds: Optional[torch.Tensor],
        mm_inputs: PreparedLlmInputs,
        return_context_logits: bool,
        **forward_kwargs: Any,
    ) -> dict[str, Any]:
        """Build common and model-specific inner language-model forward arguments."""
        llm_kwargs = {
            "attn_metadata": attn_metadata,
            "input_ids": input_ids,
            "position_ids": position_ids,
            "inputs_embeds": inputs_embeds,
            "return_context_logits": return_context_logits,
        }
        if self.llm_requires_input_ids:
            llm_kwargs["mm_embeds"] = forward_kwargs.get("mm_embeds")
            if "mm_token_indices" in forward_kwargs:
                llm_kwargs["mm_token_indices"] = forward_kwargs["mm_token_indices"]
        llm_kwargs.update(
            self.get_language_model_extra_forward_kwargs(
                attn_metadata=attn_metadata,
                raw_input_ids=raw_input_ids,
                position_ids=position_ids,
                mm_inputs=mm_inputs,
                **forward_kwargs,
            )
        )
        return llm_kwargs

    @torch.inference_mode()
    def forward(
        self,
        attn_metadata: Any,
        input_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        return_context_logits: bool = False,
        spec_metadata: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Prepare multimodal inputs and dispatch them to the language model."""
        multimodal_params = kwargs.pop("multimodal_params", [])
        prompt_embeds_overlay = kwargs.pop("prompt_embeds_overlay", None)
        prepare_kwargs = dict(
            input_ids=input_ids,
            positions=position_ids,
            multimodal_params=multimodal_params,
            num_context_requests=attn_metadata.num_contexts,
            attn_metadata=attn_metadata,
            **kwargs,
        )
        if self.llm_requires_input_ids:
            prepared = self.prepare_multimodal_embeds(**prepare_kwargs)
            _, active_embeddings, extra_embeds = prepared or (input_ids, [], ())
            mm_embeds = None
            if active_embeddings:
                mm_embeds = (
                    active_embeddings[0]
                    if len(active_embeddings) == 1
                    else torch.cat(active_embeddings)
                )
                mm_token_indices = kwargs.get("mm_token_indices")
                assert (
                    mm_token_indices is not None and mm_token_indices.shape[0] == mm_embeds.shape[0]
                ), (
                    f"the step has {mm_embeds.shape[0]} multimodal tokens and "
                    f"{None if mm_token_indices is None else mm_token_indices.shape[0]} "
                    "placeholder indices (mm_token_indices)"
                )
            kwargs["mm_embeds"] = mm_embeds
            mm_inputs = PreparedLlmInputs(input_ids, inputs_embeds, extra_embeds)
        else:
            mm_inputs = self.prepare_multimodal_inputs(**prepare_kwargs)
            if inputs_embeds is not None:
                if mm_inputs.inputs_embeds is not None and self._inputs_embeds_conflict is not None:
                    error, message = self._inputs_embeds_conflict
                    raise error(message)
                mm_inputs = PreparedLlmInputs(
                    input_ids=None,
                    inputs_embeds=inputs_embeds,
                    extra_embeds=mm_inputs.extra_embeds,
                )
        if prompt_embeds_overlay is not None:
            mm_inputs = PreparedLlmInputs(
                input_ids=None,
                inputs_embeds=apply_prompt_embeds_overlay(
                    self.text_embedding_layer,
                    input_ids,
                    mm_inputs.inputs_embeds,
                    prompt_embeds_overlay,
                ),
                extra_embeds=mm_inputs.extra_embeds,
            )

        llm_kwargs = self.get_language_model_forward_kwargs(
            attn_metadata=attn_metadata,
            input_ids=mm_inputs.input_ids,
            raw_input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=mm_inputs.inputs_embeds,
            mm_inputs=mm_inputs,
            return_context_logits=return_context_logits,
            multimodal_params=multimodal_params,
            num_generation_requests=attn_metadata.num_generations,
            spec_metadata=spec_metadata,
            **kwargs,
        )
        return self.language_model.forward(**llm_kwargs)

    def after_full_multimodal_embeddings(
        self,
        *,
        input_ids: torch.Tensor,
        multimodal_params: Sequence[MultimodalParams],
        embeddings: torch.Tensor,
        **forward_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Optional hook after multimodal embeddings are gathered.

        Runs after cache lookup or encoder execution, before active-row model
        hooks. The row layout depends on the whole batch: if any param carries
        item-scheduled current-chunk rows, the gather also cuts every other
        param that has runtime data down to its current-chunk rows; otherwise
        each param keeps its full-request rows. Row-dependent model transforms
        should use `after_active_multimodal_embeddings` instead.
        """
        return input_ids, embeddings

    def after_active_multimodal_embeddings(
        self,
        *,
        active_embeddings: list[torch.Tensor],
        multimodal_params: Sequence[MultimodalParams],
        **forward_kwargs: Any,
    ) -> tuple[list[torch.Tensor], Sequence[torch.Tensor]]:
        """Optional hook after active chunk rows are selected and before fusion.

        Models can transform or split the active multimodal embeddings here
        and return additional embedding tensors to fuse alongside the primary
        multimodal embeddings.
        """
        # Models with packed auxiliary features (e.g. Qwen3-VL) can split them here and return
        # them as extra embeds without changing the base flow.
        return active_embeddings, ()

    def get_multimodal_item_partitions(
        self,
        param: MultimodalParams,
        modality: str,
    ) -> dict[str, MultimodalItemPartition] | None:
        """Declare how items occupy each field of one modality's payload.

        Models declare batched axes, packed item lengths, and shared values.
        Unlisted fields pass through unchanged. Returning None retains legacy
        layout inference for models that have not declared their fields.
        """
        metadata = param.item_metadata
        return metadata.input_partitions.get(modality) if metadata is not None else None

    def build_multimodal_encoder_input(
        self,
        param: MultimodalParams,
        local_item_indices: Sequence[int],
        modality: Optional[str] = None,
    ) -> MultimodalParams:
        """Build a forward view containing selected modality-local items.

        ``local_item_indices`` indexes this modality's payload, not positions
        in the request's prompt-ordered item metadata.
        Declared field layouts drive common tensor/list selection. Models with
        custom preprocessing can still override this hook. The caller slices
        the parallel item metadata after this returns, preserving original
        request indices for scheduler targets and cache ownership.
        """
        if modality is None:
            modality = self._encoder_cache_modality(param)
        if modality is None:
            raise NotImplementedError(
                "Default `build_multimodal_encoder_input` cannot infer the modality of a "
                "mixed-modality param. Pass `modality` with modality-local indices, or "
                "override for other layouts."
            )
        modality_data = param.multimodal_data[modality]
        if not isinstance(modality_data, dict):
            raise TypeError(
                f"multimodal_data[{modality!r}] must be a dict, got {type(modality_data).__name__}"
            )
        item_partitions = self.get_multimodal_item_partitions(param, modality)
        if item_partitions is None:
            sliced = self._select_legacy_multimodal_fields(
                modality_data, modality, local_item_indices
            )
        else:
            sliced = select_multimodal_fields(modality_data, item_partitions, local_item_indices)

        # Metadata slicing must not rewrite the original request's hashes.
        residual_input = (
            copy.copy(param.multimodal_input) if param.multimodal_input is not None else None
        )
        residual_data = {
            key: value
            for key, value in param.multimodal_data.items()
            if key not in _MM_DATA_INPUT_MODALITY_KEYS or key == modality
        }
        residual_data[modality] = sliced
        return MultimodalParams(
            multimodal_data=residual_data,
            multimodal_input=residual_input,
        )

    def _select_legacy_multimodal_fields(
        self,
        modality_data: Dict[str, Any],
        modality: str,
        item_indices: Sequence[int],
    ) -> Dict[str, Any]:
        """Select recognized packed/stacked layouts for undeclared models."""
        indices = list(item_indices)
        grid_key = {"image": "image_grid_thw", "video": "video_grid_thw"}.get(modality)
        pixel_key = {"image": "pixel_values", "video": "pixel_values_videos"}.get(modality)

        if (
            (grid_key and pixel_key)
            and (grid_key in modality_data)
            and (pixel_key in modality_data)
        ):
            # Packed layout: prefix-sum patch counts to locate each item's slab, then
            # concat the requested subset in item-index order.
            grids = modality_data[grid_key]
            n_items = grids.shape[0]
            patch_counts = [int(c) for c in torch.prod(grids, dim=1).tolist()]
            row_starts = list(itertools.accumulate(patch_counts, initial=0))
            if indices == list(range(indices[0], indices[0] + len(indices))):
                # Contiguous run: the concatenation is just a row range, so take
                # a view instead of copying the payload. The common case for
                # both callers -- a scheduler picks items in order, and cache
                # misses cluster.
                pixel_slice = modality_data[pixel_key][
                    row_starts[indices[0]] : row_starts[indices[-1] + 1]
                ]
            else:
                per_item = torch.split(modality_data[pixel_key], patch_counts, dim=0)
                pixel_slice = torch.cat([per_item[i] for i in indices], dim=0)
            sliced = {
                pixel_key: pixel_slice,
                grid_key: grids[indices],
            }
        elif (
            modality == "image"
            and "pixel_values" in modality_data
            and "image_sizes" in modality_data
        ):
            # Stacked layout: dim-0 select from `pixel_values` and list-index `image_sizes`.
            n_items = modality_data["pixel_values"].shape[0]
            miss_sizes = [modality_data["image_sizes"][i] for i in indices]
            miss_pixel = modality_data["pixel_values"][indices]
            # `pixel_values` was padded to the request-wide max H/W by the input
            # processor. After keeping only the miss subset, crop the trailing H/W back
            # down to that subset's own max true size -- otherwise a downstream re-batch
            # step (e.g. Mistral 3's `batch_pixel_values`) that pads to
            # `max(residual.image_sizes)` would compute a negative pad amount whenever
            # the omitted items were the largest in the original request.
            if miss_sizes and miss_pixel.dim() >= 4:
                max_h = max(int(s[0]) for s in miss_sizes)
                max_w = max(int(s[1]) for s in miss_sizes)
                miss_pixel = miss_pixel[..., :max_h, :max_w]
            sliced = {
                "pixel_values": miss_pixel,
                "image_sizes": miss_sizes,
            }
        elif modality == "audio" and "input_features" in modality_data:
            # Stacked layout: `input_features [B, mel_bins, T]` sliced on dim 0.
            # Per-item masks (`input_features_mask`, `feature_attention_mask`, ...)
            # are handled by the sibling-slice pass below.
            n_items = modality_data["input_features"].shape[0]
            sliced = {
                "input_features": modality_data["input_features"][indices],
            }
        else:
            raise NotImplementedError(
                f"Default `build_multimodal_encoder_input` cannot slice {modality} layout "
                f"with fields {sorted(modality_data)}; override this method."
            )

        # Sibling per-item fields (e.g. `second_per_grid_ts` on Qwen2.5-VL video)
        # must be sliced alongside the load-bearing keys above, or the residual
        # carries a shape-mismatched encoder input.
        sliced = {
            **modality_data,
            **sliced,
            **self._slice_per_item_sibling_fields(modality_data, n_items, indices, sliced.keys()),
        }

        return sliced

    @staticmethod
    def _slice_per_item_sibling_fields(
        modality_data: Dict[str, Any],
        n_items: int,
        item_indices: Sequence[int],
        already_sliced: Iterable[str],
    ) -> Dict[str, Any]:
        """Slice modality-dict siblings whose first axis is parallel to items.

        Anything with `shape[0] == n_items` (tensor) or `len == n_items` (list) is
        assumed to be per-item metadata and sliced by `item_indices`. Fields already
        handled by the caller (`already_sliced`) and everything else pass through.
        """
        skip = set(already_sliced)
        sliced: Dict[str, Any] = {}
        for key, value in modality_data.items():
            if key in skip:
                continue
            if isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] == n_items:
                sliced[key] = value[item_indices]
            elif isinstance(value, list) and len(value) == n_items:
                sliced[key] = [value[i] for i in item_indices]
        return sliced

    def prepare_multimodal_embeds(
        self,
        *,
        input_ids: torch.Tensor,
        positions: Optional[torch.Tensor],
        multimodal_params: Optional[Sequence[MultimodalParams]],
        num_context_requests: int,
        **forward_kwargs: Any,
    ) -> Optional[tuple[torch.Tensor, list[torch.Tensor], Sequence[torch.Tensor]]]:
        """Return this step's multimodal embeddings before fusion.

        Selects the params, retrieves or encodes their embeddings, runs the two
        embedding hooks and keeps the embeddings for this chunk. Returns
        ``(input_ids, active_embeddings, extra_embeds)``, or None when the step
        has no multimodal params. A model whose language model places the embeddings
        itself (for example at the step's ``mm_token_indices``) calls this
        instead of `prepare_multimodal_inputs`.
        """
        context_params = list(
            self.select_multimodal_params(
                multimodal_params or [],
                num_context_requests,
            )
        )
        if not context_params:
            return None

        embeddings = self._get_or_encode_multimodal_embeddings(context_params)

        input_ids, embeddings = self.after_full_multimodal_embeddings(
            input_ids=input_ids,
            multimodal_params=context_params,
            embeddings=embeddings,
            **forward_kwargs,
        )

        active_embeddings = find_input_mm_embeds([embeddings], list(context_params))
        active_embeddings, extra_embeds = self.after_active_multimodal_embeddings(
            active_embeddings=active_embeddings,
            multimodal_params=context_params,
            **forward_kwargs,
        )
        return input_ids, active_embeddings, extra_embeds

    def prepare_multimodal_inputs(
        self,
        *,
        input_ids: torch.Tensor,
        positions: Optional[torch.Tensor],
        multimodal_params: Optional[Sequence[MultimodalParams]],
        num_context_requests: int,
        **forward_kwargs: Any,
    ) -> PreparedLlmInputs:
        """Prepare multimodal inputs for a concrete model forward.

        Fuse the active multimodal embeddings from `prepare_multimodal_embeds`
        into the text embeddings.
        """
        prepared = self.prepare_multimodal_embeds(
            input_ids=input_ids,
            positions=positions,
            multimodal_params=multimodal_params,
            num_context_requests=num_context_requests,
            **forward_kwargs,
        )
        if prepared is None:
            return PreparedLlmInputs(input_ids=input_ids, inputs_embeds=None)
        input_ids, active_embeddings, extra_embeds = prepared

        fused_input_ids, inputs_embeds, fused_extra_embeds = self._fuse_multimodal_embeddings(
            input_ids=input_ids,
            multimodal_embeddings=active_embeddings,
            mm_token_ids=self.multimodal_token_ids,
            embedding_layer=self.text_embedding_layer,
            extra_embeds=extra_embeds,
            # `text_token_indices` / `mm_token_indices` are pre-computed by the
            # executor (see DecoderInputPreparer.prepare_inputs) and must reach
            # `fuse_input_embeds` to (a) preserve the active-chunk subset
            # contract when MM rows are a subset of visible MM tokens and
            # (b) avoid the torch.where host sync inside
            # `filter_mm_token_from_input_ids`.
            text_token_indices=forward_kwargs.get("text_token_indices"),
            mm_token_indices=forward_kwargs.get("mm_token_indices"),
        )
        return PreparedLlmInputs(
            input_ids=fused_input_ids,
            inputs_embeds=inputs_embeds,
            extra_embeds=fused_extra_embeds,
        )

    def _get_or_encode_multimodal_embeddings(
        self,
        multimodal_params: Sequence[MultimodalParams],
    ) -> torch.Tensor:
        """Return cached multimodal embeddings or run the encoder for misses.

        Delegates cache lookup and gather behavior to `get_multimodal_embeddings`, then validates
        the single tensor contract for both encoded and cached-only paths.
        If item scheduling supplies current-chunk rows, the gather selects
        current-chunk rows for every request before concatenating the batch.

        During side-stream prefetch, this runs with the auxiliary stream current, so the H2D copies,
        the encoder, and every persistent-cache `put()` are issued on that stream. `TensorLRUCache`
        records each entry's producer event on the issuing (aux) stream; the next iteration's
        main-stream consumer waits on the request-level `encoder_event` for ordering.
        """
        encoder_cache = self._multimodal_encoder_cache
        cache_misses: list[MultimodalParams] = []
        partial_hits: list[tuple[MultimodalParams, EncoderCachePartition]] = []
        if encoder_cache is not None:
            for param in multimodal_params:
                if param.multimodal_data.get("multimodal_embedding") is not None:
                    # A present embedding means either an earlier forward already wrote the
                    # persistent cache, or a prefetch hit attached a cache-owned tensor. Either
                    # way, skip re-lookup and re-write. `get_multimodal_embeddings` waits on the
                    # request event and records the attached tensor on the consuming stream before
                    # gathering it.
                    continue
                partition = self.partition_encoder_cache(param, encoder_cache)
                if partition is None or partition.is_full_miss:
                    cache_misses.append(param)
                    continue
                if partition.is_full_hit:
                    param.multimodal_data["multimodal_embedding"] = (
                        _assemble_multimodal_encoder_embeddings(partition.hits, len(partition.keys))
                    )
                    continue
                partial_hits.append((param, partition))

        if partial_hits:
            # `encoder_cache` is non-None here because partitions are only produced when the cache
            # exists.
            self._encode_with_partial_cache(partial_hits, encoder_cache)

        embeddings = get_multimodal_embeddings(
            encoder_forward_fn=self._run_multimodal_encoder,
            multimodal_params=list(multimodal_params),
        )
        if encoder_cache is not None:
            for param in cache_misses:
                self._write_encoder_cache_entries(param, encoder_cache)

        # Validate post-gather so cached-only paths (KV reuse, all-cached chunked prefill) are also
        # checked, not just paths that ran the encoder.
        self._validate_embeddings(
            embeddings,
            multimodal_params,
            current_chunk_only=any(
                param.multimodal_data.get("multimodal_embedding_is_chunk", False)
                for param in multimodal_params
            ),
        )
        return embeddings[0]

    def _initialize_multimodal_encoder_cache(self, max_bytes: int) -> Optional[TensorLRUCache]:
        """Initialize the model-owned multimodal encoder-output cache once.

        The cache stores per-item embeddings keyed by the common item metadata.
        `ModelEngine` resolves `max_bytes` as the larger of the item-scheduling
        output budget and persistent-reuse capacity before runtime access.
        Zero leaves the cache disabled.
        """
        if self._multimodal_encoder_cache is not None:
            if max_bytes != self._multimodal_encoder_cache.max_bytes:
                raise ValueError(
                    f"{_MM_ENCODER_CACHE_LOG_NAME}: already initialized with "
                    f"max_bytes={self._multimodal_encoder_cache.max_bytes}; "
                    f"cannot reinitialize with max_bytes={max_bytes}"
                )
            return self._multimodal_encoder_cache

        if max_bytes == 0:
            logger.debug_once(
                f"{_MM_ENCODER_CACHE_LOG_NAME}: disabled because neither item scheduling nor "
                "persistent reuse requires storage.",
                key="mm_encoder_cache_disabled",
            )
            return None

        multimodal_config = self.model_config.multimodal_config
        self._multimodal_encoder_cache = TensorLRUCache(
            max_bytes,
            name=_MM_ENCODER_CACHE_LOG_NAME,
            cuda_stream_aware=multimodal_config.encoder_side_stream_max_ahead > 0,
        )
        try:
            embedding_dim = self.embedding_dim
            embedding_dtype = self.embedding_dtype
        except (AttributeError, NotImplementedError):
            logger.info(
                f"{_MM_ENCODER_CACHE_LOG_NAME}: created with max_bytes={max_bytes}, "
                "embedding row capacity unavailable because the model does not implement "
                "embedding_dim and embedding_dtype."
            )
        else:
            bytes_per_embedding_row = (
                embedding_dim * torch.empty((), dtype=embedding_dtype).element_size()
            )
            max_embedding_rows = max_bytes // bytes_per_embedding_row
            logger.info(
                f"{_MM_ENCODER_CACHE_LOG_NAME}: created with max_bytes={max_bytes}, "
                f"max_embedding_rows={max_embedding_rows}, embedding_dim={embedding_dim}, "
                f"embedding_dtype={embedding_dtype}"
            )
        return self._multimodal_encoder_cache

    @staticmethod
    def _encoder_cache_modality(param: MultimodalParams) -> Optional[str]:
        """Return the single modality represented by `param`, if cacheable.

        `None` means the params either do not identify a modality or contain
        multiple modality inputs. Per-item operations use the common item refs
        when one request contains several modalities.
        """
        mm_data = param.multimodal_data or {}
        modalities = [key for key in _MM_DATA_INPUT_MODALITY_KEYS if key in mm_data]

        modality = mm_data.get("modality_type")
        if isinstance(modality, str):
            # Trust the explicit `modality_type` only when it agrees with the actual data keys.
            # Otherwise fall through to the mixed-modality skip so an inconsistent producer (e.g.
            # `modality_type="image"` while both image and audio data are present) cannot bypass the
            # safety check below and have the cache serve embeddings for the wrong modality.
            if modalities == [modality]:
                return modality

        if len(modalities) != 1:
            # A whole-param modality is ambiguous for mixed inputs.
            logger.debug(
                f"{_MM_ENCODER_CACHE_LOG_NAME}: skipping params with {len(modalities)} detected "
                "modalities."
            )
            return None
        return modalities[0]

    @classmethod
    def _encoder_cache_keys(
        cls,
        param: MultimodalParams,
    ) -> Optional[list[Hashable]]:
        """Build per-item keys from content hashes and the common item record."""
        mm_input = param.multimodal_input
        mm_data = param.multimodal_data or {}
        if mm_input is None:
            logger.debug(
                f"{_MM_ENCODER_CACHE_LOG_NAME}: skipping params without multimodal hashes."
            )
            return None

        item_metadata = param.item_metadata
        if item_metadata is None:
            logger.debug(f"{_MM_ENCODER_CACHE_LOG_NAME}: skipping params without item metadata.")
            return None
        if item_metadata.output_embedding_lengths is None:
            logger.debug(
                f"{_MM_ENCODER_CACHE_LOG_NAME}: skipping params without item output lengths."
            )
            return None
        if not _item_refs_cover_inputs(mm_data, item_metadata):
            return None
        return cls.build_encoder_cache_item_keys(
            mm_input.multimodal_hashes,
            item_metadata.item_refs,
            item_metadata.output_embedding_lengths,
            mm_data.get("mm_processor_kwargs_hash"),
        )

    @staticmethod
    def _encoder_cache_item_key(
        modality: str,
        item_hash: Sequence[int],
        embedding_length: int,
        kwargs_hash: str,
    ) -> Hashable:
        # Sole definition of the key format, so entries written by the
        # full-request path and the item-scheduling path hit from either.
        return (modality, tuple(item_hash), int(embedding_length), kwargs_hash)

    @classmethod
    def build_encoder_cache_item_keys(
        cls,
        multimodal_hashes: Optional[Sequence[Sequence[int]]],
        item_refs: Sequence[tuple[str, int]],
        embedding_lengths: Sequence[int],
        kwargs_hash: Optional[str],
    ) -> Optional[list[Hashable]]:
        """Build per-item cache keys from request-level item metadata.

        The modality comes from each item's `item_refs` entry, so mixed-modality requests are
        keyable per item. Returns `None` when the request cannot participate in the cache (missing
        hashes or kwargs hash, or item counts that do not line up).
        """
        if multimodal_hashes is None or kwargs_hash is None:
            return None
        if not (len(multimodal_hashes) == len(item_refs) == len(embedding_lengths)):
            # Malformed metadata rather than a normal miss: the request loses
            # cache participation silently, so say so once with the counts.
            logger.warning_once(
                f"{_MM_ENCODER_CACHE_LOG_NAME}: skipping item keys because "
                f"multimodal_hashes ({len(multimodal_hashes)}), item_refs "
                f"({len(item_refs)}) and multimodal_embedding_lengths "
                f"({len(embedding_lengths)}) counts disagree",
                key="mm_encoder_cache_item_key_count_mismatch",
            )
            return None
        return [
            cls._encoder_cache_item_key(modality, item_hash, embedding_length, kwargs_hash)
            for (modality, _), item_hash, embedding_length in zip(
                item_refs,
                multimodal_hashes,
                embedding_lengths,
                strict=True,
            )
        ]

    @classmethod
    def partition_encoder_cache(
        cls,
        param: MultimodalParams,
        encoder_cache: TensorLRUCache,
        item_indices: Optional[Sequence[int]] = None,
        keys: Optional[Sequence[Hashable]] = None,
    ) -> Optional[EncoderCachePartition]:
        """Look up `param`'s items in the cache and return the per-item partition.

        Args:
            item_indices: restrict the lookup to these items. `None` looks up every item,
                which is what the full-request path wants. The item scheduler passes the
                subset it selected for this iteration so unscheduled items keep their LRU
                recency -- see `EncoderCachePartition`.
            keys: precomputed per-item keys. `None` derives them from `param`, which needs
                `multimodal_input` to carry the content hashes. The executor builds params
                from `LlmRequest.py_multimodal_data` alone -- the hashes live on the
                request, not the params -- so it derives keys there and passes them in.

        Returns `None` when the param is not keyable (missing item metadata, content
        hashes or processor-kwargs hash, or a request-local embedding is already
        attached); the caller should treat that as a full miss.
        """
        if param.multimodal_data.get("multimodal_embedding") is not None:
            logger.debug(
                f"{_MM_ENCODER_CACHE_LOG_NAME}: request-local multimodal embedding present; "
                "skipping persistent cache lookup"
            )
            return None

        keys = list(keys) if keys is not None else cls._encoder_cache_keys(param)
        if not keys:
            return None

        looked_up = list(range(len(keys))) if item_indices is None else list(item_indices)
        out_of_range = [i for i in looked_up if not 0 <= i < len(keys)]
        if out_of_range:
            raise MultimodalEncoderContractError(
                f"item_indices {out_of_range} out of range for {len(keys)} cache keys"
            )

        hits: Dict[int, torch.Tensor] = {}
        miss_indices: list[int] = []
        for i in looked_up:
            cached = encoder_cache.get(keys[i])
            if cached is None:
                miss_indices.append(i)
            else:
                hits[i] = cached

        logger.debug(
            f"{_MM_ENCODER_CACHE_LOG_NAME}: partition hit_items={len(hits)}, "
            f"miss_items={len(miss_indices)}, looked_up={len(looked_up)}, "
            f"total_items={len(keys)}."
        )
        return EncoderCachePartition(
            hits=hits, miss_indices=miss_indices, keys=keys, looked_up=looked_up
        )

    @staticmethod
    def _apply_metadata_slice(
        residual: MultimodalParams,
        source: MultimodalParams,
        prompt_item_indices: Sequence[int],
        *,
        item_metadata: Optional[MultimodalItemMetadata] = None,
    ) -> None:
        """Overwrite `residual`'s per-item metadata to match the sliced items.

        Models slice raw modality tensors in `build_multimodal_encoder_input`; the mixin owns
        the parallel per-item metadata slice so every model gets it identically.
        ``prompt_item_indices`` indexes the source metadata's ``item_refs``
        across all modalities, rather than a modality's payload.
        """
        metadata = item_metadata if item_metadata is not None else source.item_metadata
        if metadata is None:
            raise MultimodalEncoderContractError("Item selection requires multimodal item metadata")
        residual.multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = metadata.select(
            prompt_item_indices
        )
        if residual.multimodal_input is not None and source.multimodal_input is not None:
            source_hashes = source.multimodal_input.multimodal_hashes
            residual.multimodal_input.multimodal_hashes = [
                source_hashes[i] for i in prompt_item_indices
            ]

    def _encode_with_partial_cache(
        self,
        partials: Sequence[tuple[MultimodalParams, EncoderCachePartition]],
        encoder_cache: TensorLRUCache,
    ) -> None:
        """Encode only the miss items of each partial-hit param and stitch results.

        Miss residuals from all partial-hit params in the batch are encoded in a
        single call, mirroring how `get_multimodal_embeddings` batches full misses.
        Attach each request's cached and newly encoded embeddings in prompt order.
        """
        if not partials:
            return

        # Cross-iter prefetch may have staged some params' raw MM tensors on the aux
        # stream. If a prefetch encoder call then raised, the request reaches this
        # iteration with an `encoder_event` but no `multimodal_embedding`; slicing
        # those tensors on the main stream before the event would race the aux-stream
        # H2D copy. Wait per param up front, before any raw-tensor read.
        for param, _ in partials:
            if param.encoder_event is not None:
                torch.cuda.current_stream().wait_event(param.encoder_event)

        encoder_inputs = self.prepare_multimodal_encoder_inputs(
            [(param, i) for param, partition in partials for i in partition.miss_indices]
        )
        # Keep one call across requests and modalities so EncoderGroup can
        # batch modalities that share an encoder.
        layout = _active_encoder_layout(self)
        if layout is not None and layout.distributes_items:
            encoded_items = iter(self._encode_prepared_multimodal_items(encoder_inputs))
        else:
            batched_output = self._run_multimodal_encoder([param for param, _, _ in encoder_inputs])
            output_lengths = [length for _, lengths, _ in encoder_inputs for length in lengths]
            encoded_items = iter(torch.split(batched_output, output_lengths, dim=0))

        for param, partition in partials:
            miss_tensors = [next(encoded_items) for _ in partition.miss_indices]

            by_item: Dict[int, torch.Tensor] = dict(partition.hits)
            for miss_idx, tensor in zip(partition.miss_indices, miss_tensors, strict=True):
                by_item[miss_idx] = tensor
            param.multimodal_data["multimodal_embedding"] = _assemble_multimodal_encoder_embeddings(
                by_item, len(partition.keys)
            )

            inserted = 0
            rejected = 0
            for miss_idx, tensor in zip(partition.miss_indices, miss_tensors, strict=True):
                if encoder_cache.put(partition.keys[miss_idx], tensor):
                    inserted += 1
                else:
                    rejected += 1
            logger.debug(
                f"{_MM_ENCODER_CACHE_LOG_NAME}: partial-hit encode "
                f"total_items={len(partition.keys)} "
                f"hit_items={len(partition.hits)} "
                f"encoded_items={len(partition.miss_indices)} "
                f"cache_writes_inserted={inserted} "
                f"cache_writes_rejected={rejected}"
            )

    @classmethod
    def _write_encoder_cache_entries(
        cls,
        param: MultimodalParams,
        encoder_cache: TensorLRUCache,
    ) -> None:
        keys = cls._encoder_cache_keys(param)
        if not keys:
            return

        embedding = param.multimodal_data.get("multimodal_embedding")
        if isinstance(embedding, list):
            embedding = torch.cat(embedding, dim=0)
            param.multimodal_data["multimodal_embedding"] = embedding
        if not isinstance(embedding, torch.Tensor):
            logger.debug(
                f"{_MM_ENCODER_CACHE_LOG_NAME}: skipping write because no tensor embedding was "
                "attached after encoder execution."
            )
            return

        _, embedding_lengths = param.get_item_layout()
        if sum(embedding_lengths) != embedding.shape[0]:
            logger.debug(
                f"{_MM_ENCODER_CACHE_LOG_NAME}: skipping write because embedding row count "
                "does not match multimodal_embedding_lengths."
            )
            return

        # Encoder outputs are concatenated per params object. Splitting by item length lets future
        # requests reuse matching items independently, even when their request-level item order
        # differs.
        inserted_entries = 0
        rejected_entries = 0
        for key, item_embedding in zip(
            keys,
            torch.split(embedding, embedding_lengths, dim=0),
            strict=True,
        ):
            if encoder_cache.put(key, item_embedding):
                inserted_entries += 1
            else:
                rejected_entries += 1
        logger.debug(
            f"{_MM_ENCODER_CACHE_LOG_NAME}: wrote {inserted_entries} item entries, "
            f"rejected={rejected_entries}, rows={embedding.shape[0]}."
        )
        encoder_cache.log_stats("multimodal encoder cache write.")

    def _fuse_multimodal_embeddings(
        self,
        *,
        input_ids: torch.Tensor,
        multimodal_embeddings: list[torch.Tensor],
        mm_token_ids: Optional[Sequence[int] | torch.Tensor],
        embedding_layer,
        extra_embeds: Sequence[torch.Tensor],
        text_token_indices: Optional[torch.Tensor] = None,
        mm_token_indices: Optional[torch.Tensor] = None,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Sequence[torch.Tensor]]:
        """Thin adapter over `fuse_input_embeds`.

        The framework does not forward `prepare_multimodal_inputs` kwargs
        into `fuse_input_embeds`; only inputs the helper actually consumes
        are surfaced here. Models needing to bypass token filtering should
        pass pre-computed `text_token_indices`/`mm_token_indices`.
        """
        if mm_token_ids is not None and not isinstance(mm_token_ids, torch.Tensor):
            mm_token_ids = torch.tensor(
                list(mm_token_ids), dtype=input_ids.dtype, device=input_ids.device
            )

        result = fuse_input_embeds(
            embedding_layer=embedding_layer,
            input_ids=input_ids,
            mm_embeds=multimodal_embeddings,
            mm_token_ids=mm_token_ids,
            text_token_indices=text_token_indices,
            mm_token_indices=mm_token_indices,
            extra_embeds=list(extra_embeds) if extra_embeds else None,
        )
        if len(result) == 3:
            fused_input_ids, inputs_embeds, fused_extra_embeds = result
            return fused_input_ids, inputs_embeds, fused_extra_embeds or ()

        fused_input_ids, inputs_embeds = result
        return fused_input_ids, inputs_embeds, ()

    @staticmethod
    def _validate_embeddings(
        embeddings: list[torch.Tensor],
        multimodal_params: Sequence[MultimodalParams],
        *,
        current_chunk_only: bool = False,
    ) -> None:
        """Validate gathered embeddings' row count against runtime metadata.

        `current_chunk_only` matches the gather layout; it does not change the
        original per-request runtime counts used for later prefill chunks.
        Skipped if any param lacks `multimodal_runtime.total_embeds_in_request`, since the contract
        cannot be evaluated without complete metadata.
        """
        if len(embeddings) != 1:
            raise ValueError(
                f"MultimodalModelMixin requires a single embedding tensor, got {len(embeddings)} "
                "tensors."
            )

        embeddings_tensor = embeddings[0]
        expected_rows = 0
        has_runtime_metadata = []
        for param in multimodal_params:
            runtime = param.multimodal_runtime
            has_runtime = runtime is not None and runtime.total_embeds_in_request is not None
            has_runtime_metadata.append(has_runtime)
            if has_runtime:
                expected_rows += (
                    runtime.num_mm_tokens_in_chunk
                    if current_chunk_only
                    else runtime.total_embeds_in_request
                )

        if any(has_runtime_metadata) and not all(has_runtime_metadata):
            raise ValueError(
                "Multimodal runtime metadata must be present for every param or none of them."
            )
        if not all(has_runtime_metadata):
            logger.debug(
                "Skipping multimodal embedding row-count validation: runtime metadata missing "
                "for all params."
            )
            return

        actual_rows = embeddings_tensor.shape[0]
        if actual_rows != expected_rows:
            raise ValueError(
                f"Multimodal embedding row count mismatch: expected {expected_rows}, got {actual_rows}."
            )


def _collect_cross_iter_prefetch_candidates(
    pending_requests: Sequence["LlmRequest"],
    in_flight_request_ids: Iterable[int],
    max_prefetch: int,
    max_prefetch_ahead: int,
) -> list[tuple["LlmRequest", Dict[str, Any], torch.Tensor]]:
    """Select cross-iteration prefetch candidates without touching CUDA.

    Returns up to `max_prefetch` `(request, multimodal_data, cumsum)` tuples
    while keeping total not-in-flight prefetched requests at or below
    `max_prefetch_ahead`. A new candidate must have a supported raw input
    modality in `multimodal_data`, no cached `multimodal_embedding`, and a valid
    `multimodal_embed_mask_cumsum`. Existing cached embeddings or pending encoder
    events count against the ahead limit only when attached to a request with
    real MM encoder work.
    """
    if max_prefetch <= 0 or max_prefetch_ahead <= 0:
        return []

    in_flight = set(in_flight_request_ids)
    outstanding_prefetches = 0
    candidates: list[tuple["LlmRequest", Dict[str, Any], torch.Tensor]] = []

    for req in pending_requests:
        if req.py_request_id in in_flight:
            continue
        mm_data = req.py_multimodal_data or {}
        has_cached_embedding = mm_data.get("multimodal_embedding") is not None
        has_raw_mm_input = any(key in mm_data for key in _MM_DATA_INPUT_MODALITY_KEYS)
        if req.py_mm_encoder_event is not None:
            if has_cached_embedding or has_raw_mm_input:
                outstanding_prefetches += 1
            continue
        if has_cached_embedding:
            outstanding_prefetches += 1
            continue
        if not has_raw_mm_input:
            continue
        cumsum = mm_data.get("multimodal_embed_mask_cumsum")
        if cumsum is None:
            continue
        candidates.append((req, mm_data, cumsum))

    available_slots = min(max_prefetch, max_prefetch_ahead - outstanding_prefetches)
    if available_slots <= 0:
        return []
    return candidates[:available_slots]


def _dispatch_cross_iter_prefetch(
    model: "MultimodalModelMixin",
    candidates: Sequence[tuple["LlmRequest", Dict[str, Any], torch.Tensor]],
    aux_stream: "torch.cuda.Stream",
) -> None:
    """H2D-copy MM data, run the encoder, and cache embeddings on `aux_stream`.

    Stamps a CUDA event on every candidate's `py_mm_encoder_event` so input
    preparation waits on it for the first chunk that reads staged tensors.
    The event covers all work queued in the aux-stream block, so the same
    event object is shared across all candidates.
    """
    encoder_cache_enabled = model.encoder_cache_active
    params_list = [
        MultimodalParams(
            multimodal_input=_build_request_multimodal_input(req, encoder_cache_enabled),
            multimodal_data=mm_data,
            multimodal_runtime=MultimodalRuntimeData(
                past_seen_token_num=0,
                chunk_end_pos=cumsum.numel(),
                embed_mask_cumsum=cumsum,
            ),
        )
        for req, mm_data, cumsum in candidates
    ]

    # Prefetch targets requests outside the current iteration, so their
    # multimodal tensors are not touched by the main stream. The caller queues
    # this after the iteration's LLM kernels so aux-stream H2D copies and
    # encoder work can overlap them.
    #
    # Request-local ordering is handled by `encoder_event`; input preparation waits on it and
    # `record_stream`s the request's CUDA tensors so post-prefill request cleanup cannot release
    # storage while main-stream work is pending. Persistent-cache clones use their own producer
    # events and consumer `record_stream` calls inside `TensorLRUCache`.
    encoder_event = None
    try:
        with _run_on_aux_stream(aux_stream) as encoder_event:
            encoder_cache = model._multimodal_encoder_cache if encoder_cache_enabled else None
            cache_misses: list[MultimodalParams] = []
            partial_hits: list[tuple[MultimodalParams, EncoderCachePartition]] = []
            if encoder_cache is None:
                cache_misses = params_list
            else:
                for param in params_list:
                    partition = model.partition_encoder_cache(param, encoder_cache)
                    if partition is None or partition.is_full_miss:
                        cache_misses.append(param)
                    elif partition.is_full_hit:
                        param.multimodal_data["multimodal_embedding"] = (
                            _assemble_multimodal_encoder_embeddings(
                                partition.hits, len(partition.keys)
                            )
                        )
                    else:
                        partial_hits.append((param, partition))

            params_to_transfer = cache_misses + [param for param, _ in partial_hits]
            for param in params_to_transfer:
                param.to_device(
                    "multimodal_data",
                    "cuda",
                    pin_memory=prefer_pinned(),
                    target_keywords=getattr(model, "multimodal_data_device_paths", None),
                )
            # `to_device` may replace `multimodal_data` with a new dict; reattach
            # the (possibly new) dict to each request so the next iteration's
            # `_prepare_inputs` sees the cached embedding stamped below. Mirrors
            # the reassignment at the canonical to_device call site in
            # DecoderInputPreparer.prepare_inputs.
            for (req, _, _), p in zip(candidates, params_list):
                req.py_multimodal_data = p.multimodal_data

            # Prefetch runs between executor steps, outside `ModelCaller`, so the vision tower's
            # TP all-reduces can return NCCL window tensors here. The stored embeddings are read
            # next iteration, so keep a clone rather than a view of a released window.
            with discard_nccl_window_tensor_outputs(params_to_transfer):
                if partial_hits and encoder_cache is not None:
                    model._encode_with_partial_cache(partial_hits, encoder_cache)
                if cache_misses:
                    encoder_output = model._run_multimodal_encoder(cache_misses).clone()
                    _store_chunked_prefill_embeddings(cache_misses, [encoder_output])
                    if encoder_cache is not None:
                        for param in cache_misses:
                            model._write_encoder_cache_entries(param, encoder_cache)

            # Prefetch only needs to attach each request's embedding. Validate each request
            # independently instead of gathering the unused batch output with `torch.cat`.
            for param in params_list:
                embedding = param.multimodal_data.get("multimodal_embedding")
                if not isinstance(embedding, torch.Tensor):
                    raise ValueError("Multimodal encoder prefetch did not produce an embedding.")
                model._validate_embeddings([embedding], [param])
    finally:
        # Stash the event on every candidate's durable LlmRequest (not the
        # per-iter `MultimodalParams`), since `_prepare_inputs` rebuilds the
        # wrapper each iteration. The transfer to `MultimodalParams.encoder_event`
        # happens in `_prepare_inputs` when the request is next scheduled.
        #
        # This runs in `finally` (and `_run_on_aux_stream` records the event in
        # its own `finally`) so that on partial failure -- e.g. `to_device`
        # mutated `req.py_multimodal_data` in place to aux-stream CUDA tensors,
        # then `encode_multimodal_inputs` raised -- the consumer still has an
        # event to wait on before reading those tensors on the main stream.
        # Without this, the request would carry aux-stream tensors with no sync
        # point, producing a cross-stream data race in the next iteration's
        # in-iter encode path.
        if encoder_event is not None:
            for req, _, _ in candidates:
                req.py_mm_encoder_event = encoder_event


def maybe_prefetch_mm_encoder_for_next_iter(
    model: Any,
    pending_requests: Sequence["LlmRequest"],
    in_flight_request_ids: Iterable[int] = (),
    max_prefetch: int = 1,
    max_prefetch_ahead: Optional[int] = None,
) -> int:
    """Speculative cross-iteration MM encoder prefetch on a side CUDA stream.

    For up to `max_prefetch` `pending_requests`, subject to the outstanding ahead cap, runs
    `model.encode_multimodal_inputs` on a side CUDA stream.

    The resulting embeddings are written into `request.py_multimodal_data` so the next iteration's
    `_prepare_inputs` picks them up via the standard cache path, and a CUDA event is stamped on
    `request.py_mm_encoder_event` for `_prepare_inputs` to transfer onto the new `MultimodalParams`.

    `_prepare_inputs` waits on the event before the main stream reads the staged tensors.

    While the current iteration's LLM kernels run on the main stream, this queues encoder work for
    an "admit-likely context" request on the aux stream.

    Mis-predictions waste GPU time, but cached embeddings remain valid until the request is admitted
    or terminated. Examples include:

    - The prefetched request can be terminated before admission (client cancel / disconnect,
      timeout, validation failure, ...).
    - With `max_prefetch < len(pending)`, if the head is bumped by budget reasons, the next-admitted
      request is one we did not prefetch.

    Gated by `MultimodalConfig.encoder_side_stream_max_ahead`: 0 disables the side stream; a
    positive integer enables it and caps the total number of not-in-flight requests with
    prefetched MM encoder work.

    Returns the number of requests for which an encoder kick-off was queued.
    """
    if not isinstance(model, MultimodalModelMixin):
        return 0
    if max_prefetch <= 0:
        return 0
    if max_prefetch_ahead is None:
        max_prefetch_ahead = 0
    if max_prefetch_ahead <= 0:
        return 0
    # The encoder can hold the GIL while it waits on the device. Until the host functions of a
    # replayed graph have been drained, these requests are encoded when scheduled instead.
    if hostfuncs_pending():
        return 0

    aux_stream = _get_mm_aux_stream(max_prefetch_ahead)
    if aux_stream is None:
        return 0

    candidates = _collect_cross_iter_prefetch_candidates(
        pending_requests, in_flight_request_ids, max_prefetch, max_prefetch_ahead
    )
    if not candidates:
        return 0
    _dispatch_cross_iter_prefetch(model, candidates, aux_stream)
    return len(candidates)
