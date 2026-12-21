# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Data files that an E2E breakdown reads in place of the data that it makes.

Three environment variables point the tool at the data of a served engine. Each one is optional.
Without them, the tool makes the data as the cases set (``cases.BreakdownCase``).

* ``TLLM_E2E_BREAKDOWN_CHECKPOINT``: a checkpoint directory. The engine loads its configuration
  and its weights (``load_format: auto``) in place of those of ``--model``.
* ``TLLM_E2E_BREAKDOWN_INPUTS``: a directory of input files. They give the lengths and the token
  ids of the requests.
* ``TLLM_E2E_BREAKDOWN_KV_CACHE``: a directory of KV cache files. They give the contents of the
  caches of the requests.

On rank ``r``, input set ``k`` of a case reads ``<directory>/<case>/set<k>/rank<r>/inputs.pt`` and
``kv_cache.pt``. One directory can hold the two files. A case runs ``samples`` input sets, so each
set and rank must have its files. Each file is a dict that ``torch.save`` writes, and the tool
loads it with ``weights_only=True``. The ranks of a tensor-parallel group run one batch, so their
input files must hold the same data. Under attention DP, each rank runs a batch of its own.

``inputs.pt`` holds these entries:

* ``past_lens``: an integer tensor with one value for each request. The value is the number of
  tokens in the KV cache before the first input token of the request.
* ``input_lens``: an integer tensor with the number of input tokens of each request. A decode
  request has the tokens of one decode step: its last token, then its draft tokens. A prefill
  request has the tokens of its chunk.
* ``input_ids``: an integer tensor with the token ids of the forward, request after request.

The input files replace the request lengths and the token ids that the case sets: ``kv_len``,
``input_len``, ``decode_inputs``, and ``prompt_ids`` for the chunk of a prefill. The cached tokens
of a prefill request keep the ids that ``prompt_ids`` sets. The engine limits come from the serving
configuration and the cases, and the lengths of the files must be in these limits.

``kv_cache.pt`` holds the caches of the requests in the KV cache manager of the target model, a
``KVCacheManagerV2``. Each layer group of the manager stores its pages in regions
(``get_aggregated_pages``). A layer group holds the token pages of each request, or one slot for
each request, such as the slot of a recurrent state. These are the entries of the file:

* ``past_lens``: as in ``inputs.pt``.
* ``layout``: a list with one item for each layer group: the list of the page bytes of each region
  of the group. It must be the layout of the engine.
* ``pages/<i>/<g>/ordinals``: an integer tensor with the block ordinals of the pages of request
  ``i`` in layer group ``g``.
* ``pages/<i>/<g>/<k>``: a uint8 tensor with the bytes of these pages in region ``k``, one row for
  each ordinal.
* ``slots/<i>/<g>/<k>``: a uint8 tensor with the bytes of the slot of request ``i`` in region
  ``k`` of layer group ``g``.

The KV cache files replace the ``cache_fill`` of the case. Before a set runs, the tool sets all the
caches to zero. Then it writes the pages and the slots of the file into those of its requests.
"""

from __future__ import annotations

import os
import pickle
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor

#: A checkpoint directory whose configuration and weights the engine loads.
CHECKPOINT_ENV = "TLLM_E2E_BREAKDOWN_CHECKPOINT"
#: A directory of input files (``inputs.pt``).
INPUTS_ENV = "TLLM_E2E_BREAKDOWN_INPUTS"
#: A directory of KV cache files (``kv_cache.pt``).
KV_CACHE_ENV = "TLLM_E2E_BREAKDOWN_KV_CACHE"
INPUTS_FILE = "inputs.pt"
KV_CACHE_FILE = "kv_cache.pt"

#: The errors of a data file that cannot be read.
READ_ERRORS = (OSError, EOFError, ValueError, RuntimeError, pickle.UnpicklingError)

#: The bytes of the page rows that a copy to the GPU moves at a time (``restore_kv_cache``).
_COPY_BYTES = 64 << 20
_KV_ENTRY = re.compile(r"^(pages|slots)/(\d+)/(\d+)/(ordinals|\d+)$")

#: A region of a layer group: its base address, the bytes of a page, the bytes between two slots,
#: and the number of slots.
Region = Tuple[int, int, int, int]


@dataclass(frozen=True)
class DataFiles:
    """The directories of the input files and the KV cache files; None where the tool makes the data."""

    inputs: Optional[str] = None
    kv_cache: Optional[str] = None

    @classmethod
    def from_environ(cls, environ: Mapping[str, str]) -> "DataFiles":
        """The directories that :data:`INPUTS_ENV` and :data:`KV_CACHE_ENV` set in ``environ``."""
        directories: Dict[str, str] = {}
        for field, name in (("inputs", INPUTS_ENV), ("kv_cache", KV_CACHE_ENV)):
            value = environ.get(name)
            if not value:
                continue
            if not os.path.isdir(value):
                raise ValueError(f"{name}={value}: not a directory")
            directories[field] = os.path.abspath(value)
        return cls(**directories)

    def inputs_path(self, case: str, sample: int, rank: int) -> Optional[str]:
        return _path(self.inputs, INPUTS_FILE, case, sample, rank)

    def kv_cache_path(self, case: str, sample: int, rank: int) -> Optional[str]:
        return _path(self.kv_cache, KV_CACHE_FILE, case, sample, rank)

    def missing(self, cases: Sequence[Any], world_size: int) -> List[str]:
        """The files that the input sets of ``cases`` read on ``world_size`` ranks and that are not there."""
        paths = []
        for case in cases:
            for sample in range(case.samples):
                for rank in range(world_size):
                    for path in (
                        self.inputs_path(case.name, sample, rank),
                        self.kv_cache_path(case.name, sample, rank),
                    ):
                        if path is not None and not os.path.isfile(path):
                            paths.append(path)
        return paths


def _path(directory: Optional[str], name: str, case: str, sample: int, rank: int) -> Optional[str]:
    if directory is None:
        return None
    return os.path.join(directory, case, f"set{sample}", f"rank{rank}", name)


def load_file(path: str) -> Dict[str, Any]:
    """The dict of the data file ``path``, with its tensors mapped from the file into CPU memory."""
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a dict of tensors, not a {type(data).__name__}")
    return data


def _integers(data: Mapping[str, Any], key: str, path: str, count: Optional[int]) -> List[int]:
    """The integer tensor ``data[key]`` as a list; ``count`` values, when it is set."""
    value = data.get(key)
    if (
        not isinstance(value, torch.Tensor)
        or value.dim() != 1
        or value.dtype.is_floating_point
        or value.dtype.is_complex
        or value.dtype == torch.bool
        or (count is not None and value.numel() != count)
    ):
        shape = f"[{count}]" if count is not None else "1-D"
        raise ValueError(f"{path}: {key} must be a {shape} integer tensor")
    return [int(x) for x in value.tolist()]


def _past_lens(data: Mapping[str, Any], path: str, batch_size: int) -> List[int]:
    past = _integers(data, "past_lens", path, batch_size)
    if any(length < 0 for length in past):
        raise ValueError(f"{path}: past_lens {past} has a negative length")
    return past


@dataclass(frozen=True)
class Inputs:
    """The requests of an input file: their cached tokens, their input tokens and their token ids."""

    path: str
    past_lens: List[int]
    input_lens: List[int]
    #: int32, the ids of all the requests, request after request.
    input_ids: torch.Tensor

    def rows(self) -> List[List[int]]:
        """The token ids of each request."""
        rows, start = [], 0
        ids = self.input_ids.tolist()
        for length in self.input_lens:
            rows.append(ids[start : start + length])
            start += length
        return rows


def read_inputs(
    path: str, *, batch_size: int, vocab_size: int, tokens_per_request: Optional[int]
) -> Inputs:
    """The input file ``path`` of ``batch_size`` requests, checked.

    ``tokens_per_request`` is the number of tokens of a decode step, or None for a prefill.
    """
    data = load_file(path)
    unknown = sorted(set(data) - {"past_lens", "input_lens", "input_ids"})
    if unknown:
        raise ValueError(f"{path}: unknown entries {unknown}")
    past = _past_lens(data, path, batch_size)
    lengths = _integers(data, "input_lens", path, batch_size)
    if any(length < 1 for length in lengths):
        raise ValueError(f"{path}: input_lens {lengths} has a request with no input token")
    if tokens_per_request is not None and any(n != tokens_per_request for n in lengths):
        raise ValueError(
            f"{path}: input_lens {lengths}; a decode step of this engine runs "
            f"{tokens_per_request} tokens for each request"
        )
    ids = _integers(data, "input_ids", path, sum(lengths))
    if ids and (min(ids) < 0 or max(ids) >= vocab_size):
        raise ValueError(f"{path}: input_ids outside the vocabulary of {vocab_size} ids")
    return Inputs(path, past, lengths, torch.tensor(ids, dtype=torch.int32))


def read_kv_cache(path: str, *, batch_size: int) -> Dict[str, Any]:
    """The KV cache file ``path`` of ``batch_size`` requests, with its entries checked."""
    data = load_file(path)
    _past_lens(data, path, batch_size)
    layout = data.get("layout")
    if not isinstance(layout, (list, tuple)) or not all(
        isinstance(group, (list, tuple)) and all(isinstance(size, int) for size in group)
        for group in layout
    ):
        raise ValueError(f"{path}: layout must be a list of lists of page bytes")
    for key in data:
        if key in ("past_lens", "layout"):
            continue
        match = _KV_ENTRY.match(key)
        if match is None or (match[1] == "slots" and match[4] == "ordinals"):
            raise ValueError(f"{path}: unknown entry {key}")
        request, group = int(match[2]), int(match[3])
        if request >= batch_size or group >= len(layout):
            raise ValueError(
                f"{path}: entry {key} is outside {batch_size} requests and {len(layout)} layer "
                "groups"
            )
        if match[4] == "ordinals":
            continue
        if int(match[4]) >= len(layout[group]):
            raise ValueError(f"{path}: entry {key} is outside the regions of layer group {group}")
        if match[1] == "pages" and f"pages/{request}/{group}/ordinals" not in data:
            raise ValueError(f"{path}: entry {key} has no pages/{request}/{group}/ordinals")
    return data


def page_regions(kv_cache_manager: Any) -> List[List[Region]]:
    """The regions of each layer group of ``kv_cache_manager``, by layer group id.

    The regions must be in GPU memory. A host-backed pool, as of a sparse KV cache offload, raises.
    """
    impl = getattr(kv_cache_manager, "impl", None)
    if (
        impl is None
        or not hasattr(impl, "pool_group_descs")
        or not hasattr(kv_cache_manager, "kv_cache_map")
    ):
        raise NotImplementedError(
            "the KV cache files need a KV cache manager of the KVCacheManagerV2 family, not a "
            f"{type(kv_cache_manager).__name__}"
        )
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

    slots: Dict[int, int] = {}
    # The address ranges of the pools whose pages are not in GPU memory.
    elsewhere: List[Tuple[int, int]] = []
    for pool_group in impl.pool_group_descs:
        for variant in pool_group.slot_desc.variants:
            slots[int(variant.layer_group_id)] = int(pool_group.num_slots)
        for pool in pool_group.pools:
            if pool.storage_medium != CacheTier.GPU_MEM:
                start = int(pool.base_address)
                elsewhere.append((start, start + int(pool_group.num_slots) * int(pool.slot_bytes)))
    layout = []
    for group, buffers in enumerate(impl.buffer_grouping):
        regions = [
            (int(desc.base), int(desc.size), int(desc.stride), slots[group])
            for desc in impl.get_aggregated_pages(buffers)
            if int(desc.layer_group_id) == group
        ]
        if any(start <= region[0] < end for region in regions for start, end in elsewhere):
            raise NotImplementedError(
                f"layer group {group} has pages outside GPU memory; the KV cache files write the "
                "pages of GPU pools only"
            )
        layout.append(regions)
    return layout


def _view(region: Region) -> torch.Tensor:
    """The pages of ``region``: one row of page bytes for each slot."""
    base, size, stride, num_slots = region
    return convert_to_torch_tensor(TensorWrapper(base, torch.uint8, [num_slots, size], [stride, 1]))


def _rows(data: Mapping[str, Any], key: str, path: str, shape: Tuple[int, ...]) -> torch.Tensor:
    rows = data.get(key)
    if (
        not isinstance(rows, torch.Tensor)
        or rows.dtype != torch.uint8
        or tuple(rows.shape) != shape
    ):
        raise ValueError(f"{path}: {key} must be a uint8 tensor of the shape {list(shape)}")
    return rows


def _copy_rows(view: torch.Tensor, slots: List[int], rows: torch.Tensor, picks: List[int]) -> None:
    """Write row ``picks[j]`` of ``rows`` into the page of slot ``slots[j]`` of ``view``."""
    step = max(1, _COPY_BYTES // max(int(view.shape[1]), 1))
    for start in range(0, len(slots), step):
        index = torch.tensor(slots[start : start + step], dtype=torch.long, device=view.device)
        chunk = rows[torch.tensor(picks[start : start + step], dtype=torch.long)]
        view[index] = chunk.to(view.device)


def restore_kv_cache(
    data: Mapping[str, Any], path: str, kv_cache_manager: Any, request_ids: Sequence[int]
) -> Dict[str, int]:
    """Write the pages and the slots of the KV cache file ``data`` into the caches of ``request_ids``.

    Request ``i`` of the file goes to ``request_ids[i]``. A page of the file goes to the page of the
    same block ordinal. The result counts the pages that the tool wrote, the pages of the file that
    the request has not (``missing``), the pages of the request that the file has not (``extra``),
    and the slots that the tool wrote. The pages of the request that the file has not keep their
    values.
    """
    from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

    layout = page_regions(kv_cache_manager)
    sizes = [[region[1] for region in regions] for regions in layout]
    if [list(group) for group in data["layout"]] != sizes:
        raise ValueError(
            f"{path}: the layout {data['layout']} is not the layout {sizes} of the engine's KV "
            "cache manager: the file is of another model, parallel mapping or cache configuration"
        )
    bad = int(BAD_PAGE_INDEX)
    counts = {"pages": 0, "missing": 0, "extra": 0, "slots": 0}
    for i, request_id in enumerate(request_ids):
        cache = kv_cache_manager.kv_cache_map[request_id]
        for group, regions in enumerate(layout):
            if not regions:
                continue
            num_slots = regions[0][3]
            prefix = f"pages/{i}/{group}/"
            if prefix + "ordinals" in data:
                ordinals = _integers(data, prefix + "ordinals", path, None)
                if len(set(ordinals)) != len(ordinals) or min(ordinals, default=0) < 0:
                    raise ValueError(
                        f"{path}: {prefix}ordinals has a negative or a repeated block ordinal"
                    )
                pages = [int(page) for page in cache.get_aggregated_page_indices(group)]
                picks, slots = [], []
                for row, ordinal in enumerate(ordinals):
                    page = pages[ordinal] if 0 <= ordinal < len(pages) else bad
                    if page != bad and 0 <= page < num_slots:
                        picks.append(row)
                        slots.append(page)
                counts["missing"] += len(ordinals) - len(slots)
                held = set(ordinals)
                counts["extra"] += sum(
                    1 for ordinal, page in enumerate(pages) if page != bad and ordinal not in held
                )
                for k, region in enumerate(regions):
                    rows = _rows(data, f"{prefix}{k}", path, (len(ordinals), region[1]))
                    if slots:
                        _copy_rows(_view(region), slots, rows, picks)
                counts["pages"] += len(slots)
            prefix = f"slots/{i}/{group}/"
            if any(f"{prefix}{k}" in data for k in range(len(regions))):
                slot = int(cache.get_ssm_block_base_index(group))
                if not 0 <= slot < num_slots:
                    raise ValueError(
                        f"{path}: request {i} has slots in layer group {group}, and the engine's "
                        f"request {request_id} has no slot there"
                    )
                for k, region in enumerate(regions):
                    row = _rows(data, f"{prefix}{k}", path, (region[1],))
                    view = _view(region)
                    view[slot] = row.to(view.device)
                counts["slots"] += 1
    return counts
