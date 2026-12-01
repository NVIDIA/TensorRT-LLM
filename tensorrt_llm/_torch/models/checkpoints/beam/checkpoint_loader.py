# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weights of the Beam NVFP4 full-model target: a direct preload through the native loader.

`BeamNvfp4CheckpointLoader` reaches the native `ModelLoader` in one of two ways: the
`checkpoint_format` name `beam_nvfp4` (registered in `_torch/models/checkpoints/beam`),
from which each rank builds one with the HF loaders, or an instance passed through the
LLM API's `checkpoint_loader`. The native loader constructs the
target, materializes it on the rank's device and then calls `load_weights(checkpoint_dir,
mapping, model=...)`; this loader hands the directory to the target's `load_checkpoint`,
which streams bounded tiles straight into the target's own rank-local storage (packed E2M1
codes, E4M3 block scales, FP32 scalars, BF16/FP32 dense tensors) as one all-rank transaction,
and returns no weight dictionary. The native lifecycle continues as for any preloaded checkpoint
(`is_weights_preloaded`). Configuration loading is the HF loader's; everything else, including
the HF weight-name mapping (`checkpoint_format` stays `"HF"` on the instance), is the HF
checkpoint loader's own behavior.

The checkpoint holds no FP8 KV-cache scales. An explicitly constructed loader takes the table
as its `kv_cache_scales` argument (`read_kv_cache_scales`) and never reads the environment;
the registered loader reads the configured scale file or its process override,
`TRTLLM_MODELING_V2_KV_CACHE_SCALES`, when it is built. Before the target load, each rank checks that all ranks
hold the same table and that it matches the selected KV cache. An FP8 cache requires the
table and a BF16 cache rejects it.

With a DFlash drafter the native loader then reads the drafter checkpoint
(`speculative_model`) through the same loader, without a model: that second load is the HF
loader's ordinary weight dictionary, which the target's `load_draft_weights` hands to the
drafter's own loader. It is accepted only after the target transaction completed and only for
a directory other than the target's, so neither load can run the other's path; the target
stays preloaded.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from typing import TYPE_CHECKING, Any, Optional, Protocol

from tensorrt_llm._torch.models.checkpoints.base_config_loader import BaseConfigLoader
from tensorrt_llm._torch.models.checkpoints.base_weight_loader import BaseWeightLoader
from tensorrt_llm._torch.models.checkpoints.base_weight_mapper import BaseWeightMapper
from tensorrt_llm._torch.models.checkpoints.beam.kv_cache_scales import fp8_kv_scale_pairs
from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_loader import HfCheckpointLoader
from tensorrt_llm._torch.models.checkpoints.hf.config_loader import HfConfigLoader
from tensorrt_llm._torch.models.checkpoints.hf.weight_loader import HfWeightLoader
from tensorrt_llm._torch.models.modeling_utils import (
    register_checkpoint_loader,
    register_checkpoint_weight_loader,
    register_config_loader,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

if TYPE_CHECKING:
    from tensorrt_llm.quantization.mode import QuantAlgo

    class _KvCacheTarget(Protocol):
        @property
        def kv_cache_quant_algo(self) -> Optional[QuantAlgo]: ...


BEAM_NVFP4_CHECKPOINT_FORMAT = "beam_nvfp4"
register_checkpoint_weight_loader(BEAM_NVFP4_CHECKPOINT_FORMAT)(HfWeightLoader)
register_config_loader(BEAM_NVFP4_CHECKPOINT_FORMAT)(HfConfigLoader)

#: The environment setting naming the FP8 KV-cache scale table (a JSON file) of the loader that
#: `checkpoint_format: beam_nvfp4` selects. Experimental and process-scoped: one engine
#: configuration per server process, forwarded to every rank like every `TRTLLM*` variable.
KV_CACHE_SCALES_ENV = "TRTLLM_MODELING_V2_KV_CACHE_SCALES"


def _scale_section(table: dict, section: str, path: str) -> Optional[tuple]:
    entry = table.get(section)
    if entry is None:
        return None
    scales = entry.get("scales") if isinstance(entry, dict) else None
    layers = entry.get("layers") if isinstance(entry, dict) else None
    if not isinstance(scales, dict) or type(layers) is not int or layers < 1:
        raise ValueError(f"{path}: {section!r} must hold 'layers' and a 'scales' map")
    if sorted(scales) != sorted(str(i) for i in range(layers)):
        raise ValueError(
            f"{path}: {section!r} scales must name logical layers 0..{layers - 1}, got "
            f"{sorted(scales)}"
        )
    values = []
    for i in range(layers):
        value = scales[str(i)]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{path}: {section} layer {i} scale {value!r} is not finite and > 0")
        values.append(float(value))
    fp8_kv_scale_pairs(values, f"{path}: {section}")
    return tuple(values)


def read_kv_cache_scales(path: str) -> dict:
    """The FP8 KV-cache scale table in the JSON file `path`, validated.

    The file maps `"target"` and optionally `"draft"` to `{"layers": n, "scales": {"0": s0,
    ..., "n-1": s}}`: one finite positive scale per logical layer whose FP32 value and
    reciprocal are finite and normal, shared by K and V (a value `x` is stored as
    `e4m3(x / s)`, read as `code * s`). Returns `{"target":
    (...), "draft": (...) or None, "source": path, "sha256": <file digest>}`.
    """
    with open(path, "rb") as f:
        data = f.read()
    table = json.loads(data)
    if not isinstance(table, dict):
        raise ValueError(f"{path}: a KV-cache scale table is a JSON object")
    target = _scale_section(table, "target", path)
    if target is None:
        raise ValueError(f"{path}: the KV-cache scale table has no 'target' section")
    return {
        "target": target,
        "draft": _scale_section(table, "draft", path),
        "source": os.path.abspath(path),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def kv_cache_scales_from_environment() -> Optional[dict]:
    """Read the process override, if present."""
    return resolve_kv_cache_scales(None)


def resolve_kv_cache_scales(configured_path: Optional[str]) -> Optional[dict]:
    """Read the process override when supplied, otherwise the configured Beam scale file."""
    override = os.environ.get(KV_CACHE_SCALES_ENV)
    path = override or configured_path
    if not path:
        return None
    try:
        return read_kv_cache_scales(path)
    except (OSError, ValueError) as e:
        setting = KV_CACHE_SCALES_ENV if override else "beam_kv_cache_scale_file"
        raise ValueError(f"{setting}={path!r}: {e}") from e


def _table_identity(table: Optional[dict]) -> Optional[tuple]:
    if table is None:
        return None
    draft = table.get("draft")
    return (
        table.get("sha256"),
        tuple(table["target"]),
        None if draft is None else tuple(draft),
    )


class BeamNvfp4CheckpointLoader(HfCheckpointLoader):
    """Preload the Beam NVFP4 full-model target; read a drafter's weights after it.

    `kv_cache_scales` (`read_kv_cache_scales`) is the FP8 KV cache's scale table, handed to
    the target's `load_checkpoint` on every rank; None for a BF16 KV cache. The registered
    factory resolves the configured file and optional environment override. `weight_loader`,
    `weight_mapper` and `config_loader` are the native factory's HF loaders.
    """

    def __init__(
        self,
        kv_cache_scales: Optional[dict] = None,
        *,
        weight_loader: Optional[BaseWeightLoader] = None,
        weight_mapper: Optional[BaseWeightMapper] = None,
        config_loader: Optional[BaseConfigLoader] = None,
    ) -> None:
        super().__init__(
            weight_loader=weight_loader, weight_mapper=weight_mapper, config_loader=config_loader
        )
        self._preloaded = False
        self._target_dir: Optional[str] = None
        self.kv_cache_scales = kv_cache_scales

    @classmethod
    def from_environment(
        cls,
        *,
        weight_loader: Optional[BaseWeightLoader] = None,
        weight_mapper: Optional[BaseWeightMapper] = None,
        config_loader: Optional[BaseConfigLoader] = None,
    ) -> "BeamNvfp4CheckpointLoader":
        """Build an explicit loader from the process override."""
        return cls(
            kv_cache_scales_from_environment(),
            weight_loader=weight_loader,
            weight_mapper=weight_mapper,
            config_loader=config_loader,
        )

    def __getstate__(self) -> dict[str, object]:
        # Carry configured loaders and resolved scales, but each rank must preload its target.
        return {**self.__dict__, "_preloaded": False, "_target_dir": None}

    def load_weights(self, checkpoint_dir: str, mapping: Mapping, **kwargs: Any) -> dict[str, Any]:
        model = kwargs.get("model")
        if model is None:
            return self._load_draft_weights(checkpoint_dir, mapping, **kwargs)
        self._preloaded = False
        self._target_dir = None
        load_checkpoint = getattr(model, "load_checkpoint", None)
        if not callable(load_checkpoint):
            raise TypeError(
                f"BeamNvfp4CheckpointLoader received {type(model).__name__}, which has no callable "
                "load_checkpoint(checkpoint_dir, kv_cache_scales=...). Check the ModelingV2 "
                "routing diagnostics for why the Beam NVFP4 target was not selected."
            )
        self._check_kv_cache_scales(model, mapping)
        load_checkpoint(checkpoint_dir, kv_cache_scales=self.kv_cache_scales)
        self._target_dir = os.path.realpath(checkpoint_dir)
        self._preloaded = True
        return {}

    def _check_kv_cache_scales(self, model: _KvCacheTarget, mapping: Mapping) -> None:
        """Every rank holds the same table, and it matches the engine's KV-cache selection.

        Collective (the target load is): the all-rank gather comes first, so every rank reaches
        the same verdict from the same facts and none is left waiting in the load.
        """
        from tensorrt_llm._torch.distributed import Distributed
        from tensorrt_llm.quantization.mode import QuantAlgo

        identities = Distributed.get(mapping).allgather(_table_identity(self.kv_cache_scales))
        if any(identity != identities[0] for identity in identities):
            digests = [None if i is None else i[0] for i in identities]
            raise ValueError(
                f"the ranks hold different FP8 KV-cache scale tables (sha256 per rank: {digests})"
            )
        table = self.kv_cache_scales
        fp8 = model.kv_cache_quant_algo == QuantAlgo.FP8
        if fp8 and table is None:
            raise ValueError(
                "kv_cache_config.dtype 'fp8' needs the FP8 KV-cache scale table of the target "
                "and the drafter (the checkpoint holds none): configure beam_kv_cache_scale_file, set "
                f"{KV_CACHE_SCALES_ENV}=<scale table JSON> for the server process, or pass "
                "BeamNvfp4CheckpointLoader(kv_cache_scales=read_kv_cache_scales(path))"
            )
        if not fp8 and table is not None:
            raise ValueError(
                f"the KV-cache scale table {table.get('source')} was given, but the KV cache is "
                f"BF16; select kv_cache_config.dtype 'fp8' or remove the table (unset "
                f"{KV_CACHE_SCALES_ENV})"
            )
        if fp8 and getattr(model, "draft_model", None) is not None and table.get("draft") is None:
            raise ValueError(
                f"{table.get('source')}: the KV-cache scale table has no 'draft' section for the "
                "DFlash drafter's FP8 KV cache"
            )

    def _load_draft_weights(self, checkpoint_dir: str, mapping: Mapping, **kwargs: Any) -> dict:
        """The drafter checkpoint's tensors, read by the HF loader for the drafter's own load."""
        if not self._preloaded:
            raise RuntimeError(
                f"{checkpoint_dir!r}: a weight load without the target model is the drafter's, "
                "which follows the Beam target's own load"
            )
        if os.path.realpath(checkpoint_dir) == self._target_dir:
            raise ValueError(
                f"{checkpoint_dir!r} is the Beam target's checkpoint; a drafter load names the "
                "drafter checkpoint (speculative_model)"
            )
        return super().load_weights(checkpoint_dir, mapping=mapping, **kwargs)

    def is_weights_preloaded(self) -> bool:
        return self._preloaded


@register_checkpoint_loader(BEAM_NVFP4_CHECKPOINT_FORMAT)
def beam_nvfp4_checkpoint_loader(
    *,
    beam_kv_cache_scale_file: Optional[str] = None,
    weight_loader: Optional[BaseWeightLoader] = None,
    weight_mapper: Optional[BaseWeightMapper] = None,
    config_loader: Optional[BaseConfigLoader] = None,
) -> BeamNvfp4CheckpointLoader:
    """Build the registered Beam loader with its validated scale table."""
    loader = BeamNvfp4CheckpointLoader(
        resolve_kv_cache_scales(beam_kv_cache_scale_file),
        weight_loader=weight_loader,
        weight_mapper=weight_mapper,
        config_loader=config_loader,
    )
    table = loader.kv_cache_scales
    logger.info(
        f"checkpoint_format {BEAM_NVFP4_CHECKPOINT_FORMAT}: {type(loader).__name__}, KV-cache "
        "scale table "
        + (
            f"{table['source']} sha256 {table['sha256']}"
            if table is not None
            else f"none ({KV_CACHE_SCALES_ENV} unset)"
        )
    )
    return loader
