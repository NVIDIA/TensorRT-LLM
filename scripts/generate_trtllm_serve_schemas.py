# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Export editor schemas from the configuration types, without constructing an LLM."""

from __future__ import annotations

import argparse
import copy
import json
import runpy
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pydantic.json_schema import JsonSchemaValue
    from pydantic_core import core_schema

_DOCS_URL = "https://nvidia.github.io/TensorRT-LLM"
_JSON_TYPES = {"string", "number", "integer", "boolean", "null", "array", "object"}
_DYNAMIC_EPLB_PREFILL_SCHEMA = "DynamicEplbPrefill"
SERVE_SCHEMA = "trtllm-serve-config.schema.json"
DISAGG_SCHEMA = "trtllm-serve-disagg-config.schema.json"
VISUAL_GEN_SCHEMA = "trtllm-serve-visual-gen-config.schema.json"
_SCHEMA_COMMANDS = {
    SERVE_SCHEMA: "trtllm-serve --config",
    DISAGG_SCHEMA: "trtllm-serve disaggregated --config",
    VISUAL_GEN_SCHEMA: "trtllm-serve --visual_gen_args",
}


class _ServeSchemaGeneratorMixin:
    """Keep YAML-representable union branches and ignore autodoc-only type labels."""

    # Recheck these overrides on Pydantic upgrades; they inspect its schema internals.
    def handle_invalid_for_json_schema(
        self, schema: core_schema.CoreSchema, error_info: str
    ) -> JsonSchemaValue:
        # Reject unsupported values without dropping the field or its nullable/union alternatives.
        return {"not": {}}

    def generate_inner(self, schema: core_schema.CoreSchema) -> JsonSchemaValue:
        metadata = schema.get("metadata", {})
        extra = metadata.get("pydantic_js_extra")
        if isinstance(extra, dict) and isinstance(extra.get("type"), str):
            if extra["type"] not in _JSON_TYPES:
                schema = {
                    **schema,
                    "metadata": {
                        **metadata,
                        "pydantic_js_extra": {
                            key: value for key, value in extra.items() if key != "type"
                        },
                    },
                }
        return super().generate_inner(schema)

    def model_fields_schema(self, schema: core_schema.ModelFieldsSchema) -> JsonSchemaValue:
        result = super().model_fields_schema(schema)
        properties = result["properties"]
        for field in schema["fields"].values():
            aliases = field.get("validation_alias")
            if isinstance(aliases, list):
                names = [
                    alias[0]
                    for alias in aliases
                    if isinstance(alias, list) and len(alias) == 1 and isinstance(alias[0], str)
                ]
                if names and names[0] in properties:
                    for name in names[1:]:
                        properties[name] = copy.deepcopy(properties[names[0]])
        return result

    def tagged_union_schema(self, schema: core_schema.TaggedUnionSchema) -> JsonSchemaValue:
        result = super().tagged_union_schema(schema)
        # Pydantic emits the tag's JSON name (alias resolved) only for field discriminators.
        tag = result.get("discriminator", {}).get("propertyName")
        if tag is not None:
            # Validation reads the tag before choosing a branch, so a mapping without it is
            # rejected even when the branch model defaults the field. Require it on the union
            # branches only; the shared definitions keep their Python defaults.
            for branch in result.get("oneOf", []):
                required = branch.setdefault("required", [])
                if tag not in required:
                    required.append(tag)
        return result

    def dataclass_schema(self, schema: core_schema.DataclassSchema) -> JsonSchemaValue:
        result = super().dataclass_schema(schema)
        # These configs are constructed with **yaml_dict, which rejects unknown arguments.
        self.resolve_ref_schema(result)["additionalProperties"] = False
        return result


@cache
def _schema_generator() -> type:
    """Create the Pydantic generator only when full schema generation is requested."""
    from pydantic.json_schema import GenerateJsonSchema

    class ServeSchemaGenerator(_ServeSchemaGeneratorMixin, GenerateJsonSchema):
        pass

    return ServeSchemaGenerator


def _schema_for(annotation: Any, parent: dict | None = None) -> dict:
    from pydantic import TypeAdapter

    schema = TypeAdapter(annotation).json_schema(schema_generator=_schema_generator())
    if parent is not None:
        definitions = parent.setdefault("$defs", {})
        for name, definition in schema.pop("$defs", {}).items():
            if name in definitions and definitions[name] != definition:
                raise ValueError(f"Conflicting schema definition: {name}")
            definitions[name] = definition
    return schema


def _nullable(schema: dict) -> dict:
    return {"anyOf": [schema, {"type": "null"}]}


def _dwdp_launch_rules() -> list[dict]:
    """``if``/``then`` rules mirroring ``TorchLlmArgs.validate_dwdp_launch()``.

    They hold only for values the YAML sets: a default, a ``--set`` value from the command line
    and, in a disaggregated configuration, a value a server inherits from the top level are left
    to runtime validation, so no rule requires a field.
    """

    def when(
        dwdp: dict,
        *,
        if_props: dict[str, dict] | None = None,
        if_required: tuple[str, ...] = (),
        **then: dict,
    ) -> dict:
        return {
            "if": {
                "properties": {"dwdp_config": {"type": "object", **dwdp}, **(if_props or {})},
                "required": ["dwdp_config", *if_required],
            },
            "then": {"properties": then},
        }

    def dwdp_fields(required: tuple[str, ...] = (), **values: object) -> dict:
        return {
            "properties": {name: {"const": value} for name, value in values.items()},
            "required": list(required),
        }

    unset = {"type": "null"}
    standalone_dwdp = dwdp_fields(("enable_experts",), enable_experts=False)
    dspark_context_kv_only = {
        "type": "object",
        "properties": {
            "decoding_type": {"const": "DSpark"},
            "context_kv_only": {"const": True},
        },
        "required": ["decoding_type", "context_kv_only"],
    }
    return [
        # Expert DWDP (enable_experts, True by default): a DWDP group of complete model replicas,
        # no CUDA graphs.
        when(
            dwdp_fields(enable_experts=True),
            dwdp_config={"properties": {"dwdp_size": {"minimum": 2}}},
            cuda_graph_config=unset,
            pipeline_parallel_size={"const": 1},
            context_parallel_size={"const": 1},
        ),
        # Dense DWDP in either mode: eager execution and the features it rules out.
        when(
            dwdp_fields(("enable_dense",), enable_dense=True),
            cuda_graph_config=unset,
            torch_compile_config=unset,
            prefill_cuda_graph_backend={"const": "disabled"},
            sleep_config=unset,
            lora_config=unset,
            speculative_config=_nullable(dspark_context_kv_only),
            enable_locality_domains={"const": False},
            pipeline_parallel_size={"const": 1},
            context_parallel_size={"minimum": 1},
        ),
        # Attached to expert DWDP: tensor parallel size 1, the overlap scheduler off.
        when(
            dwdp_fields(("enable_dense",), enable_dense=True, enable_experts=True),
            tensor_parallel_size={"const": 1},
            disable_overlap_scheduler={"const": True},
        ),
        # Standalone on a Ulysses context-parallel instance (context_parallel_size > 1).
        when(
            standalone_dwdp,
            if_props={"context_parallel_size": {"minimum": 2}},
            if_required=("context_parallel_size",),
            cp_config={
                "type": "object",
                "properties": {"cp_type": {"const": "ULYSSES"}},
            },
            enable_attention_dp={"const": False},
            tensor_parallel_size={"const": 1},
        ),
        # Standalone with context_parallel_size explicitly 1: attention-DP instance.
        when(
            standalone_dwdp,
            if_props={"context_parallel_size": {"const": 1}},
            if_required=("context_parallel_size",),
            tensor_parallel_size={"minimum": 2},
            enable_attention_dp={"const": True},
        ),
        # Standalone with attention DP enabled (including when context_parallel_size is omitted
        # or inherited in a disaggregated worker): must be an attention-DP instance.
        when(
            standalone_dwdp,
            if_props={"enable_attention_dp": {"const": True}},
            if_required=("enable_attention_dp",),
            context_parallel_size={"const": 1},
            tensor_parallel_size={"minimum": 2},
        ),
        # Standalone with tensor_parallel_size > 1 (including when context_parallel_size is
        # omitted or inherited): must be an attention-DP instance.
        when(
            standalone_dwdp,
            if_props={"tensor_parallel_size": {"minimum": 2}},
            if_required=("tensor_parallel_size",),
            context_parallel_size={"const": 1},
            enable_attention_dp={"const": True},
        ),
    ]


def _is_set_to(name: str, schema: dict) -> dict:
    """The mapping sets ``name`` (it is required) to a value that matches ``schema``."""
    return {"properties": {name: schema}, "required": [name]}


def _encoder_parallel_launch_rules() -> list[dict]:
    """``if``/``then`` rules mirroring ``TorchLlmArgs._validate_encoder_data_parallel()``.

    Only its rules that compare a value with a constant are mirrored. The size must also divide
    ``tensor_parallel_size``, and attention DP with a smaller size has more rules; those compare two
    sizes and, like values the YAML does not set, are left to runtime validation.
    """

    def size_is(schema: dict) -> dict:
        return _is_set_to(
            "multimodal_config",
            {"type": "object", **_is_set_to("encoder_data_parallel_size", schema)},
        )

    return [
        {
            "if": size_is({"type": "integer"}),
            "then": {
                "properties": {
                    "pipeline_parallel_size": {"const": 1},
                    "context_parallel_size": {"const": 1},
                }
            },
        },
        {
            "if": {
                "allOf": [
                    _is_set_to("enable_attention_dp", {"const": False}),
                    size_is({"type": "integer", "minimum": 2}),
                ]
            },
            "then": {
                "properties": {
                    "mm_encoder_only": {"not": {"const": True}},
                }
            },
        },
    ]


def _launch_rules() -> list[dict]:
    """Top-level ``if``/``then`` rules: DWDP, encoder parallelism and deferred release.

    ``_dwdp_launch_rules()``, ``_encoder_parallel_launch_rules()``, plus
    ``TorchLlmArgs.validate_defer_generation_only_release()`` (the overlap loop without pipeline
    parallelism). As there, values the YAML does not set are left to runtime validation.
    """
    defer = {"type": "object", **_is_set_to("defer_generation_only_release", {"const": True})}
    return [
        *_dwdp_launch_rules(),
        *_encoder_parallel_launch_rules(),
        {
            "if": _is_set_to(
                "sparse_attention_config",
                {
                    "type": "object",
                    **_is_set_to(
                        "kv_cache_offload_config",
                        _is_set_to("gpu_cache_factor", {"type": "number", "exclusiveMaximum": 1}),
                    ),
                },
            ),
            # A worker can inherit speculative_config from the disaggregated launch.
            "then": {
                "properties": {
                    "speculative_config": {
                        "type": "object",
                        "properties": {"decoding_type": {"enum": ["MTP", "AUTO"]}},
                        "if": _is_set_to("decoding_type", {"const": "MTP"}),
                        "then": {"properties": {"max_draft_len": {"minimum": 1}}},
                    }
                }
            },
        },
        {
            "if": {
                "allOf": [
                    _is_set_to(
                        "sparse_attention_config",
                        {
                            "type": "object",
                            **_is_set_to("enable_kv_cache_offload", {"const": True}),
                        },
                    ),
                    _is_set_to(
                        "speculative_config",
                        {
                            "type": "object",
                            **_is_set_to("decoding_type", {"not": {"const": "AUTO"}}),
                        },
                    ),
                ]
            },
            "then": {
                "properties": {
                    "speculative_config": {
                        "properties": {
                            "decoding_type": {"const": "MTP"},
                            "use_mtp_vanilla": {"const": False},
                            "use_dynamic_tree": {"const": False},
                            "draft_len_schedule": {"type": "null"},
                        },
                        # The deprecated launch key supplies the draft length only when
                        # max_draft_len is absent. The checkpoint supplies the head count.
                        "if": {"required": ["max_draft_len"]},
                        "then": {"properties": {"max_draft_len": {"minimum": 1}}},
                        "else": {"properties": {"num_nextn_predict_layers": {"minimum": 1}}},
                        "not": {
                            "type": "object",
                            "allOf": [
                                _is_set_to(
                                    "acceptance_rate_window_size", {"type": "integer", "minimum": 1}
                                ),
                                _is_set_to(
                                    "acceptance_rate_threshold",
                                    {"type": "number", "exclusiveMinimum": 0},
                                ),
                            ],
                        },
                    }
                },
                "if": _is_set_to(
                    "sparse_attention_config", _is_set_to("algorithm", {"const": "minimax_m3"})
                ),
                "then": {"properties": {"speculative_config": {"type": "null"}}},
            },
        },
        {
            "if": _is_set_to("kv_cache_config", defer),
            "then": {
                "properties": {
                    "disable_overlap_scheduler": {"not": {"const": True}},
                    "pipeline_parallel_size": {"maximum": 1},
                }
            },
        },
    ]


def _cross_field_rules(definitions: dict) -> None:
    """Mirror the model validators of the KV cache, scheduler and attention-DP options.

    They hold only for values the YAML sets; defaults are taken from the models.
    """
    from tensorrt_llm.llmapi.llm_args import SchedulerConfig, WaitingQueuePolicy

    def default(model: type, name: str) -> dict:
        return {"const": model.model_fields[name].default}

    def when(condition: dict, then: dict) -> dict:
        return {"if": condition, "then": then}

    # RemoteCacheConfig.validate_remote_cache() and RemoteDonorConfig._check_ranks().
    definitions["RemoteCacheConfig"]["anyOf"] = [
        {"required": ["donor"], "properties": {"donor": {"type": "object"}}},
        {"required": ["level"], "properties": {"level": {"type": "object"}}},
    ]
    for branch in definitions["RemoteDonorConfig"]["properties"]["ranks"]["anyOf"]:
        if branch.get("type") == "array":
            branch.update(minItems=1, uniqueItems=True)
    # KvCacheConfig.validate_remote_cache_config(), validate_defer_generation_only_release(),
    # and validate_v2_host_scheduling_options().
    kv_v2 = {"properties": {"use_kv_cache_manager_v2": {"not": {"const": False}}}}
    definitions["KvCacheConfig"].setdefault("allOf", []).extend(
        [
            when(_is_set_to("remote_cache_config", {"type": "object"}), kv_v2),
            when(_is_set_to("defer_generation_only_release", {"const": True}), kv_v2),
            when(_is_set_to("disagg_gen_prealloc_tokens", {"exclusiveMinimum": 0}), kv_v2),
            when(
                _is_set_to("remote_cache_config", _is_set_to("level", {"type": "object"})),
                {
                    "properties": {
                        "disk_cache_size": {"enum": [0, None]},
                        "enable_kv_pool_rebalance": {"not": {"const": True}},
                    }
                },
            ),
            # validate_mamba_snapshot_offsets(): KDA 2FP4 replay.
            when(
                _is_set_to("mamba_state_config", _is_set_to("kda_2fp4_replay", {"const": True})),
                {
                    "properties": {
                        "use_kv_cache_manager_v2": {"not": {"const": False}},
                        "enable_kv_pool_rebalance": {"not": {"const": True}},
                    }
                },
            ),
        ]
    )
    # BlockReuseConfig.validate_drop_extended_turns_policy().
    definitions["BlockReuseConfig"].setdefault("allOf", []).append(
        when(
            _is_set_to("drop_extended_turns", {"const": True}),
            _is_set_to("policy", {"const": "per_conversation"}),
        )
    )
    # AttentionDpConfig.validate_attention_dp_config().
    home_wait = _is_set_to("kv_cache_routing_home_wait_rounds", {"type": "integer"})
    work_aware_exclusive = (
        "enable_kv_cache_aware_routing",
        "kv_cache_routing_conversation_affinity",
        "enable_kv_balanced_admission",
    )
    definitions["AttentionDpConfig"].setdefault("allOf", []).extend(
        [
            when(home_wait, _is_set_to("kv_cache_routing_conversation_affinity", {"const": True})),
            when(
                home_wait,
                {
                    "properties": {
                        "kv_cache_routing_strict_conversation_affinity": {"not": {"const": True}}
                    }
                },
            ),
            # enable_work_aware_routing excludes the other routing modes.
            when(
                _is_set_to("enable_work_aware_routing", {"const": True}),
                {"properties": {name: {"not": {"const": True}} for name in work_aware_exclusive}},
            ),
        ]
    )
    # MooncakeStoreConfig._check_host_tier_chain().
    chain = _is_set_to("host_tier_chain", {"const": True})
    definitions["MooncakeStoreConfig"].setdefault("allOf", []).extend(
        [
            when(_is_set_to("exclusive_pool", {"const": True}), chain),
        ]
    )
    # StoreHostDonorConfig._check_lends_something() and _check_numa_nodes().
    donor = definitions["StoreHostDonorConfig"]
    donor.setdefault("allOf", []).extend(
        [
            when(
                _is_set_to("late_size_per_node", {"const": "auto"}),
                _is_set_to("late_auto", {"type": "object"}),
            ),
            when(
                _is_set_to("late_auto", {"type": "object"}),
                _is_set_to("late_size_per_node", {"const": "auto"}),
            ),
        ]
    )
    for branch in donor["properties"]["numa_nodes"]["anyOf"]:
        if branch.get("type") == "array":
            branch.update(minItems=1, uniqueItems=True)
    # Integer sizes, from the _check_size() validators of both donor models;
    # string sizes are parsed at runtime.
    size_minima = {
        "StoreHostDonorConfig": {
            "startup_size_per_node": 0,
            "late_size_per_node": 0,
            "local_buffer_size": 1,
            "hbm_lend_size_per_gpu": 0,
        },
        "StoreHostDonorLateAutoConfig": {
            "host_budget_per_gpu": 1,
            "store_per_gpu": 0,
            "process_peak_per_gpu": 0,
            "head_process_peak_per_gpu": 0,
            "margin_per_gpu": 0,
            "granularity": 1,
            "job_memory_limit": 1,
        },
    }
    for model, fields in size_minima.items():
        for name, minimum in fields.items():
            for branch in definitions[model]["properties"][name]["anyOf"]:
                if branch.get("type") == "integer":
                    branch["minimum"] = minimum
    # String sizes of the lent amounts, as parse_size(strict_units=True)
    # reads them: a magnitude and a binary unit, or "auto" for the late size.
    units = "|".join(_any_case(unit) for unit in ("b", "kib", "mib", "gib", "tib"))
    size = rf"\s*[0-9]+(?:\.[0-9]+)?\s*(?:{units})?\s*"
    lent = ("startup_size_per_node", "late_size_per_node", "hbm_lend_size_per_gpu")
    for name in lent:
        alternatives = f"auto|{size}" if name == "late_size_per_node" else size
        for branch in donor["properties"][name]["anyOf"]:
            if branch.get("type") == "string":
                # Not "$", which also matches before a final newline.
                branch["pattern"] = rf"^(?:{alternatives})(?![\s\S])"
    # StoreHostDonorConfig._check_lends_something(): without an AUTO late size,
    # one lent amount is nonzero. A string is nonzero, as far as a pattern can
    # tell, when its integer part is, or its fraction is under a KiB or larger.
    large = "|".join(_any_case(unit) for unit in ("kib", "mib", "gib", "tib"))
    nonzero = {
        "anyOf": [
            {"type": "integer", "minimum": 1},
            {
                "type": "string",
                "pattern": (
                    rf"^\s*(?:0*[1-9][0-9]*(?:\.[0-9]+)?\s*(?:{units})?"
                    rf"|[0-9]+\.0*[1-9][0-9]*\s*(?:{large}))\s*$"
                ),
            },
        ]
    }
    donor["allOf"].append(
        {
            "anyOf": [
                _is_set_to("late_size_per_node", {"const": "auto"}),
                *(_is_set_to(name, nonzero) for name in lent),
            ]
        }
    )
    # StoreHostDonorLateAutoConfig._check_head_hosts().
    late_auto = definitions["StoreHostDonorLateAutoConfig"]
    for branch in late_auto["properties"]["head_hosts"]["anyOf"]:
        if branch.get("type") == "array":
            branch.update(minItems=1, items={"type": "string", "pattern": r"\S"})
    # SchedulerConfig.validate_waiting_queue_max_wait_s().
    definitions["SchedulerConfig"].setdefault("allOf", []).append(
        when(
            {
                "not": _is_set_to(
                    "waiting_queue_policy",
                    {"const": WaitingQueuePolicy.PRIORITY.value},
                )
            },
            {
                "properties": {
                    "waiting_queue_max_wait_s": default(SchedulerConfig, "waiting_queue_max_wait_s")
                }
            },
        )
    )


def _any_case(token: str) -> str:
    """A pattern matching ``token`` in any case; JSON Schema patterns take no flags."""
    return "".join(f"[{char}{char.upper()}]" if char.isalpha() else char for char in token)


def _stripped_whitespace() -> str:
    r"""A pattern class of the characters ``str.strip()`` removes.

    ``\s`` is not that set: it also matches U+FEFF, which ``strip()`` keeps,
    and misses U+001C-U+001F and U+0085, which it removes.
    """
    spaces = (char for char in map(chr, range(0x10000)) if char.isspace())
    return "[" + "".join(f"\\u{ord(char):04x}" for char in spaces) + "]"


def _moe_tactic_schema() -> dict:
    """The MoE tactics the runtime accepts, as far as patterns can tell.

    Every segment is ``*`` or a segment value in any case, around the
    whitespace the runtime strips, and not every segment is ``*``. Which values
    combine into an implementation id is left to the runtime.
    """
    from dataclasses import fields

    from tensorrt_llm._torch.moe.fused_moe.impl_identity import MoEImplId
    from tensorrt_llm._torch.moe.fused_moe.moe_resolution import MOE_IMPL_REGISTRY

    values = "|".join(_any_case(token) for token in sorted(MOE_IMPL_REGISTRY.known_tokens()))
    segment = rf"(\*|{values})"
    more = len(fields(MoEImplId)) - 1
    space = _stripped_whitespace()
    return {
        "type": "string",
        "pattern": rf"^{space}*{segment}(\.{segment}){{0,{more}}}{space}*$",
        "not": {"pattern": rf"^{space}*\*(\.\*){{0,{more}}}{space}*$"},
    }


def _required_property(name: str, schema: dict) -> dict:
    return {"type": "object", **_is_set_to(name, schema)}


def _dynamic_eplb_prefill_schema(inline_dynamic: dict) -> dict:
    """Describe the constraints on the inline per-layer dynamic EPLB form."""
    from tensorrt_llm._torch.moe.fused_moe.per_layer_dynamic_eplb.registry import (
        PER_LAYER_DYNAMIC_PLANNERS,
    )
    from tensorrt_llm.llmapi.llm_args import (
        _PER_LAYER_DYNAMIC_EPLB_PREFILL_CAPTURE_TOKENS,
        PrefillCudaGraphBackend,
    )

    # Neither field is required: the CLI, or the enclosing mapping of a disaggregated server
    # block, can supply it, and the merged runtime configuration rejects a missing one.
    capture_fields = {
        "prefill_capture_num_tokens": {"const": [_PER_LAYER_DYNAMIC_EPLB_PREFILL_CAPTURE_TOKENS]},
        "enable_attention_dp": {"const": True},
    }
    # Mirror TorchLlmArgs.validate_per_layer_dynamic_eplb_cuda_graph(): only a planner whose
    # layers join the parent MoE graph needs them; the runner captures the others' layer calls.
    own_capture = _required_property(
        "moe_config",
        _required_property(
            "load_balancer",
            _required_property(
                "planner",
                {
                    "enum": [
                        name
                        for name, spec in PER_LAYER_DYNAMIC_PLANNERS.items()
                        if not spec.uses_parent_moe_graph
                    ]
                },
            ),
        ),
    )

    return {
        "if": _required_property("moe_config", _required_property("load_balancer", inline_dynamic)),
        "then": {
            "properties": {
                "prefill_cuda_graph_backend": {
                    "enum": [PrefillCudaGraphBackend.DISABLED, PrefillCudaGraphBackend.BREAKABLE],
                },
                "torch_compile_config": {
                    "not": _required_property("enable_piecewise_cuda_graph", {"const": True}),
                },
            },
            "if": {
                **_required_property(
                    "prefill_cuda_graph_backend", {"const": PrefillCudaGraphBackend.BREAKABLE}
                ),
                "not": own_capture,
            },
            "then": {"properties": capture_fields},
        },
    }


def generate_serve_schema() -> dict:
    """Describe the YAML fragment merged with ordinary serving CLI arguments."""
    schema = _serve_schema()
    schema["properties"].update(
        offload_generation_frontend_disagg_config=_nullable(
            {
                "type": "string",
                "minLength": 1,
                "description": (
                    "Path to the shared disaggregated config YAML enabling "
                    "offload_generation_frontend for a standalone generation worker."
                ),
            }
        ),
        offload_generation_frontend_instance_idx=_nullable(
            {
                "type": "integer",
                "minimum": 0,
                "description": (
                    "Optional 0-based generation_servers index matching this standalone "
                    "generation worker when offload_generation_frontend_disagg_config is set."
                ),
            }
        ),
    )
    schema.setdefault("allOf", []).append(
        {
            "if": _is_set_to("offload_generation_frontend_instance_idx", {"type": "integer"}),
            "then": {
                "properties": {
                    "offload_generation_frontend_disagg_config": {
                        "type": "string",
                        "minLength": 1,
                    }
                },
                "required": ["offload_generation_frontend_disagg_config"],
            },
        }
    )
    _cross_field_rules(schema["$defs"])
    return schema


def _serve_schema() -> dict:
    """The serve schema without ``_cross_field_rules``, so that later merges see unmodified definitions."""
    from tensorrt_llm.llmapi.disagg_utils import DisaggClusterConfig, InternalRequestAuthKey
    from tensorrt_llm.llmapi.llm_args import (
        _HALO_Q_MAX_AUXILIARY_SMS,
        _HALO_R_DEFAULT_AUXILIARY_SMS,
        _HALO_R_DEFAULT_HELPER_SLOT_MODE,
        _HALO_R_MIN_AUXILIARY_SMS,
        _NVFP4_COLD_PAGE_OPTIONS,
        _TURBOQUANT_COLD_PAGE_OPTIONS,
        SERVE_CONFIG_ALIASES,
        MoeAdaptiveLoadBalancerConfig,
        MoeLoadBalancerConfig,
        MoePerLayerDynamicLoadBalancerConfig,
        TorchLlmArgs,
    )

    # Annotated fields are derived; config changes still require snapshot regeneration and CPU tests.
    schema = _schema_for(TorchLlmArgs)
    # MODEL is supplied on the command line; nested required fields still apply.
    schema["required"] = [name for name in schema.get("required", []) if name != "model"]
    properties = schema["properties"]
    for alias, name in SERVE_CONFIG_ALIASES.items():
        properties[alias] = copy.deepcopy(properties[name])
    # Keep server-only fields aligned with serve.py.
    properties.update(
        allow_request_chat_template={"type": "boolean", "default": False},
        internal_request_auth_key=_schema_for(InternalRequestAuthKey),
        disagg_cluster=_nullable(_schema_for(DisaggClusterConfig, schema)),
    )
    # Serving treats null as unset before constructing the non-optional telemetry model.
    properties["telemetry_config"] = _nullable(properties["telemetry_config"])
    # Keep accepted forms aligned with TorchLlmArgs.validate_load_balancer(): a mapping
    # without mode is standard EPLB, so only the other forms require it.
    standard, per_layer_dynamic, adaptive = (
        {"$ref": f"#/$defs/{model.__name__}"}
        for model in (
            MoeLoadBalancerConfig,
            MoePerLayerDynamicLoadBalancerConfig,
            MoeAdaptiveLoadBalancerConfig,
        )
    )
    inline_dynamic = {**per_layer_dynamic, "required": ["mode"]}
    schema["$defs"]["MoeConfig"]["properties"]["load_balancer"]["anyOf"] = [
        standard,
        inline_dynamic,
        {**adaptive, "required": ["mode"]},
        {"type": ["string", "null"]},
    ]
    # Mirror MoeConfig._check_adaptive_backend(): an inline adaptive balancer needs the backend that
    # supports it, or AUTO (which selects it); a tactic is left to the runtime.
    inline_adaptive = _required_property("mode", {"const": "adaptive"})
    schema["$defs"]["MoeConfig"].update(
        {
            "if": _required_property("load_balancer", inline_adaptive),
            "then": {"properties": {"backend": {"enum": ["AUTO", "MEGAMOE_CUTEDSL"]}}},
        }
    )
    # Mirror MoeWarmupPlacementConfig._validate_cost_min_batch_size(), including the default LPT planner.
    schema["$defs"]["MoeWarmupPlacementConfig"].update(
        {
            "if": _is_set_to("cost_min_batch_size_per_rank", {"type": "integer"}),
            "then": _is_set_to("planner", {"const": "cost"}),
        }
    )
    # Mirror MoePerLayerDynamicLoadBalancerConfig.validate_planner_auxiliary_sms(), including
    # the defaults that an unset auxiliary_sms and helper_slot_mode resolve to with halo_r.
    schema["$defs"][MoePerLayerDynamicLoadBalancerConfig.__name__].update(
        {
            "if": {"properties": {"planner": {"const": "halo_r"}}, "required": ["planner"]},
            "then": {
                "properties": {
                    "auxiliary_sms": {
                        "default": _HALO_R_DEFAULT_AUXILIARY_SMS,
                        "minimum": _HALO_R_MIN_AUXILIARY_SMS,
                    },
                    "helper_slot_mode": {"default": _HALO_R_DEFAULT_HELPER_SLOT_MODE},
                }
            },
            "else": {"properties": {"auxiliary_sms": {"maximum": _HALO_Q_MAX_AUXILIARY_SMS}}},
        }
    )
    # The model validator allows at most one non-null preemption bound.
    schema["$defs"]["GenPreemptionConfig"]["anyOf"] = [
        {"properties": {name: {"type": "null"}}} for name in ("tpot_budget", "target_output_tps")
    ]
    # Mirror DwdpConfig._validate_modes(): without expert DWDP, dense DWDP is on and the expert
    # fields keep their defaults; contention_opt, which selects batched copies, rules out another
    # copy_mode; and gather_kernel needs copy_mode gather.
    dwdp = schema["$defs"]["DwdpConfig"]
    expert_fields = (
        "dwdp_size",
        "num_groups",
        "num_experts_per_worker",
        "num_prefetch_experts",
        "contention_opt",
        "num_prefetch_slots",
    )
    dwdp["allOf"] = [
        {
            "if": {
                "properties": {"enable_experts": {"const": False}},
                "required": ["enable_experts"],
            },
            "then": {
                "properties": {
                    "enable_dense": {"const": True},
                    **{
                        name: {"const": dwdp["properties"][name]["default"]}
                        for name in expert_fields
                    },
                },
                "required": ["enable_dense"],
            },
        },
        {
            "if": {
                "properties": {"contention_opt": {"const": True}},
                "required": ["contention_opt"],
            },
            "then": {"properties": {"copy_mode": {"enum": ["batched", None]}}},
        },
        {
            "if": {
                "properties": {"gather_kernel": {"enum": ["register", "tma"]}},
                "required": ["gather_kernel"],
            },
            "then": {
                "properties": {"copy_mode": {"const": "gather"}},
                "required": ["copy_mode"],
            },
        },
    ]
    # Mirror DwdpConfig._validate_expert_partition(): both fields 0 (or absent), or both positive.
    pair = ("num_experts_per_worker", "num_prefetch_experts")
    dwdp["anyOf"] = [
        {"properties": {name: {"const": 0} for name in pair}},
        {"properties": {name: {"minimum": 1} for name in pair}, "required": list(pair)},
    ]
    # Mirror the M3 offload validator, including defaults when fields are omitted.
    m3 = schema["$defs"]["MiniMaxM3SparseAttentionConfig"]
    sizing = schema["$defs"]["SparseKvCacheOffloadConfig"]["properties"]
    m3["allOf"] = [
        {
            "if": {
                "properties": {"enable_kv_cache_offload": {"const": True}},
                "required": ["enable_kv_cache_offload"],
            },
            "then": {
                "properties": {
                    "implementation": {"const": "msa"},
                    "kv_cache_offload_config": {"properties": {"gpu_cache_factor": {"minimum": 1}}},
                    "sparse_disable_index_value": {"const": True},
                    "sparse_block_size": {"const": 128},
                    "sparse_topk_blocks": {"const": 16},
                },
                "required": ["implementation"],
            },
        }
    ]
    # Offload sizing requires enablement on every backend that exposes the pair.
    inactive_sizing = {name: {"const": field["default"]} for name, field in sizing.items()}
    inactive_sizing["gpu_cache_factor"] = {"enum": [None, 2.0]}
    for config in schema["$defs"].values():
        config_properties = config.get("properties", {})
        if {"enable_kv_cache_offload", "kv_cache_offload_config"} <= config_properties.keys():
            config.setdefault("allOf", []).append(
                {
                    "if": {
                        "properties": {"enable_kv_cache_offload": {"const": True}},
                        "required": ["enable_kv_cache_offload"],
                    },
                    "else": {
                        "properties": {
                            "kv_cache_offload_config": {
                                "properties": inactive_sizing,
                            },
                        },
                    },
                }
            )
    # Mirror the MoE tactic validators of MoeConfig and of every decoding
    # config as far as a schema can, and that a tactic excludes any backend
    # but AUTO (or unset, where that is allowed).
    schema["$defs"]["MoeTactic"] = _moe_tactic_schema()

    def mirror_moe_tactic_validators(
        config_schema: dict, backend: str, tactic: str, admitted_backend: dict
    ) -> None:
        branches = config_schema["properties"][tactic]["anyOf"]
        branches[:] = [
            {"$ref": "#/$defs/MoeTactic"} if branch.get("type") == "string" else branch
            for branch in branches
        ]
        config_schema["not"] = {
            "required": [backend, tactic],
            "properties": {backend: {"not": admitted_backend}, tactic: {"type": "string"}},
        }

    mirror_moe_tactic_validators(
        schema["$defs"]["MoeConfig"], "backend", "tactic", {"const": "AUTO"}
    )
    for definition in schema["$defs"].values():
        if "moe_tactic" in definition.get("properties", {}):
            mirror_moe_tactic_validators(
                definition, "moe_backend", "moe_tactic", {"enum": ["AUTO", None]}
            )
    # MultimodalConfig normalizes encoder backend names before Literal validation.
    encoder_backend = schema["$defs"]["MultimodalConfig"]["properties"][
        "encoder_attention_backend"
    ]["anyOf"][0]["additionalProperties"]
    alternatives = [
        "".join(f"[{char}{char.lower()}]" for char in name) for name in encoder_backend.pop("enum")
    ]
    encoder_backend["pattern"] = "^(?:" + "|".join(alternatives) + r")$(?![\s\S])"
    schema["$defs"][_DYNAMIC_EPLB_PREFILL_SCHEMA] = _dynamic_eplb_prefill_schema(inline_dynamic)

    # Mirror ColdPageQuantizationCompressionConfig._validate_format_options(): the options of the
    # format not selected stay unset (quant defaults to nvfp4).
    def unset(names: frozenset[str]) -> dict:
        return {"not": {"anyOf": [{"required": [name]} for name in sorted(names)]}}

    schema["$defs"]["ColdPageQuantizationCompressionConfig"].update(
        {
            "if": {"properties": {"quant": {"const": "turboquant"}}, "required": ["quant"]},
            "then": unset(_NVFP4_COLD_PAGE_OPTIONS),
            "else": unset(_TURBOQUANT_COLD_PAGE_OPTIONS),
        }
    )
    # These object/Any annotations are Python API hooks, not arbitrary YAML mappings.
    # Update these restrictions when hooks are added or gain YAML construction support.
    for name in ("batched_logits_processor", "checkpoint_loader", "_mpi_session"):
        properties[name] = {
            "type": "null",
            "description": "Live objects require the Python LLM API.",
        }
    schema["allOf"] = [*_launch_rules(), {"$ref": f"#/$defs/{_DYNAMIC_EPLB_PREFILL_SCHEMA}"}]
    schema["$defs"]["RayPlacementConfig"]["properties"]["placement_groups"] = {"type": "null"}
    user_draft = schema["$defs"]["UserProvidedDecodingConfig"]["properties"]
    user_draft["drafter"] = {"not": {}, "description": "A Drafter requires the Python LLM API."}
    user_draft["resource_manager"] = {"type": "null"}
    # Update this mapping exception when the YAML loader changes legacy DecodingConfig support.
    properties["decoding_config"] = {"type": ["object", "null"]}
    return schema


def _whole_any_case(*tokens: str) -> str:
    """A pattern matching a whole string equal to one of `tokens` in any case."""
    return "^(?:" + "|".join(_any_case(token) for token in tokens) + r")$(?![\s\S])"


def _builtin_router() -> dict:
    """The router is a built-in one, which owns no plugin arguments.

    Its type, if set, is a built-in type in any case, around the whitespace extract_router_config() strips.
    """
    from tensorrt_llm.llmapi.disagg_utils import BUILTIN_ROUTER_TYPES

    space = _stripped_whitespace()
    names = "|".join(_any_case(name) for name in sorted(BUILTIN_ROUTER_TYPES))
    return {
        "properties": {
            "type": {"type": "string", "pattern": rf"^{space}*(?:{names}){space}*$(?![\s\S])"}
        }
    }


def _shortest_previous_turn() -> dict:
    """The queue_order value shortest_previous_turn, which extract_disagg_cfg() matches in any case."""
    from tensorrt_llm.serve.seat_pool import ORDER_SHORTEST_PREVIOUS_TURN

    return {"type": "string", "pattern": _whole_any_case(ORDER_SHORTEST_PREVIOUS_TURN)}


def _router_schema(router_type: dict) -> dict:
    """Validate pooled dispatch and conversation options in a disaggregated server's router.

    Mirrors extract_disagg_cfg() (max_queue_wait_s needs max_requests_per_server; for a built-in
    router, queue_order is one of the SeatPool queue orders in any case, and shortest_previous_turn
    needs max_requests_per_server and max_queue_wait_s), create_router() (pooling needs the load_balancing type, matched
    case-insensitively), PooledLoadBalancingRouter (no use_tokens) and SeatPool (seats an integer >= 1,
    wait > 0). A null value is unset, as at runtime.
    """
    from tensorrt_llm.serve.seat_pool import QUEUE_ORDERS

    pooled_type = _any_case("load_balancing")
    conversation_type = _any_case("conversation")
    falsy = [False, None, 0, "", [], {}]
    return {
        "type": "object",
        "properties": {
            "type": router_type,
            "args": False,
            "active_kv_ttl_s": {
                "type": "number",
                "minimum": 0,
                "default": 0,
                "description": "Conversation KV residency lifetime in seconds. Zero disables tracking.",
            },
            "active_kv_inflight_weight": {
                "type": "number",
                "minimum": 0,
                "default": 0.5,
                "description": "Weight of normalized in-flight requests in the active KV score.",
            },
            "max_requests_per_server": {
                "type": ["integer", "null"],
                "minimum": 1,
                "description": "Pooled generation dispatch: requests each generation server runs at once "
                "(load_balancing generation router only).",
            },
            "max_queue_wait_s": {
                "type": ["number", "null"],
                "exclusiveMinimum": 0,
                "description": "Pooled generation dispatch: seconds after which a waiting request goes "
                "first (needs max_requests_per_server).",
            },
            "queue_order": {
                "description": "Pooled generation dispatch (built-in routers): the order waiting requests get a "
                "seat in, in any case. 'priority' (the default): highest request priority first. "
                "'shortest_previous_turn': shortest seat time of the conversation's previous request "
                "first, a request without one at its arrival position (needs max_requests_per_server "
                "and max_queue_wait_s).",
            },
        },
        "additionalProperties": True,
        "allOf": [
            {
                "if": {
                    "anyOf": [
                        {"required": ["active_kv_ttl_s"]},
                        {"required": ["active_kv_inflight_weight"]},
                    ]
                },
                "then": _is_set_to("type", {"type": "string", "pattern": f"^{conversation_type}$"}),
            },
            {
                "if": _is_set_to("max_queue_wait_s", {"type": "number"}),
                "then": _is_set_to("max_requests_per_server", {"type": "integer"}),
            },
            {
                "if": _builtin_router(),
                "then": {
                    "properties": {
                        "queue_order": {
                            "type": ["string", "null"],
                            "pattern": _whole_any_case(*QUEUE_ORDERS),
                        }
                    },
                    "if": _is_set_to("queue_order", _shortest_previous_turn()),
                    "then": {
                        "allOf": [
                            _is_set_to("max_requests_per_server", {"type": "integer"}),
                            _is_set_to("max_queue_wait_s", {"type": "number"}),
                        ]
                    },
                },
            },
            {
                "if": _is_set_to("max_requests_per_server", {"type": "integer"}),
                "then": {
                    "properties": {
                        "type": {"type": "string", "pattern": f"^{pooled_type}$"},
                        "use_tokens": {"enum": falsy},
                    },
                    "required": ["type"],
                },
            },
        ],
    }


def generate_disagg_schema() -> dict:
    """Describe orchestrator options and the inherited per-role worker options."""
    from tensorrt_llm.disaggregated_params import DISAGG_NODE_ID_BITS
    from tensorrt_llm.llmapi.disagg_utils import (
        ConditionalDisaggConfig,
        OtlpConfig,
        RouterConfig,
        extract_ctx_gen_cfgs,
        extract_disagg_cfg,
    )
    from tensorrt_llm.llmapi.llm_args import SERVE_CLI_CONFIG_FIELDS, TorchLlmArgs

    schema = _serve_schema()
    properties = schema["properties"]
    for config_name, aliases in SERVE_CLI_CONFIG_FIELDS.items():
        config = _schema_for(TorchLlmArgs.model_fields[config_name].annotation, schema)
        for name, field in aliases.items():
            properties[name] = copy.deepcopy(config["properties"][field])
    worker = _schema_for(extract_ctx_gen_cfgs, schema)
    # Only type is required and supplied internally; revisit if worker inputs gain required fields.
    worker["properties"].pop("type")
    worker.pop("required", None)
    worker["properties"] = properties | worker["properties"]
    # YAML flattens router-specific args alongside the shared type field. Unknown args stay accepted;
    # the pooled generation dispatch keys are typed.
    worker["properties"]["router"] = _router_schema(
        _schema_for(RouterConfig, schema)["properties"]["type"]
    )
    worker["additionalProperties"] = False
    worker["allOf"] = [*_launch_rules(), {"$ref": f"#/$defs/{_DYNAMIC_EPLB_PREFILL_SCHEMA}"}]
    schema["$defs"]["DisaggServerBlock"] = worker

    orchestrator = _schema_for(extract_disagg_cfg, schema)["properties"]
    # Update these refinements when extract_disagg_cfg() changes its untyped mapping inputs.
    for name in ("context_servers", "generation_servers"):
        orchestrator[name] = _nullable({"$ref": "#/$defs/DisaggServerBlock"})
    # PooledLoadBalancingRouter refuses the context role.
    orchestrator["context_servers"]["anyOf"][0] = {
        "allOf": [
            {"$ref": "#/$defs/DisaggServerBlock"},
            {
                "properties": {
                    "router": {"properties": {"max_requests_per_server": {"type": "null"}}}
                }
            },
        ]
    }
    orchestrator["conditional_disagg_config"] = _nullable(
        _schema_for(ConditionalDisaggConfig, schema)
    )
    orchestrator["otlp_config"] = _nullable(_schema_for(OtlpConfig, schema))
    orchestrator["disagg_cluster"] = properties["disagg_cluster"]
    orchestrator["internal_request_auth_key"] = properties["internal_request_auth_key"]
    # Mirror extract_disagg_cfg()'s node_id validation; the bit limit is shared.
    orchestrator["node_id"] = {
        "type": ["integer", "null"],
        "minimum": 0,
        "maximum": (1 << DISAGG_NODE_ID_BITS) - 1,
    }
    orchestrator["offload_generation_frontend"] = {
        "type": "boolean",
        "default": False,
        "description": (
            "Relocate generation HTTP frontends and PostprocWorkers onto the disaggregated "
            "coordinator node and enable per-ADP direct response push when eligible."
        ),
    }
    orchestrator["offload_generation_frontend_bind_interface"] = _nullable(
        {
            "type": "string",
            "minLength": 1,
            "description": (
                "Optional network interface name (e.g. 'eth0' or 'ib0') used to resolve the "
                "non-wildcard IPv4 bind address for cross-node offload TCP endpoints."
            ),
        }
    )
    orchestrator["offload_generation_frontend_port"] = {
        "type": "integer",
        "minimum": 1,
        "maximum": 65535,
        "default": 18677,
        "description": (
            "Coordinator loopback (127.0.0.1) port hosting the offloaded generation HTTP frontends."
        ),
    }
    properties.update(orchestrator)
    # Mirror extract_disagg_cfg(): output-length prediction needs the context-first schedule.
    schema.setdefault("allOf", []).append(
        {
            "if": _is_set_to("output_length_prediction", {"type": "object"}),
            "then": {"properties": {"schedule_style": {"not": {"const": "generation_first"}}}},
        }
    )
    # Mirror extract_disagg_cfg(): the shortest-previous-turn seat order ignores the predicted priority.
    schema["allOf"].append(
        {
            "if": _is_set_to("output_length_prediction", {"type": "object"}),
            "then": {
                "properties": {
                    "generation_servers": {
                        "properties": {
                            "router": {
                                "if": _builtin_router(),
                                "then": {
                                    "properties": {
                                        "queue_order": {"not": _shortest_previous_turn()}
                                    }
                                },
                            }
                        }
                    }
                }
            },
        }
    )
    non_empty_str = {"type": "string", "minLength": 1}
    # GEN inherits these options from the top level.
    offload_gen_constraints = {
        "orchestrator_type": {"not": {"enum": ["ray", "rpc"]}},
        "serve_frontend_affinity_port_stride": {"type": "null"},
    }
    schema["allOf"].append(
        {
            "if": _is_set_to("offload_generation_frontend", {"const": True}),
            "then": {
                "properties": {
                    **offload_gen_constraints,
                    "disagg_coordinator_url": {"type": "null"},
                    "disagg_cluster": {"type": "null"},
                    "generation_servers": {
                        "type": "object",
                        "properties": {
                            "urls": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": 1,
                            },
                            **offload_gen_constraints,
                            "num_serve_frontends": {"type": "integer", "minimum": 2},
                            "num_postprocess_workers": {"type": "integer", "minimum": 1},
                        },
                        "required": ["urls"],
                    },
                },
                "required": ["generation_servers"],
                "allOf": [
                    {
                        "anyOf": [
                            {
                                "properties": {"internal_request_auth_key": non_empty_str},
                                "required": ["internal_request_auth_key"],
                            },
                            {
                                "properties": {
                                    "context_servers": {
                                        "type": "object",
                                        "properties": {"internal_request_auth_key": non_empty_str},
                                        "required": ["internal_request_auth_key"],
                                    }
                                },
                                "required": ["context_servers"],
                            },
                            {
                                "properties": {
                                    "generation_servers": {
                                        "type": "object",
                                        "properties": {"internal_request_auth_key": non_empty_str},
                                        "required": ["internal_request_auth_key"],
                                    }
                                },
                                "required": ["generation_servers"],
                            },
                        ]
                    },
                    {
                        "anyOf": [
                            {
                                "properties": {
                                    "num_serve_frontends": {"type": "integer", "minimum": 2}
                                },
                                "required": ["num_serve_frontends"],
                            },
                            {
                                "properties": {
                                    "generation_servers": {
                                        "type": "object",
                                        "properties": {
                                            "num_serve_frontends": {
                                                "type": "integer",
                                                "minimum": 2,
                                            }
                                        },
                                        "required": ["num_serve_frontends"],
                                    }
                                },
                                "required": ["generation_servers"],
                            },
                        ]
                    },
                    {
                        "anyOf": [
                            {
                                "properties": {
                                    "num_postprocess_workers": {"type": "integer", "minimum": 1}
                                },
                                "required": ["num_postprocess_workers"],
                            },
                            {
                                "properties": {
                                    "generation_servers": {
                                        "type": "object",
                                        "properties": {
                                            "num_postprocess_workers": {
                                                "type": "integer",
                                                "minimum": 1,
                                            }
                                        },
                                        "required": ["num_postprocess_workers"],
                                    }
                                },
                                "required": ["generation_servers"],
                            },
                        ]
                    },
                ],
            },
        }
    )
    _cross_field_rules(schema["$defs"])
    return schema


def generate_visual_gen_schema() -> dict:
    """Describe the separate VisualGen engine-args YAML file."""
    from tensorrt_llm.visual_gen.args import QuantAttentionConfig, VisualGenArgs

    schema = _schema_for(VisualGenArgs)
    # Validation reads `algorithm` before choosing a branch of quant_attention_config: a mapping
    # that names it is the config of that algorithm, one without it a QuantAttentionConfig.
    # Require it on the other branches; the definitions keep their Python defaults.
    quant_attention = schema["$defs"]["AttentionConfig"]["properties"]["quant_attention_config"]
    for branch in quant_attention["anyOf"][0]["oneOf"]:
        if branch["$ref"].rsplit("/", 1)[-1] != QuantAttentionConfig.__name__:
            branch["required"] = ["algorithm"]
    # ModelOpt dictionaries remain extensible, but their diffusion step selector
    # has the same constraint as the typed LinearQuantConfig branch.
    quant_config = schema["properties"]["quant_config"]
    for branch in quant_config.get("anyOf", []):
        if branch.get("type") == "object" and branch.get("additionalProperties") is True:
            branch.setdefault("properties", {})["ignore_steps"] = {
                "type": "array",
                "items": {"type": "integer", "minimum": 0},
            }
    nonempty_steps = {
        "type": "object",
        "required": ["ignore_steps"],
        "properties": {"ignore_steps": {"type": "array", "minItems": 1}},
    }
    linear_steps = {
        "required": ["quant_config"],
        "properties": {"quant_config": nonempty_steps},
    }
    attention_steps = {
        "required": ["attention_config"],
        "properties": {
            "attention_config": {
                "required": ["quant_attention_config"],
                "properties": {"quant_attention_config": nonempty_steps},
            }
        },
    }
    # Keep cross-field constraints aligned with the runtime model validator.
    schema.setdefault("allOf", []).append(
        {
            "if": {"anyOf": [linear_steps, attention_steps]},
            "then": {
                "properties": {
                    "cache_config": {"type": "null"},
                    "quant_config": {
                        "properties": {
                            "ignore": {"type": ["array", "null"], "maxItems": 0},
                            "exclude_modules": {"type": ["array", "null"], "maxItems": 0},
                        },
                    },
                    "attention_config": {
                        "properties": {
                            "quant_attention_config": {
                                "properties": {"ignore": {"type": "array", "maxItems": 0}}
                            }
                        }
                    },
                }
            },
        }
    )
    schema["allOf"].append(
        {
            "if": linear_steps,
            "then": {
                "properties": {
                    "runtime_lora_config": {"type": "null"},
                    "quant_config": {
                        "required": ["quant_algo"],
                        "properties": {"quant_algo": {"type": "string", "minLength": 1}},
                        "allOf": [
                            {
                                "if": {"properties": {"config_groups": {"maxProperties": 0}}},
                                "then": {"properties": {"dynamic": {"const": True}}},
                                "else": {
                                    "properties": {
                                        "config_groups": {
                                            "additionalProperties": {
                                                "type": "object",
                                                "required": ["weights"],
                                                "properties": {
                                                    "weights": {
                                                        "type": "object",
                                                        "required": ["dynamic"],
                                                        "properties": {"dynamic": {"const": True}},
                                                    }
                                                },
                                            }
                                        }
                                    }
                                },
                            }
                        ],
                    },
                }
            },
        }
    )
    # Mirror ParallelConfig's Ulysses mode validation for YAML editor feedback.
    schema["$defs"]["ParallelConfig"].setdefault("allOf", []).extend(
        [
            {
                "if": _is_set_to("ulysses_head_plan", {"type": "string"}),
                "then": {
                    "required": ["ulysses_size"],
                    "properties": {
                        "ulysses_size": {"minimum": 2},
                        "async_ulysses": {"const": False},
                    },
                },
            },
            {
                "if": _is_set_to("async_ulysses", {"const": True}),
                "then": {
                    "required": ["ulysses_size"],
                    "properties": {
                        "ulysses_size": {"minimum": 2},
                        "ulysses_head_plan": {"type": "null"},
                        "ring_size": {"const": 1},
                    },
                },
            },
        ]
    )
    return schema


def _source_version() -> str:
    version_file = Path(__file__).resolve().parents[1] / "tensorrt_llm/version.py"
    version = runpy.run_path(str(version_file)).get("__version__")
    if not isinstance(version, str) or not version:
        raise ValueError(f"Missing __version__ string in {version_file}")
    return version


def _set_schema_version_metadata(schema: dict, filename: str, command: str, version: str) -> None:
    schema["$id"] = f"{_DOCS_URL}/{version}/_static/schemas/{filename}"
    schema["title"] = f"TensorRT-LLM {version} {command}"


def _set_schema_metadata(schema: dict, filename: str, command: str, version: str) -> None:
    schema.update(
        {
            "$comment": "SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
            "All rights reserved. SPDX-License-Identifier: Apache-2.0. "
            "Generated by scripts/generate_trtllm_serve_schemas.py; do not edit by hand.",
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "description": "Static YAML checks only; runtime validation remains authoritative.",
        }
    )
    _set_schema_version_metadata(schema, filename, command, version)


def _raise_stale(stale: list[str], *, sync_version: bool = False) -> None:
    if stale:
        command = "python3 scripts/generate_trtllm_serve_schemas.py"
        if sync_version:
            command += " --sync-version"
        raise ValueError(
            f"Missing or stale configuration schemas: {', '.join(stale)}. "
            f"Run {command} and commit the updated JSON."
        )


def write_schemas(output_dir: Path, *, check: bool = False) -> list[Path]:
    """Write or check self-contained schemas for the source package version."""
    version = _source_version()

    schemas = {
        SERVE_SCHEMA: generate_serve_schema(),
        DISAGG_SCHEMA: generate_disagg_schema(),
        VISUAL_GEN_SCHEMA: generate_visual_gen_schema(),
    }
    if not check:
        output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    stale = []
    for filename, command in _SCHEMA_COMMANDS.items():
        schema = schemas[filename]
        _set_schema_metadata(schema, filename, command, version)
        path = output_dir / filename
        content = json.dumps(schema, indent=2, sort_keys=True) + "\n"
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                stale.append(filename)
        else:
            path.write_text(content, encoding="utf-8")
        paths.append(path)
    _raise_stale(stale)
    return paths


def sync_schema_version_metadata(output_dir: Path, *, check: bool = False) -> list[Path]:
    """Update version-derived metadata without importing TensorRT-LLM or Pydantic."""
    version = _source_version()
    paths = []
    updates = {}
    missing = []
    for filename, command in _SCHEMA_COMMANDS.items():
        path = output_dir / filename
        paths.append(path)
        if not path.is_file():
            missing.append(filename)
            continue
        schema = json.loads(path.read_text(encoding="utf-8"))
        original_metadata = (schema.get("$id"), schema.get("title"))
        _set_schema_version_metadata(schema, filename, command, version)
        if original_metadata != (schema["$id"], schema["title"]):
            updates[path] = json.dumps(schema, indent=2, sort_keys=True) + "\n"
    if missing:
        raise ValueError(
            f"Cannot sync version metadata for missing schemas: {', '.join(missing)}. "
            "Run python3 scripts/generate_trtllm_serve_schemas.py with a matching build first."
        )
    if check:
        _raise_stale([path.name for path in updates], sync_version=True)
    else:
        for path, content in updates.items():
            path.write_text(content, encoding="utf-8")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "tensorrt_llm/schemas",
        help="Destination directory (defaults to the checked-in schemas).",
    )
    parser.add_argument(
        "--check", action="store_true", help="Fail on missing or stale schemas without writing."
    )
    parser.add_argument(
        "--sync-version",
        action="store_true",
        help="Update only version-derived metadata without importing project dependencies.",
    )
    args = parser.parse_args()
    writer = sync_schema_version_metadata if args.sync_version else write_schemas
    for path in writer(args.output_dir, check=args.check):
        print(path)


if __name__ == "__main__":
    main()
