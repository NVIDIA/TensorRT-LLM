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

from typing import Any

from transformers.configuration_utils import PretrainedConfig


def get_ergo_rope_theta(config: PretrainedConfig) -> float:
    """Read the sliding-layer base from the release or native Transformers config."""
    theta = getattr(config, "rope_theta", None)
    rope = getattr(config, "rope_parameters", None)
    if theta is None and isinstance(rope, dict):
        sliding = rope.get("sliding_attention") or rope
        if isinstance(sliding, dict):
            theta = sliding.get("rope_theta")
    return float(theta) if theta is not None else 0.0


def normalize_ergo_rope(fields: dict, config: PretrainedConfig | None = None) -> dict:
    """Resolve all explicit theta values before either RoPE alias can overwrite the other."""
    fields = dict(fields)
    if not fields.keys() & {"rope_theta", "rope_parameters", "rope_scaling"}:
        return fields
    theta = fields.get("rope_theta")
    rope = dict(getattr(config, "rope_parameters", None) or {})
    for name in ("rope_parameters", "rope_scaling"):
        params = fields.pop(name, None)
        if params is None:
            continue
        if not isinstance(params, dict):
            raise ValueError(f"Expected {name} to be a dictionary")
        for source in (params, params.get("sliding_attention")):
            if not isinstance(source, dict):
                continue
            value = source.get("rope_theta")
            if value is not None:
                if theta is not None and theta != value:
                    raise ValueError(f"Conflicting Ergo rope_theta values: {theta} and {value}")
                theta = value
        sliding = rope.get("sliding_attention")
        rope.update(params)
        if isinstance(sliding, dict) and isinstance(params.get("sliding_attention"), dict):
            rope["sliding_attention"] = {**sliding, **params["sliding_attention"]}

    if theta is not None:
        fields["rope_theta"] = theta
        sliding = rope.get("sliding_attention")
        if isinstance(sliding, dict):
            rope["sliding_attention"] = dict(sliding, rope_theta=theta)
        if "rope_theta" in rope:
            rope["rope_theta"] = theta
    if rope:
        fields["rope_parameters"] = rope
    return fields


class ErgoConfig(PretrainedConfig):
    """Amazon Ergo (`ErgoForCausalLM`, `model_type: ergo`).

    The decoder reads `local_attention_window`. The KV cache reads `sliding_window`.
    The two values track each other unless the checkpoint specifies distinct windows.
    """

    model_type = "ergo"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, **kwargs: Any) -> None:
        local = kwargs.pop("local_attention_window", None)
        if local is not None and kwargs.get("sliding_window") is None:
            kwargs["sliding_window"] = local
        super().__init__(**normalize_ergo_rope(kwargs))
        if local is not None and local != self.sliding_window:
            self.__dict__["local_attention_window"] = local
        every = getattr(self, "global_attention_every_n_layers", None)
        window = getattr(self, "local_attention_window", None)
        num_layers = getattr(self, "num_hidden_layers", None)
        if (
            every
            and window is not None
            and num_layers
            and getattr(self, "layer_types", None) is None
        ):
            self.layer_types = [
                "full_attention" if (i + 1) % every == 0 else "sliding_attention"
                for i in range(num_layers)
            ]

    @property
    def local_attention_window(self) -> int:
        return self.__dict__.get("local_attention_window", self.sliding_window)

    @local_attention_window.setter
    def local_attention_window(self, value: int) -> None:
        if "local_attention_window" in self.__dict__:
            self.__dict__["local_attention_window"] = value
        else:
            self.sliding_window = value
