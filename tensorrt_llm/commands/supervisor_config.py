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
"""Operator configuration for a fleet of colocated worker profiles."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator
from typing_extensions import Self

from tensorrt_llm.llmapi.utils import StrictBaseModel

_Name = Annotated[str, Field(min_length=1, pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")]
_Count = Annotated[int, Field(gt=0, strict=True)]


class FleetProfile(StrictBaseModel):
    """A set of independent replicas activated together on a group's allocation."""

    name: _Name = Field(description="Profile name within this group.")
    role: Literal["context", "generation"] = Field(description="Disaggregated serving role.")
    replicas: _Count = Field(description="Number of independent worker jobs in this profile.")
    config: Path = Field(description="Ordinary trtllm-serve YAML, relative to the fleet file.")

    def members(self) -> tuple[str, ...]:
        return tuple(f"{self.name}-{index}" for index in range(self.replicas))


class FleetGroup(StrictBaseModel):
    """Alternative profiles that share the same physical GPU set."""

    name: _Name = Field(description="Unique group name for operator switch requests.")
    node_num: _Count = Field(description="Number of nodes used by this group.")
    gpu_per_node: _Count = Field(description="Physical GPUs assigned per node.")
    gpu_num: _Count = Field(description="Total GPUs in each profile of the group.")
    primary: _Name = Field(description="Profile that receives traffic at startup.")
    group: list[FleetProfile] = Field(
        min_length=1, description="Mutually exclusive worker profiles."
    )

    @model_validator(mode="after")
    def _validate_group(self) -> Self:
        if self.node_num * self.gpu_per_node != self.gpu_num:
            raise ValueError(f"{self.name}: gpu_num must equal node_num × gpu_per_node")
        profiles = {profile.name for profile in self.group}
        if len(profiles) != len(self.group):
            raise ValueError(f"{self.name}: profile names must be unique within the group")
        if self.primary not in profiles:
            raise ValueError(f"{self.name}: primary must name a profile in this group")
        return self


class FleetConfig(StrictBaseModel):
    """All GPU allocations managed by one trtllm-supervisor process."""

    instances: list[FleetGroup] = Field(min_length=1, description="Worker groups in this fleet.")

    @model_validator(mode="after")
    def _validate_names(self) -> Self:
        if len({group.name for group in self.instances}) != len(self.instances):
            raise ValueError("Group names must be unique within the fleet")
        return self
