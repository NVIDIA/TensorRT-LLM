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
"""Production-module recipes for ``impl=v2_module`` rows.

Each module here registers one :class:`~moduleperf.recipes.subgraph.SubgraphRecipe`
with ``impl="v2_module"`` and implements ``SubgraphRecipeImpl`` by constructing
the family's production ModelCore module (or the smallest production holder of
it) and calling its production forward, instead of re-chaining its ops.
Modules are discovered by :func:`moduleperf.recipes.subgraph.recipes`; adding a
family adds only its own file.
"""
