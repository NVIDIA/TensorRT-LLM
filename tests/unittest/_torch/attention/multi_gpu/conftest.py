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

from collections.abc import Iterator

import _torch.attention.multi_gpu.helix_test_utils as helix_test_utils
import pytest


@pytest.fixture(scope="session", autouse=True)
def _helix_mpi_pool_session() -> Iterator[None]:
    """Close every reusable pool when pytest tears down this test subtree."""
    with helix_test_utils.reusable_mpi_pool_session():
        yield


@pytest.fixture(scope="module", autouse=True)
def _helix_mpi_pool_test_group(_helix_mpi_pool_session: None) -> Iterator[None]:
    """Bound worker-state reuse to one test module."""
    try:
        yield
    finally:
        helix_test_utils.shutdown_reusable_mpi_pools()
