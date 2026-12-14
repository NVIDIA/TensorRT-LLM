# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from .gpu_memory_backend import GMSBackend, GPUMemoryBackend
from .oom_kv_borrow import (
    OomKvCacheBorrower,
    alloc_with_oom_kv_borrow,
    borrow_kv_cache_on_oom,
    get_active_kv_borrower,
    register_kv_cache_borrower,
    resize_tensor_with_oom_kv_borrow,
    restore_borrowed_kv_cache,
    unregister_kv_cache_borrower,
    use_kv_cache_borrower,
)

__all__ = [
    "GPUMemoryBackend",
    "GMSBackend",
    "OomKvCacheBorrower",
    "alloc_with_oom_kv_borrow",
    "borrow_kv_cache_on_oom",
    "get_active_kv_borrower",
    "register_kv_cache_borrower",
    "resize_tensor_with_oom_kv_borrow",
    "restore_borrowed_kv_cache",
    "unregister_kv_cache_borrower",
    "use_kv_cache_borrower",
]
