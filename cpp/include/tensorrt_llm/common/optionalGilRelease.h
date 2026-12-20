/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "tensorrt_llm/common/config.h"

TRTLLM_NAMESPACE_BEGIN

namespace common
{

//! Allows C++ core code to release the Python GIL without depending on the Python C API.
//!
//! Python bindings register callbacks through setGilHooks(). Pure C++ builds leave the hooks null,
//! which makes OptionalGilRelease a no-op.
struct GilHooks
{
    //! Releases the GIL and returns an opaque token, or returns nullptr when this thread does not hold the GIL.
    void* (*release)() noexcept;
    //! Re-acquires the GIL using a non-null token from release().
    void (*restore)(void* token) noexcept;
};

//! Installs process-wide GIL hooks. The hooks object must have static storage duration.
void setGilHooks(GilHooks const* hooks) noexcept;

//! Returns the installed GIL hooks, or returns nullptr when no hooks are registered.
[[nodiscard]] GilHooks const* gilHooks() noexcept;

//! Releases the GIL for the enclosing scope if this thread currently holds it.
class OptionalGilRelease
{
public:
    OptionalGilRelease() noexcept
        : mHooks(gilHooks())
    {
        if (mHooks != nullptr)
        {
            mToken = mHooks->release();
        }
    }

    ~OptionalGilRelease() noexcept
    {
        if (mToken != nullptr)
        {
            mHooks->restore(mToken);
        }
    }

    OptionalGilRelease(OptionalGilRelease const&) = delete;
    OptionalGilRelease& operator=(OptionalGilRelease const&) = delete;
    OptionalGilRelease(OptionalGilRelease&&) = delete;
    OptionalGilRelease& operator=(OptionalGilRelease&&) = delete;

private:
    GilHooks const* mHooks;
    void* mToken = nullptr;
};

} // namespace common

TRTLLM_NAMESPACE_END
