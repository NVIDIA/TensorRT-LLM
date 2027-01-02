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

#include "tensorrt_llm/runtime/utils/pgUtils.h"

#include <chrono>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>

namespace tensorrt_llm::testing
{

class CompletedWork final : public c10d::Work
{
public:
    bool wait(std::chrono::milliseconds /*timeout*/) override
    {
        return true;
    }
};

class StubProcessGroup final : public c10d::ProcessGroup
{
public:
    StubProcessGroup(int rank, int size, std::function<void(at::Tensor&, at::Tensor&)> onAllgather = {})
        : c10d::ProcessGroup(rank, size)
        , mOnAllgather(std::move(onAllgather))
    {
    }

    c10::intrusive_ptr<c10d::Work> barrier(c10d::BarrierOptions const& /*opts*/) override
    {
        return c10::make_intrusive<CompletedWork>();
    }

    c10::intrusive_ptr<c10d::Work> _allgather_base(
        at::Tensor& outputBuffer, at::Tensor& inputBuffer, c10d::AllgatherOptions const& /*opts*/) override
    {
        ++mAllgatherCount;
        if (mOnAllgather)
        {
            mOnAllgather(outputBuffer, inputBuffer);
        }
        return c10::make_intrusive<CompletedWork>();
    }

    [[nodiscard]] int allgatherCount() const
    {
        return mAllgatherCount;
    }

private:
    std::function<void(at::Tensor&, at::Tensor&)> mOnAllgather;
    int mAllgatherCount{0};
};

inline void setEnvVar(char const* key, char const* value)
{
#if defined(_WIN32)
    (void) _putenv_s(key, value);
#else
    (void) setenv(key, value, 1);
#endif
}

inline void unsetEnvVar(char const* key)
{
#if defined(_WIN32)
    (void) _putenv_s(key, "");
#else
    (void) unsetenv(key);
#endif
}

class ScopedProcessGroupGuard
{
public:
    explicit ScopedProcessGroupGuard(c10::intrusive_ptr<c10d::ProcessGroup> pg)
        : mPrevWorldPg(tensorrt_llm::pg_utils::get_world_pg())
        , mPrevLocalPg(tensorrt_llm::pg_utils::get_local_pg())
    {
        if (char const* prev = std::getenv("TLLM_DISABLE_MPI"); prev != nullptr)
        {
            mPrevDisableMpi = prev;
            mHadDisableMpi = true;
        }
        setEnvVar("TLLM_DISABLE_MPI", "1");
        tensorrt_llm::pg_utils::init_pg(pg, pg);
    }

    ~ScopedProcessGroupGuard()
    {
        if (mPrevWorldPg != nullptr)
        {
            tensorrt_llm::pg_utils::init_pg(mPrevWorldPg, mPrevLocalPg);
        }
        else
        {
            tensorrt_llm::pg_utils::shutdown_pg();
        }
        if (mHadDisableMpi)
        {
            setEnvVar("TLLM_DISABLE_MPI", mPrevDisableMpi.c_str());
        }
        else
        {
            unsetEnvVar("TLLM_DISABLE_MPI");
        }
    }

    ScopedProcessGroupGuard(ScopedProcessGroupGuard const&) = delete;
    ScopedProcessGroupGuard& operator=(ScopedProcessGroupGuard const&) = delete;

private:
    c10::intrusive_ptr<c10d::ProcessGroup> mPrevWorldPg;
    c10::intrusive_ptr<c10d::ProcessGroup> mPrevLocalPg;
    std::string mPrevDisableMpi;
    bool mHadDisableMpi{false};
};

} // namespace tensorrt_llm::testing
