/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "hostfunc.h"

#include "tensorrt_llm/common/logger.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cuda_runtime.h>
#include <memory>
#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <stdexcept>
#include <string>
#include <thread>

namespace nb = nanobind;

namespace tensorrt_llm::nanobind::runtime
{

struct HostFuncUserData
{
    bool freeUserData;
    nb::callable pyHostFunc;
    nb::tuple pyArgs;
    nb::dict pyKwargs;

    HostFuncUserData(bool freeUserData, nb::callable func, nb::tuple args, nb::dict kwargs)
        : freeUserData(freeUserData)
        , pyHostFunc(std::move(func))
        , pyArgs(std::move(args))
        , pyKwargs(std::move(kwargs))
    {
    }
};

static void cudaHostFuncTrampoline(void* userData)
{
    // Acquire the GIL since we are calling Python code from a CUDA stream.
    nb::gil_scoped_acquire gil;

    auto hostFuncUserData = std::unique_ptr<HostFuncUserData>(static_cast<HostFuncUserData*>(userData));
    try
    {
        hostFuncUserData->pyHostFunc(*hostFuncUserData->pyArgs, **hostFuncUserData->pyKwargs);
    }
    catch (nb::python_error& e)
    {
        e.restore();
        PyErr_Print();
    }
    if (hostFuncUserData->freeUserData)
    {
        // If freeUserData is true, keep the ownership of the user data.
        TLLM_LOG_DEBUG("Automatically freeing hostfunc user data %p", hostFuncUserData.get());
    }
    else
    {
        // If freeUserData is false, release the ownership of the user data.
        hostFuncUserData.release();
    }
}

std::optional<uintptr_t> launchHostFunc(uintptr_t streamPtr, bool freeUserData, bool lowLatency,
    nb::callable pyHostFunc, nb::args pyArgs, nb::kwargs pyKwargs)
{
    auto const stream = reinterpret_cast<cudaStream_t>(streamPtr);

    auto hostFuncUserData
        = std::make_unique<HostFuncUserData>(freeUserData, pyHostFunc, nb::tuple(pyArgs), nb::dict(pyKwargs));

    cudaError_t err;
#if CUDART_VERSION >= 13020
    if (lowLatency)
    {
        err = cudaLaunchHostFunc_v2(stream, cudaHostFuncTrampoline, hostFuncUserData.get(), cudaHostTaskSpinWait);
    }
    else
    {
        err = cudaLaunchHostFunc(stream, cudaHostFuncTrampoline, hostFuncUserData.get());
    }
#else
    if (lowLatency)
    {
        TLLM_LOG_WARNING_ONCE("nanobind/hostfunc/low_latency_cuda_version",
            "Low-latency host task dispatch requires CUDA 13.2+; falling back to default.");
    }
    err = cudaLaunchHostFunc(stream, cudaHostFuncTrampoline, hostFuncUserData.get());
#endif
    if (err != cudaSuccess)
    {
        throw std::runtime_error("Failed to launch host function.");
    }

    // Release the ownership of the user data.
    // If freeUserData is true, the user data will be freed by cudaHostFuncTrampoline.
    // If freeUserData is false, the user data should be freed by freeHostFuncUserData.
    auto userDataPtr = reinterpret_cast<uintptr_t>(hostFuncUserData.release());
    return freeUserData ? std::nullopt : std::make_optional(userDataPtr);
}

void freeHostFuncUserData(uintptr_t userDataPtr)
{
    // Create a unique_ptr to take over the ownership of the user data;
    // the user data is released when the unique_ptr is destroyed.
    auto hostFuncUserData = std::unique_ptr<HostFuncUserData>(reinterpret_cast<HostFuncUserData*>(userDataPtr));

    TLLM_LOG_DEBUG("Manually freeing hostfunc user data %p", hostFuncUserData.get());
}

class DeviceSleepCtl
{
public:
    DeviceSleepCtl()
        : mCancelled(std::make_shared<std::atomic<bool>>(false))
    {
    }

    void cancel() noexcept
    {
        mCancelled->store(true, std::memory_order_release);
    }

    [[nodiscard]] bool cancellationRequested() const noexcept
    {
        return mCancelled->load(std::memory_order_acquire);
    }

    [[nodiscard]] std::shared_ptr<std::atomic<bool>> state() const noexcept
    {
        return mCancelled;
    }

private:
    std::shared_ptr<std::atomic<bool>> mCancelled;
};

struct SleepHostFuncUserData
{
    std::shared_ptr<std::atomic<bool>> cancelled;
    double durationSec;
    double spinSec;
};

static void cudaSleepHostFuncTrampoline(void* userData)
{
    // Intentionally does NOT acquire the Python GIL: a GIL-free host callback
    // cannot deadlock with a Python thread blocked on the same CUDA stream
    // while holding the GIL.
    auto data = std::unique_ptr<SleepHostFuncUserData>(static_cast<SleepHostFuncUserData*>(userData));
    auto const duration = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(data->durationSec));
    auto const step = std::max(std::chrono::steady_clock::duration{1},
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(data->spinSec)));
    auto const deadline = std::chrono::steady_clock::now() + duration;
    while (!data->cancelled->load(std::memory_order_acquire))
    {
        auto const now = std::chrono::steady_clock::now();
        if (now >= deadline)
        {
            break;
        }
        std::this_thread::sleep_for(std::min(step, deadline - now));
    }
}

void launchSleepHostFunc(uintptr_t streamPtr, DeviceSleepCtl const& ctl, double durationSec, double spinSec)
{
    // Cap finite timings so conversion to steady_clock::duration and
    // steady_clock::now() + duration cannot overflow signed integer bounds.
    constexpr double kMaxSleepSec
        = std::chrono::duration<double>(std::chrono::steady_clock::duration::max() / 4).count();
    if (!std::isfinite(durationSec) || durationSec < 0.0 || durationSec > kMaxSleepSec)
    {
        throw std::invalid_argument("duration_s must be finite, non-negative, and representable.");
    }
    if (!std::isfinite(spinSec) || spinSec <= 0.0 || spinSec > kMaxSleepSec)
    {
        throw std::invalid_argument("spin_s must be finite, positive, and representable.");
    }
    auto const stream = reinterpret_cast<cudaStream_t>(streamPtr);
    cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
    cudaError_t const captureErr = cudaStreamIsCapturing(stream, &captureStatus);
    if (captureErr != cudaSuccess)
    {
        (void) cudaGetLastError();
        throw std::runtime_error(
            std::string("Failed to query CUDA stream capture status: ") + cudaGetErrorString(captureErr));
    }
    if (captureStatus != cudaStreamCaptureStatusNone)
    {
        throw std::runtime_error("launch_sleep_hostfunc cannot be used during CUDA graph capture.");
    }
    auto userData = std::make_unique<SleepHostFuncUserData>(SleepHostFuncUserData{ctl.state(), durationSec, spinSec});
    cudaError_t const err = cudaLaunchHostFunc(stream, cudaSleepHostFuncTrampoline, userData.get());
    if (err != cudaSuccess)
    {
        (void) cudaGetLastError();
        throw std::runtime_error(std::string("Failed to launch sleep host function: ") + cudaGetErrorString(err));
    }
    userData.release();
}

void initHostFuncBindings(nb::module_& m)
{
    m.def("launch_hostfunc", &launchHostFunc,
        "Launch a Python host function to a CUDA stream. Set low_latency=True to use "
        "spin-wait dispatch (requires CUDA 13.2+).");
    m.def("free_hostfunc_user_data", &freeHostFuncUserData, "Free the user data for the Python host function");
    nb::class_<DeviceSleepCtl>(m, "DeviceSleepCtl")
        .def(nb::init<>())
        .def_prop_ro("cancellation_requested", &DeviceSleepCtl::cancellationRequested)
        .def("cancel", &DeviceSleepCtl::cancel);
    m.def("launch_sleep_hostfunc", &launchSleepHostFunc, nb::arg("stream_ptr"), nb::arg("ctl"), nb::arg("duration_s"),
        nb::arg("spin_s") = 0.01,
        "Launch a GIL-free C++ sleep host function onto a CUDA stream. Rejects capturing streams and "
        "non-finite or out-of-range duration_s/spin_s.");
}
} // namespace tensorrt_llm::nanobind::runtime
