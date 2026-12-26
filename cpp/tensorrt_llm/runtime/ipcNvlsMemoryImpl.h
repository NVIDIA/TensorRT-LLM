/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include "tensorrt_llm/runtime/ipcNvlsMemory.h"

#include <memory>

namespace tensorrt_llm::runtime::detail
{

union IpcMemHandle
{
    uint64_t fd;
    CUmemFabricHandle fh;
};

class IpcCommunicator
{
public:
    virtual ~IpcCommunicator() = default;
    virtual void barrier() const = 0;
    virtual void bcastMemHandle(IpcMemHandle* handle, int root) = 0;
    [[nodiscard]] virtual int getGroupRank() const = 0;
    [[nodiscard]] virtual int getGroupSize() const = 0;
    [[nodiscard]] virtual CUmemAllocationHandleType getMemHandleType() const = 0;
};

// TorchDist callers collect probe allocation failures before selecting a handle type.
CUmemAllocationHandleType getIpcNvlsMemHandleType(CUresult* allocationResult = nullptr);
IpcNvlsHandle* ipcNvlsAllocateWithCommunicator(
    size_t size, std::shared_ptr<IpcCommunicator> communicator, IpcNvlsRendezvous const& rendezvous);

} // namespace tensorrt_llm::runtime::detail
