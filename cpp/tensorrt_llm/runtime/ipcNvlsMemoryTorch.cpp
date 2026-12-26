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
#include "tensorrt_llm/runtime/ipcNvlsMemoryTorch.h"

#include "ipcNvlsMemoryImpl.h"
#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/runtime/ipcSocket.h"
#include "tensorrt_llm/runtime/utils/pgUtils.h"

#include <ATen/ATen.h>
#include <torch/csrc/distributed/c10d/Types.hpp>

#include <algorithm>
#include <ctime>
#include <fstream>
#include <memory>
#include <sstream>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace tensorrt_llm::runtime
{
namespace
{
using detail::IpcCommunicator;
using detail::IpcMemHandle;

void broadcastCpuBytes(c10::intrusive_ptr<c10d::ProcessGroup> const& processGroup, void* data, size_t size, int root)
{
    auto tensor
        = at::from_blob(data, {static_cast<int64_t>(size)}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    std::vector<at::Tensor> tensors{tensor};
    c10d::BroadcastOptions options;
    options.rootRank = root;
    options.rootTensor = 0;
    PGCHECK_THROW(processGroup->broadcast(tensors, options));
}

void cpuBarrier(c10::intrusive_ptr<c10d::ProcessGroup> const& processGroup)
{
    // A tensor collective selects the CPU/Gloo backend deterministically. A
    // bare ProcessGroup::barrier has no tensor device from which to select a
    // backend on a multi-backend ProcessGroup.
    auto token = at::zeros({1}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    std::vector<at::Tensor> tensors{token};
    c10d::AllreduceOptions options;
    PGCHECK_THROW(processGroup->allreduce(tensors, options));
}

#if ENABLE_MULTI_DEVICE && !ENABLE_NVSHMEM
class IpcSocketProcessGroupCommunicator final : public IpcCommunicator
{
public:
    explicit IpcSocketProcessGroupCommunicator(c10::intrusive_ptr<c10d::ProcessGroup> processGroup)
        : mProcessGroup(std::move(processGroup))
        , mGroupRank(mProcessGroup->getRank())
        , mGroupSize(mProcessGroup->getSize())
    {
        uint64_t uniqueOpId = 0;
        if (mGroupRank == 0)
        {
            timespec ts{};
            clock_gettime(CLOCK_MONOTONIC, &ts);
            auto const seed = static_cast<unsigned long>(ts.tv_sec) * 1000000000UL + ts.tv_nsec;
            srand(seed);
            uniqueOpId = static_cast<uint64_t>(rand()) ^ (static_cast<uint64_t>(rand()) << 32);
        }
        broadcastCpuBytes(mProcessGroup, &uniqueOpId, sizeof(uniqueOpId), 0);

        mSocket.value = ncclIpcSocketInit(mGroupRank, uniqueOpId, &mAbortFlag);
        cpuBarrier(mProcessGroup);
    }

    void bcastMemHandle(IpcMemHandle* handle, int root) override
    {
        TLLM_CHECK_WITH_INFO(handle != nullptr, "IPC memory handle must not be null");
        TLLM_CHECK_WITH_INFO(
            root >= 0 && root < mGroupSize, "Root rank %d is outside ProcessGroup of size %d", root, mGroupSize);

        if (mGroupRank == root)
        {
            for (int rank = 0; rank < mGroupSize; ++rank)
            {
                if (rank != root)
                {
                    ncclIpcSocketSendFd(mSocket.value, handle->fd, rank);
                }
            }
            cpuBarrier(mProcessGroup);
        }
        else
        {
            cpuBarrier(mProcessGroup);
            handle->fd = ncclIpcSocketRecvFd(mSocket.value);
        }
        cpuBarrier(mProcessGroup);
    }

    void barrier() const override
    {
        cpuBarrier(mProcessGroup);
    }

    [[nodiscard]] int getGroupRank() const override
    {
        return mGroupRank;
    }

    [[nodiscard]] int getGroupSize() const override
    {
        return mGroupSize;
    }

    [[nodiscard]] CUmemAllocationHandleType getMemHandleType() const override
    {
        return CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    }

private:
    c10::intrusive_ptr<c10d::ProcessGroup> mProcessGroup;
    int mGroupRank;
    int mGroupSize;
    uint32_t volatile mAbortFlag{0};

    struct SocketOwner
    {
        std::shared_ptr<NcclIpcSocket> value;

        ~SocketOwner()
        {
            if (value)
            {
                ncclIpcSocketClose(value);
            }
        }
    } mSocket;
};

class IpcFabricProcessGroupCommunicator final : public IpcCommunicator
{
public:
    explicit IpcFabricProcessGroupCommunicator(c10::intrusive_ptr<c10d::ProcessGroup> processGroup)
        : mProcessGroup(std::move(processGroup))
    {
    }

    void bcastMemHandle(IpcMemHandle* handle, int root) override
    {
        TLLM_CHECK_WITH_INFO(handle != nullptr, "IPC memory handle must not be null");
        broadcastCpuBytes(mProcessGroup, &handle->fh, sizeof(handle->fh), root);
    }

    void barrier() const override
    {
        cpuBarrier(mProcessGroup);
    }

    [[nodiscard]] int getGroupRank() const override
    {
        return mProcessGroup->getRank();
    }

    [[nodiscard]] int getGroupSize() const override
    {
        return mProcessGroup->getSize();
    }

    [[nodiscard]] CUmemAllocationHandleType getMemHandleType() const override
    {
        return CU_MEM_HANDLE_TYPE_FABRIC;
    }

private:
    c10::intrusive_ptr<c10d::ProcessGroup> mProcessGroup;
};
#endif // ENABLE_MULTI_DEVICE && !ENABLE_NVSHMEM

class TorchDistIpcNvlsRendezvous final : public IpcNvlsRendezvous
{
public:
    explicit TorchDistIpcNvlsRendezvous(c10::intrusive_ptr<c10d::ProcessGroup> processGroup)
        : mProcessGroup(std::move(processGroup))
    {
        TLLM_CHECK_WITH_INFO(mProcessGroup != nullptr, "ProcessGroup must not be null");
        TLLM_CHECK_WITH_INFO(mProcessGroup->getSize() >= 2, "TorchDist NVLS rendezvous requires at least two ranks");
        bool hasCpuBackend = false;
        try
        {
            hasCpuBackend = mProcessGroup->getBackend(c10::DeviceType::CPU) != nullptr;
        }
        catch (c10::Error const&)
        {
            // getBackend throws when this device type has no registered backend.
        }
        TLLM_CHECK_WITH_INFO(hasCpuBackend,
            "TorchDist NVLS rendezvous requires a CPU collective backend (for example cpu:gloo,cuda:nccl)");
    }

    IpcNvlsHandle* allocate(size_t bytes) const override
    {
#if ENABLE_MULTI_DEVICE && !ENABLE_NVSHMEM
        TLLM_CHECK_WITH_INFO(bytes > 0, "NVLS allocation size must be positive");

        std::shared_ptr<IpcCommunicator> communicator;
        CUresult allocationResult{};
        auto const handleType
            = ipcNvlsSupported() ? detail::getIpcNvlsMemHandleType(&allocationResult) : CU_MEM_HANDLE_TYPE_NONE;
        // Abstract Unix sockets require both a shared host and network namespace.
        constexpr size_t kHostIdLength = 36;
        constexpr size_t kNamespaceIdOffset = 1 + kHostIdLength;
        std::vector<int64_t> localMetadata(kNamespaceIdOffset + 2);
        localMetadata[0] = static_cast<int64_t>(handleType);
        if (handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
        {
            std::ifstream hostIdFile("/proc/sys/kernel/random/boot_id");
            std::string hostId;
            std::getline(hostIdFile, hostId);
            struct stat namespaceStat = {};
            if (hostId.size() == kHostIdLength && stat("/proc/thread-self/ns/net", &namespaceStat) == 0)
            {
                std::copy(hostId.begin(), hostId.end(), localMetadata.begin() + 1);
                localMetadata[kNamespaceIdOffset] = static_cast<int64_t>(namespaceStat.st_dev);
                localMetadata[kNamespaceIdOffset + 1] = static_cast<int64_t>(namespaceStat.st_ino);
            }
        }
        auto const metadata = checkAllocationResult(allocationResult, localMetadata);
        // Agree on unsupported peers before comparing their handle types.
        for (size_t offset = 1; offset < metadata.size(); offset += localMetadata.size() + 1)
        {
            if (metadata[offset] == CU_MEM_HANDLE_TYPE_NONE)
            {
                throw IpcNvlsUnsupportedError("Switch multicast is not supported on every TorchDist rank");
            }
        }
        bool sameSocketNamespace = localMetadata[1] != 0;
        for (size_t offset = 1; offset < metadata.size(); offset += localMetadata.size() + 1)
        {
            TLLM_CHECK_WITH_INFO(metadata[offset] == static_cast<int64_t>(handleType),
                "TorchDist NVLS ranks selected different IPC handle types; check FABRIC permissions on every rank");
            sameSocketNamespace = sameSocketNamespace
                && std::equal(localMetadata.begin() + 1, localMetadata.end(), metadata.begin() + offset + 1);
        }
        if (handleType == CU_MEM_HANDLE_TYPE_FABRIC)
        {
            communicator = std::make_shared<IpcFabricProcessGroupCommunicator>(mProcessGroup);
        }
        else
        {
            if (!sameSocketNamespace)
            {
                throw IpcNvlsUnsupportedError(
                    "TorchDist NVLS POSIX-FD requires all ranks on the same verified host and network namespace; "
                    "cross-node groups require FABRIC handles");
            }
            communicator = std::make_shared<IpcSocketProcessGroupCommunicator>(mProcessGroup);
        }
        auto* handle = detail::ipcNvlsAllocateWithCommunicator(bytes, std::move(communicator), *this);
        TLLM_LOG_INFO("ProcessGroup rank %d NVLS allocate %zu bytes, uc_ptr:%p mc_ptr:%p", rank(), bytes,
            (void*) handle->uc_ptr, (void*) handle->mc_ptr);
        return handle;
#elif ENABLE_NVSHMEM
        TLLM_THROW("TorchDist NVLS rendezvous is not supported with ENABLE_NVSHMEM");
#else
        TLLM_THROW("TorchDist NVLS rendezvous requires ENABLE_MULTI_DEVICE");
#endif
    }

    void barrier() const override
    {
        if (size() > 1)
        {
            cpuBarrier(mProcessGroup);
        }
    }

    std::vector<int64_t> allGather(std::vector<int64_t> const& values) const override
    {
        auto options = at::TensorOptions().dtype(at::kLong).device(at::kCPU);
        auto input = at::tensor(at::ArrayRef<int64_t>(values), options);
        std::vector<int64_t> result(values.size() * size());
        std::vector<at::Tensor> outputs;
        for (int peer = 0; peer < size(); ++peer)
        {
            outputs.push_back(
                at::from_blob(result.data() + peer * values.size(), {static_cast<int64_t>(values.size())}, options));
        }
        std::vector<std::vector<at::Tensor>> outputLists{outputs};
        std::vector<at::Tensor> inputs{input};
        PGCHECK_THROW(mProcessGroup->allgather(outputLists, inputs));
        return result;
    }

    [[nodiscard]] int rank() const override
    {
        return mProcessGroup->getRank();
    }

    [[nodiscard]] int size() const override
    {
        return mProcessGroup->getSize();
    }

    [[nodiscard]] uintptr_t identity() const override
    {
        return reinterpret_cast<uintptr_t>(mProcessGroup.get()) | uintptr_t{1};
    }

    [[nodiscard]] IpcNvlsRendezvousKind kind() const override
    {
        return IpcNvlsRendezvousKind::kTorchDist;
    }

    [[nodiscard]] std::string describe() const override
    {
        std::stringstream stream;
        stream << "TorchDistProcessGroup(" << mProcessGroup.get() << ", rank=" << rank() << ", size=" << size() << ')';
        return stream.str();
    }

private:
    c10::intrusive_ptr<c10d::ProcessGroup> mProcessGroup;
};
} // namespace

IpcNvlsRendezvousPtr makeTorchDistIpcNvlsRendezvous(c10::intrusive_ptr<c10d::ProcessGroup> processGroup)
{
    return std::make_shared<TorchDistIpcNvlsRendezvous>(std::move(processGroup));
}

} // namespace tensorrt_llm::runtime
