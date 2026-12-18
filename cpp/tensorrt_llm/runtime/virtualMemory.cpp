/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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

#include "tensorrt_llm/runtime/virtualMemory.h"
#include "bufferManager.h"
#include "tensorrt_llm/common/tllmDataType.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <forward_list>
#include <future>
#include <shared_mutex>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace tensorrt_llm::runtime
{

namespace
{

template <typename T>
struct ScopeGuard
{
    bool const& ok;
    T t;

    ~ScopeGuard() noexcept(noexcept(t()))
    {
        if (!ok)
        {
            t();
        }
    }
};

template <typename T>
ScopeGuard(bool const&, T) -> ScopeGuard<T>;

} // namespace

void CUDAVirtualMemoryChunk::materialize()
{
    TLLM_CHECK_WITH_INFO(status() == RELEASED, "virtual memory not in RELEASED status, is: %d", status());
    mHandle = mCreator->create();

    // Track the number of configurators ran, so release can correctly teardown.
    for (auto const& conf : mConfigurators)
    {
        conf->setup(mHandle); // May throw
        ++mState;
    }
}

template <typename Callable, typename... Args>
static bool safe_invoke_helper(std::exception_ptr& ep, char const* msg, Callable&& f, Args&&... args) noexcept
{
    try
    {
        std::invoke(std::forward<Callable>(f), std::forward<Args>(args)...);
        return true;
    }
    catch (...)
    {
        if (ep)
        {
            try
            {
                std::rethrow_exception(ep);
            }
            catch (std::exception& e)
            {
                TLLM_LOG_ERROR(msg, e.what());
            }
        }
        ep = std::current_exception();
        return false;
    }
}

void CUDAVirtualMemoryChunk::_release(bool destructing)
{
    TLLM_CHECK_WITH_INFO(status() == MATERIALIZED || (status() == ERRORED && mState != INVALID_STATE),
        "virtual memory is in status %d which cannot be released", status());
    size_t const count = mConfigurators.size();
    size_t const start = count - mState;

    // Revert materialize(). Only configurators that ran setup() successfully
    // will have their teardown() been called.
    // Never early returns on exceptions. The last exception will be rethrown, and
    // previous ones will be logged.
    std::exception_ptr ePtr{};
    auto const* msg = "Multiple exceptions thrown during release. The previous exception is: %s";
    for (size_t i = start; i < count; ++i)
    {
        safe_invoke_helper(
            ePtr, msg, &Configurator::teardown, mConfigurators[count - i - 1].get(), mHandle, destructing);
    }
    safe_invoke_helper(ePtr, msg, &Creator::release, mCreator.get(), mHandle, destructing);
    mHandle = {};
    mState = 0;

    if (ePtr != nullptr)
    {
        mState = INVALID_STATE;
        std::rethrow_exception(ePtr);
    }
}

void CUDAVirtualMemoryChunk::detachHostBackups(std::vector<IBuffer::UniquePtr>& backups)
{
    TLLM_CHECK_WITH_INFO(status() == MATERIALIZED, "Host backups require materialized allocations");
    // Reserve before detaching so a vector allocation cannot free a backup under the manager lock.
    backups.reserve(backups.size() + mConfigurators.size());
    for (auto& configurator : mConfigurators)
    {
        auto backup = configurator->detachHostBackup();
        if (backup != nullptr)
        {
            backups.push_back(std::move(backup));
        }
    }
}

#ifdef __linux__
namespace
{

constexpr size_t kDiskAlignment = 64 * 1024;
constexpr size_t kDiskChunk = 16 * 1024 * 1024;
constexpr size_t kDiskReaders = 4;

// CUDA owns the pinned allocation. Round the first staging address up for direct I/O.
struct DiskStagingPool
{
    std::mutex mutex;
    void* allocation{};
    char* slots{};

    DiskStagingPool()
    {
        TLLM_CU_CHECK(
            cuMemHostAlloc(&allocation, 2 * kDiskReaders * kDiskChunk + kDiskAlignment - 1, CU_MEMHOSTALLOC_PORTABLE));
        auto const address = reinterpret_cast<uintptr_t>(allocation);
        slots = reinterpret_cast<char*>((address + kDiskAlignment - 1) & ~(kDiskAlignment - 1));
        TLLM_LOG_INFO("Disk backup staging: readers=%zu, chunk_bytes=%zu, waves=2", kDiskReaders, kDiskChunk);
    }

    static DiskStagingPool& instance()
    {
        // Retain the bounded pool for the process lifetime, including CUDA shutdown.
        static auto* const pool = new DiskStagingPool();
        return *pool;
    }
};

template <typename Operation>
void directIo(Operation operation, int fd, char* buffer, size_t bytes, off_t offset, char const* name)
{
    while (bytes > 0)
    {
        auto const result = operation(fd, buffer, bytes, offset);
        if (result < 0 && errno == EINTR)
        {
            continue;
        }
        TLLM_CHECK_WITH_INFO(
            result > 0, "%s: %zu bytes remaining (%s)", name, bytes, result < 0 ? std::strerror(errno) : "short I/O");
        buffer += result;
        offset += result;
        bytes -= static_cast<size_t>(result);
    }
}

} // namespace
#endif

IBuffer::UniquePtr OffloadConfigurator::detachHostBackup()
{
    if (mBackedStorage != nullptr)
    {
        TLLM_CU_CHECK(cuStreamSynchronize(mStream));
    }
    return std::move(mBackedStorage);
}

void OffloadConfigurator::setup(CUmemGenericAllocationHandle)
{
    if (mBackedStorage != nullptr)
    {
        if (mOndemand)
        {
            TLLM_CU_CHECK(cuMemcpyHtoD_v2(mAddress, mBackedStorage->data(), mSize));
            mBackedStorage.reset();
        }
        else
        {
            TLLM_CU_CHECK(cuMemcpyHtoDAsync_v2(mAddress, mBackedStorage->data(), mSize, mStream));
        }
    }
}

void OffloadConfigurator::teardown(CUmemGenericAllocationHandle, bool destructing)
{
    if (destructing)
    {
        return;
    }

    if (mBackedStorage == nullptr)
    {
        switch (mBackType)
        {
        case MemoryType::kCPU: mBackedStorage = BufferManager::cpu(mSize, tensorrt_llm::DataType::kINT8); break;
        case MemoryType::kPINNED: mBackedStorage = BufferManager::pinned(mSize, tensorrt_llm::DataType::kINT8); break;
        default: TLLM_THROW("Unknown memory type: %d", static_cast<int32_t>(mBackType));
        }
    }
    // We have to synchronize here, or the memory may be unmapped before the copy operation.
    TLLM_CU_CHECK_FREE_RESOURCE(cuMemcpyDtoH_v2(mBackedStorage->data(), mAddress, mSize));
}

#ifdef __linux__
class DiskBackingFile
{
public:
    static std::shared_ptr<DiskBackingFile> acquire(std::string const& directory)
    {
        static std::mutex mutex;
        static std::map<std::string, std::weak_ptr<DiskBackingFile>> files;
        std::lock_guard lock(mutex);
        std::erase_if(files, [](auto const& entry) { return entry.second.expired(); });
        if (auto const it = files.find(directory); it != files.end())
        {
            if (auto file = it->second.lock())
            {
                return file;
            }
        }
        auto file = std::make_shared<DiskBackingFile>(directory);
        files[directory] = file;
        return file;
    }

    explicit DiskBackingFile(std::string const& directory)
    {
        TLLM_CHECK_WITH_INFO(
            !directory.empty() && directory.front() == '/' && directory.find('\0') == std::string::npos,
            "sleep_config.disk_backup_dir must be an absolute path without embedded NULs");
        mFd = ::open(directory.c_str(), O_TMPFILE | O_RDWR | O_DIRECT | O_EXCL | O_CLOEXEC, 0600);
        bool ready = false;
        ScopeGuard closeOnError{ready,
            [&]
            {
                if (mFd >= 0)
                {
                    ::close(mFd);
                }
            }};
        if (mFd < 0 && (errno == EOPNOTSUPP || errno == EINVAL || errno == EISDIR))
        {
            // Unlink before enabling direct I/O so an unsupported filesystem leaves no named file.
            auto path = directory + "/trtllm-vmm-XXXXXX";
            mFd = ::mkostemp(path.data(), O_CLOEXEC);
            if (mFd >= 0)
            {
                TLLM_CHECK_WITH_INFO(
                    ::unlink(path.c_str()) == 0, "Cannot unlink disk backup: %s", std::strerror(errno));
                TLLM_CHECK_WITH_INFO(
                    ::fcntl(mFd, F_SETFL, O_DIRECT) == 0, "Cannot enable direct I/O: %s", std::strerror(errno));
            }
        }
        TLLM_CHECK_WITH_INFO(
            mFd >= 0, "Cannot open direct-I/O backup in %s: %s", directory.c_str(), std::strerror(errno));
#ifdef STATX_DIOALIGN
        struct statx info;
        if (::statx(mFd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &info) == 0 && (info.stx_mask & STATX_DIOALIGN))
        {
            TLLM_CHECK_WITH_INFO(info.stx_dio_mem_align && info.stx_dio_offset_align
                    && kDiskAlignment % info.stx_dio_mem_align == 0 && kDiskAlignment % info.stx_dio_offset_align == 0,
                "Unsupported direct-I/O alignment for %s", directory.c_str());
        }
#endif
        // Probe the actual filesystem before PyTorch can translate allocation errors to CUDA OOM.
        auto probe = std::make_unique<Probe>();
        TLLM_CHECK_WITH_INFO(
            ::fallocate(mFd, 0, 0, kDiskAlignment) == 0, "Cannot preallocate disk backup: %s", std::strerror(errno));
        directIo(::pwrite, mFd, probe->data, kDiskAlignment, 0, "pwrite");
        directIo(::pread, mFd, probe->data, kDiskAlignment, 0, "pread");
        TLLM_CHECK_WITH_INFO(::ftruncate(mFd, 0) == 0, "Cannot truncate disk backup: %s", std::strerror(errno));
        ready = true;
    }

    ~DiskBackingFile()
    {
        ::close(mFd);
    }

    DiskBackingFile(DiskBackingFile const&) = delete;
    DiskBackingFile& operator=(DiskBackingFile const&) = delete;

    int getFd() const noexcept
    {
        return mFd;
    }

    off_t reserve(size_t size)
    {
        std::lock_guard lock(mMutex);
        // Append directly during model loading. Search for gaps only after a release.
        off_t offset = mRanges.empty() ? 0 : mRanges.rbegin()->second;
        if (offset > mReserved)
        {
            offset = 0;
            for (auto const& [start, end] : mRanges)
            {
                if (static_cast<size_t>(start - offset) >= size)
                {
                    break;
                }
                offset = end;
            }
        }
        TLLM_CHECK_WITH_INFO(
            size <= static_cast<size_t>(std::numeric_limits<off_t>::max() - offset), "Disk backup offset overflow");
        auto const [range, inserted] = mRanges.emplace(offset, offset + static_cast<off_t>(size));
        TLLM_CHECK(inserted);
        if (::fallocate(mFd, 0, offset, size) != 0)
        {
            int const error = errno;
            mRanges.erase(range);
            TLLM_THROW("Cannot preallocate %zu disk backup bytes: %s", size, std::strerror(error));
        }
        mReserved += static_cast<off_t>(size);
        return offset;
    }

    void release(off_t offset, size_t size) noexcept
    {
        std::lock_guard lock(mMutex);
        // Reuse gaps even on filesystems without hole punching. Close frees all extents.
        ::fallocate(mFd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, offset, size);
        mRanges.erase(offset);
        mReserved -= static_cast<off_t>(size);
    }

private:
    struct alignas(kDiskAlignment) Probe
    {
        char data[kDiskAlignment]{};
    };

    int mFd{-1};
    std::mutex mMutex;
    std::map<off_t, off_t> mRanges;
    off_t mReserved{};
};

DiskOffloadConfigurator::DiskOffloadConfigurator(
    CUdeviceptr address, size_t size, std::string const& directory, std::shared_ptr<CudaStream> stream)
    : DiskOffloadConfigurator(address, size, DiskBackingFile::acquire(directory), std::move(stream))
{
}

DiskOffloadConfigurator::DiskOffloadConfigurator(
    CUdeviceptr address, size_t size, std::shared_ptr<DiskBackingFile> file, std::shared_ptr<CudaStream> stream)
    : mAddress(address)
    , mSize(size)
    , mDiskSize(((size + kDiskAlignment - 1) / kDiskAlignment) * kDiskAlignment)
    , mStream(std::move(stream))
    , mFile(std::move(file))
{
    TLLM_CHECK_WITH_INFO(mStream != nullptr, "DISK requires a CUDA stream");
    TLLM_CHECK_WITH_INFO(mFile != nullptr, "DISK requires a backing file");
    mFd = mFile->getFd();
    mOffset = mFile->reserve(mDiskSize);
}

DiskOffloadConfigurator::~DiskOffloadConfigurator()
{
    mFile->release(mOffset, mDiskSize);
}

void DiskOffloadConfigurator::teardown(CUmemGenericAllocationHandle, bool destructing)
{
    if (destructing)
    {
        return;
    }
    mBackupValid = false;
    auto& pool = DiskStagingPool::instance();
    std::lock_guard lock(pool.mutex);
    TLLM_CU_CHECK(cuStreamSynchronize(mStream->get()));
    std::future<void> pending;
    for (size_t offset = 0; offset < mSize; offset += kDiskChunk)
    {
        auto* slot = pool.slots + ((offset / kDiskChunk) % 2) * kDiskChunk;
        size_t const valid = std::min(kDiskChunk, mSize - offset);
        size_t const padded = std::min(kDiskChunk, mDiskSize - offset);
        TLLM_CU_CHECK(cuMemcpyDtoH(slot, mAddress + offset, valid));
        std::memset(slot + valid, 0, padded - valid);
        if (pending.valid())
        {
            pending.get();
        }
        pending = std::async(std::launch::async,
            [this, slot, padded, offset] { directIo(::pwrite, mFd, slot, padded, mOffset + offset, "pwrite"); });
    }
    if (pending.valid())
    {
        pending.get();
    }
    mBackupValid = true;
}

void DiskOffloadConfigurator::setup(CUmemGenericAllocationHandle)
{
    if (!mBackupValid)
    {
        return;
    }
    auto& pool = DiskStagingPool::instance();
    std::lock_guard lock(pool.mutex);
    constexpr size_t kWaveBytes = kDiskReaders * kDiskChunk;
    // Fence outstanding H2D before returning any staging slot to the shared pool, including on I/O failure.
    bool complete = false;
    ScopeGuard fence{complete,
        [&]() noexcept
        {
            if (auto const status = cuStreamSynchronize(mStream->get()); status != CUDA_SUCCESS)
            {
                TLLM_LOG_ERROR("Failed to fence disk restore stream: CUDA error %d", static_cast<int>(status));
            }
        }};
    for (size_t base = 0; base < mSize; base += kWaveBytes)
    {
        auto* slots = pool.slots + ((base / kWaveBytes) % 2) * kWaveBytes;
        std::array<std::future<void>, kDiskReaders> reads;
        size_t const count = std::min(kDiskReaders, (mSize - base + kDiskChunk - 1) / kDiskChunk);
        for (size_t i = 0; i < count; ++i)
        {
            size_t const offset = base + i * kDiskChunk;
            size_t const padded = std::min(kDiskChunk, mDiskSize - offset);
            reads[i] = std::async(std::launch::async,
                [this, slots, i, offset, padded]
                { directIo(::pread, mFd, slots + i * kDiskChunk, padded, mOffset + offset, "pread"); });
        }
        TLLM_CU_CHECK(cuStreamSynchronize(mStream->get()));
        for (size_t i = 0; i < count; ++i)
        {
            reads[i].get();
            size_t const offset = base + i * kDiskChunk;
            TLLM_CU_CHECK(cuMemcpyHtoDAsync(
                mAddress + offset, slots + i * kDiskChunk, std::min(kDiskChunk, mSize - offset), mStream->get()));
        }
    }
    TLLM_CU_CHECK(cuStreamSynchronize(mStream->get()));
    complete = true;
}
#endif

void CudaVirtualMemoryManager::add(uintptr_t handle, std::string tag, CUDAVirtualMemoryChunk&& memory)
{
    bool success = false;

    TLLM_CHECK_WITH_INFO(
        memory.status() == CUDAVirtualMemoryChunk::RELEASED || memory.status() == CUDAVirtualMemoryChunk::MATERIALIZED,
        "CudaVirtualMemoryManager: bad virtual memory status");

    std::unique_lock lock(mMutex);
    auto [memIt, created] = mMemories.try_emplace(handle, Entry{});
    TLLM_CHECK_WITH_INFO(
        created, "CudaVirtualMemoryManager: handle 0x%016zx already being used by another memory", handle);
    ScopeGuard eraseMemIt{success, [&, memIt_ = memIt] { mMemories.erase(memIt_); }};

    auto const entryIt = mEntries.emplace(std::move(tag), memIt);
    entryIt->second->second.mEntryIt = entryIt;

    memIt->second.mMemory = std::move(memory);
    success = true;
}

void CudaVirtualMemoryManager::add(uintptr_t handle, std::string tag, CUDAVirtualMemoryChunk::CreatorPtr&& creator,
    CUDAVirtualMemoryChunk::Configurators&& configurators)
{
    std::unique_lock lock(mMutex);
    bool success = false;

    auto [memIt, created] = mMemories.try_emplace(handle,
        Entry{
            {std::move(creator), std::move(configurators)},
        });
    TLLM_CHECK_WITH_INFO(
        created, "CudaVirtualMemoryManager: handle 0x%016zx already being used by another memory", handle);
    ScopeGuard eraseMemIt{success, [&, memIt_ = memIt] { mMemories.erase(memIt_); }};

    auto const entryIt = mEntries.emplace(std::move(tag), memIt);
    memIt->second.mEntryIt = entryIt;
    ScopeGuard eraseTagIt{success, [&] { mEntries.erase(entryIt); }};

    try
    {
        // Hopefully we don't need to hold the mutex guarding mMemories and mEntries anymore.
        lock.unlock();
        memIt->second.mMemory.materialize();
        success = true;
    }
    catch (...)
    {
        // ...unless materialize() throws and we need to rollback.
        lock.lock();
        throw;
    }
}

CUDAVirtualMemoryChunk CudaVirtualMemoryManager::remove(uintptr_t handle) noexcept
{
    std::unique_lock lock(mMutex);

    return unsafeRemove(handle);
}

CUDAVirtualMemoryChunk CudaVirtualMemoryManager::unsafeRemove(uintptr_t handle) noexcept
{
    auto const nodeHandle = mMemories.extract(handle);
    if (!nodeHandle)
    {
        return {};
    }
    mEntries.erase(nodeHandle.mapped().mEntryIt);

    return std::move(nodeHandle.mapped().mMemory);
}

void CudaVirtualMemoryManager::addBadHandle(uintptr_t handle) noexcept
{
    try
    {
        mBadHandles.push_back(handle);
    }
    catch (...)
    {
    }
}

std::vector<uintptr_t> CudaVirtualMemoryManager::retrieveBadHandles() noexcept
{
    return std::move(mBadHandles);
}

size_t CudaVirtualMemoryManager::releaseWithTag(std::string const& tag)
{
    std::unique_lock lock(mMutex);

    std::exception_ptr ePtr{};
    auto [begin, end] = mEntries.equal_range(tag);
    size_t count = 0;
    for (auto it = begin; it != end;)
    {
        auto const handle = it->second->first;
        auto& memory = it->second->second.mMemory;
        ++it; // element referenced by `it` will be invalidated by unsafeRemove(handle)
        if (memory.status() == CUDAVirtualMemoryChunk::MATERIALIZED)
        {
            if (!safe_invoke_helper(ePtr,
                    "Multiple exceptions thrown during releaseWithTag. The previous exception is: %s",
                    &CUDAVirtualMemoryChunk::release, &memory))
            {
                addBadHandle(handle);
                unsafeRemove(handle);
            }
            ++count;
        }
    }

    if (ePtr != nullptr)
    {
        std::rethrow_exception(ePtr);
    }

    auto const [hostBackupBytes, diskBackupBytes] = backupBytesLocked(tag);
    TLLM_LOG_INFO(
        "Tagged memory release: tag=%s, released_blobs=%zu, retained_host_backup_bytes=%zu, "
        "retained_disk_backup_bytes=%zu",
        tag.c_str(), count, hostBackupBytes, diskBackupBytes);
    return count;
}

std::pair<size_t, size_t> CudaVirtualMemoryManager::backupBytes(std::string const& tag)
{
    std::lock_guard lock(mMutex);
    return backupBytesLocked(tag);
}

std::pair<size_t, size_t> CudaVirtualMemoryManager::backupBytesLocked(std::string const& tag) const
{
    size_t hostBackupBytes = 0;
    size_t diskBackupBytes = 0;
    auto const remaining = mEntries.equal_range(tag);
    for (auto it = remaining.first; it != remaining.second; ++it)
    {
        hostBackupBytes += it->second->second.mMemory.hostBackupBytes();
        diskBackupBytes += it->second->second.mMemory.diskBackupBytes();
    }
    return {hostBackupBytes, diskBackupBytes};
}

size_t CudaVirtualMemoryManager::materializeWithTag(std::string const& tag)
{
    std::unique_lock lock(mMutex);

    auto [begin, end] = mEntries.equal_range(tag);
    std::vector<PointerMemoryMap::iterator> restored;
    restored.reserve(std::distance(begin, end));

    auto it = begin;

    try
    {
        for (; it != end; ++it)
        {
            auto& memory = it->second->second.mMemory;
            if (memory.status() == CUDAVirtualMemoryChunk::RELEASED)
            {
                memory.materialize();
                restored.push_back(it->second);
            }
        }
    }
    catch (...)
    {
        for (auto const& entry : restored)
        {
            auto const handle = entry->first;
            auto& memory = entry->second.mMemory;
            try
            {
                memory.release();
            }
            catch (std::exception& e)
            {
                addBadHandle(handle);
                unsafeRemove(handle);
                TLLM_LOG_ERROR("Additional exception thrown during rollback of materializeWithTag: %s", e.what());
            }
        }

        addBadHandle(it->second->first);
        unsafeRemove(it->second->first);

        throw;
    }
    return restored.size();
}

size_t CudaVirtualMemoryManager::releaseHostBackupsWithTag(std::string const& tag)
{
    std::vector<IBuffer::UniquePtr> backups;
    {
        std::unique_lock lock(mMutex);
        auto const [begin, end] = mEntries.equal_range(tag);
        for (auto it = begin; it != end; ++it)
        {
            auto const& memory = it->second->second.mMemory;
            TLLM_CHECK_WITH_INFO(memory.status() == CUDAVirtualMemoryChunk::MATERIALIZED,
                "Host backups can only be released after restoring all allocations for the tag");
        }
        for (auto it = begin; it != end; ++it)
        {
            it->second->second.mMemory.detachHostBackups(backups);
        }
    }
    // Pinned-memory deallocation can be slow; do not hold the shared manager lock.
    auto const count = backups.size();
    backups.clear();
    return count;
}

static_assert(sizeof(void*) == sizeof(CUdeviceptr));

static CUdeviceptr deviceptr_cast(void* ptr)
{
    CUdeviceptr ret{};
    std::memcpy(&ret, &ptr, sizeof(CUdeviceptr));
    return ret;
}

static void* deviceptr_cast(CUdeviceptr ptr)
{
    void* ret{};
    std::memcpy(&ret, &ptr, sizeof(CUdeviceptr));
    return ret;
}

size_t CUDAVirtualMemoryChunk::diskBackupBytes() const noexcept
{
    size_t bytes = 0;
#ifdef __linux__
    for (auto const& configurator : mConfigurators)
    {
        if (auto const* disk = dynamic_cast<DiskOffloadConfigurator const*>(configurator.get()))
        {
            bytes += disk->diskBackupBytes();
        }
    }
#endif
    return bytes;
}

namespace
{
#if defined(__linux__)
// The shared_ptr control block owns the DISK file for the same lifetime
// as the configuration, including allocators retained after their scope pops.
struct DiskConfigurationDeleter
{
    std::shared_ptr<DiskBackingFile> file;

    void operator()(CudaVirtualMemoryAllocator::Configuration* config) const noexcept
    {
        delete config;
    }
};
#endif
} // namespace

void CudaVirtualMemoryAllocator::allocate(Pointer* ptr, std::size_t n, int device) const
{
    CUdeviceptr address{};
    std::size_t const alignedSize = mConfig->aligned(n, device);
    TLLM_CU_CHECK(cuMemAddressReserve(&address, alignedSize, 0, {}, 0));

    bool allocated = false;
    ScopeGuard freeAddress{allocated,
        [&]() noexcept
        {
            if (auto const status = cuMemAddressFree(address, alignedSize); status != CUDA_SUCCESS)
            {
                TLLM_LOG_ERROR("Failed to free reserved address: CUDA error %d", static_cast<int>(status));
            }
        }};
    CUDAVirtualMemoryChunk::Configurators configurators;
    configurators.push_back(std::make_unique<UnicastConfigurator>(address, alignedSize,
        CUmemAccessDesc{CUmemLocation{CU_MEM_LOCATION_TYPE_DEVICE, {device}}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE}));

    switch (mConfig->mMode)
    {
    case NONE: break;
    case MEMSET:
        configurators.push_back(std::make_unique<MemsetConfigurator>(address, n, 0, mConfig->mBackStream->get()));
        break;
    case CPU:
        configurators.push_back(
            std::make_unique<OffloadConfigurator>(address, n, MemoryType::kCPU, mConfig->mBackStream->get()));
        break;
    case PINNED:
        configurators.push_back(
            std::make_unique<OffloadConfigurator>(address, n, MemoryType::kPINNED, mConfig->mBackStream->get()));
        break;
    case DISK:
#ifdef __linux__
    {
        auto const* disk = std::get_deleter<DiskConfigurationDeleter>(mConfig);
        TLLM_CHECK_WITH_INFO(disk && disk->file, "DISK requires sleep_config.disk_backup_dir");
        configurators.push_back(
            std::make_unique<DiskOffloadConfigurator>(address, n, disk->file, mConfig->mBackStream));
        break;
    }
#else
        TLLM_THROW("DISK backing requires Linux direct I/O");
#endif
    }

    mConfig->mManager.add(address, mConfig->mTag,
        std::make_unique<LocalCreator<>>(CUmemAllocationProp{CU_MEM_ALLOCATION_TYPE_PINNED, CU_MEM_HANDLE_TYPE_NONE,
                                             CUmemLocation{CU_MEM_LOCATION_TYPE_DEVICE, {device}}},
            alignedSize),
        std::move(configurators));

    allocated = true;
    *ptr = deviceptr_cast(address);
}

void CudaVirtualMemoryAllocator::deallocate(Pointer ptr, std::size_t n) const
{
    auto const address = deviceptr_cast(ptr);
    mConfig->mManager.remove(address);

    std::size_t const alignedSize = mConfig->aligned(n);
    TLLM_CU_CHECK_FREE_RESOURCE(cuMemAddressFree(address, alignedSize));
}

} // namespace tensorrt_llm::runtime

namespace tensorrt_llm::runtime
{

CudaVirtualMemoryManager& getVirtualMemoryManager()
{
    static CudaVirtualMemoryManager manager;
    return manager;
}

using AllocConf = CudaVirtualMemoryAllocator::Configuration;

AllocConf AllocConf::backgroundConfiguration{getVirtualMemoryManager(), "", NONE, nullptr, true};

static std::shared_mutex sConfMutex;
static std::shared_ptr<AllocConf> sCurrentConf{std::shared_ptr<AllocConf>{}, &AllocConf::backgroundConfiguration};
static std::vector<std::shared_ptr<AllocConf>> sConfStack;

CudaVirtualMemoryAllocator getVirtualMemoryAllocator()
{
    std::shared_lock lock(sConfMutex);
    return CudaVirtualMemoryAllocator{sCurrentConf};
}

void pushVirtualMemoryAllocator(
    std::string const& tag, CudaVirtualMemoryAllocator::RestoreMode mode, std::shared_ptr<CudaStream> backStream)
{
    pushVirtualMemoryAllocator(tag, mode, std::move(backStream), {});
}

void pushVirtualMemoryAllocator(std::string const& tag, CudaVirtualMemoryAllocator::RestoreMode mode,
    std::shared_ptr<CudaStream> backStream, std::string diskDirectory)
{
    std::shared_ptr<AllocConf> config;
    if (mode == CudaVirtualMemoryAllocator::DISK || !diskDirectory.empty())
    {
#if defined(__linux__)
        try
        {
            auto file = DiskBackingFile::acquire(diskDirectory);
            config
                = std::shared_ptr<AllocConf>{new AllocConf(getVirtualMemoryManager(), tag, mode, std::move(backStream)),
                    DiskConfigurationDeleter{std::move(file)}};
        }
        catch (common::TllmException const& error)
        {
            TLLM_THROW("Cannot use sleep_config.disk_backup_dir '%s': %s", diskDirectory.c_str(), error.what());
        }
#else
        TLLM_THROW("sleep_config.disk_backup_dir requires Linux direct I/O");
#endif
    }
    else
    {
        config = std::make_shared<AllocConf>(getVirtualMemoryManager(), tag, mode, std::move(backStream));
    }
    std::unique_lock lock(sConfMutex);
    sCurrentConf.swap(sConfStack.emplace_back(std::move(config)));
}

void popVirtualMemoryAllocator()
{
    std::unique_lock lock(sConfMutex);
    TLLM_CHECK_WITH_INFO(!sConfStack.empty(), "popVirtualMemoryAllocator called with empty stack");
    sCurrentConf.swap(sConfStack.back());
    sConfStack.pop_back();
}

} // namespace tensorrt_llm::runtime
