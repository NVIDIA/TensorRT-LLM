// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// This experiment requires the rc8 KV allocator ABI.
// The worker's image and installed libraries stay unchanged.
#include <cstddef>
#include <cstdint>
#include <dlfcn.h>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

namespace
{
void* loadedLibrary(char const* name)
{
    void* library = dlopen(name, RTLD_LAZY | RTLD_NOLOAD);
    if (!library)
    {
        throw std::runtime_error(name);
    }
    return library;
}
} // namespace

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{
enum class CacheTier : int;

std::size_t tierAllocationGranularity(CacheTier tier, std::size_t quota)
{
    if (static_cast<int>(tier) == 0 && quota >= (16ULL << 30))
    {
        return K31_CHUNK_MIB * (1ULL << 20);
    }
    static auto const original = []
    {
        void* library = loadedLibrary("libtensorrt_llm.so");
        auto fn = reinterpret_cast<decltype(&tierAllocationGranularity)>(dlsym(library,
            "_ZN12tensorrt_llm13batch_manager19kv_cache_manager_v225tierAllocationGranularityENS1_9CacheTierEm"));
        if (!fn || fn == &tierAllocationGranularity)
        {
            throw std::runtime_error("rc8 cache allocation policy missing");
        }
        return fn;
    }();
    return original(tier, quota);
}
} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2

// Scope aliasing to rc8's KV allocator on the thread waking the second
// layout. The native destructor owns one reference for each VA mapping.
namespace
{
thread_local std::uintptr_t const* sources{};
thread_local std::size_t count{}, used{};
} // namespace

extern "C" void k31_begin(std::uintptr_t const* addresses, std::size_t n)
{
    sources = addresses;
    count = n;
    used = 0;
}

extern "C" std::size_t k31_end()
{
    sources = nullptr;
    count = 0;
    return used;
}

// rc8 PhysMemWrapper holds a single CUmemGenericAllocationHandle.
extern "C" void k31_construct(unsigned long long* handle, std::size_t bytes, void const* prop) asm(
    "_ZN12tensorrt_llm13batch_manager19kv_cache_manager_v214PhysMemWrapperC1EmRK22CUmemAllocationProp_st");

extern "C" void k31_construct(unsigned long long* handle, std::size_t bytes, void const* prop)
{
    if (used < count && bytes == K31_CHUNK_MIB * (1ULL << 20))
    {
        using Retain = int (*)(unsigned long long*, void*);
        static auto const retain
            = reinterpret_cast<Retain>(dlsym(loadedLibrary("libcuda.so.1"), "cuMemRetainAllocationHandle"));
        if (!retain || retain(handle, reinterpret_cast<void*>(sources[used])) != 0)
        {
            throw std::runtime_error("cannot retain DEP KV allocation");
        }
        ++used;
        return;
    }
    static auto const original = reinterpret_cast<decltype(&k31_construct)>(dlsym(loadedLibrary("libtensorrt_llm.so"),
        "_ZN12tensorrt_llm13batch_manager19kv_cache_manager_v214PhysMemWrapperC1EmRK22CUmemAllocationProp_st"));
    if (!original || original == &k31_construct)
    {
        throw std::runtime_error("rc8 physical KV allocator missing");
    }
    original(handle, bytes, prop);
}

// Back the prefill host tier with private, per-process memfds so that the
// released second view can map the same pages before it is re-registered.
namespace
{
std::mutex& hostMutex()
{
    static std::mutex lock;
    return lock;
}

int hostFd = -1;
} // namespace

extern "C" void k31_host(int fd)
{
    std::lock_guard<std::mutex> lock(hostMutex());
    hostFd = fd;
}

namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
{
std::uintptr_t hostMmap(std::size_t size)
{
    std::lock_guard<std::mutex> lock(hostMutex());
    if (hostFd < 0)
    {
        static auto const original = reinterpret_cast<decltype(&hostMmap)>(dlsym(
            loadedLibrary("libtensorrt_llm.so"), "_ZN12tensorrt_llm13batch_manager19kv_cache_manager_v28hostMmapEm"));
        if (!original || original == &hostMmap)
        {
            throw std::runtime_error("rc8 host allocator missing");
        }
        return original(size);
    }
    auto const offset = lseek(hostFd, 0, SEEK_END);
    if (offset < 0 || ftruncate(hostFd, offset + size) != 0)
    {
        throw std::runtime_error("failed to reserve host KV space");
    }
    auto* ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE, hostFd, offset);
    if (ptr == MAP_FAILED)
    {
        throw std::runtime_error("failed to map host KV space");
    }
    return reinterpret_cast<std::uintptr_t>(ptr);
}
} // namespace tensorrt_llm::batch_manager::kv_cache_manager_v2
