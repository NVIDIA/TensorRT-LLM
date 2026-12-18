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

// Mount a caller-owned range of GPU memory into a Mooncake store pool as one more segment of an
// existing MooncakeDistributedStore, without rebuilding the Mooncake wheel. JIT-built by
// ../device_segment.py with the system C++ compiler against Python.h and cuda.h only; it links
// against neither store.so nor libcuda: both are already loaded in the process and every function
// is looked up with dlsym, so a missing symbol is a clear error rather than an ImportError.
//
// Two halves:
//
//   Store half (bind_store / client_info / mount / unmount). The wheel's Python API cannot mount a
//   raw pointer, but its C++ client can: mooncake::Client::MountSegmentAndGetId(ptr, size, protocol,
//   location) registers the range with the store's own transfer engine (remote_accessible, so the
//   RDMA transport exports a dma_buf for device memory and imports it into every NIC) and mounts it
//   at the master under the store's own segment name. This file reaches that Client through the
//   capsule MooncakeDistributedStore._get_pyclient_capsule() returns (an "Internal use" accessor the
//   wheel's EngramStore/BufferPool rely on) and calls the exported member functions.
//
//   CUDA half (cuda_*): the allocations a segment can be made of (cuMemAlloc, or cuMemCreate with
//   gpuDirectRDMACapable, optionally with a FABRIC handle), and the checks that predict whether the
//   transfer engine can register a range: the pointer attributes and a dma_buf export done exactly
//   the way Mooncake's RdmaContext::exportDmabuf does it.
//
// ABI assumptions, each checked against the mooncake_transfer_engine_cuda13 0.3.13 wheel's store.so
// (upstream tag v0.3.13, commit e5598b0) by reading its disassembly, and re-checked at run time where
// a check is possible:
//
//   A1 libstdc++ with the C++11 std::string ABI (the exported names carry std::__cxx11). #error below.
//   A2 Itanium C++ ABI on AArch64 / x86-64: a non-virtual member function is called like a free
//      function whose first argument is `this`; a result returned in memory goes through x8 (AArch64)
//      or a hidden pointer ahead of `this` (x86-64) either way, so calling the dlsym'd address through
//      a free-function pointer is exact.
//   A3 tl::expected<std::pair<uint64_t, uint64_t>, mooncake::ErrorCode> is 24 bytes: the UUID (or the
//      int32 error) at 0 and has_value at 16; returned in memory. Seen in Client::MountSegment, which
//      calls MountSegmentAndGetId with x8 = sp+0x18 and tests the byte at sp+0x28.
//   A4 tl::expected<void, mooncake::ErrorCode> is 8 bytes: the int32 error at 0 and has_value at 4,
//      returned in x0. Seen in the epilogue of Client::MountSegment (str w1,[sp,#16]; strb w0,[sp,#20];
//      ldr x0,[sp,#16]; ret).
//   A5 mooncake::PyClient is polymorphic and its first data member is std::shared_ptr<Client> client_,
//      so the Client* sits right after the vptr. Seen in RealClient::getSize_internal (ldr x0,[x0,#8];
//      cbz x0; bl Client::Query). Run-time check: the object behind the capsule has the dynamic type
//      mooncake::RealClient and the pointer read at +8 has the dynamic type mooncake::Client (both
//      compared with the typeinfo objects store.so exports), and offset-to-top is 0 for both.
//   A6 The capsule is named "mooncake.PyClient.shared_ptr" and holds a heap std::shared_ptr<PyClient>*,
//      whose first word is the PyClient* (libstdc++'s __shared_ptr keeps _M_ptr first).

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cuda.h>
#include <dlfcn.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <unordered_map>

#if !defined(__aarch64__) && !defined(__x86_64__)
#error "device_segment.cpp assumes the Itanium C++ ABI on AArch64 or x86-64"
#endif
#if !defined(__GLIBCXX__) || !_GLIBCXX_USE_CXX11_ABI
#error "device_segment.cpp must use libstdc++ with the C++11 std::string ABI, like the Mooncake wheel"
#endif

namespace
{

constexpr int kAbiVersion = 1;

// ---------------------------------------------------------------------------------------------------
// Store half
// ---------------------------------------------------------------------------------------------------

constexpr char const* kCapsuleName = "mooncake.PyClient.shared_ptr";
constexpr char const* kSymMountAndGetId
    = "_ZN8mooncake6Client20MountSegmentAndGetIdEPKvmRKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEESA_";
constexpr char const* kSymUnmount = "_ZN8mooncake6Client14UnmountSegmentEPKvm";
constexpr char const* kSymRealClientTypeinfo = "_ZTIN8mooncake10RealClientE";
constexpr char const* kSymClientTypeinfo = "_ZTIN8mooncake6ClientE";
constexpr char const* kRealClientTypeName = "N8mooncake10RealClientE";
constexpr char const* kClientTypeName = "N8mooncake6ClientE";
constexpr std::size_t kClientOffsetInPyClient = sizeof(void*); // A5: right after the vptr

// unmount() results that are not a mooncake::ErrorCode (those are <= 0).
constexpr int kStatusStoreClosed = 1;    // PyClient::client_ is null: close()/tearDownAll destroyed the Client
constexpr int kStatusClientReplaced = 2; // a different Client than the one that mounted: same consequence

struct Uuid
{
    std::uint64_t first;
    std::uint64_t second;
};

// A3: tl::expected<UUID, mooncake::ErrorCode>.
struct ExpectedUuid
{
    union
    {
        Uuid value;
        std::int32_t error;
    } u;

    bool has_value;
};

static_assert(sizeof(ExpectedUuid) == 24, "tl::expected<UUID, ErrorCode> mirror must be 24 bytes");
static_assert(offsetof(ExpectedUuid, has_value) == 16, "has_value must sit at byte 16");
static_assert(std::is_trivially_copyable<ExpectedUuid>::value, "mirror must be trivially copyable");

// A4: tl::expected<void, mooncake::ErrorCode>.
struct ExpectedVoid
{
    std::int32_t error;
    bool has_value;
};

static_assert(sizeof(ExpectedVoid) == 8, "tl::expected<void, ErrorCode> mirror must be 8 bytes");
static_assert(offsetof(ExpectedVoid, has_value) == 4, "has_value must sit at byte 4");
static_assert(std::is_trivially_copyable<ExpectedVoid>::value, "mirror must be trivially copyable");

// A2: Client::MountSegmentAndGetId(const void*, size_t, const std::string&, const std::string&) and
// Client::UnmountSegment(const void*, size_t), called with `this` as the first argument.
using MountAndGetIdFn = ExpectedUuid (*)(void*, void const*, std::size_t, std::string const&, std::string const&);
using UnmountFn = ExpectedVoid (*)(void*, void const*, std::size_t);

struct StoreSymbols
{
    void* library = nullptr;
    MountAndGetIdFn mount = nullptr;
    UnmountFn unmount = nullptr;
    void const* real_client_typeinfo = nullptr;
    void const* client_typeinfo = nullptr;
    std::string path;
};

std::mutex gStoreMutex;
StoreSymbols gStore;

PyObject* raise(PyObject* type, std::string const& message)
{
    PyErr_SetString(type, message.c_str());
    return nullptr;
}

std::string hex(void const* p)
{
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(p)));
    return buf;
}

// Itanium ABI: vptr[-1] is the std::type_info*, vptr[-2] the offset-to-top.
std::type_info const* dynamicTypeinfo(void const* object, std::ptrdiff_t* offsetToTop)
{
    auto const* vptr = *reinterpret_cast<std::intptr_t const* const*>(object);
    if (vptr == nullptr)
    {
        return nullptr;
    }
    *offsetToTop = static_cast<std::ptrdiff_t>(vptr[-2]);
    return reinterpret_cast<std::type_info const*>(vptr[-1]);
}

bool hasDynamicType(void const* object, void const* expectedTypeinfo, char const* expectedName, std::string const& what,
    std::string* error)
{
    std::ptrdiff_t offsetToTop = 0;
    std::type_info const* typeinfo = dynamicTypeinfo(object, &offsetToTop);
    if (typeinfo == nullptr)
    {
        *error = what + " at " + hex(object) + " has a null vptr";
        return false;
    }
    char const* name = typeinfo->name();
    bool const sameType = typeinfo == expectedTypeinfo || (name != nullptr && std::strcmp(name, expectedName) == 0);
    if (!sameType || offsetToTop != 0)
    {
        *error = what + " at " + hex(object) + " has dynamic type " + (name ? name : "<null>") + " (offset-to-top "
            + std::to_string(offsetToTop) + "), expected " + expectedName + " (offset-to-top 0)";
        return false;
    }
    return true;
}

bool storeBound()
{
    std::lock_guard<std::mutex> lock(gStoreMutex);
    return gStore.mount != nullptr;
}

// Resolves the capsule to (PyClient*, Client*). Client* is null when the store was closed or never set
// up. Returns false with a Python exception set when the capsule or the object layout is not what A5/A6
// describe.
bool resolveClient(PyObject* capsule, void** pyclient, void** client)
{
    if (!storeBound())
    {
        raise(PyExc_RuntimeError, "bind_store() has not been called");
        return false;
    }
    if (!PyCapsule_IsValid(capsule, kCapsuleName))
    {
        raise(PyExc_TypeError,
            std::string("expected the capsule named '") + kCapsuleName
                + "' that MooncakeDistributedStore._get_pyclient_capsule() returns");
        return false;
    }
    auto* sharedPtr = static_cast<void* const*>(PyCapsule_GetPointer(capsule, kCapsuleName));
    if (sharedPtr == nullptr || sharedPtr[0] == nullptr)
    {
        raise(PyExc_RuntimeError, "the store capsule holds a null PyClient");
        return false;
    }
    std::string error;
    if (!hasDynamicType(sharedPtr[0], gStore.real_client_typeinfo, kRealClientTypeName, "the store's PyClient", &error))
    {
        raise(PyExc_RuntimeError,
            error + "; only a store set up with setup() (a RealClient, not a DummyClient) can mount memory");
        return false;
    }
    void* clientPtr = *reinterpret_cast<void* const*>(static_cast<char const*>(sharedPtr[0]) + kClientOffsetInPyClient);
    if (clientPtr != nullptr
        && !hasDynamicType(clientPtr, gStore.client_typeinfo, kClientTypeName, "RealClient::client_", &error))
    {
        raise(PyExc_RuntimeError,
            error + "; the PyClient layout differs from Mooncake v0.3.13 (client_ right after the vptr)");
        return false;
    }
    *pyclient = sharedPtr[0];
    *client = clientPtr;
    return true;
}

PyObject* bindStore(PyObject*, PyObject* args)
{
    char const* path = nullptr;
    if (!PyArg_ParseTuple(args, "s", &path))
    {
        return nullptr;
    }
    void* library = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
    if (library == nullptr)
    {
        char const* reason = dlerror();
        return raise(PyExc_RuntimeError,
            std::string("Mooncake's store.so at ") + path
                + " is not loaded in this process; import mooncake.store first (" + (reason ? reason : "") + ")");
    }
    StoreSymbols symbols;
    symbols.library = library;
    symbols.path = path;

    struct Want
    {
        char const* name;
        void** slot;
    };

    void* mount = nullptr;
    void* unmount = nullptr;
    void* realClientTypeinfo = nullptr;
    void* clientTypeinfo = nullptr;
    Want const wants[] = {{kSymMountAndGetId, &mount}, {kSymUnmount, &unmount},
        {kSymRealClientTypeinfo, &realClientTypeinfo}, {kSymClientTypeinfo, &clientTypeinfo}};
    std::string missing;
    for (auto const& want : wants)
    {
        dlerror();
        *want.slot = dlsym(library, want.name);
        if (*want.slot == nullptr)
        {
            missing += std::string(missing.empty() ? "" : ", ") + want.name;
        }
    }
    if (!missing.empty())
    {
        dlclose(library);
        return raise(PyExc_RuntimeError,
            std::string("Mooncake's store.so at ") + path + " does not export " + missing
                + "; this Mooncake build is not one device_segment supports");
    }
    symbols.mount = reinterpret_cast<MountAndGetIdFn>(mount);
    symbols.unmount = reinterpret_cast<UnmountFn>(unmount);
    symbols.real_client_typeinfo = realClientTypeinfo;
    symbols.client_typeinfo = clientTypeinfo;
    {
        std::lock_guard<std::mutex> lock(gStoreMutex);
        if (gStore.library != nullptr)
        {
            dlclose(gStore.library); // drop the previous RTLD_NOLOAD reference; store.so itself stays loaded
        }
        gStore = symbols;
    }
    return Py_BuildValue("{s:s,s:K,s:K,s:K,s:K}", "path", path, "mount_and_get_id",
        static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(mount)), "unmount",
        static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(unmount)), "real_client_typeinfo",
        static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(realClientTypeinfo)), "client_typeinfo",
        static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(clientTypeinfo)));
}

PyObject* clientInfo(PyObject*, PyObject* args)
{
    PyObject* capsule = nullptr;
    if (!PyArg_ParseTuple(args, "O", &capsule))
    {
        return nullptr;
    }
    void* pyclient = nullptr;
    void* client = nullptr;
    if (!resolveClient(capsule, &pyclient, &client))
    {
        return nullptr;
    }
    return Py_BuildValue("{s:K,s:K}", "pyclient",
        static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(pyclient)), "client",
        static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(client)));
}

// mount(capsule, ptr, size, protocol, location) -> (status, client, uuid_first, uuid_second)
// status is 0 or a mooncake::ErrorCode (negative).
PyObject* mount(PyObject*, PyObject* args)
{
    PyObject* capsule = nullptr;
    unsigned long long ptr = 0;
    unsigned long long size = 0;
    char const* protocol = nullptr;
    char const* location = nullptr;
    if (!PyArg_ParseTuple(args, "OKKss", &capsule, &ptr, &size, &protocol, &location))
    {
        return nullptr;
    }
    void* pyclient = nullptr;
    void* client = nullptr;
    if (!resolveClient(capsule, &pyclient, &client))
    {
        return nullptr;
    }
    if (client == nullptr)
    {
        return raise(PyExc_RuntimeError, "the store has no client: setup() did not succeed or close() was called");
    }
    MountAndGetIdFn fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(gStoreMutex);
        fn = gStore.mount;
    }
    std::string const protocolString(protocol);
    std::string const locationString(location);
    ExpectedUuid result{};
    std::string exception;
    Py_BEGIN_ALLOW_THREADS;
    try
    {
        result = fn(client, reinterpret_cast<void const*>(static_cast<std::uintptr_t>(ptr)),
            static_cast<std::size_t>(size), protocolString, locationString);
    }
    catch (std::exception const& e)
    {
        exception = e.what();
    }
    catch (...)
    {
        exception = "unknown C++ exception";
    }
    Py_END_ALLOW_THREADS;
    if (!exception.empty())
    {
        return raise(PyExc_RuntimeError, "Client::MountSegmentAndGetId threw: " + exception);
    }
    auto const clientAddress = static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(client));
    if (!result.has_value)
    {
        return Py_BuildValue("(iKKK)", static_cast<int>(result.u.error), clientAddress, 0ULL, 0ULL);
    }
    return Py_BuildValue("(iKKK)", 0, clientAddress, static_cast<unsigned long long>(result.u.value.first),
        static_cast<unsigned long long>(result.u.value.second));
}

// unmount(capsule, client, ptr, size) -> status: 0, kStatusStoreClosed, kStatusClientReplaced, or a
// mooncake::ErrorCode (negative).
PyObject* unmount(PyObject*, PyObject* args)
{
    PyObject* capsule = nullptr;
    unsigned long long expectedClient = 0;
    unsigned long long ptr = 0;
    unsigned long long size = 0;
    if (!PyArg_ParseTuple(args, "OKKK", &capsule, &expectedClient, &ptr, &size))
    {
        return nullptr;
    }
    void* pyclient = nullptr;
    void* client = nullptr;
    if (!resolveClient(capsule, &pyclient, &client))
    {
        return nullptr;
    }
    if (client == nullptr)
    {
        return PyLong_FromLong(kStatusStoreClosed);
    }
    if (reinterpret_cast<std::uintptr_t>(client) != expectedClient)
    {
        return PyLong_FromLong(kStatusClientReplaced);
    }
    UnmountFn fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(gStoreMutex);
        fn = gStore.unmount;
    }
    ExpectedVoid result{};
    std::string exception;
    Py_BEGIN_ALLOW_THREADS;
    try
    {
        result = fn(
            client, reinterpret_cast<void const*>(static_cast<std::uintptr_t>(ptr)), static_cast<std::size_t>(size));
    }
    catch (std::exception const& e)
    {
        exception = e.what();
    }
    catch (...)
    {
        exception = "unknown C++ exception";
    }
    Py_END_ALLOW_THREADS;
    if (!exception.empty())
    {
        return raise(PyExc_RuntimeError, "Client::UnmountSegment threw: " + exception);
    }
    return PyLong_FromLong(result.has_value ? 0 : static_cast<long>(result.error));
}

// ---------------------------------------------------------------------------------------------------
// CUDA half (driver API through dlsym; cuda.h supplies the types and the versioned entry-point names)
// ---------------------------------------------------------------------------------------------------

#define DEVSEG_STR2(x) #x
#define DEVSEG_STR(x) DEVSEG_STR2(x)

struct Driver
{
    bool loaded = false;
    std::string error;
    decltype(&cuInit) Init = nullptr;
    decltype(&cuDriverGetVersion) DriverGetVersion = nullptr;
    decltype(&cuGetErrorName) GetErrorName = nullptr;
    decltype(&cuGetErrorString) GetErrorString = nullptr;
    decltype(&cuDeviceGetCount) DeviceGetCount = nullptr;
    decltype(&cuDeviceGet) DeviceGet = nullptr;
    decltype(&cuDeviceGetAttribute) DeviceGetAttribute = nullptr;
    decltype(&cuDeviceGetPCIBusId) DeviceGetPCIBusId = nullptr;
    decltype(&cuDevicePrimaryCtxRetain) DevicePrimaryCtxRetain = nullptr;
    decltype(&cuCtxSetCurrent) CtxSetCurrent = nullptr;
    decltype(&cuMemAlloc) MemAlloc = nullptr;
    decltype(&cuMemFree) MemFree = nullptr;
    decltype(&cuMemsetD8) MemsetD8 = nullptr;
    decltype(&cuMemcpyHtoD) MemcpyHtoD = nullptr;
    decltype(&cuMemcpyDtoH) MemcpyDtoH = nullptr;
    decltype(&cuStreamSynchronize) StreamSynchronize = nullptr;
    decltype(&cuPointerGetAttribute) PointerGetAttribute = nullptr;
    decltype(&cuMemGetAddressRange) MemGetAddressRange = nullptr;
    decltype(&cuMemGetHandleForAddressRange) MemGetHandleForAddressRange = nullptr;
    decltype(&cuMemGetAllocationGranularity) MemGetAllocationGranularity = nullptr;
    decltype(&cuMemCreate) MemCreate = nullptr;
    decltype(&cuMemAddressReserve) MemAddressReserve = nullptr;
    decltype(&cuMemMap) MemMap = nullptr;
    decltype(&cuMemSetAccess) MemSetAccess = nullptr;
    decltype(&cuMemUnmap) MemUnmap = nullptr;
    decltype(&cuMemRelease) MemRelease = nullptr;
    decltype(&cuMemAddressFree) MemAddressFree = nullptr;
};

std::once_flag gDriverOnce;
Driver gDriver;

void loadDriver()
{
    Driver d;
    void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (lib == nullptr)
    {
        lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    }
    if (lib == nullptr)
    {
        char const* reason = dlerror();
        d.error = std::string("cannot load libcuda.so.1: ") + (reason ? reason : "");
        gDriver = d;
        return;
    }
    std::string missing;
#define DEVSEG_LOAD(field, fn)                                                                                         \
    do                                                                                                                 \
    {                                                                                                                  \
        d.field = reinterpret_cast<decltype(&fn)>(dlsym(lib, DEVSEG_STR(fn)));                                         \
        if (d.field == nullptr)                                                                                        \
        {                                                                                                              \
            missing += std::string(missing.empty() ? "" : ", ") + DEVSEG_STR(fn);                                      \
        }                                                                                                              \
    } while (0)
    DEVSEG_LOAD(Init, cuInit);
    DEVSEG_LOAD(DriverGetVersion, cuDriverGetVersion);
    DEVSEG_LOAD(GetErrorName, cuGetErrorName);
    DEVSEG_LOAD(GetErrorString, cuGetErrorString);
    DEVSEG_LOAD(DeviceGetCount, cuDeviceGetCount);
    DEVSEG_LOAD(DeviceGet, cuDeviceGet);
    DEVSEG_LOAD(DeviceGetAttribute, cuDeviceGetAttribute);
    DEVSEG_LOAD(DeviceGetPCIBusId, cuDeviceGetPCIBusId);
    DEVSEG_LOAD(DevicePrimaryCtxRetain, cuDevicePrimaryCtxRetain);
    DEVSEG_LOAD(CtxSetCurrent, cuCtxSetCurrent);
    DEVSEG_LOAD(MemAlloc, cuMemAlloc);
    DEVSEG_LOAD(MemFree, cuMemFree);
    DEVSEG_LOAD(MemsetD8, cuMemsetD8);
    DEVSEG_LOAD(MemcpyHtoD, cuMemcpyHtoD);
    DEVSEG_LOAD(MemcpyDtoH, cuMemcpyDtoH);
    DEVSEG_LOAD(StreamSynchronize, cuStreamSynchronize);
    DEVSEG_LOAD(PointerGetAttribute, cuPointerGetAttribute);
    DEVSEG_LOAD(MemGetAddressRange, cuMemGetAddressRange);
    DEVSEG_LOAD(MemGetHandleForAddressRange, cuMemGetHandleForAddressRange);
    DEVSEG_LOAD(MemGetAllocationGranularity, cuMemGetAllocationGranularity);
    DEVSEG_LOAD(MemCreate, cuMemCreate);
    DEVSEG_LOAD(MemAddressReserve, cuMemAddressReserve);
    DEVSEG_LOAD(MemMap, cuMemMap);
    DEVSEG_LOAD(MemSetAccess, cuMemSetAccess);
    DEVSEG_LOAD(MemUnmap, cuMemUnmap);
    DEVSEG_LOAD(MemRelease, cuMemRelease);
    DEVSEG_LOAD(MemAddressFree, cuMemAddressFree);
#undef DEVSEG_LOAD
    if (!missing.empty())
    {
        d.error = "libcuda.so.1 does not export " + missing;
        gDriver = d;
        return;
    }
    CUresult const rc = d.Init(0);
    if (rc != CUDA_SUCCESS)
    {
        d.error = "cuInit failed with CUresult " + std::to_string(static_cast<int>(rc));
        gDriver = d;
        return;
    }
    d.loaded = true;
    gDriver = d;
}

Driver const* driver()
{
    std::call_once(gDriverOnce, loadDriver);
    if (!gDriver.loaded)
    {
        raise(PyExc_RuntimeError, gDriver.error);
        return nullptr;
    }
    return &gDriver;
}

std::string describe(Driver const* d, CUresult rc)
{
    char const* name = nullptr;
    char const* text = nullptr;
    d->GetErrorName(rc, &name);
    d->GetErrorString(rc, &text);
    return std::string(name ? name : "CUDA_ERROR_?") + " (" + std::to_string(static_cast<int>(rc))
        + "): " + (text ? text : "");
}

PyObject* raiseCuda(Driver const* d, char const* what, CUresult rc)
{
    return raise(PyExc_RuntimeError, std::string(what) + " failed: " + describe(d, rc));
}

std::mutex gCtxMutex;
std::unordered_map<int, CUcontext> gPrimaryContexts;

// Makes device `ordinal`'s primary context (the one the CUDA runtime and torch use) current on this thread.
CUresult setDevice(Driver const* d, int ordinal)
{
    CUcontext ctx = nullptr;
    {
        std::lock_guard<std::mutex> lock(gCtxMutex);
        auto it = gPrimaryContexts.find(ordinal);
        if (it == gPrimaryContexts.end())
        {
            CUdevice device = 0;
            CUresult rc = d->DeviceGet(&device, ordinal);
            if (rc != CUDA_SUCCESS)
            {
                return rc;
            }
            rc = d->DevicePrimaryCtxRetain(&ctx, device);
            if (rc != CUDA_SUCCESS)
            {
                return rc;
            }
            gPrimaryContexts.emplace(ordinal, ctx);
        }
        else
        {
            ctx = it->second;
        }
    }
    return d->CtxSetCurrent(ctx);
}

constexpr int kAllocCuMemAlloc = 0;
constexpr int kAllocVmm = 1;
constexpr int kAllocVmmFabric = 2;

struct Allocation
{
    int device;
    int kind;
    CUdeviceptr base;  // what cuMemFree / cuMemAddressFree take
    std::size_t bytes; // what was reserved / allocated at base
    CUmemGenericAllocationHandle handle;
};

std::mutex gAllocMutex;
std::unordered_map<std::uintptr_t, Allocation> gAllocations; // keyed by the pointer handed out

PyObject* cudaDeviceCount(PyObject*, PyObject*)
{
    Driver const* d = driver();
    if (d == nullptr)
    {
        return nullptr;
    }
    int count = 0;
    CUresult rc = d->DeviceGetCount(&count);
    if (rc != CUDA_SUCCESS)
    {
        return raiseCuda(d, "cuDeviceGetCount", rc);
    }
    return PyLong_FromLong(count);
}

PyObject* cudaDeviceInfo(PyObject*, PyObject* args)
{
    int ordinal = 0;
    if (!PyArg_ParseTuple(args, "i", &ordinal))
    {
        return nullptr;
    }
    Driver const* d = driver();
    if (d == nullptr)
    {
        return nullptr;
    }
    CUdevice device = 0;
    CUresult rc = d->DeviceGet(&device, ordinal);
    if (rc != CUDA_SUCCESS)
    {
        return raiseCuda(d, "cuDeviceGet", rc);
    }
    int driverVersion = 0;
    d->DriverGetVersion(&driverVersion);
    char busId[64] = {0};
    d->DeviceGetPCIBusId(busId, sizeof(busId), device);
    PyObject* info = PyDict_New();
    if (info == nullptr)
    {
        return nullptr;
    }
    auto put = [&](char const* key, PyObject* value)
    {
        if (value != nullptr)
        {
            PyDict_SetItemString(info, key, value);
            Py_DECREF(value);
        }
    };
    put("ordinal", PyLong_FromLong(ordinal));
    put("driver_version", PyLong_FromLong(driverVersion));
    put("pci_bus_id", PyUnicode_FromString(busId));

    struct Attr
    {
        char const* name;
        CUdevice_attribute attribute;
    };

    Attr const attrs[] = {
        {"dma_buf_supported", CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED},
        {"gpu_direct_rdma_supported", CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED},
        {"gpu_direct_rdma_with_cuda_vmm_supported", CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED},
        {"gpu_direct_rdma_flush_writes_options", CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS},
        {"gpu_direct_rdma_writes_ordering", CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING},
        {"virtual_memory_management_supported", CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED},
        {"handle_type_fabric_supported", CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED},
        {"unified_addressing", CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING},
        {"pageable_memory_access", CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS},
        {"host_native_atomic_supported", CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED},
        {"numa_id", CU_DEVICE_ATTRIBUTE_NUMA_ID},
        {"host_numa_id", CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID},
    };
    for (auto const& attr : attrs)
    {
        int value = 0;
        CUresult const arc = d->DeviceGetAttribute(&value, attr.attribute, device);
        if (arc == CUDA_SUCCESS)
        {
            put(attr.name, PyLong_FromLong(value));
        }
        else
        {
            put(attr.name, PyUnicode_FromString(describe(d, arc).c_str()));
        }
    }
    return info;
}

// cuda_alloc(size, device, kind, alignment) -> (ptr, size). The returned range is `alignment`-aligned (a
// power of two; 0 = no requirement) and, for the VMM kinds, rounded up to the allocation granularity.
PyObject* cudaAlloc(PyObject*, PyObject* args)
{
    unsigned long long size = 0;
    int ordinal = 0;
    int kind = 0;
    unsigned long long alignment = 0;
    if (!PyArg_ParseTuple(args, "KiiK", &size, &ordinal, &kind, &alignment))
    {
        return nullptr;
    }
    if (size == 0)
    {
        return raise(PyExc_ValueError, "size must be > 0");
    }
    if (alignment != 0 && (alignment & (alignment - 1)) != 0)
    {
        return raise(PyExc_ValueError, "alignment must be a power of two");
    }
    if (kind != kAllocCuMemAlloc && kind != kAllocVmm && kind != kAllocVmmFabric)
    {
        return raise(PyExc_ValueError, "unknown allocation kind");
    }
    Driver const* d = driver();
    if (d == nullptr)
    {
        return nullptr;
    }
    Allocation alloc{ordinal, kind, 0, 0, 0};
    std::uintptr_t ptr = 0;
    std::size_t bytes = static_cast<std::size_t>(size);
    std::string failure;
    CUresult rc = CUDA_SUCCESS;
    Py_BEGIN_ALLOW_THREADS;
    rc = setDevice(d, ordinal);
    if (rc != CUDA_SUCCESS)
    {
        failure = "cuDevicePrimaryCtxRetain/cuCtxSetCurrent";
    }
    else if (kind == kAllocCuMemAlloc)
    {
        CUdeviceptr base = 0;
        rc = d->MemAlloc(&base, bytes);
        if (rc == CUDA_SUCCESS && alignment != 0 && base % alignment != 0)
        {
            d->MemFree(base);
            rc = d->MemAlloc(&base, bytes + alignment);
            if (rc == CUDA_SUCCESS)
            {
                ptr = (static_cast<std::uintptr_t>(base) + alignment - 1) & ~static_cast<std::uintptr_t>(alignment - 1);
                alloc.base = base;
                alloc.bytes = bytes + alignment;
            }
        }
        else if (rc == CUDA_SUCCESS)
        {
            ptr = static_cast<std::uintptr_t>(base);
            alloc.base = base;
            alloc.bytes = bytes;
        }
        if (rc != CUDA_SUCCESS)
        {
            failure = "cuMemAlloc";
        }
    }
    else
    {
        CUmemAllocationProp prop;
        std::memset(&prop, 0, sizeof(prop));
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = ordinal;
        prop.requestedHandleTypes = kind == kAllocVmmFabric ? CU_MEM_HANDLE_TYPE_FABRIC : CU_MEM_HANDLE_TYPE_NONE;
        prop.allocFlags.gpuDirectRDMACapable = 1;
        std::size_t granularity = 0;
        rc = d->MemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
        if (rc != CUDA_SUCCESS)
        {
            failure = "cuMemGetAllocationGranularity";
        }
        else
        {
            bytes = (bytes + granularity - 1) / granularity * granularity;
            std::size_t const vaAlignment = alignment > granularity ? static_cast<std::size_t>(alignment) : granularity;
            CUmemGenericAllocationHandle handle = 0;
            rc = d->MemCreate(&handle, bytes, &prop, 0);
            if (rc != CUDA_SUCCESS)
            {
                failure = "cuMemCreate";
            }
            else
            {
                CUdeviceptr va = 0;
                rc = d->MemAddressReserve(&va, bytes, vaAlignment, 0, 0);
                if (rc != CUDA_SUCCESS)
                {
                    failure = "cuMemAddressReserve";
                    d->MemRelease(handle);
                }
                else
                {
                    rc = d->MemMap(va, bytes, 0, handle, 0);
                    if (rc != CUDA_SUCCESS)
                    {
                        failure = "cuMemMap";
                        d->MemAddressFree(va, bytes);
                        d->MemRelease(handle);
                    }
                    else
                    {
                        CUmemAccessDesc access;
                        std::memset(&access, 0, sizeof(access));
                        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                        access.location.id = ordinal;
                        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                        rc = d->MemSetAccess(va, bytes, &access, 1);
                        if (rc != CUDA_SUCCESS)
                        {
                            failure = "cuMemSetAccess";
                            d->MemUnmap(va, bytes);
                            d->MemAddressFree(va, bytes);
                            d->MemRelease(handle);
                        }
                        else
                        {
                            ptr = static_cast<std::uintptr_t>(va);
                            alloc.base = va;
                            alloc.bytes = bytes;
                            alloc.handle = handle;
                        }
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS;
    if (!failure.empty())
    {
        return raiseCuda(d, failure.c_str(), rc);
    }
    {
        std::lock_guard<std::mutex> lock(gAllocMutex);
        gAllocations[ptr] = alloc;
    }
    return Py_BuildValue("(KK)", static_cast<unsigned long long>(ptr), static_cast<unsigned long long>(bytes));
}

PyObject* cudaFree(PyObject*, PyObject* args)
{
    unsigned long long ptr = 0;
    if (!PyArg_ParseTuple(args, "K", &ptr))
    {
        return nullptr;
    }
    Driver const* d = driver();
    if (d == nullptr)
    {
        return nullptr;
    }
    Allocation alloc{};
    {
        std::lock_guard<std::mutex> lock(gAllocMutex);
        auto it = gAllocations.find(static_cast<std::uintptr_t>(ptr));
        if (it == gAllocations.end())
        {
            return raise(PyExc_ValueError,
                "cuda_free: " + hex(reinterpret_cast<void*>(ptr)) + " was not returned by cuda_alloc");
        }
        alloc = it->second;
        gAllocations.erase(it);
    }
    CUresult rc = setDevice(d, alloc.device);
    char const* what = "cuCtxSetCurrent";
    if (rc == CUDA_SUCCESS)
    {
        if (alloc.kind == kAllocCuMemAlloc)
        {
            what = "cuMemFree";
            rc = d->MemFree(alloc.base);
        }
        else
        {
            what = "cuMemUnmap";
            rc = d->MemUnmap(alloc.base, alloc.bytes);
            CUresult const rc2 = d->MemAddressFree(alloc.base, alloc.bytes);
            CUresult const rc3 = d->MemRelease(alloc.handle);
            if (rc == CUDA_SUCCESS && rc2 != CUDA_SUCCESS)
            {
                what = "cuMemAddressFree";
                rc = rc2;
            }
            if (rc == CUDA_SUCCESS && rc3 != CUDA_SUCCESS)
            {
                what = "cuMemRelease";
                rc = rc3;
            }
        }
    }
    if (rc != CUDA_SUCCESS)
    {
        return raiseCuda(d, what, rc);
    }
    Py_RETURN_NONE;
}

PyObject* cudaMemset(PyObject*, PyObject* args)
{
    unsigned long long ptr = 0;
    int value = 0;
    unsigned long long count = 0;
    int ordinal = 0;
    if (!PyArg_ParseTuple(args, "KiKi", &ptr, &value, &count, &ordinal))
    {
        return nullptr;
    }
    Driver const* d = driver();
    if (d == nullptr)
    {
        return nullptr;
    }
    CUresult rc = CUDA_SUCCESS;
    char const* what = "cuCtxSetCurrent";
    Py_BEGIN_ALLOW_THREADS;
    rc = setDevice(d, ordinal);
    if (rc == CUDA_SUCCESS)
    {
        what = "cuMemsetD8";
        rc = d->MemsetD8(
            static_cast<CUdeviceptr>(ptr), static_cast<unsigned char>(value), static_cast<std::size_t>(count));
    }
    if (rc == CUDA_SUCCESS)
    {
        what = "cuStreamSynchronize";
        rc = d->StreamSynchronize(nullptr);
    }
    Py_END_ALLOW_THREADS;
    if (rc != CUDA_SUCCESS)
    {
        return raiseCuda(d, what, rc);
    }
    Py_RETURN_NONE;
}

// cuda_htod(ptr, buffer, device): copies all of `buffer` (any C-contiguous buffer) to device memory at ptr.
PyObject* cudaHtoD(PyObject*, PyObject* args)
{
    unsigned long long ptr = 0;
    Py_buffer view;
    int ordinal = 0;
    if (!PyArg_ParseTuple(args, "Ky*i", &ptr, &view, &ordinal))
    {
        return nullptr;
    }
    Driver const* d = driver();
    if (d == nullptr)
    {
        PyBuffer_Release(&view);
        return nullptr;
    }
    CUresult rc = CUDA_SUCCESS;
    char const* what = "cuCtxSetCurrent";
    Py_BEGIN_ALLOW_THREADS;
    rc = setDevice(d, ordinal);
    if (rc == CUDA_SUCCESS)
    {
        what = "cuMemcpyHtoD";
        rc = d->MemcpyHtoD(static_cast<CUdeviceptr>(ptr), view.buf, static_cast<std::size_t>(view.len));
    }
    Py_END_ALLOW_THREADS;
    PyBuffer_Release(&view);
    if (rc != CUDA_SUCCESS)
    {
        return raiseCuda(d, what, rc);
    }
    Py_RETURN_NONE;
}

// cuda_dtoh(buffer, ptr, device): fills all of the writable `buffer` from device memory at ptr.
PyObject* cudaDtoH(PyObject*, PyObject* args)
{
    Py_buffer view;
    unsigned long long ptr = 0;
    int ordinal = 0;
    if (!PyArg_ParseTuple(args, "w*Ki", &view, &ptr, &ordinal))
    {
        return nullptr;
    }
    Driver const* d = driver();
    if (d == nullptr)
    {
        PyBuffer_Release(&view);
        return nullptr;
    }
    CUresult rc = CUDA_SUCCESS;
    char const* what = "cuCtxSetCurrent";
    Py_BEGIN_ALLOW_THREADS;
    rc = setDevice(d, ordinal);
    if (rc == CUDA_SUCCESS)
    {
        what = "cuMemcpyDtoH";
        rc = d->MemcpyDtoH(view.buf, static_cast<CUdeviceptr>(ptr), static_cast<std::size_t>(view.len));
    }
    Py_END_ALLOW_THREADS;
    PyBuffer_Release(&view);
    if (rc != CUDA_SUCCESS)
    {
        return raiseCuda(d, what, rc);
    }
    Py_RETURN_NONE;
}

// cuda_pointer_info(ptr, device) -> dict. Values the driver refuses are reported as error strings.
PyObject* cudaPointerInfo(PyObject*, PyObject* args)
{
    unsigned long long ptr = 0;
    int ordinal = 0;
    if (!PyArg_ParseTuple(args, "Ki", &ptr, &ordinal))
    {
        return nullptr;
    }
    Driver const* d = driver();
    if (d == nullptr)
    {
        return nullptr;
    }
    CUresult rc = setDevice(d, ordinal);
    if (rc != CUDA_SUCCESS)
    {
        return raiseCuda(d, "cuCtxSetCurrent", rc);
    }
    PyObject* info = PyDict_New();
    if (info == nullptr)
    {
        return nullptr;
    }
    auto put = [&](char const* key, PyObject* value)
    {
        if (value != nullptr)
        {
            PyDict_SetItemString(info, key, value);
            Py_DECREF(value);
        }
    };

    struct Attr
    {
        char const* name;
        CUpointer_attribute attribute;
    };

    Attr const attrs[] = {
        {"memory_type", CU_POINTER_ATTRIBUTE_MEMORY_TYPE},
        {"device_ordinal", CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL},
        {"is_managed", CU_POINTER_ATTRIBUTE_IS_MANAGED},
        {"mapped", CU_POINTER_ATTRIBUTE_MAPPED},
        {"is_gpu_direct_rdma_capable", CU_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE},
        {"is_legacy_cuda_ipc_capable", CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE},
        {"allowed_handle_types", CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES},
    };
    for (auto const& attr : attrs)
    {
        // Every attribute queried here is at most 8 bytes; a zeroed 8-byte slot read as an integer covers
        // the unsigned int, int and bool ones alike on a little-endian host.
        unsigned long long value = 0;
        CUresult const arc = d->PointerGetAttribute(&value, attr.attribute, static_cast<CUdeviceptr>(ptr));
        if (arc == CUDA_SUCCESS)
        {
            put(attr.name, PyLong_FromUnsignedLongLong(value));
        }
        else
        {
            put(attr.name, PyUnicode_FromString(describe(d, arc).c_str()));
        }
    }
    CUdeviceptr base = 0;
    std::size_t bytes = 0;
    CUresult const arc = d->MemGetAddressRange(&base, &bytes, static_cast<CUdeviceptr>(ptr));
    if (arc == CUDA_SUCCESS)
    {
        put("range_base", PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(base)));
        put("range_size", PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(bytes)));
    }
    else
    {
        put("range_error", PyUnicode_FromString(describe(d, arc).c_str()));
    }
    put("cu_memorytype_device", PyLong_FromLong(CU_MEMORYTYPE_DEVICE));
    return info;
}

// cuda_dmabuf_probe(ptr, device) -> dict(ok, base, size, error). The same export the RDMA transport
// performs before ibv_reg_dmabuf_mr (rdma_context.cpp RdmaContext::exportDmabuf): the whole
// allocation that contains ptr, as cuMemGetAddressRange reports it, flags 0.
PyObject* cudaDmabufProbe(PyObject*, PyObject* args)
{
    unsigned long long ptr = 0;
    int ordinal = 0;
    if (!PyArg_ParseTuple(args, "Ki", &ptr, &ordinal))
    {
        return nullptr;
    }
    Driver const* d = driver();
    if (d == nullptr)
    {
        return nullptr;
    }
    CUresult rc = setDevice(d, ordinal);
    if (rc != CUDA_SUCCESS)
    {
        return raiseCuda(d, "cuCtxSetCurrent", rc);
    }
    CUdeviceptr base = 0;
    std::size_t bytes = 0;
    rc = d->MemGetAddressRange(&base, &bytes, static_cast<CUdeviceptr>(ptr));
    if (rc != CUDA_SUCCESS)
    {
        return Py_BuildValue("{s:O,s:K,s:K,s:s}", "ok", Py_False, "base", 0ULL, "size", 0ULL, "error",
            ("cuMemGetAddressRange: " + describe(d, rc)).c_str());
    }
    int fd = -1;
    rc = d->MemGetHandleForAddressRange(&fd, base, bytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
    if (rc != CUDA_SUCCESS)
    {
        return Py_BuildValue("{s:O,s:K,s:K,s:s}", "ok", Py_False, "base", static_cast<unsigned long long>(base), "size",
            static_cast<unsigned long long>(bytes), "error",
            ("cuMemGetHandleForAddressRange: " + describe(d, rc)).c_str());
    }
    close(fd);
    return Py_BuildValue("{s:O,s:K,s:K,s:s}", "ok", Py_True, "base", static_cast<unsigned long long>(base), "size",
        static_cast<unsigned long long>(bytes), "error", "");
}

PyMethodDef kMethods[] = {
    {"bind_store", bindStore, METH_VARARGS, "bind_store(store_so_path) -> dict: resolve the Client symbols"},
    {"client_info", clientInfo, METH_VARARGS, "client_info(capsule) -> dict(pyclient, client)"},
    {"mount", mount, METH_VARARGS,
        "mount(capsule, ptr, size, protocol, location) -> (status, client, uuid_first, uuid_second)"},
    {"unmount", unmount, METH_VARARGS, "unmount(capsule, client, ptr, size) -> status"},
    {"cuda_device_count", cudaDeviceCount, METH_NOARGS, "cuda_device_count() -> int"},
    {"cuda_device_info", cudaDeviceInfo, METH_VARARGS, "cuda_device_info(device) -> dict"},
    {"cuda_alloc", cudaAlloc, METH_VARARGS, "cuda_alloc(size, device, kind, alignment) -> (ptr, size)"},
    {"cuda_free", cudaFree, METH_VARARGS, "cuda_free(ptr)"},
    {"cuda_memset", cudaMemset, METH_VARARGS, "cuda_memset(ptr, value, count, device)"},
    {"cuda_htod", cudaHtoD, METH_VARARGS, "cuda_htod(ptr, buffer, device)"},
    {"cuda_dtoh", cudaDtoH, METH_VARARGS, "cuda_dtoh(buffer, ptr, device)"},
    {"cuda_pointer_info", cudaPointerInfo, METH_VARARGS, "cuda_pointer_info(ptr, device) -> dict"},
    {"cuda_dmabuf_probe", cudaDmabufProbe, METH_VARARGS, "cuda_dmabuf_probe(ptr, device) -> dict"},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModule = {
    PyModuleDef_HEAD_INIT,
    "_trtllm_mooncake_devseg",
    "Mount caller-owned GPU memory into a Mooncake store pool (see device_segment.py).",
    -1,
    kMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

} // namespace

PyMODINIT_FUNC PyInit__trtllm_mooncake_devseg()
{
    PyObject* module = PyModule_Create(&kModule);
    if (module == nullptr)
    {
        return nullptr;
    }
    PyModule_AddIntConstant(module, "ABI_VERSION", kAbiVersion);
    PyModule_AddIntConstant(module, "STATUS_STORE_CLOSED", kStatusStoreClosed);
    PyModule_AddIntConstant(module, "STATUS_CLIENT_REPLACED", kStatusClientReplaced);
    PyModule_AddIntConstant(module, "ALLOC_CUMEMALLOC", kAllocCuMemAlloc);
    PyModule_AddIntConstant(module, "ALLOC_VMM", kAllocVmm);
    PyModule_AddIntConstant(module, "ALLOC_VMM_FABRIC", kAllocVmmFabric);
    PyModule_AddIntConstant(module, "CLIENT_OFFSET_IN_PYCLIENT", static_cast<long>(kClientOffsetInPyClient));
    return module;
}
