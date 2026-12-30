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

/*
 * CBTS LD_PRELOAD CUDA kernel & CUDA Graph replay attribution probe.
 *
 * Zero CUDA toolkit header build dependency: uses ABI-compatible opaque handle
 * typedefs so the shared library builds with any POSIX C11 compiler (`cc`/`gcc`).
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

typedef int cudaError_t, CUresult;
typedef void *cudaStream_t, *cudaEvent_t, *cudaGraph_t, *cudaGraphExec_t;
typedef void *CUfunction, *CUstream, *CUevent, *CUgraph, *CUgraphExec;

#define CBTS_CUDA_ERR_SYMBOL_NOT_FOUND 500
#define CBTS_CU_ERR_NOT_FOUND 500
#define CBTS_MISS_ERR(IS_DRV) ((IS_DRV) ? CBTS_CU_ERR_NOT_FOUND : CBTS_CUDA_ERR_SYMBOL_NOT_FOUND)
#define CBTS_GPA_FLAG_LEGACY_STREAM 0x1ULL
#define CBTS_GPA_FLAG_PTDS 0x2ULL
#define CBTS_NODE_TYPE_KERNEL 0
#define CBTS_NODE_TYPE_HOST 3
#define CBTS_NODE_TYPE_GRAPH 4
#define CBTS_NODE_TYPE_CONDITIONAL 13

typedef struct
{
    unsigned int x, y, z;
} cbts_dim3_t;

typedef struct
{
    cbts_dim3_t gridDim, blockDim;
    size_t dynamicSmemBytes;
    cudaStream_t stream;
    void* attrs;
    unsigned int numAttrs;
} cbts_cudaLaunchConfig_t;

typedef struct
{
    unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes;
    CUstream hStream;
    void* attrs;
    unsigned int numAttrs;
} cbts_CUlaunchConfig_t;

typedef struct
{
    void* func;
    cbts_dim3_t gridDim, blockDim;
    unsigned int sharedMemBytes;
    void **kernelParams, **extra;
} cbts_cudaKernelNodeParams_t;

typedef struct
{
    CUfunction func;
    unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes;
    void **kernelParams, **extra;
} cbts_CUkernelNodeParamsV1_t;

typedef struct
{
    CUfunction func;
    unsigned int gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ, sharedMemBytes;
    void **kernelParams, **extra, *kern, *ctx;
    unsigned char pad[64];
} cbts_CUkernelNodeParamsV2_t;

typedef struct
{
    int type, reserved0[3];

    union
    {
        long long reserved1[29];
        cbts_CUkernelNodeParamsV2_t kern;
        void* child_graph;
    } u;
} cbts_genericNodeParams_t;

typedef struct
{
    int result;
    void *errorNode, *errorFromNode;
} cbts_graphExecUpdateResultInfo_t;

#define CBTS_MAX_PENDING 32768
#define CBTS_MAX_SYM_LEN 4096
#define CBTS_MAX_STREAMS 256
#define CBTS_MAX_EVENTS 512
#define CBTS_MAX_GRAPHS 512
#define CBTS_MAX_GRAPH_KERNELS 1024
#define CBTS_MAX_RETAINED_LIBS 64

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic pid_t g_owner_pid = 0;
static atomic_int g_disabled = 0, g_drained_by_python = 0, g_overflow_taint = 0, g_loss_taint = 0;
static atomic_int g_dlsym_entered = 0;
static atomic_size_t g_pending_count = 0;
static _Atomic uint64_t g_drain_epoch = 1, g_spool_seq = 1;
/*
 * Initial-exec TLS: a preloaded object gets static TLS, reached without `__tls_get_addr`. Sanitizer runtimes interpose
 * `__tls_get_addr` and call `dlsym` (hooked below) while initializing, before their interposer can forward.
 */
#define CBTS_TLS __attribute__((tls_model("initial-exec"))) _Thread_local
static CBTS_TLS char g_tls_stream_anchor = 0;
static CBTS_TLS int g_in_cbts_dlsym = 0;

static char* g_pending[CBTS_MAX_PENDING];
static uint8_t g_pending_used[CBTS_MAX_PENDING];
#define CBTS_MAX_TEST_ID_BYTES 16384

static pthread_mutex_t g_roster_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_own_roster_path[4096];
static char g_own_roster_init_test[CBTS_MAX_TEST_ID_BYTES];
static char g_own_process_uid[512];
static atomic_int g_own_roster_pid = 0;
static atomic_int g_uid_owner_pid = 0;
static atomic_int g_python_final_saved = 0;

static int cbts_write_all_fd(int fd, void const* buf, size_t n)
{
    char const* p = (char const*) buf;
    while (n > 0)
    {
        ssize_t w = write(fd, p, n);
        if (w <= 0)
        {
            if (w < 0 && errno == EINTR)
                continue;
            return 0;
        }
        p += (size_t) w;
        n -= (size_t) w;
    }
    return 1;
}

static int cbts_write_roster_fd(int fd, char const* stg, long pid, char const* puid, char const* itest)
{
    char hdr[1536];
    char const* sv = (stg && stg[0]) ? stg : "";
    char const* uv = (puid && puid[0]) ? puid : "";
    int nh = snprintf(hdr, sizeof(hdr), "STAGE\t%s\nPID\t%ld\nPROCESS_UID\t%s\nINIT_TEST\t", sv, pid, uv);
    if (nh <= 0 || (size_t) nh >= sizeof(hdr))
        return 0;
    if (!cbts_write_all_fd(fd, hdr, (size_t) nh))
        return 0;
    if (itest && itest[0])
    {
        if (!cbts_write_all_fd(fd, itest, strlen(itest)))
            return 0;
    }
    return cbts_write_all_fd(fd, "\n", 1) && fsync(fd) == 0;
}

static void cbts_ensure_c_roster_ticket(void);
static void cbts_unlink_own_c_roster_ticket(void);

typedef struct
{
    size_t refs, capacity, used;
    size_t offsets[];
} cbts_symbols_t;

typedef struct
{
    void *handle, *origin;
    int has_unknown, visited;
    size_t count;
    uint64_t flushed_pending_gen;
    cbts_symbols_t* symbols;
} cbts_bag_t;

static cbts_bag_t g_capturing_streams[CBTS_MAX_STREAMS];
static cbts_bag_t g_captured_events[CBTS_MAX_EVENTS];
static cbts_bag_t g_graphs[CBTS_MAX_GRAPHS], g_graph_execs[CBTS_MAX_GRAPHS];

static void cbts_symbols_release(cbts_symbols_t* symbols)
{
    if (symbols && --symbols->refs == 0)
        free(symbols);
}

static void cbts_bag_reset(cbts_bag_t* bag)
{
    cbts_symbols_release(bag->symbols);
    *bag = (cbts_bag_t){.visited = bag->visited};
}

static int cbts_env_flag_disabled(char const* val)
{
    if (!val)
        return 0;
    while (*val == ' ' || *val == '\t' || *val == '\r' || *val == '\n')
        ++val;
    size_t len = strlen(val);
    while (len > 0 && (val[len - 1] == ' ' || val[len - 1] == '\t' || val[len - 1] == '\r' || val[len - 1] == '\n'))
        --len;
    return (len == 1 && val[0] == '0') || (len == 2 && strncasecmp(val, "no", 2) == 0)
        || (len == 3 && strncasecmp(val, "off", 3) == 0) || (len == 5 && strncasecmp(val, "false", 5) == 0);
}

__attribute__((constructor)) static void cbts_cuda_hook_ctor(void)
{
    /*
     * Fix `g_owner_pid` once at load time: a forked child has `getpid() != g_owner_pid`
     * so it forwards CUDA calls while bypassing collector name lookups, drains, writes, and
     * `g_mu` locks (including destructor-first exit while a parent thread holds `g_mu`) until
     * `exec*()` loads a fresh process image.
     */
    pid_t expected = 0;
    atomic_compare_exchange_strong(&g_owner_pid, &expected, getpid());
    char const* dis = getenv("CBTS_DISABLE_CUDA_HOOK");
    char const* cov_sw = getenv("CBTS_NATIVE_COLLECTION_FLAG");
    if ((dis && dis[0] && strcmp(dis, "0") != 0) || cbts_env_flag_disabled(cov_sw))
    {
        atomic_store_explicit(&g_disabled, 1, memory_order_release);
    }
}

static int cbts_is_active_owner(void)
{
    if (atomic_load_explicit(&g_disabled, memory_order_acquire) != 0)
    {
        return 0;
    }
    pid_t cur = getpid();
    pid_t owner = atomic_load_explicit(&g_owner_pid, memory_order_acquire);
    return (owner == 0 && atomic_compare_exchange_strong(&g_owner_pid, &owner, cur)) ? 1 : (owner == cur);
}

static void cbts_mark_taint(int loss, int overflow)
{
    if (cbts_is_active_owner())
    {
        cbts_ensure_c_roster_ticket();
        if (loss)
            atomic_store_explicit(&g_loss_taint, 1, memory_order_release);
        if (overflow)
            atomic_store_explicit(&g_overflow_taint, 1, memory_order_release);
    }
}

#define cbts_mark_overflow() cbts_mark_taint(0, 1)
#define cbts_mark_loss() cbts_mark_taint(1, 0)
#define cbts_mark_loss_and_overflow() cbts_mark_taint(1, 1)

static void* cbts_normalize_stream_key(void* stream, int is_ptsz)
{
    if (stream == (void*) (uintptr_t) 1)
        return (void*) (uintptr_t) 1;
    if (stream == (void*) (uintptr_t) 2)
        return (void*) &g_tls_stream_anchor;
    return stream ? stream : (is_ptsz ? (void*) &g_tls_stream_anchor : (void*) (uintptr_t) 1);
}

/* --- Underlying `dlsym` & `RTLD_LOCAL`-aware symbol resolution with provider retention --- */

typedef void* (*cbts_dlsym_fn)(void*, char const*);
typedef int (*cbts_dlclose_fn)(void*);
static _Atomic(void*) g_real_dlsym_ptr = NULL, g_real_dlclose_ptr = NULL, g_self_fbase = NULL;
static _Atomic(void*) g_retained_libs[CBTS_MAX_RETAINED_LIBS];
static atomic_uint_fast64_t g_dlclose_gen = 1, g_pending_clear_gen = 1;
static atomic_size_t g_active_captures = 0;

__attribute__((visibility("default"))) void* dlsym(void* handle, char const* symbol);
__attribute__((visibility("default"))) int dlclose(void* handle);

static cbts_dlsym_fn cbts_get_real_dlsym(void)
{
    void* p = atomic_load_explicit(&g_real_dlsym_ptr, memory_order_acquire);
    if (!p)
    {
        static char const* const vers[]
            = {"GLIBC_2.34", "GLIBC_2.2.5", "GLIBC_2.17", "GLIBC_2.4", "GLIBC_2.3", "GLIBC_2.0"};
        void* scopes[2] = {RTLD_NEXT, RTLD_DEFAULT};
        for (size_t s = 0; s < 2 && !p; ++s)
            for (size_t i = 0; i < sizeof(vers) / sizeof(vers[0]) && !p; ++i)
            {
                void* cand = dlvsym(scopes[s], "dlsym", vers[i]);
                if (cand && cand != (void*) &dlsym)
                    p = cand;
            }
        if (p)
            atomic_store_explicit(&g_real_dlsym_ptr, p, memory_order_release);
    }
    cbts_dlsym_fn fn = NULL;
    memcpy(&fn, &p, sizeof(fn));
    return fn;
}

static void* cbts_real_dlsym(void* handle, char const* symbol)
{
    cbts_dlsym_fn fn = cbts_get_real_dlsym();
    return fn ? fn(handle, symbol) : NULL;
}

static int cbts_real_dlclose(void* handle)
{
    void* p = atomic_load_explicit(&g_real_dlclose_ptr, memory_order_acquire);
    if (!p)
    {
        void* cand = cbts_real_dlsym(RTLD_NEXT, "dlclose");
        if (!cand || cand == (void*) &dlclose)
            cand = cbts_real_dlsym(RTLD_DEFAULT, "dlclose");
        if (cand && cand != (void*) &dlclose)
        {
            p = cand;
            atomic_store_explicit(&g_real_dlclose_ptr, p, memory_order_release);
        }
    }
    cbts_dlclose_fn fn = NULL;
    if (p)
        memcpy(&fn, &p, sizeof(fn));
    return fn ? fn(handle) : -1;
}

static void* cbts_get_self_fbase(void)
{
    void* base = atomic_load_explicit(&g_self_fbase, memory_order_acquire);
    Dl_info info;
    if (!base && dladdr((void const*) &cbts_get_self_fbase, &info) && info.dli_fbase)
    {
        base = info.dli_fbase;
        atomic_store_explicit(&g_self_fbase, base, memory_order_release);
    }
    return base;
}

static int cbts_is_self_addr(void const* addr)
{
    Dl_info info;
    void* self_base = addr ? cbts_get_self_fbase() : NULL;
    return (self_base && dladdr(addr, &info) && info.dli_fbase == self_base) ? 1 : 0;
}

static void cbts_retain_lib_handle(void* h)
{
    if (!h)
    {
        return;
    }
    for (size_t i = 0; i < CBTS_MAX_RETAINED_LIBS; ++i)
    {
        void* cur = atomic_load_explicit(&g_retained_libs[i], memory_order_acquire);
        if (!cur)
        {
            void* expected = NULL;
            if (atomic_compare_exchange_strong(&g_retained_libs[i], &expected, h))
            {
                return;
            }
            cur = expected;
        }
        if (cur == h)
        {
            cbts_real_dlclose(h);
            return;
        }
    }
}

static void cbts_retain_addr_provider(void const* addr)
{
    Dl_info info;
    if (addr && dladdr(addr, &info) && info.dli_fname && info.dli_fname[0])
    {
        cbts_retain_lib_handle(dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD));
    }
}

static void* cbts_dlsym_or_gpa_on_handle(void* h, char const* sym, int is_driver)
{
    if (!h || !sym || !sym[0])
    {
        return NULL;
    }
    void* p = cbts_real_dlsym(h, sym);
    if (p && !cbts_is_self_addr(p))
    {
        return p;
    }
    if (!is_driver || strcmp(sym, "cuGetProcAddress") == 0 || strcmp(sym, "cuGetProcAddress_v2") == 0)
    {
        return NULL;
    }
    void* gpa2_raw = cbts_real_dlsym(h, "cuGetProcAddress_v2");
    void* gpa1_raw = gpa2_raw ? NULL : cbts_real_dlsym(h, "cuGetProcAddress");
    if ((!gpa2_raw || cbts_is_self_addr(gpa2_raw)) && (!gpa1_raw || cbts_is_self_addr(gpa1_raw)))
    {
        return NULL;
    }
    CUresult (*gpa2)(char const*, void**, int, uint64_t, void*) = NULL;
    CUresult (*gpa1)(char const*, void**, int, uint64_t) = NULL;
    if (gpa2_raw && !cbts_is_self_addr(gpa2_raw))
    {
        memcpy(&gpa2, &gpa2_raw, sizeof(gpa2));
    }
    else
    {
        memcpy(&gpa1, &gpa1_raw, sizeof(gpa1));
    }

    char base_sym[128];
    size_t slen = strlen(sym);
    if (slen == 0 || slen >= sizeof(base_sym))
    {
        return NULL;
    }
    memcpy(base_sym, sym, slen + 1);
    int is_ptsz = 0;
    if (slen > 5 && strcmp(base_sym + slen - 5, "_ptsz") == 0)
    {
        is_ptsz = 1;
        slen -= 5;
        base_sym[slen] = '\0';
    }
    int has_v2 = 0;
    if (slen > 3 && strcmp(base_sym + slen - 3, "_v2") == 0)
    {
        has_v2 = 1;
        slen -= 3;
        base_sym[slen] = '\0';
    }

    int qver = 12020;
    if (strcmp(base_sym, "cuStreamBeginCapture") == 0)
    {
        qver = has_v2 ? 10010 : 10000;
    }
    else if (strcmp(base_sym, "cuGraphKernelNodeSetParams") == 0)
    {
        qver = has_v2 ? 12000 : 10000;
    }
    else if (has_v2 && strcmp(base_sym, "cuGraphInstantiate") == 0)
    {
        qver = 11040;
    }
    else if (has_v2 && strcmp(base_sym, "cuLaunchHostFunc") == 0)
    {
        qver = 13020;
    }
    else if (!has_v2
        && (strcmp(base_sym, "cuGraphAddKernelNode") == 0 || strcmp(base_sym, "cuGraphExecKernelNodeSetParams") == 0
            || strcmp(base_sym, "cuGraphKernelNodeGetParams") == 0 || strcmp(base_sym, "cuGraphInstantiate") == 0
            || strcmp(base_sym, "cuGraphExecUpdate") == 0))
    {
        qver = 11040;
    }

    int reject_v1_alias = (has_v2 && strcmp(base_sym, "cuLaunchHostFunc") == 0);
    void* v1_dlsym
        = reject_v1_alias ? cbts_real_dlsym(h, is_ptsz ? "cuLaunchHostFunc_ptsz" : "cuLaunchHostFunc") : NULL;
    uint64_t flags_try[2]
        = {is_ptsz ? CBTS_GPA_FLAG_PTDS : CBTS_GPA_FLAG_LEGACY_STREAM, is_ptsz ? CBTS_GPA_FLAG_PTDS : 0ULL};
    size_t n_try = is_ptsz ? 1 : 2;
    for (size_t t = 0; t < n_try; ++t)
    {
        void* tmp = NULL;
        CUresult rc = gpa2 ? gpa2(base_sym, &tmp, qver, flags_try[t], NULL) : gpa1(base_sym, &tmp, qver, flags_try[t]);
        if (rc == 0 && tmp && !cbts_is_self_addr(tmp))
        {
            if (reject_v1_alias)
            {
                void* v1_gpa = NULL;
                CUresult v1_rc = gpa2 ? gpa2(base_sym, &v1_gpa, 10000, flags_try[t], NULL)
                                      : gpa1(base_sym, &v1_gpa, 10000, flags_try[t]);
                if (tmp == v1_dlsym || (v1_rc == 0 && tmp == v1_gpa))
                {
                    continue;
                }
            }
            return tmp;
        }
    }
    return NULL;
}

/* `cudaRuntimeGetVersion` as seen from the loaded object `h` (its own definition first); 0 if unknown. */
static int cbts_handle_runtime_version(void* h)
{
    void* raw = h ? cbts_real_dlsym(h, "cudaRuntimeGetVersion") : NULL;
    cudaError_t (*get_version)(int*) = NULL;
    int ver = 0;
    memcpy(&get_version, &raw, sizeof(get_version));
    return (get_version && get_version(&ver) == 0 && ver > 0) ? ver : 0;
}

typedef struct
{
    char const *sym, *family;
    int is_driver, found_version;
    void *found_addr, *found_handle;
} cbts_phdr_search_t;

/* Keeps the first match, except within the cudart family, where the newest runtime wins whatever the load order. */
static int cbts_phdr_find_cb(struct dl_phdr_info* info, size_t size, void* data)
{
    (void) size;
    cbts_phdr_search_t* ctx = (cbts_phdr_search_t*) data;
    if (!info->dlpi_name || !info->dlpi_name[0] || (void*) info->dlpi_addr == cbts_get_self_fbase())
    {
        return 0;
    }
    char const* slash = strrchr(info->dlpi_name, '/');
    if (ctx->family && strncmp(slash ? slash + 1 : info->dlpi_name, ctx->family, strlen(ctx->family)) != 0)
    {
        return 0;
    }
    void* h = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
    void* p = h ? cbts_dlsym_or_gpa_on_handle(h, ctx->sym, ctx->is_driver) : NULL;
    int newest_wins = ctx->family && !ctx->is_driver;
    int ver = (p && newest_wins) ? cbts_handle_runtime_version(h) : 0;
    if (p && (!ctx->found_addr || ver > ctx->found_version))
    {
        if (ctx->found_handle)
            cbts_real_dlclose(ctx->found_handle);
        ctx->found_addr = p;
        ctx->found_handle = h;
        ctx->found_version = ver;
    }
    else if (h)
        cbts_real_dlclose(h);
    return (ctx->found_addr && !newest_wins) ? 1 : 0;
}

static void* cbts_find_in_loaded_libs(char const* sym, int is_driver)
{
    if (!sym || !sym[0])
    {
        return NULL;
    }
    void* p = cbts_real_dlsym(RTLD_NEXT, sym);
    if (p && !cbts_is_self_addr(p))
    {
        cbts_retain_addr_provider(p);
        return p;
    }
    /* Loaded objects of the provider's soname family (any version, also `RTLD_LOCAL`) first, then all others. */
    cbts_phdr_search_t search = {sym, is_driver ? "libcuda.so" : "libcudart", is_driver, 0, NULL, NULL};
    for (int pass = 0; pass < 2; ++pass, search.family = NULL)
    {
        dl_iterate_phdr(cbts_phdr_find_cb, &search);
        if (search.found_addr)
        {
            cbts_retain_lib_handle(search.found_handle);
            return search.found_addr;
        }
    }
    return NULL;
}

static void* cbts_resolve_slot(_Atomic(void*)* slot, char const* sym, int is_driver)
{
    void* p = atomic_load_explicit(slot, memory_order_acquire);
    if (!p && (p = cbts_find_in_loaded_libs(sym, is_driver)) != NULL)
    {
        void* expected = NULL;
        if (!atomic_compare_exchange_strong(slot, &expected, p))
            p = expected;
    }
    return p;
}

/*
 * `cudaRuntimeGetVersion` of the library defining `fn`: the cudart a call is forwarded to, possibly an `RTLD_LOCAL`
 * copy that neither `RTLD_NEXT` nor build-time headers describe; 0 if unknown. Queried per call, not cached: the
 * answer belongs to the target, and the graph update/add-node APIs that need it are not on a hot path.
 */
static int cbts_target_runtime_version(void const* fn)
{
    Dl_info info;
    void* h = (fn && dladdr(fn, &info) && info.dli_fname && info.dli_fname[0])
        ? dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD)
        : NULL;
    int ver = cbts_handle_runtime_version(h);
    if (h)
        cbts_real_dlclose(h);
    return ver;
}

/* --- Kernel name & graph introspection function pointers --- */

static _Atomic(void*) g_real_cuFuncGetName_ptr = NULL, g_real_cuKernelGetName_ptr = NULL;
static _Atomic(void*) g_real_cudaGetKernel_ptr = NULL, g_real_cudaPeekAtLastError_ptr = NULL,
                      g_real_cudaGetLastError_ptr = NULL;
static _Atomic(void*) g_real_cuGraphGetNodes_ptr = NULL, g_real_cuGraphNodeGetType_ptr = NULL,
                      g_real_cuGraphKernelNodeGetParamsV2_ptr = NULL, g_real_cuGraphKernelNodeGetParamsV1_ptr = NULL,
                      g_real_cuGraphChildGraphNodeGetGraph_ptr = NULL;
static _Atomic(void*) g_real_cudaGraphGetNodes_ptr = NULL, g_real_cudaGraphNodeGetType_ptr = NULL,
                      g_real_cudaGraphKernelNodeGetParams_ptr = NULL, g_real_cudaGraphChildGraphNodeGetGraph_ptr = NULL;

typedef struct
{
    char const *dlsym_name, *gpa_name;
    int gpa_ver_rule;
    _Atomic(void*)* slot;
} cbts_drv_helper_desc_t;

static cbts_drv_helper_desc_t const g_drv_helpers[] = {
    {"cuFuncGetName", "cuFuncGetName", 11030, &g_real_cuFuncGetName_ptr},
    {"cuKernelGetName", "cuKernelGetName", 12000, &g_real_cuKernelGetName_ptr},
    {"cuGraphGetNodes", "cuGraphGetNodes", 11030, &g_real_cuGraphGetNodes_ptr},
    {"cuGraphNodeGetType", "cuGraphNodeGetType", 11030, &g_real_cuGraphNodeGetType_ptr},
    {"cuGraphKernelNodeGetParams_v2", "cuGraphKernelNodeGetParams", -12000, &g_real_cuGraphKernelNodeGetParamsV2_ptr},
    {"cuGraphKernelNodeGetParams", NULL, 0, &g_real_cuGraphKernelNodeGetParamsV1_ptr},
    {"cuGraphChildGraphNodeGetGraph", "cuGraphChildGraphNodeGetGraph", 11030,
        &g_real_cuGraphChildGraphNodeGetGraph_ptr},
};

static void cbts_store_if_null(_Atomic(void*)* slot, void* val)
{
    if (val && !cbts_is_self_addr(val))
    {
        void* expected = NULL;
        if (atomic_compare_exchange_strong(slot, &expected, val))
        {
            cbts_retain_addr_provider(val);
        }
    }
}

static void cbts_format_kernel_sym(char const* name, char* out, size_t cap)
{
    out[0] = '\0';
    if (!name || !name[0] || !cbts_is_active_owner())
    {
        return;
    }
    if (cap <= 12 || strnlen(name, cap - 12) >= cap - 12)
    {
        cbts_mark_overflow();
        return;
    }
    int n = snprintf(out, cap, "cuda_kernel:%s", name);
    if (n < 0 || (size_t) n >= cap)
    {
        out[0] = '\0';
        cbts_mark_overflow();
    }
}

static void cbts_resolve_drv_sym(void* obj, int kern_first, char* out, size_t cap)
{
    out[0] = '\0';
    if (!obj || !cbts_is_active_owner())
        return;
    cbts_resolve_slot(&g_real_cuFuncGetName_ptr, "cuFuncGetName", 1);
    cbts_resolve_slot(&g_real_cuKernelGetName_ptr, "cuKernelGetName", 1);
    _Atomic(void*)* order[2] = {kern_first ? &g_real_cuKernelGetName_ptr : &g_real_cuFuncGetName_ptr,
        kern_first ? &g_real_cuFuncGetName_ptr : &g_real_cuKernelGetName_ptr};
    for (int i = 0; i < 2; ++i)
    {
        void* raw = atomic_load_explicit(order[i], memory_order_acquire);
        if (raw)
        {
            CUresult (*fn)(char const**, void*) = NULL;
            char const* name = NULL;
            memcpy(&fn, &raw, sizeof(fn));
            if (fn(&name, obj) == 0 && name && name[0])
            {
                cbts_format_kernel_sym(name, out, cap);
                return;
            }
        }
    }
}

#define CBTS_HOST_FUNC_CACHE_SLOTS 4096U

typedef struct
{
    atomic_uint_fast64_t seq;
    _Atomic(uintptr_t) func;
    atomic_uint_fast64_t dlclose_gen;
    atomic_uint_fast64_t pending_gen;
    char sym[CBTS_MAX_SYM_LEN];
} cbts_host_func_slot_t;

static cbts_host_func_slot_t g_host_func_cache[CBTS_HOST_FUNC_CACHE_SLOTS];
static pthread_mutex_t g_host_cache_mu = PTHREAD_MUTEX_INITIALIZER;

#define CBTS_GRAPH_EXEC_FAST_SLOTS 64U

typedef struct
{
    _Atomic uint64_t seq;
    _Atomic uintptr_t exec_h;
    _Atomic uint64_t mut_gen;
    _Atomic uint64_t pending_gen;
} cbts_graph_exec_fast_slot_t;

static _Atomic uint64_t g_graph_exec_mut_gen = 1;
static cbts_graph_exec_fast_slot_t g_graph_exec_fast[CBTS_GRAPH_EXEC_FAST_SLOTS];

static size_t cbts_graph_fast_index(void const* exec_h)
{
    uint64_t x = (uint64_t) (uintptr_t) exec_h + 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    return (size_t) ((x ^ (x >> 27)) & (CBTS_GRAPH_EXEC_FAST_SLOTS - 1U));
}

static int cbts_graph_exec_fast_recorded(void const* exec_h, uint64_t cur_mg, uint64_t cur_pg)
{
    cbts_graph_exec_fast_slot_t* sl = &g_graph_exec_fast[cbts_graph_fast_index(exec_h)];
    uint64_t s1 = atomic_load_explicit(&sl->seq, memory_order_acquire);
    if (s1 == 0 || (s1 & 1U) != 0)
        return 0;
    uintptr_t h = atomic_load_explicit(&sl->exec_h, memory_order_relaxed);
    uint64_t mg = atomic_load_explicit(&sl->mut_gen, memory_order_relaxed);
    uint64_t pg = atomic_load_explicit(&sl->pending_gen, memory_order_relaxed);
    atomic_thread_fence(memory_order_acquire);
    uint64_t s2 = atomic_load_explicit(&sl->seq, memory_order_relaxed);
    return (s1 == s2 && h == (uintptr_t) exec_h && mg == cur_mg && pg == cur_pg) ? 1 : 0;
}

static void cbts_graph_exec_stamp_fast_locked(void const* exec_h, uint64_t cur_mg, uint64_t cur_pg)
{
    cbts_graph_exec_fast_slot_t* sl = &g_graph_exec_fast[cbts_graph_fast_index(exec_h)];
    uint64_t s0 = atomic_load_explicit(&sl->seq, memory_order_relaxed);
    atomic_store_explicit(&sl->seq, s0 + 1U, memory_order_relaxed);
    atomic_thread_fence(memory_order_release);
    atomic_store_explicit(&sl->exec_h, (uintptr_t) exec_h, memory_order_relaxed);
    atomic_store_explicit(&sl->mut_gen, cur_mg, memory_order_relaxed);
    atomic_store_explicit(&sl->pending_gen, cur_pg, memory_order_relaxed);
    atomic_store_explicit(&sl->seq, s0 + 2U, memory_order_release);
}

static size_t cbts_host_cache_index(void const* func)
{
    uint64_t x = (uint64_t) (uintptr_t) func + 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    return (size_t) ((x ^ (x >> 27)) & (CBTS_HOST_FUNC_CACHE_SLOTS - 1U));
}

static int cbts_host_func_fast_recorded(void const* func, uint64_t cur_dl, uint64_t cur_pg)
{
    cbts_host_func_slot_t* sl = &g_host_func_cache[cbts_host_cache_index(func)];
    uint64_t s1 = atomic_load_explicit(&sl->seq, memory_order_acquire);
    if (s1 == 0 || (s1 & 1U) != 0)
        return 0;
    uintptr_t f = atomic_load_explicit(&sl->func, memory_order_relaxed);
    uint64_t dg = atomic_load_explicit(&sl->dlclose_gen, memory_order_relaxed);
    uint64_t pg = atomic_load_explicit(&sl->pending_gen, memory_order_relaxed);
    atomic_thread_fence(memory_order_acquire);
    uint64_t s2 = atomic_load_explicit(&sl->seq, memory_order_relaxed);
    return (s1 == s2 && f == (uintptr_t) func && dg == cur_dl && pg == cur_pg) ? 1 : 0;
}

static void cbts_host_func_stamp_pending(void const* func, uint64_t cur_dl, uint64_t cur_pg)
{
    cbts_host_func_slot_t* sl = &g_host_func_cache[cbts_host_cache_index(func)];
    pthread_mutex_lock(&g_host_cache_mu);
    if (atomic_load_explicit(&sl->func, memory_order_relaxed) == (uintptr_t) func
        && atomic_load_explicit(&sl->dlclose_gen, memory_order_relaxed) == cur_dl)
    {
        uint64_t s0 = atomic_load_explicit(&sl->seq, memory_order_relaxed);
        atomic_store_explicit(&sl->seq, s0 + 1U, memory_order_relaxed);
        atomic_thread_fence(memory_order_release);
        atomic_store_explicit(&sl->pending_gen, cur_pg, memory_order_relaxed);
        atomic_store_explicit(&sl->seq, s0 + 2U, memory_order_release);
    }
    pthread_mutex_unlock(&g_host_cache_mu);
}

static void cbts_host_func_store_cache(
    cbts_host_func_slot_t* sl, void const* func, uint64_t cur_dl, char const* out, int* cached_out)
{
    pthread_mutex_lock(&g_host_cache_mu);
    uint64_t s0 = atomic_load_explicit(&sl->seq, memory_order_relaxed);
    atomic_store_explicit(&sl->seq, s0 + 1U, memory_order_relaxed);
    atomic_thread_fence(memory_order_release);
    atomic_store_explicit(&sl->func, (uintptr_t) func, memory_order_relaxed);
    atomic_store_explicit(&sl->dlclose_gen, cur_dl, memory_order_relaxed);
    atomic_store_explicit(&sl->pending_gen, 0, memory_order_relaxed);
    size_t slen = strnlen(out, CBTS_MAX_SYM_LEN - 1);
    memcpy(sl->sym, out, slen);
    sl->sym[slen] = '\0';
    atomic_store_explicit(&sl->seq, s0 + 2U, memory_order_release);
    pthread_mutex_unlock(&g_host_cache_mu);
    if (cached_out)
        *cached_out = 1;
}

static void cbts_resolve_host_func(void const* func, char* out, size_t cap, int* from_dladdr_out)
{
    out[0] = '\0';
    if (from_dladdr_out)
        *from_dladdr_out = 0;
    if (!func || !cbts_is_active_owner())
        return;
    uint64_t cur_dl = atomic_load_explicit(&g_dlclose_gen, memory_order_acquire);
    cbts_host_func_slot_t* sl = &g_host_func_cache[cbts_host_cache_index(func)];
    if (cap <= CBTS_MAX_SYM_LEN)
    {
        pthread_mutex_lock(&g_host_cache_mu);
        int hit = (atomic_load_explicit(&sl->func, memory_order_relaxed) == (uintptr_t) func
            && atomic_load_explicit(&sl->dlclose_gen, memory_order_relaxed) == cur_dl && sl->sym[0] != '\0');
        if (hit)
        {
            size_t n = strnlen(sl->sym, cap - 1);
            memcpy(out, sl->sym, n);
            out[n] = '\0';
        }
        pthread_mutex_unlock(&g_host_cache_mu);
        if (hit)
        {
            if (from_dladdr_out)
                *from_dladdr_out = 1;
            return;
        }
    }
    Dl_info info;
    if (dladdr(func, &info) && info.dli_sname && info.dli_sname[0])
    {
        cbts_format_kernel_sym(info.dli_sname, out, cap);
        if (out[0] != '\0' && cap <= CBTS_MAX_SYM_LEN)
            cbts_host_func_store_cache(sl, func, cur_dl, out, from_dladdr_out);
        return;
    }
    void* gk_raw = cbts_resolve_slot(&g_real_cudaGetKernel_ptr, "__cudaGetKernel", 0);
    if (!gk_raw)
        gk_raw = cbts_resolve_slot(&g_real_cudaGetKernel_ptr, "cudaGetKernel", 0);
    if (!gk_raw)
        return;
    void* peek_raw = cbts_resolve_slot(&g_real_cudaPeekAtLastError_ptr, "cudaPeekAtLastError", 0);
    cudaError_t (*peek_fn)(void) = NULL, (*clear_fn)(void) = NULL;
    cudaError_t (*gk_fn)(void**, void const*) = NULL;
    if (peek_raw)
    {
        memcpy(&peek_fn, &peek_raw, sizeof(peek_fn));
        if (peek_fn() != 0)
            return;
    }
    memcpy(&gk_fn, &gk_raw, sizeof(gk_fn));
    void* kern = NULL;
    cudaError_t gk_rc = gk_fn(&kern, func);
    if (peek_fn && peek_fn() != 0)
    {
        void* clear_raw = cbts_resolve_slot(&g_real_cudaGetLastError_ptr, "cudaGetLastError", 0);
        if (clear_raw)
        {
            memcpy(&clear_fn, &clear_raw, sizeof(clear_fn));
            (void) clear_fn();
        }
    }
    if (gk_rc == 0 && kern)
    {
        cbts_resolve_drv_sym(kern, 1, out, cap);
        if (out[0] != '\0' && cap <= CBTS_MAX_SYM_LEN)
            cbts_host_func_store_cache(sl, func, cur_dl, out, from_dladdr_out);
    }
}

static void cbts_resolve_drv_kern_params(void const* params, int is_v2, char* sym, size_t cap)
{
    sym[0] = '\0';
    if (!params || !cbts_is_active_owner())
    {
        return;
    }
    if (is_v2)
    {
        cbts_CUkernelNodeParamsV2_t const* p2 = (cbts_CUkernelNodeParamsV2_t const*) params;
        if (p2->func)
        {
            cbts_resolve_drv_sym(p2->func, 0, sym, cap);
        }
        if (!sym[0] && p2->kern)
        {
            cbts_resolve_drv_sym(p2->kern, 1, sym, cap);
        }
    }
    else if (((cbts_CUkernelNodeParamsV1_t const*) params)->func)
    {
        cbts_resolve_drv_sym(((cbts_CUkernelNodeParamsV1_t const*) params)->func, 0, sym, cap);
    }
}

/* --- Pending hash table, unified bag helpers, event capture, and CUgraph introspection --- */

static uint64_t cbts_hash_str(char const* s)
{
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char const* p = (unsigned char const*) s; *p; ++p)
        h = (h ^ (uint64_t) (*p)) * 1099511628211ULL;
    return h;
}

static int cbts_insert_pending_locked(char const* sym)
{
    if (!sym || !sym[0])
        return 0;
    cbts_ensure_c_roster_ticket();
    int truncated = 0;
    size_t raw_len = strnlen(sym, CBTS_MAX_SYM_LEN);
    if (raw_len >= CBTS_MAX_SYM_LEN - 1)
    {
        cbts_mark_overflow();
        raw_len = CBTS_MAX_SYM_LEN - 1;
        truncated = 1;
    }
    size_t cur_cnt = atomic_load_explicit(&g_pending_count, memory_order_relaxed);
    if (cur_cnt >= (CBTS_MAX_PENDING * 3) / 4)
    {
        cbts_mark_overflow();
        return 0;
    }
    uint64_t mask = CBTS_MAX_PENDING - 1, idx = cbts_hash_str(sym) & mask;
    for (size_t step = 0; step < CBTS_MAX_PENDING; ++step)
    {
        if (!g_pending_used[idx])
        {
            char* dup = (char*) malloc(raw_len + 1);
            if (!dup)
            {
                cbts_mark_overflow();
                return 0;
            }
            memcpy(dup, sym, raw_len);
            dup[raw_len] = '\0';
            g_pending[idx] = dup;
            g_pending_used[idx] = 1;
            atomic_store_explicit(&g_pending_count, cur_cnt + 1, memory_order_release);
            return truncated ? 0 : 1;
        }
        if (g_pending[idx] && strncmp(g_pending[idx], sym, raw_len) == 0 && g_pending[idx][raw_len] == '\0')
            return truncated ? 0 : 1;
        idx = (idx + 1) & mask;
    }
    cbts_mark_overflow();
    return 0;
}

static char const* cbts_bag_symbol(cbts_bag_t const* bag, size_t i)
{
    cbts_symbols_t const* s = bag->symbols;
    return (char const*) s + s->capacity - s->offsets[i];
}

static void cbts_bag_append(cbts_bag_t* bag, char const* raw_sym)
{
    if (!bag || !raw_sym || !raw_sym[0])
        return;
    char trunc_buf[CBTS_MAX_SYM_LEN];
    char const* sym = raw_sym;
    size_t len = strnlen(raw_sym, CBTS_MAX_SYM_LEN);
    if (len >= CBTS_MAX_SYM_LEN - 1)
    {
        cbts_mark_overflow();
        len = CBTS_MAX_SYM_LEN - 1;
        memcpy(trunc_buf, raw_sym, len);
        trunc_buf[len] = '\0';
        sym = trunc_buf;
    }
    size_t lo = 0, hi = bag->count;
    while (lo < hi)
    {
        size_t mid = lo + (hi - lo) / 2;
        int cmp = strcmp(cbts_bag_symbol(bag, mid), sym);
        if (cmp == 0)
            return;
        if (cmp < 0)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (bag->count >= CBTS_MAX_GRAPH_KERNELS)
    {
        bag->has_unknown = 1;
        cbts_mark_overflow();
        return;
    }
    size_t const bytes = len + 1;
    cbts_symbols_t* s = bag->symbols;
    size_t const used = s ? s->used : 0;
    size_t const index_bytes = bag->count * sizeof(*s->offsets);
    size_t const need = sizeof(*s) + index_bytes + sizeof(*s->offsets) + used + bytes;
    if (!s || s->refs > 1 || need > s->capacity)
    {
        size_t const limit = sizeof(*s) + CBTS_MAX_GRAPH_KERNELS * (CBTS_MAX_SYM_LEN + sizeof(*s->offsets));
        size_t capacity = s ? s->capacity : CBTS_MAX_SYM_LEN;
        while (capacity < need)
            capacity *= 2;
        if (capacity > limit)
            capacity = limit;
        cbts_symbols_t* next = (cbts_symbols_t*) malloc(capacity);
        if (!next)
        {
            bag->has_unknown = 1;
            cbts_mark_loss_and_overflow();
            return;
        }
        next->refs = 1;
        next->capacity = capacity;
        next->used = used;
        if (s)
        {
            memcpy(next->offsets, s->offsets, index_bytes);
            memcpy((char*) next + capacity - used, (char const*) s + s->capacity - used, used);
            cbts_symbols_release(s);
        }
        bag->symbols = s = next;
    }
    memmove(s->offsets + lo + 1, s->offsets + lo, (bag->count - lo) * sizeof(*s->offsets));
    s->used += bytes;
    memcpy((char*) s + s->capacity - s->used, sym, bytes);
    s->offsets[lo] = s->used;
    ++bag->count;
}

static cbts_bag_t* cbts_bag_get_locked(cbts_bag_t* arr, size_t cap, void* handle, int alloc, int loss_on_full)
{
    if (!handle)
        return NULL;
    cbts_bag_t* free_slot = NULL;
    for (size_t i = 0; i < cap; ++i)
    {
        if (arr[i].handle == handle)
            return &arr[i];
        if (!free_slot && !arr[i].handle)
            free_slot = &arr[i];
        if (!arr[i].visited)
            break;
    }
    if (!alloc)
        return NULL;
    if (!free_slot)
    {
        cbts_mark_taint(loss_on_full, 1);
        return NULL;
    }
    cbts_bag_reset(free_slot);
    free_slot->visited = 1;
    free_slot->handle = free_slot->origin = handle;
    return free_slot;
}

static void cbts_bag_merge_locked(cbts_bag_t* dst, cbts_bag_t const* src)
{
    dst->has_unknown |= src->has_unknown;
    if (!src->symbols || dst->symbols == src->symbols)
        return;
    if (!dst->symbols)
    {
        dst->symbols = src->symbols;
        ++dst->symbols->refs;
        dst->count = src->count;
        return;
    }
    for (size_t i = 0; i < src->count; ++i)
        cbts_bag_append(dst, cbts_bag_symbol(src, i));
}

static void cbts_evict_bag_handle(cbts_bag_t* arr, size_t cap, void* handle)
{
    if (!handle || !cbts_is_active_owner())
        return;
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* b = cbts_bag_get_locked(arr, cap, handle, 0, 0);
    if (b)
    {
        cbts_bag_reset(b);
        if (arr == g_graph_execs)
            atomic_fetch_add_explicit(&g_graph_exec_mut_gen, 1, memory_order_release);
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_sync_active_captures_locked(void)
{
    size_t n = 0;
    for (size_t i = 0; i < CBTS_MAX_STREAMS; ++i)
        if (g_capturing_streams[i].handle != NULL)
            ++n;
    atomic_store_explicit(&g_active_captures, n, memory_order_release);
}

static int cbts_record_direct_launch(char const* sym, void* stream, int is_ptsz, uint64_t entry_epoch)
{
    if (!cbts_is_active_owner())
        return 0;
    int inserted_ok = 0;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 0, 0);
    int epoch_switched
        = (entry_epoch != 0 && entry_epoch != atomic_load_explicit(&g_drain_epoch, memory_order_acquire));
    if (!sym || !sym[0])
    {
        if (epoch_switched)
            cbts_mark_loss_and_overflow();
        else
            cbts_mark_loss();
        if (s_bag)
            s_bag->has_unknown = 1;
    }
    else
    {
        if (!epoch_switched)
        {
            inserted_ok = cbts_insert_pending_locked(sym);
        }
        else
        {
            cbts_mark_loss_and_overflow();
        }
        if (s_bag)
        {
            cbts_bag_append(s_bag, sym);
        }
    }
    pthread_mutex_unlock(&g_mu);
    return inserted_ok;
}

/* Drops the bag of stream `key` and every stream or event bag joined into the capture rooted at `root`. */
static void cbts_reset_capture_family_locked(void* key, void* root)
{
    for (size_t i = 0; i < CBTS_MAX_STREAMS; ++i)
        if (g_capturing_streams[i].handle
            && (g_capturing_streams[i].handle == key || g_capturing_streams[i].origin == root))
            cbts_bag_reset(&g_capturing_streams[i]);
    for (size_t i = 0; i < CBTS_MAX_EVENTS; ++i)
        if (g_captured_events[i].handle && g_captured_events[i].origin == root)
            cbts_bag_reset(&g_captured_events[i]);
    cbts_sync_active_captures_locked();
}

static void cbts_record_stream_begin_capture(void* stream, int is_ptsz)
{
    if (!cbts_is_active_owner())
    {
        return;
    }
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_reset_capture_family_locked(key, key);
    (void) cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 1, 0);
    cbts_sync_active_captures_locked();
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_event_record(void* event, void* stream, int is_ptsz)
{
    if (!event || !cbts_is_active_owner())
        return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 0, 0);
    if (s_bag)
    {
        cbts_bag_t* e_bag = cbts_bag_get_locked(g_captured_events, CBTS_MAX_EVENTS, event, 1, 0);
        if (e_bag)
        {
            cbts_bag_reset(e_bag);
            e_bag->handle = event;
            e_bag->origin = s_bag->origin;
            cbts_bag_merge_locked(e_bag, s_bag);
        }
        else
        {
            s_bag->has_unknown = 1;
        }
    }
    else
    {
        cbts_bag_t* old_ev = cbts_bag_get_locked(g_captured_events, CBTS_MAX_EVENTS, event, 0, 0);
        if (old_ev)
            cbts_bag_reset(old_ev);
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_stream_wait_event(void* stream, void* event, int is_ptsz)
{
    if (!event || !cbts_is_active_owner())
        return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* e_bag = cbts_bag_get_locked(g_captured_events, CBTS_MAX_EVENTS, event, 0, 0);
    if (e_bag && e_bag->origin && cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, e_bag->origin, 0, 0))
    {
        cbts_bag_t* dst = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 1, 0);
        if (dst)
        {
            if (dst->origin == key && key != e_bag->origin && dst->count == 0 && !dst->has_unknown)
                dst->origin = e_bag->origin;
            cbts_bag_merge_locked(dst, e_bag);
        }
        cbts_sync_active_captures_locked();
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_stream_host_func(void* stream, int is_ptsz)
{
    if (!cbts_is_active_owner())
        return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 0, 0);
    if (s_bag)
        s_bag->has_unknown = 1;
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_stream_destroy(void* stream)
{
    if (!stream || !cbts_is_active_owner())
        return;
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, stream, 0, 0);
    if (s_bag)
        cbts_reset_capture_family_locked(stream, s_bag->origin);
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_stream_end_capture(void* stream, void* graph, int is_ptsz)
{
    if (!cbts_is_active_owner())
        return;
    void* key = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, key, 0, 0);
    if (graph)
    {
        cbts_bag_t* g_bag = cbts_bag_get_locked(g_graphs, CBTS_MAX_GRAPHS, graph, 1, 1);
        if (g_bag)
        {
            if (s_bag)
                cbts_bag_merge_locked(g_bag, s_bag);
            else
                g_bag->has_unknown = 1;
        }
    }
    cbts_reset_capture_family_locked(key, s_bag ? s_bag->origin : key);
    pthread_mutex_unlock(&g_mu);
}

static void cbts_extract_kern_params_sym(int is_drv, int is_v2, void const* p, char* sym, size_t cap)
{
    sym[0] = '\0';
    if (!p)
        return;
    if (is_drv)
        cbts_resolve_drv_kern_params(p, is_v2, sym, cap);
    else if (((cbts_cudaKernelNodeParams_t const*) p)->func)
        cbts_resolve_host_func(((cbts_cudaKernelNodeParams_t const*) p)->func, sym, cap, NULL);
}

static int cbts_introspect_graph_recursive(void* graph, cbts_bag_t* out, int depth)
{
    if (!graph || !out || !cbts_is_active_owner())
    {
        return 0;
    }
    if (depth > 16)
    {
        out->has_unknown = 1;
        return 1;
    }
    void* drv_gn = cbts_resolve_slot(&g_real_cuGraphGetNodes_ptr, "cuGraphGetNodes", 1);
    void* drv_nt = cbts_resolve_slot(&g_real_cuGraphNodeGetType_ptr, "cuGraphNodeGetType", 1);
    int use_drv = (drv_gn != NULL && drv_nt != NULL);
    void* gn_raw = use_drv ? drv_gn : cbts_resolve_slot(&g_real_cudaGraphGetNodes_ptr, "cudaGraphGetNodes", 0);
    void* nt_raw = use_drv ? drv_nt : cbts_resolve_slot(&g_real_cudaGraphNodeGetType_ptr, "cudaGraphNodeGetType", 0);
    if (!gn_raw || !nt_raw)
        return 0;
    CUresult (*get_nodes)(void*, void**, size_t*) = NULL;
    CUresult (*get_type)(void*, int*) = NULL;
    memcpy(&get_nodes, &gn_raw, sizeof(get_nodes));
    memcpy(&get_type, &nt_raw, sizeof(get_type));

    size_t num_nodes = 0;
    if (get_nodes(graph, NULL, &num_nodes) != 0)
        return 0;
    if (num_nodes == 0)
        return 1;
    void* stack_nodes[128];
    void** nodes = (num_nodes <= 128) ? stack_nodes : (void**) malloc(num_nodes * sizeof(void*));
    if (!nodes)
    {
        out->has_unknown = 1;
        return 1;
    }
    int ok = (get_nodes(graph, nodes, &num_nodes) == 0);
    for (size_t i = 0; ok && i < num_nodes; ++i)
    {
        int ntype = -1;
        if (get_type(nodes[i], &ntype) != 0)
            out->has_unknown = 1;
        else if (ntype == CBTS_NODE_TYPE_KERNEL)
        {
            char sym[CBTS_MAX_SYM_LEN] = {0};
            void* kp2 = use_drv
                ? cbts_resolve_slot(&g_real_cuGraphKernelNodeGetParamsV2_ptr, "cuGraphKernelNodeGetParams_v2", 1)
                : NULL;
            void* kp = use_drv
                ? (kp2 ? kp2
                       : cbts_resolve_slot(&g_real_cuGraphKernelNodeGetParamsV1_ptr, "cuGraphKernelNodeGetParams", 1))
                : cbts_resolve_slot(&g_real_cudaGraphKernelNodeGetParams_ptr, "cudaGraphKernelNodeGetParams", 0);
            if (kp)
            {
                CUresult (*fn)(void*, void*) = NULL;
                cbts_CUkernelNodeParamsV2_t p = {0};
                memcpy(&fn, &kp, sizeof(fn));
                if (fn(nodes[i], &p) == 0)
                    cbts_extract_kern_params_sym(use_drv, kp2 != NULL, &p, sym, sizeof(sym));
            }
            if (sym[0])
                cbts_bag_append(out, sym);
            else
                out->has_unknown = 1;
        }
        else if (ntype == CBTS_NODE_TYPE_GRAPH)
        {
            void* cg_raw = use_drv
                ? cbts_resolve_slot(&g_real_cuGraphChildGraphNodeGetGraph_ptr, "cuGraphChildGraphNodeGetGraph", 1)
                : cbts_resolve_slot(&g_real_cudaGraphChildGraphNodeGetGraph_ptr, "cudaGraphChildGraphNodeGetGraph", 0);
            void* child_graph = NULL;
            if (cg_raw)
            {
                CUresult (*cg_fn)(void*, void**) = NULL;
                memcpy(&cg_fn, &cg_raw, sizeof(cg_fn));
                if (cg_fn(nodes[i], &child_graph) != 0)
                    child_graph = NULL;
            }
            if (!child_graph || !cbts_introspect_graph_recursive(child_graph, out, depth + 1))
                out->has_unknown = 1;
        }
        else if (ntype == CBTS_NODE_TYPE_HOST || ntype == CBTS_NODE_TYPE_CONDITIONAL)
            out->has_unknown = 1;
    }
    if (nodes != stack_nodes)
        free(nodes);
    return ok;
}

static void cbts_init_or_taint_bag(cbts_bag_t* table, void* handle, int reset_clean)
{
    if (!handle || !cbts_is_active_owner())
        return;
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* b = cbts_bag_get_locked(table, CBTS_MAX_GRAPHS, handle, 1, 1);
    if (b)
    {
        if (reset_clean)
        {
            cbts_bag_reset(b);
            b->handle = b->origin = handle;
        }
        else
            b->has_unknown = 1;
        b->flushed_pending_gen = 0;
        if (table == g_graph_execs)
            atomic_fetch_add_explicit(&g_graph_exec_mut_gen, 1, memory_order_release);
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_sync_graph_from_source(
    cbts_bag_t* dst_table, void* dst_handle, void* src_graph, int introspect_mode, int replace_dst)
{
    if (!dst_handle || !cbts_is_active_owner())
    {
        return;
    }
    cbts_bag_t intro = {0};
    int ok = (introspect_mode == 2) ? cbts_introspect_graph_recursive(dst_handle, &intro, 0) : 0;
    if (!ok && introspect_mode > 0 && src_graph)
        ok = cbts_introspect_graph_recursive(src_graph, &intro, 0);
    pthread_mutex_lock(&g_mu);
    int existed = (cbts_bag_get_locked(dst_table, CBTS_MAX_GRAPHS, dst_handle, 0, 0) != NULL);
    cbts_bag_t* dst = cbts_bag_get_locked(dst_table, CBTS_MAX_GRAPHS, dst_handle, 1, 1);
    cbts_bag_t* src = cbts_bag_get_locked(g_graphs, CBTS_MAX_GRAPHS, src_graph, 0, 0);
    if (dst)
    {
        if (replace_dst && dst != src)
        {
            cbts_bag_reset(dst);
            dst->handle = dst->origin = dst_handle;
        }
        else if (dst_table == g_graph_execs && !replace_dst && !existed)
        {
            dst->has_unknown = 1;
        }
        if (introspect_mode > 0)
        {
            if (ok)
            {
                cbts_bag_merge_locked(dst, &intro);
                if (src && !(replace_dst && introspect_mode == 3 && !src->has_unknown))
                    cbts_bag_merge_locked(dst, src);
            }
            else
            {
                cbts_bag_merge_locked(dst, &intro);
                if (src)
                    cbts_bag_merge_locked(dst, src);
                dst->has_unknown = 1;
            }
        }
        else if (src)
        {
            cbts_bag_merge_locked(dst, src);
        }
        else
        {
            dst->has_unknown = 1;
        }
        dst->flushed_pending_gen = 0;
        if (dst_table == g_graph_execs)
            atomic_fetch_add_explicit(&g_graph_exec_mut_gen, 1, memory_order_release);
    }
    cbts_bag_reset(&intro);
    pthread_mutex_unlock(&g_mu);
}

/* Single-node parameter updates (`*KernelNodeSetParams`) conservatively union `sym` into the bag
 * rather than deleting prior node kernels without per-node handle maps; whole-graph `GraphExecUpdate`
 * replaces the bag from the walked update graph. */
static void cbts_record_bag_kernel_sym(
    cbts_bag_t* table, void* handle, char const* sym, int taint_if_new, int is_mutation)
{
    if (!handle || !cbts_is_active_owner())
        return;
    pthread_mutex_lock(&g_mu);
    cbts_bag_t* b = cbts_bag_get_locked(table, CBTS_MAX_GRAPHS, handle, !taint_if_new, 1);
    if (!b && taint_if_new && (b = cbts_bag_get_locked(table, CBTS_MAX_GRAPHS, handle, 1, 1)) != NULL)
        b->has_unknown = 1;
    if (b)
    {
        if (sym && sym[0])
            cbts_bag_append(b, sym);
        else
            b->has_unknown = 1;
        if (is_mutation && table == g_graphs)
            b->has_unknown = 1;
        b->flushed_pending_gen = 0;
        if (table == g_graph_execs)
            atomic_fetch_add_explicit(&g_graph_exec_mut_gen, 1, memory_order_release);
    }
    pthread_mutex_unlock(&g_mu);
}

static void cbts_record_graph_launch(void* graph_exec, void* stream, int is_ptsz, uint64_t entry_epoch)
{
    if (!cbts_is_active_owner())
        return;
    uint64_t cur_mg = atomic_load_explicit(&g_graph_exec_mut_gen, memory_order_acquire);
    uint64_t cur_pg = atomic_load_explicit(&g_pending_clear_gen, memory_order_acquire);
    if (graph_exec && atomic_load_explicit(&g_active_captures, memory_order_acquire) == 0
        && (entry_epoch == 0 || entry_epoch == atomic_load_explicit(&g_drain_epoch, memory_order_acquire))
        && cbts_graph_exec_fast_recorded(graph_exec, cur_mg, cur_pg))
    {
        return;
    }
    void* skey = cbts_normalize_stream_key(stream, is_ptsz);
    pthread_mutex_lock(&g_mu);
    uint64_t cur_epoch = atomic_load_explicit(&g_drain_epoch, memory_order_acquire);
    cur_mg = atomic_load_explicit(&g_graph_exec_mut_gen, memory_order_acquire);
    cur_pg = atomic_load_explicit(&g_pending_clear_gen, memory_order_acquire);
    int epoch_switched = (entry_epoch != 0 && entry_epoch != cur_epoch);
    cbts_bag_t* e_bag = cbts_bag_get_locked(g_graph_execs, CBTS_MAX_GRAPHS, graph_exec, 0, 0);
    cbts_bag_t* s_bag = cbts_bag_get_locked(g_capturing_streams, CBTS_MAX_STREAMS, skey, 0, 0);
    if (!e_bag)
    {
        if (epoch_switched)
            cbts_mark_loss_and_overflow();
        else
            cbts_mark_loss();
        if (s_bag)
            s_bag->has_unknown = 1;
    }
    else
    {
        if (epoch_switched)
        {
            cbts_mark_loss_and_overflow();
        }
        else
        {
            if (e_bag->flushed_pending_gen != cur_pg)
            {
                int all_ok = 1;
                for (size_t i = 0; i < e_bag->count; ++i)
                {
                    if (!cbts_insert_pending_locked(cbts_bag_symbol(e_bag, i)))
                        all_ok = 0;
                }
                if (all_ok && !e_bag->has_unknown)
                {
                    e_bag->flushed_pending_gen = cur_pg;
                    if (!s_bag && graph_exec)
                        cbts_graph_exec_stamp_fast_locked(graph_exec, cur_mg, cur_pg);
                }
            }
            if (e_bag->has_unknown)
            {
                cbts_mark_loss();
            }
        }
        if (s_bag)
        {
            cbts_bag_merge_locked(s_bag, e_bag);
        }
    }
    pthread_mutex_unlock(&g_mu);
}

/* --- Exported control / drain / simulation API consumed by Python `NativePortalTracker` --- */

#define CBTS_EXPORT_FN(RET, SYM, PARAMS, BODY)                                                                         \
    __attribute__((visibility("default"))) RET SYM PARAMS                                                              \
    {                                                                                                                  \
        BODY;                                                                                                          \
    }

CBTS_EXPORT_FN(int, cbts_cuda_probe_ready, (void), return cbts_is_active_owner() ? 1 : 0)
CBTS_EXPORT_FN(int, cbts_cuda_has_dlsym_interposer, (void), if (!cbts_is_active_owner()) return 0;
               if (atomic_load_explicit(&g_dlsym_entered, memory_order_relaxed)) return 1;
               cbts_dlsym_fn rf = cbts_get_real_dlsym(); void* cur = rf ? rf(RTLD_DEFAULT, "dlsym") : NULL;
               return (cur && cbts_is_self_addr(cur)) ? 1 : 0)
CBTS_EXPORT_FN(int, cbts_cuda_consume_overflow, (void),
    return cbts_is_active_owner() ? atomic_exchange_explicit(&g_overflow_taint, 0, memory_order_acq_rel) : 0)
CBTS_EXPORT_FN(int, cbts_cuda_consume_loss, (void),
    return cbts_is_active_owner() ? atomic_exchange_explicit(&g_loss_taint, 0, memory_order_acq_rel) : 0)

static void cbts_free_pending_locked(void)
{
    atomic_fetch_add_explicit(&g_pending_clear_gen, 1, memory_order_acq_rel);
    for (size_t i = 0; i < CBTS_MAX_PENDING; ++i)
    {
        if (g_pending_used[i] || g_pending[i])
        {
            free(g_pending[i]);
            g_pending[i] = NULL;
            g_pending_used[i] = 0;
        }
    }
}

static void cbts_release_snapshots(void)
{
    if (atomic_load_explicit(&g_owner_pid, memory_order_acquire) != getpid() || pthread_mutex_trylock(&g_mu) != 0)
        return;
    cbts_free_pending_locked();
    for (size_t i = 0; i < CBTS_MAX_STREAMS; ++i)
        cbts_bag_reset(&g_capturing_streams[i]);
    cbts_sync_active_captures_locked();
    for (size_t i = 0; i < CBTS_MAX_EVENTS; ++i)
        cbts_bag_reset(&g_captured_events[i]);
    for (size_t i = 0; i < CBTS_MAX_GRAPHS; ++i)
    {
        cbts_bag_reset(&g_graphs[i]);
        cbts_bag_reset(&g_graph_execs[i]);
    }
    atomic_fetch_add_explicit(&g_graph_exec_mut_gen, 1, memory_order_release);
    pthread_mutex_unlock(&g_mu);
}

__attribute__((visibility("default"))) int cbts_cuda_hook_abi_version(void)
{
    return 2;
}

__attribute__((visibility("default"))) void cbts_cuda_disable_in_process(void)
{
    pid_t cur = getpid();
    pid_t owner = atomic_load_explicit(&g_owner_pid, memory_order_acquire);
    atomic_store_explicit(&g_disabled, 1, memory_order_release);
    if (owner != cur)
        return;
    cbts_unlink_own_c_roster_ticket();
    atomic_store_explicit(&g_pending_count, 0, memory_order_release);
    atomic_store_explicit(&g_overflow_taint, 0, memory_order_release);
    atomic_store_explicit(&g_loss_taint, 0, memory_order_release);
    if (pthread_mutex_trylock(&g_mu) == 0)
    {
        cbts_free_pending_locked();
        pthread_mutex_unlock(&g_mu);
    }
    cbts_release_snapshots();
}

__attribute__((visibility("default"))) void cbts_cuda_set_process_uid(char const* uid)
{
    if (!cbts_is_active_owner())
        return;
    pid_t cur = getpid();
    int saved_errno = errno;
    pthread_mutex_lock(&g_roster_mu);
    if (uid && uid[0])
    {
        size_t n = strnlen(uid, sizeof(g_own_process_uid) - 1);
        memcpy(g_own_process_uid, uid, n);
        g_own_process_uid[n] = '\0';
        atomic_store_explicit(&g_uid_owner_pid, (int) cur, memory_order_release);
    }
    else
    {
        g_own_process_uid[0] = '\0';
        atomic_store_explicit(&g_uid_owner_pid, 0, memory_order_release);
    }
    if (atomic_load_explicit(&g_own_roster_pid, memory_order_relaxed) == (int) cur && g_own_roster_path[0]
        && g_own_process_uid[0])
    {
        char const* stage_env = getenv("CBTS_STAGE");
        char tmp_p[4128];
        int nt = snprintf(tmp_p, sizeof(tmp_p), "%s.tmp.%ld", g_own_roster_path, (long) cur);
        if (nt > 0 && (size_t) nt < sizeof(tmp_p))
        {
            int fd = open(tmp_p, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (fd >= 0)
            {
                int ok = cbts_write_roster_fd(fd, stage_env, (long) cur, g_own_process_uid, g_own_roster_init_test);
                if (close(fd) != 0 || !ok || rename(tmp_p, g_own_roster_path) != 0)
                    unlink(tmp_p);
            }
        }
    }
    pthread_mutex_unlock(&g_roster_mu);
    errno = saved_errno;
}

__attribute__((visibility("default"))) void cbts_cuda_notify_python_final_saved(void)
{
    if (!cbts_is_active_owner())
        return;
    pthread_mutex_lock(&g_mu);
    atomic_store_explicit(&g_python_final_saved, 1, memory_order_release);
    if (atomic_load_explicit(&g_pending_count, memory_order_acquire) == 0
        && atomic_load_explicit(&g_overflow_taint, memory_order_acquire) == 0
        && atomic_load_explicit(&g_loss_taint, memory_order_acquire) == 0)
    {
        cbts_unlink_own_c_roster_ticket();
    }
    pthread_mutex_unlock(&g_mu);
}

#define CBTS_DRAIN_NO_EPOCH_BUMP ((size_t) 1 << (sizeof(size_t) * 8 - 2))

__attribute__((visibility("default"))) size_t cbts_cuda_drain_kernels(char* out_buf, size_t buf_cap)
{
    int bump_epoch = (buf_cap & CBTS_DRAIN_NO_EPOCH_BUMP) == 0;
    buf_cap &= ~CBTS_DRAIN_NO_EPOCH_BUMP;
    if (!cbts_is_active_owner())
    {
        return 0;
    }
    if (!out_buf && buf_cap == (~(size_t) 0 & ~CBTS_DRAIN_NO_EPOCH_BUMP))
    {
        pthread_mutex_lock(&g_mu);
        if (bump_epoch)
        {
            atomic_fetch_add_explicit(&g_drain_epoch, 1, memory_order_acq_rel);
        }
        pthread_mutex_unlock(&g_mu);
        return 0;
    }
    if (out_buf && buf_cap > 0)
    {
        out_buf[0] = '\0';
    }
    atomic_store_explicit(&g_drained_by_python, 1, memory_order_release);
    if (!out_buf || buf_cap < 2)
    {
        return 0;
    }
    size_t written = 0;
    pthread_mutex_lock(&g_mu);
    atomic_fetch_add_explicit(&g_pending_clear_gen, 1, memory_order_acq_rel);
    if (bump_epoch)
    {
        atomic_fetch_add_explicit(&g_drain_epoch, 1, memory_order_acq_rel);
    }
    for (size_t i = 0; i < CBTS_MAX_PENDING; ++i)
    {
        if (!g_pending_used[i] || !g_pending[i])
        {
            continue;
        }
        size_t len = strlen(g_pending[i]);
        if (written + len + 1 >= buf_cap)
        {
            if (written > 0)
            {
                break;
            }
            cbts_mark_overflow();
        }
        else
        {
            memcpy(out_buf + written, g_pending[i], len);
            out_buf[written + len] = '\n';
            written += len + 1;
        }
        free(g_pending[i]);
        g_pending[i] = NULL;
        g_pending_used[i] = 0;
        size_t cnt = atomic_load_explicit(&g_pending_count, memory_order_relaxed);
        if (cnt > 0)
        {
            atomic_store_explicit(&g_pending_count, cnt - 1, memory_order_release);
        }
    }
    out_buf[written] = '\0';
    pthread_mutex_unlock(&g_mu);
    return written;
}

static void cbts_sim_fmt_and_rec(char const* kname, void* h, int is_graph)
{
    if ((!h && is_graph) || !cbts_is_active_owner())
        return;
    char buf[CBTS_MAX_SYM_LEN] = {0};
    cbts_format_kernel_sym(kname, buf, sizeof(buf));
    if (is_graph)
        cbts_record_bag_kernel_sym(g_graphs, h, buf, 0, 0);
    else
        cbts_record_direct_launch(buf, h, 0, 0);
}

CBTS_EXPORT_FN(void, cbts_cuda_simulate_graph_add_kernel_node, (void* g, char const* k), cbts_sim_fmt_and_rec(k, g, 1))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_launch, (char const* k, void* s), cbts_sim_fmt_and_rec(k, s, 0))

CBTS_EXPORT_FN(void, cbts_cuda_simulate_stream_begin_capture, (void* s), cbts_record_stream_begin_capture(s, 0))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_stream_end_capture, (void* s, void* g), cbts_record_stream_end_capture(s, g, 0))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_graph_instantiate, (void* ge, void* g),
    cbts_sync_graph_from_source(g_graph_execs, ge, g, 0, 1))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_graph_launch, (void* ge), cbts_record_graph_launch(ge, NULL, 0, 0))
CBTS_EXPORT_FN(void, cbts_cuda_simulate_graph_destroy, (void* g), cbts_evict_bag_handle(g_graphs, CBTS_MAX_GRAPHS, g))
CBTS_EXPORT_FN(
    void, cbts_cuda_simulate_graph_exec_destroy, (void* ge), cbts_evict_bag_handle(g_graph_execs, CBTS_MAX_GRAPHS, ge))
/* --- Shared execution helpers for CUDA Runtime, Driver, and dynamic pool interceptors --- */

#define CBTS_DEF_EXEC(NAME, SIG_ARGS, PARAMS, CALL_ARGS, POST_STMT)                                                    \
    static int NAME PARAMS                                                                                             \
    {                                                                                                                  \
        int(*fn) SIG_ARGS = NULL;                                                                                      \
        if (!raw_fn)                                                                                                   \
            return CBTS_MISS_ERR(is_drv);                                                                              \
        memcpy(&fn, &raw_fn, sizeof(fn));                                                                              \
        uint64_t ep = atomic_load_explicit(&g_drain_epoch, memory_order_acquire);                                      \
        (void) ep;                                                                                                     \
        int rc = fn CALL_ARGS;                                                                                         \
        if (rc == 0)                                                                                                   \
        {                                                                                                              \
            POST_STMT;                                                                                                 \
        }                                                                                                              \
        return rc;                                                                                                     \
    }

static void cbts_post_launch(int is_drv, int is_kern_obj, void const* target, void* s, int is_ptsz, uint64_t ep)
{
    if (!cbts_is_active_owner())
        return;
    if (!is_drv && !is_kern_obj && target != NULL)
    {
        uint64_t cur_dl = atomic_load_explicit(&g_dlclose_gen, memory_order_acquire);
        uint64_t cur_pg = atomic_load_explicit(&g_pending_clear_gen, memory_order_acquire);
        if ((ep == 0 || ep == atomic_load_explicit(&g_drain_epoch, memory_order_acquire))
            && atomic_load_explicit(&g_active_captures, memory_order_acquire) == 0
            && cbts_host_func_fast_recorded(target, cur_dl, cur_pg))
        {
            return;
        }
        char sym[CBTS_MAX_SYM_LEN];
        int from_dladdr = 0;
        cbts_resolve_host_func(target, sym, sizeof(sym), &from_dladdr);
        int ins_ok = cbts_record_direct_launch(sym, s, is_ptsz, ep);
        if (ins_ok && from_dladdr && atomic_load_explicit(&g_dlclose_gen, memory_order_acquire) == cur_dl
            && atomic_load_explicit(&g_pending_clear_gen, memory_order_acquire) == cur_pg)
        {
            cbts_host_func_stamp_pending(target, cur_dl, cur_pg);
        }
        return;
    }
    char sym[CBTS_MAX_SYM_LEN];
    cbts_resolve_drv_sym((void*) target, is_kern_obj, sym, sizeof(sym));
    (void) cbts_record_direct_launch(sym, s, is_ptsz, ep);
}

static void cbts_post_node_op(int is_exec, int is_drv, int mode, void* h, void const* p, int is_mut)
{
    if (!h || !cbts_is_active_owner())
    {
        return;
    }
    cbts_bag_t* tbl = is_exec ? g_graph_execs : g_graphs;
    if (mode == 0)
    {
        cbts_sync_graph_from_source(tbl, h, (void*) p, 1, 0);
    }
    else if (mode == 1)
    {
        cbts_init_or_taint_bag(tbl, h, 0);
    }
    else if (mode <= 4)
    {
        char sym[CBTS_MAX_SYM_LEN];
        cbts_extract_kern_params_sym(is_drv, mode == 4, p, sym, sizeof(sym));
        cbts_record_bag_kernel_sym(tbl, h, sym, is_exec, is_mut);
    }
    else
    {
        cbts_genericNodeParams_t const* gp = (cbts_genericNodeParams_t const*) p;
        if (!gp || gp->type == CBTS_NODE_TYPE_HOST || gp->type == CBTS_NODE_TYPE_CONDITIONAL
            || ((is_exec || is_mut) && gp->type == CBTS_NODE_TYPE_GRAPH))
            cbts_init_or_taint_bag(tbl, h, 0);
        else if (gp->type == CBTS_NODE_TYPE_KERNEL)
        {
            char sym[CBTS_MAX_SYM_LEN];
            cbts_extract_kern_params_sym(is_drv, 1, &gp->u.kern, sym, sizeof(sym));
            cbts_record_bag_kernel_sym(tbl, h, sym, is_exec, is_mut);
        }
        else if (gp->type == CBTS_NODE_TYPE_GRAPH)
        {
            cbts_sync_graph_from_source(g_graphs, h, gp->u.child_graph, 1, 0);
        }
    }
}

CBTS_DEF_EXEC(cbts_exec_rt_launch, (void const*, cbts_dim3_t, cbts_dim3_t, void**, size_t, cudaStream_t),
    (void* raw_fn, int is_drv, int is_kern_obj, int is_ptsz, void const* t, cbts_dim3_t gd, cbts_dim3_t bd, void** a,
        size_t sm, cudaStream_t s),
    (t, gd, bd, a, sm, s), cbts_post_launch(0, is_kern_obj, t, s, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_rt_launch_ex, (cbts_cudaLaunchConfig_t const*, void const*, void**),
    (void* raw_fn, int is_drv, int is_ptsz, cbts_cudaLaunchConfig_t const* cfg, void const* f, void** a), (cfg, f, a),
    cbts_post_launch(0, 0, f, cfg ? cfg->stream : NULL, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_cuLaunchKernel,
    (CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**),
    (void* raw_fn, int is_drv, int is_ptsz, CUfunction f, unsigned g1, unsigned g2, unsigned g3, unsigned b1,
        unsigned b2, unsigned b3, unsigned sm, CUstream s, void** p, void** x),
    (f, g1, g2, g3, b1, b2, b3, sm, s, p, x), cbts_post_launch(1, 0, f, s, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_cuLaunchKernelEx, (cbts_CUlaunchConfig_t const*, CUfunction, void**, void**),
    (void* raw_fn, int is_drv, int is_ptsz, cbts_CUlaunchConfig_t const* cfg, CUfunction f, void** p, void** x),
    (cfg, f, p, x), cbts_post_launch(1, 0, f, cfg ? cfg->hStream : NULL, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_cuLaunchCoop,
    (CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**),
    (void* raw_fn, int is_drv, int is_ptsz, CUfunction f, unsigned g1, unsigned g2, unsigned g3, unsigned b1,
        unsigned b2, unsigned b3, unsigned sm, CUstream s, void** p),
    (f, g1, g2, g3, b1, b2, b3, sm, s, p), cbts_post_launch(1, 0, f, s, is_ptsz, ep))
CBTS_DEF_EXEC(cbts_exec_begin_capture, (void*, int), (void* raw_fn, int is_drv, int is_ptsz, void* s, int m), (s, m),
    cbts_record_stream_begin_capture(s, is_ptsz))
CBTS_DEF_EXEC(cbts_exec_end_capture, (void*, void**), (void* raw_fn, int is_drv, int is_ptsz, void* s, void** g),
    (s, g), if (g) cbts_record_stream_end_capture(s, *g, is_ptsz))
CBTS_DEF_EXEC(cbts_exec_ptr2, (void*, void*), (void* raw_fn, int is_drv, int is_launch, int is_ptsz, void* a, void* b),
    (a, b), (is_launch ? cbts_record_graph_launch(a, b, is_ptsz, ep) : cbts_record_event_record(a, b, is_ptsz)))
CBTS_DEF_EXEC(cbts_exec_ev3, (void*, void*, unsigned),
    (void* raw_fn, int is_drv, int is_wait, int is_ptsz, void* a, void* b, unsigned fl), (a, b, fl),
    (is_wait ? cbts_record_stream_wait_event(a, b, is_ptsz) : cbts_record_event_record(a, b, is_ptsz)))
CBTS_DEF_EXEC(cbts_exec_ptr1, (void*), (void* raw_fn, int is_drv, int kind, void* h), (h),
    (kind < 0 ? (kind <= -3 ? cbts_record_stream_destroy(h) : cbts_record_stream_begin_capture(h, kind == -2))
              : cbts_evict_bag_handle(kind == 0 ? g_captured_events : (kind == 1 ? g_graphs : g_graph_execs),
                  kind == 0 ? CBTS_MAX_EVENTS : CBTS_MAX_GRAPHS, h)))
/* Forward all 4 integer-register arguments (`flags` added in CUDA 13.2+ `cudaLaunchHostFunc_v2` / `cuLaunchHostFunc`
 * >= 13020; ignored harmlessly by 3-argument pre-13.2 targets under SysV x86_64 & AAPCS64). */
CBTS_DEF_EXEC(cbts_exec_host_func4, (void*, void*, void*, unsigned int),
    (void* raw_fn, int is_drv, int is_ptsz, void* s, void* fn_cb, void* ud, unsigned int fl), (s, fn_cb, ud, fl),
    cbts_record_stream_host_func(s, is_ptsz))
CBTS_DEF_EXEC(cbts_exec_graph_create, (void**, unsigned), (void* raw_fn, int is_drv, void** g, unsigned fl), (g, fl),
    if (g && *g) cbts_init_or_taint_bag(g_graphs, *g, 1))
CBTS_DEF_EXEC(cbts_exec_graph_clone, (void**, void*), (void* raw_fn, int is_drv, void** c, void* o), (c, o),
    if (c && *c) cbts_sync_graph_from_source(g_graphs, *c, o, 2, 1))
CBTS_DEF_EXEC(cbts_exec_add_node5, (void**, void*, void const*, size_t, void const*),
    (void* raw_fn, int is_drv, int mode, void** n, void* g, void const* d, size_t nd, void const* p), (n, g, d, nd, p),
    cbts_post_node_op(0, is_drv, mode, g, p, 0))
CBTS_DEF_EXEC(cbts_exec_add_node6, (void**, void*, void const*, void const*, size_t, void const*),
    (void* raw_fn, int is_drv, void** n, void* g, void const* d, void const* ed, size_t nd, void const* p),
    (n, g, d, ed, nd, p), cbts_post_node_op(0, is_drv, 5, g, p, 0))

/*
 * `cudaGraphAddNode` (from CUDA 12.2) is `(node*, graph, deps, numDeps, params)` up to CUDA 12.9 and
 * `(node*, graph, deps, edgeData, numDeps, params)` from CUDA 13.0 (CUDA Runtime API reference 12.9 vs 13.0).
 * All six integer-register arguments are forwarded either way; the version of the forwarding target's runtime
 * only selects which one is `params`. If it is unknown, the graph is marked unknown instead of reading either.
 */
static int cbts_exec_rt_add_node(
    void* raw_fn, void** n, void* g, void const* d, void const* a4, void const* a5, void const* a6)
{
    int (*fn)(void**, void*, void const*, void const*, void const*, void const*) = NULL;
    if (!raw_fn)
        return CBTS_MISS_ERR(0);
    memcpy(&fn, &raw_fn, sizeof(fn));
    int rc = fn(n, g, d, a4, a5, a6);
    if (rc == 0 && g && cbts_is_active_owner())
    {
        int ver = cbts_target_runtime_version(raw_fn);
        if (ver == 0)
            cbts_init_or_taint_bag(g_graphs, g, 0);
        else
            cbts_post_node_op(0, 0, 5, g, ver >= 13000 ? a6 : a5, 0);
    }
    return rc;
}
CBTS_DEF_EXEC(cbts_exec_graph_inst_v1, (void**, void*, void*, char*, size_t),
    (void* raw_fn, int is_drv, void** e, void* g, void* en, char* lb, size_t bs), (e, g, en, lb, bs),
    if (e && *e) cbts_sync_graph_from_source(g_graph_execs, *e, g, 1, 1))
CBTS_DEF_EXEC(cbts_exec_graph_inst_flags, (void**, void*, unsigned long long),
    (void* raw_fn, int is_drv, void** e, void* g, unsigned long long fl), (e, g, fl),
    if (e && *e) cbts_sync_graph_from_source(g_graph_execs, *e, g, 1, 1))
CBTS_DEF_EXEC(cbts_exec_graph_inst_params, (void**, void*, void*),
    (void* raw_fn, int is_drv, void** e, void* g, void* p), (e, g, p),
    if (e && *e) cbts_sync_graph_from_source(g_graph_execs, *e, g, 1, 1))

/*
 * `cudaGraphExecUpdate` is `(exec, graph, errorNode*, result*)` up to CUDA 11.8 and `(exec, graph, resultInfo*)`
 * from CUDA 12.0 (CUDA Runtime API reference 11.8 vs 12.0); the driver keeps the 11.x ABI under the base name
 * `cuGraphExecUpdate`. Both return success only for a performed update. If the runtime ABI is unknown, do not
 * dereference `a3`/`a4` (CUDA 12+ callers pass only 3 arguments); replace the record from `g` and mark it unknown
 * so any subsequent replay reports incomplete capture without emitting stale pre-update kernels.
 */
static void cbts_post_graph_update(int is_drv, void const* target, void* e, void* g, void const* a3, void const* a4)
{
    if (!e || !cbts_is_active_owner())
        return;
    int ver = is_drv ? 0 : cbts_target_runtime_version(target);
    if (!is_drv && ver == 0)
    {
        cbts_sync_graph_from_source(g_graph_execs, e, g, 3, 1);
        cbts_init_or_taint_bag(g_graph_execs, e, 0);
        return;
    }
    int result = (is_drv || ver < 12000) ? (a4 ? *(int const*) a4 : 0)
                                         : (a3 ? ((cbts_graphExecUpdateResultInfo_t const*) a3)->result : 0);
    if (result == 0)
        cbts_sync_graph_from_source(g_graph_execs, e, g, 3, 1);
}

CBTS_DEF_EXEC(cbts_exec_graph_update_v1, (void*, void*, void*, void*),
    (void* raw_fn, int is_drv, void* e, void* g, void* en, void* ur), (e, g, en, ur),
    cbts_post_graph_update(is_drv, raw_fn, e, g, en, ur))
CBTS_DEF_EXEC(
    cbts_exec_set_node3, (void*, void*, void const*),
    (void* raw_fn, int is_drv, int mode, void* e, void* n, void const* p), (e, n, p), if (mode < 0) {
        if (e && (!p || ((cbts_graphExecUpdateResultInfo_t const*) p)->result == 0))
            cbts_sync_graph_from_source(g_graph_execs, e, n, 3, 1);
    } else cbts_post_node_op(1, is_drv, mode, e, p, 1))

static void cbts_mark_all_graphs_mutated_on_node(int is_drv, int mode, void const* p)
{
    if (!cbts_is_active_owner())
        return;
    char sym[CBTS_MAX_SYM_LEN] = {0};
    if (mode >= 2 && mode <= 4)
    {
        if (is_drv)
            cbts_resolve_drv_kern_params(p, mode == 4, sym, sizeof(sym));
        else if (p && ((cbts_cudaKernelNodeParams_t const*) p)->func)
            cbts_resolve_host_func(((cbts_cudaKernelNodeParams_t const*) p)->func, sym, sizeof(sym), NULL);
    }
    pthread_mutex_lock(&g_mu);
    for (size_t i = 0; i < CBTS_MAX_GRAPHS; ++i)
    {
        if (g_graphs[i].handle)
        {
            if (sym[0])
                cbts_bag_append(&g_graphs[i], sym);
            if (!(mode >= 2 && mode <= 4 && sym[0]))
                g_graphs[i].has_unknown = 1;
        }
    }
    pthread_mutex_unlock(&g_mu);
}

CBTS_DEF_EXEC(cbts_exec_mut_graph_node2, (void*, void const*),
    (void* raw_fn, int is_drv, int mode, void* n, void const* p), (n, p),
    ((void) n, cbts_mark_all_graphs_mutated_on_node(is_drv, mode, p)))

/* --- Direct exported hooks & multi-slot dynamic pools (`cuGetProcAddress*` / `dlsym`) --- */

typedef struct
{
    _Atomic(void*) targets[4];
    void* wrappers[4];
} cbts_dyn_pool_t;

static void* cbts_bind_dyn_pool(cbts_dyn_pool_t* pool, void* real_target)
{
    if (!pool || !real_target || cbts_is_self_addr(real_target) || !cbts_is_active_owner())
    {
        return real_target;
    }
    for (size_t i = 0; i < 4; ++i)
    {
        void* cur = atomic_load_explicit(&pool->targets[i], memory_order_acquire);
        if (cur == real_target)
        {
            return pool->wrappers[i];
        }
        if (!cur)
        {
            void* expected = NULL;
            if (atomic_compare_exchange_strong(&pool->targets[i], &expected, real_target))
            {
                cbts_retain_addr_provider(real_target);
                return pool->wrappers[i];
            }
            if (expected == real_target)
            {
                return pool->wrappers[i];
            }
        }
    }
    cbts_mark_loss_and_overflow();
    return real_target;
}

#define CBTS_EXPORT_HOOK_EX(RET, SYM, FB_SYM, IS_DRV, PTSZ, PARAMS, CALL_EXPR)                                         \
    __attribute__((visibility("default"))) RET SYM PARAMS                                                              \
    {                                                                                                                  \
        static _Atomic(void*) s_slot = NULL;                                                                           \
        char const* fb = (FB_SYM);                                                                                     \
        void* raw = cbts_resolve_slot(&s_slot, #SYM, (IS_DRV));                                                        \
        if (!raw && fb)                                                                                                \
            raw = cbts_resolve_slot(&s_slot, fb, (IS_DRV));                                                            \
        int const is_drv = (IS_DRV), ptsz = (PTSZ);                                                                    \
        (void) is_drv, (void) ptsz;                                                                                    \
        return CALL_EXPR;                                                                                              \
    }

#define CBTS_EXPORT_HOOK(RET, SYM, IS_DRV, PARAMS, CALL_EXPR)                                                          \
    CBTS_EXPORT_HOOK_EX(RET, SYM, NULL, IS_DRV, 0, PARAMS, CALL_EXPR)
#define CBTS_EXPORT_HOOK_PTSZ(RET, SYM, IS_DRV, PARAMS, CALL_EXPR)                                                     \
    CBTS_EXPORT_HOOK_EX(RET, SYM, NULL, IS_DRV, 0, PARAMS, CALL_EXPR)                                                  \
    CBTS_EXPORT_HOOK_EX(RET, SYM##_ptsz, NULL, IS_DRV, 1, PARAMS, CALL_EXPR)
#define CBTS_EXPORT_HOOK_FB(RET, SYM, FB_SYM, IS_DRV, PARAMS, CALL_EXPR)                                               \
    CBTS_EXPORT_HOOK_EX(RET, SYM, FB_SYM, IS_DRV, 0, PARAMS, CALL_EXPR)

#define CBTS_DECL_POOL_SLOT(NAME, IDX, PTSZ, RET, ARGS, CALL_EXPR)                                                     \
    static RET cbts_dyn_##NAME##_##IDX ARGS                                                                            \
    {                                                                                                                  \
        void* raw = atomic_load_explicit(&g_pool_##NAME.targets[IDX], memory_order_acquire);                           \
        int const is_drv = 1, ptsz = (PTSZ);                                                                           \
        (void) is_drv, (void) ptsz;                                                                                    \
        return CALL_EXPR;                                                                                              \
    }

#define CBTS_DECL_POOL4_EX(NAME, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    static cbts_dyn_pool_t g_pool_##NAME;                                                                              \
    CBTS_DECL_POOL_SLOT(NAME, 0, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    CBTS_DECL_POOL_SLOT(NAME, 1, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    CBTS_DECL_POOL_SLOT(NAME, 2, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    CBTS_DECL_POOL_SLOT(NAME, 3, PTSZ, RET, ARGS, CALL_EXPR)                                                           \
    static cbts_dyn_pool_t g_pool_##NAME = {{NULL, NULL, NULL, NULL},                                                  \
        {(void*) &cbts_dyn_##NAME##_0, (void*) &cbts_dyn_##NAME##_1, (void*) &cbts_dyn_##NAME##_2,                     \
            (void*) &cbts_dyn_##NAME##_3}}

#define CBTS_DECL_POOL4(NAME, RET, ARGS, CALL_EXPR) CBTS_DECL_POOL4_EX(NAME, 0, RET, ARGS, CALL_EXPR)

#define CBTS_DRV_HOOK_POOL(POOL_NAME, SYM, PARAMS, CALL_EXPR)                                                          \
    CBTS_EXPORT_HOOK(CUresult, SYM, 1, PARAMS, CALL_EXPR)                                                              \
    CBTS_DECL_POOL4(POOL_NAME, CUresult, PARAMS, CALL_EXPR)

#define CBTS_DRV_HOOK_POOL_PTSZ(POOL_BASE, SYM, PARAMS, CALL_EXPR)                                                     \
    CBTS_EXPORT_HOOK_PTSZ(CUresult, SYM, 1, PARAMS, CALL_EXPR)                                                         \
    CBTS_DECL_POOL4_EX(POOL_BASE##_leg, 0, CUresult, PARAMS, CALL_EXPR);                                               \
    CBTS_DECL_POOL4_EX(POOL_BASE##_ptsz, 1, CUresult, PARAMS, CALL_EXPR)

#define CBTS_RT_DRV_POOL(POOL_NAME, RT_SYM, DRV_SYM, PARAMS, CALL_EXPR)                                                \
    CBTS_EXPORT_HOOK(cudaError_t, RT_SYM, 0, PARAMS, CALL_EXPR)                                                        \
    CBTS_DRV_HOOK_POOL(POOL_NAME, DRV_SYM, PARAMS, CALL_EXPR)

#define CBTS_RT_DRV_POOL_PTSZ(POOL_BASE, RT_SYM, DRV_SYM, PARAMS, CALL_EXPR)                                           \
    CBTS_EXPORT_HOOK_PTSZ(cudaError_t, RT_SYM, 0, PARAMS, CALL_EXPR)                                                   \
    CBTS_DRV_HOOK_POOL_PTSZ(POOL_BASE, DRV_SYM, PARAMS, CALL_EXPR)

/* Runtime-only & asymmetric exported hooks */
#define CBTS_RT_LAUNCH_PTSZ(SYM, FT, KO)                                                                               \
    CBTS_EXPORT_HOOK_PTSZ(cudaError_t, SYM, 0, (FT f, cbts_dim3_t gd, cbts_dim3_t bd, void** a, size_t sm, void* s),   \
        cbts_exec_rt_launch(raw, 0, KO, ptsz, f, gd, bd, a, sm, s))
CBTS_RT_LAUNCH_PTSZ(cudaLaunchKernel, void const*, 0)
CBTS_RT_LAUNCH_PTSZ(__cudaLaunchKernel, void*, 1)
CBTS_RT_LAUNCH_PTSZ(cudaLaunchCooperativeKernel, void const*, 0)
CBTS_EXPORT_HOOK_PTSZ(cudaError_t, cudaLaunchKernelExC, 0,
    (cbts_cudaLaunchConfig_t const* cfg, void const* f, void** a), cbts_exec_rt_launch_ex(raw, 0, ptsz, cfg, f, a))
CBTS_EXPORT_HOOK_PTSZ(
    cudaError_t, cudaStreamBeginCapture, 0, (cudaStream_t s, int m), cbts_exec_begin_capture(raw, 0, ptsz, s, m))
CBTS_EXPORT_HOOK(cudaError_t, cudaStreamDestroy, 0, (cudaStream_t s), cbts_exec_ptr1(raw, 0, -3, s))
CBTS_EXPORT_HOOK_FB(CUresult, cuStreamDestroy_v2, "cuStreamDestroy", 1, (CUstream s), cbts_exec_ptr1(raw, 1, -3, s))
CBTS_DRV_HOOK_POOL(cuStreamDestroy_dyn, cuStreamDestroy, (CUstream s), cbts_exec_ptr1(raw, 1, -3, s));
CBTS_RT_DRV_POOL_PTSZ(cuLaunchHost, cudaLaunchHostFunc, cuLaunchHostFunc,
    (void* s, void* fn_cb, void* ud, unsigned int fl), cbts_exec_host_func4(raw, is_drv, ptsz, s, fn_cb, ud, fl));
CBTS_EXPORT_HOOK(cudaError_t, cudaLaunchHostFunc_v2, 0, (void* s, void* fn_cb, void* ud, unsigned int fl),
    cbts_exec_host_func4(raw, 0, 0, s, fn_cb, ud, fl))
CBTS_EXPORT_HOOK(cudaError_t, cudaLaunchHostFunc_v2_ptsz, 0, (void* s, void* fn_cb, void* ud, unsigned int fl),
    cbts_exec_host_func4(raw, 0, 1, s, fn_cb, ud, fl))
CBTS_EXPORT_HOOK(CUresult, cuLaunchHostFunc_v2, 1, (void* s, void* fn_cb, void* ud, unsigned int fl),
    cbts_exec_host_func4(raw, 1, 0, s, fn_cb, ud, fl))
CBTS_EXPORT_HOOK(CUresult, cuLaunchHostFunc_v2_ptsz, 1, (void* s, void* fn_cb, void* ud, unsigned int fl),
    cbts_exec_host_func4(raw, 1, 1, s, fn_cb, ud, fl))
CBTS_RT_DRV_POOL(cuExecSetHostNode, cudaGraphExecHostNodeSetParams, cuGraphExecHostNodeSetParams,
    (void* e, void* n, void const* p), cbts_exec_set_node3(raw, is_drv, 1, e, n, p));
CBTS_EXPORT_HOOK(cudaError_t, cudaGraphKernelNodeSetParams, 0, (void* n, cbts_cudaKernelNodeParams_t const* p),
    cbts_exec_mut_graph_node2(raw, 0, 2, n, p))
CBTS_DRV_HOOK_POOL(
    cuSetKernNode_v1, cuGraphKernelNodeSetParams, (void* n, void const* p), cbts_exec_mut_graph_node2(raw, 1, 3, n, p));
CBTS_DRV_HOOK_POOL(cuSetKernNode_v2, cuGraphKernelNodeSetParams_v2, (void* n, void const* p),
    cbts_exec_mut_graph_node2(raw, 1, 4, n, p));
CBTS_RT_DRV_POOL(cuSetGenNode, cudaGraphNodeSetParams, cuGraphNodeSetParams, (void* n, void const* p),
    cbts_exec_mut_graph_node2(raw, is_drv, 5, n, p));
CBTS_EXPORT_HOOK(cudaError_t, cudaEventDestroy, 0, (cudaEvent_t e), cbts_exec_ptr1(raw, 0, 0, e))
CBTS_EXPORT_HOOK_FB(CUresult, cuEventDestroy_v2, "cuEventDestroy", 1, (CUevent e), cbts_exec_ptr1(raw, 1, 0, e))
CBTS_DRV_HOOK_POOL(cuEventDestroy_dyn, cuEventDestroy, (CUevent e), cbts_exec_ptr1(raw, 1, 0, e));
CBTS_EXPORT_HOOK(cudaError_t, cudaGraphAddKernelNode, 0,
    (void** n, cudaGraph_t g, void const* d, size_t nd, cbts_cudaKernelNodeParams_t const* p),
    cbts_exec_add_node5(raw, 0, 2, n, g, d, nd, p))
CBTS_EXPORT_HOOK(cudaError_t, cudaGraphExecKernelNodeSetParams, 0,
    (cudaGraphExec_t e, void* n, cbts_cudaKernelNodeParams_t const* p), cbts_exec_set_node3(raw, 0, 2, e, n, p))

/* Paired Runtime + Driver + Dynamic-pool hooks */
CBTS_RT_DRV_POOL_PTSZ(cuEndCap, cudaStreamEndCapture, cuStreamEndCapture, (void* s, void** g),
    cbts_exec_end_capture(raw, is_drv, ptsz, s, g));
CBTS_RT_DRV_POOL_PTSZ(
    cuEventRec, cudaEventRecord, cuEventRecord, (void* e, void* s), cbts_exec_ptr2(raw, is_drv, 0, ptsz, e, s));
CBTS_RT_DRV_POOL_PTSZ(cuEventRecFlags, cudaEventRecordWithFlags, cuEventRecordWithFlags,
    (void* e, void* s, unsigned fl), cbts_exec_ev3(raw, is_drv, 0, ptsz, e, s, fl));
CBTS_RT_DRV_POOL_PTSZ(cuWaitEvent, cudaStreamWaitEvent, cuStreamWaitEvent, (void* s, void* e, unsigned fl),
    cbts_exec_ev3(raw, is_drv, 1, ptsz, s, e, fl));
CBTS_RT_DRV_POOL(cuGraphCreate_dyn, cudaGraphCreate, cuGraphCreate, (void** g, unsigned fl),
    cbts_exec_graph_create(raw, is_drv, g, fl));
CBTS_RT_DRV_POOL(
    cuGraphClone_dyn, cudaGraphClone, cuGraphClone, (void** c, void* o), cbts_exec_graph_clone(raw, is_drv, c, o));
CBTS_RT_DRV_POOL(cuAddChildNode_dyn, cudaGraphAddChildGraphNode, cuGraphAddChildGraphNode,
    (void** n, void* g, void const* d, size_t nd, void* c), cbts_exec_add_node5(raw, is_drv, 0, n, g, d, nd, c));
CBTS_RT_DRV_POOL(cuAddHostNode_dyn, cudaGraphAddHostNode, cuGraphAddHostNode,
    (void** n, void* g, void const* d, size_t nd, void const* p), cbts_exec_add_node5(raw, is_drv, 1, n, g, d, nd, p));
CBTS_EXPORT_HOOK(cudaError_t, cudaGraphAddNode, 0,
    (void** n, void* g, void const* d, void const* a4, void const* a5, void const* a6),
    cbts_exec_rt_add_node(raw, n, g, d, a4, a5, a6))
/* Driver: the base name keeps the 5-argument ABI; `cuGraphAddNode_v2` (cuGetProcAddress >= 12030, cudaTypedefs.h
 * `PFN_cuGraphAddNode_v12030`) adds `edgeData` before `numDependencies`. */
CBTS_DRV_HOOK_POOL(cuAddGenNode, cuGraphAddNode, (void** n, void* g, void const* d, size_t nd, void const* p),
    cbts_exec_add_node5(raw, 1, 5, n, g, d, nd, p));
CBTS_DECL_POOL4(cuAddGenNode_v2, CUresult, (void** n, void* g, void const* d, void const* ed, size_t nd, void const* p),
    cbts_exec_add_node6(raw, 1, n, g, d, ed, nd, p));
CBTS_RT_DRV_POOL(cuGraphInst_v1, cudaGraphInstantiate, cuGraphInstantiate,
    (void** e, void* g, void* en, char* lb, size_t bs), cbts_exec_graph_inst_v1(raw, is_drv, e, g, en, lb, bs));
CBTS_RT_DRV_POOL(cuGraphInst_flags, cudaGraphInstantiateWithFlags, cuGraphInstantiateWithFlags,
    (void** e, void* g, unsigned long long fl), cbts_exec_graph_inst_flags(raw, is_drv, e, g, fl));
CBTS_EXPORT_HOOK_PTSZ(cudaError_t, cudaGraphInstantiateWithParams, 0, (void** e, void* g, void* p),
    cbts_exec_graph_inst_params(raw, 0, e, g, p))
CBTS_EXPORT_HOOK_PTSZ(CUresult, cuGraphInstantiateWithParams, 1, (void** e, void* g, void* p),
    cbts_exec_graph_inst_params(raw, 1, e, g, p))
CBTS_DECL_POOL4(
    cuGraphInst_params, CUresult, (void** e, void* g, void* p), cbts_exec_graph_inst_params(raw, 1, e, g, p));
CBTS_RT_DRV_POOL(cuGraphUpdate_v1, cudaGraphExecUpdate, cuGraphExecUpdate, (void* e, void* g, void* en, void* ur),
    cbts_exec_graph_update_v1(raw, is_drv, e, g, en, ur));
CBTS_RT_DRV_POOL(cuGraphUpdate_v2, cudaGraphExecUpdate_v2, cuGraphExecUpdate_v2, (void* e, void* g, void* ri),
    cbts_exec_set_node3(raw, is_drv, -1, e, g, ri));
CBTS_RT_DRV_POOL(cuExecSetChildNode, cudaGraphExecChildGraphNodeSetParams, cuGraphExecChildGraphNodeSetParams,
    (void* e, void* n, void* c), cbts_exec_set_node3(raw, is_drv, 0, e, n, c));
CBTS_RT_DRV_POOL(cuExecSetNode, cudaGraphExecNodeSetParams, cuGraphExecNodeSetParams, (void* e, void* n, void const* p),
    cbts_exec_set_node3(raw, is_drv, 5, e, n, p));
CBTS_RT_DRV_POOL_PTSZ(
    cuGraphLaunch, cudaGraphLaunch, cuGraphLaunch, (void* e, void* s), cbts_exec_ptr2(raw, is_drv, 1, ptsz, e, s));
CBTS_RT_DRV_POOL(cuGraphDestroy_dyn, cudaGraphDestroy, cuGraphDestroy, (void* g), cbts_exec_ptr1(raw, is_drv, 1, g));
CBTS_RT_DRV_POOL(
    cuGraphExecDestroy_dyn, cudaGraphExecDestroy, cuGraphExecDestroy, (void* e), cbts_exec_ptr1(raw, is_drv, 2, e));

/* Driver-specific exported hooks & dynamic pools */
CBTS_DRV_HOOK_POOL_PTSZ(cuLaunchKernel, cuLaunchKernel,
    (CUfunction f, unsigned g1, unsigned g2, unsigned g3, unsigned b1, unsigned b2, unsigned b3, unsigned sm,
        CUstream s, void** p, void** x),
    cbts_exec_cuLaunchKernel(raw, 1, ptsz, f, g1, g2, g3, b1, b2, b3, sm, s, p, x));
CBTS_DRV_HOOK_POOL_PTSZ(cuLaunchKernelEx, cuLaunchKernelEx,
    (cbts_CUlaunchConfig_t const* cfg, CUfunction f, void** p, void** x),
    cbts_exec_cuLaunchKernelEx(raw, 1, ptsz, cfg, f, p, x));
CBTS_DRV_HOOK_POOL_PTSZ(cuLaunchCoop, cuLaunchCooperativeKernel,
    (CUfunction f, unsigned g1, unsigned g2, unsigned g3, unsigned b1, unsigned b2, unsigned b3, unsigned sm,
        CUstream s, void** p),
    cbts_exec_cuLaunchCoop(raw, 1, ptsz, f, g1, g2, g3, b1, b2, b3, sm, s, p));
CBTS_EXPORT_HOOK_PTSZ(CUresult, cuStreamBeginCapture, 1, (CUstream s), cbts_exec_ptr1(raw, 1, ptsz ? -2 : -1, s))
CBTS_EXPORT_HOOK(CUresult, cuStreamBeginCapture_v2, 1, (CUstream s, int m), cbts_exec_begin_capture(raw, 1, 0, s, m))
CBTS_EXPORT_HOOK(
    CUresult, cuStreamBeginCapture_v2_ptsz, 1, (CUstream s, int m), cbts_exec_begin_capture(raw, 1, 1, s, m))
CBTS_DECL_POOL4_EX(cuBeginCap_v1_leg, 0, CUresult, (CUstream s), cbts_exec_ptr1(raw, 1, -1, s));
CBTS_DECL_POOL4_EX(cuBeginCap_v1_ptsz, 1, CUresult, (CUstream s), cbts_exec_ptr1(raw, 1, -2, s));
CBTS_DECL_POOL4_EX(cuBeginCap_v2_leg, 0, CUresult, (CUstream s, int m), cbts_exec_begin_capture(raw, 1, ptsz, s, m));
CBTS_DECL_POOL4_EX(cuBeginCap_v2_ptsz, 1, CUresult, (CUstream s, int m), cbts_exec_begin_capture(raw, 1, ptsz, s, m));
CBTS_DRV_HOOK_POOL(cuAddKernNode_v1, cuGraphAddKernelNode,
    (void** n, CUgraph g, void const* d, size_t nd, void const* p), cbts_exec_add_node5(raw, 1, 3, n, g, d, nd, p));
CBTS_DRV_HOOK_POOL(cuAddKernNode_v2, cuGraphAddKernelNode_v2,
    (void** n, CUgraph g, void const* d, size_t nd, void const* p), cbts_exec_add_node5(raw, 1, 4, n, g, d, nd, p));
CBTS_EXPORT_HOOK(CUresult, cuGraphInstantiate_v2, 1, (CUgraphExec * e, CUgraph g, void* en, char* lb, size_t bs),
    cbts_exec_graph_inst_v1(raw, 1, e, g, en, lb, bs))
CBTS_DRV_HOOK_POOL(cuExecSetKern_v1, cuGraphExecKernelNodeSetParams, (CUgraphExec e, void* n, void const* p),
    cbts_exec_set_node3(raw, 1, 3, e, n, p));
CBTS_DRV_HOOK_POOL(cuExecSetKern_v2, cuGraphExecKernelNodeSetParams_v2, (CUgraphExec e, void* n, void const* p),
    cbts_exec_set_node3(raw, 1, 4, e, n, p));

typedef struct
{
    char const* name;
    int min_ver_for_v2;
    cbts_dyn_pool_t *pool_default, *pool_alt;
} cbts_drv_interpose_t;

#define CBTS_IPT(S, P)                                                                                                 \
    {#S "_ptsz", 0, &g_pool_##P##_ptsz, NULL},                                                                         \
    {                                                                                                                  \
        #S, 0, &g_pool_##P##_leg, &g_pool_##P##_ptsz                                                                   \
    }

static cbts_drv_interpose_t const g_drv_interpose_table[] = {
    CBTS_IPT(cuLaunchKernel, cuLaunchKernel),
    CBTS_IPT(cuLaunchKernelEx, cuLaunchKernelEx),
    CBTS_IPT(cuLaunchCooperativeKernel, cuLaunchCoop),
    CBTS_IPT(cuLaunchHostFunc, cuLaunchHost),
    CBTS_IPT(cuLaunchHostFunc_v2, cuLaunchHost),
    CBTS_IPT(cuStreamBeginCapture_v2, cuBeginCap_v2),
    CBTS_IPT(cuStreamEndCapture, cuEndCap),
    {"cuStreamDestroy", 0, &g_pool_cuStreamDestroy_dyn, NULL},
    {"cuStreamDestroy_v2", 0, &g_pool_cuStreamDestroy_dyn, NULL},
    CBTS_IPT(cuEventRecord, cuEventRec),
    CBTS_IPT(cuEventRecordWithFlags, cuEventRecFlags),
    CBTS_IPT(cuStreamWaitEvent, cuWaitEvent),
    {"cuEventDestroy", 0, &g_pool_cuEventDestroy_dyn, NULL},
    {"cuEventDestroy_v2", 0, &g_pool_cuEventDestroy_dyn, NULL},
    CBTS_IPT(cuGraphLaunch, cuGraphLaunch),
    {"cuGraphCreate", 0, &g_pool_cuGraphCreate_dyn, NULL},
    {"cuGraphClone", 0, &g_pool_cuGraphClone_dyn, NULL},
    {"cuGraphAddChildGraphNode", 0, &g_pool_cuAddChildNode_dyn, NULL},
    {"cuGraphAddHostNode", 0, &g_pool_cuAddHostNode_dyn, NULL},
    {"cuGraphAddNode_v2", 0, &g_pool_cuAddGenNode_v2, NULL},
    {"cuGraphAddNode", 12030, &g_pool_cuAddGenNode, &g_pool_cuAddGenNode_v2},
    {"cuGraphAddKernelNode_v2", 0, &g_pool_cuAddKernNode_v2, NULL},
    {"cuGraphAddKernelNode", 12000, &g_pool_cuAddKernNode_v1, &g_pool_cuAddKernNode_v2},
    {"cuGraphKernelNodeSetParams_v2", 0, &g_pool_cuSetKernNode_v2, NULL},
    {"cuGraphKernelNodeSetParams", 12000, &g_pool_cuSetKernNode_v1, &g_pool_cuSetKernNode_v2},
    {"cuGraphNodeSetParams", 0, &g_pool_cuSetGenNode, NULL},
    {"cuGraphInstantiateWithFlags", 0, &g_pool_cuGraphInst_flags, NULL},
    {"cuGraphInstantiateWithParams", 0, &g_pool_cuGraphInst_params, NULL},
    {"cuGraphInstantiateWithParams_ptsz", 0, &g_pool_cuGraphInst_params, NULL},
    {"cuGraphInstantiate_v2", 0, &g_pool_cuGraphInst_v1, NULL},
    {"cuGraphInstantiate", 0, &g_pool_cuGraphInst_v1, NULL},
    {"cuGraphExecUpdate_v2", 0, &g_pool_cuGraphUpdate_v2, NULL},
    {"cuGraphExecUpdate", 12000, &g_pool_cuGraphUpdate_v1, &g_pool_cuGraphUpdate_v2},
    {"cuGraphExecKernelNodeSetParams_v2", 0, &g_pool_cuExecSetKern_v2, NULL},
    {"cuGraphExecKernelNodeSetParams", 12000, &g_pool_cuExecSetKern_v1, &g_pool_cuExecSetKern_v2},
    {"cuGraphExecHostNodeSetParams", 0, &g_pool_cuExecSetHostNode, NULL},
    {"cuGraphExecChildGraphNodeSetParams", 0, &g_pool_cuExecSetChildNode, NULL},
    {"cuGraphExecNodeSetParams", 0, &g_pool_cuExecSetNode, NULL},
    {"cuGraphDestroy", 0, &g_pool_cuGraphDestroy_dyn, NULL},
    {"cuGraphExecDestroy", 0, &g_pool_cuGraphExecDestroy_dyn, NULL},
};

static int cbts_is_recognized_driver_dlsym(char const* symbol)
{
    if (!symbol || strncmp(symbol, "cu", 2) != 0 || strncmp(symbol, "cuda", 4) == 0)
        return 0;
    if (strcmp(symbol, "cuGetProcAddress") == 0 || strcmp(symbol, "cuGetProcAddress_v2") == 0
        || strcmp(symbol, "cuGraphKernelNodeGetParams") == 0 || strcmp(symbol, "cuStreamBeginCapture") == 0
        || strcmp(symbol, "cuStreamBeginCapture_ptsz") == 0)
        return 1;
    for (size_t i = 0; i < sizeof(g_drv_helpers) / sizeof(g_drv_helpers[0]); ++i)
        if (strcmp(symbol, g_drv_helpers[i].dlsym_name) == 0)
            return 1;
    for (size_t i = 0; i < sizeof(g_drv_interpose_table) / sizeof(g_drv_interpose_table[0]); ++i)
        if (strcmp(symbol, g_drv_interpose_table[i].name) == 0)
            return 1;
    return 0;
}

static void* cbts_interpose_driver_target(
    char const* symbol, void* real_ptr, int cudaVersion, uint64_t flags, int from_gpa)
{
    if (!symbol || !real_ptr || cbts_is_self_addr(real_ptr))
        return real_ptr;
    int is_ptsz = ((flags & CBTS_GPA_FLAG_PTDS) != 0 && (flags & CBTS_GPA_FLAG_LEGACY_STREAM) == 0) ? 1 : 0;
    if (strcmp(symbol, "cuGraphKernelNodeGetParams") == 0)
    {
        cbts_store_if_null((from_gpa && cudaVersion >= 12000) ? &g_real_cuGraphKernelNodeGetParamsV2_ptr
                                                              : &g_real_cuGraphKernelNodeGetParamsV1_ptr,
            real_ptr);
        return real_ptr;
    }
    for (size_t i = 0; i < sizeof(g_drv_helpers) / sizeof(g_drv_helpers[0]); ++i)
        if (strcmp(symbol, g_drv_helpers[i].dlsym_name) == 0)
        {
            cbts_store_if_null(g_drv_helpers[i].slot, real_ptr);
            return real_ptr;
        }
    if (strcmp(symbol, "cuStreamBeginCapture_ptsz") == 0 || strcmp(symbol, "cuStreamBeginCapture") == 0)
    {
        int p = (strcmp(symbol, "cuStreamBeginCapture_ptsz") == 0) ? 1 : is_ptsz;
        int v1 = (!from_gpa || (cudaVersion > 0 && cudaVersion < 10010)) ? 1 : 0;
        return cbts_bind_dyn_pool(v1 ? (p ? &g_pool_cuBeginCap_v1_ptsz : &g_pool_cuBeginCap_v1_leg)
                                     : (p ? &g_pool_cuBeginCap_v2_ptsz : &g_pool_cuBeginCap_v2_leg),
            real_ptr);
    }
    for (size_t i = 0; i < sizeof(g_drv_interpose_table) / sizeof(g_drv_interpose_table[0]); ++i)
        if (strcmp(symbol, g_drv_interpose_table[i].name) == 0)
        {
            int alt = g_drv_interpose_table[i].min_ver_for_v2 > 0
                ? (from_gpa && cudaVersion >= g_drv_interpose_table[i].min_ver_for_v2)
                : (g_drv_interpose_table[i].pool_alt != NULL && is_ptsz);
            return cbts_bind_dyn_pool(
                alt ? g_drv_interpose_table[i].pool_alt : g_drv_interpose_table[i].pool_default, real_ptr);
        }
    return real_ptr;
}

typedef CUresult (*cbts_gpa_v1_fn)(char const*, void**, int, uint64_t);
typedef CUresult (*cbts_gpa_v2_fn)(char const*, void**, int, uint64_t, void*);

static void cbts_gpa_prefetch_helpers(cbts_gpa_v1_fn fn1, cbts_gpa_v2_fn fn2, int ver)
{
    for (size_t i = 0; i < sizeof(g_drv_helpers) / sizeof(g_drv_helpers[0]); ++i)
    {
        if (!g_drv_helpers[i].gpa_name || atomic_load_explicit(g_drv_helpers[i].slot, memory_order_acquire))
            continue;
        int r = g_drv_helpers[i].gpa_ver_rule, qver = (r < 0) ? -r : (ver >= r ? ver : r);
        void* tmp = NULL;
        if ((fn1 ? fn1(g_drv_helpers[i].gpa_name, &tmp, qver, 0) : fn2(g_drv_helpers[i].gpa_name, &tmp, qver, 0, NULL))
                == 0
            && tmp)
            cbts_store_if_null(g_drv_helpers[i].slot, tmp);
    }
}

static CUresult cbts_exec_gpa(
    void* raw_v1, void* raw_v2, char const* symbol, void** pfn, int cudaVersion, uint64_t flags, void* symbolStatus)
{
    if (!raw_v1 && !raw_v2)
    {
        return CBTS_CU_ERR_NOT_FOUND;
    }
    cbts_gpa_v1_fn fn1 = NULL;
    cbts_gpa_v2_fn fn2 = NULL;
    if (raw_v1)
    {
        memcpy(&fn1, &raw_v1, sizeof(fn1));
    }
    else
    {
        memcpy(&fn2, &raw_v2, sizeof(fn2));
    }
    CUresult rc = fn1 ? fn1(symbol, pfn, cudaVersion, flags) : fn2(symbol, pfn, cudaVersion, flags, symbolStatus);
    if (rc == 0 && pfn && *pfn && cbts_is_active_owner())
    {
        void* saved = *pfn;
        cbts_gpa_prefetch_helpers(fn1, fn2, cudaVersion);
        *pfn = cbts_interpose_driver_target(symbol, saved, cudaVersion, flags, 1);
    }
    return rc;
}

CBTS_DECL_POOL4(
    cuGPA_v1_dyn, CUresult, (char const* s, void** p, int v, uint64_t f), cbts_exec_gpa(raw, NULL, s, p, v, f, NULL));
CBTS_DRV_HOOK_POOL(cuGPA_v2_dyn, cuGetProcAddress_v2, (char const* s, void** p, int v, uint64_t f, void* st),
    cbts_exec_gpa(NULL, raw, s, p, v, f, st));

__attribute__((visibility("default"))) CUresult cuGetProcAddress(
    char const* symbol, void** pfn, int cudaVersion, uint64_t flags)
{
    static _Atomic(void*) s_v1 = NULL, s_v2 = NULL;
    void* raw_v1 = cbts_resolve_slot(&s_v1, "cuGetProcAddress", 1);
    void* raw_v2 = raw_v1 ? NULL : cbts_resolve_slot(&s_v2, "cuGetProcAddress_v2", 1);
    return cbts_exec_gpa(raw_v1, raw_v2, symbol, pfn, cudaVersion, flags, NULL);
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((visibility("default"), optimize("O2", "optimize-sibling-calls"))) void* dlsym(
    void* handle, char const* symbol)
#else
__attribute__((visibility("default"))) void* dlsym(void* handle, char const* symbol)
#endif
{
    atomic_store_explicit(&g_dlsym_entered, 1, memory_order_relaxed);
    cbts_dlsym_fn real_fn = cbts_get_real_dlsym();
    if (!real_fn)
    {
        return NULL;
    }
    uintptr_t sym_addr = (uintptr_t) symbol;
    if (g_in_cbts_dlsym || !cbts_is_active_owner() || sym_addr == 0 || handle == RTLD_NEXT || handle == RTLD_DEFAULT
        || !cbts_is_recognized_driver_dlsym(symbol))
    {
#if defined(__clang__) && defined(__has_attribute)
#if __has_attribute(musttail)
        __attribute__((musttail)) return real_fn(handle, symbol);
#endif
#endif
        return real_fn(handle, symbol);
    }
    g_in_cbts_dlsym = 1;
    void* real_ptr = real_fn(handle, symbol);
    if (real_ptr && !cbts_is_self_addr(real_ptr))
    {
        for (size_t i = 0; i < sizeof(g_drv_helpers) / sizeof(g_drv_helpers[0]); ++i)
        {
            if (!atomic_load_explicit(g_drv_helpers[i].slot, memory_order_acquire))
            {
                cbts_store_if_null(
                    g_drv_helpers[i].slot, cbts_dlsym_or_gpa_on_handle(handle, g_drv_helpers[i].dlsym_name, 1));
            }
        }
        (void) dlerror();
        if (strcmp(symbol, "cuGetProcAddress") == 0)
        {
            real_ptr = cbts_bind_dyn_pool(&g_pool_cuGPA_v1_dyn, real_ptr);
        }
        else if (strcmp(symbol, "cuGetProcAddress_v2") == 0)
        {
            real_ptr = cbts_bind_dyn_pool(&g_pool_cuGPA_v2_dyn, real_ptr);
        }
        else
        {
            real_ptr = cbts_interpose_driver_target(symbol, real_ptr, 0, 0, 0);
        }
    }
    g_in_cbts_dlsym = 0;
    return real_ptr;
}

__attribute__((visibility("default"))) int dlclose(void* handle)
{
    atomic_fetch_add_explicit(&g_dlclose_gen, 1, memory_order_acq_rel);
    int rc = cbts_real_dlclose(handle);
    atomic_fetch_add_explicit(&g_dlclose_gen, 1, memory_order_acq_rel);
    return rc;
}

/* --- Atomic, loss-checked process-exit spooler for unclaimed native children --- */

static uint64_t cbts_mix64(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t cbts_rand64(void)
{
    uint64_t val = 0;
    int got_urandom = 0, ufd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (ufd >= 0)
    {
        size_t off = 0;
        while (off < sizeof(val))
        {
            ssize_t r = read(ufd, (char*) &val + off, sizeof(val) - off);
            if (r > 0)
                off += (size_t) r;
            else if (r >= 0 || errno != EINTR)
                break;
        }
        close(ufd);
        got_urandom = (off == sizeof(val)) ? 1 : 0;
    }
#ifdef SYS_getrandom
    if (!got_urandom && syscall(SYS_getrandom, &val, sizeof(val), 0) == (long) sizeof(val))
        got_urandom = 1;
#endif
    struct timespec ts_mono = {0, 0}, ts_real = {0, 0};
    clock_gettime(CLOCK_MONOTONIC, &ts_mono);
    clock_gettime(CLOCK_REALTIME, &ts_real);
    uint64_t seq = atomic_fetch_add_explicit(&g_spool_seq, 1, memory_order_relaxed);
    uint64_t salt = cbts_mix64((uint64_t) ts_mono.tv_nsec ^ ((uint64_t) ts_mono.tv_sec << 32)
        ^ (uint64_t) ts_real.tv_nsec ^ ((uint64_t) getpid() << 16) ^ (uint64_t) (uintptr_t) &ufd ^ seq);
    return got_urandom ? (val ^ salt) : cbts_mix64(val ^ salt);
}

static void cbts_sanitize_stage_filename(char const* stage, char* out, size_t cap)
{
    size_t j = 0;
    for (size_t i = 0; stage && stage[i] && j + 1 < cap && j < 48; ++i)
    {
        unsigned char c = (unsigned char) stage[i];
        int ok = ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-'
            || (c == '.' && j > 0));
        out[j++] = ok ? (char) c : '_';
    }
    if (j == 0)
        strcpy(out, "stage");
    else
        out[j] = '\0';
}

static void cbts_sanitize_header_line(char const* src, char* out, size_t cap)
{
    size_t j = 0;
    for (size_t i = 0; src && src[i] && j + 1 < cap; ++i)
        out[j++] = (src[i] == '\n' || src[i] == '\r') ? ' ' : src[i];
    out[j] = '\0';
}

static void cbts_spool_write_line(FILE* fp, char const* a, char const* b, int* ok_io, int* err_io)
{
    if (!*ok_io)
    {
        return;
    }
    errno = 0;
    int rc = b ? fprintf(fp, "%s\t%s\n", a, b) : fprintf(fp, "%s\n", a);
    if (rc < 0)
    {
        *ok_io = 0;
        if (!*err_io)
        {
            *err_io = errno ? errno : EIO;
        }
    }
}

static void cbts_ensure_c_roster_ticket(void)
{
    pid_t cur = getpid();
    if (atomic_load_explicit(&g_own_roster_pid, memory_order_acquire) == (int) cur || !cbts_is_active_owner())
        return;
    if (cbts_env_flag_disabled(getenv("CBTS_NATIVE_COLLECTION_FLAG")))
        return;
    char const* spool_dir = getenv("CBTS_NATIVE_SPOOL_DIR");
    if (!spool_dir || !spool_dir[0])
        return;
    char const* rdir = getenv("CBTS_NATIVE_ROSTER_DIR");
    if (!rdir || !rdir[0])
        rdir = spool_dir;
    char const *stage_env = getenv("CBTS_STAGE"), *test_env = getenv("CBTS_TEST_ID");
    if ((!stage_env || !stage_env[0]) && (!test_env || !test_env[0]))
        return;
    int saved_errno = errno;
    pthread_mutex_lock(&g_roster_mu);
    if (atomic_load_explicit(&g_own_roster_pid, memory_order_relaxed) != (int) cur)
    {
        char st_clean[64];
        cbts_sanitize_stage_filename((stage_env && stage_env[0]) ? stage_env : "stage", st_clean, sizeof(st_clean));
        uint64_t rhex = cbts_rand64();
        char tmp_p[4096], fin_p[4096];
        int nt = snprintf(tmp_p, sizeof(tmp_p), "%s/.tmp-cbtsroster.%s.%ld.%012llx", rdir, st_clean, (long) cur,
            (unsigned long long) (rhex & 0xffffffffffffULL));
        int nf = snprintf(fin_p, sizeof(fin_p), "%s/.cbtsroster.%s.%ld.%012llx.pending", rdir, st_clean, (long) cur,
            (unsigned long long) (rhex & 0xffffffffffffULL));
        if (nt > 0 && (size_t) nt < sizeof(tmp_p) && nf > 0 && (size_t) nf < sizeof(fin_p))
        {
            int fd = open(tmp_p, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
            if (fd >= 0)
            {
                /* Unswitched workers spawned under an active multi-test `CBTS_CONTEXT_SOCKET`
                 * session may serve subsequent tests; record their ticket at stage scope `""`. */
                char const* ctx_addr = getenv("CBTS_CONTEXT_SOCKET");
                g_own_roster_init_test[0] = '\0';
                if ((!ctx_addr || !ctx_addr[0]) && test_env && test_env[0])
                {
                    if (strlen(test_env) < sizeof(g_own_roster_init_test))
                    {
                        cbts_sanitize_header_line(test_env, g_own_roster_init_test, sizeof(g_own_roster_init_test));
                    }
                }
                char const* puid_val = (atomic_load_explicit(&g_uid_owner_pid, memory_order_relaxed) == (int) cur
                                           && g_own_process_uid[0])
                    ? g_own_process_uid
                    : "";
                int ok = cbts_write_roster_fd(fd, stage_env, (long) cur, puid_val, g_own_roster_init_test);
                if (close(fd) == 0 && ok && rename(tmp_p, fin_p) == 0)
                {
                    memcpy(g_own_roster_path, fin_p, (size_t) nf + 1);
                    atomic_store_explicit(&g_own_roster_pid, (int) cur, memory_order_release);
                }
                else
                {
                    unlink(tmp_p);
                }
            }
        }
    }
    pthread_mutex_unlock(&g_roster_mu);
    errno = saved_errno;
}

static void cbts_unlink_own_c_roster_ticket(void)
{
    pid_t cur = getpid();
    if (atomic_load_explicit(&g_own_roster_pid, memory_order_acquire) != (int) cur)
        return;
    int saved_errno = errno;
    pthread_mutex_lock(&g_roster_mu);
    if (atomic_load_explicit(&g_own_roster_pid, memory_order_relaxed) == (int) cur && g_own_roster_path[0])
    {
        unlink(g_own_roster_path);
        g_own_roster_path[0] = '\0';
        atomic_store_explicit(&g_own_roster_pid, 0, memory_order_release);
    }
    pthread_mutex_unlock(&g_roster_mu);
    errno = saved_errno;
}

static void cbts_cuda_flush_unclaimed_spool(void)
{
    if (!cbts_is_active_owner() || cbts_env_flag_disabled(getenv("CBTS_NATIVE_COLLECTION_FLAG")))
    {
        return;
    }
    char const* spool_dir = getenv("CBTS_NATIVE_SPOOL_DIR");
    if (!spool_dir || !spool_dir[0])
        return;
    char const *stage_env = getenv("CBTS_STAGE"), *test_env = getenv("CBTS_TEST_ID");
    int has_stage = (stage_env && stage_env[0]) ? 1 : 0, has_test = (test_env && test_env[0]) ? 1 : 0;
    if (!has_stage && !has_test)
        return;
    char const* roster_file = getenv("CBTS_NATIVE_ROSTER_FILE");
    int has_roster = (roster_file && roster_file[0]) ? 1 : 0;
    int was_drained = atomic_load_explicit(&g_drained_by_python, memory_order_acquire);
    int py_final_ok = atomic_load_explicit(&g_python_final_saved, memory_order_acquire);
    int dlsym_missing = (!was_drained && !cbts_cuda_has_dlsym_interposer()) ? 1 : 0;
    char const* zero_env = getenv("CBTS_NATIVE_SPOOL_ZERO_HIT");
    if (!zero_env || !zero_env[0])
        zero_env = getenv("CBTS_EXPECT_NATIVE_SPOOL");
    int want_zero_receipt = (!was_drained && (has_roster || dlsym_missing || (zero_env && strcmp(zero_env, "1") == 0)));
    if (atomic_load_explicit(&g_pending_count, memory_order_acquire) == 0
        && atomic_load_explicit(&g_overflow_taint, memory_order_acquire) == 0
        && atomic_load_explicit(&g_loss_taint, memory_order_acquire) == 0 && !want_zero_receipt)
    {
        if (py_final_ok)
            cbts_unlink_own_c_roster_ticket();
        return;
    }
    int saved_errno = errno;
    pthread_mutex_lock(&g_mu);
    size_t pending_cnt = atomic_load_explicit(&g_pending_count, memory_order_acquire);
    int had_ov = atomic_load_explicit(&g_overflow_taint, memory_order_acquire);
    int had_loss = atomic_load_explicit(&g_loss_taint, memory_order_acquire);
    if (pending_cnt == 0 && !had_ov && !had_loss && !want_zero_receipt)
    {
        pthread_mutex_unlock(&g_mu);
        errno = saved_errno;
        return;
    }

    char const* stage_str = has_stage ? stage_env : "stage";
    char stage_safe[64], stage_line[512], test_line[CBTS_MAX_TEST_ID_BYTES], tmp_path[4096], final_path[4096];
    cbts_sanitize_stage_filename(stage_str, stage_safe, sizeof(stage_safe));
    cbts_sanitize_header_line(stage_str, stage_line, sizeof(stage_line));
    char const* ctx_addr = getenv("CBTS_CONTEXT_SOCKET");
    int unswitched_multi_test = (ctx_addr && ctx_addr[0]) ? 1 : 0;
    test_line[0] = '\0';
    if (has_test && !unswitched_multi_test)
    {
        if (strlen(test_env) < sizeof(test_line))
        {
            cbts_sanitize_header_line(test_env, test_line, sizeof(test_line));
        }
        else
        {
            had_loss = 1;
        }
    }

    int pid = (int) getpid(), fd = -1, first_err = 0, published = 0;
    unsigned long long rnd = 0;
    for (int attempt = 0; attempt < 4; ++attempt)
    {
        rnd = (unsigned long long) cbts_rand64();
        int n_tmp
            = snprintf(tmp_path, sizeof(tmp_path), "%s/.tmp-cbtsnative.%s.%d.%016llx", spool_dir, stage_safe, pid, rnd);
        int n_fin = snprintf(
            final_path, sizeof(final_path), "%s/.cbtsnative.%s.%d.%016llx.spool", spool_dir, stage_safe, pid, rnd);
        if (n_tmp <= 0 || (size_t) n_tmp >= sizeof(tmp_path) || n_fin <= 0 || (size_t) n_fin >= sizeof(final_path))
        {
            first_err = ENAMETOOLONG;
            break;
        }
        fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd >= 0 || errno != EEXIST)
        {
            if (fd < 0)
            {
                first_err = errno ? errno : EIO;
            }
            break;
        }
        first_err = EEXIST;
    }
    errno = 0;
    FILE* fp = (fd >= 0) ? fdopen(fd, "w") : NULL;
    if (!fp && fd >= 0)
    {
        first_err = errno ? errno : EIO;
        close(fd);
        unlink(tmp_path);
    }
    if (fp)
    {
        int ok = 1;
        cbts_spool_write_line(fp, "STAGE", stage_line, &ok, &first_err);
        cbts_spool_write_line(fp, "TEST", test_line, &ok, &first_err);
        if (ok)
        {
            cbts_spool_write_line(
                fp, cbts_cuda_has_dlsym_interposer() ? "__CBTS_DLSYM_1__" : "__CBTS_DLSYM_0__", NULL, &ok, &first_err);
        }
        if (ok && had_ov)
        {
            cbts_spool_write_line(fp, "__CBTS_OVERFLOW__", NULL, &ok, &first_err);
        }
        if (ok && had_loss)
        {
            cbts_spool_write_line(fp, "__CBTS_LOSS__", NULL, &ok, &first_err);
        }
        for (size_t i = 0; ok && i < CBTS_MAX_PENDING; ++i)
        {
            if (g_pending_used[i] && g_pending[i] && g_pending[i][0])
            {
                cbts_spool_write_line(fp, g_pending[i], NULL, &ok, &first_err);
            }
        }
        if (ok)
        {
            cbts_spool_write_line(fp, "__CBTS_FINAL__", NULL, &ok, &first_err);
        }
        errno = 0;
        if (ok && fflush(fp) != 0)
        {
            ok = 0;
            if (!first_err)
            {
                first_err = errno ? errno : EIO;
            }
        }
        if (ok && ferror(fp))
        {
            ok = 0;
            if (!first_err)
            {
                first_err = errno ? errno : EIO;
            }
        }
        errno = 0;
        if (fclose(fp) != 0)
        {
            ok = 0;
            if (!first_err)
            {
                first_err = errno ? errno : EIO;
            }
        }
        int unlink_tmp = 1;
        for (int attempt = 0; ok && attempt < 4; ++attempt)
        {
            if (attempt > 0)
            {
                rnd = (unsigned long long) cbts_rand64();
                int n = snprintf(final_path, sizeof(final_path), "%s/.cbtsnative.%s.%d.%016llx.spool", spool_dir,
                    stage_safe, pid, rnd);
                if (n <= 0 || (size_t) n >= sizeof(final_path))
                {
                    if (!first_err)
                    {
                        first_err = ENAMETOOLONG;
                    }
                    break;
                }
            }
            if (link(tmp_path, final_path) == 0)
            {
                published = 1;
                break;
            }
            int lk_err = errno ? errno : EIO;
#ifdef SYS_renameat2
            if ((lk_err == EPERM || lk_err == EOPNOTSUPP || lk_err == ENOSYS)
                && syscall(SYS_renameat2, AT_FDCWD, tmp_path, AT_FDCWD, final_path, 1U) == 0)
            {
                published = 1;
                unlink_tmp = 0;
                break;
            }
            if (lk_err == EPERM || lk_err == EOPNOTSUPP || lk_err == ENOSYS)
            {
                lk_err = errno ? errno : lk_err;
            }
#endif
            if (lk_err != EEXIST)
            {
                if (!first_err)
                {
                    first_err = lk_err;
                }
                break;
            }
            first_err = EEXIST;
        }
        if (unlink_tmp)
        {
            unlink(tmp_path);
        }
    }
    if (published)
    {
        if (has_roster)
        {
            char const* base = strrchr(roster_file, '/');
            base = base ? (base + 1) : roster_file;
            size_t blen = strlen(base);
            if (blen > 8 && strcmp(base + blen - 8, ".pending") == 0)
            {
                char const* p_end = base + blen - 8;
                char const* dot_hex = p_end;
                while (dot_hex > base && *(dot_hex - 1) != '.')
                    --dot_hex;
                if (dot_hex > base + 1)
                {
                    char const* dot_pid = dot_hex - 1;
                    while (dot_pid > base && *(dot_pid - 1) != '.')
                        --dot_pid;
                    char pid_buf[32];
                    size_t plen = (size_t) ((dot_hex - 1) - dot_pid);
                    if (plen > 0 && plen < sizeof(pid_buf))
                    {
                        memcpy(pid_buf, dot_pid, plen);
                        pid_buf[plen] = '\0';
                        char* endp = NULL;
                        long ticket_pid = strtol(pid_buf, &endp, 10);
                        if (endp == pid_buf + plen && ticket_pid == (long) getpid())
                        {
                            unlink(roster_file);
                        }
                    }
                }
            }
        }
        cbts_free_pending_locked();
        atomic_store_explicit(&g_pending_count, 0, memory_order_release);
        atomic_store_explicit(&g_overflow_taint, 0, memory_order_release);
        atomic_store_explicit(&g_loss_taint, 0, memory_order_release);
        pthread_mutex_unlock(&g_mu);
        if (!was_drained || py_final_ok)
            cbts_unlink_own_c_roster_ticket();
    }
    else
    {
        pthread_mutex_unlock(&g_mu);
        static atomic_int s_warned = 0;
        int expected = 0, ec = first_err ? first_err : EIO;
        if (atomic_compare_exchange_strong(&s_warned, &expected, 1))
        {
            char msg[512];
            int n = snprintf(msg, sizeof(msg),
                "[cbts_cuda_hook] warning: failed to publish native spool in '%s' (errno=%d: %s)\n", spool_dir, ec,
                strerror(ec));
            if (n > 0)
            {
                ssize_t wr = write(STDERR_FILENO, msg, ((size_t) n < sizeof(msg)) ? (size_t) n : (sizeof(msg) - 1));
                (void) wr;
            }
        }
    }
    errno = saved_errno;
}

__attribute__((destructor)) static void cbts_hook_destructor(void)
{
    cbts_cuda_flush_unclaimed_spool();
    if (atomic_load_explicit(&g_owner_pid, memory_order_acquire) == getpid())
    {
        atomic_store_explicit(&g_disabled, 1, memory_order_release);
    }
    cbts_release_snapshots();
}
