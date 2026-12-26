# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Regression tests for production nvshmem_transport_ibgda device enumeration and cleanup.

Exercises the prebuilt ``nvshmem_transport_ibgda.so.<abi>`` plugin directly using two
lightweight C harnesses compiled once per module:

- CPU-only tests (``cpu_only``, collected via ``l0_cpu.yml``): prepend stub
  ``libibverbs.so.1`` and ``libmlx5.so.1`` via ``LD_LIBRARY_PATH`` with
  ``CUDA_VISIBLE_DEVICES=""`` to verify >16 HCA enumeration, the zero-device boundary,
  and mid-enumeration error cleanup without GPU or InfiniBand hardware.
- Live-mlx5 GPU tests (registered in ``l0_gb300.yml``): intercept ``dlopen("libibverbs.so.1")``
  via ``LD_PRELOAD`` to route through a thin forwarding shim (linked against the system
  ``libibverbs.so.1`` so only the instrumented verbs are overridden). Before running the
  fault-injection cases, the fixture probes active ``mlx5_*`` devices with accessible
  ``/dev/infiniband/uverbs*`` nodes to find one that initializes IBGDA cleanly on the host.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest

# NVSHMEMX_ERROR_INTERNAL from NVSHMEM 3.2.5 (src/include/non_abi/nvshmemx_error.h).
_NVSHMEMX_ERROR_INTERNAL = 7
_DEV_INFINIBAND = Path("/dev/infiniband")
_SYS_INFINIBAND_VERBS = Path("/sys/class/infiniband_verbs")

_STUB_IBV_C = r"""
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int idx;
    int is_open;
    char name[64];
} stub_ibv_device;

static int g_num_devices = 0;
static int g_get_list = 0, g_free_list = 0;
static int g_open = 0, g_close = 0, g_bad_close = 0;
static int g_query_dev = 0, g_max_idx = -1;
static stub_ibv_device *g_devices = NULL;
static stub_ibv_device **g_list = NULL;

static int env_int(const char *key, int fallback) {
    const char *val = getenv(key);
    return val ? atoi(val) : fallback;
}

static void note_idx(int idx) {
    if (idx > g_max_idx) g_max_idx = idx;
}

void **ibv_get_device_list(int *num_devices) {
    g_get_list++;
    g_num_devices = env_int("STUB_IBV_NUM_DEVICES", 0);
    int fail_idx = env_int("STUB_IBV_FAIL_QUERY_IDX", -1);
    if (num_devices) *num_devices = g_num_devices;

    g_devices = (stub_ibv_device *)calloc((size_t)(g_num_devices > 0 ? g_num_devices : 1),
                                          sizeof(stub_ibv_device));
    g_list = (stub_ibv_device **)calloc((size_t)(g_num_devices + 1), sizeof(stub_ibv_device *));
    for (int idx = 0; idx < g_num_devices; idx++) {
        g_devices[idx].idx = idx;
        snprintf(g_devices[idx].name, sizeof(g_devices[idx].name),
                 idx == fail_idx ? "mlx5_%d" : "rdmap%ds0", idx);
        g_list[idx] = &g_devices[idx];
    }
    return (void **)g_list;
}

void ibv_free_device_list(void **list) {
    if (list && list == (void **)g_list) {
        g_free_list++;
        free(g_list);
        free(g_devices);
        g_list = NULL;
        g_devices = NULL;
    }
}

const char *ibv_get_device_name(void *dev) {
    if (!dev) return NULL;
    stub_ibv_device *entry = (stub_ibv_device *)dev;
    note_idx(entry->idx);
    return entry->name;
}

void *ibv_open_device(void *dev) {
    if (!dev) return NULL;
    stub_ibv_device *entry = (stub_ibv_device *)dev;
    note_idx(entry->idx);
    entry->is_open = 1;
    g_open++;
    return dev;
}

int ibv_close_device(void *ctx) {
    stub_ibv_device *entry = (stub_ibv_device *)ctx;
    if (!entry || !entry->is_open) {
        g_bad_close++;
        return -1;
    }
    entry->is_open = 0;
    g_close++;
    return 0;
}

int ibv_query_device(void *ctx, void *attr) {
    (void)ctx; (void)attr;
    g_query_dev++;
    return -1;
}

int ibv_fork_init(void) { return 0; }
void *ibv_create_ah(void *pd, void *attr) { (void)pd; (void)attr; return NULL; }
int ibv_query_port(void *ctx, unsigned char port, void *attr) {
    (void)ctx; (void)port; (void)attr; return -1;
}
void *ibv_alloc_pd(void *ctx) { (void)ctx; return NULL; }
void *ibv_reg_mr(void *pd, void *addr, size_t len, int acc) {
    (void)pd; (void)addr; (void)len; (void)acc; return NULL;
}
void *ibv_reg_dmabuf_mr(void *pd, unsigned long long off, size_t len, unsigned long long iova,
                        int fd, int acc) {
    (void)pd; (void)off; (void)len; (void)iova; (void)fd; (void)acc; return NULL;
}
int ibv_dereg_mr(void *mr) { (void)mr; return 0; }
void *ibv_create_cq(void *ctx, int cqe, void *cctx, void *ch, int vec) {
    (void)ctx; (void)cqe; (void)cctx; (void)ch; (void)vec; return NULL;
}
void *ibv_create_qp(void *pd, void *attr) { (void)pd; (void)attr; return NULL; }
int ibv_modify_qp(void *qp, void *attr, int mask) {
    (void)qp; (void)attr; (void)mask; return 0;
}
int ibv_query_gid(void *ctx, unsigned char port, int idx, void *gid) {
    (void)ctx; (void)port; (void)idx; (void)gid; return -1;
}
int ibv_destroy_qp(void *qp) { (void)qp; return 0; }
int ibv_destroy_cq(void *cq) { (void)cq; return 0; }
int ibv_destroy_srq(void *srq) { (void)srq; return 0; }
int ibv_destroy_ah(void *ah) { (void)ah; return 0; }

__attribute__((destructor)) static void report_ibv_stats(void) {
    printf("IBV_STATS get_list=%d free_list=%d open=%d close=%d bad_close=%d "
           "query_dev=%d max_idx=%d\n",
           g_get_list, g_free_list, g_open, g_close, g_bad_close, g_query_dev, g_max_idx);
    fflush(stdout);
}
"""

_STUB_MLX5_C = r"""
#include <stddef.h>

int mlx5dv_is_supported(void *dev) { (void)dev; return 0; }
int mlx5dv_init_obj(void *obj, unsigned long long type) { (void)obj; (void)type; return -1; }
void *mlx5dv_create_qp(void *ctx, void *qp, void *mlx5) {
    (void)ctx; (void)qp; (void)mlx5; return NULL;
}
void *mlx5dv_devx_alloc_uar(void *ctx, unsigned int flags) {
    (void)ctx; (void)flags; return NULL;
}
void mlx5dv_devx_free_uar(void *uar) { (void)uar; }
int mlx5dv_devx_general_cmd(void *ctx, const void *in, size_t inlen, void *out, size_t outlen) {
    (void)ctx; (void)in; (void)inlen; (void)out; (void)outlen; return -1;
}
void *mlx5dv_devx_obj_create(void *ctx, const void *in, size_t inlen, void *out, size_t outlen) {
    (void)ctx; (void)in; (void)inlen; (void)out; (void)outlen; return NULL;
}
int mlx5dv_devx_obj_destroy(void *obj) { (void)obj; return 0; }
int mlx5dv_devx_obj_modify(void *obj, const void *in, size_t inlen, void *out, size_t outlen) {
    (void)obj; (void)in; (void)inlen; (void)out; (void)outlen; return -1;
}
int mlx5dv_devx_query_eqn(void *ctx, unsigned int vec, unsigned int *eqn) {
    (void)ctx; (void)vec; (void)eqn; return -1;
}
int mlx5dv_devx_umem_dereg(void *umem) { (void)umem; return 0; }
void *mlx5dv_devx_umem_reg(void *ctx, void *addr, size_t size, unsigned int access) {
    (void)ctx; (void)addr; (void)size; (void)access; return NULL;
}
void *mlx5dv_devx_umem_reg_ex(void *ctx, void *in) { (void)ctx; (void)in; return NULL; }
"""

_STUB_MLX5_MAP = r"""
MLX5_1.2 { global: mlx5dv_init_obj; };
MLX5_1.3 { global: mlx5dv_create_qp; } MLX5_1.2;
MLX5_1.7 {
    global:
        mlx5dv_is_supported; mlx5dv_devx_alloc_uar; mlx5dv_devx_free_uar;
        mlx5dv_devx_general_cmd;
        mlx5dv_devx_obj_create; mlx5dv_devx_obj_destroy; mlx5dv_devx_obj_modify;
        mlx5dv_devx_query_eqn; mlx5dv_devx_umem_dereg; mlx5dv_devx_umem_reg;
} MLX5_1.3;
MLX5_1.19 { global: mlx5dv_devx_umem_reg_ex; } MLX5_1.7;
"""

_FWD_IBV_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <infiniband/verbs.h>
#undef ibv_query_port
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *g_real = NULL;
static struct ibv_device **g_real_list = NULL;
static struct ibv_device **g_ret_list = NULL;
static int g_using_dup_list = 0;
static struct ibv_pd *g_first_pd = NULL;
static struct ibv_context *g_first_pd_ctx = NULL;
static int g_get_list = 0, g_free_list = 0;
static int g_open = 0, g_close = 0, g_failed_pd_ctx_close_attempts = 0;
static int g_alloc_pd = 0, g_dealloc_pd_attempts = 0, g_dealloc_pd_ok = 0;
static int g_max_port = 0;

static int env_int(const char *key, int fallback) {
    const char *val = getenv(key);
    return val ? atoi(val) : fallback;
}

static void *real_sym(const char *name) {
    if (!g_real) {
        const char *path = getenv("FWD_REAL_IBV_PATH");
        if (!path || path[0] != '/') {
            return NULL;
        }
        g_real = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    }
    return g_real ? dlsym(g_real, name) : NULL;
}

struct ibv_device **ibv_get_device_list(int *num_devices) {
    struct ibv_device **(*fn)(int *) = real_sym("ibv_get_device_list");
    const char *(*name_fn)(struct ibv_device *) = real_sym("ibv_get_device_name");
    g_get_list++;
    int real_n = 0;
    g_real_list = fn ? fn(&real_n) : NULL;
    g_ret_list = g_real_list;
    g_using_dup_list = 0;
    const char *dup_name = getenv("FWD_DUP_DEV");
    if (dup_name && dup_name[0] != '\0' && g_real_list && name_fn) {
        struct ibv_device *match = NULL;
        for (int idx = 0; idx < real_n; idx++) {
            const char *dev_name = name_fn(g_real_list[idx]);
            if (dev_name && strcmp(dev_name, dup_name) == 0) {
                match = g_real_list[idx];
                break;
            }
        }
        if (match) {
            struct ibv_device **dup =
                (struct ibv_device **)calloc(3, sizeof(struct ibv_device *));
            if (dup) {
                dup[0] = match;
                dup[1] = match;
                dup[2] = NULL;
                g_ret_list = dup;
                g_using_dup_list = 1;
                if (num_devices) *num_devices = 2;
                return g_ret_list;
            }
        }
    }
    if (num_devices) *num_devices = real_n;
    return g_ret_list;
}

void ibv_free_device_list(struct ibv_device **list) {
    void (*fn)(struct ibv_device **) = real_sym("ibv_free_device_list");
    if (list && list == g_ret_list) {
        g_free_list++;
        if (g_using_dup_list) {
            free(g_ret_list);
            g_ret_list = NULL;
            g_using_dup_list = 0;
            if (fn && g_real_list) {
                fn(g_real_list);
                g_real_list = NULL;
            }
            return;
        }
        g_ret_list = NULL;
        g_real_list = NULL;
    }
    if (fn) fn(list);
}

struct ibv_context *ibv_open_device(struct ibv_device *dev) {
    struct ibv_context *(*fn)(struct ibv_device *) = real_sym("ibv_open_device");
    struct ibv_context *ctx = fn ? fn(dev) : NULL;
    if (ctx) g_open++;
    return ctx;
}

int ibv_close_device(struct ibv_context *ctx) {
    int (*fn)(struct ibv_context *) = real_sym("ibv_close_device");
    if (env_int("FWD_FAIL_FIRST_PD", 0) && ctx && ctx == g_first_pd_ctx) {
        g_failed_pd_ctx_close_attempts++;
    }
    int rc = fn ? fn(ctx) : -1;
    if (rc == 0) g_close++;
    return rc;
}

int ibv_query_device(struct ibv_context *ctx, struct ibv_device_attr *attr) {
    int (*fn)(struct ibv_context *, struct ibv_device_attr *) = real_sym("ibv_query_device");
    int rc = fn ? fn(ctx, attr) : -1;
    int fake_ports = env_int("FWD_FAKE_PORTS", 0);
    if (rc == 0 && fake_ports > 0 && attr) {
        attr->phys_port_cnt = (uint8_t)fake_ports;
    }
    return rc;
}

int ibv_query_port(struct ibv_context *ctx, uint8_t port_num, struct _compat_ibv_port_attr *attr) {
    if ((int)port_num > g_max_port) g_max_port = (int)port_num;
    int fake_ports = env_int("FWD_FAKE_PORTS", 0);
    if (fake_ports > 0 && port_num > 4) {
        return -1;
    }
    if (fake_ports > 0 && port_num >= 2 && port_num <= 4) {
        struct ibv_port_attr *port_attr = (struct ibv_port_attr *)attr;
        if (port_attr) {
            memset(port_attr, 0, sizeof(*port_attr));
            port_attr->state = IBV_PORT_DOWN;
        }
        return 0;
    }
    int (*fn)(struct ibv_context *, uint8_t, struct _compat_ibv_port_attr *) =
        real_sym("ibv_query_port");
    return fn ? fn(ctx, port_num, attr) : -1;
}

struct ibv_pd *ibv_alloc_pd(struct ibv_context *ctx) {
    struct ibv_pd *(*fn)(struct ibv_context *) = real_sym("ibv_alloc_pd");
    struct ibv_pd *pd = fn ? fn(ctx) : NULL;
    if (pd) {
        g_alloc_pd++;
        if (!g_first_pd) {
            g_first_pd = pd;
            g_first_pd_ctx = ctx;
        }
    }
    return pd;
}

int ibv_dealloc_pd(struct ibv_pd *pd) {
    int (*fn)(struct ibv_pd *) = real_sym("ibv_dealloc_pd");
    g_dealloc_pd_attempts++;
    if (env_int("FWD_FAIL_FIRST_PD", 0) && pd && pd == g_first_pd) {
        return EBUSY;
    }
    int rc = fn ? fn(pd) : -1;
    if (rc == 0) g_dealloc_pd_ok++;
    return rc;
}

__attribute__((destructor)) static void report_fwd_stats(void) {
    printf("FWD_STATS get_list=%d free_list=%d open=%d close=%d alloc_pd=%d "
           "dealloc_pd_attempts=%d dealloc_pd_ok=%d max_port=%d "
           "failed_pd_ctx_close_attempts=%d\n",
           g_get_list, g_free_list, g_open, g_close, g_alloc_pd,
           g_dealloc_pd_attempts, g_dealloc_pd_ok, g_max_port,
           g_failed_pd_ctx_close_attempts);
    fflush(stdout);
    if (g_real) dlclose(g_real);
}
"""

_DL_REDIRECT_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

void *dlopen(const char *filename, int flags) {
    static void *(*real_dlopen)(const char *, int) = NULL;
    if (!real_dlopen) real_dlopen = dlsym(RTLD_NEXT, "dlopen");
    const char *fwd = getenv("FWD_IBV_SO_PATH");
    if (fwd && filename && strcmp(filename, "libibverbs.so.1") == 0) {
        return real_dlopen(fwd, flags);
    }
    return real_dlopen(filename, flags);
}
"""

# Private ABI layout mirrors vendored NVSHMEM 3.2.5 (nvshmem_src_3.2.5-1.txz):
# - struct nvshmem_transport_host_ops & struct nvshmem_transport:
#     src/include/internal/host_transport/transport.h
# - struct nvshmemi_cuda_fn_table (first 15 driver API function pointer slots):
#     src/include/internal/host_transport/cudawrap.h
# Update this driver if DeepEP upgrades NVSHMEM past 3.2.5.
_DRIVER_C = r"""
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct nvshmem_transport_host_ops_pub {
    void *can_reach_peer;
    void *connect_endpoints;
    void *get_mem_handle;
    void *release_mem_handle;
    int (*finalize)(void *transport);
    void *show_info;
    void *progress;
    void *rma;
    void *amo;
    void *fence;
    void *quiet;
    void *enforce_cst;
    void *enforce_cst_at_target;
    void *add_device_remote_mem_handles;
};

struct nvshmem_transport_pub {
    int api_version;
    int type;
    int *cap;
    struct nvshmem_transport_host_ops_pub host_ops;
    void *boot_handle;
    void *state;
    void *type_specific_shared_state;
    void *cache_handle;
    char **device_pci_paths;
    int attr;
    int n_devices;
};

typedef int (*nvshmemt_init_fn)(void **transport, void *cuda_fn_table, int api_version);

static int stub_cu_ctx_get_device(int *dev) { *dev = 0; return 0; }
static int stub_cu_device_get_attribute(int *pi, int attrib, int dev) {
    (void)attrib; (void)dev; *pi = 1; return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const char *so_path = argv[1];
    int api_version = atoi(argv[2]);
    int mlx5_mode = strcmp(argv[3], "mlx5") == 0;
    const char *check_lib = "libibverbs.so.1";
    void *cuda_fn_table[64] = {0};

    if (mlx5_mode) {
        if (argc != 5) return 2;
        check_lib = argv[4];
        void *libcuda = dlopen("libcuda.so.1", RTLD_LAZY);
        if (!libcuda) {
            fprintf(stderr, "dlopen(libcuda.so.1) failed: %s\n", dlerror());
            return 3;
        }
        int (*cuInit_fn)(unsigned int) = dlsym(libcuda, "cuInit");
        int (*cuDeviceGet_fn)(int *, int) = dlsym(libcuda, "cuDeviceGet");
        int (*cuPrimaryRetain_fn)(void **, int) = dlsym(libcuda, "cuDevicePrimaryCtxRetain");
        int (*cuCtxSetCurrent_fn)(void *) = dlsym(libcuda, "cuCtxSetCurrent");
        int dev = 0;
        void *ctx = NULL;
        if (!cuInit_fn || cuInit_fn(0) != 0 || cuDeviceGet_fn(&dev, 0) != 0 ||
            cuPrimaryRetain_fn(&ctx, dev) != 0 || cuCtxSetCurrent_fn(ctx) != 0) {
            fprintf(stderr, "CUDA primary context init failed\n");
            return 4;
        }
        const char *syms[15] = {
            "cuCtxGetDevice", "cuCtxSynchronize", "cuDeviceGet", "cuDeviceGetAttribute",
            "cuPointerSetAttribute", "cuModuleGetGlobal", "cuGetErrorString", "cuGetErrorName",
            "cuCtxSetCurrent", "cuDevicePrimaryCtxRetain", "cuCtxGetCurrent", "cuCtxGetFlags",
            "cuCtxSetFlags", "cuFlushGPUDirectRDMAWrites", "cuMemGetHandleForAddressRange",
        };
        for (int idx = 0; idx < 15; idx++) {
            cuda_fn_table[idx] = dlsym(libcuda, syms[idx]);
        }
    } else {
        cuda_fn_table[0] = (void *)stub_cu_ctx_get_device;
        cuda_fn_table[3] = (void *)stub_cu_device_get_attribute;
    }

    void *handle = dlopen(so_path, RTLD_LAZY);
    if (!handle) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", so_path, dlerror());
        return 5;
    }
    nvshmemt_init_fn init_fn = (nvshmemt_init_fn)dlsym(handle, "nvshmemt_init");
    if (!init_fn) {
        fprintf(stderr, "dlsym(nvshmemt_init) failed: %s\n", dlerror());
        return 6;
    }

    void *transport = NULL;
    int rc = init_fn(&transport, cuda_fn_table, api_version);
    int n_devices = -1;
    int finalize_rc = -999;
    if (mlx5_mode && rc == 0 && transport != NULL) {
        struct nvshmem_transport_pub *pub = (struct nvshmem_transport_pub *)transport;
        n_devices = pub->n_devices;
        finalize_rc = pub->host_ops.finalize(transport);
    }

    void *still_loaded = dlopen(check_lib, RTLD_LAZY | RTLD_NOLOAD);
    int ibv_loaded = still_loaded != NULL;
    if (still_loaded) dlclose(still_loaded);

    if (mlx5_mode) {
        printf("MLX5_RESULT init_rc=%d n_devices=%d finalize_rc=%d ibv_loaded=%d\n",
               rc, n_devices, finalize_rc, ibv_loaded);
    } else {
        printf("DRIVER_RESULT rc=%d transport_null=%d ibv_loaded=%d\n",
               rc, transport == NULL ? 1 : 0, ibv_loaded);
    }
    fflush(stdout);
    dlclose(handle);
    return 0;
}
"""


class IbgdaHarness(NamedTuple):
    driver_bin: Path
    stub_dir: Path
    so_path: Path
    api_version: int


class Mlx5Harness(NamedTuple):
    driver_bin: Path
    fwd_so: Path
    redir_so: Path
    so_path: Path
    api_version: int
    real_ibv: str
    dev0: str


def _require_compiler() -> str:
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("C compiler not available")
    return compiler


def _compile(compiler: str, *args: str | Path) -> None:
    subprocess.run([compiler, *(str(arg) for arg in args)], check=True, timeout=60)


def _find_production_ibgda_so() -> tuple[Path, int]:
    import tensorrt_llm

    nvshmem_dir = Path(tensorrt_llm.__file__).resolve().parent / "libs" / "nvshmem"
    candidates = sorted(nvshmem_dir.glob("nvshmem_transport_ibgda.so.*"))
    if not candidates:
        pytest.skip(f"nvshmem_transport_ibgda.so.* not present under {nvshmem_dir}")
    so_path = candidates[0]
    match = re.search(r"\.so\.(\d+)$", so_path.name)
    assert match is not None, f"Unexpected transport plugin filename: {so_path.name}"
    # Transport plugin SOVERSION maps to NVSHMEM_TRANSPORT_INTERFACE_VERSION
    # (major * 10000 in src/include/internal/host_transport/transport.h).
    return so_path, int(match.group(1)) * 10000


def _uverbs_accessible(ib_sysfs_dir: Path) -> bool:
    nodes: set[str] = set()
    uverbs_dir = ib_sysfs_dir / "device" / "infiniband_verbs"
    if uverbs_dir.is_dir():
        nodes.update(
            entry.name for entry in uverbs_dir.iterdir() if entry.name.startswith("uverbs")
        )
    if not nodes and _SYS_INFINIBAND_VERBS.is_dir():
        dev_name = ib_sysfs_dir.name
        for entry in _SYS_INFINIBAND_VERBS.iterdir():
            ibdev_file = entry / "ibdev"
            if entry.name.startswith("uverbs") and ibdev_file.is_file():
                if ibdev_file.read_text(encoding="utf-8", errors="ignore").strip() == dev_name:
                    nodes.add(entry.name)
    for node in sorted(nodes):
        try:
            fd = os.open(_DEV_INFINIBAND / node, os.O_RDWR | os.O_CLOEXEC)
        except OSError:
            continue
        os.close(fd)
        return True
    return False


def _active_mlx5_devices() -> list[str]:
    ib_root = Path("/sys/class/infiniband")
    if not ib_root.is_dir():
        return []
    active: list[str] = []
    for entry in sorted(ib_root.iterdir()):
        name = entry.name
        if not name.startswith("mlx5_") or "bond" in name:
            continue
        state_file = entry / "ports" / "1" / "state"
        link_file = entry / "ports" / "1" / "link_layer"
        if not state_file.is_file() or not link_file.is_file():
            continue
        state = state_file.read_text(encoding="utf-8", errors="ignore")
        link = link_file.read_text(encoding="utf-8", errors="ignore").strip()
        if "ACTIVE" in state and link in ("InfiniBand", "Ethernet") and _uverbs_accessible(entry):
            active.append(name)
    return active


def _find_system_library(soname: str) -> str | None:
    for lib_dir in ("/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib64"):
        path = Path(lib_dir) / soname
        if path.is_file():
            return str(path.resolve())
    ldconfig = shutil.which("ldconfig") or "/sbin/ldconfig"
    if Path(ldconfig).is_file():
        res = subprocess.run(
            [ldconfig, "-p"], capture_output=True, text=True, check=False, timeout=30
        )
        for line in res.stdout.splitlines():
            if f"{soname} " in line and "=>" in line:
                resolved = Path(line.split("=>", 1)[1].strip())
                if resolved.is_absolute() and resolved.is_file():
                    return str(resolved.resolve())
    return None


def _find_real_libibverbs() -> str:
    resolved = _find_system_library("libibverbs.so.1")
    if resolved is None:
        pytest.skip("Absolute path to system libibverbs.so.1 not found")
    return resolved


def _parse_kv_output(stdout: str, prefixes: tuple[str, ...]) -> dict[str, int]:
    parsed: dict[str, int] = {}
    for line in stdout.splitlines():
        if line.startswith(prefixes):
            for token in line.split()[1:]:
                key, value = token.split("=", 1)
                parsed[key] = int(value)
    return parsed


def _run_driver(
    argv: list[str],
    *,
    env: dict[str, str],
    timeout: int,
    prefixes: tuple[str, ...],
    required_keys: tuple[str, ...],
    check: bool = True,
) -> tuple[int, dict[str, int], str, str]:
    proc = subprocess.run(
        argv,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=timeout,
    )
    parsed = _parse_kv_output(proc.stdout, prefixes)
    if check:
        assert proc.returncode == 0, (
            f"driver exited with {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
        assert all(key in parsed for key in required_keys), (
            f"Missing expected output markers {required_keys}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc.returncode, parsed, proc.stdout, proc.stderr


def _build_mlx5_env(
    *,
    real_ibv: str,
    fwd_so: Path,
    redir_so: Path,
    extra_env: dict[str, str],
    malloc_debug: str | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "NVSHMEM_HCA_LIST",
        "NVSHMEM_HCA_PE_MAPPING",
        "FWD_DUP_DEV",
        "FWD_FAKE_PORTS",
        "FWD_FAIL_FIRST_PD",
    ):
        env.pop(key, None)
    env["FWD_REAL_IBV_PATH"] = real_ibv
    env["FWD_IBV_SO_PATH"] = str(fwd_so)
    preloads = [str(redir_so)]
    if malloc_debug:
        preloads.append(malloc_debug)
        env["GLIBC_TUNABLES"] = "glibc.malloc.check=3"
    existing_preload = env.get("LD_PRELOAD", "")
    if existing_preload:
        preloads.append(existing_preload)
    env["LD_PRELOAD"] = ":".join(preloads)
    env.update(extra_env)
    return env


def _run_enum_case(
    harness: IbgdaHarness,
    *,
    num_devices: int,
    fail_query_idx: int = -1,
) -> dict[str, int]:
    env = os.environ.copy()
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = (
        f"{harness.stub_dir}:{existing_ld}" if existing_ld else str(harness.stub_dir)
    )
    malloc_debug = _find_system_library("libc_malloc_debug.so.0")
    if malloc_debug:
        existing_preload = env.get("LD_PRELOAD", "")
        env["LD_PRELOAD"] = (
            f"{malloc_debug}:{existing_preload}" if existing_preload else malloc_debug
        )
        env["GLIBC_TUNABLES"] = "glibc.malloc.check=3"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["STUB_IBV_NUM_DEVICES"] = str(num_devices)
    env["STUB_IBV_FAIL_QUERY_IDX"] = str(fail_query_idx)

    _, parsed, _, _ = _run_driver(
        [str(harness.driver_bin), str(harness.so_path), str(harness.api_version), "cpu"],
        env=env,
        timeout=30,
        prefixes=("DRIVER_RESULT ", "IBV_STATS "),
        required_keys=("rc", "get_list"),
    )
    return parsed


def _run_mlx5_case(
    harness: Mlx5Harness,
    *,
    extra_env: dict[str, str],
    check: bool = True,
) -> tuple[int, dict[str, int], str, str]:
    malloc_debug = _find_system_library("libc_malloc_debug.so.0")
    env = _build_mlx5_env(
        real_ibv=harness.real_ibv,
        fwd_so=harness.fwd_so,
        redir_so=harness.redir_so,
        extra_env=extra_env,
        malloc_debug=malloc_debug,
    )
    return _run_driver(
        [
            str(harness.driver_bin),
            str(harness.so_path),
            str(harness.api_version),
            "mlx5",
            str(harness.fwd_so),
        ],
        env=env,
        timeout=60,
        prefixes=("MLX5_RESULT ", "FWD_STATS "),
        required_keys=("init_rc", "get_list"),
        check=check,
    )


def _probe_usable_mlx5_device(
    driver_bin: Path,
    fwd_so: Path,
    redir_so: Path,
    so_path: Path,
    api_version: int,
    real_ibv: str,
    devices: list[str],
) -> str:
    skipped: list[str] = []
    for dev in devices:
        probe_harness = Mlx5Harness(
            driver_bin, fwd_so, redir_so, so_path, api_version, real_ibv, dev
        )
        rc, stats, stdout, stderr = _run_mlx5_case(
            probe_harness,
            extra_env={"NVSHMEM_HCA_LIST": f"{dev}:1"},
            check=False,
        )
        if rc != 0 or "init_rc" not in stats or "get_list" not in stats:
            pytest.fail(
                f"IBGDA probe for {dev} exited with {rc} or missed markers\n"
                f"stdout:\n{stdout}\nstderr:\n{stderr}"
            )
        if stats["init_rc"] == 0:
            if stats.get("finalize_rc") != 0:
                pytest.fail(
                    f"IBGDA probe for {dev} initialized but finalize failed "
                    f"(finalize_rc={stats.get('finalize_rc')})\n"
                    f"stdout:\n{stdout}\nstderr:\n{stderr}"
                )
            return dev
        combined = f"{stdout}\n{stderr}"
        if stats["init_rc"] == _NVSHMEMX_ERROR_INTERNAL:
            if "neither nv_peer_mem, or nvidia_peermem detected" in combined:
                pytest.skip("IBGDA transport unavailable on host (no DMA-BUF or nvidia_peermem)")
            if (
                re.search(rf"\bdevice {re.escape(dev)}\b[^\n]*Skipping", combined)
                or "found inactive port or port with non IB/RoCE link layer protocol, skipping..."
                in combined
            ):
                skipped.append(dev)
                continue
        pytest.fail(
            f"IBGDA probe for {dev} failed with unexpected init_rc={stats['init_rc']}\n"
            f"stdout:\n{stdout}\nstderr:\n{stderr}"
        )
    pytest.skip(f"No IBGDA-usable mlx5 device found on this host (rejected: {', '.join(skipped)})")


@pytest.fixture(scope="module")
def ibgda_harness(tmp_path_factory: pytest.TempPathFactory) -> IbgdaHarness:
    compiler = _require_compiler()
    so_path, api_version = _find_production_ibgda_so()
    work_dir = tmp_path_factory.mktemp("ibgda_enum_harness")

    ibv_c = work_dir / "stub_ibv.c"
    mlx5_c = work_dir / "stub_mlx5.c"
    mlx5_map = work_dir / "stub_mlx5.map"
    driver_c = work_dir / "driver.c"
    ibv_c.write_text(_STUB_IBV_C, encoding="utf-8")
    mlx5_c.write_text(_STUB_MLX5_C, encoding="utf-8")
    mlx5_map.write_text(_STUB_MLX5_MAP, encoding="utf-8")
    driver_c.write_text(_DRIVER_C, encoding="utf-8")

    _compile(
        compiler,
        "-shared",
        "-fPIC",
        "-Wl,-soname,libibverbs.so.1",
        ibv_c,
        "-o",
        work_dir / "libibverbs.so.1",
    )
    _compile(
        compiler,
        "-shared",
        "-fPIC",
        "-Wl,-soname,libmlx5.so.1",
        f"-Wl,--version-script,{mlx5_map}",
        mlx5_c,
        "-o",
        work_dir / "libmlx5.so.1",
    )
    driver_bin = work_dir / "driver"
    _compile(compiler, driver_c, "-ldl", "-o", driver_bin)
    return IbgdaHarness(driver_bin, work_dir, so_path, api_version)


@pytest.fixture(scope="module")
def mlx5_harness(tmp_path_factory: pytest.TempPathFactory) -> Mlx5Harness:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for live mlx5 IBGDA tests")
    devices = _active_mlx5_devices()
    if not devices:
        pytest.skip("No active, accessible mlx5 InfiniBand/RoCE device available on this host")
    if not Path("/usr/include/infiniband/verbs.h").is_file():
        pytest.skip("infiniband/verbs.h header not available")
    compiler = _require_compiler()

    real_ibv = _find_real_libibverbs()
    so_path, api_version = _find_production_ibgda_so()
    work_dir = tmp_path_factory.mktemp("ibgda_mlx5_harness")

    fwd_c = work_dir / "fwd_ibv.c"
    redir_c = work_dir / "dl_redirect.c"
    driver_c = work_dir / "driver.c"
    fwd_c.write_text(_FWD_IBV_C, encoding="utf-8")
    redir_c.write_text(_DL_REDIRECT_C, encoding="utf-8")
    driver_c.write_text(_DRIVER_C, encoding="utf-8")

    fwd_so = work_dir / "libibv_fwd.so"
    redir_so = work_dir / "libdl_redirect.so"
    driver_bin = work_dir / "driver"
    _compile(
        compiler, "-shared", "-fPIC", fwd_c, "-Wl,--no-as-needed", real_ibv, "-ldl", "-o", fwd_so
    )
    _compile(compiler, "-shared", "-fPIC", redir_c, "-ldl", "-o", redir_so)
    _compile(compiler, driver_c, "-ldl", "-o", driver_bin)

    dev0 = _probe_usable_mlx5_device(
        driver_bin, fwd_so, redir_so, so_path, api_version, real_ibv, devices
    )
    return Mlx5Harness(driver_bin, fwd_so, redir_so, so_path, api_version, real_ibv, dev0)


def _assert_verbs_released(stats: dict[str, int]) -> None:
    assert stats["get_list"] == 1
    assert stats["free_list"] == 1
    assert stats["ibv_loaded"] == 0


def _assert_clean_fallback(stats: dict[str, int]) -> None:
    assert stats["rc"] == _NVSHMEMX_ERROR_INTERNAL
    assert stats["transport_null"] == 1
    assert stats["bad_close"] == 0
    assert stats["open"] == stats["close"]
    _assert_verbs_released(stats)


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_devices", [0, 64])
def test_more_than_max_hcas_fallback_cleans_up(
    ibgda_harness: IbgdaHarness,
    num_devices: int,
) -> None:
    """Zero or >16 non-mlx5 RDMA devices must fail cleanly without overflow or resource leaks."""
    stats = _run_enum_case(ibgda_harness, num_devices=num_devices)
    _assert_clean_fallback(stats)
    assert stats["open"] == num_devices
    assert stats["max_idx"] == num_devices - 1


@pytest.mark.cpu_only
def test_mid_enumeration_error_cleans_up(ibgda_harness: IbgdaHarness) -> None:
    """An ibv_query_device failure past index 15 must release opened handles and device list."""
    stats = _run_enum_case(ibgda_harness, num_devices=24, fail_query_idx=18)
    _assert_clean_fallback(stats)
    assert stats["query_dev"] == 1
    assert stats["open"] == 19
    assert stats["max_idx"] == 18


def test_mlx5_port_clamp_and_finalize(mlx5_harness: Mlx5Harness) -> None:
    """A device reporting >MAX_NUM_PORTS (4) must clamp port queries to 4 and finalize cleanly."""
    _, stats, _, _ = _run_mlx5_case(
        mlx5_harness,
        extra_env={"NVSHMEM_HCA_LIST": mlx5_harness.dev0, "FWD_FAKE_PORTS": "6"},
    )
    assert stats["init_rc"] == 0
    assert stats["max_port"] == 4
    assert stats["n_devices"] == 1
    assert stats["finalize_rc"] == 0
    assert stats["alloc_pd"] == 1
    assert stats["dealloc_pd_ok"] == 1
    assert stats["open"] == stats["close"]
    _assert_verbs_released(stats)


def test_mlx5_mapping_growth_and_finalize(mlx5_harness: Mlx5Harness) -> None:
    """Replicated HCA-to-PE mappings above MAX_NUM_PES_PER_NODE (32) must grow and finalize once."""
    _, stats, _, _ = _run_mlx5_case(
        mlx5_harness,
        extra_env={"NVSHMEM_HCA_PE_MAPPING": f"{mlx5_harness.dev0}:1:40"},
    )
    assert stats["init_rc"] == 0
    assert stats["n_devices"] == 40
    assert stats["finalize_rc"] == 0
    assert stats["alloc_pd"] == 1
    assert stats["dealloc_pd_attempts"] == 1
    assert stats["dealloc_pd_ok"] == 1
    assert stats["open"] == stats["close"]
    _assert_verbs_released(stats)


def test_mlx5_finalize_error_cleans_up_remaining_devices(mlx5_harness: Mlx5Harness) -> None:
    """A dealloc_pd failure on one device must still preserve error and clean up independent ones."""
    _, stats, _, _ = _run_mlx5_case(
        mlx5_harness,
        extra_env={
            "NVSHMEM_HCA_LIST": f"{mlx5_harness.dev0}:1",
            "FWD_DUP_DEV": mlx5_harness.dev0,
            "FWD_FAIL_FIRST_PD": "1",
        },
    )
    assert stats["init_rc"] == 0
    assert stats["n_devices"] == 2
    assert stats["finalize_rc"] == _NVSHMEMX_ERROR_INTERNAL
    assert stats["alloc_pd"] == 2
    assert stats["dealloc_pd_attempts"] == 2
    assert stats["dealloc_pd_ok"] == 1
    assert stats["close"] == stats["open"] - 1
    assert stats["failed_pd_ctx_close_attempts"] == 0
    _assert_verbs_released(stats)
