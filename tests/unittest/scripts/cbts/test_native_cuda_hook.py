# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Standalone regression tests for `cbts_cuda_hook.c`."""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence

import pytest
from click.testing import CliRunner

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.command.coverage.collection.pystart_report import main as pystart_report_main
from cbts.coverage.collection.compact_db import write_leaf_database
from cbts.coverage.collection.native_runtime import build_cuda_preload_hook

from scripts.cbts._native_helpers import isolate_cbts_ci_env

_HOOK_TEST_REPO_ROOT = Path(__file__).resolve().parents[4]
_HOOK_C_SRC = (
    _HOOK_TEST_REPO_ROOT / "jenkins/scripts/cbts/cbts/coverage/collection/cbts_cuda_hook.c"
)

pytestmark = pytest.mark.cpu_only
cbts_ci_env_fixture = pytest.fixture(autouse=True)(isolate_cbts_ci_env)


def _hook_find_cc() -> str:
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        pytest.skip("C compiler required")
    return cc


@pytest.fixture(scope="module")
def _shared_hook_so(tmp_path_factory: pytest.TempPathFactory) -> Path:
    _hook_find_cc()
    return build_cuda_preload_hook(tmp_path_factory.mktemp("hook_so") / "libcbts_cuda_hook.so")


def _hook_clean_env(
    *, preload_libs: Sequence[str | Path] = (), extra_env: Mapping[str, str] | None = None
) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CBTS_")}
    unrelated = [
        item
        for tok in env.get("LD_PRELOAD", "").split(":")
        for item in tok.split()
        if item and "libcbts_cuda_hook" not in os.path.basename(item)
    ]
    merged = [str(p) for p in preload_libs if p] + unrelated
    if merged:
        env["LD_PRELOAD"] = ":".join(merged)
    else:
        env.pop("LD_PRELOAD", None)
    if extra_env:
        env.update(extra_env)
    return env


_C_PRELUDE = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct { unsigned int x, y, z; } dim3_t;
typedef struct {
    void* func; dim3_t gridDim, blockDim; unsigned int sharedMemBytes; void **kernelParams, **extra;
} cudaKernelNodeParams_t;
typedef struct { int result; void *errorNode, *errorFromNode; } graphExecUpdateResultInfo_t;
typedef struct {
    unsigned gx, gy, gz, bx, by, bz, smem; void *hStream, *attrs; unsigned numAttrs;
} CUlaunchConfig_t;
typedef struct {
    void* func; unsigned gx, gy, gz, bx, by, bz, smem; void **kp, **ex, *kern, *ctx; unsigned char pad[64];
} KParamsV2_t;

typedef struct {
    size_t (*drain)(char*, size_t);
    int (*ov)(void), (*loss)(void), (*ready)(void);
    void (*sim_launch)(const char*, void*), (*sim_glaunch)(void*), (*disable_fn)(void);
    int (*rt_launch)(const void*, dim3_t, dim3_t, void**, size_t, void*);
    int (*rt_beg)(void*, int), (*rt_end)(void*, void**);
    int (*rt_inst)(void**, void*, unsigned long long);
    int (*rt_glaunch)(void*, void*), (*rt_gl_ptsz)(void*, void*), (*drv_gl_ptsz)(void*, void*);
    int (*rt_edestroy)(void*);
} cbts_test_api_t;

static inline cbts_test_api_t load_cbts_api(void) {
    cbts_test_api_t a = {
        .drain = dlsym(RTLD_DEFAULT, "cbts_cuda_drain_kernels"),
        .ov = dlsym(RTLD_DEFAULT, "cbts_cuda_consume_overflow"),
        .loss = dlsym(RTLD_DEFAULT, "cbts_cuda_consume_loss"),
        .ready = dlsym(RTLD_DEFAULT, "cbts_cuda_probe_ready"),
        .sim_launch = dlsym(RTLD_DEFAULT, "cbts_cuda_simulate_launch"),
        .sim_glaunch = dlsym(RTLD_DEFAULT, "cbts_cuda_simulate_graph_launch"),
        .disable_fn = dlsym(RTLD_DEFAULT, "cbts_cuda_disable_in_process"),
        .rt_launch = dlsym(RTLD_DEFAULT, "cudaLaunchKernel"),
        .rt_beg = dlsym(RTLD_DEFAULT, "cudaStreamBeginCapture"),
        .rt_end = dlsym(RTLD_DEFAULT, "cudaStreamEndCapture"),
        .rt_inst = dlsym(RTLD_DEFAULT, "cudaGraphInstantiateWithFlags"),
        .rt_glaunch = dlsym(RTLD_DEFAULT, "cudaGraphLaunch"),
        .rt_gl_ptsz = dlsym(RTLD_DEFAULT, "cudaGraphLaunch_ptsz"),
        .drv_gl_ptsz = dlsym(RTLD_DEFAULT, "cuGraphLaunch_ptsz"),
        .rt_edestroy = dlsym(RTLD_DEFAULT, "cudaGraphExecDestroy"),
    };
    return a;
}
"""


def _build_c(
    tmp_path: Path, name: str, code: str, *, shared: bool = False, flags: Sequence[str] = ()
) -> Path:
    cc = _hook_find_cc()
    src = tmp_path / f"{name}.c"
    out = tmp_path / (f"lib{name}.so" if shared else name)
    src.write_text(_C_PRELUDE + "\n" + code, encoding="utf-8")
    sh_flags = ["-shared", "-fPIC"] if shared else ["-ldl"]
    subprocess.run(
        [cc, "-std=c11", "-O2", *sh_flags, str(src), *flags, "-o", str(out)], check=True, timeout=60
    )
    return out


def _run_bin(
    exe: Path,
    *args: str | Path,
    preload: Sequence[str | Path] = (),
    extra_env: Mapping[str, str] | None = None,
    check: bool = True,
    timeout: int = 15,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(exe), *(str(a) for a in args)],
        env=_hook_clean_env(preload_libs=preload, extra_env=extra_env),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )


def test_cuda_hook_license_header_strict_build_and_exported_abi(tmp_path: Path) -> None:
    """Verify Apache-2.0 header, strict C11 build, and 96 exports."""
    cc = _hook_find_cc()
    raw_text = _HOOK_C_SRC.read_text(encoding="utf-8")
    assert raw_text.startswith("/*\n")
    first_comment = raw_text[: raw_text.index("*/") + 2]
    for required_line in (
        "SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION",
        "SPDX-License-Identifier: Apache-2.0",
        'Licensed under the Apache License, Version 2.0 (the "License");',
        "http://www.apache.org/licenses/LICENSE-2.0",
        "WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.",
        "limitations under the License.",
    ):
        assert required_line in first_comment
    stripped_lines = [
        "" if not s.strip("*") else (s[2:] if s.startswith("* ") else s)
        for raw_ln in first_comment.splitlines()
        if (s := raw_ln.strip()) == "*" or s.strip("*/")
    ]
    paragraphs = [" ".join(p.split()) for p in "\n".join(stripped_lines).split("\n\n") if p.strip()]
    assert len(paragraphs) == 4, f"Expected 4 clean license paragraphs, got: {paragraphs}"

    hook_so = tmp_path / "libcbts_cuda_hook.so"
    strict_flags = "-std=c11 -Wall -Wextra -Werror -O2 -shared -fPIC".split()
    comp = subprocess.run(
        [cc, *strict_flags, str(_HOOK_C_SRC), "-o", str(hook_so), "-ldl", "-lpthread"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert comp.returncode == 0 and comp.stderr.strip() == "", f"Strict C11 build:\n{comp.stderr}"

    if nm := shutil.which("nm"):
        nm_out = subprocess.check_output(
            [nm, "-D", "--defined-only", str(hook_so)], text=True, timeout=60
        )
        t_syms = {p[2] for ln in nm_out.splitlines() if len(p := ln.split()) >= 3 and p[1] == "T"}
        assert len(t_syms) == 119
        for must_have in (
            "cbts_cuda_hook_abi_version",
            "cbts_cuda_consume_loss",
            "cbts_cuda_consume_overflow",
            "cbts_cuda_drain_kernels",
            "cudaGraphExecKernelNodeSetParams",
            "cudaGraphLaunch_ptsz",
            "cuGraphLaunch_ptsz",
            "cuGraphAddKernelNode_v2",
            "cuGraphExecUpdate_v2",
            "cuGetProcAddress",
            "cuGetProcAddress_v2",
            "dlclose",
            "dlsym",
        ):
            assert must_have in t_syms


def test_cuda_hook_missing_provider_errors_rtld_local_retention_and_sticky_last_error(
    tmp_path: Path, _shared_hook_so: Path
) -> None:
    """Miss errors preserve outputs; RTLD_LOCAL retention & sticky error."""
    rt_so = _build_c(
        tmp_path,
        "local_cudart",
        r"""
static int s_last_err = 0, s_fail_next = 0, s_fail_destroy = 0;
void mock_rt_set_last_error(int e) { s_last_err = e; }
void mock_rt_set_fail_launch(int f) { s_fail_next = f; }
void mock_rt_set_fail_destroy(int f) { s_fail_destroy = f; }
int cudaPeekAtLastError(void) { return s_last_err; }
int cudaGetLastError(void) { int prev = s_last_err; s_last_err = 0; return prev; }
int __cudaGetKernel(void** out_kern, const void* host_func) {
    if (host_func && strcmp((const char*)host_func, "unregistered_fatbin_stub") == 0) {
        return (s_last_err = 98);
    }
    *out_kern = (void*)host_func;
    return 0;
}
int cudaLaunchKernel(const void* f, dim3_t g, dim3_t b, void** a, size_t sm, void* s) {
    (void)f; (void)g; (void)b; (void)a; (void)sm; (void)s;
    return s_fail_next ? 701 : 0;
}
int cudaStreamBeginCapture(void* s, int mode) { (void)s; (void)mode; return 0; }
int cudaStreamEndCapture(void* s, void** pg) { (void)s; *pg = (void*)0x4100; return 0; }
int cudaGraphInstantiateWithFlags(void** pe, void* g, unsigned long long fl) {
    (void)g; (void)fl; *pe = (void*)0x5100; return 0;
}
int cudaGraphLaunch(void* e, void* s) { (void)e; (void)s; return 0; }
int cudaGraphExecDestroy(void* e) { (void)e; return s_fail_destroy ? 400 : 0; }
""",
        shared=True,
    )
    drv_so = _build_c(
        tmp_path,
        "local_cuda",
        """#include <string.h>
static int s_v1_host_calls = 0;
static int mock_v1_cuLaunchHostFunc(void* s, void* cb, void* ud) {
    (void)s; (void)cb; (void)ud; s_v1_host_calls++; return 0;
}
static int mock_v1_cuLaunchHostFunc_ptsz(void* s, void* cb, void* ud) {
    (void)s; (void)cb; (void)ud; s_v1_host_calls++; return 0;
}
int mock_drv_v1_host_calls(void) { return s_v1_host_calls; }
int cuKernelGetName(const char** name, void* k) { *name = (const char*)k; return 0; }
int cuGetProcAddress(const char* sym, void** pfn, int ver, unsigned long long fl) {
    (void)ver;
    if (sym && strcmp(sym, "cuLaunchHostFunc") == 0) {
        *pfn = (fl & 2ULL) ? (void*)&mock_v1_cuLaunchHostFunc_ptsz : (void*)&mock_v1_cuLaunchHostFunc;
        return 0;
    }
    return 500;
}
""",
        shared=True,
    )
    bin_exe = _build_c(
        tmp_path,
        "check_23",
        r"""
int main(int argc, char** argv) {
    (void)argc;
    cbts_test_api_t a = load_cbts_api();
    int (*drv_end)(void*, void**) = dlsym(RTLD_DEFAULT, "cuStreamEndCapture");
    int (*gpa1)(const char*, void**, int, uint64_t) = dlsym(RTLD_DEFAULT, "cuGetProcAddress");
    int (*gpa2)(const char*, void**, int, uint64_t, int*) = dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2");

    dim3_t d1 = {1, 1, 1};
    void *sentinel_g = (void*)0xCAFEBABEULL, *sentinel_fn = (void*)0xDEADC0DEULL;
    int sentinel_st = 777;
    int (*hf_v2)(void*, void*, void*, unsigned int) = dlsym(RTLD_DEFAULT, "cudaLaunchHostFunc_v2");
    int (*hf_v2p)(void*, void*, void*, unsigned int) = dlsym(RTLD_DEFAULT, "cudaLaunchHostFunc_v2_ptsz");
    assert(a.rt_launch("hidden_kern", d1, d1, NULL, 0, NULL) == 500);
    assert(a.rt_end(NULL, &sentinel_g) == 500 && sentinel_g == (void*)0xCAFEBABEULL);
    assert(hf_v2(NULL, NULL, NULL, 1U) == 500 && hf_v2p(NULL, NULL, NULL, 1U) == 500);
    assert(drv_end(NULL, &sentinel_g) == 500 && sentinel_g == (void*)0xCAFEBABEULL);
    assert(gpa1("cuLaunchKernel", &sentinel_fn, 12000, 0) == 500 && sentinel_fn == (void*)0xDEADC0DEULL);
    assert(gpa2("cuLaunchKernel", &sentinel_fn, 12000, 0, &sentinel_st) == 500);
    assert(sentinel_fn == (void*)0xDEADC0DEULL && sentinel_st == 777);

    char buf[4096];
    assert(a.drain(buf, sizeof(buf)) == 0 && a.ov() == 0 && a.loss() == 0);

    void *h_rt = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL), *h_drv = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    assert(h_rt && h_drv);
    int (*chf_v2)(void*, void*, void*, unsigned int) = dlsym(RTLD_DEFAULT, "cuLaunchHostFunc_v2");
    int (*chf_v2p)(void*, void*, void*, unsigned int) = dlsym(RTLD_DEFAULT, "cuLaunchHostFunc_v2_ptsz");
    int (*v1_calls)(void) = dlsym(h_drv, "mock_drv_v1_host_calls");
    assert(hf_v2(NULL, NULL, NULL, 1U) == 500 && hf_v2p(NULL, NULL, NULL, 1U) == 500);
    assert(chf_v2(NULL, NULL, NULL, 1U) == 500 && chf_v2p(NULL, NULL, NULL, 1U) == 500);
    assert(v1_calls() == 0);
    void (*set_err)(int) = dlsym(h_rt, "mock_rt_set_last_error");
    void (*set_fail_launch)(int) = dlsym(h_rt, "mock_rt_set_fail_launch");
    void (*set_fail_destroy)(int) = dlsym(h_rt, "mock_rt_set_fail_destroy");
    int (*peek_err)(void) = dlsym(h_rt, "cudaPeekAtLastError");

    set_fail_launch(1);
    assert(a.rt_launch("never_recorded_kern", d1, d1, NULL, 0, NULL) == 701);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.ov() == 0 && a.loss() == 0);
    set_fail_launch(0);

    set_err(0);
    assert(a.rt_launch("unregistered_fatbin_stub", d1, d1, NULL, 0, NULL) == 0);
    assert(peek_err() == 0 && a.loss() == 1 && a.ov() == 0);

    set_err(0);
    assert(a.rt_launch("rtld_local_fatbin_kern", d1, d1, NULL, 0, NULL) == 0 && peek_err() == 0);
    set_err(77);
    assert(a.rt_launch("unregistered_fatbin_stub", d1, d1, NULL, 0, NULL) == 0 && peek_err() == 77);
    assert(a.loss() == 1);
    set_err(0);
    assert(a.rt_launch("rtld_local_second_kern", d1, d1, NULL, 0, NULL) == 0 && peek_err() == 0);

    dlclose(h_rt);
    dlclose(h_drv);
    assert(a.drain(buf, sizeof(buf)) > 0);
    assert(strstr(buf, "cuda_kernel:rtld_local_fatbin_kern\n") != NULL);
    assert(strstr(buf, "cuda_kernel:rtld_local_second_kern\n") != NULL);

    assert(a.rt_beg(NULL, 0) == 0);
    assert(a.rt_launch("retained_provider_cap_kern", d1, d1, NULL, 0, NULL) == 0);
    void *cap_g = NULL, *ge = NULL;
    assert(a.rt_end(NULL, &cap_g) == 0 && cap_g == (void*)0x4100);
    assert(a.rt_inst(&ge, cap_g, 0) == 0 && ge == (void*)0x5100);
    a.drain(buf, sizeof(buf));

    set_fail_destroy(1);
    assert(a.rt_edestroy(ge) == 400 && a.rt_glaunch(ge, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) > 0 && strcmp(buf, "cuda_kernel:retained_provider_cap_kern\n") == 0);
    /* Failed node inspection (`cudaGraphGetNodes` absent in mock) marks loss while retaining known names */
    assert(a.loss() == 1);

    set_fail_destroy(0);
    assert(a.rt_edestroy(ge) == 0 && a.rt_glaunch(ge, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.loss() == 1 && a.ov() == 0);

    char huge_name[128], small_buf[64];
    memset(huge_name, 'Q', sizeof(huge_name) - 1);
    huge_name[sizeof(huge_name) - 1] = '\0';
    a.sim_launch(huge_name, NULL);
    a.sim_launch("tiny_ok", NULL);
    assert(a.drain(small_buf, sizeof(small_buf)) > 0 && strcmp(small_buf, "cuda_kernel:tiny_ok\n") == 0);
    assert(a.ov() == 1 && a.drain(buf, sizeof(buf)) == 0);
    puts("CHECK_23_OK");
    return 0;
}
""",
    )
    assert "CHECK_23_OK" in _run_bin(bin_exe, rt_so, drv_so, preload=[_shared_hook_so]).stdout


def test_cuda_hook_gpa_stream_modes_abi_versions_two_thread_ptds_and_dlsym_wrapper(
    tmp_path: Path, _shared_hook_so: Path
) -> None:
    """Stream/ABI pools, 2-thread PTDS, and dlsym."""
    drv1_so = _build_c(
        tmp_path,
        "drv1",
        r"""
static _Atomic int s_drv1_launches = 0, s_v1_beg = 0, s_v2_beg = 0, s_inst_v1 = 0, s_inst_fl = 0;
static _Atomic uintptr_t s_next_graph = 0x6000, s_next_exec = 0x7000;
int drv1_counts(int idx) {
    int vals[5] = {s_drv1_launches, s_v1_beg, s_v2_beg, s_inst_v1, s_inst_fl};
    return vals[idx];
}
static int p1_cuFuncGetName(const char** out, void* f) {
    const char* s = (const char*)f;
    if (!s || strncmp(s, "FN:", 3) != 0) return 400;
    *out = s + 3; return 0;
}
static int p1_cuKernelGetName(const char** out, void* k) {
    const char* s = (const char*)k;
    if (!s || strncmp(s, "KN:", 3) != 0) return 400;
    *out = s + 3; return 0;
}
int cuLaunchKernel(void* f, unsigned g1, unsigned g2, unsigned g3,
    unsigned b1, unsigned b2, unsigned b3, unsigned sm, void* s, void** p, void** x) {
    (void)f;(void)g1;(void)g2;(void)g3;(void)b1;(void)b2;(void)b3;(void)sm;(void)s;(void)p;(void)x;
    s_drv1_launches++; return 0;
}
int cuLaunchKernelEx(const CUlaunchConfig_t* cfg, void* f, void** p, void** x) {
    (void)cfg; (void)f; (void)p; (void)x; s_drv1_launches++; return 0;
}
static int p1_beg_v1(void* s) { (void)s; s_v1_beg++; return 0; }
static int p1_beg_v2(void* s, int m) { (void)s; (void)m; s_v2_beg++; return 0; }
static int p1_end_cap(void* s, void** g) {
    *g = (s == (void*)0x7777) ? (void*)0x7778 : (void*)(s_next_graph++);
    return 0;
}
static int p1_add_kern(void** n, void* g, const void* d, size_t nd, const void* p) {
    (void)g; (void)d; (void)nd; (void)p; if (n) *n = (void*)0x8801; return 0;
}
static int p1_add_child(void** n, void* g, const void* d, size_t nd, void* cg) {
    (void)g; (void)d; (void)nd; (void)cg; if (n) *n = (void*)0x8802; return 0;
}
static int p1_inst_v1(void** e, void* g, void* en, char* lb, size_t bs) {
    (void)g; (void)en; (void)lb; (void)bs; s_inst_v1++; *e = (void*)(s_next_exec++); return 0;
}
static int p1_inst_fl(void** e, void* g, unsigned long long fl) {
    (void)g; (void)fl; s_inst_fl++; *e = (void*)(s_next_exec++); return 0;
}
static int p1_glaunch(void* e, void* s) { (void)e; (void)s; return 0; }

int cuGetProcAddress(const char* sym, void** pfn, int ver, uint64_t flags) {
    (void)flags;
    if (strcmp(sym, "cuMissingNullOk") == 0) { *pfn = NULL; return 0; }
    if (strcmp(sym, "cuFuncGetName") == 0) { *pfn = (void*)&p1_cuFuncGetName; return 0; }
    if (strcmp(sym, "cuKernelGetName") == 0) { *pfn = (void*)&p1_cuKernelGetName; return 0; }
    if (strcmp(sym, "cuLaunchKernel") == 0) { *pfn = (void*)&cuLaunchKernel; return 0; }
    if (strcmp(sym, "cuStreamBeginCapture") == 0) {
        *pfn = (ver < 10010) ? (void*)&p1_beg_v1 : (void*)&p1_beg_v2; return 0;
    }
    if (strcmp(sym, "cuStreamEndCapture") == 0) { *pfn = (void*)&p1_end_cap; return 0; }
    if (strcmp(sym, "cuGraphAddKernelNode") == 0) { *pfn = (void*)&p1_add_kern; return 0; }
    if (strcmp(sym, "cuGraphAddChildGraphNode") == 0) { *pfn = (void*)&p1_add_child; return 0; }
    if (strcmp(sym, "cuGraphInstantiate") == 0) {
        *pfn = (ver >= 12000) ? (void*)&p1_inst_fl : (void*)&p1_inst_v1; return 0;
    }
    if (strcmp(sym, "cuGraphLaunch") == 0) { *pfn = (void*)&p1_glaunch; return 0; }
    return 500;
}
int cuGetProcAddress_v2(const char* sym, void** pfn, int ver, uint64_t flags, int* st) {
    if (strcmp(sym, "cuMissingNullOk") == 0) { *pfn = NULL; if (st) *st = 99; return 0; }
    return cuGetProcAddress(sym, pfn, ver, flags);
}
""",
        shared=True,
        flags=["-Wl,-Bsymbolic"],
    )
    drv2_so = _build_c(
        tmp_path,
        "drv2",
        r"""
static int s_drv2_launches = 0;
int drv2_launches(void) { return s_drv2_launches; }
int cuLaunchKernel(void* f, unsigned g1, unsigned g2, unsigned g3,
    unsigned b1, unsigned b2, unsigned b3, unsigned sm, void* s, void** p, void** x) {
    (void)f;(void)g1;(void)g2;(void)g3;(void)b1;(void)b2;(void)b3;(void)sm;(void)s;(void)p;(void)x;
    s_drv2_launches++; return 0;
}
""",
        shared=True,
        flags=["-Wl,-Bsymbolic"],
    )
    bin_exe = _build_c(
        tmp_path,
        "check_22_24",
        r"""
typedef int (*cu_launch_fn_t)(
    void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**
);
typedef struct { const char* kname; pthread_barrier_t* bar; void* out_graph; } ptds_thread_arg_t;
static int (*g_beg_ptsz_fn)(void*, int), (*g_end_ptsz_fn)(void*, void**);
static cu_launch_fn_t g_launch_ptsz_fn;

static void* ptds_worker(void* raw_arg) {
    ptds_thread_arg_t* t = (ptds_thread_arg_t*)raw_arg;
    pthread_barrier_wait(t->bar);
    assert(g_beg_ptsz_fn(NULL, 0) == 0);
    pthread_barrier_wait(t->bar);
    assert(g_launch_ptsz_fn((void*)t->kname, 1,1,1, 1,1,1, 0, NULL, NULL, NULL) == 0);
    pthread_barrier_wait(t->bar);
    assert(g_end_ptsz_fn(NULL, &t->out_graph) == 0 && t->out_graph != NULL);
    return NULL;
}

int main(int argc, char** argv) {
    (void)argc;
    cbts_test_api_t a = load_cbts_api();
    void *h1 = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL), *h2 = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    assert(h1 && h2);
    int (*cnt1)(int) = dlsym(h1, "drv1_counts"), (*cnt2)(void) = dlsym(h2, "drv2_launches");
    int (*gpa1)(const char*, void**, int, uint64_t) = dlsym(h1, "cuGetProcAddress");
    int (*gpa2)(const char*, void**, int, uint64_t, int*) = dlsym(h1, "cuGetProcAddress_v2");
    assert(gpa1 && gpa2);

    void* null_out = (void*)0x1234;
    int st_out = 0;
    assert(gpa2("cuMissingNullOk", &null_out, 12000, 0, &st_out) == 0 && null_out == NULL && st_out == 99);

    void *direct_launch = dlsym(RTLD_DEFAULT, "cuLaunchKernel"), *w_leg = NULL, *w_ptsz = NULL;
    assert(gpa2("cuLaunchKernel", &w_leg, 12000, 0, NULL) == 0);
    assert(gpa1("cuLaunchKernel", &w_ptsz, 12000, 2ULL) == 0);
    void* w_drv2 = dlsym(h2, "cuLaunchKernel");
    assert(w_leg != direct_launch && w_ptsz != direct_launch && w_leg != w_ptsz && w_drv2 != w_leg);

    cu_launch_fn_t fn_leg = w_leg, fn_drv2 = w_drv2;
    assert(fn_leg((void*)"FN:drv1_k", 1,1,1, 1,1,1, 0, NULL, NULL, NULL) == 0);
    assert(fn_drv2((void*)"FN:drv2_k", 1,1,1, 1,1,1, 0, NULL, NULL, NULL) == 0);
    assert(cnt1(0) == 1 && cnt2() == 1);

    int (*fn_ex)(const CUlaunchConfig_t*, void*, void**, void**) = dlsym(h1, "cuLaunchKernelEx");
    assert(fn_ex != NULL);
    CUlaunchConfig_t cfg = {1, 1, 1, 32, 1, 1, 0, NULL, NULL, 0};
    assert(fn_ex(&cfg, (void*)"FN:fmha_gen_drv_kern", NULL, NULL) == 0);
    assert(fn_ex(&cfg, (void*)"KN:xqa_cast_cukernel", NULL, NULL) == 0);

    char buf[8192];
    assert(a.drain(buf, sizeof(buf)) > 0);
    assert(strstr(buf, "cuda_kernel:drv1_k\n") && strstr(buf, "cuda_kernel:drv2_k\n"));
    assert(strstr(buf, "cuda_kernel:fmha_gen_drv_kern\n") && strstr(buf, "cuda_kernel:xqa_cast_cukernel\n"));

    void *beg_ptsz_raw = NULL, *end_ptsz_raw = NULL, *inst_fl_raw = NULL, *gl_raw = NULL;
    assert(gpa2("cuStreamBeginCapture", &beg_ptsz_raw, 12000, 2ULL, NULL) == 0);
    assert(gpa2("cuStreamEndCapture", &end_ptsz_raw, 12000, 2ULL, NULL) == 0);
    assert(gpa2("cuGraphInstantiate", &inst_fl_raw, 12000, 0, NULL) == 0);
    assert(gpa2("cuGraphLaunch", &gl_raw, 12000, 0, NULL) == 0);
    g_beg_ptsz_fn = beg_ptsz_raw; g_launch_ptsz_fn = w_ptsz; g_end_ptsz_fn = end_ptsz_raw;

    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, 2);
    ptds_thread_arg_t a1 = {"FN:thread1_ptds_kern", &bar, NULL}, a2 = {"FN:thread2_ptds_kern", &bar, NULL};
    pthread_t t1, t2;
    pthread_create(&t1, NULL, ptds_worker, &a1);
    pthread_create(&t2, NULL, ptds_worker, &a2);
    pthread_join(t1, NULL); pthread_join(t2, NULL);
    pthread_barrier_destroy(&bar);
    a.drain(buf, sizeof(buf));

    int (*fn_inst_fl)(void**, void*, unsigned long long) = inst_fl_raw;
    int (*fn_gl)(void*, void*) = gl_raw;
    void *ge1 = NULL, *ge2 = NULL;
    assert(fn_inst_fl(&ge1, a1.out_graph, 0) == 0 && fn_inst_fl(&ge2, a2.out_graph, 0) == 0);
    assert(fn_gl(ge1, NULL) == 0 && a.drain(buf, sizeof(buf)) > 0);
    assert(strcmp(buf, "cuda_kernel:thread1_ptds_kern\n") == 0);
    assert(fn_gl(ge2, NULL) == 0 && a.drain(buf, sizeof(buf)) > 0);
    assert(strcmp(buf, "cuda_kernel:thread2_ptds_kern\n") == 0);

    void *add_v1_raw = NULL, *add_v2_raw = NULL, *add_child_raw = NULL, *beg_v1_raw = NULL, *end_leg_raw = NULL;
    assert(gpa2("cuGraphAddKernelNode", &add_v1_raw, 11080, 0, NULL) == 0);
    assert(gpa2("cuGraphAddKernelNode", &add_v2_raw, 12000, 0, NULL) == 0);
    assert(gpa2("cuGraphAddChildGraphNode", &add_child_raw, 12000, 0, NULL) == 0);
    assert(gpa1("cuStreamBeginCapture", &beg_v1_raw, 10000, 0) == 0);
    assert(gpa2("cuStreamEndCapture", &end_leg_raw, 12000, 0, NULL) == 0);

    KParamsV2_t kp = {0};
    kp.kern = (void*)"KN:v2_kern_only_node";
    void *nd = NULL, *ge_v1 = NULL, *cap_out = NULL, *ge_merged = NULL;
    typedef int (*add_kern_fn_t)(void**, void*, const void*, size_t, const void*);
    typedef int (*add_child_fn_t)(void**, void*, const void*, size_t, void*);
    assert(((add_kern_fn_t)add_v1_raw)(&nd, (void*)0x7701, NULL, 0, &kp) == 0);
    assert(fn_inst_fl(&ge_v1, (void*)0x7701, 0) == 0 && fn_gl(ge_v1, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.loss() == 1 && a.ov() == 0);

    assert(((add_kern_fn_t)add_v2_raw)(&nd, (void*)0x7702, NULL, 0, &kp) == 0);
    assert(((int(*)(void*))beg_v1_raw)((void*)0x7777) == 0);
    assert(fn_leg((void*)"FN:stream_cap_kern", 1,1,1, 1,1,1, 0, (void*)0x7777, NULL, NULL) == 0);
    assert(((add_child_fn_t)add_child_raw)(&nd, (void*)0x7778, NULL, 0, (void*)0x7702) == 0);
    assert(((int(*)(void*, void**))end_leg_raw)((void*)0x7777, &cap_out) == 0 && cap_out == (void*)0x7778);
    a.drain(buf, sizeof(buf));

    int (*direct_inst_v1)(void**, void*, void*, char*, size_t) = dlsym(RTLD_DEFAULT, "cuGraphInstantiate");
    assert(direct_inst_v1(&ge_merged, cap_out, NULL, NULL, 0) == 0);
    assert(cnt1(1) == 1 && cnt1(3) == 1 && fn_gl(ge_merged, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strstr(buf, "cuda_kernel:v2_kern_only_node\n") && strstr(buf, "cuda_kernel:stream_cap_kern\n"));
    assert(a.loss() == 1 && a.ov() == 0);
    puts("CHECK_22_24_OK");
    return 0;
}
""",
        flags=["-lpthread"],
    )
    assert "CHECK_22_24_OK" in _run_bin(bin_exe, drv1_so, drv2_so, preload=[_shared_hook_so]).stdout

    # Foreign `cu*`-prefixed symbols (e.g. `curl_easy_init` on libcurl) must NOT trigger helper
    # probes or pollute `dlerror()`, while genuine misses report an error cleanly.
    foreign_so = _build_c(
        tmp_path,
        "mock_curl",
        "int curl_easy_init(void) { return 200; }\n",
        shared=True,
    )
    foreign_bin = _build_c(
        tmp_path,
        "check_foreign_cu_dlsym",
        r"""
int main(int argc, char** argv) {
    assert(argc >= 2);
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    assert(h != NULL);
    (void)dlerror();
    int (*fn)(void) = dlsym(h, "curl_easy_init");
    const char* err_after_ok = dlerror();
    assert(fn != NULL && fn() == 200 && err_after_ok == NULL);
    void* miss = dlsym(h, "curl_nonexistent_sym");
    const char* err_after_miss = dlerror();
    assert(miss == NULL && err_after_miss != NULL);
    dlclose(h);
    puts("FOREIGN_CU_DLSYM_OK");
    return 0;
}
""",
    )
    assert (
        "FOREIGN_CU_DLSYM_OK" in _run_bin(foreign_bin, foreign_so, preload=[_shared_hook_so]).stdout
    )

    # Recognized CUDA driver symbol on a minimal provider lacking optional helpers must NOT leave
    # internal probe errors in `dlerror()` on first or repeated `dlsym` calls!
    min_drv_so = _build_c(
        tmp_path,
        "mock_min_drv",
        "int cuLaunchKernel(void* f, unsigned gx, unsigned gy, unsigned gz, "
        "unsigned bx, unsigned by, unsigned bz, unsigned sm, void* st, void** p, void** ex) "
        "{ (void)f;(void)gx;(void)gy;(void)gz;(void)bx;(void)by;(void)bz;(void)sm;"
        "(void)st;(void)p;(void)ex; return 0; }\n",
        shared=True,
    )
    min_drv_bin = _build_c(
        tmp_path,
        "check_min_drv_dlerror",
        r"""
int main(int argc, char** argv) {
    assert(argc >= 2);
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    assert(h != NULL);
    (void)dlerror();
    void* p1 = dlsym(h, "cuLaunchKernel");
    const char* e1 = dlerror();
    assert(p1 != NULL && e1 == NULL);
    (void)dlerror();
    void* p2 = dlsym(h, "cuLaunchKernel");
    const char* e2 = dlerror();
    assert(p2 != NULL && p2 == p1 && e2 == NULL);
    void* miss = dlsym(h, "cuDefinitelyMissingSymbol");
    const char* em = dlerror();
    assert(miss == NULL && em != NULL);
    dlclose(h);
    puts("MIN_DRV_DLERROR_OK");
    return 0;
}
""",
    )
    assert (
        "MIN_DRV_DLERROR_OK" in _run_bin(min_drv_bin, min_drv_so, preload=[_shared_hook_so]).stdout
    )


def test_cuda_hook_joined_side_stream_graph_introspection_updates_and_exec_set_params(
    tmp_path: Path, _shared_hook_so: Path
) -> None:
    """Side-stream join, graph walk, ExecKernelNodeSetParams, and ExecUpdate."""
    mock_so = _build_c(
        tmp_path,
        "mock_rt_drv",
        r"""
static int s_fail_glaunch = 0, s_upd_mode = 0;
void mock_set_fail_glaunch(int v) { s_fail_glaunch = v; }
void mock_set_upd_mode(int m) { s_upd_mode = m; }
int __cudaGetKernel(void** out_k, const void* f) { *out_k = (void*)f; return 0; }
int cuKernelGetName(const char** out, void* k) { *out = (const char*)k; return 0; }
int cuFuncGetName(const char** out, void* f) { *out = (const char*)f; return 0; }
int cudaLaunchKernel(const void* f, dim3_t g, dim3_t b, void** a, size_t sm, void* s) {
    (void)f; (void)g; (void)b; (void)a; (void)sm; (void)s; return 0;
}
int cudaStreamBeginCapture(void* s, int m) { (void)s; (void)m; return 0; }
int cudaStreamEndCapture(void* s, void** pg) { (void)s; *pg = (void*)0xA100; return 0; }
int cudaEventRecord(void* e, void* s) { (void)e; (void)s; return 0; }
int cudaStreamWaitEvent(void* s, void* e, unsigned fl) { (void)s; (void)e; (void)fl; return 0; }
int cudaGraphCreate(void** pg, unsigned fl) {
    static uintptr_t s_id = 0xA200; (void)fl; *pg = (void*)(s_id++); return 0;
}
int cudaGraphClone(void** pc, void* orig) { (void)orig; *pc = (void*)0x9903; return 0; }
int cudaGraphAddHostNode(void** pn, void* g, const void* d, size_t nd, const void* p) {
    (void)g; (void)d; (void)nd; (void)p; if (pn) *pn = (void*)0xB1; return 0;
}
int cudaGraphAddKernelNode(void** pn, void* g, const void* d, size_t nd, const cudaKernelNodeParams_t* p) {
    (void)g; (void)d; (void)nd; (void)p; if (pn) *pn = (void*)0xB2; return 0;
}
int cudaGraphInstantiateWithFlags(void** pe, void* g, unsigned long long fl) {
    static uintptr_t s_eid = 0xC100; (void)g; (void)fl; *pe = (void*)(s_eid++); return 0;
}
int cudaGraphExecKernelNodeSetParams(void* ge, void* n, const cudaKernelNodeParams_t* p) {
    (void)ge; (void)n; (void)p; return 0;
}
static int s_mock_rt_ver = 11080;
void set_mock_rt_ver(int v) { s_mock_rt_ver = v; }
int cudaRuntimeGetVersion(int* v) {
    if (s_mock_rt_ver <= 0) return 1;
    if (v) *v = s_mock_rt_ver;
    return 0;
}
int cudaGraphExecUpdate(void* ge, void* g, void* en, int* ur) {
    (void)ge; (void)g; (void)en;
    if (s_upd_mode == 1) return 702;
    if (s_mock_rt_ver > 0 && s_mock_rt_ver < 12000 && ur) *ur = (s_upd_mode == 2) ? 3 : 0;
    else if (s_mock_rt_ver >= 12000 && en) ((graphExecUpdateResultInfo_t*)en)->result = (s_upd_mode == 2) ? 5 : 0;
    return 0;
}
int cudaGraphExecUpdate_v2(void* ge, void* g, graphExecUpdateResultInfo_t* ri) {
    (void)ge; (void)g;
    if (s_upd_mode == 1) return 702;
    if (ri) ri->result = (s_upd_mode == 2) ? 5 : 0;
    return 0;
}
int cudaGraphLaunch(void* ge, void* s) { (void)ge; (void)s; return s_fail_glaunch ? 709 : 0; }
int cudaGraphLaunch_ptsz(void* ge, void* s) { (void)ge; (void)s; return s_fail_glaunch ? 709 : 0; }
int cuGraphLaunch_ptsz(void* ge, void* s) { (void)ge; (void)s; return s_fail_glaunch ? 709 : 0; }
int cudaGraphGetNodes(void* g, void** nodes, size_t* num) {
    if (g == (void*)0x9901 || g == (void*)0x9903) {
        if (nodes) { nodes[0] = (void*)0x9911; nodes[1] = (void*)0x9920; }
        *num = 2; return 0;
    }
    if (g == (void*)0x9902) { if (nodes) nodes[0] = (void*)0x9912; *num = 1; return 0; }
    if (g == (void*)0xA202 || g == (void*)0xA203) { *num = 0; return 0; }
    return 1;
}
int cudaGraphNodeGetType(void* n, int* t) { *t = (n == (void*)0x9920) ? 4 : 0; return 0; }
int cudaGraphChildGraphNodeGetGraph(void* n, void** cg) { (void)n; *cg = (void*)0x9902; return 0; }
int cudaGraphKernelNodeGetParams(void* n, cudaKernelNodeParams_t* p) {
    memset(p, 0, sizeof(*p));
    p->func = (n == (void*)0x9911) ? (void*)"intro_root_kern" : (void*)"intro_nested_child_kern";
    return 0;
}
""",
        shared=True,
    )
    bin_exe = _build_c(
        tmp_path,
        "check_25_62_64",
        r"""
int main(void) {
    cbts_test_api_t a = load_cbts_api();
    void (*set_fail_gl)(int) = dlsym(RTLD_DEFAULT, "mock_set_fail_glaunch");
    void (*set_upd_mode)(int) = dlsym(RTLD_DEFAULT, "mock_set_upd_mode");
    int (*rt_ev_rec)(void*, void*) = dlsym(RTLD_DEFAULT, "cudaEventRecord");
    int (*rt_wait)(void*, void*, unsigned) = dlsym(RTLD_DEFAULT, "cudaStreamWaitEvent");
    int (*rt_gcreate)(void**, unsigned) = dlsym(RTLD_DEFAULT, "cudaGraphCreate");
    int (*rt_gclone)(void**, void*) = dlsym(RTLD_DEFAULT, "cudaGraphClone");
    int (*rt_add_host)(void**, void*, const void*, size_t, const void*) =
        dlsym(RTLD_DEFAULT, "cudaGraphAddHostNode");
    int (*rt_add_kern)(void**, void*, const void*, size_t, const cudaKernelNodeParams_t*) =
        dlsym(RTLD_DEFAULT, "cudaGraphAddKernelNode");
    int (*rt_set_kern)(void*, void*, const cudaKernelNodeParams_t*) =
        dlsym(RTLD_DEFAULT, "cudaGraphExecKernelNodeSetParams");
    int (*rt_upd_v1)(void*, void*, void*, int*) = dlsym(RTLD_DEFAULT, "cudaGraphExecUpdate");
    int (*rt_upd_v2)(void*, void*, graphExecUpdateResultInfo_t*) = dlsym(RTLD_DEFAULT, "cudaGraphExecUpdate_v2");

    dim3_t d1 = {1, 1, 1};
    char buf[8192];
    void *s_orig = (void*)0x1100, *s_side = (void*)0x1200, *s_unrel = (void*)0x1300;
    assert(a.rt_beg(s_orig, 0) == 0);
    assert(a.rt_launch("origin_kern", d1, d1, NULL, 0, s_orig) == 0);
    assert(a.rt_launch("unrelated_stream_kern", d1, d1, NULL, 0, s_unrel) == 0);
    assert(rt_ev_rec((void*)0xE10, s_orig) == 0 && rt_wait(s_side, (void*)0xE10, 0) == 0);
    assert(a.rt_launch("joined_side_kern", d1, d1, NULL, 0, s_side) == 0);
    assert(rt_ev_rec((void*)0xE11, s_side) == 0 && rt_wait(s_orig, (void*)0xE11, 0) == 0);
    void *g_cap = NULL, *ge_cap = NULL;
    assert(a.rt_end(s_orig, &g_cap) == 0);
    a.drain(buf, sizeof(buf));
    assert(a.rt_inst(&ge_cap, g_cap, 0) == 0 && a.rt_gl_ptsz(ge_cap, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strstr(buf, "cuda_kernel:origin_kern\n") && strstr(buf, "cuda_kernel:joined_side_kern\n"));
    assert(strstr(buf, "unrelated_stream_kern") == NULL && a.loss() == 1 && a.ov() == 0);

    void *g_cloned = NULL, *ge_cloned = NULL;
    assert(rt_gclone(&g_cloned, (void*)0x9901) == 0 && a.rt_inst(&ge_cloned, g_cloned, 0) == 0);
    assert(a.drv_gl_ptsz(ge_cloned, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strstr(buf, "cuda_kernel:intro_root_kern\n") && strstr(buf, "cuda_kernel:intro_nested_child_kern\n"));
    assert(a.loss() == 0 && a.ov() == 0);

    void *g_k = NULL, *ge_k = NULL;
    assert(rt_gcreate(&g_k, 0) == 0);
    cudaKernelNodeParams_t kp = {0};
    kp.func = (void*)"initial_node_kern";
    assert(rt_add_kern(NULL, g_k, NULL, 0, &kp) == 0 && a.rt_inst(&ge_k, g_k, 0) == 0);
    kp.func = (void*)"replaced_rt_kern";
    assert(rt_set_kern(ge_k, (void*)0xB2, &kp) == 0 && a.rt_gl_ptsz(ge_k, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strstr(buf, "cuda_kernel:replaced_rt_kern\n") && a.loss() == 1 && a.ov() == 0);

    void *g_host = NULL, *ge_host = NULL;
    assert(rt_gcreate(&g_host, 0) == 0);
    kp.func = (void*)"known_alongside_host_cb";
    assert(rt_add_kern(NULL, g_host, NULL, 0, &kp) == 0 && rt_add_host(NULL, g_host, NULL, 0, (const void*)0x1) == 0);
    assert(a.rt_inst(&ge_host, g_host, 0) == 0 && a.rt_gl_ptsz(ge_host, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strcmp(buf, "cuda_kernel:known_alongside_host_cb\n") == 0 && a.loss() == 1 && a.ov() == 0);

    set_fail_gl(1);
    assert(a.rt_gl_ptsz((void*)0xDEAD9999ULL, NULL) == 709 && a.loss() == 0 && a.ov() == 0);
    set_fail_gl(0);
    assert(a.rt_gl_ptsz((void*)0xDEAD9999ULL, NULL) == 0 && a.loss() == 1 && a.ov() == 0);
    assert(a.drv_gl_ptsz((void*)0xDEAD8888ULL, NULL) == 0 && a.loss() == 1 && a.ov() == 0);

    void* g_empty = NULL;
    assert(rt_gcreate(&g_empty, 0) == 0);
    int ur = 0;
    graphExecUpdateResultInfo_t ri = {0, NULL, NULL};
    void (*set_rt_ver)(int) = dlsym(RTLD_DEFAULT, "set_mock_rt_ver");
    assert(set_rt_ver != NULL);
    set_rt_ver(11080);
    set_upd_mode(1);
    assert(rt_upd_v1(ge_k, (void*)0xEEEE0001ULL, NULL, &ur) == 702);
    set_upd_mode(2);
    assert(rt_upd_v1(ge_k, (void*)0xEEEE0001ULL, NULL, &ur) == 0 && ur == 3);
    assert(rt_upd_v2(ge_k, (void*)0xEEEE0001ULL, &ri) == 0 && ri.result == 5);
    assert(a.rt_gl_ptsz(ge_k, NULL) == 0);
    a.drain(buf, sizeof(buf));
    assert(strstr(buf, "cuda_kernel:replaced_rt_kern\n") && a.loss() == 1 && a.ov() == 0);

    set_upd_mode(0);
    assert(rt_upd_v1(ge_k, g_empty, NULL, &ur) == 0 && ur == 0 && a.rt_gl_ptsz(ge_k, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.loss() == 0 && a.ov() == 0);

    assert(rt_upd_v2(ge_k, g_cap, &ri) == 0 && ri.result == 0 && a.rt_gl_ptsz(ge_k, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) > 0 && a.loss() == 1);
    assert(rt_upd_v2(ge_k, (void*)0xEEEE0002ULL, &ri) == 0 && ri.result == 0 && a.drv_gl_ptsz(ge_k, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.loss() == 1 && a.ov() == 0);

    /* Unknown runtime version (`ver == 0`): do not dereference 4th arg; replace stale kernels & report loss */
    assert(rt_upd_v2(ge_k, g_cap, &ri) == 0);
    set_rt_ver(0);
    assert(rt_upd_v1(ge_k, g_empty, (void*)0x1ULL, (int*)0x1ULL) == 0);
    assert(a.rt_gl_ptsz(ge_k, NULL) == 0);
    assert(a.drain(buf, sizeof(buf)) == 0 && a.loss() == 1 && a.ov() == 0);

    set_rt_ver(12000);
    void *ov_g = NULL, *ov_ge = NULL;
    assert(rt_gcreate(&ov_g, 0) == 0 && ov_g == (void*)0xA203);
    assert(a.ov() == 0 && a.loss() == 0);
    static char kns[1025][24];
    for (int i = 0; i < 1025; ++i) {
        snprintf(kns[i], sizeof(kns[i]), "g_ov_k_%04d", i);
        cudaKernelNodeParams_t kp_i = {0};
        kp_i.func = (void*)kns[i];
        assert(rt_add_kern(NULL, ov_g, NULL, 0, &kp_i) == 0);
    }
    assert(a.ov() == 1 && a.loss() == 0);
    assert(a.rt_inst(&ov_ge, ov_g, 0) == 0);
    a.ov();
    assert(a.loss() == 0);
    assert(a.rt_glaunch(ov_ge, NULL) == 0);
    char big_buf[65536];
    assert(a.drain(big_buf, sizeof(big_buf)) > 0 && a.loss() == 1);
    puts("CHECK_25_62_64_OK");
    return 0;
}
""",
    )
    assert "CHECK_25_62_64_OK" in _run_bin(bin_exe, preload=[_shared_hook_so, mock_so]).stdout


def test_cuda_hook_fork_locked_mutex_bypass_until_exec_and_unused_parent_load_pid(
    tmp_path: Path, _shared_hook_so: Path
) -> None:
    """Fixed load PID; forked child forwards CUDA & bypasses locked `g_mu`."""
    mock_so = _build_c(
        tmp_path,
        "mock_fork_cuda",
        r"""
static int s_calls = 0;
int mock_fork_launch_count(void) { return s_calls; }
int __cudaGetKernel(void** k, const void* f) { *k = (void*)f; return 0; }
int cuKernelGetName(const char** out, void* k) { *out = (const char*)k; return 0; }
int cudaLaunchKernel(const void* f, dim3_t g, dim3_t b, void** a, size_t sm, void* s) {
    (void)f; (void)g; (void)b; (void)a; (void)sm; (void)s; s_calls++; return 0;
}
""",
        shared=True,
    )
    exec_child_bin = _build_c(
        tmp_path,
        "exec_opted_in_child",
        r"""
int main(void) {
    cbts_test_api_t a = load_cbts_api();
    dim3_t d1 = {1, 1, 1};
    assert(a.ready() == 1 && a.rt_launch("post_exec_child_kern", d1, d1, 0, 0, 0) == 0);
    return 0;
}
""",
    )
    fork_bin = _build_c(
        tmp_path,
        "fork_lock_harness",
        r"""
#include <sys/mman.h>
#include <sys/wait.h>
static char* g_guarded_buf = NULL;
static size_t g_page_sz = 4096;
static int g_entered_pipe[2] = {-1, -1}, g_release_pipe[2] = {-1, -1};

static void segv_hold_lock_handler(int sig, siginfo_t* si, void* uctx) {
    (void)sig; (void)uctx;
    if (g_guarded_buf && (char*)si->si_addr >= g_guarded_buf + g_page_sz
        && (char*)si->si_addr < g_guarded_buf + 2 * g_page_sz) {
        char tok = 'L', go = 0;
        ssize_t wr = write(g_entered_pipe[1], &tok, 1); (void)wr;
        while (read(g_release_pipe[0], &go, 1) != 1) {}
        mprotect(g_guarded_buf + g_page_sz, g_page_sz, PROT_READ | PROT_WRITE);
        return;
    }
    _exit(99);
}
static void* holder_thread(void* arg) {
    size_t (*drain)(char*, size_t) = arg;
    assert(drain(g_guarded_buf, 2 * g_page_sz) > g_page_sz);
    return NULL;
}
int main(int argc, char** argv) {
    (void)argc;
    const char *mode = argv[1], *exec_bin = argv[2];
    if (strcmp(mode, "unused_parent") == 0) {
        pid_t p = fork();
        assert(p >= 0);
        if (p == 0) {
            cbts_test_api_t a = load_cbts_api();
            int (*lcnt)(void) = dlsym(RTLD_DEFAULT, "mock_fork_launch_count");
            dim3_t d1 = {1, 1, 1};
            assert(a.ready() == 0 && a.rt_launch("pre_exec_bypassed_kern", d1, d1, NULL, 0, NULL) == 0);
            assert(lcnt() == 1);
            char dirty[32] = "KEEP_ME";
            assert(a.drain(dirty, sizeof(dirty)) == 0 && strcmp(dirty, "KEEP_ME") == 0);
            return 0;
        }
        int st = 0;
        assert(waitpid(p, &st, 0) == p && WIFEXITED(st) && WEXITSTATUS(st) == 0);
        unsetenv("CBTS_NATIVE_SPOOL_DIR");
        puts("UNUSED_PARENT_OK");
        return 0;
    }
    g_page_sz = (size_t)sysconf(_SC_PAGESIZE);
    g_guarded_buf = mmap(NULL, 2 * g_page_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(g_guarded_buf != MAP_FAILED && mprotect(g_guarded_buf + g_page_sz, g_page_sz, PROT_READ) == 0);
    assert(pipe(g_entered_pipe) == 0 && pipe(g_release_pipe) == 0);

    struct sigaction sa = {0};
    sa.sa_sigaction = segv_hold_lock_handler;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    assert(sigaction(SIGSEGV, &sa, NULL) == 0);

    cbts_test_api_t a = load_cbts_api();
    int (*lcnt)(void) = dlsym(RTLD_DEFAULT, "mock_fork_launch_count");
    char kbuf[64];
    for (int i = 0; i < 300; ++i) {
        snprintf(kbuf, sizeof(kbuf), "parent_held_lock_kern_%04d", i);
        a.sim_launch(kbuf, NULL);
    }
    pthread_t th;
    char locked_tok = 0;
    assert(pthread_create(&th, NULL, holder_thread, (void*)a.drain) == 0);
    assert(read(g_entered_pipe[0], &locked_tok, 1) == 1 && locked_tok == 'L');

    pid_t c_drain = fork();
    assert(c_drain >= 0);
    if (c_drain == 0) {
        alarm(3);
        dim3_t d1 = {1, 1, 1};
        assert(a.rt_launch("child_forward_while_locked", d1, d1, NULL, 0, NULL) == 0 && lcnt() >= 1);
        char cbuf[128] = "SENTINEL";
        assert(a.drain(cbuf, sizeof(cbuf)) == 0 && strcmp(cbuf, "SENTINEL") == 0);
        assert(a.ov() == 0 && a.loss() == 0);
        _exit(0);
    }
    int st = 0;
    assert(waitpid(c_drain, &st, 0) == c_drain && WIFEXITED(st) && WEXITSTATUS(st) == 0);

    pid_t c_dtor = fork();
    assert(c_dtor >= 0);
    if (c_dtor == 0) { alarm(3); return 0; }
    assert(waitpid(c_dtor, &st, 0) == c_dtor && WIFEXITED(st) && WEXITSTATUS(st) == 0);

    pid_t c_exec = fork();
    assert(c_exec >= 0);
    if (c_exec == 0) {
        alarm(5);
        char* const args[] = {(char*)exec_bin, NULL};
        execv(exec_bin, args);
        _exit(127);
    }
    assert(waitpid(c_exec, &st, 0) == c_exec && WIFEXITED(st) && WEXITSTATUS(st) == 0);

    char rel = 'G', rem[65536];
    ssize_t wr = write(g_release_pipe[1], &rel, 1); (void)wr;
    assert(pthread_join(th, NULL) == 0);
    while (a.drain(rem, sizeof(rem)) > 0) {}
    unsetenv("CBTS_NATIVE_SPOOL_DIR");
    puts("LOCKED_FORK_AND_EXEC_OK");
    return 0;
}
""",
        flags=["-lpthread"],
    )

    spool_unused = tmp_path / "spool_unused"
    spool_unused.mkdir()
    r1 = _run_bin(
        fork_bin,
        "unused_parent",
        exec_child_bin,
        preload=[_shared_hook_so, mock_so],
        extra_env={
            "CBTS_NATIVE_SPOOL_DIR": str(spool_unused),
            "CBTS_STAGE": "L0_Fork",
            "CBTS_TEST_ID": "L0_Fork/test_case",
            "CBTS_NATIVE_SPOOL_ZERO_HIT": "1",
        },
    )
    assert "UNUSED_PARENT_OK" in r1.stdout and list(spool_unused.glob("*")) == []

    spool_locked = tmp_path / "spool_locked"
    spool_locked.mkdir()
    r2 = _run_bin(
        fork_bin,
        "locked_parent",
        exec_child_bin,
        preload=[_shared_hook_so, mock_so],
        extra_env={
            "CBTS_NATIVE_SPOOL_DIR": str(spool_locked),
            "CBTS_STAGE": "L0_Fork",
            "CBTS_TEST_ID": "L0_Fork/test_exec_child",
            "CBTS_NATIVE_SPOOL_ZERO_HIT": "1",
        },
    )
    assert "LOCKED_FORK_AND_EXEC_OK" in r2.stdout
    spools = list(spool_locked.glob(".cbtsnative.*.spool"))
    assert len(spools) == 1
    assert spools[0].read_text(encoding="utf-8") == (
        "STAGE\tL0_Fork\nTEST\tL0_Fork/test_exec_child\n"
        "__CBTS_DLSYM_1__\ncuda_kernel:post_exec_child_kern\n__CBTS_FINAL__\n"
    )

    # Under an active multi-test `CBTS_CONTEXT_SOCKET` (`channel.ADDRESS_ENV`) session, an unswitched
    # exec child records its exit `.spool` at stage scope (`TEST\t\n`) so shared A/B kernels never credit test A alone!
    from cbts.coverage.collection.channel import ADDRESS_ENV

    assert ADDRESS_ENV == "CBTS_CONTEXT_SOCKET"
    spool_ctx = tmp_path / "spool_ctx_unswitched"
    spool_ctx.mkdir()
    _run_bin(
        fork_bin,
        "locked_parent",
        exec_child_bin,
        preload=[_shared_hook_so, mock_so],
        extra_env={
            "CBTS_NATIVE_SPOOL_DIR": str(spool_ctx),
            "CBTS_STAGE": "L0_Fork",
            "CBTS_TEST_ID": "L0_Fork/test_a_only",
            ADDRESS_ENV: "/tmp/fake-cbts.sock",
            "CBTS_NATIVE_SPOOL_ZERO_HIT": "1",
        },
    )
    assert list(spool_ctx.glob(".cbtsnative.*.spool"))[0].read_text(encoding="utf-8") == (
        "STAGE\tL0_Fork\nTEST\t\n__CBTS_DLSYM_1__\ncuda_kernel:post_exec_child_kern\n__CBTS_FINAL__\n"
    )


def test_cuda_hook_atomic_spool_close_and_publish_failures_empty_test_id_and_opt_out(
    tmp_path: Path, _shared_hook_so: Path
) -> None:
    """Atomic spool, fclose/link failures, `(stage, '')` loss, and opt-out."""
    fault_so = _build_c(
        tmp_path,
        "spool_fault_inject",
        r"""
static FILE* g_target_fp = NULL;
FILE* fdopen(int fd, const char* mode) {
    FILE* (*real_fdopen)(int, const char*) = dlsym(RTLD_NEXT, "fdopen");
    FILE* fp = real_fdopen(fd, mode);
    const char* fmode = getenv("TEST_SPOOL_FAULT");
    if (fp && fmode && strcmp(fmode, "fclose_enospc") == 0) {
        char proc_link[64], path_buf[512];
        snprintf(proc_link, sizeof(proc_link), "/proc/self/fd/%d", fd);
        ssize_t n = readlink(proc_link, path_buf, sizeof(path_buf) - 1);
        if (n > 0) {
            path_buf[n] = '\0';
            if (strstr(path_buf, ".tmp-cbtsnative.") != NULL) g_target_fp = fp;
        }
    }
    return fp;
}
int fclose(FILE* fp) {
    int (*real_fclose)(FILE*) = dlsym(RTLD_NEXT, "fclose");
    if (fp && fp == g_target_fp) {
        g_target_fp = NULL; (void)real_fclose(fp); errno = ENOSPC; return EOF;
    }
    return real_fclose(fp);
}
int link(const char* oldpath, const char* newpath) {
    int (*real_link)(const char*, const char*) = dlsym(RTLD_NEXT, "link");
    const char* fmode = getenv("TEST_SPOOL_FAULT");
    if (fmode && oldpath && strstr(oldpath, ".tmp-cbtsnative.") != NULL) {
        if (strcmp(fmode, "link_eacces") == 0) { errno = EACCES; return -1; }
        if (strcmp(fmode, "link_eexist_all") == 0) { errno = EEXIST; return -1; }
    }
    return real_link(oldpath, newpath);
}
""",
        shared=True,
        flags=["-ldl"],
    )
    child_bin = _build_c(
        tmp_path,
        "spool_child",
        r"""
#include <sys/resource.h>
int main(int argc, char** argv) {
    const char* action = (argc > 1) ? argv[1] : "two_kernels";
    int exit_rc = (argc > 2) ? atoi(argv[2]) : 0;
    cbts_test_api_t a = load_cbts_api();
    if (strcmp(action, "rlimit_partial") == 0) {
        a.sim_launch("partial_kernel_alpha_0000000000000001", NULL);
        a.sim_launch("partial_kernel_beta_0000000000000002", NULL);
        signal(SIGXFSZ, SIG_IGN);
        struct rlimit rl = {48, 48};
        setrlimit(RLIMIT_FSIZE, &rl);
    } else if (strcmp(action, "two_kernels") == 0) {
        a.sim_launch("spool_kern_one", NULL);
        a.sim_launch("spool_kern_two", NULL);
    } else if (strcmp(action, "loss_only") == 0) {
        a.sim_glaunch((void*)0xBADF00DULL);
    } else if (strcmp(action, "disabled_proc") == 0) {
        a.sim_launch("before_disable_kern", NULL);
        a.disable_fn();
        a.sim_launch("after_disable_kern", NULL);
    }
    errno = ENOENT;
    return exit_rc;
}
""",
    )

    def _run_spool(
        action: str,
        rc_arg: str = "0",
        *,
        spool_dir: str | Path | None = None,
        stage: str = "L0_Spool",
        test_id: str = "L0_Spool/case",
        fault: str | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        env = {"CBTS_STAGE": stage, "CBTS_TEST_ID": test_id}
        if spool_dir is not None:
            env["CBTS_NATIVE_SPOOL_DIR"] = str(spool_dir)
        if fault:
            env["TEST_SPOOL_FAULT"] = fault
        libs = [fault_so, _shared_hook_so] if fault else [_shared_hook_so]
        return _run_bin(child_bin, action, rc_arg, preload=libs, extra_env=env, check=check)

    warn_tag = "[cbts_cuda_hook] warning: failed to publish native spool"

    d_part = tmp_path / "d_part"
    d_part.mkdir()
    r_part = _run_spool("rlimit_partial", spool_dir=d_part, test_id="L0_Spool/test_partial")
    assert r_part.returncode == 0
    assert list(d_part.glob(".cbtsnative.*")) == [] and list(d_part.glob(".tmp-*")) == []
    part_tickets = list(d_part.glob(".cbtsroster.*.pending"))
    assert (
        len(part_tickets) == 1
        and "INIT_TEST\tL0_Spool/test_partial\n" in part_tickets[0].read_text()
    )
    assert r_part.stderr.count(warn_tag) == 1

    d_fcl = tmp_path / "d_fclose"
    d_fcl.mkdir()
    r_fcl = _run_spool(
        "two_kernels", spool_dir=d_fcl, test_id="L0_Spool/test_fclose", fault="fclose_enospc"
    )
    assert r_fcl.returncode == 0
    assert (
        list(d_fcl.glob(".cbtsnative.*")) == []
        and len(list(d_fcl.glob(".cbtsroster.*.pending"))) == 1
    )
    assert "errno=28" in r_fcl.stderr or "No space left" in r_fcl.stderr

    d_pub = tmp_path / "d_pub"
    d_pub.mkdir()
    sibling = d_pub / ".cbtsnative.L0_Spool.1.0123456789abcdef.spool"
    sibling.write_text("STAGE\tL0_Spool\nTEST\tsibling\ncuda_kernel:keep_me\n", encoding="utf-8")
    for fault_kind in ("link_eacces", "link_eexist_all"):
        r_pub = _run_spool(
            "two_kernels",
            "19",
            spool_dir=d_pub,
            test_id="L0_Spool/test_pub_fail",
            fault=fault_kind,
        )
        assert r_pub.returncode == 19 and list(d_pub.glob(".cbtsnative.*")) == [sibling]
        assert sibling.read_text(encoding="utf-8").endswith("cuda_kernel:keep_me\n")
        assert r_pub.stderr.count(warn_tag) == 1

    r_long = _run_spool("two_kernels", spool_dir="/" + ("a" * 4090), test_id="L0_Spool/test_long")
    assert r_long.returncode == 0 and r_long.stderr.count(warn_tag) == 1

    # Long (> 2.5 KB) parameterized node IDs are preserved intact in both `.spool` and `.pending`,
    # while oversized (>= 16 KB) node IDs fall back to stage-wide (`INIT_TEST\t\n` / `__CBTS_LOSS__`)!
    long_3k_id = "L0_Spool/tests/test_m.py::test_param[" + ("x" * 3000) + "]"
    d_3k_ok, d_3k_pend = tmp_path / "d_3k_ok", tmp_path / "d_3k_pend"
    d_3k_ok.mkdir()
    d_3k_pend.mkdir()
    _run_spool("two_kernels", spool_dir=d_3k_ok, test_id=long_3k_id, check=True)
    sp_3k = list(d_3k_ok.glob(".cbtsnative.*.spool"))
    assert len(sp_3k) == 1 and f"TEST\t{long_3k_id}\n" in sp_3k[0].read_text(encoding="utf-8")
    _run_spool("two_kernels", spool_dir=d_3k_pend, test_id=long_3k_id, fault="fclose_enospc")
    pend_3k = list(d_3k_pend.glob(".cbtsroster.*.pending"))
    assert len(pend_3k) == 1 and f"INIT_TEST\t{long_3k_id}\n" in pend_3k[0].read_text(
        encoding="utf-8"
    )

    huge_20k_id = "L0_Spool/tests/test_m.py::test_huge[" + ("z" * 20000) + "]"
    d_20k_sp, d_20k_pend = tmp_path / "d_20k_sp", tmp_path / "d_20k_pend"
    d_20k_sp.mkdir()
    d_20k_pend.mkdir()
    _run_spool("two_kernels", spool_dir=d_20k_sp, test_id=huge_20k_id, check=True)
    sp_20k = list(d_20k_sp.glob(".cbtsnative.*.spool"))[0].read_text(encoding="utf-8")
    assert "TEST\t\n" in sp_20k and "__CBTS_LOSS__\n" in sp_20k
    _run_spool("two_kernels", spool_dir=d_20k_pend, test_id=huge_20k_id, fault="fclose_enospc")
    pend_20k = list(d_20k_pend.glob(".cbtsroster.*.pending"))[0].read_text(encoding="utf-8")
    assert "INIT_TEST\t\n" in pend_20k

    d_opt = tmp_path / "d_opt"
    d_opt.mkdir()
    _run_spool("disabled_proc", spool_dir=d_opt, test_id="L0_Spool/test_disabled", check=True)
    _run_spool("two_kernels", spool_dir=None, test_id="L0_Spool/test_no_spool_dir", check=True)
    assert list(d_opt.iterdir()) == []

    d_loss = tmp_path / "d_loss"
    d_loss.mkdir()
    write_leaf_database(
        str(d_loss / ".cbtscov.leaf.sqlite"),
        stage="DGX_H100-PyTorch-1",
        process_uid="h100/leaf",
        touches={"tests/test_ok.py::test_sibling": {("tensorrt_llm/mod.py", "fn")}},
        outcomes={"tests/test_ok.py::test_sibling": "passed"},
    )
    _run_spool("loss_only", spool_dir=d_loss, stage="DGX_H100-PyTorch-1", test_id="", check=True)
    spools = list(d_loss.glob(".cbtsnative.*.spool"))
    assert len(spools) == 1 and list(d_loss.glob(".cbtsroster.*.pending")) == []
    assert re.match(r"^\.cbtsnative\.DGX_H100-PyTorch-1\.\d+\.[0-9a-f]{16}\.spool$", spools[0].name)
    assert (
        spools[0].read_text(encoding="utf-8")
        == "STAGE\tDGX_H100-PyTorch-1\nTEST\t\n__CBTS_DLSYM_1__\n__CBTS_LOSS__\n__CBTS_FINAL__\n"
    )

    merged_db = tmp_path / "merged_loss.sqlite"
    rep = CliRunner().invoke(
        pystart_report_main,
        ["--glob", str(d_loss / ".cbtscov.*.sqlite"), "--out-sqlite", str(merged_db)],
    )
    assert rep.exit_code == 0, rep.output
    with sqlite3.connect(merged_db) as con:
        taint_rows = con.execute(
            "SELECT stage.name, case_stage.test, taint.reason FROM taint "
            "JOIN case_stage ON case_stage.id = taint.case_stage_id "
            "JOIN stage ON stage.id = case_stage.stage_id"
        ).fetchall()
    assert ("DGX_H100-PyTorch-1", "", "native_cuda_graph_loss") in taint_rows
    assert not any(r[2] == "native_cuda_hook_overflow" for r in taint_rows)


def test_cuda_hook_cow_compact_bss_child_graph_set_and_local_dlsym(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify .bss < 40 MB (COW symbol pool), non-preloaded has_dlsym == 0, and ChildGraphNodeSetParams."""
    from cbts.coverage.collection.native_runtime import build_cuda_preload_hook
    from cbts.coverage.collection.toolchain_probe import parse_elf_layout

    so_p = tmp_path / "libcbts_cuda_hook.so"
    assert build_cuda_preload_hook(so_p) == so_p
    so_mv = memoryview(so_p.read_bytes())
    elf_ly = parse_elf_layout(so_mv[:64], len(so_mv), lambda o, n: so_mv[o : o + n])
    assert elf_ly is not None
    bss_bytes = sum(
        sh_sz for _nm, sh_type, _fl, _off, sh_sz, _lk, _inf, _es in elf_ly[3] if sh_type == 8
    )
    assert 0 < bss_bytes < 40_000_000

    # Simulate an instrumented Post-Merge `CPU-Generic` pytest process that preloaded `libcbts_cuda_hook.so`:
    # running the `RTLD_LOCAL` check inside a sanitized `-I` child interpreter avoids mutual GPA recursion!
    monkeypatch.setenv("LD_PRELOAD", str(so_p))
    check_py = (
        "import ctypes, sys\n"
        "lib = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_LOCAL)\n"
        "assert lib.cbts_cuda_has_dlsym_interposer() == 0\n"
        "for s in (\n"
        "    'cudaGraphExecChildGraphNodeSetParams', 'cuGraphExecChildGraphNodeSetParams',\n"
        "    'cudaGraphLaunch_ptsz', 'cuGraphLaunch_ptsz', 'cudaLaunchKernel_ptsz',\n"
        "    'cuLaunchKernel_ptsz', 'cuLaunchKernelEx_ptsz', 'cudaLaunchKernelExC_ptsz',\n"
        "):\n"
        "    assert hasattr(lib, s), s\n"
    )
    subprocess.run(
        [sys.executable, "-I", "-c", check_py, str(so_p)],
        env=_hook_clean_env(),
        check=True,
        timeout=60,
    )
