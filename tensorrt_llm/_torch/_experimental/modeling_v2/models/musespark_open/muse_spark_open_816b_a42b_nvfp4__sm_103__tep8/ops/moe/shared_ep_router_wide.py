# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared expert-parallel router push with a second cluster width for wide calls (default off).

``shared_ep_router``'s push runs one CTA per SM (about 118 KB of shared memory) in clusters of 8. A GB300 holds at most
15 such clusters at once, and a call needs ``ceil(rows / 16) * NEG`` of them: from 113 rows per group on (b15+ at 8
tokens per request) the clusters past the 15th wait for the first ones to finish, which doubles the push. For those
calls this class launches the same kernel compiled with clusters of 4 (one CTA per SM, about 214 KB): at most 80 CTAs
for a 160-row group, one wave, half the CTAs resident while the attention hop runs (or, ``_CLUSTER=16``, clusters of
16 at about 70 KB per CTA; ``_MAX_ROWS``: calls past it keep clusters of 8). The K tree is the same at any
cluster width (a balanced tree over the same 8-element chunks), so the logits and routing are bitwise the same.

Both kernels share every buffer and counter of the base object (gather, header, per-cluster call counters, routing): a
cluster's id is ``row block * NEG + expert group`` at either width, so the buffer parities stay in step whichever width
a call takes, and the routing kernel is the base module's. The width is chosen per call from the host rows (fixed per
captured graph).
"""

from __future__ import annotations

import ctypes
import math
import os
from typing import Optional, Tuple

import torch

from . import shared_ep_router as _ser

MK_PUSH_WIDE_ENV = "MUSESPARK_OPEN_TEP8_MK_PUSH_WIDE"
MK_PUSH_WIDE = os.environ.get(MK_PUSH_WIDE_ENV, "0").strip() == "1"
#: the second width: 4 (one CTA per SM, half the SMs) or 16 (non-portable clusters, about 70 KB per CTA)
WIDE_CLUSTER = int(os.environ.get("MUSESPARK_OPEN_TEP8_MK_PUSH_WIDE_CLUSTER", "4") or 4)
assert WIDE_CLUSTER in (4, 16), "MUSESPARK_OPEN_TEP8_MK_PUSH_WIDE_CLUSTER: 4 or 16"
#: calls of more rows per group than this keep clusters of 8 (0: no cap)
WIDE_MAX_ROWS = int(os.environ.get("MUSESPARK_OPEN_TEP8_MK_PUSH_WIDE_MAX_ROWS", "0") or 0)


class SharedEpRouterPushWide(_ser.SharedEpRouterPush):
    """``SharedEpRouterPush`` plus a clusters-of-4 push for calls the clusters-of-8 push cannot hold in one wave."""

    def __init__(self, domain_comm, group_rows: int, **kw):
        super().__init__(domain_comm, group_rows, **kw)
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        assert self.split, "shared_ep_router_wide: split routing only"
        attr = cu.CUfunction_attribute
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = self.clusters * self.cluster, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 256, 1, 1
        cfg.sharedMemBytes = self.dyn_smem
        a = cu.CUlaunchAttribute()
        a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        a.value.clusterDim.x, a.value.clusterDim.y, a.value.clusterDim.z = self.cluster, 1, 1
        cfg.attrs = [a]
        cfg.numAttrs = 1
        self.max_clusters = int(_ser._chk(cu.cuOccupancyMaxActiveClusters(self.fn_push, cfg)))
        major, minor = torch.cuda.get_device_capability(self.device)
        opts = [
            f"--gpu-architecture=sm_{major}{minor}".encode(),
            b"-std=c++17",
            b"-default-device",
            f"-DWORLD={self.group_size}".encode(),
            f"-DCL={WIDE_CLUSTER}".encode(),
            f"-DMAX_ROWS={self.max_rows}".encode(),
            f"-DHDR_SLOTS={_ser.HDR_SLOTS}".encode(),
            b"-DTIMING=0",
            b"-DROUTE=1",
            f"-DROUTE_ROW_MAX={kw.get('route_row_max', 64)}".encode(),
            *_ser.PUSH_OPTS,
        ]
        if self.idle_exit:
            opts.append(f"-DIDLE_EXIT={self.idle_exit}".encode())
        prog = _ser._chk(
            nvrtc.nvrtcCreateProgram(_ser.SRC.encode(), b"shared_ep_router_wide.cu", 0, [], [])
        )
        r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(r[0]) != 0:
            n = _ser._chk(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(
                "shared_ep_router_wide NVRTC compile failed:\n" + log.decode(errors="replace")
            )
        n = _ser._chk(nvrtc.nvrtcGetCUBINSize(prog))
        cubin = b" " * n
        _ser._chk(nvrtc.nvrtcGetCUBIN(prog, cubin))
        self.module_wide = _ser._chk(cu.cuModuleLoadData(cubin))
        self.fn_push_wide = _ser._chk(
            cu.cuModuleGetFunction(self.module_wide, b"shared_ep_router_push")
        )
        self.dyn_smem_wide = _ser.push_smem(WIDE_CLUSTER)
        if WIDE_CLUSTER > 8:
            _ser._chk(
                (
                    cu.cuFuncSetAttribute(
                        self.fn_push_wide,
                        attr.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                        1,
                    )[0],
                    None,
                )
            )
        _ser._chk(
            (
                cu.cuFuncSetAttribute(
                    self.fn_push_wide,
                    attr.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    self.dyn_smem_wide,
                )[0],
                None,
            )
        )
        # rows from which a call's clusters of 8 exceed one wave
        self.wide_min_rows = (self.max_clusters // self.neg) * _ser.BM + 1

    def wide(self, rows: int) -> bool:
        if WIDE_MAX_ROWS and int(rows) > WIDE_MAX_ROWS:
            return False
        return math.ceil(int(rows) / _ser.BM) * self.neg > self.max_clusters

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: float,
        bias: torch.Tensor,
        eps: float,
        rows: int,
        out: Optional[torch.Tensor] = None,
        sel: Optional[torch.Tensor] = None,
        wts: Optional[torch.Tensor] = None,
        pdl: bool = True,
        rows_dev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.wide(rows):
            return super().__call__(
                x,
                weight,
                scale,
                bias,
                eps,
                rows,
                out=out,
                sel=sel,
                wts=wts,
                pdl=pdl,
                rows_dev=rows_dev,
            )
        dev = x.device
        if out is None:
            out = torch.empty((self.max_rows, _ser.EXPERTS), dtype=torch.float32, device=dev)
        if sel is None:
            sel = torch.empty((self.max_rows, _ser.TOP_K), dtype=torch.int32, device=dev)
        if wts is None:
            wts = torch.empty((self.max_rows, _ser.TOP_K), dtype=torch.float32, device=dev)
        vp, ff, ii = ctypes.c_void_p, ctypes.c_float, ctypes.c_int
        vals = (
            x.data_ptr(),
            weight.data_ptr(),
            float(scale),
            out.data_ptr(),
            self.rbcnt.data_ptr(),
            self.gather,
            self.gather_mc,
            int(rows),
            self.gr,
            0,
            bias.data_ptr(),
            float(eps),
            sel.data_ptr(),
            wts.data_ptr(),
            self.g * self.group_rows,
            self.hdr_mc,
            self.g,
            self.group_rows,
            int(self.split),
            0 if rows_dev is None else rows_dev.data_ptr(),
        )
        types = (vp, vp, ff, vp, vp, vp, vp, ii, ii, vp, vp, ff, vp, vp, ii, vp, ii, ii, ii, vp)
        self._launch(
            self.fn_push_wide,
            self.clusters * WIDE_CLUSTER,
            256,
            WIDE_CLUSTER,
            self.dyn_smem_wide,
            vals,
            types,
            pdl,
        )
        if self.route_ctas:
            vals = (
                self.gather,
                self.hdr,
                self.cnt_route.data_ptr(),
                out.data_ptr(),
                bias.data_ptr(),
                float(eps),
                sel.data_ptr(),
                wts.data_ptr(),
                -1,
                self.group_rows,
            )
            types = (vp, vp, vp, vp, vp, ff, vp, vp, ii, ii)
            self._launch(self.fn_route, self.route_ctas, 256, 1, 0, vals, types, True)
        return out, sel, wts
