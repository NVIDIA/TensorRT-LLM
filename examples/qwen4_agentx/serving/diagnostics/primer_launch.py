# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded launch witness. Import only in an isolated, unscored shape-primer worker."""

import base64
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

MODULE = "tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_sparse_gqa_nvfp4"
KSHA = "cb8541530d0e5d7692fe538d31d86415e42b4dbd0d14a31c3c8a25e746d5c5e5"
MSHA = "2155a697b7a85f50791cdd1ebae94ae2856013799cf0856ddd8e856041849e60"
NAME = "_nvfp4_sparse_gqa_splitk_kernel"
BIN = NAME + ".cubin"
PTR = (
    "q k_cache v_cache k_scale_cache v_scale_cache kv_scale_quant_orig block_table "
    "selected_tokens request_indices partial_output partial_lse output"
).split()
CONST = "GROUP_SIZE NUM_QUERY_HEADS TOKENS_PER_BLOCK TOPK NUM_SPLITS NUM_TILES BLOCK_M BLOCK_N HEAD_DIM USE_PDL".split()
OPTS = ["num_warps", "num_stages", "launch_pdl"]
U = 1024**2
ARMS = {
    "r111": 111,
    "r112": 112,
    "r63": 63,
    "r64": 64,
    "r24": 24,
    "r16": 16,
    "r15": 15,
    "r32": 32,
    "r144": 144,
    "r151": 151,
    "r8": 8,
    "r4": 4,
    "r1": 1,
    "r2": 2,
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def read_small(p, limit):
    need(
        p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= limit,
        "invalid evidence file",
    )
    with p.open("rb") as f:
        data = f.read(limit + 1)
    need(len(data) <= limit, "file grew past limit")
    return data


def tensor_meta(a):
    # data_ptr() is used only for its alignment residue. Never read device memory or synchronize.
    return dict(
        shape=list(map(int, a.shape)),
        stride=list(map(int, a.stride())),
        dtype=str(a.dtype),
        storage_offset=int(a.storage_offset()),
        ptr_mod16=int(a.data_ptr()) % 16,
    )


def primitive(v):
    if type(v) in (int, bool, str) or v is None:
        return v
    if type(v) is float and math.isfinite(v):
        return v
    if type(v) in (tuple, list):
        return [primitive(x) for x in v]
    raise ValueError("unsupported specialization value; no evidence")


def named_paths(mapping, names):
    out = {}
    for path, value in mapping.items():
        need(
            type(path) is tuple
            and len(path) == 1
            and type(path[0]) is int
            and 0 <= path[0] < len(names),
            "unexpected AST path",
        )
        out[names[path[0]]] = primitive(value)
    return out


def snapshot(cache):
    files = {}
    for count, group in enumerate(cache.iterdir(), 1):
        need(count <= 512 and not group.is_symlink(), "cache is not a bounded local directory")
        if not group.is_dir():
            continue
        f = group / BIN
        if f.exists():
            need(
                re.fullmatch("[A-Z2-7]{52}", group.name) and f.is_file() and not f.is_symlink(),
                "invalid local cubin",
            )
            st = f.stat()
            files[f"{group.name}/{BIN}"] = [st.st_size, st.st_mtime_ns]
    return files


def compiled_witness(comp, cache):
    hx = comp.hash
    need(
        isinstance(hx, str) and re.fullmatch("[0-9a-f]{64}", hx), "missing full CompiledKernel.hash"
    )
    group = base64.b32encode(bytes.fromhex(hx)).decode("ascii").rstrip("=")
    folder = cache / group
    need(
        folder.parent == cache and folder.is_dir() and not folder.is_symlink(),
        "foreign cache group",
    )
    meta = NAME + ".json"
    p = folder / BIN
    mapping = comp.metadata_group
    for filename in (BIN, meta):
        f = folder / filename
        need(
            mapping.get(filename) == str(f) and f.resolve(strict=True) == f and f.is_file(),
            "compiled object does not point into this cache",
        )
    children = json.loads(read_small(folder / ("__grp__" + meta), 64 * 1024))["child_paths"]
    need(children == mapping and len(children) <= 32, "group manifest disagreement")
    for n, path in children.items():
        need(
            Path(n).name == n
            and path == str(folder / n)
            and Path(path).resolve(strict=True) == Path(path)
            and Path(path).is_file(),
            "nonlocal child",
        )
    md = json.loads(read_small(folder / meta, U))
    target = md["target"]
    need(
        comp.name == md["name"] == NAME and md["hash"] == hx and md["triton_version"] == "3.8.0",
        "metadata identity mismatch",
    )
    need(
        (target.get("backend"), target.get("arch"), target.get("warp_size")) == ("cuda", 103, 32),
        "not the GB300 backend",
    )
    binary = read_small(p, 16 * U)
    need(binary == comp.kernel, "cubin bytes disagree with returned object")
    need(
        len(binary) >= 64
        and binary[:7] == b"\x7fELF\x02\x01\x01"
        and int.from_bytes(binary[18:20], "little") == 190,
        "not a CUDA ELF cubin",
    )
    return dict(
        group_key=group + "/" + BIN,
        compiled_hash=hx,
        cubin_sha256=digest(binary),
        mtime_ns=p.stat().st_mtime_ns,
        triton_version=md["triton_version"],
        target=target,
        compiled_options={k: md[k] for k in OPTS},
        meta_sha256=digest(read_small(folder / meta, U)),
    )


def source_site():
    # Frozen call chain, not an iteration-time join. Never retain frames or serialize arbitrary locals.
    fr = sys._getframe(1)
    wrapper = None
    try:
        for _ in range(32):
            if fr is None:
                break
            fn = fr.f_code.co_name
            mod = fr.f_globals.get("__name__")
            if fn == "_sparse_gqa_nvfp4" and mod == MODULE:
                v = fr.f_locals
                wrapper = dict(
                    has_positions=v["query_positions"] is not None,
                    compress_ratio=v["compress_ratio"],
                )
            if fn in ("_attention_core", "mtp_forward") and str(mod).endswith(
                ".qwen3_8_flash_next_fp8__sm_10x__default.modeling"
            ):
                v = fr.f_locals
                need(
                    wrapper and wrapper["has_positions"] and v.get("context_rows") is True,
                    "not a captured context slice",
                )
                for k in ("lo", "hi", "num_ctx"):
                    need(type(v.get(k)) is int, "missing slice metadata")
                layer = v.get("i") if fn == "_attention_core" else v.get("layer_idx")
                need(type(layer) is int, "missing layer id")
                return dict(
                    role="trunk" if fn == "_attention_core" else "draft",
                    caller=fn,
                    line=fr.f_lineno,
                    layer=layer,
                    lo=v["lo"],
                    hi=v["hi"],
                    ctx_total=v["num_ctx"],
                    **wrapper,
                )
            fr = fr.f_back
        raise ValueError("unrecognized frozen caller; do not infer a role")
    finally:
        del fr


class Proxy:
    """Only intercept this module global's subscript call, not the JIT function or compiler."""

    def __init__(self, kernel, sig, cache, stream, arm, before, role_probe=source_site):
        self.kernel, self.sig, self.cache, self.stream = kernel, sig, cache, stream
        self.arm, self.before, self.site = arm, before, role_probe
        self.count = 0
        self.bytes = 0
        self.start = time.monotonic()
        self.passed = set()
        self.group_refs = {}

    def emit(self, event):
        data = json.dumps(event, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
        self.bytes += len(data.encode())
        need(self.bytes <= 4 * U, "record limit; discard diagnostic")
        self.stream.write(data)
        self.stream.flush()

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*args, **kw):
            self.count += 1
            need(
                self.count <= 256 and time.monotonic() - self.start <= 150,
                "call/time limit; discard diagnostic",
            )
            need(
                type(grid) is tuple and len(grid) == 3 and set(kw) == set(CONST + OPTS),
                "unknown launch ABI",
            )
            bound = self.sig.bind(*args, **{k: kw[k] for k in CONST}).arguments
            names = list(bound)
            need(
                len(names) == 43 and names[:12] == PTR and names[-10:] == CONST,
                "not frozen split-K ABI",
            )
            tensors = {k: tensor_meta(bound[k]) for k in PTR}
            nums = {k: primitive(bound[k]) for k in names[12:-10]}
            constexpr = {k: primitive(kw[k]) for k in CONST}
            opts = {k: primitive(kw[k]) for k in OPTS}
            site = self.site()
            rows = nums["num_rows"]
            want = (rows, tensors["k_cache"]["shape"][1], kw["NUM_SPLITS"])
            need(
                grid == want and rows == site["hi"] - site["lo"] == tensors["q"]["shape"][0],
                "grid/caller/operand mismatch",
            )
            start = time.time_ns()
            comp = launch(*args, **kw)
            returned = time.time_ns()  # exactly once, unaltered
            need(
                comp is not None and comp.src.fn is self.kernel,
                "no synchronous compiled object for this launch",
            )
            if comp.hash not in self.group_refs:
                self.group_refs[comp.hash] = compiled_witness(comp, self.cache)
            w = self.group_refs[comp.hash]
            self.passed.add((rows, w["group_key"]))
            need(w["compiled_options"] == opts, "returned options differ")
            need(set(comp.src.signature) == set(names), "AST signature incomplete")
            astc = named_paths(comp.src.constants, names)
            need(all(astc.get(k) == v for k, v in constexpr.items()), "constexpr mismatch")
            self.emit(
                dict(
                    kind="launch",
                    ordinal=self.count,
                    arm=self.arm,
                    site=site,
                    start_ns=start,
                    return_ns=returned,
                    grid=grid,
                    tensors=tensors,
                    scalars=nums,
                    constexpr=constexpr,
                    launch_options=opts,
                    signature=comp.src.signature,
                    ast_constants=astc,
                    attrs=named_paths(comp.src.attrs, names),
                    present_at_arm_start=w["group_key"] in self.before,
                    **w,
                )
            )
            return comp

        return run


@contextmanager
def attach(module, cache, output, arm, candidate_rows):
    """Install after server warm-up/idling, before one isolated request; remove even on failure.

    No automatic server launch. Any exception or missing footer invalidates this diagnostic.
    """
    import triton

    need(
        os.environ.get("SPLITK_UNSCORED_ONLY") == "1"
        and arm in ARMS
        and candidate_rows == ARMS[arm],
        "unscored named arm required",
    )
    need(
        triton.__version__ == "3.8.0"
        and module.__name__ == MODULE
        and digest(read_small(Path(module.__file__), U)) == KSHA,
        "frozen kernel/version mismatch",
    )
    model = MODULE.split(".ops.attention.")[0] + ".qwen3_8_flash_next_fp8__sm_10x__default.modeling"
    need(
        model in sys.modules
        and digest(read_small(Path(sys.modules[model].__file__), 2 * U)) == MSHA,
        "active modeling source mismatch",
    )
    cache = Path(cache)
    output = Path(output)
    need(
        cache.is_absolute() and cache == cache.resolve(strict=True) and cache.is_dir(),
        "cache path invalid",
    )
    need(
        str(cache) == os.environ.get("TRITON_CACHE_DIR")
        and output.is_absolute()
        and cache not in output.parents,
        "wrong cache or sink",
    )
    kernel = getattr(module, NAME)
    sig = inspect.signature(kernel.fn)
    key = kernel.cache_key
    before = snapshot(cache)
    fd = os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
        cache_stat = cache.stat()
        proxy = Proxy(kernel, sig, cache, stream, arm, before)
        proxy.emit(
            dict(
                kind="begin",
                arm=arm,
                pid=os.getpid(),
                cache_id=[cache_stat.st_dev, cache_stat.st_ino],
                target_rows=candidate_rows,
                kernel_sha256=KSHA,
                model_sha256=MSHA,
                jit_fn_key=key,
                baseline=before,
            )
        )
        setattr(module, NAME, proxy)
        try:
            yield
        finally:
            setattr(module, NAME, kernel)
        need(
            key == kernel.cache_key and time.monotonic() - proxy.start <= 150,
            "unstable identity or timeout",
        )
        after = snapshot(cache)
        need(before.keys() <= after.keys(), "cache entries disappeared")
        matched = sorted(k for r, k in proxy.passed if r == candidate_rows)
        need(matched, "candidate rows never reached split-K")
        added = sorted(after.keys() - before.keys())
        need(set(added) <= {k for _, k in proxy.passed}, "unwitnessed cache writer")
        need(
            not any(before[k] != after[k] for k in before),
            "pre-existing file changed; ambiguous evidence",
        )
        proxy.emit(
            dict(
                kind="end",
                arm=arm,
                launches=proxy.count,
                observed_at_target_rows=matched,
                added_keys=added,
                after=after,
                complete=True,
                score=None,
            )
        )
