# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU harness for the K3 context host-trim tests.

It loads single source files of the package under private package names, with stand-ins for
everything else, so a base tree (``git show <rev>:<path>`` files) and the working tree can be
exercised side by side without importing ``tensorrt_llm``. Kernels are replaced by recorders
that log every launch with the signature of every argument.
"""

import ast
import functools
import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[5]
MODULES = REPO / "tensorrt_llm" / "_torch" / "modules"
KDA_FILES = (
    "kimi_kda/_kda_flashinfer_prefill.py",
    "kimi_kda/kimi_kda_mixer.py",
    "mamba/recurrent_state_cache.py",
    "mla.py",
)


def export_base_tree(rev: str) -> Path:
    """Write the files of ``rev`` that the harness needs to a temporary tree and return its root."""
    root = Path(tempfile.mkdtemp(prefix="k3trim_base_"))
    for rel in KDA_FILES:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        out = subprocess.run(
            ["git", "-C", str(REPO), "show", f"{rev}:tensorrt_llm/_torch/modules/{rel}"],
            check=True,
            capture_output=True,
        ).stdout
        dst.write_bytes(out)
    return root


@functools.cache
def _exported_base_tree(rev: str) -> Path:
    return export_base_tree(rev)


def base_tree_or_skip(rev, env_name: str) -> Path:
    """The ``export_base_tree(rev)`` root, exported once per process.

    Skips the calling test when ``rev`` is unset or not in this clone.
    """
    if not rev:
        raise unittest.SkipTest(f"{env_name} (the revision before the host trims) is not set")
    try:
        return _exported_base_tree(rev)
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise unittest.SkipTest(f"base revision {rev} is not available") from None


def tensor_sig(t: torch.Tensor) -> tuple:
    """Dtype, shape, strides, storage offset and content hash of a tensor view."""
    flat = t.detach().contiguous().view(torch.uint8) if t.numel() else t.new_empty(0).view(torch.uint8)
    digest = hashlib.sha1(flat.numpy().tobytes()).hexdigest()
    return (str(t.dtype), tuple(t.shape), tuple(t.stride()), t.storage_offset(), digest)


def arg_sig(a):
    if isinstance(a, torch.Tensor):
        return tensor_sig(a)
    return repr(a)


class Recorder:
    """Launch log shared by the kernel stand-ins of one scenario."""

    def __init__(self):
        self.events = []

    def log(self, name, *args, **kwargs):
        self.events.append(
            (name, tuple(arg_sig(a) for a in args), tuple((k, arg_sig(v)) for k, v in kwargs.items()))
        )


class ResetKernelStub:
    """Stand-in of the Triton reset kernel: logs the launch and applies its semantics."""

    def __init__(self, recorder: Recorder, record: bool = True):
        self.recorder = recorder
        self.record = record

    def __getitem__(self, grid):
        def launch(
            recurrent_states,
            conv_states,
            state_indices,
            has_initial_states,
            recurrent_state_stride,
            conv_state_stride,
            num_cache_lines,
            recurrent_state_size,
            conv_state_size,
            reset_conv,
            block_size,
        ):
            if self.record:
                self.recorder.log(
                    "reset",
                    tuple(grid),
                    recurrent_states,
                    conv_states,
                    state_indices,
                    has_initial_states,
                    recurrent_state_stride,
                    conv_state_stride,
                    num_cache_lines,
                    recurrent_state_size,
                    conv_state_size,
                    reset_conv,
                    block_size,
                )
            for i in range(state_indices.shape[0]):
                row = int(state_indices[i])
                if not bool(has_initial_states[i]) and 0 <= row < num_cache_lines:
                    recurrent_states[row].zero_()

        return launch


def _fake_package(name: str, path: Path | None = None) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)] if path is not None else []
    mod.__package__ = name
    sys.modules[name] = mod
    return mod


def _load(name: str, file: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class KdaStack:
    """The KDA prefill module and its dependencies loaded from ``tree`` under ``prefix``."""

    def __init__(self, tree: Path, prefix: str, trim_env: dict[str, str] | None = None):
        self.tree = tree
        self.prefix = prefix
        self.recorder = Recorder()
        # The switches are read at import: load with exactly ``trim_env`` and none of the
        # caller's exported switches, then put the caller's environment back.
        old_env = {k: v for k, v in os.environ.items() if k.startswith(_TRIM_ENV_PREFIXES)}
        for k in old_env:
            del os.environ[k]
        os.environ.update(trim_env or {})
        try:
            self._load_modules()
        finally:
            for k in [k for k in os.environ if k.startswith(_TRIM_ENV_PREFIXES)]:
                del os.environ[k]
            os.environ.update(old_env)

    def _load_modules(self):
        p, tree = self.prefix, self.tree
        # Shared stand-ins for absolute imports.
        if "tensorrt_llm" not in sys.modules or not hasattr(sys.modules["tensorrt_llm"], "_k3trim_stub"):
            tl = types.ModuleType("tensorrt_llm")
            tl._k3trim_stub = True
            tl.__path__ = []
            sys.modules["tensorrt_llm"] = tl
            lg = types.ModuleType("tensorrt_llm.logger")

            class _Logger:
                def __getattr__(self, name):
                    return lambda *a, **k: None

            lg.logger = _Logger()
            sys.modules["tensorrt_llm.logger"] = lg
        _fake_package(p)
        _fake_package(f"{p}.modules", tree)
        kda = _fake_package(f"{p}.modules.kimi_kda", tree / "kimi_kda")
        mamba = _fake_package(f"{p}.modules.mamba", tree / "mamba")
        conv = types.ModuleType(f"{p}.modules.mamba.causal_conv1d")
        self.conv_calls = []

        def causal_conv1d_fn(x, *a, **k):
            self.recorder.log("causal_conv1d", x, *a, **k)
            return x.clone() if x.shape[0] == 3 * PROJ else x.t().contiguous()

        conv.causal_conv1d_fn = causal_conv1d_fn
        sys.modules[conv.__name__] = conv
        mamba.causal_conv1d = conv
        sched = types.ModuleType(f"{p}.modules.kimi_kda._kda_flashinfer_schedule")
        sched.FLASHINFER_PREFILL_ENV = "TLLM_KDA_FLASHINFER_PREFILL"
        sched.flashinfer_prefill_requested = lambda: True
        sys.modules[sched.__name__] = sched
        kern = types.ModuleType(f"{p}.modules.kimi_kda._kda_kernels")
        kern.get_kda_sm_version = lambda: 107
        kern.is_kda_optimized_supported = lambda: True
        sys.modules[kern.__name__] = kern
        trim_file = MODULES / "k3_ctx_host_trim.py"
        if (tree / "k3_ctx_host_trim.py").exists() or trim_file.exists():
            # The trim switches always come from the working tree (a base tree has none).
            self.host_trim = _load(f"{p}.modules.k3_ctx_host_trim", trim_file)
        self.rsc = _load(
            f"{p}.modules.mamba.recurrent_state_cache", tree / "mamba" / "recurrent_state_cache.py"
        )
        self.rsc._reset_recurrent_state_rows_kernel = ResetKernelStub(self.recorder)
        mamba.recurrent_state_cache = self.rsc
        self.prefill = _load(
            f"{p}.modules.kimi_kda._kda_flashinfer_prefill",
            tree / "kimi_kda" / "_kda_flashinfer_prefill.py",
        )
        self.has_trim = hasattr(self.prefill, "get_prefill_plan")
        kda.__dict__["_kda_flashinfer_prefill"] = self.prefill
        self._mixer_ns = None

    def set_trim(self, **flags: bool):
        """Set the ``k3_ctx_host_trim`` item switches (module constants read at call time)."""
        for k, v in flags.items():
            assert hasattr(self.host_trim, k), k
            setattr(self.host_trim, k, v)

    def mixer_glue(self):
        """``KimiKDALinearAttention._run_prefill_core_breakable`` extracted from the mixer source."""
        src = (self.tree / "kimi_kda" / "kimi_kda_mixer.py").read_text()
        fn = _extract_functions(src, ["_run_prefill_core_breakable"], "KimiKDALinearAttention")[
            "_run_prefill_core_breakable"
        ]
        ns = {
            "run_prefill_core": self.prefill.run_prefill_core,
            "AttentionMetadata": object,
            "torch": torch,
            "Tensor": torch.Tensor,
            "_host_trim": getattr(self, "host_trim", None),
            "get_prefill_plan": getattr(self.prefill, "get_prefill_plan", None),
            "Optional": __import__("typing").Optional,
        }
        exec(
            compile(
                ast.Module([fn], []),
                "<mixer-glue>",
                "exec",
                flags=__import__("__future__").annotations.compiler_flag,
            ),
            ns,
        )
        return ns["_run_prefill_core_breakable"]


# The switch k3_ctx_host_trim.py reads (the master) starts with this.
_TRIM_ENV_PREFIXES = ("TRTLLM_K3_CTX_HOST_TRIM",)


def _extract_functions(src: str, names: list[str], class_name: str | None = None) -> dict:
    """Return ``{name: FunctionDef}`` for module-level (or ``class_name``-level) functions."""
    tree = ast.parse(src)
    body = tree.body
    if class_name is not None:
        body = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name).body
    out = {}
    for node in body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            out[node.name] = node
    missing = set(names) - set(out)
    if missing:
        raise KeyError(f"functions not found: {sorted(missing)}")
    return out


def extract_functions(path: Path, names: list[str], class_name: str | None = None) -> dict:
    return _extract_functions(path.read_text(), names, class_name)


class FakeMambaMetadata:
    """The slice of ``Mamba2Metadata`` / ``KimiK3MambaMetadata`` the KDA prefill reads.

    Mirrors ``prepare``: persistent buffers are updated in place and the ``query_start_loc``
    views are created anew every time.
    """

    def __init__(self, max_batch=16, state_dtype=torch.int32):
        self.state_indices = torch.zeros(max_batch, dtype=state_dtype)
        self.has_initial_states = torch.zeros(max_batch, dtype=torch.bool)
        self.cu_seqlens = torch.zeros(max_batch + 1, dtype=torch.int32)
        self._cu_seqlens_long = torch.zeros(max_batch + 1, dtype=torch.int64)
        self.query_start_loc = None
        self.query_start_loc_long = None
        self.kda_max_seqlen = 0

    def prepare(self, lens, slots, has_init):
        n = len(lens)
        self.state_indices[:n].copy_(torch.tensor(slots, dtype=self.state_indices.dtype))
        self.has_initial_states[:n].copy_(torch.tensor(has_init, dtype=torch.bool))
        self.cu_seqlens[1 : n + 1].copy_(torch.tensor(lens).cumsum(0).to(torch.int32))
        self.query_start_loc = self.cu_seqlens[: n + 1]
        self._cu_seqlens_long[: n + 1].copy_(self.query_start_loc)
        self.query_start_loc_long = self._cu_seqlens_long[: n + 1]
        self.kda_max_seqlen = max(lens)


HEADS = 2
HEAD_DIM = 128
PROJ = HEADS * HEAD_DIM


def fake_mixer(stack: KdaStack, fuse_conv=True, f32_consts=True, fill=None):
    """A stand-in for ``KimiKDALinearAttention`` carrying what ``run_prefill_core`` reads."""
    gen = torch.Generator().manual_seed(7)
    m = types.SimpleNamespace(
        _kda_fi_fuse_conv=fuse_conv,
        _packed_conv_weight=torch.randn(3 * PROJ, 4, generator=gen),
        head_k_dim=HEAD_DIM,
        gate_lower_bound=-5.0,
        _kda_fi_mode="auto",
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        layer_idx=0,
        A_log=torch.nn.Parameter(torch.randn(HEADS, generator=gen).to(torch.bfloat16)),
        dt_bias=torch.nn.Parameter(torch.randn(PROJ, generator=gen).to(torch.bfloat16)),
        _A_log_f32=torch.randn(HEADS, generator=gen) if f32_consts else None,
        _dt_bias_f32=torch.randn(PROJ, generator=gen) if f32_consts else None,
    )
    m._sync_kda_replay_conv_window = lambda layer_cache, slots, conv_pool: stack.recorder.log(
        "sync_conv", slots, conv_pool
    )
    return m


def install_op_stubs(stack: KdaStack, light: bool = False):
    """``torch.ops.trtllm.kda_prefill_conv`` / ``kda_prefill_flashinfer`` stand-ins.

    The outputs are deterministic functions of the inputs. ``light`` skips the launch log (for
    timing).
    """
    rec = stack.recorder

    memo = {}

    def conv(conv_input, weight, conv_pool, qsl, slots, has_init, max_seqlen):
        if light:  # fixed outputs: only the host cost of the caller is of interest
            t = conv_input.shape[0]
            if t not in memo:
                z = torch.zeros(1, t, HEADS, HEAD_DIM, dtype=torch.bfloat16)
                memo[t] = (z, z, z)
            return memo[t]
        if not light:
            rec.log("kda_prefill_conv", conv_input, weight, conv_pool, qsl, slots, has_init, max_seqlen)
        t = conv_input.shape[0]
        x = conv_input[:, : 3 * PROJ].float().view(1, t, 3, HEADS, HEAD_DIM)
        return (
            x[:, :, 0].to(torch.bfloat16),
            x[:, :, 1].to(torch.bfloat16),
            x[:, :, 2].to(torch.bfloat16),
        )

    def fi(q, k, v, g, beta, pool, slots, cu, a_log, dt_bias, scale, bound, mode, max_seqlen, order, chunks):
        if light:
            return q
        if not light:
            rec.log(
                "kda_prefill_flashinfer",
                q, k, v, g, beta, pool, slots, cu, a_log, dt_bias, scale, bound, mode,
                max_seqlen, order, chunks,
            )  # fmt: skip
        return (q.float() * 0.5 + k.float() + v.float() * g.float()).to(torch.bfloat16) + beta.float().mean().to(
            torch.bfloat16
        )

    old = getattr(torch.ops, "trtllm", None)
    ns = types.SimpleNamespace(kda_prefill_conv=conv, kda_prefill_flashinfer=fi)
    setattr(torch.ops, "trtllm", ns)
    return old


def remove_op_stubs(old):
    if old is None:
        delattr(torch.ops, "trtllm")
    else:
        setattr(torch.ops, "trtllm", old)
