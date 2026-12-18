"""Where the vendored atrium is, for the tests that start their own Python processes or read its source: such a process
runs it as `atrium` with LAUNCHER_PATH on its path, as the directory service and the host daemons run (no tensorrt_llm
import: no torch, no MPI, no TensorRT-LLM banner on stdout)."""
import os

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental import atrium as _atrium

PKG_DIR = os.path.dirname(os.path.abspath(_atrium.__file__))
LAUNCHER_PATH = os.path.dirname(PKG_DIR)
