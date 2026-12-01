import importlib.util
import sys
import types
from pathlib import Path

try:
    import tensorrt_llm.scaffolding.trace_replay.execution_trace  # noqa: F401
except Exception:
    if "tensorrt_llm" not in sys.modules:
        sys.modules["tensorrt_llm"] = types.ModuleType("tensorrt_llm")
        sys.modules["tensorrt_llm.scaffolding"] = types.ModuleType("tensorrt_llm.scaffolding")
        sys.modules["tensorrt_llm.scaffolding.trace_replay"] = types.ModuleType(
            "tensorrt_llm.scaffolding.trace_replay"
        )
    et_mod = types.ModuleType("tensorrt_llm.scaffolding.trace_replay.execution_trace")
    et_mod.ExecutionTrace = object
    et_mod.TraceEvent = object
    sys.modules["tensorrt_llm.scaffolding.trace_replay.execution_trace"] = et_mod

_METRICS_PATH = (
    Path(__file__).resolve().parents[3]
    / "examples"
    / "scaffolding"
    / "trace_replay"
    / "metrics.py"
)
_SPEC = importlib.util.spec_from_file_location("trace_replay_metrics", _METRICS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_METRICS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_METRICS)

compute_steady_state_pareto = _METRICS.compute_steady_state_pareto
compute_steady_state_window = _METRICS.compute_steady_state_window


def test_steady_state_window_out_of_order_completion_excludes_drain():
    starts = [0.0, 0.0, 1.0, 2.0, 3.0]
    ends = [1.0, 2.0, 3.0, 10.0, 4.0]
    win = compute_steady_state_window(
        session_start_offset_s=starts,
        session_end_offset_s=ends,
        excl_count=2,
    )
    assert win == {
        "valid": True,
        "start_offset_s": 0.0,
        "end_offset_s": 4.0,
        "duration_s": 4.0,
        "excl_count": 2,
    }

    pareto = compute_steady_state_pareto(
        window=win,
        session_end_offset_s=ends,
        session_duration_mean_s=3.4,
        replay_detail=[],
        tensor_parallel_size=1,
    )
    assert pareto["valid"] is True
    assert pareto["window_duration_s"] == 4.0
    assert pareto["jobs_completed_in_window"] == 4
    assert pareto["job_y_jobs_per_h_per_gpu"] == 3600.0


def test_steady_state_window_fifo_completion_unchanged():
    starts = [0.0, 0.0, 1.0, 2.0, 3.0]
    ends = [1.0, 2.0, 3.0, 4.0, 5.0]
    win = compute_steady_state_window(
        session_start_offset_s=starts,
        session_end_offset_s=ends,
        excl_count=2,
    )
    assert win["valid"] is True
    assert win["start_offset_s"] == 0.0
    assert win["end_offset_s"] == 4.0
    assert win["duration_s"] == 4.0


def test_steady_state_window_insufficient_sessions():
    win = compute_steady_state_window(
        session_start_offset_s=[0.0, 0.0, 1.0, 2.0],
        session_end_offset_s=[1.0, 2.0, 3.0, 4.0],
        excl_count=2,
    )
    assert win["valid"] is False
