"""The process's room under its memory cgroup limit (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform.cgroup) on a synthetic cgroup v2 tree: the least
``memory.max - memory.current`` over the process's cgroup and its ancestors that set a limit; none under cgroup v1
or without a limit."""
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform import cgroup as G

GiB = 1 << 30


def test_the_cgroup_headroom_is_the_least_room_under_a_limit(tmp_path):
    proc = tmp_path / "cgroup"
    root = tmp_path / "fs"
    for d, limit, cur in (("job", str(900 * GiB), 800 * GiB), ("job/step", "max", 790 * GiB),
                          ("job/step/task", str(950 * GiB), 700 * GiB)):
        (root / d).mkdir(parents=True)
        (root / d / "memory.max").write_text(limit + "\n")
        (root / d / "memory.current").write_text(f"{cur}\n")
    proc.write_text("0::/job/step/task\n")
    assert G.headroom(str(proc), str(root)) == 100 * GiB  # (the job's 900 - 800; the step sets none)
    proc.write_text("0::/\n")
    assert G.headroom(str(proc), str(root)) is None  # (the root sets no limit)
    proc.write_text("1:memory:/job\n")
    assert G.headroom(str(proc), str(root)) is None  # (cgroup v1: not read)
