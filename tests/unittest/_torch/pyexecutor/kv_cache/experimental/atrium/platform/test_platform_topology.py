"""The node's NIC rails (tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform.topology) on synthetic sysfs trees: the GB300 tray's rail-named devices give
exactly the rails atrium always used, an 8-GPU node is probed by its PCI tree, a Grace tray (every GPU and NIC under a
root complex of its own) by NUMA node and NIC family, and the operator's template wins."""
import os

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.platform import topology as T


class Sysfs:
    """A fake /sys: PCI functions under root ports, NVIDIA GPUs and RDMA devices."""

    def __init__(self, root):
        self.root = str(root)

    def func(self, *chain, numa=0, vendor="0x15b3", cls="0x020000", virtual=False, device=None):
        """A PCI function at the end of ``chain`` (bus ids from the root port down, the first one's domain and bus
        naming the root complex); returns its directory."""
        d = os.path.join(self.root, "devices", "pci" + chain[0][:7], *chain)
        os.makedirs(d, exist_ok=True)
        files = (("numa_node", str(numa)), ("vendor", vendor), ("class", cls)) + ((("device", device),) if device else ())
        for name, text in files:
            with open(os.path.join(d, name), "w") as f:
                f.write(text + "\n")
        if virtual:
            os.symlink(d, os.path.join(d, "physfn"))
        link = os.path.join(self.root, "bus", "pci", "devices", chain[-1])
        os.makedirs(os.path.dirname(link), exist_ok=True)
        os.symlink(d, link)
        return d

    def gpu(self, *chain, numa=0):
        return self.func(*chain, numa=numa, vendor="0x10de", cls="0x030200")

    def nic(self, name, *chain, numa=0, state="4: ACTIVE", virtual=False, device=None, rate=None):
        d = self.func(*chain, numa=numa, virtual=virtual, device=device)
        base = os.path.join(self.root, "class", "infiniband", name)
        os.makedirs(os.path.join(base, "ports", "1"))
        for f_name, text in (("state", state), ("rate", rate)):
            if text is not None:
                with open(os.path.join(base, "ports", "1", f_name), "w") as f:
                    f.write(text + "\n")
        os.symlink(d, os.path.join(base, "device"))


def legacy(device):
    """What the movers computed before the probe (mover/nic.py, hostd/arena.py): the GB300 tray's rails."""
    return f"rdma_vf_rail{device % 4}:1", (device % 4) ^ 1


def gb300_tray(tmp_path):
    """Four GPUs, each behind its NIC's switch; each NIC a physical function and the site's RoCE virtual function
    named by rail; NUMA node 0 holds rails 0 and 1."""
    s = Sysfs(tmp_path)
    for g in range(4):
        rp = f"0000:{g:02x}:00.0"
        sw = f"0000:{0x10 + g:02x}:00.0"
        s.gpu(rp, sw, f"0000:{0x20 + g:02x}:00.0", numa=g // 2)
        s.nic(f"mlx5_{g}", rp, sw, f"0000:{0x30 + g:02x}:00.0", numa=g // 2)
        s.nic(f"rdma_vf_rail{g}", rp, sw, f"0000:{0x30 + g:02x}:00.1", numa=g // 2, virtual=True)
    return s


def test_nothing_readable_keeps_the_rails_atrium_always_used(tmp_path):
    rs = T.rails({}, sys_root=str(tmp_path / "none"))
    assert rs.source == "default"
    for g in range(16):
        assert (rs.device(rs.of_gpu(g)), rs.second_of_gpu(g)) == legacy(g)
    assert rs.on_numa(1) == [2, 3]


def test_the_gb300_tray_gives_exactly_the_rails_atrium_always_used(tmp_path):
    gb300_tray(tmp_path)
    rs = T.rails({}, sys_root=str(tmp_path))
    assert rs.source == "rail-named"
    for g in range(16):
        dev, second = legacy(g)
        assert rs.device(rs.of_gpu(g)) == dev and rs.second_of_gpu(g) == second
        assert rs.device(rs.second_of_gpu(g)) == legacy(second)[0]
    assert rs.on_numa(0) == [0, 1] and rs.on_numa(1) == [2, 3]


def hgx(tmp_path, nics_per_switch=1, state="4: ACTIVE"):
    """Eight GPUs in pairs behind four PCIe switches (two per root port and NUMA node), one NIC per GPU next to it
    (``nics_per_switch`` 1) or one per switch (0.5), and a management NIC on a root port of its own."""
    s = Sysfs(tmp_path)
    n = 0
    for sw in range(4):
        rp, up = f"0000:{0x40 * (sw // 2):02x}:00.0", f"0000:{0x41 + sw:02x}:00.0"
        for k in range(2):
            down = f"0000:{0x50 + 2 * sw + k:02x}:00.0"
            s.gpu(rp, up, down, f"0000:{0x60 + 2 * sw + k:02x}:00.0", numa=sw // 2)
            if nics_per_switch == 1 or k == 0:
                s.nic(f"mlx5_{n}", rp, up, down, f"0000:{0x70 + 2 * sw + k:02x}:00.0", numa=sw // 2,
                      state=state if n == 3 else "4: ACTIVE")
                n += 1
    s.nic("mlx5_mgmt", "0000:a0:00.0", "0000:a1:00.0", numa=0)
    return s


def test_an_eight_gpu_node_is_probed_by_its_pci_tree(tmp_path):
    hgx(tmp_path)
    rs = T.rails({}, sys_root=str(tmp_path))
    assert rs.source == "probe"
    assert [rs.device(rs.of_gpu(g)) for g in range(8)] == [f"mlx5_{g}:1" for g in range(8)]
    # the second rail: the nearest other rail on the GPU's NUMA node (its switch neighbour)
    assert [rs.second_of_gpu(g) for g in range(8)] == [1, 0, 3, 2, 5, 4, 7, 6]
    assert rs.on_numa(0) == [0, 1, 2, 3] and rs.on_numa(1) == [4, 5, 6, 7]
    assert "mlx5_mgmt:1" not in rs.devices


def test_gpus_share_a_switch_nic_and_a_down_nic_is_passed_over(tmp_path):
    hgx(tmp_path, nics_per_switch=0.5, state="1: DOWN")  # (mlx5_3, the last switch's NIC, is down)
    rs = T.rails({}, sys_root=str(tmp_path))
    devs = [rs.device(rs.of_gpu(g)) for g in range(8)]
    assert devs[:6] == ["mlx5_0:1", "mlx5_0:1", "mlx5_1:1", "mlx5_1:1", "mlx5_2:1", "mlx5_2:1"]
    assert "mlx5_3:1" not in devs  # (its GPUs use the nearest NIC that is up)


def test_physical_functions_before_virtual_ones(tmp_path):
    s = Sysfs(tmp_path)
    s.gpu("0000:01:00.0", "0000:02:00.0", "0000:03:00.0")
    s.nic("roce_vf", "0000:01:00.0", "0000:02:00.0", "0000:04:00.1", virtual=True)
    s.nic("roce_pf", "0000:01:00.0", "0000:02:00.0", "0000:04:00.0")
    rs = T.rails({}, sys_root=str(tmp_path))
    assert rs.devices == ("roce_pf:1",) and rs.second_of_gpu(0) is None


def grace_tray(tmp_path, frontend_rate="400 Gb/sec (4X NDR)"):
    """A GB300 tray as one cluster shows it: each GPU and each rail NIC (InfiniBand, 800 Gb/s) under a root
    complex of its own, GPUs 0-1 and rails 0-1 on NUMA node 0, the others on NUMA node 1; a front-end and storage NIC
    (two functions of one device, Ethernet) on a short PCI path on NUMA node 1."""
    s = Sysfs(tmp_path)
    for g, dom in enumerate(("0008", "0009", "0018", "0019")):
        s.gpu(f"{dom}:00:00.0", f"{dom}:01:00.0", f"{dom}:02:03.0", f"{dom}:04:00.0", f"{dom}:05:00.0",
              f"{dom}:06:00.0", numa=g // 2)
    for r, dom in enumerate(("0000", "0002", "0010", "0012")):
        s.nic(f"mlx5_{r}", f"{dom}:00:00.0", f"{dom}:01:00.0", f"{dom}:02:00.0", f"{dom}:03:00.0", numa=r // 2,
              device="0x1023", rate="800 Gb/sec (4X XDR)")
    for f in (0, 1):
        s.nic(f"mlx5_{4 + f}", "0016:00:00.0", f"0016:01:00.{f}", numa=1, device="0xa2dc", rate=frontend_rate)
    return s


@pytest.mark.parametrize("frontend_rate", ["400 Gb/sec (4X NDR)", "800 Gb/sec (4X XDR)"])
def test_a_grace_tray_is_probed_by_numa_node_and_nic_family(tmp_path, frontend_rate):
    """No GPU shares a root complex with a NIC, so a bridge count would pick the shortest PCI path (the front-end
    NIC). The rail family serves every GPU on its NUMA node; the front-end device only NUMA node 1, so it is never a
    rail, even at the rails' rate."""
    grace_tray(tmp_path, frontend_rate)
    rs = T.rails({}, sys_root=str(tmp_path))
    assert rs.source == "probe"
    assert rs.devices == ("mlx5_0:1", "mlx5_1:1", "mlx5_2:1", "mlx5_3:1")
    assert [rs.of_gpu(g) for g in range(4)] == [0, 1, 2, 3]
    assert [rs.second_of_gpu(g) for g in range(4)] == [1, 0, 3, 2]
    assert rs.on_numa(0) == [0, 1] and rs.on_numa(1) == [2, 3]


def test_a_port_rate_is_read_from_sysfs():
    assert T._gbps("800 Gb/sec (4X XDR)") == 800.0 and T._gbps("200 Gb/sec (2X NDR)") == 200.0
    assert T._gbps(None) == 0.0 and T._gbps("unknown") == 0.0


def test_the_operators_template_wins(tmp_path):
    hgx(tmp_path)
    rs = T.rails({T.NIC_DEVICES_ENV: "mlx5_{gpu}:1"}, sys_root=str(tmp_path))
    assert rs.source == "override" and rs.device(rs.of_gpu(6)) == "mlx5_6:1"
    rs = T.rails({T.NIC_DEVICES_ENV: "ib{gpu}:1"}, sys_root=str(tmp_path / "none"))  # (no GPU in sysfs: four rails)
    assert rs.device(rs.of_gpu(6)) == "ib2:1" and rs.second_of_gpu(6) == 3


def test_the_movers_ask_the_platform(monkeypatch, tmp_path):
    pytest.importorskip("numpy")
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.hostd import arena as A
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.mover import nic as N

    hgx(tmp_path)
    probed = T.rails({}, sys_root=str(tmp_path))
    monkeypatch.setattr(T, "rails", lambda environ=None, sys_root="/sys": probed)
    assert N.rail_devices(5) == "mlx5_5:1" and N.second_rail(5) == 4 and N.rail_device(4) == "mlx5_4:1"
    assert A.numa_rails(1) == [4, 5, 6, 7]


def _gid_port(root, name, link, gids):
    p = root / name / "ports" / "1"
    (p / "gids").mkdir(parents=True)
    (p / "gid_attrs" / "types").mkdir(parents=True)
    (p / "link_layer").write_text(link + "\n")
    for i, (g, t) in enumerate(gids):
        (p / "gids" / str(i)).write_text(g + "\n")
        (p / "gid_attrs" / "types" / str(i)).write_text(t + "\n")


def test_the_gid_index_is_read_from_the_port(tmp_path):
    """InfiniBand leaves the GID to UCX. On RoCE the RoCE v2 GID with the most routable address wins: IPv4, then a
    global IPv6 address, then link-local. A rail VF with only IPv6 GIDs takes its global RoCE v2 GID (3), never the
    link-local one (1)."""
    ll, g6 = "fe80:0000:0000:0000:00d6:abff:feb5:6f26", "fdcd:8200:6171:50f1:00d6:abff:feb5:6f26"
    v4 = "0000:0000:0000:0000:0000:ffff:0a03:0a34"
    _gid_port(tmp_path, "rail_v6", "Ethernet", [(ll, "IB/RoCE v1"), (ll, "RoCE v2"), (g6, "IB/RoCE v1"), (g6, "RoCE v2")])
    _gid_port(tmp_path, "rail_v4", "Ethernet", [(ll, "IB/RoCE v1"), (ll, "RoCE v2"), (v4, "IB/RoCE v1"), (v4, "RoCE v2"),
                                                (g6, "RoCE v2")])
    _gid_port(tmp_path, "rail_ll", "Ethernet", [(ll, "IB/RoCE v1"), (ll, "RoCE v2")])
    _gid_port(tmp_path, "mlx5_0", "InfiniBand", [("fe80:0000:0000:0000:2c9d:9003:0079:c090", "IB/RoCE v1")])
    root = str(tmp_path)
    assert T.gid_index("rail_v6:1", root) == "3"
    assert T.gid_index("rail_v4:1", root) == "3"
    assert T.gid_index("rail_ll:1", root) == "1"
    assert T.gid_index("mlx5_0:1", root) == ""
    assert T.gid_index("absent:1", root) == T.DEFAULT_GID_INDEX
    # the shared movers: the operator's value wins (an empty one leaves it to UCX), else the first device's port
    assert T.ucx_gid_index("mlx5_0:1,rail_v6:1", {}, root) == ""
    assert T.ucx_gid_index("rail_ll:1", {T.NIC_GID_INDEX_ENV: "5"}, root) == "5"
    assert T.ucx_gid_index("rail_ll:1", {T.NIC_GID_INDEX_ENV: ""}, root) == ""
