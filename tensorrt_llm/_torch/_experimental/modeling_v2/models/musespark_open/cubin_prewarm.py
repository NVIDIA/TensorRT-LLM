# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fetch and load the FlashInfer artifacts an sm107 target serves with, at load time, agreed on every rank.

FlashInfer fetches its trtllm-gen artifacts lazily into ``FLASHINFER_CUBIN_DIR``: a package's
``checksums.txt``, its ``flashinferMetaInfo.h`` and export headers when the module is first
built or loaded, and each kernel cubin when the module first launches that kernel. On an empty
directory every rank does that on its own at its first step, and ranks sharing the directory race
on its file locks: a rank that cannot take a lock within FlashInfer's 30 s gets no file and raises
(``flashinferMetaInfo.h not found``) where the others do not, i.e. inside a step every other rank
completes, so the step's collectives never meet.

``prewarm`` moves that work to the load (``load_weights`` of the sm107 targets, before any
installed path arms and before any CUDA graph is captured) and makes its outcome collective:

1. global rank 0 puts every prewarmed file of the packages into its directory and loads the
   modules the target uses;
2. every rank checks its own view of the directory; while some rank still misses a file (a
   directory that is not shared with rank 0, e.g. a per-node cache), the lowest such rank fills
   its own directory and every rank checks again; one filler at a time, so no two ranks ever race
   on a lock;
3. every rank loads the modules from the warm directory;
4. a failure anywhere is gathered, and then every rank raises the same ``RuntimeError`` naming the
   rank, the host and the file, before serving.

The prewarmed files of a package are its manifest plus, when the image carries a
``flashinfer_cubin`` package (the image's sha256-verified cubin set, FlashInfer's own step-2 cubin
directory), that package's files of the same artifact package; without it, the manifest's
``include/`` headers and, for the batched-GEMM package, the BF16 ``sm107a`` cubins. A file is
copied from the image's package when its SHA-256 matches the manifest, else fetched through
FlashInfer's ``get_artifact`` (its download, its lock, its checksum).

Nothing here selects a kernel or changes a launch: the modules are loaded through FlashInfer's
own cached getters (the first step reuses them) and the files are the bytes FlashInfer would read
or fetch later (SHA-256 checked against the pinned manifest). On a warm directory every check
passes and nothing is copied or downloaded. Afterwards an artifact FlashInfer still has to
download (one outside the prewarmed set) is logged once by name (``lazy fetch after prewarm``).
"""

from __future__ import annotations

import hashlib
import os
import re
import socket
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

TAG = "[musespark_open] cubin prewarm"

#: Copy / download threads of a filling rank (FlashInfer's own bulk download uses 4).
FETCH_THREADS = 8

#: Without the image's cubin package: the kernel cubins of the trtllm-gen batched-GEMM package
#: that FlashInfer's Rubin fused-MoE module can dispatch for the BF16 expert layers (BF16 output,
#: BF16 activations and weights; ``sm107a``, the only arch the Rubin module's
#: ``isArchCompatible`` takes).
BMM_BF16_SM107 = r"^Bmm_Bfloat16_Bfloat16Bfloat16_.*_sm107a\.cubin$"


@dataclass(frozen=True)
class Package:
    """One FlashInfer artifact package.

    ``base`` is its artifact path (``flashinfer.artifacts.ArtifactPath``), ``manifest_sha`` the
    pinned SHA-256 of its ``checksums.txt`` (``CheckSumHash``), ``cubins`` the fallback pattern of
    its prewarmed cubins (None: none), ``load`` FlashInfer's cached module getter (None: files
    only).
    """

    name: str
    base: str
    manifest_sha: str
    cubins: Optional[str]
    load: Optional[Callable[[], object]]


def _join(base: str, rel: str) -> str:
    return base.rstrip("/") + "/" + rel


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_manifest(text: str) -> List[Tuple[str, str]]:
    """``checksums.txt`` as ``(relative path, sha256)`` pairs, in file order."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            out.append((parts[1], parts[0]))
    return out


def wanted(
    package: Package, manifest: str, seeded: Optional[FrozenSet[str]] = None
) -> List[Tuple[str, str]]:
    """The package's prewarmed files besides the manifest, as ``(artifact path, sha256)``.

    ``seeded``: the relative paths the image's cubin package holds for this package (None: no
    such package); its manifest entries are the set. Otherwise the ``include/`` headers, then the
    cubins matching ``package.cubins``."""
    out = []
    if seeded is not None:
        for rel, sha in parse_manifest(manifest):
            if rel in seeded:
                out.append((_join(package.base, rel), sha))
        return out
    pick = re.compile(package.cubins) if package.cubins else None
    cubins = []
    for rel, sha in parse_manifest(manifest):
        if rel.startswith("include/"):
            out.append((_join(package.base, rel), sha))
        elif pick is not None and pick.match(rel):
            cubins.append((_join(package.base, rel), sha))
    return out + cubins


def _read_if(path: str, sha: str) -> bytes:
    """The file's bytes if its SHA-256 is ``sha``, else ``b""`` (FlashInfer's ``load_cubin``)."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return b""
    return data if _sha(data) == sha else b""


class Store:
    """This rank's artifact directory as FlashInfer resolves it (``FLASHINFER_CUBIN_DIR``) and the
    image's cubin package (``flashinfer_cubin``), if any.

    ``fetch`` is FlashInfer's ``get_artifact`` (the local file if its SHA-256 matches, else a
    download under the file's lock). ``seed_root`` is the image package's cubin directory."""

    def __init__(
        self,
        root: Optional[str] = None,
        seed_root: Optional[str] = None,
        fetch: Optional[Callable[..., bytes]] = None,
    ):
        #: Whether ``fetch`` downloads through one shared ``requests`` session (FlashInfer's loader).
        self.shared_session = fetch is None
        if root is None or fetch is None:
            from flashinfer.jit import cubin_loader as _cl
            from flashinfer.jit import env as _env

            if root is None:
                root = str(_env.FLASHINFER_CUBIN_DIR)
                if seed_root is None and _env.has_flashinfer_cubin():
                    import flashinfer_cubin

                    seed_root = flashinfer_cubin.get_cubin_dir()
            fetch = fetch if fetch is not None else _cl.get_artifact
        self.root = root
        self.seed_root = seed_root if seed_root and os.path.isdir(seed_root) else None
        self._fetch = fetch
        self._seeded: Dict[str, Optional[FrozenSet[str]]] = {}

    def path(self, artifact: str) -> str:
        return os.path.join(self.root, artifact)

    def have(self, artifact: str, sha: str) -> bool:
        return bool(_read_if(self.path(artifact), sha))

    def seeded(self, package: Package) -> Optional[FrozenSet[str]]:
        """The relative paths the image's cubin package holds for ``package`` (None: none)."""
        if package.base not in self._seeded:
            files = None
            if self.seed_root is not None:
                top = os.path.join(self.seed_root, package.base)
                if os.path.isdir(top):
                    files = frozenset(
                        os.path.relpath(os.path.join(d, n), top)
                        for d, _, names in os.walk(top)
                        for n in names
                        if not n.endswith(".lock")
                    )
            self._seeded[package.base] = files
        return self._seeded[package.base]

    def put(self, artifact: str, sha: str, session=None) -> str:
        """Put one file into this directory: a copy of the image's file if its SHA-256 matches
        (written to a temporary name, then renamed), else FlashInfer's fetch. Returns ``"copy"``,
        ``"fetch"`` or ``""`` (failed)."""
        if self.seed_root is not None:
            data = _read_if(os.path.join(self.seed_root, artifact), sha)
            if data:
                dest = self.path(artifact)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                tmp = f"{dest}.{uuid.uuid4().hex}.tmp"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, dest)
                return "copy" if self.have(artifact, sha) else ""
        if session is None:
            got = self._fetch(artifact, sha)
        else:
            got = self._fetch(artifact, sha, session=session)
        return "fetch" if got and self.have(artifact, sha) else ""

    def manifest(self, package: Package) -> Optional[str]:
        """The local manifest text if present and intact, else None."""
        data = _read_if(self.path(_join(package.base, "checksums.txt")), package.manifest_sha)
        return data.decode("utf-8") if data else None


def missing(store: Store, packages: Sequence[Package]) -> Optional[str]:
    """The first prewarmed file this rank cannot read intact, or None when all are there."""
    for package in packages:
        text = store.manifest(package)
        if text is None:
            return store.path(_join(package.base, "checksums.txt"))
        for artifact, sha in wanted(package, text, store.seeded(package)):
            if not store.have(artifact, sha):
                return store.path(artifact)
    return None


def fetch(
    store: Store, packages: Sequence[Package], threads: int = FETCH_THREADS, session=None
) -> Tuple[int, Dict[str, int]]:
    """Put every prewarmed file into this rank's directory, then load each package's module.

    Returns ``(files, {"copy": n, "fetch": n})``. Raises ``RuntimeError`` naming the first file
    that is still missing or corrupt afterwards."""
    if session is None and store.shared_session:
        import requests  # FlashInfer's own download dependency

        session = requests.Session()  # keep-alive across the files, as FlashInfer's bulk fetch
    files, how = 0, {"copy": 0, "fetch": 0}
    for package in packages:
        manifest = _join(package.base, "checksums.txt")
        if not store.have(manifest, package.manifest_sha):
            got = store.put(manifest, package.manifest_sha, session)
            if not got:
                raise RuntimeError(f"{package.name}: could not fetch {store.path(manifest)}")
            how[got] += 1
        todo = wanted(package, store.manifest(package) or "", store.seeded(package))
        files += 1 + len(todo)
        need = [(a, s) for a, s in todo if not store.have(a, s)]
        if need:
            with ThreadPoolExecutor(max(1, min(threads, len(need)))) as pool:
                got = list(pool.map(lambda item: store.put(item[0], item[1], session), need))
            bad = [a for (a, _), g in zip(need, got) if not g]
            if bad:
                raise RuntimeError(
                    f"{package.name}: {len(bad)} of {len(need)} files not fetched, "
                    f"first {store.path(bad[0])}"
                )
            for g in got:
                how[g] += 1
        if package.load is not None:
            package.load()
    left = missing(store, packages)
    if left is not None:
        raise RuntimeError(f"still missing or corrupt after the fetch: {left}")
    return files, how


def _why(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def agree(
    rank: int,
    allgather: Callable[[object], object],
    store: Store,
    packages: Sequence[Package],
    host: Optional[str] = None,
    fetch_fn: Callable[..., Tuple[int, Dict[str, int]]] = fetch,
) -> Dict[str, int]:
    """The collective prewarm (module docstring, steps 1-4). Every rank of ``allgather``'s group
    calls it at the same point; ``rank`` is this rank's index in the server (0 fills first).
    Returns counts for the log line; raises the same ``RuntimeError`` on every rank when any rank
    failed."""
    host = host or socket.gethostname()
    stats = {"files": 0, "rank0_copied": 0, "rank0_fetched": 0, "fillers": 0}

    def gather(value: object) -> List[Tuple[int, str, object]]:
        got = allgather((rank, host, value))
        if not isinstance(got, list):  # a single-process MPI build returns the object itself
            got = [got]
        return sorted(got, key=lambda item: item[0])

    def settle(local: Optional[str], stage: str) -> None:
        bad = [(r, h, why) for r, h, why in gather(local) if why is not None]
        if bad:
            r, h, why = bad[0]
            more = f" (and {len(bad) - 1} more ranks)" if len(bad) > 1 else ""
            raise RuntimeError(
                f"{TAG}: {stage} failed on rank {r} ({h}){more}: {why}. Every rank stops here, "
                f"before serving."
            )

    # 1. global rank 0 fills its directory and loads the modules
    local = None
    if rank == 0:
        try:
            files, how = fetch_fn(store, packages)
            stats.update(files=files, rank0_copied=how["copy"], rank0_fetched=how["fetch"])
        except Exception as error:  # gathered: every rank raises it in settle
            local = _why(error)
    settle(local, "rank 0 fetch")
    stats["fillers"] = 1

    # 2. every rank checks; the lowest rank still missing a file fills its own directory
    filled_by = {0}
    while True:
        try:
            gap = missing(store, packages)
        except Exception as error:
            gap = "check raised " + _why(error)
        short = [(r, h, g) for r, h, g in gather(gap) if g is not None]
        if not short:
            break
        filler, where, what = short[0]
        if filler in filled_by:  # every rank sees the same list: the same raise everywhere
            raise RuntimeError(
                f"{TAG}: rank {filler} ({where}) still misses {what} after its own fetch "
                f"({len(short)} ranks short). Every rank stops here, before serving."
            )
        filled_by.add(filler)
        local = None
        if rank == filler:
            try:
                fetch_fn(store, packages)
            except Exception as error:
                local = _why(error)
        settle(local, f"rank {filler}'s fetch into its own directory")
        stats["fillers"] += 1

    # 3. every rank loads the modules from the warm directory
    local = None
    try:
        for package in packages:
            if package.load is not None:
                package.load()
    except Exception as error:
        local = _why(error)
    settle(local, "module load")
    return stats


_watch_seen: set = set()


def watch_lazy_fetches(log: Callable[[str], None]) -> bool:
    """Log, once per file, an artifact FlashInfer still has to download after the prewarm.

    Wraps ``flashinfer.jit.cubin_loader.get_artifact``, which the cubin-loader callback of every
    trtllm-gen module resolves at call time: the wrapper only checks whether the file is already on
    disk before calling the original, whose result it returns unchanged. Idempotent."""
    from flashinfer.jit import cubin_loader as _cl
    from flashinfer.jit import env as _env

    original = _cl.get_artifact
    if getattr(original, "_musespark_prewarm_watch", False):
        return False
    root = str(_env.FLASHINFER_CUBIN_DIR)

    def get_artifact(file_name, sha256, session=None):
        if file_name not in _watch_seen and not os.path.isfile(os.path.join(root, file_name)):
            _watch_seen.add(file_name)
            log(f"{TAG}: lazy fetch after prewarm: {file_name}")
        return original(file_name, sha256, session=session)

    get_artifact._musespark_prewarm_watch = True
    _cl.get_artifact = get_artifact
    return True


def sm107_packages(attention_fmha: bool = False) -> List[Package]:
    """The FlashInfer packages of an sm107 target.

    The trtllm-gen batched-GEMM package, with ``trtllm_bf16_moe``'s Rubin module (the BF16 expert
    layers), and the trtllm-gen FMHA package's files; its module too with ``attention_fmha`` (the
    DEP target's decode FMHA).
    """
    from flashinfer.artifacts import ArtifactPath, CheckSumHash

    def load_moe():
        from flashinfer.fused_moe import core as _core

        return _core.get_trtllm_moe_sm100_module()

    def load_fmha():
        from flashinfer import decode as _decode

        return _decode.get_trtllm_gen_fmha_module()

    return [
        Package(
            "trtllm-gen batched GEMM",
            ArtifactPath.TRTLLM_GEN_BMM,
            CheckSumHash.TRTLLM_GEN_BMM,
            BMM_BF16_SM107,
            load_moe,
        ),
        Package(
            "trtllm-gen FMHA",
            ArtifactPath.TRTLLM_GEN_FMHA,
            CheckSumHash.TRTLLM_GEN_FMHA,
            None,
            load_fmha if attention_fmha else None,
        ),
    ]


def prewarm(mapping, attention_fmha: bool = False) -> None:
    """``agree`` over every rank of ``mapping``'s world with the sm107 packages; one INFO line on
    rank 0; then ``watch_lazy_fetches``. Collective: every rank of the server calls it at the same
    point of the load. Raises ``RuntimeError`` on every rank alike."""
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm.logger import logger

    start = time.monotonic()
    rank, world = int(mapping.rank), int(mapping.world_size)
    store = Store()
    packages = sm107_packages(attention_fmha)
    stats = agree(rank, Distributed.get(mapping).allgather, store, packages)
    if rank == 0:
        logger.info(
            f"{TAG}: {stats['files']} files in {len(packages)} packages, rank0 copied "
            f"{stats['rank0_copied']} fetched {stats['rank0_fetched']}, other filling ranks "
            f"{stats['fillers'] - 1}, missing 0 on all {world} ranks "
            f"({time.monotonic() - start:.1f} s, dir {store.root}, image set {store.seed_root})"
        )
    watch_lazy_fetches(logger.warning)


__all__ = [
    "BMM_BF16_SM107",
    "Package",
    "Store",
    "agree",
    "fetch",
    "missing",
    "parse_manifest",
    "prewarm",
    "sm107_packages",
    "watch_lazy_fetches",
    "wanted",
]
