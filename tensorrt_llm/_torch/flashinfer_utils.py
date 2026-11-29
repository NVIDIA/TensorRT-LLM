import os
import platform
import time
import traceback
from functools import wraps
from pathlib import Path

from ..logger import logger

IS_FLASHINFER_AVAILABLE = False


def get_env_enable_pdl() -> bool:
    enabled = os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1"
    if enabled and not getattr(get_env_enable_pdl, "_printed", False):
        logger.info("PDL enabled")
        setattr(get_env_enable_pdl, "_printed", True)
    return enabled


def _install_fmha_metadata_download() -> None:
    """Coordinate metadata at FlashInfer's shared download boundary."""
    from filelock import FileLock, Timeout
    from flashinfer.artifacts import ArtifactPath
    from flashinfer.jit import cubin_loader

    original_download = cubin_loader.download_file
    omitted_timeout = object()

    @wraps(original_download)
    def download_metadata(
        source: str,
        destination: str,
        retries: int = 4,
        delay: int = 5,
        timeout: int = 10,
        lock_timeout: object = omitted_timeout,
        session=None,
        *,
        expected_sha256: str | None = None,
    ) -> bool | None:
        if lock_timeout is not omitted_timeout:
            return original_download(source,
                                     destination,
                                     retries,
                                     delay,
                                     timeout,
                                     lock_timeout,
                                     session,
                                     expected_sha256=expected_sha256)

        artifact_dir = (cubin_loader.FLASHINFER_CUBIN_DIR /
                        ArtifactPath.TRTLLM_GEN_FMHA)
        metadata_paths = {
            artifact_dir / "checksums.txt",
            artifact_dir / "include" / "flashInferMetaInfo.h",
        }
        destination_path = Path(destination)
        is_metadata = destination_path in metadata_paths and expected_sha256 is not None
        use_metadata_wait = (is_metadata and isinstance(source, str)
                             and source.lstrip().lower().startswith(
                                 ("http://", "https://"))
                             and not os.path.exists(source))
        if not use_metadata_wait:
            return original_download(source,
                                     destination,
                                     retries,
                                     delay,
                                     timeout,
                                     30,
                                     session,
                                     expected_sha256=expected_sha256)

        wait_timeout = 300
        metadata_lock = FileLock(f"{destination}.lock")
        deadline = time.monotonic() + wait_timeout
        last_identity = object()

        def cache_ready() -> bool:
            nonlocal last_identity
            try:
                status = destination_path.stat()
            except FileNotFoundError:
                identity = None
            except OSError:
                return cubin_loader.load_cubin(destination,
                                               expected_sha256) is not None
            else:
                identity = (status.st_dev, status.st_ino, status.st_size,
                            status.st_mtime_ns, status.st_ctime_ns)
            if identity == last_identity:
                return False
            last_identity = identity
            return cubin_loader.load_cubin(destination,
                                           expected_sha256) is not None

        while True:
            if cache_ready():
                return True
            try:
                metadata_lock.acquire(timeout=0)
            except Timeout:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.error(
                        f"Failed to acquire FlashInfer metadata lock for "
                        f"{destination} within {wait_timeout} seconds")
                    return False
                time.sleep(min(0.1, remaining))
            else:
                break

        try:
            if cubin_loader.load_cubin(destination,
                                       expected_sha256) is not None:
                return True
            staging_path = str(
                destination_path.with_name(
                    f".{destination_path.name}.trtllm-download"))
            downloaded = original_download(source,
                                           staging_path,
                                           retries,
                                           delay,
                                           timeout,
                                           wait_timeout,
                                           session,
                                           expected_sha256=expected_sha256)
            if downloaded:
                os.replace(staging_path, destination)
            return downloaded
        finally:
            metadata_lock.release()

    cubin_loader.download_file = download_metadata


if platform.system() != "Windows":
    try:
        import flashinfer
        logger.info(f"flashinfer is available: {flashinfer.__version__}")
        IS_FLASHINFER_AVAILABLE = True
    except ImportError:
        traceback.print_exc()
        print(
            "flashinfer is not installed properly, please try pip install or building from source codes"
        )

if IS_FLASHINFER_AVAILABLE:
    from .flashinfer_cubin_pool import install_shared_cubin_pool

    _install_fmha_metadata_download()
    install_shared_cubin_pool()
