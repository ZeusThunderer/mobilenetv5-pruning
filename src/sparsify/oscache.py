"""Keep single-use files out of the Linux page cache.

Under WSL every page of cache is RAM taken from Windows (vmmem): the VM fills to its limit with cached checkpoints
and dataset bytes, and `autoMemoryReclaim` gives nothing back while a run keeps reading. Files we read or write
once (checkpoints, packed samples) are dropped right after use.
"""
import os
from pathlib import Path


def drop_page_cache(path: str | Path, sync: bool = False) -> None:
    """Evict `path` from the page cache. `sync=True` first flushes it to disk (DONTNEED skips dirty pages), which
    also makes a just-written file durable."""
    fd = os.open(path, os.O_RDONLY)
    try:
        if sync:
            os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
