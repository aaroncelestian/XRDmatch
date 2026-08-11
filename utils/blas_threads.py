"""
Cap BLAS/OpenMP worker pools for nested use from Qt QThreads.

OpenBLAS (and MKL) default to one thread per core. On a many-core Mac that
means dozens of BLAS workers, and when a QThread with a modest stack calls
into a parallel LU the calling thread can blow its stack (SIGSEGV in
dgetrf_parallel). Refinement already parallelizes at the Python level; the
extra BLAS threads buy little and make crashes easy.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator


_THREAD_ENV_VARS = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def configure_process_blas_threads(n: int = 1) -> None:
    """
    Set thread-count env vars before numpy/OpenBLAS first initializes.

    Call this at process start, ahead of importing numerical modules. Once
    OpenBLAS has spun up its pool, env vars alone no longer change it — use
    :func:`limit_blas_threads` for that.
    """
    value = str(max(1, int(n)))
    for name in _THREAD_ENV_VARS:
        os.environ.setdefault(name, value)


@contextmanager
def limit_blas_threads(n: int = 1) -> Iterator[None]:
    """Temporarily force BLAS/OpenMP pools down to *n* threads."""
    n = max(1, int(n))
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        threadpool_limits = None  # type: ignore[assignment]

    if threadpool_limits is not None:
        with threadpool_limits(limits=n):
            yield
        return

    # Fallback when threadpoolctl is missing: best-effort native setters.
    restorers = []
    try:
        try:
            import ctypes
            openblas = ctypes.CDLL(None)
            getter = getattr(openblas, "openblas_get_num_threads", None)
            setter = getattr(openblas, "openblas_set_num_threads", None)
            if callable(setter):
                previous = int(getter()) if callable(getter) else None
                setter(n)
                if previous is not None:
                    restorers.append(lambda p=previous: setter(p))
        except Exception:
            pass
        try:
            import mkl  # type: ignore
            previous = int(mkl.get_max_threads())
            mkl.set_num_threads(n)
            restorers.append(lambda p=previous: mkl.set_num_threads(p))
        except Exception:
            pass
        yield
    finally:
        for restore in reversed(restorers):
            try:
                restore()
            except Exception:
                pass
