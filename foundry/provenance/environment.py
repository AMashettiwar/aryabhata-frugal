"""Execution-environment capture and memory instrumentation.

Two things the previous study could not report are fixed here: what hardware a
run executed on, and how much memory it used.

Memory honesty
--------------
``ru_maxrss`` is a **process-lifetime high-water mark**, not a per-run figure. A
worker that runs twenty experiments sequentially reports the largest footprint
any of them reached, for all twenty. Reporting that number as "this run's peak
memory" would be wrong, so three separate figures are recorded and named for
what they are:

``process_peak_rss_bytes``  process high-water mark at the end of the run —
                            an upper bound on this run, not its peak
``run_rss_delta_bytes``     RSS after minus RSS before — the run's net
                            footprint, which can be negative if the allocator
                            released memory
``torch_peak_allocated``    exact per-run peak from the torch allocator, reset
                            at run start. On CUDA this is authoritative; on CPU
                            torch does not track it and the field is None.

Only ``torch_peak_allocated`` on CUDA is a true per-run peak. The others are
bounds, and the field names say so.
"""
from __future__ import annotations

__all__ = [
    "FLOP_METHODOLOGY",
    "EnvironmentInfo",
    "MemoryTracker",
    "MemoryUsage",
    "capture_environment",
]

import os
import platform
import re
import resource
import sys
from dataclasses import asdict, dataclass
from typing import Any

import torch

#: Recorded verbatim in every run so the FLOP numbers are interpretable without
#: reading the source. One methodology, documented, used for both figures.
FLOP_METHODOLOGY = (
    "torch.utils.flop_counter.FlopCounterMode on the compiled module over one "
    "real batch. Counts matmul/conv FLOPs as 2*M*N*K (multiply and add counted "
    "separately); does not count elementwise ops, normalisation, softmax or "
    "optimiser arithmetic, so figures are a lower bound dominated by the terms "
    "that scale with model size. train_flops_per_step includes the backward "
    "pass (loss.backward()); inference_flops_per_example is a forward pass "
    "under torch.no_grad() divided by batch size. Both are measured, never "
    "derived from a parameter-count formula."
)


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            m = re.search(r"model name\s*:\s*(.+)", fh.read())
        if m:
            return m.group(1).strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _cpu_count() -> dict[str, Any]:
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = os.cpu_count() or 0
    return {"logical": os.cpu_count() or 0, "affinity": affinity}


@dataclass(frozen=True)
class EnvironmentInfo:
    """Everything about where a run executed."""

    hostname: str
    platform: str
    kernel: str
    cpu_model: str
    cpu_logical: int
    cpu_affinity: int
    torch_threads: int
    torch_interop_threads: int
    accelerator: str
    accelerator_name: str | None
    python_version: str
    torch_version: str
    numpy_version: str
    default_dtype: str
    autocast_enabled: bool
    matmul_precision: str
    cudnn_deterministic: bool | None
    deterministic_algorithms: bool
    flop_methodology: str = FLOP_METHODOLOGY

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def capture_environment() -> EnvironmentInfo:
    import numpy

    counts = _cpu_count()
    cuda = torch.cuda.is_available()
    try:
        det = torch.are_deterministic_algorithms_enabled()
    except AttributeError:  # pragma: no cover - very old torch
        det = False
    return EnvironmentInfo(
        hostname=platform.node(),
        platform=platform.platform(),
        kernel=platform.release(),
        cpu_model=_cpu_model(),
        cpu_logical=counts["logical"],
        cpu_affinity=counts["affinity"],
        torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(),
        accelerator="cuda" if cuda else "cpu",
        accelerator_name=torch.cuda.get_device_name(0) if cuda else None,
        python_version=platform.python_version(),
        torch_version=torch.__version__,
        numpy_version=numpy.__version__,
        default_dtype=str(torch.get_default_dtype()),
        autocast_enabled=torch.is_autocast_enabled(),
        matmul_precision=torch.get_float32_matmul_precision(),
        cudnn_deterministic=(torch.backends.cudnn.deterministic if cuda else None),
        deterministic_algorithms=det,
    )


@dataclass
class MemoryUsage:
    """Memory figures for one run. Field names state what each one means."""

    process_peak_rss_bytes: int
    run_rss_delta_bytes: int
    torch_peak_allocated_bytes: int | None
    note: str = (
        "process_peak_rss_bytes is a process-lifetime high-water mark and is an "
        "upper bound on this run, not its peak. run_rss_delta_bytes is the net "
        "change across the run and may be negative. torch_peak_allocated_bytes "
        "is a true per-run peak but is only populated on CUDA."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rss_bytes() -> int:
    """Current resident set size. ru_maxrss is KiB on Linux, bytes on macOS."""
    try:
        with open("/proc/self/statm") as fh:
            pages = int(fh.read().split()[1])
        return pages * resource.getpagesize()
    except (OSError, IndexError, ValueError):  # pragma: no cover - non-Linux
        return 0


def _peak_rss_bytes() -> int:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw if sys.platform == "darwin" else raw * 1024


class MemoryTracker:
    """Context manager recording memory around one run."""

    def __init__(self) -> None:
        self._start_rss = 0
        self.usage: MemoryUsage | None = None

    def __enter__(self) -> MemoryTracker:
        self._start_rss = _rss_bytes()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.usage = MemoryUsage(
            process_peak_rss_bytes=_peak_rss_bytes(),
            run_rss_delta_bytes=_rss_bytes() - self._start_rss,
            torch_peak_allocated_bytes=(
                int(torch.cuda.max_memory_allocated())
                if torch.cuda.is_available() else None),
        )
