# SPDX-License-Identifier: MIT
"""Whether a live decode trace may replay after a prefill ran beside it.

A captured trace replays into the device addresses its capture used and then freed. A prefill that runs while the
trace is live may allocate there; what it frees again is harmless (one command queue, in order), what it keeps is
not: the next replay writes over it. Kept things seen on the P150: a program's binaries (32 KB a bank in DRAM, when
the prefill builds a program for the first time) and tensors that a prefill caches on first use (the banded
attention's sink tiles, round 12). So the footprint below is compared before and after the prefill: the device's
count of built programs and the bytes allocated per bank in DRAM and in L1. If any of them changed, the traces have
to go before the next replay. Host bookkeeping only, no device access: about a microsecond.

Users: tt/multi_stream.py (INKLING_STREAM_COMPACT, between the decode steps of several requests) and
tt/generator_vllm.py (INKLING_KEEP_REQUEST_TRACE, the one-request server's traces across prefills). Original to
this repository."""
import ttnn


def footprint(device):
    """(programs built, DRAM bytes allocated per bank, L1 bytes allocated per bank); None where the build cannot say."""
    try:
        programs = int(device.num_program_cache_entries())
        dram = int(ttnn.get_memory_view(device, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank)
        l1 = int(ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_allocated_per_bank)
    except Exception:  # noqa: BLE001  (a build without these queries: callers fall back to releasing)
        return None
    return programs, dram, l1


def describe(before, after):
    """What changed between two footprints, for the server log."""
    if before is None or after is None:
        return "the device could not say what the prefill kept"
    names = ("programs", "DRAM bytes a bank", "L1 bytes a bank")
    return ", ".join(f"{name} {a} -> {b}" for name, a, b in zip(names, before, after) if a != b) or "nothing"


def allocations(device, *, native=False):
    """Exact state of persistent buffers, including addresses. Excludes trace storage."""
    if native:
        try:
            from .kernels.band_sdpa.native import ink_cut
            value = ink_cut.allocation_signature(device)
            if value:
                return value
        except (ImportError, AttributeError, RuntimeError, TypeError):
            pass
    from .multi_stream import live_buffers
    buffers = live_buffers(device)
    if buffers is None:
        return None
    return frozenset(b for b in buffers if 'TRACE' not in b[0])
