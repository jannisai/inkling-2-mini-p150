# SPDX-License-Identifier: MIT
"""One log line per call with what the card has left: DRAM (allocated, free, largest free block) and the trace
region. Read-only, and never fails a run: a build without ttnn.get_memory_view prints nothing.

Why it is here: two numbers decide what else fits on this card next to 24.5 GB of experts, and neither was in
a log. (1) Free DRAM with the KV cache allocated: every further token of context costs 196,608 bytes (48 cache
pairs x 8 heads x 128 x 2 bytes x K and V), so this is the whole budget for a longer context, a second sequence
slot or a larger block pool for the prefix cache. (2) The size of one captured decode step in the trace region
(`trace_region_size`, 200 MB in serve/serve_localhost.sh): a slot-per-trace adapter needs that much per slot.

    [inkling] memory after the KV cache: DRAM 31.2 of 31.9 GB allocated, 0.61 GB free (largest block 0.18 GB) | trace region 0.0 MB
"""
import ttnn

_SEEN = set()


def _view(device, name):
    kind = getattr(ttnn.BufferType, name, None)
    get = getattr(ttnn, "get_memory_view", None)
    if kind is None or get is None:
        return None
    v = get(device, kind)
    n = v.num_banks
    return v.total_bytes_per_bank * n, v.total_bytes_allocated_per_bank * n, v.total_bytes_free_per_bank * n, \
        v.largest_contiguous_bytes_free_per_bank * n


def line(device):
    """The text after the label, or None when the build cannot say."""
    try:
        dram, trace = _view(device, "DRAM"), _view(device, "TRACE")
    except Exception as e:  # noqa: BLE001  (informational only)
        return f"unavailable ({type(e).__name__}: {str(e)[:80]})"
    if dram is None:
        return None
    total, used, free, largest = dram
    text = (f"DRAM {used / 1e9:.2f} of {total / 1e9:.2f} GB allocated, {free / 1e9:.3f} GB free "
            f"(largest block, summed over the banks, {largest / 1e9:.3f} GB)")
    if trace is not None:
        text += f" | trace region {trace[1] / 1e6:.1f} of {trace[0] / 1e6:.1f} MB used"
    return text


def report(device, label, once=True):
    """Print `[inkling] memory <label>: ...`. once: only the first call with this label (decode calls it per step)."""
    if once and label in _SEEN:
        return
    _SEEN.add(label)
    text = line(device)
    if text is not None:
        print(f"[inkling] memory {label}: {text}", flush=True)
