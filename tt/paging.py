# SPDX-License-Identifier: MIT
"""Pure paging arithmetic for the bucketed (right-padded) prefill. No ttnn/torch imports: unit-testable anywhere.

Why this exists: a prompt of n real tokens is right-padded to a warmed bucket S, and the prefill produces K/V for all
S rows. `paged_fill_cache` writes row tile t of page i to block `page_table[i]` at the SAME intra-block offset, so
two pages that map to one block overwrite each other. Pages that hold no real token must therefore not be written at
all: redirecting them to the request's last real block (what the vLLM adapter used to do) lets the pad rows of pages
>= ceil(n/block) land on top of the real K/V of page ceil(n/block)-1. Two ways to skip these pages:
  * the page-table sentinel: an entry of -1 (SKIP_PAGE_TABLE_ENTRY in writer_fill_cache_interleaved.cpp) makes the
    fill kernel skip that page. Used by the vLLM adapter: no shape depends on the prompt, so nothing new is compiled
    behind the live decode trace.
  * `fill_rows`: slice K/V to the pages that hold real tokens before the fill. Fallback for builds without the
    sentinel; it introduces one (bucket, pages) shape per combination.
Within the final real page, prefill initializes every row. A bucket smaller than a page pads the K/V write to
the page boundary: on Blackhole, stale rows beyond a short bucket changed later decode logits on recycled pages.
"""


def real_pages(n_real, block_size):
    """Number of cache pages that hold at least one real token."""
    return -(-int(n_real) // int(block_size))


def fill_rows(n_real, S, block_size):
    """Rows of a length-S prefill whose K/V belong in the cache: the pages holding real tokens (capped at S).
    n_real None: unpadded prefill, every row is real."""
    if n_real is None:
        return int(S)
    return min(int(S), real_pages(n_real, block_size) * int(block_size))


def bucket_for(n, buckets):
    for b in buckets:
        if b >= n:
            return b
    raise ValueError(f"prompt of {n} tokens exceeds the largest bucket {buckets[-1]}")


def lengths_with_pad_only_pages(buckets, block_size):
    """Prompt lengths whose bucket contains at least one page with no real token (inclusive ranges). These are the
    lengths the old redirect corrupted; with `fill_rows` they simply fill fewer rows."""
    ranges, prev = [], 0
    for b in buckets:
        hi = b - block_size                      # n <= b - block  <=>  ceil(n/block) < b/block
        lo = prev + 1
        if hi >= lo and b % block_size == 0:
            ranges.append((lo, hi))
        prev = b
    return ranges
