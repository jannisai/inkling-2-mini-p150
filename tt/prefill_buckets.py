"""The long-context profiles' warmed prefill lengths. Original to this repository.

A prompt is right-padded to the smallest warmed length that holds it and runs as a pass of that many rows. The
long-context profiles warm 128, 512, 2048, 4096, 8192 and the chunk (at most the chunk and the limit), so a prompt
of 1,024 tokens is a pass of 2,048 rows. INKLING_PREFILL_BUCKETS (comma-separated multiples of 128) adds lengths;
each one is compiled at start-up. A length above the chunk (the 8-slot server's 512-row chunks) is left out, so one
setting serves every profile (round 16 on the card: the 8-slot server refused 1024, 1536 and 3072)."""
import os


def long_buckets(chunk_rows, chunk_limit, extra=None):
    top = min(chunk_rows, chunk_limit)
    lengths = {min(n, top) for n in (128, 512, 2048, 4096, 8192, chunk_rows)}
    extra = os.getenv("INKLING_PREFILL_BUCKETS", "") if extra is None else extra
    more = {int(s) for s in extra.split(",") if s.strip()}
    if any(n <= 0 or n % 128 for n in more):
        raise ValueError(f"INKLING_PREFILL_BUCKETS: multiples of 128, got {sorted(more)}")
    return sorted(lengths | {n for n in more if n <= top})


def draft_spans(count, padded, ring):
    """Split a wide target prompt into tile-aligned DSpark stores.

    Draft keys use absolute rotary positions and independent rows from
    the four target taps. Only the trailing ring survives to be queried.
    Keep the full width of the final tile block even on a short tail.
    """
    if not 0 < count <= padded or padded % 32 or ring != 4096 or padded > 2*ring:
        raise ValueError("Expected 1..8192 live prompt rows in whole tiles and a 4096-row draft ring")
    first = ring if count == 2*ring else 0
    return tuple((start, min(start+ring,padded), min(count-start,ring))
                 for start in range(first, count, ring))


def continuation_prompts(limit):
    """Prime both final chunk sizes at all positions in a private packed draft.

    The full pass covers every 512-row continuation. Small remainders
    need the 128-row path. One and two tokens also exercise the separate
    state update that carries part of the old three-row convolution tail.
    """
    if not 1024 < limit <= 4096 or limit % 512:
        raise ValueError("Expected a private packed context in multiples of 512")
    return (513, 514, *range(640, limit, 512), limit)


def scheduler_alignment(chunk, busy):
    """A resumed chunk may have started during a smaller shared prefill step."""
    if not busy:
        return chunk
    if chunk != 8192 or busy != 4096:
        raise ValueError("Busy prefill requires an 8192-row schedule and a 4096-row busy budget")
    return busy


def pooled_tail_start(count, chunk):
    """Split a partial 8K pass only when its back half fits a small 4K continuation.

    A full 8K pass uses one expert sweep. For 4097..6144 real rows,
    reuse the 4096 prefix path and the 128..2048 tail shapes. In
    particular, 128/512-row Q matmuls group K by two, whereas a wide
    Q matmul groups by one. Padding through 8K changes the live rows.
    The returned index is relative to this scheduler call.
    """
    if chunk == 8192 and 4096 < count % chunk <= 6144:
        return count - count % chunk + 4096
    return None


def pooled_continuations(buckets, limit):
    """Prime the continuation kernels before capturing pooled verification.

    Use a single preceding chunk, irrespective of the context limit. One
    and two valid rows need previous convolution state. The other lengths
    exercise the fixed tail in each configured bucket. Only real pages of
    the synthetic prompt are ever assigned.
    """
    chunk = buckets[-1]
    if not (chunk <= limit and chunk % 64 == 0):
        raise ValueError("Invalid pooled prompt bucket or limit")
    # A full 8K input only stores the back half in the 4K draft ring.
    # A partially filled 8K bucket also slices and stores the front half.
    # Exercise that zero-offset slice before verification capture. Using
    # chunk-1 also works when there are extra buckets above 4K.
    partial = (chunk-1,) if chunk == 8192 else ()
    return partial + tuple(chunk+n for n in (1, 2, *buckets) if n <= limit-chunk)


def pooled_bands(buckets, limit, scale_floor, *, segmented=False):
    """Compile scaled and far global attention for each reachable tail size.

    Past the model's log-scaling floor queries and position features get
    separate gains. Global attention changes its tile geometry at 32K.
    The ordinary continuation sweep already compiles the second chunk.
    """
    chunk = buckets[-1]
    if not (0 < chunk <= limit and chunk % 64 == 0 and scale_floor >= 0):
        raise ValueError("Invalid band warm-up geometry")
    # The packed 4K profile has at most two extra shape families.
    # Use the first reachable chunk start at or after each transition.
    # Segmented accumulation needs its own early tile geometry. At
    # 32K and beyond the paged kernel uses a different query layout.
    thresholds = (scale_floor, 32768, 16384) if segmented else (scale_floor, 32768)
    starts = sorted({((int(p) + chunk - 1)//chunk)*chunk for p in thresholds})
    return tuple((start, tuple(n for n in buckets if start+n <= limit))
                 for start in starts if chunk < start and start+buckets[0] <= limit)


def lane_shape(size, limit, *, whole=False):
    """Pin at most two prompt chunks and leave one spare decode position."""
    if whole and size == limit == 4096:
        return size, 1
    if size not in (512, 1024, 2048) or not 1024 < limit <= 4096 or size >= limit:
        return None
    return size, min(2, (limit-1)//size)


def replay_counts(size, chunks, offset, rows, padded, bucket):
    """Only pad within a fresh, unwrapped 1024-token prefix.

    The final positions must use the same bucket as an ordinary prefill.
    Replaying the full physical bucket cannot wrap the sliding ring here.
    Shorter remainders and later chunks go through normal prefill.
    """
    if offset < 0 or offset % size or rows <= 0:
        return ()
    free = max(0, chunks-offset//size)
    full, tail = divmod(rows, size)
    counts = (size,) * min(full, free)
    if (padded and not offset and full < free and (full+1)*size <= 1024
            and tail >= 3 and bucket(tail) == size):
        return counts + (tail,)
    return counts


def shared_replay_plan(offset, rows, bucket, *, carry=False, whole=False, keep_tail=False):
    """(absolute start, replay size, real rows) for a private 4K slot.

    A full 512-row chunk can be followed by a final 128- or 512-row
    bucket. The 1- and 2-row continuations use previous convolution
    state directly. Only a lane with history carry can replay these.
    """
    if offset < 0 or offset % 512 or rows < 1 or offset + rows > 4096:
        return ()
    if whole:
        if offset != 0 or rows < 3:
            return ()
        # Keep a final small bucket's arithmetic while collapsing all
        # preceding full chunks. Its exact start stays 512-aligned.
        tail = rows % 512
        if keep_tail and rows > 512 and 0 < tail <= 128:
            first = rows - tail
            return (0, bucket(first), first), (first, 128, tail)
        return ((0, bucket(rows), rows),)
    plan = []
    for i in range(0, rows, 512):
        real = min(rows - i, 512)
        size = bucket(real)
        if (real < 3 and not (carry and offset + i)) or size not in (128, 512):
            break
        plan.append((offset + i, size, real))
    return tuple(plan)
