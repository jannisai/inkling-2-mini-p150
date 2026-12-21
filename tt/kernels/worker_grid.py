"""Describe a row-major prefix of the worker grid, including a partial final row."""
from collections import defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import os

import ttnn


@lru_cache(maxsize=256)
def kernel_path(module, file):
    """Resolve static kernel paths once per source, outside the layer visit loop."""
    directory = Path(module).with_suffix("")
    if file.startswith("../"):
        return str(directory.parent / file[3:])
    return str(directory / file)


def request_groups(count, limit):
    """(first, end) of consecutive groups of at most `limit` of `count` requests, as few groups as that takes and as
    even as they can be (9 of at most 8: 5 and 4), so that a launcher that takes 2 to `limit` requests gets none of
    one alone."""
    groups = max(1, -(-count // limit))
    bounds = [count * g // groups for g in range(groups + 1)]
    return list(zip(bounds[:-1], bounds[1:]))


def decode_rectangles():
    return os.getenv("INKLING_DECODE_RECTANGLES") == "1"


def decode_workers(width, count):
    return _prefix(width, count, decode_rectangles())


def row_worker_count(jobs, available):
    """Minimize readers of a replicated operand for the same longest queue."""
    if os.getenv("INKLING_PREFILL_BALANCE") == "1" and jobs > available:
        waves = (jobs + available - 1) // available
        return (jobs + waves - 1) // waves
    return min(jobs, available)


def row_major_workers(width, count, *, grouped=False):
    return _prefix(width, count, grouped or os.getenv("INKLING_GROUP_WORKERS") == "1")


def _prefix(width, count, grouped):
    if grouped:
        return _rectangles(width, count)
    if os.getenv("INKLING_CACHE_WORKER_GRID") == "1":
        return _cached_singles(width, count)
    return _singleton_ranges(width, count)


def _singleton_ranges(width, count):
    """Keep immutable logical coordinates and the exact original dispatch ranges.

    The launchers only read the grid. Device-local placements, buffers, arguments
    and kernel descriptors stay scoped to the individual launch.
    """
    coords = tuple(ttnn.CoreCoord(i % width, i // width) for i in range(count))
    return coords, ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])


_cached_singles = lru_cache(maxsize=128)(_singleton_ranges)


@lru_cache(maxsize=128)
def _rectangles(width, count):
    if width <= 0 or count <= 0:
        raise ValueError("A kernel must have at least one worker")
    coords = tuple(ttnn.CoreCoord(i % width, i // width) for i in range(count))
    rows, tail = divmod(count, width)
    ranges = []
    if rows:
        ranges.append(ttnn.CoreRange(coords[0], coords[rows * width - 1]))
    if tail:
        ranges.append(ttnn.CoreRange(coords[rows * width], coords[-1]))
    return coords, ttnn.CoreRangeSet(ranges)

def _runs(values):
    if not values:
        return
    first = previous = values[0]
    for value in values[1:]:
        if value != previous + 1:
            yield first, previous
            first = value
        previous = value
    yield first, previous


def bank_workers(device, grid, lanes, alternate=True):
    """Assign each lane to the closest free worker of each bank, in bank order.

    TT supplies the home coordinates. Cache their integer values as part of
    the key so neither a device handle nor a previously opened grid is needed.
    """
    nocs = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1) if alternate else (ttnn.NOC.NOC_0,)
    homes = tuple(tuple((c.x, c.y) for c in ttnn.get_optimal_dram_bank_to_logical_worker_assignment(device, noc))
                  for noc in nocs)
    return _bank_workers(grid.x, grid.y, lanes, homes)


@lru_cache(maxsize=64)
def _bank_workers(width, height, lanes, homes):
    available = {(x, y) for y in range(height) for x in range(width)}
    placement = []
    for lane in range(lanes):
        for hx, hy in homes[lane % len(homes)]:
            xy = min(available, key=lambda p: (abs(p[0] - hx) + abs(p[1] - hy), p[1], p[0]))
            available.remove(xy)
            placement.append(ttnn.CoreCoord(*xy))
    return tuple(placement)


def routed_worker_ranges(coords, grouped):
    if not grouped:
        return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
    # The caller retains its original rank-to-worker order for all runtime
    # arguments. Only the descriptor's unordered set of cores is coalesced.
    return _rectangles_for_cells(tuple(sorted((c.y, c.x) for c in coords)))


@lru_cache(maxsize=128)
def _rectangles_for_cells(cells):
    horizontal = defaultdict(list)
    for y, row in groupby(cells, key=lambda cell: cell[0]):
        for span in _runs([x for _, x in row]):
            horizontal[span].append(y)
    ranges = []
    for (left, right), ys in horizontal.items():
        for top, bottom in _runs(ys):
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(left, top), ttnn.CoreCoord(right, bottom)))
    return ttnn.CoreRangeSet(ranges)


def panel_fan(name, rows):
    setting = os.getenv(name, "0")
    return (4 if rows >= 2048 else 0) if setting == "long" else int(setting)


def share_workers(device, coords, cores, fan):
    """For contiguous cohorts, give each worker its rank and physical peers."""
    if fan == 0 or len(coords) < 2:
        return [[] for c in coords], []
    if fan not in (2, 4, 8, 12, 16):
        raise ValueError("The panel fan-out must be 0, 2, 4, 8, 12 or 16")
    places = [device.worker_core_from_logical_core(c) for c in coords]
    args = []
    for start in range(0, len(coords), fan):
        peers = [p.x | (p.y << 16) for p in places[start:start+fan]]
        # TTNN can reuse the descriptor for a different fan-out on
        # the same grid. Keep the argument extent invariant across runs
        # and partial final cohorts, even when fewer peers participate.
        args.extend([rank, len(peers), *peers, *([0]*(16-len(peers)))] for rank in range(len(peers)))
    return args, [ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, cores, 0)]


# Split only the data movement processors. Keep the original compute
# groups, logical ranks, physical peer addresses and reduction order.
@lru_cache(maxsize=64)
def prompt_sides(cells, right):
    # Low x first for the routing panels. Flip the cut for the controller,
    # whose reader also fans out a weight tile to the rest of its group.
    order = sorted(range(len(cells)), key=lambda i: (-cells[i][0], cells[i][1]),
                   reverse=not right)
    end = (len(order) * (67 if right else 50) + 50) // 100
    groups = (sorted(order[:end]), sorted(order[end:]))
    return tuple((routed_worker_ranges([ttnn.CoreCoord(*cells[i]) for i in group], True), group)
                 for group in groups)


def prompt_kernels(rows, site, **spec):
    """Pair a reader and writer on opposite NoCs for each long-prompt worker."""
    links = os.getenv("INKLING_PROMPT_LINKS", "0")
    if rows not in (4096, 4224, 8192) or not site or links not in ("1", "2", site):
        return (ttnn.KernelDescriptor(**spec),)
    if links == "1" and site in ("score", "mix", "norm"):
        return (ttnn.KernelDescriptor(**spec),)
    control = spec["config"]
    reader = isinstance(control, ttnn.ReaderConfigDescriptor)
    arguments = spec["runtime_args"]
    if (not reader and not isinstance(control, ttnn.WriterConfigDescriptor)) or len(arguments) < 2:
        return (ttnn.KernelDescriptor(**spec),)
    cells = tuple((c.x, c.y) for c, _ in arguments)
    if any(x >= 11 or y >= 10 for x, y in cells):
        return (ttnn.KernelDescriptor(**spec),)
    processor = ttnn.DataMovementProcessor.RISCV_1 if reader else ttnn.DataMovementProcessor.RISCV_0
    nocs = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
    kernels = []
    right = site in ("controller", "score", "mix", "norm")
    for side, (cores, group) in enumerate(prompt_sides(cells, right)):
        config = ttnn.DataMovementConfigDescriptor(processor=processor, noc=nocs[side if reader else 1-side])
        local = dict(spec, config=config, core_ranges=cores, runtime_args=[arguments[i] for i in group])
        kernels.append(ttnn.KernelDescriptor(**local))
    return tuple(kernels)
