"""Run the five independent sliding attention head operations across active request slots."""
import os

import ttnn

from .headrows import query_parts
from .worker_grid import routed_worker_ranges


def _retarget(descriptor, cores, runtime):
    """Preserve compiled instructions, CB sizes and tile formats; bind the inputs of each worker."""
    kernels = list(descriptor.kernels)
    for kernel, args in zip(kernels, runtime, strict=True):
        kernel.core_ranges = cores
        kernel.runtime_args = args
    buffers = [ttnn.CBDescriptor(total_size=cb.total_size, core_ranges=cores,
                                 format_descriptors=list(cb.format_descriptors)) for cb in descriptor.cbs]
    return kernels, buffers


def can_group(attention):
    return (attention.config.is_sliding and attention.group_query_heads and attention._q_direct
            and attention._qb is not None and attention._relbias is not None and attention._sink_col is not None
            and attention._q_head is not None and attention._rel_head_mask is not None
            and attention.paired_sliding_kv in ("both", "heads")
            and getattr(attention.weights.k_conv, "head", None) is not None
            and getattr(attention.weights.v_conv, "head", None) is not None)


def cache_rows(attentions, contexts):
    """INKLING_HEADROWS_CACHE_WRITE=1: the (K cache, V cache, position, page table) of every slot when the K and V
    head programs can write this token's rows into the sliding caches themselves, else None. contexts: each slot's
    (position, page table) of this visit. Read per call."""
    import os

    from .headrows import cache_row_fits
    if os.getenv("INKLING_HEADROWS_CACHE_WRITE") != "1":
        return None
    rows = []
    for attention, (position, pages) in zip(attentions, contexts, strict=True):
        if position is None or pages is None or not attention.config.is_sliding:
            return None
        k_cache, v_cache = attention.kv_cache[0], attention.kv_cache[1]
        heads = (attention.weights.k_conv.head, attention.weights.v_conv.head)
        if not all(cache_row_fits(h, c, position, pages) for h, c in zip(heads, (k_cache, v_cache))):
            return None
        rows.append((k_cache, v_cache, position, pages))
    return rows


GROUP_LIMIT = 8                     # rows in one independent group


def chain_limit(first):
    """Allow a larger chained wave when each worker handles up to two sink columns."""
    if os.getenv("INKLING_CHAIN_HEAD_ROWS") != "1":
        return GROUP_LIMIT
    grid = first._q_head.device.compute_with_storage_grid_size()
    per_row = 3 + len(query_parts(first._q_head.H))
    return min(16, 2 * grid.x * grid.y // (2 * per_row + 1))


def prepare_chunks(attentions, bundles, projections, caches=None):
    """prepare() of more requests than one program takes, as consecutive groups of at most GROUP_LIMIT, one program
    each; each request's programs and arithmetic are the ones prepare() gives it."""
    heads = []
    for first in range(0, len(attentions), GROUP_LIMIT):
        end = first + GROUP_LIMIT
        heads.extend(prepare(attentions[first:end], bundles[first:end], projections[first:end],
                             caches=None if caches is None else caches[first:end]))
    return heads


def _chain_inputs(ops, reads, device):
    """Send each projected row to its later consumers in the same convolution.

    The final worker waits for all previous rows before committing the shared history. Each
    consumer has a fixed argument layout, including workers with no following rows.
    """
    from .offer_width import history_width
    groups = {}
    for index, op in enumerate(ops):
        groups.setdefault(op.state.buffer_address(), []).append(index)
    for indices in groups.values():
        limit = history_width()
        if len(indices) > limit:
            raise ValueError(f"Sliding verification supports up to {limit} rows per history")
        for depth, index in enumerate(indices):
            followers = indices[depth + 1:]
            args = reads[index][1]
            args.extend([depth, len(followers)])
            for other in followers:
                target = device.worker_core_from_logical_core(reads[other][0])
                args.extend([target.x, target.y])
            args.extend([0] * (2 * (limit - 1 - len(followers))))


def prepare(attentions, bundles, projections, caches=None, *, chain=False):
    """Return Q, relative, K and V per slot and update that slot's sink and convolution histories. caches: from
    cache_rows; then the K and V programs also write this token's rows into each slot's sliding caches."""
    n = len(attentions)
    if not (1 <= n <= (chain_limit(attentions[0]) if chain else GROUP_LIMIT) and len(bundles) == len(projections) == n):
        raise ValueError("One bundle and K/V pair are required for each active request")
    first = attentions[0]
    device = first._q_head.device
    grid = device.compute_with_storage_grid_size()
    # INKLING_QUERY_HEAD_PARTS: the query heads of a slot on several workers (headrows.query_parts)
    parts = query_parts(first._q_head.H)
    paired_sinks = chain and n > GROUP_LIMIT and (4 + len(parts)) * n > grid.x * grid.y
    sink_workers = (n + 1) // 2 if paired_sinks else n
    if (3 + len(parts)) * n + sink_workers > grid.x * grid.y:
        raise ValueError("Not enough workers for a sliding head wave")
    # bind_paged_cache gives each slot its own sink even when global KV pages are pooled.
    sinks = [a.sink_buf for a in attentions]
    if len({s.buffer_address() for s in sinks}) != n:
        raise ValueError("Simultaneous decode slots must have distinct sink columns")
    kinds = ([a._q_head for a in attentions], [a._rel_head_mask for a in attentions],
             [a.weights.k_conv.head for a in attentions], [a.weights.v_conv.head for a in attentions])
    offsets = [first._qb.tile("q"), first._qb.tile("rel"), 0, 0, first._qb.tile("sink")]
    keys, values = zip(*projections)
    tensors, kernels, buffers, outputs = [], [], [], []
    # Each worker in this program processes one kind of head. For a
    # narrow wave use the complement of the 72 workers reading the
    # next layer's weights. Sink workers can handle two requests each.
    from .qkv_stage import append_reads
    assignment = append_reads("heads", (3 + len(parts)) * n + sink_workers)

    def coordinates(first, size):
        if assignment is not None:
            return assignment.coords[first:first + size]
        return [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(first, first + size)]

    chain_cores = []
    block = 0                                       # the next free run of n workers
    for kind, (ops, inputs) in enumerate(zip((*kinds, [a._sink_col for a in attentions]),
                                              (bundles, bundles, keys, values, bundles), strict=True)):
        if kind == 0 and len(parts) > 1:
            out = [ttnn.allocate_tensor_on_device(op._out_spec, device) for op in ops]
            outputs.append(out)
            tensors.extend(inputs)
            for op in ops:
                tensors.extend(t for t in (op.w, op.state, op.w_state) if t is not None)
            tensors.extend(out)
            hd = ops[0].hd
            for rows in parts:
                coords = coordinates(block * n, n)
                block += 1
                cores = routed_worker_ranges(coords, True)
                reads = []
                for c, op, x in zip(coords, ops, inputs):
                    sources = (x, op.w, op.state, op.w_state)
                    reads.append((c, [t.buffer_address() if t is not None else 0 for t in sources]
                                  + [offsets[0] + rows[0] * hd // 32]))
                writes = [(c, [dest.buffer_address()]) for c, dest in zip(coords, out)]
                descriptor = ops[0].descriptor(inputs[0], out[0], offsets[0], rows=rows)
                new_kernels, new_buffers = _retarget(descriptor, cores, [reads, writes, []])
                kernels.extend(new_kernels)
                buffers.extend(new_buffers)
            continue
        count = sink_workers if kind == 4 else n
        coords = coordinates(block * n, count)
        block += 1
        cores = routed_worker_ranges(coords, True)
        tensors.extend(inputs)
        if kind == 4:
            tensors.extend(sinks)
            descriptor = ops[0].descriptor(inputs[0], sinks[0], offsets[kind])
            if paired_sinks:
                args = []
                for j, c in enumerate(coords):
                    i = 2 * j
                    more = i+1 < n
                    args.append((c, [inputs[i].buffer_address(), sinks[i].buffer_address(), offsets[kind],
                                     int(more), inputs[i+1].buffer_address() if more else 0,
                                     sinks[i+1].buffer_address() if more else 0]))
            else:
                args = [(c, [x.buffer_address(), dest.buffer_address(), offsets[kind]])
                        for c, x, dest in zip(coords, inputs, sinks)]
            new_kernels, new_buffers = _retarget(descriptor, cores, [args])
            if paired_sinks:
                new_kernels[0].defines = [*new_kernels[0].defines, ("SINK_PAIR", "1")]
        else:
            out = [ttnn.allocate_tensor_on_device(op._out_spec, device) for op in ops]
            outputs.append(out)
            reads = []
            for c, op, x in zip(coords, ops, inputs):
                sources = (x, op.w, op.state, op.w_state)
                reads.append((c, [t.buffer_address() if t is not None else 0 for t in sources] + [offsets[kind]]))
                tensors.extend(t for t in sources[1:] if t is not None)
            writes = [(c, [dest.buffer_address()]) for c, dest in zip(coords, out)]
            cache = None
            if caches is not None and kind in (2, 3):
                # K (kind 2) and V (kind 3): each slot's rows also into its own sliding cache.
                targets = [(row[kind - 2], row[2], row[3]) for row in caches]
                cache = targets[0]
                writes = [(c, [dest.buffer_address(), *(t.buffer_address() for t in target)])
                          for c, dest, target in zip(coords, out, targets)]
                tensors.extend(t for target in targets for t in target)
            descriptor = ops[0].descriptor(inputs[0], out[0], offsets[kind], cache=cache)
            if chain and kind in (2, 3):
                _chain_inputs(ops, reads, device)
                chain_cores.extend(coords)
            new_kernels, new_buffers = _retarget(descriptor, cores, [reads, writes, []])
            if chain and kind in (2, 3):
                reader = new_kernels[0]
                reader.defines = [*reader.defines, ("HEADROWS_CHAIN", "1")]
            tensors.extend(out)
        kernels.extend(new_kernels)
        buffers.extend(new_buffers)
    semaphores = []
    if assignment is not None:
        kernels.append(assignment.kernel)
        tensors.extend(assignment.tensors)
    if chain_cores:
        workers = routed_worker_ranges(chain_cores, True)
        semaphores.append(ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, workers, 0))
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers, semaphores=semaphores))
    return list(zip(*outputs))


QUERY_LIMIT = 16                    # rows in one program of full_queries()


def full_queries(attentions, bundles, sinks, taus):
    """The query side of a full-attention visit for several rows as one program (decode60 round 21, original):
    per row its query heads (in parts, headrows.query_parts), its relative heads (both with the position's log
    scale, taus[i] = (table, position) of attention._head_tau) and its sink column into sinks[i] (a row past the
    first of a sequence has its own: sequence_rows.RowView). The programs and arithmetic of
    headrows.query_bundle_outputs, each row on workers of its own. Returns (q, relative heads) per row; more rows
    than QUERY_LIMIT run as consecutive programs."""
    if len(attentions) > QUERY_LIMIT:
        out = []
        for first in range(0, len(attentions), QUERY_LIMIT):
            end = first + QUERY_LIMIT
            out.extend(full_queries(attentions[first:end], bundles[first:end], sinks[first:end], taus[first:end]))
        return out
    n = len(attentions)
    if not (1 <= n and len(bundles) == len(sinks) == len(taus) == n):
        raise ValueError("One bundle, sink column and log scale are required for each row")
    if len({s.buffer_address() for s in sinks}) != n:
        raise ValueError("The rows of one visit need distinct sink columns")
    first = attentions[0]
    queries = [a._q_head if tau is None else a._q_head_tau for a, tau in zip(attentions, taus)]
    relatives = [a._rel_head_mask for a in attentions]
    if any(tau is None for tau in taus) != all(tau is None for tau in taus):
        raise ValueError("Either every row of a visit has its log scale in the head programs or none")
    device = queries[0].device
    grid = device.compute_with_storage_grid_size()
    parts = query_parts(queries[0].H)
    if (2 + len(parts)) * n > grid.x * grid.y:
        raise ValueError(f"{2 + len(parts)} workers per row are required")
    offsets = (first._qb.tile("q"), first._qb.tile("rel"), first._qb.tile("sink"))
    scaled = taus[0] is not None
    tensors, kernels, buffers = [], [], []
    block = 0

    def place():
        nonlocal block
        coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(block * n, (block + 1) * n)]
        block += 1
        return coords, routed_worker_ranges(coords, True)

    def head_reads(coords, ops, tile):
        reads = []
        for c, op, x, tau in zip(coords, ops, bundles, taus):
            sources = (x, op.w, op.state, op.w_state)
            words = [t.buffer_address() if t is not None else 0 for t in sources] + [tile]
            if tau is not None:
                words += [tau[0].buffer_address(), tau[1].buffer_address()]
            reads.append((c, words))
        return reads

    def inputs_of(ops):
        tensors.extend(bundles)
        for op in ops:
            tensors.extend(t for t in (op.w, op.state, op.w_state) if t is not None)
        if scaled:
            tensors.extend(t for tau in taus for t in tau)

    q_out = [ttnn.allocate_tensor_on_device(op._out_spec, device) for op in queries]
    inputs_of(queries)
    tensors.extend(q_out)
    hd = queries[0].hd
    for rows in parts:
        coords, cores = place()
        whole = len(parts) == 1
        descriptor = queries[0].descriptor(bundles[0], q_out[0], offsets[0], rows=None if whole else rows,
                                           tau=taus[0])
        tile = offsets[0] + (0 if whole else rows[0] * hd // 32)
        writes = [(c, [dest.buffer_address()]) for c, dest in zip(coords, q_out)]
        new_kernels, new_buffers = _retarget(descriptor, cores, [head_reads(coords, queries, tile), writes, []])
        kernels.extend(new_kernels)
        buffers.extend(new_buffers)
    rel_out = [ttnn.allocate_tensor_on_device(op._out_spec, device) for op in relatives]
    inputs_of(relatives)
    tensors.extend(rel_out)
    coords, cores = place()
    descriptor = relatives[0].descriptor(bundles[0], rel_out[0], offsets[1], tau=taus[0])
    writes = [(c, [dest.buffer_address()]) for c, dest in zip(coords, rel_out)]
    new_kernels, new_buffers = _retarget(descriptor, cores, [head_reads(coords, relatives, offsets[1]), writes, []])
    kernels.extend(new_kernels)
    buffers.extend(new_buffers)
    coords, cores = place()
    tensors.extend(bundles)
    tensors.extend(sinks)
    descriptor = first._sink_col.descriptor(bundles[0], sinks[0], offsets[2])
    args = [(c, [x.buffer_address(), dest.buffer_address(), offsets[2]]) for c, x, dest in zip(coords, bundles, sinks)]
    new_kernels, new_buffers = _retarget(descriptor, cores, [args])
    kernels.extend(new_kernels)
    buffers.extend(new_buffers)
    ttnn.generic_op(tensors, ttnn.ProgramDescriptor(kernels=kernels, cbs=buffers))
    return list(zip(q_out, rel_out))
