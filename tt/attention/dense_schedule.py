"""Stock P150 decode matmul configurations for the BF16 Q bundle and out projection."""
from functools import lru_cache


@lru_cache(maxsize=2)
def _program(columns, subblock):
    import ttnn

    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(11, 10),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=subblock,
        per_core_M=1,
        per_core_N=columns,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


def stock_options(x, weight, dtype, *, l1_output=False):
    import ttnn

    shape = tuple(x.shape)
    if len(shape) != 4 or shape[:2] != (1, 1) or shape[2] not in (1, 2) or dtype != ttnn.float32:
        return None
    matrix = tuple(weight.shape)
    if len(matrix) != 4 or matrix[:3] != (1, 1, shape[-1]):
        return None
    # Seven output tiles on the out projection and six on Q won at stock K=2 across
    # both widths. Keeping this K grouping preserves the stock FP32 partial sums.
    schedule = {(2304, 6560): (6, 3), (3072, 2304): (7, 1)}.get(matrix[-2:])
    if schedule is None or any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT
                               or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG for t in (x, weight)):
        return None
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    if (grid.x, grid.y, device.dram_grid_size().x) != (11, 10, 8):
        return None
    return dict(program_config=_program(*schedule),
                memory_config=ttnn.L1_MEMORY_CONFIG if l1_output else ttnn.DRAM_MEMORY_CONFIG)


# The prefill attention projections (decode60 rounds 17 and 19). Round 17's projection probe timed TTNN's own
# configuration against explicit 2D multicast ones on the card: with K one tile a step the same bits and the Q bundle
# 0.92 -> 0.70 ms at 2,048 rows, 2.16 -> 1.27 ms at 4,096, the output projection 0.46 -> 0.40 and 0.82 -> 0.69 ms;
# with K four tiles a step (two where the blocks do not fit L1) the float32 partial sums in another grouping (about
# 5e-7 of the largest value) and the Q bundle at 0.63 and 1.19 ms, K and V 0.24 -> 0.18 and 0.40 -> 0.31 ms, the
# output projection 0.32 and 0.56 ms. Original to this repository.
L1_BUDGET = 1_450_000          # bytes of a core's L1 the three blocks may take (4,096 rows, Q bundle, K two tiles: ran)


def local_output_projection(rows, grid, width, bf16_out):
    """Which sides of the FP32 output projection fit beside the exact matmul."""
    import os

    if (grid != (11, 10) or width != 3072 or not bf16_out or rows not in (2048, 3072, 4096, 4224, 8192)
            or os.getenv("INKLING_PREFILL_PROJECTIONS") != "exact"
            or rows < int(os.getenv("INKLING_PREFILL_PROJECTION_ROWS", "2048"))):
        return False, False
    # 8K leaves room for the gated BF16 input, but not the FP32 result.
    return (os.getenv("INKLING_HEAD_PRODUCT_L1") == "1",
            rows <= 4224 and os.getenv("INKLING_RESULT_L1") == "1")


def joined_prompt_kv(x, weight):
    """K and V projected into adjacent column ranges with one shared input."""
    import os
    import ttnn

    rows = x.shape[-2]
    if (weight is None or tuple(x.shape) != (1, 1, rows, 2304)
            or rows not in (2048, 4096, 4224, 8192) or x.dtype != ttnn.bfloat16
            or x.layout != ttnn.TILE_LAYOUT or x.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or os.getenv("INKLING_SLIDING_KV_JOIN") != "1"
            or os.getenv("INKLING_PREFILL_PROJECTIONS") != "exact"
            or rows < int(os.getenv("INKLING_PREFILL_PROJECTION_ROWS", "2048"))):
        return None
    grid = x.device().compute_with_storage_grid_size()
    if (grid.x, grid.y) != (11, 10):
        return None
    # Pair each 6-column strip with a 1x3 or 2x2 destination subblock.
    height = -(-rows // (32 * grid.y))
    sh, sw = (2, 2) if rows == 8192 else (1, 3)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid, in0_block_w=1, per_core_M=height, per_core_N=6,
        out_block_h=height, out_block_w=6, out_subblock_h=sh, out_subblock_w=sw,
        transpose_mcast=False, fuse_batch=True)


def single_phase(rows, projection, scope):
    """Optional sensitivity check restricted to large prefill groups."""
    if scope not in ("", "0", "q", "kv", "out", "all"):
        raise ValueError("INKLING_PREFILL_LOFI expects 0, q, kv, out or all")
    return rows in (4096, 8192) and projection in ("q", "kv", "out") and scope in ("all", projection)


def prefill_program(x, weight):
    """INKLING_PREFILL_PROJECTIONS (read per call) for a projection of at least INKLING_PREFILL_PROJECTION_ROWS rows
    (default 2,048): 'exact' an explicit configuration with K one tile a step (the served bits) for the Q bundle and
    the output projection (N of 2,048 or more); 'fast' K four tiles a step, two or one where the blocks do not fit,
    for every width (other float32 grouping). Per core a block of ceil(M / grid rows) by ceil(N / grid columns)
    tiles, the columns rounded up to 4 where the grid still covers N, output subblocks of 1 x 4 tiles where they
    divide the block. None: TTNN's own configuration."""
    import os

    import ttnn

    mode = os.getenv("INKLING_PREFILL_PROJECTIONS", "0")
    if mode not in ("exact", "fast"):
        return None
    shape, matrix = tuple(x.shape), tuple(weight.shape)
    if len(shape) != 4 or len(matrix) != 4 or matrix[-2] != shape[-1] or x.layout != ttnn.TILE_LAYOUT:
        return None
    m, k, n = shape[-2] * shape[0] * shape[1], shape[-1], matrix[-1]
    sweep = os.getenv("INKLING_DENSE_SWEEP", "")
    # At 512 rows TTNN uses its narrow 1D multicast with K=2. For a
    # larger DRAM-to-DRAM Q bundle its 2D schedule uses K=1 on this grid.
    # Keep the short-query accumulation groups in a single wider matmul.
    if (os.getenv("INKLING_PROMPT_BUNDLE_K") == "2" and mode == "exact"
            and sweep not in ("h2", "schedule") and (k, n) == (2304, 6560)
            and m in (1024, 1536, 2048, 3072, 4096)
            and shape[:2] == matrix[:2] == (1, 1) and weight.layout == ttnn.TILE_LAYOUT
            and x.dtype == weight.dtype == ttnn.bfloat16
            and x.memory_config() == weight.memory_config() == ttnn.DRAM_MEMORY_CONFIG
            and os.getenv("INKLING_DENSE_OUTPUT") not in ("all", "q")):
        grid = x.device().compute_with_storage_grid_size()
        if (grid.x, grid.y) == (11, 10):
            transpose = m >= 2048
            height = -(-m // (32 * (grid.x if transpose else grid.y)))
            width = 21 if transpose else 20
            sh, sw = (4, 1) if m == 4096 else (1, 3 if transpose else 4)
            return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=grid, in0_block_w=2,
                out_subblock_h=sh, out_subblock_w=sw, out_block_h=height, out_block_w=width,
                per_core_M=height, per_core_N=width, transpose_mcast=transpose, fuse_batch=True)
    if (sweep in ("h2", "schedule") and m in (4096, 8192) and x.dtype == weight.dtype == ttnn.bfloat16
            and shape[:2] == (1, 1) and matrix[:2] == (1, 1)
            and x.device().compute_with_storage_grid_size().x == 11
            and x.device().compute_with_storage_grid_size().y == 10):
        plan = {
            (2304,6560,4096):(False,8,13,20,13,10,1,2),
            (2304,6560,8192):(True,8,24,21,6,21,1,3),
            (2304,1024,4096):(False,8,13,3,13,3,1,3),
            (2304,1024,8192):(False,8,26,3,13,3,1,3),
            (3072,2304,4096):(True,4,12,8,12,8,1,4),
            (3072,2304,8192):(True,4,24,8,12,8,1,4),
        }.get((k,n,m))
        if n == 6560 and k == 2304 and os.getenv("INKLING_DENSE_OUTPUT") in ("all", "q"):
            # FP32 partial sums and the final BF16 tensor need distinct CBs.
            # A 12x7 slab fits both, plus two K=8 input panels.
            plan = (True, 8, m // 4096 * 12, 21, 12, 7, 4, 1)
        # These P150 timings are for the opt-in BF16 bundle only. Keep
        # all K groupings, including four tiles for the output multiply.
        if (sweep == "h2" and os.getenv("INKLING_DENSE_OUTPUT") == "q"
                and os.getenv("INKLING_DENSE_TILING") == "1"
                and weight.memory_config() == ttnn.DRAM_MEMORY_CONFIG
                and x.memory_config() == (ttnn.L1_MEMORY_CONFIG if k == 3072 else ttnn.DRAM_MEMORY_CONFIG)):
            plan = {
                (2304, 6560, 4096): (False, 8, 13, 20, 13, 4, 1, 4),
                (2304, 6560, 8192): (False, 8, 27, 19, 3, 19, 3, 1),
                (2304, 1024, 8192): (False, 8, 26, 3, 26, 3, 1, 3),
                (3072, 2304, 8192): (False, 4, 27, 7, 9, 7, 3, 1),
            }.get((k, n, m), plan)
        if plan is not None:
            trans,s,a,b,bh,bw,h,w=plan
            return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=x.device().compute_with_storage_grid_size(), in0_block_w=s,
                out_subblock_h=h, out_subblock_w=w, out_block_h=bh, out_block_w=bw,
                per_core_M=a, per_core_N=b, transpose_mcast=trans, fuse_batch=True)
    if (m < int(os.getenv("INKLING_PREFILL_PROJECTION_ROWS", "2048")) or m % 32 or k % 32 or n % 32
            or weight.dtype != ttnn.bfloat16 or x.dtype not in (ttnn.float32, ttnn.bfloat16)
            or (mode == "exact" and n < 2048)):
        return None
    grid = x.device().compute_with_storage_grid_size()
    if (mode == "exact" and os.getenv("INKLING_PREFILL_TRANSPOSE") == "1"
            and (grid.x, grid.y) == (11, 10) and x.dtype == ttnn.bfloat16
            and shape[:2] == (1, 1) and matrix[:2] == (1, 1)
            and weight.layout == ttnn.TILE_LAYOUT and weight.memory_config() == ttnn.DRAM_MEMORY_CONFIG):
        # Stock TTNN 2D multicast. Partition M over eleven workers, N over ten.
        # Keep K=1 to preserve FP32 accumulation order. For Q at 8192 rows
        # the per-core result fits only as two consecutive 12x21 slabs.
        schedule = None
        if (k, n) == (2304, 6560) and x.memory_config() == ttnn.DRAM_MEMORY_CONFIG:
            schedule = {2048: (6, 22, 6, 2, 2), 4096: (12, 21, 12, 4, 1), 4224: (12, 21, 12, 4, 1),
                        8192: (24, 21, 12, 4, 1)}.get(m)
        elif ((k, n) == (3072, 2304) and m in (2048, 3072, 4096, 4224, 8192)
              and x.memory_config() == ttnn.L1_MEMORY_CONFIG):
            height = -(-m // (32 * grid.x))
            schedule = (height, 8, height, 1, 4)
        if schedule:
            a, b, block, h, w = schedule
            return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                compute_with_storage_grid_size=grid, in0_block_w=1, out_subblock_h=h, out_subblock_w=w,
                out_block_h=block, out_block_w=b, per_core_M=a, per_core_N=b, transpose_mcast=True, fuse_batch=True)
    mt, kt, nt = m // 32, k // 32, n // 32
    per_m, per_n = -(-mt // grid.y), -(-nt // grid.x)
    wider = -(-per_n // 4) * 4
    if -(-nt // wider) <= grid.x:
        per_n = wider
    sub_w = next(w for w in (4, 2, 1) if per_n % w == 0)
    x_tile = 4096 if x.dtype == ttnn.float32 else 2048
    for in0 in ((4, 2, 1) if mode == "fast" else (1,)):
        if kt % in0 == 0 and 2 * per_m * in0 * x_tile + 2 * in0 * per_n * 2048 + per_m * per_n * 4096 <= L1_BUDGET:
            break
    else:
        return None
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid, in0_block_w=in0, out_subblock_h=1, out_subblock_w=sub_w,
        per_core_M=per_m, per_core_N=per_n, transpose_mcast=False, fuse_batch=True)
