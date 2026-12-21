"""Kernel selection for the independent runtime."""
import os

import ttnn

# The port's own K-split projection kernel (tt/kernels/rowproj.py): a decode projection as one program over
# n_tiles x stripes workers. Set INKLING_ROWPROJ=0 to use
# ttnn.matmul, INKLING_ROWPROJ_<PART>=0 turns one part back off. Parts: KV (K/V projections, float32 output), REL (rel-bias
# projection), ROUTER (router projection from the bf16 weight copy; opt-in, INKLING_ROWPROJ_ROUTER=1: its summation
# order moves near-tie expert choices). Same arithmetic as the matmul (HiFi3) on fixed inputs.
_ROWPROJ = os.environ.get("INKLING_ROWPROJ", "1") == "1"
_ROWPROJ_OPT_IN = ("ROUTER",)


def rowproj(part):
    return _ROWPROJ and os.environ.get("INKLING_ROWPROJ_" + part, "0" if part in _ROWPROJ_OPT_IN else "1") == "1"


def rowproj_get(mesh_device, K, N):
    """The program for a K -> N projection, or None where the kernel does not take the shape (the caller then keeps
    ttnn.matmul). The switch is on by default, so an unusual model shape must not fail at construction."""
    from .kernels.rowproj import get, supported
    return get(mesh_device, K, N) if supported(mesh_device, K, N) else None


# The Q bundle (tt/attention): the four projections that share the query input of one attention (Q, output gate,
# rel-bias query, sink) as ONE weight [D, Q | gate | rel | sink] and ONE program per layer visit, with consumers
# that read the result at a tile offset. On by default since 2026-11-29; INKLING_QBUNDLE=0 turns it off (the four
# separate projections and the op chains). The bundle REPLACES the four weight tensors (the card has about 0.5 GB
# of DRAM to spare, a second copy would be 0.7 GB), so prefill reads it too and slices the result.
#   INKLING_QBUNDLE_PROJ=matmul|rowproj   the projection: ttnn.matmul (default) or tt/kernels/rowproj.py with
#                                          several output tiles per core (for the case that the matmul's automatic
#                                          configuration is slow when there are more output tiles than cores)
#   INKLING_QBUNDLE_BLOCK_W=n              with PROJ=matmul: an explicit 1D matmul configuration with n K tiles per
#                                          block for the decode row (the automatic choice is 2); only if the card
#                                          test's cost table shows one that beats the automatic matmul
#   INKLING_QBUNDLE_SINK=0                 sink: keep slice + mul + reshape + assign (default: tt/kernels/sinkcol.py)
_QBUNDLE = os.environ.get("INKLING_QBUNDLE", "1") == "1"      # on by default since 2026-11-29 (card: QBUNDLE PASS, 43 -> 40 ms/step, paired p = 0.53)


def qbundle(part=None):
    return _QBUNDLE and (part is None or os.environ.get("INKLING_QBUNDLE_" + part, "1") == "1")


def qbundle_proj():
    return os.environ.get("INKLING_QBUNDLE_PROJ", "matmul")


def qbundle_block_w():
    return int(os.environ.get("INKLING_QBUNDLE_BLOCK_W", "0"))


# The decode attention mask as one program per layer visit (tt/kernels/relbias.py): the learned relative bias on the
# visible keys and -300 on the hidden ones, from the relative heads and the position. It replaces the table matmul,
# the one-hot gather matmul (whose cost grows with the cache length), mul and add of every visit, and the per-step
# ops that build the one-hot. Use float32 heads for this path. The relative
# heads come out of one, as one tile in the form the mask program reads. Where it cannot be used the op chain runs
# and relbias_unused() says so once.
#   INKLING_RELBIAS_HEADS=f32|bf16   f32 (default): float32 heads and table, one rounding at the end: the op chain's
#                                    arithmetic without its second matmul. bf16: the heads rounded by the head
#                                    program and the bias rounded before the scale, the two points where the
#                                    reference port rounds; a deliberate change of numerics, to be judged by the
#                                    paired gate on its own.
_RELBIAS = os.environ.get("INKLING_RELBIAS", "1") == "1"      # on by default since 2026-11-29 (card: f32 form PASS, 40 -> 38.2 ms/step, paired p = 0.82)


def relbias():
    return _RELBIAS


def relbias_heads():
    return os.environ.get("INKLING_RELBIAS_HEADS", "f32")


RELBIAS_UNUSED = set()                                    # the reasons reported so far


def relbias_unused(why):
    """INKLING_RELBIAS is on and a layer cannot use the program: say so, once per reason. The op chain computes the
    same mask, so without this line a fallback would look like a run with the program that brought nothing."""
    if _RELBIAS and why not in RELBIAS_UNUSED:
        RELBIAS_UNUSED.add(why)
        print(f"[inkling] INKLING_RELBIAS=1, but the mask program is not used: {why}. The op chain runs instead.", flush=True)
