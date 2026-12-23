"""Target-side verification of a linear candidate block in a single sequence."""
import os

import ttnn

from .multi_stream import grouped_body
from .kernels.decode_checkpoint import DecodeCheckpoint


def row_transfers(model):
    """The grouped step's row transfers for the rows of a verification (the anchor and its proposals into and out of
    packed tiles), as the several-request server makes them; without them every gather of the step is a
    concatenation (decode60 round 19: 452 programs and 1.8 ms in a 2-row verification). Their buffers hold a step's
    rows only and are made by the first verification of each width, outside any capture. INKLING_VERIFY_ROW_IO=0:
    none."""
    if not getattr(model, "long_context", False) or os.getenv("INKLING_VERIFY_ROW_IO", "1") != "1":
        return None
    from .kernels.slot_row_transfer import SlotRowTransfers
    return SlotRowTransfers(model.mesh_device)


class Verifier:
    def __init__(self, model):
        self.model = model
        self.history = DecodeCheckpoint(model)
        self.before = self.history.allocate()
        self.row_io = row_transfers(model)

    def evaluate(self, inputs, *, greedy=False, split_taps=False, exclude=None):
        """Return logits and draft features for the anchor and its live proposal inputs."""
        from .kernels.offer_width import history_width
        limit = history_width() if self.history.compact else 3
        if not 1 <= len(inputs) <= limit:
            raise ValueError(f"The target rollback window covers one to {limit} submitted tokens")
        self.history.save(self.before)
        taps = []
        if len(inputs) == 1:
            token, pos, local, table = inputs[0]
            ctx = self.model.decode_context(pos, table, local)
            hidden = self.model._body(self.model._embed(token), ctx, table, 1, taps=taps)
        else:
            hidden = grouped_body([self.model]*len(inputs), inputs, taps=taps, row_io=self.row_io,
                                  split_taps=split_taps)
        if greedy:
            from .kernels.logit_softcap import greedy_rows
            return self.model._token_ids(hidden, greedy_rows, exclude=exclude), taps
        return self.model._head(hidden), taps

    def commit(self, evaluated, keep):
        self.history.commit_prefix(self.before, evaluated, keep)
