"""Opt-in observations for the long-prefill / decode-trace reproducer."""
import hashlib
import json
import os

import ttnn
from . import meminfo, seqstate

MODE = os.getenv("INKLING_LONG_TRACE_EXPERIMENT")
STATE = os.getenv("INKLING_TRACE_STATE") == "1"
MARKERS = os.getenv("INKLING_TRACE_MARKERS") == "1"
SYNC_LAYER = int(os.getenv("INKLING_TRACE_SYNC_LAYER", "-1"))


def chunk(event, adapter, start, count, pages):
    row = dict(event=event, start=start, count=count,
               first_page=int(pages[0]), last_page=int(pages[-1]))
    if event == "submit" and start == 0:
        traces = getattr(adapter, "trace_ids_decode", {}).get(False)
        inputs = getattr(adapter, "trace_inputs_decode", {}).get(False) if traces else None
        row["captured"] = bool(traces)
        row["input_addresses"] = [[t.buffer_address() if t is not None else None for t in lane]
                                  for lane in inputs] if inputs else []
        row["memory"] = meminfo.line(adapter.mesh_device)
    print("[trace-handoff]", json.dumps(row), flush=True)


def fence(device, layer, stage):
    print(f"[trace-handoff] sync begin layer={layer} stage={stage}", flush=True)
    ttnn.synchronize_device(device)
    print(f"[trace-handoff] sync complete layer={layer} stage={stage}", flush=True)

def state(model, stage, position, logits):
    """Bitwise fingerprints of host logits and the live form of every convolution history."""
    def digest(t):
        return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()
    convs = seqstate.convs(model)
    addresses = []
    for conv in convs:
        form = seqstate.live_form(conv)
        storage = conv.head.state if form == "head" else conv.state
        addresses.append(storage.buffer_address())
    print("[handoff-state]", json.dumps(dict(stage=stage, position=position, logits=digest(logits),
          histories=[digest(seqstate.read_rows(c)) for c in convs], addresses=addresses)), flush=True)
