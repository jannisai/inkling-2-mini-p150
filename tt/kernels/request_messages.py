"""Process the message gates of independent requests using shared controller/projection weights."""
import os
import ttnn

from . import controller_triplet, message_project


GROUP_LIMIT = 8                     # requests in one controller and one projection program


def gated_rows(requests):
    """Each branch carries (gate, raw hidden, raw message, normalized hidden, normalized message). More than
    GROUP_LIMIT requests: consecutive even groups (worker_grid.request_groups), each as on its own; None if one is."""
    count=len(requests)
    if count > GROUP_LIMIT:
        from .worker_grid import request_groups
        parts=[gated_rows(requests[first:end]) for first,end in request_groups(count,GROUP_LIMIT)]
        return None if any(part is None for part in parts) else [row for part in parts for row in part]
    branches=len(requests[0])
    if not 2<=count<=GROUP_LIMIT or branches not in (1,3) or any(len(r)!=branches for r in requests):
        return None
    if (os.getenv("INKLING_DECODE_CONTROLLER")!="1" or os.getenv("INKLING_DECODE_MESSAGE_PROJECTION")!="1"
            or (branches==3 and (os.getenv("INKLING_DECODE_CONTROLLER_TRIPLET")!="1"
                                 or os.getenv("INKLING_DECODE_MESSAGE_TRIPLET")!="1"))):
        return None
    first=requests[0]
    h0,m0,hn0=first[0][1:4]
    for request in requests:
        for (gate,h,m,hn,mn),(prior,*_) in zip(request,first):
            if (any(tuple(t.shape)!=(1,1,1,2304) or t.dtype!=ttnn.float32 or t.layout!=ttnn.TILE_LAYOUT
                    for t in (h,m,hn,mn))
                    or any(t.memory_config()!=hn0.memory_config() for t in (hn,mn))
                    or h.memory_config()!=h0.memory_config() or m.memory_config()!=m0.memory_config()
                    or any(w.buffer_address()!=v.buffer_address() for w,v in
                           ((gate.w_down,prior.w_down),(gate.w_forget,prior.w_forget),(gate.w_msg,prior.w_msg)))):
                return None
    grid=first[0][1].device().compute_with_storage_grid_size()
    if grid.x*grid.y<branches*36:
        return None
    normalized=[[(hn,mn) for _,_,_,hn,mn in request] for request in requests]
    controls=controller_triplet.project(normalized[0],[gate.w_down for gate,*_ in first],other_requests=normalized[1:])
    panels=[[(c,g.w_forget,g.w_msg,h,m) for c,(g,h,m,_,_) in zip(ctrl,req)] for ctrl,req in zip(controls,requests)]
    ck=first[0][0].ck
    if os.getenv("INKLING_STREAM_MESSAGE_PROJECTION")=="1":
        return message_project.apply_many(panels[0],ck,row_io=True,other_requests=panels[1:])
    return [message_project.apply_many(row,ck,row_io=(branches==3 and os.getenv("INKLING_DECODE_MESSAGE_SHORT_IO")=="1"))
            for row in panels]
