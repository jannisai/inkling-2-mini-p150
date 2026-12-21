# SPDX-License-Identifier: MIT
"""INKLING_HOST_TIMING=1: where the time of a served decode step goes, measured inside the vLLM adapter.

A step runs from one decode call of the runner to the next. The one-slot server's plugin calls the adapter's
decode_forward, which launches the traced step and returns, then reads the output with read_decode_output and
converts it with process_decode_output_host, often outside decode_forward; the marks below are taken wherever those
calls happen, and a step is closed when the next decode call enters:

  period   decode call to decode call
  inside   the adapter's decode_forward
  before   the adapter before the device step (prefix-cache bookkeeping, argument handling)
  launch   the base generator's input refresh (host tensors, copies to the device) and the trace launch
  device   in a read that waits: the launch to the device's end of the step
  read     the read_decode_output call: with a waiting read the transfer after the device is done; with the
           plugin's asynchronous read only the request
  wait     the read's return to the conversion: with the asynchronous read the device, the transfer and the
           plugin's own work in between
  torch    the conversion of the host tensor to torch (process_decode_output_host before the width)
  width    the padding to vLLM's vocabulary width
  rest     the conversion's end (or the call's, whichever is later) to the next decode call: host sampling, the
           engine and the scheduler
The several-slot server has no marks inside its call; its rows show period, inside and rest. Medians over every
INKLING_HOST_TIMING_EVERY steps (default 128), printed as one line each. A waiting read with the clock on adds one
synchronize per step, which the untimed server does not do. Original to this repository."""
import os
import time
from statistics import median

FIELDS = ("period", "inside", "before", "launch", "device", "read", "wait", "torch", "width", "rest")
# (field, from mark, to mark); a span is counted when both marks belong to the step and come in this order.
SPANS = (("period", "enter", "next"), ("inside", "enter", "exit"), ("before", "enter", "launch0"),
         ("launch", "launch0", "launch1"), ("device", "launch1", "sync"), ("read", "sync", "read1"),
         ("wait", "read1", "proc0"), ("torch", "proc0", "proc_mid"), ("width", "proc_mid", "proc1"))


def enabled():
    return os.getenv("INKLING_HOST_TIMING") == "1"


class HostClock:
    def __init__(self, every=None, sink=print, now=time.perf_counter):
        self.every = every or int(os.getenv("INKLING_HOST_TIMING_EVERY", "128"))
        self.sink, self.now = sink, now
        self.rows = []
        self.marks = None              # the marks of the step that is open
        self.reports = 0

    def enter(self):
        t = self.now()
        if self.marks is not None:
            self._close(t)
        self.marks = {"enter": t}

    def mark(self, name):
        """The first time `name` happens in the open step; nothing without an open step."""
        if self.marks is not None and name not in self.marks:
            self.marks[name] = self.now()

    def exit(self):
        self.mark("exit")

    def _close(self, t_next):
        m, self.marks = self.marks, None
        m["next"] = t_next
        waited = "sync" in m
        if "read0" in m and not waited:
            m["sync"] = m["read0"]             # an asynchronous read: `read` is the request alone

        def span(a, b):
            return (m[b] - m[a]) * 1e3 if a in m and b in m and m[b] >= m[a] else None

        row = {field: span(a, b) for field, a, b in SPANS}
        if not waited:
            row["device"] = None
        last = max((m[k] for k in ("exit", "proc1") if k in m), default=None)
        row["rest"] = (t_next - last) * 1e3 if last is not None else None
        self.rows.append(row)
        if len(self.rows) >= self.every:
            self.report()

    def summary(self):
        out = {}
        for name in FIELDS:
            values = [r[name] for r in self.rows if r.get(name) is not None]
            if values:
                out[name] = median(values)
        return out

    def report(self):
        if not self.rows:
            return
        s = self.summary()
        parts = ", ".join(f"{name} {s[name]:.2f}" for name in FIELDS if name in s)
        self.sink(f"[inkling:host] {len(self.rows)} decode steps, median ms: {parts}", flush=True)
        self.rows = []
        self.reports += 1


# ---- INKLING_HOST_STACKS=SECONDS: where the engine process's threads spend the time ------------------------------
# A daemon thread looks at the Python stack of every thread of the process every INKLING_HOST_STACKS_MS (default 2)
# ms and, every SECONDS, prints where the decode thread (the one that calls the adapter) spent its time outside the
# adapter, its innermost lines, and the other threads' busiest stacks. Each look is weighted by the time since the
# previous one: the sampler needs the GIL, so a thread that runs Python holds it off for up to the switch interval,
# and the look that follows stands for all of that time. A C call that keeps the GIL is attributed to the line after
# it. Frames are file:function:line, innermost first. Original to this repository.
import sys
import threading
from collections import Counter


def _short(path):
    parts = path.replace("\\", "/").split("/")
    return "/".join(parts[-2:])


def _frames(frame, depth, whole=True):
    """(innermost `depth` frames as text, whether the stack passes through this package); whole=False stops at
    `depth` frames and does not look for the package."""
    out, ours, f = [], False, frame
    while f is not None and (whole or len(out) < depth):
        code = f.f_code
        if whole and not ours and _OURS in code.co_filename.replace("\\", "/"):
            ours = True
        if len(out) < depth:
            out.append(f"{_short(code.co_filename)}:{code.co_name}:{f.f_lineno}")
        f = f.f_back
    return tuple(out), ours


_OURS = "/inkling/tt/" if os.path.isdir("/home/container_app_user") else "/tt/"


class StackSampler:
    def __init__(self, period_s, interval_ms=2.0, depth=12, top=12, sink=print, start=True):
        self.period, self.interval = float(period_s), float(interval_ms) / 1e3
        self.depth, self.top, self.sink = depth, top, sink
        self.decode_thread = None
        self._reset()
        if start:
            threading.Thread(target=self._run, name="inkling-stacks", daemon=True).start()

    def _reset(self):
        self.inside = self.outside = self.other_total = 0.0
        self.out_stacks, self.out_leaves, self.other = Counter(), Counter(), Counter()

    def note_decode_thread(self):
        self.decode_thread = threading.get_ident()

    def look(self, weight, frames=None, names=None):
        """One look at every thread but this one; `frames` and `names` replace the live ones in tests."""
        me = threading.get_ident()
        frames = sys._current_frames() if frames is None else frames
        for ident, frame in frames.items():
            if ident == me:
                continue
            decode = ident == self.decode_thread
            stack, ours = _frames(frame, self.depth if decode else 4, whole=decode)
            if decode:
                if ours:
                    self.inside += weight
                else:
                    self.outside += weight
                    self.out_stacks[stack] += weight
                    self.out_leaves[stack[0] if stack else "?"] += weight
            else:
                name = (names or {}).get(ident, str(ident))
                self.other[(name, stack)] += weight
                self.other_total += weight

    def report(self, seconds):
        total = self.inside + self.outside
        say = lambda text: self.sink(f"[inkling:stacks] {text}", flush=True)
        if total > 0:
            say(f"{seconds:.1f} s; decode thread: in the adapter {100 * self.inside / total:.1f}%, outside "
                f"{100 * self.outside / total:.1f}% ({self.outside:.2f} s)")
            for i, (stack, w) in enumerate(self.out_stacks.most_common(self.top), 1):
                say(f"outside #{i} {100 * w / total:.1f}%: " + " < ".join(stack))
            for i, (leaf, w) in enumerate(self.out_leaves.most_common(self.top), 1):
                say(f"outside line #{i} {100 * w / total:.1f}%: {leaf}")
        else:
            say(f"{seconds:.1f} s; no decode call seen yet")
        for i, ((name, stack), w) in enumerate(self.other.most_common(self.top), 1):
            say(f"other thread #{i} {w:.2f} s, {name}: " + " < ".join(stack))
        self._reset()

    def _run(self):
        last = start = time.perf_counter()
        names = {}
        while True:
            time.sleep(self.interval)
            now = time.perf_counter()
            if not names or now - start >= self.period:
                names = {t.ident: t.name for t in threading.enumerate()}
            self.look(now - last, names=names)
            last = now
            if now - start >= self.period:
                self.report(now - start)
                start = now


def stack_sampler():
    """The sampler INKLING_HOST_STACKS asks for, or None."""
    period = os.getenv("INKLING_HOST_STACKS")
    if not period:
        return None
    return StackSampler(float(period), float(os.getenv("INKLING_HOST_STACKS_MS", "2")))
