"""External benchmark probe. Time active Talker runner steps on its current CUDA stream."""
from collections import deque
from functools import wraps
import os
from threading import Thread
import time
import torch

pending = deque()
start = None
thread = None

def collect(path):
    with open(path, "w", buffering=1) as out:
        out.write("start_monotonic_s,device_ms\n")
        while True:
            while pending and pending[0][2].query():
                wall, begin, end = pending.popleft()
                out.write(f"{wall:.9f},{begin.elapsed_time(end):.7f}\n")
            time.sleep(0.10)

def begin_step(fn):
    @wraps(fn)
    def wrapper(self, scheduler_output, *args, **kwargs):
        global start, thread
        if (getattr(self.model, "model_stage", None) == "talker" and not kwargs.get("dummy_run") and
            scheduler_output.total_num_scheduled_tokens and os.environ.get("PR11347_STEP_LOG")):
            if start is not None:
                raise RuntimeError("unpaired Talker execute step")
            if thread is None:
                thread = Thread(target=collect, args=(os.environ["PR11347_STEP_LOG"],), daemon=True)
                thread.start()
            event = torch.cuda.Event(enable_timing=True)
            start = time.perf_counter(), event
            event.record()
        result = fn(self, scheduler_output, *args, **kwargs)
        if start is not None and self.execute_model_state is None:
            finish()
        return result
    return wrapper

def finish():
    global start
    if start is not None:
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        pending.append((*start, end))
        start = None

def end_step(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        finish()
        return result
    return wrapper
