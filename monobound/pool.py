"""A process pool that survives sectors which exhaust memory.

Each worker caps its own address space, so a search that outgrows its share
raises MemoryError inside the worker and is reported as a failed task, not as
a dead pool. If a worker is still killed (by the operating system), the pool is
rebuilt with half as many workers and the unfinished tasks are resubmitted;
with a single worker the task that was running is reported as crashed.
"""

import os
import resource
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool


def physical_memory():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError):
        return None


def _cap(limit):
    if limit:
        try:
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except (ValueError, OSError):
            pass


def _guarded(fn, args):
    try:
        return "ok", fn(*args)
    except MemoryError:
        return "memory", None


def run_tasks(fn, tasks, jobs, mem_per_job=None, on_result=None):
    """Run fn(*args) for every args in tasks.

    on_result(args, status, value) is called as each finishes, with status
    'ok', 'memory' or 'crashed'. mem_per_job is the per-worker cap in bytes;
    by default 90% of physical memory divided among the workers.
    """
    pending = list(tasks)
    jobs = max(1, jobs or 1)
    while pending:
        limit = mem_per_job
        if limit is None:
            total = physical_memory()
            limit = int(0.9 * total / jobs) if total else None
        ex = ProcessPoolExecutor(max_workers=jobs, initializer=_cap, initargs=(limit,))
        futs = {ex.submit(_guarded, fn, args): args for args in pending}
        finished = set()
        broken = False
        try:
            for fut in as_completed(futs):
                args = futs[fut]
                try:
                    status, value = fut.result()
                except BrokenProcessPool:
                    broken = True
                    break
                finished.add(id(args))
                if on_result:
                    on_result(args, status, value)
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
        if not broken:
            return
        unfinished = [args for args in pending if id(args) not in finished]
        if jobs == 1:
            # the first unfinished task was the one running alone
            if on_result:
                on_result(unfinished[0], "crashed", None)
            unfinished = unfinished[1:]
        jobs = max(1, jobs // 2)
        print(f"worker killed; restarting with {jobs} worker(s) for {len(unfinished)} task(s)",
              flush=True)
        pending = unfinished
