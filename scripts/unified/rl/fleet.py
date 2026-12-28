"""Physical capacity, independent of the frozen logical shard schedule."""
from series import WORKERS

MAX_HOSTS = 2
CPUS = 96
RAY_CPUS = 20


def assignments(missing):
    """Reserve one full shard for Raytracer without leaving any paid host idle."""
    queue = list(missing)
    initial = None
    if len(queue) > host_count(queue) and queue:
        # Prefer a 19-worker shard so two 20+4*19 groups can still start on Spot.
        initial = next((k for k in queue if WORKERS[k]==19),queue[0])
        queue.remove(initial)
    return initial, queue


def host_count(missing):
    """Avoid ordering a second instance if all remaining jobs fit on one."""
    slots = sum(WORKERS[k] for k in missing)
    return min(MAX_HOSTS, (slots + CPUS - 1) // CPUS)


def take_job(queue, free):
    """Called under the queue lock. Prefer one 20 plus four 19s per host."""
    for k in queue:
        size = WORKERS[k]
        if size > free:
            continue
        if size == 20 and free % 19 == 0 and any(WORKERS[j] == 19 for j in queue):
            continue
        queue.remove(k)
        return k
    return None
