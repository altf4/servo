"""Simulate out-of-order completions without contacting a worker or the lease API."""
import random
import unittest

from fleet import CPUS, RAY_CPUS, assignments, host_count, take_job
from series import WORKERS, SHARDS


class FleetTest(unittest.TestCase):
    def test_capacity(self):
        self.assertEqual(host_count([]), 0)
        self.assertEqual(host_count([0, 5, 6, 7, 8]), 1)
        self.assertEqual(host_count(range(5)), 2)
        self.assertEqual(host_count(range(SHARDS)), 2)

    def test_partial_ray_restart(self):
        self.assertEqual(assignments([4, 5]), (5, [4]))
        self.assertEqual(assignments([4]), (None, [4]))
        self.assertEqual(assignments([]), (None, []))

    def test_completions_and_restarts(self):
        rng = random.Random(42)
        for n in range(1, SHARDS+1):
            for _ in range(20):
                missing = sorted(rng.sample(range(SHARDS), n))
                first,queue = assignments(missing)
                remaining = [CPUS] * host_count(missing)
                running, finished = [], []
                if first is not None:
                    remaining.append(RAY_CPUS-WORKERS[first])
                    self.assertGreaterEqual(remaining[-1],0)
                    running.append((len(remaining)-1,first))
                while queue or running:
                    for host in range(len(remaining)):
                        while (k := take_job(queue, remaining[host])) is not None:
                            remaining[host] -= WORKERS[k]
                            self.assertGreaterEqual(remaining[host], 0)
                            running.append((host, k))
                    self.assertTrue(running)
                    if n == SHARDS and not finished:
                        self.assertEqual(remaining, [0, 0, 1])
                    host, k = running.pop(rng.randrange(len(running)))
                    finished.append(k)
                    remaining[host] += WORKERS[k]
                self.assertEqual(sorted(finished), missing)


if __name__ == '__main__':
    unittest.main()
