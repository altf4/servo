"""Fixed on-policy schedule shared by the trusted relay and Raytracer."""
from pathlib import Path
from shards import PLAYER_SHA

NAME = 'servo-unified-rl-100k-20261227'
PARENT = 'servo-unified-architecture-20261226'
DOMAIN = 2026122742
N = 125
SCALE_FROM = 6
HOSTS = 5
SHARDS = 5 * HOSTS
WORKERS = [20]*HOSTS + [19]*(4*HOSTS)
TOTAL = 1000
INITIAL = dict(version=1, name=NAME, parent=PARENT, arm='C', epoch=10, player=PLAYER_SHA,
            seed=42, domain=DOMAIN, rounds=N, per_round=TOTAL, fit=800, dev=100, test=100,
            warmup='one separate policy batch, fit only the value head',
            shards=2, workers_per_shard=48, generation='Verda CPU Spot',
            training='Raytracer GPU', selection='sampled', temperature=.5, seats='both',
            search='frozen control profile, on-policy proposal traces', cap_usd=20)
PLAN = dict(INITIAL,version=2,cap_usd=None,shards=SHARDS,from_round=SCALE_FROM,
            worker_slots=WORKERS,workers_per_shard=None,previous_shards=INITIAL['shards'],hosts=HOSTS,
            change='scale out on the existing Verda balance, preserve checkpoint and optimizer')


def shard_count(i):
    return INITIAL['shards'] if i<SCALE_FROM else SHARDS


def rnd_name(i):
    if not 0 <= i <= N:
        raise ValueError('round')
    return f'round-{i:03}'


def step(i):
    return 'ppo' if i else 'warmup'


def snapshot(run, imitation, i):
    return Path(run)/rnd_name(i-1)/'model' if i else Path(imitation)/'C/round-00/model'
