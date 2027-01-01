"""Offline checks on the original Arena human archive. No gameplay or model."""
from collections import Counter
from copy import deepcopy
from itertools import islice
import gzip
from pathlib import Path
import numpy as np

from human import balanced, feature_table, opportunities, project, loads, sha, PIN, CONTROL

root = Path(__file__).resolve().parents[4]
base = root / "replays/numpy"
control = base / "base-models/belief-search-unified-2026-12-25/assets"
pilot = base / "experiment-staged-imitation-20261117/pilot-source"
for src,d in PIN.items():
    if src.parent == CONTROL:
        assert sha(control / src.name) == d
table, keys = feature_table(control,control/"encoder.json",pilot/"arena-card-map.json.gz")
stats = Counter()
rows = 0
with gzip.open(pilot/"arena-native-replays.jsonl.gz","rb") as f:
    for doc in islice(map(loads,f),18):
        for candidates in opportunities(doc,stats).values():
            chosen = list(balanced(candidates))
            assert chosen == sorted(set(chosen)) and len(chosen) == min(16,len(candidates))
            for j in chosen:
                r = doc["responses"][j]
                seat = r["seat"]
                obs = doc["observations"][r["observation"]]
                x,groups = project(obs,seat,table,keys,stats)
                players = {p["systemSeatNumber"]:p for p in obs["players"]}
                zones = {(z["type"],z.get("ownerSeatId")):z for z in obs["zones"]}
                assert x.shape == (2,144) and np.isfinite(x).all() and np.array_equal(x[:,32], [1,0])
                assert x[0,0] == players[seat]["lifeTotal"] and x[1,0] == players[3-seat]["lifeTotal"]
                n = zones["ZoneType_Hand",3-seat]["objectCount"]
                assert x[1,1] == n and x[1,136] == (n > 0) and not x[1,112:136].any() and not groups[5]
                assert x[:,30].sum() == zones["ZoneType_Stack",None]["objectCount"]
                assert x[:,43:57].sum() == 2 and x[:,31].sum() == 1
                assert all(0 < k < 18264 for group in groups for k in group)
                if rows % 6 == 0:
                    changed = deepcopy(obs)
                    hand = next(z for z in changed["zones"]
                                if z["type"] == "ZoneType_Hand" and z.get("ownerSeatId") == 3-seat)
                    hand["objectInstanceIds"] = [999999]
                    changed["gameObjects"].append(dict(instanceId=999999, grpId=6993, ownerSeatId=3-seat,
                                                       zoneId=hand["zoneId"],visibility="Visibility_Private"))
                    changed["gameInfo"]["results"] = [{"winningTeamId":1}]
                    y,lists = project(changed,seat,table,keys,Counter())
                    assert np.array_equal(x,y) and groups == lists
                    changed["gameInfo"]["stage"] = "GameStage_GameOver"
                    snapshot = dict(doc,observations=doc["observations"].copy())
                    snapshot["observations"][r["observation"]] = changed
                    assert all(j not in chosen for chosen in opportunities(snapshot,Counter()).values())
                rows += 1
assert rows > 75
print(f"Verified {rows} real priority projections and {1+(rows-1)//6} hidden-hand perturbations",dict(stats))
