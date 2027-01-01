"""Project pre-response Arena priorities from the frozen 150,047 human captures.

Inputs are the recording seat's causal snapshots. Only the label join sees a
terminal score. No action, deck list, result, library identity or unobserved
opposing hand enters a feature. Output matches value.Shard's sparse format.
"""
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import os
import sys
import time

import numpy as np

try:
    from orjson import loads
except ImportError:
    from json import loads

WIDTH = 1024
LIMIT = 16
N = 150047
ROOT = Path.home() / "benchmarks"
DATA = ROOT / "imitation-expanded-20261214"
NATIVE = DATA / "native"
REFRESH = DATA / "rustmage-ed9af17267/feature-refresh/input"
CONTROL = ROOT / "base-models/belief-search-unified-2026-12-25/assets"
RUN = ROOT / "servo-unified-architecture-20261226"
LABELS = RUN / "labels"
OUT = RUN / "human-values"
ARCHIVE = NATIVE / "arena-native-replays.jsonl.gz"
LEDGER = NATIVE / "captures.jsonl.gz"
PIN = {
    ARCHIVE: "e05e05ac9163b8aaa86d482c59e173fe0520098c631c4393503ddd288086496e",
    LEDGER: "e4887f2dc2430ee351008175adff6efd4fce50870ef7dde9870dcd3140b3720a",
    REFRESH / "native/arena-card-map.json.gz": "ff72c645747b199fa147d5f3b7288f84ff703de0585a78dc5cd1222fecc8db73",
    REFRESH / "encoder.json": "ac9b338f7db9576f11283f6c7eb60bb7b376e6a2618754e6e7495b8b5008269c",
    CONTROL / "bank.json": "3c9cc3e93551cf209f07f7e03dcc6462f289a4b078c43afd1eab0aadbbeb5422",
    CONTROL / "weights.f32": "0eef9635597cc2c4915af6b78b8394dcc11e2c390f945938e18466ea66c961aa",
    CONTROL / "tables.json": "542ed3c88d5a05a225a527bebfc360a28d9c5c5264f3f1b4dbb22939ed2d82ea",
    CONTROL / "encoder.json": "319974707929fa02d762f0fae01075203099ef6464703649837f392ca31b9c13",
}
# native/belief-search/src/leaf.rs, in exact column order.
TRAITS = """type.land type.creature type.instant type.sorcery type.artifact type.enchantment
type.planeswalker effect.damage effect.draw effect.destroy effect.exile effect.bounce
effect.counter_spell effect.token effect.buff effect.gain_life effect.mana keyword.flying
keyword.haste keyword.flash keyword.lifelink mana_value_scaled effect.discard effect.tap""".split()
STEPS = {"Step_Untap": 1, "Step_Upkeep": 2, "Step_Draw": 3, "Phase_Main1": 4,
         "Step_BeginCombat": 5, "Step_DeclareAttack": 6, "Step_DeclareBlock": 7,
         "Step_FirstStrikeDamage": 8, "Step_CombatDamage": 9, "Step_EndCombat": 10,
         "Phase_Main2": 11, "Step_End": 12, "Step_Cleanup": 13}
# The runtime's mana/prompt decoder uses these same Arena counter/ability IDs.
# Fallback for locally archived pilot assets with no keyword_groups metadata.
KEYWORDS = {1:7, 2:4, 3:10, 8:0, 9:2, 12:6, 13:1, 14:8, 15:3, 104:13, 142:15}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(2 ** 20):
            digest.update(b)
    return digest.hexdigest()


def read(path):
    return loads(path.read_bytes())


def write(path, value):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def feature_table(control, encoder_path, map_path):
    encoder = read(encoder_path)
    runtime = read(control / "encoder.json")
    names = encoder["encoder"]["cards"]
    aliases = encoder["aliases"]
    require(names == runtime["encoder"]["cards"] and aliases == runtime["aliases"], "different vocabularies")
    ids = {name:i for i,name in enumerate(names, 1)}
    require(len(ids) == 18263, "identity table shape")
    static = read(control / "bank.json")
    rows = {name:i for i,name in enumerate(static["names"])}
    columns = [static["traits"].index(k) for k in TRAITS]
    offset, shape = read(control / "tables.json")["traits"]
    require(shape == [5088,253] and len(rows) == 5088, "unexpected feature bank")
    # The only model-file data decoded are the immutable printed card properties.
    traits = np.fromfile(control / "weights.f32", "<f4", int(np.prod(shape)), offset=4 * offset)
    fixed = np.ascontiguousarray(traits.reshape(shape)[:, columns])
    require(np.isfinite(fixed).all(), "nonfinite static properties")
    mapping = loads(gzip.decompress(map_path.read_bytes()))
    table = {}
    for gid, name in mapping.items():
        canon = aliases.get(name, name)
        at = rows.get(name, rows.get(canon))
        table[int(gid)] = ids.get(canon, 0), None if at is None else fixed[at]
    keywords = {int(k): v for k,v in encoder.get("keyword_groups", KEYWORDS).items()}
    require(all(keywords[k] == v for k,v in KEYWORDS.items()), "wrong keyword IDs")
    if "counter_types" in encoder:
        require(encoder["counter_types"]["1"] == "P1P1" and encoder["counter_types"]["3"] == "Poison",
                "wrong counter IDs")
    return table, keywords


class Invalid(Exception):
    pass


def number(x):
    return x.get("value", 0) if isinstance(x, dict) else x


def annotations(obs):
    entered, counters, seen = set(), {}, set()
    for item in obs.get("persistentAnnotations", []) + obs.get("annotations", []):
        kinds = item.get("type", ())
        if "AnnotationType_EnteredZoneThisTurn" in kinds:
            entered.update(item.get("affectedIds", ()))
        if "AnnotationType_Counter" not in kinds or item.get("id") in seen:
            continue
        if "id" in item:
            seen.add(item["id"])
        details = {i["key"]:i.get("valueInt32", i.get("valueUint32", []))
                   for i in item.get("details", ()) if "key" in i}
        kind, count = details.get("counter_type", []), details.get("count", [])
        if len(kind) == len(count) == 1 and kind[0] in (1, 3) and count[0] >= 0:
            for target in item.get("affectedIds", ()):
                counters[target, kind[0]] = count[0]
    return entered, counters


def public_source(obj, objects):
    if obj.get("isFacedown"):
        return None
    if obj.get("type") == "GameObjectType_Ability":
        parent = objects.get(obj.get("parentId"))
        if not parent or parent.get("isFacedown") or parent.get("visibility") != "Visibility_Public":
            return None
        return parent.get("grpId")
    return obj.get("grpId")


def battlefield(a, obj, entered, counters, blocked, keywords, stats):
    kinds = obj.get("cardTypes", ())
    up = not obj.get("isTapped")
    land = "CardType_Land" in kinds
    if land:
        a[2] += 1
        a[7] += up
        a[34] += obj["instanceId"] in entered
    if "CardType_Creature" not in kinds:
        a[8] += not land
        return
    stats["creatures"] += 1
    if "uniqueAbilities" not in obj:
        stats["unknown_keyword_lists"] += 1
    kw = {keywords.get(z.get("grpId")) for z in obj.get("uniqueAbilities", ())}
    if "power" not in obj or "toughness" not in obj:
        stats["absent_power_or_toughness"] += 1
    power = max(number(obj.get("power", 0)), 0) * (2 if 10 in kw else 1)
    tough = max(number(obj.get("toughness", 0)), 0)
    flying = 0 in kw
    attacking = obj.get("attackState") in ("AttackState_Attacking", "AttackState_Declared")
    ready = up and (not obj.get("hasSummoningSickness") or 2 in kw) and 4 not in kw
    block = up and 11 not in kw
    a[3] += 1
    a[4] += power
    a[5] += tough
    a[6] += power * attacking
    a[14] += power * flying
    a[15] += power * (2 in kw)
    a[16] += power * (6 in kw)
    a[17] += power * (8 in kw)
    a[18] += 7 in kw
    a[19] += power * (flying or 14 in kw or 15 in kw)
    a[20] += power * up
    a[21] += power * ready
    a[22] += ready
    a[23] += block
    a[24] += block and (flying or 1 in kw)
    a[25] += attacking
    a[26] += number(obj.get("damage", 0))
    a[27] = max(a[27], power)
    a[28] = max(a[28], tough)
    a[29] += counters.get((obj["instanceId"], 1), 0)
    a[57] += 13 in kw
    a[58] += power * (14 in kw)
    a[59] += power * (attacking and obj["instanceId"] not in blocked
                      and obj.get("blockState") != "BlockState_Blocked")
    a[60] += power * block
    a[61] += tough * block
    a[62] += 3 in kw


def project(obs, seat, table, keywords, stats):
    """Return two static rows and six card lists, recording player first."""
    other = 3 - seat
    people = {p["systemSeatNumber"]:p for p in obs["players"]}
    objects = {o["instanceId"]:o for o in obs["gameObjects"]}
    zones = {(z["type"], z.get("ownerSeatId")):z for z in obs["zones"]}
    turn = obs["turnInfo"]
    step = STEPS.get(turn.get("step") or turn.get("phase"))
    if step is None or turn.get("activePlayer") not in (1, 2) or turn.get("turnNumber", 0) <= 0:
        raise Invalid("unknown_turn")
    if set(people) != {1,2} or any(p.get("status") != "PlayerStatus_InGame"
                                   or p.get("lifeTotal", 0) <= 0 for p in people.values()):
        raise Invalid("missing_or_terminal_player")
    if any(p.get("controllerSeatId", s) != s for s,p in people.items()):
        raise Invalid("controlled_player")
    own_hand = zones["ZoneType_Hand", seat]
    board = zones["ZoneType_Battlefield", None]
    stack = zones["ZoneType_Stack", None]
    entered, counters = annotations(obs)
    blocked = set()
    for ident in board.get("objectInstanceIds", ()):
        obj = objects[ident]
        info = obj.get("blockInfo", [])
        for block in (info if isinstance(info, list) else [info]):
            blocked.update(block.get("attackerIds", ()))
    groups = [[] for _ in range(6)]
    x = np.zeros((2,144), "<f4")
    for role, s in enumerate((seat,other)):
        p = people[s]
        a = x[role]
        a[0] = p["lifeTotal"]
        a[1] = zones["ZoneType_Hand", s]["objectCount"]
        a[9] = sum(unit.get("count", 0) for unit in p.get("manaPool", ()))
        a[10] = zones["ZoneType_Library", s]["objectCount"]
        a[11] = zones["ZoneType_Graveyard", s]["objectCount"]
        a[12] = counters.get((s,3), p.get("poisonCount", p.get("poisonCounters", 0)))
        a[31] = turn["activePlayer"] == s
        a[32] = role == 0
        a[33] = turn["turnNumber"]
        a[37] = a[0] <= 5
        a[38] = a[0] <= 10
        a[39] = a[10] <= 5
        a[43+step] = 1
    # An opponent's hand contributes its public count and the missing bit only.
    x[1,136] = x[1,1] > 0
    stats["opponent_hand_cards_redacted"] += int(x[1,1])
    for zone_index, zone in enumerate((board,stack,own_hand)):
        refs = zone.get("objectInstanceIds", [])
        if len(refs) != zone["objectCount"] or len(set(refs)) != len(refs):
            raise Invalid("incomplete_visible_zone")
        for ref in refs:
            obj = objects[ref]
            if obj["zoneId"] != zone["zoneId"]:
                raise Invalid("zone_mismatch")
            if zone_index == 2:
                if obj.get("ownerSeatId") != seat:
                    raise Invalid("unowned_hand")
                role = 0
            else:
                if obj.get("controllerSeatId") not in (1,2):
                    raise Invalid("unknown_controller")
                role = int(obj["controllerSeatId"] != seat)
                if obj.get("visibility") != "Visibility_Public" or zone.get("visibility") != "Visibility_Public":
                    raise Invalid("nonpublic_board_or_stack")
            a = x[role]
            if zone_index == 0:
                battlefield(a, obj, entered, counters, blocked, keywords, stats)
            if zone_index == 1:
                a[30] += 1
            gid = public_source(obj, objects)
            stats["object_references"] += 1
            if gid in (None, 3, 4):
                stats["no_public_source_or_face_down"] += 1
                continue
            if gid not in table:
                stats["unmapped_printing"] += 1
                continue
            card, row = table[gid]
            if card:
                groups[3 * role + zone_index].append(card)
            else:
                stats["unmapped_identity"] += 1
            if row is not None:
                start = 64 + 24 * zone_index
                a[start:start+24] += row
            else:
                stats["absent_static_traits"] += 1
    for i in range(2):
        a, enemy = x[i], x[1-i]
        a[13] = a[34] == 0
        a[40] = a[21] >= enemy[0] and enemy[23] == 0
        a[41] = a[14] >= enemy[0] and enemy[24] == 0
        a[42] = a[4] >= enemy[0]
        a[63] = a[59] >= enemy[0] and step in (7,8)
    np.clip(x, -100, 250, out=x)
    return x, groups


def opportunities(doc, stats):
    """Take only genuine, complete priority requests from a pre-action snapshot."""
    games = defaultdict(list)
    seen = set()
    for j,r in enumerate(doc["responses"]):
        require(r["index"] == j, "shifted native response")
        if r.get("response_type") != "ClientMessageType_PerformActionResp":
            continue
        stats["action_responses"] += 1
        q = r["quality"]
        seat = r.get("seat")
        if (seat not in (1,2) or r.get("administrative") or r.get("server_rejected") or
                r.get("server_rewound") or r.get("observation") is None or r.get("prompt") is None or
                not all(q.get(k) for k in ("has_response","prompt_present","recording_seat_known",
                                           "state_complete","state_id_matches"))):
            stats["incomplete_or_rejected"] += 1
            continue
        ob = doc["observations"][r["observation"]]
        prompt = doc["prompts"][r["prompt"]]
        info = ob.get("gameInfo", {})
        turn = ob.get("turnInfo", {})
        gid = r["game_number"]
        if (prompt.get("type") != "GREMessageType_ActionsAvailableReq" or
                not r.get("game_state_id") or prompt.get("gameStateId") != r["game_state_id"] or
                not ob.get("stateComplete") or ob.get("recordingSeat") != seat or
                seat not in prompt.get("systemSeatIds", ()) or
                turn.get("priorityPlayer") != seat or turn.get("decisionPlayer") != seat):
            stats["not_acting_priority"] += 1
            continue
        if (not r.get("match_id") or not gid or info.get("gameNumber") != gid or
                info.get("stage") != "GameStage_Play" or
                info.get("matchState") != "MatchState_GameInProgress" or
                sum(g.get("scope") == "MatchScope_Game" for g in info.get("results", ())) >= gid):
            stats["not_active_game"] += 1
            continue
        key = r["match_id"],gid
        marker = key,r["game_state_id"]
        if marker in seen:
            stats["duplicate_priority"] += 1
            continue
        seen.add(marker)
        games[key].append(j)
    return games


def balanced(indices):
    """Take temporal strata in the order the human saw the priority prompts."""
    count = min(len(indices), LIMIT)
    for i in range(count):
        yield indices[(2*i + 1)*len(indices)//(2*count)]


def batch(k):
    start = k * WIDTH
    end = min(N, start + WIDTH)
    name = f"batch-{k+1:02d}"
    folder = OUT / name
    file = LABELS / f"chunk-{k:05d}.npz"
    marker = file.with_suffix(".json")
    deadline = time.monotonic() + 3600
    while not marker.is_file():
        require(time.monotonic() < deadline, f"label chunk {k} unavailable")
        time.sleep(5)
    receipt = read(marker)
    require((receipt["start"],receipt["end"]) == (start,end) and receipt["manifest"] == SOURCE["labels"]
            and sha(file) == receipt["sha256"], f"invalid labels {k}")
    source = dict(SOURCE, label_sha=sha(marker))
    packed = folder / "packed"
    seal = folder / "packed.json"
    if seal.exists():
        info = read(seal)
        require(info["sources"] == source and
                all(sha(packed / (label+".npy")) == h for label,h in info["digests"].items()),
                f"batch {name} inputs or arrays changed")
        return name
    with np.load(file, allow_pickle=False) as label:
        score,game,seat = (label[key] for key in ("score","game","seat"))
    require(score.shape == game.shape == seat.shape == (OFFSETS[end]-OFFSETS[start],)
            and np.isin(score, [-1,0,1,2]).all(), "invalid score vector")
    vals, counts, meta, ids = [], [], [], array("H")
    stats = Counter()
    eligible = 0
    with ARCHIVE.open("rb") as archive:
        for i in range(start,end):
            archive.seek(int(BOUNDARIES[i]))
            b = archive.read(int(BOUNDARIES[i+1] - BOUNDARIES[i]))
            doc = loads(gzip.decompress(b))
            require(doc["schema"] == "arena-native-replays-v2" and
                    len(doc["responses"]) == OFFSETS[i+1]-OFFSETS[i], f"mismatched archive {i}")
            offset = int(OFFSETS[i] - OFFSETS[start])
            fold = int(SPLIT[i])
            games = opportunities(doc,stats)
            for (_,gid), candidates in games.items():
                stats["games_with_priority"] += 1
                valid = [j for j in candidates if score[offset+j] != 2]
                stats["unknown_label_or_after_result"] += len(candidates) - len(valid)
                stats["eligible_priorities"] += len(valid)
                if not valid:
                    continue
                require(len({int(score[offset+j]) for j in valid}) == 1, "score changed within game")
                previous = len(meta)
                for j in balanced(valid):
                    r = doc["responses"][j]
                    pos = offset+j
                    require(game[pos] == gid and seat[pos] == r["seat"], "label/observer mismatch")
                    ob = doc["observations"][r["observation"]]
                    try:
                        x,lists = project(ob,r["seat"],TABLE,KEYS,stats)
                    except Invalid as e:
                        stats[str(e)] += 1
                        continue
                    except KeyError as e:
                        stats["missing_field_" + str(e.args[0])] += 1
                        continue
                    require(not lists[5] and not x[1,112:136].any(), "opponent hand entered features")
                    require(max(map(len,lists)) < 65536, "excessive zone")
                    vals.append(x)
                    counts.append([len(z) for z in lists])
                    for z in lists:
                        ids.extend(z)
                    meta.append((i,j,int(seat[pos])-1,0,fold,int(score[pos])))
                    stats[f"rows_split_{fold}"] += 1
                    stats["rows_with_missing_hand"] += int(x[1,136])
                if len(meta) > previous:
                    eligible += 1
                    stats[f"games_split_{fold}"] += 1
            del doc
    x = np.asarray(vals, "<f4")
    info = np.asarray(meta, "<i8")
    counts = np.asarray(counts, "<u2")
    ids = np.asarray(ids, "<u2")
    require(len(x) and x.shape == (len(info),2,144) and np.isfinite(x).all()
            and ids.size == int(counts.sum()) and 0 < ids.min() <= ids.max() < 18264 and
            np.array_equal(info[:,4], SPLIT[info[:,0]]), "invalid packed arrays")
    train = x[info[:,4] < 8].astype(np.float64)
    require(len(train) and (info[:,4]==8).any() and (info[:,4]==9).any(), "empty split")
    packed.mkdir(parents=True, exist_ok=True)
    digests = {}
    for label, data in (("x",x),("info",info),("ids",ids),("counts",counts)):
        path = packed/(label+".npy")
        np.save(path, data, allow_pickle=False)
        digests[label] = sha(path)
    write(seal,dict(digests=digests, captures=end-start, start=start, end=end, rows=len(info),
                    games=eligible, n=2*len(train), ss=np.square(train).sum((0,1)).tolist(),
                    coverage=dict(stats), sources=source))
    return name


def main(mode):
    global SOURCE, TABLE, KEYS, BOUNDARIES, OFFSETS, SPLIT
    require(mode in ("pilot","all") and OUT.resolve() == Path(os.environ["RESULTS"]).resolve(),
            "wrong mode or directory")
    begin = time.monotonic()
    for f,digest in PIN.items():
        require(sha(f) == digest, f"changed source {f.name}")
    label = read(LABELS / "manifest.json")
    require(label["width"] == WIDTH and label["captures"] == N and label["unknown"] == 2,
            "label manifest")
    for key in ("offsets","split","group"):
        require(sha(LABELS / (key+".npy")) == label["files"][key], "changed response index or split")
    OFFSETS = np.load(LABELS / "offsets.npy", allow_pickle=False)
    SPLIT = np.load(LABELS / "split.npy", allow_pickle=False)
    require(len(SPLIT) == N and OFFSETS.shape == (N+1,) and OFFSETS[-1] == 10088204 and
            [np.count_nonzero(SPLIT==k) for k in (0,8,9)] == [119810,15032,15205], "corpus counts")
    SOURCE = dict(labels=sha(LABELS / "manifest.json"), extractor=sha(Path(__file__)),
                  archive=PIN[ARCHIVE], ledger=PIN[LEDGER], split=label["files"]["split"])
    TABLE,KEYS = feature_table(CONTROL,REFRESH / "encoder.json",REFRESH / "native/arena-card-map.json.gz")
    BOUNDARIES = np.zeros(N+1, dtype=np.int64)
    with gzip.open(LEDGER,"rb") as f:
        for i,record in enumerate(map(loads,f)):
            require(record["index"] == i and record["archive_offset"] == BOUNDARIES[i] and
                    record["records"] == OFFSETS[i+1]-OFFSETS[i], f"misaligned ledger {i}")
            BOUNDARIES[i+1] = BOUNDARIES[i] + record["archive_bytes"]
    require(BOUNDARIES[-1] == ARCHIVE.stat().st_size, "archive length")
    print(f"Verified {N} indexed captures and immutable sources in {time.monotonic()-begin:.1f}s", flush=True)
    total = Counter()
    index = dict(batches=[], digests={}, captures=0, rows=0, games=0, sources=SOURCE, coverage={},
                 max_priorities=LIMIT, full_hand_rows=0, mode=mode,
                 limitations=["No opposing hand identities, even if partially revealed.",
                              "Land entries count existing battlefield lands marked as entered this turn.",
                              "Spells cast and life lost this turn are unavailable and set to zero.",
                              "Abilities absent from the live keyword vocabulary are unrepresented."])
    jobs = 1 if mode == "pilot" else (N + WIDTH - 1)//WIDTH
    with ProcessPoolExecutor(max_workers=min(jobs,6), mp_context=mp.get_context("fork")) as pool:
        for name in pool.map(batch,range(jobs)):
            seal = OUT / name / "packed.json"
            report = read(seal)
            index["batches"].append(name)
            index["digests"][name] = sha(seal)
            total.update(report["coverage"])
            for key in ("captures","rows","games"):
                index[key] += report[key]
            print(f"Verified {name}: {index['captures']} captures, {index['rows']} rows, "
                  f"{time.monotonic()-begin:.1f}s", flush=True)
    index["coverage"] = dict(total)
    if mode == "all":
        require(index["captures"] == N, "incomplete value coverage")
    write(OUT / ("pilot.json" if mode == "pilot" else "index.json"),index)


if __name__ == "__main__":
    main(*sys.argv[1:])
