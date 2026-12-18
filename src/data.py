"""Download pinned match inputs and identify continuous pre-shot windows at 10 Hz."""
import csv
import gzip
import hashlib
import json
import math
import re
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REVISION = "4340d274572876239c154c90bc507a9b3250a656"
BASE = f"https://raw.githubusercontent.com/SkillCorner/opendata/{REVISION}"
MEDIA = f"https://media.githubusercontent.com/media/SkillCorner/opendata/{REVISION}"
TRANSITIONS = {"transition", "quick_break"}
RAW = ROOT / "data" / REVISION[:12]
FRAME_KEY = re.compile(rb'^\s*\{\s*"frame"\s*:\s*(\d+)')
TRAIN = [1874553, 1886347, 1899585, 1925299, 1927964, 1953632, 1959846, 1986691,
         1996436, 1996435, 2006229, 2006363]
VALID = [2007448, 2007721, 2010085, 2011166]
TEST = [2013725, 2015213, 2016236, 2017461]

# SHA-256 of the concatenated binary digests of the four files in acquisition order.
# Hash decompressed tracking bytes so gzip headers cannot affect verification.
MATCH_HASHES = {
    1874553: "6004cb97ed64293a47ed09a879c9d80bd53262df30529d960907aa9bdc67bddd",
    1886347: "9def18e42d9e17ca5d984594e217164355beba0ffab1850f998b7468b64383c8",
    1899585: "0f99664b27e994064982592d6e174dd130a6672f17781c0c9dce3adb030a6984",
    1925299: "46fcbb9154b621d7c666aeb24fdffab123f61aa03c789c30b0c326aa7faadd9d",
    1927964: "2525602151776c201a7ab335ba6410d0737de9d2806e5e87a93bd5c7cc8a328d",
    1953632: "ef9def1deac3ad8fa6dc9038149d63549a157b31df301e18240e011c5466b06d",
    1959846: "b23dbe189a615655a438210df2d705bffff491948e44c8df6fa96bfdabffa646",
    1986691: "a8b07367e2eb2d8fdfc9d0f30d6a77ac035d3e6e44e1109a93a0ca79ee30b5e3",
    1996436: "af8850d80d9dc2e5ecded9c19f5ab327f3a416f81476175688d43ef4741eb03e",
    1996435: "752f76bc1c9315c9368ac90a4a79fe84bf62e6a918d52838837465c3a9a1b185",
    2006229: "8d1a8067308a53f356159e48b27aa3cf4027a90a1e3a2dcd34849eaa1b7483dd",
    2006363: "1dee0a8ca173c92cc5ba5cd5efc4da34197f00846b9dba2a30a8c36ad24152fb",
    2007448: "944ce657d18084f6d5f6faff9bba347bda2729481f0825bd74f4ae0a96ba5870",
    2007721: "e20b8dc84d65ca9ebe1bc07b0e060398b9d3f06600f445be68706b0ca39fcbcc",
    2010085: "4b73692a652d4a70c742940ea762977a2a8acdd0052e48a2d3e0b8a111394945",
    2011166: "9b1886f6df115fe6e5b75caa8f70299d686f821b5d5a109ab13e1310c8d1c39d",
    2013725: "01f060891342512433d8314ccf738acc0d4881bd578778a1308f04b473371d98",
    2015213: "f7f715ff9302b4f009fccfef33875dc4f470222200c1e4183ee5ab1a1122f452",
    2016236: "783d24869d578f6a39b25381fda968a208fa9ee6e72d88aaa5beb15f06235b87",
    2017461: "9ea8c552bf47f5b4bcf3fdb79b5416619bbec2098856af0c69aacb52a401957a",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fetch(url, path, compress=False, expected_hash=None):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    for attempt in range(3):
        try:
            digest = hashlib.sha256()
            size = 0
            with urllib.request.urlopen(url, timeout=90) as response:
                expected_size = response.headers.get("Content-Length")
                opener = gzip.open if compress else open
                with opener(partial, "wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
            if expected_size and size != int(expected_size):
                raise ValueError(f"Incomplete response: {url}")
            if expected_hash and digest.hexdigest() != expected_hash:
                raise ValueError(f"SHA256 mismatch: {url}")
            partial.replace(path)
            return
        except Exception:
            partial.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def acquire(match_id):
    check(match_id in MATCH_HASHES, f"Unknown match {match_id}")
    folder = RAW / str(match_id)
    combined = hashlib.sha256()
    for suffix in ("match.json", "phases_of_play.csv", "dynamic_events.csv"):
        name = f"{match_id}_{suffix}"
        fetch(f"{BASE}/data/matches/{match_id}/{name}", folder / name)
        with (folder / name).open("rb") as f:
            combined.update(hashlib.file_digest(f, "sha256").digest())
    name = f"{match_id}_tracking_extrapolated.jsonl"
    path = folder / (name + ".gz")
    if not path.exists():
        with urllib.request.urlopen(f"{BASE}/data/matches/{match_id}/{name}") as f:
            pointer = f.read().decode()
        expected_hash = pointer.split("sha256:")[1].split()[0]
        fetch(f"{MEDIA}/data/matches/{match_id}/{name}", path, True, expected_hash)
    with gzip.open(path, "rb") as f:
        combined.update(hashlib.file_digest(f, "sha256").digest())
    check(combined.hexdigest() == MATCH_HASHES[match_id], f"Unexpected input bytes for {match_id}")
    return folder, path


def phases_with_possessions(rows):
    rows.sort(key=lambda r: int(r["frame_start"]))
    previous = None
    possession = -1
    for row in rows:
        row["start"] = int(row["frame_start"])
        row["end"] = int(row["frame_end"])
        row["team"] = int(row["team_in_possession_id"])
        if (previous is None or row["team"] != previous["team"] or
                row["period"] != previous["period"] or row["start"] > previous["end"] + 1):
            possession += 1
        row["possession_id"] = possession
        previous = row
    return rows


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def valid(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def observed(point):
    return point.get("is_detected") is True and valid(point["x"]) and valid(point["y"])


def tracking_frames(path, wanted):
    """Stream the whole compressed file, decoding only the required JSON objects."""
    frames = {}
    with gzip.open(path, "rb") as stream:
        for line in stream:
            key = FRAME_KEY.match(line)
            record = None if key else json.loads(line)
            n = int(key[1]) if key else record["frame"]
            if n in wanted:
                if n in frames:
                    raise ValueError(f"Duplicate frame {n} in {path}")
                row = record or json.loads(line)
                players = {p["player_id"]: p for p in row["player_data"]}
                if len(players) != len(row["player_data"]):
                    raise ValueError(f"Duplicate player at {path.name} frame {n}")
                frames[n] = (row, players)
    if frames.keys() != wanted:
        raise ValueError(f"{path.name}: missing {len(wanted - frames.keys())} official frames")
    return frames


def direct_xy(point):
    return point is not None and observed(point)


def event_signals(folder, mid, period):
    signals = defaultdict(list)
    with (folder / f"{mid}_dynamic_events.csv").open(newline="") as stream:
        for e in csv.DictReader(stream):
            if e["event_type"] != "player_possession" or int(e["period"]) != period:
                continue
            identity = (int(e["team_id"]), int(e["player_id"]))
            if e["is_player_possession_start_matched"] == "True":
                signals[int(e["frame_start"])].append(("touch", *identity))
            if e["is_player_possession_end_matched"] == "True":
                signals[int(e["frame_end"])].append((e["end_type"], *identity))
    return signals


@dataclass
class Clip:
    match: int
    phase: int
    period: int
    keeper: int
    sign: int
    pitch: np.ndarray
    teams: dict
    active: list
    attack: int


def visible(point, corners):
    if not corners or any(v is None or not np.isfinite(v) for v in corners.values()):
        return False
    xy = [(corners["x_"+s], corners["y_"+s])
          for s in ("top_left", "bottom_left", "bottom_right", "top_right")]
    x, y = point["x"], point["y"]
    cross = [(b-a)*(y-c)-(d-c)*(x-a) for (a,c),(b,d) in zip(xy, xy[1:]+xy[:1])]
    return (min(cross) >= 0 or max(cross) <= 0) and any(cross)


def match_data(folder, mid):
    base = folder / str(mid)
    meta = json.loads((base / f"{mid}_match.json").read_bytes())
    phases = phases_with_possessions(read_csv(base / f"{mid}_phases_of_play.csv"))
    check(len({p["index"] for p in phases}) == len(phases), f"Duplicate phase in {mid}")
    selected = [p for p in phases if p["team_in_possession_phase_type"] in TRANSITIONS]
    periods = {p["period"]: p["start_frame"] for p in meta["match_periods"]}
    wanted = {t for p in selected for t in range(max(periods[int(p["period"])], p["start"]-4),
                                                p["end"]+1)}
    tracks = tracking_frames(base / f"{mid}_tracking_extrapolated.jsonl.gz", wanted)
    return meta, phases, selected, tracks


def active(meta, t):
    return [p["id"] for p in meta["players"] if any(
        s["start_frame"] <= t <= s["end_frame"]
        for s in p["playing_time"].get("sequences", p["playing_time"]["by_period"]))]


def select(meta, phases, selected, tracks, folder, mid, split):
    """Rebuild all continuous strips before any simulation. History may cross halfway."""
    length, width = meta["pitch_length"], meta["pitch_width"]
    events = read_csv(folder / str(mid) / f"{mid}_dynamic_events.csv")
    shots = [e for e in events if e["event_type"] == "player_possession" and e["end_type"] == "shot"]
    check(len({e["event_id"] for e in shots}) == len(shots), f"Duplicate shot in {mid}")
    inventory, index = [], []
    for p in selected:
        per, team, pos = int(p["period"]), p["team"], p["possession_id"]
        sign = {"left_to_right": 1, "right_to_left": -1}[p["attacking_side"]]
        sides = {meta[k]["id"] for k in ("home_team", "away_team")}
        check(team in sides, f"Unknown attacking team in {mid}")
        defend, = sides - {team}
        keepers = {x["id"] for x in meta["players"] if x["team_id"] == defend
                   and x["player_role"]["acronym"] == "GK"}
        # Later shots matter only if the provider links them to this attack.
        last = max(q["end"] for q in phases if q["possession_id"] == pos)
        limit = last if p["team_possession_lead_to_shot"] == "True" else p["end"]
        shot = min((int(e["frame_end"]) for e in shots if int(e["team_id"]) == team
                    and int(e["period"]) == per and p["start"] <= int(e["frame_end"]) <= limit),
                   default=None)
        end = min(p["end"], shot-1) if shot else p["end"]
        info = dict(match_id=mid, phase_index=int(p["index"]), period=per, possession_id=pos,
                    phase_type=p["team_in_possession_phase_type"], split=split,
                    attacking_team_id=team, defending_team_id=defend, sign=sign,
                    official_start_frame=p["start"], official_end_frame=p["end"],
                    first_attack_shot_frame=shot, cutoff=end)
        counts = Counter()
        strips = []
        entry = prior = None
        history = 0
        for t in range(p["start"]-4, end+1):
            if t not in tracks or tracks[t][0]["period"] != per:
                check(t < p["start"], f"Period mismatch {mid}/{t}")
                continue
            frame, players = tracks[t]
            ball = frame["ball_data"]
            ids = keepers.intersection(active(meta, t))
            keeper = next(iter(ids)) if len(ids) == 1 else None
            gk = players.get(keeper)
            def inside(pt):
                return abs(pt["x"]) <= length/2 and abs(pt["y"]) <= width/2
            direct_ball = observed(ball)
            direct_gk = bool(gk and observed(gk))
            in_half = direct_ball and inside(ball) and sign*ball["x"] >= 0
            on_pitch = direct_gk and inside(gk) and sign*gk["x"] >= 0
            view = on_pitch and visible(gk, frame.get("image_corners_projection"))
            history = (history+1 if prior == keeper else 1) if direct_ball and inside(ball) and view else 0
            prior = keeper
            if t < p["start"]:
                continue
            if in_half and entry is None:
                entry = t
            for name, flag in dict(ticks=True, ball_missing=not direct_ball, keeper_missing=not direct_gk,
                                   keeper_ambiguous=keeper is None, ball_in_half=in_half,
                                   keeper_in_half=on_pitch, camera_failed=on_pitch and not view,
                                   joint=in_half and view, initialized=in_half and history >= 5).items():
                counts[name] += int(flag)
            if in_half and history >= 5:
                if strips and strips[-1][1] == t-1 and strips[-1][2] == keeper:
                    strips[-1][1] = t
                else:
                    strips.append([t, t, keeper])
        info["first_observed_ball_in_half_frame"] = entry
        retained = []
        for a,b,k in strips:
            if b-a >= 10:
                retained.append(dict(**info, keeper_id=k, history_start_frame=a-4, start_frame=a,
                                     end_frame=b, prediction_steps=b-a, primary_2s=int(b==end and b-a>=20),
                                     ends_immediately_before_shot=int(b+1==shot)))
        index.extend(retained)
        reason = ("no_half_entry" if entry is None else "no_joint_observation" if not counts["joint"]
                  else "no_history" if not strips else "under_10_steps" if not retained
                  else "extended_only" if not any(r["primary_2s"] for r in retained) else "primary")
        inventory.append(dict(**info, **counts, strips=len(strips), short_strips=len(strips)-len(retained),
                              clips=len(retained), selection=reason))
    return inventory, index


@dataclass
class Match:
    meta: dict
    tracks: dict
    signals: dict
    inventory: list
    clips: list


def load_match(mid):
    """Fetch one match on demand. Only development games are used in the notebook."""
    check(mid in TRAIN + VALID + TEST, f"Unknown match {mid}")
    folder, _ = acquire(mid)
    meta, phases, selected, tracks = match_data(RAW, mid)
    split = "train" if mid in TRAIN else "validation" if mid in VALID else "test"
    inventory, clips = select(meta, phases, selected, tracks, RAW, mid, split)
    signals = {p: event_signals(folder, mid, p) for p in {c["period"] for c in clips}}
    return Match(meta, tracks, signals, inventory, clips)


def select_transition(match, phase, start=None):
    """A phase may contain more than one continuous observation interval."""
    choices = [c for c in match.clips if c["phase_index"] == phase
               and (start is None or c["start_frame"] == start)]
    check(len(choices) == 1, f"Found {len(choices)} clips for phase {phase}. Check phase and start.")
    return choices[0]
