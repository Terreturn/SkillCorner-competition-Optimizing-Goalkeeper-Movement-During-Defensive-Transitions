"""Refit the selected V1.0 components from development matches only."""
import csv
import json
import math
from pathlib import Path
from tempfile import mkdtemp

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from . import decision, movement, scoring
from .data import (
    REVISION,
    ROOT,
    TRAIN,
    VALID,
    Clip,
    acquire,
    active,
    check,
    direct_xy,
    load_match,
    observed,
    read_csv,
    tracking_frames,
)

OFFSETS = (1, 3, 5, 8, 12, 15, 20)


def training_match(mid):
    folder, _ = acquire(mid)
    meta = json.loads((folder / f"{mid}_match.json").read_text())
    with (folder / f"{mid}_dynamic_events.csv").open(newline="") as stream:
        events = sorted(
            (e for e in csv.DictReader(stream) if e["event_type"] == "player_possession"),
            key=lambda e: (int(e["period"]), int(e["frame_start"])),
        )
    # Regular time samples for player motion; matched successful ground passes for ball error.
    anchors = [
        t
        for per in meta["match_periods"]
        for t in range(per["start_frame"] + 4, per["end_frame"] - max(OFFSETS), 200)
    ]
    windows = []
    for e, nxt in zip(events, events[1:]):
        f, end = int(e["frame_end"]), int(nxt["frame_start"])
        if (
            e["end_type"] == "pass"
            and e["pass_outcome"] == "successful"
            and e["is_player_possession_end_matched"] == "True"
            and e["period"] == nxt["period"]
            and nxt["start_type"] == "pass_reception"
            and nxt["is_player_possession_start_matched"] == "True"
            and e["player_targeted_id"] == nxt["player_id"]
            and end - f >= 9
        ):
            windows.append((f, int(e["player_id"])))
    wanted = {k for t in anchors for k in range(t - 4, t + max(OFFSETS) + 1)}
    wanted.update(k for f, _ in windows for k in range(f, f + 9))
    tracks = tracking_frames(folder / f"{mid}_tracking_extrapolated.jsonl.gz", wanted)
    X, y, speeds, state_errors = [], [], [], []
    for t in anchors:
        hist = [tracks[k] for k in range(t - 4, t + 1)]
        for pid in tracks[t][1]:
            points = decision.positions(hist, pid)
            if points is None:
                continue
            v, a = decision.motion(points)
            speed = np.linalg.norm(v)
            if speed > 12 or np.linalg.norm(a) > 20:
                continue
            speeds.append(speed)
            state_errors.append(np.linalg.norm(v - (points[-1] - points[0]) / 0.4))
            for dt in range(1, max(OFFSETS) + 1):
                q = tracks[t + dt][1].get(pid)
                if not q or not observed(q):
                    break
                if dt in OFFSETS:
                    delta = [q["x"], q["y"]] - points[-1]
                    if np.linalg.norm(delta) > 12 * dt / 10:
                        break
                    X.append(decision.features(delta, v, a))
                    y.append(dt / 10)
    errors, contacts = [], []
    for f, pid in windows:
        row, ps = tracks[f]
        ball, p = row["ball_data"], ps.get(pid)
        if p and observed(p) and observed(ball) and ball.get("z") is not None and 0 <= ball["z"] <= 0.5:
            contacts.append(np.hypot(p["x"] - ball["x"], p["y"] - ball["y"]))
        balls = [tracks[k][0]["ball_data"] for k in range(f + 1, f + 9)]
        if not all(b and observed(b) and b.get("z") is not None and 0 <= b["z"] <= 0.5 for b in balls):
            continue
        pts = np.array([[b["x"], b["y"]] for b in balls])
        before, after = (pts[4] - pts[2]) / 0.2, (pts[7] - pts[4]) / 0.3
        s, u = np.linalg.norm(before), np.linalg.norm(after)
        if min(s, u) >= 1:
            angle = np.arccos(np.clip(before @ after / (s * u), -1, 1))
            errors.append((abs(u / s - 1), angle))
    return np.asarray(X), np.asarray(y), speeds, state_errors, errors, contacts


def estimator():
    return HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.01,
        max_iter=100,
        max_leaf_nodes=15,
        min_samples_leaf=80,
        monotonic_cst=[1, 0, 0, 0, 0],
        learning_rate=0.1,
        early_stopping=False,
        random_state=42,
    )


def fit_arrival():
    batches = [training_match(mid) for mid in TRAIN]
    x, y, speeds, uncertainty, errors, contacts = map(np.concatenate, zip(*batches))
    params = dict(
        reach=float(np.quantile(contacts, 0.25)),
        speed_limit=float(np.quantile(speeds, 0.995)),
        velocity_error=float(np.quantile(uncertainty, 0.90)),
        speed_error=float(np.quantile(errors[:, 0], 0.90)),
        angle_error=float(np.quantile(errors[:, 1], 0.90)),
    )
    check(len(y) == 211527, "Unexpected number of arrival samples")
    return dict(model=estimator().fit(x, y), record=dict(
        training_matches=TRAIN, revision=REVISION, motion_rows=len(y), **params))


# Historical Wait sample selection from v3a_assembly_01. Values are the number
# of steps excluded at each end (initial braking, Go or early contact).
# Other primary clips contribute every step. No player positions are stored.
WAIT_TRIMS = {
    (1874553, 153): (13, 12),
    (1874553, 406): (1, 0),
    (1886347, 377): (2, 0),
    (1925299, 4): (3, 0),
    (1925299, 87): (2, 0),
    (1925299, 147): (11, 0),
    (1927964, 287): (3, 0),
    (1927964, 376): (3, 0),
    (1927964, 385): (13, 0),
    (1953632, 214): (13, 0),
    (1953632, 361): (1, 0),
    (1959846, 105): (21, 0),
    (1986691, 186): (5, 0),
    (1986691, 251): (5, 0),
    (1996436, 126): (7, 0),
    (1996435, 203): (11, 0),
    (1996435, 418): (10, 0),
    (2006229, 64): (23, 0),
    (2006363, 128): (2, 1),
}


def fit_depth(x, depths, weights):
    """One linear spline per quantile, giving each training clip equal total weight."""
    params = []
    for q in movement.QUANTILES:
        reg = QuantileRegressor(quantile=q, alpha=.001, solver="highs")
        reg.fit(np.asarray(x)[:, 1:], depths, sample_weight=weights)
        params.append(np.r_[reg.intercept_, reg.coef_])
    return np.stack(params)


def depth_samples(match, arrival):
    """Replay ball control labels. The depth targets come from recorded training positions."""
    meta = match.meta
    teams = {p["id"]: p["team_id"] for p in meta["players"]}
    pitch = np.array([meta["pitch_length"], meta["pitch_width"]])
    origin = np.array([pitch[0] / 2, 0.])
    for c in match.clips:
        if not c["primary_2s"]:
            continue
        check(c["match_id"] in TRAIN, "Depth fit requires training matches")
        left, right = WAIT_TRIMS.get((c["match_id"], c["phase_index"]), (0, 0))
        first, last = c["start_frame"] + left, c["end_frame"] - right
        clip = Clip(c["match_id"], c["phase_index"], c["period"], c["keeper_id"], c["sign"],
                    pitch, teams, active(meta, c["start_frame"]), c["attacking_team_id"])
        play = decision.Play()
        for t in range(c["official_start_frame"], last):
            hist = [match.tracks[i] for i in range(t-4, t+1) if i in match.tracks]
            play.update(clip, hist, match.signals[clip.period].get(t, ()))
            if t < first:
                continue
            keeper = decision.positions(hist, clip.keeper) * clip.sign - origin
            state = keeper[-1], *decision.motion(keeper)
            controlled = decision.assess(clip, play, hist, state, arrival).carrier is not None
            balls = [fr["ball_data"] for fr, _ in hist[-4:]]
            ball = clip.sign * np.array([balls[-1]["x"], balls[-1]["y"]]) - origin
            velocity = clip.sign * scoring.planar_velocity(balls)
            yield movement.features(ball, velocity, controlled), -keeper[-1, 0], 1 / (last - first)


# Goal flags reconciled with SkillCorner scorers, restarts and adjacent events.
ADDED_GOALS = {(1886347, "8_929"), (1925299, "8_790")}
OWN_GOALS = {(1899585, "8_295")}
RAYS = (96, .75, .45, .40)


def shot_samples(mid):
    """Open-play shots with direct observations and a plausible pre-contact gap."""
    check(mid in TRAIN + VALID, "Shot fitting uses development matches only")
    folder, trace = acquire(mid)
    meta = json.loads((folder / f"{mid}_match.json").read_text())
    roster = {p["id"]: p for p in meta["players"]}
    phases = read_csv(folder / f"{mid}_phases_of_play.csv")
    events = read_csv(folder / f"{mid}_dynamic_events.csv")
    shots = sorted((e for e in events if e["event_type"] == "player_possession"
                    and e["end_type"] == "shot" and e["is_player_possession_end_matched"] == "True"),
                   key=lambda e: int(e["frame_start"]))
    starts = {p["period"]: p["start_frame"] for p in meta["match_periods"]}
    wanted = {i for e in shots for i in range(int(e["frame_end"])-4, int(e["frame_end"]))
              if i >= starts[int(e["period"])]}
    frames = tracking_frames(trace, wanted)
    for e in shots:
        key = mid, e["event_id"]
        team, shooter = int(e["team_id"]), int(e["player_id"])
        f, period = int(e["frame_end"]), int(e["period"])
        phases_at_shot = [p for p in phases if int(p["team_in_possession_id"]) == team
                          and int(p["period"]) == period and int(p["frame_start"]) <= f <= int(p["frame_end"])]
        if key in OWN_GOALS or len(phases_at_shot) != 1 or phases_at_shot[0]["team_in_possession_phase_type"] == "set_play":
            continue
        check(phases_at_shot[0]["attacking_side"] == e["attacking_side"], f"Direction mismatch {key}")
        sign = {"left_to_right": 1, "right_to_left": -1}[e["attacking_side"]]
        hist = [frames[i] for i in range(f-4, f) if i >= starts[period]]
        if not hist:
            continue
        balls = [fr["ball_data"] for fr, _ in hist]
        players = hist[-1][1]
        carrier = [ps.get(shooter) for _, ps in hist]
        if not direct_xy(balls[-1]) or not direct_xy(carrier[-1]):
            continue
        visible = [i for i in active(meta, f-1) if roster[i]["team_id"] != team and direct_xy(players.get(i))]
        keepers = [i for i in visible if roster[i]["player_role"]["acronym"] == "GK"]
        if len(keepers) != 1:
            continue
        keeper, = keepers
        gap = math.hypot(balls[-1]["x"]-carrier[-1]["x"], balls[-1]["y"]-carrier[-1]["y"])
        if gap > 3:
            continue
        if len(hist) >= 2 and direct_xy(balls[-2]) and direct_xy(carrier[-2]):
            old = math.hypot(balls[-2]["x"]-carrier[-2]["x"], balls[-2]["y"]-carrier[-2]["y"])
            if old <= 1.5 < gap and gap - old > .75:
                continue

        def xy(point, sign=sign):
            return np.array([sign * point["x"] - meta["pitch_length"]/2, sign * point["y"]])

        ball = xy(balls[-1])
        if ball[0] >= 0:
            continue
        defenders = np.array([xy(players[i]) for i in sorted(visible) if i != keeper]).reshape(-1, 2)
        scene = scoring.Scene(ball, xy(players[keeper]), xy(carrier[-1]), defenders,
                              shooter_speed=np.linalg.norm(scoring.planar_velocity(carrier)),
                              ball_speed=np.linalg.norm(scoring.planar_velocity(balls)))
        goal = e["game_interruption_after"] == "goal_for" or key in ADDED_GOALS
        yield scoring.features(scene, setting=RAYS), int(goal)


def fit_xg():
    """Refit the chosen logistic scorer and both fallbacks after feature selection."""
    rows, goals = zip(*(row for mid in TRAIN + VALID for row in shot_samples(mid)))
    check((len(goals), sum(goals)) == (245, 23), "Unexpected reviewed shot sample")
    base = ["distance", "angle", "relative", "perpendicular"]
    variants = {"sides": ["near", "far"], "joint_open": ["remaining"],
                "joint_open_speed": ["remaining", "shooter_speed", "ball_speed"]}
    pipelines = {}
    for name, extra in variants.items():
        columns = base + extra
        x = np.array([[row[k][0] for k in columns] for row in rows])
        log_distance = ColumnTransformer([("log_distance", FunctionTransformer(np.log), [0])],
                                         remainder="passthrough")
        fit = make_pipeline(log_distance, StandardScaler(), LogisticRegression(C=.03, random_state=2026))
        pipelines[name] = dict(estimator=fit.fit(x, goals), columns=columns, rays=RAYS)
    return dict(selected="joint_open_speed", keeper_only="sides", position_only="joint_open",
                pipelines=pipelines)


def train_models():
    """Rebuild the three fitted components without reading or replacing release weights."""
    with threadpool_limits(limits=1):
        print("Fitting arrival times on 12 training matches...")
        arrival = fit_arrival()
        print("Fitting keeper depth on primary training windows...")
        samples = [row for mid in TRAIN for row in depth_samples(load_match(mid), arrival)]
        check(len(samples) == 3658, "Unexpected Wait training sample")
        depth = fit_depth(*zip(*samples))
        print("Refitting the xG diagnostic on 16 development matches...")
        scorer = fit_xg()
    folder = ROOT / "outputs"
    folder.mkdir(exist_ok=True)
    run = Path(mkdtemp(prefix="training_", dir=folder))
    joblib.dump((scorer, arrival, depth), run / "components.joblib", compress=3)
    print(f"Saved separate training output in {run.relative_to(ROOT)}")
    return scorer, arrival, depth
