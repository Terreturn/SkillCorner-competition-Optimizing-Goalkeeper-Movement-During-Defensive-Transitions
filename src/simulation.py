"""Causal replay of a single keeper against a recorded attack."""
import hashlib
import json
from dataclasses import dataclass

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from . import movement
from .data import (
    REVISION,
    ROOT,
    TEST,
    TRAIN,
    VALID,
    Clip,
    active,
    check,
    direct_xy,
    observed,
    valid,
)
from .decision import Play, assess, decide, forecast, motion, positions
from .scoring import Scene, planar_velocity

PARAMETERS_HASH = "ba6acaf68545a78ad893a9b90bac4f0e3314f2bdf7d843f5c857928a111a272c"


def load_models():
    """Verify both fitted bundles and the median depth model before inference."""
    folder = ROOT / "models"
    raw = (folder / "parameters.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == PARAMETERS_HASH, "Unexpected parameter manifest")
    spec = json.loads(raw)
    fit = spec["depth_fit"]
    check(spec["version"] == "V1.0" and spec["revision"] == REVISION
          and spec["split"] == dict(train=TRAIN, valid=VALID, test=TEST)
          and set(fit["matches"]) == set(TRAIN)
          and tuple(fit["quantiles"]) == movement.QUANTILES, "Incompatible model or split")
    def load(name):
        path = folder / name
        check(hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"][name],
              f"Checksum mismatch for {name}")
        return joblib.load(path)
    return load("xg.joblib"), load("arrival.joblib"), np.asarray(fit["coefficients"], dtype=float)


@dataclass
class Frame:
    tick: int
    scene: Scene | None
    history: np.ndarray
    ball_velocity: np.ndarray
    height: float | None
    players: np.ndarray
    ball_history: np.ndarray

    @property
    def ball(self):
        return self.scene.ball if self.scene is not None else self.ball_history[-1]


def make_frame(clip, row, carrier, history, *, keeper_history=None):
    """Build Wait inputs or contact geometry from five consecutive observations."""
    tick = int(row["frame"])
    if row.get("decision", "") not in ("Wait", "") or row.get("status") == "closed":
        raise ValueError("Cannot route another decision or closed play through Wait")
    if [fr["frame"] for fr, _ in history] != list(range(tick - 4, tick + 1)):
        raise ValueError("Expected five consecutive ticks through the current frame")
    if any(fr["period"] != clip.period for fr, _ in history):
        raise ValueError(f"Period mismatch at {clip.match}/{tick}")
    def xy(point):
        return np.array([clip.sign * point["x"] - clip.pitch[0] / 2, clip.sign * point["y"]])

    balls = [fr["ball_data"] for fr, _ in history]
    if keeper_history is None:
        keepers = [ps.get(clip.keeper) for _, ps in history]
        if not all(direct_xy(p) for p in keepers):
            raise ValueError(f"Missing direct keeper history at {clip.match}/{tick}")
        track = np.array([xy(p) for p in keepers])
    else:
        track = np.asarray(keeper_history, dtype=float)
        if track.shape != (5, 2) or not np.isfinite(track).all():
            raise ValueError("Expected five validated goal-relative keeper positions")
    height = balls[-1].get("z")
    if not all(direct_xy(p) for p in balls) or (carrier is not None and not valid(height)):
        raise ValueError(f"Missing direct Wait history at {clip.match}/{tick}")
    if (abs(balls[-1]["x"]) > clip.pitch[0] / 2
                        or abs(balls[-1]["y"]) > clip.pitch[1] / 2):
        raise ValueError(f"Ball outside the pitch at {clip.match}/{tick}")
    players, defenders = [], []
    shooter = None
    for pid in clip.active:
        if pid == clip.keeper:
            continue
        points = [ps.get(pid) for _, ps in history[-4:]]
        pt = points[-1]
        present = bool(pt and valid(pt["x"]) and valid(pt["y"]))
        pos = xy(pt) if present else np.full(2, np.nan)
        vel = clip.sign * planar_velocity(points)
        attack = clip.teams[pid] == clip.attack
        players.append([*pos, *vel, attack, pid == carrier, present, direct_xy(pt),
                        np.isfinite(vel).all()])
        if not attack and direct_xy(pt):
            defenders.append(pos)
        if pid == carrier and direct_xy(pt) and attack:
            shooter = pos
            shooter_speed = np.linalg.norm(vel)
    bv = clip.sign * planar_velocity(balls[-4:])
    ball_history = np.array([xy(b) for b in balls[-4:]])
    if carrier is None:
        return Frame(tick, None, track, bv, height, np.array(players, dtype=float).reshape(-1, 9),
                     ball_history)
    if shooter is None:
        raise ValueError(f"Missing carrier at {clip.match}/{tick}")
    scene = Scene(xy(balls[-1]), track[-1], shooter, np.array(defenders).reshape(-1, 2),
                  velocity=tuple((track[-1] - track[2]) / .2),
                  ball_speed=np.linalg.norm(bv), shooter_speed=shooter_speed)
    return Frame(tick, scene, track, bv, height, np.array(players, dtype=float), ball_history)


@dataclass
class Memory:
    opportunity: str = ""
    triggered: bool = False
    pending: bool = False
    previous: str = ""
    intent: str = ""

    def record(self, clip, tick, result):
        # Keep intent across consecutive gaps, independently of Go confirmation.
        if result.available or result.status == "closed" or result.reason == "ball_history_missing":
            self.intent = result.decision
        if result.available and not self.opportunity:
            self.opportunity = f"{clip.match}-{clip.period}-{clip.keeper}-{tick}"
        first = result.decision == "Go" and not self.triggered
        entry = result.decision == "Go" and self.previous != "Go"
        self.triggered |= first
        self.previous = result.decision
        self.pending = result.reason == "keeper_priority_pending"
        return dict(opportunity_id=self.opportunity, first_trigger=int(first), go_entry=int(entry),
                    inherited_decision=self.intent if not result.decision else "")


def step(clip, history, play, memory, keeper_history, velocity, previous, models, *,
         wait_policy):
    """Choose the current action without accessing future observations or moving the keeper."""
    scorer, bundle, wait_params = models
    reach = bundle["record"]["reach"]
    tick = history[-1][0]["frame"]
    p = keeper_history[-1]
    state = p, velocity, previous
    scene = assess(clip, play, history, state, bundle)
    result = decide(scene, state, clip.pitch, reach, pending=memory.pending,
                    continuing=memory.previous == "Go")
    row = dict(match_id=clip.match, phase_index=clip.phase, period=clip.period,
               keeper_id=clip.keeper, frame=tick, clock=history[-1][0]["timestamp"],
               situation=play.kind, carrier=scene.carrier, status=result.status,
               available=int(result.available), decision=result.decision, reason=result.reason,
               **memory.record(clip, tick, result), safe_cover=result.safe_cover,
               paths_checked=result.paths_checked, mpc_status=result.mpc_status,
               lead_s=result.lead, defender_lead_s=result.defender_lead, required_s=result.required,
               x=p[0], y=p[1], vx=velocity[0], vy=velocity[1],
               previous_ax=previous[0], previous_ay=previous[1], branch="", fallback=0, stop="")
    if scene.outcomes:
        times, horizon = scene.outcomes[0][:2]
        for name, t in zip(("keeper_tta", "attacker", "defender"), times):
            row[name + "_s"] = min(t, horizon)
            row[name + "_kind"] = "contact" if np.isfinite(t) else "beyond_path"
    if result.status == "closed":
        row["stop"] = result.reason
        return row, None
    if result.decision == "Go":
        plan = result.plan
        row.update(branch="MPC", plan_s=plan.time, target_x=plan.point[0], target_y=plan.point[1],
                   contact_vx=plan.keeper_velocity[0], contact_vy=plan.keeper_velocity[1],
                   relative_vx=plan.relative_velocity[0], relative_vy=plan.relative_velocity[1])
        return row, plan.first_action
    if memory.intent == "Wait":
        frame = make_frame(clip, row, scene.carrier, history, keeper_history=keeper_history)
        path = scene.paths[0] if scene.paths else None
        if scene.carrier is None and path is None:
            # An early evidence check can precede the race forecast.
            _, paths = forecast(positions(history, None), clip.sign, clip.pitch, bundle["record"])
            path = paths[0]
        action, info = wait_policy(frame, velocity, clip.pitch, reach, wait_params,
                                   path, scorer)
        row.update(branch=info["branch"],
                   fallback=int(not result.available),
                   xg=info["xg"], override=int(info.get("override", False)))
        if "band" in info:
            row.update(depth_p10=info["band"][0], depth_p50=info["band"][1],
                       depth_p90=info["band"][2], projection_brake=int(info["brake_fallback"]))
        if action is None:
            row["stop"] = info["reason"]
        return row, action

    # A cold start or a Go intent without a freshly approved plan cannot authorize a rush.
    action = movement.brake(velocity)
    if result.reason == "ball_history_missing" or not movement.safe_update(p, velocity, action, clip.pitch):
        row["stop"] = "no_safe_fallback"
        return row, None
    row.update(branch="brake", fallback=1)
    return row, action


def rollout(clip, tracks, signals, phase_start, start, end, models):
    """Run [start, end) after causal event warm-up. The endpoint is a contact check only."""
    if not phase_start <= start < end:
        raise ValueError("Invalid clip interval")
    wait_policy = movement.make_policy()
    play, memory = Play(), Memory()
    for t in range(phase_start, start):
        prefix = [tracks[n] for n in range(t - 4, t + 1) if n in tracks]
        play.update(clip, prefix, signals.get(t, ()))
    init = [tracks[t] for t in range(start - 4, start + 1)]
    keeper = positions(init, clip.keeper)
    balls = positions(init, None)
    if (keeper is None or balls is None or any(fr["period"] != clip.period for fr, _ in init)
            or np.any(abs(keeper) > clip.pitch / 2) or np.any(abs(balls) > clip.pitch / 2)):
        raise ValueError(f"Invalid initialization at {clip.match}/{start}")
    kh = keeper * clip.sign - [clip.pitch[0] / 2, 0.]
    v, previous = motion(kh)
    if np.linalg.norm(v) > 12 or np.linalg.norm(previous) > 20:
        raise ValueError(f"Unreliable keeper motion at {clip.match}/{start}")
    reach = models[1]["record"]["reach"]
    rows = []
    for t in range(start, end):
        hist = [tracks[n] for n in range(t - 4, t + 1)]
        if any(fr["period"] != clip.period or fr["frame"] != t - 4 + j
               for j, (fr, _) in enumerate(hist)):
            raise ValueError(f"Non-contiguous history at {clip.match}/{t}")
        if play.update(clip, hist, signals.get(t, ())):
            # A pass resets the race, but the keeper can still protect the goal.
            memory = Memory(intent="Wait" if memory.intent == "Wait" else "")
        row, action = step(clip, hist, play, memory, kh, v, previous, models, wait_policy=wait_policy)
        rows.append(row)
        if action is None:
            break
        if not np.isfinite(action).all():
            raise ValueError("Nonfinite action")
        p = kh[-1]
        current = make_frame(clip, {"frame": t}, None, hist, keeper_history=kh)
        hit = movement.contact(current, current, p, p, reach, 0.)
        if hit:
            row["stop"] = hit
            break
        q, w = movement.advance(p, v, action)
        kh = np.vstack((kh[1:], q))
        row.update(ax=action[0], ay=action[1], next_x=q[0], next_y=q[1], next_vx=w[0], next_vy=w[1])
        # Only now consult the observed endpoint. Never reuse the recorded keeper.
        nxt = tracks[t + 1]
        ball = nxt[0]["ball_data"]
        if not observed(ball) or np.any(abs(np.array([ball["x"], ball["y"]])) > clip.pitch / 2):
            row["stop"] = "ball_out" if observed(ball) else "tracking_gap"
            break
        target = make_frame(clip, {"frame": t + 1}, None, hist[1:] + [nxt],
                            keeper_history=kh)
        hit = movement.contact(current, target, p, q, reach, np.linalg.norm(action) * movement.DT**2 / 8)
        if hit:
            row["stop"] = hit
            break
        v, previous = w, action
    return rows


def simulate(match, window, models):
    """Initialize once from five observations. Attach labels only after the rollout."""
    meta = match.meta
    start, end = window["start_frame"], window["end_frame"]
    lineup = active(meta, start)
    check(window in match.clips and window["keeper_id"] in lineup and
          all(active(meta, t) == lineup for t in range(start + 1, end + 1)),
          f"Invalid window or lineup change at {start}")
    teams = {p["id"]: p["team_id"] for p in meta["players"]}
    pitch = np.array([meta["pitch_length"], meta["pitch_width"]])
    clip = Clip(window["match_id"], window["phase_index"], window["period"],
                window["keeper_id"], window["sign"], pitch, teams, lineup, window["attacking_team_id"])
    with threadpool_limits(limits=1):
        rows = rollout(clip, match.tracks, match.signals[clip.period],
                       window["official_start_frame"], start, end, models)
    for row in rows:
        row.update(clip_start=start, primary=window["primary_2s"], split=window["split"],
                   steps=window["prediction_steps"], possession_id=window["possession_id"])
    return clip, rows
