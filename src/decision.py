"""Recognize play, forecast ball paths and check whether the keeper can safely arrive first."""
import math
from dataclasses import dataclass

import numpy as np

from . import movement as mpc
from .data import observed

HORIZON = 1.5
BASE_MARGIN = 0.3
EXPOSURE_EXTRA = 0.1
CONTROL_RADIUS = 1.5
CONDITIONAL_RADIUS = 2.5
MAX_GAP_GROWTH = 0.5  # Metres over two ticks.


def positions(history, pid):
    points = [r["ball_data"] if pid is None else ps.get(pid) for r, ps in history]
    if len(points) != 5 or not all(p and observed(p) for p in points):
        return None
    return np.array([[p["x"], p["y"]] for p in points])


def motion(points):
    v = (points[-1] - points[2]) / 0.2
    a = (v - (points[2] - points[0]) / 0.2) / 0.2
    return v, a


def features(delta, velocity, accel, reach=0):
    distance = np.linalg.norm(delta, axis=-1)
    unit = delta / np.maximum(distance[..., None], 1e-9)
    across = np.stack((-unit[..., 1], unit[..., 0]), axis=-1)
    return np.stack(
        (
            np.maximum(distance - reach, 0),
            (velocity * unit).sum(-1),
            abs((velocity * across).sum(-1)),
            (accel * unit).sum(-1),
            abs((accel * across).sum(-1)),
        ),
        axis=-1,
    )


def ball_paths(ball, velocity, pitch, params, horizon):
    offsets = np.arange(round(horizon * 10) + 1) / 10
    for speed, angle in [(1, 0)] + [
        (1 + s * params["speed_error"], a * params["angle_error"]) for s in (-1, 1) for a in (-1, 1)
    ]:
        c, s = math.cos(angle), math.sin(angle)
        direction = np.array([[c, -s], [s, c]]) @ velocity
        points = ball + offsets[:, None] * max(0, speed) * direction
        inside = np.all(abs(points) <= pitch / 2, axis=1)
        yield points[inside], offsets[inside]


def race(model, params, states, sides, plausible, pitch):
    """Compare contact times on each path with nominal and adverse initial velocities."""
    position, vel, acc = np.moveaxis(np.array(states), 1, 0)
    sides = np.asarray(sides)  # 0 keeper, 1 attackers, 2 outfield defenders
    reach = params["reach"]
    batches, details = [], []
    for pp, tt in plausible:
        delta = pp[None, :, :] - position[:, None, :]
        dist = np.linalg.norm(delta, axis=-1)
        data = features(delta, vel[:, None, :], acc[:, None, :], reach)
        for adverse in (0, 1, -1):
            f = data.copy()
            if adverse:
                # Penalize the keeper and speed up challengers in the direction of contact.
                f[..., 1] += (
                    np.where(sides == 0, -1, np.where(sides == 1, 1, adverse))[:, None]
                    * params["velocity_error"]
                )
            batches.append(f.reshape(-1, 5))
            details.append((pp, tt, dist))
    predictions = model.predict(np.vstack(batches))
    offset = 0
    outcomes = []
    for pp, tt, dist in details:
        count = dist.size
        travel = predictions[offset : offset + count].reshape(dist.shape)
        offset += count
        feasible = (dist <= reach) | (
            (travel <= tt + 1e-9) & (dist <= reach + params["speed_limit"] * tt)
        )
        arrival = np.where(feasible, tt, np.inf).min(axis=1)
        contacts = [arrival[sides == side].min(initial=np.inf) for side in (0, 1, 2)]
        defender_index = next(
            (
                i
                for i in np.flatnonzero(sides == 2)
                if np.isfinite(arrival[i]) and arrival[i] == contacts[2]
            ),
            None,
        )
        tk, ta, td = contacts
        horizon = tt[-1]
        lead = min(ta, horizon) - tk if not np.isfinite(ta) else ta - tk
        # With a censored defender or attacker, require a demonstrable clearance margin.
        defender_safe = np.isfinite(td) and min(ta, horizon) - td > BASE_MARGIN
        if defender_safe:
            contact = pp[round(td * 10)]
            # Three metres of clearance lane away from goal, at estimated contact time.
            away = contact - np.array([pitch[0] / 2, 0.0])
            away /= max(np.linalg.norm(away), 1e-6)
            runners = position[sides == 1] + td * vel[sides == 1] - contact
            along = np.clip(runners @ away, 0, 3)
            defender_safe = np.linalg.norm(runners - along[:, None] * away, axis=1).min() > 2 * reach
        touch = pp[-1 if not np.isfinite(ta) else round(ta * 10)]
        goal = np.array([pitch[0] / 2, 0.0])
        line = goal - touch
        cover = position[sides == 2] - touch
        along = (cover @ line) / max(line @ line, 1e-6)
        in_lane = (
            (along > 0) & (along < 1) & (np.linalg.norm(cover - along[:, None] * line, axis=1) <= 2)
        )
        outcomes.append(
            (contacts, horizon, pp, lead, defender_index if defender_safe else None, not in_lane.any())
        )
    return outcomes


def conditional_control(hist, actor):
    """Check the outer band for an already identified attacking carrier."""
    track_id = hist[-1][0]["possession"]["player_id"]
    if track_id not in (None, actor) or len(hist) < 3:
        return False
    gaps = []
    for frame, players in hist[-3:]:
        player, ball = players.get(actor), frame["ball_data"]
        if not player or not observed(player) or not observed(ball):
            return False
        gaps.append(math.hypot(player["x"] - ball["x"], player["y"] - ball["y"]))
    return (CONTROL_RADIUS < gaps[-1] <= CONDITIONAL_RADIUS
            and gaps[-1] - gaps[0] <= MAX_GAP_GROWTH)


@dataclass
class Play:
    kind: str = "unknown"
    actor: int | None = None
    release: int | None = None
    closed: str = ""

    def update(self, clip, hist, events):
        """Consume matched events only when their tick arrives. Signal a new opportunity."""
        fr = hist[-1][0]
        if self.closed == "shot":
            return False
        fresh = False
        for event, team, pid in events:
            if event == "touch":
                self.kind, self.actor, self.release = "control", pid, None
                self.closed = "" if team == clip.attack else "defensive_touch"
                fresh = True
        for event, team, pid in events:
            if team != clip.attack or event == "touch":
                continue
            if event == "shot":
                self.closed = "shot"
                return True
            if event in ("pass", "clearance", "possession_loss"):
                self.kind = "loose_touch" if event == "possession_loss" else "ground_pass"
                self.actor, self.release = pid, fr["frame"]
            else:
                self.kind = "unknown"
            fresh = True
        if self.closed or self.kind not in ("unknown", "control"):
            return fresh
        tracked = fr["possession"]["player_id"]
        if self.actor is None and clip.teams.get(tracked) == clip.attack:
            self.actor, self.kind = tracked, "control"
        if self.actor is not None:
            pos, balls = positions(hist, self.actor), positions(hist, None)
            if pos is not None and balls is not None:
                gaps = np.linalg.norm(pos - balls, axis=1)
                if (min(gaps[:-1]) <= CONTROL_RADIUS < gaps[-1]
                        and gaps[-1] - gaps[-3] > MAX_GAP_GROWTH):
                    self.kind, self.release = "loose_touch", None
                    fresh = True
        return fresh


@dataclass
class Scene:
    status: str
    reason: str
    carrier: int | None = None
    paths: tuple = ()
    outcomes: tuple = ()


def forecast(positions, sign, pitch, params):
    """Five shared 10 Hz paths in native metres relative to the defended goal."""
    origin = np.array([pitch[0] / 2, 0.])
    velocity = motion(positions)[0] * sign
    paths = tuple((pp - origin, tt) for pp, tt in ball_paths(
        positions[-1] * sign, velocity, pitch, params, HORIZON))
    return velocity, paths


def assess(clip, play, hist, state, bundle):
    """Read only current and trailing observations. Use simulated keeper geometry."""
    if play.closed:
        return Scene("closed", play.closed)
    fr, players = hist[-1]
    balls = positions(hist, None)
    if balls is None:
        return Scene("unavailable", "ball_history_missing")
    if np.any(abs(balls[-1]) > clip.pitch / 2):
        return Scene("closed", "ball_out")
    params = bundle["record"]
    actor = play.actor
    point = players.get(actor)
    control = ""
    if (actor in clip.active and clip.teams[actor] == clip.attack and point
            and observed(point)):
        gap = np.linalg.norm(balls[-1] - [point["x"], point["y"]])
        if gap <= params["reach"] or (play.kind == "control" and gap <= CONTROL_RADIUS):
            control = "attacker_can_play_now"
        elif play.kind == "control" and conditional_control(hist, actor):
            control = "conditional_control"
    heights = [r["ball_data"].get("z") for r, _ in hist[-3:]]
    unknown = any(z is None or not np.isfinite(z) or z < 0 for z in heights)
    if unknown or max(heights) > .5:
        # A missing earlier height blocks RDM. An inherited Wait may still use
        # current, unambiguous control. Never carry a previous shooter forward.
        current = (control and play.kind == "control" and heights[-1] is not None
                   and 0 <= heights[-1] <= .5 and fr["possession"]["player_id"] in (None, actor))
        return Scene("unavailable", "height_unknown" if unknown else "ground_path_unconfirmed",
                     carrier=actor if current else None)
    if control:
        return Scene("controlled", control, actor)
    if play.kind not in ("ground_pass", "loose_touch"):
        return Scene("unavailable", "release_or_control_unclear")
    if play.release is not None and fr["frame"] - play.release < 2:
        return Scene("unavailable", "awaiting_release_direction")
    velocity, paths = forecast(balls, clip.sign, clip.pitch, params)
    if np.linalg.norm(velocity) < 1:
        return Scene("unavailable", "ball_direction_unclear", paths=paths)
    origin = np.array([clip.pitch[0] / 2, 0.])
    p, v, previous = state
    if play.kind == "ground_pass":
        xs = [players[i]["x"] * clip.sign for i in clip.active if i != clip.keeper
              and clip.teams[i] != clip.attack and i in players and observed(players[i])]
        if not xs:
            return Scene("unavailable", "defensive_line_unclear", paths=paths)
        line = sorted(xs + [p[0] + origin[0]])[-2] - origin[0]
        if all(pp[:, 0].max() < line - params["reach"] for pp, _ in paths):
            return Scene("outside_scope", "pass_in_front_of_line", paths=paths)
    # Frozen TTA and its cover geometry use midfield coordinates.
    plausible = [(pp + origin, tt) for pp, tt in paths]
    points = np.vstack([pp for pp, _ in plausible])
    times = np.concatenate([tt for _, tt in plausible])
    states, sides = [(p + origin, v, previous)], [0]
    for pid in clip.active:
        if pid == clip.keeper:
            continue
        pos = positions(hist, pid)
        if pos is not None:
            vel, acc = motion(pos)
            if np.linalg.norm(vel) <= 12 and np.linalg.norm(acc) <= 20:
                states.append((pos[-1] * clip.sign, vel * clip.sign, acc * clip.sign))
                sides.append(1 if clip.teams[pid] == clip.attack else 2)
                continue
        pt = players.get(pid)
        if not pt or not all(isinstance(pt.get(k), (float, int)) and np.isfinite(pt[k])
                             for k in ("x", "y")):
            return Scene("unavailable", "player_location_unknown", paths=paths)
        rough = np.array([pt["x"], pt["y"]]) * clip.sign
        if np.any(np.linalg.norm(points - rough, axis=1) <= 12 * times + 3):
            return Scene("unavailable", "challenger_motion_uncertain", paths=paths)
    if 1 not in sides:
        return Scene("unavailable", "no_observed_runner", paths=paths)
    outcomes = race(bundle["model"], params, states, sides, plausible, clip.pitch)
    return Scene("challenge", play.kind, paths=paths, outcomes=tuple(outcomes))


@dataclass
class Decision:
    status: str
    reason: str
    decision: str = ""
    plan: mpc.Plan | None = None
    safe_cover: int | None = None
    paths_checked: int = 0
    lead: float | None = None
    defender_lead: float | None = None
    required: float | None = None
    mpc_status: str = ""

    @property
    def available(self):
        return self.status == "available"


def decide(scene, state, pitch, reach, *, pending=False, continuing=False):
    """Only the controller can confirm that the previous tick was the same opportunity."""
    if scene.status == "controlled":
        return Decision("available", scene.reason, "Wait")
    if scene.status != "challenge":
        return Decision(scene.status, scene.reason)
    if len(scene.paths) != 5 or len(scene.outcomes) != 15:
        return Decision("unavailable", "incomplete_scenarios")
    safe = sum(o[4] is not None for o in scene.outcomes)
    if safe == 15:
        return Decision("available", "defender_can_clear", "Wait", safe_cover=safe)
    high = any(o[5] for o in scene.outcomes)
    margin = BASE_MARGIN + high * EXPOSURE_EXTRA
    result = Decision("available", "keeper_unreachable", "Wait", safe_cover=safe, required=margin)
    nominal = None
    # Each of the three outfield perturbations shares the same physical keeper state.
    for i, (points, times) in enumerate(scene.paths):
        group = scene.outcomes[3*i:3*i+3]
        if (len(points) != len(times) or not len(times)
                or not np.allclose(times, np.arange(len(times)) * mpc.DT)
                or any(abs(o[1] - times[-1]) > 1e-8 for o in group)):
            return Decision("unavailable", "scenario_grid_mismatch")
        velocity = (points[1] - points[0]) / mpc.DT if len(points) > 1 else np.zeros(2)
        # plan screens impossible targets by the acceleration bound before solving.
        plan = mpc.plan(*state, points[0], velocity, pitch, reach, targets=points)
        result.paths_checked += 1
        result.mpc_status = plan.status
        if plan.status == "infeasible_grid":
            return result
        if plan.status == "possible_contact":
            return Decision("closed", "possible_ball_contact")
        if plan.status != "planned" or any(s[1].endswith("_solver") for s in plan.skipped):
            result.status, result.decision = "unavailable", ""
            result.reason = "mpc_" + (plan.status if plan.status != "planned" else "earlier_solver_failure")
            return result
        if i == 0:
            nominal = plan
        # A missing arrival is censored at the last in-pitch tick on that path.
        lead = min(min(o[0][1], o[1]) - plan.time for o in group)
        result.lead = round(lead if i == 0 else min(result.lead, lead), 8)
        if result.lead <= margin:
            result.reason = "attacker_first_or_tied" if result.lead <= 0 else "margin_sensitive"
            return result
        if safe:
            gap = min(min(o[0][2], o[1]) - plan.time for o in group)
            result.defender_lead = round(gap if i == 0 else min(result.defender_lead, gap), 8)
            if result.defender_lead <= BASE_MARGIN:
                result.reason = "defender_cover_uncertain"
                return result
    if safe and not (pending or continuing):
        result.reason = "keeper_priority_pending"
        return result
    result.decision = "Go"
    result.reason = "keeper_priority_confirmed" if safe else "keeper_robust_lead"
    result.plan = nominal
    return result
