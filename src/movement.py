"""Goalkeeper motion in metres relative to the defended goal. Positive x points toward goal."""
import math
from collections import deque
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
from numpy.linalg import norm
from scipy.optimize import minimize

from .scoring import geometry, score_bundle

# Go: constrained interception on each plausible ball path.
DT = 0.1
STEPS = 15
ACCEL_CAP = 5.5
START_ACCEL = 4.0
SPEED = 7.3
PROJECTION = 0.5
CHANGE = 1.5
TOL = 1e-6
OPTIONS = {"ftol": 1e-9, "maxiter": 300}


@dataclass
class Plan:
    status: str
    actions: np.ndarray | None = None
    skipped: tuple = ()
    point: np.ndarray | None = None
    keeper_velocity: np.ndarray | None = None
    relative_velocity: np.ndarray | None = None

    @property
    def time(self):
        return None if self.actions is None else len(self.actions) * DT

    @property
    def first_action(self):
        return None if self.actions is None else self.actions[0]


def inside(p, pitch):
    return -pitch[0] <= p[0] <= 0 and abs(p[1]) <= pitch[1] / 2


def advance(p, v, a, dt=DT):
    return p + dt * v + 0.5 * dt**2 * a, v + dt * a


def first_contact(p, v, a, ball, next_ball, reach):
    """First intersection of a parabolic keeper path and a linearly moving ball."""
    r = p - ball
    if norm(r) <= reach:
        return 0.0
    u = v - (next_ball - ball) / DT
    # Squared relative distance minus reach squared is quartic in seconds.
    roots = np.roots([0.25 * (a @ a), a @ u, u @ u + r @ a, 2 * (r @ u), r @ r - reach**2])
    for t in sorted(z.real for z in roots if abs(z.imag) < 1e-7 and 0 <= z.real <= DT + 1e-9):
        if norm(r + t * u + 0.5 * t**2 * a) <= reach + TOL:
            return float(min(t, DT))
    return None


def margins(p, v, actions, pitch):
    """Nonnegative slack for every step, including within-tick pitch extrema."""
    end_v = v + DT * np.cumsum(actions, axis=0)
    start_v = end_v - DT * actions
    end = p + 0.5 * DT * np.cumsum(start_v + end_v, axis=0)
    start = np.vstack((p, end[:-1]))
    turn = np.divide(-start_v, actions, out=np.zeros_like(actions), where=actions != 0)
    turn = np.clip(turn, 0, DT)
    extrema = start + turn * start_v + 0.5 * turn**2 * actions
    points = np.vstack((end, extrema))
    speed = norm(start_v, axis=1)
    return np.concatenate((
        np.minimum(ACCEL_CAP, START_ACCEL + speed)**2 - (actions**2).sum(axis=1),
        np.maximum(SPEED, speed)**2 - ((start_v + PROJECTION * actions)**2).sum(axis=1),
        -points[:, 0], pitch[0] + points[:, 0], pitch[1] / 2 - abs(points[:, 1]),
    ))


def plan(p, v, previous, ball, ball_v, pitch, reach, smooth_weight=0.0, *, targets=None):
    """Search the 10 Hz grid using current state only. Execute actions[0] on success."""
    p, v, previous, ball, ball_v, pitch = np.asarray(
        [p, v, previous, ball, ball_v, pitch], dtype=float
    )
    if (p.shape != (2,) or not np.isfinite([p, v, previous, ball, ball_v, pitch]).all()
            or (pitch <= 0).any() or reach <= 0 or smooth_weight < 0
            or not np.isfinite([reach, smooth_weight]).all()):
        raise ValueError("Invalid MPC state, pitch, reach or smoothness weight")
    if not inside(p, pitch) or not inside(ball, pitch):
        return Plan("outside_pitch")
    if norm(ball - p) <= reach:
        return Plan("possible_contact")
    if targets is None:
        targets = ball + (np.arange(STEPS + 1) * DT)[:, None] * ball_v
    else:
        targets = np.asarray(targets, dtype=float)
        if (targets.ndim != 2 or targets.shape[1] != 2 or not 1 <= len(targets) <= STEPS + 1
                or not np.isfinite(targets).all() or not np.allclose(targets[0], ball)):
            raise ValueError("Expected a finite 10 Hz path starting at the current ball")

    def limits(x):
        return margins(p, v, x.reshape(-1, 2), pitch)

    def cost(x):
        changes = np.diff(x.reshape(-1, 2), axis=0, prepend=previous[None, :])
        excess = np.maximum(0, norm(changes, axis=1) - CHANGE)
        return x @ x + smooth_weight * (excess @ excess)

    skipped = []
    for n, target in enumerate(targets[1:], 1):
        time = n * DT
        if not inside(target, pitch):
            break
        offset = target - p - time * v
        # This upper bound on displacement from coasting certifies impossible targets.
        if norm(offset) > reach + 0.5 * ACCEL_CAP * time**2 + 1e-12:
            continue
        weights = DT**2 * (np.arange(n, 0, -1) - 0.5)

        def gap2(x, weights=weights, n=n, offset=offset):
            error = weights @ x.reshape(n, 2) - offset
            return error @ error

        # First find a reachable endpoint, then minimize effort inside the contact disk.
        nearest = minimize(gap2, np.zeros(2 * n), method="SLSQP", options=OPTIONS,
                           constraints={"type": "ineq", "fun": limits})
        if not nearest.success or np.min(limits(nearest.x)) < -TOL:
            skipped.append((n, "distance_solver", nearest.message))
            continue
        if nearest.fun > reach**2 + TOL:
            skipped.append((n, "outside_reach", float(np.sqrt(nearest.fun))))
            continue

        def constraints(x):
            return np.append(limits(x), reach**2 - gap2(x))

        result = minimize(cost, nearest.x, method="SLSQP", options=OPTIONS,
                          constraints={"type": "ineq", "fun": constraints})
        if not result.success or not np.all(constraints(result.x) >= -TOL):
            skipped.append((n, "effort_solver", result.message))
            continue
        actions = result.x.reshape(n, 2)
        velocity = v + DT * actions.sum(axis=0)
        relative = (target - targets[n - 1]) / DT - velocity
        return Plan("planned", actions, tuple(skipped), target.copy(), velocity, relative)

    if not skipped:
        return Plan("infeasible_grid")
    status = "solver_failure" if any(s[1] != "outside_reach" for s in skipped) else "no_plan_found"
    return Plan(status, skipped=tuple(skipped))


# Wait: enforce clearance through the full braking trajectory.
EPS = 1e-9
GOAL_CLEARANCE = 0.01  # Metres between the tracked keeper point and the defended line.
PLAYER_CLEARANCE = 0.5  # Operational centre-to-centre proximity screen, in metres.


def brake(v):
    speed = math.hypot(*v)
    return -v * min(1 / DT, min(4.5, 2.25 + speed) / max(speed, EPS))


def stop_point(p, v):
    """Straight-line stop with a fractional last action and no reversal."""
    while math.hypot(*v) > EPS:
        p, v = advance(p, v, brake(v))
    return p


def margin(p, pitch):
    """Signed distance to the nearest boundary of the permitted Wait region."""
    length, width = pitch
    return min(-p[0] - GOAL_CLEARANCE, p[0] + length, width / 2 - abs(p[1]))


def update_margin(p, v, a, pitch):
    end, speed = advance(p, v, a)
    # A component may reverse within a tick even if both endpoints are legal.
    turn = np.clip(np.divide(-v, a, out=np.zeros(2), where=a != 0), 0., DT)
    extreme = p + v * turn + .5 * a * turn**2
    return min(margin(p, pitch), margin(extreme, pitch), margin(end, pitch),
               margin(stop_point(end, speed), pitch))


def safe_update(p, v, a, pitch):
    return update_margin(p, v, a, pitch) >= -EPS


def contact(start, end, p, q, ball_reach, curvature):
    """Swept relative segments with a conservative bound on the keeper's chord error."""
    a = np.vstack([start.ball, start.players[:, :2]])
    b = np.vstack([end.ball, end.players[:, :2]])
    valid = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    # A player with one missing endpoint can only be screened at the known endpoint.
    r = a - p
    d = b - q - r
    alpha = np.clip(-(d * r).sum(1) / np.maximum(EPS, (d * d).sum(1)), 0, 1)
    distance = np.linalg.norm(r + alpha[:, None] * d, axis=1)
    distance[~valid] = np.fmin(np.linalg.norm(r, axis=1), np.linalg.norm(b - q, axis=1))[~valid]
    if distance[0] <= ball_reach + curvature:
        return "possible_ball_contact"
    if np.any(distance[1:] <= PLAYER_CLEARANCE + curvature):
        return "possible_player_contact"
    return None


POST = 3.66
TAU_X = 0.8
TAU_Y = 0.4
POSITION_GAIN = 1.0
DEADBAND = 0.2


def target_y(ball, keeper_x):
    """Intersect the shot bisector with the keeper depth, bounded by the posts."""
    bx, by = ball
    if bx >= keeper_x:
        # The intersection would extend the ray behind the ball.
        return float(np.clip(by, -POST, POST))
    gap = geometry(bx, by, keeper_x, 0., 0.)[3]
    return float(np.clip(-gap, -POST, POST))


def touch_time(ball, velocity, players, reach):
    """Earliest planar entry into an observed attacker's reach at constant velocities."""
    earliest = math.inf
    for row in players:
        if not (row[4] and row[6] and row[7]):
            continue
        delta = row[:2] - ball
        relative = (row[2:4] if row[8] else np.zeros(2)) - velocity
        # Solve |delta + t * relative|^2 = reach^2 for the first nonnegative root.
        gap = delta @ delta - reach**2
        if gap <= 0:
            return 0.
        closing = -delta @ relative
        discriminant = closing**2 - (relative @ relative) * gap
        if closing > 0 and discriminant >= 0:
            earliest = min(earliest, gap / (closing + math.sqrt(discriminant)))
    return earliest


def swing_request(p, v, frame, reach, dt, *, forecast=None):
    """Return a physical acceleration request and diagnostics before the Wait guard."""
    balls = frame.ball_history
    if (balls is None or balls.shape != (4, 2) or not np.isfinite(balls).all()
            or not np.isfinite(frame.ball_velocity).all()):
        raise ValueError("Swing needs four valid ball positions and a finite velocity")

    # Evaluate all four targets at the same simulated depth to isolate ball movement.
    targets = np.array([target_y(b, p[0]) for b in balls])
    trend = (np.array([-3., -1., 1., 3.]) @ targets) / (10 * dt)
    if frame.height is None or not 0 <= frame.height <= .5:
        trend *= .5
    error = targets[-1] - p[1]
    correction = math.copysign(max(0., abs(error) - DEADBAND), error)
    if frame.scene is not None:
        # An existing carrier is not a new reception that requires an immediate stop.
        touch = math.inf
    elif forecast is None:
        touch = touch_time(frame.ball, frame.ball_velocity, frame.players, reach)
    else:
        # M0 is linear on the whole in-pitch interval, including between ticks.
        points, times = forecast
        if not np.allclose(points[0], frame.ball):
            raise ValueError("Swing forecast origin differs from the observed ball")
        velocity = (points[-1] - points[0]) / times[-1] if times[-1] else np.zeros(2)
        touch = touch_time(frame.ball, velocity, frame.players, reach)
        if touch > times[-1]:
            touch = math.inf
    alpha = float(np.clip((touch - .2) / .6, 0., 1.))
    target_v = alpha * np.clip(trend + POSITION_GAIN * correction, -5.5, 5.5)
    request = np.array([-v[0] / TAU_X, (target_v - v[1]) / TAU_Y])
    # Even maximum deceleration cannot stop the keeper faster than this bound.
    urgent = touch <= max(.2, math.hypot(*v) / 4.5)
    if urgent:
        request = -v / dt
    return request, dict(target_y=float(targets[-1]), trend=float(trend), alpha=alpha,
                         touch_s=float(touch) if math.isfinite(touch) else None, urgent=urgent)


QUANTILES = (.10, .50, .90)
KP, KV = 1., 2.  # Critically damped depth response, natural frequency 1 rad/s.
TREND_TICKS = 4


class DepthTrend:
    """One causal P50 history per rollout, shared across control and gap ticks."""

    def __init__(self):
        self.samples = deque(maxlen=TREND_TICKS)

    def update(self, tick, depth):
        if self.samples and tick != self.samples[-1][0] + 1:
            self.samples.clear()
        self.samples.append((tick, depth))
        start, first = self.samples[0]
        # Decreasing depth means positive pitch velocity toward the goal.
        return (first - depth) / ((tick - start) * DT) if tick > start else 0.


def features(ball, velocity, controlled):
    # Flatten the sparse far tail and allow a steeper slope outside the last 20 m.
    depth = np.clip(-ball[0], 0., 35.)
    return np.array([1., depth / 10, max(depth - 20., 0.) / 10, abs(ball[1]) / 10,
                     velocity[0] / 10, float(controlled)])


def depth_band(frame, params):
    x = features(frame.ball, frame.ball_velocity, frame.scene is not None)
    return np.maximum(GOAL_CLEARANCE, np.sort(params @ x))


def project(p, v, request, pitch):
    """Use the disk projection when feasible. Otherwise solve in two dimensions."""
    if not np.isfinite(request).all():
        raise ValueError("Nonfinite Wait request")
    speed = math.hypot(*v)
    cap, limit = min(4.5, 2.25 + speed), max(5.5, speed)
    proposal = request * (cap / max(cap, math.hypot(*request)))
    if math.hypot(*(v + .5 * proposal)) <= limit and safe_update(p, v, proposal, pitch):
        return proposal, False, False

    def margins(a):
        return np.array([cap - math.hypot(*a), limit - math.hypot(*(v + .5 * a)),
                         update_margin(p, v, a, pitch)])

    backup = brake(v)
    result = minimize(lambda a: .5 * np.sum((a - request)**2), backup,
                      jac=lambda a: a - request, method="SLSQP",
                      constraints={"type": "ineq", "fun": margins},
                      options={"ftol": 1e-10, "maxiter": 50})
    if result.success and np.min(margins(result.x)) >= -EPS:
        return result.x, True, False
    if np.min(margins(backup)) < -EPS:
        return None, True, True
    return backup, True, True


def base_request(frame, v, reach, params, forecast, *, trend=None):
    """Combine depth feedback with lateral tracking before applying the safety limits."""
    p = frame.history[-1]
    band = depth_band(frame, params)
    reference_vx = trend.update(frame.tick, band[1]) if trend is not None else 0.
    request, info = swing_request(p, v, frame, reach, DT, forecast=forecast)
    if not info["urgent"]:
        # Positive pitch X points toward goal, while depth increases away from goal.
        request[0] = KP * (-p[0] - band[1]) - KV * (v[0] - reference_vx)
    return request, band


def make_policy():
    """Start a fresh depth history for each rollout."""
    return partial(recommend, trend=DepthTrend())


def recommend(frame, v, pitch, reach, params, forecast, scorer, *, trend):
    """Compute one action. Use make_policy() to carry reference velocity across ticks."""
    request, band = base_request(frame, v, reach, params, forecast, trend=trend)
    action, override, fallback = project(frame.history[-1], v, request, pitch)
    controlled = frame.scene is not None
    xg = None
    if controlled and scorer is not None:
        scores, _ = score_bundle(scorer, [replace(frame.scene, velocity=tuple(v))])
        xg = float(scores[0])
    return action, dict(branch="BaseControl" if controlled else "BaseGap",
                        xg=xg, override=override, brake_fallback=fallback,
                        reason="unsafe_braking" if action is None else "", band=band)
