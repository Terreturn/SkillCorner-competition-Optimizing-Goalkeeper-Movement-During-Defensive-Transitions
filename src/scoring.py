"""Frozen xG v2 diagnostic. Computed after action choice, never used to select an action."""
import math
from dataclasses import dataclass

import numpy as np

from .data import direct_xy

PRESSURE_SIGMA = 1.5  # metres from the shooter
DEFAULT = (96, .60, .35, .40)
DEFENCE = {"nearest","within2","goal_side","closing","cone","gap","defence","dnear","dfar",
           "added","remaining"}


def geometry(bx, by, kx, ky, goal_x):
    dx = goal_x - bx
    if dx <= 0:
        raise ValueError("Shot observation is on or beyond the goal line")
    lower, upper = (math.atan2(post-by, dx) for post in (-3.66, 3.66))
    bisector_y = by + (kx-bx) * math.tan((lower+upper)/2)
    return (math.hypot(dx, by), upper-lower, goal_x-kx, ky-bisector_y)


@dataclass
class Scene:
    ball: np.ndarray
    keeper: np.ndarray
    shooter: np.ndarray
    defenders: np.ndarray
    closing: float = math.nan
    velocity: tuple = (math.nan, math.nan)
    shooter_speed: float = math.nan
    ball_speed: float = math.nan
    defender_closing: np.ndarray | None = None

    def __post_init__(self):
        bx, by = self.ball
        self.distance, self.angle, _, self.gap = geometry(bx, by, *self.keeper, 0.)
        self.lower = math.atan2(-3.66-by, -bx)
        theta = self.lower + self.angle/2
        self.axis = np.array([math.cos(theta), math.sin(theta)])
        self.length = -bx/self.axis[0]


def planar_velocity(points):
    """Least-squares XY slope in m/s for four consecutive direct 10 Hz observations."""
    if len(points) != 4 or not all(direct_xy(p) for p in points):
        return np.full(2, np.nan)
    return np.array([-3., -1., 1., 3.]) @ np.array([[p["x"], p["y"]] for p in points])


def ray_weights(points, ball, unit, ends, width, taper):
    """Gaussian cross-ray influence and smoothstep suppression at either endpoint."""
    delta = points - ball
    along = delta @ unit.T
    across = delta[:, 1:2]*unit[:, 0] - delta[:, 0:1]*unit[:, 1]
    t = np.clip(np.minimum(along, ends-along)/taper, 0, 1)
    return np.exp(-.5*(across/width)**2) * t*t*(3-2*t)


def side_angles(scene, weights):
    opened = (1-weights).reshape(len(weights), 2, -1).mean(axis=2) * (scene.angle/2)
    if abs(scene.ball[1]) < 1e-9:
        opened.sort(axis=1)
    elif scene.ball[1] > 0:
        opened = opened[:, ::-1]
    return opened[:, 0], opened[:, 1]


def features(scene, keepers=None, setting=DEFAULT):
    """Compute a batch of positions for a single fixed scene, including joint coverage."""
    k = np.atleast_2d(scene.keeper if keepers is None else keepers)
    bx = scene.ball[0]
    ux, uy = scene.axis
    delta = k - scene.ball
    along = delta @ scene.axis
    error = ux*delta[:, 1] - uy*delta[:, 0]
    separation = np.linalg.norm(delta, axis=1)
    depth = -k[:, 0]
    relative = 1 - along/scene.length
    values = dict(distance=scene.distance, angle=scene.angle, depth=depth,
                  shooter_speed=scene.shooter_speed, ball_speed=scene.ball_speed,
                  offset=abs(error)/ux, perpendicular=abs(error),
                  deviation=np.where(separation > 1e-9, np.arctan2(abs(error),along), np.nan),
                  relative=relative, relative_squared=relative**2, outside_depth=(relative<0) | (relative>1),
                  proximity=separation, depth_distance=depth*math.log(scene.distance),
                  relative_distance=relative*math.log(scene.distance))
    rays, kw, dw, taper = setting
    angles = scene.lower + (np.arange(rays)+.5)*scene.angle/rays
    unit = np.column_stack((np.cos(angles), np.sin(angles)))
    ends = -bx/unit[:, 0]
    g = ray_weights(k,scene.ball,unit,ends,kw,taper)
    near, far = side_angles(scene,g)
    values.update(coverage=g.mean(axis=1), near=near, far=far, open_max=np.maximum(near,far))
    defenders = scene.defenders
    if len(defenders):
        dist = np.linalg.norm(defenders-scene.shooter, axis=1)
        weights = np.exp(-.5*(dist/PRESSURE_SIGMA)**2)
        count = int((dist <= 2).sum())
        values.update(weighted_defender_pressure=weights.sum(), defender_count_2m=count)
        if scene.defender_closing is not None:
            speeds = scene.defender_closing
            if speeds.shape != dist.shape:
                raise ValueError("Defender positions and closing rates must be paired")
            known = np.isfinite(speeds)
            dynamic = weights[known] @ np.maximum(0., speeds[known]) if known.any() else math.nan
            values.update(dynamic_defender_pressure=dynamic, motion_missing=int((~known).sum()),
                          near_motion_missing=int(((dist <= 2) & ~known).sum()))
        closest = defenders[np.argmin(dist)]
        ray = defenders-scene.ball
        direction = np.arctan2(ray[:,1],ray[:,0])
        inside = (defenders[:,0] <= 0) & (defenders[:,0] >= bx)
        inside &= (direction>=scene.lower) & (direction<=scene.lower+scene.angle)
        d = ray_weights(defenders, scene.ball, unit, ends, dw, taper).max(axis=0)
        dnear, dfar = side_angles(scene, d[None,:])
        blocked = np.flatnonzero(d>=.5)
        gap = np.diff(np.r_[-1,blocked,rays]).max()-1
        joint = np.maximum(d,g)
        values.update(nearest=dist.min(), within2=count,
                      goal_side=int(closest[0]>=scene.shooter[0]), closing=scene.closing,
                      cone=int(inside.sum()), defence=d.mean(), gap=gap*scene.angle/rays,
                      dnear=dnear[0], dfar=dfar[0], added=(joint-d).mean(axis=1),
                      remaining=(1-joint).mean(axis=1)*scene.angle)
    return {name:np.broadcast_to(x,(len(k),)) for name,x in values.items()}


def predict(fit, columns, values):
    x = np.column_stack([values[c] for c in columns])
    if not np.isfinite(x).all():
        raise ValueError("Undefined candidate feature")
    return fit.predict_proba(x)[:,1]


def score_bundle(bundle,scenes):
    """Score observations and flag missing defenders or motion history."""
    probabilities,flags = [], []
    for sc in scenes:
        name = bundle["selected"]
        spec = bundle["pipelines"][name]
        flag = "none"
        if not len(sc.defenders) and DEFENCE.intersection(spec["columns"]):
            spec = bundle["pipelines"][bundle["keeper_only"]]
            flag = "keeper_only"
        elif "position_only" in bundle and not np.isfinite([sc.shooter_speed,sc.ball_speed]).all():
            spec = bundle["pipelines"][bundle["position_only"]]
            flag = "position_only"
        values = features(sc,setting=spec["rays"])
        probabilities.append(predict(spec["estimator"],spec["columns"],values)[0])
        flags.append(flag)
    return np.array(probabilities),flags
