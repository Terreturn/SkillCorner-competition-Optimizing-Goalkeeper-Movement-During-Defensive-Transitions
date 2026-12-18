"""Validate dynamics and compare predictions with observations after replay."""
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np
from numpy.linalg import norm

from . import movement
from .data import check, load_match
from .scoring import geometry, score_bundle
from .simulation import load_models, make_frame, simulate

HORIZONS = (5, 10, 20, 30, 50)


def summary(groups):
    rows = [r for group in groups for r in group]
    actions = [r for r in rows if "ax" in r and "ay" in r]
    possessions = {(g[0]["match_id"], g[0]["possession_id"]) for g in groups}
    return dict(clips=len(groups), possessions=len(possessions),
                planned_ticks=sum(g[0]["steps"] for g in groups),
                assessed=len(rows), executed=len(actions),
                decisions=Counter(r["decision"] or "blank" for r in rows),
                blank_reasons=Counter(r["reason"] for r in rows if not r["decision"]),
                branches=Counter(r["branch"] for r in actions),
                inherited=Counter(r["inherited_decision"] + "/" + r["branch"] for r in actions
                                  if r["inherited_decision"]),
                first_go=sum(r["first_trigger"] for r in rows),
                switches=Counter(a["decision"] + "->" + b["decision"] for g in groups
                                 for a, b in zip(g, g[1:]) if a["decision"] and b["decision"]
                                 and a["decision"] != b["decision"]),
                stop=Counter(g[-1]["stop"] or "clip_end" for g in groups))


def require(ok, row):
    if not ok:
        raise ValueError(f"Invalid replay at {row['match_id']}/{row['frame']}")


def validate(rows, pitch):
    for i, r in enumerate(rows):
        require(("ax" in r) == ("ay" in r) and (not r["stop"] or i == len(rows)-1), r)
        require(not (r["decision"] and (r["fallback"] or r["inherited_decision"])), r)
        require((r["decision"] == "Go") == (r["branch"] == "MPC"), r)
        if r["decision"] == "Go":
            require(r["paths_checked"] == 5 and r["mpc_status"] == "planned"
                    and r["lead_s"] > r["required_s"], r)
        if (r["decision"] or r["inherited_decision"]) == "Wait":
            require(r["branch"] == ("BaseControl" if r["carrier"] is not None else "BaseGap")
                    and "depth_p50" in r, r)
        if i:
            prev = rows[i-1]
            require(r["frame"] == prev["frame"]+1 and np.allclose(
                [prev[k] for k in ("next_x","next_y","next_vx","next_vy","ax","ay")],
                [r[k] for k in ("x","y","vx","vy","previous_ax","previous_ay")],
                rtol=0, atol=1e-8), r)
        if "ax" not in r:
            require(r["stop"], r)
            continue
        p,v,a,q,w = [np.array([r[k+"x"], r[k+"y"]]) for k in ("","v","a","next_","next_v")]
        require(np.allclose(movement.advance(p,v,a), (q,w), rtol=0, atol=1e-8), r)
        if r["branch"] == "MPC":
            require(movement.margins(p,v,a[None,:],pitch).min() >= -movement.TOL, r)
        else:
            require(norm(a) <= min(4.5,2.25+norm(v))+movement.EPS and
                    norm(v+.5*a) <= max(5.5,norm(v))+movement.EPS and movement.safe_update(p,v,a,pitch), r)


def outside(ball, point):
    if not ball[0] < 0 or not ball[0] <= point[0] <= 0:
        return None
    frac = point[0]/ball[0]
    if abs(point[1]-frac*ball[1]) <= 3.66*(1-frac):
        return 0.
    vertices = [ball, np.array([0.,-3.66]), np.array([0.,3.66])]
    distances = []
    for a,b in zip(vertices, vertices[1:]+vertices[:1]):
        d = b-a
        distances.append(norm(point-a-d*np.clip((point-a)@d/(d@d),0.,1.)))
    return min(distances)


def longest(mask):
    return max((len(list(g)) for yes,g in groupby(mask) if yes), default=0)


def mean(values):
    return float(np.mean(values)) if len(values) else None


def measure(info, rows, clip, tracks, models):
    validate(rows, clip.pitch)
    start = info["start_frame"]
    acts = [r for r in rows if "ax" in r]
    n = len(acts)
    finish = not rows[-1]["stop"]
    require(rows[0]["frame"] == start and (not finish or n == info["prediction_steps"]), rows[0])
    shot = finish and bool(info["ends_immediately_before_shot"])
    out = dict(**info, assessed=len(rows), executed=n, stop=rows[-1]["stop"] or "clip_end",
               finished=int(finish), shot_evaluated=int(shot), flags="",
               confirmed_wait=sum(r["decision"]=="Wait" for r in acts),
               inherited_wait=sum(r["inherited_decision"]=="Wait" for r in acts),
               go=sum(r["decision"]=="Go" for r in acts), brakes=sum(r["branch"]=="brake" for r in acts),
               challenges=sum(r["safe_cover"] is not None for r in rows))
    def xy(pt):
        return [clip.sign*pt["x"]-clip.pitch[0]/2,clip.sign*pt["y"]]
    real = np.array([xy(tracks[t][1][clip.keeper]) for t in range(start,start+n+1)])
    require(np.allclose(real[0], [rows[0]["x"],rows[0]["y"]]),rows[0])
    for r in rows:
        t = r["frame"]
        ball = tracks[t][0]["ball_data"]
        r["ball_x"],r["ball_y"] = xy(ball)
        r["ball_z"] = ball.get("z")
        r["real_x"],r["real_y"] = real[t-start]
        if r.get("xg") is not None and "ax" in r:
            require(r["branch"]=="BaseControl",r)
            history = [tracks[i] for i in range(t-4,t+1)]
            scene = make_frame(clip,r,r["carrier"],history).scene
            r["recorded_xg"] = float(score_bundle(models[0],[scene])[0][0])
    if not n:
        return out
    sim = np.vstack([real[0], [[r["next_x"],r["next_y"]] for r in acts]])
    err = sim[1:]-real[1:]
    dist = norm(err,axis=1)
    fixed = norm(real[1:]-real[0],axis=1)
    vs,vr = np.diff(sim,axis=0)*10,np.diff(real,axis=0)*10
    ss,sr = norm(vs,axis=1),norm(vr,axis=1)
    jumps = norm(np.diff([[r["ax"],r["ay"]] for r in acts],axis=0),axis=1)
    guarded = np.array([bool(r.get("override")) for r in acts])
    locked = guarded & (sim[1:,0]>=-.1) & (ss<.05)
    moving = (ss>=.5)&(sr>=.5)
    dots = (vs*vr).sum(1)
    angles = np.full(n, np.nan)
    angles[moving] = np.degrees(np.arccos(np.clip(dots[moving]/(ss[moving]*sr[moving]),-1,1)))
    for i,r in enumerate(acts):
        target = tracks[r["frame"]+1][0]["ball_data"]
        r["target_ball_x"],r["target_ball_y"] = xy(target)
        r.update(target_ball_z=target.get("z"), actual_x=real[i+1,0], actual_y=real[i+1,1],
                 error=dist[i], baseline=fixed[i], depth_error=-err[i,0], lateral_error=err[i,1],
                 sim_speed=ss[i], actual_speed=sr[i], locked=int(locked[i]),
                 opposite=int(moving[i] and dots[i]<0), accel_change=jumps[i-1] if i else None,
                 direction_gap_deg=angles[i] if moving[i] else None)
    out.update(ade_m=mean(dist), baseline_m=mean(fixed), peak_m=max(dist),
               peak_frame=start+int(dist.argmax())+1, fde_m=dist[-1] if finish else None,
               depth_bias_m=mean(-err[:,0]), depth_mae_m=mean(abs(err[:,0])),
               lateral_mae_m=mean(abs(err[:,1])), sim_path_m=sum(ss)/10, actual_path_m=sum(sr)/10,
               speed_mae_mps=mean(abs(ss-sr)), jumps=int(sum(jumps>1.5)),
               lock_ticks=longest(locked), opposite_ticks=longest(moving & (dots<0)),
               gap_ticks=longest(dist>5))
    for h in HORIZONS:
        out[f"error_{h*100}ms_m"] = dist[h-1] if n>=h else None
    if shot:
        ball = np.array(xy(tracks[start+n][0]["ball_data"]))
        for name,pt,speed in (("sim",sim[-1],ss[-1]),("actual",real[-1],sr[-1])):
            out[name+"_depth"] = -pt[0]
            out[name+"_speed"] = speed
            out[name+"_outside"] = outside(ball,pt)
            out[name+"_bisector"] = abs(geometry(*ball,*pt,0.)[3]) if ball[0]<0 else None
    flags = {"guarded_lock":out["lock_ticks"]>=10, "opposite_motion":out["opposite_ticks"]>=10,
             "sustained_gap":out["gap_ticks"]>=10, "brake_only":out["brakes"]==n,
             "pre_shot_outside":(out.get("sim_outside") or 0)>models[1]["record"]["reach"]}
    out["flags"] = "|".join(k for k,v in flags.items() if v)
    return out


def aggregate(pairs, primary):
    clips = [c for c,_ in pairs]
    rows = [r for _,rs in pairs for r in rs if "ax" in r]
    stats = summary([rs for _,rs in pairs]) if pairs else {}
    stats.update(zero_actions=sum(not c["executed"] for c in clips),
                 flagged=sum(bool(c["flags"]) for c in clips),
                 confirmed_wait=sum(c["confirmed_wait"] for c in clips),
                 inherited_wait=sum(c["inherited_wait"] for c in clips),
                 go=sum(c["go"] for c in clips), direct_brake=sum(c["brakes"] for c in clips),
                 projection_brake=sum(r.get("projection_brake",0) for r in rows),
                 overrides=sum(r.get("override",0) for r in rows),
                 challenge_ticks=sum(c["challenges"] for c in clips),
                 shot_eligible=sum(c["ends_immediately_before_shot"] for c in clips),
                 shot_evaluated=sum(c["shot_evaluated"] for c in clips))
    if not rows:
        return stats
    # A possession can span several clips. Primary weights clips equally within
    # each possession. Extended pools all executed steps within each possession.
    groups = defaultdict(list)
    large_errors = Counter()
    for c, rs in pairs:
        key = c["match_id"], c["possession_id"]
        if not c["executed"]:
            continue
        if primary:
            groups[key].append((c["ade_m"], c["baseline_m"]))
        for r in rs:
            if "ax" in r:
                if not primary:
                    groups[key].append((r["error"], r["baseline"]))
                if r["error"] > 5:
                    large_errors[key] += 1
    scores = np.array([np.mean(g, axis=0) for g in groups.values()])
    stats.update(scored_possessions=len(groups), improved=int(sum(scores[:, 0] < scores[:, 1])),
                 errors_over_5m=sum(large_errors.values()), possessions_over_5m=len(large_errors),
                 ade_m=mean(scores[:, 0]), baseline_m=mean(scores[:, 1]))

    def values(k):
        return np.array([r[k] for r in rows if r.get(k) is not None])
    d = values("error")
    speed,real = values("sim_speed"),values("actual_speed")
    jumps = values("accel_change")
    stats.update(rmse_m=np.sqrt(mean(d*d)),median_m=np.median(d),p90_m=np.percentile(d,90),
                 p95_m=np.percentile(d,95),maximum_m=max(d),depth_bias_m=mean(values("depth_error")),
                 depth_mae_m=mean(abs(values("depth_error"))),lateral_mae_m=mean(abs(values("lateral_error"))),
                 sim_speed=mean(speed),actual_speed=mean(real),speed_mae_mps=mean(abs(speed-real)),
                 sim_path_m=sum(speed)/10,actual_path_m=sum(real)/10,
                 direction_n=len(values("direction_gap_deg")),opposite=int(sum(values("opposite"))),
                 direction_gap_deg=mean(values("direction_gap_deg")),accel_pairs=len(jumps),
                 jumps=int(sum(jumps>1.5)),xg_n=len(values("recorded_xg")),
                 sim_xg=mean(values("xg")),actual_xg=mean(values("recorded_xg")))
    for limit in (1,2,3,5,10):
        stats[f"over_{limit}m"] = mean(d>limit)
    for key in ["fde_m"]+[f"error_{h*100}ms_m" for h in HORIZONS]:
        vals = [c[key] for c in clips if c.get(key) is not None]
        stats[key],stats[key+"_n"] = mean(vals),len(vals)
    # The action at T-2 scores the current scene and moves the keeper to T-1.
    shots = [(c, rs[-1]) for c, rs in pairs if c["shot_evaluated"]]
    gaps = [c["fde_m"] for c, _ in shots]
    scored = [r for _, r in shots if r.get("recorded_xg") is not None]
    stats.update(shot_median_error_m=float(np.median(gaps)) if gaps else None,
                 shot_within_2m=sum(g <= 2 for g in gaps), shot_xg_n=len(scored),
                 shot_actual_xg=mean([r["recorded_xg"] for r in scored]),
                 shot_sim_xg=mean([r["xg"] for r in scored]),
                 shot_xg_lower=sum(r["xg"] < r["recorded_xg"] for r in scored))
    for field in ("depth","speed","bisector","outside"):
        valid = [c for c in clips if c.get("sim_"+field) is not None and c.get("actual_"+field) is not None]
        stats["shot_"+field+"_n"] = len(valid)
        for side in ("sim","actual"):
            stats["shot_"+side+"_"+field] = mean([c[side+"_"+field] for c in valid])
    return stats


def evaluate_match(match, models):
    """Return each eligible clip with its measured trajectory, including early stops."""
    pairs = []
    for window in match.clips:
        clip, rows = simulate(match, window, models)
        pairs.append((measure(window, rows, clip, match.tracks, models), rows))
    return pairs


def results_table(stats):
    """Format the five README rows from either saved or recomputed results."""
    n = stats["possessions"]
    actual, sim = stats["actual_path_m"], stats["sim_path_m"]
    return f"""| Metric | Recorded GK | Simulated GK |
|:---|---:|---:|
| Total distance | {actual:.2f} m | {sim:.2f} m |
| Mean distance per transition | {actual/n:.2f} m | {sim/n:.2f} m |
| Median pre-shot position error | Reference | {stats['shot_median_error_m']:.2f} m |
| Pre-shot positions within 2 m | Reference | {stats['shot_within_2m']}/{stats['shot_evaluated']} |
| Mean pre-shot xG | {stats['shot_actual_xg']:.2%} | {stats['shot_sim_xg']:.2%} |"""


def evaluate_matches(match_ids):
    """Rebuild all eligible windows with the verified release. Return aggregates only."""
    check(match_ids and len(set(match_ids)) == len(match_ids), "Expected distinct match IDs")
    models = load_models()
    pairs, selection, candidates, matches = [], Counter(), set(), {}
    for mid in match_ids:
        match = load_match(mid)
        check(match.inventory and all(r["match_id"] == mid for r in match.inventory),
              f"Missing or mismatched inventory for {mid}")
        selection.update(r["selection"] for r in match.inventory)
        candidates.update((mid, r["possession_id"]) for r in match.inventory)
        current = evaluate_match(match, models)
        primary = [(c, rs) for c, rs in current if c["primary_2s"]]
        check(primary and all(c["finished"] for c, _ in primary), f"Incomplete transition in {mid}")
        stats = aggregate(primary, primary=True)
        matches[str(mid)] = {k: stats[k] for k in ("possessions", "ade_m", "baseline_m")}
        pairs.extend(current)
        print(f"{mid} · {len(primary)} primary clips of {len(current)} eligible clips")
        del match

    primary = [(c, rs) for c, rs in pairs if c["primary_2s"]]
    return dict(matches=matches, candidates=len(candidates), selection=dict(selection),
                primary=aggregate(primary, primary=True), extended=aggregate(pairs, primary=False))


def verify_results(result, reference):
    """Check counts exactly, distances to 1e-6 m and xG probabilities to 1e-8."""
    check(result["candidates"] == reference["candidates"], "Candidate possession count changed")
    check(result["matches"].keys() == reference["matches"].keys(), "Unexpected matches")
    check(result["selection"] == reference["selection"], f"Unexpected sample split {result['selection']}")

    def compare(name, actual, expected):
        for key, target in expected.items():
            value = actual[key]
            tolerance = 1e-6 if key.endswith("_m") else 1e-8 if key.endswith("_xg") else 0
            ok = value is not None and abs(value - target) <= tolerance
            check(ok, f"{name}.{key} was {value}, expected {target}")

    for mid, expected in reference["matches"].items():
        compare(mid, result["matches"][mid], expected)
    for sample in ("primary", "extended"):
        compare(sample, result[sample], reference[sample])
