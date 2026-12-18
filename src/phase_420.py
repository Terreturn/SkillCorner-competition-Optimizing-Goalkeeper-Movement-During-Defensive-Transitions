"""Rebuild the Phase 420 replay with python -m src.phase_420."""
import subprocess

import imageio_ffmpeg
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, Rectangle

from .data import ROOT, check, load_match, observed, select_transition
from .evaluation import measure
from .simulation import load_models, simulate

MATCH, PHASE = 2015213, 420
FPS = 10
WIDTH, HEIGHT = 2560, 1984
INK, GRAY, PAPER, PITCH, WHITE = "#132F38", "#506B71", "#FBFCFA", "#DAEDE1", "#FAFFFA"
MAGENTA, BLUE, PURPLE, GOLD = "#C51057", "#1052C8", "#690E97", "#FFD12E"
DASH = (0, (2, 1.45))


def replay():
    match = load_match(MATCH)
    window = select_transition(match, phase=PHASE, start=62444)
    models = load_models()
    clip, rows = simulate(match, window, models)
    scores = measure(window, rows, clip, match.tracks, models)
    check(scores["shot_evaluated"] and len(rows) == 79, "Expected the complete pre-shot sequence")
    check(tuple(clip.pitch) == (106, 68), "Unexpected pitch dimensions")
    ids = sorted(match.tracks[window["start_frame"]][1])
    roster = {p["id"]: p for p in match.meta["players"]}
    styles = [(MAGENTA if roster[k]["team_id"] == clip.attack else BLUE,
               "s" if roster[k]["player_role"]["acronym"] == "GK" else "o") for k in ids]
    keeper = ids.index(clip.keeper)
    positions, direct = [], []
    for t in range(window["start_frame"], window["end_frame"] + 1):
        frame, players = match.tracks[t]
        check(len(ids) == 22 and players.keys() == set(ids), f"Unexpected lineup at {t}")
        points = [players[k] for k in ids] + [frame["ball_data"]]
        positions.append([(p["x"], p["y"]) for p in points])
        direct.append([observed(p) for p in points])
    xy = np.asarray(positions, dtype=float) * clip.sign
    direct = np.asarray(direct)
    check(np.isfinite(xy).all() and direct[:, [keeper, -1]].all(), "Missing replay coordinates")

    # Simulation uses metres relative to the defended goal. The pitch is centred at midfield.
    sim = np.array([[rows[0]["x"], rows[0]["y"]]] + [[r["next_x"], r["next_y"]] for r in rows])
    sim[:, 0] += clip.pitch[0] / 2
    paths = np.stack([xy[:, keeper], sim], axis=1)
    distance = np.vstack([[0., 0.], np.linalg.norm(np.diff(paths, axis=0), axis=2).cumsum(axis=0)])
    check(np.allclose(distance[-1], [scores["actual_path_m"], scores["sim_path_m"]]),
          "Replay distance disagrees with the evaluation")
    # xG belongs to the action frame. There is no action at the final position.
    xg = np.full((len(xy), 2), np.nan)
    for i, row in enumerate(rows):
        if row.get("xg") is not None:
            xg[i] = 100 * row["recorded_xg"], 100 * row["xg"]
    print(f"Recorded {distance[-1, 0]:.2f} m · Simulated {distance[-1, 1]:.2f} m · "
          f"Final gap {scores['fde_m']:.2f} m · {np.isfinite(xg[:, 0]).sum()} paired xG scores")
    return xy, direct, paths, keeper, styles, distance, xg


def marker(ax, x, y, shape, size, fill, edge, width=2, z=6):
    return ax.plot(x, y, marker=shape, ms=size, mfc=fill, mec=edge, mew=width,
                   zorder=z, ls="none")[0]


def layout(fig):
    width, height = WIDTH, HEIGHT

    def label(x, y, text, size, color=INK, bold=False, align="left"):
        return fig.text(x/width, 1-y/height, text, fontsize=size, ha=align, va="center",
                        color=color, weight="bold" if bold else "normal")

    bg = fig.add_axes([0,0,1,1], xlim=(0,width), ylim=(height,0), facecolor=PAPER)
    full = fig.add_axes([48/width, (height-1677)/height, 2464/width, 1562/height],
                        xlim=(-56,56), ylim=(-35.5,35.5), facecolor=PITCH, aspect="equal")
    for ax in (bg, full):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    # Native 106 x 68 m pitch, rotated so Auckland FC attacks to the right.
    for d in (-1,1):
        full.add_patch(Rectangle((53*d, -3.66), 1.85*d, 7.32, ec="#779C8D", fc="#EAF5EF", lw=2))
        for y in [-3.66,3.66]:
            full.add_patch(Circle((53*d,y), .23, ec="#708E83", fc=WHITE, zorder=2))
    stroke = dict(ec=WHITE, fc="none", lw=2.7)
    full.add_patch(Rectangle((-53,-34), 106, 68, **stroke))
    full.add_patch(Circle((0,0), 9.15, **stroke))
    full.axvline(0, c=WHITE, lw=2.7, zorder=1)
    for x in (-42,0,42):
        full.add_patch(Circle((x,0), .19, fc=WHITE))
    for d in (-1,1):
        for depth,span in ((16.5,40.32),(5.5,18.32)):
            full.add_patch(Rectangle((53*d,-span/2), -depth*d, span, **stroke))
        angle = 180 if d==1 else 0
        deg = np.degrees(np.arccos(5.5/9.15))
        full.add_patch(Arc((42*d,0), 18.3, 18.3, theta1=angle-deg, theta2=angle+deg, **stroke))
        for side in (-1,1):
            corner = {(1,1):180, (1,-1):90, (-1,1):270, (-1,-1):0}[d,side]
            full.add_patch(Arc((53*d,34*side), 2, 2, theta1=corner, theta2=corner+90, **stroke))
    for x, name, color in [(80, "Auckland FC", MAGENTA), (459, "Western United", BLUE)]:
        marker(bg, x, 58, "o", 21, color, color)
        label(x+35, 58, name, 28, bold=True)
    marker(bg, 1016, 58, "o", 16, GOLD, INK, 2.4)
    label(1048, 58, "Ball", 26)
    marker(bg, 1242, 58, "o", 20, PAPER, GRAY, 3).set_alpha(.45)
    label(1278, 58, "Extrapolated", 24, GRAY)
    label(1935, 58, f"Phase {PHASE}", 26, bold=True, align="center")
    clock = label(2490, 58, "", 26, GRAY, False, "right")
    return full, clock, bg, label


def comparison(fig, bg, label, distance, xg):
    last = len(distance) - 1
    grid = "#CEDDD9"
    for x in (599, 1550):
        bg.plot([x, x], [1720, 1941], color=grid, lw=1.65)
    label(72, 1739, f"Match {MATCH}", 23, GRAY, True)
    label(668, 1739, "Total distance", 24, GRAY, True)
    label(1618, 1739, "Current xG", 24, GRAY, True)
    values = []
    for y, color, ls, shape, name in [(1821, BLUE, "-", "o", "Recorded GK"),
                                      (1907, PURPLE, DASH, "D", "Simulated GK")]:
        bg.plot([72, 170], [y, y], color=color, lw=4.2, ls=ls,
                solid_capstyle="round", dash_capstyle="round")
        marker(bg, 170, y, shape, 17, color, PAPER, 1.6)
        label(213, y, name, 26, color, True)
        values.append([label(x, y, "", 32, color, True, "right") for x in (944, 1827)])

    charts = []
    for left, right, top in [(1024, 1484, "12 m"), (1910, 2490, "12%")]:
        ax = fig.add_axes([left/WIDTH, 1-1892/HEIGHT, (right-left)/WIDTH, 165/HEIGHT],
                          xlim=(0, last), ylim=(0, 12), facecolor=PAPER)
        ax.axis("off")
        for y in (0, 6, 12):
            ax.axhline(y, color=grid, lw=1.25, clip_on=False, zorder=0)
        label(left, 1932, "0 s", 20, GRAY)
        label(right, 1932, f"{last/FPS:.1f} s", 20, GRAY, align="right")
        label(right, 1699, top, 18, GRAY, align="right")
        cursor = ax.axvline(0, color="#879F9B", lw=1.7, zorder=1)
        plot = []
        for color, ls, shape, lw, size in [(BLUE, "-", "o", 4.6, 12),
                                           (PURPLE, (0, (2.6, 2.2)), "D", 3.4, 8.5)]:
            line, = ax.plot([], [], lw=lw, c=color, ls=ls, solid_capstyle="round",
                            dash_capstyle="butt", clip_on=False)
            dot = marker(ax, 0, 0, shape, size, color, PAPER, 1.4, 4)
            dot.set_clip_on(False)
            plot.append((line, dot))
        charts.append((cursor, plot))

    # A lone scored frame between gaps has no connecting line.
    valid = np.isfinite(xg[:, 0])
    isolated = np.flatnonzero(valid & ~np.r_[False, valid[:-1]] & ~np.r_[valid[1:], False])
    points = [(t, marker(ax, t, xg[t, j], shape, size, color, PAPER, 1))
              for t in isolated for j, (shape, size, color) in enumerate([("o", 11, BLUE), ("D", 7, PURPLE)])]

    def update(step, i, travelled):
        for t, point in points:
            point.set_visible(t <= step)
        for j in (0, 1):
            values[j][0].set_text(f"{travelled[j]:.2f} m")
            values[j][1].set_text(f"{xg[i, j]:.2f}%" if valid[i] else "N/A")
        for metric, (cursor, plot) in enumerate(charts):
            cursor.set_xdata([step, step])
            for j, (line, dot) in enumerate(plot):
                if metric == 0:
                    line.set_data(np.r_[np.arange(i+1), step], np.r_[distance[:i+1, j], travelled[j]])
                    dot.set_data([step], [travelled[j]])
                else:
                    line.set_data(np.arange(i+1), xg[:i+1, j])
                    dot.set_data([i], [xg[i, j]])
    return update


def renderer(xy, direct, paths, keeper, styles, distance, xg):
    fig = Figure(figsize=(WIDTH/100, HEIGHT/100), dpi=75, facecolor=PAPER)
    FigureCanvasAgg(fig)
    field, clock, bg, label = layout(fig)
    update = comparison(fig, bg, label, distance, xg)
    players = []
    for j, (color, shape) in enumerate(styles):
        if j != keeper:
            trail = LineCollection([], colors=color, capstyle="round", zorder=3)
            field.add_collection(trail)
            players.append((j, color, trail, marker(field, 0, 0, shape, 18, color, WHITE)))
    ball = marker(field, 0, 0, "o", 13, GOLD, INK, 2.1, 12)
    keepers = []
    for j, color, ls, shape in [(0, BLUE, "-", "o"), (1, PURPLE, DASH, "D")]:
        line, = field.plot([], [], lw=4.2, c=color, ls=ls, zorder=7+j,
                           solid_capstyle="round", dash_capstyle="round")
        point = marker(field, 0, 0, shape, 14 if j else 18, color, WHITE, 1.6, 9+j)
        keepers.append((line, point))
    marker(field, *paths[0, 0], "o", 8, WHITE, INK, 1.8, 8)
    pitch = np.array(to_rgb(PITCH))
    last = len(xy)-1
    # Hollow markers fade as the provider extrapolates for longer.
    gaps = np.zeros_like(direct, dtype=int)
    for t, seen in enumerate(direct):
        gaps[t] = np.where(seen, 0, gaps[t-1]+1 if t else 1)
    opacity = np.where(direct, 1., np.maximum(.33, .55-.022*gaps))
    strength = np.minimum(opacity[:-1], opacity[1:])

    def draw(step):
        i = int(step)
        f, k = step-i, min(i+1, last)
        pos = (1-f)*xy[i] + f*xy[k]
        heads = (1-f)*paths[i] + f*paths[k]
        update(step, i, (1-f)*distance[i] + f*distance[k])

        # Preserve each tracking sample inside the trailing half second.
        start = max(0., step-FPS*.5)
        times = np.r_[start, np.arange(int(start)+1, int(np.ceil(step))), step]
        at = times.astype(int)
        mix = (times-at)[:, None, None]
        track = (1-mix)*xy[at] + mix*xy[np.minimum(at+1, last)]
        weight = 1 - (step-.5*(times[:-1]+times[1:]))/(FPS*.5)
        for j, color, trail, point in players:
            trail.set_segments(np.stack([track[:-1, j], track[1:, j]], axis=1))
            alpha = (weight*strength[at[:-1], j])[:, None]
            trail.set_color(pitch + alpha*(np.array(to_rgb(color))-pitch))
            trail.set_linewidths(1.9+3.7*weight)
            point.set_data([pos[j, 0]], [pos[j, 1]])
            seen = direct[int(step+.5), j]
            point.set_alpha((1-f)*opacity[i, j]+f*opacity[k, j])
            point.set_markerfacecolor(color if seen else PITCH)
            point.set_markeredgecolor(WHITE if seen else color)
            point.set_markeredgewidth(1.6 if seen else 2.8)
        ball.set_data([pos[-1, 0]], [pos[-1, 1]])
        for j, (line, point) in enumerate(keepers):
            line.set_data(*np.vstack([paths[:i+1, j], heads[j]]).T)
            point.set_data([heads[j, 0]], [heads[j, 1]])
            point.set_visible(j == 0 or step > 0)
        clock.set_text(f"{step/FPS:.2f} s   /   0.5×")
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes()

    return draw


def main():
    data = replay()
    draw = renderer(*data)
    target = ROOT / "outputs" / "phase_420.gif"
    target.parent.mkdir(exist_ok=True)
    # Four display frames per 10 Hz observation at 20 fps gives half speed.
    last = (len(data[0])-1)*4
    filters = ("scale=1200:930:flags=lanczos,split[a][b];[a]palettegen=stats_mode=full[p];"
               "[b][p]paletteuse=dither=none:diff_mode=rectangle")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", "1920x1488", "-r", "20", "-i", "pipe:0",
           "-filter_complex", filters, "-loop", "0", str(target)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for n in range(last+1):
            frame = draw(n/4)
            for _ in range(9 if n == 0 else 52 if n == last else 1):
                encoder.stdin.write(frame)
    check(encoder.returncode == 0, "FFmpeg failed to write the replay")
    print(target.relative_to(ROOT))


if __name__ == "__main__":
    main()
