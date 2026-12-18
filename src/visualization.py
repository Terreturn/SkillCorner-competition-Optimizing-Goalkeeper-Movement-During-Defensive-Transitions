"""Development examples in goal-relative metres and a possession-level error comparison."""
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Arc, Rectangle

from .data import observed, valid

INK, TEAL, ORANGE, BLUE = "#193349", "#007863", "#c44b19", "#3857bc"


def _pitch(ax, depth, half_width):
    ax.set_aspect("equal")
    ax.set_xlim(-depth, 1.6)
    ax.set_ylim(-half_width, half_width)
    ax.set_facecolor("#eaf5ee")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    lines = dict(color="#a1bbaf", lw=1.2, zorder=0)
    ax.axvline(0, **lines)
    for d, w in [(16.5, 20.16), (5.5, 9.16)]:
        ax.add_patch(Rectangle((-d, -w), d, 2*w, fill=False, **lines))
    ax.add_patch(Arc((-11, 0), 18.3, 18.3, theta1=127, theta2=233, **lines))
    ax.scatter(-11, 0, s=9, color=lines["color"])
    ax.add_patch(Rectangle((0, -3.66), 1.2, 7.32, facecolor="white", edgecolor=INK))


def plot_scenario(match, window):
    """Draw the defending half before simulating any movements."""
    frame, players = match.tracks[window["start_frame"]]
    length, width = match.meta["pitch_length"], match.meta["pitch_width"]
    teams = {p["id"]: p["team_id"] for p in match.meta["players"]}
    fig, ax = plt.subplots(figsize=(6.7, 5.1), layout="constrained")
    _pitch(ax, length / 2, width / 2)
    ax.set_title(f"Phase {window['phase_index']}   /   Attack to the right", color=INK, loc="left")
    seen = set()
    for pid, point in [*players.items(), (None, frame["ball_data"])]:
        if not all(valid(point[k]) for k in ("x", "y")):
            continue
        x, y = window["sign"] * np.array([point["x"], point["y"]])
        if x < 0:
            continue
        if pid is None:
            label, color, marker = "Ball", INK, "o"
        elif pid == window["keeper_id"]:
            label, color, marker = "Keeper", BLUE, "s"
        elif teams[pid] == window["attacking_team_id"]:
            label, color, marker = "Attack", ORANGE, "^"
        else:
            label, color, marker = "Defence", TEAL, "o"
        face = color if observed(point) else "white"
        ax.scatter(x-length/2, y, s=48 if pid else 25, marker=marker, edgecolor=color,
                   facecolor=face, label=label if label not in seen else None, zorder=3 if pid else 4)
        seen.add(label)
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    plt.show()


def compare_paths(rows, *, animate=False):
    """Plot the same executed steps for both trajectories and the fixed baseline."""
    actions = [r for r in rows if "ax" in r]
    if not actions:
        raise ValueError("No executed action to plot")
    start = [actions[0]["x"], actions[0]["y"]]
    real = np.array([start] + [[r["actual_x"], r["actual_y"]] for r in actions])
    sim = np.array([start] + [[r["next_x"], r["next_y"]] for r in actions])
    time = np.arange(len(real)) / 10
    paths = np.vstack([real, sim])
    fig, (pitch, chart) = plt.subplots(1, 2, figsize=(9.5, 4), layout="constrained", gridspec_kw={"wspace": .12})
    _pitch(pitch, max(10, 2 - paths[:, 0].min()), max(6, abs(paths[:, 1]).max() + 1))
    pitch.set_title("Keeper paths   /   Goal on the right", color=INK, loc="left")
    actual, = pitch.plot([], [], color=BLUE, lw=2.5, marker="o", ms=5, markevery=[-1], label="Recorded")
    predicted, = pitch.plot([], [], "--", color=ORANGE, lw=2.5, marker="D", ms=4, markevery=[-1], label="Simulated")
    pitch.scatter(*start, marker="x", color=INK, s=50, zorder=4, label="Start")
    pitch.legend(loc="lower left", frameon=False, fontsize=8)
    chart.set_title("Distance from the recorded keeper", color=INK, loc="left")
    for key, color, name in [("baseline", "#718197", "Fixed start"), ("error", ORANGE, "Simulated")]:
        chart.plot(time, [0.] + [r[key] for r in actions], color=color, lw=2, label=name)
    chart.set(xlabel="Elapsed time (s)", ylabel="Error (m)", xlim=(0, time[-1]), ylim=(0, None))
    chart.spines[["top", "right"]].set_visible(False)
    chart.grid(axis="y", color="#e0e7eb")
    chart.legend(frameon=False, loc="upper left")
    cursor = chart.axvline(0, color=INK, lw=1, visible=animate)

    def draw(i):
        actual.set_data(*real[:i+1].T)
        predicted.set_data(*sim[:i+1].T)
        cursor.set_xdata([time[i]] * 2)

    if animate:
        movie = FuncAnimation(fig, draw, frames=len(time), interval=200, repeat=False)
        plt.close(fig)
        return HTML(movie.to_jshtml(default_mode="once"))
    draw(len(actions))
    plt.show()


def plot_results(results):
    """Compare saved primary-sample ADE across the four evaluation matches."""
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    y = np.arange(len(results))
    for key, color, name in [("baseline_m", "#718197", "Fixed start"), ("ade_m", TEAL, "Simulated")]:
        values = [r[key] for r in results.values()]
        ax.scatter(values, y, s=55, color=color, label=name, zorder=3)
        for i, value in enumerate(values):
            ax.text(value, i + .21, f"{value:.2f}", color=color, ha="center", va="top", fontsize=9)
    for i, row in enumerate(results.values()):
        ax.plot([row["ade_m"], row["baseline_m"]], [i, i], color="#c4cdd3", lw=2)
    ax.set_yticks(y, [f"{k}   (n={r['possessions']})" for k, r in results.items()])
    ax.set(xlim=(0, None), ylim=(-.6, len(results)-.4), xlabel="Average displacement error (m)")
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK)
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    plt.show()
