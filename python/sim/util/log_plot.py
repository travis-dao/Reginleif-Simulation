# python python/sim/util/log_plot.py --log python/sim/log/main.npz --t0 6 --t1 9

import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons

LEG_NAMES = ("FL", "FR", "BR", "BL")

# Keys sharing a unit share a y-axis. "stance" is first so it is drawn underneath.
UNITS = {
    "stance": "Feet in stance",
    "height": "Height (m)",
    "vel": "Vertical velocity (m/s)",
    "angle": "Angle (deg)",
    "force": "Force (N)",
    "foot": "Foot rel. hip (mm)",
    "bool": "Solve success",
}


def build_signals(d, mask):
    """Return {name: (unit, data, linestyle)}. data is (T,) or (T, 4) for per-leg."""
    signals = {}

    def add(name, key, unit, convert=lambda a: a, style="-"):
        if key in d:
            signals[name] = (unit, convert(d[key])[mask], style)

    def angle(a):
        # Unwrap to avoid artificial jumps at +/- pi.
        return np.rad2deg(np.unwrap(a))

    add("stance", "stance", "stance", lambda a: a.astype(float))
    add("pos_z", "pos_z", "height")
    add("z_ref", "z_ref", "height", style="--")
    add("vz", "vz", "vel")
    add("roll", "roll", "angle", angle)
    add("pitch", "pitch", "angle", angle)
    add("yaw", "yaw", "angle", angle)
    for j, name in enumerate(("Fx", "Fy", "Fz")):
        add(name, "forces", "force", lambda a, j=j: a[:, :, j])
    add("fz_sum", "fz_sum", "force")
    add("mg", "mg", "force", style="--")
    for j, name in enumerate(("foot_x", "foot_y", "foot_z")):
        add(name, "foot_hip", "foot", lambda a, j=j: a[:, :, j] * 1e3)
    add("success", "success", "bool", lambda a: a.astype(float))
    return signals


class TogglePlot:
    def __init__(self, tm, signals):
        self.tm = tm
        self.signals = signals
        self.fig = plt.figure(figsize=(15, 8))
        self.ax = self.fig.add_axes([0.2, 0.09, 0.7, 0.86])
        self.twins = []

        names = list(signals)
        default_on = [n in ("stance", "yaw") for n in names]
        self.fig.text(0.01, 0.965, "Signals", weight="bold")
        self.key_boxes = CheckButtons(
            self.fig.add_axes([0.01, 0.28, 0.1, 0.67]), names, default_on)
        self.fig.text(0.01, 0.235, "Legs", weight="bold")
        self.leg_boxes = CheckButtons(
            self.fig.add_axes([0.01, 0.05, 0.1, 0.17]), LEG_NAMES, [True] * 4)

        self.key_boxes.on_clicked(lambda _: self.draw())
        self.leg_boxes.on_clicked(lambda _: self.draw())
        self.draw(keep_xlim=False)

    def draw(self, keep_xlim=True):
        xlim = self.ax.get_xlim()
        for twin in self.twins:
            twin.remove()
        self.twins = []
        self.ax.clear()

        on = [n for n, s in zip(self.signals, self.key_boxes.get_status()) if s]
        legs = [i for i, s in enumerate(self.leg_boxes.get_status()) if s]
        units = [u for u in UNITS if any(self.signals[n][0] == u for n in on)]

        # Make room on the right for one y-axis per extra unit.
        right = 0.95 - 0.06 * max(len(units) - 1, 0)
        self.ax.set_position([0.17, 0.09, right - 0.17, 0.86])

        handles = []
        color = 0
        axis = self.ax
        for k, unit in enumerate(units):
            if k > 0:
                axis = self.ax.twinx()
                axis.spines["right"].set_position(("axes", 1 + 0.085 * (k - 1)))
                self.twins.append(axis)
            axis.set_ylabel(UNITS[unit])

            for name in on:
                sig_unit, data, style = self.signals[name]
                if sig_unit != unit:
                    continue
                if unit == "stance":
                    # One lane per leg, filled while the foot is in stance.
                    for i in legs:
                        handles.append(axis.fill_between(
                            self.tm, i, i + 0.8 * data[:, i], step="post",
                            alpha=0.25, color=f"C{color % 10}",
                            label=f"stance {LEG_NAMES[i]}"))
                        color += 1
                    axis.set_yticks([i + 0.4 for i in range(4)], labels=LEG_NAMES)
                    axis.set_ylim(-0.1, 4)
                    continue
                columns = ([(f"{name} {LEG_NAMES[i]}", data[:, i]) for i in legs]
                           if data.ndim == 2 else [(name, data)])
                for label, y in columns:
                    handles += axis.plot(
                        self.tm, y, style, color=f"C{color % 10}", label=label,
                        drawstyle="steps-post" if unit == "bool" else "default")
                    color += 1

        self.ax.set_xlabel("Time (s)")
        self.ax.grid(True, alpha=0.3)
        if keep_xlim:
            self.ax.set_xlim(xlim)  # keep the current zoom when toggling
        if handles:
            axis.legend(handles=handles, loc="upper right", ncol=4, fontsize=8)
        self.fig.canvas.draw_idle()


def plot(args):
    d = np.load(args.log)
    t = d["t"]
    if len(t) == 0:
        print("log is empty")
        return

    t0 = args.t0 if args.t0 is not None else t[0]
    t1 = args.t1 if args.t1 is not None else t[-1]
    mask = (t >= t0) & (t <= t1)
    if not mask.any():
        print(f"no samples in [{t0}, {t1}] s (log spans {t[0]:.2f}..{t[-1]:.2f} s)")
        return

    app = TogglePlot(t[mask], build_signals(d, mask))  # keep a reference for the buttons
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=str, default="python/sim/log/main.npz", help="path to log .npz file")
    ap.add_argument("--t0", type=float, default=3, help="window start (s); default: 3")
    ap.add_argument("--t1", type=float, default=10, help="window end (s); default: 10")
    plot(ap.parse_args())