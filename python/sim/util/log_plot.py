# python python/sim/util/log_plot.py --log python/sim/log/main.npz --t0 2 --t1 10

import argparse

import numpy as np
import matplotlib.pyplot as plt

LEG_NAMES = ("FL", "FR", "BR", "BL")


def _plot_per_axis(tm, data, names, ylabel_fmt, title_fmt, xlabel="Time (s)"):
    """One subplot per axis (x/y/z), all legs overlaid. data: (T, 4, 3)."""
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7))
    for j, (ax, name) in enumerate(zip(axes, names)):
        for i, leg in enumerate(LEG_NAMES):
            ax.plot(tm, data[:, i, j], label=leg)
        ax.set_ylabel(ylabel_fmt.format(name))
        ax.set_title(title_fmt.format(name))
        ax.legend(ncol=4, loc="upper right")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel(xlabel)
    fig.tight_layout()
    return fig


def plot(args):
    d = np.load(args.log)
    t = d["t"]
    if len(t) == 0:
        print("log is empty")
        return

    # time window (default: whole log)
    t0 = args.t0 if args.t0 is not None else t[0]
    t1 = args.t1 if args.t1 is not None else t[-1]
    mask = (t >= t0) & (t <= t1)
    if not mask.any():
        print(f"no samples in [{t0}, {t1}] s (log spans {t[0]:.2f}..{t[-1]:.2f} s)")
        return

    tm = t[mask]

    # --- ground forces (world frame): one subplot per axis, all legs ---
    F = d["forces"][mask]
    _plot_per_axis(tm, F, ("Fx", "Fy", "Fz"), "{} (N)", "{} - ground force, all legs")

    # --- foot position relative to the hip (leg frame), in mm ---
    P = d["foot_hip"][mask] * 1e3
    _plot_per_axis(tm, P, ("x", "y", "z"), "{} (mm)", "foot {} relative to hip, all legs")

    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=str, default="python/sim/log/main.npz", help="path to log .npz file")
    ap.add_argument("--t0", type=float, default=2, help="window start (s); default: 2")
    ap.add_argument("--t1", type=float, default=None, help="window end (s); default: log end")
    plot(ap.parse_args())