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


def _plot_diagnostics(d, mask, tm):
    # Body height and reference.
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(tm, d["pos_z"][mask], label="pos_z")
    ax.plot(tm, d["z_ref"][mask], "--", label="z_ref")
    ax.set_ylabel("Height (m)")
    ax.set_title("Body height vs reference")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    # Vertical velocity.
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(tm, d["vz"][mask], label="vz")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_ylabel("Vertical velocity (m/s)")
    ax.set_title("Body vertical velocity")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    # Roll and pitch.
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(tm, d["roll"][mask], label="roll")
    ax.plot(tm, d["pitch"][mask], label="pitch")
    ax.set_ylabel("Angle (rad)")
    ax.set_title("Body attitude")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    # Sum of vertical foot forces against robot weight.
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(tm, d["fz_sum"][mask], label=r"sum of foot $F_z$")
    ax.plot(tm, d["mg"][mask], "--", label=r"$m g$")
    ax.set_ylabel("Force (N)")
    ax.set_title(r"Total vertical ground force vs robot weight ($m g$)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    # Solver status is shown as a step plot so failed solves are visible.
    fig, ax = plt.subplots(figsize=(9, 2.5))
    ax.step(tm, d["success"][mask].astype(int), where="post", label="res.success")
    ax.set_yticks([0, 1], labels=["False", "True"])
    ax.set_ylim(-0.2, 1.2)
    ax.set_ylabel("Solve status")
    ax.set_title("MPC solve success")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

def _plot_stance_summary(d, mask, tm):
    """Body height, stance pattern per leg, and total vertical force on one time axis."""
    fig, (ax_z, ax_s, ax_f) = plt.subplots(
        3, 1, sharex=True, figsize=(10, 8),
        gridspec_kw={"height_ratios": [2, 1.5, 2]},
    )

    # Body height.
    ax_z.plot(tm, d["pos_z"][mask], label="pos_z")
    if "z_ref" in d:
        ax_z.plot(tm, d["z_ref"][mask], "--", label="z_ref")
    ax_z.set_ylabel("Height (m)")
    ax_z.set_title("Body height")
    ax_z.grid(True, alpha=0.3)
    ax_z.legend(loc="upper right")

    # Gait diagram: one row per leg, filled where the foot is in stance.
    stance = d["stance"][mask].astype(float)  # (T, 4)
    for i, leg in enumerate(LEG_NAMES):
        ax_s.fill_between(tm, i, i + 0.8 * stance[:, i], step="post", alpha=0.8)
    ax_s.set_yticks([i + 0.4 for i in range(4)], labels=LEG_NAMES)
    ax_s.set_ylim(-0.1, 4)
    ax_s.set_title("Feet in stance")
    ax_s.grid(True, axis="x", alpha=0.3)

    # Total commanded vertical force vs weight.
    ax_f.plot(tm, d["fz_sum"][mask], label=r"sum of foot $F_z$")
    if "mg" in d:
        ax_f.plot(tm, d["mg"][mask], "--", label=r"$m g$")
    ax_f.set_ylabel("Force (N)")
    ax_f.set_title(r"Sum of $F_z$")
    ax_f.set_xlabel("Time (s)")
    ax_f.grid(True, alpha=0.3)
    ax_f.legend(loc="upper right")

    fig.tight_layout()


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

    tm = t[mask]

    # Existing per-leg force and foot-position plots.
    if "forces" in d:
        _plot_per_axis(tm, d["forces"][mask], ("Fx", "Fy", "Fz"),
                       "{} (N)", "{} - ground force, all legs")
    if "foot_hip" in d:
        _plot_per_axis(tm, d["foot_hip"][mask] * 1e3, ("x", "y", "z"),
                       "{} (mm)", "foot {} relative to hip, all legs")

    # Diagnostic keys are optional to keep older .npz logs usable.
    diagnostic_keys = ("pos_z", "z_ref", "vz", "roll", "pitch", "success", "fz_sum", "mg")
    if all(key in d for key in diagnostic_keys):
        _plot_diagnostics(d, mask, tm)
    else:
        missing = [key for key in diagnostic_keys if key not in d]
        print("log lacks diagnostic fields; re-run with the updated logger. Missing: " + ", ".join(missing))

    if all(key in d for key in ("pos_z", "fz_sum", "stance")):
        _plot_stance_summary(d, mask, tm)
    else:
        print("log lacks 'stance' (or pos_z/fz_sum); re-run the sim with the updated logger.")

    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=str, default="python/sim/log/main.npz", help="path to log .npz file")
    ap.add_argument("--t0", type=float, default=2, help="window start (s); default: 2")
    ap.add_argument("--t1", type=float, default=None, help="window end (s); default: log end")
    plot(ap.parse_args())
