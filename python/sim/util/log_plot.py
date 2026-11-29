# python python/sim/util/log_plot.py --log python/sim/log/main.npz --t0 2 --t1 10

import argparse

import numpy as np
import matplotlib.pyplot as plt

LEG_NAMES = ("FL", "FR", "BR", "BL")


def _gait_change_times(t, gait):
    """Times where the logged gait name changes (and the new name)."""
    out = []
    for k in range(1, len(gait)):
        if gait[k] != gait[k - 1]:
            out.append((t[k], str(gait[k])))
    return out


def _mark_gaits(axes, changes):
    for tc, name in changes:
        for ax in axes:
            ax.axvline(tc, color="tab:red", ls="--", lw=0.8, alpha=0.6)
        axes[0].text(tc, 1.0, f" {name}", transform=axes[0].get_xaxis_transform(), va="bottom", fontsize=8, color="tab:red")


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

    F = d["forces"][mask]
    S = d["swing"][mask] if "swing" in d.files else None
    gait = d["gait"][mask] if "gait" in d.files else None
    tm = t[mask]
    changes = _gait_change_times(tm, gait) if gait is not None else []

    # --- foot forces: one subplot per axis, all legs ---
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7))
    for j, (ax, name) in enumerate(zip(axes, ("Fx", "Fy", "Fz"))):
        for i, leg in enumerate(LEG_NAMES):
            ax.plot(tm, F[:, i, j], label=leg)
        ax.set_ylabel(f"{name} (N)")
        ax.set_title(f"{name} - all legs")
        ax.legend(ncol=4, loc="upper right")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    _mark_gaits(axes, changes)
    fig.tight_layout()

    # --- pitch / roll / stance count ---
    if "pitch" in d.files and "roll" in d.files:
        # unwrap on the full log, then window (avoids false +-360 deg jumps)
        pitch = np.degrees(np.unwrap(d["pitch"]))[mask]
        roll = np.degrees(np.unwrap(d["roll"]))[mask]

        rows = 3 if S is not None else 2
        ratios = [3, 3, 1][:rows]
        fig2, axs = plt.subplots(rows, 1, sharex=True, figsize=(9, 7), gridspec_kw={"height_ratios": ratios})
        ax_p, ax_r = axs[0], axs[1]

        ax_p.plot(tm, pitch)
        ax_p.set_ylabel("Pitch (deg)")
        ax_p.set_title("Body pitch")

        ax_r.plot(tm, roll, color="tab:orange")
        ax_r.set_ylabel("Roll (deg)")
        ax_r.set_title("Body roll")

        if S is not None:
            ax_n = axs[2]
            n_stance = 4 - S.sum(axis=1)             # legs on the ground at each sample
            ax_n.step(tm, n_stance, where="post", color="k")
            ax_n.set_ylabel("Stance legs")
            ax_n.set_yticks(range(0, 5))
            ax_n.set_ylim(-0.2, 4.2)
        axs[-1].set_xlabel("Time (s)")

        for ax in axs:
            ax.grid(True, alpha=0.3)
        _mark_gaits(list(axs), changes)
        fig2.tight_layout()
    else:
        print("log has no pitch/roll: add them to Logger and rerun the sim")

    # --- applied foot offsets ---
    if "offsets" in d.files:
        O = d["offsets"][mask]
        fig3, axes3 = plt.subplots(3, 1, sharex=True, figsize=(9, 7))
        for j, (ax, name) in enumerate(zip(axes3, ("X", "Y", "Z"))):
            for i, leg in enumerate(LEG_NAMES):
                ax.plot(tm, O[:, i, j], label=leg)
            ax.set_ylabel(f"{name} (mm)")
            ax.set_title(f"{name} offset - all legs (leg frame)")
            ax.legend(ncol=4, loc="upper right")
            ax.grid(True, alpha=0.3)
        axes3[-1].set_xlabel("Time (s)")
        _mark_gaits(axes3, changes)
        fig3.tight_layout()
    else:
        print("log has no offsets: add them to Logger and rerun the sim")

    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=str, default="python/sim/log/main.npz", help="path to log .npz file")
    ap.add_argument("--t0", type=float, default=2, help="window start (s); default: log start")
    ap.add_argument("--t1", type=float, default=None, help="window end (s); default: log end")
    plot(ap.parse_args())