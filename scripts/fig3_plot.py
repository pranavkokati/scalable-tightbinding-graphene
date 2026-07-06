#!/usr/bin/env python3
"""Plot + sanity-check the conductance maps computed by fig3_conductance_map.py."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
FIG_DIR.mkdir(exist_ok=True)


def load(tag):
    d = np.load(DATA_DIR / f"fig3_{tag}.npz")
    return d["vgrid"], d["g_map"], d["t_map"], d["done_mask"]


def main():
    vgrid0, g0, t0, done0 = load("bz0.0_sf40.0_n15")
    vgrid2, g2, t2, done2 = load("bz0.2_sf40.0_n15")

    print(f"Bz=0 map complete: {done0.sum()}/{done0.size}")
    print(f"Bz=0.2T map complete: {done2.sum()}/{done2.size}")

    # --- Quantitative checks -------------------------------------------------
    n = len(vgrid0)
    unipolar_corner_g0 = np.nanmean([g0[0, 0], g0[-1, -1]])   # VL=VR=-6 and VL=VR=+6
    bipolar_corner_g0 = np.nanmean([g0[0, -1], g0[-1, 0]])     # VL=-6,VR=+6 and VL=+6,VR=-6
    cnp_g0 = g0[n // 2, n // 2]
    print("\n[Check] Bz=0 conductance (e^2/h):")
    print(f"  unipolar corners (VL=VR=+-6V): mean G = {unipolar_corner_g0:.2f}")
    print(f"  bipolar corners  (VL=-VR=+-6V): mean G = {bipolar_corner_g0:.2f}")
    print(f"  charge-neutrality point (VL=VR=0): G = {cnp_g0:.4f}")
    print("  Expectation from the paper's physics: unipolar > bipolar > CNP (~0).")
    print(f"  Observed ordering satisfied: "
          f"{unipolar_corner_g0 > bipolar_corner_g0 > cnp_g0}")

    # --- Plot ------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, (vgrid, g, title) in zip(
        axes,
        [
            (vgrid0, g0, r"(c),(d) analog: $G(V_R,V_L)$, $B_z=0$, sf=40"),
            (vgrid2, g2, r"(e),(f) analog: $G(V_R,V_L)$, $B_z=0.2$ T, sf=40"),
        ],
    ):
        im = ax.pcolormesh(vgrid, vgrid, g.T, shading="auto", cmap="RdBu_r",
                            vmin=0, vmax=np.nanpercentile(g, 95))
        ax.set_xlabel(r"$V_R$ (V)")
        ax.set_ylabel(r"$V_L$ (V)")
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, label=r"$G$ ($e^2/h$)")
    fig.tight_layout()
    fig_path = FIG_DIR / "fig3_conductance_maps.png"
    fig.savefig(fig_path, dpi=180)
    print(f"\nSaved figure to {fig_path}")


if __name__ == "__main__":
    main()
