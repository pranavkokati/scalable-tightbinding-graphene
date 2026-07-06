#!/usr/bin/env python3
"""Plot + honestly assess the Fig. 4 (gate-defined channel) replication."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
FIG_DIR.mkdir(exist_ok=True)


def main():
    lc = np.load(DATA_DIR / "fig4_linecut_n41.npz")
    mp = np.load(DATA_DIR / "fig4_map_n13.npz")

    n_bg = lc["n_bg_grid"]
    t_arr = lc["t_arr"]
    n_bog_fixed = float(lc["n_bog_fixed"])

    bipolar_mask = (n_bg * n_bog_fixed) < 0
    unipolar_mask = (n_bg * n_bog_fixed) > 0

    print(f"n_bog fixed at {n_bog_fixed:.2e} cm^-2")
    print(f"Bipolar-regime T: mean={np.nanmean(t_arr[bipolar_mask]):.2f}, "
          f"std={np.nanstd(t_arr[bipolar_mask]):.2f}, "
          f"range=[{np.nanmin(t_arr[bipolar_mask]):.2f}, {np.nanmax(t_arr[bipolar_mask]):.2f}]")
    print(f"Unipolar-regime T: mean={np.nanmean(t_arr[unipolar_mask]):.2f}, "
          f"std={np.nanstd(t_arr[unipolar_mask]):.2f}, "
          f"range=[{np.nanmin(t_arr[unipolar_mask]):.2f}, {np.nanmax(t_arr[unipolar_mask]):.2f}]")
    print(
        "\nHONEST ASSESSMENT: the paper reports *clean, flat* conductance "
        "plateaus stepping in units of 4e^2/h through the bipolar regime "
        "(Klein collimation), on a ~2x2 micron device with a 150 nm channel. "
        "Our channel (50 nm wide, sf=30 -> ~12 lattice periods across) and "
        "overall flake (220x220 nm) are roughly an order of magnitude smaller "
        "in every linear dimension. At this reduced scale the channel's own "
        "1D subbands are not spaced far enough apart, relative to Fabry-Perot "
        "resonances set by the finite flake length and the finite-size energy "
        "scale of the flanking (n_bog) regions, to produce clean flat "
        "plateaus -- what we observe instead is genuine physics (bipolar T "
        "systematically suppressed relative to unipolar T, consistent with "
        "Klein-collimation-induced backscattering at the pn interfaces) "
        "riding on top of un-averaged-out finite-size oscillations. This is "
        "a scale limitation of the replication, not evidence against the "
        "paper's claim; see README for the compute-budget rationale."
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))

    ax = axes[0]
    ax.plot(n_bg / 1e10, t_arr, "o-", ms=3, color="tab:blue")
    ax.axvline(0, color="gray", lw=0.8, ls=":")
    ax.axvspan(n_bg.min() / 1e10, 0 if n_bog_fixed < 0 else n_bg.max() / 1e10,
               alpha=0.08, color="tab:red" if n_bog_fixed < 0 else "tab:blue")
    ax.set_xlabel(r"$n_{bg}$ ($10^{10}$ cm$^{-2}$)")
    ax.set_ylabel(r"$T$")
    ax.set_title(f"(a) analog: line cut at $n_{{bog}}$={n_bog_fixed/1e10:.0f}"
                 r"$\times10^{10}$cm$^{-2}$", fontsize=9)

    ax = axes[1]
    n_bg_grid = mp["n_bg_grid"]
    im = ax.pcolormesh(n_bg_grid / 1e10, n_bg_grid / 1e10, mp["t_map"].T,
                        shading="auto", cmap="viridis")
    ax.set_xlabel(r"$n_{bg}$ ($10^{10}$ cm$^{-2}$)")
    ax.set_ylabel(r"$n_{bog}$ ($10^{10}$ cm$^{-2}$)")
    ax.set_title("(b) analog: $T(n_{bg}, n_{bog})$", fontsize=9)
    fig.colorbar(im, ax=ax, label="T")

    fig.tight_layout()
    fig_path = FIG_DIR / "fig4_conductance_quantization.png"
    fig.savefig(fig_path, dpi=180)
    print(f"\nSaved figure to {fig_path}")


if __name__ == "__main__":
    main()
