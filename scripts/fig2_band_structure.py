#!/usr/bin/env python3
"""
Reproduce the physics of Fig. 2 of Liu et al., PRL 114, 036601 (2015):
band-structure invariance of an armchair graphene ribbon under the sf=1 ->
sf=4 scaling of Eq. (1), with and without a uniform out-of-plane field Bz.

IMPORTANT SCALE NOTE (read this before comparing numbers to the paper)
-----------------------------------------------------------------------
The paper uses a 200-nm-wide ribbon, Na = 800 chains at sf = 1 and Na = 200
chains at sf = 4. Diagonalizing an 800-chain (1600-orbital) ribbon at every
k-point is computationally expensive to do interactively many times over in
a resource-constrained sandbox (~1.3 s per k-point for a dense 1600x1600
eigensolve). Because the *scaling relation itself* (Eq. 1) makes no
reference to the absolute ribbon width -- it is an exact statement about
the reduced Hamiltonian's *dispersion*, valid for any width so long as the
ribbon is still "wide" compared to the lattice constant -- we reproduce the
identical scaling test at a smaller, computationally light width:

    NA_SF1 = 248  (sf = 1, bond length a0)         width ~ 30.4 nm
    NA_SF4 = 62   (sf = 4, bond length 4*a0)       same physical width

    Na = 248/62 both satisfy Na mod 3 == 2, the metallic-armchair-ribbon
    condition (no confinement gap at k=0). 800 mod 3 == 2 and 200 mod 3 == 2
    as well, so this mirrors the paper's own choice of a gapless armchair
    ribbon.

    Na_sf1 / Na_sf4 = 4 = sf,  exactly mirroring the paper's 800/200 = 4.

This keeps the qualitative and quantitative claims of the paper
(band-structure invariance, Peierls-substitution / Landau-level invariance)
fully intact and fully checkable, while running in seconds rather than
minutes. See tests/test_bandstructure.py for the automated pass/fail
version of this same check.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stbg import constants, ribbon, scaling  # noqa: E402

A0 = constants.A0_NM
T0 = constants.T0_EV
VF0 = constants.VF0_DERIVED_M_S

NA_SF1 = 248
NA_SF4 = 62
SF = 4


def compute_panel(bz_tesla: float, ky_max: float, n_ky: int):
    ky = np.linspace(-ky_max, ky_max, n_ky)

    lat1 = ribbon.build_armchair_lattice(A0, na=NA_SF1)
    t1 = scaling.scaled_hopping(1, T0)
    e1 = ribbon.band_structure(lat1, ky, t1, bz_tesla=bz_tesla)

    a4 = scaling.scaled_lattice_constant(SF, A0)
    t4 = scaling.scaled_hopping(SF, T0)
    lat4 = ribbon.build_armchair_lattice(a4, na=NA_SF4)
    e4 = ribbon.band_structure(lat4, ky, t4, bz_tesla=bz_tesla)

    return ky, e1, e4


def dirac_line(ky, vf=VF0):
    """E(k) = +- hbar vF k, the bulk linear Dirac dispersion (paper's continuum model)."""
    hbar_vf_ev_nm = (constants.HBAR * vf) / constants.EV * 1e9  # eV*nm
    return hbar_vf_ev_nm * ky, -hbar_vf_ev_nm * ky


def landau_levels(bz_tesla, n_max=6, vf=VF0):
    e_ev, n_values = scaling.landau_level_energies_ev(n_max, bz_tesla, vf)
    return e_ev


def main():
    out_dir = Path(__file__).resolve().parents[1] / "figures"
    out_dir.mkdir(exist_ok=True)
    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(exist_ok=True)

    t_start = time.time()
    print("Computing Bz = 0 panel ...")
    ky_a, e1_a, e4_a = compute_panel(bz_tesla=0.0, ky_max=0.20, n_ky=121)
    print(f"  done in {time.time()-t_start:.1f} s")

    t_start = time.time()
    print("Computing Bz = 5 T panel ...")
    ky_b, e1_b, e4_b = compute_panel(bz_tesla=5.0, ky_max=1.0, n_ky=121)
    print(f"  done in {time.time()-t_start:.1f} s")

    np.savez(
        data_dir / "fig2_bandstructure.npz",
        ky_a=ky_a, e1_a=e1_a, e4_a=e4_a,
        ky_b=ky_b, e1_b=e1_b, e4_b=e4_b,
    )
    print(f"Saved raw data to {data_dir / 'fig2_bandstructure.npz'}")

    # --- Quantitative verification -----------------------------------
    # (1) Zero-field: compare sf=1 vs sf=4 bands within |E|<0.1 eV band-by-band
    mid1 = e1_a.shape[1] // 2
    mid4 = e4_a.shape[1] // 2
    n_compare = min(6, mid4)  # sf=4 has fewer atoms -> fewer bands available
    sel1 = e1_a[:, mid1 - n_compare: mid1 + n_compare]
    sel4 = e4_a[:, mid4 - n_compare: mid4 + n_compare]
    max_abs_diff_mev = np.max(np.abs(sel1 - sel4)) * 1000
    print(f"\n[Check 1] max |E_sf1 - E_sf4| over the {2*n_compare} bands "
          f"nearest E=0, |ky|<=0.20/nm: {max_abs_diff_mev:.2f} meV")

    # (2) Field: compare Landau plateaus of sf=1 and sf=4 tight-binding
    #     ribbons against the *continuum* Dirac Landau-level formula.
    ll_continuum = landau_levels(5.0, n_max=5)
    # crude plateau extraction: median of each band over the flat region |ky|<0.3
    flat_mask = np.abs(ky_b) < 0.3
    plateaus_1 = np.median(e1_b[flat_mask], axis=0)
    plateaus_4 = np.median(e4_b[flat_mask], axis=0)
    close_to_ll = []
    for ll in ll_continuum:
        if abs(ll) > 0.15:
            continue
        d1 = np.min(np.abs(plateaus_1 - ll))
        d4 = np.min(np.abs(plateaus_4 - ll))
        close_to_ll.append((ll, d1, d4))
    print("\n[Check 2] relativistic Landau levels (Bz=5T) vs tight-binding plateaus:")
    print(f"{'E_LL continuum (meV)':>22} {'|dE| sf=1 (meV)':>18} {'|dE| sf=4 (meV)':>18}")
    for ll, d1, d4 in close_to_ll:
        print(f"{ll*1000:22.2f} {d1*1000:18.2f} {d4*1000:18.2f}")

    # (3) The paper's actual claim is sf=1 vs sf=4 SELF-consistency (not
    #     agreement with the idealized bulk continuum formula, which is
    #     itself only exact for an infinite sheet). Compare the tight-
    #     binding plateaus of sf=1 and sf=4 directly to each other.
    print("\n[Check 3] sf=1 vs sf=4 tight-binding plateaus, compared directly "
          "to each other (this is the paper's actual claim):")
    n_ll_compare = min(9, len(plateaus_1), len(plateaus_4))
    c1 = np.sort(plateaus_1)
    c4 = np.sort(plateaus_4)
    mid_c1, mid_c4 = len(c1) // 2, len(c4) // 2
    half = n_ll_compare // 2
    d_direct = np.abs(c1[mid_c1 - half: mid_c1 + half + 1] - c4[mid_c4 - half: mid_c4 + half + 1])
    print(f"  max |E_sf1 - E_sf4| across {len(d_direct)} plateaus nearest E=0: "
          f"{np.max(d_direct)*1000:.2f} meV")
    print(f"  mean |E_sf1 - E_sf4|: {np.mean(d_direct)*1000:.2f} meV")

    # --- Plot ----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))

    ax = axes[0]
    ax.plot(ky_a, e1_a, color="k", lw=0.8, label="_nolegend_")
    ax.plot(ky_a, e4_a, color="tab:blue", lw=1.2, ls="--", label="_nolegend_")
    kx_line = np.linspace(-0.20, 0.20, 5)
    e_up, e_dn = dirac_line(kx_line)
    ax.plot(kx_line, e_up, color="tab:red", lw=1.0, ls=":")
    ax.plot(kx_line, e_dn, color="tab:red", lw=1.0, ls=":")
    ax.set_xlim(-0.20, 0.20)
    ax.set_ylim(-0.2, 0.2)
    ax.set_xlabel(r"$k_y$ (nm$^{-1}$)")
    ax.set_ylabel(r"$E_k$ (eV)")
    ax.set_title(f"(a) $B_z=0$: sf=1 (Na={NA_SF1}, black) vs sf=4 (Na={NA_SF4}, blue dashed)")
    ax.plot([], [], color="k", lw=0.8, label="genuine (sf=1)")
    ax.plot([], [], color="tab:blue", lw=1.2, ls="--", label="scaled (sf=4)")
    ax.plot([], [], color="tab:red", lw=1.0, ls=":", label="Dirac")
    ax.legend(fontsize=7, loc="upper center", ncol=3)

    ax = axes[1]
    ax.plot(ky_b, e1_b, color="k", lw=0.8)
    ax.plot(ky_b, e4_b, color="tab:blue", lw=1.2, ls="--")
    for ll in ll_continuum:
        ax.axhline(ll, color="tab:red", lw=0.7, ls=":")
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.2, 0.2)
    ax.set_xlabel(r"$k_y$ (nm$^{-1}$)")
    ax.set_title(r"(b) $B_z=5$ T: Landau levels")

    fig.tight_layout()
    fig_path = out_dir / "fig2_band_structure_invariance.png"
    fig.savefig(fig_path, dpi=180)
    print(f"\nSaved figure to {fig_path}")


if __name__ == "__main__":
    main()
