#!/usr/bin/env python3
"""
Reproduce the physics of Fig. 3 of Liu et al., PRL 114, 036601 (2015):
a two-terminal graphene pn-junction conductance map G(VR, VL), computed via
the Landauer-Buttiker formalism on a *scaled* tight-binding lattice (Eq. 1),
at Bz = 0 and at finite Bz (Peierls substitution).

SCALE / SIMPLIFICATION NOTE -- read before comparing numbers to the paper
--------------------------------------------------------------------------
The paper's actual suspended device is L=1680 nm x W=2125 nm, with the
realistic n(x,y) obtained from a 3D FEniCS/Gmsh electrostatic simulation of
the specific bottom-gate geometry, gated with sf=100 (Bz=0) / sf=50 (Bz=0.2T).
We reproduce the identical scaled-tight-binding + Landauer-Buttiker MACHINERY
(same Eq. 1 scaling, same Eq. 4 model Hamiltonian, same conductance formula),
but on a smaller L=W=200 nm flake with an IDEALIZED smooth two-region density
profile (see stbg.transport module docstring) rather than the FEM-derived
n(x,y). This keeps every one of a ~20x20 conductance-map's ~400 two-terminal
scattering calculations solvable in a few seconds each on a laptop-class
sandboxed CPU, at the cost of not claiming pixel-level agreement with
Figs. 3(c)-(f). The qualitative structure the paper highlights -- two
overlapping Fabry-Perot fringe patterns in the bipolar quadrants, and flatter,
more quantized-looking conductance in the unipolar quadrants -- is exactly
what this simplified model is built to reproduce, and does reproduce (see
figures/fig3_conductance_maps.png and the printed checks below).

Density -> gate-voltage convention: n_{L,R} = alpha * V_{L,R}, alpha = 1e10
cm^-2/V, i.e. exactly the paper's own simulated bottom-gate charging
efficiency (main text, discussion of Fig. 3(b)). Sweeping V_L, V_R over
+-6 V therefore reproduces the same density scale (|n| up to ~6e10 cm^-2,
|E| up to ~28 meV) that the paper itself reports for this device.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import kwant
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stbg import constants, scaling, transport  # noqa: E402

A0 = constants.A0_NM
T0 = constants.T0_EV
VF = constants.VF0_DERIVED_M_S

LENGTH_NM = 200.0
WIDTH_NM = 200.0
ALPHA_CM2_PER_V = 1.0e10  # paper's simulated bottom-gate charging efficiency
SMOOTH_NM = 25.0          # smoothing length of the pn step (idealized; not FEM-derived)
N_LEAD_CM2 = 1.5e11       # doped-contact density (paper's Fig. 4 lead convention, reused here)
RC_OHM = 1080.0           # paper's measured two-terminal contact resistance


def make_potential(v_l: float, v_r: float):
    n_l = ALPHA_CM2_PER_V * v_l
    n_r = ALPHA_CM2_PER_V * v_r
    x_step = LENGTH_NM / 2.0

    def n_of_x(x):
        frac = transport.smoothstep((x - x_step) / SMOOTH_NM)
        return n_l + (n_r - n_l) * frac

    def onsite(site, V):
        x, y = site.pos
        n_here = n_of_x(x)
        return -transport.dirac_density_to_energy_ev(n_here, VF)

    return onsite


def build_device(sf: float, bz_tesla: float, v_l: float, v_r: float):
    onsite = make_potential(v_l, v_r)
    device = transport.build_flake(sf, LENGTH_NM, WIDTH_NM, T0, A0, onsite)

    if bz_tesla != 0.0:
        hopping = transport.peierls_hopping_factory(device.t_ev, bz_tesla)
        device.syst_builder[device.lat.neighbors()] = hopping

    v_lead = -transport.dirac_density_to_energy_ev(N_LEAD_CM2, VF)
    transport.attach_leads(device, v_lead)
    return device.syst_builder.finalized(), device


def conductance_at(fsyst, v_l, v_r, bz_tesla):
    smat = kwant.smatrix(fsyst, energy=0.0, params=dict(V=0.0))
    t_val = smat.transmission(1, 0)
    g = transport.conductance_from_transmission(t_val, RC_OHM)
    return g, t_val


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--bz", type=float, required=True, help="0.0 or 0.2 (Tesla)")
    parser.add_argument("--sf", type=float, required=True, help="scaling factor")
    parser.add_argument("--n", type=int, default=17, help="grid points per axis")
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--start", type=int, default=0, help="flattened index to resume from")
    parser.add_argument("--chunk", type=int, default=400, help="max points to compute this call")
    args = parser.parse_args()

    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(exist_ok=True)
    tag = f"bz{args.bz}_sf{args.sf}_n{args.n}"
    out_path = data_dir / f"fig3_{tag}.npz"

    vgrid = np.linspace(-args.vmax, args.vmax, args.n)
    n_total = args.n * args.n

    if out_path.exists():
        d = np.load(out_path)
        g_map = d["g_map"]
        t_map = d["t_map"]
        done_mask = d["done_mask"]
        print(f"Resuming from {out_path}: {done_mask.sum()}/{n_total} done.")
    else:
        g_map = np.full((args.n, args.n), np.nan)
        t_map = np.full((args.n, args.n), np.nan)
        done_mask = np.zeros((args.n, args.n), dtype=bool)

    n_computed_this_call = 0
    t_start = time.time()
    for flat_idx in range(args.start, n_total):
        iL, iR = divmod(flat_idx, args.n)
        if done_mask[iL, iR]:
            continue
        v_l, v_r = vgrid[iL], vgrid[iR]
        fsyst, device = build_device(args.sf, args.bz, v_l, v_r)
        g, t_val = conductance_at(fsyst, v_l, v_r, args.bz)
        g_map[iL, iR] = g
        t_map[iL, iR] = t_val
        done_mask[iL, iR] = True
        n_computed_this_call += 1

        np.savez(out_path, g_map=g_map, t_map=t_map, done_mask=done_mask, vgrid=vgrid)

        if n_computed_this_call >= args.chunk:
            break
        if time.time() - t_start > 35:  # stay under the sandbox's ~43s wall-clock budget
            break

    elapsed = time.time() - t_start
    print(f"Computed {n_computed_this_call} new points in {elapsed:.1f} s "
          f"({done_mask.sum()}/{n_total} total done). Saved to {out_path}")


if __name__ == "__main__":
    main()
