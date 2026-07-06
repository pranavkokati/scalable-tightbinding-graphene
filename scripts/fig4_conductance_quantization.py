#!/usr/bin/env python3
"""
Reproduce the physics of Fig. 4 of Liu et al., PRL 114, 036601 (2015):
gate-defined zero-field conductance quantization from Klein collimation.

Geometry (simplified relative to the paper -- see stbg.transport module
docstring and README): a rectangular flake of length L and width W contains
a narrow channel of width `CHANNEL_WIDTH_NM`, running the full length of
the flake, held at density n_bg; the two flanking regions (|y| > channel
width / 2) are held at density n_bog. In the *unipolar* configuration
(n_bg * n_bog > 0) electrons pass freely between channel and outer region;
in the *bipolar* configuration (n_bg * n_bog < 0), the outer pn interfaces
suppress oblique tunneling (Klein collimation) and conduction proceeds
through the channel's own discrete 1D subbands, so the transmission steps
in units of ~4 (spin + valley degeneracy) each time a channel subband
crosses the Fermi level as n_bg is swept -- this is the effect the paper
calls "gate-defined conductance quantization."

We reproduce this same qualitative signature at a smaller scale:
    L = 220 nm, W = 220 nm, channel width = 50 nm  (paper: ~2 um x 2 um, 150 nm)
    sf = 30 (paper: sf = 50, clean armchair graphene)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import kwant
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stbg import constants, transport  # noqa: E402

A0 = constants.A0_NM
T0 = constants.T0_EV
VF = constants.VF0_DERIVED_M_S

LENGTH_NM = 220.0
WIDTH_NM = 220.0
CHANNEL_WIDTH_NM = 50.0
SMOOTH_NM = 12.0
SF = 30.0
N_LEAD_CM2 = 1.5e11


def make_potential(n_bg_cm2: float, n_bog_cm2: float):
    def onsite(site, V):
        x, y = site.pos
        n_here = transport.channel_density_profile(
            y, n_bg_cm2, n_bog_cm2, CHANNEL_WIDTH_NM, SMOOTH_NM
        )
        return -transport.dirac_density_to_energy_ev(n_here, VF)

    return onsite


def build_device(n_bg_cm2: float, n_bog_cm2: float):
    onsite = make_potential(n_bg_cm2, n_bog_cm2)
    device = transport.build_flake(SF, LENGTH_NM, WIDTH_NM, T0, A0, onsite)
    v_lead = -transport.dirac_density_to_energy_ev(N_LEAD_CM2, VF)
    transport.attach_leads(device, v_lead)
    return device.syst_builder.finalized()


def transmission_at(n_bg_cm2: float, n_bog_cm2: float) -> float:
    fsyst = build_device(n_bg_cm2, n_bog_cm2)
    smat = kwant.smatrix(fsyst, energy=0.0, params=dict(V=0.0))
    return smat.transmission(1, 0)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["linecut", "map"], required=True)
    parser.add_argument("--n", type=int, default=25)
    parser.add_argument("--nmax", type=float, default=1.2e11)
    parser.add_argument("--n_bog_fixed", type=float, default=-4.0e10)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=100)
    args = parser.parse_args()

    data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir.mkdir(exist_ok=True)

    n_bg_grid = np.linspace(-args.nmax, args.nmax, args.n)

    if args.mode == "linecut":
        out_path = data_dir / f"fig4_linecut_n{args.n}.npz"
        if out_path.exists():
            d = np.load(out_path)
            t_arr, done = d["t_arr"], d["done"]
        else:
            t_arr = np.full(args.n, np.nan)
            done = np.zeros(args.n, dtype=bool)

        n_computed = 0
        t_start = time.time()
        for i in range(args.n):
            if done[i]:
                continue
            t_arr[i] = transmission_at(n_bg_grid[i], args.n_bog_fixed)
            done[i] = True
            n_computed += 1
            np.savez(out_path, t_arr=t_arr, done=done, n_bg_grid=n_bg_grid,
                      n_bog_fixed=args.n_bog_fixed)
            if n_computed >= args.chunk or time.time() - t_start > 35:
                break
        print(f"[linecut] computed {n_computed} new points "
              f"({done.sum()}/{args.n} total). Saved to {out_path}")

    else:
        out_path = data_dir / f"fig4_map_n{args.n}.npz"
        n_total = args.n * args.n
        if out_path.exists():
            d = np.load(out_path)
            t_map, done_mask = d["t_map"], d["done_mask"]
        else:
            t_map = np.full((args.n, args.n), np.nan)
            done_mask = np.zeros((args.n, args.n), dtype=bool)

        n_computed = 0
        t_start = time.time()
        for flat_idx in range(args.start, n_total):
            i_bg, i_bog = divmod(flat_idx, args.n)
            if done_mask[i_bg, i_bog]:
                continue
            t_map[i_bg, i_bog] = transmission_at(n_bg_grid[i_bg], n_bg_grid[i_bog])
            done_mask[i_bg, i_bog] = True
            n_computed += 1
            np.savez(out_path, t_map=t_map, done_mask=done_mask, n_bg_grid=n_bg_grid)
            if n_computed >= args.chunk or time.time() - t_start > 35:
                break
        print(f"[map] computed {n_computed} new points "
              f"({done_mask.sum()}/{n_total} total). Saved to {out_path}")


if __name__ == "__main__":
    main()
