"""
Two-terminal Landauer-Buttiker transport on scaled graphene, built with Kwant.

This module implements the *scattering-region* half of the paper (Figs. 3-4):
a rectangular graphene flake of length L (transport direction, x) and width W
(y), contacted by two semi-infinite doped graphene leads, with an
electrostatic potential landscape V(x, y) applied to the interior sites via
Eq. (4) of the paper,

    H_model = sum_i V(x_i, y_i) c_i^dagger c_i  -  t(sf) sum_{<i,j>} c_i^dagger c_j

SIMPLIFICATION relative to the paper (explicit, user-selected scope -- see
top-level README "What is and isn't reproduced"):
--------------------------------------------------------------------------
The paper obtains the realistic carrier-density profile n(x, y) from a full
3D electrostatic finite-element simulation (FEniCS + Gmsh) of the actual
bottom-gate geometry. We do not reproduce that FEM model. Instead we use an
idealized, smoothly-varying potential built from a tanh interpolation
between two densities, converted to an on-site energy through the *same*
Dirac relation the paper uses at Bz = 0:

    E(n) = sgn(n) * hbar * vF * sqrt(pi * |n|)          (paper, Bz=0 section)
    V(x, y) = -E(n(x, y))

This reproduces the qualitative and semi-quantitative physics being
demonstrated (Fabry-Perot interference in the bipolar regime, quantized
plateaus in the unipolar regime, Klein-collimated conductance quantization
in Fig. 4) without claiming pixel-for-pixel agreement with the specific
suspended/hBN-encapsulated devices of Figs. 3-4, whose exact gate geometry
and dielectric stack are not fully specified in the main text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import kwant
import numpy as np

from .constants import E_CHARGE, EV, HBAR
from .scaling import scaled_hopping, scaled_lattice_constant


# ---------------------------------------------------------------------------
# Density <-> energy conversion (paper's Bz=0 Dirac relation)
# ---------------------------------------------------------------------------
def dirac_density_to_energy_ev(n_cm2, vf_m_s: float):
    """E(n) = sgn(n) * hbar * vF * sqrt(pi |n|); n in cm^-2, returns eV."""
    n_m2 = np.asarray(n_cm2) * 1e4
    return np.sign(n_m2) * HBAR * vf_m_s * np.sqrt(np.pi * np.abs(n_m2)) / EV


def smoothstep(x):
    """0.5*(1+tanh(x)): smooth 0 -> 1 interpolation."""
    return 0.5 * (1.0 + np.tanh(x))


# ---------------------------------------------------------------------------
# Device construction
# ---------------------------------------------------------------------------
@dataclass
class Device:
    syst_builder: "kwant.builder.Builder"
    lat: "kwant.lattice.Polyatomic"
    a_nm: float
    t_ev: float
    length_nm: float
    width_nm: float


def build_flake(sf: float, length_nm: float, width_nm: float,
                 t0_ev: float, a0_nm: float,
                 onsite_potential: Callable) -> Device:
    """Build the (unfinalized) scattering region for a rectangular flake.

    `onsite_potential(site, V)` must accept a kwant Site and a scalar
    parameter V that is unused here but kept so that the *same* onsite
    function signature can be shared between the flake and its leads
    (kwant requires matching signatures where value functions are reused).
    In practice we bake the actual x,y-dependence into a closure and ignore
    the `V` argument inside the scattering region; V is only meaningful for
    the (spatially uniform) lead onsite value.
    """
    a = scaled_lattice_constant(sf, a0_nm)
    t = scaled_hopping(sf, t0_ev)
    lat = kwant.lattice.honeycomb(a, norbs=1)

    def shape(pos):
        x, y = pos
        return 0.0 <= x <= length_nm and -width_nm / 2.0 <= y <= width_nm / 2.0

    syst = kwant.Builder()
    syst[lat.shape(shape, (a / 4.0, 0.0))] = onsite_potential
    syst[lat.neighbors()] = -t

    return Device(syst, lat, a, t, length_nm, width_nm)


def attach_leads(device: Device, lead_onsite_ev: float):
    """Attach two pristine, uniformly-doped semi-infinite leads along +/-x.

    lead_onsite_ev sets a spatially uniform onsite energy in the leads
    (i.e. V(x,y) = lead_onsite_ev everywhere in the lead), representing a
    fixed, heavily-doped contact -- this is what guarantees the leads have
    propagating modes at E=0 regardless of any confinement (sub)gap that a
    narrow *undoped* zigzag/armchair-terminated ribbon of the same width
    might otherwise have at the Dirac point (see README for the numerical
    check that motivated this).
    """
    lat = device.lat
    width_nm = device.width_nm

    def lead_shape(pos):
        x, y = pos
        return -width_nm / 2.0 <= y <= width_nm / 2.0

    def lead_onsite(site, V):
        return lead_onsite_ev

    period = lat.vec((1, 0))
    lead = kwant.Builder(kwant.TranslationalSymmetry(period))
    lead[lat.shape(lead_shape, (0.0, 0.0))] = lead_onsite
    lead[lat.neighbors()] = -device.t_ev

    device.syst_builder.attach_lead(lead)
    device.syst_builder.attach_lead(lead.reversed())
    return device


def peierls_hopping_factory(t_ev: float, bz_tesla: float):
    """Return a hopping-value function -t*exp(Peierls phase) for gauge A=(0,Bz*x,0).

    Exact for straight bonds (midpoint rule is exact for a linear integrand
    -- same identity used in ribbon.py): phase = exp(-i (e/hbar) Bz x_mid dy),
    with x_mid, dy converted from nm to meters.
    """
    nm = 1e-9
    pref = -(E_CHARGE / HBAR) * bz_tesla

    def hopping(site_i, site_j):
        xi, yi = site_i.pos
        xj, yj = site_j.pos
        x_mid = 0.5 * (xi + xj) * nm
        dy = (yj - yi) * nm
        phase = np.exp(1j * pref * x_mid * dy)
        return -t_ev * phase

    return hopping


def channel_density_profile(y, n_channel_cm2: float, n_outer_cm2: float,
                             channel_width_nm: float, smooth_nm: float):
    """Density profile for a gate-defined channel (paper's Fig. 4 geometry).

    A narrow strip |y| < channel_width_nm/2 held at n_channel_cm2 (paper's
    n_bg, backgate-only region), flanked on both sides by a wide region at
    n_outer_cm2 (paper's n_bog, bottom-gate region), with a tanh-smoothed
    transition of width `smooth_nm`.
    """
    half = channel_width_nm / 2.0
    edge_right = smoothstep((y - half) / smooth_nm)   # 0 inside, 1 beyond +half
    edge_left = smoothstep((-y - half) / smooth_nm)    # 0 inside, 1 beyond -half
    outside_fraction = np.clip(edge_right + edge_left, 0.0, 1.0)
    return n_channel_cm2 * (1.0 - outside_fraction) + n_outer_cm2 * outside_fraction


def conductance_from_transmission(t_value: float, rc_ohm: float = 0.0) -> float:
    """G = (e^2/h) * [T^-1 + Rc/(h/e^2)]^-1 (paper's Bz=0 conductance formula).

    Returns G in units of e^2/h (i.e. a dimensionless number that should be
    multiplied by e^2/h ~ 3.874e-5 S if an absolute conductance is wanted).
    With rc_ohm = 0 this reduces to G = T * (e^2/h), the bare Landauer
    formula.
    """
    h_over_e2_ohm = 25812.807  # von Klitzing constant, h/e^2, in Ohm
    if t_value <= 0:
        return 0.0
    g_series = 1.0 / (1.0 / t_value + rc_ohm / h_over_e2_ohm)
    return g_series
