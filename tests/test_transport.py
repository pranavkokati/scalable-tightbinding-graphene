"""
Smoke tests for src/stbg/transport.py. These require Kwant; if it is not
installed (a nontrivial build -- see README "Installation" for the
numpy/Cython workaround this project needed), the whole module is skipped
rather than failing the suite.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

kwant = pytest.importorskip("kwant")

from stbg import constants, transport  # noqa: E402

A0 = constants.A0_NM
T0 = constants.T0_EV
VF = constants.VF0_DERIVED_M_S


def test_conductance_formula_reduces_to_bare_landauer_at_zero_contact_resistance():
    for t_val in [0.0, 0.5, 1.0, 3.7]:
        g = transport.conductance_from_transmission(t_val, rc_ohm=0.0)
        assert np.isclose(g, t_val)


def test_conductance_formula_series_resistance_reduces_conductance():
    g_bare = transport.conductance_from_transmission(2.0, rc_ohm=0.0)
    g_with_rc = transport.conductance_from_transmission(2.0, rc_ohm=1080.0)
    assert g_with_rc < g_bare


def test_dirac_density_energy_relation_sign_and_magnitude():
    e_pos = transport.dirac_density_to_energy_ev(1e11, VF)
    e_neg = transport.dirac_density_to_energy_ev(-1e11, VF)
    assert e_pos > 0
    assert np.isclose(e_pos, -e_neg)
    # paper's own quoted scale: n~1.5e11 cm^-2 -> |E| of order tens of meV
    assert 0.02 < e_pos < 0.08


def test_uniform_potential_flake_is_ballistic():
    """A flake with a spatially uniform onsite potential (no junction) and
    matching lead doping should transmit ~perfectly (T == number of modes,
    no backscattering)."""
    v_uniform = -transport.dirac_density_to_energy_ev(1.5e11, VF)

    def onsite(site, V):
        return v_uniform

    device = transport.build_flake(sf=30, length_nm=60.0, width_nm=60.0,
                                    t0_ev=T0, a0_nm=A0, onsite_potential=onsite)
    transport.attach_leads(device, v_uniform)
    fsyst = device.syst_builder.finalized()
    smat = kwant.smatrix(fsyst, energy=0.0, params=dict(V=0.0))
    t_val = smat.transmission(1, 0)
    n_modes = smat.num_propagating(0)
    assert n_modes > 0
    assert np.isclose(t_val, n_modes, rtol=1e-6)


def test_channel_density_profile_limits():
    y = np.array([0.0, 100.0, -100.0])
    n = transport.channel_density_profile(y, n_channel_cm2=1.0, n_outer_cm2=5.0,
                                           channel_width_nm=20.0, smooth_nm=2.0)
    assert np.isclose(n[0], 1.0, atol=1e-3)
    assert np.isclose(n[1], 5.0, atol=1e-3)
    assert np.isclose(n[2], 5.0, atol=1e-3)
