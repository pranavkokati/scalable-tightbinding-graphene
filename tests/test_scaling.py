"""Unit tests for the paper's Eq. (1)-(3) scaling relations."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stbg import constants, scaling  # noqa: E402


def test_eq1_hopping_lattice_scaling():
    """a = sf*a0, t = t0/sf -- exact by definition, check the arithmetic."""
    for sf in [1, 4, 10, 50, 100]:
        a = scaling.scaled_lattice_constant(sf)
        t = scaling.scaled_hopping(sf)
        assert np.isclose(a, sf * constants.A0_NM)
        assert np.isclose(t, constants.T0_EV / sf)
        # Round-trip: hbar*vF = 1.5*t*a should be sf-INDEPENDENT (the entire
        # point of Eq. 1 is that this product is invariant).
        hbar_vf_0 = 1.5 * constants.T0_EV * constants.A0_NM
        hbar_vf_sf = 1.5 * t * a
        assert np.isclose(hbar_vf_0, hbar_vf_sf, rtol=1e-12)


def test_eq2_energy_bound_matches_paper_numbers():
    """Paper: substrate graphene |Emax|<0.4eV -> sf<<66; suspended |Emax|<0.1eV -> sf<<264."""
    sf_substrate = scaling.sf_max_energy(0.4, t0_ev=2.8)
    sf_suspended = scaling.sf_max_energy(0.1, t0_ev=2.8)
    assert 60 < sf_substrate < 70   # paper quotes "sf << 66"
    assert 250 < sf_suspended < 280  # paper quotes "sf << 264"


def test_eq3_field_bound_matches_paper_prefactor():
    """Paper's Eq. (3): sf << lB/a0 ~= 180/sqrt(Bz[T]). Check the ~180 prefactor."""
    for bz in [1.0, 5.0, 0.2]:
        exact = scaling.sf_max_field(bz)
        approx = 180.0 / np.sqrt(bz)
        # paper explicitly rounds to "180"; exact value should be close
        assert np.isclose(exact, approx, rtol=0.03)


def test_magnetic_length_reasonable_scale():
    """lB(Bz=1T) should be the textbook ~25.6 nm."""
    lb = scaling.magnetic_length_nm(1.0)
    assert 25.0 < lb < 26.5


def test_landau_levels_symmetric_and_zero_mode():
    e_ev, n_values = scaling.landau_level_energies_ev(5, bz_tesla=5.0, vf_m_s=1e6)
    zero_idx = np.where(n_values == 0)[0][0]
    assert np.isclose(e_ev[zero_idx], 0.0)
    # E(-n) = -E(n)
    for n in range(1, 6):
        i_pos = np.where(n_values == n)[0][0]
        i_neg = np.where(n_values == -n)[0][0]
        assert np.isclose(e_ev[i_pos], -e_ev[i_neg])


def test_vf_derivation_consistent_with_paper_quoted_value():
    """hbar*vF = 1.5*t0*a0 should land within ~10% of the paper's quoted 1e8 cm/s
    (the well-known nearest-neighbor-only tight-binding correction, see
    constants.py docstring)."""
    vf_derived_cm_s = constants.VF0_DERIVED_M_S * 100.0
    ratio = vf_derived_cm_s / constants.VF0_QUOTED_CM_S
    assert 0.85 < ratio < 1.0
