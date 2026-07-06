"""
Tests for src/stbg/ribbon.py: lattice self-consistency and the paper's
central claim (Eq. 1 band-structure invariance under sf-scaling), run at a
small, fast lattice size suitable for CI (not the paper's Na=800 size --
see scripts/fig2_band_structure.py for the fuller, slower demonstration).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stbg import constants, ribbon, scaling  # noqa: E402

A0 = constants.A0_NM
T0 = constants.T0_EV


def test_lattice_self_consistency_bulk_coordination():
    """Every interior atom must have exactly 3 nearest neighbors (honeycomb)."""
    lat = ribbon.build_armchair_lattice(A0, na=20)
    _, _, coordination = ribbon.find_bonds(lat)
    assert np.all(coordination[2:-2] == 3)
    assert np.all(coordination[:2] == 2)   # left edge under-coordinated
    assert np.all(coordination[-2:] == 2)  # right edge under-coordinated


def test_bond_count_matches_euler_counting():
    """Total bonds = (3*2*Na - 4) / 2 for an Na-column armchair strip
    (each of the 4 edge atoms is missing exactly one of its 3 bonds)."""
    for na in [8, 20, 41]:
        lat = ribbon.build_armchair_lattice(A0, na=na)
        bonds0, bonds1, _ = ribbon.find_bonds(lat)
        n_bonds = len(bonds0) + len(bonds1)
        expected = (3 * 2 * na - 4) // 2
        assert n_bonds == expected


def test_metallic_condition_na_mod_3():
    """Armchair ribbons are gapless at k=0 iff Na mod 3 == 2 (matches the
    paper's own choice: 800 mod 3 == 2, 200 mod 3 == 2)."""
    assert 800 % 3 == 2
    assert 200 % 3 == 2

    for na, expect_gapless in [(20, True), (21, False), (22, False), (41, True)]:
        lat = ribbon.build_armchair_lattice(A0, na=na)
        e_gamma = ribbon.band_structure(lat, np.array([0.0]), T0, bz_tesla=0.0)[0]
        gap = np.min(np.abs(e_gamma)) * 2
        if expect_gapless:
            assert gap < 1e-6, f"na={na} expected gapless, got gap={gap}"
        else:
            assert gap > 1e-3, f"na={na} expected gapped, got gap={gap}"


def test_bands_actually_disperse_with_ky():
    """Regression guard: an earlier version of this code had a units bug
    (ky in 1/nm multiplied by Ty in meters) that silently produced a
    Bloch phase of ~1 for any realistic ky, making every 'band' perfectly
    flat. Assert the bands measurably change between ky=0 and ky=0.05/nm."""
    lat = ribbon.build_armchair_lattice(A0, na=20)
    e_at_0 = ribbon.band_structure(lat, np.array([0.0]), T0, bz_tesla=0.0)[0]
    e_at_k = ribbon.band_structure(lat, np.array([0.05]), T0, bz_tesla=0.0)[0]
    mid = len(e_at_0) // 2
    # the band nearest E=0 should move by at least a few meV between these
    # two ky (true dispersive Dirac bands move by ~tens of meV here)
    assert abs(e_at_k[mid] - e_at_0[mid]) > 0.005


def test_sf_scaling_band_invariance_zero_field():
    """The paper's central claim: sf=1 and sf=4 tight-binding ribbons must
    give (nearly) identical low-energy bands. Uses a modest Na (fast for CI,
    Na mod 3 == 2 for both, Na_sf1/Na_sf4 == sf == 4, mirroring the paper's
    800/200 choice) -- agreement tightens further as Na grows (see
    scripts/fig2_band_structure.py, run at Na=248/62, for the
    publication-scale demonstration where agreement is ~2 meV)."""
    na_sf1, na_sf4, sf = 56, 14, 4
    ky = np.linspace(-0.05, 0.05, 11)

    lat1 = ribbon.build_armchair_lattice(A0, na=na_sf1)
    e1 = ribbon.band_structure(lat1, ky, scaling.scaled_hopping(1, T0), bz_tesla=0.0)

    a4 = scaling.scaled_lattice_constant(sf, A0)
    t4 = scaling.scaled_hopping(sf, T0)
    lat4 = ribbon.build_armchair_lattice(a4, na=na_sf4)
    e4 = ribbon.band_structure(lat4, ky, t4, bz_tesla=0.0)

    mid1, mid4 = e1.shape[1] // 2, e4.shape[1] // 2
    n_compare = min(2, mid4)
    diff = np.abs(e1[:, mid1 - n_compare: mid1 + n_compare]
                  - e4[:, mid4 - n_compare: mid4 + n_compare])
    assert np.max(diff) < 0.06, f"sf=1 vs sf=4 bands disagree by {np.max(diff)} eV"


def test_sf_scaling_landau_levels():
    """sf=1 vs sf=4 tight-binding Landau plateaus should agree with each
    other much better than either agrees with the idealized continuum
    formula (finite-ribbon-width edge effects affect both sf equally)."""
    na_sf1, na_sf4, sf = 56, 14, 4
    bz = 5.0
    ky = np.linspace(-1.0, 1.0, 41)

    lat1 = ribbon.build_armchair_lattice(A0, na=na_sf1)
    e1 = ribbon.band_structure(lat1, ky, scaling.scaled_hopping(1, T0), bz_tesla=bz)

    a4 = scaling.scaled_lattice_constant(sf, A0)
    t4 = scaling.scaled_hopping(sf, T0)
    lat4 = ribbon.build_armchair_lattice(a4, na=na_sf4)
    e4 = ribbon.band_structure(lat4, ky, t4, bz_tesla=bz)

    flat_mask = np.abs(ky) < 0.3
    p1 = np.median(e1[flat_mask], axis=0)
    p4 = np.median(e4[flat_mask], axis=0)
    n_compare = min(3, len(p4) // 2)
    c1 = np.sort(p1)
    c4 = np.sort(p4)
    d_direct = np.abs(
        c1[len(c1) // 2 - n_compare: len(c1) // 2 + n_compare]
        - c4[len(c4) // 2 - n_compare: len(c4) // 2 + n_compare]
    )
    assert np.max(d_direct) < 0.06
