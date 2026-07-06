"""
The core scaling relations of Liu et al., PRL 114, 036601 (2015).

Equation (1):   a = sf * a0 ,        t = t0 / sf
Equation (2):   sf << 3*pi*t0 / |Emax|                    (long-wavelength / linear-band validity)
Equation (3):   sf << lB / a0  ~=  180 / sqrt(Bz[T])       (Peierls-substitution validity)

where lB = sqrt(hbar / (e * Bz)) is the magnetic length.

These three equations are the entire theoretical content of the paper's
scaling argument: (1) defines the scaled lattice, (2)-(3) bound how far you
are allowed to push the scaling factor sf before the linearized Dirac
approximation (and, in a field, the continuum Peierls substitution) breaks
down.
"""

from __future__ import annotations

import numpy as np

from .constants import A0_NM, HBAR, T0_EV, E_CHARGE, EV


def scaled_lattice_constant(sf: float, a0_nm: float = A0_NM) -> float:
    """a = sf * a0   (Eq. 1a)."""
    return sf * a0_nm


def scaled_hopping(sf: float, t0_ev: float = T0_EV) -> float:
    """t = t0 / sf   (Eq. 1b)."""
    return t0_ev / sf


def sf_max_energy(e_max_ev: float, t0_ev: float = T0_EV) -> float:
    """Upper bound on sf from the long-wavelength criterion (Eq. 2).

    sf << 3*pi*t0 / |Emax|

    Parameters
    ----------
    e_max_ev : maximal energy of interest |Emax|, in eV.
    t0_ev    : real-graphene hopping t0, in eV (default 2.8 eV).
    """
    return 3.0 * np.pi * t0_ev / abs(e_max_ev)


def magnetic_length_nm(bz_tesla: float) -> float:
    """lB = sqrt(hbar / (e * Bz)), returned in nm.

    Bz in Tesla. Undefined (returns np.inf) at Bz = 0.
    """
    if bz_tesla == 0:
        return np.inf
    lb_m = np.sqrt(HBAR / (E_CHARGE * bz_tesla))
    return lb_m * 1e9


def sf_max_field(bz_tesla: float, a0_nm: float = A0_NM) -> float:
    """Upper bound on sf from the Peierls-substitution criterion (Eq. 3).

    sf << lB / a0  ~=  180 / sqrt(Bz[T])   for a0 = 0.142 nm.

    We compute the *exact* lB/a0 ratio (not the rounded "180" prefactor
    quoted in the paper) so that the numeric check in tests/test_scaling.py
    can confirm the paper's rounding is accurate to the precision it claims.
    """
    if bz_tesla == 0:
        return np.inf
    return magnetic_length_nm(bz_tesla) / a0_nm


def landau_level_energies_ev(
    n_max: int, bz_tesla: float, vf_m_s: float
) -> np.ndarray:
    """Relativistic Landau level energies of graphene's Dirac cone.

    E_{n_L} = sgn(n_L) * sqrt(2 * e * Bz * hbar * vF^2 * |n_L|),  n_L = 0, +-1, +-2, ...

    This is the formula quoted below Fig. 2 in the paper (citing the Dirac
    model, Refs. [3-5,21] therein) and is what the flat bands of the scaled
    and genuine tight-binding ribbons must collapse onto once a magnetic
    field is applied. Returned in eV, for n_L = -n_max ... +n_max.
    """
    n_values = np.arange(-n_max, n_max + 1)
    with np.errstate(invalid="ignore"):
        e_j = np.sign(n_values) * np.sqrt(
            2.0 * E_CHARGE * bz_tesla * HBAR * vf_m_s**2 * np.abs(n_values)
        )
    return e_j / EV, n_values
