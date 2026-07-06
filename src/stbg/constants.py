"""
Physical constants and real-graphene tight-binding parameters.

All values are the ones explicitly quoted in Liu et al., PRL 114, 036601 (2015)
(main text and Fig. 1 caption), supplemented by CODATA fundamental constants
where the paper itself relies on them implicitly (hbar, e).

    a0  : real graphene carbon-carbon bond length      ~ 0.142 nm   (paper, Fig. 1)
    t0  : real graphene nearest-neighbor hopping        ~ 2.8 eV     (paper, main text)
    vF0 : real graphene Fermi velocity                  ~ 1e8 cm/s   (paper, Fig. 1 & main text)

Note on vF0 vs (3/2) t0 a0 / hbar:
    The paper quotes vF0 ~ 1e8 cm/s = 1e6 m/s as a rounded, commonly-cited
    experimental value. The *tight-binding* relation used internally by the
    paper is hbar*vF = (3/2)*t0*a0 (Eq. below Eq. (1)/Eq. (2) discussion).
    Plugging in a0=0.142 nm and t0=2.8 eV gives hbar*vF/(3/2 a0) = t0, i.e.
    vF = (3/2)*t0*a0/hbar ~ 0.909e6 m/s ~ 0.91e8 cm/s -- about 9% below the
    textbook-rounded 1e6 m/s. This ~9% discrepancy is a well-known feature of
    the nearest-neighbor tight-binding model (real graphene's measured vF is
    reproduced more precisely once a small next-nearest-neighbor hopping t'
    is included; the paper explicitly excludes t' in Note [18]). We keep both
    numbers available and always DERIVE vF from (t0, a0) inside the tight-
    binding code, using VF0_QUOTED only for reporting/labeling plots exactly
    as the paper's Fig. 1 caption does.
"""

from __future__ import annotations

import scipy.constants as sc

# ---------------------------------------------------------------------------
# CODATA fundamental constants (SI units)
# ---------------------------------------------------------------------------
HBAR = sc.hbar              # J s
E_CHARGE = sc.e              # C
EV = sc.electron_volt        # J per eV

# ---------------------------------------------------------------------------
# Real-graphene tight-binding parameters, as quoted in the paper
# ---------------------------------------------------------------------------
A0_NM = 0.142                # nm, carbon-carbon bond length a0 (Fig. 1 caption)
T0_EV = 2.8                  # eV, nearest-neighbor hopping t0 (main text, Eq. (2) derivation)
VF0_QUOTED_CM_S = 1.0e8       # cm/s, Fermi velocity as quoted in Fig. 1 caption / main text

A0_M = A0_NM * 1e-9           # m
T0_J = T0_EV * EV             # J


def vf_from_tight_binding(t0_ev: float = T0_EV, a0_nm: float = A0_NM) -> float:
    """Fermi velocity implied by hbar*vF = (3/2) t0 a0 (paper's Eq. below Eq. 1).

    Returns
    -------
    vF in m/s.
    """
    t0_j = t0_ev * EV
    a0_m = a0_nm * 1e-9
    return 1.5 * t0_j * a0_m / HBAR


VF0_DERIVED_M_S = vf_from_tight_binding()  # ~0.909e6 m/s, see module docstring
