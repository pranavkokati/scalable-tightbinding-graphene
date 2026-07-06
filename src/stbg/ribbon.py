"""
Armchair graphene nanoribbon: lattice construction, Bloch Hamiltonian, and
Peierls substitution for a uniform out-of-plane field Bz.

Construction method
--------------------
Rather than hard-coding the textbook armchair-nanoribbon unit-cell formula
(easy to get subtly wrong -- sign/parity conventions for armchair vs. zigzag
ribbons are a classic source of bugs), we build the ribbon *geometrically*:

1.  Lay down the honeycomb lattice with nearest-neighbor bond vectors
        d1 = a*( 0,      1)
        d2 = a*( sqrt3/2,-1/2)
        d3 = a*(-sqrt3/2,-1/2)
    (bond length a; this is the "vertical dimer" convention, which produces
    armchair edges on a ribbon that is finite along x and periodic along y).

2.  Generate all A/B atoms for `Na` columns (x-direction, finite / open
    boundary -- this is the "chain number" Na used in the paper's Fig. 2
    caption) across 3 stacked periods along y (k = -1, 0, +1), where the
    period is Ty = 3*a.

3.  Use a KD-tree nearest-neighbor search (distance == a, to numerical
    tolerance) to *discover* the bonds, rather than deriving them by hand.
    This both builds the Hamiltonian and self-validates the lattice: bulk
    atoms must have exactly 3 neighbors at distance a; edge atoms have 2.

4.  Bonds are sorted into "same period" (H0) and "period k -> k+1" (H1)
    blocks. The Bloch Hamiltonian along the ribbon axis is then

        H(ky) = H0 + H1 * exp(i ky Ty) + H1^dagger * exp(-i ky Ty)

5.  A uniform field Bz is included via Peierls substitution in the Landau
    gauge A = (0, Bz*x, 0). For any *straight* bond from r_i to r_j, the
    Peierls phase exp(-i (e/hbar) integral A.dl) reduces EXACTLY (the
    midpoint rule is exact for a linear integrand) to

        phase_ij = exp(-i (e/hbar) Bz * x_mid * (y_j - y_i))

    with x_mid = (x_i + x_j)/2, and (y_j - y_i) computed using the *actual*
    (unwrapped) coordinates, i.e. including +Ty for H1 bonds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .constants import E_CHARGE, HBAR

SQRT3 = np.sqrt(3.0)


@dataclass
class RibbonLattice:
    a: float                 # bond length (nm)
    na: int                  # number of columns ("chain number" Na)
    ty: float                # period along the ribbon axis (nm) = 3a
    positions: np.ndarray    # (2*Na, 2) positions of the reference (k=0) cell
    sublattice: np.ndarray   # (2*Na,) 'A' or 'B' per atom, informational only
    width_nm: float          # physical width spanned by the Na columns


def build_armchair_lattice(a_cc_nm: float, na: int) -> RibbonLattice:
    """Construct one period (unit cell) of an Na-column armchair ribbon.

    Parameters
    ----------
    a_cc_nm : bond length a (this is the *scaled* bond length sf*a0 when
        replicating the paper's scaled-graphene construction; use a0 itself
        for genuine graphene, sf=1).
    na : number of columns (paper's "chain number" Na, e.g. 800 or 200).

    Returns
    -------
    RibbonLattice with `positions` holding the 2*na atoms of the reference
    unit cell (k=0), ordered [A0, B0, A1, B1, ..., A_{na-1}, B_{na-1}].
    """
    ty = 3.0 * a_cc_nm
    positions = np.zeros((2 * na, 2))
    sublattice = np.empty(2 * na, dtype="<U1")
    for p in range(na):
        x_p = p * (SQRT3 / 2.0) * a_cc_nm
        y0 = 0.0 if p % 2 == 0 else ty / 2.0
        positions[2 * p] = (x_p, y0)                 # A atom
        positions[2 * p + 1] = (x_p, y0 + a_cc_nm)    # B atom
        sublattice[2 * p] = "A"
        sublattice[2 * p + 1] = "B"
    width_nm = positions[:, 0].max() - positions[:, 0].min()
    return RibbonLattice(a=a_cc_nm, na=na, ty=ty, positions=positions,
                          sublattice=sublattice, width_nm=width_nm)


def find_bonds(lat: RibbonLattice, tol: float = 1e-3):
    """Nearest-neighbor search across k = -1, 0, +1 periods.

    Returns
    -------
    bonds0 : list of (i, j, dx, dy) for intra-cell (k=0 -> k=0) bonds,
        each undirected bond listed once with i < j.
    bonds1 : list of (i, j, dx, dy) for inter-cell (k=0 -> k=+1) bonds,
        i in cell 0, j in cell +1 (dy already includes the +Ty shift).
    coordination : (2*Na,) array, number of neighbors found per atom in
        the reference cell (should be 3 in the bulk, 2 at the two edges).
    """
    n = 2 * lat.na
    all_pos = []
    all_ref_idx = []
    all_k = []
    for k in (-1, 0, 1):
        shifted = lat.positions + np.array([0.0, k * lat.ty])
        all_pos.append(shifted)
        all_ref_idx.append(np.arange(n))
        all_k.append(np.full(n, k))
    all_pos = np.vstack(all_pos)
    all_ref_idx = np.concatenate(all_ref_idx)
    all_k = np.concatenate(all_k)

    tree = cKDTree(all_pos)
    pairs = tree.query_pairs(r=lat.a * (1.0 + tol), output_type="ndarray")

    bonds0, bonds1 = [], []
    coordination = np.zeros(n, dtype=int)

    # By construction all_pos is stacked in blocks [k=-1][k=0][k=+1], each of
    # length n, so i_glob < j_glob guarantees k_i <= k_j. Bonds with
    # (k_i, k_j) = (0, 0) are intra-cell; (0, 1) are inter-cell (reference
    # cell -> next cell). All other combinations, (-1,-1), (1,1), (-1,0),
    # (1,1)... are *translated duplicates* of one of these two cases (the
    # lattice is generated identically at every k), so keeping only (0,0)
    # and (0,1) captures every bond touching the reference cell exactly
    # once, with no double counting and nothing missed.
    for i_glob, j_glob in pairs:
        d = np.linalg.norm(all_pos[i_glob] - all_pos[j_glob])
        if d < lat.a * (1.0 - tol):
            continue  # not a nearest-neighbor bond (shouldn't happen for honeycomb)
        ki, kj = all_k[i_glob], all_k[j_glob]
        ri, rj = all_ref_idx[i_glob], all_ref_idx[j_glob]

        if ki == 0 and kj == 0:
            i, j = (ri, rj) if ri < rj else (rj, ri)
            dx = all_pos[j_glob][0] - all_pos[i_glob][0]
            dy = all_pos[j_glob][1] - all_pos[i_glob][1]
            bonds0.append((i, j, dx, dy))
            coordination[ri] += 1
            coordination[rj] += 1
        elif ki == 0 and kj == 1:
            bonds1.append((ri, rj, all_pos[j_glob][0] - all_pos[i_glob][0],
                            all_pos[j_glob][1] - all_pos[i_glob][1]))
            coordination[ri] += 1
            coordination[rj] += 1
    return bonds0, bonds1, coordination


def bloch_hamiltonian(lat: RibbonLattice, ky: float, t_ev: float,
                       bz_tesla: float = 0.0, bonds=None) -> np.ndarray:
    """Assemble H(ky) for the armchair ribbon, including Peierls substitution.

    H = -t * sum_{<i,j>} c_i^dagger c_j  (paper's Eq. (4) hopping term,
    disorder/on-site potential terms not included here -- this module is
    for *band structure*, i.e. the closed, translationally-invariant ribbon
    of Fig. 2, not the open scattering region of Figs. 3-4).
    """
    n = 2 * lat.na
    if bonds is None:
        bonds0, bonds1, _ = find_bonds(lat)
    else:
        bonds0, bonds1 = bonds

    h0 = np.zeros((n, n), dtype=complex)
    h1 = np.zeros((n, n), dtype=complex)

    # Peierls phase = exp(-i * (e/hbar) * Bz * x_mid * dy), with x_mid, dy in
    # METERS (SI). Our lattice positions are stored in nm, so convert.
    nm = 1e-9

    for i, j, dx, dy in bonds0:
        xi, yi = lat.positions[i]
        xj, yj = lat.positions[j]
        x_mid = 0.5 * (xi + xj) * nm
        dy_si = dy * nm
        phase = np.exp(-1j * (E_CHARGE / HBAR) * bz_tesla * x_mid * dy_si)
        h0[i, j] += -t_ev * phase
        h0[j, i] += -t_ev * np.conj(phase)

    for i, j, dx, dy in bonds1:
        xi, yi = lat.positions[i]
        xj = lat.positions[j][0]
        x_mid = 0.5 * (xi + xj) * nm
        dy_si = dy * nm  # already includes the +Ty shift (see find_bonds)
        phase = np.exp(-1j * (E_CHARGE / HBAR) * bz_tesla * x_mid * dy_si)
        h1[i, j] += -t_ev * phase

    # NOTE: ky is in 1/nm and lat.ty is in nm, so ky * lat.ty is already the
    # correct dimensionless Bloch phase argument -- do NOT convert lat.ty to
    # meters here (that unit mismatch previously made the phase numerically
    # ~1 for any physically relevant ky, i.e. every band came out flat).
    bloch_phase = np.exp(1j * ky * lat.ty)
    h = h0 + h1 * bloch_phase + h1.conj().T * np.conj(bloch_phase)
    return h


def band_structure(lat: RibbonLattice, ky_values: np.ndarray, t_ev: float,
                    bz_tesla: float = 0.0) -> np.ndarray:
    """Diagonalize H(ky) on a grid of ky (in 1/nm). Returns (len(ky), 2*Na) eigenvalues in eV."""
    bonds0, bonds1, coordination = find_bonds(lat)
    bulk_ok = np.all((coordination[2:-2] == 3))  # interior atoms should have 3 neighbors
    if not bulk_ok:
        raise RuntimeError(
            "Lattice self-check failed: bulk atoms do not all have 3 "
            "nearest neighbors. Check `a_cc_nm`/`na` inputs."
        )
    energies = np.zeros((len(ky_values), 2 * lat.na))
    for idx, ky in enumerate(ky_values):
        h = bloch_hamiltonian(lat, ky, t_ev, bz_tesla, bonds=(bonds0, bonds1))
        evals = np.linalg.eigvalsh(h)
        energies[idx] = evals
    return energies
