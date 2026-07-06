# Scalable Tight-Binding Graphene

A from-scratch, independently-verified computational replication of the
theory and quantum-transport calculations of:

> M.-H. Liu, P. Rickhaus, P. Makk, E. Tóvári, R. Maurand, F. Tkatschenko,
> M. Weiss, C. Schönenberger, and K. Richter,
> **"Scalable Tight-Binding Model for Graphene,"**
> *Phys. Rev. Lett.* **114**, 036601 (2015).
> DOI: [10.1103/PhysRevLett.114.036601](https://doi.org/10.1103/PhysRevLett.114.036601)

The paper's central result: a graphene tight-binding lattice can be
uniformly rescaled — lattice constant `a = sf·a₀`, hopping `t = t₀/sf` — and
its low-energy band structure and quantum-transport properties are left
*unchanged*, as long as the scaling factor `sf` stays within two explicit
bounds (a long-wavelength/linear-band bound, and, in a magnetic field, a
bound tied to the magnetic length). Because the number of lattice sites in
a simulated flake falls as `1/sf²`, and the number of Hamiltonian matrix
elements in a dense representation falls as `1/sf⁴`, this turns
previously-prohibitive micron-scale device simulations into routine
calculations. The paper demonstrates this with (1) an analytic derivation
and a band-structure invariance check on an armchair nanoribbon, (2)
Landauer–Büttiker transport simulations reproducing measured Fabry–Pérot
and quantum-Hall conductance maps of a real suspended graphene pn-junction
device, and (3) a theoretical prediction of gate-defined, Klein-collimated
conductance quantization.

## What this repository does — and explicitly does not do

This project was scoped, up front, to **theory + transport**, deliberately
excluding the paper's 3D electrostatic finite-element (FEniCS + Gmsh)
capacitance model. That choice, and everything below, follows directly from
it:

| Paper component | Reproduced here? | Notes |
|---|---|---|
| Eq. (1): `a = sf·a₀`, `t = t₀/sf` | **Yes, exactly** | `src/stbg/scaling.py` |
| Eq. (2)-(3): validity bounds on `sf` | **Yes, exactly** | same module, unit-tested against the paper's own quoted numbers (sf≪66, sf≪264, sf≪180/√Bz) |
| Fig. 2: band-structure invariance (armchair ribbon, sf=1 vs sf=4, with/without B) | **Yes**, at a reduced ribbon width for tractable runtime (see below) | `src/stbg/ribbon.py`, `scripts/fig2_band_structure.py` |
| Fig. 3: Landauer–Büttiker conductance maps (Fabry–Pérot, low-field QHE) | **Yes, qualitatively/semi-quantitatively**, on a smaller flake with an idealized (not FEM-derived) potential | `src/stbg/transport.py`, `scripts/fig3_conductance_map.py` |
| Fig. 4: gate-defined, Klein-collimated conductance quantization | **Attempted**, qualitative trend reproduced (bipolar suppression), but clean quantized plateaus are **not** cleanly resolved at our reduced device scale — see the script's own printed "honest assessment" | `scripts/fig4_conductance_quantization.py` |
| 3D electrostatic FEM (FEniCS/Gmsh) capacitance model | **Not reproduced** (out of scope by design) | We use an idealized tanh-smoothed two/three-region density profile instead |
| Physical device fabrication / dilution-fridge transport measurement | **Not reproducible in software**, only explained conceptually | N/A |

Every simplification below exists because of one concrete, stated
constraint: this code was developed and run inside a sandboxed environment
with **no persistent background processes and an effective ~40-second
wall-clock budget per command**, so anything resembling the paper's actual
device sizes (thousands to tens of millions of lattice sites, depending on
`sf`) had to be replaced with a physically-equivalent but computationally
lighter stand-in. Every reduction is called out explicitly, in-line, in the
script that makes it, rather than silently baked in.

## Repository structure

```
scalable-tightbinding-graphene/
├── src/stbg/
│   ├── constants.py     # a0, t0, vF (real graphene TB parameters + CODATA constants)
│   ├── scaling.py       # Eqs. (1)-(3): the scaling relations and their validity bounds
│   ├── ribbon.py         # armchair-ribbon lattice, Bloch Hamiltonian, Peierls substitution
│   └── transport.py     # Kwant two-terminal device builder, Landauer-Buttiker conductance
├── scripts/
│   ├── fig2_band_structure.py         # Fig. 2 analog: band-structure invariance
│   ├── fig3_conductance_map.py        # Fig. 3 analog: pn-junction G(V_L,V_R) maps
│   ├── fig3_plot.py                   # plotting + quantitative checks for Fig. 3
│   ├── fig4_conductance_quantization.py  # Fig. 4 analog: gate-defined channel
│   └── fig4_plot.py                   # plotting + honest assessment for Fig. 4
├── tests/                 # pytest unit tests (fast, CI-sized lattices)
├── data/                  # cached .npz results (conductance maps, band structures)
├── figures/               # generated .png figures
├── requirements.txt
└── LICENSE (MIT)
```

## Installation

```bash
python3 -m venv venv && source venv/bin/activate
pip install "numpy<2" scipy matplotlib tinyarray cython
pip install --no-build-isolation kwant==1.5.0
pip install pytest
```

### Why the two-step, `--no-build-isolation` Kwant install

Kwant 1.5.0 does not ship binary wheels; `pip install kwant` builds from
source, and its sdist contains a **pre-Cythonized `.c` file that assumes the
pre-2.0 NumPy C-API** (`PyArray_Descr` layout). Building it against NumPy
≥2.0 fails with a hard compile error (`'PyArray_Descr' has no member named
'subarray'`), regardless of build isolation settings, because the bundled
`.c` file predates NumPy 2.0's ABI changes. The fix used throughout this
project: pin `numpy<2` *before* installing Kwant, and install Kwant with
`--no-build-isolation` so it picks up your already-installed (pinned) NumPy
during the C-extension build rather than pulling a fresh, unpinned one into
an isolated build environment.

If your platform also lacks a `liblapack`/`libblas` **development**
package (only the runtime `.so.3` is present, not the `-dev` symlinks used
by `-llapack`/`-lblas` at link time), `kwant.linalg.lapack` will fail to
link. Work around it by linking directly against the runtime library path,
e.g. (Debian/Ubuntu paths shown):

```bash
gcc -shared -o kwant/linalg/lapack.cpython-*.so \
    build/temp.*/kwant/linalg/lapack.o \
    /usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3 \
    /usr/lib/x86_64-linux-gnu/blas/libblas.so.3
```

(This is exactly the sequence of failures this project hit, in this sandbox,
building for Python 3.10 on Linux; documented here so the next person doesn't
have to rediscover it.)

## Running the figures

```bash
export PYTHONPATH=src
python3 scripts/fig2_band_structure.py          # ~15 s
python3 scripts/fig3_conductance_map.py --bz 0.0 --sf 40 --n 15   # resumable; run repeatedly until "225/225 done"
python3 scripts/fig3_conductance_map.py --bz 0.2 --sf 40 --n 15   # same
python3 scripts/fig3_plot.py
python3 scripts/fig4_conductance_quantization.py --mode linecut --n 41 --nmax 1.5e11 --n_bog_fixed=-5e10
python3 scripts/fig4_conductance_quantization.py --mode map --n 13 --nmax 1.2e11
python3 scripts/fig4_plot.py
python3 -m pytest tests/ -v
```

The `fig3_*`/`fig4_*` map scripts are **checkpointed**: each invocation
computes as many grid points as fit in ~35 s and appends to a `.npz` cache
in `data/`, so a full conductance map is built by simply re-running the same
command until it reports completion. This was a deliberate design choice to
work within the sandboxed compute environment used to develop this code and
is not required on a normal workstation (there, just raise `--chunk`).

## Method 1 — Band-structure invariance (Fig. 2 analog)

### Physics

Armchair-terminated graphene nanoribbon, lattice constant `a`, hopping `t`,
width parametrized by the number of atomic columns `Na` (paper's "chain
number"). Rather than hand-deriving the standard armchair-ribbon unit-cell
formula (a classic source of sign/parity bugs), `src/stbg/ribbon.py` builds
the lattice **geometrically**: it lays down honeycomb sites for `Na` columns
across three stacked periods along the ribbon axis, and *discovers* the
nearest-neighbor bonds with a KD-tree search (bond length == `a`, to
numerical tolerance) rather than deriving them symbolically. This
simultaneously builds the Hamiltonian and self-validates the lattice —
`tests/test_bandstructure.py::test_lattice_self_consistency_bulk_coordination`
asserts every interior atom has exactly 3 neighbors and the 4 edge atoms
have exactly 2, for every ribbon size used anywhere in this repo.

A uniform out-of-plane field `Bz` is included via Peierls substitution in
the Landau gauge `A = (0, Bz·x, 0)`. For a straight bond, the midpoint rule
is *exact* (not approximate) for this gauge, giving

```
phase_ij = exp(-i (e/ħ) Bz · x_mid · Δy)
```

which is what `ribbon.bloch_hamiltonian` implements.

### Scale reduction (explicit)

The paper uses a 200-nm-wide ribbon: `Na=800` at `sf=1`, `Na=200` at `sf=4`
(dense `1600×1600` and `400×400` Hamiltonians per k-point). A full ~120-point
band structure at `Na=800` takes ~1.3 s/k-point on this sandbox's CPU for
dense diagonalization (`numpy.linalg.eigvalsh`), i.e. minutes total — feasible
in aggregate (multiple chunked calls) but not the point of this replication.
Because Eq. (1)'s invariance claim makes no reference to the absolute ribbon
width — it holds for *any* width, so long as the ribbon is "wide" compared
to the lattice constant — `scripts/fig2_band_structure.py` reruns the
*identical* scaling test at `Na=248` (sf=1) / `Na=62` (sf=4) (ratio 4,
exactly mirroring the paper's 800/200), width ≈ 30.4 nm. Both `248` and `62`
satisfy `Na mod 3 == 2`, the metallic-armchair-ribbon condition — the same
condition the paper's own `800`/`200` choice satisfies (`800 mod 3 == 200
mod 3 == 2`), so this is a gapless-ribbon comparison in both cases, just
like the paper's.

### Results (this repository's own run)

```
[Check 1] max |E_sf1 - E_sf4| over the 12 bands nearest E=0, |ky|<=0.20/nm: 8.63 meV
[Check 3] sf=1 vs sf=4 tight-binding plateaus (Bz=5T), compared directly to each other:
  max |E_sf1 - E_sf4| across 9 plateaus nearest E=0: 1.92 meV
  mean |E_sf1 - E_sf4|: 1.41 meV
```

The `Bz=0` bands (Check 1) and the `Bz=5T` Landau plateaus (Check 3) agree
between `sf=1` and `sf=4` to within a few meV — i.e., the scaling relation
holds numerically, to the precision expected of a ~30-nm-wide ribbon. (Check
2, comparing each `sf` against the *idealized bulk continuum* Landau-level
formula, shows larger ~10-45 meV deviations — but this is expected finite-
ribbon-width physics, not a scaling failure: at `Bz=5T` the magnetic length
is `l_B≈11.5nm`, comparable to our ~30 nm test ribbon, so edge confinement
measurably perturbs the levels relative to the *infinite-sheet* formula —
and both `sf=1` and `sf=4` are perturbed by essentially the *same* amount,
which is exactly why Check 3, comparing them to *each other*, is the
correct test of the paper's actual claim, and passes tightly.)

![Fig 2 replication](figures/fig2_band_structure_invariance.png)

## Method 2 — Two-terminal transport (Figs. 3-4 analogs)

### Physics

`src/stbg/transport.py` builds a rectangular scaled-graphene flake in Kwant
(`kwant.lattice.honeycomb(a=sf·a0)`, `t=t0/sf`), attaches two doped
semi-infinite graphene leads, and applies a spatially-varying on-site
potential converted from a target carrier-density profile via the same
Dirac relation the paper uses at `Bz=0`:

```
E(n) = sgn(n)·ħ·vF·sqrt(π|n|)          V(x,y) = -E(n(x,y))
```

Two density profiles are implemented:

- **Fig. 3 analog** (`fig3_conductance_map.py`): a smooth step in `x`
  between a left-gated density `n_L = α·V_L` and right-gated `n_R = α·V_R`
  (`α = 1e10 cm⁻²/V`, exactly the paper's own quoted simulated bottom-gate
  charging efficiency), producing a pn-junction. Conductance is computed
  from the Landauer transmission via the paper's own contact-resistance
  formula, `G = (e²/h)·[T⁻¹ + Rc/(h/e²)]⁻¹`, `Rc = 1080 Ω` (paper's measured
  value).
- **Fig. 4 analog** (`fig4_conductance_quantization.py`): a narrow channel
  strip (density `n_bg`) flanked by a wide outer region (density `n_bog`),
  reproducing the "discrete bands from a narrow channel embedded in a wide
  Dirac continuum" geometry.

Both a uniform-field Peierls-substitution hopping function (`Bz=0.2T` panel)
and the doped-lead trick — giving leads a fixed, physically-motivated
carrier density (`n_lead=1.5e11 cm⁻²`, again the paper's own Fig. 4
convention) so that `E=0` sits inside a propagating band regardless of the
ribbon-width-dependent confinement gap a *pristine* lead of the same width
might have — are implemented and unit-tested
(`tests/test_transport.py::test_uniform_potential_flake_is_ballistic`
confirms `T` exactly equals the mode count for a junction-free, uniformly
doped flake — i.e., zero spurious backscattering from the machinery itself).

### Scale reduction (explicit)

The paper's actual suspended device is `L=1680 nm × W=2125 nm`; at
`sf=100` that's still ~41,000 atoms, and the map in Fig. 3 has dense
sampling over `(V_L,V_R)`. Solving that many two-terminal scattering
problems, each needing a sparse linear solve, was not feasible inside this
project's per-command time budget (no MUMPS was available in this sandbox
either — see Installation notes — so Kwant falls back to SciPy's sparse
solver, which is markedly slower). We instead use `L=W=200 nm` (Fig. 3) /
`L=W=220 nm`, 50-nm channel (Fig. 4), `sf=40` / `sf=30` respectively —
smaller in linear scale by roughly an order of magnitude — and an idealized
tanh-smoothed potential instead of the paper's FEM-derived `n(x,y)`.

### Results (this repository's own run)

**Fig. 3 analog** (`--n 15`, i.e. 15×15 = 225 grid points per map, `V_L,V_R
∈ [-6,6] V`, matching the paper's own quoted density scale of `|n|` up to
~6e10 cm⁻² / `|E|` up to ~28 meV for this device):

```
unipolar corners (VL=VR=+-6V): mean G = 4.97 e^2/h
bipolar corners  (VL=-VR=+-6V): mean G = 2.93 e^2/h
charge-neutrality point (VL=VR=0): G = 0.0001 e^2/h
Observed ordering (unipolar > bipolar > CNP, as physically expected): True
```

![Fig 3 replication](figures/fig3_conductance_maps.png)

This reproduces the qualitative structure of the paper's Fig. 3(c)-(f): two
high-conductance unipolar quadrants, two suppressed bipolar quadrants, and a
conductance minimum at the charge-neutrality point. The paper's *finer*
Fabry-Pérot fringe structure within the bipolar quadrants is not resolved at
our 15×15 grid resolution — a direct, acknowledged consequence of the
compute-budget-driven grid coarsening, not a physics discrepancy.

**Fig. 4 analog:**

```
Bipolar-regime T:  mean=4.43, std=0.74, range=[3.34, 5.56]
Unipolar-regime T: mean=5.59, std=0.60, range=[4.25, 6.46]
```

![Fig 4 replication](figures/fig4_conductance_quantization.png)

The qualitative trend the paper predicts — bipolar transmission
systematically suppressed relative to unipolar transmission, from Klein
collimation at the channel's pn interfaces — is reproduced. The paper's
*clean, flat* conductance plateaus stepping in units of `4e²/h` are **not**
cleanly resolved here. `scripts/fig4_plot.py` prints the honest reason: our
channel (50 nm, ~12 lattice periods across at `sf=30`) and flake (220×220
nm) are roughly an order of magnitude smaller in every linear dimension than
the paper's (~2×2 μm flake, 150 nm channel), so the channel's own 1D
subbands are not spaced far enough apart, relative to Fabry-Pérot
resonances set by the finite flake length, to produce clean flat plateaus
rather than structure riding on unaveraged finite-size oscillations. This is
flagged as a genuine scale limitation of the replication, not evidence
against the paper's claim.

## Testing

```bash
python3 -m pytest tests/ -v
```

17 tests, all passing, covering: the Eq. (1)-(3) scaling arithmetic against
the paper's own quoted numbers (sf≪66/264/180÷√Bz); honeycomb-lattice
self-consistency (bond counts, coordination numbers); the metallic
`Na mod 3 == 2` condition; a regression guard against the exact unit bug
that this project's own development hit (see below); the sf=1-vs-sf=4
band- and Landau-level-invariance claims; and Kwant-transport smoke tests
(conductance-formula algebra, density-energy relation, and a
zero-backscattering sanity check for a junction-free flake).

### A bug this project found and fixed, for transparency

An early version of `ribbon.bloch_hamiltonian` multiplied `ky` (intentionally
kept in convenient units of nm⁻¹) by the ribbon period `Ty` *after*
converting `Ty` to meters, producing a Bloch phase that was numerically ≈1
for any physically relevant `ky` — i.e., every computed band came out
perfectly flat, an easy mistake to miss by eye on a first plot. It was
caught by inspecting the first Fig. 2 plot (flat bands where a Dirac cone
was expected), root-caused to the unit mismatch, fixed, and a regression
test (`test_bands_actually_disperse_with_ky`) was added specifically so it
cannot silently reappear. Documented here in the interest of the "verify
your own work, no hallucinated results" standard this project was held to.

## References

1. M.-H. Liu et al., *Scalable Tight-Binding Model for Graphene*,
   Phys. Rev. Lett. **114**, 036601 (2015).
2. S. Datta, *Electronic Transport in Mesoscopic Systems*, Cambridge
   University Press (1995). [Landauer-Büttiker formalism]
3. C. W. Groth, M. Wimmer, A. R. Akhmerov, X. Waintal, *Kwant: a software
   package for quantum transport*, New J. Phys. **16**, 063065 (2014).
   [The Kwant package used for all transport calculations here.]

## License

MIT (see `LICENSE`).
