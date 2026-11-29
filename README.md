# monopole-boundaries

Boundary states for chiral U(1) symmetries of 2d Weyl fermions, used to put a cost on U(1) charge vectors of the Standard Model through the symmetric boundary condition they need at a monopole core.

## The letter

This code reproduces every number in the letter *Monopole cores single out the Standard Model hypercharge* (T. Bandyopadhyay). Where each part comes from:

- One generation, the two hypercharges and their cores: `results/stage3_sm.tsv`, `results/stability_quotients.tsv`; the global forms (Table I of the letter, Table S-quot of its supplement): `results/stage3_quotients.tsv`.
- Three generations, the 258 locked classes with |W_i| ≤ 2 and their Δ ≤ 2 cores (Fig. 1): `results/stage5_three_gen.tsv`, `results/stage5_marginal_w2.tsv`, `results/mover_count.tsv`, drawn by `scripts/figures.py`.
- The theorem for every W, including the families F_v and G_v: `scripts/stage5_general_proof.py`; the mode count, its identity N = Σd|x|/12 + n₁ and the mass terms behind z: `scripts/mover_count.py`.
- Non-minimal and zero-flux sectors: `scripts/sector_bound.py`, `results/unstable_sectors_w2_b2.tsv`, `results/sectors_mx2_w2_b2.tsv`, `results/sectors_mx3_w2_b2.tsv`.
- Charge minimality (Table S-minimal): `scripts/charge_minimality.py`, `results/charge_minimality.tsv`.
- Stability and generation structure of the cores: `scripts/boundary_stability.py`, `scripts/stability_g6.py` (`results/stability_g6.txt`), `scripts/generation_structure.py`; the unbroken colour SU(2): `scripts/core_symmetry.py`.
- The ranking with g first (Table S-gfirst): `scripts/ranking_gfirst.py`, `results/ranking_gfirst.tsv`.
- Locking to one centre (Table S-partial): `scripts/locking_partial.py`, `results/locking_partial_Z3_h6.tsv`, `results/locking_partial_Z2_h7.tsv`; the unlocked example e^c_1 − e^c_2: `scripts/unlocked_example.py`.

## Requirements

Python 3.10 or later; the code uses only the standard library and exact integer and rational arithmetic. The tests need `pytest` (`pip install -r requirements.txt`) and run with `python3 -m pytest tests`. Every script is run from the repository root.

## Licence

MIT; see `LICENSE`.

## Layout

- `monobound/linalg.py`: exact rational and integer linear algebra (Gaussian elimination, column Hermite form with transform, integer kernels, lattice bases).
- `monobound/boundary.py`: the Boyle Smith–Tong construction ([arXiv:1912.01602](https://arxiv.org/abs/1912.01602)).
- `monobound/sm.py`: Standard Model fermions as Weyl components with integer-normalised Cartan weights; named U(1) charge vectors.
- `monobound/reduce.py`: reduction of 4d Weyl fermions on a Cartan monopole to 2d chiral movers, and the 2d anomaly conditions.
- `monobound/anomaly.py`: the 4d anomaly polynomial from representation data (dimensions, Dynkin and cubic indices), restricted to the Cartan torus.
- `monobound/completion.py`: the minimal boundary entropy over full-rank completions of a set of preserved U(1)s.
- `monobound/flux.py`: the Dirac-allowed flux lattice and the minimal X monopoles.
- `monobound/delta.py`: F_Δ, the smallest largest scaling dimension over symmetric gapping sets.
- `monobound/orbits.py`: the completion search with candidates stored up to permutations of identical in-movers; the default for serial searches.
- `monobound/stream.py`: the completion search with its first levels streamed from a constrained generator instead of stored; the fallback when the stored-list search runs out of memory.
- `monobound/gap2.py`: exact test for F_Δ ≤ 2 through completions of denominator 2 and the parity of 2R.
- `monobound/pool.py`: process pool with a per-worker memory cap that records sectors exceeding it as `memory` and restarts after a killed worker.
- `monobound/atlas_sm.py`: three-generation Standard Model charges: U(1) extensions alongside Y, and the assignments 6Y + 6W locked to the Z₆ centre.
- `monobound/survey.py`: parallel runner for F_g over many sectors, writing results as they finish.
- `scripts/stage3_sm.py`: produces `results/stage3_sm.tsv`, the one-generation candidates and their minimal monopoles.
- `monobound/quotient.py`, `scripts/stage3_quotients.py`: minimal monopoles of Y and MRW for each global form SU(3) × SU(2) × U(1) / Γ, producing `results/stage3_quotients.tsv`.
- `scripts/stage5_three_gen.py`: the three-generation Z₆ family against 6Y, producing `results/stage5_three_gen.tsv`.
- `scripts/stage5_gap2.py` (`--list` prints its task indices): for 6Y and every Z₆-locked three-generation class with |W| ≤ `--wmax`, whether its minimal monopole core gaps with Δ ≤ 2 and the smallest g² among such boundaries, producing `results/stage5_marginal_w<wmax>.tsv`.
- `scripts/stage5_marginal_summary.py`: per-class summary of `results/stage5_marginal_w<wmax>.tsv`, bounding unfinished sectors with `marginal_g2_lower_bound`.
- `scripts/locking_partial.py`: three-generation classes locked to only the SU(2) or only the SU(3) centre, their minimal monopoles in the faithful group, and their cheapest marginally gapped cores, producing `results/locking_partial_<quotient>_h<height>.tsv`.
- `scripts/ranking_gfirst.py`: ranking g first and then Δ, the smallest Δ among the boundaries with g² = 6 for 6Y and for the class tied with it on g, producing `results/ranking_gfirst.tsv`.
- `monobound/rdelta.py`: Δ of a fixed boundary, the smallest T for which Λ[R] has a basis of vectors with |λ|² ≤ T.
- `scripts/stability.py`: Brandt–Neri stability of every flux sector used, the stable fluxes of minimal X flux for 6Y, and the one-generation quotient table restricted to stable sectors, producing `results/stability_quotients.tsv`.
- `scripts/unstable_sectors.py`: the Brandt–Neri unstable sectors with X flux 1/6, or with `--mx k` every allowed sector with X flux k/6, for every locked three-generation class with |W| ≤ `--wmax`: N − z, the bound on g² at Δ ≤ 2, and the exact Δ ≤ 2 test where the bound allows g² ≤ 8, producing `results/unstable_sectors_w<wmax>_b<box>.tsv` or `results/sectors_mx<k>_w<wmax>_b<box>.tsv`.
- `scripts/charge_minimality.py`: plain sizes of the charges (Σ|x|, Σ d|x|, Σ d x², max|x|) over every Z₆-locked three-generation class that could tie or beat 6Y, for all W, producing `results/charge_minimality.tsv`.
- `scripts/boundary_stability.py`: every boundary of 6Y with Δ ≤ 2 and g² = 8, its boundary operators of dimension h ≤ 1, which of them preserve the charges, and the structure of the neutral marginal ones.
- `scripts/generation_structure.py`: the smallest one-generation g², and how 6Y's boundaries with g² = 8 and g² = 6 split over the generations; the flavour groups of 6Y and of the class tied with it on g.
- `scripts/sector_bound.py`: a bound N − z ≥ 13, valid for every W, at every sector with nonzero X flux other than the minimal ones; the stability of the sectors with X flux 0, and at the coroot m_L = 1 the count N = 12 for every class and the classes that reach Δ = 2, g² = 8 there.
- `scripts/mover_count.py`: the number of chiral modes at the minimal monopole for every locked class with |W| ≤ 2, what separates 6Y from the class tied with it on g, and checks of the identity N = Σd|x|/12 + n₁ and of the fact that every pair counted by z is a gauge-invariant mass term, producing `results/mover_count.tsv`.
- `scripts/unlocked_example.py`: the unlocked assignment X = e^c_1 − e^c_2 (x_e = (1, −1, 0), every other field neutral): it checks the four anomaly conditions, and at its stable minimal monopole (X flux one) finds one in- and one out-mover of opposite charges, glued by the trivial reflection with Δ = 1 and g² = 1.
- `scripts/core_symmetry.py`: which cores preserve the SU(2) inside colour left unbroken by the minimal monopole, by whether R glues every in-mover current term of each unbroken root to an out-mover one, allowing relabellings of identical movers. 6Y's Δ = 2, g² = 8 core preserves it in both minimal sectors, and its movers all have |q| = 1, so they are rotation singlets; of 6Y's four g² = 6 boundaries two preserve it, and so does F₃'s. `--skip-g6` checks the Δ = 2 core alone, in seconds.
- `scripts/stability_g6.py`: the boundary operators with h ≤ 1 on the g² = 6 boundaries of 6Y and of the class tied with it on g, and on 6Y's g² = 8 core, using Λ* = Zᴺ + Rᵀ Zᴺ.
- `scripts/figures.py`: the landscape figure `figures/fig_landscape.tex`, every one of the 258 locked classes with |W_i| ≤ 2 placed at its minimal monopole by N (modes bound at the core) and N − z (unpaired modes), marked (black and white) by whether a boundary with Δ ≤ 2 exists, with the g² floor 2^⌈(N−z)/4⌉ on the right axis; compiled through the standalone wrapper `figures/preview_fig_landscape.tex` into `figures/fig_landscape.pdf`, the file the paper includes (needs pdflatex with pgfplots). It reads `results/stage5_marginal_w2.tsv` and `results/mover_count.tsv`, and prints the classes on N − z = 12 and those with a Δ ≤ 2 boundary.
- `scripts/stage5_general_proof.py`: checks the steps of the general-W proof that 6Y is the unique locked class with the cheapest marginally gapped core, including the cubic condition at equality, solved for every W: with the quarks at their minimisers, 2Σx_L³ + Σx_e³ = 486 (σ = 3) or 810 (σ = −3), the unpaired lepton charges form finitely many sets, and the only solutions are 6Y, F_v and G_v.
- `tests/`: the gates and unit tests.

## Boundary states

N left-moving Weyl fermions carry charges `Q[α][i]` and N right-movers carry `Qbar[α][i]` under U(1)^N. A boundary preserving all N U(1)s exists when `Q Qᵀ = Qbar Qbarᵀ`, and it is labelled by the rational orthogonal matrix `R = Qbar⁻¹ Q`.

| Quantity | Definition | Function |
|---|---|---|
| Λ[R] | {λ ∈ Zᴺ : Rλ ∈ Zᴺ}, computed as the dual of Zᴺ + RᵀZᴺ | `lattice` |
| g_R | √Vol Λ[R] | `g_value`, `g_squared` |
| Λ[R, R′] | {λ ∈ Zᴺ : Rλ = R′λ ∈ Zᴺ} | `intersection_lattice` |
| G[R, R′] | √(Vol Λ[R] Vol Λ[R′]) / Vol Λ[R, R′] · √det′(1 − RᵀR′) | `degeneracy`, `degeneracy_squared` |
| class | same class iff G[R, R′] ∈ Z (otherwise G ∈ √2 Z: an unpaired Majorana zero mode) | `same_class` |

All arithmetic is exact. Squared quantities are `Fraction`s; `g_value` and `degeneracy` return strings such as `3√2`.

```python
from monobound import BoundaryCondition
bc = BoundaryCondition(Q=[[3, 4], [-4, 3]], Qbar=[[5, 0], [0, 5]])
bc.R, bc.volume, bc.g   # (1/5)[[3, 4], [-4, 3]], 5, '√5'
```

## Monopole reduction

Fermions are three-or-fewer generations of Q, u^c, d^c, L, e^c as left-handed Weyl fields, split into components by colour and isospin. Abelian generators are integer-normalised:

| Generator | Charges |
|---|---|
| `X` | candidate U(1)_X: a length-5 vector (all generations) or length 5·n_gen, constant on each multiplet |
| `Y6` | 6Y: Q 1, u^c −4, d^c 2, L −3, e^c 6 |
| `T3L` | 2T³ of SU(2): doublet (1, −1) |
| `T3c` | 2T³ of SU(3): triplet (1, −1, 0) |
| `T8c` | 2√3 T⁸ of SU(3): triplet (1, 1, −2) |

Anti-triplets carry negated colour weights. `Monopole(x, ngen, generators)` fixes the matter and the preserved generators; the default preserves all five. A flux sector assigns a rational flux to each preserved generator. Component i sees q_i = Σ_c m_c c_i, which must be an integer for every component (Dirac quantisation, so fractional fluxes such as the Z₆ sector (Y6, T3L, T8c) = (1/6, 1/2, 1/3) are allowed). Its lowest partial wave gives |q_i| 2d movers, in for q_i > 0 and out for q_i < 0, each with the 4d charges of component i.

`Monopole.reduce(flux)` returns the 2d theory: mode counts, the charge rows `(Q, Qbar)` that feed `BoundaryCondition` once completed to full rank, the 2d anomaly matrix A_ab = Σ_i q_i a_i b_i, the gravitational anomaly Σ_i q_i, and `admits_symmetric_boundary()`.

The flux expansion is A_ab(m) = Σ_c m_c T_cab with T_cab = Σ_i c_i a_i b_i, so a symmetric boundary in every flux sector is equivalent to the vanishing of X³, X²Y, XY², X–grav, X·SU(2)², X·SU(3)² (and the SM-only anomalies) for the preserved generators.

## Completion search

`minimal_completion(Q, Qbar)` returns the smallest Vol Λ[R] = g² over rational orthogonal R with Qbar R = Q, that is over every completion of the preserved U(1)s to a full-rank anomaly-free U(1)^N.

Each admissible R is an orthonormal frame f_j = Rᵀ e_j with ⟨f_j, q_α⟩ = Qbar[α][j]. If every f_j lies in (1/D) Zᴺ then Vol Λ[R] ≥ D, since Zᴺ / Λ[R] has an element of order equal to the largest denominator of a column. Frames are searched for D = 1, 2, …; once D reaches the smallest volume found, that volume is the minimum. The search

- enumerates candidates z ∈ Zᴺ with |z|² = D² and Q z = D Qbar[:, j];
- keeps each out-mover's candidates orthogonal to the frame so far, with the row-norm capacity of each in-coordinate as a bound;
- prunes a partial frame once its own lattice index reaches the best volume, since Zˢ / Λ_S injects into Zᴺ / Λ;
- merges states that differ by permuting identical in-movers or identical out-movers.

Identical in-movers can be permuted without changing anything, so by default (`orbits=True`) the search stores one candidate per orbit: values non-increasing along each cell of identical in-movers. After vectors are chosen, the remaining symmetry permutes within the refined cells on which every chosen vector is constant; the next vector is drawn from candidates sorted on those cells, and live candidates are redistributed over a cell whenever a chosen vector splits it. Every frame is equivalent to one reached this way, so the minimum is unchanged, and the feasibility checks count each stored vector's whole orbit. On the three-generation sectors with 12 and 13 movers this halves the running time.

When the stored candidate lists do not fit in memory, the search is rerun with its first two levels streamed (`stream_depth=2`). There each candidate is generated on demand under all the constraints the lists are filtered by: the charges, orthogonality to the vectors already chosen (a linear condition, so it prunes the enumeration directly), the per-coordinate capacity and the current cells. At the handover depth the remaining lists are generated under these constraints and the orbit search continues. It returns the same minimum, uses far less memory and is much slower, so it runs only after a MemoryError, which the per-worker cap in `pool.py` turns any memory overrun into. `max_seen` additionally caps the record of visited states without changing results.

A result is `exact` when every D below the best volume was searched in full, and otherwise a bracket [lower bound, volume]. `workers > 1` splits each D into subtrees on a process pool with a shared best volume; split subtrees cannot merge equivalent states across each other, so this is slower except when one large sector dominates.

## Gapping search

`minimal_gapping(Q, Qbar)` returns F_Δ. A symmetric gapping set is N integer vectors ℓ = (λ, μ) that are null (|λ|² = |μ|²), mutually null (λ_a·λ_b = μ_a·μ_b), neutral (Q λ = Qbar μ), and span a Lagrangian sublattice of Z²ᴺ. Then μ = Rλ for an admissible R, the λ_a form a basis of Λ[R], and the vertex operator cos(λ·φ_in − μ·φ_out) has scaling dimension |λ|². F_Δ is the smallest T for which a gapping set with every |λ_a|² ≤ T exists.

For T = 1, 2, … the search collects every gapping vector with |λ|² ≤ T and looks for a set of N. It branches on the uncovered coordinate with the fewest candidates (the λs and μs are bases, so every coordinate is touched), requires every partial set to span a primitive sublattice of Z²ᴺ (a subset of a basis of the final primitive lattice does), merges states equal up to permuting identical movers, and accepts a full set when |det(λ_1 … λ_N)| = Vol Λ[R]. The first T with a set is F_Δ; a T whose search exceeds the node budget makes the result a bracket.

## The test F_Δ ≤ 2

`gapping_le2(Q, Qbar)` decides exactly whether F_Δ ≤ 2. A gapping set with every |λ|² ≤ 2 exists for R iff Λ[R] is spanned by vectors ±e_i and ±e_i ± e_j. Such a full-rank lattice is Z^S ⊕ (⊕ D_B), which contains 2Zᴺ; since R maps Λ[R] into Zᴺ, 2R is integral. So

  F_Δ ≤ 2 ⟺ some admissible R with denominator 2 has Λ[R] spanned by its norm-1 and norm-2 vectors.

If some out-mover has no denominator-2 candidate, no such R exists and F_Δ > 2 at once. `marginal_g2_lower_bound(Q, Qbar)` bounds the smallest g² at Δ ≤ 2 without a search: Λ[R] = Z^S ⊕ (⊕ D_B) with every block of size 4: the rows and columns of 2R have norm 4, so a nonzero row of 2R mod 2 covers one block of four or two blocks of two, and blocks of two would make the columns of 2R mod 2 dependent, contradicting the index of Λ[R]; R then acts on each block as a 4 × 4 matrix with entries ±½, and g² = 2^(number of blocks), and a coordinate in S needs an in-mover and an out-mover with opposite charges. With z the largest number of such disjoint pairs, g² ≥ 2^⌈(N − z)/4⌉. With `minimise=True` the enumeration continues and returns the smallest g² among the boundaries with Δ ≤ 2, a power of 2; for 6Y on one generation it is 2, the Callan–Rubakov boundary.

With P = 2R mod 2, e_i ∈ Λ[R] iff column i of P is zero and e_i ± e_j ∈ Λ[R] iff columns i and j agree, so the condition is: no nonzero column of P is unique, and the number of distinct nonzero columns equals rank over GF(2) of P. The denominator-2 completions are enumerated by the orbit-reduced frame search, and a partial frame with a unique nonzero column is discarded, since column classes only refine.

## Minimal X monopoles

A flux sector is allowed when every fermion component, W boson and gluon sees an integer effective charge; the Higgs is not imposed, since its X charge is not fixed by X. The allowed fluxes form the lattice dual to the fields' charge lattice. The minimal X monopoles of a U(1)_X are the allowed sectors with the smallest positive X flux and every other flux in (−1/2, 1/2]. When X duplicates 6Y, the X direction is Y6. For 6Y they are the Z₆ monopole, (Y6, T3L, T8c) = (1/6, 1/2, 1/3), and its colour-Weyl image.

F_g of a U(1)_X is the smallest g² over its minimal monopoles; it is flagged partial when a sector that could lower it was skipped (more than `--max-N` movers) or only bracketed.

## Stage 3 results

Every value below is an exact minimum.

One generation of Standard Model fermions. Source: `python3 scripts/stage3_sm.py`. Up to height 6 the anomaly-free primitive vectors on (Q, u^c, d^c, L, e^c) are 6Y alone when Y is preserved, and 6Y, its u^c ↔ d^c relabelling (1, 2, −4, −3, 6) and the MRW hypercharge (0, 1, −1, 0, 0) when X replaces Y. Every minimal monopole is computed:

| U(1) | setting | minimal X flux | N | F_g | F_Δ |
|---|---|---|---|---|---|
| 6Y | alongside Y | Z₆ (1/6, 1/2, 1/3) | 4 | 2 | 2 |
| 6Y | in place of Y | Z₆ | 4 | 2 | 2 |
| MRW | in place of Y | 1 | 3 | 3 | 3 |

The relabelled 6Y gives the same values as 6Y. Both functionals rank the Standard Model hypercharge below the MRW hypercharge. The hypercharge's minimal monopole is the Z₆ one, which exists because its charges are correlated with the colour and isospin centres; MRW's smallest monopole carries a whole unit of X flux.

Y is selected through the non-abelian centre. Its minimal monopole carries 1/6 of a unit of hypercharge flux together with the SU(2) and SU(3) centre fluxes, which the charges allow because they are locked to both centres. MRW's charges are tied to neither, so its smallest monopole carries a whole unit of X flux. Restricting the global form to SU(3) × SU(2) × U(1) / Γ, admitting only flux sectors whose SU(2) and SU(3) centre classes lie in Γ (source: `python3 scripts/stage3_quotients.py`; sectors with more than 12 movers are searched only for g² < 4):

| Γ | Y: minimal flux | Y: movers | Y: F_g | MRW: F_g |
|---|---|---|---|---|
| Z₆ | 1/6 | 4 | 2 | 3 |
| Z₃ | 1/3 | 6 | 3 | 3 |
| Z₂ | 1/2 | 9 | 6 | 3 |
| 1 | 1 | 18 | ≥ 4 | 3 |

Only Brandt–Neri stable sectors are kept, those in which every W boson and gluon has |q| ≤ 1 (`brandt_neri_stable` in `monobound/quotient.py`; source `python3 scripts/stability.py`, producing `results/stability_quotients.tsv`). The Z₂ sector with colour flux (½, ½), with 10 movers and g² ≥ 4, and the sectors with colour flux (½, ½) at Γ = 1 and for MRW (5 movers, g² = 4) have a gluon with |q| = 2 and are unstable. For 6Y with the Z₆ quotient the stable fluxes of minimal X flux are exactly the six Weyl images of m_Y, and every three-generation and partial-locking result quoted comes from a stable sector.

Y is preferred only when both centres are used. In Y's Z₆ sector and MRW's sector the preserved charges have full rank, so the boundary is unique, the N-mover dyon, with g² = N/2 for even N and N for odd N (`test_dyon_volume` in `tests/test_boyle_smith_tong.py`).

## Three generations, flavour-dependent charges

Three generations of Standard Model fermions, X the only abelian factor. The assignments locked to Z₆ are X = 6Y + 6W with W integral (`monobound/atlas_sm.py`), counted up to the relabellings of X as the only U(1). Each is compared at its two minimal Z₆ monopoles by its cheapest marginally gapped core: whether a boundary with Δ ≤ 2 exists, and the smallest g² among those boundaries. Sources: `python3 scripts/stage5_gap2.py --wmax 2`, then `python3 scripts/stage5_marginal_summary.py --wmax 2`.

For |W| ≤ 2 there are 258 classes. 246 have Δ > 2 in every sector. Six reach Δ = 2, each with a core made of blocks of four movers, g² = 2^(N/4):

| movers N | 12 | 16 | 20 | 24 | 28 | 32 |
|---|---|---|---|---|---|---|
| smallest g² at Δ = 2 | 8 | 16 | 32 | 64 | 128 | 256 |

The N = 12 class is 6Y, with one Callan–Rubakov block per generation. The six classes whose sectors did not finish have N − z ≥ 30 in every open sector, so g² ≥ 256 at Δ ≤ 2 by `marginal_g2_lower_bound`; the summary script prints both. On g² alone 6Y ties with 6Y + 6(L₃ + e₃ − L₁ − e₁), both at 6 (`results/stage5_three_gen.tsv`); that class has Δ > 2.

## Three generations: general W

**Theorem.** Let X = 6Y + 6W be a primitive anomaly-free three-generation assignment locked to Z₆, with X the only abelian factor. At its minimal Z₆ monopoles every symmetric gapping set has Δ ≥ 2, and every boundary with Δ = 2 has g² ≥ 8. Equality g² = 8 holds only for 6Y, up to relabelling, where it is attained by one Callan–Rubakov block per generation.

**Proof.**

1. *Minimal monopole.* Gauge-boson integrality puts the centre fluxes in ½Z (weak) and ⅓Z (colour), so m_X x_i ∈ ⅙Z for every field; X is primitive, so m_X ∈ ⅙Z. The minimal monopoles are the two Z₆ sectors with m_X = 1/6, related by the colour Weyl group, with the same mover counts. Write N for the number of in-movers and z for the largest number of disjoint in/out pairs with opposite charges.

2. *Reduction.* By the Δ ≤ 2 lemma (`monobound/gap2.py`), Λ[R] = Z^S ⊕ (⊕ D_B) with blocks of size 4, |S| ≤ z, and g² = 2^(number of blocks) ≥ 2^⌈(N − z)/4⌉. Δ = 1 would need g² = 1, so N − z ≥ 12 gives Δ ≥ 2 and g² ≥ 8.

3. *Mover counts.* With x_Q ≡ 1, x_ū ≡ 2, x_L ≡ 3, x_e ≡ 0 (mod 6), the effective charges at the Z₆ monopole give the following counts of movers per field:

   | field | Σ\|q\| over its components |
   |---|---|
   | Q | \|x_Q\|, plus 2 when x_Q = 1 |
   | each antitriplet u^c, d^c | \|x\|/2 |
   | L | \|x_L\|/3 |
   | e^c | \|x_e\|/6 |

   Opposite charges need negated SU(2) and colour weights, so pairs form only between L's (upper of one, lower of the other, x_L′ = −x_L) and between e^c's (x_e′ = −x_e). Within each class of |x| the matching leaves |p − m| of the copies unpaired, where p and m count the signs, so the lepton contribution to N − z is Σ |p − m| |x|/6 for L and Σ |p − m| |x|/12 for e^c, at least |Σ x_L|/6 + |Σ x_e|/12.

4. *Linear anomalies.* With σ = Σ x_Q, the SU(3)², SU(2)² and gravitational conditions give Σ x_ū = −2σ, Σ x_L = −3σ and Σ x_e = 6σ. Hence

   N − z ≥ ½ Σ|x_Q| + n₁ + ¼ Σ|x_ū| + |σ|,  n₁ = #{x_Q = 1}.

   σ ≡ 3 (mod 6). For |σ| ≥ 9 the right side is at least 2|σ| ≥ 18. For σ = 3 it is 12 only for Q = (1, 1, 1) with antitriplets (2, 2, 2, −4, −4, −4), and at least 13 otherwise; for σ = −3 it is 12 only for Q = (1, 1, −5) with antitriplets (−4, 2, 2, 2, 2, 2), and at least 13 otherwise. So N − z ≥ 12.

5. *Equality.* N − z = 12 also needs the lepton inequality to be tight. Then the cubic condition, whose quark part is fixed in each case, leaves exactly
   - 6Y;
   - F_v: Q = (1,1,1), antitriplets as 6Y, L = (−9, v, −v), e^c = (0, 6, 12);
   - G_v: Q = (1,1,−5), antitriplets (−4,2,2,2,2,2), L = (9, v, −v), e^c = (−6, −6, −6);

   for v ≡ 3 (mod 6), v ≥ 3.

6. *The families.* For F_v and G_v the movers of L(±v) pair completely, and the unpaired movers have the same charges for every v. A boundary with Δ ≤ 2 and g² = 8 needs three blocks of size 4 covering N − z = 12 coordinates, so |S| = z: every opposite pair is a signed permutation and the unpaired movers form three Callan–Rubakov blocks. Each block is an orthogonal 4 × 4 piece of R preserving the charges, so it is anomaly-free on its own: with t = 2T³_L, its in- and out-movers have equal Σx², Σt² and Σxt.
   - *F_v.* The two in-movers with x = 12 must lie in different blocks (2·144 exceeds any four out-movers), and each block holding one needs at least two out-movers with x = −9 to match Σx² ≥ 144; there are only three.
   - *G_v.* The unpaired movers are, as (x, t): in 4 × (1, +1), 5 × (2, 0), 2 × (9, +1), 1 × (9, −1); out 2 × (1, −1), 1 × (−5, +1), 4 × (−5, −1), 2 × (−4, 0), 3 × (−6, 0). Two x = 9 in-movers cannot share a block (162 > 36 + 36 + 36 + 25 = 133), so each block holds exactly one. In a block holding a (9, +1), let k ≤ 3 count its (1, +1) in-movers and a ≤ 2, p, m its (1, −1), (−5, +1), (−5, −1) out-movers. Σxt gives 9 + k + a = 5(m − p), so k + a = 1 and m − p = 2; Σt² gives 1 + k = a + p + m, so k = 1, a = 0, m = 2, p = 0. The block's remaining two out-movers are antitriplets (−4) or e^c (−6), b + e = 2, and Σx² requires 16b + 36e = 40, which has no solution.

   Neither family has a g² = 8 core, for any v. `scripts/stage5_general_proof.py` checks this by searching all splittings into three such blocks, and confirms with `gapping_le2` that F_3 and G_3 have no boundary with Δ ≤ 2 at all. It also checks by hand-sized enumeration that the out-movers of F_3 with x = −9 are neither minus an in-mover nor half a signed sum of four, which excludes Δ ≤ 2 for F_3 directly; F_3 is the class tied with 6Y on g alone.

7. *6Y* has N = 12, z = 0, and three Callan–Rubakov blocks give Δ = 2, g² = 8. ∎

Every step is analytic. `python3 scripts/stage5_general_proof.py` checks steps 4–6 on every locked class with |W_i| ≤ 2 and on F_v, G_v up to v = 51.

## Three generations: unstable sectors

The minimal monopoles are the Brandt–Neri stable sectors with X flux 1/6. The unstable allowed sectors with the same X flux do not change the comparison. Source: `python3 scripts/unstable_sectors.py --wmax 2 --box 2`, producing `results/unstable_sectors_w2_b2.tsv`. Inside the box |m| ≤ 2 there are 19 Weyl classes of such fluxes, the same for every locked class. Over the 258 classes with |W| ≤ 2 the smallest N − z at each of them is at least 18, rising with the flux (18, 20, 23, 24, 27, … for the lowest), against 12 at the stable sectors. So every boundary with Δ ≤ 2 there has g² ≥ 32, and no unstable sector reaches 6Y's g² = 8.

## Three generations: ranking g first

On g alone 6Y ties with 6Y + 6(L₃ + e₃ − L₁ − e₁), both at g² = 6. Ranking g first, the tie is broken by the smallest Δ among the boundaries with g² = 6. Such a boundary has 6Z^N ⊂ Λ[R], so 6R is integral, and the boundaries are the denominator-6 frames of volume 6. Since 6 is not a power of 2, Δ ≥ 3. Source: `python3 scripts/ranking_gfirst.py`, producing `results/ranking_gfirst.tsv`.

| class | boundaries with g² = 6, per sector | smallest Δ among them |
|---|---|---|
| 6Y | 4 | 6 |
| 6Y + 6(L₃ + e₃ − L₁ − e₁) | 1 | 6 |

Up to symmetry, in both minimal sectors. For 6Y the members of Λ[R] with |λ|² ≤ 5 do not have full rank, and those with |λ|² ≤ 6 contain a basis. Ranking g first, the two classes tie at (g², Δ) = (6, 6); ranking Δ first, 6Y alone has Δ = 2, with g² = 8. The tie is broken only by preferring a core of four-fermion processes at g² = 8 to one of dimension-6 operators at g² = 6.

## Three generations: chiral modes at the core

N, the number of in-movers at the minimal monopole, is the central charge of the two-dimensional theory at the core. 6Y is the unique Z₆-locked class with the smallest N, for every W: N ≥ N − z ≥ 12, with N − z = 12 only for 6Y, F_v and G_v, and in F_v and G_v the doublets of charge ±v always pair, so z ≥ 1 and N ≥ 13. Source: `python3 scripts/mover_count.py`, producing `results/mover_count.tsv`; over the 258 classes with |W| ≤ 2 the smallest values are 12 (6Y alone), 13, 13, 14, …. The count is a weighted size of the charges, N = Σd|x|/12 + n₁ (d the dimension of the multiplet, n₁ the number of copies of Q with x = 1), checked at every minimal sector. Every pair counted by z is a gauge-invariant mass term, L_iL_j or e_ie_j with opposite charges: all 133 classes with z > 0 have one, and among the 76 classes with no mass term the smallest N are 12 (6Y alone), 14, 14, 15.

| | N, z | Σ\|x\| | Σ d x² | max\|x\| | lepton electric charges with a Higgs of x = 3 |
|---|---|---|---|---|---|
| 6Y | 12, 0 | 48 | 360 | 6 | L: (0, −1) ×3; e^c: 1 ×3 |
| F₃ | 13, 1 | 54 | 576 | 12 | L: (−1, −2), (0, −1), (1, 0); e^c: 0, 1, 2 |

So F₃, tied with 6Y on g alone, is separated from it by the number of chiral modes at the core, without ranking Δ first.

Counting does not extend across global forms: for one generation the observed hypercharge binds 4 modes in the Z₆ form and MRW, in the product group, binds 3 at its minimal stable monopole (`python3 scripts/mover_count.py` prints both), while both boundary measures favour the observed hypercharge.

## Three generations: partial locking

The theorem needs the locking to both centres. A primitive X is locked to the SU(2) centre alone (Z₂) when it is odd on Q and L and even on u^c, d^c, e^c, and to the SU(3) centre alone (Z₃) when, up to sign, it is 1 mod 3 on Q, 2 mod 3 on u^c and d^c, and 0 mod 3 on L and e^c. For such classes the faithful group is SU(3) × SU(2) × U(1) / Γ and the minimal monopoles carry X flux 1/2 or 1/3. Sources: `python3 scripts/locking_partial.py --quotient Z3 --height 6` and `--quotient Z2 --height 7`, producing `results/locking_partial_<Γ>_h<height>.tsv`.

| Γ | classes | cheapest marginally gapped core | example |
|---|---|---|---|
| Z₃ | 103 | Δ = 2, g² = 4, beats 6Y | Q = (−2, 1, 1), u^c = (−1, −1, 2), d^c = (−1, −1, 2), leptons neutral; N = 8 |
| Z₂ | 1722 | Δ = 2, g² = 8, ties 6Y | Q = (−1, 1, 1), u^c = (−2, 0, 0), d^c = (−2, 0, 2), L = (−1, −1, −1), e^c = (2, 2, 2); N = 12 |

Generations are listed in the order of the vector. Locking to Z₃ alone admits a quark-only assignment with a cheaper core. Locking to Z₂ alone admits one that ties, and up to charges of 7 it is the only Z₂ class reaching g² ≤ 8 at Δ ≤ 2; every other sector either has g² > 8 by `marginal_g2_lower_bound` or no boundary with Δ ≤ 2. Only with both centres is 6Y unique.

## Three generations: plain charge minimality

Among the Z₆-locked classes, 6Y is also the unique minimum of plain sizes of the charges, for all W. Locking fixes every charge mod 6 (x_Q ≡ 1, x_u ≡ x_d ≡ 2, x_L ≡ 3, x_e ≡ 0, up to the sign of X), so each charge has a smallest possible size. A class with size at most 6Y's then has every charge inside a finite box, and the box is enumerated completely (derivation in the script's docstring). Source: `python3 scripts/charge_minimality.py`, producing `results/charge_minimality.tsv`; it runs in about a second.

| size | value at 6Y | box \|x\| ≤ (Q, u^c, d^c, L, e^c) | classes with size ≤ 6Y's |
|---|---|---|---|
| Σ\|x\| | 48 | (25, 26, 26, 27, 24) | 6Y only |
| Σ d\|x\| | 108 | (7, 14, 14, 21, 36) | 6Y only |
| Σ d x² | 360 | (6, 8, 8, 10, 14) | 6Y only |
| max\|x\| | 6 | (6, 6, 6, 6, 6) | 6Y only |

Here d is the dimension of the multiplet (6, 3, 3, 2, 1). The monopole criterion reaches the same assignment: at Δ ≤ 2 the bound g² ≥ 2^⌈(N−z)/4⌉ makes g a size of the charges, N − z, and the boundary structure decides only among the classes with N − z = 12.

## Three generations: stability of 6Y's core boundary

The g-theorem orders boundary RG flows within one bulk theory: g decreases along them. It does not compare different theories, and it does not say which of several stable boundaries a theory ends on. 6Y's minimal monopole admits boundaries with g² = 6 as well as the Δ = 2 boundary with g² = 8, so the second could flow to the first only through a relevant boundary operator that preserves the charges.

The boundary operators of a boundary R are the vertex operators exp(iμ·φ) with μ in the dual lattice Λ[R]*, of dimension h = |μ|²/2, and the U(1) currents at h = 1; μ carries charge Q_a·μ. Up to permutations of identical in-movers, 6Y has exactly one boundary with Δ ≤ 2 and g² = 8 in each minimal sector. Source: `python3 scripts/boundary_stability.py`, in both minimal sectors.

| h | vertex operators | neutral under all preserved charges |
|---|---|---|
| 1/2 (relevant) | 72 | 0 |
| 1 (marginal) | 1800 | 72: 24 in-mover currents, 24 out-mover currents, 24 that exist only on the boundary |

So the g² = 8 boundary has no relevant symmetric boundary operator, and no symmetric boundary flow leaves it. The relevant operators are the single movers and the half-integral operators of each four-mover block, all charged.

Each family of neutral marginal operators is closed under reflections and is the root system of SU(3)⁴: the generation SU(3) of each of the four mover species, once for the in-movers, once for the out-movers and once for the fields that exist only on the boundary. Within a family the inner products are integers, so its fields are mutually local; between families some are ±1/2.

Every neutral marginal direction is tangent to a conformal family. An in-mover current μ has Rμ non-integral, and an out-mover current has μ non-integral, so the core breaks the continuous generation symmetries; their action G on boundary conditions keeps g fixed, and deforming by a bulk current is that action infinitesimally (Callan–Klebanov–Ludwig–Maldacena). The boundary-only family has an integral Gram matrix with diagonal 2, so it is mutually local, and deforming by it is exactly marginal (Recknagel–Schomerus), giving a family M of boundaries with constant g. The tangent directions of G·M at the core are 24 + 24 + 24 vertex operators and the 8 neutral Cartan currents: all of the neutral marginal operators. The g² = 6 boundaries are stable too (`python3 scripts/stability_g6.py`, output in `results/stability_g6.txt`): with Λ* = Zᴺ + RᵀZᴺ for a general rational R, 6Y's four g² = 6 boundaries and F₃'s one have relevant vertex operators at h = 1/6, 1/2, 2/3 and 5/6, none of them neutral, in both minimal sectors. Stability therefore answers the g-theorem objection but does not discriminate.

So every neutral marginal direction is tangent to a curve of conformal boundaries with the same g. An all-orders statement for mixtures of mutually non-local fields would need conformal perturbation theory for them, which is not attempted.

## Three generations: generations and flavour at 6Y's core

Source: `python3 scripts/generation_structure.py`, in both minimal sectors (a few minutes).

1. One generation of 6Y at the same flux has 4 in- and 4 out-movers, and the smallest g² over all its boundaries is 2, exactly. A boundary that splits into one-generation blocks therefore has g² ≥ 2³ = 8, so every boundary with g² < 8 mixes generations.
2. The Δ ≤ 2, g² = 8 boundary splits into three blocks of 4 in- and 4 out-movers, each carrying exactly one generation's charges, each of volume 2.
3. Up to permutations of identical in-movers there are 4 boundaries with g² = 6, and each is a single block joining all 12 in-movers and all 12 out-movers.
4. With no Yukawas, multiplets with the same gauge representation and the same X rotate into each other. For 6Y this gives U(3)⁵; for 6Y + 6(L₃ + e₃ − L₁ − e₁) it gives U(3)³ × U(1)⁶, since its lepton charges differ between generations.

## Three generations: larger magnetic charge

`python3 scripts/unstable_sectors.py --mx k` repeats the sector scan for every allowed sector with X flux k/6, stable or not, producing `results/sectors_mx<k>_w<wmax>_b<box>.tsv`. These are the monopoles of larger charge that completeness puts in the spectrum. With `--wmax 2 --box 2`, over the 258 classes with |W| ≤ 2:

| X flux | Weyl classes of fluxes | smallest N − z (lowest fluxes) | smallest bound on g² at Δ ≤ 2 |
|---|---|---|---|
| 1/6, unstable | 19 | 18, 20, 23, 24, 27, … | 32 |
| 2/6 | 30 | 18, 24, 24, 24, 27, … | 32 |
| 3/6 | 26 | 27, 30, 36, 36, 36, … | 128 |

Against N − z = 12 at the minimal sectors, no larger sector gives any class a boundary with Δ ≤ 2 and g² ≤ 8.

The same holds for every W. Source: `python3 scripts/sector_bound.py` (seconds); the argument is in its docstring. Quark movers are never paired, since the negatives of the quark residues mod 6 belong to no species, and the SU(3)²X anomaly makes their in- and out-movers equal in number, so N − z is at least half the number of quark movers. At X flux k/6 this is at least 9k/2, which settles every k ≥ 3. For k = 1, 2 the bound grows linearly with the non-abelian flux, which confines the remaining cases to |m_L| ≤ 1, |m_c| ≤ 2, |m_8| ≤ 1, and each generation's quark charges are minimised over their residue classes.

| X flux | non-minimal allowed fluxes in the box | smallest bound on N − z |
|---|---|---|
| 1/6 | 30 | 27/2, from the quarks alone |
| 2/6 | 54 | 18: quarks give 9, or 12 with the SU(3)²X condition; at the three fluxes where that is the minimum, m_L = 0 and the leptons add k\|Σx_Q\| ≥ 6 |
| k/6, k ≥ 3 | all | 9k/2 ≥ 27/2 |

So every non-minimal sector with X flux k/6 ≠ 0 has N − z ≥ 13, and every boundary with Δ ≤ 2 there has g² ≥ 16. Sectors with X flux 0 are topologically trivial (the class of a sector in π₁ = Z is 6m_X), so completeness does not require them, and they must be excluded rather than bounded: among the 1305 allowed fluxes with m_X = 0 and non-abelian fluxes up to 4, only the vacuum is Brandt–Neri stable, and at the coroot m_L = 1, where every class has N = 12, 111 of the 258 classes reach Δ = 2, g² = 8. `sector_bound.py` prints both.

## Tests

`python3 -m pytest` runs both gates.

Stage 2, against the anomaly polynomial:

- the Cartan tensor T_cab and gravitational vector from the reduction equal those built from representation data, for random X (one and three generations) and four sets of preserved generators;
- A_ab(m) = Σ_c m_c T_cab and Σ q_i = m·grav at random fluxes, with in − out = Σ q_i;
- unit fluxes read off every slice of the tensor;
- symmetric boundary in every sector of a flux box ⇔ anomaly-free;
- mode counts, Z₆ quantisation, named U(1)s and the MRW dyon at unit flux.

The SU(3)³ terms cannot be tested with SM matter, which cancels them for every X.

Stage 1, against the paper:

- vector and axial: Vol = 1, G[V, A] = 2^{N/2};
- dyon: Vol = N/2 or N, G[V, D] = 1 or √2, G[A, D] = 2^{⌈N/2⌉−1}, and the N = 4 ±1 charge matrices;
- 3-4-5-0: R from charges, Vol = 5 for both completions, the full 4 × 4 G table and classes;
- Euclid-parametrised rotations and reflections: Vol = p² + q² or (p² + q²)/2, G = 2|pq′ − qp′| or √2|pq′ − qp′| for rotation pairs, G = 1 or √2 for rotation–reflection pairs;
- random rational orthogonal matrices: Vol ≥ 1, G[R, R] = 1, G symmetric, G ∈ Z ∪ √2 Z;
- MRW at unit flux: g = √3.

Requires Python ≥ 3.10 and pytest; no other dependencies.

## Licences

Code MIT. Tabulated data CC BY 4.0. The digitised spectra are digitisations
of published figures, not the original authors' data -- see spectra/PROVENANCE.md.

## AI Disclosure 

The codes are largely generated using Claude Opus 5.f
(Anthropic). The code has been reviewed, tested and verified independently. 
