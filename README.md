# Capacity-achieving inputs of peak-limited Gaussian channels: code and certificates

Code, certificates and verifiers for the paper *The Capacity-Achieving Input of Peak-Limited Gaussian Channels:
Certified Transition Maps and Second-Order Transitions* (A. Ugolini), referred to below as the paper.

**Numbering of the quadrature transitions.** The paper numbers the transitions of the quadrature channel from 1:
its R_1, ..., R_5 are R2, ..., R6 in this repository (file names, logs, records and tables). The scalar transitions
A1, ..., A6 have the same numbers in both.

The certificates are computer-assisted proofs in interval arithmetic (Arb, through `python-flint`): every
continuation driver in `certify/` continues the solution of the KKT conditions with a parametric Krawczyk test, writes the
certified boxes of every step to `<name>_steps.json` and the log with its claim to `<name>.txt`, and
publishes them only when every check passes. The first line of every log is a manifest with the SHA-256 of
the sources of the run, the versions of Python and `python-flint`, the precision and, for a run that
starts from a previous transition, the SHA-256 of the certificate it starts from. Every source fingerprinted
in a manifest is here in the version that produced the certificate, so that the hashes equal those of the files.
The MATLAB code in `matlab/` is floating point and is not part of any proof.

## How to cite

If you use this code, the certificates or the results they establish, please cite the paper:

```bibtex
@unpublished{ugolini_peak_limited_caid,
  author = {Alessandro Ugolini},
  title  = {The Capacity-Achieving Input of Peak-Limited Gaussian Channels: Certified Transition Maps
            and Second-Order Transitions},
  note   = {Submitted to IEEE Trans. Inform. Theory},
  year   = {2026}
}
```

The entry will be updated with the journal reference.

## Requirements

- Python 3.12 and `python-flint` 0.9.0 (`pip install -r requirements.txt`); the certificates were produced
  with these versions, and the replays in `verify_runs.py` compare the replayed enclosures with the saved
  ones, so another version of the library may fail the comparison without any error in the certificate.
- MATLAB (R2026b) for `matlab/`, no toolboxes.

## Contents

| File | Purpose |
|---|---|
| `certify/kkt_arb.py` | KKT function of the real channel in Arb: integrals with rigorous tail bounds |
| `certify/certio.py` | logs, manifests, prerequisites and exact (dyadic) end points of the steps |
| `certify/ternary_continuation.py` ... `seven_point_continuation.py` | real channel, from the ternary range to the seven-point range, and the transitions A1 to A6 |
| `certify/eight_point_birth.py` | real channel, the eight-point branch just above A6 |
| `certify/quadrature_single_ring.py`, `quadrature_two_point.py`, `quadrature_two_ring.py`, `quadrature_three_component.py`, `quadrature_three_ring.py` | quadrature channel, from the single ring to the input {three rings}, and the transitions R2 to R6 |
| `certify/quadrature_four_component_birth.py` | quadrature channel, the input {origin, three rings} just above R6 |
| `certify/transition_slopes_quad.py` | quadrature channel, the transitions R7 to R35 one by one (R2 to R6 again, as a regression): the input at the transition, the KKT conditions there and the transversality derivative E' > 0 |
| `certify/normal_form_enclosures.py`, `normal_form_enclosures_quadrature.py`, `normal_form_enclosures_quadrature_R5.py`, `normal_form_enclosures_quadrature_R6.py` | enclosures of the normal-form constants at A1 to A6 and at R2 to R6 |
| `certify/*.txt`, `certify/*_steps.json[.gz]` | the certificates: logs with the claims, and the certified boxes of every step |
| `certify/capacity_gap.py`, `ring_mix_arb.py` | upper bounds on the capacity, C <= I(P) + eps, at the inputs P of the floating-point continuation |
| `certify/merge_capacity_gap.py` | one record per channel from the runs of `capacity_gap.py` |
| `certify/verify_capacity_gap.py` | independent checks of those records (see Capacity bounds) |
| `runs/gapcert_20261204/inputs_real.json`, `inputs_quad.json` | those inputs (71 amplitudes, 44 values of P/N), read by `capacity_gap.py` |
| `certify/pointwise_support_real.py`, `pointwise_support_quad.py` | support of the CAID at the inputs of the capacity bounds: exactly the computed mass points (scalar) and rings (quadrature) |
| `certify/verify_pointwise_support_real.py`, `verify_pointwise_support_quad.py` | checks of these drivers against finite differences and, for the scalar channel, of the saved records (see Pointwise support) |
| `certify/verify_runs.py` | independent checks of the saved certificates (see below) |
| `certify/verify_six_point.py`, `verify_seven_point.py` | derivatives of the six- and seven-point drivers against finite differences, at 128 bits |
| `tools/certified_transitions_table.py` | the table of certified transitions, with certified decimal prefixes only (R7 to R35 from the certificates of `transition_slopes_quad.py`) |
| `docs/tables/caid_transitions_certified.txt` | its output |
| `matlab/amp_*.m` | floating-point continuation of the real channel beyond A6 (up to A20) |
| `matlab/amp_refine_check.m` | relocates A7 to A20 with 160, 240 and 320 Gauss-Hermite nodes and a looser Newton tolerance (Section VIII of the paper) |
| `runs/float_refine_20261213/refine.txt` | its output: the change of each transition from the tabulated value |
| `matlab/ring_*.m` | floating-point continuation of the quadrature channel beyond R6, to 25.8 dB |
| `matlab/sharma_shamai_check.m` | the transition conditions of Sharma and Shamai (2010) solved with an accurate quadrature |
| `docs/tables/caid_real_table_matlab*.txt`, `quadrature_rings_matlab*.txt` | their outputs |

## What the proof rests on

The certificates are proofs only if the code that computed them is correct. The code splits into the parts below
(lines of Python, including comments and blank lines; without them in parentheses):

| Part | Files | Lines | Part of the proof |
|---|---|---|---|
| shared routines | `kkt_arb.py`, `ring_mix_arb.py`, `certio.py` | 953 (771) | yes |
| real channel | `ternary_continuation.py` ... `seven_point_continuation.py`, `eight_point_birth.py` | 4826 (4030) | yes |
| quadrature channel | `quadrature_single_ring.py` ... `quadrature_three_ring.py`, `quadrature_four_component_birth.py` | 5273 (4483) | yes |
| normal-form constants | `normal_form_enclosures*.py` | 945 (812) | yes |
| single amplitudes | `capacity_gap.py`, `merge_capacity_gap.py`, `pointwise_support_real.py`, `pointwise_support_quad.py` | 1845 (1589) | yes |
| certified transitions | `transition_slopes_quad.py` | 710 (621) | yes |
| verifiers | `verify_*.py` | 3539 (3119) | no: checks of the saved certificates |
| floating point and tables | `matlab/*.m`, `tools/certified_transitions_table.py` | | no |

The proof therefore rests on Arb (through python-flint 0.9.0), on the tail bounds of the integrals (Appendix B of the
paper), and on about 14600 lines of Python. The verifiers re-check the bookkeeping, every link between steps, the
starts and ends of the ranges, and point solutions at sampled steps, but they do not re-prove the KKT inequality on
every step. To review the code, read the shared routines first, then one driver of each channel (e.g.
`four_point_continuation.py` and `quadrature_two_ring.py`) against Appendix B, with the table in "Where each check is
in the code" below; the other drivers follow the same pattern. Every certificate records the SHA-256 of the sources
that produced it, so the files above must not be edited: a changed source no longer matches its certificates.

## Results

| Claim | Certificate |
|---|---|
| Real channel: ternary input on (A1, A2], transitions A1 and A2 | `certify/ternary_continuation.txt` |
| Four-point input on (A2, A3], transition A3 | `certify/four_point_continuation.txt` |
| Five-point input on (A3, A4], transition A4 | `certify/five_point_continuation.txt` |
| Six-point input on (A4, A5], transition A5 | `certify/six_point_continuation.txt` |
| Seven-point input on (A5, A6], transition A6 | `certify/seven_point_continuation.txt` |
| Eight-point input on (A6, A6 + 4.43e-4] | `certify/eight_point_birth.txt` |
| Quadrature channel: single ring up to R2 | `certify/quadrature_single_ring.txt` |
| Input {origin, ring} on (R2, R3], transition R3 | `certify/quadrature_two_point.txt` |
| Input {two rings} on (R3, R4], transition R4 | `certify/quadrature_two_ring.txt` |
| Input {origin, two rings} on (R4, R5], transition R5 | `certify/quadrature_three_component.txt` |
| Input {three rings} on (R5, R6], transition R6 | `certify/quadrature_three_ring.txt` |
| Input {origin, three rings} on (R6, R6 + 5.1e-3] | `certify/quadrature_four_component_birth.txt` |
| Normal-form constants at A1 to A6 | `certify/normal_form_enclosures.txt` |
| Normal-form constants at R2 to R4, and at R5 | `certify/normal_form_enclosures_quadrature.txt`, `certify/normal_form_enclosures_quadrature_R5.txt` |
| Normal-form constants at R6 | `certify/normal_form_enclosures_quadrature_R6.txt` |
| Floating-point transitions A7 to A20 | `docs/tables/caid_real_table_matlab_transitions.txt`; their sensitivity to the quadrature order and the Newton tolerance in `runs/float_refine_20261213/refine.txt` |
| Capacity within 1e-12 nats of I(P) at 71 amplitudes from 0.5 to 17.99 | `certify/capacity_gap_real.txt` |
| Capacity within 1e-12 nats of I(P) at 44 values of P/N from 4 to 25.5 dB | `certify/capacity_gap_quad.txt` |
| Support of the CAID (number and enclosures of the mass points) at the 71 amplitudes of the capacity bounds | `certify/pointwise_support_real.txt` |
| Support of the CAID (number and enclosures of the support radii) at the 44 values of P/N of the capacity bounds | `certify/pointwise_support_quad.txt` |
| Floating-point ring transitions beyond R6 | `docs/tables/quadrature_rings_matlab_transitions.txt` |
| Quadrature transitions R7 to R35, one by one: the input at each transition, the KKT conditions there and E' > 0 (also R2 to R6, against the normal-form certificates) | `certify/transition_slopes_quad_<tag>_202612151440.txt`, with `<tag>` = `small` (R2 to R10), `mid1` (R11 to R14), `mid2` (R15, R16), `mid3` (R17, R18), `mid4` (R19, R21), and `R20`, `R22`, ..., `R35` |

The certified values, truncated to their certified decimal digits, are collected in
`docs/tables/caid_transitions_certified.txt`. The last line of every log is a record with status
`complete`, the run identifier (the same as in the step file) and the enclosures of the transition.

## Checking the certificates

From the root of the repository:

```sh
python certify/verify_runs.py all      # ternary to six-point, and (R2, R3]: about 5 minutes
python certify/verify_runs.py seven    # seven-point range, with a replay of A6: about 2 minutes
python certify/verify_runs.py qring    # (R3, R4], with a replay of R4: about 30 minutes
python certify/verify_runs.py qthree   # (R4, R5], with a replay of R5: about 30 minutes
python certify/verify_runs.py qthreering   # (R5, R6], with a replay of R6: about 3 hours
python certify/verify_runs.py eight    # eight-point branch above A6: about 2 minutes
python certify/verify_runs.py qfour    # {origin, three rings} above R6: about 30 minutes
python certify/verify_runs.py tslopes  # certified transitions R2 to R35, with a replay of R2 and R3: under a minute
python certify/verify_runs.py segments # feasibility of the parameter segments of the scalar steps: a few seconds
python tools/certified_transitions_table.py
```

For every certificate, `verify_runs.py` checks the provenance (status, the SHA-256 of every source against
the manifest, the run identifier), the format of the steps, that consecutive steps share their exact end
points and cover the claimed range, the start from the previous transition (whose certificate must be
unchanged), the link of the last steps to the Krawczyk box of the transition, and point solutions at sampled
parameters, which must lie in the saved boxes (for the two branches above A6 and R6: the start from the
transition, the shared end points and the end value; there is no transition to replay). For the seven-point range and for the quadrature
transitions R4, R5 and R6, it also replays the proof of the transition and compares it with the saved one.
For the certified transitions (`tslopes`), it checks every certificate `transition_slopes_quad_*` (status, sources,
run identifier, the transition table and the normal-form certificates it compares with), that every transition of
the table is proved exactly once, with E' > 0, a contraction factor below 1 in the linear solve and negative KKT
bounds on every cell, and it replays R2 and R3, which must overlap the saved enclosures.
The mode `segments` checks, at every step of the scalar ranges from four to eight points, that the recorded center
of the Krawczyk box with the claimed parameter ball is a feasible input (masses >= 0, points in [-A, A]), at the two
exact ends of the ball: the bounds of `kkt_arb.py` hold at feasible inputs, and the mean value segments of the
parametric Krawczyk test start from that center (Section IV-B of the paper).
These checks can expose errors in the bookkeeping or in the saved files; they do not replace a review of the
code. Every line reports `[ok]` or `[FAIL]`, and the last line the number of failed checks.

### Where each check is in the code

Appendix B of the paper lists the quantities enclosed and the inequalities checked in every step. The table maps them to
the code (line numbers of this release; the drivers are `certify/<n>_continuation.py`, with `<n>` = `ternary`,
`four_point`, `five_point`, `six_point`, `seven_point`).

| Appendix B of the paper | Code |
|---|---|
| Integration window `L`, indeterminate integrals replaced by the whole real line | `kkt_arb.py`: `L_default` (41), `integrate` (25) |
| Tail of `i(x)` | `kkt_arb.py`: `GaussMix._tail_i` (102), used in `GaussMix.i` (136) |
| Tails of `g'`, `g''`, `g'''`, `g''''` | `kkt_arb.py`: `GaussMix.dg` (148), `d2g` (165), `d3g` (348), `d4g` (355), `d5g` (362) |
| Derivatives in the positions and masses, bound `K0 + K1(\|t\| + 2A)`, `M_j` | `kkt_arb.py`: `_ratio_bounds` (221), `_dir_consts` (246), `di_dir` (253), `dg_dir` (300), `d2g_dir` (322) |
| (i) Krawczyk containment, positive masses, ordered points | `branch_box` (four 408, five 260, six 390, seven 252) and `_admissible` (five 249, six 383, seven 244); in the ternary range, with one unknown, `step` (115) proves existence and uniqueness by the signs at the ends of the box and `F_p < 0` on it |
| (ii) root at the right end in this box and in the next one | `step` ("end-point root not inside the solution box"), then `identity_checks` (four 665, five 530, six 682, seven 530); the ternary range is parametrized by `A` and needs no link |
| (iii) `g'(A) > 0` and `delta_A = 0.9 g'(A)/M2` | `step` ("g'(A) not > 0"), with `kkt_arb.M2_bound` (398) |
| (iv) `g'' < 0` around the interior support points | `step`, with `scan_pieces` (four 461, imported by the others) on mean-value forms of `g''` |
| (v) near the origin: the bound on `g''` of Section IV-C of the paper, or the Hermite argument | `step` ("no delta near 0" for the bound; the Hermite branch through `GaussMix.mv_x(4, ...)`) |
| (vi) branch-and-bound in `tau = x/A` | `bnb` (four 485, five 316, six 454, seven 308); ternary inside `step` |
| Conditional steps | `step` with the argument `g0_root` or `h_root` (the derivative of the transition function on the box must be positive) |
| Transitions: one-dimensional Krawczyk test, end signs, `g''(0) < 0` or `g''''(0) < 0`, 128-bit enclosure inside the 80-bit one | `A1_enclosure` (ternary 241), `A2_krawczyk` (ternary 296), `A3_krawczyk` (four 647), `A4_krawczyk` (five 496), `A5_krawczyk` (six 649), `A6_krawczyk` (seven 515), and the `require(...)` calls in `main` that follow them |
| Coverage of the range by the chunks | `main` ("gap between chunks", "phase 1 does not cover ...") |

Every failed check raises `StepFail` (the step is halved and retried) or fails a `require(...)` (the run stops
without writing a certificate). The quadrature drivers follow the same pattern, with the radial integrals and
their tails in `quadrature_two_point.py` (`_integrate`, `_tail`). Two checks of the quadrature channel differ from
the scalar ones:

| Paper (Section IV of the paper, Appendix B) | Code |
|---|---|
| First branch, {origin, ring} on (R_1, R_2] of the paper: the mass at the origin is enclosed by a monotone bracket (`F_p < 0`, `F < 0` at the upper end; at the lower end `p = 0` on the first ball, where `F(R, 0) > 0` for `R` above the transition), and the claim of the first ball is only for `R` above the transition | `quadrature_two_point.py`: `step` (360), the bracket signs (393), the recorded claim (369-371) |
| Near the origin, when it is a support point: with `h` an upper bound of `psi(0) = g''(0)` and `M` an upper bound of `psi'(r)/r` on `[0, delta]`, either `h + max(M, 0) delta^2/2 < 0`, or `h <= 0` and `M < 0` (also when `psi(0) = 0` at an opening); on the last steps before an opening, `h <= 0` comes from the certified root of `H` (`h_root`) | `quadrature_three_component.py`: `step` (606); `quadrature_four_component_birth.py`: `step` (487); in `quadrature_two_point.py`, a direct enclosure of `psi` on pieces of `[0, delta]`, followed by `psi'(r)/r < 0` from `h <= 0` (`step`, 425) |

The certified transitions of `transition_slopes_quad.py` (the last paragraph of Appendix B of the paper):

| Appendix B of the paper | Code (`certify/transition_slopes_quad.py`) |
|---|---|
| Unknowns (z, R) and equations F = 0, E = 0 | `TLayout` (115), the rows in `TLayout.points` and `TLayout.assemble` |
| Jacobian enclosure: finite differences plus second-derivative bounds | `bounds_A_T` (189), `bounds_B2_T` (206), with `pointwise_support_quad.jac_box` |
| (i) point Krawczyk test, positive masses, ordered radii | `solve` (286), `krawczyk` (339), `TLayout.admissible` |
| (ii) KKT checks with the margins delta_j | `transfer` (410), `sign_checks` (423): near R (445), around the inner rings, and the cells by `pointwise_support_quad.bridge_cells` (490) |
| (iii) near the origin: g'' + delta_2 < 0 (appearance) or g'''' + delta_4 < 0 (opening) | `sign_checks` (452), with `pointwise_support_quad.concavity` and `concavity4` (400) |
| (iv) E' > 0 by a verified solve of F_z x = -F_R | `verified_solve` (504), `slope` (527), `certify_transition` (547) |
| R2 to R6 against the normal-form certificates | `load_regression` (586), `check_regression` (619) |

## Reproducing the certificates

The drivers run from the root of the repository and write `<name>.partial.txt` while they run; they
overwrite the published certificate only at the end, when every check has passed. The options below are
those of the published runs (recorded in the manifests: number of processes and of chunks).

```sh
python certify/ternary_continuation.py                 # a few minutes
python certify/four_point_continuation.py              # about 1.5 hours
python -c "import sys; sys.path.insert(0, 'certify'); import five_point_continuation as F, certio; \
           certio.exit_status(F.main(workers=48, n_p=48, n_A=46))"
python certify/six_point_continuation.py --workers 48 --chunks 94
python certify/seven_point_continuation.py --workers 48 --chunks 96
python certify/quadrature_single_ring.py               # a few seconds
python certify/quadrature_two_point.py                 # about 3.5 hours
python certify/quadrature_two_ring.py --workers 48 --chunks 72 --uchunks 1
python certify/quadrature_three_component.py --workers 96 --chunks 96
python certify/quadrature_three_ring.py --workers 96 --chunks 96
python certify/eight_point_birth.py --workers 8 --chunks 8
python certify/quadrature_four_component_birth.py --workers 24 --chunks 24
python certify/normal_form_enclosures.py
python certify/normal_form_enclosures_quadrature.py
python certify/normal_form_enclosures_quadrature_R5.py
python certify/normal_form_enclosures_quadrature_R6.py
```

Each run starts from the certificate of the previous transition and checks its SHA-256, so the runs must be
made in this order. The number of steps and the time of each run are in the last lines of its log. The
seven-point, three-component and three-ring runs took about 17, 14 and 94 hours on 48, 96 and 96 processes; the
eight-point branch about 4 hours on 8, the four-component branch about 7 hours on 12.

The certified transitions (`--only` selects the transitions, `--prec` the precisions tried in turn; the logs record
the options): R2 to R10 at 128 then 192 bits on 8 processes, R11 to R21 at 192 bits on 16, R22 to R35 at 192 then
256 bits on 32, one run per certificate, e.g.

```sh
python certify/transition_slopes_quad.py --only R2,R3,R4,R5,R6,R7,R8,R9,R10 --prec 128,192 --workers 8 --tag _small
python certify/transition_slopes_quad.py --only R35 --prec 192,256 --workers 32 --tag _R35
```

From about 2 minutes (R7) to 2.4 hours (R35) per transition; no transition needed 256 bits.

## Certified transitions R7 to R35

`transition_slopes_quad.py` certifies, one at a time, the transitions found by the floating-point continuation
of the quadrature channel (`docs/tables/quadrature_rings_matlab_transitions.txt`, which gives the starting points).
For each, it adds the radius R and the transition equation E = 0 (G_0 = 0 at an appearance, H = 0 at an opening) to
the stationarity system of the branch before the transition, encloses a root by a point Krawczyk test, proves the
KKT conditions of the input at the root, with R in a ball, and encloses the derivative E' of the transition function
along the branch. So each R_k is a transition of the capacity-achieving input, with the support listed in
`docs/tables/caid_transitions_certified.txt`, and E' > 0 there: the transition is forward transversal, and the normal
form of Theorem 3 of the paper holds. The certificates do not exclude another transition between two listed ones,
and they say nothing beyond R35. At R2 to R6 the run also compares E' with the normal-form certificates
(`normal_form_enclosures_quadrature*.txt`) and stops if they disagree. In the paper, R7 to R35 are R^_6 to R^_34
(Table VII).

## The three-ring range (R5, R6]

On (R5, R6] the input is three rings {c: p, a: q, R: w = 1 - p - q} with uniform phases. The branch is born at R5,
where the mass at the origin of the input {origin, two rings} opens into a ring of small radius c, and
`quadrature_three_ring.py` continues it in three phases: in u = c^2 from R5 to c = 0.1, in c up to c = 1.1, then
in R up to R6. Every step proves, for every parameter of its ball, a unique solution of the four stationarity
equations in a box (parametric Krawczyk test) and the KKT inequality g < 0 off the support on [0, R]; consecutive
steps share their exact end points, and the phases are linked at R5, at the switch from u to c and at the switch
from c to R. At R6 a mass appears at the origin: R6 is the root of G0(R) = g(0) along the branch, enclosed by a
Krawczyk test in R, with G0 < 0 before, G0 > 0 after and g''(0) < 0. The R-steps that reach the enclosure of R6
claim g(0) <= 0 only up to the root of G0 (conditional steps; one in the published run). The run
made 1720 steps; the last line of its log gives R6, q, a, p and c at R6.

`normal_form_enclosures_quadrature_R6.py` encloses at 128 bits, on the input balls of the certificate, the
constants of the appearance of the mass at the origin: G0'(R6) > 0, sigma0, the slope m0' of the new mass, the jump
of C'', C'(R6) and g''(0) < 0. It checks that the Hessian in (q, a, p, c, m0) has negative pivots, that
0 < sigma0 <= Gamma_00, and that the derivative of (q, a, p, c) along the branch and G0' agree when assembled in two
independent ways (from the Hessian, and from the driver's Jacobian with the direct integrals along the branch). The
script reads the final record of `quadrature_three_ring.txt` and refuses any other run; its constants are in the
last line of `normal_form_enclosures_quadrature_R6.txt`.

## The branches above A6 and R6

`eight_point_birth.py` continues the eight-point input {+-A, +-a, +-b, +-c} born at A6, where the mass at the origin
of the seven-point input splits into the pair +-c. Since c^2 grows linearly in A - A6, the branch is continued in
u = c^2, from u = 0 (the seven-point input at A6, whose certificate is checked) to u = 1e-3, in 1264 steps; near the
origin, the steps use the Hermite argument (g'''' < 0 on [0, d] with d >= c). The last line of the log gives A at
u = 1e-3, 6.97940248175666 +- 8e-15, i.e., at least 4.43e-4 above A6.

`quadrature_four_component_birth.py` continues the input {origin: p0, ring c: p, ring a: q, ring R} born at R6, where
a mass appears at the origin of the three-ring input, in p0 from 0 (the three-ring input at R6, whose certificate is
checked) to 3e-4, in 24 steps of 1.25e-5. The last line of the log gives R at the end, 6.71673045969790 +- 4e-15,
i.e., at least 5.1e-3 above R6.

Every step of both drivers proves, for every parameter of its ball, a unique solution of the stationarity equations
in a box and the KKT inequality g < 0 off the support, as in the ranges below the transitions; no step is
conditional.

## Capacity bounds

For any input P with peak R (amplitude A in the real channel), C <= I(P) + max g, where g(x) = i(x; P) - I(P) is
the KKT function on [0, R]. `capacity_gap.py` takes the inputs of the floating-point continuation as exact binary64
numbers, encloses I(P) and bounds max g on cells with exact dyadic end points: on each cell, g is enclosed by its
Taylor polynomial of degree 9 at a node, with the remainder bounded through the posterior variance, and the cells
are halved until the bound is below 1e-12 nats. For every input, the records `capacity_gap_real.txt` and
`capacity_gap_quad.txt` give C in bits with outward-rounded end points, the bound eps in nats, the number of nodes
and of rounds; `_steps.json` adds the exact end points of the enclosure of I(P), the cells and the input itself.
The first line of each record gives the SHA-256 of the inputs file and of the sources of the runs.
`verify_runs.py` does not check these records; `verify_capacity_gap.py` does (below). To reproduce them
(about 5 minutes on 8 processes, and about 1 hour on 12):

```sh
python certify/capacity_gap.py real --workers 8 --tag full
python certify/merge_capacity_gap.py real capacity_gap_real_full_steps.json
python certify/capacity_gap.py quad --workers 3 --tag p0 --only 0,4,8,12,16,20,24,28,32,36,40 &
python certify/capacity_gap.py quad --workers 3 --tag p1 --only 1,5,9,13,17,21,25,29,33,37,41 &
python certify/capacity_gap.py quad --workers 3 --tag p2 --only 2,6,10,14,18,22,26,30,34,38,42 &
python certify/capacity_gap.py quad --workers 3 --tag p3 --only 3,7,11,15,19,23,27,31,35,39,43 &
wait
python certify/merge_capacity_gap.py quad capacity_gap_quad_p0_steps.json capacity_gap_quad_p1_steps.json \
       capacity_gap_quad_p2_steps.json capacity_gap_quad_p3_steps.json
```

`merge_capacity_gap.py` checks that the runs used the same inputs, sources and parameters, that every input is
proved exactly once, and the outward rounding of the end points, and writes `capacity_gap_<channel>.txt` and
`_steps.json` (the run records it reads are not part of this repository).

To check the two records without rerunning them (about 4 minutes on 8 processes):

```sh
python certify/verify_capacity_gap.py all --workers 8
```

Before importing anything, `verify_capacity_gap.py` checks that the sources equal the fingerprints of the
records, and it imports them from the checked bytes only. It then checks the provenance and the claims of every
record (the inputs file, every input proved once and admissible, the run and the tolerance of every bound, the
outward end points of C), recomputes I(P) at 128 bits, looks for a contradiction of g(x) <= eps at the support
points, the origin, the midpoints and random points of every input, and reruns the first input of each channel.
These checks are diagnostics: passing them does not prove the code correct.

## Pointwise support

At every input of the capacity bounds, `pointwise_support_real.py` (scalar) and `pointwise_support_quad.py` (quadrature) prove
that the capacity-achieving input has exactly the support of the computed input. A point Krawczyk test encloses a
root of the stationarity system near the computed input, at the exact amplitude A or peak radius R of the record,
and the sign checks prove g < 0 on [0, A] or [0, R] outside the support points of the input at this root
(concavity around the support points and the origin, g' > 0 near the peak, Taylor bounds on the cells in between);
by the KKT conditions and the uniqueness of the capacity-achieving input, it is that input. The scalar driver starts
from the inputs in `capacity_gap_real_steps.json`, the quadrature one from `runs/gapcert_20261204/inputs_quad.json`.
In the quadrature driver, the system is
evaluated at exact points, and the Jacobian and the sign checks are carried to the root by bounds of the derivatives
of the information density in the radii and masses (see the docstring of the driver). Nothing is claimed between
the records. To reproduce the records (about 8 minutes and 2.6 hours on 8 processes):

```sh
python certify/pointwise_support_real.py --workers 8
python certify/pointwise_support_quad.py --workers 8
```

The drivers try 80 then 128 bits (scalar) and 128 then 192 bits (quadrature); all the records are proved at the
first precision, except records 67 and 70 of the scalar channel (128 bits). To check them (about 17 and 10 minutes):

```sh
python certify/verify_pointwise_support_real.py
python certify/verify_pointwise_support_quad.py --workers 8
```

`verify_pointwise_support_real.py` checks the equations and the Jacobian of the generic layout against finite
differences and against the five- and seven-point drivers, solves every record again above its precision and checks
that the root lies in the stored box, and checks that the records inside the certified ranges lie in the boxes of the
range steps. `verify_pointwise_support_quad.py` checks the derivative bounds of the quadrature driver against finite
differences and quadrature, without reading the records. These checks are diagnostics: passing them does not prove
the code correct.

## Floating-point continuation (MATLAB)

From `matlab/`:

```matlab
[T, tr] = amp_transitions(0.5, 18, 0.01);     % real channel, A from 0.5 to 18 (about 5 minutes)
[T, tr] = ring_transitions(2, 27.6, 0.01);    % quadrature channel, R from 2 to 27.6 (25.8 dB; several hours)
```

Both march the KKT system with a fixed number of mass points (or rings) between transitions, locate each
transition and continue with the new structure. The tables in `docs/tables/` were written by these runs; the
quadrature march stops after R35 = 27.676 (25.83 dB), where the KKT conditions of the next input can no longer be
decided in double precision.

## License

The code is released under the MIT License (`LICENSE`). The certificates, inputs and tables (`certify/*.txt`,
`certify/*_steps.json*`, `runs/`, `docs/tables/`) are released under CC BY 4.0 (`LICENSE-data`).
