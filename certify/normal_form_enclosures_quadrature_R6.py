"""Rigorous enclosures (Arb) of the constants of docs/proofs/normal_forms.tex (Section 7) at the certified
transition R6 of the quadrature channel, where a mass appears at the origin of the three-ring input {ring c: p,
ring a: q, ring R: w = 1 - p - q}. DRAFT FOR REVIEW: not run. A separate file, so that the scripts of R2-R4 and R5,
recorded sources of their runs, stay unchanged; it uses the reviewed and certified Mix3R of quadrature_three_ring.py
and the tail moments of quadrature_two_point.py.

As at R4 (appearance), with the old unknowns O = (q, a, p, c) and the new direction m0 (the mass at the origin,
taken from the outer ring):
  d_q Phi = i(a) - i(R),  d_a Phi = q i'(a) = q a psi(a),  d_p Phi = i(c) - i(R),  d_c Phi = p i'(c) = p c psi(c),
  d_m0 Phi = i(0) - i(R) = G0,
at fixed R (w = 1 - p - q - m0). With Mix3R's partial derivatives di_(k, r), psi_(k, r) at fixed r (k in R, q, a,
p, c; S_q = E_a - E_R, S_p = E_c - E_R) and i'(a) = i'(c) = 0 (psi(a) = psi(c) = 0):
  H_qq = di_q(a) - di_q(R),
  H_qa = di_a(a) - di_a(R)   (symmetric to q a psi_q(a), checked),
  H_qp = di_p(a) - di_p(R)   (symmetric to di_q(c) - di_q(R), checked),
  H_qc = di_c(a) - di_c(R)   (symmetric to p c psi_q(c), checked),
  H_aa = q (g''(a) + a psi_a(a)),  g''(a) = a^2 psi'(a)/a,
  H_ap = q a psi_p(a)        (symmetric to di_a(c) - di_a(R), checked),
  H_ac = q a psi_c(a)        (symmetric to p c psi_a(c), checked),
  H_pp = di_p(c) - di_p(R),
  H_pc = di_c(c) - di_c(R)   (symmetric to p c psi_p(c), checked),
  H_cc = p (g''(c) + c psi_c(c)),  g''(c) = c^2 psi'(c)/c,
  H_0x = di_x(0) - di_x(R) for x = q, a, p, c,   H_00 = -Gamma_00 = -int (e_0 - e_R)^2 / f dA,
  b_q = di_R(a) - di_R(R) - g'(R),  b_a = q a psi_R(a),  b_p = di_R(c) - di_R(R) - g'(R),  b_c = p c psi_R(c),
  b_0 = di_R(0) - di_R(R) - g'(R),  g'(R) = di_r(R).
Then S = H_00 - H_0O H_OO^{-1} H_O0, G0'(R6) = b_0 - H_0O H_OO^{-1} b_O (= b_0 + H_0O x with x = -H_OO^{-1} b_O,
the derivative of (q, a, p, c) along the branch), sigma0 = -S, m0' = G0'/sigma0, jump of C'' = G0'^2/sigma0,
C'(R6) = w g'(R). The Hessian in (q, a, p, c, m0) must have negative pivots, and sigma0 <= Gamma_00 (the term
H_0O H_OO^{-1} H_O0 is <= 0).

Checks of the branch direction and of G0' (review of 6b63e46, F1). The derivative of (q, a, p, c) along the
branch is computed also from the driver's Jacobian of the stationarity equations F = (E1, E2, E3, E4),
  x_J = -F_O^{-1} F_R   (quadrature_three_ring.J_mat and Epar_vec in mode R, enclosing solve solve_lin),
an assembly independent of H_OO and b_O above (the rows of F are those of the gradient divided by q a and p c at
psi(a) = psi(c) = 0, and its columns carry the motion of the evaluation points as in the driver). Then
  1. x_J must overlap x = -H_OO^{-1} b_O componentwise;
  2. G0' = along_direct(0, dv) - (g'(R) + along_direct(R, dv)), dv = (1, x_J), the derivative of G0 in the
     direction x_J from the direct integrals of Mix3R.along_direct (the route of the driver's G0_point and
     R6_krawczyk), must overlap the Schur form b_0 + H_0O x.
For any direction x, along_direct gives b_0 + H_0O x: with the Hessian's own x the second check would not test
b_O (a wrong b_O changes both sides alike); with x_J it does, and the first check tests x itself. Both checks
share Mix3R's kernels and integrals: they test the assembly, not the kernels. Floating point
(runs/ring_march_20261201 and the review's model): G0' ~ 0.0287.

Gamma_00: with f = e_0 M, M = p E_c + q E_a + w E_R, E_x = e^{-x^2/2} I0(x rho), e_0 - e_R = e_0 (1 - E_R):
  Gamma_00 = int_0^inf rho e^{-rho^2/2} (1 - E_R)^2 / M d rho,
on [0, U], U = R_hi + 16, plus the tail as in gamma_00_two_ring (normal_form_enclosures_quadrature.py): for
rho >= U, E_R >= 1 (checked at U on the whole input ball; E_R increases in rho), so that (1 - E_R)^2 <= 4 E_R^2,
M >= w E_R (p, q >= 0) and E_R <= e^{R rho - R^2/2}: the integrand is at most 4 rho e^{-(rho - R_hi)^2/2} / w_lo,
whose tail is 4/w_lo [M1(U - R_hi) + R_hi M0(U - R_hi)].

Integrals at 128 bits with the relative tolerance of a point evaluation (2^-108), on the input balls of the
certificate (Mix3R's mean-value form; Gamma_00 and along_direct are direct integrals with ball parameters), which contain the exact transition input, where the stationarity equations
E1..E4 and G0 = 0 hold (consistency checks: their enclosures on the balls must contain 0).

Input: R6, q_R6, a_R6, p_R6, c_R6 from the final record of quadrature_three_ring.txt (certio.check_prerequisite:
a complete run of the full certificate; the quick run is the producer quadrature_three_ring_quick and is refused).

Run (after review, and after the (R5, R6] certificate is complete and verified):
    .venv/bin/python certify/normal_form_enclosures_quadrature_R6.py
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import arb, acb, ctx  # noqa: E402
from certio import read_prerequisite, check_prerequisite, prerequisite_meta, RunLog, CertError, require  # noqa: E402
from quadrature_two_point import _M  # noqa: E402
from quadrature_three_ring import Mix3R, J_mat, Epar_vec  # noqa: E402
from five_point_continuation import solve_lin  # noqa: E402

PREC = 128
OLD = ("q", "a", "p", "c")


def gamma_00_three_ring(R, q, a, p, c):
    """int_0^inf rho e^{-rho^2/2} (1 - E_R)^2 / M d rho, M = p E_c + q E_a + w E_R, with the tail of the docstring."""
    from kkt_arb import integrate
    R, q, a, p, c = arb(R), arb(q), arb(a), arb(p), arb(c)
    w = 1 - p - q
    w_lo = arb(w.lower())
    require(all(x.is_finite() for x in (R, q, a, p, c)) and arb(c.lower()) >= 0 and c < a and a < R
            and arb(q.lower()) >= 0 and arb(p.lower()) >= 0 and w_lo > 0,
            "Gamma_00: physical input (0 <= c < a < R, p, q >= 0, w > 0)")
    Rc, qc, ac, pc, cc = acb(R), acb(q), acb(a), acb(p), acb(c)
    wc = 1 - pc - qc
    Rhi = arb(R.upper())
    U = arb((Rhi + 16).upper())

    def E(x, rho):
        return (rho * x - x * x / 2).exp() * (x * rho).bessel_i(0, scaled=True)

    def f(rho, analytic):
        ER = E(Rc, rho)
        return rho * (-rho * rho / 2).exp() * (1 - ER) ** 2 / (pc * E(cc, rho) + qc * E(ac, rho) + wc * ER)
    ER_U = E(acb(R), acb(U)).real                 # on the whole R ball
    require(ER_U >= 1, "E_R >= 1 at the start of the tail")
    val = integrate(f, 0, U, rel_tol=arb(2) ** (-ctx.prec + 20))
    t = U - Rhi
    tail = 4 / w_lo * (_M(1, t) + Rhi * _M(0, t))
    return val + arb(0, arb(tail.abs_upper()))


def _ldl_solve(H, rhs):
    """Pivots of Gaussian elimination without pivoting on the symmetric ball matrix H (= its LDL pivots) and
    H^{-1} v for each v in rhs. The caller checks the pivots (all negative) before using the solutions."""
    n = len(H)
    A = [[arb(x) for x in row] + [arb(v[i]) for v in rhs] for i, row in enumerate(H)]
    m = n + len(rhs)
    for k in range(n):
        for i in range(k + 1, n):
            f = A[i][k] / A[k][k]
            for j in range(k, m):
                A[i][j] = A[i][j] - f * A[k][j]
    piv = [A[k][k] for k in range(n)]
    sols = []
    for s in range(len(rhs)):
        x = [arb(0)] * n
        for i in range(n - 1, -1, -1):
            x[i] = (A[i][n + s] - sum((A[i][j] * x[j] for j in range(i + 1, n)), arb(0))) / A[i][i]
        sols.append(x)
    return piv, sols


def at_R6(R6, q, a, p, c, say=None):
    t0 = time.perf_counter()

    def stage(name):                                # elapsed time by stage (review of 6b63e46)
        if say is not None:
            say(f"  {name}: {time.perf_counter() - t0:.0f} s")
    m = Mix3R(R6, q, a, p, c, tol=arb(2) ** (-ctx.prec + 20))
    z0 = arb(0)
    w = 1 - p - q
    gR = m.di_r(R6)
    # the transition input: E1..E4 = 0 and G0 = 0 hold at the exact input, which lies in the input balls: the
    # enclosures on the balls must contain 0 (consistency checks; the identities come from the prerequisite)
    iR, i0 = m.i(R6), m.i(z0)
    E = [m.i(a) - iR, m.psi(a), m.i(c) - iR, m.psi(c)]
    for nm, v in zip(("i(a) - i(R)", "psi(a)", "i(c) - i(R)", "psi(c)"), E):
        require(v.contains(0), f"R6: the enclosure of {nm} contains 0")
    require((i0 - iR).contains(0), "R6: the enclosure of G0 = i(0) - i(R) contains 0")
    H0 = m.psi(z0)
    d2a, d2c = a * a * m.dpsi_r(a), c * c * m.dpsi_r(c)
    require(H0 < 0, "R6: g''(0) < 0 (the new mass appears at the origin)")
    require(d2a < 0, "R6: g''(a) < 0")
    require(d2c < 0, "R6: g''(c) < 0")
    require(gR.is_finite() and gR > 0, "R6: finite positive g'(R)")
    stage("consistency checks")
    # partial derivatives at fixed r: di_(k, r) at r = 0, c, a, R and psi_(k, r) at r = c, a, each computed once
    di = {k: {"0": m.di_(k, z0), "c": m.di_(k, c), "a": m.di_(k, a), "R": m.di_(k, R6)} for k in OLD + ("R",)}
    stage("di table")
    ps = {k: {"c": m.psi_(k, c), "a": m.psi_(k, a)} for k in OLD + ("R",)}
    stage("psi table")

    def D(k, r):                                    # d_k (i(r) - i(R)) at fixed r
        return di[k][r] - di[k]["R"]
    Hqq, Hqa, Hqp, Hqc = D("q", "a"), D("a", "a"), D("p", "a"), D("c", "a")
    Haa = q * (d2a + a * ps["a"]["a"])
    Hap, Hac = q * a * ps["p"]["a"], q * a * ps["c"]["a"]
    Hpp, Hpc = D("p", "c"), D("c", "c")
    Hcc = p * (d2c + c * ps["c"]["c"])
    # symmetry of the mixed derivatives (independent integrals)
    for nm, x, y in (("d_a d_q", Hqa, q * a * ps["q"]["a"]), ("d_p d_q", Hqp, D("q", "c")),
                     ("d_c d_q", Hqc, p * c * ps["q"]["c"]), ("d_p d_a", Hap, D("a", "c")),
                     ("d_c d_a", Hac, p * c * ps["a"]["c"]), ("d_c d_p", Hpc, p * c * ps["p"]["c"])):
        require(x.overlaps(y), f"R6: {nm} Phi symmetric")
    HO = [[Hqq, Hqa, Hqp, Hqc], [Hqa, Haa, Hap, Hac], [Hqp, Hap, Hpp, Hpc], [Hqc, Hac, Hpc, Hcc]]
    h = [D(k, "0") for k in OLD]
    H00 = -gamma_00_three_ring(R6, q, a, p, c)
    stage("Gamma_00")
    bO = [D("R", "a") - gR, q * a * ps["R"]["a"], D("R", "c") - gR, p * c * ps["R"]["c"]]
    b0 = D("R", "0") - gR
    piv, (xh, xb) = _ldl_solve(HO, [h, bO])
    S = H00 - sum((h[i] * xh[i] for i in range(4)), arb(0))
    G0p = b0 - sum((h[i] * xb[i] for i in range(4)), arb(0))
    require(all(t < 0 for t in piv) and S < 0, "R6: Hessian in (q, a, p, c, m0) negative definite (negative pivots)")
    # the branch direction from the driver's Jacobian of E1..E4, assembled independently of H_OO and b_O (review
    # of 6b63e46, F1); J_mat and Epar_vec recompute their integrals (about 30 more mean-value calls)
    try:
        xJ = solve_lin(J_mat(m, "R"), [-v for v in Epar_vec(m, "R")])
    except ZeroDivisionError as e:
        raise CertError(f"R6: enclosing solve for the branch derivative failed ({e})") from e
    require(all(v.is_finite() for v in xJ), "R6: finite branch derivative from the driver's Jacobian")
    xH = [-t for t in xb]                           # (q', a', p', c') = -H_OO^{-1} b_O
    require(all(xJ[i].overlaps(xH[i]) for i in range(4)),
            "R6: branch derivative (q', a', p', c') from the Jacobian overlaps -H_OO^{-1} b_O")
    stage("Jacobian direction")
    dv = [arb(1)] + xJ
    G0p_dir = m.along_direct(z0, dv) - (gR + m.along_direct(R6, dv))
    require(G0p_dir.is_finite() and G0p.overlaps(G0p_dir),
            "R6: G0' (Schur form) = G0' in the Jacobian direction (direct integrals)")
    stage("direct G0'")
    sigma0 = -S
    # consistency check, not interval separation: sigma0 <= Gamma_00 follows from the negative definite H_OO
    # (sigma0 = Gamma_00 + H_0O H_OO^{-1} H_O0; review of 6b63e46, 3.3)
    require(sigma0 > 0 and arb(sigma0.upper()) <= arb((-H00).upper()), "R6: 0 < sigma0 <= Gamma_00 (endpoint check)")
    require(G0p > 0, "R6: G0'(R6) > 0")
    return {"type": "appearance", "G0'": G0p, "sigma0": sigma0, "m0'": G0p / sigma0, "jump C''": G0p * G0p / sigma0,
            "C'": w * gR, "g''(0)": H0}


def main():
    ctx.prec = PREC
    res = {}
    pre = read_prerequisite("quadrature_three_ring.txt")
    run = RunLog("normal_form_enclosures_quadrature_R6",
                 ["quadrature_three_ring.py", "quadrature_three_component.py", "quadrature_two_ring.py",
                  "quadrature_two_point.py", "five_point_continuation.py", "four_point_continuation.py",
                  "normal_form_enclosures_quadrature.py", "kkt_arb.py", "certio.py",
                  "normal_form_enclosures_quadrature_R6.py"], PREC,
                 extra={"prerequisites": {"quadrature_three_ring": prerequisite_meta(pre)}})
    ok = False
    try:
        t = check_prerequisite(pre, "quadrature_three_ring", ("R6", "q_R6", "a_R6", "p_R6", "c_R6"))
        args = (t["R6"], t["q_R6"], t["a_R6"], t["p_R6"], t["c_R6"])
        run.say(f"R6: input {[x.str(30, radius=True) for x in args]}")
        out = at_R6(*args, say=run.say)
        require(all(isinstance(v, str) or v.is_finite() for v in out.values()), "R6: all reported enclosures must be finite")
        require(out["C'"] > 0, "R6: C' > 0")
        res["R6"] = {k: (v if isinstance(v, str) else v.str(36, radius=True)) for k, v in out.items()}
        run.say(f"R6: {json.dumps(res['R6'])}")
        ok = True
    except CertError as e:
        run.say(f"FAILED: {e}")
    except BaseException as e:
        run.abort(e)
        raise
    return 0 if run.finish(ok, res) else 1


if __name__ == "__main__":
    sys.exit(main())
