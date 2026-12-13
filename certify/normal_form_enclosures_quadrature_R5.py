"""Rigorous enclosures (Arb) of the constants of docs/proofs/normal_forms.tex (Section 7) at the certified
transition R5 of the quadrature channel, where the mass p0 at the origin of the input {0: p0, ring a: q,
ring R: w = 1 - p0 - q} opens into a ring of radius c = sqrt(u). Reviewed (review of d3432028, no blocker). A separate file, so that
normal_form_enclosures_quadrature.py (R2-R4), a recorded source of the (R4, R5] certificate, stays unchanged; it
reuses its reviewed helpers and the reviewed and certified Mix3 of quadrature_three_component.py.

As at R3, with the old unknowns O = (q, a, p0) in place of p and the new direction u:
  d_q Phi = i(a) - i(R),  d_a Phi = q i'(a) = q a psi(a),  d_p0 Phi = i(0) - i(R),  d_u Phi = (p0/2) psi(sqrt u),
(at fixed R; w = 1 - p0 - q, so that d_q and d_p0 move mass from the outer ring), whence, with Mix3's partial
derivatives di_(k, r), psi_(k, r) at fixed r (k in R, q, a, p):
  H_qq = di_q(a) - di_q(R),  H_qa = di_a(a) - di_a(R)  (+ i'(a) = 0; symmetric to q a psi_q(a), checked),
  H_aa = q (g''(a) + a psi_a(a)),  g''(a) = a^2 psi'(a)/a  (psi(a) = 0),
  H_pq = di_q(0) - di_q(R)  (symmetric to di_p(a) - di_p(R), checked),  H_pa = di_a(0) - di_a(R)
  (symmetric to q a psi_p(a), checked),  H_pp = di_p(0) - di_p(R),
  H_xu = (p0/2) psi_x(0) for x = q, a, p0  (at p0: + H/2 = 0, since H = psi(0) = 0 at R5),
  H_uu = (p0/12) g''''(0) - Gamma_uu,  g''''(0) = 3 psi'(r)/r at r = 0,
  Gamma_uu = p0^2 int_0^inf rho e^{-rho^2/2} (rho^2/4 - 1/2)^2 / M(rho) d rho,  M = p0 + q E_a + w E_R >= p0,
  b_q = di_R(a) - di_R(R) - g'(R),  b_a = q a psi_R(a),  b_p = di_R(0) - di_R(R) - g'(R),  b_u = (p0/2) psi_R(0),
with g'(R) = di_r(R). Then S_u = H_uu - H_uO H_OO^{-1} H_Ou, c_red = b_u - H_uO H_OO^{-1} b_O = (p0/2) H'(R5) (H' along
the branch), sigma_u = -(2/p0) S_u, (c^2)' = H'/sigma_u, jump of C'' = (p0/2) H'^2/sigma_u, C'(R5) = w g'(R). The
Hessian in (q, a, p0, u) must have negative pivots, and -g''''(0)/6 < sigma_u <= -g''''(0)/6 + (2/p0) Gamma_uu
(the last term of sigma_u = -g''''(0)/6 + (2/p0) Gamma_uu + (2/p0) H_uO H_OO^{-1} H_Ou is <= 0).

Gamma_uu: acb integral on [0, U], U = 16, plus the tail (1/p0_lo) [M5(U)/16 + M3(U)/4 + M1(U)/4] (M >= p0, as in
gamma_uu_unit). Integrals of Mix3 at 128 bits with the relative tolerance of a point evaluation (2^-108), on the
input balls of the certificate, which contain the exact transition input (where the stationarity equations and
H = 0 hold).

Input: R5, q_R5, a_R5, p0_R5 from the final record of quadrature_three_component.txt (certio.check_prerequisite).

Run (after review): .venv/bin/python certify/normal_form_enclosures_quadrature_R5.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import arb, acb, ctx  # noqa: E402
from certio import read_prerequisite, check_prerequisite, prerequisite_meta, RunLog, CertError, require  # noqa: E402
from quadrature_two_point import _M  # noqa: E402
from quadrature_three_component import Mix3  # noqa: E402

PREC = 128


def gamma_uu_three(R, a, q, p0, U=16):
    """int_0^inf rho e^{-rho^2/2} (rho^2/4 - 1/2)^2 / M(rho) d rho, M = p0 + q E_a + (1 - p0 - q) E_R."""
    from kkt_arb import integrate
    R, a, q, p0 = arb(R), arb(a), arb(q), arb(p0)
    p_lo = arb(p0.lower())
    require(p_lo > 0 and arb(q.lower()) >= 0 and arb((1 - p0 - q).lower()) > 0 and a > 0 and a < R,
            "Gamma_uu: physical input (p0 > 0, q >= 0, w > 0, 0 < a < R)")
    Rc, ac, qc, pc = acb(R), acb(a), acb(q), acb(p0)
    wc = 1 - pc - qc

    def E(c, rho):
        return (rho * c - c * c / 2).exp() * (c * rho).bessel_i(0, scaled=True)

    def f(rho, analytic):
        return rho * (-rho * rho / 2).exp() * (rho * rho / 4 - acb(1) / 2) ** 2 / (pc + qc * E(ac, rho) + wc * E(Rc, rho))
    val = integrate(f, 0, U, rel_tol=arb(2) ** (-ctx.prec + 20))
    tail = (_M(5, U) / 16 + _M(3, U) / 4 + _M(1, U) / 4) / p_lo
    return val + arb(0, arb(tail.abs_upper()))


def _solve3(H, v):
    """H^{-1} v for a symmetric 3x3 ball matrix (Gaussian elimination, the pivots are the checked LDL pivots)."""
    A = [row[:] + [v[i]] for i, row in enumerate(H)]
    for k in range(3):
        for i in range(k + 1, 3):
            f = A[i][k] / A[k][k]
            for j in range(k, 4):
                A[i][j] = A[i][j] - f * A[k][j]
    x = [arb(0)] * 3
    for i in (2, 1, 0):
        x[i] = (A[i][3] - sum((A[i][j] * x[j] for j in range(i + 1, 3)), arb(0))) / A[i][i]
    return x


def at_R5(R5, a, q, p0):
    m = Mix3(R5, q, a, p0, tol=arb(2) ** (-ctx.prec + 20))
    z0 = arb(0)
    w = 1 - p0 - q
    gR = m.di_r(R5)
    H0, psi_at_a = m.psi(z0), m.psi(a)
    d2a = a * a * m.dpsi_r(a)
    g4 = 3 * m.dpsi_r(z0)
    di = {k: (m.di_(k, z0), m.di_(k, a), m.di_(k, R5)) for k in ("q", "a", "p", "R")}   # at 0, a, R
    Hqq = di["q"][1] - di["q"][2]
    Hqa = di["a"][1] - di["a"][2]
    Haa = q * (d2a + a * m.psi_("a", a))
    Hpq = di["q"][0] - di["q"][2]
    Hpa = di["a"][0] - di["a"][2]
    Hpp = di["p"][0] - di["p"][2]
    # symmetry of the mixed derivatives (independent integrals)
    require(Hqa.overlaps(q * a * m.psi_("q", a)), "R5: d_a d_q Phi = d_q d_a Phi")
    require(Hpq.overlaps(di["p"][1] - di["p"][2]), "R5: d_p0 d_q Phi = d_q d_p0 Phi")
    require(Hpa.overlaps(q * a * m.psi_("p", a)), "R5: d_p0 d_a Phi = d_a d_p0 Phi")
    Hqu = p0 / 2 * m.psi_("q", z0)
    Hau = p0 / 2 * m.psi_("a", z0)
    Hpu = p0 / 2 * m.psi_("p", z0)
    Guu = p0 * p0 * gamma_uu_three(R5, a, q, p0)
    Huu = p0 / 12 * g4 - Guu
    bq = di["R"][1] - di["R"][2] - gR
    ba = q * a * m.psi_("R", a)
    bp = di["R"][0] - di["R"][2] - gR
    bu = p0 / 2 * m.psi_("R", z0)
    # the transition input: H = psi(0) = 0, psi(a) = 0 (stationarity), g''''(0) < 0, g''(a) < 0, g'(R) > 0
    # the exact transition input lies in the input balls, where H = 0 and psi(a) = 0: rigorous enclosures on the
    # balls must contain 0 (consistency checks; the identities come from the prerequisite; review of d3432028)
    require(H0.contains(0), "R5: the enclosure of H = g''(0) contains 0")
    require(psi_at_a.contains(0), "R5: the enclosure of psi(a) contains 0")
    require(g4 < 0, "R5: g''''(0) < 0")
    require(d2a < 0, "R5: g''(a) < 0")
    require(gR.is_finite() and gR > 0, "R5: finite positive g'(R)")
    # Hessian in (q, a, p0, u): LDL pivots negative
    HO = [[Hqq, Hqa, Hpq], [Hqa, Haa, Hpa], [Hpq, Hpa, Hpp]]
    piv1 = HO[0][0]
    piv2 = HO[1][1] - HO[1][0] * HO[0][1] / piv1
    piv3 = (HO[2][2] - HO[2][0] * HO[0][2] / piv1) - (HO[2][1] - HO[2][0] * HO[0][1] / piv1) ** 2 / piv2
    require(piv1 < 0 and piv2 < 0 and piv3 < 0, "R5: old Hessian in (q, a, p0) negative definite (negative pivots)")
    hO = [Hqu, Hau, Hpu]
    bO = [bq, ba, bp]
    xh, xb = _solve3(HO, hO), _solve3(HO, bO)
    Su = Huu - sum((hO[i] * xh[i] for i in range(3)), arb(0))
    c_red = bu - sum((hO[i] * xb[i] for i in range(3)), arb(0))     # the reduced right-hand side, = (p0/2) H'
    require(Su < 0, "R5: Hessian in (q, a, p0, u) negative definite (last pivot S_u < 0)")
    Hp = 2 / p0 * c_red
    sigma_u = -(2 / p0) * Su
    require(Hp > 0, "R5: H'(R5) > 0")
    # endpoint sanity checks of the bounds of normal_forms.tex (the upper bound follows from the negative old
    # Hessian and the Schur identity; review of d3432028)
    require(sigma_u > -g4 / 6 and arb(sigma_u.upper()) <= arb((-g4 / 6 + 2 / p0 * Guu).upper()),
            "R5: -g''''(0)/6 < sigma_u <= -g''''(0)/6 + (2/p0) Gamma_uu (endpoint check)")
    return {"type": "opening", "H'": Hp, "g4(0)": g4, "sigma_u": sigma_u, "(c^2)'": Hp / sigma_u,
            "jump C''": p0 / 2 * Hp * Hp / sigma_u, "C'": w * gR}


def main():
    ctx.prec = PREC
    res = {}
    pre = read_prerequisite("quadrature_three_component.txt")
    run = RunLog("normal_form_enclosures_quadrature_R5",
                 ["quadrature_three_component.py", "quadrature_two_ring.py", "quadrature_two_point.py", "kkt_arb.py",
                  "certio.py", "normal_form_enclosures_quadrature_R5.py"], PREC,
                 extra={"prerequisites": {"quadrature_three_component": prerequisite_meta(pre)}})
    ok = False
    try:
        t = check_prerequisite(pre, "quadrature_three_component", ("R5", "q_R5", "a_R5", "p0_R5"))
        args = (t["R5"], t["a_R5"], t["q_R5"], t["p0_R5"])
        run.say(f"R5: input {[x.str(30, radius=True) for x in args]}")
        out = at_R5(*args)
        require(all(isinstance(v, str) or v.is_finite() for v in out.values()), "R5: all reported enclosures must be finite")
        require(out["C'"] > 0, "R5: C' > 0")
        res["R5"] = {k: (v if isinstance(v, str) else v.str(36, radius=True)) for k, v in out.items()}
        run.say(f"R5: {json.dumps(res['R5'])}")
        ok = True
    except CertError as e:
        run.say(f"FAILED: {e}")
    except BaseException as e:
        run.abort(e)
        raise
    return 0 if run.finish(ok, res) else 1


if __name__ == "__main__":
    sys.exit(main())
