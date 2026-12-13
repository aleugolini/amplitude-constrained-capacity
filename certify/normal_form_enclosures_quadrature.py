"""Rigorous enclosures (Arb) of the constants of docs/proofs/normal_forms.tex (Section 7) at the certified
transitions R2, R3 and R4 of the quadrature channel (reviewed, cc86f20 and 9f49422); every reported enclosure
must be finite.

R2 and R3 involve the inputs {mass p at the origin, ring R with mass 1 - p} of quadrature_two_point.Mix
(reviewed and certified code), whose methods give the needed derivatives of Phi(p, R) = I with
d_p Phi = F(R, p) = i(0) - i(R) (the KKT function at the origin) and H = g''(0) = psi(0):
  H_pp = F_p,   b_p = d_R d_p Phi = F_R   (partial derivatives of F at fixed p, as in the P2 driver).

R2 (a mass appears at the origin of the single ring): the old input has no unknowns (p = 0) and the new
direction is the mass at the origin. Then sigma0 = -F_p(R2, 0), c = G0'(R2) = F_R(R2, 0), m0' = c / sigma0,
jump of C'' = c^2 / sigma0, and the bound sigma0 <= Gamma_00 holds with equality.

R3 (the mass p at the origin opens into a ring of radius sqrt(u)): unknowns (p, u) at u = 0, with
  d_u Phi = (p/2) psi(sqrt u)  (at u = 0: (p/2) H = 0 at R3),
  H_pu = d_p d_u Phi = (p/2) d_p H   (H = 0 at R3),
  H_uu = (p/12) g''''(0) - Gamma_uu,   g''''(0) = 3 lim_{r->0} psi'(r)/r = 3 dpsi_r(0),
  Gamma_uu = p^2 int v_u^2 / f dA,   v_u = e_0 (rho^2/4 - 1/2),  e_0 = e^{-rho^2/2}/(2 pi),
  b_u = d_R d_u Phi = (p/2) d_R H.
With f = e_0 M(rho), M = p + (1 - p) e^{-R^2/2} I0(R rho) >= p:
  int v_u^2 / f dA = int_0^inf rho e^{-rho^2/2} (rho^2/4 - 1/2)^2 / M(rho) d rho,
computed by acb.integral on [0, U] plus the tail bound (1/p_lo) int_U^inf rho e^{-rho^2/2} (rho^2/4 + 1/2)^2 d rho
= (1/p_lo) [M5(U)/16 + M3(U)/4 + M1(U)/4], M_k(U) = int_U^inf t^k e^{-t^2/2} dt (quadrature_two_point._M).
Then S_u = H_uu - H_pu^2 / H_pp, c = b_u - H_pu b_p / H_pp = (p/2) H'(R3) (H' along the branch, = d_R H + d_p H
p0', p0' = -F_R/F_p), sigma_u = -(2/p) S_u, (c^2)' = H'/sigma_u, jump of C'' = (p/2) H'^2 / sigma_u; the extended
Hessian [[F_p, H_pu], [H_pu, H_uu]] must have negative pivots, and -g''''(0)/6 < sigma_u <= -g''''(0)/6 +
2 p int v_u^2/f.

R4 (a mass appears at the origin of the two-ring input {ring a: q, ring R: 1 - q}; added for review after the
two-ring certificate): old unknowns (q, a), new direction m0 (the mass at the origin, taken from the outer
ring). With quadrature_two_ring.Mix2 (reviewed and certified code), whose i is the exact information density
and whose di_q, di_a, di_R, psi, dpsi_r (= psi'(r)/r), psi_q, psi_a, psi_R are its partial derivatives at fixed r:
  d_q Phi = i(a) - i(R),  d_a Phi = q i'(a) = q a psi(a),  d_m0 Phi = i(0) - i(R),
  H_qq = di_q(a) - di_q(R),  H_qa = di_a(a) - di_a(R)  (+ i'(a) = 0; symmetric to q a psi_q(a), checked),
  H_aa = q (g''(a) + a psi_a(a)),  g''(a) = psi(a) + a^2 psi'(a)/a = a^2 dpsi_r(a)  (psi(a) = 0),
  H_0q = di_q(0) - di_q(R),  H_0a = di_a(0) - di_a(R),  H_00 = -Gamma_00 = -int (e_0 - e_R)^2 / f dA,
  b_q = di_R(a) - di_R(R) - g'(R),  b_a = q a psi_R(a),  b_0 = di_R(0) - di_R(R) - g'(R),  g'(R) = di_r(R).
With f = e_0 M, M = q E_a + (1 - q) E_R, E_c = e^{-c^2/2} I0(c rho), e_0 - e_R = e_0 (1 - E_R):
  Gamma_00 = int_0^inf rho e^{-rho^2/2} (1 - E_R)^2 / M d rho,
on [0, U], U = R_hi + 16, plus the tail: for rho >= U, E_R >= 1 (checked at U; E_R increases in rho), so that
(1 - E_R)^2 <= 4 E_R^2, M >= (1 - q) E_R, and E_R <= e^{R rho - R^2/2}: the integrand is at most
4 rho e^{-(rho - R)^2/2} / (1 - q), whose tail is 4/(1 - q_hi) [M1(U - R) + R M0(U - R)].
Then S = H_00 - H_0O H_OO^{-1} H_O0, c = b_0 - H_0O H_OO^{-1} b_O = G0'(R4), sigma0 = -S, m0' = c/sigma0,
jump of C'' = c^2/sigma0, C'(R4) = (1 - q) g'(R). The record of the two-ring certificate has R4 and a(R4); q(R4)
is read from its line "q(R4) in [...]" (the producer's 128-bit enclosure), from the same bytes whose SHA-256 the
prerequisite check fingerprints.

C'(R) = w g'(R) (Theorem 4, radial). At R2 and R3, w = 1 - p and g'(R) = ds_Phi(1)/R; precision 128 bits for
everything except ds_Phi, which calls FLINT's bessel_i of order 1 on real balls (about 120-190 ms per call at
96-128 bits against 2 ms at 80 bits, 2026-11-27) and is evaluated at 80 bits; both are enclosures. At R4,
w = 1 - q and g'(R) = Mix2.di_r(R), at 128 bits (Mix2 evaluates e^{-z} I1(z) on real balls through 0F1).

Inputs: R2 (quadrature_single_ring.txt), R3 and p0_R3 (quadrature_two_point.txt), R4 and a_R4
(quadrature_two_ring.txt, final record) and q(R4) (its line "q(R4) in [...]"), read with
certio.check_prerequisite. As for normal_form_enclosures.py, the target is the value at the exact transition
input, which lies in the input balls and where F = 0 (and H = 0 at R3).

Run (after review): .venv/bin/python certify/normal_form_enclosures_quadrature.py
"""
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import arb, ctx  # noqa: E402
from certio import read_prerequisite, check_prerequisite, prerequisite_meta, RunLog, CertError, require  # noqa: E402
from quadrature_two_point import Mix, _M  # noqa: E402
from quadrature_two_ring import Mix2  # noqa: E402

PREC = 128


def gamma_uu_unit(R, p, U=16):
    """int_0^inf rho e^{-rho^2/2} (rho^2/4 - 1/2)^2 / M(rho) d rho, M = p + (1 - p) e^{-R^2/2} I0(R rho)."""
    from flint import acb
    from kkt_arb import integrate
    Rc, pc = acb(R), acb(p)
    p_lo = arb(arb(p).lower())
    require(p_lo > 0, "p > 0 for the tail bound of Gamma_uu")

    def f(rho, analytic):
        E = (rho * Rc - Rc * Rc / 2).exp() * (Rc * rho).bessel_i(0, scaled=True)
        return rho * (-rho * rho / 2).exp() * (rho * rho / 4 - acb(1) / 2) ** 2 / (pc + (1 - pc) * E)
    val = integrate(f, 0, U, rel_tol=arb(2) ** (-ctx.prec + 20))
    tail = (_M(5, U) / 16 + _M(3, U) / 4 + _M(1, U) / 4) / p_lo
    return val + arb(0, arb(tail.abs_upper()))


def gamma_00_two_ring(R, a, q):
    """int_0^inf rho e^{-rho^2/2} (1 - E_R)^2 / M d rho, M = q E_a + (1 - q) E_R, with the tail of the docstring."""
    from flint import acb
    from kkt_arb import integrate
    R, a, q = arb(R), arb(a), arb(q)
    # caller contract, checked (review of 9f49422, N3): a physical two-ring input, 0 <= q < 1, 0 <= a < R; the tail
    # below uses q >= 0 (Mix2 itself tolerates tiny negative q, with a compensation that this tail does not have)
    require(R.is_finite() and a.is_finite() and q.is_finite() and R > 0 and a >= 0 and a < R and q >= 0 and q < 1,
            "Gamma_00: physical input (R > 0, 0 <= a < R, 0 <= q < 1)")
    Rc, ac, qc = acb(R), acb(a), acb(q)
    q_hi = arb(q.upper())
    Rhi = arb(R.upper())
    U = arb((Rhi + 16).upper())

    def E(c, rho):
        return (rho * c - c * c / 2).exp() * (c * rho).bessel_i(0, scaled=True)

    def f(rho, analytic):
        ER = E(Rc, rho)
        return rho * (-rho * rho / 2).exp() * (1 - ER) ** 2 / (qc * E(ac, rho) + (1 - qc) * ER)
    ER_U = E(acb(R), acb(U)).real                 # on the whole R ball (review of 9f49422)
    require(ER_U >= 1, "E_R >= 1 at the start of the tail")
    val = integrate(f, 0, U, rel_tol=arb(2) ** (-ctx.prec + 20))
    t = U - Rhi
    tail = 4 / (1 - q_hi) * (_M(1, t) + Rhi * _M(0, t))
    return val + arb(0, arb(tail.abs_upper()))


def read_q_R4(pre):
    """q(R4) from the line "q(R4) in [...]" of the two-ring certificate, read from the fingerprinted bytes."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), pre["file"])
    raw = open(path, "rb").read()
    require(hashlib.sha256(raw).hexdigest() == pre["sha256"], "the two-ring certificate read is the one fingerprinted")
    lines = [ln for ln in raw.decode().splitlines() if ln.startswith("q(R4) in ")]
    require(len(lines) == 1, "exactly one q(R4) record in the two-ring certificate")   # any syntax (review N1)
    match = re.match(r"^q\(R4\) in (\[[^\]\r\n]+\])", lines[0])
    require(match is not None, "valid q(R4) enclosure syntax")
    try:
        q = arb(match.group(1))
    except (ValueError, TypeError) as exc:
        raise CertError("invalid q(R4) enclosure") from exc
    require(q.is_finite() and q > 0 and q < 1, "q(R4) in (0, 1)")
    return q


def at_R4(R4, a, q):
    m = Mix2(R4, a, q)
    z0 = arb(0)
    gR = m.di_r(R4)
    psi_at_a, d2a = m.psi(a), a * a * m.dpsi_r(a)
    dq_R, da_R, dR_R = m.di_q(R4), m.di_a(R4), m.di_R(R4)      # computed once (review of 9f49422)
    Hqq = m.di_q(a) - dq_R
    Hqa = m.di_a(a) - da_R
    Haq = q * a * m.psi_q(a)
    Haa = q * (d2a + a * m.psi_a(a))
    H0q = m.di_q(z0) - dq_R
    H0a = m.di_a(z0) - da_R
    H00 = -gamma_00_two_ring(R4, a, q)
    bq = m.di_R(a) - dR_R - gR
    ba = q * a * m.psi_R(a)
    b0 = m.di_R(z0) - dR_R - gR
    require(Hqa.overlaps(Haq), "R4: symmetric mixed derivative d_a d_q Phi = d_q d_a Phi")
    require(psi_at_a.contains(0) or abs(psi_at_a) < arb("1e-15"), "R4: psi(a) ~ 0 at the stationary input")
    require(m.psi(z0) < 0, "R4: g''(0) < 0")
    require(d2a < 0, "R4: g''(a) < 0")
    require(gR.is_finite() and gR > 0, "R4: finite positive g'(R)")
    # Hessian in (q, a, m0): LDL pivots negative
    H = [[Hqq, Hqa, H0q], [Hqa, Haa, H0a], [H0q, H0a, H00]]
    piv1 = H[0][0]
    S11 = H[1][1] - H[1][0] * H[0][1] / piv1
    det2 = H[0][0] * H[1][1] - H[0][1] * H[1][0]
    # Schur complement on m0 and reduced right-hand side, with the 2x2 inverse of H_OO in closed form
    inv = [[H[1][1] / det2, -H[0][1] / det2], [-H[1][0] / det2, H[0][0] / det2]]
    hO = [H0q, H0a]
    bO = [bq, ba]
    xh = [inv[i][0] * hO[0] + inv[i][1] * hO[1] for i in range(2)]
    xb = [inv[i][0] * bO[0] + inv[i][1] * bO[1] for i in range(2)]
    S = H00 - (hO[0] * xh[0] + hO[1] * xh[1])
    c = b0 - (hO[0] * xb[0] + hO[1] * xb[1])
    require(piv1 < 0 and S11 < 0 and S < 0, "R4: Hessian in (q, a, m0) negative definite (negative pivots)")
    sigma0 = -S
    require(arb(sigma0.upper()) <= arb((-H00).upper()), "R4: sigma0 <= Gamma_00 (endpoint check)")
    require(c > 0, "R4: G0'(R4) > 0")
    return {"type": "appearance", "G0'": c, "sigma0": sigma0, "m0'": c / sigma0, "jump C''": c * c / sigma0,
            "C'": (1 - q) * gR}


def at_R2(R2):
    m = Mix(R2, arb(0))
    Fp, FR = m.F_p(), m.F_R()
    sigma0 = -Fp
    c = FR
    require(sigma0 > 0, "R2: sigma0 > 0")
    require(c > 0, "R2: G0'(R2) > 0")
    prev = ctx.prec
    ctx.prec = 80
    try:
        gR = Mix(R2, arb(0)).ds_Phi(1) / arb(R2)
    finally:
        ctx.prec = prev
    require(gR.is_finite() and gR > 0, "R2: finite positive boundary derivative")   # review of cc86f20, R1
    return {"type": "appearance", "G0'": c, "sigma0": sigma0, "m0'": c / sigma0, "jump C''": c * c / sigma0,
            "C'": gR}


def at_R3(R3, p):
    m = Mix(R3, p)
    Fp, FR = m.F_p(), m.F_R()
    dpH, dRH = m.dp_H(), m.dR_H()
    g4 = 3 * m.dpsi_r(arb(0))
    Guu = p * p * gamma_uu_unit(R3, p)
    Hpp = Fp
    Hpu = p / 2 * dpH
    Huu = p / 12 * g4 - Guu
    bp, bu = FR, p / 2 * dRH
    Su = Huu - Hpu * Hpu / Hpp
    c = bu - Hpu * bp / Hpp
    Hp = 2 / p * c
    sigma_u = -(2 / p) * Su
    require(Hpp < 0 and Su < 0, "R3: extended Hessian negative definite (negative pivots)")
    require(g4 < 0, "R3: g''''(0) < 0")
    require(Hp > 0, "R3: H'(R3) > 0")
    require(sigma_u > -g4 / 6 and arb(sigma_u.upper()) <= arb((-g4 / 6 + 2 / p * Guu).upper()),
            "R3: -g''''(0)/6 < sigma_u <= -g''''(0)/6 + 2 p int v_u^2/f")
    prev = ctx.prec
    ctx.prec = 80
    try:
        gR = Mix(R3, p).ds_Phi(1) / arb(R3)
    finally:
        ctx.prec = prev
    require(gR.is_finite() and gR > 0, "R3: finite positive boundary derivative")   # review of cc86f20, R1
    return {"type": "opening", "H'": Hp, "g4(0)": g4, "sigma_u": sigma_u, "(c^2)'": Hp / sigma_u,
            "jump C''": p / 2 * Hp * Hp / sigma_u, "C'": (1 - p) * gR}


def main():
    ctx.prec = PREC
    res = {}
    pres = {f: read_prerequisite(f + ".txt") for f in ("quadrature_single_ring", "quadrature_two_point",
                                                       "quadrature_two_ring")}
    run = RunLog("normal_form_enclosures_quadrature", ["quadrature_two_point.py", "quadrature_two_ring.py",
                                                       "kkt_arb.py", "certio.py",
                                                       "normal_form_enclosures_quadrature.py"], PREC,
                 extra={"prerequisites": {f: prerequisite_meta(pr) for f, pr in pres.items()}})
    ok = False
    try:
        s1 = check_prerequisite(pres["quadrature_single_ring"], "quadrature_single_ring", ("R2",))
        t2 = check_prerequisite(pres["quadrature_two_point"], "quadrature_two_point", ("R3", "p0_R3"))
        r2 = check_prerequisite(pres["quadrature_two_ring"], "quadrature_two_ring", ("R4", "a_R4"))
        qR4 = read_q_R4(pres["quadrature_two_ring"])
        for name, fn, args in (("R2", at_R2, (s1["R2"],)), ("R3", at_R3, (t2["R3"], t2["p0_R3"])),
                               ("R4", at_R4, (r2["R4"], r2["a_R4"], qR4))):
            run.say(f"{name}: input {[a.str(30, radius=True) for a in args]}")
            out = fn(*args)
            # an indeterminate integral is [0 +/- inf]: no reported enclosure may be unbounded (review of cc86f20, R1)
            require(all(isinstance(v, str) or v.is_finite() for v in out.values()),
                    f"{name}: all reported enclosures must be finite")
            require(out["C'"] > 0, f"{name}: C' > 0")
            res[name] = {k: (v if isinstance(v, str) else v.str(36, radius=True)) for k, v in out.items()}
            run.say(f"{name}: {json.dumps(res[name])}")
        ok = True
    except CertError as e:
        run.say(f"FAILED: {e}")
    except BaseException as e:
        run.abort(e)
        raise
    return 0 if run.finish(ok, res) else 1


if __name__ == "__main__":
    sys.exit(main())
