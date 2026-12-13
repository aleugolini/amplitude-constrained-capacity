"""Validated continuation of the CAID {ring a, ring R} of the quadrature (complex) peak-limited AWGN channel on
(R3, R4] (P2, second range). Reviewed; only single steps and a partial quick run so far.

Input: a ring of radius a with mass q and the outer ring of radius R with mass 1 - q (uniform phases). The
branch is born at R3, where the mass at the origin of the input {0, R} opens into a small ring (a ~ sqrt(R - R3)),
so we continue in the parameter a (u = a^2 near R3) with unknowns z = (R, q) and equations
    E1 = i(a) - i(R) = 0,      E2 = g'(a)/a = psi(a) = 0,
psi written without division by a (the kernel of quadrature_two_point.Mix.psi). At a = 0 the system is the
system of R3: F(R, q) = 0 and H = psi(0) = 0, with a nonsingular Jacobian (H' != 0 at R3).

KKT function: with E_a(rho) = e^{-a^2/2} I0(a rho), E_R(rho) = e^{-R^2/2} I0(R rho) and
Lambda(rho) = log(q E_a + (1 - q) E_R), for an evaluation radius r,
    i(r) = r^2/2 - int_0^inf K0(rho; r) Lambda(rho) d rho,   K0(rho; r) = rho e^{-(rho - r)^2/2} I0s(r rho),
    g(r) = i(r) - i(R),   psi(r) = g'(r)/r,   g''(r) = psi(r) + r^2 (psi'(r)/r).
We integrate in rho (not in s = R rho, as for the single ring): the kernels do not depend on R, and R and a
enter only through Lambda, via I0(R rho) and I0(a rho); Arb integrates real ball arguments at the cost of
points, while in s the R-dependent parts of the kernel and of Lambda cancel and the enclosures on R-balls
blow up (review F01).

One step on a ball of a (or u) proves, for every a in it:
  1. a unique solution z(a) in a box (parametric Krawczyk test), an enclosure of z'(a), and the root at the
     right end of the ball inside the box (branch identity, review R02 of the scalar code);
  2. g < 0 on [0, R] except at a and R:
     - inner region, small a: in u = r^2, G(u) = g(sqrt u) has a double zero at u = a^2 (G' = psi/2) and
       G'' = (psi'(r)/r)/4, so psi'/r < 0 on [0, d], d >= a, gives g < 0 on [0, d] except at a
       (the Hermite argument of the scalar code, in the variable u);
     - larger a: local concavity g'' < 0 around a, and a branch-and-bound on [0, a + uL] (g(0) < 0 there;
       on the conditional steps before R4, g(0) <= 0 and psi < 0, or psi'/r < 0, near 0);
     - near R: g'(R) > 0 and |g_rr| <= M2 = max(1, R^2 - 1);
     - between a and R: branch-and-bound in sigma = r/R with the mean-value form along the branch.
Every R in [R3, R4] is R(a) for some a (continuity of the certified branch, checked at every shared end point).
At a = 0 the inner 'ring' is the mass at the origin (the input {0, R} at R3); two distinct rings for a > 0.

R4 (a mass appears at the origin) is the root of G0(a) = g(0) along the branch, enclosed by a Krawczyk test in a,
with G0 < 0 before and > 0 after, R'(a) > 0 and g''(0) < 0 on the ball.

Tails: on rho >= P = R_hi + u >= r + u, the integrands are bounded by polynomial envelopes
P(rho) e^{-(rho - r)^2/2} with |Lambda| <= R rho + R^2/2 + 1, |d_q Lambda| <= 1/(1 - q) (E_a <= E_R on the tail,
checked), |d_a Lambda| <= rho + R, |d_a Lambda / (2a)| <= 1/2 + rho^2/4, |d_R Lambda| <= rho + R.

Run: .venv/bin/python certify/quadrature_two_ring.py [--quick] [--workers N] [--chunks N] [--uchunks N] [--wu W] [--wa W]
(parallel chunks: N u-chunks from u = 0, N chunks in a, one conditional chunk up to a(R4); each chunk is
checkpointed as JSONL)
"""
import hashlib
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from flint import acb, arb, ctx  # noqa: E402
from certio import RunLog, CertError, require, exit_status, exact_interval, IV, box_contains  # noqa: E402
from quadrature_two_point import hull, sym, _u, _integrate, _tail, M2_bound, StepFail  # noqa: E402
from five_point_continuation import mid, mv, mm, inv, solve_lin, _f_down, _f_up  # noqa: E402

TOL_BALL = 2.0 ** -30
N = 2                                   # unknowns (R, q)
# R3 starting guesses (the certified values are read from quadrature_two_point.txt and checked, review F05)
R3_GUESS, P3_GUESS = "3.4203484442998393812", 0.09202475181205165
R4_GUESS = "4.7166538891"
Z4_GUESS = (1.869399, 0.208494)         # (a, q) at R4, floating point (quadrature_explore)
QUICK_A_END = 0.08                      # end of the quick range in a (checked by verify_runs qring_quick)


def _node(rho):
    """A node as an Arb/Acb ball: builtin int/float/complex are converted exactly, so that products such as
    rho * rho are ball operations and not rounded binary64 arithmetic (review of 37e19d6, R1). Native balls pass
    through unchanged."""
    return rho if isinstance(rho, (arb, acb)) else acb(rho)


def _i1e(z):
    """e^{-z} I1(z). For a real ball (the integrator evaluates the integrand on real subintervals) FLINT's bessel_i
    of order 1 uses an integration algorithm at 128 bits, about 200 ms per call against 0.01 ms (2026-11-27: the
    128-bit R4 stage did not finish in 10 h on gamma); the series form I1(z) = (z/2) 0F1(;2;z^2/4) is the same
    function and gives enclosures of the same width there. Complex arguments keep bessel_i."""
    z = _node(z)
    if isinstance(z, acb) and not z.imag.is_zero():
        return z.bessel_i(1, scaled=True)
    z = acb(z)
    return (-z).exp() * z / 2 * (z * z / 4).hypgeom_0f1(2)


def pmul(a, b):
    """Product of polynomials given as coefficient lists (None = 0)."""
    a = [arb(0) if x is None else arb(x) for x in a]
    b = [arb(0) if x is None else arb(x) for x in b]
    out = [arb(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] = out[i + j] + x * y
    return out


def padd(*ps):
    n = max(len(p) for p in ps)
    out = [arb(0)] * n
    for p in ps:
        for i, x in enumerate(p):
            if x is not None:
                out[i] = out[i] + arb(x)
    return out


class Mix2:
    """The input {ring a: q, ring R: 1 - q}; R, a, q may be balls. Integrals are in rho = |y| (review F01 of
    2026-11-25): the Rician kernel does not depend on R, and R, a enter only through Lambda via I0(R rho) and
    I0(a rho) (real ball arguments cost the same as points in Arb). In s = R rho the kernel and Lambda both
    depend on R and their large R-dependent parts cancel, which interval arithmetic does not see.
    Domain: 0 <= a < R, -1e-8 <= q < 1 (outward rounding of a ball at 0; probability claims are for q > 0, which
    the branch box checks), evaluation radii 0 <= r <= R_hi."""

    def __init__(self, R, a, q, validated=True, tol=None):
        self.R, self.a, self.q = arb(R), arb(a), arb(q)
        if validated:
            if not (self.R.is_finite() and self.R > 0 and self.a.is_finite() and arb(self.a.lower()) >= arb("-1e-8")
                    and self.a < self.R and self.q.is_finite() and arb(self.q.lower()) >= arb("-1e-8")
                    and arb(self.q.upper()) < 1):
                raise ValueError(f"Mix2 outside its domain: R {self.R.str(5)}, a {self.a.str(5)}, q {self.q.str(5)}")
        # tolerance policy (review F03): integrals on parameter boxes use TOL_BALL, point evaluations
        # 2^-(prec - 20)
        point = self.R.rad().is_zero() and self.a.rad().is_zero() and self.q.rad().is_zero()
        self.point = point
        self.tol = tol if tol is not None else (None if point else TOL_BALL)
        self.Rc, self.ac, self.qc = acb(self.R), acb(self.a), acb(self.q)
        self._h = (self.Rc * self.Rc - self.ac * self.ac) / 2     # exponent of t at rho = 0 (normalized forms)
        self.Rhi = arb(self.R.upper())
        self.Rlo = arb(self.R.lower())
        self.u = _u()
        self.P = arb((self.Rhi + self.u).upper())            # rho window [0, P]; the tail is rho >= R + u >= r + u
        self.Lb = self.Rhi * self.Rhi / 2 + 1
        self.inv1mq = 1 / (1 - arb(self.q.upper()))
        # negative q (outward rounding only; review of quadrature_two_point, current version, item 2): the
        # envelopes of the derivatives of Lambda are derived for q >= 0 from (1 - q) E_R / S <= 1, q E_a / S <= 1
        # and 1/S <= 1/((1 - q) E_R). For q < 0, S >= E_R (E_a <= E_R on the tail), so that (1 - q) E_R / S
        # <= 1 - q, |q| E_a / S <= |q| <= 1 and 1/S <= 1/E_R <= (1 - q_lo) inv1mq / E_R. Each term of the
        # envelopes (up to second derivatives) has at most four such factors: the factor cq^4, cq = 1 - q_lo,
        # covers the whole accepted domain (cq = 1 for q >= 0).
        qlo = arb(self.q.lower())
        self.cq4 = arb(((1 - qlo) ** 4).upper()) if qlo < 0 else arb(1)
        if validated and qlo < 0:
            # positivity of S = q E_a + (1 - q) E_R on the whole window for q < 0: S = E_R [(1 - q) + q E_a/E_R],
            # E_a/E_R = e^{(R^2 - a^2)/2} I0(a rho)/I0(R rho) decreases in rho (a < R), so that its maximum is at
            # rho = 0 (diff review of quadrature_two_point 102e0ad, item 3)
            # a^2 >= max(0, lower(a*a)): a box of a may contain 0 (review of 19c78bb, finding 2)
            a2 = arb((self.a * self.a).lower())
            a2lo = a2 if a2 > 0 else arb(0)
            if not (1 - qlo) + qlo * ((self.Rhi * self.Rhi - a2lo) / 2).exp() > 0:
                raise ValueError(f"Mix2: the mixture is not positive at rho = 0 for q = {self.q.str(5)}")
        if validated:
            # tail: E_a <= E_R and E_R >= 1 for rho >= R_lo + u (E_R/E_a is increasing in rho since a < R)
            P0 = acb(arb((self.Rlo + self.u).lower()))
            Ea, ER = self.Ea(P0).real, self.ER(P0).real
            if not (Ea <= ER and ER >= 1):
                raise ValueError("tail conditions E_a <= E_R, E_R >= 1 not verified")

    # --- Lambda(rho) and its partial derivatives ------------------------------------------------
    def Ea(self, rho):
        rho = _node(rho)
        z = self.ac * rho
        return (z - self.ac * self.ac / 2).exp() * z.bessel_i(0, scaled=True)

    def ER(self, rho):
        rho = _node(rho)
        z = self.Rc * rho
        return (z - self.Rc * self.Rc / 2).exp() * z.bessel_i(0, scaled=True)

    def _S(self, rho):
        rho = _node(rho)
        return self.qc * self.Ea(rho) + (1 - self.qc) * self.ER(rho)

    def Lam(self, rho, analytic):
        rho = _node(rho)
        return self._S(rho).log(analytic=analytic)

    # First derivatives of Lambda in normalized form (review of 4a7ff44, 7.1): numerator and denominator divided
    # by the nonzero factor e^{R rho - R^2/2}, so that with the scaled Bessel functions b_c = e^{-c rho} I0(c rho),
    # c_c = e^{-c rho} I1(c rho) and t = e^{(a - R) rho + (R^2 - a^2)/2}:
    #   S -> D = q t b_a + (1 - q) b_R,  E_R' -> B_R = -R b_R + rho c_R,  E_a -> t b_a,  E_a' -> t (-a b_a + rho c_a),
    #   E_a'/(2a) -> t (-b_a/2 + (rho^2/4) e^{-a rho} 0F1(;2;(a rho)^2/4))   (division-free at a = 0).
    # The functions are identical to the unnormalized ones, so the tail envelopes are unchanged. Used where it is
    # faster (dRLam, about 2x, and the along packet); dqLam, daLam and daLam_2a keep the direct forms, which were
    # faster (a full step took 1172 s with every first derivative normalized, about 1020 s with the direct forms of
    # 4a7ff44 and 822 s with this hybrid). No node caches: after the separate parameter integrals of _Q, each
    # integrand evaluates one function per node, and the caches had no hits (review of 902ca47).
    def _nrm(self, rho):
        """b_R, c_R, b_a, t, D at the node rho (any number or ball)."""
        rho = _node(rho)
        a, R, q = self.ac, self.Rc, self.qc
        zR = R * rho
        bR, cR = zR.bessel_i(0, scaled=True), _i1e(zR)
        ba = (a * rho).bessel_i(0, scaled=True)
        t = ((a - R) * rho + self._h).exp()
        D = q * t * ba + (1 - q) * bR
        return bR, cR, ba, t, D

    def _Da(self, rho, ba, umode):
        """-a b_a + rho c_a (E_a' / its outer factor), or the division-free E_a'/(2a) form if umode."""
        rho = _node(rho)
        a = self.ac
        za = a * rho
        if umode:
            return -ba / 2 + rho * rho / 4 * (-za).exp() * (za * za / 4).hypgeom_0f1(2)
        return -a * ba + rho * _i1e(za)

    def dqLam(self, rho):
        rho = _node(rho)
        return (self.Ea(rho) - self.ER(rho)) / self._S(rho)

    def daLam(self, rho):
        rho = _node(rho)
        z = self.ac * rho
        dEa = (z - self.ac * self.ac / 2).exp() * (-self.ac * z.bessel_i(0, scaled=True) + rho * _i1e(z))
        return self.qc * dEa / self._S(rho)

    def daLam_2a(self, rho):
        """d_a Lambda / (2a), division-free: q e^{-a^2/2} (-I0(z)/2 + (rho^2/2) I1(z)/z) / S, z = a rho."""
        rho = _node(rho)
        z = self.ac * rho
        w = z * z / 4
        num = (-(self.ac * self.ac) / 2).exp() * (-w.hypgeom_0f1(1) / 2 + rho * rho / 2 * w.hypgeom_0f1(2) / 2)
        return self.qc * num / self._S(rho)

    def dRLam(self, rho):
        rho = _node(rho)
        bR, cR, ba, t, D = self._nrm(rho)
        return (1 - self.qc) * (-self.Rc * bR + rho * cR) / D

    # --- kernels at an evaluation radius r (acb), in rho; none depends on R ----------------------
    def K0(self, rho, r):
        rho = _node(rho)
        return rho * (-(rho - r) ** 2 / 2).exp() * (r * rho).bessel_i(0, scaled=True)

    def K0_r(self, rho, r):
        """d K0 / dr."""
        rho = _node(rho)
        z = r * rho
        i0, i1 = z.bessel_i(0, scaled=True), _i1e(z)
        return rho * (-(rho - r) ** 2 / 2).exp() * ((rho - r) * i0 + rho * (i1 - i0))

    def _h_parts(self, rho, r):
        rho = _node(rho)
        z = r * rho
        w = z * z / 4
        e = (-(rho * rho + r * r) / 2).exp()
        return e, w.hypgeom_0f1(1), w.hypgeom_0f1(2) / 2, w.hypgeom_0f1(3) / 8

    def Kpsi(self, rho, r):
        rho = _node(rho)
        e, I0, J, K2 = self._h_parts(rho, r)
        return rho * e * (rho * rho * J - I0)

    def Kdpsi(self, rho, r):
        rho = _node(rho)
        e, I0, J, K2 = self._h_parts(rho, r)
        return rho * e * (I0 - 2 * rho * rho * J + rho ** 4 * K2)

    # --- second derivatives of Lambda (for the mean-value forms) ------------------------------------
    def _parts(self, rho):
        """S and its first and second partial derivatives in (q, a, R) at fixed rho (unscaled Bessel via 0F1
        forms for the entire ratios; E_a depends on a only, E_R on R only)."""
        rho = _node(rho)
        a, R, q = self.ac, self.Rc, self.qc
        out = {}
        for nm, c in (("a", a), ("R", R)):
            z = c * rho
            sc = (z - c * c / 2).exp()                     # e^{z - c^2/2}: unscaled factor of the scaled Bessel
            i0, i1 = z.bessel_i(0, scaled=True), _i1e(z)
            w = z * z / 4
            e = (-(c * c) / 2).exp()
            E = sc * i0
            dE = sc * (-c * i0 + rho * i1)
            # E'' = e^{-c^2/2} [(c^2 - 1 + rho^2) I0 - 2 c rho I1 - rho^2 I1(z)/z]
            d2E = sc * ((c * c - 1 + rho * rho) * i0 - 2 * c * rho * i1) - e * rho * rho * w.hypgeom_0f1(2) / 2
            out[nm] = (E, dE, d2E)
        Ea, dEa, d2Ea = out["a"]
        ER, dER, d2ER = out["R"]
        S = q * Ea + (1 - q) * ER
        return S, Ea, dEa, d2Ea, ER, dER, d2ER

    def L_qq(self, rho):
        rho = _node(rho)
        S, Ea, dEa, d2Ea, ER, dER, d2ER = self._parts(rho)
        Sq = Ea - ER
        return -Sq * Sq / (S * S)

    def L_qa(self, rho):
        rho = _node(rho)
        S, Ea, dEa, d2Ea, ER, dER, d2ER = self._parts(rho)
        return dEa / S - (Ea - ER) * self.qc * dEa / (S * S)

    def L_qR(self, rho):
        rho = _node(rho)
        S, Ea, dEa, d2Ea, ER, dER, d2ER = self._parts(rho)
        return -dER / S - (Ea - ER) * (1 - self.qc) * dER / (S * S)

    def L_aa(self, rho):
        rho = _node(rho)
        S, Ea, dEa, d2Ea, ER, dER, d2ER = self._parts(rho)
        Sa = self.qc * dEa
        return self.qc * d2Ea / S - Sa * Sa / (S * S)

    def L_RR(self, rho):
        rho = _node(rho)
        S, Ea, dEa, d2Ea, ER, dER, d2ER = self._parts(rho)
        SR = (1 - self.qc) * dER
        return (1 - self.qc) * d2ER / S - SR * SR / (S * S)

    def L_aR(self, rho):
        rho = _node(rho)
        S, Ea, dEa, d2Ea, ER, dER, d2ER = self._parts(rho)
        return -(self.qc * dEa) * ((1 - self.qc) * dER) / (S * S)

    def _Ea2a(self, rho):
        """E_a'/(2a) and its a-derivative, division-free:
        E_a'/(2a) = e^{-a^2/2}(-I0/2 + (rho^2/2) J),  (E_a'/(2a))' = a e^{-a^2/2}(I0/2 - rho^2 J + rho^4 K2/2)."""
        rho = _node(rho)
        a = self.ac
        z = a * rho
        w = z * z / 4
        e = (-(a * a) / 2).exp()
        I0, J, K2 = w.hypgeom_0f1(1), w.hypgeom_0f1(2) / 2, w.hypgeom_0f1(3) / 8
        return e * (-I0 / 2 + rho * rho * J / 2), a * e * (I0 / 2 - rho * rho * J + rho ** 4 * K2 / 2)

    def D2a_q(self, rho):
        rho = _node(rho)
        S, Ea, dEa, d2Ea, ER, dER, d2ER = self._parts(rho)
        f, _ = self._Ea2a(rho)
        return f / S - self.qc * f * (Ea - ER) / (S * S)

    def D2a_a(self, rho):
        rho = _node(rho)
        S, Ea, dEa, d2Ea, ER, dER, d2ER = self._parts(rho)
        f, df = self._Ea2a(rho)
        return self.qc * (df / S - f * self.qc * dEa / (S * S))

    def D2a_R(self, rho):
        rho = _node(rho)
        S, Ea, dEa, d2Ea, ER, dER, d2ER = self._parts(rho)
        f, _ = self._Ea2a(rho)
        return -self.qc * f * (1 - self.qc) * dER / (S * S)

    # --- kernels' r-derivatives (unscaled entire forms) ----------------------------------------------
    def _rk(self, rho, r):
        rho = _node(rho)
        z = r * rho
        w = z * z / 4
        e = (-(rho * rho + r * r) / 2).exp()
        return e, w.hypgeom_0f1(1), w.hypgeom_0f1(2) / 2, w.hypgeom_0f1(3) / 8, w.hypgeom_0f1(4) / 48

    def K0_rr(self, rho, r):
        rho = _node(rho)
        e, I0, J, K2, K3 = self._rk(rho, r)
        z = r * rho
        return rho * e * ((r * r - 1 + rho * rho) * I0 - 2 * r * rho * z * J - rho * rho * J)

    def Kpsi_r(self, rho, r):
        """d Kpsi / dr = r Kdpsi (since psi' = r (psi'/r))."""
        rho = _node(rho)
        return r * self.Kdpsi(rho, r)

    def Kdpsi_r(self, rho, r):
        """d Kdpsi / dr = r rho e^{-(rho^2+r^2)/2} [-I0 + 3 rho^2 J - 3 rho^4 K2 + rho^6 K3]."""
        rho = _node(rho)
        e, I0, J, K2, K3 = self._rk(rho, r)
        return r * rho * e * (-I0 + 3 * rho ** 2 * J - 3 * rho ** 4 * K2 + rho ** 6 * K3)

    # --- integrals with tails, and their mean-value enclosures on boxes ----------------------------
    def _direct(self, kern, lam, r):
        """-int kern(rho; r) lam(rho) d rho over the given (possibly ball) parameters, with the tail."""
        kf, kenv = KERNELS[kern]
        lf, lenv = LAMS[lam]
        rc = acb(r)
        P = pmul(kenv(self), lenv(self) if lam == "Lam" else [None if x is None else x * self.cq4 for x in lenv(self)])
        kw = {"rel_tol": arb(self.tol)} if self.tol is not None else {"rel_tol": arb(2) ** (-ctx.prec + 20)}
        if lam == "Lam":
            fn = lambda x, an: getattr(self, kf)(x, rc) * self.Lam(x, an)      # noqa: E731
        else:
            fn = lambda x, an: getattr(self, kf)(x, rc) * getattr(self, lf)(x)  # noqa: E731
        v = acb.integral(fn, 0, self.P, **kw).real
        if not arb(v.mid()).is_finite():
            v = arb(0, float("inf"))                         # indeterminate: every comparison fails
        return -(v + _tail(P, self.Rhi, self.u))

    def _direct_comb(self, kern, terms, r, node=None):
        """-int kern(rho; r) sum_k c_k lam_k(rho) d rho with the tail sum_k |c_k| tail_k, for derivatives lam_k
        of Lambda (not Lambda itself) and constant balls c_k, as one integral. The integrand encloses
        sum_k c_k lam_k at every parameter of the box, so the result encloses sum_k c_k int kern lam_k for every
        parameter of the box and every c_k in its ball; the width is that of a direct ball integral (no
        mean-value form), so it is used only where the result is multiplied by a small radius. node(x), if
        given, returns sum_k c_k lam_k(x) with shared subexpressions (the tail is still that of the terms)."""
        terms = tuple(terms)                     # traversed twice (review of 81cc64f, R3)
        if not terms:
            return arb(0)
        for lam, _ in terms:
            if lam == "Lam" or lam not in LAMS:
                raise ValueError(f"_direct_comb: {lam!r} is not a derivative of Lambda")
        kf, kenv = KERNELS[kern]
        rc = acb(r)
        fl = [(getattr(self, LAMS[lam][0]), acb(c)) for lam, c in terms]
        tail = arb(0)
        for lam, c in terms:
            P = pmul(kenv(self), [None if x is None else x * self.cq4 for x in LAMS[lam][1](self)])
            tail = tail + arb(arb(c).abs_upper()) * _tail(P, self.Rhi, self.u)
        kw = {"rel_tol": arb(self.tol)} if self.tol is not None else {"rel_tol": arb(2) ** (-ctx.prec + 20)}
        kfun = getattr(self, kf)

        def fn(x, an):
            if node is not None:
                return kfun(x, rc) * node(x)
            acc = fl[0][1] * fl[0][0](x)
            for f, c in fl[1:]:
                acc = acc + c * f(x)
            return kfun(x, rc) * acc
        v = acb.integral(fn, 0, self.P, **kw).real
        if not arb(v.mid()).is_finite():
            v = arb(0, float("inf"))                         # indeterminate: every comparison fails
        return -(v + tail)

    def _along_node(self, rho, dRc, dqc, umode):
        """[R' (1 - q) E_R' + q' (E_a - E_R) + q E_a'] / S at a node, with one evaluation of the Bessel functions
        of each ring and one denominator (review of 81cc64f, 6.2), in the normalized form of _nrm; in u-mode
        E_a'/(2a) in its division-free form replaces E_a'. Trusted internal callback of _direct_comb: it is the
        combination of the terms whose tails along_direct attaches."""
        rho = _node(rho)
        bR, cR, ba, t, D = self._nrm(rho)             # normalized form (review of 4a7ff44, 7.1)
        q = self.qc
        return (dRc * (1 - q) * (-self.Rc * bR + rho * cR) + dqc * (t * ba - bR) + q * t * self._Da(rho, ba, umode)) / D

    def along_direct(self, r, dR, dq, umode):
        """R' di_R + q' di_q + (di_a_2a if umode else di_a) at r, as one direct integral on the box (no mean-value
        form), with the tails of the three terms. Used in TR and in the B&B, where the result is multiplied by
        the step radius: its width still enters the bound, multiplied by eps (on the box of a = [0.0575, 0.05875]
        it was 1.1 to 14 times the mean-value width, below 1e-5 after the multiplication; a step with too little
        margin fails and is halved). The mean-value form of this term was 57% of a step (Hessian of Lambda)."""
        r = self._r(r)
        dRc, dqc = acb(dR), acb(dq)
        return self._direct_comb("K0", [("dRLam", dR), ("dqLam", dq), ("daLam_2a" if umode else "daLam", arb(1))], r,
                                 node=lambda x: self._along_node(x, dRc, dqc, umode))

    def _Q(self, kern, lam, c, r):
        """Q = c(r) - int kern lam. On a point: direct. On a box (parameters or r balls): the mean-value form
        Q(center) + dQ/dr (box) (r - r_c) + sum_k dQ/dtheta_k (box) (theta_k - theta_k,c), whose excess width over
        the true range of Q on the box is second order in the radii, above the quadrature and rounding floor (a
        direct ball integral does not see the cancellations along rho and is far wider)."""
        r = arb(r)
        c0, c1 = C_TERMS[c]
        if self.point and r.rad().is_zero():
            return c0(r) + self._direct(kern, lam, r)
        ctr = Mix2(arb(self.R.mid()), arb(self.a.mid()), arb(self.q.mid()), validated=False)
        rc = arb(r.mid())
        val = c0(rc) + ctr._direct(kern, lam, rc)
        if not r.rad().is_zero():
            kr = KERN_R[kern]
            val = val + (c1(r) + self._direct(kr, lam, r)) * (r - rc)
        # one integral per parameter, multiplied by the displacement afterwards (review of 81cc64f, R1): a fused
        # integrand kern * sum_k (theta_k - theta_k,c) d_k lam would integrate the ball coefficients node by node,
        # with a width of order |theta - theta_c| int |kern d_k lam| instead of |int kern d_k lam| plus second-order
        # terms, and it saved little time
        for nm, th in (("R", self.R), ("a", self.a), ("q", self.q)):
            if not th.rad().is_zero():
                val = val + self._direct(kern, LAM_D[lam][nm], r) * (th - arb(th.mid()))
        return val

    def _r(self, r):
        r = arb(r)
        if not (r.is_finite() and arb(r.lower()) >= arb("-1e-8") and arb(r.upper()) <= self.Rhi):
            raise ValueError(f"evaluation radius outside [0, R]: {r.str(5)}")
        return r

    def i(self, r):
        return self._Q("K0", "Lam", "i", self._r(r))

    def di_r(self, r):
        """g'(r) = d i / dr."""
        return self._Q("K0_r", "Lam", "r", self._r(r))

    def di_q(self, r):
        return self._Q("K0", "dqLam", "0", self._r(r))

    def di_a(self, r):
        return self._Q("K0", "daLam", "0", self._r(r))

    def di_a_2a(self, r):
        return self._Q("K0", "daLam_2a", "0", self._r(r))

    def di_R(self, r):
        return self._Q("K0", "dRLam", "0", self._r(r))

    def psi(self, r):
        return self._Q("Kpsi", "Lam", "1", self._r(r))

    def dpsi_r(self, r):
        """psi'(r)/r."""
        return self._Q("Kdpsi", "Lam", "0", self._r(r))

    def psi_q(self, r):
        return self._Q("Kpsi", "dqLam", "0", self._r(r))

    def psi_a(self, r):
        return self._Q("Kpsi", "daLam", "0", self._r(r))

    def psi_a_2a(self, r):
        return self._Q("Kpsi", "daLam_2a", "0", self._r(r))

    def psi_R(self, r):
        return self._Q("Kpsi", "dRLam", "0", self._r(r))


# --- tables for the integrals: kernels and Lambda-terms with their tail envelopes (polynomials in rho, valid
# for rho >= R + u >= r + u, with e^{-(rho^2+r^2)/2} I0(r rho) <= e^{-(rho - r)^2/2}, I1(z)/z <= I0/2,
# I2/z^2 <= I0/8, I3/z^3 <= I0/48, and on the tail E_a <= E_R, E_R >= 1 (checked in Mix2))
def _R(m):
    return m.Rhi


KERNELS = {
    "K0": ("K0", lambda m: [None, 1]),
    "K0_r": ("K0_r", lambda m: [None, None, 2]),
    "K0_rr": ("K0_rr", lambda m: [None, _R(m) ** 2 + 1, 2 * _R(m), arb(3) / 2]),
    "Kpsi": ("Kpsi", lambda m: [None, 1, None, arb(1) / 2]),
    "Kpsi_r": ("Kpsi_r", lambda m: [None, _R(m), None, _R(m), None, _R(m) / 8]),
    "Kdpsi": ("Kdpsi", lambda m: [None, 1, None, 1, None, arb(1) / 8]),
    "Kdpsi_r": ("Kdpsi_r", lambda m: [None, _R(m), None, 3 * _R(m) / 2, None, 3 * _R(m) / 8, None, _R(m) / 48]),
}
KERN_R = {"K0": "K0_r", "K0_r": "K0_rr", "Kpsi": "Kpsi_r", "Kdpsi": "Kdpsi_r"}
C_TERMS = {
    "i": (lambda r: r * r / 2, lambda r: r),
    "r": (lambda r: r, lambda r: arb(1)),
    "1": (lambda r: arb(1), lambda r: arb(0)),
    "0": (lambda r: arb(0), lambda r: arb(0)),
}


def _iq(m):
    return m.inv1mq


def _env_hess_aa(m):
    R, iq = _R(m), _iq(m)
    return padd([x * iq for x in [R * R + 1, 2 * R, arb(3) / 2]], pmul([R, 1], [R, 1]))


LAMS = {
    "Lam": (None, lambda m: [m.Lb, _R(m)]),
    "dqLam": ("dqLam", lambda m: [_iq(m)]),
    "daLam": ("daLam", lambda m: [_R(m), 1]),
    "dRLam": ("dRLam", lambda m: [_R(m), 1]),
    "daLam_2a": ("daLam_2a", lambda m: [arb(1) / 2, None, arb(1) / 4]),
    "L_qq": ("L_qq", lambda m: [_iq(m) ** 2]),
    "L_qa": ("L_qa", lambda m: [2 * _R(m) * _iq(m), 2 * _iq(m)]),
    "L_qR": ("L_qR", lambda m: [2 * _R(m) * _iq(m), 2 * _iq(m)]),
    "L_aa": ("L_aa", _env_hess_aa),
    "L_RR": ("L_RR", lambda m: padd([_R(m) ** 2 + 1, 2 * _R(m), arb(3) / 2], pmul([_R(m), 1], [_R(m), 1]))),
    "L_aR": ("L_aR", lambda m: pmul([_R(m), 1], [_R(m), 1])),
    "D2a_q": ("D2a_q", lambda m: [x * _iq(m) * (1 + _iq(m)) for x in [arb(1) / 2, arb(0), arb(1) / 4]]),
    "D2a_a": ("D2a_a", lambda m: padd([x * _iq(m) for x in [_R(m) / 2, arb(0), _R(m) / 2, arb(0), _R(m) / 16]],
                                       pmul([x * _iq(m) for x in [arb(1) / 2, arb(0), arb(1) / 4]], [_R(m), 1]))),
    "D2a_R": ("D2a_R", lambda m: pmul([x * _iq(m) for x in [arb(1) / 2, arb(0), arb(1) / 4]], [_R(m), 1])),
}
LAM_D = {
    "Lam": {"q": "dqLam", "a": "daLam", "R": "dRLam"},
    "dqLam": {"q": "L_qq", "a": "L_qa", "R": "L_qR"},
    "daLam": {"q": "L_qa", "a": "L_aa", "R": "L_aR"},
    "dRLam": {"q": "L_qR", "a": "L_aR", "R": "L_RR"},
    "daLam_2a": {"q": "D2a_q", "a": "D2a_a", "R": "D2a_R"},
}


# --- equations ----------------------------------------------------------------------------------
def E_vec(m):
    return [m.i(m.a) - m.i(m.R), m.psi(m.a)]


def J_mat(m):
    """d(E1, E2)/d(R, q) at fixed a (the evaluation point R moves with R)."""
    a, R = m.a, m.R
    J11 = m.di_R(a) - m.di_r(R) - m.di_R(R)
    J12 = m.di_q(a) - m.di_q(R)
    J21 = m.psi_R(a)
    J22 = m.psi_q(a)
    return [[J11, J12], [J21, J22]]


def Epar_vec(m, umode=False):
    """d(E1, E2)/da at fixed (R, q) (the evaluation point a moves with a); with umode, d/du (u = a^2),
    division-free: d i(a)/dr / (2a) = psi(a)/2 and d psi(a)/dr / (2a) = (psi'(a)/a)/2."""
    a, R = m.a, m.R
    if umode:
        e1 = m.psi(a) / 2 + m.di_a_2a(a) - m.di_a_2a(R)
        e2 = m.dpsi_r(a) / 2 + m.psi_a_2a(a)
    else:
        e1 = m.di_r(a) + m.di_a(a) - m.di_a(R)
        e2 = a * m.dpsi_r(a) + m.psi_a(a)
    return [e1, e2]


def z_point(a, zguess):
    """Enclosure of z(a) = (R, q) at an exact a (Newton, then 2-D Krawczyk), and z'(a) (midpoint)."""
    a = arb(a)
    z = [arb(x) for x in zguess]
    for _ in range(40):
        m = Mix2(z[0], a, z[1], validated=False)
        st = mv(inv(mid(J_mat(m))), E_vec(m))
        z = [arb((z[k] - st[k]).mid()) for k in range(N)]
        if max(abs(float(x.mid())) for x in st) < 2.0 ** (-ctx.prec + 12):
            break
    r = arb(2) ** (-ctx.prec + 34)
    Zb = [arb(x, r) for x in z]
    m = Mix2(z[0], a, z[1])
    Y = inv(mid(J_mat(m)))
    YJ = mm(Y, J_mat(Mix2(Zb[0], a, Zb[1])))
    corr = mv([[(1 if i == j else 0) - YJ[i][j] for j in range(N)] for i in range(N)], [Zb[k] - z[k] for k in range(N)])
    YE = mv(Y, E_vec(m))
    K = [z[k] - YE[k] + corr[k] for k in range(N)]
    for k in range(N):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise RuntimeError(f"point Krawczyk failed at a = {a}")
    Dp = mv(Y, Epar_vec(m))
    return K, [-float(x.mid()) for x in Dp]


def branch_box(lo, hi, zguess, grow=1.5, umode=False):
    """Parametric Krawczyk on the parameter ball [lo, hi] (a, or u = a^2 if umode)."""
    pb = hull(lo, hi)
    pm = arb(pb.mid())
    eps = arb(pb.rad())
    E_ = sym(eps)
    if umode:
        ab = hull(arb(lo).sqrt(), arb(hi).sqrt())
        am = pm.sqrt()
    else:
        ab, am = pb, pm
    Zm, Dpt = z_point(am, zguess)
    if umode:
        mz = Mix2(Zm[0], am, Zm[1])
        Dpt = [-float(x.mid()) for x in mv(inv(mid(J_mat(mz))), Epar_vec(mz, True))]
    zc = [arb(x.mid()) for x in Zm]
    dmax = max(abs(d) for d in Dpt)
    tiny = arb(2) ** (-ctx.prec + 34)
    Zb = [arb(zc[k], arb(max(abs(Dpt[k]), 0.1 * dmax) * grow) * eps + tiny) for k in range(N)]
    Ec = E_vec(Mix2(zc[0], am, zc[1]))
    Epc = Epar_vec(Mix2(zc[0], ab, zc[1]), umode)
    JB = J_mat(Mix2(Zb[0], ab, Zb[1]))
    Y = [[arb(x.mid()) for x in row] for row in inv(mid(JB))]
    YJ = mm(Y, JB)
    I_YJ = [[(1 if i == j else 0) - YJ[i][j] for j in range(N)] for i in range(N)]
    YEc, YEp = mv(Y, Ec), mv(Y, Epc)
    corr = mv(I_YJ, [Zb[k] - zc[k] for k in range(N)])
    K = [zc[k] - (YEc[k] + YEp[k] * E_) + corr[k] for k in range(N)]
    for k in range(N):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise StepFail(f"parametric Krawczyk failed (component {k})")
    if not (K[1] > 0 and K[1] < 1 and arb(ab.upper()) < K[0]):
        raise StepFail("solution box outside the admissible region")
    mK = Mix2(K[0], ab, K[1])
    D = solve_lin(J_mat(mK), [-e for e in Epar_vec(mK, umode)])
    # branch identity: the root at the right end of the ball is in this box
    Zhi, _ = z_point(arb(hi).sqrt() if umode else arb(hi), zc)
    if not all(K[k].contains(Zhi[k]) for k in range(N)):
        raise StepFail("end-point root not inside the solution box")
    return {"ab": ab, "am": am, "eps": eps, "Zm": Zm, "K": K, "D": D, "mK": mK, "Zhi": Zhi}


def scan_pieces(fn, x0, x1, w, ok, cap=200):
    x = x0
    direction = 1 if x1 > x0 else -1
    for _ in range(cap):
        nx = x + direction * w
        if (direction > 0 and nx > x1) or (direction < 0 and nx < x1):
            nx = x1
        if nx == x:
            break
        if not ok(fn(hull(arb(min(x, nx)), arb(max(x, nx))))):
            break
        x = nx
    return x


def step(lo, hi, zguess, g0_root=None, umode=False, wp=0.02, reach=0.4):
    """Certify the two-ring KKT conditions on the ball [lo, hi] of a (u = a^2 if umode). Conditional
    (g0_root = upper bound of the root a(R4) of G0 = g(0)): g(0) <= 0 holds only for a <= a(R4)."""
    t0 = time.perf_counter()
    lo, hi = arb(lo), arb(hi)
    bb = None
    # retries with a wider box: when the wrapping of the parameter derivative over the ball uses up the margin
    # of the tight box, a wider one often passes and saves halving the step (cf. the bracket of the {0, R} range)
    for grow in (1.5, 3.0, 5.0):
        try:
            bb = branch_box(lo, hi, zguess, grow, umode)
            break
        except StepFail as e:
            last = e
    if bb is None:
        raise last
    ab, am, eps, Zm, K, D, mK = bb["ab"], bb["am"], bb["eps"], bb["Zm"], bb["K"], bb["D"], bb["mK"]
    E_ = sym(eps)
    Rb, qb = K
    Rlo_, Rhi_ = arb(Rb.lower()), arb(Rb.upper())
    info = {"mode": "u" if umode else "a", "lo": float(lo), "hi": float(hi), "lo_exact": lo.str(30), "hi_exact": hi.str(30),
            "R_lo": float(Rlo_), "R_hi": float(Rhi_), "z_mid": [float(x.mid()) for x in Zm],
            "D_mid": [float(x.mid()) for x in D], "K_box": [x.str(30, radius=True) for x in K], "K_iv": [exact_interval(x) for x in K],
            "Zhi_box": [x.str(30, radius=True) for x in bb["Zhi"]],
            "claim": "all parameters in the ball" if g0_root is None else "only a <= a(R4)"}
    mM = Mix2(Zm[0], am, Zm[1])
    C0 = mM.i(Zm[0])

    # near R
    dgR = mK.di_r(Rb)
    if not dgR > 0:
        raise StepFail(f"g'(R) not > 0: {dgR.str(5)}")
    M2 = M2_bound(Rb)
    deltaR = arb(dgR.lower()) / M2 * arb("0.9")

    # coefficients of d/dparam i(r) along the branch at fixed r: R' di_R + q' di_q + (di_a or di_a_2a)
    dR_, dq_ = D

    def along(m, r):
        # one direct integral (speed-up, 2026-11-26): along is multiplied by the step radius in TR and in the B&B
        return m.along_direct(r, dR_, dq_, umode)

    TR = dR_ * dgR + along(mK, Rb)                           # d i(R)/dparam (evaluation point moves with R)

    # inner region: u-Hermite (psi'/r < 0 on [0, d], d >= a) or local concavity + B&B
    dH = scan_pieces(lambda X: mK.dpsi_r(X), 0.0, min(0.9 * float(ab.lower()) + reach, 0.9 * float(Rlo_)), wp,
                     lambda v: v < 0)
    hermite = bool(arb(dH) >= arb(ab.upper()))

    def g2_rel(U):                                           # g''(a + U) = psi + r^2 psi'/r
        r = ab + U
        return mK.psi(r) + r * r * mK.dpsi_r(r)

    uR = scan_pieces(g2_rel, 0.0, reach, wp / 2, lambda v: v < 0)
    segs = []
    if hermite:
        inner = "u-hermite"
        s_lo = arb((arb(dH) / Rhi_).lower())
        if uR > 0:
            s2 = arb(((ab + arb(uR)) / Rb).lower())
            s_lo = s2 if s2 > s_lo else s_lo
    else:
        uL = scan_pieces(g2_rel, 0.0, -float(ab.lower()), wp / 2, lambda v: v < 0)
        if not (uR > 0 and uL < 0):
            raise StepFail(f"no local concavity around a (uL {uL:.3f}, uR {uR:.3f})")
        inner = "local"
        x0 = 0.0
        if g0_root is not None:
            # a <= a(R4) only: g(0) <= 0, and g' < 0 on (0, x0] (psi < 0) gives g < 0 there
            x0 = scan_pieces(lambda X: mK.psi(X), 0.0, float(ab.lower()) / 2, wp / 2, lambda v: v < 0)
            inner = "local+origin"
        s_a = arb(0) if x0 == 0.0 else arb((arb(x0) / Rhi_).lower())
        s_b = arb(((ab + arb(uL)) / Rb).upper())
        if s_a < s_b:
            segs.append((s_a, s_b))
        s_lo = arb(((ab + arb(uR)) / Rb).lower())
        info["uL"] = uL
    s_hi = arb((1 - deltaR / Rhi_).upper())
    if not s_lo < s_hi:
        raise StepFail("regions overlap unexpectedly")
    segs.append((s_lo, s_hi))

    # branch-and-bound in sigma
    curv = Rhi_ ** 2 * M2
    Rm = Zm[0]
    boxes = 0
    stack = list(segs)
    while stack:
        a_, b_ = stack.pop()
        sm = arb(((a_ + b_) / 2).mid())
        rho = arb(max(((b_ - a_) / 2).upper(), (sm - a_).upper(), (b_ - sm).upper()))
        Gm = mM.i(sm * Rm) - C0
        xb = sm * Rb
        dgx = mK.di_r(xb)
        Ts = sm * dR_ * dgx + along(mK, xb) - TR
        G = Gm + Ts * E_
        U = G + abs(Rb * dgx) * rho + curv * rho * rho / 2
        boxes += 1
        if U < 0:
            continue
        if boxes > 4000 or not (G < 0):
            raise StepFail(f"B&B failed at sigma in [{float(a_):.4f}, {float(b_):.4f}], G = {G.str(5)}, boxes {boxes}")
        stack += [(a_, arb(sm)), (arb(sm), b_)]
    info.update(inner=inner, dH=dH, uR=uR, deltaR=float(deltaR), boxes=boxes, time=time.perf_counter() - t0)
    return info


# --- R4: G0 = g(0) = 0 along the branch ---------------------------------------------------------
def G0_point(a, zguess):
    a = arb(a)
    Zm, Dpt = z_point(a, zguess)
    m = Mix2(Zm[0], a, Zm[1])
    D = [arb(Dpt[0]), arb(Dpt[1])]
    G = m.i(arb(0)) - m.i(Zm[0])
    dG = (D[0] * m.di_R(arb(0)) + D[1] * m.di_q(arb(0)) + m.di_a(arb(0))
          - (D[0] * m.di_r(Zm[0]) + D[0] * m.di_R(Zm[0]) + D[1] * m.di_q(Zm[0]) + m.di_a(Zm[0])))
    return G, dG, Zm


def R4_candidate(a, zguess):
    a = arb(a)
    for _ in range(30):
        G, dG, Zm = G0_point(a, zguess)
        st = (G / dG).mid()
        a = arb((a - st).mid())
        zguess = [arb(x.mid()) for x in Zm]
        if abs(float(st)) < 2.0 ** (-ctx.prec + 14):
            break
    return a, zguess


def R4_krawczyk(astar, r, zguess):
    astar, r = arb(astar), arb(r)
    X = arb(astar, r)
    G, dGm, _ = G0_point(astar, zguess)
    bb = branch_box(arb(X.lower()), arb(X.upper()), zguess, 3.0)
    K, D, mK = bb["K"], bb["D"], bb["mK"]
    z0 = arb(0)
    dGX = (D[0] * (mK.di_R(z0) - mK.di_r(K[0]) - mK.di_R(K[0])) + D[1] * (mK.di_q(z0) - mK.di_q(K[0]))
           + (mK.di_a(z0) - mK.di_a(K[0])))
    Y = 1 / arb(dGm.mid())
    KX = astar - Y * G + (1 - Y * dGX) * (X - astar)
    proved = KX.lower() > X.lower() and KX.upper() < X.upper()
    return proved, KX, dGX, bb, mK.psi(z0)


def identity_checks(steps, a_switch, Xbox=None, Z0=None):
    """As in four_point_continuation.identity_checks: consecutive boxes contain the same root at the shared end
    point; the root at a_switch is in the u-step and the a-step that contain it; the last step is in the R4 box.
    Z0 (review of 19c78bb, finding 1): the enclosure of the root at a = 0 that was compared with the R3 certificate
    must lie in the box of the first u-step, which starts at u = 0, so that the continued branch starts at the
    certified R3 (the system at a = 0 is the same, (i(0) - i(R), psi(0)) = (F, H), and its root is unique in the
    validated box of that step)."""
    old = ctx.prec
    ctx.prec = 200
    try:
        n = 0
        if Z0 is not None:
            u0 = [s_ for s_ in steps if s_["mode"] == "u"][0]
            require(arb(u0["lo_exact"]).is_zero(), "the first u-step starts at u = 0")
            K0 = [IV(v) for v in u0["K_iv"]]
            require(all(K0[k].contains(Z0[k]) for k in range(N)), "the root at a = 0 (R3) lies in the first u-step box")
            n += 1
        for mode in ("u", "a"):
            ss = [s_ for s_ in steps if s_["mode"] == mode]
            for x, y in zip(ss[:-1], ss[1:]):
                require(x["hi_exact"] == y["lo_exact"], f"{mode}-steps not contiguous")
                Kn, Zh = [IV(v) for v in y["K_iv"]], [arb(v) for v in x["Zhi_box"]]
                require(all(Kn[k].contains(Zh[k]) for k in range(N)), f"branch identity fails at {mode} = {x['hi_exact']}")
                n += 1
        us = [s_ for s_ in steps if s_["mode"] == "u"]
        as_ = [s_ for s_ in steps if s_["mode"] == "a"]
        u_sw = arb(a_switch) ** 2
        # serialized end points are decimal balls around exact dyadic end points: a ball containing u_sw counts as reaching
        # it (review of fbf91b8, N1)
        lo_ok = lambda e: arb(e).contains(u_sw) or arb(e) < u_sw          # noqa: E731
        hi_ok = lambda e: arb(e).contains(u_sw) or arb(e) > u_sw          # noqa: E731
        su = [s_ for s_ in us if lo_ok(s_["lo_exact"]) and hi_ok(s_["hi_exact"])]
        require(su and arb(as_[0]["lo_exact"]).contains(arb(a_switch)), "a u-step contains a_switch")
        ctx.prec = 80
        Zsw, _ = z_point(arb(a_switch), [arb(v) for v in as_[0]["z_mid"]])
        ctx.prec = 200
        for s_ in (su[-1], as_[0]):
            Kb = [IV(v) for v in s_["K_iv"]]
            require(all(Kb[k].contains(Zsw[k]) for k in range(N)), "branch identity at the u-a switch")
        if Xbox is not None:
            Zl = [arb(v) for v in steps[-1]["Zhi_box"]]
            require(all(Xbox[k].contains(Zl[k]) for k in range(N)), "branch identity with the R4 Krawczyk box")
        return n
    finally:
        ctx.prec = old


def chunk_worker(task):
    """Continuation over one chunk [lo, hi] (exact doubles) of the parameter (u or a), in a separate process.
    Accepted steps are appended to <log>.jsonl as soon as they are accepted."""
    import json
    k, mode, lo, hi, guess, root_up, w0, logpath = task
    umode = mode == "u"
    ctx.prec = 80
    par, end = arb(lo), arb(hi)
    zg = [arb(g) for g in guess]
    root = None if root_up is None else arb(root_up)
    w = w0 if w0 else (1e-6 if umode else 2e-3)            # initial step width (halved on failure, x1.3 on success)
    if not (isinstance(w, float) and math.isfinite(w) and w > 0):
        raise ValueError(f"chunk {k}: initial width must be a finite positive float, got {w!r}")
    steps, fails = [], 0
    t0 = time.perf_counter()
    jl = open(logpath + ".jsonl", "w")
    with open(logpath, "w") as fh:
        while par < end:
            rem = _f_up(end - par)                         # the trial is never longer than what is left, so that
            if w > rem:                                    # a failure halves the interval actually tried (review of
                w = rem                                    # 37e19d6)
            ph = par + arb(w)
            if ph > end:
                ph = end
            try:
                info = step(par, ph, zg, g0_root=root, umode=umode)
            except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                fh.write(f"fail {mode} [{float(par):.9e}, +{w:.2e}]: {e}\n")
                fh.flush()
                fails += 1
                w /= 2
                if w < 1e-11:
                    jl.close()
                    return {"k": k, "ok": False, "steps": steps, "fails": fails,
                            "msg": f"step size below 1e-11 at {float(par):.9e}"}
                continue
            if steps and not box_contains(info["K_iv"], [arb(v) for v in steps[-1]["Zhi_box"]]):
                # branch identity at the shared end point, on the exact box of this step (review F02)
                jl.close()
                return {"k": k, "ok": False, "steps": steps, "fails": fails,
                        "msg": f"branch identity fails at {steps[-1]['hi_exact']}"}
            info["chunk"], info["index"] = k, len(steps)
            steps.append(info)
            jl.write(json.dumps(info, allow_nan=False) + "\n")
            jl.flush()
            fh.write(f"ok {mode} [{info['lo']:.9e}, {info['hi']:.9e}] R [{info['R_lo']:.6f}, {info['R_hi']:.6f}] "
                     f"{info['inner']} boxes {info['boxes']} {info['time']:.1f}s\n")
            fh.flush()
            par = ph
            hw = (info["hi"] - info["lo"]) / 2
            zg = [arb(info["z_mid"][j] + info["D_mid"][j] * hw) for j in range(N)]
            w = w * 1.3
    jl.close()
    ok = bool(par >= end) and par == end
    return {"k": k, "ok": ok, "steps": steps, "fails": fails, "time": time.perf_counter() - t0,
            "msg": "" if ok else "did not reach the end"}


def z_newton(a, zguess, its=40):
    """Nonvalidated Newton iterations for z(a) = (R, q) (midpoints only, no Krawczyk test): starting guesses
    only; every claim is validated by the worker steps (review of 37e19d6, 7.3)."""
    a = arb(a)
    z = [arb(x) for x in zguess]
    for _ in range(its):
        m = Mix2(z[0], a, z[1], validated=False)
        st = mv(inv(mid(J_mat(m))), E_vec(m))
        z = [arb((z[k] - st[k]).mid()) for k in range(N)]
        if max(abs(float(x.mid())) for x in st) < 2.0 ** (-ctx.prec + 12):
            break
    return z


def _guesses(edges, z0, start=0.0, h=0.1):
    """Floating-point guesses of (R, q) at the chunk starts (nonvalidated Newton solves marching in a)."""
    out = []
    z = [arb(v) for v in z0]
    prev = start
    for e in edges:
        if e != prev:
            n = max(1, math.ceil(abs(e - prev) / h))
            for j in range(1, n + 1):
                z = z_newton(arb(prev + (e - prev) * j / n), z)
        out.append([float(v) for v in z])
        prev = e
    return out


def read_R3_prerequisite():
    """The R3 certificate quadrature_two_point.txt (review of 19c78bb, finding 3): the producer's own header and
    final record (the first and last lines; a nested "status" of an upstream prerequisite does not count), the
    R3 and p0(R3) lines. None if the file is missing. No claims here; main checks the content."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "quadrature_two_point.txt")
    if not os.path.exists(path):
        return None
    raw = open(path, "rb").read()
    lines = raw.decode().rstrip().splitlines()
    head = json.loads(lines[0][2:]) if lines and lines[0].startswith("# {") else {}
    last = json.loads(lines[-1][2:]) if lines and lines[-1].startswith("# {") else {}
    return {"header": head, "final": last, "sha256": hashlib.sha256(raw).hexdigest(),
            "R3": [l_.split(" in ", 1)[1].split("  (")[0].strip() for l_ in lines if l_.startswith("R3 in ")],
            "p0": [l_.split(" in ", 1)[1].strip() for l_ in lines if l_.startswith("p0(R3) in ")]}


def main(quick=False, a_switch=0.05, workers=12, n_a=24, n_u=1, w_u=None, w_a=None):
    import multiprocessing as mp
    if not (isinstance(workers, int) and workers >= 1 and isinstance(n_a, int) and n_a >= 1
            and isinstance(n_u, int) and n_u >= 1 and 0 < a_switch < 0.5
            and all(w_ is None or (isinstance(w_, float) and math.isfinite(w_) and w_ > 0) for w_ in (w_u, w_a))):
        raise ValueError(f"invalid options: workers {workers!r}, n_a {n_a!r}, n_u {n_u!r}, a_switch {a_switch!r}, "
                         f"w_u {w_u!r}, w_a {w_a!r}")
    if quick and not a_switch < QUICK_A_END:
        raise ValueError(f"quick mode: a_switch {a_switch!r} must be below the end of the quick range, {QUICK_A_END}")
    name = "quadrature_two_ring" + ("_quick" if quick else "")
    pre = read_R3_prerequisite()
    extra = {"workers": workers, "controls": {"a_switch": a_switch, "n_u": n_u, "n_a": n_a, "w_u": w_u, "w_a": w_a,
                                              "quick": quick}}
    if pre is not None:
        extra["prerequisite_R3"] = {"file": "quadrature_two_point.txt", "sha256": pre["sha256"],
                                    "producer": {k: pre["header"].get(k) for k in
                                                 ("name", "started", "prec_bits", "sources_sha256", "run_id")},
                                    "final": pre["final"]}
    run = RunLog(name, ["quadrature_two_ring.py", "quadrature_two_point.py", "five_point_continuation.py", "certio.py"], 80,
                 extra=extra)
    ok = False
    summary = {}
    try:
        T0 = time.perf_counter()
        ctx.prec = 80
        z0 = [arb(R3_GUESS), arb(P3_GUESS)]                  # a = 0: the input {0, R} at R3
        Zs, _ = z_point(arb(0), z0)
        run.say(f"a = 0: R = {Zs[0].str(20)}, q = {Zs[1].str(15)} (the input {{0, R}} at R3)")
        # review F05: the start is the R3 of the preceding certificate. At a = 0 the system is F = 0, H = 0, which
        # defines R3 and p0(R3); its root is unique in the point Krawczyk box, so it is the certified R3 if the
        # certified enclosures lie in that box.
        if pre is not None:
            hd, fin = pre["header"], pre["final"]
            require(hd.get("name") == "quadrature_two_point", "the R3 prerequisite is a quadrature_two_point run")
            require(fin.get("status") == "complete", "the R3 certificate is complete (its own final record)")
            ids = (hd.get("run_id"), fin.get("run_id"))
            require(isinstance(ids[0], str) and ids[0] != "" and ids[0] == ids[1],
                    "the header and the final record of the R3 certificate share their run_id")
            require(len(pre["R3"]) == 1 and len(pre["p0"]) == 1, "one R3 line and one p0(R3) line")
            require(fin.get("R3") == pre["R3"][0] and fin.get("p0_R3") == pre["p0"][0],
                    "the final record repeats R3 and p0(R3)")
            R3c, p3c = arb(pre["R3"][0]), arb(pre["p0"][0])
            require(Zs[0].contains(R3c) and Zs[1].contains(p3c), "the start at a = 0 is the certified R3")
            summary.update(R3_certificate=pre["sha256"])
            run.say(f"  the certified R3 {R3c.str(20)} and p0(R3) {p3c.str(15)} lie in the box of the start")
        else:
            require(quick, "the R3 certificate quadrature_two_point.txt is missing")
        root_up = Xbox = None
        if quick:
            a_cond, a_end = None, QUICK_A_END
        else:
            astar, zs = R4_candidate(arb(Z4_GUESS[0]), [arb(R4_GUESS), arb(Z4_GUESS[1])])
            run.say(f"R4 candidate: a* = {astar.str(18)}, R = {zs[0].str(15)}, q = {zs[1].str(12)}")
            rw = None
            for r in (1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5):
                try:
                    proved, KXr, dGX, bbX, H = R4_krawczyk(astar, r, zs)
                except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                    run.say(f"  Krawczyk on G0, r = {r:.0e}: inconclusive ({e})")
                    continue
                run.say(f"  Krawczyk on G0, r = {r:.0e}: {proved}, G0'(X) in [{float(dGX.lower()):.5f}, {float(dGX.upper()):.5f}]")
                if proved:
                    rw, KX, Xbox = r, KXr, bbX["K"]
                    require(bbX["D"][0] > 0, "R'(a) > 0 on the Krawczyk ball")
                    require(H < 0, "g''(0) < 0 on the Krawczyk ball (the new point appears at the origin)")
                    break
            require(rw is not None, "R4 Krawczyk test failed for all radii")
            X = arb(astar, rw)
            Gl, _, Zl = G0_point(arb(X.lower()), zs)
            Gr, _, Zr = G0_point(arb(X.upper()), zs)
            require(all(Xbox[k].contains(Zl[k]) and Xbox[k].contains(Zr[k]) for k in range(N)),
                    "sign checks on the branch of the Krawczyk box")
            require(Gl < 0 and Gr > 0, "G0 signs at the ends of the Krawczyk ball")
            ctx.prec = 128
            a128, zs128 = R4_candidate(astar, zs)
            proved = False
            for k in (95, 90, 80):
                try:
                    proved, K4, _, bb4, H4 = R4_krawczyk(a128, arb(2) ** -k, zs128)
                except (StepFail, ZeroDivisionError, RuntimeError, ValueError):
                    proved = False
                if proved:
                    break
            require(proved, "128-bit Krawczyk test for a(R4)")
            require(K4.lower() > X.lower() and K4.upper() < X.upper(), "128-bit enclosure inside X")
            Z128, _ = z_point(arb(K4.mid()), zs128)
            require(all(Xbox[k].contains(Z128[k]) for k in range(N)), "128-bit branch inside the 80-bit Krawczyk box")
            run.say(f"a(R4) in {K4.str(30, radius=True)}")
            run.say(f"R4 in {bb4['K'][0].str(30, radius=True)}  (total SNR {10 * math.log10(float(bb4['K'][0]) ** 2 / 2):.4f} dB)")
            run.say(f"q(R4) in {bb4['K'][1].str(25, radius=True)}; g''(0) in {H4.str(8, radius=True)} < 0")
            summary.update(R4=bb4["K"][0].str(30, radius=True), a_R4=K4.str(30, radius=True))
            ctx.prec = 80
            # the conditional steps use g(0) <= 0, which follows from the uniqueness of the root of G0 in X and
            # G0(X.lower) < 0 only inside X: they start at or above X.lower (rounded up; as in the five-point
            # driver), and the unconditional steps, which prove g(0) < 0 directly, reach a_cond
            a_cond = _f_up(X.lower())
            require(a_switch < a_cond, "a_switch lies before the conditional range")
            root_up = _f_up(K4.upper())                      # conditional steps end just above a(R4)
            require(arb(a_cond) < arb(K4.lower()) and arb(root_up) <= arb(X.upper()),
                    "the conditional range starts inside X, below a(R4), and ends inside X")
            a_end = root_up
            summary.update(X=X.str(30, radius=True), Xbox=[exact_interval(x) for x in Xbox], a_cond=a_cond,
                           root_up=root_up)
        u_end = _f_up(arb(a_switch) ** 2)
        top = a_end if quick else a_cond
        edges = [a_switch + (top - a_switch) * j / n_a for j in range(n_a + 1)]
        edges[0], edges[-1] = a_switch, top
        gz = _guesses(edges[:-1] + ([] if quick else [a_cond]), [float(x.mid()) for x in Zs])
        # the u-phase in n_u chunks of equal length in u (it was one serial chunk), with guesses at a = sqrt(u)
        u_edges = [u_end * j / n_u for j in range(n_u + 1)]
        u_edges[0], u_edges[-1] = 0.0, u_end
        gu = _guesses([math.sqrt(e) for e in u_edges[:-1]], [float(x.mid()) for x in Zs])
        tasks = []
        for j in range(n_u):
            # default initial width: the whole u-chunk (one step covered [0, 2.5e-3] in the width tests); a failure
            # halves the interval actually tried
            wu = w_u if w_u is not None else float(u_edges[j + 1] - u_edges[j])
            tasks.append((len(tasks), "u", u_edges[j], u_edges[j + 1], gu[j], None, wu, f"{name}_chunk{len(tasks):03d}.partial.log"))
        for j in range(n_a):
            tasks.append((len(tasks), "a", edges[j], edges[j + 1], gz[j], None, w_a, f"{name}_chunk{len(tasks):03d}.partial.log"))
        if not quick:
            tasks.append((len(tasks), "a", a_cond, root_up, gz[-1], root_up, w_a, f"{name}_chunk{len(tasks):03d}.partial.log"))
        here = os.path.dirname(os.path.abspath(__file__))
        tasks = [t[:-1] + (os.path.join(here, t[-1]),) for t in tasks]
        run.say(f"u-phase [0, {u_end!r}] in {n_u} chunks, {n_a} chunks in a on [{a_switch}, {top!r}]"
                + ("" if quick else f", conditional [{a_cond!r}, {root_up!r}]") + f"; {len(tasks)} chunks on {workers} workers")
        results = {}
        with mp.get_context("spawn").Pool(workers) as pool:
            for res in pool.imap_unordered(chunk_worker, tasks):
                results[res["k"]] = res
                run.add_steps(res["steps"])
                t = tasks[res["k"]]
                run.say(f"  chunk {res['k']:3d} {t[1]} [{t[2]!r}, {t[3]!r}]: {'ok' if res['ok'] else 'FAILED'} "
                        f"{len(res['steps'])} steps, {res.get('fails', 0)} fails, {res.get('time', 0):.0f} s {res['msg']}")
        for k in range(len(tasks)):
            require(results[k]["ok"], f"chunk {k} did not complete: {results[k]['msg']}")
        run.steps.sort(key=lambda s_: (s_["chunk"], s_["index"]))
        # coverage: the u-chunks tile [0, u_end] (u = 0 is R3), the a-chunks tile [a_switch, top] and the
        # conditional range; the two phases overlap (u_end >= a_switch^2) and are linked by identity_checks
        require(all(t[1] == "u" for t in tasks[:n_u]) and all(t[1] == "a" for t in tasks[n_u:]), "chunk modes")
        require(tasks[0][2] == 0.0 and tasks[n_u - 1][3] == u_end, "the u-phase covers [0, u_end] (a = 0 is R3)")
        require(tasks[n_u][2] == a_switch, "the a-phase starts at a_switch")
        for j in list(range(n_u - 1)) + list(range(n_u, len(tasks) - 1)):
            require(tasks[j][3] == tasks[j + 1][2], f"gap between chunks {j} and {j + 1}")
        nlink = identity_checks(run.steps, a_switch, Xbox, Z0=Zs)
        run.say(f"branch identity: the start at R3, {nlink - 1} shared end points, the u-a switch"
                + ("" if quick else ", the R4 box"))
        if quick:
            run.say(f"\nquick run (partial range): two rings satisfy KKT for every a in [0, {a_end}]")
        else:
            prev = [s_ for s_ in run.steps if s_["claim"] == "all parameters in the ball"][-1]
            require(prev["inner"] in ("u-hermite", "local"), "g(0) < 0 is proved on the last unconditional step")
            run.say(f"\ncertified: for every a in [0, a(R4)] the input {{ring a, ring R}} satisfies KKT; "
                    f"steps {len(run.steps)}, {time.perf_counter() - T0:.0f} s")
        ok = True
    except CertError as e:
        run.say(f"CERTIFICATION FAILED: {e}")
    except BaseException as e:
        run.abort(e)
        raise
    finally:
        ctx.prec = 80
    return run.finish(ok, summary)


def _optf(name):
    return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else None


def _opt(name, default):
    v = int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
    if v < 1:
        raise SystemExit(f"{name} must be a positive integer")
    return v


if __name__ == "__main__":
    exit_status(main(quick="--quick" in sys.argv, workers=_opt("--workers", 12), n_a=_opt("--chunks", 24),
                     n_u=_opt("--uchunks", 1), w_u=_optf("--wu"), w_a=_optf("--wa")))
