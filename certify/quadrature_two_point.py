"""Validated continuation of the CAID {mass at the origin, ring at R} of the quadrature (complex)
peak-limited AWGN channel on (R2, R3] (P2, first range).

Channel Y = X + Z in C, |X| <= R, Z circularly symmetric with unit variance per real dimension. The input
has a mass p at the origin and a ring of radius R (uniform phase) with mass 1 - p. With
    Lambda(s) = log(p + (1 - p) E(s)),   E(s) = e^{-R^2/2} I0(s) = e^{s - R^2/2} I0s(s),
the KKT function depends only on r = |x| and, since E|Y|^2 = r^2 + 2,
    i(r) = r^2/2 - int_0^inf K(rho; r) Lambda(R rho) d rho,   K(rho; r) = rho e^{-(rho^2 + r^2)/2} I0(r rho),
    g(r) = i(r) - i(R),   F(R, p) = i(0) - i(R) = g(0).
We work in sigma = r/R and s = R rho, so that r rho = sigma s: with the kernel
    k(s; sigma, R) = (s/R^2) e^{-(s/R - sigma R)^2/2} I0s(sigma s),
    Phi(sigma; R, p) = i(sigma R) = sigma^2 R^2/2 - int_0^inf k Lambda ds,
and the radius R and the mass p appear only in elementary factors: the Bessel functions have the arguments
s and sigma s, which are points whenever sigma is.

The branch: p0(R) is the root of F(R, .) (F_p < 0), so that g(0) = g(R) = 0. For R > R2, F(R, 0) > 0 by
Dytso, Al, Poor, Shamai (T-IT 2019, Thms. 2 and 4: the single ring is optimal iff F(R, 0) <= 0, and
{F(., 0) <= 0} = (0, R2]), so that p0(R) > 0.

One step on a ball Rb = [Rm - eps, Rm + eps] proves, for every R in it (R > R2 on the first ball):
  1. p0(R) exists and is unique in a bracket P (signs of F at the ends of P, F_p < 0 on Rb x P);
  2. near 0: with psi(r) = g'(r)/r (even and smooth, psi(0) = g''(0) = H), either psi < 0 on [0, delta]
     (direct enclosure), or H <= 0 and psi'(r)/r < 0 on [0, delta]; both give g'(r) < 0 on (0, delta],
     hence g < 0 there since g(0) = 0;
  3. near R: g'(R) > 0 and |g_rr| <= M2 = max(1, R^2 - 1) (the radial second derivative of i is
     1 - E[Var(e.X | Y)], in [1 - R^2, 1]);
  4. in between: branch-and-bound in sigma with the mean-value form along the branch,
         g(sigma; R) in g(sigma; Rm) + [dPhi/dR(sigma) - dPhi/dR(1)](Rb) * (R - Rm),
     with the total derivative dPhi/dR = d_R Phi + p0'(R) d_p Phi, p0' = -F_R/F_p.
The KKT conditions are sufficient (and the CAID is unique), so the input is the CAID on (R2, R3].

R3 (the mass at the origin opens into a ring) is the root of H(R) = g''(0) along the branch, enclosed by a
Krawczyk test on a ball X with H < 0 to its left and > 0 to its right. On the last stretch the sign H <= 0
comes from that uniqueness (conditional steps, claim only up to R3). The root p0(R) is unique in [0, 1]:
F(R, p) = dI/dp along the mixture {0: p, R: 1 - p}, and the mutual information is strictly concave in the
input when the two output laws differ, so F_p < 0 (the driver also checks F_p < 0 on [0, 1/2] x X); hence the
branch in the steps and in the Krawczyk ball is the same. At R3 the code checks H' > 0 and g''''(0) < 0
(psi'(0)/0 < 0); the description of the CAID just above R3 (a small ring) then follows from the continuity of
the CAID in R and the splitting lemma applied to the even function g(r), as in the scalar case (paper,
Section V).

Domain: R > 0, -1e-8 <= p < 1 for every certified evaluation (Mix(..., validated=True), the default), and
evaluation radii 0 <= r <= R (0 <= sigma <= 1), on which the window S and the tail envelopes are derived.
The claims concern probability inputs, p >= 0; values of p slightly below 0 enter only through the outward
rounding of a box such as [0, p_hi]. For p < 0 the constructor requires p_lo + (1 - p_lo) e^{-R_hi^2/2} > 0,
a lower bound of p + (1 - p) E(s) on the whole box and window (E increases in s >= 0 from E(0) = e^{-R^2/2},
and p + (1 - p) E increases in p since E(0) < 1), so that the log mixture is real-analytic there (diff review
of 102e0ad, item 3); on the tail p + (1 - p) E >= 1. The tail envelopes hold on the whole accepted domain
(review of the current version, item 2): |d_R Lambda| <= R (1 - p) for p < 0 (R for p >= 0). Newton
iterations use validated=False (an analytic extension, no claims).

The first ball starts slightly below R2: its claim is only for R > R2 (recorded in the step). R2 itself is a
prerequisite certificate (quadrature_single_ring.txt), recorded among the sources and checked to agree with
the constant used here.

Integrals are on s in [0, S], S = R_hi (R_hi + u); in rho = s/R the tails start at rho >= R + u >= r + u
and are bounded by polynomial envelopes P(rho) e^{-(rho - r)^2/2}, with |Lambda(s)| <= s + R^2/2 + 1.

Run: .venv/bin/python certify/quadrature_two_point.py [--quick]
"""
import hashlib
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from flint import acb, arb, ctx  # noqa: E402
from certio import RunLog, CertError, require, exit_status  # noqa: E402

R2_STR = "2.45338995796959123618948018343"       # quadrature_single_ring.txt (radius 2.6e-30)
R2_RAD = "3e-30"
R3_GUESS = "3.4203484443"
P3_GUESS = 0.092025


class StepFail(Exception):
    pass


def hull(lo, hi):
    """The interval [lo, hi] as a ball (mid, rad): arb.union of 0 and x gives [0 +- x], which reaches far below 0."""
    lo, hi = arb(lo), arb(hi)
    a, b = arb(lo.lower()), arb(hi.upper())
    return arb((a + b) / 2, ((b - a) / 2).upper())


def sym(e):
    return arb(0, arb(e).abs_upper())


def _u():
    return math.ceil(math.sqrt(2 * math.log(2) * ctx.prec)) + 4


def _integrate(f, S):
    v = acb.integral(f, 0, S, rel_tol=arb(2) ** (-ctx.prec + 20)).real
    if not arb(v.mid()).is_finite():
        return arb(0, float("inf"))                  # indeterminate: every comparison fails
    return v


def _M(k, u):
    """int_u^inf t^k e^{-t^2/2} dt."""
    u = arb(u)
    if k == 0:
        return (2 * arb.pi()).sqrt() * (u / arb(2).sqrt()).erfc() / 2
    if k == 1:
        return (-u * u / 2).exp()
    return u ** (k - 1) * (-u * u / 2).exp() + (k - 1) * _M(k - 2, u)


def _tail(poly, Rhi, u):
    """Bound of int_{rho >= R + u} P(rho) e^{-(rho - r)^2/2} d rho for 0 <= r <= R <= Rhi, P(rho) = sum_k
    poly[k] rho^k with poly[k] >= 0: with t = rho - r >= u and rho <= t + R <= c t, c = 1 + Rhi/u."""
    c = 1 + arb(Rhi) / u
    tot = arb(0)
    for k, a in enumerate(poly):
        if a is not None:
            tot += arb(arb(a).abs_upper()) * c ** k * _M(k, u)
    return arb(0, tot.abs_upper())


class Mix:
    """The input {0: p, ring R: 1 - p}, R and p possibly balls."""

    def __init__(self, R, p, validated=True):
        self.R, self.p = arb(R), arb(p)
        self.validated = validated
        if validated:
            # review Q04: the tail envelopes assume R > 0, 0 <= p < 1
            # p may reach slightly below 0 through the outward rounding of a ball radius (e.g. the bracket
            # [0, p_hi]); for p >= -1e-8 the tail bounds below still hold (E >= 1 on the tail gives
            # |Lambda| <= s - R^2/2 + |p| and |d_p Lambda| <= 1, and we use |Lambda| <= s + R^2/2 + 1)
            if not (self.R.is_finite() and self.R > 0 and self.p.is_finite()
                    and arb(self.p.lower()) >= arb("-1e-8") and arb(self.p.upper()) < 1):
                raise ValueError(f"Mix outside its domain: R = {self.R.str(5)}, p = {self.p.str(5)}")
            plo = arb(self.p.lower())
            if plo < 0:
                Rh = arb(self.R.upper())
                if not plo + (1 - plo) * (-(Rh * Rh) / 2).exp() > 0:
                    raise ValueError(f"Mix: the mixture is not positive at s = 0 for p = {self.p.str(5)}")
        self.Rc, self.pc = acb(self.R), acb(self.p)
        self.Rhi = arb(self.R.upper())
        self.u = _u()
        self.S = arb((self.Rhi * (self.Rhi + self.u)).upper())
        self.Lb = self.Rhi * self.Rhi / 2 + 1                 # |Lambda(s)| <= s + R^2/2 + 1 on the tail
        # E >= 1 on the tail (needed for |d_p Lambda| <= 1/(1 - p) there); E is increasing in s
        Rlo = arb(self.R.lower())
        Smin = arb((Rlo * (Rlo + self.u)).lower())
        E_tail = (Smin - self.Rhi * self.Rhi / 2).exp() * acb(Smin).bessel_i(0, scaled=True).real
        if not E_tail >= 1:
            raise StepFail("E < 1 at the start of the tail")
        self.inv1mp = 1 / (1 - arb(self.p.upper()))
        # |d_R Lambda| = R (1 - p) E / (p + (1 - p) E) on the tail (E >= 1): <= R for p >= 0, and for p < 0 the
        # ratio decreases in E, so that it is <= 1 - p (review of the current version, item 2)
        plo = arb(self.p.lower())
        self.dRb = arb((self.Rhi * (1 - plo)).upper()) if plo < 0 else self.Rhi

    # pieces of the integrands (s complex for acb.integral)
    def E(self, s):
        return (s - self.Rc * self.Rc / 2).exp() * s.bessel_i(0, scaled=True)

    def Lam(self, s, analytic):
        return (self.pc + (1 - self.pc) * self.E(s)).log(analytic=analytic)

    def dpLam(self, s):
        E = self.E(s)
        return (1 - E) / (self.pc + (1 - self.pc) * E)

    def dRLam(self, s):
        """d Lambda / dR at fixed s."""
        E = self.E(s)
        return -self.Rc * (1 - self.pc) * E / (self.pc + (1 - self.pc) * E)

    def _check_sigma(self, sig):
        sig = arb(sig)
        # a ball [0, x] may reach slightly below 0 by outward rounding; the integrands are even in sigma (and
        # r) and the tail derivation only needs |r| <= R
        if not (sig.is_finite() and arb(sig.lower()) >= arb("-1e-8") and arb(sig.upper()) <= 1):
            raise ValueError(f"sigma outside [0, 1]: {sig.str(5)}")
        return sig

    def _check_r(self, r):
        r = arb(r)
        if not (r.is_finite() and arb(r.lower()) >= arb("-1e-8") and arb(r.upper()) <= arb(self.R.lower())):
            raise ValueError(f"r outside [0, R]: {r.str(5)}")
        return r

    def k(self, s, sig):
        """Rician kernel in s; the scaled Bessel factor is always evaluated (I0s(0) = 1): review Q02, a sigma
        ball containing 0 must not take an exact-zero shortcut."""
        R = self.Rc
        z = sig * s
        return s / (R * R) * (-(s / R - sig * R) ** 2 / 2).exp() * z.bessel_i(0, scaled=True)

    # Phi and its partial derivatives at fixed sigma (sigma an exact point or a ball)
    def Phi(self, sig):
        sig = self._check_sigma(sig)
        sc = acb(sig)
        R = self.R
        T = _tail([None, self.Lb, self.Rhi], self.Rhi, self.u)    # rho (R rho + Lb) = Lb rho + R rho^2
        return sig * sig * R * R / 2 - _integrate(lambda s, a: self.k(s, sc) * self.Lam(s, a), self.S) + T

    def dp_Phi(self, sig):
        sc = acb(self._check_sigma(sig))
        T = _tail([None, self.inv1mp], self.Rhi, self.u)          # rho / (1 - p)
        return -_integrate(lambda s, a: self.k(s, sc) * self.dpLam(s), self.S) + T

    def dR_Phi(self, sig):
        sig = self._check_sigma(sig)
        sc = acb(sig)
        Rc = self.Rc

        def f(s, a):
            kk = self.k(s, sc)
            fac = -2 / Rc + (s / Rc - sc * Rc) * (s / (Rc * Rc) + sc)
            return kk * (fac * self.Lam(s, a) + self.dRLam(s))
        # |fac| <= 2/R + rho (rho/R + 1); |Lambda| <= R rho + R^2/2; |d_R Lambda| <= dRb (R for p >= 0)
        Rlo = arb(self.R.lower())
        R, Lb, dRb = self.Rhi, self.Lb, self.dRb
        ia = 1 / Rlo
        # rho [ (2/R + rho + rho^2/R)(R rho + Lb) + dRb ]
        #   = (2 Lb/R + dRb) rho + (2 + Lb) rho^2 + (R + Lb/R) rho^3 + rho^4
        poly = [None, 2 * ia * Lb + dRb, 2 + Lb, R + ia * Lb, arb(1)]
        T = _tail(poly, self.Rhi, self.u)
        return sig * sig * self.R - _integrate(f, self.S) + T

    def ds_Phi(self, sig):
        """d Phi / d sigma = R g'(sigma R)."""
        sig = self._check_sigma(sig)
        sc = acb(sig)
        Rc = self.Rc

        def f(s, a):
            z = sc * s
            e = s / (Rc * Rc) * (-(s / Rc - sc * Rc) ** 2 / 2).exp()
            i0, i1 = z.bessel_i(0, scaled=True), z.bessel_i(1, scaled=True)
            return e * ((s / Rc - sc * Rc) * Rc * i0 + s * (i1 - i0)) * self.Lam(s, a)
        # |.| <= rho (R |rho - r| + 2 R rho)(R rho + Lb) <= 3 R rho^2 (R rho + Lb)
        R, Lb = self.Rhi, self.Lb
        T = _tail([None, None, 3 * R * Lb, 3 * R * R], self.Rhi, self.u)
        return sig * self.R * self.R - _integrate(f, self.S) + T

    # psi(r) = g'(r)/r and psi'(r)/r for r in an interval (ball), division-free
    def psi(self, r):
        r = self._check_r(r)
        rc = acb(r)
        Rc = self.Rc

        def f(s, a):
            rho = s / Rc
            z = rc * rho
            w = z * z / 4
            e = rho / Rc * (-(rho * rho + rc * rc) / 2).exp()
            J = w.hypgeom_0f1(2) / 2                          # I1(z)/z
            I0 = w.hypgeom_0f1(1)
            return e * (rho * rho * J - I0) * self.Lam(s, a)
        # |kernel| <= rho e^{-(rho - r)^2/2} (rho^2/2 + 1): I1(z)/z <= I0(z)/2, I0(z) e^{-z} <= 1
        R, Lb = self.Rhi, self.Lb
        T = _tail([None, Lb, R, Lb / 2, R / 2], self.Rhi, self.u)
        return 1 - _integrate(f, self.S) + T

    def dpsi_r(self, r):
        """psi'(r)/r = -int rho e^{-(rho^2+r^2)/2} [I0 - 2 rho^2 I1(z)/z + rho^4 I2(z)/z^2] Lambda d rho."""
        r = self._check_r(r)
        rc = acb(r)
        Rc = self.Rc

        def f(s, a):
            rho = s / Rc
            z = rc * rho
            w = z * z / 4
            e = rho / Rc * (-(rho * rho + rc * rc) / 2).exp()
            I0 = w.hypgeom_0f1(1)
            J1 = w.hypgeom_0f1(2) / 2
            J2 = w.hypgeom_0f1(3) / 8
            return e * (I0 - 2 * rho * rho * J1 + rho ** 4 * J2) * self.Lam(s, a)
        # |bracket| <= e^{z} (1 + rho^2 + rho^4/8)
        R, Lb = self.Rhi, self.Lb
        T = _tail([None, Lb, R, Lb, R, Lb / 8, R / 8], self.Rhi, self.u)
        return -_integrate(f, self.S) + T

    # H = g''(0) = psi(0) and its partial derivatives
    def H(self):
        return self.psi(arb(0))

    def dp_H(self):
        Rc = self.Rc

        def f(s, a):
            rho = s / Rc
            return rho / Rc * (-(rho * rho) / 2).exp() * (rho * rho / 2 - 1) * self.dpLam(s)
        T = _tail([None, self.inv1mp, None, self.inv1mp / 2], self.Rhi, self.u)
        return -_integrate(f, self.S) + T

    def dR_H(self):
        """d/dR at fixed s of -int (1/R) q(s/R) Lambda(s) ds, q(a) = a e^{-a^2/2}(a^2/2 - 1):
        d_R [(1/R) q(a)] = -(q(a) + a q'(a))/R^2, q'(a) = e^{-a^2/2}(-a^4/2 + 5a^2/2 - 1)."""
        Rc = self.Rc

        def f(s, a_):
            a = s / Rc
            ea = (-(a * a) / 2).exp()
            q = a * ea * (a * a / 2 - 1)
            dq = ea * (-(a ** 4) / 2 + 5 * a * a / 2 - 1)
            dk = -(q + a * dq) / (Rc * Rc)
            k0 = q / Rc
            return dk * self.Lam(s, a_) + k0 * self.dRLam(s)
        # in rho: |dk| ds <= (1/R) rho (|rho^2/2 - 1| + |-rho^4/2 + 5 rho^2/2 - 1|) e^{-rho^2/2} d rho
        Rlo = arb(self.R.lower())
        R, Lb, dRb = self.Rhi, self.Lb, self.dRb
        ia = 1 / Rlo
        # rho (2 + 3 rho^2 + rho^4/2)/R * (R rho + Lb) + rho (rho^2/2 + 1) dRb, |d_R Lambda| <= dRb
        poly = [None, 2 * ia * Lb + dRb, 2, 3 * ia * Lb + dRb / 2, 3, ia * Lb / 2, arb(1) / 2]
        T = _tail(poly, self.Rhi, self.u)
        return -_integrate(f, self.S) + T

    # F = i(0) - i(R) and partial derivatives
    def F(self):
        return self.Phi(0) - self.Phi(1)

    def F_p(self):
        return self.dp_Phi(0) - self.dp_Phi(1)

    def F_R(self):
        return self.dR_Phi(0) - self.dR_Phi(1)


def M2_bound(R):
    """max(1, R_hi^2 - 1), with the upper endpoint taken before the maximum (review Q05)."""
    Ru = arb(arb(R).upper())
    v = arb((Ru * Ru - 1).upper())
    return v if v > 1 else arb(1)


# --- p0 at a point and the bracket on a ball -----------------------------------------------
def p0_point(R, guess):
    R = arb(R)
    p = arb(guess)
    for _ in range(40):
        m = Mix(R, p, validated=False)
        st = (m.F() / m.F_p()).mid()
        p = arb((p - st).mid())
        if abs(float(st)) < 2.0 ** (-ctx.prec + 14):
            break
    r = arb(2) ** (-ctx.prec + 34)
    X = arb(p, r)
    m = Mix(R, p)
    Fm, Fpm = m.F(), m.F_p()
    Y = 1 / arb(Fpm.mid())
    K = p - Y * Fm + (1 - Y * Mix(R, X).F_p()) * (X - p)
    if not (K.lower() > X.lower() and K.upper() < X.upper()):
        raise RuntimeError(f"point Krawczyk failed at R = {R}")
    D = float((-m.F_R() / Fpm).mid())
    return K, D


def step(Rlo, Rhi, pguess, first=False, h_root=None, delta_guess=None, wp=0.02):
    t0 = time.perf_counter()
    Rlo, Rhi = arb(Rlo), arb(Rhi)
    if h_root is not None and not (arb(Rlo.lower()) <= arb(arb(h_root).upper())):
        raise StepFail("conditional step entirely above the enclosure of R3")
    Rb = hull(Rlo, Rhi)
    Rm = arb(Rb.mid())
    eps = arb(Rb.rad())
    E_ = sym(eps)
    claim = "all R in the ball" if h_root is None else "only R <= R3"
    if first:
        claim = "only R > R2" if h_root is None else "only R2 < R <= R3"      # review Q03
    info = {"Rlo": float(Rlo), "Rhi": float(Rhi), "lo_exact": Rlo.str(30), "hi_exact": Rhi.str(30),
            "claim": claim, "first": bool(first)}

    # 1. p0 at the midpoint, bracket on the ball; if a bracket sign is inconclusive, retry once with a wider
    #    bracket (the margin of the sign test grows with the spread factor minus 1)
    Pm, Dm = p0_point(Rm, pguess)
    pm = float(Pm.mid())
    why = None
    for fac in (1.3, 2.5):
        spread = abs(Dm) * float(eps) * fac + 1e-12
        p_lo = 0.0 if first else pm - spread
        p_hi = pm + spread
        if p_lo < 0:
            raise StepFail("bracket reaches p < 0")
        P = hull(arb(p_lo), arb(p_hi))
        mB = Mix(Rb, P)
        Fp = mB.F_p()
        if not Fp < 0:
            raise StepFail(f"F_p not < 0 on the box: {Fp.str(5)}")
        why = None
        for pe, sign in ((p_hi, -1), (p_lo, +1)):
            if first and sign > 0:
                continue          # F(R, 0) > 0 for R > R2 (Dytso et al.): the claim is for R > R2 only
            pe = arb(pe)
            val = Mix(Rm, pe).F() + Mix(Rb, pe).F_R() * E_
            if not (val * sign > 0):
                why = f"bracket sign at p = {float(pe):.6g} (spread x{fac}): {val.str(5)}"
                break
        if why is None:
            break
    if why is not None:
        raise StepFail(why)
    D = -mB.F_R() / Fp                                  # p0'(R) on the ball
    info.update(p_lo=p_lo, p_hi=p_hi, p_mid=pm, D_mid=Dm, spread_factor=fac)

    # 2. quantities at the midpoint (point) and over the box
    mM = Mix(Rm, Pm)
    C1 = mM.Phi(1)
    dgR = mB.ds_Phi(1) / Rb                             # g'(R) over the box
    if not dgR > 0:
        raise StepFail(f"g'(R) not > 0: {dgR.str(5)}")
    M2 = M2_bound(Rb)
    deltaR = arb(dgR.lower()) / M2 * arb("0.9")
    TR = mB.dR_Phi(1) + D * mB.dp_Phi(1)                # d Phi(1)/dR along the branch
    h0 = mM.H()
    Th = mB.dR_H() + D * mB.dp_H()
    h_up = arb((h0 + Th * E_).upper())
    if not h_up.is_finite():
        raise StepFail("no finite bound on g''(0)")
    info.update(h=float(h0.mid()), h_up=float(h_up), dgR=float(dgR.lower()))
    if h_root is not None and h_up > 0:
        h_up = arb(0)                                   # valid for R <= R3 only

    # 3. near 0: g'(r) < 0 on (0, delta]
    d = delta_guess or 0.5
    delta = None
    for _ in range(12):
        npc = max(2, int(math.ceil(d / wp)))
        ok_direct = h_up < 0
        ok_mono = not h_up > 0
        switched = None
        for kk in range(npc):
            rb = hull(arb(d * kk / npc), arb(d * (kk + 1) / npc))
            if ok_direct:
                ok_direct = bool(mB.psi(rb) < 0)
            if not ok_direct and ok_mono:
                if switched is None:
                    switched = kk
                ok_mono = bool(mB.dpsi_r(rb) < 0)
            if not (ok_direct or ok_mono):
                break
        if ok_direct or ok_mono:
            delta = arb(d)
            # psi < 0 on the pieces before `switched` (direct), psi decreasing from there on, starting from a
            # negative value (the previous piece) or from psi(0) = H <= h_up <= 0
            info["origin"] = ("psi < 0" if ok_direct else
                              ("psi decreasing from 0, H <= 0" if switched == 0 else
                               f"psi < 0 on [0, {d * switched / npc:.3g}], decreasing after"))
            break
        d *= 0.6
    if delta is None:
        raise StepFail(f"no delta near 0 (h_up = {h_up.str(5)})")

    # 4. branch-and-bound in sigma on [delta/R_hi, 1 - deltaR/R_hi]
    Rhi_ = arb(Rb.upper())
    sa = arb((delta / Rhi_).lower())
    sb = arb((1 - deltaR / Rhi_).upper())
    if not sa < sb:
        raise StepFail("regions overlap unexpectedly")
    curv = Rhi_ ** 2 * M2
    stack = [(sa, sb)]
    boxes = 0
    while stack:
        a, b = stack.pop()
        sm = arb(((a + b) / 2).mid())
        rho = arb(max(((b - a) / 2).upper(), (sm - a).upper(), (b - sm).upper()))
        Gm = mM.Phi(sm) - C1
        Ts = mB.dR_Phi(sm) + D * mB.dp_Phi(sm) - TR
        G = Gm + Ts * E_
        slope = mB.ds_Phi(sm)
        U = G + abs(slope) * rho + curv * rho * rho / 2
        boxes += 1
        if U < 0:
            continue
        if boxes > 3000 or not (G < 0):
            raise StepFail(f"B&B failed at sigma in [{float(a):.4f}, {float(b):.4f}], G = {G.str(5)}, boxes {boxes}")
        stack += [(a, arb(sm)), (arb(sm), b)]
    info.update(delta=float(delta), deltaR=float(deltaR), boxes=boxes, time=time.perf_counter() - t0)
    return info


# --- R3: H = g''(0) = 0 along the branch ----------------------------------------------------
def H_point(R, pguess):
    R = arb(R)
    P, _ = p0_point(R, pguess)
    m = Mix(R, P)
    D = -m.F_R() / m.F_p()
    return m.H(), m.dR_H() + D * m.dp_H(), P


def R3_candidate(R, pguess):
    R = arb(R)
    for _ in range(30):
        H, dH, P = H_point(R, pguess)
        st = (H / dH).mid()
        R = arb((R - st).mid())
        pguess = float(P.mid())
        if abs(float(st)) < 2.0 ** (-ctx.prec + 14):
            break
    return R, pguess


def R3_krawczyk(Rstar, r, pguess):
    # review of the current version, item 1: the center is an exact point and the displacement E_ is taken from
    # the radius of the constructed ball X, which may exceed the requested r after rounding
    Rstar = arb(arb(Rstar).mid())
    X = arb(Rstar, r)
    rho = arb(X.rad())
    E_ = sym(rho)
    if not E_.contains(X - Rstar):
        raise StepFail("displacement ball does not contain X - R*")
    Hm, dHm, Pm = H_point(Rstar, pguess)
    _, Dm = p0_point(Rstar, pguess)
    pm = arb(Pm.mid())
    spread = arb(abs(Dm) * 1.3) * rho + arb(2) ** -(ctx.prec - 30)
    P = hull(pm - spread, pm + spread)
    mB = Mix(X, P)
    Fp = mB.F_p()
    if not Fp < 0:
        raise StepFail("F_p not < 0 on the R3 Krawczyk box")
    for pe, sign in ((pm + spread, -1), (pm - spread, +1)):
        val = Mix(Rstar, pe).F() + Mix(X, pe).F_R() * E_
        if not (val * sign > 0):
            raise StepFail("p0 bracket on the R3 Krawczyk box")
    D = -mB.F_R() / Fp
    dHX = mB.dR_H() + D * mB.dp_H()
    Y = 1 / arb(dHm.mid())
    K = Rstar - Y * Hm + (1 - Y * dHX) * (X - Rstar)
    proved = K.lower() > X.lower() and K.upper() < X.upper()
    return proved, K, P, dHX, mB


def unique_root(X, p_max="0.5", max_nodes=4096):
    """F_p < 0 on [0, p_max] x X (bisection in p), so that F(R, .) has at most one root in [0, p_max]. max_nodes
    is a strict budget on the evaluated boxes: failure, never a false claim, when work remains after max_nodes
    evaluations (diff review of 102e0ad, item 2)."""
    if not (isinstance(max_nodes, int) and max_nodes >= 1):
        raise ValueError("max_nodes must be a positive integer")
    stack = [(arb(0), arb(p_max))]
    n = 0
    while stack:
        if n >= max_nodes:
            return False, n
        a, b = stack.pop()
        n += 1
        if Mix(X, hull(a, b)).F_p() < 0:
            continue
        m = (a + b) / 2
        stack += [(a, m), (m, b)]
    return True, n


# --- driver ------------------------------------------------------------------------------------
R2_FILE = "quadrature_single_ring.txt"
R2_PRODUCER_FIELDS = ("name", "started", "prec_bits", "sources_sha256", "run_id")


def read_R2_prerequisite():
    """The R2 certificate quadrature_single_ring.txt, read once: its SHA-256, its own header (the producer's
    source hashes, recorded as nested provenance), its 128-bit R2 lines and its final record, all from the same
    bytes (reviews of 81cc64f, R2, and 4a7ff44). None if the file is missing. No claims here;
    check_R2_prerequisite checks the content."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), R2_FILE)
    if not os.path.exists(path):
        return None
    raw = open(path, "rb").read()
    lines = raw.decode().rstrip().splitlines()
    return {"file": R2_FILE, "sha256": hashlib.sha256(raw).hexdigest(),
            "header": json.loads(lines[0][2:]) if lines and lines[0].startswith("# {") else {},
            "final": json.loads(lines[-1][2:]) if lines and lines[-1].startswith("# {") else {},
            "r128": [l_ for l_ in lines if l_.startswith("128 bits: R2 in")]}


def R2_prerequisite_meta(pre):
    """The nested provenance of the R2 certificate recorded in the run metadata."""
    return {"file": pre["file"], "sha256": pre["sha256"], "final": pre["final"],
            "producer": {k: pre["header"].get(k) for k in R2_PRODUCER_FIELDS}}


def check_R2_prerequisite(pre):
    """The checks on the R2 certificate, shared by main and verify_runs.verify_qtwo (review of 81cc64f, R2): a
    complete quadrature_single_ring run (its own final record), the run_id rule (the legacy format has no run_id
    key in either record; if either has the key, both hold the same nonempty string), exactly one 128-bit line,
    repeated in the final record, and its enclosure finite and inside R2_STR +- R2_RAD at 200 bits (so that the
    printed digits are checked, not an 80-bit widening of them). Returns the 128-bit enclosure as printed;
    raises CertError."""
    require(pre is not None, f"the R2 certificate {R2_FILE} is missing")
    hd, fin = pre.get("header") or {}, pre.get("final") or {}
    require(hd.get("name") == "quadrature_single_ring", "the prerequisite is a quadrature_single_ring run")
    require(fin.get("status") == "complete", "the R2 certificate is complete")
    if "run_id" in hd or "run_id" in fin:
        require(hd.get("run_id") == fin.get("run_id") and isinstance(hd.get("run_id"), str) and hd["run_id"] != "",
                "the header and the final record of the R2 certificate share a nonempty run_id")
    require(len(pre.get("r128") or []) == 1, "one 128-bit R2 line in the R2 certificate")
    line = pre["r128"][0]
    require(" in " in line, f"malformed 128-bit R2 line: {line[:60]!r}")       # review of 3879d91, R5
    s128 = line.split(" in ", 1)[1].split("  (")[0].strip()
    require(fin.get("R2") == s128, "the final record repeats the 128-bit R2")
    old = ctx.prec
    ctx.prec = 200
    try:
        try:
            R2c = arb(s128)
        except (ValueError, TypeError):
            raise CertError(f"the 128-bit R2 is not a ball: {s128[:60]!r}")
        require(R2c.is_finite() and arb(R2_STR, R2_RAD).contains(R2c),
                "the R2 ball used here contains the certified R2 (200 bits)")
    finally:
        ctx.prec = old
    return s128


def main(quick=False):
    name = "quadrature_two_point" + ("_quick" if quick else "")
    pre = read_R2_prerequisite()
    run = RunLog(name, ["quadrature_two_point.py", "certio.py", "quadrature_single_ring.py", R2_FILE], 80,
                 extra={"prerequisite_R2": R2_prerequisite_meta(pre) if pre is not None else None})
    ok = False
    summary = {}
    try:
        T0 = time.perf_counter()
        ctx.prec = 80
        # prerequisite: the shared checks (also run by verify_runs), on the bytes whose fingerprint the run records
        check_R2_prerequisite(pre)
        require(pre["sha256"] == run.meta["sources_sha256"][R2_FILE],
                "the R2 certificate read is the one fingerprinted by the run")
        ctx.prec = 80
        R2 = arb(R2_STR, R2_RAD)
        R2lo = arb(R2.lower()) - arb(2) ** -70          # safely below R2 at 80 bits
        run.say(f"R2 in {R2.str(30, radius=True)} (quadrature_single_ring); the first ball starts below it")

        Rstar, pg3 = R3_candidate(arb(R3_GUESS), P3_GUESS)
        run.say(f"R3 candidate {Rstar.str(20)} (p0 = {pg3:.10f})")
        rw = KX = None
        for r in (1e-3, 5e-4, 2e-4, 1e-4, 5e-5):
            try:
                proved, KXr, PX, dHX, mX = R3_krawczyk(Rstar, r, pg3)
            except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                run.say(f"  Krawczyk on H, r = {r:.0e}: inconclusive ({e})")
                continue
            run.say(f"  Krawczyk on H, r = {r:.0e}: {proved}, H'(X) in [{float(dHX.lower()):.4f}, {float(dHX.upper()):.4f}]")
            if proved:
                rw, KX = r, KXr
                break
        require(rw is not None, "R3 Krawczyk test failed for all radii")
        Xw = arb(Rstar, rw)
        Hl, _, _ = H_point(arb(Xw.lower()), pg3)
        Hr, _, _ = H_point(arb(Xw.upper()), pg3)
        require(Hl < 0 and Hr > 0, "H signs at the ends of the Krawczyk ball")
        ok_u, nu = unique_root(Xw)
        require(ok_u, "F_p < 0 on [0, 1/2] x X (uniqueness of p0; also follows from concavity)")
        require(PX.upper() < arb("0.5"), "the bracket of p0 on X is inside [0, 1/2]")
        g4 = mX.dpsi_r(arb(0))
        require(g4 < 0, "psi'(r)/r < 0 at r = 0 on X (g'''' (0) < 0: the mass at the origin splits)")
        run.say(f"  H(R* - r) = {Hl.str(6)} < 0, H(R* + r) = {Hr.str(6)} > 0; F_p < 0 on [0, 1/2] x X "
                f"({nu} boxes); g''''(0)/3 in {g4.str(5, radius=True)} < 0 on X")

        R_end = arb(KX.upper())
        R_cond = arb(Xw.lower())
        if quick:
            R_end, R_cond = arb((R2lo + arb("0.03")).upper()), None
        R = R2lo
        w = 2e-3
        pg = 0.0
        dg = None
        first = True
        while R < R_end:
            Rhi = R + arb(w)
            if Rhi > R_end:
                Rhi = R_end
            cond = R_cond is not None and bool(R >= R_cond)
            if R_cond is not None and not cond and Rhi > R_cond:
                Rhi = R_cond
            try:
                info = step(R, Rhi, pg if pg > 0 else 1e-3, first=first, h_root=(KX if cond else None),
                            delta_guess=dg)
            except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                run.say(f"  fail [{float(R):.6f}, +{w:.2e}]: {e}")
                w /= 2
                require(w >= 1e-8, "step size below 1e-8")
                continue
            run.step(info)
            run.say(f"  ok [{info['Rlo']:.6f}, {info['Rhi']:.6f}] p0 {info['p_mid']:.5f} h {info['h']:+.4f} "
                    f"delta {info['delta']:.3f} ({info['origin']}) dR {info['deltaR']:.3f} boxes {info['boxes']:3d} "
                    f"{info['time']:.1f}s{'  [claim only for R <= R3]' if cond else ''}")
            R = Rhi
            pg = info["p_mid"] + info["D_mid"] * (info["Rhi"] - info["Rlo"]) / 2
            dg = info["delta"] * 1.3
            first = False
            w = min(w * 1.5, 3e-2)
        require(bool(R >= R_end), "continuation did not reach its end")
        if quick:
            run.say(f"\nquick run (partial range): the input {{0, R}} satisfies KKT for every R in (R2, {float(R_end):.6f}]")
        else:
            run.say(f"\ncertified: for every R in (R2, R3] the input {{mass at 0, ring R}} satisfies KKT "
                    f"(unconditional for R <= {float(R_cond):.10f}); steps {len(run.steps)}, {time.perf_counter() - T0:.0f} s")
            ctx.prec = 128
            R128, pg128 = R3_candidate(Rstar, pg3)
            proved = False
            for k in (100, 95, 90):
                try:
                    proved, K3, P3, _, _ = R3_krawczyk(R128, arb(2) ** -k, pg128)
                except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                    run.say(f"  128-bit Krawczyk, r = 2^-{k}: inconclusive ({e})")
                    proved = False
                if proved:
                    break
            require(proved, "128-bit Krawczyk test for R3")
            require(K3.lower() > Xw.lower() and K3.upper() < Xw.upper(), "128-bit enclosure inside X")
            run.say(f"R3 in {K3.str(30, radius=True)}  (total SNR {10 * math.log10(float(K3) ** 2 / 2):.4f} dB)")
            run.say(f"p0(R3) in {P3.str(20, radius=True)}")
            summary.update(R3=K3.str(30, radius=True), p0_R3=P3.str(20, radius=True))
        ok = True
    except CertError as e:
        run.say(f"CERTIFICATION FAILED: {e}")
    except BaseException as e:
        run.abort(e)
        raise
    finally:
        ctx.prec = 80
    return run.finish(ok, summary)


if __name__ == "__main__":
    exit_status(main(quick="--quick" in sys.argv))
