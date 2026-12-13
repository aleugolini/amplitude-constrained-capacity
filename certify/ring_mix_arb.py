"""Rigorous (Arb ball arithmetic) KKT quantities of a ring input of the quadrature (complex) peak-limited AWGN
channel with any number of rings, at point parameters. DRAFT FOR REVIEW: not run in a certificate.

Channel Y = X + Z in C, |X| <= R, Z circularly symmetric Gaussian with unit variance per real dimension. The input
has a mass p0 >= 0 at the origin, rings of radii 0 < r_1 < ... < r_n < R with masses m_k > 0 and the outer ring
R with mass w = 1 - p0 - sum m_k > 0 (uniform phases). All parameters are exact points (arb with zero radius).
With E_c(rho) = e^{-c^2/2} I0(c rho) (E_0 = 1) and S = p0 + sum_k m_k E_{r_k} + w E_R, the output density is
f(y) = e^{-rho^2/2} S(rho) / (2 pi), rho = |y|, and the information density D(W(.|x) || f) of an input point x
with |x| = r is, exactly (E|Y|^2 = r^2 + 2 given x, so the constants cancel),
    i(r) = r^2/2 - int_0^inf K0(rho; r) Lambda(rho) d rho,   Lambda = log S,
    K0(rho; r) = rho e^{-(rho^2 + r^2)/2} I0(r rho)   (the Rician density of |x + Z|),
and its derivatives along the radius are i^(k)(r) = d^k(r^2/2)/dr^k - int d^k K0/dr^k Lambda d rho (k = 1, 2).

Kernels (z = r rho, e = e^{-(rho^2 + r^2)/2}): K0 = rho e I0(z), K0_r = rho e (rho I1(z) - r I0(z)),
K0_rr = rho e ((r^2 - 1) I0 - 2 r rho I1 + rho^2 I0''(z)), I0'' = (I0 + I2)/2 = I0 - I1/z. As in
quadrature_two_ring.Mix2 they are written with the scaled Bessel functions e I_n(z) = e^{-(rho - r)^2/2} I_n^s(z)
(no overflow, no cancellation between e and I_n), and I1(z)/z = 0F1(;2;z^2/4)/2 is division-free.

Integrals on rho in [0, P], P = Rw + u with Rw >= R an upper bound of the evaluation radii and
u = quadrature_two_point._u() (Gaussian tail below 2^-prec); the tail rho >= P is bounded with
quadrature_two_point._tail and polynomial envelopes in rho (valid for rho >= r + u, where
e I_n(z) <= e^{-(rho - r)^2/2}, |I0''| <= I0):
    |K0| <= rho,  |K0_r| <= 2 rho^2,  |K0_rr| <= rho (Rw^2 + 1) + 2 Rw rho^2 + 3 rho^3/2   (I1(z)/z <= I0(z)/2),
    |Lambda| <= R rho + R^2/2 + |log w|
(S <= max(1, max_c E_c) <= e^{R rho} since E_c <= e^{c rho} <= e^{R rho}; S >= w E_R >= w e^{-R^2/2} since
I0 >= 1).

Taylor coefficients (taylor): with r = c + s, the Hermite generating function e^{x s - s^2/2} = sum_a He_a(x) s^a/a!
(x = rho - c) and the series of I0s((c + s) rho) in s give
    K0(rho; c + s) = sum_k A_k(rho; c) s^k,
    A_k = rho e^{-x^2/2} sum_{a+b=k} He_a(x)/a! * rho^b/b! * sum_n T[b][n] I_n^s(c rho),
where I_n^s(z) = e^{-z} I_n(z) and D^b I0s = sum_n T[b][n] I_n^s (T from (I0s)' = I1s - I0s and
I0^(i) = 2^-i sum_l C(i, l) I_|i-2l|, exact rationals). Hence i(c + s) = (c + s)^2/2 - sum_k s^k int A_k Lambda.
On the tail rho >= c + u: 0 < x <= rho and 0 <= I_n^s <= 1, so |A_k| <= rho sum_{a+b=k} |He_a|(rho)/a! rho^b/b!
sum_n |T[b][n]|, with |He_a|(rho) the Hermite polynomial with the absolute values of its coefficients.
"""
import math
import os
import sys
from fractions import Fraction
from math import comb, factorial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import acb, arb, ctx  # noqa: E402
from quadrature_two_point import _u, _tail  # noqa: E402
from quadrature_two_ring import _node, _i1e, pmul  # noqa: E402


def _exact(x, what):
    x = arb(x)
    if not (x.is_finite() and x.rad().is_zero()):
        raise ValueError(f"{what} must be an exact point: {x.str(10, radius=True)}")
    return x


class RingMix:
    """The ring input (p0, [(r_k, m_k)], R, w = 1 - p0 - sum m_k) at exact point parameters.

    Rw (default R) is an upper bound of the evaluation radii used in the tail bounds; evaluation radii must lie
    in [0, Rw]."""

    def __init__(self, R, radii, masses, p0=None, Rw=None):
        self.R = _exact(R, "R")
        self.radii = [_exact(r, "radius") for r in radii]
        self.masses = [_exact(m, "mass") for m in masses]
        self.p0 = arb(0) if p0 is None else _exact(p0, "p0")
        if len(self.radii) != len(self.masses):
            raise ValueError("radii and masses must have the same length")
        prev = arb(0)
        for r, m in zip(self.radii, self.masses):
            if not (r > prev and m > 0):
                raise ValueError("radii must increase from 0 and masses must be positive")
            prev = r
        if not (prev < self.R and self.p0 >= 0):
            raise ValueError("inner radii must be below R and p0 >= 0")
        self.w = 1 - self.p0 - sum(self.masses, arb(0))
        if not (self.w.rad().is_zero() and self.w > 0):
            raise ValueError(f"outer mass w = {self.w.str(10, radius=True)} is not an exact positive number "
                             f"(raise the precision)")
        self.Rw = self.R if Rw is None else _exact(Rw, "Rw")
        if not self.Rw >= self.R:
            raise ValueError("Rw must be >= R")
        self.u = _u()
        self.P = arb((self.Rw + self.u).upper())
        # exact acb copies for the integrands
        self._rc = [acb(r) for r in self.radii] + [acb(self.R)]
        self._mc = [acb(m) for m in self.masses] + [acb(self.w)]
        self._p0 = acb(self.p0)
        self._h = [c * c / 2 for c in self._rc]
        lw = arb(self.w).log()
        self.Lb = self.R * self.R / 2 + arb(lw.abs_upper())          # |Lambda| <= R rho + Lb on the tail
        self._cache = {}

    # --- Lambda ----------------------------------------------------------------------------------
    def S(self, rho):
        rho = _node(rho)
        s = self._p0
        for c, m, h in zip(self._rc, self._mc, self._h):
            z = c * rho
            s = s + m * (z - h).exp() * z.bessel_i(0, scaled=True)
        return s

    def Lam(self, rho, analytic=False):
        return self.S(rho).log(analytic=analytic)

    def Lam_cached(self, rho, analytic=False):
        """Lam with a cache keyed by the exact midpoint and radius of the node and by the flag: the integrals of
        the Taylor coefficients at one center visit mostly the same nodes. Clear self._cache between centers."""
        r = acb(_node(rho))
        key = (tuple(v.man_exp() for v in (r.real.mid(), r.real.rad(), r.imag.mid(), r.imag.rad())), bool(analytic))
        v = self._cache.get(key)
        if v is None:
            v = self.S(r).log(analytic=analytic)
            self._cache[key] = v
        return v

    # --- kernels (scaled forms) -----------------------------------------------------------------------
    @staticmethod
    def _g(rho, r):
        return (-(rho - r) ** 2 / 2).exp()

    def K0(self, rho, r):
        rho = _node(rho)
        return rho * self._g(rho, r) * (r * rho).bessel_i(0, scaled=True)

    def K0_r(self, rho, r):
        rho = _node(rho)
        z = r * rho
        return rho * self._g(rho, r) * (rho * _i1e(z) - r * z.bessel_i(0, scaled=True))

    def K0_rr(self, rho, r):
        rho = _node(rho)
        z = r * rho
        i0 = z.bessel_i(0, scaled=True)
        i1 = _i1e(z)
        j = (-z).exp() * (z * z / 4).hypgeom_0f1(2) / 2               # e^{-z} I1(z)/z, division-free
        return rho * self._g(rho, r) * ((r * r - 1 + rho * rho) * i0 - 2 * r * rho * i1 - rho * rho * j)

    # --- integrals --------------------------------------------------------------------------------------
    def _int(self, kern, env, r):
        """int_0^inf kern(rho; r) Lambda(rho) d rho, with the tail as an error ball."""
        rc = acb(r)
        kf = getattr(self, kern)
        v = acb.integral(lambda x, an: kf(x, rc) * self.Lam(x, an), 0, self.P,
                         rel_tol=arb(2) ** (-ctx.prec + 20)).real
        if not arb(v.mid()).is_finite():
            return arb(0, float("inf"))                    # indeterminate: every comparison fails
        return v + _tail(pmul(env, [self.Lb, self.R]), self.Rw, self.u)

    def _r(self, r):
        r = arb(r)
        if not (r.is_finite() and r >= 0 and r <= self.Rw):
            raise ValueError(f"evaluation radius outside [0, Rw]: {r.str(10, radius=True)}")
        return r

    def i(self, r):
        r = self._r(r)
        return r * r / 2 - self._int("K0", [None, 1], r)

    def di(self, r):
        r = self._r(r)
        return r - self._int("K0_r", [None, None, 2], r)

    def d2i(self, r):
        r = self._r(r)
        Rw = self.Rw
        return 1 - self._int("K0_rr", [None, Rw * Rw + 1, 2 * Rw, arb(3) / 2], r)


# --- Taylor coefficients ----------------------------------------------------------------------------------
def hermite_coeffs(nmax):
    """Integer coefficients of the probabilists' Hermite polynomials He_0..He_nmax (lists, lowest degree first)."""
    H = [[1], [0, 1]]
    for a in range(1, nmax):
        nxt = [0] * (a + 2)
        for i, c in enumerate(H[a]):
            nxt[i + 1] += c
        for i, c in enumerate(H[a - 1]):
            nxt[i] -= a * c
        H.append(nxt)
    return H[:nmax + 1]


def i0s_derivative_table(nmax):
    """T[j][n] (Fractions) with (d/dz)^j [e^{-z} I0(z)] = sum_n T[j][n] e^{-z} I_n(z), j, n <= nmax."""
    T = []
    for j in range(nmax + 1):
        row = [Fraction(0)] * (nmax + 1)
        for i in range(j + 1):
            cji = Fraction(comb(j, i) * (-1) ** (j - i), 2 ** i)
            for l in range(i + 1):
                row[abs(i - 2 * l)] += cji * comb(i, l)
        T.append(row)
    return T


def _isn(n, z):
    """e^{-z} I_n(z): bessel_i for complex balls, the entire 0F1 form on real balls (as _i1e)."""
    z = _node(z)
    if isinstance(z, acb) and not z.imag.is_zero():
        return z.bessel_i(n, scaled=True)
    z = acb(z)
    return (-z).exp() * (z / 2) ** n / factorial(n) * (z * z / 4).hypgeom_0f1(n + 1)


class TaylorKernels:
    """The kernels A_0..A_n of RingMix.taylor at a center c, with their tail envelopes."""

    def __init__(self, n):
        self.n = n
        self.H = hermite_coeffs(n)
        self.T = i0s_derivative_table(n)
        self.Ta = [[arb(f.numerator) / f.denominator for f in row] for row in self.T]
        self.invf = [arb(1) / factorial(k) for k in range(n + 1)]
        self._env = {}
        self._pk = {}                                   # packets of the center self._pc only
        self._pc = None

    def clear_packets(self):
        self._pk = {}
        self._pc = None

    @staticmethod
    def _key(z):
        z = acb(z)
        return tuple(v.man_exp() for v in (z.real.mid(), z.real.rad(), z.imag.mid(), z.imag.rad()))

    def packet(self, rho, c):
        """[A_0, ..., A_n](rho; c) at a node rho (acb), c an exact point, cached by the exact midpoint and radius of
        the node (the kernels are entire: no analytic flag). The cache holds the packets of one center: a call with
        another c (exact midpoint and radius compared) empties it first (review suggestion C: the integrals of the
        n + 1 orders visit mostly the same nodes; second review 2.2: no stale packets across centers)."""
        ck = self._key(c)
        if ck != self._pc:
            self._pk = {}
            self._pc = ck
        r = acb(_node(rho))
        key = self._key(r)
        v = self._pk.get(key)
        if v is None:
            v = self._compute(r, c)
            self._pk[key] = v
        return v

    def _compute(self, rho, c):
        n = self.n
        x = rho - c
        G = (-x * x / 2).exp()
        z = c * rho
        isn = [_isn(m, z) for m in range(n + 1)]
        he = []
        for a in range(n + 1):
            v = acb(0)
            for i, h in enumerate(self.H[a]):
                if h:
                    v = v + h * x ** i
            he.append(v * self.invf[a])
        beta = []
        for b in range(n + 1):
            v = acb(0)
            for m in range(b + 1):
                if self.T[b][m]:
                    v = v + self.Ta[b][m] * isn[m]
            beta.append(rho ** b * self.invf[b] * v)
        pre = rho * G
        return [pre * sum((he[a] * beta[k - a] for a in range(k + 1)), acb(0)) for k in range(n + 1)]

    def values(self, rho, c, k):
        """A_k(rho; c) at a node rho (acb), c an exact point (from the packet of the node; the packet cache is
        bound to c and emptied when c changes)."""
        return self.packet(rho, c)[k]

    def envelope(self, k):
        """Polynomial (coefficients in rho, lowest first) bounding |A_k| on the tail (cached; review D)."""
        if k in self._env:
            return self._env[k]
        out = [arb(0)] * (k + 2)
        for a in range(k + 1):
            b = k - a
            tb = sum((abs(f) for f in self.T[b]), Fraction(0))
            tba = arb(tb.numerator) / tb.denominator
            for i, h in enumerate(self.H[a]):
                if h:
                    out[1 + i + b] = out[1 + i + b] + abs(h) * self.invf[a] * self.invf[b] * tba
        self._env[k] = out
        return out


def _ring_taylor(self, c, n, tk=None):
    """[gamma_0, ..., gamma_n] with i(c + s) = sum_k gamma_k s^k (exact Taylor coefficients, enclosed), c an exact
    point in [0, Rw]."""
    c = _exact(c, "center")
    self._r(c)
    tk = tk if tk is not None else TaylorKernels(n)
    require_n = tk.n >= n
    if not require_n:
        raise ValueError(f"TaylorKernels of degree {tk.n} < {n}")
    cc = acb(c)
    out = []
    self._cache = {}
    tk.clear_packets()
    for k in range(n + 1):
        v = acb.integral(lambda x, an: tk.values(x, cc, k) * self.Lam_cached(x, an), 0, self.P,
                         rel_tol=arb(2) ** (-ctx.prec + 20)).real
        if not arb(v.mid()).is_finite():
            v = arb(0, float("inf"))
        v = v + _tail(pmul(tk.envelope(k), [self.Lb, self.R]), self.Rw, self.u)
        poly = c * c / 2 if k == 0 else (c if k == 1 else (arb(1) / 2 if k == 2 else arb(0)))
        out.append(poly - v)
    self._cache = {}
    tk.clear_packets()
    return out


RingMix.taylor = _ring_taylor
