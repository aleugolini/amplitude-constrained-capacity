"""Certified single-ring threshold R2 of the quadrature (complex) peak-limited AWGN channel.

Channel Y = X + Z in C, |X| <= R, Z circularly symmetric Gaussian with unit variance per real
dimension. For the input uniform on the circle |x| = R the output density is
    f_Y(y) = exp(-(rho^2 + R^2)/2) I0(R rho) / (2 pi),   rho = |y|,
and, since |x + Z| is Rician, the KKT function depends only on r = |x|:
    i(r) = (r^2 + R^2)/2 - E[log I0(R rho) | r],   p(rho | r) = rho exp(-(rho^2 + r^2)/2) I0(r rho).
Dytso, Al, Poor, Shamai (T-IT 2019, Thms. 2 and 4) proved that this input is optimal iff R <= R2,
and that the KKT condition reduces to F(R) = i(0) - i(R) <= 0, so that {F <= 0} = (0, R2].
Hence F(lo) < 0 and F(hi) > 0 give R2 in [lo, hi], and a Krawczyk test makes it the unique root.

With the scaled Bessel functions I0s(z) = exp(-z) I0(z) and Lg(s) = log I0(s) = s + log I0s(s), and
the change of variable s = R rho (so that the Bessel functions do not depend on R, which keeps the
integrals fast when R is a ball), with k1 = (s/R^2) e^{-s^2/(2R^2)} and k2 = (s/R^2) e^{-(s/R-R)^2/2}:
    F(R)  = -R^2/2 - int k1 Lg(s) ds + int k2 I0s(s) Lg(s) ds,
    F'(R) = -R - int k1 (-2/R + s^2/R^3) Lg(s) ds + int k2 (-2/R + (s/R - R)(s/R^2 + 1)) I0s(s) Lg(s) ds.
The integrals are computed on s in [0, S] with S >= R (R + u); in rho = s/R the tails start at
rho >= b = R + u and are bounded with 0 <= Lg(s) <= s, I0s <= 1 and (s + R)^k <= (c s)^k for s >= u,
c = 1 + R/u, using the moments J2, J4 of the Gaussian tail.
"""
import math
import sys
import time

from flint import acb, arb, ctx

from certio import RunLog, CertError, require, exit_status


def _Q(x):
    return (arb(x) / arb(2).sqrt()).erfc() / 2


def _J2(u):
    """int_u^inf s^2 e^{-s^2/2} ds."""
    u = arb(u)
    return u * (-u * u / 2).exp() + (2 * arb.pi()).sqrt() * _Q(u)


def _J4(u):
    """int_u^inf s^4 e^{-s^2/2} ds."""
    u = arb(u)
    return u ** 3 * (-u * u / 2).exp() + 3 * _J2(u)


def _u():
    return math.ceil(math.sqrt(2 * math.log(2) * ctx.prec)) + 4


def _int(f, S):
    v = acb.integral(f, 0, S, rel_tol=arb(2) ** (-ctx.prec + 8)).real
    if not arb(v.mid()).is_finite():
        return arb(0, float("inf"))          # indeterminate: every comparison fails
    return v


def _setup(R):
    """R as a ball, the exact upper end S of the s-window (S >= R b for every R in the ball, so that
    the tails start at rho >= b = R + u), and the tail constants."""
    R = arb(R)
    # the change of variable s = R rho and the tail bounds need R > 0 (review of 2026-11-25)
    if not (R.is_finite() and arb(R.lower()) > 0):
        raise ValueError(f"R outside (0, inf): {R.str(5)}")
    Rhi = arb(R.upper())
    u = _u()
    b = Rhi + u
    S = arb((Rhi * b).upper())
    c = 1 + Rhi / u
    return R, acb(R), Rhi, u, b, S, c


def _lg(s, analytic):
    return s + s.bessel_i(0, scaled=True).log(analytic=analytic)


def F(R):
    R, Rc, Rhi, u, b, S, c = _setup(R)
    R2c = Rc * Rc

    def f1(s, analytic):
        return s / R2c * (-s * s / (2 * R2c)).exp() * _lg(s, analytic)

    def f2(s, analytic):
        return s / R2c * (-(s / Rc - Rc) ** 2 / 2).exp() * s.bessel_i(0, scaled=True) * _lg(s, analytic)

    tail = Rhi * _J2(b) + Rhi * c * c * _J2(u)
    return -R * R / 2 - _int(f1, S) + _int(f2, S) + arb(0, tail.abs_upper())


def dF(R):
    R, Rc, Rhi, u, b, S, c = _setup(R)
    R2c = Rc * Rc

    def f1(s, analytic):
        k1 = s / R2c * (-s * s / (2 * R2c)).exp()
        return k1 * (-2 / Rc + s * s / (R2c * Rc)) * _lg(s, analytic)

    def f2(s, analytic):
        k2 = s / R2c * (-(s / Rc - Rc) ** 2 / 2).exp()
        return k2 * (-2 / Rc + (s / Rc - Rc) * (s / R2c + 1)) * s.bessel_i(0, scaled=True) * _lg(s, analytic)

    # |k1 (...) Lg| ds <= (2 rho^2 + rho^4) e^{-rho^2/2} d rho and
    # |k2 (...) I0s Lg| ds <= (2 rho^2 + rho^4) e^{-(rho - R)^2/2} d rho for rho >= b
    tail = 2 * _J2(b) + _J4(b) + 2 * c * c * _J2(u) + c ** 4 * _J4(u)
    return -R - _int(f1, S) + _int(f2, S) + arb(0, tail.abs_upper())


def R2_enclosure(R0, prec, r_exp):
    old = ctx.prec
    ctx.prec = prec
    try:
        a = arb(R0)
        for _ in range(12):
            st = (F(a) / dF(a)).mid()
            a = arb((a - st).mid())
            if abs(float(st)) < 2.0 ** (-prec + 12):
                break
        X = arb(a, arb(2) ** (-prec + r_exp))
        lo, hi = arb(X.lower()), arb(X.upper())
        Fl, Fh = F(lo), F(hi)
        require(Fl < 0 and Fh > 0, "sign change of F at the ends of the ball")
        Y = 1 / arb(dF(a).mid())
        K = a - Y * F(a) + (1 - Y * dF(X)) * (X - a)
        require(K.lower() > X.lower() and K.upper() < X.upper(), "R2 Krawczyk test")
        return K, Fl, Fh
    finally:
        ctx.prec = old


def main():
    run = RunLog("quadrature_single_ring", ["quadrature_single_ring.py", "certio.py"], 128)
    ok = False
    summary = {}
    try:
        # cost of one evaluation of F (two Rician integrals) at three precisions
        for p in (53, 80, 128):
            ctx.prec = p
            t0 = time.perf_counter()
            v = F(arb("2.4"))
            run.say(f"F(2.4) at {p} bits: {v.str(8, radius=True)}  ({time.perf_counter() - t0:.2f} s)")
        ctx.prec = 80

        # floating-point candidate: bisection on F at 53 bits
        ctx.prec = 53
        lo, hi = 1.5, 4.0
        require(F(arb(lo)) < 0 and F(arb(hi)) > 0, "bracket for R2")
        for _ in range(40):
            m = (lo + hi) / 2
            if F(arb(m)).mid() < 0:
                lo = m
            else:
                hi = m
        run.say(f"candidate R2 = {lo:.15f} (53-bit bisection)")
        ctx.prec = 80

        t0 = time.perf_counter()
        K80, _, _ = R2_enclosure(lo, 80, 20)
        run.say(f"80 bits:  R2 in {K80.str(20, radius=True)}  ({time.perf_counter() - t0:.1f} s)")

        t0 = time.perf_counter()
        K, Fl, Fh = R2_enclosure(K80.mid(), 128, 28)
        run.say(f"128 bits: R2 in {K.str(30, radius=True)}  ({time.perf_counter() - t0:.1f} s)")
        run.say(f"  F(lo) = {Fl.str(5)} < 0, F(hi) = {Fh.str(5)} > 0")
        run.say(f"  peak SNR R2^2 = {float(K) ** 2:.6f} ({10 * math.log10(float(K) ** 2):.4f} dB per real "
                f"dimension), total P/N = R2^2/2 = {10 * math.log10(float(K) ** 2 / 2):.4f} dB")
        summary["R2"] = K.str(30, radius=True)
        ok = True
    except CertError as e:
        run.say(f"CERTIFICATION FAILED: {e}")
    except BaseException as e:
        # review F04 (2026-11-25): an unexpected error (or an interrupt) closes the run as aborted instead of
        # leaving through finally without finalization, as in the other drivers
        run.abort(e)
        raise
    finally:
        ctx.prec = 80
    return run.finish(ok, summary)


if __name__ == "__main__":
    exit_status(main())
