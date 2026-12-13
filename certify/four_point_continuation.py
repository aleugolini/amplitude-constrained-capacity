"""Validated continuation of the 4-point CAID {-A, -a, a, A} of the AC-AWGN channel (Line A, stage 2,
first milestone: from A2 to A3).

Input: support {-A, -a, a, A}, probabilities ((1-q)/2, q/2, q/2, (1-q)/2). The branch is born at A2,
where the mass at the origin of the ternary input splits (a = 0), so A is not a good parameter there
(a ~ sqrt(A - A2)). We continue in a instead: the unknowns are z = (A, q), and the equations are
    E1 = i(a) - i(A) = 0,        E2 = g'(a)/a = int_0^1 g''(s a) ds = 0,
with g(x) = i(x) - i(A). At a = 0 the system reduces to the ternary system at A2 (E2 = g''(0)).

One step on a ball of a proves, for every a in it:
  1. a unique solution z(a) in a box (parametric Krawczyk test, with E(z_c; a) enclosed by a
     mean-value form in a), and an enclosure of z'(a) = -J^{-1} dE/da on the box;
  2. g < 0 on [0, A] except at a and A, by
     - Hermite: g(+-a) = g'(+-a) = 0 and g even give g(x) = g''''(xi)/24 (x^2 - a^2)^2 with xi
       in [-max(a, x), max(a, x)], so g'''' < 0 on [0, d] with d >= a gives g < 0 on [0, d]
       minus {a};
     - or local concavity g'' < 0 on an x-interval around a, plus a branch-and-bound on the inner part;
     - near A: g'(A) > 0 and |g''| <= M2;
     - in between: branch-and-bound in sigma = x/A with the mean-value form along the branch,
         d/da g(sigma A(a)) = sigma A' g'(x) + d_dir i(x) - A' g'(A) - d_dir i(A),
       direction (dx_j, dp_j) = ((-A', -1, 1, A'), q' w).
Every A in [A2, A3] is A(a) for some a (continuity), so the 4-point input is the CAID on [A2, A3]; it has four
distinct atoms for a > 0 (at a = 0 it is the ternary input at A2).

A3 (a fifth point at the origin) is the root of G0(a) = g(0) = i(0) - i(A) along the branch,
enclosed by a Krawczyk test in a; G0 < 0 before and > 0 after. On the last steps below A3,
g(0) <= 0 follows from that uniqueness, and the origin is handled with g'(0) = 0 and g'' < 0 there.

Run: .venv/bin/python certify/four_point_continuation.py [--quick]
(phase 1 in u = a^2 from A2 to a = 0.05, phase 2 in a up to A3; exits nonzero unless complete)
"""
import sys
import os
import time

sys.path.insert(0, os.path.dirname(__file__))
from flint import arb, acb, ctx  # noqa: E402
from kkt_arb import GaussMix, M2_bound, integrate  # noqa: E402
from certio import read_prerequisite, prerequisite_meta, check_prerequisite, RunLog, CertError, require, exit_status, exact_interval, IV, box_contains  # noqa: E402

TOL_BALL = 2.0 ** -30


def hull(lo, hi):
    return arb(lo).union(arb(hi))


def sym(e):
    return arb(0, arb(e).abs_upper())


def SA():
    return [arb(-1), arb(0), arb(0), arb(1)]


def Sa():
    return [arb(0), arb(-1), arb(1), arb(0)]


def W4():
    h = arb(1) / 2
    return [-h, h, h, -h]


def Z4():
    return [arb(0)] * 4


def mix4(A, a, q, tol=None):
    if tol is None:
        tol = 2.0 ** -(ctx.prec - 20)
    A, a, q = arb(A), arb(a), arb(q)
    return GaussMix([-A, -a, a, A], [(1 - q) / 2, q / 2, q / 2, (1 - q) / 2], A, rel_tol=tol)


def offs(A, a, sigma=0, tau=0):
    """Offsets x - x_j for x = sigma*A + tau*a and support (-A, -a, a, A), each parameter used once."""
    A, a = arb(A), arb(a)
    sA = (lambda c: c * A if c != 0 else arb(0))
    ta = (lambda c: c * a if c != 0 else arb(0))
    return [sA(sigma + 1) + ta(tau), sA(sigma) + ta(tau + 1), sA(sigma) + ta(tau - 1), sA(sigma - 1) + ta(tau)]


def OA(A, a):
    return offs(A, a, 1, 0)


def Oa(A, a):
    return offs(A, a, 0, 1)


def O0(A, a):
    return offs(A, a, 0, 0)


# --- 2x2 interval linear algebra -------------------------------------------------
def inv2(J):
    a, b, c, d = J[0][0], J[0][1], J[1][0], J[1][1]
    det = a * d - b * c
    if det.contains(0):
        raise ZeroDivisionError("singular interval Jacobian")
    return [[d / det, -b / det], [-c / det, a / det]]


def mv(M, v):
    return [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]]


def mm(M, N):
    return [[M[i][0] * N[0][j] + M[i][1] * N[1][j] for j in range(2)] for i in range(2)]


def mid2(M):
    return [[arb(M[i][j].mid()) for j in range(2)] for i in range(2)]


def solve_lin(J, b):
    """Enclosure of {x : Jx = b, J in J, b in b} by a preconditioned residual bound:
    x = xm + e, e = Y r + (I - YJ) e with r = b - J xm, so ||e|| <= ||Y r|| / (1 - ||I - YJ||)."""
    Y = inv2(mid2(J))
    xm = [arb(v.mid()) for v in mv(Y, [arb(v.mid()) for v in b])]
    r = [b[k] - (J[k][0] * xm[0] + J[k][1] * xm[1]) for k in range(2)]
    YJ = mm(Y, J)
    # rho >= ||I - YJ||_inf: take the exact upper endpoint of each row sum first. (An Arb
    # comparison of two balls is not a comparison of their upper endpoints; selecting the maximum
    # with it can discard a row whose ball overlaps the current one.)
    rows = [arb((abs((1 if i == 0 else 0) - YJ[i][0]) + abs((1 if i == 1 else 0) - YJ[i][1])).upper())
            for i in range(2)]
    if not all(r_.is_finite() for r_ in rows):
        raise ZeroDivisionError("non-finite value in a norm bound")
    rho = rows[0] if rows[0] > rows[1] else rows[1]          # exact points: exact comparison
    if not rho < 1:
        raise ZeroDivisionError("preconditioned linear solve: contraction >= 1")
    Yr = mv(Y, r)
    nYr = [arb(abs(v).upper()) for v in Yr]
    if not all(v.is_finite() for v in nYr):
        raise ZeroDivisionError("non-finite residual in the linear solve")
    n = nYr[0] if nYr[0] > nYr[1] else nYr[1]
    e = arb((n / (1 - rho)).upper())
    # componentwise refinement: e_i <= |Y r|_i + row_i * ||e||
    out = []
    for i in range(2):
        ei = nYr[i] + rows[i] * e
        out.append(xm[i] + arb(0, ei.upper()))
    return out


# --- E2 = g'(a)/a without division ---------------------------------------------------
# For a symmetric input, m(y) = E[X | Y = y] is odd, so
#     g'(x) = x - int phi(y - x) m(y) dy = x - e^{-x^2/2} int phi(y) sinh(x y) m(y) dy,
# hence g'(a)/a = 1 - int phi(t) K(a, t) m(t) dt with K = e^{-a^2/2} t shc(a t), shc(z) = sinh(z)/z,
# an entire function of a. Its a-derivative is K_a = -a K + e^{-a^2/2} t^2 shc'(a t).
I_ = acb(0, 1)


def shc(z):
    return (I_ * z).sinc()


def dshc(z):
    """shc'(z) = (z cosh z - sinh z)/z^2 = sum_{k>=1} 2k z^(2k-1)/(2k+1)!."""
    if float(abs(z).upper()) > 1.5:
        return (z.cosh() - shc(z)) / z
    tot = acb(0)
    zk = z
    z2 = z * z
    fact = arb(6)                                      # (2k+1)! for k = 1
    for k in range(1, 30):
        tot += 2 * k * zk / fact
        zk = zk * z2
        fact = fact * (2 * k + 2) * (2 * k + 3)
    # remainder: |2k z^(2k-1)/(2k+1)!| for k >= 30, ratio <= |z|^2/(62*63) < 1/2
    rem = 2 * 60 * arb(abs(z).upper()) ** 59 / fact * 2
    return tot + acb(arb(0, rem.upper()), arb(0, rem.upper()))


def _tail_poly(c0, c1, c2, a, L):
    """2 int_L^inf (c0 + c1 t + c2 t^2) phi(t - a) dt, a >= 0 (bounds the |t| > L tails of
    P(|t|) (phi(t-a) + phi(t+a))/2 integrated over both sides)."""
    M = arb(L) - arb(arb(a).abs_upper())
    aa = arb(arb(a).abs_upper())
    q = (M / arb(2).sqrt()).erfc() / 2
    ph = (-M * M / 2).exp() / (2 * arb.pi()).sqrt()
    m0, m1, m2 = q, ph, M * ph + q                    # int_M^inf s^k phi(s) ds
    # (s + a)^k expansions
    t0 = m0
    t1 = m1 + aa * m0
    t2 = m2 + 2 * aa * m1 + aa * aa * m0
    return 2 * (c0 * t0 + c1 * t1 + c2 * t2)


def E2_parts(m, A, a, ds=None, dp=None, deriv_a=False):
    """Returns  int phi K m  (ds=dp=None, deriv_a=False),
    or the directional derivative  int phi K dm  along (ds, dp)  (at fixed kernel),
    or  int phi K_a m  (deriv_a=True)."""
    A, a = arb(A), arb(a)
    O = [acb(o) for o in O0(A, a)]                    # x = 0: t + O_j = t - x_j
    X = [acb(x) for x in m.xs]
    P = [acb(p) for p in m.ps]
    c = acb(m.c)
    ea = (-acb(a) * acb(a) / 2).exp()
    aa = acb(a)
    if ds is not None:
        DS = [acb(v) for v in ds]
        DP = [acb(v) for v in dp]

    def f(t, analytic):
        if ds is None:
            S = num = 0
            for pj, oj, xj in zip(P, O, X):
                pe = pj * (-(t + oj) ** 2 / 2).exp()
                S += pe
                num += pe * xj
            mm_ = num / S
        else:
            _, mm_, _ = m._dmoments(O, X, P, DS, DP, t)
        if deriv_a:
            k = -aa * ea * t * shc(aa * t) + ea * t * t * dshc(aa * t)
        else:
            k = ea * t * shc(aa * t)
        return c * (-t * t / 2).exp() * k * mm_

    L = m.L
    Am = arb(A.abs_upper())
    am = arb(a.abs_upper())
    if ds is None:
        # |K phi| <= |t| (phi(t-a)+phi(t+a))/2 and |m| <= A; with K_a: (a|t| + t^2)(...)/2
        T = _tail_poly(0, Am * am, Am, a, L) if deriv_a else _tail_poly(0, Am, 0, a, L)
    else:
        K0, K1 = m._dir_consts(ds, dp)
        # |dm| <= 2A R + K1, R = K0 + K1(|t| + 2A)   (centered positions |X_j| <= A here)
        b0 = 2 * Am * (K0 + 2 * Am * K1) + K1
        b1 = 2 * Am * K1
        T = _tail_poly(0, b0, b1, a, L)
    kw = {} if m.rel_tol is None else {"rel_tol": m.rel_tol}
    val = integrate(f, -L, L, **kw)
    return val + arb(0, arb(T).abs_upper())


def dshc_z(z):
    """shc'(z)/z = sum_{k>=1} 2k z^(2k-2)/(2k+1)!  (entire)."""
    if float(abs(z).upper()) > 1.5:
        return dshc(z) / z
    tot = acb(0)
    zk = acb(1)
    z2 = z * z
    fact = arb(6)
    for k in range(1, 30):
        tot += 2 * k * zk / fact
        zk = zk * z2
        fact = fact * (2 * k + 2) * (2 * k + 3)
    rem = 2 * 60 * arb(abs(z).upper()) ** 58 / fact * 2
    return tot + acb(arb(0, rem.upper()), arb(0, rem.upper()))


def _tail_poly3(c0, c1, c2, c3, a, L):
    """2 int_L^inf (c0 + c1 t + c2 t^2 + c3 t^3) phi(t - a) dt."""
    M = arb(L) - arb(arb(a).abs_upper())
    aa = arb(arb(a).abs_upper())
    q = (M / arb(2).sqrt()).erfc() / 2
    ph = (-M * M / 2).exp() / (2 * arb.pi()).sqrt()
    m0, m1, m2, m3 = q, ph, M * ph + q, (M * M + 2) * ph
    t0 = m0
    t1 = m1 + aa * m0
    t2 = m2 + 2 * aa * m1 + aa * aa * m0
    t3 = m3 + 3 * aa * m2 + 3 * aa * aa * m1 + aa ** 3 * m0
    return 2 * (c0 * t0 + c1 * t1 + c2 * t2 + c3 * t3)


def Isa2a(m, x, o, a):
    """(d/da i(x) for the inner pair +-a moving apart at unit rate) / (2a), at fixed x, division-free:
    p_i (e_{+a} + e_{-a}) = 2 p_i e^{-(y^2+a^2)/2} cosh(a y), whose a-derivative over 2a is
    p_i e^{-(y^2+a^2)/2} (y^2 shc(a y) - cosh(a y))."""
    O = [acb(v) for v in o]
    P = [acb(p) for p in m.ps]
    pi_ = P[1]
    c = acb(m.c)
    xa, aa = acb(x), acb(a)

    def f(t, analytic):
        y = xa + t
        S = 0
        for pj, oj in zip(P, O):
            S += pj * (-(t + oj) ** 2 / 2).exp()
        Ey = (-(y * y + aa * aa) / 2).exp()
        num = pi_ * Ey * (y * y * shc(aa * y) - (aa * y).cosh())
        return c * (-t * t / 2).exp() * num / S

    # |num|/S <= p_i ((|t|+A)^2 + 1) (e_+ + e_-)/(2 S) <= p_i ((|t|+A)^2 + 1) (M_1 + M_2)/2
    Mb = m._ratio_bounds()
    B = arb(m.ps[1].abs_upper()) * (Mb[1] + Mb[2]) / 2
    L, A = arb(m.L), arb(m.A.abs_upper())
    Q = (L / arb(2).sqrt()).erfc() / 2
    ph = (-L * L / 2).exp() / (2 * arb.pi()).sqrt()
    T = 2 * B * ((A * A + 1) * Q + 2 * A * ph + L * ph + Q)
    kw = {} if m.rel_tol is None else {"rel_tol": m.rel_tol}
    return -integrate(f, -m.L, m.L, **kw) + arb(0, T.abs_upper())


def E2u_part(m, A, a):
    """d/du of int phi K m (u = a^2), i.e. (int phi K_a m + int phi K dm_Sa) / (2a), division-free."""
    A, a = arb(A), arb(a)
    O = [acb(o) for o in O0(A, a)]
    X = [acb(x) for x in m.xs]
    P = [acb(p) for p in m.ps]
    pi_ = P[1]
    c = acb(m.c)
    aa = acb(a)
    ea = (-aa * aa / 2).exp()

    def f(t, analytic):
        S = num = 0
        for pj, oj, xj in zip(P, O, X):
            pe = pj * (-(t + oj) ** 2 / 2).exp()
            S += pe
            num += pe * xj
        mm_ = num / S
        z = aa * t
        sh, ch = shc(z), z.cosh()
        E = (-(t * t + aa * aa) / 2).exp()
        dN = pi_ * E * (t * sh * (1 - aa * aa) + t * ch)          # (d N / da)/(2a), N = sum p_j x_j e_j
        dS = pi_ * E * (t * t * sh - ch)                           # (d S / da)/(2a)
        dm = (dN - mm_ * dS) / S
        K = ea * t * sh
        Ka2a = -K / 2 + ea * t * t * t * dshc_z(z) / 2             # K_a / (2a)
        return c * (-t * t / 2).exp() * (Ka2a * mm_ + K * dm)

    # |K| <= |t| C(t), |K_a/(2a)| <= (|t|/2 + |t|^3/2) C(t), C(t) = (phi(t-a) + phi(t+a))/(2 phi(t));
    # |dm| <= B ((2 + a^2)|t| + A (t^2 + 1)), B = p_i (M_1 + M_2)/2;  |m| <= A
    Mb = m._ratio_bounds()
    B = arb(m.ps[1].abs_upper()) * (Mb[1] + Mb[2]) / 2
    Am, am = arb(A.abs_upper()), arb(a.abs_upper())
    # |t| * B((2+a^2)|t| + A t^2 + A) + A(|t|/2 + |t|^3/2)
    T = _tail_poly3(0, B * Am + Am / 2, B * (2 + am * am), B * Am + Am / 2, a, m.L)
    kw = {} if m.rel_tol is None else {"rel_tol": m.rel_tol}
    return integrate(f, -m.L, m.L, **kw) + arb(0, arb(T).abs_upper())


def Eu_vec(m, A, a):
    """dE/du at fixed z, u = a^2 (division-free)."""
    e2 = -E2u_part(m, A, a)
    e1 = E2_val(m, A, a) / 2 + Isa2a(m, a, Oa(A, a), a) - Isa2a(m, A, OA(A, a), a)
    return [e1, e2]


def E2_val(m, A, a):
    return 1 - E2_parts(m, A, a)


# --- equations -------------------------------------------------------------------
def E_vec(m, A, a):
    oa, oA = Oa(A, a), OA(A, a)
    return [m.i(a, oa) - m.i(A, oA), E2_val(m, A, a)]


def J_mat(m, A, a):
    oa, oA = Oa(A, a), OA(A, a)
    J11 = m.di_dir(a, SA(), Z4(), oa) - m.dg(A, oA) - m.di_dir(A, SA(), Z4(), oA)
    J12 = m.di_dir(a, Z4(), W4(), oa) - m.di_dir(A, Z4(), W4(), oA)
    J21 = -E2_parts(m, A, a, SA(), Z4())
    J22 = -E2_parts(m, A, a, Z4(), W4())
    return [[J11, J12], [J21, J22]]


def Ea_vec(m, A, a):
    """Partial derivative of E with respect to the parameter a at fixed z = (A, q)."""
    oa, oA = Oa(A, a), OA(A, a)
    e1 = m.dg(a, oa) + m.di_dir(a, Sa(), Z4(), oa) - m.di_dir(A, Sa(), Z4(), oA)
    e2 = -E2_parts(m, A, a, deriv_a=True) - E2_parts(m, A, a, Sa(), Z4())
    return [e1, e2]


def z_point(a, zguess):
    """Enclosure of z(a) at an exact a > 0 (Newton, then 2-D Krawczyk). Also z'(a) (midpoint)."""
    a = arb(a)
    z = [arb(zguess[0]), arb(zguess[1])]
    for _ in range(40):
        m = mix4(z[0], a, z[1])
        E = E_vec(m, z[0], a)
        J = mid2(J_mat(m, z[0], a))
        st = mv(inv2(J), E)
        z = [arb((z[k] - st[k]).mid()) for k in range(2)]
        if max(abs(float(s.mid())) for s in st) < 2.0 ** (-ctx.prec + 12):
            break
    r = arb(2) ** (-ctx.prec + 30)
    Zb = [arb(z[0], r), arb(z[1], r)]
    m = mix4(z[0], a, z[1])
    E = E_vec(m, z[0], a)
    Jp = J_mat(m, z[0], a)
    Y = inv2(mid2(Jp))
    JZ = J_mat(mix4(Zb[0], a, Zb[1]), Zb[0], a)
    YJ = mm(Y, JZ)
    I_YJ = [[(1 if i == j else 0) - YJ[i][j] for j in range(2)] for i in range(2)]
    YE = mv(Y, E)
    corr = mv(I_YJ, [Zb[0] - z[0], Zb[1] - z[1]])
    K = [z[k] - YE[k] + corr[k] for k in range(2)]
    for k in range(2):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise RuntimeError(f"point Krawczyk failed at a = {a}")
    Dp = mv(inv2(mid2(Jp)), Ea_vec(m, z[0], a))
    return K, [-float(Dp[0].mid()), -float(Dp[1].mid())]


class StepFail(Exception):
    pass


def branch_box(a_lo, a_hi, zguess, grow=1.5, umode=False):
    """Parametric Krawczyk on the a-ball [a_lo, a_hi]. Returns a dict with the solution box K,
    the enclosure D of z'(a) over the ball, and the point data at the midpoint."""
    if umode:
        # parameter u = a^2 on [a_lo, a_hi] (here a_lo, a_hi are values of u)
        ub = hull(a_lo, a_hi)
        um = arb(ub.mid())
        eps = arb(ub.rad())
        ab = hull(arb(a_lo).sqrt(), arb(a_hi).sqrt())
        am = um.sqrt()
    else:
        ab = hull(a_lo, a_hi)
        am = arb(ab.mid())
        eps = arb(ab.rad())
    E_ = sym(eps)
    Zm, Dpt = z_point(am, zguess)
    if umode:
        Dpt = [d / (2 * float(am)) for d in Dpt]
    zc = [arb(Zm[0].mid()), arb(Zm[1].mid())]
    tiny = arb(2) ** (-ctx.prec + 34)
    Zb = [arb(zc[k], arb(abs(Dpt[k]) * grow) * eps + tiny) for k in range(2)]
    # E(zc; a) for a in ab: value at am plus dE/da (at fixed zc) times [-eps, eps]
    Ec = E_vec(mix4(zc[0], am, zc[1]), zc[0], am)
    mEa = mix4(zc[0], ab, zc[1], TOL_BALL)
    Ea_c = Eu_vec(mEa, zc[0], ab) if umode else Ea_vec(mEa, zc[0], ab)
    mB = mix4(Zb[0], ab, Zb[1], TOL_BALL)
    JB = J_mat(mB, Zb[0], ab)
    Y = inv2(mid2(JB))
    YJ = mm(Y, JB)
    I_YJ = [[(1 if i == j else 0) - YJ[i][j] for j in range(2)] for i in range(2)]
    # Y E(zc; a) in Y E(zc; am) + (Y dE/da) [-eps, eps]: the scalar factor is common to both rows
    YEc, YEa = mv(Y, Ec), mv(Y, Ea_c)
    YE = [YEc[k] + YEa[k] * E_ for k in range(2)]
    corr = mv(I_YJ, [Zb[0] - zc[0], Zb[1] - zc[1]])
    K = [zc[k] - YE[k] + corr[k] for k in range(2)]
    for k in range(2):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise StepFail(f"parametric Krawczyk failed (component {k}: K {K[k].str(6)}, box {Zb[k].str(6)})")
    if not (K[1] > 0 and K[1] < 1 and arb(ab.upper()) < K[0]):          # physical a < A (also in u-mode)
        raise StepFail("solution box outside the admissible region")
    mK = mix4(K[0], ab, K[1], TOL_BALL)
    JK = J_mat(mK, K[0], ab)
    EaK = Eu_vec(mK, K[0], ab) if umode else Ea_vec(mK, K[0], ab)
    D = solve_lin(JK, [-e for e in EaK])
    return {"ab": ab, "am": am, "eps": eps, "Zm": Zm, "K": K, "D": D, "mK": mK, "Dpt": Dpt}


def tot_dir(D):
    """Direction (ds, dp) of the branch derivative d/da."""
    dA, dq = D
    return [-dA, arb(-1), arb(1), dA], [dq * w for w in W4()]


def scan_pieces(fn, x0, x1, w, sign_ok, cap_pieces=200):
    """Extend from x0 towards x1 (either direction) in pieces of width w while sign_ok(fn(piece)).
    Returns the farthest point reached (x0 if the first piece fails)."""
    x = x0
    direction = 1 if x1 > x0 else -1
    for _ in range(cap_pieces):
        nx = x + direction * w
        if (direction > 0 and nx > x1) or (direction < 0 and nx < x1):
            nx = x1
        if nx == x:
            break
        piece = hull(arb(min(x, nx)), arb(max(x, nx)))
        if not sign_ok(fn(piece)):
            break
        x = nx
    return x


def branch_coeffs(mK, x, o, umode=False, ab=None):
    """Coefficients of d/da i(x) (or d/du, u = a^2) along the branch at fixed x: c_A dA + c_a + c_q dq."""
    c2 = Isa2a(mK, x, o, ab) if umode else mK.di_dir(x, Sa(), Z4(), o)
    return (mK.di_dir(x, SA(), Z4(), o), c2, mK.di_dir(x, Z4(), W4(), o))


def bnb(segs, mM, Am_pt, am, C0, mK, Ab, ab, E_, D, cA, curv, max_boxes=6000, umode=False):
    """cA = (c_A, c_a, c_q) at x = A, including g'(A) in c_A."""
    dA, dq = D
    stack = list(segs)
    boxes = 0
    while stack:
        a, b = stack.pop()
        sm = arb(((a + b) / 2).mid())
        rho = arb(max(((b - a) / 2).upper(), (sm - a).upper(), (b - sm).upper()))
        Gm = mM.i(sm * Am_pt, offs(Am_pt, am, sm)) - C0
        xb = sm * Ab
        ob = offs(Ab, ab, sm)
        dgx = mK.dg(xb, ob)
        c1, c2, c3 = branch_coeffs(mK, xb, ob, umode, ab)
        Ts = dA * (sm * dgx + c1 - cA[0]) + (c2 - cA[1]) + dq * (c3 - cA[2])
        G = Gm + Ts * E_
        U = G + abs(Ab * dgx) * rho + curv * rho * rho / 2
        boxes += 1
        if U < 0:
            continue
        if boxes > max_boxes or not (G < 0):
            raise StepFail(f"B&B failed at sigma in [{float(a):.4f}, {float(b):.4f}], G = {G.str(5)}, boxes {boxes}")
        stack += [(a, arb(sm)), (arb(sm), b)]
    return boxes


def step(a_lo, a_hi, zguess, g0_root=None, try_hermite=True, wp=0.02, reach=0.3, umode=False):
    """Certify the 4-point KKT conditions on the parameter ball [a_lo, a_hi] (u = a^2 if umode).

    Unconditional (g0_root=None): the claim holds for every a in the ball.
    Conditional (g0_root = enclosure K of the root a(A3) of G0 = g(0), unique in a Krawczyk ball
    containing [a_lo, a_hi] with G0 < 0 to its left): the origin argument uses g(0) <= 0, which
    the uniqueness gives only for a <= a(A3). The claim is then restricted to
    a in [a_lo, min(a_hi, a(A3))], and info["claim"] records it."""
    t0 = time.perf_counter()
    a_lo, a_hi = arb(a_lo), arb(a_hi)
    if g0_root is not None and not (arb(a_lo.lower()) <= arb(arb(g0_root).upper())):
        raise StepFail("conditional step entirely above the enclosure of a(A3): nothing to certify")
    bb = None
    for grow in (1.5, 3.0):
        try:
            bb = branch_box(a_lo, a_hi, zguess, grow, umode)
            break
        except StepFail as e:
            last = e
    if bb is None:
        raise last
    ab, am, eps, Zm, K, D, mK = bb["ab"], bb["am"], bb["eps"], bb["Zm"], bb["K"], bb["D"], bb["mK"]
    E_ = sym(eps)
    # branch identity (review R02): the root at the right end of the ball lies in this box; the driver
    # checks that it also lies in the box of the next step
    Zhi, _ = z_point(a_hi.sqrt() if umode else a_hi, [arb(Zm[0].mid()), arb(Zm[1].mid())])
    if not (K[0].contains(Zhi[0]) and K[1].contains(Zhi[1])):
        raise StepFail("end-point root not inside the solution box")
    Ab, qb = K
    Alo, Ahi = arb(Ab.lower()), arb(Ab.upper())
    info = {"alo": float(a_lo), "ahi": float(a_hi), "A_lo": float(Alo), "A_hi": float(Ahi),
            "A_mid": float(Zm[0].mid()), "q_mid": float(Zm[1].mid()),
            "dA": float(D[0].mid()), "dq": float(D[1].mid()),
            "claim": "all parameters in the ball" if g0_root is None else "only a <= a(A3)",
            "K_box": [x.str(30, radius=True) for x in K], "K_iv": [exact_interval(x) for x in K], "Zhi_box": [x.str(30, radius=True) for x in Zhi]}
    if umode:
        # from here on a_lo, a_hi are the ends of the a-ball (the step parameter is u = a^2)
        a_lo, a_hi = arb(ab.lower()), arb(ab.upper())
        info["umode"] = True

    # point data at a = am
    mM = mix4(Zm[0], am, Zm[1])
    C0 = mM.i(Zm[0], OA(Zm[0], am))
    # near A
    oAb = OA(Ab, ab)
    dgA = mK.dg(Ab, oAb)
    if not dgA > 0:
        raise StepFail(f"g'(A) not > 0: {dgA.str(5)}")
    M2 = M2_bound(Ab)
    deltaA = arb(dgA.lower()) / M2 * arb("0.9")
    c1, c2, c3 = branch_coeffs(mK, Ab, oAb, umode, ab)
    cA = (dgA + c1, c2, c3)
    curv = Ahi * Ahi * M2

    # inner region: Hermite and/or local concavity around a
    xmax = 0.9 * float(Alo)
    dH = 0.0

    def offs_abs(X):          # x an absolute point or interval, independent of the parameters
        return [X + Ab, X + ab, X - ab, X - Ab]

    def offs_rel(U):          # x = a + u
        return [Ab + ab + U, 2 * ab + U, U, ab - Ab + U]

    if try_hermite:
        dH = scan_pieces(lambda X: mK.mv_x(4, X, offs_abs), 0.0, min(xmax, float(a_hi) + reach), wp,
                         lambda v: v < 0)
    hermite = bool(arb(dH) >= arb(a_hi.upper()))       # exact: the scan covers [0, dH] exactly

    # local concavity in u = x - a (offsets keep the correlation between x and the support a);
    # the evaluation point a + u_c is a ball in a, the mean-value form is taken in u
    def d2g_rel(U):
        uc = arb(arb(U).mid())
        return mK.d2g(ab + uc, offs_rel(uc)) + mK.d3g(ab + U, offs_rel(U)) * (U - uc)

    uR = scan_pieces(d2g_rel, 0.0, reach, wp / 2, lambda v: v < 0)
    uL = scan_pieces(d2g_rel, 0.0, -min(reach, float(a_lo)), wp / 2, lambda v: v < 0) if not hermite else 0.0
    loc_ok = uR > 0 and (hermite or uL < 0)
    # right end of the covered region, as a lower bound on sigma
    s_cands = []
    if hermite:
        s_cands.append(arb((arb(dH) / Ahi).lower()))
    if uR > 0:
        s_cands.append(arb(((ab + arb(uR)) / Ab).lower()))
    if not s_cands or not (hermite or loc_ok):
        raise StepFail(f"no cover around a (Hermite to {dH:.3f}, uR {uR:.3f}, uL {uL:.3f})")
    s_lo = max(s_cands, key=lambda v: float(v))
    segs = []
    inner = "hermite"
    if not hermite:
        inner = "local"
        x_start = 0.0
        if g0_root is not None:
            # for a <= a(A3) only: g(0) <= 0, g'(0) = 0 and g'' < 0 on [0, d0] give g < 0 on (0, d0]
            x_start = scan_pieces(lambda X: mK.mv_x(2, X, offs_abs), 0.0, float(a_lo), wp / 2,
                                  lambda v: v < 0)
            inner = "local+origin"
        s_b = arb(((ab + arb(uL)) / Ab).upper())
        s_a = arb(0) if x_start == 0.0 else arb((arb(x_start) / Ahi).lower())
        if s_a < s_b:
            segs.append((s_a, s_b))
    xR = float(s_lo) * float(Ahi)
    s_hi = arb((1 - deltaA / Ahi).upper())
    if not s_lo < s_hi:
        raise StepFail("regions overlap unexpectedly")
    segs.append((s_lo, s_hi))
    boxes = bnb(segs, mM, Zm[0], am, C0, mK, Ab, ab, E_, D, cA, curv, umode=umode)
    info.update(inner=inner, xR=xR, dH=dH, deltaA=float(deltaA), boxes=boxes, time=time.perf_counter() - t0)
    return info


# --- A3: g(0) = 0 along the branch ------------------------------------------------
def G0_point(a, zguess):
    a = arb(a)
    Zm, Dpt = z_point(a, zguess)
    m = mix4(Zm[0], a, Zm[1])
    o0, oA = O0(Zm[0], a), OA(Zm[0], a)
    G = m.i(arb(0), o0) - m.i(Zm[0], oA)
    D = [arb(Dpt[0]), arb(Dpt[1])]
    ds, dp = tot_dir(D)
    dG = m.di_dir(arb(0), ds, dp, o0) - (D[0] * m.dg(Zm[0], oA) + m.di_dir(Zm[0], ds, dp, oA))
    return G, dG, Zm


def A3_candidate(a, zguess):
    a = arb(a)
    for _ in range(30):
        G, dG, Zm = G0_point(a, zguess)
        st = (G / dG).mid()
        a = arb((a - st).mid())
        zguess = [arb(Zm[0].mid()), arb(Zm[1].mid())]
        if abs(float(st)) < 2.0 ** (-ctx.prec + 14):
            break
    return a, zguess


def A3_krawczyk(astar, r, zguess):
    astar = arb(astar)
    r = arb(r)
    X = arb(astar, r)
    G, dGm, Zs = G0_point(astar, zguess)
    bb = branch_box(arb(X.lower()), arb(X.upper()), zguess, 3.0)
    K, D, mK = bb["K"], bb["D"], bb["mK"]
    o0, oA = O0(K[0], X), OA(K[0], X)
    z1, z2, z3 = branch_coeffs(mK, arb(0), o0)
    c1, c2, c3 = branch_coeffs(mK, K[0], oA)
    dgA = mK.dg(K[0], oA)
    dGX = D[0] * (z1 - dgA - c1) + (z2 - c2) + D[1] * (z3 - c3)       # factored: no wrapping in D
    Y = 1 / arb(dGm.mid())
    KX = astar - Y * G + (1 - Y * dGX) * (X - astar)
    proved = KX.lower() > X.lower() and KX.upper() < X.upper()
    return proved, KX, dGX, K, D


def identity_checks(steps, a_switch, Xbox=None, Z0=None):
    """Branch identity (review R02): within each phase, the root enclosure at the right end of every step
    lies in the solution box of the next step, so that consecutive boxes contain the same root at the
    shared end point and A(a) is continuous (the coverage of [A2, A3] uses the intermediate value theorem);
    the root at a = a_switch lies in the boxes of the u-step and of the a-step that contain it; the root at
    the end of the last (conditional) step lies in the box of the A3 Krawczyk test. Z0: the root at a = 0, checked
    against the ternary certificate, lies in the box of the first u-step."""
    old = ctx.prec
    ctx.prec = 200
    try:
        n = 0
        if Z0 is not None:
            # the start (review of quadrature_two_ring 19c78bb, finding 1): the root at a = 0, checked against
            # the preceding certificate, lies in the box of the first u-step, which starts at u = 0; the
            # root is unique in that box, so the continued branch starts at the certified transition
            s0 = [s_ for s_ in steps if s_["mode"] == "u"][0]
            require(arb(s0["lo_exact"]).is_zero(), "the first u-step starts at u = 0")
            K0 = [IV(v) for v in s0["K_iv"]]
            require(all(K0[k].contains(Z0[k]) for k in range(2)), "the start root lies in the first u-step box")
            n += 1
        for mode in ("u", "a"):
            ss = [s_ for s_ in steps if s_["mode"] == mode]
            for a_, b_ in zip(ss[:-1], ss[1:]):
                require(a_["hi_exact"] == b_["lo_exact"], f"{mode}-steps not contiguous at {a_['hi_exact']}")
                Kn = [IV(v) for v in b_["K_iv"]]
                Zh = [arb(x) for x in a_["Zhi_box"]]
                require(Kn[0].contains(Zh[0]) and Kn[1].contains(Zh[1]),
                        f"branch identity fails at {mode} = {a_['hi_exact']}")
                n += 1
        us = [s_ for s_ in steps if s_["mode"] == "u"]
        as_ = [s_ for s_ in steps if s_["mode"] == "a"]
        u_sw = arb(a_switch) ** 2
        su = [s_ for s_ in us if arb(s_["lo_exact"]) <= u_sw and u_sw <= arb(s_["hi_exact"])]
        require(su and arb(as_[0]["lo_exact"]).contains(arb(a_switch)), "a u-step contains a_switch and the a-phase starts there")
        ctx.prec = 80
        Zsw, _ = z_point(arb(a_switch), [arb(as_[0]["A_mid"]), arb(as_[0]["q_mid"])])
        ctx.prec = 200
        for s_ in (su[-1], as_[0]):
            Kb = [IV(v) for v in s_["K_iv"]]
            require(Kb[0].contains(Zsw[0]) and Kb[1].contains(Zsw[1]), "branch identity at the u-a switch")
        if Xbox is not None:
            Zl = [arb(x) for x in steps[-1]["Zhi_box"]]
            require(Xbox[0].contains(Zl[0]) and Xbox[1].contains(Zl[1]),
                    "branch identity between the conditional steps and the A3 Krawczyk box")
        return n
    finally:
        ctx.prec = old


# --- driver ----------------------------------------------------------------------
def _continue(run, mode, p0, p_end, zg, w, w_max, w_min, root=None, p_cond=None, hermite_on=True):
    """Continuation in the parameter (u if mode == 'u', else a) from p0 to p_end.
    Steps whose left end is >= p_cond are conditional on a <= a(A3) (root = enclosure of a(A3)).
    Returns (reached_end, p, zg, hermite_on)."""
    p = arb(p0)
    umode = mode == "u"
    while p < p_end:
        phi = p + arb(w)
        if phi > p_end:
            phi = p_end
        cond = p_cond is not None and bool(p >= p_cond)
        if p_cond is not None and not cond and phi > p_cond:
            phi = p_cond
        try:
            info = step(p, phi, zg, g0_root=(root if cond else None), try_hermite=hermite_on, umode=umode)
        except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
            run.say(f"  fail {mode} [{float(p):.6e}, +{w:.2e}]: {e}")
            w /= 2
            if w < w_min:
                run.say(f"step size below {w_min:.0e}: stop")
                return False, p, zg, hermite_on
            continue
        info["mode"] = mode
        info["lo_exact"], info["hi_exact"] = p.str(30), phi.str(30)
        if run.steps and run.steps[-1].get("mode") == mode and \
                not box_contains(info["K_iv"], [arb(v) for v in run.steps[-1]["Zhi_box"]]):
            raise CertError(f"branch identity fails at {run.steps[-1]['hi_exact']} (review F02)")
        if info["inner"] != "hermite":
            hermite_on = False          # the fourth derivative changes sign below a from here on
        run.step(info)
        run.say(f"  ok {mode} [{info['alo']:.6e}, {info['ahi']:.6e}]  A [{info['A_lo']:.6f}, {info['A_hi']:.6f}]  "
                f"q {info['q_mid']:.5f}  {info['inner']:12s} boxes {info['boxes']:4d} {info['time']:.1f}s"
                f"{'  [claim only for a <= a(A3)]' if cond else ''}")
        p = phi
        dp_ = (info["ahi"] - info["alo"]) / 2
        zg = [arb(info["A_mid"] + info["dA"] * dp_), arb(info["q_mid"] + info["dq"] * dp_)]
        w = min(w * 1.4, w_max)
    return True, p, zg, hermite_on


def main(quick=False, a_switch_u=0.05):
    name = "four_point_continuation" + ("_quick" if quick else "")
    pre = read_prerequisite("ternary_continuation.txt")
    run = RunLog(name, ["kkt_arb.py", "four_point_continuation.py", "certio.py"], 80,
                 extra={"prerequisite_A2": prerequisite_meta(pre)})
    ok = False
    summary = {}
    try:
        T0 = time.perf_counter()
        ctx.prec = 80
        z0 = [arb("2.9074640718521515798"), arb("0.27650098565740340")]     # ternary branch at A2 (a guess)
        # the start: at a = 0 the system is the ternary system (F, H) at A2; its root is unique in the point
        # Krawczyk box Zs, so it is the certified (A2, p0(A2)) if these lie in Zs
        Zs, _ = z_point(arb(0), z0)
        if pre is not None or not quick:
            c = check_prerequisite(pre, "ternary_continuation", ("A2", "p0_A2"))
            require(Zs[0].contains(c["A2"]) and Zs[1].contains(c["p0_A2"]), "the start at a = 0 is the certified A2")
            run.say(f"a = 0: A = {Zs[0].str(20)}, q = {Zs[1].str(15)} contains the certified A2 and p0(A2)")
        z0 = [arb(Zs[0].mid()), arb(Zs[1].mid())]

        # A3: unique root of G0 = g(0) along the branch, with G0 < 0 before and > 0 after
        astar, zs = A3_candidate(arb("1.229"), [arb("4.0218"), arb("0.4157")])
        G, dG, Z3 = G0_point(astar, zs)       # Zs stays the start root at a = 0 (review of 8c2fb34, finding 1)
        run.say(f"A3 candidate: a* = {astar.str(18)}, A = {Z3[0].str(18)}, q = {Z3[1].str(12)}")
        rw = KX = D = None
        for r in (2e-3, 1e-3, 5e-4, 2e-4, 1e-4):
            proved, KXr, dGX, KZ, Dr = A3_krawczyk(astar, r, zs)
            Xbox = KZ
            run.say(f"  Krawczyk on G0, r = {r:.0e}: {proved}, G0'(X) in [{float(dGX.lower()):.4f}, "
                    f"{float(dGX.upper()):.4f}], A'(a) in [{float(Dr[0].lower()):.4f}, {float(Dr[0].upper()):.4f}]")
            if proved:
                rw, KX, D = r, KXr, Dr
                break
        require(rw is not None, "A3 Krawczyk test failed for all radii")
        X = arb(astar, rw)
        Gl, _, Zl = G0_point(arb(X.lower()), zs)
        Gr, _, Zr = G0_point(arb(X.upper()), zs)
        require(all(Xbox[k].contains(Zl[k]) and Xbox[k].contains(Zr[k]) for k in range(2)),
                "the end-point solutions of the sign checks are on the branch of the Krawczyk box")
        require(Gl < 0 and Gr > 0, "G0 signs at the ends of the Krawczyk ball")
        require(D[0] > 0, "A'(a) > 0 on the Krawczyk ball")
        summary["Xbox"] = [exact_interval(x) for x in Xbox]      # for the terminal link in verify_runs
        run.say(f"  G0(a* - r) = {Gl.str(5)} < 0, G0(a* + r) = {Gr.str(5)} > 0, A'(a) > 0 on X: "
                f"a(A3) is the unique root of G0 in X, G0 < 0 to its left")

        a_end = arb(KX.upper())               # the conditional steps reach past a(A3)
        a_cond = arb(X.lower())               # from here on: claim restricted to a <= a(A3)
        if quick:
            a_end, a_cond = arb(arb("0.3").upper()), None          # an exact end point

        # phase 1: u = a^2 from the bifurcation (u = 0 is the ternary input at A2)
        u_end = arb((arb(a_switch_u) ** 2).upper())    # the last a-ball reaches a_switch_u
        done, _, zg, herm = _continue(run, "u", arb(0), u_end, z0, 4e-4, 1e-3, 1e-8)
        require(done, "u-phase did not reach its end")
        # phase 2: a from a_switch_u (covered by the u-phase) to a_end
        done, a_reached, zg, herm = _continue(run, "a", arb(a_switch_u), a_end, zg, 2e-3, 1e-2, 1e-6,
                                              root=KX, p_cond=a_cond, hermite_on=herm)
        require(done and bool(a_reached >= a_end), "a-phase did not reach its end")
        nlink = identity_checks(run.steps, a_switch_u, None if quick else Xbox, Z0=Zs)
        run.say(f"branch identity: {nlink} shared end points checked, the u-a switch"
                + ("" if quick else ", and the link of the conditional steps to the A3 Krawczyk box"))
        if quick:
            run.say(f"\nquick run (partial range): the 4-point input satisfies KKT for every a in [0, {float(a_end):.4f}]; "
                    f"steps {len(run.steps)}, {time.perf_counter() - T0:.0f} s")
        else:
            run.say(f"\ncertified: for every a in [0, a(A3)] the 4-point input satisfies KKT "
                    f"(unconditional for a <= {float(a_cond):.10f}); steps {len(run.steps)}, {time.perf_counter() - T0:.0f} s")
        summary["a_cond"] = float(a_cond) if a_cond is not None else None

        if not quick:
            ctx.prec = 128
            astar128, zs128 = A3_candidate(astar, zs)
            # the radius must exceed the accuracy of the z(a) enclosure (about 3e-30 at 128 bits)
            proved = False
            for k in (95, 90, 80):
                proved, KX128, _, _, _ = A3_krawczyk(astar128, arb(2) ** -k, zs128)
                if proved:
                    break
            require(proved, "128-bit Krawczyk test for a(A3)")
            require(KX128.lower() > X.lower() and KX128.upper() < X.upper(), "128-bit enclosure inside X")
            Z128, _ = z_point(arb(KX128.mid()), zs128)
            require(Xbox[0].contains(Z128[0]) and Xbox[1].contains(Z128[1]),
                    "128-bit branch inside the 80-bit Krawczyk box")
            bb = branch_box(arb(KX128.lower()), arb(KX128.upper()), zs128, 3.0)
            run.say(f"a(A3) in {KX128.str(30, radius=True)}")
            run.say(f"A3 in {bb['K'][0].str(30, radius=True)}")
            run.say(f"q(A3) in {bb['K'][1].str(25, radius=True)}")
            summary.update(a_A3=KX128.str(30, radius=True), A3=bb["K"][0].str(30, radius=True),
                           q_A3=bb["K"][1].str(25, radius=True))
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
