"""Validated continuation of the 8-point CAID {-A, -a, -b, -c, c, b, a, A} of the AC-AWGN channel just above A6
(the start of the branch born when the mass at the origin of the 7-point input splits). NEW, FOR REVIEW: adapted
from six_point_continuation.py (u-phase only, one more pair of points).

Input: support {-A, -a, -b, -c, c, b, a, A}, probabilities (w, q/2, p/2, s/2, s/2, p/2, q/2, w),
w = (1 - q - p - s)/2. The branch is born at A6, where the mass p0 at the origin of the 7-point input splits into
the pair +-c (c = 0), with c^2 ~ 2.258 (A - A6), so A is not a good parameter there. We continue in u = c^2,
with unknowns z = (A, a, b, q, p, s) and
    E1 = i(a) - i(A),  E2 = g'(a),  E3 = i(b) - i(A),  E4 = g'(b),  E5 = i(c) - i(A),  E6 = g'(c)/c,
with E6 written without division (six_point_continuation.Kb_parts, here for the pair +-c) and the u-derivatives
division-free (six_point_continuation.Isb, dgu, E4u_part, with the mass index of the pair +-c). At u = 0 the
system is the 7-point system at A6 plus E6 = g''(0) = 0, whose Jacobian is nonsingular (H' != 0 at A6); its root
must contain the certified 7-point input at A6 (seven_point_continuation.txt).

One step on a ball of u proves, for every u in it:
  1. a unique solution z(u) in a box (parametric Krawczyk test), an enclosure of z'(u), and the root at the right
     end of the ball inside the box (branch identity: the driver links consecutive boxes);
  2. g < 0 on [0, A] except at c, b, a and A, by
     - inner region [0, c]: Hermite (g(+-c) = g'(+-c) = 0, g even: g'''' < 0 on [0, d], d >= c, gives g < 0 on
       [0, d] minus {c}), or local concavity around c plus a branch-and-bound on [0, c + uL];
     - local concavity g'' < 0 around c (right), b and a;
     - near A: g'(A) > 0 and |g''| <= M2;
     - in between: branch-and-bound in sigma = x/A with the mean-value form along the branch.
Every A in [A6, A(u_end)] is A(u) for some u in [0, u_end] (continuity of the branch), so the 8-point input is
the CAID there; it has eight distinct atoms for u > 0 (at u = 0 the pair merges with the origin).

Run: .venv/bin/python certify/eight_point_birth.py [--u-end U] [--chunks N] [--workers N]
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from flint import acb, arb, ctx  # noqa: E402
from kkt_arb import GaussMix, M2_bound, integrate  # noqa: E402
from certio import (read_prerequisite, prerequisite_meta, check_prerequisite, RunLog, CertError, require,  # noqa: E402
                    exit_status, exact_interval, IV, box_contains, _dyadic)
from four_point_continuation import hull, sym, scan_pieces, StepFail, shc, dshc, dshc_z, _tail_poly, _tail_poly3  # noqa: E402
from five_point_continuation import mid, mv, mm, inv, solve_lin, _f_up, _f_down  # noqa: E402

TOL_BALL = 2.0 ** -30
DFLOOR = 0.1
N = 6                                   # unknowns
NV = 7                                  # full variables (A, a, b, c, q, p, s)
JC = 3                                  # index of the point -c in the support (and of +c: JC + 1)

# certified 7-point input at A6 (seven_point_continuation.txt, run be2f168f): A, a, b, q, p, p0 (c = 0)
Z_A6 = ("6.978959428135654015688052984", "4.253498327215549531184276", "2.047541435881532881151517",
        "0.2636220123338015925144556", "0.2336132830565193659055409", "0.1128453440697409704253133")


# --- support, directions, offsets --------------------------------------------------------
def mix8(A, a, b, c, q, p, s, tol=None):
    if tol is None:
        tol = 2.0 ** -(ctx.prec - 20)
    A, a, b, c, q, p, s = (arb(x) for x in (A, a, b, c, q, p, s))
    w = (1 - q - p - s) / 2
    return GaussMix([-A, -a, -b, -c, c, b, a, A], [w, q / 2, p / 2, s / 2, s / 2, p / 2, q / 2, w], A, rel_tol=tol)


def Z8():
    return [arb(0)] * 8


def _S(j):
    """d(support)/d(x_j) for the pair j = 0 (A), 1 (a), 2 (b), 3 (c)."""
    v = [arb(0)] * 8
    v[j], v[7 - j] = arb(-1), arb(1)
    return v


def _W(j):
    """d(probabilities)/d(mass of the pair j = 1 (q), 2 (p), 3 (s)); w = (1 - q - p - s)/2."""
    h = arb(1) / 2
    v = [arb(0)] * 8
    v[0], v[7] = -h, -h
    v[j], v[7 - j] = h, h
    return v


DIRS = [(lambda: _S(0), Z8), (lambda: _S(1), Z8), (lambda: _S(2), Z8), (lambda: _S(3), Z8),
        (Z8, lambda: _W(1)), (Z8, lambda: _W(2)), (Z8, lambda: _W(3))]      # d/d(A, a, b, c, q, p, s)


def offs(A, a, b, c, sigma=0, tau=0, beta=0, gamma=0):
    """Offsets x - x_j for x = sigma*A + tau*a + beta*b + gamma*c and support (-A, -a, -b, -c, c, b, a, A)."""
    A, a, b, c = arb(A), arb(a), arb(b), arb(c)

    def lin(s, t, u, v):
        r = arb(0)
        for k, x in ((s, A), (t, a), (u, b), (v, c)):
            if k != 0:
                r = r + k * x
        return r
    return [lin(sigma + 1, tau, beta, gamma), lin(sigma, tau + 1, beta, gamma), lin(sigma, tau, beta + 1, gamma),
            lin(sigma, tau, beta, gamma + 1), lin(sigma, tau, beta, gamma - 1), lin(sigma, tau, beta - 1, gamma),
            lin(sigma, tau - 1, beta, gamma), lin(sigma - 1, tau, beta, gamma)]


def OA(A, a, b, c):
    return offs(A, a, b, c, 1, 0, 0, 0)


def Oa(A, a, b, c):
    return offs(A, a, b, c, 0, 1, 0, 0)


def Ob(A, a, b, c):
    return offs(A, a, b, c, 0, 0, 1, 0)


def Oc(A, a, b, c):
    return offs(A, a, b, c, 0, 0, 0, 1)


def O0(A, a, b, c):
    return offs(A, a, b, c, 0, 0, 0, 0)


# --- E6 = g'(c)/c without division (six_point_continuation.Kb_parts) -------------------------
def Kc_parts(m, c, o0, ds=None, dp=None, deriv_c=False):
    """int phi K m (default), or int phi K dm along (ds, dp) at fixed kernel, or int phi K_c m (deriv_c),
    with K = e^{-c^2/2} t shc(c t); o0 are the offsets at x = 0."""
    c = arb(c)
    O = [acb(o) for o in o0]
    X = [acb(x) for x in m.xs]
    P = [acb(p) for p in m.ps]
    cn = acb(m.c)
    cc = acb(c)
    ec = (-cc * cc / 2).exp()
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
        if deriv_c:
            k = -cc * ec * t * shc(cc * t) + ec * t * t * dshc(cc * t)
        else:
            k = ec * t * shc(cc * t)
        return cn * (-t * t / 2).exp() * k * mm_

    L = m.L
    Am = arb(m.A.abs_upper())
    cm = arb(c.abs_upper())
    if ds is None:
        T = _tail_poly(0, Am * cm, Am, c, L) if deriv_c else _tail_poly(0, Am, 0, c, L)
    else:
        K0, K1 = m._dir_consts(ds, dp)
        b0 = 2 * Am * (K0 + 2 * Am * K1) + K1
        b1 = 2 * Am * K1
        T = _tail_poly(0, b0, b1, c, L)
    kw = {} if m.rel_tol is None else {"rel_tol": m.rel_tol}
    val = integrate(f, -L, L, **kw)
    return val + arb(0, arb(T).abs_upper())


# --- derivatives in u = c^2 without division (pair +-c, mass P[JC] = P[JC + 1] = s/2 each) ----
# (six_point_continuation.Isb, dgu, E4u_part with the pair +-c)
def _pair_B(m):
    Mb = m._ratio_bounds()
    return arb(m.ps[JC].abs_upper()) * (Mb[JC] + Mb[JC + 1]) / 2


def Isc(m, x, o, c):
    """d i(x)/du at fixed x (u = c^2), division-free."""
    O = [acb(v) for v in o]
    P = [acb(p) for p in m.ps]
    pe = P[JC]
    cn = acb(m.c)
    xa, cc = acb(x), acb(c)

    def f(t, analytic):
        y = xa + t
        S = 0
        for pj, oj in zip(P, O):
            S += pj * (-(t + oj) ** 2 / 2).exp()
        Ey = (-(y * y + cc * cc) / 2).exp()
        num = pe * Ey * (y * y * shc(cc * y) - (cc * y).cosh())
        return cn * (-t * t / 2).exp() * num / S

    B = _pair_B(m)
    L, A = arb(m.L), arb(m.A.abs_upper())
    Q = (L / arb(2).sqrt()).erfc() / 2
    ph = (-L * L / 2).exp() / (2 * arb.pi()).sqrt()
    T = 2 * B * ((A * A + 1) * Q + 2 * A * ph + L * ph + Q)
    kw = {} if m.rel_tol is None else {"rel_tol": m.rel_tol}
    return -integrate(f, -m.L, m.L, **kw) + arb(0, T.abs_upper())


def dgu(m, x, o, c):
    """d g'(x)/du at fixed x (u = c^2), division-free: -int phi(t) dm_u(x + t) dt."""
    O = [acb(v) for v in o]
    X = [acb(v) for v in m.xs]
    P = [acb(p) for p in m.ps]
    pe = P[JC]
    cn = acb(m.c)
    xa, cc = acb(x), acb(c)

    def f(t, analytic):
        y = xa + t
        S = num = 0
        for pj, oj, xj in zip(P, O, X):
            e = pj * (-(t + oj) ** 2 / 2).exp()
            S += e
            num += e * xj
        mm_ = num / S
        z = cc * y
        sh, ch = shc(z), z.cosh()
        Ey = (-(y * y + cc * cc) / 2).exp()
        dN = pe * Ey * (y * sh * (1 - cc * cc) + y * ch)
        dS = pe * Ey * (y * y * sh - ch)
        return cn * (-t * t / 2).exp() * (dN - mm_ * dS) / S

    # |dm| <= B ((2 + c^2)|y| + A (y^2 + 1)), |y| <= |t| + A
    B = _pair_B(m)
    A, cm = arb(m.A.abs_upper()), arb(arb(c).abs_upper())
    k2 = 2 + cm * cm
    c0 = B * (k2 * A + A * (A * A + 1))
    c1 = B * (k2 + 2 * A * A)
    c2 = B * A
    T = _tail_poly(c0, c1, c2, 0, m.L)
    kw = {} if m.rel_tol is None else {"rel_tol": m.rel_tol}
    return -integrate(f, -m.L, m.L, **kw) + arb(0, arb(T).abs_upper())


def E6u_part(m, c, o0):
    """d/du of int phi K m (kernel K = e^{-c^2/2} t shc(c t), y = t), division-free."""
    O = [acb(v) for v in o0]
    X = [acb(v) for v in m.xs]
    P = [acb(p) for p in m.ps]
    pe = P[JC]
    cn = acb(m.c)
    cc = acb(c)
    ec = (-cc * cc / 2).exp()

    def f(t, analytic):
        S = num = 0
        for pj, oj, xj in zip(P, O, X):
            e = pj * (-(t + oj) ** 2 / 2).exp()
            S += e
            num += e * xj
        mm_ = num / S
        z = cc * t
        sh, ch = shc(z), z.cosh()
        E = (-(t * t + cc * cc) / 2).exp()
        dN = pe * E * (t * sh * (1 - cc * cc) + t * ch)
        dS = pe * E * (t * t * sh - ch)
        dm = (dN - mm_ * dS) / S
        K = ec * t * sh
        Kc2c = -K / 2 + ec * t * t * t * dshc_z(z) / 2
        return cn * (-t * t / 2).exp() * (Kc2c * mm_ + K * dm)

    B = _pair_B(m)
    Am, cm = arb(m.A.abs_upper()), arb(arb(c).abs_upper())
    T = _tail_poly3(0, B * Am + Am / 2, B * (2 + cm * cm), B * Am + Am / 2, c, m.L)
    kw = {} if m.rel_tol is None else {"rel_tol": m.rel_tol}
    return integrate(f, -m.L, m.L, **kw) + arb(0, arb(T).abs_upper())


def Eu_vec(m, A, a, b, c):
    """dE/du at fixed z, u = c^2 (division-free)."""
    oA, oa, ob, oc, o0 = OA(A, a, b, c), Oa(A, a, b, c), Ob(A, a, b, c), Oc(A, a, b, c), O0(A, a, b, c)
    sA = Isc(m, A, oA, c)
    e6 = 1 - Kc_parts(m, c, o0)
    return [Isc(m, a, oa, c) - sA, dgu(m, a, oa, c), Isc(m, b, ob, c) - sA, dgu(m, b, ob, c),
            e6 / 2 + Isc(m, c, oc, c) - sA, -E6u_part(m, c, o0)]


# --- equations ---------------------------------------------------------------------------
def E_vec(m, A, a, b, c):
    oA, oa, ob, oc, o0 = OA(A, a, b, c), Oa(A, a, b, c), Ob(A, a, b, c), Oc(A, a, b, c), O0(A, a, b, c)
    iA = m.i(A, oA)
    return [m.i(a, oa) - iA, m.dg(a, oa), m.i(b, ob) - iA, m.dg(b, ob), m.i(c, oc) - iA, 1 - Kc_parts(m, c, o0)]


def _col(m, A, a, b, c, k):
    """Column k (0: A, 1: a, 2: b, 3: c, 4: q, 5: p, 6: s) of the derivative of (E1, ..., E6), including the
    motion of the evaluation points A, a, b, c and of the kernel of E6."""
    oA, oa, ob, oc, o0 = OA(A, a, b, c), Oa(A, a, b, c), Ob(A, a, b, c), Oc(A, a, b, c), O0(A, a, b, c)
    ds, dp = DIRS[k][0](), DIRS[k][1]()
    dIA = m.di_dir(A, ds, dp, oA)
    c1 = m.di_dir(a, ds, dp, oa) - dIA
    c2 = m.dg_dir(a, ds, dp, oa)
    c3 = m.di_dir(b, ds, dp, ob) - dIA
    c4 = m.dg_dir(b, ds, dp, ob)
    c5 = m.di_dir(c, ds, dp, oc) - dIA
    c6 = -Kc_parts(m, c, o0, ds, dp)
    if k == 0:
        g = m.dg(A, oA)
        c1, c3, c5 = c1 - g, c3 - g, c5 - g
    if k == 1:
        c1 = c1 + m.dg(a, oa)
        c2 = c2 + m.d2g(a, oa)
    if k == 2:
        c3 = c3 + m.dg(b, ob)
        c4 = c4 + m.d2g(b, ob)
    if k == 3:
        c5 = c5 + m.dg(c, oc)
        c6 = c6 - Kc_parts(m, c, o0, deriv_c=True)
    return [c1, c2, c3, c4, c5, c6]


PAR = 3                     # parameter c (u = c^2 in the steps)
UNK = [0, 1, 2, 4, 5, 6]    # unknowns (A, a, b, q, p, s)


def full(par, z):
    v = [None] * NV
    v[PAR] = arb(par)
    for k, j in enumerate(UNK):
        v[j] = arb(z[k])
    return v


def mixv(v, tol=None):
    return mix8(*v, tol=tol)


def Ev(m, v):
    return E_vec(m, v[0], v[1], v[2], v[3])


def J_mat(m, v):
    cols = [_col(m, v[0], v[1], v[2], v[3], k) for k in UNK]
    return [[cols[j][i] for j in range(N)] for i in range(N)]


def Epar_vec(m, v, umode=True):
    return Eu_vec(m, v[0], v[1], v[2], v[3]) if umode else _col(m, v[0], v[1], v[2], v[3], PAR)


def z_point(par, zguess):
    """Enclosure of the unknowns at an exact c (Newton, then 6-D Krawczyk), and z'(c) (midpoint)."""
    par = arb(par)
    z = [arb(x) for x in zguess]
    for _ in range(40):
        v = full(par, z)
        m = mixv(v)
        st = mv(inv(mid(J_mat(m, v))), Ev(m, v))
        z = [arb((z[k] - st[k]).mid()) for k in range(N)]
        if max(abs(float(s.mid())) for s in st) < 2.0 ** (-ctx.prec + 12):
            break
    r = arb(2) ** (-ctx.prec + 34)
    Zb = [arb(x, r) for x in z]
    v = full(par, z)
    m = mixv(v)
    E = Ev(m, v)
    Y = inv(mid(J_mat(m, v)))
    vb = full(par, Zb)
    if not _domain_ok(vb):
        raise RuntimeError(f"point Krawczyk trial box outside the domain at c = {par}")
    YJ = mm(Y, J_mat(mixv(vb), vb))
    corr = mv([[(1 if i == j else 0) - YJ[i][j] for j in range(N)] for i in range(N)], [Zb[k] - z[k] for k in range(N)])
    YE = mv(Y, E)
    K = [z[k] - YE[k] + corr[k] for k in range(N)]
    for k in range(N):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise RuntimeError(f"point Krawczyk failed at c = {par}")
    Dp = mv(Y, Epar_vec(m, v, umode=False))
    return K, [-float(x.mid()) for x in Dp]


def _domain_ok(v):
    """The trial domain of a Jacobian enclosure (review of d8442ea, F1): GaussMix bounds hold for feasible realizations
    only, so before J is evaluated on a whole trial box every realization in it must be one: finite entries,
    0 < A, -b < c < b < a < A (c = 0 allowed: the two points +-c then merge), q, p, s > 0 and outer mass
    1 - q - p - s > 0."""
    A_, a_, b_, c_, q_, p_, s_ = v
    return bool(all(x.is_finite() for x in v) and A_ > 0 and -b_ < c_ and c_ < b_ and b_ < a_ and a_ < A_
                and q_ > 0 and p_ > 0 and s_ > 0 and q_ + p_ + s_ < 1)


def _admissible(v):
    """c = sqrt(u) >= 0 by construction (its ball may reach slightly below 0 by outward rounding), so only the
    order c < b < a < A and the masses are checked."""
    A_, a_, b_, c_, q_, p_, s_ = v
    return bool(c_ < b_ and b_ < a_ and a_ < A_ and q_ > 0 and p_ > 0 and s_ > 0 and q_ + p_ + s_ < 1)


def branch_box(lo, hi, zguess, grow=1.5):
    """Parametric Krawczyk on the u-ball [lo, hi] (u = c^2): solution box K, enclosure D of dz/du, full vectors
    (with c a ball)."""
    ub = hull(lo, hi)
    um = arb(ub.mid())
    eps = arb(ub.rad())
    E_ = sym(eps)
    pb = hull(arb(lo).sqrt(), arb(hi).sqrt())
    pm = um.sqrt()
    Zm, _ = z_point(pm, zguess)
    vm_ = full(pm, Zm)
    mm_ = mixv(vm_)
    Dpt = [-float(x.mid()) for x in mv(inv(mid(J_mat(mm_, vm_))), Eu_vec(mm_, *vm_[:4]))]
    zc = [arb(x.mid()) for x in Zm]
    tiny = arb(2) ** (-ctx.prec + 34)
    dmax = max(abs(d) for d in Dpt)
    Zb = [arb(zc[k], arb(max(abs(Dpt[k]), DFLOOR * dmax) * grow) * eps + tiny) for k in range(N)]
    vc = full(pm, zc)
    Ec = Ev(mixv(vc), vc)
    vcb = full(pb, zc)
    Epc = Epar_vec(mixv(vcb, TOL_BALL), vcb)
    if not all(Zb[k].contains(Zm[k]) for k in range(N)):
        raise StepFail("center root enclosure not inside the trial box")
    vB = full(pb, Zb)
    if not _domain_ok(vB):
        raise StepFail("trial box outside the domain")
    JB = J_mat(mixv(vB, TOL_BALL), vB)
    Y = [[arb(x.mid()) for x in row] for row in inv(mid(JB))]
    YJ = mm(Y, JB)
    I_YJ = [[(1 if i == j else 0) - YJ[i][j] for j in range(N)] for i in range(N)]
    YEc, YEp = mv(Y, Ec), mv(Y, Epc)
    corr = mv(I_YJ, [Zb[k] - zc[k] for k in range(N)])
    K = [zc[k] - (YEc[k] + YEp[k] * E_) + corr[k] for k in range(N)]
    for k in range(N):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise StepFail(f"parametric Krawczyk failed (component {k}: K {K[k].str(6)}, box {Zb[k].str(6)})")
    vK = full(pb, K)
    if not _admissible(vK):
        raise StepFail("solution box outside the admissible region")
    mK = mixv(vK, TOL_BALL)
    D = solve_lin(J_mat(mK, vK), [-e for e in Epar_vec(mK, vK)])
    dv = [None] * NV
    dv[PAR] = arb(1)
    for k, j in enumerate(UNK):
        dv[j] = D[k]
    vm = full(pm, Zm)
    return {"pb": pb, "pm": pm, "eps": eps, "Zm": Zm, "K": K, "D": D, "dv": dv, "vK": vK, "vm": vm, "mK": mK,
            "Dpt": Dpt}


def coeffs(m, x, o, c):
    """d i(x)/d(A, a, b, u, q, p, s) at fixed x (u = c^2)."""
    return [Isc(m, x, o, c) if k == PAR else m.di_dir(x, DIRS[k][0](), DIRS[k][1](), o) for k in range(NV)]


# --- one step ------------------------------------------------------------------------------
def bnb(segs, mM, vm, C0, mK, vK, E_, dv, cA, curv, max_boxes=8000):
    """g < 0 on sigma-segments, with the mean-value form along the branch (see six_point_continuation.bnb)."""
    Am, am, bm, cm = vm[0], vm[1], vm[2], vm[3]
    Ab, ab, bb, cb = vK[0], vK[1], vK[2], vK[3]
    stack = list(segs)
    boxes = 0
    while stack:
        lo, hi = stack.pop()
        sm = arb(((lo + hi) / 2).mid())
        rho = arb(max(((hi - lo) / 2).upper(), (sm - lo).upper(), (hi - sm).upper()))
        Gm = mM.i(sm * Am, offs(Am, am, bm, cm, sm)) - C0
        xb = sm * Ab
        ob = offs(Ab, ab, bb, cb, sm)
        dgx = mK.dg(xb, ob)
        c = coeffs(mK, xb, ob, cb)
        Ts = dv[0] * (sm * dgx + c[0] - cA[0])
        for k in range(1, NV):
            Ts = Ts + dv[k] * (c[k] - cA[k])
        G = Gm + Ts * E_
        U = G + abs(Ab * dgx) * rho + curv * rho * rho / 2
        boxes += 1
        if U < 0:
            continue
        if G < 0:
            SB = hull(lo, hi)
            h2 = arb(mK.d2g(SB * Ab, offs(Ab, ab, bb, cb, SB)).upper())
            if h2 < 0:
                h2 = arb(0)
            U = G + abs(Ab * dgx) * rho + arb(Ab.upper()) ** 2 * h2 * rho * rho / 2
            if U < 0:
                continue
        if boxes > max_boxes or not (G < 0):
            raise StepFail(f"B&B failed at sigma in [{float(lo):.4f}, {float(hi):.4f}], G = {G.str(5)}, boxes {boxes}")
        stack += [(lo, arb(sm)), (arb(sm), hi)]
    return boxes


def endpoint_record(x):
    """As seven_point_continuation.endpoint_record (review of d8442ea, F2): the exact dyadic interval of an end point
    (authoritative) and a decimal ball computed from it."""
    iv = exact_interval(x)
    old = ctx.prec
    ctx.prec = 400
    try:
        dec = _dyadic(iv[0]).union(_dyadic(iv[1])).str(30)
    finally:
        ctx.prec = old
    return dec, iv


def step(lo, hi, zguess, wp=0.02, reach=0.35, try_hermite=True):
    """Certify the 8-point KKT conditions for every u = c^2 in [lo, hi]."""
    t0 = time.perf_counter()
    lo, hi = arb(lo), arb(hi)
    bbx = None
    for grow in (1.5, 3.0):
        try:
            bbx = branch_box(lo, hi, zguess, grow)
            break
        except StepFail as e:
            last = e
    if bbx is None:
        raise last
    eps, Zm, dv, vK, vm, mK = bbx["eps"], bbx["Zm"], bbx["dv"], bbx["vK"], bbx["vm"], bbx["mK"]
    E_ = sym(eps)
    # branch identity: a tight enclosure of the root at the right end of the ball must lie in the solution box
    K = bbx["K"]
    Zhi, _ = z_point(hi.sqrt(), [arb(x.mid()) for x in Zm])
    for k in range(N):
        if not K[k].contains(Zhi[k]):
            raise StepFail(f"end-point root not inside the solution box (component {k})")
    Ab, ab, bb, cb = vK[0], vK[1], vK[2], vK[3]
    Alo, Ahi = arb(Ab.lower()), arb(Ab.upper())
    (lo_dec, lo_iv), (hi_dec, hi_iv) = endpoint_record(lo), endpoint_record(hi)
    info = {"mode": "u", "lo": float(lo), "hi": float(hi), "lo_exact": lo_dec, "hi_exact": hi_dec,
            "lo_iv": lo_iv, "hi_iv": hi_iv, "A_lo": float(Alo), "A_hi": float(Ahi),
            "K_box": [x.str(30, radius=True) for x in K], "K_iv": [exact_interval(x) for x in K],
            "Zhi_box": [x.str(30, radius=True) for x in Zhi],
            "s_lo": float(vK[6].lower()), "s_hi": float(vK[6].upper()),
            "z_mid": [float(x.mid()) for x in Zm], "D_mid": [float(x.mid()) for x in bbx["D"]],
            "claim": "all parameters in the ball"}

    Am, am, bm, cm = vm[0], vm[1], vm[2], vm[3]
    mM = mixv(vm)
    C0 = mM.i(Am, OA(Am, am, bm, cm))

    # near A
    oAb = OA(Ab, ab, bb, cb)
    dgA = mK.dg(Ab, oAb)
    if not dgA > 0:
        raise StepFail(f"g'(A) not > 0: {dgA.str(5)}")
    M2 = M2_bound(Ab)
    deltaA = arb(dgA.lower()) / M2 * arb("0.9")
    cA = coeffs(mK, Ab, oAb, cb)
    cA[0] = cA[0] + dgA
    curv = Ahi * Ahi * M2

    def offs_abs(X):                       # x absolute, independent of the parameters
        return [X + Ab, X + ab, X + bb, X + cb, X - cb, X - bb, X - ab, X - Ab]

    def rel(c):                            # x = c + U, c one of the support points (a ball)
        return lambda U: [Ab + c + U, ab + c + U, bb + c + U, cb + c + U, c - cb + U, c - bb + U, c - ab + U,
                          c - Ab + U]

    def d2g_rel(c):
        o = rel(c)

        def f(U):
            uc = arb(arb(U).mid())
            return mK.d2g(c + uc, o(uc)) + mK.d3g(c + U, o(U)) * (U - uc)
        return f

    # around a, b and c: local concavity in x - a, x - b, x - c
    gab = float((ab - bb).lower())
    gbc = float((bb - cb).lower())
    uRa = scan_pieces(d2g_rel(ab), 0.0, reach, wp / 2, lambda v: v < 0)
    uLa = scan_pieces(d2g_rel(ab), 0.0, -min(reach, 0.45 * gab), wp / 2, lambda v: v < 0)
    if not (uRa > 0 and uLa < 0):
        raise StepFail(f"no local concavity around a (uL {uLa:.3f}, uR {uRa:.3f})")
    uRb = scan_pieces(d2g_rel(bb), 0.0, min(reach, 0.45 * gab), wp / 2, lambda v: v < 0)
    uLb = scan_pieces(d2g_rel(bb), 0.0, -min(reach, 0.45 * gbc), wp / 2, lambda v: v < 0)
    if not (uRb > 0 and uLb < 0):
        raise StepFail(f"no local concavity around b (uL {uLb:.3f}, uR {uRb:.3f})")
    uRc = scan_pieces(d2g_rel(cb), 0.0, min(reach, 0.45 * gbc), wp / 8, lambda v: v < 0, cap_pieces=400)

    # inner region [0, c]: Hermite, or local concavity left of c plus the branch-and-bound from 0
    segs = []
    xmax = float(bb.lower()) * 0.9
    dH = scan_pieces(lambda X: mK.mv_x(4, X, offs_abs), 0.0, min(xmax, float(cb.upper()) + reach), wp,
                     lambda v: v < 0) if try_hermite else 0.0
    hermite = bool(arb(dH) >= arb(cb.upper()))
    if hermite:
        inner = "hermite"
        s_lo = arb((arb(dH) / Ahi).lower())
        if uRc > 0:
            s2 = arb(((cb + arb(uRc)) / Ab).lower())
            s_lo = s2 if s2 > s_lo else s_lo
    else:
        if not uRc > 0:
            raise StepFail(f"no local concavity right of c (uR {uRc:.3f})")
        uLc = scan_pieces(d2g_rel(cb), 0.0, -float(cb.lower()), wp / 8, lambda v: v < 0, cap_pieces=400)
        inner = "local"
        s_b = arb(((cb + arb(uLc)) / Ab).upper())
        if arb(0) < s_b:
            segs.append((arb(0), s_b))
        s_lo = arb(((cb + arb(uRc)) / Ab).lower())
        info["uLc"] = uLc
    # between c and b, between b and a, and between a and A
    s_cb = arb(((bb + arb(uLb)) / Ab).upper())
    if s_lo < s_cb:
        segs.append((s_lo, s_cb))
    s_ba = arb(((bb + arb(uRb)) / Ab).lower())
    s_ab = arb(((ab + arb(uLa)) / Ab).upper())
    if s_ba < s_ab:
        segs.append((s_ba, s_ab))
    s_c = arb(((ab + arb(uRa)) / Ab).lower())
    s_d = arb((1 - deltaA / Ahi).upper())
    if not s_c < s_d:
        raise StepFail("regions overlap unexpectedly")
    segs.append((s_c, s_d))
    boxes = bnb(segs, mM, vm, C0, mK, vK, E_, dv, cA, curv)
    info.update(inner=inner, dH=dH, uLa=uLa, uRa=uRa, uLb=uLb, uRb=uRb, uRc=uRc, deltaA=float(deltaA), boxes=boxes,
                time=time.perf_counter() - t0)
    return info


def identity_checks(steps, Z0):
    """Branch identity: the root at u = 0, checked against the 7-point certificate, lies in the box of the first
    step, which starts at u = 0; consecutive steps are contiguous (equal dyadic end points) and the root at each
    shared end point lies in both boxes; the root at the end of every step, the last included, lies in its own box
    (review of d8442ea, F5). Returns the number of links checked."""
    old = ctx.prec
    ctx.prec = 200
    try:
        require(steps[0]["lo_iv"] == exact_interval(arb(0)), "the first step starts at u = 0")
        for j, s_ in enumerate(steps):
            require(box_contains(s_["K_iv"], [arb(x) for x in s_["Zhi_box"]]),
                    f"step {j}: end-point root not in its own solution box")
        K0 = [IV(v) for v in steps[0]["K_iv"]]
        require(all(K0[k].contains(Z0[k]) for k in range(N)), "the start root lies in the first step box")
        n = 1
        for a_, b_ in zip(steps[:-1], steps[1:]):
            require(a_["hi_iv"] == b_["lo_iv"], f"steps not contiguous at {a_['hi_exact']}")
            Kn = [IV(v) for v in b_["K_iv"]]
            Zh = [arb(x) for x in a_["Zhi_box"]]
            require(all(Kn[k].contains(Zh[k]) for k in range(N)),
                    f"branch identity fails at u = {a_['hi_exact']} (end-point root not in the next box)")
            n += 1
        return n
    finally:
        ctx.prec = old


# --- driver ---------------------------------------------------------------------------------
# Largest trial width of a step at u. The interval enclosures of the pair +-c do not see that the system is even in c,
# so that on a step of width du at u the Jacobian on the box widens like du/(2c) and, the Jacobian being nearly
# singular at A6 (H' ~ 0.009), the enclosure D of z'(u) widens like 1300 du/(2c) (diagnostic of 2026-12-11 at
# u = 2.5e-5: D(A) = +-0.61 for du = 1e-6). The B&B then needs D E_ below the margin of g just outside the Hermite
# region, about 5e-8 at x ~ 0.14, i.e. du <~ 7.7e-6 u^(1/4). The cap only selects the trials; every step passes its
# own checks.
def w_cap(u):
    return 6e-6 * max(u, 1e-8) ** 0.25


def chunk_worker(task):
    """Continuation over one chunk [lo, hi] (exact doubles) of u, in a separate process."""
    k, lo, hi, guess, w0, logpath = task
    ctx.prec = 80
    par, end = arb(lo), arb(hi)
    zg = [arb(g) for g in guess]
    w = w0
    steps, fails = [], 0
    herm = True
    t0 = time.perf_counter()
    jl = open(logpath + ".jsonl", "w")
    with open(logpath, "w") as fh:
        while par < end:
            ph = par + arb(w)
            if ph > end:
                ph = end
            try:
                info = step(par, ph, zg, try_hermite=herm)
            except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                fh.write(f"fail u [{float(par):.9e}, +{w:.2e}]: {e}\n")
                fh.flush()
                fails += 1
                w /= 2
                if w < 1e-12:
                    jl.close()
                    return {"k": k, "ok": False, "steps": steps, "fails": fails,
                            "msg": f"step size below 1e-12 at {float(par):.9e}"}
                continue
            if info["inner"] != "hermite":
                herm = False
            if steps and not box_contains(info["K_iv"], [arb(v) for v in steps[-1]["Zhi_box"]]):
                jl.close()
                return {"k": k, "ok": False, "steps": steps, "fails": fails,
                        "msg": f"branch identity fails at {steps[-1]['hi_exact']}"}
            info["chunk"], info["index"] = k, len(steps)
            steps.append(info)
            jl.write(json.dumps(info, allow_nan=False) + "\n")
            jl.flush()
            fh.write(f"ok u [{info['lo']:.9e}, {info['hi']:.9e}] A [{info['A_lo']:.9f}, {info['A_hi']:.9f}] "
                     f"{info['inner']} dH {info['dH']:.3f} boxes {info['boxes']} {info['time']:.1f}s\n")
            fh.flush()
            par = ph
            hw = (info["hi"] - info["lo"]) / 2
            zg = [arb(info["z_mid"][j] + info["D_mid"][j] * hw) for j in range(N)]
            w = min(w * 1.25, w_cap(float(par)))
    jl.close()
    ok = bool(par >= end) and par == end
    return {"k": k, "ok": ok, "steps": steps, "fails": fails, "time": time.perf_counter() - t0,
            "msg": "" if ok else "did not reach the end"}


def main(u_end=1e-3, n_chunks=8, workers=8, tag=""):
    import multiprocessing as mp
    name = "eight_point_birth" + tag
    pre = read_prerequisite("seven_point_continuation.txt")
    run = RunLog(name, ["kkt_arb.py", "four_point_continuation.py", "five_point_continuation.py",
                        "eight_point_birth.py", "certio.py"], 80,
                 extra={"workers": workers, "u_end": u_end, "prerequisite_A6": prerequisite_meta(pre)})
    ok = False
    summary = {}
    try:
        T0 = time.perf_counter()
        ctx.prec = 80
        z0 = [arb(v) for v in Z_A6]
        Zs, Ds = z_point(arb(0), z0)
        run.say(f"c = 0: A = {Zs[0].str(20)}, a = {Zs[1].str(20)}, b = {Zs[2].str(20)}, q = {Zs[3].str(15)}, "
                f"p = {Zs[4].str(15)}, s = {Zs[5].str(15)} (the 7-point input at A6)")
        # the start: at c = 0 the system is the 7-point system with H = 0, i.e. at A6; its root is unique in the
        # point Krawczyk box Zs, so it is the certified 7-point input at A6 if that lies in Zs
        keys = ("A6", "a_A6", "b_A6", "q_A6", "p_A6", "p0_A6")
        cpre = check_prerequisite(pre, "seven_point_continuation", keys)
        require(all(Zs[k].contains(cpre[key]) for k, key in enumerate(keys)), "the start at c = 0 is the certified A6")
        run.say("  contains the certified A6, a(A6), b(A6), q(A6), p(A6), p0(A6)")
        # chunks: equal numbers of steps for the widths w_cap(u) ~ u^(1/4), i.e. equal in u^(3/4)
        edges = [u_end * (j / n_chunks) ** (4 / 3) for j in range(n_chunks + 1)]
        edges[-1] = u_end
        guesses = []
        z = [arb(x.mid()) for x in Zs]
        for e in edges[:-1]:
            Z, _ = z_point(arb(e).sqrt(), z)
            z = [arb(x.mid()) for x in Z]
            guesses.append([float(x) for x in z])
        here = os.path.dirname(os.path.abspath(__file__))
        tasks = [(j, edges[j], edges[j + 1], guesses[j], 1e-8 if edges[j] == 0.0 else w_cap(edges[j]),
                  os.path.join(here, f"{name}_chunk{j:03d}.partial.log")) for j in range(n_chunks)]
        run.say(f"u in [0, {u_end!r}] in {n_chunks} chunks {[float(e) for e in edges]} on {workers} workers")
        results = {}
        ctxm = mp.get_context("spawn")
        with ctxm.Pool(workers) as pool:
            for res in pool.imap_unordered(chunk_worker, tasks):
                results[res["k"]] = res
                run.add_steps(res["steps"])
                t = tasks[res["k"]]
                run.say(f"  chunk {res['k']:3d} u [{t[1]!r}, {t[2]!r}]: {'ok' if res['ok'] else 'FAILED'} "
                        f"{len(res['steps'])} steps, {res.get('fails', 0)} fails, {res.get('time', 0):.0f} s {res['msg']}")
        for k in range(n_chunks):
            require(results[k]["ok"], f"chunk {k} did not complete: {results[k]['msg']}")
        run.steps.sort(key=lambda s_: (s_["chunk"], s_["index"]))
        nlink = identity_checks(run.steps, Zs)
        run.say(f"branch identity: the start at A6 and {nlink - 1} shared end points checked")
        require(run.steps[-1]["hi_iv"] == exact_interval(arb(u_end)), "the steps reach u_end")
        # A at u_end: the root at the right end of the last step
        Aend = arb(run.steps[-1]["Zhi_box"][0])
        A6 = cpre["A6"]
        delta = arb((Aend - A6).lower())
        require(delta > 0, "A(u_end) > A6")
        run.say(f"\ncertified: the 8-point input satisfies KKT for every u = c^2 in [0, {u_end!r}], hence it is the "
                f"CAID for every A in [A6, A(u_end)], A(u_end) in {Aend.str(20, radius=True)}, "
                f"A(u_end) - A6 >= {delta.str(6)}; steps {len(run.steps)}, {time.perf_counter() - T0:.0f} s")
        summary.update(u_end=u_end, A_u_end=Aend.str(25, radius=True), delta_lower=_f_down(delta),
                       A6=A6.str(30, radius=True))
        ok = True
    except CertError as e:
        run.say(f"CERTIFICATION FAILED: {e}")
    except BaseException as e:
        run.abort(e)
        raise
    finally:
        ctx.prec = 80
    return run.finish(ok, summary)


def _args(argv=None):
    """Command line (review of d8442ea, F7): --help prints the usage, unknown options are rejected, and the values are
    checked before any file is written."""
    ap = argparse.ArgumentParser(description="Certified continuation of the eight-point branch above A6.")
    ap.add_argument("--u-end", type=float, default=1e-3, help="end of the range of u = c^2 (default 1e-3)")
    ap.add_argument("--chunks", type=int, default=8, help="number of chunks (default 8)")
    ap.add_argument("--workers", type=int, default=8, help="number of worker processes (default 8)")
    a = ap.parse_args(argv)
    if not (math.isfinite(a.u_end) and a.u_end > 0):
        ap.error("--u-end must be finite and positive")
    if a.chunks < 1 or a.workers < 1:
        ap.error("--chunks and --workers must be positive")
    return a


if __name__ == "__main__":
    _a = _args()
    exit_status(main(u_end=_a.u_end, n_chunks=_a.chunks, workers=_a.workers))
