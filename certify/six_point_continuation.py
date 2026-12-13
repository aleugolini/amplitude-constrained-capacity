"""Validated continuation of the 6-point CAID {-A, -a, -b, b, a, A} of the AC-AWGN channel (Line A, stage 2,
third milestone: from A4 to A5).

Input: support {-A, -a, -b, b, a, A}, probabilities (w, q/2, p/2, p/2, q/2, w), w = (1 - q - p)/2. The branch
is born at A4, where the mass p at the origin of the 5-point input splits into the pair +-b (b = 0), with
b ~ sqrt(A - A4), so A is not a good parameter there. We continue in b, with unknowns z = (A, a, q, p) and
    E1 = i(a) - i(A),   E2 = g'(a),   E3 = i(b) - i(A),   E4 = g'(b)/b,
where E4 is written without division (four_point_continuation, E2_parts):
    g'(b)/b = 1 - int phi(t) e^{-b^2/2} t shc(b t) m(t) dt,   m(t) = E[X | Y = t].
At b = 0 the system is the 5-point system at A4 plus E4 = g''(0) = 0, with a nonsingular Jacobian (H' != 0
at A4). Every E_k is even in b, so z(b) is even and z'(0) = 0; the Krawczyk box radii are floored (DFLOOR).

One step on a ball of b proves, for every b in it:
  1. a unique solution z(b) in a box (parametric Krawczyk test), and an enclosure of z'(b);
  2. g < 0 on [0, A] except at b, a and A, by
     - inner region [0, b]: Hermite (g(+-b) = g'(+-b) = 0, g even: g = g''''(xi) (x^2 - b^2)^2 / 24, so
       g'''' < 0 on [0, d], d >= b, gives g < 0 on [0, d] minus {b}), or local concavity around b plus a
       branch-and-bound on [0, b + uL] (with the origin argument g(0) <= 0, g'(0) = 0, g'' < 0 on [0, x0]
       on the conditional steps before A5);
     - local concavity g'' < 0 around b and around a;
     - near A: g'(A) > 0 and |g''| <= M2;
     - in between: branch-and-bound in sigma = x/A with the mean-value form along the branch.
Every A in [A4, A5] is A(b) for some b (continuity of the branch), so the 6-point input is the CAID there;
it has six distinct atoms for b > 0 (at b = 0 the pair merges with the origin: the 5-point input at A4).

A5 (a point appears at the origin) is the root of G0(b) = g(0) along the branch, enclosed by a Krawczyk test
in b, with G0 < 0 before and > 0 after, A'(b) > 0 and g''(0) < 0 on the Krawczyk ball. On the conditional
steps, from b_cond (2e-4 below the ball) to just above the root, every step proves G0' > 0 on its own box;
with g(0) < 0 at b_cond (last unconditional step) and the root in the Krawczyk ball, g(0) <= 0 there up to
the root, which is used in the origin argument.

Branch identity (review R02): every step encloses the root at the right end of its ball inside its own
solution box, and the driver checks that this enclosure also lies in the box of the next step (and at the
u-b switch and against the A5 Krawczyk box), so that the boxes of consecutive steps contain the same root at
the shared end point and the certified branch is continuous.

Run: .venv/bin/python certify/six_point_continuation.py [--quick]
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from flint import acb, arb, ctx  # noqa: E402
from kkt_arb import GaussMix, M2_bound, integrate  # noqa: E402
from certio import read_prerequisite, prerequisite_meta, check_prerequisite, RunLog, CertError, require, exit_status, exact_interval, IV, box_contains  # noqa: E402
from four_point_continuation import hull, sym, scan_pieces, StepFail, shc, dshc, dshc_z, _tail_poly, _tail_poly3  # noqa: E402
from five_point_continuation import mid, mv, mm, inv, solve_lin, _f_down, _f_up  # noqa: E402

TOL_BALL = 2.0 ** -30
DFLOOR = 0.1
N = 4                                   # unknowns

# certified 5-point input at A4 (five_point_continuation.txt): A, a, q, p (b = 0)
Z_A4 = ("5.0580752330273935201939228038", "2.307990195522147895917253", "0.3428866689594036869087276",
        "0.1601966111302572969022453")
# floating-point A5 (six_point_explore.py): b, A, a, q, p
B5_GUESS = "1.0672856703"
Z5_GUESS = ("6.039831246667", "3.3069285690", "0.2964967688", "0.2677998097")


# --- support, directions, offsets --------------------------------------------------------
def mix6(A, a, b, q, p, tol=None):
    if tol is None:
        tol = 2.0 ** -(ctx.prec - 20)
    A, a, b, q, p = arb(A), arb(a), arb(b), arb(q), arb(p)
    w = (1 - q - p) / 2
    return GaussMix([-A, -a, -b, b, a, A], [w, q / 2, p / 2, p / 2, q / 2, w], A, rel_tol=tol)


def Z6():
    return [arb(0)] * 6


def SA():
    return [arb(-1), arb(0), arb(0), arb(0), arb(0), arb(1)]


def Sa():
    return [arb(0), arb(-1), arb(0), arb(0), arb(1), arb(0)]


def Sb():
    return [arb(0), arb(0), arb(-1), arb(1), arb(0), arb(0)]


def Wq():
    h = arb(1) / 2
    return [-h, h, arb(0), arb(0), h, -h]


def Wp():
    h = arb(1) / 2
    return [-h, arb(0), h, h, arb(0), -h]


DIRS = [(SA, Z6), (Sa, Z6), (Sb, Z6), (Z6, Wq), (Z6, Wp)]     # d/d(A, a, b, q, p)


def offs(A, a, b, sigma=0, tau=0, beta=0):
    """Offsets x - x_j for x = sigma*A + tau*a + beta*b and support (-A, -a, -b, b, a, A)."""
    A, a, b = arb(A), arb(a), arb(b)

    def lin(s, t, u):
        v = arb(0)
        if s != 0:
            v = v + s * A
        if t != 0:
            v = v + t * a
        if u != 0:
            v = v + u * b
        return v
    return [lin(sigma + 1, tau, beta), lin(sigma, tau + 1, beta), lin(sigma, tau, beta + 1),
            lin(sigma, tau, beta - 1), lin(sigma, tau - 1, beta), lin(sigma - 1, tau, beta)]


def OA(A, a, b):
    return offs(A, a, b, 1, 0, 0)


def Oa(A, a, b):
    return offs(A, a, b, 0, 1, 0)


def Ob(A, a, b):
    return offs(A, a, b, 0, 0, 1)


def O0(A, a, b):
    return offs(A, a, b, 0, 0, 0)


# --- E4 = g'(b)/b without division ----------------------------------------------------------
def Kb_parts(m, b, o0, ds=None, dp=None, deriv_b=False):
    """int phi K m (default), or int phi K dm along (ds, dp) at fixed kernel, or int phi K_b m (deriv_b),
    with K = e^{-b^2/2} t shc(b t); o0 are the offsets at x = 0 (see four_point_continuation.E2_parts)."""
    b = arb(b)
    O = [acb(o) for o in o0]
    X = [acb(x) for x in m.xs]
    P = [acb(p) for p in m.ps]
    c = acb(m.c)
    bb = acb(b)
    eb = (-bb * bb / 2).exp()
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
        if deriv_b:
            k = -bb * eb * t * shc(bb * t) + eb * t * t * dshc(bb * t)
        else:
            k = eb * t * shc(bb * t)
        return c * (-t * t / 2).exp() * k * mm_

    L = m.L
    Am = arb(m.A.abs_upper())
    bm = arb(b.abs_upper())
    if ds is None:
        T = _tail_poly(0, Am * bm, Am, b, L) if deriv_b else _tail_poly(0, Am, 0, b, L)
    else:
        K0, K1 = m._dir_consts(ds, dp)
        b0 = 2 * Am * (K0 + 2 * Am * K1) + K1
        b1 = 2 * Am * K1
        T = _tail_poly(0, b0, b1, b, L)
    kw = {} if m.rel_tol is None else {"rel_tol": m.rel_tol}
    val = integrate(f, -L, L, **kw)
    return val + arb(0, arb(T).abs_upper())


# --- derivatives in u = b^2 without division (pair +-b, mass P[2] = P[3] = p/2 each) ----------
# The pair contributes 2 p_e e^{-(y^2+b^2)/2} cosh(b y) to S = sum_j p_j e^{-(y-x_j)^2/2} and
# 2 p_e e^{-(y^2+b^2)/2} sinh(b y) b to N = sum_j p_j x_j e^{-(y-x_j)^2/2}. Their b-derivatives over 2b are
#   dS = p_e E (y^2 shc(b y) - cosh(b y)),   dN = p_e E (y shc(b y) (1 - b^2) + y cosh(b y)),   E = e^{-(y^2+b^2)/2}
# (see four_point_continuation.Isa2a and E2u_part, there for the pair +-a).
def _pair_B(m):
    Mb = m._ratio_bounds()
    return arb(m.ps[2].abs_upper()) * (Mb[2] + Mb[3]) / 2


def Isb(m, x, o, b):
    """d i(x)/du at fixed x (u = b^2), division-free."""
    O = [acb(v) for v in o]
    P = [acb(p) for p in m.ps]
    pe = P[2]
    c = acb(m.c)
    xa, bb = acb(x), acb(b)

    def f(t, analytic):
        y = xa + t
        S = 0
        for pj, oj in zip(P, O):
            S += pj * (-(t + oj) ** 2 / 2).exp()
        Ey = (-(y * y + bb * bb) / 2).exp()
        num = pe * Ey * (y * y * shc(bb * y) - (bb * y).cosh())
        return c * (-t * t / 2).exp() * num / S

    B = _pair_B(m)
    L, A = arb(m.L), arb(m.A.abs_upper())
    Q = (L / arb(2).sqrt()).erfc() / 2
    ph = (-L * L / 2).exp() / (2 * arb.pi()).sqrt()
    T = 2 * B * ((A * A + 1) * Q + 2 * A * ph + L * ph + Q)
    kw = {} if m.rel_tol is None else {"rel_tol": m.rel_tol}
    return -integrate(f, -m.L, m.L, **kw) + arb(0, T.abs_upper())


def dgu(m, x, o, b):
    """d g'(x)/du at fixed x (u = b^2), division-free: -int phi(t) dm_u(x + t) dt."""
    O = [acb(v) for v in o]
    X = [acb(v) for v in m.xs]
    P = [acb(p) for p in m.ps]
    pe = P[2]
    c = acb(m.c)
    xa, bb = acb(x), acb(b)

    def f(t, analytic):
        y = xa + t
        S = num = 0
        for pj, oj, xj in zip(P, O, X):
            e = pj * (-(t + oj) ** 2 / 2).exp()
            S += e
            num += e * xj
        mm_ = num / S
        z = bb * y
        sh, ch = shc(z), z.cosh()
        Ey = (-(y * y + bb * bb) / 2).exp()
        dN = pe * Ey * (y * sh * (1 - bb * bb) + y * ch)
        dS = pe * Ey * (y * y * sh - ch)
        return c * (-t * t / 2).exp() * (dN - mm_ * dS) / S

    # |dm| <= B ((2 + b^2)|y| + A (y^2 + 1)), |y| <= |t| + A
    B = _pair_B(m)
    A, bm = arb(m.A.abs_upper()), arb(arb(b).abs_upper())
    k2 = 2 + bm * bm
    c0 = B * (k2 * A + A * (A * A + 1))
    c1 = B * (k2 + 2 * A * A)
    c2 = B * A
    T = _tail_poly(c0, c1, c2, 0, m.L)
    kw = {} if m.rel_tol is None else {"rel_tol": m.rel_tol}
    return -integrate(f, -m.L, m.L, **kw) + arb(0, arb(T).abs_upper())


def E4u_part(m, b, o0):
    """d/du of int phi K m (kernel K = e^{-b^2/2} t shc(b t), y = t), division-free
    (four_point_continuation.E2u_part with the pair +-b)."""
    O = [acb(v) for v in o0]
    X = [acb(v) for v in m.xs]
    P = [acb(p) for p in m.ps]
    pe = P[2]
    c = acb(m.c)
    bb = acb(b)
    eb = (-bb * bb / 2).exp()

    def f(t, analytic):
        S = num = 0
        for pj, oj, xj in zip(P, O, X):
            e = pj * (-(t + oj) ** 2 / 2).exp()
            S += e
            num += e * xj
        mm_ = num / S
        z = bb * t
        sh, ch = shc(z), z.cosh()
        E = (-(t * t + bb * bb) / 2).exp()
        dN = pe * E * (t * sh * (1 - bb * bb) + t * ch)
        dS = pe * E * (t * t * sh - ch)
        dm = (dN - mm_ * dS) / S
        K = eb * t * sh
        Kb2b = -K / 2 + eb * t * t * t * dshc_z(z) / 2
        return c * (-t * t / 2).exp() * (Kb2b * mm_ + K * dm)

    B = _pair_B(m)
    Am, bm = arb(m.A.abs_upper()), arb(arb(b).abs_upper())
    T = _tail_poly3(0, B * Am + Am / 2, B * (2 + bm * bm), B * Am + Am / 2, b, m.L)
    kw = {} if m.rel_tol is None else {"rel_tol": m.rel_tol}
    return integrate(f, -m.L, m.L, **kw) + arb(0, arb(T).abs_upper())


def Eu_vec(m, A, a, b):
    """dE/du at fixed z, u = b^2 (division-free)."""
    oA, oa, ob, o0 = OA(A, a, b), Oa(A, a, b), Ob(A, a, b), O0(A, a, b)
    sA = Isb(m, A, oA, b)
    e4 = 1 - Kb_parts(m, b, o0)
    return [Isb(m, a, oa, b) - sA, dgu(m, a, oa, b), e4 / 2 + Isb(m, b, ob, b) - sA, -E4u_part(m, b, o0)]


# --- equations ---------------------------------------------------------------------------
def E_vec(m, A, a, b):
    oA, oa, ob, o0 = OA(A, a, b), Oa(A, a, b), Ob(A, a, b), O0(A, a, b)
    iA = m.i(A, oA)
    return [m.i(a, oa) - iA, m.dg(a, oa), m.i(b, ob) - iA, 1 - Kb_parts(m, b, o0)]


def _col(m, A, a, b, k):
    """Column k (0: A, 1: a, 2: b, 3: q, 4: p) of the derivative of (E1, ..., E4), including the motion of
    the evaluation points A, a, b and of the kernel of E4."""
    oA, oa, ob, o0 = OA(A, a, b), Oa(A, a, b), Ob(A, a, b), O0(A, a, b)
    ds, dp = DIRS[k][0](), DIRS[k][1]()
    dIA = m.di_dir(A, ds, dp, oA)
    c1 = m.di_dir(a, ds, dp, oa) - dIA
    c2 = m.dg_dir(a, ds, dp, oa)
    c3 = m.di_dir(b, ds, dp, ob) - dIA
    c4 = -Kb_parts(m, b, o0, ds, dp)
    if k == 0:
        g = m.dg(A, oA)
        c1, c3 = c1 - g, c3 - g
    if k == 1:
        c1 = c1 + m.dg(a, oa)
        c2 = c2 + m.d2g(a, oa)
    if k == 2:
        c3 = c3 + m.dg(b, ob)
        c4 = c4 - Kb_parts(m, b, o0, deriv_b=True)
    return [c1, c2, c3, c4]


PAR = 2                     # parameter b
UNK = [0, 1, 3, 4]          # unknowns (A, a, q, p)


def full(par, z):
    v = [None] * 5
    v[PAR] = arb(par)
    for k, j in enumerate(UNK):
        v[j] = arb(z[k])
    return v


def mixv(v, tol=None):
    return mix6(v[0], v[1], v[2], v[3], v[4], tol)


def Ev(m, v):
    return E_vec(m, v[0], v[1], v[2])


def J_mat(m, v):
    cols = [_col(m, v[0], v[1], v[2], k) for k in UNK]
    return [[cols[j][i] for j in range(N)] for i in range(N)]


def Epar_vec(m, v, umode=False):
    return Eu_vec(m, v[0], v[1], v[2]) if umode else _col(m, v[0], v[1], v[2], PAR)


def z_point(par, zguess):
    """Enclosure of the unknowns at an exact b (Newton, then 4-D Krawczyk), and z'(b) (midpoint)."""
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
    YJ = mm(Y, J_mat(mixv(vb), vb))
    corr = mv([[(1 if i == j else 0) - YJ[i][j] for j in range(N)] for i in range(N)], [Zb[k] - z[k] for k in range(N)])
    YE = mv(Y, E)
    K = [z[k] - YE[k] + corr[k] for k in range(N)]
    for k in range(N):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise RuntimeError(f"point Krawczyk failed at b = {par}")
    Dp = mv(Y, Epar_vec(m, v))
    return K, [-float(x.mid()) for x in Dp]


def _admissible(v):
    """b is the parameter (b = sqrt(u) >= 0 by construction; its ball may reach slightly below 0 by the
    outward rounding of the hull), so only the order b < a < A and the masses are checked."""
    A_, a_, b_, q_, p_ = v
    return bool(b_ < a_ and a_ < A_ and q_ > 0 and p_ > 0 and q_ + p_ < 1)


def branch_box(lo, hi, zguess, grow=1.5, umode=False):
    """Parametric Krawczyk on the parameter ball [lo, hi] (b, or u = b^2 if umode): solution box K,
    enclosure D of the derivative of z with respect to the parameter, full vectors (with b a ball)."""
    ub = hull(lo, hi)
    um = arb(ub.mid())
    eps = arb(ub.rad())
    E_ = sym(eps)
    if umode:
        pb = hull(arb(lo).sqrt(), arb(hi).sqrt())
        pm = um.sqrt()
    else:
        pb, pm = ub, um
    Zm, Dpt = z_point(pm, zguess)
    if umode:
        vm_ = full(pm, Zm)
        Dpt = [-float(x.mid()) for x in mv(inv(mid(J_mat(mixv(vm_), vm_))), Eu_vec(mixv(vm_), vm_[0], vm_[1], vm_[2]))]
    zc = [arb(x.mid()) for x in Zm]
    tiny = arb(2) ** (-ctx.prec + 34)
    dmax = max(abs(d) for d in Dpt)
    Zb = [arb(zc[k], arb(max(abs(Dpt[k]), DFLOOR * dmax) * grow) * eps + tiny) for k in range(N)]
    vc = full(pm, zc)
    Ec = Ev(mixv(vc), vc)
    vcb = full(pb, zc)
    Epc = Epar_vec(mixv(vcb, TOL_BALL), vcb, umode)
    vB = full(pb, Zb)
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
    D = solve_lin(J_mat(mK, vK), [-e for e in Epar_vec(mK, vK, umode)])
    dv = [None] * 5
    dv[PAR] = arb(1)
    for k, j in enumerate(UNK):
        dv[j] = D[k]
    vm = full(pm, Zm)
    return {"pb": pb, "pm": pm, "eps": eps, "Zm": Zm, "K": K, "D": D, "dv": dv, "vK": vK, "vm": vm, "mK": mK,
            "Dpt": Dpt, "umode": umode}


def tot_dir(dv):
    """Direction (ds, dp) of the branch derivative, dv = d(A, a, b, q, p)/db."""
    dA, da, db, dq, dp_ = dv
    h = arb(1) / 2
    w = -(dq + dp_) * h
    return [-dA, -da, -db, db, da, dA], [w, dq * h, dp_ * h, dp_ * h, dq * h, w]


def coeffs(m, x, o, umode=False, b=None):
    """d i(x)/d(A, a, b, q, p) at fixed x; with umode the b-entry is d i(x)/du, u = b^2."""
    return [Isb(m, x, o, b) if (umode and k == PAR) else m.di_dir(x, DIRS[k][0](), DIRS[k][1](), o)
            for k in range(5)]


# --- one step ------------------------------------------------------------------------------
def bnb(segs, mM, vm, C0, mK, vK, E_, dv, cA, curv, max_boxes=8000, umode=False):
    """g < 0 on sigma-segments, with the mean-value form along the branch (see five_point_continuation.bnb)."""
    Am, am, bm = vm[0], vm[1], vm[2]
    Ab, ab, bb = vK[0], vK[1], vK[2]
    stack = list(segs)
    boxes = 0
    while stack:
        lo, hi = stack.pop()
        sm = arb(((lo + hi) / 2).mid())
        rho = arb(max(((hi - lo) / 2).upper(), (sm - lo).upper(), (hi - sm).upper()))
        Gm = mM.i(sm * Am, offs(Am, am, bm, sm)) - C0
        xb = sm * Ab
        ob = offs(Ab, ab, bb, sm)
        dgx = mK.dg(xb, ob)
        c = coeffs(mK, xb, ob, umode, bb)
        Ts = dv[0] * (sm * dgx + c[0] - cA[0])
        for k in range(1, 5):
            Ts = Ts + dv[k] * (c[k] - cA[k])
        G = Gm + Ts * E_
        U = G + abs(Ab * dgx) * rho + curv * rho * rho / 2
        boxes += 1
        if U < 0:
            continue
        if G < 0:
            SB = hull(lo, hi)
            h2 = arb(mK.d2g(SB * Ab, offs(Ab, ab, bb, SB)).upper())
            if h2 < 0:
                h2 = arb(0)
            U = G + abs(Ab * dgx) * rho + arb(Ab.upper()) ** 2 * h2 * rho * rho / 2
            if U < 0:
                continue
        if boxes > max_boxes or not (G < 0):
            raise StepFail(f"B&B failed at sigma in [{float(lo):.4f}, {float(hi):.4f}], G = {G.str(5)}, boxes {boxes}")
        stack += [(lo, arb(sm)), (arb(sm), hi)]
    return boxes


def step(lo, hi, zguess, g0_root=None, wp=0.02, reach=0.35, try_hermite=True, umode=False):
    """Certify the 6-point KKT conditions on the b-ball [lo, hi].

    Unconditional (g0_root=None): for every b in the ball. Conditional (g0_root = enclosure of the root b(A5)
    of G0 = g(0), unique in a Krawczyk ball containing [lo, hi] with G0 < 0 to its left): the origin argument
    uses g(0) <= 0, which holds only for b <= b(A5); info["claim"] records it."""
    t0 = time.perf_counter()
    lo, hi = arb(lo), arb(hi)
    if g0_root is not None and not (arb(lo.lower()) <= arb(arb(g0_root).upper())):
        raise StepFail("conditional step entirely above the enclosure of b(A5): nothing to certify")
    bbx = None
    for grow in (1.5, 3.0):
        try:
            bbx = branch_box(lo, hi, zguess, grow, umode)
            break
        except StepFail as e:
            last = e
    if bbx is None:
        raise last
    eps, Zm, dv, vK, vm, mK = bbx["eps"], bbx["Zm"], bbx["dv"], bbx["vK"], bbx["vm"], bbx["mK"]
    E_ = sym(eps)
    # branch identity (review R02): a tight enclosure of the root at the right end of the ball must lie in
    # the solution box K of this step; the driver then checks that it also lies in the box of the next step,
    # so that the unique roots of the two boxes coincide at the shared end point
    K = bbx["K"]
    Zhi, _ = z_point(hi.sqrt() if umode else hi, [arb(x.mid()) for x in Zm])
    for k in range(N):
        if not K[k].contains(Zhi[k]):
            raise StepFail(f"end-point root not inside the solution box (component {k})")
    Ab, ab, bb = vK[0], vK[1], vK[2]
    Alo, Ahi = arb(Ab.lower()), arb(Ab.upper())
    info = {"mode": "u" if umode else "b", "lo": float(lo), "hi": float(hi), "A_lo": float(Alo), "A_hi": float(Ahi),
            "K_box": [x.str(30, radius=True) for x in K], "K_iv": [exact_interval(x) for x in K], "Zhi_box": [x.str(30, radius=True) for x in Zhi],
            "p_lo": float(vK[4].lower()), "p_hi": float(vK[4].upper()),
            "z_mid": [float(x.mid()) for x in Zm], "D_mid": [float(x.mid()) for x in bbx["D"]],
            "claim": "all parameters in the ball" if g0_root is None else "only b <= b(A5)"}

    Am, am, bm = vm[0], vm[1], vm[2]
    mM = mixv(vm)
    C0 = mM.i(Am, OA(Am, am, bm))
    if g0_root is not None:
        # conditional step: G0 = g(0) increasing along the branch on this ball, so that, with G0 < 0 at the
        # start of the conditional range and the root of G0 in the Krawczyk ball, G0 <= 0 up to the root
        if umode:
            raise StepFail("conditional steps are in b only")
        o0c, oAc = O0(Ab, ab, bb), OA(Ab, ab, bb)
        zc, cc = coeffs(mK, arb(0), o0c), coeffs(mK, Ab, oAc)
        dG = dv[0] * (zc[0] - mK.dg(Ab, oAc) - cc[0])
        for k in range(1, 5):
            dG = dG + dv[k] * (zc[k] - cc[k])
        if not dG > 0:
            raise StepFail(f"G0' not > 0 on the conditional step: {dG.str(5)}")
        info["dG0_lo"] = float(dG.lower())

    # near A
    oAb = OA(Ab, ab, bb)
    dgA = mK.dg(Ab, oAb)
    if not dgA > 0:
        raise StepFail(f"g'(A) not > 0: {dgA.str(5)}")
    M2 = M2_bound(Ab)
    deltaA = arb(dgA.lower()) / M2 * arb("0.9")
    cA = coeffs(mK, Ab, oAb, umode, bb)
    cA[0] = cA[0] + dgA
    curv = Ahi * Ahi * M2

    def offs_abs(X):                       # x absolute, independent of the parameters
        return [X + Ab, X + ab, X + bb, X - bb, X - ab, X - Ab]

    def rel(c):                            # x = c + U, c one of the support points (a ball)
        return lambda U: [Ab + c + U, ab + c + U, bb + c + U, c - bb + U, c - ab + U, c - Ab + U]

    def d2g_rel(c):
        o = rel(c)

        def f(U):
            uc = arb(arb(U).mid())
            return mK.d2g(c + uc, o(uc)) + mK.d3g(c + U, o(U)) * (U - uc)
        return f

    # around a and b: local concavity in u = x - a, x - b
    gap = float((ab - bb).lower())
    uRa = scan_pieces(d2g_rel(ab), 0.0, reach, wp / 2, lambda v: v < 0)
    uLa = scan_pieces(d2g_rel(ab), 0.0, -min(reach, 0.45 * gap), wp / 2, lambda v: v < 0)
    if not (uRa > 0 and uLa < 0):
        raise StepFail(f"no local concavity around a (uL {uLa:.3f}, uR {uRa:.3f})")
    uRb = scan_pieces(d2g_rel(bb), 0.0, min(reach, 0.45 * gap), wp / 8, lambda v: v < 0, cap_pieces=400)

    # inner region [0, b]: Hermite, or local concavity left of b plus the branch-and-bound from 0
    segs = []
    xmax = float(ab.lower()) * 0.9
    dH = scan_pieces(lambda X: mK.mv_x(4, X, offs_abs), 0.0, min(xmax, float(bb.upper()) + reach), wp,
                     lambda v: v < 0) if try_hermite else 0.0
    hermite = bool(arb(dH) >= arb(bb.upper()))
    if hermite:
        inner = "hermite"
        s_lo = arb((arb(dH) / Ahi).lower())
        if uRb > 0:
            s2 = arb(((bb + arb(uRb)) / Ab).lower())
            s_lo = s2 if s2 > s_lo else s_lo
    else:
        if not uRb > 0:
            raise StepFail(f"no local concavity right of b (uR {uRb:.3f})")
        uLb = scan_pieces(d2g_rel(bb), 0.0, -float(bb.lower()), wp / 8, lambda v: v < 0, cap_pieces=400)
        inner = "local"
        x_start = 0.0
        if g0_root is not None:
            # for b <= b(A5) only: g(0) <= 0, g'(0) = 0 and g'' < 0 on [0, x0] give g < 0 on (0, x0]
            x_start = scan_pieces(lambda X: mK.mv_x(2, X, offs_abs), 0.0, float(bb.lower()), wp / 2,
                                  lambda v: v < 0)
            inner = "local+origin"
        # [0, b + uLb] (for every b in the ball) by the branch-and-bound, from x_start on
        s_a = arb(0) if x_start == 0.0 else arb((arb(x_start) / Ahi).lower())
        s_b = arb(((bb + arb(uLb)) / Ab).upper())
        if s_a < s_b:
            segs.append((s_a, s_b))
        s_lo = arb(((bb + arb(uRb)) / Ab).lower())
        info["uLb"] = uLb
    # between b and a, and between a and A
    s_mid_hi = arb(((ab + arb(uLa)) / Ab).upper())
    if s_lo < s_mid_hi:
        segs.append((s_lo, s_mid_hi))
    s_c = arb(((ab + arb(uRa)) / Ab).lower())
    s_d = arb((1 - deltaA / Ahi).upper())
    if not s_c < s_d:
        raise StepFail("regions overlap unexpectedly")
    segs.append((s_c, s_d))
    boxes = bnb(segs, mM, vm, C0, mK, vK, E_, dv, cA, curv, umode=umode)
    info.update(inner=inner, dH=dH, uLa=uLa, uRa=uRa, uRb=uRb, deltaA=float(deltaA), boxes=boxes,
                h=float(mM.d2g(arb(0), O0(Am, am, bm)).mid()), time=time.perf_counter() - t0)
    return info


# --- A5: g(0) = 0 along the branch (parameter b) ------------------------------------------
def G0_point(b, zguess):
    b = arb(b)
    Zm, Dpt = z_point(b, zguess)
    v = full(b, Zm)
    m = mixv(v)
    o0, oA = O0(v[0], v[1], v[2]), OA(v[0], v[1], v[2])
    G = m.i(arb(0), o0) - m.i(v[0], oA)
    dv = [arb(Dpt[0]), arb(Dpt[1]), arb(1), arb(Dpt[2]), arb(Dpt[3])]
    ds, dp = tot_dir(dv)
    dG = m.di_dir(arb(0), ds, dp, o0) - (dv[0] * m.dg(v[0], oA) + m.di_dir(v[0], ds, dp, oA))
    return G, dG, Zm


def A5_candidate(b, zguess):
    b = arb(b)
    for _ in range(30):
        G, dG, Zm = G0_point(b, zguess)
        st = (G / dG).mid()
        b = arb((b - st).mid())
        zguess = [arb(x.mid()) for x in Zm]
        if abs(float(st)) < 2.0 ** (-ctx.prec + 14):
            break
    return b, zguess


def A5_krawczyk(bstar, r, zguess):
    bstar, r = arb(bstar), arb(r)
    X = arb(bstar, r)
    G, dGm, _ = G0_point(bstar, zguess)
    bbx = branch_box(arb(X.lower()), arb(X.upper()), zguess, 3.0)
    vK, dv, mK = bbx["vK"], bbx["dv"], bbx["mK"]
    o0, oA = O0(vK[0], vK[1], vK[2]), OA(vK[0], vK[1], vK[2])
    z = coeffs(mK, arb(0), o0)
    c = coeffs(mK, vK[0], oA)
    dgA = mK.dg(vK[0], oA)
    dGX = dv[0] * (z[0] - dgA - c[0])
    for k in range(1, 5):
        dGX = dGX + dv[k] * (z[k] - c[k])                  # factored: no wrapping in D
    Y = 1 / arb(dGm.mid())
    KX = bstar - Y * G + (1 - Y * dGX) * (X - bstar)
    proved = KX.lower() > X.lower() and KX.upper() < X.upper()
    H = mK.d2g(arb(0), o0)
    return proved, KX, dGX, bbx, H


def G0_slope(lo, hi, zguess):
    """Enclosure of G0'(b) = d g(0)/db along the branch on the b-ball [lo, hi] (factored, as in A5_krawczyk)."""
    bbx = branch_box(arb(lo), arb(hi), zguess, 3.0)
    vK, dv, mK = bbx["vK"], bbx["dv"], bbx["mK"]
    o0, oA = O0(vK[0], vK[1], vK[2]), OA(vK[0], vK[1], vK[2])
    z = coeffs(mK, arb(0), o0)
    c = coeffs(mK, vK[0], oA)
    dG = dv[0] * (z[0] - mK.dg(vK[0], oA) - c[0])
    for k in range(1, 5):
        dG = dG + dv[k] * (z[k] - c[k])
    return dG, [float(x.mid()) for x in bbx["Zm"]]


def identity_checks(steps, b_switch, Xbox=None, Z0=None):
    """Branch identity (review R02). Within each phase, the root enclosure at the right end of every step
    must lie in the solution box of the next step: since that root is the unique root of both boxes at the
    shared end point, the two boxes contain the same solution there, and the certified branch is continuous.
    The root at b = b_switch must lie in the boxes of the u-step and of the b-step that contain it, and the
    root at the end of the last (conditional) step in the box of the A5 Krawczyk test. Returns the number of
    shared end points checked. Z0: the root at b = 0, checked against the 5-point certificate, lies in the box of
    the first u-step."""
    old = ctx.prec
    ctx.prec = 200
    try:
        n = 0
        if Z0 is not None:
            # the start (review of quadrature_two_ring 19c78bb, finding 1): the root at b = 0, checked against
            # the preceding certificate, lies in the box of the first u-step, which starts at u = 0; the
            # root is unique in that box, so the continued branch starts at the certified transition
            s0 = [s_ for s_ in steps if s_["mode"] == "u"][0]
            require(arb(s0["lo_exact"]).is_zero(), "the first u-step starts at u = 0")
            K0 = [IV(v) for v in s0["K_iv"]]
            require(all(K0[k].contains(Z0[k]) for k in range(N)), "the start root lies in the first u-step box")
            n += 1
        for mode in ("u", "b"):
            ss = [s_ for s_ in steps if s_["mode"] == mode]
            for a_, b_ in zip(ss[:-1], ss[1:]):
                require(a_["hi_exact"] == b_["lo_exact"], f"{mode}-steps not contiguous at {a_['hi_exact']}")
                Kn = [IV(v) for v in b_["K_iv"]]
                Zh = [arb(x) for x in a_["Zhi_box"]]
                require(all(Kn[k].contains(Zh[k]) for k in range(N)),
                        f"branch identity fails at {mode} = {a_['hi_exact']} (end-point root not in the next box)")
                n += 1
        us = [s_ for s_ in steps if s_["mode"] == "u"]
        bs = [s_ for s_ in steps if s_["mode"] == "b"]
        u_sw = arb(b_switch) ** 2
        su = [s_ for s_ in us if arb(s_["lo_exact"]) <= u_sw and u_sw <= arb(s_["hi_exact"])]
        require(su and arb(bs[0]["lo_exact"]).contains(arb(b_switch)), "a u-step contains b_switch and the b-phase starts there")
        ctx.prec = 80
        Zsw, _ = z_point(arb(b_switch), [arb(x) for x in bs[0]["z_mid"]])
        ctx.prec = 200
        for s_ in (su[-1], bs[0]):
            Kb = [IV(v) for v in s_["K_iv"]]
            require(all(Kb[k].contains(Zsw[k]) for k in range(N)), "branch identity at the u-b switch")
        if Xbox is not None:
            Zl = [arb(x) for x in steps[-1]["Zhi_box"]]
            require(all(Xbox[k].contains(Zl[k]) for k in range(N)),
                    "branch identity between the conditional steps and the A5 Krawczyk box")
        return n
    finally:
        ctx.prec = old


# --- parallel driver ---------------------------------------------------------------------
def chunk_worker(task):
    """Continuation over one chunk [lo, hi] (exact doubles) of b, in a separate process."""
    k, mode, lo, hi, guess, root_up, logpath = task
    umode = mode == "u"
    ctx.prec = 80
    par, end = arb(lo), arb(hi)
    zg = [arb(g) for g in guess]
    root = None if root_up is None else arb(root_up)
    w = 1e-6 if umode else 2e-4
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
                info = step(par, ph, zg, g0_root=root, try_hermite=herm, umode=umode)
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
            if info["inner"] != "hermite":
                herm = False
            if steps and not box_contains(info["K_iv"], [arb(v) for v in steps[-1]["Zhi_box"]]):
                # branch identity at the shared end point, on the exact box of this step (review F02)
                jl.close()
                return {"k": k, "ok": False, "steps": steps, "fails": fails,
                        "msg": f"branch identity fails at {steps[-1]['hi_exact']}"}
            info["chunk"], info["index"] = k, len(steps)
            info["lo_exact"], info["hi_exact"] = par.str(30), ph.str(30)
            steps.append(info)
            jl.write(json.dumps(info, allow_nan=False) + "\n")
            jl.flush()
            fh.write(f"ok {mode} [{info['lo']:.9e}, {info['hi']:.9e}] A [{info['A_lo']:.6f}, {info['A_hi']:.6f}] "
                     f"h {info['h']:+.5f} {info['inner']} boxes {info['boxes']} {info['time']:.1f}s\n")
            fh.flush()
            par = ph
            hw = (info["hi"] - info["lo"]) / 2
            zg = [arb(info["z_mid"][j] + info["D_mid"][j] * hw) for j in range(N)]
            w = w * 1.25
    jl.close()
    ok = bool(par >= end) and par == end
    return {"k": k, "ok": ok, "steps": steps, "fails": fails, "time": time.perf_counter() - t0,
            "msg": "" if ok else "did not reach the end"}


def _guesses(edges, z0, start=0.0, h=0.02):
    """Floating-point guesses of (A, a, q, p) at the chunk starts (point solves marching in b)."""
    out = []
    z = [arb(v) for v in z0]
    prev = start
    for e in edges:
        if e != prev:
            n = max(1, math.ceil(abs(e - prev) / h))
            for j in range(1, n + 1):
                pj = prev + (e - prev) * j / n
                # predictor from b = 0: z(b) is even in b, use the last point only
                Z, _ = z_point(arb(pj), z)
                z = [arb(Z[i].mid()) for i in range(N)]
        Z, _ = z_point(arb(e), z)
        z = [arb(Z[i].mid()) for i in range(N)]
        out.append([float(v) for v in z])
        prev = e
    return out


def main(quick=False, workers=12, n_b=40, b_switch=0.05, cond_span=2e-4, tag=""):
    import multiprocessing as mp
    name = "six_point_continuation" + ("_quick" if quick else "") + tag
    pre = read_prerequisite("five_point_continuation.txt")
    run = RunLog(name, ["kkt_arb.py", "four_point_continuation.py", "five_point_continuation.py",
                        "six_point_continuation.py", "certio.py"], 80,
                 extra={"workers": workers, "prerequisite_A4": prerequisite_meta(pre)})
    ok = False
    summary = {}
    try:
        T0 = time.perf_counter()
        ctx.prec = 80
        z0 = [arb(v) for v in Z_A4]
        Zs, Ds = z_point(arb(0), z0)
        run.say(f"b = 0: A = {Zs[0].str(20)}, a = {Zs[1].str(20)}, q = {Zs[2].str(15)}, p = {Zs[3].str(15)} "
                f"(the 5-point input at A4); z'(0) = {[f'{d:.1e}' for d in Ds]}")
        # the start: at b = 0 the system is the 5-point system with H = 0, i.e. at A4; its root is unique in the
        # point Krawczyk box Zs, so it is the certified (A4, a, q, p)(A4) if these lie in Zs
        if pre is not None or not quick:
            c = check_prerequisite(pre, "five_point_continuation", ("A4", "a_A4", "q_A4", "p_A4"))
            require(all(Zs[k].contains(c[key]) for k, key in enumerate(("A4", "a_A4", "q_A4", "p_A4"))),
                    "the start at b = 0 is the certified A4")
            run.say("  contains the certified A4, a(A4), q(A4), p(A4)")

        u_end = _f_up(arb(b_switch) ** 2)      # the u-phase reaches b = sqrt(u_end) >= b_switch
        if quick:
            b_cond = None
            edges = [b_switch, b_switch + 0.002, b_switch + 0.004]
            root_up = None
        else:
            # A5: unique root of G0 = g(0) along the branch in b, with G0 < 0 before and > 0 after
            bstar, zs = A5_candidate(arb(B5_GUESS), [arb(v) for v in Z5_GUESS])
            run.say(f"A5 candidate: b* = {bstar.str(18)}")
            rw = KX = None
            for r in (2e-6, 5e-6, 1e-6, 5e-7):
                try:
                    proved, KXr, dGX, bbx, H = A5_krawczyk(bstar, r, zs)
                except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                    run.say(f"  Krawczyk on G0, r = {r:.0e}: error {e}")
                    continue
                run.say(f"  Krawczyk on G0, r = {r:.0e}: {proved}, G0'(X) in [{float(dGX.lower()):.5f}, "
                        f"{float(dGX.upper()):.5f}], g''(0) in [{float(H.lower()):.6f}, {float(H.upper()):.6f}]")
                if proved:
                    rw, KX, Xbox = r, KXr, bbx["K"]
                    require(bbx["dv"][0] > 0, "A'(b) > 0 on the Krawczyk ball")
                    require(H < 0, "g''(0) < 0 on the Krawczyk ball (the new point appears at the origin)")
                    break
            require(rw is not None, "A5 Krawczyk test failed for all radii")
            X = arb(bstar, rw)
            Gl, _, Zl = G0_point(arb(X.lower()), zs)
            Gr, _, Zr = G0_point(arb(X.upper()), zs)
            require(all(Xbox[k].contains(Zl[k]) and Xbox[k].contains(Zr[k]) for k in range(N)),
                    "the end-point solutions of the sign checks are on the branch of the Krawczyk box")
            require(Gl < 0 and Gr > 0, "G0 signs at the ends of the Krawczyk ball")
            run.say(f"  G0(b* - r) = {Gl.str(5)} < 0, G0(b* + r) = {Gr.str(5)} > 0: b(A5) is the unique root in X")
            ctx.prec = 128
            bstar128, zs128 = A5_candidate(bstar, zs)
            proved = False
            for k in (95, 90, 80):
                proved, KX128, _, bb128, H128 = A5_krawczyk(bstar128, arb(2) ** -k, zs128)
                if proved:
                    break
            require(proved, "128-bit Krawczyk test for b(A5)")
            require(KX128.lower() > X.lower() and KX128.upper() < X.upper(), "128-bit enclosure inside X")
            # the 128-bit branch is the branch of the 80-bit Krawczyk box: its root at the centre of KX128 lies there
            Z128, _ = z_point(arb(KX128.mid()), zs128)
            require(all(Xbox[k].contains(Z128[k]) for k in range(N)), "128-bit branch inside the 80-bit Krawczyk box")
            vK = bb128["vK"]
            run.say(f"b(A5) in {KX128.str(30, radius=True)}")
            run.say(f"A5 in {vK[0].str(30, radius=True)}")
            run.say(f"a(A5) in {vK[1].str(25, radius=True)}")
            run.say(f"q(A5) in {vK[3].str(25, radius=True)}")
            run.say(f"p(A5) in {vK[4].str(25, radius=True)}")
            run.say(f"g''(0) at A5 in {H128.str(8, radius=True)} < 0")
            # the full 6-point root at A5, for the start link of the 7-point continuation (A6 plan)
            summary.update(A5=vK[0].str(30, radius=True), b_A5=KX128.str(30, radius=True),
                           a_A5=vK[1].str(25, radius=True), q_A5=vK[3].str(25, radius=True),
                           p_A5=vK[4].str(25, radius=True))
            ctx.prec = 80
            root_up = _f_up(KX128.upper())          # conditional steps end just above the root
            # conditional range [b_cond, root_up]: every conditional step proves G0' > 0 on its own box, the
            # last unconditional step proves g(0) < 0 at b_cond, and the steps are linked to the Krawczyk box
            b_cond = _f_down(arb(X.lower()) - arb(cond_span))
            summary.update(b_switch=b_switch, u_end=u_end, b_cond=b_cond, root_up=root_up,
                           X=X.str(30, radius=True), cond_span=cond_span,
                           Xbox=[exact_interval(x) for x in Xbox])
            # chunks: equal width in b, finer near b = 0 and near A5 (smaller steps there)
            # equal-cost chunks for the step density per unit b measured in the stress runs (about 8000
            # steps per unit b up to b ~ 1, growing to about 33000 just below b(A5))
            dens = (lambda b: 8000.0 + 25000.0 * max(0.0, (b - 1.0) / (b_cond - 1.0)) ** 2)
            grid = [b_switch + (b_cond - b_switch) * j / 4000 for j in range(4001)]
            cum = [0.0]
            for j in range(4000):
                cum.append(cum[-1] + dens((grid[j] + grid[j + 1]) / 2) * (grid[j + 1] - grid[j]))
            edges = [b_switch]
            for c in range(1, n_b):
                target = cum[-1] * c / n_b
                edges.append(grid[next(i for i in range(len(cum)) if cum[i] >= target)])
            edges.append(b_cond)
            run.say(f"estimated steps in the b-phase: {cum[-1]:.0f}")
        run.say(f"u-phase: u in [0, {u_end!r}] (b up to {math.sqrt(u_end)!r}); {len(edges) - 1} chunks in b on "
                f"[{edges[0]!r}, {edges[-1]!r}]"
                + ("" if quick else f", conditional [{b_cond!r}, {root_up!r}]"))

        gz = _guesses(edges[:-1] + ([] if quick else [b_cond]), [float(x.mid()) for x in Zs])
        tasks = [(0, "u", 0.0, u_end, [float(x.mid()) for x in Zs], None, f"{name}_chunk000.partial.log")]
        for j in range(len(edges) - 1):
            tasks.append((len(tasks), "b", edges[j], edges[j + 1], gz[j], None, f"{name}_chunk{len(tasks):03d}.partial.log"))
        if not quick:
            tasks.append((len(tasks), "b", b_cond, root_up, gz[-1], root_up, f"{name}_chunk{len(tasks):03d}.partial.log"))
        here = os.path.dirname(os.path.abspath(__file__))
        tasks = [t[:-1] + (os.path.join(here, t[-1]),) for t in tasks]
        run.say(f"{len(tasks)} chunks on {workers} workers")

        results = {}
        ctxm = mp.get_context("spawn")
        with ctxm.Pool(workers) as pool:
            for res in pool.imap_unordered(chunk_worker, tasks):
                results[res["k"]] = res
                run.add_steps(res["steps"])              # checkpoint each chunk as it completes
                t = tasks[res["k"]]
                run.say(f"  chunk {res['k']:3d} {t[1]} [{t[2]!r}, {t[3]!r}]: {'ok' if res['ok'] else 'FAILED'} "
                        f"{len(res['steps'])} steps, {res.get('fails', 0)} fails, {res.get('time', 0):.0f} s {res['msg']}")
        for k in range(len(tasks)):
            require(results[k]["ok"], f"chunk {k} did not complete: {results[k]['msg']}")
        run.steps.sort(key=lambda s_: (s_["chunk"], s_["index"]))
        nlink = identity_checks(run.steps, b_switch, None if quick else Xbox, Z0=Zs)
        run.say(f"branch identity: {nlink} shared end points checked (end-point root inside both boxes)"
                + ("" if quick else ", the u-b switch, and the link to the A5 Krawczyk box"))
        require(tasks[0][2] == 0.0 and tasks[0][3] == u_end, "the u-phase covers u in [0, u_end] (b = 0 is A4)")
        require(arb(u_end).sqrt() >= arb(tasks[1][2]), "the u-phase reaches the start of the b-phase")
        for j in range(1, len(tasks) - 1):
            require(tasks[j][3] == tasks[j + 1][2], f"gap between chunks {j} and {j + 1}")
        last = tasks[-1][3]
        if not quick:
            prev = [s_ for s_ in run.steps if s_["mode"] == "b" and s_["claim"] == "all parameters in the ball"][-1]
            require(prev["hi_exact"] == run.steps[[i for i, s_ in enumerate(run.steps) if s_["claim"] != "all parameters in the ball"][0]]["lo_exact"],
                    "the conditional range starts where the unconditional steps end")
            require(prev["inner"] in ("hermite", "local"), "g(0) < 0 is proved on the last unconditional step")
        run.say(f"\ncertified: the 6-point input satisfies KKT for every b in [0, {last!r}] (u = b^2 up to {b_switch})"
                + ("" if quick else f" (conditional, i.e. only up to b(A5), beyond {b_cond!r})")
                + f"; steps {len(run.steps)}, {time.perf_counter() - T0:.0f} s")
        ok = True
    except CertError as e:
        run.say(f"CERTIFICATION FAILED: {e}")
    except BaseException as e:
        run.abort(e)
        raise
    finally:
        ctx.prec = 80
    return run.finish(ok, summary)


def _opt(name, default):
    return int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


if __name__ == "__main__":
    exit_status(main(quick="--quick" in sys.argv, workers=_opt("--workers", 12), n_b=_opt("--chunks", 40)))
