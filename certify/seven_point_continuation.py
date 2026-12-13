"""Validated continuation of the 7-point CAID {-A, -a, -b, 0, b, a, A} of the AC-AWGN channel (Line A, stage 2:
from A5 to A6). DRAFT FOR REVIEW: not run; adapted from five_point_continuation.py (same structure, one more
pair of points).

Input: support {-A, -a, -b, 0, b, a, A}, probabilities (w, q/2, p/2, p0, p/2, q/2, w), w = (1 - q - p - p0)/2.
The branch is born at A5, where a point with zero mass appears at the origin of the 6-point input, so we
continue in the mass p0 >= 0 at the origin: p0 = 0 is the 6-point input at A5. The full variable vector is
v = (A, a, b, q, p, p0) and the equations are
    E1 = i(a) - i(A),  E2 = g'(a),  E3 = i(b) - i(A),  E4 = g'(b),  E5 = i(0) - i(A)
(g'(0) = 0 by symmetry). Mode "p": parameter p0, unknowns (A, a, b, q, p); at p0 = 0 the system is the
6-point system at A5 plus G0 = g(0) = 0, whose Jacobian is nonsingular because G0' != 0 at A5. Mode "A":
parameter A, unknowns (a, b, q, p, p0), used from A(p_switch) on. Near A5 the branch moves fast in A, and a
p0-step covers 2-5 times more amplitude than an A-step (width surveys of 2026-11-27), hence p_switch = 0.05
(A ~ 6.165).

One step on a ball of the parameter proves, for every parameter in it:
  1. a unique solution in a box (parametric Krawczyk test), an enclosure of its derivative, and the root at
     the right end of the ball inside the box (branch identity; the driver links consecutive boxes);
  2. g < 0 on [0, A] except at 0, b, a and A, by
     - near 0: g(0) = g'(0) = g'''(0) = 0, so g''(x) <= h_up + (x^2/2) max g'''' on [0, d], with h_up an upper
       bound of H = g''(0) on the ball (mean-value form along the branch), d <= 0.8 b;
     - local concavity g'' < 0 on x-intervals around b and around a;
     - near A: g'(A) > 0 and |g''| <= M2;
     - in between: branch-and-bound in sigma = x/A with the mean-value form along the branch.
Every A in [A5, A6] is A(p0) or A for some parameter of the steps (continuity of the branch).

A6 (the mass at the origin splits into a symmetric pair) is the root of H(A) = g''(0) along the branch,
enclosed by a Krawczyk test in A; H < 0 before and > 0 after. The conditional steps start at or above the
left end of the Krawczyk ball, where H <= 0 follows from the uniqueness of the root in the ball, and the
origin is then handled with g'''' < 0 near 0. At A6 the fourth derivative of g at 0 is negative, so the mass
splits (splitting lemma): eight points just above A6.

Floating-point exploration (seven_point_explore.py): A6 ~ 6.978959, with thin margins (H' ~ 0.0087,
fourth derivative at 0 ~ -0.0029, |H| up to about 1.51e-3 on the range).

The chunks have equal modelled cost (number of steps from the width model W_P, W_A), not equal width: near A5
the A-steps are 30-100 times shorter than near A6. The model only sizes the chunks and the first trial step;
it plays no part in the proof.

Run (after review): .venv/bin/python certify/seven_point_continuation.py [--quick] [--workers N] [--chunks N]
                    [--pswitch P] [--plan]   (--plan: print the chunk layout and stop; --help)
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from flint import arb, ctx  # noqa: E402
from kkt_arb import GaussMix, M2_bound, is_usable  # noqa: E402
from certio import (read_prerequisite, prerequisite_meta, check_prerequisite, RunLog, CertError, require,  # noqa: E402
                    exact_interval, IV, box_contains, interval_contains, _dyadic)
from four_point_continuation import hull, sym, scan_pieces, StepFail  # noqa: E402
from five_point_continuation import mid, mv, mm, inv, solve_lin, _f_down, _f_up  # noqa: E402

TOL_BALL = 2.0 ** -30
NV, NZ = 6, 5                          # full variables (A, a, b, q, p, p0) and unknowns
DFLOOR = 0.1

# certified 6-point input at A5 (six_point_continuation.txt), the starting guess at p0 = 0: A, a, b, q, p
Z_A5 = ("6.0398312466669551031053954717", "3.306928569002213847656752", "1.0672856702859921756281169432",
        "0.2964967687938264349693457", "0.2677998096784317179630227")
# floating-point A6 (seven_point_explore.py): A, then a, b, q, p, p0
A6_GUESS = "6.978959428135"
A6_RADII = (2e-5, 1e-5, 5e-5, 1e-4, 2e-4, 5e-4)       # 80-bit Krawczyk radii, in order (2e-5 passed first)
Z6_GUESS = ("4.2534983272", "2.0475414359", "0.2636220123", "0.2336132831", "0.1128453441")

# step-width model (runs/diagnostics_20261127/survey_*.out): the largest width that passed in one trial, p0-steps
# (3e-6 at p0 = 0.002 to 0.06, 1e-5 failed) and A-steps at the listed A; log-linear in between. Used only to
# size the chunks and the first trial of a chunk.
W_P = 3e-6
W_A = ((6.045, 1e-6), (6.06, 3e-6), (6.10, 3e-6), (6.13, 1e-5), (6.17, 1e-5), (6.25, 3e-5), (6.40, 3e-5),
       (6.60, 1e-4), (6.95, 1e-4))
P_SWITCH_MAX = 0.06                    # the p0-steps were surveyed up to 0.06


# --- support, directions, offsets -----------------------------------------------------------
def mix7(A, a, b, q, p, p0, tol=None):
    if tol is None:
        tol = 2.0 ** -(ctx.prec - 20)
    A, a, b, q, p, p0 = (arb(x) for x in (A, a, b, q, p, p0))
    w = (1 - q - p - p0) / 2
    return GaussMix([-A, -a, -b, arb(0), b, a, A], [w, q / 2, p / 2, p0, p / 2, q / 2, w], A, rel_tol=tol)


def _v(*xs):
    return [arb(x) for x in xs]


def Z7():
    return _v(0, 0, 0, 0, 0, 0, 0)


def SA():
    return _v(-1, 0, 0, 0, 0, 0, 1)


def Sa():
    return _v(0, -1, 0, 0, 0, 1, 0)


def Sb():
    return _v(0, 0, -1, 0, 1, 0, 0)


def Wq():
    h = arb(1) / 2
    return [-h, h, arb(0), arb(0), arb(0), h, -h]


def Wp():
    h = arb(1) / 2
    return [-h, arb(0), h, arb(0), h, arb(0), -h]


def Wp0():
    h = arb(1) / 2
    return [-h, arb(0), arb(0), arb(1), arb(0), arb(0), -h]


DIRS = [(SA, Z7), (Sa, Z7), (Sb, Z7), (Z7, Wq), (Z7, Wp), (Z7, Wp0)]   # d/dA, d/da, d/db, d/dq, d/dp, d/dp0


def offs(A, a, b, sigma=0, tau=0, beta=0):
    """Offsets x - x_j for x = sigma*A + tau*a + beta*b and the support (-A, -a, -b, 0, b, a, A), each parameter
    used once in every entry."""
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
    return [lin(sigma + 1, tau, beta), lin(sigma, tau + 1, beta), lin(sigma, tau, beta + 1), lin(sigma, tau, beta),
            lin(sigma, tau, beta - 1), lin(sigma, tau - 1, beta), lin(sigma - 1, tau, beta)]


def OA(A, a, b):
    return offs(A, a, b, 1, 0, 0)


def Oa(A, a, b):
    return offs(A, a, b, 0, 1, 0)


def Ob(A, a, b):
    return offs(A, a, b, 0, 0, 1)


def O0(A, a, b):
    return offs(A, a, b, 0, 0, 0)


# --- equations ----------------------------------------------------------------------------------
def E_vec(m, A, a, b):
    oa, ob, oA, o0 = Oa(A, a, b), Ob(A, a, b), OA(A, a, b), O0(A, a, b)
    iA = m.i(A, oA)
    return [m.i(a, oa) - iA, m.dg(a, oa), m.i(b, ob) - iA, m.dg(b, ob), m.i(arb(0), o0) - iA]


def _col(m, A, a, b, k):
    """Column k (0: A, 1: a, 2: b, 3: q, 4: p, 5: p0) of the derivative of (E1, ..., E5) at fixed evaluation
    points, plus the motion of the evaluation points A, a and b where they depend on the variable."""
    oa, ob, oA, o0 = Oa(A, a, b), Ob(A, a, b), OA(A, a, b), O0(A, a, b)
    ds, dp = DIRS[k][0](), DIRS[k][1]()
    dIA = m.di_dir(A, ds, dp, oA)
    c1 = m.di_dir(a, ds, dp, oa) - dIA
    c2 = m.dg_dir(a, ds, dp, oa)
    c3 = m.di_dir(b, ds, dp, ob) - dIA
    c4 = m.dg_dir(b, ds, dp, ob)
    c5 = m.di_dir(arb(0), ds, dp, o0) - dIA
    if k == 0:
        g = m.dg(A, oA)
        c1, c3, c5 = c1 - g, c3 - g, c5 - g
    if k == 1:
        c1 = c1 + m.dg(a, oa)
        c2 = c2 + m.d2g(a, oa)
    if k == 2:
        c3 = c3 + m.dg(b, ob)
        c4 = c4 + m.d2g(b, ob)
    return [c1, c2, c3, c4, c5]


PAR = {"p": 5, "A": 0}
UNK = {"p": [0, 1, 2, 3, 4], "A": [1, 2, 3, 4, 5]}


def full(mode, par, z):
    v = [None] * NV
    v[PAR[mode]] = arb(par)
    for k, j in enumerate(UNK[mode]):
        v[j] = arb(z[k])
    return v


def mixv(v, tol=None):
    return mix7(v[0], v[1], v[2], v[3], v[4], v[5], tol)


def J_mat(m, v, mode):
    cols = [_col(m, v[0], v[1], v[2], k) for k in UNK[mode]]
    return [[cols[j][i] for j in range(NZ)] for i in range(NZ)]


def Epar_vec(m, v, mode):
    return _col(m, v[0], v[1], v[2], PAR[mode])


def z_point(par, zguess, mode):
    """Enclosure of the unknowns at an exact parameter value (Newton, then 5-D Krawczyk), and their derivative
    with respect to the parameter (midpoint)."""
    par = arb(par)
    z = [arb(x) for x in zguess]
    for _ in range(40):
        v = full(mode, par, z)
        m = mixv(v)
        st = mv(inv(mid(J_mat(m, v, mode))), E_vec(m, v[0], v[1], v[2]))
        z = [arb((z[k] - st[k]).mid()) for k in range(NZ)]
        if max(abs(float(s.mid())) for s in st) < 2.0 ** (-ctx.prec + 12):
            break
    r = arb(2) ** (-ctx.prec + 34)
    Zb = [arb(x, r) for x in z]
    v = full(mode, par, z)
    m = mixv(v)
    E = E_vec(m, v[0], v[1], v[2])
    Y = inv(mid(J_mat(m, v, mode)))
    vb = full(mode, par, Zb)
    YJ = mm(Y, J_mat(mixv(vb), vb, mode))
    corr = mv([[(1 if i == j else 0) - YJ[i][j] for j in range(NZ)] for i in range(NZ)], [Zb[k] - z[k] for k in range(NZ)])
    YE = mv(Y, E)
    K = [z[k] - YE[k] + corr[k] for k in range(NZ)]
    for k in range(NZ):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise RuntimeError(f"point Krawczyk failed at {mode} = {par}")
    Dp = mv(Y, Epar_vec(m, v, mode))
    return K, [-float(x.mid()) for x in Dp]


def _admissible(v, mode):
    A_, a_, b_, q_, p_, p0_ = v
    ok = b_ > 0 and b_ < a_ and a_ < A_ and q_ > 0 and p_ > 0 and q_ + p_ + p0_ < 1
    if mode == "A":
        ok = ok and p0_ > 0
    return bool(ok)


def branch_box(lo, hi, zguess, mode, grow=1.5):
    """Parametric Krawczyk on the parameter ball [lo, hi]: solution box K of the unknowns, enclosure D of their
    derivative with respect to the parameter, and the full vectors on the ball."""
    pb = hull(lo, hi)
    pm = arb(pb.mid())
    eps = arb(pb.rad())
    E_ = sym(eps)
    Zm, Dpt = z_point(pm, zguess, mode)
    zc = [arb(x.mid()) for x in Zm]
    tiny = arb(2) ** (-ctx.prec + 34)
    dmax = max(abs(d) for d in Dpt)
    Zb = [arb(zc[k], arb(max(abs(Dpt[k]), DFLOOR * dmax) * grow) * eps + tiny) for k in range(NZ)]
    vc = full(mode, pm, zc)
    Ec = E_vec(mixv(vc), vc[0], vc[1], vc[2])
    vcb = full(mode, pb, zc)
    Epc = Epar_vec(mixv(vcb, TOL_BALL), vcb, mode)
    vB = full(mode, pb, Zb)
    JB = J_mat(mixv(vB, TOL_BALL), vB, mode)
    Y = [[arb(x.mid()) for x in row] for row in inv(mid(JB))]
    YJ = mm(Y, JB)
    I_YJ = [[(1 if i == j else 0) - YJ[i][j] for j in range(NZ)] for i in range(NZ)]
    YEc, YEp = mv(Y, Ec), mv(Y, Epc)
    corr = mv(I_YJ, [Zb[k] - zc[k] for k in range(NZ)])
    K = [zc[k] - (YEc[k] + YEp[k] * E_) + corr[k] for k in range(NZ)]
    for k in range(NZ):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise StepFail(f"parametric Krawczyk failed (component {k}: K {K[k].str(6)}, box {Zb[k].str(6)})")
    vK = full(mode, pb, K)
    if not _admissible(vK, mode):
        raise StepFail("solution box outside the admissible region")
    mK = mixv(vK, TOL_BALL)
    D = solve_lin(J_mat(mK, vK, mode), [-e for e in Epar_vec(mK, vK, mode)])
    dv = [None] * NV
    dv[PAR[mode]] = arb(1)
    for k, j in enumerate(UNK[mode]):
        dv[j] = D[k]
    vm = full(mode, pm, Zm)
    return {"pb": pb, "pm": pm, "eps": eps, "Zm": Zm, "K": K, "D": D, "dv": dv, "vK": vK, "vm": vm, "mK": mK,
            "Dpt": Dpt}


def tot_dir(dv):
    """Direction (ds, dp) of the branch derivative, dv = d(A, a, b, q, p, p0)/d(parameter)."""
    dA, da, db, dq, dp_, dp0 = dv
    h = arb(1) / 2
    dw = -(dq + dp_ + dp0) * h
    return ([-dA, -da, -db, arb(0), db, da, dA],
            [dw, dq * h, dp_ * h, dp0, dp_ * h, dq * h, dw])


def coeffs(m, x, o):
    """d i(x)/d(A, a, b, q, p, p0) at fixed x."""
    return [m.di_dir(x, DIRS[k][0](), DIRS[k][1](), o) for k in range(NV)]


# --- one step -------------------------------------------------------------------------------------
def bnb(segs, mM, vm, C0, mK, vK, E_, dv, cA, curv, max_boxes=8000):
    """g < 0 on sigma-segments, with the mean-value form along the branch. cA = coefficients at x = A (with
    g'(A) included in the A-coefficient); dv = derivative of (A, a, b, q, p, p0) along the branch."""
    Am, am, bm = vm[0], vm[1], vm[2]
    Ab, ab, bb_ = vK[0], vK[1], vK[2]
    stack = list(segs)
    boxes = 0
    while stack:
        lo, hi = stack.pop()
        sm = arb(((lo + hi) / 2).mid())
        rho = arb(max(((hi - lo) / 2).upper(), (sm - lo).upper(), (hi - sm).upper()))
        Gm = mM.i(sm * Am, offs(Am, am, bm, sm)) - C0
        xb = sm * Ab
        ob = offs(Ab, ab, bb_, sm)
        dgx = mK.dg(xb, ob)
        c = coeffs(mK, xb, ob)
        Ts = dv[0] * (sm * dgx + c[0] - cA[0]) + sum((dv[k] * (c[k] - cA[k]) for k in range(1, NV)), arb(0))
        G = Gm + Ts * E_
        U = G + abs(Ab * dgx) * rho + curv * rho * rho / 2
        boxes += 1
        if U < 0:
            continue
        if G < 0:
            SB = hull(lo, hi)
            h2 = arb(mK.d2g(SB * Ab, offs(Ab, ab, bb_, SB)).upper())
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
    """An end point x of a step, serialized once (review of c7da256, F1): the exact dyadic interval
    exact_interval(x) at the current precision, which is authoritative, and a decimal ball computed from that
    interval, so that it encloses it also when x has a nonzero radius (x.str(30) encloses x, but not necessarily
    the outward-rounded lower() and upper()). For a point x the decimal string is that of x."""
    iv = exact_interval(x)
    old = ctx.prec
    ctx.prec = 400                      # the dyadic end points have at most a few hundred bits: exact here
    try:
        dec = _dyadic(iv[0]).union(_dyadic(iv[1])).str(30)
    finally:
        ctx.prec = old
    return dec, iv


def step(lo, hi, zguess, mode, h_root=None, wp=0.02, reach=0.35, d0_guess=None):
    """Certify the 7-point KKT conditions on the parameter ball [lo, hi] (p0 if mode == "p", else A).
    Unconditional (h_root=None): for every parameter in the ball. Conditional (h_root = enclosure of the root of
    H = g''(0) in A, unique in a Krawczyk ball containing [lo, hi] with H < 0 to its left): the origin argument
    uses H <= 0, which holds only up to the root; info["claim"] records it."""
    t0 = time.perf_counter()
    lo, hi = arb(lo), arb(hi)
    if h_root is not None and not (arb(lo.lower()) <= arb(arb(h_root).upper())):
        raise StepFail("conditional step entirely above the enclosure of the root of H: nothing to certify")
    bb = None
    for grow in (1.5, 3.0):
        try:
            bb = branch_box(lo, hi, zguess, mode, grow)
            break
        except StepFail as e:
            last = e
    if bb is None:
        raise last
    eps, Zm, dv, vK, vm, mK, K = bb["eps"], bb["Zm"], bb["dv"], bb["vK"], bb["vm"], bb["mK"], bb["K"]
    Zhi, _ = z_point(hi, [arb(x.mid()) for x in Zm], mode)
    for k in range(NZ):
        if not K[k].contains(Zhi[k]):
            raise StepFail(f"end-point root not inside the solution box (component {k})")
    E_ = sym(eps)
    Ab, ab, bbb = vK[0], vK[1], vK[2]
    Alo, Ahi = arb(Ab.lower()), arb(Ab.upper())
    (lo_dec, lo_iv), (hi_dec, hi_iv) = endpoint_record(lo), endpoint_record(hi)
    info = {"mode": mode, "lo": float(lo), "hi": float(hi), "lo_exact": lo_dec, "hi_exact": hi_dec,
            "lo_iv": lo_iv, "hi_iv": hi_iv,     # lossless end points (review of f0e32b4, F1)
            "A_lo": float(Alo), "A_hi": float(Ahi),
            "K_box": [x.str(30, radius=True) for x in K], "K_iv": [exact_interval(x) for x in K],
            "Zhi_box": [x.str(30, radius=True) for x in Zhi],
            "p0_lo": float(vK[5].lower()), "p0_hi": float(vK[5].upper()),
            "z_mid": [float(x.mid()) for x in Zm], "D_mid": [float(x.mid()) for x in bb["D"]],
            "claim": "all parameters in the ball" if h_root is None else "only up to the root of H"}

    Am, am, bm = vm[0], vm[1], vm[2]
    mM = mixv(vm)
    C0 = mM.i(Am, OA(Am, am, bm))

    # near A
    oAb = OA(Ab, ab, bbb)
    dgA = mK.dg(Ab, oAb)
    if not dgA > 0:
        raise StepFail(f"g'(A) not > 0: {dgA.str(5)}")
    M2 = M2_bound(Ab)
    deltaA = arb(dgA.lower()) / M2 * arb("0.9")
    cA = coeffs(mK, Ab, oAb)
    cA[0] = cA[0] + dgA
    curv = Ahi * Ahi * M2

    def offs_abs(X):                        # x absolute, independent of the parameters
        return [X + Ab, X + ab, X + bbb, X, X - bbb, X - ab, X - Ab]

    def offs_rel(c, U):                     # x = c + u, c = a or b
        if c == "a":
            return [Ab + ab + U, 2 * ab + U, ab + bbb + U, ab + U, ab - bbb + U, U, ab - Ab + U]
        return [Ab + bbb + U, ab + bbb + U, 2 * bbb + U, bbb + U, U, bbb - ab + U, bbb - Ab + U]

    # near 0: H = g''(0) on the ball by a mean-value form along the branch
    h0 = mM.d2g(arb(0), O0(Am, am, bm))
    ds, dp = tot_dir(dv)
    Th = mK.d2g_dir(arb(0), ds, dp, O0(Ab, ab, bbb))
    h_up = arb((h0 + Th * E_).upper())
    info.update(h=float(h0.mid()), h_up=float(h_up))
    if h_root is not None and h_up > 0:
        h_up = arb(0)                       # valid up to the root of H only (see docstring)
    d = min(d0_guess or 0.5 * float(bbb.lower()), 0.8 * float(bbb.lower()))
    delta0 = None
    for _ in range(14):
        npc = 4
        g4 = None
        for k in range(npc):
            xb = hull(arb(d * k / npc), arb(d * (k + 1) / npc))
            # mean-value form of the fourth derivative: value at the centre plus the fifth derivative on the piece
            # times the displacement (as in the four- and six-point drivers); the direct enclosure overestimates
            # and the search stopped short near A6 (review of 92b0ca9, R1)
            v = arb(mK.mv_x(4, xb, offs_abs).upper())
            if not is_usable(v):
                g4 = None
                break
            g4 = v if (g4 is None or v > g4) else g4
        if g4 is None or not is_usable(h_up):
            d *= 0.7
            continue
        dd = arb(d)
        g4p = g4 if g4 > 0 else arb(0)
        ok = (not g4 > 0 and not h_up > 0 and (g4 < 0 or h_up < 0)) or (h_up + dd * dd / 2 * g4p < 0)
        if ok:
            delta0 = dd
            info["g4_up"] = float(g4)
            break
        d *= 0.7
    if delta0 is None:
        raise StepFail(f"no delta near 0 (h_up = {h_up.str(5)})")

    # around b and around a: local concavity in u = x - c
    def concavity(c, cb):
        def d2g_rel(U):
            uc = arb(arb(U).mid())
            return mK.d2g(cb + uc, offs_rel(c, uc)) + mK.d3g(cb + U, offs_rel(c, U)) * (U - uc)
        uR = scan_pieces(d2g_rel, 0.0, reach, wp / 2, lambda v: v < 0)
        uL = scan_pieces(d2g_rel, 0.0, -min(reach, 0.9 * float(cb.lower())), wp / 2, lambda v: v < 0)
        if not (uR > 0 and uL < 0):
            raise StepFail(f"no local concavity around {c} (uL {uL:.3f}, uR {uR:.3f})")
        return uL, uR

    uLb, uRb = concavity("b", bbb)
    uLa, uRa = concavity("a", ab)

    # branch-and-bound on [delta0, b + uLb], [b + uRb, a + uLa], [a + uRa, A - deltaA], in sigma = x/A
    segs = []
    s1 = arb((delta0 / Ahi).lower())
    s2 = arb(((bbb + arb(uLb)) / Ab).upper())
    if s1 < s2:
        segs.append((s1, s2))
    s3 = arb(((bbb + arb(uRb)) / Ab).lower())
    s4 = arb(((ab + arb(uLa)) / Ab).upper())
    if s3 < s4:
        segs.append((s3, s4))
    s5 = arb(((ab + arb(uRa)) / Ab).lower())
    s6 = arb((1 - deltaA / Ahi).upper())
    if not s5 < s6:
        raise StepFail("regions overlap unexpectedly")
    segs.append((s5, s6))
    boxes = bnb(segs, mM, vm, C0, mK, vK, E_, dv, cA, curv)
    info.update(delta0=float(delta0), uLb=uLb, uRb=uRb, uLa=uLa, uRa=uRa, deltaA=float(deltaA), boxes=boxes,
                time=time.perf_counter() - t0)
    return info


# --- A6: g''(0) = 0 along the branch (parameter A) --------------------------------------------
def H_point(A, zguess):
    A = arb(A)
    Zm, Dpt = z_point(A, zguess, "A")
    v = full("A", A, Zm)
    m = mixv(v)
    o0 = O0(v[0], v[1], v[2])
    H = m.d2g(arb(0), o0)
    ds, dp = tot_dir([arb(1)] + [arb(x) for x in Dpt])
    dH = m.d2g_dir(arb(0), ds, dp, o0)
    return H, dH, Zm


def A6_candidate(A, zguess):
    A = arb(A)
    for _ in range(30):
        H, dH, Zm = H_point(A, zguess)
        st = (H / dH).mid()
        A = arb((A - st).mid())
        zguess = [arb(x.mid()) for x in Zm]
        if abs(float(st)) < 2.0 ** (-ctx.prec + 14):
            break
    return A, zguess


def A6_krawczyk(Astar, r, zguess):
    Astar, r = arb(Astar), arb(r)
    X = arb(Astar, r)
    H, dHm, _ = H_point(Astar, zguess)
    bb = branch_box(arb(X.lower()), arb(X.upper()), zguess, "A", 3.0)
    vK, dv, mK = bb["vK"], bb["dv"], bb["mK"]
    o0 = O0(vK[0], vK[1], vK[2])
    h = [mK.d2g_dir(arb(0), DIRS[k][0](), DIRS[k][1](), o0) for k in range(NV)]
    dHX = h[0] + sum((dv[k] * h[k] for k in range(1, NV)), arb(0))          # factored: no wrapping in D
    Y = 1 / arb(dHm.mid())
    KX = Astar - Y * H + (1 - Y * dHX) * (X - Astar)
    proved = KX.lower() > X.lower() and KX.upper() < X.upper()
    return proved, KX, dHX, bb


def identity_checks(steps, Xbox=None, Z0=None):
    """Branch identity, within each phase: the root enclosure at the right end of every step lies in the
    solution box of the next step (consecutive boxes contain the same root at the shared end point; the branch
    is continuous). The root at the end of the last (conditional) step lies in the box of the A6 Krawczyk test.
    Z0: the root at p0 = 0, checked against the 6-point certificate, lies in the box of the first p-step."""
    old = ctx.prec
    ctx.prec = 200
    try:
        n = 0
        if Z0 is not None:
            s0 = [s_ for s_ in steps if s_["mode"] == "p"][0]
            require(arb(s0["lo_exact"]).is_zero(), "the first p-step starts at p0 = 0")
            K0 = [IV(v) for v in s0["K_iv"]]
            require(all(K0[k].contains(Z0[k]) for k in range(NZ)), "the start root lies in the first p-step box")
            n += 1
        for mode in ("p", "A"):
            ss = [s_ for s_ in steps if s_["mode"] == mode]
            for a_, b_ in zip(ss[:-1], ss[1:]):
                require(a_["hi_exact"] == b_["lo_exact"], f"{mode}-steps not contiguous at {a_['hi_exact']}")
                Kn = [IV(v) for v in b_["K_iv"]]
                Zh = [arb(x) for x in a_["Zhi_box"]]
                require(all(Kn[k].contains(Zh[k]) for k in range(NZ)),
                        f"branch identity fails at {mode} = {a_['hi_exact']} (end-point root not in the next box)")
                n += 1
        if Xbox is not None:
            Zl = [arb(x) for x in steps[-1]["Zhi_box"]]
            require(all(Xbox[k].contains(Zl[k]) for k in range(NZ)),
                    "branch identity between the conditional steps and the A6 Krawczyk box")
        return n
    finally:
        ctx.prec = old


def switch_link(steps, p_sw, Zsw):
    """The p-to-A switch (review of 92b0ca9, R2): the point root Zsw = (A, a, b, q, p) at p0 = p_sw lies in the
    exact box of the p-step ending at p_sw (so it is the root of the branch continued from A5), and, mapped to the
    A-mode unknowns (a, b, q, p, p_sw), in the box of an A-step whose parameter interval contains the whole
    enclosure Zsw[0] of A(p_sw) (so the A-phase continues the same branch). Raises CertError; returns the index
    of that A-step."""
    old = ctx.prec
    ctx.prec = 200
    try:
        ps = [s_ for s_ in steps if s_["mode"] == "p"]
        As = [s_ for s_ in steps if s_["mode"] == "A"]
        pe = arb(p_sw)
        last = ps[-1]
        require(arb(last["hi_exact"]).contains(pe), "the last p-step ends at p_switch")
        Kp = [IV(v) for v in last["K_iv"]]
        require(all(Kp[k].contains(Zsw[k]) for k in range(NZ)), "the switch root lies in the box of the last p-step")
        mapped = [Zsw[1], Zsw[2], Zsw[3], Zsw[4], pe]
        A_ = Zsw[0]
        for i, s_ in enumerate(As):
            # the whole enclosure of A(p_sw) inside [lo, hi], with the lossless dyadic end points of the step: a
            # switch exactly at a step end is accepted, and the claimed parameter domain is not enlarged (review
            # of f0e32b4, F1)
            if interval_contains([s_["lo_iv"][1], s_["hi_iv"][0]], A_):
                KA = [IV(v) for v in s_["K_iv"]]
                require(all(KA[k].contains(mapped[k]) for k in range(NZ)),
                        "the switch root lies in the box of the A-step that contains A(p_switch)")
                return i
        raise CertError("no A-step contains the whole enclosure of A(p_switch)")
    finally:
        ctx.prec = old


# --- driver ----------------------------------------------------------------------------------------
def chunk_worker(task):
    """Continuation over one chunk [lo, hi] (exact doubles) of one phase, in a separate process. Every step of a
    conditional chunk is conditional (root = upper bound of the root of H)."""
    k, mode, lo, hi, guess, root_up, logpath = task
    ctx.prec = 80
    par, end = arb(lo), arb(hi)
    zg = [arb(g) for g in guess]
    root = None if root_up is None else arb(root_up)
    w = w_model(mode, lo)                           # first trial from the width model
    steps, fails = [], 0
    d0 = None                                       # previous accepted delta0, enlarged, as a hint (review 9)
    t0 = time.perf_counter()
    jl = open(logpath + ".jsonl", "w")
    with open(logpath, "w") as fh:
        while par < end:
            rem = _f_up(end - par)                  # the trial is never longer than what is left (cf. the
            if w > rem:                             # two-ring driver, review of 37e19d6)
                w = rem
            ph = par + arb(w)
            if ph > end:
                ph = end
            try:
                info = step(par, ph, zg, mode, h_root=root, d0_guess=d0)
            except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                fh.write(f"fail {mode} [{float(par):.9e}, +{w:.2e}]: {e}\n")
                fh.flush()
                fails += 1
                w /= 2
                if w < 1e-9:
                    jl.close()
                    return {"k": k, "ok": False, "steps": steps, "fails": fails,
                            "msg": f"step size below 1e-9 at {float(par):.9e}"}
                continue
            if steps and not box_contains(info["K_iv"], [arb(v) for v in steps[-1]["Zhi_box"]]):
                jl.close()
                return {"k": k, "ok": False, "steps": steps, "fails": fails,
                        "msg": f"branch identity fails at {steps[-1]['hi_exact']}"}
            info["chunk"], info["index"] = k, len(steps)
            steps.append(info)
            jl.write(json.dumps(info, allow_nan=False) + "\n")
            jl.flush()
            fh.write(f"ok {mode} [{info['lo']:.9e}, {info['hi']:.9e}] A [{info['A_lo']:.6f}, {info['A_hi']:.6f}] "
                     f"h {info['h']:+.5f} boxes {info['boxes']} {info['time']:.1f}s\n")
            fh.flush()
            par = ph
            hw = (info["hi"] - info["lo"]) / 2
            zg = [arb(info["z_mid"][j] + info["D_mid"][j] * hw) for j in range(NZ)]
            d0 = 1.3 * info["delta0"]
            w = w * 1.25
    jl.close()
    ok = bool(par >= end) and par == end
    return {"k": k, "ok": ok, "steps": steps, "fails": fails, "time": time.perf_counter() - t0,
            "msg": "" if ok else "did not reach the end"}


def w_model(mode, par):
    """Modelled step width at the parameter value par (see W_P, W_A)."""
    if mode == "p":
        return W_P
    if par <= W_A[0][0]:
        return W_A[0][1]
    for (x0, w0), (x1, w1) in zip(W_A[:-1], W_A[1:]):
        if par <= x1:
            t = (par - x0) / (x1 - x0)
            return math.exp(math.log(w0) + t * (math.log(w1) - math.log(w0)))
    return W_A[-1][1]


def cost_edges(lo, hi, n, mode, m=4000):
    """n chunks of [lo, hi] with equal modelled numbers of steps (integral of 1/w_model), and that number for
    the whole interval. The edges are doubles, strictly increasing, with the exact lo and hi at the ends."""
    xs = [lo + (hi - lo) * j / m for j in range(m + 1)]
    xs[-1] = hi
    cum = [0.0]
    for x0, x1 in zip(xs[:-1], xs[1:]):
        cum.append(cum[-1] + (x1 - x0) / w_model(mode, (x0 + x1) / 2))
    edges, j = [lo], 0
    for c in range(1, n):
        target = cum[-1] * c / n
        while cum[j + 1] < target:
            j += 1
        edges.append(xs[j] + (xs[j + 1] - xs[j]) * (target - cum[j]) / (cum[j + 1] - cum[j]))
    edges.append(hi)
    if not all(x0 < x1 for x0, x1 in zip(edges[:-1], edges[1:])):
        raise ValueError(f"chunk edges not strictly increasing on [{lo!r}, {hi!r}] with {n} chunks")
    return edges, cum[-1]


def _guesses(mode, edges, z0, start=None):
    """Floating-point guesses of the unknowns at the chunk starts (successive point solves from z0 at start)."""
    out = []
    z = [arb(x) for x in z0]
    prev = start
    h = 0.004 if mode == "p" else 0.02
    for e in edges:
        if prev is not None and e != prev:
            n = max(1, math.ceil(abs(e - prev) / h))
            for j in range(1, n + 1):               # the last substep is e itself (review 9: no repeated solve)
                Z, _ = z_point(arb(prev + (e - prev) * j / n) if j < n else arb(e), z, mode)
                z = [arb(Z[i].mid()) for i in range(NZ)]
        else:
            Z, _ = z_point(arb(e), z, mode)
            z = [arb(Z[i].mid()) for i in range(NZ)]
        out.append([float(x) for x in z])
        prev = e
    return out


def main(quick=False, p_switch=0.05, workers=12, n_chunks=96, tag="", plan_only=False):
    import multiprocessing as mp
    if not (isinstance(workers, int) and workers >= 1 and isinstance(n_chunks, int) and n_chunks >= 2
            and isinstance(p_switch, float) and 0 < p_switch <= P_SWITCH_MAX):
        raise ValueError(f"invalid options: workers {workers!r}, n_chunks {n_chunks!r}, p_switch {p_switch!r}")
    # a plan never writes under the name of a run (review of 9021b7e, R2)
    name = "seven_point_continuation" + ("_quick" if quick else "") + ("_plan" if plan_only else "") + tag
    pre = read_prerequisite("six_point_continuation.txt")
    run = RunLog(name, ["kkt_arb.py", "four_point_continuation.py", "five_point_continuation.py",
                        "seven_point_continuation.py", "certio.py"], 80,
                 extra={"workers": workers, "prerequisite_A5": prerequisite_meta(pre),
                        "controls": {"p_switch": p_switch, "n_chunks": n_chunks, "quick": quick,
                                     "W_P": W_P, "W_A": W_A}})
    ok = planned = False
    summary = {}
    try:
        T0 = time.perf_counter()
        ctx.prec = 80
        Zs, _ = z_point(arb(0), [arb(x) for x in Z_A5], "p")
        run.say(f"p0 = 0: A = {Zs[0].str(20)}, a = {Zs[1].str(18)}, b = {Zs[2].str(18)}, q = {Zs[3].str(15)}, "
                f"p = {Zs[4].str(15)} (the 6-point input at A5)")
        # the start: at p0 = 0 the system is the 6-point system with g(0) = 0, i.e. at A5; its root is unique in the
        # point Krawczyk box Zs, so it is the certified (A5, a, b, q, p)(A5) if these lie in Zs
        if pre is not None or not quick:
            c = check_prerequisite(pre, "six_point_continuation", ("A5", "a_A5", "b_A5", "q_A5", "p_A5"))
            require(all(Zs[k].contains(c[key]) for k, key in enumerate(("A5", "a_A5", "b_A5", "q_A5", "p_A5"))),
                    "the start at p0 = 0 is the certified A5")
            run.say("  contains the certified A5, a(A5), b(A5), q(A5), p(A5)")

        # A6: unique root of H = g''(0) along the branch in A, with H < 0 before and > 0 after
        Astar, zs = A6_candidate(arb(A6_GUESS), [arb(x) for x in Z6_GUESS])
        _, _, Z6 = H_point(Astar, zs)
        run.say(f"A6 candidate: A* = {Astar.str(18)}, a = {Z6[0].str(12)}, b = {Z6[1].str(12)}, q = {Z6[2].str(12)}, "
                f"p = {Z6[3].str(12)}, p0 = {Z6[4].str(12)}")
        rw = Xbox = None
        for r in A6_RADII:
            try:
                proved, KXr, dHX, bbX = A6_krawczyk(Astar, r, zs)
            except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                run.say(f"  Krawczyk on H, r = {r:.0e}: error {e}")
                continue
            run.say(f"  Krawczyk on H, r = {r:.0e}: {proved}, H'(X) in [{float(dHX.lower()):.5f}, {float(dHX.upper()):.5f}]")
            if proved:
                rw, KX, Xbox = r, KXr, bbX["K"]
                break
        require(rw is not None, "A6 Krawczyk test failed for all radii")
        X = arb(Astar, rw)
        Hl, _, Zl = H_point(arb(X.lower()), zs)
        Hr, _, Zr = H_point(arb(X.upper()), zs)
        require(all(Xbox[k].contains(Zl[k]) and Xbox[k].contains(Zr[k]) for k in range(NZ)),
                "the end-point solutions of the sign checks are on the branch of the Krawczyk box")
        require(Hl < 0 and Hr > 0, "H signs at the ends of the Krawczyk ball")
        run.say(f"  H(A* - r) = {Hl.str(5)} < 0, H(A* + r) = {Hr.str(5)} > 0: A6 is the unique root of H in X")

        if not quick:
            ctx.prec = 128
            Astar128, zs128 = A6_candidate(Astar, zs)
            proved = False
            for k in (95, 90, 80):
                proved, KX128, _, _ = A6_krawczyk(Astar128, arb(2) ** -k, zs128)
                if proved:
                    break
            require(proved, "128-bit Krawczyk test for A6")
            require(KX128.lower() > X.lower() and KX128.upper() < X.upper(), "128-bit enclosure inside X")
            bb = branch_box(arb(KX128.lower()), arb(KX128.upper()), zs128, "A", 3.0)
            vK, mK = bb["vK"], bb["mK"]
            Z128, _ = z_point(arb(KX128.mid()), zs128, "A")
            require(all(Xbox[k].contains(Z128[k]) for k in range(NZ)), "128-bit branch inside the 80-bit Krawczyk box")
            g4 = mK.d4g(arb(0), O0(vK[0], vK[1], vK[2]))
            require(g4 < 0, "fourth derivative of g at 0 is < 0 at A6 (the mass at the origin splits)")
            run.say(f"A6 in {KX128.str(30, radius=True)}")
            for nm, k in (("a", 1), ("b", 2), ("q", 3), ("p", 4), ("p0", 5)):
                run.say(f"{nm}(A6) in {vK[k].str(25, radius=True)}")
            run.say(f"g4(0) at A6 in {g4.str(8, radius=True)} < 0")
            summary.update(A6=KX128.str(30, radius=True), a_A6=vK[1].str(25, radius=True), b_A6=vK[2].str(25, radius=True),
                           q_A6=vK[3].str(25, radius=True), p_A6=vK[4].str(25, radius=True), p0_A6=vK[5].str(25, radius=True))
            ctx.prec = 80

        # phase 1 covers p0 in [0, p_sw], hence A in [A5, A(p_sw)]; phase 2 starts at A_start <= A(p_sw)
        p_sw = 0.0002 if quick else p_switch
        Zsw, _ = z_point(arb(p_sw), _guesses("p", [p_sw], Z_A5, start=0.0)[0], "p")
        A_start = _f_down(Zsw[0].lower())
        A_cond = _f_up(X.lower())                    # conditional steps start at or above X.lower()
        A_end = _f_up(KX.upper()) if quick else _f_up(KX128.upper())
        if quick:
            A_cond = A_start + 0.002
            A_end = A_cond                           # the covered end of a quick run (review of 92b0ca9, R3)
        require(A_start < A_cond, "phase 2 starts below the conditional range")
        # chunks of equal modelled cost, split between the phases in proportion to their modelled steps
        _, cost_p = cost_edges(0.0, p_sw, 1, "p")
        _, cost_A = cost_edges(A_start, A_cond, 1, "A")
        if quick:
            n_p, n_A = 2, 2
        else:
            n_p = min(n_chunks - 1, max(1, round(n_chunks * cost_p / (cost_p + cost_A))))
            n_A = n_chunks - n_p
        p_edges, _ = cost_edges(0.0, p_sw, n_p, "p")
        A_edges, _ = cost_edges(A_start, A_cond, n_A, "A")
        run.say(f"phase 1: p0 in [0, {p_sw}] in {n_p} chunks; phase 2: A in [{A_start!r}, {A_cond!r}] in {n_A} chunks"
                + ("" if quick else f", conditional [{A_cond!r}, {A_end!r}]")
                + f"; modelled steps {cost_p:.0f} + {cost_A:.0f} (equal cost per chunk)")
        if plan_only:                    # --plan: the chunk layout only, before the seeds of the workers; no step
            layout = ([("p", p_edges[j], p_edges[j + 1]) for j in range(n_p)]
                      + [("A", A_edges[j], A_edges[j + 1]) for j in range(n_A)]
                      + ([] if quick else [("A", A_cond, A_end)]))
            run.say(f"{len(layout)} chunks on {workers} workers" + ("" if quick else " (the last one conditional)"))
            for k, (mode, lo, hi) in enumerate(layout):
                run.say(f"  chunk {k:3d} {mode} [{lo!r}, {hi!r}] modelled steps {cost_edges(lo, hi, 1, mode)[1]:.0f}, "
                        f"first trial {w_model(mode, lo):.1e}")
            planned = True
            raise CertError("plan only (--plan): no steps were run")
        gp = _guesses("p", p_edges[:-1], Z_A5)
        z_sw = [float(Zsw[k].mid()) for k in (1, 2, 3, 4)] + [p_sw]
        gA = _guesses("A", A_edges[:-1] + ([] if quick else [A_cond]), z_sw, start=float(Zsw[0].mid()))
        tasks = []
        for j in range(n_p):
            tasks.append((len(tasks), "p", p_edges[j], p_edges[j + 1], gp[j], None, f"{name}_chunk{len(tasks):03d}.partial.log"))
        for j in range(n_A):
            tasks.append((len(tasks), "A", A_edges[j], A_edges[j + 1], gA[j], None, f"{name}_chunk{len(tasks):03d}.partial.log"))
        if not quick:
            tasks.append((len(tasks), "A", A_cond, A_end, gA[n_A], A_end, f"{name}_chunk{len(tasks):03d}.partial.log"))
        here = os.path.dirname(os.path.abspath(__file__))
        tasks = [t[:-1] + (os.path.join(here, t[-1]),) for t in tasks]
        run.say(f"{len(tasks)} chunks on {workers} workers")
        summary.update(p_switch=p_sw, n_p=n_p, n_A=n_A, A_start=A_start, A_cond=A_cond, A_end=A_end, X=X.str(30, radius=True),
                       Xbox=[exact_interval(x) for x in Xbox])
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
        nlink = identity_checks(run.steps, None if quick else Xbox, Z0=Zs)
        isw = switch_link(run.steps, p_sw, Zsw)
        run.say(f"  p-to-A switch: the root at p0 = {p_sw} lies in the last p-step box and in A-step {isw}")
        run.say(f"branch identity: the start at A5, {nlink - 1} shared end points"
                + ("" if quick else ", and the link of the conditional steps to the A6 Krawczyk box"))
        for j in range(len(tasks) - 1):
            if tasks[j][1] == tasks[j + 1][1]:
                require(tasks[j][3] == tasks[j + 1][2], f"gap between chunks {j} and {j + 1}")
        require(tasks[0][2] == 0.0 and tasks[n_p - 1][3] == p_sw, "phase 1 does not cover [0, p_sw]")
        require(arb(A_start) <= Zsw[0].lower(), "phase 2 starts above A(p_sw)")
        if not quick:
            unc = [s_ for s_ in run.steps if s_["claim"] == "all parameters in the ball"]
            ctx.prec = 200                                 # a decimal end-point ball containing A_cond reaches it
            reach = bool(unc) and (arb(unc[-1]["hi_exact"]).contains(arb(A_cond)) or arb(unc[-1]["hi_exact"]) > arb(A_cond))
            ctx.prec = 80
            require(reach, "the unconditional steps reach A_cond")
        run.say(f"\ncertified: the 7-point input satisfies KKT for every p0 in [0, {p_sw}] (A from A5 to A({p_sw})) "
                f"and every A in [{A_start!r}, {A_end if not quick else A_cond!r}]"
                + ("" if quick else " (conditional, i.e. only up to A6, beyond " + repr(A_cond) + ")")
                + f"; steps {len(run.steps)}, {time.perf_counter() - T0:.0f} s")
        ok = True
    except CertError as e:
        run.say(f"CERTIFICATION FAILED: {e}")
    except BaseException as e:
        run.abort(e)
        raise
    finally:
        ctx.prec = 80
    res = run.finish(ok, summary)                # a plan is INCOMPLETE: never a certificate
    return PLANNED if planned else res


PLANNED = "plan printed"                         # main's result when --plan printed the layout


def _cli(argv=None):
    """Command line; unknown options are rejected before any file is written (review of 9021b7e, R1)."""
    import argparse

    def pos_int(lo):
        def f(x):
            v = int(x)
            if v < lo:
                raise argparse.ArgumentTypeError(f"must be an integer >= {lo}")
            return v
        return f

    def pswitch(x):
        v = float(x)
        if not (math.isfinite(v) and 0 < v <= P_SWITCH_MAX):
            raise argparse.ArgumentTypeError(f"must be in (0, {P_SWITCH_MAX}]")
        return v

    ap = argparse.ArgumentParser(prog="seven_point_continuation.py", allow_abbrev=False,
                                 description="Validated continuation of the 7-point CAID from A5 to A6.")
    ap.add_argument("--quick", action="store_true", help="short test run (p0 to 0.0002, then 0.002 in A)")
    ap.add_argument("--plan", action="store_true",
                    help="print the chunk layout and stop (files named _plan, status INCOMPLETE, exit 0)")
    ap.add_argument("--workers", type=pos_int(1), default=12, help="worker processes (default 12)")
    ap.add_argument("--chunks", type=pos_int(2), default=96,
                    help="chunks of the two unconditional phases (default 96); the full run adds the conditional one")
    ap.add_argument("--pswitch", type=pswitch, default=0.05, help=f"p0 of the switch to A (default 0.05, at most "
                                                                    f"{P_SWITCH_MAX})")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = _cli()
    r = main(quick=a.quick, workers=a.workers, n_chunks=a.chunks, p_switch=a.pswitch, plan_only=a.plan)
    sys.exit(0 if (r is True or r == PLANNED) else 1)
