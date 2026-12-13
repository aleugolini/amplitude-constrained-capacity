"""Validated continuation of the 5-point CAID {-A, -a, 0, a, A} of the AC-AWGN channel (Line A, stage 2,
second milestone: from A3 to A4).

Input: support {-A, -a, 0, a, A}, probabilities ((1-q-p)/2, q/2, p, q/2, (1-q-p)/2). The branch is born
at A3, where a point with zero mass appears at the origin of the 4-point input, so we continue in the
mass p >= 0 at the origin: p = 0 is the 4-point input at A3. The unknowns are z = (A, a, q), and
    E1 = i(a) - i(A) = 0,      E2 = g'(a) = 0,      E3 = i(0) - i(A) = 0
(g'(0) = 0 by symmetry). At p = 0 the system is the 4-point system plus G0 = g(0) = 0, whose Jacobian is
nonsingular because G0' != 0 at a(A3).

One step on a ball of p proves, for every p in it:
  1. a unique solution z(p) in a box (parametric Krawczyk test), and an enclosure of z'(p);
  2. g < 0 on [0, A] except at 0, a and A, by
     - near 0: g(0) = g'(0) = g'''(0) = 0, so g''(x) <= h_up + (x^2/2) max g'''' on [0, d], with h_up an
       upper bound of H = g''(0) on the ball;
     - local concavity g'' < 0 on an x-interval around a;
     - near A: g'(A) > 0 and |g''| <= M2;
     - in between: branch-and-bound in sigma = x/A with the mean-value form along the branch.
Every A in [A3, A4] is A(p) for some p (continuity of the branch), so the 5-point input is the CAID there.

A4 (the point at the origin splits into a symmetric pair) is the root of H(p) = g''(0) along the branch,
enclosed by a Krawczyk test in p; H < 0 before and > 0 after. On the last steps below A4, H <= 0 follows
from that uniqueness, and the origin is handled with g'''' < 0 near 0.

Run: .venv/bin/python certify/five_point_continuation.py [--quick]
"""
import json
import math
import sys
import os
import time

sys.path.insert(0, os.path.dirname(__file__))
from flint import arb, ctx  # noqa: E402
from kkt_arb import GaussMix, M2_bound, is_usable  # noqa: E402
from certio import read_prerequisite, prerequisite_meta, check_prerequisite, RunLog, CertError, require, exit_status, exact_interval, IV, box_contains  # noqa: E402
from four_point_continuation import hull, sym, scan_pieces, StepFail  # noqa: E402

TOL_BALL = 2.0 ** -30

# certified 4-point input at A3 (four_point_continuation.txt), used as the starting guess at p = 0
Z_A3 = ("4.02127532220691232334502554529", "1.22895590968965109924444947298", "0.4156984583138634396382467")


# --- support, directions, offsets --------------------------------------------------------
def mix5(A, a, q, p, tol=None):
    if tol is None:
        tol = 2.0 ** -(ctx.prec - 20)
    A, a, q, p = arb(A), arb(a), arb(q), arb(p)
    return GaussMix([-A, -a, arb(0), a, A], [(1 - q - p) / 2, q / 2, p, q / 2, (1 - q - p) / 2], A, rel_tol=tol)


def Z5():
    return [arb(0)] * 5


def SA():
    return [arb(-1), arb(0), arb(0), arb(0), arb(1)]


def Sa():
    return [arb(0), arb(-1), arb(0), arb(1), arb(0)]


def Wq():
    h = arb(1) / 2
    return [-h, h, arb(0), h, -h]


def Wp():
    h = arb(1) / 2
    return [-h, arb(0), arb(1), arb(0), -h]


DIRS = [(SA, Z5), (Sa, Z5), (Z5, Wq), (Z5, Wp)]     # d/dA, d/da, d/dq, d/dp


def offs(A, a, sigma=0, tau=0):
    """Offsets x - x_j for x = sigma*A + tau*a and support (-A, -a, 0, a, A), each parameter used once."""
    A, a = arb(A), arb(a)

    def lin(s, t):
        v = arb(0)
        if s != 0:
            v = v + s * A
        if t != 0:
            v = v + t * a
        return v
    return [lin(sigma + 1, tau), lin(sigma, tau + 1), lin(sigma, tau), lin(sigma, tau - 1), lin(sigma - 1, tau)]


def OA(A, a):
    return offs(A, a, 1, 0)


def Oa(A, a):
    return offs(A, a, 0, 1)


def O0(A, a):
    return offs(A, a, 0, 0)


# --- small interval linear algebra ---------------------------------------------------------
def mid(M):
    return [[arb(v.mid()) for v in row] for row in M]


def mv(M, v):
    return [sum((M[i][j] * v[j] for j in range(len(v))), arb(0)) for i in range(len(M))]


def mm(M, N):
    n, k = len(M), len(N[0])
    return [[sum((M[i][l] * N[l][j] for l in range(len(N))), arb(0)) for j in range(k)] for i in range(n)]


def inv(M):
    """Gauss-Jordan inverse with partial pivoting (by midpoint magnitude)."""
    n = len(M)
    A = [list(row) + [arb(1) if i == j else arb(0) for j in range(n)] for i, row in enumerate(M)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(float(A[r][c].mid())))
        if A[piv][c].contains(0):
            raise ZeroDivisionError("singular interval matrix")
        A[c], A[piv] = A[piv], A[c]
        pv = A[c][c]
        A[c] = [v / pv for v in A[c]]
        for r in range(n):
            if r != c:
                f = A[r][c]
                A[r] = [A[r][j] - f * A[c][j] for j in range(2 * n)]
    return [row[n:] for row in A]


def _amax(vals):
    """Maximum of exact points (arb with zero radius): exact comparisons. A non-finite value (NaN or
    infinite) makes the bound unusable and raises, since a comparison with NaN is always false and the
    maximum would silently skip it (same pattern as review R01)."""
    if not all(arb(v).is_finite() for v in vals):
        raise ZeroDivisionError("non-finite value in a norm bound")
    m = vals[0]
    for v in vals[1:]:
        if v > m:
            m = v
    return m


def solve_lin(J, b):
    """Enclosure of {x : Jx = b, J in J, b in b} by a preconditioned residual bound
    (see four_point_continuation.solve_lin)."""
    n = len(J)
    Y = [[arb(v.mid()) for v in row] for row in inv(mid(J))]
    xm = [arb(v.mid()) for v in mv(Y, [arb(v.mid()) for v in b])]
    r = [b[k] - sum((J[k][j] * xm[j] for j in range(n)), arb(0)) for k in range(n)]
    YJ = mm(Y, J)
    rows = [arb(sum((abs((1 if i == j else 0) - YJ[i][j]) for j in range(n)), arb(0)).upper()) for i in range(n)]
    rho = _amax(rows)
    if not rho < 1:
        raise ZeroDivisionError("preconditioned linear solve: contraction >= 1")
    nYr = [arb(abs(v).upper()) for v in mv(Y, r)]
    e = arb((_amax(nYr) / (1 - rho)).upper())
    return [xm[i] + arb(0, (nYr[i] + rows[i] * e).upper()) for i in range(n)]


# --- equations ---------------------------------------------------------------------------
def E_vec(m, A, a):
    oa, oA, o0 = Oa(A, a), OA(A, a), O0(A, a)
    iA = m.i(A, oA)
    return [m.i(a, oa) - iA, m.dg(a, oa), m.i(arb(0), o0) - iA]


def _col(m, A, a, k, dgA=None, dga=None, d2ga=None):
    """Column k (0: A, 1: a, 2: q, 3: p) of the derivative of (E1, E2, E3) at fixed evaluation
    points, plus the motion of the evaluation points a and A where they depend on the unknown."""
    oa, oA, o0 = Oa(A, a), OA(A, a), O0(A, a)
    ds, dp = DIRS[k][0](), DIRS[k][1]()
    dIA = m.di_dir(A, ds, dp, oA)
    c1 = m.di_dir(a, ds, dp, oa) - dIA
    c2 = m.dg_dir(a, ds, dp, oa)
    c3 = m.di_dir(arb(0), ds, dp, o0) - dIA
    if k == 0:
        g = m.dg(A, oA) if dgA is None else dgA
        c1, c3 = c1 - g, c3 - g
    if k == 1:
        c1 = c1 + (m.dg(a, oa) if dga is None else dga)
        c2 = c2 + (m.d2g(a, oa) if d2ga is None else d2ga)
    return [c1, c2, c3]


# Full variable vector v = (A, a, q, p). Mode "p": parameter p, unknowns (A, a, q); mode "A": parameter A,
# unknowns (a, q, p). Near A3 (p = 0 on the boundary) we use mode "p"; near A4, where A'(p) is large
# and the Jacobian in (A, a, q) is nearly singular, mode "A".
PAR = {"p": 3, "A": 0}
UNK = {"p": [0, 1, 2], "A": [1, 2, 3]}


def full(mode, par, z):
    v = [None] * 4
    v[PAR[mode]] = arb(par)
    for k, j in enumerate(UNK[mode]):
        v[j] = arb(z[k])
    return v


def mixv(v, tol=None):
    return mix5(v[0], v[1], v[2], v[3], tol)


def J_mat(m, v, mode):
    cols = [_col(m, v[0], v[1], k) for k in UNK[mode]]
    return [[cols[j][i] for j in range(3)] for i in range(3)]


def Epar_vec(m, v, mode):
    return _col(m, v[0], v[1], PAR[mode])


def z_point(par, zguess, mode):
    """Enclosure of the unknowns at an exact parameter value (Newton, then 3-D Krawczyk), and their
    derivative with respect to the parameter (midpoint)."""
    par = arb(par)
    z = [arb(v) for v in zguess]
    for _ in range(40):
        v = full(mode, par, z)
        m = mixv(v)
        st = mv(inv(mid(J_mat(m, v, mode))), E_vec(m, v[0], v[1]))
        z = [arb((z[k] - st[k]).mid()) for k in range(3)]
        if max(abs(float(s.mid())) for s in st) < 2.0 ** (-ctx.prec + 12):
            break
    r = arb(2) ** (-ctx.prec + 34)          # above |Y| times the integration error of E
    Zb = [arb(x, r) for x in z]
    v = full(mode, par, z)
    m = mixv(v)
    E = E_vec(m, v[0], v[1])
    Y = inv(mid(J_mat(m, v, mode)))
    vb = full(mode, par, Zb)
    YJ = mm(Y, J_mat(mixv(vb), vb, mode))
    corr = mv([[(1 if i == j else 0) - YJ[i][j] for j in range(3)] for i in range(3)], [Zb[k] - z[k] for k in range(3)])
    YE = mv(Y, E)
    K = [z[k] - YE[k] + corr[k] for k in range(3)]
    for k in range(3):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise RuntimeError(f"point Krawczyk failed at {mode} = {par}")
    Dp = mv(Y, Epar_vec(m, v, mode))
    return K, [-float(x.mid()) for x in Dp]


def _admissible(v, mode):
    A_, a_, q_, p_ = v
    ok = a_ > 0 and a_ < A_ and q_ > 0 and q_ + p_ < 1
    if mode == "A":
        ok = ok and p_ > 0
    return bool(ok)


DFLOOR = 0.1


def branch_box(lo, hi, zguess, mode, grow=1.5):
    """Parametric Krawczyk on the parameter ball [lo, hi]: solution box K of the unknowns, enclosure D of
    their derivative with respect to the parameter, and the full vectors on the ball."""
    pb = hull(lo, hi)
    pm = arb(pb.mid())
    eps = arb(pb.rad())
    E_ = sym(eps)
    Zm, Dpt = z_point(pm, zguess, mode)
    zc = [arb(x.mid()) for x in Zm]
    tiny = arb(2) ** (-ctx.prec + 34)
    # box radii follow the derivative, with a floor so that a component with a turning point
    # (derivative ~ 0) keeps room for the wrapping coming from the other components
    dmax = max(abs(d) for d in Dpt)
    Zb = [arb(zc[k], arb(max(abs(Dpt[k]), DFLOOR * dmax) * grow) * eps + tiny) for k in range(3)]
    vc = full(mode, pm, zc)
    Ec = E_vec(mixv(vc), vc[0], vc[1])
    vcb = full(mode, pb, zc)
    Epc = Epar_vec(mixv(vcb, TOL_BALL), vcb, mode)
    vB = full(mode, pb, Zb)
    JB = J_mat(mixv(vB, TOL_BALL), vB, mode)
    Y = [[arb(x.mid()) for x in row] for row in inv(mid(JB))]
    YJ = mm(Y, JB)
    I_YJ = [[(1 if i == j else 0) - YJ[i][j] for j in range(3)] for i in range(3)]
    YEc, YEp = mv(Y, Ec), mv(Y, Epc)
    corr = mv(I_YJ, [Zb[k] - zc[k] for k in range(3)])
    K = [zc[k] - (YEc[k] + YEp[k] * E_) + corr[k] for k in range(3)]
    for k in range(3):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise StepFail(f"parametric Krawczyk failed (component {k}: K {K[k].str(6)}, box {Zb[k].str(6)})")
    vK = full(mode, pb, K)
    if not _admissible(vK, mode):
        raise StepFail("solution box outside the admissible region")
    mK = mixv(vK, TOL_BALL)
    D = solve_lin(J_mat(mK, vK, mode), [-e for e in Epar_vec(mK, vK, mode)])
    dv = [None] * 4
    dv[PAR[mode]] = arb(1)
    for k, j in enumerate(UNK[mode]):
        dv[j] = D[k]
    vm = full(mode, pm, Zm)
    return {"pb": pb, "pm": pm, "eps": eps, "Zm": Zm, "K": K, "D": D, "dv": dv, "vK": vK, "vm": vm, "mK": mK,
            "Dpt": Dpt}


def tot_dir(dv):
    """Direction (ds, dp) of the branch derivative, dv = d(A, a, q, p)/d(parameter)."""
    dA, da, dq, dp_ = dv
    h = arb(1) / 2
    return [-dA, -da, arb(0), da, dA], [-(dq + dp_) * h, dq * h, dp_, dq * h, -(dq + dp_) * h]


def coeffs(m, x, o):
    """d i(x)/d(A, a, q, p) at fixed x."""
    return [m.di_dir(x, DIRS[k][0](), DIRS[k][1](), o) for k in range(4)]


# --- one step ------------------------------------------------------------------------------
def bnb(segs, mM, Am, am, C0, mK, Ab, ab, E_, dv, cA, curv, max_boxes=8000):
    """g < 0 on sigma-segments, with the mean-value form along the branch. cA = coefficients at x = A
    (with g'(A) included in the A-coefficient); dv = derivative of (A, a, q, p) along the branch."""
    stack = list(segs)
    boxes = 0
    while stack:
        lo, hi = stack.pop()
        sm = arb(((lo + hi) / 2).mid())
        rho = arb(max(((hi - lo) / 2).upper(), (sm - lo).upper(), (hi - sm).upper()))
        Gm = mM.i(sm * Am, offs(Am, am, sm)) - C0
        xb = sm * Ab
        ob = offs(Ab, ab, sm)
        dgx = mK.dg(xb, ob)
        c = coeffs(mK, xb, ob)
        Ts = dv[0] * (sm * dgx + c[0] - cA[0]) + dv[1] * (c[1] - cA[1]) + dv[2] * (c[2] - cA[2]) + dv[3] * (c[3] - cA[3])
        G = Gm + Ts * E_
        U = G + abs(Ab * dgx) * rho + curv * rho * rho / 2
        boxes += 1
        if U < 0:
            continue
        if G < 0:
            # Taylor in sigma with the local upper bound of d^2 g/d sigma^2 = A^2 g''(x) on the box
            # (sigma in [lo, hi] lies within rho of sm), instead of the global |g''| <= M2
            SB = hull(lo, hi)
            h2 = arb(mK.d2g(SB * Ab, offs(Ab, ab, SB)).upper())
            if h2 < 0:
                h2 = arb(0)
            U = G + abs(Ab * dgx) * rho + arb(Ab.upper()) ** 2 * h2 * rho * rho / 2
            if U < 0:
                continue
        if boxes > max_boxes or not (G < 0):
            raise StepFail(f"B&B failed at sigma in [{float(lo):.4f}, {float(hi):.4f}], G = {G.str(5)}, boxes {boxes}")
        stack += [(lo, arb(sm)), (arb(sm), hi)]
    return boxes


def step(lo, hi, zguess, mode, h_root=None, wp=0.02, reach=0.35, d0_guess=None):
    """Certify the 5-point KKT conditions on the parameter ball [lo, hi] (p if mode == "p", else A).

    Unconditional (h_root=None): for every parameter in the ball. Conditional (h_root = enclosure of the
    root of H = g''(0), in the same parameter, unique in a Krawczyk ball containing [lo, hi] with H < 0 to
    its left): the origin argument uses H <= 0, which holds only up to the root; info["claim"] records it."""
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
    pm, eps, Zm, dv, vK, vm, mK = bb["pm"], bb["eps"], bb["Zm"], bb["dv"], bb["vK"], bb["vm"], bb["mK"]
    # branch identity (review R02): the root at the right end of the ball lies in this box; the driver checks
    # that it also lies in the box of the next step
    K = bb["K"]
    Zhi, _ = z_point(hi, [arb(x.mid()) for x in Zm], mode)
    for k in range(3):
        if not K[k].contains(Zhi[k]):
            raise StepFail(f"end-point root not inside the solution box (component {k})")
    E_ = sym(eps)
    Ab, ab = vK[0], vK[1]
    Alo, Ahi = arb(Ab.lower()), arb(Ab.upper())
    info = {"mode": mode, "lo": float(lo), "hi": float(hi), "A_lo": float(Alo), "A_hi": float(Ahi),
            "K_box": [x.str(30, radius=True) for x in K], "K_iv": [exact_interval(x) for x in K], "Zhi_box": [x.str(30, radius=True) for x in Zhi],
            "p_lo": float(vK[3].lower()), "p_hi": float(vK[3].upper()),
            "z_mid": [float(x.mid()) for x in Zm], "D_mid": [float(x.mid()) for x in bb["D"]],
            "claim": "all parameters in the ball" if h_root is None else "only up to the root of H"}

    # point data at the midpoint of the ball
    Am, am = vm[0], vm[1]
    mM = mixv(vm)
    C0 = mM.i(Am, OA(Am, am))

    # near A
    oAb = OA(Ab, ab)
    dgA = mK.dg(Ab, oAb)
    if not dgA > 0:
        raise StepFail(f"g'(A) not > 0: {dgA.str(5)}")
    M2 = M2_bound(Ab)
    deltaA = arb(dgA.lower()) / M2 * arb("0.9")
    cA = coeffs(mK, Ab, oAb)
    cA[0] = cA[0] + dgA
    curv = Ahi * Ahi * M2

    def offs_abs(X):                       # x absolute, independent of the parameters
        return [X + Ab, X + ab, X, X - ab, X - Ab]

    def offs_rel(U):                       # x = a + u
        return [Ab + ab + U, 2 * ab + U, ab + U, U, ab - Ab + U]

    # near 0: H = g''(0) on the ball by a mean-value form along the branch
    h0 = mM.d2g(arb(0), O0(Am, am))
    ds, dp = tot_dir(dv)
    Th = mK.d2g_dir(arb(0), ds, dp, O0(Ab, ab))
    h_up = arb((h0 + Th * E_).upper())
    info.update(h=float(h0.mid()), h_up=float(h_up))
    if h_root is not None and h_up > 0:
        h_up = arb(0)                      # valid up to the root of H only (see docstring)
    d = min(d0_guess or 0.5 * float(ab.lower()), 0.8 * float(ab.lower()))
    delta0 = None
    for _ in range(14):
        npc = 4
        g4 = None
        for k in range(npc):
            xb = hull(arb(d * k / npc), arb(d * (k + 1) / npc))
            v = arb(mK.d4g(xb, offs_abs(xb)).upper())
            if not is_usable(v):
                g4 = None                     # no usable bound on this piece: this d is not usable
                break
            g4 = v if (g4 is None or v > g4) else g4
        if g4 is None or not is_usable(h_up):
            d *= 0.7                          # NaN or infinite bounds never count (review R01)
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

    # around a: local concavity in u = x - a
    def d2g_rel(U):
        uc = arb(arb(U).mid())
        return mK.d2g(ab + uc, offs_rel(uc)) + mK.d3g(ab + U, offs_rel(U)) * (U - uc)

    uR = scan_pieces(d2g_rel, 0.0, reach, wp / 2, lambda v: v < 0)
    uL = scan_pieces(d2g_rel, 0.0, -min(reach, 0.9 * float(ab.lower())), wp / 2, lambda v: v < 0)
    if not (uR > 0 and uL < 0):
        raise StepFail(f"no local concavity around a (uL {uL:.3f}, uR {uR:.3f})")

    # branch-and-bound on [delta0, a + uL] and [a + uR, A - deltaA], in sigma = x/A
    segs = []
    s_a = arb((delta0 / Ahi).lower())
    s_b = arb(((ab + arb(uL)) / Ab).upper())
    if s_a < s_b:
        segs.append((s_a, s_b))
    s_c = arb(((ab + arb(uR)) / Ab).lower())
    s_d = arb((1 - deltaA / Ahi).upper())
    if not s_c < s_d:
        raise StepFail("regions overlap unexpectedly")
    segs.append((s_c, s_d))
    boxes = bnb(segs, mM, Am, am, C0, mK, Ab, ab, E_, dv, cA, curv)
    info.update(delta0=float(delta0), uL=uL, uR=uR, deltaA=float(deltaA), boxes=boxes,
                time=time.perf_counter() - t0)
    return info


# --- A4: g''(0) = 0 along the branch (parameter A) --------------------------------------
def H_point(A, zguess):
    A = arb(A)
    Zm, Dpt = z_point(A, zguess, "A")
    v = full("A", A, Zm)
    m = mixv(v)
    o0 = O0(v[0], v[1])
    H = m.d2g(arb(0), o0)
    ds, dp = tot_dir([arb(1)] + [arb(x) for x in Dpt])
    dH = m.d2g_dir(arb(0), ds, dp, o0)
    return H, dH, Zm


def A4_candidate(A, zguess):
    A = arb(A)
    for _ in range(30):
        H, dH, Zm = H_point(A, zguess)
        st = (H / dH).mid()
        A = arb((A - st).mid())
        zguess = [arb(x.mid()) for x in Zm]
        if abs(float(st)) < 2.0 ** (-ctx.prec + 14):
            break
    return A, zguess


def A4_krawczyk(Astar, r, zguess):
    Astar, r = arb(Astar), arb(r)
    X = arb(Astar, r)
    H, dHm, _ = H_point(Astar, zguess)
    bb = branch_box(arb(X.lower()), arb(X.upper()), zguess, "A", 3.0)
    vK, dv, mK = bb["vK"], bb["dv"], bb["mK"]
    o0 = O0(vK[0], vK[1])
    h = [mK.d2g_dir(arb(0), DIRS[k][0](), DIRS[k][1](), o0) for k in range(4)]
    dHX = h[0] + dv[1] * h[1] + dv[2] * h[2] + dv[3] * h[3]          # factored: no wrapping in D
    Y = 1 / arb(dHm.mid())
    KX = Astar - Y * H + (1 - Y * dHX) * (X - Astar)
    proved = KX.lower() > X.lower() and KX.upper() < X.upper()
    return proved, KX, dHX, bb


# --- exploration (floating point, not part of the proof) ----------------------------------
def explore(p_max=0.5, dp=0.01):
    ctx.prec = 80
    z = [arb(v) for v in Z_A3]
    p = 0.0
    while p <= p_max:
        Zm, Dpt = z_point(arb(p), z, "p")
        m = mix5(Zm[0], Zm[1], Zm[2], arb(p))
        o0 = O0(Zm[0], Zm[1])
        H = m.d2g(arb(0), o0)
        g4 = m.d4g(arb(0), o0)
        print(f"p {p:.3f}  A {float(Zm[0].mid()):.6f}  a {float(Zm[1].mid()):.6f}  q {float(Zm[2].mid()):.6f}  "
              f"H {float(H.mid()):+.5f}  g4(0) {float(g4.mid()):+.4f}  A' {Dpt[0]:+.3f}", flush=True)
        if float(H.mid()) > 0:
            break
        z = [arb(float(Zm[k].mid()) + Dpt[k] * dp) for k in range(3)]
        p += dp


def identity_checks(steps, Xbox=None, Z0=None):
    """Branch identity (review R02), within each phase: the root enclosure at the right end of every step
    must lie in the solution box of the next step, so that the boxes of consecutive steps contain the same
    root at the shared end point and the certified branch is continuous (needed in phase p, where the
    coverage of [A3, A(p_sw)] uses the intermediate value theorem for A(p), and along the conditional
    steps). The root at the end of the last (conditional) step must lie in the box of the A4 Krawczyk test,
    so that H along the steps is H along the Krawczyk branch. The two phases need no link: phase 2 covers
    its range of A directly. Z0: the root at p = 0, checked against the 4-point certificate, lies in the box of
    the first p-step."""
    old = ctx.prec
    ctx.prec = 200
    try:
        n = 0
        if Z0 is not None:
            # the start (review of quadrature_two_ring 19c78bb, finding 1): the root at p = 0, checked against
            # the preceding certificate, lies in the box of the first p-step, which starts at p = 0; the
            # root is unique in that box, so the continued branch starts at the certified transition
            s0 = [s_ for s_ in steps if s_["mode"] == "p"][0]
            require(arb(s0["lo_exact"]).is_zero(), "the first p-step starts at p = 0")
            K0 = [IV(v) for v in s0["K_iv"]]
            require(all(K0[k].contains(Z0[k]) for k in range(3)), "the start root lies in the first p-step box")
            n += 1
        for mode in ("p", "A"):
            ss = [s_ for s_ in steps if s_["mode"] == mode]
            for a_, b_ in zip(ss[:-1], ss[1:]):
                require(a_["hi_exact"] == b_["lo_exact"], f"{mode}-steps not contiguous at {a_['hi_exact']}")
                Kn = [IV(v) for v in b_["K_iv"]]
                Zh = [arb(x) for x in a_["Zhi_box"]]
                require(all(Kn[k].contains(Zh[k]) for k in range(3)),
                        f"branch identity fails at {mode} = {a_['hi_exact']} (end-point root not in the next box)")
                n += 1
        if Xbox is not None:
            Zl = [arb(x) for x in steps[-1]["Zhi_box"]]
            require(all(Xbox[k].contains(Zl[k]) for k in range(3)),
                    "branch identity between the conditional steps and the A4 Krawczyk box")
        return n
    finally:
        ctx.prec = old


# --- driver --------------------------------------------------------------------------------
def _continue(run, mode, lo, hi, zg, w, w_max, w_min, root=None, cond_from=None):
    """Continuation in the parameter of mode from lo to hi. Steps whose left end is >= cond_from are
    conditional on the parameter being at most the root of H (root = its Krawczyk enclosure).
    Returns (reached_end, zg, last_info)."""
    par = arb(lo)
    last = None
    while par < hi:
        ph = par + arb(w)
        if ph > hi:
            ph = hi
        cond = cond_from is not None and bool(par >= cond_from)
        if cond_from is not None and not cond and ph > cond_from:
            ph = cond_from
        try:
            info = step(par, ph, zg, mode, h_root=(root if cond else None))
        except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
            run.say(f"  fail {mode} [{float(par):.6e}, +{w:.2e}]: {e}")
            w /= 2
            if w < w_min:
                run.say(f"step size below {w_min:.0e}: stop")
                return False, zg, last
            continue
        run.step(info)
        z = info["z_mid"]
        run.say(f"  ok {mode} [{info['lo']:.6e}, {info['hi']:.6e}]  A [{info['A_lo']:.6f}, {info['A_hi']:.6f}]  "
                f"p [{info['p_lo']:.5f}, {info['p_hi']:.5f}]  h {info['h']:+.4f} d0 {info['delta0']:.3f} "
                f"boxes {info['boxes']:4d} {info['time']:.1f}s{'  [claim only up to the root of H]' if cond else ''}")
        par = ph
        hw = (info["hi"] - info["lo"]) / 2
        zg = [arb(z[k] + info["D_mid"][k] * hw) for k in range(3)]
        last = info
        w = min(w * 1.4, w_max)
    return True, zg, last


def _f_down(x):
    """Largest double <= the exact point x (an arb with zero radius or a bound)."""
    f = float(arb(x).lower())
    while arb(f) > arb(x).lower():
        f = math.nextafter(f, -math.inf)
    return f


def _f_up(x):
    f = float(arb(x).upper())
    while arb(f) < arb(x).upper():
        f = math.nextafter(f, math.inf)
    return f


def chunk_worker(task):
    """Continuation over one chunk [lo, hi] (exact doubles) of one phase, in a separate process.
    Every step of a conditional chunk is conditional (root = upper bound of the root of H)."""
    k, mode, lo, hi, guess, root_up, logpath = task
    ctx.prec = 80
    par, end = arb(lo), arb(hi)
    zg = [arb(g) for g in guess]
    root = None if root_up is None else arb(root_up)
    w = 4e-5 if mode == "p" else 1e-4
    steps, fails = [], 0
    t0 = time.perf_counter()
    jl = open(logpath + ".jsonl", "w")
    with open(logpath, "w") as fh:
        while par < end:
            ph = par + arb(w)
            if ph > end:
                ph = end
            try:
                info = step(par, ph, zg, mode, h_root=root)
            except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                fh.write(f"fail {mode} [{float(par):.9e}, +{w:.2e}]: {e}\n")
                fh.flush()
                fails += 1
                w /= 2
                if w < 1e-8:
                    jl.close()
                    return {"k": k, "ok": False, "steps": steps, "fails": fails,
                            "msg": f"step size below 1e-8 at {float(par):.9e}"}
                continue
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
                     f"h {info['h']:+.4f} boxes {info['boxes']} {info['time']:.1f}s\n")
            fh.flush()
            par = ph
            hw = (info["hi"] - info["lo"]) / 2
            zg = [arb(info["z_mid"][j] + info["D_mid"][j] * hw) for j in range(3)]
            w = w * 1.25
    jl.close()
    ok = bool(par >= end) and par == end
    return {"k": k, "ok": ok, "steps": steps, "fails": fails, "time": time.perf_counter() - t0,
            "msg": "" if ok else "did not reach the end"}


def _guesses(mode, edges, z0, start=None):
    """Floating-point guesses of the unknowns at the chunk starts (successive point solves from the
    guess z0 at the parameter value start, marching in small substeps)."""
    out = []
    z = [arb(v) for v in z0]
    prev = start
    h = 0.004 if mode == "p" else 0.02
    for e in edges:
        if prev is not None and e != prev:
            n = max(1, math.ceil(abs(e - prev) / h))
            for j in range(1, n + 1):
                pj = arb(prev + (e - prev) * j / n)
                Z, D = z_point(pj, z, mode)
                z = [arb(Z[i].mid()) for i in range(3)]
        Z, _ = z_point(arb(e), z, mode)
        z = [arb(Z[i].mid()) for i in range(3)]
        out.append([float(v) for v in z])
        prev = e
    return out


def main(quick=False, p_switch=0.1, workers=12, n_p=30, n_A=24, tag=""):
    import multiprocessing as mp
    name = "five_point_continuation" + ("_quick" if quick else "") + tag
    pre = read_prerequisite("four_point_continuation.txt")
    run = RunLog(name, ["kkt_arb.py", "four_point_continuation.py", "five_point_continuation.py", "certio.py"], 80,
                 extra={"workers": workers, "prerequisite_A3": prerequisite_meta(pre)})
    ok = False
    summary = {}
    try:
        T0 = time.perf_counter()
        ctx.prec = 80
        z0 = [arb(v) for v in Z_A3]
        Zs, _ = z_point(arb(0), z0, "p")
        run.say(f"p = 0: A = {Zs[0].str(20)}, a = {Zs[1].str(20)}, q = {Zs[2].str(15)} (the 4-point input at A3)")
        # the start: at p = 0 the system is the 4-point system with g(0) = 0, i.e. at A3; its root is unique in the
        # point Krawczyk box Zs, so it is the certified (A3, a(A3), q(A3)) if these lie in Zs
        if pre is not None or not quick:
            c = check_prerequisite(pre, "four_point_continuation", ("A3", "a_A3", "q_A3"))
            require(Zs[0].contains(c["A3"]) and Zs[1].contains(c["a_A3"]) and Zs[2].contains(c["q_A3"]),
                    "the start at p = 0 is the certified A3")
            run.say("  contains the certified A3, a(A3), q(A3)")

        # A4: unique root of H = g''(0) along the branch in A, with H < 0 before and > 0 after
        Astar, zs = A4_candidate(arb(A4_GUESS), [arb(v) for v in Z4_GUESS])
        _, _, Z4 = H_point(Astar, zs)
        run.say(f"A4 candidate: A* = {Astar.str(18)}, a = {Z4[0].str(15)}, q = {Z4[1].str(12)}, p = {Z4[2].str(12)}")
        rw = KX = None
        for r in (2e-4, 1e-4, 5e-5, 5e-4, 1e-3):
            try:
                proved, KXr, dHX, bbX = A4_krawczyk(Astar, r, zs)
            except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                run.say(f"  Krawczyk on H, r = {r:.0e}: error {e}")
                continue
            run.say(f"  Krawczyk on H, r = {r:.0e}: {proved}, H'(X) in [{float(dHX.lower()):.4f}, {float(dHX.upper()):.4f}]")
            if proved:
                rw, KX, Xbox = r, KXr, bbX["K"]
                break
        require(rw is not None, "A4 Krawczyk test failed for all radii")
        X = arb(Astar, rw)
        Hl, _, Zl = H_point(arb(X.lower()), zs)
        Hr, _, Zr = H_point(arb(X.upper()), zs)
        require(all(Xbox[k].contains(Zl[k]) and Xbox[k].contains(Zr[k]) for k in range(3)),
                "the end-point solutions of the sign checks are on the branch of the Krawczyk box")
        require(Hl < 0 and Hr > 0, "H signs at the ends of the Krawczyk ball")
        run.say(f"  H(A* - r) = {Hl.str(5)} < 0, H(A* + r) = {Hr.str(5)} > 0: A4 is the unique root of H in X")

        if not quick:
            ctx.prec = 128
            Astar128, zs128 = A4_candidate(Astar, zs)
            proved = False
            for k in (95, 90, 80):
                proved, KX128, _, bb = A4_krawczyk(Astar128, arb(2) ** -k, zs128)
                if proved:
                    break
            require(proved, "128-bit Krawczyk test for A4")
            bb = branch_box(arb(KX128.lower()), arb(KX128.upper()), zs128, "A", 3.0)
            vK, mK = bb["vK"], bb["mK"]
            g4 = mK.d4g(arb(0), O0(vK[0], vK[1]))
            require(g4 < 0, "fourth derivative of g at 0 is < 0 at A4")
            run.say(f"A4 in {KX128.str(30, radius=True)}")
            run.say(f"a(A4) in {vK[1].str(25, radius=True)}")
            run.say(f"q(A4) in {vK[2].str(25, radius=True)}")
            run.say(f"p(A4) in {vK[3].str(25, radius=True)}")
            run.say(f"g4(0) at A4 in {g4.str(8, radius=True)} < 0")
            summary.update(A4=KX128.str(30, radius=True), a_A4=vK[1].str(25, radius=True),
                           q_A4=vK[2].str(25, radius=True), p_A4=vK[3].str(25, radius=True))
            require(KX128.lower() > X.lower() and KX128.upper() < X.upper(), "128-bit enclosure inside X")
            Z128, _ = z_point(arb(KX128.mid()), zs128, "A")
            require(all(Xbox[k].contains(Z128[k]) for k in range(3)), "128-bit branch inside the 80-bit Krawczyk box")
            ctx.prec = 80

        # phase 1 covers p in [0, p_sw], hence A in [A3, A(p_sw)]; phase 2 starts at A_start <= A(p_sw)
        p_sw = 0.002 if quick else p_switch
        Zsw, _ = z_point(arb(p_sw), _guesses("p", [p_sw], Z_A3, start=0.0)[0], "p")
        A_start = _f_down(Zsw[0].lower())
        A_cond = _f_up(X.lower())                 # conditional steps start at or above X.lower()
        A_end = _f_up(KX.upper()) if quick else _f_up(KX128.upper())   # just above A4
        if quick:
            n_p, n_A = 2, 2
            A_cond = A_start + 0.002
        run.say(f"phase 1: p in [0, {p_sw}] in {n_p} chunks; phase 2: A in [{A_start!r}, {A_cond!r}] in {n_A} chunks"
                + ("" if quick else f", conditional [{A_cond!r}, {A_end!r}]"))

        p_edges = [p_sw * j / n_p for j in range(n_p + 1)]
        p_edges[-1] = p_sw
        # phase 2: equal-cost chunks for the cost density per unit A measured in the first full run
        dens = (lambda A: math.exp(-2.8 * (A - 4.31)) * (1 + 5 * max(0.0, A - 4.75)))
        grid = [A_start + (A_cond - A_start) * j / 2000 for j in range(2001)]
        cum = [0.0]
        for j in range(2000):
            cum.append(cum[-1] + dens((grid[j] + grid[j + 1]) / 2))
        A_edges = [A_start]
        for c in range(1, n_A):
            target = cum[-1] * c / n_A
            j = next(i for i in range(len(cum)) if cum[i] >= target)
            A_edges.append(grid[j])
        A_edges.append(A_cond)

        gp = _guesses("p", p_edges[:-1], Z_A3)
        z_sw = [float(Zsw[1].mid()), float(Zsw[2].mid()), p_sw]
        gA = _guesses("A", A_edges[:-1] + ([] if quick else [A_cond]), z_sw)
        tasks = []
        for j in range(n_p):
            tasks.append((len(tasks), "p", p_edges[j], p_edges[j + 1], gp[j], None, f"{name}_chunk{len(tasks):03d}.partial.log"))
        for j in range(n_A):
            tasks.append((len(tasks), "A", A_edges[j], A_edges[j + 1], gA[j], None, f"{name}_chunk{len(tasks):03d}.partial.log"))
        if not quick:
            tasks.append((len(tasks), "A", A_cond, A_end, gA[n_A], A_end,
                          f"{name}_chunk{len(tasks):03d}.partial.log"))
        here = os.path.dirname(os.path.abspath(__file__))
        tasks = [t[:-1] + (os.path.join(here, t[-1]),) for t in tasks]
        run.say(f"{len(tasks)} chunks on {workers} workers")

        summary.update(p_switch=p_sw, A_start=A_start, A_cond=A_cond, A_end=A_end, X=X.str(30, radius=True),
                       Xbox=[exact_interval(x) for x in Xbox])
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
        nlink = identity_checks(run.steps, None if quick else Xbox, Z0=Zs)
        run.say(f"branch identity: {nlink} shared end points checked (end-point root inside both boxes)"
                + ("" if quick else ", and the link of the conditional steps to the A4 Krawczyk box"))
        # consecutive chunks of each phase share their end points (exact doubles)
        for j in range(len(tasks) - 1):
            if tasks[j][1] == tasks[j + 1][1]:
                require(tasks[j][3] == tasks[j + 1][2], f"gap between chunks {j} and {j + 1}")
        require(tasks[0][2] == 0.0 and tasks[n_p - 1][3] == p_sw, "phase 1 does not cover [0, p_sw]")
        require(arb(A_start) <= Zsw[0].lower(), "phase 2 starts above A(p_sw)")
        run.say(f"\ncertified: the 5-point input satisfies KKT for every p in [0, {p_sw}] (A from A3 to A({p_sw})) "
                f"and every A in [{A_start!r}, {A_end if not quick else A_cond!r}]"
                + ("" if quick else " (conditional, i.e. only up to A4, beyond " + repr(A_cond) + ")")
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


# starting guesses for A4 (from explore(): H changes sign at p ~ 0.1602)
A4_GUESS = "5.058075233027394"
Z4_GUESS = ("2.307990195522148", "0.3428866689594037", "0.16019661113025729714")


if __name__ == "__main__":
    if "--explore" in sys.argv:
        explore()
    else:
        exit_status(main(quick="--quick" in sys.argv))
