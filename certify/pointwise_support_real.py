"""Pointwise support certificates for the AC-AWGN channel: at a fixed amplitude A, the capacity-achieving input has
exactly n mass points, enclosed in a box. Generic in the number of points; the tests are
those of seven_point_continuation.py on a zero-width parameter ball (an exact A), so the mean-value forms along the
branch drop out and every enclosure is evaluated directly on the solution box.

Input at A (exact): support {-A, -x_m, ..., -x_1, [0], x_1, ..., x_m, A} with 0 < x_1 < ... < x_m < A, masses w/2
at +-A, q_k/2 at +-x_k and p0 at the origin (if it is a support point, z0 = 1), w = 1 - sum_k q_k - p0. Unknowns
z = (x_1, ..., x_m, q_1, ..., q_m [, p0]), 2m + z0 of them, and as many equations
    E_{2k-1} = i(x_k) - i(A),   E_{2k} = g'(x_k)   (k = 1..m),   [E_{2m+1} = i(0) - i(A)]
(g'(0) = 0 by symmetry; C = i(A), so g(A) = 0). The positions in the input of the capacity bounds
(capacity_gap_real_steps.json: A, xs, ms, m0) are the starting guesses; the records of that file use the same
parameterization (ms = pair masses q_k, m0 = p0).

One record proves, at its A:
  1. a unique solution z* of the equations in a box K inside the admissible region (ordered positions in (0, A),
     positive masses; point Krawczyk test, on a box chosen from the residual, see krawczyk());
  2. for the input P* of z*: g < 0 on [0, A] except at 0 (if z0), x_1, ..., x_m and A, by
     - near 0, if z0: g(0) = g'(0) = 0 and g'' < 0 on [0, delta0], so g < 0 on (0, delta0];
     - local concavity: g'' < 0 on an x-interval around each x_k, where g(x_k) = g'(x_k) = 0
       (here and near 0, g'' on adjacent pieces by the third-order Taylor form of d2g_piece(), adaptive width);
     - near A: g'(A) > 0 and |g''| <= M2, so g < 0 on [A - deltaA, A);
     - in between: branch-and-bound in sigma = x/A, g(x) <= g(x_c) + A|g'(x_c)| rho + A^2 M2 rho^2/2, or else the
       fourth-order Taylor bound of g_box_upper() on the box.
     At large A, g is very flat away from A (g''(x_1) = -2.3e-8 at A = 18, g ~ -1e-9 on the first bridges), and the
     first-order forms of the range drivers fail there (first test, 2026-12-09).
     Every enclosure is computed with the parameters of the whole box K (GaussMix with ball parameters), so it
     holds for z*.
By symmetry, g < 0 on [-A, A] off the support of P*, so P* satisfies the KKT conditions (g <= 0, with equality on
the support), hence it achieves capacity; the capacity-achieving input is unique, so P* is it, with exactly
2m + 2 + z0 mass points (positive masses, distinct points on K).

Not a range: a record says nothing about the amplitudes between the records, nor about the transitions.

Run (after review): nice -n 19 .venv/bin/python certify/pointwise_support_real.py [--only I,J,...] [--workers N]
                    [--prec 80,128] [--plan] [--tag T]   (--help)
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import arb, ctx  # noqa: E402
from kkt_arb import GaussMix, M2_bound, is_usable  # noqa: E402
from certio import RunLog, CertError, require, exact_interval, _sha  # noqa: E402
from four_point_continuation import hull, StepFail  # noqa: E402
from five_point_continuation import mid, mv, mm, inv  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RECORDS = "capacity_gap_real_steps.json"
TOL_BALL = 2.0 ** -30                  # integration tolerance of the Jacobian (any enclosure is valid)
RAD_BITS = (34, 30, 26)                # fixed Krawczyk radii 2^-(prec - k), tried after the residual box
NEWTON_MAX = 12
RES_FACTOR = 4                         # first Krawczyk radius over max|Y E(z)| (review of 6e02667, D1)
N_INFL = 4                             # epsilon-inflation retries of the residual box
INFL_FACTOR = 1.5                      # inflated radius over the distance of K from the center


# --- layout of a symmetric support ----------------------------------------------------------------------------------
class Layout:
    """Support {-A, -x_m, ..., -x_1, [0], x_1, ..., x_m, A} in increasing order; position variables
    P = (A, x_1, ..., x_m) (0-based below: P[0] = A, P[k + 1] = x_k). coef[j] gives support point j as a combination
    of P with coefficients in {-1, 0, 1}."""

    def __init__(self, m, z0):
        self.m, self.z0 = int(m), bool(z0)
        self.n = 2 * self.m + 2 + int(self.z0)
        self.nz = 2 * self.m + int(self.z0)
        unit = self.unit
        coef = [[-c for c in unit(0)]]
        coef += [[-c for c in unit(k + 1)] for k in reversed(range(self.m))]
        if self.z0:
            coef.append(self.zero())
        coef += [unit(k + 1) for k in range(self.m)]
        coef.append(unit(0))
        self.coef = coef
        self.i_neg = [self.m - k for k in range(self.m)]                       # index of -x_k
        self.i_pos = [self.m + 1 + int(self.z0) + k for k in range(self.m)]   # index of +x_k
        self.i_0 = self.m + 1 if self.z0 else None

    def unit(self, i):
        return [1 if j == i else 0 for j in range(self.m + 1)]

    def zero(self):
        return [0] * (self.m + 1)

    def split(self, z):
        m = self.m
        return list(z[:m]), list(z[m:2 * m]), (z[2 * m] if self.z0 else arb(0))

    def masses(self, z):
        _, qs, p0 = self.split(z)
        w = 1 - sum(qs, arb(0)) - p0
        h = arb(1) / 2
        ps = [w * h] + [qs[k] * h for k in reversed(range(self.m))]
        if self.z0:
            ps.append(p0)
        ps += [qs[k] * h for k in range(self.m)] + [w * h]
        return ps, w

    def positions(self, A, z):
        return [arb(A)] + [arb(x) for x in z[:self.m]]

    def support(self, P):
        return [sum((c * P[i] for i, c in enumerate(cj) if c), arb(0)) for cj in self.coef]

    def offsets(self, P, c, U=None):
        """Offsets x - x_j for x = c.P + U, each position variable used once per entry (no dependency between the
        evaluation point and the support point it coincides with: the offset of x_k to itself is U exactly)."""
        out = []
        for cj in self.coef:
            v = arb(0) if U is None else arb(U)
            for i in range(self.m + 1):
                d = c[i] - cj[i]
                if d:
                    v = v + d * P[i]
            out.append(v)
        return out

    def point(self, P, c, U=None):
        v = sum((ci * P[i] for i, ci in enumerate(c) if ci), arb(0))
        return v if U is None else v + U

    def dir_pos(self, k):
        """(ds, dp) for d/dx_k: +x_k moves by +1, -x_k by -1."""
        ds = [arb(0)] * self.n
        ds[self.i_pos[k]], ds[self.i_neg[k]] = arb(1), arb(-1)
        return ds, [arb(0)] * self.n

    def dir_mass(self, k):
        """(ds, dp) for d/dq_k (k < m) or d/dp0 (k = m): the outer masses w/2 absorb the change."""
        h = arb(1) / 2
        dp = [arb(0)] * self.n
        dp[0], dp[-1] = -h, -h
        if k < self.m:
            dp[self.i_pos[k]], dp[self.i_neg[k]] = h, h
        else:
            dp[self.i_0] = arb(1)
        return [arb(0)] * self.n, dp

    def directions(self):
        return [self.dir_pos(k) for k in range(self.m)] + [self.dir_mass(k) for k in range(self.m)] \
            + ([self.dir_mass(self.m)] if self.z0 else [])

    def admissible(self, A, z):
        """0 < x_1 < ... < x_m < A, q_k > 0, p0 > 0 (if z0) and w > 0, for every point of the box z."""
        xs, qs, p0 = self.split(z)
        prev = arb(0)
        for x in xs:
            if not x > prev:
                return False
            prev = x
        if not prev < arb(A):
            return False
        if not all(q > 0 for q in qs):
            return False
        if self.z0 and not p0 > 0:
            return False
        _, w = self.masses(z)
        return bool(w > 0)


def mix(lay, A, z, tol=None):
    if tol is None:
        tol = 2.0 ** -(ctx.prec - 20)
    P = lay.positions(A, z)
    ps, _ = lay.masses([arb(v) for v in z])
    return GaussMix(lay.support(P), ps, arb(A), rel_tol=tol)


# --- equations and Jacobian -------------------------------------------------------------------------------------------
def E_vec(lay, m, P):
    oA = lay.offsets(P, lay.unit(0))
    iA = m.i(P[0], oA)
    E = []
    for k in range(lay.m):
        c = lay.unit(k + 1)
        o = lay.offsets(P, c)
        E += [m.i(P[k + 1], o) - iA, m.dg(P[k + 1], o)]
    if lay.z0:
        E.append(m.i(arb(0), lay.offsets(P, lay.zero())) - iA)
    return E


def J_mat(lay, m, P):
    """Derivative of E in z at fixed A: the parametric derivative at fixed evaluation points (di_dir, dg_dir), plus
    the motion of the evaluation point x_k in its own column (g'(x_k) in the row of i(x_k), g''(x_k) in the row of
    g'(x_k))."""
    oA = lay.offsets(P, lay.unit(0))
    ok = [lay.offsets(P, lay.unit(k + 1)) for k in range(lay.m)]
    o0 = lay.offsets(P, lay.zero()) if lay.z0 else None
    g1 = [m.dg(P[k + 1], ok[k]) for k in range(lay.m)]
    g2 = [m.d2g(P[k + 1], ok[k]) for k in range(lay.m)]
    cols = []
    for j, (ds, dp) in enumerate(lay.directions()):
        dIA = m.di_dir(P[0], ds, dp, oA)
        col = []
        for k in range(lay.m):
            ci = m.di_dir(P[k + 1], ds, dp, ok[k]) - dIA
            cg = m.dg_dir(P[k + 1], ds, dp, ok[k])
            if j == k:                                   # column of x_k: its evaluation point moves
                ci, cg = ci + g1[k], cg + g2[k]
            col += [ci, cg]
        if lay.z0:
            col.append(m.di_dir(arb(0), ds, dp, o0) - dIA)
        cols.append(col)
    n = lay.nz
    return [[cols[j][i] for j in range(n)] for i in range(n)]


# --- point Krawczyk ---------------------------------------------------------------------------------------------------
def solve(lay, A, zguess):
    """Newton (midpoints), then the Krawczyk test at the exact A: returns K with a unique zero of E in K, K inside
    the admissible region, the number of Newton iterations and the failed box trials before the one that passed.
    StepFail if any test fails."""
    A = arb(A)
    require(A.rad().is_zero() and A > 0, "A exact and positive")
    n = lay.nz
    if n == 0:
        return [], 0, []
    z = [arb(arb(x).mid()) for x in zguess]
    r0 = arb(2) ** (-ctx.prec + RAD_BITS[0])
    Y, prev = None, math.inf
    for it in range(1, NEWTON_MAX + 1):
        if not lay.admissible(A, z):
            raise StepFail(f"Newton iterate {it} outside the admissible region")
        P = lay.positions(A, z)
        E = E_vec(lay, mix(lay, A, z), P)
        try:
            Y = [[arb(v.mid()) for v in row] for row in inv(mid(J_mat(lay, mix(lay, A, z, TOL_BALL), P)))]
        except ZeroDivisionError:
            raise StepFail("singular midpoint Jacobian in Newton")
        st = mv(Y, E)
        z = [arb((z[k] - st[k]).mid()) for k in range(n)]
        smax = max(abs(float(s_.mid())) for s_ in st)
        # converged, or stalled at the floor of the residual enclosure (the Krawczyk test decides in both cases)
        if smax < float(r0) / 256 or (it >= 3 and smax > prev / 2 and smax < 2.0 ** (-ctx.prec / 2)):
            break
        prev = smax
    else:
        raise StepFail(f"Newton did not converge in {NEWTON_MAX} iterations")
    if not lay.admissible(A, z):
        raise StepFail("Newton solution outside the admissible region")
    P = lay.positions(A, z)
    YE = mv(Y, E_vec(lay, mix(lay, A, z), P))          # Y: any point matrix (last Newton Jacobian)
    K, why = krawczyk(lay, A, z, Y, YE)
    if K is None:
        raise StepFail(f"point Krawczyk failed at A = {A.str(20)}: {'; '.join(why)}")
    return K, it, why


def krawczyk(lay, A, z, Y, YE):
    """Search for a box Zb (centered at the point z, admissible) with K(Zb) strictly inside Zb. The choice of the box
    plays no part in the proof: every trial is the full strict test on a box on which J is enclosed. Trials:
      1. a radius from the residual, r = RES_FACTOR max|Y E(z)| (enough when the contraction rho = |I - Y J| < 3/4,
         since K - z is about |YE| + rho r), at least 2^-(prec - 34); then up to N_INFL epsilon-inflations, the new
         radii INFL_FACTOR times the distance of K from z per component (Rump; J recomputed on every new box);
      2. the fixed radii 2^-(prec - RAD_BITS), largest first.
    A trial box outside the admissible region is skipped (never enclosed), not fatal (review of 6e02667, D2).
    Returns (K, reasons): K is None if every trial failed, with one reason per trial."""
    n = lay.nz
    tiny = arb(2) ** (-ctx.prec + RAD_BITS[0])
    why = []

    def trial(rads, tag):
        Zb = [arb(z[k], rads[k]) for k in range(n)]
        if not lay.admissible(A, Zb):              # the enclosures of J hold on admissible boxes only
            why.append(f"{tag}: box not admissible")
            return None, None
        JB = J_mat(lay, mix(lay, A, Zb, TOL_BALL), lay.positions(A, Zb))
        YJ = mm(Y, JB)
        corr = mv([[(1 if i == j else 0) - YJ[i][j] for j in range(n)] for i in range(n)],
                  [Zb[k] - z[k] for k in range(n)])
        K = [z[k] - YE[k] + corr[k] for k in range(n)]
        if all(K[k].is_finite() and K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper() for k in range(n)):
            return K, True
        why.append(f"{tag}: K not inside the box")
        return K, False

    b = max(arb(abs(v).upper()) for v in YE)
    r = arb((RES_FACTOR * b).upper())
    rads = [r if r > tiny else tiny] * n
    for it in range(N_INFL + 1):
        K, ok = trial(rads, f"residual box {it}")
        if ok:
            return K, why
        if K is None or not all(x.is_finite() for x in K):
            break
        rads = [arb((max(arb(K[k].upper()) - z[k], z[k] - arb(K[k].lower())) * INFL_FACTOR + tiny).upper())
                for k in range(n)]
    for bits in RAD_BITS:
        r = arb(2) ** (-ctx.prec + bits)
        K, ok = trial([r] * n, f"radius 2^-(prec - {bits})")
        if ok:
            return K, why
    return None, why


# --- sign of g --------------------------------------------------------------------------------------------------------
def scan_neg(fn, x0, x1, wmax, wmin, cap=400):
    """Extend from x0 towards x1 (either direction) in adjacent pieces while fn(piece) < 0 is proved, with an
    adaptive piece width: it starts at wmax, halves after a failing piece (down to wmin, then the scan stops) and
    doubles (up to wmax) after a passing piece whose radius is below a fifth of its |midpoint|. Returns the farthest
    point x reached (x0 if no piece passes) and the number of evaluations, failed trials included. Soundness:
    [x0, x] is the union of adjacent pieces with float end points, each with fn(piece) < 0 proved; the width rule
    only decides which pieces are tried. Same as scan_neg of quadrature_three_component.py (reviewed), copied so
    that the scalar driver does not import the quadrature modules (review of 93a3ef6, F2)."""
    x = x0
    direction = 1 if x1 > x0 else -1
    w = wmax
    n = 0
    while n < cap:
        nx = x + direction * w
        if (direction > 0 and nx > x1) or (direction < 0 and nx < x1):
            nx = x1
        if nx == x:
            break
        v = fn(hull(arb(min(x, nx)), arb(max(x, nx))))
        n += 1
        if v < 0:
            x = nx
            if is_usable(v) and float(v.rad()) < 0.2 * abs(float(v.mid())):
                w = min(2 * w, wmax)
        elif w / 2 >= wmin:
            w /= 2
        else:
            break
    return x, n


def d2g_piece(mK, lay, P, c, xk, U):
    """Enclosure of g'' on x = xk + U, xk = c.P a position (or 0 with c = lay.zero()) and U an interval of offsets
    u: third-order Taylor form about the center uc of U, with d = U - uc,
        g''(xk + u) in g''(xk + uc) + g'''(xk + uc) d + g''''(xk + uc) d^2/2 + g^(5)(xk + U) d^3/6,
    every term with the parameters of the box K. The first-order form g''(xk + uc) + g'''(xk + U) d of the range
    drivers wraps by about 2 |U|^2 (cancellation in the mixture sum, at any precision) and cannot resolve
    g''(x_1) = -2.3e-8 at A = 18 with pieces of 0.01; this form leaves 2.7e-9 there."""
    U = arb(U)
    uc = arb(U.mid())
    d = U - uc
    H = arb(d.abs_upper())
    d2 = hull(arb(0), H * H)                      # d^2 in [0, H^2] (d * d would give [-H^2, H^2])
    xc, oc = xk + uc, lay.offsets(P, c, uc)
    return (mK.d2g(xc, oc) + mK.d3g(xc, oc) * d + mK.d4g(xc, oc) * d2 / 2
            + mK.d5g(xk + U, lay.offsets(P, c, U)) * d * d2 / 6)


def g_box_upper(mK, lay, P, xb, ob, G, dgx, XB, h):
    """Enclosure of g on the x-box XB of center xb and half-width at most h (G = g(xb), dgx = g'(xb), ob the offsets
    at xb): fourth-order Taylor form in t = x - xb, t in [-h, h],
        g(x) in G + g'(xb) t + g''(xb) t^2/2 + g'''(xb) t^3/6 + g''''(XB) t^4/24,
    with t^2 and t^4 in [0, h^2] and [0, h^4], built from the magnitude h (review of 93a3ef6, F1: T * T of the
    symmetric T is [-h^2, h^2], which turns a negative g''(xb) into a positive penalty; with [0, h^2] it adds none,
    although the correlation with the linear term is still lost). Replaces the bound with the local sup
    of g'' of the range drivers, which at A = 18 needs boxes of half-width 1e-4 to 3e-4 on the first bridges (g of
    -3e-10 to -4e-9): this one passes with 3e-3 to 1e-2 (design measurements, 2026-12-10)."""
    T = arb(0, arb(h).upper())
    H = arb(T.abs_upper())
    H2 = H * H
    T2, T4 = hull(arb(0), H2), hull(arb(0), H2 * H2)      # t^2, t^4 from the magnitude (T * T is [-h^2, h^2])
    T3 = T * T2
    return (G + dgx * T + mK.d2g(xb, ob) * T2 / 2 + mK.d3g(xb, ob) * T3 / 6
            + mK.d4g(XB, lay.offsets(P, lay.zero(), XB)) * T4 / 24)


def bnb(lay, segs, mK, P, A, C0, M2, max_boxes=20000):
    """g < 0 on the sigma-segments (x = sigma A), with the parameters of the box K."""
    zero = lay.zero()
    curv = A * A * M2
    stack = list(segs)
    boxes = 0
    while stack:
        lo, hi = stack.pop()
        sm = arb(((lo + hi) / 2).mid())
        rho = arb(max(((hi - lo) / 2).upper(), (sm - lo).upper(), (hi - sm).upper()))
        xb = sm * A
        ob = lay.offsets(P, zero, xb)
        G = mK.i(xb, ob) - C0
        dgx = mK.dg(xb, ob)
        U = G + abs(A * dgx) * rho + curv * rho * rho / 2
        boxes += 1
        if U < 0:
            continue
        if G < 0:
            XB = hull(lo, hi) * A
            if g_box_upper(mK, lay, P, xb, ob, G, dgx, XB, A * rho) < 0:
                continue
        if boxes > max_boxes or not (G < 0):
            raise StepFail(f"B&B failed at sigma in [{float(lo):.6f}, {float(hi):.6f}], G = {G.str(5)}, boxes {boxes}")
        stack += [(lo, arb(sm)), (arb(sm), hi)]
    return boxes


def certify_point(lay, A, zguess, wp=0.02, reach=0.35):
    """Certify the support at the exact amplitude A (tests 1 and 2 of the module docstring); returns the record."""
    t0 = time.perf_counter()
    A = arb(A)
    K, nit, kfails = solve(lay, A, zguess)
    info = {"A": float(A), "A_exact": exact_interval(A), "n": lay.n, "m": lay.m, "z0": int(lay.z0), "prec": ctx.prec,
            "newton_it": nit, "krawczyk_failed_trials": kfails, "K_iv": [exact_interval(x) for x in K], "K_box": [x.str(30, radius=True) for x in K],
            "z_mid": [float(x.mid()) for x in K]}
    mK = mix(lay, A, K)
    P = lay.positions(A, K)
    zero = lay.zero()
    oA = lay.offsets(P, lay.unit(0))
    C0 = mK.i(A, oA)

    # near A
    dgA = mK.dg(A, oA)
    if not dgA > 0:
        raise StepFail(f"g'(A) not > 0: {dgA.str(5)}")
    M2 = M2_bound(A)
    deltaA = arb(dgA.lower()) / M2 * arb("0.9")
    info["dgA_lo"] = float(dgA.lower())

    # near 0 (mass at the origin): g(0) = 0 (equation E_{2m+1}), g'(0) = 0 (symmetry), g'' < 0 on [0, delta0]
    scan_evals = 0
    delta0 = None
    if lay.z0:
        right = float(P[1].mid()) if lay.m else float(A)
        d0, n0 = scan_neg(lambda U: d2g_piece(mK, lay, P, zero, arb(0), U), 0.0, min(reach, 0.45 * right),
                          wp / 2, wp / 32)
        scan_evals += n0
        if not d0 > 0:
            raise StepFail("no concavity near 0")
        delta0 = arb(d0)
        info["delta0"] = float(delta0)

    # around each x_k: local concavity in u = x - x_k
    conc = []
    for k in range(lay.m):
        c, xk = lay.unit(k + 1), P[k + 1]
        left = float(P[k].mid()) if k else 0.0         # previous point (the origin for x_1)
        right = float(P[k + 2].mid()) if k + 1 < lay.m else float(A)
        xm = float(xk.mid())

        def piece(U, c=c, xk=xk):
            return d2g_piece(mK, lay, P, c, xk, U)
        uR, nR = scan_neg(piece, 0.0, min(reach, 0.45 * (right - xm)), wp / 2, wp / 32)
        uL, nL = scan_neg(piece, 0.0, -min(reach, 0.45 * (xm - left)), wp / 2, wp / 32)
        scan_evals += nR + nL
        if not (uR > 0 and uL < 0):
            raise StepFail(f"no local concavity around x_{k + 1} (uL {uL:.3g}, uR {uR:.3g})")
        conc.append((uL, uR))
    info["concavity"] = conc
    info["scan_evals"] = scan_evals

    # branch-and-bound between the regions, in sigma = x/A; a segment that is empty is covered by its neighbors
    segs, skipped = [], 0
    s_lo = arb(0) if delta0 is None else arb((delta0 / A).lower())
    for k in range(lay.m):
        uL, uR = conc[k]
        s_hi = arb(((P[k + 1] + arb(uL)) / A).upper())
        if s_lo < s_hi:
            segs.append((s_lo, s_hi))
        else:
            skipped += 1
        s_lo = arb(((P[k + 1] + arb(uR)) / A).lower())
    s_hi = arb((1 - deltaA / A).upper())
    if s_lo < s_hi:
        segs.append((s_lo, s_hi))
    else:
        skipped += 1
    boxes = bnb(lay, segs, mK, P, A, C0, M2)
    info.update(deltaA=float(deltaA), segments=[[float(a), float(b)] for a, b in segs], skipped=skipped, boxes=boxes,
                time=time.perf_counter() - t0)
    return info


# --- driver -----------------------------------------------------------------------------------------------------------
def load_records(path):
    """The inputs of the capacity bounds (proved records only): index, A0, A (a double), layout and guess."""
    d = json.load(open(path))
    out = []
    for s in d["steps"]:
        if s.get("status") != "proved":
            continue
        rec = s["rec"]
        xs, ms, m0 = rec["xs"], rec["ms"], rec["m0"]
        require(len(xs) == len(ms), f"record {s['index']}: as many points as masses")
        out.append({"index": s["index"], "A0": rec["A0"], "A": float(rec["A"]), "m": len(xs), "z0": m0 is not None,
                    "guess": [float(v) for v in xs] + [float(v) for v in ms] + ([float(m0)] if m0 is not None else [])})
    return out


def record_worker(task):
    """One record, in a separate process: the precisions in order, each from the guess of the record."""
    rec, precs = task
    lay = Layout(rec["m"], rec["z0"])
    guess = rec["guess"]
    tried = []
    for prec in precs:
        ctx.prec = prec
        try:
            info = certify_point(lay, arb(rec["A"]), [arb(g) for g in guess])
            info.update(index=rec["index"], A0=rec["A0"], status="proved", tried=tried)
            return info
        except (StepFail, ZeroDivisionError, RuntimeError, ValueError, CertError) as e:
            tried.append({"prec": prec, "error": f"{type(e).__name__}: {e}"})
    return {"index": rec["index"], "A0": rec["A0"], "A": rec["A"], "n": lay.n, "status": "failed", "tried": tried}


def main(only=None, workers=8, precs=(80, 128), tag="", plan_only=False):
    import multiprocessing as mp
    path = os.path.join(HERE, RECORDS)
    recs = load_records(path)
    if only is not None:
        sel = set(only)
        recs = [r for r in recs if r["index"] in sel]
        require(len(recs) == len(sel), f"unknown record indices in {sorted(sel)}")
    name = "pointwise_support_real" + ("_plan" if plan_only else "") + tag
    run = RunLog(name, ["kkt_arb.py", "four_point_continuation.py", "five_point_continuation.py",
                        "pointwise_support_real.py", "certio.py"], precs[0],
                 extra={"workers": workers, "precs": list(precs), "records": RECORDS, "records_sha256": _sha(path),
                        "only": None if only is None else sorted(only)})
    ok = False
    summary = {}
    try:
        T0 = time.perf_counter()
        run.say(f"{len(recs)} records from {RECORDS}, precisions {list(precs)}, {workers} workers")
        recs.sort(key=lambda r: -r["m"])                 # largest supports first (load balance)
        if plan_only:
            for r in sorted(recs, key=lambda r: r["index"]):
                run.say(f"  record {r['index']:3d} A0 {r['A0']:<6} A {r['A']!r}: {2 * r['m'] + 2 + int(r['z0'])} points "
                        f"({r['m']} pairs{', mass at 0' if r['z0'] else ''}), {2 * r['m'] + int(r['z0'])} unknowns")
            raise CertError("plan only (--plan): nothing was certified")
        results = {}
        with mp.get_context("spawn").Pool(workers) as pool:
            for res in pool.imap_unordered(record_worker, [(r, tuple(precs)) for r in recs]):
                results[res["index"]] = res
                run.add_steps([res])
                if res["status"] == "proved":
                    run.say(f"  record {res['index']:3d} A {res['A']!r}: {res['n']} points proved at {res['prec']} bits, "
                            f"boxes {res['boxes']}, {res['time']:.0f} s")
                else:
                    run.say(f"  record {res['index']:3d} A {res['A']!r}: FAILED {res['tried']}")
        run.steps.sort(key=lambda s_: s_["index"])
        failed = [i for i, r in sorted(results.items()) if r["status"] != "proved"]
        summary.update(records=len(results), proved=len(results) - len(failed), failed=failed)
        run.say(f"\n{len(results) - len(failed)} of {len(results)} records proved"
                + (f"; failed: {failed}" if failed else "") + f"; {time.perf_counter() - T0:.0f} s")
        require(not failed, "some records failed (the proved ones are valid on their own, see the step file)")
        ok = True
    except CertError as e:
        run.say(f"CERTIFICATION INCOMPLETE: {e}")
    except BaseException as e:
        run.abort(e)
        raise
    return run.finish(ok, summary)


def _cli(argv=None):
    import argparse

    def ints(x):
        v = [int(t) for t in x.split(",") if t.strip()]
        if not v or min(v) < 0:
            raise argparse.ArgumentTypeError("a comma-separated list of record indices")
        return v

    def precs(x):
        v = [int(t) for t in x.split(",") if t.strip()]
        if not v or min(v) < 64 or v != sorted(v):
            raise argparse.ArgumentTypeError("increasing precisions in bits, each >= 64")
        return v

    def pos(x):
        v = int(x)
        if v < 1:
            raise argparse.ArgumentTypeError("must be >= 1")
        return v

    ap = argparse.ArgumentParser(prog="pointwise_support_real.py", allow_abbrev=False,
                                 description="Pointwise support certificates of the AC-AWGN CAID.")
    ap.add_argument("--only", type=ints, default=None, help="record indices of the capacity bounds (default: all)")
    ap.add_argument("--workers", type=pos, default=8, help="worker processes (default 8)")
    ap.add_argument("--prec", type=precs, default=[80, 128], help="precisions tried in order (default 80,128)")
    ap.add_argument("--tag", default="", help="suffix of the output names")
    ap.add_argument("--plan", action="store_true", help="list the records and their layouts and stop")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = _cli()
    r = main(only=a.only, workers=a.workers, precs=tuple(a.prec), tag=a.tag, plan_only=a.plan)
    sys.exit(0 if (r is True or a.plan) else 1)
