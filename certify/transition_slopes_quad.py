"""Certified transversality at the ring transitions of the peak-limited quadrature AWGN channel, one transition at a
time (the certified transitions of Section VIII of Paper A).

Uses the structure of pointwise_support_quad.py (P2 below) and imports its helpers. In P2 the peak radius R is a fixed
exact number. Here R is an unknown, with one more equation: the transition condition E = 0.

Transition input at R (the branch BEFORE the transition):
  - a mass p0 at the origin (opening only);
  - rings 0 < r_1 < ... < r_n < R with masses m_k;
  - the outer ring R with mass w = 1 - p0 - sum m_k.
Unknowns Z = (r_1..r_n, m_1..m_n [, p0], R): 2n + z0 + 1 of them. Equations G = (F, E):
    F_k = i(r_k) - i(R),  F_{n+k} = i'(r_k)  (k = 1..n),  [F_{2n+1} = i(0) - i(R)  (opening: p0 > 0)],
    E = i(0) - i(R)                 (appearance: a mass appears at the origin, G0 of Paper A),
    E = i''(0) = g''(0)             (opening: the mass at the origin opens into a ring, H of Paper A).
Here i is the information density as a function of the radius (ring_mix_arb.RingMix) and g = i - i(R).
F = 0 is the stationarity of the branch at fixed R: the system of P2. The transition function E along this
branch is the one of Thm. normal, with the same conventions as normal_form_enclosures_quadrature*.py (G0' at
R2, R4, R6; H' at R3, R5).

One record proves, at its transition:
  A. a unique zero Z* of G in a box K (point Krawczyk test, finite-difference Jacobian with B2 bounds as in P2);
  B. the KKT conditions at Z*, so that the input of Z* achieves capacity at R* (Q1, Q2 of P2). The sign checks of
     P2 are used, with two changes:
       - near the origin,
           appearance: g*(0) = 0 (equation E), g*'(0) = 0 (radial symmetry) and g'' + delta_2 < 0 on [0, d0].
           This also proves the normal-form condition g''(0) < 0.
           opening: g*(0) = g*''(0) = 0 (equations F_{2n+1} and E), g*'(0) = g*'''(0) = 0 (radial symmetry),
           and g'''' + delta_4 < 0 on [0, d0]. Then g*(r) = int_0^r (r - s)^3/6 g*''''(s) ds < 0 on (0, d0].
           This also proves the normal-form condition g''''(0) < 0;
       - R* is a ball. With the Newton point (z, R) and the root Z* = (z*, R*):
           g*(x) - g(x) = [i*(x) - i(x)] - [i*(R*) - i(R)],
           |i*(R*) - i(R)| <= s + (|i'(R)| + s + M2 |R* - R|) |R* - R|,
           with s = sum_theta A1_theta |Z*_theta - Z_theta| (the lemma of P2, R a parameter, below).
           So delta_0 = 2 s + (|g'(R)| + s + M2 dist_R) dist_R. delta_1 = s, delta_2 = sqrt(2) s and
           delta_4 = sqrt(24) s are as in P2 (the lemma's sqrt(a!)), since there x is fixed.
           Near R: g*'(x) >= g'(R) - delta_1 - M2 |x - R| > 0 for |x - R| < dR, with dR = 0.9 (g'(R) - delta_1)/M2.
           If dist_R < dR, then [R_lo, R*] lies in that region, g* increases there and g*(R*) = 0, so g* < 0 on
           [R_lo, R*). The bridges stop at R_lo as in P2;
  C. the slope E' > 0. On K the Jacobian of G is enclosed by J^fd +- B2 (sum_l |K_l - Z_l| + h). B2 is taken on the
     transfer box hull(Z, K) + [0, h], which contains K, Z, the finite-difference segments and the segments from
     them to K. With the blocks F_z, F_R, E_z, E_R of that enclosure, along the branch F(z; R) = 0:
         E' = E_R + E_z x,   F_z x = -F_R,
     x enclosed by a verified linear solve. With a point preconditioner Y ~ F_z^{-1}, a point x~,
     beta = ||I - Y F_z||_inf < 1 and the residual r = -F_R - F_z x~, every solution is in x~ +- ||Y r||_inf/(1 - beta).
     This also proves F_z nonsingular on K: the branch through Z* is analytic (Thm. nondeg), and E' is its slope.

The lemma of P2 with R as a parameter. R is the radius of the outer ring, so its envelopes are those of a ring
radius, with the outer mass w:
    |d_R Lambda| = w |E_R'|/S <= R + rho,    |S_RR|/S <= R^2 + 1 + 2 R rho + 3 rho^2/2,
    |S_{R m_j}|/S = |S_{R p0}|/S = |E_R'|/S <= (R + rho)/w   (w = 1 - p0 - sum m_k),   S_{R r_j} = 0.
Second derivatives in Z of the rows (maximum over the entries; the evaluation points r_k and R move with Z):
    i(r_k) - i(R):   2 (M2 + 2 A1 + A2)          (both terms: i'' + 2 d_theta i' + d_theta^2 i),
    i'(r_k):         R^2 + 2 sqrt(2) A1 + A2    (|i'''| <= R^2, as P2),
    i(0) - i(R):     A2 + (M2 + 2 A1 + A2),
    i''(0):          sqrt(2) A2.
Here M2 = max(1, R_hi^2 - 1) bounds |i''|.

Input: docs/tables/quadrature_rings_matlab_transitions.txt (floating point, 10 digits; table sha256 in the log).
Regression: at R2..R6 the slopes must overlap the certified G0' and H' of normal_form_enclosures_quadrature.txt,
_R5.txt and _R6.txt (final records, exactly the expected transitions; parsed at REG_PREC bits). A disagreement is
not retried: the run is aborted (RegressionError), with both enclosures in the step file.

Run: nice -n 19 .venv/bin/python certify/transition_slopes_quad.py [--only R7,R8,...]
                    [--workers N] [--prec 128,192] [--tag T] [--plan]
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import arb, ctx  # noqa: E402
from certio import RunLog, CertError, require, exact_interval, _sha, read_prerequisite  # noqa: E402
from capacity_gap import pack, unpack, exact_key, poly_upper, NPIECES  # noqa: E402
from quadrature_two_point import hull, StepFail, M2_bound  # noqa: E402
from pointwise_support_quad import (Layout, E_assemble, envelopes, rms, mid, mv, mm, inv, quantize, kernels,  # noqa: E402
                                    fd_step, jac_box, _fmt_steps, remainder_M, concavity, _dyadic_down,
                                    transfer_box, max_dist, bridge_cells, DEGREE, REACH, WMIN, RES_FACTOR, N_INFL,
                                    INFL_FACTOR, RAD_BITS, NEWTON_STALL)

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, "..", "docs", "tables", "quadrature_rings_matlab_transitions.txt")
SOURCES = ["transition_slopes_quad.py", "pointwise_support_quad.py", "ring_mix_arb.py", "capacity_gap.py",
           "kkt_arb.py", "quadrature_two_point.py", "quadrature_two_ring.py", "five_point_continuation.py",
           "four_point_continuation.py", "certio.py"]
# the certified slopes of the normal-form certificates: file -> (producer, {transition: (type, key)})
REGRESSION = {
    "normal_form_enclosures_quadrature.txt": ("normal_form_enclosures_quadrature",
                                              {"R2": ("appearance", "G0'"), "R3": ("opening", "H'"),
                                               "R4": ("appearance", "G0'")}),
    "normal_form_enclosures_quadrature_R5.txt": ("normal_form_enclosures_quadrature_R5", {"R5": ("opening", "H'")}),
    "normal_form_enclosures_quadrature_R6.txt": ("normal_form_enclosures_quadrature_R6", {"R6": ("appearance", "G0'")}),
}
REG_PREC = 512                          # precision at which the reference strings are parsed and compared (F3)
TAG_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


class RegressionError(Exception):
    """A computed slope disagrees with a certified one: never retried, the run is aborted (review F2)."""
NEWTON_H_DIV = 3                        # Newton Jacobian: finite differences with h = 2^-(prec / 3)
NEWTON_MAX = 60                         # chord Newton iterations (P2 has 40)
REFRESH_RATIO = 0.25                    # refresh the chord Jacobian when a step shrinks by less than 4 ...
REFRESH_MAX = 4                         # ... at most this many times (the HPC run of 2026-12-14: R22, R25, R27
                                        # contracted by 0.09-0.62 per step with the Jacobian of the 10-digit guess)


class NewtonFail(StepFail):
    """The chord Newton iteration did not converge: a higher precision repeats it, so it is not retried."""


# --- layout -------------------------------------------------------------------------------------------------------------
class TLayout:
    """Z = (z, R): z as Layout(n, z0) of P2, then R. kind 'appearance' (z0 False) or 'opening' (z0 True)."""

    def __init__(self, n, kind):
        require(kind in ("appearance", "opening"), f"unknown transition kind {kind}")
        self.kind = kind
        self.base = Layout(n, kind == "opening")
        self.n, self.z0 = self.base.n, self.base.z0
        self.nz = self.base.nz
        self.nZ = self.nz + 1

    def split(self, Z):
        return list(Z[:self.nz]), Z[self.nz]

    def admissible(self, Z):
        z, R = self.split(Z)
        return bool(arb(R) > 0) and self.base.admissible(R, z)

    def points(self, Z):
        """Evaluations behind G: those of P2's E (('i', None) is i(R)), then the row E."""
        rs, _, _ = self.base.split(Z[:self.nz])
        pts = [("i", r) for r in rs] + [("i", None)] + ([("i", arb(0))] if self.z0 else []) + \
              [("di", r) for r in rs]
        return pts + [("i", arb(0)) if self.kind == "appearance" else ("d2i", arb(0))]

    def assemble(self, vals):
        F = E_assemble(self.base, vals[:-1])
        iR = vals[self.n]
        E = vals[-1] - iR if self.kind == "appearance" else vals[-1]
        return F + [E]


# --- lemma with R as a parameter ----------------------------------------------------------------------------------
def envelopes_T(lay, box):
    """env1 (per coordinate of Z) and env2(u, v) on the box Z, or None (a mass not positive on the box)."""
    z, R = lay.split(box)
    env = envelopes(lay.base, R, z)
    if env is None:
        return None
    env1, env2b = env
    nz = lay.nz
    R_hi = arb(arb(R).upper())
    w_lo = arb(arb(lay.base.w(z)).lower())
    inv_w = arb((1 / w_lo).upper())
    env1 = env1 + [[R_hi, arb(1)]]
    n = lay.n

    def env2(u, v):
        if u > v:
            u, v = v, u
        if v < nz:
            return env2b(u, v)
        e = _pmul(env1[u], env1[v])
        if u == nz:                                       # S_RR / S
            return _padd(e, [R_hi * R_hi + 1, 2 * R_hi, arb(3) / 2])
        if u >= n:                                        # S_{R m_j} / S, S_{R p0} / S
            return _padd(e, [R_hi * inv_w, inv_w])
        return e                                          # S_{R r_j} = 0
    return env1, env2


def _pmul(a, b):
    out = [arb(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def _padd(a, b):
    k = max(len(a), len(b))
    return [(a[i] if i < len(a) else arb(0)) + (b[i] if i < len(b) else arb(0)) for i in range(k)]


def bounds_A_T(lay, box):
    """(A1 per coordinate of Z, A1 max, A2 max) on the box, or None."""
    env = envelopes_T(lay, box)
    if env is None:
        return None
    env1, env2 = env
    R = lay.split(box)[1]
    a1 = [rms(R, e) for e in env1]
    A1 = max(a1, default=arb(0))
    A2 = arb(0)
    for u in range(lay.nZ):
        for v in range(u, lay.nZ):
            a = rms(R, env2(u, v))
            A2 = a if a > A2 else A2
    return a1, A1, A2


def bounds_B2_T(lay, box):
    """Bound of every second derivative in Z of each row of G on the box (list by row), or None."""
    A = bounds_A_T(lay, box)
    if A is None:
        return None
    _, A1, A2 = A
    R_hi = arb(arb(lay.split(box)[1]).upper())
    M2 = M2_bound(R_hi)
    moving = M2 + 2 * A1 + A2                             # one term i(x(Z); Z) with a moving evaluation point
    b_i = arb((2 * moving).upper())
    b_d = arb((R_hi * R_hi + 2 * arb(2).sqrt() * A1 + A2).upper())
    b_0 = arb((A2 + moving).upper())
    b_E = b_0 if lay.kind == "appearance" else arb((arb(2).sqrt() * A2).upper())
    return [b_i] * lay.n + [b_d] * lay.n + ([b_0] if lay.z0 else []) + [b_E]


# --- parallel evaluations -------------------------------------------------------------------------------------------
def twork(task):
    """One integral (worker processes only: it sets the precision of its process):
    ('i' | 'di' | 'd2i', prec, n, z0, Z, x) -> packed value at x (x None: R);
    ('taylor', prec, n, z0, Z, c, deg) -> packed Taylor coefficients of i at c."""
    kind, prec, n, z0, Zp = task[:5]
    ctx.prec = prec
    Z = [unpack(v) for v in Zp]
    lay = Layout(n, z0)
    R = Z[-1]
    m = lay.mix(R, Z[:-1])
    if kind in ("i", "di", "d2i"):
        x = R if task[5] is None else unpack(task[5])
        return pack(getattr(m, kind)(x))
    c, deg = unpack(task[5]), task[6]
    return [pack(v) for v in m.taylor(c, deg, kernels(deg, prec))]


class TEval:
    """G and Taylor models of one transition, one integral per task of the pool."""

    def __init__(self, lay, pool):
        self.lay, self.pool = lay, pool

    def _head(self, kind, Z, prec):
        return (kind, prec, self.lay.n, self.lay.z0, [pack(v) for v in Z])

    def G_many(self, Zs, prec=None):
        prec = prec or ctx.prec
        tasks, sizes = [], []
        for Z in Zs:
            pts = self.lay.points(Z)
            tasks += [self._head(k, Z, prec) + (None if x is None else pack(x),) for k, x in pts]
            sizes.append(len(pts))
        res = [unpack(v) for v in self.pool.map(twork, tasks)]
        out, j = [], 0
        for s_ in sizes:
            out.append(self.lay.assemble(res[j:j + s_]))
            j += s_
        return out

    def G(self, Z, prec=None):
        return self.G_many([Z], prec)[0]

    def taylor_many(self, Z, cs, deg=DEGREE):
        res = self.pool.map(twork, [self._head("taylor", Z, ctx.prec) + (pack(c), deg) for c in cs])
        return [[unpack(v) for v in g] for g in res]


def jac_fd_T(ev, Z, G0, h, prec=None):
    k = len(Z)
    Zs = [[Z[l] + (h if l == j else 0) for l in range(k)] for j in range(k)]
    Gs = ev.G_many(Zs, prec)
    return [[(Gs[j][i] - G0[i]) / h for j in range(k)] for i in range(k)]


# --- A. point Krawczyk ------------------------------------------------------------------------------------------------
def point_inverse(J):
    try:
        return [[arb(v.mid()) for v in row] for row in inv(mid(J))]
    except ZeroDivisionError:
        raise StepFail("singular Jacobian")


def solve(ev, Zguess):
    """Chord Newton (Jacobian at the working precision, h = 2^-(prec/3), refreshed at the current iterate when a step
    shrinks by less than 1/REFRESH_RATIO, at most REFRESH_MAX times; a stall after the last refresh fails), then the
    finite-difference Jacobian at the final exact point and the Krawczyk test. Returns (K, Z, J, h, info)."""
    lay, prec = ev.lay, ctx.prec
    k = lay.nZ
    info = {}
    Z = quantize(Zguess, prec)
    if not lay.admissible(Z):
        raise StepFail("guess outside the admissible region")
    hN = arb(2) ** -(prec // NEWTON_H_DIV)
    Y0 = point_inverse(jac_fd_T(ev, Z, ev.G(Z), hN))
    floor = arb(2) ** (-prec + RAD_BITS[0])
    prev, steps, refreshed = math.inf, [], 0
    for it in range(1, NEWTON_MAX + 1):
        G = ev.G(Z)
        st = mv(Y0, G)
        Z = quantize([Z[j] - st[j] for j in range(k)], prec)
        if not lay.admissible(Z):
            raise StepFail(f"Newton iterate {it} outside the admissible region")
        smax = max(abs(float(s.mid())) for s in st)
        steps.append(smax)
        if smax < float(floor) / 256 or (it >= 3 and smax > prev / 2 and smax < 2.0 ** (-prec / 2)):
            break
        if it >= 2 and smax > REFRESH_RATIO * prev and refreshed < REFRESH_MAX:
            Y0, refreshed = point_inverse(jac_fd_T(ev, Z, ev.G(Z), hN)), refreshed + 1
        elif it >= 3 and smax > NEWTON_STALL * prev:
            raise NewtonFail(f"Newton stalled at iteration {it} after {refreshed} refreshes: "
                             f"steps {_fmt_steps(steps[-4:])}")
        prev = smax
    else:
        raise NewtonFail(f"Newton did not converge in {NEWTON_MAX} iterations ({refreshed} refreshes): "
                         f"steps {_fmt_steps(steps[-4:])}")
    info.update(newton_it=it, newton_steps=[float(f"{v:.3e}") for v in steps], newton_refreshed=refreshed)
    G0 = ev.G(Z)
    err = max(arb(v.rad()) for v in G0)
    B2z = bounds_B2_T(lay, [v + arb(0, arb(2) ** -40) for v in Z])
    if B2z is None:
        raise StepFail("masses not positive near the Newton point")
    b2 = max(B2z)
    hk = fd_step(err, b2, prec)
    h = arb(2) ** -hk
    J = jac_fd_T(ev, Z, G0, h)
    info.update(h_bits=hk, B2_max=float(b2), G_rad=float(err), E_newton=float(G0[-1].mid()))
    Y = point_inverse(J)
    YG = mv(Y, G0)
    K, why, jw = krawczyk(lay, Z, Y, YG, J, h)
    info.update(krawczyk_failed_trials=why, J_width=jw)
    if K is None:
        raise StepFail(f"point Krawczyk failed: {'; '.join(why)}")
    return K, Z, J, h, info


def krawczyk(lay, Z, Y, YG, Jfd, h):
    """pointwise_support_quad.krawczyk with the layout TLayout (R a coordinate)."""
    k = lay.nZ
    tiny = arb(2) ** (-ctx.prec + RAD_BITS[0])
    why, jw = [], [None]

    def trial(rads, tag):
        Zb = [arb(Z[j], rads[j]) for j in range(k)]
        if not lay.admissible(Zb):
            why.append(f"{tag}: box not admissible")
            return None, None
        Zh = [hull(arb(Zb[j].lower()), arb((Zb[j] + h).upper())) for j in range(k)]
        B2 = bounds_B2_T(lay, Zh)
        if B2 is None:
            why.append(f"{tag}: masses not positive on the box")
            return None, None
        JB = jac_box(Jfd, B2, Z, Zb, h)
        jw[0] = max(float(arb(v.rad())) for row in JB for v in row)
        YJ = mm(Y, JB)
        corr = mv([[(1 if i == j else 0) - YJ[i][j] for j in range(k)] for i in range(k)],
                  [Zb[j] - Z[j] for j in range(k)])
        K = [Z[j] - YG[j] + corr[j] for j in range(k)]
        if all(K[j].is_finite() and K[j].lower() > Zb[j].lower() and K[j].upper() < Zb[j].upper() for j in range(k)):
            return K, True
        why.append(f"{tag}: K not inside the box")
        return K, False

    b = max(arb(abs(v).upper()) for v in YG)
    r = arb((RES_FACTOR * b).upper())
    rads = [r if r > tiny else tiny] * k
    for it in range(N_INFL + 1):
        K, ok = trial(rads, f"residual box {it}")
        if ok:
            return K, why, jw[0]
        if K is None or not all(x.is_finite() for x in K):
            break
        rads = [arb((max(arb(K[j].upper()) - Z[j], Z[j] - arb(K[j].lower())) * INFL_FACTOR + tiny).upper())
                for j in range(k)]
    for bits in RAD_BITS:
        r = arb(2) ** (-ctx.prec + bits)
        K, ok = trial([r] * k, f"radius 2^-(prec - {bits})")
        if ok:
            return K, why, jw[0]
    return None, why, jw[0]


# --- B. KKT at the transition -------------------------------------------------------------------------------------
def d4_upper(gam, s0, s1, B, n):
    """Upper bound of g''''(c + s) on [s0, s1] from the Taylor coefficients gam of g at c (as d2_upper of P2)."""
    d4 = [k * (k - 1) * (k - 2) * (k - 3) * gam[k] for k in range(4, len(gam))]
    best = None
    for j in range(NPIECES):
        lo = s0 + (s1 - s0) * j / NPIECES if j else s0
        hi = s0 + (s1 - s0) * (j + 1) / NPIECES if j < NPIECES - 1 else s1
        u = poly_upper(d4, lo, hi)
        best = u if best is None or u > best else best
    smax = arb(max(abs(s0), abs(s1)).upper())
    rem = remainder_M(gam, smax, B, n) * smax ** (n - 3) / math.factorial(n - 3)
    return arb((best + rem).upper())


def concavity4(gam, side_max, delta4, B, n):
    """Largest a in {side_max, side_max/2, ...} >= WMIN with g'''' + delta4 < 0 on [0, a]."""
    a = side_max
    while a >= WMIN:
        if d4_upper(gam, arb(0), a, B, n) + delta4 < 0:
            return a
        a = a / 2
    return None


def transfer(lay, Z, K):
    """s = sum_theta A1_theta |K_theta - Z_theta| (envelopes on hull(Z, K)), and dist_R (exact upper bounds)."""
    T = transfer_box(Z, K)
    if not lay.admissible(T):
        raise StepFail("transfer box hull(Z, K) not admissible")
    A = bounds_A_T(lay, T)
    if A is None:
        raise StepFail("masses not positive on the transfer box")
    dist = [max_dist(Z[j], K[j]) for j in range(lay.nZ)]
    s = sum((A[0][j] * dist[j] for j in range(lay.nZ)), arb(0))
    return arb(s.upper()), dist[-1], T


def sign_checks(ev, Z, K, info):
    """B at the exact Newton point Z, transferred to the root Z* in K. Raises StepFail if a region fails."""
    lay = ev.lay
    z, R = lay.split(Z)
    rs, _, _ = lay.base.split(z)
    B, n = R, DEGREE
    s, dR_dist, T = transfer(lay, Z, K)
    M2 = M2_bound(arb(T[-1].upper()))
    d1 = s
    d2 = arb((arb(2).sqrt() * s).upper())
    d4 = arb((arb(24).sqrt() * s).upper())
    centers = [arb(0)] + rs + [R]
    gams = ev.taylor_many(Z, centers)
    iR = gams[-1][0]
    nodes = {}
    for c, g in zip(centers, gams):
        g = list(g)
        g[0] = g[0] - iR
        nodes[exact_key(c)] = g
    gR1 = nodes[exact_key(R)][1]
    d0 = arb((2 * s + (arb(abs(gR1).upper()) + s + M2 * dR_dist) * dR_dist).upper())
    info["delta"] = {"s": float(s), "dist_R": float(dR_dist), "delta0": float(d0)}
    # near R
    dgR = gR1 - d1
    if not dgR > 0:
        raise StepFail(f"g'(R) - delta_1 not > 0: {dgR.str(5)}")
    dR = arb(dgR.lower()) / M2 * arb("0.9")
    require(dR_dist < dR, "R* inside the near-R region of the Newton point")
    info["deltaR"] = float(dR)
    # near 0: a concavity region in both cases (g*(0) = 0 at the transition)
    pts = [arb(0)] + rs + [R]
    gam0 = nodes[exact_key(arb(0))]
    smax0 = _dyadic_down(min(float(REACH), 0.45 * float((pts[1] - 0).mid())))
    # logged: the value at the Newton input Z (not certified at R*) and a strict upper bound at the root Z* in K
    if lay.kind == "appearance":
        a0 = concavity(gam0, smax0, d2, B, n, +1)
        info["g2(0)_newton"] = (2 * gam0[2]).str(8)
        info["g2(0)_root_upper"] = arb((2 * gam0[2] + d2).upper()).str(8)
    else:
        a0 = concavity4(gam0, smax0, d4, B, n)
        info["g4(0)_newton"] = (24 * gam0[4]).str(8)
        info["g4(0)_root_upper"] = arb((24 * gam0[4] + d4).upper()).str(8)
    if a0 is None:
        raise StepFail("no concavity region at the origin")
    regions = [(arb(0), a0)]
    info["delta_origin"] = float(a0)
    conc = []
    for k in range(lay.n):
        c, gam = pts[k + 1], nodes[exact_key(pts[k + 1])]
        aR = concavity(gam, _dyadic_down(min(float(REACH), 0.45 * float((pts[k + 2] - c).mid()))), d2, B, n, +1)
        aL = concavity(gam, _dyadic_down(min(float(REACH), 0.45 * float((c - pts[k]).mid()))), d2, B, n, -1)
        if aR is None or aL is None:
            raise StepFail(f"no local concavity around r_{k + 1}")
        conc.append((float(aL), float(aR)))
        regions.append((c - aL, c + aR))
    info["concavity"] = conc
    for k in range(lay.n):
        lo, hi = regions[k + 1]
        require(K[k].lower() > lo.lower() and K[k].upper() < hi.upper(), f"r_{k + 1} of K inside its concavity region")
    q = 2 ** 20
    Rlo = arb(math.ceil(float(arb((R - dR).upper())) * q)) / q
    require(R - dR <= Rlo and Rlo < R - dR_dist, "near-R region not empty")
    bounds = regions + [(Rlo, R)]
    gaps = [(bounds[j][1], bounds[j + 1][0]) for j in range(len(bounds) - 1)]
    segs = [(a_, b_) for a_, b_ in gaps if a_ < b_]
    info["segments"] = [[float(a_), float(b_)] for a_, b_ in segs]
    info["skipped"] = len(gaps) - len(segs)
    info.update(bridge_cells(ev, Z, segs, nodes, iR, d0, B, n))


# --- C. the slope -----------------------------------------------------------------------------------------------------
def exact_max(vals):
    """Maximum of exact numbers (zero radius, finite): comparisons of exact points are total."""
    require(all(v.is_finite() and v.rad().is_zero() for v in vals), "exact finite bounds before the maximum")
    m = vals[0]
    for v in vals[1:]:
        if v > m:
            m = v
    return m


def verified_solve(A, b):
    """Enclosure of the solution of A x = b (A an interval matrix: every A in it), or StepFail."""
    k = len(b)
    if k == 0:
        return [], {"beta": None, "solve_radius": None}
    Y = point_inverse(A)
    xt = [arb(v.mid()) for v in mv(Y, [arb(v.mid()) for v in b])]
    Ax = mv(A, xt)
    res = [b[i] - Ax[i] for i in range(k)]
    YA = mm(Y, A)
    # each row sum rounded up to an exact number before the maximum (review F1: max on overlapping balls follows
    # their partial order, not their upper ends)
    rows = [arb(sum((arb(((1 if i == j else 0) - YA[i][j]).abs_upper()) for j in range(k)), arb(0)).upper())
            for i in range(k)]
    beta = exact_max(rows)
    if not beta < 1:
        raise StepFail(f"verified solve: ||I - Y A|| not < 1 ({beta.str(5)})")
    errs = [arb(v.abs_upper()) for v in mv(Y, res)]
    e = exact_max(errs)
    e = arb((e / (1 - beta)).upper())
    return [x + arb(0, e) for x in xt], {"beta": beta.str(10), "solve_radius": e.str(5)}


def slope(lay, Z, K, J, h):
    """E' on K (C of the docstring), with the blocks of the Jacobian enclosure."""
    T = transfer_box(Z, K)
    Th = [hull(arb(T[j].lower()), arb((T[j] + h).upper())) for j in range(lay.nZ)]
    if not lay.admissible(Th):
        raise StepFail("slope box not admissible")
    B2 = bounds_B2_T(lay, Th)
    if B2 is None:
        raise StepFail("masses not positive on the slope box")
    JB = jac_box(J, B2, Z, K, h)
    nz = lay.nz
    Fz = [row[:nz] for row in JB[:nz]]
    FR = [row[nz] for row in JB[:nz]]
    Ez, ER = JB[nz][:nz], JB[nz][nz]
    x, sv = verified_solve(Fz, [-v for v in FR])
    Ep = ER + sum((Ez[j] * x[j] for j in range(nz)), arb(0))
    return Ep, {"J_width_K": max(float(arb(v.rad())) for row in JB for v in row), "zdot": [v.str(8) for v in x], **sv}


# --- one record -----------------------------------------------------------------------------------------------------
def certify_transition(rec, pool, prec):
    t0 = time.perf_counter()
    ctx.prec = prec
    lay = TLayout(rec["n"], rec["kind"])
    ev = TEval(lay, pool)
    K, Z, J, h, info = solve(ev, [arb(v) for v in rec["guess"]])
    require(lay.admissible(K), "K admissible")
    info.update({"name": rec["name"], "kind": lay.kind, "n": lay.n, "prec": prec,
                 "K_iv": [exact_interval(x) for x in K], "Z_center": [exact_interval(x) for x in Z],
                 "R": K[-1].str(30), "slope_table": rec["slope"]})
    Ep, sinfo = slope(lay, Z, K, J, h)
    info.update(sinfo)
    info["Eprime"] = Ep.str(20)
    if not Ep > 0:
        raise StepFail(f"E' not > 0 on K: {Ep.str(10)}")
    sign_checks(ev, Z, K, info)
    info["time"] = time.perf_counter() - t0
    return info, Ep


def load_transitions(path=TABLE):
    out = []
    for line in open(path):
        if not line.strip() or line.startswith("%"):
            continue
        tok = line.split()
        name, R, kind = tok[0], float(tok[1]), {"appearance": "appearance", "splitting": "opening"}[tok[3]]
        pairs = [tuple(float(v) for v in t.split(":")) for t in tok if ":" in t]
        require(abs(pairs[-1][0] - R) < 1e-6, f"{name}: the last ring is the outer ring")
        inner = pairs[:-1]
        p0 = None
        if kind == "opening":
            require(inner and inner[0][0] == 0.0, f"{name}: an opening has the mass at the origin first")
            p0, inner = inner[0][1], inner[1:]
        guess = [r for r, _ in inner] + [m for _, m in inner] + ([p0] if p0 is not None else []) + [R]
        out.append({"name": name, "R": R, "kind": kind, "n": len(inner), "slope": float(tok[4]), "guess": guess})
    return out


def load_regression():
    """The certified slopes: {transition: decimal string}, and the provenance of each file. Each file is read once as
    bytes (its SHA-256 from the same bytes); it must be a complete run of its producer (header and final record
    share the run_id) with exactly the expected transitions, types and finite slopes (review F4). The strings are
    kept: they are parsed at REG_PREC bits when compared (review F3)."""
    out, prov = {}, {}
    saved = ctx.prec
    try:
        ctx.prec = REG_PREC
        for f, (producer, expected) in REGRESSION.items():
            pre = read_prerequisite(f)
            require(pre is not None, f"the certificate {f} is missing")
            hd, fin = pre["header"], pre["final"]
            require(hd.get("name") == producer, f"{f} is a {producer} run")
            require(fin.get("status") == "complete", f"{f} is complete (its own final record)")
            require(isinstance(hd.get("run_id"), str) and hd["run_id"] != "" and hd["run_id"] == fin.get("run_id"),
                    f"the header and the final record of {f} share their run_id")
            found = sorted(k for k, v in fin.items() if k.startswith("R") and isinstance(v, dict))
            require(found == sorted(expected), f"{f} records exactly {sorted(expected)} (found {found})")
            for name, (typ, key) in expected.items():
                rec = fin[name]
                require(rec.get("type") == typ, f"{f}: {name} is an {typ}")
                s = rec.get(key)
                require(isinstance(s, str), f"{f}: {name} records {key}")
                require(arb(s).is_finite(), f"{f}: {name} {key} is finite")
                require(name not in out, f"{name} certified only once")
                out[name] = s
            prov[f] = {"sha256": pre["sha256"], "run_id": hd["run_id"], "producer": producer}
    finally:
        ctx.prec = saved
    return out, prov


def check_regression(name, Ep, reg):
    """Raise RegressionError unless E' overlaps the certified slope of the transition (parsed at REG_PREC bits)."""
    saved = ctx.prec
    try:
        ctx.prec = max(REG_PREC, saved)
        ref = arb(reg[name])
        if not Ep.overlaps(ref):
            raise RegressionError(f"{name}: computed E' {Ep.str(30, radius=True)} is disjoint from the certified "
                                  f"{reg[name]}")
        return ref.str(25)
    finally:
        ctx.prec = saved


def main(only=None, workers=8, precs=(128, 192), tag="", plan_only=False):
    require(only is None or len(only) > 0, "a nonempty selection of transitions")
    require(len(precs) > 0 and all(isinstance(p, int) and 64 <= p <= 4096 for p in precs), "precisions in [64, 4096]")
    require(isinstance(workers, int) and workers >= 1, "workers >= 1")
    require(set(tag) <= TAG_CHARS, "tag of letters, digits, _ and - only")
    recs = load_transitions()
    if only is not None:
        sel = set(only)
        require(len(sel) == len(only), "no repeated transitions in the selection")
        recs = [r for r in recs if r["name"] in sel]
        require(len(recs) == len(sel), f"unknown transitions in {sorted(sel)}")
    reg, prov = load_regression()
    name = "transition_slopes_quad" + ("_plan" if plan_only else "") + tag
    run = RunLog(name, SOURCES, precs[0],
                 extra={"workers": workers, "precs": list(precs), "table": os.path.relpath(TABLE, HERE),
                        "table_sha256": _sha(TABLE), "degree": DEGREE, "regression": prov, "reg_prec": REG_PREC,
                        "only": None if only is None else sorted(only)})
    ok, summary = False, {"transitions": len(recs)}
    try:
        T0 = time.perf_counter()
        run.say(f"{len(recs)} transitions from {os.path.basename(TABLE)}, precisions {list(precs)}, {workers} workers")
        if plan_only:
            for r in recs:
                run.say(f"  {r['name']:4s} R {r['R']!r}: {r['kind']}, {r['n']} inner rings, "
                        f"{2 * r['n'] + 2 if r['kind'] == 'opening' else 2 * r['n'] + 1} unknowns, "
                        f"table slope {r['slope']:+.4e}")
            return run.finish(True, summary)
        failed = []
        with Pool(workers) as pool:
            for r in recs:
                tried, res, Ep = [], None, None
                for prec in precs:                       # numerical attempts only: retried at the next precision
                    try:
                        res, Ep = certify_transition(r, pool, prec)
                        break
                    except (StepFail, CertError, ZeroDivisionError, ValueError) as e:
                        res = None
                        tried.append({"prec": prec, "error": f"{type(e).__name__}: {e}"})
                        if isinstance(e, NewtonFail):     # the same iteration at a higher precision: not retried
                            break
                if res is not None and r["name"] in reg:  # outside the retry handler: a disagreement aborts (F2)
                    try:
                        res["regression"] = check_regression(r["name"], Ep, reg)
                    except RegressionError:
                        res.update(status="REGRESSION FAILED", tried=tried, reference=reg[r["name"]])
                        run.add_steps([res])
                        raise
                if res is not None:
                    res.update(status="proved", tried=tried)
                    run.say(f"  {r['name']:4s} {r['kind']:10s} R* = {res['R'][:24]}: E' = {res['Eprime'][:28]} "
                            f"(table {r['slope']:+.4e}), {res['cells']} cells, {res['prec']} bits, {res['time']:.0f} s")
                else:
                    res = {"name": r["name"], "status": "failed", "tried": tried}
                    failed.append(r["name"])
                    run.say(f"  {r['name']:4s}: FAILED {tried}")
                run.add_steps([res])
        summary.update(proved=len(recs) - len(failed), failed=failed)
        run.say(f"\n{len(recs) - len(failed)} of {len(recs)} transitions proved"
                + (f"; failed: {failed}" if failed else "") + f"; {time.perf_counter() - T0:.0f} s")
        require(not failed, "some transitions failed (the proved ones are valid on their own, see the step file)")
        ok = True
    except CertError as e:
        run.say(f"CERTIFICATION INCOMPLETE: {e}")
    except BaseException as e:                           # RegressionError included: the run is ABORTED
        run.abort(e)
        raise
    return run.finish(ok, summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=lambda s: [x for x in s.split(",") if x])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prec", type=lambda s: tuple(int(x) for x in s.split(",") if x), default=(128, 192))
    ap.add_argument("--tag", default="")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    sys.exit(0 if main(a.only, a.workers, a.prec, a.tag, a.plan) else 1)
