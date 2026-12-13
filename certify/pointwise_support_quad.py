"""Pointwise support certificates for the peak-limited quadrature AWGN channel (P2): at a fixed peak radius R, the
capacity-achieving input has exactly the given rings (and a mass at the origin, or not), enclosed in a box.
DRAFT FOR REVIEW: not run. Structure of pointwise_support_real.py (P1). The quadrature quantities come from
ring_mix_arb.RingMix at exact point parameters only; the dependence on the parameters is covered by the derivative
bounds below instead of ball parameters (no parameter derivative is integrated).

Input at R (exact): a mass p0 at the origin (if z0), rings 0 < r_1 < ... < r_n < R with masses m_k > 0 and the ring R
with w = 1 - p0 - sum m_k > 0, uniform phases. Unknowns z = (r_1, ..., r_n, m_1, ..., m_n [, p0]), 2n + z0 of them,
and as many equations
    E_k = i(r_k) - i(R),   E_{n+k} = i'(r_k)   (k = 1..n),   [E_{2n+1} = i(0) - i(R)],
i the information density as a function of the radius (RingMix.i, RingMix.di). Starting guesses: the inputs of the
capacity bounds (runs/gapcert_20261204/inputs_quad.json, 44 SNRs), so that the records are at the same R.

One record proves, at its R:
  1. a unique zero z* of E in a box K inside the admissible region (point Krawczyk test, Jacobian below);
  2. g = i - i(R) < 0 on [0, R] except at 0 (if z0), r_1, ..., r_n and R, for the input of z*.
i(x) depends on |x| only, so g <= 0 on the disc |x| <= R with equality on the support: the KKT conditions (Q2 of P2),
so the input achieves capacity; the capacity-achieving input is unique (Q1), so it has exactly these n + 1 rings [and
the mass at the origin] (positive masses, distinct radii on K).

Derivative bounds (lemma). Expectations are over Y = x + Z, Z ~ N(0, I_2), |x| <= R. With
S(rho) = p0 + sum_j m_j E_j(rho) + w E_R(rho), E_c(rho) = e^{-c^2/2} I0(c rho), Lambda = log S, one has
i(x) = |x|^2/2 - E_x[Lambda(|Y|)] (RingMix docstring). Along the radius, x = r e, the density of Y is
phi(e.(y - r e)) phi(e'.(y - r e)), so d^a/dr^a E_x[h(Y)] = E_x[h(Y) He_a(e.Z)], and for a derivative of order
b >= 1 in the parameters (theta among the r_j, m_j, p0; w depends on the m_j and p0)
    |d_r^a d_theta^b i(x)| = |E_x[d_theta^b Lambda(|Y|) He_a(e.Z)]| <= sqrt(E_x[(d_theta^b Lambda)^2]) sqrt(a!).
Envelopes, from I1 <= I0, I1(z)/z <= I0/2, m_j E_j <= S, w E_R <= S, p0 <= S:
    E_c' = e^{-c^2/2}(-c I0 + rho I1),  |E_c'| <= E_c (c + rho);
    E_c'' = e^{-c^2/2}((c^2 - 1 + rho^2) I0 - 2 c rho I1 - rho^2 I1(z)/z),  |E_c''| <= E_c (c^2 + 1 + 2 c rho + 3 rho^2/2);
    |d_{m_j} Lambda| = |E_j - E_R|/S <= 1/m_j + 1/w,   |d_{p0} Lambda| = |1 - E_R|/S <= 1/p0 + 1/w,
    |d_{r_j} Lambda| = m_j |E_j'|/S <= r_j + rho;
    d_uv Lambda = S_uv/S - (S_u/S)(S_v/S), S_{r_j r_j} = m_j E_j'' (|.|/S <= r_j^2 + 1 + 2 r_j rho + 3 rho^2/2),
    S_{r_j m_j} = E_j' (|.|/S <= (r_j + rho)/m_j), every other S_uv = 0.
Every envelope is a polynomial p(rho) with nonnegative coefficients, and rho = |Y| <= R + |Z|, so
E_x[p(rho)^2] <= E[p(R + |Z|)^2] = sum_k c_k E|Z|^k, E|Z|^k = 2^{k/2} Gamma(1 + k/2) (|Z|^2 is exponential with
mean 2). For the radius alone, i'' = 1 - E_x[V] with 0 <= V = Var(e.X | Y) <= R^2, so |i''| <= max(1, R^2 - 1), and
|i'''| <= R sqrt(E_x V) <= R^2 (capacity_gap.py). With A1 = max_theta sqrt(E[(d_theta Lambda)^2]) and
A2 = max_{theta, theta'} sqrt(E[(d_theta theta' Lambda)^2]), every second derivative of an equation in z (the
evaluation point r_k moves with z_k: d/dz_k i(r_k) = i'(r_k) + d_{r_k} i(r_k), and so on) is bounded by
    B2 = 2 A2 + 2 A1 + max(1, R^2 - 1)     (rows i(r_k) - i(R)),
         A2 + 2 sqrt(2) A1 + R^2           (rows i'(r_k)),
         2 A2                              (row i(0) - i(R)),
on any box of parameters with positive masses (lower ends of m_j, w, p0 and upper ends of r_j). bounds_A().

Jacobian. E is evaluated with RingMix at the exact point z and at z + h e_j (h = 2^-k exact). By the mean value
theorem the difference quotient (E_i(z + h e_j) - E_i(z))/h equals d_j E_i(xi) at a point xi of the segment, so on a
box Zb, for every zeta in Zb,
    J_ij(zeta) in J^fd_ij +- B2_i (sum_l |zeta_l - z_l| + h),
with B2 on a box containing Zb and the segments. This enclosure of J is the one of the Krawczyk test.

Sign of g, at the exact Newton point z (exact point parameters, Taylor models of degree DEGREE from RingMix.taylor
at exact nodes, as in capacity_gap.py), plus the change from z to z*: by the lemma, d_r^a g changes by at most
    delta_a = c_a sum_theta sqrt(E[(d_theta Lambda)^2]) |z*_theta - z_theta|,  c_0 = 2 (i(x) - i(R)), c_1 = 1,
    c_2 = sqrt(2), the envelopes on the transfer box T = hull(z, K) (per coordinate), which contains the segment from
    z to any point of K (z need not lie in the Krawczyk image K; review R1 of 8cd663f), T admissible;
 - near 0, if z0: g(0) = 0 (equation E_{2n+1}), g'(0) = 0 (radial symmetry), g'' + delta_2 < 0 on [0, d0];
 - around each r_k: g(r_k) = g'(r_k) = 0, g'' + delta_2 < 0 on [r_k - aL, r_k + aR];
 - near R: g(R) = 0, g'(R) - delta_1 > 0 and |g''| <= max(1, R^2 - 1) (for z* directly), so g < 0 on [R - dR, R);
 - in between: cells with the Taylor models at their two ends (capacity_gap.half_bound) and upper bound + delta_0 < 0.
Taylor model of g'' at a node c: g''(c + s) = sum_{k=2..n} k (k - 1) gamma_k s^(k-2) + R2(s), |R2(s)| <= M |s|^(n-1)/
(n-1)!, M the bound of |g^(n+1)| on |s| <= smax of capacity_gap.py (half_bound).

Run (after review): nice -n 19 .venv/bin/python certify/pointwise_support_quad.py [--only I,J,...] [--workers N]
                    [--prec 128,192] [--plan] [--tag T]   (--help)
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
from certio import RunLog, CertError, require, exact_interval, _sha  # noqa: E402
from ring_mix_arb import RingMix, TaylorKernels  # noqa: E402
from quadrature_two_point import hull, StepFail, M2_bound  # noqa: E402
from capacity_gap import pack, unpack, exact_key, half_bound, poly_upper, NPIECES  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, "..", "runs", "gapcert_20261204", "inputs_quad.json")
SOURCES = ["pointwise_support_quad.py", "ring_mix_arb.py", "capacity_gap.py", "kkt_arb.py", "quadrature_two_point.py",
           "quadrature_two_ring.py", "five_point_continuation.py", "four_point_continuation.py", "certio.py"]
DEGREE = 9                              # Taylor models of the sign checks (as the capacity bounds)
H0 = arb(1) / 4                         # initial node spacing on the bridges
HMIN = arb(2) ** -14                    # smallest bridge cell
QBITS = 8                               # z on the grid 2^-(prec - QBITS): exact sums, so that w is exact
NEWTON_MAX = 40                         # chord Newton converges linearly (record 43: factor ~0.01 per step)
NEWTON_STALL = 0.9                      # StepFail if a step exceeds 0.9 of the previous one (from step 3)
NEWTON_PREC = 64                        # precision of the (midpoint) Newton Jacobian
RES_FACTOR = 4                          # Krawczyk box search, as pointwise_support_real.py
N_INFL = 4
INFL_FACTOR = 1.5
RAD_BITS = (34, 30, 26)
REACH = arb(3) / 8                      # concavity regions: at most 3/8 and 0.45 of the gap to the neighbors
WMIN = arb(2) ** -12                    # smallest concavity half-width tried


# --- small interval linear algebra (as five_point_continuation.py) ----------------------------------------------------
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


# --- layout ---------------------------------------------------------------------------------------------------------
class Layout:
    """Unknowns z = (r_1..r_n, m_1..m_n [, p0]); equations (i(r_k) - i(R))_k, (i'(r_k))_k [, i(0) - i(R)]."""

    def __init__(self, n, z0):
        self.n, self.z0 = int(n), bool(z0)
        self.nz = 2 * self.n + int(self.z0)
        self.rings = self.n + 1 + int(self.z0)        # support points of the modulus: 0 (if z0), r_k, R

    def split(self, z):
        return list(z[:self.n]), list(z[self.n:2 * self.n]), (z[2 * self.n] if self.z0 else arb(0))

    def w(self, z):
        _, ms, p0 = self.split(z)
        return 1 - sum(ms, arb(0)) - p0

    def admissible(self, R, z):
        """0 < r_1 < ... < r_n < R, m_k > 0, p0 > 0 (if z0), w > 0, for every point of the box z."""
        rs, ms, p0 = self.split(z)
        prev = arb(0)
        for r in rs:
            if not r > prev:
                return False
            prev = r
        if not prev < arb(R):
            return False
        if not all(m > 0 for m in ms):
            return False
        if self.z0 and not p0 > 0:
            return False
        return bool(self.w(z) > 0)

    def mix(self, R, z):
        """RingMix at the exact point z (raises ValueError if z is not exact or not admissible)."""
        rs, ms, p0 = self.split(z)
        return RingMix(R, rs, ms, p0 if self.z0 else None)


def quantize(z, prec):
    """z on the grid 2^-(prec - QBITS) (exact dyadic points): the sums 1 - sum m - p0 are exact at prec."""
    require(ctx.prec >= prec, "quantize at a working precision >= prec")
    q = arb(2) ** (prec - QBITS)
    out = [((arb(arb(v).mid()) * q + arb(1) / 2).floor()) / q for v in z]
    require(all(v.rad().is_zero() for v in out), "quantized points exact")
    return out


def E_points(lay, z):
    """The evaluations behind E: [('i', x) for x in r_1..r_n, R[, 0]] + [('di', r_k)]."""
    rs, _, _ = lay.split(z)
    return [("i", r) for r in rs] + [("i", None)] + ([("i", arb(0))] if lay.z0 else []) + [("di", r) for r in rs]


def E_assemble(lay, vals):
    """E from the values of E_points (same order)."""
    n = lay.n
    iR = vals[n]
    E = [vals[k] - iR for k in range(n)]
    E += vals[n + 1 + int(lay.z0):]
    if lay.z0:
        E.append(vals[n + 1] - iR)
    return E


# --- lemma: derivative bounds -------------------------------------------------------------------------------------
def _absZ_moment(k):
    """E|Z|^k for Z ~ N(0, I_2): 2^{k/2} Gamma(1 + k/2)."""
    return (arb(2) ** (arb(k) / 2)) * (1 + arb(k) / 2).gamma()


def rms(R, poly):
    """Upper bound of sqrt(E_x[p(|Y|)^2]) over |x| <= R, p(rho) = sum poly[k] rho^k with poly[k] >= 0:
    E[p(R + |Z|)^2] expanded in |Z| (nonnegative coefficients)."""
    R = arb(arb(R).upper())
    p = [arb(arb(c).upper()) for c in poly]
    q = [arb(0)] * (2 * len(p) - 1)                      # p^2
    for i, a in enumerate(p):
        for j, b in enumerate(p):
            q[i + j] += a * b
    tot = arb(0)
    for k, c in enumerate(q):                            # c (R + t)^k = c sum_l C(k, l) R^(k-l) t^l
        for l in range(k + 1):
            tot += c * math.comb(k, l) * R ** (k - l) * _absZ_moment(l)
    return arb(tot.sqrt().upper())


def _pmul(a, b):
    out = [arb(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def _padd(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else arb(0)) + (b[i] if i < len(b) else arb(0)) for i in range(n)]


def envelopes(lay, R, box):
    """Polynomials in rho bounding |d_theta Lambda| (env1[u]) and |d_uv Lambda| (env2(u, v)) on the parameter box
    (balls; None if a mass of the box is not positive). Order of u as z."""
    rs, ms, p0 = lay.split(box)
    w = lay.w(box)
    r_hi = [arb(arb(r).upper()) for r in rs]
    m_lo = [arb(arb(m).lower()) for m in ms]
    w_lo = arb(arb(w).lower())
    p_lo = arb(arb(p0).lower()) if lay.z0 else None
    if not (w_lo > 0 and all(m > 0 for m in m_lo) and (p_lo is None or p_lo > 0)):
        return None
    inv_w = arb((1 / w_lo).upper())
    env1 = [[r, arb(1)] for r in r_hi]
    env1 += [[arb((1 / m + inv_w).upper())] for m in m_lo]
    if lay.z0:
        env1.append([arb((1 / p_lo + inv_w).upper())])
    n = lay.n

    def env2(u, v):
        e = _pmul(env1[u], env1[v])
        if u > v:
            u, v = v, u
        if u < n and v == u:                              # S_{r_j r_j} / S
            r = r_hi[u]
            e = _padd(e, [r * r + 1, 2 * r, arb(3) / 2])
        elif u < n and v == n + u:                        # S_{r_j m_j} / S
            mi = arb((1 / m_lo[u]).upper())
            e = _padd(e, [r_hi[u] * mi, mi])
        return e
    return env1, env2


def bounds_A(lay, R, box):
    """(A1 per parameter, A1 max, A2 max) on the box, or None (a mass not positive on the box)."""
    env = envelopes(lay, R, box)
    if env is None:
        return None
    env1, env2 = env
    a1 = [rms(R, e) for e in env1]
    A1 = max(a1, default=arb(0))
    A2 = arb(0)
    for u in range(lay.nz):
        for v in range(u, lay.nz):
            a = rms(R, env2(u, v))
            A2 = a if a > A2 else A2
    return a1, A1, A2


def bounds_B2(lay, R, box):
    """Bound of every second derivative in z of each equation on the box (list by row), or None."""
    A = bounds_A(lay, R, box)
    if A is None:
        return None
    _, A1, A2 = A
    R = arb(arb(R).upper())
    i2 = M2_bound(R)
    b_i = arb((2 * A2 + 2 * A1 + i2).upper())
    b_d = arb((A2 + 2 * arb(2).sqrt() * A1 + R * R).upper())
    b_0 = arb((2 * A2).upper())
    return [b_i] * lay.n + [b_d] * lay.n + ([b_0] if lay.z0 else [])


# --- parallel evaluations ---------------------------------------------------------------------------------------------
_TK = {}


def work(task):
    """One integral (worker processes only: it sets the precision of its process):
    ('i' | 'di', prec, R, n, z0, z, x) -> packed i(x) or i'(x) (x None: R);
    ('taylor', prec, R, n, z0, z, c, deg) -> packed Taylor coefficients of i at c."""
    kind, prec, R, n, z0, zp = task[:6]
    ctx.prec = prec
    R = unpack(R)
    m = Layout(n, z0).mix(R, [unpack(v) for v in zp])
    if kind in ("i", "di"):
        x = R if task[6] is None else unpack(task[6])
        return pack(m.i(x) if kind == "i" else m.di(x))
    c, deg = unpack(task[6]), task[7]
    return [pack(v) for v in m.taylor(c, deg, kernels(deg, prec))]


def kernels(deg, prec):
    """TaylorKernels of degree deg built at prec bits, cached by (deg, prec): its constants (1/k!, the derivative
    table) are balls of the construction precision (review R3 of 8cd663f). Sets ctx.prec = prec."""
    ctx.prec = prec
    key = (deg, prec)
    if key not in _TK:
        _TK[key] = TaylorKernels(deg)
    return _TK[key]


class Evaluator:
    """E and Taylor models of one record, one integral per task of the pool."""

    def __init__(self, lay, R, pool):
        self.lay, self.R, self.pool = lay, arb(R), pool

    def _head(self, kind, z, prec):
        return (kind, prec, pack(self.R), self.lay.n, self.lay.z0, [pack(v) for v in z])

    def E_many(self, zs, prec=None):
        prec = prec or ctx.prec
        tasks, sizes = [], []
        for z in zs:
            pts = E_points(self.lay, z)
            tasks += [self._head(k, z, prec) + (None if x is None else pack(x),) for k, x in pts]
            sizes.append(len(pts))
        res = [unpack(v) for v in self.pool.map(work, tasks)]
        out, j = [], 0
        for s_ in sizes:
            out.append(E_assemble(self.lay, res[j:j + s_]))
            j += s_
        return out

    def E(self, z, prec=None):
        return self.E_many([z], prec)[0]

    def taylor_many(self, z, cs, deg=DEGREE):
        res = self.pool.map(work, [self._head("taylor", z, ctx.prec) + (pack(c), deg) for c in cs])
        return [[unpack(v) for v in g] for g in res]


def fd_step(err, b2, prec):
    """k with h = 2^-k close to sqrt(2 err / B2) (the two terms of the width of J^fd balance), z + h e_j on the grid."""
    t = max(math.sqrt(2 * float(err) / float(b2)), 2.0 ** (-prec + QBITS))
    return min(max(1, int(round(-math.log2(t)))), prec - QBITS)


def jac_fd(ev, z, E0, h, prec=None):
    """Difference quotients (E(z + h e_j) - E0)/h, columns j (intervals; h exact)."""
    n = len(z)
    zs = [[z[l] + (h if l == j else 0) for l in range(n)] for j in range(n)]
    Es = ev.E_many(zs, prec)
    return [[(Es[j][i] - E0[i]) / h for j in range(n)] for i in range(n)]


def _fmt_steps(steps):
    return ", ".join(f"{v:.1e}" for v in steps)


# --- point Krawczyk ---------------------------------------------------------------------------------------------------
def solve(ev, zguess):
    """Chord Newton from the guess (Jacobian of the guess at NEWTON_PREC bits), then the finite-difference Jacobian at
    the final exact point and the Krawczyk test. Returns (K, z, info) with a unique zero of E in K, K admissible."""
    lay, R, prec = ev.lay, ev.R, ctx.prec
    n = lay.nz
    info = {}
    if n == 0:
        return [], [], {"newton_it": 0, "newton_steps": [], "krawczyk_failed_trials": []}
    z = quantize(zguess, prec)
    if not lay.admissible(R, z):
        raise StepFail("guess outside the admissible region")
    # Newton Jacobian (midpoints only: any point matrix is a valid preconditioner)
    zN = quantize(z, NEWTON_PREC)
    J0 = jac_fd(ev, zN, ev.E(zN, NEWTON_PREC), arb(2) ** -26, NEWTON_PREC)
    try:
        Y0 = [[arb(v.mid()) for v in row] for row in inv(mid(J0))]
    except ZeroDivisionError:
        raise StepFail("singular Newton Jacobian")
    floor = arb(2) ** (-prec + RAD_BITS[0])
    prev = math.inf
    steps = []
    for it in range(1, NEWTON_MAX + 1):
        E = ev.E(z)
        st = mv(Y0, E)
        z = quantize([z[k] - st[k] for k in range(n)], prec)
        if not lay.admissible(R, z):
            raise StepFail(f"Newton iterate {it} outside the admissible region")
        smax = max(abs(float(s.mid())) for s in st)
        steps.append(smax)
        if smax < float(floor) / 256 or (it >= 3 and smax > prev / 2 and smax < 2.0 ** (-prec / 2)):
            break
        if it >= 3 and smax > NEWTON_STALL * prev:
            raise StepFail(f"Newton stalled at iteration {it}: steps {_fmt_steps(steps[-4:])}")
        prev = smax
    else:
        raise StepFail(f"Newton did not converge in {NEWTON_MAX} iterations: steps {_fmt_steps(steps[-4:])}")
    info["newton_it"] = it
    info["newton_steps"] = [float(f"{v:.3e}") for v in steps]
    E0 = ev.E(z)
    err = max(arb(v.rad()) for v in E0)
    # h ~ sqrt(2 err / B2): the two terms of the width of J^fd balance (rounded to a power of 2)
    B2z = bounds_B2(lay, R, [v + arb(0, arb(2) ** -40) for v in z])
    if B2z is None:
        raise StepFail("masses not positive near the Newton point")
    b2 = max(B2z)
    hk = fd_step(err, b2, prec)
    h = arb(2) ** -hk
    J = jac_fd(ev, z, E0, h)
    info.update(h_bits=hk, B2_max=float(b2), E_rad=float(err))
    try:
        Y = [[arb(v.mid()) for v in row] for row in inv(mid(J))]
    except ZeroDivisionError:
        raise StepFail("singular finite-difference Jacobian")
    YE = mv(Y, E0)
    K, why, jw = krawczyk(lay, R, z, Y, YE, J, h)
    info.update(krawczyk_failed_trials=why, J_width=jw)
    if K is None:
        raise StepFail(f"point Krawczyk failed: {'; '.join(why)}")
    return K, z, info


def jac_box(Jfd, B2, z, Zb, h):
    """J^fd_ij +- B2_i (sum_l max |zeta_l - z_l| + h) over zeta in Zb: the distances from the represented balls Zb
    (outward-rounded radii), not from the requested radii (review R2 of 8cd663f)."""
    n = len(z)
    tot = sum((arb((Zb[k] - z[k]).abs_upper()) for k in range(n)), arb(0)) + h
    return [[Jfd[i][j] + arb(0, arb((B2[i] * tot).upper())) for j in range(n)] for i in range(n)]


def krawczyk(lay, R, z, Y, YE, Jfd, h):
    """Box search of pointwise_support_real.krawczyk; on each trial box Zb the Jacobian is J^fd +- B2 (sum rad + h),
    B2 on the box Zb + [0, h] (it contains Zb and the segments [z, z + h e_j]). Returns (K or None, reasons, the
    largest half-width of the enclosure of J on the accepted box)."""
    n = lay.nz
    tiny = arb(2) ** (-ctx.prec + RAD_BITS[0])
    why = []
    jw = [None]

    def trial(rads, tag):
        Zb = [arb(z[k], rads[k]) for k in range(n)]
        if not lay.admissible(R, Zb):
            why.append(f"{tag}: box not admissible")
            return None, None
        Zh = [hull(arb(Zb[k].lower()), arb((Zb[k] + h).upper())) for k in range(n)]
        B2 = bounds_B2(lay, R, Zh)
        if B2 is None:
            why.append(f"{tag}: masses not positive on the box")
            return None, None
        JB = jac_box(Jfd, B2, z, Zb, h)
        jw[0] = max(float(arb(v.rad())) for row in JB for v in row)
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
            return K, why, jw[0]
        if K is None or not all(x.is_finite() for x in K):
            break
        rads = [arb((max(arb(K[k].upper()) - z[k], z[k] - arb(K[k].lower())) * INFL_FACTOR + tiny).upper())
                for k in range(n)]
    for bits in RAD_BITS:
        r = arb(2) ** (-ctx.prec + bits)
        K, ok = trial([r] * n, f"radius 2^-(prec - {bits})")
        if ok:
            return K, why, jw[0]
    return None, why, jw[0]


# --- sign of g --------------------------------------------------------------------------------------------------------
def remainder_M(gam, smax, B, n):
    """Bound of |g^(n+1)| on |s| <= smax around the node of gam (capacity_gap.half_bound)."""
    one_m_g2 = 1 - 2 * gam[2]
    sc = arb(max(arb(one_m_g2.upper()), arb(0))).sqrt()
    return B * (sc + B * smax / 2) * arb(math.factorial(n - 1)).sqrt()


def d2_upper(gam, s0, s1, B, n):
    """Upper bound of g''(c + s) on [s0, s1] (exact ends, s0 < s1) from the Taylor coefficients gam of g at c."""
    d2 = [k * (k - 1) * gam[k] for k in range(2, len(gam))]
    best = None
    for j in range(NPIECES):
        lo = s0 + (s1 - s0) * j / NPIECES if j else s0
        hi = s0 + (s1 - s0) * (j + 1) / NPIECES if j < NPIECES - 1 else s1
        u = poly_upper(d2, lo, hi)
        best = u if best is None or u > best else best
    smax = arb(max(abs(s0), abs(s1)).upper())
    rem = remainder_M(gam, smax, B, n) * smax ** (n - 1) / math.factorial(n - 1)
    return arb((best + rem).upper())


def _dyadic_down(x, bits=20):
    """Largest multiple of 2^-bits not above the float x >= 0."""
    q = 2 ** bits
    return arb(math.floor(x * q)) / q


def concavity(gam, side_max, delta2, B, n, sign):
    """Largest a in {side_max, side_max/2, ...} >= WMIN with g'' + delta2 < 0 on [0, a] (sign +1) or [-a, 0]."""
    a = side_max
    while a >= WMIN:
        s0, s1 = (arb(0), a) if sign > 0 else (-a, arb(0))
        if d2_upper(gam, s0, s1, B, n) + delta2 < 0:
            return a
        a = a / 2
    return None


def transfer_box(z, K):
    """Per coordinate, a ball containing the point z_k and the ball K_k (hence every segment from z to K)."""
    out = []
    for v, k in zip(z, K):
        lo = [arb(arb(v).lower()), arb(k.lower())]
        hi = [arb(arb(v).upper()), arb(k.upper())]
        out.append(hull(lo[0] if lo[0] < lo[1] else lo[1], hi[0] if hi[0] > hi[1] else hi[1]))
    return out


def max_dist(v, k):
    """An exact upper bound of |zeta - v| over zeta in the ball k (both ends rounded up before the maximum, so that
    no comparison of overlapping balls decides it)."""
    a = arb((arb(k.upper()) - v).upper())
    b = arb((v - arb(k.lower())).upper())
    return a if a > b else b


def transfer_deltas(lay, R, z, K):
    """[delta_0, delta_1, delta_2]: bounds of the change of g, g', g'' at any fixed radius from the parameters z to
    any point of K, with the envelopes on T = transfer_box(z, K) (StepFail if T is not admissible)."""
    T = transfer_box(z, K)
    if not lay.admissible(R, T):
        raise StepFail("transfer box hull(z, K) not admissible")
    A = bounds_A(lay, R, T)
    if A is None:
        raise StepFail("masses not positive on the transfer box")
    a1 = A[0]
    dist = [max_dist(z[k], K[k]) for k in range(lay.nz)]
    s = sum((a1[k] * dist[k] for k in range(lay.nz)), arb(0))
    return [arb((2 * s).upper()), arb(s.upper()), arb((arb(2).sqrt() * s).upper())]


def sign_checks(ev, z, K, info):
    """Test 2 at the exact Newton point z, transferred to the root z* in K. Raises StepFail if a region fails."""
    lay, R = ev.lay, ev.R
    rs, _, _ = lay.split(z)
    B = R
    n = DEGREE
    # perturbation from z to z* (lemma, envelopes on the transfer box hull(z, K))
    delta = transfer_deltas(lay, R, z, K)
    info["delta"] = [float(d) for d in delta]
    # Taylor models at 0, the rings and R
    centers = [arb(0)] + rs + [R]
    gams = ev.taylor_many(z, centers)
    iR = gams[-1][0]
    nodes = {}
    for c, g in zip(centers, gams):
        g = list(g)
        g[0] = g[0] - iR
        nodes[exact_key(c)] = g
    # near R
    M2 = M2_bound(R)
    dgR = nodes[exact_key(R)][1] - delta[1]
    if not dgR > 0:
        raise StepFail(f"g'(R) - delta_1 not > 0: {dgR.str(5)}")
    dR = arb(dgR.lower()) / M2 * arb("0.9")
    info["deltaR"] = float(dR)
    # near 0 and around the rings
    pts = [arb(0)] + rs + [R]
    regions = []                                           # (lo, hi) exact, g < 0 there except at the support
    if lay.z0:
        right = pts[1]
        smax = _dyadic_down(min(float(REACH), 0.45 * float((right - 0).mid())))
        a = concavity(nodes[exact_key(arb(0))], smax, delta[2], B, n, +1)
        if a is None:
            raise StepFail("no concavity near 0")
        regions.append((arb(0), a))
        info["delta0"] = float(a)
    conc = []
    for k in range(lay.n):
        c, gam = pts[k + 1], nodes[exact_key(pts[k + 1])]
        aR = concavity(gam, _dyadic_down(min(float(REACH), 0.45 * float((pts[k + 2] - c).mid()))), delta[2], B, n, +1)
        aL = concavity(gam, _dyadic_down(min(float(REACH), 0.45 * float((c - pts[k]).mid()))), delta[2], B, n, -1)
        if aR is None or aL is None:
            raise StepFail(f"no local concavity around r_{k + 1}")
        conc.append((float(aL), float(aR)))
        regions.append((c - aL, c + aR))
    info["concavity"] = conc
    # the radii of z* stay inside their concavity regions (g*(r_k*) = g*'(r_k*) = 0 there)
    for k in range(lay.n):
        lo, hi = regions[k + int(lay.z0)]
        require(K[k].lower() > lo.lower() and K[k].upper() < hi.upper(), f"r_{k + 1} of K inside its concavity region")
    # near R: [Rlo, R) with Rlo >= R - dR on the grid 2^-20
    q = 2 ** 20
    Rlo = arb(math.ceil(float(arb((R - dR).upper())) * q)) / q
    require(R - dR <= Rlo and Rlo < R, "near-R region not empty")
    # bridges: [0, first region] if there is no mass at 0, then the gaps between consecutive regions
    bounds = regions + [(Rlo, R)]
    gaps = ([] if lay.z0 else [(arb(0), bounds[0][0])]) + [(bounds[j][1], bounds[j + 1][0])
                                                          for j in range(len(bounds) - 1)]
    segs = [(a_, b_) for a_, b_ in gaps if a_ < b_]
    info["segments"] = [[float(a_), float(b_)] for a_, b_ in segs]
    info["skipped"] = len(gaps) - len(segs)
    info.update(bridge_cells(ev, z, segs, nodes, iR, delta[0], B, n))


def bridge_cells(ev, z, segs, nodes, iR, delta0, B, n):
    """Cells covering the segments, accepted when the upper bound of g (Taylor models at both ends, half_bound) plus
    delta0 is negative; split at the midpoint otherwise, down to HMIN."""
    cells = []
    todo = []
    for a, b in segs:
        grid = [a] + [H0 * k for k in range(int(float(a / H0)) + 1, int(float(b / H0)) + 1) if a < H0 * k < b] + [b]
        cells += [(grid[j], grid[j + 1]) for j in range(len(grid) - 1)]
        todo += [c for c in grid if exact_key(c) not in nodes]
    ncells, rounds = 0, 0
    worst = None
    while cells:
        rounds += 1
        todo = list({exact_key(c): c for c in todo if exact_key(c) not in nodes}.values())
        if todo:
            for c, g in zip(todo, ev.taylor_many(z, todo)):
                g = list(g)
                g[0] = g[0] - iR
                nodes[exact_key(c)] = g
        todo, nxt = [], []
        for a, b in cells:
            m = arb(((a + b) / 2).mid())
            require(a < m < b, "split point inside the cell")
            ua = half_bound(nodes[exact_key(a)], arb(0), m - a, B, n)
            ub = half_bound(nodes[exact_key(b)], m - b, arb(0), B, n)
            u = ua if ua > ub else ub
            if u + delta0 < 0:
                worst = u if worst is None or u > worst else worst
                ncells += 1
                continue
            if not (b - a > HMIN):
                raise StepFail(f"bridge cell [{a.str(12)}, {b.str(12)}] below HMIN with bound {u.str(5)}")
            todo.append(m)
            nxt += [(a, m), (m, b)]
        cells = nxt
    return {"cells": ncells, "rounds": rounds, "nodes": len(nodes),
            "worst_cell_bound": None if worst is None else float(worst)}


# --- one record ---------------------------------------------------------------------------------------------------
def certify_record(rec, pool, prec):
    t0 = time.perf_counter()
    ctx.prec = prec
    lay = Layout(rec["n"], rec["z0"])
    R = arb(rec["R"])
    ev = Evaluator(lay, R, pool)
    K, z, info = solve(ev, [arb(v) for v in rec["guess"]])
    if lay.nz:
        require(lay.admissible(R, K), "K admissible")
    info.update({"index": rec["index"], "SNRdb": rec["SNRdb"], "R": float(R), "R_exact": exact_interval(R),
                 "n": lay.n, "z0": int(lay.z0), "rings": lay.rings, "prec": prec,
                 "K_iv": [exact_interval(x) for x in K], "z_center": [exact_interval(x) for x in z],
                 "z_mid": [float(x) for x in z]})
    sign_checks(ev, z, K, info)
    info["time"] = time.perf_counter() - t0
    return info


def load_records(path=INPUTS):
    d = json.load(open(path))
    out = []
    for idx, r in enumerate(d["inputs"]):
        xs, ms, m0 = r["xs"], r["ms"], r["m0"]
        require(len(xs) == len(ms), f"input {idx}: as many radii as masses")
        out.append({"index": idx, "SNRdb": r["SNRdb"], "R": float(r["R"]), "n": len(xs), "z0": m0 is not None,
                    "guess": [float(v) for v in xs] + [float(v) for v in ms] + ([float(m0)] if m0 is not None else []),
                    "newton_ok": r.get("newton_ok"), "table_ok": r.get("table_ok")})
    return out


def main(only=None, workers=8, precs=(128, 192), tag="", plan_only=False):
    recs = load_records()
    if only is not None:
        sel = set(only)
        recs = [r for r in recs if r["index"] in sel]
        require(len(recs) == len(sel), f"unknown record indices in {sorted(sel)}")
    name = "pointwise_support_quad" + ("_plan" if plan_only else "") + tag
    run = RunLog(name, SOURCES, precs[0],
                 extra={"workers": workers, "precs": list(precs), "inputs": os.path.relpath(INPUTS, HERE),
                        "inputs_sha256": _sha(INPUTS), "degree": DEGREE,
                        "only": None if only is None else sorted(only)})
    ok, summary = False, {"records": len(recs)}
    try:
        T0 = time.perf_counter()
        run.say(f"{len(recs)} records from {os.path.basename(INPUTS)}, precisions {list(precs)}, {workers} workers")
        if plan_only:
            for r in recs:
                run.say(f"  record {r['index']:2d} SNR {r['SNRdb']} dB R {r['R']!r}: {r['n']} inner rings"
                        f"{' and a mass at 0' if r['z0'] else ''}, {2 * r['n'] + int(r['z0'])} unknowns")
            return run.finish(True, summary)
        failed = []
        with Pool(workers) as pool:                       # the workers set their precision per task
            for r in recs:
                tried, res = [], None
                for prec in precs:
                    try:
                        res = certify_record(r, pool, prec)
                        break
                    except (StepFail, CertError, ZeroDivisionError, ValueError) as e:
                        tried.append({"prec": prec, "error": f"{type(e).__name__}: {e}"})
                if res is not None:
                    res.update(status="proved", tried=tried)
                    run.say(f"  record {r['index']:2d} SNR {r['SNRdb']} dB: {res['rings']} rings proved at "
                            f"{res['prec']} bits, {res['cells']} cells, {res['nodes']} nodes, {res['time']:.0f} s")
                else:
                    res = {"index": r["index"], "SNRdb": r["SNRdb"], "R": r["R"], "status": "failed", "tried": tried}
                    failed.append(r["index"])
                    run.say(f"  record {r['index']:2d} SNR {r['SNRdb']} dB: FAILED {tried}")
                run.add_steps([res])
        summary.update(proved=len(recs) - len(failed), failed=failed)
        run.say(f"\n{len(recs) - len(failed)} of {len(recs)} records proved"
                + (f"; failed: {failed}" if failed else "") + f"; {time.perf_counter() - T0:.0f} s")
        require(not failed, "some records failed (the proved ones are valid on their own, see the step file)")
        ok = True
    except CertError as e:
        run.say(f"CERTIFICATION INCOMPLETE: {e}")
    except BaseException as e:
        run.abort(e)
        raise
    return run.finish(ok, summary)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prec", type=lambda s: tuple(int(x) for x in s.split(",")), default=(128, 192))
    ap.add_argument("--tag", default="")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    sys.exit(0 if main(a.only, a.workers, a.prec, a.tag, a.plan) else 1)
