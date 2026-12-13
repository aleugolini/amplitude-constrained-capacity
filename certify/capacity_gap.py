"""Certified enclosures of the capacity of the amplitude-constrained real (P1) and peak-limited quadrature (P2)
Gaussian channels at given amplitudes, from floating-point inputs. DRAFT FOR REVIEW: not run.

For any input P (here a floating-point solution of the KKT conditions, taken as exact binary64 numbers), the
capacity satisfies
    I(P) <= C <= max_{|x| <= A} D(W(.|x) || f_P) = I(P) + max_{[0, A]} g,   g = i - I(P),
(the upper bound is the information radius bound with the output density f_P), where i(x) = D(W(.|x) || f_P) is
even (real channel, P symmetric) or radial (quadrature channel). No property of P is assumed beyond feasibility:
an inaccurate P gives a larger gap, not a wrong claim. The certificate encloses I(P) and proves
max_{[0, A]} g <= eps by Taylor models, so that C is in [I(P), I(P) + eps] for each input.

Taylor models. At a node c, g(c + s) = sum_{k <= n} gamma_k s^k + R_n(s), with the coefficients gamma_k enclosed by
rigorous integrals (kkt_arb-style Gaussian integrals for the real channel, ring_mix_arb.RingMix.taylor for the
quadrature channel), and the remainder bounded through the posterior variance. For k >= 2, along the direction e of
x (the real line, or the radius),
    g^(k)(x) = 1{k = 2} - E_x[V(Y) He_{k-2}(Z_e)],   V(y) = Var(e.X | Y = y),  Z_e = e.(Y - x) ~ N(0, 1),
(Gaussian integration by parts of g'' = 1 - E_x[V]), with 0 <= V <= B^2, B = A (the input lies in [-B, B] along
e). By Cauchy-Schwarz, |g^(k)(x)| <= sqrt(E_x[V^2]) sqrt((k-2)!) <= B sqrt(E_x[V]) sqrt((k-2)!) for k >= 3, and,
with k = 3, the function sqrt(E_x[V]) = sqrt(1 - g''(x)) is B/2-Lipschitz (|d E_x[V]/dx| <= B sqrt(E_x[V])), so
that on |x - c| <= h
    |g^(n+1)(x)| <= B (sqrt(1 - g''(c)) + B h/2) sqrt((n-1)!),   n >= 2,
and |R_n(s)| <= B (sqrt(1 - g''(c)) + B |s|/2) sqrt((n-1)!) |s|^(n+1)/(n+1)!.

Cells. [0, A] is covered by cells [a, b] with exact dyadic ends. Each cell is split at an exact point m near its
midpoint: [a, m] is bounded with the Taylor model at a and [m, b] with the one at b; the polynomial part is bounded
from above by Horner's scheme on NPIECES subintervals (ball arithmetic). A cell is accepted when both bounds are at
most TOL; otherwise its point m becomes a node and the cell is split, down to a width HMIN, below which the input
fails. eps is the largest bound of the accepted cells.

Inputs: runs/gapcert_20261204/inputs_{real,quad}.json (export_inputs.m; their SHA-256 is recorded). Output:
certify/capacity_gap_{real,quad}[_tag].txt and _steps.json (certio.RunLog), one record per input with the exact
amplitude, the enclosure of I(P), eps and the counts.

Run: .venv/bin/python certify/capacity_gap.py real|quad [--workers N] [--tol 1e-12] [--degree 9] [--prec 96]
     [--only i,j,...] [--tag name]
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, getcontext
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import acb, arb, ctx  # noqa: E402
from certio import RunLog, CertError, require, exit_status, exact_interval  # noqa: E402
from kkt_arb import GaussMix, L_default, integrate  # noqa: E402
from quadrature_two_point import _M  # noqa: E402
from ring_mix_arb import RingMix, TaylorKernels, hermite_coeffs  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = {"real": os.path.join(HERE, "..", "runs", "gapcert_20261204", "inputs_real.json"),
          "quad": os.path.join(HERE, "..", "runs", "gapcert_20261204", "inputs_quad.json")}
SOURCES = ["capacity_gap.py", "ring_mix_arb.py", "kkt_arb.py", "quadrature_two_point.py", "quadrature_two_ring.py",
           "certio.py"]
NPIECES = 32
H0 = arb(1) / 4                    # initial node spacing
HMIN = arb(2) ** -14               # smallest cell width


# --- exact transport of balls between processes ----------------------------------------------------------
def pack(x):
    x = arb(x)
    m, e = arb(x.mid()).man_exp()
    rm, re = arb(x.rad()).man_exp()
    return [int(m), int(e), int(rm), int(re)]


def unpack(t):
    m, e, rm, re = t
    return arb(m) * arb(2) ** e + arb(0, arb(rm) * arb(2) ** re)


def exact_key(x):
    x = arb(x)
    require(x.rad().is_zero(), "nodes are exact points")
    m, e = x.man_exp()
    return (int(m), int(e))


# --- real channel: Taylor coefficients of i ----------------------------------------------------------------
class ScalarTaylor:
    """The symmetric input with points +-x_k (mass m_k/2 each), an optional mass m0 at 0 and +-A (mass w/2 each),
    w = 1 - m0 - sum m_k, all exact. taylor(c, n) encloses gamma_k with i(c + s) = sum gamma_k s^k + O(s^(n+1)):
    i^(k)(c) = -int He_k(t) phi(t) log f(c + t) dt - h(Z) 1{k = 0} (integration by parts), t in [-L, L], with the
    tail |log f(y)| <= log(2 pi)/2 + (|y| + A)^2/2 (phi(|y| + A) <= f <= phi(0)) and |y| <= |t| + A."""

    def __init__(self, A, xs, ms, m0):
        self.A = arb(A)
        require(len(xs) == len(ms), "as many inner points as masses")
        xs = [arb(x) for x in xs]
        ms = [arb(m) for m in ms]
        m0 = None if m0 is None else arb(m0)
        for v in [self.A] + xs + ms + ([m0] if m0 is not None else []):
            require(v.is_finite() and v.rad().is_zero(), "exact parameters")
        require(m0 is None or m0 >= 0, "nonnegative mass at the origin")
        prev = arb(0)
        for x, m in zip(xs, ms):
            require(x > prev and m > 0, "inner points increase and have positive masses")
            prev = x
        require(prev < self.A, "inner points below A")
        w = 1 - sum(ms, arb(0)) - (m0 if m0 is not None else 0)
        require(w.rad().is_zero() and w > 0, "outer mass exact and positive")
        pts = [-self.A] + [-x for x in reversed(xs)] + ([arb(0)] if m0 is not None else []) + xs + [self.A]
        prb = [w / 2] + [m / 2 for m in reversed(ms)] + ([m0] if m0 is not None else []) + [m / 2 for m in ms] + [w / 2]
        self.pts, self.prb = pts, prb
        self.support = (([arb(0)] if m0 is not None else []) + xs + [self.A],
                        ([m0] if m0 is not None else []) + ms + [w])
        self.L = L_default()
        self.H = hermite_coeffs(1)
        self.c0 = (2 * arb.pi()).log() / 2
        self.h = (2 * arb.pi() * arb(1).exp()).log() / 2

    def mix(self):
        return GaussMix(self.pts, self.prb, self.A)

    def taylor(self, c, n):
        c = arb(c)
        require(c.rad().is_zero() and c >= 0 and c <= self.A, "center in [0, A], exact")
        O = [acb(c - x) for x in self.pts]
        P = [acb(p) for p in self.prb]
        cphi = 1 / (2 * arb.pi()).sqrt()
        cc = acb(cphi)
        L, A = arb(self.L), self.A
        if len(self.H) <= n:
            self.H = hermite_coeffs(n)                 # any degree (review R3)
        out = []
        for k in range(n + 1):
            he = self.H[k]
            fk = arb(math.factorial(k))

            def f(t, analytic, he=he):
                s = sum(pj * (-(t + oj) ** 2 / 2).exp() for pj, oj in zip(P, O))
                hv = acb(0)
                for i, hc in enumerate(he):
                    if hc:
                        hv = hv + hc * t ** i
                return hv * cc * (-t * t / 2).exp() * (cc * s).log(analytic=analytic)

            v = integrate(f, -L, L)
            # tail: 2 sum_m coef_m int_L^inf t^m phi(t) dt, coef of |He_k|(t) (c0 + 2A^2 + 2A t + t^2/2)
            q = [self.c0 + 2 * A * A, 2 * A, arb(1) / 2]
            poly = [arb(0)] * (len(he) + 2)
            for i, hc in enumerate(he):
                for j, qc in enumerate(q):
                    poly[i + j] = poly[i + j] + abs(hc) * qc
            T = 2 * cphi * sum((p * _M(m, L) for m, p in enumerate(poly)), arb(0))
            g = -v - (self.h if k == 0 else 0) + arb(0, T.abs_upper())
            out.append(g / fk)
        return out

    def info(self, x):
        return self.mix().i(arb(x))


# --- the two channels behind one interface ------------------------------------------------------------------
def build(channel, rec):
    """The input of a record; an infeasible record is a CertError (a per-input failure)."""
    try:
        if channel == "real":
            return ScalarTaylor(rec["A"], rec["xs"], rec["ms"], rec["m0"])
        return RingMix(rec["R"], rec["xs"], rec["ms"], rec["m0"])
    except ValueError as e:
        raise CertError(f"infeasible input: {e}")


def domain(channel, obj):
    return obj.A if channel == "real" else obj.R


def support(channel, obj):
    if channel == "real":
        return obj.support
    pts = ([arb(0)] if obj.p0 > 0 else []) + obj.radii + [obj.R]
    prb = ([obj.p0] if obj.p0 > 0 else []) + obj.masses + [obj.w]
    return pts, prb


_TK = {}


def _init(prec):
    ctx.prec = prec


def work(task):
    """One node: ('taylor', channel, rec, c, n) -> packed gammas; ('info', channel, rec, x) -> packed i(x)."""
    kind, channel, rec = task[0], task[1], task[2]
    obj = build(channel, rec)
    if kind == "info":
        x = unpack(task[3])
        v = obj.info(x) if channel == "real" else obj.i(x)
        return pack(v)
    c, n = unpack(task[3]), task[4]
    if channel == "real":
        g = obj.taylor(c, n)
    else:
        if n not in _TK:
            _TK[n] = TaylorKernels(n)
        g = obj.taylor(c, n, _TK[n])
    return [pack(v) for v in g]


# --- the cell bound -------------------------------------------------------------------------------------------
def horner(gam, S):
    v = arb(gam[-1])
    for gk in reversed(gam[:-1]):
        v = v * S + gk
    return v


def cover(lo, hi):
    """A ball containing [lo, hi] (lo, hi balls): exact center m, radius r >= m - lo and r >= hi - m, rounded up
    (review R1 of 2026-12-04: no further widening, which made the pieces reach past the end of a half-cell)."""
    a, b = arb(arb(lo).lower()), arb(arb(hi).upper())
    m = arb(((a + b) / 2).mid())
    r = arb((m - a).upper())
    rb = arb((b - m).upper())
    r = rb if rb > r else r
    return m + arb(0, r)


def poly_upper(gam, lo, hi):
    """Upper bound of P(s) = sum gam_k s^k on [lo, hi]. If the enclosure of P' on the piece has a strict sign, P is
    monotone there and its maximum is the value at the corresponding end (evaluated at that end, a point or a
    ball containing it); otherwise Horner on a ball containing the piece (review suggestion B)."""
    S = cover(lo, hi)
    dgam = [k * gam[k] for k in range(1, len(gam))]
    d = horner(dgam, S) if dgam else arb(0)
    if d > 0:
        return arb(horner(gam, hi).upper())
    if d < 0:
        return arb(horner(gam, lo).upper())
    return arb(horner(gam, S).upper())


def half_bound(gam, s0, s1, B, n):
    """Upper bound of g(c + s) on s in [s0, s1] (exact ends, s0 < s1), gam = Taylor coefficients of g at c."""
    best = None
    for j in range(NPIECES):
        lo = s0 + (s1 - s0) * j / NPIECES
        hi = s0 + (s1 - s0) * (j + 1) / NPIECES
        if j == 0:
            lo = s0
        if j == NPIECES - 1:
            hi = s1
        u = poly_upper(gam, lo, hi)
        best = u if best is None or u > best else best
    smax = arb(max(abs(s0), abs(s1)).upper())
    one_m_g2 = 1 - 2 * gam[2]                      # 1 - g''(c) = E_c[V] >= 0
    sc = arb(max(arb(one_m_g2.upper()), arb(0))).sqrt()
    rem = B * (sc + B * smax / 2) * arb(math.factorial(n - 1)).sqrt() * smax ** (n + 1) / math.factorial(n + 1)
    return arb((best + rem).upper())


def certify_input(channel, rec, pool, n, tol, log):
    t0 = time.time()
    obj = build(channel, rec)
    D = domain(channel, obj)
    pts, prb = support(channel, obj)
    B = D
    # I(P) from the information density at the support points
    infos = pool.map(work, [("info", channel, rec, pack(x)) for x in pts])
    I = sum((p * unpack(v) for p, v in zip(prb, infos)), arb(0))
    require(I.is_finite(), "I(P) enclosed")
    # nodes: dyadic grid and the end point
    nodes = {}
    grid = []
    k = 0
    while H0 * k < D:
        grid.append(H0 * k)
        k += 1
    grid.append(D)
    todo = grid
    cells = [(grid[j], grid[j + 1]) for j in range(len(grid) - 1)]
    eps = arb(-1)
    ncells = 0
    rounds = 0
    while todo:
        rounds += 1
        res = pool.map(work, [("taylor", channel, rec, pack(c), n) for c in todo])
        for c, gl in zip(todo, res):
            gam = [unpack(v) for v in gl]
            gam[0] = gam[0] - I
            nodes[exact_key(c)] = gam
        todo, nxt = [], []
        for a, b in cells:
            m = arb(((a + b) / 2).mid())
            require(a < m < b, "split point inside the cell")
            ua = half_bound(nodes[exact_key(a)], arb(0), m - a, B, n)
            ub = half_bound(nodes[exact_key(b)], m - b, arb(0), B, n)
            u = ua if ua > ub else ub
            if u <= tol:
                eps = u if u > eps else eps
                ncells += 1
                continue
            if not (b - a > HMIN):
                raise CertError(f"cell [{a.str(12)}, {b.str(12)}] below HMIN with bound {u.str(5)}")
            todo.append(m)
            nxt += [(a, m), (m, b)]
        cells = nxt
        log.say(f"    round {rounds}: {len(nodes)} nodes, {ncells} cells accepted, {len(cells)} open")
    gmax0 = max(float(arb(g[0].upper())) for g in nodes.values())
    return {"I": I, "eps": eps, "nodes": len(nodes), "cells": ncells, "rounds": rounds, "gmax_nodes": gmax0,
            "time": time.time() - t0}


def fup(x):
    """A binary64 upper bound of the ball x."""
    hi = arb(arb(x).upper())
    v = float(hi)
    return v if arb(v) >= hi else math.nextafter(v, math.inf)


def fdown(x):
    """A binary64 lower bound of the ball x (review R2)."""
    lo = arb(arb(x).lower())
    v = float(lo)
    return v if arb(v) <= lo else math.nextafter(v, -math.inf)


def dec_out(v, places, up):
    """The binary64 v rounded outward (up or down) to the given number of decimal places, as a string."""
    q = Decimal(1).scaleb(-places)
    return str(Decimal(v).quantize(q, rounding=ROUND_CEILING if up else ROUND_FLOOR))


def dec_sci_up(v, digits=3):
    """v rounded up to the given number of significant digits, as a string (scientific notation)."""
    d = Decimal(v)
    if d == 0:
        return "0"
    e = d.adjusted() - digits + 1
    return str(d.quantize(Decimal(1).scaleb(e), rounding=ROUND_CEILING))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("channel", choices=["real", "quad"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tol", default="1e-12")
    ap.add_argument("--degree", type=int, default=9)
    ap.add_argument("--prec", type=int, default=96)
    ap.add_argument("--only", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    ctx.prec = a.prec
    getcontext().prec = 60
    require(a.degree >= 3, "degree >= 3 (the remainder bound needs n + 1 >= 3)")
    require(a.prec >= 64, "precision >= 64 bits")
    require(a.workers >= 1, "at least one worker")
    tol = arb(a.tol)
    require(tol.is_finite() and tol > 0, "finite positive tolerance")
    path = INPUTS[a.channel]
    raw = open(path, "rb").read()
    inputs = json.loads(raw)["inputs"]
    idx = [int(s) for s in a.only.split(",")] if a.only else list(range(len(inputs)))
    require(all(0 <= i < len(inputs) for i in idx) and len(set(idx)) == len(idx), "valid distinct indices")
    name = f"capacity_gap_{a.channel}" + (f"_{a.tag}" if a.tag else "")
    log = RunLog(name, SOURCES, a.prec, extra={
        "inputs_file": os.path.relpath(path, HERE), "inputs_sha256": hashlib.sha256(raw).hexdigest(),
        "tol_nats": a.tol, "degree": a.degree, "npieces": NPIECES, "h0": "1/4", "hmin": "2^-14",
        "indices": idx, "workers": a.workers})
    ok = True
    try:
        with Pool(a.workers, initializer=_init, initargs=(a.prec,)) as pool:
            for i in idx:
                rec = inputs[i]
                lab = f"A = {rec['A']}" if a.channel == "real" else f"P/N = {rec['SNRdb']} dB, R = {rec['R']}"
                log.say(f"input {i}: {lab}")
                try:
                    r = certify_input(a.channel, rec, pool, a.degree, tol, log)
                except CertError as e:
                    log.say(f"  FAILED: {e}")
                    log.step({"index": i, "status": "failed", "reason": str(e)})
                    ok = False
                    continue
                I, eps = r["I"], r["eps"]
                ln2 = arb(2).log()
                qlo = arb(I.lower()) / ln2                 # C >= I(P) >= I.lower
                qhi = (arb(I.upper()) + eps) / ln2         # C <= I(P) + eps
                lo_b, hi_b = fdown(qlo), fup(qhi)
                # outward conversions, checked (review R2): binary64 and the printed decimals
                require(arb(lo_b) <= arb(qlo.lower()) and arb(hi_b) >= arb(qhi.upper()), "outward binary64 ends")
                lo_s, hi_s = dec_out(lo_b, 15, False), dec_out(hi_b, 15, True)
                eps_s = dec_sci_up(fup(eps))
                require(arb(lo_s) <= arb(qlo.lower()) and arb(hi_s) >= arb(qhi.upper())
                        and arb(eps_s) >= arb(eps.upper()), "outward decimal ends")
                info = {"index": i, "status": "proved", "rec": rec,
                        "domain_exact": exact_interval(arb(rec["A"] if a.channel == "real" else rec["R"])),
                        "I_nats_exact": exact_interval(I), "eps_nats_upper": fup(eps), "eps_nats_str_up": eps_s,
                        "C_bits": [lo_b, hi_b], "C_bits_str": [lo_s, hi_s],
                        "nodes": r["nodes"], "cells": r["cells"], "rounds": r["rounds"],
                        "gmax_nodes_approx": r["gmax_nodes"], "time_s": round(r["time"], 1)}
                log.say(f"  proved: C in [{lo_s}, {hi_s}] bit (outward), eps <= {eps_s} nats, "
                        f"{r['nodes']} nodes, {r['time']:.0f} s")
                log.step(info)
    except BaseException as e:
        log.abort(e)
        raise
    nfail = sum(1 for s in log.steps if s.get("status") != "proved")
    log.finish(ok and nfail == 0, {"inputs": len(idx), "failed": nfail})
    exit_status(ok and nfail == 0)


if __name__ == "__main__":
    main()
