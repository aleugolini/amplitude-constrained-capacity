"""Checks of pointwise_support_quad.py that need no certification run (finite differences and quadrature).

  1. layout: E_assemble against E written out from RingMix (serial), and E small at the inputs (Newton points);
  2. envelopes: |d_theta Lambda(rho)| <= env1 and |d_uv Lambda(rho)| <= env2 at sampled rho, by central differences
     of Lambda = log S on a box around the input (every parameter, every pair);
  3. rms: the bound of sqrt(E_x[p(|Y|)^2]) against a quadrature of the Rice density at x = 0, R/2, R;
  4. lemma: |d_theta i(x)| <= a1_theta and |d_theta i'(x)| <= a1_theta (central differences of RingMix) at sampled x;
  5. second derivatives of E: |d_uv E_i| <= B2_i (central second differences), all diagonals and sampled pairs;
  6. Jacobian: central differences of E at a small step inside J^fd +- B2 h (the enclosure of the Krawczyk test at
     the box of radius 0);
  7. Taylor g'' bound: g''(c + s) from differences of RingMix.di below d2_upper on pieces around a ring;
  8. regressions of the review of 8cd663f: (R1) a displaced feasible parameter box K not containing z: the transfer bounds on
     hull(z, K) cover the actual change of g, g' (and the K-only bounds would not); (R2) a requested trial radius needing outward magnitude rounding:
     jac_box contains the derivative of an analytic quadratic at both ends of the represented ball; (R3) Taylor
     kernels at 128 then 192 bits in one process: rebuilt at 192 bits, and the 192-bit coefficients tighter.
Each check prints its worst ratio (value / bound, < 1 to pass). Exit status 1 if any check fails.
Run: nice -n 19 .venv/bin/python certify/verify_pointwise_support_quad.py [--workers 8] [--quick]
"""
import argparse
import os
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import acb, arb, ctx  # noqa: E402
from capacity_gap import pack, unpack  # noqa: E402
import pointwise_support_quad as Q  # noqa: E402

PREC = 128
FAIL = []


def report(name, worst, ok, extra=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: worst ratio {worst:.3e} {extra}", flush=True)
    if not ok:
        FAIL.append(name)


def setup(idx):
    rec = Q.load_records()[idx]
    lay = Q.Layout(rec["n"], rec["z0"])
    R = arb(rec["R"])
    z = Q.quantize([arb(v) for v in rec["guess"]], PREC)
    return rec, lay, R, z


def evals(pool, lay, R, z, kind, xs):
    """RingMix i or di at the points xs (None: R) for the input z, in parallel."""
    head = (kind, PREC, pack(R), lay.n, lay.z0, [pack(v) for v in z])
    return [unpack(v) for v in pool.map(Q.work, [head + (None if x is None else pack(x),) for x in xs])]


# --- 1 -----------------------------------------------------------------------------------------------------------------
def check_layout(pool, idx):
    rec, lay, R, z = setup(idx)
    ev = Q.Evaluator(lay, R, pool)
    E = ev.E(z)
    m = lay.mix(R, z)
    rs, _, _ = lay.split(z)
    iR = m.i(R)
    D = [m.i(r) - iR for r in rs] + [m.di(r) for r in rs] + ([m.i(arb(0)) - iR] if lay.z0 else [])
    ok = len(E) == lay.nz and all(a.overlaps(b) for a, b in zip(E, D))
    report(f"layout, record {idx} ({lay.nz} unknowns)", max([float(abs(e).upper()) for e in E], default=0.0), ok,
           "(ratio: max |E| at the input)")
    big = max([float(abs(e).upper()) for e in E], default=0.0)
    if big > 1e-10:
        FAIL.append(f"E at the input of record {idx} not small: {big:.2e}")
        print(f"  FAIL E at the input of record {idx}: {big:.2e}")


# --- 2 -----------------------------------------------------------------------------------------------------------------
def Lam(lay, R, th, rho):
    """Lambda = log S at rho for the parameter vector th (balls allowed)."""
    rs, ms, p0 = lay.split(th)
    w = lay.w(th)
    S = p0 + sum(((m * (-r * r / 2).exp() * acb(r * rho).bessel_i(0).real) for r, m in zip(rs, ms)), arb(0))
    S = S + w * (-R * R / 2).exp() * acb(R * rho).bessel_i(0).real
    return S.log()


def peval(poly, x):
    v = arb(0)
    for c in reversed(poly):
        v = v * x + c
    return v


def check_envelopes(idx, nrho=12, box_rel=0.05):
    rec, lay, R, z = setup(idx)
    if lay.nz == 0:
        return
    ctx.prec = 256
    # a box around the input: radii +- box_rel of the gap to the neighbors / masses +- box_rel of their value
    rad = []
    rs, ms, p0 = lay.split(z)
    for k, r in enumerate(rs):
        left = rs[k - 1] if k else arb(0)
        right = rs[k + 1] if k + 1 < len(rs) else R
        rad.append(arb(box_rel * float(min(r - left, right - r))))
    rad += [arb(box_rel * float(m)) for m in ms] + ([arb(box_rel * float(p0))] if lay.z0 else [])
    box = [arb(v.mid(), r) for v, r in zip(z, rad)]
    env1, env2 = Q.envelopes(lay, R, box)
    rng = random.Random(idx)
    h = arb(2) ** -60
    worst1 = worst2 = 0.0
    for _ in range(4):                                 # sampled parameter points of the box
        th = [arb(v.mid()) + r * arb(rng.uniform(-1, 1)) for v, r in zip(z, rad)]
        for j in range(nrho):
            rho = arb(rng.uniform(0, float(R) + 6)) if j else arb(0)
            L0 = Lam(lay, R, th, rho)
            for u in range(lay.nz):
                e = [h if l == u else 0 for l in range(lay.nz)]
                Lp = Lam(lay, R, [a + b for a, b in zip(th, e)], rho)
                Lm = Lam(lay, R, [a - b for a, b in zip(th, e)], rho)
                d1 = (Lp - Lm) / (2 * h)
                worst1 = max(worst1, float(abs(d1).upper() / peval(env1[u], rho).lower()))
                d2 = (Lp - 2 * L0 + Lm) / (h * h)
                worst2 = max(worst2, float(abs(d2).upper() / peval(env2(u, u), rho).lower()))
                for v in range(u + 1, lay.nz):
                    f = [h if l == v else 0 for l in range(lay.nz)]
                    vals = [Lam(lay, R, [a + s1 * b + s2 * c for a, b, c in zip(th, e, f)], rho)
                            for s1, s2 in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
                    d2 = (vals[0] - vals[1] - vals[2] + vals[3]) / (4 * h * h)
                    worst2 = max(worst2, float(abs(d2).upper() / peval(env2(u, v), rho).lower()))
    ctx.prec = PREC
    report(f"envelopes d_theta Lambda, record {idx}", worst1, worst1 < 1)
    report(f"envelopes d_uv Lambda, record {idx}", worst2, worst2 < 1)


# --- 3 -----------------------------------------------------------------------------------------------------------------
def rice_moment(x, poly):
    """E_x[p(|Y|)^2] by quadrature of the Rice density on [0, x + 16] (the rest is below e^-128 p^2)."""
    x = arb(x)

    def f(rho, an):
        q = sum((acb(c) * rho ** k for k, c in enumerate(poly)), acb(0))
        return q * q * rho * (-(rho - x) ** 2 / 2).exp() * (x * rho).bessel_i(0, scaled=True) if x > 0 else \
            q * q * rho * (-rho * rho / 2).exp()
    return acb.integral(f, 0, x + 16).real


def check_rms(idx):
    rec, lay, R, z = setup(idx)
    if lay.nz == 0:
        return
    env1, env2 = Q.envelopes(lay, R, [arb(v) for v in z])
    polys = list(env1) + [env2(u, v) for u in range(lay.nz) for v in range(u, lay.nz)]
    worst, ok = 0.0, True
    for p in polys:
        b = Q.rms(R, p)
        for x in (arb(0), R / 2, R):
            v = rice_moment(x, p).sqrt()
            ok = ok and bool(v.lower() <= b.upper())      # equality for constant p (the mass parameters)
            worst = max(worst, float(v.mid() / b.mid()))
    report(f"rms bound, record {idx} ({len(polys)} polynomials, x = 0, R/2, R)", worst, ok,
           "(ratio of midpoints; 1 for constant envelopes, where the bound is exact)")


# --- 4 -----------------------------------------------------------------------------------------------------------------
def check_lemma(pool, idx, nx=5):
    rec, lay, R, z = setup(idx)
    if lay.nz == 0:
        return
    a1, _, _ = Q.bounds_A(lay, R, [v + arb(0, arb(2) ** -30) for v in z])
    rng = random.Random(100 + idx)
    xs = [arb(rng.uniform(0, float(R))) for _ in range(nx)] + [None]
    h = arb(2) ** -30
    worst = 0.0
    for u in range(lay.nz):
        zp = [v + (h if l == u else 0) for l, v in enumerate(z)]
        zm = [v - (h if l == u else 0) for l, v in enumerate(z)]
        for kind in ("i", "di"):
            vp, vm = evals(pool, lay, R, zp, kind, xs), evals(pool, lay, R, zm, kind, xs)
            for a, b in zip(vp, vm):
                worst = max(worst, float(abs((a - b) / (2 * h)).upper() / a1[u].lower()))
    report(f"lemma |d_theta i|, |d_theta i'| <= a1, record {idx} ({lay.nz} parameters, {len(xs)} points)", worst,
           worst < 1)


# --- 5 -----------------------------------------------------------------------------------------------------------------
def check_second(pool, idx, npairs=10):
    rec, lay, R, z = setup(idx)
    if lay.nz == 0:
        return
    ev = Q.Evaluator(lay, R, pool)
    h = arb(2) ** -20
    B2 = Q.bounds_B2(lay, R, [v + arb(0, 4 * h) for v in z])
    rng = random.Random(200 + idx)
    pairs = [(u, u) for u in range(lay.nz)]
    off = [(u, v) for u in range(lay.nz) for v in range(u + 1, lay.nz)]
    rng.shuffle(off)
    pairs += off[:npairs]
    pts = []
    for u, v in pairs:
        for s1, s2 in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            pts.append([x + (s1 * h if l == u else 0) + (s2 * h if l == v else 0) for l, x in enumerate(z)])
    Es = ev.E_many(pts)
    worst = [0.0] * lay.nz
    for j, (u, v) in enumerate(pairs):
        e = Es[4 * j:4 * j + 4]
        for i in range(lay.nz):
            d2 = (e[0][i] - e[1][i] - e[2][i] + e[3][i]) / (4 * h * h)
            worst[i] = max(worst[i], float(abs(d2).upper() / B2[i].lower()))
    w = max(worst)
    report(f"second derivatives of E <= B2, record {idx} ({len(pairs)} pairs)", w, w < 1,
           f"(per row kind: i {max(worst[:lay.n], default=0):.1e}, i' {max(worst[lay.n:2 * lay.n], default=0):.1e}"
           + (f", origin {worst[-1]:.1e})" if lay.z0 else ")"))


# --- 6 -----------------------------------------------------------------------------------------------------------------
def check_jacobian(pool, idx):
    rec, lay, R, z = setup(idx)
    if lay.nz == 0:
        return
    ev = Q.Evaluator(lay, R, pool)
    E0 = ev.E(z)
    err = max(float(arb(v.rad())) for v in E0)
    B2 = Q.bounds_B2(lay, R, [v + arb(0, arb(2) ** -40) for v in z])
    hk = Q.fd_step(err, max(B2), PREC)
    h = arb(2) ** -hk
    J = Q.jac_fd(ev, z, E0, h)
    # reference: central differences at the step 2^-(hk + 8)
    g = arb(2) ** -(hk + 8)
    Ep = ev.E_many([[x + (g if l == j else 0) for l, x in enumerate(z)] for j in range(lay.nz)])
    Em = ev.E_many([[x - (g if l == j else 0) for l, x in enumerate(z)] for j in range(lay.nz)])
    worst, ok = 0.0, True
    for i in range(lay.nz):
        for j in range(lay.nz):
            Jc = (Ep[j][i] - Em[j][i]) / (2 * g)
            JB = J[i][j] + arb(0, arb((B2[i] * h).upper()))
            ok = ok and JB.contains(arb(Jc.mid()))
            worst = max(worst, float(abs(Jc.mid() - J[i][j].mid()) / JB.rad()) if JB.rad() > 0 else 0.0)
    report(f"Jacobian enclosure J^fd +- B2 h, record {idx} (h = 2^-{hk})", worst, ok and worst < 1,
           f"(half-width {float(max(B2)) * float(h):.1e})")


# --- 7 -----------------------------------------------------------------------------------------------------------------
def check_taylor_d2(pool, idx, k=0, npts=8):
    rec, lay, R, z = setup(idx)
    if lay.n == 0:
        return
    ev = Q.Evaluator(lay, R, pool)
    rs, _, _ = lay.split(z)
    c = rs[k]
    gam = ev.taylor_many(z, [c])[0]
    a = arb(1) / 16
    e = arb(2) ** -24
    worst, ok = -float("inf"), True
    for s0, s1 in ((arb(0), a), (-a, arb(0))):
        bound = Q.d2_upper(gam, s0, s1, R, Q.DEGREE)
        ss = [s0 + (s1 - s0) * j / (npts - 1) for j in range(npts)]
        xs = [arb((c + s).mid()) for s in ss]
        dp = evals(pool, lay, R, z, "di", [x + e for x in xs])
        dm = evals(pool, lay, R, z, "di", [x - e for x in xs])
        for p_, m_ in zip(dp, dm):
            g2 = (p_ - m_) / (2 * e)
            ok = ok and bool(g2 < bound + arb("1e-10"))
            worst = max(worst, float(g2.mid() - bound.mid()))
    report(f"Taylor g'' bound around r_{k + 1}, record {idx}", worst + 1, ok,
           f"(ratio: 1 + max(g'' - bound) = 1 {worst:+.2e})")


def check_regressions(idx_small=12):
    # R1: R = 10, no inner ring, mass at 0 only; z.p0 = 2^-10, K = [0.5 +- 2^-20] (displaced, z not in K)
    ctx.prec = PREC
    lay = Q.Layout(0, True)
    R = arb(10)
    z = [arb(2) ** -10]
    K = [arb(arb(1) / 2, arb(2) ** -20)]
    T = Q.transfer_box(z, K)
    ok_box = T[0].contains(z[0]) and T[0].contains(K[0])
    d = Q.transfer_deltas(lay, R, z, K)
    m0, worst, ok = lay.mix(R, z), 0.0, ok_box
    g0 = m0.i(arb(0)) - m0.i(R)
    for p in (arb(K[0].lower()), arb(1) / 2, arb(K[0].upper())):
        m1 = lay.mix(R, [p])
        ch0 = abs((m1.i(arb(0)) - m1.i(R)) - g0)
        ok = ok and bool(ch0 < d[0])
        worst = max(worst, float(ch0.upper() / d[0].lower()))
        for x in (arb(1), arb(5)):
            ch1 = abs(m1.di(x) - m0.di(x))
            ok = ok and bool(ch1 < d[1])
            worst = max(worst, float(ch1.upper() / d[1].lower()))
    a1K = Q.bounds_A(lay, R, K)[0]
    dK = 2 * a1K[0] * Q.max_dist(z[0], K[0])
    ch = abs((lay.mix(R, [arb(1) / 2]).i(arb(0)) - lay.mix(R, [arb(1) / 2]).i(R)) - g0)
    report("R1 displaced K: deltas on hull(z, K) cover the change of g, g'", worst, ok,
           f"(K-only delta_0 {float(dK.mid()):.4g} {'<' if dK < ch else 'not <'} change {float(ch.mid()):.4g}; "
           f"hull delta_0 {float(d[0].mid()):.4g})")
    # R2: E(t) = (t - z) + B2/2 (t - z)^2, Jfd = forward quotient 1 + B2 h/2, a requested radius
    # that Arb's radius format stores rounded outward
    z0, B2, h = arb(1) / 2, arb("33.9669851371978563"), arb(2) ** -60
    B2 = arb(B2.upper())
    Zb = [arb(z0, 0.01469307)]
    Jfd = [[1 + B2 * h / 2]]
    JB = Q.jac_box(Jfd, [B2], [z0], Zb, h)[0][0]
    ends = [1 + B2 * (arb(Zb[0].upper()) - z0), 1 + B2 * (arb(Zb[0].lower()) - z0)]
    ok = all(JB.contains(e) for e in ends)
    old = Jfd[0][0] + arb(0, arb((B2 * (arb(0.01469307) + h)).upper()))
    report("R2 represented radius: J^fd +- B2 (|Zb - z| + h) contains E' at both ends", 0.0 if ok else 2.0, ok,
           f"(represented radius - requested {float(arb(Zb[0].rad()) - arb(0.01469307)):.2e}; requested-radius "
           f"padding {'contains' if all(old.contains(e) for e in ends) else 'misses'} the upper end)")
    # R3: one process, Taylor work at 128 then 192 bits
    rec, lay, R, zs = setup(idx_small)
    k128 = Q.kernels(Q.DEGREE, 128)
    k192 = Q.kernels(Q.DEGREE, 192)
    r128, r192 = float(k128.invf[-1].rad()), float(k192.invf[-1].rad())
    ok = k128 is not k192 and r192 < 2.0 ** -150 < r128
    rads = []
    for prec in (128, 192):
        ctx.prec = prec
        zq = Q.quantize([arb(v) for v in rec["guess"]], prec)
        task = ("taylor", prec, pack(R), lay.n, lay.z0, [pack(v) for v in zq], pack(zq[0]), Q.DEGREE)
        g = [unpack(v) for v in Q.work(task)]
        rads.append(max(float(v.rad()) for v in g))
    ctx.prec = PREC
    ok = ok and rads[1] < rads[0] * 2.0 ** -40
    report(f"R3 kernels by precision (record {idx_small})", rads[1] / rads[0], ok,
           f"(1/{Q.DEGREE}! radius {r128:.1e} at 128, {r192:.1e} at 192 bits; Taylor radii {rads[0]:.1e}, "
           f"{rads[1]:.1e})")


def main(workers, quick):
    ctx.prec = PREC
    t0 = time.time()
    small, mid_, big = (12, 20) if quick else (12, 20, 32), (20,) if quick else (20, 32), 43
    with Pool(workers) as pool:
        print("1. layout", flush=True)
        for idx in (4, 12, 20) + (() if quick else (32,)):
            check_layout(pool, idx)
        print("2. envelopes", flush=True)
        for idx in small:
            check_envelopes(idx, nrho=6 if quick else 12)
        print("3. rms", flush=True)
        for idx in small + (big,):
            check_rms(idx)
        print("4. lemma", flush=True)
        for idx in mid_:
            check_lemma(pool, idx, nx=3 if quick else 5)
        print("5. second derivatives", flush=True)
        for idx in mid_:
            check_second(pool, idx, npairs=4 if quick else 10)
        print("6. Jacobian", flush=True)
        for idx in mid_:
            check_jacobian(pool, idx)
        print("7. Taylor g''", flush=True)
        for idx in mid_:
            check_taylor_d2(pool, idx)
    print("8. regressions (review of 8cd663f)", flush=True)
    check_regressions()
    print(f"\n{len(FAIL)} failed checks{': ' + '; '.join(FAIL) if FAIL else ''}; {time.time() - t0:.0f} s")
    return 1 if FAIL else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    sys.exit(main(a.workers, a.quick))
