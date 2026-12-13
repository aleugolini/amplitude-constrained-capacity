"""Independent checks of the seven-point certificate (seven_point_continuation.py). Not part of the proof:
these tests can expose errors in the derivative formulas, in the tail bounds and in the bookkeeping, but
passing them does not prove the code correct. The bookkeeping of the run (tiling, start and switch links,
branch identity, A6 replay) is checked by verify_runs.py seven; this file checks the formulas.

1. Columns: every column of the derivative of (E1, ..., E5) in (A, a, b, q, p, p0), including the motion of
   the evaluation points, against central finite differences of E_vec at 128 bits, at branch points and at an
   admissible point off the branch (where g'(a), g'(b) != 0, so that every motion term is exercised).
2. Branch derivative: the derivative of the unknowns returned by z_point, in both modes, against central
   finite differences of z_point.
3. Derivatives along the branch: d i(x)/d(parameter) at fixed x through tot_dir and di_dir (used by the
   branch-and-bound), and dH/dA through tot_dir and d2g_dir (used near the origin and for A6), against finite
   differences along z_point; d3g and d4g at a few points against finite differences of d2g, and d5g (used by
   the mean-value form of g'''' near the origin) against finite differences of d4g at x != 0.
4. Tail bounds: enclosures on a short window (L = 2.5, 3, 4) must contain the accurate value on the default
   window; both must be finite (a failed integration returns an unbounded ball, which would contain anything).
   The ratio of the actual to the bounded tail is printed for information only.
5. Steps (only if the step file exists): point solutions at the ends and at the midpoint of sampled steps lie
   in the A- and p0-ranges stored in the step file, and g < 0 off the support on a fine grid (floating point).

Checks 1-4 do not need a run: they use points of the branch from the floating-point exploration
(seven_point_explore_results.txt), solved again here.

Run: .venv/bin/python certify/verify_seven_point.py [--quick]   (--quick: the step file of the quick run)
"""
import hashlib
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import arb, ctx  # noqa: E402
from kkt_arb import GaussMix  # noqa: E402
import seven_point_continuation as S  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []
NAMES = ["A", "a", "b", "q", "p", "p0"]

# points of the branch (seven_point_explore_results.txt, A then a, b, q, p, p0), refined by z_point in mode A;
# and one point of the p0-phase, from the certified six-point input at A5
A_POINTS = [("6.0648", ("3.33385", "1.11978", "0.29491", "0.25670", "0.01407")),
            ("6.5048", ("3.79510", "1.70027", "0.27357", "0.22128", "0.09375")),
            ("6.9648", ("4.24044", "2.03896", "0.26378", "0.23322", "0.11249"))]
P_POINT = ("0.001", S.Z_A5)
# an admissible point off the branch (review of 70fdf91, R2): A, a, b, q, p, p0
OFF_POINT = ("6.5", "3.8", "1.7", "0.27", "0.22", "0.09")


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def rel_err(x, y):
    """(relative, absolute) difference of the midpoints, computed in ball arithmetic; (inf, inf) if either ball
    or the difference is not finite, so that max() cannot hide a failed evaluation (review of 70fdf91, R1)."""
    x, y = arb(x), arb(y)
    if not (x.is_finite() and y.is_finite()):
        return math.inf, math.inf
    d = abs(float((arb(x.mid()) - arb(y.mid())).mid()))
    r = d / max(abs(float(x.mid())), abs(float(y.mid())), 1e-300)
    return (r, d) if math.isfinite(r) and math.isfinite(d) else (math.inf, math.inf)


def small_err(x, y, floor=1e-6):
    """Relative difference, or absolute where the value is below floor (cancellation)."""
    r, a = rel_err(x, y)
    if not math.isfinite(r):
        return math.inf
    return a if abs(float(arb(y).mid())) < floor else r


def offs_x(v, x):
    """Offsets x - x_j at a fixed x for the support (-A, -a, -b, 0, b, a, A) of v."""
    A, a, b = v[0], v[1], v[2]
    return [x + A, x + a, x + b, x, x - b, x - a, x - A]


def branch_point(mode, par, guess):
    Z, D = S.z_point(arb(par), [arb(x) for x in guess], mode)
    return S.full(mode, arb(par), [arb(z.mid()) for z in Z]), D, Z


def points():
    """Full vectors (A, a, b, q, p, p0) at the current precision: one p0-phase point and three A-phase points,
    each with its mode and parameter."""
    out = []
    v, _, _ = branch_point("p", P_POINT[0], P_POINT[1])
    out.append(("p", arb(P_POINT[0]), v))
    for A, z in A_POINTS:
        v, _, _ = branch_point("A", A, z)
        out.append(("A", arb(A), v))
    return out


def off_point():
    v = [arb(x) for x in OFF_POINT]
    m = S.mixv(v)
    ga, gb = m.dg(v[1], S.Oa(v[0], v[1], v[2])), m.dg(v[2], S.Ob(v[0], v[1], v[2]))
    check("off-branch point: g'(a) and g'(b) are not zero", bool(abs(ga) > 1e-4 and abs(gb) > 1e-4),
          f"g'(a) = {float(ga.mid()):.2e}, g'(b) = {float(gb.mid()):.2e}")
    return ("off", arb(OFF_POINT[0]), v)


# --- 1: columns ------------------------------------------------------------------------------
def column_checks(pts, h=1e-12, tol=1e-9):
    print("1. columns of the derivative of (E1..E5) against central finite differences (128 bits)", flush=True)
    H = arb(h)
    for mode, par, v in pts:
        print(f" point {mode} = {float(par):.6g}{' (off the branch)' if mode == 'off' else ''}: "
              f"A = {float(v[0].mid()):.6f}, p0 = {float(v[5].mid()):.5f}",
              flush=True)
        m = S.mixv(v)
        for k in range(S.NV):
            col = S._col(m, v[0], v[1], v[2], k)
            vp, vm = list(v), list(v)
            vp[k], vm[k] = v[k] + H, v[k] - H
            Ep = S.E_vec(S.mixv(vp), vp[0], vp[1], vp[2])
            Em = S.E_vec(S.mixv(vm), vm[0], vm[1], vm[2])
            worst = max(small_err(col[i], (Ep[i] - Em[i]) / (2 * H)) for i in range(5))
            check(f"column d/d{NAMES[k]} of (E1..E5)", worst < tol, f"max err {worst:.1e}")


# --- 2, 3: derivatives along the branch ---------------------------------------------------------
def branch_checks(pts, h=1e-10, tol=1e-7):
    print("2-3. derivatives along the branch against finite differences of z_point (128 bits)", flush=True)
    H = arb(h)
    for mode, par, v in pts:
        guess = [v[j] for j in S.UNK[mode]]
        _, D, _ = branch_point(mode, par, guess)
        vp, _, _ = branch_point(mode, par + H, guess)
        vm, _, _ = branch_point(mode, par - H, guess)
        fd = [(vp[j] - vm[j]) / (2 * H) for j in S.UNK[mode]]
        worst = max(small_err(arb(D[k]), fd[k], 1e-4) for k in range(S.NZ))
        # D is returned in double precision by z_point: compare at that level
        check(f"{mode} = {float(par):.6g}: z_point derivative of the unknowns", worst < 1e-9, f"max err {worst:.1e}")
        dv = [None] * S.NV
        dv[S.PAR[mode]] = arb(1)
        for k, j in enumerate(S.UNK[mode]):
            dv[j] = fd[k]                     # the accurate branch derivative, to test the formulas alone
        ds, dp = S.tot_dir(dv)
        m, mp_, mm_ = S.mixv(v), S.mixv(vp), S.mixv(vm)
        for frac in ("0.1", "0.45", "0.8"):
            x = v[0] * arb(frac)              # fixed x: the offsets move with the support only
            got = m.di_dir(x, ds, dp, offs_x(v, x))
            fdi = (mp_.i(x, offs_x(vp, x)) - mm_.i(x, offs_x(vm, x))) / (2 * H)
            e = small_err(got, fdi)
            check(f"{mode} = {float(par):.6g}: d i(x = {frac} A)/d{mode} along the branch", e < tol, f"err {e:.1e}")
        x0 = arb(0)
        got = m.d2g_dir(x0, ds, dp, offs_x(v, x0))
        fdh = (mp_.d2g(x0, offs_x(vp, x0)) - mm_.d2g(x0, offs_x(vm, x0))) / (2 * H)
        e = small_err(got, fdh)
        check(f"{mode} = {float(par):.6g}: dH/d{mode} along the branch (d2g_dir at 0)", e < tol, f"err {e:.1e}")
        if mode == "A":
            Hv, dH, _ = S.H_point(par, guess)
            e = small_err(dH, fdh)
            check(f"A = {float(par):.6g}: H_point derivative", e < 1e-7, f"err {e:.1e}")
            check(f"A = {float(par):.6g}: H_point value is g''(0)", rel_err(Hv, m.d2g(x0, offs_x(v, x0)))[1] < 1e-20)
        # third and fourth derivatives in x, at fixed support, against differences of d2g
        hx = arb("1e-8")
        for frac in ("0", "0.3", "0.7"):
            x = v[1] * arb(frac) if frac != "0" else x0
            d2 = [m.d2g(x + s * hx, offs_x(v, x + s * hx)) for s in (-1, 0, 1)]
            fd3 = (d2[2] - d2[0]) / (2 * hx)
            fd4 = (d2[2] - 2 * d2[1] + d2[0]) / (hx * hx)
            e3 = small_err(m.d3g(x, offs_x(v, x)), fd3)
            e4 = small_err(m.d4g(x, offs_x(v, x)), fd4)
            check(f"{mode} = {float(par):.6g}: d3g, d4g at x = {frac} a", e3 < 1e-6 and e4 < 1e-5,
                  f"err {e3:.1e}, {e4:.1e}")
            if frac != "0":                   # d5g is odd: zero at the origin, a weak test there
                d4 = [m.d4g(x + s * hx, offs_x(v, x + s * hx)) for s in (-1, 1)]
                e5 = small_err(m.d5g(x, offs_x(v, x)), (d4[1] - d4[0]) / (2 * hx))
                check(f"{mode} = {float(par):.6g}: d5g at x = {frac} a", e5 < 1e-6, f"err {e5:.1e}")


# --- 4: tail bounds ------------------------------------------------------------------------------
def tail_checks(pts):
    print("4. tail bounds on short windows (80 bits)", flush=True)
    for mode, par, v80 in pts:
        v = [arb(x.mid()) for x in v80]
        A, a, b, q, p, p0 = v
        w = (1 - q - p - p0) / 2
        xs = [-A, -a, -b, arb(0), b, a, A]
        ps = [w, q / 2, p / 2, p0, p / 2, q / 2, w]
        dv = [arb(1)] + [arb(0)] * 5 if mode == "A" else [arb(0)] * 5 + [arb(1)]
        ds, dp = S.tot_dir(dv)

        def quantities(m):
            o = {nm: offs_x(v, x) for nm, x in (("A", A), ("a", a), ("b", b), ("0", arb(0)), ("x", A * arb("0.6")))}
            return {"i(A)": m.i(A, o["A"]), "dg(a)": m.dg(a, o["a"]), "d2g(b)": m.d2g(b, o["b"]),
                    "d2g(0)": m.d2g(arb(0), o["0"]), "d3g(a)": m.d3g(a, o["a"]), "d4g(0)": m.d4g(arb(0), o["0"]),
                    "d5g(0.4a)": m.d5g(a * arb("0.4"), offs_x(v, a * arb("0.4"))),
                    "di_dir(0.6A)": m.di_dir(A * arb("0.6"), ds, dp, o["x"]),
                    "d2g_dir(0)": m.d2g_dir(arb(0), ds, dp, o["0"]),
                    "dg_dir(b)": m.dg_dir(b, S.DIRS[2][0](), S.DIRS[2][1](), o["b"])}
        ref = quantities(GaussMix(xs, ps, A, rel_tol=2.0 ** -(ctx.prec - 20)))
        for L in (2.5, 3, 4):
            got = quantities(GaussMix(xs, ps, A, L=L, rel_tol=2.0 ** -(ctx.prec - 20)))
            for nm in ref:
                ok = got[nm].is_finite() and ref[nm].is_finite() and got[nm].contains(ref[nm])   # R1
                actual = abs(float(got[nm].mid()) - float(ref[nm].mid()))
                bound = float(got[nm].rad())
                check(f"{mode} = {float(par):.6g}, L = {L}: {nm} tail", ok,
                      f"actual {actual:.1e} <= bound {bound:.1e} (ratio {actual / bound if bound else 0:.2f})")


# --- 5: sampled steps ----------------------------------------------------------------------------
def step_checks(steps, n=24, seed=1):
    print("5. sampled steps: point solutions inside the stored ranges, g < 0 off the support", flush=True)
    rnd = random.Random(seed)
    idx = sorted(set([0, 1, len(steps) - 1, len(steps) - 2] + rnd.sample(range(len(steps)), min(n, len(steps)))))
    for i in idx:
        s = steps[i]
        mode = s["mode"]
        lo, hi = float(s["lo"]), float(s["hi"])
        ok, vm = True, None
        for par in (lo, (lo + hi) / 2, hi):
            v, _, _ = branch_point(mode, par, s["z_mid"])
            A_, p0_ = float(v[0].mid()), float(v[5].mid())
            tolA = 1e-12 * max(1, abs(A_))
            if not (s["A_lo"] - tolA <= A_ <= s["A_hi"] + tolA and s["p0_lo"] - 1e-12 <= p0_ <= s["p0_hi"] + 1e-12):
                ok = False
            if par == (lo + hi) / 2:
                vm = v
        A_, a_, b_ = (float(x.mid()) for x in vm[:3])
        m = S.mixv(vm)
        C = float(m.i(vm[0], offs_x(vm, vm[0])).mid())
        gmax, nval, nbad = -math.inf, 0, 0
        for j in range(401):
            x = A_ * j / 400
            if min(abs(x), abs(x - b_), abs(x - a_), abs(x - A_)) < 0.02:
                continue
            xa = arb(x)
            gx = float(m.i(xa, offs_x(vm, xa)).mid()) - C
            if not math.isfinite(gx):
                nbad += 1
                continue
            nval += 1
            gmax = max(gmax, gx)
        cond = s["claim"] != "all parameters in the ball"
        check(f"step {i} ({mode} [{lo:.8g}, {hi:.8g}]{' cond' if cond else ''})",
              ok and math.isfinite(C) and nbad == 0 and nval > 300 and gmax < 0,
              f"g max off support {gmax:.1e} ({nval} points, {nbad} non-finite)")


def main(quick=False):
    t0 = time.perf_counter()
    ctx.prec = 128
    pts = points()
    column_checks(pts + [off_point()])
    branch_checks(pts)
    ctx.prec = 80
    tail_checks([pts[0], pts[2], pts[3]])
    name = "seven_point_continuation" + ("_quick" if quick else "")
    path = os.path.join(HERE, name + "_steps.json")
    if os.path.exists(path) or os.path.exists(path + ".gz"):
        from verify_runs import read_steps
        d = read_steps(name)
        meta, steps = d["meta"], d["steps"]
        check("run status is complete", meta.get("status") == "complete", meta.get("status"))
        for src, h in meta["sources_sha256"].items():
            cur = hashlib.sha256(open(os.path.join(HERE, src), "rb").read()).hexdigest()
            check(f"source {src} unchanged since the run", cur == h, h[:16])
        step_checks(steps)
    else:
        print(f"5. skipped: no step file {name}_steps.json (checks 1-4 only)")
    ctx.prec = 80
    print(f"\n{len(FAIL)} failed checks{': ' + ', '.join(FAIL) if FAIL else ''}; {time.perf_counter() - t0:.0f} s")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main(quick="--quick" in sys.argv))
