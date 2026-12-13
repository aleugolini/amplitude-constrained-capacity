"""Independent checks of the six-point certificate (six_point_continuation.py). Not part of the proof:
these tests can expose errors in the derivative formulas, in the tail bounds and in the bookkeeping, but
passing them does not prove the code correct.

1. Derivatives: every column of the Jacobian, the parameter column in b, and the division-free
   u-derivatives (Isb, dgu, E4u_part, Eu_vec) against central finite differences at 128 bits.
2. Identity: 1 - Kb_parts = g'(b)/b for b > 0.
3. Tail bounds: the enclosures computed on a short window (L = 2.5, 3, 4) must contain the accurate
   value computed on the default window, and the bound should not be grossly loose.
4. Steps: point solutions at the ends and at the midpoint of sampled steps must lie in the A- and
   p-ranges stored in the step file, and g < 0 off the support on a fine grid (floating point).
5. Coverage: the stored steps tile the parameter range without gaps, the u-phase reaches the b-phase,
   and only the steps from b_cond on carry the conditional claim.

Run: .venv/bin/python certify/verify_six_point.py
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
from certio import IV  # noqa: E402
from kkt_arb import GaussMix  # noqa: E402
import six_point_continuation as S  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def mixL(A, a, b, q, p, L):
    A, a, b, q, p = (arb(v) for v in (A, a, b, q, p))
    w = (1 - q - p) / 2
    return GaussMix([-A, -a, -b, b, a, A], [w, q / 2, p / 2, p / 2, q / 2, w], A, L=L,
                    rel_tol=2.0 ** -(ctx.prec - 20))


def rel_err(x, y):
    """(relative, absolute) difference of the midpoints, computed in ball arithmetic."""
    d = abs(float((arb(arb(x).mid()) - arb(arb(y).mid())).mid()))
    return d / max(abs(float(arb(x).mid())), abs(float(arb(y).mid())), 1e-300), d


# --- 1, 2: derivatives -------------------------------------------------------------------
def derivative_checks(points, h=1e-12, tol=1e-9):
    print("1. derivatives against central finite differences (128 bits)", flush=True)
    ctx.prec = 128
    H = arb(h)
    for (A, a, b, q, p) in points:
        A, a, b, q, p = (arb(v) for v in (A, a, b, q, p))
        print(f" point b = {float(b):.4g}, A = {float(A):.6f}", flush=True)
        v = [A, a, b, q, p]

        def E_at(vv):
            return S.E_vec(S.mix6(*vv), vv[0], vv[1], vv[2])

        m = S.mix6(*v)
        for k, nm in enumerate(["A", "a", "b", "q", "p"]):
            col = S._col(m, A, a, b, k)
            vp, vm = list(v), list(v)
            vp[k], vm[k] = v[k] + H, v[k] - H
            Ep, Em = E_at(vp), E_at(vm)
            fd = [(Ep[i] - Em[i]) / (2 * H) for i in range(4)]
            errs = [rel_err(col[i], fd[i]) for i in range(4)]
            worst = max(e[1] if abs(float(fd[i].mid())) < 1e-6 else e[0] for i, e in enumerate(errs))
            check(f"column d/d{nm} of (E1..E4)", worst < tol, f"max err {worst:.1e}")
        # u = b^2 derivatives (division-free) at fixed z
        u_p, u_m = (b + H) ** 2, (b - H) ** 2
        du = u_p - u_m
        vp, vm = list(v), list(v)
        vp[2], vm[2] = b + H, b - H
        Ep, Em = E_at(vp), E_at(vm)
        Eu = S.Eu_vec(m, A, a, b)
        for i in range(4):
            fd = (Ep[i] - Em[i]) / du
            e = rel_err(Eu[i], fd)
            check(f"Eu_vec[{i}] = dE{i + 1}/du", (e[0] if abs(float(fd.mid())) > 1e-6 else e[1]) < tol,
                  f"rel {e[0]:.1e} abs {e[1]:.1e}")
        mp_, mm_ = S.mix6(*vp), S.mix6(*vm)
        def offs_at(x, bb):            # offsets x - x_j at fixed x for the support with pair +-bb
            return [x + A, x + a, x + bb, x - bb, x - a, x - A]

        for nm, x in (("A", A), ("a", a), ("b", b), ("0.4A", A * arb("0.4"))):
            o = offs_at(x, b)
            op, om = offs_at(x, b + H), offs_at(x, b - H)
            fd = (mp_.i(x, op) - mm_.i(x, om)) / du
            e = rel_err(S.Isb(m, x, o, b), fd)
            check(f"Isb(x = {nm}) = d i(x)/du", min(e) < tol, f"rel {e[0]:.1e} abs {e[1]:.1e}")
            fd = (mp_.dg(x, op) - mm_.dg(x, om)) / du
            e = rel_err(S.dgu(m, x, o, b), fd)
            check(f"dgu(x = {nm}) = d g'(x)/du", min(e) < tol, f"rel {e[0]:.1e} abs {e[1]:.1e}")
        o0p, o0m = S.O0(A, a, b + H), S.O0(A, a, b - H)
        fd = (S.Kb_parts(mp_, b + H, o0p) - S.Kb_parts(mm_, b - H, o0m)) / du
        e = rel_err(S.E4u_part(m, b, S.O0(A, a, b)), fd)
        check("E4u_part = d/du int phi K m", min(e) < tol, f"rel {e[0]:.1e} abs {e[1]:.1e}")
        if float(b) > 1e-3:
            lhs = 1 - S.Kb_parts(m, b, S.O0(A, a, b))
            rhs = m.dg(b, S.Ob(A, a, b)) / b
            e = rel_err(lhs, rhs)
            check("1 - Kb_parts = g'(b)/b", e[1] < 1e-25, f"abs {e[1]:.1e}")
    ctx.prec = 80


# --- 3: tail bounds ------------------------------------------------------------------------
def tail_checks(points):
    print("3. tail bounds on short windows (80 bits)", flush=True)
    ctx.prec = 80
    for (A, a, b, q, p) in points:
        A, a, b, q, p = (arb(v) for v in (A, a, b, q, p))
        m0 = S.mix6(A, a, b, q, p)
        o = {nm: [x + A, x + a, x + b, x - b, x - a, x - A] for nm, x in (("A", A), ("a", a), ("b", b))}
        ref = {
            "Isb(A)": S.Isb(m0, A, o["A"], b), "Isb(a)": S.Isb(m0, a, o["a"], b), "Isb(b)": S.Isb(m0, b, o["b"], b),
            "dgu(a)": S.dgu(m0, a, o["a"], b), "dgu(A)": S.dgu(m0, A, o["A"], b),
            "E4u": S.E4u_part(m0, b, S.O0(A, a, b)), "Kb": S.Kb_parts(m0, b, S.O0(A, a, b)),
            "Kb_b": S.Kb_parts(m0, b, S.O0(A, a, b), deriv_b=True),
            "Kb_dir": S.Kb_parts(m0, b, S.O0(A, a, b), S.SA(), S.Z6()),
        }
        for L in (2.5, 3, 4):
            mL = mixL(A, a, b, q, p, L)
            got = {
                "Isb(A)": S.Isb(mL, A, o["A"], b), "Isb(a)": S.Isb(mL, a, o["a"], b), "Isb(b)": S.Isb(mL, b, o["b"], b),
                "dgu(a)": S.dgu(mL, a, o["a"], b), "dgu(A)": S.dgu(mL, A, o["A"], b),
                "E4u": S.E4u_part(mL, b, S.O0(A, a, b)), "Kb": S.Kb_parts(mL, b, S.O0(A, a, b)),
                "Kb_b": S.Kb_parts(mL, b, S.O0(A, a, b), deriv_b=True),
                "Kb_dir": S.Kb_parts(mL, b, S.O0(A, a, b), S.SA(), S.Z6()),
            }
            for nm in ref:
                ok = got[nm].contains(ref[nm])
                actual = abs(float(got[nm].mid()) - float(ref[nm].mid()))
                bound = float(got[nm].rad())
                check(f"b = {float(b):.3g}, L = {L}: {nm} tail", ok,
                      f"actual {actual:.1e} <= bound {bound:.1e} (ratio {actual / bound if bound else 0:.2f})")


# --- 4: sampled steps ----------------------------------------------------------------------
def step_checks(steps, n=24, seed=1):
    print("4. sampled steps: point solutions inside the stored ranges, g < 0 off the support", flush=True)
    ctx.prec = 80
    rnd = random.Random(seed)
    idx = sorted(set([0, 1, len(steps) - 1, len(steps) - 2] + rnd.sample(range(len(steps)), n)))
    for i in idx:
        s = steps[i]
        lo, hi = float(s["lo"]), float(s["hi"])
        bs = [lo, (lo + hi) / 2, hi]
        if s["mode"] == "u":
            bs = [math.sqrt(x) for x in bs]
        zg = s["z_mid"]
        ok = True
        Am = None
        for bv in bs:
            Z, _ = S.z_point(arb(bv), [arb(x) for x in zg])
            A_, p_ = float(Z[0].mid()), float(Z[3].mid())
            tolA = 1e-12 * max(1, abs(A_))
            if not (s["A_lo"] - tolA <= A_ <= s["A_hi"] + tolA and s["p_lo"] - 1e-12 <= p_ <= s["p_hi"] + 1e-12):
                ok = False
            if bv == bs[1]:
                Am = [float(z.mid()) for z in Z]
        # g on a fine grid at the midpoint (floating point)
        A_, a_, q_, p_ = Am
        b_ = bs[1]
        m = S.mix6(A_, a_, b_, q_, p_)
        C = float(m.i(arb(A_)).mid())
        gmax, nval, nbad = -math.inf, 0, 0
        for j in range(401):
            x = A_ * j / 400
            if min(abs(x - b_), abs(x - a_), abs(x - A_)) < 0.02:
                continue
            gx = float(m.i(arb(x)).mid()) - C
            if not math.isfinite(gx):
                nbad += 1                       # review R03: a missing evaluation must fail the check
                continue
            nval += 1
            gmax = max(gmax, gx)
        cond = s["claim"] != "all parameters in the ball"
        check(f"step {i} ({s['mode']} [{lo:.6g}, {hi:.6g}]{' cond' if cond else ''})",
              ok and math.isfinite(C) and nbad == 0 and nval > 300 and gmax < 0,
              f"g max off support {gmax:.1e} ({nval} points, {nbad} non-finite)")


# --- 5: coverage ---------------------------------------------------------------------------
def coverage_checks(steps, meta):
    print("5. coverage of the parameter range and branch identity", flush=True)
    ctx.prec = 200
    us = sorted([s for s in steps if s["mode"] == "u"], key=lambda s: arb(s["lo_exact"]))
    bs = sorted([s for s in steps if s["mode"] == "b"], key=lambda s: arb(s["lo_exact"]))

    def tiles(ss):
        # the end points are stored as 30-digit decimal balls of exact doubles: identical strings
        gaps = [k for k in range(len(ss) - 1) if ss[k]["hi_exact"] != ss[k + 1]["lo_exact"]]
        return gaps

    gu, gb = tiles(us), tiles(bs)
    check("u-steps tile without gaps or overlaps", not gu, f"{len(us)} steps, gaps at {gu[:5]}")
    check("b-steps tile without gaps or overlaps", not gb, f"{len(bs)} steps, gaps at {gb[:5]}")
    check("u-phase starts at u = 0", arb(us[0]["lo_exact"]).is_zero(), us[0]["lo_exact"])
    u_end = arb(us[-1]["hi_exact"])
    check("u-phase reaches the first b-step", bool(u_end.sqrt() >= arb(bs[0]["lo_exact"])),
          f"sqrt(u_end) = {float(u_end.sqrt())!r}, b start = {float(arb(bs[0]['lo_exact']))!r}")
    b_end = arb(bs[-1]["hi_exact"])
    b5_hi = arb(arb(meta["b_A5"]).upper())                 # from the run metadata (review R04)
    check("b-phase ends above the enclosure of b(A5)", bool(b_end >= b5_hi), f"b end = {float(b_end)!r}")
    bcond = arb(meta["b_cond"])
    # lo_exact is a decimal ball around the exact end point: the step starting at b_cond has a ball containing it
    starts_at_or_after = lambda s: bool(arb(s["lo_exact"]).contains(bcond) or arb(s["lo_exact"]) > bcond)  # noqa: E731
    bad = [s for s in bs if (s["claim"] != "all parameters in the ball") != starts_at_or_after(s)]
    check("only the steps from b_cond on are conditional", not bad, f"{len(bad)} mismatches")
    nfail = sum(1 for s in steps if not s["claim"])
    check("every step has a claim", nfail == 0)
    ctx.prec = 80
    from verify_runs import start_root
    try:
        Z0 = start_root("six_point_continuation", meta, "prerequisite_A4", "five_point_continuation",
                        ("A4", "a_A4", "q_A4", "p_A4"), lambda g: S.z_point(arb(0), g)[0], chk=check)
    except Exception as e:
        check("start of the continuation", False, f"{type(e).__name__}: {e}")
        Z0 = None
    if Z0 is None:
        check("branch identity (needs the start root)", False, "skipped: the start was not verified")
        return
    try:
        n = S.identity_checks(steps, meta["b_switch"], [IV(v) for v in meta["Xbox"]], Z0=Z0)
        check("branch identity at the start, all shared end points, the u-b switch and the A5 Krawczyk box", True,
              f"{n} links")
    except Exception as e:
        check("branch identity", False, str(e))


def main():
    t0 = time.perf_counter()
    d = json.load(open(os.path.join(HERE, "six_point_continuation_steps.json")))
    steps = d["steps"]
    meta = d["meta"]
    # provenance (review R04): the run must be complete, and every source it depends on unchanged
    check("run status is complete", meta.get("status") == "complete", meta.get("status"))
    for src, h in meta["sources_sha256"].items():
        cur = hashlib.sha256(open(os.path.join(HERE, src), "rb").read()).hexdigest()
        check(f"source {src} unchanged since the run", cur == h, h[:16])
    txt = open(os.path.join(HERE, "six_point_continuation.txt")).read()
    check("text log and step file come from the same run", meta.get("run_id", "?") in txt, meta.get("run_id"))
    print(f"step file: {len(steps)} steps, status {d['meta']['status']}, six_point_continuation.py sha "
          f"{d['meta']['sources_sha256']['six_point_continuation.py'][:16]}", flush=True)
    sha = hashlib.sha256(open(os.path.join(HERE, "six_point_continuation.py"), "rb").read()).hexdigest()
    print(f"current six_point_continuation.py sha {sha[:16]} "
          f"({'same as the run' if sha == d['meta']['sources_sha256']['six_point_continuation.py'] else 'DIFFERENT from the run'})")
    ctx.prec = 80
    pts = []
    for bv in (1e-3, 0.02, 0.3, 0.8, 1.06):
        guess = [s for s in steps if s["mode"] == ("u" if bv < 0.05 else "b")]
        sv = min(guess, key=lambda s: abs((math.sqrt((s["lo"] + s["hi"]) / 2) if s["mode"] == "u" else (s["lo"] + s["hi"]) / 2) - bv))
        Z, _ = S.z_point(arb(bv), [arb(x) for x in sv["z_mid"]])
        A, a, q, p = (float(z.mid()) for z in Z)
        pts.append((A, a, bv, q, p))
    derivative_checks(pts)
    tail_checks([pts[0], pts[2], pts[4]])
    step_checks(steps)
    coverage_checks(steps, meta)
    print(f"\n{len(FAIL)} failed checks{': ' + ', '.join(FAIL) if FAIL else ''}; {time.perf_counter() - t0:.0f} s")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
