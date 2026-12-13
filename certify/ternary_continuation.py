"""Validated continuation in A for the ternary CAID of the AC-AWGN channel (Line A, stage 1).

Ternary input {-A, 0, A} with probabilities ((1-p)/2, p, (1-p)/2). On the branch, p = p0(A) is
the root of F(A, p) = i(0) - i(A), so that g(0) = g(A) = 0 with g(x) = i(x) - i(A).

One continuation step on a ball Ab = [Am - eps, Am + eps] proves, for every A in Ab:
  1. p0(A) exists, is unique in a bracket P, and lies in [0, 1)   (F(A, p_lo) > 0 > F(A, p_hi),
     dF/dp < 0 on Ab x P);
  2. near 0: g''(0) + (x^2/2) sup g'''' < 0 on (0, delta], hence g < 0 there
     (g(0) = 0, g'(0) = g'''(0) = 0 by symmetry);
  3. near A: g'(A) - M2 (A - x) > 0 on [A - deltaA, A], hence g < 0 there (g(A) = 0);
  4. in between, g(sigma A) < 0 by branch-and-bound in the scaled variable sigma = x/A, where the
     dependence on A is handled by a mean-value form along the branch,
         g(sigma; A) in g(sigma; Am) + [dg/dA](Ab) * (A - Am),
         dg/dA = sigma g'(sigma A) + d_dir i(sigma A) - g'(A) - d_dir i(A),
     with the direction (dx_j, dp_j) = (s_j, p0'(A) w_j), p0' = -F_A / F_p.
Items 1-4 are the KKT conditions, which are sufficient for optimality (Smith 1971).

A2 is enclosed by a Krawczyk test on H(A) = g''(0; A, p0(A)): unique root in X, H < 0 left of it.
On the last stretch [A2 - r, A2] the sign H <= 0 comes from that uniqueness instead of a direct
enclosure. For A slightly above A2, H > 0 and p0 is the only root of F in [0, 1], so no ternary
input satisfies KKT: A2 is the end of the ternary range.

Run: .venv/bin/python certify/ternary_continuation.py  [--quick]
"""
import sys
import os
import time

sys.path.insert(0, os.path.dirname(__file__))
from flint import arb, ctx  # noqa: E402
from kkt_arb import GaussMix, M2_bound, is_usable  # noqa: E402
from certio import RunLog, CertError, require, exit_status  # noqa: E402

TOL_BALL = 2.0 ** -30     # rel_tol for integrals over parameter boxes (they are multiplied by eps)
TOL_POINT = None          # point evaluations: rel_tol = 2^-(prec - 20), set in mix3


def S3():
    return [arb(-1), arb(0), arb(1)]


def W3():
    return [-arb(1) / 2, arb(1), -arb(1) / 2]


def Z3():
    return [arb(0)] * 3


def mix3(A, p, tol=TOL_POINT):
    p = arb(p)
    if tol is None:
        tol = 2.0 ** -(ctx.prec - 20)
    return GaussMix([-A, arb(0), A], [(1 - p) / 2, p, (1 - p) / 2], A, rel_tol=tol)


def hull(lo, hi):
    return arb(lo).union(arb(hi))


def sym(e):
    return arb(0, arb(e).abs_upper())


# --- F and its partial derivatives on a mixture m with amplitude A -------------
def F_of(m, A):
    return m.i(arb(0)) - m.i(A)


def FA_of(m, A):
    return m.di_dir(arb(0), S3(), Z3()) - m.dg(A) - m.di_dir(A, S3(), Z3())


def Fp_of(m, A):
    return m.di_dir(arb(0), Z3(), W3()) - m.di_dir(A, Z3(), W3())


def p0_point(A, guess):
    """Enclosure of p0(A) at an exact A (Newton, then 1-D Krawczyk). Returns (P, D) with
    D ~ p0'(A) (midpoint value, for prediction only)."""
    A = arb(A)
    p = arb(guess)
    for _ in range(40):
        m = mix3(A, p)
        step = (F_of(m, A) / Fp_of(m, A)).mid()
        p = arb((p - step).mid())
        if abs(float(step)) < 2.0 ** (-ctx.prec + 12):
            break
    r = arb(2) ** (-ctx.prec + 30)
    X = arb(p, r)
    m = mix3(A, p)
    Fm, Fpm = F_of(m, A), Fp_of(m, A)
    Y = 1 / arb(Fpm.mid())
    K = p - Y * Fm + (1 - Y * Fp_of(mix3(A, X), A)) * (X - p)
    if not (K.lower() > X.lower() and K.upper() < X.upper()):
        raise RuntimeError(f"point Krawczyk failed at A = {A}")
    D = float((-FA_of(m, A) / Fpm).mid())
    return K, D


def F_bin_dA(Ab):
    """dF/dA for the binary input {-A, A} (ball A)."""
    m = GaussMix([-Ab, Ab], [arb(1) / 2, arb(1) / 2], Ab, rel_tol=TOL_BALL)
    s = [arb(-1), arb(1)]
    z = [arb(0), arb(0)]
    return m.di_dir(arb(0), s, z) - m.dg(Ab) - m.di_dir(Ab, s, z)


# --- one continuation step -----------------------------------------------------
class StepFail(Exception):
    pass


def step(Alo, Ahi, pguess, first=False, h_root=None, delta_guess=None):
    """Prove the ternary KKT conditions on [Alo, Ahi] (A > A1 if first).

    Unconditional (h_root=None): for every A in the ball.
    Conditional (h_root = enclosure K of A2, the unique root of H = g''(0) along the branch in a
    Krawczyk ball containing [Alo, Ahi], with H < 0 to its left): the origin argument uses
    H <= 0, which holds only for A <= A2. The claim is then restricted to A in [Alo, min(Ahi, A2)],
    and info["claim"] records it."""
    t0 = time.perf_counter()
    Alo, Ahi = arb(Alo), arb(Ahi)
    if h_root is not None and not (arb(Alo.lower()) <= arb(arb(h_root).upper())):
        raise StepFail("conditional step entirely above the enclosure of A2: nothing to certify")
    Ab = hull(Alo, Ahi)
    Am = arb(Ab.mid())
    eps = arb(Ab.rad())
    E = sym(eps)
    info = {"Alo": float(Alo), "Ahi": float(Ahi),
            "claim": "all A in the ball" if h_root is None else "only A <= A2"}

    # 1. p0 at the midpoint, bracket on the ball
    Pm, Dm = p0_point(Am, pguess)
    pm = float(Pm.mid())
    spread = abs(Dm) * float(eps) * 1.3 + 1e-12
    p_lo = 0.0 if first else pm - spread
    p_hi = pm + spread
    if p_lo < 0:
        raise StepFail("bracket reaches p < 0")
    P = hull(arb(p_lo), arb(p_hi))
    mB = mix3(Ab, P, TOL_BALL)
    Fp = Fp_of(mB, Ab)
    if not Fp < 0:
        raise StepFail(f"F_p not < 0 on box: {Fp.str(5)}")
    for pe, sign in ((p_hi, -1), (p_lo, +1)):
        if first and sign > 0:
            # F(A, 0) = F_bin(A) > 0 for A > A1 when F_bin' > 0 on [Alo, Ahi] and A1 in it
            if not F_bin_dA(Ab) > 0:
                raise StepFail("F_bin' not > 0 on first ball")
            continue
        pe = arb(pe)
        val = F_of(mix3(Am, pe), Am) + FA_of(mix3(Ab, pe, TOL_BALL), Ab) * E
        if not (val * sign > 0):
            raise StepFail(f"bracket sign at p = {float(pe):.6g}: {val.str(5)}")
    FA = FA_of(mB, Ab)
    D = -FA / Fp                                   # p0'(A) on the ball
    DW = [D * w for w in W3()]
    info.update(p_lo=p_lo, p_hi=p_hi, D=float(D.mid()))

    # 2. quantities at A = Am (point) and over the box
    mM = mix3(Am, Pm)
    C0 = mM.i(Am)
    dgA = mB.dg(Ab)
    if not dgA > 0:
        raise StepFail(f"g'(A) not > 0: {dgA.str(5)}")
    TA = dgA + mB.di_dir(Ab, S3(), DW)            # d i(A)/dA along the branch
    M2 = M2_bound(Ab)
    deltaA = arb(dgA.lower()) / M2 * arb("0.9")
    h0 = mM.d2g(arb(0))
    Th = mB.d2g_dir(arb(0), S3(), DW)
    hB = h0 + Th * E
    h_up = arb(hB.upper())                        # exact upper bound (all tests below in Arb)
    if h_root is not None and h_up > 0:
        h_up = arb(0)                             # valid for A <= A2 only (see docstring)
    info.update(h=float(h0.mid()), h_up=float(hB.upper()), dgA=float(dgA.lower()))

    # 3. near 0: find delta with h_up + (delta^2/2) max(g4, 0) < 0, or g4 < 0 and h_up <= 0
    #    (g''(x) <= h_up + (x^2/2) g4 on [0, delta], since g'''(0) = 0)
    Alo_f = float(Alo)
    d = min(delta_guess or 0.6 * Alo_f, 0.85 * Alo_f)
    delta = None
    for _ in range(14):
        npc = 4
        g4 = None
        for k in range(npc):
            xb = hull(arb(d * k / npc), arb(d * (k + 1) / npc))
            v = arb(mB.d4g(xb).upper())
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
            delta = dd
            info["g4_up"] = float(g4)
            break
        d *= 0.7
    if delta is None:
        raise StepFail(f"no delta near 0 (h_up = {h_up.str(5)})")

    # 4. branch-and-bound in sigma on [delta/Ahi, 1 - deltaA/Ahi]
    sa = arb((delta / Ahi).lower())
    sb = arb((1 - deltaA / Ahi).upper())
    if not sa < sb:
        raise StepFail("near-0 and near-A regions overlap: nothing to check (unexpected)")
    curv = arb(Ahi.upper()) ** 2 * M2
    stack = [(sa, sb)]
    boxes = 0
    worst = -1e9
    while stack:
        a, b = stack.pop()
        sm = arb(((a + b) / 2).mid())
        rho = arb(max(((b - a) / 2).upper(), (sm - a).upper(), (b - sm).upper()))
        Gm = mM.i(sm * Am) - C0
        xb = sm * Ab
        dgx = mB.dg(xb)
        Ts = sm * dgx + mB.di_dir(xb, S3(), DW) - TA
        G = Gm + Ts * E
        slope = Ab * dgx
        U = G + abs(slope) * rho + curv * rho * rho / 2
        boxes += 1
        if U < 0:
            worst = max(worst, float(U.upper()))
            continue
        if boxes > 4000 or not (G < 0):
            raise StepFail(f"B&B failed at sigma in [{float(a):.4f}, {float(b):.4f}], G = {G.str(5)}, boxes {boxes}")
        stack += [(a, arb(sm)), (arb(sm), b)]
    info.update(delta=float(delta), deltaA=float(deltaA), boxes=boxes, worst_U=worst,
                time=time.perf_counter() - t0, p_mid=pm, D_mid=Dm)
    return info


# --- thresholds ----------------------------------------------------------------
def A1_enclosure(prec=128):
    old = ctx.prec
    ctx.prec = prec
    try:
        return _A1_enclosure(prec)
    finally:
        ctx.prec = old


def _A1_enclosure(prec):
    half = arb(1) / 2

    def Fb(A):
        m = GaussMix([-A, A], [half, half], A)
        return m.i(arb(0)) - m.i(A)

    def dFb(A):
        m = GaussMix([-A, A], [half, half], A)
        s, z = [arb(-1), arb(1)], [arb(0), arb(0)]
        return m.di_dir(arb(0), s, z) - m.dg(A) - m.di_dir(A, s, z)

    a = arb("1.6659256412712826")
    for _ in range(10):
        st = (Fb(a) / dFb(a)).mid()
        a = arb((a - st).mid())
        if abs(float(st)) < 2.0 ** (-prec + 10):
            break
    X = arb(a, arb(2) ** (-prec + 20))
    Y = 1 / arb(dFb(a).mid())
    K = a - Y * Fb(a) + (1 - Y * dFb(X)) * (X - a)
    require(K.lower() > X.lower() and K.upper() < X.upper(), "A1 Krawczyk test")
    return K


def H_point(A, pguess):
    """H(A) = g''(0) on the branch and H'(A) (midpoint values), with the p0 enclosure."""
    A = arb(A)
    P, _ = p0_point(A, pguess)
    m = mix3(A, P)
    D = -FA_of(m, A) / Fp_of(m, A)
    return m.d2g(arb(0)), m.d2g_dir(arb(0), S3(), [D * w for w in W3()]), P


def A2_candidate(A, pguess):
    A = arb(A)
    for _ in range(30):
        H, dH, P = H_point(A, pguess)
        st = (H / dH).mid()
        A = arb((A - st).mid())
        pguess = float(P.mid())
        if abs(float(st)) < 2.0 ** (-ctx.prec + 14):
            break
    return A, pguess


def A2_krawczyk(Astar, r, pguess):
    """Krawczyk test for H on X = Astar +- r. Returns (K, P bracket on X)."""
    Astar = arb(Astar)
    X = arb(Astar, r)
    Hm, dHm, Pm = H_point(Astar, pguess)
    _, Dm = p0_point(Astar, pguess)
    pm = arb(Pm.mid())                            # keep full precision (no float)
    spread = arb(abs(Dm) * 1.3) * arb(r) + arb(2) ** -(ctx.prec - 30)
    P = hull(pm - spread, pm + spread)
    mB = mix3(X, P, TOL_BALL if r > 1e-12 else 2.0 ** -(ctx.prec - 20))
    E = sym(arb(r))
    Fp = Fp_of(mB, X)
    require(Fp < 0, "F_p < 0 on the A2 Krawczyk box")
    for pe, sign in ((pm + spread, -1), (pm - spread, +1)):
        pe = arb(pe)
        val = F_of(mix3(Astar, pe), Astar) + FA_of(mix3(X, pe, TOL_BALL), X) * E
        require(val * sign > 0, "p0 bracket on the A2 Krawczyk box")
    D = -FA_of(mB, X) / Fp
    dHX = mB.d2g_dir(arb(0), S3(), [D * w for w in W3()])
    Y = 1 / arb(dHm.mid())
    K = Astar - Y * Hm + (1 - Y * dHX) * (X - Astar)
    proved = K.lower() > X.lower() and K.upper() < X.upper()
    return proved, K, P, dHX


def unique_root_on_unit(X, pmax_exp=8):
    """F(A, .) has at most one root in [0, 1] for every A in the ball X:
    F_p < 0 on [0, 1 - 2^-pmax_exp] (bisection), and F < 0 on [1 - 2^-pmax_exp, 1] by the
    binary-test bound i(A) >= d(a || b), i(0) <= -log p."""
    stack = [(arb(0), 1 - arb(2) ** -pmax_exp)]
    n = 0
    while stack:
        a, b = stack.pop()
        n += 1
        v = Fp_of(mix3(X, hull(a, b), TOL_BALL), X)
        if v < 0:
            continue
        if n > 400:
            return False, n
        m = (a + b) / 2
        stack += [(a, m), (m, b)]
    # tail p in [1 - 2^-k, 1]: i(0) <= -log p, i(A) >= d(a||b) with test {Y > A/2}
    p_lo = 1 - arb(2) ** -pmax_exp
    A_lo = arb(X.lower())
    Q = lambda z: (z / arb(2).sqrt()).erfc() / 2  # noqa: E731
    aa = 1 - Q(A_lo / 2)                                  # P(Y > A/2 | X = A)
    bb = Q(A_lo / 2) + (1 - p_lo) / 2 * (1 - Q(arb(X.upper()) / 2) + Q(3 * A_lo / 2)) + arb(0)
    bb = arb(bb.upper())
    dab = aa * (aa / bb).log() + (1 - aa) * ((1 - aa) / (1 - bb)).log()
    ok = bb < aa and dab + p_lo.log() > 0
    return bool(ok), n


# --- driver --------------------------------------------------------------------
def main(quick=False):
    name = "ternary_continuation" + ("_quick" if quick else "")
    run = RunLog(name, ["kkt_arb.py", "ternary_continuation.py", "certio.py"], 80)
    ok = False
    summary = {}
    try:
        T0 = time.perf_counter()
        K1 = A1_enclosure()
        run.say(f"A1 in {K1.str(30, radius=True)}")
        summary["A1"] = K1.str(30, radius=True)
        ctx.prec = 80
        A1lo = arb(K1.lower()) - arb(2) ** -75      # safely below A1 at 80 bits

        Astar, pg2 = A2_candidate(arb("2.9075"), 0.08)
        run.say(f"A2 candidate {Astar.str(20)}  (p0 = {pg2:.10f})")
        rw = KX = dHX = None
        for r in (1e-3, 5e-4, 2e-4, 1e-4, 5e-5):
            proved, KXr, PX, dHXr = A2_krawczyk(Astar, r, pg2)
            run.say(f"  Krawczyk on H, r = {r:.0e}: {proved}")
            if proved:
                rw, KX, dHX = r, KXr, dHXr
                break
        require(rw is not None, "A2 Krawczyk test failed for all radii")
        Xw = arb(Astar, rw)
        run.say(f"  H'(X) in [{float(dHX.lower()):.4f}, {float(dHX.upper()):.4f}]")
        Hleft, _, _ = H_point(arb(Xw.lower()), pg2)
        Hright, _, _ = H_point(arb(Xw.upper()), pg2)
        require(Hleft < 0 and Hright > 0, "H signs at the ends of the Krawczyk ball")
        ok_u, nu = unique_root_on_unit(Xw)
        require(ok_u, "uniqueness of the root of F(A, .) in [0, 1] on X")
        run.say(f"  H(A* - r) = {Hleft.str(6)} < 0, H(A* + r) = {Hright.str(6)} > 0;  "
                f"F(A,.) has one root in [0,1] on X ({nu} boxes)")

        A_end = arb(KX.upper())             # the conditional steps reach past A2
        A_cond = arb(Xw.lower())            # from here on: claim restricted to A <= A2
        if quick:
            A_end, A_cond = arb((A1lo + arb("0.05")).upper()), None     # an exact end point
        A = A1lo
        w = 2e-3
        pg = 0.0
        dg = None
        first = True
        while A < A_end:
            Ahi = A + arb(w)
            if Ahi > A_end:
                Ahi = A_end
            cond = A_cond is not None and bool(A >= A_cond)
            if A_cond is not None and not cond and Ahi > A_cond:
                Ahi = A_cond
            try:
                info = step(A, Ahi, pg if pg > 0 else 1e-3, first=first,
                            h_root=(KX if cond else None), delta_guess=dg)
            except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                run.say(f"  fail [{float(A):.6f}, +{w:.2e}]: {e}")
                w /= 2
                require(w >= 1e-7, "step size below 1e-7")
                continue
            run.step(info)
            run.say(f"  ok [{info['Alo']:.6f}, {info['Ahi']:.6f}] p0 {info['p_mid']:.5f} h {info['h']:+.4f} "
                    f"delta {info['delta']:.3f} dA {info['deltaA']:.3f} boxes {info['boxes']:3d} "
                    f"{info['time']:.1f}s{'  [claim only for A <= A2]' if cond else ''}")
            A = Ahi
            pg = info["p_mid"] + info["D_mid"] * (info["Ahi"] - info["Alo"]) / 2
            dg = info["delta"] * 1.2
            first = False
            w = min(w * 1.5, 5e-2)
        require(bool(A >= A_end), "continuation did not reach its end")
        if quick:
            run.say(f"\nquick run (partial range): the ternary input satisfies KKT for every A in (A1, {float(A_end):.6f}]")
        else:
            run.say(f"\ncertified: for every A in (A1, A2] the ternary input satisfies KKT "
                    f"(unconditional for A <= {float(A_cond):.10f}); steps {len(run.steps)}, {time.perf_counter() - T0:.0f} s")

        if not quick:
            ctx.prec = 128
            Astar128, pg128 = A2_candidate(Astar, pg2)
            proved, K2, P2, _ = A2_krawczyk(Astar128, arb(2) ** -100, pg128)
            require(proved, "128-bit Krawczyk test for A2")
            # the refined root is the root of H in the 80-bit ball Xw that closes the continuation (unique there)
            require(K2.lower() > Xw.lower() and K2.upper() < Xw.upper(), "128-bit enclosure of A2 inside X")
            run.say(f"A2 in {K2.str(30, radius=True)}")
            # p0(A) is in the bracket P2 for every A in the Krawczyk ball (signs of F at its ends, F_p < 0), hence
            # p0(A2) in P2: (A2, p0(A2)) is the start of the 4-point continuation
            run.say(f"p0(A2) in {P2.str(25, radius=True)}")
            summary["A2"] = K2.str(30, radius=True)
            summary["p0_A2"] = P2.str(25, radius=True)
        ok = True
    except CertError as e:
        run.say(f"CERTIFICATION FAILED: {e}")
    except BaseException as e:
        run.abort(e)
        raise
    finally:
        ctx.prec = 80
    return run.finish(ok, summary)


if __name__ == "__main__":
    exit_status(main(quick="--quick" in sys.argv))
