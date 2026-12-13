"""Independent checks of the pointwise support certificates (pointwise_support_real.py). Not part of the proof:
these tests can expose errors in the generic layout, the equations and the Jacobian, but passing them does not
prove the code correct.

1. Layout: the support is increasing, the masses sum to 1 and are those of the record, and the offsets of each
   support point to itself are exactly 0 (each position variable used once per offset).
2. Columns: the Jacobian columns against central finite differences of E_vec at 128 bits, at the record inputs
   of a sample of layouts (2, 3, 4, 5, 6, 7, 9, 10 and 22 points, with and without a mass at the origin; all the
   columns except at 22 points, where 4 of the 20 are checked for cost), on the solution and off it (positions
   shifted by +-0.02 alternately, so that g'(x_k) != 0 and the motion terms are exercised).
3. Agreement with the reviewed drivers: E_vec and the Jacobian of the generic layout against those of
   five_point_continuation (5 points) and seven_point_continuation (7 points, mode A), entry by entry after the
   permutation of the unknowns and the equations.
4. Records (only if the step file exists): the fields of every proved record are consistent with its layout
   (dimensions, finite numbers, intervals, admissible midpoint, region margins inside their neighbors); the record
   solved again at 32 bits (then 64, 96) above its own precision lies in its stored box K; the regions of the
   record cover [0, A] (a floating-point diagnostic); for the records inside the certified ranges (five-point and
   seven-point A-steps), that root lies in the box of the range step containing A (validation).
5. Taylor forms of the sign checks (d2g_piece, g_box_upper): on the point input of 5 records (3 to 22 points), each
   enclosure contains the point values of g'' (around 0, x_1, x_m) or g (on three bridges) at 5 points of its piece
   or box, for widths 0.01 and 0.05 (a sampling check: an enclosure too wide, or a remainder factor too large or
   too small, passes it; the factorials were checked by reading). Sharpness: on two exact polynomials the even
   powers are nonnegative, so a negative second-order term gives no positive penalty.

Run: .venv/bin/python certify/verify_pointwise_support_real.py [--fd-only] [--tag _quick]
"""
import gzip
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import arb, ctx  # noqa: E402
import pointwise_support_real as W  # noqa: E402
from certio import IV, _dyadic  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []
# record indices of capacity_gap_real_steps.json: A0 = 0.5 (2 points), 2 (3), 3 (4), 4.5 (5), 6 (6), 6.5 (7),
# 8 (9), 9 (10), 17.99 (22)
FD_RECORDS = (0, 6, 10, 16, 22, 24, 30, 34, 70)
FD_HEAVY = (70,)                         # column checks on a subset of the columns only (cost)
TAYLOR_RECORDS = (6, 16, 24, 30, 70)     # check 5: 3 (origin only), 5, 7, 9, 22 points
M_MAX = 1000                             # inner points accepted by record_shape (the layout is built from m)


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def rel(x, y, floor=1e-6):
    """Relative difference of the midpoints (absolute below floor); inf if either ball is not finite."""
    x, y = arb(x), arb(y)
    if not (x.is_finite() and y.is_finite()):
        return math.inf
    d = abs(float((arb(x.mid()) - arb(y.mid())).mid()))
    s = max(abs(float(x.mid())), abs(float(y.mid())))
    return d if s < floor else d / s


def recs_by_index():
    return {r["index"]: r for r in W.load_records(os.path.join(HERE, W.RECORDS))}


# --- 1: layout ----------------------------------------------------------------------------------------------------
def layout_checks(rec):
    lay = W.Layout(rec["m"], rec["z0"])
    A, z = arb(rec["A"]), [arb(v) for v in rec["guess"]]
    P = lay.positions(A, z)
    sup = lay.support(P)
    ps, w = lay.masses(z)
    inc = all(sup[j] < sup[j + 1] for j in range(lay.n - 1))
    tot = sum(ps, arb(0))
    self0 = all(lay.offsets(P, lay.unit(k + 1))[lay.i_pos[k]] == 0 for k in range(lay.m))
    selfA = lay.offsets(P, lay.unit(0))[-1] == 0
    sym = all((sup[j] + sup[lay.n - 1 - j]) == 0 and ps[j] == ps[lay.n - 1 - j] for j in range(lay.n))
    check(f"layout of record {rec['index']} ({lay.n} points)", inc and tot.contains(1) and self0 and selfA and sym
          and lay.admissible(A, z), f"sum of masses {tot.str(5)}, w {w.str(5)}")


# --- 2: columns ---------------------------------------------------------------------------------------------------
def column_checks(rec, off=False, h=1e-12, tol=1e-9, cols=None):
    lay = W.Layout(rec["m"], rec["z0"])
    if lay.nz == 0 or (off and lay.m == 0):        # nothing to check, or no position to move off the solution
        return
    A = arb(rec["A"])
    z = [arb(v) for v in rec["guess"]]
    if off:
        z = [z[k] + arb("0.02") * (-1) ** k if k < lay.m else z[k] for k in range(lay.nz)]   # alternating shifts
    m = W.mix(lay, A, z)
    P = lay.positions(A, z)
    J = W.J_mat(lay, m, P)
    if off:
        gk = [abs(float(m.dg(P[k + 1], lay.offsets(P, lay.unit(k + 1))).mid())) for k in range(lay.m)]
        # a missing motion term would leave an error of about |g'(x_k)| / |J| >> tol in its column
        check(f"record {rec['index']} off the solution: g'(x_k) != 0", min(gk, default=1) > 1e-5,
              f"min |g'(x_k)| {min(gk, default=float('nan')):.1e}")
    H = arb(h)
    worst, wj = 0.0, None
    for j in (range(lay.nz) if cols is None else cols):
        zp, zm = list(z), list(z)
        zp[j], zm[j] = z[j] + H, z[j] - H
        Ep = W.E_vec(lay, W.mix(lay, A, zp), lay.positions(A, zp))
        Em = W.E_vec(lay, W.mix(lay, A, zm), lay.positions(A, zm))
        e = max(rel(J[i][j], (Ep[i] - Em[i]) / (2 * H)) for i in range(lay.nz))
        if e > worst:
            worst, wj = e, j
    check(f"record {rec['index']} ({lay.n} points){' off' if off else ''}: Jacobian columns vs central differences",
          worst < tol, f"max err {worst:.1e} (column {wj})")


# --- 3: agreement with the reviewed drivers ---------------------------------------------------------------------
def agree_five(rec, off=False):
    import five_point_continuation as F
    lay = W.Layout(rec["m"], rec["z0"])
    assert lay.n == 5
    A = arb(rec["A"])
    z = [arb(v) for v in rec["guess"]]
    if off:
        z[0] = z[0] * arb("1.01")
    a, q, p = z
    m5 = F.mix5(A, a, q, p)
    E5 = F.E_vec(m5, A, a)
    J5 = [F._col(m5, A, a, k) for k in (1, 2, 3)]              # columns a, q, p
    m = W.mix(lay, A, z)
    P = lay.positions(A, z)
    E, J = W.E_vec(lay, m, P), W.J_mat(lay, m, P)
    e1 = max(rel(E[i], E5[i], 1e-30) for i in range(3))
    e2 = max(rel(J[i][j], J5[j][i], 1e-30) for i in range(3) for j in range(3))
    check(f"five-point agreement at record {rec['index']}{' off' if off else ''}", e1 < 1e-20 and e2 < 1e-20,
          f"E {e1:.1e}, J {e2:.1e}")


def agree_seven(rec, off=False):
    import seven_point_continuation as S
    lay = W.Layout(rec["m"], rec["z0"])
    assert lay.n == 7
    A = arb(rec["A"])
    z = [arb(v) for v in rec["guess"]]                          # (b, a, p, q, p0) in the seven-point names
    if off:
        z[0], z[1] = z[0] * arb("1.01"), z[1] * arb("1.01")
    b, a, p, q, p0 = z
    m7 = S.mix7(A, a, b, q, p, p0)
    E7 = S.E_vec(m7, A, a, b)                                   # (i(a), g'(a), i(b), g'(b), i(0))
    C7 = {k: S._col(m7, A, a, b, k) for k in (1, 2, 3, 4, 5)}   # a, b, q, p, p0
    m = W.mix(lay, A, z)
    P = lay.positions(A, z)
    E, J = W.E_vec(lay, m, P), W.J_mat(lay, m, P)
    row = [2, 3, 0, 1, 4]                                       # generic row -> seven-point row
    col = [2, 1, 4, 3, 5]                                       # generic unknown -> seven-point column
    e1 = max(rel(E[i], E7[row[i]], 1e-30) for i in range(5))
    e2 = max(rel(J[i][j], C7[col[j]][row[i]], 1e-30) for i in range(5) for j in range(5))
    check(f"seven-point agreement at record {rec['index']}{' off' if off else ''}", e1 < 1e-20 and e2 < 1e-20,
          f"E {e1:.1e}, J {e2:.1e}")


# --- 5: Taylor forms ----------------------------------------------------------------------------------------------
def taylor_checks(rec, n_pts=5):
    """d2g_piece (around 0 if z0, x_1 and x_m) and g_box_upper (on three bridges) on the point input of the record:
    each enclosure must contain g'' (resp. g) at n_pts points of its piece (box), for widths 0.01 and 0.05. Tests
    the terms and offsets of the Taylor forms, not their tightness nor the remainder factors."""
    lay = W.Layout(rec["m"], rec["z0"])
    A, z = arb(rec["A"]), [arb(v) for v in rec["guess"]]
    mP, P, zero = W.mix(lay, A, z), lay.positions(A, z), lay.zero()
    C0 = mP.i(A, lay.offsets(P, lay.unit(0)))
    n, bad = 0, []
    centers = [("0", zero, arb(0), (0.0,))] if lay.z0 else []
    centers += [(f"x_{k + 1}", lay.unit(k + 1), P[k + 1], (0.0, -1.0)) for k in sorted({0, lay.m - 1}) if lay.m]
    for name, c, xk, sides in centers:
        for w in (0.01, 0.05):
            for s in sides:                         # the piece [0, w] or [-w, 0]
                u0 = s * w
                enc = W.d2g_piece(mP, lay, P, c, xk, W.hull(arb(u0), arb(u0 + w)))
                for j in range(n_pts):
                    u = arb(u0 + w * j / (n_pts - 1))
                    n += 1
                    if not enc.contains(mP.d2g(xk + u, lay.offsets(P, c, u))):
                        bad.append(f"g'' at {name} + {float(u):.3g} (w {w})")
    pts = [0.0] + [float(P[k + 1].mid()) for k in range(lay.m)] + [float(A.mid())]
    for k in sorted({0, lay.m // 2, lay.m}):
        xm = (pts[k] + pts[k + 1]) / 2
        xb = arb(xm)
        ob = lay.offsets(P, zero, xb)
        G, dgx = mP.i(xb, ob) - C0, mP.dg(xb, ob)
        for h in (0.01, 0.05):
            enc = W.g_box_upper(mP, lay, P, xb, ob, G, dgx, W.hull(arb(xm - h), arb(xm + h)), arb(h))
            for j in range(n_pts):
                x = arb(xm - h + 2 * h * j / (n_pts - 1))
                n += 1
                if not enc.contains(mP.i(x, lay.offsets(P, zero, x)) - C0):
                    bad.append(f"g at {float(x):.4f} (bridge {k}, h {h})")
    check(f"record {rec['index']} ({lay.n} points): Taylor enclosures contain the point values", not bad,
          f"{n} values" + (f"; outside: {bad[:3]}" if bad else ""))


class PolyMix:
    """Stand-in for GaussMix with g a polynomial sum_k a_k x^k (offsets ignored): exact derivatives, for the
    sharpness checks of the Taylor forms."""
    def __init__(self, a):
        self.a = [arb(v) for v in a]

    def _d(self, r, x):
        x, out = arb(x), arb(0)
        for k in range(r, len(self.a)):
            out += self.a[k] * math.prod(range(k - r + 1, k + 1)) * x ** (k - r)
        return out

    def d2g(self, x, offs=None):
        return self._d(2, x)

    def d3g(self, x, offs=None):
        return self._d(3, x)

    def d4g(self, x, offs=None):
        return self._d(4, x)

    def d5g(self, x, offs=None):
        return self._d(5, x)


def sharpness_checks():
    """The even powers of the Taylor forms are in [0, h^2] and [0, h^4] (review of 93a3ef6, F1), on exact
    polynomials where [-h^2, h^2] flips the sign of the bound:
      g = -0.1 - x^2 on [-1, 1] (max -0.1): g_box_upper < 0 (it was +0.9 with T * T);
      g'' = -0.3 - x^2 on [0, 1] (max -0.3): d2g_piece < 0 (it was +0.2 with d * d);
      g = -0.1 - x^4 on [-1, 1] (max -0.1): g_box_upper < 0, its t^4 term alone (+0.4 with T2 * T2; review of
      66a4d89).
    All upper bounds must also be at least the true maximum."""
    lay = W.Layout(1, 0)
    P = [arb(2), arb(1)]
    mb = PolyMix([-0.1, 0, -1])
    box = W.g_box_upper(mb, lay, P, arb(0), None, arb("-0.1"), arb(0), W.hull(arb(-1), arb(1)), arb(1))
    mp = PolyMix([0, 0, -0.15, 0, -1 / 12.0])
    piece = W.d2g_piece(mp, lay, P, lay.zero(), arb(0), W.hull(arb(0), arb(1)))
    check("sharpness: g_box_upper on -0.1 - x^2, |x| <= 1", -0.1 <= float(box.upper()) < 0, f"upper {float(box.upper()):.4f}")
    check("sharpness: d2g_piece on g'' = -0.3 - x^2, 0 <= x <= 1", -0.3 <= float(piece.upper()) < 0,
          f"upper {float(piece.upper()):.4f}")
    mq = PolyMix(["-0.1", 0, 0, 0, -1])
    quart = W.g_box_upper(mq, lay, P, arb(0), None, arb("-0.1"), arb(0), W.hull(arb(-1), arb(1)), arb(1))
    check("sharpness: g_box_upper on -0.1 - x^4, |x| <= 1", -0.1 <= float(quart.upper()) < 0,
          f"upper {float(quart.upper()):.4f}")


# --- 4: records ---------------------------------------------------------------------------------------------------
def read_steps(name):
    p = os.path.join(HERE, f"{name}_steps.json")
    if os.path.exists(p):
        return json.load(open(p))
    if os.path.exists(p + ".gz"):
        with gzip.open(p + ".gz", "rt") as f:
            return json.load(f)
    return None


def range_box(steps, A, nmap):
    """The range A-step whose [lo, hi] contains A (floating-point test, for validation only), mapped to the generic
    unknowns by nmap (generic index -> range index)."""
    for s in steps:
        if s["mode"] == "A" and float(arb(s["lo_exact"]).mid()) <= A <= float(arb(s["hi_exact"]).mid()):
            return [IV(s["K_iv"][nmap[j]]) for j in range(len(nmap))], s
    return None, None


def _num(v):
    """A finite real number of the record in the binary64 range (not a boolean, not NaN or infinity; an integer too
    large for a float is rejected, not raised: review of 8b4f4fa, R1)."""
    if type(v) not in (int, float):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def _r(v):
    """Short repr of a record value for a rejection reason (an integer past Python's digit limit is summarized by
    its bit length: review of 30ed782)."""
    try:
        t = repr(v)
    except ValueError:
        return f"<int of {v.bit_length()} bits>" if type(v) is int else f"<{type(v).__name__}>"
    return t if len(t) <= 40 else t[:37] + "..."


def _pair(v):
    return isinstance(v, (list, tuple)) and len(v) == 2 and all(_num(e) for e in v)


def _interval_ok(iv):
    """A stored exact interval: two dyadic strings with lower <= upper (False on any malformed string)."""
    if not (isinstance(iv, list) and len(iv) == 2 and all(isinstance(e, str) and "*2^" in e for e in iv)):
        return False
    old = ctx.prec
    ctx.prec = 400
    try:
        lo, hi = _dyadic(iv[0]), _dyadic(iv[1])
        return bool(lo.is_finite() and hi.is_finite() and lo <= hi)
    except (ValueError, TypeError):
        return False
    finally:
        ctx.prec = old


def record_shape(s):
    """The fields of a proved record are consistent with its layout before anything is solved (reviews of 6e02667,
    V2, and of 9478387, L1 and L2): integer m >= 0, z0 in {0, 1}, n of the layout; finite real numbers everywhere;
    one stored interval and one midpoint per unknown (none for the binary input), the midpoint admissible
    (0 < x_1 < ... < x_m < A, positive masses, w > 0); one concavity pair uL < 0 < uR per inner point, its interval
    strictly between the neighboring points (the origin and A at the ends); delta0 exactly when there is a mass at
    the origin, with 0 < delta0 < x_1 (< A without inner points); 0 < deltaA < A - x_m; ordered segments in [0, 1],
    one per bridge between the regions or counted as skipped (m + 1 in all); A inside its exact interval.
    The margin and neighbor bounds hold for the exact support points of every record the driver can emit (g = 0 at
    the support points; in the binary case g'(A) <= A M2); they are tested here on the midpoint floats, a diagnostic
    that assumes the root box is well resolved (in the records checked so far the slack is above 0.1, the box and
    rounding uncertainty below 1e-15). A rejection near a threshold at the scale of the box width calls for the
    exact box endpoints, not for discarding the certificate. Never raises: returns (layout or None, reason)."""
    if not isinstance(s, dict):
        return None, f"record of type {type(s).__name__}"
    m, z0 = s.get("m"), s.get("z0")
    if not (type(m) is int and 0 <= m <= M_MAX and type(z0) is int and z0 in (0, 1)):
        return None, f"m {_r(m)}, z0 {_r(z0)}"
    if s.get("n") != 2 * m + 2 + z0:
        return None, f"n {_r(s.get('n'))} for a {2 * m + 2 + z0}-point layout"
    lay = W.Layout(m, z0)
    A = s.get("A")
    if not (_num(A) and A > 0):
        return None, f"A {_r(A)}"
    if not (_interval_ok(s.get("A_exact")) and IV(s["A_exact"]).contains(arb(A))):
        return None, "A_exact"
    K_iv, zm = s.get("K_iv"), s.get("z_mid")
    if not (isinstance(K_iv, list) and isinstance(zm, list)):
        return None, f"K_iv of type {type(K_iv).__name__}, z_mid of type {type(zm).__name__}"
    if not len(K_iv) == len(zm) == lay.nz:
        return None, f"{len(K_iv)} stored intervals, {len(zm)} midpoints for {lay.nz} unknowns"
    if not all(_interval_ok(iv) for iv in K_iv):
        return None, "malformed stored interval"
    if not all(_num(v) for v in zm):
        return None, "midpoint not a finite number"
    xs, qs = zm[:m], zm[m:]
    pts = [0.0] + xs + [A]                       # the neighbors of each inner point
    if not all(pts[k] < pts[k + 1] for k in range(m + 1)):
        return None, "midpoint positions not in 0 < x_1 < ... < x_m < A"
    if not (all(q > 0 for q in qs) and sum(qs) < 1):
        return None, "midpoint masses not positive or w <= 0"
    conc = s.get("concavity")
    if not (isinstance(conc, list) and len(conc) == m and all(_pair(c) for c in conc)):
        return None, "concavity intervals: one pair of numbers per inner point"
    for k, (uL, uR) in enumerate(conc):
        if not (uL < 0 < uR and pts[k] < xs[k] + uL and xs[k] + uR < pts[k + 2]):
            return None, f"concavity interval of x_{k + 1} not strictly between its neighbors"
    if ("delta0" in s) != bool(z0):
        return None, "delta0 present without a mass at the origin, or missing"
    if z0 and not (_num(s["delta0"]) and 0 < s["delta0"] < pts[1]):
        return None, f"delta0 {_r(s['delta0'])} not in (0, {pts[1]:.6g})"
    dA = s.get("deltaA")
    if not (_num(dA) and 0 < dA < A - pts[m]):
        return None, f"deltaA {_r(dA)} not in (0, A - x_m = {A - pts[m]:.6g})"
    segs, skipped = s.get("segments"), s.get("skipped")
    if not (isinstance(segs, list) and all(_pair(g) and 0 <= g[0] < g[1] <= 1 for g in segs)
            and all(segs[i][1] <= segs[i + 1][0] for i in range(len(segs) - 1))):
        return None, "segments"
    if not (type(skipped) is int and skipped >= 0 and len(segs) + skipped == m + 1):
        return None, f"{len(segs)} segments and {_r(skipped)} skipped for {m + 1} bridges"
    return lay, ""


def record_checks(d):
    print("4. records", flush=True)
    meta, steps = d["meta"], d["steps"]
    check("run status is complete", meta.get("status") == "complete", meta.get("status"))
    five, seven = read_steps("five_point_continuation"), read_steps("seven_point_continuation")
    for s in steps:
        if not isinstance(s, dict):
            check(f"step entry {s!r} is a record", False)
            continue
        if s.get("status") != "proved":
            continue
        lay, why = record_shape(s)
        if lay is None:
            check(f"record {s.get('index')}: fields consistent with the layout", False, why)
            continue
        # re-enclosure at a higher precision than the record's (review of 6e02667, V1): a box at a lower precision
        # need not fit inside the stored one; up to three precisions, each 32 bits above the previous
        A = s["A"]
        inside, used, K = False, None, None
        for extra in (32, 64, 96):
            ctx.prec = max(96, int(s["prec"]) + extra)
            try:
                K, _, _ = W.solve(lay, arb(A), [arb(v) for v in s["z_mid"]])
            except (W.StepFail, W.CertError, ZeroDivisionError, RuntimeError, ValueError) as e:
                print(f"    re-solve at {ctx.prec} bits failed: {e}")
                continue
            if len(K) != lay.nz:
                break
            used = ctx.prec
            inside = all(IV(iv).contains(k) for iv, k in zip(s["K_iv"], K))
            if inside:
                break
        # coverage of [0, A] (floating-point diagnostic: the proof is the conservative construction in the driver)
        cov = [(0.0, s.get("delta0", 0.0))]
        cov += [(a * A, b * A) for a, b in s["segments"]]
        cov += [(s["z_mid"][k] + uL, s["z_mid"][k] + uR) for k, (uL, uR) in enumerate(s["concavity"])]
        cov += [(A - s["deltaA"], A)]
        cov.sort()
        reach, gap = 0.0, 0.0
        for a, b in cov:
            gap = max(gap, a - reach)
            reach = max(reach, b)
        check(f"record {s['index']} (A {A:.7g}, {lay.n} points)", inside and gap <= 1e-9 and reach >= A,
              f"root at {used} bits in the stored K: {inside}, largest coverage gap {gap:.1e}")
        if not inside:
            continue
        for rng, n_need, nmap in ((five, 5, [0, 1, 2]), (seven, 7, [1, 0, 3, 2, 4])):
            if rng is None or lay.n != n_need:
                continue
            KR, sR = range_box(rng["steps"], A, nmap)
            if KR is None:
                continue
            meet = len(KR) == len(K) == lay.nz and all(iv.contains(k) for iv, k in zip(KR, K))
            check(f"  record {s['index']} inside the range box of the {n_need}-point step "
                  f"[{float(arb(sR['lo_exact']).mid()):.8f}, {float(arb(sR['hi_exact']).mid()):.8f}]", meet)
    ctx.prec = 80


def main(fd_only=False, tag=""):
    t0 = time.perf_counter()
    R = recs_by_index()
    ctx.prec = 128
    print("1. layouts", flush=True)
    for i in FD_RECORDS:
        layout_checks(R[i])
    print("2. Jacobian columns (128 bits)", flush=True)
    for i in FD_RECORDS:
        cols = None
        if i in FD_HEAVY:
            lay = W.Layout(R[i]["m"], R[i]["z0"])
            cols = [0, lay.m - 1, lay.m, lay.nz - 1]
        for off in (False, True):
            column_checks(R[i], off=off, cols=cols)
    print("3. agreement with the five- and seven-point drivers (128 bits)", flush=True)
    for off in (False, True):
        agree_five(R[16], off)
        agree_seven(R[24], off)
    if not fd_only:
        d = read_steps("pointwise_support_real" + tag)
        if d is not None:
            record_checks(d)
        else:
            print(f"4. skipped: no step file pointwise_support_real{tag}_steps.json")
    print("5. Taylor forms of the sign checks against point values (128 bits)", flush=True)
    ctx.prec = 128
    for i in TAYLOR_RECORDS:
        taylor_checks(R[i])
    sharpness_checks()
    ctx.prec = 80
    print(f"\n{len(FAIL)} failed checks{': ' + ', '.join(FAIL) if FAIL else ''}; {time.perf_counter() - t0:.0f} s")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd-only", action="store_true")
    ap.add_argument("--tag", default="", help="suffix of the step file, as given to the driver (e.g. _quick)")
    a = ap.parse_args()
    sys.exit(main(fd_only=a.fd_only, tag=a.tag))
