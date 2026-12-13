"""Independent checks of the capacity-gap records capacity_gap_{real,quad}_steps.json (merge_capacity_gap.py), the
certified enclosures C in [I(P), I(P) + eps] of P1 (real channel) and P2 (quadrature channel). A diagnostic, not part
of any proof: the checks can expose errors in the bookkeeping or in the saved records; passing them does not prove the
code correct.

  0. sources, before anything of this folder is imported: each record fingerprints exactly the six files of
     capacity_gap.SOURCES, and every file equals its fingerprint. capacity_gap.SOURCES omits two files that
     quadrature_two_ring.py imports, five_point_continuation.py and four_point_continuation.py: they are checked
     against PINNED, their SHA-256 at the runs (both unchanged since 2026-11-25; the runs are of 2026-12-04).
     The modules of this folder are then imported, in this process and in every worker, by a loader that reads
     the file, checks its SHA-256 again and compiles those bytes: bytecode caches are never read, a fingerprinted
     file gone after the check is an error (never a fall-through to another loader), and a module of this folder
     without a fingerprint is refused. Before the work (and after a replay) every worker of the pool must answer
     within --ready-timeout seconds with no problem (initializer error, refused import, module not checked).
Then the cheap checks of every record, before any numerical work (none if one of them fails):
  1. provenance: strict JSON (no NaN or Infinity), status "complete", the parameters (precision, degree, pieces,
     H0, HMIN) of the published runs, integers where integers, the inputs file equal to its SHA-256, every input
     proved exactly once (a nonempty record) and equal to the saved input, every input a distribution on [0, A]
     (or [0, R]): A > 0, 0 < x_1 < ... < x_k < A, masses > 0, m0 in (0, 1) if any, inner mass below 1, and the
     saved domain equal to the exact A (or R) of the input;
  2. runs: every row refers to a piece of the record (run_id), its index is one requested by that piece and its
     tolerance is the piece's, a finite positive decimal;
  3. claims: finite values only, I_lo <= I_hi, 0 <= eps <= tolerance of the run, the saved decimal eps not below
     the binary64 one, the outward ends of C, binary64 and decimal, C_lo <= I_lo / ln 2 and
     C_hi >= (I_hi + eps) / ln 2 at 256 bits, nodes = cells + 1 >= 2, rounds >= 1, and the record's maximum of eps.
Then the numerical checks:
  4. I(P) at another precision: sum_k p_k i(x_k) over the support, enclosed at --prec bits (default 128) with the
     information density of kkt_arb.GaussMix (real) or ring_mix_arb.RingMix (quadrature), must overlap the saved
     exact interval of I(P);
  5. sampled points: at the support points, the origin, the midpoints between 0 and the support points and between
     consecutive support points, and --points seeded random points of [0, A] (or [0, R]) per input, the lower end
     of the enclosure of g = i - I(P) must be at most eps. A lower end above eps would contradict g <= eps;
     passing is no proof of it;
  6. replay (--replay, default the first input of each channel): capacity_gap.certify_input run again on the
     saved input with the parameters of the record must give the same I(P), eps, nodes, cells and rounds. The
     same algorithm runs again: a regression check, not an independent one.

Run: .venv/bin/python -I -B certify/verify_capacity_gap.py [real|quad|all] [--workers 8] [--prec 128]
     [--points 4] [--replay 0] [--seed 1] [--ready-timeout 120]
"""
import argparse
import hashlib
import importlib.abc
import importlib.machinery
import json
import math
import multiprocessing as mp
import os
import random
import re
import sys
import time
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []
PUBLISHED = {"prec_bits": 96, "degree": 9, "npieces": 32, "h0": "1/4", "hmin": "2^-14"}
SOURCES = {"capacity_gap.py", "ring_mix_arb.py", "kkt_arb.py", "quadrature_two_point.py", "quadrature_two_ring.py",
           "certio.py"}
PINNED = {"five_point_continuation.py": "9b0852a33bd8bd4c91294d0df3bceacd547885d3e57e5b884c5675e0c14466ad",
          "four_point_continuation.py": "56de285c9510d3ff07b7059f77fe14a58b6d2ed7da247f861d17a994c265035c"}
ROW = {"index", "status", "rec", "domain_exact", "I_nats_exact", "eps_nats_upper", "eps_nats_str_up", "C_bits",
       "C_bits_str", "nodes", "cells", "rounds", "tol_nats", "run_id"}
HEX64 = re.compile(r"[0-9a-f]{64}")
DEC = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
DYA = re.compile(r"(-?\d+)\*2\^(-?\d+)")


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)
    return ok


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def strict_json(raw):
    def no_constant(c):
        raise ValueError(f"nonstandard JSON constant {c}")
    return json.loads(raw, parse_constant=no_constant)


# --- the modules of this folder, from their checked bytes ------------------------------------------------------
NAMES = set()            # the fingerprinted modules, fixed at _install: classified by the manifest, not by the files
INIT_ERROR = []          # an initializer that failed in this worker (a raising initializer would respawn forever)
REFUSED = []             # imports refused in this process
CENSUS_SLEEP = 0.02      # seconds per census probe


class Checked(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports the fingerprinted modules of this folder from the bytes of their file after checking the SHA-256 (no
    .pyc is ever read; a missing file is an error, never a fall-through to another loader); any other module of this
    folder is refused."""

    def __init__(self, hashes):
        self.hashes = hashes

    def find_spec(self, name, path=None, target=None):
        if path is not None:
            return None
        if name in NAMES:
            return importlib.machinery.ModuleSpec(name, self, origin=os.path.join(HERE, name + ".py"))
        if name not in sys.stdlib_module_names and _in_folder(name):
            REFUSED.append(name)
            raise ImportError(f"{name} of {HERE} has no fingerprint")
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        f = module.__spec__.origin
        try:
            with open(f, "rb") as g:
                data = g.read()
        except OSError as e:
            REFUSED.append(module.__name__)
            raise ImportError(f"{os.path.basename(f)} unreadable after the check: {e}") from None
        if hashlib.sha256(data).hexdigest() != self.hashes[os.path.basename(f)]:
            REFUSED.append(module.__name__)
            raise ImportError(f"{os.path.basename(f)} changed after the check")
        module.__file__ = f
        exec(compile(data, f, "exec", dont_inherit=True), module.__dict__)


def _in_folder(name):
    """A file or folder of this one that an ordinary finder could import as <name> (.py, .pyc, extension, package)."""
    b = os.path.join(HERE, name)
    return os.path.isdir(b) or any(os.path.exists(b + x) for x in importlib.machinery.all_suffixes())


def _local(name):
    return name in NAMES or (name not in sys.stdlib_module_names and _in_folder(name))


def _install(hashes):
    """Before any module of this folder is imported (a spawned process imports nothing of it by itself)."""
    NAMES.update(f[:-3] for f in hashes)
    early = [n for n in sys.modules if _local(n)]
    if early:
        raise ImportError(f"imported before the loader: {early}")
    sys.meta_path.insert(0, Checked(hashes))


def origins_ok(_=None):
    """Every module of this folder in this process came through the checking loader, none was refused, and the
    initializer ran."""
    return not INIT_ERROR and not REFUSED and all(isinstance(getattr(sys.modules[n].__spec__, "loader", None), Checked)
                                  for n in list(sys.modules) if _local(n))


def census(_):
    """(pid, problems) of the worker: initializer errors, refused imports, modules not from the checking loader. The
    short sleep spreads a batch over the workers that are ready."""
    time.sleep(CENSUS_SLEEP)
    bad = [n for n in list(sys.modules) if _local(n)
           and not isinstance(getattr(sys.modules[n].__spec__, "loader", None), Checked)]
    return os.getpid(), INIT_ERROR + [f"refused {n}" for n in REFUSED] + [f"not checked: {n}" for n in bad]


def workers_ok(pool, n, timeout):
    """(ok, detail): census answers taken one by one as they come (unordered, each wait bounded by one deadline for
    the whole call), new batches of 2n probes while some live worker of the pool has not answered. Done when every
    live worker has answered with no problem; a problem stops at the answer that reports it; a worker still
    starting at the deadline is a timeout, told apart from a problem; an answer from a pid no longer in the pool (a
    worker replaced) is a failure. Probes left in a batch run later in the pool (0.02 s each, nothing changed)."""
    seen, end, it = set(), time.monotonic() + timeout, None
    while True:
        live = {p.pid for p in pool._pool}
        if seen - live:
            return False, f"answers from pids {sorted(seen - live)} no longer in the pool (a worker was replaced)"
        if len(live) == n and live <= seen:
            return True, f"{n}/{n} workers ready"
        left = end - time.monotonic()
        if left <= 0:
            return False, (f"timeout after {timeout:g} s: {len(seen & live)}/{n} workers ready, no problem in their "
                           "answers")
        if it is None:
            it = pool.imap_unordered(census, range(2 * n), chunksize=1)
        try:
            pid, probs = it.next(timeout=left)
        except StopIteration:
            it = None
            continue
        except mp.TimeoutError:
            continue
        if probs:
            return False, f"worker {pid} problems {probs}"
        seen.add(pid)


# --- worker side ------------------------------------------------------------------------------------------------
def _init(prec, hashes):
    try:
        _install(hashes)
        from flint import ctx
        ctx.prec = prec
    except Exception as e:
        INIT_ERROR.append(repr(e))


def _init_replay(prec, hashes):
    try:
        _install(hashes)
        import capacity_gap                     # with all it imports: no import is left for the tasks
        capacity_gap._init(prec)
    except Exception as e:
        INIT_ERROR.append(repr(e))


def _density(channel, rec):
    from flint import arb
    if channel == "real":
        from kkt_arb import GaussMix
        A = arb(rec["A"])
        xs, ms = [arb(x) for x in rec["xs"]], [arb(m) for m in rec["ms"]]
        m0 = None if rec["m0"] is None else arb(rec["m0"])
        w = 1 - sum(ms, arb(0)) - (m0 if m0 is not None else 0)
        pts = [-A] + [-x for x in reversed(xs)] + ([arb(0)] if m0 is not None else []) + xs + [A]
        prb = [w / 2] + [m / 2 for m in reversed(ms)] + ([m0] if m0 is not None else []) + [m / 2 for m in ms] + [w / 2]
        mix = GaussMix(pts, prb, A)
        sup = (([arb(0)] if m0 is not None else []) + xs + [A], ([m0] if m0 is not None else []) + ms + [w])
        return mix.i, sup, A
    from ring_mix_arb import RingMix
    obj = RingMix(rec["R"], rec["xs"], rec["ms"], rec["m0"])
    pts = ([arb(0)] if obj.p0 > 0 else []) + obj.radii + [obj.R]
    prb = ([obj.p0] if obj.p0 > 0 else []) + obj.masses + [obj.w]
    return obj.i, (pts, prb), obj.R


def _exact(v):
    m, e = v.man_exp()
    return [int(m), int(e)]


def _point(task):
    """(channel, rec, x as a decimal string or 'support k') -> exact [lower, upper] of i(x) (mantissa, exponent),
    and whether the modules of this folder in the worker came through the checking loader."""
    from flint import arb
    channel, rec, x = task
    i, (pts, _), _ = _density(channel, rec)
    xv = pts[int(x.split()[1])] if x.startswith("support") else arb(x)
    v = i(xv)
    return _exact(arb(v.lower())), _exact(arb(v.upper())), origins_ok()


# --- cheap checks of one record ---------------------------------------------------------------------------------
def _flt(v):
    return type(v) is float and math.isfinite(v)


def _dec(s):
    return isinstance(s, str) and DEC.fullmatch(s) is not None


def _int(v, lo):
    return type(v) is int and v >= lo


def _dya(s):
    """Exact value of an 'm*2^e' string, or None."""
    t = DYA.fullmatch(s) if isinstance(s, str) else None
    return None if t is None else Fraction(int(t[1])) * Fraction(2) ** int(t[2])


def _arb_dya(s):
    from flint import arb, fmpz
    t = DYA.fullmatch(s)
    return arb(fmpz(int(t[1]))) * arb(2) ** int(t[2])


def _num(v):
    return _flt(v) or type(v) is int                          # A = 1 is saved as an integer


def _admissible(r, key):
    """The input is a distribution on [0, D] (exact rationals): D > 0, 0 < x_1 < ... < x_k < D, masses > 0,
    m0 None or in (0, 1), total inner mass below 1."""
    if not (isinstance(r, dict) and "m0" in r and isinstance(r.get("xs"), list) and isinstance(r.get("ms"), list)):
        return False
    D, xs, ms, m0 = r.get(key), r["xs"], r["ms"], r["m0"]
    if not (_num(D) and len(xs) == len(ms) and all(_num(v) for v in xs + ms) and (m0 is None or _num(m0))):
        return False
    F = Fraction
    return all(F(u) < F(v) for u, v in zip([0] + xs, xs + [D])) and all(F(m) > 0 for m in ms) \
        and (m0 is None or 0 < F(m0) < 1) and sum(map(F, ms), F(m0 or 0)) < 1


def _form(s, channel, n):
    """Problems of form of one row (fields, types, finite values, number syntax), [] if none."""
    if not isinstance(s, dict) or not ROW <= set(s):
        return ["fields"]
    p = []
    if not _int(s["index"], 0) or s["index"] >= n:
        p.append("index")
    if not _admissible(s["rec"], "A" if channel == "real" else "R"):
        p.append("rec")
    for k in ("domain_exact", "I_nats_exact"):
        if not (isinstance(s[k], list) and len(s[k]) == 2 and all(_dya(v) is not None for v in s[k])):
            p.append(k)
    if not _flt(s["eps_nats_upper"]):
        p.append("eps_nats_upper")
    if not (isinstance(s["C_bits"], list) and len(s["C_bits"]) == 2 and all(_flt(v) for v in s["C_bits"])):
        p.append("C_bits")
    if not (isinstance(s["C_bits_str"], list) and len(s["C_bits_str"]) == 2 and all(_dec(v) for v in s["C_bits_str"])):
        p.append("C_bits_str")
    for k in ("eps_nats_str_up", "tol_nats"):
        if not _dec(s[k]):
            p.append(k)
    if not (_int(s["nodes"], 2) and _int(s["cells"], 1) and _int(s["rounds"], 1) and s["cells"] == s["nodes"] - 1):
        p.append("nodes/cells/rounds")
    if not isinstance(s["run_id"], str):
        p.append("run_id")
    return p


def preflight(channel, d, replay):
    """Checks 1-3 of one record: its rows for the numerical checks, or None."""
    from flint import arb, ctx
    n0 = len(FAIL)
    m, steps = d.get("meta"), d.get("steps")
    if not check(f"{channel}: meta and steps", isinstance(m, dict) and isinstance(steps, list)):
        return None
    # 1. provenance
    check(f"{channel}: status complete", m.get("status") == "complete", m.get("status"))
    check(f"{channel}: record name", m.get("name") == f"capacity_gap_{channel}", m.get("name"))
    for k, v in PUBLISHED.items():
        check(f"{channel}: {k} of the published runs", type(m.get(k)) is type(v) and m.get(k) == v,  # 9.0 is not 9
              f"{m.get(k)!r}")
    try:
        with open(os.path.join(HERE, m["inputs_file"]), "rb") as f:
            raw = f.read()
        inputs = strict_json(raw)["inputs"]
        assert isinstance(inputs, list)
    except (KeyError, TypeError, ValueError, OSError, AssertionError) as e:
        check(f"{channel}: inputs file readable", False, repr(e))
        return None
    check(f"{channel}: inputs file unchanged", hashlib.sha256(raw).hexdigest() == m.get("inputs_sha256"),
          m["inputs_file"])
    n = len(inputs)
    bad = [(k, p) for k, p in ((k, _form(s, channel, n)) for k, s in enumerate(steps)) if p]
    if not check(f"{channel}: rows well formed, finite values, admissible inputs", bool(steps) and not bad,
                 f"failing rows {bad[:5]}" if bad else f"{len(steps)} rows"):
        return None
    idx = [s["index"] for s in steps]
    check(f"{channel}: every input proved exactly once", sorted(idx) == list(range(n))
          and _int(m.get("inputs"), 1) and m["inputs"] == n and all(s["status"] == "proved" for s in steps),
          f"{len(steps)} rows, {n} inputs")
    check(f"{channel}: saved inputs equal the file", all(s["rec"] == inputs[s["index"]] for s in steps))
    key = "A" if channel == "real" else "R"
    check(f"{channel}: saved domain equals the exact {key} of the input",
          all(_dya(v) == Fraction(s["rec"][key]) for s in steps for v in s["domain_exact"]))
    # 2. runs
    pieces, ok = {}, isinstance(m.get("pieces"), list) and len(m["pieces"]) > 0
    for q in m["pieces"] if ok else []:
        ok = ok and isinstance(q, dict) and isinstance(q.get("run_id"), str) and q["run_id"] not in pieces \
            and q.get("status") in ("complete", "INCOMPLETE") and _dec(q.get("tol_nats")) \
            and Fraction(q["tol_nats"]) > 0 and isinstance(q.get("indices"), list) \
            and all(_int(i, 0) for i in q["indices"])
        if ok:
            pieces[q["run_id"]] = q
    if not check(f"{channel}: pieces well formed", ok, f"{len(pieces)} runs"):
        return None
    bad = [s["index"] for s in steps if s["run_id"] not in pieces or s["index"] not in pieces[s["run_id"]]["indices"]
           or s["tol_nats"] != pieces[s["run_id"]]["tol_nats"]]
    check(f"{channel}: rows linked to their runs (run_id, index, tolerance)", not bad,
          f"failing inputs {bad[:10]}" if bad else f"tolerances {sorted({q['tol_nats'] for q in pieces.values()})}")
    # 3. claims
    ctx.prec = 256
    ln2 = arb(2).log()
    bad = []
    for s in steps:
        (Ilo, Ihi), eps = (_dya(v) for v in s["I_nats_exact"]), Fraction(s["eps_nats_upper"])
        ok = Ilo <= Ihi and 0 <= eps <= Fraction(s["tol_nats"]) and Fraction(s["eps_nats_str_up"]) >= eps
        Ilo, Ihi = (_arb_dya(v) for v in s["I_nats_exact"])
        for c_lo, c_hi in (s["C_bits"], s["C_bits_str"]):
            ok = ok and arb(c_lo) <= Ilo / ln2 and arb(c_hi) >= (Ihi + arb(s["eps_nats_upper"])) / ln2
        if not ok:
            bad.append(s["index"])
    check(f"{channel}: eps within the tolerance of its run and outward ends of C", not bad,
          f"failing inputs {bad[:10]}" if bad else f"max eps {max(s['eps_nats_upper'] for s in steps):.3e} nats")
    check(f"{channel}: maximum eps of the record", m.get("max_eps_nats_upper") == max(s["eps_nats_upper"]
                                                                                    for s in steps))
    check(f"{channel}: replay indices are inputs", all(i < n for i in replay), f"{replay}")
    return steps if len(FAIL) == n0 else None


# --- numerical checks of one record -----------------------------------------------------------------------------
def numerical(channel, m, steps, a, replay, hashes, pool):
    from flint import arb, ctx
    print(f"\n== {channel}: numerical checks", flush=True)
    ctx.prec = 256
    rng = random.Random(f"{a.seed}-{channel}")
    tasks, owner = [], []
    for s in steps:
        rec = s["rec"]
        _, (spts, _), Dv = _density(channel, rec)
        D = float(Dv)
        sup = [float(x) for x in spts]
        xs = [f"support {k}" for k in range(len(sup))] + ([] if sup[0] == 0 else ["0.0"])
        xs += [repr((u + v) / 2) for u, v in zip([0.0] + sup[:-1], sup) if v > u]
        xs += [repr(rng.uniform(0, D)) for _ in range(a.points)]
        for x in xs:
            tasks.append((channel, rec, x))
            owner.append((s["index"], x))
    t0 = time.perf_counter()
    if not check(f"{channel}: point workers loaded the checked bytes", *workers_ok(pool, a.workers, a.ready_timeout)):
        return
    res = pool.map(_point, tasks)
    check(f"{channel}: every point task ran on checked bytes", all(r[2] for r in res))
    vals = {}
    for (i, x), (lo, hi, _) in zip(owner, res):
        vals.setdefault(i, []).append((x, arb(lo[0]) * arb(2) ** lo[1], arb(hi[0]) * arb(2) ** hi[1]))
    bad_I, bad_g = [], []
    for s in steps:
        i = s["index"]
        _, (_, prb), _ = _density(channel, s["rec"])
        sv = [(lo, hi) for x, lo, hi in vals[i] if x.startswith("support")]
        Ilo = sum((p * lo for p, (lo, hi) in zip(prb, sv)), arb(0))         # masses are positive
        Ihi = sum((p * hi for p, (lo, hi) in zip(prb, sv)), arb(0))
        Slo, Shi = (_arb_dya(v) for v in s["I_nats_exact"])
        if not (Ilo.lower() <= Shi and Ihi.upper() >= Slo):
            bad_I.append(i)
        eps = arb(s["eps_nats_upper"])
        for x, lo, hi in vals[i]:
            if not (lo - Shi <= eps):                         # lower end of g(x) = i(x) - I(P) at most eps
                bad_g.append((i, x))
    check(f"{channel}: I(P) at {a.prec} bits overlaps the saved enclosure", not bad_I,
          f"failing inputs {bad_I}" if bad_I else f"{len(steps)} inputs")
    check(f"{channel}: no sampled enclosure contradicts g(x) <= eps", not bad_g,
          f"failing {bad_g[:5]}" if bad_g else f"{len(tasks)} points, {time.perf_counter() - t0:.0f} s")
    if replay:
        import capacity_gap as G
        ctx.prec = m["prec_bits"]

        class Quiet:
            def say(self, *args):
                pass
        for i in replay:
            s = next(t for t in steps if t["index"] == i)
            with mp.get_context("spawn").Pool(a.workers, initializer=_init_replay,
                                              initargs=(m["prec_bits"], hashes)) as gp:
                if not check(f"{channel}: replay workers loaded the checked bytes",
                             *workers_ok(gp, a.workers, a.ready_timeout)):
                    continue
                t0 = time.perf_counter()
                r = G.certify_input(channel, s["rec"], gp, m["degree"], arb(s["tol_nats"]), Quiet())
                wok, wdet = workers_ok(gp, a.workers, a.ready_timeout)
            same = (list(G.exact_interval(r["I"])) == s["I_nats_exact"] and G.fup(r["eps"]) == s["eps_nats_upper"]
                    and r["nodes"] == s["nodes"] and r["cells"] == s["cells"] and r["rounds"] == s["rounds"])
            check(f"{channel}: replay of input {i}", same and wok, f"eps {G.fup(r['eps']):.3e} (saved "
                  f"{s['eps_nats_upper']:.3e}), {r['nodes']} nodes, {time.perf_counter() - t0:.0f} s"
                  + ("" if wok else f"; replay workers after the replay: {wdet}"))
        ctx.prec = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["real", "quad", "all"], nargs="?", default="all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prec", type=int, default=128)
    ap.add_argument("--points", type=int, default=4)
    ap.add_argument("--replay", default="0", help="comma-separated input indices, '' for none")
    ap.add_argument("--seed", default="1")
    ap.add_argument("--ready-timeout", type=float, default=120.0, help="seconds for every worker to be ready")
    a = ap.parse_args()
    rep = [v.strip() for v in a.replay.split(",")] if a.replay.strip() else []
    if a.workers < 1 or a.prec < 64 or a.points < 0 or not 0 < a.ready_timeout < math.inf \
            or not all(re.fullmatch(r"\d+", v) for v in rep) or len(set(map(int, rep))) != len(rep):
        ap.error("need --workers >= 1, --prec >= 64, --points >= 0, finite --ready-timeout > 0, "
                 "--replay distinct indices >= 0")
    replay = [int(v) for v in rep]
    t0 = time.perf_counter()
    channels = ["real", "quad"] if a.mode == "all" else [a.mode]
    # 0. sources: nothing of this folder is imported before its hash is checked
    print("== sources", flush=True)
    docs, hashes = {}, dict(PINNED)
    for ch in channels:
        try:                                                  # each record is read once
            with open(os.path.join(HERE, f"capacity_gap_{ch}_steps.json"), "rb") as f:
                docs[ch] = strict_json(f.read())
            src = docs[ch]["meta"]["sources_sha256"]
            ok = isinstance(src, dict) and set(src) == SOURCES and all(isinstance(h, str) and HEX64.fullmatch(h)
                                                                     for h in src.values())
        except (KeyError, TypeError, ValueError, OSError) as e:
            check(f"{ch}: record readable", False, repr(e))
            continue
        if not check(f"{ch}: the record fingerprints exactly {', '.join(sorted(SOURCES))}", ok):
            continue
        for f, h in sorted(src.items()):
            check(f"{ch}: {f} unchanged since the runs", sha(os.path.join(HERE, f)) == h and hashes.get(f, h) == h,
                  h[:12])
            hashes[f] = h
    for f, h in PINNED.items():
        check(f"{f} (imported, not fingerprinted by the runs) unchanged", sha(os.path.join(HERE, f)) == h, h[:12])
    if FAIL:
        print(f"\n{len(FAIL)} failed checks: {'; '.join(FAIL)} (nothing imported)")
        sys.exit(1)
    _install(hashes)
    # 1-3. cheap checks of all records before any numerical work
    rows = {}
    for ch in channels:
        print(f"\n== {ch}: capacity_gap_{ch}_steps.json", flush=True)
        rows[ch] = preflight(ch, docs[ch], replay)
    if FAIL:
        print(f"\n{len(FAIL)} failed checks: {'; '.join(FAIL)} (no numerical work)")
        sys.exit(1)
    # 4-6. numerical checks
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.prec, hashes)) as pool:
        for ch in channels:
            try:
                numerical(ch, docs[ch]["meta"], rows[ch], a, replay, hashes, pool)
            except Exception as e:                            # an import refused, a file gone: a named failure
                check(f"{ch}: numerical checks ran", False, repr(e))
    check("modules of this folder: all from the checked bytes, none refused (main process)", origins_ok(),
          f"refused {REFUSED}" if REFUSED else "")
    print(f"\n{len(FAIL)} failed checks{': ' + '; '.join(FAIL) if FAIL else ''}; {time.perf_counter() - t0:.0f} s")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
