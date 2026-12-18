"""Independent checks of the published continuation runs (ternary, four-, five- and six-point, and the
quadrature runs when present). Not part of any proof: the checks can expose errors in the bookkeeping or in the
saved artifacts; passing them does not prove the code correct. Six-point derivative checks: verify_six_point.py.

For every run:
  1. provenance: status "complete", every source fingerprint equal to the file in the folder of the mode's
     process, every fingerprinted Python module imported from that file, the run_id of the step file present
     in the text log;
  2. artifact sanity: every number finite, every step with a claim, conditional claims exactly on the steps
     the run declares conditional (from the metadata when recorded);
  3. coverage: consecutive steps of each phase share their exact end points (ternary: float summaries);
  4. branch identity (four-, five-, six-point): the driver's own identity_checks re-run on the saved boxes,
     including the start (the prerequisite recorded in the metadata is a complete run of the preceding driver,
     its file is unchanged, and a fresh point Krawczyk root at parameter 0 contains its transition values) and
     the terminal link to the saved Krawczyk box of the transition;
  5. sampled point solutions: at the ends and midpoint of sampled steps, a point Krawczyk enclosure of the
     solution must lie in the saved solution box of the step (four-, five-, six-point), or the point root
     p0(R) in the saved bracket (quadrature (R2, R3]), whose R2 prerequisite and R3 transition are replayed.

Mode tslopes (the certified transition slopes E' > 0 of T1, verify_tslopes): every certificate
transition_slopes_quad_<tag>_<attempt> complete, its sources either the current files or recorded versions
in the history of HEAD, its table and regression references unchanged; every transition of the table proved
exactly once, with E' > 0, beta < 1 and negative KKT cell bounds; a fresh replay of R2 and R3.

Mode segments (verify_segments): at every step of the scalar Krawczyk drivers (four- to eight-point), the recorded
center with the claimed parameter ball is a feasible input (masses >= 0, points in [-A, A]), checked at the two exact
ends of the ball; the ternary brackets lie in [0, 1]. The bounds of kkt_arb hold at feasible inputs only, and the
mean value segments of the parametric Krawczyk test run from that center (Paper A, Sec. IV-B).

Run: .venv/bin/python certify/verify_runs.py [ternary|four|five|six|qtwo|all|qring|qring_quick|seven|seven_quick|
     qthree|qthree_quick|qthreering|qthreering_quick|eight|qfour|tslopes|segments]

Every mode runs in a fresh process (python -I -B, no PYTHON* variables) on a copy of this folder without
bytecode caches (snapshot()), so that the code that runs is the code whose sha256 is checked: no module of
the folder is loaded before, and no cached bytecode can stand in for a source. In the copy, a Python source
whose current version differs from the fingerprint of the mode's run is replaced by its recorded version
from the git history of HEAD, when there is one and the source is stageable() (a flat file name of this
folder, not a standard-library name, and not one of PROTECTED: the checker verify_runs.py and its helper
certio.py always stay the current ones). A changed data entry is never replaced: it fails provenance. The
launching process imports no certify module. The copy also holds docs/tables (the transition table of
tslopes), and the mode's process is told the launcher's checkout (ACC_VERIFY_REPO) for read-only git queries.
"""
import hashlib
import gzip
import importlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time

CHILD = os.environ.get("ACC_VERIFY_CHILD") == "1"       # the process of one mode, on a snapshot
if CHILD:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from flint import arb, ctx  # noqa: E402
    from certio import IV, CertError, box_contains, exact_interval, _dyadic  # noqa: E402,F401

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAIL.append(name)


def _finite(x):
    if isinstance(x, float):
        return math.isfinite(x)
    if isinstance(x, (list, tuple)):
        return all(_finite(v) for v in x)
    if isinstance(x, dict):
        return all(_finite(v) for v in x.values())
    return True


def read_steps(name):
    """<name>_steps.json, or its compressed copy <name>_steps.json.gz (large step files, such as the seven-point
    one, are stored gzipped in the repository)."""
    p = os.path.join(HERE, f"{name}_steps.json")
    if os.path.exists(p):
        return json.load(open(p))
    with gzip.open(p + ".gz", "rt") as f:
        return json.load(f)


def load(name):
    d = read_steps(name)
    txt = open(os.path.join(HERE, f"{name}.txt")).read()
    return d["meta"], d["steps"], txt


def schema(name, steps, dim, modes, fields=("K_iv", "Zhi_box", "lo_exact", "hi_exact")):
    """The step format of the current drivers (F02); older artifacts fail here, cleanly (review of 5791d16,
    item 6). No conversion from the decimal K_box: it may be wider than the validated domain. K_iv and Zhi_box
    have the dimension of the unknowns, and every phase has steps (review of 8c2fb34, finding 4)."""
    bad = [k for k, s in enumerate(steps) if not all(f in s for f in fields)
           or not (isinstance(s["K_iv"], list) and len(s["K_iv"]) == dim)
           or not (isinstance(s["Zhi_box"], list) and len(s["Zhi_box"]) == dim)]
    empty = [m for m in modes if not any(s.get("mode") == m for s in steps)]
    unknown = sorted({str(s.get("mode")) for s in steps} - set(modes))        # review of 3879d91, R3
    ok = bool(steps) and not bad and not empty and not unknown
    check(f"{name}: current step format ({', '.join(fields)}, dimension {dim}, phases {', '.join(modes)})", ok,
          f"{len(bad)} malformed steps, phases without steps {empty}, unknown modes {unknown}")
    return ok


def start_root(name, meta, key, producer, keys, solve, chk=None):
    """The start of a continuation (review of 5791d16, item 2): returns Z0 for identity_checks, or None after a
    failed check. solve(guess) is the driver's point Krawczyk solve at parameter 0. Also used by
    verify_six_point.py, which imports this module outside a snapshot process (where the top-level imports of
    flint and certio are skipped): hence the local imports."""
    from flint import arb
    from certio import CertError, check_prerequisite, read_prerequisite, prerequisite_meta  # noqa: F401
    chk = chk or check
    pm = meta.get(key)
    if not pm:
        chk(f"{name}: prerequisite recorded in the metadata ({key})", False)
        return None
    # review of 8c2fb34, finding 2: the records checked are those of the file whose hash is compared, and the
    # copies in the metadata must be the same records
    pre = read_prerequisite(pm["file"])
    if pre is None:
        chk(f"{name}: prerequisite {pm['file']} present", False)
        return None
    chk(f"{name}: prerequisite {pm['file']} unchanged since the run", pre["sha256"] == pm["sha256"], pm["sha256"][:16])
    same = prerequisite_meta(pre) == pm
    chk(f"{name}: the metadata copies the records of {pm['file']}", same)
    if pre["sha256"] != pm["sha256"] or not same:
        return None
    try:
        c = check_prerequisite(pre, producer, keys)
    except CertError as e:
        chk(f"{name}: prerequisite {pm['file']}", False, str(e))
        return None
    try:
        Z = solve([arb(c[k_].mid()) for k_ in keys])
    except Exception as e:                  # review of 8c2fb34, finding 3: a failed solve is a failed check
        chk(f"{name}: point solve at 0", False, f"{type(e).__name__}: {e}")
        return None
    ok = len(Z) == len(keys) and all(Z[j].contains(c[k_]) for j, k_ in enumerate(keys))
    chk(f"{name}: the start root at 0 contains the certified {', '.join(keys)}", ok)
    return Z if ok else None


REPO = os.path.dirname(HERE)


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _file_sha(path):
    return _sha(open(path, "rb").read()) if os.path.exists(path) else None


def _recorded_version(src, h, repo=REPO):
    """(commit, bytes) of the most recent version of certify/<src> whose sha256 is h, among the commits reachable
    from HEAD that touch the file (git log --full-history, so that versions on merged branches are found;
    unmerged branches are not searched), or None (not a git checkout, or no such version)."""
    rel = f"certify/{src}"
    try:
        log = subprocess.run(["git", "log", "--full-history", "--format=%H", "HEAD", "--", rel], cwd=repo,
                             capture_output=True, check=True, text=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return None
    for c in log:
        r = subprocess.run(["git", "show", f"{c}:{rel}"], cwd=repo, capture_output=True)
        if r.returncode == 0 and _sha(r.stdout) == h:
            return c, r.stdout
    return None


def _fingerprints(name):
    """sources_sha256 of the run <name> (from its step file), or {} when it cannot be read: the mode's process
    then reports the missing or unreadable artifacts."""
    try:
        return read_steps(name)["meta"].get("sources_sha256", {})
    except Exception:
        return {}


# the checker of every mode is the current, reviewed one: its entry point and the helpers it imports at startup
# are never replaced by recorded versions (a changed fingerprint of one of them fails provenance instead)
PROTECTED = ("verify_runs.py", "certio.py")
_FLAT_PY = re.compile(r"[A-Za-z0-9_]+\.py")


def stageable(src):
    """A fingerprint entry that may be staged at its recorded version: a flat Python file name of this folder
    (no directory part, no alias), not protected, and not the name of a standard-library module."""
    return (isinstance(src, str) and _FLAT_PY.fullmatch(src) is not None and src not in PROTECTED
            and src[:-3] not in sys.stdlib_module_names)


def staging(k):
    """{src: (sha256, commit, bytes)}: the stageable() sources of the run of mode k whose file here differs from
    the fingerprint and whose recorded version is in the history of HEAD. Anything else that differs is left
    as is, and fails provenance in the mode's process."""
    staged = {}
    for src, h in _fingerprints(MODE_RUN[k]).items():
        if stageable(src) and _file_sha(os.path.join(HERE, src)) != h:
            rv = _recorded_version(src, h)
            if rv is not None:
                staged[src] = (h, rv[0], rv[1])
    return staged


def snapshot(k):
    """Run mode k in a fresh process (python -I -B, no PYTHON* variables, cwd in the copy) on a copy of this
    folder (sources and certificates, so that the files located next to the drivers are there; no
    __pycache__, *.partial.*, *.log), with the sources of staging(k) at their recorded bytes. Returns the exit
    status of the process (0: no failed check), or None when the process is not launched because a protected
    file of the copy differs from the launcher's (the failed check is recorded)."""
    staged = staging(k)
    with tempfile.TemporaryDirectory(prefix="verify_snapshot_") as tmp:
        tdir = os.path.join(tmp, "certify")
        shutil.copytree(HERE, tdir, ignore=shutil.ignore_patterns("__pycache__", "*.partial.*", "*.log"))
        tables = os.path.join(REPO, "docs", "tables")
        if os.path.isdir(tables):           # data read by drivers as ../docs/tables (tslopes)
            shutil.copytree(tables, os.path.join(tmp, "docs", "tables"))
        for src, (h, c, b) in staged.items():
            dest = os.path.realpath(os.path.join(tdir, src))
            if not stageable(src) or os.path.dirname(dest) != os.path.realpath(tdir):
                check(f"{k}: {src!r} is a stageable file of the folder", False)
                continue
            with open(dest, "wb") as f:
                f.write(b)
            check(f"{k}: {src} staged at its recorded version", _file_sha(dest) == h,
                  f"{h[:16]}, from commit {c[:12]}")
        same = all(_file_sha(os.path.join(tdir, f)) == _file_sha(os.path.join(HERE, f)) is not None
                   for f in PROTECTED)
        check(f"{k}: checker and its helpers in the copy identical to this launcher's", same)
        if not same:                    # never run a checker other than the current one
            return None
        env = {key: v for key, v in os.environ.items() if not key.startswith("PYTHON")}
        env["ACC_VERIFY_CHILD"] = "1"
        env["ACC_VERIFY_REPO"] = REPO       # read-only git queries of the mode's process (tslopes)
        r = subprocess.run([sys.executable, "-I", "-B", os.path.join(tdir, "verify_runs.py"), k], cwd=tmp, env=env)
    return r.returncode


def fresh_process(k):
    """In the mode's process, before anything else: the conditions under which the hashed files are the code
    that runs. True when they all hold."""
    n0 = len(FAIL)
    check(f"{k}: isolated process without bytecode writing", bool(sys.flags.isolated and sys.flags.dont_write_bytecode)
          and sys.pycache_prefix is None)
    check(f"{k}: no bytecode cache in the folder", not os.path.exists(os.path.join(HERE, "__pycache__")))
    local = sorted(m for m, mod in sys.modules.items() if os.path.dirname(os.path.realpath(
        getattr(mod, "__file__", None) or "/")) == os.path.realpath(HERE))
    check(f"{k}: only the verifier and certio loaded from the folder so far", local == ["__main__", "certio"],
          ", ".join(local))
    return len(FAIL) == n0


def provenance(name, meta, steps, txt):
    check(f"{name}: status complete", meta.get("status") == "complete", meta.get("status"))
    for src, h in meta["sources_sha256"].items():
        path = os.path.join(HERE, src)
        check(f"{name}: {src} unchanged since the run", _file_sha(path) == h, h[:16])
        if src.endswith(".py") and os.path.exists(path):      # the module that runs is that file
            try:
                m = importlib.import_module(src[:-3])
                ok = os.path.realpath(m.__file__) == os.path.realpath(path)
                where = m.__file__
            except Exception as e:                            # a module that cannot be imported fails
                ok, where = False, f"{type(e).__name__}: {e}"
            check(f"{name}: {src} imported from this folder", ok, "" if ok else where)
    check(f"{name}: text log and step file from the same run", meta.get("run_id", "?") in txt, meta.get("run_id"))
    check(f"{name}: all numbers finite", all(_finite(s) for s in steps), f"{len(steps)} steps")
    check(f"{name}: every step has a claim", all(s.get("claim") for s in steps))


def _is_gap(x, y, g, f_hi="hi_exact", f_lo="lo_exact"):
    """The break between consecutive steps x, y is the range (g[0], g[1]) left out of a quick run: x ends at g[0]
    and y starts at g[1] (decimal balls, or exact end points with f_hi="hi_iv", f_lo="lo_iv")."""
    get = (lambda v: arb(v)) if f_hi == "hi_exact" else (lambda v: IV(v))       # noqa: E731
    return bool(get(x[f_hi]).contains(arb(g[0])) and get(y[f_lo]).contains(arb(g[1])))


def tiling(name, steps, modes, gaps=None):
    """Consecutive steps of each phase share their end points. gaps = {mode: (g0, g1)} (three-ring quick run): the
    one break of that phase must be exactly the range left out, once; None: no break allowed (the former check)."""
    for mode in modes:
        ss = [s for s in steps if s.get("mode", mode) == mode]
        brk = [k for k in range(len(ss) - 1) if ss[k]["hi_exact"] != ss[k + 1]["lo_exact"]]
        g = (gaps or {}).get(mode)
        if g is None:
            check(f"{name}: {mode}-steps contiguous", not brk, f"{len(ss)} steps, gaps {brk[:3]}")
        else:
            ok = len(brk) == 1 and _is_gap(ss[brk[0]], ss[brk[0] + 1], g)
            check(f"{name}: {mode}-steps contiguous except for the range ({g[0]}, {g[1]}) left out of the quick run",
                  ok, f"{len(ss)} steps, breaks {brk[:3]}")


def sampled_roots(name, steps, solve, n=16, seed=3):
    """solve(step, param_exact) -> list of point enclosures of the unknowns; must lie in the saved box."""
    rnd = random.Random(seed)
    idx = sorted(set([0, len(steps) - 1] + rnd.sample(range(len(steps)), min(n, len(steps)))))
    bad = []
    for i in idx:
        s = steps[i]
        lo, hi = arb(s["lo_exact"]), arb(s["hi_exact"])
        for par in (lo, (lo + hi) / 2, hi):
            Z = solve(s, arb(par.mid()))
            if len(Z) != len(s["K_iv"]) or not box_contains(s["K_iv"], Z):     # every coordinate
                bad.append(i)
                break
    check(f"{name}: point solutions inside the saved boxes ({len(idx)} sampled steps)", not bad, f"bad {bad[:5]}")


def verify_ternary():
    name = "ternary_continuation"
    meta, steps, txt = load(name)
    provenance(name, meta, steps, txt)
    gaps = [k for k in range(len(steps) - 1) if steps[k]["Ahi"] != steps[k + 1]["Alo"]]
    check(f"{name}: steps contiguous (float summaries)", not gaps, f"{len(steps)} steps")
    nc = sum(1 for s in steps if s["claim"] != "all A in the ball")
    check(f"{name}: conditional steps only at the end", all(s["claim"] != "all A in the ball" for s in steps[-nc:]) if nc else True,
          f"{nc} conditional")


def verify_four():
    import four_point_continuation as F
    name = "four_point_continuation"
    meta, steps, txt = load(name)
    provenance(name, meta, steps, txt)
    if not schema(name, steps, 2, ("u", "a")):
        return
    tiling(name, steps, ("u", "a"))
    ctx.prec = 80
    Z0 = start_root(name, meta, "prerequisite_A2", "ternary_continuation", ("A2", "p0_A2"),
                    lambda g: F.z_point(arb(0), g)[0])
    check(f"{name}: A3 Krawczyk box recorded", "Xbox" in meta)
    if Z0 is None:
        check(f"{name}: branch identity (needs the start root)", False, "skipped: the start was not verified")
        return
    try:
        n = F.identity_checks(steps, 0.05, [IV(v) for v in meta["Xbox"]] if "Xbox" in meta else None, Z0=Z0)
        check(f"{name}: branch identity on the saved boxes", True,
              f"{n} links: the start, the u-a switch" + (", the A3 box" if "Xbox" in meta else ""))
    except Exception as e:
        check(f"{name}: branch identity", False, str(e))

    def solve(s, par):
        a = par.sqrt() if s["mode"] == "u" else par
        Z, _ = F.z_point(a, [arb(s["A_mid"]), arb(s["q_mid"])])
        return Z
    sampled_roots(name, steps, solve)


def verify_five():
    import five_point_continuation as F
    name = "five_point_continuation"
    meta, steps, txt = load(name)
    provenance(name, meta, steps, txt)
    if not schema(name, steps, 3, ("p", "A")):
        return
    tiling(name, steps, ("p", "A"))
    ctx.prec = 80
    Z0 = start_root(name, meta, "prerequisite_A3", "four_point_continuation", ("A3", "a_A3", "q_A3"),
                    lambda g: F.z_point(arb(0), g, "p")[0])
    check(f"{name}: A4 Krawczyk box recorded", "Xbox" in meta)
    if Z0 is None:
        check(f"{name}: branch identity (needs the start root)", False, "skipped: the start was not verified")
        return
    try:
        n = F.identity_checks(steps, [IV(v) for v in meta["Xbox"]] if "Xbox" in meta else None, Z0=Z0)
        check(f"{name}: branch identity on the saved boxes", True, f"{n} links: the start" + (", the A4 box" if "Xbox" in meta else ""))
    except Exception as e:
        check(f"{name}: branch identity", False, str(e))

    def solve(s, par):
        Z, _ = F.z_point(par, [arb(x) for x in s["z_mid"]], s["mode"])
        return Z
    sampled_roots(name, steps, solve)


def verify_six():
    import six_point_continuation as S
    name = "six_point_continuation"
    meta, steps, txt = load(name)
    provenance(name, meta, steps, txt)
    if not schema(name, steps, 4, ("u", "b")):
        return
    tiling(name, steps, ("u", "b"))
    ctx.prec = 80
    Z0 = start_root(name, meta, "prerequisite_A4", "five_point_continuation", ("A4", "a_A4", "q_A4", "p_A4"),
                    lambda g: S.z_point(arb(0), g)[0])
    if Z0 is None:
        check(f"{name}: branch identity (needs the start root)", False, "skipped: the start was not verified")
        return
    try:
        n = S.identity_checks(steps, meta["b_switch"], [IV(v) for v in meta["Xbox"]], Z0=Z0)
        check(f"{name}: branch identity on the saved boxes", True, f"{n} links: the start, the u-b switch, the A5 box")
    except Exception as e:
        check(f"{name}: branch identity", False, str(e))

    def solve(s, par):
        b = par.sqrt() if s["mode"] == "u" else par
        Z, _ = S.z_point(b, [arb(x) for x in s["z_mid"]])
        return Z
    sampled_roots(name, steps, solve)


def verify_qtwo():
    """Quadrature (R2, R3]: provenance and tiling; the R2 prerequisite (the records copied in the metadata are
    those of the file, its 128-bit R2 lies in the ball used by the driver, compared at 200 bits, and the first
    ball straddles R2); a fresh replay of the R3 transition (80-bit Krawczyk ball X with the signs of H at its
    ends, 128-bit enclosure inside X, equal to the saved one); the conditional claims exactly on the steps from
    X.lower() on, and the last step past R3; sampled point roots p0(R) inside the saved brackets."""
    import quadrature_two_point as Q
    name = "quadrature_two_point"
    meta, steps, txt = load(name)
    provenance(name, meta, steps, txt)
    gaps = [k for k in range(len(steps) - 1) if steps[k]["hi_exact"] != steps[k + 1]["lo_exact"]]
    check(f"{name}: steps contiguous", not gaps, f"{len(steps)} steps")
    check(f"{name}: the first step is restricted to R > R2", steps[0]["claim"].startswith("only R > R2")
          or steps[0]["claim"].startswith("only R2"), steps[0]["claim"])
    # R2 prerequisite (review of 81cc64f, R2): the same checks as the producer, on the file whose fingerprint
    # the run recorded, read once
    pm = meta.get("prerequisite_R2")
    fname = Q.R2_FILE
    pre = Q.read_R2_prerequisite()                       # one read: hash, records and 128-bit line (shared reader)
    check(f"{name}: R2 prerequisite recorded, canonical and present", pm is not None and pm.get("file") == fname
          and pre is not None and fname in meta["sources_sha256"])
    if pm is None or pre is None or pm.get("file") != fname or fname not in meta["sources_sha256"]:
        return
    check(f"{name}: the prerequisite read is the one fingerprinted by the run", pre["sha256"] == meta["sources_sha256"][fname])
    fields = Q.R2_PRODUCER_FIELDS
    copies = pm.get("final") == pre["final"] and set(pm.get("producer", {})) == set(fields) \
        and all(pm["producer"][k] == pre["header"].get(k) for k in fields)
    if "sha256" in pm:                                   # newer metadata also records the hash
        copies = copies and pm == Q.R2_prerequisite_meta(pre)
    check(f"{name}: the metadata copies the records of {fname}", copies)
    try:
        s128 = Q.check_R2_prerequisite(pre)              # the producer's own checks (review of 81cc64f, R2)
        check(f"{name}: R2 certificate checks shared with the producer", True)
    except CertError as e:
        check(f"{name}: R2 certificate checks shared with the producer", False, str(e))
        return
    ctx.prec = 200
    R2c = arb(s128)
    check(f"{name}: the first ball straddles R2", bool(arb(steps[0]["lo_exact"]) < R2c and R2c < arb(steps[0]["hi_exact"])))
    # R3 replay
    ctx.prec = 80
    try:
        Rstar, pg3 = Q.R3_candidate(arb(Q.R3_GUESS), Q.P3_GUESS)
        Xw = KX = None
        for r in (1e-3, 5e-4, 2e-4, 1e-4, 5e-5):
            try:
                proved, KXr, _, _, _ = Q.R3_krawczyk(Rstar, r, pg3)
            except (Q.StepFail, ZeroDivisionError, RuntimeError, ValueError):
                continue
            if proved:
                Xw, KX = arb(arb(Rstar.mid()), r), KXr
                break
        check(f"{name}: R3 Krawczyk test (80 bits)", Xw is not None)
        if Xw is None:
            return
        Hl, _, _ = Q.H_point(arb(Xw.lower()), pg3)
        Hr, _, _ = Q.H_point(arb(Xw.upper()), pg3)
        check(f"{name}: H < 0 and > 0 at the ends of the R3 ball", bool(Hl < 0 and Hr > 0))
        ctx.prec = 128
        R128, pg128 = Q.R3_candidate(Rstar, pg3)
        K3 = None
        for k in (100, 95, 90):
            try:
                proved, K3r, _, _, _ = Q.R3_krawczyk(R128, arb(2) ** -k, pg128)
            except (Q.StepFail, ZeroDivisionError, RuntimeError, ValueError):
                continue
            if proved:
                K3 = K3r
                break
        check(f"{name}: R3 Krawczyk test (128 bits) inside the 80-bit ball",
              K3 is not None and bool(K3.lower() > Xw.lower() and K3.upper() < Xw.upper()))
        if K3 is None:
            return
        check(f"{name}: replayed R3 equal to the saved one", K3.str(30, radius=True) == meta.get("R3"), meta.get("R3"))
        ctx.prec = 80
        Xlo = arb(Xw.lower())
        at_or_after = lambda s_: bool(arb(s_["lo_exact"]).contains(Xlo) or arb(s_["lo_exact"]) > Xlo)  # noqa: E731
        bad = [k for k, s_ in enumerate(steps) if s_["claim"].endswith("R <= R3") != at_or_after(s_)]
        check(f"{name}: conditional claims exactly from X.lower() on", not bad, f"mismatches {bad[:5]}")
        check(f"{name}: the last step reaches past R3", bool(arb(steps[-1]["hi_exact"]) >= arb(K3.upper())))
    finally:
        ctx.prec = 80
    # sampled point roots
    rnd = random.Random(3)
    idx = sorted(set([0, len(steps) - 1] + rnd.sample(range(len(steps)), min(16, len(steps)))))
    bad = []
    for i in idx:
        s_ = steps[i]
        lo, hi = arb(arb(s_["lo_exact"]).mid()), arb(arb(s_["hi_exact"]).mid())
        for R in ((lo + hi) / 2, hi) if i == 0 else (lo, (lo + hi) / 2, hi):    # below R2 there is no root
            K, _ = Q.p0_point(arb(R.mid()), s_["p_mid"])
            if not (arb(K.lower()) >= arb(s_["p_lo"]) and arb(K.upper()) <= arb(s_["p_hi"])):
                bad.append(i)
                break
    check(f"{name}: point roots p0(R) inside the saved brackets ({len(idx)} sampled steps)", not bad, f"bad {bad[:5]}")


def _replay_R4(name, T, meta):
    """Fresh replay of the R4 transition as in quadrature_two_ring.main: 80-bit Krawczyk test on G0 with R'(a) > 0
    and g''(0) < 0 on its box, signs of G0 at the ends of X on the branch of the box, 128-bit enclosure inside X
    whose point root at mid(K4) lies in the 80-bit box (the producer's branch link; review of 3879d91, R2); the
    replayed X, Xbox, a(R4) and R4 must equal the saved ones (same code, precision and library: a
    reproducibility check, distinct from the containment checks). Returns {"X", "Xbox", "K4", "R4"} or None.
    Expensive: several minutes."""
    ctx.prec = 80
    try:
        astar, zs = T.R4_candidate(arb(T.Z4_GUESS[0]), [arb(T.R4_GUESS), arb(T.Z4_GUESS[1])])
        rw = bbX = None
        for r in (1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5):
            try:
                proved, KXr, dGX, bbr, H = T.R4_krawczyk(astar, r, zs)
            except (T.StepFail, ZeroDivisionError, RuntimeError, ValueError):
                continue
            if proved:
                rw, bbX, Hx = r, bbr, H
                break
        check(f"{name}: R4 Krawczyk test (80 bits)", rw is not None)
        if rw is None:
            return None
        check(f"{name}: R'(a) > 0 and g''(0) < 0 on the R4 box", bool(bbX["D"][0] > 0 and Hx < 0))
        X = arb(astar, rw)
        Xbox = bbX["K"]
        Gl, _, Zl = T.G0_point(arb(X.lower()), zs)
        Gr, _, Zr = T.G0_point(arb(X.upper()), zs)
        check(f"{name}: G0 < 0 and > 0 at the ends of X, on the branch of the R4 box",
              bool(Gl < 0 and Gr > 0) and all(Xbox[k].contains(Zl[k]) and Xbox[k].contains(Zr[k]) for k in range(2)))
        check(f"{name}: replayed X and R4 box equal to the saved ones", X.str(30, radius=True) == meta.get("X")
              and [exact_interval(x) for x in Xbox] == meta.get("Xbox"))
        ctx.prec = 128
        a128, zs128 = T.R4_candidate(astar, zs)
        K4 = bb4 = None
        for k in (95, 90, 80):
            try:
                proved, K4r, _, bb4r, _ = T.R4_krawczyk(a128, arb(2) ** -k, zs128)
            except (T.StepFail, ZeroDivisionError, RuntimeError, ValueError):
                continue
            if proved:
                K4, bb4 = K4r, bb4r
                break
        check(f"{name}: a(R4) Krawczyk test (128 bits) inside X",
              K4 is not None and bool(K4.lower() > X.lower() and K4.upper() < X.upper()))
        if K4 is None:
            return None
        Z128, _ = T.z_point(arb(K4.mid()), zs128)
        check(f"{name}: the 128-bit branch lies in the 80-bit R4 box", all(Xbox[k].contains(Z128[k]) for k in range(2)))
        R4s = bb4["K"][0].str(30, radius=True)
        check(f"{name}: replayed a(R4) and R4 equal to the saved ones",
              K4.str(30, radius=True) == meta.get("a_R4") and R4s == meta.get("R4"), f"{meta.get('a_R4')}, {meta.get('R4')}")
        return {"X": X, "Xbox": Xbox, "K4": K4, "R4": bb4["K"][0]}
    finally:
        ctx.prec = 80


UNCOND, COND = "all parameters in the ball", "only a <= a(R4)"


def verify_qring(name="quadrature_two_ring", quick=False):
    """Quadrature (R3, R4], two rings. Cheap checks first: provenance, step format (dimension 2, phases u and a,
    no other mode), tiling of each phase, the u-phase reaching a_switch, the claims (an exact allowlist: every
    u-step and, in a quick run, every step unconditional; in a full run the a-steps unconditional before a_cond
    and "only a <= a(R4)" from it on), the terminal range (quick: QUICK_A_END; full: root_up, above a(R4)). Then
    the start (the R3 prerequisite recorded in the metadata is the file it hashes, a complete quadrature_two_point
    run, and a fresh root at a = 0 contains its R3 and p0(R3)), the driver's identity_checks (start, shared end
    points, u-a switch, end link to the R4 box), a fresh replay of R4 (full run), and sampled point roots inside
    the saved boxes (the first, the last and 6 random steps, three points each: up to 24 point solves)."""
    import quadrature_two_ring as T
    meta, steps, txt = load(name)
    nfail0 = len(FAIL)                                     # failures of this run only (review of cfb7f53)
    provenance(name, meta, steps, txt)
    if not schema(name, steps, 2, ("u", "a")):
        return
    tiling(name, steps, ("u", "a"))
    us = [s_ for s_ in steps if s_["mode"] == "u"]
    as_ = [s_ for s_ in steps if s_["mode"] == "a"]
    ctx.prec = 200                                         # serialized end points (review of 3879d91, R1)
    a_switch = float(arb(as_[0]["lo_exact"]).mid())        # the binary64 switch of the run
    reaches = lambda s_, x: bool(arb(s_).contains(x) or arb(s_) > x)  # noqa: E731
    # the target is the exact square of the binary64 switch, not of the decimal ball of the a-start (review of
    # fbf91b8, N1); an end point whose ball contains it reaches it
    check(f"{name}: the a-phase starts at the binary64 a_switch", arb(as_[0]["lo_exact"]).contains(arb(a_switch)))
    check(f"{name}: the u-phase reaches a_switch", reaches(us[-1]["hi_exact"], arb(a_switch) ** 2), f"a_switch {a_switch!r}")
    if quick:
        bad = [k for k, s_ in enumerate(steps) if s_["claim"] != UNCOND]
        check(f"{name}: every claim unconditional (quick run)", not bad, f"bad {bad[:5]}")
        check(f"{name}: the a-phase reaches the end of the quick range", reaches(as_[-1]["hi_exact"], arb(T.QUICK_A_END)),
              as_[-1]["hi_exact"])
    else:
        check(f"{name}: R4 metadata recorded", all(k in meta for k in ("Xbox", "a_cond", "root_up", "X", "a_R4", "R4")))
        if not all(k in meta for k in ("Xbox", "a_cond", "root_up", "X", "a_R4", "R4")):
            return
        a_cond, root_up = arb(meta["a_cond"]), arb(meta["root_up"])
        badu = [k for k, s_ in enumerate(us) if s_["claim"] != UNCOND]
        bada = [k for k, s_ in enumerate(as_) if s_["claim"] != (COND if reaches(s_["lo_exact"], a_cond) else UNCOND)]
        check(f"{name}: claims: u-steps unconditional, a-steps conditional exactly from a_cond on", not badu and not bada,
              f"u {badu[:5]}, a {bada[:5]}")
        ctx.prec = 80                                      # the producer's serialization precision
        ends = as_[-1]["hi_exact"] == arb(meta["root_up"]).str(30)
        ctx.prec = 200
        check(f"{name}: the last a-step ends at root_up, above a(R4)", ends
              and bool(root_up >= arb(arb(meta["a_R4"]).upper())))
        unc = [s_ for s_ in steps if s_["claim"] == UNCOND]
        check(f"{name}: g(0) < 0 proved on the last unconditional step", bool(unc) and unc[-1]["inner"] in ("u-hermite", "local"))
    ctx.prec = 80
    if len(FAIL) > nfail0:                                 # fail fast: skip the expensive replays (review of fbf91b8)
        check(f"{name}: expensive checks", False, "skipped after failed format, claim or range checks")
        return
    Z0 = start_root(name, meta, "prerequisite_R3", "quadrature_two_point", ("R3", "p0_R3"),
                    lambda g: T.z_point(arb(0), g)[0])
    if Z0 is None:
        check(f"{name}: branch identity (needs the start root)", False, "skipped: the start was not verified")
        return
    Xbox = None if quick else [IV(v) for v in meta["Xbox"]]
    try:
        n = T.identity_checks(steps, a_switch, Xbox, Z0=Z0)
        check(f"{name}: branch identity on the saved boxes", True,
              f"{n} links: the start, the u-a switch" + ("" if quick else ", the R4 box"))
    except Exception as e:
        check(f"{name}: branch identity", False, str(e))
    if not quick:
        rep = _replay_R4(name, T, meta)
        ctx.prec = 200
        if rep is not None:
            X, K4 = rep["X"], rep["K4"]
            ac, ru = arb(meta["a_cond"]), arb(meta["root_up"])
            # the producer's conditions, against the fresh replay (review of fbf91b8, N2)
            check(f"{name}: conditional range: a_switch < a_cond, X.lower <= a_cond < K4.lower, "
                  f"K4.upper <= root_up <= X.upper",
                  bool(arb(a_switch) < ac and arb(X.lower()) <= ac and ac < arb(K4.lower())
                       and arb(K4.upper()) <= ru and ru <= arb(X.upper())))
        else:
            check(f"{name}: conditional range against the replayed R4", False, "no replay")
        ctx.prec = 80

    def solve(s_, par):
        a = par.sqrt() if s_["mode"] == "u" else par
        return T.z_point(a, [arb(x) for x in s_["z_mid"]])[0]
    sampled_roots(name, steps, solve, n=6)


def _replay_A6(name, S, meta):
    """Fresh replay of the A6 transition as in seven_point_continuation.main: 80-bit Krawczyk test on H in A, signs
    of H at the ends of X on the branch of the box, 128-bit enclosure inside X whose point root at its midpoint
    lies in the 80-bit box, fourth derivative of g at 0 < 0; the replayed X, Xbox and A6 must equal the saved ones
    (same code, precision and library). Returns {"X", "Xbox", "K6"} or None. Expensive: several minutes."""
    ctx.prec = 80
    try:
        Astar, zs = S.A6_candidate(arb(S.A6_GUESS), [arb(x) for x in S.Z6_GUESS])
        rw = bbX = None
        for r in S.A6_RADII:                        # the producer's sequence
            try:
                proved, KXr, dHX, bbr = S.A6_krawczyk(Astar, r, zs)
            except (S.StepFail, ZeroDivisionError, RuntimeError, ValueError):
                continue
            if proved:
                rw, bbX = r, bbr
                break
        check(f"{name}: A6 Krawczyk test (80 bits)", rw is not None)
        if rw is None:
            return None
        X, Xbox = arb(Astar, rw), bbX["K"]
        Hl, _, Zl = S.H_point(arb(X.lower()), zs)
        Hr, _, Zr = S.H_point(arb(X.upper()), zs)
        check(f"{name}: H < 0 and > 0 at the ends of X, on the branch of the A6 box",
              bool(Hl < 0 and Hr > 0) and all(Xbox[k].contains(Zl[k]) and Xbox[k].contains(Zr[k]) for k in range(S.NZ)))
        check(f"{name}: replayed X and A6 box equal to the saved ones", X.str(30, radius=True) == meta.get("X")
              and [exact_interval(x) for x in Xbox] == meta.get("Xbox"))
        ctx.prec = 128
        A128, zs128 = S.A6_candidate(Astar, zs)
        K6 = None
        for k in (95, 90, 80):
            try:
                proved, K6r, _, _ = S.A6_krawczyk(A128, arb(2) ** -k, zs128)
            except (S.StepFail, ZeroDivisionError, RuntimeError, ValueError):
                continue
            if proved:
                K6 = K6r
                break
        check(f"{name}: A6 Krawczyk test (128 bits) inside X",
              K6 is not None and bool(K6.lower() > X.lower() and K6.upper() < X.upper()))
        if K6 is None:
            return None
        Z128, _ = S.z_point(arb(K6.mid()), zs128, "A")
        check(f"{name}: the 128-bit branch lies in the 80-bit A6 box", all(Xbox[k].contains(Z128[k]) for k in range(S.NZ)))
        bb = S.branch_box(arb(K6.lower()), arb(K6.upper()), zs128, "A", 3.0)
        vK, mK = bb["vK"], bb["mK"]
        check(f"{name}: fourth derivative of g at 0 < 0 at A6", bool(mK.d4g(arb(0), S.O0(vK[0], vK[1], vK[2])) < 0))
        check(f"{name}: replayed A6 equal to the saved one", K6.str(30, radius=True) == meta.get("A6"), meta.get("A6"))
        return {"X": X, "Xbox": Xbox, "K6": K6}
    finally:
        ctx.prec = 80


def exact_endpoints(name, steps, modes, gaps=None):
    """The lossless end-point records lo_iv/hi_iv (review of 9ce3935, F1): two dyadic strings each, finite and
    ordered, enclosed by the decimal ball of the same end point, and equal for consecutive steps of a phase (the
    decimal strings are already compared by tiling). Returns True if all hold. Shared end points are compared as
    strings: the format requires the canonical encoding of exact_interval (Arb's man_exp, odd mantissa), the only
    one the producer writes (review of c7da256, note 5). gaps as in tiling: the one break of a phase listed there
    is not a shared end point, if it is exactly the range left out (tiling counts the breaks)."""
    old = ctx.prec
    ctx.prec = 400
    bad = []
    try:
        def pair(v):
            if not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, str) and "*2^" in x for x in v)):
                return None
            try:
                lo, hi = _dyadic(v[0]), _dyadic(v[1])
            except (ValueError, TypeError):
                return None
            return (lo, hi) if lo.is_finite() and hi.is_finite() and lo <= hi else None
        for k, s_ in enumerate(steps):
            for f_iv, f_dec in (("lo_iv", "lo_exact"), ("hi_iv", "hi_exact")):
                pr = pair(s_.get(f_iv))
                if pr is None or not (arb(s_[f_dec]).contains(pr[0]) and arb(s_[f_dec]).contains(pr[1])):
                    bad.append((k, f_iv))
        for mode in modes:
            ss = [s_ for s_ in steps if s_["mode"] == mode]
            g = (gaps or {}).get(mode)
            for k, (x, y) in enumerate(zip(ss[:-1], ss[1:])):
                if x.get("hi_iv") != y.get("lo_iv"):
                    if g is not None and pair(x.get("hi_iv")) and pair(y.get("lo_iv")) and \
                            _is_gap(x, y, g, "hi_iv", "lo_iv"):
                        continue
                    bad.append((mode, k, "shared end point"))
    finally:
        ctx.prec = old
    check(f"{name}: exact end points well formed, inside their decimal balls, shared by consecutive steps", not bad,
          f"bad {bad[:4]}")
    return not bad


def verify_seven(name="seven_point_continuation", quick=False):
    """Seven-point range (A5, A6]. Cheap checks first: provenance, step format (dimension 5, phases p and A, no
    other mode), tiling of each phase, the claims (an exact allowlist: p-steps unconditional; A-steps
    unconditional before A_cond and "only up to the root of H" from it on; a quick run all unconditional), the
    coverage (the p-phase is [0, p_switch]; the A-phase starts at A_start and ends at A_end, or at A_cond in a
    quick run). Then the start (the six-point prerequisite recorded in the metadata is the file it hashes, a
    complete six_point_continuation run, and a fresh root at p0 = 0 contains its A5, a, b, q, p), A_start <=
    A(p_switch) from a fresh point root, the driver's identity_checks (start, shared end points, end link to the
    A6 box), a fresh replay of A6 with the order X.lower <= A_cond < A6 <= A_end <= X.upper (full run), and
    sampled point roots inside the saved boxes."""
    import seven_point_continuation as S
    meta, steps, txt = load(name)
    nfail0 = len(FAIL)
    provenance(name, meta, steps, txt)
    if not schema(name, steps, S.NZ, ("p", "A"), fields=("K_iv", "Zhi_box", "lo_exact", "hi_exact", "lo_iv", "hi_iv")):
        return
    tiling(name, steps, ("p", "A"))
    exact_endpoints(name, steps, ("p", "A"))
    ps = [s_ for s_ in steps if s_["mode"] == "p"]
    As = [s_ for s_ in steps if s_["mode"] == "A"]
    need = ("p_switch", "A_start", "A_cond", "A_end") + (() if quick else ("X", "Xbox", "A6"))
    check(f"{name}: coverage metadata recorded", all(k in meta for k in need))
    if not all(k in meta for k in need):
        return
    ctx.prec = 200
    reaches = lambda s_, x: bool(arb(s_).contains(x) or arb(s_) > x)  # noqa: E731
    at_most = lambda s_, x: bool(arb(s_).contains(x) or arb(s_) < x)  # noqa: E731
    UN, CO = "all parameters in the ball", "only up to the root of H"
    # order and finiteness (review of 92b0ca9, R4)
    vals = [meta[k] for k in need if k in ("p_switch", "A_start", "A_cond", "A_end")]
    check(f"{name}: finite controls, p_switch > 0, A_start < A_cond <= A_end",
          all(isinstance(x, (int, float)) and math.isfinite(x) for x in vals) and meta["p_switch"] > 0
          and meta["A_start"] < meta["A_cond"] <= meta["A_end"])
    rev = [k for k, s_ in enumerate(steps) if not bool(arb(s_["lo_exact"]) < arb(s_["hi_exact"]))]
    check(f"{name}: every step has lo < hi", not rev, f"bad {rev[:5]}")
    if quick:
        check(f"{name}: quick run: A_end is the covered end A_cond", meta["A_end"] == meta["A_cond"])
    A_cond = arb(meta["A_cond"])
    if quick:
        bad = [k for k, s_ in enumerate(steps) if s_["claim"] != UN]
    else:
        bad = [k for k, s_ in enumerate(ps) if s_["claim"] != UN] + \
              [k for k, s_ in enumerate(As) if s_["claim"] != (CO if reaches(s_["lo_exact"], A_cond) else UN)]
    check(f"{name}: claims (p-steps unconditional, A-steps conditional exactly from A_cond on)", not bad, f"bad {bad[:5]}")
    check(f"{name}: the p-phase covers [0, p_switch]", arb(ps[0]["lo_exact"]).is_zero()
          and reaches(ps[-1]["hi_exact"], arb(meta["p_switch"])) and at_most(ps[-1]["hi_exact"], arb(meta["p_switch"])))
    end = arb(meta["A_cond"] if quick else meta["A_end"])
    check(f"{name}: the A-phase covers [A_start, {'A_cond' if quick else 'A_end'}]",
          at_most(As[0]["lo_exact"], arb(meta["A_start"])) and reaches(As[0]["lo_exact"], arb(meta["A_start"]))
          and reaches(As[-1]["hi_exact"], end) and at_most(As[-1]["hi_exact"], end))
    ctx.prec = 80
    if len(FAIL) > nfail0:
        check(f"{name}: expensive checks", False, "skipped after failed format, claim or coverage checks")
        return
    Z0 = start_root(name, meta, "prerequisite_A5", "six_point_continuation", ("A5", "a_A5", "b_A5", "q_A5", "p_A5"),
                    lambda g: S.z_point(arb(0), g, "p")[0])
    if Z0 is None:
        check(f"{name}: branch identity (needs the start root)", False, "skipped: the start was not verified")
        return
    try:
        Zsw, _ = S.z_point(arb(meta["p_switch"]), [arb(x) for x in ps[-1]["z_mid"]], "p")
        check(f"{name}: the A-phase starts at or below A(p_switch)", bool(arb(meta["A_start"]) <= arb(Zsw[0].lower())))
        try:                                         # the shared switch link (review of 92b0ca9, R2)
            i = S.switch_link(steps, meta["p_switch"], Zsw)
            check(f"{name}: p-to-A switch: one root in the last p-step box and in an A-step box", True, f"A-step {i}")
        except CertError as e:
            check(f"{name}: p-to-A switch", False, str(e))
    except (RuntimeError, ZeroDivisionError, ValueError) as e:
        check(f"{name}: point root at p_switch", False, str(e))
    Xbox = None if quick else [IV(v) for v in meta["Xbox"]]
    try:
        n = S.identity_checks(steps, Xbox, Z0=Z0)
        check(f"{name}: branch identity on the saved boxes", True, f"{n} links: the start" + ("" if quick else ", the A6 box"))
    except Exception as e:
        check(f"{name}: branch identity", False, str(e))
    if len(FAIL) > nfail0:                            # fail fast, both modes (reviews of f0e32b4 and 9ce3935, F2)
        check(f"{name}: remaining numerical checks", False, "skipped after failed start, switch or identity checks")
        return
    if not quick:
        rep = _replay_A6(name, S, meta)
        ctx.prec = 200
        if rep is not None:
            X, K6 = rep["X"], rep["K6"]
            ac, ae = arb(meta["A_cond"]), arb(meta["A_end"])
            check(f"{name}: order A_start < A_cond, X.lower <= A_cond < A6.lower, A6.upper <= A_end <= X.upper",
                  bool(arb(meta["A_start"]) < ac and arb(X.lower()) <= ac and ac < arb(K6.lower())
                       and arb(K6.upper()) <= ae and ae <= arb(X.upper())))
        else:
            check(f"{name}: conditional range against the replayed A6", False, "no replay")
        ctx.prec = 80

    def solve(s_, par):
        return S.z_point(par, [arb(x) for x in s_["z_mid"]], s_["mode"])[0]
    sampled_roots(name, steps, solve, n=6)


def _replay_R5(name, T, meta):
    """Fresh replay of the R5 transition as in quadrature_three_component.main: 80-bit Krawczyk test on H = psi(0)
    in R, signs of H at the ends of X on the branch of the box, 128-bit enclosure inside X whose branch window lies
    in X and contains the R5 enclosure and whose box lies in the 80-bit box, g''''(0) < 0 at R5; the replayed X,
    Xbox, R5, q(R5), a(R5) and p0(R5) must equal the saved ones (same code, precision and library). Returns
    {"X", "Xbox", "K5"}, or None as soon as a block fails (no further expensive work; review of abc7f91, R4).
    Expensive: several minutes."""
    ctx.prec = 80
    f0 = len(FAIL)
    try:
        Rstar, zs = T.R5_candidate(arb(T.R5_GUESS), [arb(x) for x in T.Z5_GUESS])
        rw = bbX = None
        for r in T.R5_RADII:                        # the producer's sequence
            try:
                proved, KXr, dHX, bbr = T.R5_krawczyk(Rstar, r, zs)
            except (T.StepFail, ZeroDivisionError, RuntimeError, ValueError):
                continue
            if proved:
                rw, bbX = r, bbr
                break
        check(f"{name}: R5 Krawczyk test (80 bits)", rw is not None)
        if rw is None:
            return None
        X, Xbox = arb(Rstar, rw), bbX["K"]
        Hl, _, Zl = T.H_point(arb(X.lower()), zs)
        Hr, _, Zr = T.H_point(arb(X.upper()), zs)
        check(f"{name}: H < 0 and > 0 at the ends of X, on the branch of the R5 box",
              bool(Hl < 0 and Hr > 0) and all(Xbox[k].contains(Zl[k]) and Xbox[k].contains(Zr[k]) for k in range(T.NZ)))
        check(f"{name}: replayed X and R5 box equal to the saved ones", X.str(30, radius=True) == meta.get("X")
              and [exact_interval(x) for x in Xbox] == meta.get("Xbox"))
        if len(FAIL) > f0:
            return None
        ctx.prec = 128
        R128, zs128 = T.R5_candidate(Rstar, zs)
        K5 = bb = None
        for k in (95, 90, 80):
            try:
                proved, K5r, _, bbr = T.R5_krawczyk(R128, arb(2) ** -k, zs128)
            except (T.StepFail, ZeroDivisionError, RuntimeError, ValueError):
                continue
            if proved:
                K5, bb = K5r, bbr
                break
        in128 = K5 is not None and bool(K5.lower() > X.lower() and K5.upper() < X.upper())
        check(f"{name}: R5 Krawczyk test (128 bits) inside X", in128)
        if not in128:
            return None
        # the producer's reuse of the 128-bit branch box (review of 4fc3a7e, 8)
        check(f"{name}: 128-bit window inside X and containing R5, its box inside the 80-bit R5 box",
              bool(bb["pb"].lower() > X.lower() and bb["pb"].upper() < X.upper()) and bb["pb"].contains(K5)
              and all(Xbox[k].contains(bb["K"][k]) for k in range(T.NZ)))
        if len(FAIL) > f0:
            return None
        vK, mK = bb["vK"], bb["mK"]
        check(f"{name}: g''''(0) < 0 at R5", bool(mK.dpsi_r(arb(0)) < 0))
        same = (K5.str(30, radius=True) == meta.get("R5") and vK[1].str(25, radius=True) == meta.get("q_R5")
                and vK[2].str(25, radius=True) == meta.get("a_R5") and vK[3].str(25, radius=True) == meta.get("p0_R5"))
        check(f"{name}: replayed R5, q(R5), a(R5), p0(R5) equal to the saved ones", same, meta.get("R5"))
        if len(FAIL) > f0:
            return None
        return {"X": X, "Xbox": Xbox, "K5": K5}
    finally:
        ctx.prec = 80


def verify_qthree(name="quadrature_three_component", quick=False):
    """Quadrature (R4, R5], {0, ring a, ring R}: as verify_seven. Cheap checks first: provenance, step format
    (dimension 3, phases p and R, no other mode, lossless end points), tiling of each phase, the claims (an exact
    allowlist: p-steps unconditional; R-steps unconditional before R_cond and "only up to the root of H" from it
    on; a quick run all unconditional), the coverage (the p-phase is [0, p_switch]; the R-phase starts at R_start
    and ends at R_end, or at R_cond in a quick run). Then the start (the two-ring prerequisite recorded in the
    metadata is the file it hashes, a complete quadrature_two_ring run, and a fresh root at p0 = 0 contains its R4,
    q(R4) and a(R4)), R_start <= R(p_switch) and the p-to-R switch link from a fresh point root, the driver's
    identity_checks (start, shared end points, end link to the R5 box), a fresh replay of R5 with the order
    X.lower <= R_cond < R5 <= R_end <= X.upper (full run), and sampled point roots inside the saved boxes."""
    import quadrature_three_component as T
    meta, steps, txt = load(name)
    nfail0 = len(FAIL)
    provenance(name, meta, steps, txt)
    if not schema(name, steps, T.NZ, ("p", "R"), fields=("K_iv", "Zhi_box", "lo_exact", "hi_exact", "lo_iv", "hi_iv")):
        return
    tiling(name, steps, ("p", "R"))
    if not exact_endpoints(name, steps, ("p", "R")):    # the checks below decode them (follow-up review, F1)
        check(f"{name}: expensive checks", False, "skipped after malformed exact end points")
        return
    ps = [s_ for s_ in steps if s_["mode"] == "p"]
    Rs = [s_ for s_ in steps if s_["mode"] == "R"]
    need = ("p_switch", "R_start", "R_cond", "R_end") + (() if quick else ("X", "Xbox", "R5", "q_R5", "a_R5", "p0_R5"))
    check(f"{name}: coverage metadata recorded", all(k in meta for k in need))
    if not all(k in meta for k in need):
        return
    ctx.prec = 200
    UN, CO = "all parameters in the ball", "only up to the root of H"
    vals = [meta[k] for k in ("p_switch", "R_start", "R_cond", "R_end")]
    check(f"{name}: finite controls, p_switch > 0, R_start < R_cond <= R_end",
          all(isinstance(x, (int, float)) and math.isfinite(x) for x in vals) and meta["p_switch"] > 0
          and meta["R_start"] < meta["R_cond"] <= meta["R_end"])
    rev = [k for k, s_ in enumerate(steps) if not bool(arb(s_["lo_exact"]) < arb(s_["hi_exact"]))]
    check(f"{name}: every step has lo < hi", not rev, f"bad {rev[:5]}")
    if quick:
        check(f"{name}: quick run: R_end is the covered end R_cond", meta["R_end"] == meta["R_cond"])
    # claims and coverage on the authoritative dyadic end points lo_iv/hi_iv, not on the decimal display balls,
    # which may be wider (review of abc7f91, R2); every R-step classified on its whole interval (R3)
    R_cond = arb(meta["R_cond"])                         # an exact binary64 point
    if quick:
        bad = [k for k, s_ in enumerate(steps) if s_["claim"] != UN]
    else:
        def valid_R_claim(s_):
            return bool((s_["claim"] == UN and _dyadic(s_["hi_iv"][1]) <= R_cond)
                        or (s_["claim"] == CO and _dyadic(s_["lo_iv"][0]) >= R_cond))
        bad = [k for k, s_ in enumerate(ps) if s_["claim"] != UN] + \
              [k for k, s_ in enumerate(Rs) if not valid_R_claim(s_)]
        check(f"{name}: a conditional suffix of R-steps exists", any(s_["claim"] == CO for s_ in Rs))
    check(f"{name}: claims (p-steps unconditional; R-steps unconditional up to R_cond, conditional from R_cond on, "
          f"on the exact end points)", not bad, f"bad {bad[:5]}")
    check(f"{name}: the p-phase covers [0, p_switch] (exact end points)",
          all(_dyadic(x).is_zero() for x in ps[0]["lo_iv"]) and IV(ps[-1]["hi_iv"]).contains(arb(meta["p_switch"])))
    end = arb(meta["R_cond"] if quick else meta["R_end"])
    check(f"{name}: the R-phase covers [R_start, {'R_cond' if quick else 'R_end'}] (exact end points)",
          IV(Rs[0]["lo_iv"]).contains(arb(meta["R_start"])) and IV(Rs[-1]["hi_iv"]).contains(end))
    ctx.prec = 80
    if len(FAIL) > nfail0:
        check(f"{name}: expensive checks", False, "skipped after failed format, claim or coverage checks")
        return
    # the start: the root at p0 = 0 is (R, q, a) of the two-ring certificate; start_root compares R4 and a(R4),
    # q(R4) is read from the file against the fingerprint recorded by the run, not a fresh one (review of
    # abc7f91, R1): a file changed after the run fails here
    full_root = []

    def solve0(g):
        Z, _ = T.z_point(arb(0), [g[0], arb(T.Z_R4[1]), g[1]], "p")
        full_root[:] = Z
        return [Z[0], Z[2]]
    Z02 = start_root(name, meta, "prerequisite_R4", "quadrature_two_ring", ("R4", "a_R4"), solve0)
    Z0 = None
    if Z02 is not None:
        try:
            q4 = T.read_q_R4(meta["prerequisite_R4"])
            okq = bool(full_root[1].contains(q4))
        except CertError as e:
            okq = False
            print(f"    {e}")
        check(f"{name}: the start root at 0 contains the certified q(R4)", okq)
        Z0 = full_root if okq else None
    if Z0 is None:
        check(f"{name}: branch identity (needs the start root)", False, "skipped: the start was not verified")
        return
    try:
        Zsw, _ = T.z_point(arb(meta["p_switch"]), [arb(x) for x in ps[-1]["z_mid"]], "p")
        check(f"{name}: the R-phase starts at or below R(p_switch)", bool(arb(meta["R_start"]) <= arb(Zsw[0].lower())))
        try:
            i = T.switch_link(steps, meta["p_switch"], Zsw)
            check(f"{name}: p-to-R switch: one root in the last p-step box and in an R-step box", True, f"R-step {i}")
        except CertError as e:
            check(f"{name}: p-to-R switch", False, str(e))
    except (RuntimeError, ZeroDivisionError, ValueError) as e:
        check(f"{name}: point root at p_switch", False, str(e))
    Xbox = None if quick else [IV(v) for v in meta["Xbox"]]
    try:
        n = T.identity_checks(steps, Xbox, Z0=Z0)
        check(f"{name}: branch identity on the saved boxes", True, f"{n} links: the start" + ("" if quick else ", the R5 box"))
    except Exception as e:
        check(f"{name}: branch identity", False, str(e))
    if len(FAIL) > nfail0:
        check(f"{name}: remaining numerical checks", False, "skipped after failed start, switch or identity checks")
        return
    if not quick:
        rep = _replay_R5(name, T, meta)
        ctx.prec = 200
        if rep is not None:
            X, K5 = rep["X"], rep["K5"]
            rc, re_ = arb(meta["R_cond"]), arb(meta["R_end"])
            check(f"{name}: order R_start < R_cond, X.lower <= R_cond < R5.lower, R5.upper <= R_end <= X.upper",
                  bool(arb(meta["R_start"]) < rc and arb(X.lower()) <= rc and rc < arb(K5.lower())
                       and arb(K5.upper()) <= re_ and re_ <= arb(X.upper())))
        else:
            check(f"{name}: conditional range against the replayed R5", False, "no replay")
        ctx.prec = 80
    if len(FAIL) > nfail0:                            # review of abc7f91, R4
        check(f"{name}: sampled point roots", False, "skipped after failed R5 replay or order")
        return

    def solve(s_, par):
        return T.z_point(par, [arb(x) for x in s_["z_mid"]], s_["mode"])[0]
    sampled_roots(name, steps, solve, n=6)


def _replay_R6(name, T, meta):
    """Fresh replay of the R6 transition as in quadrature_three_ring.main: 80-bit Krawczyk test on G0 = g(0) in R
    over the producer's radii, g''(0) < 0 on the proved ball, signs of G0 at the ends of X on the branch of the box,
    128-bit enclosure strictly inside X whose branch window contains it and whose box lies in the 80-bit box, g''(0)
    < 0 on it; the replayed X, Xbox, R6, q(R6), a(R6), p(R6) and c(R6) must equal the saved ones (same code,
    precision and library). Returns {"X", "Xbox", "K6"}, or None as soon as a block fails. Expensive: minutes."""
    ctx.prec = 80
    f0 = len(FAIL)
    try:
        Rstar, zs = T.R6_candidate(arb(T.R6_GUESS), [arb(x) for x in T.Z6_GUESS])
        rw = Xbox = H = None
        for r in T.R6_RADII:                        # the producer's sequence
            try:
                proved, _, _, bbr, Hr = T.R6_krawczyk(Rstar, r, zs)
            except (T.StepFail, ZeroDivisionError, RuntimeError, ValueError):
                continue
            if proved:
                rw, Xbox, H = r, bbr["K"], Hr
                break
        check(f"{name}: R6 Krawczyk test on G0 (80 bits)", rw is not None, "" if rw is None else f"r = {rw:.0e}")
        if rw is None:
            return None
        check(f"{name}: g''(0) < 0 on the 80-bit Krawczyk ball", bool(H < 0))
        X = arb(Rstar, rw)
        Gl, _, Zl = T.G0_point(arb(X.lower()), zs)
        Gr, _, Zr = T.G0_point(arb(X.upper()), zs)
        check(f"{name}: G0 < 0 and > 0 at the ends of X, on the branch of the R6 box",
              bool(Gl < 0 and Gr > 0) and all(Xbox[k].contains(Zl[k]) and Xbox[k].contains(Zr[k]) for k in range(T.NZ)))
        check(f"{name}: replayed X and R6 box equal to the saved ones", X.str(30, radius=True) == meta.get("X")
              and [exact_interval(x) for x in Xbox] == meta.get("Xbox"))
        if len(FAIL) > f0:
            return None
        ctx.prec = 128
        R128, zs128 = T.R6_candidate(Rstar, zs)
        K6 = bb6 = H6 = None
        for k in (95, 90, 80):
            try:
                proved, K6r, _, bbr, Hr = T.R6_krawczyk(R128, arb(2) ** -k, zs128)
            except (T.StepFail, ZeroDivisionError, RuntimeError, ValueError):
                continue
            if proved:
                K6, bb6, H6 = K6r, bbr, Hr
                break
        in128 = K6 is not None and bool(K6.lower() > X.lower() and K6.upper() < X.upper())
        check(f"{name}: R6 Krawczyk test (128 bits) strictly inside X", in128)
        if not in128:
            return None
        check(f"{name}: 128-bit window containing R6, its box inside the 80-bit R6 box, g''(0) < 0 on it",
              bb6["pb"].contains(K6) and all(Xbox[k].contains(bb6["K"][k]) for k in range(T.NZ)) and bool(H6 < 0))
        same = (K6.str(30, radius=True) == meta.get("R6")
                and all(bb6["K"][j].str(25, radius=True) == meta.get(f"{nm}_R6") for j, nm in enumerate("qapc")))
        check(f"{name}: replayed R6, q(R6), a(R6), p(R6), c(R6) equal to the saved ones", same, meta.get("R6"))
        if len(FAIL) > f0:
            return None
        return {"X": X, "Xbox": Xbox, "K6": K6}
    finally:
        ctx.prec = 80


def verify_qthreering(name="quadrature_three_ring", quick=False):
    """Quadrature (R5, R6], {ring c, ring a, ring R}: as verify_qthree, with three phases (u = c^2 from R5, c, R).
    Cheap checks first: provenance, step format (dimension 4, phases u, c and R, no other mode, lossless end
    points), the order of the saved steps (by chunk and index, phases u, c, R: the R6 link uses the last step), the
    chunk counts, tiling of each phase (a quick run: exactly the u- and c-ranges it leaves out, as the driver defines
    them), the controls (c_switch and c_R as recorded, u_end the upper bound of c_switch^2), the claims (an exact
    allowlist on the dyadic end points: u- and c-steps unconditional; R-steps unconditional up to R_cond and "only up
    to the root of G0" from it on; a quick run all unconditional), the coverage (u in [0, u_end], c in [c_switch,
    c_R], R from R_start to R_end, or to R_cond in a quick run). Then the start (the three-component prerequisite
    recorded in the metadata is the file it hashes, a complete quadrature_three_component run, and a fresh root at
    u = 0 contains its R5, q(R5), a(R5), p0(R5)), the c-to-R switch from a fresh point root at c_R (R_start <=
    R(c_R), switch_link), the driver's identity_checks (start, shared end points, the u-to-c switch from a fresh
    point root, the gaps of a quick run, the end link to the R6 box), a fresh replay of R6 with R_cond and R_end
    as the driver derives them from X and R6 (full run), and sampled point roots inside the saved boxes."""
    import quadrature_three_ring as T
    meta, steps, txt = load(name)
    nfail0 = len(FAIL)
    modes = ("u", "c", "R")
    provenance(name, meta, steps, txt)
    if not schema(name, steps, T.NZ, modes, fields=("K_iv", "Zhi_box", "lo_exact", "hi_exact", "lo_iv", "hi_iv")):
        return
    need = ("c_switch", "c_R", "u_end", "R_start", "R_cond", "R_end", "n_u", "n_c", "n_r", "gaps", "controls") + \
        (() if quick else ("X", "Xbox", "R6", "q_R6", "a_R6", "p_R6", "c_R6", "root_up"))
    check(f"{name}: coverage metadata recorded", all(k in meta for k in need), f"missing {[k for k in need if k not in meta]}")
    if not all(k in meta for k in need):
        return
    # the saved order: by (chunk, index), the phases in the order u, c, R (the R6 link reads the last step)
    key = [(s_.get("chunk"), s_.get("index")) for s_ in steps]
    rank = [modes.index(s_["mode"]) for s_ in steps]
    check(f"{name}: steps saved by chunk and index, phases in the order u, c, R",
          all(isinstance(c_, int) and isinstance(i_, int) for c_, i_ in key) and key == sorted(key)
          and len(set(key)) == len(key) and rank == sorted(rank))
    nch = {m: len({s_["chunk"] for s_ in steps if s_["mode"] == m}) for m in modes}
    check(f"{name}: chunks per phase as recorded (u {meta['n_u']}, c {meta['n_c']}, R {meta['n_r']}"
          f"{'' if quick else ' + 1 conditional'})",
          nch == {"u": meta["n_u"], "c": meta["n_c"], "R": meta["n_r"] + (0 if quick else 1)}, str(nch))
    ctx.prec = 80
    c_sw, c_R = meta["c_switch"], meta["c_R"]
    vals = [c_sw, c_R, meta["u_end"], meta["R_start"], meta["R_cond"], meta["R_end"]]
    finite = all(isinstance(x, float) and math.isfinite(x) for x in vals)
    check(f"{name}: finite controls, as recorded at the start, 0 < c_switch <= {T.C_SWITCH_MAX}, c_R in {T.C_R_RANGE}, "
          f"R_start < R_cond <= R_end", finite and meta["controls"].get("c_switch") == c_sw
          and meta["controls"].get("c_R") == c_R and meta["controls"].get("quick") is quick
          and 0 < c_sw <= T.C_SWITCH_MAX and T.C_R_RANGE[0] <= c_R <= T.C_R_RANGE[1]
          and meta["R_start"] < meta["R_cond"] <= meta["R_end"])
    if not finite:
        return
    check(f"{name}: u_end is the upper bound of c_switch^2 (as the driver computes it)",
          meta["u_end"] == T._f_up(arb(c_sw) ** 2))
    if quick:
        gaps = {"u": [T.QUICK_U, meta["u_end"] - T.QUICK_U], "c": [c_sw + T.QUICK_C, c_R - T.QUICK_C]}
        check(f"{name}: quick run: the ranges left out are the driver's, R_end is the covered end R_cond",
              meta["gaps"] == gaps and meta["R_end"] == meta["R_cond"], str(meta["gaps"]))
        # the length of the R-piece, in binary64 as the driver computes it (R_cond = R_end = R_start + QUICK_R); an
        # Arb sum would be the exact sum of the two operands, not the driver's rounded one
        check(f"{name}: quick run: R_cond is R_start + QUICK_R (binary64, as the driver computes it)",
              meta["R_cond"] == meta["R_start"] + T.QUICK_R, f"R_start {meta['R_start']!r}, R_cond {meta['R_cond']!r}")
    else:
        gaps = None
        check(f"{name}: full run: no range left out, R_end is the recorded upper bound of the root of G0",
              meta["gaps"] is None and meta["R_end"] == meta["root_up"])
    ctx.prec = 200
    tiling(name, steps, modes, gaps)
    if not exact_endpoints(name, steps, modes, gaps):
        check(f"{name}: expensive checks", False, "skipped after malformed exact end points")
        return
    us, cs, rs = ([s_ for s_ in steps if s_["mode"] == m] for m in modes)
    rev = [k for k, s_ in enumerate(steps) if not bool(_dyadic(s_["lo_iv"][1]) < _dyadic(s_["hi_iv"][0]))]
    check(f"{name}: every step has lo < hi (exact end points)", not rev, f"bad {rev[:5]}")
    # claims on the authoritative dyadic end points (as verify_qthree)
    UN, CO = "all parameters in the ball", "only up to the root of G0"
    R_cond = arb(meta["R_cond"])                         # an exact binary64 point
    if quick:
        bad = [k for k, s_ in enumerate(steps) if s_["claim"] != UN]
    else:
        def valid_R_claim(s_):
            return bool((s_["claim"] == UN and _dyadic(s_["hi_iv"][1]) <= R_cond)
                        or (s_["claim"] == CO and _dyadic(s_["lo_iv"][0]) >= R_cond))
        bad = [k for k, s_ in enumerate(us + cs) if s_["claim"] != UN] + \
              [len(us) + len(cs) + k for k, s_ in enumerate(rs) if not valid_R_claim(s_)]
        check(f"{name}: unconditional R-steps and a conditional suffix exist",
              any(s_["claim"] == UN for s_ in rs) and any(s_["claim"] == CO for s_ in rs))
    check(f"{name}: claims (u- and c-steps unconditional; R-steps unconditional up to R_cond, conditional from R_cond "
          f"on, on the exact end points)", not bad, f"bad {bad[:5]}")
    end = "R_cond" if quick else "R_end"
    check(f"{name}: coverage (exact end points): u in [0, u_end], c in [c_switch, c_R], R in [R_start, {end}]",
          all(_dyadic(x).is_zero() for x in us[0]["lo_iv"]) and IV(us[-1]["hi_iv"]).contains(arb(meta["u_end"]))
          and IV(cs[0]["lo_iv"]).contains(arb(c_sw)) and IV(cs[-1]["hi_iv"]).contains(arb(c_R))
          and IV(rs[0]["lo_iv"]).contains(arb(meta["R_start"])) and IV(rs[-1]["hi_iv"]).contains(arb(meta[end])))
    ctx.prec = 80
    if len(FAIL) > nfail0:
        check(f"{name}: expensive checks", False, "skipped after failed format, order, claim or coverage checks")
        return
    _qthreering_numerical(name, T, meta, steps, quick, gaps, nfail0)


def _qthreering_numerical(name, T, meta, steps, quick, gaps, nfail0):
    """The point solves and replays of verify_qthreering, after its cheap checks (separate so that a test can call
    it on an artifact that fails a cheap check on purpose)."""
    ctx.prec = 80
    Z0 = start_root(name, meta, "prerequisite_R5", "quadrature_three_component", ("R5", "q_R5", "a_R5", "p0_R5"),
                    lambda g: T.z_point(arb(0), g, "u")[0])
    if Z0 is None:
        check(f"{name}: branch identity (needs the start root)", False, "skipped: the start was not verified")
        return
    cs = [s_ for s_ in steps if s_["mode"] == "c"]
    try:
        Zsw2, _ = T.z_point(arb(meta["c_R"]), [arb(x) for x in cs[-1]["z_mid"]], "c")
        check(f"{name}: the R-phase starts at or below R(c_R)", bool(arb(meta["R_start"]) <= arb(Zsw2[0].lower())))
        try:
            i = T.switch_link(steps, meta["c_R"], Zsw2)
            check(f"{name}: c-to-R switch: one root in the last c-step box and in an R-step box", True, f"R-step {i}")
        except CertError as e:
            check(f"{name}: c-to-R switch", False, str(e))
    except (RuntimeError, ZeroDivisionError, ValueError) as e:
        check(f"{name}: point root at c_R", False, str(e))
    Xbox = None if quick else [IV(v) for v in meta["Xbox"]]
    try:
        n = T.identity_checks(steps, meta["c_switch"], Xbox, Z0=Z0, gaps=gaps)
        check(f"{name}: branch identity on the saved boxes", True,
              f"{n} links: the start, the u-c switch" + (", the gaps of the quick run" if quick else ", the R6 box"))
    except Exception as e:
        check(f"{name}: branch identity", False, f"{type(e).__name__}: {e}")
    if len(FAIL) > nfail0:
        check(f"{name}: remaining numerical checks", False, "skipped after failed start, switch or identity checks")
        return
    if not quick:
        rep = _replay_R6(name, T, meta)
        if rep is not None:
            X, K6 = rep["X"], rep["K6"]
            ctx.prec = 80                                # as the driver derives R_cond and root_up
            same = meta["R_cond"] == T._f_up(X.lower()) and meta["root_up"] == T._f_up(K6.upper())
            ctx.prec = 200
            rc, re_ = arb(meta["R_cond"]), arb(meta["R_end"])
            check(f"{name}: R_cond and R_end from the replayed X and R6; R_start < R_cond, X.lower <= R_cond < R6.lower, "
                  f"R6.upper <= R_end <= X.upper", same and bool(
                      arb(meta["R_start"]) < rc and arb(X.lower()) <= rc and rc < arb(K6.lower())
                      and arb(K6.upper()) <= re_ and re_ <= arb(X.upper())))
        else:
            check(f"{name}: conditional range against the replayed R6", False, "no replay")
        ctx.prec = 80
    if len(FAIL) > nfail0:
        check(f"{name}: sampled point roots", False, "skipped after failed R6 replay or order")
        return

    def solve(s_, par):
        return T.z_point(par, [arb(x) for x in s_["z_mid"]], s_["mode"])[0]
    sampled_roots(name, steps, solve, n=6)


def _branch_width(name, meta, steps, key, producer, keys, tkey, ekey, label):
    """The width of the range certified by a birth continuation (review of d8442ea, F4), against the threshold of the
    authenticated prerequisite, not the copy in the summary: the prerequisite named in the metadata is read again and
    compared with its hash and its records (as in start_root, which has passed), and its field tkey is the threshold T.
    Then: the summary copy meta[tkey] is finite and contains T; the end value X = the first component of the root at
    the end of the last step and the reported meta[ekey] are finite, and the reported ball contains X; delta_lower is a
    finite positive binary64 and X - T >= delta_lower holds strictly (the producer rounds it down)."""
    from certio import CertError, check_prerequisite, read_prerequisite, prerequisite_meta  # noqa: F811
    ctx.prec = 200
    try:
        pm = meta[key]
        pre = read_prerequisite(pm["file"])
        if pre is None or pre["sha256"] != pm["sha256"] or prerequisite_meta(pre) != pm:
            check(f"{name}: the threshold {tkey} from the authenticated prerequisite", False, "prerequisite changed")
            return
        try:
            T = check_prerequisite(pre, producer, keys)[tkey]
        except CertError as e:
            check(f"{name}: the threshold {tkey} from the authenticated prerequisite", False, str(e))
            return
        try:
            Tm, Xr, d = arb(meta[tkey]), arb(meta[ekey]), meta["delta_lower"]
        except (KeyError, ValueError, TypeError) as e:
            check(f"{name}: width summary readable", False, f"{type(e).__name__}: {e}")
            return
        X = arb(steps[-1]["Zhi_box"][0])
        check(f"{name}: the summary {tkey} is finite and contains the certified {tkey} of {pm['file']}",
              bool(Tm.is_finite() and T.is_finite() and Tm.contains(T)))
        check(f"{name}: {label} is finite and contains the root at the end of the last step",
              bool(X.is_finite() and Xr.is_finite() and Xr.contains(X)))
        good = (isinstance(d, float) and math.isfinite(d) and d > 0 and X.is_finite() and T.is_finite()
                and bool(X - T >= arb(d)))
        check(f"{name}: {label} - {tkey} >= delta_lower (strict, against the certified {tkey})", good,
              f"delta_lower {d!r}")
    finally:
        ctx.prec = 80


def verify_eight(name="eight_point_birth"):
    """Eight-point branch above A6, in u = c^2 from 0 (one phase). Cheap checks first: provenance, step format
    (dimension 6, phase u, lossless end points), tiling, exact end points, lo < hi, claims (all unconditional),
    coverage (u from 0 exactly to the binary64 u_end). Then the start (the seven-point prerequisite recorded in the
    metadata is the file it hashes, a complete seven_point_continuation run, and a fresh root at c = 0 contains its
    A6, a, b, q, p, p0), the driver's identity_checks (start, own boxes and shared end points), the width against the
    authenticated A6 (_branch_width), and sampled point roots (at c = sqrt(u)) inside the saved boxes."""
    import eight_point_birth as E
    meta, steps, txt = load(name)
    nfail0 = len(FAIL)
    provenance(name, meta, steps, txt)
    if not schema(name, steps, E.N, ("u",), fields=("K_iv", "Zhi_box", "lo_exact", "hi_exact", "lo_iv", "hi_iv")):
        return
    need = ("u_end", "A_u_end", "delta_lower", "A6")
    check(f"{name}: coverage metadata recorded", all(k in meta for k in need))
    if not all(k in meta for k in need):
        return
    ctx.prec = 200
    tiling(name, steps, ("u",))
    if not exact_endpoints(name, steps, ("u",)):
        return
    rev = [k for k, s_ in enumerate(steps) if not bool(_dyadic(s_["lo_iv"][1]) < _dyadic(s_["hi_iv"][0]))]
    check(f"{name}: every step has lo < hi (exact end points)", not rev, f"bad {rev[:5]}")
    bad = [k for k, s_ in enumerate(steps) if s_["claim"] != "all parameters in the ball"]
    check(f"{name}: claims (all steps unconditional)", not bad, f"bad {bad[:5]}")
    check(f"{name}: coverage: u from 0 exactly to the binary64 u_end",
          isinstance(meta["u_end"], float) and steps[0]["lo_iv"] == exact_interval(arb(0))
          and steps[-1]["hi_iv"] == exact_interval(arb(meta["u_end"])))
    ctx.prec = 80
    if len(FAIL) > nfail0:
        check(f"{name}: expensive checks", False, "skipped after failed format, claim or coverage checks")
        return
    keys = ("A6", "a_A6", "b_A6", "q_A6", "p_A6", "p0_A6")
    Z0 = start_root(name, meta, "prerequisite_A6", "seven_point_continuation", keys,
                    lambda g: E.z_point(arb(0), g)[0])
    if Z0 is None:
        check(f"{name}: branch identity (needs the start root)", False, "skipped: the start was not verified")
        return
    try:
        n = E.identity_checks(steps, Z0)
        check(f"{name}: branch identity on the saved boxes", True,
              f"{n} links: the start and the shared end points; every end-point root in its own box")
    except Exception as e:
        check(f"{name}: branch identity", False, f"{type(e).__name__}: {e}")
    _branch_width(name, meta, steps, "prerequisite_A6", "seven_point_continuation", keys, "A6", "A_u_end", "A(u_end)")
    if len(FAIL) > nfail0:
        check(f"{name}: sampled point roots", False, "skipped after failed start, identity or width checks")
        return

    def solve(s_, par):
        return E.z_point(par.sqrt(), [arb(x) for x in s_["z_mid"]])[0]
    sampled_roots(name, steps, solve, n=6)


def verify_qfour(name="quadrature_four_component_birth"):
    """Quadrature branch above R6 (R5 in Paper A), {0, ring c, ring a, ring R}, in p0 from 0 (one phase). Cheap
    checks first: provenance, step format (dimension 5, phase p, lossless end points), tiling, exact end points,
    lo < hi, claims (all unconditional), coverage (p0 from 0 exactly to the binary64 p_end). Then the start (the
    three-ring prerequisite recorded in the metadata is the file it hashes, a complete quadrature_three_ring run, and a
    fresh root at p0 = 0 contains its R6, q, a, p, c), the driver's identity_checks (start, own boxes and shared end
    points), the width against the authenticated R6 (_branch_width), and sampled point roots inside the saved boxes
    (few: a point solve costs minutes)."""
    import quadrature_four_component_birth as Q
    meta, steps, txt = load(name)
    nfail0 = len(FAIL)
    provenance(name, meta, steps, txt)
    if not schema(name, steps, Q.NZ, ("p",), fields=("K_iv", "Zhi_box", "lo_exact", "hi_exact", "lo_iv", "hi_iv")):
        return
    need = ("p_end", "R_p_end", "delta_lower", "R6")
    check(f"{name}: coverage metadata recorded", all(k in meta for k in need))
    if not all(k in meta for k in need):
        return
    ctx.prec = 200
    tiling(name, steps, ("p",))
    if not exact_endpoints(name, steps, ("p",)):
        return
    rev = [k for k, s_ in enumerate(steps) if not bool(_dyadic(s_["lo_iv"][1]) < _dyadic(s_["hi_iv"][0]))]
    check(f"{name}: every step has lo < hi (exact end points)", not rev, f"bad {rev[:5]}")
    bad = [k for k, s_ in enumerate(steps) if s_["claim"] != "all parameters in the ball"]
    check(f"{name}: claims (all steps unconditional)", not bad, f"bad {bad[:5]}")
    check(f"{name}: coverage: p0 from 0 exactly to the binary64 p_end",
          isinstance(meta["p_end"], float) and steps[0]["lo_iv"] == exact_interval(arb(0))
          and steps[-1]["hi_iv"] == exact_interval(arb(meta["p_end"])))
    ctx.prec = 80
    if len(FAIL) > nfail0:
        check(f"{name}: expensive checks", False, "skipped after failed format, claim or coverage checks")
        return
    keys = ("R6", "q_R6", "a_R6", "p_R6", "c_R6")
    Z0 = start_root(name, meta, "prerequisite_R6", "quadrature_three_ring", keys, lambda g: Q.z_point(arb(0), g)[0])
    if Z0 is None:
        check(f"{name}: branch identity (needs the start root)", False, "skipped: the start was not verified")
        return
    try:
        n = Q.identity_checks(steps, Z0)
        check(f"{name}: branch identity on the saved boxes", True,
              f"{n} links: the start and the shared end points; every end-point root in its own box")
    except Exception as e:
        check(f"{name}: branch identity", False, f"{type(e).__name__}: {e}")
    _branch_width(name, meta, steps, "prerequisite_R6", "quadrature_three_ring", keys, "R6", "R_p_end", "R(p_end)")
    if len(FAIL) > nfail0:
        check(f"{name}: sampled point roots", False, "skipped after failed start, identity or width checks")
        return

    def solve(s_, par):
        return Q.z_point(par, [arb(x) for x in s_["z_mid"]])[0]
    sampled_roots(name, steps, solve, n=1)


TSLOPES = "transition_slopes_quad"


def verify_tslopes(replay=("R2", "R3"), replay_prec=128):
    """Certified slopes E' > 0 of the quadrature ring transitions, one transition at a time: the certificates
    transition_slopes_quad_<tag>_<attempt> (one or more transitions each). Per certificate: status complete with
    every transition proved, the run_id of the step file in the text log, every source fingerprint equal to the
    current file or to a recorded version in the history of HEAD (the commit is named), the transition table and the
    regression references unchanged. Per transition: in the table, of its
    kind and size, at one of the run's precisions, E' > 0, beta < 1 for the verified linear solve, a negative worst
    KKT cell bound, R* within 1e-6 of the table, and E' overlapping the certified slopes of R2-R6. Coverage: every
    transition of the table proved exactly once. Then a fresh replay (current driver, this machine) of `replay` at
    replay_prec bits, whose R* and E' must overlap the certified ones."""
    import transition_slopes_quad as T
    from multiprocessing import Pool
    names = sorted(f[:-len("_steps.json")] for f in os.listdir(HERE)
                   if f.startswith(TSLOPES + "_") and f.endswith("_steps.json"))
    check("tslopes: certificates present", bool(names), f"{len(names)} files")
    if not names:
        return
    table_sha = _file_sha(T.TABLE)
    recs = {r["name"]: r for r in T.load_transitions()}
    repo = os.environ.get("ACC_VERIFY_REPO", REPO)
    reg, _ = T.load_regression()
    known, seen, cert = {}, {}, {}
    ctx.prec = 192
    for name in names:
        meta, steps, txt = load(name)
        n = len(steps)
        check(f"{name}: status complete, {n} of {n} transitions proved",
              meta.get("status") == "complete" and n > 0 and meta.get("transitions") == n
              and meta.get("proved") == n and meta.get("failed") == []
              and all(s.get("status") == "proved" for s in steps))
        check(f"{name}: text log and step file from the same run", meta.get("run_id", "?") in txt, meta.get("run_id"))
        only = meta.get("only")
        check(f"{name}: the steps are the selection of the run",
              only is None or sorted(only) == sorted(s.get("name") for s in steps))
        bad = []
        for src, h in meta["sources_sha256"].items():
            if _file_sha(os.path.join(HERE, src)) == h:
                continue
            if (src, h) not in known:
                rv = _recorded_version(src, h, repo) if stageable(src) else None
                known[(src, h)] = rv[0][:12] if rv else None
            if known[(src, h)] is None:
                bad.append(src)
        old = sorted({f"{src} at {known[(src, h)]}" for src, h in meta["sources_sha256"].items()
                      if known.get((src, h))})
        check(f"{name}: sources current or recorded in the history of HEAD", not bad,
              f"not found: {bad}" if bad else (f"recorded versions: {', '.join(old)}" if old else "all current"))
        check(f"{name}: transition table unchanged since the run", meta.get("table_sha256") == table_sha)
        regd = meta.get("regression") or {}
        check(f"{name}: regression references unchanged since the run",
              sorted(regd) == sorted(T.REGRESSION)
              and all(_file_sha(os.path.join(HERE, f)) == v.get("sha256") for f, v in regd.items()))
        for s in steps:
            nm = s.get("name")
            r = recs.get(nm)
            seen[nm] = seen.get(nm, 0) + 1
            cert[nm] = s
            if r is None:
                check(f"{name}: {nm} is a transition of the table", False)
                continue
            Ep, R = arb(s["Eprime"]), arb(s["R"])
            ok = (s.get("kind") == r["kind"] and s.get("n") == r["n"] and s.get("prec") in meta.get("precs", [])
                  and bool(Ep > 0) and bool(arb(s["beta"]) < 1) and s["worst_cell_bound"] < 0
                  and bool(abs(R - arb(r["R"])) < arb("1e-6")))
            check(f"{name}: {nm} ({r['kind']}): E' > 0, beta < 1, KKT cells negative, R* at the table's", ok,
                  f"E' = {s['Eprime']}, worst cell {s['worst_cell_bound']:.2e}")
            if nm in reg:
                ctx.prec = T.REG_PREC
                check(f"{name}: {nm} E' overlaps the certified slope", bool(arb(s["Eprime"]).overlaps(arb(reg[nm]))),
                      reg[nm][:30])
                ctx.prec = 192
    missing = sorted(set(recs) - set(seen), key=lambda x: int(x[1:]))
    twice = sorted((k for k, v in seen.items() if v > 1), key=lambda x: int(x[1:]))
    check("tslopes: every transition of the table proved exactly once", not missing and not twice,
          f"{len(recs)} transitions ({min(recs, key=lambda x: int(x[1:]))}..{max(recs, key=lambda x: int(x[1:]))})"
          + (f"; missing {missing}" if missing else "") + (f"; repeated {twice}" if twice else ""))
    with Pool(min(8, os.cpu_count() or 1)) as pool:
        for nm in replay:
            if nm not in cert:
                check(f"tslopes: replay of {nm}", False, "no certificate")
                continue
            try:
                info, Ep = T.certify_transition(recs[nm], pool, replay_prec)
            except Exception as e:
                check(f"tslopes: replay of {nm}", False, f"{type(e).__name__}: {e}")
                continue
            ctx.prec = replay_prec
            ok = bool(Ep.overlaps(arb(cert[nm]["Eprime"]))) and bool(arb(info["R"]).overlaps(arb(cert[nm]["R"])))
            check(f"tslopes: fresh replay of {nm} at {replay_prec} bits overlaps its certificate (R*, E')", ok,
                  f"E' = {info['Eprime'][:28]}, {info['time']:.0f} s")


# --- feasibility of the parameter segments of the scalar Krawczyk steps (review of Paper A, Sec. IV-B) ------------
# The bounds of kkt_arb.GaussMix enclose the exact quantity at the feasible realizations of a ball (masses >= 0,
# points in [-A, A]). In the parametric Krawczyk test of a step, dF/dlambda(z~, Lambda) is used along the parameter
# segment {z~} x [lambda_m, lambda], lambda in the claimed ball Lambda = [lo, hi]; the Jacobian on the box is used
# along segments from z~ inside the slice of fixed lambda, whose feasible part is convex in the chart of the
# unknowns (points, masses, A: linear constraints; u = b^2 is only ever the parameter). Both need z~ x Lambda
# feasible, which is checked here for every step, from the recorded center (the binary64 rounding of the exact
# center, whence the ball of 2^-52 relative radius) and the exact claimed ends lo, hi. The quadrature drivers are
# not concerned: their mixture classes check their domain on the whole ball, signed masses included.
SEG_RUNS = {
    # name: (unknowns by mode, parameter by mode): maps (lambda, z) -> (A, points, masses)
    "four_point_continuation": "four", "five_point_continuation": "five", "six_point_continuation": "six",
    "seven_point_continuation": "seven", "eight_point_birth": "eight"}


def _seg_input(kind, mode, lam, z):
    """(A, inner points, masses) of the scalar input with parameter lam (a ball) and unknowns z (balls)."""
    if kind == "four":                                   # (A, q), parameter a (or u = a^2)
        A, q = z
        return A, [lam], [(1 - q) / 2, q / 2]
    if kind == "five":                                   # mix5(A, a, q, p): p0 = p
        A, a, q, p = (z[0], z[1], z[2], lam) if mode == "p" else (lam, z[0], z[1], z[2])
        return A, [a], [(1 - q - p) / 2, q / 2, p]
    if kind == "six":                                    # mix6(A, a, b, q, p), parameter b (or u = b^2)
        A, a, q, p = z
        return A, [a, lam], [(1 - q - p) / 2, q / 2, p / 2]
    if kind == "seven":                                  # mix7(A, a, b, q, p, p0)
        A, a, b, q, p, p0 = (*z, lam) if mode == "p" else (lam, *z)
        return A, [a, b], [(1 - q - p - p0) / 2, q / 2, p / 2, p0]
    if kind == "eight":                                  # mix8(A, a, b, c, q, p, s), parameter c (u = c^2)
        A, a, b, q, p, s = z
        return A, [a, b, lam], [(1 - q - p - s) / 2, q / 2, p / 2, s / 2]
    raise ValueError(kind)


def _seg_center(s, kind):
    zm = s["z_mid"] if kind != "four" else [s["A_mid"], s["q_mid"]]
    if isinstance(zm, str):
        zm = json.loads(zm)
    return [arb(x) + arb(0, abs(x) * 2.0 ** -52) for x in zm]


def _seg_ends(s):
    """Balls containing the claimed ends lo, hi (exact dyadic intervals when recorded, else the decimal balls)."""
    if "lo_iv" in s:
        return (_dyadic(s["lo_iv"][0]).union(_dyadic(s["lo_iv"][1])),
                _dyadic(s["hi_iv"][0]).union(_dyadic(s["hi_iv"][1])))
    return arb(s["lo_exact"]), arb(s["hi_exact"])


def verify_segments():
    ctx.prec = 128
    for name, kind in SEG_RUNS.items():
        try:
            d = read_steps(name)
        except Exception as e:
            check(f"segments: {name} step file readable", False, f"{type(e).__name__}: {e}")
            continue
        meta, steps = d["meta"], d["steps"]
        check(f"segments: {name} complete", meta.get("status") == "complete", meta.get("status"))
        bad, mmin, xmin = [], None, None
        for i, s in enumerate(steps):
            # the masses and points are affine in the parameter (in b = sqrt(u), increasing in u), and the
            # constraints are linear in them: feasibility at the two ends gives it on [lo, hi] (a ball hull of
            # the two ends would reach below lo by the rounding of its radius)
            mode = s.get("mode")
            lo, hi = _seg_ends(s)
            z = _seg_center(s, kind)
            if not lo >= 0:                                        # a point, a mass, u, or A: nonnegative
                bad.append(i)
                continue
            for lam in (lo, hi):
                lam = lam.sqrt() if mode == "u" else lam
                A, xs, ps = _seg_input(kind, mode, lam, z)
                m = min(arb(p.lower()) for p in ps)
                x = min(arb(A.lower()) - arb(abs(v).upper()) for v in xs)
                if not (m >= 0 and x >= 0):
                    bad.append(i)
                mmin = m if mmin is None or m < mmin else mmin
                xmin = x if xmin is None or x < xmin else xmin
        check(f"segments: {name}: center x parameter ball feasible at every step", not bad,
              f"{len(steps)} steps, smallest mass {float(mmin.mid()):.3g}, smallest A - |x| {float(xmin.mid()):.3g}"
              + (f"; failing steps {sorted(set(bad))[:10]}" if bad else ""))
    # ternary: the monotone bracket [p_-, p_+] of p0 on each A-ball is a box of feasible inputs iff 0 <= p_- and
    # p_+ <= 1 (points -A, 0, A)
    try:
        steps = read_steps("ternary_continuation")["steps"]
        ok = all(s["p_lo"] >= 0 and s["p_hi"] <= 1 for s in steps)
        check("segments: ternary_continuation: brackets within [0, 1]", ok, f"{len(steps)} steps")
    except Exception as e:
        check("segments: ternary_continuation step file readable", False, f"{type(e).__name__}: {e}")


RUNS = {"ternary": verify_ternary, "four": verify_four, "five": verify_five, "six": verify_six, "qtwo": verify_qtwo}
# optional modes, not in "all": expensive (a fresh replay of the transition), or their artifacts may be missing
EXTRA = {"qring": verify_qring, "qring_quick": lambda: verify_qring("quadrature_two_ring_quick", quick=True),
         "seven": verify_seven, "seven_quick": lambda: verify_seven("seven_point_continuation_quick", quick=True),
         "qthree": verify_qthree, "qthree_quick": lambda: verify_qthree("quadrature_three_component_quick", quick=True),
         "qthreering": verify_qthreering,
         "qthreering_quick": lambda: verify_qthreering("quadrature_three_ring_quick", quick=True),
         "eight": verify_eight, "qfour": verify_qfour, "tslopes": verify_tslopes, "segments": verify_segments}


# the run checked by each mode (for the sources staged in its snapshot)
MODE_RUN = {"ternary": "ternary_continuation", "four": "four_point_continuation", "five": "five_point_continuation",
            "six": "six_point_continuation", "qtwo": "quadrature_two_point", "qring": "quadrature_two_ring",
            "qring_quick": "quadrature_two_ring_quick", "seven": "seven_point_continuation",
            "seven_quick": "seven_point_continuation_quick", "qthree": "quadrature_three_component",
            "qthree_quick": "quadrature_three_component_quick", "qthreering": "quadrature_three_ring",
            "qthreering_quick": "quadrature_three_ring_quick", "eight": "eight_point_birth",
            "qfour": "quadrature_four_component_birth",
            "segments": "segments",     # data of several runs, no step file of this name: nothing staged
            "tslopes": TSLOPES}     # several certificates, no step file of this name: nothing staged, the current
                                    # driver runs; older fingerprints are checked against the history instead


def run_mode(k):
    """The checks of mode k, in its own process (CHILD)."""
    print(f"== {k}", flush=True)
    if not fresh_process(k):            # the mode's result is already failed: no numerical work
        return
    try:
        (RUNS.get(k) or EXTRA[k])()
    except FileNotFoundError as e:
        check(f"{k}: artifacts present", False, str(e))
    except Exception as e:              # an unexpected artifact format must fail this run, not stop the others
        check(f"{k}: verifier completed", False, f"{type(e).__name__}: {e}")


def main(which):
    t0 = time.perf_counter()
    modes = list(RUNS) if which == "all" else [which]
    if CHILD:                           # one mode, on a snapshot
        for k in modes:
            run_mode(k)
    else:                               # launcher: every mode in its own process on its own snapshot
        if any(k not in MODE_RUN for k in modes):
            print(f"unknown mode {which}; modes: all, {', '.join(MODE_RUN)}")
            return 2
        for k in modes:
            try:
                rc = snapshot(k)
            except Exception as e:      # copy or launch error: this mode fails, the others run
                check(f"{k}: snapshot process completed", False, f"{type(e).__name__}: {e}")
            else:
                if rc is not None:      # None: not launched, the failed check is already recorded
                    check(f"{k}: snapshot process without failed checks", rc == 0, f"exit status {rc}")
    print(f"\n{len(FAIL)} failed checks{': ' + '; '.join(FAIL) if FAIL else ''}; {time.perf_counter() - t0:.0f} s")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "all"))
