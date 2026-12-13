"""Result handling for the certification drivers.

Each run writes its log to <name>.partial.txt and snapshots the accepted steps to
<name>_steps.partial.json: sequential drivers snapshot at least every 30 s (and at the end), parallel
drivers after each completed chunk (each worker also appends its accepted steps, one JSON record per
line, to <chunk log>.jsonl as soon as they are accepted). Snapshots are written to a temporary file
and atomically renamed, with allow_nan=False, so a non-finite number makes the write fail. Only a run
whose checks all pass is published under the canonical names (<name>_steps.json first, then
<name>.txt), and both carry the same run_id. A run that ends with an exception is marked ABORTED in
both partial files. The metadata record precision, library versions and source fingerprints.
Interval endpoints in the JSON are binary64 summaries for plotting and restarting, except the
fields ending in _exact or _box, which are decimal ball strings at full precision.
"""
import hashlib
import json
import os
import platform
import sys
import time
import uuid

import flint


class CertError(Exception):
    """A mathematical precondition of a certificate failed (never use assert for these)."""


def require(cond, msg):
    if not cond:
        raise CertError(msg)


def read_prerequisite(fname):
    """A preceding certificate <fname> (a RunLog text file): its own first and last records (header and final
    record), and its SHA-256. None if the file is missing. No claims; check_prerequisite checks the content."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, fname)
    if not os.path.exists(path):
        return None
    raw = open(path, "rb").read()
    lines = raw.decode().rstrip().splitlines()
    head = json.loads(lines[0][2:]) if lines and lines[0].startswith("# {") else {}
    final = json.loads(lines[-1][2:]) if lines and lines[-1].startswith("# {") else {}
    return {"file": fname, "header": head, "final": final, "sha256": hashlib.sha256(raw).hexdigest()}


def prerequisite_meta(pre):
    """Nested provenance of a prerequisite, for the metadata of the consuming run."""
    if pre is None:
        return None
    return {"file": pre["file"], "sha256": pre["sha256"], "final": pre["final"],
            "producer": {k: pre["header"].get(k) for k in ("name", "started", "prec_bits", "sources_sha256", "run_id")}}


def check_prerequisite(pre, producer, keys):
    """The prerequisite is a complete run of <producer> (its own final record; header and final record share a
    nonempty run_id) whose final record has the enclosures <keys>; returns them as balls at the current
    precision (the decimal strings are outward-rounded enclosures)."""
    require(pre is not None, f"the certificate of {producer} is missing")
    hd, fin = pre["header"], pre["final"]
    require(hd.get("name") == producer, f"the prerequisite {pre['file']} is a {producer} run")
    require(fin.get("status") == "complete", f"the certificate {pre['file']} is complete (its own final record)")
    ids = (hd.get("run_id"), fin.get("run_id"))
    require(isinstance(ids[0], str) and ids[0] != "" and ids[0] == ids[1],
            f"the header and the final record of {pre['file']} share their run_id")
    out = {}
    for k in keys:
        require(isinstance(fin.get(k), str), f"{pre['file']} records {k}")
        out[k] = flint.arb(fin[k])
        require(out[k].is_finite(), f"{pre['file']}: {k} is finite")
    return out


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class RunLog:
    def __init__(self, name, sources, prec, extra=None):
        here = os.path.dirname(os.path.abspath(__file__))
        self.base = os.path.join(here, name)
        self.txt_partial = self.base + ".partial.txt"
        self.json_partial = self.base + "_steps.partial.json"
        self.meta = {
            "name": name,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": platform.python_version(),
            "python_flint": getattr(flint, "__version__", "?"),
            "prec_bits": prec,
            "sources_sha256": {os.path.basename(s): _sha(os.path.join(here, s)) for s in sources},
            "status": "running",
            "run_id": uuid.uuid4().hex,
        }
        if extra:
            self.meta.update(extra)
        self.steps = []
        self.f = open(self.txt_partial, "w")
        self.say("# " + json.dumps(self.meta))

    def say(self, s):
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()

    def _snapshot(self):
        tmp = self.json_partial + ".tmp"
        with open(tmp, "w") as g:
            json.dump({"meta": self.meta, "steps": self.steps}, g, indent=1, allow_nan=False)
        os.replace(tmp, self.json_partial)
        self._last = time.monotonic()

    def step(self, info):
        """Accept one step; snapshot at most every 30 s (a full rewrite per step is quadratic)."""
        self.steps.append(info)
        if time.monotonic() - getattr(self, "_last", 0.0) > 30:
            self._snapshot()

    def add_steps(self, infos):
        """Accept a completed chunk of steps and snapshot."""
        self.steps.extend(infos)
        self._snapshot()

    def finish(self, ok, summary):
        self.meta["status"] = "complete" if ok else "INCOMPLETE"
        self.meta.update(summary)
        self.say("# " + json.dumps({"status": self.meta["status"], "run_id": self.meta["run_id"], **summary},
                                   allow_nan=False))
        self.f.close()
        self._snapshot()
        if ok:
            os.replace(self.json_partial, self.base + "_steps.json")
            os.replace(self.txt_partial, self.base + ".txt")
        return ok

    def abort(self, exc):
        """Mark the run as ABORTED (exception or interruption) in both partial files."""
        try:
            self.meta["status"] = "ABORTED"
            self.say(f"RUN ABORTED: {type(exc).__name__}: {exc}")
            self.say("# " + json.dumps({"status": "ABORTED", "run_id": self.meta["run_id"]}))
            self.f.close()
            self._snapshot()
        except Exception:
            pass


def exit_status(ok):
    sys.exit(0 if ok else 1)


# --- exact serialization of validated boxes (review F02 of 2026-11-25) -------------------------------
# A decimal string of a ball (arb.str(n, radius=True)) folds the rounding of the printed midpoint into the
# radius and can be much wider than the ball. That is safe for a root enclosure but not for a box on which
# uniqueness was proved. Boxes used for branch identity are therefore stored by their exact dyadic endpoints.
def exact_interval(x):
    """[lower, upper] of the ball x as exact dyadic strings 'm*2^e'. The end points are those of Arb's lower() and
    upper() at the current precision, which may be rounded outward from mid -+ rad: an outer enclosure of the ball.
    Used for Krawczyk boxes K saved after the strict test K inside Zb at the same precision, so that the saved
    interval stays inside the validated Zb."""
    from flint import arb
    out = []
    for v in (arb(x).lower(), arb(x).upper()):
        m, e = arb(v).man_exp()
        out.append(f"{int(m)}*2^{int(e)}")
    return out


def _dyadic(s):
    from flint import arb, fmpz
    m, e = s.split("*2^")
    return arb(fmpz(int(m))) * arb(2) ** int(e)


def interval_contains(iv, z):
    """True if the ball z lies inside the exact interval iv (as stored by exact_interval). Exact comparisons
    at 400 bits (the endpoints are dyadic with at most a few hundred bits)."""
    from flint import arb, ctx
    old = ctx.prec
    ctx.prec = 400
    try:
        lo, hi = _dyadic(iv[0]), _dyadic(iv[1])
        z = arb(z)
        return bool(lo <= arb(z.lower()) and arb(z.upper()) <= hi)
    finally:
        ctx.prec = old


def box_contains(ivs, zs):
    """Every coordinate of zs in the corresponding interval of ivs; the two boxes must have the same positive
    dimension (diff review of 5791d16, item 3)."""
    ivs, zs = list(ivs), list(zs)
    if len(ivs) != len(zs) or not ivs:
        raise ValueError(f"box_contains: dimensions {len(ivs)} and {len(zs)}")
    return all(interval_contains(iv, z) for iv, z in zip(ivs, zs))


class IV:
    """An exactly stored interval with the containment test of a box component."""

    def __init__(self, iv):
        self.iv = iv

    def contains(self, z):
        return interval_contains(self.iv, z)
