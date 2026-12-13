"""One record per channel from the pieces of capacity_gap.py (parallel --only groups, reruns of single inputs).

    .venv/bin/python certify/merge_capacity_gap.py quad capacity_gap_quad_p0_steps.json ... [--out capacity_gap_quad]

No certification here: the script only selects proved records and checks that the pieces belong together:
  - same inputs file (sha256, and each saved record equal to the input it names), same sources (sha256), same
    precision, degree, pieces per half-cell, H0 and HMIN;
  - every input of the file proved exactly once (failed records are kept in the log only if a later piece proves
    the same input; two proofs of one input are an error);
  - each piece's tolerance is carried into its records (tol_nats), since reruns may use a looser one;
  - the saved outward ends are rechecked at 256 bits against the exact I(P) endpoints and eps:
    C_lo <= I_lo / ln 2 and C_hi >= (I_hi + eps) / ln 2, for both the binary64 and the decimal ends.
Pieces may be complete or INCOMPLETE (an INCOMPLETE piece contributes its proved records), never ABORTED.
"""
import argparse
import hashlib
import json
import os
import time

from flint import arb, ctx

from certio import _dyadic

HERE = os.path.dirname(os.path.abspath(__file__))
SAME = ("inputs_file", "inputs_sha256", "sources_sha256", "prec_bits", "degree", "npieces", "h0", "hmin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("channel", choices=["real", "quad"])
    ap.add_argument("pieces", nargs="+", help="*_steps.json or *_steps.partial.json files (in certify/)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ctx.prec = 256
    metas, chosen, failed = [], {}, {}
    for p in a.pieces:
        path = p if os.path.isabs(p) else os.path.join(HERE, p)
        d = json.load(open(path))
        m = d["meta"]
        assert m["status"] in ("complete", "INCOMPLETE"), f"{p}: status {m['status']}"
        assert m["name"].startswith(f"capacity_gap_{a.channel}"), f"{p}: channel"
        if metas:
            for k in SAME:
                assert m[k] == metas[0][k], f"{p}: {k} differs from {a.pieces[0]}"
        metas.append(m)
        for s in d["steps"]:
            i = s["index"]
            assert i in m["indices"], f"{p}: index {i} not requested"
            if s["status"] == "proved":
                assert i not in chosen, f"input {i} proved twice"
                chosen[i] = dict(s, tol_nats=m["tol_nats"], run_id=m["run_id"])
            else:
                failed.setdefault(i, []).append({"run_id": m["run_id"], "reason": s.get("reason", "")})
    raw = open(os.path.join(HERE, metas[0]["inputs_file"]), "rb").read()
    assert hashlib.sha256(raw).hexdigest() == metas[0]["inputs_sha256"], "inputs file changed since the runs"
    inputs = json.loads(raw)["inputs"]
    missing = sorted(set(range(len(inputs))) - set(chosen))
    assert not missing, f"inputs not proved: {missing}"
    ln2 = arb(2).log()
    for i, s in chosen.items():
        assert s["rec"] == inputs[i], f"input {i}: record differs from the inputs file"
        Ilo, Ihi = (_dyadic(v) for v in s["I_nats_exact"])
        eps = arb(s["eps_nats_upper"])
        assert eps >= 0 and arb(s["eps_nats_str_up"]) >= eps, f"input {i}: eps"
        lo, hi = Ilo / ln2, (Ihi + eps) / ln2
        for c_lo, c_hi in (s["C_bits"], s["C_bits_str"]):
            assert arb(c_lo) <= lo and arb(c_hi) >= hi, f"input {i}: C ends not outward"
    steps = [chosen[i] for i in range(len(inputs))]
    meta = {k: metas[0][k] for k in SAME}
    meta.update({"name": f"capacity_gap_{a.channel}", "merged": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "status": "complete", "inputs": len(steps),
                 "pieces": [{"file": os.path.basename(p), "run_id": m["run_id"], "status": m["status"],
                             "started": m["started"], "tol_nats": m["tol_nats"], "indices": m["indices"],
                             "workers": m["workers"]} for p, m in zip(a.pieces, metas)],
                 "superseded_failures": {str(k): v for k, v in sorted(failed.items())},
                 "max_eps_nats_upper": max(s["eps_nats_upper"] for s in steps)})
    base = os.path.join(HERE, a.out or f"capacity_gap_{a.channel}")
    with open(base + "_steps.json", "w") as g:
        json.dump({"meta": meta, "steps": steps}, g, indent=1, allow_nan=False)
    key = "A" if a.channel == "real" else "SNRdb"
    with open(base + ".txt", "w") as g:
        g.write("# " + json.dumps(meta, allow_nan=False) + "\n")
        g.write(f"# {key}  C_lo_bits  C_hi_bits  eps_nats_up  tol_nats  nodes  rounds\n")
        for s in steps:
            g.write(f"{s['rec'][key]}  {s['C_bits_str'][0]}  {s['C_bits_str'][1]}  {s['eps_nats_str_up']}  "
                    f"{s['tol_nats']}  {s['nodes']}  {s['rounds']}\n")
    print(f"merged {len(steps)} inputs from {len(metas)} pieces -> {os.path.basename(base)}_steps.json, .txt; "
          f"max eps {meta['max_eps_nats_upper']:.3e} nats; superseded failures {sorted(failed)}")


if __name__ == "__main__":
    main()
