"""Table of the certified transitions of the CAID (AC-AWGN A1..A6, quadrature R2..R6): position and probability of
every amplitude of the input AT the transition (at an appearance the new point has zero mass; at an opening or a
splitting the central mass is recorded at radius 0, before it moves), from the final records of the
certificates (checked complete with certio.check_prerequisite). Every printed digit is certified: each value is
the decimal truncation that all the points of its ball share (computed from the exact ball end points). The row of
R6 is written only if certify/quadrature_three_ring.txt exists (then it must be a complete run of
quadrature_three_ring); without it the table is that of R2..R5, and a note says so on the terminal.

The rows R7..R35 come from the slope certificates certify/transition_slopes_quad_<tag>_<attempt> (T1): the
Krawczyk box of (ring radii, masses [, p0], R) of each transition, whose point satisfies the KKT conditions at R
(so it is the capacity-achieving input) and the transition equation E = 0. Every transition of the numerical
table from R7 on must be proved exactly once by a complete certificate; their full checks are
certify/verify_runs.py tslopes. The numbering is that of the numerical table: the certificates do not exclude
another transition between two listed ones.

Run: .venv/bin/python tools/certified_transitions_table.py   (writes docs/tables/caid_transitions_certified.txt)
"""
import glob
import json
import math
import os
import re
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "certify"))
from flint import arb, ctx  # noqa: E402
from certio import read_prerequisite, check_prerequisite, require, _dyadic  # noqa: E402

ctx.prec = 256


def _exact(v):
    m, e = arb(v).man_exp()
    return Fraction(int(m)) * Fraction(2) ** int(e)


def prefix(x, maxdec=24):
    """The decimal truncation shared by all the points of the ball x (x > 0)."""
    x = arb(x)
    lo, hi = _exact(x.lower()), _exact(x.upper())
    require(lo > 0, "positive ball")
    best = None
    for d in range(maxdec + 1):
        ta, tb = int(lo * 10 ** d), int(hi * 10 ** d)
        if ta != tb:
            break
        best = (ta, d)
    require(best is not None, "at least the integer part is certified")
    t, d = best
    s = str(t).rjust(d + 1, "0")
    return s[:-d] + "." + s[-d:] if d else s


def line_value(fname, pat):
    """The enclosure on the single line of the certificate that starts with pat (e.g. 'q(R4) in ')."""
    raw = open(os.path.join(HERE, "..", "certify", fname)).read()
    lines = [ln for ln in raw.splitlines() if ln.startswith(pat)]
    require(len(lines) == 1, f"one line '{pat}' in {fname}")
    m = re.match(re.escape(pat) + r"(\[[^\]]+\])", lines[0])
    require(m is not None, f"enclosure syntax of '{pat}' in {fname}")
    return arb(m.group(1))


def cert(fname, producer, keys):
    return check_prerequisite(read_prerequisite(fname), producer, keys)


def slope_rows(first=7):
    """(name, kind, R, [(radius, probability)]) of the transitions R<first>.. from the slope certificates."""
    found = {}
    for f in sorted(glob.glob(os.path.join(HERE, "..", "certify", "transition_slopes_quad_*_steps.json"))):
        d = json.load(open(f))
        meta = d["meta"]
        require(meta.get("status") == "complete" and meta.get("failed") == [], f"{os.path.basename(f)} complete")
        txt = open(f[:-len("_steps.json")] + ".txt").read()
        require(meta.get("run_id", "?") in txt, f"{os.path.basename(f)}: text log of the same run")
        for st in d["steps"]:
            require(st.get("status") == "proved", f"{os.path.basename(f)}: {st.get('name')} proved")
            if int(st["name"][1:]) >= first:
                require(st["name"] not in found, f"{st['name']} certified once")
                found[st["name"]] = st
    rows = []
    for name in sorted(found, key=lambda x: int(x[1:])):
        st = found[name]
        n, opening = st["n"], st["kind"] == "opening"
        K = [_dyadic(a).union(_dyadic(b)) for a, b in st["K_iv"]]
        require(len(K) == 2 * n + int(opening) + 1, f"{name}: box dimension")
        rs, ms, R = K[:n], K[n:2 * n], K[-1]
        p0 = K[2 * n] if opening else arb(0)
        aw = ([(arb(0), p0)] if opening else []) + list(zip(rs, ms)) + [(R, 1 - sum(ms, arb(0)) - p0)]
        kind = "the mass at 0 opens into a ring" if opening else "a mass appears at 0"
        rows.append((name, kind, R, aw))
    return rows


def main():
    rows = []
    t = cert("ternary_continuation.txt", "ternary_continuation", ("A1", "A2", "p0_A2"))
    rows.append(("A1", "a point appears at 0", t["A1"], [(t["A1"], arb(1))]))
    rows.append(("A2", "the mass at 0 splits", t["A2"], [(arb(0), t["p0_A2"]), (t["A2"], 1 - t["p0_A2"])]))
    f = cert("four_point_continuation.txt", "four_point_continuation", ("A3", "a_A3", "q_A3"))
    rows.append(("A3", "a point appears at 0", f["A3"], [(f["a_A3"], f["q_A3"]), (f["A3"], 1 - f["q_A3"])]))
    v = cert("five_point_continuation.txt", "five_point_continuation", ("A4", "a_A4", "q_A4", "p_A4"))
    rows.append(("A4", "the mass at 0 splits", v["A4"], [(arb(0), v["p_A4"]), (v["a_A4"], v["q_A4"]),
                                                         (v["A4"], 1 - v["q_A4"] - v["p_A4"])]))
    s6 = cert("six_point_continuation.txt", "six_point_continuation", ("A5", "a_A5", "b_A5", "q_A5", "p_A5"))
    rows.append(("A5", "a point appears at 0", s6["A5"], [(s6["b_A5"], s6["p_A5"]), (s6["a_A5"], s6["q_A5"]),
                                                          (s6["A5"], 1 - s6["q_A5"] - s6["p_A5"])]))
    s7 = cert("seven_point_continuation.txt", "seven_point_continuation",
              ("A6", "a_A6", "b_A6", "q_A6", "p_A6", "p0_A6"))
    rows.append(("A6", "the mass at 0 splits", s7["A6"],
                 [(arb(0), s7["p0_A6"]), (s7["b_A6"], s7["p_A6"]), (s7["a_A6"], s7["q_A6"]),
                  (s7["A6"], 1 - s7["q_A6"] - s7["p_A6"] - s7["p0_A6"])]))
    qrows = []
    r1 = cert("quadrature_single_ring.txt", "quadrature_single_ring", ("R2",))
    qrows.append(("R2", "a mass appears at 0", r1["R2"], [(r1["R2"], arb(1))]))
    r2 = cert("quadrature_two_point.txt", "quadrature_two_point", ("R3", "p0_R3"))
    qrows.append(("R3", "the mass at 0 opens into a ring", r2["R3"], [(arb(0), r2["p0_R3"]), (r2["R3"], 1 - r2["p0_R3"])]))
    r3 = cert("quadrature_two_ring.txt", "quadrature_two_ring", ("R4", "a_R4"))
    q4 = line_value("quadrature_two_ring.txt", "q(R4) in ")
    qrows.append(("R4", "a mass appears at 0", r3["R4"], [(r3["a_R4"], q4), (r3["R4"], 1 - q4)]))
    r4 = cert("quadrature_three_component.txt", "quadrature_three_component", ("R5", "q_R5", "a_R5", "p0_R5"))
    qrows.append(("R5", "the mass at 0 opens into a ring", r4["R5"],
                  [(arb(0), r4["p0_R5"]), (r4["a_R5"], r4["q_R5"]), (r4["R5"], 1 - r4["q_R5"] - r4["p0_R5"])]))
    pre = read_prerequisite("quadrature_three_ring.txt")
    if pre is None:
        print("note: no certify/quadrature_three_ring.txt, the table stops at R5\n")
    else:
        r6 = check_prerequisite(pre, "quadrature_three_ring", ("R6", "q_R6", "a_R6", "p_R6", "c_R6"))
        qrows.append(("R6", "a mass appears at 0", r6["R6"],
                      [(r6["c_R6"], r6["p_R6"]), (r6["a_R6"], r6["q_R6"]), (r6["R6"], 1 - r6["q_R6"] - r6["p_R6"])]))
    srows = slope_rows()

    def fmt(x):
        x = arb(x)
        if x.rad().is_zero() and x.is_integer():   # exact integers (0 at the origin, probability 1)
            return str(int(x.unique_fmpz()))
        return prefix(x)

    out = os.path.join(HERE, "..", "docs", "tables", "caid_transitions_certified.txt")
    with open(out, "w") as fh:
        fh.write("# Certified transitions of the capacity-achieving input (every digit certified: truncation shared by\n"
                 "# the whole enclosure). At each transition, amplitude : probability for the amplitudes >= 0 of the\n"
                 "# input AT the transition (at an appearance the new point or ring has zero probability; at an opening or\n"
                 "# a splitting the central mass is recorded at amplitude 0, before it moves); the probability of an\n"
                 "# amplitude is the total over its points (both points of a pair, a whole ring). Generated by\n"
                 "# tools/certified_transitions_table.py from the final records of the certificates in certify/.\n#\n"
                 "# Real AC-AWGN channel, unit noise variance, peak amplitude A.\n")
        for name, kind, Av, aw in rows:
            fh.write(f"{name} = {fmt(Av)}  ({kind})\n")
            for x, q in aw:
                fh.write(f"    {fmt(x):>32} : {fmt(q)}\n")
        fh.write("#\n# Quadrature (complex) channel, unit noise variance per real dimension, ring radius R (peak SNR\n"
                 "# R^2/2). In the normalization of peak_cap_stable.m (total noise power 1) the radius is R/sqrt(2).\n")
        def qwrite(rows_):
            for name, kind, Rv, aw in rows_:
                fh.write(f"{name} = {fmt(Rv)}  ({kind}; peak SNR {10 * math.log10(float(Rv) ** 2 / 2):.4f} dB)\n")
                for x, q in aw:
                    fh.write(f"    {fmt(x):>32} : {fmt(q)}\n")
        qwrite(qrows)
        if srows:
            fh.write("#\n# R7 on: from the slope certificates transition_slopes_quad_* (T1), the Krawczyk box of each\n"
                     "# transition (KKT conditions at R and the transition equation E = 0, with E' > 0). Numbered as in\n"
                     "# docs/tables/quadrature_rings_matlab_transitions.txt: another transition between two listed ones is\n"
                     "# not excluded.\n")
            qwrite(srows)
    print(open(out).read())


if __name__ == "__main__":
    main()
