"""Rigorous enclosures (Arb, 128 bits) of the constants of docs/proofs/normal_forms.tex at the certified
transitions A1..A6 of the AC-AWGN channel. Reviewed (61469e8; A6 in 9f49422); output: normal_form_enclosures.txt
(RunLog, with the source and prerequisite fingerprints and the input balls), values with 36 digits. At a
splitting the key (b^2)' is the initial slope of the squared position of the NEW central pair (at A6 not the
existing pair b).

For each transition: the transition derivative along the old branch (G0'(Abar) at an appearance, H'(Abar) at a
splitting), sigma0 or sigma_u with the bounds of Theorems 2-3, the initial slope of the new variable (m0' or
(b^2)'), the jump of C'' (Corollary 2), and C'(Abar) = 2 w g'(Abar) (Theorem 4), together with a rigorous check
that the extended Hessian is negative definite (all pivots of its LDL^T factorization negative).

Inputs: the certified enclosures in the final records of the certificates (ternary, four-, five-, six-,
seven-point),
read with certio.check_prerequisite (complete runs, consistent run_id). The target is the value at the exact
transition input, which lies in these balls and where the identities used below hold (the gradient of Phi
vanishes, so that R = 0 in Lemma 2 and the Hessian is -Gamma + D): ball arithmetic over the input balls
encloses that value. At other parameters in the balls -Gamma + D need not be the Hessian; the enclosures are
claims about the exact transition only. The comparisons of sigma with the upper endpoints of its bounds are
numerical sanity checks; the bounds themselves follow from the Schur identities (review of 61469e8).

Quantities (notation of the note; theta = old unknowns in the order masses, [m0], positions):
  Gamma_jl = int v_j v_l / f dy, v_j = df/dtheta_j; v_A = df/dA = w (phi'(y + A) - phi'(y - A));
  D = diag(m_k g''(x_k)) on the positions, D_u = (p/12) g''''(0) for the splitting direction v_u = (p/2) phi'';
  H = -Gamma + D;  b_j = d/dA (dPhi/dtheta_j) = -Gamma_{jA} - g'(A) [j a mass row];
  appearance (new index 0): S = H_00 - H_0O H_OO^{-1} H_O0, c = b_0 - H_0O H_OO^{-1} b_O = G0'(Abar),
      sigma0 = -S, m0' = c / sigma0, jump = c^2 / sigma0;
  splitting (new index u): S_u, c likewise, H' = (2/p) c, sigma_u = -(2/p) S_u, (b^2)' = H'/sigma_u,
      jump = c^2 / (-S_u) = (p/2) H'^2 / sigma_u.
Gram integrals: acb.integral on [-Lw, Lw], Lw = 3 ceil(A) + 14 (exact), T = Lw - A >= 2A + 14, plus the tail bound
  |v_j v_l| / f <= C_j C_l ((y + A)^2 + 1)^2 phi(y - A) / w_lo for y >= A + T (and symmetrically), since
  |phi^(k)(t)| <= (t^2 + 1) phi(t) for k <= 2, phi(y - s) <= phi(y - A) for |s| <= A <= y, f >= w phi(y - A);
  for t >= T >= 2A + 1, (t + 2A)^2 + 1 <= 5 t^2, so the tail is at most
  2 C_j C_l / w_lo * 25 int_T^inf t^4 phi(t) dt = 50 C_j C_l / w_lo * ((T^3 + 3T) phi(T) + 3 Q(T)).
The second and fourth derivatives of g and g'(A) are those of kkt_arb.GaussMix, with its own tail bounds and
explicit offsets (exact zeros for an atom and itself).

Run (after review): .venv/bin/python certify/normal_form_enclosures.py
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import acb, arb, arb_mat, ctx, fmpz  # noqa: E402
from certio import read_prerequisite, check_prerequisite, prerequisite_meta, RunLog, CertError, require  # noqa: E402
from kkt_arb import GaussMix, integrate, _phi_c, _Q, _pdf  # noqa: E402

PREC = 128


# --- vectors: lists of terms (coefficient, derivative order k, shift s) meaning c * phi^(k)(y - s) --------
def phik(t, k):
    """phi^(k)(t) for an acb t, k = 0, 1, 2."""
    e = acb(_phi_c()) * (-t * t / 2).exp()
    if k == 0:
        return e
    if k == 1:
        return -t * e
    if k == 2:
        return (t * t - 1) * e
    raise ValueError(f"phik supports orders 0 to 2, not {k!r}")


def vec_eval(terms, y):
    return sum((acb(c) * phik(y - acb(s), k) for c, k, s in terms), acb(0))


def vec_bound(terms):
    """C_j = sum |c| (upper bound)."""
    return sum((arb(arb(c).abs_upper()) for c, _, _ in terms), arb(0))


class Transition:
    """Old CAID at Abar: outer atoms +-A (mass w each), interior pairs (x_k, m_k) (mass m_k/2 at each of +-x_k),
    optional origin mass m0."""

    def __init__(self, A, pairs, m0=None):
        self.A = arb(A)
        self.pairs = [(arb(x), arb(m)) for x, m in pairs]
        self.m0 = None if m0 is None else arb(m0)
        self.w = (1 - sum((m for _, m in self.pairs), arb(0)) - (self.m0 or 0)) / 2
        require(self.w > 0, "outer mass positive")
        # atoms: label, position, mass
        self.atoms = [("-A", -self.A, self.w)]
        for k, (x, m) in reversed(list(enumerate(self.pairs))):
            self.atoms.append((f"-x{k}", -x, m / 2))
        if self.m0 is not None:
            self.atoms.append(("0", arb(0), self.m0))
        for k, (x, m) in enumerate(self.pairs):
            self.atoms.append((f"+x{k}", x, m / 2))
        self.atoms.append(("+A", self.A, self.w))
        self.gm = GaussMix([a[1] for a in self.atoms], [a[2] for a in self.atoms], self.A)
        require(self.A > 0, "A > 0")
        require(all(m >= 0 and x > 0 and x < self.A for x, m in self.pairs) and (self.m0 is None or self.m0 >= 0),
                "physical input: masses >= 0, interior points in (0, A)")
        Au = int(fmpz(arb(self.A.upper()).ceil().unique_fmpz()))   # Arb integer ceiling (no binary64 rounding)
        self.Lw = arb(3 * Au + 14)                      # exact window [-Lw, Lw]
        self.T = self.Lw - arb(self.A.upper())          # y - A >= T beyond the window
        require(self.T >= 2 * arb(self.A.upper()) + 1, "tail bound: T >= 2A + 1")

    def offs(self, label, x):
        """Offsets x - x_j, with an exact 0 for the atom labelled like x."""
        return [arb(0) if lab == label else arb(x) - pos for lab, pos, _ in self.atoms]

    def f(self, y):
        return sum((acb(m) * phik(y - acb(pos), 0) for _, pos, m in self.atoms), acb(0))

    # directions
    def v_mass(self, k):
        x, _ = self.pairs[k]
        h = arb(1) / 2
        return [(h, 0, x), (h, 0, -x), (-h, 0, self.A), (-h, 0, -self.A)]

    def v_origin(self):
        h = arb(1) / 2
        return [(arb(1), 0, arb(0)), (-h, 0, self.A), (-h, 0, -self.A)]

    def v_pos(self, k):
        x, m = self.pairs[k]
        return [(m / 2, 1, -x), (-m / 2, 1, x)]

    def v_A(self):
        return [(-self.w, 1, self.A), (self.w, 1, -self.A)]

    def v_u(self, p):
        return [(p / 2, 2, arb(0))]

    def gram(self, V):
        """Gamma_jl = int v_j v_l / f, with the tail bound of the module docstring."""
        L = self.Lw
        T = self.T
        w_lo = arb(self.w.lower())
        require(w_lo > 0, "w > 0 for the tail bound")
        tail_unit = 50 / w_lo * ((T ** 3 + 3 * T) * _pdf(T) + 3 * _Q(T))
        n = len(V)
        G = [[None] * n for _ in range(n)]
        for j in range(n):
            for l in range(j, n):
                Vj, Vl = V[j], V[l]

                def integrand(y, analytic):
                    return vec_eval(Vj, y) * vec_eval(Vl, y) / self.f(y)
                val = integrate(integrand, -L, L, rel_tol=arb(2) ** (-PREC + 20))
                tail = vec_bound(Vj) * vec_bound(Vl) * tail_unit
                G[j][l] = G[l][j] = val + arb(0, arb(tail.abs_upper()))
        return G

    def d2g_at(self, k):
        x, _ = self.pairs[k]
        return self.gm.d2g(x, self.offs(f"+x{k}", x))

    def d4g_origin(self):
        return self.gm.d4g(arb(0), self.offs("0", arb(0)))

    def dg_A(self):
        return self.gm.dg(self.A, self.offs("+A", self.A))


def schur(H, b, k):
    """Schur complement of H on the index k, and the reduced right-hand side c = b_k - H_kI H_II^{-1} b_I."""
    idx = [j for j in range(len(H)) if j != k]
    if not idx:
        return H[k][k], b[k]
    HII = arb_mat([[H[i][j] for j in idx] for i in idx])
    rhs = arb_mat([[H[i][k], b[i]] for i in idx])
    X = HII.solve(rhs)
    S = H[k][k] - sum((H[k][idx[r]] * X[r, 0] for r in range(len(idx))), arb(0))
    c = b[k] - sum((H[k][idx[r]] * X[r, 1] for r in range(len(idx))), arb(0))
    return S, c


def negative_definite(H):
    """All pivots of the LDL^T factorization (successive Schur complements) are negative: -H is positive
    definite (Sylvester), rigorously in ball arithmetic."""
    M = [row[:] for row in H]
    n = len(M)
    for k in range(n):
        piv = M[k][k]
        if not piv < 0:
            return False
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = M[i][j] - M[i][k] * M[k][j] / piv
    return True


def hessian_and_b(tr, V, vA, pos_slice, mass_rows):
    """H = -Gamma + D and b on the directions V (D on the positions given by pos_slice: (index, k))."""
    G = tr.gram(V + [vA])
    n = len(V)
    H = [[-G[i][j] for j in range(n)] for i in range(n)]
    for i, k in pos_slice:
        _, m = tr.pairs[k]
        H[i][i] = H[i][i] + m * tr.d2g_at(k)
    gA = tr.dg_A()
    b = [-G[i][n] - (gA if i in mass_rows else 0) for i in range(n)]
    return H, b, G, gA


def appearance(name, tr):
    """New mass at the origin: directions (masses, m0, positions), new index n_pairs."""
    n = len(tr.pairs)
    V = [tr.v_mass(k) for k in range(n)] + [tr.v_origin()] + [tr.v_pos(k) for k in range(n)]
    H, b, G, gA = hessian_and_b(tr, V, tr.v_A(), [(n + 1 + k, k) for k in range(n)], set(range(n + 1)))
    S, c = schur(H, b, n)
    sigma0 = -S
    require(negative_definite(H), f"{name}: extended Hessian negative definite")
    require(sigma0 > 0 and arb(sigma0.upper()) <= arb(G[n][n].upper()), f"{name}: 0 < sigma0 <= Gamma_00")
    require(c > 0, f"{name}: G0'(Abar) > 0")
    out = {"type": "appearance", "G0'": c, "sigma0": sigma0, "m0'": c / sigma0, "jump C''": c * c / sigma0,
           "C'": 2 * tr.w * gA}
    return out


def splitting(name, tr):
    """The origin mass p splits: directions (masses, p, positions, u), new index last."""
    n = len(tr.pairs)
    p = tr.m0
    V = ([tr.v_mass(k) for k in range(n)] + [tr.v_origin()] + [tr.v_pos(k) for k in range(n)]
         + [tr.v_u(p)])
    H, b, G, gA = hessian_and_b(tr, V, tr.v_A(), [(n + 1 + k, k) for k in range(n)], set(range(n + 1)))
    g4 = tr.d4g_origin()
    ku = len(V) - 1
    H[ku][ku] = H[ku][ku] + p / 12 * g4
    S, c = schur(H, b, ku)
    sigma_u = -(2 / p) * S
    Hp = (2 / p) * c
    require(g4 < 0, f"{name}: g''''(0) < 0")
    require(negative_definite(H), f"{name}: extended Hessian (with u) negative definite")
    require(sigma_u > -g4 / 6 and arb(sigma_u.upper()) <= arb((-g4 / 6 + 2 / p * G[ku][ku]).upper()),
            f"{name}: -g''''(0)/6 < sigma_u <= -g''''(0)/6 + 2 p int v_u^2/f")
    require(Hp > 0, f"{name}: H'(Abar) > 0")
    return {"type": "splitting", "H'": Hp, "g4(0)": g4, "sigma_u": sigma_u, "(b^2)'": Hp / sigma_u,
            "jump C''": p / 2 * Hp * Hp / sigma_u, "C'": 2 * tr.w * gA}


def main():
    ctx.prec = PREC
    res = {}
    pres = {f: read_prerequisite(f + ".txt") for f in ("ternary_continuation", "four_point_continuation",
                                                       "five_point_continuation", "six_point_continuation",
                                                       "seven_point_continuation")}
    run = RunLog("normal_form_enclosures", ["kkt_arb.py", "certio.py", "normal_form_enclosures.py"], PREC,
                 extra={"prerequisites": {f: prerequisite_meta(pr) for f, pr in pres.items()}})
    ok = False
    try:
        t3 = check_prerequisite(pres["ternary_continuation"], "ternary_continuation", ("A1", "A2", "p0_A2"))
        f4 = check_prerequisite(pres["four_point_continuation"], "four_point_continuation", ("A3", "a_A3", "q_A3"))
        f5 = check_prerequisite(pres["five_point_continuation"], "five_point_continuation",
                                ("A4", "a_A4", "q_A4", "p_A4"))
        s6 = check_prerequisite(pres["six_point_continuation"], "six_point_continuation",
                                ("A5", "b_A5", "a_A5", "q_A5", "p_A5"))
        s7 = check_prerequisite(pres["seven_point_continuation"], "seven_point_continuation",
                                ("A6", "a_A6", "b_A6", "q_A6", "p_A6", "p0_A6"))
        cases = [
            ("A1", appearance, Transition(t3["A1"], [])),
            ("A2", splitting, Transition(t3["A2"], [], m0=t3["p0_A2"])),
            ("A3", appearance, Transition(f4["A3"], [(f4["a_A3"], f4["q_A3"])])),
            ("A4", splitting, Transition(f5["A4"], [(f5["a_A4"], f5["q_A4"])], m0=f5["p_A4"])),
            ("A5", appearance, Transition(s6["A5"], [(s6["a_A5"], s6["q_A5"]), (s6["b_A5"], s6["p_A5"])])),
            # A6: the mass p0 at the origin of the seven-point input splits (pairs +-a with q, +-b with p)
            ("A6", splitting, Transition(s7["A6"], [(s7["a_A6"], s7["q_A6"]), (s7["b_A6"], s7["p_A6"])],
                                         m0=s7["p0_A6"])),
        ]
        for name, fn, tr in cases:
            run.say(f"{name}: input A = {tr.A.str(36, radius=True)}, pairs "
                    f"{[(x.str(30, radius=True), m.str(30, radius=True)) for x, m in tr.pairs]}, origin mass "
                    f"{None if tr.m0 is None else tr.m0.str(30, radius=True)}")
            out = fn(name, tr)
            res[name] = {k: (v if isinstance(v, str) else v.str(36, radius=True)) for k, v in out.items()}
            run.say(f"{name}: {json.dumps(res[name])}")
        ok = True
    except CertError as e:
        run.say(f"FAILED: {e}")
    except BaseException as e:
        run.abort(e)
        raise
    return 0 if run.finish(ok, res) else 1


if __name__ == "__main__":
    sys.exit(main())
