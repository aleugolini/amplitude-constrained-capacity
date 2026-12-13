"""Validated continuation of the CAID {0, ring c, ring a, ring R} of the quadrature (complex) peak-limited AWGN channel
just above R6 (the start of the branch born when a mass appears at the origin of the three-ring input). NEW, FOR
REVIEW: built on quadrature_three_component.py (the phase in p0, the origin argument, bnb, scan_neg, imported) and on
the three-ring mixture of quadrature_three_ring.py, whose logic and tail envelopes are adapted here (Mix4) with the
kernels imported from quadrature_two_ring.py; the imported modules are not modified.

Input: a mass p0 at the origin, a ring of radius c with mass p, a ring of radius a with mass q, the outer ring of
radius R with mass w = 1 - p0 - p - q (uniform phases). The branch is born at R6 (R5 in Paper A), where a mass appears
at the origin of the three-ring input {ring c: p, ring a: q, ring R: w}. The full variable vector is
v = (R, q, a, p, c, p0) and the equations are
    E1 = i(a) - i(R),  E2 = psi(a),  E3 = i(c) - i(R),  E4 = psi(c),  E5 = i(0) - i(R)
(g'(0) = 0 by radial symmetry). The parameter is p0, the unknowns are z = (R, q, a, p, c); at p0 = 0 the system is the
three-ring system at R6 plus G0 = g(0) = 0, whose Jacobian is nonsingular because G0' != 0 at R6 (its root must
contain the certified three-ring input at R6, quadrature_three_ring.txt).

KKT function: with E_x(rho) = e^{-x^2/2} I0(x rho) (E_0 = 1) and S = p0 + p E_c + q E_a + w E_R, Lambda = log S,
    i(r) = r^2/2 - int_0^inf K0(rho; r) Lambda(rho) d rho,   g(r) = i(r) - i(R),   psi(r) = g'(r)/r,
with the kernels of quadrature_two_ring.

One step on a ball of p0 proves, for every p0 in it:
  1. a unique solution in a box (5-D parametric Krawczyk test), an enclosure of its derivative, and the root at the
     right end of the ball inside the box (branch identity; the driver links consecutive boxes);
  2. g < 0 on [0, R] except at 0, c, a and R:
     - near 0 (quadrature_three_component.step): g(0) = 0 (E5), g'(r) = r psi(r), psi(r) <= h_up + max(M, 0) r^2/2
       on [0, d], with h_up >= H = psi(0) on the ball (mean-value form along the branch) and M >= psi'(r)/r on
       [0, d]; either h_up + max(M, 0) d^2/2 < 0, or h_up <= 0 and M < 0;
     - local concavity g'' < 0 around c and around a;
     - near R: g'(R) > 0 and |g_rr| <= M2;
     - in between: branch-and-bound in sigma = r/R with the mean-value form along the branch.
Every R in [R6, R(p_end)] is R(p0) for some p0 in [0, p_end] (continuity of the certified branch).

Tails: on rho >= P = R_hi + u >= r + u, E_c <= E_a <= E_R and E_R >= 1 (checked as in Mix3R), and with
delta = max(0, -lower(p0)) <= 1e-8 (outward rounding of a ball at p0 = 0) and p, q >= 0:
    S >= -delta + w E_R >= (w - delta) E_R,  so  E_R / S <= iw = 1/(w_lo - delta),  p E_c / S <= 1,  q E_a / S <= 1,
    w E_R / S <= cR = 1 + delta iw;
with S_o = 1 - E_R, S_p = E_c - E_R, S_q = E_a - E_R, S_c = p E_c', S_a = q E_a', S_R = w E_R' and the nonzero second
partials S_Ro = S_Rp = S_Rq = -E_R', S_pc = E_c', S_qa = E_a', S_cc = p E_c'', S_aa = q E_a'', S_RR = w E_R''
(|E_x'| <= (R + rho) E_x, |E_x''| <= Q2 E_x, Q2 = R^2 + 1 + 2 R rho + 3 rho^2/2, x <= R):
    |S_o|/S, |S_p|/S, |S_q|/S <= iw;  |S_c|/S, |S_a|/S <= R + rho;  |S_R|/S <= cR (R + rho);
    |S_Ro|/S, |S_Rp|/S, |S_Rq|/S, |S_pc|/S, |S_qa|/S <= iw (R + rho);  |S_cc|/S, |S_aa|/S <= Q2;  |S_RR|/S <= cR Q2;
    |Lambda_x| <= |S_x|/S,  |Lambda_xy| <= |S_xy|/S + (|S_x|/S)(|S_y|/S),  |Lambda| <= R rho + R^2/2 + 1 + log iw.

Run: .venv/bin/python certify/quadrature_four_component_birth.py [--p-end P] [--chunks N] [--workers N]
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from flint import acb, arb, ctx  # noqa: E402
from certio import (read_prerequisite, prerequisite_meta, check_prerequisite, RunLog, CertError, require,  # noqa: E402
                    exit_status, exact_interval, IV, box_contains)
from quadrature_two_point import hull, sym, _u, _tail, M2_bound, StepFail  # noqa: E402
from quadrature_two_ring import Mix2, KERNELS, KERN_R, C_TERMS, pmul, padd, _node, _i1e  # noqa: E402
from quadrature_three_component import bnb, scan_neg, endpoint_record  # noqa: E402
from five_point_continuation import mid, mv, mm, inv, solve_lin, _f_up, _f_down  # noqa: E402
from kkt_arb import is_usable  # noqa: E402

TOL_BALL = 2.0 ** -30
NV, NZ = 6, 5                          # full variables (R, q, a, p, c, p0) and unknowns (R, q, a, p, c)
DFLOOR = 0.1
P_NEG = arb("-1e-8")                   # lowest p0 accepted by Mix4 (outward rounding of a ball at p0 = 0)
W_MAX = 1.25e-5                        # step cap in p0: |I - YJ| grows like 0.047 per 1e-6 of width (diagnosed)
SCAN_WMAX = 0.04                       # first trial width of the concavity scans (as quadrature_three_ring)

# certified three-ring input at R6 (quadrature_three_ring.txt, run 63fcec7c): R, q, a, p, c (p0 = 0)
Z_R6 = ("6.71162153189372253703276400574", "0.2520571796117550549713029", "3.905028570143775682991227",
        "0.0931536829718354007568158", "1.640945414750843369386183")

# keys of the variables in the Lambda tables; "o" is the mass p0 at the origin
PK = ("R", "q", "a", "p", "c", "o")


def _pair(x, y):
    return "L_" + "".join(sorted((x, y), key=PK.index))


class Mix4(Mix2):
    """The input {0: p0, ring c: p, ring a: q, ring R: 1 - p0 - p - q}; R, q, a, p, c, p0 may be balls. The kernels and
    the scalar functions i, di_r, psi, dpsi_r are those of Mix2 (they call _Q of this class); Lambda, its derivatives,
    their tail envelopes and the integrals are redefined here. Domain: 0 <= c < a < R, p, q >= 0, p0 >= -1e-8,
    w - delta > 0 (module docstring), evaluation radii 0 <= r <= R_hi."""

    def __init__(self, R, q, a, p, c, p0, validated=True, tol=None):
        self.R, self.q, self.a, self.p, self.c, self.p0 = (arb(x) for x in (R, q, a, p, c, p0))
        self.w = 1 - self.p0 - self.p - self.q
        plo = arb(self.p0.lower())
        self.delta = arb((-plo).upper()) if plo < 0 else arb(0)
        wlo = arb(self.w.lower())
        if validated:
            if not (self.R.is_finite() and self.R > 0 and self.a.is_finite() and self.a < self.R
                    and self.c.is_finite() and arb(self.c.lower()) >= 0 and self.c < self.a
                    and self.q.is_finite() and arb(self.q.lower()) >= 0
                    and self.p.is_finite() and arb(self.p.lower()) >= 0
                    and self.p0.is_finite() and plo >= P_NEG and self.w.is_finite() and wlo - self.delta > 0):
                raise ValueError(f"Mix4 outside its domain: R {self.R.str(5)}, q {self.q.str(5)}, a {self.a.str(5)}, "
                                 f"p {self.p.str(5)}, c {self.c.str(5)}, p0 {self.p0.str(5)}")
        self.point = all(x.rad().is_zero() for x in (self.R, self.q, self.a, self.p, self.c, self.p0))
        self.tol = tol if tol is not None else (None if self.point else TOL_BALL)
        self.Rc, self.qc, self.ac, self.pc, self.cc, self.oc = (acb(x) for x in
                                                                (self.R, self.q, self.a, self.p, self.c, self.p0))
        self.wc = acb(self.w)
        self.Rhi = arb(self.R.upper())
        self.Rlo = arb(self.R.lower())
        self.u = _u()
        self.P = arb((self.Rhi + self.u).upper())
        dw = wlo - self.delta
        self.iw = 1 / dw if dw > 0 else arb(0, float("inf"))
        self.cR = 1 + self.delta * self.iw
        self.Lb = self.Rhi * self.Rhi / 2 + 1 + (self.iw.log() if self.iw.is_finite() else self.iw)
        if validated:
            # positivity of S on [0, P] when p0 < 0: S >= -delta + w E_R(rho) >= -delta + w_lo e^{-R_hi^2/2}
            if self.delta > 0 and not wlo * (-(self.Rhi * self.Rhi) / 2).exp() > self.delta:
                raise ValueError(f"Mix4: the mixture is not positive for p0 = {self.p0.str(5)}")
            # tail: E_c <= E_a <= E_R and E_R >= 1 for rho >= R_lo + u (E_a/E_c and E_R/E_a increase in rho)
            P0 = acb(arb((self.Rlo + self.u).lower()))
            Ec, Ea, ER = (self._E(x, P0, 0).real for x in (self.cc, self.ac, self.Rc))
            if not (Ec <= Ea and Ea <= ER and ER >= 1):
                raise ValueError("tail conditions E_c <= E_a <= E_R, E_R >= 1 not verified")

    # --- E_x and its derivatives at a node (as Mix3._E) --------------------------------------------
    def _E(self, x, rho, order):
        rho = _node(rho)
        z = x * rho
        sc = (z - x * x / 2).exp()
        if order == 0:
            return sc * z.bessel_i(0, scaled=True)
        i0, i1 = z.bessel_i(0, scaled=True), _i1e(z)
        E, dE = sc * i0, sc * (-x * i0 + rho * i1)
        if order < 2:
            return E, dE, None
        w = z * z / 4
        d2E = sc * ((x * x - 1 + rho * rho) * i0 - 2 * x * rho * i1) - (-(x * x) / 2).exp() * rho * rho * w.hypgeom_0f1(2) / 2
        return E, dE, d2E

    def _pack(self, x, rho, order):
        if order == 0:
            return self._E(x, rho, 0), None, None
        return self._E(x, rho, order)

    def _Sparts(self, rho, oc, oa, oR):
        """S and the partials that the derivatives of order oc, oa, oR of E_c, E_a, E_R give, at the node (only what a
        Lambda-term needs is computed, ORD)."""
        rho = _node(rho)
        Ec, dEc, d2Ec = self._pack(self.cc, rho, oc)
        Ea, dEa, d2Ea = self._pack(self.ac, rho, oa)
        ER, dER, d2ER = self._pack(self.Rc, rho, oR)
        p, q, w = self.pc, self.qc, self.wc
        S = self.oc + p * Ec + q * Ea + w * ER
        S1 = {"o": 1 - ER, "p": Ec - ER, "q": Ea - ER}
        S2 = {}
        if dEc is not None:
            S1["c"] = p * dEc
            S2["L_pc"] = dEc
        if dEa is not None:
            S1["a"] = q * dEa
            S2["L_qa"] = dEa
        if dER is not None:
            S1["R"] = w * dER
            S2["L_Rq"] = S2["L_Rp"] = S2["L_Ro"] = -dER
        if d2Ec is not None:
            S2["L_cc"] = p * d2Ec
        if d2Ea is not None:
            S2["L_aa"] = q * d2Ea
        if d2ER is not None:
            S2["L_RR"] = w * d2ER
        return S, S1, S2

    def Lam(self, rho, analytic):
        rho = _node(rho)
        S = (self.oc + self.pc * self._E(self.cc, rho, 0) + self.qc * self._E(self.ac, rho, 0)
             + self.wc * self._E(self.Rc, rho, 0))
        return S.log(analytic=analytic)

    def lam(self, key, rho):
        """The Lambda-term key at the node: 'd<x>Lam' = S_x / S, 'L_xy' = S_xy / S - S_x S_y / S^2."""
        S, S1, S2 = self._Sparts(rho, *ORD[key])
        if key.startswith("d"):
            return S1[key[1]] / S
        x, y = key[2], key[3]
        val = -S1[x] * S1[y] / (S * S)
        if key in NONZERO2:
            if key not in S2:                    # ORD too low for this term: never silently drop S_xy
                raise RuntimeError(f"Mix4.lam: second partial {key} not computed")
            val = val + S2[key] / S
        return val

    # --- integrals with tails, and their mean-value enclosures on boxes ----------------------------
    def _direct(self, kern, lam, r):
        """-int kern(rho; r) lam(rho) d rho over the given (possibly ball) parameters, with the tail."""
        kf, kenv = KERNELS[kern]
        P = pmul(kenv(self), LAMS4[lam](self))
        kw = {"rel_tol": arb(self.tol)} if self.tol is not None else {"rel_tol": arb(2) ** (-ctx.prec + 20)}
        rc = acb(r)
        kfun = getattr(self, kf)
        if lam == "Lam":
            fn = lambda x, an: kfun(x, rc) * self.Lam(x, an)        # noqa: E731
        else:
            fn = lambda x, an: kfun(x, rc) * self.lam(lam, x)        # noqa: E731
        v = acb.integral(fn, 0, self.P, **kw).real
        if not arb(v.mid()).is_finite():
            v = arb(0, float("inf"))                         # indeterminate: every comparison fails
        return -(v + _tail(P, self.Rhi, self.u))

    def along_direct(self, r, dv):
        """sum_k dv_k d_k i(r) at fixed r (k over PK; dv = derivative of v along the branch), as one direct integral on
        the box with the tails of the terms (as Mix3.along_direct)."""
        r = self._r(r)
        rc = acb(r)
        cs = [acb(d) for d in dv]
        tail = arb(0)
        for k, d in zip(PK, dv):
            P = pmul(KERNELS["K0"][1](self), LAMS4["d" + k + "Lam"](self))
            tail = tail + arb(arb(d).abs_upper()) * _tail(P, self.Rhi, self.u)
        kw = {"rel_tol": arb(self.tol)} if self.tol is not None else {"rel_tol": arb(2) ** (-ctx.prec + 20)}

        def fn(x, an):
            S, S1, _ = self._Sparts(x, 1, 1, 1)
            acc = sum((c * S1[k] for k, c in zip(PK, cs)), acb(0))
            return self.K0(x, rc) * acc / S
        v = acb.integral(fn, 0, self.P, **kw).real
        if not arb(v.mid()).is_finite():
            v = arb(0, float("inf"))
        return -(v + tail)

    def _Q(self, kern, lam, c, r):
        """As Mix3._Q (mean-value form on boxes), with the center a Mix4 and the six variables."""
        r = arb(r)
        c0, c1 = C_TERMS[c]
        if self.point and r.rad().is_zero():
            return c0(r) + self._direct(kern, lam, r)
        ctr = Mix4(*(arb(x.mid()) for x in (self.R, self.q, self.a, self.p, self.c, self.p0)), validated=False)
        rc = arb(r.mid())
        val = c0(rc) + ctr._direct(kern, lam, rc)
        if not r.rad().is_zero():
            val = val + (c1(r) + self._direct(KERN_R[kern], lam, r)) * (r - rc)
        for nm, th in zip(PK, (self.R, self.q, self.a, self.p, self.c, self.p0)):
            if not th.rad().is_zero():
                val = val + self._direct(kern, LAM_D4[lam][nm], r) * (th - arb(th.mid()))
        return val

    # partial derivatives at fixed r (i, di_r, psi, dpsi_r are inherited and call _Q above); k in PK
    def di_(self, k, r):
        return self._Q("K0", "d" + k + "Lam", "0", self._r(r))

    def psi_(self, k, r):
        return self._Q("Kpsi", "d" + k + "Lam", "0", self._r(r))


# --- tail envelopes of the Lambda-terms (polynomials in rho, module docstring) ------------------
def _e1(m):
    R = m.Rhi
    lin = [R, arb(1)]
    return {"o": [m.iw], "p": [m.iw], "q": [m.iw], "c": lin, "a": lin, "R": [m.cR * R, m.cR]}


def _e2(m, key):
    R = m.Rhi
    Q2 = [R * R + 1, 2 * R, arb(3) / 2]
    lin = [m.iw * R, m.iw]
    return {"L_Ro": lin, "L_Rp": lin, "L_Rq": lin, "L_pc": lin, "L_qa": lin, "L_cc": Q2, "L_aa": Q2,
            "L_RR": [m.cR * x for x in Q2]}.get(key)


def _env_L2(key):
    def env(m):
        e1 = _e1(m)
        prod = pmul(e1[key[2]], e1[key[3]])
        s2 = _e2(m, key)
        return prod if s2 is None else padd(s2, prod)
    return env


LAMS4 = {"Lam": lambda m: [m.Lb, m.Rhi]}
for _k in PK:
    LAMS4["d" + _k + "Lam"] = (lambda kk: (lambda m: _e1(m)[kk]))(_k)
LAM_D4 = {"Lam": {k: "d" + k + "Lam" for k in PK}}
for _x in PK:
    LAM_D4["d" + _x + "Lam"] = {}
    for _y in PK:
        _key = _pair(_x, _y)
        LAMS4[_key] = _env_L2(_key)
        LAM_D4["d" + _x + "Lam"][_y] = _key
# orders (c, a, R) of the E-derivatives each Lambda-term needs
NONZERO2 = {"L_Ro": (0, 0, 1), "L_Rp": (0, 0, 1), "L_Rq": (0, 0, 1), "L_pc": (1, 0, 0), "L_qa": (0, 1, 0),
            "L_cc": (2, 0, 0), "L_aa": (0, 2, 0), "L_RR": (0, 0, 2)}
_ORD1 = {"o": (0, 0, 0), "p": (0, 0, 0), "q": (0, 0, 0), "c": (1, 0, 0), "a": (0, 1, 0), "R": (0, 0, 1)}
ORD = {}
for _key in LAMS4:
    if _key.startswith("d"):
        ORD[_key] = _ORD1[_key[1]]
    elif _key.startswith("L_"):
        _o = [_ORD1[_key[2]], _ORD1[_key[3]], NONZERO2.get(_key, (0, 0, 0))]
        ORD[_key] = tuple(max(o[i] for o in _o) for i in range(3))


# --- equations ----------------------------------------------------------------------------------
UNK = ("R", "q", "a", "p", "c")


def full(par, z):
    """The full vector v = (R, q, a, p, c, p0) from the parameter p0 and the unknowns (R, q, a, p, c)."""
    return [arb(x) for x in z] + [arb(par)]


def mixv(v, validated=True, tol=None):
    return Mix4(*v, validated=validated, tol=tol)


def E_vec(m):
    iR = m.i(m.R)
    return [m.i(m.a) - iR, m.psi(m.a), m.i(m.c) - iR, m.psi(m.c), m.i(arb(0)) - iR]


def _col(m, k):
    """Column of the derivative of (E1..E5) with respect to the variable k at fixed evaluation points, plus the motion
    of the evaluation points R, a and c where they depend on the variable."""
    a, R, c, z0 = m.a, m.R, m.c, arb(0)
    dIR = m.di_(k, R)
    c1, c2 = m.di_(k, a) - dIR, m.psi_(k, a)
    c3, c4 = m.di_(k, c) - dIR, m.psi_(k, c)
    c5 = m.di_(k, z0) - dIR
    if k == "R":
        gR = m.di_r(R)
        c1, c3, c5 = c1 - gR, c3 - gR, c5 - gR
    if k == "a":
        c1 = c1 + m.di_r(a)                     # g'(a) = a psi(a) (zero at the solution; kept on boxes)
        c2 = c2 + a * m.dpsi_r(a)               # d psi(a)/dr = a (psi'(a)/a)
    if k == "c":
        c3 = c3 + m.di_r(c)
        c4 = c4 + c * m.dpsi_r(c)
    return [c1, c2, c3, c4, c5]


def J_mat(m):
    cols = [_col(m, k) for k in UNK]
    return [[cols[j][i] for j in range(NZ)] for i in range(NZ)]


def Epar_vec(m):
    return _col(m, "o")


def z_point(par, zguess):
    """Enclosure of the unknowns at an exact p0 (Newton, then 5-D Krawczyk), and their derivative (midpoint)."""
    par = arb(par)
    par_mid = arb(par.mid())
    z = [arb(arb(x).mid()) for x in zguess]
    for _ in range(40):
        m = mixv(full(par_mid, z), validated=False)
        st = mv(inv(mid(J_mat(m))), E_vec(m))
        z = [arb((z[k] - st[k]).mid()) for k in range(NZ)]
        if max(abs(float(s.mid())) for s in st) < 2.0 ** (-ctx.prec + 12):
            break
    r = arb(2) ** (-ctx.prec + 34)
    Zb = [arb(x, r) for x in z]
    m = mixv(full(par, z))
    Y = inv(mid(J_mat(m)))
    YJ = mm(Y, J_mat(mixv(full(par, Zb))))
    corr = mv([[(1 if i == j else 0) - YJ[i][j] for j in range(NZ)] for i in range(NZ)], [Zb[k] - z[k] for k in range(NZ)])
    YE = mv(Y, E_vec(m))
    K = [z[k] - YE[k] + corr[k] for k in range(NZ)]
    for k in range(NZ):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise RuntimeError(f"point Krawczyk failed at p0 = {par}")
    Dp = mv(Y, Epar_vec(m))
    return K, [-float(x.mid()) for x in Dp]


def _admissible(v):
    R_, q_, a_, p_, c_, p0_ = v
    return bool(arb(c_.lower()) > 0 and c_ < a_ and a_ < R_ and q_ > 0 and p_ > 0 and q_ + p_ + p0_ < 1)


def branch_box(lo, hi, zguess, grow=1.5):
    """Parametric Krawczyk on the p0-ball [lo, hi] (as quadrature_three_component.branch_box)."""
    pb = hull(lo, hi)
    pm = arb(pb.mid())
    eps = arb(pb.rad())
    E_ = sym(eps)
    Zm, Dpt = z_point(pm, zguess)
    zc = [arb(x.mid()) for x in Zm]
    tiny = arb(2) ** (-ctx.prec + 34)
    dmax = max(abs(d) for d in Dpt)
    Zb = [arb(zc[k], arb(max(abs(Dpt[k]), DFLOOR * dmax) * grow) * eps + tiny) for k in range(NZ)]
    Ec = E_vec(mixv(full(pm, zc)))
    Epc = Epar_vec(mixv(full(pb, zc), tol=TOL_BALL))
    JB = J_mat(mixv(full(pb, Zb), tol=TOL_BALL))
    try:
        Y = [[arb(x.mid()) for x in row] for row in inv(mid(JB))]
    except ZeroDivisionError:
        raise StepFail("singular midpoint Jacobian on the solution box")
    YJ = mm(Y, JB)
    I_YJ = [[(1 if i == j else 0) - YJ[i][j] for j in range(NZ)] for i in range(NZ)]
    YEc, YEp = mv(Y, Ec), mv(Y, Epc)
    corr = mv(I_YJ, [Zb[k] - zc[k] for k in range(NZ)])
    K = [zc[k] - (YEc[k] + YEp[k] * E_) + corr[k] for k in range(NZ)]
    for k in range(NZ):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise StepFail(f"parametric Krawczyk failed (component {k}: K {K[k].str(6)}, box {Zb[k].str(6)})")
    # the center root Zm (independently certified) lies in Zb, where the root is unique for every parameter of the
    # ball: it is the branch root at pm (as in quadrature_three_component.branch_box)
    if not all(Zb[k].contains(Zm[k]) for k in range(NZ)):
        raise StepFail("center root enclosure not inside the Krawczyk uniqueness box")
    vK = full(pb, K)
    if not _admissible(vK):
        raise StepFail("solution box outside the admissible region")
    mK = mixv(vK, tol=TOL_BALL)
    try:
        D = solve_lin(J_mat(mK), [-e for e in Epar_vec(mK)])
    except ZeroDivisionError:
        raise StepFail("derivative enclosure on the solution box failed")
    dv = list(D) + [arb(1)]
    vm = full(pm, Zm)
    return {"pb": pb, "pm": pm, "eps": eps, "Zm": Zm, "K": K, "D": D, "dv": dv, "vK": vK, "vm": vm, "mK": mK}


# --- one step -------------------------------------------------------------------------------------
def step(lo, hi, zguess, wp=0.02, reach=0.4, d0_guess=None):
    """Certify the four-component KKT conditions for every p0 in [lo, hi]."""
    t0 = time.perf_counter()
    lo, hi = arb(lo), arb(hi)
    bb = None
    for grow in (1.5, 3.0, 5.0):
        try:
            bb = branch_box(lo, hi, zguess, grow)
            break
        except StepFail as e:
            last = e
    if bb is None:
        raise last
    eps, Zm, dv, vK, vm, mK, K = bb["eps"], bb["Zm"], bb["dv"], bb["vK"], bb["vm"], bb["mK"], bb["K"]
    Zhi, _ = z_point(hi, [arb(x.mid()) for x in Zm])
    for k in range(NZ):
        if not K[k].contains(Zhi[k]):
            raise StepFail(f"end-point root not inside the solution box (component {k})")
    E_ = sym(eps)
    Rb, ab, cb = vK[0], vK[2], vK[4]
    Rlo_, Rhi_ = arb(Rb.lower()), arb(Rb.upper())
    (lo_dec, lo_iv), (hi_dec, hi_iv) = endpoint_record(lo), endpoint_record(hi)
    info = {"mode": "p", "lo": float(lo), "hi": float(hi), "lo_exact": lo_dec, "hi_exact": hi_dec,
            "lo_iv": lo_iv, "hi_iv": hi_iv, "R_lo": float(Rlo_), "R_hi": float(Rhi_),
            "K_box": [x.str(30, radius=True) for x in K], "K_iv": [exact_interval(x) for x in K],
            "Zhi_box": [x.str(30, radius=True) for x in Zhi],
            "z_mid": [float(x.mid()) for x in Zm], "D_mid": [float(x.mid()) for x in bb["D"]],
            "claim": "all parameters in the ball"}
    tt = {"branch": time.perf_counter() - t0}
    mM = mixv(vm)
    Rm = vm[0]
    C0 = mM.i(Rm)

    # near R
    dgR = mK.di_r(Rb)
    if not dgR > 0:
        raise StepFail(f"g'(R) not > 0: {dgR.str(5)}")
    M2 = M2_bound(Rb)
    deltaR = arb(dgR.lower()) / M2 * arb("0.9")
    TR = dv[0] * dgR + mK.along_direct(Rb, dv)
    curv = Rhi_ * Rhi_ * M2

    # near 0: h_up >= H = psi(0) on the ball, by the mean-value form along the branch
    t1 = time.perf_counter()
    z0 = arb(0)
    h0 = mM.psi(z0)
    Th = sum((dv[k] * mK.psi_(PK[k], z0) for k in range(NV)), arb(0))
    h_up = arb((h0 + Th * E_).upper())
    info.update(h=float(h0.mid()), h_up=float(h_up))
    d = min(d0_guess or 0.6, 0.5 * float(cb.lower()))
    delta0 = None
    for _ in range(14):
        M = None
        for k in range(4):
            xb = hull(arb(d * k / 4), arb(d * (k + 1) / 4))
            v = arb(mK.dpsi_r(xb).upper())
            if not is_usable(v):
                M = None
                break
            M = v if (M is None or v > M) else M
        if M is None or not is_usable(h_up):
            d *= 0.7
            continue
        dd = arb(d)
        Mp = M if M > 0 else arb(0)
        if (h_up + dd * dd / 2 * Mp < 0) or (not h_up > 0 and M < 0):
            delta0 = dd
            info["M_up"] = float(M)
            break
        d *= 0.7
    if delta0 is None:
        raise StepFail(f"no delta near 0 (h_up = {h_up.str(5)})")
    tt["origin"] = time.perf_counter() - t1

    # around c and a: local concavity, g''(x + U) = psi + r^2 psi'/r
    t1 = time.perf_counter()

    def g2_rel(x):
        def f(U):
            r = x + U
            return mK.psi(r) + r * r * mK.dpsi_r(r)
        return f

    gca = float((ab - cb).lower())
    uRc, n1 = scan_neg(g2_rel(cb), 0.0, min(reach, 0.5 * gca), SCAN_WMAX, wp / 32)
    uLc, n2 = scan_neg(g2_rel(cb), 0.0, -min(reach, 0.5 * float(cb.lower())), SCAN_WMAX, wp / 32)
    if not (uRc > 0 and uLc < 0):
        raise StepFail(f"no local concavity around c (uL {uLc:.4f}, uR {uRc:.4f})")
    uRa, n3 = scan_neg(g2_rel(ab), 0.0, reach, SCAN_WMAX, wp / 32)
    uLa, n4 = scan_neg(g2_rel(ab), 0.0, -min(reach, 0.5 * gca), SCAN_WMAX, wp / 32)
    if not (uRa > 0 and uLa < 0):
        raise StepFail(f"no local concavity around a (uL {uLa:.4f}, uR {uRa:.4f})")
    info["g2_pieces"] = n1 + n2 + n3 + n4
    tt["scans"] = time.perf_counter() - t1

    # branch-and-bound on [delta0, c + uLc], [c + uRc, a + uLa] and [a + uRa, R - deltaR], in sigma = r/R
    t1 = time.perf_counter()
    segs = []
    s1 = arb((delta0 / Rhi_).lower())
    s2 = arb(((cb + arb(uLc)) / Rb).upper())
    if s1 < s2:
        segs.append((s1, s2))
    s3 = arb(((cb + arb(uRc)) / Rb).lower())
    s4 = arb(((ab + arb(uLa)) / Rb).upper())
    if not s3 < s4:
        raise StepFail("the regions around c and a overlap")
    segs.append((s3, s4))
    s5 = arb(((ab + arb(uRa)) / Rb).lower())
    s6 = arb((1 - deltaR / Rhi_).upper())
    if not s5 < s6:
        raise StepFail("regions overlap unexpectedly near R")
    segs.append((s5, s6))
    boxes = bnb(segs, mM, Rm, C0, mK, Rb, E_, dv, TR, curv)
    tt["bnb"] = time.perf_counter() - t1
    info.update(delta0=float(delta0), uLc=uLc, uRc=uRc, uLa=uLa, uRa=uRa, deltaR=float(deltaR), boxes=boxes,
                t_parts={k: round(v, 2) for k, v in tt.items()}, time=time.perf_counter() - t0)
    return info


# --- links ----------------------------------------------------------------------------------------
def identity_checks(steps, Z0):
    """The root at p0 = 0, checked against the three-ring certificate, lies in the box of the first step (which starts
    at p0 = 0); consecutive steps are contiguous (equal dyadic end points) and the root at each shared end point lies in
    both boxes; the root at the end of every step, the last included, lies in its own box (review of d8442ea, F5)."""
    old = ctx.prec
    ctx.prec = 200
    try:
        require(steps[0]["lo_iv"] == exact_interval(arb(0)), "the first step starts at p0 = 0")
        for j, s_ in enumerate(steps):
            require(box_contains(s_["K_iv"], [arb(x) for x in s_["Zhi_box"]]),
                    f"step {j}: end-point root not in its own solution box")
        K0 = [IV(v) for v in steps[0]["K_iv"]]
        require(all(K0[k].contains(Z0[k]) for k in range(NZ)), "the start root lies in the first step box")
        n = 1
        for a_, b_ in zip(steps[:-1], steps[1:]):
            require(a_["hi_iv"] == b_["lo_iv"], f"steps not contiguous at {a_['hi_exact']}")
            Kn = [IV(v) for v in b_["K_iv"]]
            Zh = [arb(x) for x in a_["Zhi_box"]]
            require(all(Kn[k].contains(Zh[k]) for k in range(NZ)),
                    f"branch identity fails at p0 = {a_['hi_exact']} (end-point root not in the next box)")
            n += 1
        return n
    finally:
        ctx.prec = old


# --- driver ----------------------------------------------------------------------------------------
def chunk_worker(task):
    """Continuation over one chunk [lo, hi] (exact doubles) of p0, in a separate process."""
    k, lo, hi, guess, logpath = task
    ctx.prec = 80
    par, end = arb(lo), arb(hi)
    zg = [arb(g) for g in guess]
    w = min(hi - lo, W_MAX)
    steps, fails = [], 0
    d0 = None
    t0 = time.perf_counter()
    jl = open(logpath + ".jsonl", "w")
    with open(logpath, "w") as fh:
        while par < end:
            rem = _f_up(end - par)
            if w > rem or rem - w < 1e-3 * w:   # absorb a rounding scrap at the chunk end into the last step
                w = rem
            ph = par + arb(w)
            if ph > end:
                ph = end
            try:
                info = step(par, ph, zg, d0_guess=d0)
            except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                fh.write(f"fail p [{float(par):.9e}, +{w:.2e}]: {e}\n")
                fh.flush()
                fails += 1
                w /= 2
                if w < 1e-9:
                    jl.close()
                    return {"k": k, "ok": False, "steps": steps, "fails": fails,
                            "msg": f"step size below 1e-9 at {float(par):.9e}"}
                continue
            if steps and not box_contains(info["K_iv"], [arb(v) for v in steps[-1]["Zhi_box"]]):
                jl.close()
                return {"k": k, "ok": False, "steps": steps, "fails": fails,
                        "msg": f"branch identity fails at {steps[-1]['hi_exact']}"}
            info["chunk"], info["index"] = k, len(steps)
            steps.append(info)
            jl.write(json.dumps(info, allow_nan=False) + "\n")
            jl.flush()
            fh.write(f"ok p [{info['lo']:.9e}, {info['hi']:.9e}] R [{info['R_lo']:.6f}, {info['R_hi']:.6f}] "
                     f"h {info['h']:+.5f} boxes {info['boxes']} {info['time']:.1f}s {info['t_parts']}\n")
            fh.flush()
            par = ph
            hw = (info["hi"] - info["lo"]) / 2
            zg = [arb(info["z_mid"][j] + info["D_mid"][j] * hw) for j in range(NZ)]
            d0 = min(1.3 * info["delta0"], 0.6)
            w = min(w * 1.25, W_MAX)
    jl.close()
    ok = bool(par >= end) and par == end
    return {"k": k, "ok": ok, "steps": steps, "fails": fails, "time": time.perf_counter() - t0,
            "msg": "" if ok else "did not reach the end"}


def main(p_end=3e-4, n_chunks=6, workers=6, tag=""):
    import multiprocessing as mp
    name = "quadrature_four_component_birth" + tag
    pre = read_prerequisite("quadrature_three_ring.txt")
    run = RunLog(name, ["quadrature_two_point.py", "quadrature_two_ring.py", "quadrature_three_component.py",
                        "quadrature_four_component_birth.py", "five_point_continuation.py", "kkt_arb.py", "certio.py"],
                 80, extra={"workers": workers, "p_end": p_end, "prerequisite_R6": prerequisite_meta(pre)})
    ok = False
    summary = {}
    try:
        T0 = time.perf_counter()
        ctx.prec = 80
        Zs, Ds = z_point(arb(0), [arb(v) for v in Z_R6])
        run.say(f"p0 = 0: R = {Zs[0].str(20)}, q = {Zs[1].str(15)}, a = {Zs[2].str(15)}, p = {Zs[3].str(15)}, "
                f"c = {Zs[4].str(15)} (the three-ring input at R6); z'(0) = {[f'{d:.4g}' for d in Ds]}")
        keys = ("R6", "q_R6", "a_R6", "p_R6", "c_R6")
        cpre = check_prerequisite(pre, "quadrature_three_ring", keys)
        require(all(Zs[k].contains(cpre[key]) for k, key in enumerate(keys)), "the start at p0 = 0 is the certified R6")
        run.say("  contains the certified R6, q(R6), a(R6), p(R6), c(R6)")
        edges = [p_end * j / n_chunks for j in range(n_chunks + 1)]
        edges[-1] = p_end
        guesses = []
        z = [arb(x.mid()) for x in Zs]
        for e in edges[:-1]:
            Z, _ = z_point(arb(e), z)
            z = [arb(x.mid()) for x in Z]
            guesses.append([float(x) for x in z])
        here = os.path.dirname(os.path.abspath(__file__))
        tasks = [(j, edges[j], edges[j + 1], guesses[j], os.path.join(here, f"{name}_chunk{j:03d}.partial.log"))
                 for j in range(n_chunks)]
        run.say(f"p0 in [0, {p_end!r}] in {n_chunks} chunks on {workers} workers")
        results = {}
        ctxm = mp.get_context("spawn")
        with ctxm.Pool(workers) as pool:
            for res in pool.imap_unordered(chunk_worker, tasks):
                results[res["k"]] = res
                run.add_steps(res["steps"])
                t = tasks[res["k"]]
                run.say(f"  chunk {res['k']:3d} p0 [{t[1]!r}, {t[2]!r}]: {'ok' if res['ok'] else 'FAILED'} "
                        f"{len(res['steps'])} steps, {res.get('fails', 0)} fails, {res.get('time', 0):.0f} s {res['msg']}")
        for k in range(n_chunks):
            require(results[k]["ok"], f"chunk {k} did not complete: {results[k]['msg']}")
        return _finish_run(run, run.steps, Zs, cpre, p_end, T0, summary)
    except CertError as e:
        run.say(f"CERTIFICATION FAILED: {e}")
    except BaseException as e:
        run.abort(e)
        raise
    finally:
        ctx.prec = 80
    return run.finish(ok, summary)


def _finish_run(run, steps, Zs, cpre, p_end, T0, summary):
    """Identity checks over all steps and the final record; the steps must end exactly at p_end."""
    ok = False
    try:
        steps.sort(key=lambda s_: (s_["chunk"], s_["index"]))
        nlink = identity_checks(steps, Zs)
        run.say(f"branch identity: the start at R6 and {nlink - 1} shared end points checked")
        require(steps[-1]["hi_iv"] == exact_interval(arb(p_end)), "the steps reach p_end")
        Rend = arb(steps[-1]["Zhi_box"][0])
        R6 = cpre["R6"]
        delta = arb((Rend - R6).lower())
        require(delta > 0, "R(p_end) > R6")
        run.say(f"\ncertified: the input {{0, ring c, ring a, ring R}} satisfies KKT for every p0 in [0, {p_end!r}], "
                f"hence it is the CAID for every R in [R6, R(p_end)], R(p_end) in "
                f"{Rend.str(20, radius=True)}, R(p_end) - R6 >= {delta.str(6)}; steps {len(steps)}, "
                f"{time.perf_counter() - T0:.0f} s")
        summary.update(p_end=p_end, R_p_end=Rend.str(25, radius=True), delta_lower=_f_down(delta), R6=R6.str(30, radius=True))
        ok = True
    except CertError as e:
        run.say(f"CERTIFICATION FAILED: {e}")
    return run.finish(ok, summary)


def _args(argv=None):
    """Command line (review of d8442ea, F7): --help prints the usage, unknown options are rejected, and the values are
    checked before any file is written."""
    ap = argparse.ArgumentParser(description="Certified continuation of the four-component quadrature branch above R6.")
    ap.add_argument("--p-end", type=float, default=3e-4, help="end of the range of p0 (default 3e-4)")
    ap.add_argument("--chunks", type=int, default=6, help="number of chunks (default 6)")
    ap.add_argument("--workers", type=int, default=6, help="number of worker processes (default 6)")
    a = ap.parse_args(argv)
    if not (math.isfinite(a.p_end) and a.p_end > 0):
        ap.error("--p-end must be finite and positive")
    if a.chunks < 1 or a.workers < 1:
        ap.error("--chunks and --workers must be positive")
    return a


if __name__ == "__main__":
    _a = _args()
    exit_status(main(p_end=_a.p_end, n_chunks=_a.chunks, workers=_a.workers))
