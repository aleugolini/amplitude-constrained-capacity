"""Validated continuation of the CAID {0, ring a, ring R} of the quadrature (complex) peak-limited AWGN channel on
(R4, R5] (P2, third range). DRAFT FOR REVIEW: not run; built on quadrature_two_ring.py (kernels, integrals and
step logic reused; quadrature_two_ring.py is not modified) and on the phase structure of
seven_point_continuation.py.

Input: a mass p0 at the origin, a ring of radius a with mass q, the outer ring of radius R with mass
w = 1 - p0 - q (uniform phases). The branch is born at R4, where a mass appears at the origin of the two-ring
input {ring a, ring R}. The full variable vector is v = (R, q, a, p0) and the equations are
    E1 = i(a) - i(R) = 0,      E2 = psi(a) = g'(a)/a = 0,      E3 = i(0) - i(R) = 0
(g'(0) = 0 by radial symmetry). Mode "p": parameter p0, unknowns (R, q, a); at p0 = 0 the system is the two-ring
system at R4 plus G0 = g(0) = 0, whose Jacobian is nonsingular because G0' != 0 at R4 (the start link below).
Mode "R": parameter R, unknowns (q, a, p0), from R(p_switch) on. Near R4 the branch moves fast in R
(R'(p0) ~ 11, quadrature_three_explore.py), so p0 is the better parameter there (as in the seven-point driver).

KKT function: with E_c(rho) = e^{-c^2/2} I0(c rho) (E_0 = 1) and
Lambda(rho) = log S(rho), S = p0 + q E_a + w E_R, for an evaluation radius r,
    i(r) = r^2/2 - int_0^inf K0(rho; r) Lambda(rho) d rho,   g(r) = i(r) - i(R),   psi(r) = g'(r)/r,
with the kernels of quadrature_two_ring (in rho; they do not depend on the input). Only Lambda and its tail
envelopes change (class Mix3 below); the mass at the origin adds no Bessel function (E_0 = 1).

One step on a ball of the parameter proves, for every parameter in it:
  1. a unique solution in a box (3-D parametric Krawczyk test), an enclosure of its derivative, and the root at
     the right end of the ball inside the box (branch identity; consecutive boxes are linked by the driver);
  2. g < 0 on [0, R] except at 0, a and R:
     - near 0: g(0) = 0 (E3) and g'(r) = r psi(r), so psi < 0 on (0, d] gives g < 0 there. With h_up an upper
       bound of H = psi(0) = g''(0) on the ball (mean-value form along the branch) and M an upper bound of
       psi'(r)/r on [0, d] (box of the step), psi(r) = H + int_0^r s (psi'(s)/s) ds <= h_up + max(M, 0) r^2/2,
       so either h_up + max(M, 0) d^2/2 < 0, or h_up <= 0 and M < 0. M is positive on the first part of the
       range (g''''(0) = 3 psi'(r)/r at r = 0 is up to +0.14) and negative near R5, where H -> 0;
     - local concavity g'' = psi + r^2 psi'/r < 0 on an interval around a (adjacent pieces of adaptive width,
       scan_neg);
     - near R: g'(R) > 0 and |g_rr| <= M2 = max(1, R^2 - 1) (quadrature_two_point.M2_bound);
     - in between: branch-and-bound in sigma = r/R with the mean-value form along the branch.
Every R in [R4, R5] is R(p0) for some p0 in [0, p_switch] or a parameter of the R-steps (continuity of the
certified branch, checked at every shared end point, at the start and at the switch).

R5 (the mass at the origin opens into a ring) is the root of H(R) = psi(0) along the branch, enclosed by a
Krawczyk test in R, with H < 0 before and > 0 after; the conditional steps (claim: only up to R5) start at or
above the left end of the Krawczyk ball, where H <= 0 follows from the uniqueness of the root in the ball. At R5,
psi'(r)/r < 0 at r = 0 (g''''(0) < 0, checked): the radial splitting lemma gives a new ring just above R5.

Floating-point exploration (quadrature_three_explore.py, docs/notes/R5_exploration.md): R5 ~ 5.6050938,
H'(R5) ~ 0.080, g''''(0) ~ -0.039 at R5, H in [-0.0216, -0.0004] on the grid before R5, the largest g off the
support near the origin.

Tails: on rho >= P = R_hi + u >= r + u, with E_a <= E_R and E_R >= 1 there (checked in Mix3, as in Mix2), and
p0 >= -delta (delta = max(0, -lower(p0)) <= 1e-8: outward rounding of a ball at p0 = 0), q >= 0:
    S >= q E_a + (w - delta) E_R,   so   E_R / S <= iw = 1/(w_lo - delta),   q E_a / S <= 1,
    w E_R / S <= cR = 1 + delta iw,   S <= (1 + delta) E_R,
and |E_c'| <= (c + rho) E_c, |E_c''| <= (c^2 + 1 + 2 c rho + 3 rho^2/2) E_c (I1 <= I0, I1(z)/z <= I0/2). Hence,
with S_p = 1 - E_R, S_q = E_a - E_R, S_a = q E_a', S_R = w E_R' and the nonzero second partials S_pR = S_qR = -E_R',
S_qa = E_a', S_aa = q E_a'', S_RR = w E_R'':
    |S_p|/S, |S_q|/S <= iw;  |S_a|/S <= R + rho;  |S_R|/S <= cR (R + rho);
    |S_pR|/S, |S_qR|/S, |S_qa|/S <= iw (R + rho);  |S_aa|/S <= Q2;  |S_RR|/S <= cR Q2,  Q2 = R^2 + 1 + 2 R rho + 3 rho^2/2;
    |Lambda_x| <= |S_x|/S,  |Lambda_xy| <= |S_xy|/S + (|S_x|/S)(|S_y|/S),  |Lambda| <= R rho + R^2/2 + 1 + log iw.

Run (after review): .venv/bin/python certify/quadrature_three_component.py [--quick] [--workers N] [--chunks N]
                    [--pswitch P] [--plan]   (--plan: print the chunk layout and stop; --help)
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from flint import acb, arb, ctx  # noqa: E402
from certio import (read_prerequisite, prerequisite_meta, check_prerequisite, RunLog, CertError, require,  # noqa: E402
                    exact_interval, IV, box_contains, interval_contains, _dyadic)
from quadrature_two_point import hull, sym, _u, _tail, M2_bound, StepFail  # noqa: E402
from quadrature_two_ring import Mix2, KERNELS, KERN_R, C_TERMS, pmul, padd, _node, _i1e  # noqa: E402
from five_point_continuation import mid, mv, mm, inv, solve_lin, _f_down, _f_up  # noqa: E402
from kkt_arb import is_usable  # noqa: E402
from normal_form_enclosures_quadrature import read_q_R4  # noqa: E402

TOL_BALL = 2.0 ** -30
NV, NZ = 4, 3                          # full variables (R, q, a, p0) and unknowns
DFLOOR = 0.1
P_NEG = arb("-1e-8")                   # lowest p0 accepted by Mix3 (outward rounding of a ball at p0 = 0)

# floating-point R4 (quadrature_two_ring.txt, rounded): R, q, a; the certified values are read and checked
Z_R4 = ("4.71665388913034723806955573", "0.2084936066576446823000340", "1.86939870320996449500411889494")
# floating-point R5 (quadrature_three_explore_results.txt): R, then q, a, p0
R5_GUESS = "5.6050938470"
Z5_GUESS = ("0.240457", "2.771844", "0.034373")
R5_RADII = (1e-4, 5e-5, 2e-4, 2e-5, 5e-4, 1e-3)

# step-width model, from the width survey of 64438cb (runs/diagnostics_20261129): p0 steps of 1e-4 pass (3e-4 fail);
# R steps of 1e-3 pass on [4.85, 5.6], 3e-3 on [5.0, 5.5] only (fail at 4.85 and 5.6), 1e-2 nowhere. Used only to
# size the chunks and the first trial of a chunk (the width then adapts), it plays no part in the proof
W_P = 1e-4
W_R = ((4.72, 1e-3), (4.95, 1e-3), (5.05, 2e-3), (5.5, 2e-3), (5.6, 1e-3))
P_SWITCH_MAX = 0.03


# --- the mixture {0: p0, ring a: q, ring R: w} --------------------------------------------------
# keys of the parameters in the Lambda tables
PK = ("R", "q", "a", "p")


def _pair(x, y):
    return "L_" + "".join(sorted((x, y), key=PK.index))


class Mix3(Mix2):
    """The input {0: p0, ring a: q, ring R: 1 - p0 - q}; R, q, a, p0 may be balls. The kernels (K0, K0_r, Kpsi,
    Kdpsi and their r-derivatives), the evaluation-radius check _r and the scalar functions i, di_r, psi, dpsi_r
    are those of Mix2 (they do not depend on the input or call _Q of this class); Lambda, its derivatives, their
    tail envelopes and the integrals are redefined here. Domain: 0 < a < R, q >= 0, p0 >= -1e-8, w - delta > 0
    (see the module docstring), evaluation radii 0 <= r <= R_hi."""

    def __init__(self, R, q, a, p0, validated=True, tol=None):
        self.R, self.q, self.a, self.p0 = arb(R), arb(q), arb(a), arb(p0)
        self.w = 1 - self.p0 - self.q
        plo = arb(self.p0.lower())
        self.delta = arb((-plo).upper()) if plo < 0 else arb(0)
        wlo = arb(self.w.lower())
        if validated:
            if not (self.R.is_finite() and self.R > 0 and self.a.is_finite() and self.a > 0 and self.a < self.R
                    and self.q.is_finite() and arb(self.q.lower()) >= 0 and self.p0.is_finite() and plo >= P_NEG
                    and self.w.is_finite() and wlo - self.delta > 0):
                raise ValueError(f"Mix3 outside its domain: R {self.R.str(5)}, q {self.q.str(5)}, a {self.a.str(5)}, "
                                 f"p0 {self.p0.str(5)}")
        point = all(x.rad().is_zero() for x in (self.R, self.q, self.a, self.p0))
        self.point = point
        self.tol = tol if tol is not None else (None if point else TOL_BALL)
        self.Rc, self.qc, self.ac, self.pc = acb(self.R), acb(self.q), acb(self.a), acb(self.p0)
        self.wc = acb(self.w)
        self.Rhi = arb(self.R.upper())
        self.Rlo = arb(self.R.lower())
        self.u = _u()
        self.P = arb((self.Rhi + self.u).upper())
        # tail factors (module docstring); with validated=False (Newton iterates only) they are not used for claims
        dw = wlo - self.delta
        self.iw = 1 / dw if dw > 0 else arb(0, float("inf"))
        self.cR = 1 + self.delta * self.iw
        self.Lb = self.Rhi * self.Rhi / 2 + 1 + (self.iw.log() if self.iw.is_finite() else self.iw)
        if validated:
            # positivity of S on [0, P] when p0 < 0: S >= -delta + w E_R(rho) >= -delta + w_lo e^{-R_hi^2/2}
            # (q E_a >= 0, E_R increasing in rho from E_R(0) = e^{-R^2/2})
            if self.delta > 0 and not wlo * (-(self.Rhi * self.Rhi) / 2).exp() > self.delta:
                raise ValueError(f"Mix3: the mixture is not positive for p0 = {self.p0.str(5)}")
            # tail: E_a <= E_R and E_R >= 1 for rho >= R_lo + u (E_R/E_a and E_R increase in rho since a < R)
            P0 = acb(arb((self.Rlo + self.u).lower()))
            Ea, ER = self.Ea(P0).real, self.ER(P0).real
            if not (Ea <= ER and ER >= 1):
                raise ValueError("tail conditions E_a <= E_R, E_R >= 1 not verified")

    # --- S and its partial derivatives at a node --------------------------------------------------
    def _E(self, c, rho, order):
        """E_c (order 0), with E_c' (d/dc, order 1) and E_c'' (order 2) at the node (scaled Bessel functions; E_c''
        as in Mix2._parts)."""
        z = c * rho
        sc = (z - c * c / 2).exp()
        if order == 0:
            return sc * z.bessel_i(0, scaled=True)
        i0, i1 = z.bessel_i(0, scaled=True), _i1e(z)
        E, dE = sc * i0, sc * (-c * i0 + rho * i1)
        if order < 2:
            return E, dE, None
        w = z * z / 4
        d2E = sc * ((c * c - 1 + rho * rho) * i0 - 2 * c * rho * i1) - (-(c * c) / 2).exp() * rho * rho * w.hypgeom_0f1(2) / 2
        return E, dE, d2E

    def _Sparts(self, rho, oa, oR):
        """S and the partials that the c-derivatives of order oa (ring a) and oR (ring R) of E_c give, at the node:
        S1 has q and p always, a if oa >= 1, R if oR >= 1; S2 has the nonzero second partials whose E-derivatives
        are available. Only the packets that a Lambda-term needs are computed (ORD; review of 4fc3a7e, 8)."""
        rho = _node(rho)
        Ea, dEa, d2Ea = self._Epack(self.ac, rho, oa)
        ER, dER, d2ER = self._Epack(self.Rc, rho, oR)
        q, w = self.qc, self.wc
        S = self.pc + q * Ea + w * ER
        S1 = {"q": Ea - ER, "p": 1 - ER}
        S2 = {}
        if dEa is not None:
            S1["a"] = q * dEa
            S2["L_qa"] = dEa
        if dER is not None:
            S1["R"] = w * dER
            S2["L_Rp"] = S2["L_Rq"] = -dER
        if d2Ea is not None:
            S2["L_aa"] = q * d2Ea
        if d2ER is not None:
            S2["L_RR"] = w * d2ER
        return S, S1, S2

    def _Epack(self, c, rho, order):
        if order == 0:
            return self._E(c, rho, 0), None, None
        return self._E(c, rho, order)

    def Lam(self, rho, analytic):
        rho = _node(rho)
        Ea, ER = self._E(self.ac, rho, 0), self._E(self.Rc, rho, 0)
        return (self.pc + self.qc * Ea + self.wc * ER).log(analytic=analytic)

    def lam(self, key, rho):
        """The Lambda-term key at the node: 'd<x>Lam' = S_x / S, 'L_xy' = S_xy / S - S_x S_y / S^2."""
        S, S1, S2 = self._Sparts(rho, *ORD[key])
        if key.startswith("d"):
            return S1[key[1]] / S
        x, y = key[2], key[3]
        val = -S1[x] * S1[y] / (S * S)
        if key in NONZERO2:
            if key not in S2:                    # ORD too low for this term: never silently drop S_xy
                raise RuntimeError(f"Mix3.lam: second partial {key} not computed")
            val = val + S2[key] / S
        return val

    # --- integrals with tails, and their mean-value enclosures on boxes ----------------------------
    def _direct(self, kern, lam, r):
        """-int kern(rho; r) lam(rho) d rho over the given (possibly ball) parameters, with the tail."""
        kf, kenv = KERNELS[kern]
        P = pmul(kenv(self), LAMS3[lam](self))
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
        """sum_k dv_k d_k i(r) at fixed r (k over R, q, a, p0; dv = derivative of v along the branch), as one direct
        integral on the box with the tails of the terms (as Mix2.along_direct: used where the result is multiplied
        by the step radius)."""
        r = self._r(r)
        rc = acb(r)
        cs = [acb(d) for d in dv]
        tail = arb(0)
        for k, d in zip(PK, dv):
            P = pmul(KERNELS["K0"][1](self), LAMS3["d" + k + "Lam"](self))
            tail = tail + arb(arb(d).abs_upper()) * _tail(P, self.Rhi, self.u)
        kw = {"rel_tol": arb(self.tol)} if self.tol is not None else {"rel_tol": arb(2) ** (-ctx.prec + 20)}

        def fn(x, an):
            S, S1, _ = self._Sparts(x, 1, 1)
            acc = cs[0] * S1["R"] + cs[1] * S1["q"] + cs[2] * S1["a"] + cs[3] * S1["p"]
            return self.K0(x, rc) * acc / S
        v = acb.integral(fn, 0, self.P, **kw).real
        if not arb(v.mid()).is_finite():
            v = arb(0, float("inf"))
        return -(v + tail)

    def _Q(self, kern, lam, c, r):
        """As Mix2._Q (mean-value form on boxes), with the center a Mix3 and the four parameters."""
        r = arb(r)
        c0, c1 = C_TERMS[c]
        if self.point and r.rad().is_zero():
            return c0(r) + self._direct(kern, lam, r)
        ctr = Mix3(arb(self.R.mid()), arb(self.q.mid()), arb(self.a.mid()), arb(self.p0.mid()), validated=False)
        rc = arb(r.mid())
        val = c0(rc) + ctr._direct(kern, lam, rc)
        if not r.rad().is_zero():
            val = val + (c1(r) + self._direct(KERN_R[kern], lam, r)) * (r - rc)
        for nm, th in zip(PK, (self.R, self.q, self.a, self.p0)):
            if not th.rad().is_zero():
                val = val + self._direct(kern, LAM_D3[lam][nm], r) * (th - arb(th.mid()))
        return val

    # partial derivatives at fixed r (i, di_r, psi, dpsi_r are inherited and call _Q above)
    def di_(self, k, r):
        return self._Q("K0", "d" + k + "Lam", "0", self._r(r))

    def psi_(self, k, r):
        return self._Q("Kpsi", "d" + k + "Lam", "0", self._r(r))


# --- tail envelopes of the Lambda-terms (polynomials in rho, module docstring) ------------------
def _e1(m):
    R = m.Rhi
    return {"p": [m.iw], "q": [m.iw], "a": [R, arb(1)], "R": [m.cR * R, m.cR]}


def _e2(m, key):
    R = m.Rhi
    Q2 = [R * R + 1, 2 * R, arb(3) / 2]
    lin = [m.iw * R, m.iw]
    return {"L_Rp": lin, "L_Rq": lin, "L_qa": lin, "L_aa": Q2, "L_RR": [m.cR * x for x in Q2]}.get(key)


def _env_L2(key):
    def env(m):
        e1 = _e1(m)
        prod = pmul(e1[key[2]], e1[key[3]])
        s2 = _e2(m, key)
        return prod if s2 is None else padd(s2, prod)
    return env


LAMS3 = {"Lam": lambda m: [m.Lb, m.Rhi]}
for _k in PK:
    LAMS3["d" + _k + "Lam"] = (lambda kk: (lambda m: _e1(m)[kk]))(_k)
LAM_D3 = {"Lam": {k: "d" + k + "Lam" for k in PK}}
for _x in PK:
    LAM_D3["d" + _x + "Lam"] = {}
    for _y in PK:
        _key = _pair(_x, _y)
        LAMS3[_key] = _env_L2(_key)
        LAM_D3["d" + _x + "Lam"][_y] = _key
# orders (ring a, ring R) of the E-derivatives each Lambda-term needs: S_a needs E_a', S_R needs E_R'; the nonzero
# second partials S_Rp, S_Rq need E_R', S_qa needs E_a', S_aa needs E_a'', S_RR needs E_R''
NONZERO2 = {"L_Rp": (0, 1), "L_Rq": (0, 1), "L_qa": (1, 0), "L_aa": (2, 0), "L_RR": (0, 2)}
_ORD1 = {"p": (0, 0), "q": (0, 0), "a": (1, 0), "R": (0, 1)}
ORD = {}
for _key in LAMS3:
    if _key.startswith("d"):
        ORD[_key] = _ORD1[_key[1]]
    elif _key.startswith("L_"):
        _o = [_ORD1[_key[2]], _ORD1[_key[3]], NONZERO2.get(_key, (0, 0))]
        ORD[_key] = (max(o[0] for o in _o), max(o[1] for o in _o))


# --- equations ----------------------------------------------------------------------------------
PAR = {"p": 3, "R": 0}
UNK = {"p": [0, 1, 2], "R": [1, 2, 3]}


def full(mode, par, z):
    v = [None] * NV
    v[PAR[mode]] = arb(par)
    for k, j in enumerate(UNK[mode]):
        v[j] = arb(z[k])
    return v


def mixv(v, validated=True, tol=None):
    return Mix3(v[0], v[1], v[2], v[3], validated=validated, tol=tol)


def E_vec(m):
    iR = m.i(m.R)
    return [m.i(m.a) - iR, m.psi(m.a), m.i(arb(0)) - iR]


def _col(m, k):
    """Column k (0: R, 1: q, 2: a, 3: p0) of the derivative of (E1, E2, E3) at fixed evaluation points, plus the
    motion of the evaluation points R and a where they depend on the variable."""
    a, R, z0 = m.a, m.R, arb(0)
    key = PK[k]
    dIR = m.di_(key, R)
    c1 = m.di_(key, a) - dIR
    c2 = m.psi_(key, a)
    c3 = m.di_(key, z0) - dIR
    if k == 0:
        gR = m.di_r(R)
        c1, c3 = c1 - gR, c3 - gR
    if k == 2:
        c1 = c1 + m.di_r(a)                     # g'(a) = a psi(a) (zero at the solution; kept on boxes)
        c2 = c2 + a * m.dpsi_r(a)               # d psi(a)/dr = a (psi'(a)/a)
    return [c1, c2, c3]


def J_mat(m, mode):
    cols = [_col(m, k) for k in UNK[mode]]
    return [[cols[j][i] for j in range(NZ)] for i in range(NZ)]


def Epar_vec(m, mode):
    return _col(m, PAR[mode])


def z_point(par, zguess, mode):
    """Enclosure of the unknowns at an exact parameter value (Newton, then 3-D Krawczyk), and their derivative
    with respect to the parameter (midpoint)."""
    par = arb(par)                         # retained for the rigorous Krawczyk test below
    par_mid = arb(par.mid())
    z = [arb(arb(x).mid()) for x in zguess]
    for _ in range(40):
        m = mixv(full(mode, par_mid, z), validated=False)
        st = mv(inv(mid(J_mat(m, mode))), E_vec(m))
        z = [arb((z[k] - st[k]).mid()) for k in range(NZ)]
        if max(abs(float(s.mid())) for s in st) < 2.0 ** (-ctx.prec + 12):
            break
    r = arb(2) ** (-ctx.prec + 34)
    Zb = [arb(x, r) for x in z]
    m = mixv(full(mode, par, z))
    Y = inv(mid(J_mat(m, mode)))
    YJ = mm(Y, J_mat(mixv(full(mode, par, Zb)), mode))
    corr = mv([[(1 if i == j else 0) - YJ[i][j] for j in range(NZ)] for i in range(NZ)], [Zb[k] - z[k] for k in range(NZ)])
    YE = mv(Y, E_vec(m))
    K = [z[k] - YE[k] + corr[k] for k in range(NZ)]
    for k in range(NZ):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise RuntimeError(f"point Krawczyk failed at {mode} = {par}")
    Dp = mv(Y, Epar_vec(m, mode))
    return K, [-float(x.mid()) for x in Dp]


def _admissible(v, mode):
    R_, q_, a_, p0_ = v
    ok = a_ > 0 and a_ < R_ and q_ > 0 and q_ + p0_ < 1
    if mode == "R":
        ok = ok and p0_ > 0
    return bool(ok)


def branch_box(lo, hi, zguess, mode, grow=1.5):
    """Parametric Krawczyk on the parameter ball [lo, hi]: solution box K of the unknowns, enclosure D of their
    derivative with respect to the parameter, and the full vectors on the ball."""
    pb = hull(lo, hi)
    pm = arb(pb.mid())
    eps = arb(pb.rad())
    E_ = sym(eps)
    Zm, Dpt = z_point(pm, zguess, mode)
    zc = [arb(x.mid()) for x in Zm]
    tiny = arb(2) ** (-ctx.prec + 34)
    dmax = max(abs(d) for d in Dpt)
    Zb = [arb(zc[k], arb(max(abs(Dpt[k]), DFLOOR * dmax) * grow) * eps + tiny) for k in range(NZ)]
    Ec = E_vec(mixv(full(mode, pm, zc)))
    Epc = Epar_vec(mixv(full(mode, pb, zc), tol=TOL_BALL), mode)
    vB = full(mode, pb, Zb)
    JB = J_mat(mixv(vB, tol=TOL_BALL), mode)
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
    # the center values (vm: the B&B, the origin bound and the R5 test evaluate there) belong to the branch: the
    # independently certified root enclosure Zm at pm lies in Zb, where the root is unique for every parameter of
    # the ball, so it is the branch root at pm and lies in K (Zm itself need not be inside K; overlap is not enough)
    if not all(Zb[k].contains(Zm[k]) for k in range(NZ)):
        raise StepFail("center root enclosure not inside the Krawczyk uniqueness box")
    vK = full(mode, pb, K)
    if not _admissible(vK, mode):
        raise StepFail("solution box outside the admissible region")
    mK = mixv(vK, tol=TOL_BALL)
    try:
        D = solve_lin(J_mat(mK, mode), [-e for e in Epar_vec(mK, mode)])
    except ZeroDivisionError:
        raise StepFail("derivative enclosure on the solution box failed")
    dv = [None] * NV
    dv[PAR[mode]] = arb(1)
    for k, j in enumerate(UNK[mode]):
        dv[j] = D[k]
    vm = full(mode, pm, Zm)
    return {"pb": pb, "pm": pm, "eps": eps, "Zm": Zm, "K": K, "D": D, "dv": dv, "vK": vK, "vm": vm, "mK": mK}


def endpoint_record(x):
    """As seven_point_continuation.endpoint_record: the exact dyadic interval of an end point (authoritative) and a
    decimal ball computed from it."""
    iv = exact_interval(x)
    old = ctx.prec
    ctx.prec = 400
    try:
        dec = _dyadic(iv[0]).union(_dyadic(iv[1])).str(30)
    finally:
        ctx.prec = old
    return dec, iv


# --- one step -------------------------------------------------------------------------------------
def bnb(segs, mM, Rm, C0, mK, Rb, E_, dv, TR, curv, max_boxes=8000):
    """g < 0 on sigma-segments, with the mean-value form along the branch: G(sigma) = g(sigma R) at the center
    plus T(sigma) (parameter - center), T = sigma R' g'(sigma R) + along(sigma R) - TR, with TR = R' g'(R) + along(R)
    the derivative of i(R) along the branch; U adds the sigma-derivative R g'(sigma R) times the half width and the
    curvature bound R^2 M2 (or R^2 max(g'', 0) on the segment, as in the seven-point driver)."""
    stack = list(segs)
    boxes = 0
    Rhi = arb(Rb.upper())
    while stack:
        lo, hi = stack.pop()
        sm = arb(((lo + hi) / 2).mid())
        rho = arb(max(((hi - lo) / 2).upper(), (sm - lo).upper(), (hi - sm).upper()))
        Gm = mM.i(sm * Rm) - C0
        xb = sm * Rb
        dgx = mK.di_r(xb)
        Ts = sm * dv[0] * dgx + mK.along_direct(xb, dv) - TR
        G = Gm + Ts * E_
        U = G + abs(Rb * dgx) * rho + curv * rho * rho / 2
        boxes += 1
        if U < 0:
            continue
        if G < 0:
            r = hull(lo, hi) * Rb
            h2 = arb((mK.psi(r) + r * r * mK.dpsi_r(r)).upper())
            if h2 < 0:
                h2 = arb(0)
            U = G + abs(Rb * dgx) * rho + Rhi ** 2 * h2 * rho * rho / 2
            if U < 0:
                continue
        if boxes > max_boxes or not (G < 0):
            raise StepFail(f"B&B failed at sigma in [{float(lo):.4f}, {float(hi):.4f}], G = {G.str(5)}, boxes {boxes}")
        stack += [(lo, arb(sm)), (arb(sm), hi)]
    return boxes


def scan_neg(fn, x0, x1, wmax, wmin, cap=400):
    """Extend from x0 towards x1 (either direction) in adjacent pieces while fn(piece) < 0 is proved, with an
    adaptive piece width: it starts at wmax, halves after a failing piece (down to wmin, then the scan stops) and
    doubles (up to wmax) after a passing piece whose radius is below a fifth of its |midpoint|. The relative-radius
    test is a growth heuristic; second-order wrapping can dominate on these intervals, but every enlarged piece is
    checked independently and no margin is assumed from the previous piece. Returns the farthest point x reached
    (x0 if no piece passes) and the number of evaluations, failed trials included. Soundness: [x0, x] is the
    union of adjacent pieces with float end points, each with fn(piece) < 0 proved; the width rule only decides
    which pieces are tried. Replaces scan_pieces (fixed width wp/2) for the concavity check around a: near R5 the
    fixed 0.01 pieces wrap g'' to +-0.05 against a margin of 0.04 (R = 5.55: no piece passed)."""
    x = x0
    direction = 1 if x1 > x0 else -1
    w = wmax
    n = 0
    while n < cap:
        nx = x + direction * w
        if (direction > 0 and nx > x1) or (direction < 0 and nx < x1):
            nx = x1
        if nx == x:
            break
        v = fn(hull(arb(min(x, nx)), arb(max(x, nx))))
        n += 1
        if v < 0:
            x = nx
            if is_usable(v) and float(v.rad()) < 0.2 * abs(float(v.mid())):
                w = min(2 * w, wmax)
        elif w / 2 >= wmin:
            w /= 2
        else:
            break
    return x, n


def step(lo, hi, zguess, mode, h_root=None, wp=0.02, reach=0.4, d0_guess=None):
    """Certify the three-component KKT conditions on the parameter ball [lo, hi] (p0 if mode == "p", else R).
    Unconditional (h_root=None): for every parameter in the ball. Conditional (h_root = upper bound of the root of
    H = psi(0) in R, unique in a Krawczyk ball containing [lo, hi] with H < 0 to its left): the origin argument
    uses H <= 0, which holds only up to the root; info["claim"] records it."""
    t0 = time.perf_counter()
    lo, hi = arb(lo), arb(hi)
    if h_root is not None and not (arb(lo.lower()) <= arb(arb(h_root).upper())):
        raise StepFail("conditional step entirely above the enclosure of the root of H: nothing to certify")
    bb = None
    for grow in (1.5, 3.0):
        try:
            bb = branch_box(lo, hi, zguess, mode, grow)
            break
        except StepFail as e:
            last = e
    if bb is None:
        raise last
    eps, Zm, dv, vK, vm, mK, K = bb["eps"], bb["Zm"], bb["dv"], bb["vK"], bb["vm"], bb["mK"], bb["K"]
    Zhi, _ = z_point(hi, [arb(x.mid()) for x in Zm], mode)
    for k in range(NZ):
        if not K[k].contains(Zhi[k]):
            raise StepFail(f"end-point root not inside the solution box (component {k})")
    E_ = sym(eps)
    Rb, ab = vK[0], vK[2]
    Rlo_, Rhi_ = arb(Rb.lower()), arb(Rb.upper())
    (lo_dec, lo_iv), (hi_dec, hi_iv) = endpoint_record(lo), endpoint_record(hi)
    info = {"mode": mode, "lo": float(lo), "hi": float(hi), "lo_exact": lo_dec, "hi_exact": hi_dec,
            "lo_iv": lo_iv, "hi_iv": hi_iv, "R_lo": float(Rlo_), "R_hi": float(Rhi_),
            "K_box": [x.str(30, radius=True) for x in K], "K_iv": [exact_interval(x) for x in K],
            "Zhi_box": [x.str(30, radius=True) for x in Zhi],
            "p0_lo": float(vK[3].lower()), "p0_hi": float(vK[3].upper()),
            "z_mid": [float(x.mid()) for x in Zm], "D_mid": [float(x.mid()) for x in bb["D"]],
            "claim": "all parameters in the ball" if h_root is None else "only up to the root of H"}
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
    z0 = arb(0)
    h0 = mM.psi(z0)
    Th = sum((dv[k] * mK.psi_(PK[k], z0) for k in range(NV)), arb(0))
    h_up = arb((h0 + Th * E_).upper())
    info.update(h=float(h0.mid()), h_up=float(h_up))
    if h_root is not None and h_up > 0:
        h_up = arb(0)                           # valid up to the root of H only (see docstring)
    d = min(d0_guess or 0.6, 0.5 * float(ab.lower()))
    delta0 = None
    for _ in range(14):
        npc = 4
        M = None
        for k in range(npc):
            xb = hull(arb(d * k / npc), arb(d * (k + 1) / npc))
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
        ok = (h_up + dd * dd / 2 * Mp < 0) or (not h_up > 0 and M < 0)
        if ok:
            delta0 = dd
            info["M_up"] = float(M)
            break
        d *= 0.7
    if delta0 is None:
        raise StepFail(f"no delta near 0 (h_up = {h_up.str(5)})")

    # around a: local concavity, g''(a + U) = psi + r^2 psi'/r
    def g2_rel(U):
        r = ab + U
        return mK.psi(r) + r * r * mK.dpsi_r(r)

    uR, nR = scan_neg(g2_rel, 0.0, reach, wp / 2, wp / 32)
    uL, nL = scan_neg(g2_rel, 0.0, -min(reach, 0.9 * float(ab.lower())), wp / 2, wp / 32)
    info["g2_pieces"] = nR + nL
    if not (uR > 0 and uL < 0):
        raise StepFail(f"no local concavity around a (uL {uL:.4f}, uR {uR:.4f})")

    # branch-and-bound on [delta0, a + uL] and [a + uR, R - deltaR], in sigma = r/R
    segs = []
    s1 = arb((delta0 / Rhi_).lower())
    s2 = arb(((ab + arb(uL)) / Rb).upper())
    if s1 < s2:
        segs.append((s1, s2))
    s3 = arb(((ab + arb(uR)) / Rb).lower())
    s4 = arb((1 - deltaR / Rhi_).upper())
    if not s3 < s4:
        raise StepFail("regions overlap unexpectedly")
    segs.append((s3, s4))
    boxes = bnb(segs, mM, Rm, C0, mK, Rb, E_, dv, TR, curv)
    info.update(delta0=float(delta0), uL=uL, uR=uR, deltaR=float(deltaR), boxes=boxes, time=time.perf_counter() - t0)
    return info


# --- R5: H = psi(0) = 0 along the branch (parameter R) ------------------------------------------
def H_point(R, zguess):
    R = arb(R)
    Zm, Dpt = z_point(R, zguess, "R")
    m = mixv(full("R", R, Zm))
    z0 = arb(0)
    H = m.psi(z0)
    dv = [arb(1)] + [arb(x) for x in Dpt]
    dH = sum((dv[k] * m.psi_(PK[k], z0) for k in range(NV)), arb(0))
    return H, dH, Zm


def R5_candidate(R, zguess):
    # candidate search only: point estimates here, interval proofs in R5_krawczyk (review of f039b1d)
    R = arb(arb(R).mid())
    zguess = [arb(arb(x).mid()) for x in zguess]
    z0 = arb(0)
    for _ in range(30):
        Zm, Dpt = z_point(R, zguess, "R")
        zguess = [arb(x.mid()) for x in Zm]
        m = mixv(full("R", R, zguess))
        H = m.psi(z0)
        dv = [arb(1)] + [arb(x) for x in Dpt]
        dH = sum((dv[k] * m.psi_(PK[k], z0) for k in range(NV)), arb(0))
        st = (H / dH).mid()
        R = arb((R - st).mid())
        if abs(float(st)) < 2.0 ** (-ctx.prec + 14):
            break
    return R, zguess


def R5_krawczyk(Rstar, r, zguess):
    Rstar, r = arb(Rstar), arb(r)
    X = arb(Rstar, r)
    bb = branch_box(arb(X.lower()), arb(X.upper()), zguess, "R", 3.0)
    center = bb["pm"]
    if not X.contains(center):
        raise StepFail("R5 Krawczyk center outside X")
    dv, mK = bb["dv"], bb["mK"]
    z0 = arb(0)
    # vm contains the validated root at the center, on the branch of bb (checked in branch_box), not a Newton
    # guess: one center solve instead of two (review of f039b1d)
    H = mixv(bb["vm"]).psi(z0)
    dHX = sum((dv[k] * mK.psi_(PK[k], z0) for k in range(NV)), arb(0))
    if not H.is_finite() or not dHX.is_finite() or dHX.contains(0):
        raise StepFail("R5 Krawczyk needs finite H and a nonzero finite H' enclosure")
    Y = 1 / arb(dHX.mid())
    KX = center - Y * H + (1 - Y * dHX) * (X - center)
    proved = KX.lower() > X.lower() and KX.upper() < X.upper()
    return proved, KX, dHX, bb


# --- links ----------------------------------------------------------------------------------------
def identity_checks(steps, Xbox=None, Z0=None):
    """As seven_point_continuation.identity_checks: within each phase, the root at the right end of every step
    lies in the box of the next step; the root at the end of the last (conditional) step lies in the box of the
    R5 Krawczyk test; Z0, the root at p0 = 0 checked against the two-ring certificate, lies in the box of the
    first p-step."""
    old = ctx.prec
    ctx.prec = 200
    try:
        n = 0
        if Z0 is not None:
            s0 = [s_ for s_ in steps if s_["mode"] == "p"][0]
            require(arb(s0["lo_exact"]).is_zero(), "the first p-step starts at p0 = 0")
            K0 = [IV(v) for v in s0["K_iv"]]
            require(all(K0[k].contains(Z0[k]) for k in range(NZ)), "the start root lies in the first p-step box")
            n += 1
        for mode in ("p", "R"):
            ss = [s_ for s_ in steps if s_["mode"] == mode]
            for a_, b_ in zip(ss[:-1], ss[1:]):
                require(a_["hi_exact"] == b_["lo_exact"], f"{mode}-steps not contiguous at {a_['hi_exact']}")
                Kn = [IV(v) for v in b_["K_iv"]]
                Zh = [arb(x) for x in a_["Zhi_box"]]
                require(all(Kn[k].contains(Zh[k]) for k in range(NZ)),
                        f"branch identity fails at {mode} = {a_['hi_exact']} (end-point root not in the next box)")
                n += 1
        if Xbox is not None:
            Zl = [arb(x) for x in steps[-1]["Zhi_box"]]
            require(all(Xbox[k].contains(Zl[k]) for k in range(NZ)),
                    "branch identity between the conditional steps and the R5 Krawczyk box")
        return n
    finally:
        ctx.prec = old


def switch_link(steps, p_sw, Zsw):
    """As seven_point_continuation.switch_link: the point root Zsw = (R, q, a) at p0 = p_sw lies in the box of the
    p-step ending at p_sw, and, mapped to the R-mode unknowns (q, a, p_sw), in the box of an R-step whose parameter
    interval contains the whole enclosure Zsw[0] of R(p_sw). Returns the index of that R-step."""
    old = ctx.prec
    ctx.prec = 200
    try:
        ps = [s_ for s_ in steps if s_["mode"] == "p"]
        Rs = [s_ for s_ in steps if s_["mode"] == "R"]
        pe = arb(p_sw)
        last = ps[-1]
        require(arb(last["hi_exact"]).contains(pe), "the last p-step ends at p_switch")
        Kp = [IV(v) for v in last["K_iv"]]
        require(all(Kp[k].contains(Zsw[k]) for k in range(NZ)), "the switch root lies in the box of the last p-step")
        mapped = [Zsw[1], Zsw[2], pe]
        for i, s_ in enumerate(Rs):
            if interval_contains([s_["lo_iv"][1], s_["hi_iv"][0]], Zsw[0]):
                KR = [IV(v) for v in s_["K_iv"]]
                require(all(KR[k].contains(mapped[k]) for k in range(NZ)),
                        "the switch root lies in the box of the R-step that contains R(p_switch)")
                return i
        raise CertError("no R-step contains the whole enclosure of R(p_switch)")
    finally:
        ctx.prec = old


# --- driver ----------------------------------------------------------------------------------------
def chunk_worker(task):
    """Continuation over one chunk [lo, hi] (exact doubles) of one phase, in a separate process (as in the
    seven-point driver). Every step of a conditional chunk is conditional (root = upper bound of the root of H)."""
    k, mode, lo, hi, guess, root_up, logpath = task
    ctx.prec = 80
    par, end = arb(lo), arb(hi)
    zg = [arb(g) for g in guess]
    root = None if root_up is None else arb(root_up)
    w = w_model(mode, lo)
    steps, fails = [], 0
    d0 = None
    t0 = time.perf_counter()
    jl = open(logpath + ".jsonl", "w")
    with open(logpath, "w") as fh:
        while par < end:
            rem = _f_up(end - par)
            if w > rem:
                w = rem
            ph = par + arb(w)
            if ph > end:
                ph = end
            try:
                info = step(par, ph, zg, mode, h_root=root, d0_guess=d0)
            except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                fh.write(f"fail {mode} [{float(par):.9e}, +{w:.2e}]: {e}\n")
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
            fh.write(f"ok {mode} [{info['lo']:.9e}, {info['hi']:.9e}] R [{info['R_lo']:.6f}, {info['R_hi']:.6f}] "
                     f"h {info['h']:+.5f} boxes {info['boxes']} {info['time']:.1f}s\n")
            fh.flush()
            par = ph
            hw = (info["hi"] - info["lo"]) / 2
            zg = [arb(info["z_mid"][j] + info["D_mid"][j] * hw) for j in range(NZ)]
            d0 = min(1.3 * info["delta0"], 0.6)
            w = w * 1.25
    jl.close()
    ok = bool(par >= end) and par == end
    return {"k": k, "ok": ok, "steps": steps, "fails": fails, "time": time.perf_counter() - t0,
            "msg": "" if ok else "did not reach the end"}


def w_model(mode, par):
    """Modelled step width at the parameter value par (see W_P, W_R)."""
    if mode == "p":
        return W_P
    if par <= W_R[0][0]:
        return W_R[0][1]
    for (x0, w0), (x1, w1) in zip(W_R[:-1], W_R[1:]):
        if par <= x1:
            t = (par - x0) / (x1 - x0)
            return math.exp(math.log(w0) + t * (math.log(w1) - math.log(w0)))
    return W_R[-1][1]


def cost_edges(lo, hi, n, mode, m=4000):
    """n chunks of [lo, hi] with equal modelled numbers of steps, and that number for the whole interval (as in
    the seven-point driver)."""
    xs = [lo + (hi - lo) * j / m for j in range(m + 1)]
    xs[-1] = hi
    cum = [0.0]
    for x0, x1 in zip(xs[:-1], xs[1:]):
        cum.append(cum[-1] + (x1 - x0) / w_model(mode, (x0 + x1) / 2))
    edges, j = [lo], 0
    for c in range(1, n):
        target = cum[-1] * c / n
        while cum[j + 1] < target:
            j += 1
        edges.append(xs[j] + (xs[j + 1] - xs[j]) * (target - cum[j]) / (cum[j + 1] - cum[j]))
    edges.append(hi)
    if not all(x0 < x1 for x0, x1 in zip(edges[:-1], edges[1:])):
        raise ValueError(f"chunk edges not strictly increasing on [{lo!r}, {hi!r}] with {n} chunks")
    return edges, cum[-1]


def _guesses(mode, edges, z0, start=None):
    """Floating-point guesses of the unknowns at the chunk starts (successive point solves from z0 at start)."""
    out = []
    z = [arb(x) for x in z0]
    prev = start
    h = 0.002 if mode == "p" else 0.02
    for e in edges:
        if prev is not None and e != prev:
            n = max(1, math.ceil(abs(e - prev) / h))
            for j in range(1, n + 1):
                Z, _ = z_point(arb(prev + (e - prev) * j / n) if j < n else arb(e), z, mode)
                z = [arb(Z[i].mid()) for i in range(NZ)]
        else:
            Z, _ = z_point(arb(e), z, mode)
            z = [arb(Z[i].mid()) for i in range(NZ)]
        out.append([float(x) for x in z])
        prev = e
    return out


PLANNED = "plan printed"


def main(quick=False, p_switch=0.01, workers=12, n_chunks=48, tag="", plan_only=False):
    import multiprocessing as mp
    if not (isinstance(workers, int) and workers >= 1 and isinstance(n_chunks, int) and n_chunks >= 2
            and isinstance(p_switch, float) and 0 < p_switch <= P_SWITCH_MAX):
        raise ValueError(f"invalid options: workers {workers!r}, n_chunks {n_chunks!r}, p_switch {p_switch!r}")
    name = "quadrature_three_component" + ("_quick" if quick else "") + ("_plan" if plan_only else "") + tag
    pre = read_prerequisite("quadrature_two_ring.txt")
    run = RunLog(name, ["quadrature_three_component.py", "quadrature_two_ring.py", "quadrature_two_point.py",
                        "five_point_continuation.py", "kkt_arb.py", "normal_form_enclosures_quadrature.py",
                        "certio.py"], 80,
                 extra={"workers": workers, "prerequisite_R4": prerequisite_meta(pre),
                        "controls": {"p_switch": p_switch, "n_chunks": n_chunks, "quick": quick,
                                     "W_P": W_P, "W_R": W_R}})
    ok = planned = False
    summary = {}
    try:
        T0 = time.perf_counter()
        ctx.prec = 80
        Zs, _ = z_point(arb(0), [arb(x) for x in Z_R4], "p")
        run.say(f"p0 = 0: R = {Zs[0].str(20)}, q = {Zs[1].str(15)}, a = {Zs[2].str(18)} (the two-ring input at R4)")
        # the start: at p0 = 0 the system is the two-ring system with g(0) = 0, i.e. at R4; its root is unique in the
        # point Krawczyk box Zs, so it is the certified (R4, q(R4), a(R4)) if these lie in Zs
        if pre is not None or not quick:
            c = check_prerequisite(pre, "quadrature_two_ring", ("R4", "a_R4"))
            q4 = read_q_R4(pre)
            require(Zs[0].contains(c["R4"]) and Zs[1].contains(q4) and Zs[2].contains(c["a_R4"]),
                    "the start at p0 = 0 is the certified R4")
            run.say("  contains the certified R4, q(R4), a(R4)")

        # R5: unique root of H = psi(0) along the branch in R, with H < 0 before and > 0 after
        Rstar, zs = R5_candidate(arb(R5_GUESS), [arb(x) for x in Z5_GUESS])
        Z5, _ = z_point(Rstar, zs, "R")                 # for the log only
        run.say(f"R5 candidate: R* = {Rstar.str(18)}, q = {Z5[0].str(12)}, a = {Z5[1].str(12)}, p0 = {Z5[2].str(12)}")
        rw = Xbox = None
        for r in R5_RADII:
            try:
                proved, KXr, dHX, bbX = R5_krawczyk(Rstar, r, zs)
            except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                run.say(f"  Krawczyk on H, r = {r:.0e}: error {e}")
                continue
            run.say(f"  Krawczyk on H, r = {r:.0e}: {proved}, H'(X) in [{float(dHX.lower()):.5f}, {float(dHX.upper()):.5f}]")
            if proved:
                rw, KX, Xbox = r, KXr, bbX["K"]
                break
        require(rw is not None, "R5 Krawczyk test failed for all radii")
        X = arb(Rstar, rw)
        Hl, _, Zl = H_point(arb(X.lower()), zs)
        Hr, _, Zr = H_point(arb(X.upper()), zs)
        require(all(Xbox[k].contains(Zl[k]) and Xbox[k].contains(Zr[k]) for k in range(NZ)),
                "the end-point solutions of the sign checks are on the branch of the Krawczyk box")
        require(Hl < 0 and Hr > 0, "H signs at the ends of the Krawczyk ball")
        run.say(f"  H(R* - r) = {Hl.str(5)} < 0, H(R* + r) = {Hr.str(5)} > 0: R5 is the unique root of H in X")

        if not quick:
            ctx.prec = 128
            Rstar128, zs128 = R5_candidate(Rstar, zs)
            proved = False
            for k in (95, 90, 80):
                try:
                    proved, KX128, _, bb = R5_krawczyk(Rstar128, arb(2) ** -k, zs128)
                except (StepFail, ZeroDivisionError, RuntimeError, ValueError):
                    proved = False
                if proved:
                    break
            require(proved, "128-bit Krawczyk test for R5")
            require(KX128.lower() > X.lower() and KX128.upper() < X.upper(), "128-bit enclosure inside X")
            # the branch box of the proof (on the 128-bit ball X128, which contains KX128) is reused (review of
            # 4fc3a7e, 8): for every R in X128 its unique root lies in the box, and the box lies in Xbox, where the
            # root is unique for every R in X, so it is the branch of the 80-bit test
            require(bb["pb"].lower() > X.lower() and bb["pb"].upper() < X.upper(),
                    "128-bit parameter window inside the 80-bit window")
            require(bb["pb"].contains(KX128), "128-bit branch window contains the R5 enclosure")
            vK, mK = bb["vK"], bb["mK"]
            require(all(Xbox[k].contains(bb["K"][k]) for k in range(NZ)), "128-bit branch box inside the 80-bit Krawczyk box")
            d4 = mK.dpsi_r(arb(0))                       # g''''(0) = 3 psi'(r)/r at r = 0
            require(d4 < 0, "g''''(0) < 0 at R5 (the mass at the origin opens into a ring)")
            run.say(f"R5 in {KX128.str(30, radius=True)}  (total SNR {10 * math.log10(float(KX128) ** 2 / 2):.4f} dB)")
            for nm, k in (("q", 1), ("a", 2), ("p0", 3)):
                run.say(f"{nm}(R5) in {vK[k].str(25, radius=True)}")
            run.say(f"g''''(0) at R5 in {(3 * d4).str(8, radius=True)} < 0")
            summary.update(R5=KX128.str(30, radius=True), q_R5=vK[1].str(25, radius=True), a_R5=vK[2].str(25, radius=True),
                           p0_R5=vK[3].str(25, radius=True))
            ctx.prec = 80

        # phase 1 covers p0 in [0, p_sw], hence R in [R4, R(p_sw)]; phase 2 starts at R_start <= R(p_sw)
        p_sw = 0.0005 if quick else p_switch
        Zsw, _ = z_point(arb(p_sw), _guesses("p", [p_sw], Z_R4, start=0.0)[0], "p")
        R_start = _f_down(Zsw[0].lower())
        R_cond = _f_up(X.lower())
        R_end = _f_up(KX.upper()) if quick else _f_up(KX128.upper())
        if quick:
            R_cond = R_start + 0.002
            R_end = R_cond
        else:
            # the conditional steps start inside X, below R5, and end inside X above R5 (review of 4fc3a7e, 5)
            require(X.lower() <= arb(R_cond) and arb(R_cond) < KX128.lower() and KX128.upper() <= arb(R_end)
                    and arb(R_end) <= X.upper(), "X.lower <= R_cond < R5 <= R_end <= X.upper")
        require(R_start < R_cond, "phase 2 starts below the conditional range")
        _, cost_p = cost_edges(0.0, p_sw, 1, "p")
        _, cost_R = cost_edges(R_start, R_cond, 1, "R")
        if quick:
            n_p, n_R = 2, 2
        else:
            n_p = min(n_chunks - 1, max(1, round(n_chunks * cost_p / (cost_p + cost_R))))
            n_R = n_chunks - n_p
        p_edges, _ = cost_edges(0.0, p_sw, n_p, "p")
        R_edges, _ = cost_edges(R_start, R_cond, n_R, "R")
        run.say(f"phase 1: p0 in [0, {p_sw}] in {n_p} chunks; phase 2: R in [{R_start!r}, {R_cond!r}] in {n_R} chunks"
                + ("" if quick else f", conditional [{R_cond!r}, {R_end!r}]")
                + f"; modelled steps {cost_p:.0f} + {cost_R:.0f} (equal cost per chunk)")
        if plan_only:
            layout = ([("p", p_edges[j], p_edges[j + 1]) for j in range(n_p)]
                      + [("R", R_edges[j], R_edges[j + 1]) for j in range(n_R)]
                      + ([] if quick else [("R", R_cond, R_end)]))
            run.say(f"{len(layout)} chunks on {workers} workers" + ("" if quick else " (the last one conditional)"))
            for k, (mode, lo, hi) in enumerate(layout):
                run.say(f"  chunk {k:3d} {mode} [{lo!r}, {hi!r}] modelled steps {cost_edges(lo, hi, 1, mode)[1]:.0f}, "
                        f"first trial {w_model(mode, lo):.1e}")
            planned = True
            raise CertError("plan only (--plan): no steps were run")
        gp = _guesses("p", p_edges[:-1], Z_R4)
        z_sw = [float(Zsw[1].mid()), float(Zsw[2].mid()), p_sw]
        gR = _guesses("R", R_edges[:-1] + ([] if quick else [R_cond]), z_sw, start=float(Zsw[0].mid()))
        tasks = []
        for j in range(n_p):
            tasks.append((len(tasks), "p", p_edges[j], p_edges[j + 1], gp[j], None, f"{name}_chunk{len(tasks):03d}.partial.log"))
        for j in range(n_R):
            tasks.append((len(tasks), "R", R_edges[j], R_edges[j + 1], gR[j], None, f"{name}_chunk{len(tasks):03d}.partial.log"))
        if not quick:
            tasks.append((len(tasks), "R", R_cond, R_end, gR[n_R], R_end, f"{name}_chunk{len(tasks):03d}.partial.log"))
        here = os.path.dirname(os.path.abspath(__file__))
        tasks = [t[:-1] + (os.path.join(here, t[-1]),) for t in tasks]
        run.say(f"{len(tasks)} chunks on {workers} workers")
        summary.update(p_switch=p_sw, n_p=n_p, n_R=n_R, R_start=R_start, R_cond=R_cond, R_end=R_end, X=X.str(30, radius=True),
                       Xbox=[exact_interval(x) for x in Xbox])
        results = {}
        with mp.get_context("spawn").Pool(workers) as pool:
            for res in pool.imap_unordered(chunk_worker, tasks):
                results[res["k"]] = res
                run.add_steps(res["steps"])
                t = tasks[res["k"]]
                run.say(f"  chunk {res['k']:3d} {t[1]} [{t[2]!r}, {t[3]!r}]: {'ok' if res['ok'] else 'FAILED'} "
                        f"{len(res['steps'])} steps, {res.get('fails', 0)} fails, {res.get('time', 0):.0f} s {res['msg']}")
        for k in range(len(tasks)):
            require(results[k]["ok"], f"chunk {k} did not complete: {results[k]['msg']}")
        run.steps.sort(key=lambda s_: (s_["chunk"], s_["index"]))
        nlink = identity_checks(run.steps, None if quick else Xbox, Z0=Zs)
        isw = switch_link(run.steps, p_sw, Zsw)
        run.say(f"  p-to-R switch: the root at p0 = {p_sw} lies in the last p-step box and in R-step {isw}")
        run.say(f"branch identity: the start at R4, {nlink - 1} shared end points"
                + ("" if quick else ", and the link of the conditional steps to the R5 Krawczyk box"))
        for j in range(len(tasks) - 1):
            if tasks[j][1] == tasks[j + 1][1]:
                require(tasks[j][3] == tasks[j + 1][2], f"gap between chunks {j} and {j + 1}")
        require(tasks[0][2] == 0.0 and tasks[n_p - 1][3] == p_sw, "phase 1 does not cover [0, p_sw]")
        require(arb(R_start) <= Zsw[0].lower(), "phase 2 starts above R(p_sw)")
        if not quick:
            unc = [s_ for s_ in run.steps if s_["claim"] == "all parameters in the ball"]
            ctx.prec = 200
            reach = bool(unc) and (arb(unc[-1]["hi_exact"]).contains(arb(R_cond)) or arb(unc[-1]["hi_exact"]) > arb(R_cond))
            ctx.prec = 80
            require(reach, "the unconditional steps reach R_cond")
        run.say(f"\ncertified: the input {{0, ring a, ring R}} satisfies KKT for every p0 in [0, {p_sw}] (R from R4 to "
                f"R({p_sw})) and every R in [{R_start!r}, {R_end if not quick else R_cond!r}]"
                + ("" if quick else " (conditional, i.e. only up to R5, beyond " + repr(R_cond) + ")")
                + f"; steps {len(run.steps)}, {time.perf_counter() - T0:.0f} s")
        ok = True
    except CertError as e:
        run.say(f"CERTIFICATION FAILED: {e}")
    except BaseException as e:
        run.abort(e)
        raise
    finally:
        ctx.prec = 80
    res = run.finish(ok, summary)
    return PLANNED if planned else res


def _cli(argv=None):
    import argparse

    def pos_int(lo):
        def f(x):
            v = int(x)
            if v < lo:
                raise argparse.ArgumentTypeError(f"must be an integer >= {lo}")
            return v
        return f

    def pswitch(x):
        v = float(x)
        if not (math.isfinite(v) and 0 < v <= P_SWITCH_MAX):
            raise argparse.ArgumentTypeError(f"must be in (0, {P_SWITCH_MAX}]")
        return v

    ap = argparse.ArgumentParser(prog="quadrature_three_component.py", allow_abbrev=False,
                                 description="Validated continuation of the CAID {0, ring a, ring R} from R4 to R5.")
    ap.add_argument("--quick", action="store_true", help="short test run (p0 to 0.0005, then 0.002 in R)")
    ap.add_argument("--plan", action="store_true",
                    help="print the chunk layout and stop (files named _plan, status INCOMPLETE, exit 0)")
    ap.add_argument("--workers", type=pos_int(1), default=12, help="worker processes (default 12)")
    ap.add_argument("--chunks", type=pos_int(2), default=48,
                    help="chunks of the two unconditional phases (default 48); the full run adds the conditional one")
    ap.add_argument("--pswitch", type=pswitch, default=0.01, help=f"p0 of the switch to R (default 0.01, at most "
                                                                    f"{P_SWITCH_MAX})")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = _cli()
    r = main(quick=a.quick, workers=a.workers, n_chunks=a.chunks, p_switch=a.pswitch, plan_only=a.plan)
    sys.exit(0 if (r is True or r == PLANNED) else 1)
