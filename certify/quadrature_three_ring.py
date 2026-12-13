"""Validated continuation of the CAID {ring c, ring a, ring R} of the quadrature (complex) peak-limited AWGN channel
on (R5, R6] (P2, fourth range). DRAFT FOR REVIEW: not run; built on quadrature_three_component.py (Mix3, bnb,
scan_neg, endpoint_record) and quadrature_two_ring.py (kernels, Mix2 integrals, the u-phase near a new ring), which
are imported and not modified.

Input: a ring of radius c with mass p, a ring of radius a with mass q, the outer ring of radius R with mass
w = 1 - p - q (uniform phases). The branch is born at R5, where the mass p0 at the origin of the three-component
input {0: p0, ring a: q, ring R: w} opens into a small ring (c ~ sqrt(3.74 (R - R5)), P3 Table II). The full
variable vector is v = (R, q, a, p, c) and the equations are
    E1 = i(a) - i(R) = 0,   E2 = psi(a) = 0,   E3 = i(c) - i(R) = 0,   E4 = psi(c) = g'(c)/c = 0.
At c = 0 the ring c is the mass at the origin, E3 = i(0) - i(R) and E4 = psi(0) = H: the system is that of R5 in
the three-component certificate (its E1..E3 and H = 0), whose Jacobian in (R, q, a, p) is nonsingular because
H'(R5) != 0 along that branch (the start link below). As for the two-ring range (quadrature_two_ring.py), the
parameter is u = c^2 near R5 (mode "u", unknowns z = (R, q, a, p)) and c from c_switch on (mode "c", same
unknowns); from c_R on (default 1.1) the parameter is R (mode "R", unknowns z = (q, a, p, c)), as in the R-phase
of quadrature_three_component.py: in mode c the column dE/dR is a difference of nearly cancelling terms and wraps
on the boxes (survey of 2026-12-01: relative width 0.5 at c = 1.4, Krawczyk rejections at width 1e-3 for
c >= 1.2), while in mode R it is the parameter column. R6 is the root of G0(R) = g(0) along the branch, enclosed by
a Krawczyk test in R (review of 00fe4cfa follow-up, 2026-12-01).

KKT function: with E_x(rho) = e^{-x^2/2} I0(x rho) and S = p E_c + q E_a + w E_R, Lambda = log S,
    i(r) = r^2/2 - int_0^inf K0(rho; r) Lambda(rho) d rho,   g(r) = i(r) - i(R),   psi(r) = g'(r)/r,
with the kernels of quadrature_two_ring (in rho; they do not depend on the input). Only Lambda and its tail
envelopes change (class Mix3R). In mode u the derivatives with respect to u = c^2 are division-free:
d_u Lambda = p f_c / S with f_c = E_c'/(2c) = e^{-c^2/2} (-I0(z)/2 + (rho^2/2) I1(z)/z), z = c rho (the "h" terms;
as daLam_2a of Mix2), and the evaluation point c moves with d i(c)/du = psi(c)/2, d psi(c)/du = (psi'(c)/c)/2.

One step on a ball of the parameter proves, for every parameter in it:
  1. a unique solution in a box (4-D parametric Krawczyk test), an enclosure of its derivative, and the root at
     the right end of the ball inside the box (branch identity; consecutive boxes are linked by the driver);
  2. g < 0 on [0, R] except at c, a and R, where g = 0; on the conditional steps before R6, g(0) <= 0 at the origin
     (it reaches 0 at R6, the additional contact of the transition) and g < 0 elsewhere off the support:
     - inner region, small c ("u-hermite"): in u = r^2, G(u) = g(sqrt u) has a double zero at u = c^2 (E3, E4)
       and G'' = (psi'(r)/r)/4, so psi'/r < 0 on [0, d], d >= c, gives g < 0 on [0, d] except at c (as in the
       two-ring driver; g''''(0) = 3 psi'(0)/0 < 0 at R5, certified);
     - larger c ("local"): local concavity g'' < 0 on an interval around c; near the origin, g0_up >= g(0) on
       the ball (mean-value form along the branch) and psi <= M on [0, x0] give g <= g0_up + max(M, 0) x0^2/2 < 0
       on [0, x0] (g(r) = g(0) + int_0^r s psi(s) ds; this works also right after R5, where g''(0) > 0), or
       x0 = 0 if that fails; the branch-and-bound covers [x0, c + uL_c] (and proves g(0) < 0 itself if x0 = 0).
       On the conditional steps before R6 ("local(cond)"), g(0) <= 0 follows from the uniqueness of the root of
       G0 in its Krawczyk ball, and psi < 0 on (0, x0] (g' = r psi; g''(0) ~ -0.0022 near R6) gives g < 0 on
       (0, x0];
     - strategy: the u-Hermite argument is tried first unless the previous step of the chunk used "local" or the
       step is conditional (a hint only; each strategy passes its own checks);
     - local concavity around a (adjacent pieces of adaptive width, scan_neg);
     - near R: g'(R) > 0 and |g_rr| <= M2 = max(1, R^2 - 1) (quadrature_two_point.M2_bound);
     - in between (c..a, a..R, and 0..c in the second case): branch-and-bound in sigma = r/R with the mean-value
       form along the branch (quadrature_three_component.bnb).
Every R in [R5, R6] is R(u) or R(c) for a parameter of the u- and c-steps, or a parameter of the R-steps (continuity
of the certified branch, checked at every shared end point, at the start, at the u-c switch and at the c-R switch,
where the root at c_R lies in the last c-step box and, mapped to (q, a, p, c_R), in the box of the R-step whose
parameter interval contains the whole enclosure of R(c_R)).

R6 (a mass appears at the origin) is the root of G0(R) = g(0) along the branch, enclosed by a Krawczyk test in R,
with G0 < 0 before and > 0 after and g''(0) = psi(0) < 0 on the ball (the new mass appears at the origin: radial
appearance lemma). Floating point (matlab/ring_transitions.m, runs/ring_march_20261201):
R6 ~ 6.7116215319, c ~ 1.6409, a ~ 3.9050, p ~ 0.0932, q ~ 0.2521, G0' along R ~ 0.0287, g''(0) ~ -0.0022.

Tails: on rho >= P = R_hi + u >= r + u, E_c <= E_a <= E_R and E_R >= 1 (checked in Mix3R: E_a/E_c and E_R/E_a
increase in rho since c < a < R), and S >= w E_R, so with iw = 1/w_lo (p, q >= 0):
    |S_p|/S, |S_q|/S <= iw;  |S_x|/S <= R + rho for x = a, R, c (S_x = q E_a', w E_R', p E_c');
    |S_h|/S <= 1/2 + rho^2/4 (S_h = p f_c, |f_c| <= (1/2 + rho^2/4) E_c, I1(z)/z <= I0/2);
    nonzero second partials: S_pR = S_qR = -E_R', S_qa = E_a', S_pc = E_c' (each <= iw (R + rho) S),
    S_aa = q E_a'', S_RR = w E_R'', S_cc = p E_c'' (each <= Q2 S, Q2 = R^2 + 1 + 2 R rho + 3 rho^2/2),
    S_ph = f_c (<= iw (1/2 + rho^2/4) S), S_ch = p f_c' (<= R (1/2 + rho^2/2 + rho^4/16) S, with
    f_c' = c e^{-c^2/2} (I0/2 - rho^2 J + rho^4 K2/2), J = I1/z <= I0/2, K2 = I2/z^2 <= I0/8);
    |Lambda_x| <= |S_x|/S,  |Lambda_xy| <= |S_xy|/S + (|S_x|/S)(|S_y|/S),  |Lambda| <= R rho + R^2/2 + 1 + log iw.

The concavity scans (around a, around c, and the u-Hermite scan) start with trial pieces of width SCAN_WMAX = 0.04
and halve them on failure down to wp/32 = 0.000625, the same smallest trial as before (scan_neg); the survey found
these scans at about 40% of a step with the former first width 0.01. The width only decides which pieces are
tried: each accepted piece is proved on its own. The conditional origin scan of psi keeps its width wp/2.

Run (after review): .venv/bin/python certify/quadrature_three_ring.py [--quick] [--plan] [--workers N]
                    [--chunks N] [--cswitch C] [--cr C]   (--plan: print the chunk layout and stop; --help)
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from flint import acb, arb, ctx  # noqa: E402
from certio import (read_prerequisite, prerequisite_meta, check_prerequisite, RunLog, CertError, require,  # noqa: E402
                    exact_interval, IV, box_contains, interval_contains)
from quadrature_two_point import hull, sym, _u, _tail, M2_bound, StepFail  # noqa: E402
from quadrature_two_ring import Mix2, KERNELS, KERN_R, C_TERMS, pmul, padd, _node, _i1e  # noqa: E402
from quadrature_three_component import bnb, scan_neg, endpoint_record  # noqa: E402
from five_point_continuation import mid, mv, mm, inv, solve_lin, _f_down, _f_up  # noqa: E402
from kkt_arb import is_usable  # noqa: E402

TOL_BALL = 2.0 ** -30
NZ = 4                                 # unknowns: (R, q, a, p) in modes u and c, (q, a, p, c) in mode R
DFLOOR = 0.1

# floating-point R5 (quadrature_three_component.txt, rounded): R, q, a, p0; the certified values are read and checked
Z_R5 = ("5.60509384702456373311788959619", "0.2404571837221316512179605", "2.771844115698538297082723",
        "0.03437265487060247059670413")
# floating-point R6 (runs/ring_march_20261201: matlab/ring_transitions.m, normalization of P2): R, then q, a, p, c
R6_GUESS = "6.7116215319"
Z6_GUESS = ("0.2521", "3.9050", "0.0932", "1.6409")
R6_RADII = (1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5)

# step-width model, from the survey of 2026-12-01 (runs/diagnostics_20261201/survey3r_20261201_104337_147849):
# u = 0: 3e-4 passes, 1e-3 fails the B&B (passes at u = 0.004), 2.5e-3 fails the Krawczyk test; c up to 1.0: 1e-3
# passes, 3e-3 passes for c <= 0.2 only. R-phase: second and third surveys below. Used only to size the chunks and
# the first trial of a chunk (the width then adapts); it plays no part in the proof
W_U = 5e-4
W_C = ((0.1, 1.5e-3), (0.4, 1e-3), (1.1, 1e-3))
# second survey (2026-12-01, runs/diagnostics_20261201/survey3r_20261201_134805_156128): R-steps of width 1e-3 pass at
# R = 6.0, 6.2, 6.4, 6.6, 6.7 and 3e-3 fails everywhere (Krawczyk test on q). Third survey (2026-12-02,
# survey3r_20261202_072418_185149): at R = 5.7 and 5.8 (c ~ 0.58, 0.81 in the accepted boxes) 3e-4 passes and 1e-3
# fails, at R = 5.65 both fail; per unit of R these R-steps cost roughly as much as c-steps, so c_R stays 1.1 and the
# actual R(c_R) is computed by the switch point solve (the second survey has c ~ 1.095 at R = 6.0, so R(1.1) is near
# 6.0; the plan's R ~ 5.93 is the normal-form extrapolation c^2 ~ 3.739 (R - R5)). W_R was
# ((6.0, 1e-3), (6.5, 7e-4), (6.71, 3e-4)) before the second survey
W_R = ((5.8, 3e-4), (6.0, 1e-3), (6.72, 1e-3))
# largest trial width (review of the second survey): after each accepted step the width grows by 1.25 and after a
# failure it is halved; without a cap it grows until a step fails (3e-3 fails in R, about 14 minutes lost each
# time). (x, w): the cap is w for parameter values up to x. c: 3e-3 passed for c <= 0.2 in the first survey
W_CAP = {"u": ((1e9, 1e-3),), "c": ((0.2, 3e-3), (1e9, 1e-3)), "R": ((1e9, 1e-3),)}
# modelled time of one step (seconds), from the step times of the second survey (23 jobs on gamma at once); used
# only to balance the chunks: equal modelled time per chunk instead of equal numbers of steps; T_R at 5.7 and 5.8
# from the third survey (steps of 3e-4). T_C at c = 1.5 is an extrapolation, not a measured time
T_U = ((0.0, 3000.0), (0.01, 3050.0))
T_C = ((0.1, 2900.0), (0.4, 3000.0), (0.8, 3520.0), (1.0, 3990.0), (1.5, 4800.0))
T_R = ((5.7, 3150.0), (5.8, 3380.0), (6.0, 4790.0), (6.2, 5320.0), (6.4, 6000.0), (6.6, 8250.0), (6.7, 9030.0), (6.72, 9030.0))
C_SWITCH_MAX = 0.3
C_R_RANGE = (0.5, 1.5)                 # the c-to-R switch
QUICK_U = 6e-4                         # quick run: two u-pieces of this length, at u = 0 and ending at c_switch^2
QUICK_C = 2e-3                         # quick run: two c-pieces of this length, at c_switch and ending at c_R
QUICK_R = 1e-3                         # quick run: the R-piece starting at R(c_R)
SCAN_WMAX = 0.04                       # first trial width of the concavity scans (formerly wp / 2 = 0.01); its
                                       # halving ladder ends at wp / 32 = 0.000625, the former smallest trial
                                       # (review of c49689c9: 0.05 would stop at 0.00078125)


# --- the mixture {ring c: p, ring a: q, ring R: w} -----------------------------------------------
# keys of the variables in the Lambda tables; "h" is the u-derivative of the c-dependence (S_h = p E_c'/(2c))
PK = ("R", "q", "a", "p", "c", "h")
PV = ("R", "q", "a", "p", "c")          # the variables of the mean-value forms


def _pair(x, y):
    return "L_" + "".join(sorted((x, y), key=PK.index))


class Mix3R(Mix2):
    """The input {ring c: p, ring a: q, ring R: 1 - p - q}; R, q, a, p, c may be balls (c = sqrt(u) of a u-ball may
    contain 0: E_c, f_c and f_c' are entire in c). The kernels and the scalar functions i, di_r, psi, dpsi_r are
    those of Mix2 (they call _Q of this class); Lambda, its derivatives, their tail envelopes and the integrals
    are redefined here. umode selects the derivative of the c-dependence used along the branch: d/du (the h terms)
    or d/dc. Domain: 0 <= c < a < R, q >= 0, p >= 0, w > 0, evaluation radii 0 <= r <= R_hi."""

    def __init__(self, R, q, a, p, c, validated=True, tol=None, umode=False):
        self.R, self.q, self.a, self.p, self.c = arb(R), arb(q), arb(a), arb(p), arb(c)
        self.w = 1 - self.p - self.q
        self.umode = umode
        wlo = arb(self.w.lower())
        if validated:
            if not (self.R.is_finite() and self.R > 0 and self.a.is_finite() and self.a < self.R
                    and self.c.is_finite() and arb(self.c.lower()) >= 0 and self.c < self.a
                    and self.q.is_finite() and arb(self.q.lower()) >= 0
                    and self.p.is_finite() and arb(self.p.lower()) >= 0 and self.w.is_finite() and wlo > 0):
                raise ValueError(f"Mix3R outside its domain: R {self.R.str(5)}, q {self.q.str(5)}, a {self.a.str(5)}, "
                                 f"p {self.p.str(5)}, c {self.c.str(5)}")
        self.point = all(x.rad().is_zero() for x in (self.R, self.q, self.a, self.p, self.c))
        self.tol = tol if tol is not None else (None if self.point else TOL_BALL)
        self.Rc, self.qc, self.ac, self.pc, self.cc = acb(self.R), acb(self.q), acb(self.a), acb(self.p), acb(self.c)
        self.wc = acb(self.w)
        self.Rhi = arb(self.R.upper())
        self.Rlo = arb(self.R.lower())
        self.u = _u()
        self.P = arb((self.Rhi + self.u).upper())
        self.iw = 1 / wlo if wlo > 0 else arb(0, float("inf"))
        self.Lb = self.Rhi * self.Rhi / 2 + 1 + (self.iw.log() if self.iw.is_finite() else self.iw)
        if validated:
            # tail: E_c <= E_a <= E_R and E_R >= 1 for rho >= R_lo + u
            P0 = acb(arb((self.Rlo + self.u).lower()))
            Ec, Ea, ER = (self._E(x, P0, 0).real for x in (self.cc, self.ac, self.Rc))
            if not (Ec <= Ea and Ea <= ER and ER >= 1):
                raise ValueError("tail conditions E_c <= E_a <= E_R, E_R >= 1 not verified")

    # --- E_x and its derivatives at a node -------------------------------------------------------
    def _E(self, x, rho, order):
        """E_x (order 0), with E_x' (d/dx, order 1) and E_x'' (order 2), as Mix3._E."""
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

    def _F(self, rho, order):
        """f_c = E_c'/(2c) (order 1) and f_c' = d f_c / dc (order 2), division-free (Mix2._Ea2a)."""
        rho = _node(rho)
        c = self.cc
        z = c * rho
        w = z * z / 4
        e = (-(c * c) / 2).exp()
        I0, J = w.hypgeom_0f1(1), w.hypgeom_0f1(2) / 2
        f = e * (-I0 / 2 + rho * rho * J / 2)
        if order < 2:
            return f, None
        K2 = w.hypgeom_0f1(3) / 8
        return f, c * e * (I0 / 2 - rho * rho * J + rho ** 4 * K2 / 2)

    def _pack(self, x, rho, order):
        if order == 0:
            return self._E(x, rho, 0), None, None
        return self._E(x, rho, order)

    def _Sparts(self, rho, oc, oa, oR, oh):
        """S and the partials that the derivatives of order oc, oa, oR of E_c, E_a, E_R and oh of the h form give,
        at the node: S1 has p and q always, c/a/R if the order is >= 1, h if oh >= 1; S2 has the nonzero second
        partials whose ingredients are available. Only what a Lambda-term needs is computed (ORD)."""
        rho = _node(rho)
        Ec, dEc, d2Ec = self._pack(self.cc, rho, oc)
        Ea, dEa, d2Ea = self._pack(self.ac, rho, oa)
        ER, dER, d2ER = self._pack(self.Rc, rho, oR)
        p, q, w = self.pc, self.qc, self.wc
        S = p * Ec + q * Ea + w * ER
        S1 = {"p": Ec - ER, "q": Ea - ER}
        S2 = {}
        if dEc is not None:
            S1["c"] = p * dEc
            S2["L_pc"] = dEc
        if dEa is not None:
            S1["a"] = q * dEa
            S2["L_qa"] = dEa
        if dER is not None:
            S1["R"] = w * dER
            S2["L_Rq"] = S2["L_Rp"] = -dER
        if d2Ec is not None:
            S2["L_cc"] = p * d2Ec
        if d2Ea is not None:
            S2["L_aa"] = q * d2Ea
        if d2ER is not None:
            S2["L_RR"] = w * d2ER
        if oh >= 1:
            f, df = self._F(rho, oh)
            S1["h"] = p * f
            S2["L_ph"] = f
            if df is not None:
                S2["L_ch"] = p * df
        return S, S1, S2

    def Lam(self, rho, analytic):
        rho = _node(rho)
        S = self.pc * self._E(self.cc, rho, 0) + self.qc * self._E(self.ac, rho, 0) + self.wc * self._E(self.Rc, rho, 0)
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
                raise RuntimeError(f"Mix3R.lam: second partial {key} not computed")
            val = val + S2[key] / S
        return val

    # --- integrals with tails, and their mean-value enclosures on boxes ----------------------------
    def _direct(self, kern, lam, r):
        """-int kern(rho; r) lam(rho) d rho over the given (possibly ball) parameters, with the tail."""
        kf, kenv = KERNELS[kern]
        P = pmul(kenv(self), LAMS3R[lam](self))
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
        """The derivative of i(r) along the branch at fixed r: sum over (R, q, a, p) of dv_k d_k i(r), plus dv[4]
        times the derivative through the c-dependence (d/du, the h term, in u-mode; d/dc in c-mode), as one
        direct integral on the box with the tails of the terms (as Mix3.along_direct: used where the result is
        multiplied by the step radius). dv = (R', q', a', p', 1) with respect to the parameter."""
        r = self._r(r)
        rc = acb(r)
        last = "h" if self.umode else "c"
        keys = ("R", "q", "a", "p", last)
        cs = [acb(d) for d in dv]
        tail = arb(0)
        for k, d in zip(keys, dv):
            P = pmul(KERNELS["K0"][1](self), LAMS3R["d" + k + "Lam"](self))
            tail = tail + arb(arb(d).abs_upper()) * _tail(P, self.Rhi, self.u)
        kw = {"rel_tol": arb(self.tol)} if self.tol is not None else {"rel_tol": arb(2) ** (-ctx.prec + 20)}
        orders = (0 if self.umode else 1, 1, 1, 1 if self.umode else 0)

        def fn(x, an):
            S, S1, _ = self._Sparts(x, *orders)
            acc = cs[0] * S1["R"] + cs[1] * S1["q"] + cs[2] * S1["a"] + cs[3] * S1["p"] + cs[4] * S1[last]
            return self.K0(x, rc) * acc / S
        v = acb.integral(fn, 0, self.P, **kw).real
        if not arb(v.mid()).is_finite():
            v = arb(0, float("inf"))
        return -(v + tail)

    def _Q(self, kern, lam, c, r):
        """As Mix3._Q (mean-value form on boxes), with the center a Mix3R and the five variables."""
        r = arb(r)
        c0, c1 = C_TERMS[c]
        if self.point and r.rad().is_zero():
            return c0(r) + self._direct(kern, lam, r)
        ctr = Mix3R(arb(self.R.mid()), arb(self.q.mid()), arb(self.a.mid()), arb(self.p.mid()), arb(self.c.mid()),
                    validated=False, umode=self.umode)
        rc = arb(r.mid())
        val = c0(rc) + ctr._direct(kern, lam, rc)
        if not r.rad().is_zero():
            val = val + (c1(r) + self._direct(KERN_R[kern], lam, r)) * (r - rc)
        for nm, th in zip(PV, (self.R, self.q, self.a, self.p, self.c)):
            if not th.rad().is_zero():
                val = val + self._direct(kern, LAM_D3R[lam][nm], r) * (th - arb(th.mid()))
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
    return {"p": [m.iw], "q": [m.iw], "a": lin, "R": lin, "c": lin, "h": [arb(1) / 2, arb(0), arb(1) / 4]}


def _e2(m, key):
    R = m.Rhi
    Q2 = [R * R + 1, 2 * R, arb(3) / 2]
    lin = [m.iw * R, m.iw]
    return {"L_Rp": lin, "L_Rq": lin, "L_qa": lin, "L_pc": lin, "L_aa": Q2, "L_RR": Q2, "L_cc": Q2,
            "L_ph": [m.iw / 2, arb(0), m.iw / 4],
            "L_ch": [R / 2, arb(0), R / 2, arb(0), R / 16]}.get(key)


def _env_L2(key):
    def env(m):
        e1 = _e1(m)
        prod = pmul(e1[key[2]], e1[key[3]])
        s2 = _e2(m, key)
        return prod if s2 is None else padd(s2, prod)
    return env


LAMS3R = {"Lam": lambda m: [m.Lb, m.Rhi]}
for _k in PK:
    LAMS3R["d" + _k + "Lam"] = (lambda kk: (lambda m: _e1(m)[kk]))(_k)
LAM_D3R = {"Lam": {k: "d" + k + "Lam" for k in PV}}
for _x in PK:
    LAM_D3R["d" + _x + "Lam"] = {}
    for _y in PV:
        _key = _pair(_x, _y)
        LAMS3R[_key] = _env_L2(_key)
        LAM_D3R["d" + _x + "Lam"][_y] = _key
# orders (c, a, R, h) of the ingredients each Lambda-term needs
NONZERO2 = {"L_Rp": (0, 0, 1, 0), "L_Rq": (0, 0, 1, 0), "L_qa": (0, 1, 0, 0), "L_pc": (1, 0, 0, 0),
            "L_aa": (0, 2, 0, 0), "L_RR": (0, 0, 2, 0), "L_cc": (2, 0, 0, 0), "L_ph": (0, 0, 0, 1),
            "L_ch": (0, 0, 0, 2)}
_ORD1 = {"p": (0, 0, 0, 0), "q": (0, 0, 0, 0), "a": (0, 1, 0, 0), "R": (0, 0, 1, 0), "c": (1, 0, 0, 0),
         "h": (0, 0, 0, 1)}
ORD = {}
for _key in LAMS3R:
    if _key.startswith("d"):
        ORD[_key] = _ORD1[_key[1]]
    elif _key.startswith("L_"):
        _o = [_ORD1[_key[2]], _ORD1[_key[3]], NONZERO2.get(_key, (0, 0, 0, 0))]
        ORD[_key] = tuple(max(o[j] for o in _o) for j in range(4))


# --- equations ----------------------------------------------------------------------------------
def cpar(mode, par):
    """The radius c of the new ring for the parameter (u = c^2 in mode u). For a u-ball, the hull of the square
    roots of its end points (as quadrature_two_ring.branch_box), the lower one clamped at 0 (u >= 0), with a lower
    end >= 0 also after rounding."""
    par = arb(par)
    if mode != "u":
        return par
    if par.rad().is_zero():
        return par.sqrt()
    lo = arb(par.lower())
    lo = lo if lo > 0 else arb(0)
    cb = hull(lo.sqrt(), arb(par.upper()).sqrt())
    if cb.lower() < 0:
        # review of 58218a0f, R1: hull rounds the radius outward, so a u-ball at 0 gives c-balls reaching slightly
        # below 0 at every width; shift a symmetric ball by its stored radius (lower end exactly 0, upper end
        # covering the old one; c >= 0 physically). Not arb(r, r): it rounds the radius outward again
        t = arb(0, arb(cb.upper()) / 2)
        cb = t + arb(t.rad())
    return cb


def full(mode, par, z):
    """The full vector v = (R, q, a, p, c) from the parameter and the unknowns of the mode."""
    z = [arb(x) for x in z]
    if mode == "R":
        return [arb(par), z[0], z[1], z[2], z[3]]
    return [z[0], z[1], z[2], z[3], cpar(mode, par)]


def dvec(mode, D):
    """The derivative of v = (R, q, a, p, last) along the branch with respect to the parameter, in the form taken by
    Mix3R.along_direct: last is the coefficient of the h term (mode u, d/du) or of the c term (modes c and R)."""
    D = [arb(x) for x in D]
    if mode == "R":
        return [arb(1), D[0], D[1], D[2], D[3]]
    return [D[0], D[1], D[2], D[3], arb(1)]


def mixz(mode, par, z, validated=True, tol=None):
    v = full(mode, par, z)
    return Mix3R(v[0], v[1], v[2], v[3], v[4], validated=validated, tol=tol, umode=(mode == "u"))


def E_vec(m):
    iR = m.i(m.R)
    return [m.i(m.a) - iR, m.psi(m.a), m.i(m.c) - iR, m.psi(m.c)]


def _col(m, k):
    """Column of the derivative of (E1..E4) with respect to the variable k (R, q, a, p) at fixed evaluation points,
    plus the motion of the evaluation points R and a where they depend on the variable."""
    a, R, c = m.a, m.R, m.c
    dIR = m.di_(k, R)
    c1, c2 = m.di_(k, a) - dIR, m.psi_(k, a)
    c3, c4 = m.di_(k, c) - dIR, m.psi_(k, c)
    if k == "R":
        gR = m.di_r(R)
        c1, c3 = c1 - gR, c3 - gR
    if k == "a":
        c1 = c1 + m.di_r(a)                     # g'(a) = a psi(a) (zero at the solution; kept on boxes)
        c2 = c2 + a * m.dpsi_r(a)               # d psi(a)/dr = a (psi'(a)/a)
    return [c1, c2, c3, c4]


def _col_c(m, umode):
    """Derivative of (E1..E4) with respect to c (umode False) or u = c^2 (umode True) at fixed (R, q, a, p): through
    Lambda (c or h terms) and through the evaluation point c. In u, d i(c)/du = c psi(c)/(2c) = psi(c)/2 and
    d psi(c)/du = (psi'(c)/c)/2 (division-free); in c, d i(c)/dc = c psi(c), d psi(c)/dc = c (psi'(c)/c)."""
    a, R, c = m.a, m.R, m.c
    k = "h" if umode else "c"
    dIR = m.di_(k, R)
    e1, e2 = m.di_(k, a) - dIR, m.psi_(k, a)
    e3, e4 = m.di_(k, c) - dIR, m.psi_(k, c)
    if umode:
        e3, e4 = e3 + m.psi(c) / 2, e4 + m.dpsi_r(c) / 2
    else:
        e3, e4 = e3 + c * m.psi(c), e4 + c * m.dpsi_r(c)
    return [e1, e2, e3, e4]


def J_mat(m, mode):
    """Jacobian of (E1..E4) with respect to the unknowns of the mode: (R, q, a, p) in modes u and c, (q, a, p, c) in
    mode R (the c column is the c-derivative at fixed (R, q, a, p))."""
    if mode == "R":
        cols = [_col(m, k) for k in ("q", "a", "p")] + [_col_c(m, False)]
    else:
        cols = [_col(m, k) for k in ("R", "q", "a", "p")]
    return [[cols[j][i] for j in range(NZ)] for i in range(NZ)]


def Epar_vec(m, mode):
    """Derivative of (E1..E4) with respect to the parameter of the mode at fixed unknowns: u, c or R."""
    if mode == "R":
        return _col(m, "R")
    return _col_c(m, mode == "u")


def z_point(par, zguess, mode):
    """Enclosure of the unknowns of the mode at an exact parameter value (Newton, then 4-D Krawczyk), and their
    derivative with respect to the parameter (midpoint)."""
    par = arb(par)
    par_mid = arb(par.mid())
    z = [arb(arb(x).mid()) for x in zguess]
    for _ in range(40):
        m = mixz(mode, par_mid, z, validated=False)
        st = mv(inv(mid(J_mat(m, mode))), E_vec(m))
        z = [arb((z[k] - st[k]).mid()) for k in range(NZ)]
        if max(abs(float(s.mid())) for s in st) < 2.0 ** (-ctx.prec + 12):
            break
    r = arb(2) ** (-ctx.prec + 34)
    Zb = [arb(x, r) for x in z]
    m = mixz(mode, par, z)
    Y = inv(mid(J_mat(m, mode)))
    YJ = mm(Y, J_mat(mixz(mode, par, Zb), mode))
    corr = mv([[(1 if i == j else 0) - YJ[i][j] for j in range(NZ)] for i in range(NZ)], [Zb[k] - z[k] for k in range(NZ)])
    YE = mv(Y, E_vec(m))
    K = [z[k] - YE[k] + corr[k] for k in range(NZ)]
    for k in range(NZ):
        if not (K[k].lower() > Zb[k].lower() and K[k].upper() < Zb[k].upper()):
            raise RuntimeError(f"point Krawczyk failed at {mode} = {par}")
    Dp = mv(Y, Epar_vec(m, mode))
    return K, [-float(x.mid()) for x in Dp]


def _admissible(v):
    R_, q_, a_, p_, c_ = v
    return bool(arb(c_.lower()) >= 0 and c_ < a_ and a_ < R_ and q_ > 0 and p_ > 0 and q_ + p_ < 1)


def branch_box(lo, hi, zguess, mode, grow=1.5):
    """Parametric Krawczyk on the parameter ball [lo, hi]: solution box K of the unknowns of the mode, enclosure D of
    their derivative with respect to the parameter, the root at the center (Zm) and at the right end (Zhi), and the
    full vector v = (R, q, a, p, c) on the ball."""
    pb = hull(lo, hi)
    pm = arb(pb.mid())
    eps = arb(pb.rad())
    E_ = sym(eps)
    Zm, Dpt = z_point(pm, zguess, mode)
    zc = [arb(x.mid()) for x in Zm]
    tiny = arb(2) ** (-ctx.prec + 34)
    dmax = max(abs(d) for d in Dpt)
    Zb = [arb(zc[k], arb(max(abs(Dpt[k]), DFLOOR * dmax) * grow) * eps + tiny) for k in range(NZ)]
    Ec = E_vec(mixz(mode, pm, zc))
    Epc = Epar_vec(mixz(mode, pb, zc, tol=TOL_BALL), mode)
    JB = J_mat(mixz(mode, pb, Zb, tol=TOL_BALL), mode)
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
    v = full(mode, pb, K)
    if not _admissible(v):
        raise StepFail("solution box outside the admissible region")
    mK = mixz(mode, pb, K, tol=TOL_BALL)
    try:
        D = solve_lin(J_mat(mK, mode), [-e for e in Epar_vec(mK, mode)])
    except ZeroDivisionError:
        raise StepFail("derivative enclosure on the solution box failed")
    Zhi, _ = z_point(arb(hi), zc, mode)
    if not all(K[k].contains(Zhi[k]) for k in range(NZ)):
        raise StepFail("end-point root not inside the solution box")
    return {"pb": pb, "pm": pm, "eps": eps, "Zm": Zm, "K": K, "D": D, "dv": dvec(mode, D), "v": v, "cb": v[4],
            "mK": mK, "Zhi": Zhi}


# --- one step -------------------------------------------------------------------------------------
# progress of the current step in this process (times of the completed parts, the active phase with its start, and
# the record so far), so that a diagnostic can attribute the time of a rejected trial (reviews of e97c3e1f, 7.B, and
# 8673e186); observational only, not used by the certificate
PROGRESS = {}


def step(lo, hi, zguess, mode, g0_root=None, wp=0.02, reach=0.4, hint=None):
    """Certify the three-ring KKT conditions on the parameter ball [lo, hi] (u = c^2, c or R, as the mode).
    Unconditional (g0_root=None): for every parameter in the ball. Conditional (mode R, g0_root = upper bound of the
    root R6 of G0 = g(0), unique in a Krawczyk ball containing [lo, hi] with G0 < 0 to its left): g(0) <= 0 holds
    only up to the root; info["claim"] records it. hint (the inner strategy of the previous step): the u-Hermite
    argument is tried unless hint == "local" or the step is conditional; it only selects which proof is tried,
    every accepted strategy passes its own checks (review of 58218a0f, 6.B)."""
    t0 = time.perf_counter()
    tt = {}
    PROGRESS.clear()
    PROGRESS.update(t_parts=tt, t0=t0)

    def phase(name):                                    # the active phase, for rejected trials (review of 8673e186)
        PROGRESS.update(phase=name, phase_t0=time.perf_counter())
    phase("branch")
    lo, hi = arb(lo), arb(hi)
    if g0_root is not None and not (arb(lo.lower()) <= arb(arb(g0_root).upper())):
        raise StepFail("conditional step entirely above the enclosure of the root of G0: nothing to certify")
    bb = None
    for grow in (1.5, 3.0, 5.0):
        try:
            bb = branch_box(lo, hi, zguess, mode, grow)
            break
        except StepFail as e:
            last = e
    if bb is None:
        raise last
    tt["branch"] = time.perf_counter() - t0
    eps, Zm, K, dv, mK, cb, v = bb["eps"], bb["Zm"], bb["K"], bb["dv"], bb["mK"], bb["cb"], bb["v"]
    E_ = sym(eps)
    Rb, ab = v[0], v[2]
    Rlo_, Rhi_ = arb(Rb.lower()), arb(Rb.upper())
    (lo_dec, lo_iv), (hi_dec, hi_iv) = endpoint_record(lo), endpoint_record(hi)
    info = {"mode": mode, "lo": float(lo), "hi": float(hi), "lo_exact": lo_dec, "hi_exact": hi_dec,
            "lo_iv": lo_iv, "hi_iv": hi_iv, "R_lo": float(Rlo_), "R_hi": float(Rhi_),
            "c_lo": float(cb.lower()), "c_hi": float(cb.upper()),
            "K_box": [x.str(30, radius=True) for x in K], "K_iv": [exact_interval(x) for x in K],
            "Zhi_box": [x.str(30, radius=True) for x in bb["Zhi"]],
            "z_mid": [float(x.mid()) for x in Zm], "D_mid": [float(x.mid()) for x in bb["D"]],
            "claim": "all parameters in the ball" if g0_root is None else "only up to the root of G0",
            "n_hermite": 0, "n_origin": 0, "n_cR": 0, "n_c": 0, "n_aL": 0, "n_aR": 0}
    PROGRESS["info"] = info
    phase("setup")
    t1 = time.perf_counter()
    mM = mixz(mode, bb["pm"], Zm)
    Rm = full(mode, bb["pm"], Zm)[0]
    C0 = mM.i(Rm)

    # near R
    dgR = mK.di_r(Rb)
    if not dgR > 0:
        raise StepFail(f"g'(R) not > 0: {dgR.str(5)}")
    M2 = M2_bound(Rb)
    deltaR = arb(dgR.lower()) / M2 * arb("0.9")
    TR = dv[0] * dgR + mK.along_direct(Rb, dv)          # derivative of i(R) along the branch
    curv = Rhi_ * Rhi_ * M2
    tt["setup"] = time.perf_counter() - t1              # C0, g'(R), TR (review of e97c3e1f, 7.A)

    def g2_rel(x, U):                                   # g''(x + U) = psi + r^2 psi'/r
        r = x + U
        return mK.psi(r) + r * r * mK.dpsi_r(r)

    segs = []
    t1 = time.perf_counter()
    # inner region: u-Hermite (psi'/r < 0 on [0, d], d >= c), or origin + concavity around c + B&B
    clo, chi = float(cb.lower()), float(cb.upper())
    hermite, nH = False, 0
    phase("hermite")
    if g0_root is None and hint != "local":
        dH, nH = scan_neg(lambda X: mK.dpsi_r(X), 0.0, min(chi + reach, 0.9 * float(ab.lower())), SCAN_WMAX, wp / 32)
        hermite = bool(arb(dH) > arb(cb.upper()))
        info["n_hermite"] = nH
    tt["hermite"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    if hermite:
        phase("c_scans")
        inner = "u-hermite"
        uRc, nRc = scan_neg(lambda U: g2_rel(cb, U), 0.0, reach, SCAN_WMAX, wp / 32)
        s_lo = arb((arb(dH) / Rhi_).lower())
        if uRc > 0:
            s2 = arb(((cb + arb(uRc)) / Rb).lower())
            s_lo = s2 if s2 > s_lo else s_lo
        info.update(dH=dH)
    else:
        # origin, conditional steps before R6 (g(0) <= 0 from the root of G0): psi < 0 on (0, x0] (g''(0) < 0 near R6)
        # gives g < 0 on (0, x0]. Unconditional steps (review of 58218a0f, 6.A): g0_up >= g(0) on the ball by the
        # mean-value form along the branch, and psi <= M on [0, d] give g(r) = g(0) + int_0^r s psi(s) ds
        # <= g0_up + max(M, 0) d^2/2 on [0, d]; if that is negative the B&B starts at d, otherwise at 0 (where it
        # proves g(0) < 0 itself; right after R5, g''(0) > 0 and psi < 0 near 0 is not available)
        x0, n0 = 0.0, 0
        phase("origin")
        if g0_root is not None:
            x0, n0 = scan_neg(lambda X: mK.psi(X), 0.0, 0.9 * clo, wp / 2, wp / 32)
            if not x0 > 0:
                raise StepFail("psi < 0 near the origin not proved (conditional step)")
        else:
            z0 = arb(0)
            g0_up = arb(((mM.i(z0) - C0) + (mK.along_direct(z0, dv) - TR) * E_).upper())
            info["g0_up"] = float(g0_up)
            if g0_up < 0:
                d = 0.6 * clo
                for _ in range(8):
                    M = None
                    for k in range(4):
                        v = arb(mK.psi(hull(arb(d * k / 4), arb(d * (k + 1) / 4))).upper())
                        n0 += 1
                        if not is_usable(v):
                            M = None
                            break
                        M = v if (M is None or v > M) else M
                    if M is not None and g0_up + arb(d) ** 2 / 2 * (M if M > 0 else arb(0)) < 0:
                        x0 = d
                        break
                    d *= 0.7
        info["n_origin"] = n0
        tt["origin"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        phase("c_scans")
        uRc, nRc = scan_neg(lambda U: g2_rel(cb, U), 0.0, reach, SCAN_WMAX, wp / 32)
        uLc, nLc = scan_neg(lambda U: g2_rel(cb, U), 0.0, -min(reach, 0.9 * clo), SCAN_WMAX, wp / 32)
        if not (uRc > 0 and uLc < 0):
            raise StepFail(f"no local concavity around c (uL {uLc:.4f}, uR {uRc:.4f})")
        inner = "local" if g0_root is None else "local(cond)"
        s_a = arb(0) if x0 == 0.0 else arb((arb(x0) / Rhi_).lower())
        s_b = arb(((cb + arb(uLc)) / Rb).upper())
        if s_a < s_b:
            segs.append((s_a, s_b))
        s_lo = arb(((cb + arb(uRc)) / Rb).lower())
        info.update(x0=x0, uLc=uLc, n_c=nLc)
    info.update(inner=inner, uRc=uRc, n_cR=nRc)
    tt["c_scans"] = time.perf_counter() - t1
    t1 = time.perf_counter()

    # around a: local concavity
    phase("a_scans")
    uRa, nRa = scan_neg(lambda U: g2_rel(ab, U), 0.0, reach, SCAN_WMAX, wp / 32)
    uLa, nLa = scan_neg(lambda U: g2_rel(ab, U), 0.0, -min(reach, 0.5 * float((ab - cb).lower())), SCAN_WMAX, wp / 32)
    if not (uRa > 0 and uLa < 0):
        raise StepFail(f"no local concavity around a (uL {uLa:.4f}, uR {uRa:.4f})")
    tt["a_scans"] = time.perf_counter() - t1
    info.update(n_aL=nLa, n_aR=nRa)
    s_b = arb(((ab + arb(uLa)) / Rb).upper())
    if not s_lo < s_b:
        raise StepFail("the regions around c and a overlap")
    segs.append((s_lo, s_b))
    s3 = arb(((ab + arb(uRa)) / Rb).lower())
    s4 = arb((1 - deltaR / Rhi_).upper())
    if not s3 < s4:
        raise StepFail("regions overlap unexpectedly near R")
    segs.append((s3, s4))
    t1 = time.perf_counter()
    phase("bnb")
    boxes = bnb(segs, mM, Rm, C0, mK, Rb, E_, dv, TR, curv)
    tt["bnb"] = time.perf_counter() - t1
    phase(None)
    info.update(uLa=uLa, uRa=uRa, deltaR=float(deltaR), boxes=boxes, segs=[[float(a_), float(b_)] for a_, b_ in segs],
                t_parts={k: round(v, 2) for k, v in tt.items()}, time=time.perf_counter() - t0)
    return info


# --- R6: G0 = g(0) = 0 along the branch (parameter R) --------------------------------------------
def G0_point(R, zguess):
    """G0 = g(0) = i(0) - i(R) on the branch at the parameter R (mode R), its derivative along the branch, the root."""
    R = arb(R)
    Zm, Dpt = z_point(R, zguess, "R")
    m = mixz("R", R, Zm)
    z0 = arb(0)
    G = m.i(z0) - m.i(R)
    dv = dvec("R", Dpt)
    dG = m.along_direct(z0, dv) - (m.di_r(R) + m.along_direct(R, dv))
    return G, dG, Zm


def R6_candidate(R, zguess):
    # candidate search only: point estimates here, interval proofs in R6_krawczyk
    R = arb(arb(R).mid())
    zguess = [arb(arb(x).mid()) for x in zguess]
    for _ in range(30):
        G, dG, Zm = G0_point(R, zguess)
        zguess = [arb(x.mid()) for x in Zm]
        st = (G / dG).mid()
        R = arb((R - st).mid())
        if abs(float(st)) < 2.0 ** (-ctx.prec + 14):
            break
    return R, zguess


def R6_krawczyk(Rstar, r, zguess):
    """Krawczyk test for the root of G0(R) on X = Rstar +- r (mode R), on the branch box of X."""
    Rstar, r = arb(Rstar), arb(r)
    X = arb(Rstar, r)
    bb = branch_box(arb(X.lower()), arb(X.upper()), zguess, "R", 3.0)
    center = bb["pm"]
    if not X.contains(center):
        raise StepFail("R6 Krawczyk center outside X")
    dv, mK = bb["dv"], bb["mK"]
    Rb = bb["v"][0]
    z0 = arb(0)
    mC = mixz("R", center, bb["Zm"])                  # the validated root at the center, on the branch of bb
    G = mC.i(z0) - mC.i(center)
    dGX = mK.along_direct(z0, dv) - (mK.di_r(Rb) + mK.along_direct(Rb, dv))
    if not G.is_finite() or not dGX.is_finite() or dGX.contains(0):
        raise StepFail("R6 Krawczyk needs finite G0 and a nonzero finite G0' enclosure")
    Y = 1 / arb(dGX.mid())
    KX = center - Y * G + (1 - Y * dGX) * (X - center)
    proved = KX.lower() > X.lower() and KX.upper() < X.upper()
    return proved, KX, dGX, bb, mK.psi(z0)


# --- links ----------------------------------------------------------------------------------------
def identity_checks(steps, c_switch, Xbox=None, Z0=None, gaps=None):
    """As quadrature_two_ring.identity_checks: Z0, the root at u = 0 checked against the R5 certificate, lies in the
    box of the first u-step (which starts at u = 0); within each phase (u, c, R) the root at the right end of every
    step lies in the box of the next step; the root at c_switch lies in the u-step that contains c_switch^2 and in the
    first c-step; the root at the end of the last (conditional) step lies in the box of the R6 Krawczyk test. The
    c-to-R switch is checked by switch_link. gaps = {"u": (u0, u1), "c": (c0, c1)}, quick run only: the u-steps
    (c-steps) are not required to be contiguous between u0 and u1 (c0 and c1), the ranges left out of the quick run;
    each gap must occur exactly once, and every other end point is checked."""
    old = ctx.prec
    ctx.prec = 200
    try:
        n = 0
        us = [s_ for s_ in steps if s_["mode"] == "u"]
        cs = [s_ for s_ in steps if s_["mode"] == "c"]
        rs = [s_ for s_ in steps if s_["mode"] == "R"]
        if Z0 is not None:
            require(arb(us[0]["lo_exact"]).is_zero(), "the first u-step starts at u = 0")
            K0 = [IV(v) for v in us[0]["K_iv"]]
            require(all(K0[k].contains(Z0[k]) for k in range(NZ)), "the root at u = 0 (R5) lies in the first u-step box")
            n += 1
        seen = {}
        for mode, ss in (("u", us), ("c", cs), ("R", rs)):
            for x, y in zip(ss[:-1], ss[1:]):
                g = (gaps or {}).get(mode)
                if (g is not None and arb(x["hi_exact"]).contains(arb(g[0]))
                        and arb(y["lo_exact"]).contains(arb(g[1]))):
                    seen[mode] = seen.get(mode, 0) + 1
                    continue
                require(x["hi_exact"] == y["lo_exact"], f"{mode}-steps not contiguous at {x['hi_exact']}")
                Kn, Zh = [IV(v) for v in y["K_iv"]], [arb(v) for v in x["Zhi_box"]]
                require(all(Kn[k].contains(Zh[k]) for k in range(NZ)),
                        f"branch identity fails at {mode} = {x['hi_exact']} (end-point root not in the next box)")
                n += 1
        u_sw = arb(c_switch) ** 2
        lo_ok = lambda e: arb(e).contains(u_sw) or arb(e) < u_sw          # noqa: E731
        hi_ok = lambda e: arb(e).contains(u_sw) or arb(e) > u_sw          # noqa: E731
        su = [s_ for s_ in us if lo_ok(s_["lo_exact"]) and hi_ok(s_["hi_exact"])]
        require(su and arb(cs[0]["lo_exact"]).contains(arb(c_switch)), "a u-step contains c_switch^2 and the c-phase "
                                                                        "starts at c_switch")
        ctx.prec = 80
        Zsw, _ = z_point(arb(c_switch), [arb(v) for v in cs[0]["z_mid"]], "c")
        ctx.prec = 200
        for s_ in (su[-1], cs[0]):
            Kb = [IV(v) for v in s_["K_iv"]]
            require(all(Kb[k].contains(Zsw[k]) for k in range(NZ)), "branch identity at the u-c switch")
        require(seen == {m: 1 for m in (gaps or {})}, "each gap of the quick run occurs exactly once")
        if Xbox is not None:
            Zl = [arb(v) for v in steps[-1]["Zhi_box"]]
            require(all(Xbox[k].contains(Zl[k]) for k in range(NZ)), "branch identity with the R6 Krawczyk box")
        return n
    finally:
        ctx.prec = old


def switch_link(steps, c_R, Zsw):
    """As quadrature_three_component.switch_link: the point root Zsw = (R, q, a, p) at c = c_R lies in the box of the
    c-step ending at c_R and, mapped to the R-mode unknowns (q, a, p, c_R), in the box of an R-step whose parameter
    interval contains the whole enclosure Zsw[0] of R(c_R). Returns the index of that R-step."""
    old = ctx.prec
    ctx.prec = 200
    try:
        cs = [s_ for s_ in steps if s_["mode"] == "c"]
        rs = [s_ for s_ in steps if s_["mode"] == "R"]
        ce = arb(c_R)
        last = cs[-1]
        require(arb(last["hi_exact"]).contains(ce), "the last c-step ends at c_R")
        Kc = [IV(v) for v in last["K_iv"]]
        require(all(Kc[k].contains(Zsw[k]) for k in range(NZ)), "the switch root lies in the box of the last c-step")
        mapped = [Zsw[1], Zsw[2], Zsw[3], ce]
        for i, s_ in enumerate(rs):
            if interval_contains([s_["lo_iv"][1], s_["hi_iv"][0]], Zsw[0]):
                KR = [IV(v) for v in s_["K_iv"]]
                require(all(KR[k].contains(mapped[k]) for k in range(NZ)),
                        "the switch root lies in the box of the R-step that contains R(c_R)")
                return i
        raise CertError("no R-step contains the whole enclosure of R(c_R)")
    finally:
        ctx.prec = old


# --- driver ----------------------------------------------------------------------------------------
SNAP_REL = 1e-9    # a trial width within this relative distance of the rest of the chunk is set to the rest, and the
                   # trial ends at the chunk end itself (ph = end). Otherwise a last full-width step can stop ~1 ulp
                   # short of the double hi, leaving a rest too small for the steps at the current precision (quick run
                   # of d4644655, chunk 4, 2026-12-02), or end on a ball around hi when par is no longer a point.


def chunk_worker(task):
    """Continuation over one chunk [lo, hi] (exact doubles) of one phase, in a separate process (as in the
    three-component driver). Every step of a conditional chunk is conditional (root = upper bound of R6)."""
    k, mode, lo, hi, guess, root_up, logpath = task
    ctx.prec = 80
    par, end = arb(lo), arb(hi)
    root = None if root_up is None else arb(root_up)
    w = min(w_model(mode, lo), w_cap(mode, lo))
    steps, fails = [], 0
    hint, nfail_row = None, 0
    t0 = time.perf_counter()
    # the seed at lo, from the nearest point (par0, z0) of the seed path of main (a numerical guess only: the first
    # step solves its center again by z_point)
    par0, z0 = guess
    fb0 = SEED_COUNT["fallback"]                       # the pool reuses processes: count this chunk's fallback only
    try:
        zg = [arb(x) for x in (z0 if par0 == lo else _seed(lo, z0, mode))]
    except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
        return {"k": k, "ok": False, "steps": [], "fails": 0, "time": time.perf_counter() - t0,
                "msg": f"seed at {lo!r}: {e}"}
    jl = open(logpath + ".jsonl", "w")
    with open(logpath, "w") as fh:
        fh.write(f"seed {mode} at {lo!r} from the path point {par0!r}: {time.perf_counter() - t0:.1f} s, "
                 f"fallback to z_point {SEED_COUNT['fallback'] - fb0}\n")
        fh.flush()                                     # visible during the first step (review of b6615b3a, 2.3)
        while par < end:
            rem = _f_up(end - par)
            if w >= rem * (1 - SNAP_REL):
                w, ph = rem, end               # to the chunk end itself: no rounding sliver after a last full step
            else:
                ph = par + arb(w)
                if ph > end:
                    ph = end
            try:
                info = step(par, ph, zg, mode, g0_root=root, hint=hint)
            except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                fh.write(f"fail {mode} [{float(par):.9e}, +{w:.2e}]: {e}\n")
                fh.flush()
                fails += 1
                nfail_row += 1
                if nfail_row >= 2:
                    hint = None                # after two failures in a row, try the u-Hermite argument again
                w /= 2
                if w < 1e-11:
                    jl.close()
                    return {"k": k, "ok": False, "steps": steps, "fails": fails, "time": time.perf_counter() - t0,
                            "msg": f"step size below 1e-11 at {float(par):.9e}"}
                continue
            if steps and not box_contains(info["K_iv"], [arb(v) for v in steps[-1]["Zhi_box"]]):
                jl.close()
                return {"k": k, "ok": False, "steps": steps, "fails": fails, "time": time.perf_counter() - t0,
                        "msg": f"branch identity fails at {steps[-1]['hi_exact']}"}
            info["chunk"], info["index"] = k, len(steps)
            steps.append(info)
            jl.write(json.dumps(info, allow_nan=False) + "\n")
            jl.flush()
            fh.write(f"ok {mode} [{info['lo']:.9e}, {info['hi']:.9e}] R [{info['R_lo']:.6f}, {info['R_hi']:.6f}] "
                     f"{info['inner']} boxes {info['boxes']} {info['time']:.1f}s\n")
            fh.flush()
            par = ph
            hw = (info["hi"] - info["lo"]) / 2
            zg = [arb(info["z_mid"][j] + info["D_mid"][j] * hw) for j in range(NZ)]
            hint, nfail_row = info["inner"], 0
            w = min(w * 1.25, w_cap(mode, float(ph.upper())))
    jl.close()
    ok = bool(par >= end) and par == end
    return {"k": k, "ok": ok, "steps": steps, "fails": fails, "time": time.perf_counter() - t0,
            "msg": "" if ok else "did not reach the end"}


def w_model(mode, par):
    """Modelled step width at the parameter value par (see W_U, W_C, W_R)."""
    if mode == "u":
        return W_U
    tab = W_C if mode == "c" else W_R
    if par <= tab[0][0]:
        return tab[0][1]
    for (x0, w0), (x1, w1) in zip(tab[:-1], tab[1:]):
        if par <= x1:
            t = (par - x0) / (x1 - x0)
            return math.exp(math.log(w0) + t * (math.log(w1) - math.log(w0)))
    return tab[-1][1]


def w_cap(mode, par):
    """Largest trial width at the parameter value par (see W_CAP)."""
    for x, w in W_CAP[mode]:
        if par <= x:
            return w
    return W_CAP[mode][-1][1]


def t_model(mode, par):
    """Modelled time of one step (seconds) at the parameter value par (see T_U, T_C, T_R; linear interpolation)."""
    tab = {"u": T_U, "c": T_C, "R": T_R}[mode]
    if par <= tab[0][0]:
        return tab[0][1]
    for (x0, t0), (x1, t1) in zip(tab[:-1], tab[1:]):
        if par <= x1:
            return t0 + (par - x0) / (x1 - x0) * (t1 - t0)
    return tab[-1][1]


def model_totals(lo, hi, mode, m=4000):
    """Modelled numbers of steps and of worker-seconds on [lo, hi]."""
    st = sec = 0.0
    for j in range(m):
        x0, x1 = lo + (hi - lo) * j / m, lo + (hi - lo) * (j + 1) / m
        d = (x1 - x0) / min(w_model(mode, (x0 + x1) / 2), w_cap(mode, (x0 + x1) / 2))
        st += d
        sec += d * t_model(mode, (x0 + x1) / 2)
    return st, sec


def chunk_estimate(lo, hi, mode, m=200):
    """Execution estimate of one chunk for the plan printout (review of ba613e4c, F1): the continuous step density of
    model_totals is right for placing the chunk edges, but a nonempty chunk runs at least one whole step, whose cost
    does not shrink with the length of the interval. Returns (steps, seconds): the modelled number of steps rounded up
    to an integer (at least one; a relative tolerance absorbs roundoff near integers) and that number times the mean
    modelled step time on the chunk."""
    st, sec = model_totals(lo, hi, mode, m)
    t_mean = sec / st if st > 0 else t_model(mode, lo)
    n = max(1, math.ceil(st * (1 - 1e-9)))
    return n, n * t_mean


def cost_edges(lo, hi, n, mode, m=4000):
    """n chunks of [lo, hi] with equal modelled time (steps times the modelled step time), and the modelled number
    of steps for the whole interval."""
    xs = [lo + (hi - lo) * j / m for j in range(m + 1)]
    xs[-1] = hi
    cum = [0.0]
    for x0, x1 in zip(xs[:-1], xs[1:]):
        xm = (x0 + x1) / 2
        cum.append(cum[-1] + (x1 - x0) / min(w_model(mode, xm), w_cap(mode, xm)) * t_model(mode, xm))
    edges, j = [lo], 0
    for c in range(1, n):
        target = cum[-1] * c / n
        while cum[j + 1] < target:
            j += 1
        edges.append(xs[j] + (xs[j + 1] - xs[j]) * (target - cum[j]) / (cum[j + 1] - cum[j]))
    edges.append(hi)
    if not all(x0 < x1 for x0, x1 in zip(edges[:-1], edges[1:])):
        raise ValueError(f"chunk edges not strictly increasing on [{lo!r}, {hi!r}] with {n} chunks")
    return edges, model_totals(lo, hi, mode, m)[0]


GUESS_PREC = 53                        # working precision of the seed solves (z_guess)
GUESS_TOL = 2.0 ** -30                 # their Newton stopping test on the step


def z_guess(par, zguess, mode):
    """Floating-point root of the mode at the parameter value par (a float), for seeds only: Newton at GUESS_PREC
    bits on the unvalidated system (the integrals at their default tolerance), no Krawczyk test. Raises RuntimeError
    if Newton does not converge or the root is outside the domain. Its result is never used as an enclosure: every
    seed is solved again by z_point (Newton at 80 bits and the Krawczyk test) where a step uses it."""
    old = ctx.prec
    ctx.prec = GUESS_PREC
    try:
        z = [arb(float(x)) for x in zguess]
        for _ in range(40):
            m = mixz(mode, arb(par), z, validated=False)
            st = mv(inv(mid(J_mat(m, mode))), E_vec(m))
            z = [arb((z[k] - st[k]).mid()) for k in range(NZ)]
            if max(abs(float(s.mid())) for s in st) < GUESS_TOL:
                break
        else:
            raise RuntimeError(f"seed Newton did not converge at {mode} = {par!r}")
        out = [float(x) for x in z]
    finally:
        ctx.prec = old
    if not all(math.isfinite(x) for x in out) or not _admissible(full(mode, arb(par), out)):
        raise RuntimeError(f"seed outside the domain at {mode} = {par!r}")
    return out


SEED_COUNT = {"fallback": 0, "retry": 0}  # in this process: z_point fallbacks of _seed, retries of _march (review F2)
SEED_ERRORS = (RuntimeError, ZeroDivisionError, ValueError)


def _seed(par, zguess, mode):
    """z_guess, or, if it fails, the midpoint of the validated point solve (z_point) from the same guess."""
    try:
        return z_guess(par, zguess, mode)
    except SEED_ERRORS:
        SEED_COUNT["fallback"] += 1
        Z, _ = z_point(arb(par), [arb(float(x)) for x in zguess], mode)
        return [float(x.mid()) for x in Z]


def _march(mode, start, z0, end, h):
    """Seed path: the points (par, z) with par = start + (end - start) j / n, j = 0..n, n = ceil(|end - start| / h)
    (the last one exactly end), z by _seed from the secant prediction of the two previous points (from z0 at the
    first one); if both seed solvers fail from the prediction, once more from the previous point itself (the former
    starting guess; review of 12920828, F2). The path is computed once and reused for every chunk start (_nearest)."""
    path = [(start, [float(x) for x in z0])]
    if end != start:
        n = max(1, math.ceil(abs(end - start) / h))
        for j in range(1, n + 1):
            p = start + (end - start) * j / n if j < n else end
            p1, z1 = path[-1]
            if len(path) > 1:
                p2, z2 = path[-2]
                zg = [a + (a - b) * (p - p1) / (p1 - p2) for a, b in zip(z1, z2)]
            else:
                zg = z1
            try:
                zp = _seed(p, zg, mode)
            except SEED_ERRORS:
                if zg is z1:
                    raise
                SEED_COUNT["retry"] += 1
                zp = _seed(p, z1, mode)
            path.append((p, zp))
    return path


def _nearest(path, e):
    """The point of the path nearest to e: the seed of a chunk starting at e (solved at e by the chunk itself)."""
    return min(path, key=lambda pz: abs(pz[0] - e))


def _guesses(mode, edges, z0, start, h):
    """Floating-point guesses of the unknowns of the mode at the given parameter values, by seed paths from z0 at
    start through the values in order (kept for runs/diagnostics_20261201/survey_three_ring.py)."""
    out, z, prev = [], [float(x) for x in z0], start
    for e in edges:
        z = _march(mode, prev, z, e, h)[-1][1] if e != prev else _seed(e, z, mode)
        out.append(z)
        prev = e
    return out


PLANNED = "plan printed"


def main(quick=False, c_switch=0.1, c_R=1.1, workers=12, n_chunks=48, tag="", plan_only=False):
    import multiprocessing as mp
    if not (isinstance(workers, int) and workers >= 1 and isinstance(n_chunks, int) and n_chunks >= 3
            and isinstance(c_switch, float) and 0 < c_switch <= C_SWITCH_MAX
            and isinstance(c_R, float) and C_R_RANGE[0] <= c_R <= C_R_RANGE[1]):
        raise ValueError(f"invalid options: workers {workers!r}, n_chunks {n_chunks!r}, c_switch {c_switch!r}, c_R {c_R!r}")
    # quick run (review of 8f5a1392, third survey): u in [0, QUICK_U] and [c_switch^2 - QUICK_U, c_switch^2], c in
    # [c_switch, c_switch + QUICK_C] and [c_R - QUICK_C, c_R], R in [R(c_R), R(c_R) + QUICK_R]; the u- and c-ranges
    # in between are left out. Every mode, the start at R5 and both switches at the parameter values of the full run
    u_end_f = c_switch * c_switch                       # float for the layout; u_end below is its upper bound
    gaps = ({"u": (QUICK_U, None), "c": (c_switch + QUICK_C, c_R - QUICK_C)} if quick else None)
    if quick and not (2 * QUICK_U < u_end_f and gaps["c"][0] < gaps["c"][1]):
        raise ValueError(f"quick run: c_switch too small for the u-pieces of {QUICK_U} or the c-pieces of {QUICK_C}")

    def u_pieces(n_u, u_end):
        if quick:
            gaps["u"] = (QUICK_U, float(u_end) - QUICK_U)
            return [(0.0, QUICK_U), (gaps["u"][1], u_end)]
        e, _ = cost_edges(0.0, u_end, n_u, "u")
        return [(e[j], e[j + 1]) for j in range(n_u)]

    def c_pieces(n_c):
        if quick:
            return [(c_switch, gaps["c"][0]), (gaps["c"][1], c_R)]
        e, _ = cost_edges(c_switch, c_R, n_c, "c")
        return [(e[j], e[j + 1]) for j in range(n_c)]
    name = "quadrature_three_ring" + ("_quick" if quick else "") + ("_plan" if plan_only else "") + tag
    pre = read_prerequisite("quadrature_three_component.txt")
    run = RunLog(name, ["quadrature_three_ring.py", "quadrature_three_component.py", "quadrature_two_ring.py",
                        "quadrature_two_point.py", "five_point_continuation.py", "kkt_arb.py",
                        "normal_form_enclosures_quadrature.py", "certio.py"], 80,
                 extra={"workers": workers, "prerequisite_R5": prerequisite_meta(pre),
                        "controls": {"c_switch": c_switch, "c_R": c_R, "n_chunks": n_chunks, "quick": quick,
                                     "W_U": W_U, "W_C": W_C, "W_R": W_R, "W_CAP": {k: [list(e) for e in v] for k, v in
                                                                                    W_CAP.items()},
                                     "T_U": T_U, "T_C": T_C, "T_R": T_R, "SCAN_WMAX": SCAN_WMAX}})
    ok = planned = False
    summary = {}

    def layout_counts(u_end, R_start, R_cond):
        cu, su = model_totals(0.0, u_end, "u")
        cc, sc = model_totals(c_switch, c_R, "c")
        if quick:
            cu = 2 * model_totals(0.0, QUICK_U, "u")[0]
            cc = sum(model_totals(lo, hi, "c")[0] for lo, hi in ((c_switch, gaps["c"][0]), (gaps["c"][1], c_R)))
        cr, sr = model_totals(R_start, R_cond, "R")
        if quick:
            return 1, 1, 1, cu, cc, cr
        tot = su + sc + sr
        run.say(f"modelled unconditional worker-hours (no conditional chunk, initialization, guesses or failed trials) "
                f"{su / 3600:.0f} + {sc / 3600:.0f} + {sr / 3600:.0f} = {tot / 3600:.0f}")
        # chunks allocated in proportion to the modelled time of each phase; one chunk reserved for each remaining
        # phase, so that the counts are positive and sum to n_chunks (review of c49689c9, R1)
        n_u = min(n_chunks - 2, max(1, round(n_chunks * su / tot)))
        n_c = min(n_chunks - n_u - 1, max(1, round(n_chunks * sc / tot)))
        n_r = n_chunks - n_u - n_c
        require(min(n_u, n_c, n_r) >= 1 and n_u + n_c + n_r == n_chunks, "chunk allocation")
        return n_u, n_c, n_r, cu, cc, cr

    try:
        T0 = time.perf_counter()
        ctx.prec = 80
        u_end = _f_up(arb(c_switch) ** 2)
        if plan_only:
            # approximate layout only (reviews of 58218a0f, 6.C, and e97c3e1f, F3): no solve, no R6 test; R(c_R) from
            # the normal form of R5 (c^2 ~ 3.739 (R - R5)) and R6 from its floating-point value. Nothing is certified
            R_start = float(Z_R5[0]) + c_R * c_R / 3.739
            R_cond = R_start + QUICK_R if quick else _f_up(float(R6_GUESS) - 1e-4)
            n_u, n_c, n_r, cu, cc, cr = layout_counts(u_end, R_start, R_cond)
            r_edges, _ = cost_edges(R_start, R_cond, n_r, "R")
            layout = ([("u", lo, hi) for lo, hi in u_pieces(n_u, u_end)]
                      + [("c", lo, hi) for lo, hi in c_pieces(n_c)]
                      + [("R", r_edges[j], r_edges[j + 1]) for j in range(n_r)]
                      + ([] if quick else [("R", R_cond, float(R6_GUESS) + 1e-4)]))
            run.say((f"APPROXIMATE plan of the quick run (partial range, u-gap [{gaps['u'][0]}, {gaps['u'][1]}], "
                     f"c-gap [{gaps['c'][0]}, {gaps['c'][1]}]" if quick else
                     f"APPROXIMATE plan (R(c_R) ~ {R_start:.4f}, R6 ~ {R6_GUESS}") + f", not certified): modelled steps "
                    f"{cu:.0f} + {cc:.0f} + {cr:.0f}; {len(layout)} chunks on {workers} workers"
                    + ("" if quick else " (the last one conditional)"))
            for k, (mode, lo, hi) in enumerate(layout):
                st_k, sec_k = chunk_estimate(lo, hi, mode)
                run.say(f"  chunk {k:3d} {mode} [{lo!r}, {hi!r}] estimated steps {st_k}, {sec_k / 3600:.1f} h, "
                        f"first trial {min(w_model(mode, lo), w_cap(mode, lo)):.1e}")
            planned = True
            raise CertError("plan only (--plan): approximate layout, no steps were run")
        # the start: at u = 0 the system is the R5 system of the three-component certificate (E1..E3 and H = 0); its
        # root is unique in the point Krawczyk box Zs, so it is the certified (R5, q, a, p0) if these lie in Zs
        Zs, _ = z_point(arb(0), [arb(x) for x in Z_R5], "u")
        run.say(f"u = 0: R = {Zs[0].str(20)}, q = {Zs[1].str(15)}, a = {Zs[2].str(18)}, p = {Zs[3].str(18)} "
                "(the three-component input at R5)")
        if pre is not None or not quick:
            c = check_prerequisite(pre, "quadrature_three_component", ("R5", "q_R5", "a_R5", "p0_R5"))
            require(Zs[0].contains(c["R5"]) and Zs[1].contains(c["q_R5"]) and Zs[2].contains(c["a_R5"])
                    and Zs[3].contains(c["p0_R5"]), "the start at u = 0 is the certified R5")
            run.say("  contains the certified R5, q(R5), a(R5), p0(R5)")

        # the switches: the root at c_switch (u to c) and at c_R (c to R), validated point solves seeded by the seed
        # paths in u and c (53-bit Newton, numerical guesses only); the paths also give the seeds of the chunks
        t_seed = time.perf_counter()
        z0 = [float(x.mid()) for x in Zs]
        u_path = _march("u", 0.0, z0, u_end, 0.002)
        Zsw1, _ = z_point(arb(c_switch), u_path[-1][1], "c")
        c_path = _march("c", c_switch, [float(x.mid()) for x in Zsw1], c_R, 0.02)
        Zsw2, _ = z_point(arb(c_R), c_path[-1][1], "c")
        c_path[-1] = (c_R, [float(x.mid()) for x in Zsw2])
        run.say(f"switch roots: seed paths of {len(u_path) - 1} u- and {len(c_path) - 1} c-points and two validated "
                f"point solves, {time.perf_counter() - t_seed:.0f} s (fallbacks to z_point {SEED_COUNT['fallback']}, "
                f"retries from the previous point {SEED_COUNT['retry']})")
        R_start = _f_down(Zsw2[0].lower())               # the R-phase starts at or below R(c_R)
        zR0 = [float(Zsw2[1].mid()), float(Zsw2[2].mid()), float(Zsw2[3].mid()), c_R]

        root_up = Xbox = None
        if quick:
            R_cond = R_end = R_start + QUICK_R
        else:
            # R6: unique root of G0 = g(0) along the branch in R, with G0 < 0 before and > 0 after
            Rstar, zs = R6_candidate(arb(R6_GUESS), [arb(x) for x in Z6_GUESS])
            run.say(f"R6 candidate: R* = {Rstar.str(18)}, q = {zs[0].str(12)}, a = {zs[1].str(12)}, p = {zs[2].str(12)}, "
                    f"c = {zs[3].str(12)}")
            rw = None
            for r in R6_RADII:
                try:
                    proved, KXr, dGX, bbX, H = R6_krawczyk(Rstar, r, zs)
                except (StepFail, ZeroDivisionError, RuntimeError, ValueError) as e:
                    run.say(f"  Krawczyk on G0, r = {r:.0e}: error {e}")
                    continue
                run.say(f"  Krawczyk on G0, r = {r:.0e}: {proved}, G0'(X) in [{float(dGX.lower()):.6f}, {float(dGX.upper()):.6f}]")
                if proved:
                    rw, Xbox = r, bbX["K"]
                    require(H < 0, "g''(0) < 0 on the Krawczyk ball (the new mass appears at the origin)")
                    break
            require(rw is not None, "R6 Krawczyk test failed for all radii")
            X = arb(Rstar, rw)
            Gl, _, Zl = G0_point(arb(X.lower()), zs)
            Gr, _, Zr = G0_point(arb(X.upper()), zs)
            require(all(Xbox[k].contains(Zl[k]) and Xbox[k].contains(Zr[k]) for k in range(NZ)),
                    "the end-point solutions of the sign checks are on the branch of the Krawczyk box")
            require(Gl < 0 and Gr > 0, "G0 signs at the ends of the Krawczyk ball")
            run.say(f"  G0(R* - r) = {Gl.str(5)} < 0, G0(R* + r) = {Gr.str(5)} > 0: R6 is the unique root of G0 in X")
            ctx.prec = 128
            R128, zs128 = R6_candidate(Rstar, zs)
            proved = False
            for k in (95, 90, 80):
                try:
                    proved, K6, _, bb6, H6 = R6_krawczyk(R128, arb(2) ** -k, zs128)
                except (StepFail, ZeroDivisionError, RuntimeError, ValueError):
                    proved = False
                if proved:
                    break
            require(proved, "128-bit Krawczyk test for R6")
            require(K6.lower() > X.lower() and K6.upper() < X.upper(), "128-bit enclosure inside X")
            require(bb6["pb"].contains(K6), "128-bit branch window contains the R6 enclosure")
            require(all(Xbox[k].contains(bb6["K"][k]) for k in range(NZ)), "128-bit branch box inside the 80-bit Krawczyk box")
            require(H6 < 0, "g''(0) < 0 on the 128-bit ball")
            # q, a, p, c at R6: the branch box on the 128-bit window encloses them for every R in it, hence at R6
            run.say(f"R6 in {K6.str(30, radius=True)}  (total SNR {10 * math.log10(float(K6) ** 2 / 2):.4f} dB)")
            for nm, k in (("q", 0), ("a", 1), ("p", 2), ("c", 3)):
                run.say(f"{nm}(R6) in {bb6['K'][k].str(25, radius=True)}")
            run.say(f"g''(0) at R6 in {H6.str(8, radius=True)} < 0")
            summary.update(R6=K6.str(30, radius=True), q_R6=bb6["K"][0].str(25, radius=True),
                           a_R6=bb6["K"][1].str(25, radius=True), p_R6=bb6["K"][2].str(25, radius=True),
                           c_R6=bb6["K"][3].str(25, radius=True))
            ctx.prec = 80
            # the conditional steps use g(0) <= 0, which holds only inside X (uniqueness of the root of G0 in X and
            # G0(X.lower) < 0): they start inside X, below R6, and end inside X, above it
            R_cond = _f_up(X.lower())
            root_up = _f_up(K6.upper())
            require(R_start < R_cond and arb(R_cond) < arb(K6.lower()) and arb(root_up) <= arb(X.upper()),
                    "R(c_R) < R_cond < R6 <= R_end inside X")
            R_end = root_up
            summary.update(X=X.str(30, radius=True), Xbox=[exact_interval(x) for x in Xbox], R_cond=R_cond,
                           root_up=root_up)

        n_u, n_c, n_r, cu, cc, cr = layout_counts(u_end, R_start, R_cond)
        up = u_pieces(n_u, u_end)
        n_u = len(up)
        cp = c_pieces(n_c)
        n_c = len(cp)
        r_edges, _ = cost_edges(R_start, R_cond, n_r, "R")
        run.say(f"u-phase: u in [0, {u_end!r}] in {n_u} chunks; c-phase: c in [{c_switch}, {c_R}] in {n_c} chunks"
                + (f" (quick run: u-gap [{gaps['u'][0]}, {gaps['u'][1]}] and c-gap [{gaps['c'][0]}, {gaps['c'][1]}] "
                   "left out)" if quick else "") + "; "
                f"R-phase: R in [{R_start!r}, {R_cond!r}] in {n_r} chunks"
                + ("" if quick else f", conditional [{R_cond!r}, {R_end!r}]")
                + f"; modelled steps {cu:.0f} + {cc:.0f} + {cr:.0f} (equal cost per chunk)")
        # seeds of the chunks: the nearest point of the seed path of the phase (u and c from the switch marches, R from
        # a march from R(c_R) to the last R-chunk start), solved at the chunk start by the chunk itself (in parallel).
        # Seeds only: every chunk is still proved by its steps
        t_seed = time.perf_counter()
        r_starts = r_edges[:-1] + ([] if quick else [R_cond])
        r_path = _march("R", float(Zsw2[0].mid()), zR0, max(r_starts), 0.01)
        run.say(f"R seed path: {len(r_path) - 1} points, {time.perf_counter() - t_seed:.0f} s (fallbacks and retries so "
                f"far {SEED_COUNT['fallback']} and {SEED_COUNT['retry']})")
        gu = [_nearest(u_path, lo) for lo, _ in up]
        gc = [_nearest(c_path, lo) for lo, _ in cp]
        gr = [_nearest(r_path, lo) for lo in r_starts]
        tasks = []
        for j, (lo, hi) in enumerate(up):
            tasks.append((len(tasks), "u", lo, hi, gu[j], None, f"{name}_chunk{len(tasks):03d}.partial.log"))
        for j, (lo, hi) in enumerate(cp):
            tasks.append((len(tasks), "c", lo, hi, gc[j], None, f"{name}_chunk{len(tasks):03d}.partial.log"))
        for j in range(n_r):
            tasks.append((len(tasks), "R", r_edges[j], r_edges[j + 1], gr[j], None, f"{name}_chunk{len(tasks):03d}.partial.log"))
        if not quick:
            tasks.append((len(tasks), "R", R_cond, R_end, gr[n_r], root_up, f"{name}_chunk{len(tasks):03d}.partial.log"))
        here = os.path.dirname(os.path.abspath(__file__))
        tasks = [t[:-1] + (os.path.join(here, t[-1]),) for t in tasks]
        run.say(f"{len(tasks)} chunks on {workers} workers")
        summary.update(c_switch=c_switch, c_R=c_R, gaps=gaps, n_u=n_u, n_c=n_c, n_r=n_r, u_end=u_end, R_start=R_start,
                       R_cond=R_cond, R_end=R_end)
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
        # coverage: the u-chunks tile [0, u_end] (u = 0 is R5), the c-chunks [c_switch, c_R], the R-chunks
        # [R_start, R_cond] and the conditional range; the phases overlap at the switches and are linked by
        # identity_checks (u to c) and switch_link (c to R)
        require(all(t[1] == "u" for t in tasks[:n_u]) and all(t[1] == "c" for t in tasks[n_u:n_u + n_c])
                and all(t[1] == "R" for t in tasks[n_u + n_c:]), "chunk modes")
        require(tasks[0][2] == 0.0 and tasks[n_u - 1][3] == u_end, "the u-phase covers [0, u_end] (u = 0 is R5)")
        require(tasks[n_u][2] == c_switch and tasks[n_u + n_c - 1][3] == c_R, "the c-phase covers [c_switch, c_R]")
        require(tasks[n_u + n_c][2] == R_start and arb(R_start) <= Zsw2[0].lower(), "the R-phase starts at or below R(c_R)")
        for j in list(range(n_u - 1)) + list(range(n_u, n_u + n_c - 1)) + list(range(n_u + n_c, len(tasks) - 1)):
            if quick and j in (0, n_u):
                g = gaps["u" if j == 0 else "c"]
                require(tasks[j][3] == g[0] and tasks[j + 1][2] == g[1], "the gaps of the quick run")
                continue
            require(tasks[j][3] == tasks[j + 1][2], f"gap between chunks {j} and {j + 1}")
        nlink = identity_checks(run.steps, c_switch, Xbox, Z0=Zs, gaps=gaps)
        isw = switch_link(run.steps, c_R, Zsw2)
        run.say(f"branch identity: the start at R5, {nlink - 1} shared end points, the u-c switch, the c-R switch "
                f"(R-step {isw})" + ("" if quick else ", the R6 box"))
        if quick:
            run.say(f"\nquick run (partial range): three rings satisfy KKT for every u in [0, {gaps['u'][0]}] and "
                    f"[{gaps['u'][1]}, {u_end!r}], c in [{c_switch}, {gaps['c'][0]}] and [{gaps['c'][1]}, {c_R}] (not in "
                    f"between) and R in [{R_start!r}, {R_cond!r}]")
        else:
            unc = [s_ for s_ in run.steps if s_["claim"] == "all parameters in the ball"]
            ctx.prec = 200
            reach = bool(unc) and (arb(unc[-1]["hi_exact"]).contains(arb(R_cond)) or arb(unc[-1]["hi_exact"]) > arb(R_cond))
            ctx.prec = 80
            require(reach, "the unconditional steps reach R_cond")
            run.say(f"\ncertified: the input {{ring c, ring a, ring R}} satisfies KKT for every u = c^2 in [0, {u_end!r}], "
                    f"c in [{c_switch}, {c_R}] (R from R5 to R(c_R)) and R in [{R_start!r}, {R_end!r}] (conditional, i.e. "
                    f"only up to R6, beyond {R_cond!r}); steps {len(run.steps)}, {time.perf_counter() - T0:.0f} s")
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

    def cswitch(x):
        v = float(x)
        if not (math.isfinite(v) and 0 < v <= C_SWITCH_MAX):
            raise argparse.ArgumentTypeError(f"must be in (0, {C_SWITCH_MAX}]")
        return v

    def cr(x):
        v = float(x)
        if not (math.isfinite(v) and C_R_RANGE[0] <= v <= C_R_RANGE[1]):
            raise argparse.ArgumentTypeError(f"must be in [{C_R_RANGE[0]}, {C_R_RANGE[1]}]")
        return v

    ap = argparse.ArgumentParser(prog="quadrature_three_ring.py", allow_abbrev=False,
                                 description="Validated continuation of the CAID {ring c, ring a, ring R} from R5 to R6.")
    ap.add_argument("--quick", action="store_true",
                    help=f"short test run at the switches of the full run: u in [0, {QUICK_U}] and [c_switch^2 - "
                         f"{QUICK_U}, c_switch^2], c in [c_switch, c_switch + {QUICK_C}] and [c_R - {QUICK_C}, c_R], R in "
                         f"[R(c_R), R(c_R) + {QUICK_R}] (use with --workers 5)")
    ap.add_argument("--plan", action="store_true",
                    help="print an approximate chunk layout (floating-point R6, no solves) and stop (files named "
                         "_plan, status INCOMPLETE, exit 0)")
    ap.add_argument("--workers", type=pos_int(1), default=12, help="worker processes (default 12)")
    ap.add_argument("--chunks", type=pos_int(3), default=48,
                    help="chunks of the three unconditional phases (default 48, at least 3); the full run adds the "
                         "conditional one")
    ap.add_argument("--cswitch", type=cswitch, default=0.1, help=f"c of the switch from u to c (default 0.1, at most "
                                                                  f"{C_SWITCH_MAX})")
    ap.add_argument("--cr", type=cr, default=1.1, help=f"c of the switch from c to R (default 1.1, in {C_R_RANGE})")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = _cli()
    r = main(quick=a.quick, workers=a.workers, n_chunks=a.chunks, c_switch=a.cswitch, c_R=a.cr, plan_only=a.plan)
    sys.exit(0 if (r is True or r == PLANNED) else 1)
