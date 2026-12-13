"""Rigorous (Arb ball arithmetic) KKT quantities for the amplitude-constrained AWGN channel.

Channel Y = X + Z, Z ~ N(0,1), |X| <= A, discrete input P = sum_j p_j delta(x - x_j).
All functions return arb balls that contain the exact value; the support points, the
probabilities and A may themselves be balls (then the result is valid for every value
in them).

    i(x)   = D(N(x,1) || f_Y) = -int phi(t) log f_Y(x+t) dt - h(Z)
    g(x)   = i(x) - C,  C = sum_j p_j i(x_j)
    g'(x)  = x - int phi(t) m(x+t) dt,        m(y) = E[X | Y=y]
    g''(x) = 1 - int phi(t) v(x+t) dt,        v(y) = Var(X | Y=y)  in [0, A^2]

    g''''(x) = -int (t^2 - 1) phi(t) v(x+t) dt

The last three identities follow from (log f_Y)' = m - y and (log f_Y)'' = v - 1 by integrating
by parts. They give the global bounds |g''| <= max(1, A^2 - 1) and |g'''| <= 2 A^3 used in
the branch-and-bound. The integrals are computed on t in [-L, L] with acb.integral, and the
Gaussian tails are added as explicit error balls.
"""
from flint import arb, acb, ctx

import math


def integrate(f, a, b, **kw):
    """acb.integral, with an indeterminate (NaN) result replaced by [0 +- inf]."""
    v = acb.integral(f, a, b, **kw).real
    if not arb(v.mid()).is_finite():
        # Arb returns an indeterminate ball (NaN midpoint) when it cannot enclose the integral, e.g. on wide
        # parameter balls. NaN must never reach a sign test (review R01): replace it by the whole real line,
        # on which every comparison fails, upper() is +inf and a maximum selects it.
        return arb(0, float("inf"))
    return v


def is_usable(v):
    """True if v is a finite ball (finite midpoint and radius): only such values may serve as bounds."""
    return arb(v).is_finite()


def L_default():
    """Half-width of the t-window such that the Gaussian tail is below 2^-prec."""
    return math.ceil(math.sqrt(2 * math.log(2) * ctx.prec)) + 2


def _phi_c():
    return 1 / (2 * arb.pi()).sqrt()


def _Q(L):
    return (arb(L) / arb(2).sqrt()).erfc() / 2


def _pdf(L):
    return _phi_c() * (-arb(L) ** 2 / 2).exp()


def _ball(c, r):
    """Ball with midpoint c and radius r (arb)."""
    return arb(c) + arb(0, r.abs_upper() if isinstance(r, arb) else r)


class GaussMix:
    """f_Y for a discrete input; xs, ps lists of arb (balls allowed)."""

    def __init__(self, xs, ps, A, L=None, rel_tol=None, outer=True):
        """Contract: the results enclose the exact quantity for every feasible realization of the
        (possibly correlated) parameter balls, i.e. probabilities >= 0 summing to 1 and support
        points in [-A, A]; with outer=True the realizations also have xs[0] = -A and xs[-1] = +A
        (used only in the tail bounds). Evaluation points must satisfy |x| <= A.
        The integration window needs L >= 2 (the tails of the fourth and fifth derivatives
        assume L > 1 and L > sqrt(3))."""
        if len(xs) != len(ps) or len(xs) == 0:
            raise ValueError("xs and ps must have the same, nonzero length")
        self.xs = [arb(x) for x in xs]
        self.outer = outer
        self.ps = [arb(p) for p in ps]
        self.A = arb(A)
        self.L = L_default() if L is None else L
        if not (self.L >= 2):
            raise ValueError("integration half-window L must be >= 2")
        Au = arb(self.A.abs_upper())
        for x, p in zip(self.xs, self.ps):
            if not x.is_finite() or not p.is_finite():
                raise ValueError("non-finite parameter")
            if arb(x.abs_lower()) > Au or p.upper() < 0:
                raise ValueError("infeasible input: support outside [-A, A] or negative probability")
        self.rel_tol = rel_tol
        self.h = (2 * arb.pi() * arb(1).exp()).log() / 2   # h(Z), nats
        self.c = _phi_c()

    # -- integrand pieces -------------------------------------------------
    def _e(self, y):
        return [acb(p) * (-(y - acb(x)) ** 2 / 2).exp() for x, p in zip(self.xs, self.ps)]

    def _int(self, f):
        L = self.L
        kw = {} if self.rel_tol is None else {"rel_tol": self.rel_tol}
        return integrate(f, -L, L, **kw)

    # -- tails ----------------------------------------------------------------
    def _tail_i(self):
        # 0 <= -log f_Y(y) <= c0 + (|y| + A)^2/2 and |y| <= |t| + A
        L, A = arb(self.L), self.A.abs_upper()
        A = arb(A)
        c0 = (2 * arb.pi()).log() / 2
        Q, p = _Q(L), _pdf(L)
        return 2 * (c0 * Q + (L * p + Q + 4 * A * p + 4 * A * A * Q) / 2)

    def _tail_bounded(self, M):
        return 2 * arb(M) * _Q(arb(self.L))

    # -- offsets ------------------------------------------------------------------
    # All integrands use the offsets O_j = x - x_j, so that y - x_j = t + O_j. Passing them
    # explicitly (offs=...) avoids the dependency between x and x_j when both are balls in the
    # same parameter (e.g., x = A and x_j = A gives O_j = 0 exactly). Shift-invariant forms:
    #   g'(x) = int phi(t) sum_j pi_j O_j dt,   v = sum pi_j O_j^2 - (sum pi_j O_j)^2.
    def _O(self, x, offs):
        if arb(arb(x).abs_lower()) > arb(self.A.abs_upper()):
            raise ValueError("evaluation point outside [-A, A]: the tail bounds do not apply")
        if offs is not None:
            if len(offs) != len(self.xs):
                raise ValueError("offsets must match the support length")
            return [acb(o) for o in offs]
        x = acb(x)
        return [x - acb(xj) for xj in self.xs]

    def _C(self, x):
        """Centered positions x_j - c, c = midpoint of x (an exact point). The posterior variance and
        the derivatives of the moments at fixed x do not depend on the center, and using an exact
        center keeps the width of the evaluation point x out of the moments."""
        c = arb(arb(x).mid())
        return [acb(xj - c) for xj in self.xs]

    # -- KKT quantities --------------------------------------------------------
    def i(self, x, offs=None):
        O = self._O(x, offs)
        P = [acb(p) for p in self.ps]
        c = acb(self.c)

        def f(t, analytic):
            s = sum(pj * (-(t + oj) ** 2 / 2).exp() for pj, oj in zip(P, O))
            return c * (-t * t / 2).exp() * (c * s).log(analytic=analytic)

        T = self._tail_i()
        return -self._int(f) - self.h + arb(0, T.abs_upper())

    def dg(self, x, offs=None):
        O = self._O(x, offs)
        P = [acb(p) for p in self.ps]
        c = acb(self.c)

        def f(t, analytic):
            S = num = 0
            for pj, oj in zip(P, O):
                pe = pj * (-(t + oj) ** 2 / 2).exp()
                S += pe
                num += pe * oj
            return c * (-t * t / 2).exp() * num / S

        # |sum pi_j O_j| <= 2A for |x| <= A
        T = self._tail_bounded(2 * arb(self.A.abs_upper()))
        return self._int(f) + arb(0, T.abs_upper())

    def d2g(self, x, offs=None):
        O = self._O(x, offs)
        X = self._C(x)
        P = [acb(p) for p in self.ps]
        c = acb(self.c)

        def f(t, analytic):
            S = m1 = m2 = 0
            for pj, oj, xj in zip(P, O, X):
                pe = pj * (-(t + oj) ** 2 / 2).exp()
                S += pe
                m1 += pe * xj
                m2 += pe * xj * xj
            m1 = m1 / S
            return c * (-t * t / 2).exp() * (m2 / S - m1 * m1)

        T = self._tail_bounded(arb(self.A.abs_upper()) ** 2)
        return 1 - self._int(f) + arb(0, T.abs_upper())

    def _v_integral(self, x, offs, weight):
        """int weight(t) phi(t) v(x+t) dt on [-L, L]."""
        O = self._O(x, offs)
        X = self._C(x)
        P = [acb(p) for p in self.ps]
        c = acb(self.c)

        def f(t, analytic):
            S = m1 = m2 = 0
            for pj, oj, xj in zip(P, O, X):
                pe = pj * (-(t + oj) ** 2 / 2).exp()
                S += pe
                m1 += pe * xj
                m2 += pe * xj * xj
            m1 = m1 / S
            return c * weight(t) * (-t * t / 2).exp() * (m2 / S - m1 * m1)

        return self._int(f)

    def di_dw(self, x, w):
        """d i(x) / d eps for the perturbation p -> p + eps*w (sum(w) = 0)."""
        if len(w) != len(self.xs):
            raise ValueError("direction vector must match the support length")
        x = acb(x)
        c = acb(self.c)
        wa = [acb(wi) for wi in w]

        def f(t, analytic):
            y = x + t
            e = [(-(y - acb(xj)) ** 2 / 2).exp() for xj in self.xs]
            s = sum(acb(p) * ei for p, ei in zip(self.ps, e))
            return c * (-t * t / 2).exp() * sum(wi * ei for wi, ei in zip(wa, e)) / s

        M = sum(arb(arb(wi).abs_upper()) * Mj for wi, Mj in zip(w, self._ratio_bounds()))
        T = self._tail_bounded(M)
        return -self._int(f) + arb(0, T.abs_upper())

    def _ratio_bounds(self):
        """M_j >= sup_y e_j(y) / sum_k p_k e_k(y), e_j = exp(-(y - x_j)^2/2), for p >= 0.

        Uses e_j / S <= 1/p_j and, when the outer points are -A and +A,
        e_j <= exp((A^2 - x_j^2)/2) (e_first + e_last), so e_j / S <= exp((A^2 - x_j^2)/2) / p_out.
        The second bound stays finite when an inner probability is zero."""
        A2 = arb(self.A.abs_upper()) ** 2
        po = None
        if self.outer:
            lo = min(self.ps[0].lower(), self.ps[-1].lower())
            if lo > 0:
                po = lo
        M = []
        for x, p in zip(self.xs, self.ps):
            cands = []
            if p.lower() > 0:
                cands.append(1 / p.lower())
            if po is not None:
                xl = arb(x.abs_lower())
                cands.append(((A2 - xl * xl) / 2).exp() / po)
            if not cands:
                raise ValueError("no finite tail bound: a probability ball reaches 0")
            M.append(min((arb(c.upper()) for c in cands), key=lambda a: float(a)))
        return M

    def _dir_consts(self, ds, dp):
        if len(ds) != len(self.xs) or len(dp) != len(self.xs):
            raise ValueError("direction vectors must match the support length")
        K0 = sum(arb(arb(d).abs_upper()) * Mj for d, Mj in zip(dp, self._ratio_bounds()))
        K1 = max(arb(arb(d).abs_upper()) for d in ds)
        return K0, K1

    def di_dir(self, x, ds, dp, offs=None):
        """Directional derivative of i(x) at fixed x when x_j -> x_j + eps*ds_j and
        p_j -> p_j + eps*dp_j (sum(dp) = 0). Combines di_dA and di_dw in one integral."""
        O = self._O(x, offs)
        c = acb(self.c)
        P = [acb(v) for v in self.ps]
        DS = [acb(v) for v in ds]
        DP = [acb(v) for v in dp]

        def f(t, analytic):
            num = 0
            den = 0
            for oj, pj, sj, wj in zip(O, P, DS, DP):
                d = t + oj
                ej = (-d * d / 2).exp()
                den += pj * ej
                num += (wj + pj * d * sj) * ej
            return c * (-t * t / 2).exp() * num / den

        # |num/den| <= K0 + K1 (|t| + 2A)
        K0, K1 = self._dir_consts(ds, dp)
        L, A = arb(self.L), arb(self.A.abs_upper())
        T = 2 * ((K0 + 2 * A * K1) * _Q(L) + K1 * _pdf(L))
        return -self._int(f) + arb(0, T.abs_upper())

    def _dmoments(self, O, X, P, DS, DP, t):
        """Posterior moments in the centered positions X_j and their directional derivatives."""
        S = Qs = m1n = m2n = qx = qx2 = ps_ = pxs = 0
        for oj, xj, pj, sj, wj in zip(O, X, P, DS, DP):
            d = t + oj
            ej = (-d * d / 2).exp()
            pe = pj * ej
            qj = (wj + pj * d * sj) * ej
            S += pe
            Qs += qj
            m1n += pe * xj
            m2n += pe * xj * xj
            qx += qj * xj
            qx2 += qj * xj * xj
            ps_ += pe * sj
            pxs += pe * xj * sj
        m1 = m1n / S
        Qn = Qs / S
        dm1 = qx / S - m1 * Qn + ps_ / S
        dm2 = qx2 / S - (m2n / S) * Qn + 2 * pxs / S
        return m1, dm1, dm2

    def dg_dir(self, x, ds, dp, offs=None):
        """Directional derivative of g'(x) at fixed x (same perturbation as di_dir)."""
        O = self._O(x, offs)
        c = acb(self.c)
        P = [acb(v) for v in self.ps]
        DS = [acb(v) for v in ds]
        DP = [acb(v) for v in dp]

        X = self._C(x)

        def f(t, analytic):
            _, dm1, _ = self._dmoments(O, X, P, DS, DP, t)
            return c * (-t * t / 2).exp() * dm1

        # |dm1| <= 2A (K0 + K1(|t| + 2A)) + K1   (shifted variable: |x'_j| <= 2A)
        K0, K1 = self._dir_consts(ds, dp)
        L, A = arb(self.L), arb(self.A.abs_upper())
        a = 4 * A * (K0 + 2 * A * K1) + K1
        b = 4 * A * K1
        T = 2 * (a * _Q(L) + b * _pdf(L))
        return -self._int(f) + arb(0, T.abs_upper())

    def d2g_dir(self, x, ds, dp, offs=None):
        """Directional derivative of g''(x) = 1 - int phi v, same perturbation as di_dir.

        With q_j = d(p_j e_j): d pi_j = (q_j - pi_j Q)/S, then d m1, d m2 and dv = d m2 - 2 m1 d m1,
        in the shifted variable x'_j = x_j - x (v and its derivatives at fixed x are shift-invariant)."""
        O = self._O(x, offs)
        c = acb(self.c)
        P = [acb(v) for v in self.ps]
        DS = [acb(v) for v in ds]
        DP = [acb(v) for v in dp]

        X = self._C(x)

        def f(t, analytic):
            m1, dm1, dm2 = self._dmoments(O, X, P, DS, DP, t)
            return c * (-t * t / 2).exp() * (dm2 - 2 * m1 * dm1)

        # |x'_j| <= 2A: |dv| <= 2(2A)^2 R + 2(2A) K1 + 2(2A)(2(2A) R + K1) = 24 A^2 R + 8 A K1,
        # R = K0 + K1(|t| + 2A)
        K0, K1 = self._dir_consts(ds, dp)
        L, A = arb(self.L), arb(self.A.abs_upper())
        a = 24 * A * A * (K0 + 2 * A * K1) + 8 * A * K1
        b = 24 * A * A * K1
        T = 2 * (a * _Q(L) + b * _pdf(L))
        return -self._int(f) + arb(0, T.abs_upper())

    def d3g(self, x, offs=None):
        """Third derivative of g: -int t phi(t) v(x+t) dt."""
        # 0 <= v <= A^2 and int_{|t|>L} |t| phi = 2 phi(L)
        L, A = arb(self.L), arb(self.A.abs_upper())
        T = A * A * 2 * _pdf(L)
        return -self._v_integral(x, offs, lambda t: t) + arb(0, T.abs_upper())

    def d4g(self, x, offs=None):
        """Fourth derivative of g: -int (t^2 - 1) phi(t) v(x+t) dt."""
        # 0 <= v <= A^2 and int_{|t|>L} |t^2 - 1| phi = 2 L phi(L) for L > 1
        L, A = arb(self.L), arb(self.A.abs_upper())
        T = A * A * 2 * L * _pdf(L)
        return -self._v_integral(x, offs, lambda t: t * t - 1) + arb(0, T.abs_upper())

    def d5g(self, x, offs=None):
        """Fifth derivative of g: -int (t^3 - 3t) phi(t) v(x+t) dt."""
        # int_{|t|>L} |t^3 - 3t| phi = 2 (L^2 - 1) phi(L) for L > sqrt(3)
        L, A = arb(self.L), arb(self.A.abs_upper())
        T = A * A * 2 * (L * L - 1) * _pdf(L)
        return -self._v_integral(x, offs, lambda t: t * t * t - 3 * t) + arb(0, T.abs_upper())

    def mv_x(self, k, X, offs_fn):
        """Mean-value enclosure of g^(k) over the x-interval X (k = 2, 3, 4):
        g^(k)(x_c) + g^(k+1)(X) (X - x_c). offs_fn(x) returns the offsets for an x of the
        same form (point or ball)."""
        f = {2: self.d2g, 3: self.d3g, 4: self.d4g, 5: self.d5g}
        xc = arb(arb(X).mid())
        return f[k](xc, offs_fn(xc)) + f[k + 1](X, offs_fn(X)) * (arb(X) - xc)

    def di_dA(self, x, s):
        """d i(x) / dA at fixed x, when the support points move as dx_j/dA = s_j."""
        if len(s) != len(self.xs):
            raise ValueError("direction vector must match the support length")
        x = acb(x)
        c = acb(self.c)
        sa = [acb(sj) for sj in s]

        def f(t, analytic):
            y = x + t
            e = self._e(y)
            num = sum(sj * (y - acb(xj)) * ej for sj, xj, ej in zip(sa, self.xs, e))
            return c * (-t * t / 2).exp() * num / sum(e)

        # |num/den| <= max|s_j| (|t| + 2A) on the tails
        L, A = arb(self.L), arb(self.A.abs_upper())
        smax = max(arb(sj).abs_upper() for sj in s)
        T = 2 * smax * (_pdf(L) + 2 * A * _Q(L))
        return -self._int(f) + arb(0, T.abs_upper())


def M2_bound(A):
    A = arb(arb(A).abs_upper())
    u = arb((A * A - 1).upper())
    return u if u > 1 else arb(1)


def M3_bound(A):
    A = arb(arb(A).abs_upper())
    return 2 * A ** 3


# ---------------------------------------------------------------------------
def certify_symmetric(mix, C, intervals, M2, stats, max_boxes=100000):
    """Prove g(x) < 0 on each closed interval [a, b] (floats/arb) by branch-and-bound.

    Upper bound on a box with midpoint m and radius r:
        g(x) <= g(m) + |g'(m)| r + M2 r^2 / 2.
    Returns True if all boxes are proved.
    """
    stack = [(arb(a), arb(b)) for a, b in intervals]
    while stack:
        a, b = stack.pop()
        m, r = (a + b) / 2, (b - a) / 2
        gm = mix.i(arb(m.mid())) - C
        dgm = mix.dg(arb(m.mid()))
        rr = arb(r.abs_upper()) + arb(m.rad())
        U = gm + abs(dgm) * rr + M2 * rr * rr / 2
        stats["boxes"] += 1
        if U < 0:
            continue
        if stats["boxes"] > max_boxes or not (gm < 0):
            stats["fail"] = (float(a.mid()), float(b.mid()), str(gm))
            return False
        stack += [(a, m), (m, b)]
    return True
