function [st, J, ok, e] = ring_kkt_solve(A, st, tol, maxit, fix)
%RING_KKT_SOLVE  KKT input of the peak-limited quadrature AWGN channel with a given ring structure (floating
%point; the real-channel solver AMP_KKT_SOLVE with the Rician information density of RING_INFO).
%
%   [st, J, ok] = RING_KKT_SOLVE(R, st) solves, by damped Newton, the stationarity equations of the input with
%   a mass st.m0 at the origin (if not empty), rings of radii st.xs with masses st.ms, and the outer ring R with
%   mass w = 1 - m0 - sum(ms):
%       I(x_k) = I(R),   I'(x_k)/x_k = 0   (k = 1..n),     I(0) = I(R)   (if the origin is in the support),
%   (I'(0) = 0 by radial symmetry). The Newton variables are the squared radii u_k = x_k^2, the ring masses and
%   m0: the equations are even in x_k, and in x_k the Jacobian degenerates for a ring that has just opened
%   from the origin. A step leaving the admissible region (0 < x_1 < ... < x_n < R, positive masses) is halved.
%   J is the Jacobian (central differences) at the solution; ok is true when the residual is below 1e-12.
%
%   st: struct with fields xs (row), ms (row), m0 ([] if the origin is not in the support).
%
%   [st, J, ok, e] = RING_KKT_SOLVE(A, st, tol, maxit, fix) with fix = struct('var', iv, 'eq', ie) keeps the
%   Newton variable iv fixed and drops equation ie (bordered solve: e.g. u_1 = x_1^2 fixed and the equation
%   I'(x_1)/x_1 = 0, ie = 2, left out); ok then refers to the other equations, and e is the full residual
%   vector at the returned point (e(ie) is the dropped equation, for a scalar root search in the fixed
%   variable).
%
%   See also RING_INFO, RING_TRANSITIONS, AMP_KKT_SOLVE.

if nargin < 3 || isempty(tol), tol = 1e-12; end
if nargin < 4 || isempty(maxit), maxit = 40; end
if nargin < 5, fix = []; end
z = amp_z(st);
J = [];  ok = true;  e = [];
if isempty(z), return; end
n = numel(z);  free = 1:n;  rows = 1:n;
if ~isempty(fix), free = setdiff(free, fix.var);  rows = setdiff(rows, fix.eq); end
for it = 1:maxit
    if isempty(free), break; end                   % bordered solve with nothing left to solve
    e = amp_eqs(A, st, z);
    J = amp_jac(A, st, z);
    s = zeros(n, 1);
    s(free) = J(rows, free) \ e(rows(:));
    lam = 1;
    for k = 1:30
        zn = z - lam*s;
        if all(isfinite(zn)) && amp_admissible(A, amp_unz(st, zn)), break; end
        lam = lam/2;
    end
    if ~amp_admissible(A, amp_unz(st, zn)), ok = false; return; end
    z = zn;
    if lam == 1 && max(abs(s)) < tol, break; end
end
% accepted on the residual: in double precision with a finite-difference Jacobian the steps stall at the
% noise level (about 1e-13), so the step test alone can miss a converged solution
e = amp_eqs(A, st, z);
ok = isempty(rows) || max(abs(e(rows(:)))) < 1e-12;
st = amp_unz(st, z);
J = amp_jac(A, st, z);
end


function z = amp_z(st)
z = [st.xs.^2, st.ms, st.m0].';
end


function st2 = amp_unz(st, z)
n = numel(st.xs);
u = z(1:n).';
x = sqrt(max(u, 0));  x(u <= 0) = -1;            % u <= 0: inadmissible
st2 = st;
st2.xs = x;  st2.ms = z(n+1:2*n).';
if ~isempty(st.m0), st2.m0 = z(2*n+1); end
end


function ok = amp_admissible(A, st)
p = [st.xs, A];
if ~isempty(st.m0), p = [0, p]; end
w = (1 - sum(st.ms) - sum(st.m0))/2;
ok = all(st.xs > 0) && all(diff(p) > 0) && all([st.ms, st.m0, w] > 0);
end


function e = amp_eqs(A, st, z)
st = amp_unz(st, z);
[pts, wts] = ring_support(A, st);
X = [st.xs, A, 0].';
[I, D] = ring_info(X, pts, wts, 1);
n = numel(st.xs);
IA = I(n+1);
e = zeros(2*n, 1);
e(1:2:end) = I(1:n) - IA;
e(2:2:end) = D(1:n, 1) ./ st.xs(:);
if ~isempty(st.m0), e(end+1) = I(n+2) - IA; end
end


function J = amp_jac(A, st, z)
n = numel(z);
J = zeros(n);
for k = 1:n
    h = 1e-6 * max(1, abs(z(k)));
    zp = z;  zm = z;  zp(k) = zp(k) + h;  zm(k) = zm(k) - h;
    J(:, k) = (amp_eqs(A, st, zp) - amp_eqs(A, st, zm)) / (2*h);
end
end
