function [I, D] = ring_info(r, radii, probs, nder)
%RING_INFO  Information density of the peak-limited quadrature AWGN channel and its radial derivatives
%(floating point).
%
%   [I, D] = RING_INFO(r, radii, probs) returns, for the input with rings of radii radii (a radius 0 is a mass
%   at the origin) and probabilities probs, uniform phases, Y = X + Z with Z circularly symmetric Gaussian
%   with unit variance per real dimension (the normalization of the P2 certificates; peak SNR R^2/2), the
%   information density at |x| = r,
%       I(r) = r^2/2 - int_0^inf K(rho; r) Lambda(rho) d rho,     K(rho; r) = rho e^{-(rho^2+r^2)/2} I0(r rho),
%       Lambda(rho) = ln sum_k p_k e^{-r_k^2/2} I0(r_k rho),
%   which is exactly D(f_{Y|r} || f_Y) (nats), so that the capacity is I(R) at the optimal input. D(:,1) is
%   I'(r) and D(:,2) is I''(r), from the r-derivatives of the kernel,
%       K_r / r = rho e^{-(rho^2+r^2)/2} [rho^2 I1(z)/z - I0(z)],
%       K_rr    = rho e^{-(rho^2+r^2)/2} [(r^2 + rho^2 - 1) I0(z) - 2 r rho I1(z) - rho^2 I1(z)/z],   z = r rho,
%   (division-free, so that psi(r) = I'(r)/r is accurate at r = 0, where psi(0) = I''(0)); D(:,3) is NaN, and
%   D(:,4) is I''''(r) at r = 0 only (3 lim psi'(r)/r, by Richardson extrapolation on psi at r = 0.04, 0.08),
%   NaN elsewhere. The KKT function is g(r) = I(r) - I(R).
%
%   The integrals use a composite 10-point Gauss-Legendre rule on [max(0, r - 9), r + 9] (36 panels), where the
%   kernel lives (its tail beyond 9 is below e^-40); Lambda is computed by log-sum-exp with scaled Bessel
%   functions.
%
%   See also RING_KKT_SOLVE, RING_TRANSITIONS, AMP_INFO.

if nargin < 4, nder = 2; end
r = r(:);  radii = radii(:).';  probs = probs(:).';
keep = probs > 0;  radii = radii(keep);  lp = log(probs(keep));
[I, D1, D2, psi] = core(r, radii, lp);
D = nan(numel(r), max(nder, 2));
D(:, 1) = D1;  D(:, 2) = D2;
if nder >= 4
    z0 = find(r == 0);
    if ~isempty(z0)
        h = 0.04;
        [~, ~, ~, ps] = core([0; h; 2*h], radii, lp);
        % psi(r) = H + g4 r^2/6 + c r^4: (psi(2h) - H) - 16 (psi(h) - H) = -2 g4 h^2
        g4 = -((ps(3) - ps(1)) - 16*(ps(2) - ps(1)))/(2*h^2);
        D(z0, 4) = g4;
    end
end
end


function [I, D1, D2, psi] = core(r, radii, lp)
persistent gx gw
if isempty(gx), [gx, gw] = gl_nodes(10); end
W = 9;  P = 36;
lo = max(r - W, 0);  hi = r + W;  hw = (hi - lo)/P/2;          % half panel widths, one per r
k = (0:P-1);
mids = lo + (2*k + 1).*hw;                                      % nr x P
rho = reshape(permute(mids + reshape(gx, 1, 1, []).*hw, [1 3 2]), numel(r), []);  % nr x (10 P)
wts = repmat(hw, 1, numel(gx)*P) .* repmat(gw(:).', 1, P);
L = lambda(rho, radii, lp);                                     % nr x Nq
z = r .* rho;
i0 = besseli(0, z, 1);  i1 = besseli(1, z, 1);
i1z = i1 ./ z;  i1z(z < 1e-8) = 0.5;                            % I1(z)/z, scaled (same factor e^-z)
G = rho .* exp(-(rho - r).^2/2);                                % rho e^{-(rho^2+r^2)/2} e^{z}
K = G .* i0;
Kpsi = G .* (rho.^2 .* i1z - i0);
Krr = G .* ((r.^2 + rho.^2 - 1) .* i0 - 2*z .* i1 - rho.^2 .* i1z);
I = r.^2/2 - sum(wts .* K .* L, 2);
psi = 1 - sum(wts .* Kpsi .* L, 2);
D1 = r .* psi;
D2 = 1 - sum(wts .* Krr .* L, 2);
end


function L = lambda(rho, radii, lp)
% ln sum_k p_k e^{-r_k^2/2} I0(r_k rho), by log-sum-exp with scaled Bessel functions
sz = size(rho);
x = rho(:);
E = lp + x .* radii - radii.^2/2 + log(besseli(0, x .* radii, 1));   % numel x K
M = max(E, [], 2);
L = reshape(M + log(sum(exp(E - M), 2)), sz);
end


function [x, w] = gl_nodes(n)
i = 1:n-1;  b = i ./ sqrt(4*i.^2 - 1);
[V, Dg] = eig(diag(b, 1) + diag(b, -1));
[x, o] = sort(diag(Dg));
w = 2*(V(1, o).').^2;
end
