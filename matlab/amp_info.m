function [I, D] = amp_info(x, pts, wts, nder)
%AMP_INFO  Information density of the real AC-AWGN channel and its derivatives (floating point).
%
%   [I, D] = AMP_INFO(x, pts, wts) returns, for the discrete input with support pts and probabilities wts
%   (Y = X + N, N ~ N(0,1)), the information density
%       I(x) = D( N(x,1) || f ) = -E[ln f(x + T)] - 1/2 ln(2 pi e),   T ~ N(0,1),
%   with f the output density, at every entry of x, and in D(:,n) its n-th derivative (n = 1..nder,
%   default 4):
%       I^(n)(x) = -E[ He_n(T) ln f(x + T) ]     (He_n: probabilists' Hermite polynomials),
%   which follows from d^n/dx^n phi(y - x) = He_n(y - x) phi(y - x). The KKT function is g(x) = I(x) - C,
%   C = sum_j wts_j I(pts_j), so that g' = D(:,1), g'' = D(:,2), g'''' = D(:,4).
%
%   The expectations use a fixed Gauss-Hermite rule (probabilists' weight, NGH nodes): ln f is smooth and
%   grows quadratically, and the rule integrates it to about 1e-14 for the amplitudes of interest (A <= 15;
%   checked against Arb in amp_check.m). ln f is computed by log-sum-exp over the components.
%
%   x, pts, wts are vectors; I and D have one row per entry of x.
%
%   See also AMP_KKT_SOLVE, AMP_TRANSITIONS, PEAK_CAP_REAL.

if nargin < 4, nder = 4; end
persistent t w NGHp
NGH = 160;                                      % default; amp_refine_check.m overrides it through appdata
if isappdata(0, 'amp_info_NGH'), NGH = getappdata(0, 'amp_info_NGH'); end
if isempty(t) || NGHp ~= NGH
    [t, w] = gh_prob(NGH);  NGHp = NGH;
end
x = x(:);  pts = pts(:).';  wts = wts(:).';
Y = x + t.';                                    % numel(x) x NGH
L = logmix(Y, pts, wts);                        % ln f(Y)
I = -(L * w) - 0.5*log(2*pi*exp(1));
D = zeros(numel(x), nder);
He = hermite_prob(t, nder);                     % NGH x nder
for n = 1:nder
    D(:, n) = -(L * (w .* He(:, n)));
end
end


function L = logmix(Y, pts, wts)
% ln sum_j wts_j phi(Y - pts_j), elementwise in Y, by log-sum-exp
keep = wts > 0;
pts = pts(keep);  lw = log(wts(keep));
E = -0.5*(Y(:) - pts).^2 + lw;                  % numel(Y) x J
M = max(E, [], 2);
L = M + log(sum(exp(E - M), 2)) - 0.5*log(2*pi);
L = reshape(L, size(Y));
end


function H = hermite_prob(t, n)
% probabilists' Hermite polynomials He_1..He_n at t (He_{k+1} = t He_k - k He_{k-1})
H = zeros(numel(t), n);
Hm1 = ones(size(t));  H0 = t;
H(:, 1) = H0;
for k = 1:n-1
    Hp = t .* H0 - k * Hm1;
    H(:, k+1) = Hp;
    Hm1 = H0;  H0 = Hp;
end
end


function [x, w] = gh_prob(n)
% Golub-Welsch nodes and weights of the probabilists' Gauss-Hermite rule (weight phi, weights sum to 1)
b = sqrt(1:n-1);
T = diag(b, 1) + diag(b, -1);
[V, Dg] = eig(T);
[x, o] = sort(diag(Dg));
w = (V(1, o).').^2;
end
