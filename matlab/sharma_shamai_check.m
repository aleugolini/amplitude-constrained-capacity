% SHARMA_SHAMAI_CHECK  Solves the transition conditions of Sharma and Shamai (2010) as printed, with an accurate
% quadrature (floating point, not a proof): Eq. (53) gives A1, Eqs. (60)-(61) give A2 and the mass q at the origin.
% Output on 2026-11-30: A1 = 1.665925641271, A2 = 2.907464071852, q = 0.276500985657 (the certified values to
% all digits shown; published 1.671 and 2.786); at A = 2.786, Eq. (61) = +0.039 with q from Eq. (60). Used in P1.
% phi(y,x) = (exp(-(y-x)^2/2) + exp(-(y+x)^2/2)) / (2 sqrt(2 pi))  (their Eq. 27), phi(y,0) = N(0,1) density.
opts = {'AbsTol', 1e-15, 'RelTol', 1e-13};
phi = @(y, x) (exp(-(y-x).^2/2) + exp(-(y+x).^2/2)) / (2*sqrt(2*pi));
L = 40;

% Eq. (53): binary -> ternary, -(1/sqrt(2pi)) int (e^{-y^2/2} - e^{-(y-A)^2/2}/2 - e^{-(y+A)^2/2}/2) log(e^{-Ay}+e^{Ay}) dy = A^2/2
f53 = @(A) -integral(@(y) (exp(-y.^2/2) - exp(-(y-A).^2/2)/2 - exp(-(y+A).^2/2)/2) .* ...
          (abs(A*y) + log1p(exp(-2*abs(A*y)))), -L, L, opts{:}) / sqrt(2*pi) - A^2/2;
A1 = fzero(f53, [1.5 1.8], optimset('TolX', 1e-15));
fprintf('Eq. (53): A1 = %.12f   (certified 1.665925641271, paper 1.671)\n', A1);

% Eqs. (60)-(61): ternary -> quaternary, p = (1-q) phi(y,A) + q phi(y,0)
logp = @(y, q, A) log((1-q)*phi(y, A) + q*phi(y, 0));
E60 = @(q, A) integral(@(y) (phi(y, 0) - phi(y, A)) .* logp(y, q, A), -L, L, opts{:});
E61 = @(q, A) integral(@(y) (y.^2 - 1) .* phi(y, 0) .* logp(y, q, A), -L, L, opts{:});
F = @(v) [E60(v(1), v(2)); E61(v(1), v(2))];
v = fsolve(F, [0.28; 2.9], optimoptions('fsolve', 'FunctionTolerance', 1e-16, 'StepTolerance', 1e-14, ...
           'OptimalityTolerance', 1e-16, 'Display', 'off'));
fprintf('Eqs. (60)-(61): A2 = %.12f, q = %.12f, residual %.1e   (certified A2 2.907464071852, p0 0.276500985657; paper 2.786)\n', ...
        v(2), v(1), norm(F(v)));
% the same equations at the published value: is A = 2.786 a solution for some q?
qq = fzero(@(q) E60(q, 2.786), [0.01 0.9]);
fprintf('at A = 2.786: q from (60) = %.6f, then (61) = %+.3e (zero at a transition)\n', qq, E61(qq, 2.786));
