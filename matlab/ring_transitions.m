function [T, tr] = ring_transitions(A0, Amax, dA, tablefile, st0, kfirst)
%RING_TRANSITIONS  Optimal ring input of the peak-limited quadrature AWGN channel along R, with its transitions
%(floating point; the real-channel march AMP_TRANSITIONS with the Rician information density of RING_INFO).
%
%   [T, tr] = RING_TRANSITIONS(R0, Rmax, dR) follows the KKT input from R0 (<= R2: the single ring) to Rmax with
%   step dR, in the normalization of the P2 certificates (unit noise variance per real dimension, peak SNR
%   R^2/2; in the normalization of PEAK_CAP_QUADRATURE, total noise power 1, the radii are divided by sqrt(2)
%   and SNRdb = 10 log10(R^2/2)). The number of rings is fixed between transitions and the stationarity system
%   is solved by Newton, so that no spurious rings appear; at every grid point the KKT conditions are checked
%   on a grid in r (neighborhoods of the support removed), a violation is located along the branch and
%   classified:
%     - origin not in the support, G0 = g(0) reaches 0: a mass appears at the origin;
%     - origin in the support, H = g''(0) reaches 0: the mass at the origin opens into a ring ("origin
%       splitting" in the code, as for the real channel);
%     - g reaches 0 at an interior local maximum r*: a ring appears at r*;
%     - anything else: reported, and the march stops.
%   After a transition the march restarts with the new structure (bordered restarts, as in AMP_TRANSITIONS).
%
%   T: struct array, one entry per grid point: A (= R), C (capacity, nats), amps (ring radii, 0 for a mass at
%   the origin), probs. tr: the transitions (name, R, kind, slope, normal-form condition, C, rings at the
%   transition). With tablefile, both are also written as text.
%
%   Not a proof: the certified values of R2..R5 are in docs/tables/caid_transitions_certified.txt.
%
%   RING_TRANSITIONS(R0, Rmax, dR, tablefile, st0, kfirst) resumes from the KKT state st0 at R0 (fields xs, ms,
%   m0, as in RING_KKT_SOLVE; R0 not at a transition), naming the next transition R<kfirst>. When Newton fails
%   at the next grid point, the step is split into 2, 4, ..., 64 substeps (the grid stays uniform).
%
%   Example: [T, tr] = ring_transitions(2, 12, 0.01, '../docs/tables/quadrature_rings_matlab.txt');
%
%   See also RING_INFO, RING_KKT_SOLVE, PEAK_CAP_QUADRATURE.

if nargin < 4, tablefile = ''; end
if nargin < 6 || isempty(kfirst), kfirst = 2; end
if nargin < 5 || isempty(st0)
    st = struct('xs', zeros(1,0), 'ms', zeros(1,0), 'm0', []);
else
    st = st0;                       % resume: a KKT state at R0 (not at a transition), e.g. the last of a run
end
A = A0;
T = struct('A', {}, 'C', {}, 'amps', {}, 'probs', {});
tr = struct('name', {}, 'A', {}, 'kind', {}, 'slope', {}, 'cond', {}, 'C', {}, 'amps', {}, 'probs', {});
prev = [];
t0 = tic;
while A <= Amax + 1e-12
    s = kkt_scan(A, st);
    viol = {};
    if ~isempty(st.m0) && s.H >= 0, viol{end+1} = 'origin splitting'; end
    if isempty(st.m0) && s.G0 >= 0, viol{end+1} = 'origin appearance'; end
    near0 = isempty(st.m0) && ~isempty(s.xmax) && s.xmax < 0.5*first_or(st.xs, A);
    if s.gmax >= 0 && ~near0, viol{end+1} = 'interior appearance'; end
    if any(s.d2g >= 0), viol{end+1} = 'interior splitting'; end
    other = {};
    if s.dgA <= 0, other{end+1} = 'g''(A) <= 0'; end
    if ~isempty(other)
        fprintf('STOP at A = %.4f: %s (not handled)\n', A, strjoin(other, ', '));
        break;
    end
    if ~isempty(viol)
        if isempty(prev), fprintf('STOP: violation at the first grid point\n'); break; end
        best = [];
        for v = 1:numel(viol)
            fun = trans_fun(viol{v}, s);
            fl = fun(prev.A, prev.st);  fh = fun(A, st);
            if ~(fl < 0 && fh >= 0), continue; end
            [Astar, sstar] = refine(fun, prev.A, prev.st, fl, A, st, fh);
            if isempty(best) || Astar < best.A
                best = struct('A', Astar, 'st', sstar, 'kind', viol{v}, 'fun', fun, 'x0', s.xmax);
            end
        end
        if isempty(best), fprintf('STOP: violation without a located root at A = %.4f\n', A); break; end
        rec = describe(best, numel(tr) + kfirst, s.grid);
        tr(end+1) = rec;                                           %#ok<AGROW>
        fprintf('%s = %.10f (P/N %.4f dB): %s; slope %+.4e; %s; C %.9f nats  [%.0f s]\n', rec.name, rec.A, ...
                10*log10(rec.A^2/2), rec.kind, rec.slope, rec.cond, rec.C, toc(t0));
        if strcmp(best.kind, 'interior splitting')
            fprintf('STOP: an interior point splits (not handled)\n');
            break;
        end
        [A, st, okr] = restart(best);
        if ~okr, fprintf('STOP: no clean restart after %s\n', rec.name); break; end
        prev = [];
        continue;
    end
    [~, ~, amps, probs] = ring_support(A, st);
    T(end+1) = struct('A', A, 'C', s.C, 'amps', amps, 'probs', probs);  %#ok<AGROW>
    prev = struct('A', A, 'st', st);
    % tangent predictor in the Newton variables, then Newton at the next grid point
    [st, ok] = advance(A, st, dA);
    if ~ok, fprintf('STOP: Newton failed at A = %.4f (also with 64 substeps)\n', A + dA); break; end
    A = A + dA;
end
fprintf('%d grid points, %d transitions, %.0f s\n', numel(T), numel(tr), toc(t0));
if ~isempty(tablefile), ring_write_tables(T, tr, tablefile); end
end


% ---------------------------------------------------------------------------------------------- helpers
function v = first_or(x, d)
if isempty(x), v = d; else, v = x(1); end
end


function s = kkt_scan(A, st, n)
if nargin < 3, n = 1000; end
[pts, wts] = ring_support(A, st);
sup = [st.xs, A];  if ~isempty(st.m0), sup = [0, sup]; end
nb = sup;  if isempty(st.m0), nb = [0, sup]; end
rad = zeros(size(sup));
for j = 1:numel(sup)
    k = find(nb == sup(j), 1);
    g = [];
    if k > 1, g(end+1) = sup(j) - nb(k-1); end            %#ok<AGROW>
    if k < numel(nb), g(end+1) = nb(k+1) - sup(j); end    %#ok<AGROW>
    rad(j) = min([0.04*A, 0.3*g(g > 0)]);
end
x = linspace(0, A, n+1).';
keep = all(abs(x - sup) >= rad, 2);
X = [x(keep); 0; A; st.xs(:)];
[I, D] = ring_info(X, pts, wts, 4);
nk = nnz(keep);
C = I(nk+2);
[gmax, im] = max(I(1:nk) - C);
xk = x(keep);
s = struct('C', C, 'G0', I(nk+1) - C, 'H', D(nk+1, 2), 'g4', D(nk+1, 4), 'gmax', gmax, 'xmax', xk(im), ...
           'dgA', D(nk+2, 1), 'd2g', D(nk+3:end, 2).', 'grid', A/n);
if isempty(gmax), s.gmax = -inf; s.xmax = []; end
end


function fun = trans_fun(kind, s)
switch kind
    case 'origin appearance'
        fun = @(A, st) g_at(A, st, 0);
    case 'origin splitting'
        fun = @(A, st) d_at(A, st, 0, 2);
    case 'interior splitting'
        fun = @(A, st) max_d2(A, st);
    otherwise
        x0 = s.xmax;  half = 2*s.grid;
        fun = @(A, st) local_max(A, st, x0, half);
end
end


function v = max_d2(A, st)
% the largest g'' at the interior support points (a point splits when it reaches 0)
[pts, wts] = ring_support(A, st);
[~, D] = ring_info(st.xs(:), pts, wts, 2);
v = max(D(:, 2));
end


function v = g_at(A, st, x)
[pts, wts] = ring_support(A, st);
I = ring_info([x; A], pts, wts, 1);
v = I(1) - I(2);
end


function v = d_at(A, st, x, n)
[pts, wts] = ring_support(A, st);
[~, D] = ring_info(x, pts, wts, max(n, 1));
v = D(1, n);
end


function [v, x] = local_max(A, st, x0, half)
% value (and location) of the local maximum of g near x0 (bisection on g')
[pts, wts] = ring_support(A, st);
lo = max(x0 - half, 1e-9);  hi = min(x0 + half, A);
[~, Dl] = ring_info(lo, pts, wts, 1);  [~, Dh] = ring_info(hi, pts, wts, 1);
if Dl(1) > 0 && Dh(1) < 0
    for k = 1:60
        mid = (lo + hi)/2;  [~, Dm] = ring_info(mid, pts, wts, 1);
        if Dm(1) > 0, lo = mid; else, hi = mid; end
    end
    x = (lo + hi)/2;
else
    x = x0;
end
I = ring_info([x; A], pts, wts, 1);
v = I(1) - I(2);
end


function [s, ok] = advance(A, st, dA)
% the solution at A + dA from the one at A: one predicted Newton step, or, when Newton fails, 2, 4, ..., 64
% substeps (the grid stays uniform). Just after a splitting the new ring is born at a tiny radius and the
% system is nearly singular (cond(J) ~ 2e9 after R23 = 19.94): a step of 0.01 then fails, 0.005 converges.
for k = 0:6
    h = dA/2^k;  s = st;  a = A;  ok = true;
    for j = 1:2^k
        [s, ~, ok] = ring_kkt_solve(a + h, predict(a, s, h));
        if ~ok, break; end
        a = a + h;
    end
    if ok, return; end
end
s = st;
end


function st1 = predict(A, st, dA)
% tangent dz/dA = -J^{-1} dE/dA (in the Newton variables of AMP_KKT_SOLVE), by solving at A + dA/2 from st
% and extrapolating linearly; for the binary input there is nothing to predict
if isempty(st.xs) && isempty(st.m0), st1 = st; return; end
[sh, ~, ok] = ring_kkt_solve(A + dA/2, st);
if ~ok, st1 = st; return; end
z0 = [st.xs.^2, st.ms, st.m0];  zh = [sh.xs.^2, sh.ms, sh.m0];
z1 = z0 + 2*(zh - z0);
st1 = st;  n = numel(st.xs);
st1.xs = sqrt(max(z1(1:n), 1e-12));  st1.ms = z1(n+1:2*n);
if ~isempty(st.m0), st1.m0 = z1(end); end
end


function [Am, sm] = refine(fun, Al, sl, fl, Ah, sh, fh)
% root of fun along the branch on [Al, Ah] (fun(Al) < 0 <= fun(Ah)): Illinois secant
side = 0;  Am = Al;  sm = sl;
for k = 1:60
    Am = Al - fl*(Ah - Al)/(fh - fl);
    if ~(Am > Al && Am < Ah), Am = (Al + Ah)/2; end
    t = (Am - Al)/(Ah - Al);
    sg = sl;  n = numel(sl.xs);
    zl = [sl.xs.^2, sl.ms, sl.m0];  zh = [sh.xs.^2, sh.ms, sh.m0];  zg = zl + t*(zh - zl);
    sg.xs = sqrt(zg(1:n));  sg.ms = zg(n+1:2*n);  if ~isempty(sl.m0), sg.m0 = zg(end); end
    sm = ring_kkt_solve(Am, sg);
    fm = fun(Am, sm);
    if fm < 0
        Al = Am; sl = sm; fl = fm;
        if side == -1, fh = fh/2; end
        side = -1;
    else
        Ah = Am; sh = sm; fh = fm;
        if side == 1, fl = fl/2; end
        side = 1;
    end
    if Ah - Al < 1e-11 || abs(fm) < 1e-15, break; end
end
end


function rec = describe(best, k, grid)
A = best.A;  st = best.st;
h = 1e-5;
sp = ring_kkt_solve(A + h, st);  sn = ring_kkt_solve(A - h, st);
slope = (best.fun(A + h, sp) - best.fun(A - h, sn))/(2*h);
switch best.kind
    case 'origin appearance'
        cond = sprintf('g''''(0) = %+.3e (< 0 expected)', d_at(A, st, 0, 2));
    case 'origin splitting'
        cond = sprintf('g''''''''(0) = %+.3e (< 0 expected)', d_at(A, st, 0, 4));
    case 'interior splitting'
        [pts, wts] = ring_support(A, st);
        [~, D] = ring_info(st.xs(:), pts, wts, 4);
        [~, k] = max(D(:, 2));
        cond = sprintf('at x_%d = %.6f: g'''''' = %+.3e, g'''''''' = %+.3e', k, st.xs(k), D(k, 3), D(k, 4));
    otherwise
        [~, xs] = local_max(A, st, best.x0, 2*grid);
        cond = sprintf('x* = %.6f, g''''(x*) = %+.3e', xs, d_at(A, st, xs, 2));
end
[pts, wts, amps, probs] = ring_support(A, st);
I = ring_info(A, pts, wts, 1);
rec = struct('name', sprintf('R%d', k), 'A', A, 'kind', best.kind, 'slope', slope, 'cond', cond, 'C', I, ...
             'amps', amps, 'probs', probs);
end


function [A1, s1, ok] = restart(best)
Astar = best.A;  st = best.st;  ok = false;  A1 = Astar;  s1 = st;
switch best.kind
    case 'origin appearance'
        trials = {};
        for dA1 = [0.005 0.002 0.001]
            for m0 = [3e-3 1e-3 3e-4 1e-4 1e-2]
                t = st;  t.m0 = m0;  trials(end+1, :) = {Astar + dA1, t};  %#ok<AGROW>
            end
        end
    case 'origin splitting'
        % the pair opens as c^2 ~ k (A - Astar) (k = 2.26 at A6, about 2.5 at A10); from a c well above the root
        % Newton slides to c -> 0 (the old origin input), so the trials follow c = sqrt(k dA1), small dA1 first
        trials = {};
        for dA1 = [0.003 0.001 0.01]
            for k = [2.5 1 5 0.5 10]
                t = st;  t.xs = [sqrt(k*dA1), st.xs];  t.ms = [st.m0, st.ms];  t.m0 = [];
                trials(end+1, :) = {Astar + dA1, t};  %#ok<AGROW>
            end
        end
    otherwise
        [~, xs] = local_max(Astar, st, best.x0, 0.05);
        k = nnz(st.xs < xs);
        trials = {};
        for dA1 = [0.005 0.002]
            for mm = [3e-3 1e-3 3e-4 1e-4 1e-2]
                t = st;  t.xs = [st.xs(1:k), xs, st.xs(k+1:end)];  t.ms = [st.ms(1:k), mm, st.ms(k+1:end)];
                trials(end+1, :) = {Astar + dA1, t};  %#ok<AGROW>
            end
        end
end
if strcmp(best.kind, 'origin appearance')
    % bordered restart: with m0 fixed, solve the other equations (I(0) = I(A) left out), then a root search in
    % log m0 on that equation; from A15 on the new mass is far below the plain trials (g''(0) ~ -1e-7)
    for dA1 = [0.005 0.002 0.001]
        [s, okb] = appear_bordered(Astar + dA1, st);
        if okb && restart_clean(Astar + dA1, s), A1 = Astar + dA1; s1 = s; ok = true; return; end
    end
end
if strcmp(best.kind, 'origin splitting')
    % bordered restart: with u = c^2 fixed, solve the other equations (I'(c)/c = 0 left out), then a scalar
    % root search in u on that equation; the full Newton from the result is inside the basin of the new
    % branch. Needed from A14 on, where g''''(0) ~ -1e-5 makes the u-direction nearly singular and every
    % plain trial slides to c -> 0.
    for dA1 = [0.003 0.001 0.01]
        [s, okb] = split_bordered(Astar + dA1, st, dA1);
        if okb && restart_clean(Astar + dA1, s), A1 = Astar + dA1; s1 = s; ok = true; return; end
    end
end
msg = cell(size(trials, 1), 1);
for i = 1:size(trials, 1)
    [s, ~, okn] = ring_kkt_solve(trials{i, 1}, trials{i, 2});
    if ~okn, msg{i} = sprintf('  A %.4f: Newton failed', trials{i, 1}); continue; end
    sc = kkt_scan(trials{i, 1}, s);
    clean = sc.gmax < 0 && sc.dgA > 0 && all(sc.d2g < 0);
    if isempty(s.m0), c0 = sc.G0; clean = clean && sc.G0 < 0; else, c0 = sc.H; clean = clean && sc.H < 0; end
    if clean, A1 = trials{i, 1}; s1 = s; ok = true; return; end
    msg{i} = sprintf('  A %.4f: xs(1) %.4f, min mass %.2e, gmax %+.2e at %.4f, max g''''(x_k) %+.2e, origin %+.2e', ...
                     trials{i, 1}, first_or(s.xs, NaN), min([s.ms, s.m0]), sc.gmax, sc.xmax, max(sc.d2g), c0);
end
fprintf('restart trials (none clean):\n%s\n', strjoin(msg, newline));
end


function c = restart_clean(A1, s)
sc = kkt_scan(A1, s);
c = sc.gmax < 0 && sc.dgA > 0 && all(sc.d2g < 0);
if isempty(s.m0), c = c && sc.G0 < 0; else, c = c && sc.H < 0; end
end


function [s, ok] = appear_bordered(A1, st)
% a mass m0 appears at the origin at A1: bracket the root of F(m0) = I(0) - I(A) on the bordered solutions
% (m0 fixed, the other equations solved) on a log grid of m0, refine by Illinois secant in log m0, full Newton
n = numel(st.xs);  fix = struct('var', 2*n + 1, 'eq', 2*n + 1);
ms0 = 10.^(-9:0.5:-2);  F = nan(size(ms0));  sts = cell(size(ms0));
prev = st;
for j = 1:numel(ms0)
    t = prev;  t.m0 = ms0(j);
    [sb, ~, okr, e] = ring_kkt_solve(A1, t, [], 40, fix);
    if okr, F(j) = e(end);  sts{j} = sb;  prev = sb;  prev.m0 = []; end
end
ok = false;  s = st;
jb = find(isfinite(F(1:end-1)) & isfinite(F(2:end)) & sign(F(1:end-1)) ~= sign(F(2:end)), 1);
if isempty(jb), return; end
ll = log(ms0(jb));  lh = log(ms0(jb+1));  fl = F(jb);  fh = F(jb+1);  sl = sts{jb};  side = 0;  sm = sl;
for it = 1:60
    lm = ll - fl*(lh - ll)/(fh - fl);
    if ~(lm > min(ll, lh) && lm < max(ll, lh)), lm = (ll + lh)/2; end
    t = sl;  t.m0 = exp(lm);
    [sm, ~, okr, e] = ring_kkt_solve(A1, t, [], 40, fix);
    if ~okr, return; end
    fm = e(end);
    if sign(fm) == sign(fl)
        ll = lm;  fl = fm;  sl = sm;  if side == -1, fh = fh/2; end;  side = -1;
    else
        lh = lm;  fh = fm;  if side == 1, fl = fl/2; end;  side = 1;
    end
    if abs(lh - ll) < 1e-12 || abs(fm) < 1e-15, break; end
end
[s, ~, ok] = ring_kkt_solve(A1, sm);
end


function [s, ok] = split_bordered(A1, st, dA1)
% the origin mass of st opens into a pair +-c at A1: bracket the root of F(u) = I'(c)/c on the bordered
% solutions (u = c^2 fixed, the other equations solved), refine by Illinois secant, then a full Newton
fix = struct('var', 1, 'eq', 2);
t0 = st;  t0.ms = [st.m0, st.ms];  t0.m0 = [];
ks = [0.25 0.5 1 2 4 8 16 32];
us = ks*dA1;  F = nan(size(us));  sts = cell(size(us));
prev = [];
for j = 1:numel(us)
    t = t0;  if ~isempty(prev), t = prev; end
    t.xs = [sqrt(us(j)), t0.xs];  if ~isempty(prev), t.xs = [sqrt(us(j)), prev.xs(2:end)]; end
    [sb, ~, okr, e] = ring_kkt_solve(A1, t, [], 40, fix);
    if okr, F(j) = e(2);  sts{j} = sb;  prev = sb; end
end
ok = false;  s = st;
jb = find(isfinite(F(1:end-1)) & isfinite(F(2:end)) & sign(F(1:end-1)) ~= sign(F(2:end)), 1);
if isempty(jb), return; end
ul = us(jb);  uh = us(jb+1);  fl = F(jb);  fh = F(jb+1);  sl = sts{jb};  side = 0;  sm = sl;
for it = 1:60
    um = ul - fl*(uh - ul)/(fh - fl);
    if ~(um > min(ul, uh) && um < max(ul, uh)), um = (ul + uh)/2; end
    t = sl;  t.xs(1) = sqrt(um);
    [sm, ~, okr, e] = ring_kkt_solve(A1, t, [], 40, fix);
    if ~okr, return; end
    fm = e(2);
    if sign(fm) == sign(fl)
        ul = um;  fl = fm;  sl = sm;  if side == -1, fh = fh/2; end;  side = -1;
    else
        uh = um;  fh = fm;  if side == 1, fl = fl/2; end;  side = 1;
    end
    if abs(uh - ul) < 1e-13*max(1, um) || abs(fm) < 1e-14, break; end
end
[s, ~, ok] = ring_kkt_solve(A1, sm);
end
