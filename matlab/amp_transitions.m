function [T, tr] = amp_transitions(A0, Amax, dA, tablefile)
%AMP_TRANSITIONS  CAID of the real AC-AWGN channel along A, with its transitions (floating point).
%
%   [T, tr] = AMP_TRANSITIONS(A0, Amax, dA) follows the KKT input from A0 (<= A1: the binary input +-A) to
%   Amax with step dA (MATLAB port of certify/transition_explore.py). At every grid point the KKT
%   conditions are checked on a grid in x (neighborhoods of the support removed); a violation is located by
%   an Illinois secant along the branch and classified:
%     - origin not in the support, G0 = g(0) reaches 0: a point appears at the origin;
%     - origin in the support, H = g''(0) reaches 0: the mass at the origin splits into a pair +-c;
%     - g reaches 0 at an interior local maximum x*: a pair appears at +-x*;
%     - anything else (g''(x_k) >= 0, g'(A) <= 0, inadmissible input): reported, and the march stops.
%   After a transition the march restarts with the new support (a few trial values of the new mass or of
%   the new pair position, accepted when the KKT conditions hold there).
%
%   T: struct array, one entry per grid point: A, C (nats), amps (amplitudes >= 0), probs (their total
%   probabilities). tr: struct array of the transitions: name, A, kind, slope of the transition function
%   along the branch, the second-order quantity of the normal form, C, amps, probs (input AT the
%   transition). With tablefile, both are also written as text (tablefile and <tablefile>_transitions).
%
%   Not a proof: the certified values of A1..A6 are in docs/tables/caid_transitions_certified.txt.
%
%   Example: [T, tr] = amp_transitions(0.5, 18, 0.01, '../docs/tables/caid_real_table_matlab.txt');  (A1..A20, 4.5 min)
%
%   See also AMP_INFO, AMP_KKT_SOLVE, PEAK_CAP_REAL.

if nargin < 4, tablefile = ''; end
st = struct('xs', zeros(1,0), 'ms', zeros(1,0), 'm0', []);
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
        rec = describe(best, numel(tr) + 1, s.grid);
        tr(end+1) = rec;                                           %#ok<AGROW>
        fprintf('%s = %.10f: %s; slope %+.4e; %s; C %.9f nats  [%.0f s]\n', rec.name, rec.A, rec.kind, rec.slope, ...
                rec.cond, rec.C, toc(t0));
        if strcmp(best.kind, 'interior splitting')
            fprintf('STOP: an interior point splits (not handled)\n');
            break;
        end
        [A, st, okr] = restart(best);
        if ~okr, fprintf('STOP: no clean restart after %s\n', rec.name); break; end
        prev = [];
        continue;
    end
    [~, ~, amps, probs] = amp_support(A, st);
    T(end+1) = struct('A', A, 'C', s.C, 'amps', amps, 'probs', probs);  %#ok<AGROW>
    prev = struct('A', A, 'st', st);
    % tangent predictor in the Newton variables, then Newton at the next grid point
    st1 = predict(A, st, dA);
    [st, ~, ok] = amp_kkt_solve(A + dA, st1);
    if ~ok, fprintf('STOP: Newton failed at A = %.4f\n', A + dA); break; end
    A = A + dA;
end
fprintf('%d grid points, %d transitions, %.0f s\n', numel(T), numel(tr), toc(t0));
if ~isempty(tablefile), write_tables(T, tr, tablefile); end
end


% ---------------------------------------------------------------------------------------------- helpers
function v = first_or(x, d)
if isempty(x), v = d; else, v = x(1); end
end


function s = kkt_scan(A, st, n)
if nargin < 3, n = 1000; end
[pts, wts] = amp_support(A, st);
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
[I, D] = amp_info(X, pts, wts, 4);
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
[pts, wts] = amp_support(A, st);
[~, D] = amp_info(st.xs(:), pts, wts, 2);
v = max(D(:, 2));
end


function v = g_at(A, st, x)
[pts, wts] = amp_support(A, st);
I = amp_info([x; A], pts, wts, 1);
v = I(1) - I(2);
end


function v = d_at(A, st, x, n)
[pts, wts] = amp_support(A, st);
[~, D] = amp_info(x, pts, wts, max(n, 1));
v = D(1, n);
end


function [v, x] = local_max(A, st, x0, half)
% value (and location) of the local maximum of g near x0 (bisection on g')
[pts, wts] = amp_support(A, st);
lo = max(x0 - half, 1e-9);  hi = min(x0 + half, A);
[~, Dl] = amp_info(lo, pts, wts, 1);  [~, Dh] = amp_info(hi, pts, wts, 1);
if Dl(1) > 0 && Dh(1) < 0
    for k = 1:60
        mid = (lo + hi)/2;  [~, Dm] = amp_info(mid, pts, wts, 1);
        if Dm(1) > 0, lo = mid; else, hi = mid; end
    end
    x = (lo + hi)/2;
else
    x = x0;
end
I = amp_info([x; A], pts, wts, 1);
v = I(1) - I(2);
end


function st1 = predict(A, st, dA)
% tangent dz/dA = -J^{-1} dE/dA (in the Newton variables of AMP_KKT_SOLVE), by solving at A + dA/2 from st
% and extrapolating linearly; for the binary input there is nothing to predict
if isempty(st.xs) && isempty(st.m0), st1 = st; return; end
[sh, ~, ok] = amp_kkt_solve(A + dA/2, st);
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
    sm = amp_kkt_solve(Am, sg);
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
sp = amp_kkt_solve(A + h, st);  sn = amp_kkt_solve(A - h, st);
slope = (best.fun(A + h, sp) - best.fun(A - h, sn))/(2*h);
switch best.kind
    case 'origin appearance'
        cond = sprintf('g''''(0) = %+.3e (< 0 expected)', d_at(A, st, 0, 2));
    case 'origin splitting'
        cond = sprintf('g''''''''(0) = %+.3e (< 0 expected)', d_at(A, st, 0, 4));
    case 'interior splitting'
        [pts, wts] = amp_support(A, st);
        [~, D] = amp_info(st.xs(:), pts, wts, 4);
        [~, k] = max(D(:, 2));
        cond = sprintf('at x_%d = %.6f: g'''''' = %+.3e, g'''''''' = %+.3e', k, st.xs(k), D(k, 3), D(k, 4));
    otherwise
        [~, xs] = local_max(A, st, best.x0, 2*grid);
        cond = sprintf('x* = %.6f, g''''(x*) = %+.3e', xs, d_at(A, st, xs, 2));
end
[pts, wts, amps, probs] = amp_support(A, st);
I = amp_info(A, pts, wts, 1);
rec = struct('name', sprintf('A%d', k), 'A', A, 'kind', best.kind, 'slope', slope, 'cond', cond, 'C', I, ...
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
    [s, ~, okn] = amp_kkt_solve(trials{i, 1}, trials{i, 2});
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
    [sb, ~, okr, e] = amp_kkt_solve(A1, t, [], 40, fix);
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
    [sm, ~, okr, e] = amp_kkt_solve(A1, t, [], 40, fix);
    if ~okr, return; end
    fm = e(end);
    if sign(fm) == sign(fl)
        ll = lm;  fl = fm;  sl = sm;  if side == -1, fh = fh/2; end;  side = -1;
    else
        lh = lm;  fh = fm;  if side == 1, fl = fl/2; end;  side = 1;
    end
    if abs(lh - ll) < 1e-12 || abs(fm) < 1e-15, break; end
end
[s, ~, ok] = amp_kkt_solve(A1, sm);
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
    [sb, ~, okr, e] = amp_kkt_solve(A1, t, [], 40, fix);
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
    [sm, ~, okr, e] = amp_kkt_solve(A1, t, [], 40, fix);
    if ~okr, return; end
    fm = e(2);
    if sign(fm) == sign(fl)
        ul = um;  fl = fm;  sl = sm;  if side == -1, fh = fh/2; end;  side = -1;
    else
        uh = um;  fh = fm;  if side == 1, fl = fl/2; end;  side = 1;
    end
    if abs(uh - ul) < 1e-13*max(1, um) || abs(fm) < 1e-14, break; end
end
[s, ~, ok] = amp_kkt_solve(A1, sm);
end


function write_tables(T, tr, f)
fid = fopen(f, 'w');
fprintf(fid, ['%% AC-AWGN CAID in floating point (matlab/amp_transitions.m; not a proof). Unit noise variance.\n' ...
              '%% A, C (nats), number of points, then amplitude:probability for the amplitudes >= 0 (total over\n' ...
              '%% the points of each amplitude; they sum to 1)\n']);
for i = 1:numel(T)
    np = 2*numel(T(i).amps) - (T(i).amps(1) == 0);
    fprintf(fid, '%.4f  %.9f  %2d ', T(i).A, T(i).C, np);
    fprintf(fid, ' %.7f:%.7f', [T(i).amps; T(i).probs]);
    fprintf(fid, '\n');
end
fclose(fid);
[d, b, e] = fileparts(f);
fid = fopen(fullfile(d, [b '_transitions' e]), 'w');
fprintf(fid, ['%% transitions (floating point; certified A1..A6 in docs/tables/caid_transitions_certified.txt):\n' ...
              '%% name, A, kind, slope of the transition function, normal-form condition, C (nats), then\n' ...
              '%% amplitude:probability of the input AT the transition (the new point has zero probability)\n']);
for i = 1:numel(tr)
    fprintf(fid, '%s  %.10f  %s  %+.4e  %s  %.9f ', tr(i).name, tr(i).A, tr(i).kind, tr(i).slope, tr(i).cond, tr(i).C);
    fprintf(fid, ' %.7f:%.7f', [tr(i).amps; tr(i).probs]);
    fprintf(fid, '\n');
end
fclose(fid);
end
