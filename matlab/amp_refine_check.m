function R = amp_refine_check(ks, NGHs, outfile)
%AMP_REFINE_CHECK  Sensitivity of the floating-point transitions A7..A20 to the quadrature order (not a proof).
%
%   R = AMP_REFINE_CHECK(ks, NGHs) relocates the transitions A_k, k in ks (default 7:20), listed in
%   docs/tables/caid_real_table_matlab_transitions.txt, with the Gauss-Hermite rule of AMP_INFO at each order in
%   NGHs (default [160 240 320]). For each order, the input AT the transition from the table is the starting
%   guess; the root of the transition function along the branch (g(0) = I(0) - I(A) at an appearance, g''(0)
%   at a splitting) is found by FZERO in A, with the stationarity system solved by AMP_KKT_SOLVE at every
%   evaluation. R(i, j) is the root for ks(i) and NGHs(j); the table values are in R0 (printed). The spread
%   across the orders, together with the change of the root under a perturbation of the Newton tolerance,
%   estimates the floating-point error of the tabulated transitions.
%
%   Example: R = amp_refine_check(7:20, [160 240 320], '../runs/float_refine_20261213/refine.txt');

if nargin < 1 || isempty(ks), ks = 7:20; end
if nargin < 2 || isempty(NGHs), NGHs = [160 240 320]; end
if nargin < 3, outfile = ''; end
here = fileparts(mfilename('fullpath'));
tab = parse_table(fullfile(here, '..', 'docs', 'tables', 'caid_real_table_matlab_transitions.txt'));
R = nan(numel(ks), numel(NGHs) + 1);
F = nan(numel(ks), numel(NGHs) + 1);
lines = {};
for i = 1:numel(ks)
    t = tab(ks(i));
    for j = 1:numel(NGHs) + 1
        if j <= numel(NGHs), setappdata(0, 'amp_info_NGH', NGHs(j)); tol = 1e-12;
        else, setappdata(0, 'amp_info_NGH', NGHs(end)); tol = 1e-10; end   % last column: looser Newton tolerance
        clear amp_info
        [R(i, j), F(i, j)] = locate(t, tol);
    end
    d = R(i, :) - t.A;
    lines{end+1} = sprintf('A%-2d %-18s table %.10f | %s | spread %.1e', ks(i), t.kind, t.A, ...
        strjoin(arrayfun(@(v) sprintf('%+.1e', v), d, 'UniformOutput', false), ' '), max(R(i, :)) - min(R(i, :))); %#ok<AGROW>
    fprintf('%s\n', lines{end});
end
rmappdata(0, 'amp_info_NGH');  clear amp_info
if ~isempty(outfile)
    fid = fopen(outfile, 'w');
    fprintf(fid, '%% amp_refine_check: root minus table value, for NGH = %s, then NGH = %d with Newton tol 1e-10\n', ...
        mat2str(NGHs), NGHs(end));
    fprintf(fid, '%s\n', lines{:});
    fclose(fid);
end
end


function [Astar, fval] = locate(t, tol)
st0 = t.st;
f = @(A) tfun(A, st0, t.kind, tol);
opts = optimset('TolX', 1e-15, 'Display', 'off');
h = 2e-6;
[Astar, fval] = fzero(f, [t.A - h, t.A + h], opts);
end


function v = tfun(A, st0, kind, tol)
st = amp_kkt_solve(A, st0, tol);
[pts, wts] = amp_support(A, st);
if strcmp(kind, 'appearance')
    I = amp_info([0; A], pts, wts, 1);  v = I(1) - I(2);
else
    [~, D] = amp_info(0, pts, wts, 2);   v = D(1, 2);
end
end


function tab = parse_table(file)
txt = fileread(file);
L = regexp(txt, '\n', 'split');
tab = struct('A', {}, 'kind', {}, 'st', {});
for k = 1:numel(L)
    s = strtrim(L{k});
    if isempty(s) || s(1) == '%', continue; end
    tok = regexp(s, '^A(\d+)\s+([\d.]+)\s+origin (appearance|splitting)', 'tokens', 'once');
    if isempty(tok), continue; end
    idx = str2double(tok{1});
    pairs = regexp(s, '([\d.]+):([\d.]+)', 'tokens');
    amps = cellfun(@(c) str2double(c{1}), pairs);  probs = cellfun(@(c) str2double(c{2}), pairs);
    st = struct('xs', zeros(1, 0), 'ms', zeros(1, 0), 'm0', []);
    inner = amps(1:end-1);  pin = probs(1:end-1);
    if strcmp(tok{3}, 'splitting')
        st.m0 = pin(1);  inner = inner(2:end);  pin = pin(2:end);     % the origin (amplitude 0) is in the support
    end
    st.xs = inner;  st.ms = pin;
    tab(idx) = struct('A', str2double(tok{2}), 'kind', tok{3}, 'st', st);
end
end
