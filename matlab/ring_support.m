function [pts, wts, amps, probs] = ring_support(R, st)
%RING_SUPPORT  Rings and probabilities of the input described by st (see RING_KKT_SOLVE): a mass st.m0 at the
%origin (if not empty), rings of radii st.xs with masses st.ms, and the outer ring R with the rest.
%   pts, wts: radii (0 if the origin is in the support, x_1..x_n, R) and their probabilities;
%   amps, probs: the same (for the interface of AMP_SUPPORT).

xs = st.xs(:).';  ms = st.ms(:).';
w = 1 - sum(ms) - sum(st.m0);
if isempty(st.m0)
    pts = [xs, R];  wts = [ms, w];
else
    pts = [0, xs, R];  wts = [st.m0, ms, w];
end
amps = pts;  probs = wts;
end
