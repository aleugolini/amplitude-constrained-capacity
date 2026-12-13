function [pts, wts, amps, probs] = amp_support(A, st)
%AMP_SUPPORT  Support points and probabilities of the symmetric input described by st (see AMP_KKT_SOLVE).
%
%   pts, wts: all the points (-A, -x_n, ..., [0], ..., x_n, A) and their probabilities;
%   amps, probs: the amplitudes >= 0 (0 if in the support, x_1..x_n, A) and their total probabilities
%   (both points of a pair, both of +-A), which sum to 1.

xs = st.xs(:).';  ms = st.ms(:).';
w = (1 - sum(ms) - sum(st.m0))/2;
if isempty(st.m0)
    pts = [-A, -fliplr(xs), xs, A];
    wts = [w, fliplr(ms)/2, ms/2, w];
    amps = [xs, A];  probs = [ms, 2*w];
else
    pts = [-A, -fliplr(xs), 0, xs, A];
    wts = [w, fliplr(ms)/2, st.m0, ms/2, w];
    amps = [0, xs, A];  probs = [st.m0, ms, 2*w];
end
end
