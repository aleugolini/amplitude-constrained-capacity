function ring_write_tables(T, tr, f)
%RING_WRITE_TABLES  Writes the grid T and the transitions tr of RING_TRANSITIONS as text: f (one row per grid
%point) and f with suffix _transitions (one row per transition). Also used to write merged runs.
%
%   See also RING_TRANSITIONS.

fid = fopen(f, 'w');
fprintf(fid, ['%% Peak-limited quadrature AWGN channel, optimal ring input in floating point (matlab/ring_transitions.m;\n' ...
              '%% not a proof). Unit noise variance per real dimension, peak SNR R^2/2.\n' ...
              '%% R, P/N (dB), C (nats), number of rings (a mass at the origin counts as one), then radius:probability\n']);
for i = 1:numel(T)
    np = numel(T(i).amps);
    fprintf(fid, '%.4f  %7.4f  %.9f  %2d ', T(i).A, 10*log10(T(i).A^2/2), T(i).C, np);
    fprintf(fid, ' %.7f:%.7f', [T(i).amps; T(i).probs]);
    fprintf(fid, '\n');
end
fclose(fid);
[d, b, e] = fileparts(f);
fid = fopen(fullfile(d, [b '_transitions' e]), 'w');
fprintf(fid, ['%% transitions (floating point; certified R2..R5 in docs/tables/caid_transitions_certified.txt):\n' ...
              '%% name, R, kind ("origin splitting": the mass at the origin opens into a ring), slope of the transition\n' ...
              '%% function, normal-form condition, C (nats), then radius:probability of the input AT the transition\n']);
for i = 1:numel(tr)
    fprintf(fid, '%s  %.10f  %s  %+.4e  %s  %.9f ', tr(i).name, tr(i).A, tr(i).kind, tr(i).slope, tr(i).cond, tr(i).C);
    fprintf(fid, ' %.7f:%.7f', [tr(i).amps; tr(i).probs]);
    fprintf(fid, '\n');
end
fclose(fid);
end
