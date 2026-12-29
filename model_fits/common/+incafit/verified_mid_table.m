function [mids, ssr, ssr_unscaled] = verified_mid_table(m, f)
% VERIFIED_MID_TABLE Measured MIDs against a new simulation at the fit's fluxes, with the
% weighted residuals with and without the scaling factor of each MID. The SSRs include the flux
% measurements.
[sim, h, is_mid] = incafit.simulated_mids(m, f);
rows = {}; flux_ssr = 0;
for k = 1:length(f.mnt)
    r = f.mnt(k).res;
    if ~is_mid(k), flux_ssr = flux_ssr + sum(r.val .^ 2); continue, end
    for i = 1:numel(r.data)
        rows(end + 1, :) = {f.mnt(k).expt{1}, f.mnt(k).id{1}, str2double(r.peak{i}(2:end)), ...
                            r.data(i), sim{k}(i), h(k), ...
                            (h(k) * sim{k}(i) - r.data(i)) / r.std(i), ...
                            (sim{k}(i) - r.data(i)) / r.std(i)}; %#ok<AGROW>
    end
end
mids = cell2table(rows, 'VariableNames', {'experiment', 'fragment', 'isotopologue', ...
                  'measured', 'simulated', 'scaling', 'wres', 'wres_unscaled'});
ssr = sum(mids.wres .^ 2) + flux_ssr;
ssr_unscaled = sum(mids.wres_unscaled .^ 2) + flux_ssr;
end
