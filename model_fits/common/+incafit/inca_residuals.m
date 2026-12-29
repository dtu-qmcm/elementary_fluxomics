function [mids, flx, ssr_unscaled] = inca_residuals(f)
% INCA_RESIDUALS Measured and fitted MIDs and fluxes, from the residuals INCA stores in the fit
% (fitted MID = scaling factor * simulated MID). SSR_UNSCALED sets every scaling factor to 1.
is_norm = strcmp(f.par.type, 'Norm');
norm_ids = f.par.id(is_norm); norm_val = f.par.val(is_norm);
rows = {}; frows = {};
for k = 1:length(f.mnt)
    r = f.mnt(k).res; expt = f.mnt(k).expt{1}; ids = f.mnt(k).id;
    if ~strcmp(f.mnt(k).type{1}, 'MS')
        for i = 1:numel(r.val)
            frows(end + 1, :) = {ids{min(i, numel(ids))}, r.data(i), r.std(i), r.fit(i), ...
                                 r.val(i)}; %#ok<AGROW>
        end
        continue
    end
    h = norm_val(strcmp(norm_ids, sprintf('%s %s  norm', expt, ids{1})));
    if isempty(h), h = 1; end
    for i = 1:numel(r.val)
        sim = r.fit(i) / h;
        rows(end + 1, :) = {expt, ids{1}, str2double(r.peak{i}(2:end)), r.data(i), r.std(i), ...
                            sim, h, r.val(i), (sim - r.data(i)) / r.std(i)}; %#ok<AGROW>
    end
end
mids = cell2table(rows, 'VariableNames', {'experiment', 'fragment', 'isotopologue', ...
                  'measured', 'sd', 'simulated', 'scaling', 'wres', 'wres_unscaled'});
flx = cell2table(frows, 'VariableNames', {'reaction', 'measured', 'sd', 'fitted', 'wres'});
ssr = sum(mids.wres .^ 2) + sum(flx.wres .^ 2);
if abs(ssr - f.chi2) > 1e-6 * max(f.chi2, 1)
    warning('SSR rebuilt from the residuals (%.6f) differs from INCA''s (%.6f)', ssr, f.chi2);
end
ssr_unscaled = sum(mids.wres_unscaled .^ 2) + sum(flx.wres .^ 2);
end
