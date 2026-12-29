function [sim, h, is_mid] = simulated_mids(m, f)
% SIMULATED_MIDS Simulate the model again at the fluxes of fit F.
% For every measurement of f.mnt: the simulated MID, its least-squares scaling factor H, and
% whether it is an MID at all. INCA's own list of scaling factors is not used, because its
% entries do not always belong to the MID of the same name.
evalc('s = simulate(fit2mod(m, f));');
ids = [s.id]; expts = [s.expt];
n = length(f.mnt);
sim = cell(n, 1); h = nan(n, 1); is_mid = false(n, 1);
for k = 1:n
    if ~strcmp(f.mnt(k).type{1}, 'MS'), continue, end
    is_mid(k) = true;
    r = f.mnt(k).res;
    j = find(strcmp(ids, f.mnt(k).id{1}) & strcmp(expts, f.mnt(k).expt{1}), 1);
    mass = cellfun(@(p) str2double(p(2:end)), r.peak(:));    % INCA drops unmeasured masses
    v = s(j).val(:); v = v(mass + 1);
    d = r.data(:); w = 1 ./ r.std(:) .^ 2;
    sim{k} = v;
    h(k) = sum(w .* v .* d) / sum(w .* v .^ 2);
end
end
