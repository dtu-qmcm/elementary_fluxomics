function data = simulate_data(m, target)
% SIMULATE_DATA Noise-free data of the model at its fluxes, laid out as the measurements of TARGET:
% data.ms{experiment}{fragment}, data.flx{experiment} and data.expt (experiment ids).
evalc('s = simulate(m);');
ids = [s.id]; expts = [s.expt];
n = length(target.expts);
data = struct('ms', {cell(1, n)}, 'flx', {cell(1, n)}, 'expt', {cell(1, n)});
for e = 1:n
    x = target.expts(e);
    data.expt{e} = x.id{1};
    fragments = [x.data_ms.id];
    for k = 1:numel(fragments)
        j = find(strcmp(ids, fragments{k}) & strcmp(expts, x.id{1}));
        if numel(j) ~= 1, error('%s %s: %d simulations', x.id{1}, fragments{k}, numel(j)); end
        measured = x.data_ms(k).idvs.val;
        v = s(j).val(:); v = reshape(v(1:numel(measured)), size(measured));
        v(isnan(measured)) = NaN;
        data.ms{e}{k} = v;
    end
    if ~isempty(x.data_flx)
        data.flx{e} = powertest.net_fluxes(m, m.rates.flx.val, [x.data_flx.id]);
    end
end
end
