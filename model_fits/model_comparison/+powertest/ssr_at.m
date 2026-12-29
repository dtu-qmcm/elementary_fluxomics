function total = ssr_at(m, val)
% SSR_AT SSR of the model at the fluxes VAL, each MID with its least-squares scaling factor.
m.rates.flx.val = val;
evalc('s = simulate(m);');
ids = [s.id]; expts = [s.expt];
total = 0;
for e = 1:length(m.expts)
    x = m.expts(e);
    if ~x.on, continue, end
    fragments = [x.data_ms.id];
    for k = 1:numel(fragments)
        j = find(strcmp(ids, fragments{k}) & strcmp(expts, x.id{1}));
        d = x.data_ms(k).idvs.val(:); sd = x.data_ms(k).idvs.std(:);
        v = s(j).val(:); v = v(1:numel(d));
        ok = ~isnan(d); d = d(ok); v = v(ok);
        sd = sd(ok) / sum(d); d = d / sum(d);             % INCA normalises each MID to sum 1
        h = sum(v .* d ./ sd .^ 2) / sum(v .^ 2 ./ sd .^ 2);
        total = total + sum(((h * v - d) ./ sd) .^ 2);
    end
    if ~isempty(x.data_flx)
        net = powertest.net_fluxes(m, val, [x.data_flx.id]);
        measured = x.data_flx.val(:); sd = x.data_flx.std(:);
        total = total + sum(((net(:) - measured) ./ sd) .^ 2);
    end
end
if ~isfinite(total), total = Inf; end
end
