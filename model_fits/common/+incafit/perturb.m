function m = perturb(m, seed)
% PERTURB Scale each free net flux by U(0.5, 1.5) and each exchange flux by 10^U(-1, 1), then
% project the fluxes back onto the steady state.
rng(seed);
id = m.rates.flx.id; v = m.rates.flx.val; fix = m.rates.flx.fix;
for k = reshape(find(endsWith(id, '.f') & ~fix), 1, [])
    j = find(strcmp(id, [id{k}(1:end - 2) '.b']));
    if isempty(j)
        v(k) = v(k) * (0.5 + rand);
    else
        net = (v(k) - v(j)) * (0.5 + rand);
        xch = max(min(v(k), v(j)), 1e-3) * 10 ^ (2 * rand - 1);
        v(k) = xch + max(net, 0);
        v(j) = xch + max(-net, 0);
    end
end
m.rates.flx.val = min(max(v, m.rates.flx.lb), m.rates.flx.ub);
evalc('m.rates.flx.val = mod2stoich(m)'';');
end
