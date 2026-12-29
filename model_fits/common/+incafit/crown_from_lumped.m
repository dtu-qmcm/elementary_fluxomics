function m = crown_from_lumped(m, lumped, xch)
% CROWN_FROM_LUMPED A Crown 2015 network with split reactions, at the fluxes of a lumped fit.
% Reactions in both networks keep their fluxes. Of a split reaction, step 1 takes its fluxes and
% step 2 (release) its net flux at exchange flux XCH. Near equilibrium the release step does not
% change the labelling, so the model starts at the SSR of the lumped fit.
src = containers.Map(lumped.rates.flx.id, num2cell(lumped.rates.flx.val));
ids = m.rates.flx.id; val = m.rates.flx.val;
for k = 1:numel(ids)
    [rxn, dir] = strtok(ids{k}, '.');
    if isKey(src, ids{k})
        val(k) = src(ids{k});
    elseif endsWith(rxn, '_1')
        val(k) = flux_or_zero(src, [extractBefore(rxn, '_1') dir]);
    elseif endsWith(rxn, '_2')
        base = extractBefore(rxn, '_2');
        net = src([base '.f']) - flux_or_zero(src, [base '.b']);
        if strcmp(dir, '.b'), net = -net; end
        val(k) = xch + max(net, 0);
    elseif isKey(src, [rxn '.f'])
        val(k) = 0;                                    % irreversible in the lumped model
    else
        error('no lumped flux for %s', ids{k});
    end
end
m.rates.flx.val = val;
end


function x = flux_or_zero(src, id)
if isKey(src, id), x = src(id); else, x = 0; end
end
