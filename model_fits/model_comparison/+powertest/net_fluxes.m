function net = net_fluxes(m, val, reactions)
% NET_FLUXES Net fluxes of the reactions at the fluxes VAL of model M.
net = zeros(1, numel(reactions));
for k = 1:numel(reactions)
    forward = strcmp(m.rates.flx.id, [reactions{k} '.f']);
    backward = strcmp(m.rates.flx.id, [reactions{k} '.b']);
    net(k) = sum(val(forward)) - sum(val(backward));      % irreversible: no .b
end
end
