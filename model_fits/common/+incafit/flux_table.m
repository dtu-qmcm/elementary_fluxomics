function t = flux_table(f)
% FLUX_TABLE Net and exchange fluxes (with INCA's local standard errors), forward and backward
% fluxes and dG (kJ/mol) of every network reaction. The G-value pseudo-reactions are left out.
p = f.par;
type = p.type(:); val = p.val(:); sd = p.std(:);
rxn = regexprep(p.id(:), ' (net|exch)$', '');
is_net = strcmp(type, 'Net flux'); is_exch = strcmp(type, 'Exch flux');
is_g = ~cellfun(@isempty, regexp(rxn, '^g\d\d_', 'once'));
reaction = unique(rxn((is_net | is_exch) & ~is_g), 'stable');

n = numel(reaction);
[net, net_sd, xch, xch_sd, v_f, v_b, dG] = deal(nan(n, 1));
reversible = false(n, 1);
for k = 1:n
    here = strcmp(rxn, reaction{k});
    net(k) = val(here & is_net); net_sd(k) = sd(here & is_net);
    reversible(k) = any(here & is_exch);
    if reversible(k)
        xch(k) = val(here & is_exch); xch_sd(k) = sd(here & is_exch);
        v_f(k) = xch(k) + max(net(k), 0);
        v_b(k) = xch(k) + max(-net(k), 0);
        dG(k) = -incafit.RT() * log(v_f(k) / v_b(k));
    else
        v_f(k) = net(k);
        v_b(k) = 0;
    end
end
t = table(reaction, reversible, net, net_sd, xch, xch_sd, v_f, v_b, dG);
end
