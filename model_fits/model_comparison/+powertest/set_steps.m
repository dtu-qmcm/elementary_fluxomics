function [m, nets] = set_steps(m, d, energy)
% SET_STEPS The mechanistic model with its two-step reactions at the given energies.
% The backward flux of each step becomes net / (exp(-dG/RT) - 1); the net fluxes stay. NETS lists
% them for [FBA ICDH MaeB MaeA] (NaN if the network has no such enzyme).
ENZYMES = {'FBA', 'ICDH', 'MaeB', 'MaeA'};
ids = m.rates.flx.id; val = m.rates.flx.val;
at = @(id) find(strcmp(ids, id));
nets = nan(1, 4);
fixation = 0;                                   % extra CO2 taken from CO2.int
for e = 1:4
    if ~isfield(d.steps, ENZYMES{e}), continue, end
    r = d.steps.(ENZYMES{e});
    f1 = at([r '_1.f']); b1 = at([r '_1.b']);
    f2 = at([r '_2.f']); b2 = at([r '_2.b']);
    separate = isempty(b1);                     % the reverse of step 1 is its own reaction
    if separate, b1 = at([r '_1b.f']); end
    if numel(b1) ~= 1 || numel(f1) ~= 1, error('%s: steps not found', r); end
    net = val(f2) - val(b2);
    if net < 0, error('%s runs backwards', r); end
    nets(e) = net;
    back = net ./ expm1(energy.(ENZYMES{e}) / incafit.RT());
    if separate, fixation = fixation + back(1) - val(b1); end
    val([b1 b2]) = back;
    val([f1 f2]) = net + back;
end
m.rates.flx.val = powertest.co2_supply(ids, val, fixation, d.co2_out);

evalc('balanced = mod2stoich(m);');
moved = max(abs(balanced(:) - m.rates.flx.val(:)));
if moved > 1e-2, error('%s/%s: the truth does not balance (%g)', d.study, d.fit, moved); end
end
