function val = matched_start(d, energy)
% MATCHED_START Fluxes of the lumped network with the net fluxes of the truth and, in every split
% reaction it can run backwards, the overall energy of the truth.
ids = d.lumped.rates.flx.id; val = d.lumped_val;
fixation = 0;
for name = fieldnames(d.steps)'
    enzyme = name{1}; r = d.steps.(enzyme);
    separate = isfield(d.back, enzyme);         % the reverse is its own reaction
    f = strcmp(ids, [r '.f']); b = strcmp(ids, [r '.b']);
    if separate, b = strcmp(ids, [d.back.(enzyme) '.f']); end
    if ~any(b), continue, end                   % irreversible in the lumped network
    net = val(f) - val(b);
    back = net / expm1(sum(energy.(enzyme)) / incafit.RT());
    if separate, fixation = fixation + back - val(b); end
    val(b) = back;
    val(f) = net + back;
end
val = powertest.co2_supply(ids, val, fixation, d.co2_out);
end
