function m = keep_experiments(m, on)
% KEEP_EXPERIMENTS Switch off the experiments that are not in the mask ON.
% Their G-values are fixed, since no data determine them any more. The flux measurements are
% stored with the first experiment, so they move to the first one that is still on.
id = m.rates.flx.id; fix = m.rates.flx.fix;
for k = 1:numel(on)
    m.expts(k).on = on(k);
    if ~on(k), fix(startsWith(id, sprintf('g%02d_', k))) = true; end
end
m.rates.flx.fix = fix;
if ~on(1)
    m.expts(find(on, 1)).data_flx = m.expts(1).data_flx;
end
end
