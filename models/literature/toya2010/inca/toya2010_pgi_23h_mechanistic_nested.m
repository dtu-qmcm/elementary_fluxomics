function m = toya2010_pgi_23h_mechanistic_nested(m, lumped, xch)
% TOYA2010_PGI_23H_MECHANISTIC_NESTED The mechanistic model at the lumped model's fluxes: every shared
% flux (G-value pseudo-reactions included) is copied, each elementary step takes its
% reaction's flux, and each release step sits at exchange flux XCH.
% Written by model_fits/fluxomics/literature_to_inca.py; do not edit by hand.
src = containers.Map(lumped.rates.flx.id, num2cell(lumped.rates.flx.val));
L = @(k) lookup(src, k);
ids = m.rates.flx.id;
val = m.rates.flx.val;
done = false(size(ids));
for k = 1:numel(ids)
    if isKey(src, ids{k}), val(k) = src(ids{k}); done(k) = true; end
end
v = containers.Map();
v('r5_1.f') = L('r5.f');
v('r5_1.b') = L('r5.b');
net = 1 * (L('r5.f') - L('r5.b'));
v('r5_2.f') = xch + max(net, 0);
net = 1 * (L('r5.f') - L('r5.b'));
v('r5_2.b') = xch + max(-net, 0);
v('r16_1.f') = L('r16.f');
v('r16_1.b') = 0;
net = 1 * (L('r16.f') - L('r16.b'));
v('r16_2.f') = xch + max(net, 0);
net = 1 * (L('r16.f') - L('r16.b'));
v('r16_2.b') = xch + max(-net, 0);
v('r27_1.f') = L('r27.f');
v('r27_1.b') = 0;
net = 1 * (L('r27.f') - L('r27.b'));
v('r27_2.f') = xch + max(net, 0);
net = 1 * (L('r27.f') - L('r27.b'));
v('r27_2.b') = xch + max(-net, 0);
for k = 1:numel(ids)
    if isKey(v, ids{k}), val(k) = v(ids{k}); done(k) = true; end
end
if ~all(done), error('no nested value for %s', strjoin(ids(~done), ' ')); end
% The values balance by construction. mod2stoich is not called: at exchange fluxes of
% 1e4 its LSQLIN projection can stop early and move the start away from the lumped fit.
m.rates.flx.val = val;
end

function x = lookup(src, k)
% Lumped flux value, 0 for a backward flux the lumped model does not have.
if isKey(src, k), x = src(k); else, x = 0; end
end
