function m = leighty2012_combined_u13c_mechanistic_nested(m, lumped, xch)
% LEIGHTY2012_COMBINED_U13C_MECHANISTIC_NESTED The mechanistic model at the lumped model's fluxes: every shared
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
v('v4_1.f') = L('v4.f');
v('v4_1.b') = L('v4.b');
net = 1 * (L('v4.f') - L('v4.b'));
v('v4_2.f') = xch + max(net, 0);
net = 1 * (L('v4.f') - L('v4.b'));
v('v4_2.b') = xch + max(-net, 0);
v('v23_1.f') = L('v23.f');
v('v23_1.b') = L('v23.b');
net = 1 * (L('v23.f') - L('v23.b'));
v('v23_2.f') = xch + max(net, 0);
net = 1 * (L('v23.f') - L('v23.b'));
v('v23_2.b') = xch + max(-net, 0);
v('v31_1.f') = L('v31.f');
v('v31_1.b') = 0;
net = 1 * (L('v31.f') - L('v31.b'));
v('v31_2.f') = xch + max(net, 0);
net = 1 * (L('v31.f') - L('v31.b'));
v('v31_2.b') = xch + max(-net, 0);
v('v32_1.f') = L('v32.f');
v('v32_1.b') = 0;
net = 1 * (L('v32.f') - L('v32.b'));
v('v32_2.f') = xch + max(net, 0);
net = 1 * (L('v32.f') - L('v32.b'));
v('v32_2.b') = xch + max(-net, 0);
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
