function m = long2019_tpia_mechanistic_nested(m, lumped, xch)
% LONG2019_TPIA_MECHANISTIC_NESTED The mechanistic model at the lumped model's fluxes: every shared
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
v('v5_1.f') = L('v5.f');
v('v5_1.b') = L('v5.b');
net = 1 * (L('v5.f') - L('v5.b'));
v('v5_2.f') = xch + max(net, 0);
net = 1 * (L('v5.f') - L('v5.b'));
v('v5_2.b') = xch + max(-net, 0);
v('v24_1.f') = L('v24.f');
v('v24_1b.f') = L('v25.f');
net = 1 * (L('v24.f') - L('v24.b')) + -1 * (L('v25.f') - L('v25.b'));
v('v24_2.f') = xch + max(net, 0);
net = 1 * (L('v24.f') - L('v24.b')) + -1 * (L('v25.f') - L('v25.b'));
v('v24_2.b') = xch + max(-net, 0);
v('v34_1.f') = L('v34.f');
v('v34_1b.f') = 0;
net = 1 * (L('v34.f') - L('v34.b'));
v('v34_2.f') = xch + max(net, 0);
net = 1 * (L('v34.f') - L('v34.b'));
v('v34_2.b') = xch + max(-net, 0);
v('v35_1.f') = L('v35.f');
v('v35_1b.f') = 0;
net = 1 * (L('v35.f') - L('v35.b'));
v('v35_2.f') = xch + max(net, 0);
net = 1 * (L('v35.f') - L('v35.b'));
v('v35_2.b') = xch + max(-net, 0);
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
