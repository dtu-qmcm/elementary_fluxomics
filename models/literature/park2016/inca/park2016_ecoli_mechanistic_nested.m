function m = park2016_ecoli_mechanistic_nested(m, lumped, xch)
% PARK2016_ECOLI_MECHANISTIC_NESTED The mechanistic model at the lumped model's fluxes: every shared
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
v('fba_1.f') = L('fba.f');
v('fba_1.b') = L('fba.b');
net = 1 * (L('fba.f') - L('fba.b'));
v('fba_2.f') = xch + max(net, 0);
net = 1 * (L('fba.f') - L('fba.b'));
v('fba_2.b') = xch + max(-net, 0);
v('icdh_1.f') = L('icdh.f');
v('icdh_1.b') = L('icdh.b');
net = 1 * (L('icdh.f') - L('icdh.b'));
v('icdh_2.f') = xch + max(net, 0);
net = 1 * (L('icdh.f') - L('icdh.b'));
v('icdh_2.b') = xch + max(-net, 0);
v('me_1.f') = L('me.f');
v('me_1.b') = L('me.b');
net = 1 * (L('me.f') - L('me.b'));
v('me_2.f') = xch + max(net, 0);
net = 1 * (L('me.f') - L('me.b'));
v('me_2.b') = xch + max(-net, 0);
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
