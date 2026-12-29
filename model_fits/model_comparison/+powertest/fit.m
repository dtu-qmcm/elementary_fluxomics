function [ssr, val] = fit(m)
% FIT One local INCA fit from the model's fluxes: the SSR, simulated again at the fitted fluxes
% VAL. A failed fit gives Inf.
ssr = Inf; val = m.rates.flx.val;
try
    fitted = fit2mod(m, incafit.local_fit(m));
    val = fitted.rates.flx.val;
    ssr = powertest.ssr_at(m, val);
catch err
    fprintf('fit failed: %s\n', err.message);
end
end
