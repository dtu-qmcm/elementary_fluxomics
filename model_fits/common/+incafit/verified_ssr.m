function ssr = verified_ssr(m, f)
% VERIFIED_SSR SSR of the model simulated again at the fit's fluxes; Inf if that fails.
try
    t = incafit.measurement_ssr(m, f);
    ssr = sum(t.SSR);
    if ~isfinite(ssr), ssr = Inf; end
catch
    ssr = Inf;
end
end
