function t = fit_statistics(f, ssr, n_meas)
% FIT_STATISTICS One table row: measurements, free parameters (and how many of them are scaling
% factors), degrees of freedom, 95% chi2 range, and whether the SSR is below its upper end.
n_params = sum(f.par.free);
n_scaling = sum(f.par.free & strcmp(f.par.type, 'Norm'));
dof = f.dof;
chi2_lo = chi2inv(0.025, dof);           % NaN without degrees of freedom
chi2_hi = chi2inv(0.975, dof);
accepted = ssr <= chi2_hi;
t = table(n_meas, n_params, n_scaling, dof, chi2_lo, chi2_hi, accepted);
end
