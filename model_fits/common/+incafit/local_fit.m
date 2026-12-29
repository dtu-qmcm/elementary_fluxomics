function f = local_fit(m, reinit, seed)
% LOCAL_FIT One INCA fit from the model's fluxes. With REINIT, INCA first randomises them.
if nargin > 2, rng(seed); end
m.options.fit_starts = 1;
m.options.fit_reinit = nargin > 1 && reinit;
m.options.hpc_on = false;
evalc('f = estimate(m);');
end
