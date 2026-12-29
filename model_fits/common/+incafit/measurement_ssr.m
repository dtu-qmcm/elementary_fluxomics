function t = measurement_ssr(m, f)
% MEASUREMENT_SSR SSR of each MID and each flux measurement, from a new simulation at the fit.
[sim, h, is_mid] = incafit.simulated_mids(m, f);
k_max = length(f.mnt);
experiment = cell(k_max, 1); fragment = cell(k_max, 1);
[n, SSR] = deal(zeros(k_max, 1));
for k = 1:k_max
    experiment{k} = f.mnt(k).expt{1}; fragment{k} = f.mnt(k).id{1};
    r = f.mnt(k).res;
    res = r.val(:);
    if is_mid(k), res = (h(k) * sim{k} - r.data(:)) ./ r.std(:); end
    n(k) = numel(res); SSR(k) = sum(res .^ 2);
end
t = table(experiment, fragment, n, SSR);
end
