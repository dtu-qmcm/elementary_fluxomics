function [ssr, vals, seconds] = fit_cases(designs, cases, n_starts, seed, first)
% FIT_CASES Fit the lumped network to the noise-free data of every case, in parallel.
% Starts: the study's lumped fit ('fit') and the same with the overall energies of the truth
% ('matched'), in the order given by FIRST; further starts perturb the two in turn. The outputs
% are (case, start) arrays.
[ci, si] = ndgrid(1:numel(cases), 1:n_starts);
n_experiments = arrayfun(@(c) sum(c.on), cases(ci(:)));
[~, order] = sort(n_experiments(:), 'descend');           % the long fits first
job_case = ci(order); job_start = si(order);
[job_ssr, job_seconds] = deal(nan(numel(order), 1)); job_vals = cell(numel(order), 1);
D = parallel.pool.Constant(designs); C = parallel.pool.Constant(cases);
parfor i = 1:numel(order)
    t0 = tic;
    c = C.Value(job_case(i)); d = D.Value(c.design); s = job_start(i);
    m = incafit.keep_experiments(powertest.with_data(d.lumped, c.data), c.on);
    if (mod(s, 2) == 1) == strcmp(first, 'fit')
        m.rates.flx.val = d.lumped_val;
    else
        m.rates.flx.val = c.matched;
    end
    if s > 2, m = incafit.perturb(m, seed + 1000 * job_case(i) + s); end
    [job_ssr(i), job_vals{i}] = powertest.fit(m);
    job_seconds(i) = toc(t0);
end
[ssr, seconds] = deal(nan(size(ci))); vals = cell(size(ci));
ssr(order) = job_ssr; seconds(order) = job_seconds; vals(order) = job_vals;
end
