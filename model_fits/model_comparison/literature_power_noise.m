function literature_power_noise()
% LITERATURE_POWER_NOISE Power of six cases from noisy simulated data.
%
% Checks the power that literature_power.py computes from the signal lambda, without assuming a
% chi2 distribution: exchange fluxes sit at their bounds, so without the mechanism the SSR drop is
% smaller than chi2(dk). Run literature_power_screen.m first.
%
% For each of CASES, N_DATA data sets are drawn with the study's SDs from
%   without   the study's lumped fit (once per design)
%   with      the mechanistic truth of the scenario
% and both networks are fitted to each. The drop that 5% of the 'without' data sets exceed is the
% detection threshold.
%
% Output: results/model_fits/literature_power/noise.csv, one row per data set.
% Run from the repository root:
%   matlab -batch "addpath('model_fits/model_comparison'); literature_power_noise"

N_WORKERS = 12;
N_DATA = 60;
RNG_SEED = 2028;
NESTED_XCH = 1e4;
CASES = {'long2019', 'tpia', 'crown'; 'long2019', 'tpia', 'strong'; ...
         'long2019', 'wt', 'crown'; 'leighty2013', 'complete_mfa', 'crown'; ...
         'gonzalez2017', 'aerobic_xylose', 'crown'; 'long2016', 'wt_glc16', 'crown'};

addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'common'));
out = powertest.setup(N_WORKERS);
screen = load(fullfile(out, 'screen_fits.mat'), 'cases').cases;
designs = powertest.designs(CASES(:, 2));

jobs = struct([]);
for c = 1:size(CASES, 1)
    [study, fit, scenario] = CASES{c, :};
    d = designs(strcmp({designs.study}, study) & strcmp({designs.fit}, fit));
    x = screen(strcmp({screen.study}, study) & strcmp({screen.fit}, fit) ...
               & strcmp({screen.scenario}, scenario));
    if numel(x) ~= 1 || numel(d) ~= 1, error('%s/%s %s not found', study, fit, scenario); end
    if find(strcmp(CASES(:, 2), fit), 1) == c        % the first case of this design
        truth = d.nested(d.mechanistic, d.lumped_model, NESTED_XCH);
        jobs = [jobs, struct('d', d, 'mechanism', 'without', 'scenario', 'none', ...
                'data', powertest.simulate_data(truth, d.lumped), ...
                'truth', truth.rates.flx.val, 'lumped_starts', {{d.lumped_val}})]; %#ok<AGROW>
    end
    jobs = [jobs, struct('d', d, 'mechanism', 'with', 'scenario', scenario, 'data', x.data, ...
            'truth', x.truth, 'lumped_starts', {{x.matched, x.best_val}})]; %#ok<AGROW>
end

[job, i] = ndgrid(1:numel(jobs), 1:N_DATA);
job = job(:); i = i(:);
[SSR_lumped, SSR_mechanistic] = deal(nan(numel(job), 1));
J = parallel.pool.Constant(jobs);
parfor t = 1:numel(job)
    j = J.Value(job(t));
    data = add_noise(j.data, j.d.lumped, RNG_SEED + 1000 * job(t) + i(t));
    [SSR_lumped(t), SSR_mechanistic(t)] = fit_both(j, data, NESTED_XCH);
end

d = [jobs(job).d];
t = table({d.study}', {d.fit}', {jobs(job).mechanism}', {jobs(job).scenario}', i, SSR_lumped, ...
          SSR_mechanistic, SSR_lumped - SSR_mechanistic, 'VariableNames', {'study', 'fit', ...
          'mechanism', 'scenario', 'i', 'SSR_lumped', 'SSR_mechanistic', 'drop'});
writetable(t, fullfile(out, 'noise.csv'));
end


function data = add_noise(data, m, seed)
% Normal errors with the SDs of the model's measurements.
rng(seed);
for e = 1:numel(data.ms)
    x = m.expts(e);
    for k = 1:numel(data.ms{e})
        v = data.ms{e}{k};
        data.ms{e}{k} = v + x.data_ms(k).idvs.std .* randn(size(v));
    end
    if ~isempty(data.flx{e})
        v = data.flx{e};
        data.flx{e} = v + reshape(x.data_flx.std, size(v)) .* randn(size(v));
    end
end
end


function [ssr_lumped, ssr_mechanistic] = fit_both(j, data, nested_xch)
% Best SSR of both networks. The mechanistic one starts from the truth and from the lumped fit.
lumped = powertest.with_data(j.d.lumped, data);
mechanistic = powertest.with_data(j.d.mechanistic, data);
ssr_lumped = Inf; best = j.d.lumped_val;
for start = j.lumped_starts
    lumped.rates.flx.val = start{1};
    [ssr, val] = powertest.fit(lumped);
    if ssr < ssr_lumped, ssr_lumped = ssr; best = val; end
end
lumped.rates.flx.val = best;
nested = j.d.nested(mechanistic, lumped, nested_xch);
mechanistic.rates.flx.val = j.truth;
ssr_mechanistic = min(powertest.fit(mechanistic), powertest.fit(nested));
end
