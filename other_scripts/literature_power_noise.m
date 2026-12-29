function literature_power_noise()
% LITERATURE_POWER_NOISE Power of single designs from noisy simulated data.
%
% Checks the power that literature_power.py computes from the noise-free signal lambda
% (literature_power_screen.m, run first), without assuming a chi2 distribution: exchange fluxes
% sit at their bounds, so the SSR drop without the mechanism is smaller than chi2(dk).
% For each case of CASES, N_DATA data sets are drawn with the study's SDs from
%   'without'  the study's lumped fit
%   'with'     the mechanistic truth of the scenario
% and both networks are fitted to each. Starts: lumped, its fluxes in the truth and the best
% noise-free fit; mechanistic, the truth and the nested model of the lumped fit just found.
% The drop exceeded by 5% of the 'without' data sets is the detection threshold.
%
% Output: results/other_scripts/literature_power/noise.csv, one row per data set.
% Run from the repository root: matlab -batch "addpath('other_scripts'); literature_power_noise"

N_WORKERS = 12;
N_DATA = 60;
RNG_SEED = 2028;
NESTED = 1e4;
CASES = {'long2019', 'tpia', 'crown'; 'long2019', 'tpia', 'strong'; ...
         'long2019', 'wt', 'crown'; 'leighty2013', 'complete_mfa', 'crown'; ...
         'gonzalez2017', 'aerobic_xylose', 'crown'; 'long2016', 'wt_glc16', 'crown'};

p = power_common('paths');
out = fullfile(p.project, 'results', 'other_scripts', 'literature_power');
s = load(fullfile(out, 'screen_fits.mat'), 'cases');
p.problems = p.problems(ismember(p.problems.fit, CASES(:, 2)), :);
designs = power_common('all_designs', p);
pool = gcp('nocreate');
if isempty(pool), pool = parpool('Processes', N_WORKERS); end
wait(parfevalOnAll(pool, @addpath, 0, genpath(p.inca), p.dirs{:}, p.script_dir));

jobs = struct([]);
for c = 1:size(CASES, 1)
    x = s.cases(strcmp({s.cases.study}, CASES{c, 1}) & strcmp({s.cases.fit}, CASES{c, 2}) ...
                & strcmp({s.cases.scenario}, CASES{c, 3}));
    d = designs(strcmp({designs.study}, CASES{c, 1}) & strcmp({designs.fit}, CASES{c, 2}));
    if numel(x) ~= 1 || numel(d) ~= 1, error('case %d not found', c); end
    nested = d.nested(d.mechanistic, d.lumped_model, NESTED);
    first = find(strcmp(CASES(:, 2), CASES{c, 2}), 1) == c;    % 'without' once per design
    for w = {'without', 'with'}
        if strcmp(w{1}, 'without') && ~first, continue, end
        j = struct('d', d, 'mechanism', w{1}, 'scenario', CASES{c, 3});
        if strcmp(w{1}, 'with')
            j.data = x.data; j.truth = x.truth; j.lumped = {x.matched, x.best_val};
        else
            j.data = power_common('truth_data', nested, d.lumped);
            j.truth = nested.rates.flx.val; j.lumped = {d.lumped_val};
            j.scenario = 'none';
        end
        if isempty(jobs), jobs = j; else, jobs(end + 1) = j; end %#ok<AGROW>
    end
end
[ji, ii] = ndgrid(1:numel(jobs), 1:N_DATA);
ji = ji(:); ii = ii(:); n = numel(ji);
[a, b] = deal(nan(n, 1));
J = parallel.pool.Constant(jobs);
t0 = tic;
parfor t = 1:n
    j = J.Value(ji(t));
    [a(t), b(t)] = one_data_set(j, RNG_SEED + 1000 * ji(t) + ii(t), NESTED);
end
fprintf('%d data sets in %.0f s\n', n, toc(t0));
d = [jobs(ji).d];
T = table({d.study}', {d.fit}', {jobs(ji).mechanism}', {jobs(ji).scenario}', ii, a, b, a - b, ...
          'VariableNames', {'study', 'fit', 'mechanism', 'scenario', 'i', 'SSR_lumped', ...
          'SSR_mechanistic', 'drop'});
writetable(T, fullfile(out, 'noise.csv'));
end


function [a, b] = one_data_set(j, seed, nested)
rng(seed);
data = j.data;
for e = 1:numel(data.ms)
    x = j.d.lumped.expts(e);
    for k = 1:numel(data.ms{e})
        data.ms{e}{k} = data.ms{e}{k} + x.data_ms(k).idvs.std .* randn(size(data.ms{e}{k}));
    end
    if ~isempty(data.flx{e})
        sd = x.data_flx.std;
        data.flx{e} = data.flx{e} + reshape(sd, size(data.flx{e})) .* randn(size(data.flx{e}));
    end
end
L = power_common('with_data', j.d.lumped, data);
M = power_common('with_data', j.d.mechanistic, data);
a = Inf; best = j.d.lumped_val;
for v = j.lumped
    L.rates.flx.val = v{1};
    [s, val] = power_common('fit', L);
    if s < a, a = s; best = val; end
end
M.rates.flx.val = j.truth;
b = power_common('fit', M);
L.rates.flx.val = best;
b = min(b, power_common('fit', j.d.nested(M, L, nested)));
end
