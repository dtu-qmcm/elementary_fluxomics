function crown2015_experiment_influence()
% CROWN2015_EXPERIMENT_INFLUENCE Which of the 14 labelling experiments of Crown et al. (2015) make
% the elementary and the lumped fit differ?
%
% Both networks of crown2015_inca_fit.m (run it first) are refitted to subsets of the experiments:
%   full                 all 14
%   loo_<id>             all but one: is it needed for the difference?
%   only_<id>            one alone: is it enough?
%   group_only_<name>    a group of GROUPS alone
%   group_drop_<name>    all but a group
%
% Starts of each fit:
%   warm      the network's best fit to all 14 experiments
%   cross     the other network's best fit to all 14, written as fluxes of this network
%   random    N_RANDOM of INCA's random starts from Crown's fluxes
%   nested    elementary only: the lumped best fit to the same subset, so that the elementary fit
%             can do no worse
% A last fit restarts from the best start and is kept only if it improves. Starts are ranked by
% SSR_verified (incafit.measurement_ssr).
%
% Outputs, in results/model_fits/crown2015_experiment_influence/subsets/<subset>/:
%   summary.csv           per network: SSR, measurements, parameters, dof, chi2 bound, best start
%   fluxes.csv            per network and reaction: fluxes with standard errors, dG (kJ/mol)
%   experiment_ssr.csv    per network, experiment and fragment: SSR
%   start_objectives.csv  every start
%   best_fits.mat         flux ids and fitted fluxes of both networks
% crown2015_experiment_influence.py joins them. The seeds depend on the subset's place in the full
% list, so a subset gives the same fits alone or with the others.
%
% Run from the repository root:
%   matlab -batch "addpath('model_fits/model_comparison'); crown2015_experiment_influence"

SUBSETS = {};                    % e.g. {'full', 'loo_glc_5'}; empty: every subset
% {name, 'only' (alone) or 'drop' (all but them), experiments}. better/worse: the experiments whose
% SSR the elementary fit to all 14 lowers/raises; top3: the three that gain most
GROUPS = { ...
    'better', 'only', {'glc_23', 'glc_456', 'glc_23456', 'glc_1_456_1to1', 'glc_1_U_4to1', ...
                       'glc_2', 'glc_3', 'glc_4', 'glc_5', 'glc_6'}; ...
    'worse', 'only', {'glc_12', 'glc_1_U_1to1', 'glc_U20', 'glc_1'}; ...
    'top3', 'only', {'glc_23', 'glc_5', 'glc_6'}; ...
    'top3', 'drop', {'glc_23', 'glc_5', 'glc_6'}};
N_RANDOM = 10;
N_WORKERS = 12;
RNG_SEED = 2015;
NESTED_XCH = 1e4;                % exchange flux of the release steps in cross and nested starts
NETWORKS = {'lumped', 'elementary'};

addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'common'));
root = incafit.project_dir();
model_dir = fullfile(root, 'models', 'ecoli_crown2015', 'inca');
fit_root = fullfile(root, 'results', 'model_fits', 'crown2015_inca');
out_root = fullfile(root, 'results', 'model_fits', 'crown2015_experiment_influence', 'subsets');
incafit.setup(N_WORKERS, model_dir);

% starting models of each network
init = cell(1, 2); best = cell(1, 2);
for n = 1:2
    init{n} = feval(['crown2015_' NETWORKS{n}]);
    best{n} = load(fullfile(fit_root, NETWORKS{n}, 'inca_fit.mat'), 'mfit').mfit;
end
warm = best;
cross = {lumped_from_elementary(init{1}, best{2}), ...
         incafit.crown_from_lumped(init{2}, best{1}, NESTED_XCH)};

subsets = all_subsets([init{1}.expts.id], GROUPS);
if ~isempty(SUBSETS)
    if ~all(ismember(SUBSETS, {subsets.name})), error('unknown subsets in SUBSETS'); end
    subsets = subsets(ismember({subsets.name}, SUBSETS));
end

% warm, cross and random starts
jobs = struct([]);
for k = 1:numel(subsets)
    for n = 1:2
        models = [warm(n), cross(n), repmat(init(n), 1, N_RANDOM)];
        origins = [{'warm', 'cross'}, repmat({'random'}, 1, N_RANDOM)];
        for j = 1:numel(models)
            seed = RNG_SEED + 1000 * subsets(k).number + 100 * n + j;
            jobs = [jobs, job(models{j}, subsets(k), k, n, origins{j}, seed)]; %#ok<AGROW>
        end
    end
end
fprintf('%d starts of %d subsets\n', numel(jobs), numel(subsets));
fits = run_jobs(jobs);

% elementary starts from each subset's lumped best fit
jobs = struct([]);
for k = 1:numel(subsets)
    lumped = init{1};
    lumped.rates.flx.val = best_of(fits, k, 1).val;
    m = incafit.crown_from_lumped(init{2}, lumped, NESTED_XCH);
    jobs = [jobs, job(m, subsets(k), k, 2, 'nested', ...
                      RNG_SEED + 1000 * subsets(k).number)]; %#ok<AGROW>
end
fits = [fits, run_jobs(jobs)];

% last fits, from the best start of each subset and network
jobs = struct([]);
for k = 1:numel(subsets)
    for n = 1:2
        m = init{n};
        m.rates.flx.val = best_of(fits, k, n).val;
        jobs = [jobs, job(m, subsets(k), k, n, 'final', RNG_SEED)]; %#ok<AGROW>
    end
end
final = run_jobs(jobs);

flux_ids = struct('lumped', {init{1}.rates.flx.id}, 'elementary', {init{2}.rates.flx.id});
for k = 1:numel(subsets)
    write_tables(fullfile(out_root, subsets(k).name), subsets(k), NETWORKS, flux_ids, ...
                 fits([fits.subset] == k), final([final.subset] == k));
end
end


function subsets = all_subsets(ids, groups)
% Every subset: name, kind, the experiments it is about, the mask of those switched on, and its
% number in the full list.
n = numel(ids);
subsets = struct('name', 'full', 'kind', 'full', 'target', '', 'on', true(1, n));
for k = 1:n
    subsets(end + 1) = struct('name', ['loo_' ids{k}], 'kind', 'loo', 'target', ids{k}, ...
                              'on', (1:n) ~= k); %#ok<AGROW>
end
for k = 1:n
    subsets(end + 1) = struct('name', ['only_' ids{k}], 'kind', 'only', 'target', ids{k}, ...
                              'on', (1:n) == k); %#ok<AGROW>
end
for g = 1:size(groups, 1)
    [name, mode, members] = groups{g, :};
    if ~all(ismember(members, ids)), error('group %s: unknown experiments', name); end
    on = ismember(ids, members);
    if strcmp(mode, 'drop'), on = ~on; end
    subsets(end + 1) = struct('name', ['group_' mode '_' name], 'kind', ['group_' mode], ...
                              'target', strjoin(members, '+'), 'on', on); %#ok<AGROW>
end
numbers = num2cell(1:numel(subsets));
[subsets.number] = numbers{:};
end


function j = job(m, subset, k, network, origin, seed)
% One local fit to do: subset K, network 1 (lumped) or 2 (elementary).
j = struct('m', incafit.keep_experiments(m, subset.on), 'subset', k, 'network', network, ...
           'origin', origin, 'seed', seed);
end


function fits = run_jobs(jobs)
% Fit every job in parallel, keeping what the tables need. A failed fit has SSR Inf.
fits = cell(1, numel(jobs));
parfor t = 1:numel(jobs)
    t0 = tic;
    j = jobs(t);
    r = struct('subset', j.subset, 'network', j.network, 'origin', j.origin, 'seed', j.seed, ...
               'SSR', Inf, 'SSR_verified', Inf, 'val', j.m.rates.flx.val, 'n_params', NaN, ...
               'dof', NaN, 'fluxes', table(), 'ssr_table', table(), 'seconds', NaN);
    try
        f = incafit.local_fit(j.m, strcmp(j.origin, 'random'), j.seed);
        r.SSR = f.chi2;
        r.val = fit2mod(j.m, f).rates.flx.val;
        r.n_params = sum(f.par.free);
        r.dof = f.dof;
        r.fluxes = incafit.flux_table(f);
        r.ssr_table = incafit.measurement_ssr(j.m, f);
        if isfinite(sum(r.ssr_table.SSR)), r.SSR_verified = sum(r.ssr_table.SSR); end
    catch err
        fprintf('start %d failed: %s\n', j.seed, err.message);
    end
    r.seconds = toc(t0);
    fits{t} = r;
end
fits = [fits{:}];
end


function r = best_of(fits, k, network)
fits = fits([fits.subset] == k & [fits.network] == network);
[~, i] = min([fits.SSR_verified]);
r = fits(i);
end


function write_tables(out, subset, networks, flux_ids, fits, final)
% The tables of one subset; FITS are its starts, FINAL its two last fits.
VERIFY_TOL = 1e-2;               % relative SSR mismatch above which a fit is not consistent
summary = table(); fluxes = table(); ssrs = table(); vals = cell(1, 2);
for n = 1:2
    r = best_of(fits, fits(1).subset, n);
    last = final([final.network] == n);
    final_improved = last.SSR_verified < r.SSR_verified;
    if final_improved, r = last; end
    vals{n} = r.val;

    SSR = r.SSR; SSR_verified = r.SSR_verified;
    consistent = abs(SSR - SSR_verified) <= VERIFY_TOL * SSR_verified;
    n_meas = sum(r.ssr_table.n); n_params = r.n_params; dof = r.dof;
    chi2_hi = chi2inv(0.975, max(dof, 1));
    accepted = SSR_verified <= chi2_hi;
    best_origin = {r.origin};
    all_ssr = [[fits([fits.network] == n).SSR_verified], last.SSR_verified];
    n_starts = numel(all_ssr); n_within_1 = sum(all_ssr <= min(all_ssr) + 1);

    keys = table({subset.name}, {subset.kind}, {subset.target}, networks(n), 'VariableNames', ...
                 {'subset', 'kind', 'experiment_changed', 'model'});
    summary = [summary; keys, table(SSR, SSR_verified, consistent, n_meas, n_params, dof, ...
               chi2_hi, accepted, best_origin, final_improved, n_starts, n_within_1)]; %#ok<AGROW>
    fluxes = [fluxes; repmat(keys, height(r.fluxes), 1), r.fluxes]; %#ok<AGROW>
    ssrs = [ssrs; repmat(keys, height(r.ssr_table), 1), r.ssr_table]; %#ok<AGROW>
end
starts = table(repmat({subset.name}, numel(fits), 1), networks([fits.network])', ...
               {fits.origin}', [fits.seed]', [fits.SSR]', [fits.SSR_verified]', ...
               [fits.seconds]', 'VariableNames', {'subset', 'model', 'origin', 'seed', 'SSR', ...
               'SSR_verified', 'seconds'});

if ~exist(out, 'dir'), mkdir(out); end
writetable(summary, fullfile(out, 'summary.csv'));
writetable(fluxes, fullfile(out, 'fluxes.csv'));
writetable(ssrs, fullfile(out, 'experiment_ssr.csv'));
writetable(starts, fullfile(out, 'start_objectives.csv'));
MODELS = networks;
save(fullfile(out, 'best_fits.mat'), 'MODELS', 'flux_ids', 'vals');
disp(summary(:, {'subset', 'model', 'SSR_verified', 'dof', 'best_origin', 'n_within_1'}));
end


function m = lumped_from_elementary(m, elem)
% Lumped model at an elementary fit: shared reactions keep their fluxes, aldolase, ICDH and
% the malic enzymes take the fluxes of their first step; an irreversible lumped
% reaction takes that step's net flux, and if it is negative the fluxes are projected back
% onto the steady state (mod2stoich).
src_ids = elem.rates.flx.id;
src_val = elem.rates.flx.val;
ids = m.rates.flx.id;
val = m.rates.flx.val;
clamped = false;
for k = 1:numel(ids)
    hit = strcmp(src_ids, ids{k});
    if any(hit), val(k) = src_val(hit); continue, end
    [rxn, dir] = strtok(ids{k}, '.');
    fw = src_val(strcmp(src_ids, [rxn '_1.f']));
    bw = src_val(strcmp(src_ids, [rxn '_1.b']));
    if isempty(fw) || isempty(bw), error('no elementary flux for %s', ids{k}); end
    if any(strcmp(ids, [rxn '.b']))
        if strcmp(dir, '.f'), val(k) = fw; else, val(k) = bw; end
    else
        val(k) = max(fw - bw, 0);
        clamped = clamped || fw < bw;
    end
end
m.rates.flx.val = val;
if clamped, evalc('m.rates.flx.val = mod2stoich(m)'';'); end
end
