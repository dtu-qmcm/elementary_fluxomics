function crown2015_experiment_influence()
% CROWN2015_EXPERIMENT_INFLUENCE Which of Crown et al.'s (2015) 14 parallel labelling
% experiments make the elementary and lumped fits' fluxes differ?
%
% crown2015_inca_fit.m fits the lumped network and the elementary one (aldolase, isocitrate
% dehydrogenase and malic enzymes as elementary steps) to all 14 experiments at once. Here
% both networks are refitted to subsets of the experiments:
%   full                 all 14 experiments (the problem of crown2015_inca_fit.m);
%   loo_<id>             every experiment but one: is that experiment needed for the
%                        difference?
%   only_<id>            one experiment alone: is it enough?
%   group_only_<name>    the experiments of a group of GROUPS alone;
%   group_drop_<name>    every experiment but those of the group.
% An experiment is left out by switching it off (INCA's experiment 'on' flag) and fixing its
% G-value pseudo-reactions, which nothing else then determines. The acetate measurement
% (v65), stored with the first experiment, moves to the first experiment still on.
%
% Starts of each (subset, model) fit, all local INCA fits:
%   'warm'    the model's best fit to all 14 experiments (crown2015_inca_fit.m);
%   'cross'   the other model's best fit to all 14 experiments, mapped onto this network.
%             Lumped -> elementary: each step takes its reaction's net flux, the first step
%             its exchange flux and the release step exchange NEST_XCH (near equilibrium,
%             where it leaves the labelling unchanged). Elementary -> lumped: each reaction
%             takes the fluxes of its first step (CO2 release; GAP release for aldolase);
%   'random'  N_RANDOM of INCA's random starts (fit_reinit) from Crown's COMPLETE-MFA fluxes;
%   'nested'  (elementary only) the same subset's lumped best fit, mapped as 'cross', so the
%             elementary fit can do no worse than the lumped one.
% A final local fit starts from the best start and is kept only if it improves on it.
% Starts are ranked by SSR_verified: the model simulated again at the fitted fluxes, each MID
% with its least-squares scaling factor (INCA fits one scaling factor per MID).
%
% Outputs, one folder per subset, results/other_scripts/crown2015_experiment_influence/
% subsets/<subset>/ (a run of some SUBSETS leaves the other folders as they are;
% crown2015_experiment_influence.py joins them):
%   summary.csv           per model: SSR (INCA), SSR_verified, measurements, free parameters,
%                         dof, 95% chi2 upper bound, accepted, best start, starts within 1 of
%                         the best
%   fluxes.csv            per model and reaction: net, xch, v_f, v_b, dG (kJ/mol) and INCA's
%                         local standard errors of net and xch
%   experiment_ssr.csv    per model, experiment and fragment (v65 for the acetate flux):
%                         isotopologues and SSR of the verification simulation
%   start_objectives.csv  every start: origin, seed, SSR (INCA), SSR_verified, seconds
%   best_fits.mat         flux ids and fitted flux values of both models
% Each start's seed depends on the subset's place in the full list, so a subset gives the
% same fits whether it runs alone or with the others.
%
% Run from the repository root, after crown2015_inca_fit.m:
%   matlab -batch "addpath('other_scripts'); crown2015_experiment_influence"

INCA_DIR = fullfile(getenv('HOME'), 'matlab_programs', 'inca2.5');
MODELS = {'lumped', 'elementary'};
SUBSETS = {};                    % e.g. {'full', 'loo_glc_5'}; empty: every subset
% groups of experiments: {name, experiments, 'only' (fit them alone) or 'drop' (all but them)}.
% 'better'/'worse': the experiments whose SSR the elementary fit to all 14 lowers/raises
% (results/other_scripts/crown2015_inca/*/mid_fit.csv); 'top3': the three that gain most
% there and whose removal lowers the SSR difference most (leave-one-out).
BETTER = {'glc_23', 'glc_456', 'glc_23456', 'glc_1_456_1to1', 'glc_1_U_4to1', 'glc_2', ...
          'glc_3', 'glc_4', 'glc_5', 'glc_6'};
WORSE = {'glc_12', 'glc_1_U_1to1', 'glc_U20', 'glc_1'};
TOP3 = {'glc_23', 'glc_5', 'glc_6'};
GROUPS = {'better', BETTER, 'only'; 'worse', WORSE, 'only'; ...
          'top3', TOP3, 'only'; 'top3', TOP3, 'drop'};
N_RANDOM = 10;
N_WORKERS = 12;
RNG_SEED = 2015;
RT = 8.314e-3 * 310.15;          % kJ/mol, 37 C
NEST_XCH = 1e4;                  % release-step exchange flux of 'cross' and 'nested' starts
CONFIDENCE = 0.95;
VERIFY_TOL = 1e-2;               % relative SSR mismatch above which a fit is not consistent

script_dir = fileparts(mfilename('fullpath'));
project = fileparts(script_dir);
model_dir = fullfile(project, 'models', 'ecoli_crown2015', 'inca');
fit_root = fullfile(project, 'results', 'other_scripts', 'crown2015_inca');
out_root = fullfile(project, 'results', 'other_scripts', 'crown2015_experiment_influence');
addpath(genpath(INCA_DIR));
addpath(model_dir);
if ~exist(out_root, 'dir'), mkdir(out_root); end

% base models: initial (Crown's COMPLETE-MFA), warm (own best fit), cross (other's best fit)
init = struct(); best = struct();
for i = 1:numel(MODELS)
    init.(MODELS{i}) = feval(['crown2015_' MODELS{i}]);
    s = load(fullfile(fit_root, MODELS{i}, 'inca_fit.mat'), 'mfit');
    best.(MODELS{i}) = s.mfit;
end
cross = struct('lumped', lumped_from_elementary(init.lumped, best.elementary), ...
               'elementary', elementary_from_lumped(init.elementary, best.lumped, NEST_XCH));
bases = {init.lumped, best.lumped, cross.lumped, ...
         init.elementary, best.elementary, cross.elementary};
base_index = @(model, origin) 3 * (find(strcmp(MODELS, model)) - 1) + ...
                              find(strcmp({'random', 'warm', 'cross'}, origin));

% subsets
n_exp = length(init.lumped.expts);
exp_ids = cell(1, n_exp);
for k = 1:n_exp, exp_ids(k) = init.lumped.expts(k).id; end
subsets = {'full'}; masks = {true(1, n_exp)}; kinds = {'full'}; target = {''};
for k = 1:n_exp
    subsets{end + 1} = ['loo_' exp_ids{k}]; masks{end + 1} = (1:n_exp) ~= k; %#ok<AGROW>
    kinds{end + 1} = 'loo'; target{end + 1} = exp_ids{k}; %#ok<AGROW>
end
for k = 1:n_exp
    subsets{end + 1} = ['only_' exp_ids{k}]; masks{end + 1} = (1:n_exp) == k; %#ok<AGROW>
    kinds{end + 1} = 'only'; target{end + 1} = exp_ids{k}; %#ok<AGROW>
end
for g = 1:size(GROUPS, 1)
    [name, members, mode] = GROUPS{g, :};
    in = ismember(exp_ids, members);
    if sum(in) ~= numel(members), error('group %s: unknown experiments', name); end
    if strcmp(mode, 'drop'), in = ~in; end
    subsets{end + 1} = ['group_' mode '_' name]; masks{end + 1} = in; %#ok<AGROW>
    kinds{end + 1} = ['group_' mode]; target{end + 1} = strjoin(members, '+'); %#ok<AGROW>
end
sub_no = 1:numel(subsets);       % place in the full list, for the seeds
if ~isempty(SUBSETS)
    keep = ismember(subsets, SUBSETS);
    if sum(keep) ~= numel(SUBSETS), error('unknown subsets in SUBSETS'); end
    subsets = subsets(keep); masks = masks(keep); kinds = kinds(keep); target = target(keep);
    sub_no = sub_no(keep);
end
n_sub = numel(subsets);

pool = gcp('nocreate');
if ~isempty(pool) && pool.NumWorkers ~= N_WORKERS, delete(pool); pool = []; end
if isempty(pool), pool = parpool('Processes', N_WORKERS); end
wait(parfevalOnAll(pool, @addpath, 0, genpath(INCA_DIR), model_dir, script_dir));
C = parallel.pool.Constant(bases);

% phase 1: warm, cross and random starts of every (subset, model)
tasks = struct('sub', {}, 'model', {}, 'origin', {}, 'base', {}, 'seed', {});
for si = 1:n_sub
    for mi = 1:numel(MODELS)
        origins = [{'warm', 'cross'}, repmat({'random'}, 1, N_RANDOM)];
        for j = 1:numel(origins)
            tasks(end + 1) = struct('sub', si, 'model', mi, 'origin', origins{j}, ... %#ok<AGROW>
                                    'base', base_index(MODELS{mi}, origins{j}), ...
                                    'seed', RNG_SEED + 1000 * sub_no(si) + 100 * mi + j);
        end
    end
end
fprintf('phase 1: %d starts (%d subsets x %d models) on %d workers\n', ...
        numel(tasks), n_sub, numel(MODELS), N_WORKERS);
res1 = cell(1, numel(tasks));
tic;
parfor t = 1:numel(tasks)
    tk = tasks(t);
    m = apply_subset(C.Value{tk.base}, masks{tk.sub});
    res1{t} = run_task(m, strcmp(tk.origin, 'random'), tk.seed, RT);
end
fprintf('phase 1 done in %.0f s\n', toc);
results = [res1{:}];
[results.sub] = tasks.sub; [results.model] = tasks.model; [results.origin] = tasks.origin;
[results.seed] = tasks.seed;
save(fullfile(out_root, 'phase1.mat'), 'results', 'subsets', 'MODELS', '-v7.3');

% phase 2: elementary starts from each subset's lumped best fit
nested = cell(1, n_sub);
for si = 1:n_sub
    r = pick_best(results, si, 1);
    ml = init.lumped; ml.rates.flx.val = r.vals;
    nested{si} = apply_subset(elementary_from_lumped(init.elementary, ml, NEST_XCH), masks{si});
end
res2 = cell(1, n_sub);
parfor si = 1:n_sub
    res2{si} = run_task(nested{si}, false, RNG_SEED + 1000 * sub_no(si), RT);
end
res2 = [res2{:}];
for si = 1:n_sub
    res2(si).sub = si; res2(si).model = 2; res2(si).origin = 'nested';
    res2(si).seed = RNG_SEED + 1000 * sub_no(si);
end
results = [results, res2];
fprintf('phase 2 done\n');

% phase 3: a final local fit from the best start of every (subset, model)
starts = cell(1, n_sub * numel(MODELS)); start_res = starts;
for si = 1:n_sub
    for mi = 1:numel(MODELS)
        j = (si - 1) * numel(MODELS) + mi;
        r = pick_best(results, si, mi);
        m = init.(MODELS{mi}); m.rates.flx.val = r.vals;
        starts{j} = apply_subset(m, masks{si}); start_res{j} = r;
    end
end
res3 = cell(1, numel(starts));
parfor j = 1:numel(starts)
    res3{j} = run_task(starts{j}, false, RNG_SEED, RT);
end
fprintf('phase 3 done\n');

% tables, one folder per subset
flux_ids = struct('lumped', {init.lumped.rates.flx.id}, ...
                  'elementary', {init.elementary.rates.flx.id});
starts_all = table(subsets([results.sub])', MODELS([results.model])', {results.origin}', ...
                   [results.seed]', [results.chi2]', [results.ssr_ver]', [results.secs]', ...
                   'VariableNames', {'subset', 'model', 'origin', 'seed', 'SSR', ...
                   'SSR_verified', 'seconds'});
overview = table();
for si = 1:n_sub
    summary = table(); fluxes = table(); essr = table(); vals = cell(1, numel(MODELS));
    for mi = 1:numel(MODELS)
        j = (si - 1) * numel(MODELS) + mi;
        r = start_res{j}; final = res3{j};
        improved = final.ssr_ver < r.ssr_ver;
        if improved, r = final; r.origin = 'final'; end
        same = [results.sub] == si & [results.model] == mi;
        ssr_all = [[results(same).ssr_ver], final.ssr_ver];
        vals{mi} = r.vals;
        keys = table(subsets(si), kinds(si), target(si), MODELS(mi), ...
                     'VariableNames', {'subset', 'kind', 'experiment_changed', 'model'});
        hi = chi2inv(1 - (1 - CONFIDENCE) / 2, max(r.dof, 1));
        summary = [summary; keys, table(r.chi2, r.ssr_ver, ...
                   abs(r.chi2 - r.ssr_ver) <= VERIFY_TOL * r.ssr_ver, r.n_meas, r.n_par, ...
                   r.dof, hi, r.ssr_ver <= hi, {r.origin}, improved, numel(ssr_all), ...
                   sum(ssr_all <= min(ssr_all) + 1), 'VariableNames', {'SSR', ...
                   'SSR_verified', 'consistent', 'n_meas', 'n_params', 'dof', 'chi2_hi', ...
                   'accepted', 'best_origin', 'final_improved', 'n_starts', ...
                   'n_within_1'})]; %#ok<AGROW>
        ft = r.fluxes;
        fluxes = [fluxes; repmat(keys, height(ft), 1), ft]; %#ok<AGROW>
        et = r.essr;
        essr = [essr; repmat(keys, height(et), 1), et]; %#ok<AGROW>
    end
    out = fullfile(out_root, 'subsets', subsets{si});
    if ~exist(out, 'dir'), mkdir(out); end
    writetable(summary, fullfile(out, 'summary.csv'));
    writetable(fluxes, fullfile(out, 'fluxes.csv'));
    writetable(essr, fullfile(out, 'experiment_ssr.csv'));
    writetable(starts_all(strcmp(starts_all.subset, subsets{si}), :), ...
               fullfile(out, 'start_objectives.csv'));
    save(fullfile(out, 'best_fits.mat'), 'MODELS', 'flux_ids', 'vals');
    overview = [overview; summary]; %#ok<AGROW>
end
delete(fullfile(out_root, 'phase1.mat'));
summary = overview;
disp(summary(:, {'subset', 'model', 'SSR_verified', 'dof', 'best_origin', 'n_within_1'}));
end


function m = apply_subset(m, on)
% Switch off the experiments not in ON, fix their G-value pseudo-reactions and keep the
% acetate measurement with an experiment that is on.
id = m.rates.flx.id;
fix = m.rates.flx.fix;
for k = 1:numel(on)
    m.expts(k).on = on(k);
    if ~on(k), fix(startsWith(id, sprintf('g%02d_', k))) = true; end
end
m.rates.flx.fix = fix;
if ~on(1)
    m.expts(find(on, 1)).data_flx = m.expts(1).data_flx;
end
end


function r = run_task(m, reinit, seed, RT)
% One local fit and everything kept of it.
tic;
r = struct('chi2', Inf, 'ssr_ver', Inf, 'vals', m.rates.flx.val, 'n_meas', NaN, ...
           'n_par', NaN, 'dof', NaN, 'fluxes', table(), 'essr', table(), 'secs', NaN);
try
    rng(seed);
    m.options.fit_starts = 1;
    m.options.fit_reinit = reinit;
    m.options.hpc_on = false;
    evalc('f = estimate(m);');
    r.chi2 = f.chi2;
    mf = fit2mod(m, f);
    r.vals = mf.rates.flx.val;
    r.n_par = sum(f.par.free);
    r.dof = f.dof;
    r.fluxes = flux_table(f, RT);
    r.essr = experiment_ssr(m, f);
    r.ssr_ver = sum(r.essr.SSR);
    r.n_meas = sum(r.essr.n);
    if ~isfinite(r.ssr_ver), r.ssr_ver = Inf; end
catch err
    fprintf('start %d failed: %s\n', seed, err.message);
end
r.secs = toc;
end


function r = pick_best(results, si, mi)
same = find([results.sub] == si & [results.model] == mi);
[~, k] = min([results(same).ssr_ver]);
r = results(same(k));
end


function t = experiment_ssr(m, f)
% SSR per experiment and MS fragment of the fit simulated again at its fluxes, each MID with
% its least-squares scaling factor; flux measurements as INCA reports them.
evalc('s = simulate(fit2mod(m, f));');
ids = [s.id]; expts = [s.expt];
n = length(f.mnt);
expt = cell(n, 1); frag = cell(n, 1); cnt = zeros(n, 1); ssr = zeros(n, 1);
for k = 1:n
    r = f.mnt(k).res;
    expt{k} = f.mnt(k).expt{1}; frag{k} = f.mnt(k).id{1};
    if ~strcmp(f.mnt(k).type{1}, 'MS')
        cnt(k) = numel(r.val); ssr(k) = sum(r.val .^ 2);
        continue
    end
    j = find(strcmp(ids, frag{k}) & strcmp(expts, expt{k}), 1);
    d = r.data(:); w = 1 ./ r.std(:) .^ 2;
    v = s(j).val(:); v = v(1:numel(d));
    h = sum(w .* v .* d) / sum(w .* v .^ 2);
    cnt(k) = numel(d); ssr(k) = sum(w .* (h * v - d) .^ 2);
end
t = table(expt, frag, cnt, ssr, 'VariableNames', {'experiment', 'fragment', 'n', 'SSR'});
end


function t = flux_table(f, RT)
% Network fluxes (not the G-value pseudo-reactions) with INCA's local standard errors.
p = f.par;
ids = p.id(:); types = p.type(:); val = p.val(:); sd = p.std(:);
isflux = strcmp(types, 'Net flux') | strcmp(types, 'Exch flux');
rxn = regexprep(ids, ' (net|exch)$', '');
isg = ~cellfun(@isempty, regexp(rxn, '^g\d\d_', 'once'));
names = unique(rxn(isflux & ~isg), 'stable');
n = numel(names);
[net, net_sd, exch, exch_sd, vf, vb, dG] = deal(nan(n, 1));
rev = false(n, 1);
for k = 1:n
    i = strcmp(rxn, names{k}) & strcmp(types, 'Net flux');
    net(k) = val(i); net_sd(k) = sd(i);
    e = strcmp(rxn, names{k}) & strcmp(types, 'Exch flux');
    rev(k) = any(e);
    if rev(k)
        exch(k) = val(e); exch_sd(k) = sd(e);
        vf(k) = exch(k) + max(net(k), 0);
        vb(k) = exch(k) + max(-net(k), 0);
        dG(k) = -RT * log(vf(k) / vb(k));
    else
        vf(k) = net(k);
        vb(k) = 0;
    end
end
t = table(names, rev, net, net_sd, exch, exch_sd, vf, vb, dG, 'VariableNames', ...
          {'reaction', 'reversible', 'net', 'net_sd', 'xch', 'xch_sd', 'v_f', 'v_b', 'dG'});
end


function m = elementary_from_lumped(m, lumped, xch)
% Elementary model at a lumped fit: shared reactions keep their fluxes, the first step of
% aldolase, ICDH and each malic enzyme takes its reaction's fluxes and the release step carries the
% same net flux with exchange XCH. Already balanced, so no mod2stoich (whose LSQLIN stops
% early at exchange fluxes of 1e4).
src_ids = lumped.rates.flx.id;
src_val = lumped.rates.flx.val;
ids = m.rates.flx.id;
val = m.rates.flx.val;
for k = 1:numel(ids)
    [rxn, dir] = strtok(ids{k}, '.');
    hit = strcmp(src_ids, ids{k});
    if any(hit)
        val(k) = src_val(hit);
    elseif endsWith(rxn, '_1')
        hit = strcmp(src_ids, [extractBefore(rxn, '_1') dir]);
        if any(hit), val(k) = src_val(hit); else, val(k) = 0; end   % irreversible: no .b
    elseif endsWith(rxn, '_2')
        base = extractBefore(rxn, '_2');
        net = src_val(strcmp(src_ids, [base '.f']));
        back = src_val(strcmp(src_ids, [base '.b']));
        if ~isempty(back), net = net - back; end
        if strcmp(dir, '.f'), val(k) = xch + max(net, 0); else, val(k) = xch + max(-net, 0); end
    else
        error('no lumped flux for %s', ids{k});
    end
end
m.rates.flx.val = val;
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
