function literature_inca_fit()
% LITERATURE_INCA_FIT Fit the literature 13C-MFA problems with INCA 2.5, each with the
% published (lumped) network and the mechanistic network (elementary aldolase, isocitrate
% dehydrogenase and malic-enzyme steps).
%
% The INCA models are written by other_scripts/literature_to_inca.py from the problems of
% data_sources/literature/build_literature_models.py; models/literature/inca_problems.csv
% lists them. Each model gets N_STARTS local fits, run in parallel:
%   - 'perturbed' starts (the first half): the model's initial fluxes (the published best
%     fit) with every free net flux scaled by U(0.5, 1.5) and every exchange flux by
%     10^U(-1, 1), projected back onto the steady state;
%   - 'random' starts (the second half): INCA's own randomised starts (fit_reinit). These
%     draw fluxes across the whole bounds (up to 1e4-1e5), and most end far from the optimum,
%     so they explore rather than refine.
% The mechanistic model also gets one start per NESTED_XCH from the lumped best fit, every
% release step at that exchange flux (its _nested function): near equilibrium the release
% step leaves the labelling unchanged, so the mechanistic fit should not end above the lumped
% one. A final local fit starts from the best start.
%
% Every start is verified: the model is simulated again at the fitted fluxes and the SSR
% recomputed with the least-squares scaling factor of each MID (SSR_verified; INCA fits one
% scaling factor per MID). Starts are ranked by SSR_verified; a fit whose INCA SSR and
% SSR_verified differ by more than VERIFY_TOL (relative) is flagged as not consistent. The
% MID table takes its simulated MIDs from this simulation: the scaling factors INCA reports
% in its parameter list do not always belong to the MID of the same name.
%
% A restart from a fitted model (final fit, nested start) begins from fresh scaling factors
% and can end in a worse minimum, so the final fit is kept only if it improves on its start.
%
% Outputs, in results/other_scripts/literature_inca/:
%   summary.csv                              per problem and variant: SSR (INCA), SSR_verified,
%                                            consistent, SSR_unscaled, measurements,
%                                            parameters, dof, 95% chi2 range, accepted, best
%                                            start, starts within 1, seconds, published SSR
%   <study>/<fit>/<variant>/start_objectives.csv   SSR, SSR_verified and seconds of every start
%   <study>/<fit>/<variant>/fitted_fluxes.csv      per reaction: net, xch, v_f, v_b, dG (kJ/mol)
%   <study>/<fit>/<variant>/g_values.csv           G-value per experiment and metabolite
%   <study>/<fit>/<variant>/mid_fit.csv            per isotopologue: measured, simulated,
%                                                  scaling, weighted residuals (scaled and not)
%   <study>/<fit>/<variant>/parameters.csv         every INCA parameter and its local sd
%   <study>/<fit>/<variant>/inca_fit.mat           mfit (model at the best fit) and f
%
% Run from the repository root:
%   matlab -batch "addpath('other_scripts'); literature_inca_fit"
% A fit (problem and variant) whose inca_fit.mat exists is not refitted unless REFIT is true;
% its tables are rebuilt from the saved fit.

INCA_DIR = fullfile(getenv('HOME'), 'matlab_programs', 'inca2.5');
PROBLEMS = {};                   % {'<study>/<fit>', ...}; empty: every problem
N_STARTS = 50;
N_WORKERS = 12;
RNG_SEED = 2026;
RT = 8.314e-3 * 310.15;          % kJ/mol, 37 C
CONFIDENCE = 0.95;
REFIT = false;                   % true: refit problems that already have saved fits
NESTED_XCH = [1e2 1e3 1e4];      % release-step exchange fluxes of the nested starts
VERIFY_TOL = 1e-2;               % relative SSR mismatch above which a fit is not consistent

script_dir = fileparts(mfilename('fullpath'));
project = fileparts(script_dir);
model_root = fullfile(project, 'models', 'literature');
out_root = fullfile(project, 'results', 'other_scripts', 'literature_inca');
addpath(genpath(INCA_DIR));
addpath(script_dir);
problems = readtable(fullfile(model_root, 'inca_problems.csv'), 'TextType', 'char', ...
                     'Delimiter', ',');
studies = unique(problems.study);
for i = 1:numel(studies), addpath(fullfile(model_root, studies{i}, 'inca')); end
if ~isempty(PROBLEMS)
    keep = ismember(strcat(problems.study, '/', problems.fit), PROBLEMS);
    problems = problems(keep, :);
end
if ~exist(out_root, 'dir'), mkdir(out_root); end

dirs = cellfun(@(s) fullfile(model_root, s, 'inca'), studies, 'UniformOutput', false);
pool = gcp('nocreate');
summary_file = fullfile(out_root, 'summary.csv');
summary = table();
for p = 1:height(problems)
    pr = problems(p, :);
    tag = [pr.study{1} '/' pr.fit{1}];
    base = fullfile(out_root, pr.study{1}, pr.fit{1});
    lumped_fit = [];
    for variant = {'lumped', 'mechanistic'}
        variant = variant{1}; %#ok<FXSET>
        out = fullfile(base, variant);
        if ~exist(out, 'dir'), mkdir(out); end
        fit_now = REFIT || ~isfile(fullfile(out, 'inca_fit.mat'));
        if fit_now && isempty(pool)
            pool = parpool('Processes', N_WORKERS);
            wait(parfevalOnAll(pool, @addpath, 0, genpath(INCA_DIR), dirs{:}, script_dir));
        end
        m = feval(pr.(variant){1});
        if ~fit_now
            load(fullfile(out, 'inca_fit.mat'), 'mfit', 'f');
            so = readtable(fullfile(out, 'start_objectives.csv'), 'TextType', 'char');
            starts = so.start'; origin = so.origin'; ssr_ver = so.SSR_verified';
            secs = so.seconds';
            [~, best] = min(ssr_ver);
            final_secs = 0;
        else
            n_pert = floor(N_STARTS / 2);
            fits = cell(1, N_STARTS);
            [secs, ssr_ver] = deal(zeros(1, N_STARTS));
            fprintf('%s %s: %d starts on %d workers\n', tag, variant, N_STARTS, N_WORKERS);
            parfor s = 1:N_STARTS
                t0 = tic;
                if s <= n_pert
                    fits{s} = run_start(perturb(m, RNG_SEED + s), false, RNG_SEED + s);
                else
                    fits{s} = run_start(m, true, RNG_SEED + s);
                end
                ssr_ver(s) = verified_ssr(m, fits{s});
                secs(s) = toc(t0);
            end
            origin = [repmat({'perturbed'}, 1, n_pert), repmat({'random'}, 1, N_STARTS - n_pert)];
            starts = 1:N_STARTS;
            if strcmp(variant, 'mechanistic')
                n = numel(NESTED_XCH);
                [nf, nsecs, nver] = deal(cell(1, n), zeros(1, n), zeros(1, n));
                parfor k = 1:n
                    t0 = tic;
                    mn = feval(pr.nested{1}, m, lumped_fit, NESTED_XCH(k));
                    nf{k} = run_start(mn, false, RNG_SEED);
                    nver(k) = verified_ssr(m, nf{k});
                    nsecs(k) = toc(t0);
                end
                fits = [fits, nf]; secs = [secs, nsecs]; ssr_ver = [ssr_ver, nver];
                origin = [origin, arrayfun(@(x) sprintf('lumped best fit, xch %g', x), ...
                                           NESTED_XCH, 'UniformOutput', false)];
                starts = [starts, -(1:n)];
            end
            ssr = cellfun(@(f) f.chi2, fits);
            [~, best] = min(ssr_ver);
            t0 = tic;
            f = run_start(fit2mod(m, fits{best}), false, RNG_SEED);
            final_ver = verified_ssr(m, f);
            final_secs = toc(t0);
            if ~(final_ver < ssr_ver(best)), f = fits{best}; end
            mfit = fit2mod(m, f);
            writetable(table(starts', origin', ssr', ssr_ver', secs', 'VariableNames', ...
                       {'start', 'origin', 'SSR', 'SSR_verified', 'seconds'}), ...
                       fullfile(out, 'start_objectives.csv'));
            save(fullfile(out, 'inca_fit.mat'), 'mfit', 'f');
        end
        if strcmp(variant, 'lumped'), lumped_fit = mfit; end

        [fluxes, gvals, params] = parameter_tables(f, RT);
        writetable(fluxes, fullfile(out, 'fitted_fluxes.csv'));
        writetable(gvals, fullfile(out, 'g_values.csv'));
        writetable(params, fullfile(out, 'parameters.csv'));
        [mids, ssr_fit, ssr_unscaled] = mid_table(m, f);
        writetable(mids, fullfile(out, 'mid_fit.csv'));
        consistent = abs(ssr_fit - f.chi2) <= VERIFY_TOL * max(f.chi2, 1);
        fprintf('%s %s: SSR %.4f (verified %.4f; start %d, %s)\n', tag, variant, f.chi2, ...
                ssr_fit, starts(best), origin{best});
        if ~consistent
            warning('%s %s: INCA SSR %.4f, verified %.4f', tag, variant, f.chi2, ssr_fit);
        end
        n_meas = height(mids) + pr.n_flux_meas;
        lo = chi2inv((1 - CONFIDENCE) / 2, f.dof);
        hi = chi2inv(1 - (1 - CONFIDENCE) / 2, f.dof);
        row = table(pr.study, pr.fit, {variant}, f.chi2, ssr_fit, consistent, ssr_unscaled, ...
                    n_meas, sum(f.par.free), sum(strcmp(params.type, 'Norm') & params.free), ...
                    f.dof, lo, hi, ssr_fit <= hi, starts(best), origin(best), numel(ssr_ver), ...
                    sum(ssr_ver <= min(ssr_ver) + 1), sum(secs) + final_secs, pr.published_ssr, ...
                    'VariableNames', {'study', 'fit', 'variant', 'SSR', 'SSR_verified', ...
                    'consistent', 'SSR_unscaled', 'n_meas', 'n_params', 'n_scaling', 'dof', ...
                    'chi2_lo', 'chi2_hi', 'accepted', 'best_start', 'best_origin', 'n_starts', ...
                    'n_within_1', 'seconds', 'published_SSR'});
        summary = [summary; row]; %#ok<AGROW>
        writetable(summary, summary_file);
    end
end
disp(summary(:, {'study', 'fit', 'variant', 'SSR_verified', 'dof', 'accepted', 'n_within_1'}));
end


function f = run_start(m, reinit, seed)
% One local INCA fit, randomised by INCA if REINIT.
rng(seed);
m.options.fit_starts = 1;
m.options.fit_reinit = reinit;
m.options.hpc_on = false;
evalc('f = estimate(m);');
end


function m = perturb(m, seed)
% The model's fluxes with each free net flux scaled by U(0.5, 1.5) and each exchange flux by
% 10^U(-1, 1), projected back onto the steady state.
rng(seed);
id = m.rates.flx.id; v = m.rates.flx.val; fix = m.rates.flx.fix;
for k = reshape(find(endsWith(id, '.f') & ~fix), 1, [])
    j = find(strcmp(id, [id{k}(1:end - 2) '.b']));
    if isempty(j)
        v(k) = v(k) * (0.5 + rand);
    else
        net = (v(k) - v(j)) * (0.5 + rand);
        xch = max(min(v(k), v(j)), 1e-3) * 10 ^ (2 * rand - 1);
        v(k) = xch + max(net, 0);
        v(j) = xch + max(-net, 0);
    end
end
m.rates.flx.val = min(max(v, m.rates.flx.lb), m.rates.flx.ub);
evalc('m.rates.flx.val = mod2stoich(m)'';');
end


function [sim, h, keep] = simulated_mids(m, f)
% Simulated MID of every MS measurement of fit F (simulated again at its fluxes) and its
% least-squares scaling factor. KEEP marks the MS measurements.
n = length(f.mnt);
sim = cell(n, 1); h = nan(n, 1); keep = false(n, 1);
evalc('s = simulate(fit2mod(m, f));');
ids = [s.id]; expts = [s.expt];
for k = 1:n
    if ~strcmp(f.mnt(k).type{1}, 'MS'), continue, end
    r = f.mnt(k).res;
    j = find(strcmp(ids, f.mnt(k).id{1}) & strcmp(expts, f.mnt(k).expt{1}), 1);
    d = r.data(:); w = 1 ./ r.std(:) .^ 2;
    % INCA leaves isotopologues measured as NaN out of res: align by their names (M0, M1, ...)
    v = s(j).val(:); v = v(cellfun(@(p) str2double(p(2:end)), r.peak(:)) + 1);
    sim{k} = v; h(k) = sum(w .* v .* d) / sum(w .* v .^ 2); keep(k) = true;
end
end


function ssr = verified_ssr(m, f)
% SSR of the model simulated again at the fit's fluxes, each MID with its least-squares
% scaling factor; flux measurements as INCA reports them. Inf if the simulation fails.
try
    [sim, h, keep] = simulated_mids(m, f);
    ssr = 0;
    for k = 1:length(f.mnt)
        r = f.mnt(k).res;
        if keep(k)
            ssr = ssr + sum(((h(k) * sim{k} - r.data(:)) ./ r.std(:)) .^ 2);
        else
            ssr = ssr + sum(r.val .^ 2);
        end
    end
    if ~isfinite(ssr), ssr = Inf; end
catch
    ssr = Inf;
end
end


function [fluxes, gvals, params] = parameter_tables(f, RT)
% Network fluxes, G-values and all parameters from INCA's fitdata.
p = f.par;
ids = p.id(:); types = p.type(:); val = p.val(:); sd = p.std(:); free = p.free(:);
eqn = cellfun(@eqn_text, p.eqn(:), 'UniformOutput', false);
params = table(ids, types, eqn, val, sd, free, 'VariableNames', ...
               {'id', 'type', 'equation', 'value', 'std', 'free'});

isflux = strcmp(types, 'Net flux') | strcmp(types, 'Exch flux');
rxn = regexprep(ids, ' (net|exch)$', '');
isg = ~cellfun(@isempty, regexp(rxn, '^g\d\d_', 'once'));
names = unique(rxn(isflux & ~isg), 'stable');
n = numel(names);
[net, exch, vf, vb, dG] = deal(nan(n, 1));
rev = false(n, 1);
for k = 1:n
    net(k) = val(strcmp(rxn, names{k}) & strcmp(types, 'Net flux'));
    e = strcmp(rxn, names{k}) & strcmp(types, 'Exch flux');
    rev(k) = any(e);
    if rev(k)
        exch(k) = val(e);
        vf(k) = exch(k) + max(net(k), 0);
        vb(k) = exch(k) + max(-net(k), 0);
        dG(k) = -RT * log(vf(k) / vb(k));
    else
        vf(k) = net(k);
        vb(k) = 0;
    end
end
fluxes = table(names, rev, net, exch, vf, vb, dG, 'VariableNames', ...
               {'reaction', 'reversible', 'net', 'xch', 'v_f', 'v_b', 'dG'});

lab = find(isflux & isg & endsWith(rxn, '_lab'));
tok = regexp(rxn(lab), '^g(\d\d)_(\w+)_lab$', 'tokens', 'once');
expt = zeros(numel(lab), 1); met = cell(numel(lab), 1);   % no G-values: an empty table
for k = 1:numel(lab), expt(k) = str2double(tok{k}{1}); met{k} = tok{k}{2}; end
gvals = table(expt, met, val(lab), 'VariableNames', {'experiment', 'metabolite', 'g_value'});
end


function [mids, ssr_fit, ssr_unscaled] = mid_table(m, f)
% Measured and simulated MIDs (simulated again at the fit's fluxes), the least-squares scaling
% factor of each MID, and weighted residuals with and without it. The SSRs add the flux
% measurements' residuals as INCA reports them.
[sim, h, keep] = simulated_mids(m, f);
rows = {};
flux_res = 0;
for k = 1:length(f.mnt)
    r = f.mnt(k).res;
    if ~keep(k)
        flux_res = flux_res + sum(r.val .^ 2);
        continue
    end
    for i = 1:numel(r.data)
        rows(end + 1, :) = {f.mnt(k).expt{1}, f.mnt(k).id{1}, str2double(r.peak{i}(2:end)), ...
                            r.data(i), sim{k}(i), h(k), (h(k) * sim{k}(i) - r.data(i)) / r.std(i), ...
                            (sim{k}(i) - r.data(i)) / r.std(i)}; %#ok<AGROW>
    end
end
mids = cell2table(rows, 'VariableNames', {'experiment', 'fragment', 'isotopologue', ...
                  'measured', 'simulated', 'scaling', 'wres', 'wres_unscaled'});
ssr_fit = sum(mids.wres .^ 2) + flux_res;
ssr_unscaled = sum(mids.wres_unscaled .^ 2) + flux_res;
end


function s = eqn_text(e)
if ischar(e), s = e; else, s = ''; end
end
