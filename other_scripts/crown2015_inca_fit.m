function crown2015_inca_fit()
% CROWN2015_INCA_FIT Fit the Crown et al. (2015) model with INCA 2.5.
%
% The INCA models are written by other_scripts/crown2015_to_inca.py
% (models/ecoli_crown2015/inca/crown2015_<model>.m) with the set-up of crown2015_fit.py:
% the 14 parallel glucose tracer experiments, every isotopologue of mdv_corrected.csv
% (sd 0.004), v1 fixed at 100, v65 measured at 70 +- 5 and one G-value per amino acid and
% experiment (pseudo-reactions, INCA manual Appendix D).
%
% Each model gets N_STARTS local fits from random starts (INCA's fit_reinit: the initial
% fluxes, Crown's COMPLETE-MFA fit, perturbed by up to fit_nudge orders of magnitude), run
% in parallel, and one final local fit from the best of them. The elementary model gets one
% more start from the lumped best fit (the aldolase, ICDH and malic-enzyme release steps
% near equilibrium), so it can only do as well as or better than the lumped one.
%
% Differences from the freeflux fit (crown2015_fit.py), all from INCA:
%   - INCA fits one scaling factor per measured MID (no option turns them off). SSR is
%     INCA's objective; SSR_unscaled is the same fit with every scaling factor set to 1;
%   - natural 13C is 1.0816% (freeflux 1.07%);
%   - INCA renormalises each measured MID to sum 1 (and its sd by the same factor).
% INCA's simulation keeps every isotopologue, but sim2mod drops those above the largest mass
% shift the tracers can reach, so mid_fit.csv is built from INCA's residuals instead.
%
% Outputs, in results/other_scripts/crown2015_inca/:
%   summary.csv                  per model: SSR, SSR_unscaled, measurements, parameters,
%                                dof, 95% chi2 range, accepted, best start, starts within 1
%   <model>/start_objectives.csv SSR and seconds of every start
%   <model>/fitted_fluxes.csv    per reaction: net, exch, v_f, v_b, dG (kJ/mol)
%   <model>/g_values.csv         G-value of each experiment and amino acid
%   <model>/mid_fit.csv          per isotopologue: measured (as INCA normalised it),
%                                simulated, scaling factor, (scaled - measured) / sd and
%                                (simulated - measured) / sd
%   <model>/parameters.csv       every INCA parameter with its local standard error
%   <model>/inca_fit.mat         mfit (the model at the best fit) and f (INCA's fitdata)
% and models/ecoli_crown2015/inca/crown2015_<model>.mat (the unfitted model, variable m),
% which the INCA GUI opens.
%
% Run from the repository root: matlab -batch "addpath('other_scripts'); crown2015_inca_fit"
% A model with a saved inca_fit.mat is not refitted unless REFIT is true; its tables are rebuilt
% from the saved fit. reversible_me and maea_steps lie between lumped and elementary: lumped with
% reversible single-step malic enzymes, and lumped with only MaeA in two steps.

INCA_DIR = fullfile(getenv('HOME'), 'matlab_programs', 'inca2.5');
MODELS = {'lumped', 'elementary', 'reversible_me', 'maea_steps'};
N_STARTS = 20;
N_WORKERS = 12;
RNG_SEED = 2015;
RT = 8.314e-3 * 310.15;          % kJ/mol, 37 C
NEST_XCH = 1e4;                  % exchange flux of the release steps in the nested start
CONFIDENCE = 0.95;
REFIT = false;                   % true: refit models that already have a saved fit

script_dir = fileparts(mfilename('fullpath'));
project = fileparts(script_dir);
model_dir = fullfile(project, 'models', 'ecoli_crown2015', 'inca');
out_root = fullfile(project, 'results', 'other_scripts', 'crown2015_inca');
addpath(genpath(INCA_DIR));
addpath(model_dir);
addpath(script_dir);
if ~exist(out_root, 'dir'), mkdir(out_root); end

saved = @(name) isfile(fullfile(out_root, name, 'inca_fit.mat'));
if REFIT || ~all(cellfun(saved, MODELS))
    pool = gcp('nocreate');
    if ~isempty(pool) && pool.NumWorkers ~= N_WORKERS, delete(pool); pool = []; end
    if isempty(pool), pool = parpool('Processes', N_WORKERS); end
    wait(parfevalOnAll(pool, @addpath, 0, genpath(INCA_DIR), model_dir, script_dir));   % INCA's classes
end

summary = table();
lumped_fit = [];
for i = 1:numel(MODELS)
    name = MODELS{i};
    out = fullfile(out_root, name);
    if ~exist(out, 'dir'), mkdir(out); end
    m = feval(['crown2015_' name]);
    save(fullfile(model_dir, ['crown2015_' name '.mat']), 'm');
    if ~REFIT && saved(name)
        load(fullfile(out, 'inca_fit.mat'), 'mfit', 'f');
        so = readtable(fullfile(out, 'start_objectives.csv'));
        starts = so.start'; origin = so.origin'; ssr = so.SSR'; secs = so.seconds';
        [~, best] = min(ssr);
        final_secs = 0;
    else
    % random starts, in parallel
    fits = cell(1, N_STARTS);
    secs = zeros(1, N_STARTS);
    fprintf('%s: %d random starts on %d workers\n', name, N_STARTS, N_WORKERS);
    parfor s = 1:N_STARTS
        tic;
        fits{s} = run_start(m, true, RNG_SEED + s);
        secs(s) = toc;
    end
    ssr = cellfun(@(f) f.chi2, fits);
    origin = repmat({'random'}, 1, N_STARTS);
    starts = 1:N_STARTS;

    % nested start for the elementary model
    if ~strcmp(name, 'lumped') && ~isempty(lumped_fit)
        tic;
        fits{end + 1} = run_start(nested_start(m, lumped_fit, NEST_XCH), false, RNG_SEED);
        secs(end + 1) = toc;
        ssr(end + 1) = fits{end}.chi2;
        origin{end + 1} = 'lumped best fit';
        starts(end + 1) = 0;
    end

    % final local fit from the best start
    [~, best] = min(ssr);
    tic;
    f = run_start(fit2mod(m, fits{best}), false, RNG_SEED);
    final_secs = toc;
    if f.chi2 > ssr(best), f = fits{best}; end
    mfit = fit2mod(m, f);
    fprintf('%s: best SSR %.4f (start %d, %s), final %.4f\n', name, ssr(best), ...
            starts(best), origin{best}, f.chi2);

    writetable(table(starts', origin', ssr', secs', 'VariableNames', ...
               {'start', 'origin', 'SSR', 'seconds'}), fullfile(out, 'start_objectives.csv'));
    save(fullfile(out, 'inca_fit.mat'), 'mfit', 'f');
    end
    if strcmp(name, 'lumped'), lumped_fit = mfit; end

    [fluxes, gvals, params] = parameter_tables(f, RT);
    writetable(fluxes, fullfile(out, 'fitted_fluxes.csv'));
    writetable(gvals, fullfile(out, 'g_values.csv'));
    writetable(params, fullfile(out, 'parameters.csv'));
    [mids, ssr_unscaled, ssr_check] = mid_table(f);
    writetable(mids, fullfile(out, 'mid_fit.csv'));
    if abs(ssr_check - f.chi2) > 1e-6 * f.chi2
        warning('%s: SSR rebuilt from the residuals %.6f differs from INCA''s %.6f', ...
                name, ssr_check, f.chi2);
    end

    n_meas = height(mids) + 1;   % MID isotopologues + the v65 flux
    n_par = sum(f.par.free);
    lo = chi2inv((1 - CONFIDENCE) / 2, f.dof);
    hi = chi2inv(1 - (1 - CONFIDENCE) / 2, f.dof);
    row = table({name}, f.chi2, ssr_unscaled, n_meas, n_par, ...
                sum(strcmp(params.type, 'Norm') & params.free), f.dof, lo, hi, f.chi2 <= hi, ...
                starts(best), origin(best), numel(ssr), sum(ssr <= min(ssr) + 1), ...
                sum(secs) + final_secs, 'VariableNames', ...
                {'model', 'SSR', 'SSR_unscaled', 'n_meas', 'n_params', 'n_scaling', 'dof', ...
                 'chi2_lo', 'chi2_hi', 'accepted', 'best_start', 'best_origin', 'n_starts', ...
                 'n_within_1', 'seconds'});
    summary = [summary; row]; %#ok<AGROW>
    writetable(summary, fullfile(out_root, 'summary.csv'));
end
disp(summary);
end


function f = run_start(m, reinit, seed)
% One local INCA fit, randomised from the model's fluxes if REINIT.
rng(seed);
m.options.fit_starts = 1;
m.options.fit_reinit = reinit;
m.options.hpc_on = false;
evalc('f = estimate(m);');
end


function m = nested_start(m, lumped, xch)
% Elementary model at the lumped best fit: shared reactions keep their fluxes, the first
% step of aldolase, ICDH and each malic enzyme takes the lumped reaction's fluxes and the
% release step sits near equilibrium.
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
        base = extractBefore(rxn, '_1');
        hit = strcmp(src_ids, [base dir]);
        if any(hit), val(k) = src_val(hit); else, val(k) = 0; end   % irreversible: no .b
    elseif endsWith(rxn, '_2')
        base = extractBefore(rxn, '_2');
        net = src_val(strcmp(src_ids, [base '.f']));
        back = src_val(strcmp(src_ids, [base '.b']));
        if ~isempty(back), net = net - back; end
        if strcmp(dir, '.f'), val(k) = xch + max(net, 0); else, val(k) = xch + max(-net, 0); end
    elseif any(strcmp(src_ids, [rxn '.f']))
        val(k) = 0;                                    % irreversible in the lumped model
    else
        error('no lumped flux for %s', ids{k});
    end
end
m.rates.flx.val = val;
m.rates.flx.val = mod2stoich(m)';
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
expt = cellfun(@(t) str2double(t{1}), tok);
aa = cellfun(@(t) t{2}, tok, 'UniformOutput', false);
gvals = table(expt, aa, val(lab), 'VariableNames', {'experiment', 'amino_acid', 'g_value'});
end


function [mids, ssr_unscaled, ssr_check] = mid_table(f)
% Measured and fitted MIDs from INCA's residuals. fit = scaling factor * simulated.
norm_ids = f.par.id(strcmp(f.par.type, 'Norm'));
norm_val = f.par.val(strcmp(f.par.type, 'Norm'));
rows = {};
flux_res = 0;
for k = 1:length(f.mnt)
    r = f.mnt(k).res;
    expt = f.mnt(k).expt{1};
    id = f.mnt(k).id{1};
    if ~strcmp(f.mnt(k).type{1}, 'MS')
        flux_res = flux_res + sum(r.val .^ 2);
        continue
    end
    h = norm_val(strcmp(norm_ids, sprintf('%s %s  norm', expt, id)));
    if isempty(h), h = 1; end
    for i = 1:numel(r.val)
        sim = r.fit(i) / h;
        rows(end + 1, :) = {expt, id, str2double(r.peak{i}(2:end)), r.data(i), sim, h, ...
                            r.val(i), (sim - r.data(i)) / r.std(i)}; %#ok<AGROW>
    end
end
mids = cell2table(rows, 'VariableNames', {'experiment', 'fragment', 'isotopologue', ...
                  'measured', 'simulated', 'scaling', 'wres', 'wres_unscaled'});
ssr_unscaled = sum(mids.wres_unscaled .^ 2) + flux_res;
ssr_check = sum(mids.wres .^ 2) + flux_res;
end


function s = eqn_text(e)
if ischar(e), s = e; else, s = ''; end
end
