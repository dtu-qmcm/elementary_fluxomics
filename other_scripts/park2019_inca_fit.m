function park2019_inca_fit()
% PARK2019_INCA_FIT Fit the Park et al. (2019) models with INCA 2.5.
%
% The models are written by other_scripts/park2019_to_inca.py
% (models/park2019/inca/park2019_<condition>_<variant>.m, with the set-up of
% paper_scripts/park2019_fit: both tracer experiments, the paper's SDs, the
% measured fluxes and the paper's bounds). Each condition and variant gets:
%   - one simulation at the freeflux best fit (sim_check.csv), to check the conversion;
%   - one local fit from each of the N starts in park2019_<...>_starts.csv (random feasible
%     points, as the freeflux fits draw them), one from the freeflux best fit, and for the
%     elementary variant one from INCA's lumped best fit with FBA2 near equilibrium
%     (exchange NEST_XCH, its bound), so it can do at least as well as the lumped one;
%   - a final local fit from the best of them, kept only if it improves.
% The starts run in parallel on N_WORKERS workers.
%
% Differences from the freeflux fits, from INCA:
%   - INCA fits one scaling factor per measured MID (no option turns them off). SSR is
%     INCA's objective; SSR_unscaled is the same fit with every scaling factor set to 1,
%     which is freeflux's objective;
%   - bounds act on forward and backward fluxes (see park2019_to_inca.py for how the
%     paper's net and exchange bounds are written), and each leak has one fraction per
%     direction.
%
% Outputs, in results/other_scripts/park2019_inca/:
%   summary.csv                            per condition and variant: SSR, SSR_unscaled,
%                                          measurements, parameters, dof, 95% chi2 range,
%                                          best start, starts within 1 of the best, SSR of the
%                                          start from the freeflux best fit
%   <variant>/<condition>/start_objectives.csv  SSR and seconds of every start
%   <variant>/<condition>/fluxes.csv       every INCA flux at the best fit
%   <variant>/<condition>/parameters.csv   INCA's parameters with local standard errors
%   <variant>/<condition>/mid_fit.csv      per isotopologue: measured, simulated, scaling
%                                          factor, (scaled - measured)/sd, (simulated -
%                                          measured)/sd
%   <variant>/<condition>/flux_fit.csv     measured fluxes: measured, sd, fitted
%   <variant>/<condition>/sim_check.csv    INCA's MIDs at the freeflux best fit
%   <variant>/<condition>/inca_fit.mat     mfit (the model at the best fit) and f (fitdata)
% and models/park2019/inca/park2019_<condition>_<variant>.mat (variable m) for the INCA GUI.
% park2019_inca_compare.py turns these into net/exchange fluxes and dG and compares them
% with the freeflux fits.
%
% Run from the repository root: matlab -batch "addpath('other_scripts'); park2019_inca_fit"

INCA_DIR = fullfile(getenv('HOME'), 'matlab_programs', 'inca2.5');
CONDITIONS = {'ecoli_nh4', 'ecoli_arg', 'ecoli_nup', 'ecoli_plim', 'ecoli_pup', ...
              'ecoli_anaer', 'ecoli_oup'};     % E. coli only
VARIANTS = {'lumped', 'elementary'};
N_WORKERS = 12;
NEST_XCH = 1e4 * (1 - 1e-9);     % FBA2 exchange flux in the nested start (its bound is 1e4)
CONFIDENCE = 0.95;

script_dir = fileparts(mfilename('fullpath'));
project = fileparts(script_dir);
model_dir = fullfile(project, 'models', 'park2019', 'inca');
out_root = fullfile(project, 'results', 'other_scripts', 'park2019_inca');
addpath(genpath(INCA_DIR));
addpath(model_dir);
if ~exist(out_root, 'dir'), mkdir(out_root); end

pool = gcp('nocreate');
if ~isempty(pool) && pool.NumWorkers ~= N_WORKERS, delete(pool); pool = []; end
if isempty(pool), pool = parpool('Processes', N_WORKERS); end
wait(parfevalOnAll(pool, @addpath, 0, genpath(INCA_DIR), model_dir));   % INCA's classes

summary = table();
for c = 1:numel(CONDITIONS)
    cond = CONDITIONS{c};
    lumped_fit = [];
    for v = 1:numel(VARIANTS)
        variant = VARIANTS{v};
        name = sprintf('park2019_%s_%s', cond, variant);
        out = fullfile(out_root, variant, cond);
        if ~exist(out, 'dir'), mkdir(out); end
        t0 = tic;
        m = feval(name);
        save(fullfile(model_dir, [name '.mat']), 'm');
        write_sim(simulate(m), fullfile(out, 'sim_check.csv'));

        % starts: random (from the starts file), the freeflux best fit, the nested start
        T = readtable(fullfile(model_dir, [name '_fluxes.csv']), 'TextType', 'char');
        S = readmatrix(fullfile(model_dir, [name '_starts.csv']));
        [found, idx] = ismember(T.id, m.rates.flx.id);
        if ~all(found), error('%s: unknown flux ids in the starts file', name); end
        n = size(S, 1);
        V = repmat(m.rates.flx.val, n + 1, 1);
        V(1:n, idx) = S;
        origin = [repmat({'random'}, 1, n), {'freeflux best fit'}];
        starts = [1:n, 0];
        if strcmp(variant, 'elementary') && ~isempty(lumped_fit)
            V(end + 1, :) = nested_start(m, lumped_fit, NEST_XCH);
            origin{end + 1} = 'lumped best fit';
            starts(end + 1) = -1;
        end
        k = size(V, 1);
        ssr = nan(1, k);
        secs = zeros(1, k);
        vals = cell(1, k);
        fits = cell(1, k);
        fprintf('%s: %d starts on %d workers\n', name, k, N_WORKERS);
        parfor s = 1:k
            tic;
            mm = m;
            mm.rates.flx.val = V(s, :);
            f = run_fit(mm);
            ssr(s) = f.chi2;
            mf = fit2mod(mm, f);
            vals{s} = mf.rates.flx.val;
            fits{s} = f;
            secs(s) = toc;
        end

        % final local fit from the best start, kept only if it improves: restarting INCA
        % resets the scaling factors and can end at a higher SSR
        [~, best] = min(ssr);
        mb = m;
        mb.rates.flx.val = vals{best};
        f = run_fit(mb);
        if ~(f.chi2 <= ssr(best)), f = fits{best}; end
        mfit = fit2mod(m, f);
        if strcmp(variant, 'lumped'), lumped_fit = mfit; end
        fprintf('%s: best SSR %.4f (start %d, %s), final %.4f\n', name, ssr(best), ...
                starts(best), origin{best}, f.chi2);

        writetable(table(starts', origin', ssr', secs', 'VariableNames', ...
                   {'start', 'origin', 'SSR', 'seconds'}), fullfile(out, 'start_objectives.csv'));
        save(fullfile(out, 'inca_fit.mat'), 'mfit', 'f');
        writetable(table(mfit.rates.flx.id(:), mfit.rates.flx.val(:), mfit.rates.flx.lb(:), ...
                         mfit.rates.flx.ub(:), 'VariableNames', {'id', 'value', 'lb', 'ub'}), ...
                   fullfile(out, 'fluxes.csv'));
        writetable(parameter_table(f), fullfile(out, 'parameters.csv'));
        [mids, flx, ssr_unscaled, ssr_check] = residual_tables(f);
        writetable(mids, fullfile(out, 'mid_fit.csv'));
        writetable(flx, fullfile(out, 'flux_fit.csv'));
        if abs(ssr_check - f.chi2) > 1e-6 * max(f.chi2, 1)
            warning('%s: SSR rebuilt from the residuals %.6f differs from INCA''s %.6f', ...
                    name, ssr_check, f.chi2);
        end

        n_par = sum(f.par.free);
        n_scaling = sum(f.par.free & strcmp(f.par.type, 'Norm'));
        if f.dof > 0
            lo = chi2inv((1 - CONFIDENCE) / 2, f.dof);
            hi = chi2inv(1 - (1 - CONFIDENCE) / 2, f.dof);
        else
            lo = NaN; hi = NaN;
        end
        ff = ssr(strcmp(origin, 'freeflux best fit'));
        row = table({cond}, {variant}, f.chi2, ssr_unscaled, height(mids) + height(flx), ...
                    n_par, n_scaling, f.dof, lo, hi, f.chi2 <= hi, starts(best), origin(best), ...
                    k, sum(ssr <= min(ssr) + 1), ff, toc(t0), 'VariableNames', ...
                    {'condition', 'variant', 'SSR', 'SSR_unscaled', 'n_meas', 'n_params', ...
                     'n_scaling', 'dof', 'chi2_lo', 'chi2_hi', 'accepted', 'best_start', ...
                     'best_origin', 'n_starts', 'n_within_1', 'SSR_from_freeflux_fit', 'seconds'});
        summary = [summary; row]; %#ok<AGROW>
        writetable(summary, fullfile(out_root, 'summary.csv'));
    end
end
disp(summary);
end


function f = run_fit(m)
% One local INCA fit from the model's fluxes.
m.options.fit_starts = 1;
m.options.fit_reinit = false;
m.options.hpc_on = false;
evalc('f = estimate(m);');
end


function val = nested_start(m, lumped, xch)
% Elementary fluxes at the lumped best fit: FBA1 takes FBA's fluxes, FBA2 carries FBA's net
% flux at exchange XCH; every other flux is the lumped one.
src_ids = lumped.rates.flx.id;
src_val = lumped.rates.flx.val;
lv = @(id) src_val(strcmp(src_ids, id));
net = lv('FBA.f') - lv('FBA.b');
ids = m.rates.flx.id;
val = m.rates.flx.val;
for k = 1:numel(ids)
    switch ids{k}
        case 'FBA1.f', val(k) = lv('FBA.f');
        case 'FBA1.b', val(k) = lv('FBA.b');
        case 'FBA2.f', val(k) = xch + max(net, 0);
        case 'FBA2.b', val(k) = xch + max(-net, 0);
        otherwise
            hit = strcmp(src_ids, ids{k});
            if ~any(hit), error('no lumped flux for %s', ids{k}); end
            val(k) = src_val(hit);
    end
end
end


function write_sim(s, file)
% Every simulated MS isotopologue (all masses, not only the measured ones).
fh = fopen(file, 'w');
fprintf(fh, 'experiment,fragment,isotopologue,simulated\n');
for k = 1:length(s)
    if ~strcmp(char(s(k).type), 'MS'), continue; end
    v = s(k).val;
    for i = 1:numel(v)
        fprintf(fh, '%s,%s,%d,%.17g\n', char(s(k).expt), char(s(k).id), i - 1, v(i));
    end
end
fclose(fh);
end


function params = parameter_table(f)
p = f.par;
eqn = cellfun(@eqn_text, p.eqn(:), 'UniformOutput', false);
params = table(p.id(:), p.type(:), eqn, p.val(:), p.std(:), p.free(:), 'VariableNames', ...
               {'id', 'type', 'equation', 'value', 'std', 'free'});
end


function [mids, flx, ssr_unscaled, ssr_check] = residual_tables(f)
% Measured and fitted MIDs and fluxes from INCA's residuals. MS fit = scaling factor *
% simulated.
norm_ids = f.par.id(strcmp(f.par.type, 'Norm'));
norm_val = f.par.val(strcmp(f.par.type, 'Norm'));
rows = {};
frows = {};
for k = 1:length(f.mnt)
    r = f.mnt(k).res;
    expt = f.mnt(k).expt{1};
    id = f.mnt(k).id{1};
    if ~strcmp(f.mnt(k).type{1}, 'MS')
        fids = f.mnt(k).id;
        for i = 1:numel(r.val)
            frows(end + 1, :) = {fids{min(i, numel(fids))}, r.data(i), r.std(i), r.fit(i), ...
                                 r.val(i)}; %#ok<AGROW>
        end
        continue
    end
    h = norm_val(strcmp(norm_ids, sprintf('%s %s  norm', expt, id)));
    if isempty(h), h = 1; end
    for i = 1:numel(r.val)
        sim = r.fit(i) / h;
        rows(end + 1, :) = {expt, id, str2double(r.peak{i}(2:end)), r.data(i), r.std(i), ...
                            sim, h, r.val(i), (sim - r.data(i)) / r.std(i)}; %#ok<AGROW>
    end
end
mids = cell2table(rows, 'VariableNames', {'experiment', 'fragment', 'isotopologue', ...
                  'measured', 'sd', 'simulated', 'scaling', 'wres', 'wres_unscaled'});
flx = cell2table(frows, 'VariableNames', {'reaction', 'measured', 'sd', 'fitted', 'wres'});
ssr_unscaled = sum(mids.wres_unscaled .^ 2) + sum(flx.wres .^ 2);
ssr_check = sum(mids.wres .^ 2) + sum(flx.wres .^ 2);
end


function s = eqn_text(e)
if ischar(e), s = e; else, s = ''; end
end
