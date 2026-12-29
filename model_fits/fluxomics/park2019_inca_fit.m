function park2019_inca_fit()
% PARK2019_INCA_FIT Fit the E. coli conditions of Park et al. (2019) with INCA 2.5, each with the
% lumped network and the elementary one (aldolase in two steps, FBA1 and FBA2).
%
% Models: models/park2019/inca/park2019_<condition>_<variant>.m, written by park2019_to_inca.py.
%
% Starts of each fit, run in parallel:
%   random              the feasible points of park2019_<...>_starts.csv
%   freeflux best fit   the best fit of paper_scripts/park2019_fit
%   lumped best fit     elementary only: the lumped fit with FBA2 near equilibrium, so the fit can
%                       do at least as well as the lumped one
% A last fit restarts from the best start and is kept if it is no worse.
%
% Differences from the freeflux fits: INCA fits one scaling factor per MID (SSR_unscaled is the same
% fit with every factor set to 1), and each solvent leak has one fraction per direction.
%
% Outputs, in results/model_fits/park2019_inca/:
%   summary.csv                    one row per condition and variant
%   <variant>/<condition>/
%     sim_check.csv                INCA's MIDs at the freeflux best fit, to check the conversion
%     start_objectives.csv         every start
%     fluxes.csv                   every INCA flux with its bounds
%     parameters.csv, mid_fit.csv, flux_fit.csv
%     inca_fit.mat                 mfit (the model at the best fit) and f (INCA's fit)
% A new fit also saves the unfitted model for the INCA GUI, next to its .m file.
% model_comparison/park2019_inca_compare.py turns the fluxes into net and exchange fluxes and dG.
%
% Fits with a saved inca_fit.mat are not repeated unless REFIT is true; their tables are rebuilt
% from the saved fit. Run from the repository root:
%   matlab -batch "addpath('model_fits/fluxomics'); park2019_inca_fit"

CONDITIONS = {'ecoli_nh4', 'ecoli_arg', 'ecoli_nup', 'ecoli_plim', 'ecoli_pup', ...
              'ecoli_anaer', 'ecoli_oup'};
VARIANTS = {'lumped', 'elementary'};
REFIT = false;
NESTED_XCH = 1e4 * (1 - 1e-9);      % FBA2's exchange flux in the nested start (its bound is 1e4)
N_WORKERS = 12;

addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'common'));
model_dir = fullfile(incafit.project_dir(), 'models', 'park2019', 'inca');
out_root = fullfile(incafit.project_dir(), 'results', 'model_fits', 'park2019_inca');
incafit.setup(0, model_dir);

summary = table();
for c = 1:numel(CONDITIONS)
    lumped_fit = [];
    for v = 1:numel(VARIANTS)
        condition = CONDITIONS(c); variant = VARIANTS(v);
        name = sprintf('park2019_%s_%s', condition{1}, variant{1});
        out = fullfile(out_root, variant{1}, condition{1});
        m = feval(name);
        if REFIT || ~isfile(fullfile(out, 'inca_fit.mat'))
            incafit.setup(N_WORKERS, model_dir);
            [V, origin] = random_starts(m, fullfile(model_dir, name));
            if strcmp(variant{1}, 'elementary')
                V(end + 1, :) = from_lumped(m, lumped_fit, NESTED_XCH); %#ok<AGROW>
                origin{end + 1} = 'lumped best fit'; %#ok<AGROW>
            end
            [f, starts] = fit_model(m, V, origin);
            mfit = fit2mod(m, f);
            if ~exist(out, 'dir'), mkdir(out); end
            writetable(starts, fullfile(out, 'start_objectives.csv'));
            save(fullfile(out, 'inca_fit.mat'), 'mfit', 'f');
            save(fullfile(model_dir, [name '.mat']), 'm');
        else
            load(fullfile(out, 'inca_fit.mat'), 'mfit', 'f');
            starts = readtable(fullfile(out, 'start_objectives.csv'), 'TextType', 'char');
        end
        if strcmp(variant{1}, 'lumped'), lumped_fit = mfit; end

        write_simulation(simulate(m), fullfile(out, 'sim_check.csv'));
        summary = [summary; table(condition, variant), ...
                   write_tables(out, mfit, f, starts)]; %#ok<AGROW>
        writetable(summary, fullfile(out_root, 'summary.csv'));
    end
end
disp(summary);
end


function [V, origin] = random_starts(m, file)
% Flux vectors, one per row: the random starts of the model's files, then the model's own fluxes
% (the freeflux best fit).
ids = readtable([file '_fluxes.csv'], 'TextType', 'char').id;
S = readmatrix([file '_starts.csv']);
[found, idx] = ismember(ids, m.rates.flx.id);
if ~all(found), error('unknown flux ids in %s_fluxes.csv', file); end
n = size(S, 1);
V = repmat(m.rates.flx.val, n + 1, 1);
V(1:n, idx) = S;
origin = [repmat({'random'}, n, 1); {'freeflux best fit'}];
end


function val = from_lumped(m, lumped, xch)
% The elementary model's fluxes at the lumped fit: FBA1 takes FBA's fluxes, FBA2 its net flux at
% exchange flux XCH.
src = containers.Map(lumped.rates.flx.id, num2cell(lumped.rates.flx.val));
net = src('FBA.f') - src('FBA.b');
src('FBA1.f') = src('FBA.f');
src('FBA1.b') = src('FBA.b');
src('FBA2.f') = xch + max(net, 0);
src('FBA2.b') = xch + max(-net, 0);
val = cellfun(@(id) src(id), m.rates.flx.id);
end


function [f, starts] = fit_model(m, V, origin)
% The best fit and the table of every start; V has the starting fluxes of one start per row.
n = numel(origin);
fits = cell(n, 1);
[SSR, seconds] = deal(zeros(n, 1));
parfor s = 1:n
    t0 = tic;
    mk = m; mk.rates.flx.val = V(s, :);
    fits{s} = incafit.local_fit(mk);
    SSR(s) = fits{s}.chi2;
    seconds(s) = toc(t0);
end
start = zeros(n, 1);                                  % 0: freeflux best fit
is_random = strcmp(origin, 'random');
start(is_random) = 1:sum(is_random);
start(strcmp(origin, 'lumped best fit')) = -1;
starts = table(start, origin, SSR, seconds);

[~, best] = min(SSR);
f = incafit.local_fit(fit2mod(m, fits{best}));
if ~(f.chi2 <= SSR(best)), f = fits{best}; end
end


function row = write_tables(out, mfit, f, starts)
% Write the tables of one fit and return its row of the summary.
flx = mfit.rates.flx;
writetable(table(flx.id(:), flx.val(:), flx.lb(:), flx.ub(:), 'VariableNames', ...
                 {'id', 'value', 'lb', 'ub'}), fullfile(out, 'fluxes.csv'));
writetable(incafit.parameter_table(f), fullfile(out, 'parameters.csv'));
[mids, measured_fluxes, SSR_unscaled] = incafit.inca_residuals(f);
writetable(mids, fullfile(out, 'mid_fit.csv'));
writetable(measured_fluxes, fullfile(out, 'flux_fit.csv'));

SSR = f.chi2;
[lowest, best] = min(starts.SSR);
best_start = starts.start(best); best_origin = starts.origin(best);
n_starts = height(starts); n_within_1 = sum(starts.SSR <= lowest + 1);
SSR_from_freeflux_fit = starts.SSR(strcmp(starts.origin, 'freeflux best fit'));
seconds = sum(starts.seconds);
row = [table(SSR, SSR_unscaled), ...
       incafit.fit_statistics(f, SSR, height(mids) + height(measured_fluxes)), ...
       table(best_start, best_origin, n_starts, n_within_1, SSR_from_freeflux_fit, seconds)];
end


function write_simulation(s, file)
% Every simulated MID, including masses that were not measured.
fh = fopen(file, 'w');
fprintf(fh, 'experiment,fragment,isotopologue,simulated\n');
for k = 1:length(s)
    if ~strcmp(char(s(k).type), 'MS'), continue; end
    for i = 1:numel(s(k).val)
        fprintf(fh, '%s,%s,%d,%.17g\n', char(s(k).expt), char(s(k).id), i - 1, s(k).val(i));
    end
end
fclose(fh);
end
