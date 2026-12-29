function crown2015_inca_fit()
% CROWN2015_INCA_FIT Fit the Crown et al. (2015) data, 14 parallel glucose tracer experiments,
% with INCA 2.5 and four networks:
%   lumped          Crown's network
%   elementary      aldolase, isocitrate dehydrogenase and both malic enzymes in two steps
%   reversible_me   lumped, with reversible malic enzymes
%   maea_steps      lumped, with only malic enzyme MaeA in two steps
%
% Models: models/ecoli_crown2015/inca/, written by crown2015_to_inca.py.
%
% Starts of each fit: N_STARTS of INCA's random starts (Crown's fluxes, randomised) and, except for
% lumped, the lumped best fit with the release steps near equilibrium. A last fit restarts from the
% best start and is kept if it is no worse.
%
% INCA fits one scaling factor per MID. SSR_unscaled is the same fit with every factor set to 1.
% INCA also normalises each measured MID to sum 1.
%
% Outputs, in results/model_fits/crown2015_inca/:
%   summary.csv                    one row per network
%   <network>/
%     start_objectives.csv         every start
%     fitted_fluxes.csv            net, exchange, forward and backward flux, dG (kJ/mol)
%     g_values.csv, parameters.csv, mid_fit.csv
%     inca_fit.mat                 mfit (the model at the best fit) and f (INCA's fit)
% A new fit also saves the unfitted model for the INCA GUI, next to its .m file.
%
% Networks with a saved inca_fit.mat are not refitted unless REFIT is true; their tables are rebuilt
% from the saved fit. Run from the repository root:
%   matlab -batch "addpath('model_fits/fluxomics'); crown2015_inca_fit"

NETWORKS = {'lumped', 'elementary', 'reversible_me', 'maea_steps'};
REFIT = false;
opt.N_STARTS = 20;
opt.RNG_SEED = 2015;
NESTED_XCH = 1e4;                   % exchange flux of the release steps in the nested start
N_WORKERS = 12;
N_FLUX_MEAS = 1;                    % acetate (v65)

addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'common'));
model_dir = fullfile(incafit.project_dir(), 'models', 'ecoli_crown2015', 'inca');
out_root = fullfile(incafit.project_dir(), 'results', 'model_fits', 'crown2015_inca');
incafit.setup(0, model_dir);

summary = table();
lumped_fit = [];
for i = 1:numel(NETWORKS)
    model = NETWORKS(i);
    out = fullfile(out_root, model{1});
    m = feval(['crown2015_' model{1}]);
    if REFIT || ~isfile(fullfile(out, 'inca_fit.mat'))
        incafit.setup(N_WORKERS, model_dir);
        nested = [];
        if ~isempty(lumped_fit)
            nested = incafit.crown_from_lumped(m, lumped_fit, NESTED_XCH);
            nested.rates.flx.val = mod2stoich(nested)';
        end
        [f, starts] = fit_model(m, nested, opt);
        mfit = fit2mod(m, f);
        if ~exist(out, 'dir'), mkdir(out); end
        writetable(starts, fullfile(out, 'start_objectives.csv'));
        save(fullfile(out, 'inca_fit.mat'), 'mfit', 'f');
        save(fullfile(model_dir, ['crown2015_' model{1} '.mat']), 'm');
    else
        load(fullfile(out, 'inca_fit.mat'), 'mfit', 'f');
        starts = readtable(fullfile(out, 'start_objectives.csv'), 'TextType', 'char');
    end
    if strcmp(model{1}, 'lumped'), lumped_fit = mfit; end

    summary = [summary; table(model), write_tables(out, f, starts, N_FLUX_MEAS)]; %#ok<AGROW>
    writetable(summary, fullfile(out_root, 'summary.csv'));
end
disp(summary);
end


function [f, starts] = fit_model(m, nested, opt)
% The best fit and the table of every start. NESTED is the model at the nested start, or empty.
start = (1:opt.N_STARTS)';
origin = repmat({'random'}, opt.N_STARTS, 1);
models = repmat({m}, opt.N_STARTS, 1);
if ~isempty(nested)
    start(end + 1) = 0;
    origin{end + 1} = 'lumped best fit';
    models{end + 1} = nested;
end

n = numel(start);
fits = cell(n, 1);
[SSR, seconds] = deal(zeros(n, 1));
parfor s = 1:n
    t0 = tic;
    fits{s} = incafit.local_fit(models{s}, strcmp(origin{s}, 'random'), opt.RNG_SEED + start(s));
    SSR(s) = fits{s}.chi2;
    seconds(s) = toc(t0);
end
starts = table(start, origin, SSR, seconds);

[~, best] = min(SSR);
f = incafit.local_fit(fit2mod(m, fits{best}), false, opt.RNG_SEED);
if f.chi2 > SSR(best), f = fits{best}; end
end


function row = write_tables(out, f, starts, n_flux_meas)
% Write the tables of one fit and return its row of the summary.
writetable(removevars(incafit.flux_table(f), {'net_sd', 'xch_sd'}), ...
           fullfile(out, 'fitted_fluxes.csv'));
writetable(renamevars(incafit.g_value_table(f), 'metabolite', 'amino_acid'), ...
           fullfile(out, 'g_values.csv'));
writetable(incafit.parameter_table(f), fullfile(out, 'parameters.csv'));
[mids, ~, SSR_unscaled] = incafit.inca_residuals(f);
writetable(removevars(mids, 'sd'), fullfile(out, 'mid_fit.csv'));

SSR = f.chi2;
[lowest, best] = min(starts.SSR);
best_start = starts.start(best); best_origin = starts.origin(best);
n_starts = height(starts); n_within_1 = sum(starts.SSR <= lowest + 1);
seconds = sum(starts.seconds);
row = [table(SSR, SSR_unscaled), incafit.fit_statistics(f, SSR, height(mids) + n_flux_meas), ...
       table(best_start, best_origin, n_starts, n_within_1, seconds)];
end
