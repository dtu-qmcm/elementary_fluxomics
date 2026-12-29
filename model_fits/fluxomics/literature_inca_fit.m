function literature_inca_fit()
% LITERATURE_INCA_FIT Fit the literature 13C-MFA problems with INCA 2.5, each with the published
% (lumped) network and the mechanistic one (aldolase, isocitrate dehydrogenase and malic enzymes
% in two steps).
%
% Models: models/literature/<study>/inca/, written by literature_to_inca.py and listed in
% models/literature/inca_problems.csv.
%
% Starts of each fit, run in parallel:
%   perturbed    half of N_STARTS: the published fluxes, perturbed (incafit.perturb)
%   random       the other half: INCA's own random starts. They cover the whole bounds (up to
%                1e5), so most end far from the optimum
%   lumped best fit   mechanistic only: the lumped fit with the release steps near equilibrium,
%                at each exchange flux of NESTED_XCH, so the fit should not end above the lumped one
% A last fit restarts from the best start. It is kept only if it improves, because a restart begins
% with new scaling factors and can end in a worse minimum.
%
% Starts are ranked by SSR_verified: the model is simulated again at the fitted fluxes, with the
% least-squares scaling factor of each MID. A fit whose INCA SSR differs from it by more than
% VERIFY_TOL is marked as not consistent.
%
% Outputs, in results/model_fits/literature_inca/:
%   summary.csv                    one row per problem and variant
%   <study>/<fit>/<variant>/
%     start_objectives.csv         every start
%     fitted_fluxes.csv            net, exchange, forward and backward flux, dG (kJ/mol)
%     g_values.csv, parameters.csv, mid_fit.csv
%     inca_fit.mat                 mfit (the model at the best fit) and f (INCA's fit)
%
% Problems with a saved inca_fit.mat are not refitted unless REFIT is true; their tables are
% rebuilt from the saved fit. Run from the repository root:
%   matlab -batch "addpath('model_fits/fluxomics'); literature_inca_fit"

PROBLEMS = {};                      % {'<study>/<fit>', ...}; empty: every problem
REFIT = false;
opt.N_STARTS = 50;
opt.NESTED_XCH = [1e2 1e3 1e4];     % exchange fluxes of the release steps in the nested starts
opt.RNG_SEED = 2026;
N_WORKERS = 12;
VERIFY_TOL = 1e-2;                  % relative
VARIANTS = {'lumped', 'mechanistic'};

addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'common'));
model_root = fullfile(incafit.project_dir(), 'models', 'literature');
out_root = fullfile(incafit.project_dir(), 'results', 'model_fits', 'literature_inca');
problems = readtable(fullfile(model_root, 'inca_problems.csv'), 'TextType', 'char', ...
                     'Delimiter', ',');
model_dirs = fullfile(model_root, unique(problems.study)', 'inca');
if ~isempty(PROBLEMS)
    problems = problems(ismember(strcat(problems.study, '/', problems.fit), PROBLEMS), :);
end
incafit.setup(0, model_dirs{:});

summary = table();
for p = 1:height(problems)
    problem = problems(p, :);
    lumped_fit = [];
    for v = 1:numel(VARIANTS)
        variant = VARIANTS{v};
        out = fullfile(out_root, problem.study{1}, problem.fit{1}, variant);
        m = feval(problem.(variant){1});
        if REFIT || ~isfile(fullfile(out, 'inca_fit.mat'))
            incafit.setup(N_WORKERS, model_dirs{:});
            nested = [];
            if strcmp(variant, 'mechanistic')
                nested = @(xch) feval(problem.nested{1}, m, lumped_fit, xch);
            end
            [f, starts] = fit_model(m, nested, opt);
            mfit = fit2mod(m, f);
            if ~exist(out, 'dir'), mkdir(out); end
            writetable(starts, fullfile(out, 'start_objectives.csv'));
            save(fullfile(out, 'inca_fit.mat'), 'mfit', 'f');
        else
            load(fullfile(out, 'inca_fit.mat'), 'mfit', 'f');
            starts = readtable(fullfile(out, 'start_objectives.csv'), 'TextType', 'char');
        end
        if strcmp(variant, 'lumped'), lumped_fit = mfit; end

        row = write_tables(out, m, f, starts, problem.n_flux_meas, VERIFY_TOL);
        summary = [summary; problem(:, {'study', 'fit'}), table({variant}, 'VariableNames', ...
                   {'variant'}), row, table(problem.published_ssr, 'VariableNames', ...
                   {'published_SSR'})]; %#ok<AGROW>
        fprintf('%s/%s %s: SSR %.4f, verified %.4f (%s)\n', problem.study{1}, problem.fit{1}, ...
                variant, f.chi2, row.SSR_verified, row.best_origin{1});
        if ~row.consistent, warning('INCA''s SSR and the verified SSR differ'); end
        writetable(summary, fullfile(out_root, 'summary.csv'));
    end
end
disp(summary(:, {'study', 'fit', 'variant', 'SSR_verified', 'dof', 'accepted', 'n_within_1'}));
end


function [f, starts] = fit_model(m, nested, opt)
% The best fit and the table of every start. NESTED(xch) gives a nested start, or is empty.
n_perturbed = floor(opt.N_STARTS / 2);
n_random = opt.N_STARTS - n_perturbed;
start = (1:opt.N_STARTS)';
origin = [repmat({'perturbed'}, n_perturbed, 1); repmat({'random'}, n_random, 1)];
seed = opt.RNG_SEED + start;
models = repmat({m}, opt.N_STARTS, 1);
if ~isempty(nested)
    for k = 1:numel(opt.NESTED_XCH)
        start(end + 1) = -k; %#ok<AGROW>
        origin{end + 1} = sprintf('lumped best fit, xch %g', opt.NESTED_XCH(k)); %#ok<AGROW>
        seed(end + 1) = opt.RNG_SEED; %#ok<AGROW>
        models{end + 1} = nested(opt.NESTED_XCH(k)); %#ok<AGROW>
    end
end

n = numel(start);
fits = cell(n, 1);
[SSR, SSR_verified, seconds] = deal(zeros(n, 1));
parfor s = 1:n
    t0 = tic;
    mk = models{s};
    if strcmp(origin{s}, 'perturbed'), mk = incafit.perturb(mk, seed(s)); end
    fits{s} = incafit.local_fit(mk, strcmp(origin{s}, 'random'), seed(s));
    SSR(s) = fits{s}.chi2;
    SSR_verified(s) = incafit.verified_ssr(m, fits{s});
    seconds(s) = toc(t0);
end
starts = table(start, origin, SSR, SSR_verified, seconds);

[~, best] = min(SSR_verified);
f = incafit.local_fit(fit2mod(m, fits{best}), false, opt.RNG_SEED);
if ~(incafit.verified_ssr(m, f) < SSR_verified(best)), f = fits{best}; end
end


function row = write_tables(out, m, f, starts, n_flux_meas, verify_tol)
% Write the tables of one fit and return its row of the summary.
writetable(removevars(incafit.flux_table(f), {'net_sd', 'xch_sd'}), ...
           fullfile(out, 'fitted_fluxes.csv'));
writetable(incafit.g_value_table(f), fullfile(out, 'g_values.csv'));
writetable(incafit.parameter_table(f), fullfile(out, 'parameters.csv'));
[mids, SSR_verified, SSR_unscaled] = incafit.verified_mid_table(m, f);
writetable(mids, fullfile(out, 'mid_fit.csv'));

SSR = f.chi2;
consistent = abs(SSR_verified - SSR) <= verify_tol * max(SSR, 1);
[lowest, best] = min(starts.SSR_verified);
best_start = starts.start(best); best_origin = starts.origin(best);
n_starts = height(starts); n_within_1 = sum(starts.SSR_verified <= lowest + 1);
seconds = sum(starts.seconds);
row = [table(SSR, SSR_verified, consistent, SSR_unscaled), ...
       incafit.fit_statistics(f, SSR_verified, height(mids) + n_flux_meas), ...
       table(best_start, best_origin, n_starts, n_within_1, seconds)];
end
