function literature_power_screen()
% LITERATURE_POWER_SCREEN Could the published experiments have shown the two-step mechanisms?
%
% The noise-free part of the power test. For every literature fit that the mechanistic network did
% not improve, data are simulated with the mechanistic network and fitted with the lumped one. The
% SSR that is left, lambda, is the signal of the mechanism in that experiment: the SSR drop to expect
% in the real comparison is about lambda + the extra parameters. Transketolase and transaldolase are
% half reactions in both networks.
%
% Truth: the fluxes of the study's own lumped fit, with the steps of aldolase, isocitrate
% dehydrogenase and malic enzyme at the energies of a scenario (powertest.energies; "crown" has those
% of the Crown 2015 fit). Tracers, fragments, SDs and flux measurements are the study's.
%
% Controls:
%   nested      release steps at equilibrium, where both networks are the same: lambda must be 0
%   crown_fit   Crown 2015 with every flux of its mechanistic fit
%   only_<id>   Crown 2015 with one tracer at a time (its real SSR drops are 0-2.2)
%
% Outputs, in results/model_fits/literature_power/:
%   screen.csv         per design and scenario: lambda, the SSR of the mechanistic network at the
%                      truth (must be 0), starts within 0.1 of the best, net fluxes
%   screen_starts.csv  every start
%   screen_fits.mat    the cases, with truth and best lumped fluxes, for literature_power_noise.m
% literature_power.py turns lambda into power.
%
% Run from the repository root (~40 min):
%   matlab -batch "addpath('model_fits/model_comparison'); literature_power_screen"

N_WORKERS = 12;
N_STARTS = 8;
RNG_SEED = 2027;
NESTED_XCH = 1e4;                % release-step exchange flux near equilibrium

addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'common'));
out = powertest.setup(N_WORKERS);
designs = powertest.designs();
cases = cell(1, numel(designs));
parfor d = 1:numel(designs)
    cases{d} = make_cases(designs(d), powertest.energies(), NESTED_XCH);
end
cases = [cases{:}];
fprintf('%d designs, %d cases\n', numel(designs), numel(cases));

[ssr, vals, seconds] = powertest.fit_cases(designs, cases, N_STARTS, RNG_SEED, 'fit');

[lambda, best] = min(ssr, [], 2);
for c = 1:numel(cases), cases(c).best_val = vals{c, best(c)}; end
save(fullfile(out, 'screen_fits.mat'), 'cases');

labels = table({cases.study}', {cases.fit}', {cases.scenario}', 'VariableNames', ...
               {'study', 'fit', 'scenario'});
n_experiments = arrayfun(@(c) sum(c.on), cases)';
nets = vertcat(cases.net);
screen = [labels, table(n_experiments, [cases.dk]', lambda, [cases.ssr_truth]', ...
          sum(ssr <= lambda + 0.1, 2), nets(:, 1), nets(:, 2), nets(:, 3), nets(:, 4), ...
          'VariableNames', {'n_experiments', 'dk', 'lambda', 'SSR_at_truth', 'n_within_0p1', ...
          'net_FBA', 'net_ICDH', 'net_MaeB', 'net_MaeA'})];
writetable(screen, fullfile(out, 'screen.csv'));
[c, start] = ndgrid(1:numel(cases), 1:N_STARTS);
starts = [labels(c(:), :), table(start(:), ssr(:), seconds(:), 'VariableNames', ...
          {'start', 'SSR', 'seconds'})];
writetable(starts, fullfile(out, 'screen_starts.csv'));
disp(screen);
end


function cases = make_cases(d, energies, nested_xch)
% One case per scenario, and per single tracer for the Crown scenarios.
base = d.nested(d.mechanistic, d.lumped_model, nested_xch);
scenarios = [{'nested'}, fieldnames(energies)'];
if ~isempty(d.mechanistic_val), scenarios{end + 1} = 'crown_fit'; end
cases = struct([]);
for s = scenarios
    truth = base; net = nan(1, 4); matched = d.lumped_val;
    switch s{1}
        case 'nested'
        case 'crown_fit'
            truth.rates.flx.val = d.mechanistic_val;
        otherwise
            [truth, net] = powertest.set_steps(base, d, energies.(s{1}));
            matched = powertest.matched_start(d, energies.(s{1}));
    end
    data = powertest.simulate_data(truth, d.lumped);
    ssr_truth = powertest.ssr_at(powertest.with_data(d.mechanistic, data), truth.rates.flx.val);

    n = numel(data.ms);
    masks = {true(1, n)}; names = {d.fit};
    if d.single_tracers && startsWith(s{1}, 'crown')
        for k = 1:n
            masks{end + 1} = (1:n) == k; %#ok<AGROW>
            names{end + 1} = ['only_' data.expt{k}]; %#ok<AGROW>
        end
    end
    for k = 1:numel(masks)
        c = struct('design', d.index, 'study', d.study, 'fit', names{k}, 'scenario', s{1}, ...
                   'on', masks{k}, 'dk', d.dk, 'data', data, 'truth', truth.rates.flx.val, ...
                   'matched', matched, 'ssr_truth', ssr_truth, 'net', net, 'best_val', []);
        cases = [cases, c]; %#ok<AGROW>
    end
end
end
