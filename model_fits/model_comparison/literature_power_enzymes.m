function literature_power_enzymes()
% LITERATURE_POWER_ENZYMES Which enzyme gives the signal found by literature_power_screen.m?
%
% The same noise-free signal lambda, with one enzyme in two steps at a time ('all' and 'none' are
% controls). The others behave as single reactions: step 2 at equilibrium, and step 1 at the overall
% energy (aldolase) or irreversible (isocitrate dehydrogenase, malic enzymes).
%
% Designs: Crown 2015 with all 14 tracers and with its six single-carbon tracers (the design of
% Leighty 2013), and the two literature designs with a signal.
%
% Output: results/model_fits/literature_power/enzymes.csv. Run from the repository root:
%   matlab -batch "addpath('model_fits/model_comparison'); literature_power_enzymes"

N_WORKERS = 12;
N_STARTS = 4;
RNG_SEED = 2029;
NESTED_XCH = 1e4;
IRREVERSIBLE = 50; EQUILIBRIUM = 1e-3;               % -dG, kJ/mol
SCENARIOS = {'crown', 'strong'};
LITERATURE_FITS = {'tpia', 'aerobic_xylose'};
SINGLE_CARBON = {'glc_1', 'glc_2', 'glc_3', 'glc_4', 'glc_5', 'glc_6'};

addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'common'));
out = powertest.setup(N_WORKERS);
designs = powertest.designs(LITERATURE_FITS);
energies = powertest.energies();

cases = struct([]);
for d = designs
    base = d.nested(d.mechanistic, d.lumped_model, NESTED_XCH);
    enzymes = fieldnames(d.steps)';
    for s = SCENARIOS
        for split = [enzymes, {'all', 'none'}]
            energy = energies.(s{1});
            for e = enzymes
                if any(strcmp(split{1}, [{'all'}, e])), continue, end
                overall = IRREVERSIBLE;
                if strcmp(e{1}, 'FBA'), overall = sum(energy.FBA); end
                energy.(e{1}) = [overall, EQUILIBRIUM];
            end
            data = powertest.simulate_data(powertest.set_steps(base, d, energy), d.lumped);
            c = struct('design', d.index, 'study', d.study, 'fit', d.fit, 'scenario', s{1}, ...
                       'enzyme', split{1}, 'data', data, 'on', true(1, numel(data.ms)), ...
                       'matched', powertest.matched_start(d, energy));
            cases = [cases, c]; %#ok<AGROW>
            if strcmp(d.study, 'crown2015')
                c.fit = 'six_single_carbon_tracers';
                c.on = ismember(data.expt, SINGLE_CARBON);
                if sum(c.on) ~= numel(SINGLE_CARBON), error('tracers not found'); end
                cases = [cases, c]; %#ok<AGROW>
            end
        end
    end
end

ssr = powertest.fit_cases(designs, cases, N_STARTS, RNG_SEED, 'matched');
lambda = min(ssr, [], 2);
t = table({cases.study}', {cases.fit}', {cases.scenario}', {cases.enzyme}', lambda, ...
          sum(ssr <= lambda + 0.1, 2), 'VariableNames', ...
          {'study', 'fit', 'scenario', 'enzyme', 'lambda', 'n_within_0p1'});
writetable(t, fullfile(out, 'enzymes.csv'));
disp(t);
end
