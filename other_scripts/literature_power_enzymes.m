function literature_power_enzymes()
% LITERATURE_POWER_ENZYMES Which enzyme gives the signal of literature_power_screen.m?
%
% Noise-free signal lambda with the elementary steps of one enzyme at a time; the others behave
% as single reactions with the same overall energy (step 2 at equilibrium). Designs: Crown 2015
% with all 14 tracers, Crown's six single-carbon tracers (the design of Leighty 2013, with
% Crown's fluxes), and the two literature designs with a signal.
%
% Output: results/other_scripts/literature_power/enzymes.csv
% Run from the repository root: matlab -batch "addpath('other_scripts'); literature_power_enzymes"

N_WORKERS = 12;
N_STARTS = 4;                    % 1: matched to the truth, 2: the lumped fit, others perturbed
RNG_SEED = 2029;
IRR = 50; EQ = 1e-3;             % kJ/mol
SCENARIOS = struct( ...
    'crown',  struct('FBA', [1.0 3.0], 'ICDH', [IRR 0.84], 'MaeB', [IRR 3.5], 'MaeA', [0.81 IRR]), ...
    'strong', struct('FBA', [0.5 0.5], 'ICDH', [0.5 0.5], 'MaeB', [0.5 0.5], 'MaeA', [0.5 0.5]));
SINGLE = {'glc_1', 'glc_2', 'glc_3', 'glc_4', 'glc_5', 'glc_6'};

p = power_common('paths');
out = fullfile(p.project, 'results', 'other_scripts', 'literature_power');
p.problems = p.problems(ismember(p.problems.fit, {'tpia', 'aerobic_xylose'}), :);
designs = power_common('all_designs', p);
pool = gcp('nocreate');
if isempty(pool), pool = parpool('Processes', N_WORKERS); end
wait(parfevalOnAll(pool, @addpath, 0, genpath(p.inca), p.dirs{:}, p.script_dir));

cases = struct([]);
for i = 1:numel(designs)
    d = designs(i);
    base = d.nested(d.mechanistic, d.lumped_model, 1e4);
    names = fieldnames(d.steps)';
    for s = fieldnames(SCENARIOS)'
        for e = [names, {'all', 'none'}]
            energy = SCENARIOS.(s{1});
            for o = names
                if ~strcmp(e{1}, 'all') && ~strcmp(e{1}, o{1})
                    total = sum(energy.(o{1}));
                    % malic enzyme and Gonzalez-type ICDH: irreversible as in the lumped network
                    if startsWith(o{1}, 'Mae') || strcmp(o{1}, 'ICDH'), total = IRR; end
                    energy.(o{1}) = [total, EQ];
                end
            end
            truth = power_common('set_steps', base, d, energy);
            data = power_common('truth_data', truth, d.lumped);
            on = {true(1, numel(data.ms))}; label = {d.fit};
            if strcmp(d.study, 'crown2015')
                on{2} = ismember(data.expt, SINGLE); label{2} = 'six_single_carbon_tracers';
                if sum(on{2}) ~= numel(SINGLE), error('tracers not found'); end
            end
            for k = 1:numel(on)
                c = struct('design', i, 'study', d.study, 'fit', label{k}, 'scenario', s{1}, ...
                           'enzyme', e{1}, 'data', data, 'on', on{k}, ...
                           'matched', power_common('matched_start', d, energy));
                if isempty(cases), cases = c; else, cases(end + 1) = c; end %#ok<AGROW>
            end
        end
    end
end
[ci, si] = ndgrid(1:numel(cases), 1:N_STARTS);
n = numel(ci); ci = ci(:); si = si(:); ssr = nan(n, 1);
D = parallel.pool.Constant(designs); K = parallel.pool.Constant(cases);
parfor i = 1:n
    c = K.Value(ci(i)); d = D.Value(c.design);
    m = power_common('subset', power_common('with_data', d.lumped, c.data), c.on);
    m.rates.flx.val = c.matched;
    if mod(si(i), 2) == 0, m.rates.flx.val = d.lumped_val; end
    if si(i) > 2, m = power_common('perturb', m, RNG_SEED + 1000 * ci(i) + si(i)); end
    ssr(i) = power_common('fit', m);
end
S = accumarray([ci, si], ssr);
T = table({cases.study}', {cases.fit}', {cases.scenario}', {cases.enzyme}', min(S, [], 2), ...
          sum(S <= min(S, [], 2) + 0.1, 2), 'VariableNames', ...
          {'study', 'fit', 'scenario', 'enzyme', 'lambda', 'n_within_0p1'});
writetable(T, fullfile(out, 'enzymes.csv'));
disp(T);
end
