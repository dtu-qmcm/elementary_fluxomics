function literature_power_screen()
% LITERATURE_POWER_SCREEN Could the published experiments have shown the elementary steps?
%
% Noise-free part of the power test. For every literature fit in which the mechanistic network
% (aldolase, isocitrate dehydrogenase and malic enzymes in two steps) did not improve on the
% published (lumped) one, data are simulated from the mechanistic network and the lumped
% network is fitted to them. The SSR it cannot remove, lambda, is the signal of the mechanism in
% that design: the expected SSR drop of the real comparison is about lambda + the extra
% parameters. Transketolase and transaldolase are the same in both networks (the published
% ones already have their half reactions).
%
% Truth: the net fluxes, G-values and other exchange fluxes of the study's own lumped fit; the
% elementary steps get the exchange flux of a fixed energy, v_b = net / (exp(-dG/RT) - 1), from
% SCENARIOS, not from the study's mechanistic fit. Tracers, fragments, SDs and flux
% measurements are the study's. "crown" has the step energies of the Crown 2015 INCA fit.
%
% Controls: Crown 2015 with all 14 tracers (must be able to show the mechanism, as the real
% data do) and with each tracer alone (real SSR drops of 0-2.2). "crown_fit" takes every flux of
% Crown's mechanistic fit as the truth. "nested" puts the release steps at equilibrium, where
% both networks are the same: lambda must be 0.
%
% Outputs, in results/other_scripts/literature_power/:
%   screen.csv         per design and scenario: lambda, SSR of the mechanistic network at the
%                      truth (must be 0), number of starts within 0.1 of the best, net fluxes
%   screen_starts.csv  every start
%   screen_fits.mat    truth fluxes and best lumped fluxes, for literature_power_noise.m
% Power from lambda and from noisy data: literature_power.py.
%
% Run from the repository root: matlab -batch "addpath('other_scripts'); literature_power_screen"

N_WORKERS = 12;
N_STARTS = 8;                    % 1: the study's lumped fit; 2: the same with the truth's overall
                                 % energies (matched_start); the others perturb 1 or 2 in turn
RNG_SEED = 2027;
IRR = 50;                        % kJ/mol, irreversible
NESTED = 1e4;                    % release-step exchange flux at equilibrium
% -dG (kJ/mol) of [step 1, step 2] per enzyme
SCENARIOS = struct( ...
    'crown',  struct('FBA', [1.0 3.0], 'ICDH', [IRR 0.84], 'MaeB', [IRR 3.5], 'MaeA', [0.81 IRR]), ...
    'weak',   struct('FBA', [3.0 9.0], 'ICDH', [IRR 2.5], 'MaeB', [IRR 10.5], 'MaeA', [2.4 IRR]), ...
    'strong', struct('FBA', [0.5 0.5], 'ICDH', [0.5 0.5], 'MaeB', [0.5 0.5], 'MaeA', [0.5 0.5]));

p = power_common('paths');
out = fullfile(p.project, 'results', 'other_scripts', 'literature_power');
if ~exist(out, 'dir'), mkdir(out); end
pool = gcp('nocreate');
if isempty(pool), pool = parpool('Processes', N_WORKERS); end
wait(parfevalOnAll(pool, @addpath, 0, genpath(p.inca), p.dirs{:}, p.script_dir));

designs = power_common('all_designs', p);
nd = numel(designs);
cases = cell(1, nd);
parfor d = 1:nd                  % truths and their data
    cases{d} = make_cases(designs(d), SCENARIOS, NESTED);
end
cases = [cases{:}];
nc = numel(cases);
fprintf('%d designs, %d cases\n', nd, nc);

[ci, si] = ndgrid(1:nc, 1:N_STARTS);
cost = arrayfun(@(c) sum(c.on), cases(ci(:)));
[~, order] = sort(cost(:), 'descend');    % the long fits first
ci = ci(order); si = si(order);
n = numel(ci);
[ssr, secs] = deal(nan(n, 1)); vals = cell(n, 1);
D = parallel.pool.Constant(designs); K = parallel.pool.Constant(cases);
t0 = tic;
parfor i = 1:n
    t1 = tic;
    c = K.Value(ci(i)); d = D.Value(c.design);
    m = power_common('subset', power_common('with_data', d.lumped, c.data), c.on);
    m.rates.flx.val = d.lumped_val;
    if mod(si(i), 2) == 0, m.rates.flx.val = c.matched; end
    if si(i) > 2, m = power_common('perturb', m, RNG_SEED + 1000 * ci(i) + si(i)); end
    [ssr(i), vals{i}] = power_common('fit', m);
    secs(i) = toc(t1);
end
fprintf('%d fits in %.0f s\n', n, toc(t0));

T = table();
for c = 1:nc
    k = find(ci == c);
    [lambda, j] = min(ssr(k));
    cases(c).best_val = vals{k(j)};
    x = cases(c);
    T = [T; table({x.study}, {x.fit}, {x.scenario}, sum(x.on), x.dk, lambda, x.ssr_truth, ...
         sum(ssr(k) <= lambda + 0.1), x.net(1), x.net(2), x.net(3), x.net(4), 'VariableNames', ...
         {'study', 'fit', 'scenario', 'n_experiments', 'dk', 'lambda', 'SSR_at_truth', ...
          'n_within_0p1', 'net_FBA', 'net_ICDH', 'net_MaeB', 'net_MaeA'})]; %#ok<AGROW>
end
writetable(T, fullfile(out, 'screen.csv'));
S = table({cases(ci).study}', {cases(ci).fit}', {cases(ci).scenario}', si, ssr, secs, ...
          'VariableNames', {'study', 'fit', 'scenario', 'start', 'SSR', 'seconds'});
writetable(S, fullfile(out, 'screen_starts.csv'));
save(fullfile(out, 'screen_fits.mat'), 'cases');
disp(T);
end


function cases = make_cases(d, scenarios, nested)
names = [{'nested'}, fieldnames(scenarios)'];
if ~isempty(d.fit_val), names{end + 1} = 'crown_fit'; end
cases = struct([]);
for s = 1:numel(names)
    base = d.nested(d.mechanistic, d.lumped_model, nested);
    net = nan(1, 4); matched = d.lumped_val;
    if strcmp(names{s}, 'crown_fit')
        base.rates.flx.val = d.fit_val;
    elseif ~strcmp(names{s}, 'nested')
        [base, net] = power_common('set_steps', base, d, scenarios.(names{s}));
        matched = power_common('matched_start', d, scenarios.(names{s}));
    end
    data = power_common('truth_data', base, d.lumped);
    masks = {true(1, numel(data.ms))}; fits = {d.fit};
    if d.singles && any(strcmp(names{s}, {'crown', 'crown_fit'}))
        for k = 1:numel(data.ms)
            masks{end + 1} = (1:numel(data.ms)) == k; %#ok<AGROW>
            fits{end + 1} = ['only_' data.expt{k}]; %#ok<AGROW>
        end
    end
    check = power_common('ssr_at', power_common('with_data', d.mechanistic, data), base.rates.flx.val);
    for k = 1:numel(masks)
        c = struct('design', d.index, 'study', d.study, 'fit', fits{k}, 'scenario', names{s}, ...
                   'on', masks{k}, 'dk', d.dk, 'data', data, 'truth', base.rates.flx.val, ...
                   'matched', matched, 'ssr_truth', check, 'net', net, 'best_val', []);
        if isempty(cases), cases = c; else, cases(end + 1) = c; end %#ok<AGROW>
    end
end
end
