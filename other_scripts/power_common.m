function varargout = power_common(what, varargin)
% POWER_COMMON Shared functions of the INCA power test (literature_power_screen.m,
% literature_power_noise.m): [out] = power_common('<function>', args...).
[varargout{1:nargout}] = feval(what, varargin{:});
end


function p = paths()
p.script_dir = fileparts(mfilename('fullpath'));
p.project = fileparts(p.script_dir);
p.inca = fullfile(getenv('HOME'), 'matlab_programs', 'inca2.5');
p.models = fullfile(p.project, 'models', 'literature');
p.problems = readtable(fullfile(p.models, 'inca_problems.csv'), 'TextType', 'char', 'Delimiter', ',');
p.problems = p.problems(~ismember(p.problems.study, {'park2016', 'toya2010'}), :);  % the mechanism improves these
studies = unique(p.problems.study);
p.dirs = [cellfun(@(s) fullfile(p.models, s, 'inca'), studies', 'UniformOutput', false), ...
          {fullfile(p.project, 'models', 'ecoli_crown2015', 'inca')}];
addpath(genpath(p.inca), p.dirs{:}, p.script_dir);
end


function designs = all_designs(p)
% One struct per literature fit without improvement, and Crown 2015.
fits = fullfile(p.project, 'results', 'other_scripts', 'literature_inca');
comparison = readtable(fullfile(fits, 'model_comparison.csv'), 'TextType', 'char', 'Delimiter', ',');
designs = struct([]);
for k = 1:height(p.problems)
    r = p.problems(k, :);
    s = load(fullfile(fits, r.study{1}, r.fit{1}, 'lumped', 'inca_fit.mat'), 'mfit');
    q = jsondecode(fileread(fullfile(p.models, r.study{1}, [r.fit{1} '.json'])));
    steps = struct(); back = struct();
    for j = 1:numel(q.decompositions)
        e = q.decompositions(j); if iscell(e), e = e{1}; end
        name = regexprep(e.bound, '_.*$', '');
        steps.(name) = e.reaction;
        if isfield(e, 'backward') && ~isempty(e.backward), back.(name) = e.backward; end
    end
    net = q.networks.mechanistic; if iscell(net), net = [net{:}]; end
    out = net(strcmp({net.equation}, 'CO2 (a) -> CO2.ext (a)'));
    co2_out = ''; if ~isempty(out), co2_out = out(1).id; end
    d = struct('index', k, 'study', r.study{1}, 'fit', r.fit{1}, 'lumped', feval(r.lumped{1}), ...
               'mechanistic', feval(r.mechanistic{1}), 'nested', str2func(r.nested{1}), ...
               'lumped_model', s.mfit, 'lumped_val', s.mfit.rates.flx.val, 'steps', steps, 'back', back, 'co2_out', co2_out, ...
               'fit_val', [], 'singles', false, 'dk', ...
               comparison.dk(strcmp(comparison.study, r.study{1}) & strcmp(comparison.fit, r.fit{1})));
    if isempty(designs), designs = d; else, designs(end + 1) = d; end %#ok<AGROW>
end
root = fullfile(p.project, 'results', 'other_scripts', 'crown2015_inca');
s = load(fullfile(root, 'lumped', 'inca_fit.mat'), 'mfit');
e = load(fullfile(root, 'elementary', 'inca_fit.mat'), 'mfit');
designs(end + 1) = struct('index', numel(designs) + 1, 'study', 'crown2015', 'fit', 'all_14', ...
    'lumped', crown2015_lumped(), 'mechanistic', crown2015_elementary(), 'nested', @crown_nested, ...
    'lumped_model', s.mfit, 'lumped_val', s.mfit.rates.flx.val, ...
    'steps', struct('FBA', 'v4', 'ICDH', 'v23', 'MaeB', 'v31', 'MaeA', 'v32'), 'back', struct(), 'co2_out', '', ...
    'fit_val', e.mfit.rates.flx.val, 'singles', true, 'dk', 6);
end


function m = crown_nested(m, lumped, xch)
% Crown's mechanistic model at the lumped fluxes, release steps at exchange flux XCH.
src = containers.Map(lumped.rates.flx.id, num2cell(lumped.rates.flx.val));
get = @(k) value(src, k);
ids = m.rates.flx.id; val = m.rates.flx.val;
for k = 1:numel(ids)
    t = regexp(ids{k}, '^(v4|v23|v31|v32)_([12])\.([fb])$', 'tokens', 'once');
    if isempty(t)
        if ~isKey(src, ids{k}), error('no lumped value for %s', ids{k}); end
        val(k) = src(ids{k});
    elseif t{2} == '1'
        val(k) = get([t{1} '.' t{3}]);
    else
        net = get([t{1} '.f']) - get([t{1} '.b']);
        if t{3} == 'f', val(k) = xch + max(net, 0); else, val(k) = xch + max(-net, 0); end
    end
end
m.rates.flx.val = val;
end


function x = value(src, k)
if isKey(src, k), x = src(k); else, x = 0; end
end


function [m, nets] = set_steps(m, d, energy)
% Exchange fluxes of the elementary steps from their energies; the net fluxes stay.
RT = 8.314e-3 * 310.15;
steps = d.steps; fixation = 0;
ids = m.rates.flx.id; val = m.rates.flx.val;
at = @(id) find(strcmp(ids, id));
order = {'FBA', 'ICDH', 'MaeB', 'MaeA'};
nets = nan(1, 4);
for e = 1:4
    if ~isfield(steps, order{e}), continue, end
    r = steps.(order{e});
    f2 = at([r '_2.f']); b2 = at([r '_2.b']);
    net = val(f2) - val(b2);
    if net < 0, error('%s runs backwards', r); end
    nets(e) = net;
    b1 = at([r '_1.b']);
    own = isempty(b1);                             % reverse step written as its own reaction,
    if own, b1 = at([r '_1b.f']); end              % which takes its CO2 from CO2.int
    f1 = at([r '_1.f']);
    if numel(b1) ~= 1 || numel(f1) ~= 1, error('%s: steps not found', r); end
    x = net ./ expm1(energy.(order{e}) / RT);
    if own, fixation = fixation + x(1) - val(b1); end
    val(b1) = x(1); val(f1) = net + x(1);
    val(b2) = x(2); val(f2) = net + x(2);
end
m.rates.flx.val = co2_supply(ids, val, fixation, d.co2_out);
moved = max(abs(reshape(balanced(m), 1, []) - m.rates.flx.val));
if moved > 1e-2, error('%s/%s: the truth does not balance (%g)', d.study, d.fit, moved); end
end


function v = balanced(m) %#ok<INUSD>
evalc('v = mod2stoich(m);');
end


function val = co2_supply(ids, val, fixation, out)
% Balance the CO2 pools after CO2 fixation from CO2.int rose by FIXATION (as did the release of
% CO2): the supply of CO2.int is scaled, so its labelling stays, and the CO2 leaves by OUT.
if fixation == 0, return, end
in = startsWith(ids, 'co2_') & endsWith(ids, '.f');
total = sum(val(in));
if total <= 0 || total + fixation < 0, error('no supply of CO2.int to scale'); end
val(in) = val(in) * (total + fixation) / total;
k = strcmp(ids, [out '.f']);
val(k) = val(k) + fixation;
end


function val = matched_start(d, energy)
% Fluxes of the lumped network with the overall energy of the truth in every reaction it can
% run backwards: v_b = net / (exp((a1 + a2)/RT) - 1). The net fluxes are those of the truth.
RT = 8.314e-3 * 310.15;
ids = d.lumped.rates.flx.id; val = d.lumped_val; fixation = 0;
for name = fieldnames(d.steps)'
    e = name{1}; r = d.steps.(e);
    f = strcmp(ids, [r '.f']); b = strcmp(ids, [r '.b']);
    own = isfield(d.back, e);
    if own, b = strcmp(ids, [d.back.(e) '.f']); end
    if ~any(b), continue, end                       % irreversible in the lumped network
    net = val(f) - val(b);
    x = net / expm1(sum(energy.(e)) / RT);
    if own, fixation = fixation + x - val(b); end
    val(b) = x;
    val(f) = net + x;
end
val = co2_supply(ids, val, fixation, d.co2_out);
end


function data = truth_data(m, target)
% Noise-free data of the model at its fluxes, laid out as the measurements of TARGET.
evalc('s = simulate(m);');
ids = [s.id]; expts = [s.expt];
n = length(target.expts);
data = struct('ms', {cell(1, n)}, 'flx', {cell(1, n)}, 'expt', {cell(1, n)});
flux = containers.Map(m.rates.flx.id, num2cell(m.rates.flx.val));
for e = 1:n
    x = target.expts(e);
    data.expt{e} = x.id{1};
    names = [x.data_ms.id];
    for k = 1:numel(names)
        j = find(strcmp(ids, names{k}) & strcmp(expts, x.id{1}));
        if numel(j) ~= 1, error('%s %s: %d simulations', x.id{1}, names{k}, numel(j)); end
        old = x.data_ms(k).idvs.val;
        v = s(j).val(:); v = reshape(v(1:numel(old)), size(old));
        v(isnan(old)) = NaN;
        data.ms{e}{k} = v;
    end
    if ~isempty(x.data_flx)
        names = [x.data_flx.id];
        for k = 1:numel(names)
            data.flx{e}(k) = flux([names{k} '.f']) - value(flux, [names{k} '.b']);
        end
    end
end
end


function m = with_data(m, data)
% The model with DATA as its measurements (its SDs unchanged).
for e = 1:numel(data.ms)
    for k = 1:numel(data.ms{e})
        v = m.expts(e).data_ms(k).idvs; v.val = data.ms{e}{k}; m.expts(e).data_ms(k).idvs = v;
    end
    if ~isempty(data.flx{e})
        f = m.expts(e).data_flx; f.val = data.flx{e}; m.expts(e).data_flx = f;
    end
end
end


function m = subset(m, on)
% Only the experiments ON; the G-values of the others are fixed, and the flux measurements
% move to an experiment that is on.
id = m.rates.flx.id; fix = m.rates.flx.fix;
for k = 1:numel(on)
    m.expts(k).on = on(k);
    if ~on(k), fix(startsWith(id, sprintf('g%02d_', k))) = true; end
end
m.rates.flx.fix = fix;
first = find(on, 1);
if ~on(1)
    m.expts(first).data_flx = m.expts(1).data_flx;
end
end


function [ssr, val] = fit(m)
% One local INCA fit from the model's fluxes; SSR of the model simulated again at the fit.
ssr = Inf; val = m.rates.flx.val;
try
    m.options.fit_starts = 1; m.options.fit_reinit = false; m.options.hpc_on = false;
    evalc('f = estimate(m);');
    mf = fit2mod(m, f);
    val = mf.rates.flx.val;
    ssr = ssr_at(m, val);
catch err
    fprintf('fit failed: %s\n', err.message);
end
end


function total = ssr_at(m, val)
% SSR at the fluxes VAL, each MID with its least-squares scaling factor.
m.rates.flx.val = val;
evalc('s = simulate(m);');
ids = [s.id]; expts = [s.expt];
flux = containers.Map(m.rates.flx.id, num2cell(val));
total = 0;
for e = 1:length(m.expts)
    x = m.expts(e);
    if ~x.on, continue, end
    names = [x.data_ms.id];
    for k = 1:numel(names)
        j = find(strcmp(ids, names{k}) & strcmp(expts, x.id{1}));
        d = x.data_ms(k).idvs.val(:); sd = x.data_ms(k).idvs.std(:);
        v = s(j).val(:); v = v(1:numel(d));
        ok = ~isnan(d); d = d(ok); v = v(ok); sd = sd(ok) / sum(d); d = d / sum(d);
        h = sum(v .* d ./ sd .^ 2) / sum(v .^ 2 ./ sd .^ 2);
        total = total + sum(((h * v - d) ./ sd) .^ 2);
    end
    if ~isempty(x.data_flx)
        names = [x.data_flx.id];
        for k = 1:numel(names)
            net = flux([names{k} '.f']) - value(flux, [names{k} '.b']);
            total = total + ((net - x.data_flx.val(k)) / x.data_flx.std(k)) ^ 2;
        end
    end
end
if ~isfinite(total), total = Inf; end
end


function m = perturb(m, seed)
% Each free net flux scaled by U(0.5, 1.5) and each exchange flux by 10^U(-1, 1), projected
% back onto the steady state (as in literature_inca_fit.m).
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
