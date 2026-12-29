function designs = designs(fits)
% DESIGNS The published experiments of the power test: every literature fit that the mechanistic
% network did not improve, and Crown 2015. FITS keeps only literature fits of these names.
% Fields of each design:
%   index, study, fit
%   lumped, mechanistic   the INCA models with the study's data
%   nested                function (mechanistic model, lumped model, xch): the mechanistic model at
%                         the lumped fluxes, release steps at exchange flux xch
%   lumped_model          the lumped model at its best fit; lumped_val: its fluxes
%   steps                 enzyme -> reaction in two steps (fields FBA, ICDH, MaeB, MaeA)
%   back                  enzyme -> its reverse reaction, if the network writes it separately
%   co2_out               the reaction that removes CO2
%   dk                    extra parameters of the mechanistic network
%   mechanistic_val       fluxes of the mechanistic best fit (Crown only)
%   single_tracers        also test every experiment alone (Crown only)
root = incafit.project_dir();
model_root = fullfile(root, 'models', 'literature');
fit_root = fullfile(root, 'results', 'model_fits', 'literature_inca');
problems = read_text(fullfile(model_root, 'inca_problems.csv'));
problems = problems(~ismember(problems.study, {'park2016', 'toya2010'}), :);    % improved
if nargin > 0, problems = problems(ismember(problems.fit, fits), :); end
comparison = read_text(fullfile(fit_root, 'model_comparison.csv'));

designs = struct([]);
for k = 1:height(problems)
    p = problems(k, :);
    saved = load(fullfile(fit_root, p.study{1}, p.fit{1}, 'lumped', 'inca_fit.mat'), 'mfit');
    spec = jsondecode(fileread(fullfile(model_root, p.study{1}, [p.fit{1} '.json'])));
    d = struct('index', k, 'study', p.study{1}, 'fit', p.fit{1});
    d.lumped = feval(p.lumped{1});
    d.mechanistic = feval(p.mechanistic{1});
    d.nested = str2func(p.nested{1});
    d.lumped_model = saved.mfit;
    d.lumped_val = saved.mfit.rates.flx.val;
    [d.steps, d.back] = split_reactions(spec);
    d.co2_out = co2_release(spec);
    d.dk = comparison.dk(strcmp(comparison.study, p.study{1}) & strcmp(comparison.fit, p.fit{1}));
    d.mechanistic_val = [];
    d.single_tracers = false;
    designs = [designs, d]; %#ok<AGROW>
end
designs = [designs, crown(numel(designs) + 1)];
end


function d = crown(index)
fit_root = fullfile(incafit.project_dir(), 'results', 'model_fits', 'crown2015_inca');
lumped = load(fullfile(fit_root, 'lumped', 'inca_fit.mat'), 'mfit');
elementary = load(fullfile(fit_root, 'elementary', 'inca_fit.mat'), 'mfit');
d = struct('index', index, 'study', 'crown2015', 'fit', 'all_14');
d.lumped = crown2015_lumped();
d.mechanistic = crown2015_elementary();
d.nested = @incafit.crown_from_lumped;
d.lumped_model = lumped.mfit;
d.lumped_val = lumped.mfit.rates.flx.val;
d.steps = struct('FBA', 'v4', 'ICDH', 'v23', 'MaeB', 'v31', 'MaeA', 'v32');
d.back = struct();
d.co2_out = '';
d.dk = 6;
d.mechanistic_val = elementary.mfit.rates.flx.val;
d.single_tracers = true;
end


function [steps, back] = split_reactions(spec)
steps = struct(); back = struct();
for j = 1:numel(spec.decompositions)
    s = spec.decompositions(j); if iscell(s), s = s{1}; end
    enzyme = regexprep(s.bound, '_.*$', '');            % 'FBA_DHAP' -> 'FBA'
    steps.(enzyme) = s.reaction;
    if isfield(s, 'backward') && ~isempty(s.backward), back.(enzyme) = s.backward; end
end
end


function id = co2_release(spec)
network = spec.networks.mechanistic; if iscell(network), network = [network{:}]; end
hit = network(strcmp({network.equation}, 'CO2 (a) -> CO2.ext (a)'));
id = ''; if ~isempty(hit), id = hit(1).id; end
end


function t = read_text(file)
t = readtable(file, 'TextType', 'char', 'Delimiter', ',');
end
