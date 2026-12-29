function out = setup(n_workers)
% SETUP Start the workers with every model on their path; returns the results folder.
root = incafit.project_dir();
studies = dir(fullfile(root, 'models', 'literature', '*', 'inca'));
model_dirs = unique({studies.folder});
here = fileparts(fileparts(mfilename('fullpath')));
incafit.setup(n_workers, model_dirs{:}, fullfile(root, 'models', 'ecoli_crown2015', 'inca'), here);
out = fullfile(root, 'results', 'model_fits', 'literature_power');
if ~exist(out, 'dir'), mkdir(out); end
end
