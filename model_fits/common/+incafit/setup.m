function dirs = setup(n_workers, varargin)
% SETUP Put INCA 2.5, this package and the given folders on the path.
% incafit.setup(n, dir1, ...) does the same on a pool of n workers; n = 0 starts no pool.
common = fileparts(fileparts(mfilename('fullpath')));
inca = fullfile(getenv('HOME'), 'matlab_programs', 'inca2.5');
dirs = [{genpath(inca), common}, varargin];
addpath(dirs{:});
if n_workers == 0, return, end

pool = gcp('nocreate');
if ~isempty(pool) && pool.NumWorkers ~= n_workers, delete(pool); pool = []; end
if isempty(pool), pool = parpool('Processes', n_workers); end
wait(parfevalOnAll(pool, @addpath, 0, dirs{:}));
end
