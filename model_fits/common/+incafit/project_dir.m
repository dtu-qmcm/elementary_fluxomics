function p = project_dir()
% PROJECT_DIR Root of the repository.
p = mfilename('fullpath');
for k = 1:4, p = fileparts(p); end       % model_fits/common/+incafit/project_dir
end
