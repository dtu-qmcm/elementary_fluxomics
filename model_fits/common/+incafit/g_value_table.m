function t = g_value_table(f)
% G_VALUE_TABLE The G-value (labelled fraction) of each experiment and metabolite.
is_net = strcmp(f.par.type(:), 'Net flux');
tok = regexp(f.par.id(:), '^g(\d\d)_(\w+)_lab', 'tokens', 'once');
rows = find(is_net & ~cellfun(@isempty, tok));
n = numel(rows);
experiment = zeros(n, 1); metabolite = cell(n, 1);
for k = 1:n
    experiment(k) = str2double(tok{rows(k)}{1});
    metabolite{k} = tok{rows(k)}{2};
end
g_value = reshape(f.par.val(rows), [], 1);
t = table(experiment, metabolite, g_value);
end
