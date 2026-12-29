function t = parameter_table(f)
% PARAMETER_TABLE Every INCA parameter with its local standard error.
p = f.par;
equation = p.eqn(:);
equation(~cellfun(@ischar, equation)) = {''};
t = table(p.id(:), p.type(:), equation, p.val(:), p.std(:), p.free(:), 'VariableNames', ...
          {'id', 'type', 'equation', 'value', 'std', 'free'});
end
