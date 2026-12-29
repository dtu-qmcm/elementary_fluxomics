function s = energies()
% ENERGIES The simulated mechanisms: -dG (kJ/mol) of [step 1, step 2] of each enzyme. 50 kJ/mol
% is irreversible.
IRR = 50;
s.crown = struct('FBA', [1.0 3.0], 'ICDH', [IRR 0.84], 'MaeB', [IRR 3.5], 'MaeA', [0.81 IRR]);
s.weak = struct('FBA', [3.0 9.0], 'ICDH', [IRR 2.5], 'MaeB', [IRR 10.5], 'MaeA', [2.4 IRR]);
s.strong = struct('FBA', [0.5 0.5], 'ICDH', [0.5 0.5], 'MaeB', [0.5 0.5], 'MaeA', [0.5 0.5]);
end
