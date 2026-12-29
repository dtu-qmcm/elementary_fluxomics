function val = co2_supply(ids, val, fixation, co2_out)
% CO2_SUPPLY Balance CO2 after its fixation from CO2.int, and its release, rose by FIXATION.
% The reactions that supply CO2.int are scaled together, so its labelling stays the same, and the
% extra CO2 leaves through CO2_OUT.
if fixation == 0, return, end
supply = startsWith(ids, 'co2_') & endsWith(ids, '.f');
total = sum(val(supply));
if total <= 0 || total + fixation < 0, error('no supply of CO2.int to scale'); end
val(supply) = val(supply) * (total + fixation) / total;
out = strcmp(ids, [co2_out '.f']);
val(out) = val(out) + fixation;
end
