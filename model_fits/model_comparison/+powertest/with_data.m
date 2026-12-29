function m = with_data(m, data)
% WITH_DATA The model with DATA (see simulate_data) as its measurements; the SDs stay.
for e = 1:numel(data.ms)
    for k = 1:numel(data.ms{e})
        v = m.expts(e).data_ms(k).idvs; v.val = data.ms{e}{k}; m.expts(e).data_ms(k).idvs = v;
    end
    if ~isempty(data.flx{e})
        f = m.expts(e).data_flx; f.val = data.flx{e}; m.expts(e).data_flx = f;
    end
end
end
