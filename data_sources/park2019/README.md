# Park et al. 2019 data

Park JO, Tanner LB, Wei MH, et al. *Near-equilibrium glycolysis supports metabolic homeostasis
and energy yield.* Nat Chem Biol 15:1001–1008 (2019). doi:10.1038/s41589-019-0364-9,
PMC10184052.

The paper measures glycolytic ΔG from two parallel tracer experiments per condition,
[1,2-¹³C₂]glucose and [5-²H₁]glucose (LC-MS MIDs, corrected for natural abundance and tracer
impurity), fitted with an MFA model whose network carries carbon and hydrogen atom maps.
There are 11 conditions:

| id | condition | GibbsIT folder |
|---|---|---|
| `ecoli_nh4` | E. coli NCM3722, N-replete (NH₄Cl) | `ecoli_nupshift` |
| `ecoli_arg` | E. coli, N-limited (arginine) | `ecoli_nupshift` |
| `ecoli_nup` | E. coli, 5 min after NH₄Cl upshift | `ecoli_nupshift` |
| `ecoli_plim` | E. coli RL3000, P-limited | `ecoli_pupshift` |
| `ecoli_pup` | E. coli, 5 min after phosphate upshift | `ecoli_pupshift` |
| `ecoli_anaer` | E. coli, anaerobic (`olim`) | `ecoli_oupshift` |
| `ecoli_oup` | E. coli, 5 min after O₂ upshift | `ecoli_oupshift` |
| `ibmk_dmso` | iBMK cells, DMSO | `oligomycin` |
| `ibmk_olig` | iBMK cells, 30 min oligomycin | `oligomycin` |
| `cacet` | *C. acetobutylicum* | `clostridia` |
| `ccell` | *C. cellulolyticum* | `clostridia` |

## Scripts (run in this order)

```bash
uv run python data_sources/park2019/download_park2019.py   # raw/ and SOURCES.md
uv run python data_sources/park2019/parse_park2019.py      # models/park2019/measurements, published, conditions.toml
uv run python data_sources/park2019/build_park_models.py  # models/park2019/<network>/reactions_*.tsv
```

`parse_park2019.py` needs `pdftotext` (poppler) for the SI tables. Each script raises an
error if one of its checks fails.

## Raw files (`raw/`, see `SOURCES.md` for URLs, commit and SHA-256)

- `raw/GibbsIT/`: the authors' repository (github.com/jopark/GibbsIT, commit `66d3c56`).
  It is not committed (see `.gitignore`); `download_park2019.py` fetches it.
  - `*.xlsx`, one per condition:
    - sheets `1_2_13C` and `5D`: replicate MIDs, zero-padded to C+H+1 entries;
    - sheets `net` and `xch`: flux bounds;
    - sheet `fmea`: measured fluxes as (reaction, mean, **variance**).
  - `*.xml`: FluxML networks with carbon and hydrogen maps.
  - `*_script.m`: the fits.
  - `*.mat`, per condition: the processed inputs (`mea`, `var`, `fmea`, `ineq`, `model.S`).
  - `nupshift`/`pupshift`/`oupshift`/`oligomycin`/`clostridia.mat`: published confidence intervals.
    - `lub1`/`lub2`: lumped ΔG.
    - `lb`/`ub`: per-reaction net/xch/forward/backward/ratio/ΔG.
    - 10 levels each (10–90% and 99%); slot 1 is the condition before the perturbation, slot 2 after.
- `raw/nature_si/41589_2019_364_MOESM1_ESM.pdf`: Supplementary Information.
  - Tables 1–12: measured mean ± s.e. and best-fit simulated MIDs; ΔG ± s.e., with s.e. = 95% CI / 4.
  - Table 13: atom maps.
- `raw/nature_si/41589_2019_364_MOESM2_ESM.pdf`: the Reporting Summary.

Metabolite concentrations appear only in figures (Fig. 4a, 6a, Supplementary Figs 4, 8, 10)
and are not collected. Glucose uptake rates quoted in the text are in
`models/park2019/conditions.toml`. The fits are normalised to uptake = 1, as in the paper.

## Checks and what they found

`parse_park2019.py` reproduces the MATLAB processing (`xlsreadplus.m` plus the variance block
of `*_script.m`). The means, the paper's variances and the measured fluxes equal every
condition's `.mat` to 1e-12. Every SI measured value and s.e. matches to rounding, apart from the
explained cases below. `build_park_models.py` checks that the freeflux stoichiometric matrix
equals the paper's `model.S` for all three networks.

Quirks of the published files, recorded but not fixed:

1. **Variances.** The paper replaced zero variances by 0.01² and clipped every variance to
   [max(p25, 0.004²), min(p75, 0.035²)] ("account for low variance to avoid overfitting").
   **`sd` = these SDs** since 2026-12-28, and the INCA fits use them. The saved freeflux fits
   (`results/paper_scripts/park2019_fit/`) and `results/other_scripts/park2019_inca_sd_floor/` (commit `f74124e`)
   used max(replicate SD, 0.004).
   - Without a minimum, near-zero isotopologues with replicate SDs down to ~1e-8 dominated every fit.
   - Examples: Clostridia DHAP M+3, and the E. coli P/O-shift FBP M+6, which [1,2-¹³C₂]glucose cannot produce.
   - That run is kept in `results/paper_scripts/park2019_fit_no_sd_floor/`.
2. **`oup_script.m` loads `ec_nup`** (the N-upshift `.mat`) instead of `ec_oup`. The bug is
   in the uploaded script only. The SI's simulated O₂-upshift MIDs fit the O₂-upshift data
   (SSR 18.7 with the paper's SDs, 30 isotopologues), not the N-upshift data (SSR 460).
3. **iBMK `.mat` bounds are stale.** `ccm_dmso.mat`/`ccm_olig.mat` hold glycogen ≤ 0.1 and
   PYR_IN/R5P_IN ≤ 0.05; the xlsx has 0.01 and 0.001. The scripts reread the xlsx, so the xlsx is used.
4. **`ccell.mat` has more data than `ccell_mea.xlsx`:** r5p and xu5p (²H), and 3PG and xu5p
   (¹³C). SI Table 11 shows the 3PG measurement. These are taken from the `.mat` raw
   replicates (`source = mat` in `mid.csv`) and are fitted. The script itself rereads the
   xlsx, so the published fit may not have used them.
5. **Copied flux measurements.** The `fmea` drains of the P- and O-upshift conditions are copies of N-upshift's.
   Those of both Clostridia are copies of E. coli NH₄'s.
6. **Glycogen labelling.** `GLYCOGEN_IN1` (glycogen from labelled glucose) is ¹³C-labelled but ²H-unlabelled in the inputs.
7. **iBMK G6P is 6PG.** In SI Tables 7–8, iBMK "G6P" is the 6PG measurement (footnote); it is matched to `pg6`.
8. **PEP ²H.** The SI lists 100% M+0, but it is not a model input.
9. **Clostridia DHAP ²H.** Every replicate is exactly 1.000/0.000, and the SI prints s.e. 0, not the floored value.
9a. **iBMK drains measured outside their bounds.** PEP_EX and E4P_EX are measured at
    0.001 ± 0.001 but bounded to ≤ 1e-5 in both iBMK conditions. No fit can remove the
    resulting ~1.96 of SSR (0.98 each). The paper's inputs are the same, so this is kept.
10. **The `.mat` CI files don't always match the final SI ΔG.** For example, oligomycin's FBA+TPI
    and C. cellulolyticum's intervals are not centred on the SI values. They are kept in
    `published/dG_ci_mat.csv` for reference; the SI tables (`published/dG_si.csv`) are the
    published values.
