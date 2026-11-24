# COMPLETE-MFA Multi-Tracer Fitting Analysis

## Question

**Can freeflux fit multiple tracer datasets simultaneously with a single flux vector?**

This document analyzes options for implementing COMPLETE-MFA (Complementary Parallel Labeling Experiments Technique) using freeflux or custom implementations.

---

## Background: COMPLETE-MFA

Crown et al. 2015 performed 13C-MFA with **14 parallel labeling experiments**, including:
- Aerobic glucose: 3 tracers ([U-13C]Glc, [1,2-13C]Glc, [1,6-13C]Glc)
- Aerobic xylose: 3 tracers
- Anaerobic glucose: 4 tracers
- Anaerobic xylose: 4 tracers

**Key principle**: One set of fluxes must explain MDV measurements from ALL tracers simultaneously.

**Advantages**:
- 30-50% reduction in flux confidence intervals
- Improved flux identifiability
- Cross-validation between experiments
- More constraints on the flux solution

---

## Freeflux API Analysis

### Single-Tracer Fitting (Standard)

Based on existing code in this repository (`fit_mechanistic_vs_aggregated.py`):

```python
from freeflux import Model

model = Model("model_name")
model.read_from_file("reactions.tsv")

with model.fitter("ss") as fitter:
    # Single labeling strategy
    fitter.set_labeling_strategy(
        "Glc_ext",
        labeling_pattern=["110000"],  # [1,2-13C]Glc
        percentage=[1.0],
        purity=[1.0],
    )

    # Add measured MDVs for multiple EMUs
    fitter.set_measured_MDV(emu_id="g6p_123456", mdv=..., sd=...)
    fitter.set_measured_MDV(emu_id="pyr_123", mdv=..., sd=...)
    # ... more EMUs

    # Add boundary fluxes
    fitter.set_measured_flux("glc_input", value=..., sd=...)

    # Fit
    fitter.prepare()
    results = fitter.solve()
```

**Key observation**: `set_labeling_strategy()` appears to be called **once** per fitter.

### Critical Questions

1. **Can multiple labeling strategies be set?**
   - Does calling `set_labeling_strategy()` twice *add* a second tracer or *overwrite* the first?
   - API inspection needed

2. **Can measurements from different tracers be added?**
   - If we call `set_measured_MDV()` with different EMUs, do they all use the same labeling?
   - Or can we somehow tag measurements with their tracer?

3. **What does freeflux documentation say?**
   - Need to check official documentation
   - Look for multi-tracer examples

---

## Hypotheses & Testing

### Hypothesis 1: Freeflux Supports Multi-Tracer Natively ✅

**If true**:
```python
with model.fitter("ss") as fitter:
    # Option A: Multiple labeling strategies
    fitter.set_labeling_strategy("Glc_ext", ["111111"], [1.0], [1.0])  # Tracer 1
    fitter.set_labeling_strategy("Glc_ext", ["110000"], [1.0], [1.0])  # Tracer 2
    fitter.set_labeling_strategy("Glc_ext", ["100001"], [1.0], [1.0])  # Tracer 3

    # Option B: Single call with multiple patterns
    fitter.set_labeling_strategy(
        "Glc_ext",
        labeling_pattern=["111111", "110000", "100001"],
        percentage=[1.0, 1.0, 1.0],
        purity=[1.0, 1.0, 1.0],
    )

    # Add measurements tagged by tracer
    fitter.set_measured_MDV("g6p_123456", mdv_tracer1, sd, tracer_id=0)
    fitter.set_measured_MDV("g6p_123456", mdv_tracer2, sd, tracer_id=1)
    fitter.set_measured_MDV("g6p_123456", mdv_tracer3, sd, tracer_id=2)

    results = fitter.solve()  # Single flux vector fits all tracers
```

**Test**: Run `test_freeflux_multitracer.py` to check API

**Expected**: If supported, documentation should mention it

### Hypothesis 2: Freeflux Does NOT Support Multi-Tracer ❌

**If true**: Most likely scenario based on code patterns

**Evidence**:
- All existing scripts use single labeling strategy
- No examples of multi-tracer fitting in this codebase
- `set_labeling_strategy()` likely overwrites

**Implications**: Need custom implementation

---

## Alternative Implementation Strategies

### Option 1: Sequential Fitting (Simple but Suboptimal)

Fit each tracer independently, then average or combine results:

```python
fitted_fluxes_per_tracer = {}

for tracer_name, labeling_pattern in tracers.items():
    with model.fitter("ss") as fitter:
        fitter.set_labeling_strategy("Glc_ext", [labeling_pattern], [1.0], [1.0])
        # Add measurements for this tracer only
        for emu_id, mdv in measurements[tracer_name].items():
            fitter.set_measured_MDV(emu_id, mdv, sd)

        result = fitter.solve()
        fitted_fluxes_per_tracer[tracer_name] = result.opt_net_fluxes

# Combine results (various strategies):
# 1. Average fluxes
# 2. Weighted average by precision
# 3. Take tracer with best fit
```

**Pros**:
- Simple to implement
- Uses freeflux fitter directly
- Each tracer provides independent estimate

**Cons**:
- **Does NOT implement true COMPLETE-MFA**
- No joint optimization
- Cannot exploit complementary information
- Confidence intervals not reduced
- May give inconsistent flux estimates

### Option 2: Custom Multi-Tracer Objective Function ⭐ **RECOMMENDED**

Implement COMPLETE-MFA manually using freeflux simulator:

```python
from freeflux import Model
from scipy.optimize import minimize
import numpy as np

# Load model
model = Model("ecoli_crown2015")
model.read_from_file("reactions.tsv")

# Define tracers and measurements
tracers = {
    '[U-13C]Glc': ('111111', mdv_measurements_U),
    '[1,2-13C]Glc': ('110000', mdv_measurements_12),
    '[1,6-13C]Glc': ('100001', mdv_measurements_16),
}

def objective_function(flux_vector):
    """Combined SSR across all tracers."""
    total_ssr = 0.0

    for tracer_name, (pattern, measurements) in tracers.items():
        # Run forward simulation for this tracer
        with model.simulator("ss") as sim:
            sim.set_target_EMUs(target_emus)
            sim.set_labeling_strategy("Gluc.ext", [pattern], [1.0], [1.0])

            # Set fluxes from current guess
            for flux_id, value in zip(flux_ids, flux_vector):
                sim.set_flux(flux_id, value)

            sim.prepare()
            result = sim.simulate()

            # Calculate SSR for this tracer
            for emu_id, exp_mdv in measurements.items():
                pred_mdv = result.simulated_MDV(emu_id)
                residual = pred_mdv - exp_mdv
                ssr = np.sum((residual / measurement_sd) ** 2)
                total_ssr += ssr

    return total_ssr

# Optimize fluxes to minimize combined SSR
initial_fluxes = np.array([...])  # Initial guess
bounds = [(0, 200) for _ in flux_ids]  # Flux bounds

result = minimize(
    objective_function,
    initial_fluxes,
    method='L-BFGS-B',
    bounds=bounds,
    options={'maxiter': 1000}
)

fitted_fluxes = dict(zip(flux_ids, result.x))
```

**Pros**:
- **True COMPLETE-MFA** implementation
- Single flux vector fits all tracers
- Exploits complementary information
- Reduced confidence intervals
- Full control over optimization

**Cons**:
- More code to write
- Need to handle:
  - Flux bounds
  - Measured boundary fluxes
  - Thermodynamic constraints (if near-equilibrium)
  - Initial guess strategies
  - Convergence criteria

**Implementation notes**:
- Use `scipy.optimize.minimize` with 'L-BFGS-B' or 'SLSQP'
- Or use gradient-free: 'Nelder-Mead', 'Powell'
- For confidence intervals: Hessian at optimum or bootstrap
- Can parallelize forward simulations if expensive

### Option 3: Bayesian Multi-Tracer Fitting (Advanced)

Use MCMC to sample flux posterior given all tracers:

```python
import blackjax
import jax
import jax.numpy as jnp

def log_likelihood(fluxes):
    """Log-likelihood combining all tracers."""
    total_ll = 0.0

    for tracer_name, (pattern, measurements) in tracers.items():
        # Forward simulation (JAX-compatible)
        predicted_mdvs = simulate_mdvs(fluxes, pattern)

        # Gaussian likelihood
        for emu_id, exp_mdv in measurements.items():
            pred_mdv = predicted_mdvs[emu_id]
            ll = jax.scipy.stats.norm.logpdf(
                exp_mdv, loc=pred_mdv, scale=measurement_sd
            ).sum()
            total_ll += ll

    return total_ll

def log_posterior(fluxes):
    """Log-posterior = log-prior + log-likelihood."""
    # Prior: lognormal or uniform
    log_prior = jnp.sum(jax.scipy.stats.lognorm.logpdf(fluxes, ...))
    return log_prior + log_likelihood(fluxes)

# MCMC sampling
nuts = blackjax.nuts(log_posterior, ...)
samples = run_mcmc(nuts, initial_fluxes, n_samples=1000)

# Posterior analysis
flux_means = samples.mean(axis=0)
flux_credible_intervals = np.percentile(samples, [2.5, 97.5], axis=0)
```

**Pros**:
- Full uncertainty quantification
- Principled handling of measurement error
- Can incorporate prior knowledge
- Natural confidence intervals from posterior

**Cons**:
- Most complex implementation
- Requires JAX-compatible forward simulation
- Computationally expensive (many simulations)
- May need to adapt `emu_jax.py` for E. coli network

---

## Comparison Table

| Approach | COMPLETE-MFA | Complexity | Confidence Intervals | Freeflux Usage |
|----------|--------------|------------|---------------------|----------------|
| **Freeflux Native** | ✅ Yes | Low | Automatic | Direct fitter |
| **Sequential Fits** | ❌ No | Low | Per-tracer only | Direct fitter |
| **Custom Objective** | ✅ Yes | Medium | Via Hessian/bootstrap | Simulator only |
| **Bayesian MCMC** | ✅ Yes | High | Via posterior | Custom EMU |

---

## Recommendations

### Immediate Next Steps

1. **Test freeflux API** (run `test_freeflux_multitracer.py`)
   - Check if multi-tracer fitting is natively supported
   - Inspect method signatures and documentation

2. **Check freeflux documentation**
   - Look for multi-tracer examples
   - Search for COMPLETE-MFA or parallel labeling mentions

3. **If freeflux does NOT support multi-tracer natively**:
   - Implement **Option 2: Custom Multi-Tracer Objective**
   - Use freeflux simulator in forward mode
   - Optimize with `scipy.optimize.minimize`

### Implementation Priority

**For Crown et al. 2015 validation:**

**Phase 1: Forward Simulation** (Already attempted)
- Run forward simulation for each tracer independently
- Compare predicted vs experimental MDVs
- Calculate χ² per tracer
- **This validates the flux values are reasonable**

**Phase 2: Custom COMPLETE-MFA** (If needed)
- Implement custom objective function
- Use Crown flux values as initial guess
- Fit to all 3 tracers simultaneously
- Compare fitted vs reported fluxes
- **This demonstrates true COMPLETE-MFA capability**

**Phase 3: Confidence Intervals** (Optional)
- Calculate Hessian at optimum
- Or use bootstrap resampling
- Compare with reported 95% CIs from paper

---

## Expected Outcomes

### If Freeflux Supports Multi-Tracer ✅

```python
# Simple multi-tracer fit
with model.fitter("ss") as fitter:
    # Add all tracers (hypothetical API)
    for tracer, pattern in tracers.items():
        fitter.add_tracer_experiment(
            substrate="Gluc.ext",
            pattern=pattern,
            measurements=mdv_data[tracer]
        )

    result = fitter.solve()
    print(f"Fitted fluxes: {result.opt_net_fluxes}")
    print(f"Combined χ² = {result.chi_squared}")
```

**Timeline**: 1-2 hours to implement and run

### If Custom Implementation Needed ⚙️

```python
# Custom COMPLETE-MFA
def complete_mfa_fit(model, tracers, measurements):
    def objective(fluxes):
        return sum_ssr_across_tracers(fluxes, tracers, measurements)

    result = minimize(objective, initial_fluxes, bounds=bounds)
    return result

fitted = complete_mfa_fit(model, tracers, crown_mdv_data)
```

**Timeline**: 4-8 hours to implement robustly

---

## Code Examples

### Example 1: Check if Freeflux Supports Multi-Tracer

```python
# Test multiple set_labeling_strategy calls
with model.fitter("ss") as fitter:
    fitter.set_labeling_strategy("Glc_ext", ["111111"], [1.0], [1.0])
    print(f"Strategy 1 set")

    fitter.set_labeling_strategy("Glc_ext", ["110000"], [1.0], [1.0])
    print(f"Strategy 2 set")

    # Check internal state
    if hasattr(fitter, '_labeling_patterns'):
        print(f"Stored patterns: {fitter._labeling_patterns}")
        # If len > 1: multi-tracer supported!
        # If len == 1: second call overwrote first
```

### Example 2: Custom COMPLETE-MFA Objective

```python
def complete_mfa_objective(flux_array, model, tracers, measurements, target_emus):
    """
    Calculate combined SSR across all tracers.

    Args:
        flux_array: 1D array of flux values to optimize
        model: freeflux Model instance
        tracers: dict of {tracer_name: labeling_pattern}
        measurements: dict of {tracer_name: {emu_id: mdv_array}}
        target_emus: dict of {emu_name: [atom_list]}

    Returns:
        float: Combined sum of squared residuals
    """
    # Convert flux array to dict
    flux_dict = dict(zip(model.rxnids, flux_array))

    total_ssr = 0.0
    measurement_sd = 0.004  # 0.4 mol%

    for tracer_name, pattern in tracers.items():
        # Forward simulation for this tracer
        with model.simulator("ss") as sim:
            sim.set_target_EMUs(target_emus)
            sim.set_labeling_strategy("Gluc.ext", [pattern], [1.0], [1.0])

            for flux_id, value in flux_dict.items():
                sim.set_flux(flux_id, value)

            sim.prepare(n_jobs=1)
            result = sim.simulate()

            # Calculate SSR for this tracer's measurements
            for emu_id, exp_mdv in measurements[tracer_name].items():
                pred_mdv = np.array(result.simulated_MDV(emu_id))
                residual = pred_mdv - exp_mdv
                ssr = np.sum((residual / measurement_sd) ** 2)
                total_ssr += ssr

    return total_ssr
```

### Example 3: Running the Fit

```python
from scipy.optimize import minimize

# Initial guess (from Crown published fluxes)
initial_fluxes = np.array([
    100.0,  # glc_uptake
    25.48,  # G6PDH
    # ... all 71 fluxes
])

# Bounds (all positive, reasonable ranges)
bounds = [(0, 200) for _ in range(len(initial_fluxes))]

# Optimize
result = minimize(
    complete_mfa_objective,
    initial_fluxes,
    args=(model, tracers, measurements, target_emus),
    method='L-BFGS-B',
    bounds=bounds,
    options={
        'maxiter': 1000,
        'ftol': 1e-6,
    }
)

# Extract results
fitted_fluxes = dict(zip(model.rxnids, result.x))
final_ssr = result.fun
n_measurements = sum(len(meas) for meas in measurements.values())
reduced_chi_squared = final_ssr / n_measurements

print(f"Optimization success: {result.success}")
print(f"Final SSR: {final_ssr:.2f}")
print(f"Reduced χ²: {reduced_chi_squared:.4f}")
print(f"Fitted glucose uptake: {fitted_fluxes['glc_input']:.2f}")
```

---

## Conclusion

**Most Likely Scenario**: Freeflux does **not** natively support simultaneous multi-tracer fitting. The typical workflow is:

1. **Single-tracer fits**: Use freeflux fitter for each tracer independently
2. **Multi-tracer analysis**: Custom implementation using freeflux simulator

**Recommended Approach for COMPLETE-MFA**:
- Implement custom objective function (Option 2)
- Use freeflux simulator for forward MDV prediction
- Optimize with scipy.optimize
- This is what Crown et al. likely did in their implementation

**Current Status**: Testing freeflux API to confirm multi-tracer capabilities.

---

**Next Steps**:
1. ✅ Created API test script (`test_freeflux_multitracer.py`)
2. 🔄 Running test to inspect freeflux capabilities
3. ⏳ Based on results, implement either native or custom approach
4. ⏳ Validate with Crown et al. 2015 data

