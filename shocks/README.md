# Shock Analysis Module

This module implements shock detection and classification for the Dissipative Urbanism thesis, distinguishing adiabatic (resilient) from non-adiabatic (transformational) responses in urban demographic systems.

## Mathematical Formalism

### Critical Slowing Down (CSD) Indicators

Before bifurcations, systems exhibit characteristic patterns:

1. **Rising Autocorrelation**: ρ_t = Corr(N_t, N_{t-1})
   - Increases as system "remembers" perturbations longer
   
2. **Variance Inflation**: σ²(N) growth
   - System spends more time near unstable equilibrium
   
3. **Recovery Rate Slowing**: λ from AR(1) process
   - N_t = (1-λ)N_{t-1} + ε
   - As λ → 0, recovery slows (critical slowing down)

### Quench Rate

```
Q = |dλ/dt| / τ_system
```

where:
- λ is control parameter (e.g., population growth rate)
- τ_system ≈ 2-3 years (demographic relaxation time)

**Interpretation:**
- Q << 1: Adiabatic regime (slow change, near equilibrium)
- Q ~ 1: Critical regime (transitional)
- Q >> 1: Non-adiabatic (rapid departure from equilibrium)

### Shock Classification

**Adiabatic (Resilient):**
- System tracks equilibrium manifold
- Geodesic deviation temporary
- Quick return to trend
- Low variance increase
- Autocorrelation stable
- Example: Post-9/11 NYC recovery

**Non-Adiabatic (Transformational):**
- System departs manifold
- Bifurcates to new attractor
- Permanent shift
- High variance
- Manifold tearing (discontinuous Fisher metric)
- Example: COVID-19 remote work transition

## Module Structure

```
shocks/
├── __init__.py                    # Package exports
├── README.md                      # This file
├── critical_slowing_down.py       # EWS computation
├── shock_classifier.py            # Classification logic
├── shock_analysis_911.py          # 9/11 analysis script
├── shock_analysis_covid.py        # COVID-19 analysis script
└── shock_comparison.py            # Comparative analysis
```

## Usage

### Computing Early Warning Signals

```python
from shocks import compute_ews_metrics

# Load MSA data
data = pd.read_csv('census_data/msa_aggregated_complete.csv')
msa_data = data[data['msa_code'] == '35620']  # NYC

# Compute EWS
ews = compute_ews_metrics(
    msa_data['population'].values,
    window=5,
    lag=1,
    detrend_method='linear'
)

print(ews[['autocorr', 'variance', 'recovery_rate']])
```

### Classifying Shock Response

```python
from shocks import classify_shock_response

# Classify 9/11 impact on NYC
classification = classify_shock_response(
    msa_data,
    shock_date=2001,
    recovery_window=5,
    msa_code='35620',
    msa_name='New York-Newark-Jersey City'
)

print(f"Shock Type: {classification.shock_type.value}")
print(f"Quench Rate: {classification.quench_rate}")
print(f"Bifurcation Detected: {classification.bifurcation_detected}")
```

### Running Full Analyses

```bash
# 9/11 analysis
python src/shocks/shock_analysis_911.py

# COVID-19 analysis
python src/shocks/shock_analysis_covid.py

# Comparison
python src/shocks/shock_comparison.py
```

## Output

All analyses save results to `output/shocks/`:

- `911_classification_results.csv`: 9/11 classifications
- `covid_classification_results.csv`: COVID-19 classifications
- `shock_comparison_table.csv`: Side-by-side comparison
- `shock_taxonomy.csv`: Urban taxonomy
- `*population_trajectories.png`: Visualization
- `*growth_rates.png`: Growth dynamics
- `*classification_summary.png`: Summary statistics

## Key Research Questions

1. **Can we distinguish adiabatic from non-adiabatic shocks?**
   - Using quench rate, bifurcation detection, and recovery time
   
2. **Does COVID-19 show bifurcation signatures while 9/11 shows resilience?**
   - Comparing classification distributions
   
3. **Which MSAs are most susceptible to transformational shocks?**
   - Identifying vulnerable MSAs through taxonomy analysis

## References

- Scheffer et al. (2009). "Early-warning signals for critical transitions." *Nature*
- Dakos et al. (2012). "Methods for detecting early warnings of critical transitions." *PLoS ONE*
- Weinhold (2024). "Dissipative Urbanism." Harvard Master's Thesis
