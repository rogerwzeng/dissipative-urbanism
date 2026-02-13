# Dissipative Urbanism: Thermodynamic Analysis Module

Core thermodynamic calculations for analyzing US metropolitan areas as dissipative structures according to Prigogine's theory of non-equilibrium thermodynamics.

## Mathematical Framework

### 1. Entropy Production Density

For MSA *i* at time *t*:

```
σ_i(t) = (1/2) * Σ_{j≠i} J_ij(t) * X_ij(t)
```

where:
- `J_ij` = migration flow from *i* to *j* (people/year)
- `X_ij` = thermodynamic affinity = ln(p_i/p_j) - ln(p_i^eq/p_j^eq)
- `p_i` = N_i / ΣN_k (population share)
- `p_i^eq` = equilibrium population share (gravity model or long-term average)

### 2. Lyapunov Functional (Stability)

```
L(t) = (1/2) * Σ_i [(N_i(t) - N_i*) / N_i*]^2
```

where `N_i*` is the attractor (estimated via HP filter or trend decomposition).

**Stability Interpretation:**
- `dL/dt < 0`: Convergent (dissipative structure)
- `dL/dt > 0`: Divergent (pre-bifurcation)
- `dL/dt = 0`: On attractor (steady state)

### 3. Dynamic Order Ratio

```
η = σ_dynamic / S_static
```

**Regime Classification:**
- `η < 1`: Static/disordered
- `1 ≤ η < 10`: Weakly dissipative
- `10 ≤ η < 100`: Dissipative structure
- `η ≥ 100`: Highly organized

## Module Structure

### `entropy_production.py`

Core entropy production calculations.

**Functions:**
- `compute_entropy_production(flow_matrix, populations, equilibrium)` - Calculate σ_i(t)
- `compute_thermodynamic_affinity(p_i, p_j, p_eq_i, p_eq_j)` - Calculate X_ij
- `compute_total_entropy_production(msa_flows, msa_pops)` - System-wide analysis
- `equilibrium_gravity_model(distances, populations)` - Null model for equilibrium
- `decompose_entropy_production(flow_matrix, populations, equilibrium)` - Detailed breakdown

### `lyapunov_analysis.py`

Stability analysis via Lyapunov functionals.

**Functions:**
- `compute_lyapunov_functional(population_series, attractor_method)` - Calculate L(t)
- `estimate_attractor(population_series, method)` - Extract N_i* using HP filter or trend
- `compute_dL_dt(lyapunov_series, window)` - Numerical time derivative
- `detect_stability_regimes(dL_dt, threshold)` - Classify convergent/divergent periods
- `compute_stability_metrics(population_series, years)` - Comprehensive stability analysis

### `dissipative_structure_test.py`

Tests for dissipative structure classification.

**Functions:**
- `test_dissipative_structure_criteria(entropy_production, dL_dt)` - Check Prigogine criteria
- `classify_urban_regime(sigma_dynamic, S_static)` - Compute η and classify regime
- `analyze_msa_dissipative_structure(...)` - Complete single-MSA analysis
- `compare_msas_dissipative_character(msa_results)` - Compare multiple MSAs

## Quick Start

```python
from thermodynamics import (
    compute_entropy_production,
    compute_lyapunov_functional,
    test_dissipative_structure_criteria,
)

# Example: Single year entropy production
flows = np.array([[0, 500, 300], [450, 0, 250], [280, 220, 0]])
pops = np.array([1000000, 800000, 600000])

sigma = compute_entropy_production(flows, pops)
print(f"Entropy production: {sigma:.2f}")

# Example: Lyapunov analysis
population_series = np.array([...])  # (n_years, n_regions)
L = compute_lyapunov_functional(population_series, attractor_method='hp_filter')

# Example: Full dissipative structure test
criteria = test_dissipative_structure_criteria(
    entropy_production=sigma_values,
    dL_dt=dL_values,
    sigma_dynamic=sigma_dynamic,
    S_static=S_static
)
print(f"Is dissipative structure: {criteria.is_dissipative_structure}")
```

## Input Data Requirements

### Population Data
- Format: `np.ndarray` shape `(n_years,)` for single MSA or `(n_years, n_msas)` for multiple
- Units: Number of people
- Frequency: Annual recommended (2000-2023 for thesis)

### Flow Data
- Format: `np.ndarray` shape `(n_msas, n_msas)` per year
- `flow[i, j]` = migration flow from MSA i to MSA j (people/year)
- Can be gross flows (asymmetric) or net flows (antisymmetric)

### Distance Data (for gravity model)
- Format: `np.ndarray` shape `(n_msas, n_msas)`
- Units: km (or consistent units)
- Diagonal should be `np.inf` or very large values

## Output Formats

### Entropy Production Output
```python
{
    'sigma_per_region': np.ndarray,      # σ_i for each region
    'sigma_total': float,                # Total σ
    'affinities': np.ndarray,            # X_ij matrix
    'entropy_contributions': np.ndarray, # J_ij * X_ij
    'population_shares': np.ndarray,
    'equilibrium_shares': np.ndarray,
}
```

### Stability Regimes Output
```python
pd.DataFrame({
    'start_idx': int,      # Start year index
    'end_idx': int,        # End year index
    'duration': int,       # Years in regime
    'regime': str,         # 'convergent' or 'divergent'
    'mean_dL': float,      # Average dL/dt
    'total_change': float, # Total L change
})
```

### Dissipative Structure Criteria
```python
DissipativeStructureCriteria(
    is_dissipative_structure: bool,  # Overall classification
    entropy_production_positive: bool,
    lyapunov_convergent: bool,
    dynamic_order_ratio: float,      # η value
    confidence_score: float,         # 0-1 confidence
    details: dict,                   # Full breakdown
)
```

## Dependencies

- `numpy`: Core numerical operations
- `pandas`: Data manipulation and output
- `scipy`: Signal processing (optional, for smoothing)
- `statsmodels`: HP filter (optional, fallback provided)

## References

1. Prigogine, I. (1967). *Introduction to Thermodynamics of Irreversible Processes*
2. Glansdorff, P. & Prigogine, I. (1971). *Thermodynamic Theory of Structure, Stability and Fluctuations*
3. Nicolis, G. & Prigogine, I. (1977). *Self-Organization in Nonequilibrium Systems*
4. Kondepudi, D. & Prigogine, I. (1998). *Modern Thermodynamics*

## Notes

- All entropy production calculations include the 1/2 factor to avoid double-counting
- The `epsilon` parameter (default 1e-10) prevents numerical issues with log(0)
- Attractor estimation methods: 'hp_filter' (smooth), 'trend' (polynomial), 'moving_average' (robust)
- For the HP filter, recommended lambda values: 100 (annual data), 1600 (quarterly), 14400 (monthly)
