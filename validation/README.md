# Validation Framework for Dissipative Urbanism

This directory contains the comprehensive validation framework for the Harvard Master's thesis on "Dissipative Urbanism." The framework implements null models, sensitivity analysis, and spatial validation to ensure thermodynamic findings are statistically robust.

## Overview

The validation framework addresses four key research questions:

1. **Is entropy production significantly higher than null (equilibrium) expectations?**
2. **Do geodesic models outperform gravity models?**
3. **Are classifications robust to Census undercount uncertainty?**
4. **Are spatial patterns due to real dynamics or just geographic clustering?**

## Module Structure

### 1. `null_models.py` - Null Model Comparisons

Implements two key null models for validating thermodynamic findings:

#### Null Model 1: Equilibrium (Randomized Flows)
- **Function**: `randomize_flows_preserving_marginals(flow_matrix, n_permutations=1000)`
- **Method**: Iterative Proportional Fitting (IPF) or edge swap randomization
- **Test**: σ_obs > σ_null (entropy production higher than random)
- **Significance**: p-value < 0.05 for dissipative structure classification

#### Null Model 2: Substantialist (Static Gravity Model)
- **Function**: `gravity_model_predictions(distances, masses, params)`
- **Function**: `fit_gravity_model(observed_flows, distances, masses)`
- **Formula**: J_ij = k * (M_i^α * M_j^β) / d_ij^γ
- **Test**: Geodesic distances explain variance beyond geographic distance
- **Comparison**: R² between processual vs substantialist models

#### Key Functions
```python
from null_models import (
    randomize_flows_preserving_marginals,
    gravity_model_predictions,
    fit_gravity_model,
    compare_to_null_models,
    iterative_proportional_fitting,
    configuration_model,
    edge_swap_randomization
)
```

### 2. `sensitivity_analysis.py` - Observational Uncertainty

Tests robustness of findings under various perturbations:

#### Census Undercount Scenarios
- **Function**: `perturb_undercount(data, undercount_rates=[0.02, 0.03, 0.05])`
- Tests sensitivity to known Census undercount issues (2%, 3%, 5%)
- Adjusts population estimates upward to account for undercount

#### Unmeasured Flow Scenarios
- **Function**: `perturb_unmeasured_flows(flow_matrix, perturbation_rates=[0, 0.05, 0.10, 0.15])`
- Simulates incomplete migration flow measurement (0%, 5%, 10%, 15%)
- Adds random unmeasured flows to test classification stability

#### Classification Stability
- **Function**: `test_classification_robustness(results, perturbations)`
- **Function**: `compute_classification_stability_score(base_result, perturbed_results)`
- Tests if dissipative structure classifications hold under perturbations

#### Key Functions
```python
from sensitivity_analysis import (
    perturb_undercount,
    perturb_unmeasured_flows,
    perturb_flows,
    test_classification_robustness,
    compute_classification_stability_score
)
```

### 3. `spatial_validation.py` - Spatial Autocorrelation Controls

Controls for spatial autocorrelation in entropy production patterns:

#### Moran's I Statistic
- **Function**: `compute_moran_i(values, distance_matrix, spatial_weights, permutations=999)`
- Tests whether values are randomly distributed, clustered, or dispersed
- Formula: I = (n/W) * Σ_i Σ_j w_ij (x_i - x̄)(x_j - x̄) / Σ_i (x_i - x̄)²

#### Spatial Regression
- **Function**: `spatial_regression(y, X, spatial_weights)`
- Controls for spatial autocorrelation in regression analysis
- Spatial lag model: y = ρ*Wy + Xβ + ε

#### Spatial Controls
- **Function**: `control_for_spatial_autocorrelation(entropy_production, coordinates)`
- Comprehensive test for spatial autocorrelation control
- Distinguishes true urban patterns from geographic clustering

#### Key Functions
```python
from spatial_validation import (
    compute_moran_i,
    spatial_regression,
    control_for_spatial_autocorrelation,
    create_spatial_weights_matrix
)
```

### 4. `validation_pipeline.py` - Orchestration

Main pipeline that runs all validation tests:

#### Main Function
```python
from validation_pipeline import run_full_validation

results = run_full_validation(
    data={
        'flow_matrix': migration_flows,      # (n x n) flow matrix
        'populations': populations,          # (n,) population vector
        'distances': distances,              # (n x n) geographic distances
        'coordinates': coordinates,          # (n x 2) lat/lon coordinates
        'geodesic_distances': geodesic,      # (n x n) geodesic distances [optional]
        'msa_codes': msa_codes,              # List of MSA identifiers
        'entropy_production': sigma          # Pre-computed σ [optional]
    },
    n_permutations=1000,    # Number of null model permutations
    random_state=42,        # Random seed for reproducibility
    output_dir='results/tables'  # Output directory for files
)
```

## Output Files

The validation pipeline generates four output files in `results/tables/`:

### 1. `null_model_comparison.csv`
Per-MSA null model comparison results:
- `msa_code`: MSA identifier
- `sigma_observed`: Observed entropy production
- `p_value`: Statistical significance vs null
- `z_score`: Standardized effect size
- `classification`: 'dissipative' or 'near_equilibrium'
- `null_mean`, `null_std`, `null_ci_lower`, `null_ci_upper`: Null distribution statistics

### 2. `sensitivity_analysis.csv`
Classification stability under perturbations:
- `perturbation_type`: 'census_undercount' or 'unmeasured_flows'
- `scenario`: Perturbation level (e.g., '2%', '5%', '10%')
- `total_sigma`: Entropy production under scenario
- `percent_change`: Percent change from baseline
- `classification_stability`: Fraction of classifications unchanged
- `is_robust`: Whether classifications are robust

### 3. `spatial_autocorrelation.csv`
Spatial autocorrelation test results:
- `test`: 'raw_values' or 'residuals'
- `morans_i`: Moran's I statistic
- `expected_i`: Expected value under null
- `z_score`: Standardized statistic
- `p_value`: Statistical significance
- `conclusion`: Interpretation of results
- `spatial_rho`: Spatial autoregressive coefficient
- `spatial_r2`: R-squared from spatial regression

### 4. `validation_report.txt`
Comprehensive validation report with:
- Null Model 1 results (Equilibrium comparison)
- Null Model 2 results (Gravity model comparison)
- Sensitivity analysis results
- Spatial validation results
- Summary of key findings

## Usage Examples

### Basic Validation Run

```python
from src.validation.validation_pipeline import run_full_validation
import numpy as np

# Prepare data
data = {
    'flow_matrix': flow_matrix,           # Your migration flow matrix
    'populations': populations,           # Population vector
    'distances': distances,               # Geographic distance matrix
    'coordinates': coordinates,           # Coordinates (n x 2)
    'geodesic_distances': geo_distances,  # Geodesic distances [optional]
    'msa_codes': msa_codes                # MSA identifiers
}

# Run validation
results = run_full_validation(
    data=data,
    n_permutations=1000,
    random_state=42,
    output_dir='results/tables'
)

# Check results
print(f"Dissipative MSAs: {results['null_model_1']['classification_counts']['dissipative']}")
print(f"Geodesic significant: {results['null_model_2']['processual_vs_substantialist']['geodesic_significant']}")
print(f"Classification stability: {results['sensitivity_analysis']['classification_stability']['mean_stability']:.2%}")
```

### Individual Null Model Test

```python
from src.validation.null_models import (
    randomize_flows_preserving_marginals,
    compare_to_null_models
)
from src.thermodynamics.entropy_production import compute_entropy_production

# Generate null models
null_results = randomize_flows_preserving_marginals(
    flow_matrix,
    n_permutations=1000,
    method='ipf',
    random_state=42
)

# Compute null distribution
null_entropies = [
    compute_entropy_production(m) 
    for m in null_results['randomized_matrices']
]

# Compare observed to null
observed = compute_entropy_production(flow_matrix)
comparison = compare_to_null_models(
    {'entropy_production': observed},
    {'values': null_entropies},
    test_type='greater'
)
```

### Sensitivity Analysis

```python
from src.validation.sensitivity_analysis import (
    perturb_undercount,
    perturb_unmeasured_flows
)

# Test Census undercount
undercount_results = perturb_undercount(
    populations,
    undercount_rates=[0.02, 0.03, 0.05],
    random_state=42
)

# Test unmeasured flows
unmeasured_results = perturb_unmeasured_flows(
    flow_matrix,
    perturbation_rates=[0, 0.05, 0.10, 0.15],
    random_state=42
)
```

### Spatial Validation

```python
from src.validation.spatial_validation import control_for_spatial_autocorrelation

# Test spatial autocorrelation
spatial_results = control_for_spatial_autocorrelation(
    entropy_production_values,
    coordinates,
    method='knn',
    k=5
)

print(f"Moran's I: {spatial_results['morans_i_raw']['I']:.4f}")
print(f"P-value: {spatial_results['morans_i_raw']['p_value']:.4f}")
print(f"Is robust: {spatial_results['is_robust']}")
```

## Running the Full Validation

To run the complete validation pipeline on your data:

```bash
cd /home/roger/DissipativeUrbanism
python3 src/validation/run_validation.py
```

This will:
1. Load the thesis data from `results/data/`
2. Run all validation tests
3. Generate output files in `results/tables/`
4. Print a summary of findings

## Key Statistical Thresholds

- **Significance level**: α = 0.05
- **Effect size interpretation**:
  - Cohen's d < 0.2: negligible
  - Cohen's d < 0.5: small
  - Cohen's d < 0.8: medium
  - Cohen's d ≥ 0.8: large
- **Classification stability threshold**: 80% (classifications robust if > 80%)
- **Moran's I interpretation**:
  - I > expected + significant: spatial clustering
  - I < expected + significant: spatial dispersion
  - Not significant: random distribution

## References

### Null Models
- Rubin, D. B. (1987). Multiple Imputation for Nonresponse in Surveys
- Good, P. (2005). Permutation, Parametric, and Bootstrap Tests of Hypotheses

### Gravity Models
- Wilson, A. G. (1967). A statistical theory of spatial distribution models
- Fotheringham, A. S., & O'Kelly, M. E. (1989). Spatial Interaction Models

### Spatial Autocorrelation
- Moran, P. A. P. (1950). Notes on continuous stochastic phenomena
- Cliff, A. D., & Ord, J. K. (1981). Spatial Processes: Models & Applications
- Anselin, L. (1995). Local indicators of spatial association

### Sensitivity Analysis
- Saltelli, A., et al. (2008). Global Sensitivity Analysis: The Primer
- Helton, J. C., & Davis, F. J. (2003). Latin hypercube sampling

## Contact

For questions about the validation framework, please refer to the thesis document or contact the author.

---

**Last Updated**: February 2026
**Version**: 1.0
**Status**: Production-ready for thesis submission
