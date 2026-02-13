# Information Geometry for Demographic Analysis

This package implements an information geometric formalization of demographic flows as geodesic motion on statistical manifolds, developed for the Harvard Master's thesis on "Dissipative Urbanism."

## Mathematical Framework

### Statistical Manifold

Urban demographic systems are modeled as evolving on a 4-dimensional statistical manifold **M** parameterized by:

| Parameter | Symbol | Description |
|-----------|--------|-------------|
| Population Density | θ¹ | People per square kilometer |
| Age Entropy | θ² | Shannon entropy of age distribution (bits) |
| Income Inequality | θ³ | Gini coefficient (0-1) |
| Racial/Ethnic Diversity | θ⁴ | Shannon diversity index |

Each Metropolitan Statistical Area (MSA) traces a trajectory θ(t) on this manifold over time.

### Fisher Information Metric

The Riemannian metric on **M** is given by the Fisher Information Matrix:

```
g_μν(θ) = E[∂_μ ℓ · ∂_ν ℓ]
```

where ℓ = log p(x; θ) is the log-likelihood of the demographic distribution.

Key properties:
- **Symmetry**: g_μν = g_νμ
- **Positive semi-definite**: v^μ g_μν v^ν ≥ 0 for all v
- **Information distance**: Measures distinguishability of demographic states

### Geodesic Equations

Natural demographic evolution follows geodesics (paths of minimum information distance):

```
θ̈^μ + Γ^μ_νρ θ̇^ν θ̇^ρ = 0
```

where Γ^μ_νρ are the Christoffel symbols:

```
Γ^μ_νρ = (1/2) g^μσ (∂_ν g_ρσ + ∂_ρ g_νσ - ∂_σ g_νρ)
```

### Geodesic Deviation

Deviation from geodesics indicates external forcing:

```
D = ||actual_path - geodesic||_g
```

where ||·||_g is the norm induced by the Fisher metric.

## Research Questions Addressed

1. **Geodesic Motion Hypothesis**: Can demographic flows be modeled as geodesic motion on Fisher-information manifolds?

2. **Distance Minimization**: Do actual migration patterns minimize demographic distance compared to randomized null models?

3. **Manifold Tearing**: Does COVID-19 induce "manifold tearing" (discontinuous change in Fisher metric)?

4. **Resilience Classification**: Can we quantify "adiabatic resilience" vs "non-adiabatic bifurcation" geometrically?

## Package Structure

```
geometry/
├── __init__.py              # Package initialization
├── fisher_metric.py         # Fisher information metric computation
├── geodesic_solver.py       # Geodesic equation integration
├── demographic_manifold.py  # Manifold construction from MSA data
├── geodesic_validation.py   # Statistical tests for geodesic hypothesis
├── manifold_tearing.py      # Detection of metric discontinuities
├── run_analysis.py          # Main analysis pipeline
└── README.md                # This file
```

## Module Descriptions

### fisher_metric.py

Core module for computing the Fisher information metric and related geometric quantities.

**Key Classes:**
- `FisherMetric`: Computes and manages Fisher information matrices

**Key Methods:**
- `compute_fisher_metric(data, method='empirical')`: Calculate g_μν from demographic data
- `compute_christoffel_symbols(g, theta)`: Compute Γ^μ_νρ for geodesic equations
- `compute_sectional_curvature(g)`: Detect manifold curvature singularities
- `compute_scalar_curvature(g)`: Overall curvature measure

**Example:**
```python
from src.geometry import FisherMetric
import pandas as pd

df = pd.read_csv('demographic_data.csv')
data = df[['population_density', 'age_entropy', 
           'income_gini', 'diversity_shannon']].values

fisher = FisherMetric()
g = fisher.compute_fisher_metric(data, method='empirical')

print(f"Condition number: {fisher.condition_number(g)}")
print(f"Eigenvalues: {fisher.compute_metric_eigenvalues(g)[0]}")
```

### geodesic_solver.py

Numerical integration of geodesic equations and distance computations.

**Key Classes:**
- `GeodesicSolver`: Solves geodesic initial value problems

**Key Methods:**
- `solve_geodesic(theta_0, theta_dot_0, g, t_span)`: Integrate geodesic equations
- `compute_geodesic_distance(theta_a, theta_b, g)`: Shortest path on manifold
- `parallel_transport(vector, path, g)`: Transport vectors along curves

**Example:**
```python
from src.geometry import GeodesicSolver, FisherMetric

fisher = FisherMetric()
solver = GeodesicSolver()

# Starting point and initial velocity
theta_0 = data[0]
theta_dot_0 = data[1] - data[0]

# Solve geodesic
result = solver.solve_geodesic(theta_0, theta_dot_0, 
                               t_span=(0, 1), n_points=100)

trajectory = result['theta']
velocity = result['theta_dot']
```

### demographic_manifold.py

Constructs the statistical manifold from MSA demographic time series.

**Key Classes:**
- `DemographicManifold`: Manages demographic data and manifold structure

**Key Methods:**
- `construct_manifold(years)`: Build 4D manifold representation
- `embed_trajectory(msa_code, years)`: Extract MSA path θ(t)
- `compute_trajectory_length(trajectory)`: Integrated path length
- `find_nearest_neighbors(msa_code, k)`: Find similar MSAs

**Example:**
```python
from src.geometry import DemographicManifold
import pandas as pd

df = pd.read_csv('demographic_data.csv')
manifold = DemographicManifold(df)

# Extract trajectory for specific MSA
traj = manifold.embed_trajectory('35620', years=range(2006, 2024))

print(f"MSA: {traj['msa_name']}")
print(f"Trajectory shape: {traj['theta'].shape}")

# Compute path length
length = manifold.compute_trajectory_length(traj, method='riemannian')
print(f"Path length: {length}")
```

### geodesic_validation.py

Statistical validation of the geodesic hypothesis.

**Key Classes:**
- `GeodesicValidator`: Tests whether trajectories follow geodesics

**Key Methods:**
- `compare_to_geodesic(actual_path)`: Compute deviation metric
- `test_geodesic_hypothesis(msa_code, null_model)`: Statistical test
- `identify_forced_deviations(threshold)`: Find MSAs with external forcing

**Example:**
```python
from src.geometry import DemographicManifold, GeodesicValidator

manifold = DemographicManifold(df)
validator = GeodesicValidator(manifold)

# Test geodesic hypothesis for an MSA
result = validator.test_geodesic_hypothesis(
    '35620', 
    null_model='randomized',
    n_permutations=1000
)

print(f"Geodesic deviation: {result.geodesic_deviation}")
print(f"P-value: {result.p_value}")
print(f"Is geodesic: {result.is_geodesic}")

# Find all forced deviations
deviations = validator.identify_forced_deviations(threshold=2.0)
```

### manifold_tearing.py

Detects discontinuities ("tearing") in the Fisher metric associated with external shocks.

**Key Classes:**
- `ManifoldTearingDetector`: Detects and analyzes tearing events

**Key Methods:**
- `detect_manifold_tearing()`: Find discontinuities in g_μν(t)
- `correlate_tearing_with_shocks()`: Link to historical events
- `compute_tearing_severity(before, after)`: Magnitude of discontinuity
- `detect_covid_tearing()`: Specific analysis for COVID-19

**Example:**
```python
from src.geometry import DemographicManifold, ManifoldTearingDetector

manifold = DemographicManifold(df)
detector = ManifoldTearingDetector(manifold)

# Detect all tearing events
events = detector.detect_manifold_tearing()

for event in events:
    print(f"Year {event.year}: severity={event.severity:.4f}")

# COVID-specific analysis
covid = detector.detect_covid_tearing()
print(f"COVID tearing detected: {covid['is_significant']}")
print(f"Frobenius norm: {covid['tearing_severity']['frobenius_norm']}")
```

## Running the Analysis

### Quick Analysis (Sample of MSAs)

```bash
cd /home/roger/DissipativeUrbanism
python src/geometry/run_analysis.py --quick
```

### Full Analysis (All MSAs)

```bash
python src/geometry/run_analysis.py
```

### Custom Analysis

```bash
python src/geometry/run_analysis.py \
    --data census_data/demographic_profiles_complete.csv \
    --output output/geometry \
    --sample-msas 100
```

## Output Files

After running the analysis, the following files are generated in `output/geometry/`:

| File | Description |
|------|-------------|
| `fisher_metrics_yearly.npy` | Fisher metrics g_μν(t) for each year |
| `fisher_metrics_summary.csv` | Summary statistics of yearly metrics |
| `tearing_events.json` | Detected manifold tearing events |
| `tearing_report.txt` | Detailed tearing analysis report |
| `msa_geodesic_deviations.csv` | Per-MSA deviation metrics |
| `geodesic_distances.csv` | Geodesic vs actual distances |
| `forced_deviations.csv` | MSAs with significant external forcing |
| `analysis_summary.txt` | Overall analysis summary |

## Key Metrics Explained

### Geodesic Efficiency

Measures how close a path is to being a geodesic:

```
Efficiency = D_geodesic / D_actual
```

- **Efficiency = 1**: Path is exactly a geodesic
- **Efficiency < 1**: Path deviates from geodesic (external forcing)
- **Efficiency → 0**: Highly inefficient path

### Geodesic Deviation

RMS deviation from the geodesic connecting endpoints:

```
D² = (1/N) Σᵢ ||θ_actual(tᵢ) - θ_geodesic(tᵢ)||²_g
```

### Tearing Severity

Measures discontinuity in Fisher metric:

```
Severity = ||g(t₊) - g(t₋)||_Frobenius
```

Values > 0.5 indicate significant tearing (structural break).

### Trajectory Straightness

Ratio of endpoint distance to total path length:

```
S = ||θ(T) - θ(0)|| / ∫₀ᵀ ||θ̇(t)|| dt
```

- **S = 1**: Perfectly straight
- **S < 1**: Curved trajectory

## Research Applications

### 1. Identifying External Shocks

MSAs with high geodesic deviation experienced external forcing:

```python
deviations = validator.identify_forced_deviations(threshold=2.0)
```

### 2. COVID-19 Impact Analysis

```python
covid_analysis = detector.detect_covid_tearing()
# Compare pre-COVID (2018-2019) to COVID (2020-2021) metrics
```

### 3. Resilience Classification

```python
resilience = detector.compute_resilience_metrics()
# High resilience_score → adiabatic (smooth) evolution
# Low resilience_score → non-adiabatic (abrupt) evolution
```

### 4. MSA Clustering

```python
# Find MSAs with similar demographic evolution
neighbors = manifold.find_nearest_neighbors('35620', k=10)
```

## Mathematical References

1. **Amari, S.** (2016). *Information Geometry and Its Applications*. Springer.

2. **Nielsen, F.** (2018). An Elementary Introduction to Information Geometry. *Entropy*, 20(10), 808.

3. **Ay, N., Jost, J., Lê, H. V., & Schwachhöfer, L.** (2017). *Information Geometry*. Springer.

4. **do Carmo, M. P.** (1992). *Riemannian Geometry*. Birkhäuser.

## Citation

If you use this code in your research, please cite:

```bibtex
@mastersthesis{dissipative_urbanism_2024,
  title={Dissipative Urbanism: An Information Geometric Analysis of Demographic Flows},
  author={[Author]},
  school={Harvard University},
  year={2024}
}
```

## License

This code is provided for academic research purposes as part of the Harvard Master's thesis on Dissipative Urbanism.
