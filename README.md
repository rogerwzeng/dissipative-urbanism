# Dissipative Urbanism: Reproduction Protocol

This repository contains the complete analysis pipeline for **"Dissipative Urbanism: Non-Equilibrium Thermodynamics in American Metropolitan Areas"** - a research project applying statistical mechanics and information geometry to urban demographic systems.

## Overview

The codebase analyzes US Census/ACS data (2006-2024) for 515 Metropolitan Statistical Areas (MSAs) through the lens of:
- **Non-equilibrium thermodynamics** (entropy production from migration flows)
- **Information geometry** (Fisher metric on demographic manifolds)
- **External shock analysis** (9/11, COVID-19 impacts)


## Repository Structure

```
├── data/                   # Data ingestion and cleaning pipeline
├── thermodynamics/         # Entropy production & Lyapunov analysis
├── geometry/              # Fisher metric & geodesic computations
├── shocks/                # Shock detection and classification
├── validation/            # Robustness tests & null models
└── visualization/         # Figure generation for publication
```


## Prerequisites

### System Requirements
- Python 3.9+
- 8GB+ RAM (16GB recommended for full MSA dataset)
- ~2GB disk space for outputs

### Python Dependencies

```bash
pip install numpy pandas scipy matplotlib seaborn scikit-learn
```

Optional but recommended:
```bash
pip install geopandas cartopy  # For spatial visualizations
```

## Data Requirements

The analysis requires US Census Bureau data files (not included in repository):

| File | Description | Source |
|------|-------------|--------|
| `msa_aggregated_complete.csv` | MSA-level demographics 2006-2024 | Census Bureau |
| `demographic_profiles_complete.csv` | Entropy, Gini, diversity metrics | ACS |
| `migration_flows_all.csv` | County-to-county migration flows | Census Bureau |
| `acs_demographics_real.csv` | County-level demographics | ACS |
| `co-est2023-alldata.csv` | Detailed population estimates | Census Bureau |

**Data Setup:**
```bash
mkdir -p census_data
# Place downloaded CSV files in census_data/ directory
```

## Reproduction Workflow

### Stage 1: Data Pipeline (30-60 minutes)

Process raw Census data into analysis-ready datasets:

```bash
# Full pipeline (recommended)
cd data/
python run_pipeline.py --full \
    --start-year 2006 \
    --end-year 2023 \
    --min-population 500000 \
    --output-dir ../results/data

# Quick panel-only mode (faster, skips flow matrices)
python run_pipeline.py --panel-only \
    --min-population 500000 \
    --output-dir ../results/data
```

**Outputs:**
- `msa_demographics_full.csv` - Complete MSA demographics with uncertainty bounds
- `panel_2006_2023_major_msas.csv` - Balanced panel for 95 major MSAs
- `flow_matrix_{year}.npy` - Flow matrices for each year
- `pipeline_summary.txt` - Summary statistics

### Stage 2: Thermodynamic Analysis (20-30 minutes)

Compute entropy production and Lyapunov functionals:

```bash
cd thermodynamics/
python pipeline.py
```

Or programmatically:
```python
from thermodynamics.pipeline import run_full_pipeline

pipeline = run_full_pipeline(
    data_dir='../results/data',
    output_dir='../results/thermodynamics',
    years=list(range(2006, 2024))
)
```

**Outputs:**
- `thermodynamic_entropy_production.csv` - σ_i(t) for each MSA and year
- `thermodynamic_lyapunov_analysis.csv` - Stability metrics L(t), dL/dt
- `thermodynamic_classification.csv` - Dissipative structure classifications
- `summary_report.json` - Aggregated statistics

### Stage 3: Information Geometry Analysis (45-90 minutes)

Compute Fisher metrics and geodesic deviations:

```bash
cd geometry/
python run_analysis.py \
    --data ../census_data/demographic_profiles_complete.csv \
    --output ../results/geometry \
    --sample-msas 100  # Use --sample-msas for quick test, omit for all MSAs
```

**Quick Test Mode (10 minutes):**
```bash
python run_analysis.py --quick  # Analyzes 50 random MSAs
```

**Outputs:**
- `fisher_metrics_yearly.npy` - Fisher metrics g_μν(t) for each year
- `fisher_metrics_summary.csv` - Condition numbers and eigenvalues
- `geodesic_distances.csv` - Geodesic vs actual path lengths
- `msa_geodesic_deviations.csv` - Per-MSA deviation metrics
- `tearing_events.json` - Detected manifold tearing events
- `forced_deviations.csv` - MSAs with significant external forcing
- `analysis_summary.txt` - Comprehensive report

### Stage 4: Shock Analysis (20-30 minutes)

#### 4a. Great Recession / 9/11 Proxy Analysis

```bash
cd shocks/
python shock_analysis_911.py
```

**Outputs:**
- `recession2008_classification_results.csv` - Shock classifications
- `recession2008_ews_{msa_code}.csv` - Early warning signals per MSA
- `recession2008_population_trajectories.png` - Trajectory plots
- `recession2008_growth_rates.png` - Growth rate dynamics
- `recession2008_classification_summary.png` - Classification summary

#### 4b. COVID-19 Shock Analysis

```bash
python shock_analysis_covid.py
```

**Outputs:**
- `covid_classification_results.csv` - COVID shock classifications
- `covid_ews_{msa_code}.csv` - EWS metrics per MSA
- `covid_population_trajectories.png` - Population trajectories
- `covid_growth_rates.png` - Growth rate dynamics
- `covid_classification_summary.png` - Classification summary

#### 4c. Shock Comparison

```bash
python shock_comparison.py
```

Generates comparative visualizations between 9/11 and COVID responses.

### Stage 5: Validation Framework (15-30 minutes)

Run comprehensive robustness tests:

```bash
cd validation/
python run_validation.py
```

**Outputs:** (in `results/tables/`)
- `null_model_comparison.csv` - Null model test results
- `sensitivity_analysis.csv` - Parameter sensitivity results
- `spatial_autocorrelation.csv` - Spatial validation metrics
- `validation_report.txt` - Comprehensive validation report

**Key Research Questions Validated:**
1. Is entropy production significantly higher than null expectations?
2. Do geodesic models outperform gravity models?
3. Are classifications robust to Census undercount uncertainty?
4. Are spatial patterns due to real dynamics or geographic clustering?

### Stage 6: Figure Generation (10-20 minutes)

Generate all publication-quality figures:

```bash
cd visualization/
python run_visualization.py \
    --output-dir ../results/figures \
    --format both  # pdf and png
```

**Generate specific figures only:**
```bash
python run_visualization.py --figures 1,3,4,5
```

**Available Figures:**
| Figure | Description | Depends On |
|--------|-------------|------------|
| 1 | Conceptual diagram | - |
| 3 | Entropy production time series | Stage 2 |
| 4 | Lyapunov stability analysis | Stage 2 |
| 5 | Dissipative structure classification | Stage 2 |
| 6 | Fisher metric evolution | Stage 3 |
| 7 | Geodesic deviation analysis | Stage 3 |
| 8 | Manifold tearing detection | Stage 3 |
| 9 | Critical slowing down indicators | Stage 4 |
| 10 | Shock taxonomy classification | Stage 4 |
| 11 | 9/11 vs COVID comparison | Stage 4 |
| 12 | Integrated resilience map | Stages 2-4 |
| 13 | Process vs substantialist comparison | Stages 2-3 |

## Complete Automated Reproduction

Run the entire pipeline with a single script:

```bash
#!/bin/bash
# save as: reproduce_all.sh

set -e  # Exit on error

echo "=== DISSIPATIVE URBANISM - COMPLETE REPRODUCTION ==="

# Create output directories
mkdir -p results/{data,thermodynamics,geometry,shocks,tables,figures}

# Stage 1: Data Pipeline
echo "[1/6] Running data pipeline..."
cd data/
python run_pipeline.py --full --output-dir ../results/data
cd ..

# Stage 2: Thermodynamic Analysis
echo "[2/6] Running thermodynamic analysis..."
cd thermodynamics/
python -c "
from pipeline import run_full_pipeline
pipeline = run_full_pipeline(
    data_dir='../results/data',
    output_dir='../results/thermodynamics',
    years=list(range(2006, 2024))
)
"
cd ..

# Stage 3: Geometry Analysis
echo "[3/6] Running information geometry analysis..."
cd geometry/
python run_analysis.py \
    --data ../census_data/demographic_profiles_complete.csv \
    --output ../results/geometry
cd ..

# Stage 4: Shock Analysis
echo "[4/6] Running shock analysis..."
cd shocks/
python shock_analysis_911.py
python shock_analysis_covid.py
python shock_comparison.py
cd ..

# Stage 5: Validation
echo "[5/6] Running validation framework..."
cd validation/
python run_validation.py
cd ..

# Stage 6: Visualization
echo "[6/6] Generating figures..."
cd visualization/
python run_visualization.py --output-dir ../results/figures
cd ..

echo "=== REPRODUCTION COMPLETE ==="
echo "Results saved to: results/"
```

Make executable and run:
```bash
chmod +x reproduce_all.sh
./reproduce_all.sh
```

## Expected Runtime

| Stage | Time (Full) | Time (Quick Mode) |
|-------|-------------|-------------------|
| Data Pipeline | 30-60 min | 5-10 min |
| Thermodynamics | 20-30 min | 5-10 min |
| Geometry | 45-90 min | 10 min (50 MSAs) |
| Shock Analysis | 20-30 min | 10 min |
| Validation | 15-30 min | 5-10 min |
| Visualization | 10-20 min | 5-10 min |
| **Total** | **2.5-4 hours** | **40-70 min** |

## Key Outputs Summary

After successful reproduction, the `results/` directory will contain:

```
results/
├── data/
│   ├── msa_demographics_full.csv
│   ├── panel_2006_2023_major_msas.csv
│   ├── flow_matrix_*.npy
│   └── pipeline_summary.txt
├── thermodynamics/
│   ├── thermodynamic_entropy_production.csv
│   ├── thermodynamic_lyapunov_analysis.csv
│   ├── thermodynamic_classification.csv
│   └── summary_report.json
├── geometry/
│   ├── fisher_metrics_yearly.npy
│   ├── geodesic_distances.csv
│   ├── msa_geodesic_deviations.csv
│   ├── tearing_events.json
│   └── analysis_summary.txt
├── shocks/
│   ├── recession2008_classification_results.csv
│   ├── covid_classification_results.csv
│   └── *.png
├── tables/
│   ├── null_model_comparison.csv
│   ├── sensitivity_analysis.csv
│   └── validation_report.txt
└── figures/
    ├── figure_*.pdf
    └── figure_*.png
```

## Troubleshooting

### Memory Issues
If running out of memory during geometry analysis:
```bash
python run_analysis.py --sample-msas 50  # Reduce sample size
```

### Missing Data Files
If Census data files are unavailable, the pipeline can run with synthetic data for testing:
```python
from thermodynamics.pipeline import create_synthetic_dataset
create_synthetic_dataset('synthetic_data/', n_msas=50)
```

### Import Errors
Ensure you're running scripts from their respective directories or use:
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

## Citation

```bibtex
@mastersthesis{dissipative_urbanism_2026,
  title={Dissipative Urbanism: Non-Equilibrium Thermodynamics in American Metropolitan Areas},
  author={Roger Zeng},
  school={Harvard University},
  year={2026},
  note={Code repository: \url{https://github.com/rogerwzeng/dissipative-urbanism}}
}
```


## License

- **Code**: MIT License
- **Data**: Public Domain (US Census Bureau)


## Contact

For questions about reproduction or methodology, please open an issue in the repository.

