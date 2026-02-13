# Data Pipeline for Dissipative Urbanism

Comprehensive data ingestion and cleaning pipeline for US Census/ACS data to support thermodynamic analysis of urban systems.

## Overview

This pipeline processes authentic Census Bureau data to create analysis-ready datasets for studying urban systems through the lens of non-equilibrium thermodynamics.

## Data Sources

| Source | File | Description | Years |
|--------|------|-------------|-------|
| MSA Demographics | `msa_aggregated_complete.csv` | MSA-level population, income, rent, housing | 2006-2020 |
| Demographic Profiles | `demographic_profiles_complete.csv` | Entropy, Gini, diversity metrics | 2006-2024 |
| Migration Flows | `migration_flows_all.csv` | County-to-county migration flows | 2012-2018 |
| ACS County Data | `acs_demographics_real.csv` | County-level demographics | 2006+ |
| County Estimates | `co-est2023-alldata.csv` | Detailed components of change | 2020-2023 |

## Pipeline Modules

### 1. `msa_crosswalk.py`

County-to-MSA crosswalk management.

```python
from data.msa_crosswalk import MSACrosswalk

crosswalk = MSACrosswalk()
major_msas = crosswalk.get_major_msas(min_population_2020=500000)
```

**Key Functions:**
- `get_major_msas()`: Get MSAs above population threshold
- `build_county_to_msa_crosswalk()`: Create FIPS mapping for specific year
- `aggregate_county_to_msa()`: Aggregate county data to MSA level

### 2. `data_loader.py`

Main data loading and panel creation.

```python
from data.data_loader import CensusDataLoader

loader = CensusDataLoader()

# Load MSA demographics with interpolation
msa_data = loader.load_msa_demographics(interpolate=True)

# Create balanced panel
panel = loader.create_panel_dataset(
    start_year=2006,
    end_year=2023,
    min_population_2020=500000
)

# Compute flow matrices
J_2020 = loader.compute_flow_matrices(year=2020)
```

**Key Functions:**
- `load_msa_demographics()`: Load and merge MSA data, interpolate missing years
- `load_migration_flows()`: Load and aggregate migration data
- `create_panel_dataset()`: Create balanced panel for major MSAs
- `compute_flow_matrices()`: Create origin-destination flow matrices J_ij(t)

### 3. `uncertainty_quantification.py`

Statistical uncertainty handling.

```python
from data.uncertainty_quantification import CensusUncertaintyQuantifier

quantifier = CensusUncertaintyQuantifier()

# Add 95% credible intervals
data_with_ci = quantifier.add_uncertainty_bounds(data, 'population')

# Impute missing flows
imputed_flows = quantifier.impute_missing_flows(flows, method='bayesian')
```

**Key Functions:**
- `add_uncertainty_bounds()`: Add credible intervals for Census undercount (2-5%)
- `impute_missing_flows()`: Bayesian imputation for unmeasured flows
- `propagate_uncertainty()`: Error propagation for derived indicators

## Running the Pipeline

### Full Pipeline

```bash
python -m data.run_pipeline --full
```

### Panel Only

```bash
python -m data.run_pipeline --panel-only --min-population 1000000
```

### Custom Parameters

```bash
python -m data.run_pipeline \
    --start-year 2010 \
    --end-year 2020 \
    --min-population 750000 \
    --output-dir /path/to/output
```

## Output Files

| File | Description |
|------|-------------|
| `msa_demographics_full.csv` | Complete MSA demographics with uncertainty bounds |
| `panel_{start}_{end}_major_msas.csv` | Balanced panel dataset |
| `flow_matrix_{year}.npy` | Flow matrix for specific year |
| `flow_matrix_{year}.csv` | Labeled flow matrix (CSV format) |
| `pipeline_summary.txt` | Summary statistics |

## Interpolated Years

The pipeline handles data gaps through interpolation:

- **2018-2019**: Interpolated between 2017 and 2020
- **2021-2023**: Interpolated between 2020 and 2024

All interpolated values are flagged with `interpolated=True`.

## Thermodynamic Indicators

The pipeline automatically calculates derived indicators:

| Indicator | Description | Source Columns |
|-----------|-------------|----------------|
| `population_growth_rate` | dN/dt approximation | population |
| `energy_density_proxy` | Normalized population density | population_density |
| `entropy_production_proxy` | Age diversity entropy | age_entropy |
| `information_entropy` | Shannon diversity index | diversity_shannon |
| `economic_inequality` | Income Gini coefficient | income_gini |
| `housing_pressure` | Rent-to-income ratio | median_rent, median_income |

## Key Statistics

Based on the complete pipeline run:

- **Total MSAs**: 515 unique metropolitan areas
- **Major MSAs** (≥500k in 2020): 95 MSAs
- **Year Coverage**: 2006-2024 (19 years)
- **Panel Observations**: ~1,805 (95 MSAs × 19 years)
- **Migration Flow Years**: 2012-2018
- **Interpolated Data**: ~2,493 observations (26.8%)

## Data Quality Notes

1. **2020 Census Discontinuity**: The 2020 Census introduced methodological changes. Interpolated values bridge this gap.

2. **Census Undercount**: Official undercount estimates range from 2% (White) to 5% (Hispanic/Black populations). Uncertainty bounds reflect this.

3. **Migration Flow Suppression**: Small flows (<10 persons) are suppressed in source data. Bayesian imputation estimates these.

4. **MSA Definition Changes**: OMB updated MSA definitions in 2003, 2008, 2013, and 2018. The pipeline uses the appropriate definition for each year.

## Dependencies

- pandas >= 1.3
- numpy >= 1.20
- scipy >= 1.7

## Citation

```bibtex
@misc{dissipative_urbanism_data,
  title={Dissipative Urbanism: Data Pipeline},
  author={Harvard Graduate School of Design},
  year={2024},
  note={Census/ACS data pipeline for thermodynamic urban analysis}
}
```

## License

Data: Public Domain (US Census Bureau)
Code: MIT License
