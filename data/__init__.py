"""
Data Pipeline Package for Dissipative Urbanism Thesis

This package provides comprehensive data ingestion and cleaning tools
for US Census/ACS data to support thermodynamic analysis of urban systems.

Modules:
    - msa_crosswalk: County-to-MSA mapping and crosswalk management
    - data_loader: Main data loading and panel creation
    - uncertainty_quantification: Statistical uncertainty and imputation

Example Usage:
    >>> from src.data import CensusDataLoader, MSACrosswalk
    >>> 
    >>> # Load MSA demographics with interpolation
    >>> loader = CensusDataLoader()
    >>> msa_data = loader.load_msa_demographics(interpolate=True)
    >>> 
    >>> # Create balanced panel
    >>> panel = loader.create_panel_dataset(
    ...     start_year=2006,
    ...     end_year=2023,
    ...     min_population_2020=500000
    ... )
    >>> 
    >>> # Compute flow matrices
    >>> J_2020 = loader.compute_flow_matrices(year=2020)
"""

from .msa_crosswalk import (
    MSACrosswalk,
    load_official_crosswalk,
    create_temporal_crosswalk,
    get_county_to_msa_map,
    get_msa_to_counties_map,
)

from .data_loader import (
    CensusDataLoader,
    load_msa_demographics,
    load_migration_flows,
    create_panel_dataset,
    compute_flow_matrices,
)

from .uncertainty_quantification import (
    CensusUncertaintyQuantifier,
    add_uncertainty_bounds,
    impute_missing_flows,
    add_acs_margins_of_error,
)

__version__ = '0.1.0'
__author__ = 'Dissipative Urbanism Research Team'

__all__ = [
    # Classes
    'MSACrosswalk',
    'CensusDataLoader',
    'CensusUncertaintyQuantifier',
    # Functions
    'load_official_crosswalk',
    'create_temporal_crosswalk',
    'get_county_to_msa_map',
    'get_msa_to_counties_map',
    'load_msa_demographics',
    'load_migration_flows',
    'create_panel_dataset',
    'compute_flow_matrices',
    'add_uncertainty_bounds',
    'impute_missing_flows',
    'add_acs_margins_of_error',
]
