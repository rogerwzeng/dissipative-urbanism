"""
Shock Analysis Package for Dissipative Urbanism
===============================================

This package provides tools for detecting and classifying urban shocks
as adiabatic (resilient) or non-adiabatic (transformational) based on
critical slowing down indicators and information geometric formalism.

Modules:
--------
- critical_slowing_down: Early warning signals (autocorrelation, variance, recovery rate)
- shock_classifier: Classification of shock responses
- shock_analysis_911: 9/11 shock analysis
- shock_analysis_covid: COVID-19 shock analysis
- shock_comparison: Comparative analysis of 9/11 vs COVID

Usage:
------
from shocks import compute_ews_metrics, classify_shock_response

# Compute early warning signals
ews = compute_ews_metrics(population_series)

# Classify shock response
classification = classify_shock_response(msa_data, shock_date=2020)
"""

from .critical_slowing_down import (
    compute_autocorrelation,
    compute_variance_inflation,
    compute_skewness_change,
    compute_kurtosis_change,
    estimate_recovery_rate,
    estimate_recovery_rate_rolling,
    compute_ews_metrics,
    compute_condensation_metric,
    compute_kramers_moyal_coefficients,
    test_trend_significance,
)

from .shock_classifier import (
    ShockType,
    ShockClassification,
    compute_quench_rate,
    detect_bifurcation,
    detect_manifold_tearing,
    estimate_recovery_time,
    classify_shock_response,
    classify_multiple_msas,
)

__all__ = [
    # Critical Slowing Down
    'compute_autocorrelation',
    'compute_variance_inflation',
    'compute_skewness_change',
    'compute_kurtosis_change',
    'estimate_recovery_rate',
    'estimate_recovery_rate_rolling',
    'compute_ews_metrics',
    'compute_condensation_metric',
    'compute_kramers_moyal_coefficients',
    'test_trend_significance',
    
    # Shock Classification
    'ShockType',
    'ShockClassification',
    'compute_quench_rate',
    'detect_bifurcation',
    'detect_manifold_tearing',
    'estimate_recovery_time',
    'classify_shock_response',
    'classify_multiple_msas',
]

__version__ = '0.1.0'
