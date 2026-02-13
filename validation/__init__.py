"""
Validation Framework for Dissipative Urbanism

This package provides comprehensive validation tools for thermodynamic findings:

1. Null Models (null_models.py)
   - randomize_flows_preserving_marginals(): Equilibrium null model
   - gravity_model_predictions(): Substantialist gravity model
   - fit_gravity_model(): Fit gravity parameters
   - compare_to_null_models(): Statistical comparison

2. Sensitivity Analysis (sensitivity_analysis.py)
   - perturb_undercount(): Census undercount scenarios
   - perturb_unmeasured_flows(): Unmeasured flow scenarios
   - test_classification_robustness(): Classification stability
   - compute_classification_stability_score(): Stability metrics

3. Spatial Validation (spatial_validation.py)
   - compute_moran_i(): Spatial autocorrelation
   - spatial_regression(): Control for spatial effects
   - control_for_spatial_autocorrelation(): Comprehensive spatial test

4. Validation Pipeline (validation_pipeline.py)
   - run_full_validation(): Complete validation workflow
"""

from .null_models import (
    randomize_flows_preserving_marginals,
    gravity_model_predictions,
    fit_gravity_model,
    compare_to_null_models,
    iterative_proportional_fitting,
    configuration_model,
    edge_swap_randomization,
    compute_entropy_production,
    interpret_effect_size
)

from .sensitivity_analysis import (
    perturb_undercount,
    perturb_unmeasured_flows,
    perturb_flows,
    test_classification_robustness,
    compute_classification_stability_score,
    compute_sensitivity_metrics
)

from .spatial_validation import (
    compute_moran_i,
    spatial_regression,
    control_for_spatial_autocorrelation,
    create_spatial_weights_matrix
)

from .validation_pipeline import (
    run_full_validation,
    save_validation_outputs
)

__all__ = [
    # Null models
    'randomize_flows_preserving_marginals',
    'gravity_model_predictions',
    'fit_gravity_model',
    'compare_to_null_models',
    'iterative_proportional_fitting',
    'configuration_model',
    'edge_swap_randomization',
    'compute_entropy_production',
    'interpret_effect_size',
    
    # Sensitivity analysis
    'perturb_undercount',
    'perturb_unmeasured_flows',
    'perturb_flows',
    'test_classification_robustness',
    'compute_classification_stability_score',
    'compute_sensitivity_metrics',
    
    # Spatial validation
    'compute_moran_i',
    'spatial_regression',
    'control_for_spatial_autocorrelation',
    'create_spatial_weights_matrix',
    
    # Pipeline
    'run_full_validation',
    'save_validation_outputs'
]
