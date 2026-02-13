"""
Information Geometry for Demographic Analysis

This package implements information geometric formalization of demographic flows
as geodesic motion on statistical manifolds.

The statistical manifold M is parameterized by:
    θ¹: Population density
    θ²: Age distribution entropy
    θ³: Income inequality (Gini coefficient)
    θ⁴: Racial/ethnic diversity (Shannon index)

Modules:
--------
- fisher_metric: Fisher Information Metric computation
- geodesic_solver: Geodesic equation integration
- demographic_manifold: Manifold construction from MSA data
- geodesic_validation: Statistical tests for geodesic hypothesis
- manifold_tearing: Detection of metric discontinuities (shocks)

Usage:
------
    from src.geometry import (
        FisherMetric,
        GeodesicSolver,
        DemographicManifold,
        GeodesicValidator,
        ManifoldTearingDetector
    )
    
    # Load data and construct manifold
    manifold = DemographicManifold.from_csv('demographic_data.csv')
    
    # Compute Fisher metric
    fisher = FisherMetric()
    g = fisher.compute_fisher_metric(demographic_data)
    
    # Solve geodesic equations
    solver = GeodesicSolver()
    result = solver.solve_geodesic(theta_0, theta_dot_0, g)
    
    # Validate geodesic hypothesis
    validator = GeodesicValidator(manifold)
    test_result = validator.test_geodesic_hypothesis('35620')
    
    # Detect manifold tearing
    detector = ManifoldTearingDetector(manifold)
    events = detector.detect_manifold_tearing()

References:
-----------
- Amari, S. (2016). Information Geometry and Its Applications. Springer.
- Nielsen, F. (2018). An Elementary Introduction to Information Geometry.
"""

from .fisher_metric import (
    FisherMetric,
    compute_fisher_metric,
    compute_christoffel_symbols,
    compute_sectional_curvature
)

from .geodesic_solver import (
    GeodesicSolver,
    solve_geodesic,
    compute_geodesic_distance,
    parallel_transport
)

from .demographic_manifold import (
    DemographicManifold,
    construct_manifold,
    embed_trajectory,
    compute_trajectory_length
)

from .geodesic_validation import (
    GeodesicValidator,
    GeodesicTestResult,
    compare_to_geodesic,
    test_geodesic_hypothesis,
    identify_forced_deviations
)

from .manifold_tearing import (
    ManifoldTearingDetector,
    TearingEvent,
    detect_manifold_tearing,
    correlate_tearing_with_shocks,
    compute_tearing_severity
)

__version__ = '0.1.0'
__author__ = 'Harvard Dissipative Urbanism Research'

__all__ = [
    # Classes
    'FisherMetric',
    'GeodesicSolver',
    'DemographicManifold',
    'GeodesicValidator',
    'GeodesicTestResult',
    'ManifoldTearingDetector',
    'TearingEvent',
    
    # Functions
    'compute_fisher_metric',
    'compute_christoffel_symbols',
    'compute_sectional_curvature',
    'solve_geodesic',
    'compute_geodesic_distance',
    'parallel_transport',
    'construct_manifold',
    'embed_trajectory',
    'compute_trajectory_length',
    'compare_to_geodesic',
    'test_geodesic_hypothesis',
    'identify_forced_deviations',
    'detect_manifold_tearing',
    'correlate_tearing_with_shocks',
    'compute_tearing_severity'
]
