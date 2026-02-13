"""
Dissipative Urbanism: Non-Equilibrium Thermodynamics in American Metropolitan Areas

Core thermodynamic calculations for analyzing US metropolitan areas as dissipative structures.

Mathematical Framework:
- Entropy Production Density: σ_i(t) = (1/2) * Σ_{j≠i} J_ij(t) * X_ij(t)
- Lyapunov Functional: L(t) = (1/2) * Σ_i [(N_i(t) - N_i*) / N_i*]^2
- Total Entropy Balance: dS/dt = d_eS/dt + d_iS/dt

Modules:
- entropy_production: Calculate entropy production and thermodynamic affinities
- lyapunov_analysis: Stability analysis via Lyapunov functionals
- dissipative_structure_test: Tests for dissipative structure classification
"""

from .entropy_production import (
    compute_entropy_production,
    compute_thermodynamic_affinity,
    compute_total_entropy_production,
    equilibrium_gravity_model,
)

from .lyapunov_analysis import (
    compute_lyapunov_functional,
    estimate_attractor,
    compute_dL_dt,
    detect_stability_regimes,
)

from .dissipative_structure_test import (
    test_dissipative_structure_criteria,
    classify_urban_regime,
)

__version__ = "0.1.0"
__author__ = "Harvard Master's Thesis - Dissipative Urbanism"

__all__ = [
    # Entropy production
    "compute_entropy_production",
    "compute_thermodynamic_affinity",
    "compute_total_entropy_production",
    "equilibrium_gravity_model",
    # Lyapunov analysis
    "compute_lyapunov_functional",
    "estimate_attractor",
    "compute_dL_dt",
    "detect_stability_regimes",
    # Dissipative structure tests
    "test_dissipative_structure_criteria",
    "classify_urban_regime",
]
