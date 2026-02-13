"""
Dissipative Structure Classification Tests

This module implements tests to determine whether urban systems exhibit
the signature characteristics of dissipative structures according to
Prigogine's theory of non-equilibrium thermodynamics.

Mathematical Criteria for Dissipative Structures:
-----------------------------------------------
1. Non-negative internal entropy production: d_iS/dt >= 0
2. Negative Lyapunov derivative: dL/dt < 0 (stability)
3. Dynamic order parameter: η = σ_dynamic / S_static >> 1

References:
- Prigogine, I. (1967). Dissipative Structures in Chemical Systems
- Glansdorff, P. & Prigogine, I. (1971). Thermodynamic Theory of Structure, 
  Stability and Fluctuations
- Nicolis, G. & Prigogine, I. (1977). Self-Organization in Nonequilibrium Systems
"""

import numpy as np
import pandas as pd
from typing import Union, Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings


@dataclass
class DissipativeStructureCriteria:
    """
    Results of dissipative structure criteria tests.
    
    Attributes:
    -----------
    is_dissipative_structure : bool
        Overall classification: True if all criteria are satisfied
    entropy_production_positive : bool
        Criterion 1: d_iS/dt >= 0
    lyapunov_convergent : bool
        Criterion 2: dL/dt < 0 (majority of time)
    dynamic_order_ratio : float
        Criterion 3: η = σ_dynamic / S_static
    confidence_score : float
        Overall confidence in classification (0-1)
    details : dict
        Detailed breakdown of all tests
    """
    is_dissipative_structure: bool
    entropy_production_positive: bool
    lyapunov_convergent: bool
    dynamic_order_ratio: float
    confidence_score: float
    details: dict


def test_entropy_production_criterion(
    entropy_production: Union[float, np.ndarray],
    tolerance: float = 1e-10
) -> Tuple[bool, dict]:
    """
    Test Criterion 1: Non-negative internal entropy production.
    
    According to the second law of thermodynamics, internal entropy
    production must always be non-negative.
    
    Parameters:
    -----------
    entropy_production : float or np.ndarray
        Internal entropy production values d_iS/dt
    tolerance : float, default=1e-10
        Numerical tolerance for zero comparison
    
    Returns:
    --------
    tuple (bool, dict)
        - bool: True if criterion satisfied (all values >= -tolerance)
        - dict: Details including min/max/mean values
    """
    sigma = np.asarray(entropy_production, dtype=float)
    
    min_sigma = np.min(sigma)
    max_sigma = np.max(sigma)
    mean_sigma = np.mean(sigma)
    
    # Criterion: all values should be >= 0 (within tolerance)
    satisfied = min_sigma >= -tolerance
    
    details = {
        'min_sigma': min_sigma,
        'max_sigma': max_sigma,
        'mean_sigma': mean_sigma,
        'satisfied': satisfied,
        'violation_count': np.sum(sigma < -tolerance),
        'violation_fraction': np.mean(sigma < -tolerance),
    }
    
    return satisfied, details


def test_lyapunov_stability_criterion(
    dL_dt: np.ndarray,
    threshold: float = 0.0,
    required_fraction: float = 0.6
) -> Tuple[bool, dict]:
    """
    Test Criterion 2: Convergent dynamics (negative dL/dt).
    
    For a dissipative structure, the system should exhibit convergent
    dynamics toward its attractor for the majority of the time.
    
    Parameters:
    -----------
    dL_dt : np.ndarray
        Time derivative of Lyapunov functional
    threshold : float, default=0.0
        Threshold for convergence (dL/dt < threshold)
    required_fraction : float, default=0.6
        Minimum fraction of time that must be convergent (60% default)
    
    Returns:
    --------
    tuple (bool, dict)
        - bool: True if convergent fraction >= required_fraction
        - dict: Details of convergence analysis
    """
    dL = np.asarray(dL_dt, dtype=float)
    
    # Count convergent periods
    is_convergent = dL < threshold
    convergent_fraction = np.mean(is_convergent)
    
    # Also check the trend
    if len(dL) > 1:
        trend_slope = np.polyfit(np.arange(len(dL)), dL, 1)[0]
    else:
        trend_slope = 0.0
    
    satisfied = convergent_fraction >= required_fraction
    
    details = {
        'convergent_fraction': convergent_fraction,
        'divergent_fraction': 1 - convergent_fraction,
        'mean_dL': np.mean(dL),
        'std_dL': np.std(dL),
        'trend_slope': trend_slope,
        'required_fraction': required_fraction,
        'satisfied': satisfied,
    }
    
    return satisfied, details


def compute_dynamic_order_ratio(
    sigma_dynamic: float,
    S_static: float,
    method: str = 'ratio'
) -> Tuple[float, dict]:
    """
    Compute dynamic order parameter η = σ_dynamic / S_static.
    
    This ratio measures how much of the system's entropy production is
    due to dynamic organization versus static/disordered processes.
    
    High values (η >> 1) indicate strong dissipative structure characteristics.
    
    Parameters:
    -----------
    sigma_dynamic : float
        Dynamic entropy production (from flows and affinities)
    S_static : float
        Static entropy (Boltzmann-like, measuring disorder)
    method : str, default='ratio'
        Method for computation: 'ratio', 'log_ratio', 'normalized'
    
    Returns:
    --------
    tuple (float, dict)
        - float: η value
        - dict: Computation details
    
    Interpretation:
    --------------
    - η < 1: System dominated by static/disordered processes
    - η ≈ 1: Transition regime
    - η > 10: Strong dissipative structure
    - η >> 100: Highly organized dissipative structure
    """
    if S_static <= 0:
        S_static = 1e-10  # Avoid division by zero
    
    if method == 'ratio':
        eta = sigma_dynamic / S_static
    elif method == 'log_ratio':
        eta = np.log10(max(sigma_dynamic, 1e-10) / S_static)
    elif method == 'normalized':
        eta = sigma_dynamic / (S_static + sigma_dynamic)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Classify regime
    if eta < 1:
        regime = 'static_disordered'
    elif eta < 10:
        regime = 'weakly_dissipative'
    elif eta < 100:
        regime = 'dissipative_structure'
    else:
        regime = 'highly_organized'
    
    details = {
        'eta': eta,
        'sigma_dynamic': sigma_dynamic,
        'S_static': S_static,
        'method': method,
        'regime': regime,
    }
    
    return eta, details


def test_dissipative_structure_criteria(
    entropy_production: Union[float, np.ndarray],
    dL_dt: np.ndarray,
    sigma_dynamic: Optional[float] = None,
    S_static: Optional[float] = None,
    entropy_production_tolerance: float = 1e-10,
    lyapunov_convergent_fraction: float = 0.6,
    eta_threshold: float = 10.0
) -> DissipativeStructureCriteria:
    """
    Test whether a system satisfies the criteria for a dissipative structure.
    
    According to Prigogine's theory, dissipative structures must satisfy:
    1. Non-negative internal entropy production (Second Law)
    2. Convergent stability dynamics (dL/dt < 0 most of the time)
    3. Dynamic organization dominates static disorder (η > threshold)
    
    Parameters:
    -----------
    entropy_production : float or np.ndarray
        Internal entropy production σ (must be >= 0)
    dL_dt : np.ndarray
        Time derivative of Lyapunov functional
    sigma_dynamic : float, optional
        Dynamic entropy production component
    S_static : float, optional
        Static entropy component
    entropy_production_tolerance : float, default=1e-10
        Tolerance for entropy production positivity test
    lyapunov_convergent_fraction : float, default=0.6
        Required fraction of convergent time periods
    eta_threshold : float, default=10.0
        Minimum η value to qualify as dissipative structure
    
    Returns:
    --------
    DissipativeStructureCriteria
        Comprehensive test results with classification
    
    Example:
    --------
    >>> sigma = np.array([100, 120, 110, 130, 125])  # Entropy production
    >>> dL = np.array([-0.1, -0.05, 0.02, -0.08, -0.03])  # Lyapunov derivative
    >>> sigma_dyn = 500  # Dynamic component
    >>> S_stat = 50  # Static component
    >>> 
    >>> result = test_dissipative_structure_criteria(
    ...     sigma, dL, sigma_dyn, S_stat
    ... )
    >>> print(f"Is dissipative structure: {result.is_dissipative_structure}")
    """
    # Test 1: Entropy production positivity
    ep_satisfied, ep_details = test_entropy_production_criterion(
        entropy_production, entropy_production_tolerance
    )
    
    # Test 2: Lyapunov stability
    lyap_satisfied, lyap_details = test_lyapunov_stability_criterion(
        dL_dt, threshold=0.0, required_fraction=lyapunov_convergent_fraction
    )
    
    # Test 3: Dynamic order ratio (if data provided)
    if sigma_dynamic is not None and S_static is not None:
        eta, eta_details = compute_dynamic_order_ratio(sigma_dynamic, S_static)
        eta_satisfied = eta >= eta_threshold
    else:
        eta = np.nan
        eta_satisfied = True  # Cannot test without data
        eta_details = {'eta': np.nan, 'note': 'Insufficient data for η calculation'}
    
    # Overall classification
    all_criteria = [ep_satisfied, lyap_satisfied, eta_satisfied]
    is_dissipative = all(all_criteria)
    
    # Confidence score based on how clearly criteria are met
    confidence_factors = []
    
    # EP confidence: fraction of positive values
    confidence_factors.append(1.0 - ep_details.get('violation_fraction', 0))
    
    # Lyapunov confidence: fraction convergent
    confidence_factors.append(lyap_details.get('convergent_fraction', 0.5))
    
    # Eta confidence: how far above threshold
    if not np.isnan(eta):
        eta_confidence = min(eta / eta_threshold, 1.0) if eta_threshold > 0 else 0.5
        confidence_factors.append(eta_confidence)
    
    confidence_score = np.mean(confidence_factors)
    
    details = {
        'entropy_production': ep_details,
        'lyapunov_stability': lyap_details,
        'dynamic_order': eta_details,
        'criteria_satisfied': {
            'entropy_production_positive': ep_satisfied,
            'lyapunov_convergent': lyap_satisfied,
            'dynamic_order_sufficient': eta_satisfied,
        },
        'all_criteria_met': is_dissipative,
    }
    
    return DissipativeStructureCriteria(
        is_dissipative_structure=is_dissipative,
        entropy_production_positive=ep_satisfied,
        lyapunov_convergent=lyap_satisfied,
        dynamic_order_ratio=eta,
        confidence_score=confidence_score,
        details=details
    )


def classify_urban_regime(
    sigma_dynamic: Union[float, np.ndarray],
    S_static: Union[float, np.ndarray],
    return_details: bool = False
) -> Union[str, Tuple[str, dict]]:
    """
    Classify urban system regime based on dynamic order ratio.
    
    The ratio η = σ_dynamic / S_static classifies systems into different
    thermodynamic regimes:
    
    Regimes:
    --------
    - Static/Disordered: η < 1
        System behaves like equilibrium thermodynamic system
    - Weakly Dissipative: 1 ≤ η < 10
        Some dissipative characteristics but not organized
    - Dissipative Structure: 10 ≤ η < 100
        Organized non-equilibrium structure
    - Highly Organized: η ≥ 100
        Strong self-organization with clear structural patterns
    
    Parameters:
    -----------
    sigma_dynamic : float or np.ndarray
        Dynamic entropy production (from flows, migration, economic activity)
    S_static : float or np.ndarray
        Static entropy (Boltzmann entropy of spatial distribution)
    return_details : bool, default=False
        If True, return detailed classification info
    
    Returns:
    --------
    str or tuple
        Regime classification, optionally with details dict
    
    Example:
    --------
    >>> # Single classification
    >>> regime = classify_urban_regime(500, 50)
    >>> print(regime)  # 'dissipative_structure'
    
    >>> # Multiple MSAs
    >>> sigma_dyn = np.array([500, 1000, 50, 200])
    >>> S_stat = np.array([50, 200, 100, 20])
    >>> regimes = classify_urban_regime(sigma_dyn, S_stat)
    """
    sigma = np.asarray(sigma_dynamic, dtype=float)
    S = np.asarray(S_static, dtype=float)
    
    # Compute ratio
    S_safe = np.where(S > 0, S, 1e-10)
    eta = sigma / S_safe
    
    # Classify
    def classify_single(e):
        if e < 1:
            return 'static_disordered'
        elif e < 10:
            return 'weakly_dissipative'
        elif e < 100:
            return 'dissipative_structure'
        else:
            return 'highly_organized'
    
    if eta.ndim == 0:
        # Single value
        regime = classify_single(float(eta))
        details = {
            'eta': float(eta),
            'sigma_dynamic': float(sigma),
            'S_static': float(S),
            'regime': regime,
        }
    else:
        # Array
        regime = np.array([classify_single(e) for e in eta])
        details = {
            'eta': eta,
            'sigma_dynamic': sigma,
            'S_static': S,
            'regime': regime,
            'eta_mean': np.mean(eta),
            'eta_std': np.std(eta),
            'regime_counts': pd.Series(regime).value_counts().to_dict(),
        }
    
    if return_details:
        return regime, details
    return regime


def compute_dissipative_efficiency(
    entropy_production: float,
    flow_intensity: float,
    organization_measure: float
) -> dict:
    """
    Compute efficiency metrics for dissipative structure operation.
    
    In dissipative structures, efficiency is measured not by minimizing
    entropy production (as in equilibrium), but by optimizing the ratio
    of organized flows to total dissipation.
    
    Parameters:
    -----------
    entropy_production : float
        Total entropy production σ
    flow_intensity : float
        Total flow magnitude (e.g., total migration)
    organization_measure : float
        Measure of structural organization (0-1 scale)
    
    Returns:
    --------
    dict
        Efficiency metrics:
        - 'dissipative_efficiency': organization / σ
        - 'flow_efficiency': organization / flow_intensity
        - 'structural_ratio': σ / flow_intensity
    """
    sigma = max(entropy_production, 1e-10)
    flow = max(flow_intensity, 1e-10)
    org = np.clip(organization_measure, 0, 1)
    
    metrics = {
        'dissipative_efficiency': org / sigma,  # Organization per unit entropy
        'flow_efficiency': org / flow,  # Organization per unit flow
        'structural_ratio': sigma / flow,  # Entropy per unit flow
        'organization_index': org,
        'total_entropy_production': sigma,
        'total_flow_intensity': flow,
    }
    
    return metrics


def analyze_msa_dissipative_structure(
    msa_id: str,
    population_series: np.ndarray,
    flow_matrix_series: List[np.ndarray],
    years: np.ndarray,
    distance_matrix: Optional[np.ndarray] = None
) -> dict:
    """
    Complete analysis of a single MSA's dissipative structure characteristics.
    
    This is a high-level convenience function that combines all analyses
    for a single metropolitan area.
    
    Parameters:
    -----------
    msa_id : str
        Identifier for the MSA
    population_series : np.ndarray, shape (n_years, n_subregions)
        Population time series for subregions within MSA
    flow_matrix_series : list of np.ndarray
        List of flow matrices for each year, shape (n_subregions, n_subregions)
    years : np.ndarray
        Array of years
    distance_matrix : np.ndarray, optional
        Distance matrix between subregions
    
    Returns:
    --------
    dict
        Comprehensive analysis results
    """
    from .entropy_production import compute_entropy_production, equilibrium_gravity_model
    from .lyapunov_analysis import compute_stability_metrics
    
    n_years = len(years)
    
    # 1. Entropy production analysis
    entropy_productions = []
    for t in range(n_years):
        pops = population_series[t]
        flows = flow_matrix_series[t]
        
        if distance_matrix is not None:
            p_eq = equilibrium_gravity_model(distance_matrix, pops)
        else:
            p_eq = None
        
        sigma = compute_entropy_production(flows, pops, p_eq)
        entropy_productions.append(sigma)
    
    entropy_productions = np.array(entropy_productions)
    
    # 2. Stability analysis
    stability = compute_stability_metrics(
        population_series, years, attractor_method='hp_filter'
    )
    
    # 3. Classify regime
    # Estimate static entropy from population distribution variance
    pop_shares = population_series / population_series.sum(axis=1, keepdims=True)
    S_static = -np.sum(pop_shares * np.log(pop_shares + 1e-10), axis=1).mean()
    
    sigma_dynamic = entropy_productions.mean()
    regime, regime_details = classify_urban_regime(
        sigma_dynamic, S_static, return_details=True
    )
    
    # 4. Test dissipative structure criteria
    criteria = test_dissipative_structure_criteria(
        entropy_production=entropy_productions,
        dL_dt=stability['dL_dt'],
        sigma_dynamic=sigma_dynamic,
        S_static=S_static
    )
    
    return {
        'msa_id': msa_id,
        'years': years,
        'entropy_production_series': entropy_productions,
        'total_entropy_production': entropy_productions.sum(),
        'mean_entropy_production': entropy_productions.mean(),
        'lyapunov_series': stability['lyapunov_series'],
        'dL_dt': stability['dL_dt'],
        'stability_ratio': stability['stability_ratio'],
        'regimes': stability['regimes'],
        'trend': stability['trend'],
        'dissipative_criteria': criteria,
        'regime_classification': regime,
        'dynamic_order_ratio': regime_details['eta'],
        'is_dissipative_structure': criteria.is_dissipative_structure,
        'confidence': criteria.confidence_score,
    }


def compare_msas_dissipative_character(
    msa_results: Dict[str, dict]
) -> pd.DataFrame:
    """
    Compare dissipative structure characteristics across multiple MSAs.
    
    Parameters:
    -----------
    msa_results : dict
        Dictionary mapping MSA IDs to results from analyze_msa_dissipative_structure
    
    Returns:
    --------
    pd.DataFrame
        Comparison table with key metrics for each MSA
    """
    comparisons = []
    
    for msa_id, results in msa_results.items():
        comparisons.append({
            'msa_id': msa_id,
            'is_dissipative_structure': results['is_dissipative_structure'],
            'confidence': results['confidence'],
            'regime': results['regime_classification'],
            'eta': results['dynamic_order_ratio'],
            'mean_sigma': results['mean_entropy_production'],
            'total_sigma': results['total_entropy_production'],
            'stability_ratio': results['stability_ratio'],
            'trend': results['trend'],
            'mean_L': np.mean(results['lyapunov_series']),
        })
    
    return pd.DataFrame(comparisons)
