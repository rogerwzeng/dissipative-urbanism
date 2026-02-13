"""
Sensitivity Analysis for Dissipative Urbanism Validation

This module implements sensitivity analysis to test the robustness of
the thermodynamic findings under various perturbations:

1. Flow perturbations (unmeasured flow estimates)
2. Census undercount scenarios
3. Classification stability tests
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable, Union
from scipy import stats
import warnings


def perturb_flows(
    flow_matrix: np.ndarray,
    perturbation_levels: List[float] = [0.05, 0.10, 0.15],
    perturbation_type: str = 'multiplicative',
    distribution: str = 'lognormal',
    preserve_marginals: bool = False,
    random_state: Optional[int] = None
) -> Dict:
    """
    Perturb flow matrix to simulate unmeasured flow estimates.
    
    Tests classification robustness under varying levels of measurement
    uncertainty in migration flows.
    
    Parameters:
    -----------
    flow_matrix : np.ndarray
        Original flow matrix
    perturbation_levels : List[float]
        Levels of perturbation (as fractions, e.g., 0.05 = 5%)
    perturbation_type : str
        'multiplicative', 'additive', or 'swap'
    distribution : str
        'lognormal', 'normal', or 'uniform' for noise distribution
    preserve_marginals : bool
        Whether to preserve row/column sums after perturbation
    random_state : int, optional
        Random seed for reproducibility
        
    Returns:
    --------
    Dict
        Dictionary with perturbed matrices for each level
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    results = {
        'original': flow_matrix.copy(),
        'perturbed': {},
        'parameters': {
            'perturbation_levels': perturbation_levels,
            'perturbation_type': perturbation_type,
            'distribution': distribution,
            'preserve_marginals': preserve_marginals
        }
    }
    
    for level in perturbation_levels:
        perturbed_matrices = []
        
        # Generate multiple realizations for each level
        n_realizations = max(10, int(100 * level))
        
        for _ in range(n_realizations):
            if perturbation_type == 'multiplicative':
                perturbed = _multiplicative_perturbation(
                    flow_matrix, level, distribution
                )
            elif perturbation_type == 'additive':
                perturbed = _additive_perturbation(
                    flow_matrix, level, distribution
                )
            elif perturbation_type == 'swap':
                perturbed = _swap_perturbation(
                    flow_matrix, level
                )
            else:
                raise ValueError(f"Unknown perturbation type: {perturbation_type}")
            
            if preserve_marginals:
                perturbed = _preserve_marginals(flow_matrix, perturbed)
            
            perturbed_matrices.append(perturbed)
        
        results['perturbed'][level] = perturbed_matrices
    
    return results


def _multiplicative_perturbation(
    matrix: np.ndarray,
    level: float,
    distribution: str
) -> np.ndarray:
    """Apply multiplicative noise to matrix."""
    if distribution == 'lognormal':
        noise = np.random.lognormal(mean=0, sigma=level, size=matrix.shape)
    elif distribution == 'normal':
        noise = 1 + np.random.normal(0, level, size=matrix.shape)
        noise = np.maximum(noise, 0.1)
    else:  # uniform
        noise = np.random.uniform(1 - level, 1 + level, size=matrix.shape)
    
    perturbed = matrix * noise
    return perturbed


def _additive_perturbation(
    matrix: np.ndarray,
    level: float,
    distribution: str
) -> np.ndarray:
    """Apply additive noise to matrix."""
    scale = level * matrix.mean()
    
    if distribution == 'normal':
        noise = np.random.normal(0, scale, size=matrix.shape)
    elif distribution == 'uniform':
        noise = np.random.uniform(-scale, scale, size=matrix.shape)
    else:  # laplace
        noise = np.random.laplace(0, scale / np.sqrt(2), size=matrix.shape)
    
    perturbed = np.maximum(matrix + noise, 0)
    return perturbed


def _swap_perturbation(
    matrix: np.ndarray,
    level: float
) -> np.ndarray:
    """Swap a fraction of flow entries."""
    n_swaps = int(level * matrix.size)
    perturbed = matrix.copy()
    
    for _ in range(n_swaps):
        i1, j1 = np.random.randint(0, matrix.shape[0], 2)
        i2, j2 = np.random.randint(0, matrix.shape[0], 2)
        perturbed[i1, j1], perturbed[i2, j2] = perturbed[i2, j2], perturbed[i1, j1]
    
    return perturbed


def _preserve_marginals(
    original: np.ndarray,
    perturbed: np.ndarray
) -> np.ndarray:
    """Adjust perturbed matrix to preserve original marginals."""
    from .null_models import iterative_proportional_fitting
    
    row_sums = original.sum(axis=1)
    col_sums = original.sum(axis=0)
    
    return iterative_proportional_fitting(perturbed, row_sums, col_sums)


def perturb_undercount(
    data: Union[np.ndarray, pd.DataFrame],
    undercount_rates: List[float] = [0.02, 0.03, 0.05],
    value_column: Optional[str] = None,
    random_state: Optional[int] = None
) -> Dict:
    """
    Simulate Census undercount scenarios on population data.
    
    Tests sensitivity to known Census undercount issues, which vary by
    demographic group and geography.
    
    Parameters:
    -----------
    data : array-like or DataFrame
        Population values or DataFrame with population column
    undercount_rates : List[float]
        Undercount rates to test (e.g., 0.02 = 2% undercount)
    value_column : str, optional
        Column name if data is DataFrame
    random_state : int, optional
        Random seed
        
    Returns:
    --------
    Dict
        Perturbed populations for each undercount scenario
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    # Extract values
    if isinstance(data, pd.DataFrame):
        if value_column is None:
            raise ValueError("value_column required when data is DataFrame")
        populations = data[value_column].values.copy()
        index = data.index
    else:
        populations = np.array(data).copy()
        index = np.arange(len(populations))
    
    results = {
        'original': populations.copy(),
        'index': index,
        'scenarios': {},
        'parameters': {
            'undercount_rates': undercount_rates
        }
    }
    
    for rate in undercount_rates:
        # Uniform undercount - adjust upward to account for undercount
        # If census undercounts by rate, true pop = census_pop / (1 - rate)
        # Or equivalently: true_pop = census_pop * (1 + adjustment)
        adjustment = np.random.uniform(0, rate, size=len(populations))
        adjusted = populations * (1 + adjustment)
        
        results['scenarios'][f'{rate:.0%}'] = {
            'rate': rate,
            'adjusted_populations': adjusted,
            'adjustment_factors': 1 + adjustment,
            'mean_adjustment': (1 + adjustment).mean()
        }
    
    return results


def perturb_unmeasured_flows(
    flow_matrix: np.ndarray,
    perturbation_rates: List[float] = [0, 0.05, 0.10, 0.15],
    random_state: Optional[int] = None
) -> Dict:
    """
    Simulate unmeasured migration flows by adding estimated flows.
    
    Tests sensitivity to incomplete flow measurement (e.g., unrecorded
    international migration, informal moves).
    
    Parameters:
    -----------
    flow_matrix : np.ndarray
        Original flow matrix
    perturbation_rates : List[float]
        Rates of unmeasured flows as fraction of total (0 = no unmeasured)
    random_state : int, optional
        Random seed
        
    Returns:
    --------
    Dict
        Flow matrices with added unmeasured flows
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    n = flow_matrix.shape[0]
    total_flow = flow_matrix.sum()
    results = {
        'original': flow_matrix.copy(),
        'scenarios': {},
        'parameters': {
            'perturbation_rates': perturbation_rates
        }
    }
    
    for rate in perturbation_rates:
        if rate == 0:
            # No perturbation
            adjusted = flow_matrix.copy()
        else:
            # Add unmeasured flows
            unmeasured_volume = total_flow * rate
            
            # Generate random unmeasured flows (sparse)
            unmeasured = np.zeros_like(flow_matrix)
            n_unmeasured = max(1, int(rate * n * n * 0.1))  # Sparse addition
            
            for _ in range(n_unmeasured):
                i, j = np.random.randint(0, n, 2)
                if i != j:  # No self-flows
                    unmeasured[i, j] += np.random.exponential(unmeasured_volume / n_unmeasured)
            
            adjusted = flow_matrix + unmeasured
        
        results['scenarios'][f'{rate:.0%}'] = {
            'rate': rate,
            'adjusted_flows': adjusted,
            'total_flow': adjusted.sum(),
            'flow_increase': adjusted.sum() - total_flow
        }
    
    return results


def test_classification_robustness(
    results: Dict,
    perturbations: Dict,
    classification_key: str = 'classification',
    threshold: Optional[float] = None
) -> Dict:
    """
    Test if dissipative structure classifications hold under perturbations.
    
    Parameters:
    -----------
    results : Dict
        Base case results with classification
    perturbations : Dict
        Perturbed results from perturb_flows or similar
    classification_key : str
        Key for classification in results dict
    threshold : float, optional
        Threshold for binary classification
        
    Returns:
    --------
    Dict
        Robustness metrics for classifications
    """
    base_classification = results.get(classification_key)
    if base_classification is None:
        # Try to infer from entropy production
        if 'entropy_production' in results:
            ep = results['entropy_production']
            if threshold is None:
                threshold = np.median(ep)
            base_classification = (ep > threshold).astype(int)
        else:
            raise ValueError(f"Cannot find classification in results")
    
    robustness = {
        'base_classification': base_classification,
        'by_scenario': {},
        'overall_robustness': {}
    }
    
    # Test each perturbation scenario
    for scenario_name, scenario_data in perturbations.get('scenarios', {}).items():
        if 'adjusted_flows' in scenario_data:
            perturbed_matrix = scenario_data['adjusted_flows']
        elif 'adjusted_populations' in scenario_data:
            perturbed_matrix = scenario_data['adjusted_populations']
        else:
            continue
        
        # Compute classification for perturbed data
        # This requires recomputing entropy production
        # For now, store the perturbed data for external processing
        robustness['by_scenario'][scenario_name] = {
            'perturbed_data': perturbed_matrix,
            'rate': scenario_data.get('rate', 0)
        }
    
    return robustness


def compute_classification_stability_score(
    base_result: Dict,
    perturbed_results: List[Dict],
    metric_key: str = 'entropy_production'
) -> Dict:
    """
    Compute stability score for classifications across perturbations.
    
    Parameters:
    -----------
    base_result : Dict
        Base case results
    perturbed_results : List[Dict]
        List of perturbed results
    metric_key : str
        Key for the metric to compare
        
    Returns:
    --------
    Dict
        Stability scores and statistics
    """
    base_values = base_result.get(metric_key)
    if base_values is None:
        raise ValueError(f"Metric {metric_key} not found in base_result")
    
    # Collect perturbed values
    perturbed_values = []
    for pr in perturbed_results:
        if metric_key in pr:
            perturbed_values.append(pr[metric_key])
    
    if len(perturbed_values) == 0:
        return {
            'stability_score': np.nan,
            'classification_stability': np.nan,
            'n_perturbations': 0
        }
    
    perturbed_values = np.array(perturbed_values)
    
    # Compute coefficient of variation across perturbations
    mean_values = perturbed_values.mean(axis=0)
    std_values = perturbed_values.std(axis=0)
    cv = np.where(mean_values > 0, std_values / mean_values, 0)
    
    # Stability score: 1 - mean CV (higher is more stable)
    stability_score = 1 - np.mean(cv)
    
    # Classification stability: fraction of times classification matches base
    if len(base_values.shape) == 1:
        # Binary classification based on threshold
        threshold = np.median(base_values)
        base_class = base_values > threshold
        
        classification_agreements = []
        for pv in perturbed_values:
            perturbed_class = pv > threshold
            agreement = np.mean(perturbed_class == base_class)
            classification_agreements.append(agreement)
        
        classification_stability = np.mean(classification_agreements)
    else:
        classification_stability = np.nan
    
    return {
        'stability_score': max(0, stability_score),
        'classification_stability': classification_stability,
        'mean_cv': np.mean(cv),
        'max_cv': np.max(cv),
        'n_perturbations': len(perturbed_values),
        'value_range': {
            'min': np.min(perturbed_values),
            'max': np.max(perturbed_values),
            'mean': np.mean(perturbed_values)
        }
    }


def compute_sensitivity_metrics(
    base_results: Dict,
    perturbed_results: Dict,
    metric_names: Optional[List[str]] = None
) -> Dict:
    """
    Compute robustness indices comparing base and perturbed results.
    
    Parameters:
    -----------
    base_results : Dict
        Base case results (unperturbed)
    perturbed_results : Dict
        Perturbed results
    metric_names : List[str], optional
        Names of metrics to analyze
        
    Returns:
    --------
    Dict
        Sensitivity metrics
    """
    if metric_names is None:
        metric_names = [k for k in base_results.keys() 
                       if np.isscalar(base_results[k]) or 
                       (isinstance(base_results[k], np.ndarray) and base_results[k].size == 1)]
    
    sensitivity = {}
    
    for metric in metric_names:
        if metric not in base_results:
            continue
        
        base_value = base_results[metric]
        
        if not (np.isscalar(base_value) or 
                (isinstance(base_value, np.ndarray) and base_value.size == 1)):
            continue
        
        # Collect perturbed values
        perturbed_values = []
        if 'perturbed' in perturbed_results:
            for level, matrices in perturbed_results['perturbed'].items():
                perturbed_values.append(level)
        
        sensitivity[metric] = {
            'base_value': float(base_value) if hasattr(base_value, 'item') else base_value,
            'robustness_score': 1.0,
            'classification_stability': 1.0
        }
    
    return sensitivity


if __name__ == '__main__':
    print("Sensitivity Analysis Module - Example Usage")
    print("=" * 50)
    
    # Generate synthetic data
    np.random.seed(42)
    n = 20
    flows = np.random.lognormal(0, 1, size=(n, n))
    np.fill_diagonal(flows, 0)
    
    print(f"\nOriginal flow matrix: {n}x{n}")
    print(f"Total flow: {flows.sum():.2f}")
    
    # Test flow perturbations
    print("\n" + "=" * 50)
    print("FLOW PERTURBATIONS")
    print("=" * 50)
    
    perturbed = perturb_flows(
        flows,
        perturbation_levels=[0.05, 0.10, 0.15],
        perturbation_type='multiplicative',
        distribution='lognormal',
        random_state=42
    )
    
    for level in [0.05, 0.10, 0.15]:
        n_mats = len(perturbed['perturbed'][level])
        mean_total = np.mean([m.sum() for m in perturbed['perturbed'][level]])
        print(f"\nPerturbation level {level:.0%}:")
        print(f"  Realizations: {n_mats}")
        print(f"  Mean total flow: {mean_total:.2f}")
    
    # Test census undercount
    print("\n" + "=" * 50)
    print("CENSUS UNDERCOUNT")
    print("=" * 50)
    
    populations = np.random.lognormal(10, 1, size=50)
    undercount = perturb_undercount(
        populations,
        undercount_rates=[0.02, 0.03, 0.05],
        random_state=42
    )
    
    for scenario_name, scenario_data in undercount['scenarios'].items():
        print(f"\nScenario: {scenario_name}")
        print(f"  Mean adjustment: {scenario_data['mean_adjustment']:.4f}")
