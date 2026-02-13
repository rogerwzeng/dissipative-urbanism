"""
Spatial Validation for Dissipative Urbanism

This module provides tools for testing spatial patterns of entropy production,
controlling for spatial autocorrelation and distinguishing true urban patterns
from random spatial distributions.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from typing import Dict, List, Tuple, Optional, Union
import warnings


def create_spatial_weights_matrix(
    locations: Union[np.ndarray, pd.DataFrame],
    method: str = 'knn',
    k: int = 5,
    threshold: Optional[float] = None,
    coords_cols: Optional[List[str]] = None,
    binary: bool = True,
    row_standardized: bool = True
) -> np.ndarray:
    """
    Create spatial weights matrix for spatial autocorrelation tests.
    
    Parameters:
    -----------
    locations : np.ndarray or pd.DataFrame
        Location coordinates (n x 2 for lat/lon) or DataFrame with coordinates
    method : str
        'knn' for k-nearest neighbors, 'distance' for distance threshold
    k : int
        Number of nearest neighbors (for knn method)
    threshold : float, optional
        Distance threshold (for distance method)
    coords_cols : List[str], optional
        Column names for coordinates if locations is DataFrame
    binary : bool
        If True, weights are 0/1; if False, distance-decay weights
    row_standardized : bool
        If True, rows sum to 1
        
    Returns:
    --------
    np.ndarray
        Spatial weights matrix (n x n)
    """
    # Extract coordinates
    if isinstance(locations, pd.DataFrame):
        if coords_cols is None:
            coords_cols = ['latitude', 'longitude']
        coords = locations[coords_cols].values
    else:
        coords = np.array(locations)
    
    n = len(coords)
    weights = np.zeros((n, n))
    
    if method == 'knn':
        distances = cdist(coords, coords, metric='euclidean')
        
        for i in range(n):
            nearest = np.argsort(distances[i])[1:k+1]
            if binary:
                weights[i, nearest] = 1.0
            else:
                dists = distances[i, nearest]
                weights[i, nearest] = 1.0 / np.maximum(dists, 1e-10)
    
    elif method == 'distance':
        if threshold is None:
            distances = cdist(coords, coords, metric='euclidean')
            kth_distances = np.sort(distances, axis=1)[:, k+1]
            threshold = np.mean(kth_distances)
        
        distances = cdist(coords, coords, metric='euclidean')
        mask = (distances <= threshold) & (distances > 0)
        
        if binary:
            weights[mask] = 1.0
        else:
            weights[mask] = 1.0 / np.maximum(distances[mask], 1e-10)
    
    # Row standardization
    if row_standardized:
        row_sums = weights.sum(axis=1)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        weights = weights / row_sums[:, np.newaxis]
    
    # Make symmetric
    weights = (weights + weights.T) / 2
    
    return weights


def compute_moran_i(
    values: np.ndarray,
    distance_matrix: Optional[np.ndarray] = None,
    spatial_weights: Optional[np.ndarray] = None,
    permutations: int = 999,
    random_state: Optional[int] = None
) -> Dict:
    """
    Compute Moran's I statistic for spatial autocorrelation.
    
    Moran's I tests whether values are randomly distributed in space,
    clustered, or dispersed.
    
    I = (n/W) * Σ_i Σ_j w_ij (x_i - x̄)(x_j - x̄) / Σ_i (x_i - x̄)²
    
    Parameters:
    -----------
    values : np.ndarray
        Values at each location (n,)
    distance_matrix : np.ndarray, optional
        Distance matrix (n x n) - will be converted to weights
    spatial_weights : np.ndarray, optional
        Spatial weights matrix (n x n) - takes precedence over distance_matrix
    permutations : int
        Number of permutations for significance test
    random_state : int, optional
        Random seed
        
    Returns:
    --------
    Dict
        Moran's I results:
        - 'I': Moran's I statistic
        - 'expected_I': Expected value under null
        - 'z_score': Z-score
        - 'p_value': P-value (two-sided)
        - 'conclusion': Interpretation
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    # Create weights from distance matrix if needed
    if spatial_weights is None:
        if distance_matrix is None:
            raise ValueError("Either spatial_weights or distance_matrix must be provided")
        # Convert distances to weights (inverse distance)
        spatial_weights = 1.0 / np.maximum(distance_matrix, 1e-10)
        np.fill_diagonal(spatial_weights, 0)
        # Row standardize
        row_sums = spatial_weights.sum(axis=1)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        spatial_weights = spatial_weights / row_sums[:, np.newaxis]
    
    n = len(values)
    
    # Remove mean
    z = values - np.mean(values)
    
    # Sum of weights
    W = spatial_weights.sum()
    
    if W == 0:
        raise ValueError("Spatial weights matrix has zero sum")
    
    # Compute Moran's I
    numerator = np.sum(spatial_weights * np.outer(z, z))
    denominator = np.sum(z ** 2)
    
    if denominator == 0:
        raise ValueError("Values have zero variance")
    
    I = (n / W) * (numerator / denominator)
    
    # Expected value under null
    expected_I = -1.0 / (n - 1)
    
    # Variance under null (simplified)
    S1 = 0.5 * np.sum((spatial_weights + spatial_weights.T) ** 2)
    S0 = W
    
    var_I = (n * S1 - 2 * n * S0 + 3 * S0 ** 2) / (S0 ** 2 * (n ** 2 - 1))
    
    # Z-score
    z_score = (I - expected_I) / np.sqrt(var_I)
    
    # Two-sided p-value
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
    
    # Permutation test
    if permutations > 0:
        I_permutations = np.zeros(permutations)
        for i in range(permutations):
            z_perm = np.random.permutation(z)
            num_perm = np.sum(spatial_weights * np.outer(z_perm, z_perm))
            den_perm = np.sum(z_perm ** 2)
            I_permutations[i] = (n / W) * (num_perm / den_perm)
        
        p_sim = np.mean(np.abs(I_permutations - expected_I) >= np.abs(I - expected_I))
    else:
        p_sim = np.nan
    
    # Interpretation
    if I > expected_I and p_value < 0.05:
        conclusion = 'significant_positive_autocorrelation'
        interpretation = 'Values are spatially clustered'
    elif I < expected_I and p_value < 0.05:
        conclusion = 'significant_negative_autocorrelation'
        interpretation = 'Values are spatially dispersed'
    else:
        conclusion = 'no_significant_autocorrelation'
        interpretation = 'Values are randomly distributed in space'
    
    return {
        'I': float(I),
        'expected_I': float(expected_I),
        'variance': float(var_I),
        'z_score': float(z_score),
        'p_value': float(p_value),
        'p_sim': float(p_sim),
        'conclusion': conclusion,
        'interpretation': interpretation,
        'spatial_pattern': 'clustered' if I > expected_I else 'dispersed',
        'significance': bool(p_value < 0.05)
    }


def spatial_regression(
    y: np.ndarray,
    X: np.ndarray,
    spatial_weights: np.ndarray,
    include_spatial_lag: bool = True
) -> Dict:
    """
    Spatial regression to control for spatial autocorrelation.
    
    Uses spatial lag model: y = ρ*Wy + Xβ + ε
    
    Parameters:
    -----------
    y : np.ndarray
        Dependent variable (n,)
    X : np.ndarray
        Independent variables (n x p)
    spatial_weights : np.ndarray
        Spatial weights matrix (n x n)
    include_spatial_lag : bool
        Whether to include spatial lag of y (ρ*Wy)
        
    Returns:
    --------
    Dict
        Spatial regression results:
        - 'coefficients': Regression coefficients
        - 'spatial_rho': Spatial autoregressive coefficient
        - 'r2': R-squared
        - 'residuals': Model residuals
    """
    from scipy.linalg import lstsq
    
    n = len(y)
    X = np.atleast_2d(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    
    # Compute spatial lag of y
    Wy = spatial_weights @ y
    
    if include_spatial_lag:
        # Augment X with spatial lag
        X_aug = np.column_stack([Wy, X, np.ones(n)])
    else:
        X_aug = np.column_stack([X, np.ones(n)])
    
    # OLS solution using least squares
    try:
        beta, residuals, rank, s = lstsq(X_aug, y)
        
        # Predictions
        y_pred = X_aug @ beta
        residuals = y - y_pred
        
        # R-squared
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        if include_spatial_lag:
            spatial_rho = beta[0]
            coefficients = beta[1:-1]  # Exclude intercept
            intercept = beta[-1]
        else:
            spatial_rho = 0
            coefficients = beta[:-1]
            intercept = beta[-1]
        
        return {
            'coefficients': coefficients,
            'intercept': intercept,
            'spatial_rho': float(spatial_rho),
            'r2': float(r_squared),
            'residuals': residuals,
            'fitted_values': y_pred,
            'spatial_dependence': bool(abs(spatial_rho) > 0.1),
            'interpretation': (
                'Strong spatial dependence' if abs(spatial_rho) > 0.5 else
                'Moderate spatial dependence' if abs(spatial_rho) > 0.1 else
                'Weak spatial dependence'
            )
        }
    except Exception as e:
        return {
            'coefficients': np.nan,
            'intercept': np.nan,
            'spatial_rho': np.nan,
            'r2': np.nan,
            'residuals': np.nan,
            'fitted_values': np.nan,
            'spatial_dependence': False,
            'interpretation': f'Model failed: {str(e)}'
        }


def control_for_spatial_autocorrelation(
    entropy_production: np.ndarray,
    coordinates: np.ndarray,
    covariates: Optional[np.ndarray] = None,
    method: str = 'knn',
    k: int = 5
) -> Dict:
    """
    Control for spatial autocorrelation in entropy production analysis.
    
    Tests if entropy production patterns remain significant after accounting
    for spatial structure.
    
    Parameters:
    -----------
    entropy_production : np.ndarray
        Entropy production values at each location
    coordinates : np.ndarray
        Coordinates (n x 2 for lat/lon)
    covariates : np.ndarray, optional
        Additional covariates to control for
    method : str
        Method for creating spatial weights ('knn' or 'distance')
    k : int
        Number of neighbors for knn
        
    Returns:
    --------
    Dict
        Results after controlling for spatial autocorrelation:
        - 'morans_i': Moran's I on raw values
        - 'morans_i_residuals': Moran's I on residuals
        - 'spatial_regression': Spatial regression results
        - 'conclusion': Whether patterns are robust to spatial controls
    """
    # Create spatial weights
    spatial_weights = create_spatial_weights_matrix(
        coordinates, method=method, k=k, binary=True, row_standardized=True
    )
    
    # Compute Moran's I on raw values
    morans_raw = compute_moran_i(
        entropy_production, 
        spatial_weights=spatial_weights,
        permutations=999
    )
    
    # Prepare covariates
    if covariates is None:
        X = np.ones((len(entropy_production), 1))
    else:
        covariates = np.atleast_2d(covariates)
        if covariates.ndim == 1:
            covariates = covariates.reshape(-1, 1)
        X = covariates
    
    # Run spatial regression
    spatial_reg = spatial_regression(
        entropy_production, X, spatial_weights, include_spatial_lag=True
    )
    
    # Compute Moran's I on residuals
    residuals = spatial_reg.get('residuals', np.zeros_like(entropy_production))
    if residuals is not None and len(residuals) > 0:
        morans_residuals = compute_moran_i(
            residuals,
            spatial_weights=spatial_weights,
            permutations=999
        )
    else:
        morans_residuals = {
            'I': np.nan, 'p_value': np.nan, 'conclusion': 'failed'
        }
    
    # Determine if patterns are robust
    raw_significant = morans_raw.get('significance', False)
    residual_significant = morans_residuals.get('significance', False)
    spatial_dependence = spatial_reg.get('spatial_dependence', False)
    
    if raw_significant and not residual_significant:
        conclusion = "Patterns explained by spatial structure alone"
        robust = False
    elif raw_significant and residual_significant:
        conclusion = "Patterns robust to spatial controls (true urban phenomenon)"
        robust = True
    elif not raw_significant:
        conclusion = "No significant spatial patterns detected"
        robust = False
    else:
        conclusion = "Inconclusive"
        robust = False
    
    return {
        'morans_i_raw': morans_raw,
        'morans_i_residuals': morans_residuals,
        'spatial_regression': spatial_reg,
        'spatial_weights': spatial_weights,
        'conclusion': conclusion,
        'is_robust': robust,
        'coordinates': coordinates
    }


if __name__ == '__main__':
    print("Spatial Validation Module - Example Usage")
    print("=" * 50)
    
    np.random.seed(42)
    
    # Generate synthetic spatial data
    n = 50
    coords = np.random.rand(n, 2) * 100
    
    # Create clustered entropy production
    center = np.array([50, 50])
    distances_to_center = np.linalg.norm(coords - center, axis=1)
    entropy_production = 10 - 0.08 * distances_to_center + np.random.normal(0, 1, n)
    entropy_production = np.maximum(entropy_production, 0)
    
    print(f"\nGenerated {n} locations")
    print(f"Entropy production range: [{entropy_production.min():.2f}, {entropy_production.max():.2f}]")
    
    # Test spatial autocorrelation
    print("\n" + "=" * 50)
    print("SPATIAL AUTOCORRELATION TEST")
    print("=" * 50)
    
    results = control_for_spatial_autocorrelation(
        entropy_production,
        coords,
        method='knn',
        k=5
    )
    
    print(f"\nMoran's I (raw): {results['morans_i_raw']['I']:.4f}")
    print(f"P-value (raw): {results['morans_i_raw']['p_value']:.4f}")
    print(f"Conclusion (raw): {results['morans_i_raw']['conclusion']}")
    
    print(f"\nMoran's I (residuals): {results['morans_i_residuals']['I']:.4f}")
    print(f"P-value (residuals): {results['morans_i_residuals']['p_value']:.4f}")
    
    print(f"\nSpatial regression R²: {results['spatial_regression']['r2']:.4f}")
    print(f"Spatial rho: {results['spatial_regression']['spatial_rho']:.4f}")
    
    print(f"\nConclusion: {results['conclusion']}")
    print(f"Is robust: {results['is_robust']}")
