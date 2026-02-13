"""
Lyapunov Functional Analysis for Urban Stability

This module implements Lyapunov functional calculations to analyze the
stability and convergence properties of urban population dynamics.

Mathematical Formalism:
----------------------
Lyapunov Functional (measure of deviation from attractor):
    L(t) = (1/2) * Σ_i [(N_i(t) - N_i*) / N_i*]^2

where:
    - N_i(t) = population of region i at time t
    - N_i* = attractor state (long-term equilibrium/trend)

Stability Interpretation:
    - dL/dt < 0: System converging to attractor (dissipative)
    - dL/dt > 0: System diverging from attractor (pre-bifurcation)
    - dL/dt = 0: System on attractor (steady state)

References:
- Prigogine, I. & Lefever, R. (1968). Symmetry Breaking Instabilities
- Nicolis, G. & Prigogine, I. (1977). Self-Organization in Nonequilibrium Systems
"""

import numpy as np
import pandas as pd
from typing import Union, Optional, Tuple, Literal
import warnings

try:
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import savgol_filter
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    gaussian_filter1d = None
    savgol_filter = None


def estimate_attractor_hp_filter(
    population_series: np.ndarray,
    lambda_param: float = 1600
) -> np.ndarray:
    """
    Estimate attractor using Hodrick-Prescott filter.
    
    The HP filter decomposes the time series into trend (attractor) and
    cyclical components. Lambda parameter controls smoothness.
    
    Parameters:
    -----------
    population_series : np.ndarray, shape (n_years, n_regions)
        Population time series (years as rows, regions as columns)
    lambda_param : float, default=1600
        Smoothing parameter. Higher values = smoother trend.
        Standard values: 100 (annual), 1600 (quarterly), 14400 (monthly)
        For multi-decade urban data, try 100-400.
    
    Returns:
    --------
    np.ndarray, shape (n_years, n_regions)
        Estimated attractor N_i*(t) for each region and year
    """
    try:
        from statsmodels.tsa.filters.hp_filter import hpfilter
    except ImportError:
        # Fallback implementation
        return _hp_filter_fallback(population_series, lambda_param)
    
    population_series = np.asarray(population_series, dtype=float)
    
    if population_series.ndim == 1:
        # Single region
        trend, _ = hpfilter(population_series, lambda_param)
        return trend
    else:
        # Multiple regions
        n_years, n_regions = population_series.shape
        attractor = np.zeros_like(population_series)
        for i in range(n_regions):
            trend, _ = hpfilter(population_series[:, i], lambda_param)
            attractor[:, i] = trend
        return attractor


def _hp_filter_fallback(x: np.ndarray, lambda_param: float) -> np.ndarray:
    """
    Fallback HP filter implementation using matrix operations.
    """
    n = len(x)
    if n < 3:
        return x.copy()
    
    # Build second difference matrix
    I = np.eye(n)
    D2 = np.diff(I, n=2, axis=0)
    
    # Solve (I + lambda*D2'D2)trend = x
    A = I + lambda_param * (D2.T @ D2)
    trend = np.linalg.solve(A, x)
    
    return trend


def estimate_attractor_trend(
    population_series: np.ndarray,
    trend_degree: int = 2
) -> np.ndarray:
    """
    Estimate attractor using polynomial trend fitting.
    
    Fits a polynomial of specified degree to the population time series
    to capture long-term structural trends.
    
    Parameters:
    -----------
    population_series : np.ndarray, shape (n_years,) or (n_years, n_regions)
        Population time series
    trend_degree : int, default=2
        Degree of polynomial trend (1=linear, 2=quadratic, etc.)
    
    Returns:
    --------
    np.ndarray
        Estimated attractor N_i*(t)
    """
    population_series = np.asarray(population_series, dtype=float)
    is_1d = population_series.ndim == 1
    
    if is_1d:
        population_series = population_series.reshape(-1, 1)
    
    n_years, n_regions = population_series.shape
    years = np.arange(n_years)
    
    attractor = np.zeros_like(population_series)
    
    for i in range(n_regions):
        # Fit polynomial trend
        coeffs = np.polyfit(years, population_series[:, i], trend_degree)
        p = np.poly1d(coeffs)
        attractor[:, i] = p(years)
    
    if is_1d:
        return attractor.flatten()
    return attractor


def estimate_attractor_moving_average(
    population_series: np.ndarray,
    window: int = 5
) -> np.ndarray:
    """
    Estimate attractor using centered moving average.
    
    Simple robust method that captures medium-term trends.
    
    Parameters:
    -----------
    population_series : np.ndarray
        Population time series
    window : int, default=5
        Window size for moving average (must be odd)
    
    Returns:
    --------
    np.ndarray
        Smoothed attractor estimate
    """
    if window % 2 == 0:
        window += 1  # Make odd
    
    population_series = np.asarray(population_series, dtype=float)
    
    if population_series.ndim == 1:
        return np.convolve(
            population_series, 
            np.ones(window)/window, 
            mode='same'
        )
    else:
        n_years, n_regions = population_series.shape
        attractor = np.zeros_like(population_series)
        for i in range(n_regions):
            attractor[:, i] = np.convolve(
                population_series[:, i],
                np.ones(window)/window,
                mode='same'
            )
        return attractor


def estimate_attractor(
    population_series: np.ndarray,
    method: Literal['hp_filter', 'trend', 'moving_average'] = 'hp_filter',
    **kwargs
) -> np.ndarray:
    """
    Estimate the attractor state N_i* for urban population dynamics.
    
    The attractor represents the long-term equilibrium or trend that the
    system is converging toward (or diverging from).
    
    Parameters:
    -----------
    population_series : np.ndarray
        Population time series. Shape (n_years,) for single region or
        (n_years, n_regions) for multiple regions.
    method : str, default='hp_filter'
        Method for attractor estimation:
        - 'hp_filter': Hodrick-Prescott filter (smooth trend)
        - 'trend': Polynomial trend fitting
        - 'moving_average': Centered moving average
    **kwargs
        Additional parameters passed to specific method:
        - hp_filter: lambda_param (default: 1600)
        - trend: trend_degree (default: 2)
        - moving_average: window (default: 5)
    
    Returns:
    --------
    np.ndarray
        Estimated attractor with same shape as input
    
    Example:
    --------
    >>> # Single MSA with 24 years of data
    >>> pops = np.array([1e6 * (1.01 ** i) + 1e5 * np.sin(i/3) for i in range(24)])
    >>> attractor = estimate_attractor(pops, method='trend', trend_degree=2)
    
    >>> # Multiple MSAs
    >>> pops_matrix = np.random.rand(24, 100) * 1e6  # 24 years, 100 MSAs
    >>> attractors = estimate_attractor(pops_matrix, method='hp_filter', lambda_param=100)
    """
    if method == 'hp_filter':
        lambda_param = kwargs.get('lambda_param', 1600)
        return estimate_attractor_hp_filter(population_series, lambda_param)
    elif method == 'trend':
        trend_degree = kwargs.get('trend_degree', 2)
        return estimate_attractor_trend(population_series, trend_degree)
    elif method == 'moving_average':
        window = kwargs.get('window', 5)
        return estimate_attractor_moving_average(population_series, window)
    else:
        raise ValueError(f"Unknown method: {method}")


def compute_lyapunov_functional(
    population_series: np.ndarray,
    attractor: Optional[np.ndarray] = None,
    attractor_method: str = 'hp_filter',
    epsilon: float = 1.0,
    **kwargs
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Calculate Lyapunov functional L(t) measuring deviation from attractor.
    
    Formula:
        L(t) = (1/2) * Σ_i [(N_i(t) - N_i*(t)) / N_i*(t)]^2
    
    This measures the normalized squared deviation of the system from its
    attractor state. Small values indicate the system is near equilibrium.
    
    Parameters:
    -----------
    population_series : np.ndarray
        Population time series. Shape (n_years,) or (n_years, n_regions).
    attractor : np.ndarray, optional
        Pre-computed attractor. If None, will be estimated using attractor_method.
    attractor_method : str, default='hp_filter'
        Method for attractor estimation if attractor is not provided.
    epsilon : float, default=1.0
        Small constant to avoid division by zero in normalization.
    **kwargs
        Parameters passed to estimate_attractor.
    
    Returns:
    --------
    np.ndarray or tuple
        If return_attractor=False: L(t) time series, shape (n_years,)
        If return_attractor=True: (L(t), attractor)
    
    Interpretation:
    --------------
    - L(t) ≈ 0: System near attractor (equilibrium-like)
    - L(t) increasing: System diverging (instability building)
    - L(t) decreasing: System converging (dissipative stabilization)
    
    Example:
    --------
    >>> years = np.arange(2000, 2024)
    >>> pops = np.array([1e6 * np.exp(0.02*t) for t in range(24)])
    >>> L = compute_lyapunov_functional(pops, attractor_method='trend')
    >>> 
    >>> # For multiple MSAs
    >>> pops_matrix = np.random.rand(24, 50) * 1e6
    >>> L = compute_lyapunov_functional(pops_matrix, attractor_method='hp_filter')
    """
    population_series = np.asarray(population_series, dtype=float)
    
    # Estimate attractor if not provided
    if attractor is None:
        attractor = estimate_attractor(population_series, attractor_method, **kwargs)
    
    attractor = np.asarray(attractor, dtype=float)
    
    # Ensure shapes match
    if population_series.shape != attractor.shape:
        raise ValueError(
            f"Shape mismatch: population_series {population_series.shape} "
            f"vs attractor {attractor.shape}"
        )
    
    # Avoid division by zero
    attractor_safe = np.where(attractor > epsilon, attractor, epsilon)
    
    if population_series.ndim == 1:
        # Single region
        deviation = (population_series - attractor_safe) / attractor_safe
        L = 0.5 * np.sum(deviation ** 2)
        return L
    else:
        # Multiple regions: compute L for each time point
        deviation = (population_series - attractor_safe) / attractor_safe
        L = 0.5 * np.sum(deviation ** 2, axis=1)
        return L


def compute_dL_dt(
    lyapunov_series: np.ndarray,
    window: int = 3,
    smoothing: Optional[str] = None,
    smoothing_params: Optional[dict] = None
) -> np.ndarray:
    """
    Compute time derivative of Lyapunov functional dL/dt.
    
    The sign of dL/dt indicates stability regime:
        - dL/dt < 0: Convergent (dissipative structure)
        - dL/dt > 0: Divergent (pre-bifurcation)
        - dL/dt = 0: On attractor
    
    Parameters:
    -----------
    lyapunov_series : np.ndarray, shape (n_years,)
        Lyapunov functional values over time
    window : int, default=3
        Window size for numerical differentiation
    smoothing : str, optional
        Pre-smoothing method: 'savgol', 'gaussian', or None
    smoothing_params : dict, optional
        Parameters for smoothing:
        - savgol: {'window_length': 5, 'polyorder': 3}
        - gaussian: {'sigma': 1}
    
    Returns:
    --------
    np.ndarray, shape (n_years,)
        Time derivative dL/dt at each time point
    
    Notes:
    ------
    Uses central differences for interior points and forward/backward
    differences for endpoints.
    """
    L = np.asarray(lyapunov_series, dtype=float)
    n = len(L)
    
    if n < 2:
        return np.array([0.0])
    
    # Apply smoothing if requested
    if smoothing == 'savgol':
        if savgol_filter is None:
            raise ImportError("scipy is required for Savitzky-Golay smoothing")
        params = smoothing_params or {'window_length': min(5, n), 'polyorder': min(3, n-1)}
        L = savgol_filter(L, **params)
    elif smoothing == 'gaussian':
        if gaussian_filter1d is None:
            raise ImportError("scipy is required for Gaussian smoothing")
        params = smoothing_params or {'sigma': 1}
        L = gaussian_filter1d(L, **params)
    
    dL = np.zeros(n)
    
    # Central differences for interior points
    for i in range(1, n - 1):
        dL[i] = (L[i + 1] - L[i - 1]) / 2.0
    
    # Forward/backward differences for endpoints
    if n > 1:
        dL[0] = L[1] - L[0]
        dL[-1] = L[-1] - L[-2]
    
    return dL


def detect_stability_regimes(
    dL_dt: np.ndarray,
    threshold: float = 0.0,
    persistence: int = 1
) -> pd.DataFrame:
    """
    Classify time periods as convergent or divergent based on dL/dt.
    
    Parameters:
    -----------
    dL_dt : np.ndarray, shape (n_years,)
        Time derivative of Lyapunov functional
    threshold : float, default=0.0
        Threshold for classification. Values below are convergent,
        above are divergent.
    persistence : int, default=1
        Minimum number of consecutive periods to qualify as a regime.
        Filters out noise.
    
    Returns:
    --------
    pd.DataFrame
        Regime classifications with columns:
        - 'start_idx': Start index of regime
        - 'end_idx': End index of regime
        - 'duration': Length of regime in years
        - 'regime': 'convergent' or 'divergent'
        - 'mean_dL': Average dL/dt during regime
        - 'total_change': Total L change during regime
    
    Example:
    --------
    >>> dL = np.array([0.1, 0.05, -0.02, -0.08, -0.1, 0.03, 0.15])
    >>> regimes = detect_stability_regimes(dL, threshold=0, persistence=1)
    >>> print(regimes)
    """
    dL_dt = np.asarray(dL_dt)
    n = len(dL_dt)
    
    # Classify each point
    classifications = np.where(dL_dt < threshold, -1, 1)  # -1=convergent, 1=divergent
    
    # Find regime boundaries
    regimes = []
    current_regime = classifications[0]
    start_idx = 0
    
    for i in range(1, n):
        if classifications[i] != current_regime:
            # End of current regime
            end_idx = i - 1
            duration = end_idx - start_idx + 1
            
            if duration >= persistence:
                regime_name = 'convergent' if current_regime == -1 else 'divergent'
                regimes.append({
                    'start_idx': start_idx,
                    'end_idx': end_idx,
                    'duration': duration,
                    'regime': regime_name,
                    'mean_dL': np.mean(dL_dt[start_idx:end_idx+1]),
                    'total_change': np.sum(dL_dt[start_idx:end_idx+1]),
                })
            
            # Start new regime
            current_regime = classifications[i]
            start_idx = i
    
    # Handle final regime
    duration = n - start_idx
    if duration >= persistence:
        regime_name = 'convergent' if current_regime == -1 else 'divergent'
        regimes.append({
            'start_idx': start_idx,
            'end_idx': n - 1,
            'duration': duration,
            'regime': regime_name,
            'mean_dL': np.mean(dL_dt[start_idx:]),
            'total_change': np.sum(dL_dt[start_idx:]),
        })
    
    return pd.DataFrame(regimes)


def compute_stability_metrics(
    population_series: np.ndarray,
    years: Optional[np.ndarray] = None,
    attractor_method: str = 'hp_filter'
) -> dict:
    """
    Compute comprehensive stability metrics for urban population dynamics.
    
    Parameters:
    -----------
    population_series : np.ndarray, shape (n_years, n_regions)
        Population time series for multiple regions
    years : np.ndarray, optional
        Array of years corresponding to time series
    attractor_method : str, default='hp_filter'
        Method for attractor estimation
    
    Returns:
    --------
    dict
        Comprehensive stability metrics:
        - 'lyapunov_series': L(t) over time
        - 'dL_dt': dL/dt over time
        - 'mean_L': Average Lyapunov functional
        - 'stability_ratio': Fraction of time in convergent regime
        - 'regimes': DataFrame of regime classifications
        - 'volatility': Standard deviation of dL/dt
        - 'trend': Overall trend direction ('stable', 'destabilizing', 'stabilizing')
    """
    population_series = np.asarray(population_series)
    
    if population_series.ndim == 1:
        population_series = population_series.reshape(-1, 1)
    
    n_years = population_series.shape[0]
    if years is None:
        years = np.arange(n_years)
    
    # Compute Lyapunov functional
    attractor = estimate_attractor(population_series, attractor_method)
    L_series = np.zeros(n_years)
    
    for t in range(n_years):
        deviation = (population_series[t] - attractor[t]) / np.maximum(attractor[t], 1.0)
        L_series[t] = 0.5 * np.sum(deviation ** 2)
    
    # Compute derivative
    dL = compute_dL_dt(L_series, window=3)
    
    # Regime detection
    regimes = detect_stability_regimes(dL, threshold=0)
    
    # Metrics
    mean_L = np.mean(L_series)
    
    if len(regimes) > 0:
        convergent_duration = regimes[regimes['regime'] == 'convergent']['duration'].sum()
        total_duration = regimes['duration'].sum()
        stability_ratio = convergent_duration / total_duration if total_duration > 0 else 0.5
    else:
        stability_ratio = 0.5
    
    volatility = np.std(dL)
    
    # Overall trend
    trend_slope = np.polyfit(years, L_series, 1)[0]
    if abs(trend_slope) < volatility / n_years:
        trend = 'stable'
    elif trend_slope > 0:
        trend = 'destabilizing'
    else:
        trend = 'stabilizing'
    
    return {
        'lyapunov_series': L_series,
        'dL_dt': dL,
        'mean_L': mean_L,
        'stability_ratio': stability_ratio,
        'regimes': regimes,
        'volatility': volatility,
        'trend': trend,
        'attractor': attractor,
        'years': years,
    }
