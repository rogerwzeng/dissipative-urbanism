"""
Critical Slowing Down (CSD) Indicators Module
=============================================

Early Warning Signals (EWS) for detecting approaching bifurcations in urban systems.

Mathematical formalism based on the physics of critical transitions:
- Rising autocorrelation: ρ_t = Corr(N_t, N_{t-1})
- Variance inflation: σ²(N) growth in rolling windows
- Recovery rate slowing: λ from AR(1) process N_t = (1-λ)N_{t-1} + ε

References:
- Scheffer et al. (2009) "Early-warning signals for critical transitions"
- Dakos et al. (2012) "Methods for detecting early warnings of critical transitions"
"""

import numpy as np
import pandas as pd
from typing import Union, Optional, Dict, List, Tuple
from scipy import stats
from scipy.linalg import LinAlgError
import warnings


def compute_autocorrelation(
    series: Union[pd.Series, np.ndarray],
    lag: int = 1,
    window: int = 5
) -> pd.Series:
    """
    Compute rolling autocorrelation at specified lag.
    
    As systems approach critical transitions, autocorrelation increases
    due to "memory" in the system - perturbations decay more slowly.
    
    Parameters:
    -----------
    series : array-like
        Time series data (e.g., population)
    lag : int, default 1
        Lag for autocorrelation computation
    window : int, default 5
        Rolling window size
        
    Returns:
    --------
    pd.Series
        Rolling autocorrelation values (NaN for first window-1 values)
        
    Mathematical definition:
    ρ_t = Corr(N_t, N_{t-lag}) computed over rolling window
    """
    if isinstance(series, np.ndarray):
        series = pd.Series(series)
    
    # Drop NaN values but keep index for alignment
    series_clean = series.dropna()
    
    if len(series_clean) < window + lag:
        warnings.warn(f"Series length ({len(series_clean)}) too short for window ({window}) + lag ({lag})")
        return pd.Series(index=series.index, dtype=float)
    
    def autocorr(x):
        """Compute autocorrelation at specified lag."""
        if len(x) < lag + 1:
            return np.nan
        # Pearson correlation between x[t] and x[t-lag]
        x_lag = x[:-lag]
        x_current = x[lag:]
        if np.std(x_lag) == 0 or np.std(x_current) == 0:
            return np.nan
        return np.corrcoef(x_lag, x_current)[0, 1]
    
    rolling_autocorr = series_clean.rolling(window=window, min_periods=window).apply(
        autocorr, raw=True
    )
    
    # Reindex to original index
    return rolling_autocorr.reindex(series.index)


def compute_variance_inflation(
    series: Union[pd.Series, np.ndarray],
    window: int = 5
) -> pd.Series:
    """
    Compute rolling variance as indicator of critical slowing down.
    
    Near critical transitions, systems exhibit increased variance as
    they spend more time near unstable equilibria.
    
    Parameters:
    -----------
    series : array-like
        Time series data
    window : int, default 5
        Rolling window size
        
    Returns:
    --------
    pd.Series
        Rolling variance values
        
    Mathematical definition:
    σ²_t = Var(N) computed over rolling window [t-window+1, t]
    """
    if isinstance(series, np.ndarray):
        series = pd.Series(series)
    
    return series.rolling(window=window, min_periods=window).var()


def compute_skewness_change(
    series: Union[pd.Series, np.ndarray],
    window: int = 5
) -> pd.Series:
    """
    Compute rolling skewness.
    
    Skewness changes can indicate asymmetric fluctuations near transitions,
    with systems spending more time on one side of the equilibrium.
    
    Parameters:
    -----------
    series : array-like
        Time series data
    window : int, default 5
        Rolling window size
        
    Returns:
    --------
    pd.Series
        Rolling skewness values
    """
    if isinstance(series, np.ndarray):
        series = pd.Series(series)
    
    return series.rolling(window=window, min_periods=window).skew()


def compute_kurtosis_change(
    series: Union[pd.Series, np.ndarray],
    window: int = 5
) -> pd.Series:
    """
    Compute rolling kurtosis (excess kurtosis).
    
    Kurtosis increases near transitions due to more frequent large deviations.
    
    Parameters:
    -----------
    series : array-like
        Time series data
    window : int, default 5
        Rolling window size
        
    Returns:
    --------
    pd.Series
        Rolling excess kurtosis values
    """
    if isinstance(series, np.ndarray):
        series = pd.Series(series)
    
    return series.rolling(window=window, min_periods=window).kurt()


def estimate_recovery_rate(
    series: Union[pd.Series, np.ndarray],
    method: str = 'ar1'
) -> Dict[str, float]:
    """
    Estimate recovery rate λ from time series.
    
    Near critical transitions, recovery rate λ → 0 (critical slowing down).
    The AR(1) model: N_t = c + φ*N_{t-1} + ε_t
    where λ = 1 - φ (recovery rate)
    
    Parameters:
    -----------
    series : array-like
        Time series data
    method : str, default 'ar1'
        Method for recovery rate estimation ('ar1' or 'acf')
        
    Returns:
    --------
    dict
        Dictionary containing:
        - 'lambda': Recovery rate estimate
        - 'phi': AR(1) coefficient
        - 'c': Intercept
        - 'std_error': Standard error of phi estimate
        - 'residuals': Model residuals
    """
    if isinstance(series, pd.Series):
        series = series.dropna().values
    else:
        series = np.array(series)
        series = series[~np.isnan(series)]
    
    if len(series) < 3:
        return {
            'lambda': np.nan,
            'phi': np.nan,
            'c': np.nan,
            'std_error': np.nan,
            'residuals': np.array([])
        }
    
    if method == 'ar1':
        # AR(1) regression: N_t = c + φ*N_{t-1} + ε_t
        y = series[1:]  # N_t
        X = series[:-1]  # N_{t-1}
        
        # Add constant for intercept
        X_with_const = np.column_stack([np.ones(len(X)), X])
        
        try:
            # OLS estimation
            beta = np.linalg.lstsq(X_with_const, y, rcond=None)[0]
            c, phi = beta[0], beta[1]
            
            # Compute residuals and standard error
            y_pred = X_with_const @ beta
            residuals = y - y_pred
            mse = np.sum(residuals**2) / (len(y) - 2)
            var_phi = mse / np.sum((X - np.mean(X))**2)
            std_error = np.sqrt(var_phi)
            
            # Recovery rate λ = 1 - φ
            lambda_rate = 1 - phi
            
        except LinAlgError:
            return {
                'lambda': np.nan,
                'phi': np.nan,
                'c': np.nan,
                'std_error': np.nan,
                'residuals': np.array([])
            }
            
    elif method == 'acf':
        # Alternative: use autocorrelation at lag 1
        # For AR(1): φ ≈ ρ(1)
        phi = np.corrcoef(series[:-1], series[1:])[0, 1]
        c = np.mean(series) * (1 - phi)
        lambda_rate = 1 - phi
        std_error = np.nan
        residuals = np.array([])
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return {
        'lambda': lambda_rate,
        'phi': phi,
        'c': c,
        'std_error': std_error,
        'residuals': residuals
    }


def estimate_recovery_rate_rolling(
    series: Union[pd.Series, np.ndarray],
    window: int = 5
) -> pd.Series:
    """
    Compute rolling recovery rate estimates.
    
    Parameters:
    -----------
    series : array-like
        Time series data
    window : int, default 5
        Rolling window size (must be >= 3 for AR(1) estimation)
        
    Returns:
    --------
    pd.Series
        Rolling recovery rate λ values
    """
    if isinstance(series, np.ndarray):
        series = pd.Series(series)
    
    if window < 3:
        raise ValueError("Window must be at least 3 for AR(1) estimation")
    
    def recovery_rate_window(x):
        """Compute recovery rate for a single window."""
        result = estimate_recovery_rate(x, method='ar1')
        return result['lambda']
    
    rolling_lambda = series.rolling(window=window, min_periods=window).apply(
        recovery_rate_window, raw=True
    )
    
    return rolling_lambda


def compute_ews_metrics(
    population_series: Union[pd.Series, np.ndarray],
    window: int = 5,
    lag: int = 1,
    detrend_method: str = 'loess'
) -> pd.DataFrame:
    """
    Compute comprehensive Early Warning Signals (EWS) metrics.
    
    This function combines all CSD indicators into a single DataFrame
    for analyzing potential critical transitions.
    
    Parameters:
    -----------
    population_series : array-like
        Time series of population (or other urban metric)
    window : int, default 5
        Rolling window size for variance, autocorrelation
    lag : int, default 1
        Lag for autocorrelation
    detrend_method : str, default 'loess'
        Method for detrending ('loess', 'linear', or None)
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with columns:
        - year: Time index (if series has datetime index)
        - original: Original series
        - detrended: Detrended series (if detrending applied)
        - autocorr: Rolling autocorrelation
        - variance: Rolling variance
        - recovery_rate: Rolling recovery rate λ
        - skewness: Rolling skewness
        - kurtosis: Rolling kurtosis
        - cv: Coefficient of variation
    """
    if isinstance(population_series, np.ndarray):
        series = pd.Series(population_series)
    else:
        series = population_series.copy()
    
    # Create result DataFrame
    results = pd.DataFrame({
        'original': series
    })
    
    # Detrend if requested
    if detrend_method == 'linear':
        # Linear detrending
        x = np.arange(len(series))
        mask = ~np.isnan(series.values)
        if mask.sum() > 2:
            slope, intercept = np.polyfit(x[mask], series.values[mask], 1)
            trend = slope * x + intercept
            results['detrended'] = series - trend
        else:
            results['detrended'] = series
    elif detrend_method == 'loess':
        # Simple LOESS-like smoothing using rolling mean
        trend = series.rolling(window=window, center=True, min_periods=1).mean()
        results['detrended'] = series - trend
    else:
        results['detrended'] = series
    
    detrended = results['detrended']
    
    # Compute all EWS metrics
    results['autocorr'] = compute_autocorrelation(detrended, lag=lag, window=window)
    results['variance'] = compute_variance_inflation(detrended, window=window)
    results['recovery_rate'] = estimate_recovery_rate_rolling(detrended, window=window)
    results['skewness'] = compute_skewness_change(detrended, window=window)
    results['kurtosis'] = compute_kurtosis_change(detrended, window=window)
    
    # Coefficient of variation
    rolling_mean = detrended.rolling(window=window, min_periods=window).mean()
    rolling_std = detrended.rolling(window=window, min_periods=window).std()
    results['cv'] = rolling_std / rolling_mean.abs()
    
    # Add year column if index appears to be years
    if series.index.dtype in ['int64', 'float64']:
        results['year'] = series.index
    elif hasattr(series.index, 'year'):
        results['year'] = series.index.year
    else:
        results['year'] = range(len(series))
    
    return results


def compute_condensation_metric(
    series: Union[pd.Series, np.ndarray],
    window: int = 5
) -> pd.Series:
    """
    Compute "condensation" metric - a measure of trajectory bunching.
    
    In physical systems approaching phase transitions, fluctuations
    condense onto specific modes. This metric tracks variance reduction
    in phase space trajectories.
    
    Parameters:
    -----------
    series : array-like
        Time series data
    window : int, default 5
        Window for computing local variance
        
    Returns:
    --------
    pd.Series
        Condensation metric (inverse of normalized variance)
    """
    variance = compute_variance_inflation(series, window=window)
    mean_val = pd.Series(series).rolling(window=window, min_periods=window).mean()
    
    # Normalized variance (coefficient of variation squared)
    cv_sq = variance / (mean_val ** 2)
    
    # Condensation = 1 / CV (high when variance is low relative to mean)
    condensation = 1 / cv_sq
    
    return condensation


def compute_kramers_moyal_coefficients(
    series: Union[pd.Series, np.ndarray],
    dt: float = 1.0,
    window: int = 5
) -> pd.DataFrame:
    """
    Estimate Kramers-Moyal coefficients for stochastic dynamics.
    
    The drift coefficient D1(x) and diffusion coefficient D2(x)
    characterize the Fokker-Planck equation governing the system.
    
    Parameters:
    -----------
    series : array-like
        Time series data
    dt : float, default 1.0
        Time step
    window : int, default 5
        Window for local estimation
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with drift (D1) and diffusion (D2) coefficients
    """
    if isinstance(series, pd.Series):
        series = series.dropna().values
    
    # Compute increments (derivatives)
    dx = np.diff(series)
    x_mid = (series[:-1] + series[1:]) / 2
    
    # Bin the data
    n_bins = min(20, len(x_mid) // window)
    if n_bins < 3:
        return pd.DataFrame({'x': [], 'D1': [], 'D2': []})
    
    bins = np.linspace(np.min(x_mid), np.max(x_mid), n_bins)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    D1 = np.zeros(n_bins - 1)
    D2 = np.zeros(n_bins - 1)
    
    for i in range(n_bins - 1):
        mask = (x_mid >= bins[i]) & (x_mid < bins[i+1])
        if mask.sum() > 1:
            D1[i] = np.mean(dx[mask]) / dt
            D2[i] = np.var(dx[mask]) / (2 * dt)
        else:
            D1[i] = np.nan
            D2[i] = np.nan
    
    return pd.DataFrame({
        'x': bin_centers,
        'D1': D1,
        'D2': D2
    })


def test_trend_significance(
    ews_series: pd.Series,
    test_method: str = 'kendall'
) -> Dict[str, float]:
    """
    Test for significant trends in EWS metrics.
    
    Parameters:
    -----------
    ews_series : pd.Series
        Time series of EWS metric (e.g., autocorrelation, variance)
    test_method : str, default 'kendall'
        Trend test method ('kendall' or 'spearman')
        
    Returns:
    --------
    dict
        Dictionary with trend statistics:
        - 'tau': Kendall's tau (or Spearman's rho)
        - 'p_value': Significance level
        - 'slope': Linear trend slope
    """
    series_clean = ews_series.dropna()
    
    if len(series_clean) < 3:
        return {
            'tau': np.nan,
            'p_value': np.nan,
            'slope': np.nan
        }
    
    x = np.arange(len(series_clean))
    y = series_clean.values
    
    # Rank correlation test
    if test_method == 'kendall':
        tau, p_value = stats.kendalltau(x, y)
    elif test_method == 'spearman':
        tau, p_value = stats.spearmanr(x, y)
    else:
        raise ValueError(f"Unknown test method: {test_method}")
    
    # Linear trend
    slope, intercept = np.polyfit(x, y, 1)
    
    return {
        'tau': tau,
        'p_value': p_value,
        'slope': slope
    }


if __name__ == '__main__':
    # Example usage
    print("Critical Slowing Down Module - Example Usage")
    print("=" * 50)
    
    # Generate test data: AR(1) process approaching critical transition
    np.random.seed(42)
    n = 100
    phi = np.linspace(0.3, 0.95, n)  # Increasing autocorrelation
    
    series = np.zeros(n)
    series[0] = np.random.normal()
    for t in range(1, n):
        series[t] = phi[t] * series[t-1] + np.random.normal(0, 0.5)
    
    # Compute EWS metrics
    ews = compute_ews_metrics(series, window=10)
    
    print("\nEWS Metrics Summary:")
    print(ews[['autocorr', 'variance', 'recovery_rate']].describe())
    
    # Test for significant trends
    autocorr_trend = test_trend_significance(ews['autocorr'])
    variance_trend = test_trend_significance(ews['variance'])
    
    print(f"\nAutocorrelation trend: tau={autocorr_trend['tau']:.3f}, p={autocorr_trend['p_value']:.4f}")
    print(f"Variance trend: tau={variance_trend['tau']:.3f}, p={variance_trend['p_value']:.4f}")
