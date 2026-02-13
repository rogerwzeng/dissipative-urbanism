"""
Manifold Tearing Detection for Demographic Shocks

This module detects "manifold tearing" - discontinuous changes in the Fisher
information metric that indicate fundamental structural breaks in the demographic
system. Such tears correspond to external shocks like COVID-19, 9/11, or
economic crises.

Mathematical Framework:
--------------------------
Manifold tearing is characterized by:

1. Metric discontinuity: Sudden change in g_μν(t)
2. Curvature singularities: Divergence of sectional curvature
3. Topological changes: Disconnected components in the manifold

Tearing Detection:
-----------------
We detect tearing by monitoring:
    Δg(t) = ||g(t+δt) - g(t)||_F
    
where ||·||_F is the Frobenius norm. Large values indicate tearing.

Severity Metrics:
----------------
1. Metric jump magnitude: Δg = ||g_+ - g_-||
2. Information loss: ΔI = Tr(g_+^{-1} g_- - I)
3. Recovery time: τ_recovery = min{t > t_shock : Δg(t) < ε}

Shock Events:
------------
Key historical events to correlate:
- 2008: Financial crisis
- 2020: COVID-19 pandemic
"""

import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from typing import Dict, List, Tuple, Optional, Union, Callable
from dataclasses import dataclass
from datetime import datetime
import warnings

from .fisher_metric import FisherMetric
from .demographic_manifold import DemographicManifold


@dataclass
class TearingEvent:
    """Description of a manifold tearing event."""
    year: float  # Exact time of tearing
    severity: float  # Magnitude of discontinuity
    metric_before: np.ndarray  # Fisher metric before event
    metric_after: np.ndarray  # Fisher metric after event
    curvature_jump: float  # Change in scalar curvature
    eigenvalue_shift: float  # Change in metric eigenvalues
    affected_msas: List[int]  # MSAs most affected
    recovery_year: Optional[float]  # When metric stabilized


class ManifoldTearingDetector:
    """
    Detects and analyzes manifold tearing events in demographic data.
    
    Attributes:
        manifold (DemographicManifold): Manifold instance
        fisher_metric (FisherMetric): Metric calculator
        metric_timeseries (dict): Fisher metrics over time
        shock_dates (dict): Known historical shock events
    """
    
    # Known historical shock events
    SHOCK_EVENTS = {
        'financial_crisis': 2008.0,
        'great_recession': 2009.0,
        'covid_start': 2020.0,
        'covid_peak': 2020.5,
        'post_covid': 2021.0,
    }
    
    def __init__(self, manifold: DemographicManifold):
        """
        Initialize tearing detector.
        
        Args:
            manifold: DemographicManifold with time series data
        """
        self.manifold = manifold
        self.fisher_metric = manifold.fisher_metric
        self.metric_timeseries = {}
        self._compute_metric_timeseries()
    
    def _compute_metric_timeseries(self):
        """Precompute Fisher metrics for all years."""
        for year in self.manifold.years:
            year_data = self.manifold.data[self.manifold.data['year'] == year]
            if len(year_data) > 0:
                theta_values = year_data[self.manifold.THETA_NAMES].values
                g = self.fisher_metric.compute_fisher_metric(theta_values)
                self.metric_timeseries[year] = {
                    'metric': g,
                    'eigenvalues': np.linalg.eigvalsh(g),
                    'condition_number': np.linalg.cond(g)
                }
    
    def detect_manifold_tearing(self, 
                                smoothing_sigma: float = 1.0,
                                threshold_percentile: float = 95.0,
                                min_severity: float = 0.1) -> List[TearingEvent]:
        """
        Detect discontinuities in Fisher metric time series.
        
        Args:
            smoothing_sigma: Gaussian smoothing parameter (years)
            threshold_percentile: Percentile for automatic threshold
            min_severity: Minimum severity to report
            
        Returns:
            List of TearingEvent objects
        """
        years = sorted(self.metric_timeseries.keys())
        
        if len(years) < 3:
            return []
        
        # Compute metric change over time
        metric_changes = []
        metric_values = []
        
        for i, year in enumerate(years):
            g = self.metric_timeseries[year]['metric']
            metric_values.append(g)
            
            if i > 0:
                # Frobenius norm of change
                delta_g = np.linalg.norm(g - metric_values[i-1], 'fro')
                metric_changes.append(delta_g)
            else:
                metric_changes.append(0.0)
        
        metric_changes = np.array(metric_changes)
        
        # Smooth changes
        if len(metric_changes) > 3 and smoothing_sigma > 0:
            smoothed_changes = gaussian_filter1d(metric_changes, sigma=smoothing_sigma)
        else:
            smoothed_changes = metric_changes
        
        # Compute second derivative (acceleration of change)
        if len(smoothed_changes) > 2:
            acceleration = np.gradient(np.gradient(smoothed_changes))
        else:
            acceleration = np.zeros_like(smoothed_changes)
        
        # Threshold for detecting peaks
        threshold = np.percentile(smoothed_changes, threshold_percentile)
        threshold = max(threshold, min_severity)
        
        # Find tearing events (local maxima above threshold)
        tearing_events = []
        
        for i in range(1, len(years) - 1):
            if (smoothed_changes[i] > threshold and 
                smoothed_changes[i] > smoothed_changes[i-1] and
                smoothed_changes[i] > smoothed_changes[i+1]):
                
                year = years[i]
                severity = smoothed_changes[i]
                
                # Get before/after metrics
                g_before = metric_values[max(0, i-1)]
                g_after = metric_values[min(len(years)-1, i+1)]
                
                # Compute curvature jump
                K_before = self.fisher_metric.compute_scalar_curvature(g_before)
                K_after = self.fisher_metric.compute_scalar_curvature(g_after)
                curvature_jump = abs(K_after - K_before)
                
                # Eigenvalue shift
                eigen_before = self.metric_timeseries[years[max(0, i-1)]]['eigenvalues']
                eigen_after = self.metric_timeseries[years[min(len(years)-1, i+1)]]['eigenvalues']
                eigenvalue_shift = np.linalg.norm(eigen_after - eigen_before)
                
                # Find affected MSAs
                affected_msas = self._find_affected_msas(year)
                
                # Estimate recovery time
                recovery_year = self._estimate_recovery(year, smoothed_changes, i)
                
                event = TearingEvent(
                    year=year,
                    severity=severity,
                    metric_before=g_before,
                    metric_after=g_after,
                    curvature_jump=curvature_jump,
                    eigenvalue_shift=eigenvalue_shift,
                    affected_msas=affected_msas,
                    recovery_year=recovery_year
                )
                
                tearing_events.append(event)
        
        return sorted(tearing_events, key=lambda e: e.severity, reverse=True)
    
    def _find_affected_msas(self, year: int, n_top: int = 10) -> List[int]:
        """
        Find MSAs most affected by tearing at given year.
        
        These are MSAs with largest trajectory deviations around the event.
        """
        # Get MSAs with data for this year and adjacent years
        affected = []
        
        for msa in self.manifold.msa_codes[:100]:  # Sample for speed
            try:
                # Check if MSA has data around this year
                traj = self.manifold.embed_trajectory(msa)
                years = traj['years']
                
                if year in years or year+1 in years or year-1 in years:
                    # Compute trajectory irregularity around this year
                    theta = traj['theta']
                    theta_dot = traj['theta_dot']
                    
                    # Find index closest to event year
                    year_idx = np.argmin(np.abs(years - year))
                    
                    # Compute acceleration at that point
                    if year_idx > 0 and year_idx < len(theta) - 1:
                        acceleration = np.linalg.norm(
                            theta[year_idx+1] - 2*theta[year_idx] + theta[year_idx-1]
                        )
                        affected.append((msa, acceleration))
            except Exception:
                pass
        
        # Sort by acceleration and return top
        affected.sort(key=lambda x: x[1], reverse=True)
        return [msa for msa, _ in affected[:n_top]]
    
    def _estimate_recovery(self, year: int, changes: np.ndarray, 
                          event_idx: int, tolerance: float = 0.5) -> Optional[float]:
        """
        Estimate when metric stabilized after tearing event.
        
        Recovery is defined as when change rate returns to pre-shock levels.
        """
        years = sorted(self.metric_timeseries.keys())
        
        # Pre-shock baseline
        if event_idx > 0:
            baseline = np.mean(changes[max(0, event_idx-3):event_idx])
        else:
            return None
        
        # Find when changes return to near baseline
        for i in range(event_idx + 1, len(years)):
            if changes[i] < baseline + tolerance * (changes[event_idx] - baseline):
                return years[i]
        
        return None  # No recovery observed in data
    
    def correlate_tearing_with_shocks(self, tearing_events: List[TearingEvent],
                                     shock_dates: Optional[Dict[str, float]] = None,
                                     tolerance_years: float = 1.0) -> Dict:
        """
        Correlate detected tearing events with known historical shocks.
        
        Args:
            tearing_events: List of detected tearing events
            shock_dates: Dictionary of shock name -> year (default: built-in)
            tolerance_years: How close events must be to count as correlated
            
        Returns:
            Dictionary with correlation statistics
        """
        if shock_dates is None:
            shock_dates = self.SHOCK_EVENTS
        
        correlations = {}
        
        for shock_name, shock_year in shock_dates.items():
            # Find closest tearing event
            closest_event = None
            closest_distance = float('inf')
            
            for event in tearing_events:
                distance = abs(event.year - shock_year)
                if distance < closest_distance:
                    closest_distance = distance
                    closest_event = event
            
            # Determine if correlated
            is_correlated = closest_distance <= tolerance_years
            
            correlations[shock_name] = {
                'shock_year': shock_year,
                'closest_tearing_year': closest_event.year if closest_event else None,
                'distance_years': closest_distance if closest_event else None,
                'is_correlated': is_correlated,
                'severity': closest_event.severity if closest_event else None,
                'significance': 'high' if closest_distance < 0.5 else 
                               ('medium' if closest_distance < 1.0 else 'low')
            }
        
        # Compute overall statistics
        n_correlated = sum(1 for c in correlations.values() if c['is_correlated'])
        
        return {
            'event_correlations': correlations,
            'n_shocks': len(shock_dates),
            'n_correlated': n_correlated,
            'correlation_rate': n_correlated / len(shock_dates) if shock_dates else 0,
            'mean_severity': np.mean([e.severity for e in tearing_events]) if tearing_events else 0
        }
    
    def compute_tearing_severity(self, metric_before: np.ndarray,
                                metric_after: np.ndarray) -> Dict:
        """
        Compute detailed severity metrics for a tearing event.
        
        Args:
            metric_before: Fisher metric before event (4×4)
            metric_after: Fisher metric after event (4×4)
            
        Returns:
            Dictionary with severity metrics
        """
        # Frobenius norm of change
        frobenius_norm = np.linalg.norm(metric_after - metric_before, 'fro')
        
        # Spectral norm (largest singular value of change)
        spectral_norm = np.linalg.norm(metric_after - metric_before, 2)
        
        # Information loss/gain
        try:
            # Tr(log(g_after) - log(g_before))
            log_det_before = np.linalg.slogdet(metric_before)[1]
            log_det_after = np.linalg.slogdet(metric_after)[1]
            information_change = log_det_after - log_det_before
        except Exception:
            information_change = np.nan
        
        # Eigenvalue changes
        eigen_before = np.linalg.eigvalsh(metric_before)
        eigen_after = np.linalg.eigvalsh(metric_after)
        eigenvalue_shift = np.linalg.norm(eigen_after - eigen_before)
        
        # Condition number change
        cond_before = np.linalg.cond(metric_before)
        cond_after = np.linalg.cond(metric_after)
        condition_change = abs(cond_after - cond_before)
        
        # Anisotropy change (ratio of max/min eigenvalue)
        aniso_before = eigen_before[-1] / eigen_before[0] if eigen_before[0] > 0 else np.inf
        aniso_after = eigen_after[-1] / eigen_after[0] if eigen_after[0] > 0 else np.inf
        
        return {
            'frobenius_norm': frobenius_norm,
            'spectral_norm': spectral_norm,
            'information_change': information_change,
            'eigenvalue_shift': eigenvalue_shift,
            'condition_change': condition_change,
            'anisotropy_before': aniso_before,
            'anisotropy_after': aniso_after,
            'anisotropy_change': abs(aniso_after - aniso_before),
            'eigenvalues_before': eigen_before,
            'eigenvalues_after': eigen_after
        }
    
    def compute_resilience_metrics(self) -> Dict:
        """
        Compute resilience/adaptation metrics for the manifold.
        
        Resilience is measured by how quickly the metric returns to
        baseline after perturbations.
        """
        years = sorted(self.metric_timeseries.keys())
        
        if len(years) < 3:
            return {}
        
        # Compute metric stability over time
        condition_numbers = [self.metric_timeseries[y]['condition_number'] 
                           for y in years]
        
        # Compute volatility (coefficient of variation)
        mean_cond = np.mean(condition_numbers)
        std_cond = np.std(condition_numbers)
        volatility = std_cond / mean_cond if mean_cond > 0 else 0
        
        # Compute autocorrelation (persistence)
        if len(condition_numbers) > 2:
            autocorr = np.corrcoef(condition_numbers[:-1], condition_numbers[1:])[0, 1]
        else:
            autocorr = 0
        
        # Maximum deviation from trend
        detrended = condition_numbers - np.polyval(np.polyfit(range(len(years)), 
                                                              condition_numbers, 1),
                                                  range(len(years)))
        max_deviation = np.max(np.abs(detrended))
        
        return {
            'volatility': volatility,
            'persistence': autocorr,
            'max_deviation': max_deviation,
            'mean_condition_number': mean_cond,
            'resilience_score': 1.0 / (1.0 + volatility)  # Higher = more resilient
        }
    
    def detect_covid_tearing(self, pre_covid_years: List[int] = None,
                            covid_years: List[int] = None) -> Dict:
        """
        Specifically analyze COVID-19 induced manifold tearing.
        
        Compares pre-COVID (2018-2019) to COVID (2020-2021) periods.
        """
        if pre_covid_years is None:
            pre_covid_years = [2018, 2019]
        if covid_years is None:
            covid_years = [2020, 2021]
        
        # Filter available years
        available_years = set(self.metric_timeseries.keys())
        pre_covid_years = [y for y in pre_covid_years if y in available_years]
        covid_years = [y for y in covid_years if y in available_years]
        
        if len(pre_covid_years) == 0 or len(covid_years) == 0:
            return {'error': 'Insufficient data for COVID analysis'}
        
        # Average metrics for each period
        g_pre = np.mean([self.metric_timeseries[y]['metric'] 
                        for y in pre_covid_years], axis=0)
        g_covid = np.mean([self.metric_timeseries[y]['metric'] 
                          for y in covid_years], axis=0)
        
        # Compute tearing severity
        severity = self.compute_tearing_severity(g_pre, g_covid)
        
        # Find MSAs most affected
        affected_msas = self._find_affected_msas(2020)
        
        return {
            'pre_covid_years': pre_covid_years,
            'covid_years': covid_years,
            'tearing_severity': severity,
            'most_affected_msas': affected_msas,
            'is_significant': severity['frobenius_norm'] > 0.5
        }
    
    def generate_tearing_report(self) -> str:
        """
        Generate a text report of tearing analysis.
        """
        lines = []
        lines.append("=" * 70)
        lines.append("MANIFOLD TEARING ANALYSIS REPORT")
        lines.append("=" * 70)
        lines.append("")
        
        # Detect tearing events
        events = self.detect_manifold_tearing()
        
        lines.append(f"DETECTED TEARING EVENTS: {len(events)}")
        lines.append("-" * 70)
        
        for i, event in enumerate(events, 1):
            lines.append(f"\nEvent {i}: Year {event.year}")
            lines.append(f"  Severity: {event.severity:.4f}")
            lines.append(f"  Curvature Jump: {event.curvature_jump:.4f}")
            lines.append(f"  Eigenvalue Shift: {event.eigenvalue_shift:.4f}")
            lines.append(f"  Affected MSAs: {len(event.affected_msas)}")
            if event.recovery_year:
                lines.append(f"  Recovery Year: {event.recovery_year}")
        
        # Shock correlations
        lines.append("\n" + "=" * 70)
        lines.append("SHOCK EVENT CORRELATIONS")
        lines.append("-" * 70)
        
        correlations = self.correlate_tearing_with_shocks(events)
        
        for shock_name, corr in correlations['event_correlations'].items():
            lines.append(f"\n{shock_name} ({corr['shock_year']}):")
            lines.append(f"  Correlated: {corr['is_correlated']}")
            lines.append(f"  Closest tearing: {corr['closest_tearing_year']}")
            lines.append(f"  Significance: {corr['significance']}")
        
        # COVID analysis
        lines.append("\n" + "=" * 70)
        lines.append("COVID-19 SPECIFIC ANALYSIS")
        lines.append("-" * 70)
        
        covid_analysis = self.detect_covid_tearing()
        if 'error' not in covid_analysis:
            sev = covid_analysis['tearing_severity']
            lines.append(f"\nPre-COVID years: {covid_analysis['pre_covid_years']}")
            lines.append(f"COVID years: {covid_analysis['covid_years']}")
            lines.append(f"Frobenius norm: {sev['frobenius_norm']:.4f}")
            lines.append(f"Information change: {sev['information_change']:.4f}")
            lines.append(f"Significant: {covid_analysis['is_significant']}")
        
        # Resilience metrics
        lines.append("\n" + "=" * 70)
        lines.append("RESILIENCE METRICS")
        lines.append("-" * 70)
        
        resilience = self.compute_resilience_metrics()
        lines.append(f"\nVolatility: {resilience.get('volatility', 'N/A'):.4f}")
        lines.append(f"Persistence: {resilience.get('persistence', 'N/A'):.4f}")
        lines.append(f"Resilience Score: {resilience.get('resilience_score', 'N/A'):.4f}")
        
        lines.append("\n" + "=" * 70)
        
        return "\n".join(lines)


# Convenience functions
def detect_manifold_tearing(fisher_metric_time_series: Dict[int, np.ndarray],
                           **kwargs) -> List[TearingEvent]:
    """
    Convenience function to detect tearing from time series of metrics.
    
    Args:
        fisher_metric_time_series: Dict mapping year -> Fisher metric matrix
        **kwargs: Additional arguments for detection
        
    Returns:
        List of TearingEvent objects
    """
    # Create minimal manifold structure
    import pandas as pd
    df = pd.DataFrame()
    manifold = DemographicManifold(df)
    manifold.metric_timeseries = {
        year: {'metric': g, 'eigenvalues': np.linalg.eigvalsh(g),
               'condition_number': np.linalg.cond(g)}
        for year, g in fisher_metric_time_series.items()
    }
    manifold.years = sorted(fisher_metric_time_series.keys())
    
    detector = ManifoldTearingDetector(manifold)
    return detector.detect_manifold_tearing(**kwargs)


def correlate_tearing_with_shocks(tearing_events: List[TearingEvent],
                                 shock_dates: Dict[str, float],
                                 **kwargs) -> Dict:
    """
    Convenience function to correlate events with shocks.
    """
    import pandas as pd
    df = pd.DataFrame()
    manifold = DemographicManifold(df)
    detector = ManifoldTearingDetector(manifold)
    return detector.correlate_tearing_with_shocks(tearing_events, shock_dates, **kwargs)


def compute_tearing_severity(metric_before: np.ndarray,
                            metric_after: np.ndarray) -> Dict:
    """
    Convenience function to compute tearing severity.
    """
    import pandas as pd
    df = pd.DataFrame()
    manifold = DemographicManifold(df)
    detector = ManifoldTearingDetector(manifold)
    return detector.compute_tearing_severity(metric_before, metric_after)


# Example usage
if __name__ == "__main__":
    # Create synthetic data with known tearing
    np.random.seed(42)
    
    n_msas = 100
    years = list(range(2006, 2024))
    
    # Generate demographic data with shock in 2020 (COVID)
    data_list = []
    for msa_idx in range(n_msas):
        msa_code = 10000 + msa_idx * 100
        msa_name = f"MSA_{msa_code}"
        
        base_density = np.random.lognormal(7, 0.5)
        base_age = np.random.normal(3.5, 0.2)
        base_gini = np.random.beta(2, 2) * 0.15 + 0.4
        base_diversity = np.random.exponential(0.4)
        
        for year in years:
            # Add COVID shock in 2020-2021
            shock = 0
            if year in [2020, 2021]:
                shock = np.random.randn() * 0.5  # High volatility
            elif year == 2022:
                shock = np.random.randn() * 0.2  # Partial recovery
            
            data_list.append({
                'msa_code': msa_code,
                'msa_name': msa_name,
                'year': year,
                'population_density': base_density * (1 + 0.02 * (year - 2006)) + shock * 100,
                'age_entropy': base_age + 0.01 * (year - 2006) + shock * 0.1,
                'income_gini': np.clip(base_gini + 0.002 * (year - 2006) + shock * 0.05, 0.3, 0.7),
                'diversity_shannon': base_diversity * (1 + 0.03 * (year - 2006)) + shock * 0.2
            })
    
    import pandas as pd
    df = pd.DataFrame(data_list)
    
    # Create manifold and detector
    manifold = DemographicManifold(df)
    detector = ManifoldTearingDetector(manifold)
    
    # Generate report
    report = detector.generate_tearing_report()
    print(report)
    
    # Specific COVID analysis
    print("\n\n" + "=" * 70)
    print("DETAILED COVID ANALYSIS")
    print("=" * 70)
    
    covid_results = detector.detect_covid_tearing()
    if 'error' not in covid_results:
        print(f"\nTearing detected: {covid_results['is_significant']}")
        print(f"Severity (Frobenius norm): {covid_results['tearing_severity']['frobenius_norm']:.4f}")
        print(f"Most affected MSAs: {covid_results['most_affected_msas'][:5]}")
