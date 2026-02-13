"""
Geodesic Validation for Demographic Flows

This module provides statistical tests to validate whether actual demographic
trajectories follow geodesic paths on the Fisher-information manifold.

The key hypothesis is that demographic evolution naturally follows geodesics
(minimum information-distance paths) unless acted upon by external forces
(economic shocks, policy changes, pandemics, etc.).

Mathematical Framework:
--------------------------
The geodesic deviation measures how much an actual path deviates from
the geodesic connecting its endpoints:

    D = ||actual_path - geodesic||_g

where ||·||_g is the norm induced by the Fisher metric.

Hypothesis Testing:
------------------
Null hypothesis H₀: Demographic flows are random walks (not geodesic)
Alternative H₁: Demographic flows follow geodesic paths

We test this by comparing actual paths to:
1. Geodesic paths between endpoints
2. Randomized null models (permuted trajectories)
3. Constrained random walks

Key Metrics:
------------
- Geodesic deviation: RMS deviation from geodesic
- Geodesic efficiency: Ratio of geodesic distance to actual path length
- Statistical significance: p-value from permutation test
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from typing import Dict, List, Tuple, Optional, Callable, Union
import warnings
from dataclasses import dataclass

from .fisher_metric import FisherMetric
from .geodesic_solver import GeodesicSolver
from .demographic_manifold import DemographicManifold


@dataclass
class GeodesicTestResult:
    """Results from geodesic hypothesis test."""
    msa_code: int
    msa_name: str
    geodesic_deviation: float  # RMS deviation from geodesic
    geodesic_efficiency: float  # D_geodesic / D_actual
    actual_path_length: float
    geodesic_distance: float
    p_value: float  # From permutation test
    is_geodesic: bool  # True if p < 0.05
    null_model: str
    n_permutations: int


class GeodesicValidator:
    """
    Validates geodesic hypothesis for demographic trajectories.
    
    Attributes:
        manifold (DemographicManifold): Manifold instance
        fisher_metric (FisherMetric): Metric calculator
        geodesic_solver (GeodesicSolver): Geodesic solver
    """
    
    def __init__(self, manifold: DemographicManifold):
        """
        Initialize validator with manifold.
        
        Args:
            manifold: DemographicManifold instance with data
        """
        self.manifold = manifold
        self.fisher_metric = manifold.fisher_metric
        self.geodesic_solver = manifold.geodesic_solver
    
    def compare_to_geodesic(self, actual_path: np.ndarray,
                           g_func: Optional[Callable] = None,
                           return_geodesic: bool = False) -> Union[float, Tuple]:
        """
        Compute deviation metric between actual path and geodesic.
        
        The deviation is computed as the L² norm in the metric sense:
            D² = ∫ ||θ_actual(t) - θ_geodesic(t)||²_g dt
        
        Args:
            actual_path: Array of shape (n_points, 4) with actual trajectory
            g_func: Function returning metric at each point
            return_geodesic: Whether to return the fitted geodesic path
            
        Returns:
            deviation: Scalar deviation metric
            (optional) geodesic_path: The fitted geodesic trajectory
        """
        actual_path = np.asarray(actual_path)
        n_points = len(actual_path)
        
        if n_points < 2:
            return (0.0, actual_path) if return_geodesic else 0.0
        
        # Default metric function
        if g_func is None:
            g_func = lambda theta: self.fisher_metric.compute_fisher_metric(
                theta.reshape(1, -1)
            )
        
        # Compute geodesic between endpoints
        theta_a = actual_path[0]
        theta_b = actual_path[-1]
        
        # Use shooting method to find geodesic
        v0 = theta_b - theta_a
        sol = self.geodesic_solver.solve_geodesic(
            theta_a, v0, g_func, t_span=(0, 1), n_points=n_points
        )
        
        if not sol['success']:
            # Fallback to straight line
            t = np.linspace(0, 1, n_points)
            geodesic_path = np.array([(1 - ti) * theta_a + ti * theta_b 
                                     for ti in t])
        else:
            geodesic_path = sol['theta']
        
        # Compute deviation in metric sense
        deviation = 0.0
        for i in range(n_points):
            diff = actual_path[i] - geodesic_path[i]
            try:
                g = g_func(0.5 * (actual_path[i] + geodesic_path[i]))
                deviation += diff @ g @ diff
            except Exception:
                deviation += np.sum(diff ** 2)
        
        deviation = np.sqrt(deviation / n_points)
        
        if return_geodesic:
            return deviation, geodesic_path
        return deviation
    
    def compute_geodesic_efficiency(self, actual_path: np.ndarray,
                                   g_func: Optional[Callable] = None) -> float:
        """
        Compute geodesic efficiency: ratio of geodesic distance to actual path length.
        
        Efficiency = D_geodesic / D_actual
        
        - Efficiency = 1: Path is geodesic (optimal)
        - Efficiency < 1: Path deviates from geodesic
        - Efficiency → 0: Highly inefficient path
        """
        actual_path = np.asarray(actual_path)
        
        if len(actual_path) < 2:
            return 1.0
        
        if g_func is None:
            g_func = lambda theta: self.fisher_metric.compute_fisher_metric(
                theta.reshape(1, -1)
            )
        
        # Geodesic distance between endpoints
        theta_a, theta_b = actual_path[0], actual_path[-1]
        d_geodesic = self.geodesic_solver.compute_geodesic_distance(
            theta_a, theta_b, g_func, method='shortest_path'
        )
        
        # Actual path length
        d_actual = 0.0
        for i in range(len(actual_path) - 1):
            d_theta = actual_path[i+1] - actual_path[i]
            try:
                g = g_func(0.5 * (actual_path[i] + actual_path[i+1]))
                d_actual += np.sqrt(d_theta @ g @ d_theta)
            except Exception:
                d_actual += np.linalg.norm(d_theta)
        
        if d_actual == 0:
            return 1.0
        
        return d_geodesic / d_actual
    
    def test_geodesic_hypothesis(self, msa_code: Union[str, int],
                                null_model: str = 'randomized',
                                n_permutations: int = 1000,
                                years: Optional[range] = None) -> GeodesicTestResult:
        """
        Statistical test for geodesic hypothesis.
        
        Tests whether an MSA's trajectory is more geodesic-like than
        would be expected by chance under a null model.
        
        Args:
            msa_code: MSA identifier
            null_model: Type of null model:
                       - 'randomized': Random permutations of actual path
                       - 'brownian': Random walk with similar step sizes
                       - 'constrained': Random paths with fixed endpoints
            n_permutations: Number of permutations for p-value
            years: Years to include
            
        Returns:
            GeodesicTestResult with test statistics
        """
        msa_code = int(msa_code)
        
        # Get actual trajectory
        trajectory = self.manifold.embed_trajectory(msa_code, years=years)
        actual_path = trajectory['theta']
        msa_name = trajectory['msa_name']
        
        # Compute actual metrics
        actual_deviation = self.compare_to_geodesic(actual_path)
        actual_efficiency = self.compute_geodesic_efficiency(actual_path)
        
        # Actual path length
        g_func = lambda theta: self.fisher_metric.compute_fisher_metric(
            theta.reshape(1, -1)
        )
        actual_length = self.geodesic_solver.compute_geodesic_distance(
            actual_path[0], actual_path[-1], g_func, method='shortest_path'
        )
        
        # Generate null distribution
        null_deviations = []
        
        for _ in range(n_permutations):
            if null_model == 'randomized':
                null_path = self._generate_randomized_path(actual_path)
            elif null_model == 'brownian':
                null_path = self._generate_brownian_path(actual_path)
            elif null_model == 'constrained':
                null_path = self._generate_constrained_path(actual_path)
            else:
                raise ValueError(f"Unknown null model: {null_model}")
            
            null_dev = self.compare_to_geodesic(null_path)
            null_deviations.append(null_dev)
        
        null_deviations = np.array(null_deviations)
        
        # Compute p-value: probability that null is as or more geodesic
        # (i.e., has as much or less deviation)
        p_value = np.mean(null_deviations <= actual_deviation)
        
        # Determine if significantly geodesic
        is_geodesic = p_value < 0.05
        
        return GeodesicTestResult(
            msa_code=msa_code,
            msa_name=msa_name,
            geodesic_deviation=actual_deviation,
            geodesic_efficiency=actual_efficiency,
            actual_path_length=actual_length,
            geodesic_distance=actual_length * actual_efficiency,
            p_value=p_value,
            is_geodesic=is_geodesic,
            null_model=null_model,
            n_permutations=n_permutations
        )
    
    def _generate_randomized_path(self, actual_path: np.ndarray) -> np.ndarray:
        """Generate randomized path by permuting middle points."""
        if len(actual_path) <= 2:
            return actual_path.copy()
        
        # Keep endpoints fixed, permute interior
        interior = actual_path[1:-1].copy()
        np.random.shuffle(interior)
        
        return np.vstack([actual_path[0], interior, actual_path[-1]])
    
    def _generate_brownian_path(self, actual_path: np.ndarray) -> np.ndarray:
        """Generate Brownian random walk with similar step statistics."""
        n_points = len(actual_path)
        
        # Compute step statistics from actual path
        steps = np.diff(actual_path, axis=0)
        mean_step = np.mean(steps, axis=0)
        std_step = np.std(steps, axis=0)
        
        # Generate random walk
        null_path = [actual_path[0]]
        for _ in range(n_points - 1):
            step = np.random.randn(4) * std_step + mean_step
            null_path.append(null_path[-1] + step)
        
        return np.array(null_path)
    
    def _generate_constrained_path(self, actual_path: np.ndarray) -> np.ndarray:
        """Generate random path with fixed endpoints."""
        n_points = len(actual_path)
        theta_a, theta_b = actual_path[0], actual_path[-1]
        
        # Generate random intermediate points
        t = np.linspace(0, 1, n_points)
        
        # Start with straight line
        straight = np.array([(1 - ti) * theta_a + ti * theta_b for ti in t])
        
        # Add random perturbations
        noise = np.random.randn(n_points, 4) * 0.1
        noise[0] = 0  # Fix start
        noise[-1] = 0  # Fix end
        
        return straight + noise
    
    def identify_forced_deviations(self, msa_codes: Optional[List[int]] = None,
                                   years: Optional[range] = None,
                                   threshold: float = 2.0) -> pd.DataFrame:
        """
        Identify MSAs with significant external forcing.
        
        These are MSAs whose trajectories deviate significantly from geodesics,
        suggesting the influence of external shocks or constraints.
        
        Args:
            msa_codes: List of MSAs to analyze (default: all)
            years: Years to consider
            threshold: Z-score threshold for flagging forced deviations
            
        Returns:
            DataFrame with MSA deviation statistics
        """
        import pandas as pd
        
        if msa_codes is None:
            msa_codes = self.manifold.msa_codes
        
        results = []
        
        for msa_code in msa_codes:
            try:
                result = self.test_geodesic_hypothesis(msa_code, years=years,
                                                        n_permutations=100)
                results.append({
                    'msa_code': result.msa_code,
                    'msa_name': result.msa_name,
                    'geodesic_deviation': result.geodesic_deviation,
                    'geodesic_efficiency': result.geodesic_efficiency,
                    'p_value': result.p_value,
                    'is_geodesic': result.is_geodesic
                })
            except Exception as e:
                warnings.warn(f"Failed to analyze MSA {msa_code}: {e}")
        
        df = pd.DataFrame(results)
        
        if len(df) == 0:
            return df
        
        # Compute z-scores
        df['deviation_zscore'] = np.abs(stats.zscore(df['geodesic_deviation']))
        
        # Flag forced deviations
        df['forced_deviation'] = (
            (df['deviation_zscore'] > threshold) & 
            (~df['is_geodesic'])
        )
        
        # Sort by deviation
        df = df.sort_values('geodesic_deviation', ascending=False)
        
        return df
    
    def compute_trajectory_straightness(self, msa_code: Union[str, int],
                                       years: Optional[range] = None) -> float:
        """
        Compute straightness index of trajectory.
        
        Straightness index S = D_endpoints / L_path
        where D_endpoints is Euclidean distance between endpoints
        and L_path is total path length.
        
        S = 1: Perfectly straight (geodesic in flat space)
        S < 1: Curved path
        """
        trajectory = self.manifold.embed_trajectory(msa_code, years=years)
        path = trajectory['theta']
        
        if len(path) < 2:
            return 1.0
        
        # Endpoint distance
        d_endpoints = np.linalg.norm(path[-1] - path[0])
        
        # Path length
        l_path = np.sum(np.sqrt(np.sum(np.diff(path, axis=0)**2, axis=1)))
        
        if l_path == 0:
            return 1.0
        
        return d_endpoints / l_path
    
    def batch_test(self, msa_codes: Optional[List[int]] = None,
                  null_model: str = 'randomized',
                  n_permutations: int = 100) -> List[GeodesicTestResult]:
        """
        Run geodesic tests on multiple MSAs.
        
        Args:
            msa_codes: List of MSA codes (default: all)
            null_model: Null model type
            n_permutations: Number of permutations
            
        Returns:
            List of GeodesicTestResult objects
        """
        if msa_codes is None:
            msa_codes = self.manifold.msa_codes[:50]  # Sample for speed
        
        results = []
        for msa_code in msa_codes:
            try:
                result = self.test_geodesic_hypothesis(
                    msa_code, null_model=null_model, n_permutations=n_permutations
                )
                results.append(result)
            except Exception as e:
                warnings.warn(f"Failed to test MSA {msa_code}: {e}")
        
        return results


# Convenience functions
def compare_to_geodesic(actual_path: np.ndarray,
                       fisher_metric: Optional[FisherMetric] = None,
                       return_geodesic: bool = False):
    """
    Convenience function to compare path to geodesic.
    """
    if fisher_metric is None:
        fisher_metric = FisherMetric()
    
    # Create dummy manifold for validator
    manifold = DemographicManifold(pd.DataFrame())
    manifold.fisher_metric = fisher_metric
    
    validator = GeodesicValidator(manifold)
    return validator.compare_to_geodesic(actual_path, return_geodesic=return_geodesic)


def test_geodesic_hypothesis(manifold_data: pd.DataFrame,
                            msa_code: Union[str, int],
                            null_model: str = 'randomized',
                            **kwargs) -> GeodesicTestResult:
    """
    Convenience function for single MSA test.
    """
    manifold = DemographicManifold(manifold_data)
    validator = GeodesicValidator(manifold)
    return validator.test_geodesic_hypothesis(msa_code, null_model=null_model, **kwargs)


def identify_forced_deviations(manifold_data: pd.DataFrame,
                              **kwargs) -> pd.DataFrame:
    """
    Convenience function to identify forced deviations.
    """
    manifold = DemographicManifold(manifold_data)
    validator = GeodesicValidator(manifold)
    return validator.identify_forced_deviations(**kwargs)


# Example usage
if __name__ == "__main__":
    import pandas as pd
    
    # Create synthetic test data
    np.random.seed(42)
    
    n_msas = 20
    n_years = 10
    
    data_list = []
    for msa_idx in range(n_msas):
        msa_code = 10000 + msa_idx * 100
        msa_name = f"MSA_{msa_code}"
        
        # Generate trajectories with varying straightness
        base = np.random.rand(4) * [1000, 1, 0.2, 0.5] + [500, 3, 0.4, 0.5]
        
        # Some MSAs have straighter (more geodesic) paths
        straightness = np.random.rand()
        
        for year_idx, year in enumerate(range(2010, 2020)):
            if straightness > 0.5:
                # Straight path
                noise = np.random.randn(4) * 0.01
                direction = np.array([0.1, 0.01, 0.001, 0.01])
            else:
                # Wandering path
                noise = np.random.randn(4) * 0.1
                direction = np.random.randn(4) * 0.05
            
            data_list.append({
                'msa_code': msa_code,
                'msa_name': msa_name,
                'year': year,
                'population_density': base[0] + direction[0] * year_idx + noise[0],
                'age_entropy': base[1] + direction[1] * year_idx + noise[1],
                'income_gini': np.clip(base[2] + direction[2] * year_idx + noise[2], 0.3, 0.7),
                'diversity_shannon': base[3] + direction[3] * year_idx + noise[3]
            })
    
    df = pd.DataFrame(data_list)
    
    # Create manifold and validator
    manifold = DemographicManifold(df)
    validator = GeodesicValidator(manifold)
    
    print("Testing geodesic hypothesis for sample MSAs...")
    
    # Test a few MSAs
    for msa_code in manifold.msa_codes[:5]:
        result = validator.test_geodesic_hypothesis(
            msa_code, null_model='randomized', n_permutations=100
        )
        
        print(f"\n{result.msa_name}:")
        print(f"  Geodesic deviation: {result.geodesic_deviation:.4f}")
        print(f"  Geodesic efficiency: {result.geodesic_efficiency:.4f}")
        print(f"  p-value: {result.p_value:.4f}")
        print(f"  Is geodesic: {result.is_geodesic}")
    
    # Identify forced deviations
    print("\n\nIdentifying forced deviations...")
    deviations = validator.identify_forced_deviations(
        msa_codes=manifold.msa_codes, threshold=1.5
    )
    
    print(f"Found {deviations['forced_deviation'].sum()} MSAs with forced deviations")
    if len(deviations) > 0:
        print(deviations[['msa_name', 'geodesic_deviation', 'forced_deviation']].head())
