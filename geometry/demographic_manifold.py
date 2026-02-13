"""
Demographic Statistical Manifold Construction

This module provides tools for constructing and analyzing the 4-dimensional
statistical manifold of Metropolitan Statistical Areas (MSAs) based on
demographic data.

The manifold M is parameterized by demographic coordinates:
    θ = (θ¹, θ², θ³, θ⁴) ∈ ℝ⁴
    
where:
    - θ¹: Population density (people per sq km)
    - θ²: Age distribution entropy (bits)
    - θ³: Income inequality (Gini coefficient, 0-1)
    - θ⁴: Racial/ethnic diversity (Shannon index)

Each MSA traces a trajectory θ(t) on this manifold over time, and the
Fisher information metric g_μν(θ) defines a Riemannian geometry where
distances correspond to information-theoretic differences.

Key Concepts:
-------------
1. Manifold construction: Building the parameter space from raw data
2. Trajectory embedding: Mapping MSA time series to manifold paths
3. Path length: Computing information distance traveled by MSAs
4. Neighborhood analysis: Finding MSAs with similar demographic profiles

Usage:
------
    from demographic_manifold import DemographicManifold
    
    # Load data and construct manifold
    manifold = DemographicManifold.from_csv('demographic_data.csv')
    
    # Extract MSA trajectory
    trajectory = manifold.embed_trajectory('35620', years=range(2006, 2024))
    
    # Compute trajectory length
    length = manifold.compute_trajectory_length(trajectory)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Callable
from pathlib import Path
import warnings

from .fisher_metric import FisherMetric
from .geodesic_solver import GeodesicSolver


class DemographicManifold:
    """
    4-dimensional statistical manifold for demographic analysis.
    
    Attributes:
        data (pd.DataFrame): Raw demographic data
        years (list): Available years in dataset
        msa_codes (list): All MSA codes
        msa_names (dict): Mapping from codes to names
        fisher_metric (FisherMetric): Metric calculator
        geodesic_solver (GeodesicSolver): Geodesic solver
        cache (dict): Cache for computed quantities
    """
    
    THETA_NAMES = ['population_density', 'age_entropy', 'income_gini', 'diversity_shannon']
    THETA_LABELS = {
        'population_density': r'$\theta^1$ (Population Density)',
        'age_entropy': r'$\theta^2$ (Age Entropy)',
        'income_gini': r'$\theta^3$ (Income Gini)',
        'diversity_shannon': r'$\theta^4$ (Diversity Index)'
    }
    
    def __init__(self, data: pd.DataFrame,
                 fisher_metric: Optional[FisherMetric] = None,
                 geodesic_solver: Optional[GeodesicSolver] = None):
        """
        Initialize demographic manifold from data.
        
        Args:
            data: DataFrame with columns [msa_code, msa_name, year, 
                  population_density, age_entropy, income_gini, diversity_shannon]
            fisher_metric: Optional FisherMetric instance
            geodesic_solver: Optional GeodesicSolver instance
        """
        self.data = data.copy()
        self.fisher_metric = fisher_metric or FisherMetric()
        self.geodesic_solver = geodesic_solver or GeodesicSolver()
        self.cache = {}
        
        # Extract metadata
        self.years = sorted(self.data['year'].unique())
        self.msa_codes = sorted(self.data['msa_code'].unique())
        self.msa_names = dict(zip(self.data['msa_code'], self.data['msa_name']))
        
        # Validate data
        self._validate_data()
        
    def _validate_data(self):
        """Validate that required columns are present."""
        required = ['msa_code', 'msa_name', 'year'] + self.THETA_NAMES
        missing = [col for col in required if col not in self.data.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
    
    @classmethod
    def from_csv(cls, filepath: Union[str, Path], **kwargs) -> 'DemographicManifold':
        """
        Construct manifold from CSV file.
        
        Args:
            filepath: Path to CSV file with demographic data
            **kwargs: Additional arguments for pd.read_csv
            
        Returns:
            DemographicManifold instance
        """
        data = pd.read_csv(filepath, **kwargs)
        return cls(data)
    
    def construct_manifold(self, years: Optional[List[int]] = None,
                          smoothing: Optional[str] = None) -> Dict:
        """
        Construct manifold representation from MSA demographic data.
        
        This organizes the data into a structured format suitable for
        geometric analysis.
        
        Args:
            years: Specific years to include (default: all)
            smoothing: Smoothing method ('spline', 'moving_average', or None)
            
        Returns:
            manifold_data: Dictionary containing:
                - 'points': All (θ¹, θ², θ³, θ⁴) points
                - 'msa_index': Mapping from MSA code to point indices
                - 'year_index': Mapping from year to point indices
                - 'metrics': Fisher metrics at each point
        """
        if years is None:
            years = self.years
        
        # Filter data
        df = self.data[self.data['year'].isin(years)].copy()
        
        # Apply smoothing if requested
        if smoothing:
            df = self._smooth_trajectories(df, method=smoothing)
        
        # Extract points
        points = df[self.THETA_NAMES].values
        
        # Create index mappings
        msa_index = {}
        for msa in df['msa_code'].unique():
            mask = df['msa_code'] == msa
            msa_index[msa] = np.where(mask)[0].tolist()
        
        year_index = {}
        for year in df['year'].unique():
            mask = df['year'] == year
            year_index[year] = np.where(mask)[0].tolist()
        
        # Compute Fisher metrics for each year
        metrics = {}
        for year in years:
            year_data = df[df['year'] == year][self.THETA_NAMES].values
            if len(year_data) > 0:
                metrics[year] = self.fisher_metric.compute_fisher_metric(year_data)
        
        manifold_data = {
            'points': points,
            'msa_index': msa_index,
            'year_index': year_index,
            'metrics': metrics,
            'df': df,
            'years': years
        }
        
        return manifold_data
    
    def _smooth_trajectories(self, df: pd.DataFrame, 
                            method: str = 'spline',
                            window: int = 3) -> pd.DataFrame:
        """
        Smooth MSA trajectories to reduce noise.
        
        Args:
            df: DataFrame with demographic data
            method: Smoothing method
            window: Window size for moving average
            
        Returns:
            Smoothed DataFrame
        """
        df_smooth = df.copy()
        
        for msa in df['msa_code'].unique():
            mask = df['msa_code'] == msa
            msa_data = df[mask].sort_values('year')
            
            if len(msa_data) < window:
                continue
            
            for col in self.THETA_NAMES:
                if method == 'moving_average':
                    smoothed = msa_data[col].rolling(window=window, 
                                                     center=True, 
                                                     min_periods=1).mean()
                    df_smooth.loc[mask, col] = smoothed.values
                    
                elif method == 'spline' and len(msa_data) >= 4:
                    from scipy.interpolate import UnivariateSpline
                    years = msa_data['year'].values
                    values = msa_data[col].values
                    
                    try:
                        spline = UnivariateSpline(years, values, s=len(years))
                        df_smooth.loc[mask, col] = spline(years)
                    except Exception:
                        pass  # Keep original values
        
        return df_smooth
    
    def embed_trajectory(self, msa_code: Union[str, int],
                        years: Optional[range] = None,
                        normalize: bool = False) -> Dict:
        """
        Extract trajectory θ(t) for a specific MSA.
        
        Args:
            msa_code: MSA identifier (e.g., '35620' for New York)
            years: Range of years to include (default: all available)
            normalize: Whether to normalize trajectory coordinates
            
        Returns:
            trajectory: Dictionary containing:
                - 'theta': Array of shape (n_years, 4) with coordinates
                - 'years': Array of years
                - 'msa_code': MSA code
                - 'msa_name': MSA name
                - 'theta_dot': Time derivatives (velocities)
                - 'theta_ddot': Accelerations
        """
        msa_code = int(msa_code)
        
        # Filter data for this MSA
        msa_data = self.data[self.data['msa_code'] == msa_code].sort_values('year')
        
        if len(msa_data) == 0:
            raise ValueError(f"MSA code {msa_code} not found in data")
        
        # Filter by years if specified
        if years is not None:
            msa_data = msa_data[msa_data['year'].isin(years)]
        
        if len(msa_data) == 0:
            raise ValueError(f"No data for MSA {msa_code} in specified years")
        
        # Extract coordinates
        theta = msa_data[self.THETA_NAMES].values
        year_array = msa_data['year'].values
        
        # Compute derivatives
        if len(theta) > 1:
            # Time differences (assume annual data)
            dt = np.diff(year_array)
            
            # Velocity: finite differences
            theta_dot = np.zeros_like(theta)
            theta_dot[1:] = np.diff(theta, axis=0) / dt.reshape(-1, 1)
            theta_dot[0] = theta_dot[1]  # Forward fill
            
            # Acceleration
            theta_ddot = np.zeros_like(theta)
            if len(theta) > 2:
                theta_ddot[2:] = np.diff(theta_dot[1:], axis=0) / dt[1:].reshape(-1, 1)
                theta_ddot[:2] = theta_ddot[2]  # Forward fill
        else:
            theta_dot = np.zeros_like(theta)
            theta_ddot = np.zeros_like(theta)
        
        # Normalize if requested
        if normalize:
            theta, theta_dot, theta_ddot = self._normalize_trajectory(
                theta, theta_dot, theta_ddot
            )
        
        trajectory = {
            'theta': theta,
            'years': year_array,
            'msa_code': msa_code,
            'msa_name': self.msa_names.get(msa_code, 'Unknown'),
            'theta_dot': theta_dot,
            'theta_ddot': theta_ddot
        }
        
        return trajectory
    
    def _normalize_trajectory(self, theta: np.ndarray, 
                             theta_dot: np.ndarray,
                             theta_ddot: np.ndarray) -> Tuple[np.ndarray, ...]:
        """
        Normalize trajectory coordinates to [0, 1] range.
        """
        theta_norm = theta.copy()
        theta_dot_norm = theta_dot.copy()
        theta_ddot_norm = theta_ddot.copy()
        
        for i in range(4):
            min_val = np.min(theta[:, i])
            max_val = np.max(theta[:, i])
            
            if max_val > min_val:
                scale = max_val - min_val
                theta_norm[:, i] = (theta[:, i] - min_val) / scale
                theta_dot_norm[:, i] = theta_dot[:, i] / scale
                theta_ddot_norm[:, i] = theta_ddot[:, i] / scale
        
        return theta_norm, theta_dot_norm, theta_ddot_norm
    
    def compute_trajectory_length(self, trajectory: Dict,
                                  method: str = 'riemannian') -> float:
        """
        Compute integrated path length along trajectory.
        
        The length is computed as:
            L = ∫ √(g_μν θ̇^μ θ̇^ν) dt
        
        Args:
            trajectory: Trajectory dictionary from embed_trajectory()
            method: 'riemannian' (with metric) or 'euclidean'
            
        Returns:
            length: Scalar path length
        """
        theta = trajectory['theta']
        theta_dot = trajectory['theta_dot']
        years = trajectory['years']
        
        if len(theta) < 2:
            return 0.0
        
        if method == 'euclidean':
            # Simple Euclidean distance
            return np.sum(np.sqrt(np.sum(np.diff(theta, axis=0)**2, axis=1)))
        
        elif method == 'riemannian':
            # Riemannian distance with Fisher metric
            length = 0.0
            
            for i in range(len(theta) - 1):
                # Midpoint for metric evaluation
                theta_mid = 0.5 * (theta[i] + theta[i+1])
                
                # Get metric at this point
                try:
                    g = self.fisher_metric.compute_fisher_metric(
                        theta_mid.reshape(1, -1)
                    )
                except Exception:
                    g = np.eye(4)
                
                # ds² = g_μν dθ^μ dθ^ν
                d_theta = theta[i+1] - theta[i]
                ds_sq = d_theta @ g @ d_theta
                
                if ds_sq > 0:
                    length += np.sqrt(ds_sq)
            
            return length
        
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def compute_trajectory_curvature(self, trajectory: Dict) -> np.ndarray:
        """
        Compute curvature of trajectory at each point.
        
        Returns the norm of acceleration vector in the metric sense.
        """
        theta = trajectory['theta']
        theta_ddot = trajectory['theta_ddot']
        
        curvatures = np.zeros(len(theta))
        
        for i in range(len(theta)):
            try:
                g = self.fisher_metric.compute_fisher_metric(
                    theta[i].reshape(1, -1)
                )
                # Curvature = ||θ̈||_g = √(θ̈^μ g_μν θ̈^ν)
                curvatures[i] = np.sqrt(theta_ddot[i] @ g @ theta_ddot[i])
            except Exception:
                curvatures[i] = np.linalg.norm(theta_ddot[i])
        
        return curvatures
    
    def find_nearest_neighbors(self, msa_code: Union[str, int],
                              year: Optional[int] = None,
                              k: int = 5,
                              metric: str = 'euclidean') -> pd.DataFrame:
        """
        Find k nearest MSAs in demographic space.
        
        Args:
            msa_code: Reference MSA
            year: Specific year (default: latest available)
            k: Number of neighbors
            metric: Distance metric ('euclidean' or 'riemannian')
            
        Returns:
            DataFrame with neighbor information
        """
        msa_code = int(msa_code)
        
        # Get reference point
        if year is None:
            ref_data = self.data[self.data['msa_code'] == msa_code]
            if len(ref_data) > 0:
                ref_point = ref_data[self.THETA_NAMES].iloc[-1].values
                year = ref_data['year'].iloc[-1]
            else:
                raise ValueError(f"MSA {msa_code} not found")
        else:
            ref_data = self.data[(self.data['msa_code'] == msa_code) & 
                                (self.data['year'] == year)]
            if len(ref_data) == 0:
                raise ValueError(f"MSA {msa_code} not found for year {year}")
            ref_point = ref_data[self.THETA_NAMES].iloc[0].values
        
        # Get all MSAs for this year
        year_data = self.data[self.data['year'] == year].copy()
        
        # Compute distances
        if metric == 'euclidean':
            points = year_data[self.THETA_NAMES].values
            distances = np.sqrt(np.sum((points - ref_point)**2, axis=1))
        else:
            # Riemannian distance
            g = self.fisher_metric.compute_fisher_metric(
                year_data[self.THETA_NAMES].values
            )
            points = year_data[self.THETA_NAMES].values
            diff = points - ref_point
            distances = np.sqrt(np.sum(diff @ g * diff, axis=1))
        
        year_data['distance'] = distances
        
        # Sort and exclude self
        neighbors = year_data[year_data['msa_code'] != msa_code].nsmallest(k, 'distance')
        
        return neighbors[['msa_code', 'msa_name', 'year'] + self.THETA_NAMES + ['distance']]
    
    def compute_manifold_statistics(self, years: Optional[List[int]] = None) -> Dict:
        """
        Compute summary statistics of the manifold.
        
        Returns:
            Dictionary with statistics including:
            - Metric eigenvalue distributions
            - Average trajectory lengths
            - Curvature statistics
        """
        if years is None:
            years = self.years
        
        stats = {
            'years': years,
            'n_msas': len(self.msa_codes),
            'metric_eigenvalues': [],
            'avg_trajectory_length': 0.0,
            'total_data_points': 0
        }
        
        # Compute metric statistics for each year
        for year in years:
            year_data = self.data[self.data['year'] == year][self.THETA_NAMES].values
            if len(year_data) > 0:
                g = self.fisher_metric.compute_fisher_metric(year_data)
                eigenvals = np.linalg.eigvalsh(g)
                stats['metric_eigenvalues'].append(eigenvals)
        
        # Compute average trajectory length
        total_length = 0.0
        n_trajectories = 0
        
        for msa in self.msa_codes[:100]:  # Sample for speed
            try:
                traj = self.embed_trajectory(msa, years=years)
                length = self.compute_trajectory_length(traj)
                total_length += length
                n_trajectories += 1
            except Exception:
                pass
        
        if n_trajectories > 0:
            stats['avg_trajectory_length'] = total_length / n_trajectories
        
        stats['total_data_points'] = len(self.data)
        
        return stats
    
    def get_major_msas(self, n: int = 20, 
                      by: str = 'population') -> List[int]:
        """
        Get codes for major MSAs by population or other criteria.
        
        Args:
            n: Number of MSAs to return
            by: Sorting criterion ('population' or 'name')
            
        Returns:
            List of MSA codes
        """
        if by == 'population' and 'population' in self.data.columns:
            latest_year = max(self.years)
            latest_data = self.data[self.data['year'] == latest_year]
            top_msas = latest_data.nlargest(n, 'population')
            return top_msas['msa_code'].tolist()
        else:
            # Sort by name
            return sorted(self.msa_codes)[:n]


# Convenience functions
def construct_manifold(msa_demographics: pd.DataFrame,
                      **kwargs) -> DemographicManifold:
    """
    Convenience function to construct manifold from DataFrame.
    """
    return DemographicManifold(msa_demographics, **kwargs)


def embed_trajectory(msa_demographics: pd.DataFrame,
                    msa_code: Union[str, int],
                    years: Optional[range] = None,
                    **kwargs) -> Dict:
    """
    Convenience function to extract single trajectory.
    """
    manifold = DemographicManifold(msa_demographics)
    return manifold.embed_trajectory(msa_code, years, **kwargs)


def compute_trajectory_length(trajectory: Dict, **kwargs) -> float:
    """
    Convenience function to compute trajectory length.
    """
    # Need a manifold instance for Riemannian metric
    manifold = DemographicManifold(pd.DataFrame())
    return manifold.compute_trajectory_length(trajectory, **kwargs)


# Example usage
if __name__ == "__main__":
    # Create synthetic data for testing
    np.random.seed(42)
    
    n_msas = 50
    n_years = 18
    
    data_list = []
    for msa_idx in range(n_msas):
        msa_code = 10000 + msa_idx * 100
        msa_name = f"MSA_{msa_code}"
        
        # Generate trajectory with trend
        base_density = np.random.lognormal(7, 0.5)
        base_age_ent = np.random.normal(3.5, 0.2)
        base_gini = np.random.beta(2, 2) * 0.15 + 0.4
        base_diversity = np.random.exponential(0.4)
        
        for year_idx, year in enumerate(range(2006, 2024)):
            data_list.append({
                'msa_code': msa_code,
                'msa_name': msa_name,
                'year': year,
                'population_density': base_density * (1 + 0.02 * year_idx + 0.1 * np.random.randn()),
                'age_entropy': base_age_ent + 0.01 * year_idx + 0.05 * np.random.randn(),
                'income_gini': np.clip(base_gini + 0.002 * year_idx + 0.01 * np.random.randn(), 0.3, 0.7),
                'diversity_shannon': base_diversity * (1 + 0.03 * year_idx) + 0.1 * np.random.randn()
            })
    
    df = pd.DataFrame(data_list)
    
    # Construct manifold
    manifold = DemographicManifold(df)
    
    print(f"Manifold constructed with {len(manifold.msa_codes)} MSAs")
    print(f"Years: {manifold.years[0]} - {manifold.years[-1]}")
    
    # Extract trajectory
    traj = manifold.embed_trajectory(manifold.msa_codes[0])
    print(f"\nTrajectory for {traj['msa_name']}:")
    print(f"  Years: {traj['years'][0]} - {traj['years'][-1]}")
    print(f"  Initial θ: {traj['theta'][0]}")
    print(f"  Final θ: {traj['theta'][-1]}")
    
    # Compute length
    length = manifold.compute_trajectory_length(traj)
    print(f"  Trajectory length: {length:.4f}")
    
    # Find neighbors
    neighbors = manifold.find_nearest_neighbors(manifold.msa_codes[0], k=3)
    print(f"\nNearest neighbors:")
    print(neighbors[['msa_name', 'distance']])
