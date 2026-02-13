#!/usr/bin/env python3
"""
Example Usage of Information Geometry Package

This script demonstrates how to use the information geometry package
for analyzing demographic flows on statistical manifolds.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd

from src.geometry import (
    FisherMetric,
    GeodesicSolver,
    DemographicManifold,
    GeodesicValidator,
    ManifoldTearingDetector
)


def example_1_basic_fisher_metric():
    """
    Example 1: Compute Fisher information metric for a single year.
    """
    print("=" * 70)
    print("EXAMPLE 1: Basic Fisher Metric Computation")
    print("=" * 70)
    
    # Load data
    df = pd.read_csv('census_data/demographic_profiles_complete.csv')
    
    # Select data for a specific year
    year_data = df[df['year'] == 2019]
    
    # Extract demographic parameters
    theta_names = ['population_density', 'age_entropy', 
                   'income_gini', 'diversity_shannon']
    theta = year_data[theta_names].values
    
    print(f"\nData for {len(theta)} MSAs in 2019")
    print(f"Parameters: {theta_names}")
    
    # Compute Fisher metric
    fisher = FisherMetric()
    g = fisher.compute_fisher_metric(theta, method='empirical')
    
    print(f"\nFisher Information Metric (g_μν):")
    print(g)
    
    # Compute properties
    eigenvalues, eigenvectors = fisher.compute_metric_eigenvalues(g)
    print(f"\nEigenvalues: {eigenvalues}")
    print(f"Condition number: {fisher.condition_number(g):.4f}")
    print(f"Scalar curvature: {fisher.compute_scalar_curvature(g):.6f}")


def example_2_manifold_construction():
    """
    Example 2: Construct demographic manifold and extract trajectories.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Manifold Construction and Trajectory Extraction")
    print("=" * 70)
    
    # Load data and construct manifold
    df = pd.read_csv('census_data/demographic_profiles_complete.csv')
    manifold = DemographicManifold(df)
    
    print(f"\nManifold constructed:")
    print(f"  - {len(manifold.msa_codes)} MSAs")
    print(f"  - Years: {manifold.years[0]} to {manifold.years[-1]}")
    
    # Extract trajectory for a specific MSA
    # Using New York metro area (MSA code 35620) as example
    msa_code = '35620'
    
    try:
        traj = manifold.embed_trajectory(msa_code, years=range(2006, 2024))
        
        print(f"\nTrajectory for {traj['msa_name']}:")
        print(f"  - Years: {traj['years'][0]} to {traj['years'][-1]}")
        print(f"  - Data points: {len(traj['theta'])}")
        print(f"  - Initial θ: {traj['theta'][0]}")
        print(f"  - Final θ: {traj['theta'][-1]}")
        
        # Compute trajectory length
        length = manifold.compute_trajectory_length(traj, method='riemannian')
        print(f"\nTrajectory length: {length:.4f}")
        
        # Compute curvature
        curvatures = manifold.compute_trajectory_curvature(traj)
        print(f"Mean trajectory curvature: {np.mean(curvatures):.6f}")
        
    except ValueError as e:
        print(f"\nMSA {msa_code} not found, using first available MSA")
        msa_code = manifold.msa_codes[0]
        traj = manifold.embed_trajectory(msa_code)
        print(f"Using {traj['msa_name']} instead")


def example_3_geodesic_computation():
    """
    Example 3: Solve geodesic equations and compute distances.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Geodesic Computation")
    print("=" * 70)
    
    # Load data
    df = pd.read_csv('census_data/demographic_profiles_complete.csv')
    year_data = df[df['year'] == 2019]
    theta_names = ['population_density', 'age_entropy', 
                   'income_gini', 'diversity_shannon']
    
    # Select two points
    theta_a = year_data[theta_names].iloc[0].values
    theta_b = year_data[theta_names].iloc[1].values
    
    print(f"\nPoint A: {theta_a}")
    print(f"Point B: {theta_b}")
    
    # Compute geodesic distance
    fisher = FisherMetric()
    solver = GeodesicSolver()
    
    g_func = lambda t: fisher.compute_fisher_metric(t.reshape(1, -1))
    
    geodesic_dist = solver.compute_geodesic_distance(
        theta_a, theta_b, g_func, method='shortest_path'
    )
    
    # Compare to Euclidean distance
    euclidean_dist = np.linalg.norm(theta_b - theta_a)
    
    print(f"\nGeodesic distance: {geodesic_dist:.4f}")
    print(f"Euclidean distance: {euclidean_dist:.4f}")
    print(f"Ratio (geo/euc): {geodesic_dist/euclidean_dist:.4f}")
    
    # Solve full geodesic
    v0 = theta_b - theta_a
    result = solver.solve_geodesic(theta_a, v0, g_func, 
                                  t_span=(0, 1), n_points=20)
    
    print(f"\nGeodesic integration:")
    print(f"  Success: {result['success']}")
    print(f"  Initial point: {result['theta'][0]}")
    print(f"  Final point: {result['theta'][-1]}")
    print(f"  Trajectory shape: {result['theta'].shape}")


def example_4_geodesic_validation():
    """
    Example 4: Validate geodesic hypothesis for an MSA.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Geodesic Hypothesis Testing")
    print("=" * 70)
    
    # Load data
    df = pd.read_csv('census_data/demographic_profiles_complete.csv')
    manifold = DemographicManifold(df)
    validator = GeodesicValidator(manifold)
    
    # Select an MSA to test
    msa_code = manifold.msa_codes[0]
    
    print(f"\nTesting geodesic hypothesis for MSA {msa_code}...")
    
    # Run test (reduced permutations for speed)
    result = validator.test_geodesic_hypothesis(
        msa_code,
        null_model='randomized',
        n_permutations=100
    )
    
    print(f"\nResults for {result.msa_name}:")
    print(f"  Geodesic deviation: {result.geodesic_deviation:.4f}")
    print(f"  Geodesic efficiency: {result.geodesic_efficiency:.4f}")
    print(f"  P-value: {result.p_value:.4f}")
    print(f"  Is geodesic (p<0.05): {result.is_geodesic}")
    
    # Compute straightness
    straightness = validator.compute_trajectory_straightness(msa_code)
    print(f"  Trajectory straightness: {straightness:.4f}")


def example_5_manifold_tearing():
    """
    Example 5: Detect manifold tearing and analyze shocks.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Manifold Tearing Detection")
    print("=" * 70)
    
    # Load data
    df = pd.read_csv('census_data/demographic_profiles_complete.csv')
    manifold = DemographicManifold(df)
    detector = ManifoldTearingDetector(manifold)
    
    # Detect tearing events
    print("\nDetecting manifold tearing events...")
    events = detector.detect_manifold_tearing(threshold_percentile=90)
    
    print(f"\nDetected {len(events)} tearing events:")
    for event in events:
        print(f"\n  Year {event.year}:")
        print(f"    Severity: {event.severity:.4f}")
        print(f"    Curvature jump: {event.curvature_jump:.4f}")
        print(f"    Eigenvalue shift: {event.eigenvalue_shift:.4f}")
        if event.recovery_year:
            print(f"    Recovery year: {event.recovery_year}")
    
    # Correlate with known shocks
    print("\n" + "-" * 70)
    print("Correlating with historical shocks...")
    
    correlations = detector.correlate_tearing_with_shocks(events)
    
    for shock, corr in correlations['event_correlations'].items():
        print(f"\n  {shock} ({corr['shock_year']}):")
        print(f"    Correlated: {corr['is_correlated']}")
        print(f"    Significance: {corr['significance']}")
    
    # COVID-specific analysis
    print("\n" + "-" * 70)
    print("COVID-19 specific analysis...")
    
    covid = detector.detect_covid_tearing()
    
    if 'error' not in covid:
        print(f"\n  Pre-COVID years: {covid['pre_covid_years']}")
        print(f"  COVID years: {covid['covid_years']}")
        
        sev = covid['tearing_severity']
        print(f"\n  Tearing severity:")
        print(f"    Frobenius norm: {sev['frobenius_norm']:.4f}")
        print(f"    Spectral norm: {sev['spectral_norm']:.4f}")
        print(f"    Information change: {sev['information_change']:.4f}")
        print(f"    Eigenvalue shift: {sev['eigenvalue_shift']:.4f}")
        print(f"\n  Significant tearing detected: {covid['is_significant']}")
    
    # Resilience metrics
    print("\n" + "-" * 70)
    print("Resilience metrics...")
    
    resilience = detector.compute_resilience_metrics()
    print(f"\n  Volatility: {resilience.get('volatility', 'N/A'):.4f}")
    print(f"  Persistence: {resilience.get('persistence', 'N/A'):.4f}")
    print(f"  Resilience score: {resilience.get('resilience_score', 'N/A'):.4f}")


def example_6_batch_analysis():
    """
    Example 6: Batch analysis of multiple MSAs.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 6: Batch MSA Analysis")
    print("=" * 70)
    
    # Load data
    df = pd.read_csv('census_data/demographic_profiles_complete.csv')
    manifold = DemographicManifold(df)
    validator = GeodesicValidator(manifold)
    
    # Analyze first 20 MSAs
    sample_msas = manifold.msa_codes[:20]
    
    print(f"\nAnalyzing {len(sample_msas)} MSAs...")
    
    results = []
    for msa in sample_msas:
        try:
            result = validator.test_geodesic_hypothesis(
                msa, null_model='randomized', n_permutations=50
            )
            results.append({
                'msa_code': result.msa_code,
                'msa_name': result.msa_name,
                'deviation': result.geodesic_deviation,
                'efficiency': result.geodesic_efficiency,
                'is_geodesic': result.is_geodesic
            })
        except Exception as e:
            pass
    
    results_df = pd.DataFrame(results)
    
    print(f"\nResults summary:")
    print(f"  MSAs analyzed: {len(results_df)}")
    print(f"  Following geodesic (p<0.05): {results_df['is_geodesic'].sum()}")
    print(f"  Mean efficiency: {results_df['efficiency'].mean():.4f}")
    
    print("\nTop 5 most geodesic:")
    for _, row in results_df.nsmallest(5, 'deviation').iterrows():
        print(f"  {row['msa_name']}: deviation={row['deviation']:.4f}")
    
    print("\nTop 5 most forced:")
    for _, row in results_df.nlargest(5, 'deviation').iterrows():
        print(f"  {row['msa_name']}: deviation={row['deviation']:.4f}")


def run_all_examples():
    """Run all examples in sequence."""
    print("\n")
    print("#" * 70)
    print("# INFORMATION GEOMETRY PACKAGE - EXAMPLE USAGE")
    print("#" * 70)
    
    example_1_basic_fisher_metric()
    example_2_manifold_construction()
    example_3_geodesic_computation()
    example_4_geodesic_validation()
    example_5_manifold_tearing()
    example_6_batch_analysis()
    
    print("\n" + "#" * 70)
    print("# ALL EXAMPLES COMPLETED")
    print("#" * 70)
    print("\n")


if __name__ == "__main__":
    run_all_examples()
