"""
Example Usage: Dissipative Urbanism Thermodynamic Calculations

This script demonstrates how to use the thermodynamic analysis modules
with synthetic data that mimics real MSA population dynamics.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import thermodynamic modules
from entropy_production import (
    compute_entropy_production,
    compute_thermodynamic_affinity,
    compute_total_entropy_production,
    equilibrium_gravity_model,
    decompose_entropy_production,
)

from lyapunov_analysis import (
    compute_lyapunov_functional,
    estimate_attractor,
    compute_dL_dt,
    detect_stability_regimes,
    compute_stability_metrics,
)

from dissipative_structure_test import (
    test_dissipative_structure_criteria,
    classify_urban_regime,
    analyze_msa_dissipative_structure,
    compare_msas_dissipative_character,
)


def generate_synthetic_msa_data(n_msas=10, n_years=24, random_seed=42):
    """
    Generate synthetic MSA data for demonstration.
    
    Creates:
    - Population time series with growth trends and cycles
    - Migration flow matrices based on gravity model
    - Distance matrix
    """
    np.random.seed(random_seed)
    
    years = np.arange(2000, 2000 + n_years)
    
    # Base populations (varying sizes)
    base_pops = np.random.lognormal(12, 1.5, n_msas)  # ~100k to ~5M
    
    # Growth rates (some growing, some declining)
    growth_rates = np.random.normal(0.01, 0.015, n_msas)
    
    # Generate population time series
    populations = np.zeros((n_years, n_msas))
    for i in range(n_msas):
        trend = base_pops[i] * np.exp(growth_rates[i] * np.arange(n_years))
        cycle = 0.05 * base_pops[i] * np.sin(2 * np.pi * np.arange(n_years) / 10)
        noise = np.random.normal(0, 0.02 * base_pops[i], n_years)
        populations[:, i] = trend + cycle + noise
    
    # Ensure positive populations
    populations = np.maximum(populations, 1000)
    
    # Generate distance matrix (random positions in 2D space)
    positions = np.random.rand(n_msas, 2) * 1000  # km
    distances = np.sqrt(
        np.sum((positions[:, None, :] - positions[None, :, :]) ** 2, axis=2)
    )
    np.fill_diagonal(distances, np.inf)
    
    # Generate flow matrices using gravity model with noise
    flows_by_year = {}
    for t in range(n_years):
        pops = populations[t]
        
        # Gravity model: Flow_ij ∝ (P_i * P_j) / d_ij^2
        flow_matrix = np.outer(pops, pops) / (distances ** 2)
        np.fill_diagonal(flow_matrix, 0)
        
        # Add random variation
        noise = np.random.lognormal(0, 0.3, (n_msas, n_msas))
        flow_matrix = flow_matrix * noise
        
        # Make asymmetric (more realistic migration)
        asymmetry = np.random.uniform(0.7, 1.3, (n_msas, n_msas))
        flow_matrix = flow_matrix * asymmetry
        
        flows_by_year[years[t]] = flow_matrix
    
    pops_by_year = {years[t]: populations[t] for t in range(n_years)}
    
    return {
        'years': years,
        'populations': populations,
        'populations_by_year': pops_by_year,
        'flows_by_year': flows_by_year,
        'distances': distances,
    }


def example_1_basic_entropy_production():
    """
    Example 1: Basic entropy production calculation for a single year.
    """
    print("=" * 70)
    print("EXAMPLE 1: Basic Entropy Production Calculation")
    print("=" * 70)
    
    # Simple 3-region system
    flows = np.array([
        [0, 500, 300],
        [450, 0, 250],
        [280, 220, 0]
    ])
    populations = np.array([1000000, 800000, 600000])
    
    # Compute entropy production
    sigma, details = compute_entropy_production(
        flows, populations, equilibrium=None, return_components=True
    )
    
    print(f"\nRegion populations: {populations}")
    print(f"Total population: {populations.sum()}")
    print(f"\nFlow matrix:")
    print(flows)
    
    print(f"\n--- Results ---")
    print(f"Total entropy production σ: {sigma:.2f} people/year")
    print(f"Entropy production by region:")
    for i, s in enumerate(details['sigma_per_region']):
        print(f"  Region {i}: σ_{i} = {s:.2f}")
    
    print(f"\nPopulation shares: {details['population_shares'].round(4)}")
    print(f"Equilibrium shares: {details['equilibrium_shares'].round(4)}")
    
    # Now with gravity model equilibrium
    print("\n--- With Gravity Model Equilibrium ---")
    distances = np.array([
        [0, 100, 200],
        [100, 0, 150],
        [200, 150, 0]
    ])
    p_eq = equilibrium_gravity_model(distances, populations)
    
    sigma2, details2 = compute_entropy_production(
        flows, populations, equilibrium=p_eq, return_components=True
    )
    
    print(f"Equilibrium shares (gravity): {p_eq.round(4)}")
    print(f"Total entropy production: {sigma2:.2f} people/year")
    
    return sigma, details


def example_2_thermodynamic_affinity():
    """
    Example 2: Computing thermodynamic affinities between regions.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Thermodynamic Affinity Calculation")
    print("=" * 70)
    
    # Define two regions with different population distributions
    p = np.array([0.4, 0.3, 0.2, 0.1])  # Actual distribution
    p_eq = np.array([0.25, 0.25, 0.25, 0.25])  # Uniform equilibrium
    
    # Compute affinity matrix
    X = compute_thermodynamic_affinity(
        p[:, None], p[None, :], p_eq[:, None], p_eq[None, :]
    )
    
    print(f"\nActual shares: {p}")
    print(f"Equilibrium shares: {p_eq}")
    print(f"\nAffinity matrix X_ij:")
    print(X.round(4))
    
    print("\nInterpretation:")
    print("- Positive X_ij means region i has higher affinity than j")
    print("- Expected flow direction: from negative to positive affinity")
    
    # Find pairs with highest/lowest affinity
    n = len(p)
    for i in range(n):
        for j in range(i+1, n):
            print(f"  X_{i}{j} = {X[i,j]:.4f}: Region {i} {'attracts from' if X[i,j] > 0 else 'loses to'} region {j}")
    
    return X


def example_3_multi_year_analysis():
    """
    Example 3: Multi-year entropy production analysis.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Multi-Year Entropy Production Analysis")
    print("=" * 70)
    
    # Generate synthetic data
    data = generate_synthetic_msa_data(n_msas=5, n_years=10)
    
    # Compute total entropy production over time
    sigma_by_msa = compute_total_entropy_production(
        data['flows_by_year'],
        data['populations_by_year'],
        equilibrium_model='average',
        return_by_msa=True
    )
    
    print(f"\nGenerated data for {len(data['years'])} years, 5 MSAs")
    print(f"\nSample of entropy production by MSA and year:")
    print(sigma_by_msa.head(10))
    
    # Summary statistics
    summary = sigma_by_msa.groupby('msa_id').agg({
        'entropy_production': ['mean', 'std', 'sum'],
        'sigma_per_capita': 'mean',
        'population': 'mean'
    }).round(4)
    
    print(f"\nSummary by MSA:")
    print(summary)
    
    return sigma_by_msa


def example_4_lyapunov_analysis():
    """
    Example 4: Lyapunov functional and stability analysis.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Lyapunov Functional Analysis")
    print("=" * 70)
    
    # Generate population data for one MSA with subregions
    np.random.seed(42)
    n_years = 24
    n_regions = 3
    years = np.arange(2000, 2000 + n_years)
    
    # Create population series with trend and cycle
    populations = np.zeros((n_years, n_regions))
    base_pops = np.array([500000, 300000, 200000])
    
    for i in range(n_regions):
        growth = 0.01 + i * 0.005  # Different growth rates
        trend = base_pops[i] * (1 + growth) ** np.arange(n_years)
        cycle = 10000 * np.sin(2 * np.pi * np.arange(n_years) / 7)
        populations[:, i] = trend + cycle + np.random.normal(0, 5000, n_years)
    
    print(f"\nAnalyzing {n_regions} subregions over {n_years} years")
    
    # Compute Lyapunov functional
    attractor = estimate_attractor(populations, method='hp_filter', lambda_param=100)
    L_series = np.zeros(n_years)
    
    for t in range(n_years):
        deviation = (populations[t] - attractor[t]) / np.maximum(attractor[t], 1.0)
        L_series[t] = 0.5 * np.sum(deviation ** 2)
    
    print(f"\nLyapunov functional L(t):")
    print(f"  Mean: {L_series.mean():.6f}")
    print(f"  Std: {L_series.std():.6f}")
    print(f"  Range: [{L_series.min():.6f}, {L_series.max():.6f}]")
    
    # Compute derivative
    dL = compute_dL_dt(L_series, window=3, smoothing='savgol')
    
    print(f"\ndL/dt analysis:")
    print(f"  Mean: {dL.mean():.6f}")
    print(f"  Convergent periods (dL/dt < 0): {np.sum(dL < 0)}/{len(dL)} ({100*np.mean(dL < 0):.1f}%)")
    print(f"  Divergent periods (dL/dt > 0): {np.sum(dL > 0)}/{len(dL)} ({100*np.mean(dL > 0):.1f}%)")
    
    # Detect stability regimes
    regimes = detect_stability_regimes(dL, threshold=0, persistence=2)
    print(f"\nDetected stability regimes:")
    print(regimes)
    
    # Full stability metrics
    stability = compute_stability_metrics(populations, years, attractor_method='hp_filter')
    print(f"\nOverall stability assessment:")
    print(f"  Trend: {stability['trend']}")
    print(f"  Stability ratio: {stability['stability_ratio']:.2%}")
    print(f"  Volatility: {stability['volatility']:.6f}")
    
    return L_series, dL, regimes


def example_5_dissipative_structure_test():
    """
    Example 5: Complete dissipative structure classification.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Dissipative Structure Classification")
    print("=" * 70)
    
    # Generate data for multiple MSAs
    np.random.seed(123)
    n_msas = 3
    n_years = 20
    
    msa_results = {}
    
    for msa_idx in range(n_msas):
        # Different characteristics for each MSA
        if msa_idx == 0:
            # Growing, stable MSA
            growth_rate = 0.02
            volatility = 0.01
        elif msa_idx == 1:
            # Declining, unstable MSA
            growth_rate = -0.005
            volatility = 0.03
        else:
            # Cyclical MSA
            growth_rate = 0.005
            volatility = 0.02
        
        # Generate populations
        pops = 1000000 * (1 + growth_rate) ** np.arange(n_years)
        pops = pops * (1 + np.random.normal(0, volatility, n_years))
        
        # Generate entropy production (positive, varying)
        base_sigma = 1000 + msa_idx * 500
        sigma_series = base_sigma + np.random.exponential(200, n_years)
        
        # Generate Lyapunov dynamics
        base_L = 0.1 * (1 + 0.5 * msa_idx)
        L_series = base_L + 0.05 * np.sin(2 * np.pi * np.arange(n_years) / 5)
        dL = compute_dL_dt(L_series, window=3)
        
        # Test criteria
        sigma_dynamic = sigma_series.mean()
        S_static = 100  # Simplified static entropy
        
        criteria = test_dissipative_structure_criteria(
            entropy_production=sigma_series,
            dL_dt=dL,
            sigma_dynamic=sigma_dynamic,
            S_static=S_static,
            lyapunov_convergent_fraction=0.5
        )
        
        # Classify regime
        regime, _ = classify_urban_regime(sigma_dynamic, S_static, return_details=True)
        
        msa_results[f"MSA_{msa_idx+1}"] = {
            'is_dissipative_structure': criteria.is_dissipative_structure,
            'confidence': criteria.confidence_score,
            'entropy_positive': criteria.entropy_production_positive,
            'lyapunov_convergent': criteria.lyapunov_convergent,
            'eta': criteria.dynamic_order_ratio,
            'regime': regime,
        }
        
        print(f"\nMSA_{msa_idx+1}:")
        print(f"  Dissipative structure: {criteria.is_dissipative_structure}")
        print(f"  Confidence: {criteria.confidence_score:.2%}")
        print(f"  η (dynamic order ratio): {criteria.dynamic_order_ratio:.2f}")
        print(f"  Regime: {regime}")
        print(f"  EP positive: {criteria.entropy_production_positive}")
        print(f"  Lyapunov convergent: {criteria.lyapunov_convergent}")
    
    # Comparison
    print("\n--- Comparison ---")
    comparison = compare_msas_dissipative_character({
        k: {
            'is_dissipative_structure': v['is_dissipative_structure'],
            'confidence': v['confidence'],
            'regime_classification': v['regime'],
            'dynamic_order_ratio': v['eta'],
            'mean_entropy_production': 1000,  # Placeholder
            'total_entropy_production': 20000,
            'stability_ratio': 0.6,
            'trend': 'stable',
            'lyapunov_series': np.zeros(n_years),
        }
        for k, v in msa_results.items()
    })
    print(comparison)
    
    return msa_results


def example_6_complete_msa_analysis():
    """
    Example 6: Complete MSA analysis with subregions.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 6: Complete MSA Analysis")
    print("=" * 70)
    
    # Generate synthetic MSA with subregions
    np.random.seed(999)
    n_subregions = 4
    n_years = 15
    years = np.arange(2009, 2009 + n_years)
    
    # Populations for subregions
    populations = np.zeros((n_years, n_subregions))
    base_pops = np.array([400000, 300000, 200000, 150000])
    growth_rates = [0.015, 0.02, 0.005, -0.005]
    
    for i in range(n_subregions):
        trend = base_pops[i] * np.exp(growth_rates[i] * np.arange(n_years))
        cycle = 5000 * np.sin(2 * np.pi * np.arange(n_years) / 8)
        noise = np.random.normal(0, 2000, n_years)
        populations[:, i] = trend + cycle + noise
    
    # Generate flows
    distances = np.array([
        [0, 10, 20, 25],
        [10, 0, 15, 20],
        [20, 15, 0, 10],
        [25, 20, 10, 0]
    ])
    
    flow_matrices = []
    for t in range(n_years):
        pops = populations[t]
        # Gravity model with noise
        flow = np.outer(pops, pops) / (distances + 1) ** 1.5
        np.fill_diagonal(flow, 0)
        noise = np.random.lognormal(0, 0.2, (n_subregions, n_subregions))
        flow = flow * noise
        flow_matrices.append(flow)
    
    # Run complete analysis
    print(f"\nAnalyzing MSA with {n_subregions} subregions over {n_years} years")
    
    results = analyze_msa_dissipative_structure(
        msa_id="Test_MSA_Metro",
        population_series=populations,
        flow_matrix_series=flow_matrices,
        years=years,
        distance_matrix=distances
    )
    
    print(f"\n--- Results ---")
    print(f"MSA ID: {results['msa_id']}")
    print(f"Is dissipative structure: {results['is_dissipative_structure']}")
    print(f"Confidence: {results['confidence']:.2%}")
    print(f"Regime: {results['regime_classification']}")
    print(f"Dynamic order ratio η: {results['dynamic_order_ratio']:.2f}")
    print(f"Mean entropy production: {results['mean_entropy_production']:.2f}")
    print(f"Stability ratio: {results['stability_ratio']:.2%}")
    print(f"Overall trend: {results['trend']}")
    
    print(f"\nRegime history:")
    print(results['regimes'])
    
    return results


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("DISSIPATIVE URBANISM: THERMODYNAMIC CALCULATIONS")
    print("Harvard Master's Thesis - Example Calculations")
    print("=" * 70)
    
    # Run all examples
    example_1_basic_entropy_production()
    example_2_thermodynamic_affinity()
    example_3_multi_year_analysis()
    example_4_lyapunov_analysis()
    example_5_dissipative_structure_test()
    example_6_complete_msa_analysis()
    
    print("\n" + "=" * 70)
    print("All examples completed successfully!")
    print("=" * 70)
