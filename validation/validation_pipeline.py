"""
Validation Pipeline for Dissipative Urbanism Thesis

This module orchestrates the comprehensive validation framework including:
1. Null Model comparisons (Equilibrium and Substantialist)
2. Sensitivity analysis (Census undercount, unmeasured flows)
3. Spatial validation (Moran's I, spatial regression)

Generates validation report with p-values and robustness scores.
"""

import numpy as np
import pandas as pd
import os
import sys
from typing import Dict, List, Optional, Tuple, Callable
from datetime import datetime
import warnings

# Import validation modules
from .null_models import (
    randomize_flows_preserving_marginals,
    fit_gravity_model,
    gravity_model_predictions,
    compare_to_null_models,
    compute_entropy_production
)
from .sensitivity_analysis import (
    perturb_undercount,
    perturb_unmeasured_flows,
    test_classification_robustness,
    compute_classification_stability_score
)
from .spatial_validation import (
    compute_moran_i,
    spatial_regression,
    control_for_spatial_autocorrelation,
    create_spatial_weights_matrix
)


def run_full_validation(
    data: Dict,
    n_permutations: int = 1000,
    random_state: int = 42,
    output_dir: Optional[str] = None
) -> Dict:
    """
    Run full validation pipeline for thermodynamic findings.
    
    Parameters:
    -----------
    data : Dict
        Dictionary containing:
        - 'flow_matrix': Migration flow matrix (n x n)
        - 'populations': Population vector (n,)
        - 'distances': Geographic distance matrix (n x n)
        - 'coordinates': Coordinates (n x 2) [optional]
        - 'geodesic_distances': Geodesic distances (n x n) [optional]
        - 'msa_codes': List of MSA identifiers [optional]
        - 'entropy_production': Pre-computed entropy production (n,) [optional]
    n_permutations : int
        Number of null model permutations
    random_state : int
        Random seed for reproducibility
    output_dir : str, optional
        Directory to save output files
        
    Returns:
    --------
    Dict
        Complete validation results
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    print("=" * 70)
    print("DISSIPATIVE URBANISM - COMPREHENSIVE VALIDATION PIPELINE")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Number of MSAs: {len(data.get('populations', []))}")
    print(f"Null model permutations: {n_permutations}")
    print()
    
    results = {
        'timestamp': datetime.now().isoformat(),
        'n_msas': len(data.get('populations', [])),
        'n_permutations': n_permutations,
        'null_model_1': {},
        'null_model_2': {},
        'sensitivity_analysis': {},
        'spatial_validation': {}
    }
    
    # Extract data
    flow_matrix = data.get('flow_matrix')
    populations = data.get('populations')
    distances = data.get('distances')
    coordinates = data.get('coordinates')
    geodesic_distances = data.get('geodesic_distances')
    msa_codes = data.get('msa_codes', [f"MSA_{i}" for i in range(len(populations))])
    
    # Compute observed entropy production if not provided
    if 'entropy_production' in data:
        observed_sigma_per_region = data['entropy_production']
        observed_sigma_total = np.sum(observed_sigma_per_region)
    else:
        from ..thermodynamics.entropy_production import compute_entropy_production as ep_calc
        observed_sigma_total, components = ep_calc(
            flow_matrix, populations, return_components=True
        )
        observed_sigma_per_region = components['sigma_per_region']
    
    results['observed_entropy_production'] = {
        'total': float(observed_sigma_total),
        'per_region': observed_sigma_per_region.tolist(),
        'mean': float(np.mean(observed_sigma_per_region)),
        'std': float(np.std(observed_sigma_per_region))
    }
    
    # ============================================================
    # NULL MODEL 1: Equilibrium (Randomized Flows)
    # ============================================================
    print("\n" + "=" * 70)
    print("NULL MODEL 1: Equilibrium (Randomized Flows)")
    print("=" * 70)
    print("Testing if σ_obs > σ_null (entropy production higher than random)")
    print()
    
    print(f"Generating {n_permutations} randomized flow matrices...")
    null_model_1_results = randomize_flows_preserving_marginals(
        flow_matrix,
        n_permutations=n_permutations,
        method='ipf',
        random_state=random_state
    )
    
    # Compute entropy production for each randomized matrix
    print("Computing entropy production for null models...")
    null_entropies_total = []
    null_entropies_per_region = []
    
    for i, rand_matrix in enumerate(null_model_1_results['randomized_matrices']):
        if i % 100 == 0:
            print(f"  Progress: {i}/{n_permutations}")
        
        from ..thermodynamics.entropy_production import compute_entropy_production as ep_calc
        try:
            sigma_total, components = ep_calc(
                rand_matrix, populations, return_components=True
            )
            null_entropies_total.append(sigma_total)
            null_entropies_per_region.append(components['sigma_per_region'])
        except Exception as e:
            warnings.warn(f"Failed to compute entropy for null model {i}: {e}")
            null_entropies_total.append(0)
    
    null_entropies_total = np.array(null_entropies_total)
    null_entropies_per_region = np.array(null_entropies_per_region)
    
    # Compare observed to null distribution
    null_dist = {
        'values': null_entropies_total,
        'mean': np.mean(null_entropies_total),
        'std': np.std(null_entropies_total)
    }
    
    comparison = compare_to_null_models(
        {'entropy_production': observed_sigma_total},
        null_dist,
        test_type='greater'
    )
    
    # Per-region null comparison
    per_region_p_values = []
    per_region_z_scores = []
    for i in range(len(populations)):
        null_region = null_entropies_per_region[:, i]
        observed_region = observed_sigma_per_region[i]
        
        if np.std(null_region) > 0:
            z = (observed_region - np.mean(null_region)) / np.std(null_region)
            p = np.mean(null_region >= observed_region)
        else:
            z = 0
            p = 1.0
        
        per_region_p_values.append(p)
        per_region_z_scores.append(z)
    
    per_region_p_values = np.array(per_region_p_values)
    per_region_z_scores = np.array(per_region_z_scores)
    
    # Classify MSAs based on null comparison
    # p < 0.05 and z > 0: Significantly higher than null (dissipative)
    # p >= 0.05 or z <= 0: Not significantly different from null (near-equilibrium)
    classifications = np.where(
        (per_region_p_values < 0.05) & (per_region_z_scores > 0),
        'dissipative',
        'near_equilibrium'
    )
    
    n_dissipative = np.sum(classifications == 'dissipative')
    n_equilibrium = np.sum(classifications == 'near_equilibrium')
    
    results['null_model_1'] = {
        'observed_total': float(observed_sigma_total),
        'null_mean': float(np.mean(null_entropies_total)),
        'null_std': float(np.std(null_entropies_total)),
        'null_95_ci': [
            float(np.percentile(null_entropies_total, 2.5)),
            float(np.percentile(null_entropies_total, 97.5))
        ],
        'z_score': float(comparison['entropy_production']['z_score']),
        'p_value': float(comparison['entropy_production']['p_value']),
        'is_significant': bool(comparison['entropy_production']['is_significant']),
        'effect_size': comparison['entropy_production']['effect_size'],
        'per_region': {
            'p_values': per_region_p_values.tolist(),
            'z_scores': per_region_z_scores.tolist(),
            'classifications': classifications.tolist()
        },
        'classification_counts': {
            'dissipative': int(n_dissipative),
            'near_equilibrium': int(n_equilibrium)
        },
        'conclusion': (
            "Significantly non-equilibrium" 
            if comparison['entropy_production']['is_significant'] 
            else "Not significantly different from equilibrium"
        )
    }
    
    print(f"\nResults:")
    print(f"  Observed σ: {observed_sigma_total:.4f}")
    print(f"  Null mean σ: {np.mean(null_entropies_total):.4f} ± {np.std(null_entropies_total):.4f}")
    print(f"  Z-score: {comparison['entropy_production']['z_score']:.4f}")
    print(f"  P-value: {comparison['entropy_production']['p_value']:.6f}")
    print(f"  Effect size: {comparison['entropy_production']['effect_size']}")
    print(f"  Classifications: {n_dissipative} dissipative, {n_equilibrium} near-equilibrium")
    print(f"  Conclusion: {results['null_model_1']['conclusion']}")
    
    # ============================================================
    # NULL MODEL 2: Substantialist (Static Gravity Model)
    # ============================================================
    print("\n" + "=" * 70)
    print("NULL MODEL 2: Substantialist (Static Gravity Model)")
    print("=" * 70)
    print("Testing if geodesic distances explain variance beyond geographic distance")
    print()
    
    print("Fitting gravity model parameters...")
    gravity_fit = fit_gravity_model(flow_matrix, distances, populations)
    
    # Generate gravity model predictions
    gravity_flows = gravity_model_predictions(
        distances, populations, gravity_fit['best_params']
    )
    
    # Compute R² for gravity model
    mask = flow_matrix > 0
    if mask.sum() > 0:
        ss_res_gravity = np.sum((flow_matrix[mask] - gravity_flows[mask])**2)
        ss_tot = np.sum((flow_matrix[mask] - flow_matrix[mask].mean())**2)
        r2_gravity = 1 - ss_res_gravity / ss_tot if ss_tot > 0 else 0
    else:
        r2_gravity = 0
    
    # Test if geodesic distances add explanatory power
    if geodesic_distances is not None:
        print("Testing geodesic vs geographic distance models...")
        
        # Flatten for regression
        mask_flat = mask.flatten()
        flows_flat = flow_matrix.flatten()[mask_flat]
        
        # Log transforms
        log_flows = np.log(np.maximum(flows_flat, 1e-10))
        log_geo_dist = np.log(np.maximum(distances.flatten()[mask_flat], 1e-10))
        log_geodesic = np.log(np.maximum(geodesic_distances.flatten()[mask_flat], 1e-10))
        
        # Model 1: Geographic distance only
        X_geo = np.column_stack([log_geo_dist, np.ones(len(log_flows))])
        beta_geo = np.linalg.lstsq(X_geo, log_flows, rcond=None)[0]
        y_pred_geo = X_geo @ beta_geo
        ss_res_geo = np.sum((log_flows - y_pred_geo)**2)
        ss_tot = np.sum((log_flows - log_flows.mean())**2)
        r2_geo_only = 1 - ss_res_geo / ss_tot if ss_tot > 0 else 0
        
        # Model 2: Both distances
        X_both = np.column_stack([log_geo_dist, log_geodesic, np.ones(len(log_flows))])
        beta_both = np.linalg.lstsq(X_both, log_flows, rcond=None)[0]
        y_pred_both = X_both @ beta_both
        ss_res_both = np.sum((log_flows - y_pred_both)**2)
        r2_both = 1 - ss_res_both / ss_tot if ss_tot > 0 else 0
        
        # F-test for additional variance explained
        n = len(log_flows)
        p_geo = 1  # number of geo params
        p_both = 2  # number of both params
        
        f_stat = ((ss_res_geo - ss_res_both) / (p_both - p_geo)) / (ss_res_both / (n - p_both - 1))
        from scipy.stats import f as f_dist
        p_incremental = 1 - f_dist.cdf(f_stat, p_both - p_geo, n - p_both - 1)
        
        additional_variance = r2_both - r2_geo_only
        geodesic_significant = p_incremental < 0.05
        
        results['null_model_2'] = {
            'gravity_model': {
                'best_params': gravity_fit['best_params'],
                'rmse': float(gravity_fit['best_rmse']),
                'r2': float(r2_gravity)
            },
            'processual_vs_substantialist': {
                'r2_geographic_only': float(r2_geo_only),
                'r2_with_geodesic': float(r2_both),
                'additional_variance_explained': float(additional_variance),
                'f_statistic': float(f_stat),
                'p_incremental': float(p_incremental),
                'geodesic_significant': bool(geodesic_significant),
                'conclusion': (
                    'Processual regime (geodesic adds explanatory power)'
                    if geodesic_significant 
                    else 'Substantialist regime (geographic sufficient)'
                )
            }
        }
        
        print(f"\nResults:")
        print(f"  Gravity model R²: {r2_gravity:.4f}")
        print(f"  Geographic-only R²: {r2_geo_only:.4f}")
        print(f"  With geodesic R²: {r2_both:.4f}")
        print(f"  Additional variance: {additional_variance:.4f}")
        print(f"  F-statistic: {f_stat:.4f}")
        print(f"  P-value (incremental): {p_incremental:.6f}")
        print(f"  Conclusion: {results['null_model_2']['processual_vs_substantialist']['conclusion']}")
    else:
        results['null_model_2'] = {
            'gravity_model': {
                'best_params': gravity_fit['best_params'],
                'rmse': float(gravity_fit['best_rmse']),
                'r2': float(r2_gravity)
            },
            'processual_vs_substantialist': {
                'note': 'Geodesic distances not provided',
                'conclusion': 'Cannot test processual vs substantialist'
            }
        }
        
        print(f"\nResults:")
        print(f"  Gravity model R²: {r2_gravity:.4f}")
        print(f"  Note: Geodesic distances not provided")
    
    # ============================================================
    # SENSITIVITY ANALYSIS
    # ============================================================
    print("\n" + "=" * 70)
    print("SENSITIVITY ANALYSIS")
    print("=" * 70)
    print("Testing robustness to Census undercount and unmeasured flows")
    print()
    
    # Test Census undercount
    print("Testing Census undercount scenarios (2%, 3%, 5%)...")
    undercount_results = perturb_undercount(
        populations,
        undercount_rates=[0.02, 0.03, 0.05],
        random_state=random_state
    )
    
    # Test unmeasured flows
    print("Testing unmeasured flow scenarios (0%, 5%, 10%, 15%)...")
    unmeasured_results = perturb_unmeasured_flows(
        flow_matrix,
        perturbation_rates=[0.0, 0.05, 0.10, 0.15],
        random_state=random_state
    )
    
    # Compute entropy production for each undercount scenario
    undercount_sigmas = {}
    for scenario_name, scenario_data in undercount_results['scenarios'].items():
        adjusted_pops = scenario_data['adjusted_populations']
        from ..thermodynamics.entropy_production import compute_entropy_production as ep_calc
        
        try:
            sigma_total, components = ep_calc(
                flow_matrix, adjusted_pops, return_components=True
            )
            undercount_sigmas[scenario_name] = {
                'total_sigma': float(sigma_total),
                'mean_per_region': float(np.mean(components['sigma_per_region'])),
                'percent_change': float((sigma_total - observed_sigma_total) / observed_sigma_total * 100)
            }
        except Exception as e:
            warnings.warn(f"Failed to compute for undercount {scenario_name}: {e}")
            undercount_sigmas[scenario_name] = {'error': str(e)}
    
    # Compute entropy production for each unmeasured flow scenario
    unmeasured_sigmas = {}
    for scenario_name, scenario_data in unmeasured_results['scenarios'].items():
        adjusted_flows = scenario_data['adjusted_flows']
        from ..thermodynamics.entropy_production import compute_entropy_production as ep_calc
        
        try:
            sigma_total, components = ep_calc(
                adjusted_flows, populations, return_components=True
            )
            unmeasured_sigmas[scenario_name] = {
                'total_sigma': float(sigma_total),
                'mean_per_region': float(np.mean(components['sigma_per_region'])),
                'percent_change': float((sigma_total - observed_sigma_total) / observed_sigma_total * 100)
            }
        except Exception as e:
            warnings.warn(f"Failed to compute for unmeasured {scenario_name}: {e}")
            unmeasured_sigmas[scenario_name] = {'error': str(e)}
    
    # Test classification stability
    print("Testing classification stability...")
    
    # Recompute classifications for perturbed data
    stability_scores = []
    for scenario_name, scenario_data in unmeasured_results['scenarios'].items():
        if scenario_name == '0%':
            continue
        
        adjusted_flows = scenario_data['adjusted_flows']
        from ..thermodynamics.entropy_production import compute_entropy_production as ep_calc
        
        try:
            sigma_total, components = ep_calc(
                adjusted_flows, populations, return_components=True
            )
            perturbed_sigma = components['sigma_per_region']
            
            # Compare classifications
            # Use same threshold as base (median of observed)
            threshold = np.median(observed_sigma_per_region)
            base_class = observed_sigma_per_region > threshold
            perturbed_class = perturbed_sigma > threshold
            
            stability = np.mean(base_class == perturbed_class)
            stability_scores.append(stability)
        except Exception as e:
            warnings.warn(f"Failed stability test for {scenario_name}: {e}")
    
    mean_stability = np.mean(stability_scores) if stability_scores else 0
    
    results['sensitivity_analysis'] = {
        'census_undercount': undercount_sigmas,
        'unmeasured_flows': unmeasured_sigmas,
        'classification_stability': {
            'mean_stability': float(mean_stability),
            'min_stability': float(np.min(stability_scores)) if stability_scores else 0,
            'max_stability': float(np.max(stability_scores)) if stability_scores else 0,
            'is_robust': bool(mean_stability > 0.8)
        }
    }
    
    print(f"\nResults:")
    print(f"  Census undercount scenarios tested: {len(undercount_sigmas)}")
    print(f"  Unmeasured flow scenarios tested: {len(unmeasured_sigmas)}")
    print(f"  Classification stability: {mean_stability:.2%}")
    print(f"  Robust to perturbations: {results['sensitivity_analysis']['classification_stability']['is_robust']}")
    
    # ============================================================
    # SPATIAL VALIDATION
    # ============================================================
    if coordinates is not None:
        print("\n" + "=" * 70)
        print("SPATIAL VALIDATION")
        print("=" * 70)
        print("Controlling for spatial autocorrelation")
        print()
        
        print("Computing Moran's I on entropy production maps...")
        spatial_results = control_for_spatial_autocorrelation(
            observed_sigma_per_region,
            coordinates,
            method='knn',
            k=5
        )
        
        results['spatial_validation'] = {
            'morans_i_raw': spatial_results['morans_i_raw'],
            'morans_i_residuals': spatial_results['morans_i_residuals'],
            'spatial_regression': {
                'r2': spatial_results['spatial_regression']['r2'],
                'spatial_rho': spatial_results['spatial_regression']['spatial_rho'],
                'spatial_dependence': spatial_results['spatial_regression']['spatial_dependence']
            },
            'conclusion': spatial_results['conclusion'],
            'is_robust': spatial_results['is_robust']
        }
        
        print(f"\nResults:")
        print(f"  Moran's I (raw): {spatial_results['morans_i_raw']['I']:.4f}")
        print(f"  P-value (raw): {spatial_results['morans_i_raw']['p_value']:.4f}")
        print(f"  Moran's I (residuals): {spatial_results['morans_i_residuals']['I']:.4f}")
        print(f"  P-value (residuals): {spatial_results['morans_i_residuals']['p_value']:.4f}")
        print(f"  Spatial regression R²: {spatial_results['spatial_regression']['r2']:.4f}")
        print(f"  Spatial rho: {spatial_results['spatial_regression']['spatial_rho']:.4f}")
        print(f"  Conclusion: {spatial_results['conclusion']}")
    else:
        results['spatial_validation'] = {
            'note': 'Coordinates not provided, skipping spatial validation'
        }
        print("\nSkipping spatial validation (coordinates not provided)")
    
    # Save output files
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_validation_outputs(results, output_dir, msa_codes)
    
    print("\n" + "=" * 70)
    print("VALIDATION PIPELINE COMPLETE")
    print("=" * 70)
    
    return results


def save_validation_outputs(
    results: Dict,
    output_dir: str,
    msa_codes: List[str]
) -> None:
    """
    Save validation results to output files.
    
    Parameters:
    -----------
    results : Dict
        Validation results from run_full_validation
    output_dir : str
        Directory to save files
    msa_codes : List[str]
        MSA identifiers
    """
    # 1. Null model comparison CSV
    null_model_df = pd.DataFrame({
        'msa_code': msa_codes,
        'sigma_observed': results['observed_entropy_production']['per_region'],
        'p_value': results['null_model_1']['per_region']['p_values'],
        'z_score': results['null_model_1']['per_region']['z_scores'],
        'classification': results['null_model_1']['per_region']['classifications']
    })
    
    # Add null distribution statistics
    null_model_df['null_mean'] = results['null_model_1']['null_mean']
    null_model_df['null_std'] = results['null_model_1']['null_std']
    null_model_df['null_ci_lower'] = results['null_model_1']['null_95_ci'][0]
    null_model_df['null_ci_upper'] = results['null_model_1']['null_95_ci'][1]
    
    null_model_path = os.path.join(output_dir, 'null_model_comparison.csv')
    null_model_df.to_csv(null_model_path, index=False)
    print(f"\nSaved: {null_model_path}")
    
    # 2. Sensitivity analysis CSV
    sensitivity_rows = []
    
    # Undercount scenarios
    for scenario, data in results['sensitivity_analysis']['census_undercount'].items():
        if 'error' not in data:
            sensitivity_rows.append({
                'perturbation_type': 'census_undercount',
                'scenario': scenario,
                'total_sigma': data['total_sigma'],
                'mean_per_region': data['mean_per_region'],
                'percent_change': data['percent_change']
            })
    
    # Unmeasured flow scenarios
    for scenario, data in results['sensitivity_analysis']['unmeasured_flows'].items():
        if 'error' not in data:
            sensitivity_rows.append({
                'perturbation_type': 'unmeasured_flows',
                'scenario': scenario,
                'total_sigma': data['total_sigma'],
                'mean_per_region': data['mean_per_region'],
                'percent_change': data['percent_change']
            })
    
    sensitivity_df = pd.DataFrame(sensitivity_rows)
    sensitivity_df['classification_stability'] = results['sensitivity_analysis']['classification_stability']['mean_stability']
    sensitivity_df['is_robust'] = results['sensitivity_analysis']['classification_stability']['is_robust']
    
    sensitivity_path = os.path.join(output_dir, 'sensitivity_analysis.csv')
    sensitivity_df.to_csv(sensitivity_path, index=False)
    print(f"Saved: {sensitivity_path}")
    
    # 3. Spatial autocorrelation CSV
    if 'morans_i_raw' in results['spatial_validation']:
        spatial_df = pd.DataFrame({
            'test': ['raw_values', 'residuals'],
            'morans_i': [
                results['spatial_validation']['morans_i_raw']['I'],
                results['spatial_validation']['morans_i_residuals']['I']
            ],
            'expected_i': [
                results['spatial_validation']['morans_i_raw']['expected_I'],
                results['spatial_validation']['morans_i_residuals']['expected_I']
            ],
            'z_score': [
                results['spatial_validation']['morans_i_raw']['z_score'],
                results['spatial_validation']['morans_i_residuals']['z_score']
            ],
            'p_value': [
                results['spatial_validation']['morans_i_raw']['p_value'],
                results['spatial_validation']['morans_i_residuals']['p_value']
            ],
            'conclusion': [
                results['spatial_validation']['morans_i_raw']['conclusion'],
                results['spatial_validation']['morans_i_residuals']['conclusion']
            ]
        })
        
        # Add spatial regression info
        spatial_df['spatial_rho'] = results['spatial_validation']['spatial_regression']['spatial_rho']
        spatial_df['spatial_r2'] = results['spatial_validation']['spatial_regression']['r2']
        spatial_df['spatial_dependence'] = results['spatial_validation']['spatial_regression']['spatial_dependence']
        
        spatial_path = os.path.join(output_dir, 'spatial_autocorrelation.csv')
        spatial_df.to_csv(spatial_path, index=False)
        print(f"Saved: {spatial_path}")
    
    # 4. Validation report TXT
    report_path = os.path.join(output_dir, 'validation_report.txt')
    with open(report_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("DISSIPATIVE URBANISM - VALIDATION REPORT\n")
        f.write("=" * 70 + "\n")
        f.write(f"Timestamp: {results['timestamp']}\n")
        f.write(f"Number of MSAs: {results['n_msas']}\n")
        f.write(f"Null model permutations: {results['n_permutations']}\n\n")
        
        # Null Model 1
        f.write("-" * 70 + "\n")
        f.write("NULL MODEL 1: Equilibrium (Randomized Flows)\n")
        f.write("-" * 70 + "\n")
        f.write(f"Research Question: Is entropy production significantly higher ")
        f.write(f"than null (equilibrium) expectations?\n\n")
        f.write(f"Observed σ: {results['null_model_1']['observed_total']:.4f}\n")
        f.write(f"Null mean σ: {results['null_model_1']['null_mean']:.4f} ± ")
        f.write(f"{results['null_model_1']['null_std']:.4f}\n")
        f.write(f"Z-score: {results['null_model_1']['z_score']:.4f}\n")
        f.write(f"P-value: {results['null_model_1']['p_value']:.6f}\n")
        f.write(f"Effect size: {results['null_model_1']['effect_size']}\n\n")
        f.write(f"Classification Results:\n")
        f.write(f"  - Dissipative structures: {results['null_model_1']['classification_counts']['dissipative']}\n")
        f.write(f"  - Near-equilibrium: {results['null_model_1']['classification_counts']['near_equilibrium']}\n\n")
        f.write(f"CONCLUSION: {results['null_model_1']['conclusion']}\n\n")
        
        # Null Model 2
        f.write("-" * 70 + "\n")
        f.write("NULL MODEL 2: Substantialist (Static Gravity Model)\n")
        f.write("-" * 70 + "\n")
        f.write(f"Research Question: Do geodesic models outperform gravity models?\n\n")
        
        if 'gravity_model' in results['null_model_2']:
            gm = results['null_model_2']['gravity_model']
            f.write(f"Gravity Model Fit:\n")
            f.write(f"  - Best parameters: {gm['best_params']}\n")
            f.write(f"  - R²: {gm['r2']:.4f}\n")
            f.write(f"  - RMSE: {gm['rmse']:.4f}\n\n")
        
        if 'processual_vs_substantialist' in results['null_model_2']:
            pvs = results['null_model_2']['processual_vs_substantialist']
            if 'note' not in pvs:
                f.write(f"Processual vs Substantialist:\n")
                f.write(f"  - Geographic-only R²: {pvs['r2_geographic_only']:.4f}\n")
                f.write(f"  - With geodesic R²: {pvs['r2_with_geodesic']:.4f}\n")
                f.write(f"  - Additional variance: {pvs['additional_variance_explained']:.4f}\n")
                f.write(f"  - F-statistic: {pvs['f_statistic']:.4f}\n")
                f.write(f"  - P-value (incremental): {pvs['p_incremental']:.6f}\n\n")
                f.write(f"CONCLUSION: {pvs['conclusion']}\n\n")
            else:
                f.write(f"Note: {pvs['note']}\n\n")
        
        # Sensitivity Analysis
        f.write("-" * 70 + "\n")
        f.write("SENSITIVITY ANALYSIS\n")
        f.write("-" * 70 + "\n")
        f.write(f"Research Question: Are classifications robust to Census ")
        f.write(f"undercount uncertainty?\n\n")
        
        sa = results['sensitivity_analysis']['classification_stability']
        f.write(f"Classification Stability:\n")
        f.write(f"  - Mean stability: {sa['mean_stability']:.2%}\n")
        f.write(f"  - Min stability: {sa['min_stability']:.2%}\n")
        f.write(f"  - Max stability: {sa['max_stability']:.2%}\n\n")
        f.write(f"CONCLUSION: Classifications are ")
        f.write(f"{'ROBUST' if sa['is_robust'] else 'NOT ROBUST'} ")
        f.write(f"to observational uncertainty.\n\n")
        
        # Spatial Validation
        if 'morans_i_raw' in results['spatial_validation']:
            f.write("-" * 70 + "\n")
            f.write("SPATIAL VALIDATION\n")
            f.write("-" * 70 + "\n")
            f.write(f"Research Question: Are spatial patterns due to real dynamics ")
            f.write(f"or just geographic clustering?\n\n")
            
            mi_raw = results['spatial_validation']['morans_i_raw']
            mi_res = results['spatial_validation']['morans_i_residuals']
            sr = results['spatial_validation']['spatial_regression']
            
            f.write(f"Moran's I (raw values): {mi_raw['I']:.4f} (p={mi_raw['p_value']:.4f})\n")
            f.write(f"Moran's I (residuals): {mi_res['I']:.4f} (p={mi_res['p_value']:.4f})\n")
            f.write(f"Spatial regression R²: {sr['r2']:.4f}\n")
            f.write(f"Spatial rho: {sr['spatial_rho']:.4f}\n\n")
            f.write(f"CONCLUSION: {results['spatial_validation']['conclusion']}\n\n")
        
        # Summary
        f.write("=" * 70 + "\n")
        f.write("SUMMARY\n")
        f.write("=" * 70 + "\n\n")
        
        findings = []
        if results['null_model_1']['is_significant']:
            findings.append("1. Entropy production is significantly higher than equilibrium expectations.")
        else:
            findings.append("1. No significant deviation from equilibrium detected.")
        
        if 'processual_vs_substantialist' in results['null_model_2']:
            pvs = results['null_model_2']['processual_vs_substantialist']
            if 'geodesic_significant' in pvs and pvs['geodesic_significant']:
                findings.append("2. Geodesic distances explain significant variance beyond geographic distance (processual regime).")
            elif 'geodesic_significant' in pvs:
                findings.append("2. Geographic distance alone is sufficient (substantialist regime).")
        
        if results['sensitivity_analysis']['classification_stability']['is_robust']:
            findings.append("3. Classifications are robust to observational uncertainty.")
        else:
            findings.append("3. Classifications are sensitive to observational uncertainty.")
        
        if 'is_robust' in results['spatial_validation']:
            if results['spatial_validation']['is_robust']:
                findings.append("4. Spatial patterns are robust to spatial controls (true urban phenomenon).")
            else:
                findings.append("4. Spatial patterns are explained by spatial structure alone.")
        
        for finding in findings:
            f.write(f"{finding}\n")
        
        f.write("\n" + "=" * 70 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 70 + "\n")
    
    print(f"Saved: {report_path}")


if __name__ == '__main__':
    print("Validation Pipeline Module")
    print("=" * 50)
    print("\nTo run full validation, use:")
    print("  from validation.validation_pipeline import run_full_validation")
    print("  results = run_full_validation(data, n_permutations=1000)")
